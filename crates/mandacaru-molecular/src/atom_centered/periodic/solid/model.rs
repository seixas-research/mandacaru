//! The second-quantized model of a converged crystal state at Gamma: the one-body matrix
//! `h = C^dagger (T + V_nuc) C`, the two-body tensor `<pq|rs> = (pr|qs)` from the periodic pair
//! potentials of the orbital pair densities (the same zero-average map the exchange of a hybrid
//! uses), and the constant (the Ewald ion-ion energy and the isolated-hole term `v_M N / 2` the
//! hybrid route adds, so that the Hartree-Fock energy of the determinant is the `hf` one).
use super::{real_phase, Solid, State};
use crate::frame::{clusters, fix_cluster_gauge, Moments};
use crate::{invalid, real::MolecularReal, transform::Model};
use mandacaru_math::{gemm::real_product, linalg::real_eigen, product, Context, Result};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// `f(sin, cos)` of the angles `2 pi (s - s0)` of every grid point.
fn sample(angles: &[[f64; 3]], f: &dyn Fn([f64; 3], [f64; 3]) -> f64) -> Vec<f64> {
    angles
        .iter()
        .map(|u| f(u.map(f64::sin), u.map(f64::cos)))
        .collect()
}

/// The first harmonics that fix the frame of a degenerate cluster.
pub(super) fn frame_harmonics(angles: &[[f64; 3]]) -> [Vec<f64>; 5] {
    [
        sample(angles, &|_, c| c[0] + 1.7 * c[1] + 2.9 * c[2]),
        sample(angles, &|s, _| {
            s[0] * s[1] + 1.3 * s[1] * s[2] + 1.9 * s[2] * s[0]
        }),
        sample(angles, &|s, _| s[0] + 1.4 * s[1] + 2.1 * s[2]),
        sample(angles, &|s, c| {
            s[0] * c[1] + 1.3 * s[1] * c[2] + 1.7 * s[2] * c[0]
        }),
        sample(angles, &|s, c| {
            s[0] * c[0] + 1.4 * s[1] * c[1] + 2.1 * s[2] * c[2]
        }),
    ]
}

/// Two products over the axes of one-dimensional series: every harmonic `h . u` up to twelve per
/// axis, mixed ones included, has a nonzero weight, so the pairs `+-k` of a folded mesh separate
/// whatever their direction.
pub(super) fn frame_series(angles: &[[f64; 3]]) -> [Vec<f64>; 2] {
    [(0.15, 0.7), (0.23, -0.4)].map(|(slope, shift)| {
        let axis = |i: usize, sin: f64, cos: f64| {
            let angle = sin.atan2(cos);
            (1..=12).fold(1., |sum, h| {
                let h = f64::from(h);
                let weight = 1. / (1. + slope * h + 0.1 * i as f64);
                sum + weight * ((h * angle).cos() + shift * (h * angle).sin())
            })
        };
        sample(angles, &|s, c| {
            (0..3).map(|i| axis(i, s[i], c[i])).product::<f64>() / 27.
        })
    })
}

impl<R: MolecularReal> Solid<R> {
    /// The model of every orbital of `state` (a Gamma, spin-restricted, closed-shell solution).
    /// `Model::with_active_space` selects the frozen core and the active orbitals from it.
    pub fn model(&self, ctx: &Context, state: &State<R>) -> Result<Model<R>> {
        if self.kpoints.len() != 1 || state.channels != 1 {
            return Err(invalid(
                "the quantum model of a NAO crystal is built at Gamma, spin-restricted (fold the mesh into a supercell)",
            ));
        }
        let electrons: R = state.occupations[0].iter().copied().sum();
        let count = electrons.report().round();
        if (electrons.report() - count).abs() > 1e-6 || count as usize % 2 != 0 {
            return Err(invalid(
                "the quantum model of a NAO crystal needs a closed-shell solution with an even integer electron count (no smearing)",
            ));
        }
        let (c, unframed) = self.framed_model_orbitals(state)?;
        let mut one_body = &self.kinetic[0] + &self.nuclear[0];
        // A solvated reference: its frozen reaction field is part of the model.
        let mut extra = R::ZERO;
        if let Some(reaction) = self.reference_reaction(state)? {
            one_body += reaction.field.map(|v| Complex::new(v, R::ZERO));
            extra = reaction.shift;
        }
        let mut model = self.model_in(ctx, &c, &one_body, count as usize, extra)?;
        model.unframed_levels = unframed;
        Ok(model)
    }

    /// The angles `2 pi (s - s0)` of the grid points about cell atom 0.
    pub(super) fn frame_angles(&self) -> Result<Vec<[f64; 3]>> {
        let origin = self
            .grid
            .image_of
            .iter()
            .position(|&a| a == 0)
            .map(|i| self.grid.cell.fractional(self.grid.images[i]))
            .ok_or_else(|| invalid("the crystal grid has no image of its first atom"))?;
        Ok(self
            .grid
            .points
            .iter()
            .map(|&p| {
                let s = self.grid.cell.fractional(p);
                std::array::from_fn(|i| std::f64::consts::TAU * (s[i] - origin[i]))
            })
            .collect())
    }

    /// The orbitals of the quantum model of `state` (Gamma, spin-restricted): its coefficients
    /// with real phases, in the frame of [`Self::frame_degenerate`].
    pub(super) fn model_orbitals(&self, state: &State<R>) -> Result<super::Matrix<R>> {
        Ok(self.framed_model_orbitals(state)?.0)
    }

    /// [`Self::model_orbitals`] with the levels whose frame stayed the eigensolver's.
    fn framed_model_orbitals(
        &self,
        state: &State<R>,
    ) -> Result<(super::Matrix<R>, Vec<(f64, usize)>)> {
        let mut c = state.coefficients[0].clone();
        real_phase(&mut c);
        let labels = &state.eigenvalues[0];
        let electrons: R = state.occupations[0].iter().copied().sum();
        let occupied = (electrons.report().round() as usize / 2).min(labels.len());
        let unframed = self.frame_degenerate(&mut c, labels, occupied)?;
        Ok((c, unframed))
    }

    /// Put every exactly degenerate cluster of occupied (the first `occupied`) or of empty levels
    /// `labels` of the orbitals `c` in the deterministic frame of
    /// [`crate::frame::fix_cluster_gauge`], whose operators are here periodic functions of the
    /// fractional coordinates about cell atom 0 (a lab-frame moment is undefined on a crystal and
    /// would not turn with it): the first harmonics, then, for what they leave degenerate (the
    /// wave-vector pairs of a folded mesh), series of all harmonics up to twelve. Orbitals
    /// outside a cluster are untouched. Returns `(energy, degeneracy)` of the clusters no operator
    /// resolves, which keep the eigensolver's frame.
    pub(super) fn frame_degenerate(
        &self,
        c: &mut super::Matrix<R>,
        labels: &[R],
        occupied: usize,
    ) -> Result<Vec<(f64, usize)>> {
        let found = clusters(
            labels,
            &[(0..occupied).collect(), (occupied..labels.len()).collect()],
        )?;
        if found.is_empty() {
            return Ok(Vec::new());
        }
        let single = std::mem::size_of::<R>() == 4;
        for cluster in &found {
            self.real_cluster(c, cluster)?;
        }
        let bloch = self.bloch_k(0);
        let chi = bloch.value.re.transpose();
        let angles = self.frame_angles()?;
        let mut provider = |block: &DMatrix<R>, with_operators: bool| -> Result<Moments<R>> {
            let psi = real_product(&chi, block);
            let (n, k) = psi.shape();
            let weighted = |values: &[f64]| {
                DMatrix::from_fn(n, k, |g, j| {
                    psi[(g, j)] * self.weight[g] * R::constant(values[g])
                })
            };
            let series = frame_series(&angles);
            let mut operators = vec![];
            if with_operators {
                for values in frame_harmonics(&angles) {
                    let q = psi.transpose() * weighted(&values);
                    operators.push((&q + q.transpose()) * R::constant(0.5));
                }
                // Appended, so a cluster the first harmonics resolve keeps its frame bit for bit.
                for values in &series {
                    let q = psi.transpose() * weighted(values);
                    operators.push((&q + q.transpose()) * R::constant(0.5));
                }
            }
            let mut functionals = vec![];
            // The series again after the first harmonics: an orbital of wave number two or
            // more (a mesh of four or five points) has no overlap with harmonic one, so its
            // sign is fixed by them.
            for values in [
                sample(&angles, &|_, _| 1.),
                sample(&angles, &|s, _| s[0] + 1.4 * s[1] + 2.1 * s[2]),
                sample(&angles, &|_, c| c[0] + 1.7 * c[1] + 2.9 * c[2]),
            ]
            .iter()
            .chain(&series)
            {
                let f = weighted(values);
                let sums = DVector::from_fn(k, |j, _| f.column(j).sum());
                let norm: R = (0..n)
                    .map(|g| self.weight[g] * R::constant(values[g] * values[g]))
                    .sum();
                functionals.push((sums, norm.root()));
            }
            Ok(Moments {
                operators,
                functionals,
                resolution: R::constant(if single { 1e-3 } else { 1e-6 }),
            })
        };
        let mut framed = c.clone();
        match fix_cluster_gauge(&mut framed, labels, &found, &mut provider) {
            Ok(_) => {
                *c = framed;
                Ok(Vec::new())
            }
            Err(mandacaru_math::Error::Unsupported(_)) => {
                // Cluster by cluster: the resolvable ones keep their frame.
                let mut unframed = Vec::new();
                for cluster in &found {
                    let one = std::slice::from_ref(cluster);
                    match fix_cluster_gauge(c, labels, one, &mut provider) {
                        Ok(_) => {}
                        Err(mandacaru_math::Error::Unsupported(_)) => {
                            unframed.push((labels[cluster[0]].report(), cluster.len()));
                        }
                        Err(error) => return Err(error),
                    }
                }
                Ok(unframed)
            }
            Err(error) => Err(error),
        }
    }

    /// Real orbitals spanning a degenerate cluster of Gamma that the eigensolver returned
    /// complex: the cluster is closed under conjugation, so the real and imaginary parts of its
    /// columns span it, orthonormalized in the overlap. Columns already real are left alone.
    fn real_cluster(&self, c: &mut super::Matrix<R>, cluster: &[usize]) -> Result<()> {
        let noise = R::constant(if std::mem::size_of::<R>() == 4 {
            1e-5
        } else {
            1e-8
        });
        if cluster
            .iter()
            .all(|&j| c.column(j).iter().all(|z| z.im.mag() <= noise))
        {
            return Ok(());
        }
        let k = cluster.len();
        let parts = DMatrix::from_fn(c.nrows(), 2 * k, |i, j| {
            let z = c[(i, cluster[j % k])];
            if j < k {
                z.re
            } else {
                z.im
            }
        });
        let overlap = self.overlap_k(0).map(|z| z.re);
        let metric = parts.transpose() * overlap * &parts;
        let (values, vectors) = real_eigen((&metric + metric.transpose()) * R::constant(0.5))?;
        for (position, &j) in cluster.iter().enumerate() {
            // The `k` largest of the `2k` modes (the eigenvalues ascend).
            let mode = k + position;
            if values[mode] <= R::constant(0.25) {
                return Err(invalid(
                    "a degenerate cluster of Gamma is not closed under conjugation",
                ));
            }
            let column = &parts * vectors.column(mode) * (R::ONE / values[mode].root());
            for i in 0..c.nrows() {
                c[(i, j)] = Complex::new(column[i], R::ZERO);
            }
        }
        Ok(())
    }

    /// The orbitals of `state` (a Gamma supercell) as the Bloch views read them: the mean-field
    /// bands and the spectral function on the primitive cell of `supercell`.
    pub(crate) fn bloch_reference(
        &self,
        ctx: &Context,
        state: &State<R>,
        supercell: std::sync::Arc<crate::periodic::Supercell>,
        basis: &mandacaru_basis::Basis,
    ) -> Result<crate::periodic::BlochReference<R>> {
        let c = self.model_orbitals(state)?;
        let electrons: R = state.occupations[0].iter().copied().sum();
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let highest_occupied = state.eigenvalues[0]
            .iter()
            .zip(&state.occupations[0])
            .filter(|(_, f)| f.report() > 0.5)
            .map(|(e, _)| *e)
            .fold(None, |top: Option<R>, e| Some(top.map_or(e, |t| t.max(e))));
        let mut reference = crate::periodic::BlochReference::from_orbitals(
            ctx.clone(),
            supercell,
            basis,
            vm * electrons.report() / 2.,
            self.overlap_k(0).map(|z| z.re),
            &c,
            state.eigenvalues[0].clone(),
        )?;
        reference.highest_occupied = highest_occupied;
        Ok(reference)
    }

    /// The opposite-spin and same-spin second-order correlation `(os, ss)` of a converged
    /// closed-shell Gamma state over its whole virtual space, from the Kohn-Sham orbitals and
    /// levels of a double hybrid (`fraction` the exact-exchange fraction of its functional):
    /// `os = sum g_ijab^2 / D`, `ss = sum g_ijab (g_ijab - g_ijba) / D` with `g_ijab = (ia|jb)` and
    /// `D = e_i + e_j - e_a - e_b`. The occupied levels carry the isolated-hole constant
    /// `fraction v_M` of the exchange operator, which the isolated system does not: it is removed.
    pub fn second_order(&self, ctx: &Context, state: &State<R>, fraction: f64) -> Result<(R, R)> {
        if (self.kpoints.len() != 1 && !self.exact_on_mesh()) || state.channels != 1 {
            return Err(invalid(
                "the second-order correlation of a NAO crystal is built spin-restricted, at Gamma or on the whole k mesh",
            ));
        }
        // The electrons per cell, and whole bands at every point (a metal fills the points of a
        // mesh unequally).
        let electrons: R = state
            .occupations
            .iter()
            .zip(&self.kpoints)
            .map(|(o, k)| R::constant(k.weight) * o.iter().copied().sum::<R>())
            .sum();
        let count = electrons.report().round();
        let partial = state.occupations.iter().flatten().any(|f| {
            let f = f.report();
            f > 1e-6 && (f - 2.).abs() > 1e-6
        });
        if partial || (electrons.report() - count).abs() > 1e-4 || count as usize % 2 != 0 {
            return Err(invalid(
                "the second-order correlation of a NAO crystal needs a closed-shell solution with an even integer electron count (no smearing)",
            ));
        }
        let (m, o) = (self.m(), count as usize / 2);
        if o == 0 || o >= m {
            return Ok((R::ZERO, R::ZERO));
        }
        if self.exact_on_mesh() {
            let occupied: Vec<usize> = state
                .occupations
                .iter()
                .map(|f| f.iter().filter(|f| f.report() > 1.).count())
                .collect();
            let (coefficients, eigenvalues) = (&state.coefficients, &state.eigenvalues);
            return self.second_order_mesh(coefficients, eigenvalues, &occupied, fraction);
        }
        let mut c = state.coefficients[0].clone();
        real_phase(&mut c);
        let two = self.pair_tensor(ctx, &c)?;
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let shift = R::constant(fraction * vm);
        let eps: Vec<R> = state.eigenvalues[0]
            .iter()
            .enumerate()
            .map(|(p, e)| if p < o { *e - shift } else { *e })
            .collect();
        let g = two.as_slice();
        let index = |i: usize, j: usize, a: usize, b: usize| ((i * m + j) * m + a) * m + b;
        let (mut os, mut ss) = (R::ZERO, R::ZERO);
        for i in 0..o {
            for j in 0..o {
                for a in o..m {
                    for b in o..m {
                        let denominator = eps[i] + eps[j] - eps[a] - eps[b];
                        if denominator.mag() < R::constant(1e-6) {
                            return Err(invalid(
                                "a second-order denominator is below 1e-6 Ha: the occupied and virtual levels touch",
                            ));
                        }
                        let direct = g[index(i, j, a, b)].re;
                        let exchange = g[index(i, j, b, a)].re;
                        os += direct * direct / denominator;
                        ss += direct * (direct - exchange) / denominator;
                    }
                }
            }
        }
        Ok((os, ss))
    }

    /// The model of the orbitals `c` (columns, any `S`-orthonormal set of `n = c.ncols()` orbitals)
    /// with the one-body operator `one_body` (atomic orbital basis), `count` electrons and `extra`
    /// added to the constant: the Hartree-Fock constant `E_nn + v_M count / 2` plus `extra`.
    pub(super) fn model_in(
        &self,
        ctx: &Context,
        c: &super::Matrix<R>,
        one_body: &super::Matrix<R>,
        count: usize,
        extra: R,
    ) -> Result<Model<R>> {
        let m = c.ncols();
        let count = count as f64;
        let mut one = ctx.allocate::<Complex<R>>(product(&[m, m])?)?;
        let h = c.adjoint() * one_body * c;
        for p in 0..m {
            for q in 0..m {
                one.as_mut_slice()[p * m + q] = h[(p, q)];
            }
        }
        let two = self.pair_tensor(ctx, c)?;
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let constant = R::constant(self.es.nuclear_repulsion + vm * count / 2.) + extra;
        let occupied = count as usize / 2;
        Model::new(ctx, m, [occupied, occupied], one, two, constant, false)
    }

    /// The two-body tensor `<pq|rs> = (pr|qs)` (row-major `n^4`, `n = c.ncols()`) of the orbitals
    /// `c` (columns).
    pub(super) fn pair_tensor(
        &self,
        ctx: &Context,
        c: &super::Matrix<R>,
    ) -> Result<mandacaru_math::Buffer<Complex<R>>> {
        if self.fit_coulomb {
            return self.fitted_pair_tensor(ctx, c);
        }
        let m = c.ncols();
        let n = self.grid.len();
        let (pr, pi) = self.bloch_k(0).value.bands(c);
        // The pair densities rho_pr = conj(psi_p) psi_r and the potentials of the pairs q <= s.
        let pair = |p: usize, r: usize| -> (Vec<R>, Vec<R>) {
            let re = (0..n)
                .map(|g| pr[(g, p)] * pr[(g, r)] + pi[(g, p)] * pi[(g, r)])
                .collect();
            let im = (0..n)
                .map(|g| pr[(g, p)] * pi[(g, r)] - pi[(g, p)] * pr[(g, r)])
                .collect();
            (re, im)
        };
        let half = R::constant(0.5);
        let mean = |x: &[R]| -> Result<Vec<R>> {
            let v = self.es.hartree(&self.grid, x)?;
            let u = self.es.hartree_adjoint(&self.grid, x)?;
            Ok(v.iter().zip(&u).map(|(a, b)| (*a + *b) * half).collect())
        };
        let small = R::constant(1e-9);
        let mut two = ctx.allocate::<Complex<R>>(product(&[m, m, m, m])?)?;
        let densities: Vec<(Vec<R>, Vec<R>)> = (0..m * m).map(|k| pair(k / m, k % m)).collect();
        for q in 0..m {
            ctx.check_cancelled()?;
            for s in q..m {
                let (re, im) = &densities[q * m + s];
                let vr = mean(re)?;
                let vi = if im.iter().any(|v| v.mag() > small) {
                    mean(im)?
                } else {
                    vec![R::ZERO; n]
                };
                for p in 0..m {
                    for r in 0..m {
                        let (dr, di) = &densities[p * m + r];
                        let (mut a, mut b, mut a2, mut b2) = (R::ZERO, R::ZERO, R::ZERO, R::ZERO);
                        for g in 0..n {
                            let w = self.weight[g];
                            a += w * (dr[g] * vr[g] - di[g] * vi[g]);
                            b += w * (dr[g] * vi[g] + di[g] * vr[g]);
                            // The pair (s, q) is the conjugate density, so its potential is too.
                            a2 += w * (dr[g] * vr[g] + di[g] * vi[g]);
                            b2 += w * (di[g] * vr[g] - dr[g] * vi[g]);
                        }
                        // <pq|rs> = (pr|qs) and <ps|rq> = (pr|sq).
                        two.as_mut_slice()[((p * m + q) * m + r) * m + s] = Complex::new(a, b);
                        if s != q {
                            two.as_mut_slice()[((p * m + s) * m + r) * m + q] =
                                Complex::new(a2, b2);
                        }
                    }
                }
            }
        }
        Ok(two)
    }
}
