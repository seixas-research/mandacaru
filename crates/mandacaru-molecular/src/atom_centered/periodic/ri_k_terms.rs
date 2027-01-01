//! The gradient terms of the Coulomb-metric density fit on a k mesh sampled without folding
//! ([`super::ri_k`]): forces and stress from the same fit as the energy. A pair of bands at
//! `k` and `k'` has the Bloch phase `q = k - k'`; the pairs of one wave vector share their tables
//! (`chi^q_P`, `Phi_P = K_q chi^q_P`, the metric `V^q`), so the terms of [`super::ri`] are formed
//! per wave vector with complex grid functions:
//! `R_P(g) = sum gamma conj(c^P) rho(g)` and `Gamma_QP = sum gamma conj(c^Q) c^P` (`gamma =
//! -f w_k w_k' f_i n_j`, `rho = conj(psi_j) psi_i`, `c = V^-1 T`), `S_Q = sum_P Gamma_QP chi_P`.
//! The motion of the kernel is `1/2 sum_P Re (2 R_P - S_P | dK chi_P)` (both orders, the field
//! contraction of [`super::ewald`]'s wave map), the weights of the partition see `sum_P Re[Phi_P
//! conj(R_P - S_P) + chi_P conj(K R_P)]`, and the motion of the auxiliary functions is `-sum_P Re
//! (K (R_P - S_P) | grad chi^q_P)`. The pairs at `q = 0` are those of the Gamma fit with the
//! weights of their k-point ([`super::ri`]).
use super::{
    exchange::Terms,
    ri::{Bands, Partner, METRIC_FLOOR},
    ri_k::{reduced, WaveTables},
    ri_mesh::MeshPairs,
    solid::{Solid, State},
};
use crate::{atom_centered::engine::column_scaled, real::MolecularReal};
use mandacaru_math::{gemm::real_product, linalg::eigen, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::borrow::Cow;

/// The grid points handled at once by the streamed sums.
const CHUNK: usize = 1024;

pub(super) type Planes<R> = (DMatrix<R>, DMatrix<R>);
pub(super) type Matrix<R> = DMatrix<num_complex::Complex<R>>;

/// `a b` of complex matrices.
fn product<R: MolecularReal>(
    a: (&DMatrix<R>, &DMatrix<R>),
    b: (&DMatrix<R>, &DMatrix<R>),
) -> Planes<R> {
    (
        real_product(a.0, b.0) - real_product(a.1, b.1),
        real_product(a.0, b.1) + real_product(a.1, b.0),
    )
}

/// A wave vector's pairs: `(k, j, weight)` of a bra point `k` and a ket point `j`.
pub(super) type Group = ([f64; 3], Vec<(usize, usize, f64)>);

/// The wave vectors `k - k_j` (reduced to the first zone) of the pairs of a mesh and the pairs of
/// each, the Gamma point left out unless `with_gamma`.
pub(super) fn wave_groups<R: MolecularReal>(
    solid: &Solid<R>,
    mesh: &MeshPairs,
    with_gamma: bool,
) -> Vec<Group> {
    let mut groups: Vec<Group> = vec![];
    for (k, list) in mesh.pairs.iter().enumerate() {
        for &(j, weight) in list {
            let q: [f64; 3] =
                std::array::from_fn(|i| solid.kpoints[k].fraction[i] - mesh.fraction[j][i]);
            let (reduced_q, at_gamma) = reduced(q);
            if at_gamma && !with_gamma {
                continue;
            }
            match groups
                .iter_mut()
                .find(|(g, _)| g.iter().zip(&reduced_q).all(|(a, b)| (a - b).abs() < 1e-9))
            {
                Some((_, pairs)) => pairs.push((k, j, weight)),
                None => groups.push((reduced_q, vec![(k, j, weight)])),
            }
        }
    }
    groups
}

/// The orbitals of the ket points of a mesh, channel-major: the bands in use at the grid points
/// (one part per spin component), their occupations, and for the localized fit the spin blocks of
/// their density matrices.
pub(super) struct KetSide<'a, R: MolecularReal> {
    pub values: Cow<'a, [Vec<Planes<R>>]>,
    pub occupations: Cow<'a, [Vec<R>]>,
    pub densities: Cow<'a, [Vec<Matrix<R>>]>,
}

impl<R: MolecularReal> Solid<R> {
    /// [`Self::fit_terms`] of a k mesh: every pair of k-points of the mesh, the Gamma pairs through
    /// the fit of [`super::ri`] with the weight of their k-point and the others per wave vector.
    pub(super) fn fit_terms_mesh(&self, state: &State<R>, stress: bool) -> Result<Terms<R>> {
        self.fit_terms_mesh_of(
            &state.coefficients,
            &state.occupations,
            (
                state.exchange_fraction,
                state.exchange_omega,
                state.degeneracy,
            ),
            stress,
        )
    }

    /// [`Self::fit_terms_mesh`] of the blocks `coefficients` (channel-major over the bra points,
    /// `m` or `2m` rows) with their occupations; the action has one entry per spin component of
    /// every block.
    pub(super) fn fit_terms_mesh_of(
        &self,
        coefficients: &[Matrix<R>],
        all_occupations: &[Vec<R>],
        kernel: (f64, f64, f64),
        stress: bool,
    ) -> Result<Terms<R>> {
        let nk = self.kpoints.len();
        let m = self.m();
        let omega = kernel.1;
        let local = self.fit.as_ref().is_some_and(|f| f.local);
        let deg = R::constant(kernel.2);
        let mut values: Vec<Vec<Planes<R>>> = vec![];
        let mut occupations: Vec<Vec<R>> = vec![];
        let mut densities: Vec<Vec<Matrix<R>>> = vec![];
        for (b, (c, o)) in coefficients.iter().zip(all_occupations).enumerate() {
            let used = self.used_bands(o);
            let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
            let bloch = self.bloch_k(b % nk);
            values.push(if c.nrows() == m {
                vec![bloch.value.bands(&cu)]
            } else {
                (0..2)
                    .map(|s| {
                        let half = DMatrix::from_fn(m, used.len(), |a, i| cu[(s * m + a, i)]);
                        bloch.value.bands(&half)
                    })
                    .collect()
            });
            occupations.push(used.iter().map(|&i| o[i]).collect());
            if local {
                densities.push(self.density_blocks(c, o, deg).0);
            }
        }
        let mesh = self.mesh_pairs()?;
        let ket = if mesh.reduced {
            let carried = self.reduced_kets(&mesh, coefficients, all_occupations)?;
            let nj = mesh.fraction.len();
            let mut ket_values = vec![];
            let mut ket_occupations = vec![];
            let mut ket_densities = vec![];
            for (index, (c, occ)) in carried.iter().enumerate() {
                ket_values.push(if local || occ.is_empty() {
                    vec![]
                } else {
                    self.ket_values(&mesh, index % nj, c)?
                });
                if local {
                    ket_densities.push(self.density_blocks(c, occ, deg).0);
                }
                ket_occupations.push(occ.clone());
            }
            KetSide {
                values: Cow::Owned(ket_values),
                occupations: Cow::Owned(ket_occupations),
                densities: Cow::Owned(ket_densities),
            }
        } else {
            KetSide {
                values: Cow::Borrowed(&values[..]),
                occupations: Cow::Borrowed(&occupations[..]),
                densities: Cow::Borrowed(&densities[..]),
            }
        };
        if local {
            return self.fit_local_terms_mesh(
                (&values, &occupations),
                &densities,
                (&mesh, &ket),
                kernel,
                stress,
            );
        }
        let hole = if omega > 0. {
            (0., [[0.; 3]; 3])
        } else {
            self.mesh_hole()
        };
        let blocks: Vec<(Bands<R>, Vec<R>)> = values
            .iter()
            .zip(&occupations)
            .map(|(v, o)| (Bands(v.clone()), o.clone()))
            .collect();
        let weights: Vec<R> = (0..blocks.len())
            .map(|b| R::constant(self.kpoints[b % nk].weight))
            .collect();
        let channels = values.len() / nk;
        // The Gamma pairs of a reduced mesh: the ket point that is the block's own k-point.
        let partners: Option<Vec<Partner<R>>> = if mesh.reduced {
            let nj = mesh.fraction.len();
            let mut partners = vec![];
            for b in 0..blocks.len() {
                let (channel, k) = (b / nk, b % nk);
                let (j, weight) = mesh.pairs[k]
                    .iter()
                    .copied()
                    .find(|&(j, _)| {
                        let q: [f64; 3] = std::array::from_fn(|i| {
                            self.kpoints[k].fraction[i] - mesh.fraction[j][i]
                        });
                        reduced(q).1
                    })
                    .ok_or_else(|| crate::invalid("a k-point of the mesh left its own orbit"))?;
                let index = channel * nj + j;
                partners.push((
                    Bands(ket.values[index].clone()),
                    ket.occupations[index].clone(),
                    R::constant(weight),
                ));
            }
            Some(partners)
        } else {
            None
        };
        let mut terms = self.fit_terms_weighted(
            &blocks,
            partners.as_deref(),
            kernel,
            Some((&weights, hole)),
            None,
            stress,
        )?;
        for (q, pairs) in wave_groups(self, &mesh, false) {
            let tables = self.fit_wave_tables(omega, q)?;
            for channel in 0..channels {
                self.fit_wave_group(
                    (&*tables, q),
                    (channel, &pairs),
                    (&values, &occupations, &ket, mesh.fraction.len()),
                    kernel,
                    stress,
                    &mut terms,
                )?;
            }
        }
        Ok(terms)
    }

    /// The terms of the pairs of one wave vector and spin channel, added to `terms`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn fit_wave_group(
        &self,
        (tables, q): (&WaveTables<R>, [f64; 3]),
        (channel, pairs): (usize, &[(usize, usize, f64)]),
        (values, bra_occupations, kets, nj): (&[Vec<Planes<R>>], &[Vec<R>], &KetSide<R>, usize),
        (fraction, omega, degeneracy): (f64, f64, f64),
        stress: bool,
        terms: &mut Terms<R>,
    ) -> Result<()> {
        let nk = self.kpoints.len();
        let n = self.grid.len();
        let es = self.exchange_es(omega);
        let frac = R::constant(fraction);
        let deg = R::constant(degeneracy);
        let fit = self
            .fit
            .as_ref()
            .ok_or_else(|| crate::invalid("the basis asks for no density fit"))?;
        let naux = fit.orbitals.len();
        let zeros = || DMatrix::<R>::zeros(naux, n);
        // `Phi_P = K_q chi^q_P` from its weighted table, and the inverse metric `R R^dagger`.
        let phi = tables
            .phi_w
            .with_planes(|pr, pi| self.unweighted_ref(pr, pi));
        let (rr, ri) = (&tables.root.0, &tables.root.1);
        let inverse: Planes<R> = (
            real_product(rr, &rr.transpose()) + real_product(ri, &ri.transpose()),
            real_product(ri, &rr.transpose()) - real_product(rr, &ri.transpose()),
        );
        let mut r_sum: Planes<R> = (zeros(), zeros());
        let mut gamma: Planes<R> = (
            DMatrix::<R>::zeros(naux, naux),
            DMatrix::<R>::zeros(naux, naux),
        );
        for &(k, kp, weight) in pairs {
            let (bra, ket) = (channel * nk + k, channel * nj + kp);
            let (wk, wkp) = (R::constant(self.kpoints[k].weight), R::constant(weight));
            // The bra block's bands are its own; the ket point's are those of its orbitals.
            let ket_occupation = &kets.occupations[ket];
            let parts = values[bra].len();
            let nu = bra_occupations[bra].len();
            for j in 0..ket_occupation.len() {
                let n_j = ket_occupation[j] / deg;
                // rho_i = sum_s conj(psi_js) psi_is at the points (`points x bands`).
                let mut re = DMatrix::<R>::zeros(n, nu);
                let mut im = DMatrix::<R>::zeros(n, nu);
                for s in 0..parts {
                    let (bra_re, bra_im) = (&values[bra][s].0, &values[bra][s].1);
                    let (ket_re, ket_im) = (&kets.values[ket][s].0, &kets.values[ket][s].1);
                    for i in 0..nu {
                        for g in 0..n {
                            let (xr, xi) = (ket_re[(g, j)], ket_im[(g, j)]);
                            re[(g, i)] += xr * bra_re[(g, i)] + xi * bra_im[(g, i)];
                            im[(g, i)] += xr * bra_im[(g, i)] - xi * bra_re[(g, i)];
                        }
                    }
                }
                // T = Phi_w^dagger rho and the fit coefficients `c = V^-1 T`.
                let t = tables.phi_w.with_planes(|pr, pi| {
                    (
                        real_product(pr, &re) + real_product(pi, &im),
                        real_product(pr, &im) - real_product(pi, &re),
                    )
                });
                let c = product((&inverse.0, &inverse.1), (&t.0, &t.1));
                let weights: Vec<R> = bra_occupations[bra]
                    .iter()
                    .map(|&fi| -frac * wk * wkp * fi * n_j)
                    .collect();
                let scaled = (column_scaled(&c.0, &weights), column_scaled(&c.1, &weights));
                gamma.0 += real_product(&scaled.0, &c.0.transpose())
                    + real_product(&scaled.1, &c.1.transpose());
                gamma.1 += real_product(&scaled.0, &c.1.transpose())
                    - real_product(&scaled.1, &c.0.transpose());
                r_sum.0 += real_product(&scaled.0, &re.transpose())
                    + real_product(&scaled.1, &im.transpose());
                r_sum.1 += real_product(&scaled.0, &im.transpose())
                    - real_product(&scaled.1, &re.transpose());
                // The action on the bands `i` of the bra block: `-f w_k' n_j psi_j V_ji`.
                for first in (0..n).step_by(CHUNK) {
                    let width = CHUNK.min(n - first);
                    let pr = phi.0.columns(first, width).transpose();
                    let pi = phi.1.columns(first, width).transpose();
                    let v = (
                        real_product(&pr, &c.0) - real_product(&pi, &c.1),
                        real_product(&pr, &c.1) + real_product(&pi, &c.0),
                    );
                    for s in 0..parts {
                        let (ket_re, ket_im) = (&kets.values[ket][s].0, &kets.values[ket][s].1);
                        let (ar, ai) = &mut terms.action[bra * parts + s];
                        for i in 0..nu {
                            for g in 0..width {
                                let (xr, xi) = (ket_re[(first + g, j)], ket_im[(first + g, j)]);
                                let (yr, yi) = (v.0[(g, i)], v.1[(g, i)]);
                                ar[(first + g, i)] -= frac * wkp * n_j * (xr * yr - xi * yi);
                                ai[(first + g, i)] -= frac * wkp * n_j * (xr * yi + xi * yr);
                            }
                        }
                    }
                }
            }
        }
        let gamma = floor_coupling_wave(tables, &r_sum, gamma)?;
        tables.phi_w.with_planes(|pr, pi| {
            self.wave_motion((es, q), (pr, pi), (r_sum, gamma), stress, terms)
        })
    }

    /// A table weighted by the grid weights, without them.
    pub(super) fn unweighted_ref(&self, re: &DMatrix<R>, im: &DMatrix<R>) -> Planes<R> {
        let (naux, n) = (re.nrows(), self.grid.len());
        let unweight = |m: &DMatrix<R>| {
            DMatrix::from_fn(naux, n, |p, g| {
                if self.weight[g] > R::ZERO {
                    m[(p, g)] / self.weight[g]
                } else {
                    R::ZERO
                }
            })
        };
        (unweight(re), unweight(im))
    }
}

/// [`super::ri`]'s floor coupling for a Hermitian metric: the weights `Gamma` (`conj(c^P) c^Q`)
/// with the part that comes from the kept eigenvectors turning into the discarded ones. With
/// `V = U l U^dagger` and `M_PQ = sum_g w R_P conj(Phi_Q)`, kept `a` and discarded `b`,
/// `Gamma = conj(U) G U^T` with `G_ab = -(U^T M conj(U))_ab / (l_a - l_b)`.
#[allow(clippy::type_complexity)]
fn floor_coupling_wave<R: MolecularReal>(
    tables: &WaveTables<R>,
    r_sum: &Planes<R>,
    gamma: Planes<R>,
) -> Result<Planes<R>> {
    let join = |re: &DMatrix<R>, im: &DMatrix<R>| {
        Matrix::<R>::from_fn(re.nrows(), re.ncols(), |i, j| {
            Complex::new(re[(i, j)], im[(i, j)])
        })
    };
    let (values, vectors) = eigen(join(&tables.metric.0, &tables.metric.1))?;
    let top = values.iter().copied().fold(R::ZERO, R::larger);
    let floor = top * R::constant(METRIC_FLOOR);
    let naux = values.len();
    let mix = tables.phi_w.with_planes(|pr, pi| {
        join(
            &(real_product(&r_sum.0, &pr.transpose()) + real_product(&r_sum.1, &pi.transpose())),
            &(real_product(&r_sum.1, &pr.transpose()) - real_product(&r_sum.0, &pi.transpose())),
        )
    });
    let turned = vectors.transpose() * mix * vectors.conjugate();
    let mut coupling = Matrix::<R>::zeros(naux, naux);
    for a in (0..naux).filter(|&a| values[a] > floor) {
        for b in (0..naux).filter(|&b| values[b] <= floor) {
            let v = -turned[(a, b)].unscale(values[a] - values[b]);
            coupling[(a, b)] = v;
            coupling[(b, a)] = v.conj();
        }
    }
    let out = vectors.conjugate() * coupling * vectors.transpose();
    Ok((gamma.0 + out.map(|z| z.re), gamma.1 + out.map(|z| z.im)))
}
