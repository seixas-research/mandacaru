//! One Fock build of the crystal at fixed orbitals and occupations: the density and its gradient
//! at the points, the Hartree and exchange-correlation fields, the exact-exchange operators of a
//! hybrid, the energies of the density and the new Fock matrix of every block. The
//! self-consistent loop in [`super::Solid::solve_state`] calls it once per iteration; the
//! embedding calls it for fixed densities.
use super::super::{bloch::Cx, nonlocal};
use super::{hermitian, Matrix, Options, Solid};
use crate::atom_centered::gradient::xc_fields;
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;

/// The result of one Fock build.
pub(super) struct Pass<R: MolecularReal> {
    pub next: Vec<Matrix<R>>,
    pub rho: Vec<R>,
    pub v_h: Vec<R>,
    pub scalar: Vec<Vec<R>>,
    pub vector: Vec<[Vec<R>; 3]>,
    pub tau_slope: Vec<Vec<R>>,
    pub eps: Vec<R>,
    pub total_gradient: Vec<Vec<R>>,
    pub e_h: R,
    pub e_xc: R,
    pub e_exact: R,
    pub e_kin: R,
    pub e_en: R,
    pub grid_electrons: f64,
}

impl<R: MolecularReal> Solid<R> {
    /// The Fock matrices (one per block, channel-major) of the density of `coefficients` filled
    /// as `occupations` say, with the energies of that density.
    pub(super) fn fock_pass(
        &self,
        options: &Options,
        (exact, omega): (f64, f64),
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (channels, degeneracy): (usize, f64),
    ) -> Result<Pass<R>> {
        let definition = mandacaru_models::functional(&options.functional)?;
        let nonlocal_b = definition.nonlocal_b;
        let kind = definition.semilocal;
        let gradient = kind.gradient();
        let meta = kind.meta();
        let m = self.m();
        let n = self.grid.len();
        let nk = self.kpoints.len();
        let blocks = channels * nk;
        let nk_of = |b: usize| b % nk;
        let half = R::constant(0.5);
        let mut exchange_operators: Vec<Matrix<R>> = vec![];
        let mut e_exact = R::ZERO;
        if exact > 0. {
            (exchange_operators, e_exact) =
                self.exchange_matrices(coefficients, occupations, (exact, omega), degeneracy)?;
        }
        // The density and its gradient at the points.
        let mut rho_c: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; n]).collect();
        let mut grho_c: Vec<[Vec<R>; 3]> = (0..channels)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
            .collect();
        let mut tau_c: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; n]).collect();
        for b in 0..blocks {
            let (k, ch) = (nk_of(b), b / nk);
            let used: Vec<usize> = (0..m)
                .filter(|&i| occupations[b][i] > R::constant(1e-14))
                .collect();
            if used.is_empty() {
                continue;
            }
            let c = DMatrix::from_fn(m, used.len(), |a, i| coefficients[b][(a, used[i])]);
            let wk = R::constant(self.kpoints[k].weight);
            let (pr, pi) = self.bloch[k].value.bands(&c);
            for (i, &band) in used.iter().enumerate() {
                let f = wk * occupations[b][band];
                for g in 0..n {
                    rho_c[ch][g] += f * (pr[(g, i)] * pr[(g, i)] + pi[(g, i)] * pi[(g, i)]);
                }
            }
            if gradient {
                for ax in 0..3 {
                    let (dr, di) = self.bloch[k].gradient[ax].bands(&c);
                    for (i, &band) in used.iter().enumerate() {
                        let f = wk * occupations[b][band] * R::constant(2.);
                        for g in 0..n {
                            grho_c[ch][ax][g] +=
                                f * (pr[(g, i)] * dr[(g, i)] + pi[(g, i)] * di[(g, i)]);
                            if meta {
                                tau_c[ch][g] += f
                                    * R::constant(0.25)
                                    * (dr[(g, i)] * dr[(g, i)] + di[(g, i)] * di[(g, i)]);
                            }
                        }
                    }
                }
            }
        }
        // The density of a state of the space group is the average over its operations (the
        // k-points of the mesh need not all be summed to get a symmetric one).
        let sym = self.active_symmetry(options, exact);
        if let Some(sym) = sym {
            for c in 0..channels {
                average_scalar(sym, &mut rho_c[c]);
                if gradient {
                    average_vector(sym, &mut grho_c[c]);
                }
                if meta {
                    average_scalar(sym, &mut tau_c[c]);
                }
            }
        }
        let rho: Vec<R> = (0..n)
            .map(|g| rho_c.iter().map(|r| r[g]).fold(R::ZERO, |a, b| a + b))
            .collect();
        // The potentials.
        let (v_map, v_adjoint) = match sym {
            Some(sym) => (
                self.es.hartree_sym(&self.grid, sym, &rho)?,
                self.es.hartree_adjoint_sym(&self.grid, sym, &rho)?,
            ),
            None => (
                self.es.hartree(&self.grid, &rho)?,
                self.es.hartree_adjoint(&self.grid, &rho)?,
            ),
        };
        let v_h: Vec<R> = v_map
            .iter()
            .zip(&v_adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect();
        let grid_electrons = (0..n).map(|g| self.weight[g] * rho[g]).sum::<R>().report();
        let e_h: R = (0..n).map(|g| self.weight[g] * rho[g] * v_h[g]).sum::<R>() * half;
        let (rho_s, grho_s): (Vec<Vec<R>>, Vec<[Vec<R>; 3]>) = if channels == 1 {
            (
                vec![rho.iter().map(|r| *r * half).collect()],
                if gradient {
                    vec![std::array::from_fn(|a| {
                        grho_c[0][a].iter().map(|v| *v * half).collect()
                    })]
                } else {
                    vec![]
                },
            )
        } else {
            (
                rho_c.clone(),
                if gradient { grho_c.clone() } else { vec![] },
            )
        };
        let tau_s: Vec<Vec<R>> = if !meta {
            vec![]
        } else if channels == 1 {
            vec![tau_c[0].iter().map(|t| *t * half).collect()]
        } else {
            tau_c.clone()
        };
        let (mut e_xc, mut scalar, mut vector, tau_slope, mut eps) =
            xc_fields(&options.functional, &self.weight, &rho_s, &grho_s, &tau_s)?;
        // The rVV10 pair sum over the lattice images: its energy, its fields and its share of
        // the energy per unit weight.
        let mut total_gradient: Vec<Vec<R>> = vec![];
        if let Some(b) = nonlocal_b {
            let total: Vec<Vec<R>> = (0..3)
                .map(|a| {
                    (0..n)
                        .map(|g| grho_c.iter().map(|c| c[a][g]).sum::<R>())
                        .collect()
                })
                .collect();
            let sigma: Vec<R> = (0..n)
                .map(|g| (0..3).map(|a| total[a][g] * total[a][g]).sum())
                .collect();
            let nl = nonlocal::evaluate(
                &self.grid.points,
                &self.weight,
                (&rho, &sigma),
                (b, R::WEIGHT_CUTOFF),
                (&self.grid.cell, options.nonlocal_reach),
            );
            e_xc += nl.energy;
            for c in 0..channels {
                for g in 0..n {
                    scalar[c][g] += nl.density[g];
                    for (a, t) in total.iter().enumerate() {
                        vector[c][a][g] += R::constant(2.) * nl.sigma[g] * t[g];
                    }
                }
            }
            for g in 0..n {
                eps[g] += nl.weight_derivative[g];
            }
            total_gradient = total;
        }
        let v_eff: Vec<Vec<R>> = (0..channels)
            .map(|c| {
                (0..n)
                    .map(|g| (v_h[g] + scalar[c][g]) * self.weight[g])
                    .collect()
            })
            .collect();
        let field: Vec<Option<[Vec<R>; 3]>> = (0..channels)
            .map(|c| {
                gradient.then(|| {
                    std::array::from_fn(|a| {
                        (0..n).map(|g| vector[c][a][g] * self.weight[g]).collect()
                    })
                })
            })
            .collect();
        // The energy of the density just diagonalized.
        let (mut e_kin, mut e_en) = (R::ZERO, R::ZERO);
        for b in 0..blocks {
            let k = nk_of(b);
            let wk = R::constant(self.kpoints[k].weight);
            for (i, f) in occupations[b].iter().enumerate() {
                if *f <= R::constant(1e-14) {
                    continue;
                }
                let c = coefficients[b].column(i);
                let t = (c.adjoint() * &self.kinetic[k] * c)[(0, 0)].re;
                let v = (c.adjoint() * &self.nuclear[k] * c)[(0, 0)].re;
                e_kin += wk * *f * t;
                e_en += wk * *f * v;
            }
        }
        let mut next = vec![];
        for blk in 0..blocks {
            let (k, ch) = (nk_of(blk), blk / nk);
            let b = &self.bloch[k];
            let mut f =
                &self.kinetic[k] + &self.nuclear[k] + Cx::cross(&b.value, &b.value, &v_eff[ch]);
            if let Some(u) = &field[ch] {
                let grad = Cx::combine(&b.gradient, u);
                f += Cx::cross(&b.value, &grad, &vec![R::ONE; n]);
                f += Cx::cross(&grad, &b.value, &vec![R::ONE; n]);
            }
            if meta {
                let w: Vec<R> = (0..n)
                    .map(|g| half * tau_slope[ch][g] * self.weight[g])
                    .collect();
                for ax in 0..3 {
                    f += Cx::cross(&b.gradient[ax], &b.gradient[ax], &w);
                }
            }
            if exact > 0. {
                f += &exchange_operators[blk];
            }
            next.push(hermitian(&f));
        }

        Ok(Pass {
            next,
            rho,
            v_h,
            scalar,
            vector,
            tau_slope,
            eps,
            total_gradient,
            e_h,
            e_xc,
            e_exact,
            e_kin,
            e_en,
            grid_electrons,
        })
    }
}

/// `f(r) -> (1/|G|) sum_g f(g r)` for a scalar field at the points.
fn average_scalar<R: MolecularReal>(sym: &super::super::grid::Symmetric, f: &mut [R]) {
    let inverse = R::constant(1. / sym.len() as f64);
    let source = f.to_vec();
    f.iter_mut().enumerate().for_each(|(p, v)| {
        let mut total = R::ZERO;
        for perm in &sym.perm {
            total += source[perm[p] as usize];
        }
        *v = total * inverse;
    });
}

/// The same for a gradient field: `(grad f)_sym(r) = (1/|G|) sum_g S_g^T (grad f)(g r)`.
fn average_vector<R: MolecularReal>(sym: &super::super::grid::Symmetric, f: &mut [Vec<R>; 3]) {
    let inverse = R::constant(1. / sym.len() as f64);
    let source = f.clone();
    for a in 0..3 {
        for p in 0..f[a].len() {
            let mut total = R::ZERO;
            for (perm, s) in sym.perm.iter().zip(&sym.rotations) {
                let q = perm[p] as usize;
                for b in 0..3 {
                    total += R::constant(s[b][a]) * source[b][q];
                }
            }
            f[a][p] = total * inverse;
        }
    }
}
