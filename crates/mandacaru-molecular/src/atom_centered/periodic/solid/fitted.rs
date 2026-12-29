//! The density-fitted two-electron integrals of a quantum method on a crystal (the Gamma
//! supercell): one definition read by the Hartree-Fock reference (Coulomb and exchange), by the
//! model's two-body tensor and by the variational force. With `T^P_ab = (ab|chi_P)` the integrals
//! are `(ab|cd) ~ sum_PQ T^P_ab (V^-1)_PQ T^Q_cd` for the Coulomb-metric fit (RI-V) and
//! `sum_PQ C^P_ab V_PQ C^Q_cd` with the local coefficients `C^P_ab` for the localized one (RI-LVL,
//! [`super::super::ri_local`]), as on a molecule. The unfitted route does not come here.
//!
//! The force of the variational energy `sum_k lambda_k (X_k|X_k) / 2` of fixed densities `X_k`
//! is the derivative of the fitted form: with `c = X . C` the fit of `X` and `e^P = lambda
//! V_AB^-1 (X (V c)_P)` (`lambda z_P X`, `z = V^-1 (X . T)`, for RI-V),
//! `dE = sum e^P dT^P - sum Gamma_PQ dV_PQ / 2`, the grid functions of [`Solid::fit_finish`].
use super::{Matrix, Solid, State};
use crate::atom_centered::periodic::{exchange::Terms, ri::Tables};
use crate::atom_centered::ri_gradient::compensated_residual;
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{gemm::real_product, product, Buffer, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The Coulomb term a fitted crystal's Hartree-Fock takes: a potential at the grid points
/// (RI-V) or a matrix on the basis (RI-LVL), and the energy.
pub(super) struct FittedCoulomb<R> {
    pub potential: Vec<R>,
    pub matrix: Option<Matrix<R>>,
    pub energy: R,
}

impl<R: MolecularReal> Solid<R> {
    /// The solid whose Coulomb term and two-body tensor are those of its density fit (no change
    /// without one).
    pub(crate) fn with_fitted_coulomb(mut self) -> Self {
        self.fit_coulomb = self.fit.is_some();
        self
    }

    /// The Coulomb metric of the auxiliary functions.
    pub(in crate::atom_centered::periodic) fn fit_metric(&self, tables: &Tables<R>) -> DMatrix<R> {
        let raw = real_product(&tables.chi, &tables.phi_w.transpose());
        (&raw + raw.transpose()) * R::constant(0.5)
    }

    /// `z V = d` (rows of `d` over the auxiliary functions) from the inverse of the RI-V metric,
    /// corrected in float32 by two error-free residuals.
    fn fit_solve(&self, tables: &Tables<R>, d: &DMatrix<R>) -> DMatrix<R> {
        let mut z = real_product(d, &tables.inverse);
        if std::mem::size_of::<R>() == 4 {
            let metric = self.fit_metric(tables);
            for _ in 0..2 {
                let residual = compensated_residual(d, &z, &metric);
                z += real_product(&residual, &tables.inverse);
            }
        }
        z
    }

    /// The fitted Coulomb term of the density `rho` (at the points) of `coefficients` filled as
    /// `occupations` say.
    pub(super) fn fitted_coulomb(
        &self,
        rho: &[R],
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
    ) -> Result<FittedCoulomb<R>> {
        let tables = self.fit_tables(0.)?;
        let (n, m) = (self.grid.len(), self.m());
        let half = R::constant(0.5);
        if !self.fit_is_local() {
            let density = DMatrix::from_column_slice(n, 1, rho);
            let d = real_product(&tables.phi_w, &density).transpose();
            let z = self.fit_solve(&tables, &d);
            let energy = half
                * d.iter()
                    .zip(z.iter())
                    .fold(R::ZERO, |sum, (&a, &b)| sum + a * b);
            let potential = real_product(&z, &tables.phi);
            return Ok(FittedCoulomb {
                potential: potential.iter().copied().collect(),
                matrix: None,
                energy,
            });
        }
        let (_, c) = self.local_integrals(&tables)?;
        let mut density = DMatrix::<R>::zeros(m, m);
        for (cb, occupation) in coefficients.iter().zip(occupations) {
            for (i, &f) in occupation.iter().enumerate() {
                if f.mag() > R::constant(1e-14) {
                    let column = cb.column(i);
                    density += (column * column.adjoint()).map(|z| z.re) * f;
                }
            }
        }
        let fit = DMatrix::from_fn(c.len(), 1, |p, _| c[p].dot(&density));
        let image = real_product(&self.fit_metric(&tables), &fit);
        let mut matrix = DMatrix::<R>::zeros(m, m);
        for (p, cp) in c.iter().enumerate() {
            matrix += cp * image[(p, 0)];
        }
        let energy = half * fit.dot(&image);
        Ok(FittedCoulomb {
            potential: vec![R::ZERO; n],
            matrix: Some(matrix.map(|v| Complex::new(v, R::ZERO))),
            energy,
        })
    }

    /// The fitted three-center integrals `V C` of the localized fit, which make its exchange
    /// `sum C D V C` (the integrals `C V C` of the model).
    pub(in crate::atom_centered::periodic) fn fitted_local_partner(
        &self,
        tables: &Tables<R>,
        c: &[DMatrix<R>],
    ) -> Vec<DMatrix<R>> {
        let metric = self.fit_metric(tables);
        let m = self.m();
        let flat = DMatrix::from_fn(c.len(), m * m, |p, k| c[p][(k % m, k / m)]);
        let image = real_product(&metric, &flat);
        (0..c.len())
            .map(|p| DMatrix::from_fn(m, m, |a, b| image[(p, a + m * b)]))
            .collect()
    }

    /// [`Solid::pair_tensor`] of the fitted integrals.
    pub(super) fn fitted_pair_tensor(
        &self,
        ctx: &Context,
        c: &Matrix<R>,
    ) -> Result<Buffer<Complex<R>>> {
        let tables = self.fit_tables(0.)?;
        let (m, n, naux) = (c.ncols(), self.grid.len(), tables.chi.nrows());
        let _memory = ctx.reserve((6 * naux * m * m + 2 * n * m * m) * std::mem::size_of::<R>())?;
        // The real and imaginary parts of the two factors, `naux x m^2` over the pairs `p r`.
        let (left, right) = if self.fit_is_local() {
            let (_, coefficients) = self.local_integrals(&tables)?;
            // Spinors (`2m` rows) add the two spin components.
            let pairs: Vec<Matrix<R>> = coefficients
                .iter()
                .map(|cp| {
                    let cp = cp.map(|v| Complex::new(v, R::ZERO));
                    let mut pair = Matrix::<R>::zeros(m, m);
                    for s in 0..c.nrows() / self.m() {
                        let block = c.rows(s * self.m(), self.m()).into_owned();
                        pair += block.adjoint() * &cp * &block;
                    }
                    pair
                })
                .collect();
            let re = DMatrix::from_fn(naux, m * m, |p, k| pairs[p][(k / m, k % m)].re);
            let im = DMatrix::from_fn(naux, m * m, |p, k| pairs[p][(k / m, k % m)].im);
            let metric = self.fit_metric(&tables);
            let right = (real_product(&metric, &re), real_product(&metric, &im));
            ((re, im), right)
        } else {
            let blocks = self.spin_bands(c);
            let mut re = DMatrix::<R>::zeros(n, m * m);
            let mut im = DMatrix::<R>::zeros(n, m * m);
            for (pr, pi) in &blocks {
                for k in 0..m * m {
                    let (p, r) = (k / m, k % m);
                    for g in 0..n {
                        re[(g, k)] += pr[(g, p)] * pr[(g, r)] + pi[(g, p)] * pi[(g, r)];
                        im[(g, k)] += pr[(g, p)] * pi[(g, r)] - pi[(g, p)] * pr[(g, r)];
                    }
                }
            }
            let re = real_product(&tables.phi_w, &re);
            let im = real_product(&tables.phi_w, &im);
            let solve = |x: &DMatrix<R>| self.fit_solve(&tables, &x.transpose()).transpose();
            let right = (solve(&re), solve(&im));
            ((re, im), right)
        };
        let (lr, li) = (left.0.transpose(), left.1.transpose());
        let re = real_product(&lr, &right.0) - real_product(&li, &right.1);
        let im = real_product(&lr, &right.1) + real_product(&li, &right.0);
        let mut two = ctx.allocate::<Complex<R>>(product(&[m, m, m, m])?)?;
        let values = two.as_mut_slice();
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        // `<pq|rs> = (pr|qs)`, symmetric in the two pairs to rounding.
                        let (a, b) = (p * m + r, q * m + s);
                        values[((p * m + q) * m + r) * m + s] = Complex::new(
                            (re[(a, b)] + re[(b, a)]) * R::constant(0.5),
                            (im[(a, b)] + im[(b, a)]) * R::constant(0.5),
                        );
                    }
                }
            }
        }
        Ok(two)
    }

    /// The gradient terms of the fitted forms `sum_k lambda_k (X_k|X_k) / 2`, one entry per form
    /// (`states[k]` its pseudo-state, whose bands the sweep reads): the action on the basis
    /// functions of each, and on the first the terms of them all that the sweep does not build.
    pub(super) fn fitted_form_terms(
        &self,
        forms: &[(R, DMatrix<R>)],
        states: &[State<R>],
        stress: bool,
    ) -> Result<Vec<Terms<R>>> {
        if forms.len() != states.len() {
            return Err(invalid("every Coulomb form has its pseudo-state"));
        }
        if forms.is_empty() {
            return Ok(vec![]);
        }
        let tables = self.fit_tables(0.)?;
        let (m, n, naux) = (self.m(), self.grid.len(), tables.chi.nrows());
        let atoms = self.grid.rules.len();
        let _memory = self.ctx.reserve(
            (3 * naux * m * m + 2 * naux * n + (forms.len() + 2) * n * m)
                * std::mem::size_of::<R>(),
        )?;
        let chi = self.bloch_k(0).value.re.clone();
        let local = self.fit_is_local();
        let coefficients = if local {
            self.local_integrals(&tables)?.1
        } else {
            vec![]
        };
        let flat = |mats: &[DMatrix<R>]| -> DMatrix<R> {
            DMatrix::from_fn(naux, m * m, |p, k| mats[p][(k % m, k / m)])
        };
        let metric = self.fit_metric(&tables);
        let mut r_sum = DMatrix::<R>::zeros(naux, n);
        let mut gamma = DMatrix::<R>::zeros(naux, naux);
        let mut actions = Vec::with_capacity(forms.len());
        for (lambda, x) in forms {
            let x = (x + x.transpose()) * R::constant(0.5);
            let duals: Vec<DMatrix<R>> = if local {
                let fit = DMatrix::from_fn(naux, 1, |p, _| coefficients[p].dot(&x));
                let image = real_product(&metric, &fit);
                let mats: Vec<DMatrix<R>> =
                    (0..naux).map(|p| &x * (*lambda * image[(p, 0)])).collect();
                let duals = self.local_solve(&tables, &mats)?;
                let cross = real_product(&flat(&duals), &flat(&coefficients).transpose());
                gamma += &cross + cross.transpose() - &fit * fit.transpose() * *lambda;
                duals
            } else {
                let product = real_product(&x, &chi);
                let rho = DMatrix::from_fn(n, 1, |g, _| chi.column(g).dot(&product.column(g)));
                let d = real_product(&tables.phi_w, &rho).transpose();
                let z = self.fit_solve(&tables, &d);
                gamma += z.transpose() * &z * *lambda;
                (0..naux).map(|p| &x * (*lambda * z[(0, p)])).collect()
            };
            let mut action = DMatrix::<R>::zeros(n, m);
            for (p, dual) in duals.iter().enumerate() {
                let y = real_product(dual, &chi);
                for g in 0..n {
                    let mut sum = R::ZERO;
                    for mu in 0..m {
                        sum += chi[(mu, g)] * y[(mu, g)];
                        action[(g, mu)] += tables.phi[(p, g)] * y[(mu, g)];
                    }
                    r_sum[(p, g)] += sum;
                }
            }
            actions.push(action);
        }
        let mut shared = Some(self.fit_finish(
            &tables,
            self.exchange_es(0.),
            (r_sum, gamma),
            (vec![], None),
            (vec![R::ZERO; n], [[R::ZERO; 3]; 3]),
            None,
            stress,
        )?);
        Ok(actions
            .into_iter()
            .zip(states)
            .map(|(action, state)| {
                let used = state.occupations[0]
                    .iter()
                    .filter(|f| f.mag() > R::constant(1e-14))
                    .count();
                let mut terms = shared.take().unwrap_or_else(|| Terms {
                    action: vec![],
                    density: vec![R::ZERO; n],
                    field: vec![vec![[R::ZERO; 3]; n]; atoms],
                    virial: [[R::ZERO; 3]; 3],
                    direct: vec![[R::ZERO; 3]; atoms],
                    direct_virial: [[R::ZERO; 3]; 3],
                    ao: None,
                    ao_im: None,
                });
                terms.action = vec![(DMatrix::zeros(n, used), DMatrix::zeros(n, used))];
                terms.ao = Some(vec![action]);
                terms
            })
            .collect())
    }
}
