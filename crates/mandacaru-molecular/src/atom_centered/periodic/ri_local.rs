//! The localized density fit (RI-LVL) of the exact exchange of a crystal at the Gamma point. The
//! pair density `chi_mu chi_nu` of two basis functions on the atoms `A` and `B` of the cell is
//! fitted by the auxiliary functions of `A` and `B` only (the images of those atoms included, as
//! the functions are summed over the lattice), in the Coulomb metric of that set:
//! `c_{mu nu} = V_AB^{-1} T_{mu nu}`, and the exchange is `K_{mu sigma} = -f sum_{nu lambda}
//! D_{nu lambda} sum_P c^P_{mu nu} T^P_{lambda sigma}` with the exact three-center integrals of
//! the second pair. The fit is not variational in the coefficients (the energy is not stationary
//! in `c`), so the derivative carries the local solve of the dual coefficients
//! `d = V_AB^{-1} dE/dc`: `dE = sum e^P_{mu nu} dT^P_{mu nu} - sum Gamma_PQ dV_PQ` with
//! `e = d + dE/dT` and `Gamma_PQ = sum d^P c^Q`, which the grid functions of
//! [`Solid::fit_finish`] take like those of the Coulomb-metric fit.
use super::{
    exchange::{madelung, Terms},
    grid::Symmetric,
    ri::{Tables, METRIC_FLOOR},
    solid::{Solid, State},
};
use crate::atom_centered::engine::column_scaled;
use crate::atom_centered::ri::inverse_root_above;
use crate::atom_centered::ri_gradient::compensated_residual;
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{gemm::real_product, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The points of one run of the float32 [`point_sum`].
const POINT_RUN: usize = 128;

/// `a b^T` of two `m x n` matrices of values at the `n` points. The localized fit is not
/// variational, so the rounding of its three-center integrals enters the energy at first order: in
/// float32 the points are summed in runs of [`POINT_RUN`], joined by two-sums whose lost parts are
/// kept apart and added at the end.
fn point_sum<R: MolecularReal>(a: &DMatrix<R>, b: &DMatrix<R>) -> DMatrix<R> {
    if std::mem::size_of::<R>() != 4 {
        return real_product(a, &b.transpose());
    }
    let n = a.ncols();
    let mut sum = DMatrix::<R>::zeros(a.nrows(), b.nrows());
    let mut lost = sum.clone();
    for first in (0..n).step_by(POINT_RUN) {
        let length = POINT_RUN.min(n - first);
        let part = real_product(
            &a.columns(first, length).into_owned(),
            &b.columns(first, length).transpose(),
        );
        for ((s, l), &p) in sum.iter_mut().zip(lost.iter_mut()).zip(part.iter()) {
            let total = *s + p;
            let back = total - *s;
            *l += (*s - (total - back)) + (p - back);
            *s = total;
        }
    }
    sum + lost
}

/// The auxiliary functions of the atom pair `(A, B)` and the inverse of their Coulomb metric.
pub(super) struct LocalBlock<R> {
    pub idx: Vec<usize>,
    pub inverse: DMatrix<R>,
}

/// The local blocks of the atom pairs `a <= b` (index `a * atoms + b`; `None` for a pair whose
/// atoms have no auxiliary function).
pub(super) fn local_blocks<R: MolecularReal>(
    metric: &DMatrix<R>,
    atom: &[usize],
    atoms: usize,
) -> Result<Vec<Option<LocalBlock<R>>>> {
    let by_atom: Vec<Vec<usize>> = (0..atoms)
        .map(|a| (0..atom.len()).filter(|&p| atom[p] == a).collect())
        .collect();
    let mut blocks = Vec::with_capacity(atoms * atoms);
    for a in 0..atoms {
        for b in 0..atoms {
            if b < a {
                blocks.push(None);
                continue;
            }
            let mut idx = by_atom[a].clone();
            if b != a {
                idx.extend(&by_atom[b]);
            }
            if idx.is_empty() {
                blocks.push(None);
                continue;
            }
            let sub = DMatrix::from_fn(idx.len(), idx.len(), |i, j| metric[(idx[i], idx[j])]);
            // The map of a crystal is the mean of the Hartree map and its adjoint, so the blocks
            // have the soft modes of the whole metric ([`super::ri::METRIC_FLOOR`]): a Cholesky factor
            // would keep them or not as the positions change.
            let root = inverse_root_above(sub, R::constant(METRIC_FLOOR))?;
            let inverse = real_product(&root, &root.transpose());
            blocks.push(Some(LocalBlock { idx, inverse }));
        }
    }
    Ok(blocks)
}

impl<R: MolecularReal> Solid<R> {
    /// Whether the fit of this solid is the localized one of one k-point.
    pub(super) fn fit_is_local(&self) -> bool {
        self.fit.as_ref().is_some_and(|f| f.local) && !self.fit_on_mesh()
    }

    /// The basis functions of every atom.
    pub(super) fn functions_by_atom(&self) -> Vec<Vec<usize>> {
        let mut by_atom = vec![vec![]; self.grid.rules.len()];
        for (o, &a) in self.function_atom.iter().enumerate() {
            by_atom[a].push(o);
        }
        by_atom
    }

    /// The matrices `out^P` (`m x m`) of the local solve of `mats^P`: for every pair of functions
    /// on the atoms `A` and `B`, the vector over the auxiliary functions of `A` and `B` is
    /// multiplied by the inverse metric of that set; entries outside the set are zero.
    pub(super) fn local_solve(
        &self,
        tables: &Tables<R>,
        mats: &[DMatrix<R>],
    ) -> Result<Vec<DMatrix<R>>> {
        let m = self.m();
        let atoms = self.grid.rules.len();
        let by_atom = self.functions_by_atom();
        let mut out = vec![DMatrix::<R>::zeros(m, m); mats.len()];
        // float32: the product with the inverse of a block metric loses the small fit
        // coefficients, so it is corrected twice on an error-free residual (as on a molecule).
        let metric = (std::mem::size_of::<R>() == 4).then(|| self.fit_metric(tables));
        for a in 0..atoms {
            for b in a..atoms {
                let Some(block) = &tables.local[a * atoms + b] else {
                    continue;
                };
                let pairs: Vec<(usize, usize)> = by_atom[a]
                    .iter()
                    .flat_map(|&mu| by_atom[b].iter().map(move |&nu| (mu, nu)))
                    .collect();
                if pairs.is_empty() {
                    continue;
                }
                let gathered = DMatrix::from_fn(block.idx.len(), pairs.len(), |k, c| {
                    mats[block.idx[k]][pairs[c]]
                });
                let mut solved = real_product(&block.inverse, &gathered);
                if let Some(metric) = &metric {
                    let n = block.idx.len();
                    let local = DMatrix::from_fn(n, n, |i, j| metric[(block.idx[i], block.idx[j])]);
                    let target = gathered.transpose();
                    for _ in 0..2 {
                        let residual = compensated_residual(&target, &solved.transpose(), &local);
                        solved += real_product(&block.inverse, &residual.transpose());
                    }
                }
                for (k, &p) in block.idx.iter().enumerate() {
                    for (c, &(mu, nu)) in pairs.iter().enumerate() {
                        out[p][(mu, nu)] = solved[(k, c)];
                        out[p][(nu, mu)] = solved[(k, c)];
                    }
                }
            }
        }
        Ok(out)
    }

    /// The three-center integrals `T^P_{mu nu} = int w Phi_P chi_mu chi_nu` and the local fit
    /// coefficients `C^P_{mu nu}`.
    pub(super) fn local_integrals(
        &self,
        tables: &Tables<R>,
    ) -> Result<(Vec<DMatrix<R>>, Vec<DMatrix<R>>)> {
        let bloch0 = self.bloch_k(0);
        if bloch0.value.im.is_some() {
            return Err(invalid(
                "the localized density fit (ri-lvl) of a crystal is built at the Gamma point (the mesh 1x1x1 without a shift)",
            ));
        }
        let chi = &bloch0.value.re;
        let naux = tables.phi.nrows();
        let t: Vec<DMatrix<R>> = (0..naux)
            .map(|p| {
                let w: Vec<R> = tables.phi_w.row(p).iter().copied().collect();
                point_sum(&column_scaled(chi, &w), chi)
            })
            .collect();
        let c = self.local_solve(tables, &t)?;
        Ok((t, c))
    }

    /// The density matrix of a block: `sum_j n_j c_j c_j^dagger` (`n_j = f_j / degeneracy`).
    pub(super) fn local_density(
        c: &Matrix<R>,
        occupation: &[R],
        used: &[usize],
        degeneracy: R,
    ) -> Matrix<R> {
        let m = c.nrows();
        let mut d = Matrix::<R>::zeros(m, m);
        for &j in used {
            let nj = occupation[j] / degeneracy;
            d += c.column(j) * c.column(j).adjoint() * Complex::new(nj, R::ZERO);
        }
        d
    }

    /// The exchange operator of the localized fit on the basis (AO matrix, not Hermitized) of one
    /// block, from the integrals of [`Self::local_integrals`].
    pub(super) fn fit_local_block(
        &self,
        (t, c): (&[DMatrix<R>], &[DMatrix<R>]),
        density: &Matrix<R>,
        fraction: R,
    ) -> Matrix<R> {
        let m = self.m();
        let dr = density.map(|z| z.re);
        let di = density.map(|z| z.im);
        let mut kre = DMatrix::<R>::zeros(m, m);
        let mut kim = DMatrix::<R>::zeros(m, m);
        for (tp, cp) in t.iter().zip(c) {
            kre += real_product(cp, &real_product(&dr, tp));
            kim += real_product(cp, &real_product(&di, tp));
        }
        Matrix::<R>::from_fn(m, m, |a, b| {
            Complex::new(-fraction * kre[(a, b)], -fraction * kim[(a, b)])
        })
    }

    /// [`Self::exchange_matrices`] by the localized fit: the Hermitian operators on the basis and
    /// the exchange energy.
    pub(super) fn fit_local_matrices(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let tables = self.fit_tables(omega)?;
        let (mut t, c) = self.local_integrals(&tables)?;
        if self.fit_coulomb {
            t = self.fitted_local_partner(&tables, &c);
        }
        let vm = if omega > 0. {
            0.
        } else {
            madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let frac = R::constant(fraction);
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for (b, cb) in coefficients.iter().enumerate() {
            let used = self.used_bands(&occupations[b]);
            let d = Self::local_density(cb, &occupations[b], &used, R::constant(degeneracy));
            let mut op = self.fit_local_block((&t, &c), &d, frac);
            // The potential of an isolated hole: `v_M S D S` (a constant per unit overlap).
            let s = self.one_body(b % self.kpoints.len()).0;
            op += (s * &d * s) * Complex::new(frac * R::constant(vm), R::ZERO);
            let hermitian =
                (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
            for &i in &used {
                let ci = cb.column(i);
                energy += R::constant(0.5)
                    * occupations[b][i]
                    * (ci.adjoint() * &hermitian * ci)[(0, 0)].re;
            }
            matrices.push(hermitian);
        }
        Ok((matrices, energy))
    }

    /// [`Self::exchange_terms`] by the localized fit.
    pub(super) fn fit_local_terms(
        &self,
        state: &State<R>,
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        let degeneracy = R::constant(state.degeneracy);
        let blocks: Vec<LocalInput<R>> = state
            .coefficients
            .iter()
            .enumerate()
            .map(|(b, cb)| {
                let occ_all = &state.occupations[b];
                let used = self.used_bands(occ_all);
                let cu = DMatrix::from_fn(cb.nrows(), used.len(), |a, i| cb[(a, used[i])]);
                LocalInput {
                    densities: vec![Self::local_density(cb, occ_all, &used, degeneracy)],
                    bands: vec![self.bloch_k(0).value.bands(&cu)],
                    occupations: used.iter().map(|&j| occ_all[j]).collect(),
                }
            })
            .collect();
        self.fit_local_terms_of(
            &blocks,
            (
                state.exchange_fraction,
                state.exchange_omega,
                state.degeneracy,
            ),
            sweep,
            stress,
        )
    }

    /// The terms of the localized fit of the density blocks of `blocks` (see [`LocalInput`]);
    /// `degeneracy` is the spin degeneracy of the occupations (1 for a spinor).
    pub(super) fn fit_local_terms_of(
        &self,
        blocks: &[LocalInput<R>],
        (fraction, omega, degeneracy): (f64, f64, f64),
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        let n = self.grid.len();
        let m = self.m();
        let frac = R::constant(fraction);
        let degeneracy = R::constant(degeneracy);
        let es = self.exchange_es(omega);
        let tables = self.fit_tables(omega)?;
        let naux = tables.phi.nrows();
        let (vm, vir1) = if omega > 0. {
            (0., [[0.; 3]; 3])
        } else {
            madelung(&self.grid.cell, &self.es.gvectors)
        };
        let (t, c) = self.local_integrals(&tables)?;
        let bloch0 = self.bloch_k(0);
        let chi = &bloch0.value.re;
        let mut density = vec![R::ZERO; n];
        let mut virial = [[R::ZERO; 3]; 3];
        let mut action = vec![];
        let mut ao = vec![];
        let mut r_sum = DMatrix::<R>::zeros(naux, n);
        let mut gamma_dual = DMatrix::<R>::zeros(naux, naux);
        let half = R::constant(0.5);
        for block in blocks {
            let nu = block.occupations.len();
            // `u^P = -1/2 f g sum_{s s'} (X T^P X^T)` over the real and imaginary parts of the
            // spin blocks `X` of the density matrix (`Dr T Dr - Di T Di` for one block), and the
            // part of `dE/dT` that the coefficient `c` carries is the same of `C^P`.
            let scale = -half * frac * degeneracy;
            let conjugate = |x: &DMatrix<R>| -> DMatrix<R> {
                let mut sum = DMatrix::<R>::zeros(m, m);
                for d in &block.densities {
                    let (dr, di) = (d.map(|z| z.re), d.map(|z| z.im));
                    sum += real_product(&dr, &real_product(x, &dr.transpose()))
                        + real_product(&di, &real_product(x, &di.transpose()));
                }
                sum * scale
            };
            let u: Vec<DMatrix<R>> = t.iter().map(conjugate).collect();
            let dual = self.local_solve(&tables, &u)?;
            let mut x = DMatrix::<R>::zeros(n, m);
            for p in 0..naux {
                let e = &dual[p] + conjugate(&c[p]);
                let y = real_product(&e, chi);
                for g in 0..n {
                    let mut sum = R::ZERO;
                    for mu in 0..m {
                        sum += chi[(mu, g)] * y[(mu, g)];
                        x[(g, mu)] += tables.phi[(p, g)] * y[(mu, g)];
                    }
                    r_sum[(p, g)] += sum;
                }
            }
            // `Gamma'_PQ = sum_{mu nu} d^P_{mu nu} c^Q_{mu nu}`.
            let flat = |mats: &[DMatrix<R>]| -> DMatrix<R> {
                DMatrix::from_fn(naux, m * m, |p, k| mats[p][(k % m, k / m)])
            };
            gamma_dual += real_product(&flat(&dual), &flat(&c).transpose());
            ao.push(x);
            // The isolated-hole constant: a potential v_M per unit overlap of band j.
            let mut ar: Vec<DMatrix<R>> = vec![DMatrix::<R>::zeros(n, nu); block.bands.len()];
            let mut ai = ar.clone();
            for (ji, &occupation) in block.occupations.iter().enumerate() {
                let nj = occupation / degeneracy;
                let weight = frac * R::constant(vm) * nj;
                for g in 0..n {
                    let mut norm = R::ZERO;
                    for (s, (pr, pi)) in block.bands.iter().enumerate() {
                        ar[s][(g, ji)] += weight * pr[(g, ji)];
                        ai[s][(g, ji)] += weight * pi[(g, ji)];
                        norm += pr[(g, ji)] * pr[(g, ji)] + pi[(g, ji)] * pi[(g, ji)];
                    }
                    density[g] += occupation * weight * norm;
                }
                if stress {
                    for p in 0..3 {
                        for q in 0..3 {
                            virial[p][q] += frac * occupation * nj * R::constant(vir1[p][q]);
                        }
                    }
                }
            }
            action.extend(ar.into_iter().zip(ai));
        }
        let gamma_pq = &gamma_dual + gamma_dual.transpose();
        self.fit_finish(
            &tables,
            es,
            (r_sum, gamma_pq),
            (action, Some(ao)),
            (density, virial),
            sweep,
            stress,
        )
    }

    /// [`Self::spinor_exchange_matrices`] by the localized fit: the Hermitian `2m x 2m` operators on
    /// the spinor basis and the exchange energy. The spin block `(s, s')` of the density matrix
    /// carries the exchange block `(s, s')`.
    pub(super) fn spinor_fit_local_matrices(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let tables = self.fit_tables(omega)?;
        let (mut t, c) = self.local_integrals(&tables)?;
        if self.fit_coulomb {
            t = self.fitted_local_partner(&tables, &c);
        }
        let vm = if omega > 0. {
            0.
        } else {
            madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let frac = R::constant(fraction);
        let m = self.m();
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for (b, cb) in coefficients.iter().enumerate() {
            let used = self.used_bands(&occupations[b]);
            let d = Self::local_density(cb, &occupations[b], &used, R::ONE);
            let mut op = Matrix::<R>::zeros(2 * m, 2 * m);
            for (s, sp) in SPIN_BLOCKS {
                let block = d.view((s * m, sp * m), (m, m)).into_owned();
                op.view_mut((s * m, sp * m), (m, m))
                    .copy_from(&self.fit_local_block((&t, &c), &block, frac));
            }
            // The potential of an isolated hole: `v_M S D S` on both components.
            let one = self.one_body(b % self.kpoints.len()).0;
            let mut s2 = Matrix::<R>::zeros(2 * m, 2 * m);
            s2.view_mut((0, 0), (m, m)).copy_from(one);
            s2.view_mut((m, m), (m, m)).copy_from(one);
            op += (&s2 * &d * &s2) * Complex::new(frac * R::constant(vm), R::ZERO);
            let hermitian =
                (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
            for &i in &used {
                let ci = cb.column(i);
                energy += R::constant(0.5)
                    * occupations[b][i]
                    * (ci.adjoint() * &hermitian * ci)[(0, 0)].re;
            }
            matrices.push(hermitian);
        }
        Ok((matrices, energy))
    }

    /// [`Self::spinor_exchange_terms`] by the localized fit.
    pub(super) fn spinor_fit_local_terms(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        let m = self.m();
        let blocks: Vec<LocalInput<R>> = coefficients
            .iter()
            .enumerate()
            .map(|(b, c)| {
                let used = self.used_bands(&occupations[b]);
                let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
                let part = |s: usize| {
                    let half = DMatrix::from_fn(m, used.len(), |a, i| cu[(s * m + a, i)]);
                    self.bloch_k(b).value.bands(&half)
                };
                let d = Self::local_density(c, &occupations[b], &used, R::ONE);
                LocalInput {
                    densities: SPIN_BLOCKS
                        .iter()
                        .map(|&(s, sp)| d.view((s * m, sp * m), (m, m)).into_owned())
                        .collect(),
                    bands: vec![part(0), part(1)],
                    occupations: used.iter().map(|&j| occupations[b][j]).collect(),
                }
            })
            .collect();
        self.fit_local_terms_of(&blocks, (fraction, omega, 1.), sweep, stress)
    }
}

/// The spin blocks `(s, s')` of a `2m x 2m` spinor matrix.
pub(super) const SPIN_BLOCKS: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

/// One block of the localized fit's terms: the `m x m` spin blocks of its density matrix (one for
/// a collinear block, the four of a spinor one), the values of its used bands at the points per
/// spin component, and their occupations.
pub(super) struct LocalInput<R> {
    pub densities: Vec<Matrix<R>>,
    pub bands: Vec<(DMatrix<R>, DMatrix<R>)>,
    pub occupations: Vec<R>,
}
