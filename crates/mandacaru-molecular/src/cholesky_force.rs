//! The analytic derivative of a fixed-pivot Cholesky model of the two-electron integrals, and of
//! its double-factorized truncation.
//!
//! A fixed-pivot pivoted Cholesky is the Nystrom approximant `W_chol = W[:,S] W[S,S]^-1 W[S,:]`
//! of the pair matrix `W` of the pseudo-grid Coulomb integrals (`math::pivoted_cholesky`). With
//! the pivot functions `pi_s = phi^L_a phi^L_b` (products of Lowdin-frame orbitals on the grid),
//! the differential of any energy `E` that depends on the factors `L = W[:,S] T^-T` only through a
//! general `N x r` matrix `M` (`dE = <M, dL>`) is
//!
//! ```text
//! dE = sum_s (dzeta_s | pi_s) + (zeta_s | dpi_s) - sum_ss' C_ss' d(pi_s | pi_s'),
//! zeta_s = sum_pq Z_s[pq] phi_p phi_q,    A = M T^-1,    C = T^-T P~ T^-1,
//! ```
//!
//! where `phi_p` are the orbitals the energy is written over (fixed raw-atomic-orbital
//! coefficients: the explicit derivative the variational force already contracts), `Z_s` is the
//! column `s` of `A` as a matrix over those orbitals and `P~` the lower-triangle symmetrization of
//! `P = M^T L` of the adjoint ([`mandacaru_math::pivoted_cholesky`]). The factors themselves are
//! never differentiated, and nothing larger than `r` matrices of the orbital count squared
//! (`r q^2` numbers) is stored: this module holds the algebra that builds `(Z, C)`, and
//! [`MolecularIntegrals::pair_action_gradient`] the grid contraction (two Poisson solutions per
//! pivot, packed in one complex transform).
//!
//! Two consumers build `(Z, C)`:
//!
//! * the fitted Coulomb forms of a relaxed density ([`forms_pair_action`]): `M = Gamma L`, the
//!   Nystrom effective density `Gamma_eff = Gamma B^T`;
//! * the truncated double factorization ([`truncation_response`]): `M = [Y_l]`, with `Y_l` the
//!   image of the leaf's density under the Frechet map of its eigenvalue truncation. It is
//!   built as the difference from the untruncated model, so the derivative that the force path
//!   already takes is corrected by what the truncation changes.
//!
//! The Lowdin frame enters twice: the pivot labels index functions of the frame
//! `phi^L = chi S^-1/2`, so the derivative of the pivot functions carries `d(S^-1/2)`, returned as
//! the matrix [`inverse_root_adjoint`] that joins the energy-weighted density of the force.
//! A factorization stored per translation orbit (a supercell) is refused by name
//! ([`Eri::fixed_pivot_plan`]).
use super::{
    double_factorized::{straddling_gap, Crossing, DoubleFactorized, LeafSplit},
    integrals::{Eri, PivotPlan},
    invalid,
    real::MolecularReal,
    spinor_factorized::{SpinorFactorized, SpinorLeafSplit},
    variational_gradient::Form,
    MolecularIntegrals,
};
use mandacaru_math::{fft::Poisson, linalg::real_eigen};
use mandacaru_math::{product, Buffer, Context, Level, Reservation, Result};
use mandacaru_models::grid_xc::RunningSum;
use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut, DVector};
use num_complex::Complex;
use std::sync::{Arc, Mutex};

/// What one lane of the pivot loop of [`MolecularIntegrals::pair_action_gradient_prepared`] holds:
/// its Poisson solver and the source field of the pivot it is solving.
struct PivotLane<R: MolecularReal> {
    poisson: Poisson<R>,
    source: Buffer<Complex<R>>,
}

/// One pivot's potentials (`P_s` in the real part, `Q_s` in the imaginary part) and its orbital
/// action `Z_s phi` (`g x q`, orbital-major), which the loop adds to its sums in pivot order.
struct PivotResult<R> {
    solved: Vec<Complex<R>>,
    transformed: Vec<R>,
}

/// The pivot-side pieces `(Z, C)` of a differential (see the module documentation) over the
/// orbitals `frame` (`m x q`, raw atomic-orbital coefficients, columns): `z` holds `Z_s` as the
/// row-major `q x q` matrix of column `s` (`q^2 x r`), `c` is `C` (`r x r`, symmetric) and `exact`
/// the forms (over `frame`) whose exact grid Hartree term the contraction removes, so that the
/// result is the correction to add to the exact-Coulomb derivative.
///
/// `crossing` is set by the truncated double factorization: the cut leaves, of which the
/// contraction measures the crossing of the smallest gap and records it on the model
/// ([`MolecularIntegrals::pair_action_gradient`]).
pub struct PairAction<'a, R: MolecularReal = f64> {
    pub plan: Arc<PivotPlan<R>>,
    pub frame: DMatrix<R>,
    pub z: DMatrix<R>,
    pub c: DMatrix<R>,
    pub exact: &'a [Form<R>],
    pub crossing: Option<CrossingProbes<R>>,
    /// The leaf differential `D_l` over the Lowdin frame (`m^2 x r`) of a density-fitted
    /// all-electron model, whose leaves are its fit factors: they are differentiated themselves
    /// (there is no pivot, so `z` and `c` are empty).
    pub leaves: Option<DMatrix<R>>,
}

/// What the contraction of a [`PairAction`] with the grid takes from the model and the geometry
/// alone, built once ([`MolecularIntegrals::prepare_pair_action`]) and applied to every `(Z, C)` of
/// the same model ([`MolecularIntegrals::pair_action_gradient_prepared`]): a device force asks for
/// the force of dozens of density matrices of one state's model, and the report of the crossing
/// (the gap rate of the cut leaf of the smallest gap: a nested contraction and two fixed-density
/// gradients) depends on none of them.
///
/// Only that is held: the pivots' orbital pairs (`r` pairs), the frame (`m x q`) and the cut leaves'
/// identity (`2 c` numbers), `O(r + m q)` bytes, reserved from the context
/// ([`Self::bytes`]). The grid orbitals, the Poisson plan and the pivot products are rebuilt per
/// application on purpose: they cost 15 ms of a 0.6 s application (bent H4) and hold `(m + q) g`
/// numbers, far above the `r m^2` of the factors that bound what a force may keep.
pub struct PreparedPairAction<R: MolecularReal = f64> {
    pivots: Vec<usize>,
    frame: DMatrix<R>,
    /// `(leaf, relative gap)` of the cut leaves the crossing was measured for, ascending in gap.
    cuts: Vec<(usize, R)>,
    crossing: Option<Crossing>,
    memory: Reservation,
}

impl<R: MolecularReal> PreparedPairAction<R> {
    /// The bytes this object holds, as reserved from the context.
    pub fn bytes(&self) -> usize {
        self.memory.bytes()
    }

    /// The crossing report measured at preparation (`None` when no leaf is cut).
    pub fn crossing(&self) -> Option<Crossing> {
        self.crossing
    }

    /// Refuse an action that is not of the model and geometry this was prepared for. The frame and
    /// the gaps are compared to roundoff: the same orbitals through the same eigenproblems.
    fn require_matches(&self, action: &PairAction<'_, R>) -> Result<()> {
        let frame_close = self.frame.shape() == action.frame.shape()
            && self
                .frame
                .iter()
                .zip(action.frame.iter())
                .all(|(a, b)| (*a - *b).mag() <= R::PREPARED_FRAME_TOLERANCE);
        let cuts_close = match &action.crossing {
            None => self.cuts.is_empty(),
            Some(probes) => {
                probes.cuts.len() == self.cuts.len()
                    && probes.cuts.iter().zip(&self.cuts).all(|(c, &(leaf, gap))| {
                        c.leaf == leaf
                            && (c.gap - gap).mag()
                                <= R::PREPARED_GAP_TOLERANCE * gap.mag().larger(R::TINY)
                    })
            }
        };
        if self.pivots != action.plan.pivots || !frame_close || !cuts_close {
            return Err(invalid(
                "the prepared pair-side contraction belongs to another model or geometry: its \
                 pivots, frame and cut leaves differ from the differential applied to it",
            ));
        }
        Ok(())
    }
}

/// [`MolecularIntegrals::pair_forms`].
pub(crate) struct PairForms<R> {
    pub forms: Vec<(R, DMatrix<R>)>,
    pub kappas: Vec<DMatrix<R>>,
    pub pivots: Vec<(usize, usize)>,
}

/// The Coulomb forms `sum_k lambda_k (rho_k|rho_k) / 2` over `m` orbitals as the eigenforms of the
/// same quadratic form on the `m (m + 1) / 2` symmetric pairs, when that is fewer: one Coulomb
/// form per eigenvalue above roundoff. The pairs carry `sqrt(2)` off the diagonal, so the
/// packing is an isometry and the eigenvectors unpack to symmetric matrices.
pub(crate) fn compressed_forms<R: MolecularReal>(
    forms: &[(R, DMatrix<R>)],
    m: usize,
) -> Result<Vec<(R, DMatrix<R>)>> {
    let pairs = m * (m + 1) / 2;
    if forms.len() <= pairs {
        return Ok(forms.to_vec());
    }
    let index: Vec<(usize, usize)> = (0..m).flat_map(|a| (a..m).map(move |b| (a, b))).collect();
    let root = R::constant(std::f64::consts::SQRT_2);
    let weight = |a: usize, b: usize| if a == b { R::ONE } else { root };
    let packed = DMatrix::from_fn(pairs, forms.len(), |p, k| {
        let (a, b) = index[p];
        weight(a, b) * forms[k].1[(a, b)]
    });
    let scaled = DMatrix::from_fn(pairs, forms.len(), |p, k| packed[(p, k)] * forms[k].0);
    let (mu, v) = real_eigen(&scaled * packed.transpose())?;
    let largest = mu.iter().fold(R::ZERO, |a, x| a.max(x.mag()));
    let floor = largest * R::EPS * R::constant(8.);
    Ok((0..pairs)
        .filter(|&k| mu[k].mag() > floor)
        .map(|k| {
            let mut x = DMatrix::<R>::zeros(m, m);
            for (p, &(a, b)) in index.iter().enumerate() {
                let value = v[(p, k)] / weight(a, b);
                x[(a, b)] = value;
                x[(b, a)] = value;
            }
            (mu[k], x)
        })
        .collect())
}

/// The base of an augmented factorization (the Cholesky vectors).
fn base_of<R: MolecularReal>(eri: &Eri<R>) -> &Eri<R> {
    match eri {
        Eri::Augmented { base, .. } => base,
        other => other,
    }
}

/// `(M T^-1)` of a general `rows x r` matrix, `T` lower triangular: `T^T X^T = M^T`, solved with
/// the transposed triangle read in place (no `r x r` copy).
fn right_inverse<R: MolecularReal>(triangle: &DMatrix<R>, m: &DMatrix<R>) -> Result<DMatrix<R>> {
    let mut x = m.transpose();
    if !triangle.tr_solve_lower_triangular_mut(&mut x) {
        return Err(invalid("a Cholesky pivot is singular"));
    }
    Ok(x.transpose())
}

/// `C = T^-T P~ T^-1` of the adjoint ([`mandacaru_math::pivoted_cholesky::PivotedCholesky::adjoint`]),
/// for `P = M^T L` given by its lower triangle: `P~` is `P/2` mirrored from the strict lower
/// triangle (and `P_ii/2` on the diagonal). `P` is turned into `C` in place: with `T` and the
/// result, two `r x r` matrices are alive, not eight.
fn block_of<R: MolecularReal>(triangle: &DMatrix<R>, mut p: DMatrix<R>) -> Result<DMatrix<R>> {
    let r = p.nrows();
    let half = R::constant(0.5);
    for i in 0..r {
        p[(i, i)] *= half;
        for j in 0..i {
            let v = half * p[(i, j)];
            p[(i, j)] = v;
            p[(j, i)] = v;
        }
    }
    // X = T^-T P~, then C^T = T^-T X^T (C is symmetric).
    let singular = || invalid("a Cholesky pivot is singular");
    if !triangle.tr_solve_lower_triangular_mut(&mut p) {
        return Err(singular());
    }
    p.transpose_mut();
    if !triangle.tr_solve_lower_triangular_mut(&mut p) {
        return Err(singular());
    }
    for i in 0..r {
        for j in 0..i {
            let v = half * (p[(i, j)] + p[(j, i)]);
            p[(i, j)] = v;
            p[(j, i)] = v;
        }
    }
    Ok(p)
}

/// The pieces `(Z, C)` of the differential `dE = sum_l <Y_l, dL_l>` of the Cholesky factors `L`
/// (leaf `l` the column `l`), given `Y_l` over `q` orbitals as the columns of `y` (`q^2 x r`,
/// row-major) and `A = [A_l]` (`q^2 x r`, `A_l` the leaf `L_l` in the same orbitals): `Z = Y T^-1`
/// and `P = Y^T A`. The quantity of the module documentation with `M[a,l] = <Y_l, .>`.
pub fn pivot_adjoint<R: MolecularReal>(
    triangle: &DMatrix<R>,
    y: &DMatrix<R>,
    a: &DMatrix<R>,
) -> Result<(DMatrix<R>, DMatrix<R>)> {
    if y.shape() != a.shape() || y.ncols() != triangle.nrows() {
        return Err(invalid(
            "the leaf densities and leaves must have one column per Cholesky vector",
        ));
    }
    let z = right_inverse(triangle, y)?;
    let c = block_of(triangle, y.transpose() * a)?;
    Ok((z, c))
}

fn frechet_inv_sqrt<R: MolecularReal>(
    values: &[R],
    vectors: &DMatrix<R>,
    count: usize,
    m_bar: &DMatrix<R>,
    orbit: usize,
) -> Result<DMatrix<R>> {
    let s = values.len();
    if count > 0 && count < s {
        let lk = values[s - count];
        let ld = values[s - count - 1];
        let scale = lk.mag().larger(R::TINY);
        let relative = (lk - ld).mag() / scale;
        if relative < R::MIN_TRUNCATION_GAP {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "the analytic force of a truncated double-factorized supercell model is refused: \
                 the kept ({lk:.6e}) and dropped ({ld:.6e}) eigenvalues of translation orbit \
                 {orbit} coincide to {relative:.2e}, below {:.0e}: the kept \
                 eigenprojector of the orbit block is not a smooth function of the geometry",
                R::MIN_TRUNCATION_GAP
            )));
        }
    }
    let sym = (m_bar + m_bar.transpose()) * R::constant(0.5);
    let in_basis = vectors.transpose() * sym * vectors;
    let mut scaled = DMatrix::<R>::zeros(s, s);
    let cut = s - count;
    for i in 0..s {
        for j in 0..s {
            let ki = i >= cut;
            let kj = j >= cut;
            let factor = match (ki, kj) {
                (false, false) => R::ZERO,
                (true, true) => {
                    let (si, sj) = (values[i].root(), values[j].root());
                    -R::ONE / (si * sj * (si + sj))
                }
                (true, false) | (false, true) => {
                    let (lk, ld) = if ki {
                        (values[i], values[j])
                    } else {
                        (values[j], values[i])
                    };
                    lk.powf(R::constant(-0.5)) / (lk - ld)
                }
            };
            scaled[(i, j)] = in_basis[(i, j)] * factor;
        }
    }
    Ok(vectors * scaled * vectors.transpose())
}

/// Reverse-mode adjoint of a translation-orbit Cholesky factorization (`Eri::Translated`): given
/// `y` (`q^2 x r_col`) over the `q`-dimensional basis (`basis_to_lowdin` `m x q`, or `None` when
/// `y` is already in the `m`-dimensional Lowdin frame), returns `(Z, C)` such that
/// `sum_c <Y_c, dL_c> = <Z, dW[:, S]> - <C, dW[S, S]>`.
pub fn translated_pivot_adjoint<R: MolecularReal>(
    eri: &Eri<R>,
    columns_source: &dyn mandacaru_paw::pair_leaves::PairColumns<R>,
    basis_to_lowdin: Option<&DMatrix<R>>,
    y: &DMatrix<R>,
) -> Result<(DMatrix<R>, DMatrix<R>)> {
    use super::integrals::{packed_len, pair, unpack_pair};
    let Eri::Translated {
        m,
        stored,
        factors,
        translations,
        columns,
        pivots,
        kept,
        ..
    } = base_of(eri)
    else {
        return Err(invalid(
            "expected a translation-orbit Cholesky factorization",
        ));
    };
    let m_basis = *m;
    let k_orbits = *stored;
    let r_col = columns.len();
    let q = basis_to_lowdin.map_or(m_basis, DMatrix::ncols);
    let q2 = q * q;
    if y.shape() != (q2, r_col) {
        return Err(invalid(
            "the leaf densities must have q^2 rows and one column per Cholesky factor",
        ));
    }
    let n_pairs = packed_len(m_basis)?;
    let cells = translations.orbital.len();
    let stored_pivots = &pivots.as_slice()[..k_orbits];
    let mut orbit_cols = Vec::with_capacity(k_orbits);
    let mut all_pivots = Vec::with_capacity(r_col);
    let mut cursor = 0;
    for o in 0..k_orbits {
        let start = cursor;
        while cursor < r_col && columns[cursor].0 == o {
            let t = columns[cursor].1;
            let (pa, pb) = unpack_pair(stored_pivots[o]);
            let map = &translations.orbital[t];
            all_pivots.push(pair(map[pa], map[pb]));
            cursor += 1;
        }
        orbit_cols.push(start..cursor);
    }
    if cursor != r_col {
        return Err(invalid(
            "translation-orbit columns are not grouped by orbit",
        ));
    }
    let unpacked_all: Vec<(usize, usize)> = (0..n_pairs).map(unpack_pair).collect();
    let back_pairs: Vec<Vec<usize>> = translations
        .inverse
        .iter()
        .map(|inv| {
            unpacked_all
                .iter()
                .map(|&(pa, pb)| pair(inv[pa], inv[pb]))
                .collect()
        })
        .collect();
    let f_slice = factors.as_slice();
    let mut l_s = DMatrix::<R>::zeros(r_col, r_col);
    for col_c in 0..r_col {
        let (o_c, t_c) = columns[col_c];
        let back = &back_pairs[t_c];
        for row_c in 0..r_col {
            l_s[(row_c, col_c)] = f_slice[back[all_pivots[row_c]] * k_orbits + o_c];
        }
    }
    let half = R::constant(0.5);
    let pack_col = |col: nalgebra::DVectorView<'_, R>| -> Vec<R> {
        let mat_q = DMatrix::from_fn(q, q, |i, j| half * (col[i * q + j] + col[j * q + i]));
        let mat_m = match basis_to_lowdin {
            Some(c) => c * mat_q * c.transpose(),
            None => mat_q,
        };
        let mut packed = vec![R::ZERO; n_pairs];
        for p in 0..m_basis {
            packed[pair(p, p)] = mat_m[(p, p)];
            for r in 0..p {
                packed[pair(p, r)] = R::constant(2.) * mat_m[(p, r)];
            }
        }
        packed
    };
    let shares: Vec<R> = orbit_cols
        .iter()
        .map(|r| R::constant(r.len() as f64 / cells as f64))
        .collect();
    let mut l_gen = y.clone();
    let mut l_piv = DMatrix::<R>::zeros(r_col, r_col);
    let mut w_gen = DMatrix::<R>::zeros(q2, r_col);
    let mut w_piv = DMatrix::<R>::zeros(r_col, r_col);
    let mut work = vec![R::ZERO; n_pairs];
    for o in (0..k_orbits).rev() {
        let range = orbit_cols[o].clone();
        let s_o = range.len();
        let pivot_0 = stored_pivots[o];
        // The pair columns come from the supercell engine in the scalar of the factors they
        // continue.
        let mut r_col_0: Vec<R> = columns_source.column(pivot_0)?;
        if r_col_0.len() != n_pairs {
            return Err(invalid("a pair column does not match the orbitals"));
        }
        if o > 0 {
            if cells == 1 {
                for a in 0..n_pairs {
                    let mut sum = R::ZERO;
                    for op in 0..o {
                        sum += f_slice[a * k_orbits + op] * f_slice[pivot_0 * k_orbits + op];
                    }
                    r_col_0[a] -= sum;
                }
            } else {
                for back in &back_pairs {
                    let row_p = back[pivot_0];
                    let weighted: Vec<R> = (0..o)
                        .map(|op| f_slice[row_p * k_orbits + op] * shares[op])
                        .collect();
                    for a in 0..n_pairs {
                        let mut sum = R::ZERO;
                        for op in 0..o {
                            sum += f_slice[a * k_orbits + op] * weighted[op];
                        }
                        work[a] = sum;
                    }
                    for (slot, &a) in r_col_0.iter_mut().zip(back) {
                        *slot -= work[a];
                    }
                }
            }
        }
        let mut m_o = DMatrix::<R>::identity(s_o, s_o);
        let (values, vectors) = if s_o == 1 {
            let top = r_col_0[pivot_0];
            if top <= R::ZERO {
                return Err(invalid("a Coulomb pivot has no positive residual diagonal"));
            }
            m_o[(0, 0)] = R::ONE / top.root();
            (vec![top], DMatrix::<R>::identity(1, 1))
        } else {
            let block = DMatrix::from_fn(s_o, s_o, |i, j| {
                let ti = columns[range.start + i].1;
                let tj = columns[range.start + j].1;
                let pi = all_pivots[range.start + i];
                let pj = all_pivots[range.start + j];
                half * (r_col_0[back_pairs[tj][pi]] + r_col_0[back_pairs[ti][pj]])
            });
            let (vals, vecs) = real_eigen(block)?;
            let count = kept[o];
            let cut = s_o - count;
            for i in 0..s_o {
                for j in 0..s_o {
                    m_o[(i, j)] = (cut..s_o)
                        .map(|l| vecs[(i, l)] * vecs[(j, l)] / vals[l].root())
                        .sum();
                }
            }
            (vals, vecs)
        };
        let r_gen_o = l_gen.columns(range.start, s_o) * &m_o;
        let mut r_piv_o = l_piv.columns(range.start, s_o) * &m_o;
        let mut m_bar = DMatrix::<R>::zeros(s_o, s_o);
        for j in 0..s_o {
            let packed_y = pack_col(l_gen.column(range.start + j));
            for i in 0..s_o {
                let back = &back_pairs[columns[range.start + i].1];
                let dot: R = packed_y
                    .iter()
                    .enumerate()
                    .map(|(a, &yv)| yv * r_col_0[back[a]])
                    .sum();
                m_bar[(i, j)] = dot;
            }
        }
        let r_s = DMatrix::from_fn(r_col, s_o, |row, i| {
            let back = &back_pairs[columns[range.start + i].1];
            r_col_0[back[all_pivots[row]]]
        });
        m_bar += r_s.transpose() * l_piv.columns(range.start, s_o);
        let a_bar = frechet_inv_sqrt(&values, &vectors, kept[o], &m_bar, o)?;
        for i in 0..s_o {
            for j in 0..s_o {
                r_piv_o[(range.start + i, j)] += a_bar[(i, j)];
            }
        }
        w_gen.columns_mut(range.start, s_o).copy_from(&r_gen_o);
        let mut w_slice = w_piv.columns_mut(range.start, s_o);
        w_slice += &r_piv_o;
        if o > 0 {
            let packed_r_gen: Vec<Vec<R>> = (0..s_o).map(|i| pack_col(r_gen_o.column(i))).collect();
            for op in 0..o {
                let range_op = orbit_cols[op].clone();
                let s_op = range_op.len();
                let l_so_op = l_s.view((range.start, range_op.start), (s_o, s_op));
                let mut gen_op = l_gen.columns_mut(range_op.start, s_op);
                gen_op -= &r_gen_o * l_so_op;
                let mut piv_op = l_piv.columns_mut(range_op.start, s_op);
                piv_op -= &r_piv_o * l_so_op;
                let cross = r_piv_o.transpose() * l_s.columns(range_op.start, s_op);
                for i in 0..s_o {
                    for j in 0..s_op {
                        let back = &back_pairs[columns[range_op.start + j].1];
                        let dot: R = packed_r_gen[i]
                            .iter()
                            .enumerate()
                            .map(|(a, &rv)| rv * f_slice[back[a] * k_orbits + op])
                            .sum();
                        l_piv[(range.start + i, range_op.start + j)] -= dot + cross[(i, j)];
                    }
                }
            }
        }
    }
    Ok((w_gen, -(&w_piv + w_piv.transpose()) * half))
}

fn pivot_adjoint_for_eri<R: MolecularReal>(
    eri: &Eri<R>,
    plan: &PivotPlan<R>,
    columns: Option<&dyn mandacaru_paw::pair_leaves::PairColumns<R>>,
    basis_to_lowdin: Option<&DMatrix<R>>,
    y: &DMatrix<R>,
    a: &DMatrix<R>,
) -> Result<(DMatrix<R>, DMatrix<R>)> {
    match base_of(eri) {
        Eri::Translated { .. } => {
            let cols = columns.ok_or_else(|| {
                invalid(
                    "a translation-orbit Cholesky derivative needs the PAW supercell column source",
                )
            })?;
            translated_pivot_adjoint(eri, cols, basis_to_lowdin, y)
        }
        _ => pivot_adjoint(&plan.triangle, y, a),
    }
}

fn frechet_factor<R: MolecularReal>(values: &[R], kept: &[bool], t: usize, s: usize) -> Result<R> {
    match (kept[t], kept[s]) {
        (true, true) => Ok(R::ONE),
        (false, false) => Ok(R::ZERO),
        (kept_t, _) => {
            let (kept_idx, dropped_idx) = if kept_t { (t, s) } else { (s, t) };
            let (lk, ld) = (values[kept_idx], values[dropped_idx]);
            let scale = lk.mag().larger(R::TINY);
            let relative = (lk - ld).mag() / scale;
            if relative < R::SINGULAR_GAP {
                return Err(mandacaru_math::Error::Unsupported(format!(
                    "the analytic force of a truncated double-factorized model is singular \
                     here: a kept eigenvalue ({lk:.6e}) and a dropped one ({ld:.6e}) of one \
                     Cholesky leaf coincide to {relative:.1e}, so the kept set is not a smooth \
                     function of the geometry"
                )));
            }
            Ok(lk / (lk - ld))
        }
    }
}

/// The Frechet derivative of the truncation `A -> A~ = sum_{t kept} lambda_t u_t u_t^T` of a leaf,
/// applied (it is self-adjoint) to a symmetric `g`: `g_ts` in the eigenbasis is kept as it is
/// between two kept eigenpairs, multiplied by `lambda_t / (lambda_t - lambda_s)` between a kept
/// `t` and a dropped `s`, and dropped between two dropped ones.
/// `gap` takes the smallest magnitude gap `||lambda_t| - |lambda_s|| / |lambda_t|` met
/// ([`straddling_gap`]: the replay swaps a kept and a dropped eigenpair when their magnitudes
/// cross, a `+` and a `-` pair included); a kept and a dropped eigenvalue that coincide raise by
/// name.
pub fn frechet<R: MolecularReal>(
    split: &LeafSplit<R>,
    g: &DMatrix<R>,
    gap: &mut R,
) -> Result<DMatrix<R>> {
    let n = g.nrows();
    let (values, vectors) = (&split.values, &split.vectors);
    if let Some((_, _, nearest)) = straddling_gap(values, &split.kept) {
        *gap = gap.smaller(nearest);
    }
    let in_basis = vectors.transpose() * g * vectors;
    let mut out = DMatrix::<R>::zeros(n, n);
    for t in 0..n {
        for s in 0..n {
            out[(t, s)] = in_basis[(t, s)] * frechet_factor(values, &split.kept, t, s)?;
        }
    }
    Ok(vectors * out * vectors.transpose())
}

/// Complex Hermitian counterpart of [`frechet`] for a spinor leaf `A = U diag(values) U^+`.
pub fn spinor_frechet<R: MolecularReal>(
    split: &SpinorLeafSplit<R>,
    g: &DMatrix<Complex<R>>,
    gap: &mut R,
) -> Result<DMatrix<Complex<R>>> {
    let n = g.nrows();
    let (values, vectors) = (&split.values, &split.vectors);
    if let Some((_, _, nearest)) = straddling_gap(values, &split.kept) {
        *gap = gap.smaller(nearest);
    }
    let in_basis = vectors.adjoint() * g * vectors;
    let mut out = DMatrix::<Complex<R>>::zeros(n, n);
    for t in 0..n {
        for s in 0..n {
            out[(t, s)] = in_basis[(t, s)] * frechet_factor(values, &split.kept, t, s)?;
        }
    }
    Ok(vectors * out * vectors.adjoint())
}

/// What a truncated double-factorized model adds to the variational force at fixed RDMs, relative
/// to the untruncated Cholesky model whose derivative the force path already takes.
pub struct Truncation<R: MolecularReal = f64> {
    /// The orbitals the model is written over: the active ones (`m x n`, orthonormal frame).
    pub orbitals: DMatrix<R>,
    /// The change of the generalized Fock block of the active orbitals
    /// `F = sum_l L_l c (G^_l - G_l)` (`m x n`, the orthonormal frame in its rows): the response
    /// of the orbitals to the truncated leaves, relative to the dense ones. It joins the
    /// generalized Fock matrix of the relaxation.
    pub fock: DMatrix<R>,
    /// `E_df - E_dense` of the two-body energy at the density (Hartree).
    pub energy: R,
    /// The pivot-side pieces over the active orbitals (`n^2 x r` and `r x r`), the difference of
    /// the truncated and the untruncated model.
    pub z: DMatrix<R>,
    pub c: DMatrix<R>,
    pub plan: Arc<PivotPlan<R>>,
    /// [`PairAction::leaves`] of a density-fitted model.
    pub leaves: Option<DMatrix<R>>,
    /// The smallest relative magnitude gap between a kept and a dropped eigenvalue over the
    /// Cholesky leaves (infinite when no leaf drops anything).
    pub gap: R,
    /// The cut leaves, to evaluate the rates of their gaps ([`CrossingProbes`]).
    pub probes: CrossingProbes<R>,
}

/// The cut Cholesky leaves of a truncated model, ascending in relative gap, with what a force
/// needs to differentiate each gap: `gap = 1 - |lambda_s| / |lambda_t|` of the straddling pair
/// (kept `t`, dropped `s`) has the differential `<Y, dA>` of the rotated leaf `A = c^T L c`, with
/// `Y = (|lambda_s| / lambda_t^2) sgn(lambda_t) u_t u_t^T - sgn(lambda_s) u_s u_s^T / |lambda_t|`
/// (the Hellmann-Feynman derivative of each eigenvalue, `d lambda = u^T dA u`).
pub struct CrossingProbes<R: MolecularReal = f64> {
    cuts: Vec<CutLeaf<R>>,
    /// `A = [A_l]` (`n^2 x r`, row-major leaves): the pivot adjoint of a probe needs it.
    leaves: DMatrix<R>,
    slot: Arc<Mutex<Option<Crossing>>>,
}

struct CutLeaf<R> {
    leaf: usize,
    gap: R,
    /// `Y` over the active orbitals, row-major `n^2`.
    direction: Vec<R>,
}

impl<R: MolecularReal> Truncation<R> {
    /// The pivot-side pieces as a [`PairAction`] over the orbitals `frame = lowdin * orbitals`
    /// (raw atomic-orbital coefficients), moved: nothing of the size of `C` is copied.
    pub fn into_action(self, frame: DMatrix<R>) -> PairAction<'static, R> {
        PairAction {
            plan: self.plan,
            frame,
            z: self.z,
            c: self.c,
            exact: &[],
            crossing: Some(self.probes),
            leaves: self.leaves,
        }
    }
}

/// The response of the double-factorized model `factorized` to a change of the geometry, as a
/// correction to the dense one, at the active density `active_two` (`n^4`, `Gamma_{pqrs}` of
/// `<pq|rs>`, row-major) in the active `orbitals` (`m x n`, orthonormal frame).
///
/// The energy of a leaf is `1/2 a~^T Gamma a~` with `a~ = vec(A~)` the truncated rotated leaf
/// `A = c^T L c`. At a fixed kept set the derivative of `A~` is the Frechet map of `dA` ([`frechet`]),
/// self-adjoint, so `dE = sum_l <G^_l, dA_l>` with `G^_l` the image of `G_l = Gamma a~_l`. The
/// orbitals rotate `dA = dc^T L c + c^T L dc` (the generalized Fock block `sum_l L_l c G^_l`) and
/// the factors move through the pivot adjoint ([`pivot_adjoint`]) with `Y_l = c G^_l c^T`. Every
/// piece is taken as the difference from the dense leaves (`G_l = Gamma a_l`, the identity map),
/// which the force path already differentiates. The augmentation leaves are kept whole and
/// differentiated with the dense tensor.
pub fn truncation_response<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    factorized: &DoubleFactorized<R>,
    orbitals: &DMatrix<R>,
    active_two: &[R],
) -> Result<Truncation<R>> {
    truncation_response_with(ctx, eri, None, factorized, orbitals, active_two, false)
}

/// The plan and the leaf count of the leaves a truncation response differentiates: the pivots of
/// a Cholesky factorization, or none for the factors of a density-fitted model (`fitted`), which
/// are differentiated themselves.
fn leaf_plan<R: MolecularReal>(eri: &Eri<R>, fitted: bool) -> Result<(Arc<PivotPlan<R>>, usize)> {
    if fitted {
        let r = eri
            .factor_count()
            .ok_or_else(|| invalid("a density-fitted model holds factors"))?;
        let plan = PivotPlan {
            m: eri.m(),
            pivots: vec![],
            triangle: DMatrix::zeros(0, 0),
        };
        return Ok((Arc::new(plan), r));
    }
    let plan = Arc::new(eri.fixed_pivot_plan()?);
    let r = plan.rank();
    Ok((plan, r))
}

/// `c D_l c^T` of the leaves `d` (`n^2 x r`, row-major) over the columns `c` (`m x n`):
/// `m^2 x r`, the form of [`PairAction::leaves`].
fn frame_leaves<R: MolecularReal>(c: &DMatrix<R>, d: &DMatrix<R>) -> DMatrix<R> {
    let (m, n) = c.shape();
    let mut out = DMatrix::zeros(m * m, d.ncols());
    for l in 0..d.ncols() {
        let leaf = DMatrix::from_fn(n, n, |i, j| d[(i * n + j, l)]);
        let moved = c * leaf * c.transpose();
        for i in 0..m {
            for j in 0..m {
                out[(i * m + j, l)] = moved[(i, j)];
            }
        }
    }
    out
}

/// [`truncation_response`] with an optional PAW-supercell `PairColumns` source for
/// `Eri::Translated`.
pub fn truncation_response_with<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    columns: Option<&dyn mandacaru_paw::pair_leaves::PairColumns<R>>,
    factorized: &DoubleFactorized<R>,
    orbitals: &DMatrix<R>,
    active_two: &[R],
    fitted: bool,
) -> Result<Truncation<R>> {
    let _stage = ctx.stage("truncation response");
    let n = orbitals.ncols();
    let m = eri.m();
    if active_two.len() != n.pow(4) {
        return Err(invalid(
            "the active two-body density must have n^4 elements",
        ));
    }
    let (plan, r) = leaf_plan(eri, fitted)?;
    let splits = factorized.split_leaves(eri, orbitals)?;
    if splits.iter().filter(|s| !s.augmentation).count() != r
        || splits.iter().take(r).any(|s| s.augmentation)
    {
        return Err(invalid(
            "the Cholesky leaves of the double-factorized model are not the pivots of the integrals",
        ));
    }
    // `T` and `C` are `r x r` (the pair matrix has up to `m^2/2` pivots: they are the largest
    // objects of the correction, `2 r^2` numbers, next to the `5 n^2 r` of the leaves).
    let word = std::mem::size_of::<R>();
    let _memory = ctx.reserve(product(&[n * n, r.max(1), 6 * word])?)?;
    let _triangles = ctx.reserve(product(&[r.max(1), r.max(1), 2 * word])?)?;
    // Gamma[(a k), (b d)] = Gamma_{abkd}: the pair matrix the leaves are contracted with.
    let n2 = n * n;
    let half = R::constant(0.5);
    let mut pair = DMatrix::<R>::zeros(n2, n2);
    for a in 0..n {
        for b in 0..n {
            for k in 0..n {
                for d in 0..n {
                    pair[(a * n + k, b * n + d)] = active_two[((a * n + b) * n + k) * n + d];
                }
            }
        }
    }
    pair = (&pair + pair.transpose()) * half;
    let flat = |x: &DMatrix<R>| -> Vec<R> {
        let mut v = Vec::with_capacity(n2);
        for i in 0..n {
            for j in 0..n {
                v.push(x[(i, j)]);
            }
        }
        v
    };
    let mut full = DMatrix::<R>::zeros(n2, r);
    let mut cut = DMatrix::<R>::zeros(n2, r);
    for (l, split) in splits.iter().take(r).enumerate() {
        full.set_column(l, &nalgebra::DVector::from_vec(flat(&split.full())));
        cut.set_column(l, &nalgebra::DVector::from_vec(flat(&split.truncated())));
    }
    let g_dense = &pair * &full;
    let g_cut = &pair * &cut;
    // The sums over the `n^2 r` elements join in runs of `SUM_CHUNK` terms.
    let contract = |a: &DMatrix<R>, b: &DMatrix<R>| {
        let mut sum = RunningSum::<R>::new();
        for (x, y) in a.iter().zip(b.iter()) {
            sum.add(*x * *y);
        }
        sum.value()
    };
    let energy = half * (contract(&cut, &g_cut) - contract(&full, &g_dense));
    let from_flat = |v: &DMatrix<R>, l: usize| {
        let x = DMatrix::from_fn(n, n, |i, j| v[(i * n + j, l)]);
        (&x + x.transpose()) * half
    };
    let mut gap = R::constant(f64::INFINITY);
    let mut cuts = Vec::new();
    let mut difference = DMatrix::<R>::zeros(n2, r);
    for (l, split) in splits.iter().take(r).enumerate() {
        if let Some((t, s, relative)) = straddling_gap(&split.values, &split.kept) {
            let (kept, dropped) = (split.values[t], split.values[s]);
            let outer = |k: usize| {
                let u = split.vectors.column(k);
                flat(&(u * u.transpose()))
            };
            let (up, ud) = (outer(t), outer(s));
            let (a, b) = (kept.mag(), dropped.mag());
            cuts.push(CutLeaf {
                leaf: l,
                gap: relative,
                direction: up
                    .iter()
                    .zip(&ud)
                    .map(|(p, d)| {
                        (b / (a * a)) * kept.sgn() * *p - dropped.sgn() * *d / a.larger(R::TINY)
                    })
                    .collect(),
            });
        }
        if let Some((_, _, relative)) = straddling_gap(&split.values, &split.kept) {
            if relative < R::MIN_TRUNCATION_GAP {
                return Err(mandacaru_math::Error::Unsupported(format!(
                    "the analytic force of a truncated double-factorized model is refused: the \
                     kept and the dropped eigenvalue of Cholesky leaf {l} differ in magnitude by a \
                     fraction {relative:.2e} of the kept one, below {:.0e}: the \
                     two are at a crossing, which of them the model keeps is not defined and \
                     the truncated energy can jump within a displacement as small as the gap's; change the \
                     truncation",
                    R::MIN_TRUNCATION_GAP
                )));
            }
        }
        let image = frechet(split, &from_flat(&g_cut, l), &mut gap)?;
        let d = image - from_flat(&g_dense, l);
        difference.set_column(l, &nalgebra::DVector::from_vec(flat(&d)));
    }
    drop((g_dense, g_cut, cut));
    cuts.sort_by(|a, b| a.gap.total_order(b.gap));
    // The generalized Fock block: sum_l L_l c D_l (m x n), the leaves' own factor on the left.
    let base = base_of(eri);
    let mut fock = DMatrix::<R>::zeros(m, n);
    for l in 0..r {
        let d = DMatrix::from_fn(n, n, |i, j| difference[(i * n + j, l)]);
        fock += base.factor(l) * orbitals * d;
    }
    let (z, c, leaves) = if fitted {
        (
            DMatrix::zeros(n2, 0),
            DMatrix::zeros(0, 0),
            Some(frame_leaves(orbitals, &difference)),
        )
    } else {
        let (z, c) =
            pivot_adjoint_for_eri(eri, &plan, columns, Some(orbitals), &difference, &full)?;
        (z, c, None)
    };
    let probes = CrossingProbes::<R> {
        cuts,
        leaves: full,
        slot: factorized.crossing_slot(),
    };
    Ok(Truncation {
        orbitals: orbitals.clone(),
        fock,
        energy,
        z,
        c,
        plan,
        leaves,
        gap,
        probes,
    })
}

/// What a truncated double-factorized spinor model adds to the variational force at fixed RDMs,
/// relative to the untruncated spinor model whose derivative `variational_gradient::spinor` takes.
pub struct SpinorTruncation<R: MolecularReal = f64> {
    /// Change of the generalized Fock columns of the active spinors (`2m x n_act`), to add to
    /// `general` at `model.orbital_indices`.
    pub fock: DMatrix<Complex<R>>,
    /// `E_df - E_dense` of the two-body energy at the active two-body density (Hartree).
    pub energy: R,
    /// Pivot-side pieces over the Lowdin orthonormal frame (`m^2 x r` and `r x r`).
    pub z: DMatrix<R>,
    pub c: DMatrix<R>,
    pub plan: Arc<PivotPlan<R>>,
    /// [`PairAction::leaves`] of a density-fitted model.
    pub leaves: Option<DMatrix<R>>,
    pub gap: R,
    pub probes: CrossingProbes<R>,
}

impl<R: MolecularReal> SpinorTruncation<R> {
    /// The pivot-side pieces as a [`PairAction`] over the Lowdin frame `lowdin` (`m x m`, raw AO
    /// coefficients).
    pub fn into_action(self, lowdin: DMatrix<R>) -> PairAction<'static, R> {
        PairAction {
            plan: self.plan,
            frame: lowdin,
            z: self.z,
            c: self.c,
            exact: &[],
            crossing: Some(self.probes),
            leaves: self.leaves,
        }
    }
}

/// The response of the truncated double-factorized spinor model `factorized` to a change of the
/// geometry, as a correction to the dense spinor one, at the active two-body density `active_two`
/// (`n_act^4`, row-major `Gamma_{pqrs}`) over `active_indices` of `full_spinors` (`2m x 2m` in
/// the Lowdin frame).
pub fn spinor_truncation_response<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    factorized: &SpinorFactorized<R>,
    full_spinors: &DMatrix<Complex<R>>,
    active_indices: &[usize],
    active_two: &[Complex<R>],
) -> Result<SpinorTruncation<R>> {
    spinor_truncation_response_with(
        ctx,
        eri,
        None,
        factorized,
        full_spinors,
        active_indices,
        active_two,
        false,
    )
}

/// [`spinor_truncation_response`] with an optional PAW-supercell `PairColumns` source for
/// `Eri::Translated`.
pub fn spinor_truncation_response_with<R: MolecularReal>(
    ctx: &Context,
    eri: &Eri<R>,
    columns: Option<&dyn mandacaru_paw::pair_leaves::PairColumns<R>>,
    factorized: &SpinorFactorized<R>,
    full_spinors: &DMatrix<Complex<R>>,
    active_indices: &[usize],
    active_two: &[Complex<R>],
    fitted: bool,
) -> Result<SpinorTruncation<R>> {
    let _stage = ctx.stage("truncation response");
    let m = eri.m();
    let n_full = 2 * m;
    let n_act = active_indices.len();
    if full_spinors.shape() != (n_full, n_full) || active_two.len() != n_act.pow(4) {
        return Err(invalid(
            "the spinor orbitals or active two-body density have the wrong shape",
        ));
    }
    let v_act = DMatrix::from_fn(n_full, n_act, |i, a| full_spinors[(i, active_indices[a])]);
    let (plan, r) = leaf_plan(eri, fitted)?;
    let splits = factorized.split_leaves(eri, &v_act)?;
    if splits.iter().filter(|s| !s.augmentation).count() != r
        || splits.iter().take(r).any(|s| s.augmentation)
    {
        return Err(invalid(
            "the Cholesky leaves of the spinor double-factorized model are not the pivots of the integrals",
        ));
    }
    let n2 = n_act * n_act;
    let m2 = m * m;
    let word = std::mem::size_of::<R>();
    let _memory = ctx.reserve(product(&[n2.max(m2), r.max(1), 6 * 2 * word])?)?;
    let _triangles = ctx.reserve(product(&[r.max(1), r.max(1), 2 * word])?)?;
    let half = R::constant(0.5);

    // P[(p, r), (q, s)] = 1/2 (Gamma_{pqrs} + Gamma_{qpsr}).
    let mut pair = DMatrix::<Complex<R>>::zeros(n2, n2);
    for p in 0..n_act {
        for q in 0..n_act {
            for r_idx in 0..n_act {
                for s in 0..n_act {
                    let g1 = active_two[((p * n_act + q) * n_act + r_idx) * n_act + s];
                    let g2 = active_two[((q * n_act + p) * n_act + s) * n_act + r_idx];
                    pair[(p * n_act + r_idx, q * n_act + s)] = (g1 + g2) * half;
                }
            }
        }
    }

    let flat_c = |x: &DMatrix<Complex<R>>| -> Vec<Complex<R>> {
        let mut v = Vec::with_capacity(n2);
        for i in 0..n_act {
            for j in 0..n_act {
                v.push(x[(i, j)]);
            }
        }
        v
    };
    let mut full = DMatrix::<Complex<R>>::zeros(n2, r);
    let mut cut = DMatrix::<Complex<R>>::zeros(n2, r);
    for (l, split) in splits.iter().take(r).enumerate() {
        full.set_column(l, &nalgebra::DVector::from_vec(flat_c(&split.full())));
        cut.set_column(l, &nalgebra::DVector::from_vec(flat_c(&split.truncated())));
    }
    let m_dense = &pair * &full;
    let m_cut = &pair * &cut;
    // The sums over the `n^2 r` elements join in runs of `SUM_CHUNK` terms.
    let real_dot = |a: &DMatrix<Complex<R>>, b: &DMatrix<Complex<R>>| {
        let mut sum = RunningSum::<R>::new();
        for (x, y) in a.iter().zip(b.iter()) {
            sum.add((*x * *y).re);
        }
        sum.value()
    };
    let e_dense = real_dot(&full, &m_dense);
    let e_cut = real_dot(&cut, &m_cut);
    let energy = half * (e_cut - e_dense);

    // G_pr = 1/2 (conj(M_pr) + M_rp) so Re(tr(G^+ dA)) = Re(sum M_pr dA_pr) for Hermitian dA.
    let hermitian_from_flat = |mat: &DMatrix<Complex<R>>, l: usize| -> DMatrix<Complex<R>> {
        DMatrix::from_fn(n_act, n_act, |p, r_idx| {
            let m_pr = mat[(p * n_act + r_idx, l)];
            let m_rp = mat[(r_idx * n_act + p, l)];
            (m_pr.conj() + m_rp) * half
        })
    };

    let v_up = v_act.rows(0, m).into_owned();
    let v_dn = v_act.rows(m, m).into_owned();
    let full_up = full_spinors.rows(0, m).into_owned();
    let full_dn = full_spinors.rows(m, m).into_owned();

    let to_lowdin_real = |d: &DMatrix<Complex<R>>| -> Vec<R> {
        let low = &v_up * d * v_up.adjoint() + &v_dn * d * v_dn.adjoint();
        let mut out = Vec::with_capacity(m2);
        for i in 0..m {
            for j in 0..m {
                out.push(half * (low[(i, j)].re + low[(j, i)].re));
            }
        }
        out
    };

    let base = base_of(eri);
    let mut gap = R::constant(f64::INFINITY);
    let mut cuts = Vec::new();
    let mut fock = DMatrix::<Complex<R>>::zeros(n_full, n_act);
    let mut y_lowdin = DMatrix::<R>::zeros(m2, r);
    let mut a_lowdin = DMatrix::<R>::zeros(m2, r);

    for (l, split) in splits.iter().take(r).enumerate() {
        if let Some((t, s, relative)) = straddling_gap(&split.values, &split.kept) {
            if relative < R::MIN_TRUNCATION_GAP {
                return Err(mandacaru_math::Error::Unsupported(format!(
                    "the analytic force of a truncated double-factorized spinor model is refused: \
                     the kept and the dropped eigenvalue of Cholesky leaf {l} differ in magnitude \
                     by a fraction {relative:.2e} of the kept one, below {:.0e}: \
                     the two are at a crossing, which of them the model keeps is not defined and \
                     the truncated energy can jump within a displacement as small as the gap's; \
                     change the truncation",
                    R::MIN_TRUNCATION_GAP
                )));
            }
            let (kept, dropped) = (split.values[t], split.values[s]);
            let (a_abs, b_abs) = (kept.mag(), dropped.mag());
            let ut = split.vectors.column(t);
            let us = split.vectors.column(s);
            let dir_act = (ut * ut.adjoint())
                * Complex::new((b_abs / (a_abs * a_abs)) * kept.sgn(), R::ZERO)
                - (us * us.adjoint())
                    * Complex::new(dropped.sgn() / a_abs.larger(R::TINY), R::ZERO);
            cuts.push(CutLeaf {
                leaf: l,
                gap: relative,
                direction: to_lowdin_real(&dir_act),
            });
        }
        let g_cut_l = hermitian_from_flat(&m_cut, l);
        let g_dense_l = hermitian_from_flat(&m_dense, l);
        let image = spinor_frechet(split, &g_cut_l, &mut gap)?;
        let d_l = image - g_dense_l;

        let l_mat = base.factor(l);
        let l_c = l_mat.map(|x| Complex::new(x, R::ZERO));
        let a_full_act = full_up.adjoint() * &l_c * &v_up + full_dn.adjoint() * &l_c * &v_dn;
        fock += a_full_act * &d_l;

        y_lowdin.set_column(l, &DVector::from_vec(to_lowdin_real(&d_l)));
        let mut l_flat = Vec::with_capacity(m2);
        for i in 0..m {
            for j in 0..m {
                l_flat.push(l_mat[(i, j)]);
            }
        }
        a_lowdin.set_column(l, &DVector::from_vec(l_flat));
    }
    cuts.sort_by(|a, b| a.gap.total_order(b.gap));
    let (z, c, leaves) = if fitted {
        (DMatrix::zeros(m2, 0), DMatrix::zeros(0, 0), Some(y_lowdin))
    } else {
        let (z, c) = pivot_adjoint_for_eri(eri, &plan, columns, None, &y_lowdin, &a_lowdin)?;
        (z, c, None)
    };
    let probes = CrossingProbes::<R> {
        cuts,
        leaves: a_lowdin,
        slot: factorized.crossing_slot(),
    };
    Ok(SpinorTruncation {
        fock,
        energy,
        z,
        c,
        plan,
        leaves,
        gap,
        probes,
    })
}

/// The pivot-side pieces of the Nystrom-consistent derivative of the Coulomb forms `forms` of a
/// relaxed density: with `M = Gamma L` the closed form `Gamma_eff = Gamma B^T`,
/// `B = W_SS^-1 W[S,:] = T^-T L^T`, so each form `k` is fitted by `c_k = T^-T (L^T x_k)` and
/// `zeta_s = sum_k lambda_k c_ks rho_k`, `C = (1/2) sum_k lambda_k c_k c_k^T`. `canonical` holds
/// the orbitals the forms are written over (`m x q`, orthonormal frame, columns) and `frame` the
/// same orbitals as raw atomic-orbital coefficients. The exact grid Hartree term of the forms is
/// removed by the contraction.
pub fn forms_pair_action<'a, R: MolecularReal>(
    eri: &Eri<R>,
    canonical: &DMatrix<R>,
    frame: DMatrix<R>,
    forms: &'a [Form<R>],
) -> Result<PairAction<'a, R>> {
    let plan = Arc::new(eri.fixed_pivot_plan()?);
    let r = plan.rank();
    let q = canonical.ncols();
    if frame.shape() != canonical.shape() || forms.iter().any(|f| f.orbitals() != q) {
        return Err(invalid(
            "the forms must be written over the orbitals of the frame",
        ));
    }
    let base = base_of(eri);
    let flat = |x: &DMatrix<R>| -> Vec<R> {
        let mut v = Vec::with_capacity(q * q);
        for i in 0..q {
            for j in 0..q {
                v.push(x[(i, j)]);
            }
        }
        v
    };
    let mut leaves = DMatrix::<R>::zeros(q * q, r);
    for l in 0..r {
        let a = canonical.tr_mul(&(base.factor(l) * canonical));
        leaves.set_column(l, &nalgebra::DVector::from_vec(flat(&a)));
    }
    let k = forms.len();
    let mut x = DMatrix::<R>::zeros(q * q, k);
    for (j, form) in forms.iter().enumerate() {
        x.set_column(j, &nalgebra::DVector::from_vec(flat(&form.dense())));
    }
    // c_k = T^-T (L^T x_k): `r x k`.
    let projected = leaves.transpose() * &x;
    let fit = plan
        .triangle
        .tr_solve_lower_triangular(&projected)
        .ok_or_else(|| invalid("a Cholesky pivot is singular"))?;
    let mut weighted_fit = fit.clone();
    for (j, form) in forms.iter().enumerate() {
        weighted_fit.column_mut(j).scale_mut(form.lambda);
    }
    // zeta_s = sum_k lambda_k c_ks rho_k and C = (1/2) sum_k lambda_k c_k c_k^T.
    let z = &x * weighted_fit.transpose();
    let c = (&weighted_fit * fit.transpose()) * R::constant(0.5);
    Ok(PairAction {
        plan,
        frame,
        z,
        c,
        exact: forms,
        crossing: None,
        leaves: None,
    })
}

/// `U (U^T G U ∘ f) U^T` for the derivative of `S^-1/2`: the matrix `M` with
/// `sum_{mu a} G_{mu a} d(S^-1/2)_{mu a} = sum M_{mu nu} dS_{mu nu}` (`S = U diag(s) U^T`,
/// `f_ij = (s_i^-1/2 - s_j^-1/2) / (s_i - s_j)`, `f_ii = -s_i^-3/2 / 2`). Not symmetrized: `dS` is.
pub fn inverse_root_adjoint<R: MolecularReal>(
    s: &DMatrix<R>,
    g: &DMatrix<R>,
) -> Result<DMatrix<R>> {
    let m = s.nrows();
    if s.shape() != (m, m) || g.shape() != (m, m) {
        return Err(invalid("the overlap and its adjoint must be m x m"));
    }
    let (values, u) = real_eigen((s + s.transpose()) * R::constant(0.5))?;
    if values.iter().any(|&v| v <= R::ZERO) {
        return Err(invalid("the overlap matrix is not positive definite"));
    }
    let root: Vec<R> = values.iter().map(|v| v.powf(R::constant(-0.5))).collect();
    let rotated = u.transpose() * g * &u;
    let scaled = DMatrix::from_fn(m, m, |i, j| {
        let divided = if (values[i] - values[j]).mag()
            <= R::OVERLAP_DEGENERACY * values[i].larger(values[j])
        {
            R::constant(-0.5) * root[i] / values[i]
        } else {
            (root[i] - root[j]) / (values[i] - values[j])
        };
        rotated[(i, j)] * divided
    });
    Ok(&u * scaled * u.transpose())
}

/// The grid values of the columns of `coefficients` (`m x q`) over the stored samples `rows`
/// (`m` rows of `n` points): `q x n`, orbital-major, in the scalar of the calculation.
fn on_grid_columns<R: MolecularReal>(
    ctx: &Context,
    samples: &mandacaru_math::storage::RealSamples,
    coefficients: &DMatrix<R>,
    n: usize,
) -> Result<mandacaru_math::Buffer<R>> {
    let (m, q) = coefficients.shape();
    let mut out = ctx.allocate::<R>(product(&[q.max(1), n])?)?;
    out.as_mut_slice().fill(R::ZERO);
    let mut row = ctx.allocate::<R>(n)?;
    for a in 0..m {
        samples.read_range(a * n, row.as_mut_slice())?;
        for p in 0..q {
            let c = coefficients[(a, p)];
            if c != R::ZERO {
                for (to, from) in out.as_mut_slice()[p * n..(p + 1) * n]
                    .iter_mut()
                    .zip(row.as_slice())
                {
                    *to += c * *from;
                }
            }
        }
    }
    Ok(out)
}

/// Rows of points handled at once by the dense products of the grid contraction.
const POINT_BLOCK: usize = 4096;

impl<R: MolecularReal> CrossingProbes<R> {
    /// How many cut leaves there are.
    pub fn len(&self) -> usize {
        self.cuts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    /// `(leaf, relative gap)` of the `k`-th cut leaf, ascending in gap.
    pub fn cut(&self, k: usize) -> (usize, R) {
        (self.cuts[k].leaf, self.cuts[k].gap)
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The derivative (three per atom, per Bohr) of the relative gap of the `k`-th cut leaf of
    /// `probes` ([`CrossingProbes`]) over the orbitals `frame` (raw atomic-orbital coefficients):
    /// the explicit derivative at fixed coefficients of the pivot-side differential of the gap,
    /// with its Lowdin-frame term. It leaves out the response of the orbitals themselves.
    pub fn gap_gradient(
        &self,
        plan: &Arc<PivotPlan<R>>,
        frame: &DMatrix<R>,
        probes: &CrossingProbes<R>,
        k: usize,
    ) -> Result<Vec<R>> {
        let cut = &probes.cuts[k];
        let (n2, r) = probes.leaves.shape();
        let mut y = DMatrix::<R>::zeros(n2, r);
        y.set_column(cut.leaf, &DVector::from_column_slice(&cut.direction));
        let overlap = DMatrix::from_row_slice(self.m(), self.m(), self.overlap.as_slice());
        let basis_to_lowdin = &overlap * &self.lowdin * frame;
        let (z, c, leaves) = if self.fitted() {
            let q = frame.ncols();
            (
                DMatrix::zeros(q * q, 0),
                DMatrix::zeros(0, 0),
                Some(frame_leaves(&basis_to_lowdin, &y)),
            )
        } else {
            let eri = R::whole_eri(self)?;
            let columns = self.paw_supercell.as_ref().map(|s| s.columns.as_ref());
            let (z, c) = pivot_adjoint_for_eri(
                &eri,
                plan,
                columns,
                Some(&basis_to_lowdin),
                &y,
                &probes.leaves,
            )?;
            (z, c, None)
        };
        let action = PairAction {
            plan: Arc::clone(plan),
            frame: frame.clone(),
            z,
            c,
            exact: &[],
            crossing: None,
            leaves,
        };
        let (explicit, overlap) = self.pair_action_gradient(&action)?;
        // The frame term joins the energy-weighted density as `-sym(M)`: its derivative is the
        // weighted-density term alone (the nuclear repulsion of the fixed-density gradient is not a
        // derivative of the gap).
        let weighted = self
            .weighted_density_gradient(&((&overlap + overlap.transpose()) * R::constant(-0.5)))?;
        Ok(explicit
            .iter()
            .zip(&weighted)
            .map(|(e, w)| *e + *w)
            .collect())
    }

    /// The crossing of the cut leaf of the smallest gap of `probes` along the geometry, written
    /// to the model's slot: its gap rate is the largest component of [`Self::gap_gradient`], its
    /// distance `gap / rate`. A report only: the force is refused by gap
    /// ([`MIN_TRUNCATION_GAP`]), not by this distance, and the leaf of the smallest gap is not
    /// always the nearest crossing (probing several leaves of an H4 row found a nearer one at
    /// another leaf). `None` when no leaf is cut.
    fn crossing(
        &self,
        plan: &Arc<PivotPlan<R>>,
        frame: &DMatrix<R>,
        probes: &CrossingProbes<R>,
    ) -> Result<Option<Crossing>> {
        let Some(cut) = probes.cuts.first() else {
            return Ok(None);
        };
        let rate = self
            .gap_gradient(plan, frame, probes, 0)?
            .iter()
            .fold(R::ZERO, |a, b| a.larger(b.mag()));
        // The report is read outside the calculation (the run log): rounded out once.
        let crossing = Crossing {
            leaf: cut.leaf,
            gap: cut.gap.report(),
            rate: rate.report(),
            distance: if rate > R::ZERO {
                (cut.gap / rate).report()
            } else {
                f64::INFINITY
            },
        };
        *probes.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(crossing);
        Ok(Some(crossing))
    }

    /// The explicit derivative (three per atom, Hartree per Bohr) of the pivot-side differential
    /// `action` of a fixed-pivot Cholesky model, and the matrix `M` (`m x m`, raw atomic-orbital
    /// basis) of its Lowdin-frame term `sum M_{mu nu} dS_{mu nu}`, which the caller subtracts from
    /// the energy-weighted density of `fixed_density_gradient` (that term is `-tr[W dS]`).
    /// [`Self::prepare_pair_action`] and [`Self::pair_action_gradient_prepared`] in one: a caller
    /// with several differentials of one model prepares once.
    pub fn pair_action_gradient(&self, action: &PairAction<'_, R>) -> Result<(Vec<R>, DMatrix<R>)> {
        let prepared = self.prepare_pair_action(action)?;
        self.pair_action_gradient_prepared(&prepared, action)
    }

    /// The pair-side strain contraction (`dE / d eps` per cell) of a PAW-LCAO supercell: the
    /// shape and preparation checks at this scalar, the contraction by the supercell engine
    /// ([`MolecularReal::supercell_pair_stress`]).
    pub fn pair_action_stress_prepared(
        &self,
        prepared: &PreparedPairAction<R>,
        action: &PairAction<'_, R>,
    ) -> Result<([[R; 3]; 3], DMatrix<R>)> {
        self.require_pair_action_shapes(action)?;
        prepared.require_matches(action)?;
        R::supercell_pair_stress(self, action)
    }

    fn require_pair_action_shapes(&self, action: &PairAction<'_, R>) -> Result<()> {
        let (m, q, r) = (self.m(), action.frame.ncols(), action.plan.rank());
        if action.frame.nrows() != m
            || action.z.shape() != (q * q, r)
            || action.c.shape() != (r, r)
            || action.plan.m != m
            || action.exact.iter().any(|f| f.orbitals() != q)
            || action.leaves.as_ref().is_some_and(|l| l.nrows() != m * m)
        {
            return Err(invalid(
                "the pivot-side differential must match the basis and the factorization",
            ));
        }
        Ok(())
    }

    /// The pivot-side differential `action` as Coulomb forms over the Lowdin orbitals: the
    /// energy is `sum_k lambda_k (rho_k|rho_k) / 2` of `rho_k = sum X_k,ab phi_a phi_b` (`forms`),
    /// and `kappas` (one per pivot, with its orbital pair) weight the motion of the pivot
    /// orbitals with the overlap (the frame term).
    pub(crate) fn pair_forms(&self, action: &PairAction<'_, R>) -> Result<PairForms<R>> {
        let (m, q, r) = (self.m(), action.frame.ncols(), action.plan.rank());
        let overlap = DMatrix::from_row_slice(m, m, self.overlap.as_slice());
        let s_half = &overlap * &self.lowdin;
        let c = &s_half * &action.frame;
        let mut pivots = Vec::with_capacity(r);
        let mut unit_pairs = Vec::with_capacity(r);
        let mut z_tilde = Vec::with_capacity(r);
        let mut forms: Vec<(R, DMatrix<R>)> = Vec::with_capacity(2 * r + r + action.exact.len());
        let half = R::constant(0.5);
        for s in 0..r {
            let (a, b) = action.plan.orbitals(s);
            pivots.push((a, b));
            let mut e_s = DMatrix::<R>::zeros(m, m);
            e_s[(a, b)] += half;
            e_s[(b, a)] += half;
            let z_s = DMatrix::from_fn(q, q, |i, j| {
                half * (action.z[(i * q + j, s)] + action.z[(j * q + i, s)])
            });
            let z_low = &c * z_s * c.transpose();
            forms.push((half, &z_low + &e_s));
            forms.push((-half, &z_low - &e_s));
            z_tilde.push(z_low);
            unit_pairs.push(e_s);
        }
        if r > 0 {
            let (mu, v) = real_eigen(-(&action.c + action.c.transpose()) * half)?;
            for k in 0..r {
                if mu[k].mag() <= R::constant(1e-16) {
                    continue;
                }
                let mut rho_k = DMatrix::<R>::zeros(m, m);
                for s in 0..r {
                    rho_k += &unit_pairs[s] * v[(s, k)];
                }
                forms.push((R::constant(2.) * mu[k], rho_k));
            }
        }
        for form in action.exact {
            forms.push((-form.lambda, &c * form.dense() * c.transpose()));
        }
        let mut kappas = Vec::with_capacity(r);
        for s in 0..r {
            let mut kappa = z_tilde[s].clone();
            for sp in 0..r {
                let w = R::constant(-2.) * action.c[(s, sp)];
                if w != R::ZERO {
                    kappa += &unit_pairs[sp] * w;
                }
            }
            kappas.push(kappa);
        }
        Ok(PairForms {
            forms,
            kappas,
            pivots,
        })
    }

    /// The part of the contraction of `action` that depends on the model and the geometry alone:
    /// the pivots, the frame and, for a truncated model, the crossing of its cut leaf of the
    /// smallest gap, measured here and written to the model's slot
    /// ([`PreparedPairAction`]). Any differential of the same model applies to it.
    pub fn prepare_pair_action(&self, action: &PairAction<'_, R>) -> Result<PreparedPairAction<R>> {
        self.require_pair_action_shapes(action)?;
        let stage = self.context.stage("pair action crossing");
        let crossing = match &action.crossing {
            Some(probes) => self.crossing(&action.plan, &action.frame, probes)?,
            None => None,
        };
        drop(stage);
        let cuts: Vec<(usize, R)> = action.crossing.as_ref().map_or_else(Vec::new, |p| {
            p.cuts.iter().map(|c| (c.leaf, c.gap)).collect()
        });
        let bytes = product(&[
            std::mem::size_of::<R>(),
            action.plan.rank() + action.frame.len() + 2 * cuts.len() + 4,
        ])?;
        Ok(PreparedPairAction {
            pivots: action.plan.pivots.clone(),
            frame: action.frame.clone(),
            cuts,
            crossing,
            memory: self.context.reserve(bytes)?,
        })
    }

    /// [`Self::pair_action_gradient`] of a differential `action` of the model `prepared` was built
    /// for ([`Self::prepare_pair_action`]): the crossing is not measured again (it is written to
    /// the model's slot from the preparation), and a differential of another model is refused.
    ///
    /// Per pivot `s` (`pi_s = phi^L_a phi^L_b`, the orbital pair of the pivot), the potentials
    /// `P_s = V[pi_s]` and `Q_s = V[zeta_s - 2 sum_s' C_ss' pi_s']` come from one complex Poisson
    /// transform (the isolated kernel is real, so the two real fields do not mix); the action on
    /// the orbitals is `2 P_s Z_s phi` and on the pivot orbitals `Q_s phi_b` and `Q_s phi_a`. The
    /// forms of `exact` subtract their exact Hartree action `2 lambda V[rho] x phi`. The grid
    /// holds `q + m` orbital rows and a few more grid-sized fields; no array has `r` rows. The
    /// pivots run in windows, one per lane with a solver of its own, and their sums are formed
    /// in pivot order, so the lane count never reaches the result.
    pub fn pair_action_gradient_prepared(
        &self,
        prepared: &PreparedPairAction<R>,
        action: &PairAction<'_, R>,
    ) -> Result<(Vec<R>, DMatrix<R>)> {
        let (m, g) = (self.m(), self.grid.index.points());
        let q = action.frame.ncols();
        let r = action.plan.rank();
        self.require_pair_action_shapes(action)?;
        prepared.require_matches(action)?;
        if let (Some(probes), Some(crossing)) = (&action.crossing, prepared.crossing) {
            *probes.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(crossing);
        }
        if let Some(source) = &self.paw_supercell {
            return R::supercell_pair_action(self, source, action);
        }
        if self.atomic.is_some() {
            if self.corrections.is_some() {
                return Err(mandacaru_math::Error::Unsupported(
                    "analytic forces of a truncated double-factorized model are not implemented on PAW-NAO yet"
                        .into(),
                ));
            }
            return self.atomic_pair_action_gradient(action);
        }
        self.context.run(|| {
            let ctx = &self.context;
            let dv = R::constant(self.grid.index.dv());
            // The Lowdin orbitals the pivots index, as the factorization saw them.
            let identity = DMatrix::<R>::identity(m, m);
            let stage = ctx.stage("pair action orbitals");
            let phi_l = on_grid_columns(ctx, &self.orthonormal_samples, &identity, g)?;
            let phi_f = on_grid_columns(ctx, &self.samples, &action.frame, g)?;
            drop(stage);
            let phi_t = DMatrixView::from_slice(phi_f.as_slice(), g, q);
            let mut act = ctx.allocate::<R>(product(&[q.max(1), g])?)?;
            let mut pivot_act = ctx.allocate::<R>(product(&[m, g])?)?;
            let poisson = if self.grid.periodic {
                Poisson::<R>::periodic(ctx, &self.grid)?
            } else {
                Poisson::<R>::isolated(ctx, &self.grid)?
            };
            let orbitals: Vec<(usize, usize)> = (0..r).map(|s| action.plan.orbitals(s)).collect();
            // A pivot's solve is one serial computation that reads the shared orbitals and
            // changes nothing, so the pivots of a window run side by side, one per lane. Their
            // sums over the pivots are then formed in pivot order, as the serial loop forms them,
            // so the bits do not depend on the lane count. A lane holds a solver of its own and
            // the source field; a window holds each pivot's potential and orbital action. One
            // lane keeps the solver (its transform runs on the whole width) and a window of one,
            // so it holds what a serial loop holds; more lanes each fork a one-worker solver,
            // which gives the same bits. The lanes fill at most half of what is free and the
            // window a quarter of it.
            let stage = ctx.stage("pair action pivots");
            let word = std::mem::size_of::<R>();
            let slot = product(&[g, 2 * word + word * q])?;
            let lane_bytes = poisson
                .fork_bytes()
                .saturating_add(product(&[g, 2 * word])?);
            // A lane takes a pivot of the window, so there are never more lanes than the window
            // holds.
            let slots = (ctx.free_budget_bytes() / 4 / slot.max(1)).max(1);
            let lanes = ctx
                .lanes(Level::Threads, r.max(1))
                .min(ctx.free_budget_bytes() / 2 / lane_bytes.max(1))
                .min(slots)
                .max(1);
            let window = if lanes == 1 {
                1
            } else {
                (4 * lanes).min(r.max(1)).min(slots)
            };
            let (mut states, mut spare) = if lanes == 1 {
                let lane = PivotLane {
                    poisson,
                    source: ctx.allocate::<Complex<R>>(g)?,
                };
                (vec![lane], None)
            } else {
                let states = (0..lanes)
                    .map(|_| {
                        Ok(PivotLane {
                            poisson: poisson.fork(ctx)?,
                            source: ctx.allocate::<Complex<R>>(g)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                (states, Some(poisson))
            };
            let window_bytes = ctx.reserve(product(&[window, slot])?)?;
            let (pair_z, pair_c) = (&action.z, &action.c);
            for first in (0..r).step_by(window) {
                let count = window.min(r - first);
                let results = ctx.map_tasks(Level::Threads, &mut states, count, |lane, t| {
                    let s = first + t;
                    let (a, b) = orbitals[s];
                    let mut transformed = vec![R::ZERO; q * g];
                    let source = lane.source.as_mut_slice();
                    // T_s = Phi Z_s (points x q) and zeta_s(i) = Phi(i) . T_s(i).
                    let z_s = DMatrix::from_fn(q, q, |i, j| pair_z[(i * q + j, s)]);
                    for start in (0..g).step_by(POINT_BLOCK) {
                        let count = POINT_BLOCK.min(g - start);
                        let block = phi_t.rows(start, count);
                        let tb = block * &z_s;
                        for i in 0..count {
                            source[start + i].im = block.row(i).dot(&tb.row(i));
                        }
                        let mut target = DMatrixViewMut::from_slice(&mut transformed, g, q);
                        target.rows_mut(start, count).copy_from(&tb);
                    }
                    let row = |index: usize| &phi_l.as_slice()[index * g..(index + 1) * g];
                    for ((value, x), y) in source.iter_mut().zip(row(a)).zip(row(b)) {
                        value.re = *x * *y;
                    }
                    // kappa_s = zeta_s - 2 sum_s' C_ss' pi_s'.
                    for (sp, &(ap, bp)) in orbitals.iter().enumerate() {
                        let w = R::constant(-2.) * pair_c[(s, sp)];
                        if w == R::ZERO {
                            continue;
                        }
                        for ((value, x), y) in source.iter_mut().zip(row(ap)).zip(row(bp)) {
                            value.im += w * *x * *y;
                        }
                    }
                    let mut solved = vec![Complex::<R>::default(); g];
                    lane.poisson
                        .solve_into(lane.source.as_slice(), &mut solved)?;
                    Ok(PivotResult {
                        solved,
                        transformed,
                    })
                })?;
                // In the order of the pivots: the orbital side, act_p += 2 P_s (Z_s phi)_p, and
                // the pivot side, dE contains int Q_s d(phi_a phi_b).
                for (t, result) in results.into_iter().enumerate() {
                    let (a, b) = orbitals[first + t];
                    for p in 0..q {
                        let target = &mut act.as_mut_slice()[p * g..(p + 1) * g];
                        let source = &result.transformed[p * g..(p + 1) * g];
                        for ((t, x), v) in target.iter_mut().zip(source).zip(&result.solved) {
                            *t += R::constant(2.) * v.re * *x;
                        }
                    }
                    // Row `a` then row `b`: each element is touched once per pivot (twice, in
                    // this order, when a pivot pairs an orbital with itself).
                    for (row, partner) in [(a, b), (b, a)] {
                        let target = &mut pivot_act.as_mut_slice()[row * g..(row + 1) * g];
                        let other = &phi_l.as_slice()[partner * g..(partner + 1) * g];
                        for ((t, v), x) in target.iter_mut().zip(&result.solved).zip(other) {
                            *t += v.im * *x;
                        }
                    }
                }
            }
            drop(window_bytes);
            // The exact solver is the one of the single lane, or the one kept beside the forks.
            let mut poisson = match spare.take() {
                Some(whole) => whole,
                None => states.pop().map(|lane| lane.poisson).ok_or_else(|| {
                    invalid("the pivot loop has no lane to take its solver back from")
                })?,
            };
            drop(states);
            drop(stage);
            // The exact Hartree action of the forms, removed: act_p -= 2 lambda V[rho] (x phi)_p.
            let stage = ctx.stage("pair action exact forms");
            let mut source = ctx.allocate::<Complex<R>>(g)?;
            let mut solved = ctx.allocate::<Complex<R>>(g)?;
            let mut transformed = ctx.allocate::<R>(product(&[q.max(1), g])?)?;
            let mut rho = ctx.allocate::<R>(g)?;
            for form in action.exact {
                for start in (0..g).step_by(POINT_BLOCK) {
                    let count = POINT_BLOCK.min(g - start);
                    let block = phi_t.rows(start, count);
                    let (pu, pv) = (block * &form.u, block * &form.v);
                    for i in 0..count {
                        rho.as_mut_slice()[start + i] = pu.row(i).dot(&pv.row(i));
                    }
                }
                for i in 0..g {
                    source.as_mut_slice()[i] = Complex::new(rho.as_slice()[i], R::ZERO);
                }
                poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
                for start in (0..g).step_by(POINT_BLOCK) {
                    let count = POINT_BLOCK.min(g - start);
                    let block = phi_t.rows(start, count);
                    let (mut pu, mut pv) = (block * &form.u, block * &form.v);
                    for i in 0..count {
                        let weight = form.lambda * solved.as_slice()[start + i].re;
                        pu.row_mut(i).scale_mut(weight);
                        pv.row_mut(i).scale_mut(weight);
                    }
                    let acted =
                        (pv * form.u.transpose() + pu * form.v.transpose()) * R::constant(0.5);
                    let mut target = DMatrixViewMut::from_slice(transformed.as_mut_slice(), g, q);
                    target.rows_mut(start, count).copy_from(&acted);
                    for p in 0..q {
                        for i in 0..count {
                            act.as_mut_slice()[p * g + start + i] -=
                                R::constant(2.) * transformed.as_slice()[p * g + start + i];
                        }
                    }
                }
            }
            drop(stage);
            drop((source, solved, transformed, rho, phi_f, phi_l));
            // The motion of the basis functions at fixed coefficients: the orbitals over the
            // frame (raw coefficients) and the Lowdin orbitals (the columns of `lowdin`).
            let stage = ctx.stage("pair action basis motion");
            let orbital_columns: Vec<Vec<R>> = (0..q)
                .map(|p| action.frame.column(p).iter().copied().collect())
                .collect();
            let mut total = self.action_gradient(&orbital_columns, act.as_slice())?;
            let lowdin_columns: Vec<Vec<R>> = (0..m)
                .map(|a| self.lowdin.column(a).iter().copied().collect())
                .collect();
            let pivot_total = self.action_gradient(&lowdin_columns, pivot_act.as_slice())?;
            for (t, v) in total.iter_mut().zip(&pivot_total) {
                *t += *v;
            }
            drop(stage);
            // The frame term: G_{mu a} = int A_a chi_mu is dE / d(S^-1/2)_{mu a}.
            let stage = ctx.stage("pair action frame term");
            let mut frame_gradient = DMatrix::<R>::zeros(m, m);
            let mut row_values = ctx.allocate::<R>(g)?;
            for mu in 0..m {
                self.samples.read_range(mu * g, row_values.as_mut_slice())?;
                for a in 0..m {
                    let mut s = RunningSum::<R>::new();
                    for (x, y) in pivot_act.as_slice()[a * g..(a + 1) * g]
                        .iter()
                        .zip(row_values.as_slice())
                    {
                        s.add(*x * *y);
                    }
                    frame_gradient[(mu, a)] = s.value() * dv;
                }
            }
            let overlap = DMatrix::from_row_slice(m, m, self.overlap.as_slice());
            let frame = inverse_root_adjoint(&overlap, &frame_gradient)?;
            drop(stage);
            Ok((total, frame))
        })
    }
}

impl<R: MolecularReal + mandacaru_periodic::solver::Solvable> MolecularIntegrals<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    fn supercell_pair_forms_and_frame(
        &self,
        source: &super::integrals::PawSupercellSource<R>,
        action: &PairAction<'_, R>,
    ) -> Result<(Vec<(R, DMatrix<R>)>, DMatrix<R>)> {
        let PairForms {
            forms,
            kappas,
            pivots,
        } = self.pair_forms(action)?;
        let overlap = DMatrix::from_row_slice(self.m(), self.m(), self.overlap.as_slice());
        let s_half = &overlap * &self.lowdin;
        let m_low = source.coulomb.pair_frame_gradient(&kappas, &pivots)?;
        let frame_gradient = &s_half * m_low;
        Ok((forms, inverse_root_adjoint(&overlap, &frame_gradient)?))
    }

    /// The pair-side contraction of a PAW-LCAO supercell, by the supercell's engine in the scalar
    /// of the calculation ([`MolecularReal::supercell_pair_action`]).
    pub(crate) fn paw_supercell_pair_action_gradient(
        &self,
        source: &super::integrals::PawSupercellSource<R>,
        action: &PairAction<'_, R>,
    ) -> Result<(Vec<R>, DMatrix<R>)> {
        let (forms, frame) = self.supercell_pair_forms_and_frame(source, action)?;
        let two = crate::periodic::paw::two_body_gradient_without_onsite_on(
            &self.context,
            &source.setup,
            source.mesh,
            &self.lowdin,
            &forms,
            &source.engine,
        )?;
        let cells = product(&source.mesh)?;
        let atoms = source.setup.centers.len();
        let per_atom = two.total();
        let mut total = vec![R::ZERO; product(&[cells, atoms, 3])?];
        for cell in 0..cells {
            for (atom, g) in per_atom.iter().enumerate() {
                for axis in 0..3 {
                    total[(cell * atoms + atom) * 3 + axis] = g[axis] / R::constant(cells as f64);
                }
            }
        }
        Ok((total, frame))
    }

    /// The pair-side strain contraction (`dE / d eps` per cell) of a PAW-LCAO supercell, formed in
    /// the scalar of the calculation and reported as float64 (the checks of
    /// [`MolecularIntegrals::pair_action_stress_prepared`] made).
    pub(crate) fn pair_action_stress_core(
        &self,
        action: &PairAction<'_, R>,
    ) -> Result<([[R; 3]; 3], DMatrix<R>)> {
        let source = self.paw_supercell.as_ref().ok_or_else(|| {
            mandacaru_math::Error::Unsupported(
                "analytic crystal stress is only implemented for a PAW-LCAO supercell".into(),
            )
        })?;
        let (forms, frame) = self.supercell_pair_forms_and_frame(source, action)?;
        let two = crate::periodic::paw::two_body_stress_without_onsite_on(
            &self.context,
            &source.setup,
            source.mesh,
            &self.lowdin,
            &forms,
            &source.engine,
        )?;
        let cells = R::constant(product(&source.mesh)? as f64);
        let raw = two.total();
        let scaled = std::array::from_fn(|a| std::array::from_fn(|b| raw[a][b] / cells));
        Ok((scaled, frame))
    }
}

impl MolecularIntegrals {
    /// The pivot-side differential of the Nystrom-consistent derivative of the Coulomb forms of
    /// `densities` ([`forms_pair_action`]): the correction to add to
    /// [`MolecularIntegrals::fixed_density_gradient`] (with the returned frame matrix subtracted
    /// from its `weighted`) so that the explicit derivative is that of the fixed-pivot model.
    pub fn form_pair_action<'a>(
        &self,
        densities: &'a super::variational_gradient::FixedDensities,
    ) -> Result<PairAction<'a>> {
        let eri = self.eri()?;
        let canonical = self
            .lowdin
            .clone()
            .lu()
            .solve(&densities.frame)
            .ok_or_else(|| invalid("the Lowdin matrix is singular"))?;
        forms_pair_action(&eri, &canonical, densities.frame.clone(), &densities.two)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::{cholesky_by_translation_orbits, packed_len, pair, Translations};
    use mandacaru_paw::pair_leaves::PairColumns;

    struct MatrixCols {
        m: usize,
        w: DMatrix<f64>,
    }

    impl PairColumns<f64> for MatrixCols {
        fn m(&self) -> usize {
            self.m
        }
        fn departures(&self) -> (f64, f64) {
            (0., 0.)
        }
        fn diagonal(&self) -> Result<Vec<f64>> {
            Ok((0..self.w.nrows()).map(|i| self.w[(i, i)]).collect())
        }
        fn column(&self, pivot: usize) -> Result<Vec<f64>> {
            Ok((0..self.w.nrows()).map(|i| self.w[(i, pivot)]).collect())
        }
    }

    #[test]
    fn translated_pivot_adjoint_matches_finite_differences() {
        let ctx = Context::new(Some(1), 1 << 24).unwrap();
        let m = 4usize;
        let n = packed_len(m).unwrap();
        // 2-cell translation swapping (0, 1) <-> (2, 3).
        let translations =
            Arc::new(Translations::new(vec![vec![0, 1, 2, 3], vec![2, 3, 0, 1]]).unwrap());
        let build_w = |eps: f64| -> DMatrix<f64> {
            let mut v = DMatrix::<f64>::zeros(n, 4);
            for a in 0..n {
                v[(a, 0)] = ((a + 1) as f64).sin() + 0.1 * eps * ((a + 2) as f64).cos();
                v[(a, 1)] = ((a + 3) as f64).cos() - 0.05 * eps * ((a + 1) as f64).sin();
            }
            // Symmetrize under translation.
            let mut w = DMatrix::<f64>::zeros(n, n);
            for a in 0..n {
                let (pa, pb) = crate::integrals::unpack_pair(a);
                let ta = pair(translations.orbital[1][pa], translations.orbital[1][pb]);
                for b in 0..n {
                    let (qa, qb) = crate::integrals::unpack_pair(b);
                    let tb = pair(translations.orbital[1][qa], translations.orbital[1][qb]);
                    let val = (0..2)
                        .map(|k| v[(a, k)] * v[(b, k)] + v[(ta, k)] * v[(tb, k)])
                        .sum::<f64>();
                    w[(a, b)] = val;
                }
            }
            for i in 0..n {
                let (pa, pb) = crate::integrals::unpack_pair(i);
                let ti = pair(translations.orbital[1][pa], translations.orbital[1][pb]);
                w[(i, i)] += 0.5 + 0.03 * eps * ((i.min(ti)) as f64 + 1.).sin();
            }
            w
        };
        let w0 = build_w(0.);
        let cols0 = MatrixCols { m, w: w0.clone() };
        let eri0 = cholesky_by_translation_orbits(&ctx, &cols0, &translations, 0.2, None).unwrap();
        let plan = eri0.fixed_pivot_plan().unwrap();
        let r_col = plan.rank();
        let y = DMatrix::from_fn(m * m, r_col, |i, c| {
            let (p, q) = (i / m, i % m);
            ((p + q + 1) as f64 * (c + 1) as f64).sin() * 0.1
        });
        let (z, c_mat) = translated_pivot_adjoint(&eri0, &cols0, None, &y).unwrap();

        let eval = |eps: f64| -> f64 {
            let w = build_w(eps);
            let cols = MatrixCols { m, w };
            let eri = cholesky_by_translation_orbits(
                &ctx,
                &cols,
                &translations,
                0.2,
                Some((eri0.pivots().unwrap(), eri0.kept().unwrap())),
            )
            .unwrap();
            let mut sum = 0.;
            for col in 0..r_col {
                let l_mat = eri.factor(col);
                for p in 0..m {
                    for q in 0..m {
                        sum += y[(p * m + q, col)] * l_mat[(p, q)];
                    }
                }
            }
            sum
        };
        let h = 1e-6;
        let fd = (eval(h) - eval(-h)) / (2. * h);
        let dw = (build_w(h) - build_w(-h)) / (2. * h);
        let mut analytic = 0.;
        for s in 0..r_col {
            let ps = plan.pivots[s];
            for p in 0..m {
                for q in 0..m {
                    analytic += z[(p * m + q, s)] * dw[(pair(p, q), ps)];
                }
            }
            for sp in 0..r_col {
                analytic -= c_mat[(s, sp)] * dw[(ps, plan.pivots[sp])];
            }
        }
        let miss = (analytic - fd).abs();
        assert!(
            miss < 1e-9,
            "analytic={analytic:.12} fd={fd:.12} miss={miss:.3e}"
        );
    }
}
