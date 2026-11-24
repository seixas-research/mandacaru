//! The analytic derivative of a fixed-pivot Cholesky model of the two-electron integrals, and of
//! its double-factorized truncation (`dev_plan/FACTORIZED_FORCES_PLAN.md`, FF-3a and FF-4c).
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
//! `P = M^T L` of the adjoint ([`crate::math::pivoted_cholesky`]). The factors themselves are
//! never differentiated, and nothing larger than `r` matrices of the orbital count squared
//! (`r q^2` numbers) is stored: this module holds the algebra that builds `(Z, C)`, and
//! [`MolecularIntegrals::pair_action_gradient`] the grid contraction (two Poisson solutions per
//! pivot, packed in one complex transform).
//!
//! Two consumers build `(Z, C)`:
//!
//! * the fitted Coulomb forms of a relaxed density ([`forms_pair_action`]): `M = Gamma L`, the
//!   Nystrom effective density `Gamma_eff = Gamma B^T` of the plan (FF-3a);
//! * the truncated double factorization ([`truncation_response`]): `M = [Y_l]`, with `Y_l` the
//!   image of the leaf's density under the Frechet map of its eigenvalue truncation (FF-4c). It is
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
    variational_gradient::Form,
    MolecularIntegrals,
};
use crate::math::{fft::Poisson, linalg::real_eigen};
use crate::quantum::C64;
use crate::{product, Context, Reservation, Result};
use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut, DVector};
use std::sync::{Arc, Mutex};

/// The pivot-side pieces `(Z, C)` of a differential (see the module documentation) over the
/// orbitals `frame` (`m x q`, raw atomic-orbital coefficients, columns): `z` holds `Z_s` as the
/// row-major `q x q` matrix of column `s` (`q^2 x r`), `c` is `C` (`r x r`, symmetric) and `exact`
/// the forms (over `frame`) whose exact grid Hartree term the contraction removes, so that the
/// result is the correction to add to the exact-Coulomb derivative.
///
/// `crossing` is set by the truncated double factorization: the cut leaves, of which the
/// contraction measures the crossing of the smallest gap and records it on the model
/// ([`MolecularIntegrals::pair_action_gradient`]).
pub struct PairAction<'a> {
    pub plan: Arc<PivotPlan>,
    pub frame: DMatrix<f64>,
    pub z: DMatrix<f64>,
    pub c: DMatrix<f64>,
    pub exact: &'a [Form],
    pub crossing: Option<CrossingProbes>,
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
/// numbers, far above the `r m^2` of the factors that bound what a force may keep
/// (`FACTORIZED_FORCES_PLAN.md` section 18).
pub struct PreparedPairAction {
    pivots: Vec<usize>,
    frame: DMatrix<f64>,
    /// `(leaf, relative gap)` of the cut leaves the crossing was measured for, ascending in gap.
    cuts: Vec<(usize, f64)>,
    crossing: Option<Crossing>,
    memory: Reservation,
}

impl PreparedPairAction {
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
    fn require_matches(&self, action: &PairAction<'_>) -> Result<()> {
        let frame_close = self.frame.shape() == action.frame.shape()
            && self
                .frame
                .iter()
                .zip(action.frame.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-12);
        let cuts_close = match &action.crossing {
            None => self.cuts.is_empty(),
            Some(probes) => {
                probes.cuts.len() == self.cuts.len()
                    && probes.cuts.iter().zip(&self.cuts).all(|(c, &(leaf, gap))| {
                        c.leaf == leaf && (c.gap - gap).abs() <= 1e-10 * gap.abs().max(1e-300)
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

/// The relative gap between a kept and a dropped eigenvalue of a Cholesky leaf,
/// `|lambda_t - lambda_s| / |lambda_t|`, below which the Frechet map is refused as singular.
const SINGULAR_GAP: f64 = 1e-12;

/// The relative magnitude gap of a Cholesky leaf, `||lambda_t| - |lambda_s|| / |lambda_t|` between
/// a kept `t` and a dropped `s` eigenvalue ([`straddling_gap`]), below which the force of a
/// truncated model is refused: the two are degenerate to this tolerance, which of them the model
/// keeps is not defined, and the truncated energy can jump within a displacement as small as the
/// gap's. No gap at which the force fails was reached (`FACTORIZED_FORCES_PLAN.md` 15.2): on cuts
/// of leaf 64 of water the force matches the replay oracle to 1e-6 eV/A down to a gap of 1.7e-6
/// (7.5e-7 eV/A at an oracle step of 3.5e-7 Bohr), and below it the oracle's own noise, about
/// 3.5e-13 eV/A divided by its step, hides any force error at every gap measured down to 1.4e-7.
/// The tolerance is therefore the default of the measurement rule, 1e-5, with no failing gap
/// behind it: a wider margin than the 5.4e-6 and 1.7e-6 rows that were verified.
pub const MIN_TRUNCATION_GAP: f64 = 1e-5;

/// The base of an augmented factorization (the Cholesky vectors).
fn base_of(eri: &Eri) -> &Eri {
    match eri {
        Eri::Augmented { base, .. } => base,
        other => other,
    }
}

/// `(M T^-1)` of a general `rows x r` matrix, `T` lower triangular: `T^T X^T = M^T`, solved with
/// the transposed triangle read in place (no `r x r` copy).
fn right_inverse(triangle: &DMatrix<f64>, m: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let mut x = m.transpose();
    if !triangle.tr_solve_lower_triangular_mut(&mut x) {
        return Err(invalid("a Cholesky pivot is singular"));
    }
    Ok(x.transpose())
}

/// `C = T^-T P~ T^-1` of the adjoint ([`crate::math::pivoted_cholesky::PivotedCholesky::adjoint`]),
/// for `P = M^T L` given by its lower triangle: `P~` is `P/2` mirrored from the strict lower
/// triangle (and `P_ii/2` on the diagonal). `P` is turned into `C` in place: with `T` and the
/// result, two `r x r` matrices are alive, not eight.
fn block_of(triangle: &DMatrix<f64>, mut p: DMatrix<f64>) -> Result<DMatrix<f64>> {
    let r = p.nrows();
    for i in 0..r {
        p[(i, i)] *= 0.5;
        for j in 0..i {
            let v = 0.5 * p[(i, j)];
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
            let v = 0.5 * (p[(i, j)] + p[(j, i)]);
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
pub fn pivot_adjoint(
    triangle: &DMatrix<f64>,
    y: &DMatrix<f64>,
    a: &DMatrix<f64>,
) -> Result<(DMatrix<f64>, DMatrix<f64>)> {
    if y.shape() != a.shape() || y.ncols() != triangle.nrows() {
        return Err(invalid(
            "the leaf densities and leaves must have one column per Cholesky vector",
        ));
    }
    let z = right_inverse(triangle, y)?;
    let c = block_of(triangle, y.transpose() * a)?;
    Ok((z, c))
}

/// The Frechet derivative of the truncation `A -> A~ = sum_{t kept} lambda_t u_t u_t^T` of a leaf,
/// applied (it is self-adjoint) to a symmetric `g`: `g_ts` in the eigenbasis is kept as it is
/// between two kept eigenpairs, multiplied by `lambda_t / (lambda_t - lambda_s)` between a kept
/// `t` and a dropped `s`, and dropped between two dropped ones (`FACTORIZED_FORCES_PLAN.md` 2.7).
/// `gap` takes the smallest magnitude gap `||lambda_t| - |lambda_s|| / |lambda_t|` met
/// ([`straddling_gap`]: the replay swaps a kept and a dropped eigenpair when their magnitudes
/// cross, a `+` and a `-` pair included); a kept and a dropped eigenvalue that coincide raise by
/// name.
pub fn frechet(split: &LeafSplit, g: &DMatrix<f64>, gap: &mut f64) -> Result<DMatrix<f64>> {
    let n = g.nrows();
    let (values, vectors) = (&split.values, &split.vectors);
    if let Some((_, _, nearest)) = straddling_gap(values, &split.kept) {
        *gap = gap.min(nearest);
    }
    let in_basis = vectors.transpose() * g * vectors;
    let mut out = DMatrix::<f64>::zeros(n, n);
    for t in 0..n {
        for s in 0..n {
            let factor = match (split.kept[t], split.kept[s]) {
                (true, true) => 1.,
                (false, false) => 0.,
                (kept_t, _) => {
                    let (kept, dropped) = if kept_t { (t, s) } else { (s, t) };
                    let (lk, ld) = (values[kept], values[dropped]);
                    let scale = lk.abs().max(f64::MIN_POSITIVE);
                    let relative = (lk - ld).abs() / scale;
                    if relative < SINGULAR_GAP {
                        return Err(crate::Error::Unsupported(format!(
                            "the analytic force of a truncated double-factorized model is singular \
                             here: a kept eigenvalue ({lk:.6e}) and a dropped one ({ld:.6e}) of one \
                             Cholesky leaf coincide to {relative:.1e}, so the kept set is not a smooth \
                             function of the geometry"
                        )));
                    }
                    lk / (lk - ld)
                }
            };
            out[(t, s)] = in_basis[(t, s)] * factor;
        }
    }
    Ok(vectors * out * vectors.transpose())
}

/// What a truncated double-factorized model adds to the variational force at fixed RDMs, relative
/// to the untruncated Cholesky model whose derivative the force path already takes.
pub struct Truncation {
    /// The orbitals the model is written over: the active ones (`m x n`, orthonormal frame).
    pub orbitals: DMatrix<f64>,
    /// The change of the generalized Fock block of the active orbitals
    /// `F = sum_l L_l c (G^_l - G_l)` (`m x n`, the orthonormal frame in its rows): the response
    /// of the orbitals to the truncated leaves, relative to the dense ones. It joins the
    /// generalized Fock matrix of the relaxation.
    pub fock: DMatrix<f64>,
    /// `E_df - E_dense` of the two-body energy at the density (Hartree).
    pub energy: f64,
    /// The pivot-side pieces over the active orbitals (`n^2 x r` and `r x r`), the difference of
    /// the truncated and the untruncated model.
    pub z: DMatrix<f64>,
    pub c: DMatrix<f64>,
    pub plan: Arc<PivotPlan>,
    /// The smallest relative magnitude gap between a kept and a dropped eigenvalue over the
    /// Cholesky leaves (infinite when no leaf drops anything).
    pub gap: f64,
    /// The cut leaves, to evaluate the rates of their gaps ([`CrossingProbes`]).
    pub probes: CrossingProbes,
}

/// The cut Cholesky leaves of a truncated model, ascending in relative gap, with what a force
/// needs to differentiate each gap: `gap = 1 - |lambda_s| / |lambda_t|` of the straddling pair
/// (kept `t`, dropped `s`) has the differential `<Y, dA>` of the rotated leaf `A = c^T L c`, with
/// `Y = (|lambda_s| / lambda_t^2) sgn(lambda_t) u_t u_t^T - sgn(lambda_s) u_s u_s^T / |lambda_t|`
/// (the Hellmann-Feynman derivative of each eigenvalue, `d lambda = u^T dA u`).
pub struct CrossingProbes {
    cuts: Vec<CutLeaf>,
    /// `A = [A_l]` (`n^2 x r`, row-major leaves): the pivot adjoint of a probe needs it.
    leaves: DMatrix<f64>,
    slot: Arc<Mutex<Option<Crossing>>>,
}

struct CutLeaf {
    leaf: usize,
    gap: f64,
    /// `Y` over the active orbitals, row-major `n^2`.
    direction: Vec<f64>,
}

impl Truncation {
    /// The pivot-side pieces as a [`PairAction`] over the orbitals `frame = lowdin * orbitals`
    /// (raw atomic-orbital coefficients), moved: nothing of the size of `C` is copied.
    pub fn into_action(self, frame: DMatrix<f64>) -> PairAction<'static> {
        PairAction {
            plan: self.plan,
            frame,
            z: self.z,
            c: self.c,
            exact: &[],
            crossing: Some(self.probes),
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
pub fn truncation_response(
    ctx: &Context,
    eri: &Eri,
    factorized: &DoubleFactorized,
    orbitals: &DMatrix<f64>,
    active_two: &[f64],
) -> Result<Truncation> {
    let n = orbitals.ncols();
    let m = eri.m();
    if active_two.len() != n.pow(4) {
        return Err(invalid(
            "the active two-body density must have n^4 elements",
        ));
    }
    let plan = Arc::new(eri.fixed_pivot_plan()?);
    let r = plan.rank();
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
    let _memory = ctx.reserve(product(&[n * n, r.max(1), 6 * 8])?)?;
    let _triangles = ctx.reserve(product(&[r.max(1), r.max(1), 2 * 8])?)?;
    // Gamma[(a k), (b d)] = Gamma_{abkd}: the pair matrix the leaves are contracted with.
    let n2 = n * n;
    let mut pair = DMatrix::<f64>::zeros(n2, n2);
    for a in 0..n {
        for b in 0..n {
            for k in 0..n {
                for d in 0..n {
                    pair[(a * n + k, b * n + d)] = active_two[((a * n + b) * n + k) * n + d];
                }
            }
        }
    }
    pair = (&pair + pair.transpose()) * 0.5;
    let flat = |x: &DMatrix<f64>| -> Vec<f64> {
        let mut v = Vec::with_capacity(n2);
        for i in 0..n {
            for j in 0..n {
                v.push(x[(i, j)]);
            }
        }
        v
    };
    let mut full = DMatrix::<f64>::zeros(n2, r);
    let mut cut = DMatrix::<f64>::zeros(n2, r);
    for (l, split) in splits.iter().take(r).enumerate() {
        full.set_column(l, &nalgebra::DVector::from_vec(flat(&split.full())));
        cut.set_column(l, &nalgebra::DVector::from_vec(flat(&split.truncated())));
    }
    let g_dense = &pair * &full;
    let g_cut = &pair * &cut;
    let energy = 0.5 * (cut.component_mul(&g_cut).sum() - full.component_mul(&g_dense).sum());
    let from_flat = |v: &DMatrix<f64>, l: usize| {
        let x = DMatrix::from_fn(n, n, |i, j| v[(i * n + j, l)]);
        (&x + x.transpose()) * 0.5
    };
    let mut gap = f64::INFINITY;
    let mut cuts = Vec::new();
    let mut difference = DMatrix::<f64>::zeros(n2, r);
    for (l, split) in splits.iter().take(r).enumerate() {
        if let Some((t, s, relative)) = straddling_gap(&split.values, &split.kept) {
            let (kept, dropped) = (split.values[t], split.values[s]);
            let outer = |k: usize| {
                let u = split.vectors.column(k);
                flat(&(u * u.transpose()))
            };
            let (up, ud) = (outer(t), outer(s));
            let (a, b) = (kept.abs(), dropped.abs());
            cuts.push(CutLeaf {
                leaf: l,
                gap: relative,
                direction: up
                    .iter()
                    .zip(&ud)
                    .map(|(p, d)| {
                        (b / (a * a)) * kept.signum() * p
                            - dropped.signum() * d / a.max(f64::MIN_POSITIVE)
                    })
                    .collect(),
            });
        }
        if let Some((_, _, relative)) = straddling_gap(&split.values, &split.kept) {
            if relative < MIN_TRUNCATION_GAP {
                return Err(crate::Error::Unsupported(format!(
                    "the analytic force of a truncated double-factorized model is refused: the \
                     kept and the dropped eigenvalue of Cholesky leaf {l} differ in magnitude by a \
                     fraction {relative:.2e} of the kept one, below {MIN_TRUNCATION_GAP:.0e}: the \
                     two are at a crossing, which of them the model keeps is not defined and \
                     the truncated energy can jump within a displacement as small as the gap's; change the \
                     truncation"
                )));
            }
        }
        let image = frechet(split, &from_flat(&g_cut, l), &mut gap)?;
        let d = image - from_flat(&g_dense, l);
        difference.set_column(l, &nalgebra::DVector::from_vec(flat(&d)));
    }
    drop((g_dense, g_cut, cut));
    cuts.sort_by(|a, b| a.gap.total_cmp(&b.gap));
    // The generalized Fock block: sum_l L_l c D_l (m x n), the leaves' own factor on the left.
    let base = base_of(eri);
    let mut fock = DMatrix::<f64>::zeros(m, n);
    for l in 0..r {
        let d = DMatrix::from_fn(n, n, |i, j| difference[(i * n + j, l)]);
        fock += base.factor(l) * orbitals * d;
    }
    let (z, c) = pivot_adjoint(&plan.triangle, &difference, &full)?;
    let probes = CrossingProbes {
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
        gap,
        probes,
    })
}

/// The pivot-side pieces of the Nystrom-consistent derivative of the Coulomb forms `forms` of a
/// relaxed density (FF-3a): with `M = Gamma L` the closed form `Gamma_eff = Gamma B^T`,
/// `B = W_SS^-1 W[S,:] = T^-T L^T`, so each form `k` is fitted by `c_k = T^-T (L^T x_k)` and
/// `zeta_s = sum_k lambda_k c_ks rho_k`, `C = (1/2) sum_k lambda_k c_k c_k^T`. `canonical` holds
/// the orbitals the forms are written over (`m x q`, orthonormal frame, columns) and `frame` the
/// same orbitals as raw atomic-orbital coefficients. The exact grid Hartree term of the forms is
/// removed by the contraction.
pub fn forms_pair_action<'a>(
    eri: &Eri,
    canonical: &DMatrix<f64>,
    frame: DMatrix<f64>,
    forms: &'a [Form],
) -> Result<PairAction<'a>> {
    let plan = Arc::new(eri.fixed_pivot_plan()?);
    let r = plan.rank();
    let q = canonical.ncols();
    if frame.shape() != canonical.shape() || forms.iter().any(|f| f.orbitals() != q) {
        return Err(invalid(
            "the forms must be written over the orbitals of the frame",
        ));
    }
    let base = base_of(eri);
    let flat = |x: &DMatrix<f64>| -> Vec<f64> {
        let mut v = Vec::with_capacity(q * q);
        for i in 0..q {
            for j in 0..q {
                v.push(x[(i, j)]);
            }
        }
        v
    };
    let mut leaves = DMatrix::<f64>::zeros(q * q, r);
    for l in 0..r {
        let a = canonical.tr_mul(&(base.factor(l) * canonical));
        leaves.set_column(l, &nalgebra::DVector::from_vec(flat(&a)));
    }
    let k = forms.len();
    let mut x = DMatrix::<f64>::zeros(q * q, k);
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
    let c = (&weighted_fit * fit.transpose()) * 0.5;
    Ok(PairAction {
        plan,
        frame,
        z,
        c,
        exact: forms,
        crossing: None,
    })
}

/// `U (U^T G U ∘ f) U^T` for the derivative of `S^-1/2`: the matrix `M` with
/// `sum_{mu a} G_{mu a} d(S^-1/2)_{mu a} = sum M_{mu nu} dS_{mu nu}` (`S = U diag(s) U^T`,
/// `f_ij = (s_i^-1/2 - s_j^-1/2) / (s_i - s_j)`, `f_ii = -s_i^-3/2 / 2`). Not symmetrized: `dS` is.
pub fn inverse_root_adjoint(s: &DMatrix<f64>, g: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let m = s.nrows();
    if s.shape() != (m, m) || g.shape() != (m, m) {
        return Err(invalid("the overlap and its adjoint must be m x m"));
    }
    let (values, u) = real_eigen((s + s.transpose()) * 0.5)?;
    if values.iter().any(|&v| v <= 0.) {
        return Err(invalid("the overlap matrix is not positive definite"));
    }
    let root: Vec<f64> = values.iter().map(|v| v.powf(-0.5)).collect();
    let rotated = u.transpose() * g * &u;
    let scaled = DMatrix::from_fn(m, m, |i, j| {
        let divided = if (values[i] - values[j]).abs() <= 1e-10 * values[i].max(values[j]) {
            -0.5 * root[i] / values[i]
        } else {
            (root[i] - root[j]) / (values[i] - values[j])
        };
        rotated[(i, j)] * divided
    });
    Ok(&u * scaled * u.transpose())
}

/// The grid values of the columns of `coefficients` (`m x q`) over the stored samples `rows`
/// (`m` rows of `n` points): `q x n`, orbital-major.
fn on_grid_columns(
    ctx: &Context,
    samples: &crate::math::storage::RealSamples,
    coefficients: &DMatrix<f64>,
    n: usize,
) -> Result<crate::Buffer<f64>> {
    let (m, q) = coefficients.shape();
    let mut out = ctx.allocate::<f64>(product(&[q.max(1), n])?)?;
    out.as_mut_slice().fill(0.);
    let mut row = ctx.allocate::<f64>(n)?;
    for a in 0..m {
        samples.widen_range(a * n, row.as_mut_slice())?;
        for p in 0..q {
            let c = coefficients[(a, p)];
            if c != 0. {
                for (to, from) in out.as_mut_slice()[p * n..(p + 1) * n]
                    .iter_mut()
                    .zip(row.as_slice())
                {
                    *to += c * from;
                }
            }
        }
    }
    Ok(out)
}

/// Rows of points handled at once by the dense products of the grid contraction.
const POINT_BLOCK: usize = 4096;

impl CrossingProbes {
    /// How many cut leaves there are.
    pub fn len(&self) -> usize {
        self.cuts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    /// `(leaf, relative gap)` of the `k`-th cut leaf, ascending in gap.
    pub fn cut(&self, k: usize) -> (usize, f64) {
        (self.cuts[k].leaf, self.cuts[k].gap)
    }
}

impl MolecularIntegrals {
    /// The derivative (three per atom, per Bohr) of the relative gap of the `k`-th cut leaf of
    /// `probes` ([`CrossingProbes`]) over the orbitals `frame` (raw atomic-orbital coefficients):
    /// the explicit derivative at fixed coefficients of the pivot-side differential of the gap,
    /// with its Lowdin-frame term. It leaves out the response of the orbitals themselves.
    pub fn gap_gradient(
        &self,
        plan: &Arc<PivotPlan>,
        frame: &DMatrix<f64>,
        probes: &CrossingProbes,
        k: usize,
    ) -> Result<Vec<f64>> {
        let cut = &probes.cuts[k];
        let (n2, r) = probes.leaves.shape();
        let mut y = DMatrix::<f64>::zeros(n2, r);
        y.set_column(cut.leaf, &DVector::from_column_slice(&cut.direction));
        let (z, c) = pivot_adjoint(&plan.triangle, &y, &probes.leaves)?;
        let action = PairAction {
            plan: Arc::clone(plan),
            frame: frame.clone(),
            z,
            c,
            exact: &[],
            crossing: None,
        };
        let (explicit, overlap) = self.pair_action_gradient(&action)?;
        // The frame term joins the energy-weighted density as `-sym(M)`: its derivative is the
        // weighted-density term alone (the nuclear repulsion of the fixed-density gradient is not a
        // derivative of the gap).
        let weighted =
            self.weighted_density_gradient(&((&overlap + overlap.transpose()) * -0.5))?;
        Ok(explicit.iter().zip(&weighted).map(|(e, w)| e + w).collect())
    }

    /// The crossing of the cut leaf of the smallest gap of `probes` along the geometry, written
    /// to the model's slot: its gap rate is the largest component of [`Self::gap_gradient`], its
    /// distance `gap / rate`. A report only: the force is refused by gap
    /// ([`MIN_TRUNCATION_GAP`]), not by this distance, and the leaf of the smallest gap is not
    /// always the nearest crossing (FF-4d probed up to three leaves of an H4 row and found one
    /// 40 percent nearer). `None` when no leaf is cut.
    fn crossing(
        &self,
        plan: &Arc<PivotPlan>,
        frame: &DMatrix<f64>,
        probes: &CrossingProbes,
    ) -> Result<Option<Crossing>> {
        let Some(cut) = probes.cuts.first() else {
            return Ok(None);
        };
        let rate = self
            .gap_gradient(plan, frame, probes, 0)?
            .iter()
            .fold(0f64, |a, b| a.max(b.abs()));
        let crossing = Crossing {
            leaf: cut.leaf,
            gap: cut.gap,
            rate,
            distance: if rate > 0. {
                cut.gap / rate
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
    pub fn pair_action_gradient(
        &self,
        action: &PairAction<'_>,
    ) -> Result<(Vec<f64>, DMatrix<f64>)> {
        let prepared = self.prepare_pair_action(action)?;
        self.pair_action_gradient_prepared(&prepared, action)
    }

    fn require_pair_action_shapes(&self, action: &PairAction<'_>) -> Result<()> {
        let (m, q, r) = (self.m(), action.frame.ncols(), action.plan.rank());
        if action.frame.nrows() != m
            || action.z.shape() != (q * q, r)
            || action.c.shape() != (r, r)
            || action.plan.m != m
            || action.exact.iter().any(|f| f.orbitals() != q)
        {
            return Err(invalid(
                "the pivot-side differential must match the basis and the factorization",
            ));
        }
        Ok(())
    }

    /// The part of the contraction of `action` that depends on the model and the geometry alone:
    /// the pivots, the frame and, for a truncated model, the crossing of its cut leaf of the
    /// smallest gap, measured here and written to the model's slot
    /// ([`PreparedPairAction`]). Any differential of the same model applies to it.
    pub fn prepare_pair_action(&self, action: &PairAction<'_>) -> Result<PreparedPairAction> {
        self.require_pair_action_shapes(action)?;
        let crossing = match &action.crossing {
            Some(probes) => self.crossing(&action.plan, &action.frame, probes)?,
            None => None,
        };
        let cuts: Vec<(usize, f64)> = action.crossing.as_ref().map_or_else(Vec::new, |p| {
            p.cuts.iter().map(|c| (c.leaf, c.gap)).collect()
        });
        let bytes = product(&[
            8,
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
    /// holds `q + m` orbital rows and three more grid-sized fields; no array has `r` rows.
    pub fn pair_action_gradient_prepared(
        &self,
        prepared: &PreparedPairAction,
        action: &PairAction<'_>,
    ) -> Result<(Vec<f64>, DMatrix<f64>)> {
        let (m, g) = (self.m(), self.grid.index.points());
        let q = action.frame.ncols();
        let r = action.plan.rank();
        self.require_pair_action_shapes(action)?;
        prepared.require_matches(action)?;
        if let (Some(probes), Some(crossing)) = (&action.crossing, prepared.crossing) {
            *probes.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(crossing);
        }
        self.context.run(|| {
            let ctx = &self.context;
            let dv = self.grid.index.dv();
            // The Lowdin orbitals the pivots index, as the factorization saw them.
            let identity = DMatrix::<f64>::identity(m, m);
            let phi_l = on_grid_columns(ctx, &self.orthonormal_samples, &identity, g)?;
            let phi_f = on_grid_columns(ctx, &self.samples, &action.frame, g)?;
            let phi_t = DMatrixView::from_slice(phi_f.as_slice(), g, q);
            let mut act = ctx.allocate::<f64>(product(&[q.max(1), g])?)?;
            let mut pivot_act = ctx.allocate::<f64>(product(&[m, g])?)?;
            let mut poisson = if self.grid.periodic {
                Poisson::periodic(ctx, &self.grid)?
            } else {
                Poisson::isolated(ctx, &self.grid)?
            };
            let mut source = ctx.allocate::<C64>(g)?;
            let mut solved = ctx.allocate::<C64>(g)?;
            let mut product_buffer = ctx.allocate::<f64>(g)?;
            let mut zeta = ctx.allocate::<f64>(g)?;
            let mut transformed = ctx.allocate::<f64>(product(&[q.max(1), g])?)?;
            let orbitals: Vec<(usize, usize)> = (0..r).map(|s| action.plan.orbitals(s)).collect();
            for s in 0..r {
                let (a, b) = orbitals[s];
                let (ra, rb) = (a * g, b * g);
                for i in 0..g {
                    product_buffer.as_mut_slice()[i] =
                        phi_l.as_slice()[ra + i] * phi_l.as_slice()[rb + i];
                }
                // T_s = Phi Z_s (points x q) and zeta_s(i) = Phi(i) . T_s(i).
                let z_s = DMatrix::from_fn(q, q, |i, j| action.z[(i * q + j, s)]);
                for start in (0..g).step_by(POINT_BLOCK) {
                    let count = POINT_BLOCK.min(g - start);
                    let block = phi_t.rows(start, count);
                    let tb = block * &z_s;
                    for i in 0..count {
                        zeta.as_mut_slice()[start + i] = block.row(i).dot(&tb.row(i));
                    }
                    let mut target = DMatrixViewMut::from_slice(transformed.as_mut_slice(), g, q);
                    target.rows_mut(start, count).copy_from(&tb);
                }
                // kappa_s = zeta_s - 2 sum_s' C_ss' pi_s'.
                for i in 0..g {
                    source.as_mut_slice()[i] =
                        C64::new(product_buffer.as_slice()[i], zeta.as_slice()[i]);
                }
                for (sp, &(ap, bp)) in orbitals.iter().enumerate() {
                    let w = -2. * action.c[(s, sp)];
                    if w == 0. {
                        continue;
                    }
                    let (rap, rbp) = (ap * g, bp * g);
                    for i in 0..g {
                        source.as_mut_slice()[i].im +=
                            w * phi_l.as_slice()[rap + i] * phi_l.as_slice()[rbp + i];
                    }
                }
                poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
                // The orbital side: act_p += 2 P_s (Z_s phi)_p.
                for p in 0..q {
                    let target = &mut act.as_mut_slice()[p * g..(p + 1) * g];
                    let source = &transformed.as_slice()[p * g..(p + 1) * g];
                    for ((t, x), v) in target.iter_mut().zip(source).zip(solved.as_slice()) {
                        *t += 2. * v.re * x;
                    }
                }
                // The pivot side: dE contains int Q_s d(phi_a phi_b).
                for i in 0..g {
                    let qv = solved.as_slice()[i].im;
                    pivot_act.as_mut_slice()[a * g + i] += qv * phi_l.as_slice()[rb + i];
                    pivot_act.as_mut_slice()[b * g + i] += qv * phi_l.as_slice()[ra + i];
                }
            }
            // The exact Hartree action of the forms, removed: act_p -= 2 lambda V[rho] (x phi)_p.
            let mut rho = ctx.allocate::<f64>(g)?;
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
                    source.as_mut_slice()[i] = C64::new(rho.as_slice()[i], 0.);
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
                    let acted = (pv * form.u.transpose() + pu * form.v.transpose()) * 0.5;
                    let mut target = DMatrixViewMut::from_slice(transformed.as_mut_slice(), g, q);
                    target.rows_mut(start, count).copy_from(&acted);
                    for p in 0..q {
                        for i in 0..count {
                            act.as_mut_slice()[p * g + start + i] -=
                                2. * transformed.as_slice()[p * g + start + i];
                        }
                    }
                }
            }
            drop((
                source,
                solved,
                product_buffer,
                zeta,
                transformed,
                rho,
                phi_f,
                phi_l,
            ));
            // The motion of the basis functions at fixed coefficients: the orbitals over the
            // frame (raw coefficients) and the Lowdin orbitals (the columns of `lowdin`).
            let orbital_columns: Vec<Vec<f64>> = (0..q)
                .map(|p| action.frame.column(p).iter().copied().collect())
                .collect();
            let mut total = self.action_gradient(&orbital_columns, act.as_slice())?;
            let lowdin_columns: Vec<Vec<f64>> = (0..m)
                .map(|a| self.lowdin.column(a).iter().copied().collect())
                .collect();
            let pivot_total = self.action_gradient(&lowdin_columns, pivot_act.as_slice())?;
            for (t, v) in total.iter_mut().zip(&pivot_total) {
                *t += v;
            }
            // The frame term: G_{mu a} = int A_a chi_mu is dE / d(S^-1/2)_{mu a}.
            let mut frame_gradient = DMatrix::<f64>::zeros(m, m);
            let mut row_values = ctx.allocate::<f64>(g)?;
            for mu in 0..m {
                self.samples
                    .widen_range(mu * g, row_values.as_mut_slice())?;
                for a in 0..m {
                    let s: f64 = pivot_act.as_slice()[a * g..(a + 1) * g]
                        .iter()
                        .zip(row_values.as_slice())
                        .map(|(x, y)| x * y)
                        .sum();
                    frame_gradient[(mu, a)] = s * dv;
                }
            }
            let overlap = DMatrix::from_row_slice(m, m, self.overlap.as_slice());
            Ok((total, inverse_root_adjoint(&overlap, &frame_gradient)?))
        })
    }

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
