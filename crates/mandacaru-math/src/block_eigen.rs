//! A matrix-free block Davidson solver for the lowest roots of the complex Hermitian generalized
//! problem `H x = e S x` with `S` positive definite: the band solver of a plane-wave basis, where
//! `H` and `S` are applied to blocks of vectors and never stored.
//!
//! The caller supplies the pair as a [`HermitianPair`] (the two applications and a
//! preconditioner) and a start block, one column per wanted root, and gets back the roots, their
//! `S`-orthonormal vectors, their residual norms `|H x - e S x|` and the count of applications.
//!
//! The corrections are Olsen's: `K r - g K S x`, with `g` chosen so that the correction is
//! `S`-orthogonal to the Ritz vector `x`, which is what the exact correction equation gives; with
//! the plain `K r` a diagonal `H` and its exact inverse return `x` itself and the search stalls.
//! The method is deterministic: no random start, fixed-order sums, restarts from the Ritz vectors.
//! The search basis is kept `S`-orthonormal by two Gram-Schmidt passes ("twice is enough"), the
//! subspace problem is reduced by the Cholesky factor of its overlap and solved by
//! [`crate::linalg::eigen`], and a band stops being corrected when its residual is under the
//! tolerance or under the floor the arithmetic can reach, [`Solution::floor`]. A tolerance the
//! scalar cannot reach ends the run at that floor ([`Stop::Floor`]), never in an error or an
//! endless loop.
use super::invalid;
use crate::{
    gemm::{complex_columns, complex_matmul, complex_multiply, ComplexMut},
    linalg, Context, Real, Result,
};

mod rmm;
use nalgebra::DMatrix;
use num_complex::Complex;
pub use rmm::rmm_diis;

/// Residuals are compared with this multiple of the rounding unit times `|H x| + |e| |S x|`: the
/// least a residual evaluated in the arithmetic can be trusted to.
const FLOOR_UNITS: f64 = 32.;

/// A residual within this multiple of its floor, with no new direction left to add, is at the floor.
const FLOOR_SLACK: f64 = 8.;

/// A Hermitian pair `(H, S)` with `S` positive definite, applied to blocks of vectors.
pub trait HermitianPair<T: Real> {
    /// The dimension `n` of the vectors.
    fn dimension(&self) -> usize;
    /// `out = H x` for the `n x k` block `x`; `out` has the shape of `x`.
    fn apply_h(&mut self, x: &DMatrix<Complex<T>>, out: &mut DMatrix<Complex<T>>) -> Result<()>;
    /// `out = S x` for the `n x k` block `x`; `out` has the shape of `x`.
    fn apply_s(&mut self, x: &DMatrix<Complex<T>>, out: &mut DMatrix<Complex<T>>) -> Result<()>;
    /// `out = K r`: the correction of the residual `r` of the root `value`, a cheap approximate
    /// inverse of `H - value S`, applied to the residual and to `S x` of the root (Olsen's
    /// correction); any vector, also `r` itself, is a valid answer.
    fn precondition(&self, residual: &[Complex<T>], value: T, out: &mut [Complex<T>]);
}

/// The controls of [`lowest`].
#[derive(Clone, Copy, Debug)]
pub struct Options<T: Real> {
    /// A root has converged when its residual norm is below this.
    pub tolerance: T,
    /// The most iterations (each applies the pair to one block of corrections).
    pub max_iterations: usize,
    /// The search basis holds at most this many blocks of the size of the start block (and at most
    /// the dimension); it restarts from the Ritz vectors when full.
    pub basis_blocks: usize,
    /// The last this many roots are a margin the wanted ones converge against (the empty bands a
    /// smearing and the solver need): they have converged at [`Options::buffer_tolerance`], which
    /// is no lower than `tolerance`. Zero: every root converges to `tolerance`.
    pub buffer_bands: usize,
    /// The residual at which the margin's roots have converged.
    pub buffer_tolerance: T,
}
impl<T: Real> Options<T> {
    /// A tolerance with the default iteration limit and basis of six blocks.
    pub fn with_tolerance(tolerance: T) -> Self {
        Self {
            tolerance,
            max_iterations: 200,
            basis_blocks: 6,
            buffer_bands: 0,
            buffer_tolerance: tolerance,
        }
    }
    /// The residual root `j` of `bands` has converged at.
    pub(crate) fn tolerance_of(&self, j: usize, bands: usize) -> T {
        if j + self.buffer_bands >= bands && self.buffer_tolerance > self.tolerance {
            self.buffer_tolerance
        } else {
            self.tolerance
        }
    }
}

/// Why the iteration stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// Every residual is below the tolerance.
    Converged,
    /// Every residual is below the tolerance or the floor of the arithmetic, and some below the
    /// floor only: the tolerance is finer than the scalar can resolve.
    Floor,
    /// The iteration limit was reached.
    Iterations,
    /// No correction was a new direction: the basis spans what the preconditioner can reach.
    Stagnated,
}

/// The lowest roots of a pair.
#[derive(Clone, Debug)]
pub struct Solution<T: Real> {
    /// The roots, ascending.
    pub values: Vec<T>,
    /// The vectors, one per column, `S`-orthonormal.
    pub vectors: DMatrix<Complex<T>>,
    /// The residual norm `|H x - e S x|` of each root.
    pub residuals: Vec<T>,
    pub stop: Stop,
    /// The iterations made.
    pub iterations: usize,
    /// The columns `H` was applied to.
    pub h_applications: usize,
    /// The columns `S` was applied to.
    pub s_applications: usize,
    /// The largest residual the arithmetic can resolve among the roots: `32 eps (|H x| + |e| |S x|)`.
    pub floor: T,
}
impl<T: Real> Solution<T> {
    /// Whether every residual is below the tolerance asked for.
    pub fn converged(&self) -> bool {
        self.stop == Stop::Converged
    }
}

/// The columns of a block as a matrix of the given count, copied.
fn columns<T: Real>(m: &DMatrix<Complex<T>>, from: usize, count: usize) -> DMatrix<Complex<T>> {
    m.columns(from, count).into_owned()
}

/// The generalized problem of a subspace: `hs c = theta ss c`, `c^H ss c = 1`, by the Cholesky
/// factor of `ss` (fast path) with a Löwdin eigen-orthogonalization fallback for near-singular
/// positive-semidefinite overlaps.
fn subspace<T: Real>(
    hs: DMatrix<Complex<T>>,
    ss: DMatrix<Complex<T>>,
) -> Result<(Vec<T>, DMatrix<Complex<T>>)> {
    let half = Complex::new(T::constant(0.5), T::ZERO);
    if let Some(cholesky) = nalgebra::linalg::Cholesky::new(ss.clone()) {
        let lower = cholesky.l();
        if let Some(left) = lower.solve_lower_triangular(&hs) {
            if let Some(mut reduced) = lower.solve_lower_triangular(&left.adjoint()) {
                reduced = (&reduced + reduced.adjoint()) * half;
                let (values, vectors) = linalg::eigen(reduced)?;
                if let Some(coefficients) = lower.adjoint().solve_upper_triangular(&vectors) {
                    return Ok((values, coefficients));
                }
            }
        }
    }
    // Fallback: Löwdin S^{-1/2} for near-singular (but non-indefinite) subspace overlap.
    let (s_evals, s_vecs) = linalg::eigen(ss)?;
    let max_s = s_evals
        .iter()
        .copied()
        .fold(T::ZERO, |a, b| if b > a { b } else { a });
    let floor = max_s * T::constant(1e-12);
    if max_s <= T::ZERO || s_evals.iter().any(|&v| v <= floor) {
        return Err(invalid(
            "the overlap of the search subspace is not positive definite: the pair is not",
        ));
    }
    let m = s_evals.len();
    let mut inv_sqrt = DMatrix::<Complex<T>>::zeros(m, m);
    for i in 0..m {
        inv_sqrt[(i, i)] = Complex::new(T::ONE / s_evals[i].root(), T::ZERO);
    }
    let x = &s_vecs * inv_sqrt * s_vecs.adjoint();
    let mut reduced = x.adjoint() * &hs * &x;
    reduced = (&reduced + reduced.adjoint()) * half;
    let (values, vectors) = linalg::eigen(reduced)?;
    Ok((values, x * vectors))
}

fn hermitized<T: Real>(m: DMatrix<Complex<T>>) -> DMatrix<Complex<T>> {
    let half = Complex::new(T::constant(0.5), T::ZERO);
    (&m + m.adjoint()) * half
}

/// The search basis: `v` and the products `hv = H v`, `sv = S v`, `size` columns of `capacity`.
struct Basis<T: Real> {
    v: DMatrix<Complex<T>>,
    hv: DMatrix<Complex<T>>,
    sv: DMatrix<Complex<T>>,
    size: usize,
}
impl<T: Real> Basis<T> {
    /// Make the vector `w` (with `sw = S w`) `S`-orthogonal to the basis by two passes; returns
    /// whether a new direction is left (`w` and `sw` are then scaled to `w^H S w = 1`).
    fn orthonormalize(&self, w: &mut [Complex<T>], sw: &mut [Complex<T>]) -> bool {
        let before = s_norm_squared(w, sw);
        self.orthonormalize_from(w, sw, 0, before)
    }

    /// [`Basis::orthonormalize`] against the columns `from..size` alone, `before` being `w^H S w`
    /// of the vector as it was before any projection (the columns below `from` having already
    /// been projected out of it, as [`project_out`] does for a block).
    fn orthonormalize_from(
        &self,
        w: &mut [Complex<T>],
        sw: &mut [Complex<T>],
        from: usize,
        before: T,
    ) -> bool {
        if !(before > T::ZERO) {
            return false;
        }
        for _ in 0..2 {
            for i in from..self.size {
                let c: Complex<T> = self
                    .sv
                    .column(i)
                    .iter()
                    .zip(w.iter())
                    .map(|(s, x)| s.conj() * *x)
                    .sum();
                for (x, v) in w.iter_mut().zip(self.v.column(i).iter()) {
                    *x -= c * *v;
                }
                for (x, s) in sw.iter_mut().zip(self.sv.column(i).iter()) {
                    *x -= c * *s;
                }
            }
        }
        let after = s_norm_squared(w, sw);
        // A direction is kept when this share of it survives the two passes. At float32 the rounding
        // left in the other `1 - share` of a normalized vector is `eps / share`: a share under about
        // `eps^(3/4)` makes the basis non-orthogonal enough for the subspace problem to blow up, so
        // the share is raised there (the unit is zero at float64, whose share is as it was).
        let keep = {
            let floor = T::constant(8192.) * T::TOLERANCE_UNIT;
            if floor > T::NEW_DIRECTION {
                floor
            } else {
                T::NEW_DIRECTION
            }
        };
        if !(after > keep * keep * before) {
            return false;
        }
        let scale = Complex::new(T::ONE / after.root(), T::ZERO);
        w.iter_mut().for_each(|x| *x *= scale);
        sw.iter_mut().for_each(|x| *x *= scale);
        true
    }

    /// The block `w` (with `sw = S w`) with the components along the first `count` columns of the
    /// basis removed, two passes of block classical Gram-Schmidt (`C = (S V)^H W`, `W -= V C`,
    /// `S W -= (S V) C`: three matrix products a pass instead of a dot product and two updates a
    /// column and a vector).
    fn project_out(
        &self,
        count: usize,
        w: &mut DMatrix<Complex<T>>,
        sw: &mut DMatrix<Complex<T>>,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let (n, k) = w.shape();
        let (minus, one) = (
            Complex::new(-T::ONE, T::ZERO),
            Complex::new(T::ONE, T::ZERO),
        );
        for _ in 0..2 {
            let c = complex_matmul(true, &self.sv, 0..count, w, 0..k)?;
            for (target, basis) in [(&mut *w, &self.v), (&mut *sw, &self.sv)] {
                complex_multiply(
                    false,
                    complex_columns(basis, 0..count),
                    complex_columns(&c, 0..k),
                    ComplexMut {
                        values: target.as_mut_slice(),
                        rows: n,
                        columns: k,
                        leading: n,
                    },
                    minus,
                    one,
                )?;
            }
        }
        Ok(())
    }
}

/// `Re (w^H sw)`.
fn s_norm_squared<T: Real>(w: &[Complex<T>], sw: &[Complex<T>]) -> T {
    w.iter()
        .zip(sw)
        .fold(T::ZERO, |sum, (x, s)| sum + (x.conj() * *s).re)
}

/// Make the columns of `raw` `S`-orthogonal to the basis and to each other (the ones that keep a
/// new direction) and append them with their `H` and `S` products; returns how many were kept.
fn expand<T: Real, Op: HermitianPair<T>>(
    op: &mut Op,
    basis: &mut Basis<T>,
    raw: &DMatrix<Complex<T>>,
    s_applications: &mut usize,
) -> Result<usize> {
    let capacity = basis.v.ncols();
    let mut s_raw = raw.clone();
    op.apply_s(raw, &mut s_raw)?;
    *s_applications += raw.ncols();
    let before = basis.size;
    // The squared `S`-norm of every correction as it came, the yardstick of the new direction it
    // keeps, then the block's components along the basis removed in one go.
    let norms: Vec<T> = (0..raw.ncols())
        .map(|slot| s_norm_squared(raw.column(slot).as_slice(), s_raw.column(slot).as_slice()))
        .collect();
    let mut w = raw.clone();
    basis.project_out(before, &mut w, &mut s_raw)?;
    let mut added = 0;
    for slot in 0..raw.ncols() {
        let mut t: Vec<_> = w.column(slot).iter().copied().collect();
        let mut st: Vec<_> = s_raw.column(slot).iter().copied().collect();
        if basis.size < capacity && basis.orthonormalize_from(&mut t, &mut st, before, norms[slot])
        {
            let at = basis.size;
            basis.v.column_mut(at).copy_from_slice(&t);
            basis.sv.column_mut(at).copy_from_slice(&st);
            basis.size += 1;
            added += 1;
        }
    }
    if added > 0 {
        let new = columns(&basis.v, before, added);
        let mut h_new = new.clone();
        op.apply_h(&new, &mut h_new)?;
        basis.hv.columns_mut(before, added).copy_from(&h_new);
    }
    Ok(added)
}

/// The lowest `start.ncols()` roots of `H x = e S x`, from the start block `start` (one column
/// per root; any columns that span the lowest roots' neighborhood, deterministic). Memory is
/// reserved from `ctx` for the basis.
///
/// Errors: a start block of the wrong shape, a nonfinite entry, or one that is rank deficient
/// under `S` (two columns that are the same vector); an operator whose `S` is not positive
/// definite; a failure of the operator.
pub fn lowest<T: Real, Op: HermitianPair<T>>(
    ctx: &Context,
    op: &mut Op,
    start: &DMatrix<Complex<T>>,
    options: &Options<T>,
) -> Result<Solution<T>> {
    let n = op.dimension();
    let bands = start.ncols();
    if bands == 0 || start.nrows() != n || bands > n {
        return Err(invalid(format!(
            "the start block of a {n}-dimensional problem needs between 1 and {n} columns of {n} \
             rows, not {} columns of {}",
            bands,
            start.nrows()
        )));
    }
    if start
        .iter()
        .any(|z| !z.re.is_finite_value() || !z.im.is_finite_value())
    {
        return Err(invalid("the start block holds a nonfinite entry"));
    }
    if !(options.tolerance.is_finite_value() && options.tolerance > T::ZERO)
        || options.max_iterations == 0
    {
        return Err(invalid(
            "the tolerance must be positive and the iteration limit at least one",
        ));
    }
    let capacity = (options.basis_blocks.max(2) * bands).min(n);
    // The basis (`v`, `hv`, `sv`: three `n x capacity` matrices; the products read them in place)
    // and, at the most, thirteen `n x bands` matrices alive together: the start block and its three products (`s_start`, `w`, `first`, `h_first`), the
    // Ritz block and its products and the residual (`x`, `hx`, `sx`, `residual`), and the
    // correction step (`raw`, `s_raw`, `plain`, `new`, `h_new`), and one more for the vectors the
    // solution returns.
    let elements = n.saturating_mul(capacity.saturating_mul(3) + bands.saturating_mul(14));
    let _memory = ctx.reserve(crate::product(&[
        elements,
        std::mem::size_of::<Complex<T>>(),
    ])?)?;

    let zero = Complex::new(T::ZERO, T::ZERO);
    let mut basis = Basis {
        v: DMatrix::from_element(n, capacity, zero),
        hv: DMatrix::from_element(n, capacity, zero),
        sv: DMatrix::from_element(n, capacity, zero),
        size: 0,
    };
    let (mut h_applications, mut s_applications) = (0usize, 0usize);

    // The start block, S-orthonormalized in order.
    let mut s_start = start.clone();
    op.apply_s(start, &mut s_start)?;
    s_applications += bands;
    let w = start.clone();
    for j in 0..bands {
        let (mut x, mut sx): (Vec<_>, Vec<_>) = (
            w.column(j).iter().copied().collect(),
            s_start.column(j).iter().copied().collect(),
        );
        if !basis.orthonormalize(&mut x, &mut sx) {
            return Err(invalid(format!(
                "the start block is rank deficient: column {j} adds no new direction"
            )));
        }
        let at = basis.size;
        basis.v.column_mut(at).copy_from_slice(&x);
        basis.sv.column_mut(at).copy_from_slice(&sx);
        basis.size += 1;
    }
    let first = columns(&basis.v, 0, bands);
    let mut h_first = first.clone();
    op.apply_h(&first, &mut h_first)?;
    h_applications += bands;
    basis.hv.columns_mut(0, bands).copy_from(&h_first);

    let eps = T::EPS;
    // Incremental Gram caches (`capacity x capacity`): only the newly added columns `built..m`
    // are projected each iteration, avoiding redundant O(m^2 n) full rebuilds.
    let mut hs_cache = DMatrix::from_element(capacity, capacity, zero);
    let mut ss_cache = DMatrix::from_element(capacity, capacity, zero);
    let mut built = 0usize;
    let mut iterations = 0;
    loop {
        iterations += 1;
        let m = basis.size;
        if m > built {
            let h_strip = complex_matmul(true, &basis.v, 0..m, &basis.hv, built..m)?;
            let s_strip = complex_matmul(true, &basis.v, 0..m, &basis.sv, built..m)?;
            for col in 0..(m - built) {
                let j = built + col;
                for i in 0..m {
                    hs_cache[(i, j)] = h_strip[(i, col)];
                    ss_cache[(i, j)] = s_strip[(i, col)];
                }
                for i in 0..built {
                    hs_cache[(j, i)] = h_strip[(i, col)].conj();
                    ss_cache[(j, i)] = s_strip[(i, col)].conj();
                }
            }
            built = m;
        }
        let hs = hermitized(hs_cache.view((0, 0), (m, m)).into_owned());
        let ss = hermitized(ss_cache.view((0, 0), (m, m)).into_owned());
        let (theta, coefficients) = subspace(hs, ss)?;
        let c = coefficients.columns(0, bands).into_owned();
        let x = complex_matmul(false, &basis.v, 0..m, &c, 0..bands)?;
        let hx = complex_matmul(false, &basis.hv, 0..m, &c, 0..bands)?;
        let sx = complex_matmul(false, &basis.sv, 0..m, &c, 0..bands)?;
        // The residuals and the floor the arithmetic resolves them to.
        let mut residual = hx.clone();
        let mut norms = Vec::with_capacity(bands);
        let mut floors = Vec::with_capacity(bands);
        for j in 0..bands {
            let value = Complex::new(theta[j], T::ZERO);
            for (r, s) in residual.column_mut(j).iter_mut().zip(sx.column(j).iter()) {
                *r -= value * *s;
            }
            norms.push(residual.column(j).norm());
            floors.push(
                T::constant(FLOOR_UNITS)
                    * eps
                    * (hx.column(j).norm() + theta[j].mag() * sx.column(j).norm()),
            );
        }
        let floor = floors
            .iter()
            .fold(T::ZERO, |a, &f| if f > a { f } else { a });
        let open: Vec<usize> = (0..bands)
            .filter(|&j| norms[j] > options.tolerance_of(j, bands) && norms[j] > floors[j])
            .collect();
        let finish = |stop: Stop, h: usize, s: usize| Solution {
            values: theta[..bands].to_vec(),
            vectors: x.clone(),
            residuals: norms.clone(),
            stop,
            iterations,
            h_applications: h,
            s_applications: s,
            floor,
        };
        if open.is_empty() {
            let stop = if (0..bands).all(|j| norms[j] <= options.tolerance_of(j, bands)) {
                Stop::Converged
            } else {
                Stop::Floor
            };
            return Ok(finish(stop, h_applications, s_applications));
        }
        if iterations >= options.max_iterations {
            return Ok(finish(Stop::Iterations, h_applications, s_applications));
        }
        // Thick restart when the corrections would overflow the basis: keep the wanted Ritz
        // vectors plus extra Ritz directions whenever capacity allows, avoiding convergence loss
        // on dense metallic manifolds.
        if m + open.len() > capacity {
            let max_keep = capacity.saturating_sub(open.len()).max(bands);
            let keep = (2 * bands).min(m).min(max_keep);
            if keep > bands {
                let c_keep = coefficients.columns(0, keep).into_owned();
                let x_keep = complex_matmul(false, &basis.v, 0..m, &c_keep, 0..keep)?;
                let hx_keep = complex_matmul(false, &basis.hv, 0..m, &c_keep, 0..keep)?;
                basis.v.columns_mut(0, keep).copy_from(&x_keep);
                basis.hv.columns_mut(0, keep).copy_from(&hx_keep);
                let mut fresh = x_keep.clone();
                op.apply_s(&x_keep, &mut fresh)?;
                s_applications += keep;
                basis.sv.columns_mut(0, keep).copy_from(&fresh);
                basis.size = keep;
            } else {
                basis.v.columns_mut(0, bands).copy_from(&x);
                basis.hv.columns_mut(0, bands).copy_from(&hx);
                let mut fresh = x.clone();
                op.apply_s(&x, &mut fresh)?;
                s_applications += bands;
                basis.sv.columns_mut(0, bands).copy_from(&fresh);
                basis.size = bands;
            }
            built = 0;
        }
        // Olsen's corrections `K r - g K S x` of the open roots, orthogonalized in turn: the
        // plain `K r` of a diagonal `H` and its exact inverse is the Ritz vector itself, which
        // adds nothing; the second term makes the correction orthogonal to `S x` as the exact
        // correction equation is.
        let mut raw = DMatrix::from_element(n, open.len(), zero);
        let mut kr = vec![zero; n];
        let mut ky = vec![zero; n];
        for (slot, &j) in open.iter().enumerate() {
            op.precondition(residual.column(j).as_slice(), theta[j], &mut kr);
            op.precondition(sx.column(j).as_slice(), theta[j], &mut ky);
            let (mut numerator, mut denominator) = (zero, zero);
            for ((y, a), b) in sx.column(j).iter().zip(&kr).zip(&ky) {
                numerator += y.conj() * *a;
                denominator += y.conj() * *b;
            }
            let usable = denominator.re.is_finite_value()
                && denominator.re > T::ZERO
                && numerator.re.is_finite_value()
                && numerator.im.is_finite_value();
            let gamma = if usable {
                numerator / denominator
            } else {
                zero
            };
            for ((t, a), b) in raw.column_mut(slot).iter_mut().zip(&kr).zip(&ky) {
                *t = *a - gamma * *b;
            }
        }
        let mut added = expand(op, &mut basis, &raw, &mut s_applications)?;
        h_applications += added;
        if added == 0 {
            // Nothing new from the preconditioner: the residuals themselves span new directions.
            let mut plain = DMatrix::from_element(n, open.len(), zero);
            for (slot, &j) in open.iter().enumerate() {
                plain.column_mut(slot).copy_from(&residual.column(j));
            }
            added = expand(op, &mut basis, &plain, &mut s_applications)?;
            h_applications += added;
        }
        if added == 0 {
            // Nothing is left to add: the roots are either at the resolution of the arithmetic (every
            // open residual within [`FLOOR_SLACK`] of the largest floor, a stop like any other
            // floor) or stuck. The rounding of applying `H` is that of its largest terms, which
            // cancel in a band whose own `|H x|` is small: that band's own floor is no bound on it.
            let at_floor = open
                .iter()
                .all(|&j| norms[j] <= T::constant(FLOOR_SLACK) * floor);
            let stop = if at_floor {
                Stop::Floor
            } else {
                Stop::Stagnated
            };
            return Ok(finish(stop, h_applications, s_applications));
        }
    }
}
