//! Matrix-free Davidson solvers for the lowest roots of large symmetric eigenproblems.
//!
//! [`lowest`] finds the lowest roots of a real symmetric operator `A`, given only its action on a
//! block of vectors and its diagonal. [`lowest_paired`] finds the lowest positive roots `omega`
//! of the product form `(A - B)(A + B) z = omega^2 z` with `A + B` symmetric and `A - B`
//! symmetric positive definite, given both actions, without square roots of either. The
//! subspace is shared by `z = X + Y` and `X - Y` (the paired driver of Stratmann, Scuseria and
//! Frisch, J. Chem. Phys. 109, 8218 (1998)), and the projected problem is the symmetric
//! `L^T P L u = omega^2 u` with `M = L L^T`.
//!
//! Nothing here knows what the operator is. Every step is serial and in a fixed order, so the
//! result depends only on the operator's values. A subspace that reaches the whole space gives
//! the exact roots; a request for as many roots as the dimension starts there.
//!
//! [`lowest_root`] is the lowest root of an operator whose spectrum is split into symmetry blocks
//! the diagonal does not reveal (an orbital Hessian): dense below a size cutoff, otherwise
//! Davidson from a start with weight on every component, and an unconverged solve said so.
//!
//! [`linalg::davidson`](super::linalg::davidson) is a different routine: the dense refinement of
//! a full eigenbasis that the periodic eigensolver uses.
use super::{invalid, linalg::real_eigen};
use crate::{Real, Result};
use nalgebra::{DMatrix, DVector};

/// What [`lowest`] and [`lowest_paired`] are asked for.
#[derive(Clone, Debug)]
pub struct Options<T: Real = f64> {
    /// The number of lowest roots.
    pub roots: usize,
    /// The largest residual norm a root may keep.
    pub tolerance: T,
    /// The largest number of expansion steps.
    pub max_iterations: usize,
    /// The largest subspace before a restart from the current roots (at least `2 roots + 2`).
    pub max_subspace: usize,
}
impl<T: Real> Options<T> {
    pub fn new(roots: usize) -> Self {
        Self {
            roots,
            tolerance: T::constant(1e-5),
            max_iterations: 200,
            max_subspace: (10 * roots).max(48),
        }
    }
}

/// A symmetric operator given by its action, in the precision `T` of its numbers.
pub trait Symmetric<T: Real = f64> {
    fn dimension(&self) -> usize;
    /// The diagonal (the preconditioner).
    fn diagonal(&self) -> Vec<T>;
    /// `A V` for the columns of `block`.
    fn apply(&self, block: &DMatrix<T>) -> Result<DMatrix<T>>;
    /// Clears from a correction vector the rounding noise outside the symmetry block of `A` it
    /// lies in, before it joins the subspace. Any vector may join the subspace, so this changes
    /// no root; it keeps the trial vectors of an operator that is applied block by block in one
    /// block each. The default leaves the vector as it is.
    fn clean(&self, _vector: &mut DVector<T>) {}
    /// The orthonormal columns the search starts from, `count` per block for an operator of
    /// several uncoupled blocks (a search only reaches the blocks its start has weight in). The
    /// default starts from the `count` unit vectors of the lowest diagonal entries.
    fn starts(&self, _count: usize) -> Option<DMatrix<T>> {
        None
    }
}

/// The two symmetric operators of a paired problem.
pub trait Paired<T: Real = f64> {
    fn dimension(&self) -> usize;
    /// An approximation to the diagonals of both `A + B` and `A - B` (the preconditioner).
    fn diagonal(&self) -> Vec<T>;
    /// `(A + B) V`.
    fn sum(&self, block: &DMatrix<T>) -> Result<DMatrix<T>>;
    /// `(A - B) V`.
    fn difference(&self, block: &DMatrix<T>) -> Result<DMatrix<T>>;
    /// As [`Symmetric::clean`].
    fn clean(&self, _vector: &mut DVector<T>) {}
    /// As [`Symmetric::starts`].
    fn starts(&self, _count: usize) -> Option<DMatrix<T>> {
        None
    }
}

/// The roots of [`lowest`].
#[derive(Clone, Debug)]
pub struct Roots<T: Real = f64> {
    pub values: Vec<T>,
    /// Orthonormal columns, one per root; each sign makes its largest component positive.
    pub vectors: DMatrix<T>,
    pub residuals: Vec<T>,
    pub iterations: usize,
    pub converged: bool,
    /// Operator applications (vectors), for the record.
    pub applications: usize,
}

/// The roots of [`lowest_paired`]: `omega` and the columns `X + Y`, `X - Y` normalized to
/// `(X + Y)^T (X - Y) = 1`.
#[derive(Clone, Debug)]
pub struct PairedRoots<T: Real = f64> {
    pub values: Vec<T>,
    pub plus: DMatrix<T>,
    pub minus: DMatrix<T>,
    pub residuals: Vec<T>,
    pub iterations: usize,
    pub converged: bool,
    pub applications: usize,
}

fn check<T: Real>(options: &Options<T>, n: usize) -> Result<()> {
    if n == 0 || options.roots == 0 || options.roots > n {
        return Err(invalid(format!(
            "Davidson needs between 1 and {n} roots of a nonempty operator, not {}",
            options.roots
        )));
    }
    if !options.tolerance.is_finite_value()
        || options.tolerance <= T::ZERO
        || options.max_iterations == 0
    {
        return Err(invalid(
            "Davidson needs a positive finite tolerance and at least one iteration",
        ));
    }
    Ok(())
}

/// The first `count` indices of `diagonal` in ascending order (ties by index): the unit
/// vectors the search starts from.
fn start<T: Real>(diagonal: &[T], count: usize) -> DMatrix<T> {
    let mut order: Vec<usize> = (0..diagonal.len()).collect();
    order.sort_by(|&a, &b| diagonal[a].total_order(diagonal[b]).then(a.cmp(&b)));
    let mut v = DMatrix::zeros(diagonal.len(), count);
    for (column, &row) in order.iter().take(count).enumerate() {
        v[(row, column)] = T::ONE;
    }
    v
}

/// Appends the columns of `candidates` to the orthonormal `basis`, each orthogonalized twice
/// against what is there and dropped when less than [`Real::NEW_DIRECTION`] of it remains
/// (`1e-8` in float64).
fn extend<T: Real>(basis: &DMatrix<T>, candidates: &[DVector<T>]) -> DMatrix<T> {
    let mut columns: Vec<DVector<T>> = basis.column_iter().map(|c| c.into_owned()).collect();
    let old = columns.len();
    for candidate in candidates {
        let norm = candidate.norm();
        if !(norm > T::ZERO) || !norm.is_finite_value() {
            continue;
        }
        let mut t = candidate / norm;
        for _ in 0..2 {
            for c in &columns {
                let overlap = c.dot(&t);
                t -= c * overlap;
            }
        }
        let remaining = t.norm();
        if remaining > T::NEW_DIRECTION {
            columns.push(t / remaining);
        }
    }
    if columns.len() == old {
        return basis.clone();
    }
    DMatrix::from_columns(&columns)
}

/// Orthonormal columns spanning the columns of `coefficients` (in subspace coordinates).
fn orthonormal<T: Real>(coefficients: &DMatrix<T>) -> DMatrix<T> {
    let candidates: Vec<DVector<T>> = coefficients.column_iter().map(|c| c.into_owned()).collect();
    extend(&DMatrix::zeros(coefficients.nrows(), 0), &candidates)
}

fn precondition<T: Real>(residual: &DVector<T>, diagonal: &[T], shift: T) -> DVector<T> {
    DVector::from_fn(residual.len(), |i, _| {
        let denominator = diagonal[i] - shift;
        let floor = T::constant(1e-8);
        let safe = if denominator.mag() < floor {
            floor.copy_sign(denominator)
        } else {
            denominator
        };
        residual[i] / safe
    })
}

/// [`extend`] by the preconditioned `corrections`, or at float32, when none of them leaves the
/// subspace, by the residuals `raw` themselves. Where `diagonal - theta` of a root is a rounding
/// (a transition the kernel barely moves, its root within a float32 rounding of its own orbital
/// energy difference) the preconditioned correction is the root's own vector, already in the
/// subspace; the residual is orthogonal to the subspace and is a direction while it is above the
/// tolerance. A float32 spinor H2+ Casida stalled so at iteration 2 (a residual of 2.8e-3 against
/// a tolerance of 6.6e-5). At float64 `raw` is empty and the stall raises as before.
fn grow<T: Real>(v: &DMatrix<T>, corrections: &[DVector<T>], raw: &[DVector<T>]) -> DMatrix<T> {
    let grown = extend(v, corrections);
    if grown.ncols() == v.ncols() && !raw.is_empty() {
        extend(v, raw)
    } else {
        grown
    }
}

/// A deterministic sign: the largest component (lowest index on ties) is positive.
fn fix_sign<T: Real>(column: &mut DVector<T>) -> T {
    let mut pivot = 0;
    for i in 1..column.len() {
        if column[i].mag() > column[pivot].mag() {
            pivot = i;
        }
    }
    let sign = if column[pivot] < T::ZERO {
        -T::ONE
    } else {
        T::ONE
    };
    *column *= sign;
    sign
}

fn symmetric_part<T: Real>(m: DMatrix<T>) -> DMatrix<T> {
    (&m + m.transpose()) * T::constant(0.5)
}

fn initial_count<T: Real>(options: &Options<T>, n: usize) -> usize {
    (2 * options.roots).max(options.roots + 4).min(n)
}

/// The lowest `options.roots` eigenpairs of the symmetric operator `op`.
pub fn lowest<T: Real>(op: &impl Symmetric<T>, options: &Options<T>) -> Result<Roots<T>> {
    search(op, options, None)
}

/// [`lowest`] with the columns of `seeds` added to the unit-vector start. A start of unit
/// vectors only reaches the blocks of the operator its components belong to; a seed with
/// weight on every component reaches every block. A stalled search is returned with
/// `converged` false instead of an error.
pub fn lowest_seeded<T: Real>(
    op: &impl Symmetric<T>,
    options: &Options<T>,
    seeds: &DMatrix<T>,
) -> Result<Roots<T>> {
    if seeds.nrows() != op.dimension() {
        return Err(invalid("the Davidson seeds must match the operator"));
    }
    search(op, options, Some(seeds))
}

/// A start vector with weight on every component: `1 / (1 + d_k - d_min)` with a fixed
/// pseudo-random sign per component (the low diagonal entries weigh most, no component is
/// zero, and no symmetry of the operator's blocks is shared by the signs).
pub fn spread_seed<T: Real>(diagonal: &[T]) -> DVector<T> {
    let low =
        diagonal.iter().copied().fold(
            T::constant(f64::INFINITY),
            |low, d| if d < low { d } else { low },
        );
    let mut state = 0x2545_f491_4f6c_dd1du64;
    DVector::from_iterator(
        diagonal.len(),
        diagonal.iter().map(|&d| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let sign = if state & 1 == 0 { T::ONE } else { -T::ONE };
            sign / (T::ONE + d - low)
        }),
    )
}

/// The lowest root of [`lowest_root`], its unit vector, and whether the solve is shown converged.
#[derive(Clone, Debug)]
pub struct LowestRoot<T: Real = f64> {
    pub value: T,
    pub vector: DVector<T>,
    /// False when Davidson stopped at its iteration limit or stalled: the value is then an
    /// upper bound of the lowest root, not the root.
    pub converged: bool,
    /// True when the operator was built densely (`apply` on the identity).
    pub dense: bool,
    pub applications: usize,
}

/// The lowest root of `op`. Up to `dense_limit` dimensions the operator is built by `apply` on
/// the identity and diagonalized exactly (every block seen); above it, Davidson for
/// `min(3, n)` roots to `tolerance` from the unit vectors of the lowest diagonal entries and
/// [`spread_seed`].
pub fn lowest_root<T: Real>(
    op: &impl Symmetric<T>,
    dense_limit: usize,
    tolerance: T,
) -> Result<Option<LowestRoot<T>>> {
    let n = op.dimension();
    if n == 0 {
        return Ok(None);
    }
    if n <= dense_limit {
        let full = op.apply(&DMatrix::identity(n, n))?;
        if full.shape() != (n, n) {
            return Err(invalid("the operator returned a block of the wrong shape"));
        }
        let (values, vectors) = real_eigen(symmetric_part(full))?;
        let mut vector = vectors.column(0).into_owned();
        fix_sign(&mut vector);
        return Ok(Some(LowestRoot {
            value: values[0],
            vector,
            converged: true,
            dense: true,
            applications: n,
        }));
    }
    let diagonal = op.diagonal();
    if diagonal.len() != n || diagonal.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the Davidson diagonal must be finite and match the operator",
        ));
    }
    let seeds = DMatrix::from_columns(&[spread_seed(&diagonal)]);
    let roots = lowest_seeded(
        op,
        &Options {
            tolerance,
            ..Options::new(3.min(n))
        },
        &seeds,
    )?;
    Ok(Some(LowestRoot {
        value: roots.values[0],
        vector: roots.vectors.column(0).into_owned(),
        converged: roots.converged,
        dense: false,
        applications: roots.applications,
    }))
}

/// The outcome of [`solve_shifted`].
#[derive(Clone, Debug)]
pub struct Shifted<T: Real = f64> {
    /// The last iterate (zero when the right-hand side already met the tolerance).
    pub x: DVector<T>,
    /// Whether the residual met the tolerance.
    pub converged: bool,
    /// Whether every search direction had positive curvature: `false` means `A + shift` is not
    /// positive definite (a lower root of `A` than the one the shift was set from), and `x` is
    /// the iterate before that direction.
    pub positive: bool,
}

/// The solution of `(A + shift) x = rhs` for a symmetric `op` with `A + shift` positive definite,
/// by conjugate gradients preconditioned with the diagonal (each entry held at least `1e-3`
/// above zero), to a residual of `tolerance |rhs|` or `max_iterations` applications. A search
/// direction of non-positive curvature ends the solve not converged (never an error): the caller
/// learns that the shift does not make the operator positive.
pub fn solve_shifted<T: Real>(
    op: &impl Symmetric<T>,
    shift: T,
    rhs: &DVector<T>,
    tolerance: T,
    max_iterations: usize,
) -> Result<Shifted<T>> {
    let n = op.dimension();
    if rhs.len() != n || !shift.is_finite_value() || !(tolerance > T::ZERO) {
        return Err(invalid("a shifted solve needs a right-hand side of the operator's size, a finite shift and a positive tolerance"));
    }
    let floor = T::constant(1e-3);
    let inverse: Vec<T> = op
        .diagonal()
        .iter()
        .map(|&d| {
            let shifted = d + shift;
            T::ONE / if shifted > floor { shifted } else { floor }
        })
        .collect();
    let target = tolerance * rhs.norm();
    let mut x = DVector::zeros(n);
    let mut r = rhs.clone();
    let done = |x: DVector<T>, converged: bool, positive: bool| Shifted {
        x,
        converged,
        positive,
    };
    if r.norm() <= target {
        return Ok(done(x, true, true));
    }
    let mut z = r.component_mul(&DVector::from_vec(inverse.clone()));
    let mut p = z.clone();
    let mut rz = r.dot(&z);
    for _ in 0..max_iterations {
        let ap = op
            .apply(&DMatrix::from_column_slice(n, 1, p.as_slice()))?
            .column(0)
            + &p * shift;
        let curvature = p.dot(&ap);
        if !(curvature > T::ZERO) {
            return Ok(done(x, false, false));
        }
        let alpha = rz / curvature;
        x += &p * alpha;
        r -= &ap * alpha;
        if r.norm() <= target {
            return Ok(done(x, true, true));
        }
        z = r.component_mul(&DVector::from_vec(inverse.clone()));
        let next = r.dot(&z);
        p = &z + &p * (next / rz);
        rz = next;
    }
    Ok(done(x, false, true))
}

fn search<T: Real>(
    op: &impl Symmetric<T>,
    options: &Options<T>,
    seeds: Option<&DMatrix<T>>,
) -> Result<Roots<T>> {
    let n = op.dimension();
    check(options, n)?;
    let k = options.roots;
    let diagonal = op.diagonal();
    if diagonal.len() != n || diagonal.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the Davidson diagonal must be finite and match the operator",
        ));
    }
    let limit = options.max_subspace.max(2 * k + 2).min(n);
    let count = initial_count(options, n);
    let mut v = op.starts(count).unwrap_or_else(|| start(&diagonal, count));
    if let Some(seeds) = seeds {
        let columns: Vec<DVector<T>> = seeds.column_iter().map(|c| c.into_owned()).collect();
        v = extend(&v, &columns);
    }
    let mut av = op.apply(&v)?;
    let mut applications = v.ncols();
    let mut iterations = 0;
    loop {
        iterations += 1;
        if av.shape() != v.shape() {
            return Err(invalid("the operator returned a block of the wrong shape"));
        }
        let projected = symmetric_part(v.transpose() * &av);
        let (theta, s) = real_eigen(projected)?;
        let sk = s.columns(0, k).into_owned();
        let x = &v * &sk;
        let ax = &av * &sk;
        let mut residuals = Vec::with_capacity(k);
        let mut corrections = Vec::new();
        let mut raw = Vec::new();
        for root in 0..k {
            let r = ax.column(root) - x.column(root) * theta[root];
            let norm = r.norm();
            residuals.push(norm);
            if norm > options.tolerance {
                let r = r.into_owned();
                let mut correction = precondition(&r, &diagonal, theta[root]);
                op.clean(&mut correction);
                corrections.push(correction);
                if T::TOLERANCE_UNIT > T::ZERO {
                    let mut r = r;
                    op.clean(&mut r);
                    raw.push(r);
                }
            }
        }
        let whole = v.ncols() == n;
        if corrections.is_empty() || whole || iterations >= options.max_iterations {
            let converged = corrections.is_empty() || whole;
            let mut vectors = x;
            for mut column in vectors.column_iter_mut() {
                let mut owned = column.clone_owned();
                fix_sign(&mut owned);
                column.copy_from(&owned);
            }
            return Ok(Roots {
                values: theta[..k].to_vec(),
                vectors,
                residuals,
                iterations,
                converged,
                applications,
            });
        }
        if v.ncols() + corrections.len() > limit {
            // Restart from the current roots and the next ones the subspace holds.
            let keep = (k + corrections.len()).min(v.ncols());
            let c = orthonormal(&s.columns(0, keep).into_owned());
            v = &v * &c;
            av = &av * &c;
        }
        let grown = grow(&v, &corrections, &raw);
        if grown.ncols() == v.ncols() {
            if seeds.is_some() {
                let mut vectors = x;
                for mut column in vectors.column_iter_mut() {
                    let mut owned = column.clone_owned();
                    fix_sign(&mut owned);
                    column.copy_from(&owned);
                }
                return Ok(Roots {
                    values: theta[..k].to_vec(),
                    vectors,
                    residuals,
                    iterations,
                    converged: false,
                    applications,
                });
            }
            return Err(invalid(
                "Davidson stalled: its corrections are inside the subspace before the residuals \
                 reached the tolerance",
            ));
        }
        let new = grown
            .columns(v.ncols(), grown.ncols() - v.ncols())
            .into_owned();
        let anew = op.apply(&new)?;
        applications += new.ncols();
        av = DMatrix::from_columns(
            &av.column_iter()
                .chain(anew.column_iter())
                .map(|c| c.into_owned())
                .collect::<Vec<_>>(),
        );
        v = grown;
    }
}

/// The lowest `options.roots` positive roots `omega` of `(A - B)(A + B) z = omega^2 z`.
///
/// Raises when the projected `A - B` is not positive definite or a projected `omega^2` is not
/// positive: the eigenproblem then has no real root there (an unstable reference, in the
/// language of linear response), and the caller decides what that means.
pub fn lowest_paired<T: Real>(op: &impl Paired<T>, options: &Options<T>) -> Result<PairedRoots<T>> {
    let n = op.dimension();
    check(options, n)?;
    let k = options.roots;
    let diagonal = op.diagonal();
    if diagonal.len() != n || diagonal.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the Davidson diagonal must be finite and match the operator",
        ));
    }
    let limit = options.max_subspace.max(4 * k + 4).min(n);
    let count = initial_count(options, n);
    let mut v = op.starts(count).unwrap_or_else(|| start(&diagonal, count));
    let mut sum = op.sum(&v)?;
    let mut difference = op.difference(&v)?;
    let mut applications = v.ncols();
    let mut iterations = 0;
    loop {
        iterations += 1;
        if sum.shape() != v.shape() || difference.shape() != v.shape() {
            return Err(invalid("the operator returned a block of the wrong shape"));
        }
        let p = symmetric_part(v.transpose() * &sum);
        let m = symmetric_part(v.transpose() * &difference);
        let l = m.clone().cholesky().ok_or_else(|| {
            invalid(
                "the projected A - B is not positive definite: the paired eigenproblem has no \
                 real root (an unstable reference)",
            )
        })?;
        let l = l.l();
        let (squares, u) = real_eigen(symmetric_part(l.transpose() * &p * &l))?;
        if let Some((root, value)) = squares[..k]
            .iter()
            .enumerate()
            .find(|(_, w)| **w <= T::ZERO)
        {
            return Err(invalid(format!(
                "root {root} of the paired eigenproblem has omega^2 = {:.3e} <= 0: no real \
                 root (an unstable reference)",
                value.report()
            )));
        }
        let omega: Vec<T> = squares[..k].iter().map(|w| w.root()).collect();
        let mut a = &l * u.columns(0, k);
        let mut b = &p * &a;
        for root in 0..k {
            let mut column = b.column_mut(root);
            column /= omega[root];
            let scale = a.column(root).dot(&b.column(root)).root();
            a.column_mut(root).scale_mut(T::ONE / scale);
            b.column_mut(root).scale_mut(T::ONE / scale);
        }
        let plus = &v * &a;
        let minus = &v * &b;
        let sum_plus = &sum * &a;
        let difference_minus = &difference * &b;
        let mut residuals = Vec::with_capacity(k);
        let mut corrections = Vec::new();
        let mut raw = Vec::new();
        for root in 0..k {
            let r1 = sum_plus.column(root) - minus.column(root) * omega[root];
            let r2 = difference_minus.column(root) - plus.column(root) * omega[root];
            let norm = (r1.norm_squared() + r2.norm_squared()).root();
            residuals.push(norm);
            if norm > options.tolerance {
                for r in [r1, r2] {
                    let r = r.into_owned();
                    let mut correction = precondition(&r, &diagonal, omega[root]);
                    op.clean(&mut correction);
                    corrections.push(correction);
                    if T::TOLERANCE_UNIT > T::ZERO {
                        let mut r = r;
                        op.clean(&mut r);
                        raw.push(r);
                    }
                }
            }
        }
        let whole = v.ncols() == n;
        if corrections.is_empty() || whole || iterations >= options.max_iterations {
            let converged = corrections.is_empty() || whole;
            let (mut plus, mut minus) = (plus, minus);
            for root in 0..k {
                let mut column = plus.column(root).clone_owned();
                let sign = fix_sign(&mut column);
                plus.column_mut(root).copy_from(&column);
                minus.column_mut(root).scale_mut(sign);
            }
            return Ok(PairedRoots {
                values: omega,
                plus,
                minus,
                residuals,
                iterations,
                converged,
                applications,
            });
        }
        if v.ncols() + corrections.len() > limit {
            let coefficients = DMatrix::from_columns(
                &a.column_iter()
                    .chain(b.column_iter())
                    .map(|c| c.into_owned())
                    .collect::<Vec<_>>(),
            );
            let c = orthonormal(&coefficients);
            v = &v * &c;
            sum = &sum * &c;
            difference = &difference * &c;
        }
        let grown = grow(&v, &corrections, &raw);
        if grown.ncols() == v.ncols() {
            return Err(invalid(
                "Davidson stalled: its corrections are inside the subspace before the residuals \
                 reached the tolerance",
            ));
        }
        let new = grown
            .columns(v.ncols(), grown.ncols() - v.ncols())
            .into_owned();
        let (snew, dnew) = (op.sum(&new)?, op.difference(&new)?);
        applications += new.ncols();
        let join = |old: &DMatrix<T>, add: &DMatrix<T>| {
            DMatrix::from_columns(
                &old.column_iter()
                    .chain(add.column_iter())
                    .map(|c| c.into_owned())
                    .collect::<Vec<_>>(),
            )
        };
        sum = join(&sum, &snew);
        difference = join(&difference, &dnew);
        v = grown;
    }
}
