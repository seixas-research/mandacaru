//! Generalized tridiagonal eigenproblems with separable corrections.
//!
//! H = T + U D U^t, S = I + U Q U^t. Only the tridiagonal and
//! projector-sized matrices are stored; no radial-size dense pencil is built.
//!
//! The arithmetic is the scalar's: the tolerances are float64's, raised to what the scalar
//! resolves ([`raised_tolerance`], the value itself at float64).
use super::{invalid, linalg::real_eigen};
use crate::{
    finite, gemm::raised_tolerance, product, storage::Precision, Buffer, Context, Error, Real,
    Result,
};
use nalgebra::{DMatrix, DVector, RealField};

pub struct Pencil<'a, R = f64> {
    pub diagonal: &'a [R],
    pub off_diagonal: &'a [R],
    /// Row-major (radial nodes, projectors).
    pub projectors: &'a [R],
    /// Row-major symmetric (projectors, projectors).
    pub coupling: &'a [R],
    pub metric: &'a [R],
    pub rank: usize,
}

pub struct Eigenpair<R: Real = f64> {
    pub energy: R,
    /// Normalized in the generalized metric, when requested.
    pub vector: Option<Buffer<R>>,
}

fn lit<R: Real>(value: f64) -> R {
    R::constant(value)
}

// LDL inertia of T - shift. Signed tiny pivots implement the limiting
// convention at a pole without dividing by zero.
fn sturm<R: Real>(diagonal: &[R], off: &[R], shift: R) -> usize {
    let tiny = R::TINY.root();
    let mut pivot = diagonal[0] - shift;
    let mut count = 0;
    for i in 0..diagonal.len() {
        if i > 0 {
            pivot = diagonal[i] - shift - off[i - 1] * (off[i - 1] / pivot);
        }
        if pivot.mag() < tiny {
            pivot = -tiny;
        }
        count += usize::from(pivot < R::ZERO);
    }
    count
}

/// Adjacent-row pivoting for a tridiagonal system, with multiple RHS.
/// Pivoting matters here: a bisection shift may coincide with a leading
/// principal minor even when the full matrix is nonsingular.
fn solve_tridiagonal<R: Real>(
    diagonal: &[R],
    off: &[R],
    shift: R,
    mut rhs: DMatrix<R>,
) -> Result<DMatrix<R>> {
    let n = diagonal.len();
    let mut d: Vec<R> = diagonal.iter().map(|&v| v - shift).collect();
    let mut upper = off.to_vec();
    let mut second = vec![R::ZERO; n.saturating_sub(2)];
    for i in 0..n - 1 {
        if d[i].mag() >= off[i].mag() {
            if d[i] == R::ZERO {
                return Err(Error::Kernel("singular tridiagonal shift".into()));
            }
            let factor = off[i] / d[i];
            d[i + 1] -= factor * upper[i];
            for j in 0..rhs.ncols() {
                let above = rhs[(i, j)];
                rhs[(i + 1, j)] -= factor * above;
            }
        } else {
            let factor = d[i] / off[i];
            d[i] = off[i];
            let next = d[i + 1];
            d[i + 1] = upper[i] - factor * next;
            upper[i] = next;
            if i + 2 < n {
                second[i] = upper[i + 1];
                upper[i + 1] *= -factor;
            }
            for j in 0..rhs.ncols() {
                let previous = rhs[(i, j)];
                rhs[(i, j)] = rhs[(i + 1, j)];
                rhs[(i + 1, j)] = previous - factor * rhs[(i + 1, j)];
            }
        }
    }
    if d[n - 1] == R::ZERO {
        return Err(Error::Kernel("singular tridiagonal shift".into()));
    }
    for j in 0..rhs.ncols() {
        rhs[(n - 1, j)] /= d[n - 1];
        if n > 1 {
            rhs[(n - 2, j)] = (rhs[(n - 2, j)] - upper[n - 2] * rhs[(n - 1, j)]) / d[n - 2];
        }
        for i in (0..n.saturating_sub(2)).rev() {
            rhs[(i, j)] =
                (rhs[(i, j)] - upper[i] * rhs[(i + 1, j)] - second[i] * rhs[(i + 2, j)]) / d[i];
        }
    }
    if rhs.iter().any(|v| !v.is_finite_value()) {
        return Err(Error::Kernel("nonfinite tridiagonal solution".into()));
    }
    Ok(rhs)
}

struct Correction<R: Real> {
    weights: Vec<R>,
    columns: DMatrix<R>,
}
fn correction<R: Real>(
    u: &DMatrix<R>,
    d: &DMatrix<R>,
    q: &DMatrix<R>,
    shift: R,
) -> Result<Correction<R>> {
    if d.is_empty() {
        return Ok(Correction {
            weights: Vec::new(),
            columns: u.clone(),
        });
    }
    let (beta, vectors) = real_eigen(d - q * shift)?;
    let scale = beta
        .iter()
        .map(|v| v.mag())
        .fold(R::ZERO, |a, b| RealField::max(a, b));
    let cut = raised_tolerance::<R>(1e-14, 1) * scale;
    let keep: Vec<_> = (0..beta.len()).filter(|&i| beta[i].mag() > cut).collect();
    let rotated = DMatrix::from_fn(beta.len(), keep.len(), |i, j| vectors[(i, keep[j])]);
    Ok(Correction {
        weights: keep.iter().map(|&i| beta[i]).collect(),
        columns: u * rotated,
    })
}

// Inertia of the bordered matrix [[T-shift,W],[W^t,-beta^-1]].
// Eliminate radial rows in 1x1/2x2 blocks. Unlike subtracting two
// near-singular resolvents, this is defined even at an exact pole of T.
fn below<R: Real>(
    p: &Pencil<'_, R>,
    u: &DMatrix<R>,
    d: &DMatrix<R>,
    q: &DMatrix<R>,
    shift: R,
) -> Result<usize> {
    let c = correction(u, d, q, shift)?;
    if c.weights.is_empty() {
        return Ok(sturm(p.diagonal, p.off_diagonal, shift));
    }
    let n = p.diagonal.len();
    let mut diagonal: Vec<R> = p.diagonal.iter().map(|&v| v - shift).collect();
    let mut w = c.columns;
    let mut border = DMatrix::from_diagonal(&DVector::from_iterator(
        c.weights.len(),
        c.weights.iter().map(|&b| lit::<R>(-1.) / b),
    ));
    let removed = c.weights.iter().filter(|&&v| v > R::ZERO).count();
    let mut negative = 0;
    let mut i = 0;
    while i < n {
        let rank = border.nrows();
        let a = diagonal[i];
        let e = p.off_diagonal.get(i).copied().unwrap_or(R::ZERO);
        if a != R::ZERO && (a.mag() >= lit::<R>(0.64) * e.mag() || e == R::ZERO) {
            negative += usize::from(a < R::ZERO);
            if i + 1 < n {
                diagonal[i + 1] -= e * (e / a);
            }
            for j in 0..rank {
                for k in 0..rank {
                    border[(j, k)] -= w[(i, j)] * (w[(i, k)] / a);
                }
            }
            if i + 1 < n {
                for j in 0..rank {
                    let above = w[(i, j)];
                    w[(i + 1, j)] -= (e / a) * above;
                }
            }
            i += 1;
        } else if e != R::ZERO {
            let b = diagonal[i + 1];
            let determinant = a * b - e * e;
            // A singular 2x2 block with a!=0 can still be eliminated one
            // row at a time; the next iteration handles its zero Schur pivot.
            if determinant == R::ZERO && a != R::ZERO {
                negative += usize::from(a < R::ZERO);
                diagonal[i + 1] = R::ZERO;
                for j in 0..rank {
                    for k in 0..rank {
                        border[(j, k)] -= w[(i, j)] * (w[(i, k)] / a);
                    }
                }
                for j in 0..rank {
                    let above = w[(i, j)];
                    w[(i + 1, j)] -= (e / a) * above;
                }
                i += 1;
                continue;
            }
            negative += if determinant < R::ZERO {
                1
            } else if a + b < R::ZERO {
                2
            } else {
                0
            };
            let aa = b / determinant;
            let ab = -e / determinant;
            let bb = a / determinant;
            for j in 0..rank {
                for k in 0..rank {
                    border[(j, k)] -= w[(i, j)] * (aa * w[(i, k)] + ab * w[(i + 1, k)])
                        + w[(i + 1, j)] * (ab * w[(i, k)] + bb * w[(i + 1, k)]);
                }
            }
            if i + 2 < n {
                let next = p.off_diagonal[i + 1];
                diagonal[i + 2] -= next * next * bb;
                for j in 0..rank {
                    let step = next * (ab * w[(i, j)] + bb * w[(i + 1, j)]);
                    w[(i + 2, j)] -= step;
                }
            }
            i += 2;
        } else {
            // An isolated zero diagonal can couple to the border. Pivot
            // against its largest border entry: the inverse's border-border
            // entry is zero, so the remaining tridiagonal structure survives.
            let pivot = (0..rank).max_by(|&j, &k| w[(i, j)].mag().total_order(w[(i, k)].mag()));
            if let Some(pivot) = pivot.filter(|&j| w[(i, j)] != R::ZERO) {
                let value = w[(i, pivot)];
                let keep: Vec<_> = (0..rank).filter(|&j| j != pivot).collect();
                let next_border = DMatrix::from_fn(rank - 1, rank - 1, |j, k| {
                    let (j, k) = (keep[j], keep[k]);
                    border[(j, k)]
                        + border[(pivot, pivot)] * (w[(i, j)] / value) * (w[(i, k)] / value)
                        - (w[(i, j)] * border[(pivot, k)] + border[(j, pivot)] * w[(i, k)]) / value
                });
                let next_w = DMatrix::from_fn(n, rank - 1, |j, k| {
                    w[(j, keep[k])] - w[(j, pivot)] * (w[(i, keep[k])] / value)
                });
                border = next_border;
                w = next_w;
                negative += 1;
            }
            i += 1;
        }
    }
    if i == n && border.nrows() != 0 {
        let (values, _) = real_eigen((&border + border.transpose()) * lit::<R>(0.5))?;
        negative += values.iter().filter(|&&v| v < R::ZERO).count();
    }
    if negative < removed || negative - removed > n {
        return Err(Error::Kernel("unstable separable-pencil inertia".into()));
    }
    Ok(negative - removed)
}

fn apply_metric<R: Real>(u: &DMatrix<R>, q: &DMatrix<R>, v: &DVector<R>) -> DVector<R> {
    v + u * (q * (u.transpose() * v))
}
fn apply_h<R: Real>(
    p: &Pencil<'_, R>,
    u: &DMatrix<R>,
    d: &DMatrix<R>,
    v: &DVector<R>,
) -> DVector<R> {
    let mut out = u * (d * (u.transpose() * v));
    for i in 0..v.len() {
        out[i] += p.diagonal[i] * v[i];
        if i > 0 {
            out[i] += p.off_diagonal[i - 1] * v[i - 1];
        }
        if i + 1 < v.len() {
            out[i] += p.off_diagonal[i] * v[i + 1];
        }
    }
    out
}

/// [`apply_h`] of a `kinetic + potential` pencil with the tridiagonal part in difference form,
/// `V_i v_i + e_i (v_{i+1} - v_i) + e_{i-1} (v_{i-1} - v_i)` (a node outside is zero): the
/// potential enters as itself, not through a diagonal that holds it only to the rounding of the
/// kinetic term.
fn apply_split<R: Real>(
    p: &Pencil<'_, R>,
    potential: &[R],
    u: &DMatrix<R>,
    d: &DMatrix<R>,
    v: &DVector<R>,
) -> DVector<R> {
    let mut out = u * (d * (u.transpose() * v));
    let n = v.len();
    for i in 0..n {
        let mut row = potential[i] * v[i];
        if i + 1 < n {
            row += p.off_diagonal[i] * (v[i + 1] - v[i]);
            if i == 0 {
                row -= p.off_diagonal[i] * v[i];
            }
        }
        if i > 0 {
            row += p.off_diagonal[i - 1] * (v[i - 1] - v[i]);
            if i + 1 == n {
                row -= p.off_diagonal[i - 1] * v[i];
            }
        }
        out[i] += row;
    }
    out
}

/// The corrections of an eigenvector above float64 against the residual of [`apply_split`].
const REFINEMENTS: usize = 2;

/// `v^t H v / v^t S v` with the tridiagonal part in difference form,
/// `sum (row sum) v_i^2 - sum e_i (v_{i+1} - v_i)^2`, which does not cancel the large kinetic
/// terms against each other. With the `potential` of a `kinetic + potential` diagonal (a second
/// difference, whose rows sum to zero inside), the row sums are formed from it and not from the
/// diagonal, which holds it only to the rounding of the kinetic term.
fn rayleigh<R: Real>(
    p: &Pencil<'_, R>,
    potential: Option<&[R]>,
    u: &DMatrix<R>,
    d: &DMatrix<R>,
    q: &DMatrix<R>,
    v: &DVector<R>,
) -> R {
    // Thousands of terms of both signs: compensated, as is the norm below (only above float64).
    let mut total = crate::gemm::Accumulator::new(R::ZERO);
    let mut norm = crate::gemm::Accumulator::new(R::ZERO);
    for i in 0..v.len() {
        norm.add(v[i] * v[i]);
        let (left, right) = (i > 0, i + 1 < v.len());
        let row = match potential {
            Some(values) => {
                let mut row = values[i];
                if !left && right {
                    row -= p.off_diagonal[i];
                }
                if !right && left {
                    row -= p.off_diagonal[i - 1];
                }
                row
            }
            None => {
                let mut row = p.diagonal[i];
                if left {
                    row += p.off_diagonal[i - 1];
                }
                if right {
                    row += p.off_diagonal[i];
                }
                row
            }
        };
        if right {
            let step = v[i + 1] - v[i];
            total.add(-(p.off_diagonal[i] * step * step));
        }
        total.add(row * v[i] * v[i]);
    }
    // `u^t v` sums over the nodes as well.
    let projected = DVector::from_iterator(
        u.ncols(),
        (0..u.ncols()).map(|j| {
            let mut sum = crate::gemm::Accumulator::new(R::ZERO);
            for i in 0..v.len() {
                sum.add(u[(i, j)] * v[i]);
            }
            sum.total()
        }),
    );
    total.add(projected.dot(&(d * &projected)));
    norm.add(projected.dot(&(q * &projected)));
    total.total() / norm.total()
}

/// The `state`-th eigenpair in float64: [`eigenpair_in`].
pub fn eigenpair(ctx: &Context, p: Pencil<'_>, state: usize, vectors: bool) -> Result<Eigenpair> {
    eigenpair_in::<f64>(ctx, p, state, vectors)
}

/// The `state`-th eigenpair in the arithmetic of `R`. A float64 pencil without projectors goes to
/// the tridiagonal kernel; every other one is bisected and inverse-iterated here.
pub fn eigenpair_in<R: Real>(
    ctx: &Context,
    p: Pencil<'_, R>,
    state: usize,
    vectors: bool,
) -> Result<Eigenpair<R>> {
    solve_pencil(ctx, p, None, state, vectors)
}

/// [`eigenpair_in`] of a pencil whose diagonal is a second-difference kinetic term plus
/// `potential`: above float64 the eigenvalue is formed from `potential` itself. float64 takes the
/// diagonal, as `eigenpair_in`.
pub fn eigenpair_split_in<R: Real>(
    ctx: &Context,
    p: Pencil<'_, R>,
    potential: &[R],
    state: usize,
    vectors: bool,
) -> Result<Eigenpair<R>> {
    if potential.len() != p.diagonal.len() {
        return Err(invalid("the potential must match the pencil's diagonal"));
    }
    finite(potential, "separable potential")?;
    solve_pencil(ctx, p, Some(potential), state, vectors)
}

fn solve_pencil<R: Real>(
    ctx: &Context,
    p: Pencil<'_, R>,
    potential: Option<&[R]>,
    state: usize,
    vectors: bool,
) -> Result<Eigenpair<R>> {
    let n = p.diagonal.len();
    let r = p.rank;
    if n == 0
        || state >= n
        || p.off_diagonal.len() != n - 1
        || p.projectors.len() != product(&[n, r])?
        || p.coupling.len() != product(&[r, r])?
        || p.metric.len() != product(&[r, r])?
    {
        return Err(invalid(
            "invalid separable-pencil dimensions or state index",
        ));
    }
    for values in [
        p.diagonal,
        p.off_diagonal,
        p.projectors,
        p.coupling,
        p.metric,
    ] {
        finite(values, "separable pencil")?;
    }
    for matrix in [p.coupling, p.metric] {
        for a in 0..r {
            for b in 0..a {
                let (x, y) = (matrix[a * r + b], matrix[b * r + a]);
                if (x - y).mag()
                    > raised_tolerance::<R>(1e-12, 8) * (R::ONE + RealField::max(x.mag(), y.mag()))
                {
                    return Err(invalid("separable coupling and metric must be symmetric"));
                }
            }
        }
    }
    // Covers all nalgebra temporaries, inverse iteration, and tridiagonal LU.
    // This bound is linear in radial nodes at fixed projector rank.
    let _workspace = ctx.reserve(
        product(&[n, r.checked_add(8).ok_or(Error::Overflow)?, 8, 12])?
            .checked_add(product(&[r, r, 8, 32])?)
            .ok_or(Error::Overflow)?,
    )?;
    if r == 0 && R::PRECISION == Precision::Float64 {
        // The kernel is float64's; the numbers pass through it unchanged.
        let wide = |v: &[R]| v.iter().map(|x| x.report()).collect::<Vec<f64>>();
        let (energy, found) =
            crate::kernels::eigenpair(ctx, &wide(p.diagonal), &wide(p.off_diagonal), state)?;
        let vector = if vectors {
            let mut out = ctx.allocate::<R>(n)?;
            for (to, &from) in out.as_mut_slice().iter_mut().zip(found.as_slice()) {
                *to = lit::<R>(from);
            }
            Some(out)
        } else {
            None
        };
        return Ok(Eigenpair {
            energy: lit::<R>(energy),
            vector,
        });
    }
    let u = DMatrix::from_row_slice(n, r, p.projectors);
    let d = DMatrix::from_row_slice(r, r, p.coupling);
    let q = DMatrix::from_row_slice(r, r, p.metric);
    if r > 0 {
        let (gram, rotation) = real_eigen(u.transpose() * &u)?;
        let sqrt_gram = &rotation
            * DMatrix::from_diagonal(&DVector::from_iterator(
                r,
                gram.iter().map(|&v| RealField::max(v, R::ZERO).root()),
            ))
            * rotation.transpose();
        let (metric_values, _) =
            real_eigen(DMatrix::identity(r, r) + &sqrt_gram * &q * &sqrt_gram)?;
        if metric_values[0] <= raised_tolerance::<R>(1e-12, 8) {
            return Err(invalid("separable overlap must be positive definite"));
        }
    }
    let mut lo = lit::<R>(f64::INFINITY);
    let mut hi = lit::<R>(f64::NEG_INFINITY);
    for i in 0..n {
        let radius = if i > 0 {
            p.off_diagonal[i - 1].mag()
        } else {
            R::ZERO
        } + if i + 1 < n {
            p.off_diagonal[i].mag()
        } else {
            R::ZERO
        };
        lo = RealField::min(lo, p.diagonal[i] - radius);
        hi = RealField::max(hi, p.diagonal[i] + radius);
    }
    // The Gershgorin bound of the tridiagonal part: the size of its largest elements.
    let extent = RealField::max(lo.mag(), hi.mag());
    let padding = R::ONE + extent;
    lo -= padding;
    hi += padding;
    for _ in 0..128 {
        if below(&p, &u, &d, &q, lo)? <= state {
            break;
        }
        lo -= lit::<R>(2.) * (R::ONE + lo.mag());
        if !lo.is_finite_value() {
            return Err(invalid("unbounded separable eigenvalue bracket"));
        }
    }
    for _ in 0..128 {
        if below(&p, &u, &d, &q, hi)? > state {
            break;
        }
        hi += lit::<R>(2.) * (R::ONE + hi.mag());
        if !hi.is_finite_value() {
            return Err(invalid("unbounded separable eigenvalue bracket"));
        }
    }
    let width = raised_tolerance::<R>(2e-13, 2);
    for _ in 0..160 {
        let mid = lo + lit::<R>(0.5) * (hi - lo);
        if mid == lo || mid == hi || hi - lo < width * (R::ONE + mid.mag()) {
            break;
        }
        if below(&p, &u, &d, &q, mid)? > state {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mut energy = lo + lit::<R>(0.5) * (hi - lo);
    // A Sturm count resolves an eigenvalue only to the scalar's roundoff of the largest matrix
    // element. Above float64 that is too coarse for a radial operator (2e4 Ha at 0.01 Bohr),
    // so there the eigenvalue is the Rayleigh quotient of the eigenvector.
    let fine = R::PRECISION == Precision::Float64;
    if !vectors && fine {
        return Ok(Eigenpair {
            energy,
            vector: None,
        });
    }
    let shift = energy - raised_tolerance::<R>(1e-7, 32) * (R::ONE + energy.mag());
    let c = correction(&u, &d, &q, shift)?;
    let inverse_u = solve_tridiagonal(p.diagonal, p.off_diagonal, shift, c.columns.clone())?;
    let inner = DMatrix::from_diagonal(&DVector::from_iterator(
        c.weights.len(),
        c.weights.iter().map(|&b| R::ONE / b),
    )) + c.columns.transpose() * &inverse_u;
    let lu = inner.lu();
    let mut v = DVector::from_fn(n, |i, _| {
        nalgebra::ComplexField::sin(lit::<R>((i + 1) as f64) * lit::<R>(1.618_033_988_749_895))
    });
    // The residual of an exact eigenvector computed in `R` is its roundoff of the matrix.
    let floor = if fine {
        R::ZERO
    } else {
        lit::<R>(4.) * R::EPS * extent
    };
    // `(H - shift S)^{-1} rhs` by the tridiagonal elimination and the Woodbury correction.
    let resolve = |rhs: &DVector<R>| -> Result<DVector<R>> {
        let solved = solve_tridiagonal(
            p.diagonal,
            p.off_diagonal,
            shift,
            DMatrix::from_column_slice(n, 1, rhs.as_slice()),
        )?;
        let mut next = solved.column(0).into_owned();
        if !c.weights.is_empty() {
            let projected = c.columns.transpose() * &next;
            let small = lu
                .solve(&projected)
                .ok_or_else(|| Error::Kernel("singular separable inverse iteration".into()))?;
            next -= &inverse_u * small;
        }
        Ok(next)
    };
    let normalized = |next: DVector<R>| -> Result<DVector<R>> {
        let norm = next.dot(&apply_metric(&u, &q, &next));
        if !norm.is_finite_value() || norm <= R::ZERO {
            return Err(Error::Kernel("invalid generalized eigenvector norm".into()));
        }
        Ok(next / norm.root())
    };
    for iteration in 0..24 {
        v = normalized(resolve(&apply_metric(&u, &q, &v))?)?;
        let h_v = apply_h(&p, &u, &d, &v);
        let s_v = apply_metric(&u, &q, &v);
        // Above float64 the bisection value is coarser than the vector: take the vector's own.
        if !fine {
            energy = rayleigh(&p, potential, &u, &d, &q, &v);
        }
        let residual = (&h_v - &s_v * energy).norm();
        let limit = raised_tolerance::<R>(2e-9, 64) * (R::ONE + energy.mag()) * s_v.norm()
            + floor * v.norm();
        // With a floor the first iterates can pass while still mixed: take three.
        if residual <= limit && (fine || iteration >= 2) {
            // Above float64 the elimination takes the diagonal, which holds the potential only
            // to the rounding of the kinetic term (`4 eps / h^2`), and the vector solves that
            // potential: correct it against the residual formed from the potential itself.
            if let Some(potential) = potential.filter(|_| !fine) {
                for _ in 0..REFINEMENTS {
                    let r =
                        apply_split(&p, potential, &u, &d, &v) - apply_metric(&u, &q, &v) * energy;
                    v = normalized(&v - resolve(&r)?)?;
                    energy = rayleigh(&p, Some(potential), &u, &d, &q, &v);
                }
            }
            if !vectors {
                return Ok(Eigenpair {
                    energy,
                    vector: None,
                });
            }
            if let Some(pivot) = (0..n).max_by(|&a, &b| v[a].mag().total_order(v[b].mag())) {
                if v[pivot] < R::ZERO {
                    v *= -R::ONE;
                }
            }
            let mut vector = ctx.allocate(n)?;
            vector.as_mut_slice().copy_from_slice(v.as_slice());
            return Ok(Eigenpair {
                energy,
                vector: Some(vector),
            });
        }
    }
    Err(Error::Kernel(
        "separable eigenvector did not converge".into(),
    ))
}
