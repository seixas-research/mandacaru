//! The weights of a Pulay (DIIS) extrapolation from the Gram matrix of the stored errors.
//!
//! Given `B_ij = <e_i, e_j>`, the weights minimize `|sum_i w_i e_i|` under `sum_i w_i = 1`. The
//! module knows neither the quantity extrapolated (a Fock matrix, a mixed density) nor the model:
//! a caller builds the Gram matrix in its own inner product and combines its stored vectors with
//! the weights returned.
//!
//! Two solves, chosen by the caller for its scalar:
//!
//! - **Plain** (`minimum_norm` false): the LU solve of the bordered system, refused when it has no
//!   solution or a weight (or the multiplier) is not finite or exceeds `1e12`. This is the solve
//!   of float64, whose iterations are the same to the bit as before it was shared.
//! - **Minimum norm** (`minimum_norm` true): the weights minimizing the error are not unique when
//!   a direction `n` of the weights has `sum n_i = 0` and `sum n_i e_i` zero or small (two stored
//!   errors equal or nearly equal, or more stored errors than the error space has dimensions);
//!   a solve that follows a large component of `n` returns a true minimizer whose combination is
//!   garbage. The system is normalized (`B~ = D^(-1/2) B D^(-1/2)`, `D` the diagonal of `B`, so
//!   that errors falling by ten orders of magnitude do not look like small modes), bordered with
//!   the constraint row `c_i = 1 / |e_i|` of norm `|c|`, and solved with the pseudo-inverse of the
//!   symmetric bordered matrix `K` that drops the modes with `|lambda| <= truncation max
//!   |lambda|`. The null modes of `K` are exactly the directions `n` (a null mode has no
//!   component along the constraint), so the right side, which lives on the constraint row, has
//!   no part in them. The weights are the raw ones divided by their sum, accepted only above one
//!   half (the sum is `1 - sum_dropped s_k^2`, within rounding of 1 for a sound solve), and then
//!   the caller's `accept` decides whether they minimize anything.
//!
//!   The weights are bounded, in exact arithmetic, by `8/3 (n + 1) sqrt(n / truncation)`: every
//!   kept mode has `|lambda| > truncation`, the constraint component of a mode is of the order of
//!   `sqrt(n |lambda|)` and its share of the solution of `sqrt(n / |lambda|)`.
use crate::linalg::real_eigen;
use crate::{running_sum, Real};
use nalgebra::{DMatrix, DVector};

/// The Pulay weights of the window whose errors have the Gram matrix `gram` (`n x n`, `n >= 1`),
/// or `None` for no extrapolation: the caller then takes its latest vector, the plain iteration.
///
/// `minimum_norm` and `truncation` are the scalar's choices (see the module). `accept` is asked
/// once, with the weights of the minimum-norm solve, whether they minimize the combined error (a
/// check that needs the stored errors, not only their Gram matrix); it is not asked of the plain
/// solve.
pub fn pulay_weights<T: Real>(
    gram: &DMatrix<T>,
    minimum_norm: bool,
    truncation: T,
    accept: impl FnOnce(&[T]) -> bool,
) -> Option<Vec<T>> {
    let n = gram.nrows();
    if !minimum_norm {
        return plain(gram);
    }
    // `|e_i|`; a zero or non-finite error has no direction to normalize by.
    let scale: Vec<T> = (0..n).map(|i| gram[(i, i)].root()).collect();
    if scale.iter().any(|s| !(*s > T::ZERO && s.is_finite_value())) {
        return None;
    }
    // `|c|` of the constraint row `c_i = 1 / |e_i|`.
    let norm = running_sum(scale.iter().map(|s| T::ONE / (*s * *s))).root();
    let bordered = DMatrix::from_fn(n + 1, n + 1, |i, j| match (i < n, j < n) {
        (true, true) => gram[(i, j)] / (scale[i] * scale[j]),
        (false, false) => T::ZERO,
        (true, false) => -T::ONE / (scale[i] * norm),
        (false, true) => -T::ONE / (scale[j] * norm),
    });
    let (values, vectors) = real_eigen(bordered).ok()?;
    let largest = values.iter().fold(T::ZERO, |m: T, v| larger(m, v.mag()));
    let mut solution = DVector::<T>::zeros(n + 1);
    for (k, lambda) in values.iter().enumerate() {
        if lambda.mag() > truncation * largest {
            // `r = (0, ..., 0, -1 / |c|)`.
            let overlap = -vectors[(n, k)] / norm;
            solution += vectors.column(k) * (overlap / *lambda);
        }
    }
    let raw: Vec<T> = (0..n).map(|i| solution[i] / scale[i]).collect();
    // One half or less (a negative sum included) is a broken solve, not a solution; the
    // division only makes `sum w = 1` exact.
    let total: T = running_sum(raw.iter().copied());
    if !(total.is_finite_value() && total > T::constant(0.5)) {
        return None;
    }
    let weights: Vec<T> = raw.iter().map(|w| *w / total).collect();
    accept(&weights).then_some(weights)
}

/// The LU solve of the bordered system `[[B, -1], [-1^T, 0]] (w, lambda) = (0, -1)`: `None` when
/// it has no solution or an entry is not finite or exceeds `1e12`.
fn plain<T: Real>(gram: &DMatrix<T>) -> Option<Vec<T>> {
    let n = gram.nrows();
    let mut b = DMatrix::<T>::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] = gram[(i, j)];
        }
        b[(i, n)] = -T::ONE;
        b[(n, i)] = -T::ONE;
    }
    let mut rhs = DVector::<T>::zeros(n + 1);
    rhs[n] = -T::ONE;
    let solution = b.lu().solve(&rhs)?;
    let bound = T::constant(1e12);
    if solution
        .iter()
        .any(|w| !w.is_finite_value() || w.mag() > bound)
    {
        return None;
    }
    Some(solution.iter().take(n).copied().collect())
}

/// The larger of two values; `other` when `a` is not a number.
fn larger<T: Real>(a: T, other: T) -> T {
    if other > a || a.partial_cmp(&a).is_none() {
        other
    } else {
        a
    }
}
