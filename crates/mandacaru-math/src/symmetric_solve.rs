//! A truncated minimum-norm solve of `A x = b` for a symmetric matrix known only up to noise.
//!
//! The matrix is a finite-difference Hessian: its entries carry a truncation error (the step) and
//! a roundoff error (the analytic gradients it differences), so its smallest eigenvalues are not
//! trustworthy. The noise is measured, not assumed: for the exact Hessian `A - A^T = 0`, so the
//! norm of the antisymmetric part is the size of the error. Eigen-directions whose eigenvalue is
//! within `safety` times that noise of zero (or below `relative` of the largest eigenvalue) are
//! dropped, which is the pseudo-inverse of the matrix: a flat or redundant direction carries no
//! correction. An eigenvalue below `-cutoff` is a real negative curvature and is refused.
use super::invalid;
use crate::{Real, Result};
use nalgebra::{DMatrix, DVector};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The cutoff is at least this many times the measured noise of the matrix.
    pub safety: f64,
    /// The cutoff is at least this fraction of the largest eigenvalue magnitude.
    pub relative: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            safety: 10.,
            relative: 1e-10,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Solution<T: Real = f64> {
    pub x: Vec<T>,
    /// Eigenvalues of the symmetrized matrix, ascending.
    pub eigenvalues: Vec<T>,
    /// The orthonormal eigenvectors, one column per eigenvalue in [`Self::eigenvalues`]' order.
    pub vectors: DMatrix<T>,
    /// `|A - A^T|_F`: the measured size of the error of the matrix.
    pub noise: T,
    /// Directions with `|eigenvalue| <= cutoff` are dropped.
    pub cutoff: T,
    pub kept: usize,
    pub dropped: usize,
    /// The smallest eigenvalue that was kept (`None` if none was).
    pub smallest_kept: Option<T>,
    /// The norm of the part of `b` along the dropped directions.
    pub dropped_rhs: T,
}
impl<T: Real> Solution<T> {
    /// `|b_dropped| / cutoff`: the part of `x` the dropped directions would add if their
    /// eigenvalues were exactly the cutoff. Their true eigenvalues are smaller, so the neglected
    /// part is at least this large; it measures what the truncation leaves out.
    pub fn neglected_scale(&self) -> T {
        if self.dropped_rhs == T::ZERO {
            T::ZERO
        } else {
            self.dropped_rhs / self.cutoff
        }
    }
}

/// The solve in the precision `T` of the matrix. The relative cutoff is at least `64`
/// [`Real::TOLERANCE_UNIT`]s (nothing at `f64`, where the cutoff is the one entered; `7.6e-6` at
/// `f32`): eigenvalues below that fraction of the largest are rounding.
pub fn solve<T: Real>(matrix: &DMatrix<T>, b: &[T], options: &Options) -> Result<Solution<T>> {
    let n = b.len();
    if matrix.nrows() != n
        || matrix.ncols() != n
        || n == 0
        || matrix.iter().chain(b).any(|v| !v.is_finite_value())
        || !(options.safety > 0.)
        || !(options.relative >= 0.)
    {
        return Err(invalid("the symmetric solve needs a finite square matrix, a matching right-hand side and positive tolerances"));
    }
    let noise = (matrix - matrix.transpose()).norm();
    let symmetric = (matrix + matrix.transpose()) * T::constant(0.5);
    // The verified solver: the unverified one can leave the reconstruction off by far more than
    // roundoff, and the truncation then drops or keeps the wrong directions.
    let (eigenvalues, vectors) = super::linalg::real_eigen(symmetric)?;
    let largest = eigenvalues
        .iter()
        .fold(T::ZERO, |m, v| if v.mag() > m { v.mag() } else { m });
    let relative = T::constant(options.relative);
    let least = T::constant(64.) * T::TOLERANCE_UNIT;
    let relative = if relative > least { relative } else { least };
    let (by_noise, by_scale) = (T::constant(options.safety) * noise, relative * largest);
    let cutoff = if by_noise > by_scale {
        by_noise
    } else {
        by_scale
    };
    if eigenvalues[0] < -cutoff {
        return Err(invalid(format!(
            "negative curvature {:.3e} (cutoff {:.3e}): the matrix is indefinite",
            eigenvalues[0].report(),
            cutoff.report()
        )));
    }
    let rhs = DVector::from_column_slice(b);
    let mut x = DVector::zeros(n);
    let (mut kept, mut smallest_kept, mut dropped_rhs) = (0, None, T::ZERO);
    for (i, &value) in eigenvalues.iter().enumerate() {
        let vector = vectors.column(i);
        let component = vector.dot(&rhs);
        if value.mag() <= cutoff {
            dropped_rhs += component * component;
        } else {
            x += vector * (component / value);
            kept += 1;
            smallest_kept =
                Some(smallest_kept.map_or(value, |s: T| if value < s { value } else { s }));
        }
    }
    Ok(Solution {
        x: x.iter().copied().collect(),
        eigenvalues,
        vectors,
        noise,
        cutoff,
        kept,
        dropped: n - kept,
        smallest_kept,
        dropped_rhs: dropped_rhs.root(),
    })
}
