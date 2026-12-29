//! Quadrature, validation and differentiation on radial meshes.
use super::invalid;
use crate::{finite, Result};
use nalgebra::{DMatrix, DVector};
use std::f64::consts::PI;

/// Composite trapezoid on a strictly increasing radial mesh.
pub fn integrate(r: &[f64], values: &[f64]) -> Result<f64> {
    integrate_in::<f64>(r, values)
}

/// [`integrate`] on a mesh and values in the scalar `R`; at `f64` it is `integrate`, operation
/// for operation.
pub fn integrate_in<R: crate::Real>(r: &[R], values: &[R]) -> Result<R> {
    if r.len() < 4
        || values.len() != r.len()
        || r[0] < R::ZERO
        || r.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(invalid(
            "radial arrays need at least four increasing nonnegative radii and matching values",
        ));
    }
    if r.iter().chain(values).any(|v| !v.is_finite_value()) {
        return Err(invalid("radial mesh and values must be finite"));
    }
    let half = R::constant(0.5);
    Ok(r.windows(2)
        .zip(values.windows(2))
        .map(|(r, v)| half * (r[1] - r[0]) * (v[0] + v[1]))
        .fold(-R::ZERO, |sum, term| sum + term))
}
pub fn validate(r: &[f64], values: &[f64]) -> Result<()> {
    if r.len() < 4 || values.len() != r.len() || r[0] < 0. || r.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "radial arrays need at least four increasing nonnegative radii and matching values",
        ));
    }
    finite(r, "radial mesh")?;
    finite(values, "radial values")
}
/// Second-order first derivative on a mesh, edges included (the `edge_order=2`
/// convention): the uniform formulas when every step is identical, the
/// nonuniform ones otherwise.
pub fn gradient(x: &[f64], f: &[f64]) -> Result<Vec<f64>> {
    validate(x, f)?;
    gradient_in::<f64>(x, f)
}
/// [`gradient`] on a mesh and values in the scalar `R`; at `f64` it is `gradient`, operation for
/// operation.
pub fn gradient_in<R: crate::Real>(x: &[R], f: &[R]) -> Result<Vec<R>> {
    if x.len() != f.len() || x.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "a radial gradient needs increasing radii and matching values",
        ));
    }
    if x.iter().chain(f).any(|v| !v.is_finite_value()) {
        return Err(invalid("radial mesh and values must be finite"));
    }
    let n = x.len();
    if n < 3 {
        return Err(invalid("a second-order gradient needs three points"));
    }
    let [half, two, three_halves] = [0.5, 2., 1.5].map(R::constant);
    let steps = x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
    let mut out = vec![R::ZERO; n];
    if steps.iter().all(|s| *s == steps[0]) {
        let h = steps[0];
        for i in 1..n - 1 {
            out[i] = (f[i + 1] - f[i - 1]) / (two * h);
        }
        out[0] = (-three_halves * f[0] + two * f[1] - half * f[2]) / h;
        out[n - 1] = (half * f[n - 3] - two * f[n - 2] + three_halves * f[n - 1]) / h;
        return Ok(out);
    }
    for i in 1..n - 1 {
        let (hs, hd) = (steps[i - 1], steps[i]);
        out[i] = (hs * hs * f[i + 1] - hd * hd * f[i - 1] + (hd * hd - hs * hs) * f[i])
            / (hs * hd * (hd + hs));
    }
    let (d1, d2) = (steps[0], steps[1]);
    out[0] = -(two * d1 + d2) / (d1 * (d1 + d2)) * f[0] + (d1 + d2) / (d1 * d2) * f[1]
        - d1 / (d2 * (d1 + d2)) * f[2];
    let (d1, d2) = (steps[n - 3], steps[n - 2]);
    out[n - 1] = d2 / (d1 * (d1 + d2)) * f[n - 3] - (d2 + d1) / (d1 * d2) * f[n - 2]
        + (two * d2 + d1) / (d2 * (d1 + d2)) * f[n - 1];
    Ok(out)
}
/// Gauss–Legendre nodes and weights, generated natively by Newton iteration.
pub fn gauss_legendre(n: usize) -> Result<Vec<(f64, f64)>> {
    gauss_legendre_in::<f64>(n)
}
/// [`gauss_legendre`] in the scalar `R`: the Newton iteration runs in `R` and stops at four of
/// its machine epsilons.
pub fn gauss_legendre_in<R: crate::Real>(n: usize) -> Result<Vec<(R, R)>> {
    if !(2..=4096).contains(&n) {
        return Err(invalid("quadrature order must be in 2..4096"));
    }
    let (zero, one, two) = (R::ZERO, R::ONE, R::constant(2.));
    let mut nodes = vec![(zero, zero); n];
    for i in 0..n.div_ceil(2) {
        let mut x =
            (R::constant(PI) * R::constant(i as f64 + 0.75) / R::constant(n as f64 + 0.5)).cos();
        let mut derivative = zero;
        for iteration in 0..100 {
            let (mut prior, mut current) = (one, x);
            for degree in 2..=n {
                let next = (R::constant((2 * degree - 1) as f64) * x * current
                    - R::constant((degree - 1) as f64) * prior)
                    / R::constant(degree as f64);
                prior = current;
                current = next;
            }
            derivative = R::constant(n as f64) * (x * current - prior) / (x * x - one);
            let next = x - current / derivative;
            let step = next - x;
            if (if step < zero { -step } else { step }) < R::constant(4.) * R::EPS {
                x = next;
                break;
            }
            if iteration == 99 {
                return Err(invalid("Gauss–Legendre root did not converge"));
            }
            x = next;
        }
        let weight = two / ((one - x * x) * derivative * derivative);
        nodes[i] = (-x, weight);
        nodes[n - 1 - i] = (x, weight);
    }
    Ok(nodes)
}
/// Local polynomial fit of values and derivatives, with a scaled abscissa.
pub fn derivatives(
    r: &[f64],
    values: &[f64],
    at: f64,
    order: usize,
    window: usize,
) -> Result<Vec<f64>> {
    validate(r, values)?;
    if !at.is_finite() || order > 6 || at < r[0] || at > r[r.len() - 1] {
        return Err(invalid("invalid radial derivative request"));
    }
    let center = r.partition_point(|x| *x < at).min(r.len() - 1);
    let half = window.max(order + 1).min((r.len() - 1) / 2);
    let start = center.saturating_sub(half).min(r.len() - 2 * half - 1);
    let end = start + 2 * half + 1;
    let scale = (r[end - 1] - r[start]).max(f64::MIN_POSITIVE);
    let degree = (order + 4).min(end - start - 1);
    let matrix = DMatrix::from_fn(end - start, degree + 1, |i, j| {
        ((r[start + i] - at) / scale).powi(j as i32)
    });
    let target = DVector::from_column_slice(&values[start..end]);
    let coefficients = matrix
        .svd(true, true)
        .solve(&target, 1e-13)
        .map_err(invalid)?;
    let mut factorial = 1.;
    Ok((0..=order)
        .map(|i| {
            if i > 0 {
                factorial *= i as f64;
            }
            coefficients[i] * factorial / scale.powi(i as i32)
        })
        .collect())
}

/// Four-knot Lagrange interpolation on a mesh validated by `validate`.
/// The caller supplies at least four mesh values and matching samples.
pub fn interpolate(r: &[f64], values: &[f64], x: f64) -> f64 {
    let start = r
        .partition_point(|v| *v < x)
        .saturating_sub(2)
        .min(r.len() - 4);
    (start..start + 4)
        .map(|i| {
            values[i]
                * (start..start + 4)
                    .filter(|&j| j != i)
                    .map(|j| (x - r[j]) / (r[i] - r[j]))
                    .product::<f64>()
        })
        .sum()
}

/// Derivatives of `values(r)` at `at`, up to `order`, from a degree-`degree` polynomial fit
/// in `r - at` over the `2 * window + 1` nodes centered on the node nearest `at`.
///
/// This is the fit the PAW generator matches cutoffs with: the center is the nearest node (the
/// lower index on a tie), the window is truncated at the ends of the mesh, the abscissa is not
/// rescaled, the Vandermonde columns are normalized to unit length and the least-squares
/// solution drops singular values below `len * epsilon` of the largest. Unlike
/// [`derivatives`], whose degree follows the order and whose center is the first node at or
/// above `at`, every one of those choices is explicit here. A derivative above the degree is 0.
pub fn local_derivatives(
    r: &[f64],
    values: &[f64],
    at: f64,
    order: usize,
    window: usize,
    degree: usize,
) -> Result<Vec<f64>> {
    validate(r, values)?;
    if !at.is_finite() || order > 20 {
        return Err(invalid("invalid local derivative request"));
    }
    let mut center = 0;
    for (i, x) in r.iter().enumerate() {
        if (x - at).abs() < (r[center] - at).abs() {
            center = i;
        }
    }
    let low = center.saturating_sub(window);
    let high = (center + window + 1).min(r.len());
    let count = high - low;
    if count <= degree {
        return Err(invalid(
            "the local polynomial fit needs more nodes than its degree",
        ));
    }
    let mut matrix = DMatrix::<f64>::zeros(count, degree + 1);
    for i in 0..count {
        let x = r[low + i] - at;
        matrix[(i, 0)] = 1.;
        for j in 1..=degree {
            matrix[(i, j)] = matrix[(i, j - 1)] * x;
        }
    }
    let scale = matrix.column_iter().map(|c| c.norm()).collect::<Vec<_>>();
    for (j, s) in scale.iter().enumerate() {
        matrix.column_mut(j).unscale_mut(*s);
    }
    let svd = matrix.svd(true, true);
    let cutoff = count as f64 * f64::EPSILON * svd.singular_values.max();
    let target = DVector::from_column_slice(&values[low..high]);
    let solution = svd.solve(&target, cutoff).map_err(invalid)?;
    let mut factorial = 1.;
    Ok((0..=order)
        .map(|k| {
            if k > 0 {
                factorial *= k as f64;
            }
            if k <= degree {
                solution[k] / scale[k] * factorial
            } else {
                0.
            }
        })
        .collect())
}

/// `points` nodes `i r_max / (points + 1)`, `i = 1..=points`: a uniform grid that excludes both
/// the origin and `r_max`.
pub fn uniform_grid(points: usize, r_max: f64) -> Vec<f64> {
    let step = r_max / (points as f64 + 1.0);
    (1..=points).map(|i| i as f64 * step).collect()
}

/// `v_i r_i^2 dr_i` with the trapezoid weights `dr_i` of the radial grid `r` (half intervals at
/// the ends): the integrand of a radial transform.
pub fn trapezoid_r2_weights(r: &[f64], values: &[f64]) -> Result<Vec<f64>> {
    let nr = r.len();
    if values.len() != nr || nr < 2 {
        return Err(crate::Error::Invalid(
            "r and values must have matching length >= 2".into(),
        ));
    }
    Ok((0..nr)
        .map(|i| {
            let dr = if i == 0 {
                0.5 * (r[1] - r[0])
            } else if i == nr - 1 {
                0.5 * (r[nr - 1] - r[nr - 2])
            } else {
                0.5 * (r[i + 1] - r[i - 1])
            };
            values[i] * r[i] * r[i] * dr
        })
        .collect())
}
