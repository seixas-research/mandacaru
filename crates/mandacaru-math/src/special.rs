//! Regularized incomplete gamma function and its inverse.
use super::{invalid, roots::brent};
use crate::Result;

const EPS: f64 = 1e-16;
const TINY: f64 = 1e-300;
const ITERATIONS: usize = 10_000;

/// `ln(x^a e^-x / Gamma(a))`, the logarithm of the prefactor of both expansions.
fn log_prefactor(a: f64, x: f64) -> f64 {
    a * x.ln() - x - libm::lgamma(a)
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`
/// for `a > 0`, `x >= 0`: the series for `P` below `a + 1`, the continued
/// fraction (modified Lentz) above it, so a small tail keeps its relative accuracy.
pub fn gamma_q(a: f64, x: f64) -> Result<f64> {
    if !(a.is_finite() && a > 0. && x.is_finite() && x >= 0.) {
        return Err(invalid(
            "the incomplete gamma function needs a > 0 and x >= 0",
        ));
    }
    if x == 0. {
        return Ok(1.);
    }
    if x < a + 1. {
        let mut term = 1. / a;
        let mut sum = term;
        let mut ap = a;
        for _ in 0..ITERATIONS {
            ap += 1.;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * EPS {
                return Ok(1. - sum * log_prefactor(a, x).exp());
            }
        }
    } else {
        let mut b = x + 1. - a;
        let mut c = 1. / TINY;
        let mut d = 1. / b;
        let mut h = d;
        for i in 1..ITERATIONS {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1. / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.).abs() < EPS {
                return Ok(log_prefactor(a, x).exp() * h);
            }
        }
    }
    Err(invalid("the incomplete gamma expansion did not converge"))
}

/// The `x` with `Q(a, x) = y`, for `a > 0` and `0 < y < 1`: bracketed by doubling,
/// refined by Brent's method on `ln Q - ln y` and polished by two Newton steps.
pub fn gamma_q_inverse(a: f64, y: f64) -> Result<f64> {
    if !(a.is_finite() && a > 0. && y.is_finite() && y > 0. && y < 1.) {
        return Err(invalid(
            "the inverse incomplete gamma needs a > 0 and 0 < y < 1",
        ));
    }
    let target = y.ln();
    let mut high = a + 1.;
    for _ in 0..2048 {
        if gamma_q(a, high)?.ln() < target {
            break;
        }
        high *= 2.;
    }
    let mut x = brent(
        |x| Ok(gamma_q(a, x)?.ln() - target),
        0.,
        high,
        0.,
        4. * f64::EPSILON,
        200,
    )?;
    for _ in 0..2 {
        let density = log_prefactor(a, x).exp() / x;
        if density > 0. && density.is_finite() {
            x += (gamma_q(a, x)? - y) / density;
        }
    }
    Ok(x)
}

/// The spherical Bessel function `j_l(x)` in the scalar of the call: the power series for small
/// `x`, the upward recurrence from `j_0` and `j_1` beyond it. At `f64` this is the routine of
/// `mandacaru_kernels::two_center::spherical_bessel` (series below 8, `1e-16` relative stop),
/// operation for operation. The series of a float32 call stops at its own rounding and gives way
/// to the recurrence at `max(4, l + 1)`: past it the terms of the series, which reach `e^x`,
/// would leave float32 a rounding of `e^x` epsilons, while the recurrence is stable for `x > l`.
pub fn spherical_bessel<R: crate::Real>(l: i32, x: R) -> R {
    let (zero, one) = (R::ZERO, R::ONE);
    if x == zero {
        return if l == 0 { one } else { zero };
    }
    let abs_x = if x < zero { -x } else { x };
    let sign = if x < zero && (l % 2 != 0) { -one } else { one };
    let (switch, stop) = if R::PRECISION == crate::storage::Precision::Float64 {
        (R::constant(8.), R::constant(1e-16))
    } else {
        (R::constant(4.0_f64.max(l as f64 + 1.)), R::EPS)
    };
    let val = if abs_x < switch {
        let mut term = abs_x.powi(l);
        for i in 1..=l {
            term /= R::constant((2 * i + 1) as f64);
        }
        let mut total = term;
        let x2 = abs_x * abs_x;
        let mut denom = R::constant((2 * l + 3) as f64);
        let mut k = 1;
        while k < 60 {
            term = -term * x2 / (R::constant(2.) * R::constant(k as f64) * denom);
            denom += R::constant(2.);
            total += term;
            let (size, scale) = (
                if term < zero { -term } else { term },
                if total < zero { -total } else { total },
            );
            if size < stop * scale {
                break;
            }
            k += 1;
        }
        total
    } else {
        let inv_x = one / abs_x;
        let j0 = abs_x.sin() * inv_x;
        if l == 0 {
            j0
        } else {
            let j1 = j0 * inv_x - abs_x.cos() * inv_x;
            if l == 1 {
                j1
            } else {
                let mut jp = j0;
                let mut jc = j1;
                for k in 1..l {
                    let jn = (R::constant((2 * k + 1) as f64) * inv_x) * jc - jp;
                    jp = jc;
                    jc = jn;
                }
                jc
            }
        }
    };
    sign * val
}
