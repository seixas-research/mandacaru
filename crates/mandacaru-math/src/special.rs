//! Regularized incomplete gamma function and its inverse.
use super::{invalid, roots::brent_in};
use crate::{storage::Precision, Real, Result};
use nalgebra::ComplexField;

const ITERATIONS: usize = 10_000;

/// `ln Gamma(a)` of the scalar's own library routine.
fn ln_gamma<R: Real>(a: R) -> R {
    if R::PRECISION == Precision::Float64 {
        R::constant(libm::lgamma(a.report()))
    } else {
        // `a` is a float32 value, so both casts are exact.
        R::constant(f64::from(libm::lgammaf(a.report() as f32)))
    }
}

/// `ln(x^a e^-x / Gamma(a))`, the logarithm of the prefactor of both expansions.
fn log_prefactor<R: Real>(a: R, x: R) -> R {
    a * ComplexField::ln(x) - x - ln_gamma(a)
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`
/// for `a > 0`, `x >= 0`: the series for `P` below `a + 1`, the continued
/// fraction (modified Lentz) above it, so a small tail keeps its relative accuracy.
pub fn gamma_q(a: f64, x: f64) -> Result<f64> {
    gamma_q_in::<f64>(a, x)
}

/// [`gamma_q`] in the arithmetic of `R`.
pub fn gamma_q_in<R: Real>(a: R, x: R) -> Result<R> {
    if !(a.is_finite_value() && a > R::ZERO && x.is_finite_value() && x >= R::ZERO) {
        return Err(invalid(
            "the incomplete gamma function needs a > 0 and x >= 0",
        ));
    }
    if x == R::ZERO {
        return Ok(R::ONE);
    }
    // The expansions stop at the scalar's rounding and keep the Lentz denominators away from zero.
    let (eps, tiny) = if R::PRECISION == Precision::Float64 {
        (R::constant(1e-16), R::constant(1e-300))
    } else {
        (R::EPS, R::constant(1e-30))
    };
    let two = R::constant(2.);
    if x < a + R::ONE {
        let mut term = R::ONE / a;
        let mut sum = term;
        let mut ap = a;
        for _ in 0..ITERATIONS {
            ap += R::ONE;
            term *= x / ap;
            sum += term;
            if term.mag() < sum.mag() * eps {
                return Ok(R::ONE - sum * ComplexField::exp(log_prefactor(a, x)));
            }
        }
    } else {
        let mut b = x + R::ONE - a;
        let mut c = R::ONE / tiny;
        let mut d = R::ONE / b;
        let mut h = d;
        for i in 1..ITERATIONS {
            let i = R::constant(i as f64);
            let an = -i * (i - a);
            b += two;
            d = an * d + b;
            if d.mag() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.mag() < tiny {
                c = tiny;
            }
            d = R::ONE / d;
            let delta = d * c;
            h *= delta;
            if (delta - R::ONE).mag() < eps {
                return Ok(ComplexField::exp(log_prefactor(a, x)) * h);
            }
        }
    }
    Err(invalid("the incomplete gamma expansion did not converge"))
}

/// The `x` with `Q(a, x) = y`, for `a > 0` and `0 < y < 1`: bracketed by doubling,
/// refined by Brent's method on `ln Q - ln y` and polished by two Newton steps.
pub fn gamma_q_inverse(a: f64, y: f64) -> Result<f64> {
    gamma_q_inverse_in::<f64>(a, y)
}

/// [`gamma_q_inverse`] in the arithmetic of `R`.
pub fn gamma_q_inverse_in<R: Real>(a: R, y: R) -> Result<R> {
    if !(a.is_finite_value() && a > R::ZERO && y.is_finite_value() && y > R::ZERO && y < R::ONE) {
        return Err(invalid(
            "the inverse incomplete gamma needs a > 0 and 0 < y < 1",
        ));
    }
    let target = ComplexField::ln(y);
    let mut high = a + R::ONE;
    for _ in 0..2048 {
        if ComplexField::ln(gamma_q_in(a, high)?) < target {
            break;
        }
        high *= R::constant(2.);
    }
    let mut x = brent_in(
        |x| Ok(ComplexField::ln(gamma_q_in(a, x)?) - target),
        R::ZERO,
        high,
        R::ZERO,
        R::constant(4.) * <R as Real>::EPS,
        200,
    )?;
    for _ in 0..2 {
        let density = ComplexField::exp(log_prefactor(a, x)) / x;
        if density > R::ZERO && density.is_finite_value() {
            x += (gamma_q_in(a, x)? - y) / density;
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
