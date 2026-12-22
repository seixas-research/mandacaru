//! The angular quadrature (the stored Lebedev rules, whose weights sum to `4 pi`) and the real spherical harmonics.
use crate::invalid;
use mandacaru_math::{Real, Result};
use std::f64::consts::PI;

/// A rule on the unit sphere: directions and weights that sum to `4 pi`.
pub struct Sphere {
    pub direction: Vec<[f64; 3]>,
    pub weight: Vec<f64>,
}

impl Sphere {
    /// The rule exact to at least `degree` (17, 23, 29 or 47 are kept).
    pub fn new(degree: usize) -> Result<Self> {
        let (direction, weight) = mandacaru_paw::lebedev::sphere_rule(degree)
            .ok_or_else(|| invalid("no angular rule of that degree (at most 47)"))?;
        Ok(Self { direction, weight })
    }
}

/// The number of real harmonics up to `lmax`.
pub fn count(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 1)
}

/// The orthonormal real harmonics `Y_lm(u)` of a unit vector, `l = 0..=lmax`, in the order
/// `l^2 + l + m` (`m` from `-l` to `l`; `m < 0` the sine-like). `out` has `count(lmax)` entries.
pub fn harmonics<R: Real>(lmax: usize, u: [R; 3], out: &mut [R]) {
    let [x, y, z] = u;
    // (x + i y)^m as (cos-like, sin-like) of the unit vector (the sin^m is inside).
    let (mut cm, mut sm) = (R::ONE, R::ZERO);
    let mut double_factorial = 1.0f64;
    let mut q = [R::ZERO; 32];
    for m in 0..=lmax {
        if m > 0 {
            let next = (cm * x - sm * y, sm * x + cm * y);
            (cm, sm) = next;
            double_factorial *= (2 * m - 1) as f64;
        }
        // Q_l^m: the associated Legendre function without sin^m (and without its sign).
        q[m] = R::constant(double_factorial);
        if m < lmax {
            q[m + 1] = R::constant((2 * m + 1) as f64) * z * q[m];
        }
        for l in m + 2..=lmax {
            q[l] = (R::constant((2 * l - 1) as f64) * z * q[l - 1]
                - R::constant((l + m - 1) as f64) * q[l - 2])
                / R::constant((l - m) as f64);
        }
        for l in m..=lmax {
            let mut ratio = 1.0f64;
            for k in l - m + 1..=l + m {
                ratio /= k as f64;
            }
            let norm = ((2 * l + 1) as f64 / (4. * PI) * ratio).sqrt();
            let index = l * l + l;
            if m == 0 {
                out[index] = R::constant(norm) * q[l];
            } else {
                let scale = R::constant(norm * std::f64::consts::SQRT_2) * q[l];
                out[index + m] = scale * cm;
                out[index - m] = scale * sm;
            }
        }
    }
}

/// The real harmonics of a unit vector and their gradients on the sphere (the tangential
/// gradient with respect to the Cartesian position of the unit vector, `grad Y` of
/// `Y(x / |x|)` at `|x| = 1`): `value` has `count(lmax)` entries, `gradient[k]` the same.
pub fn harmonics_with_gradient<R: Real>(
    lmax: usize,
    u: [R; 3],
    value: &mut [R],
    gradient: &mut [Vec<R>; 3],
) {
    let [x, y, z] = u;
    let n = count(lmax);
    let mut raw = vec![[R::ZERO; 3]; n];
    let (mut cm, mut sm) = (R::ONE, R::ZERO);
    let (mut cm1, mut sm1) = (R::ZERO, R::ZERO);
    let mut double_factorial = 1.0f64;
    let mut q = [R::ZERO; 32];
    let mut dq = [R::ZERO; 32];
    for m in 0..=lmax {
        if m > 0 {
            cm1 = cm;
            sm1 = sm;
            let next = (cm * x - sm * y, sm * x + cm * y);
            (cm, sm) = next;
            double_factorial *= (2 * m - 1) as f64;
        }
        let mf = R::constant(m as f64);
        // d cm / d(x, y) and d sm / d(x, y).
        let dc = [mf * cm1, -(mf * sm1)];
        let ds = [mf * sm1, mf * cm1];
        q[m] = R::constant(double_factorial);
        dq[m] = R::ZERO;
        if m < lmax {
            q[m + 1] = R::constant((2 * m + 1) as f64) * z * q[m];
            dq[m + 1] = R::constant((2 * m + 1) as f64) * q[m];
        }
        for l in m + 2..=lmax {
            let a = R::constant((2 * l - 1) as f64);
            let b = R::constant((l + m - 1) as f64);
            let c = R::constant((l - m) as f64);
            q[l] = (a * z * q[l - 1] - b * q[l - 2]) / c;
            dq[l] = (a * (q[l - 1] + z * dq[l - 1]) - b * dq[l - 2]) / c;
        }
        for l in m..=lmax {
            let mut ratio = 1.0f64;
            for k in l - m + 1..=l + m {
                ratio /= k as f64;
            }
            let norm = ((2 * l + 1) as f64 / (4. * PI) * ratio).sqrt();
            let index = l * l + l;
            if m == 0 {
                value[index] = R::constant(norm) * q[l];
                raw[index] = [R::ZERO, R::ZERO, R::constant(norm) * dq[l]];
            } else {
                let scale = R::constant(norm * std::f64::consts::SQRT_2);
                value[index + m] = scale * q[l] * cm;
                value[index - m] = scale * q[l] * sm;
                raw[index + m] = [
                    scale * q[l] * dc[0],
                    scale * q[l] * dc[1],
                    scale * dq[l] * cm,
                ];
                raw[index - m] = [
                    scale * q[l] * ds[0],
                    scale * q[l] * ds[1],
                    scale * dq[l] * sm,
                ];
            }
        }
    }
    for (i, g) in raw.iter().enumerate() {
        let radial = g[0] * x + g[1] * y + g[2] * z;
        gradient[0][i] = g[0] - radial * x;
        gradient[1][i] = g[1] - radial * y;
        gradient[2][i] = g[2] - radial * z;
    }
}
