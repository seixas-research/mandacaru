//! Spherical harmonics of a point given by its Cartesian offset from a center: the polar angles,
//! the orthonormal harmonic (real `S_lm` or complex `Y_l^m`, the standard stable recurrence of the
//! fully normalized associated Legendre functions) and its analytic gradient. The radial
//! orbitals of `basis::sampling` and the angular bindings of the interface share these.
use num_complex::Complex64;
use std::f64::consts::PI;

/// Offsets closer than this to a function's center are moved out to it along z: the gradient of
/// `R(r) Y_lm` is a smooth Cartesian function there, but its direction-dependent pieces are 0/0.
pub const NODE_OFFSET: f64 = 1e-12;
/// Regularizes `1/r` and the polar angle at the nucleus.
pub const R_EPS: f64 = 1e-15;

/// `(r, theta, phi)` of the offset `(x, y, z)`: `r` is the true radius (used to mask a hard
/// cutoff); the angles use a floored radius so they stay finite at the origin.
pub fn polar(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    let r = (x * x + y * y + z * z).sqrt();
    let r_safe = if r < R_EPS { R_EPS } else { r };
    let z_ratio = (z / r_safe).clamp(-1.0, 1.0);
    (r, z_ratio.acos(), y.atan2(x))
}

/// `(real value, complex value)` of the harmonic of degree `l` and order `m` at the angles
/// `(theta, phi)`: the real one fills the first entry for `real`, the complex one the second.
pub fn harmonic(l: usize, m: i32, theta: f64, phi: f64, real: bool) -> (f64, Complex64) {
    let order = m.unsigned_abs() as usize;
    if order > l {
        return (0.0, Complex64::default());
    }
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let mut legendre = 1.0 / (4.0 * PI).sqrt();
    for k in 1..=order {
        legendre *= -((2 * k + 1) as f64 / (2 * k) as f64).sqrt() * sin_t;
    }
    if l > order {
        let mut previous = legendre;
        legendre *= ((2 * order + 3) as f64).sqrt() * cos_t;
        for degree in order + 2..=l {
            let d = degree as f64;
            let o = order as f64;
            let a = ((4.0 * d * d - 1.0) / (d * d - o * o)).sqrt();
            let b = (((d - 1.0).powi(2) - o * o) / (4.0 * (d - 1.0).powi(2) - 1.0)).sqrt();
            let next = a * (cos_t * legendre - b * previous);
            previous = legendre;
            legendre = next;
        }
    }
    if real {
        let val = if m == 0 {
            legendre
        } else {
            let trig = if m > 0 {
                (order as f64 * phi).cos()
            } else {
                (order as f64 * phi).sin()
            };
            let sign = if order % 2 == 0 { 1.0 } else { -1.0 };
            2.0_f64.sqrt() * sign * legendre * trig
        };
        (val, Complex64::default())
    } else {
        let exp_term = Complex64::from_polar(1.0, order as f64 * phi);
        let mut value = exp_term * legendre;
        if m < 0 {
            let sign = if order % 2 == 0 { 1.0 } else { -1.0 };
            value = value.conj() * sign;
        }
        (0.0, value)
    }
}

/// `(real value, real gradient, complex value, complex gradient)` of the harmonic at the Cartesian
/// offset `(x, y, z)` (`r > 0`), written as `Q_lm(z/r) ((x + iy)/r)^m`, a form smooth in Cartesian
/// coordinates, so there is no pole on the z axis.
pub fn harmonic_gradient(
    l: usize,
    m: i32,
    x: f64,
    y: f64,
    z: f64,
    real: bool,
) -> (f64, [f64; 3], Complex64, [Complex64; 3]) {
    let order = m.unsigned_abs() as usize;
    let r = (x * x + y * y + z * z).sqrt();
    let u = z / r;
    let w = Complex64::new(x / r, y / r);

    let mut q0 = 1.0 / (4.0 * PI).sqrt();
    for k in 1..=order {
        q0 *= -((2 * k + 1) as f64 / (2 * k) as f64).sqrt();
    }
    let d0 = 0.0;
    let (q, dq) = if l == order {
        (q0, d0)
    } else {
        let mut q0_cur = q0;
        let mut d0_cur = d0;
        let mut q1 = ((2 * order + 3) as f64).sqrt() * u * q0;
        let mut d1 = ((2 * order + 3) as f64).sqrt() * q0;
        for degree in order + 2..=l {
            let d = degree as f64;
            let o = order as f64;
            let a = ((4.0 * d * d - 1.0) / (d * d - o * o)).sqrt();
            let b = (((d - 1.0).powi(2) - o * o) / (4.0 * (d - 1.0).powi(2) - 1.0)).sqrt();
            let next_q = a * (u * q1 - b * q0_cur);
            let next_d = a * (q1 + u * d1 - b * d0_cur);
            q0_cur = q1;
            d0_cur = d1;
            q1 = next_q;
            d1 = next_d;
        }
        (q1, d1)
    };

    let wm = w.powu(order as u32);
    let wm1 = if order > 0 {
        w.powu((order - 1) as u32)
    } else {
        Complex64::default()
    };
    let mut value = wm * q;

    let coords = [x, y, z];
    let e_axes = [
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(0.0, 0.0),
    ];
    let mut grad = [Complex64::default(); 3];
    for axis in 0..3 {
        let xa = coords[axis];
        let du = ((if axis == 2 { 1.0 } else { 0.0 }) - u * xa / r) / r;
        let dw = (e_axes[axis] - w * (xa / r)) / r;
        grad[axis] = wm * (dq * du) + (wm1 * dw) * (q * order as f64);
    }

    if real {
        let sign = if order % 2 == 0 { 1.0 } else { -1.0 };
        let scale = 2.0_f64.sqrt() * sign;
        if m == 0 {
            (
                value.re,
                [grad[0].re, grad[1].re, grad[2].re],
                Complex64::default(),
                [Complex64::default(); 3],
            )
        } else if m > 0 {
            (
                scale * value.re,
                [scale * grad[0].re, scale * grad[1].re, scale * grad[2].re],
                Complex64::default(),
                [Complex64::default(); 3],
            )
        } else {
            (
                scale * value.im,
                [scale * grad[0].im, scale * grad[1].im, scale * grad[2].im],
                Complex64::default(),
                [Complex64::default(); 3],
            )
        }
    } else {
        if m < 0 {
            let sign = if order % 2 == 0 { 1.0 } else { -1.0 };
            value = value.conj() * sign;
            for g in grad.iter_mut() {
                *g = g.conj() * sign;
            }
        }
        (0.0, [0.0; 3], value, grad)
    }
}

/// The harmonic of degree `l` and order `m` at every `(theta, phi)`: real `S_lm` or complex
/// `Y_l^m` values, one per point.
pub enum Samples {
    Real(Vec<f64>),
    Complex(Vec<Complex64>),
}

/// [`harmonic`] at every point of `theta` and `phi` (equal lengths).
pub fn harmonic_samples(
    l: usize,
    m: i32,
    theta: &[f64],
    phi: &[f64],
    real: bool,
) -> crate::Result<Samples> {
    if theta.len() != phi.len() {
        return Err(crate::Error::Invalid(
            "theta and phi must have the same length".into(),
        ));
    }
    let points = theta.iter().zip(phi);
    Ok(if real {
        Samples::Real(
            points
                .map(|(t, p)| harmonic(l, m, *t, *p, true).0)
                .collect(),
        )
    } else {
        Samples::Complex(
            points
                .map(|(t, p)| harmonic(l, m, *t, *p, false).1)
                .collect(),
        )
    })
}

/// Values and Cartesian gradients of the harmonic at every offset `(x, y, z)`.
pub enum GradientSamples {
    Real(Vec<f64>, [Vec<f64>; 3]),
    Complex(Vec<Complex64>, [Vec<Complex64>; 3]),
}

/// [`harmonic_gradient`] at every offset of `x`, `y` and `z` (equal lengths).
pub fn harmonic_gradient_samples(
    l: usize,
    m: i32,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    real: bool,
) -> crate::Result<GradientSamples> {
    let n = x.len();
    if y.len() != n || z.len() != n {
        return Err(crate::Error::Invalid(
            "x, y, z must have the same length".into(),
        ));
    }
    if real {
        let (mut values, mut gradient) = (Vec::with_capacity(n), [vec![], vec![], vec![]]);
        for i in 0..n {
            let (v, g, _, _) = harmonic_gradient(l, m, x[i], y[i], z[i], true);
            values.push(v);
            for a in 0..3 {
                gradient[a].push(g[a]);
            }
        }
        Ok(GradientSamples::Real(values, gradient))
    } else {
        let (mut values, mut gradient) = (Vec::with_capacity(n), [vec![], vec![], vec![]]);
        for i in 0..n {
            let (_, _, v, g) = harmonic_gradient(l, m, x[i], y[i], z[i], false);
            values.push(v);
            for a in 0..3 {
                gradient[a].push(g[a]);
            }
        }
        Ok(GradientSamples::Complex(values, gradient))
    }
}

/// The unitary `U` (`(2l + 1)^2`, row-major, rows and columns `m = -l..=l`) of the real
/// harmonics in terms of the complex ones: `S_lm = sum_m' U_{m m'} Y_l^{m'}`, Condon-Shortley
/// phases.
pub fn real_transform(l: usize) -> Vec<Complex64> {
    let dim = 2 * l + 1;
    let mut u = vec![Complex64::default(); dim * dim];
    let l_i = l as i32;
    u[l * dim + l] = Complex64::new(1.0, 0.0);
    let root = 1.0 / 2.0_f64.sqrt();
    for m in 1..=l as i32 {
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        let row_p = (l_i + m) as usize;
        let row_m = (l_i - m) as usize;
        let col_p = (l_i + m) as usize;
        let col_m = (l_i - m) as usize;
        u[row_p * dim + col_p] = Complex64::new(sign * root, 0.0);
        u[row_p * dim + col_m] = Complex64::new(root, 0.0);
        u[row_m * dim + col_m] = Complex64::new(0.0, root);
        u[row_m * dim + col_p] = Complex64::new(0.0, -sign * root);
    }
    u
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radial::gauss_legendre;

    /// Pseudo-random angles over the sphere, with the poles and the equator first: the
    /// points where a naive recurrence loses digits.
    fn angles(count: usize) -> Vec<(f64, f64)> {
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = vec![(0., 0.3), (PI, -1.1), (1e-12, 2.0), (PI / 2., 0.7)];
        while out.len() < count {
            out.push((PI * next(), PI * (2. * next() - 1.)));
        }
        out
    }

    fn complex(l: usize, m: i32, theta: f64, phi: f64) -> Complex64 {
        harmonic(l, m, theta, phi, false).1
    }

    fn real(l: usize, m: i32, theta: f64, phi: f64) -> f64 {
        harmonic(l, m, theta, phi, true).0
    }

    /// The complex harmonics carry the Condon-Shortley phase: closed forms of the low orders,
    /// `Y_l^-m = (-1)^m conj(Y_l^m)` and Unsold's sum `sum_m |Y_l^m|^2 = (2l + 1) / 4 pi`.
    #[test]
    fn the_complex_harmonics_have_their_closed_forms_and_phases() {
        for (theta, phi) in angles(400) {
            let (s, c) = (theta.sin(), theta.cos());
            let e = |m: f64| Complex64::from_polar(1., m * phi);
            let closed = [
                (0, 0, Complex64::new(0.5 / PI.sqrt(), 0.)),
                (1, 0, Complex64::new((3. / (4. * PI)).sqrt() * c, 0.)),
                (1, 1, e(1.) * (-(3. / (8. * PI)).sqrt() * s)),
                (
                    2,
                    0,
                    Complex64::new((5. / (16. * PI)).sqrt() * (3. * c * c - 1.), 0.),
                ),
                (2, 1, e(1.) * (-(15. / (8. * PI)).sqrt() * s * c)),
                (2, 2, e(2.) * ((15. / (32. * PI)).sqrt() * s * s)),
            ];
            for (l, m, expected) in closed {
                let value = complex(l, m, theta, phi);
                assert!((value - expected).norm() < 1e-13, "Y_{l}^{m}: {value}");
            }
            for l in 0..=8usize {
                let mut unsold = 0.;
                for m in -(l as i32)..=l as i32 {
                    let value = complex(l, m, theta, phi);
                    unsold += value.norm_sqr();
                    let sign = if m % 2 == 0 { 1. } else { -1. };
                    let mirror = complex(l, -m, theta, phi).conj() * sign;
                    assert!((value - mirror).norm() < 1e-13, "l = {l}, m = {m}");
                }
                let expected = (2 * l + 1) as f64 / (4. * PI);
                assert!((unsold - expected).abs() < 1e-13 * expected, "l = {l}");
            }
        }
        // An order above the degree is zero, real or complex.
        assert_eq!(harmonic(1, 2, 0.3, 0.7, true).0, 0.);
        assert_eq!(complex(1, -2, 0.3, 0.7), Complex64::default());
    }

    /// Gauss-Legendre in `cos(theta)` times a uniform `phi` grid is exact for these products.
    #[test]
    fn the_harmonics_are_orthonormal() {
        let rule = gauss_legendre(24).unwrap();
        let labels = (0..4usize)
            .flat_map(|l| (-(l as i32)..=l as i32).map(move |m| (l, m)))
            .collect::<Vec<_>>();
        for is_real in [true, false] {
            let mut overlap = vec![Complex64::default(); labels.len() * labels.len()];
            for (x, w) in &rule {
                for k in 0..48 {
                    let (theta, phi) = (x.acos(), 2. * PI * k as f64 / 48.);
                    let weight = w * 2. * PI / 48.;
                    let values = labels
                        .iter()
                        .map(|(l, m)| {
                            if is_real {
                                Complex64::new(real(*l, *m, theta, phi), 0.)
                            } else {
                                complex(*l, *m, theta, phi)
                            }
                        })
                        .collect::<Vec<_>>();
                    for (i, a) in values.iter().enumerate() {
                        for (j, b) in values.iter().enumerate() {
                            overlap[i * labels.len() + j] += a.conj() * b * weight;
                        }
                    }
                }
            }
            for i in 0..labels.len() {
                for j in 0..labels.len() {
                    let expected = if i == j { 1. } else { 0. };
                    let value = overlap[i * labels.len() + j];
                    assert!(
                        (value - expected).norm() < 1e-12,
                        "real = {is_real}: {:?} {:?}: {value}",
                        labels[i],
                        labels[j]
                    );
                }
            }
        }
    }

    /// The real harmonics of a molecule are the complex ones transformed, `S = U Y`, shell by
    /// shell, with `U` unitary.
    #[test]
    fn the_real_harmonics_are_the_complex_ones_transformed() {
        let points = angles(2000);
        for l in 0..=8usize {
            let dim = 2 * l + 1;
            let u = real_transform(l);
            for i in 0..dim {
                for j in 0..dim {
                    let product: Complex64 = (0..dim)
                        .map(|k| u[i * dim + k] * u[j * dim + k].conj())
                        .sum();
                    let expected = if i == j { 1. } else { 0. };
                    assert!((product - expected).norm() < 1e-14, "l = {l}");
                }
            }
            for (theta, phi) in &points {
                let y = (0..dim)
                    .map(|k| complex(l, k as i32 - l as i32, *theta, *phi))
                    .collect::<Vec<_>>();
                for (row, m) in (-(l as i32)..=l as i32).enumerate() {
                    let rotated: Complex64 = (0..dim).map(|k| u[row * dim + k] * y[k]).sum();
                    let s = real(l, m, *theta, *phi);
                    assert!((rotated - s).norm() < 1e-13, "l = {l}, m = {m}");
                }
            }
        }
    }

    /// The real order is the Cartesian one: p is `(y, z, x)` and d is
    /// `(xy, yz, z^2, xz, x^2 - y^2)`, each positive along its own lobe.
    #[test]
    fn the_real_order_and_signs_are_the_cartesian_ones() {
        let at = |l: usize, m: i32, v: [f64; 3]| {
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            real(l, m, (v[2] / norm).acos(), v[1].atan2(v[0]))
        };
        let c1 = (3. / (4. * PI)).sqrt();
        assert!((at(1, -1, [0., 1., 0.]) - c1).abs() < 1e-14);
        assert!((at(1, 0, [0., 0., 1.]) - c1).abs() < 1e-14);
        assert!((at(1, 1, [1., 0., 0.]) - c1).abs() < 1e-14);
        assert!(at(2, -2, [1., 1., 0.]) > 0. && at(2, -1, [0., 1., 1.]) > 0.);
        assert!(at(2, 0, [0., 0., 1.]) > 0. && at(2, 1, [1., 0., 1.]) > 0.);
        assert!(at(2, 2, [1., 0., 0.]) > 0. && at(2, 2, [0., 1., 0.]) < 0.);
        assert!(at(2, -2, [1., -1., 0.]) < 0.);
    }

    /// The Cartesian gradient of a real harmonic is the transformed gradient of the complex ones.
    #[test]
    fn the_real_gradient_is_the_transformed_complex_one() {
        let mut state = 11u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            2. * ((state >> 11) as f64 / (1u64 << 53) as f64) - 1.
        };
        let points = (0..200)
            .map(|_| [next(), next(), next()])
            .collect::<Vec<_>>();
        for l in 0..5usize {
            let dim = 2 * l + 1;
            let u = real_transform(l);
            for p in &points {
                let complexes = (-(l as i32)..=l as i32)
                    .map(|m| {
                        let (_, _, v, g) = harmonic_gradient(l, m, p[0], p[1], p[2], false);
                        (v, g)
                    })
                    .collect::<Vec<_>>();
                for (row, m) in (-(l as i32)..=l as i32).enumerate() {
                    let (value, gradient, _, _) = harmonic_gradient(l, m, p[0], p[1], p[2], true);
                    let rotated: Complex64 =
                        (0..dim).map(|k| u[row * dim + k] * complexes[k].0).sum();
                    assert!((rotated - value).norm() < 1e-12, "l = {l}, m = {m}");
                    for axis in 0..3 {
                        let rotated: Complex64 = (0..dim)
                            .map(|k| u[row * dim + k] * complexes[k].1[axis])
                            .sum();
                        assert!(
                            (rotated - gradient[axis]).norm() < 1e-11,
                            "l = {l}, m = {m}, axis {axis}"
                        );
                    }
                }
            }
        }
    }
}
