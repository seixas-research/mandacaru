use mandacaru_math::{angular, radial::gauss_legendre};
use std::f64::consts::PI;

#[test]
fn cartesian_harmonics_match_polar_values_and_exact_shell_normalization() {
    for l in 0..=8 {
        for m in -(l as i32)..=l as i32 {
            let mut norm = 0.;
            for (z, w) in gauss_legendre(20).unwrap() {
                let theta = z.acos();
                for k in 0..40 {
                    let phi = 2. * PI * k as f64 / 40.;
                    let point = [theta.sin() * phi.cos(), theta.sin() * phi.sin(), z];
                    let polar = angular::real(l, m, theta, phi);
                    for scale in [1e-8, 1., 10.] {
                        let cartesian = angular::cartesian(l, m, point.map(|v| v * scale));
                        assert!(
                            (polar - cartesian).abs() < 3e-14,
                            "l={l}, m={m}: {polar} vs {cartesian}"
                        );
                    }
                    let value = angular::cartesian(l, m, point);
                    norm += w * (2. * PI / 40.) * value * value;
                }
            }
            assert!((norm - 1.).abs() < 2e-13, "l={l}, m={m}, norm {norm}");
        }
    }
}

#[test]
fn float32_harmonics_gradients_and_quadrature_follow_float64() {
    // The harmonics, their tangential gradients and the Gauss-Legendre rule are one implementation
    // in the scalar of the call: float32 agrees with float64 to its rounding.
    use mandacaru_math::radial::gauss_legendre_in;
    let direction = [0.3_f64, -0.5, 0.8];
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    let wide = direction.map(|v| v / norm);
    let narrow = wide.map(|v| v as f32);
    for l in 0..=5 {
        for m in -(l as i32)..=l as i32 {
            let (a, b) = (
                angular::cartesian(l, m, wide),
                angular::cartesian(l, m, narrow),
            );
            assert!((a - b as f64).abs() < 2e-5, "l={l} m={m}: {a} vs {b}");
            let (ga, gb) = (
                angular::cartesian_gradient(l, m, wide),
                angular::cartesian_gradient(l, m, narrow),
            );
            for axis in 0..3 {
                assert!((ga[axis] - gb[axis] as f64).abs() < 1e-3, "l={l} m={m}");
            }
            let (ca, cb) = (angular::complex(l, m, wide), angular::complex(l, m, narrow));
            assert!(
                (ca.re - cb.re as f64).hypot(ca.im - cb.im as f64) < 2e-5,
                "l={l} m={m}"
            );
        }
    }
    // The polar form follows in either scalar.
    let (theta, phi) = (0.7_f64, -1.9_f64);
    for l in 0..=5 {
        for m in -(l as i32)..=l as i32 {
            let (a, b) = (
                angular::real(l, m, theta, phi),
                angular::real(l, m, theta as f32, phi as f32),
            );
            assert!((a - b as f64).abs() < 2e-5, "real l={l} m={m}: {a} vs {b}");
        }
    }
    let rule = gauss_legendre_in::<f32>(24).unwrap();
    let wide_rule = gauss_legendre(24).unwrap();
    let total: f32 = rule.iter().map(|(_, w)| *w).sum();
    assert!((total - 2.).abs() < 1e-5, "weights sum to {total}");
    for ((x, w), (xw, ww)) in rule.iter().zip(&wide_rule) {
        assert!((*x as f64 - xw).abs() < 1e-6 && (*w as f64 - ww).abs() < 1e-6);
    }
}

#[test]
fn float32_gaunt_coefficients_stay_in_range_and_follow_float64() {
    // The float64 Racah sum forms factorials up to 33! and a product of six of them: far beyond
    // `f32` (3.4e38) for the shells up to l = 16. Float32 multiplies the same integers as a ratio
    // kept near one, so every coefficient is finite; its largest difference from the float64 one
    // over every allowed (l, a, b, m, x) is printed and bounded.
    let (mut worst, mut count, mut scale) = (0f64, 0usize, 0f64);
    let mut at = ([0; 3], [0; 3]);
    for l in 0..=16usize {
        for a in 0..=8usize {
            for b in 0..=8usize {
                if (l + a + b) % 2 != 0 || l > a + b || l < a.abs_diff(b) {
                    continue;
                }
                for m in -(l as i32)..=l as i32 {
                    for x in -(a as i32)..=a as i32 {
                        let y = m + x;
                        if y.unsigned_abs() as usize > b {
                            continue;
                        }
                        let wide: f64 = angular::gaunt([l, a, b], [m, x, y]).unwrap();
                        let narrow: f32 = angular::gaunt([l, a, b], [m, x, y]).unwrap();
                        assert!(narrow.is_finite(), "{l} {a} {b} {m} {x}: {narrow}");
                        let off = (f64::from(narrow) - wide).abs();
                        scale = scale.max(wide.abs());
                        count += 1;
                        if off > worst {
                            (worst, at) = (off, ([l, a, b], [m, x, y]));
                        }
                    }
                }
            }
        }
    }
    println!(
        "float32 Gaunt: {count} coefficients, largest |value| {scale:.4}, largest difference \
         from float64 {worst:.2e} at {at:?}"
    );
    assert!(worst < 5e-5, "{worst:.2e} at {at:?}");
    // The float64 value is the one it always was: the closed form of two exact cases.
    let zero: f64 = angular::gaunt([0, 0, 0], [0, 0, 0]).unwrap();
    assert!((zero - 1. / (4. * PI).sqrt()).abs() < 1e-15);
}
