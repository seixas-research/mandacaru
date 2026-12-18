//! The generic spherical Bessel function (`mandacaru_math::special::spherical_bessel`) against
//! the kernel it mirrors at float64 (bit for bit) and at float32 (to float32 rounding).
use mandacaru_kernels::two_center::spherical_bessel as kernel;
use mandacaru_math::special::spherical_bessel;

#[test]
fn the_generic_bessel_is_the_kernel_at_float64_and_follows_it_at_float32() {
    let mut worst = 0f64;
    for l in 0..=8 {
        for k in 0..400 {
            let x = -3. + 0.05 * k as f64 + 1e-3 * l as f64;
            let (wide, exact) = (spherical_bessel(l, x), kernel(l, x));
            assert_eq!(wide.to_bits(), exact.to_bits(), "l = {l}, x = {x}");
            let narrow = spherical_bessel(l, x as f32) as f64;
            worst = worst.max((narrow - exact).abs());
        }
    }
    eprintln!("float32 spherical Bessel off by {worst:.2e} at most (values of order 0.1 to 1)");
    assert!(worst < 1e-3, "float32 off by {worst:e}");
}
