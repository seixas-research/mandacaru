//! The not-a-knot cubic and the Simpson rule in the scalar of their tables (`f32` or `f64`: one
//! implementation, `mandacaru_math::spline`).
use mandacaru_math::{
    spline::{simpson, simpson_weights, Cubic},
    Context,
};

fn table(n: usize) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (1..=n)
        .map(|k| 0.01 * k as f64 + 1e-5 * (k * k) as f64)
        .collect();
    let y: Vec<f64> = x.iter().map(|v| (1.3 * v).sin() + 0.2 * v * v).collect();
    (x, y)
}

#[test]
fn a_float32_cubic_follows_the_float64_one_in_value_and_slope() {
    let ctx = Context::new(Some(1), 1 << 28).unwrap();
    let (x, y) = table(300);
    let wide = Cubic::new(
        &ctx,
        ctx.copy_slice(&x).unwrap(),
        ctx.copy_slice(&y).unwrap(),
    )
    .unwrap();
    let (xn, yn): (Vec<f32>, Vec<f32>) = (
        x.iter().map(|&v| v as f32).collect(),
        y.iter().map(|&v| v as f32).collect(),
    );
    let narrow = Cubic::new(
        &ctx,
        ctx.copy_slice(&xn).unwrap(),
        ctx.copy_slice(&yn).unwrap(),
    )
    .unwrap();
    for at in [0.0123_f64, 0.5, 1.7, 2.9] {
        let (v, s) = wide.value_slope(at);
        let (vn, sn) = narrow.value_slope(at as f32);
        assert!((v - vn as f64).abs() < 1e-5, "value at {at}: {v} vs {vn}");
        assert!((s - sn as f64).abs() < 5e-3, "slope at {at}: {s} vs {sn}");
    }
}

#[test]
fn a_float32_simpson_rule_follows_the_float64_one() {
    let (x, y) = table(600);
    let wide = simpson(&x, &y).unwrap();
    let (xn, yn): (Vec<f32>, Vec<f32>) = (
        x.iter().map(|&v| v as f32).collect(),
        y.iter().map(|&v| v as f32).collect(),
    );
    let narrow = simpson(&xn, &yn).unwrap();
    assert!(
        (wide - narrow as f64).abs() < 1e-5 * wide.abs(),
        "{wide} vs {narrow}"
    );
    let weights: Vec<f32> = simpson_weights(&xn).unwrap();
    let sum: f32 = weights.iter().sum();
    assert!((sum as f64 - (x[599] - x[0])).abs() < 1e-5);
}
