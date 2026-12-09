//! The energy accumulator: at float64 it is `sum += term` in order, bit for bit; at float32 it is
//! the float32 rounding of the exact sum of the terms, where the plain running sum of the same
//! terms is off by many units of the result's rounding.
use mandacaru_math::{running_sum, Accumulator};

/// Terms of both signs with partial sums far above the result, as an energy over a grid has.
fn terms() -> Vec<f64> {
    (0..4096)
        .map(|k| {
            let big = 300.0 * ((k as f64) * 0.37).sin();
            big + 1e-3 * ((k as f64) * 1.9).cos()
        })
        .collect()
}

#[test]
fn the_float64_accumulator_is_the_plain_sum_bit_for_bit() {
    let terms = terms();
    let mut plain = 12.5_f64;
    let mut kept = Accumulator::new(12.5_f64);
    for &t in &terms {
        plain += t;
        kept.add(t);
    }
    assert_eq!(plain.to_bits(), kept.total().to_bits());
}

#[test]
fn the_float32_accumulator_rounds_the_exact_sum_once() {
    let terms: Vec<f32> = terms().iter().map(|&t| t as f32).collect();
    // The exact sum of the float32 terms, in float64 with a compensated reference.
    let exact: f64 = {
        let (mut sum, mut error) = (0.0_f64, 0.0_f64);
        for &t in &terms {
            let t = f64::from(t);
            let next = sum + t;
            error += if sum.abs() >= t.abs() {
                (sum - next) + t
            } else {
                (t - next) + sum
            };
            sum = next;
        }
        sum + error
    };
    let mut kept = Accumulator::new(0.0_f32);
    for &t in &terms {
        kept.add(t);
    }
    let kept = f64::from(kept.total());
    let plain = f64::from(running_sum(terms.iter().copied()));
    let unit = f64::from(f32::EPSILON) * exact.abs().max(1.0);
    let (kept_error, plain_error) = ((kept - exact).abs(), (plain - exact).abs());
    println!(
        "FLOAT32 accumulator: exact {exact:.6}, compensated error {kept_error:.3e} \
         ({:.2} units), plain running sum error {plain_error:.3e} ({:.2} units)",
        kept_error / unit,
        plain_error / unit
    );
    assert!(kept_error <= unit, "{kept_error:.3e} > {unit:.3e}");
    assert!(plain_error > 4.0 * kept_error.max(unit * 0.01));
}
