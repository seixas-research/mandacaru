//! The long reductions of a state (`amplitude::norm_squared`, `inner`, and their row listings):
//! float64 keeps the plain running sum it always had, bit for bit; float32 adds in a balanced
//! tree, so 2^20 amplitudes keep their digits, and a listing of the nonzero rows gives the bits of
//! the whole vector's sum.
use mandacaru_algebra::amplitude::{inner, inner_rows, norm_squared, norm_squared_rows};
use num_complex::Complex;

fn random_state(n: usize, seed: u64) -> Vec<Complex<f64>> {
    let mut state = seed;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let raw: Vec<Complex<f64>> = (0..n).map(|_| Complex::new(next(), next())).collect();
    let scale = 1. / raw.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    raw.iter().map(|c| c * scale).collect()
}

fn narrow(state: &[Complex<f64>]) -> Vec<Complex<f32>> {
    state
        .iter()
        .map(|c| Complex::new(c.re as f32, c.im as f32))
        .collect()
}

#[test]
fn the_float64_reductions_are_the_plain_running_sums() {
    let a = random_state(1 << 16, 3);
    let b = random_state(1 << 16, 5);
    let plain_norm = a
        .iter()
        .map(|c| c.norm_sqr())
        .fold(-0f64, |sum, term| sum + term);
    assert_eq!(norm_squared(&a).to_bits(), plain_norm.to_bits());
    let plain_inner = a
        .iter()
        .zip(&b)
        .map(|(x, y)| x.conj() * *y)
        .fold(Complex::<f64>::default(), |sum, term| sum + term);
    let got = inner(&a, &b);
    assert_eq!(got.re.to_bits(), plain_inner.re.to_bits());
    assert_eq!(got.im.to_bits(), plain_inner.im.to_bits());
}

#[test]
fn a_twenty_qubit_float32_norm_and_overlap_keep_their_digits() {
    let a = narrow(&random_state(1 << 20, 7));
    let b = narrow(&random_state(1 << 20, 11));
    let wide = |v: &[Complex<f32>]| -> Vec<Complex<f64>> {
        v.iter()
            .map(|c| Complex::new(f64::from(c.re), f64::from(c.im)))
            .collect()
    };
    let (wa, wb) = (wide(&a), wide(&b));
    let exact_norm = norm_squared(&wa);
    let relative = (f64::from(norm_squared(&a)) - exact_norm).abs() / exact_norm;
    assert!(relative < 2e-7, "norm: {relative:e}");
    let exact = inner(&wa, &wb);
    let got = inner(&a, &b);
    let miss = ((f64::from(got.re) - exact.re).powi(2) + (f64::from(got.im) - exact.im).powi(2))
        .sqrt()
        / exact.norm();
    assert!(miss < 5e-6, "overlap: {miss:e}");
}

#[test]
fn a_float32_sum_does_not_change_when_zero_rows_are_appended() {
    let a = narrow(&random_state(70_000, 17));
    let b = narrow(&random_state(70_000, 19));
    let (mut long_a, mut long_b) = (a.clone(), b.clone());
    long_a.resize(1 << 18, Complex::default());
    long_b.resize(1 << 18, Complex::default());
    let (short, long) = (inner(&a, &b), inner(&long_a, &long_b));
    assert_eq!(short.re.to_bits(), long.re.to_bits());
    assert_eq!(short.im.to_bits(), long.im.to_bits());
    assert_eq!(norm_squared(&a).to_bits(), norm_squared(&long_a).to_bits());
}

#[test]
fn a_float32_listing_of_rows_gives_the_bits_of_the_whole_sum() {
    let a = narrow(&random_state(1 << 20, 13));
    let rows: Vec<usize> = (0..a.len()).filter(|k| k % 977 == 3).collect();
    let mut sparse = vec![Complex::<f32>::default(); a.len()];
    for &k in &rows {
        sparse[k] = a[k];
    }
    let dense = inner(&a, &sparse);
    let listed = inner_rows(&a, &sparse, &rows);
    assert_eq!(dense.re.to_bits(), listed.re.to_bits());
    assert_eq!(dense.im.to_bits(), listed.im.to_bits());
    assert_eq!(
        norm_squared(&sparse).to_bits(),
        norm_squared_rows(&sparse, &rows).to_bits()
    );
}
