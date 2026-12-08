//! The overlap `sum_r conj(bra_r) (G ket)_r` of a float32 register of 2^20 amplitudes on the host
//! keeps its digits: it adds fixed blocks of `OVERLAP_BLOCK` rows and then the 256 block sums,
//! never one running sum over all the rows, so its error against the float64 overlap of the same
//! numbers stays at a few float32 epsilons of the result.
use mandacaru_algebra::{Basis, Operator};
use mandacaru_math::Context;
use num_complex::{Complex32, Complex64};

fn register(n: usize, seed: u64) -> Vec<Complex32> {
    let mut state = seed.max(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32) / (1u64 << 23) as f32 - 1.
    };
    let mut values: Vec<Complex32> = (0..1usize << n)
        .map(|_| Complex32::new(next(), next()))
        .collect();
    let norm = values.iter().map(|v| v.norm_sqr()).sum::<f32>().sqrt();
    for value in &mut values {
        *value /= norm;
    }
    values
}

/// An `X` on qubit zero (the flip mask) and `Z` strings on the others.
fn strings(n: usize) -> Vec<(String, f32)> {
    let label = |zs: &[usize]| {
        let mut letters = vec!['I'; n];
        letters[0] = 'X';
        for &q in zs {
            letters[q] = 'Z';
        }
        letters.into_iter().collect::<String>()
    };
    vec![
        (label(&[]), 0.31),
        (label(&[1]), -0.17),
        (label(&[2, 3]), 0.09),
        (label(&[1, 4]), 0.23),
    ]
}

fn widen(values: &[Complex32]) -> Vec<Complex64> {
    values
        .iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect()
}

#[test]
fn a_twenty_qubit_float32_overlap_agrees_with_float64_to_a_few_epsilons() {
    let n = 20;
    let ctx = Context::new(Some(4), 1 << 30).unwrap().without_device();
    let narrow: Vec<(String, Complex32)> = strings(n)
        .into_iter()
        .map(|(label, c)| (label, Complex32::new(c, 0.)))
        .collect();
    let wide: Vec<(String, Complex64)> = strings(n)
        .into_iter()
        .map(|(label, c)| (label, Complex64::new(f64::from(c), 0.)))
        .collect();
    let single = Operator::<f32>::new(&ctx, n, &narrow).unwrap();
    let double = Operator::<f64>::new(&ctx, n, &wide).unwrap();
    let (bra, ket) = (register(n, 11), register(n, 13));
    let basis = Basis::register(&ctx, n).unwrap();
    let x = single.single_mask().unwrap();
    let got = single.overlap_single(&basis, x, &bra, &ket);
    let exact = double.overlap_single(&basis, x, &widen(&bra), &widen(&ket));
    let miss = ((f64::from(got.re) - exact.re).powi(2) + (f64::from(got.im) - exact.im).powi(2))
        .sqrt();
    let relative = miss / exact.norm();
    println!("overlap of 2^{n}: float32 {got}, float64 {exact}, error {miss:e} ({relative:e})");
    assert!(relative < 2e-6, "{relative:e}");
}
