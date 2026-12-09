//! The Pulay weights of a Gram matrix: the plain LU solve of float64, the minimum-norm solve that
//! keeps a window with a redundant direction usable, and the refusals.
use mandacaru_math::pulay::pulay_weights;
use mandacaru_math::Real;
use nalgebra::{DMatrix, DVector};

/// The Gram matrix of the vectors `errors` (each a list of components).
fn gram<T: Real>(errors: &[Vec<f64>]) -> DMatrix<T> {
    let n = errors.len();
    DMatrix::from_fn(n, n, |i, j| {
        let dot: f64 = errors[i].iter().zip(&errors[j]).map(|(a, b)| a * b).sum();
        T::constant(dot)
    })
}

fn independent() -> Vec<Vec<f64>> {
    vec![
        vec![1.0, 0.3, -0.2, 0.1],
        vec![0.4, -0.8, 0.1, 0.5],
        vec![-0.1, 0.2, 0.9, -0.3],
    ]
}

/// `|sum_i w_i e_i|` of the weights `w` over the vectors `errors`.
fn combined(errors: &[Vec<f64>], w: &[f64]) -> f64 {
    (0..errors[0].len())
        .map(|k| {
            let s: f64 = errors.iter().zip(w).map(|(e, w)| e[k] * w).sum();
            s * s
        })
        .sum::<f64>()
        .sqrt()
}

#[test]
fn the_plain_solve_is_the_lu_of_the_bordered_system_bit_for_bit() {
    let errors = independent();
    let g = gram::<f64>(&errors);
    let n = errors.len();
    let mut b = DMatrix::<f64>::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] = g[(i, j)];
        }
        b[(i, n)] = -1.;
        b[(n, i)] = -1.;
    }
    let mut rhs = DVector::<f64>::zeros(n + 1);
    rhs[n] = -1.;
    let direct = b.lu().solve(&rhs).unwrap();
    let w = pulay_weights(&g, false, 1e-12, |_| {
        panic!("the plain solve asks no guard")
    })
    .unwrap();
    for i in 0..n {
        assert_eq!(w[i].to_bits(), direct[i].to_bits());
    }
    assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-14);
}

#[test]
fn both_solves_minimize_the_error_of_an_independent_window() {
    let errors = independent();
    let g = gram::<f64>(&errors);
    let plain = pulay_weights(&g, false, 1e-12, |_| true).unwrap();
    let minimum = pulay_weights(&g, true, 1e-12, |_| true).unwrap();
    let (a, b) = (combined(&errors, &plain), combined(&errors, &minimum));
    println!("independent window: |sum w e| plain {a:.3e}, minimum norm {b:.3e}");
    assert!((a - b).abs() < 1e-10 * a.max(1e-300) + 1e-14, "{a:e} {b:e}");
    assert!((minimum.iter().sum::<f64>() - 1.).abs() < 1e-14);
}

#[test]
fn a_repeated_error_splits_its_weight_in_the_minimum_norm_solve() {
    let mut errors = independent();
    errors.push(errors[0].clone());
    let g = gram::<f64>(&errors);
    let w = pulay_weights(&g, true, 1e-12, |_| true).unwrap();
    println!("repeated error: weights {w:?}");
    assert!((w[0] - w[3]).abs() < 1e-8, "{:e}", (w[0] - w[3]).abs());
    assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-14);
    assert!(w.iter().all(|w| w.abs() < 1e3));
}

#[test]
fn the_float32_minimum_norm_solve_matches_float64_at_the_same_truncation() {
    // A parallel error of nearly the same norm: the float64 solve at a tiny truncation follows
    // the null direction to weights of 1e4 (an error of 3e-7, garbage as a Fock matrix); the
    // truncation of float32 drops it, and float64 at that truncation drops it as well.
    let mut errors = independent();
    errors.push(errors[1].iter().map(|v| v * 1.0001).collect());
    let n = errors.len() as f64;
    let truncation = 1e-4;
    let wild = pulay_weights(&gram::<f64>(&errors), true, 1e-12, |_| true).unwrap();
    let w64 = pulay_weights(&gram::<f64>(&errors), true, truncation, |_| true).unwrap();
    let w32 = pulay_weights(&gram::<f32>(&errors), true, truncation as f32, |_| true).unwrap();
    let gap = w64
        .iter()
        .zip(&w32)
        .map(|(a, b)| (a - f64::from(*b)).abs())
        .fold(0., f64::max);
    let bound = 8. / 3. * (n + 1.) * (n / truncation).sqrt();
    let largest = w32.iter().map(|w| f64::from(w.abs())).fold(0., f64::max);
    println!(
        "near-duplicate window: largest weight at 1e-12 {:.3e}; float32 vs float64 weights at {truncation:e} differ by {gap:.3e} (largest {largest:.3e}, bound {bound:.3e})",
        wild.iter().fold(0f64, |m, w| m.max(w.abs())),
    );
    assert!(gap < 1e-2, "{gap:e}");
    assert!(largest < bound);
    assert!((w32.iter().map(|w| f64::from(*w)).sum::<f64>() - 1.).abs() < 1e-5);
}

#[test]
fn the_guard_is_asked_once_and_can_refuse() {
    let g = gram::<f64>(&independent());
    let mut asked = 0;
    let refused = pulay_weights(&g, true, 1e-12, |_| {
        asked += 1;
        false
    });
    assert!(refused.is_none());
    assert_eq!(asked, 1);
}

#[test]
fn a_zero_error_has_no_direction_to_normalize_by() {
    let mut errors = independent();
    errors.push(vec![0.; 4]);
    assert!(pulay_weights(&gram::<f64>(&errors), true, 1e-12, |_| true).is_none());
}
