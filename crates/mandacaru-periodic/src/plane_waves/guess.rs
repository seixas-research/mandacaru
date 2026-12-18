//! The start block of a k-point: the lowest plane waves (the vectors of the sphere are ordered by
//! `|k + G|`) with a small deterministic perturbation, so that degenerate waves of a shell do not
//! start as exactly the same vector.

use mandacaru_math::{random::Rng, Real};
use nalgebra::DMatrix;
use num_complex::Complex;

/// `bands` columns of `n` rows: the unit vector of the `j`-th plane wave plus a perturbation of
/// `0.07 / sqrt(n)` in each entry (a perturbation of norm 0.1 of the unit vector), from the stream of `seed` (the k-point's index).
pub fn start_block<R: Real>(n: usize, bands: usize, seed: u64) -> DMatrix<Complex<R>> {
    let mut rng = Rng(0x5eed_0000 + seed);
    let amplitude = 0.07 / (n as f64).sqrt();
    DMatrix::from_fn(n, bands, |i, j| {
        let base = if i == j { 1. } else { 0. };
        Complex::new(
            R::constant(base + amplitude * rng.normal()),
            R::constant(amplitude * rng.normal()),
        )
    })
}
