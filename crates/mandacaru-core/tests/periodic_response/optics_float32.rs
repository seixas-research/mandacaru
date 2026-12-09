//! The momentum matrix and the diamagnetic band sum of a float32 crystal are formed in float32
//! (the orbital samples read as float32, the transform, the weights and the products in float32;
//! the projections and the one-center tensor are tables of the geometry rounded once) and follow
//! the float64 calculation of the same cell. Each quantity prints its measured difference; the
//! bounds sit above the measured values. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_periodic::{
    bloch_mesh::{MeshIndex, Sampler},
    optics::momentum::{diamagnetic_sum, transitions, Stars},
};

/// Measured on LiH (2026-12-09): band sum 3.7e-7 relative, band-sum vector 1.2e-7, transition
/// gaps 4.2e-6 Ha, weights 5.7e-9, anti-Hermitian residual of `P` 1.8e-6 (float64 1e-14). The
/// band sum is a fraction of an electron, so its bound is relative.
const SUM: f64 = 1e-5;
const VECTOR: f64 = 1e-6;
const GAP: f64 = 2e-5;
const WEIGHT: f64 = 1e-7;

#[test]
fn the_float32_momentum_and_band_sum_follow_the_float64_ones_with_their_measured_differences() {
    let cell = lih("lda-sr");
    let narrow = solve_in_precision(&cell, "float32");
    let wide = solve_in_precision(&cell, "float64");
    let stars = Stars::whole(&MeshIndex::new([2, 2, 2], [0.; 3]).unwrap()).unwrap();
    let crystal = narrow.crystal.converted::<f32>().unwrap();
    let state = narrow.state.converted::<f32>(&narrow.ctx).unwrap();
    let low = Sampler::new(&crystal, &state, &narrow.setup).unwrap();
    let high = wide.sampler();
    let direction = [0.6, 0.0, 0.8];
    let a = diamagnetic_sum(&low, &stars, direction).unwrap();
    let b = diamagnetic_sum(&high, &stars, direction).unwrap();
    let sum = (f64::from(a.total) - b.total).abs() / b.total.abs();
    let vector = a
        .vector
        .iter()
        .zip(&b.vector)
        .fold(0f64, |m, (x, y)| m.max((f64::from(*x) - y).abs()));
    let (ta, tb) = (
        transitions(&low, &stars, direction).unwrap(),
        transitions(&high, &stars, direction).unwrap(),
    );
    assert_eq!(ta.gaps.len(), tb.gaps.len());
    let gaps = ta
        .gaps
        .iter()
        .zip(&tb.gaps)
        .fold(0f64, |m, (x, y)| m.max((f64::from(*x) - y).abs()));
    let weights = ta
        .weights
        .iter()
        .zip(&tb.weights)
        .fold(0f64, |m, (x, y)| m.max((f64::from(*x) - y).abs()));
    println!(
        "momentum float32 against float64 on LiH: band sum {:.6} (float64 {:.6}) relative {sum:.3e}, \
         band-sum vector {vector:.3e}, transition gaps {gaps:.3e} Ha, weights {weights:.3e}, \
         anti-Hermitian residual {:.3e} (float64 {:.3e})",
        a.total, b.total, a.residual, b.residual
    );
    assert!(sum < SUM, "band sums differ by {sum:e} relative");
    assert!(vector < VECTOR, "band-sum vectors differ by {vector:e}");
    assert!(gaps < GAP, "gaps differ by {gaps:e}");
    assert!(weights < WEIGHT, "weights differ by {weights:e}");
}
