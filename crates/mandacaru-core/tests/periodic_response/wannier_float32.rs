//! The localization of a float32 crystal runs in float32 (the frames, the links, the spread, its
//! gradient and the line search are float32 arithmetic, with tolerances raised to what that
//! arithmetic reaches) and follows the float64 localization of the same cell. Each quantity prints
//! its measured difference; the bounds sit above the measured values. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_periodic::{wannier::setup::Wannier, wannier::Options};
use serde_json::json;

/// The localization in the scalar of the crystal's precision: a float32 crystal and its result are
/// narrowed once and localized as `Wannier<f32>`.
fn localize(solved: &Solved, request: serde_json::Value) -> Wannier {
    Wannier::build(
        solved.crystal.clone(),
        solved.state.clone(),
        solved.setup.clone(),
        &request.to_string(),
        &Options::default(),
    )
    .unwrap()
}

fn localize_narrow(solved: &Solved<f32>, request: serde_json::Value) -> Wannier<f32> {
    Wannier::build(
        solved.crystal.clone(),
        solved.state.clone(),
        solved.setup.clone(),
        &request.to_string(),
        &Options::default(),
    )
    .unwrap()
}

fn worst(a: &[[f32; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0., |m, (x, y)| f64::max(m, (f64::from(*x) - y).abs()))
}

/// The most the float32 localization of the H2 chain differs from the float64 one, measured at
/// 2026-12-09 (center 4.8e-7 Bohr, spread 1.5e-5 Bohr^2, Pipek-Mezey objective 3.0e-6): see the
/// printed line.
const CENTER: f64 = 1e-5;
const SPREAD: f64 = 5e-5;
const OBJECTIVE: f64 = 1e-5;

#[test]
fn the_float32_spread_localization_follows_the_float64_one_with_its_measured_differences() {
    let cell = h2_chain("lda-sr", "lda");
    let narrow = solve_in_precision_f32(&cell);
    let wide = solve(&cell);
    let request = json!({"size": [4, 2, 2], "trials": [{"center": [3.0, 4., 4.], "orbital": "s"}]});
    let (a, b) = (
        localize_narrow(&narrow, request.clone()),
        localize(&wide, request),
    );
    let (a, b) = (&a.channels[0].localized, &b.channels[0].localized);
    let centers = worst(a.spread.centers.as_slice(), b.spread.centers.as_slice());
    let total = (f64::from(a.spread.total()) - b.spread.total()).abs();
    println!(
        "Wannier float32 against float64 on the H2 chain: center {centers:.3e} Bohr, spread \
         {total:.3e} Bohr^2 (float64 {:.6}), converged {} (float64 {}), steps {} (float64 {})",
        b.spread.total(),
        a.converged,
        b.converged,
        a.history.len(),
        b.history.len()
    );
    assert!(a.converged && b.converged);
    assert!(centers < CENTER, "centers differ by {centers:e}");
    assert!(total < SPREAD, "spread differs by {total:e}");
}

#[test]
fn the_float32_pipek_mezey_localization_follows_the_float64_one() {
    let cell = h2_chain("lda-sr", "lda");
    let narrow = solve_in_precision_f32(&cell);
    let wide = solve(&cell);
    let request = json!({
        "size": [4, 2, 2],
        "trials": [
            {"center": [2.3, 4., 4.], "orbital": "s", "label": "H0"},
            {"center": [3.7, 4., 4.], "orbital": "s", "label": "H1"},
        ],
        "localization": "populations", "populations": "mulliken", "exponent": 2
    });
    let (a, b) = (
        localize_narrow(&narrow, request.clone()),
        localize(&wide, request),
    );
    let (a, b) = (&a.channels[0].localized, &b.channels[0].localized);
    let objective = (f64::from(a.objective) - b.objective).abs();
    println!(
        "Pipek-Mezey float32 against float64 on the H2 chain: objective {objective:.3e} \
         (float64 {:.6}), converged {} (float64 {})",
        b.objective, a.converged, b.converged
    );
    assert!(a.converged && b.converged);
    assert!(objective < OBJECTIVE, "objective differs by {objective:e}");
}
