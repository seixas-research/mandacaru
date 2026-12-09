//! The off-mesh bands and the density of states of a float32 crystal are read in float32 (the
//! crystal and its result are narrowed once, exactly, and the points' matrices rounded once) and
//! follow the float64 calculation of the same cell. Each quantity prints its measured difference;
//! the bounds sit above the measured values. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_math::C64;
use mandacaru_periodic::analysis;

fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0., |m, (x, y)| f64::max(m, (x - y).abs()))
}

const LEVELS: f64 = 1e-5;
const PROJECTIONS: f64 = 1e-5;
const DENSITY: f64 = 5e-3;
const CHARGE: f64 = 1e-5;

#[test]
fn the_float32_bands_and_densities_follow_the_float64_ones_with_their_measured_differences() {
    let cell = lih("lda-sr");
    let narrow = solve_in_precision(&cell, "float32");
    let wide = solve_in_precision(&cell, "float64");
    let path = [
        [0.0, 0.0, 0.0],
        [0.13, 0.07, 0.21],
        [0.31, 0.4, 0.05],
        [0.5, 0.5, 0.5],
    ];
    let a = analysis::bands_at(&narrow.crystal, &narrow.setup, &narrow.state, &path).unwrap();
    let b = analysis::bands_at(&wide.crystal, &wide.setup, &wide.state, &path).unwrap();
    let levels = worst(&a.eigenvalues, &b.eigenvalues);
    let projections = worst(&a.projections, &b.projections);
    let lo = b.eigenvalues.iter().cloned().fold(f64::INFINITY, f64::min) - 0.1;
    let axis: Vec<f64> = (0..40).map(|i| lo + 0.02 * i as f64).collect();
    let mut density = 0.;
    let mut projected = 0.;
    for (flag, out) in [(false, &mut density), (true, &mut projected)] {
        let x =
            analysis::density_of_states(&narrow.crystal, &narrow.state, &axis, 0.01, flag).unwrap();
        let y = analysis::density_of_states(&wide.crystal, &wide.state, &axis, 0.01, flag).unwrap();
        *out = worst(x.as_slice(), y.as_slice());
    }
    // The span of the first two basis functions (row-major bands x targets).
    let bands = wide.crystal.bands();
    let mut trials = vec![C64::default(); bands * 2];
    trials[0] = C64::new(1., 0.);
    trials[3] = C64::new(1., 0.);
    let p = analysis::projectability(&narrow.crystal, &narrow.state, &trials, 2).unwrap();
    let q = analysis::projectability(&wide.crystal, &wide.state, &trials, 2).unwrap();
    let weights = worst(p.weights.as_slice(), q.weights.as_slice());
    let span = p
        .hamiltonians
        .as_slice()
        .iter()
        .zip(q.hamiltonians.as_slice())
        .fold(0., |m, (x, y)| f64::max(m, (x - y).norm()));
    // The partial charges (grid density and the PAW augmentation) and the Hirshfeld volume ratios.
    let numbers = [3u8, 1];
    let mut charge = 0f64;
    for method in ["bader", "hirshfeld", "voronoi"] {
        let x = analysis::partial_charges(
            &narrow.crystal,
            &narrow.state,
            method,
            &numbers,
            None,
            None,
            false,
        )
        .unwrap();
        let y = analysis::partial_charges(
            &wide.crystal,
            &wide.state,
            method,
            &numbers,
            None,
            None,
            false,
        )
        .unwrap();
        charge = charge.max(worst(&x.charges, &y.charges));
    }
    let x = analysis::hirshfeld_volume_ratios(&narrow.crystal, &narrow.state, &numbers, None, None)
        .unwrap();
    let y = analysis::hirshfeld_volume_ratios(&wide.crystal, &wide.state, &numbers, None, None)
        .unwrap();
    let ratios = worst(&x, &y);
    println!(
        "bands and DOS float32 against float64 on LiH: levels {levels:.3e} Ha, projections \
         {projections:.3e}, DOS {density:.3e}, projected DOS {projected:.3e} (states/Ha), projectability weights {weights:.3e}, \
         projected Hamiltonian {span:.3e} Ha, partial charges {charge:.3e} e, Hirshfeld volume \
         ratios {ratios:.3e}"
    );
    assert!(charge < CHARGE && ratios < CHARGE);
    assert!(weights < PROJECTIONS && span < LEVELS);
    assert!(levels < LEVELS, "levels differ by {levels:e}");
    assert!(
        projections < PROJECTIONS,
        "projections differ by {projections:e}"
    );
    assert!(density < DENSITY && projected < DENSITY);
}
