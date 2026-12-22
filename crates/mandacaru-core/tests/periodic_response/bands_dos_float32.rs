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

/// The bounds of 2026-12-09, measured on LiH (`lda-sr`, SZ, raw projector basis): levels 2.0e-6
/// Ha, projections 1e-5, partial charges 1e-5 e. They held again once the exact sphere terms of the
/// float32 raw-basis SCF were formed from the dual projections of the crystal
/// (`projector_carry`: the crystal's `dual_projections`, projected in float32 on the file's dual radial projectors): between 2026-12-09 and then the raw-layout product
/// left `cond(V)^2 * epsilon` of the sphere density (levels 2.7e-5 Ha, `cond(V)` up to 692).
const LEVELS: f64 = 1e-5;
const PROJECTIONS: f64 = 2e-5;
const DENSITY: f64 = 5e-3;
const CHARGE: f64 = 1e-5;

/// Without the Vanderbilt inverse the float32 SCF follows float64 at the old bound: the
/// difference of the raw-basis test above is the conditioning of that inverse.
#[test]
fn the_float32_levels_in_the_dual_basis_follow_the_float64_ones_to_the_unit_roundoff_floor() {
    let cell = lih("lda-sr");
    let narrow = solve_in_precision_basis_f32(&cell, "dual");
    let wide = solve_in_precision_basis(&cell, "dual");
    let levels = narrow
        .state
        .eigenvalues
        .iter()
        .flatten()
        .zip(wide.state.eigenvalues.iter().flatten())
        .fold(0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
    let energy = (f64::from(narrow.state.energy) - wide.state.energy).abs();
    println!(
        "dual basis float32 against float64 on LiH: levels {levels:.3e} Ha, energy {energy:.3e} Ha"
    );
    assert!(levels < LEVELS, "levels differ by {levels:e}");
    assert!(energy < LEVELS, "energy differs by {energy:e}");
}

#[test]
fn the_float32_bands_and_densities_follow_the_float64_ones_with_their_measured_differences() {
    let cell = lih("lda-sr");
    let narrow = solve_in_precision_f32(&cell);
    let wide = solve(&cell);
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

/// The control of the raw-basis floor above: without the exact sphere terms of the SCF the float32
/// levels follow float64 at the old bound in both bases (1.5e-6 and 1.4e-6 Ha).
#[test]
fn the_float32_levels_without_sphere_terms_follow_float64_in_both_projector_bases() {
    let cell = lih("lda-sr");
    for basis in ["raw", "dual"] {
        let narrow = solve_in_precision_edited_f32(&cell, basis, |c| c.description = None);
        let wide = solve_in_precision_edited(&cell, basis, |c| c.description = None);
        assert!(narrow.state.sphere.is_none());
        let levels = narrow
            .state
            .eigenvalues
            .iter()
            .flatten()
            .zip(wide.state.eigenvalues.iter().flatten())
            .fold(0f64, |m, (x, y)| m.max((f64::from(*x) - y).abs()));
        println!(
            "{basis} basis without sphere terms, float32 against float64: levels {levels:.3e} Ha"
        );
        assert!(levels < LEVELS, "{basis}: levels differ by {levels:e}");
    }
}
