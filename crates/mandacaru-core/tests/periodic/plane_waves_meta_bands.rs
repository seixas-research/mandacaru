//! The band path of a plane-wave meta-GGA crystal without spin-orbit coupling (`plane_waves::bands`):
//! `v_tau` of the converged kinetic-energy density enters the operator at the path's points, so at
//! the points of the solve's own mesh the path returns the levels of the solve.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_meta_bands`.

use crate::plane_waves_spinor_bands::{pair, solve_and_path, worst};

#[test]
fn r2scan_bands_at_the_points_of_the_solves_mesh_are_its_levels() {
    let cutoff = 4.;
    let mut spec = pair("r2scan", [2, 1, 1], false, cutoff);
    spec.library = "pbe-sr";
    spec.spinor = false;
    let (points, solved, found) = solve_and_path::<f64>(&spec, cutoff, 4, None, (1e-11, 1e-9));
    let gap = worst(&solved, &found);
    println!("r2SCAN H2 path on {points} mesh points: worst {gap:.2e} Ha");
    assert_eq!(found.levels.len(), points);
    assert!(gap < 1e-5, "{gap}");
    assert!(solved.kinetic_density.is_some());
}
