//! The band path of a plane-wave spinor crystal (`plane_waves::bands`): the two-component operator
//! at the path's points, with the Pauli channels of the converged density, the spin-orbit term, the
//! sphere terms and the compressed exchange of the converged states (a screened hybrid) and `v_tau`
//! of the converged kinetic-energy density (a meta-GGA). At the points of the solve's own mesh the
//! path returns the levels of the solve, for the semilocal, hybrid and meta-GGA functionals, a
//! non-magnetic crystal and a magnet, at both precisions.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_spinor_bands`.

use crate::plane_waves_forces::{hydrogen, options};
use crate::plane_waves_spinor_gradients::magnet;
use crate::setup_support::Spec;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, Ground, PathBands, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup_directed,
    Crystal,
};

/// Two hydrogen atoms of the fully relativistic set 1.9 Bohr apart in a box of 8 Bohr, on `mesh`
/// (listed whole, or reduced by the setup when `reduce`).
pub(crate) fn pair(functional: &'static str, mesh: [usize; 3], reduce: bool, cutoff: f64) -> Spec {
    let mut spec = hydrogen(cutoff, 8., &[[0., 0., -0.95], [0., 0., 0.95]]);
    spec.library = "pbe-fr";
    spec.functional = functional;
    spec.spinor = true;
    spec.mesh = mesh;
    spec.reduce = reduce;
    spec
}

/// The solve of `spec` (the moments of every atom along `z`) and the bands of the same cell on
/// `path` (fractional k-points; the points of the solve's listing when `None`).
pub(crate) fn solve_and_path<R: PeriodicReal>(
    spec: &Spec,
    cutoff: f64,
    bands: usize,
    path: Option<&[[f64; 3]]>,
    tolerances: (f64, f64),
) -> (usize, PlaneWaveResult<R>, PathBands<R>)
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let directions = vec![[0., 0., 1.]; input.atoms.len()];
    let setup =
        create_medium_setup_directed(&ctx, input.clone(), directions.clone(), datasets.clone())
            .unwrap();
    let medium: Crystal<R> = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: Some(bands),
        forces: false,
        stress: false,
    };
    let options = options(tolerances.0, tolerances.1);
    let result = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    assert!(result.converged, "{} iterations", result.iterations);
    let points: Vec<[f64; 3]> = match path {
        Some(path) => path.to_vec(),
        None => setup.kpoints_frac.clone(),
    };
    let mut along = input;
    along.mesh = None;
    along.symmetry = false;
    along.weights = vec![1. / points.len() as f64; points.len()];
    along.kpoints_frac = points.clone();
    let path_setup = create_medium_setup_directed(&ctx, along, directions, datasets)
        .unwrap()
        .with_exchange_targets();
    let path_medium = path_setup.medium_in::<R>(&ctx).unwrap();
    let found = plane_waves::bands(
        &path_setup,
        &path_medium,
        &Ground {
            setup: &setup,
            medium: &medium,
            result: &result,
            options: &options,
        },
        &request,
    )
    .unwrap();
    (points.len(), result, found)
}

pub(crate) fn worst<R: PeriodicReal>(solved: &PlaneWaveResult<R>, found: &PathBands<R>) -> f64 {
    solved
        .eigenvalues
        .iter()
        .zip(&found.levels)
        .flat_map(|(a, b)| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x.report() - y.report()).abs())
        })
        .fold(0., f64::max)
}

/// The levels the path returns at the solve's own points, to `bound` Hartree.
fn path_reproduces_the_solve(spec: &Spec, cutoff: f64, tolerances: (f64, f64), bound: f64) {
    let (points, solved, found) = solve_and_path::<f64>(spec, cutoff, 4, None, tolerances);
    let gap = worst(&solved, &found);
    println!(
        "spinor {} path on {points} points, {} bands: worst {gap:.2e} Ha",
        spec.functional,
        found.levels[0].len()
    );
    assert_eq!(found.levels.len(), points);
    assert!(gap < bound, "{gap}");
    // The weights of the projections are the charges of the states in the spheres, summed over the
    // two components: non-negative and at most one electron per state.
    assert!(found
        .weights
        .iter()
        .flatten()
        .all(|w| *w > -1e-9 && *w < 1.01));
}

#[test]
fn spinor_bands_at_the_points_of_the_solves_mesh_are_its_levels() {
    path_reproduces_the_solve(&pair("pbe", [2, 1, 1], false, 3.), 3., (1e-9, 1e-7), 1e-5);
}

#[test]
fn a_spinor_magnet_has_the_bands_of_its_solve_at_the_points_of_the_mesh() {
    let cutoff = 4.;
    let mut spec = magnet(cutoff);
    spec.functional = "lda";
    spec.mesh = [2, 1, 1];
    path_reproduces_the_solve(&spec, cutoff, (1e-9, 1e-7), 1e-5);
}

#[test]
fn r2scan_spinor_bands_at_the_points_of_the_solves_mesh_are_its_levels() {
    path_reproduces_the_solve(
        &pair("r2scan", [2, 1, 1], false, 4.),
        4.,
        (1e-10, 1e-8),
        1e-5,
    );
}

#[test]
fn hse06_spinor_bands_at_the_listed_points_of_a_reduced_mesh_are_the_levels_of_the_solve() {
    // The exchange of the path's states sums the stars of the three listed points of the 2 x 2 x 1
    // mesh, moved to the whole mesh by the SU(2) rotation of the spin.
    let spec = pair("hse06", [2, 2, 1], true, 2.5);
    path_reproduces_the_solve(&spec, 2.5, (1e-8, 1e-6), 1e-5);
}

#[test]
fn spinor_bands_along_a_line_change_continuously_and_float32_agrees() {
    let line: Vec<[f64; 3]> = (0..4).map(|i| [0.5 * i as f64 / 3., 0., 0.]).collect();
    let spec = pair("pbe", [2, 1, 1], false, 3.);
    let (_, _, wide) = solve_and_path::<f64>(&spec, 3., 4, Some(&line), (1e-9, 1e-7));
    let (_, _, narrow) = solve_and_path::<f32>(&spec, 3., 4, Some(&line), (1e-5, 5e-4));
    for pair in wide.levels.windows(2) {
        assert!((pair[1][0] - pair[0][0]).abs() < 0.05, "{pair:?}");
    }
    let difference = wide
        .levels
        .iter()
        .flatten()
        .zip(narrow.levels.iter().flatten())
        .map(|(a, b)| (a - f64::from(*b)).abs())
        .fold(0., f64::max);
    println!("spinor PBE path levels, float32 against float64: {difference:.2e} Ha");
    assert!(difference < 2e-3, "{difference}");
}
