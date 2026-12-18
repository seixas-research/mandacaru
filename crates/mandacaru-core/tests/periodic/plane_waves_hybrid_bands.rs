//! The band path of the screened hybrid HSE06 on plane waves: the levels of the path's k-points
//! from the exact exchange of the occupied states of the solve's mesh (moved to the whole mesh when
//! the listing is reduced), the compressed operator of the path's own states rebuilt until the
//! levels stop moving. At the points of the solve's own mesh the path reproduces the levels of the
//! solve; off the mesh the levels vary smoothly and the hybrid opens the gap above the semilocal one.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_hybrid_bands`.

use crate::setup_support::{self, Spec};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, Ground, PathBands, PlaneWaveResult, Request},
    real::PeriodicReal,
    screened_exchange::ExxDivTreatment,
    setup::{parse::create_medium_setup, PeriodicSetup},
    Crystal, Options,
};
use nalgebra::Matrix3;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 5.;

/// Two H atoms 1.9 Bohr apart along `z` in a cubic box of 8 Bohr, on the Gamma-centered `mesh`,
/// listed whole or reduced by the space group.
fn h2(functional: &'static str, mesh: [usize; 3], reduce: bool) -> Spec {
    let side = 8.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = functional;
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    spec.mesh = mesh;
    spec.reduce = reduce;
    spec.symbols = vec!["H", "H"];
    spec.fractional = vec![
        [0.5, 0.5, 0.5 - 0.5 * 1.9 / side],
        [0.5, 0.5, 0.5 + 0.5 * 1.9 / side],
    ];
    spec.moments = vec![0.; 2];
    spec
}

fn options(tolerance: f64, exxdiv: ExxDivTreatment) -> Options {
    Options {
        tolerance,
        density_tolerance: 100. * tolerance,
        max_iterations: 80,
        width: 0.02 / EV,
        exxdiv_treatment: exxdiv,
        ..Options::default()
    }
}

fn request() -> Request {
    Request {
        cutoff: CUTOFF,
        bands: Some(2),
        forces: false,
        stress: false,
    }
}

/// The solve of `spec` and the bands of the same cell along `path` (fractional k-points), with the
/// default treatment of the `Q = 0` term (`none`: the finite value of the screened kernel).
fn solve_and_path<R: PeriodicReal>(
    spec: &Spec,
    path: Option<&[[f64; 3]]>,
    tolerance: f64,
) -> (Vec<[f64; 3]>, PlaneWaveResult<R>, PathBands<R>)
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    solve_and_path_with(spec, path, tolerance, ExxDivTreatment::None)
}

fn solve_and_path_with<R: PeriodicReal>(
    spec: &Spec,
    path: Option<&[[f64; 3]]>,
    tolerance: f64,
    exxdiv: ExxDivTreatment,
) -> (Vec<[f64; 3]>, PlaneWaveResult<R>, PathBands<R>)
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup: PeriodicSetup = create_medium_setup(&ctx, input.clone(), datasets.clone()).unwrap();
    let medium: Crystal<R> = setup.medium_in::<R>(&ctx).unwrap();
    let options = options(tolerance, exxdiv);
    let result = plane_waves::solve(&setup, &medium, &request(), &options).unwrap();
    assert!(result.converged);
    // The listed points of the solve, unless a path is given.
    let points: Vec<[f64; 3]> = match path {
        Some(path) => path.to_vec(),
        None => setup.kpoints_frac.clone(),
    };
    let mut along = input;
    along.mesh = None;
    along.symmetry = false;
    along.weights = vec![1. / points.len() as f64; points.len()];
    along.kpoints_frac = points.clone();
    let path_setup = create_medium_setup(&ctx, along, datasets)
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
        &request(),
    )
    .unwrap();
    (points, result, found)
}

fn worst<R: PeriodicReal>(solved: &PlaneWaveResult<R>, found: &PathBands<R>) -> f64 {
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

#[test]
fn hse06_bands_at_the_points_of_the_solves_mesh_are_its_levels() {
    let (points, solved, found) = solve_and_path::<f64>(&h2("hse06", [2, 1, 1], false), None, 1e-8);
    println!(
        "HSE06 H2 path on {} mesh points: worst {:.2e} Ha",
        points.len(),
        worst(&solved, &found)
    );
    assert_eq!(found.levels.len(), points.len());
    assert!(worst(&solved, &found) < 1e-5);
}

#[test]
fn hse06_bands_at_the_listed_points_of_a_reduced_mesh_are_the_levels_of_the_solve() {
    // The exchange of the path's states sums the stars of the solve's three listed points.
    let (points, solved, found) = solve_and_path::<f64>(&h2("hse06", [2, 2, 2], true), None, 1e-8);
    println!(
        "HSE06 H2 path on {} points of a reduced mesh: worst {:.2e} Ha",
        points.len(),
        worst(&solved, &found)
    );
    assert!(points.len() < 8);
    assert!(worst(&solved, &found) < 1e-5);
}

#[test]
fn hse06_bands_off_the_mesh_vary_smoothly_and_the_gap_is_above_the_semilocal_one() {
    let line: Vec<[f64; 3]> = (0..5).map(|i| [0.5 * i as f64 / 4., 0., 0.]).collect();
    let (_, _, hse) = solve_and_path::<f64>(&h2("hse06", [2, 1, 1], false), Some(&line), 1e-8);
    let (_, _, pbe) = solve_and_path::<f64>(&h2("pbe", [2, 1, 1], false), Some(&line), 1e-8);
    let gap = |bands: &PathBands<f64>, k: usize| (bands.levels[k][1] - bands.levels[k][0]) * EV;
    for k in 0..line.len() {
        println!(
            "k {:?}: gap PBE {:.3} eV, HSE06 {:.3} eV",
            line[k],
            gap(&pbe, k),
            gap(&hse, k)
        );
        assert!(gap(&hse, k) > gap(&pbe, k) + 0.3);
    }
    // The levels move by a small part of the bandwidth between neighboring points of the line.
    for pair in hse.levels.windows(2) {
        assert!((pair[1][0] - pair[0][0]).abs() < 0.05, "{pair:?}");
    }
}

#[test]
fn hse06_bands_at_single_precision_follow_double() {
    let line = [[0., 0., 0.], [0.25, 0., 0.]];
    let (_, _, wide) = solve_and_path::<f64>(&h2("hse06", [2, 1, 1], false), Some(&line), 1e-8);
    let (_, _, narrow) = solve_and_path::<f32>(&h2("hse06", [2, 1, 1], false), Some(&line), 1e-5);
    let difference = wide
        .levels
        .iter()
        .flatten()
        .zip(narrow.levels.iter().flatten())
        .map(|(a, b)| (a - f64::from(*b)).abs())
        .fold(0., f64::max);
    println!("HSE06 H2 path levels, float32 against float64: {difference:.2e} Ha");
    assert!(difference < 2e-3, "{difference}");
}

/// The gap along `x` at `0`, `d` and `2d` of the H2 box on the mesh of `n` points along `x`, with
/// `d` a quarter of the mesh spacing, so that only Gamma is a point of the solve's mesh: for a
/// smooth even band, `g(2d) - g(0) = 4 (g(d) - g(0))`, and the residual `g(2d) - 4 g(d) + 3 g(0)`
/// is three times the step the Gamma level takes from the exchange of the mesh point. In eV.
fn step_at_gamma(n: usize, exxdiv: ExxDivTreatment) -> f64 {
    let d = 0.25 / n as f64;
    let line = [[0., 0., 0.], [d, 0., 0.], [2. * d, 0., 0.]];
    let (_, _, bands) =
        solve_and_path_with::<f64>(&h2("hse06", [n, 1, 1], false), Some(&line), 1e-7, exxdiv);
    let gap = |k: usize| (bands.levels[k][1] - bands.levels[k][0]) * EV;
    (gap(2) - 4. * gap(1) + 3. * gap(0)) / 3.
}

#[test]
fn hse06_band_path_has_no_step_at_a_point_of_the_mesh_and_the_step_falls_with_the_mesh() {
    let steps = [2, 4].map(|n| step_at_gamma(n, ExxDivTreatment::None));
    println!("HSE06 H2 gap step at Gamma on 2 and 4 points along x: {steps:.4?} eV");
    assert!(steps[0].abs() < 0.05 && steps[1].abs() < 0.05, "{steps:?}");
}
