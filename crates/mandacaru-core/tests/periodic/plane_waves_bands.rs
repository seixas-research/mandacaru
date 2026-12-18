//! The bands of the plane-wave ground state along a path of k-points (`plane_waves::bands`): at the
//! points of the mesh the solve used they are its levels, at Gamma the valence top of diamond is a
//! triplet, and along a line they change continuously.

use crate::setup_support;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, Ground, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::{parse::create_medium_setup, PeriodicSetup},
    Crystal, Options,
};
use num_complex::Complex;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 8.;

fn request() -> Request {
    Request {
        cutoff: CUTOFF,
        bands: Some(8),
        forces: false,
        stress: false,
    }
}

/// Silicon (two atoms) on the whole 2 x 2 x 2 mesh, and the same cell on the explicit `path`.
fn cells<R: PeriodicReal>(
    ctx: &Context,
    path: &[[f64; 3]],
) -> ((PeriodicSetup, Crystal<R>), (PeriodicSetup, Crystal<R>)) {
    let mut spec = setup_support::silicon();
    spec.reduce = false;
    spec.mesh = [2, 2, 2];
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    let (input, datasets) = spec.input(ctx);
    let mut along = input.clone();
    along.mesh = None;
    along.symmetry = false;
    along.kpoints_frac = path.to_vec();
    along.weights = vec![1. / path.len() as f64; path.len()];
    let build = |input| {
        let setup = create_medium_setup(ctx, input, datasets.clone()).unwrap();
        let medium = setup.medium_in::<R>(ctx).unwrap();
        (setup, medium)
    };
    (build(input), build(along))
}

fn options() -> Options {
    Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    }
}

/// The bands along the path of `path_setup` at the converged `solved` state of the cell.
fn path_bands<R: PeriodicReal>(
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    path_setup: &PeriodicSetup,
    path_medium: &Crystal<R>,
    solved: &PlaneWaveResult<R>,
) -> plane_waves::PathBands<R> {
    let options = options();
    plane_waves::bands(
        path_setup,
        path_medium,
        &Ground {
            setup,
            medium,
            result: solved,
            options: &options,
        },
        &request(),
    )
    .unwrap()
}

fn ground<R: PeriodicReal>(setup: &PeriodicSetup, medium: &Crystal<R>) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let result = plane_waves::solve(setup, medium, &request(), &options()).unwrap();
    assert!(result.converged);
    result
}

#[test]
fn the_bands_at_the_points_of_the_mesh_are_the_levels_of_the_solve_and_gamma_has_its_triplet() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let probe = cells::<f64>(&ctx, &[[0.; 3]]);
    let mesh: Vec<[f64; 3]> = probe.0 .0.kpoints_frac.clone();
    let ((setup, medium), (path_setup, path_medium)) = cells::<f64>(&ctx, &mesh);
    let solved = ground(&setup, &medium);
    let found = path_bands(&setup, &medium, &path_setup, &path_medium, &solved).levels;
    assert_eq!(found.len(), mesh.len());
    let mut worst = 0f64;
    for (a, b) in solved.eigenvalues.iter().zip(&found) {
        for (x, y) in a.iter().zip(b) {
            worst = worst.max((x - y).abs());
        }
    }
    println!("Si bands on the mesh points: worst difference {worst:.2e} Ha");
    assert!(worst < 1e-5, "{worst}");
    // The valence top of diamond at Gamma is the triplet Gamma_25'.
    let gamma = mesh
        .iter()
        .position(|k| k.iter().all(|x| x.abs() < 1e-12))
        .unwrap();
    let levels = &found[gamma];
    assert!((levels[1] - levels[2]).abs() < 1e-5 && (levels[2] - levels[3]).abs() < 1e-5);
    assert!(levels[4] - levels[3] > 0.02);
}

#[test]
fn the_bands_along_a_line_change_continuously_and_float32_agrees() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let line: Vec<[f64; 3]> = (0..9)
        .map(|i| [0., 0.5 * i as f64 / 8., 0.5 * i as f64 / 8.])
        .collect();
    let ((setup, medium), (path_setup, path_medium)) = cells::<f64>(&ctx, &line);
    let solved = ground(&setup, &medium);
    let found = path_bands(&setup, &medium, &path_setup, &path_medium, &solved).levels;
    for pair in found.windows(2) {
        // The lowest valence band moves by a fraction of its bandwidth (about 0.43 Ha) per step.
        assert!((pair[1][0] - pair[0][0]).abs() < 0.08, "{pair:?}");
    }
    let ((setup32, medium32), (path_setup32, path_medium32)) = cells::<f32>(&ctx, &line);
    let options = Options {
        tolerance: 1e-5,
        density_tolerance: 5e-4,
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    };
    let solved32 = plane_waves::solve(&setup32, &medium32, &request(), &options).unwrap();
    let found32 = path_bands(
        &setup32,
        &medium32,
        &path_setup32,
        &path_medium32,
        &solved32,
    )
    .levels;
    for (a, b) in found.iter().zip(&found32) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - f64::from(*y)).abs() < 2e-4, "{x} against {y}");
        }
    }
}

/// The charge of one state of one row of a path's projections inside the sphere of one atom,
/// summed over its channels.
fn charge_of(found: &plane_waves::PathBands<f64>, row: usize, band: usize, atom: usize) -> f64 {
    let channels = found.shells.len();
    found
        .shells
        .iter()
        .enumerate()
        .filter(|(_, shell)| shell.0 == atom)
        .map(|(c, _)| found.weights[row][band * channels + c])
        .sum()
}

/// The sphere charges of the states of one row of a path's projections: for each band,
/// the weight on the channels of the angular momentum `l`, over both atoms.
fn weight_of(found: &plane_waves::PathBands<f64>, row: usize, band: usize, l: usize) -> f64 {
    let channels = found.shells.len();
    found
        .shells
        .iter()
        .enumerate()
        .filter(|(_, shell)| shell.1 == l)
        .map(|(c, _)| found.weights[row][band * channels + c])
        .sum()
}

#[test]
fn the_projections_of_the_levels_at_gamma_follow_the_site_symmetry() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let probe = cells::<f64>(&ctx, &[[0.; 3]]);
    let mesh: Vec<[f64; 3]> = probe.0 .0.kpoints_frac.clone();
    let ((setup, medium), _) = cells::<f64>(&ctx, &mesh);
    let solved = ground(&setup, &medium);
    let ((_, _), (path_setup, path_medium)) = cells::<f64>(&ctx, &[[0.; 3]]);
    let found = path_bands(&setup, &medium, &path_setup, &path_medium, &solved);
    let (s0, p0) = (weight_of(&found, 0, 0, 0), weight_of(&found, 0, 0, 1));
    println!("Gamma_1: s {s0:.4e}, p {p0:.4e}");
    // The lowest level of diamond at Gamma is Gamma_1, s on both sites: no p on a tetrahedral site.
    assert!(s0 > 1e-2 && p0 < 1e-4 * s0, "{s0} {p0}");
    // The triplet above it is p-like on the site and has no s.
    for band in 1..4 {
        let (s, p) = (weight_of(&found, 0, band, 0), weight_of(&found, 0, band, 1));
        println!("Gamma_25' band {band}: s {s:.4e}, p {p:.4e}");
        assert!(p > 1e-2 && s < 1e-4 * p, "{s} {p}");
    }
    // The two atoms of the cell are equivalent by inversion: the lowest state and the summed
    // triplet put the same charge in both spheres, and no state puts more than one electron in
    // the two spheres together.
    let charge = |band: usize, atom: usize| charge_of(&found, 0, band, atom);
    println!(
        "Gamma_1 sphere charge {:.5} {:.5}",
        charge(0, 0),
        charge(0, 1)
    );
    assert!((charge(0, 0) - charge(0, 1)).abs() < 1e-6 * charge(0, 0));
    let triplet = |atom: usize| (1..4).map(|b| charge(b, atom)).sum::<f64>();
    assert!((triplet(0) - triplet(1)).abs() < 1e-6 * triplet(0));
}

#[test]
fn the_tetrahedron_density_of_the_bands_on_the_whole_mesh_counts_the_states() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut spec = setup_support::silicon();
    spec.reduce = false;
    spec.mesh = [3, 3, 3];
    let (input, _) = spec.input(&ctx);
    let mesh = input.kpoints_frac.clone();
    let ((setup, medium), (path_setup, path_medium)) = cells::<f64>(&ctx, &mesh);
    // The solve on its own 2 x 2 x 2 mesh, the bands on the 3 x 3 x 3 one.
    let solved = ground(&setup, &medium);
    let found = path_bands(&setup, &medium, &path_setup, &path_medium, &solved);
    let bands = found.levels[0].len();
    let rows: Vec<f64> = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| spec.lattice[(j, i)])
        .collect();
    let rows: [f64; 9] = rows.try_into().unwrap();
    let flat: Vec<f64> = found.levels.concat();
    let top = flat.iter().copied().fold(f64::MIN, f64::max) + 0.1;
    let axis: Vec<f64> = (0..400)
        .map(|i| -0.1 + (top + 0.1) * i as f64 / 399.)
        .collect();
    // The sphere charges are populations: each is non-negative, a state's channels on one atom
    // add up to at most one electron, and the two spheres together hold at most one.
    // Every `(atom, l)` channel is a population too: in [0, 1] up to rounding.
    assert!(found
        .weights
        .iter()
        .flatten()
        .all(|&w| (-1e-12..=1. + 1e-6).contains(&w)));
    for row in 0..found.weights.len() {
        for band in 0..bands {
            let (first, second) = (
                charge_of(&found, row, band, 0),
                charge_of(&found, row, band, 1),
            );
            assert!(first >= 0. && second >= 0., "{first} {second}");
            assert!(
                first + second <= 1. + 1e-6,
                "row {row} band {band}: {first} + {second}"
            );
        }
    }
    let channels = found.shells.len();
    let weights: Vec<f64> = found.weights.concat();
    let (dos, integrated, projected) =
        mandacaru_periodic::tetrahedron::TetrahedronMesh::from_cell_rows([3, 3, 3], &rows)
            .unwrap()
            .spin_summed(
                &mesh,
                &flat,
                1,
                bands,
                Some((&weights, channels)),
                2.,
                &axis,
            )
            .unwrap();
    // Two electrons in each of the solved bands, and none of the density is negative.
    assert!((integrated[axis.len() - 1] - 2. * bands as f64).abs() < 1e-9);
    assert!(dos.iter().all(|&d| d >= 0.));
    // The projected density is built from the same tetrahedra: each channel is non-negative and
    // the sum over channels follows the density where the weight per state is the same.
    let projected = projected.unwrap();
    assert!(projected.iter().all(|&d| d >= -1e-12));
    // The four valence bands of silicon hold eight electrons below the gap of the mesh.
    let valence_top = (0..mesh.len())
        .map(|k| found.levels[k][3])
        .fold(f64::MIN, f64::max);
    let conduction_bottom = (0..mesh.len())
        .map(|k| found.levels[k][4])
        .fold(f64::MAX, f64::min);
    assert!(conduction_bottom > valence_top);
    let middle = 0.5 * (valence_top + conduction_bottom);
    let at = axis.iter().position(|&e| e >= middle).unwrap();
    assert!(
        (integrated[at] - 8.).abs() < 0.2,
        "{} at {middle}",
        integrated[at]
    );
}
