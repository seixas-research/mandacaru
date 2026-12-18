//! The screened hybrid HSE06 on plane waves over a k mesh the setup reduces: by time reversal alone
//! (a point without its `-k` partner stands for both) and by the operations of the space group (one
//! point per star). The exchange of a state sums over the occupied states of the whole mesh, so the
//! sources are the states of each listed point moved to every point of its star; the energy, the
//! forces and the stress of the reduced listing must be those of the whole mesh.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_hybrid_reduced`.

use crate::setup_support::{self, Spec};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    screened_exchange::ExxDivTreatment,
    setup::{parse::create_medium_setup, PeriodicSetup},
    Crystal, Options,
};
use nalgebra::Matrix3;

const EV: f64 = 27.211386245988;
/// Low on purpose: the semilocal part of HSE06 integrates a screened exchange hole at every grid
/// point of every iteration, so the grid is kept to a few thousand points.
const CUTOFF: f64 = 3.;

/// How the setup lists the mesh.
#[derive(Clone, Copy, PartialEq)]
enum Listing {
    /// Every point of the mesh.
    Whole,
    /// Halved by time reversal alone.
    TimeReversal,
    /// Reduced by the operations of the space group (and time reversal).
    SpaceGroup,
}

/// Two H atoms `separation` Bohr apart along `z` in a cubic box of 8 Bohr, on the `mesh`.
fn h2(separation: f64, mesh: [usize; 3], listing: Listing) -> Spec {
    let side = 8.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "hse06";
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    spec.mesh = mesh;
    spec.reduce = listing != Listing::Whole;
    spec.symbols = vec!["H", "H"];
    spec.fractional = vec![
        [0.5, 0.5, 0.5 - 0.5 * separation / side],
        [0.5, 0.5, 0.5 + 0.5 * separation / side],
    ];
    spec.moments = vec![0.; 2];
    spec
}

fn medium<R: mandacaru_math::Real>(
    ctx: &Context,
    spec: &Spec,
    listing: Listing,
) -> (PeriodicSetup, Crystal<R>) {
    let (mut input, datasets) = spec.input(ctx);
    input.symmetry = listing == Listing::SpaceGroup;
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let crystal = setup.medium_in::<R>(ctx).unwrap();
    (setup, crystal)
}

fn options(tolerance: f64) -> Options {
    Options {
        tolerance,
        density_tolerance: 100. * tolerance,
        max_iterations: 80,
        width: 0.02 / EV,
        exxdiv_treatment: ExxDivTreatment::GygiBaldereschi,
        ..Options::default()
    }
}

fn solve<R: PeriodicReal>(
    setup: &PeriodicSetup,
    crystal: &Crystal<R>,
    bands: Option<usize>,
    derivatives: bool,
    tolerance: f64,
) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let request = Request {
        cutoff: CUTOFF,
        bands,
        forces: derivatives,
        stress: derivatives,
    };
    let result = plane_waves::solve(setup, crystal, &request, &options(tolerance)).unwrap();
    assert!(result.converged, "the hybrid SCF did not converge");
    result
}

/// The largest difference between two sets of numbers.
fn spread(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}

fn flat<R: PeriodicReal>(forces: &[[R; 3]]) -> Vec<f64> {
    forces.iter().flatten().map(|f| f.report()).collect()
}

fn tensor<R: PeriodicReal>(stress: &[[R; 3]; 3]) -> Vec<f64> {
    stress.iter().flatten().map(|s| s.report()).collect()
}

/// The reduced listing against the whole mesh: the same energy, exchange energy, levels, forces and
/// stress, to `bounds = (energy, force, stress)`.
fn assert_the_same<R: PeriodicReal>(
    whole: &PlaneWaveResult<R>,
    reduced: &PlaneWaveResult<R>,
    bounds: (f64, f64, f64),
) {
    let energy = (whole.energy.report() - reduced.energy.report()).abs();
    let exchange = (whole.exchange_energy.report() - reduced.exchange_energy.report()).abs();
    let force = spread(
        &flat(whole.forces.as_ref().unwrap()),
        &flat(reduced.forces.as_ref().unwrap()),
    );
    let stress = spread(
        &tensor(whole.stress.as_ref().unwrap()),
        &tensor(reduced.stress.as_ref().unwrap()),
    );
    println!(
        "{} -> {} k-points: energy {energy:.2e} Ha, exchange {exchange:.2e} Ha, force {force:.2e} Ha/Bohr, stress {stress:.2e} Ha/Bohr^3",
        whole.plane_waves.len(),
        reduced.plane_waves.len()
    );
    assert!(reduced.plane_waves.len() < whole.plane_waves.len());
    assert!(
        energy < bounds.0 && exchange < bounds.0,
        "{energy} {exchange}"
    );
    assert!(force < bounds.1, "{force}");
    assert!(stress < bounds.2, "{stress}");
}

/// The whole mesh and the listing `reduced` of the stretched H2 box on `mesh`, with forces and
/// stress, at the precision `R`.
fn against_the_whole<R: PeriodicReal>(
    mesh: [usize; 3],
    reduced: Listing,
    tolerance: f64,
    bounds: (f64, f64, f64),
) where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let spec = h2(1.9, mesh, reduced);
    let (setup, crystal) = medium::<R>(&ctx, &h2(1.9, mesh, Listing::Whole), Listing::Whole);
    let whole = solve(&setup, &crystal, Some(2), true, tolerance);
    let (setup, crystal) = medium::<R>(&ctx, &spec, reduced);
    if reduced == Listing::SpaceGroup {
        assert!(crystal.permutations.len() > 1, "the group reduces the mesh");
    }
    let reduced = solve(&setup, &crystal, Some(2), true, tolerance);
    assert_the_same(&whole, &reduced, bounds);
}

#[test]
fn hse06_on_a_mesh_reduced_by_the_space_group_gives_the_whole_mesh_energy_forces_and_stress() {
    against_the_whole::<f64>([2, 2, 1], Listing::SpaceGroup, 1e-7, (1e-6, 1e-5, 1e-6));
}

#[test]
fn hse06_on_a_mesh_halved_by_time_reversal_gives_the_whole_mesh_energy_forces_and_stress() {
    // 3 x 1 x 1 lists 0 and +1/3; the state at -1/3 is the time-reversed one.
    against_the_whole::<f64>([3, 1, 1], Listing::TimeReversal, 1e-7, (1e-6, 1e-5, 1e-6));
}

#[test]
fn hse06_on_a_reduced_mesh_at_single_precision_follows_the_whole_mesh() {
    against_the_whole::<f32>([2, 2, 1], Listing::SpaceGroup, 1e-4, (2e-3, 2e-3, 2e-5));
}

/// The energy and exchange energy of a cell on its whole 2 x 2 x 2 mesh and on the mesh the space
/// group reduces it to, with the census of how the images of the reduced one were reached.
fn cell_against_the_whole(
    spec: &Spec,
    cutoff: f64,
    bands: usize,
) -> mandacaru_periodic::ImageCensus {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let request = Request {
        cutoff,
        bands: Some(bands),
        forces: false,
        stress: false,
    };
    let run = |listing: Listing| {
        let mut spec = spec.clone();
        spec.reduce = listing != Listing::Whole;
        let (setup, crystal) = medium::<f64>(&ctx, &spec, listing);
        let census = (listing == Listing::SpaceGroup).then(|| crystal.image_census().unwrap());
        let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-7)).unwrap();
        assert!(result.converged);
        (result, census)
    };
    let (whole, _) = run(Listing::Whole);
    let (reduced, census) = run(Listing::SpaceGroup);
    let census = census.unwrap();
    let energy = (whole.energy - reduced.energy).abs();
    let exchange = (whole.exchange_energy - reduced.exchange_energy).abs();
    println!(
        "{} -> {} k-points, images {census:?}: energy {energy:.2e} Ha, exchange {exchange:.2e} Ha",
        whole.plane_waves.len(),
        reduced.plane_waves.len()
    );
    assert!(reduced.plane_waves.len() < whole.plane_waves.len());
    assert!(energy < 1e-6 && exchange < 1e-6, "{energy} {exchange}");
    census
}

/// Silicon (two atoms) on the whole 2 x 2 x 2 mesh and on the 3 points the space group reduces it
/// to: images whose atoms land in another cell.
#[test]
fn hse06_silicon_on_a_mesh_reduced_by_the_space_group_gives_the_whole_mesh_energy() {
    let cutoff = 3.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "hse06";
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    let census = cell_against_the_whole(&spec, cutoff, 5);
    assert!(census.with_lattice_shift > 0);
}

/// Hexagonal-close-packed helium (an insulator, so the hybrid SCF is easy): the screw axis of the group translates by half the `c` axis, so
/// the images of its stars carry a phase `exp(-i k . R^-1 t)` the rotation must apply.
#[test]
fn hse06_on_a_mesh_reduced_by_a_group_with_a_screw_axis_gives_the_whole_mesh_energy() {
    let cutoff = 3.;
    let (a, c) = (4.2, 6.8);
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "hse06";
    spec.lattice = Matrix3::from_columns(&[
        nalgebra::Vector3::new(a, 0., 0.),
        nalgebra::Vector3::new(-0.5 * a, 0.5 * 3f64.sqrt() * a, 0.),
        nalgebra::Vector3::new(0., 0., c),
    ]);
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    spec.symbols = vec!["He", "He"];
    spec.fractional = vec![[1. / 3., 2. / 3., 0.25], [2. / 3., 1. / 3., 0.75]];
    spec.moments = vec![0.; 2];
    let census = cell_against_the_whole(&spec, cutoff, 3);
    assert!(census.by_translation > 0 && census.nontrivial_phase > 0);
}
