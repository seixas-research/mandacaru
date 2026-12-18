//! The screened hybrid HSE06 on the ranks of a group (`plane_waves::solve_on`): every rank applies
//! the exact exchange to the targets of its own k-points from the states of every point, the
//! energy is the fixed-order fold of the points', and the forces, the stress, the state file and
//! the band path are formed from the gathered states, so every rank holds the numbers of one
//! process to the bit, at any rank count and at both precisions. The ranks are the in-process
//! backend.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_hybrid_ranks`.

use crate::setup_support::{self, Spec};
use mandacaru_communications::{InProcess, Ranks, Transport};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, Ground, PathBands, PlaneWaveResult, Request},
    real::PeriodicReal,
    screened_exchange::ExxDivTreatment,
    setup::{parse::create_medium_setup, PeriodicSetup},
    Crystal, Options,
};
use nalgebra::Matrix3;
use num_complex::Complex;
use std::path::PathBuf;

const EV: f64 = 27.211386245988;
/// Low on purpose: the semilocal part of HSE06 integrates a screened exchange hole at every grid
/// point of every iteration.
const CUTOFF: f64 = 3.;

/// Two H atoms 1.9 Bohr apart along `z` in a cubic box of 8 Bohr on the whole mesh `[3, 1, 1]`
/// (three k-points, so two and three ranks split them unevenly and evenly).
fn h2() -> Spec {
    let side = 8.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "hse06";
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    spec.mesh = [3, 1, 1];
    spec.reduce = false;
    spec.symbols = vec!["H", "H"];
    spec.fractional = vec![
        [0.5, 0.5, 0.5 - 0.5 * 1.9 / side],
        [0.5, 0.5, 0.5 + 0.5 * 1.9 / side],
    ];
    spec.moments = vec![0.; 2];
    spec
}

fn options<R: PeriodicReal>() -> Options {
    let single = R::PRECISION == mandacaru_math::storage::Precision::Float32;
    let tolerance = if single { 1e-5 } else { 1e-8 };
    Options {
        tolerance,
        density_tolerance: 100. * tolerance,
        max_iterations: 80,
        width: 0.02 / EV,
        exxdiv_treatment: ExxDivTreatment::GygiBaldereschi,
        ..Options::default()
    }
}

fn request(derivatives: bool) -> Request {
    Request {
        cutoff: CUTOFF,
        bands: Some(3),
        forces: derivatives,
        stress: derivatives,
    }
}

fn cell<R: PeriodicReal>(ctx: &Context) -> (PeriodicSetup, Crystal<R>) {
    let (input, datasets) = h2().input(ctx);
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<R>(ctx).unwrap();
    (setup, medium)
}

/// A file of this process, removed when the test ends.
struct File(PathBuf);

impl File {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("mandacaru-pw-ranks-{}-{name}", std::process::id())))
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn on_ranks<T: Send>(
    size: usize,
    work: impl Fn(&dyn Transport, Ranks<'_>) -> mandacaru_math::Result<T> + Sync,
) -> Vec<T> {
    InProcess::new(size, 1 << 30)
        .unwrap()
        .with_ranks_per_node(1)
        .unwrap()
        .with_threads_per_rank(1)
        .run(|rank| work(rank, Ranks::on(rank)))
        .unwrap()
}

/// Whether two results hold the same bits.
fn same_bits<R: PeriodicReal>(a: &PlaneWaveResult<R>, b: &PlaneWaveResult<R>) -> bool {
    a.iterations == b.iterations
        && a.energy == b.energy
        && a.exchange_energy == b.exchange_energy
        && a.fermi == b.fermi
        && a.eigenvalues == b.eigenvalues
        && a.occupations == b.occupations
        && a.density == b.density
        && a.moments == b.moments
        && a.forces == b.forces
        && a.stress == b.stress
}

fn group_solve<R: PeriodicReal>(size: usize, derivatives: bool) -> Vec<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    on_ranks(size, |rank, ranks| {
        let (setup, medium) = cell::<R>(rank.context());
        plane_waves::solve_on(
            ranks,
            &setup,
            &medium,
            &request(derivatives),
            &options::<R>(),
        )
    })
}

fn whole_solve<R: PeriodicReal>(derivatives: bool) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = cell::<R>(&ctx);
    let result =
        plane_waves::solve(&setup, &medium, &request(derivatives), &options::<R>()).unwrap();
    assert!(result.converged);
    result
}

#[test]
fn hse06_energy_forces_and_stress_on_two_and_three_ranks_are_those_of_one_process_to_the_bit() {
    let whole = whole_solve::<f64>(true);
    println!(
        "HSE06 H2 [3,1,1], one process: {} iterations, E {:.10}, exchange {:.8}",
        whole.iterations, whole.energy, whole.exchange_energy
    );
    assert!(whole.forces.is_some() && whole.stress.is_some());
    for size in [2, 3] {
        let results = group_solve::<f64>(size, true);
        for (rank, result) in results.iter().enumerate() {
            assert!(
                same_bits(&whole, result),
                "rank {rank} of {size} differs from one process"
            );
            // The states a rank keeps are those of its own points, again after the forces.
            let kept = result.states.iter().filter(|s| s.nrows() > 0).count();
            assert_eq!(kept, medium_block(size, rank, 3), "rank {rank} of {size}");
        }
    }
}

/// The k-points rank `rank` of `size` owns of `points` (`Ranks::block`: contiguous, the first ranks
/// one more).
fn medium_block(size: usize, rank: usize, points: usize) -> usize {
    let (each, extra) = (points / size, points % size);
    each + usize::from(rank < extra)
}

#[test]
fn hse06_on_two_ranks_at_single_precision_keeps_the_bits_of_one_process() {
    let whole = whole_solve::<f32>(true);
    for result in group_solve::<f32>(2, true) {
        assert!(same_bits(&whole, &result));
    }
}

#[test]
fn a_hybrid_state_saved_by_two_ranks_is_the_file_of_one_process_and_restarts_in_a_few_iterations() {
    let whole_file = File::new("whole");
    let group_file = File::new("group");
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = cell::<f64>(&ctx);
    let ground = plane_waves::solve(&setup, &medium, &request(false), &options::<f64>()).unwrap();
    plane_waves::save_state(
        &whole_file.0,
        &medium,
        &request(false),
        &options::<f64>(),
        &ground,
    )
    .unwrap();
    on_ranks(2, |rank, ranks| {
        let (setup, medium) = cell::<f64>(rank.context());
        let solved =
            plane_waves::solve_on(ranks, &setup, &medium, &request(false), &options::<f64>())?;
        plane_waves::save_state_on(
            ranks,
            &group_file.0,
            &setup,
            &medium,
            &request(false),
            &options::<f64>(),
            &solved,
        )
    });
    let (a, b) = (
        std::fs::read(&whole_file.0).unwrap(),
        std::fs::read(&group_file.0).unwrap(),
    );
    assert!(
        a == b,
        "the files differ ({} and {} bytes)",
        a.len(),
        b.len()
    );
    // Every rank starts from the file and keeps its own points.
    let restarted = on_ranks(2, |rank, ranks| {
        let (setup, medium) = cell::<f64>(rank.context());
        let start = plane_waves::load_state(
            &group_file.0,
            &setup,
            &medium,
            &request(false),
            &options::<f64>(),
        )?;
        plane_waves::solve_from_on(
            ranks,
            &setup,
            &medium,
            &request(false),
            &options::<f64>(),
            Some(start),
        )
    });
    let start = plane_waves::load_state(
        &whole_file.0,
        &setup,
        &medium,
        &request(false),
        &options::<f64>(),
    )
    .unwrap();
    let again = plane_waves::solve_from(
        &setup,
        &medium,
        &request(false),
        &options::<f64>(),
        Some(start),
    )
    .unwrap();
    println!(
        "HSE06 H2: {} iterations from the atoms, {} from the file on one process, {} on two ranks",
        ground.iterations, again.iterations, restarted[0].iterations
    );
    assert!(again.converged && again.iterations < ground.iterations);
    for result in &restarted {
        assert!(same_bits(&again, result));
    }
}

#[test]
fn hse06_bands_of_a_group_are_the_bands_of_one_process_to_the_bit() {
    let line: Vec<[f64; 3]> = (0..3).map(|i| [0.5 * i as f64 / 2., 0., 0.]).collect();
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let path_of = |ctx: &Context,
                   ranks: Ranks<'_>,
                   solved: &PlaneWaveResult<f64>,
                   setup: &PeriodicSetup,
                   medium: &Crystal<f64>|
     -> PathBands<f64> {
        let (mut input, datasets) = h2().input(ctx);
        input.mesh = None;
        input.symmetry = false;
        input.weights = vec![1. / line.len() as f64; line.len()];
        input.kpoints_frac = line.clone();
        let path_setup = create_medium_setup(ctx, input, datasets)
            .unwrap()
            .with_exchange_targets();
        let path_medium = path_setup.medium_in::<f64>(ctx).unwrap();
        let options = options::<f64>();
        plane_waves::bands_on(
            ranks,
            &path_setup,
            &path_medium,
            &Ground {
                setup,
                medium,
                result: solved,
                options: &options,
            },
            &request(false),
        )
        .unwrap()
    };
    let (setup, medium) = cell::<f64>(&ctx);
    let ground = plane_waves::solve(&setup, &medium, &request(false), &options::<f64>()).unwrap();
    let whole = path_of(&ctx, Ranks::whole(), &ground, &setup, &medium);
    let grouped = on_ranks(2, |rank, ranks| {
        let (setup, medium) = cell::<f64>(rank.context());
        let solved =
            plane_waves::solve_on(ranks, &setup, &medium, &request(false), &options::<f64>())?;
        Ok(path_of(rank.context(), ranks, &solved, &setup, &medium))
    });
    for found in &grouped {
        assert!(found.levels == whole.levels, "the levels differ");
        assert!(found.weights == whole.weights, "the weights differ");
    }
    println!(
        "HSE06 H2 path on {} points: levels of two ranks equal one process's to the bit",
        line.len()
    );
}
