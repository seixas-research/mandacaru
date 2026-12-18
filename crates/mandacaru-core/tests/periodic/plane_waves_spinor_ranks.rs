//! A spinor crystal (a fully relativistic set) on the ranks of a group (`plane_waves::solve_on`):
//! every rank solves the two-component states of its own k-points, the density sums fold in point
//! order, and the moment, the exchange of a hybrid, the forces, the stress, the state file and the
//! band path are formed from the gathered states, so every rank holds the numbers of one process to
//! the bit, at any rank count and at both precisions. The ranks are the in-process backend.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_spinor_ranks`.

use crate::plane_waves_forces::{hydrogen, options};
use crate::plane_waves_spinor_bands::pair;
use crate::setup_support::Spec;
use mandacaru_communications::{InProcess, Ranks, Transport};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, Ground, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::{parse::create_medium_setup_directed, PeriodicSetup},
    Crystal, Options,
};
use num_complex::Complex;
use std::path::PathBuf;

fn request(cutoff: f64, derivatives: bool) -> Request {
    Request {
        cutoff,
        bands: Some(4),
        forces: derivatives,
        stress: derivatives,
    }
}

fn tolerances<R: PeriodicReal>() -> Options {
    if R::PRECISION == mandacaru_math::storage::Precision::Float32 {
        options(1e-5, 5e-4)
    } else {
        options(1e-9, 1e-7)
    }
}

fn cell<R: PeriodicReal>(spec: &Spec, ctx: &Context) -> (PeriodicSetup, Crystal<R>) {
    let (input, datasets) = spec.input(ctx);
    let directions = vec![[0., 0., 1.]; input.atoms.len()];
    let setup = create_medium_setup_directed(ctx, input, directions, datasets).unwrap();
    let medium = setup.medium_in::<R>(ctx).unwrap();
    (setup, medium)
}

struct File(PathBuf);

impl File {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "mandacaru-pw-spinor-ranks-{}-{name}",
            std::process::id()
        )))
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

fn same_bits<R: PeriodicReal>(a: &PlaneWaveResult<R>, b: &PlaneWaveResult<R>) -> bool {
    a.iterations == b.iterations
        && a.energy == b.energy
        && a.exchange_energy == b.exchange_energy
        && a.magnetization == b.magnetization
        && a.fermi == b.fermi
        && a.eigenvalues == b.eigenvalues
        && a.occupations == b.occupations
        && a.density == b.density
        && a.moments == b.moments
        && a.forces == b.forces
        && a.stress == b.stress
}

fn whole_and_groups<R: PeriodicReal>(
    spec: &Spec,
    cutoff: f64,
    derivatives: bool,
    sizes: &[usize],
) -> (PlaneWaveResult<R>, Vec<(usize, Vec<PlaneWaveResult<R>>)>)
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = cell::<R>(spec, &ctx);
    let whole = plane_waves::solve(
        &setup,
        &medium,
        &request(cutoff, derivatives),
        &tolerances::<R>(),
    )
    .unwrap();
    assert!(whole.converged);
    let groups = sizes
        .iter()
        .map(|&size| {
            let results = on_ranks(size, |rank, ranks| {
                let (setup, medium) = cell::<R>(spec, rank.context());
                plane_waves::solve_on(
                    ranks,
                    &setup,
                    &medium,
                    &request(cutoff, derivatives),
                    &tolerances::<R>(),
                )
            });
            (size, results)
        })
        .collect();
    (whole, groups)
}

fn kept(result: &PlaneWaveResult<f64>) -> usize {
    result.states.iter().filter(|s| s.nrows() > 0).count()
}

#[test]
fn spinor_energy_forces_and_stress_on_two_and_three_ranks_are_those_of_one_process_to_the_bit() {
    let spec = pair("pbe", [3, 1, 1], false, 3.);
    let (whole, groups) = whole_and_groups::<f64>(&spec, 3., true, &[2, 3]);
    assert!(whole.forces.is_some() && whole.stress.is_some());
    for (size, results) in groups {
        for (rank, result) in results.iter().enumerate() {
            assert!(same_bits(&whole, result), "rank {rank} of {size} differs");
        }
        // A rank keeps its own points (3 points over `size` ranks), again after the derivatives.
        assert_eq!(results.iter().map(kept).sum::<usize>(), 3);
    }
}

#[test]
fn spinor_on_two_ranks_at_single_precision_keeps_the_bits_of_one_process() {
    let spec = pair("pbe", [3, 1, 1], false, 3.);
    let (whole, groups) = whole_and_groups::<f32>(&spec, 3., true, &[2]);
    for (_, results) in groups {
        for result in &results {
            assert!(same_bits(&whole, result));
        }
    }
}

#[test]
fn a_spinor_magnet_on_two_ranks_has_the_energy_and_moment_of_one_process_to_the_bit() {
    let cutoff = 3.;
    let mut spec = hydrogen(cutoff, 8., &[[0., 0., 0.]]);
    spec.library = "pbe-fr";
    spec.functional = "pbe";
    spec.spinor = true;
    spec.spin = true;
    spec.moments = vec![1.];
    spec.mesh = [3, 1, 1];
    let (whole, groups) = whole_and_groups::<f64>(&spec, cutoff, true, &[2]);
    assert!(whole.magnetization > 0.99);
    for (_, results) in groups {
        for result in &results {
            assert!(same_bits(&whole, result));
        }
    }
}

#[test]
fn hse06_spinor_on_two_ranks_has_the_energy_forces_and_stress_of_one_process_to_the_bit() {
    let spec = pair("hse06", [3, 1, 1], false, 2.5);
    let (whole, groups) = whole_and_groups::<f64>(&spec, 2.5, true, &[2]);
    println!(
        "spinor HSE06 H2 [3,1,1]: {} iterations, E {:.10}, exchange {:.8}",
        whole.iterations, whole.energy, whole.exchange_energy
    );
    assert!(whole.exchange_energy < 0.);
    for (_, results) in groups {
        for result in &results {
            assert!(same_bits(&whole, result));
        }
    }
}

#[test]
fn a_spinor_state_saved_by_two_ranks_is_the_file_of_one_process_and_the_path_is_the_same() {
    let cutoff = 2.5;
    let spec = pair("hse06", [3, 1, 1], false, cutoff);
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = cell::<f64>(&spec, &ctx);
    let ground = plane_waves::solve(
        &setup,
        &medium,
        &request(cutoff, false),
        &tolerances::<f64>(),
    )
    .unwrap();
    let whole_file = File::new("whole");
    let group_file = File::new("group");
    plane_waves::save_state(
        &whole_file.0,
        &medium,
        &request(cutoff, false),
        &tolerances::<f64>(),
        &ground,
    )
    .unwrap();
    // The path: two points off the mesh, from the solve's own states on one process.
    let line = [[0., 0., 0.], [0.25, 0., 0.]];
    let path_of = |ctx: &Context,
                   ranks: Ranks<'_>,
                   solved: &PlaneWaveResult<f64>,
                   setup: &PeriodicSetup,
                   medium: &Crystal<f64>| {
        let (mut input, datasets) = spec.input(ctx);
        input.mesh = None;
        input.symmetry = false;
        input.weights = vec![0.5; 2];
        input.kpoints_frac = line.to_vec();
        let directions = vec![[0., 0., 1.]; input.atoms.len()];
        let path_setup = create_medium_setup_directed(ctx, input, directions, datasets)
            .unwrap()
            .with_exchange_targets();
        let path_medium = path_setup.medium_in::<f64>(ctx).unwrap();
        let options = tolerances::<f64>();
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
            &request(cutoff, false),
        )
        .unwrap()
    };
    let whole_path = path_of(&ctx, Ranks::whole(), &ground, &setup, &medium);
    let grouped = on_ranks(2, |rank, ranks| {
        let (setup, medium) = cell::<f64>(&spec, rank.context());
        let solved = plane_waves::solve_on(
            ranks,
            &setup,
            &medium,
            &request(cutoff, false),
            &tolerances::<f64>(),
        )?;
        plane_waves::save_state_on(
            ranks,
            &group_file.0,
            &setup,
            &medium,
            &request(cutoff, false),
            &tolerances::<f64>(),
            &solved,
        )?;
        Ok(path_of(rank.context(), ranks, &solved, &setup, &medium))
    });
    assert!(
        std::fs::read(&whole_file.0).unwrap() == std::fs::read(&group_file.0).unwrap(),
        "the state files differ"
    );
    for found in &grouped {
        assert!(found.levels == whole_path.levels, "the path levels differ");
        assert!(
            found.weights == whole_path.weights,
            "the path weights differ"
        );
    }
    // The file restarts a group in a few iterations, with the numbers of one process.
    let restarted = on_ranks(2, |rank, ranks| {
        let (setup, medium) = cell::<f64>(&spec, rank.context());
        let start = plane_waves::load_state(
            &group_file.0,
            &setup,
            &medium,
            &request(cutoff, false),
            &tolerances::<f64>(),
        )?;
        plane_waves::solve_from_on(
            ranks,
            &setup,
            &medium,
            &request(cutoff, false),
            &tolerances::<f64>(),
            Some(start),
        )
    });
    let start = plane_waves::load_state(
        &whole_file.0,
        &setup,
        &medium,
        &request(cutoff, false),
        &tolerances::<f64>(),
    )
    .unwrap();
    let again = plane_waves::solve_from(
        &setup,
        &medium,
        &request(cutoff, false),
        &tolerances::<f64>(),
        Some(start),
    )
    .unwrap();
    println!(
        "spinor HSE06: {} iterations from the atoms, {} from the file",
        ground.iterations, again.iterations
    );
    assert!(again.converged && again.iterations < ground.iterations);
    for result in &restarted {
        assert!(same_bits(&again, result));
    }
}
