//! The plane-wave ground state on the ranks of a group (`plane_waves::solve_on`): the k-points are
//! split in blocks, the levels are gathered and the density is the fixed-order fold of the points,
//! so the energy, the levels, the density and the moments of every rank are those of one process
//! to the bit, at any rank count and at both precisions, forces and stress included (every rank
//! forms them on the whole mesh from the gathered states). The ranks are the in-process backend.

use crate::setup_support;
use mandacaru_communications::{InProcess, Ranks, Transport};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup,
    Options,
};
use num_complex::Complex;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 6.;

/// Silicon on the whole 2 x 2 x 1 mesh (four k-points) solved on `ranks` with the context `ctx`
/// of the rank (each rank builds its own setup).
fn solved<R: PeriodicReal>(
    ctx: &Context,
    ranks: Ranks<'_>,
) -> mandacaru_math::Result<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let mut spec = setup_support::silicon();
    spec.reduce = false;
    spec.mesh = [2, 2, 1];
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF)?;
    let (input, datasets) = spec.input(ctx);
    let setup = create_medium_setup(ctx, input, datasets)?;
    let medium = setup.medium_in::<R>(ctx)?;
    let single = R::PRECISION == mandacaru_math::storage::Precision::Float32;
    let options = Options {
        tolerance: if single { 1e-5 } else { 1e-8 },
        density_tolerance: if single { 5e-4 } else { 1e-6 },
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    };
    let request = Request {
        cutoff: CUTOFF,
        bands: Some(6),
        forces: false,
        stress: false,
    };
    plane_waves::solve_on(ranks, &setup, &medium, &request, &options)
}

/// Whether two results hold the same bits: energy, levels, occupations, density and moments.
fn same_bits<R: PeriodicReal>(a: &PlaneWaveResult<R>, b: &PlaneWaveResult<R>) -> bool {
    a.iterations == b.iterations
        && a.energy == b.energy
        && a.fermi == b.fermi
        && a.eigenvalues == b.eigenvalues
        && a.occupations == b.occupations
        && a.density == b.density
        && a.moments == b.moments
}

fn on_ranks<R: PeriodicReal>(size: usize) -> Vec<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    InProcess::new(size, 1 << 30)
        .unwrap()
        .with_ranks_per_node(1)
        .unwrap()
        .with_threads_per_rank(1)
        .run(|rank| solved::<R>(rank.context(), Ranks::on(rank)))
        .unwrap()
}

fn one_process<R: PeriodicReal>() -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let result = solved::<R>(&ctx, Ranks::whole()).unwrap();
    assert!(result.converged);
    result
}

#[test]
fn every_rank_holds_the_state_of_one_process_to_the_bit() {
    let whole = one_process::<f64>();
    for size in [2, 3] {
        let results = on_ranks::<f64>(size);
        for (rank, result) in results.iter().enumerate() {
            assert!(
                same_bits(&whole, result),
                "rank {rank} of {size} differs from one process"
            );
        }
        // A rank keeps the states of its own points only: four points over `size` ranks.
        let kept: usize = results
            .iter()
            .map(|r| r.states.iter().filter(|s| s.nrows() > 0).count())
            .sum();
        assert_eq!(kept, 4, "every point is held by exactly one rank");
    }
}

#[test]
fn float32_ranks_add_in_float32_and_keep_the_bits_of_one_process() {
    let whole = one_process::<f32>();
    for result in on_ranks::<f32>(2) {
        assert!(same_bits(&whole, &result));
    }
}

#[test]
fn forces_and_stress_of_a_group_are_those_of_one_process_to_the_bit() {
    let solve_with = |ctx: &Context, ranks: Ranks<'_>| {
        let mut spec = setup_support::silicon();
        spec.reduce = false;
        spec.mesh = [2, 2, 1];
        spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF)?;
        // One atom off its site, so the forces do not vanish.
        spec.fractional[1][0] += 0.02;
        let (input, datasets) = spec.input(ctx);
        let setup = create_medium_setup(ctx, input, datasets)?;
        let medium = setup.medium_in::<f64>(ctx)?;
        let request = Request {
            cutoff: CUTOFF,
            bands: Some(6),
            forces: true,
            stress: true,
        };
        let options = Options {
            tolerance: 1e-8,
            density_tolerance: 1e-6,
            max_iterations: 80,
            width: 0.02 / EV,
            ..Options::default()
        };
        plane_waves::solve_on(ranks, &setup, &medium, &request, &options)
    };
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let whole = solve_with(&ctx, Ranks::whole()).unwrap();
    assert!(whole.converged && whole.forces.is_some() && whole.stress.is_some());
    let results = InProcess::new(2, 1 << 30)
        .unwrap()
        .with_ranks_per_node(1)
        .unwrap()
        .with_threads_per_rank(1)
        .run(|rank| solve_with(rank.context(), Ranks::on(rank)))
        .unwrap();
    for (rank, result) in results.iter().enumerate() {
        assert!(
            same_bits(&whole, result),
            "rank {rank} differs from one process"
        );
        assert_eq!(result.forces, whole.forces, "rank {rank}");
        assert_eq!(result.stress, whole.stress, "rank {rank}");
        // The states kept are those of the rank's own points again.
        assert_eq!(result.states.iter().filter(|s| s.nrows() > 0).count(), 2);
    }
}
