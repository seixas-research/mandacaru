//! The k-point lanes of the plane-wave eigensolver: a layout with several `kpts` lanes solves the
//! k-points of every iteration on separate workers, and the converged state is the same to the bit
//! as on one lane (every k-point's eigenproblem is independent and the density is summed in the
//! order of the points).

use crate::setup_support;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup,
    Options,
};
use num_complex::Complex;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 8.;

/// Silicon on the whole 2 x 2 x 2 mesh (eight k-points) solved in a context of `kpts` lanes.
fn solved<R: PeriodicReal>(kpts: usize) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(1), 1 << 30)
        .unwrap()
        .with_layout(kpts, 1)
        .unwrap();
    // The layout is in force: the eight k-points run on `kpts` lanes.
    assert_eq!(ctx.lanes(mandacaru_math::Level::Kpts, 8), kpts);
    let mut spec = setup_support::silicon();
    spec.reduce = false;
    spec.mesh = [2, 2, 2];
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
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
        bands: Some(8),
        forces: false,
        stress: false,
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    assert!(result.converged);
    result
}

/// Whether two results hold the same bits: energy, levels, density, moments and states.
fn same_bits<R: PeriodicReal>(a: &PlaneWaveResult<R>, b: &PlaneWaveResult<R>) -> bool {
    a.iterations == b.iterations
        && a.energy == b.energy
        && a.eigenvalues == b.eigenvalues
        && a.density == b.density
        && a.moments == b.moments
        && a.states.len() == b.states.len()
        && a.states.iter().zip(&b.states).all(|(x, y)| x == y)
}

#[test]
fn four_k_point_lanes_give_the_bits_of_one() {
    let one = solved::<f64>(1);
    let four = solved::<f64>(4);
    println!(
        "Si f64: {} iterations, E = {:.12} Ha; four lanes: E = {:.12} Ha",
        one.iterations, one.energy, four.energy
    );
    assert!(same_bits(&one, &four));
}

#[test]
fn float32_k_point_lanes_give_the_bits_of_one() {
    let one = solved::<f32>(1);
    let two = solved::<f32>(2);
    println!(
        "Si f32: {} iterations, E = {:.6} Ha; two lanes: E = {:.6} Ha",
        one.iterations, one.energy, two.energy
    );
    assert!(same_bits(&one, &two));
}
