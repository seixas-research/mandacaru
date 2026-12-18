//! The converged state of a plane-wave spinor crystal as a file (`plane_waves::save_state`,
//! `plane_waves::load_state`) and the density of one of its states (`plane_waves::orbital_density`):
//! the two-component coefficients and the Pauli fields read back are the ones written, a run
//! started from the file converges again to its energy in a few iterations, and the densities of
//! the occupied states (the sum of the two components) add up to the density of the solve.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_spinor_state`.

use crate::plane_waves_forces::{hydrogen, options};
use crate::plane_waves_spinor_bands::pair;
use crate::setup_support::Spec;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::{parse::create_medium_setup_directed, PeriodicSetup},
    Crystal, Options,
};
use num_complex::Complex;
use std::path::PathBuf;

/// A file of this process, removed when the test ends.
struct File(PathBuf);

impl File {
    fn new(name: &str) -> Self {
        Self(
            std::env::temp_dir().join(format!("mandacaru-pw-spinor-{}-{name}", std::process::id())),
        )
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn request(cutoff: f64) -> Request {
    Request {
        cutoff,
        bands: Some(4),
        forces: false,
        stress: false,
    }
}

fn cell<R: PeriodicReal>(spec: &Spec, ctx: &Context) -> (PeriodicSetup, Crystal<R>) {
    let (input, datasets) = spec.input(ctx);
    let directions = vec![[0., 0., 1.]; input.atoms.len()];
    let setup = create_medium_setup_directed(ctx, input, directions, datasets).unwrap();
    let medium = setup.medium_in::<R>(ctx).unwrap();
    (setup, medium)
}

fn tolerances<R: PeriodicReal>() -> Options {
    if R::PRECISION == mandacaru_math::storage::Precision::Float32 {
        options(1e-5, 5e-4)
    } else {
        options(1e-9, 1e-7)
    }
}

/// Saves the solve of `spec`, reads the file back and checks every number is the one written,
/// restarts from it and returns the first and the restarted result.
fn round_trip<R: PeriodicReal>(
    spec: &Spec,
    cutoff: f64,
    name: &str,
) -> (PlaneWaveResult<R>, PlaneWaveResult<R>)
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = cell::<R>(spec, &ctx);
    let ground = plane_waves::solve(&setup, &medium, &request(cutoff), &tolerances::<R>()).unwrap();
    assert!(ground.converged);
    let file = File::new(name);
    plane_waves::save_state(
        &file.0,
        &medium,
        &request(cutoff),
        &tolerances::<R>(),
        &ground,
    )
    .unwrap();
    let start = plane_waves::load_state(
        &file.0,
        &setup,
        &medium,
        &request(cutoff),
        &tolerances::<R>(),
    )
    .unwrap();
    assert_eq!(start.states.len(), ground.states.len());
    for (a, b) in start.states.iter().zip(&ground.states) {
        assert_eq!(a.shape(), b.shape());
        assert!(
            a.iter().zip(b.iter()).all(|(x, y)| x == y),
            "a state differs"
        );
    }
    assert!(start
        .density
        .iter()
        .zip(&ground.density)
        .all(|(x, y)| x == y));
    assert!(start
        .moments
        .iter()
        .zip(&ground.moments)
        .all(|(x, y)| x == y));
    let restarted = plane_waves::solve_from(
        &setup,
        &medium,
        &request(cutoff),
        &tolerances::<R>(),
        Some(start),
    )
    .unwrap();
    (ground, restarted)
}

#[test]
fn a_saved_spinor_state_restarts_to_its_own_energy_in_a_few_iterations() {
    let cutoff = 3.;
    let spec = pair("pbe", [2, 1, 1], false, cutoff);
    let (ground, restarted) = round_trip::<f64>(&spec, cutoff, "pbe64");
    println!(
        "spinor H2 PBE f64: {} iterations from the atoms, {} from the file; energy {:.10} -> {:.10}",
        ground.iterations, restarted.iterations, ground.energy, restarted.energy
    );
    assert!(restarted.converged && restarted.iterations <= 3);
    assert!((ground.energy - restarted.energy).abs() < 1e-9);
    let (ground, restarted) = round_trip::<f32>(&spec, cutoff, "pbe32");
    println!(
        "spinor H2 PBE f32: {} -> {} iterations; energy {:.6} -> {:.6}",
        ground.iterations, restarted.iterations, ground.energy, restarted.energy
    );
    assert!(restarted.converged && restarted.iterations < ground.iterations);
    assert!((ground.energy - restarted.energy).abs() < 2e-5);
}

#[test]
fn a_saved_magnetic_spinor_state_restarts_with_its_moment() {
    let cutoff = 3.;
    let mut spec = hydrogen(cutoff, 8., &[[0., 0., 0.]]);
    spec.library = "pbe-fr";
    spec.functional = "pbe";
    spec.spinor = true;
    spec.spin = true;
    spec.moments = vec![1.];
    let (ground, restarted) = round_trip::<f64>(&spec, cutoff, "magnet64");
    println!(
        "spinor H atom: {} -> {} iterations; moment {:.6} -> {:.6}",
        ground.iterations, restarted.iterations, ground.magnetization, restarted.magnetization
    );
    assert!(restarted.converged && restarted.iterations <= 4);
    assert!((ground.energy - restarted.energy).abs() < 1e-9);
    assert!((ground.magnetization - restarted.magnetization).abs() < 1e-6);
}

#[test]
fn the_densities_of_the_occupied_spinor_states_add_up_to_the_density_of_the_solve() {
    let cutoff = 3.;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let spec = pair("pbe", [2, 1, 1], false, cutoff);
    let (setup, medium) = cell::<f64>(&spec, &ctx);
    let ground =
        plane_waves::solve(&setup, &medium, &request(cutoff), &tolerances::<f64>()).unwrap();
    assert!(ground.converged);
    let total = plane_waves::total_density(&medium, &ground);
    let mut sum = vec![0.; total.values.len()];
    for k in 0..medium.points.len() {
        for (band, &f) in ground.occupations[k].iter().enumerate() {
            if f == 0. {
                continue;
            }
            let field = plane_waves::orbital_density(
                &setup,
                &medium,
                &ground,
                &request(cutoff),
                0,
                k,
                band,
            )
            .unwrap();
            assert!(field.values.iter().all(|&v| v >= 0.));
            // One electron less the state's share of the augmentation charge, large at this cutoff.
            assert!((field.integral - 1.).abs() < 5e-2, "{}", field.integral);
            for (s, v) in sum.iter_mut().zip(&field.values) {
                *s += medium.points[k].weight * f * v;
            }
        }
    }
    let worst = sum
        .iter()
        .zip(&total.values)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let peak = total.values.iter().copied().fold(0., f64::max);
    println!("spinor H2: worst |sum of states - density| {worst:.2e} of a peak {peak:.4}");
    assert!(worst < 1e-8 * peak, "{worst} {peak}");
    assert!(
        plane_waves::orbital_density(&setup, &medium, &ground, &request(cutoff), 1, 0, 0).is_err()
    );
}

#[test]
fn hse06_a_saved_spinor_state_restarts_to_its_own_energy() {
    let cutoff = 2.5;
    let spec = pair("hse06", [2, 1, 1], false, cutoff);
    let (ground, restarted) = round_trip::<f64>(&spec, cutoff, "hse06");
    println!(
        "spinor H2 HSE06 f64: {} iterations from the atoms, {} from the file; energy {:.10} -> {:.10}",
        ground.iterations, restarted.iterations, ground.energy, restarted.energy
    );
    assert!(restarted.converged && restarted.iterations < ground.iterations);
    assert!((ground.energy - restarted.energy).abs() < 1e-8);
}
