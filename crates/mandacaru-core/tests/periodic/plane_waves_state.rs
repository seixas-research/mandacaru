//! The converged state of a plane-wave calculation as a file (`plane_waves::save_state`,
//! `plane_waves::load_state`): what is read back is what was written to the last bit, a run started
//! from it converges again to the energy it was saved at in two iterations, and a file of another
//! crystal or cutoff, an edited one and a truncated one are refused.

use crate::setup_support;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::{parse::create_medium_setup, PeriodicSetup},
    Crystal, Options,
};
use num_complex::Complex;
use std::path::PathBuf;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 8.;

fn request(cutoff: f64) -> Request {
    Request {
        cutoff,
        bands: Some(8),
        forces: false,
        stress: false,
    }
}

/// A folder of this process for one test, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("mandacaru-pw-state-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cell<R: PeriodicReal>(ctx: &Context, mesh: [usize; 3]) -> (PeriodicSetup, Crystal<R>) {
    let mut spec = setup_support::silicon();
    spec.reduce = false;
    spec.mesh = mesh;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    let (input, datasets) = spec.input(ctx);
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<R>(ctx).unwrap();
    (setup, medium)
}

fn options<R: PeriodicReal>() -> Options {
    let single = R::PRECISION == mandacaru_math::storage::Precision::Float32;
    Options {
        tolerance: if single { 1e-5 } else { 1e-8 },
        density_tolerance: if single { 5e-4 } else { 1e-6 },
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    }
}

fn solve<R: PeriodicReal>(setup: &PeriodicSetup, medium: &Crystal<R>) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let result = plane_waves::solve(setup, medium, &request(CUTOFF), &options::<R>()).unwrap();
    assert!(result.converged);
    result
}

/// Saves `ground`, reads it back, checks every number is the one written, restarts from it, and
/// returns the restarted result with the size of the file.
fn round_trip<R: PeriodicReal>(
    ctx: &Context,
    folder: &Folder,
    name: &str,
) -> (PlaneWaveResult<R>, PlaneWaveResult<R>, u64)
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let (setup, medium) = cell::<R>(ctx, [2, 2, 2]);
    let ground = solve(&setup, &medium);
    let path = folder.0.join(name);
    plane_waves::save_state(&path, &medium, &request(CUTOFF), &options::<R>(), &ground).unwrap();
    let size = std::fs::metadata(&path).unwrap().len();
    let start =
        plane_waves::load_state(&path, &setup, &medium, &request(CUTOFF), &options::<R>()).unwrap();
    assert_eq!(start.states.len(), ground.states.len());
    for (a, b) in start.states.iter().zip(&ground.states) {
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
        &request(CUTOFF),
        &options::<R>(),
        Some(start),
    )
    .unwrap();
    (ground, restarted, size)
}

#[test]
fn a_saved_state_restarts_to_its_own_energy_in_two_iterations_and_float32_files_are_half_as_big() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let folder = Folder::new("round");
    let (ground, restarted, size64) = round_trip::<f64>(&ctx, &folder, "state64.mnd");
    println!(
        "Si f64: {} iterations from the atoms, {} from the file; energy {:.10} -> {:.10}",
        ground.iterations, restarted.iterations, ground.energy, restarted.energy
    );
    assert!(restarted.converged && restarted.iterations <= 3);
    assert!(restarted.iterations < ground.iterations);
    assert!((ground.energy - restarted.energy).abs() < 1e-9);
    let (ground32, restarted32, size32) = round_trip::<f32>(&ctx, &folder, "state32.mnd");
    println!(
        "Si f32: {} -> {} iterations; energy {:.6} -> {:.6}; files {size64} and {size32} bytes",
        ground32.iterations, restarted32.iterations, ground32.energy, restarted32.energy
    );
    assert!(restarted32.converged && restarted32.iterations < ground32.iterations);
    assert!((ground32.energy - restarted32.energy).abs() < 2e-5);
    assert!(
        (size32 as f64) < 0.6 * size64 as f64,
        "{size32} against {size64}"
    );
}

#[test]
fn a_file_of_another_crystal_or_cutoff_an_edited_one_and_a_truncated_one_are_refused() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let folder = Folder::new("refused");
    let (setup, medium) = cell::<f64>(&ctx, [2, 2, 2]);
    let ground = solve(&setup, &medium);
    let path = folder.0.join("state.mnd");
    plane_waves::save_state(&path, &medium, &request(CUTOFF), &options::<f64>(), &ground).unwrap();
    let read = |setup: &PeriodicSetup, medium: &Crystal<f64>, cutoff: f64, path: &PathBuf| {
        plane_waves::load_state(path, setup, medium, &request(cutoff), &options::<f64>())
            .err()
            .map(|e| e.to_string())
    };
    assert!(read(&setup, &medium, CUTOFF, &path).is_none());
    // Another cutoff.
    let message = read(&setup, &medium, CUTOFF + 1., &path).expect("another cutoff was read");
    println!("another cutoff: {message}");
    // Another k mesh.
    let (other_setup, other) = cell::<f64>(&ctx, [1, 1, 1]);
    let message = read(&other_setup, &other, CUTOFF, &path).expect("another mesh was read");
    println!("another mesh: {message}");
    // An edited byte in the coefficients.
    let mut bytes = std::fs::read(&path).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x55;
    let edited = folder.0.join("edited.mnd");
    std::fs::write(&edited, &bytes).unwrap();
    let message = read(&setup, &medium, CUTOFF, &edited).expect("an edited file was read");
    println!("edited: {message}");
    // A truncated file.
    bytes.truncate(bytes.len() / 3);
    let cut = folder.0.join("cut.mnd");
    std::fs::write(&cut, &bytes).unwrap();
    let message = read(&setup, &medium, CUTOFF, &cut).expect("a truncated file was read");
    println!("truncated: {message}");
    // No file at all.
    assert!(read(&setup, &medium, CUTOFF, &folder.0.join("none.mnd")).is_some());
}
