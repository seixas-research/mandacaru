//! The orbital crystal against the plane waves of the same request: with the Fourier filter of the
//! basis pinned at the kinetic-energy cutoff of the plane waves, every orbital is a combination of
//! the plane waves of that sphere, so the orbital energy lies on or above the plane-wave energy
//! (the variational bound), and it converges in the density grid to the energy of its own basis,
//! not to the plane-wave one. The default filter (`input.filter_cutoff = None`) is the Nyquist
//! wave vector of the grid: it grows with the grid, and a dataset whose partial waves keep kinetic
//! energy above it lowers the energy with every refinement, which is a larger basis and not a
//! grid error (the plane waves of the same dataset fall as the cutoff grows, the same way).

use crate::setup_support::{self, Spec};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, Request},
    setup::parse::{create_medium_setup, create_setup},
    Options,
};

/// The plane-wave cutoff (Hartree) and the pinned Gaussian ion width (Bohr) of every run.
const CUTOFF: f64 = 9.;
const SIGMA: f64 = 0.6;

fn options() -> Options {
    Options {
        tolerance: 1e-9,
        density_tolerance: 1e-7,
        max_iterations: 80,
        width: 0.02 / 27.211386245988,
        ..Options::default()
    }
}

/// Silicon at Gamma on a grid of `n` points per axis, in the basis `size`.
fn silicon(n: usize, size: &'static str) -> Spec {
    let mut spec = setup_support::silicon();
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.grid = [n; 3];
    spec.basis = size;
    spec
}

/// The orbital energy (Hartree) with the filter pinned at the wave vector of `CUTOFF`.
fn orbital(ctx: &Context, n: usize, size: &'static str) -> f64 {
    let (mut input, datasets) = silicon(n, size).input(ctx);
    input.sigma = Some(SIGMA);
    input.filter_cutoff = Some((2. * CUTOFF).sqrt());
    let crystal = create_setup(ctx, input, datasets)
        .unwrap()
        .build(ctx)
        .unwrap();
    let result = crystal.solve(&options()).unwrap();
    assert!(result.converged);
    result.energy
}

/// The plane-wave energy (Hartree) at `CUTOFF`, on the grid that holds its products.
fn plane_waves(ctx: &Context) -> f64 {
    let reach = ((2. * CUTOFF).sqrt() * 10.26 / 2f64.sqrt() / (2. * std::f64::consts::PI)).ceil();
    let (mut input, datasets) = silicon(4 * reach as usize + 3, "SZ").input(ctx);
    input.sigma = Some(SIGMA);
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<f64>(ctx).unwrap();
    let request = Request {
        cutoff: CUTOFF,
        bands: None,
        forces: false,
        stress: false,
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options()).unwrap();
    assert!(result.converged);
    result.energy
}

#[test]
fn an_orbital_crystal_lies_above_the_plane_waves_and_converges_in_the_grid() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let reference = plane_waves(&ctx);
    let mut energies = Vec::new();
    for n in [24, 30] {
        let energy = orbital(&ctx, n, "DZP");
        println!(
            "Si DZP, filter pinned at {CUTOFF} Ha, {n}^3 grid: {energy:.8} Ha, {:.3} mHa above the plane waves",
            (energy - reference) * 1e3
        );
        energies.push(energy);
    }
    // The bound: a basis of the plane waves of the cutoff cannot go below the plane waves.
    for energy in &energies {
        assert!(*energy > reference, "{energy} against {reference}");
    }
    // The grid terms are converged where the grid holds the products of the filtered orbitals: the
    // basis is the same at every grid, so the energy does not move.
    assert!((energies[1] - energies[0]).abs() < 1e-5, "{energies:?}");
    // A larger basis (a second zeta and a polarization shell) lowers the energy toward the plane
    // waves and stays above them.
    let single = orbital(&ctx, 24, "SZ");
    println!("Si SZ at 24^3: {single:.8} Ha");
    assert!(energies[0] < single, "{} against {single}", energies[0]);
}
