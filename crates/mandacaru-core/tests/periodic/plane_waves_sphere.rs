//! The exact one-center terms of the PAW spheres on the plane-wave ground state: the spheres'
//! Hartree and exchange-correlation remainders of the converged projected density, which the
//! dataset's linearization at the reference atom leaves out, enter the energy and the operator.
//! Needs `MANDACARU_PAW_PATH`.

use crate::setup_support::{self, Spec};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup,
    Options,
};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 14.;
/// The cutoff of the float32 hydrogen pair.
const HYDROGEN: f64 = 12.;

/// Face-centered cubic copper (a = 3.62 Angstrom) on the 2 x 2 x 2 mesh reduced by the setup, PBE.
fn copper() -> Spec {
    let a = 3.62 / 0.529177210903 / 2.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "pbe";
    spec.mesh = [2, 2, 2];
    spec.reduce = true;
    spec.lattice = Matrix3::from_columns(&[
        Vector3::new(0., a, a),
        Vector3::new(a, 0., a),
        Vector3::new(a, a, 0.),
    ]);
    spec.moments = vec![0.];
    spec.symbols = vec!["Cu"];
    spec.fractional = vec![[0.; 3]];
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    spec
}

/// Face-centered cubic nickel (a = 3.52 Angstrom), LDA, spin-polarized with an initial moment.
fn nickel() -> Spec {
    let mut spec = copper();
    let a = 3.52 / 0.529177210903 / 2.;
    spec.library = "lda-sr";
    spec.functional = "lda";
    spec.spin = true;
    spec.moments = vec![0.6];
    spec.symbols = vec!["Ni"];
    spec.lattice = Matrix3::from_columns(&[
        Vector3::new(0., a, a),
        Vector3::new(a, 0., a),
        Vector3::new(a, a, 0.),
    ]);
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    spec
}

/// The converged result and the Hartree and exchange-correlation energies (Ha) of its sphere state.
fn solved<R: PeriodicReal>(spec: &Spec, cutoff: f64) -> (PlaneWaveResult<R>, f64, f64)
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (mut input, datasets) = spec.input(&ctx);
    let (sigma, filter) = plane_waves::cutoff_widths(&spec.lattice, cutoff).unwrap();
    input.sigma = Some(sigma);
    input.filter_cutoff = Some(filter);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let options = Options {
        tolerance: 1e-6,
        density_tolerance: 1e-5,
        max_iterations: 120,
        width: 0.1 / EV,
        ..Options::default()
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    assert!(result.converged, "{} iterations", result.iterations);
    let spheres = medium.sphere_hartree().unwrap().expect("a sphere state");
    let at = spheres
        .evaluate(&ctx, medium.p, &result.sphere_state)
        .unwrap();
    (result, at.hartree.report(), at.xc.report())
}

/// The exact terms of the Cu spheres at the solid's density: the state is one block of the
/// projector matrix per atom and nothing is left linearized. The remainders are small against the
/// eV a wrong convention gives (a transposed or doubled projected matrix, a spin sum counted
/// twice): measured at this coarse cutoff -0.7 meV Hartree and -11 meV xc, 39 meV and -9 meV at
/// 28 Hartree (the orbital crystal of the same cell finds tens of meV with a converged grid).
#[test]
fn the_plane_wave_run_carries_the_spheres_exact_terms() {
    let (result, hartree, xc) = solved::<f64>(&copper(), CUTOFF);
    assert_eq!(result.sphere_state.len(), 1);
    assert!(result.sphere_linearization.is_none());
    assert!(hartree.abs() * EV < 0.2, "Hartree {} eV", hartree * EV);
    assert!(xc.abs() * EV < 0.2, "xc {} eV", xc * EV);
}

/// A pair of hydrogen atoms in float32: the run converges with the sphere state in the run's
/// precision, a positive Hartree remainder and a negative xc remainder of the size of a bond's.
#[test]
fn the_plane_wave_sphere_terms_run_in_float32() {
    let mut spec = setup_support::fixture_spec("h2_skew_pbe");
    spec.grid = plane_waves::fitting_shape(&spec.lattice, HYDROGEN).unwrap();
    let (result, hartree, xc) = solved::<f32>(&spec, HYDROGEN);
    assert_eq!(result.sphere_state.len(), 2);
    assert!(result.sphere_linearization.is_none());
    assert!(
        hartree > 0. && hartree * EV < 0.5,
        "Hartree {} eV",
        hartree * EV
    );
    assert!(xc < 0. && xc * EV > -0.5, "xc {} eV", xc * EV);
}

/// The d metal on the Gamma point in float32 against float64: the sphere state is the run's
/// precision, the run converges and its remainders agree with float64's to a few meV.
#[test]
fn the_plane_wave_sphere_terms_of_a_d_metal_run_in_float32() {
    let mut spec = copper();
    spec.mesh = [1, 1, 1];
    let (wide, hartree, xc) = solved::<f64>(&spec, CUTOFF);
    let (narrow, hartree32, xc32) = solved::<f32>(&spec, CUTOFF);
    assert_eq!(narrow.sphere_state.len(), 1);
    println!(
        "Cu Gamma: float64 {} iterations, Hartree {:.3} meV, xc {:.3} meV; float32 {} iterations, Hartree {:.3} meV, xc {:.3} meV",
        wide.iterations,
        hartree * EV * 1e3,
        xc * EV * 1e3,
        narrow.iterations,
        hartree32 * EV * 1e3,
        xc32 * EV * 1e3
    );
    assert!(
        (hartree - hartree32).abs() * EV < 5e-3,
        "Hartree {} against {} eV",
        hartree32 * EV,
        hartree * EV
    );
    assert!(
        (xc - xc32).abs() * EV < 5e-3,
        "xc {} against {} eV",
        xc32 * EV,
        xc * EV
    );
}

/// A spin-polarized crystal carries one block per atom and spin channel, and the polarization
/// survives the spheres' spin-resolved operator.
#[test]
fn the_plane_wave_spheres_follow_the_spin_channels() {
    let (result, hartree, xc) = solved::<f64>(&nickel(), CUTOFF);
    assert_eq!(result.sphere_state.len(), 2);
    assert!(result.magnetization > 0.2, "{}", result.magnetization);
    assert!(hartree.abs() * EV < 0.5, "Hartree {} eV", hartree * EV);
    assert!(xc.abs() * EV < 0.5, "xc {} eV", xc * EV);
}
