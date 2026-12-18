//! HSE06 with the rVV10 nonlocal correlation (`hse06+rvv10`) on plane waves: the nonlocal
//! correlation is a functional of the density on the grid and adds to the hybrid's semilocal part,
//! its exact exchange and its sphere terms unchanged. The shift it gives is that of the same
//! correlation on top of PBE, the bond is bound and restored by the forces, and the stress has the
//! symmetry of the bond's axis.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic plane_waves_hybrid_rvv10`.

use crate::setup_support;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    screened_exchange::ExxDivTreatment,
    setup::parse::create_medium_setup,
    Options,
};
use nalgebra::Matrix3;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 5.;

/// H2 `separation` Bohr long in a cubic box of 8 Bohr on the Gamma point, solved at the precision
/// `R`, with the forces and the stress when `derivatives`.
fn h2<R: PeriodicReal>(
    functional: &'static str,
    separation: f64,
    tolerance: f64,
    derivatives: bool,
) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let side = 8.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = functional;
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.symbols = vec!["H", "H"];
    spec.fractional = vec![
        [0.5, 0.5, 0.5 - 0.5 * separation / side],
        [0.5, 0.5, 0.5 + 0.5 * separation / side],
    ];
    spec.moments = vec![0.; 2];
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let crystal = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff: CUTOFF,
        bands: Some(2),
        forces: derivatives,
        stress: derivatives,
    };
    let options = Options {
        tolerance,
        density_tolerance: 100. * tolerance,
        max_iterations: 80,
        width: 0.02 / EV,
        exxdiv_treatment: ExxDivTreatment::GygiBaldereschi,
        ..Options::default()
    };
    let result = plane_waves::solve(&setup, &crystal, &request, &options).unwrap();
    assert!(result.converged);
    result
}

#[test]
fn hse06_with_rvv10_shifts_the_energy_as_the_nonlocal_correlation_does_on_pbe() {
    let (hse, with) = (
        h2::<f64>("hse06", 1.9, 1e-7, false),
        h2::<f64>("hse06+rvv10", 1.9, 1e-7, false),
    );
    let (pbe, pbe_with) = (
        h2::<f64>("pbe", 1.9, 1e-7, false),
        h2::<f64>("pbe+rvv10", 1.9, 1e-7, false),
    );
    let on_hybrid = with.energy - hse.energy;
    let on_pbe = pbe_with.energy - pbe.energy;
    println!(
        "rVV10 shift: on HSE06 {on_hybrid:.6} Ha, on PBE {on_pbe:.6} Ha; exchange {:.6} against {:.6}",
        with.exchange_energy, hse.exchange_energy
    );
    assert!(
        on_hybrid.abs() > 1e-4,
        "the nonlocal correlation did nothing"
    );
    // The nonlocal correlation is nearly the same functional of nearly the same density.
    assert!((on_hybrid - on_pbe).abs() < 0.2 * on_pbe.abs() + 1e-3);
    // The exact exchange is the hybrid's, with the density of the SCF it ran in.
    assert!((with.exchange_energy - hse.exchange_energy).abs() < 5e-3);
}

#[test]
fn hse06_with_rvv10_restores_a_stretched_bond_and_has_the_stress_of_its_axis() {
    let stretched = h2::<f64>("hse06+rvv10", 2.4, 1e-7, true);
    let forces = stretched.forces.as_ref().unwrap();
    println!("hse06+rvv10 forces on a stretched H2: {forces:?}");
    // The first atom sits at the lower z: a restoring force pulls it up, the second down.
    assert!(forces[0][2] > 0.02 && forces[1][2] < -0.02);
    assert!((forces[0][2] + forces[1][2]).abs() < 5e-3);
    assert!(forces[0][0].abs() < 5e-3 && forces[0][1].abs() < 5e-3);
    let sigma = stretched.stress.unwrap();
    assert!((sigma[0][0] - sigma[1][1]).abs() < 1e-7);
    assert!((sigma[0][0] - sigma[2][2]).abs() > 1e-5);
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        assert!(sigma[a][b].abs() < 1e-8 && (sigma[a][b] - sigma[b][a]).abs() < 1e-12);
    }
}

#[test]
fn hse06_with_rvv10_at_single_precision_follows_double() {
    let wide = h2::<f64>("hse06+rvv10", 1.9, 1e-7, true);
    let narrow = h2::<f32>("hse06+rvv10", 1.9, 1e-4, true);
    let energy = (f64::from(narrow.energy) - wide.energy).abs();
    let force = (f64::from(narrow.forces.unwrap()[1][2]) - wide.forces.unwrap()[1][2]).abs();
    println!("hse06+rvv10 H2, float32 against float64: energy {energy:.2e} Ha, force {force:.2e}");
    assert!(energy < 2e-3 && force < 2e-3);
}
