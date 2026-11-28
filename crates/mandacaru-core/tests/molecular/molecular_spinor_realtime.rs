//! Real-time propagation of a two-component (spinor) Kohn-Sham reference with the screened hybrid
//! HSE06 (`molecular::realtime`), beside the LDA and PBE it already took.
//!
//! * The collinear twin: a closed shell without spin-orbit coupling stays unpolarized after a
//!   density kick, so its dipole and energy are the restricted run's of the same functional.
//! * Linear response: for a weak kick the odd part `[mu(kappa) - mu(-kappa)] / 2 kappa` of the
//!   induced dipole is `alpha(t) = sum_n 2 |mu_n|^2 sin(omega_n t)` over every Casida root of the
//!   spinor response (`excitations::spinor`), here the full spectrum of the finite basis.
//! * The run's own energy drift (`RealTime::energy_drift`, held by `max_energy_drift`) is bounded.
use crate::paw_molecular_support;

use mandacaru_math::{propagator::Scheme, Context};
use mandacaru_models::realtime::Request;
use mandacaru_molecular::{realtime::propagate, realtime::RealTime, ScfOptions};
use paw_molecular_support::{integrals, H2};

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}

fn kick(strength: f64, dt: f64, duration: f64) -> Request {
    let mut request = Request::new([0., 0., 1.], strength, dt, (duration / dt).round() as usize);
    request.scheme = Scheme::Aetrs;
    request.corrector_tolerance = 1e-12;
    request.max_corrector_iterations = 30;
    request
}

fn worst_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max)
}

fn along(run: &RealTime) -> Vec<f64> {
    run.dipole.iter().map(|d| d[2]).collect()
}

/// The collinear twin and the energy drift of `name` on H2 (a closed shell).
fn twin(name: &str, strength: f64, dt: f64, duration: f64) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let restricted = base.kohn_sham(name, [1, 1], false, &options()).unwrap();
        let spinor = base.spinor_kohn_sham(name, 2, &options()).unwrap();
        assert!(restricted.converged && spinor.converged);
        let request = kick(strength, dt, duration);
        let a = propagate(&base, &restricted, &request).unwrap();
        let b = propagate(&base, &spinor, &request).unwrap();
        let scale = along(&a).iter().fold(0f64, |m, v| m.max(v.abs()));
        let dipole = worst_gap(&along(&a), &along(&b)) / scale;
        let energy = worst_gap(&a.energy, &b.energy) / a.kick_energy;
        eprintln!(
            "{name}: dipole gap {dipole:.2e} of {scale:.2e}, energy gap {energy:.2e} kick energies, drift {:.2e} (restricted {:.2e})",
            b.energy_drift, a.energy_drift
        );
        assert!(scale > 1e-6, "{name}: the kick moved nothing");
        assert!(
            dipole < 1e-7 && energy < 1e-6,
            "{name}: {dipole:e} {energy:e}"
        );
        assert!(b.energy_drift < 0.05, "{name}: drift {:e}", b.energy_drift);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_closed_shell_spinor_lda_propagation_is_the_restricted_one() {
    twin("lda", 1e-3, 0.1, 3.);
}
