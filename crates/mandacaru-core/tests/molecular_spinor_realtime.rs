//! Real-time propagation of a two-component (spinor) Kohn-Sham reference with the screened hybrid
//! HSE06 (`molecular::realtime`), beside the LDA and PBE it already took.
//!
//! * The collinear twin: a closed shell without spin-orbit coupling stays unpolarized after a
//!   density kick, so its dipole and energy are the restricted run's of the same functional.
//! * Linear response: for a weak kick the odd part `[mu(kappa) - mu(-kappa)] / 2 kappa` of the
//!   induced dipole is `alpha(t) = sum_n 2 |mu_n|^2 sin(omega_n t)` over every Casida root of the
//!   spinor response (`excitations::spinor`), here the full spectrum of the finite basis.
//! * The run's own energy drift (`RealTime::energy_drift`, held by `max_energy_drift`) is bounded.
mod paw_molecular_support;

use mandacaru_core::{
    math::propagator::Scheme,
    molecular::{
        excitations::{excitations, Approximation, Request as Excitation},
        realtime::{propagate, RealTime, Request},
        MeanField, MolecularIntegrals, ScfOptions,
    },
    Context,
};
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

/// The unrestricted twin of a magnetized spinor reference: three electrons on H2 (two up, one
/// down). A spin-independent kick keeps the state collinear, so the dipole and the energy are the
/// unrestricted run's, whatever direction the spinor SCF settled its moment on.
fn magnetized_twin(name: &str, strength: f64, dt: f64, duration: f64) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let unrestricted = base.kohn_sham(name, [2, 1], true, &options()).unwrap();
        let spinor = base.spinor_kohn_sham(name, 3, &options()).unwrap();
        assert!(unrestricted.converged && spinor.converged);
        let request = kick(strength, dt, duration);
        let a = propagate(&base, &unrestricted, &request).unwrap();
        let b = propagate(&base, &spinor, &request).unwrap();
        let scale = along(&a).iter().fold(0f64, |m, v| m.max(v.abs()));
        let dipole = worst_gap(&along(&a), &along(&b)) / scale;
        let energy = worst_gap(&a.energy, &b.energy) / a.kick_energy;
        eprintln!(
            "{name} magnetized: dipole gap {dipole:.2e} of {scale:.2e}, energy gap {energy:.2e} kick energies, drift {:.2e} (unrestricted {:.2e})",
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

#[test]
#[ignore = "slow: 409 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_realtime -- --ignored a_closed_shell_spinor_hse06_propagation_is_the_restricted_one --nocapture"]
fn a_closed_shell_spinor_hse06_propagation_is_the_restricted_one() {
    // kappa = 1e-4: the hole model's kink at t = 1 makes larger kicks miss erratically.
    twin("hse06", 1e-4, 0.1, 3.);
}

#[test]
#[ignore = "slow: 65 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_realtime -- --ignored a_magnetized_spinor_hse06_propagation_is_the_unrestricted_one --nocapture"]
fn a_magnetized_spinor_hse06_propagation_is_the_unrestricted_one() {
    magnetized_twin("hse06", 1e-4, 0.1, 3.);
}

fn minimal_h2(ctx: &Context) -> MolecularIntegrals {
    use mandacaru_core::paw::molecular::Arrays;
    use paw_molecular_support::{analytic_shells, molecule, species};
    let mut arrays = Arrays::new();
    let h = species(ctx, &mut arrays);
    molecule(
        ctx,
        &[1, 1],
        &H2,
        8.0,
        0.7,
        (vec![h], vec![0, 0], arrays),
        "dual",
        &analytic_shells(&[0]),
    )
}

/// V9 for the spinor HSE06: the odd kick response against the full Casida spectrum.
#[test]
#[ignore = "slow: 56 s (measured 2026-11-24 in release-test); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_realtime -- --ignored the_spinor_hse06_weak_kick_response_is_the_casida_response_function --nocapture"]
fn the_spinor_hse06_weak_kick_response_is_the_casida_response_function() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = minimal_h2(&ctx);
        let state: MeanField = base.spinor_kohn_sham("hse06", 2, &options()).unwrap();
        assert!(state.converged);
        let (strength, duration) = (1e-4, 0.6);
        let lines = spectrum(&base, &state);
        let errors: Vec<f64> = [0.1, 0.05]
            .iter()
            .map(|&dt| {
                let plus = propagate(&base, &state, &kick(strength, dt, duration)).unwrap();
                let minus = propagate(&base, &state, &kick(-strength, dt, duration)).unwrap();
                let odd: Vec<f64> = along(&plus)
                    .iter()
                    .zip(along(&minus))
                    .map(|(p, m)| (p - m) / (2. * strength))
                    .collect();
                let alpha: Vec<f64> = plus.times.iter().map(|t| lines.alpha(*t)).collect();
                worst_gap(&odd, &alpha) / alpha.iter().fold(0f64, |m, v| m.max(v.abs()))
            })
            .collect();
        eprintln!(
            "spinor hse06: V9 errors {:.3e} (dt 0.1), {:.3e} (dt 0.05)",
            errors[0], errors[1]
        );
        assert!(errors[1] < 2e-3 && errors[0] / errors[1] > 3., "{errors:?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The lines `(omega_n, 2 |mu_n,z|^2)` of every spinor Casida root.
struct Lines(Vec<(f64, f64)>);
impl Lines {
    fn alpha(&self, t: f64) -> f64 {
        self.0.iter().map(|(w, a)| a * (w * t).sin()).sum()
    }
}

fn spectrum(base: &MolecularIntegrals, state: &MeanField) -> Lines {
    let mut request = Excitation::new(1);
    request.approximation = Approximation::Casida;
    request.tolerance = 1e-10;
    request.max_iterations = 400;
    // Every occupied-to-empty transition: the finite basis's whole spectrum.
    let m = base.m();
    let o = state.particles[0] + state.particles[1];
    request.num_states = o * (2 * m - o);
    let found = excitations(base, state, &request).unwrap();
    let spinors = found.spinor.as_ref().unwrap();
    Lines(
        (0..found.energies.len())
            .map(|n| {
                (
                    found.energies[n],
                    2. * spinors.transition_dipoles[n][2].norm_sqr(),
                )
            })
            .collect(),
    )
}
