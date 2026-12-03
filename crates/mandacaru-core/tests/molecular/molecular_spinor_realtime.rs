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
use mandacaru_models::realtime::{Gauge, Request};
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

/// The collinear twin and the energy drift of `name` on H2 (a closed shell) in `gauge`.
fn twin_in(name: &str, gauge: Gauge, strength: f64, dt: f64, duration: f64) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let restricted = base.kohn_sham(name, [1, 1], false, &options()).unwrap();
        let spinor = base.spinor_kohn_sham(name, 2, &options()).unwrap();
        assert!(restricted.converged && spinor.converged);
        let mut request = kick(strength, dt, duration);
        request.gauge = gauge;
        let a = propagate(&base, &restricted, &request).unwrap();
        let b = propagate(&base, &spinor, &request).unwrap();
        let scale = along(&a).iter().fold(0f64, |m, v| m.max(v.abs()));
        let dipole = worst_gap(&along(&a), &along(&b)) / scale;
        let energy = worst_gap(&a.energy, &b.energy) / a.kick_energy;
        eprintln!(
            "{name} ({gauge:?}): dipole gap {dipole:.2e} of {scale:.2e}, energy gap {energy:.2e} kick energies, norm {:.2e}, drift {:.2e} (restricted {:.2e})",
            b.worst_norm_error, b.energy_drift, a.energy_drift
        );
        assert!(scale > 1e-6, "{name}: the kick moved nothing");
        assert!(
            dipole < 1e-7 && energy < 1e-6,
            "{name} ({gauge:?}): {dipole:e} {energy:e}"
        );
        assert!(
            b.worst_norm_error < 1e-10,
            "{name} ({gauge:?}): norm {:e}",
            b.worst_norm_error
        );
        assert!(
            b.energy_drift < 0.05,
            "{name} ({gauge:?}): drift {:e}",
            b.energy_drift
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The collinear twin and the energy drift of `name` on H2 (a closed shell).
fn twin(name: &str, strength: f64, dt: f64, duration: f64) {
    twin_in(name, Gauge::Length, strength, dt, duration);
}

#[test]
fn a_closed_shell_spinor_lda_propagation_is_the_restricted_one() {
    twin("lda", 1e-3, 0.1, 3.);
}

#[test]
fn a_closed_shell_spinor_r2scan_propagation_is_the_restricted_one() {
    twin_in("r2scan", Gauge::Length, 1e-3, 0.1, 1.);
    twin_in("r2scan", Gauge::Velocity, 1e-3, 0.1, 1.);
}

#[test]
fn a_closed_shell_spinor_r2scan_rvv10_propagation_is_the_restricted_one() {
    twin("r2scan+rvv10", 1e-3, 0.1, 1.);
}

/// NI-2.5: GHF weak-kick real-time propagation reproduces GHF Casida excitation poles, conserves
/// norm (`< 1e-12`) and energy (`drift < 1e-4`), and matches RHF.
#[test]
fn ghf_weak_kick_reproduces_casida_poles() {
    use mandacaru_molecular::excitations::{excitations, Approximation, Request as ExRequest};
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let ghf = base.mean_field("ghf", [1, 1], &options()).unwrap();
        let rhf = base.mean_field("rhf", [1, 1], &options()).unwrap();
        assert!(ghf.converged && rhf.converged);

        let dt = 0.02;
        let duration = 2.0;
        let strength = 1e-4;
        let req_p = kick(strength, dt, duration);
        let mut req_m = req_p.clone();
        req_m.strength = -strength;

        let rt_p = propagate(&base, &ghf, &req_p).unwrap();
        let rt_m = propagate(&base, &ghf, &req_m).unwrap();
        let rt_rhf = propagate(&base, &rhf, &req_p).unwrap();

        let twin_gap = worst_gap(&along(&rt_p), &along(&rt_rhf));
        assert!(twin_gap < 1e-11, "GHF vs RHF dipole gap {twin_gap:e}");
        assert!(
            rt_p.worst_norm_error < 1e-12,
            "GHF norm error {:e}",
            rt_p.worst_norm_error
        );
        assert!(
            rt_p.energy_drift < 1e-4,
            "GHF energy drift {:e}",
            rt_p.energy_drift
        );

        let ex_req = ExRequest {
            num_states: 28,
            approximation: Approximation::Casida,
            ..ExRequest::new(28)
        };
        let ex = excitations(&base, &ghf, &ex_req).unwrap();
        let spinors = ex.spinor.as_ref().unwrap();
        let odd: Vec<f64> = rt_p
            .dipole
            .iter()
            .zip(&rt_m.dipole)
            .map(|(p, m)| (p[2] - m[2]) / (2. * strength))
            .collect();
        let casida: Vec<f64> = rt_p
            .times
            .iter()
            .map(|&t| {
                ex.energies
                    .iter()
                    .zip(&spinors.transition_dipoles)
                    .map(|(&w, mu)| 2. * mu[2].norm_sqr() * (w * t).sin())
                    .sum::<f64>()
            })
            .collect();
        let scale = odd.iter().fold(0f64, |a, v| a.max(v.abs()));
        let pole_miss = worst_gap(&odd, &casida) / scale;
        eprintln!(
            "GHF weak-kick: twin_gap={twin_gap:.2e}, pole_miss={pole_miss:.2e}, norm={:.2e}, drift={:.2e}",
            rt_p.worst_norm_error, rt_p.energy_drift
        );
        assert!(pole_miss < 1e-3, "GHF Casida pole miss {pole_miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// NI-2.5: zero-SOC spinor `Kick::Spin` matches collinear `Kick::Spin` dipole and momentum time
/// series (`< 1e-11`), conserving norm (`< 1e-12`) and energy (`drift < 1e-4`).
#[test]
fn zero_soc_spinor_spin_kick_matches_collinear() {
    use mandacaru_models::realtime::Kick;
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let rks = base.kohn_sham("lda", [1, 1], false, &options()).unwrap();
        let spinor = base.spinor_kohn_sham("lda", 2, &options()).unwrap();
        let rhf = base.mean_field("rhf", [1, 1], &options()).unwrap();
        let ghf = base.mean_field("ghf", [1, 1], &options()).unwrap();
        assert!(rks.converged && spinor.converged && rhf.converged && ghf.converged);

        let mut req = kick(1e-3, 0.02, 1.5);
        req.kick = Kick::Spin;

        for (label, col, sp) in [("LDA", &rks, &spinor), ("HF", &rhf, &ghf)] {
            let a = propagate(&base, col, &req).unwrap();
            let b = propagate(&base, sp, &req).unwrap();
            let dipole_gap = worst_gap(&along(&a), &along(&b));
            let mom_a: Vec<f64> = a.momentum.iter().map(|m| m[2]).collect();
            let mom_b: Vec<f64> = b.momentum.iter().map(|m| m[2]).collect();
            let mom_gap = worst_gap(&mom_a, &mom_b);
            let scale = along(&a).iter().fold(0f64, |m, v| m.max(v.abs()));
            eprintln!(
                "{label} Kick::Spin: scale={scale:.2e}, dipole_gap={dipole_gap:.2e}, mom_gap={mom_gap:.2e}, norm={:.2e}, drift={:.2e}",
                b.worst_norm_error, b.energy_drift
            );
            assert!(scale > 1e-5, "{label}: spin kick moved nothing");
            assert!(dipole_gap < 1e-11, "{label} dipole gap {dipole_gap:e}");
            assert!(mom_gap < 1e-11, "{label} momentum gap {mom_gap:e}");
            assert!(
                b.worst_norm_error < 1e-12,
                "{label} norm {:e}",
                b.worst_norm_error
            );
            assert!(b.energy_drift < 1e-4, "{label} drift {:e}", b.energy_drift);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// NI-3.2: `kernel="hartree"` with meta-GGA (`r2scan`), `+U`, and spinor references: norm
/// conservation (`< 1e-12`), energy conservation (`drift < 1e-4`), and zero-SOC spinor
/// `kernel="hartree"` matching collinear `kernel="hartree"` (`< 1e-11`).
#[test]
fn hartree_kernel_supports_r2scan_spinor_and_hubbard_u() {
    use mandacaru_models::realtime::Kernel;
    use mandacaru_molecular::paw::Arrays;
    use paw_molecular_support::{analytic_shells, dataset, molecule_with};
    use serde_json::json;

    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        for name in ["lda", "r2scan"] {
            let rks = base.kohn_sham(name, [1, 1], false, &options()).unwrap();
            let spinor = base.spinor_kohn_sham(name, 2, &options()).unwrap();
            assert!(rks.converged && spinor.converged);

            let mut req = kick(1e-3, 0.02, 1.0);
            req.kernel = Kernel::Hartree;
            let a = propagate(&base, &rks, &req).unwrap();
            let b = propagate(&base, &spinor, &req).unwrap();
            let dipole_gap = worst_gap(&along(&a), &along(&b));
            let mom_a: Vec<f64> = a.momentum.iter().map(|m| m[2]).collect();
            let mom_b: Vec<f64> = b.momentum.iter().map(|m| m[2]).collect();
            let mom_gap = worst_gap(&mom_a, &mom_b);
            eprintln!(
                "{name} kernel='hartree': dipole_gap={dipole_gap:.2e}, mom_gap={mom_gap:.2e}, norm={:.2e}, drift={:.2e}",
                b.worst_norm_error, b.energy_drift
            );
            assert!(dipole_gap < 1e-11, "{name} dipole gap {dipole_gap:e}");
            assert!(mom_gap < 1e-11, "{name} momentum gap {mom_gap:e}");
            assert!(
                a.worst_norm_error < 1e-12 && b.worst_norm_error < 1e-12,
                "{name} norm {:e} / {:e}",
                a.worst_norm_error,
                b.worst_norm_error
            );
            assert!(
                a.energy_drift < 1e-4 && b.energy_drift < 1e-4,
                "{name} drift {:e} / {:e}",
                a.energy_drift,
                b.energy_drift
            );
        }

        // Collinear & spinor DFT+U (`CuH` with Dudarev `U = 5 eV` on Cu 3d).
        let cu_ds = dataset::read(&ctx, "lda-sr", "Cu");
        let h_ds = dataset::read(&ctx, "lda-sr", "H");
        let mut arrays = Arrays::new();
        let cu_sp = dataset::species(&ctx, &mut arrays, &cu_ds);
        let h_sp = dataset::species(&ctx, &mut arrays, &h_ds);
        let spec_str = json!({"Cu": {"l": "d", "U": 5.0}}).to_string();
        let cuh = molecule_with(
            &ctx,
            &[29, 1],
            &[[0.0, 0.0, -1.4], [0.0, 0.0, 1.4]],
            10.0,
            0.7,
            (vec![cu_sp, h_sp], vec![0, 1], arrays),
            "raw",
            &analytic_shells(&[0, 2]),
            &[("hubbard", json!(spec_str))],
        );
        let ne = cuh.neutral_electrons();
        let rks_u = cuh
            .kohn_sham("lda", [ne / 2, ne / 2], false, &options())
            .unwrap();
        let spinor_u = cuh.spinor_kohn_sham("lda", ne, &options()).unwrap();
        assert!(rks_u.converged && spinor_u.converged);
        let mut req = kick(1e-3, 0.02, 0.5);
        req.kernel = Kernel::Hartree;
        let a = propagate(&cuh, &rks_u, &req).unwrap();
        let b = propagate(&cuh, &spinor_u, &req).unwrap();
        let dipole_gap = worst_gap(&along(&a), &along(&b));
        eprintln!(
            "CuH+U kernel='hartree': dipole_gap={dipole_gap:.2e}, norm={:.2e}, drift={:.2e}",
            b.worst_norm_error, b.energy_drift
        );
        assert!(dipole_gap < 1e-11, "CuH+U dipole gap {dipole_gap:e}");
        assert!(
            a.worst_norm_error < 1e-12 && b.worst_norm_error < 1e-12,
            "CuH+U norm {:e} / {:e}",
            a.worst_norm_error,
            b.worst_norm_error
        );
        assert!(
            a.energy_drift < 1e-4 && b.energy_drift < 1e-4,
            "CuH+U drift {:e} / {:e}",
            a.energy_drift,
            b.energy_drift
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
