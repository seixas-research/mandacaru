//! Real-time propagation of a spinor crystal (`periodic::optics::realtime`; `DFTU_CRPA_PLAN.md`
//! Wave F4, item F4-2, RD2.3):
//!
//! - solid xenon with its spin-orbit coupling (`lda-fr` and `pbe-fr`, SZP, at Gamma: a
//!   closed-shell heavy-atom insulator whose 5p band carries a large spin-orbit splitting): the
//!   weak-kick spectrum of `kernel="independent"` and of `kernel="hartree"` is the spinor
//!   dielectric function of `periodic::optics::dielectric` (whose spin-orbit velocity
//!   `i [h^SO, r]` is gated against finite differences in `periodic_dielectric.rs`), at the `1e-3`
//!   of the collinear gate (`periodic_dielectric.rs`,
//!   `the_independent_tensor_is_the_real_time_spectrum`), and the kicked crystal conserves its
//!   norm and its energy, whose drift falls as `dt^2` (`periodic_realtime.rs`, R2), for LDA and
//!   PBE;
//! - DFT+U on a spinor crystal (Zn + H2, the fixture of `periodic_dielectric_hubbard.rs`, on
//!   `lda-fr`): the independent-particle spectrum with the +U operator and its spinor velocity is
//!   the spinor dielectric function, the Hartree kick conserves its energy and measures its static
//!   response by self-consistency (shifted from the band sum by U as in the collinear crystal),
//!   and the run starts from the SCF's energy. (A spinor crystal with its couplings scaled to zero
//!   is not propagated here: the run rebuilds its setup from the SCF's recipe, which carries the
//!   datasets' full couplings, so a scaled SCF is not its stationary start.)
//!
//! Needs `MANDACARU_PAW_PATH`.
mod berry_support;
mod periodic_realtime_support;
mod setup_shells_support;

use berry_support::*;
use mandacaru_core::{
    periodic::{
        bloch_mesh::MeshIndex,
        optics::{
            dielectric::{dielectric, Kernel as Linear, Request as Frequency},
            realtime::{propagate, scf_mesh, Kernel, Request},
        },
    },
    quantum::C64,
};
use periodic_realtime_support::*;

/// The real-time kick pair of `kernel` along x on `solved`'s crystal against the frequency-domain
/// tensor of `linear` (local fields to `cutoff`): the spectrum and the largest relative difference.
fn against_dielectric(
    solved: &Solved,
    kernel: Kernel,
    linear: Linear,
    cutoff: f64,
    (damping, time_step, steps): (f64, f64, usize),
    frequencies: &[f64],
    label: &str,
) -> (Spectrum, f64) {
    let sampler = solved.sampler();
    let mesh = MeshIndex::new(scf_mesh(&solved.setup).unwrap(), [0.; 3]).unwrap();
    let mut request = Request::new([1., 0., 0.], 1e-3, time_step, steps);
    request.kernel = kernel;
    let started = std::time::Instant::now();
    let time = kick_pair_spectrum(&sampler, &request, frequencies, damping);
    let spent = started.elapsed().as_secs_f64();
    let mut frequency = Frequency::new(frequencies.to_vec(), damping, linear);
    frequency.cutoff = cutoff;
    let reference = dielectric(&sampler, &mesh, &frequency).unwrap();
    let tensor: Vec<C64> = reference.tensor.iter().map(|t| t[0][0]).collect();
    let worst = worst_relative(&time.values, &tensor);
    eprintln!(
        "{label} {}, cutoff {cutoff} ({} vectors): worst relative difference {worst:.3e}; real \
         time {:?}; frequency {:?}; onset {:.4} Ha, static eps_xx {:.6}; tail {:.1e}, drift {:.3e}, \
         norm {:.1e}, N_dia {:.6} (self-consistent {}), {spent:.0} s",
        kernel.name(),
        reference.vectors,
        time.values
            .iter()
            .map(|v| format!("{v:.5}"))
            .collect::<Vec<_>>(),
        tensor
            .iter()
            .map(|v| format!("{v:.5}"))
            .collect::<Vec<_>>(),
        reference.onset,
        reference.static_tensor[0][0],
        time.tail,
        time.plus.energy_drift,
        time.plus.worst_norm_error,
        time.plus.diamagnetic,
        time.plus.self_consistent,
    );
    (time, worst)
}

#[test]
#[ignore = "slow: 256 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_spinor -- --ignored --exact a_spinor_crystal_kick_is_the_spinor_dielectric_function"]
fn a_spinor_crystal_kick_is_the_spinor_dielectric_function() {
    let solved = solve_scaled_spin_orbit(&xenon("lda-fr", true), "SZP", 1.);
    assert!(solved.crystal.spinor);
    // 300 a.u. at gamma = 0.1 leaves a tail of e^-30; the continuum starts at 0.84 Ha, so the
    // frequencies run through the gap and above the onset.
    let window = (0.1, 0.1, 3000);
    let frequencies = [0.3, 0.7, 0.9, 1.1, 1.5];
    for (kernel, linear) in [
        (Kernel::Independent, Linear::Independent),
        (Kernel::Hartree, Linear::Hartree),
    ] {
        let (time, worst) = against_dielectric(
            &solved,
            kernel,
            linear,
            3.,
            window,
            &frequencies,
            "Xe spinor",
        );
        assert!(worst < 1e-3, "{}: {worst:e}", kernel.name());
        assert!(time.plus.energy_drift < 1e-3 && time.plus.worst_norm_error < 1e-8);
        eprintln!(
            "Xe spinor {}: start energy {:.10} against the SCF {:.10}",
            kernel.name(),
            time.plus.ground_energy,
            solved.state.energy
        );
        assert!((time.plus.ground_energy - solved.state.energy).abs() < 1e-7);
    }
}

#[test]
#[ignore = "slow: 80 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_spinor -- --ignored --exact a_spinor_crystal_conserves_its_norm_and_energy"]
fn a_spinor_crystal_conserves_its_norm_and_energy() {
    for (library, functional) in [("lda-fr", "lda"), ("pbe-fr", "pbe")] {
        let mut cell = xenon(library, true);
        cell.functional = functional;
        let solved = solve_scaled_spin_orbit(&cell, "SZP", 1.);
        let sampler = solved.sampler();
        let mut drifts = vec![];
        for (time_step, steps) in [(0.2, 200), (0.1, 400)] {
            let request = Request::new([1., 0., 0.], 1e-3, time_step, steps);
            let run = propagate(&sampler, &request).unwrap();
            let kick = 0.5 * run.electrons * 1e-6;
            eprintln!(
                "Xe spinor {functional}: dt {time_step}: kick energy {:.4e} (N A^2 / 2 = {kick:.4e}), \
                 drift {:.3e} kick energies, norm {:.1e}, dt W {:.3}",
                run.kick_energy, run.energy_drift, run.worst_norm_error, run.step_width
            );
            assert!(run.worst_norm_error < 1e-8);
            assert!((run.kick_energy - kick).abs() < 1e-3 * kick);
            drifts.push(run.energy_drift);
        }
        assert!(
            drifts[1] < 1e-3 && drifts[1] < drifts[0] / 2.5,
            "{drifts:?}"
        );
    }
}

#[test]
#[ignore = "slow: 88 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_spinor -- --ignored --exact a_spinor_hubbard_crystal_kick_is_the_linear_response_and_starts_from_its_scf"]
fn a_spinor_hubbard_crystal_kick_is_the_linear_response_and_starts_from_its_scf() {
    let mut cell = zinc_dihydrogen();
    cell.library = "lda-fr";
    cell.spinor = true;
    let solved = solve_scaled_spin_orbit(&cell, "SZ", 1.);
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    assert!(solved.crystal.spinor);
    let (_, worst) = against_dielectric(
        &solved,
        Kernel::Independent,
        Linear::Independent,
        3.,
        (0.15, 0.1, 1500),
        &[0.02, 0.1, 0.2, 0.3, 0.5],
        "Zn + H2 spinor +U",
    );
    assert!(worst < 1e-3, "{worst:e}");

    // The Hartree kick (the +U kernel responds to Im D): its energy, and its static response.
    let mut request = Request::new([1., 0., 0.], 1e-3, 0.2, 100);
    request.kernel = Kernel::Hartree;
    let spinor = propagate(&solved.sampler(), &request).unwrap();
    eprintln!(
        "Zn + H2 spinor +U hartree: drift {:.3e}, norm {:.1e}, self-consistent {}, N_dia {:.6} \
         (band sum {:.6})",
        spinor.energy_drift,
        spinor.worst_norm_error,
        spinor.self_consistent,
        spinor.diamagnetic,
        spinor.band_sum
    );
    assert!(spinor.self_consistent && spinor.energy_drift < 1e-3);
    assert!(spinor.worst_norm_error < 1e-8);

    // The start of the run is the SCF's state, and the static response of the +U shell, measured
    // by self-consistency, departs from the band sum as it does in the collinear crystal (+2.07e-4
    // on `lda-sr`, `periodic_realtime.rs`).
    let shift = spinor.diamagnetic - spinor.band_sum;
    eprintln!(
        "Zn + H2 spinor +U: start energy {:.10} against the SCF {:.10}, static N_dia minus band sum {shift:+.3e}",
        spinor.ground_energy, solved.state.energy
    );
    assert!((spinor.ground_energy - solved.state.energy).abs() < 1e-7);
    assert!(shift > 1e-5, "{shift:e}");
}
