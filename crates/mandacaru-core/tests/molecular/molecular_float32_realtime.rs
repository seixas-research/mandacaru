//! The real-time propagation of a float32 reference, run in float32 arithmetic
//! (`propagate::<f32>`: the orbitals, the Fock matrices, the exponentials and the observables
//! are `f32`), against the propagation of the float64 reference of the same molecule.
//!
//! The two references are different SCF states (each converged in its own arithmetic), and the
//! two propagations are different runs, so each quantity differs by the rounding of the orbitals
//! and of the propagation. Each has its bound in float32 epsilons times the largest float64 value
//! of the quantity; the case prints every measurement beside its bound.
use crate::paw_forces_support;

use mandacaru_math::Context;
use mandacaru_models::realtime::{Gauge, Request};
use mandacaru_molecular::realtime::{propagate, RealTime};
use paw_forces_support::synthetic::{integrals, integrals_float32, options};

/// The bound of the induced dipole, the momentum and the energy, in float32 epsilons of the
/// largest float64 value of each. Measured on this molecule (length and velocity gauge): dipole
/// 1010 and 1178 epsilons, momentum 326 and 1486, energy 68 and 48; the bounds are about four
/// times the largest. The induced dipole is a difference of two traces of the size of the
/// electrons' dipole, so its error in epsilons of its own (small) size is large.
const DIPOLE_ULPS: f64 = 4096.;
const MOMENTUM_ULPS: f64 = 6144.;
const ENERGY_ULPS: f64 = 256.;
/// The orthonormality the propagator allows after `steps` steps, in float32 epsilons
/// (`propagator::NORM_UNITS` and `NORM_UNITS_PER_STEP`), printed beside the measured drift.
fn norm_floor_epsilons(steps: usize) -> f64 {
    64. + 16. * steps as f64
}

fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

/// The largest absolute difference of two lists of triples, and the largest absolute value of
/// the first.
fn worst3(wide: &[[f64; 3]], narrow: &[[f64; 3]]) -> (f64, f64) {
    assert_eq!(wide.len(), narrow.len());
    wide.iter()
        .zip(narrow)
        .fold((0f64, 0f64), |(diff, scale), (w, n)| {
            (0..3).fold((diff, scale), |(diff, scale), k| {
                (diff.max((w[k] - n[k]).abs()), scale.max(w[k].abs()))
            })
        })
}

fn compare(label: &str, wide: &RealTime, narrow: &RealTime) {
    let (dipole, dipole_scale) = worst3(&wide.dipole, &narrow.dipole);
    let (momentum, momentum_scale) = worst3(&wide.momentum, &narrow.momentum);
    let energy_scale = wide.energy.iter().fold(0f64, |a, e| a.max(e.abs()));
    let energy = wide
        .energy
        .iter()
        .zip(&narrow.energy)
        .fold(0f64, |a, (w, n)| a.max((w - n).abs()));
    let (dipole_limit, momentum_limit, energy_limit) = (
        bound(DIPOLE_ULPS, dipole_scale),
        bound(MOMENTUM_ULPS, momentum_scale.max(1e-3)),
        bound(ENERGY_ULPS, energy_scale),
    );
    let epsilons = |value: f64, scale: f64| value / (f64::from(f32::EPSILON) * scale.max(1e-30));
    println!(
        "float32 against float64 {label}: dipole {dipole:.3e} over {dipole_scale:.3e} \
         ({:.1} epsilons, bound {DIPOLE_ULPS}); momentum {momentum:.3e} over {momentum_scale:.3e} \
         ({:.1} epsilons, bound {MOMENTUM_ULPS}); energy {energy:.3e} over {energy_scale:.3e} \
         ({:.1} epsilons, bound {ENERGY_ULPS}); float32 norm error {:.3e} ({:.1} epsilons, \
         allowed {:.0}); energy drift {:.3e} kick energies of {:.3e} Ha, that is {:.1} epsilons \
         of |E|; {} builds",
        epsilons(dipole, dipole_scale),
        epsilons(momentum, momentum_scale),
        epsilons(energy, energy_scale),
        narrow.worst_norm_error,
        narrow.worst_norm_error / f64::from(f32::EPSILON),
        norm_floor_epsilons(wide.times.len() - 1),
        narrow.energy_drift,
        narrow.kick_energy,
        narrow.energy_drift * narrow.kick_energy / (f64::from(f32::EPSILON) * energy_scale),
        narrow.builds,
    );
    assert!(
        dipole <= dipole_limit,
        "{label}: dipole {dipole:e} > {dipole_limit:e}"
    );
    assert!(
        momentum <= momentum_limit,
        "{label}: momentum {momentum:e} > {momentum_limit:e}"
    );
    assert!(
        energy <= energy_limit,
        "{label}: energy {energy:e} > {energy_limit:e}"
    );
}

#[test]
fn float32_realtime_is_the_float64_realtime_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
    let wide = integrals(&ctx, &positions, "lda");
    let narrow = integrals_float32(&ctx, &positions, "lda", 1);
    let mut loose = options();
    loose.tolerance = 1e-6;
    let state64 = wide.kohn_sham("lda", [1, 1], false, &options()).unwrap();
    let state32 = narrow.kohn_sham("lda", [1, 1], false, &loose).unwrap();
    assert!(state32.converged);

    for (label, gauge) in [
        ("length gauge", Gauge::Length),
        ("velocity gauge", Gauge::Velocity),
    ] {
        let mut request = Request::new([0., 0., 1.], 1e-2, 0.2, 10);
        request.gauge = gauge;
        let a = propagate(&wide, &state64, &request).unwrap();
        let b = propagate(&narrow, &state32, &request).unwrap();
        compare(label, &a, &b);
    }
}
