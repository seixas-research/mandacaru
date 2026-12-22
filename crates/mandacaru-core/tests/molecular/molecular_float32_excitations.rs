//! The linear-response excitations of a float32 reference, solved in float32 arithmetic
//! (`excitations::<f32>`: the operator, the Davidson search and the transition moments are
//! `f32`), against the excitations of the float64 reference of the same molecule.
//!
//! The two references are different SCF states (each converged in its own arithmetic), so each
//! quantity differs by the rounding of the orbitals as well as of the response. Each has its
//! bound in float32 epsilons times the largest value of the float64 quantity; the case prints
//! every measurement beside its bound.
use crate::paw_forces_support;

use mandacaru_math::Context;
use mandacaru_models::realtime::Kernel;
use mandacaru_molecular::excitations::{excitations, Approximation, Blocking, Request, Spin};
use paw_forces_support::synthetic::{integrals, integrals_float32, options};

/// The bound of the excitation energies and of the oscillator strengths, in float32 epsilons of
/// the largest float64 value of each. Measured on this molecule: energies 0.9 to 15.0 epsilons
/// (the largest the unrestricted state), strengths 11 to 23 epsilons (the Casida singlet);
/// the bounds are about four times the largest.
const ENERGY_ULPS: f64 = 64.;
const STRENGTH_ULPS: f64 = 128.;

/// `ulps` float32 epsilons times `scale`.
fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

fn request(spin: Option<Spin>, approximation: Approximation) -> Request {
    Request {
        num_states: 1,
        approximation,
        spin,
        coupling: Kernel::Adiabatic,
        tolerance: 1e-6,
        max_iterations: 100,
        irrep_blocks: Blocking::Auto,
    }
}

/// The largest absolute difference of two lists, and the largest absolute value of the first.
fn worst(wide: &[f64], narrow: &[f32]) -> (f64, f64) {
    assert_eq!(wide.len(), narrow.len());
    wide.iter()
        .zip(narrow)
        .fold((0f64, 0f64), |(diff, scale), (w, n)| {
            (diff.max((w - f64::from(*n)).abs()), scale.max(w.abs()))
        })
}

fn compare(
    label: &str,
    wide: &mandacaru_molecular::excitations::Excitations,
    narrow: &mandacaru_molecular::excitations::Excitations<f32>,
) {
    let (energy, energy_scale) = worst(&wide.energies, &narrow.energies);
    let energy_limit = bound(ENERGY_ULPS, energy_scale);
    let (strength, strength_scale) =
        worst(&wide.oscillator_strengths, &narrow.oscillator_strengths);
    let strength_limit = bound(STRENGTH_ULPS, strength_scale.max(1e-3));
    let residual = narrow
        .residuals
        .iter()
        .fold(0f32, |a, r| if *r > a { *r } else { a });
    println!(
        "float32 against float64 {label}: energies {energy:.3e} Ha over {energy_scale:.3e} \
         ({:.1} epsilons), bound {energy_limit:.3e} ({ENERGY_ULPS} epsilons); strengths \
         {strength:.3e} over {strength_scale:.3e}, bound {strength_limit:.3e} \
         ({STRENGTH_ULPS} epsilons); float32 residual {residual:.3e} in {} applications",
        energy / (f64::from(f32::EPSILON) * energy_scale),
        narrow.applications,
    );
    assert!(
        energy <= energy_limit,
        "{label}: {energy:e} > {energy_limit:e}"
    );
    assert!(
        strength <= strength_limit,
        "{label}: {strength:e} > {strength_limit:e}"
    );
}

#[test]
fn float32_excitations_are_the_float64_excitations_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
    let wide = integrals(&ctx, &positions, "lda");
    let narrow = integrals_float32(&ctx, &positions, "lda", 1);
    let mut loose = options();
    loose.tolerance = 1e-6;

    // Hartree-Fock: restricted singlet and triplet (Tamm-Dancoff), unrestricted.
    let rhf64 = wide.mean_field("rhf", [1, 1], &options()).unwrap();
    let rhf32 = narrow.mean_field("rhf", [1, 1], &loose).unwrap();
    assert!(rhf32.converged);
    for (label, spin) in [
        ("RHF singlet TDA", Spin::Singlet),
        ("RHF triplet TDA", Spin::Triplet),
    ] {
        let q = request(Some(spin), Approximation::TammDancoff);
        let a = excitations(&wide, &rhf64, &q).unwrap();
        let b = excitations(&narrow, &rhf32, &q).unwrap();
        compare(label, &a, &b);
    }
    let q = request(Some(Spin::Singlet), Approximation::Casida);
    compare(
        "RHF singlet Casida",
        &excitations(&wide, &rhf64, &q).unwrap(),
        &excitations(&narrow, &rhf32, &q).unwrap(),
    );
    let uhf64 = wide.mean_field("uhf", [1, 1], &options()).unwrap();
    let uhf32 = narrow.mean_field("uhf", [1, 1], &loose).unwrap();
    assert!(uhf32.converged);
    let q = request(None, Approximation::TammDancoff);
    compare(
        "UHF TDA",
        &excitations(&wide, &uhf64, &q).unwrap(),
        &excitations(&narrow, &uhf32, &q).unwrap(),
    );

    // Kohn-Sham LDA: the grid kernel (Hartree, exchange-correlation) in float32.
    let ks64 = wide.kohn_sham("lda", [1, 1], false, &options()).unwrap();
    let ks32 = narrow.kohn_sham("lda", [1, 1], false, &loose).unwrap();
    assert!(ks32.converged);
    let q = request(Some(Spin::Singlet), Approximation::TammDancoff);
    compare(
        "LDA singlet TDA",
        &excitations(&wide, &ks64, &q).unwrap(),
        &excitations(&narrow, &ks32, &q).unwrap(),
    );
}

/// The fully polarized spinor r2SCAN H2+ (one electron, moments along the bond) responds in
/// float32 with float64's roots. Four float32 roundings had moved them (1.3e-4 Ha the spin flip,
/// 1.65e-4 Ha the spin-conserving root): the empty channel's `1 - z` formed by cancellation at
/// float64's polarization gap; at the bond midpoint, where `tau_0` and `T` are roundings of either
/// sign, a kinetic clamp that flipped the virtual levels by 3.9e-4 Ha with one ulp of the density
/// matrix, and the corner quotients of the rounded `|T|` and magnetization gradient; in the far
/// tail, a kinetic block whose forward chain left the float32 range, now the collinear point
/// kernel's along the magnetization. Measured 3e-7 and 9e-7 Ha; the bound is float32's
/// eigensolver tolerance.
#[test]
fn a_float32_fully_polarized_spinor_r2scan_reference_responds() {
    const ROOTS_HA: f64 = 1e-5;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let positions = [[0., 0., -0.7], [0., 0., 0.7]];
    let wide = integrals(&ctx, &positions, "r2scan");
    let narrow = integrals_float32(&ctx, &positions, "r2scan", 1);
    let mut loose = options();
    loose.tolerance = 1e-6;
    let moments = [[0., 0., 0.5]; 2];
    let s64 = wide
        .spinor_kohn_sham_noncollinear("r2scan", 1, &moments, None, &options())
        .unwrap();
    let s32 = narrow
        .spinor_kohn_sham_noncollinear("r2scan", 1, &moments, None, &loose)
        .unwrap();
    println!(
        "reference: float64 converged {} in {} iterations at {:.9}, float32 converged {} in {} at {:.9}",
        s64.converged,
        s64.iterations.len(),
        s64.electronic_energy,
        s32.converged,
        s32.iterations.len(),
        s32.electronic_energy
    );
    let mut q = request(None, Approximation::TammDancoff);
    q.num_states = 2;
    q.tolerance = 1e-5;
    let a = excitations(&wide, &s64, &q).unwrap();
    let b = excitations(&narrow, &s32, &q).unwrap();
    let (miss, _) = worst(&a.energies[..2], &b.energies[..2]);
    println!(
        "fully polarized spinor r2SCAN H2+: {:?} against {:?}, worst {miss:.3e} Ha (bound {ROOTS_HA:.0e})",
        &b.energies[..2],
        &a.energies[..2]
    );
    assert!(b.energies.iter().all(|w| w.is_finite()));
    assert!(miss < ROOTS_HA, "{miss:.3e} Ha");
}
