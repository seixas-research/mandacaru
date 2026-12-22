//! The analytic excited-state gradient of a closed-shell molecule
//! (`excitations::excited_state::<f32>`: the ground pieces, the Z-vector, the fixed-density
//! contractions, all in float32 arithmetic), against the float64 gradient of the same molecule.
//!
//! The two references are different SCF states (each converged in its own arithmetic), so each
//! part differs by the rounding of the orbitals as well as of the contractions. A part is compared
//! as the largest difference over the largest float64 value, in float32 epsilons: the total, the
//! ground-state part, the relaxed part `[G(D+P) - G(D-P)] / 2`, the transition part
//! `G(D+T) + G(D-T) - 2 G(D)` and the overlap part. Every value is printed beside its bound.
use crate::molecular_float32_variational::compare;
use crate::paw_forces_support;

use mandacaru_math::Context;
use mandacaru_models::realtime::Kernel;
use mandacaru_molecular::excitations::{
    excited_state, Approximation, Blocking, ExcitedState, Request, Spin,
};
use paw_forces_support::synthetic::{integrals_float32_on, integrals_on, options, H2};

/// The bound of each part, in float32 epsilons of the largest float64 value of it. Measured 10 to
/// 913 epsilons (the triplet total gradient the largest, the ground-state part 318 to 565: the
/// float32 reference is converged to 1e-6, and a gradient is linear in its density error); the
/// bound is about four times the largest.
const PART_ULPS: f64 = 4096.;

/// The float64 references' SCF options: 1e-8, four orders below the float32 states' own 1e-6
/// resolution of the comparison (the bound of a part is hundreds of float32 epsilons), where the
/// shared `options()` converges to 1e-12 at the cost of the test's time limit.
fn reference_options() -> mandacaru_molecular::ScfOptions {
    mandacaru_molecular::ScfOptions {
        tolerance: 1e-8,
        ..options()
    }
}

/// The grid step (Bohr) of every test here: the comparison of the two precisions does not depend
/// on it, and the coarse grid keeps each test inside its time limit.
const STEP: f64 = 1.0;

/// The grid step of the fully polarized spinor test, whose empty channel's slopes need the finer
/// grid (at 1.0 Bohr the force is 2363 epsilons off, at 0.5 Bohr 20).
const SPINOR_STEP: f64 = 0.75;

/// The grid step of the two-component Hartree-Fock tests, whose exact-exchange gradient pairs
/// two spinors.
const HF_STEP: f64 = 1.4;

fn request(spin: Spin) -> Request {
    Request {
        num_states: 1,
        approximation: Approximation::TammDancoff,
        spin: Some(spin),
        coupling: Kernel::Adiabatic,
        tolerance: 1e-6,
        max_iterations: 100,
        irrep_blocks: Blocking::Auto,
    }
}

fn parts(label: &str, wide: &ExcitedState, narrow: &ExcitedState<f32>) {
    let widened = |x: &[f32]| x.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
    compare(
        &format!("{label} total gradient"),
        wide.gradient.total.as_slice(),
        &widened(narrow.gradient.total.as_slice()),
        PART_ULPS,
    );
    assert_eq!(wide.parts.len(), narrow.parts.len(), "{label}");
    for ((name, a), (other, b)) in wide.parts.iter().zip(&narrow.parts) {
        assert_eq!(name, other);
        compare(&format!("{label} {name}"), a, &widened(b), PART_ULPS);
    }
    let (omega, omega32) = (wide.excitation, f64::from(narrow.excitation));
    println!(
        "float32 against float64 {label} excitation energy: {:.3e} over {omega:.3e}",
        (omega - omega32).abs()
    );
}

#[test]
fn the_float32_lda_excited_state_gradient_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = integrals_on(&ctx, &H2, "lda", 1, None, STEP);
    let narrow = integrals_float32_on(&ctx, &H2, "lda", 1, STEP);
    let mut loose = options();
    loose.tolerance = 1e-6;
    let ks64 = wide
        .kohn_sham("lda", [1, 1], false, &reference_options())
        .unwrap();
    let ks32 = narrow.kohn_sham("lda", [1, 1], false, &loose).unwrap();
    assert!(ks32.converged);
    for (label, spin) in [
        ("LDA singlet", Spin::Singlet),
        ("LDA triplet", Spin::Triplet),
    ] {
        let q = request(spin);
        parts(
            label,
            &excited_state(&wide, &ks64, &q, 0).unwrap(),
            &excited_state(&narrow, &ks32, &q, 0).unwrap(),
        );
    }
}

#[test]
fn the_float32_hartree_fock_excited_state_gradient_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = integrals_on(&ctx, &H2, "lda", 1, None, STEP);
    let narrow = integrals_float32_on(&ctx, &H2, "lda", 1, STEP);
    let mut loose = options();
    loose.tolerance = 1e-6;
    let hf64 = wide
        .mean_field("rhf", [1, 1], &reference_options())
        .unwrap();
    let hf32 = narrow.mean_field("rhf", [1, 1], &loose).unwrap();
    assert!(hf32.converged);
    let q = request(Spin::Singlet);
    parts(
        "RHF singlet",
        &excited_state(&wide, &hf64, &q, 0).unwrap(),
        &excited_state(&narrow, &hf32, &q, 0).unwrap(),
    );
}

/// A fully polarized spinor reference (H2+ with its moment along the bond, no minority spin
/// anywhere) differentiates its spin-flip root in float32 to float32 accuracy: the force is
/// equal and opposite on the two atoms and along the bond. The empty channel's slopes, which
/// diverge with the polarization gap, once met float32 rounding in the gradient: the force was
/// 0.8 % off (0.56073 against 0.56523 Ha/Bohr) with transverse components of 4e-4.
#[test]
fn a_float32_fully_polarized_spinor_excited_state_gradient_is_the_float64_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let positions = [[0., 0., -0.7], [0., 0., 0.7]];
    let wide = integrals_on(&ctx, &positions, "lda", 1, None, SPINOR_STEP);
    let narrow = integrals_float32_on(&ctx, &positions, "lda", 1, SPINOR_STEP);
    let mut loose = options();
    loose.tolerance = 1e-6;
    let moments = [[0., 0., 0.5]; 2];
    let s64 = wide
        .spinor_kohn_sham_noncollinear("lda", 1, &moments, None, &reference_options())
        .unwrap();
    let s32 = narrow
        .spinor_kohn_sham_noncollinear("lda", 1, &moments, None, &loose)
        .unwrap();
    let q = Request {
        num_states: 2,
        approximation: Approximation::TammDancoff,
        spin: None,
        coupling: Kernel::Adiabatic,
        tolerance: 1e-5,
        max_iterations: 100,
        irrep_blocks: Blocking::Auto,
    };
    let a = excited_state(&wide, &s64, &q, 0).unwrap();
    let b = excited_state(&narrow, &s32, &q, 0).unwrap();
    let widened: Vec<f64> = b
        .gradient
        .total
        .as_slice()
        .iter()
        .map(|v| f64::from(*v))
        .collect();
    compare(
        "fully polarized spinor H2+ total gradient",
        a.gradient.total.as_slice(),
        &widened,
        PART_ULPS,
    );
}

/// Two-component Hartree-Fock differentiates its excited state in float32 on its float32 spinor
/// reference, the one-electron H2+ with its moment along the bond, against float64: the lowest
/// root in `approximation`. Measured 46 (Tamm-Dancoff, CIS) and 47 (Casida, TDHF) epsilons; the
/// closed-shell H2 gave 170 and 102 at three times the cost (its exact-exchange gradient pairs
/// two spinors), so the Python tests hold it on a PAW-LCAO H2.
fn spinor_hartree_fock_gradient(approximation: Approximation) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let positions = [[0., 0., -0.7], [0., 0., 0.7]];
    // Both precisions on one coarse grid: the comparison does not depend on it.
    let wide = integrals_on(&ctx, &positions, "lda", 1, None, HF_STEP);
    let narrow = integrals_float32_on(&ctx, &positions, "lda", 1, HF_STEP);
    let mut loose = options();
    loose.tolerance = 1e-6;
    let moments = [[0., 0., 0.5]; 2];
    let s64 = wide
        .mean_field_noncollinear("ghf", 1, &moments, None, &reference_options())
        .unwrap();
    let s32 = narrow
        .mean_field_noncollinear("ghf", 1, &moments, None, &loose)
        .unwrap();
    assert!(s64.converged && s32.converged);
    let q = Request {
        num_states: 2,
        approximation,
        spin: None,
        coupling: Kernel::Adiabatic,
        tolerance: 1e-5,
        max_iterations: 100,
        irrep_blocks: Blocking::Auto,
    };
    let a = excited_state(&wide, &s64, &q, 0).unwrap();
    let b = excited_state(&narrow, &s32, &q, 0).unwrap();
    println!(
        "{}: excitation {:.8} against {:.8}",
        approximation.name(),
        b.excitation,
        a.excitation
    );
    let widened: Vec<f64> = b
        .gradient
        .total
        .as_slice()
        .iter()
        .map(|v| f64::from(*v))
        .collect();
    compare(
        &format!(
            "spinor Hartree-Fock H2+ {} total gradient",
            approximation.name()
        ),
        a.gradient.total.as_slice(),
        &widened,
        PART_ULPS,
    );
}

#[test]
fn the_float32_spinor_hartree_fock_tamm_dancoff_gradient_is_the_float64_one() {
    spinor_hartree_fock_gradient(Approximation::TammDancoff);
}

#[test]
fn the_float32_spinor_hartree_fock_casida_gradient_is_the_float64_one() {
    spinor_hartree_fock_gradient(Approximation::Casida);
}
