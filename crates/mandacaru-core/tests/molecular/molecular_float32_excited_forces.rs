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
use paw_forces_support::synthetic::{integrals, integrals_float32, options, H2};

/// The bound of each part, in float32 epsilons of the largest float64 value of it. Measured 10 to
/// 913 epsilons (the triplet total gradient the largest, the ground-state part 318 to 565: the
/// float32 reference is converged to 1e-6, and a gradient is linear in its density error); the
/// bound is about four times the largest.
const PART_ULPS: f64 = 4096.;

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
fn the_float32_excited_state_gradient_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = integrals(&ctx, &H2, "lda");
    let narrow = integrals_float32(&ctx, &H2, "lda", 1);
    let mut loose = options();
    loose.tolerance = 1e-6;
    let ks64 = wide.kohn_sham("lda", [1, 1], false, &options()).unwrap();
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
    let hf64 = wide.mean_field("rhf", [1, 1], &options()).unwrap();
    let hf32 = narrow.mean_field("rhf", [1, 1], &loose).unwrap();
    assert!(hf32.converged);
    let q = request(Spin::Singlet);
    parts(
        "RHF singlet",
        &excited_state(&wide, &hf64, &q, 0).unwrap(),
        &excited_state(&narrow, &hf32, &q, 0).unwrap(),
    );
}
