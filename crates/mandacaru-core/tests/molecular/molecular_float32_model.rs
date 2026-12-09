//! The second-quantized model of a float32 reference, formed in float32 arithmetic from the
//! orbitals to the Pauli coefficients (`MeanField::<f32>::model`: the one-body matrix, the packed
//! two-body tensor, the constant and the qubit operator are `f32`), against the model of the
//! float64 reference of the same molecule.
//!
//! Each quantity has its bound, `ULPS` float32 epsilons times the largest element of the float64
//! quantity ([`bound`]). The two references are different SCF states (each converged in its own
//! arithmetic), so the models differ by the rounding of the orbitals as well as of the
//! transformation; the case prints each measurement beside its bound.
use crate::paw_forces_support;

use mandacaru_math::Context;
use paw_forces_support::synthetic::{integrals, integrals_float32, options, solve, Method};
use std::collections::HashMap;

/// The bound of the one-body matrix and of the two-body tensor, in float32 epsilons of the
/// largest element, and of the Pauli coefficients of the operator, in epsilons of the largest
/// coefficient. Each is pinned at about twice the measurement the case prints: the one-body
/// matrix 3.50e-6 over 1.111 (26 epsilons), the two-body tensor 1.96e-5 over 0.782 (210), the
/// Pauli coefficients 2.86e-5 over 13.9 (17), the constant 2.2e-8 Ha. The two-body tensor is
/// the largest because each of its elements sums the rounding of four orbital transforms, and
/// the two references are separate float32 SCF states.
const ONE_BODY_ULPS: f64 = 64.;
const TWO_BODY_ULPS: f64 = 512.;
const PAULI_ULPS: f64 = 40.;

/// `ulps` float32 epsilons times `scale`.
fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

#[test]
fn a_float32_model_is_the_float64_model_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let wide = integrals(&ctx, &positions, "lda");
        let narrow = integrals_float32(&ctx, &positions, "lda", 1);
        let state64 = solve(&wide, Method::Hf("rhf"), [1, 1]);
        let state32 = {
            let mut o = options();
            o.tolerance = 1e-6;
            narrow.mean_field("rhf", [1, 1], &o).unwrap()
        };
        assert!(state32.converged);
        let model64 = state64.model(&wide).unwrap();
        let model32 = state32.model(&narrow).unwrap();
        assert_eq!(model32.m, model64.m);
        assert_eq!(model32.two.is_packed(), model64.two.is_packed());

        // The constant (nuclear repulsion included) and the one-body matrix.
        let constant = (f64::from(model32.constant) - model64.constant).abs();
        let one_scale = model64
            .one
            .as_slice()
            .iter()
            .fold(0f64, |a, v| a.max(v.norm()));
        let one_worst = model32
            .one
            .as_slice()
            .iter()
            .zip(model64.one.as_slice())
            .fold(0f64, |a, (x, y)| {
                a.max(
                    (f64::from(x.re) - y.re)
                        .abs()
                        .max((f64::from(x.im) - y.im).abs()),
                )
            });
        let one_limit = bound(ONE_BODY_ULPS, one_scale);
        println!(
            "float32 against float64 H2 model: constant {constant:.3e} Ha, one-body {one_worst:.3e} \
             Ha over {one_scale:.3e} ({:.1} epsilons), bound {one_limit:.3e} ({ONE_BODY_ULPS} \
             epsilons)",
            one_worst / (f64::from(f32::EPSILON) * one_scale)
        );
        assert!(one_worst <= one_limit, "{one_worst:e} > {one_limit:e}");

        // The two-body tensor, element by element.
        let n = model64.m;
        let two_scale = model64.two.max_norm();
        let mut two_worst = 0f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let (x, y) = (model32.two.get(p, q, r, s), model64.two.get(p, q, r, s));
                        two_worst = two_worst.max((f64::from(x.re) - y.re).abs());
                    }
                }
            }
        }
        let two_limit = bound(TWO_BODY_ULPS, two_scale);
        println!(
            "float32 against float64 H2 model: two-body {two_worst:.3e} Ha over {two_scale:.3e} \
             ({:.1} epsilons), bound {two_limit:.3e} ({TWO_BODY_ULPS} epsilons)",
            two_worst / (f64::from(f32::EPSILON) * two_scale)
        );
        assert!(two_worst <= two_limit, "{two_worst:e} > {two_limit:e}");

        // The qubit operator: the same Pauli strings, coefficients to float32 accuracy. The
        // operator of the float32 model holds `f32` coefficients from the mapping on.
        let operator32 = model32.operator(&ctx, "jordan_wigner").unwrap();
        let operator64 = model64.operator(&ctx, "jordan_wigner").unwrap();
        let by_string: HashMap<(u64, u64), _> = operator64
            .terms
            .iter()
            .map(|t| ((t.x, t.z), t.coefficient))
            .collect();
        let pauli_scale = operator64
            .terms
            .iter()
            .fold(0f64, |a, t| a.max(t.coefficient.norm()));
        let mut pauli_worst = 0f64;
        for term in &operator32.terms {
            let reference = by_string
                .get(&(term.x, term.z))
                .copied()
                .unwrap_or_default();
            pauli_worst = pauli_worst.max(
                (f64::from(term.coefficient.re) - reference.re)
                    .abs()
                    .max((f64::from(term.coefficient.im) - reference.im).abs()),
            );
        }
        let pauli_limit = bound(PAULI_ULPS, pauli_scale);
        println!(
            "float32 against float64 H2 model: {} Pauli terms against {}, coefficients \
             {pauli_worst:.3e} Ha over {pauli_scale:.3e} ({:.1} epsilons), bound {pauli_limit:.3e} \
             ({PAULI_ULPS} epsilons)",
            operator32.terms.len(),
            operator64.terms.len(),
            pauli_worst / (f64::from(f32::EPSILON) * pauli_scale)
        );
        assert!(
            pauli_worst <= pauli_limit,
            "{pauli_worst:e} > {pauli_limit:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
