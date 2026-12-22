//! A float64 reference handed to a float32 problem (and the reverse) runs in the problem's
//! precision: its integrals, its state and its model are rounded once into the scalar of the run
//! (`MolecularIntegrals::converted`, `MeanField::converted`, `Model::converted`), and the device
//! force of the converted reference is the float32 force of the molecule. The case checks each
//! conversion against the number it rounds, and the force at float32 against the float64 one.
use crate::paw_forces_support;

use mandacaru_math::Context;
use mandacaru_quantum::{properties, response, response::MeasuredDensities, ModelProblem};
use paw_forces_support::synthetic::{integrals, solve, Method, H2};

/// The bound of the float32 force of the converted reference from the float64 one, Hartree per
/// Bohr (measured 3.1e-7 over a largest component of 0.177; the bound is about five times it).
const FORCE_TOLERANCE: f64 = 1.5e-6;

#[test]
fn a_float64_reference_converted_to_float32_gives_the_float32_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = integrals(&ctx, &H2, "lda");
    let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
    let spec = r#"{"orbitals": 4, "method": "mp2"}"#;
    let model = reference.active_model(&base, spec).unwrap();

    // Each conversion is the rounding of the number it converts.
    let base32 = base.converted::<f32>().unwrap();
    let reference32 = reference.converted::<f32>(&ctx).unwrap();
    let model32 = model.converted::<f32>(&ctx).unwrap();
    assert_eq!(base32.nuclear, base.nuclear as f32);
    assert_eq!(
        base32.overlap.as_slice()[1],
        base.overlap.as_slice()[1] as f32
    );
    assert_eq!(
        reference32.electronic_energy,
        reference.electronic_energy as f32
    );
    assert_eq!(model32.constant, model.constant as f32);
    assert_eq!(model32.m, model.m);
    assert_eq!(model32.particles, model.particles);
    for (a, b) in model32.one.as_slice().iter().zip(model.one.as_slice()) {
        assert_eq!((a.re, a.im), (b.re as f32, b.im as f32));
    }
    let n = model.m;
    for p in 0..n {
        for q in 0..n {
            let (x, y) = (model32.two.get(p, q, q, p), model.two.get(p, q, q, p));
            assert_eq!(x.re, y.re as f32);
        }
    }

    // The force of the reference at float64 and at float32 from the same state of the model.
    let problem = model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let prepared = problem.prepare_state(&[], &[], true).unwrap();
    let basis = problem.register("conversion").unwrap();
    let rdms =
        properties::spatial_rdms(&ctx, &problem.encoding, basis, prepared.as_slice()).unwrap();
    let one: Vec<f64> = rdms.one.as_slice().iter().map(|v| v.re).collect();
    let two: Vec<f64> = rdms.two.as_slice().iter().map(|v| v.re).collect();
    let measured = MeasuredDensities {
        one: &one,
        two: &two,
        one_error: None,
        two_error: None,
    };
    let wide =
        response::device_gradient(&base, &reference, &model, &measured, None, false).unwrap();

    let one32: Vec<f32> = one.iter().map(|&v| v as f32).collect();
    let two32: Vec<f32> = two.iter().map(|&v| v as f32).collect();
    let measured32 = MeasuredDensities {
        one: &one32,
        two: &two32,
        one_error: None,
        two_error: None,
    };
    let narrow =
        response::device_gradient(&base32, &reference32, &model32, &measured32, None, false)
            .unwrap();
    let worst = wide
        .gradient
        .as_slice()
        .iter()
        .zip(narrow.gradient.as_slice())
        .fold(0f64, |d, (x, y)| d.max((x - f64::from(*y)).abs()));
    let scale = wide
        .gradient
        .as_slice()
        .iter()
        .fold(0f64, |s, v| s.max(v.abs()));
    println!(
        "float32 force of a converted float64 reference: worst difference {worst:.3e} Ha/Bohr \
         over {scale:.3e}, bound {FORCE_TOLERANCE:e}"
    );
    assert!(scale > 1e-3, "the force vanishes: the case tests nothing");
    assert!(worst <= FORCE_TOLERANCE, "{worst:e} > {FORCE_TOLERANCE:e}");

    // The way back is the widened reference.
    let back = reference32.converted::<f64>(&ctx).unwrap();
    assert_eq!(
        back.electronic_energy,
        f64::from(reference32.electronic_energy)
    );
}
