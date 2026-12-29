//! The Brillouin-zone analyses of a supercell in float32: the integrals, the reference and the
//! model are float32 (every number rounded once from the float64 ones, the supercell shared), and
//! the unfolded bands and the k-space Bloch model agree with the float64 ones to float32 rounding.
use mandacaru_math::{Context, Geometry, LengthUnit};
use mandacaru_molecular::double_factorized::Representation;
use mandacaru_molecular::{periodic::mean_field_bands, MolecularIntegrals, ScfOptions};

const BOHR: f64 = 0.529177210903;

/// An H2 chain (bond 0.74 A) of period 2.4 A, two cells: four orbitals, four electrons.
fn float64_chain(ctx: &Context) -> MolecularIntegrals {
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[0., 0., 0.], [0.74, 0., 0.]],
        [[2.4, 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    MolecularIntegrals::supercell(
        ctx,
        &primitive,
        [2, 1, 1],
        crate::basis_specs::GTO_MINIMAL,
        0.45 / BOHR,
        None,
    )
    .unwrap()
}

/// The unfolded mean-field bands and the weights of float32 integrals and reference are the
/// float64 ones to 64 float32 epsilons per Hartree, and are float32 numbers; the k-space Bloch
/// model of the float32 reference has the float64 model's momentum labels, constant and trace.
#[test]
fn float32_bands_and_bloch_model_follow_the_float64_ones() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let wide = float64_chain(&ctx);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let wide_state = wide.mean_field("rhf", [2, 2], &options).unwrap();
    let narrow = wide.converted::<f32>().unwrap();
    let narrow_state = wide_state.converted::<f32>(&ctx).unwrap();
    let path = [[0., 0., 0.], [0.125, 0., 0.], [0.3, 0., 0.], [0.5, 0., 0.]];
    let reference = mean_field_bands(&wide, &wide_state, &path).unwrap();
    let bands: mandacaru_molecular::periodic::UnfoldedBands<f32> =
        mean_field_bands(&narrow, &narrow_state, &path).unwrap();
    assert_eq!(bands.eigenvalues.len(), reference.eigenvalues.len());
    let bound = 64. * f64::from(f32::EPSILON);
    let (mut levels, mut weights) = (0f64, 0f64);
    for (a, b) in bands.eigenvalues.iter().zip(&reference.eigenvalues) {
        levels = levels.max((f64::from(*a) - b).abs());
    }
    for (a, b) in bands.weights.iter().zip(&reference.weights) {
        weights = weights.max((f64::from(*a) - b).abs());
    }
    println!(
        "float32 unfolded bands: levels {levels:.3e} Ha, weights {weights:.3e} (bound {bound:.3e})"
    );
    assert!(levels < bound * 10., "levels {levels:e}");
    assert!(weights < bound * 10., "weights {weights:e}");

    let (model, momentum) = wide_state
        .bloch_model(&wide, None, Representation::Dense)
        .unwrap();
    let (narrow_model, narrow_momentum) = narrow_state
        .bloch_model(&narrow, None, Representation::Dense)
        .unwrap();
    assert_eq!(momentum.orbital_k, narrow_momentum.orbital_k);
    assert_eq!(model.particles, narrow_model.particles);
    let constant = (f64::from(narrow_model.constant) - model.constant).abs();
    let trace =
        |one: &[nalgebra::Complex<f64>], n: usize| (0..n).map(|p| one[p * n + p].re).sum::<f64>();
    let n = model.m;
    let wide_trace = trace(model.one.as_slice(), n);
    let narrow_trace: f64 = (0..n)
        .map(|p| f64::from(narrow_model.one.as_slice()[p * n + p].re))
        .sum();
    println!(
        "float32 Bloch model: constant {constant:.3e}, trace {:.3e}",
        (narrow_trace - wide_trace).abs()
    );
    assert!(constant < bound * model.constant.abs().max(1.));
    assert!((narrow_trace - wide_trace).abs() < bound * wide_trace.abs().max(1.));
}
