//! The third reference of every channel (G4-3): an unbound scattering wave at the recipe's
//! `third_reference` energy gives each channel a projector more, and the smooth channel scatters
//! like the all-electron one at the energies the empty states of a GW or BSE calculation sample.
use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::diagnose::{diagnose_record, reference::AeLogs, scattering::HIGH_ENERGY};
use mandacaru_paw::generate::generate;
use mandacaru_paw::generate::recipe::Recipe;

fn lithium(third: Option<f64>) -> Recipe {
    let mut recipe = Recipe::for_dataset("Li", "lda", Treatment::Scalar).unwrap();
    recipe.third_reference = third;
    recipe
}

#[test]
fn a_third_reference_adds_a_projector_to_every_channel_and_improves_the_scattering_above_one_hartree(
) {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let two = generate(&ctx, &lithium(None)).unwrap().dataset;
    let three = generate(&ctx, &lithium(Some(1.5))).unwrap().dataset;
    for (l, channel) in &three.channels {
        let own = two.channels[l].reference_energies.data().len();
        let energies = channel.reference_energies.data();
        assert_eq!(energies.len(), own + 1, "l={l}");
        assert!((energies[own] - 1.5).abs() < 1e-12, "l={l}: {energies:?}");
    }
    let worst = |dataset: &mandacaru_paw::record::PawDataset| {
        let diagnosis = diagnose_record(&ctx, dataset, None, &mut AeLogs::new()).unwrap();
        diagnosis.high_phases.values().copied().fold(0f64, f64::max)
    };
    let (before, after) = (worst(&two), worst(&three));
    eprintln!("Li: worst phase error to +{HIGH_ENERGY} Ha, two references {before:.4} rad, three {after:.4} rad");
    assert!(
        after < before,
        "the third reference must reduce the high-energy phase error: {before} -> {after}"
    );
}
