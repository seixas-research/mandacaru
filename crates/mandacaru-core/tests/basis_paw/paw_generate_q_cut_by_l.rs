//! A per-channel wave-vector cutoff (`Recipe::q_cut_by_l`): unset (or equal to the scalar) is the
//! scalar path bit for bit, and a named channel is generated and stored with its own cutoff.
use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::generate::{generate, recipe::Recipe};
use std::collections::BTreeMap;

#[test]
fn a_named_channel_keeps_its_own_cutoff_and_unset_is_the_scalar_path() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let recipe = Recipe::for_dataset("Li", "lda", Treatment::Scalar).unwrap();
    let scalar = generate(&ctx, &recipe).unwrap().dataset;

    let mut same = recipe.clone();
    same.q_cut_by_l = BTreeMap::from([(0, recipe.q_cut), (1, recipe.q_cut)]);
    let same = generate(&ctx, &same).unwrap().dataset;
    for ((name, a), (_, b)) in scalar.tables().into_iter().zip(same.tables()) {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{name} moved"
        );
    }

    let mut harder = recipe.clone();
    harder.q_cut_by_l = BTreeMap::from([(1, recipe.q_cut + 2.)]);
    let harder = generate(&ctx, &harder).unwrap().dataset;
    assert_eq!(harder.q_cut, recipe.q_cut, "the dataset keeps the scalar");
    assert_eq!(harder.channels[&1].q_cut, recipe.q_cut + 2.);
    assert_eq!(harder.channels[&0].q_cut, recipe.q_cut);
    assert!(scalar.channels.values().all(|c| c.q_cut == recipe.q_cut));
    let (a, b) = (&scalar.channels[&0], &harder.channels[&0]);
    assert_eq!(
        a.residual_kinetic.data(),
        b.residual_kinetic.data(),
        "the s channel is untouched"
    );
}
