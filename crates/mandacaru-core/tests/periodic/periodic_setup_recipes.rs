//! The element recipes a setup was made from are saved whole in its snapshot, and the snapshot's
//! load refuses a map longer than the atom list. The setup therefore refuses, by name, a recipe
//! for an element the structure does not have, so that no request saves a snapshot its own load
//! would refuse; a request whose recipes are the structure's elements saves and loads.
use crate::setup_support;

use mandacaru_math::{Context, Error};
use mandacaru_periodic::{setup::parse::create_setup, Crystal};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// A single-zeta recipe for each of `symbols`.
fn recipes(symbols: &[&str]) -> BTreeMap<String, Value> {
    symbols
        .iter()
        .map(|symbol| {
            (
                (*symbol).to_string(),
                json!({"zetas": 1, "polarizations": 0, "cutoff": "auto"}),
            )
        })
        .collect()
}

#[test]
fn a_recipe_for_an_element_the_structure_lacks_is_refused_at_setup_by_name() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    {
        let (mut input, datasets) = setup_support::silicon().input(&ctx);
        input.recipes = Some(recipes(&["Si", "Ge", "Sn"]));
        let refused = create_setup(&ctx, input, datasets).err();
        match refused {
            Some(Error::Invalid(message)) => assert!(
                message.contains("Ge, Sn") && message.contains("does not have"),
                "{message}"
            ),
            other => panic!("expected a refusal by name, got {other:?}"),
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_recipes_of_a_valid_request_are_saved_in_the_snapshot_and_load_back() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    {
        let (mut input, datasets) = setup_support::silicon().input(&ctx);
        input.recipes = Some(recipes(&["Si"]));
        let crystal = create_setup(&ctx, input, datasets)
            .unwrap()
            .build(&ctx)
            .unwrap();
        let snapshot = setup_support::snapshot_json(&crystal);
        let saved = snapshot["setup"]["recipe"]["recipes"]
            .as_object()
            .expect("the recipes were saved");
        assert_eq!(saved.keys().collect::<Vec<_>>(), ["Si"]);
        let loaded = Crystal::from_json(&ctx, &snapshot.to_string()).unwrap();
        let kept = loaded
            .description
            .as_ref()
            .and_then(|d| d.recipe.as_ref())
            .and_then(|r| r.recipes.as_ref())
            .expect("the loaded description holds the recipes");
        assert_eq!(kept.keys().collect::<Vec<_>>(), ["Si"]);
    }
    assert_eq!(ctx.memory_used(), 0);
}
