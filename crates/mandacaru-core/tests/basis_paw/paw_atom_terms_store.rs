//! The one-center terms of a species (`atom_terms::build`): a species asked for twice is built
//! once, what the second call gets is bit for bit what the first built, a species with other
//! numbers is another entry, and a context held to a small memory budget always builds, charged
//! the same as a build.
//!
//! Reads the shipped library: `MANDACARU_PAW_PATH`; a missing one fails the test.
use mandacaru_math::Context;
use mandacaru_paw::{atom_terms, atom_terms::AtomTerms, data::Species, record::PawDataset};
use std::path::PathBuf;

/// A budget below the one from which finished terms are served from the store.
const BUILDS: usize = 200 << 20;
const AMPLE: usize = 1 << 30;

fn species(ctx: &Context, symbol: &str) -> Species {
    let root = std::env::var_os("MANDACARU_PAW_PATH")
        .filter(|v| !v.is_empty())
        .expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(root).join(format!("lda-sr/{symbol}.parquet"));
    let ds = PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Species::from_dataset(ctx, &ds, true, false).unwrap()
}

/// Every number of the terms, as the text that prints every bit.
fn text(terms: &AtomTerms) -> String {
    let projectors: Vec<_> = terms
        .projectors
        .iter()
        .map(|p| (p.channel, p.radial, p.l, p.m))
        .collect();
    let multipoles: Vec<_> = terms
        .multipoles
        .iter()
        .map(|m| (m.l, m.m, m.block.as_slice().to_vec()))
        .collect();
    let factors: Vec<_> = terms
        .factors
        .iter()
        .map(|f| f.as_slice().to_vec())
        .collect();
    format!(
        "{projectors:?}\n{:?}\n{:?}\n{:?}\n{multipoles:?}\n{factors:?}\n{:?}",
        terms.coupling.as_slice(),
        terms.ks_difference.as_slice(),
        terms.overlap.as_slice(),
        terms.weights
    )
}

/// The terms of a species and what the context holds while they are alive.
fn built(limit: usize, symbol: &str) -> (String, usize) {
    let ctx = Context::new(Some(1), limit).unwrap();
    let species = species(&ctx, symbol);
    let before = ctx.memory_used();
    let terms = atom_terms::build(&ctx, &species).unwrap();
    let held = ctx.memory_used() - before;
    (text(&terms), held)
}

#[test]
fn terms_asked_for_twice_are_the_ones_built_and_a_small_budget_always_builds() {
    let (first, held_first) = built(AMPLE, "O");
    let (second, held_second) = built(AMPLE, "O");
    assert_eq!(second, first, "the stored terms differ from the built ones");
    assert_eq!(held_second, held_first, "the budget is charged differently");
    let (limited, held_limited) = built(BUILDS, "O");
    assert_eq!(limited, first, "a limited context builds other terms");
    assert_eq!(
        held_limited, held_first,
        "the budget is charged differently"
    );
    let (other, _) = built(AMPLE, "N");
    assert_ne!(other, first, "two species share one entry");
}

#[test]
fn a_species_with_one_changed_number_is_another_entry() {
    let ctx = Context::new(Some(1), AMPLE).unwrap();
    let mut changed = species(&ctx, "O");
    let original = text(&atom_terms::build(&ctx, &species(&ctx, "O")).unwrap());
    changed.channels[0].overlap[(0, 0)] += 1e-9;
    let terms = text(&atom_terms::build(&ctx, &changed).unwrap());
    assert_ne!(
        terms, original,
        "a changed overlap was served the old terms"
    );
}
