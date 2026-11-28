//! Negative controls of the search (A6): each wrong variant is the search itself with one piece
//! replaced through its own review hook (`search_reviewed`: the loop of `search.rs`, not a copy
//! of it in a test), run on the same ghost-ridden recipe and compared with what the faithful
//! search returns. A variant that does not change the selection, or changes it by less than 100
//! ghost tolerances, would mean the search does not depend on the piece that was broken.
//!
//! The recipe is oxygen with its local potential lowered by 3 Ha (an s ghost at -0.868 Ha); the
//! search removes it with the first remedy. The ranking control uses silicon with a short local
//! radius, whose first eight attempts all bind a ghost between -0.4 and -19.5 Ha.
use crate::paw_search_support;

use mandacaru_math::Context;
use mandacaru_models::{atom::Atom, relativity::Treatment};
use mandacaru_paw::{
    diagnose::ghosts::GHOST_TOLERANCE, diagnose::reference::AeLogs, diagnose::Diagnosis,
};
use mandacaru_paw::{
    generate::recipe::Recipe, generate::reference::solve_reference, generate::search::examine,
    generate::search::search_reviewed, generate::search::Attempt, generate::search::Error,
    generate::search::Faithful, generate::search::Mode, generate::search::Options,
    generate::search::Pinned, generate::search::Review, generate::search::Searched,
};
use paw_search_support::context;

fn ghosted_oxygen() -> Recipe {
    Recipe {
        local_shift: -3.0,
        ..Recipe::for_dataset("O", "lda", Treatment::Scalar).unwrap()
    }
}

/// Nothing pinned: the odd settings of these recipes are the generator's to repair.
fn free(mode: Mode) -> Options {
    Options {
        mode,
        pinned: Pinned::default(),
    }
}

/// The deepest ghost (Ha, negative) of a diagnosis, 0 when none; a NaN depth is returned as NaN.
fn deepest(d: &Diagnosis) -> f64 {
    d.ghosts.values().copied().fold(0., |a, b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.min(b)
        }
    })
}

fn search(
    ctx: &Context,
    recipe: &Recipe,
    atom: &Atom,
    mode: Mode,
    review: &dyn Review,
) -> Result<Searched, Error> {
    search_reviewed(ctx, recipe, &free(mode), atom, review)
}

/// The ghost of the construction a search returned, measured by the search's own `examine`.
fn ghost_of(ctx: &Context, atom: &Atom, searched: &Searched) -> f64 {
    deepest(&examine(ctx, &searched.generated, atom, &mut AeLogs::new()).unwrap())
}

/// A search without its first remedy.
struct SkipFirstRemedy;

impl Review for SkipFirstRemedy {
    fn remedies(&self, table: Vec<Attempt>) -> Vec<Attempt> {
        table.into_iter().skip(1).collect()
    }
}

#[test]
fn skipping_the_first_remedy_selects_another_attempt_and_a_different_construction() {
    let ctx = context();
    let recipe = ghosted_oxygen();
    let atom = solve_reference(&ctx, &recipe).unwrap();
    let oracle = search(&ctx, &recipe, &atom, Mode::Repair, &Faithful).unwrap();
    assert_eq!(oracle.label, "norm_deficit=0");
    let skipped = search(&ctx, &recipe, &atom, Mode::Repair, &SkipFirstRemedy).unwrap();
    assert_ne!(skipped.label, oracle.label);
    // And a different dataset: the oracle's construction keeps the lowered local potential at its
    // radius, the one this control keeps has the 0.75 times shorter radius and no lowering.
    let (a, b) = (
        oracle.generated.dataset.r_cut_local,
        skipped.generated.dataset.r_cut_local,
    );
    println!(
        "skipped remedy: {}; r_cut_local {a} against {b}; local_shift {} against {}",
        skipped.label, oracle.generated.dataset.local_shift, skipped.generated.dataset.local_shift
    );
    assert!(
        (a - b).abs() / a > 100.0 * 1e-12,
        "the local radius moved by {:.2e}",
        (a - b).abs() / a
    );
    assert_ne!(
        oracle.generated.dataset.local_shift,
        skipped.generated.dataset.local_shift
    );
}

#[test]
fn keeping_the_first_attempt_always_returns_the_ghost_the_repair_removes() {
    let ctx = context();
    let recipe = ghosted_oxygen();
    let atom = solve_reference(&ctx, &recipe).unwrap();
    let repaired = search(&ctx, &recipe, &atom, Mode::Repair, &Faithful).unwrap();
    let kept = search(&ctx, &recipe, &atom, Mode::Keep, &Faithful).unwrap();
    // The oracle is the Repair result: clean, and a different construction from the first.
    assert!(repaired.diagnosis.as_ref().unwrap().is_clean());
    assert_eq!((repaired.index, kept.index), (1, 0));
    assert_ne!(
        repaired.generated.dataset.one_center_energy.to_bits(),
        kept.generated.dataset.one_center_energy.to_bits(),
        "the repair changed the construction"
    );
    let (clean, ghost) = (
        ghost_of(&ctx, &atom, &repaired),
        ghost_of(&ctx, &atom, &kept),
    );
    println!(
        "keep: ghost {ghost:+.4} Ha ({:.0} tolerances); repair: {clean}",
        -ghost / GHOST_TOLERANCE
    );
    assert_eq!(clean, 0.0);
    assert!(-ghost / GHOST_TOLERANCE > 100.0);
}
