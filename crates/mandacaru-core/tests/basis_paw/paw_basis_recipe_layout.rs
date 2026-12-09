//! The PAW-LCAO basis of an element (`basis_recipe::species`) on the context's workers: the
//! shells and the report of the confined orbitals are bitwise the same on any number of threads
//! and under a memory limit that leaves room for one task at a time. The states, the reference
//! orbital of the Gaussian polarization shell and the filters are separate tasks; the shells are
//! assembled in the order of the states.
//!
//! Reads the shipped library: `MANDACARU_PAW_PATH`; a missing one fails the test.
use mandacaru_math::Context;
use mandacaru_paw::{basis_recipe, basis_recipe::Recipe, record::PawDataset};
use serde_json::json;
use std::path::PathBuf;

fn read(ctx: &Context, set: &str, symbol: &str) -> PawDataset {
    let root = std::env::var_os("MANDACARU_PAW_PATH")
        .filter(|v| !v.is_empty())
        .expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(root).join(format!("{set}/{symbol}.parquet"));
    PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn recipe(energy_shift: serde_json::Value, polarization: &str, cutoff: f64) -> Recipe {
    Recipe::from_json(
        &json!({"zetas": 2, "polarizations": 1, "cutoff": cutoff, "energy_shift": energy_shift,
                "wall": [12.0, 0.6], "split_norm": 0.15, "tail_norms": [0.15, 0.31, 0.54],
                "polarization": polarization, "diffuse": null}),
        None,
    )
    .unwrap()
}

/// A memory limit below the one from which finished bases are served from the store: a context
/// held to it always builds, so these tests compare builds.
const BUILDS: usize = 200 << 20;

/// Every shell and the report of the basis of `symbol`, as the text that prints every bit, and
/// the most the context held.
fn basis(
    threads: usize,
    limit: usize,
    set: &str,
    symbol: &str,
    recipe: &Recipe,
) -> (String, usize) {
    let ctx = Context::new(Some(threads), limit).unwrap();
    let data = read(&ctx, set, symbol);
    let held = ctx.memory_used();
    let (shells, report) = basis_recipe::species(&ctx, &data, recipe).unwrap();
    assert_eq!(
        ctx.memory_used(),
        held,
        "{symbol}: the basis leaks a reservation"
    );
    if threads > 1 {
        assert!(
            ctx.workers_total() > 0,
            "{symbol}: no region ran on {threads} threads"
        );
    }
    (format!("{shells:?}\n{report:?}"), ctx.memory_peak())
}

#[test]
fn a_basis_is_bitwise_the_same_on_every_number_of_threads_and_under_a_tight_limit() {
    // Al has an empty d channel (its bound level is a task of the states); O is confined and
    // polarized by the Gaussian shell sized from the reference orbital; the unconfined recipe
    // takes the stored waves and the shells `r^k R_outer`.
    let cases = [
        ("pbe-sr", "Al", recipe(json!(0.1), "gaussian", 6.)),
        ("lda-sr", "O", recipe(json!(0.1), "gaussian", 6.)),
        ("lda-sr", "O", recipe(json!(null), "orbital", 6.)),
    ];
    for (set, symbol, recipe) in &cases {
        let (reference, peak) = basis(1, BUILDS, set, symbol, recipe);
        // The one-thread run's peak and a little more: the budget has room for the tasks of one
        // lane, not for the lanes of four threads.
        let tight = peak + (1 << 20);
        for (threads, limit) in [(2, BUILDS), (4, BUILDS), (4, tight)] {
            assert_eq!(
                basis(threads, limit, set, symbol, recipe).0,
                reference,
                "{symbol} on {threads} threads in {limit} bytes"
            );
        }
    }
}

/// The seconds the context has spent in the stage `name`.
fn seconds_in(ctx: &Context, name: &str) -> f64 {
    ctx.stage_seconds()
        .iter()
        .find(|(stage, _)| *stage == name)
        .map_or(0., |(_, seconds)| *seconds)
}

#[test]
fn a_basis_asked_for_twice_is_built_once_and_a_limited_context_always_builds() {
    // A cutoff no other test uses, so that the first call is a build whatever ran before.
    let asked = recipe(json!(0.1), "gaussian", 5.37);
    let next = recipe(json!(0.1), "gaussian", 5.38);
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let data = read(&ctx, "lda-sr", "O");
    let first = basis_recipe::species(&ctx, &data, &asked).unwrap();
    let built = seconds_in(&ctx, "basis filters");
    assert!(built > 0., "the first call builds");
    let again = Context::new(Some(2), 1 << 30).unwrap();
    let second = basis_recipe::species(&again, &read(&again, "lda-sr", "O"), &asked).unwrap();
    assert_eq!(
        seconds_in(&again, "basis filters"),
        0.,
        "the second call builds nothing"
    );
    assert_eq!(
        format!("{first:?}"),
        format!("{second:?}"),
        "the stored basis is the built one"
    );
    // A context held to a small budget builds, so that its refusals do not depend on what ran.
    let limited = Context::new(Some(2), BUILDS).unwrap();
    let third = basis_recipe::species(&limited, &read(&limited, "lda-sr", "O"), &asked).unwrap();
    assert!(seconds_in(&limited, "basis filters") > 0.);
    assert_eq!(format!("{first:?}"), format!("{third:?}"));
    // Another cutoff is another basis.
    let other = basis_recipe::species(&again, &read(&again, "lda-sr", "O"), &next).unwrap();
    assert_ne!(format!("{first:?}"), format!("{other:?}"));
}
