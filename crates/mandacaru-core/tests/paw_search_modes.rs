//! The four modes of the search (`Keep`, `Flag`, `Refuse`, `Repair`) and the choices a caller
//! can pin, on recipes that are ghost-ridden or incomplete on purpose: oxygen with its local
//! potential lowered by 3 Ha binds an extra s state at -0.868 Ha (8,677 ghost tolerances), and
//! the unitary aluminum without its 5 Ha raise misses an intruding hydrogen 1s by 1.19. Every
//! error text is checked for its cause. The attempt table is in `paw_search_table.rs`.
mod paw_search_support;

use mandacaru_core::models::relativity::Treatment;
use mandacaru_core::paw::diagnose::Diagnosis;
use mandacaru_core::paw::diagnose::{ghosts::GHOST_TOLERANCE, reference::AeLogs};
use mandacaru_core::paw::generate::{
    generate_with_atom,
    ranking::Badness,
    recipe::Recipe,
    reference::solve_reference,
    search::{
        examine, general, search, search_reviewed, search_with_atom, Attempt, Error, Faithful,
        Mode, Options, Pinned, Review, Searched, Why,
    },
};
use paw_search_support::{context, nan_min};

/// Oxygen with the local potential lowered 3 Ha below its table value: the first construction
/// binds an s ghost at -0.8677 Ha, and zero norm deficit (the first remedy) removes it.
fn ghosted_oxygen() -> Recipe {
    let base = Recipe::for_dataset("O", "lda", Treatment::Scalar).unwrap();
    Recipe {
        local_shift: -3.0,
        ..base
    }
}

/// The options of a search over a recipe whose odd settings are the generator's own to repair
/// (these recipes lower the local potential or shorten its radius on purpose): nothing is
/// pinned. A recipe whose `local_shift` a caller assigned is pinned by `Options::new`.
fn free(mode: Mode) -> Options {
    Options {
        mode,
        pinned: Pinned::default(),
    }
}

fn run(recipe: &Recipe, options: &Options) -> Result<Searched, Error> {
    let ctx = context();
    let atom = solve_reference(&ctx, recipe).unwrap();
    search_with_atom(&ctx, recipe, options, &atom)
}

fn texts(searched: &Searched) -> Vec<String> {
    searched.tried.iter().map(|t| t.to_string()).collect()
}

#[test]
fn keep_returns_the_ghosted_first_construction_unexamined() {
    let recipe = ghosted_oxygen();
    let ctx = context();
    let atom = solve_reference(&ctx, &recipe).unwrap();
    let kept = search_with_atom(&ctx, &recipe, &free(Mode::Keep), &atom).unwrap();
    assert_eq!((kept.index, kept.label.as_str()), (0, "first construction"));
    assert!(kept.diagnosis.is_none() && kept.tried.is_empty() && !kept.flagged);
    let d = examine(&ctx, &kept.generated, &atom, &mut AeLogs::new()).unwrap();
    let depth = d.ghosts[&0];
    assert!(
        (depth + 0.8677).abs() < 5e-4,
        "the first construction binds an s ghost at {depth} Ha"
    );
    assert!(-depth / GHOST_TOLERANCE > 8000.0);
}

#[test]
fn repair_finds_the_attempt_that_removes_the_ghost() {
    let recipe = ghosted_oxygen();
    let searched = run(&recipe, &free(Mode::Repair)).unwrap();
    assert_eq!(
        (searched.index, searched.label.as_str()),
        (1, "norm_deficit=0")
    );
    assert!(searched.tried.is_empty() && !searched.flagged);
    let d = searched.diagnosis.as_ref().unwrap();
    assert!(d.is_clean() && d.ghosts.is_empty() && d.missing.is_empty());
    assert_eq!(searched.generated.dataset.defects, Default::default());
    // The same input gives the same attempt and the same construction.
    let again = run(&recipe, &free(Mode::Repair)).unwrap();
    assert_eq!(
        (again.index, &again.label),
        (searched.index, &searched.label)
    );
    assert_eq!(
        again.generated.dataset.one_center_energy.to_bits(),
        searched.generated.dataset.one_center_energy.to_bits()
    );
}

#[test]
fn the_production_path_repairs_the_same_way() {
    // `search` solves its own atom and uses the variational radial scheme.
    let ctx = context();
    let recipe = ghosted_oxygen();
    let searched = search(&ctx, &recipe, &free(Mode::Flag)).unwrap();
    assert_eq!(searched.label, "norm_deficit=0");
    assert!(!searched.flagged);
}

#[test]
fn refuse_raises_naming_the_ghost() {
    let recipe = ghosted_oxygen();
    let error = run(&recipe, &free(Mode::Refuse)).unwrap_err();
    let text = error.to_string();
    assert!(
        text.starts_with(
            "O: ghost state below the reference (l=0 -0.868 Ha) and ghosts='refuse'.  Leave the cutoffs"
        ),
        "{text}"
    );
    assert!(matches!(error, Error::Refused { .. }));
}

#[test]
fn a_choice_pinned_by_the_caller_is_refused_not_overridden() {
    let recipe = ghosted_oxygen();
    let pinned = Pinned {
        local_shift: true,
        ..Pinned::default()
    };
    for mode in [Mode::Repair, Mode::Flag] {
        let error = run(&recipe, &Options { mode, pinned }).unwrap_err();
        let text = error.to_string();
        assert!(
            text.starts_with(
                "O: ghost state below the reference (l=0 -0.868 Ha) with local_shift fixed by the caller."
            ),
            "{mode:?}: {text}"
        );
    }
    let two = Pinned {
        r_cut: true,
        local_shift: true,
        r_cut_local: false,
    };
    assert_eq!(two.names(), ["r_cut", "local_shift"]);
}

/// Silicon with a local radius a tenth of the cutoff: every one of the 33 constructions binds an
/// s ghost between -7.9 and -35 Ha, so no remedy removes it.
fn hopeless_silicon() -> Recipe {
    let base = Recipe::for_dataset("Si", "lda", Treatment::Scalar).unwrap();
    Recipe {
        local_factor: 0.1,
        local_shift: 0.0,
        ..base
    }
}

/// Repair of silicon with the zero-deficit construction already first: its first remedy is the
/// first construction, so the search must not build it twice.
fn duplicated_silicon() -> Recipe {
    Recipe {
        norm_deficit: 0.0,
        local_factor: 0.2,
        local_shift: 0.0,
        ..Recipe::for_dataset("Si", "lda", Treatment::Scalar).unwrap()
    }
}

/// Aligned with the generator this replaces: a `local_shift` the caller assigned is a choice
/// the repair would change, so a ghost it binds is refused with the cause, never repaired and
/// never returned flagged. Live Python, oxygen with `local_shift=-3.0` and `ghosts="repair"`
/// (and `"flag"`): `GhostStateError: O: ghost state below the reference (l=0 -0.868 Ha) with
/// local_shift fixed by the caller.  Leave the cutoffs and the local potential to the
/// generator, or pass ghosts='keep' to study it.`
#[test]
fn a_local_shift_assigned_by_the_caller_is_refused_with_the_python_cause() {
    let recipe = ghosted_oxygen();
    assert!(
        Pinned::of(&recipe).local_shift,
        "the shift differs from the table's"
    );
    let expected = "O: ghost state below the reference (l=0 -0.868 Ha) with local_shift fixed by \
                    the caller.  Leave the cutoffs and the local potential to the generator, or \
                    pass ghosts='keep' to study it.";
    for mode in [Mode::Repair, Mode::Flag] {
        let error = run(&recipe, &Options::new(&recipe, mode)).unwrap_err();
        assert!(matches!(error, Error::Refused { .. }), "{mode:?}");
        assert_eq!(error.to_string(), expected, "{mode:?}");
    }
    // The control: the same recipe with nothing pinned is repaired, so the refusal is the pin's.
    let repaired = run(&recipe, &free(Mode::Repair)).unwrap();
    assert_eq!(repaired.label, "norm_deficit=0");
    // And the table's own shift is not a choice of the caller's.
    let table = Recipe::for_dataset("O", "lda", Treatment::Scalar).unwrap();
    assert_eq!(Pinned::of(&table), Pinned::default());
}

/// When the first construction cannot be built the search plans its remedies from
/// `channel_radii`, which must be the radii that construction would have had: for oxygen (and for
/// lithium, whose empty p channel takes the widest sphere) they equal the radii of the built one.
#[test]
fn the_radii_a_failed_first_construction_would_have_had_are_those_of_the_built_one() {
    use mandacaru_core::models::relativity::Treatment;
    use mandacaru_core::paw::generate::{
        channel_radii, generate_with_atom, recipe::Recipe, reference::solve_reference,
    };
    let ctx = mandacaru_core::Context::new(Some(1), 1 << 30).unwrap();
    for symbol in ["O", "Li"] {
        let recipe = Recipe::for_dataset(symbol, "lda", Treatment::Scalar).unwrap();
        let atom = solve_reference(&ctx, &recipe).unwrap();
        let built = generate_with_atom(&ctx, &recipe, &atom).unwrap();
        let planned = channel_radii(&ctx, &recipe, &atom).unwrap();
        let radii = built
            .dataset
            .channels
            .iter()
            .map(|(&l, c)| (l as usize, c.r_cut))
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(planned, radii, "{symbol}");
    }
}
