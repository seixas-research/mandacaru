//! The recipe of a PAW-LCAO / UPAW-LCAO dataset (`paw::generate::recipe` and the policy tables
//! behind it, A3): every tabulated dataset resolves to a valid recipe that carries its own
//! table entries, and the refusals.
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::record::Family;
use mandacaru_paw::{generate::recipe::Cutoffs, generate::recipe::Nlcc, generate::recipe::Recipe};
use mandacaru_paw::{
    generate::tables_cutoffs, generate::tables_elements as elements, generate::tables_repairs,
    generate::tables_upaw,
};
use std::collections::BTreeMap;

#[test]
fn every_tabulated_dataset_resolves_to_a_valid_recipe_that_carries_its_table_entries() {
    let recipe = |symbol: &str, functional: &str| {
        Recipe::for_dataset(symbol, functional, Treatment::Scalar)
            .unwrap_or_else(|e| panic!("{symbol}/{functional}: {e}"))
    };
    // The generic constants are the policy tables' own.
    let reference = recipe("O", "lda");
    assert_eq!(reference.n_bessel, elements::N_BESSEL);
    assert_eq!(reference.q_cut, elements::Q_CUT);
    let mut checked = 0;
    for (symbol, functional, table) in tables_cutoffs::dataset_entries() {
        let resolved = recipe(symbol, functional);
        assert_eq!(resolved.family, Family::PawLcao);
        assert_eq!(resolved.cutoffs, Cutoffs::Rule);
        assert_eq!(resolved.nlcc, Nlcc::SmoothCore);
        assert_eq!(resolved.extra_l, 0);
        assert!(resolved.local_radius.is_none());
        assert!(!resolved.cutoff_table.is_empty(), "{symbol}/{functional}");
        assert_eq!(
            resolved.cutoff_table,
            table.iter().copied().collect::<BTreeMap<_, _>>(),
            "{symbol}/{functional} cutoff table"
        );
        resolved.validate().unwrap();
        checked += 1;
    }
    assert!(checked > 0, "no cutoff table");
    for (symbol, functional, _, _) in tables_repairs::s_entries() {
        recipe(symbol, functional).validate().unwrap();
    }
    for (symbol, functional, _, _) in tables_repairs::d_entries() {
        recipe(symbol, functional).validate().unwrap();
    }
    for (symbol, functional, count) in elements::n_bessel_entries() {
        assert_eq!(
            recipe(symbol, functional).n_bessel,
            count,
            "{symbol}/{functional} n_bessel"
        );
    }
    for (symbol, functional, references) in elements::second_reference_entries() {
        assert_eq!(
            recipe(symbol, functional).second_reference,
            references.iter().copied().collect::<BTreeMap<_, _>>(),
            "{symbol}/{functional} second reference"
        );
    }
    for (name, entries) in elements::scalar_entries() {
        for (symbol, value) in entries {
            for functional in ["lda", "pbe"] {
                if name == "core_radius" {
                    assert_eq!(
                        recipe(symbol, functional).core_radius,
                        Some(*value),
                        "{symbol}/{functional}"
                    );
                }
            }
        }
    }
}

#[test]
fn every_tabulated_upaw_dataset_resolves_to_a_valid_recipe_without_a_norm_deficit() {
    let mut checked = 0;
    for (symbol, functional, _) in tables_upaw::entries() {
        let recipe = Recipe::upaw(symbol, functional, Treatment::Scalar)
            .unwrap_or_else(|e| panic!("{symbol}/{functional}: {e}"));
        assert_eq!(recipe.family, Family::UpawLcao);
        assert_eq!(recipe.norm_deficit, Some(0.), "{symbol}/{functional}");
        recipe.validate().unwrap();
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn what_the_generator_cannot_honor_is_refused() {
    let refused = |result: mandacaru_math::Result<Recipe>, needle: &str| {
        let message = result.expect_err("must be refused").to_string();
        assert!(message.contains(needle), "{message}");
    };
    for functional in ["r2scan", "rpbe", "pbesol", "reg-pbe"] {
        let recipe = Recipe::for_dataset("O", functional, Treatment::Scalar).unwrap();
        assert_eq!(recipe.functional, functional);
        recipe.validate().unwrap();
    }
    for functional in ["hse06", "b3lyp", "pbe0", "LDA", "pbe+rvv10", ""] {
        refused(
            Recipe::for_dataset("O", functional, Treatment::Scalar),
            "supports the functionals",
        );
    }
    refused(
        Recipe::for_dataset("Xx", "lda", Treatment::Scalar),
        "chemical symbol",
    );
    let base = Recipe::for_dataset("O", "lda", Treatment::Scalar).unwrap();
    let broken = |edit: &dyn Fn(&mut Recipe)| {
        let mut recipe = base.clone();
        edit(&mut recipe);
        recipe.validate().expect_err("must be refused").to_string()
    };
    assert!(broken(&|r| r.q_cut = 0.).contains("q_cut"));
    assert!(broken(&|r| r.q_cut = f64::NAN).contains("q_cut"));
    assert!(broken(&|r| r.norm_deficit = Some(1.)).contains("norm_deficit"));
    assert!(broken(&|r| r.norm_deficit = Some(-0.1)).contains("norm_deficit"));
    assert!(broken(&|r| r.n_bessel = 0).contains("Bessel"));
    assert!(broken(&|r| r.local_radius = Some(-1.)).contains("r_cut_local"));
    assert!(broken(&|r| r.cutoffs = Cutoffs::Uniform(0.)).contains("r_cut"));
    assert!(broken(&|r| r.nlcc = Nlcc::Radius(f64::INFINITY)).contains("nlcc"));
    assert!(broken(&|r| r.functional = "hse06".into()).contains("supports the functionals"));
    let mut upaw = Recipe::upaw("O", "lda", Treatment::Scalar).unwrap();
    upaw.norm_deficit = Some(0.05);
    assert!(upaw
        .validate()
        .unwrap_err()
        .to_string()
        .contains("UPAW-LCAO"));
}

/// Cd and Zn, variant S3 (owner orders 2026-12-15, report section 8): the semicore stays, the s taken
/// at 1.999 with 0.001 electron on the valence p, so that the p channel has the bound valence p as
/// its second reference. Both functionals, scalar-relativistic and spin-orbit; no other element of
/// the group carries it.
#[test]
fn the_cd_and_zn_recipes_carry_the_valence_p_as_their_second_p_reference() {
    for (symbol, semicore, shell) in [
        ("Cd", vec![(4, 0), (4, 1)], 5),
        ("Zn", vec![(3, 0), (3, 1)], 4),
    ] {
        for functional in ["lda", "pbe"] {
            for relativity in [Treatment::Scalar, Treatment::Dirac] {
                let recipe = Recipe::for_dataset(symbol, functional, relativity).unwrap();
                assert_eq!(recipe.semicore_subshells, semicore);
                assert_eq!(
                    recipe.reference_configuration,
                    vec![((shell, 0), 1.999), ((shell, 1), 0.001)],
                    "{symbol} {functional} {relativity:?}"
                );
                recipe.validate().unwrap();
            }
        }
    }
    for symbol in ["Hg", "Ag"] {
        let recipe = Recipe::for_dataset(symbol, "pbe", Treatment::Scalar).unwrap();
        assert!(recipe.reference_configuration.is_empty(), "{symbol}");
    }
}
