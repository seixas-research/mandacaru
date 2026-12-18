//! Where the references of a channel sit: the second reference of a semicore p channel is
//! raised by the element's offset (2 Ha for the 3d metals, a repair of the d channel), which
//! left Cu's 3p one 0.6 Ha under its 4s; it belongs at the valence level the empty states scatter
//! at. An empty channel's first reference follows `extra_anchor` and the table's anchor of the
//! element's PAW-LCAO file, never the family UPAW-LCAO's.
use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::generate::generate;
use mandacaru_paw::generate::recipe::Recipe;

fn energies(ctx: &Context, recipe: &Recipe, l: u32) -> Vec<f64> {
    let generated = generate(ctx, recipe).unwrap();
    generated.dataset.channels[&l]
        .reference_energies
        .data()
        .to_vec()
}

#[test]
fn a_semicore_p_second_reference_sits_at_the_valence_level_not_two_hartree_above_its_shell() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let recipe = Recipe::for_dataset("Cu", "pbe", Treatment::Scalar).unwrap();
    assert_eq!(recipe.energy_offset, 2.0);
    let generated = generate(&ctx, &recipe).unwrap();
    let channel = |l: u32| {
        generated.dataset.channels[&l]
            .reference_energies
            .data()
            .to_vec()
    };
    let (s, p, d) = (channel(0), channel(1), channel(2));
    // The 4s level is the highest occupied valence one (the 3d is deeper).
    let valence_top = s[1].max(d[0]);
    assert!(
        p[0] < -2. && (p[1] - valence_top).abs() < 1e-9,
        "3p {} second {} 4s {valence_top}",
        p[0],
        p[1]
    );
    // The d channel keeps the offset: it is not a semicore channel.
    assert!((d[1] - d[0] - 2.0).abs() < 1e-9, "{d:?}");
}

#[test]
fn the_empty_d_channel_of_the_sp_elements_is_anchored_at_the_threshold_by_the_recipe() {
    use mandacaru_paw::generate::request::{resolve, Overrides};
    use mandacaru_paw::record::Family;
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for symbol in ["C", "N", "O", "F", "Al", "Si", "Cl"] {
        let (paw, _) =
            resolve(symbol, Family::PawLcao, "pbe", "none", Overrides::default()).unwrap();
        assert_eq!(paw.extra_anchor, Some(0.0), "{symbol}");
        assert_eq!(paw.highest_channel, Some(2), "{symbol}");
        // The family UPAW-LCAO keeps its own table; `Recipe::for_dataset` is the generating
        // route's recipe, so the datasets a process generates are the library's.
        let (upaw, _) = resolve(
            symbol,
            Family::UpawLcao,
            "pbe",
            "none",
            Overrides::default(),
        )
        .unwrap();
        assert_eq!(upaw.extra_anchor, None, "{symbol}");
        let table = Recipe::for_dataset(symbol, "pbe", Treatment::None).unwrap();
        assert_eq!(
            (table.extra_anchor, table.highest_channel),
            (Some(0.0), Some(2)),
            "{symbol}"
        );
    }
    let (mut carbon, _) =
        resolve("C", Family::PawLcao, "lda", "none", Overrides::default()).unwrap();
    carbon.points = 6000;
    assert_eq!(energies(&ctx, &carbon, 2), [0.0, 1.0]);
}

/// A reference below zero that is not bound has a regular solution that grows as `exp(kappa r)`;
/// tapered like an oscillating tail (3 to 5 `r_cut`) it carried that growth into the taper's
/// second-derivative jump: Cu's p reference at -0.834 Ha stored 7.9e3 Ha of kinetic energy above
/// `q_cut` with the smooth wave unchanged to 6 percent. Its own taper (`Tail`) stores under 5 Ha.
#[test]
fn a_negative_energy_scattering_reference_stores_a_small_residual_kinetic_energy() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut recipe = Recipe::for_dataset("Cu", "pbe", Treatment::Scalar).unwrap();
    recipe.second_reference.insert(1, -0.834);
    let generated = generate(&ctx, &recipe).unwrap();
    let p = &generated.dataset.channels[&1];
    assert!((p.reference_energies.data()[1] + 0.834).abs() < 1e-12);
    let residual = p.residual_kinetic.data()[1];
    assert!(residual < 5., "{residual} Ha");
}
