//! The float64 forces and stress of small crystals as the bit patterns of their components: the
//! numbers the generic scalar of the derivative engines must leave exactly as they were. Needs
//! `MANDACARU_PAW_PATH`.
#[path = "../../mandacaru-core/tests/common/setup_support/mod.rs"]
mod setup_support;

use mandacaru_math::Context;
use mandacaru_periodic::{response, setup::parse::create_setup, Options};
use setup_support::Spec;

fn hex(values: impl Iterator<Item = f64>) -> String {
    values
        .map(|v| format!("{:016x}", v.to_bits()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The forces and the stress of the SCF of `spec`.
fn digest_of(spec: Spec) -> String {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let found = {
        let (input, datasets) = spec.input(&ctx);
        let crystal = create_setup(&ctx, input, datasets)
            .unwrap()
            .build(&ctx)
            .unwrap();
        let state = crystal.solve(&Options::default()).unwrap();
        assert!(state.converged);
        let forces = response::forces(&crystal, &state).unwrap();
        let stress = response::stress(&crystal, &state).unwrap();
        format!(
            "forces {} sigma {}",
            hex(forces.iter().flatten().copied()),
            hex(stress.sigma.iter().flatten().copied()),
        )
    };
    assert_eq!(ctx.memory_used(), 0);
    found
}

/// The skewed hydrogen pair at another functional (a smaller crystal than silicon, whose forces
/// vanish by symmetry and whose response runs near the time limit).
fn skew_pair(library: &'static str, functional: &'static str) -> Spec {
    let mut spec = setup_support::fixture_spec("h2_skew_pbe");
    spec.library = library;
    spec.functional = functional;
    spec
}

#[test]
fn the_float64_lda_response_has_its_recorded_digest() {
    assert_eq!(
        digest_of(skew_pair("lda-sr", "lda")),
        "forces 3f9352b3c9c81a0a 3f8203c30db85f22 3f87dc9f315e79b3 bf93bbba3d28fd08 \
         bf826662a6f93e9c bf87c0b3a35594ed sigma 3f1415fdc7531506 3f0bc80656dc31da \
         3f0b9ce093e236b2 3f0bc80656dc31da 3f22a407d18afd11 3efc1e09be97658e \
         3f0b9ce093e236b2 3efc1e09be97658e 3f18c7718ceb0f61"
    );
}

#[test]
fn the_float64_gradient_response_has_its_recorded_digest() {
    assert_eq!(
        digest_of(setup_support::fixture_spec("h2_skew_pbe")),
        "forces 3f9147e7df31463a 3f80bb01620b9fbe 3f860c3e30fea972 bf93ae2b6ec0c3ec \
         bf81470261847532 bf865083fc084379 sigma 3f10cebc73474358 3f0a1d44c2cfdd2f \
         3f09fda231363ef6 3f0a1d44c2cfdd2f 3f20874caaf288fc 3efa24e7e9051798 \
         3f09fda231363ef6 3efa24e7e9051798 3f15fe0194b5b262"
    );
}

#[test]
fn the_float64_spin_polarized_response_has_its_recorded_digest() {
    assert_eq!(
        digest_of(setup_support::fixture_spec("h_spin_lda")),
        "forces 3c9587e3b1105f79 bc8f9d6f21e4889c bc890f673311fbec sigma \
         bec1dd2eeae044ab 3baab8cfc364bd76 3bc97d64eea37f94 3baab8cfc364bd76 \
         3f22aba2ca192e47 bbd0817952e742d5 3bc97d64eea37f94 bbd0817952e742d5 \
         3f22aba2ca192e53"
    );
}

#[test]
fn the_float64_meta_response_has_its_recorded_digest() {
    // Re-pinned 2026-12-15 on purpose (r2SCAN spheres on the `pbe-sr` record, `meta_sphere`); the
    // LDA, PBE-gradient and spin-polarized digests did not move.
    assert_eq!(
        digest_of(skew_pair("pbe-sr", "r2scan")),
        "forces 3f92fee0b09b1930 3f7c639365b43819 3f8a893ca45cf05c bf94630d694c5ca3 \
         bf8447d93f78a4da bf88b89ab91f3131 sigma 3f15295601295209 3f0daa45189c955b \
         3f0cfd3b74fb19c6 3f0daa45189c955b 3f22771052a8ebb3 3efcb969c3c6e7e5 \
         3f0cfd3b74fb19c6 3efcb969c3c6e7e5 3f194c725a0fbe3c"
    );
}
