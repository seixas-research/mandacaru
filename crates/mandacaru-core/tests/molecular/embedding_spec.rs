//! The `embedding` option and the whole pipeline behind it: the option is validated by name, and
//! `embedded_problem` hands a quantum solver a model whose reference energy is the embedded one.
use crate::embedding_dft_in_dft::pair_of_molecules;
use mandacaru_math::{Context, Error};
use mandacaru_molecular::embedding::EmbeddingSpec;
use mandacaru_molecular::ScfOptions;

#[test]
fn embedding_option_is_validated_by_name_and_describes_itself() {
    let spec =
        EmbeddingSpec::parse(r#"{"active_atoms": [0, 1], "population": "mulliken"}"#).unwrap();
    let again = EmbeddingSpec::parse(&spec.describe().to_string()).unwrap();
    assert_eq!(spec.describe(), again.describe());
    assert_eq!(spec.describe()["localization"], "pipek-mezey");
    assert_eq!(spec.describe()["threshold"], 0.5);
    assert_eq!(spec.describe()["projector"], "huzinaga");
    assert!(spec.describe()["level_shift"].is_null());
    let mm = EmbeddingSpec::parse(
        r#"{"active_atoms": [0], "projector": "manby-miller", "level_shift": 1e5}"#,
    )
    .unwrap();
    assert_eq!(mm.describe()["projector"], "manby-miller");
    assert_eq!(mm.describe()["level_shift"], 1e5);
    assert!(mm.citations().contains(&"ManbyStellaGoodpasterMiller2012"));
    assert!(!mm.citations().contains(&"Huzinaga1971"));
    let mm_alias =
        EmbeddingSpec::parse(r#"{"active_atoms": [0], "projector": "level-shift"}"#).unwrap();
    assert_eq!(mm_alias.describe()["projector"], "manby-miller");
    assert_eq!(mm_alias.describe()["level_shift"], 1e6);
    for (text, word) in [
        (
            r#"{"active_atoms": [0], "shells": 1}"#,
            "unknown embedding key",
        ),
        (r#"{}"#, "exactly one of active_atoms"),
        (r#"{"active_atoms": []}"#, "nonempty"),
        (r#"{"active_atoms": [0], "threshold": 1.0}"#, "threshold"),
        (
            r#"{"active_atoms": [0], "reference": "rohf"}"#,
            "unknown embedding reference",
        ),
        (r#"{"active_atoms": [0], "xc": "no-such"}"#, ""),
        (r#"{"active_atoms": [0], "buffer": 0.0}"#, "buffer"),
        (r#"{"active_atoms": [0], "buffer": -1.5}"#, "buffer"),
        (r#"{"active_atoms": [0], "buffer": "wide"}"#, "buffer"),
        (
            r#"{"active_atoms": [0], "projector": "unknown"}"#,
            "unknown embedding projector",
        ),
        (
            r#"{"active_atoms": [0], "projector": "huzinaga", "level_shift": 100.0}"#,
            "level_shift",
        ),
        (
            r#"{"active_atoms": [0], "projector": "manby-miller", "level_shift": -1.0}"#,
            "level_shift",
        ),
    ] {
        match EmbeddingSpec::parse(text) {
            Err(Error::Invalid(m)) => assert!(m.contains(word), "{text}: {m}"),
            other => panic!("{text}: {other:?}"),
        }
    }
    for name in ["foster-boys", "ibo"] {
        let text = format!(r#"{{"active_atoms": [0], "localization": "{name}"}}"#);
        assert!(
            matches!(EmbeddingSpec::parse(&text), Err(Error::Unsupported(_))),
            "{name}"
        );
    }
    assert!(matches!(
        EmbeddingSpec::parse(r#"{"active_atoms": [0], "xc": "b2plyp"}"#),
        Err(Error::Unsupported(_))
    ));
    assert!(spec.citations().contains(&"Mulliken1955"));
    // The buffer is a radius in Angstrom, kept in Bohr and described back in Angstrom.
    let buffered = EmbeddingSpec::parse(r#"{"active_atoms": [0], "buffer": 2.5}"#).unwrap();
    let radius = buffered.active.buffer.unwrap();
    assert!((radius - 2.5 * mandacaru_math::units::ANGSTROM_TO_BOHR).abs() < 1e-12);
    let described = buffered.describe()["buffer"].as_f64().unwrap();
    assert!((described - 2.5).abs() < 1e-12);
    assert!(spec.describe()["buffer"].is_null());
}

#[test]
fn embedding_pipeline_hands_the_solver_the_active_hamiltonian_of_the_whole_energy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (integrals, particles) = pair_of_molecules(&ctx);
        let options = ScfOptions {
            tolerance: 1e-10,
            ..ScfOptions::default()
        };
        let state = integrals
            .kohn_sham("lda", particles, false, &options)
            .unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let spec = EmbeddingSpec::parse(r#"{"active_atoms": [0, 1], "xc": "lda"}"#).unwrap();
        let problem = integrals.embedded_problem(&state, &spec, &options).unwrap();
        assert!((problem.dft_in_dft_energy - whole).abs() < 1e-8);
        assert_eq!(problem.model.particles, [1, 1]);
        assert!(!problem.model.spinor);
        let report = &problem.diagnostics;
        assert_eq!(report["spin"], "rks");
        assert_eq!(report["carrier"], "spin-free");
        assert!(report["projector_residual"].as_f64().unwrap() < 1e-9);
        // A functional that is not the reference's, a reference that is not the state's: refused.
        let other = EmbeddingSpec::parse(r#"{"active_atoms": [0, 1], "xc": "pbe"}"#).unwrap();
        assert!(integrals
            .embedded_problem(&state, &other, &options)
            .is_err());
        let uks = EmbeddingSpec::parse(r#"{"active_atoms": [0, 1], "reference": "uks"}"#).unwrap();
        assert!(matches!(
            integrals.embedded_problem(&state, &uks, &options),
            Err(Error::Invalid(m)) if m.contains("unrestricted")
        ));
    }
    assert_eq!(ctx.memory_used(), 0);
}
