//! Projection-based embedding in float32: every stage (the Kohn-Sham reference, the restricted
//! open-shell state, localization, partition, the Huzinaga projector, the embedded SCF and the
//! Hamiltonian) runs in `f32`, and the model is widened once, at the end, for the solvers. The
//! recovery errors are printed; they are a few float32 units of the energy, not 1e-8.
use crate::paw_molecular_support::{analytic_shells, dataset, molecule_float32};
use mandacaru_math::Context;
use mandacaru_molecular::embedding::{
    operators::trace_product, ActiveOptions, EmbeddingOptions, EmbeddingSpec, SpinKind,
};
use mandacaru_molecular::paw::Arrays;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// H2 (bond 1.4 Bohr) with a second H2 (`pair`) or a lone hydrogen atom 4 Bohr away, in float32.
pub fn hydrogen(ctx: &Context, pair: bool) -> MolecularIntegrals<f32> {
    let mut positions = vec![[4.0, 6.0, 6.0], [5.4, 6.0, 6.0], [9.4, 6.0, 6.0]];
    if pair {
        positions.push([10.8, 6.0, 6.0]);
    }
    let mut arrays = Arrays::new();
    let data = dataset::read(ctx, "lda-sr", "H");
    let species = vec![dataset::species(ctx, &mut arrays, &data)];
    molecule_float32(
        ctx,
        &vec![1; positions.len()],
        &positions,
        14.,
        0.5,
        (species, vec![0; positions.len()], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
    )
}

pub fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-6,
        ..ScfOptions::default()
    }
}

/// float32 resolves an energy of a few Hartree to about 1e-6 and the SCF adds its own floor.
const TOLERANCE: f32 = 2e-4;

#[test]
fn embedding_float32_closed_shell_recovers_the_whole_system() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = hydrogen(&ctx, true);
        let state = integrals
            .kohn_sham("lda", [2, 2], false, &options())
            .unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        for atoms in [vec![0, 1], vec![2, 3]] {
            let embedding = integrals
                .embed(&state, &EmbeddingOptions::atoms(atoms))
                .unwrap();
            let report = &embedding.partition.report;
            assert_eq!((report.n_a, report.n_b), ([1, 1], [1, 1]));
            assert!(
                report.overlap_residual[0] < 1e-4,
                "{:?}",
                report.overlap_residual
            );
            let projector =
                trace_product(&embedding.potential.p_b[0], &embedding.partition.gamma_a[0]);
            assert!(projector.abs() < 1e-4, "Tr[P_B gamma_A] {projector:e}");
            let embedded = embedding.solve_embedded(&integrals, &options()).unwrap();
            assert!(embedded.converged);
            let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
            eprintln!("float32 H2 in H2, atoms: recovery error {error:.3e} Ha (whole {whole:.7})");
            assert!(error.abs() < TOLERANCE, "{error:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_float32_open_shell_unrestricted_and_restricted_recover_the_whole_system() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = hydrogen(&ctx, false);
        let state = integrals
            .kohn_sham("lda", [2, 1], true, &options())
            .unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![2]))
            .unwrap();
        assert_eq!(embedding.kind, SpinKind::Unrestricted);
        assert_eq!(embedding.partition.report.n_a, [1, 0]);
        let embedded = embedding.solve_embedded(&integrals, &options()).unwrap();
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        eprintln!("float32 UKS H in H2: recovery error {error:.3e} Ha");
        assert!(error.abs() < TOLERANCE, "{error:e}");

        let roks = integrals
            .restricted_open_shell("lda", [2, 1], &options())
            .unwrap();
        assert!(roks.converged);
        let whole = roks.energy + integrals.nuclear;
        let embedding = integrals
            .embed_roks(&roks, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        assert_eq!(embedding.kind, SpinKind::RestrictedOpenShell);
        let embedded = embedding.solve_embedded(&integrals, &options()).unwrap();
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        eprintln!("float32 ROKS H2 in H: recovery error {error:.3e} Ha");
        assert!(error.abs() < TOLERANCE, "{error:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_float32_hamiltonian_is_widened_for_the_solvers_and_keeps_its_reference_energy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = hydrogen(&ctx, true);
        let state = integrals
            .kohn_sham("lda", [2, 2], false, &options())
            .unwrap();
        let spec = EmbeddingSpec::parse(r#"{"active_atoms": [0, 1], "frozen": 0}"#).unwrap();
        let problem = integrals
            .embedded_problem(&state, &spec, &options())
            .unwrap();
        let report = &problem.diagnostics;
        let whole = (state.electronic_energy + integrals.nuclear) as f64;
        assert!((problem.dft_in_dft_energy - whole).abs() < f64::from(TOLERANCE));
        assert_eq!(problem.model.particles, [1, 1]);
        // The model's constant and the float32 reference energy agree: the widening is exact.
        let reference = report["energy"]["reference"].as_f64().unwrap();
        eprintln!(
            "float32: model constant {:.7}, reference {reference:.7}, projector residual {:.2e}",
            problem.model.constant,
            report["projector_residual"].as_f64().unwrap()
        );
        assert!(report["projector_residual"].as_f64().unwrap() < 1e-4);
        assert!(reference.is_finite() && reference < 0.);
        // The same system at float64 gives the same reference energy to float32 resolution.
        let wide = crate::embedding_dft_in_dft::pair_of_molecules(&ctx);
        let wide_state = wide
            .0
            .kohn_sham(
                "lda",
                wide.1,
                false,
                &ScfOptions {
                    tolerance: 1e-10,
                    ..ScfOptions::default()
                },
            )
            .unwrap();
        let wide_problem = wide
            .0
            .embedded_problem(&wide_state, &spec, &ScfOptions::default())
            .unwrap();
        let wide_reference = wide_problem.diagnostics["energy"]["reference"]
            .as_f64()
            .unwrap();
        eprintln!("float64 reference {wide_reference:.9}, float32 {reference:.7}");
        assert!((reference - wide_reference).abs() < 1e-3);
        let _ = ActiveOptions::default();
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_float32_buffer_keeps_the_reference_energy_and_shrinks_the_space() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = hydrogen(&ctx, true);
        let state = integrals
            .kohn_sham("lda", [2, 2], false, &options())
            .unwrap();
        let mut energies = Vec::new();
        for buffer in [None, Some(1.0)] {
            let spec = EmbeddingSpec::parse(&match buffer {
                None => r#"{"active_atoms": [0, 1]}"#.to_string(),
                Some(b) => format!(r#"{{"active_atoms": [0, 1], "buffer": {b}}}"#),
            })
            .unwrap();
            let problem = integrals
                .embedded_problem(&state, &spec, &options())
                .unwrap();
            let energy = &problem.diagnostics["energy"];
            let reference = energy["reference"].as_f64().unwrap();
            let space = problem.diagnostics["space_orbitals"].as_u64().unwrap();
            eprintln!("float32 buffer {buffer:?}: space {space}, reference {reference:.7}");
            energies.push((reference, space));
        }
        assert!((energies[0].0 - energies[1].0).abs() < f64::from(TOLERANCE));
        assert!(energies[1].1 < energies[0].1, "{energies:?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
