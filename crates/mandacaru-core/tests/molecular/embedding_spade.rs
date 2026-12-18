//! SPADE partitioning (`"localization": "spade"`): the occupied orbitals of each shell, in the
//! Lowdin-orthonormal frame, are rotated by the right singular vectors of their rows on the
//! active atoms, and cut at the largest gap of the singular values. A is whatever the cut
//! calls A, so the embedded Kohn-Sham problem of A must return the whole system exactly (the
//! partition changes, the density does not). The singular values and the gap are printed.
use crate::embedding_float32::{hydrogen, options as options_f32};
use crate::embedding_water::{doublet, hydrogen_bond};
use mandacaru_math::Context;
use mandacaru_molecular::embedding::{Embedding, EmbeddingOptions, Selection};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-9,
        ..ScfOptions::default()
    }
}

fn spade(atoms: Vec<usize>) -> EmbeddingOptions {
    let mut options = EmbeddingOptions::atoms(atoms);
    options.localizer = "spade".into();
    options
}

/// The singular values and the cut of every shell, printed; the recovery error returned.
fn recovery(
    integrals: &MolecularIntegrals,
    embedding: &Embedding<f64>,
    whole: f64,
    label: &str,
) -> f64 {
    let embedded = embedding.solve_embedded(integrals, &tight()).unwrap();
    assert!(embedded.converged, "{label}: embedded SCF");
    let error = embedding.dft_in_dft_energy(integrals, &embedded) - whole;
    let report = &embedding.partition.report;
    for s in &report.selections {
        eprintln!(
            "{label}, shell {}: rule {}, A holds {} orbitals, gap {:.4}, sigma {:.4?}",
            s.shell, s.rule, s.active, s.gap, s.singular_values
        );
    }
    eprintln!(
        "{label}: recovery error {error:.3e} Ha, N_A {:?}, N_B {:?}, max|gA S gB| {:.2e}",
        report.n_a, report.n_b, report.overlap_residual[0]
    );
    for residual in &report.overlap_residual {
        assert!(*residual < 1e-9, "{label}: {residual:e}");
    }
    assert!(error.abs() < 1e-8, "{label}: {error:e}");
    error
}

#[test]
fn embedding_spade_water_dimer_finds_the_gap_and_recovers_the_whole_dimer() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, true);
        let state = integrals
            .kohn_sham("lda", particles, false, &tight())
            .unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals.embed(&state, &spade(vec![0, 1, 5])).unwrap();
        let report = &embedding.partition.report;
        assert_eq!(report.localizer, "spade");
        assert_eq!((report.n_a, report.n_b), ([4, 4], [4, 4]));
        let record = &report.selections[0];
        assert_eq!((record.rule, record.active), ("gap", 4));
        // The cut is a clear gap: the water's four orbitals against the other water's.
        assert!(record.gap > 0.5, "{record:?}");
        assert!(record.singular_values[3] > 0.9 && record.singular_values[4] < 0.4);
        recovery(&integrals, &embedding, whole, "SPADE water dimer");
        // The singular values are the amplitudes on A: their squares sum to the electrons of A.
        let weight: f64 = record.singular_values.iter().map(|s| s * s).sum();
        let a_electrons: f64 = embedding.partition.gamma_a[0].trace().re;
        assert!((weight - a_electrons).abs() < 0.5, "{weight} {a_electrons}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_spade_hydroxyl_in_water_unrestricted_cuts_each_spin_apart() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, state) = doublet(&ctx);
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals.embed(&state, &spade(vec![0, 1])).unwrap();
        let report = &embedding.partition.report;
        assert_eq!((report.n_a, report.n_b), ([4, 3], [4, 4]));
        assert!((report.sz_a - 0.5).abs() < 1e-12);
        assert_eq!(report.selections.len(), 2);
        assert_eq!(
            report
                .selections
                .iter()
                .map(|s| s.active)
                .collect::<Vec<_>>(),
            vec![4, 3]
        );
        recovery(&integrals, &embedding, whole, "SPADE OH in H2O, UKS");
        // The overrides pick the same cut as the gap does.
        let mut options = spade(vec![0, 1]);
        options.selection = Selection::Orbitals(vec![4, 3]);
        let by_orbitals = integrals.embed(&state, &options).unwrap();
        assert_eq!(by_orbitals.partition.report.n_a, [4, 3]);
        options.selection = Selection::Electrons(7);
        let by_electrons = integrals.embed(&state, &options).unwrap();
        assert_eq!(by_electrons.partition.report.n_a, [4, 3]);
        assert_eq!(
            by_electrons.partition.report.selections[0].rule,
            "electrons"
        );
        // A cut the orbitals cannot realize, or a count for a localizer without singular values,
        // is refused by name.
        options.selection = Selection::Orbitals(vec![9, 3]);
        assert!(integrals.embed(&state, &options).is_err());
        options.selection = Selection::Orbitals(vec![4]);
        assert!(integrals.embed(&state, &options).is_err());
        let mut options = EmbeddingOptions::atoms(vec![0, 1]);
        options.selection = Selection::Electrons(7);
        let refused = integrals.embed(&state, &options).err().unwrap();
        assert!(refused.to_string().contains("spade"), "{refused}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_spade_hydroxyl_in_water_restricted_open_shell_cuts_each_shell_apart() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, false);
        let roks = integrals
            .restricted_open_shell("lda", particles, &tight())
            .unwrap();
        assert!(roks.converged);
        let whole = roks.energy + integrals.nuclear;
        let embedding = integrals.embed_roks(&roks, &spade(vec![0, 1])).unwrap();
        let report = &embedding.partition.report;
        assert_eq!((report.n_a, report.n_b), ([4, 3], [4, 4]));
        // The singly occupied shell has one orbital: no gap to find, the weight decides.
        assert_eq!(report.selections[1].rule, "threshold");
        recovery(&integrals, &embedding, whole, "SPADE OH in H2O, ROKS");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_float32_spade_closed_shell_recovers_the_whole_system() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = hydrogen(&ctx, true);
        let state = integrals
            .kohn_sham("lda", [2, 2], false, &options_f32())
            .unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let mut options = EmbeddingOptions::atoms(vec![0, 1]);
        options.localizer = "spade".into();
        let embedding = integrals.embed(&state, &options).unwrap();
        let report = &embedding.partition.report;
        assert_eq!((report.n_a, report.n_b), ([1, 1], [1, 1]));
        let embedded = embedding
            .solve_embedded(&integrals, &options_f32())
            .unwrap();
        assert!(embedded.converged);
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        eprintln!(
            "float32 SPADE H2 in H2: gap {:.3}, recovery error {error:.3e} Ha",
            report.selections[0].gap
        );
        assert!(error.abs() < 2e-4, "{error:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
