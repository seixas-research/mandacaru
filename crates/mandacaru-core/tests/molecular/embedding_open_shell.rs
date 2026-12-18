//! Projection-based embedding, DFT in DFT, open shell: an H2 molecule and a hydrogen atom 4 Bohr
//! apart (a doublet), embedded either way, with the unrestricted and the restricted open-shell
//! Kohn-Sham states. The embedded problem of A is solved from its core guess and must return the
//! whole system to 1e-8 Hartree, keep the spin of each side, and leave A orthogonal to B.
use crate::paw_molecular_support::{analytic_shells, dataset, molecule};
use mandacaru_math::Context;
use mandacaru_molecular::embedding::{
    operators::{hermiticity_error, trace_product},
    Embedding, EmbeddingOptions, SpinKind,
};
use mandacaru_molecular::paw::Arrays;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// H2 (atoms 0-1, 1.4 Bohr bond) and a hydrogen atom (atom 2), 4 Bohr from the molecule.
pub fn molecule_and_atom(ctx: &Context) -> MolecularIntegrals {
    let positions = [[4.0, 6.0, 6.0], [5.4, 6.0, 6.0], [9.4, 6.0, 6.0]];
    let mut arrays = Arrays::new();
    let data = dataset::read(ctx, "lda-sr", "H");
    let species = vec![dataset::species(ctx, &mut arrays, &data)];
    molecule(
        ctx,
        &[1, 1, 1],
        &positions,
        14.,
        0.5,
        (species, vec![0; 3], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
    )
}

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-9,
        ..ScfOptions::default()
    }
}

/// What every open-shell embedding must satisfy, and the DFT-in-DFT energy it gives.
fn check(
    integrals: &MolecularIntegrals,
    embedding: &Embedding<f64>,
    whole: f64,
    spin: [usize; 2],
    label: &str,
) {
    let report = &embedding.partition.report;
    assert_eq!(report.n_a[0] + report.n_b[0], spin[0], "{label}");
    assert_eq!(report.n_a[1] + report.n_b[1], spin[1], "{label}");
    assert!((report.sz_total - 0.5 * (spin[0] as f64 - spin[1] as f64)).abs() < 1e-12);
    assert_eq!(report.ambiguous, 0, "{label}: {:?}", report.orbitals);
    for (channel, residual) in report.overlap_residual.iter().enumerate() {
        assert!(*residual < 1e-10, "{label}: spin {channel}: {residual:e}");
    }
    let potential = &embedding.potential;
    for channel in 0..2 {
        assert!(hermiticity_error(&potential.p_b[channel]) < 1e-12);
        let a = trace_product(
            &potential.p_b[channel],
            &embedding.partition.gamma_a[channel],
        );
        assert!(a.abs() < 1e-10, "{label}: Tr[P_B gamma_A] {a:e}");
        let b = trace_product(
            &potential.p_b[channel],
            &embedding.partition.gamma_b[channel],
        );
        let gamma_b = &embedding.partition.gamma_b[channel];
        // Tr[F gamma_B] measured from the projector's reference level.
        let level = trace_product(&potential.fock_total[channel], gamma_b)
            - potential.reference_level * gamma_b.trace().re;
        assert!((b + 2. * level).abs() < 1e-10, "{label}: {b} {level}");
    }
    let embedded = embedding.solve_embedded(integrals, &tight()).unwrap();
    assert!(embedded.converged, "{label}");
    // The spin of A is the one the partition gave it.
    let electrons: Vec<f64> = embedded.densities.iter().map(|d| d.trace().re).collect();
    assert!(
        (electrons[0] - report.n_a[0] as f64).abs() < 1e-9,
        "{label}"
    );
    assert!(
        (electrons[1] - report.n_a[1] as f64).abs() < 1e-9,
        "{label}"
    );
    let total = embedding.dft_in_dft_energy(integrals, &embedded);
    assert!(
        (total - whole).abs() < 1e-8,
        "{label}: embedded {total} against whole {whole}: {:e}",
        total - whole
    );
}

#[test]
fn unrestricted_embedding_recovers_a_doublet_either_way() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = molecule_and_atom(&ctx);
        let state = integrals.kohn_sham("lda", [2, 1], true, &tight()).unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        for (atoms, name) in [(vec![0, 1], "H2 in H"), (vec![2], "H in H2")] {
            let embedding = integrals
                .embed(&state, &EmbeddingOptions::atoms(atoms))
                .unwrap();
            assert_eq!(embedding.kind, SpinKind::Unrestricted);
            check(&integrals, &embedding, whole, [2, 1], name);
        }
        // The partition of the atom has the unpaired electron, the one of the molecule does not.
        let atom = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![2]))
            .unwrap();
        assert_eq!(atom.partition.report.n_a, [1, 0]);
        assert_eq!(atom.partition.report.sz_a, 0.5);
        let pair = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        assert_eq!(pair.partition.report.n_a, [1, 1]);
        assert_eq!(pair.partition.report.sz_b, 0.5);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn restricted_open_shell_embedding_recovers_a_doublet_either_way() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = molecule_and_atom(&ctx);
        let state = integrals
            .restricted_open_shell("lda", [2, 1], &tight())
            .unwrap();
        assert!(state.converged, "{} iterations", state.iterations);
        let whole = state.energy + integrals.nuclear;
        // Not below the unrestricted minimum of the same functional.
        let unrestricted = integrals.kohn_sham("lda", [2, 1], true, &tight()).unwrap();
        assert!(whole >= unrestricted.electronic_energy + integrals.nuclear - 1e-9);
        for (atoms, name) in [(vec![0, 1], "H2 in H"), (vec![2], "H in H2")] {
            let embedding = integrals
                .embed_roks(&state, &EmbeddingOptions::atoms(atoms))
                .unwrap();
            assert_eq!(embedding.kind, SpinKind::RestrictedOpenShell);
            check(&integrals, &embedding, whole, [2, 1], name);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
