//! Projection-based embedding, DFT in DFT, closed shell: partition a Kohn-Sham pair of hydrogen molecules into
//! its two molecules, embed one in the other with the Huzinaga projector, solve the embedded
//! Kohn-Sham problem of the active molecule from the embedded core guess, and recover the energy
//! of the whole system.
use crate::paw_molecular_support::{analytic_shells, dataset, molecule};
use mandacaru_math::Context;
use mandacaru_molecular::embedding::{
    operators::{hermiticity_error, trace_product},
    EmbeddingOptions, Population,
};
use mandacaru_molecular::paw::Arrays;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// Two hydrogen molecules (1.4 Bohr bonds) in a line, 4 Bohr apart, on the PAW-LCAO `lda-sr`
/// hydrogen: atoms 0-1 are one molecule, 2-3 the other. Neutral, `[2, 2]` valence electrons.
/// Small on purpose (the 30 s per-test limit): the identity under test does not depend on size.
pub fn pair_of_molecules(ctx: &Context) -> (MolecularIntegrals, [usize; 2]) {
    let positions = [
        [4.0, 6.0, 6.0],
        [5.4, 6.0, 6.0],
        [9.4, 6.0, 6.0],
        [10.8, 6.0, 6.0],
    ];
    let mut arrays = Arrays::new();
    let data = dataset::read(ctx, "lda-sr", "H");
    let species = vec![dataset::species(ctx, &mut arrays, &data)];
    let particles = dataset::neutral(ctx, "lda-sr", &["H", "H", "H", "H"], [2, 2]);
    let integrals = molecule(
        ctx,
        &[1, 1, 1, 1],
        &positions,
        14.,
        0.5,
        (species, vec![0; 4], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
    );
    (integrals, particles)
}

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        ..ScfOptions::default()
    }
}

#[test]
fn closed_shell_dft_in_dft_recovers_the_whole_system() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (integrals, particles) = pair_of_molecules(&ctx);
        let state = integrals
            .kohn_sham("lda", particles, false, &tight())
            .unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        for population in [Population::Lowdin, Population::Mulliken] {
            let mut options = EmbeddingOptions::atoms(vec![0, 1]);
            options.population = population;
            let embedding = integrals.embed(&state, &options).unwrap();
            let report = &embedding.partition.report;
            assert_eq!((report.n_a, report.n_b), ([1, 1], [1, 1]), "{population:?}");
            assert!(report.all_converged);
            assert_eq!(report.sz_a, 0.);
            // The localized orbitals sit on one molecule or the other.
            assert_eq!(report.ambiguous, 0, "{:?}", report.orbitals);
            assert!(
                report.overlap_residual[0] < 1e-10,
                "{:?}",
                report.overlap_residual
            );
            // The projector is Hermitian, annihilates A and shifts B up by twice its levels.
            let potential = &embedding.potential;
            assert!(hermiticity_error(&potential.p_b[0]) < 1e-12);
            assert!(
                potential
                    .projector_trace(&embedding.partition.gamma_a)
                    .abs()
                    < 1e-10
            );
            let gamma_b = &embedding.partition.gamma_b[0];
            // Tr[F gamma_B] measured from the projector's reference level.
            let epsilon_b = trace_product(&potential.fock_total[0], gamma_b)
                - potential.reference_level * gamma_b.trace().re;
            let shifted = trace_product(&potential.p_b[0], gamma_b);
            assert!(
                (shifted + 2. * epsilon_b).abs() < 1e-10,
                "{shifted} {epsilon_b}"
            );
            // DFT in DFT, solved from the core guess of the embedded operator.
            let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
            assert!(embedded.converged, "{population:?}");
            let total = embedding.dft_in_dft_energy(&integrals, &embedded);
            assert!(
                (total - whole).abs() < 1e-8,
                "{population:?}: embedded {total} against whole {whole}: {:e}",
                total - whole
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
