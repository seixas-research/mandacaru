//! Projection-based embedding of the brief's validation systems, on the PAW-LCAO `lda-sr` set: a
//! water dimer (closed shell, one molecule active) and the hydroxyl radical hydrogen bonded to a
//! water (open shell, the radical active), with the unrestricted and the restricted open-shell
//! Kohn-Sham states. The recovery errors are printed.
use crate::paw_molecular_support::{analytic_shells, dataset, molecule};
use mandacaru_math::Context;
use mandacaru_molecular::embedding::{Embedding, EmbeddingOptions, SpinKind};
use mandacaru_molecular::paw::Arrays;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

const ANGSTROM: f64 = 1. / 0.529177210903;

/// A linear hydrogen bond, 3 Angstrom between the oxygens: atoms 0-1 (O, H) donate, the acceptor
/// is a water (O, H, H) at atoms 2-4. With `hydroxyl` the donor is the OH radical, else the
/// donor water carries its second hydrogen too (atom 5 appended).
pub fn hydrogen_bond(ctx: &Context, donor_water: bool) -> (MolecularIntegrals, [usize; 2]) {
    let (c1, s1) = (0.2406, 0.9293);
    let mut angstrom = vec![
        [2.0, 3.0, 3.0],
        [2.96, 3.0, 3.0],
        [5.0, 3.0, 3.0],
        [5.5885, 3.7585, 3.0],
        [5.5885, 2.2415, 3.0],
    ];
    let mut numbers = vec![8u8, 1, 8, 1, 1];
    let mut symbols = vec!["O", "H", "O", "H", "H"];
    if donor_water {
        angstrom.push([2.0 - c1, 3.0 + s1, 3.0]);
        numbers.push(1);
        symbols.push("H");
    }
    let positions: Vec<[f64; 3]> = angstrom
        .iter()
        .map(|p| {
            [
                (p[0] + 0.5) * ANGSTROM,
                (p[1] + 1.2) * ANGSTROM,
                (p[2] + 1.2) * ANGSTROM,
            ]
        })
        .collect();
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    for element in ["O", "H"] {
        let data = dataset::read(ctx, "lda-sr", element);
        species.push(dataset::species(ctx, &mut arrays, &data));
    }
    let atoms: Vec<usize> = numbers.iter().map(|&z| usize::from(z == 1)).collect();
    let integrals = molecule(
        ctx,
        &numbers,
        &positions,
        15.,
        0.6,
        (species, atoms, arrays),
        "raw",
        &analytic_shells(&[0, 1]),
    );
    // Neutral valence electrons: oxygen 6, hydrogen 1.
    let electrons: usize = symbols.iter().map(|s| if *s == "O" { 6 } else { 1 }).sum();
    let particles = [electrons.div_ceil(2), electrons / 2];
    (integrals, particles)
}

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-9,
        ..ScfOptions::default()
    }
}

/// The recovery error of an embedding against the whole system's energy, printed with `label`.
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
    eprintln!(
        "{label}: whole {whole:.10} Ha, recovery error {error:.3e} Ha, N_A {:?}, N_B {:?}, \
         S_z(A) {}, max|gA S gB| {:.2e}, embedded iterations {}",
        report.n_a, report.n_b, report.sz_a, report.overlap_residual[0], embedded.iterations
    );
    for (channel, residual) in report.overlap_residual.iter().enumerate() {
        assert!(*residual < 1e-9, "{label}: spin {channel}: {residual:e}");
    }
    assert_eq!(report.ambiguous, 0, "{label}: {:?}", report.orbitals);
    assert!(error.abs() < 1e-8, "{label}: {error:e}");
    error
}

#[test]
fn embedding_closed_shell_water_dimer_recovers_the_whole_dimer() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, true);
        assert_eq!(particles, [8, 8]);
        let state = integrals
            .kohn_sham("lda", particles, false, &tight())
            .unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        for (atoms, name) in [
            (vec![0, 1, 5], "donor water"),
            (vec![2, 3, 4], "acceptor water"),
        ] {
            let embedding = integrals
                .embed(&state, &EmbeddingOptions::atoms(atoms))
                .unwrap();
            assert_eq!(embedding.kind, SpinKind::Restricted);
            assert_eq!(embedding.partition.report.n_a, [4, 4]);
            recovery(
                &integrals,
                &embedding,
                whole,
                &format!("water dimer, {name} active"),
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The Kohn-Sham doublet of the hydroxyl radical hydrogen bonded to a water. The two pi orbitals
/// of the radical are split by the water alone: a narrow width keeps the occupations of the beta
/// frontier whole.
pub fn doublet(ctx: &Context) -> (MolecularIntegrals, mandacaru_molecular::MeanField) {
    let (integrals, particles) = hydrogen_bond(ctx, false);
    assert_eq!(particles, [8, 7]);
    let options = ScfOptions {
        max_iterations: 80,
        ..tight()
    };
    let t0 = std::time::Instant::now();
    let state = integrals
        .kohn_sham_smeared("lda", particles, true, &options, "fermi-dirac", 1e-6)
        .unwrap();
    eprintln!(
        "UKS doublet: converged {} in {} iterations, {:?}; beta levels {:?}, occupations {:?}",
        state.converged,
        state.iterations.len(),
        t0.elapsed(),
        &state.energies[1][1..5],
        &state.occupations[1][1..5]
    );
    assert!(state.converged);
    (integrals, state)
}

#[test]
fn embedding_hydroxyl_in_water_recovers_the_whole_system_unrestricted() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, state) = doublet(&ctx);
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let report = &embedding.partition.report;
        assert_eq!((report.n_a, report.n_b), ([4, 3], [4, 4]));
        assert!((report.sz_a - 0.5).abs() < 1e-12 && report.sz_b.abs() < 1e-12);
        recovery(&integrals, &embedding, whole, "OH in H2O, UKS");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_hydroxyl_in_water_recovers_the_whole_system_restricted_open_shell() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, false);
        let t0 = std::time::Instant::now();
        let roks = integrals
            .restricted_open_shell("lda", particles, &tight())
            .unwrap();
        eprintln!(
            "ROKS: converged {} in {} iterations, {:?}",
            roks.converged,
            roks.iterations,
            t0.elapsed()
        );
        assert!(roks.converged);
        let whole = roks.energy + integrals.nuclear;
        let embedding = integrals
            .embed_roks(&roks, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let report = &embedding.partition.report;
        assert_eq!((report.n_a, report.n_b), ([4, 3], [4, 4]));
        recovery(&integrals, &embedding, whole, "OH in H2O, ROKS");
    }
    assert_eq!(ctx.memory_used(), 0);
}
