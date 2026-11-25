//! The Cholesky tolerance of the PAW-LCAO supercell against the accuracy it needs
//! (`molecular::periodic::paw::SUPERCELL_CHOLESKY_TOLERANCE`). The pair matrix of the Lowdin
//! functions has no low-rank structure (its eigenvalues fall off smoothly), so the rank, and the
//! memory of the factors, follow the tolerance; the largest unused pair integral bounds each
//! integral and the energy per cell follows it to within a size-dependent factor. The tolerance
//! the supercell takes by default (the calculator's 1e-8 eV) keeps the RHF and the active-space
//! energies per cell within 1e-6 Hartree of a tight factorization on every case measured. Needs `MANDACARU_PAW_PATH`.
mod paw_supercell_support;
mod setup_shells_support;

use paw_supercell_support::{cells_with_basis, hydrogen_chain_cell, silicon_cell, Primitive};

use mandacaru_core::{
    molecular::{periodic::paw::SUPERCELL_CHOLESKY_TOLERANCE, MolecularIntegrals, ScfOptions},
    quantum::SolveOptions,
    Context,
};
use std::sync::Arc;

const REFERENCE: f64 = 1e-12;

/// What one factorization gave: the rank, the RHF energy per cell and (with `active`) the
/// correlation energy per cell of the 4-qubit space of the HOMO and the LUMO.
struct Run {
    rank: usize,
    rhf: f64,
    correlation: f64,
}

fn run(
    setup: &Arc<mandacaru_core::periodic::setup::PeriodicSetup>,
    mesh: [usize; 3],
    tolerance: Option<f64>,
    active: bool,
) -> Run {
    let cells = mesh.iter().product::<usize>() as f64;
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let integrals =
        MolecularIntegrals::paw_supercell(&ctx, setup.clone(), mesh, tolerance).unwrap();
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };
    let rhf = integrals
        .mean_field("rhf", [n / 2, n / 2], &options)
        .unwrap();
    let rank = integrals.eri().unwrap().report().cholesky.unwrap().0;
    let mut correlation = 0.;
    if active {
        let frozen: Vec<String> = (0..n / 2 - 1).map(|i| i.to_string()).collect();
        let spec = format!(
            r#"{{"orbitals": [{}, {}], "frozen": [{}]}}"#,
            n / 2 - 1,
            n / 2,
            frozen.join(", ")
        );
        let model = rhf.active_model(&integrals, &spec).unwrap();
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let solved = problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        correlation = (solved.energy - solved.reference) / cells;
    }
    Run {
        rank,
        rhf: (rhf.electronic_energy + integrals.nuclear) / cells,
        correlation,
    }
}

fn silicon(basis: &str, _mesh: [usize; 3]) -> Arc<mandacaru_core::periodic::setup::PeriodicSetup> {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let cell: Primitive = silicon_cell();
    Arc::new(cells_with_basis(
        &ctx, "lda-sr", false, &cell, 1, [0.; 3], basis,
    ))
}

fn hydrogen_chain(basis: &str) -> Arc<mandacaru_core::periodic::setup::PeriodicSetup> {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let cell: Primitive = hydrogen_chain_cell();
    Arc::new(cells_with_basis(
        &ctx, "lda-sr", false, &cell, 1, [0.; 3], basis,
    ))
}

/// Si 2 x 1 x 1 at SZ (`m = 16`, 136 pairs): measured against the reference 1e-12 (rank 136),
/// 1e-6 drops four pairs and moves the RHF energy per cell by +2.69e-7 and the correlation by
/// -2.17e-9 Hartree; 1e-5 drops 30 and moves them by +2.39e-5 and +5.09e-7: the energy follows
/// the tolerance, and the default is exact on this cell. (Re-measured 2026-11-23 after the
/// v26.11.22-23 model changes; the bounds below were not changed.)
#[test]
fn the_energy_per_cell_follows_the_tolerance_on_silicon_sz() {
    let setup = silicon("SZ", [2, 1, 1]);
    let reference = run(&setup, [2, 1, 1], Some(REFERENCE), true);
    assert_eq!(reference.rank, 136);
    for (tolerance, rank_below, rhf, correlation) in [
        (None, 137, 1e-9, 1e-9),
        (Some(1e-6), 134, 1e-6, 1e-8),
        (Some(1e-5), 108, 1e-4, 1e-6),
    ] {
        let got = run(&setup, [2, 1, 1], tolerance, true);
        println!(
            "Si SZ 2x1x1 tolerance {tolerance:?}: rank {}, RHF/cell {:+.2e}, correlation/cell {:+.2e}",
            got.rank,
            got.rhf - reference.rhf,
            got.correlation - reference.correlation
        );
        assert!(got.rank < rank_below, "rank {}", got.rank);
        assert!(
            (got.rhf - reference.rhf).abs() < rhf,
            "RHF {:e}",
            got.rhf - reference.rhf
        );
        assert!(
            (got.correlation - reference.correlation).abs() < correlation,
            "correlation {:e}",
            got.correlation - reference.correlation
        );
    }
}

