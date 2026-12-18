//! Embedding on a Gamma-point supercell of a crystal (the Born-von Karman supercell of the
//! all-electron basis): the supercell is a molecule on a periodic grid, so the partition, the
//! Huzinaga projector and the embedded Hamiltonian are the molecule's code. One primitive cell of
//! a hydrogen-dimer chain is the active subsystem, the rest of the chain its environment.
use crate::embedding_hamiltonian::parts;
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit};
use mandacaru_molecular::embedding::{ActiveOptions, EmbeddingOptions, EmbeddingSpec};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

const BOHR: f64 = 0.529177210903;

fn chain(ctx: &Context, cells: usize) -> MolecularIntegrals {
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[0., 0., 0.], [0.74, 0., 0.]],
        [[2.4, 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    MolecularIntegrals::supercell(
        ctx,
        &primitive,
        [cells, 1, 1],
        r#"{"name":"HAO"}"#,
        0.45 / BOHR,
        None,
        Precision::Float64,
    )
    .unwrap()
}

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        ..ScfOptions::default()
    }
}

#[test]
fn embedding_a_cell_of_a_gamma_supercell_recovers_the_whole_chain() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 3);
        let state = integrals.kohn_sham("lda", [3, 3], false, &tight()).unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        for cell in [0usize, 1] {
            let embedding = integrals
                .embed(
                    &state,
                    &EmbeddingOptions::atoms(vec![2 * cell, 2 * cell + 1]),
                )
                .unwrap();
            let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
            assert!(embedded.converged);
            let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
            let report = &embedding.partition.report;
            eprintln!(
                "supercell chain, cell {cell} active: whole {whole:.10}, recovery error {error:.3e} \
                 Ha, N_A {:?}, N_B {:?}, max|gA S gB| {:.2e}",
                report.n_a, report.n_b, report.overlap_residual[0]
            );
            assert_eq!((report.n_a, report.n_b), ([1, 1], [2, 2]));
            assert!(error.abs() < 1e-8, "{error:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The Coulomb and one-body energies of the Hamiltonian are the Kohn-Sham engine's on the
/// supercell too (the lattice-summed Coulomb tensor against the Hartree term on the grid).
#[test]
fn embedding_supercell_hamiltonian_has_the_kohn_sham_engines_coulomb_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 3);
        for (hamiltonian, engine) in parts(&integrals, [3, 3], false) {
            assert!(
                (hamiltonian - engine).abs() < 1e-8,
                "{hamiltonian} {engine}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_a_supercell_builds_the_active_hamiltonian() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 3);
        let state = integrals.kohn_sham("lda", [3, 3], false, &tight()).unwrap();
        let spec = EmbeddingSpec::parse(r#"{"active_atoms": [0, 1]}"#).unwrap();
        let problem = integrals.embedded_problem(&state, &spec, &tight()).unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        assert_eq!(problem.model.particles, [1, 1]);
        assert!((problem.dft_in_dft_energy - whole).abs() < 1e-8);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The energy of the determinant of the Kohn-Sham orbitals of A in the Hamiltonian of the
/// embedding, less the whole system's Kohn-Sham energy: the exchange against the functional's
/// exchange-correlation, and in a Gamma supercell the exchange's image error, which the periodic
/// kernel (without its `G = 0` term) carries to second order: half the electron count of A times
/// the Madelung constant (monopole, falling with the cell) and the quadrupole term
/// `c_ab Tr[g r_a (1 - g) r_b]` of the cell. The Hamiltonian restores both, so the offset of one
/// cell of a chain stops depending on the size of the supercell: flat to about a milli-Hartree,
/// where without the quadrupole term it still moves by several.
#[test]
fn embedding_supercell_image_terms_make_the_wavefunction_offset_independent_of_the_cell_size() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut offsets = Vec::new();
    let mut monopole_only = Vec::new();
    for cells in [4usize, 5, 6] {
        let integrals = chain(&ctx, cells);
        let state = integrals
            .kohn_sham("lda", [cells, cells], false, &tight())
            .unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let built = embedding
            .hamiltonian(
                &integrals,
                &embedded,
                &ActiveOptions {
                    frozen: 0,
                    active_orbitals: None,
                    buffer: None,
                },
            )
            .unwrap();
        let offset = built.report.reference_energy - whole;
        eprintln!(
            "chain of {cells} cells: offset {offset:.6} Ha (Madelung term {:.6}, quadrupole term {:.6})",
            built.report.madelung, built.report.quadrupole
        );
        offsets.push(offset);
        monopole_only.push(offset - built.report.quadrupole);
    }
    let spread = |values: &[f64]| {
        values.iter().cloned().fold(f64::MIN, f64::max)
            - values.iter().cloned().fold(f64::MAX, f64::min)
    };
    eprintln!(
        "spread of the offset over 4..6 cells: with the quadrupole term {:.3e}, without {:.3e} Ha",
        spread(&offsets),
        spread(&monopole_only)
    );
    assert!(spread(&offsets) < 2e-3, "{offsets:?}");
    assert!(spread(&offsets) < 0.5 * spread(&monopole_only));
    assert_eq!(ctx.memory_used(), 0);
}

/// The image operator of the exchange is built over the frozen and the active orbitals together:
/// freezing an occupied orbital of A leaves the energy of the reference determinant where it was,
/// and the quadrupole term of the report is the same (a rotation-invariant trace of A's whole
/// occupied space), so the operator's frozen-core arithmetic is the full determinant's.
#[test]
fn embedding_supercell_image_operator_does_not_depend_on_which_orbitals_are_frozen() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 4);
        let state = integrals.kohn_sham("lda", [4, 4], false, &tight()).unwrap();
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1, 2, 3]))
            .unwrap();
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let mut energies = Vec::new();
        let mut terms = Vec::new();
        for frozen in [0usize, 1] {
            let built = embedding
                .hamiltonian(
                    &integrals,
                    &embedded,
                    &ActiveOptions {
                        frozen,
                        active_orbitals: None,
                        buffer: None,
                    },
                )
                .unwrap();
            eprintln!(
                "two cells of four, {frozen} frozen: reference {:.9} Ha, quadrupole term {:.9} Ha",
                built.report.reference_energy, built.report.quadrupole
            );
            energies.push(built.report.reference_energy);
            terms.push(built.report.quadrupole);
        }
        assert!(terms[0] > 0.0, "{terms:?}");
        assert!((terms[0] - terms[1]).abs() < 1e-9, "{terms:?}");
        assert!((energies[0] - energies[1]).abs() < 1e-8, "{energies:?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// SPADE on a Gamma supercell: one cell of the chain is active, the other cells' orbitals have
/// small singular values, the cut is an interior gap (the shell is not handed to A whole), and
/// the embedded problem of A returns the whole chain.
#[test]
fn embedding_supercell_spade_cuts_one_cell_out_of_the_chain() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 4);
        let state = integrals.kohn_sham("lda", [4, 4], false, &tight()).unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let mut options = EmbeddingOptions::atoms(vec![0, 1]);
        options.localizer = "spade".into();
        let embedding = integrals.embed(&state, &options).unwrap();
        let record = &embedding.partition.report.selections[0];
        eprintln!(
            "HAO chain, SPADE: A holds {} of 4 orbitals, gap {:.4}, sigma {:.4?}",
            record.active, record.gap, record.singular_values
        );
        assert_eq!(
            (
                embedding.partition.report.n_a,
                embedding.partition.report.n_b
            ),
            ([1, 1], [3, 3])
        );
        assert!(record.gap > 0.3, "{record:?}");
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        assert!(error.abs() < 1e-8, "{error:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The buffer measures distances over the images of the periodic cell: on a ring of four H2
/// cells, the cell at the end of the list has the same two neighbors (one across the boundary)
/// as one in the middle, so the truncated space has the same size for either.
#[test]
fn embedding_buffer_of_a_supercell_reaches_across_the_boundary() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 4);
        let state = integrals.kohn_sham("lda", [4, 4], false, &tight()).unwrap();
        let mut sizes = Vec::new();
        for cell in [0usize, 1] {
            let embedding = integrals
                .embed(
                    &state,
                    &EmbeddingOptions::atoms(vec![2 * cell, 2 * cell + 1]),
                )
                .unwrap();
            let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
            let mut row = Vec::new();
            for buffer in [None, Some(1.7 / BOHR), Some(1.2 / BOHR)] {
                let built = embedding
                    .hamiltonian(
                        &integrals,
                        &embedded,
                        &ActiveOptions {
                            frozen: 0,
                            active_orbitals: Some(2),
                            buffer,
                        },
                    )
                    .unwrap();
                row.push(built.report.space);
            }
            eprintln!("cell {cell} active: space {row:?} orbitals (whole basis, 1.7 A, 1.2 A)");
            sizes.push(row);
        }
        assert_eq!(sizes[0], sizes[1]);
        assert!(
            sizes[0][2] < sizes[0][1] && sizes[0][1] <= sizes[0][0],
            "{sizes:?}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
