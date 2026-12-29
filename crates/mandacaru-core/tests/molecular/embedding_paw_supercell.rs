//! Embedding on the PAW-LCAO Gamma supercell of an H2 chain (`molecular::periodic::paw_fock`):
//! the Kohn-Sham matrices and energy of a density of the supercell come from the crystal whose
//! unit cell is the supercell. The gates, in order, each printed:
//!
//! 1. the crystal's overlap, in the real rows, is the supercell's (checked at construction, so a
//!    frame error fails every call);
//! 2. the matrices and the energy of the converged density of the primitive-mesh engine are its
//!    own: the Fock matrix commutes with the density, its levels are the state's, and the
//!    energy is the state's;
//! 3. the embedded problem of one cell recovers the whole chain (DFT-in-DFT).
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support::{cells_of, cells_with_pins_in, hydrogen_chain_cell};
use mandacaru_math::Context;
use mandacaru_molecular::embedding::{ActiveOptions, EmbeddingOptions};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use std::sync::Arc;

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        ..ScfOptions::default()
    }
}

fn chain(ctx: &Context, cells: usize) -> MolecularIntegrals {
    let setup = cells_of(ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    MolecularIntegrals::paw_supercell(ctx, Arc::new(setup), [cells, 1, 1], Some(1e-11)).unwrap()
}

#[test]
fn embedding_paw_supercell_fock_at_the_converged_density_is_the_primitive_mesh_engines() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 3);
        let state = integrals.kohn_sham("lda", [3, 3], false, &tight()).unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let (fock, energy) = integrals
            .kohn_sham_fock("lda", &state.densities[..1])
            .unwrap();
        let commutator = &fock[0] * &state.densities[0] - &state.densities[0] * &fock[0];
        let miss = commutator.iter().fold(0f64, |w, z| w.max(z.norm()));
        let (mut levels, _) = mandacaru_math::linalg::eigen(fock[0].clone()).unwrap();
        levels.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // The levels differ from the state's by one uniform potential (the SCF's gauge at a
        // fixed electron count): the spread of the differences is the comparison.
        let differences: Vec<f64> = levels
            .iter()
            .zip(&state.energies[0])
            .map(|(a, b)| a - b)
            .collect();
        let level_miss = differences.iter().cloned().fold(f64::MIN, f64::max)
            - differences.iter().cloned().fold(f64::MAX, f64::min);
        eprintln!(
            "PAW supercell fock at the converged density: [F, gamma] {miss:.2e}, levels {level_miss:.2e} Ha, \
             energy {:.10} against the state's {:.10} (miss {:.2e} Ha)",
            energy + integrals.nuclear,
            whole,
            energy + integrals.nuclear - whole
        );
        assert!(miss < 1e-7, "[F, gamma] {miss:e}");
        assert!(level_miss < 1e-7, "levels {level_miss:e}");
        assert!((energy + integrals.nuclear - whole).abs() < 1e-8);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The public route hands the setup its dataset files per atom in atom order (the binding stores
/// the species' paths that way, even when the atom and species counts match); the crystal of the
/// supercell must carry them into every cell instead of refusing the longer atom list.
#[test]
fn embedding_paw_supercell_takes_the_per_atom_dataset_files_of_the_public_route() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let mut setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
        let recipe = setup.recipe.as_mut().expect("the setup keeps its request");
        let per_species = recipe.dataset_files.clone().expect("named dataset files");
        assert_eq!(per_species.len(), 1);
        recipe.dataset_files = Some(
            recipe
                .atoms
                .iter()
                .map(|atom| per_species[atom.species].clone())
                .collect(),
        );
        assert_eq!(recipe.dataset_files.as_ref().unwrap().len(), 2);
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [3, 1, 1], Some(1e-11))
                .unwrap();
        let state = integrals.kohn_sham("lda", [3, 3], false, &tight()).unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        eprintln!("per-atom dataset files: recovery error {error:.3e} Ha");
        assert!(error.abs() < 1e-8, "{error:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// SPADE on the PAW-LCAO supercell: one cell of a three-cell chain is active.
#[test]
fn embedding_paw_supercell_spade_cuts_one_cell_out_of_the_chain() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 3);
        let state = integrals.kohn_sham("lda", [3, 3], false, &tight()).unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let mut options = EmbeddingOptions::atoms(vec![0, 1]);
        options.localizer = "spade".into();
        let embedding = integrals.embed(&state, &options).unwrap();
        let record = &embedding.partition.report.selections[0];
        eprintln!(
            "PAW chain, SPADE: A holds {} of 3 orbitals, gap {:.4}, sigma {:.4?}",
            record.active, record.gap, record.singular_values
        );
        assert_eq!(embedding.partition.report.n_a, [1, 1]);
        assert!(record.gap > 0.3, "{record:?}");
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        assert!(error.abs() < 1e-8, "{error:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_a_cell_of_a_paw_supercell_recovers_the_whole_chain() {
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
                "PAW supercell chain, cell {cell} active: whole {whole:.10}, recovery error {error:.3e} Ha, \
                 N_A {:?}, N_B {:?}, max|gA S gB| {:.2e}",
                report.n_a, report.n_b, report.overlap_residual[0]
            );
            assert!(error.abs() < 1e-8, "{error:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The same-level model of the supercell (its one-body operator, its Coulomb integrals with the
/// spheres' one-center pair terms `1/2 X DeltaW X`, and the constant of the crystal) reproduces
/// the crystal's energy without its exchange-correlation (the grid's, and the spheres' beyond
/// first order about the empty spheres) at densities of any electron count: the whole chain, one
/// cell, the other cells, and a mixture.
#[test]
fn embedding_paw_supercell_same_level_model_is_the_crystals_energy_without_exchange_correlation() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = chain(&ctx, 3);
        let state = integrals.kohn_sham("lda", [3, 3], false, &tight()).unwrap();
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let (a, b) = (
            &embedding.partition.gamma_a[0],
            &embedding.partition.gamma_b[0],
        );
        let densities = [
            ("whole", state.densities[0].clone()),
            ("A", a.clone()),
            ("B", b.clone()),
            ("A + B/2", a + b * nalgebra::Complex::new(0.5, 0.)),
        ];
        let constant = integrals.same_level_constant("lda", 6).unwrap() + integrals.nuclear_for(6);
        let mut worst = 0f64;
        for (name, d) in densities {
            let crystal = integrals
                .paw_supercell_energy_without_xc("lda", std::slice::from_ref(&d))
                .unwrap();
            let model = integrals
                .same_level_energy("lda", std::slice::from_ref(&d))
                .unwrap();
            let miss = crystal - (constant + model.one_body + model.hartree);
            eprintln!(
                "{name}: crystal {crystal:.10}, model {:.10} (one-body {:.8}, Coulomb {:.8}, constant {constant:.8}): miss {miss:.3e} Ha",
                constant + model.one_body + model.hartree,
                model.one_body,
                model.hartree
            );
            worst = worst.max(miss.abs());
        }
        // The pair columns of the supercell carry the crystal's Hartree energy to 1e-7 Ha.
        assert!(worst < 1e-6, "{worst:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The active Hamiltonian of one cell of the PAW chain: its determinant lies above the whole
/// chain's Kohn-Sham energy by the exchange against the functional's (tens of mHa for H2), and
/// the offset does not grow with the size of the supercell (the Madelung term).
#[test]
fn embedding_paw_supercell_active_hamiltonian_offset_does_not_depend_on_the_cell_count() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut offsets = Vec::new();
    for cells in [2usize, 3, 4] {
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
            "PAW chain of {cells} cells: active electrons {:?}, offset {offset:.6} Ha (Madelung term {:.6}, quadrupole term {:.6}, environment {:.6})",
            built.report.electrons, built.report.madelung, built.report.quadrupole, built.report.environment
        );
        offsets.push(offset);
    }
    let spread = offsets.iter().cloned().fold(f64::MIN, f64::max)
        - offsets.iter().cloned().fold(f64::MAX, f64::min);
    eprintln!("spread of the offset over 2, 3, 4 cells: {spread:.3e} Ha");
    assert!(offsets.iter().all(|o| o.abs() < 0.05), "{offsets:?}");
    assert!(spread < 1e-3, "{offsets:?}");
    assert_eq!(ctx.memory_used(), 0);
}

/// The float64 offset of the active Hamiltonian of the first cell of the three-cell chain from
/// the chain's Kohn-Sham energy (Hartree).
fn active_offset(ctx: &Context) -> f64 {
    let integrals = chain(ctx, 3);
    let state = integrals.kohn_sham("lda", [3, 3], false, &tight()).unwrap();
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
    built.report.reference_energy - (state.electronic_energy + integrals.nuclear)
}

/// float32 runs the crystal of the supercell in float32 and recovers the whole chain to its own
/// accuracy, against the float64 energy.
#[test]
fn embedding_paw_supercell_float32_recovers_the_whole_chain() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let cell = hydrogen_chain_cell();
        let spacing = (0..3)
            .map(|a| cell.lattice.column(a).norm() / cell.shape[a] as f64)
            .fold(0f64, f64::max);
        let setup = Arc::new(cells_with_pins_in(
            &ctx, "lda-sr", false, &cell, 1, [0.; 3], "SZ", spacing, "float32",
        ));
        let integrals =
            MolecularIntegrals::<f32>::paw_supercell_as(&ctx, setup, [3, 1, 1], None).unwrap();
        let options = ScfOptions {
            tolerance: 1e-6,
            ..ScfOptions::default()
        };
        let state = integrals.kohn_sham("lda", [3, 3], false, &options).unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let embedded = embedding.solve_embedded(&integrals, &options).unwrap();
        assert!(embedded.converged);
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        eprintln!("float32 PAW supercell chain: whole {whole:.7}, recovery error {error:.3e} Ha");
        assert!(error.abs() < 2e-4, "{error:e}");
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
        // The offset is a property of the model and the basis: the float64 route of the same chain
        // gives it (0.016804 Ha with the default basis of 2026-12-22; 0.013581 Ha with the 0.1 eV
        // energy shift before it), and float32 follows it to its own accuracy.
        let offset = built.report.reference_energy - whole;
        let reference = active_offset(&ctx);
        eprintln!(
            "float32 PAW supercell chain: active offset {offset:.6} Ha, float64 {reference:.6} Ha"
        );
        assert!(
            (f64::from(offset) - reference).abs() < 2e-4,
            "{offset:e} against {reference:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
