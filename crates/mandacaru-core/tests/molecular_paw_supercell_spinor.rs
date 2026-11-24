//! The PAW-LCAO supercell of a spin-orbit dataset (`molecular::periodic::paw`): an HCl chain on the
//! fully relativistic LDA set (`lda-fr`, SZ), the crystal's spin-orbit term folded onto the
//! supercell and the generalized Hartree-Fock (spinor) model built on it.
//!
//! * the folded term unfolds to the crystal's own `KPoint::spin_orbit` at every mesh point, is
//!   Hermitian and has the structure of a time-reversal symmetric operator on real functions;
//! * the generalized Hartree-Fock energy per cell of the `(2, 1, 1)` mesh equals that of the
//!   doubled cell at Gamma (the Born-von Karman identity, built from the doubled cell's own
//!   spin-orbit matrix elements, not from the fold);
//! * the folded term in the raw atomic orbitals of a molecule in a box equals the molecule's own
//!   spin-orbit term (the molecular PAW route, an isolated grid);
//! * the exact ground state of the supercell's spinor model (the full Gamma model, and a
//!   two-cell model with a frozen core and an active space of Kramers pairs) against ADAPT-VQE
//!   and the fixed-ansatz VQE, and the refusals (collinear Hartree-Fock, the analytic force) by
//!   name.
//!
//! Needs `MANDACARU_PAW_PATH`.
mod paw_supercell_support;
mod setup_shells_support;

use mandacaru_core::{
    math::linalg::eigen,
    molecular::{
        periodic::paw::{HamiltonianKind, PawSupercell},
        spinor_dft::spin_orbit_term,
        MolecularIntegrals, ScfOptions,
    },
    periodic::setup::PeriodicSetup,
    quantum::{optimizer, Encoding, QuantumProblem, SolveOptions, C64},
    Context,
};
use nalgebra::{DMatrix, Matrix3};
use paw_supercell_support::{cells_of, molecular_integrals, Primitive};
use std::sync::Arc;

/// HCl (bond 2.41 Bohr along `a1`) in a skew cell of 7 Bohr: one Cl 3s/3p and one H 1s per cell.
fn hydrogen_chloride_cell() -> Primitive {
    Primitive {
        lattice: Matrix3::new(7., 0.8, 0.4, 0., 6.5, 0.6, 0., 0., 7.5),
        shape: [20, 19, 22],
        atoms: vec![
            ("Cl", [0.1, 0.2, 0.15]),
            ("H", [0.1 + 2.41 / 7., 0.2, 0.15]),
        ],
    }
}

fn setup(ctx: &Context, copies: usize) -> PeriodicSetup {
    cells_of(
        ctx,
        "lda-fr",
        true,
        &hydrogen_chloride_cell(),
        copies,
        [0.; 3],
    )
}

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-11,
        max_iterations: 400,
        ..ScfOptions::default()
    }
}

/// The generalized Hartree-Fock energy per mesh cell (Hartree) of the PAW supercell of `mesh`.
fn ghf_per_cell(
    ctx: &Context,
    setup: PeriodicSetup,
    mesh: [usize; 3],
) -> (
    f64,
    MolecularIntegrals,
    mandacaru_core::molecular::MeanField,
) {
    let integrals = MolecularIntegrals::paw_supercell(ctx, Arc::new(setup), mesh, None).unwrap();
    assert_eq!(integrals.kind(), HamiltonianKind::PawSupercell);
    let n = integrals.neutral_electrons();
    let state = integrals
        .mean_field("ghf", [n / 2, n - n / 2], &options())
        .unwrap();
    assert!(state.converged, "GHF {mesh:?} did not converge");
    let cells: usize = mesh.iter().product();
    (
        (state.electronic_energy + integrals.nuclear) / cells as f64,
        integrals,
        state,
    )
}

/// The folded term is the crystal's at every mesh point, Hermitian, and time-reversal symmetric
/// on the supercell's real functions: `h_dd = conj h_uu`, `h_du = -conj h_ud`.
#[test]
fn the_spin_orbit_term_unfolds_to_the_crystals_at_every_mesh_point() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    for mesh in [[1, 1, 1], [2, 1, 1]] {
        let setup = setup(&ctx, 1);
        let supercell = PawSupercell::new(&ctx, &setup, mesh).unwrap();
        let soc = supercell
            .spin_orbit
            .as_ref()
            .expect("a spin-orbit setup folds the spin-orbit term");
        let (m, cells) = (supercell.m, supercell.n_cells());
        let size = cells * m;
        assert_eq!(soc.shape(), (2 * size, 2 * size));
        let block = |s: usize, t: usize| soc.view((s * size, t * size), (size, size)).into_owned();
        let largest = soc.iter().fold(0f64, |a, v| a.max(v.norm()));
        let hermitian = (soc - soc.adjoint())
            .iter()
            .fold(0f64, |a, v| a.max(v.norm()));
        let (dd, du) = (
            (block(1, 1) - block(0, 0).conjugate())
                .iter()
                .fold(0f64, |a, v| a.max(v.norm())),
            (block(1, 0) + block(0, 1).conjugate())
                .iter()
                .fold(0f64, |a, v| a.max(v.norm())),
        );
        let mut unfolded = 0f64;
        for (index, k) in supercell.kpoints.iter().enumerate() {
            let crystal = supercell.points[index]
                .spin_orbit
                .as_ref()
                .expect("the crystal carries its spin-orbit term");
            for s in 0..2 {
                for t in 0..2 {
                    let real_rows = supercell.harmonics.adjoint()
                        * crystal.view((s * m, t * m), (m, m))
                        * &supercell.harmonics;
                    let miss = supercell.unfold(&block(s, t), *k).unwrap() - real_rows;
                    unfolded = unfolded.max(miss.iter().fold(0f64, |a, v| a.max(v.norm())));
                }
            }
        }
        println!(
            "HCl {mesh:?} (m {m}, {cells} cells): |h_SO| max {largest:.3e} Ha; hermitian {hermitian:.2e}; \
             time reversal dd {dd:.2e} du {du:.2e}; unfold - crystal {unfolded:.2e}"
        );
        assert!(largest > 1e-3, "the Cl 3p spin-orbit term is missing");
        assert!(hermitian < 1e-12 * largest, "{hermitian:e}");
        assert!(
            dd < 1e-10 * largest && du < 1e-10 * largest,
            "{dd:e} {du:e}"
        );
        assert!(unfolded < 1e-12, "{unfolded:e}");
    }
    // A collinear dataset folds none.
    let plain = cells_of(&ctx, "lda-sr", false, &hydrogen_chloride_cell(), 1, [0.; 3]);
    assert!(PawSupercell::new(&ctx, &plain, [2, 1, 1])
        .unwrap()
        .spin_orbit
        .is_none());
}

/// The phase convention at `k != 0`, without an SCF: the `(2, 1, 1)` supercell's folded term (the
/// mesh point `(1/2, 0, 0)` carries a complex Bloch phase) equals, block by block, the term the
/// crystal setup builds directly for the doubled cell at Gamma (no phase), in the same real rows.
#[test]
fn the_folded_spin_orbit_term_is_the_doubled_cells_at_gamma() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let folded = PawSupercell::new(&ctx, &setup(&ctx, 1), [2, 1, 1]).unwrap();
    let doubled = PawSupercell::new(&ctx, &setup(&ctx, 2), [1, 1, 1]).unwrap();
    let (a, b) = (
        folded.spin_orbit.as_ref().unwrap(),
        doubled.spin_orbit.as_ref().unwrap(),
    );
    assert_eq!(a.shape(), b.shape());
    let miss = (a - b).iter().fold(0f64, |x, v| x.max(v.norm()));
    let scalar = (&folded.one_body - &doubled.one_body).amax();
    let coupling = a
        .view((0, folded.m), (folded.m, folded.m))
        .iter()
        .fold(0f64, |x, v| x.max(v.norm()));
    println!(
        "folded (2,1,1) - doubled cell at Gamma: spin-orbit {miss:.2e} Ha, scalar one-body {scalar:.2e} Ha \
         (largest cell-0/cell-1 spin-orbit entry {coupling:.2e})"
    );
    assert!(
        coupling > 1e-6,
        "the two cells do not couple: the phase is not seen"
    );
    assert!(miss < 1e-10 && scalar < 1e-10, "{miss:e} {scalar:e}");
}

/// The spin-orbit term of `integrals` in its raw atomic orbitals, `(I_2 x Y)^T h (I_2 x Y)` with
/// `Y` the inverse of the Lowdin frame.
fn raw_spin_orbit(integrals: &MolecularIntegrals) -> DMatrix<C64> {
    let term = spin_orbit_term(integrals)
        .unwrap()
        .expect("a spin-orbit Hamiltonian carries its term");
    let m = integrals.m();
    let y = integrals
        .lowdin
        .clone()
        .try_inverse()
        .unwrap()
        .map(|v| C64::new(v, 0.));
    let mut out = DMatrix::<C64>::zeros(2 * m, 2 * m);
    for s in 0..2 {
        for t in 0..2 {
            let block = term.view((s * m, t * m), (m, m));
            out.view_mut((s * m, t * m), (m, m))
                .copy_from(&(y.transpose() * block * &y));
        }
    }
    out
}

/// An independent oracle of the folded term: a molecule in a box, whose spin-orbit term the
/// molecular PAW route builds from its own projections on an isolated grid, has in the raw atomic
/// orbitals the same operator as the supercell's term (a one-center operator: the periodic images
/// do not enter, unlike the Coulomb integrals).
#[test]
fn the_supercells_spin_orbit_term_is_the_molecules_in_the_raw_orbitals() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let bohr = 1. / 0.529177210903;
    let spacing = 0.25 * bohr;
    let nodes = (8f64 * bohr / spacing).round() as usize;
    let side = nodes as f64 * spacing;
    let atoms = [("Cl", [-1.2, 0.1, 0.]), ("H", [1.2, 0.1, 0.])];
    let cell = Primitive {
        lattice: Matrix3::from_diagonal_element(side),
        shape: [nodes; 3],
        atoms: atoms
            .iter()
            .map(|(symbol, x)| (*symbol, std::array::from_fn(|a| 0.5 + x[a] / side)))
            .collect(),
    };
    let setup = cells_of(&ctx, "lda-fr", true, &cell, 1, [0.; 3]);
    let molecule = molecular_integrals(&ctx, &setup);
    let crystal =
        MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [1, 1, 1], Some(1e-12)).unwrap();
    assert_eq!(molecule.m(), crystal.m());
    let (a, b) = (raw_spin_orbit(&molecule), raw_spin_orbit(&crystal));
    let largest = a.iter().fold(0f64, |x, v| x.max(v.norm()));
    let gap = (&a - &b).iter().fold(0f64, |x, v| x.max(v.norm()));
    println!(
        "HCl in an {side:.2} Bohr box: raw-orbital spin-orbit term, largest entry {largest:.4e} Ha, \
         supercell - molecule {gap:.3e} Ha"
    );
    assert!(largest > 1e-3, "{largest:e}");
    assert!(gap < 1e-10, "{gap:e}");
}

/// The Born-von Karman identity of the spinor model: the generalized Hartree-Fock energy per cell
/// of the `(2, 1, 1)` mesh equals the doubled cell's at Gamma, whose spin-orbit matrix elements
/// are the crystal setup's own at that cell (not folded).
#[test]
#[ignore = "slow: 10 s (measured 2026-11-24); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test molecular_paw_supercell_spinor -- --ignored --exact a_two_cell_mesh_is_the_doubled_cell_at_gamma_with_spin_orbit --nocapture"]
fn a_two_cell_mesh_is_the_doubled_cell_at_gamma_with_spin_orbit() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (mesh, on_mesh, _) = ghf_per_cell(&ctx, setup(&ctx, 1), [2, 1, 1]);
    let (doubled, on_doubled, _) = ghf_per_cell(&ctx, setup(&ctx, 2), [1, 1, 1]);
    assert_eq!(on_mesh.m(), on_doubled.m());
    let (gamma, _, _) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    let doubled = doubled / 2.;
    println!(
        "HCl GHF per cell: mesh (2,1,1) {mesh:.12}, doubled cell at Gamma {doubled:.12}, \
         difference {:.2e} Ha; Gamma only {gamma:.12}",
        mesh - doubled
    );
    assert!(
        (mesh - doubled).abs() < 1e-8,
        "the fold misses by {:e}",
        mesh - doubled
    );
    assert!(
        (mesh - gamma).abs() > 1e-5,
        "the mesh does not see the second cell"
    );
}

/// The supercell's spinor model: the exact level of the total-number sector against ADAPT-VQE with
/// the default spin-orbit pool, and the reference determinant above it.
#[test]
fn adapt_vqe_on_the_supercells_spinor_model_reaches_the_exact_level() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    // The state feels the term: its spin-orbit energy is not roundoff.
    let term = mandacaru_core::molecular::spinor_dft::spin_orbit_term(&integrals)
        .unwrap()
        .expect("the supercell carries its spin-orbit term");
    let spin_orbit_energy = (&state.densities[0] * &term).trace().re;
    println!("HCl Gamma supercell: spin-orbit energy {spin_orbit_energy:.6e} Ha");
    assert!(spin_orbit_energy.abs() > 1e-7, "{spin_orbit_energy:e}");
    let model = state.model(&integrals).unwrap();
    assert!(model.spinor);
    let operator = model.operator(&ctx, "jordan_wigner").unwrap();
    assert!(
        QuantumProblem::spin_mixed(
            &ctx,
            &Encoding::new("jordan_wigner", 2 * model.m, model.particles).unwrap(),
            &operator
        )
        .unwrap(),
        "the spin-orbit term of Cl mixes the spinors"
    );
    let problem: QuantumProblem = model
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    assert!(problem.total_number);
    assert_eq!(problem.pool_name, "spin-orbit");
    let dimension = problem.basis.as_ref().unwrap().len();
    let dense = problem.dense.as_ref().unwrap();
    let (levels, _) = eigen(DMatrix::<C64>::from_row_slice(
        dimension,
        dimension,
        dense.as_slice(),
    ))
    .unwrap();
    let exact = levels.iter().copied().fold(f64::INFINITY, f64::min);
    let reference = problem
        .hamiltonian
        .expectation_at(problem.register_reference())
        .re;
    let solve = SolveOptions {
        adapt: true,
        max_growth: 120,
        gradient_tolerance: Some(1e-8),
        optimizer: optimizer::Options {
            tolerance: Some(1e-11),
            ..Default::default()
        },
        ..Default::default()
    };
    let energy = problem.solve(&solve, None).unwrap().energy;
    println!(
        "HCl supercell spinor model ({} qubits, {dimension} determinants): exact {exact:.12} Ha, \
         reference {reference:.9} Ha, ADAPT {energy:.12} Ha, miss {:.2e}",
        2 * model.m,
        energy - exact
    );
    assert!(
        reference > exact + 1e-6,
        "the reference is the ground state"
    );
    assert!(energy - exact > -1e-9 && energy - exact < 1e-6);
}

/// The two-cell supercell (20 spinors, 16 electrons) with a frozen core of Kramers pairs and an
/// active space of four pairs (8 qubits, 4 electrons): VQE (the fixed ansatz) and ADAPT-VQE against
/// the exact level of the same reduced operator's total-number sector.
#[test]
#[ignore = "slow: 12 s (measured 2026-11-24); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test molecular_paw_supercell_spinor -- --ignored --exact vqe_and_adapt_vqe_on_a_two_cell_active_space_reach_the_exact_level --nocapture"]
fn vqe_and_adapt_vqe_on_a_two_cell_active_space_reach_the_exact_level() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [2, 1, 1]);
    let model = state
        .active_model(
            &integrals,
            r#"{"frozen":[0,1,2,3,4,5],"orbitals":[6,7,8,9]}"#,
        )
        .unwrap();
    assert!(model.spinor);
    let problem = model
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    assert_eq!(problem.pool_name, "spin-orbit");
    let dimension = problem.basis.as_ref().unwrap().len();
    let dense = problem.dense.as_ref().unwrap();
    let (levels, _) = eigen(DMatrix::<C64>::from_row_slice(
        dimension,
        dimension,
        dense.as_slice(),
    ))
    .unwrap();
    let exact = levels.iter().copied().fold(f64::INFINITY, f64::min);
    let reference = problem
        .hamiltonian
        .expectation_at(problem.register_reference())
        .re;
    assert!(
        reference > exact + 1e-6,
        "the reference is the ground state"
    );
    for adapt in [false, true] {
        let solve = SolveOptions {
            adapt,
            max_growth: 150,
            gradient_tolerance: Some(1e-10),
            optimizer: optimizer::Options {
                tolerance: Some(1e-11),
                ..Default::default()
            },
            ..Default::default()
        };
        let energy = problem.solve(&solve, None).unwrap().energy;
        println!(
            "HCl (2,1,1) active space ({} qubits, {dimension} determinants): exact {exact:.12} Ha, \
             reference {reference:.9} Ha, {} {energy:.12} Ha, miss {:.2e}",
            2 * model.m,
            if adapt { "ADAPT-VQE" } else { "VQE" },
            energy - exact
        );
        assert!(
            energy - exact > -1e-9 && energy - exact < 1e-6,
            "adapt {adapt}"
        );
    }
}

/// Collinear Hartree-Fock cannot carry the spin-orbit term, and a spinor supercell has no
/// analytic force yet: both are refused by name.
#[test]
fn collinear_hartree_fock_and_the_analytic_force_are_refused_by_name() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    let n = integrals.neutral_electrons();
    for method in ["rhf", "uhf"] {
        let error = integrals
            .mean_field(method, [n / 2, n / 2], &options())
            .err()
            .unwrap_or_else(|| panic!("{method} ran on a spin-orbit supercell"));
        assert!(
            error.to_string().contains("spin-orbit"),
            "{method}: {error}"
        );
    }
    let error = integrals
        .gradient(&state)
        .err()
        .expect("a spinor supercell has no analytic force");
    assert!(error.to_string().contains("spin-orbit"), "{error}");
}
