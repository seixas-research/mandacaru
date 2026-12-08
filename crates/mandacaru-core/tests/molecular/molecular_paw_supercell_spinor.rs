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
use crate::paw_supercell_support;

use mandacaru_algebra::Encoding;
use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::{
    periodic::paw::HamiltonianKind, periodic::paw::PawSupercell, spinor_dft::spin_orbit_term,
    MolecularIntegrals, ScfOptions,
};
use mandacaru_periodic::setup::PeriodicSetup;
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{optimizer, QuantumProblem, SolveOptions};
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
) -> (f64, MolecularIntegrals, mandacaru_molecular::MeanField) {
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

/// The supercell's spinor model: the exact level of the total-number sector against ADAPT-VQE with
/// each spin-orbit pool (the model's own and the generalized one, the default of `adapt-vqe`), and
/// the reference determinant above it.
#[test]
fn adapt_vqe_on_the_supercells_spinor_model_reaches_the_exact_level() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    // The state feels the term: its spin-orbit energy is not roundoff.
    let term = mandacaru_molecular::spinor_dft::spin_orbit_term(&integrals)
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
    let mut problem: QuantumProblem = model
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
    assert!(
        reference > exact + 1e-6,
        "the reference is the ground state"
    );
    // The model's own pool, then the generalized one (the default of `adapt-vqe` on a spinor model).
    for pool in ["spin-orbit", "spin-orbit-generalized"] {
        if problem.pool_name != pool {
            problem.use_pool(pool, true).unwrap();
        }
        assert_eq!(problem.pool_name, pool);
        let started = std::time::Instant::now();
        let energy = problem.solve(&solve, None).unwrap().energy;
        println!(
            "HCl supercell spinor model, pool {pool} ({} qubits, {dimension} determinants): exact \
             {exact:.12} Ha, reference {reference:.9} Ha, ADAPT {energy:.12} Ha, miss {:.2e}, {:.1} s",
            2 * model.m,
            energy - exact,
            started.elapsed().as_secs_f64()
        );
        assert!(
            energy - exact > -1e-9 && energy - exact < 1e-6,
            "{pool}: {:e}",
            energy - exact
        );
    }
}

/// Collinear Hartree-Fock cannot carry the spin-orbit term: refused by name. The generalized
/// Hartree-Fock force of the chain is translation invariant up to the grid (the derivatives of
/// the energy per cell nearly cancel over the cell's atoms) and carries a spin-orbit part.
#[test]
fn collinear_hartree_fock_is_refused_and_the_spinor_force_is_translation_invariant() {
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
    let gradient = integrals.gradient(&state).unwrap();
    let g = gradient.total.as_slice();
    let drift = (0..3).map(|x| (g[x] + g[3 + x]).abs()).fold(0f64, f64::max);
    let spin_orbit = gradient
        .terms
        .iter()
        .filter(|(name, _)| name.starts_with("spin_orbit"))
        .flat_map(|(_, values)| values.as_slice().iter().map(|v| v.abs()))
        .fold(0f64, f64::max);
    eprintln!(
        "HCl chain, GHF: dE/dx {:.6e} {:.6e} Ha/Bohr, sum over the cell {drift:.2e}, largest \
         spin-orbit part {spin_orbit:.2e}",
        g[0], g[3]
    );
    // A rigid shift moves the atoms against the fixed grid (the egg-box term), so the sum is
    // small, not zero: 2.6e-6 Ha/Bohr on this grid, where the force follows the reconverged energy
    // to 9e-11.
    assert!(drift < 1e-5, "{drift:e}");
    assert!(spin_orbit > 1e-6, "{spin_orbit:e}");
}

/// With the spin-orbit coupling scaled to zero, the generalized Hartree-Fock state of the closed
/// HCl chain at Gamma is the restricted one of the same chain without the term (the datasets'
/// spin-orbit tables removed), and its analytic force is the restricted force: every piece but
/// the spin-orbit term (the doubled one-body frame, the exchange of the complex spinors as real
/// forms) against the collinear route. The `(2, 1, 1)` mesh matched to 1.8e-14 Ha/Bohr.
#[test]
fn with_the_coupling_zeroed_the_spinor_force_is_the_restricted_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut zeroed = setup(&ctx, 1);
    for coupling in zeroed.spin_orbit_couplings.values_mut() {
        coupling.values.iter_mut().for_each(|v| *v = 0.);
    }
    let mesh = [1, 1, 1];
    let (energy, integrals, state) = ghf_per_cell(&ctx, zeroed, mesh);
    let spinor = integrals.gradient(&state).unwrap();
    let scalar = paw_supercell_support::cells_of(
        &ctx,
        "lda-fr",
        false,
        &hydrogen_chloride_cell(),
        1,
        [0.; 3],
    );
    let scalar = MolecularIntegrals::paw_supercell(&ctx, Arc::new(scalar), mesh, None).unwrap();
    let n = scalar.neutral_electrons();
    let restricted = scalar
        .mean_field("rhf", [n / 2, n / 2], &options())
        .unwrap();
    assert!(restricted.converged);
    let gap = (energy - (restricted.electronic_energy + scalar.nuclear)).abs();
    let collinear = scalar.gradient(&restricted).unwrap();
    let miss = spinor
        .total
        .as_slice()
        .iter()
        .zip(collinear.total.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "HCl chain at Gamma, coupling zeroed: energy gap {gap:.2e} Ha, |spinor - \
         restricted| {miss:.2e} Ha/Bohr (dE/dx of Cl {:.6e})",
        collinear.total.as_slice()[0]
    );
    assert!(gap < 1e-9, "{gap:e}");
    assert!(miss < 1e-8, "{miss:e}");
}

/// The largest difference of two gradients.
fn largest_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max)
}

/// The exact ground state of `problem`'s dense sector and its energy (Hartree).
fn exact_ground(problem: &QuantumProblem) -> (f64, Vec<C64>) {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, vectors) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
    let lowest = (0..d)
        .min_by(|&a, &b| levels[a].total_cmp(&levels[b]))
        .unwrap();
    (
        levels[lowest],
        vectors.column(lowest).iter().copied().collect(),
    )
}

/// The exact state of `state`'s model on `integrals` and its analytic variational force (per
/// cell, per primitive atom).
fn exact_force(
    integrals: &MolecularIntegrals,
    state: &mandacaru_molecular::MeanField,
) -> (f64, Vec<f64>) {
    let model = state.model(integrals).unwrap();
    let problem = model
        .problem(&integrals.context, "jordan_wigner", true, true, true)
        .unwrap();
    let (energy, psi) = exact_ground(&problem);
    let gradient = mandacaru_quantum::response::gradient(
        integrals,
        state,
        &model,
        &problem,
        &psi,
        &mandacaru_quantum::response::Options::default(),
    )
    .unwrap();
    (energy, gradient.gradient.as_slice().to_vec())
}

/// The variational force of the spin-orbit supercell's model: its reference determinant, as a
/// state of the model, has the generalized Hartree-Fock force (orbital-stationary, so no
/// response; the folded spin-orbit term through the spinor density).
#[test]
fn the_determinant_of_the_spinor_model_has_the_mean_field_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    let model = state.model(&integrals).unwrap();
    let problem = model
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let reference = problem.prepare_state(&[], &[], true).unwrap();
    let variational = mandacaru_quantum::response::gradient(
        &integrals,
        &state,
        &model,
        &problem,
        reference.as_slice(),
        &mandacaru_quantum::response::Options::default(),
    )
    .unwrap();
    let mean_field = integrals.gradient(&state).unwrap();
    let determinant = largest_gap(variational.gradient.as_slice(), mean_field.total.as_slice());
    let size = mean_field
        .total
        .as_slice()
        .iter()
        .fold(0f64, |m, v| m.max(v.abs()));
    eprintln!(
        "HCl chain at Gamma: determinant, variational - mean field {determinant:.2e} Ha/Bohr \
         (force {size:.3e})"
    );
    assert!(
        (variational.energy - (state.electronic_energy + integrals.nuclear)).abs() < 1e-9,
        "the determinant's energy"
    );
    assert!(size > 1e-3, "no force");
    assert!(determinant < 1e-9, "{determinant:e}");
}

/// With the spin-orbit coupling zeroed, the exact state of the supercell's spinor model has the
/// energy and the force of the exact state of the restricted model of the chain without the term
/// (the correlated response, the spinor two-body density as spin-free forms).
#[test]
fn the_exact_state_of_the_spinor_model_without_coupling_has_the_restricted_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut zeroed = setup(&ctx, 1);
    for coupling in zeroed.spin_orbit_couplings.values_mut() {
        coupling.values.iter_mut().for_each(|v| *v = 0.);
    }
    let (_, spinor_integrals, spinor_state) = ghf_per_cell(&ctx, zeroed, [1, 1, 1]);
    let (e_spinor, f_spinor) = exact_force(&spinor_integrals, &spinor_state);
    let scalar = cells_of(&ctx, "lda-fr", false, &hydrogen_chloride_cell(), 1, [0.; 3]);
    let scalar =
        MolecularIntegrals::paw_supercell(&ctx, Arc::new(scalar), [1, 1, 1], None).unwrap();
    let n = scalar.neutral_electrons();
    let restricted = scalar
        .mean_field("rhf", [n / 2, n / 2], &options())
        .unwrap();
    assert!(restricted.converged);
    let (e_restricted, f_restricted) = exact_force(&scalar, &restricted);
    let (energy, force) = (
        (e_spinor - e_restricted).abs(),
        largest_gap(&f_spinor, &f_restricted),
    );
    eprintln!(
        "HCl chain at Gamma, exact states, coupling zeroed: energy {energy:.2e} Ha, force \
         {force:.2e} Ha/Bohr (dE/dx of Cl {:.6e})",
        f_restricted[0]
    );
    assert!(f_restricted[0].abs() > 1e-3, "no force");
    assert!(energy < 1e-9, "{energy:e}");
    assert!(force < 1e-8, "{force:e}");
}

/// The generalized Hartree-Fock bands of the `(2, 1, 1)` chain unfolded onto the primitive cell:
/// at the mesh points they are the supercell's own levels (the Born-von Karman identity, `2n`
/// spinor bands per point), Kramers pairs at both points (each is time-reversal invariant), and
/// each band's weights on the primitive orbitals (summed over its spin components) add to one.
#[test]
fn the_unfolded_spinor_bands_are_the_supercells_levels_in_kramers_pairs() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [2, 1, 1]);
    let supercell = integrals.supercell.clone().unwrap();
    let points = supercell.kpoints();
    let bands =
        mandacaru_molecular::periodic::mean_field_bands(&integrals, &state, &points).unwrap();
    let np = bands.n_primitive;
    assert_eq!((bands.spins, bands.bands), (1, 2 * np));
    let mut unfolded = bands.eigenvalues.clone();
    unfolded.sort_by(f64::total_cmp);
    let mut direct = state.energies[0].clone();
    direct.sort_by(f64::total_cmp);
    assert_eq!(unfolded.len(), direct.len());
    let identity = largest_gap(&unfolded, &direct);
    let pairs = bands
        .eigenvalues
        .chunks(2 * np)
        .flat_map(|levels| levels.chunks(2).map(|pair| (pair[1] - pair[0]).abs()))
        .fold(0f64, f64::max);
    let split = bands
        .eigenvalues
        .chunks(2 * np)
        .flat_map(|levels| levels.windows(2).skip(1).step_by(2).map(|w| w[1] - w[0]))
        .fold(f64::INFINITY, f64::min);
    let weight = bands
        .weights
        .chunks(np)
        .map(|chunk| (chunk.iter().sum::<f64>() - 1.).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "HCl chain (2,1,1), unfolded GHF bands: against the supercell levels {identity:.2e} Ha, \
         within a Kramers pair {pairs:.2e} Ha, between pairs at least {split:.2e} Ha, weights \
         {weight:.2e}"
    );
    assert!(identity < 1e-8, "{identity:e}");
    assert!(pairs < 1e-8, "{pairs:e}");
    assert!(weight < 1e-10, "{weight:e}");
}

/// The exact state of `state`'s full model at Gamma and its Lehmann spectral function.
fn exact_spectral(
    integrals: &MolecularIntegrals,
    state: &mandacaru_molecular::MeanField,
) -> mandacaru_molecular::periodic::BlochSpectral {
    let model = state.model(integrals).unwrap();
    let problem = model
        .problem(&integrals.context, "jordan_wigner", true, true, true)
        .unwrap();
    let (_, psi) = exact_ground(&problem);
    let basis = problem.register("spectral").unwrap();
    let occupation: Vec<(u64, C64)> = basis
        .indices
        .as_slice()
        .iter()
        .zip(&psi)
        .filter(|(_, c)| c.norm_sqr() > 0.)
        .map(|(&ket, &c)| (problem.encoding.decode(ket), c))
        .collect();
    mandacaru_molecular::periodic::bloch_spectral(
        &integrals.context,
        integrals,
        state,
        &model,
        &occupation,
        &[[0.; 3]],
        200,
    )
    .unwrap()
}

/// The Lehmann spectral function of the spinor model's exact state at Gamma: with the coupling
/// zeroed it is the restricted model's of the chain without the term (same broadened trace, same
/// gap); with the coupling on, every orbital and spin carries unit weight (the sum rule) and the
/// two spins are the same function (Kramers: the state is time-reversal invariant at a
/// time-reversal invariant point).
#[test]
fn the_spectral_function_of_the_spinor_model_has_its_collinear_twin_and_kramers_symmetry() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut zeroed = setup(&ctx, 1);
    for coupling in zeroed.spin_orbit_couplings.values_mut() {
        coupling.values.iter_mut().for_each(|v| *v = 0.);
    }
    let (_, spinor_integrals, spinor_state) = ghf_per_cell(&ctx, zeroed, [1, 1, 1]);
    let spinor = exact_spectral(&spinor_integrals, &spinor_state);
    let scalar = cells_of(&ctx, "lda-fr", false, &hydrogen_chloride_cell(), 1, [0.; 3]);
    let scalar =
        MolecularIntegrals::paw_supercell(&ctx, Arc::new(scalar), [1, 1, 1], None).unwrap();
    let n = scalar.neutral_electrons();
    let restricted = scalar
        .mean_field("rhf", [n / 2, n / 2], &options())
        .unwrap();
    let collinear = exact_spectral(&scalar, &restricted);
    let eta = 0.02;
    let axis = collinear.default_axis(eta, 801).unwrap();
    let (a, b) = (
        spinor.broadened(&axis, eta).unwrap(),
        collinear.broadened(&axis, eta).unwrap(),
    );
    let peak = b.iter().fold(0f64, |m, v| m.max(v.abs()));
    let trace = largest_gap(&a, &b) / peak;
    let gap = (spinor.gap(1e-8) - collinear.gap(1e-8)).abs();
    // The coupling on.
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    let on = exact_spectral(&integrals, &state);
    let (_, _, totals) = on.summary();
    let sum_rule = totals.iter().map(|t| (t - 1.).abs()).fold(0f64, f64::max);
    // Each orbital's spectral function of either spin, broadened on a common axis (the strongest
    // pole alone is not a function: Kramers-degenerate N +- 1 levels share their weight).
    let axis = on.default_axis(eta, 801).unwrap();
    let parts = &on.parts;
    let function = |o: usize, s: usize| {
        mandacaru_molecular::spectral::lorentzian(
            &[&parts.addition[o][s], &parts.removal[o][s]],
            &axis,
            eta,
        )
        .unwrap()
    };
    let kramers = (0..parts.addition.len())
        .map(|o| {
            let (up, down) = (function(o, 0), function(o, 1));
            let peak = up.iter().fold(0f64, |m, v| m.max(v.abs()));
            largest_gap(&up, &down) / peak
        })
        .fold(0f64, f64::max);
    eprintln!(
        "HCl chain at Gamma, spectral function: coupling zeroed, trace against the restricted \
         {trace:.2e} (relative), gap {gap:.2e} Ha (restricted gap {:.6} Ha); coupling on, sum \
         rule {sum_rule:.2e}, up against down {kramers:.2e}",
        collinear.gap(1e-8)
    );
    assert!(trace < 1e-8, "{trace:e}");
    assert!(gap < 1e-9, "{gap:e}");
    assert!(sum_rule < 1e-10, "{sum_rule:e}");
    assert!(kramers < 1e-8, "{kramers:e}");
}

/// The k-space model of the spin-orbit chain on the `(2, 1, 1)` mesh: its one-body operator
/// conserves crystal momentum (spin-orbit coupling conserves it, not the spin: one label per
/// spinor).
#[test]
fn the_k_space_spinor_model_conserves_momentum_on_a_two_cell_mesh() {
    use mandacaru_molecular::double_factorized::Representation;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [2, 1, 1]);
    let (model, momentum) = state
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let n = 2 * model.m;
    assert!(model.spinor && momentum.orbital_k.len() == n);
    let one = model.one.as_slice();
    let crossing = (0..n * n)
        .filter(|k| momentum.orbital_k[k / n] != momentum.orbital_k[k % n])
        .map(|k| one[k].norm())
        .fold(0f64, f64::max);
    eprintln!("HCl chain, k-space spinor model: (2,1,1) one-body across momenta {crossing:.2e} Ha");
    assert!(crossing < 1e-10, "{crossing:e}");
}

/// At Gamma the exact state's energy and force through the k-space model of the spin-orbit chain
/// (whose spinors mix each Kramers pair of the reference's, the densities turned back to the
/// reference's spinors) are the real-space ones.
#[test]
fn the_k_space_spinor_model_keeps_the_energy_and_the_force_at_gamma() {
    use mandacaru_molecular::double_factorized::Representation;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, gamma, reference_state) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    let (real_energy, real_force) = exact_force(&gamma, &reference_state);
    let (bloch, _) = reference_state
        .bloch_model(&gamma, None, Representation::Dense)
        .unwrap();
    let bloch_problem = bloch
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let (bloch_energy, psi) = exact_ground(&bloch_problem);
    let bloch_force = mandacaru_quantum::response::gradient(
        &gamma,
        &reference_state,
        &bloch,
        &bloch_problem,
        &psi,
        &mandacaru_quantum::response::Options::default(),
    )
    .unwrap()
    .gradient
    .as_slice()
    .to_vec();
    let (energy, force) = (
        (real_energy - bloch_energy).abs(),
        largest_gap(&real_force, &bloch_force),
    );
    eprintln!(
        "HCl chain, k-space spinor model, Gamma exact state, k-space against real space: energy \
         {energy:.2e} Ha, force {force:.2e} Ha/Bohr"
    );
    assert!(energy < 1e-9, "{energy:e}");
    assert!(force < 1e-8, "{force:e}");
}

/// With spin-orbit coupling zeroed, the spinor `k-space` active space matches the collinear
/// `k-space` active space: orbital count, frozen core constant, momentum labels, and exact
/// active-space ground-state energy.
#[test]
fn zero_soc_spinor_k_space_active_space_matches_collinear() {
    use mandacaru_molecular::double_factorized::Representation;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut zeroed = setup(&ctx, 1);
    for coupling in zeroed.spin_orbit_couplings.values_mut() {
        coupling.values.iter_mut().for_each(|v| *v = 0.);
    }
    let (_, spinor_integrals, spinor_state) = ghf_per_cell(&ctx, zeroed, [1, 1, 1]);
    let scalar = cells_of(&ctx, "lda-fr", false, &hydrogen_chloride_cell(), 1, [0.; 3]);
    let scalar =
        MolecularIntegrals::paw_supercell(&ctx, Arc::new(scalar), [1, 1, 1], None).unwrap();
    let n = scalar.neutral_electrons();
    let restricted = scalar
        .mean_field("rhf", [n / 2, n / 2], &options())
        .unwrap();
    assert!(restricted.converged);

    // ClH at Gamma: 5 spatial orbitals (4 occupied, 1 virtual). Freeze the lowest 1 (Cl 3s),
    // keeping 4 active orbitals (3 occupied, 1 virtual): no degenerate group is split.
    let spec = r#"{"frozen":[0],"orbitals":4}"#;
    let (sp_model, sp_mom) = spinor_state
        .bloch_model(&spinor_integrals, Some(spec), Representation::Dense)
        .unwrap();
    let (col_model, col_mom) = restricted
        .bloch_model(&scalar, Some(spec), Representation::Dense)
        .unwrap();

    assert!(sp_model.spinor);
    assert_eq!(sp_model.m, col_model.m);
    assert_eq!(sp_model.particles, col_model.particles);
    assert_eq!(sp_mom.mesh, col_mom.mesh);
    assert_eq!(sp_mom.orbital_k.len(), 2 * col_mom.orbital_k.len());
    for (p, &k) in col_mom.orbital_k.iter().enumerate() {
        assert_eq!(sp_mom.orbital_k[p], k);
        assert_eq!(sp_mom.orbital_k[sp_model.m + p], k);
    }
    let core_gap = (sp_model.constant - col_model.constant).abs();
    let sp_prob = sp_model
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let col_prob = col_model
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let (e_sp, _) = exact_ground(&sp_prob);
    let (e_col, _) = exact_ground(&col_prob);
    let energy_gap = (e_sp - e_col).abs();
    eprintln!(
        "HCl Gamma zero-SOC k-space active space vs collinear: core {core_gap:.2e} Ha, \
         exact energy {energy_gap:.2e} Ha (m = {})",
        sp_model.m
    );
    assert!(core_gap < 1e-10, "core energy mismatch: {core_gap:e}");
    assert!(energy_gap < 1e-9, "active energy mismatch: {energy_gap:e}");
}

/// Live-SOC (`lda-fr`) spinor `k-space` active space on a `(2, 1, 1)` mesh preserves crystal
/// momentum conservation on both one-body (`k1 == k2`) and two-body (`k1 + k2 == k3 + k4 mod mesh`)
/// integrals, preserves Kramers pairing, and matches the real-space spinor active-space energy.
#[test]
fn live_soc_spinor_k_space_active_space_conserves_momentum_and_kramers() {
    use mandacaru_molecular::double_factorized::Representation;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [2, 1, 1]);
    // 2 cells x 5 primitive orbitals = 10 Kramers pairs (8 occupied, 2 virtual).
    // Freeze the 6 lowest Kramers pairs (Cl 3s + lower p) and keep 4 active pairs (2 occupied, 2 virtual).
    let spec = r#"{"frozen":[0,1,2,3,4,5],"orbitals":4}"#;
    let (model, momentum) = state
        .bloch_model(&integrals, Some(spec), Representation::Dense)
        .unwrap();
    let na = model.m;
    let n = 2 * na;
    assert!(model.spinor && na == 4 && momentum.orbital_k.len() == n);
    assert_eq!(model.frozen_indices.len(), 12);
    assert_eq!(model.orbital_indices.len(), 8);

    // Check one-body momentum conservation: h_{pq} = 0 unless k_p == k_q.
    let one = model.one.as_slice();
    let one_leak = (0..n)
        .flat_map(|p| (0..n).map(move |q| (p, q)))
        .filter(|&(p, q)| momentum.orbital_k[p] != momentum.orbital_k[q])
        .map(|(p, q)| one[p * n + q].norm())
        .fold(0f64, f64::max);

    // Check two-body momentum conservation: <pq|rs> = 0 unless k_p + k_q == k_r + k_s (mod mesh).
    let two = model.two_body("momentum check").unwrap();
    let mesh = momentum.mesh;
    let k_add = |a: [i64; 3], b: [i64; 3]| -> [i64; 3] {
        std::array::from_fn(|d| (a[d] + b[d]).rem_euclid(mesh[d] as i64))
    };
    let mut two_leak = 0f64;
    for p in 0..n {
        for q in 0..n {
            let lhs = k_add(momentum.orbital_k[p], momentum.orbital_k[q]);
            for r in 0..n {
                for s in 0..n {
                    let rhs = k_add(momentum.orbital_k[r], momentum.orbital_k[s]);
                    if lhs != rhs {
                        two_leak = two_leak.max(two.get(p, q, r, s).norm());
                    }
                }
            }
        }
    }

    // Kramers pairing: on a (2,1,1) mesh every k-point is a TRIM, so each pair (p, na + p) shares k.
    for p in 0..na {
        assert_eq!(momentum.orbital_k[p], momentum.orbital_k[na + p]);
    }

    // Active-space exact ground energy matches real-space spinor active model.
    let real_model = state.active_model(&integrals, spec).unwrap();
    let k_prob = model
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let r_prob = real_model
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let (e_k, _) = exact_ground(&k_prob);
    let (e_r, _) = exact_ground(&r_prob);
    let energy_gap = (e_k - e_r).abs();
    eprintln!(
        "HCl (2,1,1) live-SOC k-space active space: 1-body leak {one_leak:.2e} Ha, \
         2-body leak {two_leak:.2e} Ha, vs real-space active energy {energy_gap:.2e} Ha"
    );
    assert!(one_leak < 1e-10, "1-body momentum leak: {one_leak:e}");
    assert!(two_leak < 1e-10, "2-body momentum leak: {two_leak:e}");
    assert!(
        energy_gap < 1e-9,
        "k-space vs real-space active energy: {energy_gap:e}"
    );
}

/// Double-factorized spinor `k-space` models (zero truncation and finite truncation) match the
/// dense spinor `k-space` energy within the truncation bound.
#[test]
fn double_factorized_spinor_k_space_matches_dense_within_truncation() {
    use mandacaru_molecular::double_factorized::Representation;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [1, 1, 1]);
    let spec = r#"{"frozen":[0,1],"orbitals":3}"#;

    let (dense, mom_dense) = state
        .bloch_model(&integrals, Some(spec), Representation::Dense)
        .unwrap();
    let (df_exact, mom_df0) = state
        .bloch_model(
            &integrals,
            Some(spec),
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    let truncation = 1e-3;
    let (df_cut, mom_cut) = state
        .bloch_model(
            &integrals,
            Some(spec),
            Representation::DoubleFactorized { truncation },
        )
        .unwrap();

    assert_eq!(mom_dense.orbital_k, mom_df0.orbital_k);
    assert_eq!(mom_dense.orbital_k, mom_cut.orbital_k);
    let sf_cut = df_cut.spinor_factorized.as_ref().unwrap();
    assert!(sf_cut.error_bound <= truncation + 1e-12);

    let p_dense = dense
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let p_df0 = df_exact
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let p_cut = df_cut
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let (e_dense, _) = exact_ground(&p_dense);
    let (e_df0, _) = exact_ground(&p_df0);
    let (e_cut, _) = exact_ground(&p_cut);
    let gap0 = (e_df0 - e_dense).abs();
    let gap_cut = (e_cut - e_dense).abs();
    eprintln!(
        "HCl Gamma spinor k-space DF vs dense: tau=0 gap {gap0:.2e} Ha; \
         tau={truncation:.1e} Ha gap {gap_cut:.2e} Ha (bound {:.2e} Ha, kept {}/{})",
        sf_cut.error_bound, sf_cut.kept, sf_cut.eigenpairs
    );
    assert!(gap0 < 1e-9, "tau=0 DF mismatch: {gap0:e}");
    assert!(
        gap_cut <= sf_cut.error_bound + 1e-9,
        "truncated DF mismatch {gap_cut:e} exceeds bound {:e}",
        sf_cut.error_bound
    );
}

/// Live spin-orbit coupling: the analytic stress component `(a, b)` of the generalized
/// Hartree-Fock state and of its exact ground state matches the central finite difference of the
/// energy under that strain (gate 1e-6 Ha), and the exact stress carries the exact energy.
fn spinor_stress_against_finite_difference(a: usize, b: usize) {
    use mandacaru_quantum::response;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = hydrogen_chloride_cell();
    let mesh = [1, 1, 1];

    let s_live = setup(&ctx, 1);
    let (_, ints_live, ghf_live) = ghf_per_cell(&ctx, s_live, mesh);
    let ghf_stress = ints_live.stress(&ghf_live).unwrap();
    let model_live = ghf_live.model(&ints_live).unwrap();
    let prob_live = model_live
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let (e_exact_live, state_live) = exact_ground(&prob_live);
    let exact_stress = response::stress(
        &ints_live,
        &ghf_live,
        &model_live,
        &prob_live,
        &state_live,
        &response::Options::default(),
    )
    .unwrap();
    assert!((exact_stress.energy - e_exact_live).abs() < 1e-10);

    let base_spacing = (0..3)
        .map(|a| base.lattice.column(a).norm() / base.shape[a] as f64)
        .fold(0f64, f64::max);
    let h = 1e-4;
    let eval_strained = |a: usize, b: usize, delta: f64| -> (f64, f64) {
        let mut strain = nalgebra::Matrix3::<f64>::identity();
        strain[(a, b)] += delta;
        let strained = paw_supercell_support::Primitive {
            lattice: strain * base.lattice,
            shape: base.shape,
            atoms: base.atoms.clone(),
        };
        let s = paw_supercell_support::cells_with_pins(
            &ctx,
            "lda-fr",
            true,
            &strained,
            1,
            [0.; 3],
            "SZ",
            base_spacing,
        );
        let (e_ghf, ints, ghf) = ghf_per_cell(&ctx, s, mesh);
        let m = ghf.model(&ints).unwrap();
        let p = m.problem(&ctx, "jordan_wigner", true, true, true).unwrap();
        let (e_ex, _) = exact_ground(&p);
        (e_ghf, e_ex)
    };
    let (gp, ep) = eval_strained(a, b, h);
    let (gm, em) = eval_strained(a, b, -h);
    let fd_ghf = (gp - gm) / (2. * h);
    let fd_ex = (ep - em) / (2. * h);
    let (miss_ghf, miss_ex) = (
        (ghf_stress.gradient[a][b] - fd_ghf).abs(),
        (exact_stress.gradient[a][b] - fd_ex).abs(),
    );
    println!(
        "HCl spin-orbit stress ({a},{b}): GHF analytic {:+.9} finite difference {fd_ghf:+.9} miss {miss_ghf:.2e}; exact analytic {:+.9} finite difference {fd_ex:+.9} miss {miss_ex:.2e}",
        ghf_stress.gradient[a][b], exact_stress.gradient[a][b]
    );
    assert!(
        miss_ghf < 1e-6,
        "spinor GHF ({a},{b}) analytic {:.9} vs FD {:.9}",
        ghf_stress.gradient[a][b],
        fd_ghf
    );
    assert!(
        miss_ex < 1e-6,
        "spinor exact ({a},{b}) analytic {:.9} vs FD {:.9}",
        exact_stress.gradient[a][b],
        fd_ex
    );
}

#[test]
fn the_analytic_stress_of_a_spinor_paw_supercell_matches_fd_for_a_normal_strain() {
    spinor_stress_against_finite_difference(0, 0);
}

#[test]
fn the_analytic_stress_of_a_spinor_paw_supercell_matches_fd_for_a_shear_strain() {
    spinor_stress_against_finite_difference(0, 1);
}

/// The HCl supercell with its spin-orbit coupling set to zero and the generalized Hartree-Fock
/// state on it, and the same cell on the scalar `lda-fr` dataset with its restricted state.
fn zero_coupling_and_scalar_states(
    ctx: &Context,
) -> (
    MolecularIntegrals,
    mandacaru_molecular::MeanField,
    MolecularIntegrals,
    mandacaru_molecular::MeanField,
) {
    let base = hydrogen_chloride_cell();
    let mesh = [1, 1, 1];
    let mut s_zero = paw_supercell_support::cells_of(ctx, "lda-fr", true, &base, 1, [0.; 3]);
    for coupling in s_zero.spin_orbit_couplings.values_mut() {
        coupling.values.iter_mut().for_each(|v| *v = 0.);
    }
    let s_scalar = paw_supercell_support::cells_of(ctx, "lda-fr", false, &base, 1, [0.; 3]);
    let (_, ints_z, ghf_z) = ghf_per_cell(ctx, s_zero, mesh);
    let ints_s = MolecularIntegrals::paw_supercell(ctx, Arc::new(s_scalar), mesh, None).unwrap();
    let n = ints_s.neutral_electrons();
    let rhf_s = ints_s
        .mean_field("rhf", [n / 2, n / 2], &options())
        .unwrap();
    (ints_z, ghf_z, ints_s, rhf_s)
}

/// Zero-SOC parity of the mean-field stress: the spinor generalized Hartree-Fock stress with the
/// coupling set to zero is the scalar restricted one (gate 1e-10).
#[test]
fn the_mean_field_stress_of_a_spinor_paw_supercell_with_zero_coupling_is_the_scalar_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (ints_z, ghf_z, ints_s, rhf_s) = zero_coupling_and_scalar_states(&ctx);
    let st_z = ints_z.stress(&ghf_z).unwrap();
    let st_s = ints_s.stress(&rhf_s).unwrap();
    let mut worst_mean_field = 0f64;
    for a in 0..3 {
        for b in 0..3 {
            let diff = (st_z.gradient[a][b] - st_s.gradient[a][b]).abs();
            worst_mean_field = worst_mean_field.max(diff);
            assert!(
                diff < 1e-10,
                "zero-SOC GHF vs RHF stress ({a},{b}) diff {diff:e}"
            );
        }
    }
    println!(
        "HCl zero coupling against scalar: worst GHF-RHF stress gap {worst_mean_field:.2e} (gate 1e-10)"
    );
}

/// Zero-SOC parity of the exact stress: the exact-ground-state stress of the spinor model with the
/// coupling set to zero is the scalar one (gate 1e-10).
#[test]
fn the_exact_stress_of_a_spinor_paw_supercell_with_zero_coupling_is_the_scalar_one() {
    use mandacaru_quantum::response;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (ints_z, ghf_z, ints_s, rhf_s) = zero_coupling_and_scalar_states(&ctx);
    let m_z = ghf_z.model(&ints_z).unwrap();
    let m_s = rhf_s.model(&ints_s).unwrap();
    let p_z = m_z
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let p_s = m_s
        .problem(&ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let (_, state_z) = exact_ground(&p_z);
    let (_, state_s) = exact_ground(&p_s);
    let ex_z =
        response::stress(&ints_z, &ghf_z, &m_z, &p_z, &state_z, &Default::default()).unwrap();
    let ex_s =
        response::stress(&ints_s, &rhf_s, &m_s, &p_s, &state_s, &Default::default()).unwrap();
    let mut worst_exact = 0f64;
    for i in 0..6 {
        let diff = (ex_z.sigma[i] - ex_s.sigma[i]).abs();
        worst_exact = worst_exact.max(diff);
        assert!(
            diff < 1e-10,
            "zero-SOC exact stress Voigt[{i}] diff {diff:e}"
        );
    }
    println!(
        "HCl zero coupling against scalar: worst exact stress gap {worst_exact:.2e} (gate 1e-10)"
    );
}

#[test]
fn live_soc_spinor_k_space_mp2_conserves_momentum_and_kramers() {
    use mandacaru_molecular::double_factorized::Representation;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, integrals, state) = ghf_per_cell(&ctx, setup(&ctx, 1), [2, 1, 1]);
    let spec = r#"{"method":"mp2","frozen":[0,1,2,3,4,5],"orbitals":4}"#;
    let (model, momentum) = state
        .bloch_model(&integrals, Some(spec), Representation::Dense)
        .unwrap();
    let na = model.m;
    let n = 2 * na;
    assert!(model.spinor && na == 4 && momentum.orbital_k.len() == n);
    let rot = model.orbital_rotation.as_ref().unwrap();
    assert!(rot.correlation_energy < 0.);
    assert!(rot
        .occupations
        .iter()
        .all(|&occ| (-1e-12..=2. + 1e-12).contains(&occ)));
    let one = model.one.as_slice();
    let one_leak = (0..n)
        .flat_map(|p| (0..n).map(move |q| (p, q)))
        .filter(|&(p, q)| momentum.orbital_k[p] != momentum.orbital_k[q])
        .map(|(p, q)| one[p * n + q].norm())
        .fold(0f64, f64::max);
    assert!(one_leak < 1e-12, "one-body momentum leak: {one_leak:e}");
    let two_leak = (0..n)
        .flat_map(|p| {
            (0..n).flat_map(move |q| (0..n).flat_map(move |r| (0..n).map(move |s| (p, q, r, s))))
        })
        .filter(|&(p, q, r, s)| {
            !(0..3).all(|a| {
                let m = momentum.mesh[a] as i64;
                (momentum.orbital_k[p][a] + momentum.orbital_k[q][a]
                    - momentum.orbital_k[r][a]
                    - momentum.orbital_k[s][a])
                    .rem_euclid(m)
                    == 0
            })
        })
        .map(|(p, q, r, s)| model.two.get(p, q, r, s).norm())
        .fold(0f64, f64::max);
    assert!(two_leak < 1e-12, "two-body momentum leak: {two_leak:e}");
}

#[test]
fn spinor_kohn_sham_supercell_reference_force_and_model() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = Arc::new(setup(&ctx, 1));
    let mesh = [1, 1, 1];
    let integrals = MolecularIntegrals::paw_supercell(&ctx, setup.clone(), mesh, None).unwrap();
    let n = integrals.neutral_electrons();
    let opts = ScfOptions {
        tolerance: 1e-11,
        ..options()
    };
    let ks = integrals.spinor_kohn_sham("lda", n, &opts).unwrap();
    assert!(ks.converged);
    assert_eq!(ks.functional.as_deref(), Some("lda"));

    let analytic = integrals.gradient(&ks).unwrap();
    let h = 2e-3;
    let inverse = setup.lattice.try_inverse().unwrap();
    let base_frac = setup.fractional().unwrap();
    let energy_at = |axis: usize, delta: f64| -> f64 {
        let mut shift = [0.; 3];
        shift[axis] = delta;
        let dfrac = inverse * nalgebra::Vector3::from(shift);
        let mut moved_frac = base_frac.clone();
        for a in 0..3 {
            moved_frac[0][a] += dfrac[a];
        }
        let moved_setup = setup.with_positions(&ctx, &moved_frac).unwrap();
        let moved_ints =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(moved_setup), mesh, None).unwrap();
        let moved_ks = moved_ints.spinor_kohn_sham("lda", n, &opts).unwrap();
        moved_ks.electronic_energy + moved_ints.nuclear
    };
    for axis in 0..3 {
        let fd = (energy_at(axis, h) - energy_at(axis, -h)) / (2. * h);
        let diff = (analytic.total.as_slice()[axis] - fd).abs();
        assert!(
            diff < 1e-6,
            "spinor KS supercell force axis {axis}: analytic {:.9} vs FD {:.9} (diff {diff:e})",
            analytic.total.as_slice()[axis],
            fd
        );
    }

    let model = ks.model(&integrals).unwrap();
    assert!(model.spinor);
    assert_eq!(model.m, integrals.m());
    assert!(model.constant.is_finite());
}
