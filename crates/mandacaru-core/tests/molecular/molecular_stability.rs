//! Stability following of the Hartree-Fock SCF (`molecular::scf`): a converged RHF, UHF or GHF
//! determinant is never a saddle of its own surface. Molecular PAW-LCAO `lda-sr` SZ in a cubic
//! box of 8 A (grid_spacing 0.25 A, 32 nodes per axis), raw projectors, Cholesky 1e-10; energies
//! electronic, in Hartree; bond lengths in Bohr. Needs `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support;

use mandacaru_math::{davidson::lowest_root, Context};
use mandacaru_molecular::{scf::STABILITY_TOLERANCE, MeanField, MolecularIntegrals, ScfOptions};
use nalgebra::Matrix3;
use paw_supercell_support::{cells_with_basis, molecular_integrals, molecule_in_a_box, Primitive};

/// The molecular PAW-LCAO Hamiltonian of an isolated `symbol` atom in the cubic box with `size`
/// basis (`"SZ"`, `"DZP"`, etc.).
/// The box is `side` Bohr with `nodes` grid nodes per axis.
fn isolated_atom_in_box(
    ctx: &Context,
    symbol: &'static str,
    basis_size: &'static str,
    side: f64,
    nodes: usize,
) -> MolecularIntegrals {
    let cell = Primitive {
        lattice: Matrix3::from_diagonal_element(side),
        shape: [nodes; 3],
        atoms: vec![(symbol, [0.5; 3])],
    };
    let setup = cells_with_basis(ctx, "lda-sr", false, &cell, 1, [0.; 3], basis_size);
    molecular_integrals(ctx, &setup)
}

/// The 8 A box in Bohr and its grid.
const SIDE: f64 = 8. / 0.529_177_210_903;
const NODES: usize = 32;

/// The molecular PAW-LCAO Hamiltonian of the diatomic `a b` at `bond` Bohr along z.
fn diatomic(ctx: &Context, a: &'static str, b: &'static str, bond: f64) -> MolecularIntegrals {
    let setup = molecule_in_a_box(
        ctx,
        &[(a, [0., 0., -bond / 2.]), (b, [0., 0., bond / 2.])],
        SIDE,
        NODES,
    );
    molecular_integrals(ctx, &setup)
}

/// The lowest root of `state`'s orbital Hessian, dense and by seeded Davidson.
fn roots(integrals: &MolecularIntegrals, state: &MeanField) -> (f64, f64) {
    let hessian = integrals.orbital_hessian(state).unwrap().unwrap();
    let dense = lowest_root(&hessian, usize::MAX, 1e-7).unwrap().unwrap();
    let davidson = lowest_root(&hessian, 0, 1e-7).unwrap().unwrap();
    assert!(dense.dense && !davidson.dense && davidson.converged);
    (dense.value, davidson.value)
}

/// The energy's curvature along the lowest unit mode of `state`, by central differences of the
/// Hartree-Fock energy of the rotated densities (step 2e-3 rad), over the root: 4 for RHF and 2
/// for UHF (`OrbitalHessian`).
fn curvature_over_root(integrals: &MolecularIntegrals, state: &MeanField) -> f64 {
    let hessian = integrals.orbital_hessian(state).unwrap().unwrap();
    let root = lowest_root(&hessian, usize::MAX, 1e-7).unwrap().unwrap();
    let step = 2e-3;
    let energy = |angle: f64| {
        let d = hessian.rotated_densities(&root.vector, angle).unwrap();
        integrals.hartree_fock_energy(state.method, &d).unwrap()
    };
    (energy(step) - 2. * energy(0.) + energy(-step)) / (step * step) / root.value
}

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        ..ScfOptions::default()
    }
}

/// A reviewed defect: at 3.4 Bohr the Davidson search from unit vectors
/// returned +9.2e-5 while the dense lowest root is -4.79e-2, and the saddle -26.3386383731 came
/// back converged. The lowest root is now found densely (and by seeded Davidson alike), so the
/// state is followed to the minimum below.
#[test]
fn stretched_nitrogen_is_not_returned_converged_on_a_saddle() {
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let integrals = diatomic(&ctx, "N", "N", 3.4);
    let n = integrals.neutral_electrons() / 2;
    let rhf = integrals.mean_field("rhf", [n, n], &options()).unwrap();
    let (dense, davidson) = roots(&integrals, &rhf);
    let ratio = curvature_over_root(&integrals, &rhf);
    println!(
        "N2 3.4: RHF {:.10} converged {}; lowest root dense {dense:.6e}, seeded Davidson {davidson:.6e}; curvature / root {ratio:.6}",
        rhf.electronic_energy, rhf.converged
    );
    assert!(
        rhf.converged
            && !integrals
                .orbital_hessian(&rhf)
                .unwrap()
                .unwrap()
                .is_complex()
    );
    assert!(dense >= -STABILITY_TOLERANCE, "{dense:e}");
    assert!((dense - davidson).abs() < 1e-6, "{dense:e} {davidson:e}");
    // The minimum's lowest root is a soft rotation of the pi shells (9.1e-5), so the quartic term
    // of the 2e-3 rad difference shows at 1e-3 of it (UHF pins the factor on a stiff mode).
    assert!((ratio - 4.).abs() < 1e-2, "{ratio}");
    // The saddle the unit-vector search accepted lies 5.4e-2 Ha above; the followed state is a
    // stable stationary point (the lowest root above) below it. No absolute pin of the minimum: it
    // follows the N and H datasets (the library of 2026-11-13 gives -26.3925378507, the one
    // regenerated on 2026-11-16 gives -26.3925337067, same root 9.088e-5), and a 4e-6 Ha shift
    // says nothing about the physics this test guards.
    assert!(
        rhf.electronic_energy < -26.3386383731 - 4e-2,
        "{:.10}",
        rhf.electronic_energy
    );
}

/// The singlet O2 cold-start UHF stopped 1.208e-4 Ha above the followed RHF, on the
/// saddle the RHF left. UHF is followed with the UHF Hessian under the same root rules; a UHF
/// state is never above the RHF one, and the UHF normalization (curvature = 2 root) is pinned.
#[test]
fn singlet_oxygen_uhf_is_followed_below_the_rhf() {
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let integrals = diatomic(&ctx, "O", "O", 2.28);
    let n = integrals.neutral_electrons() / 2;
    let rhf = integrals.mean_field("rhf", [n, n], &options()).unwrap();
    let uhf = integrals.mean_field("uhf", [n, n], &options()).unwrap();
    let (dense, davidson) = roots(&integrals, &uhf);
    let ratio = curvature_over_root(&integrals, &uhf);
    println!(
        "O2 2.28 singlet: RHF {:.10} ({}), UHF {:.10} ({}); UHF lowest root dense {dense:.6e}, Davidson {davidson:.6e}; curvature / root {ratio:.6}",
        rhf.electronic_energy, rhf.converged, uhf.electronic_energy, uhf.converged
    );
    assert!(
        rhf.converged
            && uhf.converged
            && !integrals
                .orbital_hessian(&uhf)
                .unwrap()
                .unwrap()
                .is_complex()
    );
    assert!(uhf.electronic_energy <= rhf.electronic_energy + 1e-8);
    assert!(dense >= -STABILITY_TOLERANCE && (dense - davidson).abs() < 1e-6);
    assert!((ratio - 2.).abs() < 1e-3, "{ratio}");
}

/// GHF of the triplet O2: the global spin rotations about x and y are exact zero modes of a
/// collinear determinant and are projected out (two of them; the rotation about z leaves it
/// unchanged), so the state is neither followed along them nor rejected; it is not above UHF.
#[test]
fn triplet_oxygen_ghf_projects_its_spin_rotations() {
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let integrals = diatomic(&ctx, "O", "O", 2.28);
    let n = integrals.neutral_electrons() / 2;
    let uhf = integrals
        .mean_field("uhf", [n + 1, n - 1], &options())
        .unwrap();
    let ghf = integrals
        .mean_field("ghf", [n + 1, n - 1], &options())
        .unwrap();
    let hessian = integrals.orbital_hessian(&ghf).unwrap().unwrap();
    let root = integrals.stability(&ghf).unwrap().unwrap();
    println!(
        "O2 2.28 triplet: UHF {:.10} ({}), GHF {:.10} ({}); GHF zero modes {}, lowest root {root:.6e}",
        uhf.electronic_energy, uhf.converged, ghf.electronic_energy, ghf.converged, hessian.zero_modes()
    );
    assert!(uhf.converged && ghf.converged && hessian.is_complex());
    assert_eq!(hessian.zero_modes(), 2);
    assert!(root >= -STABILITY_TOLERANCE, "{root:e}");
    assert!(ghf.electronic_energy <= uhf.electronic_energy + 1e-8);
}

/// A channel without an occupied (or an empty) orbital has no rotation: the UHF H2+ ([1, 0]) has
/// one alpha rotation and an empty beta channel, which adds nothing and is not diagonalized; the
/// SZ hydrogen atom (one function) has no rotation at all.
#[test]
fn a_channel_without_occupied_orbitals_has_no_rotation() {
    use mandacaru_math::davidson::Symmetric;
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let ion = diatomic(&ctx, "H", "H", 2.0);
    let uhf = ion.mean_field("uhf", [1, 0], &options()).unwrap();
    let hessian = ion.orbital_hessian(&uhf).unwrap().unwrap();
    let root = ion.stability(&uhf).unwrap().unwrap();
    println!(
        "H2+ UHF {:.10} ({}); {} rotation(s), lowest root {root:.6e}",
        uhf.electronic_energy,
        uhf.converged,
        hessian.dimension()
    );
    assert!(uhf.converged && root >= -STABILITY_TOLERANCE);
    assert_eq!(hessian.dimension(), ion.m() - 1);
    let setup = molecule_in_a_box(&ctx, &[("H", [0., 0., 0.])], SIDE, NODES);
    let atom = molecular_integrals(&ctx, &setup);
    let state = atom.mean_field("uhf", [1, 0], &options()).unwrap();
    assert!(state.converged && atom.m() == 1);
    assert!(
        atom.orbital_hessian(&state).unwrap().is_none()
            && atom.stability(&state).unwrap().is_none()
    );
}

/// `continue_mean_field` follows the same state: the stable N2 minimum at 2.08 Bohr continued
/// onto the 2.6 Bohr Hamiltonian, where it is still a minimum, converges to the stable state a
/// cold start finds (same energy, lowest root of the orbital Hessian above the tolerance).
#[test]
fn a_converged_continued_state_is_the_cold_started_minimum() {
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let near = diatomic(&ctx, "N", "N", 2.08);
    let n = near.neutral_electrons() / 2;
    let start = near.mean_field("rhf", [n, n], &options()).unwrap();
    assert!(start.converged);

    let mid = diatomic(&ctx, "N", "N", 2.6);
    let followed = mid.continue_mean_field(&start, &options()).unwrap();
    let cold = mid.mean_field("rhf", [n, n], &options()).unwrap();
    let (root, _) = roots(&mid, &followed);
    println!(
        "N2 2.08 -> 2.6 continued: {:.10} converged {}, cold start {:.10}; lowest root {root:.6e}",
        followed.electronic_energy, followed.converged, cold.electronic_energy
    );
    assert!(followed.converged && cold.converged);
    assert!(root >= -STABILITY_TOLERANCE, "{root:e}");
    assert!(
        (followed.electronic_energy - cold.electronic_energy).abs() < 1e-8,
        "{:.10} against {:.10}",
        followed.electronic_energy,
        cold.electronic_energy
    );
}

/// Following through complex rotations, end to end: the stretched equilateral H3 (sides 3.0
/// Bohr, doublet `[2, 1]`) is spin-frustrated, so its collinear UHF minimum is a saddle of the
/// GHF surface; the GHF SCF follows it (the GHF Hessian's complex rotations, the restart and the
/// descent) to a noncollinear state below the UHF one, converged with no negative root.
#[test]
fn a_frustrated_triangle_is_followed_off_its_collinear_ghf_saddle() {
    use mandacaru_math::davidson::Symmetric;
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let side = 3.0;
    let radius = side / 3f64.sqrt();
    let atoms: Vec<(&'static str, [f64; 3])> = (0..3)
        .map(|i| {
            let angle = 2. * std::f64::consts::PI * i as f64 / 3.;
            ("H", [radius * angle.cos(), radius * angle.sin(), 0.])
        })
        .collect();
    let integrals = molecular_integrals(&ctx, &molecule_in_a_box(&ctx, &atoms, SIDE, NODES));
    let uhf = integrals.mean_field("uhf", [2, 1], &options()).unwrap();
    let ghf = integrals.mean_field("ghf", [2, 1], &options()).unwrap();
    let hessian = integrals.orbital_hessian(&ghf).unwrap().unwrap();
    let root = integrals.stability(&ghf).unwrap().unwrap();
    println!(
        "H3 equilateral {side} Bohr: UHF {:.10} ({}, {} iterations), GHF {:.10} ({}, {} iterations), GHF below UHF by {:.3e}; GHF rotations {}, zero modes {}, lowest root {root:.6e}",
        uhf.electronic_energy, uhf.converged, uhf.iterations.len(), ghf.electronic_energy, ghf.converged, ghf.iterations.len(),
        uhf.electronic_energy - ghf.electronic_energy, hessian.dimension(), hessian.zero_modes()
    );
    assert!(uhf.converged && ghf.converged && hessian.is_complex());
    assert!(root >= -STABILITY_TOLERANCE, "{root:e}");
    assert!(
        ghf.electronic_energy < uhf.electronic_energy - 1e-6,
        "the noncollinear state was not reached"
    );
}

/// Following above [`DENSE_HESSIAN_LIMIT`] rotations, end to end (the seeded Davidson root, not
/// the dense one): a stretched 4 x 3 x 2 lattice of hydrogen atoms (2.6 Bohr apart, 24 SZ
/// functions, UHF `[12, 12]`: 288 rotations, just above the dense limit of 256; the 4 x 4 x 2
/// lattice of 512 rotations took 140.6 s), whose spin-restricted solution is a saddle of the
/// UHF surface. UHF comes back converged below RHF with no negative root, and the Davidson root
/// of the result equals the dense one.
#[test]
fn a_stretched_hydrogen_lattice_is_followed_above_the_dense_limit() {
    use mandacaru_math::davidson::Symmetric;
    use mandacaru_molecular::scf::DENSE_HESSIAN_LIMIT;
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let spacing = 2.6;
    let mut atoms: Vec<(&'static str, [f64; 3])> = Vec::new();
    for i in 0..4 {
        for j in 0..3 {
            for k in 0..2 {
                atoms.push((
                    "H",
                    [
                        (i as f64 - 1.5) * spacing,
                        (j as f64 - 1.0) * spacing,
                        (k as f64 - 0.5) * spacing,
                    ],
                ));
            }
        }
    }
    // 27 nodes in the 8 A box (0.3 A: the coarse grid of a test that compares two routes of one
    // model; 32 nodes took 16 s).
    let integrals = molecular_integrals(&ctx, &molecule_in_a_box(&ctx, &atoms, SIDE, 27));
    let rhf = integrals.mean_field("rhf", [12, 12], &options()).unwrap();
    let uhf = integrals.mean_field("uhf", [12, 12], &options()).unwrap();
    let hessian = integrals.orbital_hessian(&uhf).unwrap().unwrap();
    let (dense, davidson) = roots(&integrals, &uhf);
    println!(
        "H24 lattice {spacing} Bohr: RHF {:.10} ({}), UHF {:.10} ({}, {} iterations), UHF below RHF by {:.3e}; {} rotations; lowest root dense {dense:.6e}, seeded Davidson {davidson:.6e}",
        rhf.electronic_energy, rhf.converged, uhf.electronic_energy, uhf.converged, uhf.iterations.len(),
        rhf.electronic_energy - uhf.electronic_energy, hessian.dimension()
    );
    assert!(hessian.dimension() > DENSE_HESSIAN_LIMIT);
    assert!(uhf.converged && dense >= -STABILITY_TOLERANCE, "{dense:e}");
    assert!((dense - davidson).abs() < 1e-6, "{dense:e} {davidson:e}");
    assert!(uhf.electronic_energy < rhf.electronic_energy - 1e-4);
}

fn check_open_shell_atoms(cases: &[(&'static str, &'static str, f64)]) {
    check_open_shell_atoms_in_box(cases, SIDE, NODES);
}

fn check_open_shell_atoms_in_box(
    cases: &[(&'static str, &'static str, f64)],
    side: f64,
    nodes: usize,
) {
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let opts = ScfOptions::default();
    let mut failures = Vec::new();
    for &(symbol, size, moment) in cases {
        let integrals = isolated_atom_in_box(&ctx, symbol, size, side, nodes);
        let particles = integrals
            .particles_from_moments(0, &[moment], None)
            .unwrap();
        let state = integrals.mean_field("uhf", particles, &opts).unwrap();
        let root = integrals.stability(&state).unwrap();
        if !state.converged || root.is_some_and(|r| r < -STABILITY_TOLERANCE) {
            let residual = state.iterations.last().map_or(f64::NAN, |i| i.residual);
            failures.push(format!(
                "{symbol} {size} M={moment}: converged={}, residual={residual:e}, lowest_root={root:?}",
                state.converged
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Wave E1 regression gate: representative open-shell isolated atoms across 2p (`C DZP`),
/// 3p on a centered `[27; 3]` grid (`Al pbe-sr DZP`, 0.3 A: was 33 nodes, 0.25 A, until the test
/// budget of 2026-12-09), 3d (`Ni SZ`), 4d (`Nb SZ`, `Ru SZ`) and 4f
/// (`Gd SZ`) shells converge under default UHF options to stable determinants (not trapped on DIIS excited
/// saddles or stalled in soft/quartic rotational valleys). One test per atom, so each runs inside
/// the per-test time limit. The 4f case, `Gd SZ`, runs in a 5 A box on 20 nodes (the same 0.25 A
/// spacing), so that the PAW pair terms of its f channels fit the limit (13.1 s measured in a
/// two-thread partition on 2026-12-09).
#[test]
fn open_shell_aluminium_converges_to_a_stable_uhf_state() {
    let ctx = Context::new(Some(2), 1800 << 20).unwrap();
    let opts = ScfOptions::default();
    let al_setup = cells_with_basis(
        &ctx,
        "pbe-sr",
        false,
        &Primitive {
            lattice: Matrix3::from_diagonal_element(SIDE),
            shape: [27; 3],
            atoms: vec![("Al", [13.0 / 27.0; 3])],
        },
        1,
        [0.; 3],
        "DZP",
    );
    let al = molecular_integrals(&ctx, &al_setup);
    let particles = al.particles_from_moments(0, &[1.0], None).unwrap();
    let al_state = al.mean_field("uhf", particles, &opts).unwrap();
    let al_root = al.stability(&al_state).unwrap();
    assert!(
        al_state.converged && al_root.is_some_and(|r| r >= -STABILITY_TOLERANCE),
        "Al pbe-sr DZP (27): converged={}, root={al_root:?}",
        al_state.converged
    );
}

#[test]
fn open_shell_nickel_converges_to_a_stable_uhf_state() {
    check_open_shell_atoms(&[("Ni", "SZ", 2.0)]);
}

#[test]
fn open_shell_niobium_converges_to_a_stable_uhf_state() {
    check_open_shell_atoms(&[("Nb", "SZ", 5.0)]);
}

#[test]
fn open_shell_ruthenium_converges_to_a_stable_uhf_state() {
    check_open_shell_atoms(&[("Ru", "SZ", 4.0)]);
}

#[test]
fn open_shell_gadolinium_converges_to_a_stable_uhf_state() {
    // A 5 A box on 20 nodes (the same 0.25 A spacing; 24 nodes in 6 A took 24 s).
    check_open_shell_atoms_in_box(&[("Gd", "SZ", 8.0)], 5. / 0.529_177_210_903, 20);
}

#[test]
fn open_shell_carbon_converges_to_a_stable_uhf_state() {
    check_open_shell_atoms(&[("C", "DZP", 2.0)]);
}
