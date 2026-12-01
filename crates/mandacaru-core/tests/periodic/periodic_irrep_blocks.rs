//! The Bloch Hamiltonian of a crystal diagonalized irrep by irrep at every `k`-point whose little
//! group is more than the identity (`irreps::IrrepProjectors`, scalar and spinor, collinear spin
//! channels one at a time).
//!
//! * `spinor_*`: what the blocking saves for a spin-orbit crystal, counted without an SCF
//!   (`sum n_i^3` of the block sizes against `n^3` of the whole solve), and which points fall back
//!   to the whole solve and why.
//! * `scalar_*`: blocked against whole (`Crystal::solve_unblocked`, the reference), on Si (Fd-3m,
//!   nonsymmorphic, Gamma, L and X on the 2^3 mesh) and on hcp Ne (P6_3/mmc, the 6_3 screw): the
//!   eigenvalues of the converged Hamiltonian, the SCF energy, the forces and the stress. Both
//!   solves use the direct eigensolver: the whole solve's default (Davidson, residual 1e-6) is
//!   not exact, and a block solve always is.
//! * the fallbacks say why: a general `k` (little group of the identity), a crystal without
//!   operations, a hybrid (scalar or spinor, whole at every `k`, never blocked); a Hamiltonian
//!   that couples the blocks is detected and recorded (`PointBlocking`), and a finished solve
//!   lists how each point was diagonalized (`PeriodicResult::irrep_blocking`). Not covered: an
//!   SCF whose own Hamiltonian couples the blocks, DFT+U and a meta-GGA, which the coupling gate
//!   protects but no test here shows blocked.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic periodic_irrep_blocks -- --nocapture --test-threads=1`.
use crate::periodic_reduced_mesh_support;

use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_periodic::{
    description::Operations,
    irreps::{
        crystal_hamiltonian_and_overlap, irrep_blocking, IrrepProjectors, KBlocking, PointBlocking,
        WholeReason, COUPLING_TOLERANCE,
    },
    response::Response,
    Crystal, Eigensolver, Options, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};
use periodic_reduced_mesh_support::{
    build, build_confined, build_with_setup, context, plaquette, silicon, tight, Cell, Points,
    ANTIFERROMAGNET,
};

/// The eigenvalues of a blocked and a whole solve of one Hamiltonian, Ha.
const EIGENVALUE_GATE: f64 = 1e-10;
/// The free energy of a blocked and a whole SCF, Ha.
const ENERGY_GATE: f64 = 1e-10;
/// The analytic force, Ha/Bohr.
const FORCE_GATE: f64 = 1e-9;
/// Every entry `dF/d eps_ab` of the stress, Ha.
const STRESS_GATE: f64 = 1e-9;

/// The reduced-mesh options of a blocked-against-whole gate: the direct eigensolver, so both
/// solves are exact.
fn direct() -> Options {
    Options {
        eigensolver: Eigensolver::Direct,
        ..tight()
    }
}

/// The size of every block: the dimension of an irrep's subspace of the basis, which holds
/// `dimension x multiplicity` states.
fn dimensions(projectors: &IrrepProjectors) -> Vec<usize> {
    projectors.blocks.iter().map(|b| b.q_low.ncols()).collect()
}

/// `sum n_i^3` of the blocks (what the block solves cost, up to a constant) and `n^3` of the
/// whole solve.
fn cubes(projectors: &IrrepProjectors) -> (usize, usize) {
    (
        dimensions(projectors).iter().map(|d| d.pow(3)).sum(),
        projectors.basis_dim.pow(3),
    )
}

/// The blocking of every point of `c`, printed point by point: the block sizes and the saving, or
/// the reason the point is solved whole. Returns the blocking.
fn describe(label: &str, c: &Crystal) -> Vec<KBlocking> {
    let (blocking, _held) = irrep_blocking(c).expect("the blocking of the crystal");
    let (mut blocked, mut sum, mut whole) = (0, 0, 0);
    for (point, how) in c.points.iter().zip(&blocking) {
        let k = point.fractional;
        match how {
            KBlocking::Blocked(projectors) => {
                let (small, large) = cubes(projectors);
                blocked += 1;
                sum += small;
                whole += large;
                println!(
                    "  [{label}] k = ({:+.3}, {:+.3}, {:+.3}): n {}, {} blocks {:?}, sum n_i^3 {small} \
                     of n^3 {large} ({:.1}x less)",
                    k[0],
                    k[1],
                    k[2],
                    projectors.basis_dim,
                    projectors.blocks.len(),
                    dimensions(projectors),
                    large as f64 / small as f64
                );
            }
            KBlocking::Whole(reason) => println!(
                "  [{label}] k = ({:+.3}, {:+.3}, {:+.3}): whole, {reason}",
                k[0], k[1], k[2]
            ),
        }
    }
    println!(
        "  [{label}] {blocked} of {} points blocked; over them sum n_i^3 {sum} of n^3 {whole}",
        c.points.len()
    );
    blocking
}

/// The eigenvalues of the Hamiltonian of the converged `result` at every blocked point, solved by
/// blocks and whole (`eigen` of the Lowdin-transformed matrix): the worst difference and the
/// largest part of `H` between blocks. Needs one blocked point at least.
fn solve_blocked_and_whole(
    c: &Crystal,
    result: &PeriodicResult,
    blocking: &[KBlocking],
) -> (f64, f64) {
    let (mut worst, mut coupling, mut points) = (0f64, 0f64, 0);
    for (index, (point, how)) in c.points.iter().zip(blocking).enumerate() {
        let Some(projectors) = how.projectors() else {
            continue;
        };
        points += 1;
        for spin in 0..c.spins {
            let (h, _) = crystal_hamiltonian_and_overlap(c, result, point, spin).unwrap();
            let blocked = projectors.solve_hamiltonian(&h).unwrap();
            let ortho = point.lowdin.adjoint() * &h * &point.lowdin;
            let ortho = (&ortho + ortho.adjoint()) * C64::new(0.5, 0.);
            let (whole, _) = eigen(ortho).unwrap();
            let miss = blocked
                .eigenvalues
                .iter()
                .zip(&whole)
                .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
            println!(
                "    k point {index} spin {spin}: eigenvalues blocked vs whole {miss:.2e} Ha, \
                 H between blocks {:.2e} Ha",
                blocked.coupling
            );
            worst = worst.max(miss);
            coupling = coupling.max(blocked.coupling);
        }
    }
    assert!(
        points > 0,
        "no point was blocked: the gate would be vacuous"
    );
    (worst, coupling)
}

/// The worst difference of the band energies of two results of one crystal, and whether they
/// differ in any bit (the blocked path ran).
fn bands(a: &PeriodicResult, b: &PeriodicResult) -> (f64, bool) {
    let mut worst = 0f64;
    let mut differ = false;
    for (x, y) in a.eigenvalues.iter().zip(&b.eigenvalues) {
        for (p, q) in x.iter().zip(y) {
            worst = worst.max((p - q).abs());
            differ |= p.to_bits() != q.to_bits();
        }
    }
    (worst, differ)
}

fn worst_forces(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn worst_stress(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The SCF of `c` by blocks and whole: gates the free energy, the bands, and the eigenvalues and
/// the coupling of the converged Hamiltonian; returns both results.
fn gate_scf(label: &str, c: &Crystal) -> (PeriodicResult, PeriodicResult) {
    let blocking = describe(label, c);
    let blocked = c.solve(&direct()).unwrap();
    let whole = c.solve_unblocked(&direct()).unwrap();
    assert!(blocked.converged && whole.converged, "not converged");
    let energy = (blocked.free_energy - whole.free_energy).abs();
    let (band_miss, differ) = bands(&blocked, &whole);
    let (eigenvalue_miss, coupling) = solve_blocked_and_whole(c, &blocked, &blocking);
    let density = blocked
        .density
        .as_slice()
        .iter()
        .zip(whole.density.as_slice())
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "  [{label}] iterations: blocked {}, whole {}; |dF| {energy:.2e} Ha; density {density:.2e}; \
         bands {band_miss:.2e} Ha; eigenvalues of the converged H {eigenvalue_miss:.2e} Ha; H \
         between blocks {coupling:.2e} Ha",
        blocked.history.len(),
        whole.history.len()
    );
    assert!(
        differ,
        "the blocked and the whole SCF are bit-identical: no block was used"
    );
    assert!(energy < ENERGY_GATE, "free energy {energy:e}");
    assert!(band_miss < EIGENVALUE_GATE, "bands {band_miss:e}");
    assert!(
        eigenvalue_miss < EIGENVALUE_GATE,
        "eigenvalues {eigenvalue_miss:e}"
    );
    assert!(
        coupling < COUPLING_TOLERANCE,
        "H between blocks {coupling:e}"
    );
    (blocked, whole)
}

/// The forces and the stress of the two results of one crystal, from ONE engine; gates their
/// agreement and returns the peaks (the signals).
fn gate_derivatives(c: &Crystal, blocked: &PeriodicResult, whole: &PeriodicResult) -> (f64, f64) {
    let started = std::time::Instant::now();
    let engine = Response::new(c).expect("engine");
    println!("  engine {:.1} s", started.elapsed().as_secs_f64());
    let (f_on, f_off) = (
        engine.forces(c, blocked).unwrap(),
        engine.forces(c, whole).unwrap(),
    );
    let (s_on, s_off) = (
        engine.stress(c, blocked).unwrap().gradient,
        engine.stress(c, whole).unwrap().gradient,
    );
    let (fm, sm) = (worst_forces(&f_on, &f_off), worst_stress(&s_on, &s_off));
    let force_peak = f_off.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    let stress_peak = s_off.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    println!(
        "  forces: miss {fm:.2e} Ha/Bohr (peak {force_peak:.2e}); stress: miss {sm:.2e} Ha (peak \
         {stress_peak:.2e}); {:.1} s",
        started.elapsed().as_secs_f64()
    );
    assert!(fm < FORCE_GATE, "forces {fm:e}");
    assert!(sm < STRESS_GATE, "stress {sm:e}");
    (force_peak, stress_peak)
}

/// Silicon with its two atoms moved by `d` Bohr along z in opposite directions: a nonsymmorphic
/// tetragonal group (8 operations on this grid, 4 of them with a translation outside the lattice).
fn distorted_silicon(d: f64) -> Cell {
    let mut cell = silicon("lda-sr", "lda", false, 8, 0.);
    cell.move_atom(0, Vector3::new(0., 0., -d / 2.));
    cell.move_atom(1, Vector3::new(0., 0., d / 2.));
    cell
}

/// hcp Ne, P6_3/mmc (the 6_3 screw and the c glide), an insulator: a = 5.9 Bohr, c = a sqrt(8/3).
fn neon(mesh: ([usize; 3], bool)) -> Cell {
    let (a, c) = (5.9, 5.9 * (8f64 / 3.).sqrt());
    Cell {
        library: "lda-sr",
        functional: "lda",
        symbols: vec!["Ne", "Ne"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(a, 0., 0.),
            Vector3::new(-a / 2., a * 3f64.sqrt() / 2., 0.),
            Vector3::new(0., 0., c),
        ]),
        grid: [12, 12, 20],
        fractional: vec![[1. / 3., 2. / 3., 0.25], [2. / 3., 1. / 3., 0.75]],
        spinor: false,
        spin: false,
        moments: None,
        charge: None,
        hubbard_u: None,
        mesh,
    }
}

/// The crystal of `cell` on the mesh the setup reduces by its space group.
fn reduced(ctx: &Context, cell: &Cell) -> Crystal {
    let c = build(ctx, &cell.lattice, cell, Points::Reduced { symmetry: true });
    println!(
        "  {} k points, {} operations, {} with a translation outside the lattice (nonsymmorphic)",
        c.points.len(),
        operations(&c).rotations.len(),
        operations(&c)
            .translations
            .iter()
            .filter(|t| t.iter().any(|x| (x - x.round()).abs() > 1e-6))
            .count()
    );
    c
}

/// The operations the setup kept.
fn operations(c: &Crystal) -> &Operations {
    c.description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .expect("a reduced crystal carries its operations")
}

/// Ferromagnetic hcp Co with spin-orbit coupling (P6_3/mmc, the moment along z), stretched and
/// confined as `periodic_spinor_reduced_mesh` does so that building it is cheap.
fn spinor_cobalt() -> Cell {
    let a = 4.738 * 1.25;
    let c = a * (8f64 / 3.).sqrt() * 1.03;
    Cell {
        library: "pbe-fr",
        functional: "pbe",
        symbols: vec!["Co", "Co"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(a, 0., 0.),
            Vector3::new(-0.5 * a, 0.5 * 3f64.sqrt() * a, 0.),
            Vector3::new(0., 0., c),
        ]),
        grid: [12, 12, 20],
        fractional: vec![[1. / 3., 2. / 3., 0.25], [2. / 3., 1. / 3., 0.75]],
        spinor: true,
        spin: false,
        moments: Some(vec![1.6, 1.6]),
        charge: None,
        hubbard_u: None,
        mesh: ([3, 3, 2], true),
    }
}

#[test]
fn spinor_cobalt_blocks_by_the_unitary_little_group_of_the_magnetic_group() {
    let ctx = context();
    let cell = spinor_cobalt();
    let c = build_confined(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
        Some(1.0),
    )
    .1;
    println!(
        "  {} k points, {} operations, {} anti-unitary",
        c.points.len(),
        operations(&c).rotations.len(),
        operations(&c)
            .anti_unitary
            .as_ref()
            .map_or(0, |flags| flags.iter().filter(|&&f| f).count())
    );
    let blocking = describe("spinor Co", &c);
    assert!(blocking.iter().any(|b| b.projectors().is_some()));
}

#[test]
fn spinor_silicon_blocks_where_the_little_group_is_larger_than_the_identity() {
    let ctx = context();
    let c = reduced(&ctx, &silicon("lda-fr", "lda", true, 8, 0.));
    let blocking = describe("spinor Si", &c);
    let blocked = blocking.iter().filter(|b| b.projectors().is_some()).count();
    assert!(blocked > 0, "no spinor point is blocked");
    for how in &blocking {
        if let KBlocking::Whole(reason) = how {
            println!("  whole: {reason}");
        }
    }
}

#[test]
fn scalar_silicon_blocks_agree_with_the_whole_solve() {
    let ctx = context();
    let c = reduced(&ctx, &silicon("lda-sr", "lda", false, 8, 0.));
    gate_scf("Si", &c);
    // The default eigensolver (Davidson, residual 1e-6) is not exact; a blocked point is always
    // solved directly, so the two SCFs may differ by what Davidson leaves.
    let blocked = c.solve(&tight()).unwrap();
    let whole = c.solve_unblocked(&tight()).unwrap();
    let miss = (blocked.free_energy - whole.free_energy).abs();
    println!("  default eigensolver: |dF| {miss:.2e} Ha");
    assert!(miss < ENERGY_GATE, "default eigensolver {miss:e}");
}

#[test]
fn scalar_distorted_silicon_forces_and_stress_agree_with_the_whole_solve() {
    let ctx = context();
    let c = reduced(&ctx, &distorted_silicon(0.2));
    let (blocked, whole) = gate_scf("distorted Si", &c);
    let (force, stress) = gate_derivatives(&c, &blocked, &whole);
    assert!(
        force > 1e-3 && stress > 1e-3,
        "a signal: {force:e} {stress:e}"
    );
}

#[test]
fn scalar_silicon_with_a_gradient_functional_blocks_agree_with_the_whole_solve() {
    let ctx = context();
    let c = reduced(&ctx, &silicon("pbe-sr", "pbe", false, 8, 0.));
    gate_scf("Si PBE", &c);
}

#[test]
fn a_scalar_hybrid_is_solved_whole_and_says_why() {
    let ctx = context();
    let c = reduced(&ctx, &silicon("pbe-sr", "hse06", false, 8, 0.));
    for how in describe("HSE06", &c) {
        match how {
            KBlocking::Whole(reason) => assert_eq!(reason, WholeReason::Hybrid),
            KBlocking::Blocked(_) => panic!("a scalar hybrid keeps the whole solve"),
        }
    }
}

/// The hybrid work is frozen: a spinor hybrid is diagonalized whole at every `k`, with no
/// projector, threshold or gate of the irrep blocks on its path. Built to the blocking only (no
/// SCF). The same cell with a semilocal functional is blocked at some `k`, so the hybrid's
/// `Whole` is the functional's doing and not the cell's.
#[test]
fn a_spinor_hybrid_is_solved_whole_at_every_k_and_says_why() {
    let ctx = context();
    let semilocal = reduced(&ctx, &silicon("pbe-fr", "pbe", true, 8, 0.));
    assert!(
        describe("spinor Si PBE", &semilocal)
            .iter()
            .any(|how| how.projectors().is_some()),
        "the semilocal control must be blocked at some k"
    );
    let c = reduced(&ctx, &silicon("pbe-fr", "hse06", true, 8, 0.));
    assert!(c.spinor && c.screened_exchange().unwrap().is_some());
    let blocking = describe("spinor Si HSE06", &c);
    assert_eq!(blocking.len(), c.points.len());
    for how in blocking {
        match how {
            KBlocking::Whole(reason) => assert_eq!(reason, WholeReason::Hybrid),
            KBlocking::Blocked(_) => panic!("a spinor hybrid keeps the whole solve"),
        }
    }
}

#[test]
fn scalar_hexagonal_neon_blocks_agree_with_the_whole_solve() {
    let ctx = context();
    let c = reduced(&ctx, &neon(([3, 3, 2], true)));
    gate_scf("hcp Ne", &c);
}

#[test]
fn scalar_antiferromagnet_with_spin_flips_blocks_each_channel_by_the_moment_preserving_group() {
    let ctx = context();
    let cell = plaquette(ANTIFERROMAGNET);
    let c = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    println!(
        "  {} k points, {} operations, {} of them exchange the spin channels",
        c.points.len(),
        operations(&c).rotations.len(),
        c.flipped_operations()
    );
    assert!(
        c.flipped_operations() > 0,
        "the flips must be kept for the gate to mean anything"
    );
    let (blocked, whole) = gate_scf("AFM plaquette", &c);
    assert!(blocked.magnetization.abs() < 1e-6 && whole.magnetization.abs() < 1e-6);
}

#[test]
fn a_point_that_is_not_blocked_says_why() {
    let ctx = context();
    let cell = silicon("lda-sr", "lda", false, 8, 0.);
    let (setup, c) = build_with_setup(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    // A general k has the identity as its little group: one block, nothing to save.
    let general = setup
        .matrices_at(&ctx, &[[0.13, 0.31, 0.07]], &[1.0])
        .unwrap();
    match IrrepProjectors::for_crystal_point(&c, &general[0]).unwrap() {
        KBlocking::Whole(reason) => {
            println!("  general k: whole, {reason}");
            assert_eq!(reason, WholeReason::LittleGroupIdentity);
        }
        KBlocking::Blocked(_) => panic!("a general point must not be blocked"),
    }
    // A crystal without operations solves every point whole.
    let plain = build(&ctx, &cell.lattice, &cell, Points::Whole);
    for how in describe("no operations", &plain) {
        match how {
            KBlocking::Whole(reason) => assert_eq!(reason, WholeReason::NoOperations),
            KBlocking::Blocked(_) => panic!("no operation, no blocks"),
        }
    }
}

#[test]
fn the_solve_without_blocks_is_the_solve_of_a_crystal_with_nothing_to_block() {
    let ctx = context();
    let cell = silicon("lda-sr", "lda", false, 8, 0.);
    let c = build(&ctx, &cell.lattice, &cell, Points::Whole);
    let options = tight();
    let a = c.solve(&options).unwrap();
    let b = c.solve_unblocked(&options).unwrap();
    let (miss, differ) = bands(&a, &b);
    println!(
        "  free energy {:.12} and {:.12}; bands differ by {miss:.2e}",
        a.free_energy, b.free_energy
    );
    assert_eq!(a.free_energy.to_bits(), b.free_energy.to_bits());
    assert!(
        !differ,
        "the default solve of a crystal with no operations must be the whole solve"
    );
}

#[test]
fn a_hamiltonian_that_couples_the_blocks_is_detected() {
    let ctx = context();
    let c = reduced(&ctx, &silicon("lda-sr", "lda", false, 8, 0.));
    let (blocking, _held) = irrep_blocking(&c).unwrap();
    let result = c.solve(&direct()).unwrap();
    let (index, projectors) = blocking
        .iter()
        .enumerate()
        .find_map(|(i, b)| b.projectors().map(|p| (i, p)))
        .expect("a blocked point");
    let (mut h, _) = crystal_hamiltonian_and_overlap(&c, &result, &c.points[index], 0).unwrap();
    let before = projectors.solve_hamiltonian(&h).unwrap().coupling;
    // A shift of the first orbital alone breaks the symmetry (it is not invariant under the group).
    h[(0, 0)] += C64::new(1e-3, 0.);
    let after = projectors.solve_hamiltonian(&h).unwrap().coupling;
    println!("  H between blocks: {before:.2e} Ha, with one orbital moved 1e-3 Ha {after:.2e} Ha");
    assert!(before < COUPLING_TOLERANCE);
    assert!(after > 1e4 * COUPLING_TOLERANCE, "{after:e}");
    // The record a solve keeps of the point: blocked while the blocks solve it, whole with the
    // reason when its Hamiltonian coupled them (the reason a run log can print).
    assert_eq!(blocking[index].outcome(None), PointBlocking::Blocked);
    let recorded = blocking[index].outcome(Some(after));
    assert_eq!(
        recorded,
        PointBlocking::Whole(WholeReason::HamiltonianCoupled { coupling: after })
    );
    if let PointBlocking::Whole(reason) = recorded {
        println!("  recorded: {reason}");
        assert!(reason.to_string().contains("couples the blocks"));
    }
}

#[test]
fn a_solve_records_how_each_point_was_diagonalized() {
    let ctx = context();
    let c = reduced(&ctx, &silicon("lda-sr", "lda", false, 8, 0.));
    let (blocking, _held) = irrep_blocking(&c).unwrap();
    let blocked = c.solve(&direct()).unwrap();
    assert_eq!(blocked.irrep_blocking.len(), c.points.len());
    for (point, (how, recorded)) in blocking.iter().zip(&blocked.irrep_blocking).enumerate() {
        println!("  k point {point}: {recorded:?}");
        // A symmetric crystal never couples its blocks: the record is the setup's.
        assert_eq!(*recorded, how.outcome(None));
    }
    assert!(blocked.irrep_blocking.contains(&PointBlocking::Blocked));
    let whole = c.solve_unblocked(&direct()).unwrap();
    assert!(whole
        .irrep_blocking
        .iter()
        .all(|how| *how == PointBlocking::Whole(WholeReason::Off)));
}
