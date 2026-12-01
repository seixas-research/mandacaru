//! A scalar (no spin-orbit) crystal on the k mesh the setup reduces by its space group is
//! the whole mesh, listed point by point with `symmetry = false`: the free energy, `E_U`, the shell
//! occupations, the moments, the forces and the stress. Semilocal functionals only (LDA, PBE; SZ
//! basis, coarse grids, small meshes).
//!
//! These partly replace the reduced-versus-whole gates of the hybrid crystals that were deleted
//! with the long tests (v26.11.26 and v26.11.27, owner order of 2026-11-25). The hybrid ones
//! (HSE06 SCF, forces and stress, hybrid +U) stay frozen (the HSE06 stop of 2026-11-24) and are
//! not restored here.
//!
//! * `antiferromagnetic_hydrogen_pair_*`: two H atoms with opposite moments in a cubic cell. The
//!   translation that swaps them flips the moments, and would be kept with the exchange of the up
//!   and down channels, but it lists no k-point fewer, so the setup keeps the operations that
//!   preserve each moment (`periodic_spin_flip_symmetry.rs` is the gate of the rule on a cell
//!   where the flip also reduces the mesh); the witness that the state is magnetic is
//!   `integral |rho_up - rho_down|`, since the cell moment is zero.
//! * `plus_u_*`: semilocal Dudarev +U (PBE) on CuH (energy, `E_U`, occupations, forces, stress)
//!   and on a Cu pair, ferromagnetic (the (1/2, 1/2, 0) translation is kept and permutes the two
//!   shells) and antiferromagnetic (it is dropped): energy, `E_U`, occupations, shell moments.
//!
//! Gates: free energy and `E_U` 1e-10 Ha, forces 1e-9 Ha/Bohr, every stress entry 1e-9 Ha, shell
//! occupations 1e-8, moments 1e-6. The bite control (`forces_with_group(.., None)`, the reduced
//! k-sum without the group average, on tilted CuH) must miss the whole-mesh force by more than
//! 100 gates, and so must the unaveraged shell occupations, so a gate that passes cannot be
//! passing because the average does nothing.
//!
//! Time (one run of each, `finished in`): hydrogen pair 7.0 s, lifted pair 7.2 s, copper pairs 7.0
//! and 7.9 s, CuH with a hole 16.8 s. The forces and the stress (`Response`, one engine per mesh)
//! dominate the cost of a crystal with d projectors, which is why the copper pairs gate neither.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic scalar_reduced_mesh -- --nocapture --test-threads=1`.
use crate::periodic_reduced_mesh_support;

use mandacaru_math::C64;
use mandacaru_periodic::{
    response::{forces_with_group, Response},
    setup::parse::SPIN_FLIP_NO_REDUCTION,
    Crystal, Options, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};
use periodic_reduced_mesh_support::{
    build, context, require_order, shell_moments, solve, tight, Cell, Order, Points, HARTREE_EV,
};
use std::time::Instant;

/// Free energy and `E_U` of the reduced mesh against the whole mesh's, Ha.
const ENERGY_GATE: f64 = 1e-10;
/// The analytic force, Ha/Bohr.
const FORCE_GATE: f64 = 1e-9;
/// Every entry `dF/d eps_ab` of the stress, Ha.
const STRESS_GATE: f64 = 1e-9;
/// The shell occupation matrices.
const OCCUPATION_GATE: f64 = 1e-8;
/// The cell moment, the spin staggering and the shell moments (mu_B).
const MOMENT_GATE: f64 = 1e-6;
/// A control must miss by this many gates.
const BITE: f64 = 100.;
/// A signal a gate claims to test must be above this (Ha/Bohr or Ha).
const SIGNAL: f64 = 1e-3;

/// The whole mesh and the reduced mesh of one cell, both converged.
struct Pair {
    whole: Crystal,
    reduced: Crystal,
    rw: PeriodicResult,
    rr: PeriodicResult,
    /// The number of operations the setup kept.
    operations: usize,
    started: Instant,
}

fn pair(cell: &Cell, options: &Options) -> Pair {
    let started = Instant::now();
    let ctx = context();
    let whole = build(&ctx, &cell.lattice, cell, Points::Whole);
    let reduced = build(
        &ctx,
        &cell.lattice,
        cell,
        Points::Reduced { symmetry: true },
    );
    let operations = reduced
        .description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .expect("a reduced crystal carries its operations")
        .rotations
        .len();
    println!(
        "{} points whole, {} reduced by {operations} operations",
        whole.points.len(),
        reduced.points.len()
    );
    assert!(
        reduced.points.len() < whole.points.len(),
        "the setup kept no reduction"
    );
    let built = started.elapsed().as_secs_f64();
    let rw = solve(&whole, options);
    let solved_whole = started.elapsed().as_secs_f64();
    let rr = solve(&reduced, options);
    println!(
        "iterations: whole {}, reduced {}; built {built:.1} s, whole SCF {:.1} s, reduced SCF {:.1} s",
        rw.history.len(),
        rr.history.len(),
        solved_whole - built,
        started.elapsed().as_secs_f64() - solved_whole
    );
    Pair {
        whole,
        reduced,
        rw,
        rr,
        operations,
        started,
    }
}

fn worst(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn peak_of(a: &[[f64; 3]]) -> f64 {
    a.iter().flatten().fold(0f64, |m, x| m.max(x.abs()))
}

fn worst_tensor(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn worst_vectors(a: &[Vec<C64>], b: &[Vec<C64>]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).norm()))
        .fold(0., f64::max)
}

/// What a gate differentiates. The engine of one crystal (`Response`) forms its frozen state once
/// for the forces and the stress together, and building it dominates the cost of a crystal with a
/// real basis, so a cell gates both at once, and the copper pairs neither (the occupations
/// alone).
#[derive(Clone, Copy)]
struct Wanted {
    forces: bool,
    stress: bool,
    /// Also the forces of the reduced k-sum without the group average.
    bite: bool,
}

const NOTHING: Wanted = Wanted {
    forces: false,
    stress: false,
    bite: false,
};
const FORCES_AND_STRESS: Wanted = Wanted {
    forces: true,
    stress: true,
    bite: false,
};

/// The miss of a quantity and its largest entry on the whole mesh.
struct Miss {
    miss: f64,
    peak: f64,
}

/// What a gate found: the misses, printed before any assert so one failure hides nothing.
struct Misses {
    energy: f64,
    forces: Option<Miss>,
    stress: Option<Miss>,
    /// The miss of the reduced k-sum without the group average.
    unaveraged: Option<f64>,
}

/// The free energy of both meshes and the analytic forces and stress of both, from one engine
/// per mesh, each dropped before the next is built (the engine holds the frozen state).
fn differentiate(p: &Pair, wanted: Wanted) -> Misses {
    let energy = (p.rw.free_energy - p.rr.free_energy).abs();
    let lap = Instant::now();
    let on = |c: &Crystal, r: &PeriodicResult| {
        let engine = Response::new(c).expect("engine");
        let f = wanted.forces.then(|| engine.forces(c, r).expect("forces"));
        let s = wanted
            .stress
            .then(|| engine.stress(c, r).expect("stress").gradient);
        (f, s)
    };
    let (fw, sw) = on(&p.whole, &p.rw);
    let (fr, sr) = on(&p.reduced, &p.rr);
    let unaveraged = wanted.bite.then(|| {
        let raw = forces_with_group(&p.reduced, &p.rr, None).expect("unaveraged forces");
        worst(fw.as_ref().unwrap(), &raw)
    });
    let forces = fw.zip(fr).map(|(w, r)| Miss {
        miss: worst(&w, &r),
        peak: peak_of(&w),
    });
    let stress = sw.zip(sr).map(|(w, r)| Miss {
        miss: worst_tensor(&w, &r),
        peak: peak_of(&w),
    });
    let show = |m: &Option<Miss>| {
        m.as_ref().map_or("none".to_string(), |m| {
            format!("miss {:.3e}, peak {:.3e}", m.miss, m.peak)
        })
    };
    println!(
        "|dE| {energy:.3e} Ha (gate {ENERGY_GATE:.0e}); forces {} (gate {FORCE_GATE:.0e}); stress \
         {} (gate {STRESS_GATE:.0e}); no group average misses by {unaveraged:?}; differentiation \
         {:.1} s, test {:.1} s",
        show(&forces),
        show(&stress),
        lap.elapsed().as_secs_f64(),
        p.started.elapsed().as_secs_f64()
    );
    Misses {
        energy,
        forces,
        stress,
        unaveraged,
    }
}

/// The energy and the quantity gates; `force_signal` and `stress_signal` claim that the
/// quantity is not zero; the bite, when asked for, must miss by more than 100 gates.
fn gate(m: &Misses, force_signal: bool, stress_signal: bool) {
    assert!(m.energy < ENERGY_GATE, "free energy {:e}", m.energy);
    if let Some(f) = &m.forces {
        assert!(f.miss < FORCE_GATE, "force {:e}", f.miss);
        assert!(
            !force_signal || f.peak > SIGNAL,
            "the force must be a signal ({:e})",
            f.peak
        );
    }
    if let Some(s) = &m.stress {
        assert!(s.miss < STRESS_GATE, "stress {:e}", s.miss);
        assert!(
            !stress_signal || s.peak > SIGNAL,
            "the stress must be a signal ({:e})",
            s.peak
        );
    }
    if let Some(unaveraged) = m.unaveraged {
        assert!(
            unaveraged > BITE * FORCE_GATE,
            "the k-sum without the group average must miss the whole-mesh force: {unaveraged:e}"
        );
    }
}

// --------------------------------------------------------------------------------------------
// The antiferromagnetic hydrogen pair.
// --------------------------------------------------------------------------------------------

/// H at the origin (moment +0.8) and at the body center, `lift` of a cell above it (moment
/// -0.8), in a cubic cell of 6.5 Bohr.
fn hydrogen_pair(lift: f64) -> Cell {
    Cell {
        library: "lda-sr",
        functional: "lda",
        symbols: vec!["H", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(6.5, 6.5, 6.5)),
        grid: [12; 3],
        fractional: vec![[0.; 3], [0.5, 0.5, 0.5 + lift]],
        spinor: false,
        spin: true,
        moments: Some(vec![0.8, -0.8]),
        charge: None,
        hubbard_u: None,
        mesh: ([3, 3, 3], true),
    }
}

/// `integral |rho_up - rho_down| dv`: the staggered magnetization, which a cell of zero moment
/// still has.
fn staggering(c: &Crystal, r: &PeriodicResult) -> f64 {
    let n = c.grid.index.points();
    let rho = r.density.as_slice();
    (0..n).map(|i| (rho[i] - rho[n + i]).abs()).sum::<f64>() * c.grid.index.dv()
}

fn gate_hydrogen_pair(lift: f64, operations: usize) -> Misses {
    let p = pair(&hydrogen_pair(lift), &tight());
    let m = differentiate(&p, FORCES_AND_STRESS);
    let (aw, ar) = (staggering(&p.whole, &p.rw), staggering(&p.reduced, &p.rr));
    let moment = (p.rw.magnetization - p.rr.magnetization).abs();
    println!(
        "hydrogen pair, lift {lift}: {} operations; staggering whole {aw:.6} reduced {ar:.6}; \
         cell moment {:.3e}, miss {moment:.2e}",
        p.operations, p.rw.magnetization
    );
    assert_eq!(p.operations, operations);
    assert!(aw > 0.5, "the state must be antiferromagnetic ({aw:e})");
    assert!((aw - ar).abs() < MOMENT_GATE, "staggering {:e}", aw - ar);
    assert!(moment < MOMENT_GATE, "cell moment {moment:e}");
    m
}

#[test]
fn antiferromagnetic_hydrogen_pair_reduced_mesh_matches_whole_mesh() {
    // The 48 operations of O_h about each atom keep the moments; the (1/2, 1/2, 1/2) translation
    // flips them, and with the exchange of the channels it would make 96 operations, but its
    // rotation is the identity, so no k-point goes (4 of 27 either way) and the setup keeps the
    // 48 (it was 96 when every flip was kept). The forces are zero by symmetry, the stress is not.
    let m = gate_hydrogen_pair(0., 48);
    assert!(m.forces.as_ref().unwrap().peak < FORCE_GATE);
    gate(&m, false, true);
}

#[test]
fn lifted_antiferromagnetic_hydrogen_pair_reduced_mesh_matches_whole_mesh() {
    // The second atom lifted along z: C4v, 8 operations, a force along z on each atom. The
    // inversion about the midpoint of the pair would exchange the channels, but its translation
    // (1/2, 1/2, 0.54) is not a node of the 12-point grid, so the grid does not carry it.
    let m = gate_hydrogen_pair(0.04, 8);
    gate(&m, true, true);
}

// --------------------------------------------------------------------------------------------
// Semilocal DFT+U.
// --------------------------------------------------------------------------------------------

/// The Cu 3d request: Dudarev with `U - J = 4 eV`.
const CU_D: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0}}"#;

/// CuH in a cubic cell of 8 Bohr, H at `(tilt, tilt, 0.35)` in fractional coordinates. With no
/// tilt the molecule is on the z axis (C4v); with a tilt the one that stays is the mirror that
/// swaps x and y, which still sends the point (1/2, 0, 0) to (0, 1/2, 0). With `hole` one
/// electron is taken from the cell and a moment seeded on Cu.
fn cuh_cell(hole: bool, tilt: f64) -> Cell {
    Cell {
        library: "pbe-sr",
        functional: "pbe",
        symbols: vec!["Cu", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(8., 8., 8.)),
        grid: [16; 3],
        fractional: vec![[0., 0., 0.], [tilt, tilt, 0.35]],
        spinor: false,
        spin: hole,
        moments: hole.then(|| vec![1., 0.]),
        charge: hole.then_some(1.),
        // Every d orbital at 0.9 per spin; the hole seeds its two channels apart.
        hubbard_u: Some((CU_D, vec![if hole { [1.0, 0.7] } else { [0.9, 0.9] }])),
        mesh: ([2, 2, 1], true),
    }
}

/// Two CuH units in the cell of `cuh_cell`: a Cu at the origin and one at (1/2, 1/2, 0), each with
/// its H on top at the same tilt, each Cu with one d hole. `Order::Anti` gives the two Cu opposite
/// moments (the translation that maps one sublattice onto the other flips them, so the setup does
/// not keep it); `Order::Ferro` gives them equal moments (the translation is kept and permutes the
/// two shells).
fn cu_pair_cell(order: Order, tilt: f64) -> Cell {
    let (second, seeds) = match order {
        Order::Anti => (-1., [[1.0, 0.7], [0.7, 1.0]]),
        Order::Ferro => (1., [[1.0, 0.7], [1.0, 0.7]]),
    };
    Cell {
        library: "pbe-sr",
        functional: "pbe",
        symbols: vec!["Cu", "Cu", "H", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(8., 8., 8.)),
        grid: [16; 3],
        fractional: vec![
            [0., 0., 0.],
            [0.5, 0.5, 0.],
            [tilt, tilt, 0.35],
            [0.5 + tilt, 0.5 + tilt, 0.35],
        ],
        spinor: false,
        spin: true,
        moments: Some(vec![1., second, 0., 0.]),
        charge: Some(2.),
        hubbard_u: Some((CU_D, seeds.to_vec())),
        mesh: ([2, 2, 1], true),
    }
}

/// The SCF of a +U gate: the 0.1 eV Fermi-Dirac width of the metallic d shell.
fn smeared() -> Options {
    Options {
        width: 0.1 / HARTREE_EV,
        ..tight()
    }
}

/// What the state of a +U gate must be.
#[derive(Clone, Copy)]
enum State {
    /// The cell moment is at least this (mu_B).
    Polarized(f64),
    /// The shells have this magnetic order.
    Ordered(Order),
}

/// Reduced against whole, with +U: the free energy, `E_U`, the occupations, the shell moments
/// and, when `wanted`, the forces and the stress.
fn gate_plus_u(cell: Cell, state: State, operations: usize, wanted: Wanted) -> Misses {
    let p = pair(&cell, &smeared());
    let eu_whole = p.rw.hubbard_energy.expect("a +U result");
    let eu_reduced = p.rr.hubbard_energy.expect("a +U result");
    let occupations = worst_vectors(
        &p.rw.hubbard.as_ref().unwrap().occupations,
        &p.rr.hubbard.as_ref().unwrap().occupations,
    );
    let moments = shell_moments(&p.whole, &p.rw)
        .iter()
        .zip(shell_moments(&p.reduced, &p.rr))
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    // The completion matters: the occupations of the reduced state without the average differ.
    let spec = p.reduced.hubbard.as_ref().unwrap();
    let raw = spec.raw_occupations(&p.reduced, &p.rr.matrices).unwrap();
    let completed = spec.occupations(&p.reduced, &p.rr.matrices).unwrap();
    let unaveraged = worst_vectors(&raw, &completed);
    println!(
        "E_U {eu_whole:.9} Ha, miss {:.3e} (gate {ENERGY_GATE:.0e}); occupations miss \
         {occupations:.3e} (gate {OCCUPATION_GATE:.0e}); shell moments miss {moments:.3e} \
         (gate {MOMENT_GATE:.0e}); the unaveraged occupations differ by {unaveraged:.3e}",
        (eu_whole - eu_reduced).abs()
    );
    let m = differentiate(&p, wanted);
    assert_eq!(p.operations, operations);
    match state {
        State::Polarized(least) => assert!(
            p.rw.magnetization >= least && p.rr.magnetization >= least,
            "the state must be polarized ({}, {})",
            p.rw.magnetization,
            p.rr.magnetization
        ),
        State::Ordered(order) => {
            require_order(&p.whole, &p.rw, order);
            require_order(&p.reduced, &p.rr, order);
        }
    }
    assert!(eu_whole > SIGNAL, "the shell must carry a signal");
    assert!((eu_whole - eu_reduced).abs() < ENERGY_GATE, "E_U");
    assert!(occupations < OCCUPATION_GATE, "occupations {occupations:e}");
    assert!(moments < MOMENT_GATE, "shell moments {moments:e}");
    assert!(
        unaveraged > BITE * OCCUPATION_GATE,
        "the occupation average must have something to do ({unaveraged:e})"
    );
    gate(&m, wanted.forces, wanted.stress);
    m
}

#[test]
fn plus_u_copper_hydride_hole_with_a_tilt_reduced_mesh_matches_whole_mesh() {
    // The tilt leaves the x<->y mirror: a force the group average completes, and the bite
    // control of the file (the reduced k-sum without the average).
    gate_plus_u(
        cuh_cell(true, 0.04),
        State::Polarized(0.1),
        2,
        Wanted {
            forces: true,
            stress: true,
            bite: true,
        },
    );
}

// The two copper pairs gate the energy, `E_U`, the occupations and the shell moments only: the
// engine of a four-atom crystal with d projectors would not fit the budget (CuH above carries
// the derivatives of the +U term).

#[test]
fn plus_u_ferromagnetic_copper_pair_reduced_mesh_matches_whole_mesh() {
    // The (1/2, 1/2, 0) translation is kept and permutes the two shells.
    gate_plus_u(
        cu_pair_cell(Order::Ferro, 0.04),
        State::Ordered(Order::Ferro),
        4,
        NOTHING,
    );
}

/// The Cu pair with opposite moments has a flip-capable structure: the translation that swaps the
/// two Cu maps each moment onto its opposite (16 operations with the exchange, 8 without). With
/// +U the shell occupations are not averaged with that exchange, so the setup keeps the 8 that
/// preserve each moment and says it is the DFT+U that keeps it so (a pair of 48 and 96 is the H
/// pair of `antiferromagnetic_hydrogen_pair_*`, which has no +U). The same pair without +U would
/// be free to use the flips, and still keeps the 8, now because the translation lists no point
/// fewer. Setup only: no SCF.
#[test]
fn plus_u_antiferromagnet_keeps_the_operations_that_preserve_each_moment() {
    let ctx = context();
    let cell = cu_pair_cell(Order::Anti, 0.);
    let build = |cell: &Cell| {
        let (setup, crystal) = periodic_reduced_mesh_support::build_with_setup(
            &ctx,
            &cell.lattice,
            cell,
            Points::Reduced { symmetry: true },
        );
        let operations = crystal
            .description
            .as_ref()
            .and_then(|d| d.operations.as_ref())
            .expect("a reduced crystal carries its operations")
            .rotations
            .len();
        let declined = setup
            .kmesh_report(&ctx)
            .unwrap()
            .expect("a setup built from a request reports its mesh")
            .spin_flip_declined;
        (operations, crystal.flipped_operations(), declined)
    };
    let (operations, flipped, declined) = build(&cell);
    println!("Cu pair with +U: {operations} operations, {flipped} exchanging; {declined:?}");
    assert_eq!((operations, flipped), (8, 0));
    assert!(
        declined.is_some_and(|why| why.contains("DFT+U")),
        "{declined:?}"
    );
    // Without +U the same cell has the same flip-capable translation, and the reason it is not
    // used is the mesh (it lists no point fewer), not the model.
    let mut plain = cell.clone();
    plain.hubbard_u = None;
    plain.charge = None;
    let (operations, flipped, declined) = build(&plain);
    println!("Cu pair without +U: {operations} operations, {flipped} exchanging; {declined:?}");
    assert_eq!((operations, flipped), (8, 0));
    assert_eq!(declined, Some(SPIN_FLIP_NO_REDUCTION));
    // Opposite moments of different size (+1 and -0.5): no operation maps an atom onto one of
    // the opposite moment, so there is nothing to decline, DFT+U or not, and the setup is silent.
    let mut uneven = cell.clone();
    uneven.moments = Some(vec![1., -0.5, 0., 0.]);
    let (operations, flipped, declined) = build(&uneven);
    println!("Cu pair with +U, moments +1 and -0.5: {operations} operations; {declined:?}");
    assert_eq!((operations, flipped, declined), (8, 0, None));
}

#[test]
fn plus_u_antiferromagnetic_copper_pair_reduced_mesh_matches_whole_mesh() {
    // The translation flips the two shell moments and is dropped: C4v remains.
    gate_plus_u(
        cu_pair_cell(Order::Anti, 0.),
        State::Ordered(Order::Anti),
        8,
        NOTHING,
    );
}
