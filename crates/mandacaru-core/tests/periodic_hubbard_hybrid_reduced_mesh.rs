//! A crystal on a screened hybrid with DFT+U, `E = E_HSE06[D] + E_U[n(D)]`, on the k mesh the setup
//! reduces by the space group of its cell. Two independent mechanisms complete the k sum of a
//! one-point-per-star mesh: the hybrid's exact exchange rotates the states of the listed points to
//! their stars (`periodic::star`), and the shell occupations are averaged over the kept operations
//! and time reversal (`periodic::hubbard_symmetry`). They must agree on the star average of the
//! projected density, so the reduced mesh must give the whole mesh's energy, levels, shell
//! occupations, forces and stress.
//!
//! The first crystal is CuH on the z axis of a cubic cell (`pbe-sr`, grid 16, a 2 x 2 x 1 Gamma-centered
//! mesh) with a Cu 3d shell: the point group is C4v, the whole mesh has four points and the setup
//! keeps three. Only the operations about the axis and the mirrors act, which the product
//! quadrature of the projector spheres respects exactly, so no plain-DFT floor of an axis-mixing
//! cubic operation sits under the gates. The second crystal is the same cell with a hole in the Cu
//! d shell (`charge = 1`) and a seeded moment: two spin channels that differ. Two CuH units in
//! one cell (a Cu at the origin and one at (1/2, 1/2, 0), each with a d hole) are the
//! antiferromagnet (opposite moments: the translation that swaps the sublattices is not kept) and
//! the ferromagnet (equal moments: the translation is kept and permutes the two shells). The last
//! crystal is ferromagnetic fcc Ni strained along z (D4h), whose operations act on a metallic d
//! shell.
//!
//! * fixed state: the whole mesh's density matrices of a few SCF iterations (a symmetric state)
//!   handed to the reduced crystal give the same shell occupations by `Spec::occupations`, with
//!   the unaveraged sum as the control that the completion does something;
//! * SCF: the free energy, `E_U`, the levels and the occupations of the reduced mesh against the
//!   whole mesh's, at `ENERGY_GATE`, `LEVEL_GATE`;
//! * forces and stress: the reduced mesh's analytic force and nine stress entries against the
//!   whole mesh's, at `FORCE_GATE` and `STRESS_GATE`, with controls (no group average, a wrong
//!   atom map, the occupations unaveraged).
//!
//! Needs `MANDACARU_PAW_PATH`. Each slow test is run alone: `MANDACARU_PAW_PATH=... cargo test
//! --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh --
//! --ignored --exact NAME`.
mod periodic_reduced_mesh_support;

use mandacaru_core::{
    math::storage::StoredMatrix,
    periodic::{
        point_group::PointGroup,
        response::{forces, forces_with_group, stress, stress_with_group},
        solver::Options,
        Crystal,
    },
    quantum::C64,
};
use nalgebra::Matrix3;
use periodic_reduced_mesh_support::{
    build, context, require_order, solve, Cell, Order, Points, HARTREE_EV,
};

/// The Cu 3d request: Dudarev with `U - J = 4 eV`.
const CU_D: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0}}"#;
/// Free energy and `E_U` of the reduced mesh against the whole mesh's, Ha.
const ENERGY_GATE: f64 = 1e-10;
/// The levels at the listed points, Ha.
const LEVEL_GATE: f64 = 1e-9;
/// The analytic force, Ha/Bohr.
const FORCE_GATE: f64 = 1e-11;
/// Every entry `dF/d eps_ab` of the stress, Ha.
const STRESS_GATE: f64 = 1e-10;
/// A control must miss by this many gates.
const BITE: f64 = 100.;

/// CuH in a cubic cell of 8 Bohr, H at `(tilt, tilt, 0.35)` in fractional coordinates. With no tilt
/// the molecule is on the z axis and the operations of C4v reduce a 2 x 2 x 1 mesh; with a tilt
/// the one that stays is the mirror that swaps x and y, which still sends the point (1/2, 0, 0) to
/// (0, 1/2, 0). With `hole` one electron is taken from the cell and a moment seeded on Cu.
fn cuh_cell(hole: bool, tilt: f64) -> Cell {
    Cell {
        library: "pbe-sr",
        functional: "hse06",
        symbols: vec!["Cu", "H"],
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(8., 8., 8.)),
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
        functional: "hse06",
        symbols: vec!["Cu", "Cu", "H", "H"],
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(8., 8., 8.)),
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

/// Ferromagnetic fcc Ni (6.65 Bohr) strained 3 % along z (D4h), grid 10, a 2 x 2 x 2 Gamma-centered
/// mesh: the setup reduces its eight points by the operations that fix the z axis.
fn ferromagnetic_nickel() -> Cell {
    let (a, c) = (6.65 / 2., 6.65 / 2. * 1.03);
    Cell {
        library: "pbe-sr",
        functional: "hse06",
        symbols: vec!["Ni"],
        lattice: Matrix3::from_columns(&[
            nalgebra::Vector3::new(0., a, c),
            nalgebra::Vector3::new(a, 0., c),
            nalgebra::Vector3::new(a, a, 0.),
        ]),
        grid: [10; 3],
        fractional: vec![[0.; 3]],
        spinor: false,
        spin: true,
        moments: Some(vec![0.8]),
        charge: None,
        hubbard_u: Some((
            r#"{"Ni": {"l": "d", "U": 4.0, "J": 0.0}}"#,
            vec![[1.0, 0.8]],
        )),
        mesh: ([2, 2, 2], true),
    }
}

/// Tight enough that a force or a difference of two SCFs is limited by the model: the +U gate's
/// 0.1 eV Fermi-Dirac width, the exchange operator stopping within 1e-12 Ha.
fn tight() -> Options {
    Options {
        width: 0.1 / HARTREE_EV,
        tolerance: 1e-12,
        density_tolerance: 1e-10,
        max_iterations: 300,
        ..Default::default()
    }
}

/// The index in `whole` of the listed point of the reduced crystal (the same representative).
fn at(whole: &Crystal, fractional: [f64; 3]) -> usize {
    (0..whole.points.len())
        .find(|&j| (0..3).all(|i| (whole.points[j].fractional[i] - fractional[i]).abs() < 1e-12))
        .expect("a listed point is a point of the whole mesh")
}

fn worst_vectors(a: &[Vec<C64>], b: &[Vec<C64>]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).norm()))
        .fold(0., f64::max)
}

fn worst_forces(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0., |m, (x, y)| f64::max(m, (x - y).abs()))
}

fn worst_tensor(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    (0..9).fold(0., |m, i| {
        f64::max(m, (a[i / 3][i % 3] - b[i / 3][i % 3]).abs())
    })
}

/// The two crystals of one cell, the whole mesh listed point by point and the mesh the setup
/// reduces, with the operations the reduction kept.
fn crystals(cell: &Cell) -> (Crystal, Crystal, PointGroup) {
    let ctx = context();
    let whole = build(&ctx, &cell.lattice, cell, Points::Whole);
    let reduced = build(
        &ctx,
        &cell.lattice,
        cell,
        Points::Reduced { symmetry: true },
    );
    let group = reduced
        .description
        .as_ref()
        .and_then(|d| d.point_group.clone())
        .expect("a reduced mesh carries its operations");
    println!(
        "{} points whole, {} reduced by {} operations",
        whole.points.len(),
        reduced.points.len(),
        group.len()
    );
    assert!(group.len() >= 2 && reduced.points.len() < whole.points.len());
    (whole, reduced, group)
}

/// The shell occupations of the whole mesh's first few SCF iterations (a symmetric state) and of
/// the reduced crystal's listed points of the same state, each through `Spec::occupations`.
#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh -- --ignored --exact the_occupations_of_a_reduced_mesh_are_the_whole_meshs_for_the_same_state"]
fn the_occupations_of_a_reduced_mesh_are_the_whole_meshs_for_the_same_state() {
    let cell = cuh_cell(false, 0.);
    let (whole, reduced, _) = crystals(&cell);
    let options = Options {
        width: 0.1 / HARTREE_EV,
        tolerance: 1e-6,
        density_tolerance: 1e-4,
        max_iterations: 4,
        ..Default::default()
    };
    let state = whole.solve(&options).unwrap();
    let ctx = &whole.context;
    let copy = |m: &StoredMatrix| {
        StoredMatrix::new(
            ctx,
            (*mandacaru_core::math::storage::MatrixSource::matrix(m, ctx).unwrap()).clone(),
            false,
        )
        .unwrap()
    };
    let all: Vec<StoredMatrix> = state.matrices.iter().map(copy).collect();
    let listed: Vec<StoredMatrix> = reduced
        .points
        .iter()
        .map(|p| copy(&state.matrices[at(&whole, p.fractional)]))
        .collect();
    let (spec_whole, spec_reduced) = (
        whole.hubbard.as_ref().unwrap(),
        reduced.hubbard.as_ref().unwrap(),
    );
    let reference = spec_whole.occupations(&whole, &all).unwrap();
    let completed = spec_reduced.occupations(&reduced, &listed).unwrap();
    let raw = spec_reduced.raw_occupations(&reduced, &listed).unwrap();
    let gap = worst_vectors(&reference, &completed);
    let unaveraged = worst_vectors(&reference, &raw);
    println!(
        "occupations: completed against the whole mesh {gap:.3e}; unaveraged against the whole \
         mesh {unaveraged:.3e}"
    );
    assert!(gap < 1e-10, "completed occupations differ by {gap:e}");
    assert!(
        unaveraged > 1e-4,
        "the completion must have something to do ({unaveraged:e})"
    );
}

/// What the state of a gate must be, checked on the whole and on the reduced SCF.
#[derive(Clone, Copy)]
enum State {
    /// Unpolarized (no check).
    Unpolarized,
    /// The cell moment is at least this (mu_B).
    Polarized(f64),
    /// The shells have this magnetic order.
    Ordered(Order),
}

/// What the force of a gate is.
#[derive(Clone, Copy, PartialEq)]
enum Force {
    /// Along the axis of the cell: a signal every point of a star shares.
    Axial,
    /// A tilted molecule: a signal only the group average completes.
    Tilted,
    /// Zero by symmetry (one atom): the reduced mesh must give the whole mesh's zero.
    Zero,
}

fn gate(cell: Cell, state: State, force: Force) {
    let (whole, reduced, group) = crystals(&cell);
    let options = tight();
    let (rw, rr) = (solve(&whole, &options), solve(&reduced, &options));
    println!(
        "iterations: whole {}, reduced {}; magnetization: whole {:.6}, reduced {:.6}",
        rw.history.len(),
        rr.history.len(),
        rw.magnetization,
        rr.magnetization
    );
    match state {
        State::Unpolarized => {}
        State::Polarized(least) => assert!(
            rw.magnetization >= least,
            "the state must be polarized ({})",
            rw.magnetization
        ),
        State::Ordered(order) => {
            require_order(&whole, &rw, order);
            require_order(&reduced, &rr, order);
        }
    }
    let gap = (rw.free_energy - rr.free_energy).abs();
    let (eu_whole, eu_reduced) = (rw.hubbard_energy.unwrap(), rr.hubbard_energy.unwrap());
    let channels = rr.eigenvalues.len() / reduced.points.len();
    let mut levels = 0f64;
    for (k, point) in reduced.points.iter().enumerate() {
        let j = at(&whole, point.fractional);
        for s in 0..channels {
            let (kept, all) = (s * reduced.points.len() + k, s * whole.points.len() + j);
            for (x, y) in rr.eigenvalues[kept].iter().zip(&rw.eigenvalues[all]) {
                levels = levels.max((x - y).abs());
            }
        }
    }
    let n_gap = worst_vectors(
        &rw.hubbard.as_ref().unwrap().occupations,
        &rr.hubbard.as_ref().unwrap().occupations,
    );
    println!(
        "free energy: whole {:.12} Ha, reduced {:.12} Ha, difference {gap:.3e} (gate \
         {ENERGY_GATE:.0e}); E_U {eu_whole:.9} Ha, difference {:.3e}; levels {levels:.3e} (gate \
         {LEVEL_GATE:.0e}); occupations {n_gap:.3e}",
        rw.free_energy,
        rr.free_energy,
        (eu_whole - eu_reduced).abs()
    );
    assert!(eu_whole > 1e-3, "the shell must carry a signal");
    assert!(gap < ENERGY_GATE, "energy {gap:e}");
    assert!((eu_whole - eu_reduced).abs() < ENERGY_GATE);
    assert!(levels < LEVEL_GATE, "levels {levels:e}");

    // The completion matters: the energy `E_U` of the unaveraged occupations of the reduced
    // state is far from the converged one.
    let spec = reduced.hubbard.as_ref().unwrap();
    let raw = spec.raw_occupations(&reduced, &rr.matrices).unwrap();
    let broken = (spec.energy(&reduced, &raw).unwrap() - eu_reduced).abs();
    println!("control, E_U of the unaveraged occupations: miss {broken:.3e} Ha");
    assert!(broken > 1e-6, "no completion must break E_U ({broken:e})");

    let (f_whole, f_reduced) = (forces(&whole, &rw).unwrap(), forces(&reduced, &rr).unwrap());
    let miss = worst_forces(&f_whole, &f_reduced);
    let peak = f_whole.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    println!(
        "forces whole {f_whole:?}\nforces reduced {f_reduced:?}\nreduced vs whole {miss:.3e} \
         Ha/Bohr (gate {FORCE_GATE:.0e}, peak {peak:.3e})"
    );
    if force != Force::Zero {
        assert!(peak > BITE * FORCE_GATE, "the force must be a signal");
    }
    assert!(miss < FORCE_GATE, "reduced force vs whole {miss:e}");
    if force != Force::Zero {
        // The force of an atom on the axis is its z component, which every point of a star shares: only
        // a tilted molecule has a force that the group average completes.
        let raw = forces_with_group(&reduced, &rr, None).unwrap();
        let broken = worst_forces(&f_whole, &raw);
        println!("control, no average: miss {broken:.3e}");
        if force == Force::Tilted {
            assert!(
                broken > BITE * FORCE_GATE,
                "no average must break the force"
            );
        }
        let shifted: Vec<Vec<usize>> = group
            .atom_maps()
            .iter()
            .map(|m| m.iter().map(|&a| (a + 1) % m.len()).collect())
            .collect();
        let wrong = PointGroup::from_parts(group.rotations().to_vec(), shifted);
        let bad = forces_with_group(&reduced, &rr, Some(wrong)).unwrap();
        let broken = worst_forces(&f_whole, &bad);
        println!("control, wrong atom map: miss {broken:.3e}");
        assert!(
            broken > BITE * FORCE_GATE,
            "a wrong atom map must break the force"
        );
    }

    let (s_whole, s_reduced) = (stress(&whole, &rw).unwrap(), stress(&reduced, &rr).unwrap());
    let miss = worst_tensor(&s_reduced.gradient, &s_whole.gradient);
    println!(
        "stress gradient whole {:?}\nstress gradient reduced {:?}\nreduced vs whole {miss:.3e} Ha \
         (gate {STRESS_GATE:.0e})",
        s_whole.gradient, s_reduced.gradient
    );
    assert!(miss < STRESS_GATE, "reduced stress vs whole {miss:e}");
    let raw = stress_with_group(&reduced, &rr, None).unwrap();
    let broken = worst_tensor(&raw.gradient, &s_whole.gradient);
    println!("control, no average: miss {broken:.3e} Ha");
    assert!(
        broken > BITE * STRESS_GATE,
        "no average must break the stress"
    );
    // A wrong group: the operations conjugated by a quarter turn about x.
    let quarter = Matrix3::new(1., 0., 0., 0., 0., -1., 0., 1., 0.);
    let turned: Vec<Matrix3<f64>> = group
        .rotations()
        .iter()
        .map(|r| quarter * r * quarter.transpose())
        .collect();
    let wrong = PointGroup::from_parts(turned, group.atom_maps().to_vec());
    let bad = stress_with_group(&reduced, &rr, Some(wrong)).unwrap();
    let broken = worst_tensor(&bad.gradient, &s_whole.gradient);
    println!("control, wrong rotations: miss {broken:.3e} Ha");
    assert!(
        broken > BITE * STRESS_GATE,
        "wrong rotations must break the stress"
    );

    // The snapshot route: the reduced crystal saved and reloaded (it carries its operations and its
    // table) differentiates the same result to the same bits.
    let path = std::env::temp_dir().join(format!(
        "mandacaru-hybrid-u-reduced-{}.json",
        std::process::id()
    ));
    reduced.save(path.to_str().unwrap()).unwrap();
    let again = Crystal::load(&reduced.context, path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(again.points.len(), reduced.points.len());
    let (f_again, s_again) = (forces(&again, &rr).unwrap(), stress(&again, &rr).unwrap());
    let bits = |f: &[[f64; 3]]| f.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    let tensor = |t: &[[f64; 3]; 3]| t.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    println!(
        "reloaded reduced crystal: forces equal to the bit {}, stress gradient {}",
        bits(&f_again) == bits(&f_reduced),
        tensor(&s_again.gradient) == tensor(&s_reduced.gradient)
    );
    assert_eq!(bits(&f_again), bits(&f_reduced));
    assert_eq!(tensor(&s_again.gradient), tensor(&s_reduced.gradient));
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh -- --ignored --exact a_c4v_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress"]
fn a_c4v_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress() {
    gate(cuh_cell(false, 0.), State::Unpolarized, Force::Axial);
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh -- --ignored --exact a_tilted_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress"]
fn a_tilted_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress() {
    gate(cuh_cell(false, 0.04), State::Unpolarized, Force::Tilted);
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh -- --ignored --exact a_reduced_polarized_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress"]
fn a_reduced_polarized_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress() {
    gate(cuh_cell(true, 0.04), State::Polarized(0.1), Force::Tilted);
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh -- --ignored --exact a_reduced_antiferromagnetic_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress"]
fn a_reduced_antiferromagnetic_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress()
{
    gate(
        cu_pair_cell(Order::Anti, 0.),
        State::Ordered(Order::Anti),
        Force::Axial,
    );
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh -- --ignored --exact a_reduced_ferromagnetic_pair_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress"]
fn a_reduced_ferromagnetic_pair_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_force_and_stress(
) {
    gate(
        cu_pair_cell(Order::Ferro, 0.04),
        State::Ordered(Order::Ferro),
        Force::Tilted,
    );
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_reduced_mesh -- --ignored --exact a_reduced_ferromagnetic_metal_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_and_stress"]
fn a_reduced_ferromagnetic_metal_hybrid_plus_u_mesh_equals_the_whole_mesh_in_energy_and_stress() {
    gate(
        ferromagnetic_nickel(),
        State::Ordered(Order::Ferro),
        Force::Zero,
    );
}
