//! Forces and stress of all-electron spin-orbit states under their symmetry groups: the run on the
//! group (double group of a molecule, space or magnetic group of a crystal, with the k mesh
//! reduced to its stars) equals the run on the whole grid and mesh. Covers a molecule with iodine,
//! a two-atom crystal on a k mesh, and crystals whose start moments have three nonzero components.
//!
//! The analytic forces were also compared once with a central difference of the energy (step
//! 0.005 Bohr, run as temporary tests): 7.9e-6 Ha/Bohr for hydrogen iodide, 1.4e-6 for the
//! H2 crystal, 3e-7 and 1.6e-6 for the two magnetized cations.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
use mandacaru_molecular::atom_centered::periodic::Options;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use std::time::Instant;

fn spec(size: u8, relativity: &str) -> String {
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"{relativity}"}}"#
    )
}

/// `(energy, gradient, blocked solves, seconds)` of the spin-orbit LDA state of hydrogen iodide
/// (bond 3.3 Bohr, shorter than the equilibrium of this minimal basis) with the double group
/// imposed or not.
fn hydrogen_iodide(symmetrize: bool) -> (f64, Vec<f64>, usize, f64) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![53, 1],
        vec![[7., 7., 7.], [7., 7., 10.3]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let integrals =
        MolecularIntegrals::new(&ctx, geometry, grid, &spec(0, "scalar"), "spectral", None)
            .unwrap();
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 150,
        symmetrize,
        ..Default::default()
    };
    let started = Instant::now();
    let state = integrals.spinor_kohn_sham("lda", 54, &options).unwrap();
    assert!(state.converged);
    let gradient = integrals
        .gradient(&state)
        .unwrap()
        .total
        .as_slice()
        .to_vec();
    let report = integrals.atomic.as_ref().unwrap().eigensolve_report();
    (
        state.electronic_energy,
        gradient,
        report.blocked_calls,
        started.elapsed().as_secs_f64(),
    )
}

/// Measured (2 threads, float64, machine loaded): whole grid 2.3 s, double group 1.1 s for the
/// SCF and gradient; energies 6e-11 Ha apart, gradients 1.3e-11 Ha/Bohr apart. The whole test,
/// with the two basis and grid setups, takes 19 s.
#[test]
fn the_double_group_forces_of_hydrogen_iodide_with_spin_orbit_are_the_unsymmetrized_ones() {
    let (e_plain, plain, blocks_off, t_plain) = hydrogen_iodide(false);
    let (e_group, group, blocks_on, t_group) = hydrogen_iodide(true);
    let df = plain
        .iter()
        .zip(&group)
        .fold(0f64, |a, (x, y)| a.max((x - y).abs()));
    println!(
        "HI spin-orbit LDA: plain {e_plain:.10} {t_plain:.2} s, group {e_group:.10} {t_group:.2} s ({blocks_on} blocked solves), dE {:.2e} dF {df:.2e}, gradient {group:?}",
        (e_plain - e_group).abs()
    );
    assert!(blocks_off == 0 && blocks_on > 0);
    assert!(
        (e_plain - e_group).abs() < 1e-8 && df < 1e-7,
        "{e_plain} {e_group} {df}"
    );
    // The bond is compressed: the energy falls as the hydrogen moves away, with equal and
    // opposite gradients along the axis.
    assert!(group[5] < -1e-3 && (group[2] + group[5]).abs() < 1e-5);
    assert!(
        [0, 1, 3, 4].iter().all(|&i| group[i].abs() < 1e-7),
        "{group:?}"
    );
}

struct Crystal {
    energy: f64,
    forces: Vec<[f64; 3]>,
    stress: [[f64; 3]; 3],
    operations: (usize, usize),
    kpoints: (usize, usize),
    moment: f64,
    seconds: f64,
}

fn crystal(problem: &Problem) -> Crystal {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = Instant::now();
    let (out, derived) = solve_with_forces::<f64>(&ctx, problem, true, true).unwrap();
    assert!(out.converged);
    let (forces, sigma) = derived.unwrap();
    Crystal {
        energy: out.energy,
        forces,
        stress: sigma.unwrap(),
        operations: (out.symmetry_operations, out.antiunitary_operations),
        kpoints: (out.irreducible_kpoints.len(), out.kpoints.len()),
        moment: out.magnetic_moment,
        seconds: started.elapsed().as_secs_f64(),
    }
}

/// The run on the group against the run without it: energy, forces and stress.
fn compare(label: &str, mut problem: Problem, tolerance: (f64, f64, f64)) -> (Crystal, Crystal) {
    problem.options.symmetry = false;
    let plain = crystal(&problem);
    problem.options.symmetry = true;
    let group = crystal(&problem);
    let de = (plain.energy - group.energy).abs();
    let df = plain
        .forces
        .iter()
        .zip(&group.forces)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0., f64::max);
    let ds = (0..9)
        .map(|i| (plain.stress[i / 3][i % 3] - group.stress[i / 3][i % 3]).abs())
        .fold(0., f64::max);
    println!(
        "{label}: plain {:.10} {:.2} s ({} k), group {:.10} {:.2} s ({} of {} k, {}+{} operations), dE {de:.2e} dF {df:.2e} dS {ds:.2e} moment {:.6} {:.6} F {:?}",
        plain.energy,
        plain.seconds,
        plain.kpoints.0,
        group.energy,
        group.seconds,
        group.kpoints.0,
        group.kpoints.1,
        group.operations.0,
        group.operations.1,
        plain.moment,
        group.moment,
        group.forces
    );
    assert!(
        de < tolerance.0 && df < tolerance.1 && ds < tolerance.2,
        "{label}: {de} {df} {ds}"
    );
    (plain, group)
}

/// A two-atom crystal (H2, tetragonal cell, bond along z) with the spin-orbit term.
fn h2_crystal(mesh: [usize; 3]) -> Problem {
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[2.5, 2.5, 1.9], [2.5, 2.5, 3.7]],
        cell: [[5., 0., 0.], [0., 5., 0.], [0., 0., 6.]],
        spec: spec(0, "scalar"),
        options: Options {
            functional: "pbe".into(),
            mesh,
            spinor: true,
            tolerance: 1e-10,
            max_iterations: 150,
            ..Default::default()
        },
    }
}

/// Measured (2 threads, machine loaded): 3 of 5 k-points, 16 operations; 5.2 s without the
/// group, 2.1 s with it; 5e-14 Ha, 4e-14 Ha/Bohr, 3e-15 Ha/Bohr^3 apart.
#[test]
fn the_two_atom_spin_orbit_crystal_on_a_reduced_k_mesh_has_the_full_mesh_forces_and_stress() {
    let (plain, group) = compare("H2 3x3x1", h2_crystal([3, 3, 1]), (1e-9, 1e-7, 1e-8));
    assert!(
        group.kpoints.0 < plain.kpoints.0,
        "the group reduces the mesh"
    );
    assert!(group.operations.0 > 1);
    assert!(group.forces[1][2].abs() > 1e-3);
}

/// H2+ (the two start moments equal) with three nonzero moment components and the spin-orbit term.
fn tilted_magnet(
    cell: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    moment: [f64; 3],
    mesh: [usize; 3],
) -> Problem {
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions,
        cell,
        spec: spec(0, "scalar"),
        options: Options {
            functional: "pbe".into(),
            mesh,
            spinor: true,
            spinor_starts: vec![moment; 2],
            charge: 1.,
            smearing: 0.005,
            tolerance: 1e-10,
            max_iterations: 150,
            ..Default::default()
        },
    }
}

/// Moments along [1,1,1] with the bond on that diagonal of a cubic cell: the magnetic group has
/// the threefold rotation and inversion (unitary) and the twofold axes across it (antiunitary).
///
/// Measured (2 threads, machine loaded): 6+6 operations, 4 of 8 k-points; 5.5 s without the
/// group, 2.1 s with it; 3e-15 Ha, 3e-15 Ha/Bohr, 4e-17 Ha/Bohr^3 apart.
#[test]
fn a_moment_along_the_body_diagonal_keeps_its_magnetic_group_forces_and_stress() {
    let (a, d) = (5., 1.0);
    let at = |s: f64| [a / 2. + s * d; 3];
    let cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
    let problem = tilted_magnet(cell, vec![at(-0.55), at(0.55)], [0.4; 3], [2, 2, 2]);
    let (plain, group) = compare("H2+ [111] 2x2x2", problem, (1e-8, 1e-7, 1e-8));
    assert!(group.operations.0 >= 6 && group.operations.1 >= 6);
    assert!(group.kpoints.0 < plain.kpoints.0);
    assert!(group.forces[0][0].abs() > 1e-3);
}

/// A moment (1,1,2) with the bond along z of a tetragonal cell: inversion (unitary) and the two
/// operations that exchange x and y with time reversal (antiunitary). Without the check of the
/// filling in the SCF this start converged, without the group, to a state 0.47 Ha too high (an
/// electron left in the second band).
///
/// Measured (2 threads, machine loaded): 2+2 operations, 3 of 4 k-points; 15 s without the
/// group, 4.3 s with it; 6e-16 Ha, 2e-15 Ha/Bohr, 8e-17 Ha/Bohr^3 apart.
#[test]
fn a_general_moment_keeps_the_forces_and_stress_of_its_antiunitary_group() {
    let cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 6.]];
    let positions = vec![[2.5, 2.5, 2.0], [2.5, 2.5, 3.9]];
    let problem = tilted_magnet(cell, positions, [0.2, 0.2, 0.4], [2, 2, 1]);
    let (plain, group) = compare("H2+ (112) 2x2x1", problem, (1e-8, 1e-7, 1e-8));
    assert!(group.operations.0 >= 2 && group.operations.1 >= 2);
    assert!(group.kpoints.0 < plain.kpoints.0);
    // The ground state (the collinear crystal of this cell is -0.8367 Ha).
    assert!(group.energy < -0.83, "{}", group.energy);
}

/// Without spin-orbit the spin is free: a moment along (1,1,1) is the collinear moment.
#[test]
fn without_spin_orbit_a_tilted_moment_is_the_collinear_crystal() {
    let cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
    let positions = vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]];
    let mut tilted = tilted_magnet(cell, positions, [0.3; 3], [1, 1, 1]);
    tilted.spec = spec(0, "none");
    let spinor = crystal(&tilted);
    let mut collinear = tilted.clone();
    collinear.options.spinor = false;
    collinear.options.spinor_starts = vec![];
    collinear.options.moment = Some(1.);
    let reference = crystal(&collinear);
    let df = spinor
        .forces
        .iter()
        .zip(&reference.forces)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0., f64::max);
    println!(
        "H2+ tilted {:.10} collinear {:.10} dF {df:.2e} moment {:.6} {:.6}",
        spinor.energy, reference.energy, spinor.moment, reference.moment
    );
    assert!((spinor.energy - reference.energy).abs() < 1e-7 && df < 1e-6);
}
