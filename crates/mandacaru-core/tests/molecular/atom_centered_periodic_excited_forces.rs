//! Excited-state forces of a NAO crystal at Gamma (closed-shell local-density, Tamm-Dancoff
//! singlet and triplet, with and without a `+U` shell or nonlocal correlation): the Lagrangian
//! with its relaxed density and Z-vector on the grid of the cell, checked by physics. The lowest singlet and triplet of H2 are the repulsive
//! `sigma_g -> sigma_u` states, so a stretched bond that the ground state pulls in is pushed
//! apart, with equal and opposite forces and no transverse component.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excited_forces, Problem},
    response::gradient::{Forces, Request},
    Options,
};

/// H2 along z in a cube of 10 Bohr with one function per orbital (SZ). The cube sets the
/// equilibrium bond at Gamma: about 1.75 Bohr here, so 2.4 Bohr is stretched. (A 6 Bohr cube is
/// not: its images are 3.6 Bohr from the partner atom, the minimum sits at 2.46 Bohr and 2.4 Bohr
/// is a compressed bond.)
fn hydrogen(bond: f64) -> Problem {
    let a = 10.;
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![
            [a / 2., a / 2., a / 2. - bond / 2.],
            [a / 2., a / 2., a / 2. + bond / 2.],
        ],
        cell: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
        spec: r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.into(),
        options: Options {
            functional: "lda".into(),
            tolerance: 1e-9,
            ..Default::default()
        },
    }
}

fn forces(triplet: bool) -> Forces {
    solve(&hydrogen(2.4), triplet)
}

fn solve(problem: &Problem, triplet: bool) -> Forces {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let request = Request {
        tda: true,
        triplet,
        root: 0,
        bands: 0,
        derivatives: true,
        stress: false,
        mesh_points: 1,
    };
    let (output, found) = excited_forces::<f64>(&ctx, problem, &request).unwrap();
    assert!(output.converged);
    found
}

fn check_bond_pushed_apart(found: &Forces) {
    // The ground state pulls the stretched bond in, the repulsive state pushes it out, and the
    // excited-state force differs from the ground state's by the relaxed excitation.
    assert!(
        found.ground_forces[1][2] < -0.01,
        "{:?}",
        found.ground_forces
    );
    assert!(found.forces[1][2] > 0.05, "{:?}", found.forces);
    assert!((found.forces[0][2] + found.forces[1][2]).abs() < 1e-8);
    let transverse: f64 = [0, 1]
        .iter()
        .flat_map(|&k| [found.forces[0][k].abs(), found.forces[1][k].abs()])
        .sum();
    assert!(transverse < 1e-8, "{transverse}");
    // The Lagrangian is stationary: the energy-weighted density is symmetric (root and
    // Z-vector) and the kernel matrix is.
    assert!(
        found.asymmetry.0 < 1e-9 && found.asymmetry.1 < 1e-9,
        "{:?}",
        found.asymmetry
    );
}

#[test]
fn a_hubbard_shell_enters_the_excited_state_force_of_a_hydrogen_cell() {
    let mut problem = hydrogen(2.4);
    problem.options.hubbard = Some(
        mandacaru_models::hubbard_request::Request::parse(r#"{"H": {"l": "s", "U": 4.0}}"#)
            .unwrap(),
    );
    let with_u = solve(&problem, false);
    let plain = forces(false);
    assert!((with_u.omega - plain.omega).abs() > 1e-3);
    check_bond_pushed_apart(&with_u);
}

#[test]
fn the_repulsive_singlet_of_a_hydrogen_cell_pushes_a_stretched_bond_apart() {
    let found = forces(false);
    check_bond_pushed_apart(&found);
    assert!(found.omega > 0.3, "{}", found.omega);
}

#[test]
fn the_repulsive_triplet_of_a_hydrogen_cell_pushes_a_stretched_bond_apart() {
    let singlet_gap = 0.3;
    let found = forces(true);
    check_bond_pushed_apart(&found);
    assert!(
        found.omega > 0. && found.omega < singlet_gap + 0.5,
        "{}",
        found.omega
    );
}

#[test]
fn the_nonlocal_correlation_enters_the_excited_state_force_of_a_hydrogen_cell() {
    let mut problem = hydrogen(2.4);
    problem.options.functional = "pbe+rvv10".into();
    // A short reach (the pair sums are the cost) changes the numbers, not what is checked.
    problem.options.nonlocal_reach = 1.0;
    problem.options.tolerance = 1e-7;
    let found = solve(&problem, false);
    check_bond_pushed_apart(&found);
}

/// The stretched H2 in a smaller cube on three k-points along x, forces and stress, with or
/// without the space group.
fn mesh_of_three(symmetry: bool) -> Forces {
    let mut problem = hydrogen(2.4);
    let a = 5.;
    problem.cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
    problem.positions = vec![
        [a / 2., a / 2., a / 2. - 1.2],
        [a / 2., a / 2., a / 2. + 1.2],
    ];
    problem.options.mesh = [3, 1, 1];
    problem.options.symmetry = symmetry;
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let request = Request {
        tda: true,
        triplet: false,
        root: 0,
        bands: 0,
        derivatives: true,
        stress: true,
        mesh_points: 1,
    };
    let started = std::time::Instant::now();
    let (_, found) = excited_forces::<f64>(&ctx, &problem, &request).unwrap();
    eprintln!(
        "symmetry {symmetry}: {} operations, {} k-points ({} response), omega {}, {:.1} s",
        found.operations,
        found.swept_kpoints,
        found.response_kpoints,
        found.omega,
        started.elapsed().as_secs_f64()
    );
    found
}

#[test]
fn the_space_group_sweeps_give_the_excited_force_and_stress_of_the_whole_mesh() {
    let whole = mesh_of_three(false);
    let reduced = mesh_of_three(true);
    assert_eq!((whole.swept_kpoints, whole.response_kpoints), (3, 3));
    // The response rows are those of the irreducible points (inversion joins k and -k).
    assert_eq!(reduced.response_kpoints, 2);
    assert!(
        reduced.swept_kpoints < 3 && reduced.operations > 1,
        "{} k-points, {} operations",
        reduced.swept_kpoints,
        reduced.operations
    );
    assert!((reduced.omega - whole.omega).abs() < 1e-7);
    let (a, b) = (reduced.stress.unwrap(), whole.stress.unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert!((a[i][j] - b[i][j]).abs() < 1e-7, "{a:?} {b:?}");
        }
    }
    for (a, b) in reduced.forces.iter().zip(&whole.forces) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-7, "{a:?} {b:?}");
        }
    }
}

/// H2 at 2.4 Bohr in the middle of a cube of side `a`.
fn cube(a: f64, set: impl Fn(&mut Options)) -> Problem {
    let mut problem = hydrogen(2.4);
    problem.cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
    problem.positions = vec![
        [a / 2., a / 2., a / 2. - 1.2],
        [a / 2., a / 2., a / 2. + 1.2],
    ];
    set(&mut problem.options);
    problem
}

fn request(tda: bool, root: usize, stress: bool) -> Request {
    Request {
        tda,
        triplet: false,
        root,
        bands: 0,
        derivatives: true,
        stress,
        mesh_points: 1,
    }
}

/// A chain of H2 along x, `vacuum` Bohr of empty space across it (tightly confined basis).
fn chain(vacuum: f64) -> Problem {
    let mut problem = hydrogen(1.4);
    problem.cell = [[4.9, 0., 0.], [0., vacuum, 0.], [0., 0., vacuum]];
    problem.positions = vec![[0.; 3], [1.4, 0., 0.]];
    problem.options.isolated = [false, true, true];
    problem.spec = problem
        .spec
        .replace(r#""onset":4.0,"width":2.0,"wall_radius":6.0"#, TIGHT);
    problem
}

#[test]
fn the_excited_state_of_a_hydrogen_chain_pushes_its_bond_apart() {
    let found = solve(&chain(20.), false);
    // Atom 0 is driven away from atom 1 (at +x), and the chain has no transverse force.
    let (first, second) = (found.forces[0], found.forces[1]);
    assert!(first[0] < -0.05, "{first:?}");
    assert!((first[0] + second[0]).abs() < 1e-6, "{first:?} {second:?}");
    for k in 1..3 {
        assert!(
            first[k].abs() < 1e-6 && second[k].abs() < 1e-6,
            "{first:?} {second:?}"
        );
    }
    // The vacuum across a chain carries no interaction: the excitation does not see its size.
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let wider = excited_forces::<f64>(
        &ctx,
        &chain(30.),
        &Request {
            derivatives: false,
            ..request(true, 0, false)
        },
    )
    .unwrap()
    .1;
    assert!((wider.omega - found.omega).abs() < 1e-8);
}

/// The exact exchange of a hybrid's excited state: the passes that share one set of pair solves.
#[test]
fn the_pbe0_excited_state_of_a_hydrogen_chain_pushes_its_bond_apart() {
    let mut problem = chain(20.);
    problem.options.functional = "pbe0".into();
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let found = excited_forces::<f64>(&ctx, &problem, &request(true, 0, true))
        .unwrap()
        .1;
    let (first, second) = (found.forces[0], found.forces[1]);
    assert!(first[0] < -0.05, "{first:?}");
    assert!((first[0] + second[0]).abs() < 1e-6, "{first:?} {second:?}");
    // The chain is stressed along its axis alone.
    let stress = found.stress.unwrap();
    assert!(stress[0][0].abs() > 1e-6, "{stress:?}");
    assert!(
        stress[1][1].abs() < 1e-8 && stress[2][2].abs() < 1e-8,
        "{stress:?}"
    );
}

/// Without spin-orbit coupling of note (hydrogen) the spinor states are the three triplets and
/// then the collinear singlet, whose force and stress the spinor route must give again.
fn spinor_matches_singlet(tda: bool, a: f64, set: impl Fn(&mut Options)) {
    let run = |spinor: bool, root: usize| -> Forces {
        let problem = cube(a, |o| {
            o.spinor = spinor;
            o.tolerance = 1e-9;
            set(o);
        });
        let ctx = Context::new(Some(2), 3 << 30).unwrap();
        let found = excited_forces::<f64>(&ctx, &problem, &request(tda, root, true));
        found.unwrap().1
    };
    let plain = run(false, 0);
    let spinor = run(true, 3);
    assert!((spinor.omega - plain.omega).abs() < 1e-6);
    for (a, b) in spinor.forces.iter().zip(&plain.forces) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-5, "{a:?} {b:?}");
        }
    }
    let (a, b) = (spinor.stress.unwrap(), plain.stress.unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert!((a[i][j] - b[i][j]).abs() < 1e-5, "{a:?} {b:?}");
        }
    }
}

#[test]
fn the_spinor_route_gives_the_singlet_force_and_stress_of_a_hydrogen_cell() {
    spinor_matches_singlet(true, 6., |_| {});
}

#[test]
fn the_spinor_casida_route_gives_the_singlet_force_and_stress_of_a_hydrogen_cell() {
    spinor_matches_singlet(false, 6., |_| {});
}

#[test]
fn the_spinor_route_gives_the_singlet_force_and_stress_with_a_hubbard_shell() {
    spinor_matches_singlet(true, 5., |o| {
        o.hubbard = Some(
            mandacaru_models::hubbard_request::Request::parse(r#"{"H": {"l": "s", "U": 4.0}}"#)
                .unwrap(),
        );
    });
}

/// The force alone of the spinor root that is the collinear singlet, on a tightly confined
/// basis (which keeps the lattice sums of the pair integrals short), `confinement` its entries.
fn spinor_singlet_force(a: f64, confinement: &str, set: impl Fn(&mut Options)) -> Forces {
    let mut problem = cube(a, |o| {
        o.spinor = true;
        o.tolerance = 1e-7;
        set(o);
    });
    problem.spec = problem
        .spec
        .replace(r#""onset":4.0,"width":2.0,"wall_radius":6.0"#, confinement);
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    excited_forces::<f64>(&ctx, &problem, &request(true, 3, false))
        .unwrap()
        .1
}

const TIGHT: &str = r#""onset":2.5,"width":1.0,"wall_radius":3.5"#;

/// In these small cubes the images set the sign, so the symmetry of the force is checked.
fn check_inversion_pair(found: &Forces) {
    let (first, second) = (found.forces[0], found.forces[1]);
    assert!(first[2].abs() > 1e-3, "{first:?}");
    assert!((first[2] + second[2]).abs() < 1e-5, "{first:?} {second:?}");
    for k in 0..2 {
        assert!(
            first[k].abs() < 1e-5 && second[k].abs() < 1e-5,
            "{first:?} {second:?}"
        );
    }
}

#[test]
fn the_nonlocal_correlation_enters_the_spinor_excited_state_force_of_a_hydrogen_cell() {
    let found = spinor_singlet_force(5., TIGHT, |o| {
        o.functional = "pbe+rvv10".into();
        // A short reach (the pair sums are the cost) changes the numbers, not what is checked.
        o.nonlocal_reach = 1.0;
    });
    check_inversion_pair(&found);
}

#[test]
fn hse06_enters_the_spinor_excited_state_force_of_a_hydrogen_cell() {
    // The screened exchange is the costliest of these routes: the cube is small, because its
    // long-range part is summed over reciprocal vectors whose number grows with the volume.
    let confinement = r#""onset":1.5,"width":1.0,"wall_radius":2.5"#;
    check_inversion_pair(&spinor_singlet_force(4., confinement, |o| {
        o.functional = "hse06".into()
    }));
}
