//! Excited-state forces of a NAO-AE crystal at Gamma (closed-shell local-density, Tamm-Dancoff
//! singlet and triplet): the Lagrangian with its relaxed density and Z-vector on the grid of the
//! cell, checked by physics. The lowest singlet and triplet of H2 are the repulsive
//! `sigma_g -> sigma_u` states, so a stretched bond that the ground state pulls in is pushed
//! apart, with equal and opposite forces and no transverse component.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excited_forces, Problem},
    solid::excited::{Forces, Request},
    Options,
};

/// H2 along z in a cube of 6 Bohr with one function per orbital (SZ).
fn hydrogen(bond: f64) -> Problem {
    let a = 6.;
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![
            [a / 2., a / 2., a / 2. - bond / 2.],
            [a / 2., a / 2., a / 2. + bond / 2.],
        ],
        cell: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
        spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.into(),
        options: Options {
            functional: "lda".into(),
            tolerance: 1e-9,
            ..Default::default()
        },
    }
}

fn forces(triplet: bool) -> Forces {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let (output, found) =
        excited_forces::<f64>(&ctx, &hydrogen(2.4), &Request {
            triplet,
            debug_no_hartree: false,
            debug_cutoff_scale: 1.,
            root: 0,
        }).unwrap();
    assert!(output.converged);
    found
}

fn check_bond_pushed_apart(found: &Forces) {
    // The ground state pulls the stretched bond in, the repulsive state pushes it out, and the
    // excited-state force differs from the ground state's by the relaxed excitation.
    assert!(found.ground_forces[1][2] < -0.01, "{:?}", found.ground_forces);
    assert!(found.forces[1][2] > 0.05, "{:?}", found.forces);
    assert!((found.forces[0][2] + found.forces[1][2]).abs() < 1e-8);
    let transverse: f64 = [0, 1]
        .iter()
        .flat_map(|&k| [found.forces[0][k].abs(), found.forces[1][k].abs()])
        .sum();
    assert!(transverse < 1e-8, "{transverse}");
    // The Lagrangian is stationary: the energy-weighted density is symmetric (root and
    // Z-vector) and the kernel matrix is.
    assert!(found.asymmetry.0 < 1e-9 && found.asymmetry.1 < 1e-9, "{:?}", found.asymmetry);
    assert!(found.kernel_asymmetry < 1e-9);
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
    assert!(found.omega > 0. && found.omega < singlet_gap + 0.5, "{}", found.omega);
}
