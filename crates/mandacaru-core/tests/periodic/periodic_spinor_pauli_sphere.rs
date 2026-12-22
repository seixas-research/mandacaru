//! The exact sphere exchange-correlation of a full-vector (no time reversal) spinor crystal.
//!
//! A magnetic spinor crystal carries the four Pauli channels `[n, m_x, m_y, m_z]` of the projected
//! density matrix of each atom, and its spheres' exchange-correlation is the noncollinear one of
//! the same point reduction the grid takes ([`mandacaru_paw::onecenter_xc::SphereXc::evaluate_pauli`]),
//! taken as a remainder against the dataset's unpolarized reference. Gates (FM Ni on `pbe-fr`,
//! `SZ`, two atoms in the simple cubic cell in a displaced atom, 2 x 2 x 1 mesh):
//!
//! * the crystal reports no linearization (the spheres are exact) and keeps a moment;
//! * at zero magnetization the Pauli sphere is the unpolarized exact one (energy and charge
//!   operator), the magnetization operators vanish;
//! * the energy falls when the second atom is displaced along +z, and the analytic force on it points
//!   that way (a second test), the forces sum to zero up to the grid's egg-box.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic periodic_spinor_pauli_sphere -- --nocapture --test-threads=1`.
use crate::periodic_reduced_mesh_support;

use mandacaru_periodic::{response::Response, sphere_hartree::SphereHartree};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;
use periodic_reduced_mesh_support::{
    build_confined, context, solve, tight, Cell, Points, HARTREE_EV,
};
use std::time::Instant;

/// Two Ni in the simple cubic cell (bcc-like), the second one moved `shift` Bohr along z.
fn displaced_nickel(shift: f64) -> Cell {
    let a = 5.65;
    Cell {
        library: "pbe-fr",
        functional: "pbe",
        symbols: vec!["Ni", "Ni"],
        lattice: Matrix3::from_diagonal(&Vector3::new(a, a, a)),
        grid: [12; 3],
        fractional: vec![[0., 0., 0.], [0.5, 0.5, 0.5 + shift / a]],
        spinor: true,
        spin: false,
        moments: Some(vec![0.8, 0.8]),
        charge: None,
        hubbard_u: None,
        mesh: ([2, 2, 1], true),
    }
}

#[test]
fn a_magnetic_spinor_has_exact_pauli_spheres_and_the_displacement_lowers_the_energy() {
    let started = Instant::now();
    let ctx = context();
    let cell = displaced_nickel(0.3);
    let straight = displaced_nickel(0.);
    let (_, crystal) = build_confined(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
        Some(2.0),
    );
    assert!(crystal.spinor && !crystal.time_reversal);
    let mut options = tight();
    options.width = 0.1 / HARTREE_EV;
    options.density_tolerance = 1e-6;
    options.tolerance = 1e-8;
    let result = solve(&crystal, &options);
    println!("  [scf] {:.1} s", started.elapsed().as_secs_f64());
    assert_eq!(
        result.sphere_linearization, None,
        "the spheres of a magnetic spinor are exact"
    );
    assert!(
        result.magnetization.abs() > 0.5,
        "moment {}",
        result.magnetization
    );
    let report = result.sphere.as_ref().expect("the sphere report");
    assert_eq!(
        report.state.len(),
        4 * crystal.description.as_ref().unwrap().datasets.len()
    );
    assert_eq!(report.operators.len(), 1);
    assert_eq!(report.operators[0].nrows(), 2 * crystal.p);

    // Zero magnetization: the Pauli sphere is the unpolarized exact one.
    let description = crystal.description.as_ref().unwrap();
    let pauli = SphereHartree::build(&ctx, description, Some("pbe"), 4, &cell.lattice).unwrap();
    let plain = SphereHartree::build(&ctx, description, Some("pbe"), 1, &cell.lattice).unwrap();
    let mut at = report.state.clone();
    for (index, block) in at.iter_mut().enumerate() {
        if index % 4 != 0 {
            block.iter_mut().for_each(|z| *z = Complex::new(0., 0.));
        }
    }
    let charge: Vec<Vec<Complex<f64>>> = at.iter().step_by(4).cloned().collect();
    let four = pauli.evaluate(&ctx, crystal.p, &at).unwrap();
    let one = plain.evaluate(&ctx, crystal.p, &charge).unwrap();
    println!("  xc {:.12} vs {:.12} Ha", four.xc, one.xc);
    assert!(
        (four.xc - one.xc).abs() < 1e-12 * (1. + one.xc.abs()),
        "xc energy"
    );
    assert!((four.hartree - one.hartree).abs() < 1e-12 * (1. + one.hartree.abs()));
    let worst = four.xc_operators[0]
        .iter()
        .zip(one.xc_operators[0].iter())
        .fold(0f64, |m, (a, b)| m.max((a - b).norm()));
    assert!(worst < 1e-10, "charge operator miss {worst:e}");
    for operator in &four.xc_operators[1..] {
        assert!(
            operator.iter().all(|z| z.norm() < 1e-10),
            "m operator at m = 0"
        );
    }

    // The undisplaced cell, for the sign of the restoring force: it is the energy that falls.
    let (_, ideal) = build_confined(
        &ctx,
        &straight.lattice,
        &straight,
        Points::Reduced { symmetry: true },
        Some(2.0),
    );
    let rest = solve(&ideal, &options);
    let rise = result.free_energy - rest.free_energy;
    println!(
        "  E(displaced) - E(straight) = {rise:.6e} Ha ({:.1} s)",
        started.elapsed().as_secs_f64()
    );
    // Displacing the second atom along +z lowers the energy: the force on it points along +z
    // (`..._force_follows_the_energy_fall`).
    assert!(rise < -1e-3, "E(displaced) - E(straight) = {rise:e}");
}

/// The force of the displaced cell restores toward the lower energy of the test above (the
/// displaced atom is pushed along +z), the two atoms' forces are opposite, and their sum vanishes
/// up to the grid's egg-box.
#[test]
fn a_magnetic_spinor_force_follows_the_energy_fall() {
    let ctx = context();
    let mut cell = displaced_nickel(0.3);
    cell.mesh = ([2, 2, 1], true);
    let (_, crystal) = build_confined(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
        Some(2.0),
    );
    let mut options = tight();
    options.width = 0.1 / HARTREE_EV;
    options.density_tolerance = 1e-5;
    options.tolerance = 1e-6;
    let started = Instant::now();
    let result = solve(&crystal, &options);
    println!(
        "  [scf] {} iterations {:.1} s",
        result.history.len(),
        started.elapsed().as_secs_f64()
    );
    let forces = Response::new(&crystal)
        .expect("engine")
        .forces(&crystal, &result)
        .expect("forces");
    println!(
        "  forces {forces:?} ({:.1} s)",
        started.elapsed().as_secs_f64()
    );
    assert!(
        forces[1][2] > 1e-3 && forces[0][2] * forces[1][2] < 0.,
        "the force does not push the displaced atom along +z: {forces:?}"
    );
    for axis in 0..3 {
        let sum = forces[0][axis] + forces[1][axis];
        assert!(
            sum.abs() < 0.2 * forces[1][2].abs().max(forces[0][2].abs()),
            "net force {sum:e} along {axis}"
        );
    }
}

/// One Ni in a simple cubic cell of edge `a` Bohr, `c_over_a` taller along z so the stress is not
/// isotropic.
fn single_nickel(a: f64, c_over_a: f64) -> Cell {
    Cell {
        library: "pbe-fr",
        functional: "pbe",
        symbols: vec!["Ni"],
        lattice: Matrix3::from_diagonal(&Vector3::new(a, a, a * c_over_a)),
        grid: [8, 8, 8],
        fractional: vec![[0., 0., 0.]],
        spinor: true,
        spin: false,
        moments: Some(vec![0.8]),
        charge: None,
        hubbard_u: None,
        mesh: ([2, 2, 2], true),
    }
}

/// The stress of the Pauli spheres is symmetric, and a compressed cell pushes outward: the energy
/// falls as the cell expands, so the trace of its strain gradient is negative.
#[test]
fn a_magnetic_spinor_stress_is_symmetric_and_pushes_a_compressed_cell_outward() {
    let ctx = context();
    let mut options = tight();
    options.width = 0.1 / HARTREE_EV;
    options.density_tolerance = 1e-5;
    options.tolerance = 1e-6;
    let mut cell = single_nickel(3.8, 1.05);
    cell.mesh = ([1, 1, 1], true);
    let (_, crystal) = build_confined(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
        Some(3.0),
    );
    assert!(crystal.spinor && !crystal.time_reversal);
    let result = solve(&crystal, &options);
    let g = Response::new(&crystal)
        .expect("engine")
        .stress(&crystal, &result)
        .expect("stress")
        .gradient;
    println!("  stress {g:?}, M {}", result.magnetization);
    let peak = g.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    assert!(peak > 1e-3, "stress is trivial ({peak:e})");
    for i in 0..3 {
        for j in 0..i {
            assert!(
                (g[i][j] - g[j][i]).abs() < 1e-6 * peak,
                "stress not symmetric at ({i},{j}): {g:?}"
            );
        }
    }
    assert!(
        g[0][0] + g[1][1] + g[2][2] < 0.,
        "a compressed cell must push outward: {g:?}"
    );
}
