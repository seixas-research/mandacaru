//! A spinor meta-GGA crystal under tetrahedron smearing. The SCF of a meta-GGA starts from the
//! kinetic density of the scalar orbitals of the core Hamiltonian: `m` levels per point, each a
//! spin pair, while the bands of a spinor crystal are `2 m` spinors that each hold one electron.
//! The occupation routine must take the number of levels from the levels it is given and the
//! degeneracy from its caller, so the guess and the bands both count the electrons of the cell.
//! The guess itself is internal: the test runs its route (the SCF starts from it) and checks
//! that the SCF converges, and that the occupations of the bands count the electrons and stay
//! within the degeneracy of a spinor level.
//! The case is silicon (`pbe-fr`, r2SCAN) with its second atom moved off its site, on the
//! 2 x 2 x 2 Gamma-centered mesh (each of its eight points is its own `-k`). Needs
//! `MANDACARU_PAW_PATH`.
use crate::periodic_reduced_mesh_support::{build, context, silicon, Points, HARTREE_EV};

use mandacaru_periodic::{spectrum::Smearing, Options};

#[test]
fn a_spinor_meta_gga_crystal_converges_under_tetrahedron_smearing_with_its_electrons() {
    let ctx = context();
    let cell = silicon("pbe-fr", "r2scan", true, 8, 0.08);
    let crystal = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: false },
    );
    assert!(crystal.spinor && crystal.time_reversal);
    let options = Options {
        smearing: Smearing::Tetrahedron,
        width: 0.1 / HARTREE_EV,
        tolerance: 1e-6,
        density_tolerance: 1e-4,
        max_iterations: 100,
        ..Default::default()
    };
    let result = crystal.solve(&options).unwrap();
    assert!(result.converged, "the SCF did not converge");

    // The band capacity: every point carries the `2 m` spinor levels of the crystal, each holding
    // one electron, and the cell's electrons fit.
    let bands = crystal.bands();
    assert_eq!(bands, 2 * crystal.m);
    assert!(result.eigenvalues.iter().all(|e| e.len() == bands));
    let weight: f64 = crystal.points.iter().map(|p| p.weight).sum();
    let capacity = crystal.degeneracy() * bands as f64 * weight;
    assert!(
        crystal.electrons < capacity,
        "{} electrons in {capacity} places",
        crystal.electrons
    );

    // The electron count: the occupations summed over the points with their weights.
    let counted: f64 = crystal
        .points
        .iter()
        .zip(&result.occupations)
        .map(|(p, occupations)| p.weight * occupations.iter().sum::<f64>())
        .sum();
    let (least, most) = result
        .occupations
        .iter()
        .flatten()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &f| {
            (lo.min(f), hi.max(f))
        });
    println!(
        "{} irreducible points, {bands} bands, {} electrons counted as {counted:.12}, \
         occupations from {least:.3e} to {most:.12}",
        crystal.points.len(),
        crystal.electrons
    );
    assert!(
        (counted - crystal.electrons).abs() < 1e-8,
        "{counted} electrons against {}",
        crystal.electrons
    );
    // The degeneracy: a spinor level holds one electron, so no occupation may exceed it (the count
    // above holds for any degeneracy per level, a factor of two included). The weights of the
    // Bloechl-corrected tetrahedron method stray slightly outside `[0, degeneracy]`: measured
    // -7.3e-8 below, none above; the slack is fourteen times that and far below the factor of two
    // it must catch.
    // The bound is the literal 1, not `Crystal::degeneracy()`, which the occupations come from.
    let slack = 1e-6;
    assert_eq!(crystal.degeneracy(), 1.);
    assert!(
        least >= -slack && most <= 1. + slack,
        "occupations from {least:.3e} to {most:.12} for a spinor level"
    );
}
