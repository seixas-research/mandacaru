//! The spinor Kohn-Sham state of a molecule on a spin-orbit PAW-LCAO set (`lda-fr`, HBr, SZ):
//!
//! * the molecule in a box, on its own isolated grid, against the crystal engine of the same
//!   setup at one k-point (Gamma): the spin-orbit energy of the converged states agrees (it is a
//!   one-center term of the state, so the two Poisson boundaries barely enter: measured -8.692e-4
//!   against -8.674e-4 Ha, 0.2 percent; the total energies differ by the isolated and periodic
//!   electrostatics and by the ion-ion constant the molecular energy leaves out);
//! * the analytic force along the bond against the central difference of two energies of the
//!   same molecule.
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support::{cells_of, molecular_integrals, Primitive};

use mandacaru_math::Context;
use mandacaru_molecular::{spinor_dft::spin_orbit_term, MolecularIntegrals, ScfOptions};
use mandacaru_periodic::{setup::PeriodicSetup, solver::Options};
use nalgebra::Matrix3;

const BOND: f64 = 2.67;

/// HBr along x in a cubic box of about 8 Bohr at 0.25 A, the hydrogen displaced by `shift` Bohr.
fn hydrogen_bromide(ctx: &Context, shift: f64) -> PeriodicSetup {
    let bohr = 1. / 0.529177210903;
    let spacing = 0.25 * bohr;
    let nodes = (8f64 * bohr / spacing).round() as usize;
    let side = nodes as f64 * spacing;
    let atoms = [
        ("Br", [-0.5 * BOND, 0.1, 0.]),
        ("H", [0.5 * BOND + shift, 0.1, 0.]),
    ];
    let cell = Primitive {
        lattice: Matrix3::from_diagonal_element(side),
        shape: [nodes; 3],
        atoms: atoms
            .iter()
            .map(|(symbol, x)| (*symbol, std::array::from_fn(|a| 0.5 + x[a] / side)))
            .collect(),
    };
    cells_of(ctx, "lda-fr", true, &cell, 1, [0.; 3])
}

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-9,
        max_iterations: 200,
        ..Default::default()
    }
}

/// The spinor Kohn-Sham total energy (Ha: electrons, nuclear repulsion, entropy), the spin-orbit energy and the force on the hydrogen along x.
fn molecule(integrals: &MolecularIntegrals) -> (f64, f64, f64) {
    let state = integrals.spinor_kohn_sham("lda", 8, &options()).unwrap();
    assert!(state.converged);
    let term = spin_orbit_term(integrals)
        .unwrap()
        .expect("a spin-orbit term");
    let so = (&state.densities[0] * &term).trace().re;
    let gradient = integrals.spinor_gradient(&state).unwrap();
    (
        state.electronic_energy + integrals.nuclear + state.entropy_energy,
        so,
        -gradient.total.as_slice()[3],
    )
}

#[test]
fn the_molecule_and_the_gamma_crystal_hold_the_same_spin_orbit_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let setup = hydrogen_bromide(&ctx, 0.);
    let isolated = molecular_integrals(&ctx, &setup);
    let (energy, so, _) = molecule(&isolated);
    let crystal = setup.build(&ctx).unwrap();
    let result = crystal
        .solve(&Options {
            tolerance: 1e-10,
            density_tolerance: 1e-8,
            max_iterations: 200,
            width: 1e-3,
            ..Default::default()
        })
        .unwrap();
    assert!(result.converged);
    let crystal_so = result
        .spin_orbit_energy
        .expect("a spinor crystal reports it");
    println!(
        "HBr: molecule E {energy:.8} Ha, E_so {so:.6e} Ha; Gamma crystal E {:.8} Ha, E_so {crystal_so:.6e} Ha",
        result.energy
    );
    assert!(so.abs() > 1e-5, "the term is not exercised: {so:e}");
    assert!(
        (so - crystal_so).abs() < 0.01 * so.abs(),
        "{so:e} {crystal_so:e}"
    );
}

#[test]
fn the_spin_orbit_force_is_the_central_difference_of_two_energies() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let step = 0.02;
    let (_, _, analytic) = molecule(&molecular_integrals(&ctx, &hydrogen_bromide(&ctx, 0.)));
    let (up, _, _) = molecule(&molecular_integrals(&ctx, &hydrogen_bromide(&ctx, step)));
    let (down, _, _) = molecule(&molecular_integrals(&ctx, &hydrogen_bromide(&ctx, -step)));
    let central = -(up - down) / (2. * step);
    println!(
        "HBr: force on H {analytic:.6e} (analytic), {central:.6e} (central difference) Ha/Bohr"
    );
    assert!(analytic.abs() > 1e-3);
    // Measured 9.5861e-2 against 9.5917e-2 Ha/Bohr (0.06 percent: the step's O(h^2) term and the
    // grid's egg-box); the gate is 0.2 percent.
    assert!(
        (analytic - central).abs() < 2e-3 * analytic.abs(),
        "{analytic:e} {central:e}"
    );
}
