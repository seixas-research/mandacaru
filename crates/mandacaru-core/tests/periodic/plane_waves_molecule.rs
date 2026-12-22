//! A molecule alone in a box (`PeriodicSetup::with_open_boundaries`): the Coulomb kernel of the
//! Hartree solve, of the Gaussian ions, of the compensation terms and of the forces is truncated at
//! half the shortest lattice translation, so the periodic sums are the electrostatics of the open
//! space. H2 on the Gamma point alone: bound against two H atoms, the force restores a stretched
//! bond, and the energy does not move when the box grows.

use crate::setup_support;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    setup::{parse::create_medium_setup, PeriodicSetup},
    solver::open::cluster_shift,
    Crystal, Options,
};
use nalgebra::Matrix3;

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 7.;
/// The cutoff of the box-size comparison: the energy at a fixed cutoff moves with the box through the
/// discrete set of plane waves, so it is compared where that is small.
const FINE: f64 = 12.;

/// Hydrogen atoms on the `z` axis of a cubic box of `side` Bohr, `separation` Bohr apart (one atom
/// of moment one when `separation` is `None`).
fn hydrogen(
    ctx: &Context,
    side: f64,
    separation: Option<f64>,
    open: bool,
    cutoff: f64,
) -> (PeriodicSetup, Crystal<f64>) {
    let mut spec = setup_support::silicon();
    spec.library = "lda-sr";
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    match separation {
        Some(d) => {
            spec.symbols = vec!["H", "H"];
            spec.fractional = vec![
                [0.5, 0.5, 0.5 - 0.5 * d / side],
                [0.5, 0.5, 0.5 + 0.5 * d / side],
            ];
            spec.moments = vec![0.; 2];
        }
        None => {
            spec.symbols = vec!["H"];
            spec.fractional = vec![[0.5; 3]];
            spec.moments = vec![1.];
            spec.spin = true;
        }
    }
    let (input, datasets) = spec.input(ctx);
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let setup = if open {
        setup.with_open_boundaries().unwrap()
    } else {
        setup
    };
    let medium = setup.medium_in::<f64>(ctx).unwrap();
    (setup, medium)
}

fn solve(
    setup: &PeriodicSetup,
    medium: &Crystal<f64>,
    forces: bool,
    cutoff: f64,
) -> PlaneWaveResult<f64> {
    let options = Options {
        tolerance: 1e-6,
        density_tolerance: 1e-4,
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    };
    let request = Request {
        cutoff,
        bands: Some(2),
        forces,
        stress: false,
    };
    let result = plane_waves::solve(setup, medium, &request, &options).unwrap();
    assert!(result.converged);
    result
}

#[test]
fn h2_in_an_open_box_is_bound_against_two_spin_polarized_atoms() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = hydrogen(&ctx, 16., Some(1.45), true, CUTOFF);
    let molecule = solve(&setup, &medium, false, CUTOFF).energy;
    let (setup, medium) = hydrogen(&ctx, 16., None, true, CUTOFF);
    let atom = solve(&setup, &medium, false, CUTOFF).energy;
    println!(
        "H2 {molecule:.6} Ha, H atom {atom:.6} Ha: binding {:.3} eV",
        (2. * atom - molecule) * EV
    );
    assert!(molecule < 2. * atom - 0.05, "{molecule} against {atom}");
}

#[test]
fn the_force_on_a_stretched_bond_restores_it_and_the_pair_sums_to_zero() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = hydrogen(&ctx, 16., Some(1.9), true, CUTOFF);
    let forces = solve(&setup, &medium, true, CUTOFF).forces.unwrap();
    println!("forces on a stretched H2 (1.9 Bohr): {forces:?}");
    // The first atom sits at the lower z: a restoring force pulls it up, the second down.
    assert!(forces[0][2] > 0.02 && forces[1][2] < -0.02);
    assert!((forces[0][2] + forces[1][2]).abs() < 5e-3);
    assert!(forces[0][0].abs() < 1e-3 && forces[0][1].abs() < 1e-3);
}

#[test]
fn the_energy_of_h2_does_not_move_when_the_box_grows() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let small = {
        let (setup, medium) = hydrogen(&ctx, 16., Some(1.45), true, FINE);
        solve(&setup, &medium, false, FINE).energy
    };
    let large = {
        let (setup, medium) = hydrogen(&ctx, 18., Some(1.45), true, FINE);
        solve(&setup, &medium, false, FINE).energy
    };
    println!("H2 open box: 16 Bohr {small:.7}, 18 Bohr {large:.7} Ha");
    // Measured 1.5e-4 Ha at this cutoff (5.3e-4 at 7 Ha, 4.1e-5 at 14 Ha): the noise of a different
    // discrete plane-wave set per box, which the electrostatics does not add to.
    assert!((small - large).abs() < 4e-4, "{small} {large}");
}

#[test]
fn a_cluster_has_no_stress_and_no_k_mesh() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium) = hydrogen(&ctx, 16., Some(1.45), true, CUTOFF);
    let request = Request {
        cutoff: CUTOFF,
        bands: Some(2),
        forces: false,
        stress: true,
    };
    let refused = plane_waves::solve(&setup, &medium, &request, &Options::default());
    assert!(refused.err().unwrap().to_string().contains("no stress"));
    let mut spec = setup_support::silicon();
    spec.mesh = [2, 2, 2];
    spec.reduce = false;
    let (input, datasets) = spec.input(&ctx);
    let mesh = create_medium_setup(&ctx, input, datasets).unwrap();
    assert!(mesh.with_open_boundaries().is_err());
}

#[test]
fn a_box_under_the_extent_of_the_charge_is_refused_by_name() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut spec = setup_support::silicon();
    spec.lattice = Matrix3::identity() * 7.;
    spec.grid = [24, 24, 24];
    spec.symbols = vec!["H", "H"];
    spec.fractional = vec![[0.5, 0.5, 0.4], [0.5, 0.5, 0.6]];
    spec.moments = vec![0.; 2];
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let refused = setup.with_open_boundaries().err().unwrap().to_string();
    assert!(
        refused.contains("must vanish at the faces") && refused.contains("use a box of at least")
    );
}

/// A carbon atom without spin in the middle of a cubic box of `side` Bohr: the superposed atomic
/// charge, open or periodic.
fn carbon(ctx: &Context, side: f64, open: bool, cutoff: f64) -> Crystal<f64> {
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "pbe";
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.symbols = vec!["C"];
    spec.fractional = vec![[0.5; 3]];
    spec.moments = vec![0.];
    let (input, datasets) = spec.input(ctx);
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let setup = if open {
        setup.with_open_boundaries().unwrap()
    } else {
        setup
    };
    setup.medium_in::<f64>(ctx).unwrap()
}

#[test]
fn the_cluster_is_moved_to_the_middle_of_its_box_by_whole_grid_steps() {
    let shape = [20, 24, 30];
    // In the middle already: no shift. On the origin, or split over the faces: half a box.
    assert_eq!(cluster_shift(shape, &[[0.5; 3]]), [0, 0, 0]);
    assert_eq!(cluster_shift(shape, &[[0.; 3]]), [10, 12, 15]);
    assert_eq!(
        cluster_shift(shape, &[[0.95, 0.5, 0.5], [0.05, 0.5, 0.5]]),
        [10, 0, 0]
    );
    // A pair of atoms about the middle along `z` is centered, whatever the order they are listed in.
    let pair = [[0.5, 0.5, 0.4], [0.5, 0.5, 0.6]];
    assert_eq!(cluster_shift(shape, &pair), [0, 0, 0]);
    assert_eq!(cluster_shift(shape, &[pair[1], pair[0]]), [0, 0, 0]);
}

#[test]
fn the_electrostatics_of_an_atom_in_a_box_is_that_of_open_space_in_a_small_box_too() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 6.;
    // A neutral spherical charge has no multipole, so its periodic electrostatics is the open-space
    // one up to the overlap of the charge with its own images: the two are the same number at every
    // box. The kernel cut at half the box lost the repulsion of the density's tail with its far
    // side, and fell below the periodic value by a tenth of a milli-Hartree at the smaller box.
    let mut gaps = vec![];
    for side in [7., 12.] {
        let open = carbon(&ctx, side, true, cutoff)
            .atomic_electrostatic_energy()
            .unwrap();
        let periodic = carbon(&ctx, side, false, cutoff)
            .atomic_electrostatic_energy()
            .unwrap();
        println!("C atom, box {side} Bohr: open {open:.9}, periodic {periodic:.9} Ha");
        gaps.push(open - periodic);
    }
    println!("gaps {gaps:?}");
    assert!(gaps.iter().all(|g| g.abs() < 1e-5), "{gaps:?}");
}

#[test]
fn the_energy_of_a_hydrogen_atom_in_a_small_box_is_that_of_the_periodic_route() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // The plane-wave set of a box is the same for the open and the periodic route, so their
    // difference is the electrostatics alone: the atom is a neutral spherical charge, whose energy in
    // a periodic cell is its open-space one up to the overlap with its own images.
    let mut gaps = vec![];
    let mut open_energies = vec![];
    for side in [12., 14.] {
        let (setup, medium) = hydrogen(&ctx, side, None, true, CUTOFF);
        let open = solve(&setup, &medium, false, CUTOFF).energy;
        let (setup, medium) = hydrogen(&ctx, side, None, false, CUTOFF);
        let periodic = solve(&setup, &medium, false, CUTOFF).energy;
        println!("H atom, box {side} Bohr: open {open:.8}, periodic {periodic:.8} Ha");
        gaps.push(open - periodic);
        open_energies.push(open);
    }
    println!(
        "gaps {gaps:?}, open 12 - open 14 {:.3e}",
        open_energies[0] - open_energies[1]
    );
    assert!(gaps.iter().all(|g| g.abs() < 2e-5), "{gaps:?}");
}
