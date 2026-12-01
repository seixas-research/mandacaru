//! `symmetry="time_reversal"`: no operation is kept, but `k` and `-k` are paired, which halves the
//! mesh of a collinear magnet (a scalar collinear Hamiltonian is real in each channel, so the
//! pairing is exact) and reproduces the whole mesh listed point by point.
//!
//! * Antiferromagnetic plaquette: free energy, forces and stress of the halved mesh against the
//!   whole mesh, and no operation kept.
//! * A DFT+U magnet: the shell occupations of the halved mesh are completed by time reversal, so
//!   the energy, `E_U`, the occupations and the shell moments are the whole mesh's.
//! * A meta-GGA magnet: its kinetic-energy density is the same at `k` and `-k`, so the energy,
//!   the density and the kinetic density are the whole mesh's.
//!
//! What the pairing refuses is in `setup_parse.rs`. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_reduced_mesh_support;

use mandacaru_periodic::{setup::parse::CollinearReduction, Options};
use nalgebra::{Matrix3, Vector3};
use periodic_reduced_mesh_support::{
    build_collinear, context, derivatives, miss, plaquette, solve, staggering, tight, Cell, Points,
    ANTIFERROMAGNET, DERIVATIVE_GATE, ENERGY_GATE, FERROMAGNET, HARTREE_EV, MOMENT_GATE,
};
use std::time::Instant;

/// The 3d request of the +U cells: Dudarev, `U - J = 4 eV`.
const CU_D: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0}}"#;

/// CuH with one electron removed and a moment seeded on Cu, H off the axis (no inversion), on
/// the 2 x 2 x 1 mesh of Monkhorst-Pack points (shifted, so `k` and `-k` are two points: 4 to 2).
fn copper_hydride_hole() -> Cell {
    Cell {
        library: "pbe-sr",
        functional: "pbe",
        symbols: vec!["Cu", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(8., 8., 8.)),
        grid: [16; 3],
        fractional: vec![[0., 0., 0.], [0.04, 0.04, 0.35]],
        spinor: false,
        spin: true,
        moments: Some(vec![1., 0.]),
        charge: Some(1.),
        hubbard_u: Some((CU_D, vec![[1.0, 0.7]])),
        mesh: ([2, 2, 1], false),
    }
}

fn paired() -> CollinearReduction {
    CollinearReduction {
        time_reversal: true,
    }
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn time_reversal_on_a_mesh_without_symmetry_halves_the_mesh_of_a_collinear_magnet() {
    let started = Instant::now();
    let ctx = context();
    let cell = plaquette(ANTIFERROMAGNET);
    let build =
        |points, collinear| build_collinear(&ctx, &cell.lattice, &cell, points, None, collinear).1;
    // The whole mesh is listed point by point, which the pairing refuses (explicit k points).
    let whole = build(Points::Whole, CollinearReduction::default());
    let off = build(
        Points::Reduced { symmetry: false },
        CollinearReduction::default(),
    );
    let halved = build(Points::Reduced { symmetry: false }, paired());
    println!(
        "{} points whole; symmetry off {}; symmetry off with time reversal {}",
        whole.points.len(),
        off.points.len(),
        halved.points.len()
    );
    // Off by default: the magnet's mesh is whole. Allowed: halved (the zone center is its own
    // partner), with no operation kept.
    assert_eq!(off.points.len(), whole.points.len());
    assert_eq!(halved.points.len(), whole.points.len().div_ceil(2));
    assert!(halved.permutations.is_empty());
    let (rw, rh) = (solve(&whole, &tight()), solve(&halved, &tight()));
    let energy = (rw.free_energy - rh.free_energy).abs();
    let ((fw, sw), (fh, sh)) = (derivatives(&whole, &rw), derivatives(&halved, &rh));
    let (force_miss, stress_miss) = (miss(&fw, &fh), miss(&sw, &sh));
    println!(
        "|dE| {energy:.3e} Ha; forces miss {force_miss:.3e}; stress miss {stress_miss:.3e}; \
         staggering {:.6} {:.6}; {:.1} s",
        staggering(&whole, &rw),
        staggering(&halved, &rh),
        started.elapsed().as_secs_f64()
    );
    assert!(energy < ENERGY_GATE, "free energy {energy:e}");
    assert!(force_miss < DERIVATIVE_GATE, "force {force_miss:e}");
    assert!(stress_miss < DERIVATIVE_GATE, "stress {stress_miss:e}");
}

/// `symmetry="time_reversal"` with DFT+U: the shell occupations of the halved mesh are completed
/// by time reversal (`hubbard_symmetry`), so the energy, `E_U`, the occupations and the shell
/// moments are the whole mesh's.
#[test]
fn time_reversal_on_a_plus_u_magnet_matches_the_whole_mesh() {
    let started = Instant::now();
    let ctx = context();
    let cell = copper_hydride_hole();
    let build =
        |points, collinear| build_collinear(&ctx, &cell.lattice, &cell, points, None, collinear).1;
    // The whole mesh is the reference, listed point by point (which the pairing refuses).
    let whole = build(Points::Whole, CollinearReduction::default());
    let halved = build(Points::Reduced { symmetry: false }, paired());
    assert_eq!((whole.points.len(), halved.points.len()), (4, 2));
    assert!(halved.permutations.is_empty());
    let options = Options {
        width: 0.1 / HARTREE_EV,
        ..tight()
    };
    let (rw, rh) = (solve(&whole, &options), solve(&halved, &options));
    let energy = (rw.free_energy - rh.free_energy).abs();
    let hubbard = (rw.hubbard_energy.unwrap() - rh.hubbard_energy.unwrap()).abs();
    let occupations = rw
        .hubbard
        .as_ref()
        .unwrap()
        .occupations
        .iter()
        .zip(&rh.hubbard.as_ref().unwrap().occupations)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).norm()))
        .fold(0f64, f64::max);
    let moments = worst(
        &periodic_reduced_mesh_support::shell_moments(&whole, &rw),
        &periodic_reduced_mesh_support::shell_moments(&halved, &rh),
    );
    println!(
        "|dE| {energy:.3e} Ha, |dE_U| {hubbard:.3e} Ha (E_U {:.6}), occupations {occupations:.3e}, \
         shell moments {moments:.3e}; cell moment {:.4}; {:.1} s",
        rw.hubbard_energy.unwrap(),
        rw.magnetization,
        started.elapsed().as_secs_f64()
    );
    assert!(rw.hubbard_energy.unwrap() > 1e-3, "the shell is no signal");
    assert!(rw.magnetization > 0.1, "the state must be polarized");
    assert!(energy < ENERGY_GATE, "free energy {energy:e}");
    assert!(hubbard < ENERGY_GATE, "E_U {hubbard:e}");
    assert!(occupations < 1e-8, "occupations {occupations:e}");
    assert!(moments < MOMENT_GATE, "shell moments {moments:e}");
}

/// `symmetry="time_reversal"` with a meta-GGA magnet: the kinetic-energy density is the same at
/// `k` and `-k`, so the halved mesh gives the whole mesh's energy, density and kinetic density.
#[test]
fn time_reversal_on_a_meta_gga_magnet_matches_the_whole_mesh() {
    let started = Instant::now();
    let ctx = context();
    let mut cell = plaquette(FERROMAGNET);
    cell.library = "pbe-sr";
    cell.functional = "r2scan";
    // Shifted 2 x 2 x 2: every k has its -k as another point, so the pairing is 8 to 4.
    cell.mesh = ([2, 2, 2], false);
    let build =
        |points, collinear| build_collinear(&ctx, &cell.lattice, &cell, points, None, collinear).1;
    let whole = build(Points::Whole, CollinearReduction::default());
    let halved = build(Points::Reduced { symmetry: false }, paired());
    assert_eq!(
        (whole.points.len(), halved.points.len()),
        (8, 4),
        "8 points, 4 once k and -k are paired"
    );
    let (rw, rh) = (solve(&whole, &tight()), solve(&halved, &tight()));
    let energy = (rw.free_energy - rh.free_energy).abs();
    let density = worst(rw.density.as_slice(), rh.density.as_slice());
    let (tw, th) = (
        rw.kinetic_density
            .as_ref()
            .expect("a meta-GGA kinetic density"),
        rh.kinetic_density
            .as_ref()
            .expect("a meta-GGA kinetic density"),
    );
    let kinetic = worst(tw.as_slice(), th.as_slice());
    println!(
        "|dE| {energy:.3e} Ha, density {density:.3e}, kinetic density {kinetic:.3e} (peak \
         {:.3e}); cell moment {:.4}; {:.1} s",
        tw.as_slice().iter().fold(0f64, |m, v| m.max(v.abs())),
        rw.magnetization,
        started.elapsed().as_secs_f64()
    );
    assert!(rw.magnetization > 0.5, "the state must be ferromagnetic");
    assert!(energy < ENERGY_GATE, "free energy {energy:e}");
    assert!(density < 1e-8, "density {density:e}");
    assert!(kinetic < 1e-8, "kinetic density {kinetic:e}");
}
