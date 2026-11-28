//! RD4.1: a magnetic spinor crystal on the k mesh the setup reduces by its magnetic space group.
//!
//! The setup keeps the operations of the cell that map the moments onto themselves, either alone
//! (unitary) or combined with time reversal (anti-unitary, `Operations::anti_unitary`), and the
//! SCF symmetrizes the charge, the magnetization (rotated as an axial vector, reversed by `T`) and
//! the multipoles over that group. Gates (semilocal PBE, `pbe-fr`, SZ):
//!
//! * the classification: FM bcc Fe keeps 4/mm'm' (8 unitary + 8 anti-unitary), AFM bcc Fe a pure
//!   translation with `T`;
//! * the reduced mesh is the whole mesh: free energy to 1e-10 Ha, forces to 1e-9 Ha/Bohr, stress to
//!   1e-9 Ha, on strained FM Ni (symmorphic), displaced FM FeSi (forces) and FM hcp Co (P6_3/mmc,
//!   the 6_3 screw and the c glide: nonsymmorphic);
//! * the state stays magnetic, so the anti-unitary operations are exercised.
//!
//! The HSE06 half (`magnetic_spinor_reduced_mesh_hybrid`) predates the owner's stop of the hybrid
//! work (2026-11-24) and is kept as it was.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic_spinor_reduced_mesh -- --nocapture --test-threads=1`.
use crate::periodic_reduced_mesh_support;

use mandacaru_periodic::{response::forces, response::stress, Crystal, Options, PeriodicResult};
use nalgebra::{Matrix3, Vector3};
use periodic_reduced_mesh_support::{build, context, solve, tight, Cell, Points, HARTREE_EV};
use std::time::Instant;

/// The largest `|a - b|` over matching entries.
fn worst(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn fm_nickel_cell(functional: &'static str, grid: usize, mesh: ([usize; 3], bool)) -> Cell {
    let a = 6.65 / 2.;
    // Slightly strained along c so the stress tensor has a clear non-zero traceless signal.
    let c = a * 1.03;
    Cell {
        library: "pbe-fr",
        functional,
        symbols: vec!["Ni"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(0., a, c),
            Vector3::new(a, 0., c),
            Vector3::new(a, a, 0.),
        ]),
        grid: [grid; 3],
        fractional: vec![[0., 0., 0.]],
        spinor: true,
        spin: false,
        moments: Some(vec![0.8]),
        charge: None,
        hubbard_u: None,
        mesh,
    }
}

fn afm_iron_cell(grid: usize, mesh: ([usize; 3], bool)) -> Cell {
    let a = 5.42;
    Cell {
        library: "pbe-fr",
        functional: "pbe",
        symbols: vec!["Fe", "Fe"],
        lattice: Matrix3::from_diagonal(&Vector3::new(a, a, a)),
        grid: [grid; 3],
        fractional: vec![[0., 0., 0.], [0.5, 0.5, 0.5]],
        spinor: true,
        spin: false,
        moments: Some(vec![2.2, -2.2]),
        charge: None,
        hubbard_u: None,
        mesh,
    }
}

fn displaced_fm_fesi_cell(functional: &'static str, grid: usize, mesh: ([usize; 3], bool)) -> Cell {
    Cell {
        library: "pbe-fr",
        functional,
        symbols: vec!["Fe", "Si"],
        lattice: Matrix3::from_diagonal(&Vector3::new(6.2, 6.2, 6.8)),
        grid: [grid; 3],
        fractional: vec![[0., 0., 0.], [0.5, 0.5, 0.56]],
        spinor: true,
        spin: false,
        moments: Some(vec![2.2, 0.0]),
        charge: None,
        hubbard_u: None,
        mesh,
    }
}

#[test]
fn magnetic_spinor_setup_classifies_unitary_and_anti_unitary_operations() {
    let ctx = context();
    // Unstrained FM bcc Fe has O_h spatial group (48 ops); magnetization along +z breaks 3-folds
    // and keeps magnetic point group 4/mm'm' (8 unitary + 8 anti-unitary = 16 ops).
    let a = 5.42;
    let fm = Cell {
        library: "pbe-fr",
        functional: "pbe",
        symbols: vec!["Fe"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(-0.5 * a, 0.5 * a, 0.5 * a),
            Vector3::new(0.5 * a, -0.5 * a, 0.5 * a),
            Vector3::new(0.5 * a, 0.5 * a, -0.5 * a),
        ]),
        grid: [12; 3],
        fractional: vec![[0., 0., 0.]],
        spinor: true,
        spin: false,
        moments: Some(vec![2.2]),
        charge: None,
        hubbard_u: None,
        mesh: ([3, 3, 3], true),
    };
    let reduced = build(&ctx, &fm.lattice, &fm, Points::Reduced { symmetry: true });
    let whole = build(&ctx, &fm.lattice, &fm, Points::Whole);
    assert!(reduced.spinor && !reduced.time_reversal);
    assert!(
        reduced.points.len() < whole.points.len(),
        "FM Fe [3,3,3] must shrink ({} vs {})",
        reduced.points.len(),
        whole.points.len()
    );
    let ops = reduced
        .description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .expect("magnetic spinor carries setup operations");
    let flags = ops
        .anti_unitary
        .as_ref()
        .expect("magnetic spinor carries anti_unitary flags");
    assert_eq!(ops.rotations.len(), 16);
    assert_eq!(flags.len(), 16);
    assert_eq!(flags.iter().filter(|&&b| !b).count(), 8);
    assert_eq!(flags.iter().filter(|&&b| b).count(), 8);

    // Save/load JSON roundtrip preserves anti_unitary flags.
    let path = std::env::temp_dir().join(format!(
        "mandacaru-magnetic-spinor-{}.json",
        std::process::id()
    ));
    reduced.save(path.to_str().unwrap()).unwrap();
    let reloaded = Crystal::load(&ctx, path.to_str().unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        reloaded
            .description
            .as_ref()
            .and_then(|d| d.operations.as_ref())
            .and_then(|o| o.anti_unitary.as_ref()),
        Some(flags)
    );

    // AFM BCC Fe (two sublattices +2.2 / -2.2): half-cell translation is anti-unitary (T * t).
    let afm = afm_iron_cell(12, ([2, 2, 2], true));
    let afm_red = build(&ctx, &afm.lattice, &afm, Points::Reduced { symmetry: true });
    let afm_ops = afm_red
        .description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .unwrap();
    let afm_flags = afm_ops.anti_unitary.as_ref().unwrap();
    assert!(afm_flags.contains(&true) && afm_flags.contains(&false));
    let has_tr_translation = afm_ops
        .rotations
        .iter()
        .zip(&afm_ops.atom_maps)
        .zip(afm_flags)
        .any(|((r, map), &anti)| r == &[1, 0, 0, 0, 1, 0, 0, 0, 1] && map == &[1, 0] && anti);
    assert!(
        has_tr_translation,
        "AFM sublattice swap under pure translation must be anti-unitary"
    );
}

/// FM hcp Co (P6_3/mmc, `a` = 2.507 Angstrom, `c` strained 3 percent over the ideal ratio so the
/// stress is not zero), moments along `c`.
fn fm_hcp_cobalt_cell(grid: [usize; 3], mesh: ([usize; 3], bool)) -> Cell {
    let a = 4.738;
    let c = a * (8f64 / 3.).sqrt() * 1.03;
    Cell {
        library: "pbe-fr",
        functional: "pbe",
        symbols: vec!["Co", "Co"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(a, 0., 0.),
            Vector3::new(-0.5 * a, 0.5 * 3f64.sqrt() * a, 0.),
            Vector3::new(0., 0., c),
        ]),
        grid,
        fractional: vec![[1. / 3., 2. / 3., 0.25], [2. / 3., 1. / 3., 0.75]],
        spinor: true,
        spin: false,
        moments: Some(vec![1.6, 1.6]),
        charge: None,
        hubbard_u: None,
        mesh,
    }
}

/// The metallic SCF of these gates: 0.1 eV of smearing, converged far below the gates.
fn metal() -> Options {
    let mut options = tight();
    options.width = 0.1 / HARTREE_EV;
    options.density_tolerance = 1e-8;
    options.tolerance = 1e-10;
    options
}

/// The largest `|a - b|` over the stress tensors, and the largest stress entry of `b`.
fn stress_miss(
    reduced: &Crystal,
    rr: &PeriodicResult,
    whole: &Crystal,
    rw: &PeriodicResult,
) -> (f64, f64) {
    let sr = stress(reduced, rr).expect("reduced magnetic spinor stress");
    let sw = stress(whole, rw).expect("whole magnetic spinor stress");
    let miss = (0..3)
        .flat_map(|i| (0..3).map(move |j| (sr.gradient[i][j] - sw.gradient[i][j]).abs()))
        .fold(0f64, f64::max);
    let peak = sw
        .gradient
        .iter()
        .flatten()
        .fold(0f64, |m, x| m.max(x.abs()));
    (miss, peak)
}

#[test]
fn magnetic_spinor_reduced_mesh_matches_whole_mesh() {
    let started = Instant::now();
    let ctx = context();
    // Strained FM Ni ([2,2,2] shifted): the reduced mesh is the whole mesh, energy and stress.
    // The shifted mesh keeps 4 of the operations (2 anti-unitary), which leave the in-plane tilt
    // of the moment free: there are two stationary states, the tilt along +[110] or -[110]. On a
    // 12^3 grid the whole mesh reaches the -[110] one (1.2e-6 Ha above, the charge the same to
    // 4e-5), so the comparison is made on 16^3, where both runs reach the same state (2026-11-26).
    let ni = fm_nickel_cell("pbe", 16, ([2, 2, 2], false));
    let whole = build(&ctx, &ni.lattice, &ni, Points::Whole);
    let reduced = build(&ctx, &ni.lattice, &ni, Points::Reduced { symmetry: true });
    assert!(!reduced.time_reversal && reduced.spinor);
    assert!(reduced.points.len() < whole.points.len());
    let rw = solve(&whole, &metal());
    let rr = solve(&reduced, &metal());
    let gap = (rw.free_energy - rr.free_energy).abs();
    let mag_gap = (rw.magnetization - rr.magnetization).abs();
    let mag_norm = rr.magnetization.abs();
    let (miss, peak) = stress_miss(&reduced, &rr, &whole, &rw);
    println!(
        "FM Ni PBE spinor: {} whole -> {} reduced pts, E(whole) - E(reduced) = {:.3e} Ha, \
         M whole {:.8} reduced {:.8}, stress peak {peak:.3e} Ha, miss {miss:.2e} Ha ({:.1} s)",
        whole.points.len(),
        reduced.points.len(),
        rw.free_energy - rr.free_energy,
        rw.magnetization,
        rr.magnetization,
        started.elapsed().as_secs_f64(),
    );
    assert!(mag_norm > 0.1, "state must stay magnetic, got {mag_norm}");
    assert!(gap < 1e-10, "energy gap {gap:e}");
    assert!(mag_gap < 1e-5, "magnetization gap {mag_gap:e}");
    assert!(peak > 1e-3, "stress must be non-trivial ({peak:e})");
    assert!(miss < 1e-9, "stress miss {miss:e}");
}

#[test]
fn magnetic_spinor_reduced_mesh_is_whole_mesh_for_a_nonsymmorphic_group() {
    let started = Instant::now();
    let ctx = context();
    let co = fm_hcp_cobalt_cell([10, 10, 16], ([3, 3, 2], true));
    let whole = build(&ctx, &co.lattice, &co, Points::Whole);
    let reduced = build(&ctx, &co.lattice, &co, Points::Reduced { symmetry: true });
    assert!(!reduced.time_reversal && reduced.spinor);
    assert!(reduced.points.len() < whole.points.len());
    // The group keeps an operation that preserves c and moves half a cell along it (the 6_3 screw
    // or the c glide), which no origin shift removes: nonsymmorphic.
    let ops = reduced
        .description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .expect("magnetic spinor carries setup operations");
    let screw = ops.rotations.iter().zip(&ops.translations).any(|(r, t)| {
        r[8] == 1 && r != &[1, 0, 0, 0, 1, 0, 0, 0, 1] && (t[2].rem_euclid(1.) - 0.5).abs() < 1e-9
    });
    assert!(
        screw,
        "hcp keeps a screw or glide with a half translation along c"
    );
    let rw = solve(&whole, &metal());
    let rr = solve(&reduced, &metal());
    let gap = (rw.free_energy - rr.free_energy).abs();
    let mag_gap = (rw.magnetization - rr.magnetization).abs();
    let fw = forces(&whole, &rw).expect("whole forces");
    let fr = forces(&reduced, &rr).expect("reduced magnetic spinor forces");
    let force_miss = worst(&fw, &fr);
    let (miss, peak) = stress_miss(&reduced, &rr, &whole, &rw);
    println!(
        "FM hcp Co PBE spinor: {} -> {} pts, {} operations, |dE|={gap:.2e} Ha, |M|={:.4}, \
         |dM|={mag_gap:.2e}, force miss {force_miss:.2e}, stress peak {peak:.3e}, miss {miss:.2e} \
         ({:.1} s)",
        whole.points.len(),
        reduced.points.len(),
        ops.rotations.len(),
        rr.magnetization.abs(),
        started.elapsed().as_secs_f64(),
    );
    assert!(rr.magnetization.abs() > 0.5, "Co must stay magnetic");
    assert!(gap < 1e-10, "energy gap {gap:e}");
    assert!(mag_gap < 1e-5, "magnetization gap {mag_gap:e}");
    assert!(force_miss < 1e-9, "force miss {force_miss:e}");
    assert!(peak > 1e-3, "stress must be non-trivial ({peak:e})");
    assert!(miss < 1e-9, "stress miss {miss:e}");
}

#[test]
fn magnetic_spinor_reduced_mesh_hybrid() {
    let ctx = context();
    let metal_opts = metal();
    // Hybrid HSE06 magnetic spinor star reduction (displaced FeSi, 8 -> 1 pts via 4m'm'):
    let fesi_hse = displaced_fm_fesi_cell("hse06", 12, ([2, 2, 2], false));
    let hse_whole = build(&ctx, &fesi_hse.lattice, &fesi_hse, Points::Whole);
    let hse_red = build(
        &ctx,
        &fesi_hse.lattice,
        &fesi_hse,
        Points::Reduced { symmetry: true },
    );
    assert!(hse_red.points.len() < hse_whole.points.len());
    hse_red
        .image_census()
        .expect("magnetic spinor HSE06 crystal has its star images");
    let mut hse_opts = metal_opts.clone();
    hse_opts.density_tolerance = 1e-8;
    hse_opts.tolerance = 1e-10;
    let hrw = solve(&hse_whole, &hse_opts);
    let hrr = solve(&hse_red, &hse_opts);
    let hse_gap = (hrw.free_energy - hrr.free_energy).abs();
    let hse_mag_gap = (hrw.magnetization - hrr.magnetization).abs();
    println!(
        "FM FeSi HSE06 spinor: {} whole -> {} reduced pts, |dE|={hse_gap:.2e} Ha, |M|={:.4}, |dM|={hse_mag_gap:.2e}",
        hse_whole.points.len(),
        hse_red.points.len(),
        hrr.magnetization.abs(),
    );
    assert!(hrr.magnetization.abs() > 0.5, "state must stay magnetic");
    assert!(hse_gap < 1e-7, "HSE06 energy gap {hse_gap:e}");
    assert!(
        hse_mag_gap < 1e-5,
        "HSE06 magnetization gap {hse_mag_gap:e}"
    );
    let hse_fw = forces(&hse_whole, &hrw).expect("whole magnetic spinor HSE06 forces");
    let hse_fr = forces(&hse_red, &hrr).expect("reduced magnetic spinor HSE06 forces");
    let hse_fmiss = worst(&hse_fw, &hse_fr);
    let hse_fpeak = hse_fw.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    println!(
        "FM FeSi HSE06 spinor peak force {hse_fpeak:.3e}, diff vs whole: {hse_fmiss:.2e} Ha/Bohr"
    );
    assert!(
        hse_fpeak > 1e-3,
        "HSE06 force must be non-trivial ({hse_fpeak:e})"
    );
    assert!(hse_fmiss < 1e-6, "HSE06 force miss {hse_fmiss:e}");
}

#[test]
fn magnetic_spinor_reduced_mesh_forces_match_whole_mesh() {
    let started = Instant::now();
    let ctx = context();
    let cell = displaced_fm_fesi_cell("pbe", 10, ([2, 2, 2], true));
    let whole = build(&ctx, &cell.lattice, &cell, Points::Whole);
    let reduced = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    assert!(!reduced.time_reversal && reduced.spinor);
    assert!(reduced.points.len() < whole.points.len());
    let rw = solve(&whole, &metal());
    let rr = solve(&reduced, &metal());
    let gap = (rw.free_energy - rr.free_energy).abs();
    let fw = forces(&whole, &rw).expect("whole forces");
    let fr = forces(&reduced, &rr).expect("reduced magnetic spinor forces");
    let miss = worst(&fw, &fr);
    let peak = fw.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    println!(
        "displaced FM FeSi spinor: {} -> {} pts, |M|={:.4}, |dE|={gap:.2e}, peak force \
         {peak:.3e}, force miss {miss:.2e} ({:.1} s)",
        whole.points.len(),
        reduced.points.len(),
        rr.magnetization.abs(),
        started.elapsed().as_secs_f64(),
    );
    assert!(rr.magnetization.abs() > 0.5, "FeSi must stay magnetic");
    assert!(gap < 1e-10, "energy gap {gap:e}");
    assert!(peak > 1e-3, "force must be non-trivial ({peak:e})");
    assert!(miss < 1e-9, "force miss {miss:e}");
}
