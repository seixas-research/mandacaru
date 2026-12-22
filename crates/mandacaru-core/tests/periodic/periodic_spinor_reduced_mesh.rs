//! A magnetic spinor crystal on the k mesh the setup reduces by its magnetic space group.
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
//! Runtime (each semilocal test stays under 30 s). The SCF of these cells takes a few
//! seconds; the cost is the first force or stress of each crystal, which forms the engine's
//! short-range sphere table of every atom (a product over the basis function images that reach
//! the sphere) and does not depend on the k mesh. So the three semilocal gates confine their single-zeta basis harder than
//! the default (an energy shift, `NICKEL_CONFINEMENT_EV` and its siblings) and stretch the Co and
//! FeSi lattices past their equilibrium, which cuts the images, and ask ONE `Response` per
//! crystal for its force and its stress (the second derivative reuses the frozen state). A
//! reduced mesh is the whole mesh for any basis and lattice constant, so what the gates test is
//! unchanged. Every SCF is still cold-started on both meshes. The printed `[...]` lines give the
//! seconds of each phase. The sphere table forms its image-resolved values in one thread region
//! per shell (`kernels::bloch_images`).
//!
//! The HSE06 gate (`magnetic_spinor_reduced_mesh_hse06`, budget 90 s; it took 148.8 s on 2026-12-16
//! at tolerances 3e-7 and 1e-9 and a mixing of 0.5, 99.3 s at 1e-6 and 1e-8, and 95.1 s at 1e-5
//! and 1e-7 with a mixing of 0.5; at a mixing of 0.7 and the 1e-5 and 1e-7 below it took 66.2 s on
//! a machine at load 10, every gate kept) runs the displaced FeSi cell
//! on a 2 x 1 x 1 mesh that the magnetic group reduces to one point, on a 10^3 grid, with the
//! default basis. It was a 2 x 2 x 2 mesh (8 -> 1 points) on a 12^3 grid and took 273 s. The
//! shrinks that kept its gates: the mesh (2 points), the grid, a density mixing of 0.7 and SCF
//! tolerances of 1e-5 (density) and 1e-7 Ha (at 1e-6 and 1e-8 the magnetization gap was 3.6e-6
//! against its 1e-5 gate, the energy gap 5e-13 and the force miss 2e-9). Those that did not: a 1.2 stretch of the lattice or a basis confined by 0.5 eV, which reached
//! another magnetic state (|dE| 1.3e-5 to 7.6e-5 Ha between the meshes) or took 250 s; a 9^3 or an
//! 8^3 grid (the SCF ran to its 300 iterations), a smearing of 0.3 eV and a hydrogen or carbon
//! second atom, which did not converge or took longer. The cobalt gate keeps its 3 x 3 x 2 mesh:
//! a 2 x 2 x 2 mesh misses its stress gate (2.2e-9 against 1e-9).
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic periodic_spinor_reduced_mesh -- --nocapture --test-threads=1`.
use crate::periodic_reduced_mesh_support;

use mandacaru_math::Context;
use mandacaru_periodic::{
    response::forces, response::Response, stress_terms::Stress, Crystal, Options, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};
use periodic_reduced_mesh_support::{
    build, build_confined, context, solve, tight, Cell, Points, HARTREE_EV,
};
use std::time::Instant;

/// One converged SCF, announced with its wall time and iteration count (the cost this file is
/// budgeted by: each test stays under 30 s).
fn run(label: &str, crystal: &Crystal, options: &Options) -> PeriodicResult {
    let started = Instant::now();
    let result = solve(crystal, options);
    println!(
        "  [{label}] {} points, {} iterations, {:.1} s",
        crystal.points.len(),
        result.history.len(),
        started.elapsed().as_secs_f64()
    );
    result
}

/// `f`, announced with its wall time.
fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let value = f();
    println!("  [{label}] {:.1} s", started.elapsed().as_secs_f64());
    value
}

/// The force and the stress of one converged crystal from ONE `Response`: the rebuilt setup, the
/// projections and the frozen state of the output density are formed once and the second
/// derivative reuses them (a bare `forces` then `stress` would form them twice).
fn differentiate(
    label: &str,
    crystal: &Crystal,
    result: &PeriodicResult,
    forces: bool,
    stress: bool,
) -> (Option<Vec<[f64; 3]>>, Option<Stress>) {
    let engine = timed(&format!("response {label}"), || Response::new(crystal))
        .expect("the engine of a magnetic spinor crystal");
    let f = forces.then(|| {
        timed(&format!("forces {label}"), || {
            engine.forces(crystal, result)
        })
        .expect("magnetic spinor forces")
    });
    let s = stress.then(|| {
        timed(&format!("stress {label}"), || {
            engine.stress(crystal, result)
        })
        .expect("magnetic spinor stress")
    });
    (f, s)
}

/// The largest `|a - b|` over matching entries.
fn worst(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The basis of the semilocal gates is confined by an energy shift (eV) larger than the 0.1 eV of the
/// default single-zeta basis. A reduced mesh is the whole mesh for any basis, so the gates need no
/// long basis; what the shift buys is time. The engine's first force or stress of a crystal (it
/// forms the short-range sphere table of every atom) costs in proportion to the number of basis
/// function images that reach an atom's sphere, which a shorter basis cuts (the build of the
/// crystal too). Measured (2026-11-29, before the batched sphere table of 2026-11-30, which took
/// 1 to 2 s off each first call) on the reduced hcp Co crystal at its equilibrium lattice, the
/// first force takes 25 s at the default shift, 16 s at 0.5 eV, 14 s at 1 eV and 12 s at 2 eV.
/// FeSi keeps the smaller shift: at 1 eV its whole-mesh SCF did not converge in 300 iterations.
const NICKEL_CONFINEMENT_EV: f64 = 2.0;
/// See [`NICKEL_CONFINEMENT_EV`]. Co at 2 eV also passes, but its stress miss rose to 9.4e-10 Ha
/// against the 1e-9 gate; 1 eV keeps it at 4e-10.
const COBALT_CONFINEMENT_EV: f64 = 1.0;
/// See [`NICKEL_CONFINEMENT_EV`].
const FESI_CONFINEMENT_EV: f64 = 0.5;
/// The hcp Co and FeSi lattices are stretched past their equilibrium, for the same reason: the
/// images that reach a sphere fall as the cube of the stretch (the first force of unconfined Co fell
/// from 25 s to 14 s at 1.25, FeSi from 17 s to 9.5 s at 1.2). The grid grows with the stretch, so
/// its spacing stays the unstretched one. Ni is not stretched: at 1.2 its two stationary states
/// (see the Ni gate) differ by 2.6e-6 Ha between the meshes. Beyond 1.25 the first force of Co stayed
/// at 6 to 7 s (its floor, before the 2026-11-30 fix), so the stretch stops there.
const COBALT_STRETCH: f64 = 1.25;
/// See [`COBALT_STRETCH`].
const FESI_STRETCH: f64 = 1.25;

/// The crystal of `cell` on `points`, with the basis confined by `shift_ev`.
fn build_short(ctx: &Context, cell: &Cell, points: Points, shift_ev: f64) -> Crystal {
    build_confined(ctx, &cell.lattice, cell, points, Some(shift_ev)).1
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

fn displaced_fm_fesi_cell(
    functional: &'static str,
    grid: usize,
    mesh: ([usize; 3], bool),
    stretch: f64,
) -> Cell {
    Cell {
        library: "pbe-fr",
        functional,
        symbols: vec!["Fe", "Si"],
        lattice: Matrix3::from_diagonal(&(Vector3::new(6.2, 6.2, 6.8) * stretch)),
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
    let started = Instant::now();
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
    println!("  [fm builds] {:.1} s", started.elapsed().as_secs_f64());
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
    println!("  [all] {:.1} s", started.elapsed().as_secs_f64());
}

/// FM hcp Co (P6_3/mmc, `a` = 2.507 Angstrom, `c` strained 3 percent over the ideal ratio so the
/// stress is not zero), moments along `c`.
fn fm_hcp_cobalt_cell(grid: [usize; 3], mesh: ([usize; 3], bool), stretch: f64) -> Cell {
    let a = 4.738 * stretch;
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
fn stress_miss(sr: &Stress, sw: &Stress) -> (f64, f64) {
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
    // Strained FM Ni on a [2,2,1] shifted mesh (4 -> 2 points): the reduced mesh is the whole mesh,
    // energy, moment and stress. The group of the moment keeps 4 of the operations (2 anti-unitary),
    // which leave the in-plane tilt of the moment free: on a [2,2,2] mesh the energy has two
    // stationary states, the tilt along +[110] or -[110], and the whole mesh reached the other one
    // (1.2e-6 Ha above on a 12^3 grid; on 2026-12-16 1.55e-6 Ha on 16^3, 36.5 s alone, 62 and 189
    // iterations). The [2,2,1] mesh reaches one state from both runs (gap 7e-13 Ha, the moment equal
    // to 1e-8, the stress miss 3e-12 Ha, 16 s at machine load 12 on 8 cores), at a mixing of 0.5 and
    // tolerances of 1e-10 (density) and 1e-12 Ha; at 1e-8 and 1e-10 the stress miss was 3.3e-9 Ha.
    let ni = fm_nickel_cell("pbe", 10, ([2, 2, 1], false));
    let whole = build_short(&ctx, &ni, Points::Whole, NICKEL_CONFINEMENT_EV);
    let reduced = build_short(
        &ctx,
        &ni,
        Points::Reduced { symmetry: true },
        NICKEL_CONFINEMENT_EV,
    );
    assert!(!reduced.time_reversal && reduced.spinor);
    assert!(reduced.points.len() < whole.points.len());
    // The spheres' exchange-correlation is the exact Pauli one, completed over the magnetic group.
    assert_eq!(reduced.sphere_linearization(), None);
    println!("  [builds] {:.1} s", started.elapsed().as_secs_f64());
    let ni_options = Options {
        density_tolerance: 1e-10,
        tolerance: 1e-12,
        mixing: 0.5,
        ..metal()
    };
    let rw = run("whole", &whole, &ni_options);
    let rr = run("reduced", &reduced, &ni_options);
    let gap = (rw.free_energy - rr.free_energy).abs();
    let mag_gap = (rw.magnetization - rr.magnetization).abs();
    let mag_norm = rr.magnetization.abs();
    let (_, sw) = differentiate("whole", &whole, &rw, false, true);
    let (_, sr) = differentiate("reduced", &reduced, &rr, false, true);
    let (miss, peak) = stress_miss(&sr.unwrap(), &sw.unwrap());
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
    // The small cell: once the whole-mesh SCF is converged below the gate the two meshes agree to
    // 4e-13 Ha in the energy and 3e-11 in the moment (2026-12-22). They agree because the exact
    // sphere xc uses an angular rule invariant under the lattice point group (6/mmm), so the Bloch
    // Hamiltonians of the star M1, M2, M3 are C3 images to 1e-14; the Lebedev rule of the sphere,
    // invariant only under the cubic group, broke the C3 at 7.7e-8 Ha ([8,8,12]) to 3.8e-5 Ha
    // ([10,10,15]) and made the reduced mesh (which rotates M1 into M2, M3) differ from the whole one.
    // The stress of the two meshes agrees too (miss 3.4e-10 Ha, peak 0.62 Ha, measured 2026-12-22),
    // but the pair of first stresses (8.5 s and 10.1 s: the sphere tables) took the test to 34.7 s,
    // so the stress is gated by the uniaxial symmetry of the reduced mesh in the next test.
    let co = fm_hcp_cobalt_cell([8, 8, 12], ([2, 2, 1], true), COBALT_STRETCH);
    let whole = build_short(&ctx, &co, Points::Whole, COBALT_CONFINEMENT_EV);
    let reduced = build_short(
        &ctx,
        &co,
        Points::Reduced { symmetry: true },
        COBALT_CONFINEMENT_EV,
    );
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
    println!("  [builds] {:.1} s", started.elapsed().as_secs_f64());
    let options = Options {
        max_iterations: 150,
        mixing: 0.6,
        ..metal()
    };
    let rw = run("whole", &whole, &options);
    let rr = run("reduced", &reduced, &options);
    let gap = (rw.free_energy - rr.free_energy).abs();
    let mag_gap = (rw.magnetization - rr.magnetization).abs();
    println!(
        "FM hcp Co PBE spinor: {} -> {} pts, {} operations, |dE|={gap:.2e} Ha, |M|={:.4}, \
         |dM|={mag_gap:.2e} ({:.1} s)",
        whole.points.len(),
        reduced.points.len(),
        ops.rotations.len(),
        rr.magnetization.abs(),
        started.elapsed().as_secs_f64(),
    );
    assert!(rr.magnetization.abs() > 0.5, "Co must stay magnetic");
    assert!(gap < 1e-10, "energy gap {gap:e}");
    assert!(mag_gap < 1e-9, "magnetization gap {mag_gap:e}");
}

/// The force and the stress of the reduced mesh of the nonsymmorphic hcp Co group are exactly
/// those of its symmetry: each atom sits on a site of the group, so the force vanishes, and the
/// stress is the uniaxial tensor of a hexagonal crystal (`xx = yy`, no shear). A reduced mesh
/// completes its star with the group operations, the 6_3 screw among them (fractional translation
/// along `c`), so a missing translation in the force or stress symmetrization breaks these.
/// Measured (scratch run at the whole mesh, 2026-12-21): the whole mesh, which is not symmetrized,
/// gives a force of 1.09e-7 Ha/Bohr on each atom and a stress that differs from the reduced one by
/// 4.5e-7 Ha/Bohr^3, independently of the SCF tolerance (1e-8 to 1e-11); that was the C3 break of
/// the exact sphere xc (fixed 2026-12-22, the two meshes now differ by 3.4e-10 Ha in the stress).
/// The whole-mesh stress does not fit the 30 s of a test, hence this gate carries the symmetry.
#[test]
fn magnetic_spinor_reduced_mesh_force_and_stress_follow_a_nonsymmorphic_group() {
    let started = Instant::now();
    let ctx = context();
    let co = fm_hcp_cobalt_cell([8, 8, 12], ([2, 2, 1], true), COBALT_STRETCH);
    let reduced = build_short(
        &ctx,
        &co,
        Points::Reduced { symmetry: true },
        COBALT_CONFINEMENT_EV,
    );
    assert!(!reduced.time_reversal && reduced.spinor);
    let options = Options {
        max_iterations: 150,
        mixing: 0.6,
        ..metal()
    };
    let result = run("reduced", &reduced, &options);
    assert!(result.magnetization.abs() > 0.5, "Co must stay magnetic");
    let (f, s) = differentiate("reduced", &reduced, &result, true, true);
    let (f, s) = (f.unwrap(), s.unwrap());
    let fpeak = f.iter().flatten().fold(0f64, |m, x| m.max(x.abs()));
    let g = s.gradient;
    println!(
        "FM hcp Co reduced mesh: force peak {fpeak:.2e}, stress xx {:.6e} yy {:.6e} zz {:.6e} \
         ({:.1} s)",
        g[0][0],
        g[1][1],
        g[2][2],
        started.elapsed().as_secs_f64()
    );
    assert!(fpeak < 1e-9, "force on a site of the group {fpeak:e}");
    assert!((g[0][0] - g[1][1]).abs() < 1e-9, "hexagonal xx != yy");
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(
            g[i][j].abs() < 1e-9,
            "shear stress [{i}][{j}] {:e}",
            g[i][j]
        );
    }
    assert!(g[0][0].abs() > 1e-2, "the strained cell has a stress");
    assert!(
        (g[2][2] - g[0][0]).abs() > 1e-2,
        "c strained: uniaxial stress"
    );
}

/// The density mixing of the HSE06 gate (the default is 0.25): the metallic hybrid SCF of this
/// two-atom cell converges in 31 and 30 iterations (whole and reduced mesh) at 0.7 against 36 and
/// 34 at 0.5 (at tolerances 1e-5 and 1e-7), and the two meshes reach the same state at either.
const HSE06_MIXING: f64 = 0.7;

#[test]
fn magnetic_spinor_reduced_mesh_hse06() {
    let ctx = context();
    let metal_opts = metal();
    // Hybrid HSE06 magnetic spinor star reduction (displaced FeSi, 2 -> 1 pts via 4m'm'):
    let fesi_hse = displaced_fm_fesi_cell("hse06", 10, ([2, 1, 1], false), 1.0);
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
    hse_opts.density_tolerance = 1e-5;
    hse_opts.tolerance = 1e-7;
    hse_opts.mixing = HSE06_MIXING;
    let hrw = run("whole", &hse_whole, &hse_opts);
    let hrr = run("reduced", &hse_red, &hse_opts);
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
    let hse_fw = timed("forces whole", || forces(&hse_whole, &hrw))
        .expect("whole magnetic spinor HSE06 forces");
    let hse_fr = timed("forces reduced", || forces(&hse_red, &hrr))
        .expect("reduced magnetic spinor HSE06 forces");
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
    let cell = displaced_fm_fesi_cell("pbe", 10, ([2, 2, 1], true), FESI_STRETCH);
    let whole = build_short(&ctx, &cell, Points::Whole, FESI_CONFINEMENT_EV);
    let reduced = build_short(
        &ctx,
        &cell,
        Points::Reduced { symmetry: true },
        FESI_CONFINEMENT_EV,
    );
    assert!(!reduced.time_reversal && reduced.spinor);
    assert!(reduced.points.len() < whole.points.len());
    println!("  [builds] {:.1} s", started.elapsed().as_secs_f64());
    let rw = run("whole", &whole, &metal());
    let rr = run("reduced", &reduced, &metal());
    let gap = (rw.free_energy - rr.free_energy).abs();
    let fw = differentiate("whole", &whole, &rw, true, false).0.unwrap();
    let fr = differentiate("reduced", &reduced, &rr, true, false)
        .0
        .unwrap();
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

    // NI-5.4: a legacy snapshot of the same reduced-mesh magnetic spinor crystal without its
    // `anti_unitary` magnetic-group flags still computes identical forces and stress.
    let (_, sr) = differentiate("reduced stress", &reduced, &rr, false, true);
    let mut legacy = reduced;
    legacy
        .description
        .as_mut()
        .unwrap()
        .operations
        .as_mut()
        .unwrap()
        .anti_unitary = None;
    let (fl, sl) = differentiate("legacy", &legacy, &rr, true, true);
    let legacy_force_miss = worst(&fr, &fl.unwrap());
    let (legacy_stress_miss, _) = stress_miss(&sr.unwrap(), &sl.unwrap());
    assert!(
        legacy_force_miss < 1e-12,
        "legacy snapshot force miss {legacy_force_miss:e}"
    );
    assert!(
        legacy_stress_miss < 1e-12,
        "legacy snapshot stress miss {legacy_stress_miss:e}"
    );
}

#[test]
fn three_component_moment_start_under_symmetry() {
    use mandacaru_periodic::setup::parse::{
        create_setup_directed, AtomSpec, CollinearReduction, SetupInput,
    };
    use std::sync::Arc;

    let ctx = context();
    let bohr = 1.0 / 0.529177210903;
    let a = 6.0 * bohr;
    let lattice = Matrix3::from_diagonal(&Vector3::new(a, a, a));
    let mut dir = [1.0f64, 2.0, 2.0];
    let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    for d in &mut dir {
        *d /= norm;
    }
    let datasets = vec![Arc::new(crate::setup_shells_support::dataset(
        &ctx, "lda-fr", "H",
    ))];
    let make = |sym: bool, mesh_size: [usize; 3]| {
        let input = SetupInput {
            mesh: Some((mesh_size, true)),
            recipes: None,
            projector_basis: "raw".into(),
            lattice,
            grid_shape: [14, 14, 14],
            atoms: vec![
                AtomSpec {
                    species: 0,
                    symbol: "H".into(),
                    fractional: [0.5, 0.5, 2.0 / 6.0],
                    moment: 1.0,
                },
                AtomSpec {
                    species: 0,
                    symbol: "H".into(),
                    fractional: [0.5, 0.5, 4.0 / 6.0],
                    moment: 1.0,
                },
            ],
            kpoints_frac: vec![],
            weights: vec![],
            functional: "lda".into(),
            precision: "float64".into(),
            basis_size: "SZ".into(),
            spinor: true,
            spin: true,
            symmetry: sym,
            collinear: CollinearReduction::default(),
            filter_cutoff: Some(200.0 / HARTREE_EV),
            sigma: None,
            dataset_files: None,
            hubbard_u: None,
            charge: None,
        };
        let setup = create_setup_directed(&ctx, input, vec![dir, dir], datasets.clone()).unwrap();
        let crystal = setup.build(&ctx).unwrap();
        let options = Options {
            max_iterations: 200,
            tolerance: 1e-9,
            ..Options::default()
        };
        let res = solve(&crystal, &options);
        (res.free_energy, res.magnetization, res.history.len())
    };
    for mesh_size in [[1, 1, 1], [2, 2, 2]] {
        let (e_false, m_false, _) = make(false, mesh_size);
        let (e_true, m_true, _) = make(true, mesh_size);
        let gap = (e_true - e_false).abs();
        assert!(gap < 1e-10, "mesh {mesh_size:?}: gap {gap:e}");
        assert!(
            (m_true - m_false).abs() < 1e-7,
            "mesh {mesh_size:?}: {m_true} vs {m_false}"
        );
    }
}
