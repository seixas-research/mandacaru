//! The little groups of the k-points on the point sweeps of a crystal solve: a mesh of k-points
//! on the space group (and a spinor crystal, with the antiunitary operations of a magnetic group)
//! gives the energy, forces and stress of the plain run, in less time.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
use mandacaru_molecular::atom_centered::periodic::Options;
use std::time::Instant;

fn spec(size: u8, relativity: &str) -> String {
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"{relativity}"}}"#
    )
}

type Run = (f64, usize, f64, Vec<[f64; 3]>, [[f64; 3]; 3]);

/// An H2 crystal (box 5 Bohr, the dimer along z) on a k mesh, collinear.
fn h2_mesh<R: mandacaru_molecular::real::MolecularReal>(
    functional: &str,
    size: u8,
    mesh: [usize; 3],
    moment: Option<f64>,
    group: bool,
    derivatives: bool,
    tolerance: f64,
) -> Run {
    h2_mesh_work::<R>(
        functional,
        size,
        mesh,
        moment,
        group,
        derivatives,
        tolerance,
    )
    .0
}

/// [`h2_mesh`] with the work of its Fock builds (`Output::collinear_sweep_points`).
fn h2_mesh_work<R: mandacaru_molecular::real::MolecularReal>(
    functional: &str,
    size: u8,
    mesh: [usize; 3],
    moment: Option<f64>,
    group: bool,
    derivatives: bool,
    tolerance: f64,
) -> (Run, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]],
        cell: [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        spec: spec(size, "none"),
        options: Options {
            functional: functional.into(),
            mesh,
            symmetry: group,
            moment,
            tolerance,
            max_iterations: 100,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, derived) = solve_with_forces::<R>(&ctx, &problem, derivatives, derivatives).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, sigma) = match derived {
        Some(d) => (d.0, d.1.unwrap()),
        None => (vec![], [[0.; 3]; 3]),
    };
    (
        (out.energy, out.symmetry_operations, seconds, forces, sigma),
        out.collinear_sweep_points,
    )
}

#[test]
fn the_collinear_pbe_solve_on_a_k_mesh_with_little_groups_is_the_plain_energy_with_less_work() {
    let ((e0, _, t0, _, _), plain) =
        h2_mesh_work::<f64>("pbe", 1, [2, 2, 2], None, false, false, 1e-10);
    let ((e1, operations, t1, _, _), group) =
        h2_mesh_work::<f64>("pbe", 1, [2, 2, 2], None, true, false, 1e-10);
    println!(
        "pbe DZP H2 crystal 2x2x2: plain {t0:.2} s ({plain} points), group of {operations} {t1:.2} s ({group} points), dE {:.2e}",
        (e0 - e1).abs()
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-9, "{e0} {e1}");
    assert!(group > 0 && group < plain, "{group} {plain}");
}

#[test]
fn the_collinear_meta_gga_and_spin_polarized_solves_on_a_k_mesh_are_the_plain_energy() {
    for (functional, moment) in [("r2scan", None), ("pbe", Some(2.))] {
        let (e0, _, _, _, _) =
            h2_mesh::<f64>(functional, 0, [2, 2, 2], moment, false, false, 1e-10);
        let (e1, operations, _, _, _) =
            h2_mesh::<f64>(functional, 0, [2, 2, 2], moment, true, false, 1e-10);
        println!("{functional} {moment:?} 2x2x2: dE {:.2e}", (e0 - e1).abs());
        assert!(operations > 1);
        assert!((e0 - e1).abs() < 1e-9, "{functional} {e0} {e1}");
    }
}

#[test]
fn the_forces_and_stress_of_a_collinear_crystal_on_a_k_mesh_with_little_groups_are_the_plain_ones()
{
    let (e0, _, t0, f0, s0) = h2_mesh::<f64>("pbe", 0, [2, 2, 2], None, false, true, 1e-11);
    let (e1, operations, t1, f1, s1) = h2_mesh::<f64>("pbe", 0, [2, 2, 2], None, true, true, 1e-11);
    let df = f0
        .iter()
        .zip(&f1)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0., f64::max);
    let ds = (0..9)
        .map(|i| (s0[i / 3][i % 3] - s1[i / 3][i % 3]).abs())
        .fold(0., f64::max);
    println!(
        "pbe SZ H2 2x2x2 forces+stress: plain {t0:.2} s, group of {operations} {t1:.2} s, dE {:.2e} dF {df:.2e} dS {ds:.2e}",
        (e0 - e1).abs()
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-9 && df < 1e-8 && ds < 1e-9);
    // The bond is stretched or compressed: a force along the bond.
    assert!(
        f1[0][2].abs() > 1e-4 && (f1[0][2] + f1[1][2]).abs() < 1e-6,
        "{f1:?}"
    );
}

#[test]
fn the_float32_collinear_solve_on_a_k_mesh_with_little_groups_follows_the_plain_energy() {
    let (e0, _, _, _, _) = h2_mesh::<f32>("pbe", 0, [2, 2, 2], None, false, false, 1e-5);
    let (e1, operations, _, _, _) = h2_mesh::<f32>("pbe", 0, [2, 2, 2], None, true, false, 1e-5);
    println!("float32 pbe SZ H2 2x2x2: {e0:.6} {e1:.6}");
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 2e-4, "{e0} {e1}");
}

/// An HBr crystal (cell 6 x 6 x 7 Bohr) by the spinor solution: scalar-relativistic spin-orbit,
/// `starts` the start moments (empty: nonmagnetic), `charge` the cation charge.
#[allow(clippy::too_many_arguments)]
fn hbr_spinor<R: mandacaru_molecular::real::MolecularReal>(
    (heavy, functional): (u8, &str),
    mesh: [usize; 3],
    starts: Vec<[f64; 3]>,
    charge: f64,
    group: bool,
    derivatives: bool,
    tolerance: f64,
) -> (Run, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![heavy, 1],
        ghosts: vec![],
        positions: vec![[3.0, 3.0, 2.0], [3.0, 3.0, 4.7]],
        cell: [[6., 0., 0.], [0., 6., 0.], [0., 0., 7.]],
        spec: spec(0, "scalar"),
        options: Options {
            functional: functional.into(),
            mesh,
            symmetry: group,
            spinor: true,
            spinor_starts: starts,
            charge,
            smearing: if charge == 0. { 0. } else { 0.005 },
            tolerance,
            max_iterations: 150,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, derived) = solve_with_forces::<R>(&ctx, &problem, derivatives, derivatives).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, sigma) = match derived {
        Some(d) => (d.0, d.1.unwrap()),
        None => (vec![], [[0.; 3]; 3]),
    };
    (
        (out.energy, out.symmetry_operations, seconds, forces, sigma),
        out.antiunitary_operations,
    )
}

#[test]
fn the_spinor_crystal_on_a_k_mesh_with_little_groups_gives_the_plain_energy_forces_and_stress() {
    let ((e0, _, t0, f0, s0), _) =
        hbr_spinor::<f64>((35, "pbe"), [2, 1, 1], vec![], 0., false, true, 1e-10);
    let ((e1, operations, t1, f1, s1), _) =
        hbr_spinor::<f64>((35, "pbe"), [2, 1, 1], vec![], 0., true, true, 1e-10);
    let df = f0
        .iter()
        .zip(&f1)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0., f64::max);
    let ds = (0..9)
        .map(|i| (s0[i / 3][i % 3] - s1[i / 3][i % 3]).abs())
        .fold(0., f64::max);
    println!(
        "pbe HBr spinor 2x1x1: plain {t0:.2} s, group of {operations} {t1:.2} s, dE {:.2e} dF {df:.2e} dS {ds:.2e}",
        (e0 - e1).abs()
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-8 && df < 1e-7 && ds < 1e-8);
}

#[test]
fn the_magnetized_spin_orbit_crystal_sweeps_on_its_magnetic_group_and_matches_the_plain_run() {
    let ((e0, _, t0, _, _), _) = hbr_spinor::<f64>(
        (35, "pbe"),
        [1, 1, 1],
        vec![[0., 0., 1.], [0.; 3]],
        1.,
        false,
        false,
        1e-10,
    );
    let ((e1, unitary, t1, _, _), anti) = hbr_spinor::<f64>(
        (35, "pbe"),
        [1, 1, 1],
        vec![[0., 0., 1.], [0.; 3]],
        1.,
        true,
        false,
        1e-10,
    );
    println!(
        "pbe HBr+ spinor moment z: plain {t0:.2} s, group ({unitary} unitary + {anti} antiunitary) {t1:.2} s, dE {:.2e}",
        (e0 - e1).abs()
    );
    assert!(unitary > 1 && anti > 0);
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
}

#[test]
fn the_float32_spinor_crystal_on_a_k_mesh_with_little_groups_follows_the_plain_energy() {
    // The H2 crystal by the spinor solution (no spin-orbit, no moment) on a 2x2x2 mesh, float32
    // with its own tolerance.
    let run = |group: bool| {
        let ctx = Context::new(Some(2), 2 << 30).unwrap();
        let problem = Problem {
            numbers: vec![1, 1],
            ghosts: vec![],
            positions: vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]],
            cell: [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
            spec: spec(0, "none"),
            options: Options {
                functional: "pbe".into(),
                mesh: [2, 2, 2],
                symmetry: group,
                spinor: true,
                tolerance: 1e-5,
                max_iterations: 100,
                ..Default::default()
            },
        };
        let started = Instant::now();
        let (out, _) = solve_with_forces::<f32>(&ctx, &problem, false, false).unwrap();
        assert!(out.converged);
        (
            out.energy,
            out.symmetry_operations,
            started.elapsed().as_secs_f64(),
        )
    };
    let (e0, _, t0) = run(false);
    let (e1, operations, t1) = run(true);
    println!(
        "float32 pbe SZ H2 spinor 2x2x2: plain {e0:.6} ({t0:.2} s), group {e1:.6} ({t1:.2} s)"
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 2e-4, "{e0} {e1}");
}

#[test]
fn the_float32_collinear_solve_on_a_3x2x1_k_mesh_with_little_groups_follows_the_plain_one() {
    let ((e0, _, t0, _, _), plain) =
        h2_mesh_work::<f32>("pbe", 0, [3, 2, 1], None, false, false, 1e-5);
    let ((e1, operations, t1, _, _), group) =
        h2_mesh_work::<f32>("pbe", 0, [3, 2, 1], None, true, false, 1e-5);
    println!("float32 pbe SZ H2 3x2x1: plain {e0:.6} ({t0:.2} s, {plain} points), group of {operations} {e1:.6} ({t1:.2} s, {group} points)");
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 2e-4, "{e0} {e1}");
    assert!(group > 0 && group < plain, "{group} {plain}");
}

/// An LiH+ crystal (cell 6 x 6 x 7 Bohr, Li at z = 2, H at z = 2 + `bond`) magnetized along z, by
/// the pbe0 hybrid spinor solution with the scalar-relativistic spin-orbit term, on its magnetic
/// group: the energy, the forces, the stress, the operation counts and the seconds.
type Hybrid = (f64, Vec<[f64; 3]>, [[f64; 3]; 3], (usize, usize), f64);

fn lih_hybrid(bond: f64, derivatives: bool) -> Hybrid {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![3, 1],
        ghosts: vec![],
        positions: vec![[3.0, 3.0, 2.0], [3.0, 3.0, 2.0 + bond]],
        cell: [[6., 0., 0.], [0., 6., 0.], [0., 0., 7.]],
        spec: spec(0, "scalar"),
        options: Options {
            functional: "pbe0".into(),
            symmetry: true,
            spinor: true,
            spinor_starts: vec![[0., 0., 1.], [0.; 3]],
            charge: 1.,
            smearing: 0.005,
            tolerance: 1e-8,
            max_iterations: 150,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, derived) =
        solve_with_forces::<f64>(&ctx, &problem, derivatives, derivatives).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, sigma) = match derived {
        Some(d) => (d.0, d.1.unwrap()),
        None => (vec![], [[0.; 3]; 3]),
    };
    (
        out.energy,
        forces,
        sigma,
        (out.symmetry_operations, out.antiunitary_operations),
        seconds,
    )
}

#[test]
fn the_spin_orbit_hybrid_forces_and_stress_of_a_magnetized_crystal_on_its_magnetic_group_are_physical(
) {
    // The plain run of this hybrid takes over a minute (73 s against 21 s on the group; a scratch
    // central difference of the energy in the bond gave the force of the hydrogen as 0.06392549
    // against the analytic 0.06392499), so the check is physical: a compressed bond is pushed apart with equal and opposite forces, no
    // force across the bond and the stress of the axis (a tetragonal tensor) on the group.
    let (energy, f, s, (unitary, anti), seconds) = lih_hybrid(2.7, true);
    println!("pbe0 LiH+ spinor moment z: E {energy:.8} ({unitary} unitary + {anti} antiunitary) {seconds:.2} s F {f:?} S {s:?}");
    assert!(unitary > 1 && anti > 0);
    assert!(f[1][2] > 1e-3 && f[0][2] < -1e-3, "{f:?}");
    assert!((f[0][2] + f[1][2]).abs() < 1e-6, "{f:?}");
    assert!(
        f.iter().all(|a| a[0].abs() < 1e-7 && a[1].abs() < 1e-7),
        "{f:?}"
    );
    assert!((s[0][0] - s[1][1]).abs() < 1e-8, "{s:?}");
    let off = [s[0][1], s[0][2], s[1][2], s[1][0], s[2][0], s[2][1]];
    assert!(off.iter().all(|v| v.abs() < 1e-8), "{s:?}");
}

#[test]
fn the_antiunitary_operations_at_a_zone_boundary_k_point_give_the_plain_magnetized_crystal() {
    // H2+ with the scalar-relativistic spin-orbit term and a moment along z on a (2,1,1) mesh:
    // at k = (1/2,0,0) the mirrors that contain z combined with time reversal keep `-S k = k + G`.
    let starts = vec![[0., 0., 0.5], [0., 0., 0.5]];
    let ((e0, _, t0, f0, s0), _) = hbr_spinor::<f64>(
        (1, "pbe"),
        [2, 1, 1],
        starts.clone(),
        1.,
        false,
        true,
        1e-10,
    );
    let ((e1, unitary, t1, f1, s1), anti) =
        hbr_spinor::<f64>((1, "pbe"), [2, 1, 1], starts, 1., true, true, 1e-10);
    let df = f0
        .iter()
        .zip(f1.iter())
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0., f64::max);
    let ds = (0..9)
        .map(|i| (s0[i / 3][i % 3] - s1[i / 3][i % 3]).abs())
        .fold(0., f64::max);
    println!(
        "pbe H2+ spinor moment z 2x1x1: plain {t0:.2} s, group ({unitary} unitary + {anti} antiunitary) {t1:.2} s, dE {:.2e} dF {df:.2e} dS {ds:.2e}",
        (e0 - e1).abs()
    );
    assert!(unitary > 1 && anti > 0);
    assert!(
        (e0 - e1).abs() < 1e-8 && df < 1e-7 && ds < 1e-8,
        "{e0} {e1}"
    );
}

#[test]
fn the_spin_orbit_hybrid_energy_of_a_magnetized_crystal_on_its_magnetic_group_is_the_plain_one() {
    // The antiunitary exchange of a spin-orbit hybrid: H2+ with the scalar-relativistic spin-orbit term and a moment along z (HBr+ with a hybrid takes
    // minutes on the whole grid).
    let ((e0, _, t0, _, _), _) = hbr_spinor::<f64>(
        (1, "pbe0"),
        [1, 1, 1],
        vec![[0., 0., 0.5], [0., 0., 0.5]],
        1.,
        false,
        false,
        1e-9,
    );
    let ((e1, unitary, t1, _, _), anti) = hbr_spinor::<f64>(
        (1, "pbe0"),
        [1, 1, 1],
        vec![[0., 0., 0.5], [0., 0., 0.5]],
        1.,
        true,
        false,
        1e-9,
    );
    println!(
        "pbe0 H2+ spinor moment z: plain {e0:.10} ({t0:.2} s), group ({unitary} unitary + {anti} antiunitary) {e1:.10} ({t1:.2} s), dE {:.2e}",
        (e0 - e1).abs()
    );
    assert!(unitary > 1 && anti > 0);
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
}

/// The difference of the forces and of the stress of two runs.
fn derivative_gap(a: &Run, b: &Run) -> (f64, f64) {
    let df =
        a.3.iter()
            .zip(b.3.iter())
            .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).abs()))
            .fold(0., f64::max);
    let ds = (0..9)
        .map(|i| (a.4[i / 3][i % 3] - b.4[i / 3][i % 3]).abs())
        .fold(0., f64::max);
    (df, ds)
}

/// The small hybrid crystals of the mesh tests (cell edge 3.6 Bohr): a closed-shell H2 dimer along
/// z (energy only), a spin-polarized hydrogen atom, and one magnetized along z with the
/// scalar-relativistic spin-orbit term (spinor).
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Dimer,
    DimerForces,
    /// A dimer of bond 1.1 Bohr (1.5 Bohr to the next one) in a 2.6 Bohr cell, forces only (no stress), at the
    /// looser tolerance of 1e-6 (the plain and grouped runs follow one iteration path).
    DimerPush,
    Polarized,
    Spinor,
}

/// A small hybrid crystal on a mesh with the group or without.
fn small_hybrid<R: mandacaru_molecular::real::MolecularReal>(
    mesh: [usize; 3],
    group: bool,
    kind: Kind,
) -> (Run, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let spinor = kind == Kind::Spinor;
    let derivatives = kind != Kind::Dimer;
    let edge = match kind {
        Kind::DimerForces => 3.0,
        Kind::DimerPush => 2.6,
        _ => 3.6,
    };
    let c = edge / 2.;
    let positions = match kind {
        Kind::Dimer => vec![[c, c, 1.0], [c, c, 2.6]],
        // A compressed bond (1.2 Bohr) in a 3.0 Bohr cell: the atoms are pushed apart.
        Kind::DimerForces => vec![[c, c, 0.9], [c, c, 2.1]],
        Kind::DimerPush => vec![[c, c, 0.65], [c, c, 1.75]],
        _ => vec![[c, c, c]],
    };
    let problem = Problem {
        numbers: vec![1; positions.len()],
        ghosts: vec![],
        positions,
        cell: [[edge, 0., 0.], [0., edge, 0.], [0., 0., edge]],
        spec: spec(0, if spinor { "scalar" } else { "none" }),
        options: Options {
            functional: "pbe0".into(),
            mesh,
            symmetry: group,
            // Both runs loop over the mesh (the folded supercell is compared in the k-pair tests).
            fold_mesh: false,
            spinor,
            spinor_starts: if spinor { vec![[0., 0., 1.]] } else { vec![] },
            moment: (kind == Kind::Polarized).then_some(1.),
            starts: if kind == Kind::Polarized {
                vec![1.]
            } else {
                vec![]
            },
            tolerance: if kind == Kind::DimerPush { 1e-6 } else { 1e-8 },
            max_iterations: 100,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let stress = derivatives && kind != Kind::DimerPush;
    let (out, derived) = solve_with_forces::<R>(&ctx, &problem, derivatives, stress).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, sigma) = derived.map_or((vec![], [[0.; 3]; 3]), |d| {
        (d.0, d.1.unwrap_or([[0.; 3]; 3]))
    });
    (
        (out.energy, out.symmetry_operations, seconds, forces, sigma),
        out.antiunitary_operations,
    )
}

/// The grouped run, then the plain run (the same loop over the mesh without a group) and the
/// comparison.
fn mesh_hybrid_against_plain(mesh: [usize; 3], kind: Kind) -> (Run, Run, usize) {
    let (group, anti) = small_hybrid::<f64>(mesh, true, kind);
    let (plain, _) = small_hybrid::<f64>(mesh, false, kind);
    let (df, ds) = derivative_gap(&plain, &group);
    println!(
        "pbe0 SZ {} {mesh:?}: plain {:.10} ({:.2} s), group of {} + {anti} antiunitary {:.10} ({:.2} s), dE {:.2e} dF {df:.2e} dS {ds:.2e}",
        match kind {
            Kind::Dimer => "H2 (energy)",
            Kind::DimerForces => "H2 (forces, stress)",
            Kind::DimerPush => "H2 compressed (forces)",
            Kind::Polarized => "H spin-polarized",
            Kind::Spinor => "spinor H magnetized z",
        },
        plain.0,
        plain.2,
        group.1,
        group.0,
        group.2,
        (plain.0 - group.0).abs()
    );
    assert!((plain.0 - group.0).abs() < 1e-8);
    assert!(df < 1e-7 && ds < 1e-8, "{df} {ds}");
    (plain, group, anti)
}

#[test]
fn the_forces_of_a_compressed_h2_hybrid_on_a_k_mesh_push_the_atoms_apart_on_the_group() {
    // A compressed bond (1.2 Bohr, 1.8 Bohr to the next dimer along the chain) pushes its atoms
    // apart with equal and opposite forces (the mirror of the cell).
    let (group, anti) = small_hybrid::<f64>([2, 1, 1], true, Kind::DimerForces);
    println!(
        "pbe0 H2 2x1x1 forces: {:?} stress xx {:.3e} zz {:.3e} ({} ops, {anti} anti, {:.2} s)",
        group.3, group.4[0][0], group.4[2][2], group.1, group.2
    );
    assert!(group.1 > 1 && anti == 0);
    let (lower, upper) = (group.3[0][2], group.3[1][2]);
    println!("pbe0 H2 2x1x1 force z on the atoms: {lower:.6} {upper:.6}");
    assert!(
        lower < -1e-3 && upper > 1e-3 && (lower + upper).abs() < 1e-6,
        "{lower} {upper}"
    );
    // The forces on x and y vanish by the mirrors, and the cell is symmetric in x, y.
    assert!(
        group
            .3
            .iter()
            .all(|f| f[0].abs() < 1e-7 && f[1].abs() < 1e-7),
        "{:?}",
        group.3
    );
    // The stress is symmetric (the mesh itself differs along x).
    assert!((group.4[0][1] - group.4[1][0]).abs() < 1e-8 && group.4[2][2].abs() > 1e-4);
}

#[test]
fn the_two_atom_hybrid_forces_on_a_k_mesh_on_the_group_are_the_plain_ones() {
    // The compressed H2 dimer (2x1x1 mesh, pbe0): the run without a group and the run on the
    // space group give the same energy and forces, and the bond is pushed open. (The stress is
    // compared on the one-atom crystals.)
    let (plain, group, _) = mesh_hybrid_against_plain([2, 1, 1], Kind::DimerPush);
    assert!(
        plain.3[0][2] < -1e-3 && plain.3[1][2] > 1e-3,
        "{:?}",
        plain.3
    );
    assert!(
        group.3[0][2] < -1e-3 && group.3[1][2] > 1e-3,
        "{:?}",
        group.3
    );
}

#[test]
fn the_float32_hybrids_on_a_k_mesh_follow_the_float64_ones_on_the_group() {
    // A closed-shell dimer, a spin-polarized atom and a magnetized spinor atom (the folded mesh
    // hybrid on its space or magnetic group) in float32 against float64, forces and stress included.
    for kind in [Kind::Dimer, Kind::Polarized, Kind::Spinor] {
        let (high, anti64) = small_hybrid::<f64>([2, 1, 1], true, kind);
        let (low, anti32) = small_hybrid::<f32>([2, 1, 1], true, kind);
        let (df, ds) = derivative_gap(&high, &low);
        println!(
            "pbe0 f32 vs f64 [{}]: E {:.8} {:.8} dE {:.2e} dF {df:.2e} dS {ds:.2e} ({} ops, {anti32} anti)",
            kind as u8,
            high.0,
            low.0,
            (high.0 - low.0).abs(),
            low.1
        );
        assert_eq!((high.1, anti64), (low.1, anti32));
        assert!((high.0 - low.0).abs() < 1e-3);
        assert!(df < 1e-2 && ds < 1e-3, "{df} {ds}");
    }
}

#[test]
fn the_pbe0_hybrid_on_a_k_mesh_on_the_space_group_is_the_plain_crystal() {
    // A hybrid on a 2x1x1 mesh loops over the irreducible points against the whole mesh: the
    // little group of each point reduces the points of the mesh its exchange is summed over.
    let (_, group, _) = mesh_hybrid_against_plain([2, 1, 1], Kind::Dimer);
    assert!(group.1 >= 8, "{}", group.1);
    // The spin-polarized atom: energy, forces (none) and stress on the group.
    let (_, group, _) = mesh_hybrid_against_plain([2, 1, 1], Kind::Polarized);
    assert!(group.1 >= 8, "{}", group.1);
}

#[test]
fn the_spin_orbit_hybrid_on_a_k_mesh_of_a_magnetized_crystal_on_its_magnetic_group_is_the_plain_one(
) {
    // The 2x1x1 mesh of a magnetized spinor hybrid on its magnetic group, whose antiunitary
    // mirrors carry orbitals from one point of the mesh to another. Energy, forces and stress
    // equal the plain run.
    let (_, group, anti) = mesh_hybrid_against_plain([2, 1, 1], Kind::Spinor);
    assert!(group.1 > 2 && anti > 0, "{} {anti}", group.1);
}

/// A chlorine nucleus stripped to its two 1s electrons (charge 16, a 3.2 Bohr cube, one atom per
/// cell) magnetized along z, by the pbe0 hybrid spinor solution with the scalar-relativistic
/// spin-orbit term, on the magnetic group or on the whole grid.
fn heavy_ion(group: bool, charge: f64, relativity: &str, derivatives: bool) -> (Run, usize, usize) {
    heavy_ions(
        group,
        &[(17, [1.6, 1.6, 1.6])],
        charge,
        relativity,
        derivatives,
    )
}

/// [`heavy_ion`] with the atoms `(Z, position in Bohr)` in the same cube, and the cell's charge.
/// The third value is the exact-exchange work (`Output::exchange_points`).
fn heavy_ions(
    group: bool,
    atoms: &[(u8, [f64; 3])],
    charge: f64,
    relativity: &str,
    derivatives: bool,
) -> (Run, usize, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":200,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"{relativity}"}}"#
    );
    let problem = Problem {
        numbers: atoms.iter().map(|a| a.0).collect(),
        ghosts: vec![],
        positions: atoms.iter().map(|a| a.1).collect(),
        cell: [[3.2, 0., 0.], [0., 3.2, 0.], [0., 0., 3.2]],
        spec,
        options: Options {
            functional: "pbe0".into(),
            symmetry: group,
            spinor: true,
            spinor_starts: vec![[0., 0., 1.]; atoms.len()],
            charge,
            smearing: 0.005,
            tolerance: 1e-8,
            max_iterations: 100,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, derived) =
        solve_with_forces::<f64>(&ctx, &problem, derivatives, derivatives).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, sigma) = derived.map_or((vec![], [[0.; 3]; 3]), |d| (d.0, d.1.unwrap()));
    (
        (out.energy, out.symmetry_operations, seconds, forces, sigma),
        out.antiunitary_operations,
        out.exchange_points,
    )
}

#[test]
fn the_heavy_atom_spin_orbit_hybrid_forces_and_stress_on_the_magnetic_group_are_the_plain_ones() {
    // A scaled-down version of the bromine cation case (plain 520 s, group 64 s, dE 2.7e-11,
    // dF 1.4e-12, dS 2e-14), whose antiunitary operations and spin-orbit hybrid derivatives it
    // reproduces. The saving of the group is counted in points of pair potentials evaluated.
    let (group, anti, group_work) = heavy_ion(true, 16., "scalar", true);
    let (plain, _, plain_work) = heavy_ion(false, 16., "scalar", true);
    println!("pbe0 Cl16+ exchange points: plain {plain_work}, group {group_work}");
    let (df, ds) = derivative_gap(&plain, &group);
    println!(
        "pbe0 Cl16+ spinor moment z: plain {:.10} ({:.2} s), group ({} unitary + {anti} antiunitary) {:.10} ({:.2} s), dE {:.2e} dF {df:.2e} dS {ds:.2e}",
        plain.0,
        plain.2,
        group.1,
        group.0,
        group.2,
        (plain.0 - group.0).abs()
    );
    assert!(group.1 > 1 && anti > 0, "{} {anti}", group.1);
    assert!((plain.0 - group.0).abs() < 1e-8);
    assert!(df < 1e-7 && ds < 1e-8, "{df} {ds}");
    // A lone nucleus feels no force, and its stress is the confinement pressure of the cell.
    assert!(group.3[0].iter().all(|f| f.abs() < 1e-9), "{:?}", group.3);
    assert!(group.4[0][0] > 1e-3 && (group.4[0][0] - group.4[2][2]).abs() < 1e-8);
    assert!(
        group_work > 0 && group_work < plain_work,
        "{group_work} {plain_work}"
    );
}

#[test]
fn the_forces_and_stress_of_a_heavy_ion_and_a_hydrogen_atom_with_spin_orbit_on_the_magnetic_group_are_physical(
) {
    // A chlorine nucleus stripped to one 1s electron (charge 16 of the cell, 1.4 Bohr from a
    // hydrogen atom) with the scalar-relativistic spin-orbit term, pbe0, magnetized along z: the
    // two repel, with equal and opposite forces along the axis, none across it, and the stress of
    // the axis. A scratch central difference of the energy in the hydrogen height gave 3.22741
    // against the analytic 3.22717 (step 0.01 Bohr); the plain run of this pair takes over a
    // minute at two iterations (about 2.6 s an iteration on the group, ten times that plain), so
    // the plain comparison of the heavy-ion derivatives stands on the one-atom test above.
    let atoms = [(17, [1.6, 1.6, 0.8]), (1, [1.6, 1.6, 2.2])];
    let (group, anti, _) = heavy_ions(true, &atoms, 16., "scalar", true);
    println!(
        "pbe0 Cl16+ H spinor moment z: E {:.10} ({} unitary + {anti} antiunitary) {:.2} s F {:?} S {:?}",
        group.0, group.1, group.2, group.3, group.4
    );
    assert!(group.1 > 1 && anti > 0, "{} {anti}", group.1);
    let f = &group.3;
    assert!(f[1][2] > 1., "{f:?}");
    assert!((f[0][2] + f[1][2]).abs() < 1e-6, "{f:?}");
    assert!(
        f.iter().all(|a| a[0].abs() < 1e-7 && a[1].abs() < 1e-7),
        "{f:?}"
    );
    let s = &group.4;
    assert!((s[0][0] - s[1][1]).abs() < 1e-8 && s[0][0] > 1e-3, "{s:?}");
    assert!(
        s[0][1].abs() < 1e-8 && s[0][2].abs() < 1e-8 && s[1][2].abs() < 1e-8,
        "{s:?}"
    );
}

#[test]
fn a_2p_ion_with_spin_orbit_solves_its_hybrid_on_the_magnetic_group_and_differs_from_the_spin_free_run(
) {
    // Cl12+ keeps 1s2 2s2 2p1 (5 electrons): a p electron has the spin-orbit splitting that the
    // 1s2 ion lacks. The magnetic group solves it (the plain run is too slow for the limit; the
    // 1s2 test and the LiH+ comparisons cover group against plain). The relativistic run differs
    // from the spin-free one by about 2.35 Ha, mostly the scalar relativistic terms of the core
    // (the shift is not the spin-orbit energy alone), and the group holds antiunitary operations.
    let (with_so, anti, _) = heavy_ion(true, 12., "scalar", false);
    println!("Cl12+ spin-orbit run {:.2} s", with_so.2);
    let (without, _, _) = heavy_ion(true, 12., "none", false);
    println!(
        "pbe0 Cl12+ moment z: spin-orbit {:.8} ({:.2} s, {} ops, {anti} anti), none {:.8} ({:.2} s), shift {:.2e}",
        with_so.0, with_so.2, with_so.1, without.0, without.2, with_so.0 - without.0
    );
    assert!(with_so.1 > 1 && anti > 0, "{} {anti}", with_so.1);
    assert!(
        (with_so.0 - without.0).abs() > 1e-4,
        "{} {}",
        with_so.0,
        without.0
    );
}

#[test]
fn the_moment_and_the_atom_reports_of_a_spin_polarized_hybrid_on_a_k_mesh_are_those_of_one_cell() {
    // A hydrogen atom per cell with one unpaired electron, pbe0 on a 2x1x1 mesh (the doubled cell
    // at Gamma): the total moment is 1 per cell (2 in the doubled cell) and the reports hold one atom.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let run = |moment: Option<f64>| {
        let problem = Problem {
            numbers: vec![1],
            ghosts: vec![],
            positions: vec![[1.8, 1.8, 1.8]],
            cell: [[3.6, 0., 0.], [0., 3.6, 0.], [0., 0., 3.6]],
            spec: spec(0, "none"),
            options: Options {
                functional: "pbe0".into(),
                mesh: [2, 1, 1],
                symmetry: true,
                moment,
                starts: vec![1.],
                tolerance: 1e-8,
                max_iterations: 100,
                ..Default::default()
            },
        };
        solve_with_forces::<f64>(&ctx, &problem, false, false)
            .unwrap()
            .0
    };
    let polarized = run(Some(1.));
    println!(
        "pbe0 H 2x1x1 moment 1: E {:.8} moment {:.6} charges {} mulliken spin {:?}",
        polarized.energy,
        polarized.magnetic_moment,
        polarized.atomic_charges.len(),
        polarized.mulliken_spin
    );
    assert!((polarized.magnetic_moment - 1.).abs() < 1e-6);
    assert_eq!(polarized.atomic_charges.len(), 1);
    assert_eq!(polarized.mulliken_spin.len(), 1);
    assert!(polarized.mulliken_spin[0] > 0.9);
}

/// How the SZ H2 chain of the k-resolved exchange tests is solved: on its `n x 1 x 1` mesh, as
/// that mesh folded by the engine into its supercell, or as the `n`-times cell at Gamma (built
/// here, atom by atom).
#[derive(Clone, Copy, PartialEq)]
enum Chain {
    Mesh,
    Folded,
    Supercell,
}

/// The SZ H2 chain (cell 3.4 Bohr, the dimer along z) of the k-resolved exchange tests: the energy
/// per cell, the time in seconds and the exact-exchange work (`Output::exchange_points`).
fn h2_chain<R: mandacaru_molecular::real::MolecularReal>(
    functional: &str,
    n: usize,
    how: Chain,
) -> (f64, f64, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let copies = if how == Chain::Supercell { n } else { 1 };
    let edge = 3.4;
    let positions: Vec<[f64; 3]> = (0..copies)
        .flat_map(|c| {
            let x = edge / 2. + edge * c as f64;
            [[x, edge / 2., 0.9], [x, edge / 2., 2.5]]
        })
        .collect();
    let problem = Problem {
        numbers: vec![1; positions.len()],
        ghosts: vec![],
        positions,
        cell: [
            [edge * copies as f64, 0., 0.],
            [0., edge, 0.],
            [0., 0., edge],
        ],
        spec: spec(0, "none"),
        options: Options {
            functional: functional.into(),
            mesh: [if how == Chain::Supercell { 1 } else { n }, 1, 1],
            fold_mesh: how == Chain::Folded,
            // Set per type: float32 does not reach 1e-9.
            tolerance: if std::mem::size_of::<R>() == 4 {
                1e-5
            } else {
                1e-9
            },
            max_iterations: 100,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, _) = solve_with_forces::<R>(&ctx, &problem, false, false).unwrap();
    assert!(out.converged);
    (
        out.energy / copies as f64,
        started.elapsed().as_secs_f64(),
        out.exchange_points,
    )
}

#[test]
fn the_exact_exchange_of_a_hybrid_on_a_k_mesh_is_the_doubled_cell_at_gamma_without_folding() {
    // The k-resolved exchange (pair densities of every pair of mesh points with the Bloch phase
    // of their difference) against the doubled cell at Gamma. The two grids differ by the
    // integration error of the cell against its supercell, which pbe (no exchange loop) shows
    // alone: the hybrid's difference is that one to the scaling of its semilocal exchange.
    let (hybrid_mesh, t_mesh, mesh_work) = h2_chain::<f64>("pbe0", 2, Chain::Mesh);
    let (hybrid_super, t_super, super_work) = h2_chain::<f64>("pbe0", 2, Chain::Supercell);
    let (pure_mesh, _, _) = h2_chain::<f64>("pbe", 2, Chain::Mesh);
    let (pure_super, _, _) = h2_chain::<f64>("pbe", 2, Chain::Supercell);
    println!("pbe0 SZ H2 2x1x1 exchange work: k-resolved {mesh_work}, doubled cell {super_work}");
    let grid = pure_mesh - pure_super;
    let gap = (hybrid_mesh - hybrid_super) - grid;
    println!(
        "pbe0 SZ H2 2x1x1: k-resolved {hybrid_mesh:.10} ({t_mesh:.2} s), doubled cell {hybrid_super:.10} ({t_super:.2} s), dE {:.3e}, grid difference of pbe {grid:.3e}, exchange gap {gap:.2e}",
        hybrid_mesh - hybrid_super
    );
    assert!(grid.abs() < 2e-5 && gap.abs() < 2e-7, "{grid} {gap}");
    assert!(
        mesh_work > 0 && mesh_work < super_work,
        "{mesh_work} {super_work}"
    );
}

#[test]
fn the_k_resolved_exchange_on_a_mesh_with_time_reversal_pairs_is_the_folded_supercell_in_less_time()
{
    // A 3x1x1 mesh has complex wave vectors (k and -k are a pair: one is computed, the other is
    // its complex conjugate); the folded supercell is the same sum of the same pair densities.
    let (sampled, t_mesh, mesh_work) = h2_chain::<f64>("pbe0", 3, Chain::Mesh);
    let (folded, t_folded, folded_work) = h2_chain::<f64>("pbe0", 3, Chain::Folded);
    println!("pbe0 SZ H2 3x1x1 exchange work: k-resolved {mesh_work}, folded {folded_work}");
    println!(
        "pbe0 SZ H2 3x1x1: k-resolved {sampled:.10} ({t_mesh:.2} s), folded {folded:.10} ({t_folded:.2} s), dE {:.3e}",
        sampled - folded
    );
    assert!((sampled - folded).abs() < 2e-5, "{sampled} {folded}");
    assert!(
        mesh_work > 0 && mesh_work < folded_work,
        "{mesh_work} {folded_work}"
    );
}

#[test]
fn the_float32_k_resolved_exchange_follows_the_float64_one() {
    // 2x1x1 and 3x1x1 (time-reversal pairs, complex phases): no float64 enters the float32 run.
    for n in [2, 3] {
        let (wide, _, _) = h2_chain::<f64>("pbe0", n, Chain::Mesh);
        let (narrow, t, _) = h2_chain::<f32>("pbe0", n, Chain::Mesh);
        println!(
            "pbe0 SZ H2 {n}x1x1 k-resolved f32 {narrow:.8} ({t:.2} s) vs f64 {wide:.8}, dE {:.2e}",
            narrow - wide
        );
        assert!((narrow - wide).abs() < 1e-4, "{narrow} {wide}");
    }
}
