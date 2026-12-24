//! The little groups of the k-points on the point sweeps of a crystal solve: a mesh of k-points
//! on the space group (and a spinor crystal, with the antiunitary operations of a magnetic group
//! at Gamma) gives the energy, forces and stress of the plain run, in less time.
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
    (out.energy, out.symmetry_operations, seconds, forces, sigma)
}

#[test]
fn the_collinear_pbe_solve_on_a_k_mesh_with_little_groups_is_the_plain_energy_and_faster() {
    let (e0, _, t0, _, _) = h2_mesh::<f64>("pbe", 1, [2, 2, 2], None, false, false, 1e-10);
    let (e1, operations, t1, _, _) = h2_mesh::<f64>("pbe", 1, [2, 2, 2], None, true, false, 1e-10);
    println!(
        "pbe DZP H2 crystal 2x2x2: plain {t0:.2} s, group of {operations} {t1:.2} s, dE {:.2e}",
        (e0 - e1).abs()
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-9, "{e0} {e1}");
    assert!(t1 < t0, "{t0} {t1}");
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
    let (e0, _, t0, _, _) = h2_mesh::<f32>("pbe", 0, [3, 2, 1], None, false, false, 1e-5);
    let (e1, operations, t1, _, _) = h2_mesh::<f32>("pbe", 0, [3, 2, 1], None, true, false, 1e-5);
    println!("float32 pbe SZ H2 3x2x1: plain {e0:.6} ({t0:.2} s), group of {operations} {e1:.6} ({t1:.2} s)");
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 2e-4, "{e0} {e1}");
    assert!(t1 < t0, "{t0} {t1}");
}

#[test]
fn the_antiunitary_operations_at_a_zone_boundary_k_point_give_the_plain_magnetized_crystal() {
    // H2+ with the scalar-relativistic spin-orbit term and a moment along z on a (2,1,1) mesh:
    // at k = (1/2,0,0) the mirrors that contain z combined with time reversal keep `-S k = k + G`.
    let starts = vec![[0., 0., 0.5], [0., 0., 0.5]];
    let ((e0, _, t0, f0, s0), _) =
        hbr_spinor::<f64>((1, "pbe"), [2, 1, 1], starts.clone(), 1., false, true, 1e-10);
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
    assert!((e0 - e1).abs() < 1e-8 && df < 1e-7 && ds < 1e-8, "{e0} {e1}");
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
