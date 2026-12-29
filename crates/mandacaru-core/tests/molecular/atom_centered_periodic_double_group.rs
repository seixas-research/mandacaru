//! The double group of a spinor crystal: the Fock matrix of every k-point is diagonalized in the
//! blocks of the operations that keep the k-point (Kramers pairs derived by time reversal), and
//! the exact exchange of a hybrid sweeps the pair classes of the space group, with the energy of
//! the plain run.
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Geometry, LengthUnit};
use mandacaru_molecular::atom_centered::periodic::{lattice, Cell, Options, Solid};
use mandacaru_molecular::atom_centered::Level;
use std::time::Instant;

const LEVEL: u8 = 0;

fn spec(size: u8, relativity: &str) -> String {
    // Size index: 0 is SZ, 1 is DZP, 2 is TZ2P (zetas, polarization shells).
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{LEVEL},"relativity":"{relativity}"}}"#
    )
}

/// A cubic crystal of `numbers` at `positions` with or without the space group of the grid.
fn cubic_solid(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    a: f64,
    mesh: [usize; 3],
    spec: &str,
    group: bool,
) -> (Solid<f64>, Basis) {
    let cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions.to_vec(),
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(ctx, &geometry, spec).unwrap();
    let levels: Vec<Level> = numbers
        .iter()
        .map(|&z| Level::preset(LEVEL, z).unwrap())
        .collect();
    let charges: Vec<f64> = numbers.iter().map(|&z| f64::from(z)).collect();
    let none: &[f64] = &[];
    let solid = Solid::<f64>::with_symmetry(
        ctx,
        &basis,
        &Cell::new(cell).unwrap(),
        (numbers, &charges),
        positions,
        &levels,
        lattice::mesh(mesh).unwrap(),
        group.then_some((1e-6, none)),
    )
    .unwrap();
    (solid, basis)
}

#[test]
fn the_fock_blocks_of_the_double_group_of_a_krypton_crystal_give_the_whole_solve_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut results = vec![];
    for group in [false, true] {
        let (solid, basis) = cubic_solid(
            &ctx,
            &[36],
            &[[3.75, 3.75, 3.75]],
            7.5,
            [2, 1, 1],
            &spec(1, "scalar"),
            group,
        );
        let options = Options {
            functional: "pbe".into(),
            tolerance: 1e-9,
            max_iterations: 100,
            ..Default::default()
        };
        let started = Instant::now();
        let out = solid.solve_spinor(&basis, &options, &[]).unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let e = &out.eigensolve;
        println!(
            "Kr group {group}: E {:.10} ({} it, {:.2} s) eigensolve whole {:.3} s ({} calls) blocked {:.3} s ({} calls) blocks {:?} kramers {} generators {}",
            out.energy,
            out.iterations,
            seconds,
            e.whole_seconds,
            e.whole_calls,
            e.blocked_seconds,
            e.blocked_calls,
            e.dimensions,
            e.kramers_blocks,
            e.generators
        );
        assert!(out.converged);
        results.push(out);
    }
    let (plain, grouped) = (&results[0], &results[1]);
    assert!((plain.energy - grouped.energy).abs() < 1e-8);
    assert_eq!(plain.eigensolve.blocked_calls, 0);
    assert!(grouped.eigensolve.blocked_calls > 0);
    let total: usize = grouped.eigensolve.dimensions.iter().sum();
    assert!(grouped.eigensolve.dimensions.len() > 1);
    assert!(grouped.eigensolve.dimensions.iter().all(|&d| d < total));
    // The levels of the blocks are the whole solve's.
    for (a, b) in plain.eigenvalues[0].iter().zip(&grouped.eigenvalues[0]) {
        assert!((a - b).abs() < 1e-6, "{a} {b}");
    }
}

/// The spinor H2 crystal's energy with a hybrid functional, with the space group or without.
fn hybrid_crystal(functional: &str, group: bool) -> (f64, f64, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (solid, basis) = cubic_solid(
        &ctx,
        &[1, 1],
        &[[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]],
        5.,
        [1, 1, 1],
        &spec(0, "none"),
        group,
    );
    let options = Options {
        functional: functional.into(),
        tolerance: 1e-9,
        max_iterations: 100,
        ..Default::default()
    };
    let started = Instant::now();
    let out = solid.solve_spinor(&basis, &options, &[]).unwrap();
    assert!(out.converged);
    (
        out.energy,
        started.elapsed().as_secs_f64(),
        out.symmetry_operations,
    )
}

fn pair_classes_keep_the_hybrid_energy(functional: &str) {
    let (plain, t_plain, _) = hybrid_crystal(functional, false);
    let (grouped, t_grouped, operations) = hybrid_crystal(functional, true);
    println!(
        "{functional} spinor H2 crystal: plain {plain:.10} ({t_plain:.2} s) group of {operations} {grouped:.10} ({t_grouped:.2} s)"
    );
    assert!(operations > 1);
    assert!((plain - grouped).abs() < 1e-8, "{plain} {grouped}");
}

#[test]
fn the_pair_classes_of_the_space_group_give_the_spinor_pbe0_energy_of_the_whole_grid() {
    pair_classes_keep_the_hybrid_energy("pbe0");
}

#[test]
fn the_pair_classes_of_the_space_group_give_the_spinor_hse06_energy_of_the_whole_grid() {
    pair_classes_keep_the_hybrid_energy("hse06");
}

/// The energy of a crystal of hydrogen bromide cations (one per cell, a uniform background
/// neutralizing the charge) with a start moment of size 1 on the bromine along `axis`, by the
/// spinor solution with the magnetic space group of the moment or without: `(energy, unitary
/// operations)`.
fn cation_crystal(axis: [f64; 3], group: bool) -> (f64, usize) {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![35, 1],
        ghosts: vec![],
        positions: vec![[4.5, 4.5, 3.0], [4.5, 4.5, 5.7]],
        cell: [[9., 0., 0.], [0., 9., 0.], [0., 0., 9.]],
        spec: spec(0, "scalar"),
        options: Options {
            functional: "lda".into(),
            mesh: [1, 1, 1],
            symmetry: group,
            spinor: true,
            spinor_starts: vec![axis, [0.; 3]],
            charge: 1.,
            smearing: 0.005,
            tolerance: 1e-9,
            max_iterations: 150,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, _) = solve_with_forces::<f64>(&ctx, &problem, false, false).unwrap();
    println!(
        "  HBr+ crystal axis {axis:?} group {group}: E {:.10} moment {:.4} ({} it, {:.2} s, {} unitary {} antiunitary operations)",
        out.energy,
        out.magnetic_moment,
        out.iterations,
        started.elapsed().as_secs_f64(),
        out.symmetry_operations,
        out.antiunitary_operations
    );
    assert!(out.converged);
    (out.energy, out.symmetry_operations)
}

#[test]
fn the_spin_orbit_energy_of_a_magnetized_crystal_depends_on_the_moment_direction() {
    let mut with = vec![];
    for axis in [[0., 0., 1.], [1., 0., 0.]] {
        let (plain, _) = cation_crystal(axis, false);
        let (grouped, operations) = cation_crystal(axis, true);
        assert!(operations > 1);
        assert!(
            (plain - grouped).abs() < 1e-7,
            "{axis:?}: {plain} {grouped}"
        );
        with.push(plain);
    }
    println!(
        "anisotropy of the crystal with spin-orbit {:.3e} Ha",
        with[0] - with[1]
    );
    assert!((with[0] - with[1]).abs() > 1e-5, "{with:?}");
}

/// The energy, forces, stress, seconds and operation counts of the HBr+ crystal magnetized along
/// z (a magnetic space group with antiunitary operations) with `functional`, with the group or
/// without.
type Magnetic = (f64, Vec<[f64; 3]>, [[f64; 3]; 3], f64, (usize, usize));

fn magnetic_derivatives(functional: &str, heavy: u8, group: bool) -> Magnetic {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // HBr+ with spin-orbit, or H2+ without (the dimer's two start
    // moments equal).
    let hydrogen = heavy == 1;
    let problem = Problem {
        numbers: if hydrogen { vec![1, 1] } else { vec![heavy, 1] },
        ghosts: vec![],
        positions: if hydrogen {
            vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]]
        } else {
            vec![[3.0, 3.0, 2.0], [3.0, 3.0, 4.7]]
        },
        cell: if hydrogen {
            [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]]
        } else {
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 7.]]
        },
        spec: spec(0, if hydrogen { "none" } else { "scalar" }),
        options: Options {
            functional: functional.into(),
            mesh: [1, 1, 1],
            symmetry: group,
            spinor: true,
            spinor_starts: if hydrogen {
                vec![[0., 0., 0.5], [0., 0., 0.5]]
            } else {
                vec![[0., 0., 1.], [0.; 3]]
            },
            charge: 1.,
            smearing: 0.005,
            tolerance: 1e-9,
            max_iterations: 150,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, derived) = solve_with_forces::<f64>(&ctx, &problem, true, true).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, sigma) = derived.unwrap();
    (
        out.energy,
        forces,
        sigma.unwrap(),
        seconds,
        (out.symmetry_operations, out.antiunitary_operations),
    )
}

fn magnetic_derivatives_on_the_group_equal_the_plain_ones(functional: &str, heavy: u8) {
    let (e0, f0, s0, t0, _) = magnetic_derivatives(functional, heavy, false);
    let (e1, f1, s1, t1, (unitary, anti)) = magnetic_derivatives(functional, heavy, true);
    println!(
        "{functional} magnetized {heavy}H+ crystal ({unitary} unitary + {anti} antiunitary operations): plain {t0:.2} s, group {t1:.2} s, dE {:.2e}, dF {:.2e}",
        (e0 - e1).abs(),
        f0.iter()
            .zip(&f1)
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0., f64::max)
    );
    assert!(unitary > 1 && anti > 0, "{unitary} {anti}");
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
    for (a, b) in f0.iter().zip(&f1) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-7, "{f0:?} {f1:?}");
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            assert!((s0[i][j] - s1[i][j]).abs() < 1e-8, "{s0:?} {s1:?}");
        }
    }
    assert!(
        f1[0][2].abs() > 1e-4 && (f1[0][2] + f1[1][2]).abs() < 1e-5,
        "{f1:?}"
    );
}

#[test]
fn the_forces_and_stress_of_a_magnetized_spin_orbit_crystal_on_its_magnetic_group_are_the_plain_ones(
) {
    magnetic_derivatives_on_the_group_equal_the_plain_ones("lda", 35);
}

#[test]
fn the_forces_and_stress_of_a_magnetized_pbe0_crystal_on_its_magnetic_group_are_the_plain_ones() {
    magnetic_derivatives_on_the_group_equal_the_plain_ones("pbe0", 1);
}

/// The energy, forces and stress of an H2 crystal with a hybrid functional, with the space group
/// (the irreducible points sweep, the exact-exchange terms included) or without, and the seconds
/// of the solve with its derivatives.
type Derivatives = (f64, Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, f64);

fn hybrid_derivatives(functional: &str, spinor: bool, group: bool, stress: bool) -> Derivatives {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]],
        cell: [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        spec: spec(0, "none"),
        options: Options {
            functional: functional.into(),
            mesh: [1, 1, 1],
            symmetry: group,
            spinor,
            tolerance: 1e-10,
            max_iterations: 100,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, derivatives) = solve_with_forces::<f64>(&ctx, &problem, true, stress).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, sigma) = derivatives.unwrap();
    println!(
        "{functional} H2 crystal spinor {spinor} group {group} ({} operations): E {:.10} F {:?} ({seconds:.2} s)",
        out.symmetry_operations, out.energy, forces[0]
    );
    (out.energy, forces, sigma, seconds)
}

fn hybrid_derivatives_on_the_group_equal_the_plain_ones(functional: &str, spinor: bool) {
    let (e0, f0, s0, t0) = hybrid_derivatives(functional, spinor, false, true);
    let (e1, f1, s1, t1) = hybrid_derivatives(functional, spinor, true, true);
    println!(
        "{functional} spinor {spinor}: plain {t0:.2} s, group {t1:.2} s, dE {:.2e}",
        (e0 - e1).abs()
    );
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
    for (a, b) in f0.iter().zip(&f1) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-7, "{f0:?} {f1:?}");
        }
    }
    let (s0, s1) = (s0.unwrap(), s1.unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert!((s0[i][j] - s1[i][j]).abs() < 1e-8, "{s0:?} {s1:?}");
        }
    }
    // The dimer feels equal and opposite forces along its axis.
    assert!(f1[0][2].abs() > 1e-3 && (f1[0][2] + f1[1][2]).abs() < 1e-6);
}

#[test]
fn the_forces_and_stress_of_a_collinear_pbe0_crystal_on_the_space_group_are_the_plain_ones() {
    hybrid_derivatives_on_the_group_equal_the_plain_ones("pbe0", false);
}

#[test]
fn the_forces_and_stress_of_a_spinor_pbe0_crystal_on_the_space_group_are_the_plain_ones() {
    hybrid_derivatives_on_the_group_equal_the_plain_ones("pbe0", true);
}

/// The seconds of the forces and stress alone (the solve with them, less the solve) of a collinear
/// pbe0 H2 crystal, paired, with the space group or without: the derivatives sweep the
/// irreducible points, exact exchange included.
#[test]
fn the_exchange_derivatives_of_a_collinear_pbe0_crystal_are_faster_on_the_space_group() {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let seconds = |group: bool, derivatives: bool| -> f64 {
        let problem = Problem {
            numbers: vec![1, 1],
            ghosts: vec![],
            positions: vec![[2., 2., 1.1], [2., 2., 2.9]],
            cell: [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]],
            spec: spec(0, "none"),
            options: Options {
                functional: "pbe0".into(),
                mesh: [1, 1, 1],
                symmetry: group,
                tolerance: 1e-9,
                max_iterations: 100,
                ..Default::default()
            },
        };
        let started = Instant::now();
        let (out, _) = solve_with_forces::<f64>(&ctx, &problem, derivatives, derivatives).unwrap();
        assert!(out.converged);
        started.elapsed().as_secs_f64()
    };
    let plain = (seconds(false, false), seconds(false, true));
    let grouped = (seconds(true, false), seconds(true, true));
    let (d_plain, d_grouped) = (plain.1 - plain.0, grouped.1 - grouped.0);
    println!(
        "collinear pbe0 H2 crystal: solve {:.2} s plain, {:.2} s group; forces+stress {d_plain:.2} s plain, {d_grouped:.2} s group ({:.1}x)",
        plain.0,
        grouped.0,
        d_plain / d_grouped
    );
    assert!(d_grouped < d_plain, "{d_plain} {d_grouped}");
}

/// A tilted H2 dimer in an orthorhombic cell (a lower-symmetry crystal than the axial dimer: only
/// the inversion and a two-fold axis survive), on a k mesh, with the space group or without.
fn tilted_hybrid(
    mesh: [usize; 3],
    group: bool,
    derivatives: bool,
    stress: bool,
) -> (
    f64,
    usize,
    Option<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)>,
    f64,
) {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[1.7, 2.0, 1.5], [2.5, 2.4, 2.7]],
        cell: [[4.2, 0., 0.], [0., 4.4, 0.], [0., 0., 4.2]],
        spec: spec(0, "none"),
        options: Options {
            functional: "pbe0".into(),
            mesh,
            symmetry: group,
            tolerance: 1e-9,
            max_iterations: 100,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, derived) = solve_with_forces::<f64>(&ctx, &problem, derivatives, stress).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    // The dimer's inversion centre is the cell centre: the group has more than the identity.
    assert_eq!(
        out.symmetry_operations > 1,
        group,
        "{}",
        out.symmetry_operations
    );
    println!(
        "tilted pbe0 H2 crystal mesh {mesh:?} group {group} ({} operations): E {:.10} ({seconds:.2} s)",
        out.symmetry_operations, out.energy
    );
    (out.energy, out.symmetry_operations, derived, seconds)
}

fn tilted_hybrid_on_the_group_equals_the_plain_one(mesh: [usize; 3], stress: bool) {
    let (e0, _, d0, t0) = tilted_hybrid(mesh, false, true, stress);
    let (e1, _, d1, t1) = tilted_hybrid(mesh, true, true, stress);
    let ((f0, s0), (f1, s1)) = (d0.unwrap(), d1.unwrap());
    println!("tilted pbe0 {mesh:?}: plain {t0:.2} s, group {t1:.2} s");
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
    for (a, b) in f0.iter().zip(&f1) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-7, "{f0:?} {f1:?}");
        }
    }
    // Two atoms of one cell feel opposite forces, and the dimer is tilted: every component moves.
    for k in 0..3 {
        assert!((f1[0][k] + f1[1][k]).abs() < 1e-6, "{f1:?}");
    }
    assert!(f1[0].iter().all(|v| v.abs() > 1e-4), "{f1:?}");
    if stress {
        let (s0, s1) = (s0.unwrap(), s1.unwrap());
        for i in 0..3 {
            for j in 0..3 {
                assert!((s0[i][j] - s1[i][j]).abs() < 1e-8, "{s0:?} {s1:?}");
            }
        }
        // The stress of a crystal with no off-axis symmetry breaking beyond the tilt is symmetric.
        for i in 0..3 {
            for j in 0..i {
                assert!((s1[i][j] - s1[j][i]).abs() < 1e-8, "{s1:?}");
            }
        }
    }
}

#[test]
fn the_forces_and_stress_of_a_tilted_pbe0_crystal_on_the_space_group_are_the_plain_ones() {
    tilted_hybrid_on_the_group_equals_the_plain_one([1, 1, 1], true);
}

/// The mesh 2x1x1 of a hybrid, on the group of the unit cell (the inversion of the tilted
/// dimer): the plain energy (no derivatives) is the grouped one, and the grouped forces of the
/// dimer are the opposite pair its inversion centre requires.
#[test]
fn the_energy_and_forces_of_a_pbe0_crystal_on_a_k_mesh_on_the_space_group_are_the_plain_ones() {
    let (e0, _, _, t0) = tilted_hybrid([2, 1, 1], false, false, false);
    let (e1, operations, derived, t1) = tilted_hybrid([2, 1, 1], true, true, false);
    println!("tilted pbe0 [2,1,1]: plain energy {t0:.2} s, group energy and forces {t1:.2} s");
    assert!(operations >= 2);
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
    let (f, _) = derived.unwrap();
    assert_eq!(f.len(), 2);
    for k in 0..3 {
        assert!((f[0][k] + f[1][k]).abs() < 1e-7, "{f:?}");
    }
    assert!(f[0].iter().all(|v| v.abs() > 1e-4), "{f:?}");
}

#[test]
fn the_forces_of_a_spinor_hse06_crystal_on_the_space_group_are_the_plain_ones() {
    let (e0, f0, _, t0) = hybrid_derivatives("hse06", true, false, false);
    let (e1, f1, _, t1) = hybrid_derivatives("hse06", true, true, false);
    println!("hse06 spinor forces: plain {t0:.2} s, group {t1:.2} s");
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
    for (a, b) in f0.iter().zip(&f1) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-7, "{f0:?} {f1:?}");
        }
    }
}

/// The collinear solve of an H2 crystal (size `size` basis) with a hybrid, with or without the
/// space group: `(energy, operations, seconds)`. `moment` makes it a spin-polarized state.
fn collinear_hybrid_solve<R: mandacaru_molecular::real::MolecularReal>(
    functional: &str,
    size: u8,
    moment: Option<f64>,
    group: bool,
    tolerance: f64,
) -> (f64, usize, f64) {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]],
        cell: [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        spec: spec(size, "none"),
        options: Options {
            functional: functional.into(),
            mesh: [1, 1, 1],
            symmetry: group,
            moment,
            tolerance,
            max_iterations: 100,
            ..Default::default()
        },
    };
    let started = Instant::now();
    let (out, _) = solve_with_forces::<R>(&ctx, &problem, false, false).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    (out.energy, out.symmetry_operations, seconds)
}

#[test]
fn the_collinear_pbe0_solve_of_a_crystal_on_the_pair_classes_is_the_plain_energy_and_faster() {
    let (e0, _, t0) = collinear_hybrid_solve::<f64>("pbe0", 1, None, false, 1e-10);
    let (e1, operations, t1) = collinear_hybrid_solve::<f64>("pbe0", 1, None, true, 1e-10);
    println!(
        "pbe0 DZP H2 crystal solve: plain {t0:.2} s, group of {operations} {t1:.2} s, dE {:.2e}",
        (e0 - e1).abs()
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
    assert!(t1 < t0, "{t0} {t1}");
}

#[test]
fn the_collinear_hse06_solve_of_a_crystal_on_the_pair_classes_is_the_plain_energy() {
    let (e0, _, _) = collinear_hybrid_solve::<f64>("hse06", 0, None, false, 1e-10);
    let (e1, operations, _) = collinear_hybrid_solve::<f64>("hse06", 0, None, true, 1e-10);
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
}

#[test]
fn the_float32_collinear_pbe0_solve_of_a_crystal_on_the_pair_classes_is_the_float32_plain_energy() {
    // The tolerances are set per type: float32 reaches 1e-5 of the energy, not 1e-10.
    let (e0, _, t0) = collinear_hybrid_solve::<f32>("pbe0", 0, None, false, 1e-5);
    let (e1, operations, t1) = collinear_hybrid_solve::<f32>("pbe0", 0, None, true, 1e-5);
    println!(
        "float32 pbe0 SZ H2 crystal solve: plain {t0:.2} s ({e0:.6}), group of {operations} {t1:.2} s ({e1:.6})"
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 2e-4, "{e0} {e1}");
}

#[test]
fn the_spin_polarized_pbe0_solve_of_a_crystal_on_the_pair_classes_is_the_plain_energy() {
    let (e0, _, _) = collinear_hybrid_solve::<f64>("pbe0", 0, Some(2.), false, 1e-10);
    let (e1, operations, _) = collinear_hybrid_solve::<f64>("pbe0", 0, Some(2.), true, 1e-10);
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-8, "{e0} {e1}");
}

#[test]
fn the_semilocal_sweeps_of_a_crystal_solve_on_the_irreducible_points_give_the_plain_energy() {
    let (e0, _, t0) = collinear_hybrid_solve::<f64>("pbe", 1, None, false, 1e-10);
    let (e1, operations, t1) = collinear_hybrid_solve::<f64>("pbe", 1, None, true, 1e-10);
    println!(
        "pbe DZP H2 crystal solve: plain {t0:.2} s, group of {operations} {t1:.2} s, dE {:.2e}",
        (e0 - e1).abs()
    );
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 1e-9, "{e0} {e1}");
    assert!(t1 < t0, "{t0} {t1}");
}

#[test]
fn the_meta_gga_and_spin_polarized_sweeps_of_a_crystal_solve_on_the_irreducible_points_give_the_plain_energy(
) {
    for (functional, moment) in [("r2scan", None), ("pbe", Some(2.))] {
        let (e0, _, _) = collinear_hybrid_solve::<f64>(functional, 0, moment, false, 1e-10);
        let (e1, operations, _) = collinear_hybrid_solve::<f64>(functional, 0, moment, true, 1e-10);
        println!("{functional} {moment:?}: dE {:.2e}", (e0 - e1).abs());
        assert!(operations > 1);
        assert!((e0 - e1).abs() < 1e-9, "{functional} {e0} {e1}");
    }
}

#[test]
fn the_float32_semilocal_sweeps_of_a_crystal_solve_on_the_irreducible_points_follow_the_plain_energy(
) {
    let (e0, _, _) = collinear_hybrid_solve::<f32>("pbe", 0, None, false, 1e-5);
    let (e1, operations, _) = collinear_hybrid_solve::<f32>("pbe", 0, None, true, 1e-5);
    assert!(operations > 1);
    assert!((e0 - e1).abs() < 2e-4, "{e0} {e1}");
}

/// BrH on a 3x1x1 mesh with the H atom off every symmetry axis (the space group is the identity),
/// with a `+U` on the bromine `p` shell when `hubbard`: the energy, forces and moment. A start
/// moment of `1e-11` keeps `k` and `-k` apart (the reference), none merges them.
fn p1_bromine_hydride(start: f64, hubbard: bool) -> (f64, Vec<[f64; 3]>, f64) {
    use mandacaru_models::hubbard_request::Request;
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // The +U run converges in more iterations: a smaller cell and radial table keep it short
    // (the comparison of the two meshes needs neither).
    let (a, spec) = if hubbard {
        (
            6.,
            spec(0, "scalar").replace("\"points\":600", "\"points\":300"),
        )
    } else {
        (7., spec(0, "scalar"))
    };
    let problem = Problem {
        numbers: vec![35, 1],
        ghosts: vec![],
        positions: vec![[0.; 3], [1.9, 1.4, 1.1]],
        cell: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
        spec,
        options: Options {
            functional: "lda".into(),
            mesh: [3, 1, 1],
            symmetry: true,
            spinor: true,
            spinor_starts: if start > 0. {
                vec![[0., 0., start], [0.; 3]]
            } else {
                vec![]
            },
            hubbard: hubbard.then(|| Request::parse(r#"{"Br": {"l": "p", "U": 4.0}}"#).unwrap()),
            // The forces are linear in the density error: the merged and the full mesh
            // agree on them to the SCF tolerance, 9e-8 at 1e-11.
            tolerance: 1e-12,
            max_iterations: 80,
            ..Default::default()
        },
    };
    let (out, analytic) = solve_with_forces::<f64>(&ctx, &problem, true, false).unwrap();
    assert!(out.converged);
    assert_eq!(out.symmetry_operations, 1);
    (out.energy, analytic.unwrap().0, out.magnetic_moment)
}

fn a_merged_mesh_without_a_group_is_the_full_mesh(hubbard: bool) {
    let (energy, forces, moment) = p1_bromine_hydride(0., hubbard);
    let (full, full_forces, _) = p1_bromine_hydride(1e-11, hubbard);
    let force = forces
        .iter()
        .zip(&full_forces)
        .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
        .fold(0., f64::max);
    println!(
        "P1 BrH hubbard {hubbard}: dE {:.2e} dF {force:.2e} moment {moment:.2e}",
        (energy - full).abs()
    );
    assert!(moment < 1e-12, "{moment}");
    assert!((energy - full).abs() < 1e-10, "{energy} {full}");
    assert!(force < 1e-8, "{force}");
}

#[test]
fn a_non_magnetic_spinor_crystal_without_a_group_has_no_moment_and_is_the_full_mesh() {
    a_merged_mesh_without_a_group_is_the_full_mesh(false);
}

#[test]
fn the_plus_u_occupations_of_a_non_magnetic_spinor_crystal_without_a_group_are_the_full_mesh() {
    a_merged_mesh_without_a_group_is_the_full_mesh(true);
}

/// The size of the magnetic group of a body-centred hydrogen cell whose two moments along `z`
/// differ by `noise` (a rotated moment typed with fewer digits).
fn magnetic_group_size<R: mandacaru_molecular::real::MolecularReal>(noise: f64) -> usize {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let a = 6.;
    let cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
    let positions = [[0.; 3], [a / 2.; 3]];
    let geometry = Geometry::new(
        vec![1, 1],
        positions.to_vec(),
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(&ctx, &geometry, &spec(0, "none")).unwrap();
    let levels = [Level::preset(LEVEL, 1).unwrap(); 2];
    let moments = [[0., 0., 0.5], [noise, 0., 0.5 + noise]];
    Solid::<R>::with_magnetic_symmetry(
        &ctx,
        &basis,
        &Cell::new(cell).unwrap(),
        (&[1, 1], &[1., 1.]),
        &positions,
        &levels,
        lattice::mesh_unreduced([1, 1, 1], [false; 3]).unwrap(),
        (1e-6, &moments),
    )
    .unwrap()
    .symmetry_operations()
}

#[test]
fn start_moments_that_round_differently_keep_every_operation_of_their_precision() {
    let exact = magnetic_group_size::<f64>(0.);
    assert!(exact > 16);
    assert_eq!(magnetic_group_size::<f64>(1e-10), exact);
    assert_eq!(magnetic_group_size::<f32>(1e-5), exact);
    assert!(magnetic_group_size::<f64>(1e-4) < exact);
}
