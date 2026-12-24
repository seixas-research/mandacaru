//! The spinor (noncollinear, spin-orbit) all-electron crystal: without spin-orbit and magnetism it
//! is the restricted crystal; a magnetic moment turned in space leaves the energy unchanged;
//! the scalar-relativistic spin-orbit term lowers a closed shell, gives Kramers pairs at Gamma
//! and its energy lowering is the molecular one in a large cell.
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{lattice, Cell, Options, Solid};
use mandacaru_molecular::atom_centered::Level;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use std::time::Instant;

const LEVEL: u8 = 0;

pub(super) fn spec(size: u8, relativity: &str) -> String {
    // Size index: 0 is SZ, 1 is DZP, 2 is TZ2P (zetas, polarization shells).
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{LEVEL},"relativity":"{relativity}"}}"#
    )
}

fn solid(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    a: [f64; 3],
    mesh: [usize; 3],
    spec: &str,
) -> (Solid<f64>, Basis) {
    let cell = [[a[0], 0., 0.], [0., a[1], 0.], [0., 0., a[2]]];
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
    let solid = Solid::<f64>::with_symmetry(
        ctx,
        &basis,
        &Cell::new(cell).unwrap(),
        (numbers, &charges),
        positions,
        &levels,
        lattice::mesh(mesh).unwrap(),
        None,
    )
    .unwrap();
    (solid, basis)
}

#[test]
fn a_spinor_crystal_without_spin_orbit_or_moment_is_the_restricted_crystal() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = [[3., 3., 2.3], [3., 3., 3.7]];
    for (mesh, functional) in [([1, 1, 1], "lda"), ([2, 1, 1], "pbe")] {
        let (solid, basis) = solid(
            &ctx,
            &[1, 1],
            &positions,
            [6., 6., 6.],
            mesh,
            &spec(1, "none"),
        );
        let options = Options {
            functional: functional.into(),
            tolerance: 1e-9,
            ..Default::default()
        };
        let restricted = solid.solve(&options).unwrap();
        let started = Instant::now();
        let spinor = solid.solve_spinor(&basis, &options, &[]).unwrap();
        println!(
            "{functional} {mesh:?}: restricted {:.10} spinor {:.10} ({} it, {:.1} s) moment {:.1e} so {:.1e}",
            restricted.energy,
            spinor.energy,
            spinor.iterations,
            started.elapsed().as_secs_f64(),
            spinor.magnetic_moment,
            spinor.spin_orbit
        );
        assert!(restricted.converged && spinor.converged);
        assert!((restricted.energy - spinor.energy).abs() < 1e-7);
        assert!(spinor.magnetic_moment < 1e-6 && spinor.spin_orbit.abs() < 1e-12);
    }
}

#[test]
fn a_noncollinear_hydrogen_atom_crystal_does_not_care_about_the_axis_of_its_moment() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (solid, basis) = solid(
        &ctx,
        &[1],
        &[[4., 4., 4.]],
        [8., 8., 8.],
        [1, 1, 1],
        &spec(1, "none"),
    );
    let options = Options {
        functional: "pbe".into(),
        smearing: 0.002,
        tolerance: 1e-9,
        max_iterations: 120,
        ..Default::default()
    };
    let mut energies = vec![];
    for start in [[0., 0., 1.], [1., 0., 0.], [0.6, 0.0, 0.8]] {
        let out = solid.solve_spinor(&basis, &options, &[start]).unwrap();
        println!(
            "start {start:?}: {:.10} moment {:.4} ({} it)",
            out.energy, out.magnetic_moment, out.iterations
        );
        assert!(out.converged);
        assert!(out.magnetic_moment > 0.9);
        energies.push(out.energy);
    }
    // The spin-polarized atom lies below the unpolarized one.
    let free = Options {
        free_moment: true,
        starts: vec![1.],
        ..options.clone()
    };
    let collinear = solid.solve(&free).unwrap();
    println!("collinear free moment {:.10}", collinear.energy);
    for e in &energies {
        assert!((e - energies[0]).abs() < 1e-7, "{energies:?}");
        assert!((e - collinear.energy).abs() < 1e-6, "{energies:?}");
    }
}

#[test]
fn the_spin_orbit_term_of_a_bromide_crystal_lowers_it_with_kramers_pairs_by_the_molecular_amount() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = [[6., 6., 6.], [6., 6., 8.9]];
    let (solid, basis) = solid(
        &ctx,
        &[35, 1],
        &positions,
        [12., 12., 12.],
        [1, 1, 1],
        &spec(1, "scalar"),
    );
    let options = Options {
        functional: "lda".into(),
        tolerance: 1e-9,
        max_iterations: 100,
        ..Default::default()
    };
    let scalar = solid.solve(&options).unwrap();
    let started = Instant::now();
    let spinor = solid.solve_spinor(&basis, &options, &[]).unwrap();
    let crystal_shift = spinor.energy - scalar.energy;
    println!(
        "crystal: scalar {:.8} spinor {:.8} shift {crystal_shift:.6} ({} it, {:.1} s) so {:.6}",
        scalar.energy,
        spinor.energy,
        spinor.iterations,
        started.elapsed().as_secs_f64(),
        spinor.spin_orbit
    );
    assert!(scalar.converged && spinor.converged);
    assert!(crystal_shift < -1e-6 && crystal_shift > -0.5);
    // Time reversal: the spinor levels at Gamma come in degenerate pairs.
    let levels = &spinor.eigenvalues[0];
    for pair in levels[..40].chunks(2) {
        assert!((pair[0] - pair[1]).abs() < 1e-6, "{pair:?}");
    }
    // The same molecule in a large box has the same lowering.
    let geometry = Geometry::new(
        vec![35, 1],
        positions.to_vec(),
        [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let integrals =
        MolecularIntegrals::new(&ctx, geometry, grid, &spec(1, "scalar"), "spectral", None)
            .unwrap();
    let options = ScfOptions {
        tolerance: 1e-9,
        max_iterations: 150,
        ..Default::default()
    };
    let so = integrals.spinor_kohn_sham("lda", 36, &options).unwrap();
    let plain = integrals
        .kohn_sham("lda", [18, 18], false, &options)
        .unwrap();
    let molecular_shift = so.electronic_energy - plain.electronic_energy;
    println!("molecule: shift {molecular_shift:.6}");
    assert!(
        (crystal_shift - molecular_shift).abs() < 0.02 * molecular_shift.abs() + 1e-5,
        "{crystal_shift} {molecular_shift}"
    );
}

#[test]
fn the_driver_runs_the_spinor_crystal_with_the_double_group_and_gives_its_forces() {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![36],
        ghosts: vec![],
        positions: vec![[3.75, 3.75, 3.75]],
        cell: [[7.5, 0., 0.], [0., 7.5, 0.], [0., 0., 7.5]],
        spec: spec(0, "scalar"),
        options: Options {
            functional: "lda".into(),
            mesh: [2, 2, 2],
            symmetry: true,
            spinor: true,
            ..Default::default()
        },
    };
    let (out, derivatives) = solve_with_forces::<f64>(&ctx, &problem, false, false).unwrap();
    assert!(out.converged && derivatives.is_none());
    assert_eq!(out.symmetry_operations, 48);
    assert_eq!(out.irreducible_kpoints.len(), 4);
    // A lone atom at a site of the cube feels no force and no shear.
    let (_, derivatives) = solve_with_forces::<f64>(&ctx, &problem, true, true).unwrap();
    let (forces, stress) = derivatives.unwrap();
    assert!(forces[0].iter().all(|f| f.abs() < 1e-6), "{forces:?}");
    let stress = stress.unwrap();
    assert!(
        (stress[0][1].abs() + stress[0][2].abs() + stress[1][2].abs()) < 1e-8,
        "{stress:?}"
    );
    assert!(
        (stress[0][0] - stress[1][1]).abs() < 1e-8 && (stress[1][1] - stress[2][2]).abs() < 1e-8
    );
}

/// A hydrogen dimer along x in a cubic cell with moment vectors on its atoms: the magnetic space
/// group of the moments (unitary operations keep them as axial vectors, antiunitary ones reverse
/// them) gives the plain energy.
#[test]
fn the_magnetic_space_group_of_a_noncollinear_dimer_crystal_gives_the_plain_energy() {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for (name, starts, minimum) in [
        (
            "ferromagnetic along [1,1,0]",
            [[1., 1., 0.], [1., 1., 0.]],
            2,
        ),
        (
            "antiferromagnetic along y",
            [[0., 1., 0.], [0., -1., 0.]],
            2,
        ),
    ] {
        let mut results = vec![];
        for group in [false, true] {
            let problem = Problem {
                numbers: vec![1, 1],
                ghosts: vec![],
                positions: vec![[3.5, 3.5, 1.75], [3.5, 3.5, 5.25]],
                cell: [[7., 0., 0.], [0., 7., 0.], [0., 0., 7.]],
                spec: spec(1, "none"),
                options: Options {
                    functional: "pbe".into(),
                    mesh: [2, 2, 2],
                    symmetry: group,
                    spinor: true,
                    spinor_starts: starts.to_vec(),
                    smearing: 0.005,
                    tolerance: 1e-9,
                    max_iterations: 120,
                    ..Default::default()
                },
            };
            let started = Instant::now();
            let (out, _) = solve_with_forces::<f64>(&ctx, &problem, false, false).unwrap();
            println!(
                "{name} group {group}: E {:.10} moment {:.4} ({} it, {:.2} s, {} unitary {} antiunitary operations, {} k)",
                out.energy,
                out.magnetic_moment,
                out.iterations,
                started.elapsed().as_secs_f64(),
                out.symmetry_operations,
                out.antiunitary_operations,
                out.irreducible_kpoints.len()
            );
            assert!(out.converged);
            results.push(out);
        }
        assert!(results[1].symmetry_operations >= minimum);
        assert!(
            (results[0].energy - results[1].energy).abs() < 1e-7,
            "{name}: {} {}",
            results[0].energy,
            results[1].energy
        );
        assert!((results[0].magnetic_moment - results[1].magnetic_moment).abs() < 1e-5);
    }
}

/// A ferromagnet along the axis of a tetragonal cell: the quarter turns about the axis are unitary
/// and the vertical mirrors are antiunitary (a mirror reverses the axial moment, time reversal
/// restores it), and an antiunitary operation maps `k` onto `-S k`: the stars of a mesh are
/// larger with them, their weights still sum to one.
#[test]
fn antiunitary_mirrors_merge_more_k_points_than_the_quarter_turns_alone() {
    use mandacaru_molecular::atom_centered::periodic::symmetry::Stars;
    let cell = Cell::new([[6., 0., 0.], [0., 6., 0.], [0., 0., 9.]]).unwrap();
    // A mesh of 8x8x2 points without any reduction, with equal weights.
    let mut mesh = vec![];
    for i in 0..8 {
        for j in 0..8 {
            for k in 0..2 {
                mesh.push(lattice::KPoint {
                    fraction: [i as f64 / 8., j as f64 / 8., k as f64 / 2.],
                    weight: 1. / 128.,
                });
            }
        }
    }
    let c4 = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]];
    let quarter_turns: Vec<[[f64; 3]; 3]> = {
        let square = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
            })
        };
        let c2 = square(c4, c4);
        let c43 = square(c2, c4);
        vec![[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], c4, c2, c43]
    };
    let mirrors = [
        [[-1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        [[1., 0., 0.], [0., -1., 0.], [0., 0., 1.]],
        [[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]],
        [[0., -1., 0.], [-1., 0., 0.], [0., 0., 1.]],
    ];
    let unitary_only = Stars::of_group(&cell, &quarter_turns, &[false; 4], false, &mesh);
    let mut all = quarter_turns.clone();
    all.extend(mirrors);
    let mut reversal = vec![false; 4];
    reversal.extend([true; 4]);
    let with_reversal = Stars::of_group(&cell, &all, &reversal, false, &mesh);
    println!(
        "stars of 128 mesh points: {} (quarter turns) {} (with antiunitary mirrors)",
        unitary_only.points.len(),
        with_reversal.points.len()
    );
    assert!(with_reversal.points.len() < unitary_only.points.len());
    for stars in [&unitary_only, &with_reversal] {
        let total: f64 = stars.points.iter().map(|p| p.weight).sum();
        assert!((total - 1.).abs() < 1e-12);
    }
}

/// An antiferromagnetic chain: the half-cell translation combined with time reversal is an
/// antiunitary element of the magnetic space group that relates `k` to `-k` (a point of a mesh
/// that is not a time-reversal-invariant one), so the star of the mesh loses a point against the
/// unitary operations alone, with the plain energy, the forces and the magnetization.
#[test]
fn antiunitary_operations_reduce_the_k_stars_of_an_antiferromagnetic_chain_with_the_plain_energy() {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve_with_forces, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut results = vec![];
    let mut last = None;
    for group in [false, true] {
        let problem = Problem {
            numbers: vec![1, 1],
            ghosts: vec![],
            positions: vec![[3.5, 3.5, 1.5], [3.5, 3.5, 5.0]],
            cell: [[7., 0., 0.], [0., 7., 0.], [0., 0., 7.]],
            spec: spec(1, "none"),
            options: Options {
                functional: "pbe".into(),
                mesh: [1, 1, 3],
                symmetry: group,
                spinor: true,
                spinor_starts: vec![[0., 1., 0.], [0., -1., 0.]],
                smearing: 0.005,
                tolerance: 1e-9,
                max_iterations: 120,
                ..Default::default()
            },
        };
        let started = Instant::now();
        let (out, derivatives) = solve_with_forces::<f64>(&ctx, &problem, true, false).unwrap();
        println!(
            "AFM chain group {group}: E {:.10} ({} it, {:.2} s, {} unitary {} antiunitary, {} k) forces {:?}",
            out.energy,
            out.iterations,
            started.elapsed().as_secs_f64(),
            out.symmetry_operations,
            out.antiunitary_operations,
            out.irreducible_kpoints.len(),
            derivatives.as_ref().map(|d| d.0.clone())
        );
        assert!(out.converged);
        results.push((out, derivatives.unwrap().0));
        last = Some(problem);
    }
    let (plain, grouped) = (&results[0], &results[1]);
    let mut last = last.unwrap();
    last.options.tolerance = 1e-4;
    assert!(grouped.0.antiunitary_operations >= 1);
    // The mesh keeps its three points without the group (time reversal does not pair k and -k
    // in a magnetized spinor state); the antiunitary half-cell translation pairs two of them.
    assert_eq!(plain.0.irreducible_kpoints.len(), 3);
    assert_eq!(grouped.0.irreducible_kpoints.len(), 2);
    // The float32 run with the antiunitary operations: the same stars, the energy to the type.
    let narrow =
        mandacaru_molecular::atom_centered::periodic::driver::solve::<f32>(&ctx, &last).unwrap();
    println!("AFM chain float32 group: E {:.6}", narrow.energy);
    assert!(narrow.converged);
    assert_eq!(narrow.irreducible_kpoints.len(), 2);
    assert!((narrow.energy - grouped.0.energy).abs() < 2e-3);
    assert!((plain.0.energy - grouped.0.energy).abs() < 1e-7);
    for (a, b) in plain.1.iter().zip(&grouped.1) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 2e-5, "{:?} {:?}", plain.1, grouped.1);
        }
    }
}

#[test]
fn the_float32_spinor_crystal_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::{solve, Problem};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = Problem {
        numbers: vec![35, 1],
        ghosts: vec![],
        positions: vec![[6., 6., 6.], [6., 6., 8.9]],
        cell: [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]],
        spec: spec(0, "scalar"),
        options: Options {
            functional: "lda".into(),
            spinor: true,
            tolerance: 1e-2,
            ..Default::default()
        },
    };
    let wide = solve::<f64>(&ctx, &problem).unwrap();
    let narrow = solve::<f32>(&ctx, &problem).unwrap();
    println!(
        "float64 {:.6} float32 {:.6} (so {:.6} {:.6})",
        wide.energy, narrow.energy, wide.spin_orbit, narrow.spin_orbit
    );
    assert!(wide.converged && narrow.converged);
    assert!((wide.energy - narrow.energy).abs() < 2e-2);
    assert!((wide.spin_orbit - narrow.spin_orbit).abs() < 2e-3);
}

/// A cubic crystal of identical atoms with or without the space group of the grid.
fn cubic_solid(
    ctx: &Context,
    positions: &[[f64; 3]],
    a: f64,
    mesh: [usize; 3],
    spec: &str,
    group: bool,
) -> (Solid<f64>, Basis) {
    let numbers = vec![36u8; positions.len()];
    let cell = [[a, 0., 0.], [0., a, 0.], [0., 0., a]];
    let geometry = Geometry::new(
        numbers.clone(),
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
        (&numbers, &charges),
        positions,
        &levels,
        lattice::mesh(mesh).unwrap(),
        group.then_some((1e-6, none)),
    )
    .unwrap();
    (solid, basis)
}

#[test]
fn the_double_group_of_a_cubic_krypton_crystal_gives_the_plain_spin_orbit_energy_and_the_j_multiplets(
) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut results = vec![];
    for group in [false, true] {
        let (solid, basis) = cubic_solid(
            &ctx,
            &[[3.75, 3.75, 3.75]],
            7.5,
            [2, 2, 2],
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
        println!(
            "group {group}: E {:.10} so {:.6} ({} it, {:.2} s, {} operations, {} k)",
            out.energy,
            out.spin_orbit,
            out.iterations,
            seconds,
            out.symmetry_operations,
            out.irreducible_kpoints.len()
        );
        assert!(out.converged);
        results.push(out);
    }
    let (plain, grouped) = (&results[0], &results[1]);
    assert_eq!(grouped.symmetry_operations, 48);
    assert!((plain.energy - grouped.energy).abs() < 1e-8);
    // The 4p shell at Gamma splits into the doubly degenerate j = 1/2 level and the fourfold
    // j = 3/2 level of the double group of the cube.
    let gamma = &grouped.eigenvalues[0];
    let (lower, upper) = (&gamma[30..32], &gamma[32..36]);
    assert!((lower[0] - lower[1]).abs() < 1e-6, "{lower:?}");
    assert!(
        upper.iter().all(|e| (e - upper[0]).abs() < 1e-6),
        "{upper:?}"
    );
    let split = upper[0] - lower[0];
    println!("4p spin-orbit splitting {split:.5} Ha");
    assert!(split > 0.003 && split < 0.08);
}
