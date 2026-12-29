//! The forces and stress of the spinor (noncollinear, spin-orbit) all-electron crystal: without
//! spin-orbit coupling and magnetism they are the restricted crystal's for every functional family
//! (semilocal, meta-GGA, hybrid, screened hybrid, nonlocal correlation); the spin-orbit forces of a
//! bromide crystal balance and restore the stretched bond.
use super::atom_centered_periodic_spinor::spec;
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::Options;
use std::time::Instant;

fn dimer_problem(
    numbers: [u8; 2],
    relativity: &str,
    z: f64,
    functional: &str,
    mesh: [usize; 3],
) -> mandacaru_molecular::atom_centered::periodic::driver::Problem {
    mandacaru_molecular::atom_centered::periodic::driver::Problem {
        numbers: numbers.to_vec(),
        ghosts: vec![],
        positions: vec![[6., 6., 6.], [6., 6., 6. + z]],
        cell: [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]],
        spec: spec(1, relativity),
        options: Options {
            functional: functional.into(),
            mesh,
            tolerance: 1e-9,
            max_iterations: 100,
            spinor: true,
            ..Default::default()
        },
    }
}

/// Without spin-orbit the spinor crystal is the restricted one, so are its forces and stress.
fn spinor_forces_equal_the_restricted_ones(functional: &str, mesh: [usize; 3]) {
    use mandacaru_molecular::atom_centered::periodic::driver::solve_with_forces;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut spinor = dimer_problem([1, 1], "none", 1.8, functional, mesh);
    spinor.cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
    spinor.positions = vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]];
    spinor.options.tolerance = 1e-8;
    if matches!(functional, "pbe0" | "hse06" | "r2scan") || functional.contains("rvv10") {
        // The exact exchange solves one Poisson problem per pair of bands, rVV10 a pair sum over
        // the points and the meta-GGA a kinetic-energy density and its potential per gradient
        // component: the smallest size.
        spinor.spec = spec(0, "none");
    }
    if functional.contains("rvv10") {
        // The pair sum of the nonlocal term runs over every pair of points: a smaller cell.
        spinor.cell = [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]];
        spinor.positions = vec![[2., 2., 1.3], [2., 2., 2.7]];
        spinor.options.nonlocal_reach = 3.;
    }
    let mut restricted = spinor.clone();
    restricted.options.spinor = false;
    let (oa, a) = solve_with_forces::<f64>(&ctx, &spinor, true, true).unwrap();
    let (ob, b) = solve_with_forces::<f64>(&ctx, &restricted, true, true).unwrap();
    println!(
        "{functional}: E spinor {:.10} restricted {:.10} exchange {:?} {:?} ops {} {}",
        oa.energy,
        ob.energy,
        oa.exact_exchange,
        ob.exact_exchange,
        oa.symmetry_operations,
        ob.symmetry_operations
    );
    println!(
        "{functional}: levels spinor {:?} restricted {:?} iterations {} {}",
        &oa.eigenvalues[0][..4],
        &ob.eigenvalues[0][..2],
        oa.iterations,
        ob.iterations
    );
    let (fa, sa) = a.unwrap();
    let (fb, sb) = b.unwrap();
    println!("{functional}: spinor {fa:?} restricted {fb:?}");
    for (x, y) in fa.iter().zip(&fb) {
        for k in 0..3 {
            assert!((x[k] - y[k]).abs() < 1e-6, "{fa:?} {fb:?}");
        }
    }
    let (sa, sb) = (sa.unwrap(), sb.unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert!((sa[i][j] - sb[i][j]).abs() < 1e-7, "{sa:?} {sb:?}");
        }
    }
    // The dimer feels a force, equal and opposite on its two atoms (no net force).
    assert!(fa[0][2].abs() > 1e-3 && (fa[0][2] + fa[1][2]).abs() < 1e-6);
}

#[test]
fn the_forces_and_stress_of_a_spinor_crystal_on_a_k_mesh_without_spin_orbit_are_the_restricted_ones(
) {
    spinor_forces_equal_the_restricted_ones("lda", [2, 1, 1]);
}

#[test]
fn the_forces_and_stress_of_a_spinor_gga_crystal_without_spin_orbit_are_the_restricted_ones() {
    spinor_forces_equal_the_restricted_ones("pbe", [1, 1, 1]);
}

#[test]
fn the_forces_and_stress_of_a_spinor_hybrid_crystal_without_spin_orbit_are_the_restricted_ones() {
    spinor_forces_equal_the_restricted_ones("pbe0", [1, 1, 1]);
}

/// The hybrid spinor crystal with the space group: the semilocal part and the electrostatics use
/// it, the exact exchange of the closed shell is invariant itself.
#[test]
fn a_spinor_hybrid_crystal_with_the_space_group_has_the_plain_energy_and_forces() {
    use mandacaru_molecular::atom_centered::periodic::driver::solve_with_forces;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut results = vec![];
    for group in [false, true] {
        let mut problem = dimer_problem([1, 1], "none", 1.8, "pbe0", [1, 1, 1]);
        problem.cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
        problem.positions = vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]];
        problem.spec = spec(0, "none");
        problem.options.symmetry = group;
        let started = Instant::now();
        let (out, derivatives) = solve_with_forces::<f64>(&ctx, &problem, true, false).unwrap();
        println!(
            "pbe0 spinor H2 crystal group {group}: E {:.10} ({} it, {:.2} s, {} operations) F {:?}",
            out.energy,
            out.iterations,
            started.elapsed().as_secs_f64(),
            out.symmetry_operations,
            derivatives.as_ref().map(|d| d.0[0])
        );
        assert!(out.converged);
        results.push((out, derivatives.unwrap().0));
    }
    assert!(results[1].0.symmetry_operations > 1);
    assert!((results[0].0.energy - results[1].0.energy).abs() < 2e-7);
    for (a, b) in results[0].1.iter().zip(&results[1].1) {
        for k in 0..3 {
            assert!(
                (a[k] - b[k]).abs() < 2e-5,
                "{:?} {:?}",
                results[0].1,
                results[1].1
            );
        }
    }
}

#[test]
fn the_forces_and_stress_of_a_spinor_hse06_crystal_without_spin_orbit_are_the_restricted_ones() {
    spinor_forces_equal_the_restricted_ones("hse06", [1, 1, 1]);
}

#[test]
fn the_forces_and_stress_of_a_spinor_rvv10_crystal_without_spin_orbit_are_the_restricted_ones() {
    spinor_forces_equal_the_restricted_ones("pbe+rvv10", [1, 1, 1]);
}

#[test]
fn the_forces_and_stress_of_a_spinor_meta_gga_crystal_without_spin_orbit_are_the_restricted_ones() {
    spinor_forces_equal_the_restricted_ones("r2scan", [1, 1, 1]);
}

/// The spin-orbit term of a bromide crystal enters the forces: they balance (no net force), the
/// stretched bond is pulled back, and the spin-orbit change of the force is small but nonzero.
#[test]
fn the_spin_orbit_forces_of_a_bromide_crystal_balance_and_restore_the_stretched_bond() {
    use mandacaru_molecular::atom_centered::periodic::driver::solve_with_forces;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = dimer_problem([35, 1], "scalar", 3.3, "lda", [1, 1, 1]);
    let (out, d) = solve_with_forces::<f64>(&ctx, &problem, true, true).unwrap();
    let (forces, stress) = d.unwrap();
    println!(
        "HBr cell: E {:.8} forces {forces:?} stress {stress:?}",
        out.energy
    );
    assert!(out.converged && out.spin_orbit.abs() > 1e-6);
    for k in 0..3 {
        assert!((forces[0][k] + forces[1][k]).abs() < 2e-4, "{forces:?}");
    }
    // H sits above Br at a stretched distance: the bond pulls it down.
    assert!(forces[1][2] < -1e-3 && forces[0][2] > 1e-3, "{forces:?}");
}

/// The spin-orbit forces and stress of a bromide crystal with the space group (and the double-group
/// blocks of its k-points) are the ones of the run without it.
#[test]
fn the_forces_and_stress_of_a_spin_orbit_crystal_with_the_space_group_are_the_plain_ones() {
    use mandacaru_molecular::atom_centered::periodic::driver::solve_with_forces;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut results = vec![];
    for symmetry in [false, true] {
        let mut problem = dimer_problem([35, 1], "scalar", 3.3, "lda", [1, 1, 1]);
        problem.options.symmetry = symmetry;
        let started = Instant::now();
        let (out, d) = solve_with_forces::<f64>(&ctx, &problem, true, true).unwrap();
        println!(
            "HBr cell symmetry {symmetry}: E {:.10} ops {} ({:.1} s)",
            out.energy,
            out.symmetry_operations,
            started.elapsed().as_secs_f64()
        );
        assert!(out.converged);
        results.push((out, d.unwrap()));
    }
    let (plain, (fp, sp)) = &results[0];
    let (grouped, (fg, sg)) = &results[1];
    assert!(grouped.symmetry_operations > plain.symmetry_operations);
    assert!((plain.energy - grouped.energy).abs() < 1e-8);
    for (x, y) in fp.iter().zip(fg) {
        for k in 0..3 {
            assert!((x[k] - y[k]).abs() < 1e-7, "{fp:?} {fg:?}");
        }
    }
    let (sp, sg) = (sp.unwrap(), sg.unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert!((sp[i][j] - sg[i][j]).abs() < 1e-7, "{sp:?} {sg:?}");
        }
    }
}

/// The float32 spinor crystal with the exact exchange or the nonlocal correlation follows the
/// float64 one to the type (the same energy of the same cell, one k-point).
fn float32_follows_float64(functional: &str) {
    use mandacaru_molecular::atom_centered::periodic::driver::solve;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = dimer_problem([1, 1], "none", 1.8, functional, [1, 1, 1]);
    problem.cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
    problem.positions = vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]];
    problem.spec = spec(0, "none");
    problem.options.symmetry = true;
    problem.options.tolerance = 1e-5;
    if functional.contains("rvv10") {
        problem.cell = [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]];
        problem.positions = vec![[2., 2., 1.3], [2., 2., 2.7]];
        problem.options.nonlocal_reach = 3.;
    }
    let started = Instant::now();
    let wide = solve::<f64>(&ctx, &problem).unwrap();
    let narrow = solve::<f32>(&ctx, &problem).unwrap();
    println!(
        "{functional}: float64 {:.7} float32 {:.7} ({:.1} s)",
        wide.energy,
        narrow.energy,
        started.elapsed().as_secs_f64()
    );
    assert!(wide.converged);
    assert!(narrow.converged);
    assert!((wide.energy - narrow.energy).abs() < 1e-3);
}

#[test]
fn the_float32_spinor_hybrid_crystal_follows_the_float64_one() {
    float32_follows_float64("pbe0");
}

#[test]
fn the_float32_spinor_rvv10_crystal_follows_the_float64_one() {
    float32_follows_float64("pbe+rvv10");
}
