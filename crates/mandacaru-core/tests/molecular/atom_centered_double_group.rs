//! The double group and the pair classes of the all-electron molecule: the spinor eigensolve in
//! blocks of the double group (Kramers pairs derived by time reversal) gives the whole solve's
//! energy, the pair matrix of the exact exchange built on the wedge is the whole-grid one, and the
//! energy of a spin-orbit molecule with a magnetization depends on the direction of the moment.
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::{Engine, Level};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use nalgebra::DMatrix;
use std::time::Instant;

/// A molecule on the driver's grid with the all-electron basis of `zeta` zetas and `pol`
/// polarization shells at integration `level`.
fn molecule(
    ctx: &Context,
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    relativity: &str,
    (zeta, pol, level): (u8, u8, u8),
) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions,
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"{relativity}"}}"#
    );
    MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

/// `(energy, iterations, seconds, eigensolve report)` of the spin-orbit LDA SCF of a diatomic
/// molecule with the group imposed or not.
fn spin_orbit(
    numbers: &[u8],
    separation: f64,
    symmetrize: bool,
    size: (u8, u8, u8),
) -> (
    f64,
    usize,
    f64,
    mandacaru_molecular::atom_centered::double_group::EigensolveReport,
) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = molecule(
        &ctx,
        numbers,
        vec![[7., 7., 7.], [7., 7., 7. + separation]],
        "scalar",
        size,
    );
    let options = ScfOptions {
        tolerance: 1e-9,
        max_iterations: 150,
        symmetrize,
        ..Default::default()
    };
    let electrons: usize = numbers.iter().map(|&z| z as usize).sum();
    let started = Instant::now();
    let state = integrals
        .spinor_kohn_sham("lda", electrons, &options)
        .unwrap();
    assert!(state.converged);
    let seconds = started.elapsed().as_secs_f64();
    let report = integrals.atomic.as_ref().unwrap().eigensolve_report();
    (
        state.electronic_energy,
        state.iterations.len(),
        seconds,
        report,
    )
}

#[test]
fn the_double_group_blocks_of_a_spin_orbit_dimer_give_the_whole_eigensolve_energy() {
    let (e_whole, n_whole, t_whole, off) = spin_orbit(&[35, 35], 4.3, false, (2, 1, 0));
    let (e_blocks, n_blocks, t_blocks, on) = spin_orbit(&[35, 35], 4.3, true, (2, 1, 0));
    println!(
        "Br2 spin-orbit LDA: whole {e_whole:.10} ({n_whole} it, {t_whole:.2} s, eigensolve {:.3} s in {} calls) blocks {e_blocks:.10} ({n_blocks} it, {t_blocks:.2} s, eigensolve {:.3} s in {} calls and {:.3} s whole in {}) blocks {:?} kramers {} generators {}",
        off.whole_seconds,
        off.whole_calls,
        on.blocked_seconds,
        on.blocked_calls,
        on.whole_seconds,
        on.whole_calls,
        on.dimensions,
        on.kramers_blocks,
        on.generators
    );
    assert!((e_whole - e_blocks).abs() < 1e-8, "{e_whole} {e_blocks}");
    assert_eq!(off.blocked_calls, 0);
    assert!(on.blocked_calls > 0, "no solve ran in blocks: {on:?}");
    let total: usize = on.dimensions.iter().sum();
    assert!(on.dimensions.len() > 1 && on.dimensions.iter().all(|&d| d < total));
    assert!(on.kramers_blocks > 0, "no Kramers pair was derived");
}

/// The spin-orbit levels of hydrogen bromide with the blocks (or without) and the report, at the
/// type `R`: every level of a closed-shell molecule is a Kramers pair.
fn kramers_levels<R: mandacaru_molecular::real::MolecularReal>(
    symmetrize: bool,
    tolerance: f64,
    to_f64: fn(R) -> f64,
) -> (Vec<f64>, usize, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = molecule(
        &ctx,
        &[35, 1],
        vec![[7., 7., 7.], [7., 7., 9.9]],
        "scalar",
        (1, 0, 0),
    );
    let integrals = wide.converted::<R>().unwrap();
    let options = ScfOptions {
        tolerance,
        max_iterations: 150,
        symmetrize,
        ..Default::default()
    };
    let state = integrals.spinor_kohn_sham("lda", 36, &options).unwrap();
    assert!(state.converged);
    let report = integrals.atomic.as_ref().unwrap().eigensolve_report();
    let levels = state.energies[0].iter().map(|&e| to_f64(e)).collect();
    (levels, report.blocked_calls, report.kramers_blocks)
}

#[test]
fn the_levels_of_the_double_group_blocks_are_degenerate_kramers_pairs_at_both_precisions() {
    for (symmetrize, wide) in [(true, true), (true, false), (false, true)] {
        let (levels, blocked, kramers) = if wide {
            kramers_levels::<f64>(symmetrize, 1e-9, |e| e)
        } else {
            kramers_levels::<f32>(symmetrize, 1e-4, f64::from)
        };
        let worst = levels
            .chunks(2)
            .map(|p| (p[0] - p[1]).abs() / p[0].abs().max(1.))
            .fold(0., f64::max);
        println!(
            "HBr levels {} blocks {symmetrize}: {} levels, blocked solves {blocked}, Kramers blocks {kramers}, worst relative pair splitting {worst:.2e}",
            if wide { "float64" } else { "float32" },
            levels.len()
        );
        assert!(worst < if wide { 1e-8 } else { 1e-5 }, "{worst}");
        assert_eq!(symmetrize, blocked > 0, "{blocked}");
        assert_eq!(symmetrize, kramers > 0, "{kramers}");
    }
}

#[test]
fn the_double_group_blocks_of_a_larger_basis_keep_the_energy_and_cut_the_eigensolve() {
    let (e_whole, n_whole, t_whole, off) = spin_orbit(&[35, 35], 4.3, false, (3, 2, 0));
    let (e_blocks, n_blocks, t_blocks, on) = spin_orbit(&[35, 35], 4.3, true, (3, 2, 0));
    println!(
        "Br2 spin-orbit LDA (triple zeta, two polarization shells): whole {e_whole:.10} ({n_whole} it, {t_whole:.2} s, eigensolve {:.3} s in {} calls) blocks {e_blocks:.10} ({n_blocks} it, {t_blocks:.2} s, eigensolve {:.3} s in {} calls) blocks {:?} kramers {}",
        off.whole_seconds,
        off.whole_calls,
        on.blocked_seconds,
        on.blocked_calls,
        on.dimensions,
        on.kramers_blocks
    );
    assert!((e_whole - e_blocks).abs() < 1e-8, "{e_whole} {e_blocks}");
    assert!(on.blocked_calls > 0 && on.kramers_blocks > 0);
}

/// The water molecule on the driver's grid: its PBE0 energy with the group imposed or not.
fn water_hybrid(symmetrize: bool) -> (f64, f64) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = molecule(
        &ctx,
        &[8, 1, 1],
        vec![[7., 7., 7.], [8.4305, 7., 8.1075], [5.5695, 7., 8.1075]],
        "none",
        (2, 1, 0),
    );
    let options = ScfOptions {
        tolerance: 1e-9,
        symmetrize,
        ..Default::default()
    };
    let started = Instant::now();
    let state = integrals
        .kohn_sham("pbe0", [5, 5], false, &options)
        .unwrap();
    assert!(state.converged);
    (state.electronic_energy, started.elapsed().as_secs_f64())
}

#[test]
fn the_pair_classes_of_the_wedge_give_the_exact_exchange_of_the_whole_grid() {
    let (plain, t_plain) = water_hybrid(false);
    let (wedge, t_wedge) = water_hybrid(true);
    println!(
        "water PBE0: whole grid {plain:.10} ({t_plain:.2} s) wedge {wedge:.10} ({t_wedge:.2} s)"
    );
    assert!((plain - wedge).abs() < 1e-9, "{plain} {wedge}");
}

#[test]
fn the_pair_matrix_built_on_the_wedge_is_the_whole_grid_matrix() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let numbers = [8u8, 1, 1];
    let centers = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let geometry = Geometry::new(
        numbers.to_vec(),
        centers.to_vec(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null}"#;
    let basis = Basis::build(&ctx, &geometry, spec).unwrap();
    let levels: Vec<Level> = numbers
        .iter()
        .map(|&z| Level::preset(0, z).unwrap())
        .collect();
    let engine = Engine::<f64>::new(&ctx, &basis, &numbers, &centers, &levels).unwrap();
    let eig = engine.overlap().symmetric_eigen();
    let lowdin = &eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|v| 1. / v.sqrt()))
        * eig.eigenvectors.transpose();
    engine.disable_group();
    let started = Instant::now();
    let whole = engine.pair_matrix(&ctx, &lowdin).unwrap();
    let t_whole = started.elapsed().as_secs_f64();
    let summary = engine.enable_group(1e-6).unwrap();
    let started = Instant::now();
    let wedge = engine.pair_matrix(&ctx, &lowdin).unwrap();
    let t_wedge = started.elapsed().as_secs_f64();
    let worst = whole
        .as_slice()
        .iter()
        .zip(wedge.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!(
        "pair matrix of water ({} orbitals, group order {}, wedge {} of {} points): whole {t_whole:.2} s, wedge {t_wedge:.2} s, largest difference {worst:.2e}",
        engine.m(),
        summary.order,
        summary.wedge,
        summary.points
    );
    assert!(summary.order >= 4);
    assert!(worst < 1e-11, "{worst}");
}

/// The energy of the hydrogen bromide cation with a start moment of size 1 on the bromine along
/// `axis`, by the spinor SCF with the group imposed or not: `(energy, seconds)`. With the
/// scalar-relativistic spin-orbit operator on (`orbit`) or off.
fn cation(orbit: bool, symmetrize: bool, axis: [f64; 3], tolerance: f64) -> (f64, f64) {
    let (energy, seconds, _) = cation_capped(orbit, symmetrize, axis, tolerance, 200);
    (energy, seconds)
}

fn cation_capped(
    orbit: bool,
    symmetrize: bool,
    axis: [f64; 3],
    tolerance: f64,
    max_iterations: usize,
) -> (f64, f64, usize) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = molecule(
        &ctx,
        &[35, 1],
        vec![[7., 7., 7.], [7., 7., 9.7]],
        if orbit { "scalar" } else { "none" },
        (1, 0, 0),
    );
    let options = ScfOptions {
        tolerance,
        max_iterations,
        symmetrize,
        ..Default::default()
    };
    let moment = axis;
    let started = Instant::now();
    // Without spin-orbit the open pi shell is degenerate: its electron is spread by a width.
    let state = if orbit {
        integrals.spinor_kohn_sham_noncollinear("lda", 1, &[moment, [0.; 3]], None, &options)
    } else {
        integrals.spinor_kohn_sham_noncollinear_with_smearing(
            "lda",
            1,
            &[moment, [0.; 3]],
            None,
            mandacaru_math::smearing::Smearing::FermiDirac,
            0.01,
            &options,
        )
    }
    .unwrap();
    let tail: Vec<String> = state
        .iterations
        .iter()
        .rev()
        .take(4)
        .map(|i| format!("{:.10} {:.1e}", i.energy, i.residual))
        .collect();
    let trace: Vec<String> = state
        .iterations
        .iter()
        .step_by(5)
        .map(|i| format!("{:.1e}", i.residual))
        .collect();
    println!("  residual every 5 iterations: {trace:?}");
    println!(
        "  HBr+ spin-orbit {orbit} group {symmetrize} axis {axis:?}: {:.10} converged {} ({} it) last {tail:?}",
        state.electronic_energy,
        state.converged,
        state.iterations.len()
    );
    assert!(state.converged);
    (
        state.electronic_energy,
        started.elapsed().as_secs_f64(),
        state.iterations.len(),
    )
}

#[test]
fn the_magnetic_group_of_a_moment_across_the_bond_keeps_the_plain_energy() {
    // The moment across the bond is a saddle of the energy over its directions (the bond is the
    // easy axis). The plain run reaches a residual of 1e-7 in 52 iterations. The blocks of the
    // grouped run keep the open pi shell's hole in its irrep, and the aufbau handed it back and
    // forth between two irreps whose frontier levels lie within 1e-2 Ha (317 iterations after a
    // first pass of 700 that failed, 25 s against 5 s). The run holds its occupations by maximum
    // overlap with the last density once the residual is below 1e-2: 16 iterations, 1.9 s against
    // 5.9 s (measured 2026-12-23), at the plain run's energy to every printed digit.
    let axis = [1., 0., 0.];
    let (plain, t_plain, n_plain) = cation_capped(true, false, axis, 1e-7, 700);
    let (group, t_group, n_group) = cation_capped(true, true, axis, 1e-7, 700);
    println!("HBr+ across the bond: plain {plain:.10} ({t_plain:.2} s, {n_plain} it) magnetic group {group:.10} ({t_group:.2} s, {n_group} it)");
    assert!((plain - group).abs() < 1e-9, "{plain} {group}");
    assert!(n_group <= n_plain, "{n_group} {n_plain}");
    assert!(t_group < t_plain, "{t_group} {t_plain}");
}

#[test]
fn the_spin_orbit_energy_of_a_magnetized_molecule_depends_on_the_moment_direction() {
    // The moment along the bond is the easy axis, a minimum of the energy over the directions;
    // across it the state is a saddle (the moment would turn onto the axis). The plain run
    // settles on that saddle; with the magnetic group imposed the iteration there drifts (the
    // symmetric subspace holds a slow mode: 317 iterations), so the grouped run is compared with
    // the plain one along the bond here, across it in the test above, and the crystal test does both.
    // Diagnosis (2026-12-23): the drift is the double-group blocks, not the wedge sweep or the
    // block tolerance (1e-12 and 1e-7 give the same run): with the blocks off the grouped run
    // converges (41 iterations) and follows the moment onto the easy axis, E = the bond-axis
    // energy; the blocks keep every orbital in its irreducible block, so the hole of the open
    // pi shell cannot mix between irreps and the symmetric iteration slides along a ridge.
    let axes = [([0., 0., 1.], 1e-9, true), ([1., 0., 0.], 1e-7, false)];
    let mut with = vec![];
    let mut without = vec![];
    for (axis, tolerance, grouped) in axes {
        let (plain, t_plain) = cation(true, false, axis, tolerance);
        if grouped {
            let (group, t_group) = cation(true, true, axis, tolerance);
            println!("spin-orbit HBr+ axis {axis:?}: plain {plain:.10} ({t_plain:.2} s) magnetic group {group:.10} ({t_group:.2} s)");
            assert!((plain - group).abs() < 1e-8, "{plain} {group}");
        }
        with.push(plain);
        let (free, _) = cation(false, true, axis, 1e-7);
        without.push(free);
    }
    println!(
        "anisotropy with spin-orbit {:.3e} Ha, without {:.3e} Ha",
        with[0] - with[1],
        without[0] - without[1]
    );
    assert!(
        (with[0] - with[1]).abs() > 1e-5,
        "the moment direction did not matter with spin-orbit: {with:?}"
    );
    assert!(
        (without[0] - without[1]).abs() < 1e-8,
        "the energy depends on the direction without spin-orbit: {without:?}"
    );
}

#[test]
fn the_float32_pair_matrix_built_on_the_wedge_is_the_float32_whole_grid_matrix() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let numbers = [8u8, 1, 1];
    let centers = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let geometry = Geometry::new(
        numbers.to_vec(),
        centers.to_vec(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null}"#;
    let basis = Basis::build(&ctx, &geometry, spec).unwrap();
    let levels: Vec<Level> = numbers
        .iter()
        .map(|&z| Level::preset(0, z).unwrap())
        .collect();
    let engine = Engine::<f32>::new(&ctx, &basis, &numbers, &centers, &levels).unwrap();
    let eig = engine.overlap().symmetric_eigen();
    let lowdin = &eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|v| 1. / v.sqrt()))
        * eig.eigenvectors.transpose();
    engine.disable_group();
    let whole = engine.pair_matrix(&ctx, &lowdin).unwrap();
    let summary = engine.enable_group(1e-6).unwrap();
    let wedge = engine.pair_matrix(&ctx, &lowdin).unwrap();
    let scale = whole.as_slice().iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = whole
        .as_slice()
        .iter()
        .zip(wedge.as_slice())
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("float32 pair matrix of water: largest difference {worst:.2e} of {scale:.2e}");
    assert!(summary.order >= 4);
    assert!(worst < 1e-4 * scale, "{worst} of {scale}");
}

#[test]
fn the_short_range_pair_matrix_built_on_the_wedge_is_the_whole_grid_matrix() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let numbers = [8u8, 1, 1];
    let centers = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let geometry = Geometry::new(
        numbers.to_vec(),
        centers.to_vec(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null}"#;
    let basis = Basis::build(&ctx, &geometry, spec).unwrap();
    let levels: Vec<Level> = numbers
        .iter()
        .map(|&z| Level::preset(0, z).unwrap())
        .collect();
    let engine = Engine::<f64>::new(&ctx, &basis, &numbers, &centers, &levels).unwrap();
    let eig = engine.overlap().symmetric_eigen();
    let lowdin = &eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|v| 1. / v.sqrt()))
        * eig.eigenvectors.transpose();
    // The screening parameter of HSE06.
    let kernel = engine.kernel(0.11);
    engine.disable_group();
    let started = Instant::now();
    let whole = engine
        .pair_matrix_with(&ctx, &lowdin, Some(kernel.as_ref()))
        .unwrap();
    let t_whole = started.elapsed().as_secs_f64();
    let summary = engine.enable_group(1e-6).unwrap();
    let started = Instant::now();
    let wedge = engine
        .pair_matrix_with(&ctx, &lowdin, Some(kernel.as_ref()))
        .unwrap();
    let t_wedge = started.elapsed().as_secs_f64();
    let worst = whole
        .as_slice()
        .iter()
        .zip(wedge.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!(
        "short-range pair matrix of water (group order {}): whole {t_whole:.2} s, wedge {t_wedge:.2} s, largest difference {worst:.2e}",
        summary.order
    );
    assert!(summary.order >= 4);
    assert!(worst < 1e-11, "{worst}");
}

/// The spinor hybrid energy of a molecule with the group imposed or not: `(energy, seconds)`.
fn spinor_hybrid(
    functional: &str,
    (numbers, positions): (Vec<u8>, Vec<[f64; 3]>),
    size: (u8, u8, u8),
    symmetrize: bool,
) -> (f64, f64) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = molecule(&ctx, &numbers, positions, "scalar", size);
    let options = ScfOptions {
        tolerance: 1e-9,
        symmetrize,
        ..Default::default()
    };
    let electrons: usize = numbers.iter().map(|&z| z as usize).sum();
    let started = Instant::now();
    let state = integrals
        .spinor_kohn_sham(functional, electrons, &options)
        .unwrap();
    assert!(state.converged);
    (state.electronic_energy, started.elapsed().as_secs_f64())
}

#[test]
fn the_spinor_hybrid_of_a_molecule_on_the_wedge_is_the_whole_grid_energy() {
    // Water for PBE0 (measured: whole grid 17.1 s, wedge 3.1 s); the screened hybrid on hydrogen
    // (water takes 224 s on the whole grid, 46 s on the wedge: over the test limit).
    let water = || {
        (
            vec![8u8, 1, 1],
            vec![[7., 7., 7.], [8.4305, 7., 8.1075], [5.5695, 7., 8.1075]],
        )
    };
    let hydrogen = || (vec![1u8, 1], vec![[7., 7., 7.], [7., 7., 8.4]]);
    let (plain, t_plain) = spinor_hybrid("pbe0", water(), (1, 1, 0), false);
    let (wedge, t_wedge) = spinor_hybrid("pbe0", water(), (1, 1, 0), true);
    println!(
        "water spinor pbe0: whole grid {plain:.10} ({t_plain:.2} s) wedge {wedge:.10} ({t_wedge:.2} s)"
    );
    assert!((plain - wedge).abs() < 1e-8, "pbe0: {plain} {wedge}");
    let (plain, t_plain) = spinor_hybrid("hse06", hydrogen(), (1, 0, 0), false);
    let (wedge, t_wedge) = spinor_hybrid("hse06", hydrogen(), (1, 0, 0), true);
    println!(
        "H2 spinor hse06: whole grid {plain:.10} ({t_plain:.2} s) wedge {wedge:.10} ({t_wedge:.2} s)"
    );
    assert!((plain - wedge).abs() < 1e-8, "hse06: {plain} {wedge}");
}

/// The spinor SCF of the cation `numbers` (one electron removed, a start moment of size 1 on the
/// first atom along `axis`): the plain run's ground state, and the energies reached from the
/// density of an excited hole (an orbital four below the open shell emptied, the open shell
/// completed) by the plain run and by the run with the group imposed (the maximum-overlap hold):
/// `((energy, iterations) x 3, all converged)`.
fn hole_cation(numbers: &[u8], axis: [f64; 3], depth: usize, bond: f64) -> [(f64, usize); 3] {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = molecule(
        &ctx,
        numbers,
        vec![[7., 7., 7.], [7., 7., 7. + bond]],
        "scalar",
        (1, 0, 0),
    );
    let options = |symmetrize: bool| ScfOptions {
        tolerance: 1e-8,
        max_iterations: 400,
        symmetrize,
        ..Default::default()
    };
    let electrons = numbers.iter().map(|&z| z as usize).sum::<usize>() - 1;
    let moments = [axis, [0.; 3]];
    let ground = integrals
        .spinor_kohn_sham_noncollinear("lda", 1, &moments, None, &options(false))
        .unwrap();
    assert!(ground.converged);
    let c = &ground.coefficients[0];
    let mut f = ground.occupations[0].clone();
    let hole = electrons - depth;
    assert!(f[hole] > 0.5 && f[electrons] < 0.5);
    f[hole] = 0.;
    f[electrons] = 1.;
    let mut p = DMatrix::<num_complex::Complex<f64>>::zeros(c.nrows(), c.nrows());
    for (i, w) in f.iter().enumerate() {
        if *w > 0. {
            p += c.column(i) * c.column(i).adjoint() * num_complex::Complex::new(*w, 0.);
        }
    }
    let from_hole = |symmetrize: bool| {
        let state = integrals
            .spinor_kohn_sham_from_density("lda", electrons, &options(symmetrize), &p)
            .unwrap();
        assert!(state.converged);
        (state.electronic_energy, state.iterations.len())
    };
    [
        (ground.electronic_energy, ground.iterations.len()),
        from_hole(false),
        from_hole(true),
    ]
}

/// The blocked run from the density of an excited hole reaches the state the plain run reaches
/// from it (the hold of the occupations by maximum overlap does not keep the excited hole), and
/// no state above the plain run's own start: the two runs agree and lie at or below the plain
/// ground state of the default start.
fn the_hold_follows_the_plain_run(numbers: &[u8], axis: [f64; 3], depth: usize, bond: f64) -> bool {
    let [ground, plain, blocked] = hole_cation(numbers, axis, depth, bond);
    println!(
        "{numbers:?} axis {axis:?}: plain default start {:.10} ({} it), plain from the excited hole {:.10} ({} it), blocked from the excited hole {:.10} ({} it)",
        ground.0, ground.1, plain.0, plain.1, blocked.0, blocked.1
    );
    assert!(
        (blocked.0 - plain.0).abs() < 1e-7,
        "{ground:?} {plain:?} {blocked:?}"
    );
    assert!(blocked.0 < ground.0 + 1e-7, "{ground:?} {blocked:?}");
    // Whether the excited start reaches a state the default start does not: only then is the hold
    // exercised.
    ground.0 > plain.0 + 1e-7
}

#[test]
fn the_maximum_overlap_hold_of_the_blocked_run_does_not_lock_an_excited_hole() {
    // HBr+ with the moment across the bond (the hole picks its irrep: the case the hold exists
    // for): from an excited hole both runs relax to -2633.26452216, 0.06 mHa below the plain run
    // of the default start.
    assert!(the_hold_follows_the_plain_run(
        &[35, 1],
        [1., 0., 0.],
        4,
        2.7
    ));
}

#[test]
fn the_maximum_overlap_hold_of_the_blocked_run_of_a_second_molecule_follows_the_plain_run() {
    // HCl+, the moment along and across the bond.
    the_hold_follows_the_plain_run(&[17, 1], [0., 0., 1.], 4, 2.7);
    the_hold_follows_the_plain_run(&[17, 1], [1., 0., 0.], 4, 2.7);
}

#[test]
fn the_maximum_overlap_hold_of_the_blocked_run_of_a_transition_metal_cation_follows_the_plain_run()
{
    // CuH+ (a 3d metal hydride cation), the moment along the bond: from the excited hole of a 3d
    // orbital both runs reach the same state (all the default starts reach it too, so this one
    // does not exercise the hold: the HBr+ tests do).
    the_hold_follows_the_plain_run(&[29, 1], [0., 0., 1.], 4, 2.7);
}

#[test]
fn the_maximum_overlap_hold_of_the_blocked_run_follows_the_plain_run_at_a_compressed_bond() {
    // HBr+ with the moment across a compressed bond (2.4 Bohr): the excited hole relaxes to a
    // state 43 uHa below the plain run's default start, and the blocked run reaches it too (a
    // second geometry on which the hold is exercised).
    assert!(the_hold_follows_the_plain_run(
        &[35, 1],
        [1., 0., 0.],
        4,
        2.4
    ));
}

/// The roots of a spinor reference carry the irreps of the double group (NA-4): on LiH with the
/// spin-orbit term every root is labeled by a pure irrep of the molecule's double subgroup
/// (impurity below the label gate) and the subgroup is named as a double group.
#[test]
fn the_spinor_roots_of_a_closed_shell_carry_double_group_labels() {
    use mandacaru_molecular::excitations::{excitations, Approximation, Request};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = molecule(
        &ctx,
        &[3, 1],
        vec![[7., 7., 7.], [7., 7., 10.]],
        "scalar",
        (1, 1, 0),
    );
    let options = ScfOptions {
        tolerance: 1e-9,
        max_iterations: 150,
        ..Default::default()
    };
    let state = integrals.spinor_kohn_sham("lda", 4, &options).unwrap();
    assert!(state.converged);
    let mut request = Request::new(6);
    request.approximation = Approximation::TammDancoff;
    request.tolerance = 1e-9;
    let found = excitations(&integrals, &state, &request).unwrap();
    let symmetry = &found.symmetry;
    eprintln!("{}", symmetry.summary());
    assert!(symmetry.labeled(), "{}", symmetry.summary());
    assert!(
        symmetry.subgroup.contains("double"),
        "{}",
        symmetry.subgroup
    );
    assert_eq!(symmetry.labels.len(), found.energies.len());
    for (j, label) in symmetry.labels.iter().enumerate() {
        assert!(
            label.contains("E1/2") && symmetry.impurity[j] < 1e-6,
            "root {j}: {label} impurity {:e}",
            symmetry.impurity[j]
        );
    }
    let counted: usize = symmetry.transitions.iter().map(|(_, n)| n).sum();
    assert!(counted > 0, "{counted}");
}
