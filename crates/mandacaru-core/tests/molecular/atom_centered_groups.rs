//! The point group of the atom-centered grid: the wedge sweeps reproduce the whole-grid sweeps
//! (density, Hartree and exchange-correlation matrices, a Kohn-Sham loop), a density that breaks
//! the group is swept whole, and the magnetic operations of a molecule are classified.
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Geometry, LengthUnit};
use mandacaru_molecular::atom_centered::groups::{
    classify_operations, magnetic_operations, OperationKind,
};
use mandacaru_molecular::atom_centered::{Engine, Level};
use mandacaru_periodic::space_group::double_group::su2;
use nalgebra::{DMatrix, Matrix3};
use std::time::Instant;

fn spec(size: u8) -> String {
    // Size index: 0 is SZ, 1 is DZP, 2 is TZ2P (zetas, polarization shells).
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null}}"#
    )
}

fn setup(numbers: &[u8], centers: &[[f64; 3]], size: u8, level: u8) -> (Context, Engine<f64>) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let geometry = Geometry::new(
        numbers.to_vec(),
        centers.to_vec(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(&ctx, &geometry, &spec(size)).unwrap();
    let levels: Vec<Level> = numbers
        .iter()
        .map(|&z| Level::preset(level, z).unwrap())
        .collect();
    let engine = Engine::<f64>::new(&ctx, &basis, numbers, centers, &levels).unwrap();
    (ctx, engine)
}

fn water() -> (Context, Engine<f64>) {
    setup(
        &[8, 1, 1],
        &[[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]],
        1,
        1,
    )
}

/// The Kohn-Sham loop on the engine (linear mixing): its energy, density matrices and iterations.
fn scf(
    engine: &Engine<f64>,
    electrons: (usize, usize),
    xc: &str,
) -> (f64, [DMatrix<f64>; 2], usize) {
    let m = engine.m();
    let s = engine.overlap();
    let one = engine.kinetic() + engine.nuclear_attraction();
    let eig = s.clone().symmetric_eigen();
    let x = &eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|v| 1. / v.sqrt()))
        * eig.eigenvectors.transpose();
    let mut d = [DMatrix::<f64>::zeros(m, m), DMatrix::<f64>::zeros(m, m)];
    let counts = [electrons.0, electrons.1];
    let mut energy = 0.;
    let mut iterations = 0;
    for iteration in 0..60 {
        iterations = iteration + 1;
        let total = &d[0] + &d[1];
        let (e_h, j) = engine.coulomb(&total).unwrap();
        let (e_xc, v) = engine.exchange_correlation(xc, &d).unwrap();
        energy = total.component_mul(&one).sum() + e_h + e_xc;
        let mut next = [DMatrix::<f64>::zeros(m, m), DMatrix::<f64>::zeros(m, m)];
        for spin in 0..2 {
            let f = &one + &j + &v[spin];
            let e2 = (x.transpose() * f * &x).symmetric_eigen();
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| e2.eigenvalues[a].total_cmp(&e2.eigenvalues[b]));
            let c = &x * &e2.eigenvectors;
            for &k in order.iter().take(counts[spin]) {
                next[spin] += c.column(k) * c.column(k).transpose();
            }
        }
        let change: f64 = (0..2)
            .map(|s| (&next[s] - &d[s]).abs().max())
            .fold(0., f64::max);
        for spin in 0..2 {
            d[spin] = if iteration == 0 {
                next[spin].clone()
            } else {
                &d[spin] * 0.5 + &next[spin] * 0.5
            };
        }
        if change < 1e-7 {
            break;
        }
    }
    (energy, d, iterations)
}

#[test]
fn water_keeps_c2v_on_the_grid_and_the_wedge_is_a_quarter_of_it() {
    let (_ctx, engine) = water();
    let summary = engine.enable_group(1e-6).expect("water has a point group");
    println!("{summary:?}");
    assert_eq!(summary.order, 4, "{summary:?}");
    assert_eq!(summary.geometric_order, 4);
    let quarter = summary.points as f64 / 4.;
    assert!(
        (summary.wedge as f64) > quarter && (summary.wedge as f64) < 1.15 * quarter,
        "{summary:?}"
    );
}

#[test]
fn the_wedge_sweeps_reproduce_the_whole_grid_sweeps_of_a_symmetric_density() {
    let (_ctx, engine) = water();
    let (_, d, _) = scf(&engine, (5, 5), "pbe");
    let total = &d[0] + &d[1];
    let (e_full, j_full) = engine.coulomb(&total).unwrap();
    let (x_full, v_full) = engine.exchange_correlation("pbe", &d).unwrap();
    let (t_full, w_full) = engine.exchange_correlation("r2scan", &d).unwrap();
    engine.enable_group(1e-6).unwrap();
    let (e_w, j_w) = engine.coulomb(&total).unwrap();
    let (x_w, v_w) = engine.exchange_correlation("pbe", &d).unwrap();
    let (t_w, w_w) = engine.exchange_correlation("r2scan", &d).unwrap();
    println!(
        "dE_H {:e} dJ {:e} dE_xc {:e} dV {:e} dE_meta {:e} dW {:e}",
        e_w - e_full,
        (&j_w - &j_full).abs().max(),
        x_w - x_full,
        (&v_w[0] - &v_full[0]).abs().max(),
        t_w - t_full,
        (&w_w[0] - &w_full[0]).abs().max()
    );
    assert!((e_w - e_full).abs() < 1e-10);
    assert!((&j_w - &j_full).abs().max() < 1e-10);
    assert!((x_w - x_full).abs() < 1e-10);
    assert!((&v_w[0] - &v_full[0]).abs().max() < 1e-10);
    assert!((&v_w[1] - &v_full[1]).abs().max() < 1e-10);
    assert!((t_w - t_full).abs() < 1e-10);
    assert!((&w_w[0] - &w_full[0]).abs().max() < 1e-10);
}

#[test]
fn a_kohn_sham_loop_on_the_wedge_reaches_the_energy_of_the_whole_grid() {
    let (_ctx, engine) = water();
    let t0 = Instant::now();
    let (e_off, _, n_off) = scf(&engine, (5, 5), "pbe");
    let off = t0.elapsed().as_secs_f64();
    engine.enable_group(1e-6).unwrap();
    let t1 = Instant::now();
    let (e_on, _, n_on) = scf(&engine, (5, 5), "pbe");
    let on = t1.elapsed().as_secs_f64();
    println!(
        "water PBE: off {e_off:.10} ({n_off} it, {off:.2} s) on {e_on:.10} ({n_on} it, {on:.2} s)"
    );
    assert!((e_on - e_off).abs() < 1e-9, "{e_off} {e_on}");
    assert_eq!(n_on, n_off);
    assert!(on < off, "the wedge is not faster: {on} against {off}");
}

#[test]
fn a_density_that_breaks_the_group_is_swept_over_the_whole_grid() {
    let (_ctx, engine) = water();
    let (_, d, _) = scf(&engine, (5, 5), "pbe");
    let m = engine.m();
    let mut broken = d[0].clone();
    for a in 0..m {
        broken[(a, a)] *= 1. + 0.01 * (a as f64 + 1.) / m as f64;
    }
    let (e_off, j_off) = engine.coulomb(&broken).unwrap();
    engine.enable_group(1e-6).unwrap();
    let (e_on, j_on) = engine.coulomb(&broken).unwrap();
    assert_eq!(e_off.to_bits(), e_on.to_bits());
    assert_eq!((&j_off - &j_on).abs().max(), 0.);
}

#[test]
fn the_float32_wedge_sweeps_reproduce_the_float32_whole_grid_sweeps() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let centers = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let geometry = Geometry::new(
        vec![8, 1, 1],
        centers.to_vec(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(&ctx, &geometry, &spec(1)).unwrap();
    let levels: Vec<Level> = [8u8, 1, 1]
        .iter()
        .map(|&z| Level::preset(0, z).unwrap())
        .collect();
    let engine = Engine::<f32>::new(&ctx, &basis, &[8, 1, 1], &centers, &levels).unwrap();
    let m = engine.m();
    // A symmetric density matrix: the sum of the group images of a random-looking one is built
    // by the engine's own overlap, S^-1 restricted to the occupied-like diagonal.
    let s = engine.overlap();
    let mut d = DMatrix::<f32>::zeros(m, m);
    for a in 0..m {
        d[(a, a)] = 0.05;
    }
    let d = &d * &s * 0.5;
    let d = (&d + d.transpose()) * 0.5;
    let (e_full, j_full) = engine.coulomb(&d).unwrap();
    let (x_full, v_full) = engine
        .exchange_correlation("pbe", std::slice::from_ref(&d))
        .unwrap();
    let summary = engine.enable_group(1e-6).expect("a float32 group");
    assert_eq!(summary.order, 4);
    let applies = engine.group_applies(std::slice::from_ref(&d));
    println!("float32 applies {applies}");
    let (e_w, j_w) = engine.coulomb(&d).unwrap();
    let (x_w, v_w) = engine
        .exchange_correlation("pbe", std::slice::from_ref(&d))
        .unwrap();
    println!(
        "f32 dE_H {:e} dJ {:e} dE_xc {:e} dV {:e}",
        e_w - e_full,
        (&j_w - &j_full).abs().max(),
        x_w - x_full,
        (&v_w[0] - &v_full[0]).abs().max()
    );
    assert!((e_w - e_full).abs() < 1e-3 * e_full.abs().max(1.));
    assert!((&j_w - &j_full).abs().max() < 1e-3);
    assert!((x_w - x_full).abs() < 1e-3 * x_full.abs().max(1.));
    assert!((&v_w[0] - &v_full[0]).abs().max() < 1e-3);
}

#[test]
fn an_asymmetric_molecule_has_no_group() {
    let (_ctx, engine) = setup(
        &[8, 1, 1],
        &[[0., 0., 0.], [1.4305, 0.1, 1.1075], [-1.2, 0., 1.3]],
        0,
        0,
    );
    assert!(engine.enable_group(1e-6).is_none());
}

#[test]
fn the_magnetic_operations_of_a_dimer_and_of_water_are_classified() {
    let w = magnetic_operations(
        &[[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]],
        &[8, 1, 1],
        &[[0.; 3]; 3],
        true,
        1e-6,
    )
    .unwrap();
    assert_eq!(w.counts(), (4, 0));
    // An antiferromagnetic homonuclear dimer, no spin-orbit: the operations that exchange the
    // atoms flip the spin channels; the others keep them.
    let dimer = [[0., 0., -0.7], [0., 0., 0.7]];
    let afm = [[0., 0., 1.], [0., 0., -1.]];
    let a = magnetic_operations(&dimer, &[1, 1], &afm, false, 1e-6).unwrap();
    let (unitary, flipping) = a.counts();
    println!("{} {:?}", a.label, a.kinds);
    assert_eq!(unitary + flipping, a.kinds.len(), "{:?}", a.kinds);
    assert_eq!(unitary, flipping, "half of the group flips the channels");
    // The ferromagnetic dimer along z with spin-orbit: the rotations about z and the mirror
    // through the bond center are unitary, the vertical mirrors and the perpendicular half turns
    // are antiunitary (the type III group), so half the group is each.
    let fm = [[0., 0., 1.], [0., 0., 1.]];
    let f = magnetic_operations(&dimer, &[1, 1], &fm, true, 1e-6).unwrap();
    let (unitary, anti) = f.counts();
    println!("{} {:?}", f.label, f.kinds);
    assert_eq!(unitary, anti, "{:?}", f.kinds);
    assert!(f.kinds.iter().all(|k| *k != OperationKind::Broken));
    // A moment along x keeps fewer operations unitary.
    let tilted = [[1., 0., 0.], [1., 0., 0.]];
    let t = magnetic_operations(&dimer, &[1, 1], &tilted, true, 1e-6).unwrap();
    assert!(t.counts().0 <= f.counts().0);
}

#[test]
fn the_spinor_lift_of_a_half_turn_squares_to_minus_one() {
    let c2z = Matrix3::new(-1., 0., 0., 0., -1., 0., 0., 0., 1.);
    let u = su2(&c2z);
    let mut square = [[num_complex::Complex::new(0., 0.); 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            for k in 0..2 {
                square[r][c] += u[r][k] * u[k][c];
            }
        }
    }
    assert!((square[0][0].re + 1.).abs() < 1e-12 && square[0][0].im.abs() < 1e-12);
    assert!((square[1][1].re + 1.).abs() < 1e-12);
    assert!(square[0][1].norm() < 1e-12);
    // The mirror z -> -z acts on the axial spin as the half turn about z.
    let sigma_z = Matrix3::new(1., 0., 0., 0., 1., 0., 0., 0., -1.);
    let m = su2(&sigma_z);
    let t = su2(&Matrix3::new(-1., 0., 0., 0., -1., 0., 0., 0., 1.));
    for r in 0..2 {
        for c in 0..2 {
            assert!((m[r][c] - t[r][c]).norm() < 1e-12);
        }
    }
    let kinds = classify_operations(
        &[Matrix3::identity(), c2z],
        &[vec![0], vec![0]],
        &[[0., 0., 1.]],
        true,
        1e-6,
    );
    assert_eq!(kinds, vec![OperationKind::Unitary, OperationKind::Unitary]);
}

/// The Kohn-Sham energy of aligned NAO-AE water through the molecular driver, with the point
/// group imposed (`ScfOptions::symmetrize`: the projection and the sweeps over the wedge) or not.
fn driver_water(symmetrize: bool, unrestricted: bool) -> (f64, usize, f64) {
    use mandacaru_math::SpatialGrid;
    use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![[7., 7., 7.], [8.4305, 7., 8.1075], [5.5695, 7., 8.1075]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":1,"relativity":"none"}"#;
    let integrals =
        MolecularIntegrals::<f64>::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let started = Instant::now();
    let state = integrals
        .kohn_sham(
            "pbe",
            [5, 5],
            unrestricted,
            &ScfOptions {
                tolerance: 1e-9,
                symmetrize,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(state.converged);
    (
        state.electronic_energy + integrals.nuclear,
        state.iterations.len(),
        started.elapsed().as_secs_f64(),
    )
}

#[test]
fn the_driver_scf_of_water_with_the_group_imposed_has_the_energy_of_the_plain_one() {
    let (plain, n_plain, t_plain) = driver_water(false, false);
    let (grouped, n_grouped, t_grouped) = driver_water(true, false);
    println!(
        "driver water RKS PBE: plain {plain:.10} ({n_plain} it, {t_plain:.2} s) grouped {grouped:.10} ({n_grouped} it, {t_grouped:.2} s)"
    );
    assert!((plain - grouped).abs() < 1e-8, "{plain} {grouped}");
}

#[test]
fn an_antiferromagnetic_pair_is_swept_on_the_wedge_through_its_spin_flip() {
    // A stretched dimer: up electrons on the first atom, down on the second. The half turns and
    // the inversion that exchange the atoms exchange the channels; the other operations keep them.
    let (_ctx, engine) = setup(&[1, 1], &[[0., 0., -2.], [0., 0., 2.]], 1, 0);
    let m = engine.m();
    let n = m / 2;
    let mut up = DMatrix::<f64>::zeros(m, m);
    let mut down = DMatrix::<f64>::zeros(m, m);
    for i in 0..n {
        up[(i, i)] = 0.4;
        down[(i + n, i + n)] = 0.4;
    }
    let d = [up.clone(), down.clone()];
    let (e_full, v_full) = engine.exchange_correlation("pbe", &d).unwrap();
    let summary = engine
        .enable_group(1e-6)
        .expect("a dimer has a point group");
    println!("{summary:?}");
    assert!(engine.group_applies(&d), "the flip is not used");
    let (e_wedge, v_wedge) = engine.exchange_correlation("pbe", &d).unwrap();
    println!(
        "dE {:e} dV {:e} {:e}",
        e_wedge - e_full,
        (&v_wedge[0] - &v_full[0]).abs().max(),
        (&v_wedge[1] - &v_full[1]).abs().max()
    );
    assert!((e_wedge - e_full).abs() < 1e-10);
    assert!((&v_wedge[0] - &v_full[0]).abs().max() < 1e-10);
    assert!((&v_wedge[1] - &v_full[1]).abs().max() < 1e-10);
    // A pair that is neither invariant nor exchanged is swept whole.
    let mut skew = d.clone();
    skew[1][(n, n)] = 0.1;
    assert!(!engine.group_applies(&skew));
    // The ferromagnetic pair keeps the whole group with no flip.
    let ferro = [up.clone() + down.clone(), DMatrix::<f64>::zeros(m, m)];
    assert!(engine.group_applies(&ferro));
}

/// The spinor exchange-correlation sweep of a magnetized hydrogen molecule on the wedge is the
/// whole-grid sweep: the half turns across the bond reverse an axis along it (antiunitary), and
/// with the axis across the bond the half turns about the bond and the mirrors through it are
/// antiunitary too; for a nonmagnetic density time reversal
/// is the only extra element and no operation is antiunitary.
#[test]
fn the_spinor_exchange_correlation_on_the_wedge_follows_the_axial_and_antiunitary_action() {
    let (_ctx, engine) = setup(&[1, 1], &[[0., 0., -0.7], [0., 0., 0.7]], 1, 1);
    let (_, d, _) = scf(&engine, (1, 1), "pbe");
    let n = &d[0] + &d[1];
    let m = n.nrows();
    let zero = DMatrix::<f64>::zeros(m, m);
    for (axis, antiunitary) in [([0., 0., 1.], true), ([1., 0., 0.], true)] {
        let ao = [
            n.clone(),
            &n * (0.3 * axis[0]),
            &n * (0.3 * axis[1]),
            &n * (0.3 * axis[2]),
        ];
        let (e_full, v_full) = engine.spinor_exchange_correlation("pbe", &ao).unwrap();
        let summary = engine.enable_group(1e-6).unwrap();
        let signs = engine
            .spinor_group_signs(&ao)
            .expect("the state keeps the group it was built with");
        let (e_wedge, v_wedge) = engine.spinor_exchange_correlation("pbe", &ao).unwrap();
        engine.disable_group();
        let worst = (0..4)
            .map(|c| (&v_wedge[c] - &v_full[c]).abs().max())
            .fold(0., f64::max);
        println!(
            "axis {axis:?}: order {} signs {signs:?} dE {:e} dV {worst:e}",
            summary.order,
            e_wedge - e_full
        );
        assert!(signs.iter().any(|&s| s < 0) == antiunitary, "{signs:?}");
        assert!((e_wedge - e_full).abs() < 1e-10);
        assert!(worst < 1e-10);
    }
    // No magnetization: every operation is unitary.
    let ao = [n.clone(), zero.clone(), zero.clone(), zero];
    engine.enable_group(1e-6).unwrap();
    let signs = engine.spinor_group_signs(&ao).unwrap();
    assert!(signs.iter().all(|&s| s > 0));
}

/// A molecule on the driver's grid with the all-electron basis at integration `level`.
fn spinor_molecule(
    ctx: &Context,
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    relativity: &str,
    level: u8,
) -> mandacaru_molecular::MolecularIntegrals {
    use mandacaru_math::SpatialGrid;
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
        r#"{{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"{relativity}"}}"#
    );
    mandacaru_molecular::MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None)
        .unwrap()
}

/// `(energy, iterations, seconds, force on the second atom along the bond, net force)` of the
/// spin-orbit hydrogen bromide molecule, with the group imposed or not.
fn spin_orbit_hbr(symmetrize: bool) -> (f64, usize, f64, f64, f64) {
    use mandacaru_molecular::ScfOptions;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = spinor_molecule(
        &ctx,
        &[35, 1],
        vec![[7., 7., 7.], [7., 7., 9.9]],
        "scalar",
        0,
    );
    let options = ScfOptions {
        tolerance: 1e-9,
        max_iterations: 150,
        symmetrize,
        ..Default::default()
    };
    let started = Instant::now();
    let state = integrals.spinor_kohn_sham("lda", 36, &options).unwrap();
    assert!(state.converged);
    let seconds = started.elapsed().as_secs_f64();
    let g = integrals.gradient(&state).unwrap();
    let t = g.total.as_slice();
    (
        state.electronic_energy,
        state.iterations.len(),
        seconds,
        t[5],
        t[2] + t[5],
    )
}

#[test]
fn the_spin_orbit_scf_of_hydrogen_bromide_on_the_wedge_has_the_plain_energy_and_force() {
    let (e_plain, n_plain, t_plain, f_plain, _) = spin_orbit_hbr(false);
    let (e_wedge, n_wedge, t_wedge, f_wedge, net) = spin_orbit_hbr(true);
    println!(
        "HBr spin-orbit LDA: plain {e_plain:.10} ({n_plain} it, {t_plain:.2} s, F {f_plain:.8}) wedge {e_wedge:.10} ({n_wedge} it, {t_wedge:.2} s, F {f_wedge:.8}) net {net:.1e}"
    );
    assert!((e_plain - e_wedge).abs() < 1e-8, "{e_plain} {e_wedge}");
    assert!((f_plain - f_wedge).abs() < 1e-7, "{f_plain} {f_wedge}");
    assert!(net.abs() < 1e-5);
    // The stretched bond is pulled back.
    assert!(f_wedge > 0.);
}

/// The spinor SCF and analytic gradient of a lithium hydride molecule with a hybrid functional,
/// group imposed or not: `(energy, gradient, gradient seconds)`.
fn spinor_hybrid_lih(symmetrize: bool, functional: &str) -> (f64, Vec<f64>, f64) {
    use mandacaru_molecular::ScfOptions;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = spinor_molecule(
        &ctx,
        &[3, 1],
        vec![[7., 7., 7.], [7., 7., 10.2]],
        "scalar",
        0,
    );
    let options = ScfOptions {
        tolerance: 1e-9,
        max_iterations: 150,
        symmetrize,
        ..Default::default()
    };
    let state = integrals.spinor_kohn_sham(functional, 4, &options).unwrap();
    assert!(state.converged);
    let started = Instant::now();
    let g = integrals.gradient(&state).unwrap();
    (
        state.electronic_energy,
        g.total.as_slice().to_vec(),
        started.elapsed().as_secs_f64(),
    )
}

#[test]
fn the_gradient_of_a_spinor_hybrid_molecule_on_the_wedge_is_the_plain_gradient() {
    let (e_plain, g_plain, t_plain) = spinor_hybrid_lih(false, "pbe0");
    let (e_wedge, g_wedge, t_wedge) = spinor_hybrid_lih(true, "pbe0");
    let worst = g_plain
        .iter()
        .zip(&g_wedge)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!(
        "spinor LiH pbe0: plain E {e_plain:.10} grad {t_plain:.2} s; wedge E {e_wedge:.10} grad {t_wedge:.2} s; max |dF| {worst:.2e}"
    );
    assert!((e_plain - e_wedge).abs() < 1e-8, "{e_plain} {e_wedge}");
    assert!(worst < 1e-7, "{g_plain:?} {g_wedge:?}");
    // The stretched bond is pulled back and the net force vanishes.
    assert!(g_wedge[5] > 0.);
    assert!((g_wedge[2] + g_wedge[5]).abs() < 1e-5);
}

#[test]
fn a_hybrid_functional_with_the_group_requested_sweeps_the_wedge_with_the_plain_energy() {
    use mandacaru_molecular::ScfOptions;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = spinor_molecule(&ctx, &[1, 1], vec![[7., 7., 6.3], [7., 7., 7.7]], "none", 0);
    let run = |symmetrize: bool| {
        let options = ScfOptions {
            tolerance: 1e-9,
            symmetrize,
            ..Default::default()
        };
        let state = integrals
            .kohn_sham("pbe0", [1, 1], false, &options)
            .unwrap();
        assert!(state.converged);
        state.electronic_energy
    };
    let (plain, asked) = (run(false), run(true));
    println!("H2 PBE0: plain {plain:.10} group requested {asked:.10}");
    assert!((plain - asked).abs() < 1e-10, "{plain} {asked}");
}

#[test]
fn the_float32_spin_orbit_scf_and_force_on_the_wedge_are_the_float32_plain_ones() {
    use mandacaru_molecular::ScfOptions;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = spinor_molecule(
        &ctx,
        &[35, 1],
        vec![[7., 7., 7.], [7., 7., 9.9]],
        "scalar",
        0,
    );
    let narrow = wide.converted::<f32>().unwrap();
    let run = |symmetrize: bool| {
        let options = ScfOptions {
            tolerance: 1e-4,
            max_iterations: 150,
            symmetrize,
            ..Default::default()
        };
        let state = narrow.spinor_kohn_sham("lda", 36, &options).unwrap();
        assert!(state.converged);
        let g = narrow.gradient(&state).unwrap();
        (
            f64::from(state.electronic_energy),
            f64::from(g.total.as_slice()[5]),
        )
    };
    let (e_plain, f_plain) = run(false);
    let (e_wedge, f_wedge) = run(true);
    println!("float32 HBr: plain {e_plain:.4} {f_plain:.7} wedge {e_wedge:.4} {f_wedge:.7}");
    // The float32 sums of the whole grid are the noisy ones (measured 13.6 mHa off at -2633 Ha); the
    // wedge is held to the float64 energy of the same molecule at a tenth of that.
    let reference = {
        let options = ScfOptions {
            tolerance: 1e-7,
            max_iterations: 150,
            symmetrize: true,
            ..Default::default()
        };
        wide.spinor_kohn_sham("lda", 36, &options)
            .unwrap()
            .electronic_energy
    };
    assert!((e_wedge - reference).abs() < 2e-3, "{e_wedge} {reference}");
    assert!((e_plain - e_wedge).abs() < 2e-2, "{e_plain} {e_wedge}");
    assert!((f_plain - f_wedge).abs() < 5e-4, "{f_plain} {f_wedge}");
}

/// The energy and bond force of the one-electron hydrogen molecule ion with a spin axis off the
/// bond, by the spinor SCF with the group imposed or not (the operations that turn the axis are
/// antiunitary or broken: the wedge keeps the ones the state respects).
fn tilted_cation(symmetrize: bool, axis: [f64; 3]) -> (f64, f64) {
    use mandacaru_molecular::ScfOptions;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = spinor_molecule(&ctx, &[1, 1], vec![[7., 7., 6.], [7., 7., 8.]], "none", 0);
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 150,
        symmetrize,
        ..Default::default()
    };
    let norm = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    let moment = axis.map(|v| 0.5 * v / norm);
    let state = integrals
        .spinor_kohn_sham_noncollinear("pbe", 1, &[moment, moment], None, &options)
        .unwrap();
    assert!(state.converged);
    let g = integrals.gradient(&state).unwrap();
    (state.electronic_energy, g.total.as_slice()[5])
}

#[test]
fn a_noncollinear_magnetic_molecule_on_the_wedge_keeps_the_plain_energy_and_force() {
    for axis in [[0., 0., 1.], [1., 0., 0.], [0.3, 0.2, 0.9]] {
        let (e_plain, f_plain) = tilted_cation(false, axis);
        let (e_wedge, f_wedge) = tilted_cation(true, axis);
        println!(
            "axis {axis:?}: plain {e_plain:.10} {f_plain:.8} wedge {e_wedge:.10} {f_wedge:.8}"
        );
        assert!((e_plain - e_wedge).abs() < 1e-8, "{e_plain} {e_wedge}");
        assert!((f_plain - f_wedge).abs() < 1e-7, "{f_plain} {f_wedge}");
    }
}

/// Water's SCF and analytic gradient (Hartree per Bohr) with the group imposed or not, and the
/// seconds of each.
fn water_force(
    symmetrize: bool,
    functional: &str,
    zeta: u8,
    level: u8,
) -> (f64, Vec<f64>, f64, f64) {
    use mandacaru_math::SpatialGrid;
    use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![[7., 7., 7.], [8.4305, 7., 8.1075], [5.5695, 7., 8.1075]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let polarization = zeta - 1;
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{polarization},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"none"}}"#
    );
    let integrals =
        MolecularIntegrals::<f64>::new(&ctx, geometry, grid, &spec, "spectral", None).unwrap();
    let started = Instant::now();
    let state = integrals
        .kohn_sham(
            functional,
            [5, 5],
            false,
            &ScfOptions {
                tolerance: 1e-9,
                symmetrize,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(state.converged);
    let scf_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let g = integrals.gradient(&state).unwrap();
    (
        state.electronic_energy + integrals.nuclear,
        g.total.as_slice().to_vec(),
        scf_seconds,
        started.elapsed().as_secs_f64(),
    )
}

/// Water turned about an arbitrary axis: the grid of the lab axes drops its operations, the grid
/// in the frame of the molecule's group keeps the whole `C2v` and the aligned molecule's energy.
#[test]
fn a_water_molecule_turned_off_the_axes_keeps_c2v_on_an_oriented_grid() {
    let aligned = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let turn = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(nalgebra::Vector3::new(1., 2., 3.)),
        0.7,
    );
    let turned: Vec<[f64; 3]> = aligned
        .iter()
        .map(|p| {
            let v = turn * nalgebra::Vector3::from(*p);
            [v[0], v[1], v[2]]
        })
        .collect();
    let build = |centers: &[[f64; 3]], oriented: bool| -> (Context, Engine<f64>) {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let numbers = [8u8, 1, 1];
        let geometry = Geometry::new(
            numbers.to_vec(),
            centers.to_vec(),
            [[0.; 3]; 3],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let basis = Basis::build(&ctx, &geometry, &spec(1)).unwrap();
        let levels: Vec<Level> = numbers
            .iter()
            .map(|&z| Level::preset(1, z).unwrap())
            .collect();
        let engine =
            Engine::<f64>::new_oriented(&ctx, &basis, &numbers, centers, &levels, oriented)
                .unwrap();
        (ctx, engine)
    };
    let (_a, reference) = build(&aligned, false);
    let order_aligned = reference.enable_group(1e-6).unwrap().order;
    let (e_aligned, _, _) = scf(&reference, (5, 5), "pbe");
    let (_b, lab) = build(&turned, false);
    let order_lab = lab.enable_group(1e-6).map_or(1, |s| s.order);
    let (_c, oriented) = build(&turned, true);
    let summary = oriented.enable_group(1e-6).unwrap();
    let t = Instant::now();
    let (e_oriented, _, _) = scf(&oriented, (5, 5), "pbe");
    println!(
        "water turned: wedge order {order_lab} on the lab grid, {} on the oriented one (aligned {order_aligned}); E aligned {e_aligned:.10} oriented {e_oriented:.10} ({:.2} s)",
        summary.order,
        t.elapsed().as_secs_f64()
    );
    assert_eq!(order_aligned, 4);
    assert!(order_lab < 4);
    assert_eq!(summary.order, 4);
    assert!(
        (e_aligned - e_oriented).abs() < 1e-8,
        "{e_aligned} {e_oriented}"
    );
}

fn collinear_force_on_the_wedge(functional: &str, zeta: u8, level: u8) {
    let (e_plain, g_plain, s_plain, t_plain) = water_force(false, functional, zeta, level);
    let (e_wedge, g_wedge, s_wedge, t_wedge) = water_force(true, functional, zeta, level);
    println!(
        "water {functional}: plain E {e_plain:.10} scf {s_plain:.2} s grad {t_plain:.2} s; wedge E {e_wedge:.10} scf {s_wedge:.2} s grad {t_wedge:.2} s; max |dF| {:.2e}",
        g_plain
            .iter()
            .zip(&g_wedge)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max)
    );
    assert!((e_plain - e_wedge).abs() < 1e-8);
    for (a, b) in g_plain.iter().zip(&g_wedge) {
        assert!((a - b).abs() < 1e-7, "{g_plain:?} {g_wedge:?}");
    }
    // The three atoms feel no net force.
    let net: f64 = (0..3).map(|a| g_wedge[3 * a + 2]).sum();
    assert!(net.abs() < 1e-5, "{net}");
}

#[test]
fn the_gradient_of_a_collinear_gga_molecule_on_the_wedge_is_the_plain_gradient() {
    collinear_force_on_the_wedge("pbe", 2, 1);
}

#[test]
fn the_gradient_of_a_collinear_meta_gga_molecule_on_the_wedge_is_the_plain_gradient() {
    collinear_force_on_the_wedge("r2scan", 2, 1);
}

#[test]
fn the_gradient_of_a_collinear_hybrid_molecule_on_the_wedge_is_the_plain_gradient() {
    // The exact-exchange gradient sweeps one point of each orbit and completes the per-atom
    // terms by the group average: equal to the whole-grid sweep to roundoff.
    collinear_force_on_the_wedge("pbe0", 1, 1);
}

#[test]
fn the_gradient_of_a_collinear_screened_hybrid_molecule_on_the_wedge_is_the_plain_gradient() {
    // The coarse integration grid keeps the four screened-exchange runs inside the 90 s limit.
    collinear_force_on_the_wedge("hse06", 1, 0);
}

/// The occupied orbitals (`m x 5`, atomic basis) of the one-electron Hamiltonian of an engine.
fn core_orbitals<R: mandacaru_models::grid_xc::GridReal + nalgebra::RealField>(
    engine: &Engine<R>,
    occupied: usize,
) -> DMatrix<R> {
    let s = engine.overlap();
    let eig = s.symmetric_eigen();
    let lowdin = &eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|v| R::constant(1.) / v.sqrt()))
        * eig.eigenvectors.transpose();
    let h = engine.kinetic() + engine.nuclear_attraction();
    let reduced = &lowdin * h * &lowdin;
    let solved = reduced.symmetric_eigen();
    let mut order: Vec<usize> = (0..solved.eigenvalues.len()).collect();
    order.sort_by(|&a, &b| {
        solved.eigenvalues[a]
            .partial_cmp(&solved.eigenvalues[b])
            .unwrap()
    });
    let columns: Vec<_> = order[..occupied]
        .iter()
        .map(|&i| &lowdin * solved.eigenvectors.column(i))
        .collect();
    DMatrix::from_columns(&columns)
}

fn exchange_gradient_on_the_wedge(omega: f64) {
    use mandacaru_molecular::atom_centered::exchange::exchange_gradient;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let centers = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let geometry = Geometry::new(
        vec![8, 1, 1],
        centers.to_vec(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(&ctx, &geometry, &spec(0)).unwrap();
    let levels: Vec<Level> = [8u8, 1, 1]
        .iter()
        .map(|&z| Level::preset(1, z).unwrap())
        .collect();
    let engine = Engine::<f64>::new(&ctx, &basis, &[8, 1, 1], &centers, &levels).unwrap();
    let x = core_orbitals(&engine, 5);
    {
        let t = Instant::now();
        let (p_full, g_full) =
            exchange_gradient(&engine, &basis, std::slice::from_ref(&x), 2., 0.25, omega).unwrap();
        let t_full = t.elapsed().as_secs_f64();
        let summary = engine.enable_group(1e-6).unwrap();
        assert_eq!(summary.order, 4);
        let t = Instant::now();
        let (p_wedge, g_wedge) =
            exchange_gradient(&engine, &basis, std::slice::from_ref(&x), 2., 0.25, omega).unwrap();
        let t_wedge = t.elapsed().as_secs_f64();
        engine.disable_group();
        let worst = p_full
            .iter()
            .zip(&p_wedge)
            .chain(g_full.iter().zip(&g_wedge))
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        let size = p_full
            .iter()
            .chain(&g_full)
            .map(|v| v.abs())
            .fold(0., f64::max);
        println!(
            "exchange gradient of water omega {omega}: whole {t_full:.2} s wedge {t_wedge:.2} s, largest term {size:.3e}, largest difference {worst:.2e}"
        );
        assert!(size > 1e-3);
        assert!(worst < 1e-10, "{worst}");
    }
}

#[test]
fn the_exchange_gradient_on_the_wedge_is_the_whole_grid_gradient_to_roundoff() {
    exchange_gradient_on_the_wedge(0.);
}

#[test]
fn the_screened_exchange_gradient_on_the_wedge_is_the_whole_grid_gradient_to_roundoff() {
    exchange_gradient_on_the_wedge(0.11);
}

/// The float32 exchange gradient on the oriented grid of a turned water molecule: the wedge terms
/// are the whole-grid terms of float32 (no float64 in the route).
#[test]
fn the_float32_exchange_gradient_on_the_wedge_of_a_turned_water_molecule_is_the_whole_grid() {
    use mandacaru_molecular::atom_centered::exchange::exchange_gradient;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let aligned = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let turn = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(nalgebra::Vector3::new(1., 2., 3.)),
        0.7,
    );
    let centers: Vec<[f64; 3]> = aligned
        .iter()
        .map(|p| {
            let v = turn * nalgebra::Vector3::from(*p);
            [v[0], v[1], v[2]]
        })
        .collect();
    let geometry = Geometry::new(
        vec![8, 1, 1],
        centers.clone(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(&ctx, &geometry, &spec(0)).unwrap();
    let levels: Vec<Level> = [8u8, 1, 1]
        .iter()
        .map(|&z| Level::preset(0, z).unwrap())
        .collect();
    let engine =
        Engine::<f32>::new_oriented(&ctx, &basis, &[8, 1, 1], &centers, &levels, true).unwrap();
    let x = core_orbitals(&engine, 5);
    let (p_full, g_full) =
        exchange_gradient(&engine, &basis, std::slice::from_ref(&x), 2., 0.25, 0.).unwrap();
    let summary = engine.enable_group(1e-5).expect("a float32 group");
    assert_eq!(summary.order, 4);
    let (p_wedge, g_wedge) =
        exchange_gradient(&engine, &basis, std::slice::from_ref(&x), 2., 0.25, 0.).unwrap();
    let worst = p_full
        .iter()
        .zip(&p_wedge)
        .chain(g_full.iter().zip(&g_wedge))
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    let size = p_full
        .iter()
        .chain(&g_full)
        .map(|v| v.abs())
        .fold(0., f32::max);
    println!("f32 turned water exchange gradient: largest term {size:.3e}, difference {worst:.2e}");
    assert!(size > 1e-3);
    assert!(worst < 1e-3 * size.max(1.), "{worst} {size}");
}

/// The float32 engine on the oriented grid of a water molecule turned off the axes: the group of
/// order four is kept and its wedge sweeps are the whole-grid sweeps of float32.
#[test]
fn the_float32_wedge_on_the_oriented_grid_of_a_turned_water_molecule_is_the_whole_grid() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let aligned = [[0., 0., 0.], [1.4305, 0., 1.1075], [-1.4305, 0., 1.1075]];
    let turn = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(nalgebra::Vector3::new(1., 2., 3.)),
        0.7,
    );
    let centers: Vec<[f64; 3]> = aligned
        .iter()
        .map(|p| {
            let v = turn * nalgebra::Vector3::from(*p);
            [v[0], v[1], v[2]]
        })
        .collect();
    let geometry = Geometry::new(
        vec![8, 1, 1],
        centers.clone(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(&ctx, &geometry, &spec(1)).unwrap();
    let levels: Vec<Level> = [8u8, 1, 1]
        .iter()
        .map(|&z| Level::preset(0, z).unwrap())
        .collect();
    let engine =
        Engine::<f32>::new_oriented(&ctx, &basis, &[8, 1, 1], &centers, &levels, true).unwrap();
    let m = engine.m();
    let s = engine.overlap();
    let mut d = DMatrix::<f32>::zeros(m, m);
    for a in 0..m {
        d[(a, a)] = 0.05;
    }
    let d = &d * &s * 0.5;
    let d = (&d + d.transpose()) * 0.5;
    let (e_full, j_full) = engine.coulomb(&d).unwrap();
    let (x_full, v_full) = engine
        .exchange_correlation("pbe", std::slice::from_ref(&d))
        .unwrap();
    let summary = engine.enable_group(1e-5).expect("a float32 group");
    assert_eq!(summary.order, 4);
    let (e_w, j_w) = engine.coulomb(&d).unwrap();
    let (x_w, v_w) = engine
        .exchange_correlation("pbe", std::slice::from_ref(&d))
        .unwrap();
    println!(
        "f32 turned water: dE_H {:e} dJ {:e} dE_xc {:e} dV {:e}",
        e_w - e_full,
        (&j_w - &j_full).abs().max(),
        x_w - x_full,
        (&v_w[0] - &v_full[0]).abs().max()
    );
    assert!((e_w - e_full).abs() < 1e-3 * e_full.abs().max(1.));
    assert!((&j_w - &j_full).abs().max() < 1e-3);
    assert!((x_w - x_full).abs() < 1e-3 * x_full.abs().max(1.));
    assert!((&v_w[0] - &v_full[0]).abs().max() < 1e-3);
}
