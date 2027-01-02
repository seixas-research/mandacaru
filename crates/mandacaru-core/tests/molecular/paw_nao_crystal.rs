//! Physical integration tests for periodic `PAW-NAO` crystals (3D bulk, 1D chain, supercell
//! folding, restoring forces and stress, EOS zero-stress consistency, and float32 refusal).

use mandacaru_math::{smearing::Smearing, Context};
use mandacaru_molecular::atom_centered::periodic::{
    paw::{check_precision, PawCrystal, PawCrystalProblem},
    solid::Options,
};
use mandacaru_paw::{basis_recipe::Recipe, record::PawDataset};
use std::{path::PathBuf, sync::Arc};

const ANG_TO_BOHR: f64 = 1.889_726_124_625_770_2;
const HA_BOHR3_TO_GPA: f64 = 29_421.015_697;

fn load_dataset(ctx: &Context, set: &str, symbol: &str) -> Arc<PawDataset> {
    let base = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/home/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v4".to_string()
    });
    let path = PathBuf::from(base)
        .join(set)
        .join(format!("{symbol}.parquet"));
    Arc::new(PawDataset::read(ctx, &path).expect("read PAW dataset"))
}

fn si_primitive(a_ang: f64) -> ([[f64; 3]; 3], Vec<[f64; 3]>) {
    let a = a_ang * ANG_TO_BOHR;
    let cell = [
        [0.0, 0.5 * a, 0.5 * a],
        [0.5 * a, 0.0, 0.5 * a],
        [0.5 * a, 0.5 * a, 0.0],
    ];
    let pos = vec![[0.0, 0.0, 0.0], [0.25 * a, 0.25 * a, 0.25 * a]];
    (cell, pos)
}

fn solve_si(
    ctx: &Context,
    cell: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    mesh: [usize; 3],
    need_derivs: bool,
) -> (f64, Vec<[f64; 3]>, Option<[[f64; 3]; 3]>) {
    let ds = load_dataset(ctx, "lda-sr", "Si");
    let n_atoms = positions.len();
    let options = Options {
        functional: "lda".into(),
        mesh,
        smearing: 0.003_674_932_217_565_499,
        scheme: Smearing::FermiDirac,
        tolerance: 1e-9,
        max_iterations: 80,
        ..Default::default()
    };
    let prob = PawCrystalProblem {
        numbers: vec![14; n_atoms],
        positions,
        cell,
        datasets: vec![ds],
        atoms_species: vec![0; n_atoms],
        recipes: vec![Recipe::new(2, 1, None)],
        integration_level: 0,
        options: options.clone(),
    };
    let crystal = PawCrystal::build(ctx, &prob).expect("build PAW-NAO Si crystal");
    let (out, state) = crystal.solve(&options).expect("solve PAW-NAO Si crystal");
    assert!(out.converged, "PAW-NAO Si crystal did not converge");
    if need_derivs {
        let (f, s) = crystal
            .derivatives(&state, true)
            .expect("PAW-NAO derivatives");
        (out.energy, f, s)
    } else {
        (out.energy, vec![], None)
    }
}

/// Fit E(V) = a + b V^(-2/3) + c V^(-4/3) + d V^(-2) (3rd-order Birch-Murnaghan polynomial in
/// V^(-2/3)) and return `(V0, B0_GPa)`.
fn fit_birch_murnaghan(volumes: &[f64], energies: &[f64]) -> (f64, f64) {
    let n = volumes.len();
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[i] = volumes[i].powf(-2.0 / 3.0);
    }
    let mut a_mat = nalgebra::DMatrix::<f64>::zeros(4, 4);
    let mut rhs = nalgebra::DVector::<f64>::zeros(4);
    for i in 0..n {
        let row = [1.0, x[i], x[i].powi(2), x[i].powi(3)];
        for r in 0..4 {
            rhs[r] += row[r] * energies[i];
            for c in 0..4 {
                a_mat[(r, c)] += row[r] * row[c];
            }
        }
    }
    let coef = a_mat.lu().solve(&rhs).expect("BM linear solve");
    // dE/dx = c1 + 2 c2 x + 3 c3 x^2 = 0
    let disc = (4.0 * coef[2] * coef[2] - 12.0 * coef[1] * coef[3]).sqrt();
    let x1 = (-2.0 * coef[2] + disc) / (6.0 * coef[3]);
    let x2 = (-2.0 * coef[2] - disc) / (6.0 * coef[3]);
    let x_mid = x[n / 2];
    let x0 = if (x1 - x_mid).abs() < (x2 - x_mid).abs() {
        x1
    } else {
        x2
    };
    let v0 = x0.powf(-1.5);
    let d2e_dx2 = 2.0 * coef[2] + 6.0 * coef[3] * x0;
    // dx/dV = -(2/3) V^(-5/3) => d^2E/dV^2 at x0 = (4/9) V0^(-10/3) d^2E/dx^2
    let b0_ha_bohr3 = v0 * (4.0 / 9.0) * v0.powf(-10.0 / 3.0) * d2e_dx2;
    (v0, b0_ha_bohr3 * HA_BOHR3_TO_GPA)
}

#[test]
fn float32_is_refused_by_name() {
    use mandacaru_math::storage::Precision;
    let err = check_precision(Precision::Float32).expect_err("float32 must be refused for PAW-NAO");
    let msg = err.to_string();
    assert!(
        msg.contains("PAW-NAO") && msg.contains("float64"),
        "unexpected error: {msg}"
    );
    check_precision(Precision::Float64).expect("float64 must be accepted");
}

#[test]
fn strained_cell_stress_and_displaced_atom_force_restore_silicon() {
    let ctx = Context::new(None, 2 << 30).unwrap();
    // Compressed bulk Si (2x2x2 k-mesh): tensile stress is negative (crystal pushes outward).
    let (cell_c, pos_c) = si_primitive(5.05);
    let (_, _, s_c) = solve_si(&ctx, cell_c, pos_c, [2, 2, 2], true);
    let s_c = s_c.unwrap();
    assert!(
        s_c[0][0] < -1e-4 && s_c[1][1] < -1e-4 && s_c[2][2] < -1e-4,
        "compressed Si should have negative tensile stress, got {s_c:?}"
    );

    // Expanded bulk Si with atom 1 displaced along +x: tensile stress positive, restoring force Fx < 0.
    let (cell_e, mut pos_e) = si_primitive(5.80);
    pos_e[1][0] += 0.15;
    let (_, f_e, s_e) = solve_si(&ctx, cell_e, pos_e, [2, 2, 2], true);
    let s_e = s_e.unwrap();
    assert!(
        s_e[0][0] > 1e-4 && s_e[1][1] > 1e-4 && s_e[2][2] > 1e-4,
        "expanded Si should have positive tensile stress, got {s_e:?}"
    );
    assert!(
        f_e[1][0] < -1e-3 && f_e[0][0] > 1e-3,
        "displaced Si atom must feel a restoring force, got {f_e:?}"
    );
    let net_f: [f64; 3] = std::array::from_fn(|k| f_e[0][k] + f_e[1][k]);
    let net_norm = (net_f[0].powi(2) + net_f[1].powi(2) + net_f[2].powi(2)).sqrt();
    assert!(
        net_norm < 1e-10,
        "net force must vanish by translational invariance, got {net_norm:.3e}"
    );
}

#[test]
fn stress_vanishes_at_equilibrium_lattice_constant() {
    let ctx = Context::new(None, 2 << 30).unwrap();
    let lattice_grid = [5.20, 5.30, 5.40, 5.50, 5.60];
    let mut volumes = Vec::with_capacity(lattice_grid.len());
    let mut energies = Vec::with_capacity(lattice_grid.len());
    for &a_ang in &lattice_grid {
        let (cell, pos) = si_primitive(a_ang);
        let a_bohr = a_ang * ANG_TO_BOHR;
        volumes.push(0.25 * a_bohr.powi(3));
        energies.push(solve_si(&ctx, cell, pos, [2, 2, 2], false).0);
    }
    let (v0, b0_gpa) = fit_birch_murnaghan(&volumes, &energies);
    let a0_ang = (4.0 * v0).cbrt() / ANG_TO_BOHR;
    assert!(
        (5.1..5.8).contains(&a0_ang) && (50.0..150.0).contains(&b0_gpa),
        "EOS parameters out of physical range: a0={a0_ang:.4} A, B0={b0_gpa:.1} GPa"
    );
    let (cell_eq, pos_eq) = si_primitive(a0_ang);
    let (_, _, stress_eq) = solve_si(&ctx, cell_eq, pos_eq, [2, 2, 2], true);
    let s = stress_eq.unwrap();
    let iso = (s[0][0] + s[1][1] + s[2][2]) / 3.0;
    assert!(
        iso.abs() < 1e-4,
        "isotropic stress at EOS a0={a0_ang:.4} A must vanish within fit, got {iso:+.3e} Ha/Bohr^3"
    );
}

#[test]
fn supercell_2x1x1_matches_primitive_cell_with_two_kpoints() {
    let ctx = Context::new(None, 2 << 30).unwrap();
    let (cell, pos) = si_primitive(5.43);
    let (e_prim, _, _) = solve_si(&ctx, cell, pos.clone(), [2, 1, 1], false);

    // 2x1x1 supercell along lattice vector a0 at Gamma.
    let super_cell = [
        [2.0 * cell[0][0], 2.0 * cell[0][1], 2.0 * cell[0][2]],
        cell[1],
        cell[2],
    ];
    let mut super_pos = pos.clone();
    for p in &pos {
        super_pos.push([p[0] + cell[0][0], p[1] + cell[0][1], p[2] + cell[0][2]]);
    }
    let (e_super, _, _) = solve_si(&ctx, super_cell, super_pos, [1, 1, 1], false);
    let diff_per_atom = (e_super / 4.0 - e_prim / 2.0).abs();
    assert!(
        diff_per_atom < 5e-5,
        "2x1x1 supercell E/atom ({:.8}) must match primitive [2,1,1] k-mesh ({:.8}), diff={diff_per_atom:.2e}",
        e_super / 4.0,
        e_prim / 2.0
    );
}

#[test]
fn one_dimensional_lih_chain_runs_with_zero_transverse_stress() {
    let ctx = Context::new(None, 2 << 30).unwrap();
    let a = 3.60 * ANG_TO_BOHR;
    let vac = 10.0 * ANG_TO_BOHR;
    let cell = [[a, 0.0, 0.0], [0.0, vac, 0.0], [0.0, 0.0, vac]];
    let pos = vec![[0.0, 0.0, 0.0], [0.46 * a, 0.05, 0.0]];
    let ds_li = load_dataset(&ctx, "lda-sr", "Li");
    let ds_h = load_dataset(&ctx, "lda-sr", "H");
    let options = Options {
        functional: "lda".into(),
        mesh: [2, 1, 1],
        isolated: [false, true, true],
        smearing: 0.0,
        tolerance: 1e-9,
        max_iterations: 80,
        ..Default::default()
    };
    let prob = PawCrystalProblem {
        numbers: vec![3, 1],
        positions: pos,
        cell,
        datasets: vec![ds_li, ds_h],
        atoms_species: vec![0, 1],
        recipes: vec![Recipe::new(2, 1, None), Recipe::new(2, 1, None)],
        integration_level: 0,
        options: options.clone(),
    };
    let crystal = PawCrystal::build(&ctx, &prob).expect("build 1D LiH chain");
    let (out, state) = crystal.solve(&options).expect("solve 1D LiH chain");
    assert!(out.converged, "1D LiH chain did not converge");
    let (forces, stress) = crystal.derivatives(&state, true).expect("1D derivatives");
    let stress = stress.unwrap();
    let net_norm = (0..3)
        .map(|k| (forces[0][k] + forces[1][k]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(net_norm < 1e-10, "1D net force = {net_norm:.2e}");
    assert!(
        stress[1][1].abs() < 1e-14 && stress[2][2].abs() < 1e-14,
        "transverse stress of 1D chain must be identically zero, got {stress:?}"
    );
}
