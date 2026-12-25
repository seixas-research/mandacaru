//! Implicit continuum solvation (SCCS-GPE reaction field + electrolyte + cavitation) tests for
//! all-electron `NAO-AE` molecules and crystals, including exact 3D B-spline interpolation/gradient
//! accuracy, hydration energy sign/magnitude, LPB/NLPB electrolyte screening, and analytic forces
//! checked against finite differences.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{self, Problem},
    Options,
};
use mandacaru_molecular::solvation::PeriodicSpline3D;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use mandacaru_periodic::solvation::{ElectrolyteConfig, PbMode, SolventModel};
use nalgebra::Matrix3;
use std::f64::consts::PI;

fn nao_ae_spec(size: u8, level: u8) -> String {
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"none"}}"#
    )
}

#[test]
fn periodic_spline_3d_interpolates_and_differentiates_analytically() {
    let ctx = Context::new(Some(1), 1 << 28).unwrap();
    let shape = [20, 24, 18];
    let cell = Matrix3::new(
        8.0, 1.5, 0.0,
        0.0, 7.0, 0.5,
        0.0, 0.0, 9.0,
    );
    let inv = cell.try_inverse().unwrap();
    let f = |r: [f64; 3]| -> (f64, [f64; 3]) {
        let s = inv * nalgebra::Vector3::new(r[0], r[1], r[2]);
        let a = 2.0 * PI * s[0];
        let b = 2.0 * PI * s[1];
        let c = 2.0 * PI * s[2];
        let val = a.sin() * b.cos() + 0.5 * (b + c).sin();
        let ds0 = 2.0 * PI * a.cos() * b.cos();
        let ds1 = -2.0 * PI * a.sin() * b.sin() + 0.5 * 2.0 * PI * (b + c).cos();
        let ds2 = 0.5 * 2.0 * PI * (b + c).cos();
        let g = inv.transpose() * nalgebra::Vector3::new(ds0, ds1, ds2);
        (val, [g[0], g[1], g[2]])
    };
    let mut values = Vec::with_capacity(shape[0] * shape[1] * shape[2]);
    for i0 in 0..shape[0] {
        for i1 in 0..shape[1] {
            for i2 in 0..shape[2] {
                let s = nalgebra::Vector3::new(
                    i0 as f64 / shape[0] as f64,
                    i1 as f64 / shape[1] as f64,
                    i2 as f64 / shape[2] as f64,
                );
                let r = cell * s;
                values.push(f([r[0], r[1], r[2]]).0);
            }
        }
    }
    let spline = PeriodicSpline3D::new(&ctx, shape, [0.0; 3], cell, &values).unwrap();
    for &pt in &[[2.3, 3.1, 4.7], [5.9, 1.2, 7.4], [0.4, 6.3, 2.8]] {
        let (v, g) = spline.eval_value_and_grad(pt);
        let (v_ref, g_ref) = f(pt);
        assert!((v - v_ref).abs() < 1e-4, "value mismatch: {v} vs {v_ref}");
        for k in 0..3 {
            assert!(
                (g[k] - g_ref[k]).abs() < 1e-3,
                "grad[{k}] mismatch: {} vs {}",
                g[k],
                g_ref[k]
            );
        }
    }
}

#[test]
fn nao_ae_molecular_water_implicit_solvation_energy_and_forces() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let water_pos = |dz: f64| {
        vec![
            [0.0, 0.0, dz],
            [0.0, 1.430, 1.107],
            [0.0, -1.430, 1.107],
        ]
    };
    let build = |dz: f64, solvent: Option<SolventModel>| {
        let geometry = Geometry::new(
            vec![8, 1, 1],
            water_pos(dz),
            [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
        let mut integrals = MolecularIntegrals::<f64>::new(
            &ctx,
            geometry,
            grid,
            &nao_ae_spec(0, 0),
            "spectral",
            None,
        )
        .unwrap();
        if let Some(model) = solvent {
            integrals = integrals.with_solvent(model).unwrap();
        }
        integrals
    };
    let scf = ScfOptions {
        tolerance: 1e-8,
        max_iterations: 80,
        guesses: 1,
        ..ScfOptions::default()
    };
    let vac_int = build(0.0, None);
    let vac = vac_int.kohn_sham("pbe", [5, 5], false, &scf).unwrap();
    let e_vac = vac.electronic_energy + vac_int.nuclear;

    let water = SolventModel::preset("water").unwrap();
    let solv_int = build(0.0, Some(water.clone()));
    let solv = solv_int.kohn_sham("pbe", [5, 5], false, &scf).unwrap();
    let e_solv = solv.electronic_energy + solv_int.nuclear;
    let delta_g = e_solv - e_vac;
    let state = solv.solvation.as_ref().expect("solvation state present");

    assert!(solv.converged);
    assert!(
        delta_g < -0.002 && delta_g > -0.1,
        "unexpected H2O solvation energy: {delta_g:.6} Ha ({:.2} kcal/mol)",
        delta_g * 627.509
    );
    assert!(state.e_electrostatic < 0.0);
    assert!(state.e_cavitation > 0.0);
    assert!(state.surface_area > 10.0);

    // Check analytic force along z on O atom vs central finite difference!
    let grad = solv_int.gradient(&solv).unwrap();
    let g_an = grad.total.as_slice()[2];
    let h = 1e-2;
    let int_p = build(h, Some(water.clone()));
    let sp = int_p.kohn_sham("pbe", [5, 5], false, &scf).unwrap();
    let ep = sp.electronic_energy + int_p.nuclear;
    let int_m = build(-h, Some(water));
    let sm = int_m.kohn_sham("pbe", [5, 5], false, &scf).unwrap();
    let em = sm.electronic_energy + int_m.nuclear;
    let g_fd = (ep - em) / (2.0 * h);
    assert!(
        (g_an - g_fd).abs() < 3e-3,
        "molecular solvation gradient mismatch: analytic={g_an:.6}, fd={g_fd:.6}"
    );
}

#[test]
fn nao_ae_periodic_solvation_water_electrolyte_and_forces() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let make_problem = |dz: f64, solvent: Option<SolventModel>| Problem {
        numbers: vec![8, 1, 1],
        positions: vec![
            [5.0, 5.0, 5.0 + dz],
            [5.0, 6.430, 6.107],
            [5.0, 3.570, 6.107],
        ],
        cell: [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        spec: nao_ae_spec(0, 0),
        ghosts: vec![],
        options: Options {
            functional: "pbe".into(),
            mesh: [1, 1, 1],
            tolerance: 1e-8,
            max_iterations: 60,
            solvent,
            ..Options::default()
        },
    };
    let (vac_out, _) = driver::solve_filed::<f64>(&ctx, &make_problem(0.0, None), false).unwrap();
    let water = SolventModel::preset("water").unwrap();
    let (solv_out, held) =
        driver::solve_filed::<f64>(&ctx, &make_problem(0.0, Some(water.clone())), true).unwrap();
    assert!(solv_out.converged);
    let dg = solv_out.energy - vac_out.energy;
    assert!(
        dg < -0.002 && dg > -0.1,
        "unexpected periodic H2O solvation energy: {dg:.6} Ha"
    );
    let ss = solv_out.solvation.as_ref().expect("periodic solvation state");
    assert!(ss.e_electrostatic < 0.0);
    assert!(ss.e_cavitation > 0.0);

    // Analytic force vs central finite difference along z on O atom
    let derivs = held.derivatives(true).unwrap();
    let f_an = derivs.forces[0][2];
    let h = 1e-2;
    let ep = driver::solve_filed::<f64>(&ctx, &make_problem(h, Some(water.clone())), false)
        .unwrap()
        .0
        .energy;
    let em = driver::solve_filed::<f64>(&ctx, &make_problem(-h, Some(water.clone())), false)
        .unwrap()
        .0
        .energy;
    let f_fd = -(ep - em) / (2.0 * h);
    assert!(
        (f_an - f_fd).abs() < 3e-3,
        "periodic solvation force mismatch: analytic={f_an:.6}, fd={f_fd:.6}"
    );

    // Nonlinear PB electrolyte run also converges cleanly
    let nlpb = water.with_electrolyte(ElectrolyteConfig {
        concentration_m: 0.5,
        pb_mode: PbMode::Nonlinear,
        ..ElectrolyteConfig::default()
    });
    let (el_out, _) =
        driver::solve_filed::<f64>(&ctx, &make_problem(0.0, Some(nlpb)), false).unwrap();
    assert!(el_out.converged);
    assert!(el_out.solvation.as_ref().unwrap().e_ionic >= 0.0);
}
