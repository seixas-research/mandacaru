use mandacaru_math::{units::HARTREE_TO_EV, Geometry, LengthUnit};
use mandacaru_models::mbd::{functional_mbd_beta, mbd_rsscs, MbdOptions};

/// 5-point central finite difference force check in eV/Angstrom with step `eps_angstrom`.
fn assert_forces_match_5pt_fd(
    numbers: &[u8],
    pos_angstrom: &[[f64; 3]],
    functional: &str,
    options: &MbdOptions,
    eps_angstrom: f64,
    tol_ev_ang: f64,
    label: &str,
) -> f64 {
    let geom = Geometry::new(
        numbers.to_vec(),
        pos_angstrom.to_vec(),
        [[0.0; 3]; 3],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let res = mbd_rsscs(&geom, functional, options).unwrap();

    // Net force must vanish by translational invariance
    let max_f_mag = res
        .forces_ev_angstrom
        .iter()
        .flat_map(|f| f.iter())
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max);
    for axis in 0..3 {
        let sum_f: f64 = res.forces_ev_angstrom.iter().map(|f| f[axis]).sum();
        assert!(
            sum_f.abs() < 1e-10 * (1.0 + max_f_mag),
            "{label}: net force on axis {axis} is {sum_f}"
        );
    }

    let mut eval_opts = options.clone();
    eval_opts.gradients = false;

    let mut max_err = 0.0_f64;
    for atom in 0..numbers.len() {
        for axis in 0..3 {
            let eval_at = |delta: f64| -> f64 {
                let mut pos = pos_angstrom.to_vec();
                pos[atom][axis] += delta;
                let g = Geometry::new(
                    numbers.to_vec(),
                    pos,
                    [[0.0; 3]; 3],
                    [false; 3],
                    LengthUnit::Angstrom,
                )
                .unwrap();
                mbd_rsscs(&g, functional, &eval_opts).unwrap().energy_ev
            };

            let ep2 = eval_at(2.0 * eps_angstrom);
            let ep1 = eval_at(eps_angstrom);
            let em1 = eval_at(-eps_angstrom);
            let em2 = eval_at(-2.0 * eps_angstrom);

            let fd_force = -(-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * eps_angstrom);
            let analytic = res.forces_ev_angstrom[atom][axis];
            let err = (analytic - fd_force).abs();
            max_err = max_err.max(err);
            assert!(
                err <= tol_ev_ang,
                "{label} atom={atom} axis={axis}: analytic={analytic:.12e} vs 5pt-FD={fd_force:.12e} (err={err:.3e} > tol={tol_ev_ang:.3e})"
            );
        }
    }
    max_err
}

#[test]
fn mbd_quadrature_converges_below_1e8_ha() {
    let geom = Geometry::new(
        vec![8, 1, 1],
        vec![
            [0.0, 0.0, 0.119262],
            [0.0, 0.763239, -0.477047],
            [0.0, -0.763239, -0.477047],
        ],
        [[0.0; 3]; 3],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();

    let opts_15 = MbdOptions {
        n_freq: 15,
        gradients: false,
        ..Default::default()
    };
    let opts_40 = MbdOptions {
        n_freq: 40,
        gradients: false,
        ..Default::default()
    };

    let e15 = mbd_rsscs(&geom, "pbe", &opts_15).unwrap().energy_ha;
    let e40 = mbd_rsscs(&geom, "pbe", &opts_40).unwrap().energy_ha;
    let diff = (e15 - e40).abs();
    assert!(
        diff < 1e-8,
        "quadrature N_u=15 vs N_u=40 diff {diff:.3e} Ha >= 1e-8 Ha"
    );
}

#[test]
fn mbd_ar2_asymptotic_large_r_matches_c6_over_r6() {
    let r_ang = 30.0;
    let r_bohr = r_ang / mandacaru_math::units::BOHR_TO_ANGSTROM;
    let geom = Geometry::new(
        vec![18, 18],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, r_ang]],
        [[0.0; 3]; 3],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();

    let res = mbd_rsscs(&geom, "pbe", &MbdOptions::default()).unwrap();
    // At R = 30 A, screening is negligible and E_MBD -> -C6 / R^6
    let c6_scs = res.screened_c6[0];
    let asymptotic_e = -c6_scs / r_bohr.powi(6);
    let rel_err = ((res.energy_ha - asymptotic_e) / asymptotic_e).abs();
    assert!(
        rel_err < 1e-4,
        "Ar2 at 30 A: MBD={:.10e} Ha vs -C6/R^6={:.10e} Ha (rel_err={rel_err:.3e})",
        res.energy_ha,
        asymptotic_e
    );
    assert!(res.energy_ha < 0.0);
}

#[test]
fn mbd_body_expansion_converges_to_full_mbd() {
    // 4-atom tetrahedral-like cluster where 3-body and higher-order terms are non-zero
    let geom = Geometry::new(
        vec![6, 8, 1, 1],
        vec![
            [0.0, 0.0, 0.0],
            [1.4, 0.2, 0.1],
            [-0.6, 0.9, 0.2],
            [0.2, -0.8, 0.9],
        ],
        [[0.0; 3]; 3],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();

    let full = mbd_rsscs(
        &geom,
        "pbe",
        &MbdOptions {
            gradients: false,
            ..Default::default()
        },
    )
    .unwrap();

    let mut prev_err = f64::INFINITY;
    for k in 2..=6 {
        let exp_res = mbd_rsscs(
            &geom,
            "pbe",
            &MbdOptions {
                expansion: Some(k),
                gradients: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(exp_res.body_energies.len(), k - 1);
        let err = (exp_res.energy_ha - full.energy_ha).abs();
        if k >= 3 {
            assert!(
                err < prev_err,
                "expansion order {k} did not improve: err={err:.3e} vs prev={prev_err:.3e}"
            );
        }
        prev_err = err;
    }
    assert!(
        prev_err < 1e-5,
        "6-body expansion error vs full MBD is {prev_err:.3e} Ha"
    );
}

#[test]
fn mbd_polarization_catastrophe_and_gould_remapping() {
    // Compressed K2 dimer where bare QHO hits polarization catastrophe (lambda_min <= 0)
    let pos = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
    let geom = Geometry::new(
        vec![19, 19],
        pos.clone(),
        [[0.0; 3]; 3],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();

    let no_remap = MbdOptions {
        eigenvalue_remapping: false,
        ..Default::default()
    };
    let err = mbd_rsscs(&geom, "pbe", &no_remap).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("polarization catastrophe"),
        "unexpected error message: {msg}"
    );

    let with_remap = MbdOptions {
        eigenvalue_remapping: true,
        ..Default::default()
    };
    let res = mbd_rsscs(&geom, "pbe", &with_remap).unwrap();
    assert!(res.energy_ha.is_finite() && res.energy_ha < 0.0);
    assert!(res.remapped_modes > 0);
    assert!(res.min_eigenvalue <= 0.0);

    let max_err = assert_forces_match_5pt_fd(
        &[19, 19],
        &pos,
        "pbe",
        &with_remap,
        0.005,
        1e-5,
        "K2_remapped",
    );
    assert!(max_err <= 1e-5);
}

#[test]
fn mbd_analytical_forces_match_5pt_fd_within_1e5_ev_ang() {
    let eps = 0.005;
    let tol = 1e-5;

    // 1. H2O with non-unit Hirshfeld volume ratios
    let h2o_pos = vec![
        [0.0, 0.0, 0.119262],
        [0.0, 0.763239, -0.477047],
        [0.0, -0.763239, -0.477047],
    ];
    let h2o_opts = MbdOptions {
        volume_ratios: Some(vec![0.88, 0.74, 0.74]),
        ..Default::default()
    };
    let err_h2o =
        assert_forces_match_5pt_fd(&[8, 1, 1], &h2o_pos, "pbe", &h2o_opts, eps, tol, "H2O");
    assert!(err_h2o < 1e-7, "H2O max force err {err_h2o:.3e} eV/A");

    // 2. Ar2 dimer at 3.8 A
    let ar2_pos = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.8]];
    let err_ar2 = assert_forces_match_5pt_fd(
        &[18, 18],
        &ar2_pos,
        "pbe",
        &MbdOptions::default(),
        eps,
        tol,
        "Ar2",
    );
    assert!(err_ar2 < 1e-7, "Ar2 max force err {err_ar2:.3e} eV/A");

    // 3. Asymmetric 7-atom organic/water dimer (CH4 ... H2O-like asymmetric cluster)
    let dimer_nums = vec![6, 1, 1, 1, 1, 8, 1];
    let dimer_pos = vec![
        [0.00, 0.00, 0.00],
        [0.63, 0.63, 0.63],
        [-0.63, -0.63, 0.63],
        [-0.63, 0.63, -0.63],
        [0.63, -0.63, -0.63],
        [2.85, 0.42, -0.31],
        [3.40, 1.05, 0.12],
    ];
    let dimer_opts = MbdOptions {
        volume_ratios: Some(vec![0.92, 0.81, 0.80, 0.81, 0.80, 0.87, 0.73]),
        ..Default::default()
    };
    let err_dimer = assert_forces_match_5pt_fd(
        &dimer_nums,
        &dimer_pos,
        "pbe",
        &dimer_opts,
        eps,
        tol,
        "CH4_OH",
    );
    assert!(
        err_dimer < 1e-7,
        "CH4_OH max force err {err_dimer:.3e} eV/A"
    );

    // 4. 4-body expansion forces match 5-pt FD
    let exp_opts = MbdOptions {
        expansion: Some(4),
        volume_ratios: Some(vec![0.88, 0.74, 0.74]),
        ..Default::default()
    };
    let err_exp = assert_forces_match_5pt_fd(
        &[8, 1, 1],
        &h2o_pos,
        "pbe",
        &exp_opts,
        eps,
        tol,
        "H2O_4body",
    );
    assert!(err_exp < 1e-7, "H2O_4body max force err {err_exp:.3e} eV/A");
}

#[test]
fn mbd_options_validation_and_beta_lookup() {
    assert!((functional_mbd_beta("pbe").unwrap() - 0.83).abs() < 1e-12);
    assert!((functional_mbd_beta("PBE").unwrap() - 0.83).abs() < 1e-12);
    assert!((functional_mbd_beta("r2scan").unwrap() - 1.0).abs() < 1e-12);
    assert!((functional_mbd_beta("pbe0").unwrap() - 0.85).abs() < 1e-12);
    assert!((functional_mbd_beta("pbesol").unwrap() - 0.76).abs() < 1e-12);
    assert!((functional_mbd_beta("b3lyp").unwrap() - 0.72).abs() < 1e-12);
    assert!(functional_mbd_beta("lda").is_err());
    assert!(functional_mbd_beta("rpbe").is_err());

    use mandacaru_models::mbd::functional_mbd_nl_beta;
    assert!((functional_mbd_nl_beta("pbe").unwrap() - 0.81).abs() < 1e-12);
    assert!((functional_mbd_nl_beta("r2scan").unwrap() - 1.0).abs() < 1e-12);
    assert!((functional_mbd_nl_beta("pbe0").unwrap() - 0.83).abs() < 1e-12);
    assert!((functional_mbd_nl_beta("pbesol").unwrap() - 0.81).abs() < 1e-12);
    assert!((functional_mbd_nl_beta("b3lyp").unwrap() - 0.84).abs() < 1e-12);
    assert!(functional_mbd_nl_beta("lda").is_err());
    assert!(functional_mbd_nl_beta("rpbe").is_err());

    let geom = Geometry::new(
        vec![18, 18],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.8]],
        [[0.0; 3]; 3],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();

    // Unparametrized functional succeeds when explicit beta is given
    let res = mbd_rsscs(
        &geom,
        "lda",
        &MbdOptions {
            beta: Some(0.85),
            ..Default::default()
        },
    )
    .unwrap();
    assert!((res.beta - 0.85).abs() < 1e-12);
    assert!((res.energy_ev - res.energy_ha * HARTREE_TO_EV).abs() < 1e-14);

    // Invalid expansion order
    assert!(mbd_rsscs(
        &geom,
        "pbe",
        &MbdOptions {
            expansion: Some(1),
            ..Default::default()
        }
    )
    .is_err());
    assert!(mbd_rsscs(
        &geom,
        "pbe",
        &MbdOptions {
            expansion: Some(7),
            ..Default::default()
        }
    )
    .is_err());

    // Periodic geometry is supported in MBD-3 and returns a symmetric stress tensor
    let periodic = Geometry::new(
        vec![18],
        vec![[0.0, 0.0, 0.0]],
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        [true; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let p_res = mbd_rsscs(&periodic, "pbe", &MbdOptions::default()).unwrap();
    assert!(p_res.stress_ha_bohr3.is_some());

    // Invalid periodic kpts / r_sr_cut_angstrom rejected
    assert!(mbd_rsscs(
        &periodic,
        "pbe",
        &MbdOptions {
            kpts: Some([2, 0, 1]),
            ..Default::default()
        }
    )
    .is_err());
    assert!(mbd_rsscs(
        &periodic,
        "pbe",
        &MbdOptions {
            r_sr_cut_angstrom: Some(-1.0),
            ..Default::default()
        }
    )
    .is_err());
}

fn assert_periodic_forces_and_stress_match_fd(
    numbers: &[u8],
    pos_angstrom: &[[f64; 3]],
    cell_angstrom: [[f64; 3]; 3],
    functional: &str,
    options: &MbdOptions,
    label: &str,
) -> (f64, f64) {
    use mandacaru_math::units::BOHR_TO_ANGSTROM;
    let geom = Geometry::new(
        numbers.to_vec(),
        pos_angstrom.to_vec(),
        cell_angstrom,
        [true; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let res = mbd_rsscs(&geom, functional, options).unwrap();

    // Net force must vanish by translational invariance
    let max_f_mag = res
        .forces_ev_angstrom
        .iter()
        .flat_map(|f| f.iter())
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max);
    for axis in 0..3 {
        let sum_f: f64 = res.forces_ev_angstrom.iter().map(|f| f[axis]).sum();
        assert!(
            sum_f.abs() < 1e-10 * (1.0 + max_f_mag),
            "{label}: net force on axis {axis} is {sum_f}"
        );
    }

    let mut eval_opts = options.clone();
    eval_opts.gradients = false;

    // 1. 5-point central FD forces (eps = 0.005 A)
    let eps_pos = 0.005;
    let mut max_f_err = 0.0_f64;
    for atom in 0..numbers.len() {
        for axis in 0..3 {
            let eval_at = |delta: f64| -> f64 {
                let mut pos = pos_angstrom.to_vec();
                pos[atom][axis] += delta;
                let g = Geometry::new(
                    numbers.to_vec(),
                    pos,
                    cell_angstrom,
                    [true; 3],
                    LengthUnit::Angstrom,
                )
                .unwrap();
                mbd_rsscs(&g, functional, &eval_opts).unwrap().energy_ev
            };
            let ep2 = eval_at(2.0 * eps_pos);
            let ep1 = eval_at(eps_pos);
            let em1 = eval_at(-eps_pos);
            let em2 = eval_at(-2.0 * eps_pos);
            let fd_force = -(-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * eps_pos);
            let analytic = res.forces_ev_angstrom[atom][axis];
            let err = (analytic - fd_force).abs();
            max_f_err = max_f_err.max(err);
            assert!(
                err <= 1e-5,
                "{label} force atom={atom} axis={axis}: analytic={analytic:.12e} vs 5pt-FD={fd_force:.12e} (err={err:.3e})"
            );
        }
    }

    // 2. Central FD crystal stress (eps = 5e-4) in eV/A^3
    let a = cell_angstrom;
    let vol_ang3 = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
        .abs();
    let ha_bohr3_to_ev_ang3 = HARTREE_TO_EV / BOHR_TO_ANGSTROM.powi(3);
    let stress_ha = res.stress_ha_bohr3.expect("periodic stress");

    let eps_strain = 5e-4;
    let mut max_s_err = 0.0_f64;
    for alpha in 0..3 {
        for beta in alpha..3 {
            let eval_strain = |eta: f64| -> f64 {
                let mut strain = [[0.0; 3]; 3];
                if alpha == beta {
                    strain[alpha][alpha] = eta;
                } else {
                    strain[alpha][beta] = 0.5 * eta;
                    strain[beta][alpha] = 0.5 * eta;
                }
                let mut new_cell = [[0.0; 3]; 3];
                for m in 0..3 {
                    for r in 0..3 {
                        let mut val = cell_angstrom[m][r];
                        for c in 0..3 {
                            val += strain[r][c] * cell_angstrom[m][c];
                        }
                        new_cell[m][r] = val;
                    }
                }
                let mut new_pos = Vec::with_capacity(pos_angstrom.len());
                for p in pos_angstrom {
                    let mut np = [0.0; 3];
                    for r in 0..3 {
                        let mut val = p[r];
                        for c in 0..3 {
                            val += strain[r][c] * p[c];
                        }
                        np[r] = val;
                    }
                    new_pos.push(np);
                }
                let g = Geometry::new(
                    numbers.to_vec(),
                    new_pos,
                    new_cell,
                    [true; 3],
                    LengthUnit::Angstrom,
                )
                .unwrap();
                mbd_rsscs(&g, functional, &eval_opts).unwrap().energy_ev
            };

            let ep2 = eval_strain(2.0 * eps_strain);
            let ep1 = eval_strain(eps_strain);
            let em1 = eval_strain(-eps_strain);
            let em2 = eval_strain(-2.0 * eps_strain);
            let fd_stress = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * eps_strain * vol_ang3);
            let analytic = stress_ha[alpha][beta] * ha_bohr3_to_ev_ang3;
            let err = (analytic - fd_stress).abs();
            max_s_err = max_s_err.max(err);
            assert!(
                err <= 1e-5,
                "{label} stress ({alpha},{beta}): analytic={analytic:.12e} vs FD={fd_stress:.12e} (err={err:.3e})"
            );
        }
    }

    (max_f_err, max_s_err)
}

#[test]
fn mbd_periodic_kmesh_matches_gamma_supercell_within_1e8_ha_per_atom() {
    let prim_nums = vec![6, 18];
    let prim_pos = vec![[0.1, 0.2, 0.3], [1.9, 1.5, 2.1]];
    let prim_cell = [[4.2, 0.3, 0.1], [0.2, 4.4, -0.2], [-0.1, 0.2, 4.6]];
    let prim_vr = vec![0.87, 1.04];

    let prim_geom = Geometry::new(
        prim_nums.clone(),
        prim_pos.clone(),
        prim_cell,
        [true; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();

    // 1. 2x2x2 k-mesh vs 2x2x2 Gamma supercell (full QHO)
    let k_opts = MbdOptions {
        kpts: Some([2, 2, 2]),
        volume_ratios: Some(prim_vr.clone()),
        gradients: false,
        ..Default::default()
    };
    let e_prim =
        mbd_rsscs(&prim_geom, "pbe", &k_opts).unwrap().energy_ha / (prim_nums.len() as f64);

    let mut sc_nums = Vec::new();
    let mut sc_pos = Vec::new();
    let mut sc_vr = Vec::new();
    for n1 in 0..2 {
        for n2 in 0..2 {
            for n3 in 0..2 {
                for (idx, &z) in prim_nums.iter().enumerate() {
                    sc_nums.push(z);
                    sc_vr.push(prim_vr[idx]);
                    sc_pos.push([
                        prim_pos[idx][0]
                            + (n1 as f64) * prim_cell[0][0]
                            + (n2 as f64) * prim_cell[1][0]
                            + (n3 as f64) * prim_cell[2][0],
                        prim_pos[idx][1]
                            + (n1 as f64) * prim_cell[0][1]
                            + (n2 as f64) * prim_cell[1][1]
                            + (n3 as f64) * prim_cell[2][1],
                        prim_pos[idx][2]
                            + (n1 as f64) * prim_cell[0][2]
                            + (n2 as f64) * prim_cell[1][2]
                            + (n3 as f64) * prim_cell[2][2],
                    ]);
                }
            }
        }
    }
    let sc_cell = [
        [
            2.0 * prim_cell[0][0],
            2.0 * prim_cell[0][1],
            2.0 * prim_cell[0][2],
        ],
        [
            2.0 * prim_cell[1][0],
            2.0 * prim_cell[1][1],
            2.0 * prim_cell[1][2],
        ],
        [
            2.0 * prim_cell[2][0],
            2.0 * prim_cell[2][1],
            2.0 * prim_cell[2][2],
        ],
    ];
    let sc_geom = Geometry::new(
        sc_nums.clone(),
        sc_pos,
        sc_cell,
        [true; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let sc_opts = MbdOptions {
        kpts: Some([1, 1, 1]),
        volume_ratios: Some(sc_vr),
        gradients: false,
        ..Default::default()
    };
    let e_sc = mbd_rsscs(&sc_geom, "pbe", &sc_opts).unwrap().energy_ha / (sc_nums.len() as f64);

    let diff = (e_prim - e_sc).abs();
    assert!(
        diff < 1e-8,
        "2x2x2 k-mesh ({e_prim:.12e}) vs Gamma supercell ({e_sc:.12e}): diff={diff:.3e} Ha/atom"
    );

    // 2. 3x1x1 k-mesh vs 3x1x1 Gamma supercell with 4-body expansion
    let k3_opts = MbdOptions {
        kpts: Some([3, 1, 1]),
        volume_ratios: Some(prim_vr.clone()),
        expansion: Some(4),
        gradients: false,
        ..Default::default()
    };
    let e_prim3 =
        mbd_rsscs(&prim_geom, "pbe", &k3_opts).unwrap().energy_ha / (prim_nums.len() as f64);

    let mut sc3_nums = Vec::new();
    let mut sc3_pos = Vec::new();
    let mut sc3_vr = Vec::new();
    for n1 in 0..3 {
        for (idx, &z) in prim_nums.iter().enumerate() {
            sc3_nums.push(z);
            sc3_vr.push(prim_vr[idx]);
            sc3_pos.push([
                prim_pos[idx][0] + (n1 as f64) * prim_cell[0][0],
                prim_pos[idx][1] + (n1 as f64) * prim_cell[0][1],
                prim_pos[idx][2] + (n1 as f64) * prim_cell[0][2],
            ]);
        }
    }
    let sc3_cell = [
        [
            3.0 * prim_cell[0][0],
            3.0 * prim_cell[0][1],
            3.0 * prim_cell[0][2],
        ],
        prim_cell[1],
        prim_cell[2],
    ];
    let sc3_geom = Geometry::new(
        sc3_nums.clone(),
        sc3_pos,
        sc3_cell,
        [true; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let sc3_opts = MbdOptions {
        kpts: Some([1, 1, 1]),
        volume_ratios: Some(sc3_vr),
        expansion: Some(4),
        gradients: false,
        ..Default::default()
    };
    let e_sc3 = mbd_rsscs(&sc3_geom, "pbe", &sc3_opts).unwrap().energy_ha / (sc3_nums.len() as f64);
    let diff3 = (e_prim3 - e_sc3).abs();
    assert!(
        diff3 < 1e-8,
        "3x1x1 4-body k-mesh ({e_prim3:.12e}) vs Gamma supercell ({e_sc3:.12e}): diff={diff3:.3e} Ha/atom"
    );
}

#[test]
fn mbd_periodic_forces_and_stress_match_fd_within_1e5() {
    // 1. Asymmetric skewed crystal with non-unit volume ratios and 2x2x1 k-mesh
    let asym_nums = vec![6, 8, 1];
    let asym_pos = vec![[0.2, 0.1, 0.3], [1.7, 1.3, 1.1], [2.5, 0.7, 2.2]];
    let asym_cell = [[4.4, 0.35, 0.15], [0.25, 4.7, -0.2], [-0.15, 0.3, 5.0]];
    let asym_opts = MbdOptions {
        kpts: Some([2, 1, 1]),
        volume_ratios: Some(vec![0.89, 0.84, 0.76]),
        ..Default::default()
    };
    let (f_err1, s_err1) = assert_periodic_forces_and_stress_match_fd(
        &asym_nums,
        &asym_pos,
        asym_cell,
        "pbe",
        &asym_opts,
        "asymmetric_skewed_crystal",
    );
    assert!(f_err1 <= 1e-5 && s_err1 <= 1e-5);

    // 2. Monoatomic skewed crystal (self-images i==j, L!=0 are the only strain terms)
    let mono_opts = MbdOptions {
        kpts: Some([2, 1, 1]),
        volume_ratios: Some(vec![0.93]),
        ..Default::default()
    };
    let (_, s_err_mono) = assert_periodic_forces_and_stress_match_fd(
        &[18],
        &[[0.0, 0.0, 0.0]],
        [[4.1, 0.2, 0.0], [0.1, 4.3, 0.15], [0.0, 0.2, 4.5]],
        "pbe",
        &mono_opts,
        "monoatomic_self_image_crystal",
    );
    assert!(s_err_mono <= 1e-5);

    // 3. 4-body expansion on asymmetric skewed crystal
    let exp_opts = MbdOptions {
        kpts: Some([2, 1, 1]),
        volume_ratios: Some(vec![0.89, 0.84, 0.76]),
        expansion: Some(4),
        ..Default::default()
    };
    let (f_err_exp, s_err_exp) = assert_periodic_forces_and_stress_match_fd(
        &asym_nums,
        &asym_pos,
        asym_cell,
        "pbe",
        &exp_opts,
        "asymmetric_4body_crystal",
    );
    assert!(f_err_exp <= 1e-5 && s_err_exp <= 1e-5);

    // 4. Compressed crystal with Gould 2016 eigenvalue remapping active
    let comp_nums = vec![19, 19];
    let comp_pos = vec![[0.0, 0.0, 0.0], [0.2, 0.1, 3.8]];
    let comp_cell = [[8.4, 0.2, 0.0], [0.1, 8.5, 0.1], [0.0, 0.1, 8.6]];
    let comp_geom = Geometry::new(
        comp_nums.clone(),
        comp_pos.clone(),
        comp_cell,
        [true; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let comp_opts = MbdOptions {
        beta: Some(0.55),
        kpts: Some([2, 1, 1]),
        eigenvalue_remapping: true,
        ..Default::default()
    };
    let comp_res = mbd_rsscs(&comp_geom, "pbe", &comp_opts).unwrap();
    assert!(comp_res.remapped_modes > 0);
    assert!(comp_res.min_eigenvalue <= 0.0);
    let (f_err_gould, s_err_gould) = assert_periodic_forces_and_stress_match_fd(
        &comp_nums,
        &comp_pos,
        comp_cell,
        "pbe",
        &comp_opts,
        "compressed_K_gould_remap",
    );
    assert!(f_err_gould <= 1e-5 && s_err_gould <= 1e-5);
}
