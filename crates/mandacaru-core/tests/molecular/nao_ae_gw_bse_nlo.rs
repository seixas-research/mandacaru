//! Integration tests for periodic `NAO-AE` $G_0W_0$, Bethe–Salpeter Equation (BSE),
//! Second-Harmonic Generation (SHG), and real-time nonlinear optics (RT-NLO).

use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    bse::{bse_cached, BseRequest},
    driver::{solve_kept, Problem},
    gw::{g0w0_cached, gw_band_structure, gw_dos},
    nlo::shg,
    solid::realtime::{Request as RtRequest, Waveform},
    Options,
};
use mandacaru_periodic::{gw::GwRequest, optics::nlo::NloRequest};

fn ctx() -> Context {
    Context::new(None, 4 * 1024 * 1024 * 1024).expect("context")
}

const SPEC_SZP: &str = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":1,"relativity":"none"}"#;

/// Rock-salt LiF primitive FCC cell (fast, clean wide-gap insulator).
fn lif_problem(mesh: [usize; 3], symmetry: bool) -> Problem {
    let a = 7.60; // Bohr (~4.02 A)
    let h = 0.5 * a;
    Problem {
        numbers: vec![3, 9],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 0.0], [h, h, h]],
        cell: [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        spec: SPEC_SZP.into(),
        options: Options {
            functional: "lda".into(),
            mesh,
            smearing: 0.0,
            tolerance: 1e-7,
            max_iterations: 60,
            symmetry,
            ..Options::default()
        },
    }
}

/// Diamond Si primitive FCC cell (centrosymmetric, inversion present).
fn si_problem(mesh: [usize; 3]) -> Problem {
    let a = 10.26; // Bohr (~5.43 A)
    let h = 0.5 * a;
    let q = 0.25 * a;
    Problem {
        numbers: vec![14, 14],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 0.0], [q, q, q]],
        cell: [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        spec: SPEC_SZP.into(),
        options: Options {
            functional: "lda".into(),
            mesh,
            smearing: 0.0,
            tolerance: 1e-7,
            max_iterations: 60,
            symmetry: false,
            ..Options::default()
        },
    }
}

/// Zincblende BN primitive FCC cell (non-centrosymmetric Td, single independent xyz component).
fn zbn_problem(mesh: [usize; 3]) -> Problem {
    let a = 6.83; // Bohr (~3.615 A)
    let h = 0.5 * a;
    let q = 0.25 * a;
    Problem {
        numbers: vec![5, 7],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 0.0], [q, q, q]],
        cell: [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        spec: SPEC_SZP.into(),
        options: Options {
            functional: "lda".into(),
            mesh,
            smearing: 0.0,
            tolerance: 1e-7,
            max_iterations: 60,
            symmetry: false,
            ..Options::default()
        },
    }
}

#[test]
fn nao_ae_periodic_gw_and_bse_on_lif() {
    let c = ctx();
    let problem = lif_problem([2, 2, 2], false);
    let (scf, held) = solve_kept::<f64>(&c, &problem).expect("LiF SCF");
    assert!(scf.converged, "LiF SCF must converge");

    // 1. One-shot G0W0 (also returns reusable RI-V screening for BSE!)
    let gw_req = GwRequest {
        bands: Some((3, 2)),
        omega_p: 1.0,
        damping: 0.005,
        self_consistent_omega: false,
        ..GwRequest::default()
    };
    let (gw, screening) = g0w0_cached(&held, &gw_req, None).expect("LiF G0W0");
    assert!(gw.ks_direct_gap > 0.1, "LiF KS gap should be insulating");
    assert!(
        gw.qp_direct_gap > gw.ks_direct_gap,
        "G0W0 must open the LDA band gap of LiF: KS={:.4} Ha, QP={:.4} Ha",
        gw.ks_direct_gap,
        gw.qp_direct_gap
    );
    assert!(
        gw.qp_indirect_gap > gw.ks_indirect_gap,
        "G0W0 must open indirect gap: KS={:.4} Ha, QP={:.4} Ha",
        gw.ks_indirect_gap,
        gw.qp_indirect_gap
    );
    for st in &gw.states {
        assert!(
            (0.1..=1.0).contains(&st.z),
            "quasiparticle weight Z must lie in [0.1, 1.0], got {}",
            st.z
        );
        assert!(st.e_qp.is_finite());
    }

    // 2. GW band interpolation along Gamma -> X -> L
    let kpath = vec![
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.25],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.5],
    ];
    let bands = gw_band_structure(&held, &gw, &kpath).expect("LiF GW bands");
    assert_eq!(bands.k_points_frac.len(), 4);
    assert!(bands.direct_gap_ha > 0.1);

    // 3. GW DOS & PDOS
    let grid: Vec<f64> = (0..25).map(|i| -0.6 + 0.06 * i as f64).collect();
    let dos = gw_dos(&held, &gw, &grid, 0.02).expect("LiF GW DOS");
    assert_eq!(dos.total_dos.len(), 25);
    assert!(dos.total_dos.iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!(dos.total_dos.iter().copied().fold(0.0f64, f64::max) > 0.0);

    // 4. GW+BSE (TDA singlet, TDA triplet, and full Casida) reusing cached RI-V screening!
    let (bse_singlet, _) = bse_cached(
        &held,
        &BseRequest {
            tda: true,
            triplet: false,
            roots: 6,
            window: Some((3, 2)),
            scissor: 0.0,
            qp_eigenvalues: Some(gw.qp_eigenvalues.clone()),
            krylov: 100,
        },
        Some(&screening),
    )
    .expect("LiF BSE TDA singlet");
    assert!(
        bse_singlet.response.hermiticity < 1e-8,
        "BSE Hamiltonian must be Hermitian, residual={:e}",
        bse_singlet.response.hermiticity
    );
    let e1_singlet = bse_singlet.response.roots[0].energy;
    let binding = bse_singlet.response.onset - e1_singlet;
    assert!(
        binding > 0.0,
        "BSE screened electron-hole attraction must bind exciton below QP onset: onset={:.4}, E1={:.4}, Eb={:.4}",
        bse_singlet.response.onset,
        e1_singlet,
        binding
    );

    let (bse_triplet, _) = bse_cached(
        &held,
        &BseRequest {
            tda: true,
            triplet: true,
            roots: 6,
            window: Some((3, 2)),
            scissor: 0.0,
            qp_eigenvalues: Some(gw.qp_eigenvalues.clone()),
            krylov: 100,
        },
        Some(&screening),
    )
    .expect("LiF BSE TDA triplet");
    let e1_triplet = bse_triplet.response.roots[0].energy;
    assert!(
        e1_triplet <= e1_singlet + 1e-8,
        "Triplet exciton ({e1_triplet:.6}) must lie at or below singlet ({e1_singlet:.6})"
    );

    // Full Casida BSE
    let (bse_casida, _) = bse_cached(
        &held,
        &BseRequest {
            tda: false,
            triplet: false,
            roots: 4,
            window: Some((3, 2)),
            scissor: 0.0,
            qp_eigenvalues: Some(gw.qp_eigenvalues.clone()),
            krylov: 100,
        },
        Some(&screening),
    )
    .expect("LiF BSE full Casida");
    assert!(bse_casida.response.roots[0].energy > 0.0);

    // Optical dielectric function from BSE
    let freqs: Vec<f64> = (1..20).map(|i| 0.05 * i as f64).collect();
    let eps = bse_singlet
        .dielectric_tensor(&freqs, 0.02)
        .expect("BSE dielectric");
    assert_eq!(eps.len(), freqs.len());
    assert!(eps.iter().all(|t| t[0][0].im >= -1e-10));
    let stat = bse_singlet.response.static_tensor();
    assert!(
        stat[0][0] > 1.0,
        "Static dielectric constant must exceed 1.0, got {}",
        stat[0][0]
    );
}

#[test]
fn nao_ae_periodic_shg_symmetry_si_and_zbn() {
    let c = ctx();

    // 1. Centrosymmetric Si: SHG must vanish identically by inversion symmetry.
    let (_, held_si) = solve_kept::<f64>(&c, &si_problem([2, 2, 2])).expect("Si SCF");
    let req = NloRequest::new(vec![0.02, 0.04], 0.005);
    let shg_si = shg(&held_si, &req, None).expect("Si SHG");
    assert!(shg_si.centrosymmetric, "diamond Si must be centrosymmetric");
    assert!(shg_si.independent_components.is_empty());
    for a in 0..3 {
        for b in 0..3 {
            for cc in 0..3 {
                assert_eq!(shg_si.static_tensor[a][b][cc], 0.0);
            }
        }
    }

    // 2. Non-centrosymmetric zincblende BN: Td symmetry has single independent xyz component.
    let (_, held_bn) = solve_kept::<f64>(&c, &zbn_problem([2, 2, 2])).expect("z-BN SCF");
    let shg_bn = shg(&held_bn, &req, None).expect("z-BN SHG");
    assert!(
        !shg_bn.centrosymmetric,
        "zincblende BN must be non-centrosymmetric"
    );
    assert_eq!(shg_bn.point_group_order, 24);
    assert_eq!(shg_bn.independent_components.len(), 1);
    let s = shg_bn.static_tensor_pm_per_v;
    assert!(
        s[0][1][2].abs() > 1e-4,
        "z-BN chi^(2)_xyz must be nonzero, got {}",
        s[0][1][2]
    );
    assert!((s[0][1][2] - s[1][2][0]).abs() < 1e-8);
    assert!((s[0][1][2] - s[2][0][1]).abs() < 1e-8);
    assert!(s[0][0][0].abs() < 1e-8);
}

#[test]
fn nao_ae_periodic_realtime_nlo_waveform() {
    let c = ctx();
    let problem = zbn_problem([1, 1, 1]);
    let (_, held) = solve_kept::<f64>(&c, &problem).expect("z-BN Gamma SCF");
    let mandacaru_molecular::atom_centered::periodic::driver::Held::Collinear {
        solid,
        state,
        ..
    } = held
    else {
        panic!("expected collinear held state");
    };
    let rt = solid
        .real_time_with_waveform(
            &state,
            &problem.options,
            &RtRequest {
                direction: [1.0, 1.0, 1.0],
                strength: 0.005,
                time_step: 0.05,
                steps: 24,
            },
            Waveform::ContinuousWave {
                frequency_ha: 0.05,
                ramp_au: 0.3,
            },
        )
        .expect("RT-NLO CW propagation");
    assert!(
        rt.norm_error < 1e-8,
        "ETRS norm drift too large: {:e}",
        rt.norm_error
    );
    let harm = rt
        .harmonic_susceptibilities(0.05, 0.3)
        .expect("harmonic demodulation");
    assert!(harm.chi1.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
    assert!(harm
        .chi2_pm_per_v
        .iter()
        .all(|v| v.re.is_finite() && v.im.is_finite()));
    assert!(harm
        .chi3_au
        .iter()
        .all(|v| v.re.is_finite() && v.im.is_finite()));
}
