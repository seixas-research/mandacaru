//! Vibrational IR and Raman spectroscopy (including Non-Analytical Correction for Raman & IR):
//! - Molecular $\text{H}_2\text{O}$ & $\text{LiH}$ (`NAO-AE` DFT): verifies vibrational modes,
//!   IR intensities, Raman activities & depolarization ratios ($\rho_p \in [0, 3/4]$), and
//!   Lorentzian/Gaussian broadening.
//! - Periodic rocksalt $\text{MgO}$ (`NAO-AE` DFT): verifies $\Gamma$-point phonons, IR & Raman
//!   spectra with and without Non-Analytical Correction (NAC), demonstrating clear LO–TO splitting.

use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    driver::Problem,
    phonons::{periodic_ir_raman, PeriodicSpectroscopyRequest},
    response::Kernel as ResponseKernel,
    Options as PeriodicOptions,
};
use mandacaru_molecular::nlo::NloMethod;
use mandacaru_molecular::spectroscopy::Broadening;
use mandacaru_molecular::vibrations::{molecular_ir_raman, MolecularSpectroscopyRequest};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

const SPEC: &str = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;

fn lda() -> NloMethod {
    NloMethod::KohnSham {
        functional: "lda".into(),
        unrestricted: false,
    }
}

#[test]
fn molecular_nao_ae_h2o_ir_spectroscopy() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    let method = lda();

    // H2O vibrational modes + IR spectrum (3 modes: bending + 2 stretches).
    let h2o = Geometry::new(
        vec![8, 1, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 1.455, 1.135], [0.0, -1.455, 1.135]],
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let h2o_grid = SpatialGrid::from_geometry(&h2o, [1.5; 3], false, false).unwrap();
    let h2o_int = MolecularIntegrals::new(&ctx, h2o, h2o_grid, SPEC, "spectral", None).unwrap();
    let h2o_req = MolecularSpectroscopyRequest {
        displacement: 0.01,
        compute_raman: false,
        impose_asr: true,
        scf_options: ScfOptions {
            tolerance: 1e-10,
            max_iterations: 200,
            ..Default::default()
        },
        ..Default::default()
    };
    let h2o_res = molecular_ir_raman(&h2o_int, &method, [5, 5], &h2o_req).unwrap();
    let vib_freqs: Vec<f64> = h2o_res
        .modes
        .frequencies_cm1
        .iter()
        .copied()
        .filter(|&f| f > 200.0)
        .collect();
    assert_eq!(
        vib_freqs.len(),
        3,
        "H2O frequencies: {:?}",
        h2o_res.modes.frequencies_cm1
    );
    assert!(vib_freqs[0] > 800.0 && vib_freqs[0] < 2500.0);
    assert!(vib_freqs[1] > 2500.0 && vib_freqs[2] > 2500.0);
    let strong_ir = h2o_res
        .ir
        .iter()
        .filter(|m| m.frequency_cm1 > 200.0 && m.intensity_km_mol > 10.0)
        .count();
    assert!(
        strong_ir >= 2,
        "expected >= 2 strong H2O IR modes: {:?}",
        h2o_res.ir
    );
}

#[test]
fn molecular_nao_ae_lih_raman_spectroscopy() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    let method = lda();

    // LiH vibrational mode + IR + Raman spectrum (polar diatomic: 1 stretch mode, both active).
    let lih = Geometry::new(
        vec![3, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.015]],
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let lih_grid = SpatialGrid::from_geometry(&lih, [1.5; 3], false, false).unwrap();
    let lih_int = MolecularIntegrals::new(&ctx, lih, lih_grid, SPEC, "spectral", None).unwrap();
    let lih_req = MolecularSpectroscopyRequest {
        displacement: 0.01,
        field_step: 0.002,
        compute_raman: true,
        impose_asr: true,
        scf_options: ScfOptions {
            tolerance: 1e-10,
            max_iterations: 200,
            ..Default::default()
        },
        ..Default::default()
    };
    let lih_res = molecular_ir_raman(&lih_int, &method, [2, 2], &lih_req).unwrap();
    // 6 DOFs: 5 rigid (3 trans + 2 rot for linear LiH) + 1 stretch (~1400 cm^-1).
    let lih_vib: Vec<_> = lih_res
        .raman
        .as_ref()
        .unwrap()
        .iter()
        .filter(|m| m.frequency_cm1 > 500.0)
        .collect();
    assert_eq!(
        lih_vib.len(),
        1,
        "LiH modes: {:?}",
        lih_res.modes.frequencies_cm1
    );
    let stretch = lih_vib[0];
    assert!(
        stretch.frequency_cm1 > 900.0 && stretch.frequency_cm1 < 2500.0,
        "LiH stretch frequency: {} cm^-1",
        stretch.frequency_cm1
    );
    assert!(
        stretch.activity_ang4_amu > 1.0,
        "LiH Raman activity: {:?}",
        stretch
    );
    assert!(
        stretch.depolarization_polarized >= 0.0 && stretch.depolarization_polarized <= 0.75 + 1e-10
    );
    assert!(
        stretch.depolarization_natural >= 0.0
            && stretch.depolarization_natural <= 6.0 / 7.0 + 1e-10
    );

    // Lorentzian and Gaussian broadened spectra.
    let grid_cm1: Vec<f64> = (0..100).map(|i| i as f64 * 40.0).collect();
    let ir_lor = lih_res
        .ir_spectrum(&grid_cm1, 20.0, Broadening::Lorentzian)
        .unwrap();
    let ram_gau = lih_res
        .raman_spectrum(&grid_cm1, 20.0, Broadening::Gaussian)
        .unwrap();
    assert!(ir_lor.iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!(ram_gau.iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!(ir_lor.iter().copied().fold(0.0, f64::max) > 0.0);
    assert!(ram_gau.iter().copied().fold(0.0, f64::max) > 0.0);
}

#[test]
fn periodic_nao_ae_bn_ir_raman_with_nac() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    // Zincblende BN (space group F-43m, non-centrosymmetric polar crystal, a = 6.83 Bohr ~ 3.615 Ang):
    // Its triply degenerate T2 optical phonon is BOTH IR-active AND first-order Raman-active,
    // so Non-Analytical Correction (NAC) splits BOTH the IR and Raman spectra into TO + LO peaks!
    let a = 6.83;
    let half = 0.5 * a;
    let quarter = 0.25 * a;
    let problem = Problem {
        numbers: vec![5, 7],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 0.0], [quarter, quarter, quarter]],
        cell: [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.into(),
        options: PeriodicOptions {
            functional: "lda".into(),
            mesh: [2, 2, 2],
            tolerance: 1e-9,
            max_iterations: 150,
            symmetry: false,
            ..Default::default()
        },
    };
    let req = PeriodicSpectroscopyRequest {
        displacement: 0.01,
        berry_mesh: Some([2, 2, 2]),
        dielectric_kernel: ResponseKernel::Independent,
        dielectric_tda: false,
        compute_raman: true,
        nac: false,
        q_direction: [0.0, 0.0, 1.0],
        impose_asr: true,
        use_translational_invariance: true,
        masses_amu: None,
    };
    let res_no_nac = periodic_ir_raman::<f64>(&ctx, &problem, &req).unwrap();
    assert!(!res_no_nac.modes.nac_applied);

    // Without NAC: 3 acoustic (~0) + 3 degenerate TO optical modes.
    let all_f = &res_no_nac.modes.frequencies_cm1;
    let to_freqs = &all_f[3..6];
    assert!(
        to_freqs[0] > 100.0,
        "expected positive zincblende BN TO frequency, all={all_f:?}, fc00={:.5}",
        res_no_nac.force_constants[0][0]
    );
    assert!(
        (to_freqs[2] - to_freqs[0]).abs() < 20.0,
        "without NAC, cubic T2 TO modes must be triply degenerate: {to_freqs:?}"
    );

    // Apply NAC along [0, 0, 1] to BOTH phonons/IR and Raman instantaneously via `with_nac`.
    let res_nac = res_no_nac.with_nac(Some([0.0, 0.0, 1.0])).unwrap();
    assert!(res_nac.modes.nac_applied);
    let f_to = res_nac.modes.frequencies_cm1[3];
    let f_to2 = res_nac.modes.frequencies_cm1[4];
    let f_lo = res_nac.modes.frequencies_cm1[5];
    assert!((f_to2 - f_to).abs() < 20.0, "2 TO modes remain degenerate");
    assert!(
        f_lo > f_to + 100.0,
        "NAC must split BN LO ({f_lo:.1} cm^-1) substantially above TO ({f_to:.1} cm^-1)"
    );

    // Optical modes are strongly IR active; acoustic modes are IR silent.
    assert!(res_nac.ir[0].intensity_km_mol < 1e-6);
    assert!(res_nac.ir[3].intensity_km_mol > 20.0);

    // Non-centrosymmetric zincblende BN is FIRST-ORDER RAMAN ACTIVE:
    // Both TO and LO modes carry nonzero Raman activity, and NAC resolves them at distinct frequencies!
    let raman_nac = res_nac.raman.as_ref().unwrap();
    assert_eq!(raman_nac.len(), 6);
    assert!((raman_nac[5].frequency_cm1 - f_lo).abs() < 1e-8);
    assert!(
        raman_nac[3].activity_ang4_amu > 0.1 && raman_nac[5].activity_ang4_amu > 0.1,
        "zincblende BN TO and LO modes must both be Raman active: {:?}",
        &raman_nac[3..6]
    );
}
