//! Projection-based embedding tests for `NAO-AE` (molecular and periodic) comparing Huzinaga
//! and Manby-Miller level-shift projectors, verifying DFT-in-DFT accuracy, mu-convergence,
//! WF-in-DFT parity, SPADE/Pipek-Mezey partitioning, and strict Pauli exclusion in the complement
//! space.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{self, Problem},
    Options,
};
use mandacaru_molecular::embedding::{
    build_projector, manby_miller, EmbeddingSpec, ProjectorKind,
};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn nao_ae_spec(size: u8, level: u8) -> String {
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"none"}}"#
    )
}

#[test]
fn nao_ae_molecular_huzinaga_and_manby_miller_dft_in_dft_and_wf_in_dft() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // Two separated H2 molecules (4 atoms) with NAO-AE DZP basis so virtuals exist.
    let geometry = Geometry::new(
        vec![1, 1, 1, 1],
        vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.4],
            [0.0, 0.0, 6.0],
            [0.0, 0.0, 7.4],
        ],
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let integrals =
        MolecularIntegrals::<f64>::new(&ctx, geometry, grid, &nao_ae_spec(1, 0), "spectral", None)
            .unwrap();
    let scf = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 80,
        ..ScfOptions::default()
    };
    let state = integrals.kohn_sham("pbe", [2, 2], false, &scf).unwrap();
    let whole_energy = state.electronic_energy + integrals.nuclear;

    let huz_spec = EmbeddingSpec::parse(
        r#"{"active_atoms": [0, 1], "xc": "pbe", "localization": "spade", "projector": "huzinaga"}"#,
    )
    .unwrap();
    let mm_low_spec = EmbeddingSpec::parse(
        r#"{"active_atoms": [0, 1], "xc": "pbe", "localization": "spade", "projector": "manby-miller", "level_shift": 1e3}"#,
    )
    .unwrap();
    let mm_high_spec = EmbeddingSpec::parse(
        r#"{"active_atoms": [0, 1], "xc": "pbe", "localization": "spade", "projector": "manby-miller", "level_shift": 1e6}"#,
    )
    .unwrap();

    let huz = integrals.embedded_problem(&state, &huz_spec, &scf).unwrap();
    let mm_low = integrals
        .embedded_problem(&state, &mm_low_spec, &scf)
        .unwrap();
    let mm_high = integrals
        .embedded_problem(&state, &mm_high_spec, &scf)
        .unwrap();

    // Huzinaga DFT-in-DFT reproduces the whole KS energy to SCF precision.
    assert!(
        (huz.dft_in_dft_energy - whole_energy).abs() < 1e-8,
        "huzinaga dft-in-dft error: {}",
        (huz.dft_in_dft_energy - whole_energy).abs()
    );
    // Manby-Miller DFT-in-DFT converges to whole KS energy as mu increases.
    let err_low = (mm_low.dft_in_dft_energy - whole_energy).abs();
    let err_high = (mm_high.dft_in_dft_energy - whole_energy).abs();
    assert!(
        err_high < 1e-7 && err_high <= err_low + 1e-10,
        "manby-miller mu convergence failed: err_low={err_low:e}, err_high={err_high:e}"
    );
    assert_eq!(huz.diagnostics["projector"], "huzinaga");
    assert_eq!(mm_high.diagnostics["projector"], "manby-miller");
    assert_eq!(mm_high.diagnostics["level_shift"], 1e6);

    // Complement-space WF-in-DFT: both projectors eliminate O_B, so exact reference energies
    // over the active space match tightly!
    assert_eq!(huz.model.m, integrals.m() - 1);
    assert_eq!(mm_high.model.m, integrals.m() - 1);
    assert!(huz.diagnostics["projector_residual"].as_f64().unwrap() < 1e-8);
    assert!(mm_high.diagnostics["projector_residual"].as_f64().unwrap() < 1e-5);

    let ref_huz = huz.diagnostics["energy"]["reference"].as_f64().unwrap();
    let ref_mm = mm_high.diagnostics["energy"]["reference"].as_f64().unwrap();
    assert!(
        (ref_huz - ref_mm).abs() < 1e-6,
        "Huzinaga vs Manby-Miller WF-in-DFT reference mismatch: {ref_huz} vs {ref_mm}"
    );
    let _ = (manby_miller::<f64>, build_projector::<f64>, ProjectorKind::Huzinaga);
}

#[test]
fn nao_ae_crystal_pbet_projects_out_environment_and_supports_both_projectors() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // Periodic cell with two separated He atoms (SZ -> 2 orbitals total, 1 occupied per atom).
    let problem = Problem {
        numbers: vec![2, 2],
        positions: vec![[3.0, 3.0, 2.5], [3.0, 3.0, 8.5]],
        cell: [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 11.0]],
        spec: nao_ae_spec(0, 0),
        ghosts: vec![],
        options: Options {
            functional: "lda".into(),
            mesh: [1, 1, 1],
            tolerance: 1e-8,
            max_iterations: 60,
            ..Options::default()
        },
    };
    let huz_spec = EmbeddingSpec::parse(
        r#"{"active_atoms": [0], "xc": "lda", "localization": "spade", "projector": "huzinaga"}"#,
    )
    .unwrap();
    let mm_spec = EmbeddingSpec::parse(
        r#"{"active_atoms": [0], "xc": "lda", "localization": "pipek-mezey", "population": "mulliken", "projector": "manby-miller", "level_shift": 1e6}"#,
    )
    .unwrap();

    let ((model_huz, whole_energy), rep_huz) =
        driver::embedded_model_with_spec::<f64>(&ctx, &problem, &[0], &huz_spec).unwrap();
    let ((model_mm, _), rep_mm) =
        driver::embedded_model_with_spec::<f64>(&ctx, &problem, &[0], &mm_spec).unwrap();

    // Crucial Pauli exclusion check: total basis has 2 orbitals (1 per He), environment has 1
    // occupied orbital, so the complement active model MUST have 2 - 1 = 1 orbital (not 2!).
    assert_eq!(rep_huz.active_orbitals, 1);
    assert_eq!(rep_huz.environment_orbitals, 1);
    assert_eq!(model_huz.m, 1);
    assert_eq!(model_mm.m, 1);
    assert!(rep_huz.embedded_scf_converged);
    assert!(rep_mm.embedded_scf_converged);
    assert!(
        (rep_huz.dft_in_dft_energy - whole_energy).abs() < 1e-6,
        "crystal Huzinaga DFT-in-DFT mismatch: {} vs {}",
        rep_huz.dft_in_dft_energy,
        whole_energy
    );
    assert!(
        (rep_mm.dft_in_dft_energy - whole_energy).abs() < 1e-6,
        "crystal Manby-Miller DFT-in-DFT mismatch: {} vs {}",
        rep_mm.dft_in_dft_energy,
        whole_energy
    );
    assert!(rep_huz.projector_residual < 1e-8);
    assert!(rep_mm.projector_residual < 1e-5);
    assert_eq!(rep_huz.diagnostics["projector"], "huzinaga");
    assert_eq!(rep_mm.diagnostics["projector"], "manby-miller");
    assert_eq!(rep_mm.diagnostics["level_shift"], 1e6);
}
