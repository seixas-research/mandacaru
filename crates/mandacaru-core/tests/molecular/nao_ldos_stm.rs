//! Real-space Local Density of States (LDOS) and Tersoff–Hamann Simulated STM:
//! - Molecular `NAO` $\text{H}_2\text{O}$: HOMO-windowed LDOS (hard step & Gaussian smearing)
//!   and `.cube` export.
//! - Periodic `NAO` slab/crystal: energy-windowed LDOS (step, Gaussian, Fermi–Dirac, Fermi-referenced,
//!   spin-resolved), `.cube` and `.xsf` volumetric exports, and Tersoff–Hamann STM simulation in
//!   both Constant-Height and Constant-Current modes for positive and negative bias voltages.

use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{solve_kept, Problem},
    Options as PeriodicOptions,
};
use mandacaru_molecular::ldos::{
    molecular_ldos_grid, periodic_ldos_grid, simulate_stm_periodic, LdosWindow, StmMode,
    StmRequest, WindowSmearing,
};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

#[test]
fn molecular_nao_ldos_and_cube_export() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.5; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    let integrals =
        MolecularIntegrals::new(&ctx, geometry, grid.clone(), spec, "spectral", None).unwrap();
    let mf = integrals
        .kohn_sham("lda", [5, 5], false, &ScfOptions::default())
        .unwrap();
    assert!(mf.converged);

    // Select a tight window isolating only the HOMO (orbital index 4, doubly occupied -> ~2 states).
    let homo = mf.energies[0][4];
    let window = LdosWindow {
        e_min_ha: -0.01,
        e_max_ha: 0.01,
        fermi_referenced: true,
        smearing: WindowSmearing::Step,
    };
    let ldos = molecular_ldos_grid(&integrals, &mf, &grid, homo, &window).unwrap();
    assert_eq!(ldos.channels.len(), 1);
    assert!(ldos.total.iter().all(|&v| v >= 0.0 && v.is_finite()));
    assert!(
        ldos.integrated_states > 1.5 && ldos.integrated_states < 2.5,
        "HOMO LDOS should integrate near 2 electrons, got {}",
        ldos.integrated_states
    );

    let cube_path = std::env::temp_dir().join("mandacaru_test_h2o_ldos.cube");
    ldos.write_volumetric(&ctx, &cube_path, "cube", None, "H2O HOMO LDOS")
        .unwrap();
    let cube_text = std::fs::read_to_string(&cube_path).unwrap();
    assert!(cube_text.contains("H2O HOMO LDOS"));
    let _ = std::fs::remove_file(&cube_path);
}

#[test]
fn periodic_nao_ldos_cube_xsf_and_stm_modes() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    // 2D LiH slab in a periodic box with vacuum along z (tests periodic LDOS + STM directly on Held!).
    let problem = Problem {
        numbers: vec![3, 1],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 2.0], [3.5, 3.5, 2.0]],
        cell: [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 12.0]],
        spec: r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":500,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.into(),
        options: PeriodicOptions {
            functional: "lda".into(),
            mesh: [2, 2, 1],
            tolerance: 1e-8,
            max_iterations: 120,
            symmetry: false,
            moment: Some(0.0),
            ..Default::default()
        },
    };
    let (out, held) = solve_kept::<f64>(&ctx, &problem).unwrap();
    assert!(out.converged);

    // 1. Spin-resolved energy-windowed LDOS with Gaussian edge smearing, referenced to E_F.
    let win = LdosWindow {
        e_min_ha: -0.5,
        e_max_ha: 0.05,
        fermi_referenced: true,
        smearing: WindowSmearing::Gaussian { sigma_ha: 0.01 },
    };
    let ldos = periodic_ldos_grid(&held, out.fermi, &win, [10, 10, 12]).unwrap();
    assert_eq!(
        ldos.channels.len(),
        2,
        "unrestricted run returns [up, down] spin channels"
    );
    assert!(ldos.total.iter().all(|&v| v >= 0.0 && v.is_finite()));
    assert!(ldos.integrated_states > 0.5);

    // 2. Volumetric export to both .cube and .xsf (periodic CRYSTAL/PRIMVEC).
    let cube_path = std::env::temp_dir().join("mandacaru_test_slab_ldos.cube");
    let xsf_path = std::env::temp_dir().join("mandacaru_test_slab_ldos.xsf");
    ldos.write_volumetric(&ctx, &cube_path, "cube", None, "Slab LDOS")
        .unwrap();
    ldos.write_volumetric(&ctx, &xsf_path, "xsf", Some(0), "Slab LDOS spin-up")
        .unwrap();
    let xsf_text = std::fs::read_to_string(&xsf_path).unwrap();
    assert!(
        xsf_text.contains("CRYSTAL")
            && xsf_text.contains("PRIMVEC")
            && xsf_text.contains("DATAGRID_3D")
    );
    let _ = std::fs::remove_file(&cube_path);
    let _ = std::fs::remove_file(&xsf_path);

    // 3. Tersoff-Hamann STM Constant-Height mode: negative bias (filled) & positive bias (empty).
    let stm_neg = simulate_stm_periodic(
        &held,
        out.fermi,
        &StmRequest {
            bias_v: -8.0,
            smearing: WindowSmearing::FermiDirac { width_ha: 0.005 },
            grid_xy: [8, 8],
            mode: StmMode::ConstantHeight {
                z_bohr: 2.0,
                relative_to_top_atom: true,
            },
            spin: None,
        },
    )
    .unwrap();
    assert_eq!(stm_neg.mode, "constant_height");
    assert_eq!(stm_neg.image.len(), 64);
    assert!(stm_neg.image.iter().copied().fold(0.0, f64::max) > 1e-6);

    let stm_pos = simulate_stm_periodic(
        &held,
        out.fermi,
        &StmRequest {
            bias_v: 8.0,
            smearing: WindowSmearing::FermiDirac { width_ha: 0.005 },
            grid_xy: [8, 8],
            mode: StmMode::ConstantHeight {
                z_bohr: 2.0,
                relative_to_top_atom: true,
            },
            spin: None,
        },
    )
    .unwrap();
    assert_eq!(stm_pos.mode, "constant_height");
    assert!(stm_pos.image.iter().copied().fold(0.0, f64::max) > 1e-6);

    // 4. Tersoff-Hamann STM Constant-Current mode: height map z(x, y) tracing an isosurface.
    let max_val = stm_neg.image.iter().copied().fold(0.0, f64::max);
    let iso = 0.25 * max_val;
    let stm_cc = simulate_stm_periodic(
        &held,
        out.fermi,
        &StmRequest {
            bias_v: -8.0,
            smearing: WindowSmearing::FermiDirac { width_ha: 0.005 },
            grid_xy: [6, 6],
            mode: StmMode::ConstantCurrent {
                isovalue: iso,
                z_min_bohr: 0.5,
                z_max_bohr: 5.0,
                nz: 12,
                relative_to_top_atom: true,
            },
            spin: None,
        },
    )
    .unwrap();
    assert_eq!(stm_cc.mode, "constant_current");
    assert_eq!(stm_cc.image_units, "Angstrom");
    assert_eq!(stm_cc.image.len(), 36);
    // Heights must lie inside [z_lo, z_hi] in Angstrom and show corrugation across the slab.
    let z_min_map = stm_cc.image.iter().copied().fold(f64::INFINITY, f64::min);
    let z_max_map = stm_cc
        .image
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        z_min_map >= 1.2 && z_max_map <= 4.0,
        "STM height range: [{z_min_map}, {z_max_map}] Ang"
    );
    assert!(
        z_max_map - z_min_map > 0.05,
        "expected atomic corrugation in STM constant-current height map"
    );
}
