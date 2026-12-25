//! Crystal elastic constants $C_{ij}$ in Voigt notation for periodic `NAO-AE` DFT:
//! - Cubic rocksalt $\text{MgO}$: verifies automatic cubic symmetry detection (space group 225,
//!   2 minimal stress-strain deformations vs 3 energy-strain deformations), exact cubic tensor
//!   symmetry ($C_{11}=C_{22}=C_{33}$, $C_{12}=C_{13}=C_{23}$, $C_{44}=C_{55}=C_{66}$),
//!   stress-strain vs energy-strain consistency, Voigt/Reuss/Hill moduli, and Born stability.
//! - Cubic diamond $\text{Si}$: verifies relaxed-ion $C_{44} <$ clamped-ion $C_{44}$ (internal
//!   Kleinman sublattice displacement under shear strain).

use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::Problem,
    elastic::{elastic_constants, ElasticMethod, ElasticRequest},
    Options as PeriodicOptions,
};
use mandacaru_periodic::elastic::StrainConvention;

fn mgo_problem() -> Problem {
    let a = 7.96; // ~4.21 Ang
    let half = 0.5 * a;
    Problem {
        numbers: vec![12, 8],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 0.0], [half, half, half]],
        cell: [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        spec: r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.into(),
        options: PeriodicOptions {
            functional: "lda".into(),
            mesh: [2, 2, 2],
            tolerance: 1e-9,
            max_iterations: 150,
            symmetry: true,
            ..Default::default()
        },
    }
}

fn diamond_c_problem() -> Problem {
    let a = 6.74; // diamond C ~3.567 Ang (super stiff, SG 227, 12 electrons!)
    let half = 0.5 * a;
    let quarter = 0.25 * a;
    Problem {
        numbers: vec![6, 6],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 0.0], [quarter, quarter, quarter]],
        cell: [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.into(),
        options: PeriodicOptions {
            functional: "lda".into(),
            mesh: [2, 2, 2],
            tolerance: 1e-9,
            max_iterations: 150,
            symmetry: true,
            ..Default::default()
        },
    }
}

#[test]
fn periodic_nao_ae_mgo_elastic_stress_vs_energy_and_symmetry() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    let problem = mgo_problem();

    let req_stress = ElasticRequest {
        method: ElasticMethod::StressStrain,
        convention: StrainConvention::Lagrangian,
        strains: vec![0.005],
        use_symmetry: true,
        relax_ions: false,
        ..Default::default()
    };
    let res_s = elastic_constants::<f64>(&ctx, &problem, &req_stress).unwrap();

    // 1. Space group & minimal deformation count for cubic Fm-3m (SG 225).
    assert_eq!(res_s.space_group_number, 225);
    assert_eq!(res_s.crystal_system, "cubic");
    assert_eq!(res_s.strain_directions.len(), 2);
    assert_eq!(res_s.deformed_runs, 4);

    // 2. Exact cubic stiffness symmetry.
    let c = res_s.stiffness_gpa;
    let (c11, c12, c44) = (c[0][0], c[0][1], c[3][3]);
    for i in 0..3 {
        assert!((c[i][i] - c11).abs() < 1e-8);
        assert!((c[3 + i][3 + i] - c44).abs() < 1e-8);
        for j in 0..3 {
            if i != j {
                assert!((c[i][j] - c12).abs() < 1e-8);
                assert!(c[3 + i][3 + j].abs() < 1e-8);
            }
            assert!(c[i][3 + j].abs() < 1e-8);
            assert!(c[3 + j][i].abs() < 1e-8);
        }
    }

    // 3. Born mechanical stability and positive VRH moduli.
    assert!(res_s.stability.stable, "MgO must be mechanically stable: {:?}", res_s.stability);
    assert!(c11 > c12 && c11 > 100.0 && c44 > 30.0, "c11={c11}, c12={c12}, c44={c44}");
    let m = &res_s.moduli_gpa;
    assert!((m.bulk_voigt - m.bulk_reuss).abs() < 1e-8, "cubic B_V == B_R");
    assert!(m.shear_voigt >= m.shear_reuss - 1e-8);
    assert!(m.young_hill > 50.0 && m.poisson_hill > 0.0 && m.poisson_hill < 0.5);

    // 4. Cross-check against Energy-Strain quadratic method (3 minimal strains for cubic).
    let req_energy = ElasticRequest {
        method: ElasticMethod::EnergyStrain,
        convention: StrainConvention::Lagrangian,
        strains: vec![0.005],
        use_symmetry: true,
        relax_ions: false,
        ..Default::default()
    };
    let res_e = elastic_constants::<f64>(&ctx, &problem, &req_energy).unwrap();
    assert_eq!(res_e.strain_directions.len(), 3);
    // Stress-strain and energy-strain agree within reasonable finite-strain/grid tolerance (~10 GPa).
    let ec = res_e.stiffness_gpa;
    assert!(
        (c11 - ec[0][0]).abs() < 15.0 && (c12 - ec[0][1]).abs() < 15.0 && (c44 - ec[3][3]).abs() < 15.0,
        "stress-strain ({c11:.1}, {c12:.1}, {c44:.1}) vs energy-strain ({:.1}, {:.1}, {:.1}) GPa",
        ec[0][0],
        ec[0][1],
        ec[3][3]
    );
}

#[test]
fn periodic_nao_ae_diamond_clamped_vs_relaxed_ion_elastic_constants() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    let problem = diamond_c_problem();

    let req_clamped = ElasticRequest {
        method: ElasticMethod::StressStrain,
        convention: StrainConvention::Lagrangian,
        strains: vec![0.005],
        use_symmetry: true,
        relax_ions: false,
        ..Default::default()
    };
    let clamped = elastic_constants::<f64>(&ctx, &problem, &req_clamped).unwrap();

    let req_relaxed = ElasticRequest {
        method: ElasticMethod::StressStrain,
        convention: StrainConvention::Lagrangian,
        strains: vec![0.005],
        use_symmetry: true,
        relax_ions: true,
        force_tolerance: 1e-3,
        max_relax_steps: 6,
    };
    let relaxed = elastic_constants::<f64>(&ctx, &problem, &req_relaxed).unwrap();

    assert_eq!(clamped.space_group_number, 227);
    assert_eq!(clamped.crystal_system, "cubic");
    let req_energy = ElasticRequest {
        method: ElasticMethod::EnergyStrain,
        convention: StrainConvention::Lagrangian,
        strains: vec![0.005],
        use_symmetry: true,
        relax_ions: false,
        ..Default::default()
    };
    let energy_c = elastic_constants::<f64>(&ctx, &problem, &req_energy).unwrap();

    assert_eq!(clamped.space_group_number, 227);
    assert_eq!(clamped.crystal_system, "cubic");
    // Stress-strain and energy-strain agree closely across all three cubic elastic constants.
    assert!((clamped.stiffness_gpa[0][0] - energy_c.stiffness_gpa[0][0]).abs() < 10.0);
    assert!((clamped.stiffness_gpa[0][1] - energy_c.stiffness_gpa[0][1]).abs() < 10.0);
    assert!((clamped.stiffness_gpa[3][3] - energy_c.stiffness_gpa[3][3]).abs() < 5.0);
    // Bulk modulus B = (C11 + 2*C12)/3 matches diamond (~440 GPa).
    assert!(
        clamped.moduli_gpa.bulk_hill > 350.0 && clamped.moduli_gpa.bulk_hill < 550.0,
        "diamond bulk modulus: {:.1} GPa",
        clamped.moduli_gpa.bulk_hill
    );
    // For diamond (SG 227), normal strain preserves sublattice symmetry (C11, C12 unchanged),
    // while shear strain drives Kleinman internal sublattice relaxation, strictly softening C44.
    assert!(
        (clamped.stiffness_gpa[0][0] - relaxed.stiffness_gpa[0][0]).abs() < 1.0,
        "C11 should be unchanged by ionic relaxation"
    );
    assert!(
        (clamped.stiffness_gpa[0][1] - relaxed.stiffness_gpa[0][1]).abs() < 1.0,
        "C12 should be unchanged by ionic relaxation"
    );
    assert!(
        relaxed.stiffness_gpa[3][3] < clamped.stiffness_gpa[3][3] - 10.0,
        "relaxed-ion C44 ({:.1} GPa) must be strictly softer than clamped-ion C44 ({:.1} GPa)",
        relaxed.stiffness_gpa[3][3],
        clamped.stiffness_gpa[3][3]
    );
}
