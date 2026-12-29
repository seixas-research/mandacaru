//! Crystal elastic constants $C_{ij}$ in Voigt notation for periodic `NAO-AE` DFT:
//! - Rocksalt $\text{MgO}$: cubic symmetry detection (space group 225, 3 energy-strain
//!   deformations), exact cubic tensor symmetry ($C_{11}=C_{22}=C_{33}$, $C_{12}=C_{13}=C_{23}$,
//!   $C_{44}=C_{55}=C_{66}$), Voigt/Reuss/Hill moduli and Born stability.
//! - Simple cubic He: the stress-strain and energy-strain methods give the same constants.
//! - Diamond: the clamped-ion bulk modulus.
//! - Zincblende LiH at its minimum: relaxed-ion $C_{44} <$ clamped-ion $C_{44}$ (the Kleinman
//!   sublattice displacement under shear strain), with the shear direction alone computed.
//!
//! The energy-strain method needs no derivative of the deformed cells, so it carries the checks
//! that only need the constants.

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
        spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":3.0,"width":1.5,"wall_radius":4.5,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.into(),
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

fn request(method: ElasticMethod, relax_ions: bool) -> ElasticRequest {
    ElasticRequest {
        method,
        convention: StrainConvention::Lagrangian,
        strains: vec![0.005],
        use_symmetry: true,
        relax_ions,
        force_tolerance: 3e-3,
        max_relax_steps: 2,
        directions: None,
    }
}

#[test]
fn periodic_nao_ae_mgo_elastic_tensor_is_cubic_and_stable() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    // Gamma point only: the checks are symmetry and stability.
    let mut problem = mgo_problem();
    problem.options.mesh = [1, 1, 1];
    let res =
        elastic_constants::<f64>(&ctx, &problem, &request(ElasticMethod::EnergyStrain, false))
            .unwrap();

    // 1. Space group and minimal deformation count for cubic Fm-3m (SG 225).
    assert_eq!(res.space_group_number, 225);
    assert_eq!(res.crystal_system, "cubic");
    assert_eq!(res.strain_directions.len(), 3);
    assert_eq!(res.deformed_runs, 6);

    // 2. Exact cubic stiffness symmetry.
    let c = res.stiffness_gpa;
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
    assert!(
        res.stability.stable,
        "MgO must be mechanically stable: {:?}",
        res.stability
    );
    assert!(
        c11 > c12 && c11 > 100.0 && c44 > 30.0,
        "c11={c11}, c12={c12}, c44={c44}"
    );
    let m = &res.moduli_gpa;
    assert!(
        (m.bulk_voigt - m.bulk_reuss).abs() < 1e-8,
        "cubic B_V == B_R"
    );
    assert!(m.shear_voigt >= m.shear_reuss - 1e-8);
    assert!(m.young_hill > 50.0 && m.poisson_hill > 0.0 && m.poisson_hill < 0.5);
}

#[test]
fn periodic_nao_ae_stress_and_energy_strain_elastic_constants_agree() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    // A compressed simple cubic helium crystal: one light atom, so both methods stay short.
    let mut problem = mgo_problem();
    problem.numbers = vec![2];
    problem.positions = vec![[0.; 3]];
    problem.cell = [[3.5, 0., 0.], [0., 3.5, 0.], [0., 0., 3.5]];
    let stress =
        elastic_constants::<f64>(&ctx, &problem, &request(ElasticMethod::StressStrain, false))
            .unwrap();
    let energy =
        elastic_constants::<f64>(&ctx, &problem, &request(ElasticMethod::EnergyStrain, false))
            .unwrap();
    assert_eq!(stress.space_group_number, 221);
    assert_eq!(stress.strain_directions.len(), 2);
    assert_eq!(energy.strain_directions.len(), 3);
    let (s, e) = (stress.stiffness_gpa, energy.stiffness_gpa);
    println!(
        "stress-strain ({:.3}, {:.3}, {:.3}) energy-strain ({:.3}, {:.3}, {:.3}) GPa",
        s[0][0], s[0][1], s[3][3], e[0][0], e[0][1], e[3][3]
    );
    assert!(s[0][0] > 1.0);
    // The shear direction alone, its deformed cells on the subgroup the strain preserves: the
    // C44 of the full set (whose deformed cells have no symmetry), and nothing else.
    let mut shear = request(ElasticMethod::EnergyStrain, false);
    shear.directions = Some(vec![[0., 0., 0., 1., 0., 0.]]);
    let one = elastic_constants::<f64>(&ctx, &problem, &shear).unwrap();
    assert!((one.stiffness_gpa[3][3] - e[3][3]).abs() < 1e-3);
    assert!(one.stiffness_gpa[0][0].is_nan() && one.stiffness_gpa[0][1].is_nan());
    let bound = 0.02 * s[0][0] + 0.2;
    for (i, j) in [(0, 0), (0, 1), (3, 3)] {
        assert!((s[i][j] - e[i][j]).abs() < bound, "C{i}{j}");
    }
}

#[test]
fn periodic_nao_ae_diamond_clamped_ion_bulk_modulus() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    let res = elastic_constants::<f64>(
        &ctx,
        &diamond_c_problem(),
        &request(ElasticMethod::EnergyStrain, false),
    )
    .unwrap();
    assert_eq!(res.space_group_number, 227);
    assert_eq!(res.crystal_system, "cubic");
    // Bulk modulus B = (C11 + 2*C12)/3 matches diamond (~440 GPa).
    assert!(
        res.moduli_gpa.bulk_hill > 350.0 && res.moduli_gpa.bulk_hill < 550.0,
        "diamond bulk modulus: {:.1} GPa",
        res.moduli_gpa.bulk_hill
    );
}

#[test]
fn periodic_nao_ae_zincblende_relaxed_ions_soften_the_shear_constant() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    // Zincblende LiH on a 2x2x2 mesh at its energy minimum, a = 7.97 Bohr, where it is Born
    // stable (C11 = 83.8 > C12 = 58.3 GPa). A shear strain moves one sublattice against the
    // other, which a rocksalt crystal (every atom an inversion center) does not allow.
    let a = 7.97;
    let half = 0.5 * a;
    let mut problem = mgo_problem();
    problem.numbers = vec![3, 1];
    problem.positions = vec![[0.; 3], [0.25 * a; 3]];
    problem.cell = [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]];
    // The relaxed C44 lies 0.35 GPa below the clamped one and is asserted 0.25 GPa below it; an
    // SCF error of 1e-8 Ha is 0.023 GPa at this strain and volume.
    problem.options.tolerance = 1e-8;
    let mut request = request(ElasticMethod::EnergyStrain, true);
    request.strains = vec![0.01];
    request.force_tolerance = 1e-5;
    request.max_relax_steps = 1;
    request.directions = Some(vec![[0., 0., 0., 1., 0., 0.]]);
    let relaxed = elastic_constants::<f64>(&ctx, &problem, &request).unwrap();
    assert_eq!(relaxed.space_group_number, 216);
    assert!(relaxed.equilibrium_stress_gpa[0].abs() < 2.0);
    let r = relaxed.stiffness_gpa[3][3];
    let c = relaxed
        .clamped_stiffness_gpa
        .expect("a relaxed-ion run reports its clamped-ion tensor")[3][3];
    println!("C44 clamped {c:.4}, relaxed {r:.4} GPa");
    // One shear direction determines C44 alone.
    assert!(relaxed.stiffness_gpa[0][0].is_nan() && relaxed.stiffness_gpa[0][1].is_nan());
    assert!(r > 0.0, "a stable crystal: relaxed C44 {r}");
    assert!(
        r < c - 0.25,
        "relaxed-ion C44 ({r:.4} GPa) must be softer than clamped-ion C44 ({c:.4} GPa)"
    );
}
