//! Born effective charges ($Z^*$) for molecular and periodic `NAO` DFT:
//! - $\text{H}_2\text{O}$ (molecular `NAO`): compares dipole-derivative vs finite-field force
//!   formulations, checks Acoustic Sum Rule (ASR) and $C_{2v}$ mirror symmetry.
//! - Rocksalt $\text{MgO}$ (periodic `NAO`): modern theory of polarization (Berry phase)
//!   Born effective charges, checking cubic isotropy, physical ionic polarity, and ASR.

use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    berry::{born_effective_charges as periodic_born_charges, PeriodicBornRequest},
    driver::Problem,
    Options as PeriodicOptions,
};
use mandacaru_molecular::born_charges::{
    born_effective_charges as molecular_born_charges, MolecularBornMethod, MolecularBornRequest,
};
use mandacaru_molecular::nlo::NloMethod;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

#[test]
fn molecular_nao_h2o_born_charges_dipole_vs_finite_field() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    // H2O in the yz-plane, C2 axis along z, mirror planes xz and yz.
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 1.430, 1.107], [0.0, -1.430, 1.107]],
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.5; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let method = NloMethod::KohnSham {
        functional: "lda".into(),
        unrestricted: false,
    };
    let particles = [5, 5];

    let req_dipole = MolecularBornRequest {
        method: MolecularBornMethod::DipoleDerivative,
        displacement: 0.01,
        impose_asr: true,
        scf_options: ScfOptions {
            tolerance: 1e-10,
            max_iterations: 200,
            ..Default::default()
        },
        ..Default::default()
    };
    let res_dipole = molecular_born_charges(&integrals, &method, particles, &req_dipole).unwrap();

    let req_field = MolecularBornRequest {
        method: MolecularBornMethod::FiniteFieldForce,
        field_step: 0.001,
        impose_asr: true,
        scf_options: ScfOptions {
            tolerance: 1e-10,
            max_iterations: 200,
            ..Default::default()
        },
        ..Default::default()
    };
    let res_field = molecular_born_charges(&integrals, &method, particles, &req_field).unwrap();

    // 1. Acoustic Sum Rule on raw Born charges, and exact zero after enforcement.
    assert!(
        res_dipole.sum_rule.residual < 5e-2,
        "dipole-derivative ASR residual too large: {}",
        res_dipole.sum_rule.residual
    );
    assert!(
        res_field.sum_rule.residual < 5e-2,
        "finite-field ASR residual too large: {}",
        res_field.sum_rule.residual
    );
    let corrected = res_dipole.corrected.as_ref().unwrap();
    let mut sum_corr = [[0.0; 3]; 3];
    for z in corrected {
        for a in 0..3 {
            for b in 0..3 {
                sum_corr[a][b] += z[a][b];
            }
        }
    }
    let max_corr = sum_corr
        .iter()
        .flat_map(|r| r.iter())
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    assert!(max_corr < 1e-12, "enforced ASR residual: {max_corr}");

    // 2. Dipole-derivative and finite-field-force formulations must agree.
    for atom in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                let diff = (res_dipole.charges[atom][a][b] - res_field.charges[atom][a][b]).abs();
                assert!(
                    diff < 2e-2,
                    "Born charge mismatch at atom {atom} ({a},{b}): dipole={} vs field={}",
                    res_dipole.charges[atom][a][b],
                    res_field.charges[atom][a][b]
                );
            }
        }
    }

    // 3. Physical polarity: oxygen negative along molecular plane, hydrogens positive.
    assert!(
        res_dipole.charges[0][1][1] < -0.2 && res_dipole.charges[0][2][2] < -0.2,
        "oxygen Born charge should be negative: {:?}",
        res_dipole.charges[0]
    );
    assert!(
        res_dipole.charges[1][1][1] > 0.1 && res_dipole.charges[2][1][1] > 0.1,
        "hydrogen Born charges should be positive: H1={:?} H2={:?}",
        res_dipole.charges[1],
        res_dipole.charges[2]
    );

    // 4. Mirror symmetry y -> -y maps H1 <-> H2.
    assert!(
        (res_dipole.charges[1][1][1] - res_dipole.charges[2][1][1]).abs() < 1e-3,
        "H1/H2 yy symmetry violated"
    );
    assert!(
        (res_dipole.charges[1][2][2] - res_dipole.charges[2][2][2]).abs() < 1e-3,
        "H1/H2 zz symmetry violated"
    );
    assert!(
        (res_dipole.charges[1][1][2] + res_dipole.charges[2][1][2]).abs() < 1e-3,
        "H1/H2 yz mirror antisymmetry violated"
    );
}

#[test]
fn periodic_nao_mgo_born_charges_berry_phase() {
    let ctx = Context::new(Some(2), 1024 << 20).unwrap();
    // Rocksalt MgO primitive FCC cell (a = 7.96 Bohr ~ 4.21 Ang).
    let a = 7.96;
    let half = 0.5 * a;
    let problem = Problem {
        numbers: vec![12, 8],
        ghosts: vec![],
        positions: vec![[0.0, 0.0, 0.0], [half, half, half]],
        cell: [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        spec: r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.into(),
        options: PeriodicOptions {
            functional: "lda".into(),
            mesh: [2, 2, 2],
            tolerance: 1e-9,
            max_iterations: 150,
            symmetry: true,
            ..Default::default()
        },
    };
    let req = PeriodicBornRequest {
        berry_mesh: Some([2, 2, 2]),
        displacement: 0.01,
        symmetry_reduce: true,
        impose_asr: true,
    };
    let res = periodic_born_charges::<f64>(&ctx, &problem, &req).unwrap();

    // 1. Cubic site symmetry: Z*_Mg = +Z* I_3, Z*_O = -Z* I_3.
    let z_mg = res.charges[0];
    let z_o = res.charges[1];
    for i in 0..3 {
        assert!(
            (z_mg[i][i] - z_mg[0][0]).abs() < 1e-10,
            "Mg diagonal anisotropy: {:?}",
            z_mg
        );
        assert!(
            (z_o[i][i] - z_o[0][0]).abs() < 1e-10,
            "O diagonal anisotropy: {:?}",
            z_o
        );
        for j in 0..3 {
            if i != j {
                assert!(
                    z_mg[i][j].abs() < 1e-10,
                    "Mg off-diagonal nonzero: {:?}",
                    z_mg
                );
                assert!(z_o[i][j].abs() < 1e-10, "O off-diagonal nonzero: {:?}", z_o);
            }
        }
    }

    // 2. Physical ionic magnitude & polarity (MgO formal charge +-2, Born charge ~ +-1.9-2.2).
    assert!(
        z_mg[0][0] > 1.2 && z_mg[0][0] < 2.8,
        "unexpected Mg Born charge: {}",
        z_mg[0][0]
    );
    assert!(
        z_o[0][0] < -1.2 && z_o[0][0] > -2.8,
        "unexpected O Born charge: {}",
        z_o[0][0]
    );

    // 3. Acoustic sum rule (Mg + O ~ 0), and exact zero after enforcement.
    assert!(
        res.sum_rule.residual < 0.15,
        "MgO ASR residual too large: {} (Z_Mg={}, Z_O={})",
        res.sum_rule.residual,
        z_mg[0][0],
        z_o[0][0]
    );
    let corr = res.corrected.as_ref().unwrap();
    for a in 0..3 {
        for b in 0..3 {
            assert!((corr[0][a][b] + corr[1][a][b]).abs() < 1e-12);
        }
    }
}
