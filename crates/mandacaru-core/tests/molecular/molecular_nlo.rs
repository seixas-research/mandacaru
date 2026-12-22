//! Molecular finite-field NLO tests and benchmarks (polarizability alpha and hyperpolarizability
//! beta, gamma) on CO and H2O with PBE, B3LYP, and spinor SOC.

use crate::paw_molecular_support::{analytic_shells, molecule_with};
use mandacaru_math::Context;
use mandacaru_molecular::nlo::{hyperpolarizability, MolecularNloRequest, NloMethod};
use mandacaru_molecular::paw::Arrays;
use mandacaru_molecular::MolecularIntegrals;

fn build_molecule(
    ctx: &Context,
    numbers: &[u8],
    symbols: &[&str],
    positions_bohr: &[[f64; 3]],
    library: &str,
) -> Option<MolecularIntegrals> {
    let Ok(root) = std::env::var("MANDACARU_PAW_PATH") else {
        return None;
    };
    let paths: Vec<String> = symbols
        .iter()
        .map(|s| {
            std::path::PathBuf::from(&root)
                .join(library)
                .join(format!("{s}.parquet"))
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let specs: Vec<serde_json::Value> = paths
        .iter()
        .map(|p| serde_json::json!({ "file": p }))
        .collect();
    let species_idx: Vec<usize> = (0..numbers.len()).collect();
    let shells = analytic_shells(&species_idx);
    Some(molecule_with(
        ctx,
        numbers,
        positions_bohr,
        12.0,
        0.4,
        (specs, species_idx, Arrays::new()),
        "raw",
        &shells,
        &[],
    ))
}

#[test]
fn co_hyperpolarizability_pbe_and_b3lyp_symmetry_and_values() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // CO along z-axis, bond length 2.132 Bohr (1.128 Angstrom).
    let Some(mut integrals) = build_molecule(
        &ctx,
        &[6, 8],
        &["C", "O"],
        &[[0.0, 0.0, -1.218], [0.0, 0.0, 0.914]],
        "pbe-sr",
    ) else {
        return;
    };

    for xc in ["pbe", "b3lyp"] {
        let req = MolecularNloRequest {
            compute_gamma: xc == "pbe",
            ..MolecularNloRequest::default()
        };
        let res = hyperpolarizability(
            &mut integrals,
            &NloMethod::KohnSham {
                functional: xc.to_string(),
                unrestricted: false,
            },
            [5, 5],
            &req,
        )
        .unwrap();

        eprintln!(
            "CO ({xc}): alpha_iso={:.3} a.u., beta_zzz={:.3} a.u., beta_tot={:.3} a.u. ({:.4} x 10^-30 esu)",
            res.alpha_iso, res.beta[2][2][2], res.beta_tot, res.beta_tot_esu_e30
        );
        assert!(res.alpha_iso > 1.0);
        // C_inf_v along z: transverse beta_xxx = beta_yyy = 0 by symmetry.
        assert!(res.beta[0][0][0].abs() < 1e-3);
        assert!(res.beta[1][1][1].abs() < 1e-3);
        assert!((res.beta[2][0][0] - res.beta[2][1][1]).abs() < 1e-3);
        if let Some(g) = res.gamma_diagonal {
            assert!(g[2][2].is_finite());
        }
    }

    // Spinor parity check on CO (PBE, zero SOC -> matches collinear PBE).
    let res_col = hyperpolarizability(
        &mut integrals,
        &NloMethod::KohnSham {
            functional: "pbe".to_string(),
            unrestricted: false,
        },
        [5, 5],
        &MolecularNloRequest::default(),
    )
    .unwrap();
    let res_sp = hyperpolarizability(
        &mut integrals,
        &NloMethod::SpinorKohnSham {
            functional: "pbe".to_string(),
        },
        [5, 5],
        &MolecularNloRequest::default(),
    )
    .unwrap();
    assert!(
        (res_col.beta_tot - res_sp.beta_tot).abs() < 1e-2,
        "spinor CO beta_tot {} vs collinear {}",
        res_sp.beta_tot,
        res_col.beta_tot
    );
}

#[test]
fn h2o_hyperpolarizability_pbe_and_b3lyp() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // H2O in yz plane, C2v symmetry along z (bond 1.809 Bohr, angle 104.5 deg).
    let half_angle = (104.5f64 * 0.5).to_radians();
    let r = 1.809;
    let y = r * half_angle.sin();
    let z = r * half_angle.cos();
    let Some(mut integrals) = build_molecule(
        &ctx,
        &[8, 1, 1],
        &["O", "H", "H"],
        &[[0.0, 0.0, 0.0], [0.0, y, z], [0.0, -y, z]],
        "pbe-sr",
    ) else {
        return;
    };

    for xc in ["pbe", "b3lyp"] {
        let res = hyperpolarizability(
            &mut integrals,
            &NloMethod::KohnSham {
                functional: xc.to_string(),
                unrestricted: false,
            },
            [4, 4],
            &MolecularNloRequest::default(),
        )
        .unwrap();

        eprintln!(
            "H2O ({xc}): alpha_iso={:.3} a.u., beta_zzz={:.3} a.u., beta_parallel={:.3} a.u. ({:.4} x 10^-30 esu)",
            res.alpha_iso, res.beta[2][2][2], res.beta_parallel, res.beta_tot_esu_e30
        );
        assert!(res.alpha_iso > 1.0);
        // Out-of-plane x component vanishes by C2v symmetry.
        assert!(res.beta[0][0][0].abs() < 1e-3);
        let json = res.to_json().unwrap();
        assert!(json.contains("\"beta_tot_au\""));
    }
}
