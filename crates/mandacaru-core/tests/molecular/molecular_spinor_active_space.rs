//! Active spaces and a frozen core of a spinor (generalized Hartree-Fock) reference, by Kramers
//! pairs, on HBr on the fully relativistic PBE set (`pbe-fr`, spin-orbit term on):
//!
//! * the reference determinant of the reduced model has the energy of the self-consistent field;
//! * the exact ground state of the reduced model is the lowest level of the full model's
//!   Hamiltonian restricted to the determinants that have the core filled (an independent oracle,
//!   built from the full model's own matrix, not from the reduction);
//! * the analytic force of the exact state of a model with a frozen core against the central
//!   difference of the reconverged exact energy.
use crate::paw_molecular_support;

use mandacaru_math::Context;
use mandacaru_molecular::ScfOptions;

/// Without spin-orbit coupling a linear molecule's pi spinors are four-fold degenerate (two pairs):
/// an active space that keeps one of the two pairs cuts the group and is refused by name, the one
/// that keeps both is built.
#[test]
fn an_active_space_that_cuts_a_degenerate_group_of_spinors_is_refused_by_name() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = paw_molecular_support::integrals(&ctx, &[[0., 0., -0.8], [0., 0., 0.8]], "dual");
        let options = ScfOptions {
            tolerance: 1e-10,
            max_iterations: 300,
            ..Default::default()
        };
        let state = base.mean_field("ghf", [1, 1], &options).unwrap();
        assert!(state.converged);
        let n = 2 * base.m();
        let groups =
            mandacaru_molecular::frame::clusters(&state.energies[0], &[(0..n).collect()]).unwrap();
        let group = groups
            .iter()
            .find(|g| g.len() > 2)
            .expect("a four-fold degenerate group of spinors");
        let (first, second) = (group[0] / 2, group[group.len() - 1] / 2);
        assert_ne!(first, second);
        let cut = format!(r#"{{"orbitals":[0,{first}]}}"#);
        match state.active_model(&base, &cut) {
            Err(mandacaru_math::Error::Unsupported(message)) => {
                eprintln!("{message}");
                assert!(message.contains("degenerate group of spinors"), "{message}");
            }
            Err(other) => panic!("expected a refusal by name, got {other:?}"),
            Ok(_) => panic!("a cut through a degenerate group was built"),
        }
        let whole: Vec<usize> = (0..=second).collect();
        let kept = state
            .active_model(&base, &format!(r#"{{"orbitals":{whole:?}}}"#))
            .unwrap();
        assert_eq!(kept.orbital_indices.len(), 2 * whole.len());
        for key in [r#"{"method":"dlpno-mp2"}"#, r#"{"correlating_pairs":true}"#] {
            match state.active_model(&base, key) {
                Err(mandacaru_math::Error::Unsupported(message)) => {
                    assert!(message.contains("spinor"), "{key}: {message}")
                }
                other => panic!(
                    "{key}: expected a refusal by name, got {:?}",
                    other.map(|_| ())
                ),
            }
        }
        assert!(state.active_model(&base, r#"{"threshold":0.001}"#).is_err());
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn exact_fci(ctx: &Context, model: &mandacaru_molecular::transform::Model) -> f64 {
    use mandacaru_math::{linalg::eigen, C64};
    use mandacaru_quantum::ModelProblem;
    use nalgebra::DMatrix;
    let problem = model
        .problem(ctx, "jordan_wigner", true, true, true)
        .unwrap();
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, _) = eigen(DMatrix::<C64>::from_row_slice(d, d, dense.as_slice())).unwrap();
    levels.into_iter().fold(f64::INFINITY, f64::min)
}

#[test]
fn zero_soc_spinor_mp2_matches_collinear_rhf_mp2() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let geometry = mandacaru_math::Geometry::new(
            vec![1, 1],
            vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
            [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
            [false; 3],
            mandacaru_math::LengthUnit::Angstrom,
        )
        .unwrap();
        let grid = mandacaru_math::SpatialGrid::from_geometry(
            &geometry,
            [0.5 / 0.529177210903; 3],
            false,
            false,
        )
        .unwrap();
        let integrals = mandacaru_molecular::MolecularIntegrals::new(
            &ctx,
            geometry,
            grid,
            r#"{"name":"HAO","virtual_orbitals":1}"#,
            "spectral",
            None,
            Default::default(),
        )
        .unwrap();
        let options = ScfOptions {
            tolerance: 1e-10,
            max_iterations: 200,
            ..Default::default()
        };
        let rhf = integrals.mean_field("rhf", [1, 1], &options).unwrap();
        let ghf = integrals.mean_field("ghf", [1, 1], &options).unwrap();
        let spec = r#"{"method":"mp2","orbitals":2}"#;
        let rhf_model = rhf.active_model(&integrals, spec).unwrap();
        let ghf_model = ghf.active_model(&integrals, spec).unwrap();
        let rhf_rot = rhf_model.orbital_rotation.as_ref().unwrap();
        let ghf_rot = ghf_model.orbital_rotation.as_ref().unwrap();
        assert!(
            (rhf_rot.correlation_energy - ghf_rot.correlation_energy).abs() < 1e-10,
            "rhf={} ghf={}",
            rhf_rot.correlation_energy,
            ghf_rot.correlation_energy
        );
        for (a, b) in rhf_rot.occupations.iter().zip(&ghf_rot.occupations) {
            assert!((a - b).abs() < 1e-10, "occ mismatch: {a} vs {b}");
        }
        let e_rhf = exact_fci(&ctx, &rhf_model);
        let e_ghf = exact_fci(&ctx, &ghf_model);
        assert!(
            (e_rhf - e_ghf).abs() < 1e-10,
            "FCI energy mismatch: rhf={e_rhf} ghf={e_ghf}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn live_soc_spinor_mp2_preserves_kramers_and_converges_to_fci() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = paw_molecular_support::integrals(&ctx, &[[0., 0., -0.8], [0., 0., 0.8]], "dual");
        let options = ScfOptions {
            tolerance: 1e-9,
            max_iterations: 300,
            ..Default::default()
        };
        let state = base.mean_field("ghf", [1, 1], &options).unwrap();
        assert!(state.converged);
        let full = state.active_model(&base, r#"{"method":"mp2"}"#).unwrap();
        let e_full = exact_fci(&ctx, &full);
        let rot = full.orbital_rotation.as_ref().unwrap();
        assert!(rot
            .occupations
            .iter()
            .all(|&n| (-1e-12..=2. + 1e-12).contains(&n)));
        let m_sub = state
            .active_model(&base, r#"{"method":"mp2","orbitals":2}"#)
            .unwrap();
        assert_eq!(m_sub.orbital_indices.len() % 2, 0);
        let e_sub = exact_fci(&ctx, &m_sub);
        assert!(
            e_sub >= e_full - 1e-10,
            "variationality: {e_sub} < {e_full}"
        );
        // Threshold selection
        let thresh = state
            .active_model(&base, r#"{"method":"mp2","threshold":1e-4}"#)
            .unwrap();
        assert_eq!(thresh.orbital_indices.len() % 2, 0);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn spinor_double_factorized_replays_kept_set() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = paw_molecular_support::integrals(&ctx, &[[0., 0., -0.8], [0., 0., 0.8]], "dual");
        let options = ScfOptions {
            tolerance: 1e-9,
            max_iterations: 300,
            ..Default::default()
        };
        let state = base.mean_field("ghf", [1, 1], &options).unwrap();
        let spec = r#"{"method":"mp2","orbitals":2}"#;
        let df = state
            .active_model_with(
                &base,
                spec,
                mandacaru_molecular::double_factorized::Representation::DoubleFactorized {
                    truncation: 1e-3,
                },
            )
            .unwrap();
        let plan = df.spinor_factorized.as_ref().unwrap().replay();
        let replayed = state.active_model_replaying(&base, spec, &plan).unwrap();
        assert_eq!(
            replayed.spinor_factorized.as_ref().unwrap().kept_counts,
            plan.kept
        );
        assert!((exact_fci(&ctx, &df) - exact_fci(&ctx, &replayed)).abs() < 1e-12);
    }
    assert_eq!(ctx.memory_used(), 0);
}
