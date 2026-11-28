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
        for key in [
            r#"{"method":"mp2"}"#,
            r#"{"threshold":0.001}"#,
            r#"{"symmetry":true}"#,
            r#"{"correlating_pairs":true}"#,
        ] {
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
    }
    assert_eq!(ctx.memory_used(), 0);
}
