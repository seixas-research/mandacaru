//! The nonspherical check of the one-center terms (`mandacaru_paw::validate::nonspherical`): frozen
//! orbitals built from a carbon file's own partial waves (a `p_x^2` shell, `p_x p_y`, the bond
//! hybrids of diamond, a `p`-`d` mixture of `L` up to 4), the engine's tensor and sphere evaluator
//! against direct numerical integration. Measured 2026-12-17 on lane B's file: Hartree residues
//! 3e-8..6e-7 Ha; xc 1e-6..4e-6 Ha at the same radial derivative (1e-11 with the engine's own
//! stencil); the production angular rule (degree 17) is 2.6e-5 Ha from degree 47 at worst. The
//! tolerances are set above the same numbers on the coarser grid of the generated file.
use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::generate::{generate, recipe::Recipe};
use mandacaru_paw::validate::nonspherical::check;

#[test]
fn the_one_center_terms_of_nonspherical_states_match_direct_integration() {
    let ctx = Context::new(Some(2), 2usize << 30).unwrap();
    let recipe = Recipe::for_dataset("C", "pbe", Treatment::Scalar).unwrap();
    let ds = generate(&ctx, &recipe).unwrap().dataset;
    let reports = check(&ctx, &ds).unwrap();
    assert_eq!(reports.len(), 5);
    for r in &reports {
        let message = format!("{r:?}");
        // The engine's tensor against the Poisson integral of the same densities.
        assert!(r.hartree_residue().abs() < 1e-6, "Hartree {message}");
        assert!(
            r.hartree_extrapolation < 1e-6,
            "the numeric Hartree is converged: {message}"
        );
        // The sphere evaluator at degree 47 on every node against finite differences: its
        // second-order radial derivative is the whole difference.
        assert!(
            r.xc_implementation().abs() < 5e-5,
            "xc implementation {message}"
        );
        // The production rule (degree 17, strided radial nodes) against the fine one.
        assert!(r.xc_quadrature().abs() < 1e-4, "xc quadrature {message}");
    }
    // The states are nonspherical: their Hartree remainder carries an L = 2 part that the
    // spherical atom of `paw_transfer` cannot see.
    let l2 = |label: &str| -> f64 {
        let r = reports.iter().find(|r| r.label.contains(label)).unwrap();
        r.hartree_numeric_by_l.iter().find(|x| x.0 == 2).unwrap().1
    };
    assert!(l2("2px2") > 1e-3);
    assert!(l2("bond hybrids") > 1e-3);
}
