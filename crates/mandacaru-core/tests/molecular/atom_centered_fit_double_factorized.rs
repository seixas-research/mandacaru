//! The leaves of the double-factorized two-body representation of an all-electron molecule are the
//! factors of its density fit (`two_body={"method": "ri-v", "representation":
//! "double-factorized"}`): they carry positive signs (the fit is a sum of squares), the model at
//! truncation zero has the ground energy of the fit's dense model, that energy follows the
//! pivoted-Cholesky route within the fit error, and the truncation moves it by no more than its
//! stated bound.
use super::atom_centered_fit::{diatomic, geometry};
use mandacaru_algebra::{Basis, Encoding};
use mandacaru_math::{Context, SpatialGrid};
use mandacaru_molecular::{
    double_factorized::Representation, transform::Model, MolecularIntegrals, ScfOptions,
};
use nalgebra::{DMatrix, SymmetricEigen};

fn integrals(ctx: &Context, method: Option<&str>) -> MolecularIntegrals {
    let (numbers, positions) = diatomic([1, 1], 0.74);
    let geometry = geometry(&numbers, &positions);
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let fit = method
        .map(|m| format!(r#","fit":{{"method":"{m}"}}"#))
        .unwrap_or_default();
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"reference_functional":"pbe"{fit}}}"#
    );
    MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

/// The exact ground energy of `model` in its particle sector, by dense diagonalization.
fn ground(ctx: &Context, model: &Model) -> f64 {
    let encoding = Encoding::new("jordan_wigner", 2 * model.m, model.particles).unwrap();
    let basis = Basis::new(ctx, &encoding, true).unwrap();
    let operator = model.operator(ctx, "jordan_wigner").unwrap();
    let d = basis.len();
    let dense = operator.dense(ctx, &basis).unwrap();
    let matrix = DMatrix::from_fn(d, d, |i, j| dense.as_slice()[i * d + j].re);
    SymmetricEigen::new(matrix).eigenvalues.min()
}

#[test]
fn the_leaves_of_a_fit_are_positive_and_follow_the_cholesky_route() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = ScfOptions::default();
    let mut energy = Vec::new();
    for method in [None, Some("ri-v"), Some("ri-lvl")] {
        let integrals = integrals(&ctx, method);
        let state = integrals.mean_field("rhf", [1, 1], &options).unwrap();
        let dense = ground(&ctx, &state.active_model(&integrals, "{}").unwrap());
        let mut previous = None;
        for truncation in [0., 1e-5, 1e-4, 1e-3] {
            let model = state
                .active_model_with(
                    &integrals,
                    "{}",
                    Representation::DoubleFactorized { truncation },
                )
                .unwrap();
            let f = model.factorized.as_ref().unwrap();
            assert!(f.leaves.iter().all(|leaf| leaf.sign > 0.));
            assert!(f.error_bound <= truncation.max(1e-10), "{}", f.error_bound);
            let e = ground(&ctx, &model);
            eprintln!(
                "{method:?} truncation {truncation:e}: {} leaves, {} kept, E {e:.8} (dense {dense:.8})",
                f.leaves.len(),
                f.kept
            );
            // the truncation moves a ground energy by at most its bound
            assert!(
                (e - dense).abs() <= f.error_bound + 1e-9,
                "{e} against {dense}"
            );
            if let Some(count) = previous {
                assert!(f.kept <= count);
            }
            // the truncated model is close to the dense one (measured 1.3e-6 Ha at 1e-3)
            assert!((e - dense).abs() < 1e-5, "{e} against {dense}");
            previous = Some(f.kept);
            if truncation == 0. {
                energy.push(e);
            }
        }
    }
    // the fit follows the pivoted-Cholesky route to the fit error (a few meV)
    // measured 8.5e-6 (RI-V) and 8.9e-6 (RI-LVL) Ha on this H2
    assert!((energy[1] - energy[0]).abs() < 3e-5, "{energy:?}");
    assert!((energy[2] - energy[0]).abs() < 3e-5, "{energy:?}");
}
