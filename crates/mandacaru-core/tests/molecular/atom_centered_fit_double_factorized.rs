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

/// The largest element of `<pq|rs> - sum_l s_l L^l_pr L^l_qs`, the leaves of `factorized`
/// against the dense tensor `dense` (`n^4`, row major).
fn reconstruction_error(ctx: &Context, factorized: &Model, dense: &Model) -> f64 {
    let n = dense.m;
    let exact = dense.two_body("test").unwrap().real_dense(ctx).unwrap();
    let mut rebuilt = vec![0.; n * n * n * n];
    for part in factorized.factorized.as_ref().unwrap().pairings() {
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        rebuilt[((p * n + q) * n + r) * n + s] +=
                            part.sign * (part.matrix[(p, r)] * part.matrix[(q, s)]).re;
                    }
                }
            }
        }
    }
    exact
        .as_slice()
        .iter()
        .zip(&rebuilt)
        .fold(0., |m: f64, (a, b)| m.max((a - b).abs()))
}

#[test]
fn the_leaves_rebuild_the_integrals_and_the_operator_of_their_fit() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = ScfOptions::default();
    let cholesky = integrals(&ctx, None);
    let state = cholesky.mean_field("rhf", [1, 1], &options).unwrap();
    let exact = state.active_model(&cholesky, "{}").unwrap();
    let exact_two = exact.two_body("test").unwrap().real_dense(&ctx).unwrap();
    for method in [None, Some("ri-v"), Some("ri-lvl")] {
        let fitted = integrals(&ctx, method);
        // The same orbitals, so the difference of the tensors is the fit's error alone.
        let dense = state.active_model(&fitted, "{}").unwrap();
        let two = dense.two_body("test").unwrap().real_dense(&ctx).unwrap();
        let fit_error = two
            .as_slice()
            .iter()
            .zip(exact_two.as_slice())
            .fold(0., |m: f64, (a, b)| m.max((a - b).abs()));
        let at = |truncation: f64| {
            state
                .active_model_with(
                    &fitted,
                    "{}",
                    Representation::DoubleFactorized { truncation },
                )
                .unwrap()
        };
        let untruncated = at(0.);
        let zero = reconstruction_error(&ctx, &untruncated, &dense);
        let cut = reconstruction_error(&ctx, &at(1e-3), &dense);
        // The element of the occupied orbital, `<00|00>`; the largest error is between virtuals.
        let occupied = (two.as_slice()[0] - exact_two.as_slice()[0]).abs();
        eprintln!(
            "{method:?}: fit error {fit_error:.2e} (occupied {occupied:.2e}), rebuilt at tau=0 {zero:.2e}, at 1e-3 Ha {cut:.2e}"
        );
        assert!(zero < 1e-12, "{zero:e}");
        assert!(cut < 1e-4, "{cut:e}");
        // Measured on H2 DZP: the occupied element is off by 6e-6 (RI-V) and 2.5e-5 Ha
        // (RI-LVL); the largest element, between virtual orbitals, by 2.4e-2 and 0.17 Ha.
        let largest = if method == Some("ri-lvl") { 0.25 } else { 5e-2 };
        assert!(occupied < 1e-4, "{occupied:e}");
        assert!(fit_error < largest, "{fit_error:e}");
        // The operator: every coefficient to the 1e-12 cutoff; the factorized one holds no
        // string the dense one lacks (the dense one keeps roundoff strings below the cutoff).
        let a = dense.operator(&ctx, "jordan_wigner").unwrap();
        let b = untruncated.operator(&ctx, "jordan_wigner").unwrap();
        let terms = |o: &mandacaru_algebra::Operator| {
            o.terms
                .iter()
                .map(|t| ((t.x, t.z), t.coefficient))
                .collect::<std::collections::HashMap<_, _>>()
        };
        let (a, b) = (terms(&a), terms(&b));
        assert!(b.keys().all(|k| a.contains_key(k)));
        for (key, value) in &a {
            let other = b.get(key).copied().unwrap_or_default();
            assert!((*value - other).norm() < 2e-12);
        }
    }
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
    // measured 8.5e-6 (RI-V) Ha on this H2; RI-LVL 3.6e-5 Ha at its default threshold 1e-6
    // (8.9e-6 at the former default 1e-4)
    assert!((energy[1] - energy[0]).abs() < 3e-5, "{energy:?}");
    assert!((energy[2] - energy[0]).abs() < 5e-5, "{energy:?}");
}
