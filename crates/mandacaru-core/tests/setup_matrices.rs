//! Integration tests for the periodic PAW setup matrices and crystal assembly (WP-M).
//!
//! Covers:
//! - Per-kpoint matrices (overlap S, kinetic T, fixed Hamiltonian, projections C, Lowdin transform)
//! - Parity of k together versus one by one
//! - Spin-orbit term properties
//! - Full `PeriodicSetup::build` producing a valid `Crystal`
//! - `PeriodicSetup::with_cell` retaining pins under cell strain

mod setup_shells_support;

use mandacaru_core::{
    math::{linalg::eigen, storage::Precision, SpatialGrid},
    periodic::setup::{
        blocks,
        matrices::{kpoint_matrices, MatrixAssembly},
        parse::{create_setup, AtomSpec, SetupInput},
        spheres,
    },
};
use nalgebra::{DMatrix, Matrix3};
use setup_shells_support::*;
use std::sync::Arc;

#[test]
fn fused_projector_products_match_general_complex_matrix_products() {
    use mandacaru_core::periodic::setup::matrices::projector_products;
    use num_complex::Complex64;
    let ctx = context();
    let (m, p) = (3, 4);
    let c = DMatrix::from_fn(m, p, |i, j| {
        Complex64::new((i + 2 * j) as f64 * 0.13, (2 * i + j) as f64 * 0.07)
    });
    let q = DMatrix::from_fn(p, p, |i, j| {
        Complex64::new((i + j) as f64 * 0.11, (i as f64 - j as f64) * 0.03)
    });
    let d = DMatrix::from_fn(p, p, |i, j| {
        Complex64::new((i * j) as f64 * 0.05, (i + j) as f64 * 0.04)
    });
    let (actual_q, actual_d) = projector_products(
        &ctx,
        m,
        p,
        |i, j| c[(i, j)],
        |i, j| q[(i, j)],
        |i, j| d[(i, j)],
    )
    .unwrap();
    assert!((&actual_q - &c * &q * c.adjoint()).norm() < 1e-12);
    assert!((&actual_d - &c * &d * c.adjoint()).norm() < 1e-12);
    let hermitian_q = (&q + q.adjoint()) * Complex64::new(0.5, 0.);
    let hermitian_d = (&d + d.adjoint()) * Complex64::new(0.5, 0.);
    let (actual_q, actual_d) = projector_products(
        &ctx,
        m,
        p,
        |i, j| c[(i, j)],
        |i, j| hermitian_q[(i, j)],
        |i, j| hermitian_d[(i, j)],
    )
    .unwrap();
    assert!((&actual_q - &c * &hermitian_q * c.adjoint()).norm() < 1e-12);
    assert!((&actual_d - &c * &hermitian_d * c.adjoint()).norm() < 1e-12);
    let mut sparse_q = DMatrix::zeros(p, p);
    let mut sparse_d = DMatrix::zeros(p, p);
    sparse_q[(0, p - 1)] = Complex64::new(0.4, -0.2);
    sparse_d[(p - 1, 0)] = Complex64::new(-0.3, 0.7);
    let (actual_q, actual_d) = projector_products(
        &ctx,
        m,
        p,
        |i, j| c[(i, j)],
        |i, j| sparse_q[(i, j)],
        |i, j| sparse_d[(i, j)],
    )
    .unwrap();
    assert!((&actual_q - &c * &sparse_q * c.adjoint()).norm() < 1e-12);
    assert!((&actual_d - &c * &sparse_d * c.adjoint()).norm() < 1e-12);
    let (empty_q, empty_d) = projector_products(
        &ctx,
        m,
        0,
        |_, _| unreachable!(),
        |_, _| unreachable!(),
        |_, _| unreachable!(),
    )
    .unwrap();
    assert_eq!(empty_q.norm(), 0.);
    assert_eq!(empty_d.norm(), 0.);
}

#[test]
fn tiled_projector_products_match_general_complex_matrix_products() {
    use mandacaru_core::periodic::setup::matrices::projector_products;
    use num_complex::Complex64;
    let ctx = context();
    let (m, p) = (32, 96);
    let c = DMatrix::from_fn(m, p, |i, j| {
        Complex64::new(
            ((i + 2 * j) as f64 * 0.13).sin(),
            ((2 * i + j) as f64 * 0.07).cos(),
        )
    });
    let q = DMatrix::from_fn(p, p, |i, j| {
        if i / 3 == j / 3 {
            Complex64::new((i + j) as f64 * 0.01, (i as f64 - j as f64) * 0.003)
        } else {
            Complex64::new(0., 0.)
        }
    });
    let d = DMatrix::from_fn(p, p, |i, j| {
        if i == j || (i == 0 && j == p - 1) {
            Complex64::new((i + j) as f64 * 0.005, (i + j) as f64 * 0.002)
        } else {
            Complex64::new(0., 0.)
        }
    });
    let (actual_q, actual_d) = projector_products(
        &ctx,
        m,
        p,
        |i, j| c[(i, j)],
        |i, j| q[(i, j)],
        |i, j| d[(i, j)],
    )
    .unwrap();
    assert!(ctx.memory_peak() < 2 * m * p * std::mem::size_of::<Complex64>());
    assert!((&actual_q - &c * &q * c.adjoint()).norm() < 1e-10);
    assert!((&actual_d - &c * &d * c.adjoint()).norm() < 1e-10);
}

#[test]
fn test_the_sphere_bloch_sums_k_together_vs_one_by_one() {
    let ctx = context();
    let (cell, basis) = silicon(&ctx);
    let ds = dataset(&ctx, "lda-sr", "Si");
    let projectors = projector_list(&ctx, &ds, &cell.centers, false);

    let k1 = [0.1, -0.2, 0.15];
    let k2 = [-0.05, 0.12, 0.25];
    let k_all = [k1, k2];

    // Projections together
    let p_together =
        spheres::projections(&ctx, &basis.shells, &cell.lattice, &k_all, &projectors).unwrap();

    // Projections one by one
    let p1 = spheres::projections(&ctx, &basis.shells, &cell.lattice, &[k1], &projectors).unwrap();
    let p2 = spheres::projections(&ctx, &basis.shells, &cell.lattice, &[k2], &projectors).unwrap();

    let m = basis.shells.functions();
    let p = projectors.len();
    let stride = m * p;

    let diff1 = relative(&p_together.as_slice()[..stride], p1.as_slice());
    let diff2 = relative(&p_together.as_slice()[stride..], p2.as_slice());

    assert!(diff1 < 1e-12, "k1 mismatch: {diff1}");
    assert!(diff2 < 1e-12, "k2 mismatch: {diff2}");
}

#[test]
fn polarized_hydrogen_setup_builds_crystal_matrices() {
    let ctx = context();
    let ds = Arc::new(dataset(&ctx, "lda-sr", "H"));
    let input = serde_json::json!({
        "lattice": [8.,0.,0., 0.,8.,0., 0.,0.,8.],
        "grid_shape": [8,8,8],
        "atoms": [{"species":0,"symbol":"H","fractional":[0.,0.,0.]}],
        "basis_size": "DZP", "symmetry": false
    });
    let setup = create_setup(
        &ctx,
        mandacaru_core::periodic::setup::parse_input_json(&input).unwrap(),
        vec![ds],
    )
    .unwrap();
    assert_eq!(setup.shells.functions(), 5);
    let crystal = setup.build(&ctx).unwrap();
    assert_eq!(crystal.m, 5);
    assert_eq!(crystal.electrons, 1.);
    assert!(crystal.description_unavailable.is_none());
    let point = &crystal.points[0];
    let eye = point.lowdin.adjoint() * &point.overlap * &point.lowdin;
    assert!((eye - DMatrix::identity(5, 5)).norm() < 1e-10);
}

/// The setup reduces a Monkhorst-Pack mesh itself (operations that keep it, then time reversal), and
/// the `setup`/`sites` blocks its description writes are read back by `Description::parse` into the
/// same description: the snapshot of a Rust-built crystal keeps what its forces are rebuilt from.
#[test]
fn the_setup_reduces_its_mesh_and_its_description_round_trips() {
    use mandacaru_core::periodic::description::Description;
    let ctx = context();
    let ds = Arc::new(dataset(&ctx, "lda-sr", "Si"));
    let a = 10.26;
    let input = serde_json::json!({
        "lattice": [0., 0.5 * a, 0.5 * a, 0.5 * a, 0., 0.5 * a, 0.5 * a, 0.5 * a, 0.],
        "grid_shape": [12, 12, 12],
        "atoms": [{"species": 0, "symbol": "Si", "fractional": [0., 0., 0.]},
                  {"species": 0, "symbol": "Si", "fractional": [0.25, 0.25, 0.25]}],
        "mesh": {"size": [4, 4, 4], "gamma": true}, "basis_size": "SZ", "symmetry": true,
    });
    let parsed = mandacaru_core::periodic::setup::parse::parse_input_json(&input).unwrap();
    assert!(parsed.kpoints_frac.is_empty());
    let setup = create_setup(&ctx, parsed, vec![ds.clone()]).unwrap();
    // 64 points of the Gamma-centered 4x4x4 mesh reduce to the 8 of the diamond wedge.
    assert_eq!(setup.kpoints_frac.len(), 8);
    assert!((setup.weights.iter().sum::<f64>() - 1.).abs() < 1e-12);
    let mut both = input.clone();
    both["kpoints"] = serde_json::json!([{"fractional": [0., 0., 0.]}]);
    assert!(mandacaru_core::periodic::setup::parse::parse_input_json(&both).is_err());

    let crystal = setup.build(&ctx).unwrap();
    let description = crystal.description.as_ref().unwrap();
    let operations = description.operations.as_ref().unwrap();
    assert_eq!(operations.rotations.len(), crystal.permutations.len());
    let (block, sites) = description.blocks();
    let labels: Vec<_> = description
        .channels
        .iter()
        .map(|&(a, l, m)| serde_json::json!([a, l, m]))
        .collect();
    let root = serde_json::json!({"setup": block, "sites": sites, "channel_labels": labels});
    let shape = crystal.grid.index.shape();
    let cell = Matrix3::from_fn(|i, j| shape[j] as f64 * crystal.grid.step[(i, j)]);
    let back = Description::parse(
        &ctx,
        &root,
        crystal.m,
        crystal.p,
        &cell,
        shape,
        &crystal.permutations,
    )
    .unwrap();
    assert_eq!(back.blocks(), description.blocks());
}

#[test]
fn matrices_at_is_bit_identical_across_thread_and_auto_layouts() {
    let ctx1 = mandacaru_core::Context::new(Some(1), 1 << 30).unwrap();
    let ctx4 = mandacaru_core::Context::new(Some(4), 1 << 30).unwrap();
    let ctx_auto = mandacaru_core::Context::new(Some(4), 1 << 30)
        .unwrap()
        .with_auto_layout()
        .unwrap();
    let ds = Arc::new(dataset(&ctx1, "lda-sr", "Si"));
    let a = 10.26;
    let input = serde_json::json!({
        "lattice": [0., a / 2., a / 2., a / 2., 0., a / 2., a / 2., a / 2., 0.],
        "grid_shape": [16, 16, 16],
        "atoms": [
            {"species": 0, "symbol": "Si", "fractional": [0., 0., 0.]},
            {"species": 0, "symbol": "Si", "fractional": [0.25, 0.25, 0.25]}
        ],
        "mesh": {"size": [2, 2, 2], "gamma": true},
        "basis_size": "SZ",
        "symmetry": false
    });
    let setup = create_setup(
        &ctx1,
        mandacaru_core::periodic::setup::parse_input_json(&input).unwrap(),
        vec![ds],
    )
    .unwrap();
    let shifted: Vec<[f64; 3]> = (0..6).map(|i| [0.05 * i as f64, 0.11, -0.07]).collect();
    let weights = vec![1.0 / shifted.len() as f64; shifted.len()];
    let ref_pts = setup.matrices_at(&ctx1, &shifted, &weights).unwrap();
    for ctx in [&ctx4, &ctx_auto] {
        let got_pts = setup.matrices_at(ctx, &shifted, &weights).unwrap();
        assert_eq!(got_pts.len(), ref_pts.len());
        for (a_pt, b_pt) in ref_pts.iter().zip(&got_pts) {
            assert_eq!(
                a_pt.overlap
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect::<Vec<_>>(),
                b_pt.overlap
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(
                a_pt.fixed
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect::<Vec<_>>(),
                b_pt.fixed
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(
                a_pt.lowdin
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect::<Vec<_>>(),
                b_pt.lowdin
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect::<Vec<_>>(),
            );
        }
    }
}
