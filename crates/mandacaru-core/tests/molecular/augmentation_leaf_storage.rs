//! The compact store of the PAW augmentation leaves (`paw::pair_leaves`): a one-center leaf
//! is `F K F^T` with the atom's `m x r` frame shared by its leaves and a small `r x r` core, a
//! compensation leaf is one dense `m x m` matrix held once for the Hartree-Fock and the
//! Kohn-Sham stores. The structure (what is held, what is shared) and every operation the
//! consumers apply are checked against the dense matrices, rebuilt here from the public frame and
//! core only as the test's own oracle.
use crate::paw_molecular_support;

use mandacaru_math::{Context, C64};
use mandacaru_paw::{pair_leaves::Leaf, pair_leaves::PairCorrection, pair_leaves::PairFactor};
use nalgebra::{DMatrix, DVector};
use paw_molecular_support::{integrals, H2};
use std::sync::Arc;

fn random(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}
fn matrix(seed: &mut u64, rows: usize, cols: usize) -> DMatrix<f64> {
    DMatrix::from_fn(rows, cols, |_, _| random(seed))
}
fn symmetric(seed: &mut u64, n: usize) -> DMatrix<f64> {
    let a = matrix(seed, n, n);
    0.5 * (&a + a.transpose())
}
fn complex(seed: &mut u64, rows: usize, cols: usize) -> DMatrix<C64> {
    DMatrix::from_fn(rows, cols, |_, _| C64::new(random(seed), random(seed)))
}
/// The dense matrix of a factor, from the public frame and core: the test's oracle.
fn dense(factor: PairFactor<'_>) -> DMatrix<f64> {
    match factor {
        PairFactor::Dense(matrix) => matrix.clone(),
        PairFactor::Centered { frame, core } => frame * core * frame.transpose(),
    }
}
fn near(a: &DMatrix<f64>, b: &DMatrix<f64>, what: &str) {
    let scale = 1. + b.amax();
    let worst = (a - b).amax();
    assert!(worst < 1e-12 * scale, "{what}: {worst:e}");
}
fn near_c(a: &DMatrix<C64>, b: &DMatrix<C64>, what: &str) {
    let scale = 1. + b.iter().map(|z| z.norm()).fold(0., f64::max);
    let worst = (a - b).iter().map(|z| z.norm()).fold(0., f64::max);
    assert!(worst < 1e-12 * scale, "{what}: {worst:e}");
}

/// A correction of two atoms' centered leaves (a frame each) and two dense leaves.
fn sample(ctx: &Context, m: usize, seed: &mut u64) -> PairCorrection {
    let frames: Vec<Arc<DMatrix<f64>>> = (0..2).map(|_| Arc::new(matrix(seed, m, 3))).collect();
    let mut leaves = Vec::new();
    for frame in &frames {
        for _ in 0..3 {
            let weight = random(seed);
            leaves.push((
                weight,
                Leaf::centered(frame.clone(), symmetric(seed, 3)).unwrap(),
            ));
        }
    }
    for _ in 0..2 {
        let weight = random(seed);
        leaves.push((weight, Leaf::dense(symmetric(seed, m))));
    }
    PairCorrection::new(leaves, ctx.reserve(0).unwrap()).unwrap()
}

#[test]
fn a_setup_holds_each_one_center_leaf_as_a_frame_and_a_core_and_each_dense_leaf_once() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let x = integrals(&ctx, &H2, "raw");
        let corrections = x.corrections.as_ref().unwrap();
        let (pairs, kohn_sham) = (&corrections.pairs, &corrections.dft.as_ref().unwrap().pairs);
        let m = x.m();
        assert!(pairs.centered_count() > 0 && pairs.dense_count() > 0);
        assert_eq!(pairs.len(), pairs.centered_count() + pairs.dense_count());
        // The Kohn-Sham store is the dense class of the Hartree-Fock one: the same allocations.
        assert_eq!(kohn_sham.centered_count(), 0);
        assert_eq!(kohn_sham.len(), pairs.dense_count());
        assert_eq!(kohn_sham.dense_shared_with(pairs), kohn_sham.len());
        assert!(kohn_sham
            .weights()
            .zip(pairs.dense().map(|(w, _)| w))
            .all(|(a, b)| a == b));
        // Held bytes: every dense matrix, one frame per atom, one core per centered leaf.
        let frame = pairs
            .centered()
            .find_map(|(_, leaf)| match leaf {
                PairFactor::Centered { frame, .. } => Some(frame.ncols()),
                PairFactor::Dense(_) => None,
            })
            .unwrap();
        let atoms = x.geometry.numbers().len();
        let expected = 8
            * (pairs.dense_count() * m * m
                + atoms * m * frame
                + pairs.centered_count() * frame * frame);
        assert_eq!(pairs.stored_bytes(), expected);
        assert!(pairs.centered().all(|(_, leaf)| matches!(
            leaf,
            PairFactor::Centered { frame, .. } if frame.nrows() == m
        )));
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_factored_operations_equal_the_operations_on_the_dense_matrices() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let m = 9;
    let mut seed = 11;
    let pairs = sample(&ctx, m, &mut seed);
    let (d, y) = (matrix(&mut seed, m, m), matrix(&mut seed, m, m));
    let (dz, yz) = (complex(&mut seed, m, m), complex(&mut seed, m, m));
    let (left, right) = (matrix(&mut seed, m, 4), matrix(&mut seed, m, 5));
    let (left_z, right_z) = (complex(&mut seed, m, 4), complex(&mut seed, m, 5));
    let x = DVector::from_fn(m, |_, _| random(&mut seed));
    let xz = DVector::from_fn(m, |_, _| C64::new(random(&mut seed), random(&mut seed)));
    let lifted = |l: &DMatrix<f64>| l.map(|v| C64::new(v, 0.));
    for (index, (_, factor)) in pairs.iter().enumerate() {
        let l = dense(factor);
        let name = |what: &str| format!("leaf {index} {what}");
        for (a, b) in [(0, 0), (2, 5), (7, 3)] {
            assert!(
                (factor.get(a, b) - l[(a, b)]).abs() < 1e-13,
                "{}",
                name("get")
            );
        }
        near(
            &factor.block(&left, &right),
            &(left.transpose() * &l * &right),
            &name("block"),
        );
        near_c(
            &factor.block(&left_z, &right_z),
            &(left_z.adjoint() * lifted(&l) * &right_z),
            &name("complex block"),
        );
        assert!(
            (factor.dot(&y) - l.component_mul(&y).sum()).abs() < 1e-12,
            "{}",
            name("dot")
        );
        let reference = (&dz * lifted(&l)).trace();
        assert!(
            (factor.trace_with(&dz) - reference).norm() < 1e-12,
            "{}",
            name("complex trace")
        );
        let reference = (&d * &l).trace();
        assert!(
            (factor.trace_with(&d) - reference).abs() < 1e-12,
            "{}",
            name("trace")
        );
        assert!(
            (factor.trace_square(&d) - ((&d * &l) * (&d * &l)).trace()).abs() < 1e-12,
            "{}",
            name("trace square")
        );
        let mut out = y.clone();
        factor.add_scaled(&mut out, 0.7);
        near(&out, &(&y + &l * 0.7), &name("add_scaled"));
        let mut out = yz.clone();
        factor.add_scaled(&mut out, C64::new(0.7, -0.2));
        near_c(
            &out,
            &(&yz + lifted(&l) * C64::new(0.7, -0.2)),
            &name("complex add_scaled"),
        );
        let mut out = y.clone();
        factor.add_conjugate(&d, &mut out, -1.3);
        near(&out, &(&y + (&l * &d * &l) * -1.3), &name("add_conjugate"));
        let mut out = yz.clone();
        factor.add_conjugate(&dz, &mut out, C64::new(0.4, 0.));
        near_c(
            &out,
            &(&yz + (lifted(&l) * &dz * lifted(&l)) * C64::new(0.4, 0.)),
            &name("complex add_conjugate"),
        );
        assert!(
            (factor.apply(&x) - &l * &x).amax() < 1e-12,
            "{}",
            name("apply")
        );
        assert!(
            (factor.apply(&xz) - lifted(&l) * &xz)
                .iter()
                .all(|z| z.norm() < 1e-12),
            "{}",
            name("complex apply")
        );
    }
    // `value` is the signed sum of the products of the dense matrices' elements.
    for (a, b, c, e) in [(0, 1, 2, 3), (4, 4, 4, 4), (8, 0, 3, 7)] {
        let reference: f64 = pairs
            .iter()
            .map(|(w, f)| {
                let l = dense(f);
                w * l[(a, b)] * l[(c, e)]
            })
            .sum();
        assert!((pairs.value(a, b, c, e) - reference).abs() < 1e-13);
    }
}

/// The fused Coulomb and exchange terms of a real density are the leaf-by-leaf operations, bit
/// for bit: the projection a leaf shares with its neighbor is formed once, never differently.
#[test]
fn the_fused_coulomb_and_exchange_terms_are_the_leaf_by_leaf_ones_bit_for_bit() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut seed = 20261208;
    let m = 7;
    let correction = sample(&ctx, m, &mut seed);
    let d = symmetric(&mut seed, m);
    let (mut j, mut k) = (symmetric(&mut seed, m), symmetric(&mut seed, m));
    let (mut j_by_leaf, mut k_by_leaf) = (j.clone(), k.clone());
    for (weight, factor) in correction.iter() {
        let charge = factor.trace_with(&d);
        factor.add_scaled(&mut j_by_leaf, charge * weight);
        factor.add_conjugate(&d, &mut k_by_leaf, weight);
    }
    correction.add_real_jk(&d, &mut j, &mut k);
    assert!(j
        .iter()
        .zip(j_by_leaf.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(k
        .iter()
        .zip(k_by_leaf.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn a_congruence_maps_a_shared_matrix_once_and_keeps_it_shared() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let m = 7;
    let mut seed = 5;
    let mut all = sample(&ctx, m, &mut seed);
    let mut part = all.dense_part(ctx.reserve(0).unwrap());
    assert_eq!(part.dense_shared_with(&all), part.len());
    let l = matrix(&mut seed, m, m);
    let before: Vec<DMatrix<f64>> = all.iter().map(|(_, f)| dense(f)).collect();
    PairCorrection::congruence(&mut [&mut all, &mut part], &l);
    for ((_, factor), original) in all.iter().zip(&before) {
        near(
            &dense(factor),
            &(l.transpose() * original * &l),
            "congruence",
        );
    }
    assert_eq!(part.dense_shared_with(&all), part.len());
    for ((_, mine), (_, theirs)) in part.dense().zip(all.dense()) {
        assert!(std::ptr::eq(mine, theirs));
    }
    // Each atom's frame was rotated once: the leaves of an atom still share it.
    let bytes_frames = 8 * 2 * m * 3;
    let bytes_cores = 8 * 6 * 9;
    assert_eq!(
        all.stored_bytes(),
        bytes_frames + bytes_cores + 8 * 2 * m * m
    );
}

#[test]
fn rotated_leaves_are_the_leaves_in_the_rotated_basis_and_rotate_each_frame_once() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let m = 8;
    let mut seed = 9;
    let pairs = sample(&ctx, m, &mut seed);
    let c = matrix(&mut seed, m, 6);
    let rotated = pairs.rotated(&c);
    assert_eq!(rotated.len(), pairs.len());
    let mut frames: Vec<*const DMatrix<f64>> = Vec::new();
    for ((w, leaf), (weight, original)) in rotated.iter().zip(pairs.iter()) {
        assert_eq!(*w, weight);
        near(
            &dense(leaf.view()),
            &(c.transpose() * dense(original) * &c),
            "rotated",
        );
        if let Leaf::Centered { frame, .. } = leaf {
            let pointer = Arc::as_ptr(frame);
            if !frames.contains(&pointer) {
                frames.push(pointer);
            }
        }
    }
    assert_eq!(frames.len(), 2);
}

#[test]
fn a_correction_with_a_centered_leaf_after_a_dense_one_is_refused() {
    let ctx = Context::new(Some(1), 1 << 20).unwrap();
    let mut seed = 3;
    let frame = Arc::new(matrix(&mut seed, 5, 2));
    let leaves = vec![
        (1., Leaf::dense(symmetric(&mut seed, 5))),
        (
            1.,
            Leaf::centered(frame.clone(), symmetric(&mut seed, 2)).unwrap(),
        ),
    ];
    assert!(PairCorrection::new(leaves, ctx.reserve(0).unwrap()).is_err());
    assert!(Leaf::centered(frame, symmetric(&mut seed, 3)).is_err());
}

#[test]
fn a_one_center_leaf_costs_its_core_and_a_share_of_its_frame_not_an_m_by_m_matrix() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let m = 200;
    let mut seed = 21;
    let pairs = sample(&ctx, m, &mut seed);
    // Two atoms' frames (m x 3), six 3 x 3 cores and the two dense matrices.
    assert_eq!(pairs.stored_bytes(), 8 * (2 * m * 3 + 6 * 9 + 2 * m * m));
    assert!(pairs.stored_bytes() * 10 < 8 * pairs.len() * m * m * 3);
}

#[test]
fn the_factored_operations_at_float32_are_the_float64_ones_to_the_float32_rounding() {
    use num_complex::Complex;
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let m = 9;
    let mut seed = 23;
    let pairs = sample(&ctx, m, &mut seed);
    let d = matrix(&mut seed, m, m);
    let d32 = d.map(|v| v as f32);
    let dz32 = d.map(|v| Complex::new(v as f32, 0.5 * v as f32));
    let dz = d.map(|v| C64::new(v as f32 as f64, 0.5 * v as f32 as f64));
    let eps = f64::from(f32::EPSILON);
    let (mut worst_trace, mut worst_add, mut worst_complex) = (0f64, 0f64, 0f64);
    for (_, factor) in pairs.iter() {
        // The oracle is the float64 operation on the float32 inputs widened exactly.
        let want = factor.trace_with(&d32.map(f64::from));
        let got = f64::from(factor.trace_with(&d32));
        worst_trace = worst_trace.max((want - got).abs() / (1. + want.abs()));
        let mut a64 = DMatrix::<f64>::zeros(m, m);
        let mut a32 = DMatrix::<f32>::zeros(m, m);
        factor.add_scaled(&mut a64, 0.75);
        factor.add_scaled(&mut a32, 0.75f32);
        worst_add = worst_add.max((&a64 - a32.map(f64::from)).amax() / (1. + a64.amax()));
        let want = factor.trace_with(&dz);
        let got = factor.trace_with(&dz32);
        worst_complex = worst_complex.max(
            (want - C64::new(f64::from(got.re), f64::from(got.im))).norm() / (1. + want.norm()),
        );
    }
    println!(
        "float32 leaf operations against float64: trace {worst_trace:.3e}, add_scaled \
         {worst_add:.3e}, complex trace {worst_complex:.3e} (float32 epsilon {eps:.3e})"
    );
    for (name, worst) in [
        ("trace", worst_trace),
        ("add_scaled", worst_add),
        ("complex", worst_complex),
    ] {
        assert!(worst < 64. * eps, "{name}: {worst:e}");
    }
}
