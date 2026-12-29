//! The response of the deterministic cluster frame to a geometry step (`frame::frame_response`,
//! `moment_gradient`) in float32 arithmetic, against float64 on the same molecule.
//!
//! The molecule is the linear hydrogen chain H3 as an unrestricted determinant (its empty natural
//! orbitals form one exactly degenerate cluster: a zero occupation, which no symmetry protects).
//! The frame is the identity (the orthonormal basis functions themselves, whose
//! lab-frame moments separate every cluster) and the antisymmetric generalized Fock matrix is a
//! fixed generic one, so the two precisions answer the same question; the answer is the three
//! pieces of the response (its antisymmetric matrix, its overlap matrix and the operators' own
//! motion, three per atom). Each is compared as the largest difference over the largest float64
//! value, in float32 epsilons, printed beside its bound.
use crate::paw_forces_support;

use mandacaru_math::Context;
use mandacaru_molecular::frame::frame_response;
use nalgebra::DMatrix;
use paw_forces_support::synthetic::{integrals, integrals_float32, options, solve, Method};

/// The bound of each piece, in float32 epsilons of the largest float64 value of it. Measured
/// 331 (antisymmetric), 339 (overlap) and 370 (explicit) epsilons: the response divides by the
/// separation of the cluster's operator values, which amplifies the rounding of the moments.
/// Earlier trees measured 1726-1834 (while the float32 molecule's integrals crossed float64
/// seams) and 99-116 (just after they went native), so the figure follows how the float32
/// integrals are summed; the bound leaves room for that.
const FRAME_ULPS: f64 = 8192.;

#[test]
fn the_float32_frame_response_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = [[0., 0., -1.8], [0., 0., 0.], [0., 0., 1.8]];
    let wide = integrals(&ctx, &positions, "lda");
    let narrow = integrals_float32(&ctx, &positions, "lda", 1);
    let state64 = solve(&wide, Method::Hf("uhf"), [2, 1]);
    let state32 = {
        let mut o = options();
        o.tolerance = 1e-6;
        narrow.mean_field("uhf", [2, 1], &o).unwrap()
    };
    assert!(state32.converged);
    let m = wide.m();
    let generic = |i: usize, j: usize| ((i * 7 + j * 3 + 1) as f64 * 0.37).sin();
    let a64 = DMatrix::<f64>::from_fn(m, m, |i, j| generic(i, j) - generic(j, i));
    let a32 = a64.map(|v| v as f32);
    let frame64 = frame_response(&wide, &state64, &DMatrix::identity(m, m), &a64)
        .unwrap()
        .expect("the degenerate empty orbitals of the chain have a frame response");
    let frame32 = frame_response(&narrow, &state32, &DMatrix::identity(m, m), &a32)
        .unwrap()
        .expect("the same clusters at float32");
    let pieces = [
        (
            "antisymmetric",
            frame64.antisymmetric.as_slice().to_vec(),
            frame32
                .antisymmetric
                .iter()
                .map(|v| f64::from(*v))
                .collect::<Vec<_>>(),
        ),
        (
            "overlap",
            frame64.overlap.as_slice().to_vec(),
            frame32.overlap.iter().map(|v| f64::from(*v)).collect(),
        ),
        (
            "explicit",
            frame64.explicit.molecule().unwrap().to_vec(),
            frame32
                .explicit
                .molecule()
                .unwrap()
                .iter()
                .map(|v| f64::from(*v))
                .collect(),
        ),
    ];
    for (name, wide, narrow) in pieces {
        assert_eq!(wide.len(), narrow.len(), "{name}");
        let scale = wide.iter().fold(0f64, |s, v| s.max(v.abs()));
        let worst = wide
            .iter()
            .zip(&narrow)
            .fold(0f64, |d, (x, y)| d.max((x - y).abs()));
        let limit = FRAME_ULPS * f64::from(f32::EPSILON) * scale;
        println!(
            "float32 against float64 frame response {name}: {worst:.3e} over {scale:.3e} ({:.1} \
             epsilons), bound {limit:.3e} ({FRAME_ULPS} epsilons)",
            worst / (f64::from(f32::EPSILON) * scale)
        );
        assert!(scale > 0., "{name} vanishes: the case tests nothing");
        assert!(worst <= limit, "{name}: {worst:e} > {limit:e}");
    }
}
