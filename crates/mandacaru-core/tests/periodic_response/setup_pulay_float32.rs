//! The derivative samples and projections of the periodic setup (`setup::pulay::block_samples`,
//! `setup::strain_samples::weighted_derivatives`, `setup::pulay::projection_gradient`) run in the
//! scalar of the call. A float32 call forms the Bloch sums, their slopes, the strain tangent and
//! the projections of a function's motion in float32 (the shell kernels and the quadrature of the
//! projectors, from the dataset's tables and the sphere rule rounded once), and returns float32
//! numbers. It is the float64 call to float32 accuracy, and it is not the float64 call rounded to
//! float32: a result formed in float64 and rounded would equal that rounding in every entry, one
//! formed in float32 differs from it in a good share of them (the second assertion of `agree`).
//! Needs `MANDACARU_PAW_PATH`.
use crate::setup_gradients_support::context;
use crate::setup_pulay_support::*;
use mandacaru_periodic::setup::pulay::{block_samples, projection_gradient};
use mandacaru_periodic::setup::shells::{DenseRows, Sampling};
use mandacaru_periodic::setup::strain_samples::weighted_derivatives;
use num_complex::Complex;

/// The largest entry of `wide` and the largest distance of `narrow` from it.
fn gap_of(narrow: &[Complex<f32>], wide: &[Complex<f64>]) -> (f64, f64) {
    let scale = wide.iter().fold(0f64, |m, v| m.max(v.norm()));
    let miss = narrow.iter().zip(wide).fold(0f64, |m, (n, w)| {
        m.max((Complex::new(f64::from(n.re), f64::from(n.im)) - w).norm())
    });
    (miss, scale)
}

fn agree(narrow: &[Complex<f32>], wide: &[Complex<f64>], what: &str) {
    let (miss, scale) = gap_of(narrow, wide);
    assert!(scale > 1e-3, "{what}: a vanishing table");
    assert!(
        miss < 5e-4 * scale,
        "{what}: float32 misses float64 by {miss:e} of {scale:e}"
    );
    let differing = narrow
        .iter()
        .zip(wide)
        .filter(|(n, w)| n.re != w.re as f32 || n.im != w.im as f32)
        .count();
    assert!(
        differing * 10 > narrow.len(),
        "{what}: only {differing} of {} entries differ from the float64 table rounded to float32: \
         the arithmetic ran in float64",
        narrow.len()
    );
}

#[test]
fn the_float32_block_samples_are_the_float64_ones_to_float32_accuracy() {
    let ctx = context();
    let fx = Fixture::new(&ctx, "si");
    let mesh = fx.mesh(&ctx);
    let range = 0..mesh.len().min(1500);
    let (wide, wide_slopes) =
        block_samples::<f64>(&ctx, &fx.shells, &fx.lattice, &mesh, KPOINT, &range, true).unwrap();
    let (narrow, narrow_slopes) =
        block_samples::<f32>(&ctx, &fx.shells, &fx.lattice, &mesh, KPOINT, &range, true).unwrap();
    agree(narrow.as_slice(), wide.as_slice(), "values");
    for axis in 0..3 {
        agree(
            narrow_slopes[axis].as_slice(),
            wide_slopes[axis].as_slice(),
            &format!("slope {axis}"),
        );
    }
}

#[test]
fn the_float32_strain_tangent_is_the_float64_one_to_float32_accuracy() {
    let ctx = context();
    let fx = Fixture::new(&ctx, "si");
    let mesh = fx.mesh(&ctx);
    let (m, n) = (fx.functions(), mesh.len());
    let sampling = Sampling {
        lattice: &fx.lattice,
        region: mesh.region(),
        kpoints: &[KPOINT],
    };
    let mut wide = vec![Complex::<f64>::default(); m * n];
    let mut narrow = vec![Complex::<f32>::default(); m * n];
    weighted_derivatives::<f64>(
        &ctx,
        &fx.shells,
        &sampling,
        mesh.points(),
        0,
        2,
        &mut DenseRows::new(&mut wide, m, n),
    )
    .unwrap();
    weighted_derivatives::<f32>(
        &ctx,
        &fx.shells,
        &sampling,
        mesh.points(),
        0,
        2,
        &mut DenseRows::new(&mut narrow, m, n),
    )
    .unwrap();
    agree(&narrow, &wide, "strain tangent (0, 2)");
}

#[test]
fn the_float32_projection_gradient_is_the_float64_one_to_float32_accuracy() {
    let ctx = context();
    let fx = Fixture::new(&ctx, "si");
    let wide =
        projection_gradient::<f64>(&ctx, &fx.shells, &fx.lattice, KPOINT, &fx.projectors).unwrap();
    let narrow =
        projection_gradient::<f32>(&ctx, &fx.shells, &fx.lattice, KPOINT, &fx.projectors).unwrap();
    for axis in 0..3 {
        agree(
            narrow[axis].as_slice(),
            wide[axis].as_slice(),
            &format!("projection gradient {axis}"),
        );
    }
}
