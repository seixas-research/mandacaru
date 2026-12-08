//! The float32 matrix products and projectors agree with the float64 ones to float32 accuracy,
//! and a float32 product is the same number whatever the thread count.
use mandacaru_math::{
    gemm::{
        complex_gram, complex_gram_f32, complex_product, multiply, multiply_f32,
        multiply_transposed, real_product, MatrixMut, MatrixRef,
    },
    projection::{
        ComplexProjector, ComplexProjectorF32, PointAccumulatorF32, RealProjector, RealProjectorF32,
    },
    Context, C64,
};
use nalgebra::DMatrix;
use num_complex::Complex32;

fn sample(i: usize, salt: f64) -> f64 {
    ((i as f64) * 0.137 + salt).sin()
}

#[test]
fn float32_product_matches_float64_for_plain_transposed_and_split_products() {
    // 130 columns and 300 rows pass `SPLIT_FLOPS`: the column blocks and the row blocks run.
    for (m, k, n) in [(7, 13, 5), (300, 90, 12), (80, 400, 130)] {
        let a64: Vec<f64> = (0..m * k).map(|i| sample(i, 0.1)).collect();
        let b64: Vec<f64> = (0..k * n).map(|i| sample(i, 0.7)).collect();
        let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
        let ctx = Context::new(Some(2), 1 << 28).unwrap();
        let mut expected = vec![0.; m * n];
        multiply(
            MatrixRef {
                values: &a64,
                rows: m,
                columns: k,
                leading: m,
            },
            MatrixRef {
                values: &b64,
                rows: k,
                columns: n,
                leading: k,
            },
            MatrixMut {
                values: &mut expected,
                rows: m,
                columns: n,
                leading: m,
            },
            1.,
            0.,
        )
        .unwrap();
        let mut plain = vec![0f32; m * n];
        multiply_f32(
            &ctx,
            false,
            MatrixRef {
                values: &a32,
                rows: m,
                columns: k,
                leading: m,
            },
            MatrixRef {
                values: &b32,
                rows: k,
                columns: n,
                leading: k,
            },
            MatrixMut {
                values: &mut plain,
                rows: m,
                columns: n,
                leading: m,
            },
            1.,
            0.,
        )
        .unwrap();
        // The same product with `A` stored transposed (`k x m`).
        let at32: Vec<f32> = (0..k * m).map(|i| a32[(i / k) + (i % k) * m]).collect();
        let mut transposed = vec![0f32; m * n];
        multiply_transposed(
            MatrixRef {
                values: &at32,
                rows: k,
                columns: m,
                leading: k,
            },
            MatrixRef {
                values: &b32,
                rows: k,
                columns: n,
                leading: k,
            },
            MatrixMut {
                values: &mut transposed,
                rows: m,
                columns: n,
                leading: m,
            },
            1.,
            0.,
        )
        .unwrap();
        let scale = expected.iter().fold(0f64, |s, v| s.max(v.abs()));
        for ((plain, transposed), expected) in plain.iter().zip(&transposed).zip(&expected) {
            assert!((f64::from(*plain) - expected).abs() < 2e-6 * scale.max(1.));
            assert!((f64::from(*transposed) - expected).abs() < 2e-6 * scale.max(1.));
        }
    }
}

#[test]
fn float32_gram_and_products_match_float64() {
    let (rows, columns) = (5000, 6);
    let values: Vec<C64> = (0..rows * columns)
        .map(|i| C64::new(sample(i, 0.3), sample(i, 1.9)))
        .collect();
    let narrow: Vec<Complex32> = values
        .iter()
        .map(|v| Complex32::new(v.re as f32, v.im as f32))
        .collect();
    let ctx = Context::new(Some(2), 1 << 28).unwrap();
    let gram = complex_gram_f32(&ctx, &narrow, rows, columns, 0.25).unwrap();
    let reference = complex_gram(&values, rows, columns, 0.25).unwrap();
    for i in 0..columns {
        assert_eq!(gram[(i, i)].im, 0.);
        for j in 0..columns {
            let (g, r) = (gram[(i, j)], reference[(i, j)]);
            assert!((f64::from(g.re) - r.re).abs() < 1e-3 && (f64::from(g.im) - r.im).abs() < 1e-3);
            assert_eq!(gram[(j, i)], g.conj());
        }
    }
    assert!(complex_gram_f32(&ctx, &narrow, rows, columns, f32::NAN).is_err());

    let a = DMatrix::from_fn(9, 7, |i, j| {
        C64::new(sample(i + 9 * j, 0.2), sample(i + 9 * j, 2.2))
    });
    let b = DMatrix::from_fn(9, 4, |i, j| {
        C64::new(sample(i + 9 * j, 3.2), sample(i + 9 * j, 4.2))
    });
    let a32 = a.map(|v| Complex32::new(v.re as f32, v.im as f32));
    let b32 = b.map(|v| Complex32::new(v.re as f32, v.im as f32));
    let expected = complex_product(a.view((0, 0), (9, 7)), true, b.view((0, 0), (9, 4))).unwrap();
    let got = complex_product(a32.view((0, 0), (9, 7)), true, b32.view((0, 0), (9, 4))).unwrap();
    for (g, e) in got.iter().zip(expected.iter()) {
        assert!((f64::from(g.re) - e.re).abs() < 1e-5 && (f64::from(g.im) - e.im).abs() < 1e-5);
    }

    let x = DMatrix::from_fn(6, 5, |i, j| sample(i + 6 * j, 0.5));
    let y = DMatrix::from_fn(5, 3, |i, j| sample(i + 5 * j, 1.5));
    let product32 = real_product(&x.map(|v| v as f32), &y.map(|v| v as f32));
    let product64 = real_product(&x, &y);
    for (g, e) in product32.iter().zip(product64.iter()) {
        assert!((f64::from(*g) - e).abs() < 1e-5);
    }
}

#[test]
fn float32_projectors_match_float64_and_ignore_the_thread_count() {
    let (m, n) = (33, 8201);
    let samples64: Vec<f64> = (0..m * n).map(|i| sample(i, 0.0)).collect();
    let field64: Vec<f64> = (0..n).map(|i| sample(i, 4.0)).collect();
    let samples: Vec<f32> = samples64.iter().map(|&v| v as f32).collect();
    let field: Vec<f32> = field64.iter().map(|&v| v as f32).collect();
    let mut results = Vec::new();
    for threads in [1, 4] {
        let ctx = Context::new(Some(threads), 64 << 20).unwrap();
        let mut projector = RealProjectorF32::new(&ctx, &samples, m, n).unwrap();
        results.push(projector.project(&field).unwrap().to_vec());
    }
    assert_eq!(results[0], results[1]);
    let ctx = Context::new(Some(2), 64 << 20).unwrap();
    let mut reference = RealProjector::new(&ctx, &samples64, m, n).unwrap();
    let expected = reference.project(&field64).unwrap();
    for (g, e) in results[0].iter().zip(expected) {
        assert!((f64::from(*g) - e).abs() < 1e-2, "{g} against {e}");
    }

    let (orbitals, points) = (5, 3000);
    let complex64: Vec<C64> = (0..orbitals * points)
        .map(|i| C64::new(sample(i, 0.4), sample(i, 2.4)))
        .collect();
    let complex32: Vec<Complex32> = complex64
        .iter()
        .map(|v| Complex32::new(v.re as f32, v.im as f32))
        .collect();
    let field64: Vec<f64> = (0..points).map(|i| sample(i, 6.0)).collect();
    let field32: Vec<f32> = field64.iter().map(|&v| v as f32).collect();
    let mut projector = ComplexProjectorF32::new(&ctx, &complex32, orbitals, points).unwrap();
    let got = projector.project(&field32).unwrap().to_vec();
    let mut reference = ComplexProjector::new(&ctx, &complex64, orbitals, points).unwrap();
    for (g, e) in got.iter().zip(reference.project(&field64).unwrap()) {
        assert!((f64::from(g.re) - e.re).abs() < 1e-2 && (f64::from(g.im) - e.im).abs() < 1e-2);
    }

    let mut accumulator = PointAccumulatorF32::new(&ctx, 3, 2).unwrap();
    for k in 0..5000 {
        let left = [
            sample(k, 0.1) as f32,
            sample(k, 0.2) as f32,
            sample(k, 0.3) as f32,
        ];
        let right = [sample(k, 0.4) as f32, sample(k, 0.5) as f32];
        accumulator.push(&left, &right).unwrap();
    }
    let matrix = accumulator.finish().unwrap();
    let expected: f64 = (0..5000)
        .map(|k| f64::from(sample(k, 0.2) as f32) * f64::from(sample(k, 0.5) as f32))
        .sum();
    assert!((f64::from(matrix.as_slice()[1 + 3]) - expected).abs() < 1e-2);
}

#[test]
fn float32_hermitian_density_matches_float64_and_splits_by_tiles() {
    use mandacaru_math::projection::{
        density_tile, hermitian_density_tiles, hermitian_density_tiles_accumulate_range,
    };
    use mandacaru_math::storage::{ComplexSamples, Precision};
    let (m, points) = (6, 5000);
    let wide: Vec<C64> = (0..m * points)
        .map(|i| C64::new(sample(i, 0.2), sample(i, 1.9)))
        .collect();
    let narrow: Vec<Complex32> = wide
        .iter()
        .map(|v| Complex32::new(v.re as f32, v.im as f32))
        .collect();
    let seed = DMatrix::<C64>::from_fn(m, m, |i, j| {
        C64::new(sample(i * m + j, 0.4), sample(i + 3 * j, 1.1))
    });
    let hermitian64 = (&seed + seed.adjoint()) * C64::new(0.5, 0.);
    let hermitian32 = hermitian64.map(|v| Complex32::new(v.re as f32, v.im as f32));
    let ctx = Context::new(Some(2), 1 << 28).unwrap();
    let expected = hermitian_density_tiles(&ctx, wide.as_slice(), &hermitian64, points).unwrap();
    let stack = ComplexSamples::copy_float32(&ctx, &narrow, Precision::Float32, false).unwrap();
    let mut whole = vec![0f32; points];
    hermitian_density_tiles_accumulate_range(
        &ctx,
        &stack,
        &hermitian32,
        points,
        1.,
        0,
        &mut whole,
    )
    .unwrap();
    for (a, b) in whole.iter().zip(expected.as_slice()) {
        assert!((f64::from(*a) - b).abs() < 2e-5 * (1. + b.abs()), "{a} {b}");
    }
    // Two ranges of whole tiles give the very bits of the one call.
    let tile = density_tile(points);
    let mut split = vec![0f32; points];
    let (head, tail) = split.split_at_mut(tile);
    hermitian_density_tiles_accumulate_range(&ctx, &stack, &hermitian32, points, 1., 0, head)
        .unwrap();
    hermitian_density_tiles_accumulate_range(
        &ctx,
        &stack,
        &hermitian32,
        points,
        1.,
        tile,
        tail,
    )
    .unwrap();
    assert_eq!(split, whole);
    // A float64 stack is refused by a float32 calculation, never narrowed on read.
    let wide_stack = ComplexSamples::copy(&ctx, &wide, Precision::Float64).unwrap();
    let mut refused = vec![0f32; points];
    assert!(hermitian_density_tiles_accumulate_range(
        &ctx,
        &wide_stack,
        &hermitian32,
        points,
        1.,
        0,
        &mut refused
    )
    .is_err());
}

#[test]
fn float32_sample_blocks_copy_the_stack_without_widening() {
    use mandacaru_math::storage::{Precision, RealSamples, SampleBlocksF32};
    let (rows, points) = (3, 2500);
    let values: Vec<f64> = (0..rows * points).map(|i| sample(i, 0.3)).collect();
    let ctx = Context::new(Some(1), 1 << 26).unwrap();
    let stack = RealSamples::from_slice(&ctx, Precision::Float32, &values).unwrap();
    let mut blocks = SampleBlocksF32::new(&ctx, &stack, rows, points).unwrap();
    let mut start = 0;
    while start < points {
        let count = blocks.load(start).unwrap();
        for row in 0..rows {
            for j in 0..count {
                assert_eq!(blocks.row(row)[j], values[row * points + start + j] as f32);
            }
        }
        start += count;
    }
    let wide = RealSamples::from_slice(&ctx, Precision::Float64, &values).unwrap();
    assert!(SampleBlocksF32::new(&ctx, &wide, rows, points).is_err());
}
