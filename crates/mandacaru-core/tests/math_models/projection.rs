use mandacaru_math::{
    projection::density_tile, projection::hermitian_density,
    projection::hermitian_density_tiles_accumulate,
    projection::hermitian_density_tiles_accumulate_range, projection::ComplexProjector,
    projection::ComplexProjectorWorkspace, projection::RealProjector, Context, C64,
};
use nalgebra::DMatrix;
use num_complex::Complex;

#[test]
fn parallel_projection_respects_thread_and_memory_limits_and_matches_a_direct_sum() {
    let (m, n) = (33, 8201);
    let samples: Vec<_> = (0..m * n).map(|i| (i as f64 * 0.031).sin()).collect();
    let field: Vec<_> = (0..n).map(|i| (i as f64 * 0.017).cos()).collect();
    let before = std::env::var("OMP_NUM_THREADS").ok();
    for (threads, budget) in [(1, 16 << 20), (4, 16 << 20), (4, 3 << 20)] {
        let ctx = Context::new(Some(threads), budget).unwrap();
        {
            let mut projector = RealProjector::new(&ctx, &samples, m, n).unwrap();
            let result = projector.project(&field).unwrap();
            for a in 0..m {
                for b in 0..m {
                    let expected = (0..n)
                        .map(|k| samples[a * n + k] * field[k] * samples[b * n + k])
                        .sum::<f64>();
                    assert!((result[a + b * m] - expected).abs() < 2e-11);
                }
            }
            assert!(ctx.workers_peak() <= threads);
            if threads == 4 && budget == 16 << 20 {
                assert!(ctx.workers_total() > 1);
            }
            assert!(ctx.memory_peak() <= budget);
        }
        assert_eq!(ctx.memory_used(), 0);
    }
    assert_eq!(std::env::var("OMP_NUM_THREADS").ok(), before);
}

#[test]
fn float32_projection_runs_in_float32_and_reports_its_difference_from_float64() {
    let (m, n) = (20, 5001);
    let wide: Vec<f64> = (0..m * n).map(|i| (i as f64 * 0.031).sin()).collect();
    let narrow: Vec<f32> = wide.iter().map(|v| *v as f32).collect();
    let rounded: Vec<f64> = narrow.iter().map(|v| f64::from(*v)).collect();
    let field: Vec<f64> = (0..n).map(|i| (i as f64 * 0.017).cos()).collect();
    let field32: Vec<f32> = field.iter().map(|v| *v as f32).collect();
    let ctx = Context::new(Some(1), 8 << 20).unwrap();
    {
        let mut reference = RealProjector::new(&ctx, &rounded, m, n).unwrap();
        let expected = reference.project(&field).unwrap().to_vec();
        let mut projector = RealProjector::new(&ctx, &narrow, m, n).unwrap();
        // The float32 projector reserves float32 storage: no float64 copy of anything.
        let result = projector.project(&field32).unwrap();
        let scale = expected.iter().fold(0f64, |s, v| s.max(v.abs()));
        let worst = result
            .iter()
            .zip(&expected)
            .map(|(g, e)| (f64::from(*g) - e).abs() / scale)
            .fold(0., f64::max);
        println!("float32 projection: worst relative difference from float64 {worst:e}");
        assert!(worst < 1e-3, "{worst:e}");
        let mut invalid = narrow.clone();
        invalid[7] = f32::NAN;
        assert!(RealProjector::new(&ctx, &invalid, m, n).is_err());
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The reusable workspace is the projector with the stack given per call: the same bits at float64,
/// a float32 matrix from a float32 stack, and its reservation is the bytes it reports.
#[test]
fn the_complex_projector_workspace_equals_the_projector_and_runs_in_float32() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    let (m, n) = (5, 2051);
    let samples: Vec<C64> = (0..m * n)
        .map(|i| C64::new((i as f64 * 0.031).sin(), (i as f64 * 0.071).cos()))
        .collect();
    let field: Vec<f64> = (0..n).map(|i| (i as f64 * 0.013).cos()).collect();
    {
        let mut projector = ComplexProjector::new(&context, &samples, m, n).unwrap();
        let expected = projector.project(&field).unwrap().to_vec();
        let before = context.memory_used();
        let mut workspace = ComplexProjectorWorkspace::<f64>::new(&context, m, n).unwrap();
        assert_eq!(
            context.memory_used() - before,
            ComplexProjectorWorkspace::<f64>::bytes(m, n).unwrap()
        );
        assert_eq!(
            workspace.project(&samples[..], &field).unwrap(),
            &expected[..],
            "the workspace gives the bits of the projector"
        );
    }
    assert_eq!(context.memory_used(), 0);
    let narrow: Vec<Complex<f32>> = samples
        .iter()
        .map(|c| Complex::new(c.re as f32, c.im as f32))
        .collect();
    let field32: Vec<f32> = field.iter().map(|v| *v as f32).collect();
    let rounded: Vec<C64> = narrow
        .iter()
        .map(|c| C64::new(f64::from(c.re), f64::from(c.im)))
        .collect();
    let expected = ComplexProjector::new(&context, &rounded, m, n)
        .unwrap()
        .project(&field)
        .unwrap()
        .to_vec();
    {
        let before = context.memory_used();
        let mut workspace = ComplexProjectorWorkspace::<f32>::new(&context, m, n).unwrap();
        assert_eq!(
            context.memory_used() - before,
            ComplexProjectorWorkspace::<f32>::bytes(m, n).unwrap()
        );
        let result = workspace.project(&narrow[..], &field32).unwrap();
        let scale = expected.iter().fold(0f64, |s, v| s.max(v.norm()));
        let worst = result
            .iter()
            .zip(&expected)
            .map(|(g, e)| (C64::new(f64::from(g.re), f64::from(g.im)) - e).norm() / scale)
            .fold(0., f64::max);
        println!("float32 workspace projection: worst relative difference from float64 {worst:e}");
        assert!(worst < 1e-4, "{worst:e}");
        assert!(workspace.project(&narrow[..], &field32[..n - 1]).is_err());
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn streamed_signed_quadrature_matches_direct_outer_products_across_partial_tiles() {
    use mandacaru_math::projection::PointAccumulator;
    let ctx = Context::new(Some(1), 1 << 20).unwrap();
    {
        let (m, p, n) = (7, 5, 4099);
        let mut accumulator = PointAccumulator::new(&ctx, m, p).unwrap();
        let mut expected = vec![0.; m * p];
        for k in 0..n {
            let left: Vec<_> = (0..m)
                .map(|i| {
                    if k % 11 == 0 {
                        0.
                    } else {
                        ((i + k) as f64 * 0.13).sin()
                    }
                })
                .collect();
            let right: Vec<_> = (0..p).map(|j| ((2 * j + k) as f64 * 0.07).cos()).collect();
            for i in 0..m {
                for j in 0..p {
                    expected[i + j * m] += left[i] * right[j];
                }
            }
            accumulator.push(&left, &right).unwrap();
        }
        let actual = accumulator.finish().unwrap();
        for (a, b) in actual.as_slice().iter().zip(expected) {
            assert!((a - b).abs() < 2e-12);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
    let small = Context::new(Some(1), 64).unwrap();
    assert!(PointAccumulator::<f64>::new(&small, 7, 5).is_err());
    assert_eq!(small.memory_used(), 0);
}

#[test]
fn complex_grid_projections_retain_coherence_and_match_direct_contractions() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    let (m, n) = (5, 2051);
    for complex_samples in [false, true] {
        let samples: Vec<_> = (0..m * n)
            .map(|i| {
                C64::new(
                    (i as f64 * 0.031).sin(),
                    if complex_samples {
                        (i as f64 * 0.071).cos()
                    } else {
                        0.
                    },
                )
            })
            .collect();
        let field: Vec<_> = (0..n).map(|i| (i as f64 * 0.013).cos()).collect();
        {
            let mut projector = ComplexProjector::new(&context, &samples, m, n).unwrap();
            let result = projector.project(&field).unwrap();
            for a in 0..m {
                for b in 0..m {
                    let expected = (0..n)
                        .map(|k| samples[a * n + k].conj() * field[k] * samples[b * n + k])
                        .sum::<C64>();
                    assert!((result[a + b * m] - expected).norm() < 2e-11);
                }
            }
            for complex_matrix in [false, true] {
                let matrix = DMatrix::from_fn(m, m, |a, b| {
                    C64::new(
                        ((a + b) as f64 * 0.23).cos(),
                        if complex_matrix {
                            (a as f64 - b as f64) * 0.07
                        } else {
                            0.
                        },
                    )
                });
                let density = hermitian_density(&context, &samples, &matrix, n).unwrap();
                for k in 0..n {
                    let expected = (0..m)
                        .flat_map(|a| (0..m).map(move |b| (a, b)))
                        .map(|(a, b)| {
                            samples[a * n + k] * matrix[(a, b)] * samples[b * n + k].conj()
                        })
                        .sum::<C64>();
                    assert!(expected.im.abs() < 1e-12);
                    assert!((density.as_slice()[k] - expected.re).abs() < 1e-12);
                }
            }
        }
        assert_eq!(context.memory_used(), 0);
    }
    let tiny = Context::new(Some(1), 16).unwrap();
    assert!(ComplexProjector::new(&tiny, &[C64::new(1., 0.); 4], 2, 2).is_err());
    assert_eq!(tiny.memory_used(), 0);
    let invalid = DMatrix::from_row_slice(
        2,
        2,
        &[
            C64::new(1., 0.),
            C64::new(0., 1.),
            C64::new(0., 1.),
            C64::new(1., 0.),
        ],
    );
    assert!(hermitian_density(&context, &[C64::new(1., 0.); 4], &invalid, 2).is_err());
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn tiled_local_projection_matches_direct_signed_quadrature_and_releases_its_budget() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    for (m, n) in [(2, 7), (17, 2051)] {
        let samples: Vec<_> = (0..m * n).map(|k| (k as f64 * 0.037).sin()).collect();
        let field: Vec<_> = (0..n).map(|k| (k as f64 * 0.071).cos()).collect();
        {
            let mut projector = RealProjector::new(&context, &samples, m, n).unwrap();
            for sign in [1., -1.] {
                let signed: Vec<_> = field.iter().map(|v| sign * v).collect();
                let result = projector.project(&signed).unwrap();
                for a in 0..m {
                    for b in 0..m {
                        let direct = (0..n)
                            .map(|k| samples[a * n + k] * signed[k] * samples[b * n + k])
                            .sum::<f64>();
                        assert!((result[a + b * m] - direct).abs() < 2e-12);
                    }
                }
            }
            assert!(projector.project(&[f64::NAN; 7]).is_err());
        }
        assert_eq!(context.memory_used(), 0);
    }
    let small = Context::new(Some(1), 64).unwrap();
    assert!(RealProjector::new(&small, &[0.; 64], 8, 8).is_err());
    assert_eq!(small.memory_used(), 0);
}

#[test]
fn the_real_projection_is_bitwise_the_same_on_every_thread_count_and_budget() {
    // 40 orbitals on 3 x 8192 + 5 points: four fixed groups of tiles. The budget of 3 MiB leaves
    // room for one worker only.
    let (m, n) = (40, 3 * 8192 + 5);
    let samples: Vec<_> = (0..m * n).map(|i| (i as f64 * 0.0137).sin()).collect();
    let field: Vec<_> = (0..n).map(|i| (i as f64 * 0.0071).cos()).collect();
    let mut reference: Option<Vec<f64>> = None;
    for (threads, budget) in [
        (1, 64 << 20),
        (2, 64 << 20),
        (3, 64 << 20),
        (4, 64 << 20),
        (4, 3 << 20),
    ] {
        let ctx = Context::new(Some(threads), budget).unwrap();
        let result = {
            let mut projector = RealProjector::new(&ctx, &samples, m, n).unwrap();
            projector.project(&field).unwrap().to_vec()
        };
        if threads == 4 && budget == 64 << 20 {
            assert!(
                ctx.workers_total() > 1,
                "the test must start several workers"
            );
        }
        match &reference {
            None => reference = Some(result),
            Some(first) => assert!(*first == result, "{threads} threads, {budget} bytes differ"),
        }
    }
}

#[test]
fn a_density_accumulated_by_ranges_of_whole_tiles_equals_the_whole_grid_bit_for_bit() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let (m, n) = (6, 3 * density_tile(10_000) + 17);
    let samples: Vec<C64> = (0..m * n)
        .map(|i| C64::new((i as f64 * 0.021).sin(), (i as f64 * 0.013).cos()))
        .collect();
    let mut d = DMatrix::from_fn(m, m, |i, j| {
        C64::new((i + 2 * j) as f64 * 0.1, (i as f64 - j as f64) * 0.05)
    });
    d = (&d + d.adjoint()) * C64::new(0.5, 0.);
    let mut whole = vec![0.25; n];
    hermitian_density_tiles_accumulate(&ctx, samples.as_slice(), &d, n, 0.75, &mut whole).unwrap();
    let tile = density_tile(n);
    for cuts in [
        vec![0, n],
        vec![0, tile, n],
        vec![0, 2 * tile, 3 * tile, n],
        vec![0, tile, 2 * tile, 3 * tile, n],
    ] {
        let mut split = vec![0.25; n];
        for w in cuts.windows(2) {
            hermitian_density_tiles_accumulate_range(
                &ctx,
                samples.as_slice(),
                &d,
                n,
                0.75,
                w[0],
                &mut split[w[0]..w[1]],
            )
            .unwrap();
        }
        assert!(split == whole, "cuts {cuts:?}");
    }
    // A range that does not start or end on a tile boundary is refused.
    let mut part = vec![0.; tile];
    assert!(hermitian_density_tiles_accumulate_range(
        &ctx,
        samples.as_slice(),
        &d,
        n,
        1.,
        1,
        &mut part
    )
    .is_err());
    let mut part = vec![0.; tile - 1];
    assert!(hermitian_density_tiles_accumulate_range(
        &ctx,
        samples.as_slice(),
        &d,
        n,
        1.,
        0,
        &mut part
    )
    .is_err());
}
