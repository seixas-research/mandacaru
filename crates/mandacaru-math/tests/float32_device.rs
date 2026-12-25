//! The float32 kernels of large shapes on the device against the host's float32 kernels, and the
//! timings the crossover constants come from. Each test returns early on a machine without a
//! Metal device.
use mandacaru_math::fft::{Fft3, Poisson};
use mandacaru_math::gemm::{multiply, multiply_in, MatrixMut, MatrixRef};
use mandacaru_math::gpu::{GemmJob, GemmOperand, GemmResult, Shared, Source, Target};
use mandacaru_math::{Context, SpatialGrid};
use num_complex::Complex32;
use std::time::Instant;

fn draw(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) / (1u64 << 23) as f32 - 1.
        })
        .collect()
}

/// The edge of the smallest square product whose `2 n^3` operations reach the device's
/// break-even, a multiple of eight.
fn square_at_break_even() -> usize {
    let mut n = ((mandacaru_math::DEVICE_PRODUCT_FLOPS as f64 / 2.)
        .cbrt()
        .ceil() as usize)
        .next_multiple_of(8);
    while 2 * n * n * n < mandacaru_math::DEVICE_PRODUCT_FLOPS {
        n += 8;
    }
    n
}

/// The edge of the smallest cubic box the device transforms.
fn box_at_break_even() -> usize {
    ((mandacaru_math::TRANSFORM_POINTS as f64).cbrt().ceil() as usize).next_multiple_of(2)
}

fn context(device: bool) -> Context {
    let ctx = Context::new(Some(4), 1 << 30).unwrap();
    if device {
        ctx
    } else {
        ctx.without_device()
    }
}

#[test]
fn a_product_above_the_crossover_runs_on_the_device_and_agrees_with_the_host() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    let off = context(false);
    // The smallest square product at the device's break-even (a multiple of 8).
    let n = square_at_break_even();
    let a = draw(n * n, 1);
    let b = draw(n * n, 2);
    let run = |ctx: &Context| {
        let mut c = vec![0f32; n * n];
        multiply_in(
            ctx,
            false,
            MatrixRef {
                values: &a,
                rows: n,
                columns: n,
                leading: n,
            },
            MatrixRef {
                values: &b,
                rows: n,
                columns: n,
                leading: n,
            },
            MatrixMut {
                values: &mut c,
                rows: n,
                columns: n,
                leading: n,
            },
            1.,
            0.,
        )
        .unwrap();
        c
    };
    let (device, host) = (run(&on), run(&off));
    assert!(
        on.device_report().starts_with("GPU (") && on.device_report().contains("1 matrix products"),
        "{}",
        on.device_report()
    );
    assert!(
        off.device_report().starts_with("CPU ("),
        "{}",
        off.device_report()
    );
    let scale = host.iter().fold(0f32, |s, v| s.max(v.abs()));
    assert!(scale > 0. && scale.is_finite() && device.iter().all(|v| v.is_finite()));
    let worst = device
        .iter()
        .zip(&host)
        .map(|(d, h)| (d - h).abs() / scale)
        .fold(0., f32::max);
    let differing = device.iter().zip(&host).filter(|(d, h)| d != h).count();
    // The same entries against the sum formed in float64: each route must be within float32
    // rounding of it, so a route that copied the other's bits would be seen.
    let exact_error = |values: &[f32]| {
        (0..n * n)
            .step_by(997)
            .map(|k| {
                let (i, j) = (k % n, k / n);
                let exact: f64 = (0..n)
                    .map(|l| f64::from(a[i + n * l]) * f64::from(b[l + n * j]))
                    .sum();
                (f64::from(values[k]) - exact).abs() / f64::from(scale)
            })
            .fold(0., f64::max)
    };
    println!(
        "product {n}: device against host float32, worst relative difference {worst:e}, \
         {differing} entries differ; against the float64 sum: device {:e}, host {:e}",
        exact_error(&device),
        exact_error(&host)
    );
    assert!(worst < 1e-4, "{worst:e}");
    assert!(exact_error(&device) < 1e-4);
    assert_eq!(device, run(&on), "a repeat on the device is bit-identical");
}

#[test]
fn a_transform_above_the_crossover_runs_on_the_device_and_agrees_with_the_host() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    let off = context(false);
    let edge = box_at_break_even();
    let shape = [edge, edge, edge];
    let input: Vec<Complex32> = draw(2 * edge * edge * edge, 3)
        .chunks(2)
        .map(|v| Complex32::new(v[0], v[1]))
        .collect();
    let run = |ctx: &Context, inverse: bool| {
        let mut values = input.clone();
        Fft3::<f32>::new(ctx, shape)
            .unwrap()
            .transform(&mut values, inverse)
            .unwrap();
        values
    };
    for inverse in [false, true] {
        let (device, host) = (run(&on, inverse), run(&off, inverse));
        let scale = host.iter().fold(0f32, |s, v| s.max(v.norm()));
        let worst = device
            .iter()
            .zip(&host)
            .map(|(d, h)| (d - h).norm() / scale)
            .fold(0., f32::max);
        println!("transform {shape:?} inverse {inverse}: worst relative difference {worst:e}");
        assert!(worst < 1e-4, "{worst:e}");
    }
    assert!(
        on.device_report().contains("2 transforms"),
        "{}",
        on.device_report()
    );
}

/// The device holds nothing between calls and a solve whose workspace and kernel are page-aligned
/// stages one buffer, its output: the budget's peak is the solver at rest plus one staging buffer
/// of the box, whatever the pool of an earlier call would have kept, and everything is released
/// with the solver.
#[test]
fn a_float32_poisson_solve_on_the_device_stages_only_its_output() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    let off = context(false);
    // An isolated box doubles each edge: half of the transform's break-even edge, rounded up.
    let edge = box_at_break_even().div_ceil(2) + 1;
    let grid = SpatialGrid::new(
        [edge, edge, edge],
        [0.; 3],
        [0.4, 0., 0., 0., 0.4, 0., 0., 0., 0.4],
        false,
    )
    .unwrap();
    let density: Vec<Complex32> = draw(edge * edge * edge, 5)
        .iter()
        .map(|&v| Complex32::new(v * v, 0.))
        .collect();
    let run = |ctx: &Context| {
        let mut out = vec![Complex32::default(); density.len()];
        let (resting, padded) = {
            let mut solver = Poisson::<f32>::isolated(ctx, &grid).unwrap();
            let resting = ctx.memory_used();
            solver.solve_into(&density, &mut out).unwrap();
            assert_eq!(
                ctx.memory_used(),
                resting,
                "a solve releases what it staged"
            );
            (resting, solver.padded())
        };
        assert_eq!(ctx.memory_used(), 0, "the solver releases its arrays");
        (resting, padded, out)
    };
    let (resting_off, _, host) = run(&off);
    let (resting_on, padded, device) = run(&on);
    assert!(
        on.device_report().contains("1 Poisson solves"),
        "{}",
        on.device_report()
    );
    let points = padded.iter().product::<usize>();
    assert!(
        points >= mandacaru_math::TRANSFORM_POINTS,
        "the box is above the crossover: {padded:?}"
    );
    let output = mandacaru_math::gpu::staging_bytes(points * 8);
    assert_eq!(
        off.memory_peak(),
        resting_off,
        "the host solve stages nothing"
    );
    assert!(
        on.memory_peak() <= resting_on + output,
        "peak {} against {resting_on} at rest plus one output buffer of {output}",
        on.memory_peak()
    );
    let scale = host.iter().fold(0f32, |s, v| s.max(v.norm()));
    let worst = device
        .iter()
        .zip(&host)
        .map(|(d, h)| (d - h).norm() / scale)
        .fold(0., f32::max);
    assert!(worst < 1e-5, "{worst:e}");
}

/// A product above the break-even whose leading dimension is not a multiple of four is repacked
/// for the device, not sent to the host: it runs there, agrees with the host, and the run log
/// counts it as a device product.
#[test]
fn a_product_with_an_odd_leading_dimension_is_repacked_for_the_device() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    let off = context(false);
    let n = square_at_break_even() + 1;
    assert_ne!(n % 4, 0);
    let a = draw(n * n, 11);
    let b = draw(n * n, 12);
    let run = |ctx: &Context| {
        let mut c = vec![0.5f32; n * n];
        multiply_in(
            ctx,
            false,
            MatrixRef {
                values: &a,
                rows: n,
                columns: n,
                leading: n,
            },
            MatrixRef {
                values: &b,
                rows: n,
                columns: n,
                leading: n,
            },
            MatrixMut {
                values: &mut c,
                rows: n,
                columns: n,
                leading: n,
            },
            1.,
            1.,
        )
        .unwrap();
        c
    };
    let (device, host) = (run(&on), run(&off));
    assert!(
        on.device_report().contains("1 matrix products"),
        "{}",
        on.device_report()
    );
    let scale = host.iter().fold(0f32, |s, v| s.max(v.abs()));
    let worst = device
        .iter()
        .zip(&host)
        .map(|(d, h)| (d - h).abs() / scale)
        .fold(0., f32::max);
    println!("odd product {n} with beta = 1: worst relative difference {worst:e}");
    assert!(worst < 1e-4, "{worst:e}");
}

/// The four real products of a float32 Gram tile above the break-even are one device submission
/// (four device products in the count), and the Gram matrix agrees with the host's.
#[test]
fn a_gram_tile_above_the_crossover_is_four_products_in_one_submission() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    let off = context(false);
    let rows = 4096usize;
    let n = (((mandacaru_math::DEVICE_GRAM_FLOPS as f64) / (8. * rows as f64))
        .sqrt()
        .ceil() as usize)
        .next_multiple_of(8);
    let values: Vec<Complex32> = draw(2 * rows * n, 21)
        .chunks(2)
        .map(|v| Complex32::new(v[0], v[1]))
        .collect();
    let gram = |ctx: &Context| {
        mandacaru_math::gemm::complex_gram_in(ctx, &values, rows, n, 1. / rows as f32).unwrap()
    };
    let (device, host) = (gram(&on), gram(&off));
    assert!(
        on.device_report().contains("4 matrix products"),
        "{}",
        on.device_report()
    );
    let scale = host.iter().fold(0f32, |s, v| s.max(v.norm()));
    let worst = device
        .iter()
        .zip(host.iter())
        .map(|(d, h)| (d - h).norm() / scale)
        .fold(0., f32::max);
    println!("gram {rows} x {n}: worst relative difference {worst:e}");
    assert!(worst < 1e-4, "{worst:e}");
    for i in 0..n {
        assert_eq!(device[(i, i)].im, 0.);
    }
    // Hermitian to the bit: the lower triangle is the conjugate of the upper.
    assert!((0..n).all(|i| (0..i).all(|j| device[(i, j)] == device[(j, i)].conj())));
}

/// A kernel below the break-even runs on the host and the run log counts it there.
#[test]
fn work_below_the_break_even_is_counted_on_the_host() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    if mandacaru_math::DEVICE_PRODUCT_FLOPS > 2 * 64 * 64 * 64 {
        let n = 64;
        let a = draw(n * n, 31);
        let b = draw(n * n, 32);
        let mut c = vec![0f32; n * n];
        multiply_in(
            &on,
            false,
            MatrixRef {
                values: &a,
                rows: n,
                columns: n,
                leading: n,
            },
            MatrixRef {
                values: &b,
                rows: n,
                columns: n,
                leading: n,
            },
            MatrixMut {
                values: &mut c,
                rows: n,
                columns: n,
                leading: n,
            },
            1.,
            0.,
        )
        .unwrap();
        let report = on.device_report();
        println!("{report}");
        assert!(report.starts_with("CPU (GPU available:"), "{report}");
        assert!(
            report.contains("below the device's break-even: 1 matrix products"),
            "{report}"
        );
        assert!(
            report.contains("above it but not taken by the device: 0 matrix products"),
            "{report}"
        );
    } else {
        // On CUDA, grids smaller than 128^3 stay on CPU and are counted there.
        let shape = [32usize, 32, 32];
        let mut fft = Fft3::<f32>::new(&on, shape).unwrap();
        let mut data = vec![Complex32::new(1.0, 0.0); 32 * 32 * 32];
        fft.transform(&mut data, false).unwrap();
        let report = on.device_report();
        println!("{report}");
        assert!(report.starts_with("CPU (GPU available:"), "{report}");
        assert!(
            report.contains("below the device's break-even: 0 matrix products, 1 transforms"),
            "{report}"
        );
    }
}

/// A product above the break-even whose staging the budget cannot hold, an odd leading dimension
/// included, is the host's: the same result as a context with no device, and the run log counts
/// it as work the device could not take.
#[test]
fn a_product_the_budget_cannot_stage_runs_on_the_host_and_is_counted() {
    if context(true).device().is_none() {
        return;
    }
    for n in [square_at_break_even(), square_at_break_even() + 1] {
        let (a, b) = (draw(n * n, 21), draw(n * n, 22));
        // Two matrices of float32: the device stages three, so the staging has no room.
        let budget = 2 * 4 * n * n;
        let tight = Context::new(Some(4), budget).unwrap();
        let off = context(false);
        let run = |ctx: &Context| {
            let mut c = vec![0.5f32; n * n];
            multiply_in(
                ctx,
                false,
                MatrixRef {
                    values: &a,
                    rows: n,
                    columns: n,
                    leading: n,
                },
                MatrixRef {
                    values: &b,
                    rows: n,
                    columns: n,
                    leading: n,
                },
                MatrixMut {
                    values: &mut c,
                    rows: n,
                    columns: n,
                    leading: n,
                },
                1.,
                1.,
            )
            .unwrap();
            c
        };
        let (got, host) = (run(&tight), run(&off));
        assert!(got == host, "the host ran the product, n = {n}");
        let report = tight.device_report();
        assert!(
            report.starts_with("CPU (GPU available:") && report.contains(": 0 matrix products"),
            "{report}"
        );
        assert!(
            report.contains("above it but not taken by the device: 1 matrix products"),
            "{report}"
        );
    }
}

/// Wall seconds of `work`, the best of `repeats`.
fn best(repeats: usize, mut work: impl FnMut()) -> f64 {
    (0..repeats)
        .map(|_| {
            let start = Instant::now();
            work();
            start.elapsed().as_secs_f64()
        })
        .fold(f64::MAX, f64::min)
}

#[test]
fn crossover_timings_of_products_and_transforms() {
    let ctx = context(true);
    let Some(device) = ctx.device() else { return };
    println!("device {}", device.name());
    for n in [128usize, 512, 1024, 1536, 2048, 3072, 4096] {
        let a = draw(n * n, 1);
        let b = draw(n * n, 2);
        let mut c = vec![0f32; n * n];
        let host = best(3, || {
            multiply(
                MatrixRef {
                    values: &a,
                    rows: n,
                    columns: n,
                    leading: n,
                },
                MatrixRef {
                    values: &b,
                    rows: n,
                    columns: n,
                    leading: n,
                },
                MatrixMut {
                    values: &mut c,
                    rows: n,
                    columns: n,
                    leading: n,
                },
                1.,
                0.,
            )
            .unwrap();
        });
        let mut gpu = vec![0f32; n * n];
        let on_device = best(3, || {
            let mut jobs = [GemmJob {
                a: GemmOperand {
                    source: Source::Host(&a),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                transpose_a: false,
                b: GemmOperand {
                    source: Source::Host(&b),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                c: GemmResult {
                    target: Target::Host(&mut gpu),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                alpha: 1.,
                beta: 0.,
            }];
            device.gemm_f32(&mut jobs).unwrap();
        });
        // The same product on operands that already live in no-copy shared storage: the device's
        // time without the copies of a plain slice.
        let mut resident_a = Shared::<f32>::zeros_or_abort(n * n);
        let mut resident_b = Shared::<f32>::zeros_or_abort(n * n);
        let mut resident_c = Shared::<f32>::zeros_or_abort(n * n);
        resident_a.as_mut_slice().copy_from_slice(&a);
        resident_b.as_mut_slice().copy_from_slice(&b);
        let resident = best(3, || {
            let mut jobs = [GemmJob {
                a: GemmOperand {
                    source: Source::Shared(&resident_a),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                transpose_a: false,
                b: GemmOperand {
                    source: Source::Shared(&resident_b),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                c: GemmResult {
                    target: Target::Shared(&mut resident_c),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                alpha: 1.,
                beta: 0.,
            }];
            device.gemm_f32(&mut jobs).unwrap();
        });
        println!(
            "product {n}^3 ({:.2e} flops): host {host:.5} s, device {on_device:.5} s, \
             device on resident storage {resident:.5} s",
            2.0 * (n as f64).powi(3)
        );
    }
    let host_ctx = context(false);
    // A float32 Gram tile of 4096 points: the host's four products (`complex_gram_in` on a
    // context with no device) against one device submission of the same four jobs.
    let tile = 4096usize;
    for n in [256usize, 512, 768, 1024, 1280, 1536, 2048] {
        let values: Vec<Complex32> = draw(2 * tile * n, 7)
            .chunks(2)
            .map(|v| Complex32::new(v[0], v[1]))
            .collect();
        let host = best(3, || {
            mandacaru_math::gemm::complex_gram_in(&host_ctx, &values, tile, n, 1.).unwrap();
        });
        let re: Vec<f32> = values.iter().map(|v| v.re).collect();
        let im: Vec<f32> = values.iter().map(|v| v.im).collect();
        let mut products = vec![vec![0f32; n * n]; 4];
        let on_device = best(3, || {
            let operands = [(&re, &re), (&im, &im), (&re, &im), (&im, &re)];
            let mut jobs: Vec<GemmJob<'_>> = operands
                .iter()
                .zip(products.iter_mut())
                .map(|((left, right), out)| GemmJob {
                    a: GemmOperand {
                        source: Source::Host(left.as_slice()),
                        rows: tile,
                        columns: n,
                        leading: tile,
                    },
                    transpose_a: true,
                    b: GemmOperand {
                        source: Source::Host(right.as_slice()),
                        rows: tile,
                        columns: n,
                        leading: tile,
                    },
                    c: GemmResult {
                        target: Target::Host(out.as_mut_slice()),
                        rows: n,
                        columns: n,
                        leading: n,
                    },
                    alpha: 1.,
                    beta: 0.,
                })
                .collect();
            device.gemm_f32(&mut jobs).unwrap();
        });
        println!(
            "gram tile {tile} x {n} ({:.2e} flops in four products): host {host:.5} s, \
             device (one submission) {on_device:.5} s",
            4.0 * 2.0 * tile as f64 * (n * n) as f64
        );
    }
    for n in [32usize, 64, 128, 160, 192, 256] {
        let shape = [n, n, n];
        let points = n * n * n;
        let input: Vec<Complex32> = draw(2 * points, 5)
            .chunks(2)
            .map(|v| Complex32::new(v[0], v[1]))
            .collect();
        let mut host_fft = Fft3::<f32>::new(&host_ctx, shape).unwrap();
        let mut values = input.clone();
        let host = best(3, || host_fft.transform(&mut values, false).unwrap());
        let Some(plan) = device.fft3_plan(shape).unwrap() else {
            println!("transform {n}^3: the device does not take this shape");
            continue;
        };
        let mut gpu = input.clone();
        let on_device = best(3, || {
            device.fft3(&plan, Target::Host(&mut gpu), false).unwrap();
        });
        let mut resident = Shared::<Complex32>::zeros_or_abort(points);
        resident.as_mut_slice().copy_from_slice(&input);
        let on_resident = best(3, || {
            device
                .fft3(&plan, Target::Shared(&mut resident), false)
                .unwrap();
        });
        println!(
            "transform {n}^3 ({points} points): host {host:.5} s, device {on_device:.5} s, \
             device on resident storage {on_resident:.5} s"
        );
    }
}
