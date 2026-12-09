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
    let n = 768;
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
        on.device_report().contains("1 matrix products"),
        "{}",
        on.device_report()
    );
    assert!(
        off.device_report().starts_with("not used"),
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
    let shape = [64, 64, 64];
    let input: Vec<Complex32> = draw(2 * 64 * 64 * 64, 3)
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
    let grid = SpatialGrid::new(
        [20, 20, 20],
        [0.; 3],
        [0.4, 0., 0., 0., 0.4, 0., 0., 0., 0.4],
        false,
    )
    .unwrap();
    let density: Vec<Complex32> = draw(20 * 20 * 20, 5)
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
        points >= 32 * 32 * 32,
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
