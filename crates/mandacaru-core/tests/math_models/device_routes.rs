//! Every device kernel at float64 and at float32: a matrix product, a Gram tile, a 3D transform,
//! a Poisson solve, a state-vector rotation and a generator overlap. Each runs on a context with
//! the device and on one without; the two agree within the tolerance of their precision and the
//! `device` report names the route. Without a device (or with `MANDACARU_DISABLE_GPU` set) the
//! first context is asserted to have run on the host.
use mandacaru_algebra::{Basis, Operator, Scalar};
use mandacaru_math::gemm::{complex_gram_in, multiply_in, MatrixMut, MatrixRef};
use mandacaru_math::{fft, Context, Real, SpatialGrid};
use num_complex::Complex;

/// The largest difference allowed, relative to the largest magnitude of the host's result:
/// `1e-10` in float64, `256 eps32 = 1.5e-5` in float32 (sums of up to `2^21` rounded terms).
fn tolerance<T: Real>() -> f64 {
    match T::PRECISION {
        mandacaru_math::storage::Precision::Float64 => 1e-10,
        mandacaru_math::storage::Precision::Float32 => 256. * f64::from(f32::EPSILON),
    }
}

fn context(device: bool) -> Context {
    let ctx = Context::new(Some(2), 1 << 31).unwrap();
    if device {
        ctx
    } else {
        ctx.without_device()
    }
}

/// Numbers in `[-1, 1)`, the same every run.
fn numbers<T: Real>(count: usize, seed: u64) -> Vec<T> {
    let mut state = seed.max(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            T::constant(f64::from((state >> 40) as u32) / f64::from(1u32 << 23) - 1.)
        })
        .collect()
}

fn complex_numbers<T: Real>(count: usize, seed: u64) -> Vec<Complex<T>> {
    let values = numbers::<T>(2 * count, seed);
    values
        .chunks_exact(2)
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect()
}

fn close<T: Real>(device: &[Complex<T>], host: &[Complex<T>], what: &str) {
    assert_eq!(device.len(), host.len(), "{what}");
    let wide = |v: &Complex<T>| Complex::new(v.re.report(), v.im.report());
    let scale = host.iter().map(|v| wide(v).norm()).fold(1., f64::max);
    let worst = device
        .iter()
        .zip(host)
        .map(|(a, b)| (wide(a) - wide(b)).norm())
        .fold(0., f64::max);
    println!("{what}: {:.2e} of the largest value", worst / scale);
    assert!(
        worst <= tolerance::<T>() * scale,
        "{what}: {:.2e}",
        worst / scale
    );
}

/// The `[products, transforms, solves, rotations, overlaps]` that ran on the device, from the
/// report; `None` when the report says the host ran the calculation.
fn on_device(report: &str) -> Option<[usize; 5]> {
    let counts = report.strip_prefix("GPU (")?.split_once(": ")?.1;
    let counts = counts.split_once(" on the device")?.0;
    let mut numbers = counts
        .split(", ")
        .map(|part| part.split(' ').next().unwrap().parse().unwrap());
    Some(std::array::from_fn(|_| numbers.next().unwrap()))
}

/// The route of the two contexts after the kernel `kernel` (its index in the counts) has run.
fn route(on: &Context, off: &Context, kernel: usize) {
    assert_eq!(
        off.device_report(),
        "CPU (GPU disabled for this calculation)"
    );
    let report = on.device_report();
    match on.device() {
        // The break-evens of the other platforms are above these sizes.
        Some(device) if cfg!(target_os = "linux") => {
            assert!(device.supports_f64());
            let counts = on_device(&report).unwrap_or_else(|| panic!("{report}"));
            assert!(counts[kernel] > 0, "{report}");
        }
        Some(_) => {}
        None => assert!(report.starts_with("CPU ("), "{report}"),
    }
}

fn product<T: Real>() {
    let (on, off) = (context(true), context(false));
    let (rows, inner, columns) = (96, 512, 64);
    let a = numbers::<T>(rows * inner, 1);
    let b = numbers::<T>(inner * columns, 2);
    let run = |ctx: &Context| {
        let mut c = vec![T::ZERO; rows * columns];
        let view = |values, rows, columns| MatrixRef {
            values,
            rows,
            columns,
            leading: rows,
        };
        multiply_in(
            ctx,
            false,
            view(&a, rows, inner),
            view(&b, inner, columns),
            MatrixMut {
                values: &mut c,
                rows,
                columns,
                leading: rows,
            },
            T::ONE,
            T::ZERO,
        )
        .unwrap();
        c.into_iter()
            .map(|v| Complex::new(v, T::ZERO))
            .collect::<Vec<_>>()
    };
    close(&run(&on), &run(&off), "matrix product");
    route(&on, &off, 0);
}

fn gram<T: Real>() {
    let (on, off) = (context(true), context(false));
    let (rows, columns) = (4096, 24);
    let values = complex_numbers::<T>(rows * columns, 3);
    let run = |ctx: &Context| {
        complex_gram_in(ctx, &values, rows, columns, T::ONE)
            .unwrap()
            .as_slice()
            .to_vec()
    };
    close(&run(&on), &run(&off), "Gram tile");
    route(&on, &off, 0);
}

fn transform_and_solve<T: Real>() {
    let (on, off) = (context(true), context(false));
    let shape = [128; 3];
    const { assert!(128 * 128 * 128 >= mandacaru_math::TRANSFORM_POINTS) };
    let values = complex_numbers::<T>(128 * 128 * 128, 4);
    let run = |ctx: &Context| {
        let mut out = values.clone();
        fft::Fft3::<T>::new(ctx, shape)
            .unwrap()
            .transform(&mut out, false)
            .unwrap();
        out
    };
    close(&run(&on), &run(&off), "3D transform");
    route(&on, &off, 1);
    let grid = SpatialGrid::new(
        shape,
        [0.; 3],
        [0.2, 0., 0., 0., 0.2, 0., 0., 0., 0.2],
        true,
    )
    .unwrap();
    let run = |ctx: &Context| {
        let mut out = vec![Complex::default(); values.len()];
        fft::Poisson::<T>::periodic(ctx, &grid)
            .unwrap()
            .solve_into(&values, &mut out)
            .unwrap();
        out
    };
    close(&run(&on), &run(&off), "Poisson solve");
    route(&on, &off, 2);
}

fn state_vector<T: Scalar>() {
    let (on, off) = (context(true), context(false));
    let n = 12;
    let strings: Vec<(String, Complex<T>)> = [("", 0.31), ("Z", -0.17), ("IZZ", 0.09)]
        .into_iter()
        .map(|(tail, c)| {
            let label = format!("X{tail}{}", "I".repeat(n - 1 - tail.len()));
            (label, Complex::new(T::constant(c), T::ZERO))
        })
        .collect();
    let mut start = complex_numbers::<T>(1 << n, 5);
    let length = mandacaru_algebra::amplitude::norm(&start);
    for value in &mut start {
        *value = Complex::new(value.re / length, value.im / length);
    }
    let bra = complex_numbers::<T>(1 << n, 6);
    let run = |ctx: &Context| {
        let generator = Operator::new(ctx, n, &strings).unwrap();
        let x = generator.single_mask().unwrap();
        let basis = Basis::register(ctx, n).unwrap();
        let mut row = start.clone();
        let mut scratch = vec![Complex::default(); row.len()];
        generator.rotate_pairs(
            &basis,
            x,
            T::constant(0.37),
            T::constant(-0.068),
            &mut row,
            &mut scratch,
        );
        let overlap = generator.overlap_single(&basis, x, &bra, &row);
        (row, vec![overlap])
    };
    let (device, host) = (run(&on), run(&off));
    close(&device.0, &host.0, "rotation");
    close(&device.1, &host.1, "overlap");
    route(&on, &off, 3);
    route(&on, &off, 4);
}

#[test]
fn float64_products_and_gram_tiles_take_either_route() {
    product::<f64>();
    gram::<f64>();
}

#[test]
fn float32_products_and_gram_tiles_take_either_route() {
    product::<f32>();
    gram::<f32>();
}

#[test]
fn float64_transforms_and_solves_take_either_route() {
    transform_and_solve::<f64>();
}

#[test]
fn float32_transforms_and_solves_take_either_route() {
    transform_and_solve::<f32>();
}

#[test]
fn float64_rotations_and_overlaps_take_either_route() {
    state_vector::<f64>();
}

#[test]
fn float32_rotations_and_overlaps_take_either_route() {
    state_vector::<f32>();
}
