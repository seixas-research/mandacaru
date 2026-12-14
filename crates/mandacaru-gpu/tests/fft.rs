//! The device's three-dimensional transform and fused solve against a direct float64 transform,
//! the round trip, and reproducibility.
mod support;
use mandacaru_gpu::{Shared, Source, Target};
use num_complex::{Complex32, Complex64};
use support::{device, Draw};

const SHAPE: [usize; 3] = [8, 6, 10];

/// The direct transform of a row-major array, forward unscaled, inverse carrying `1/N`.
fn direct(values: &[Complex64], inverse: bool) -> Vec<Complex64> {
    let [nx, ny, nz] = SHAPE;
    let sign = if inverse { 1. } else { -1. };
    let mut out = vec![Complex64::new(0., 0.); values.len()];
    for kx in 0..nx {
        for ky in 0..ny {
            for kz in 0..nz {
                let mut sum = Complex64::new(0., 0.);
                for x in 0..nx {
                    for y in 0..ny {
                        for z in 0..nz {
                            let turns = (kx * x) as f64 / nx as f64
                                + (ky * y) as f64 / ny as f64
                                + (kz * z) as f64 / nz as f64;
                            let phase =
                                Complex64::from_polar(1., sign * std::f64::consts::TAU * turns);
                            sum += values[(x * ny + y) * nz + z] * phase;
                        }
                    }
                }
                out[(kx * ny + ky) * nz + kz] = if inverse {
                    sum / values.len() as f64
                } else {
                    sum
                };
            }
        }
    }
    out
}

fn draw(seed: u64) -> Vec<Complex32> {
    let mut draw = Draw::new(seed);
    (0..SHAPE.iter().product::<usize>())
        .map(|_| Complex32::new(draw.next(), draw.next()))
        .collect()
}

fn widen(values: &[Complex32]) -> Vec<Complex64> {
    values
        .iter()
        .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
        .collect()
}

fn worst(device_result: &[Complex32], expected: &[Complex64]) -> f64 {
    let scale = expected.iter().fold(0f64, |s, v| s.max(v.norm()));
    device_result
        .iter()
        .zip(expected)
        .map(|(a, b)| (Complex64::new(f64::from(a.re), f64::from(a.im)) - b).norm() / scale)
        .fold(0., f64::max)
}

#[test]
fn transform_matches_the_direct_sum_and_round_trips() {
    let Some(device) = device() else { return };
    let plan = device
        .fft3_plan(SHAPE)
        .expect("the plan call runs")
        .expect("the device takes this shape");
    let input = draw(3);
    for inverse in [false, true] {
        let mut data = input.clone();
        device
            .fft3(&plan, Target::Host(&mut data), inverse)
            .expect("the transform runs");
        let error = worst(&data, &direct(&widen(&input), inverse));
        println!("inverse {inverse}: worst relative error {error:e}");
        assert!(error < 1e-5, "inverse {inverse}: {error:e}");
    }
    let mut data = input.clone();
    device.fft3(&plan, Target::Host(&mut data), false).unwrap();
    device.fft3(&plan, Target::Host(&mut data), true).unwrap();
    let error = worst(&data, &widen(&input));
    println!("round trip: worst relative error {error:e}");
    assert!(error < 1e-5, "round trip: {error:e}");
}

#[test]
fn fused_solve_equals_forward_multiply_inverse() {
    let Some(device) = device() else { return };
    let plan = device
        .fft3_plan(SHAPE)
        .unwrap()
        .expect("the device takes this shape");
    let input = draw(5);
    let mut draw = Draw::new(9);
    let kernel: Vec<Complex32> = (0..input.len())
        .map(|_| Complex32::new(draw.next().abs(), 0.))
        .collect();
    let mut data = input.clone();
    device
        .poisson(&plan, Target::Host(&mut data), Source::Host(&kernel))
        .expect("the solve runs");
    let spectrum = direct(&widen(&input), false);
    let scaled: Vec<Complex64> = spectrum
        .iter()
        .zip(&kernel)
        .map(|(s, k)| s * Complex64::new(f64::from(k.re), f64::from(k.im)))
        .collect();
    let error = worst(&data, &direct(&scaled, true));
    println!("fused solve: worst relative error {error:e}");
    assert!(error < 1e-5, "fused solve: {error:e}");
}

#[test]
fn transform_is_reproducible_and_does_not_depend_on_the_storage() {
    let Some(device) = device() else { return };
    let plan = device
        .fft3_plan(SHAPE)
        .unwrap()
        .expect("the device takes this shape");
    let input = draw(13);
    let mut first = input.clone();
    device.fft3(&plan, Target::Host(&mut first), false).unwrap();
    let mut second = input.clone();
    device
        .fft3(&plan, Target::Host(&mut second), false)
        .unwrap();
    assert_eq!(first, second, "a repeat must be bit-identical");
    let mut shared = Shared::<Complex32>::zeros_or_abort(input.len());
    shared.as_mut_slice().copy_from_slice(&input);
    device
        .fft3(&plan, Target::Shared(&mut shared), false)
        .unwrap();
    assert_eq!(
        shared.as_slice(),
        &first[..],
        "shared storage must give the same numbers"
    );
}

#[test]
fn a_shape_is_decided_once_at_the_plan_and_never_fails_a_run() {
    let Some(device) = device() else { return };
    assert!(device.fft3_plan([0, 4, 4]).is_err());
    // Whether the device takes an awkward extent, the answer is the same every time, and an
    // unsupported shape is `None` (the host transforms it), never an error.
    for shape in [[7, 11, 13], [4, 4, 4], [16, 9, 25]] {
        let first = device
            .fft3_plan(shape)
            .expect("a plan call never fails")
            .is_some();
        let second = device
            .fft3_plan(shape)
            .expect("a plan call never fails")
            .is_some();
        println!("{shape:?}: device transform {first}");
        assert_eq!(first, second);
    }
}

/// The resident set of this process, kilobytes (from `ps`: no unsafe, no extra dependency).
fn resident_kilobytes() -> u64 {
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .expect("ps runs");
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .expect("ps prints the resident size")
}

#[test]
fn repeated_transforms_do_not_grow_the_process() {
    let Some(device) = device() else { return };
    // 64^3 points are 2 MiB: 300 transforms that kept their buffers would add 600 MiB.
    let shape = [64, 64, 64];
    let plan = device.fft3_plan(shape).unwrap().unwrap();
    let mut data = vec![Complex32::new(1., 0.); 64 * 64 * 64];
    for _ in 0..20 {
        device.fft3(&plan, Target::Host(&mut data), false).unwrap();
        device.fft3(&plan, Target::Host(&mut data), true).unwrap();
    }
    let before = resident_kilobytes();
    for _ in 0..150 {
        device.fft3(&plan, Target::Host(&mut data), false).unwrap();
        device.fft3(&plan, Target::Host(&mut data), true).unwrap();
    }
    let grown = resident_kilobytes().saturating_sub(before);
    println!("300 transforms of 64^3: the process grew by {grown} KiB");
    assert!(grown < 64 << 10, "grew by {grown} KiB");
}
