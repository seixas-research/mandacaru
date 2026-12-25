//! The rotation and the overlap of a float32 register on the device against the host's kernels,
//! and the timings the crossover `DEVICE_ROTATION_ROWS` comes from. Each test returns early on a
//! machine without a Metal device.
use mandacaru_algebra::{Basis, Operator};
use mandacaru_math::gpu::{Rotation, Source, Target};
use mandacaru_math::Context;
use num_complex::Complex32;
use std::time::Instant;

fn context(device: bool) -> Context {
    let ctx = Context::new(Some(4), 1 << 31).unwrap();
    if device {
        ctx
    } else {
        ctx.without_device()
    }
}

/// A register of `n` qubits whose amplitudes have unit norm.
fn register(n: usize, seed: u64) -> Vec<Complex32> {
    let mut state = seed.max(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32) / (1u64 << 23) as f32 - 1.
    };
    let mut values: Vec<Complex32> = (0..1usize << n)
        .map(|_| Complex32::new(next(), next()))
        .collect();
    let norm = values.iter().map(|v| v.norm_sqr()).sum::<f32>().sqrt();
    for value in &mut values {
        *value /= norm;
    }
    values
}

/// The strings of the generator the tests rotate by: an `X` on qubit zero (the flip mask) and
/// `Z` strings on the others, so each string's phase `i^|x & z|` is one.
fn strings(n: usize) -> Vec<(String, Complex32)> {
    let label = |zs: &[usize]| {
        let mut letters = vec!['I'; n];
        letters[0] = 'X';
        for &q in zs {
            letters[q] = 'Z';
        }
        letters.into_iter().collect::<String>()
    };
    vec![
        (label(&[]), Complex32::new(0.31, 0.)),
        (label(&[1]), Complex32::new(-0.17, 0.)),
        (label(&[2, 3]), Complex32::new(0.09, 0.)),
        (label(&[1, 4]), Complex32::new(0.23, 0.)),
    ]
}

const LINEAR: f32 = 0.37;
const QUADRATIC: f32 = -0.068;

#[test]
fn the_rotation_of_a_large_register_on_the_device_agrees_with_the_host() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    let off = context(false);
    let n = 21;
    let generator = Operator::new(&on, n, &strings(n)).unwrap();
    let x = generator.single_mask().unwrap();
    let start = register(n, 7);
    let run = |ctx: &Context| {
        let basis = Basis::register(ctx, n).unwrap();
        let mut row = start.clone();
        let mut scratch = vec![Complex32::default(); row.len()];
        generator.rotate_pairs(&basis, x, LINEAR, QUADRATIC, &mut row, &mut scratch);
        row
    };
    let (device, host) = (run(&on), run(&off));
    assert!(
        on.device_report()
            .contains("1 rotations, 0 overlaps on the device"),
        "{}",
        on.device_report()
    );
    let worst = device
        .iter()
        .zip(&host)
        .map(|(d, h)| (d - h).norm())
        .fold(0., f32::max);
    let scale = host.iter().fold(0f32, |s, v| s.max(v.norm()));
    println!("rotation of 2^{n}: device against host, worst difference {worst:e} of {scale:e}");
    assert!(worst < 1e-4 * scale, "{worst:e}");
    assert_eq!(device, run(&on), "a repeat on the device is bit-identical");
}

#[test]
fn the_overlap_of_a_large_register_on_the_device_agrees_with_the_host() {
    let on = context(true);
    if on.device().is_none() {
        return;
    }
    let off = context(false);
    let n = 22;
    let generator = Operator::new(&on, n, &strings(n)).unwrap();
    let x = generator.single_mask().unwrap();
    let (bra, ket) = (register(n, 11), register(n, 13));
    let run = |ctx: &Context| {
        let basis = Basis::register(ctx, n).unwrap();
        generator.overlap_single(&basis, x, &bra, &ket)
    };
    let (device, host) = (run(&on), run(&off));
    assert!(
        on.device_report().contains("1 overlaps on the device"),
        "{}",
        on.device_report()
    );
    println!("overlap of 2^{n}: device {device}, host {host}");
    assert!((device - host).norm() < 1e-4, "{device} against {host}");
}

#[test]
fn a_budget_that_cannot_stage_a_register_above_the_floor_runs_on_the_host_and_is_counted() {
    if context(true).device().is_none() {
        return;
    }
    // The basis of `n` qubits holds 8 bytes a row; the device stages a register once more. A
    // budget of the basis and a quarter of a register leaves no room for the copy: the host does
    // the same calculation, and the run log counts it as work the device could not take.
    let small = |n: usize| Context::new(Some(4), (8usize << n) + (2usize << n)).unwrap();
    let off = context(false);
    let n = 19;
    let ctx = small(n);
    let generator = Operator::new(&ctx, n, &strings(n)).unwrap();
    let x = generator.single_mask().unwrap();
    let basis = Basis::register(&ctx, n).unwrap();
    let start = register(n, 7);
    let mut row = start.clone();
    let mut scratch = vec![Complex32::default(); row.len()];
    generator.rotate_pairs(&basis, x, LINEAR, QUADRATIC, &mut row, &mut scratch);
    let report = ctx.device_report();
    assert!(
        report.contains("0 rotations, 0 overlaps on the device"),
        "{report}"
    );
    assert!(report.ends_with("1 rotations, 0 overlaps"), "{report}");
    let reference = {
        let basis = Basis::register(&off, n).unwrap();
        let mut row = start.clone();
        generator.rotate_pairs(&basis, x, LINEAR, QUADRATIC, &mut row, &mut scratch);
        row
    };
    assert_eq!(row, reference, "the host ran the same rotation");
    // The overlap of 2^22 amplitudes, above its own floor, takes the same route.
    let n = 22;
    let ctx = small(n);
    let generator = Operator::new(&ctx, n, &strings(n)).unwrap();
    let x = generator.single_mask().unwrap();
    let basis = Basis::register(&ctx, n).unwrap();
    let (bra, ket) = (register(n, 11), register(n, 13));
    let got = generator.overlap_single(&basis, x, &bra, &ket);
    let report = ctx.device_report();
    assert!(
        report.contains("0 rotations, 0 overlaps on the device"),
        "{report}"
    );
    assert!(report.ends_with("0 rotations, 1 overlaps"), "{report}");
    let exact = generator.overlap_single(&Basis::register(&off, n).unwrap(), x, &bra, &ket);
    assert_eq!(got, exact);
    // Below the break-even the host's run is counted apart (when a floor above 2^16 applies).
    if mandacaru_algebra::amplitude::DEVICE_ROTATION_ROWS > (1 << 16) {
        let n = 16;
        let ctx = small(n);
        let generator = Operator::new(&ctx, n, &strings(n)).unwrap();
        let x = generator.single_mask().unwrap();
        let basis = Basis::register(&ctx, n).unwrap();
        let mut row = register(n, 7);
        let mut scratch = vec![Complex32::default(); row.len()];
        generator.rotate_pairs(&basis, x, LINEAR, QUADRATIC, &mut row, &mut scratch);
        assert!(
            ctx.device_report()
                .contains("1 rotations, 0 overlaps; on the host, above"),
            "{}",
            ctx.device_report()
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
fn crossover_timings_of_the_rotation_and_the_overlap() {
    let on = context(true);
    let Some(device) = on.device() else { return };
    let off = context(false);
    println!("device {}", device.name());
    for n in [16usize, 18, 20, 22, 24] {
        let generator = Operator::new(&on, n, &strings(n)).unwrap();
        let x = generator.single_mask().unwrap();
        let narrowed: Vec<(u64, [f32; 2])> = generator
            .terms
            .iter()
            .map(|t| (t.z, [t.coefficient.re, t.coefficient.im]))
            .collect();
        let basis = Basis::register(&off, n).unwrap();
        let start = register(n, 3);
        let other = register(n, 5);
        let mut row = start.clone();
        let mut scratch = vec![Complex32::default(); row.len()];
        let host_rotation = best(3, || {
            row.copy_from_slice(&start);
            generator.rotate_pairs(&basis, x, LINEAR, QUADRATIC, &mut row, &mut scratch);
        });
        let device_rotation = best(3, || {
            row.copy_from_slice(&start);
            let rotation = Rotation {
                flip: x,
                strings: &narrowed,
                linear: LINEAR,
                quadratic: QUADRATIC,
            };
            device
                .rotate_chain(Target::Host(&mut row), &[rotation])
                .unwrap();
        });
        let host_overlap = best(3, || {
            generator.overlap_single(&basis, x, &start, &other);
        });
        let device_overlap = best(3, || {
            device
                .overlap(Source::Host(&start), Source::Host(&other), x, &narrowed)
                .unwrap();
        });
        println!(
            "rows 2^{n}: rotation host {host_rotation:.5} s, device {device_rotation:.5} s; \
             overlap host {host_overlap:.5} s, device {device_overlap:.5} s"
        );
    }
}
