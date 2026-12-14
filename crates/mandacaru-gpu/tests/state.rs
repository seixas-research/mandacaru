//! The device's rotation and overlap kernels against a float64 evaluation of the same formulas,
//! and their reproducibility.
mod support;
use mandacaru_gpu::{Rotation, Shared, Source, Target, OVERLAP_BLOCK};
use num_complex::{Complex32, Complex64};
use support::{device, Draw};

type Strings = Vec<(u64, [f32; 2])>;

fn strings() -> Strings {
    vec![
        (0b0011, [0.25, 0.0]),
        (0b0101, [0.0, -0.125]),
        (0b1000, [-0.0625, 0.03125]),
    ]
}

fn amplitudes(rows: usize, seed: u64) -> Vec<Complex32> {
    let mut draw = Draw::new(seed);
    (0..rows)
        .map(|_| Complex32::new(draw.next(), draw.next()))
        .collect()
}

/// `sum_t coefficient_t (-1)^popcount(ket & z_t)`.
fn amplitude(strings: &Strings, ket: usize) -> Complex64 {
    strings.iter().fold(Complex64::new(0., 0.), |sum, (z, c)| {
        let sign = if (ket as u64 & z).count_ones() % 2 == 0 {
            1.
        } else {
            -1.
        };
        sum + Complex64::new(f64::from(c[0]), f64::from(c[1])) * sign
    })
}

fn widen(v: Complex32) -> Complex64 {
    Complex64::new(f64::from(v.re), f64::from(v.im))
}

#[test]
fn rotation_matches_its_closed_form() {
    let Some(device) = device() else { return };
    let (rows, flip) = (1usize << 10, 0b0110u64);
    let strings = strings();
    let (linear, quadratic) = (0.7f32, -0.35f32);
    let start = amplitudes(rows, 21);
    let mut state = start.clone();
    let rotation = Rotation {
        flip,
        strings: &strings,
        linear,
        quadratic,
    };
    device
        .rotate_chain(Target::Host(&mut state), &[rotation])
        .expect("the rotation runs");
    let mut worst = 0f64;
    for r in 0..rows {
        let q = r ^ flip as usize;
        let to_r = amplitude(&strings, q);
        let to_c = amplitude(&strings, r);
        let expected = widen(start[r])
            + f64::from(linear) * (to_r * widen(start[q]))
            + f64::from(quadratic) * (to_r * to_c * widen(start[r]));
        worst = worst.max((widen(state[r]) - expected).norm());
    }
    println!("rotation: worst absolute error {worst:e}");
    assert!(worst < 1e-5, "rotation: {worst:e}");
}

#[test]
fn a_chain_equals_its_rotations_one_by_one_and_repeats_exactly() {
    let Some(device) = device() else { return };
    let rows = 1usize << 9;
    let strings = strings();
    let chain = [
        Rotation {
            flip: 0b0110,
            strings: &strings,
            linear: 0.3,
            quadratic: -0.1,
        },
        Rotation {
            flip: 0b1001,
            strings: &strings,
            linear: -0.2,
            quadratic: 0.05,
        },
    ];
    let start = amplitudes(rows, 22);
    let mut whole = start.clone();
    device
        .rotate_chain(Target::Host(&mut whole), &chain)
        .unwrap();
    let mut stepwise = start.clone();
    for rotation in &chain {
        device
            .rotate_chain(
                Target::Host(&mut stepwise),
                &[Rotation {
                    flip: rotation.flip,
                    strings: rotation.strings,
                    linear: rotation.linear,
                    quadratic: rotation.quadratic,
                }],
            )
            .unwrap();
    }
    assert_eq!(
        whole, stepwise,
        "one command or two must give the same numbers"
    );
    let mut again = start.clone();
    device
        .rotate_chain(Target::Host(&mut again), &chain)
        .unwrap();
    assert_eq!(whole, again, "a repeat must be bit-identical");
    let mut shared = Shared::<Complex32>::zeros_or_abort(rows);
    shared.as_mut_slice().copy_from_slice(&start);
    device
        .rotate_chain(Target::Shared(&mut shared), &chain)
        .unwrap();
    assert_eq!(
        shared.as_slice(),
        &whole[..],
        "shared storage must give the same numbers"
    );
}

#[test]
fn overlap_matches_the_direct_sum() {
    let Some(device) = device() else { return };
    // More than one block, so that the sum of partials is exercised.
    let rows = (2 * OVERLAP_BLOCK).next_power_of_two() * 2;
    let flip = 0b0101u64;
    let strings = strings();
    let bra = amplitudes(rows, 31);
    let ket = amplitudes(rows, 32);
    let got = device
        .overlap(Source::Host(&bra), Source::Host(&ket), flip, &strings)
        .expect("the overlap runs");
    let mut expected = Complex64::new(0., 0.);
    for r in 0..rows {
        let q = r ^ flip as usize;
        expected += widen(bra[r]).conj() * amplitude(&strings, q) * widen(ket[q]);
    }
    let error = (Complex64::new(f64::from(got[0]), f64::from(got[1])) - expected).norm();
    let scale = (rows as f64).sqrt();
    println!("overlap: absolute error {error:e} on a sum of size {scale:.1}");
    assert!(error / scale < 1e-4, "overlap: {error:e}");
    let again = device
        .overlap(Source::Host(&bra), Source::Host(&ket), flip, &strings)
        .unwrap();
    assert_eq!(got, again, "a repeat must be bit-identical");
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
fn repeated_rotations_and_overlaps_do_not_grow_the_process() {
    let Some(device) = device() else { return };
    // 2^18 amplitudes are 2 MiB: 600 calls that kept their buffers would add over a gigabyte.
    let rows = 1usize << 18;
    let strings = strings();
    let mut state = amplitudes(rows, 5);
    let other = amplitudes(rows, 6);
    let mut call = || {
        let rotation = Rotation {
            flip: 0b0110,
            strings: &strings,
            linear: 0.01,
            quadratic: 0.0,
        };
        device
            .rotate_chain(Target::Host(&mut state), &[rotation])
            .unwrap();
        device
            .overlap(Source::Host(&other), Source::Host(&other), 0b0110, &strings)
            .unwrap();
    };
    for _ in 0..20 {
        call();
    }
    let before = resident_kilobytes();
    for _ in 0..300 {
        call();
    }
    let grown = resident_kilobytes().saturating_sub(before);
    println!("300 rotations and 300 overlaps of 2^18 rows: the process grew by {grown} KiB");
    assert!(grown < 64 << 10, "grew by {grown} KiB");
}
