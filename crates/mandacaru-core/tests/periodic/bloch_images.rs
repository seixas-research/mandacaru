//! `bloch::bloch_images` against `bloch::bloch_shell` one image at a time: the image-resolved
//! shell adds, for every image, the very values a Bloch shell of that image alone with the phase
//! one adds, whatever the number of workers (the blocks of points go to the workers as they
//! finish, so the order in which they run must not show). The sphere tables of the crystal force
//! and stress are built from it. Shells of `l = 0`, `1` and `2` reach the order-0, order-1 and
//! order-2 angular frames and the Legendre recursion.
//!
//! `bloch_shell` forms its derivatives with the same function as the image-resolved kernel, so it
//! cannot say that the derivative is a derivative: a second test checks every derivative sample
//! against a central difference of the value samples (a sanity bound, not an oracle).
use mandacaru_kernels::bloch::{self, Complex64};
use mandacaru_math::Context;

const SUPPORT: f64 = 4.5;
const CUTOFF: f64 = 6.;

#[derive(Clone)]
struct Problem {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    translations: Vec<f64>,
    breaks: Vec<f64>,
    coeffs: Vec<f64>,
    l: i32,
    ms: Vec<i32>,
}

/// The shell of angular momentum `l` with every component `-l..=l`.
fn problem(l: i32) -> Problem {
    // Deterministic points in a 6 Bohr box: 40 blocks of 256, so several workers have work, and
    // images at 0 and +-6 Bohr, which reach only part of the blocks.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let npts = 40 * 256;
    let coordinates = |next: &mut dyn FnMut() -> f64| (0..npts).map(|_| 6. * next()).collect();
    let (mut x, mut y, mut z): (Vec<f64>, Vec<f64>, Vec<f64>) = (
        coordinates(&mut next),
        coordinates(&mut next),
        coordinates(&mut next),
    );
    // One point on the shell's center, where the derivative has its own branch.
    (x[0], y[0], z[0]) = (3., 3., 3.);
    Problem {
        x,
        y,
        z,
        translations: vec![0., 0., 0., 6., 0., 0., -6., 0., 0., 0., 6., 0., 0., 0., -9.],
        breaks: (0..=6).map(f64::from).collect(),
        coeffs: (0..6 * 4).map(|_| next() - 0.5).collect(),
        l,
        ms: (-l..=l).collect(),
    }
}

/// The image-resolved value and three derivatives of every image in one call.
fn batched(problem: &Problem) -> [Vec<Complex64>; 4] {
    let images = problem.translations.len() / 3;
    let size = images * problem.ms.len() * problem.x.len();
    let mut out: [Vec<Complex64>; 4] = std::array::from_fn(|_| vec![Complex64::default(); size]);
    let center = [3., 3., 3.];
    let pointers = out.each_mut().map(|sample| sample.as_mut_ptr());
    // SAFETY: every pointer addresses a live slice of the length the kernel is told (SAFETY.md,
    // "raw ABI"); each of the four `out` arrays holds `images * nm * npts` elements.
    unsafe {
        bloch::bloch_images(
            problem.x.as_ptr(),
            problem.y.as_ptr(),
            problem.z.as_ptr(),
            problem.x.len() as i64,
            center.as_ptr(),
            problem.translations.as_ptr(),
            images as i32,
            SUPPORT,
            problem.breaks.as_ptr(),
            problem.coeffs.as_ptr(),
            problem.breaks.len() as i32,
            CUTOFF,
            problem.l,
            problem.ms.as_ptr(),
            problem.ms.len() as i32,
            pointers,
        );
    }
    out
}

/// The values of `image` alone: a Bloch shell of that image with the phase one and one k-point.
fn single(problem: &Problem, image: usize, derivative: i32) -> Vec<Complex64> {
    let nm = problem.ms.len();
    let mut out = vec![Complex64::default(); nm * problem.x.len()];
    let center = [3., 3., 3.];
    let rows: Vec<i64> = (0..nm as i64).collect();
    let phase = [Complex64::new(1., 0.)];
    // SAFETY: as in `batched`; the translation slice starts at the image and holds three entries,
    // the one phase and `nm` rows are as long as the kernel is told, `out` holds `nm * npts`.
    unsafe {
        bloch::bloch_shell(
            problem.x.as_ptr(),
            problem.y.as_ptr(),
            problem.z.as_ptr(),
            problem.x.len() as i64,
            center.as_ptr(),
            problem.translations.as_ptr().add(3 * image),
            1,
            phase.as_ptr(),
            1,
            SUPPORT,
            problem.breaks.as_ptr(),
            problem.coeffs.as_ptr(),
            problem.breaks.len() as i32,
            CUTOFF,
            problem.l,
            derivative,
            problem.ms.as_ptr(),
            rows.as_ptr(),
            nm as i32,
            nm as i64,
            out.as_mut_ptr(),
        );
    }
    out
}

#[test]
fn the_image_resolved_shell_is_the_single_image_bloch_shell_whatever_the_workers() {
    for l in [0, 1, 2] {
        let problem = problem(l);
        let images = problem.translations.len() / 3;
        let rows = problem.ms.len() * problem.x.len();
        // Sample 0 is the value (`derivative = -1`), sample `1 + axis` the derivative.
        let expected: Vec<Vec<Vec<Complex64>>> = [-1, 0, 1, 2]
            .into_iter()
            .map(|derivative| {
                (0..images)
                    .map(|image| single(&problem, image, derivative))
                    .collect()
            })
            .collect();
        for sample in &expected {
            assert!(sample
                .iter()
                .any(|values| values.iter().any(|v| v.re != 0. || v.im != 0.)));
        }
        for threads in [1usize, 2, 3, 4] {
            let ctx = Context::new(Some(threads), 1 << 28).unwrap();
            let got = ctx.run(|| batched(&problem));
            assert!(
                ctx.workers_peak() <= threads,
                "{} > {threads}",
                ctx.workers_peak()
            );
            for (sample, per_image) in expected.iter().enumerate() {
                for (image, values) in per_image.iter().enumerate() {
                    assert!(
                        got[sample][image * rows..(image + 1) * rows] == values[..],
                        "l {l}, sample {sample}, image {image}, {threads} threads: not equal"
                    );
                }
            }
        }
    }
}

#[test]
fn the_derivative_samples_are_the_slopes_of_the_value_samples() {
    const STEP: f64 = 1e-5;
    for l in [0, 1, 2] {
        let problem = problem(l);
        let ctx = Context::new(Some(1), 1 << 28).unwrap();
        let got = ctx.run(|| batched(&problem));
        for axis in 0..3 {
            let shifted = |sign: f64| {
                let mut moved = problem.clone();
                let coordinate = match axis {
                    0 => &mut moved.x,
                    1 => &mut moved.y,
                    _ => &mut moved.z,
                };
                coordinate.iter_mut().for_each(|c| *c += sign * STEP);
                ctx.run(|| batched(&moved))
            };
            let (up, down) = (shifted(1.), shifted(-1.));
            let (mut compared, mut apart) = (0usize, 0usize);
            for (i, analytic) in got[1 + axis].iter().enumerate() {
                let slope = |plus: Complex64, minus: Complex64| {
                    (
                        (plus.re - minus.re) / (2. * STEP),
                        (plus.im - minus.im) / (2. * STEP),
                    )
                };
                let (re, im) = slope(up[0][i], down[0][i]);
                if analytic.re == 0. && analytic.im == 0. && re == 0. && im == 0. {
                    continue;
                }
                compared += 1;
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-5 * (1. + b.abs());
                if !(close(re, analytic.re) && close(im, analytic.im)) {
                    apart += 1;
                }
            }
            // A point within the step of a knot of the radial spline, of the support sphere or of
            // the shell's center sees a jump, not a slope: a few of the entries at most.
            assert!(
                compared > 10_000,
                "l {l}, axis {axis}: only {compared} nonzero entries"
            );
            assert!(
                apart * 100 <= compared,
                "l {l}, axis {axis}: {apart} of {compared} derivative entries are not the slope"
            );
        }
    }
}

/// The float32 samples are the float64 samples rounded once: each entry of an image row is added
/// to a zero once, so no sum of float32 values enters.
#[test]
fn the_float32_image_samples_are_the_float64_samples_rounded_once() {
    use mandacaru_kernels::one_body::Complex32;
    for l in [0, 2] {
        let problem = problem(l);
        let expected = batched(&problem);
        let images = problem.translations.len() / 3;
        let size = images * problem.ms.len() * problem.x.len();
        let mut out: [Vec<Complex32>; 4] =
            std::array::from_fn(|_| vec![Complex32::default(); size]);
        let center = [3., 3., 3.];
        let pointers = out.each_mut().map(|sample| sample.as_mut_ptr());
        // SAFETY: as in `batched`, with `Complex32` entries (the generic sample type of the
        // kernel); every `out` array holds `images * nm * npts` elements.
        unsafe {
            bloch::bloch_images(
                problem.x.as_ptr(),
                problem.y.as_ptr(),
                problem.z.as_ptr(),
                problem.x.len() as i64,
                center.as_ptr(),
                problem.translations.as_ptr(),
                images as i32,
                SUPPORT,
                problem.breaks.as_ptr(),
                problem.coeffs.as_ptr(),
                problem.breaks.len() as i32,
                CUTOFF,
                problem.l,
                problem.ms.as_ptr(),
                problem.ms.len() as i32,
                pointers,
            );
        }
        for (narrow, wide) in out.iter().zip(&expected) {
            for (n, w) in narrow.iter().zip(wide) {
                assert_eq!((n.re, n.im), (w.re as f32, w.im as f32));
            }
        }
    }
}
