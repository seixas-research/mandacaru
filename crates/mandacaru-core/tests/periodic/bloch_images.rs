//! `bloch::bloch_images` against `bloch::bloch_shell` one image at a time: the image-resolved
//! shell adds, for every image, the very values a Bloch shell of that image alone with the phase
//! one adds, whatever the number of workers (the blocks of points go to the workers as they
//! finish, so the order in which they run must not show). The sphere tables of the crystal force
//! and stress are built from it.
use mandacaru_kernels::bloch::{self, Complex64};
use mandacaru_math::Context;

const SUPPORT: f64 = 4.5;
const CUTOFF: f64 = 6.;

struct Problem {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    translations: Vec<f64>,
    breaks: Vec<f64>,
    coeffs: Vec<f64>,
    ms: Vec<i32>,
}

fn problem() -> Problem {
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
    let (x, y, z) = (
        coordinates(&mut next),
        coordinates(&mut next),
        coordinates(&mut next),
    );
    Problem {
        x,
        y,
        z,
        translations: vec![0., 0., 0., 6., 0., 0., -6., 0., 0., 0., 6., 0., 0., 0., -9.],
        breaks: (0..=6).map(f64::from).collect(),
        coeffs: (0..6 * 4).map(|_| next() - 0.5).collect(),
        ms: vec![-1, 0, 1],
    }
}

/// The image-resolved values of every image in one call.
fn batched(problem: &Problem, derivative: i32) -> Vec<Complex64> {
    let images = problem.translations.len() / 3;
    let mut out = vec![Complex64::default(); images * problem.ms.len() * problem.x.len()];
    let center = [3., 3., 3.];
    // SAFETY: every pointer addresses a live slice of the length the kernel is told (SAFETY.md,
    // "raw ABI"); `out` holds `images * nm * npts` elements.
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
            1,
            derivative,
            problem.ms.as_ptr(),
            problem.ms.len() as i32,
            out.as_mut_ptr(),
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
            1,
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
    let problem = problem();
    let images = problem.translations.len() / 3;
    let rows = problem.ms.len() * problem.x.len();
    for derivative in [-1, 0, 2] {
        let expected: Vec<Vec<Complex64>> = (0..images)
            .map(|image| single(&problem, image, derivative))
            .collect();
        assert!(expected
            .iter()
            .any(|values| values.iter().any(|v| v.re != 0. || v.im != 0.)));
        for threads in [1usize, 2, 3, 4] {
            let ctx = Context::new(Some(threads), 1 << 28).unwrap();
            let got = ctx.run(|| batched(&problem, derivative));
            assert!(
                ctx.workers_peak() <= threads,
                "{} > {threads}",
                ctx.workers_peak()
            );
            for (image, values) in expected.iter().enumerate() {
                assert!(
                    got[image * rows..(image + 1) * rows] == values[..],
                    "derivative {derivative}, image {image}, {threads} threads: not equal"
                );
            }
        }
    }
}
