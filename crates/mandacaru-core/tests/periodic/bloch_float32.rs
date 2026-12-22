//! The Bloch kernels (`bloch_shell`, `bloch_shell_weighted`, `bloch_project`) run in the scalar of
//! the call: a float32 call forms the distances, the radial spline, the angular functions, the
//! phase products and the image sums in float32, from the coordinates, spline tables and phases
//! rounded once. The same call at float64 is the float64 kernel; the float32 answer is the float64
//! one to float32 accuracy and is not the float64 result rounded to float32 (a float32 call that
//! formed its values in float64 and rounded them would equal that rounding entry by entry).
use mandacaru_math::kernels::{self, Kernel, ShellImages, Spline};
use mandacaru_math::{Context, Real};
use num_complex::Complex;

const SUPPORT: f64 = 4.5;
const CUTOFF: f64 = 6.;

struct Table {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    images: Vec<[f64; 3]>,
    breaks: Vec<f64>,
    coeffs: Vec<f64>,
    phases: Vec<Complex<f64>>,
}

fn table() -> Table {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = 700;
    let mut coordinate = || (0..n).map(|_| 6. * next()).collect::<Vec<f64>>();
    let (x, y, z) = (coordinate(), coordinate(), coordinate());
    let images = vec![[0., 0., 0.], [6., 0., 0.], [-6., 0., 0.], [0., 6., 0.]];
    let phases = (0..images.len())
        .map(|i| Complex::from_polar(1., 0.3 * (i as f64 + 1.)))
        .collect();
    Table {
        x,
        y,
        z,
        images,
        breaks: (0..=6).map(f64::from).collect(),
        coeffs: (0..6 * 4).map(|_| 0.5 * (next() - 0.5)).collect(),
        phases,
    }
}

/// The shell of `table` evaluated by the kernel of the scalar `R`: the table's numbers rounded
/// once into `R`, everything after that in `R`. `weight` selects the strain-tangent kernel.
fn shell<R: Kernel + Real>(
    t: &Table,
    ms: &[i32],
    derivative: i32,
    weight: Option<usize>,
) -> Vec<Complex<f64>> {
    let round = |v: &[f64]| v.iter().map(|&v| R::constant(v)).collect::<Vec<R>>();
    let (x, y, z) = (round(&t.x), round(&t.y), round(&t.z));
    let (breaks, coeffs) = (round(&t.breaks), round(&t.coeffs));
    let images: Vec<[R; 3]> = t.images.iter().map(|v| v.map(R::constant)).collect();
    let phases: Vec<Complex<R>> = t
        .phases
        .iter()
        .map(|p| Complex::new(R::constant(p.re), R::constant(p.im)))
        .collect();
    let spline = Spline::new(&breaks, &coeffs, R::constant(CUTOFF), 2).unwrap();
    let ctx = Context::new(Some(1), 1 << 28).unwrap();
    let nm = ms.len();
    let rows: Vec<i64> = (0..nm as i64).collect();
    let mut out = vec![Complex::new(R::ZERO, R::ZERO); nm * x.len()];
    let call = ShellImages {
        xyz: [&x, &y, &z],
        center: [3., 3., 3.].map(R::constant),
        images: &images,
        phases: &phases,
        support: R::constant(SUPPORT),
        spline: &spline,
        ms,
        derivative,
    };
    match weight {
        None => kernels::bloch_shell(&ctx, &call, &rows, nm, &mut out),
        Some(w) => kernels::bloch_shell_weighted(&ctx, &call, w, &rows, nm, &mut out),
    }
    .unwrap();
    out.iter()
        .map(|v| Complex::new(v.re.report(), v.im.report()))
        .collect()
}

fn gap(a: &[Complex<f64>], b: &[Complex<f64>]) -> (f64, f64) {
    let scale = b.iter().fold(0f64, |m, v| m.max(v.norm()));
    let miss = a
        .iter()
        .zip(b)
        .fold(0f64, |m, (u, v)| m.max((u - v).norm()));
    (miss, scale)
}

fn agree(narrow: &[Complex<f64>], wide: &[Complex<f64>], what: &str) {
    let (miss, scale) = gap(narrow, wide);
    assert!(scale > 1e-3, "{what}: a vanishing sample");
    assert!(
        miss < 2e-4 * scale,
        "{what}: float32 misses float64 by {miss:e} of {scale:e}"
    );
    // A float64 evaluation rounded once to float32 is the float64 result with each entry cut to
    // 24 bits: every entry of the float32 answer would equal it. Arithmetic done in float32
    // accumulates its own roundings, so a good share of the entries differ from that cut.
    let cut = |v: f64| f64::from(v as f32);
    let differing = narrow
        .iter()
        .zip(wide)
        .filter(|(n, w)| n.re != cut(w.re) || n.im != cut(w.im))
        .count();
    assert!(
        differing * 10 > narrow.len(),
        "{what}: only {differing} of {} entries differ from the float64 result rounded to float32: \
         the call ran in float64",
        narrow.len()
    );
}

#[test]
fn the_float32_bloch_sums_and_slopes_are_the_float64_ones_to_float32_accuracy() {
    let t = table();
    // `l = 2`: the order-0, order-1 and order-2 angular frames and the Legendre recursion.
    let ms = [-2, -1, 0, 1, 2];
    for derivative in [-1, 0, 1, 2] {
        let wide = shell::<f64>(&t, &ms, derivative, None);
        let narrow = shell::<f32>(&t, &ms, derivative, None);
        agree(&narrow, &wide, &format!("derivative {derivative}"));
    }
    // The strain tangent (the derivative weighted by a component of each image's argument).
    let wide = shell::<f64>(&t, &ms, 1, Some(2));
    let narrow = shell::<f32>(&t, &ms, 1, Some(2));
    agree(&narrow, &wide, "weighted derivative");
}
