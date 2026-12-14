//! The noncollinear meta-GGA point reduction (`noncollinear_meta`) in float32 against float64, over
//! points that visit its regimes (magnetization, gradient split and kinetic split from order one
//! down to round-off, an unpolarized and a collinear point). The float32 reduction holds its
//! fields, its thresholds (`GridReal::META_*`) and its partials in float32; this test prints the
//! distance from float64 of the potentials, the kernel and the second change, and fails where the
//! reduction errors in float32 though it does not in float64, returns a number that is not
//! finite, or leaves its per-type bound.
use mandacaru_models::noncollinear_meta::{self as meta, MetaFields, MetaPartials, R2scan};

struct Stream(u64);
impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
    fn vector(&mut self, scale: f64) -> [f64; 3] {
        std::array::from_fn(|_| scale * self.next())
    }
}

/// A point with a magnetization of size `mu`, a density gradient of size `g`, a magnetization
/// gradient of size `h` and a spin kinetic density of size `t` (relative to `tau_0`).
fn point(s: &mut Stream, n: f64, (mu, g, h, t): (f64, f64, f64, f64)) -> MetaFields {
    let gn = s.vector(g);
    let weizsaecker = (gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2]) / (8. * n);
    let tau = weizsaecker + 0.3 * n.powf(5. / 3.);
    MetaFields {
        n,
        m: s.vector(mu),
        grad_n: gn,
        grad_m: std::array::from_fn(|_| s.vector(h)),
        tau,
        t: s.vector(t * tau),
    }
}

fn narrow(f: &MetaFields) -> MetaFields<f32> {
    MetaFields::from_array(f.to_array().map(|v| v as f32))
}

/// The largest difference over the largest entry of the float64 result.
fn distance(low: &[f32], exact: &[f64]) -> f64 {
    let scale = exact.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-30);
    low.iter()
        .zip(exact)
        .fold(0f64, |m, (x, y)| m.max((f64::from(*x) - y).abs()))
        / scale
}

fn array(p: &MetaPartials) -> Vec<f64> {
    let mut v = vec![p.energy];
    v.extend(p.to_array());
    v
}
fn array32(p: &MetaPartials<f32>) -> Vec<f32> {
    let mut v = vec![p.energy];
    v.extend(p.to_array());
    v
}

fn points() -> Vec<MetaFields> {
    let mut s = Stream(13);
    let mut out = Vec::new();
    // (n, (mu, g, h, t)): the regimes of the quotients and of the kernel's shifted mean.
    let mut configs = vec![
        (0.3, (0.1, 0.05, 0.04, 0.1)),
        (0.8, (0.5, 0.2, 0.15, 0.2)),
        (0.05, (0.01, 0.01, 0.005, 0.1)),
        (0.3, (0.29, 0.05, 0.04, 0.3)),
    ];
    for mu in [3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-6] {
        for (h, t) in [(4e-2, 0.1), (4e-3, 1e-2), (4e-4, 1e-3), (4e-6, 1e-5)] {
            configs.push((0.3, (mu, 0.05, h, t)));
        }
    }
    configs.push((0.3, (1e-10, 0.05, 1e-11, 1e-11)));
    for (n, c) in configs {
        for _ in 0..2 {
            out.push(point(&mut s, n, c));
        }
    }
    // An exactly unpolarized point and an exactly collinear one.
    let gn = s.vector(0.05);
    let g2 = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
    out.push(MetaFields {
        n: 0.4,
        m: [0.; 3],
        grad_n: gn,
        grad_m: [[0.; 3]; 3],
        tau: g2 / 3.2 + 0.1,
        t: [0.; 3],
    });
    out.push(MetaFields {
        n: 0.4,
        m: [0., 0., 0.2],
        grad_n: gn,
        grad_m: [[0., 0., 0.03], [0., 0., -0.02], [0., 0., 0.01]],
        tau: g2 / 3.2 + 0.1,
        t: [0., 0., 0.02],
    });
    out
}

#[test]
fn the_float32_meta_reduction_reports_its_distance_from_float64() {
    let point_function = R2scan;
    let mut s = Stream(17);
    let (mut evaluate, mut kernel, mut second) = (0f64, 0f64, 0f64);
    let mut worst = (0usize, 0usize, 0usize);
    let mut count = 0;
    let (mut above, mut kernel_above, mut unpolarized_second) = (0usize, 0usize, 0f64);
    for (index, fields) in points().into_iter().enumerate() {
        let narrowed = narrow(&fields);
        let change = MetaFields {
            n: 0.02,
            m: s.vector(0.01),
            grad_n: s.vector(0.005),
            grad_m: std::array::from_fn(|_| s.vector(0.004)),
            tau: 0.01,
            t: s.vector(0.005),
        };
        let shift = narrow(&change);
        let tau2 = [0.001, 0.0005, -0.0004, 0.0002];
        let tau2_low = tau2.map(|v| v as f32);
        if let Ok(wide) = meta::evaluate(&point_function, &fields) {
            let low = meta::evaluate(&point_function, &narrowed)
                .unwrap_or_else(|e| panic!("float32 evaluate failed at {fields:?}: {e}"));
            let (low, wide) = (array32(&low), array(&wide));
            assert!(low.iter().all(|v| v.is_finite()));
            let d = distance(&low, &wide);
            if d > evaluate {
                evaluate = d;
                worst.0 = index;
            }
        }
        if let Ok(wide) = meta::hessian(&point_function, &fields) {
            let low = meta::hessian(&point_function, &narrowed)
                .unwrap_or_else(|e| panic!("float32 hessian failed at {fields:?}: {e}"));
            let low: Vec<f32> = low.iter().flatten().copied().collect();
            let wide: Vec<f64> = wide.iter().flatten().copied().collect();
            assert!(low.iter().all(|v| v.is_finite()));
            let d = distance(&low, &wide);
            if d > 1e-2 {
                kernel_above += 1;
            }
            if d > kernel {
                kernel = d;
                worst.1 = index;
            }
        }
        if let Ok(wide) = meta::second_change(&point_function, &fields, &change, tau2) {
            let low = meta::second_change(&point_function, &narrowed, &shift, tau2_low)
                .unwrap_or_else(|e| panic!("float32 second_change failed at {fields:?}: {e}"));
            let (low, wide) = (array32(&low), array(&wide));
            assert!(low.iter().all(|v| v.is_finite()));
            let d = distance(&low, &wide);
            if d > 1e-2 {
                above += 1;
            }
            if fields.m == [0.; 3] {
                unpolarized_second = unpolarized_second.max(d);
            }
            if d > second {
                second = d;
                worst.2 = index;
            }
        }
        count += 1;
    }
    // The potentials hold to float32 rounding amplified by the branch differences (1e-3 of the
    // largest entry). The kernel's spin block is a difference of float32 partials divided by the
    // spin quantities: it holds to a few percent of the largest entry where a spin quantity is
    // below a ten-thousandth of its scale (the shifted mean and the unit vectors there carry
    // `epsilon / ratio`); measured 5e-2 at the worst of 60 points, 5 points above 1e-2 (6 before the float32
    // gradient-noise floor rose to 1e-4 of `n^(4/3)`). The second change at a magnetized point is a
    // central difference of that
    // kernel (`GridReal::META_STEP`): it is finite and runs, and is as far from float64 as
    // printed (above 1e-2 of its largest entry at `above` of the points); only the unpolarized
    // closed form, which takes the third partials, is held to a bound.
    let (eps, evaluate_bound, kernel_bound) = (f64::from(f32::EPSILON), 1e-3, 1e-1);
    println!(
        "FLOAT32 meta: points {count} evaluate {evaluate:.2e} (at {}) hessian {kernel:.2e} (at {}; \
         {kernel_above} points above 1e-2) second_change {second:.2e} (at {}; {above} points above 1e-2) (epsilon {eps:.2e}; bounds \
         evaluate {evaluate_bound:.0e}, hessian {kernel_bound:.0e}, unpolarized second_change \
         {unpolarized_second:.2e} of 1e-3)",
        worst.0, worst.1, worst.2
    );
    assert!(evaluate < evaluate_bound && kernel < kernel_bound && unpolarized_second < 1e-3);
}
