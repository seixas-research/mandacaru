//! The noncollinear point reduction (`noncollinear_gga`) in float32 against float64, over the
//! points of `noncollinear_point_digest.rs` that visit its regimes. The float32 reduction holds
//! its fields, its thresholds and its partials in float32 (`GridReal::FLOOR` and the other
//! per-type constants); this test measures the distance from float64 and fails only where the
//! reduction errors where float64 does not, or returns a number that is not finite.
use mandacaru_models::noncollinear_gga::{self as gga, Fields, Partials, Semilocal};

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

fn point(s: &mut Stream, n: f64, mu: f64, g: f64, h: f64) -> Fields {
    Fields {
        n,
        m: s.vector(mu),
        grad_n: s.vector(g),
        grad_m: std::array::from_fn(|_| s.vector(h)),
    }
}

fn narrow(f: &Fields) -> Fields<f32> {
    Fields::from_array(f.to_array().map(|v| v as f32))
}

/// The largest difference of the 17 numbers, over the largest of them in float64.
fn distance(a: &Partials<f32>, b: &Partials) -> f64 {
    let mut wide: Vec<f64> = a.to_array().iter().map(|&v| f64::from(v)).collect();
    wide.push(f64::from(a.energy));
    let mut exact = b.to_array().to_vec();
    exact.push(b.energy);
    let scale = exact.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-30);
    wide.iter()
        .zip(&exact)
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

fn report(name: &str) {
    let point_function = Semilocal::new(name, false).unwrap();
    let mut s = Stream(21);
    let (mut evaluate, mut slope, mut series) = (0f64, 0f64, 0f64);
    let mut worst = (0usize, 0usize, 0usize);
    let mut count = 0;
    let mut configs = vec![
        (0.8, 0.5, 0.2, 0.15),
        (0.05, 0.01, 0.01, 0.005),
        (0.3, 0.29, 0.05, 0.04),
    ];
    for mu in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-5, 1e-7] {
        for h in [4e-2, 1e-2, 4e-3, 1e-3, 4e-4, 4e-5, 4e-7] {
            configs.push((0.3, mu, 0.05, h));
        }
    }
    for (n, mu, g, h) in configs {
        for _ in 0..3 {
            let fields = point(&mut s, n, mu, g, h);
            let change = point(&mut s, 0.02, 0.01, 0.005, 0.004);
            let (narrowed, shift) = (narrow(&fields), narrow(&change));
            let Ok(reference) = gga::evaluate(&point_function, &fields) else {
                continue;
            };
            let low = gga::evaluate(&point_function, &narrowed)
                .unwrap_or_else(|e| panic!("float32 evaluate failed at {fields:?}: {e}"));
            assert!(low.to_array().iter().all(|v| v.is_finite()));
            let d = distance(&low, &reference);
            if d > evaluate {
                evaluate = d;
                worst.0 = count;
            }
            if let Ok((value, wide)) = gga::directional(&point_function, &fields, &change) {
                let (_, narrow) = gga::directional(&point_function, &narrowed, &shift)
                    .unwrap_or_else(|e| panic!("float32 directional failed at {fields:?}: {e}"));
                let _ = value;
                let d = distance(&narrow, &wide);
                if d > slope {
                    slope = d;
                    worst.1 = count;
                }
            }
            if let Ok(wide) = gga::second_change(&point_function, &fields, &change) {
                let narrow = gga::second_change(&point_function, &narrowed, &shift)
                    .unwrap_or_else(|e| panic!("float32 second_change failed at {fields:?}: {e}"));
                let d = distance(&narrow, &wide);
                if d > series {
                    series = d;
                    worst.2 = count;
                }
            }
            count += 1;
        }
    }
    println!(
        "FLOAT32 {name}: points {count} evaluate {evaluate:.2e} (at {}) directional {slope:.2e} \
         (at {}) second_change {series:.2e} (at {})",
        worst.0, worst.1, worst.2
    );
}

#[test]
fn the_float32_lda_reduction_reports_its_distance_from_float64() {
    report("lda");
}

#[test]
fn the_float32_pbe_reduction_reports_its_distance_from_float64() {
    report("pbe");
}

#[test]
fn the_float32_hybrid_semilocal_reduction_reports_its_distance_from_float64() {
    report("hse06");
}

/// The tail of a magnetic state at float32: densities from 1e-1 down to 1e-12 with moments from
/// half the density down to a thousandth of it, gradients of the size of the fields. Float32
/// once returned an infinite flux at `n` 1e-9 to 3e-8 with `|m| / n` 1e-2, where the second
/// change `kappa (s' - s / x) / x^2` overflowed for `x` near 4e-18 (a noncollinear PBE crystal
/// then stopped after four SCF iterations); float64 is finite at every point. Fails where
/// float32 errors or is not finite where float64 is neither.
#[test]
fn the_float32_pbe_reduction_is_finite_in_the_tail_of_a_magnetic_state() {
    let point_function = Semilocal::new("pbe", false).unwrap();
    let mut s = Stream(5);
    let (mut count, mut evaluate, mut series) = (0, 0f64, 0f64);
    for e in 1..=24 {
        let n = 10f64.powf(-0.5 * f64::from(e));
        for ratio in [0.5, 0.1, 3e-2, 1e-2, 3e-3, 1e-3] {
            for _ in 0..4 {
                let fields = point(&mut s, n, ratio * n, n, ratio * n);
                let change = point(&mut s, 0.1 * n, 0.05 * n, 0.1 * n, 0.05 * n);
                let (narrowed, shift) = (narrow(&fields), narrow(&change));
                if let Ok(reference) = gga::evaluate(&point_function, &fields) {
                    let low = gga::evaluate(&point_function, &narrowed)
                        .unwrap_or_else(|e| panic!("float32 evaluate failed at {fields:?}: {e}"));
                    assert!(
                        low.to_array().iter().all(|v| v.is_finite()),
                        "float32 evaluate is not finite at {fields:?}"
                    );
                    evaluate = evaluate.max(distance(&low, &reference));
                }
                if let Ok(wide) = gga::second_change(&point_function, &fields, &change) {
                    let low = gga::second_change(&point_function, &narrowed, &shift)
                        .unwrap_or_else(|e| {
                            panic!("float32 second_change failed at {fields:?}: {e}")
                        });
                    assert!(
                        low.to_array().iter().all(|v| v.is_finite()),
                        "float32 second_change is not finite at {fields:?}"
                    );
                    series = series.max(distance(&low, &wide));
                }
                count += 1;
            }
        }
    }
    println!("FLOAT32 pbe tail: points {count} evaluate {evaluate:.2e} second_change {series:.2e}");
}
