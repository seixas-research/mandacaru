//! `bloch::radial_value` and `bloch::radial_slope` find the interval of a point by stepping from
//! the position an even grid would give; the interval is the one a binary search over the knots
//! returns, whatever the knots. The reference below is that binary search, kept here only to
//! compare against; the values must agree to the last bit, at the knots, an ulp either side of
//! them, between them, and past the ends, on an even grid and on an uneven one.
use mandacaru_kernels::bloch::{radial_slope, radial_value};

/// The interval index of the binary search the kernels used before: the largest `lo <= nb - 2`
/// with `breaks[lo] <= r`.
fn searched(breaks: &[f64], r: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = breaks.len() - 2;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if breaks[mid] <= r {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn reference_value(r: f64, breaks: &[f64], coeffs: &[f64]) -> f64 {
    let lo = searched(breaks, r);
    let c = &coeffs[4 * lo..4 * lo + 4];
    let t = r - breaks[lo];
    ((c[0] * t + c[1]) * t + c[2]) * t + c[3]
}

fn reference_slope(r: f64, breaks: &[f64], coeffs: &[f64]) -> f64 {
    let lo = searched(breaks, r);
    let c = &coeffs[4 * lo..4 * lo + 4];
    let t = r - breaks[lo];
    (3.0 * c[0] * t + 2.0 * c[1]) * t + c[2]
}

fn coefficients(intervals: usize) -> Vec<f64> {
    (0..4 * intervals)
        .map(|i| ((i * 2654435761) % 1000) as f64 / 500.0 - 1.0)
        .collect()
}

fn agree(breaks: &[f64]) {
    let nb = breaks.len();
    let coeffs = coefficients(nb - 1);
    let first = breaks[0];
    let last = breaks[nb - 1];
    let mut probes: Vec<f64> = Vec::new();
    for &b in breaks {
        probes.extend([
            b,
            f64::from_bits(b.to_bits() + 1),
            f64::from_bits(b.to_bits() - 1),
        ]);
        probes.push(b + 0.37 * (last - first) / nb as f64);
    }
    probes.retain(|r| *r >= first && *r <= last);
    for r in probes {
        // `l = 1` keeps the interior branch; `rc` far above the last knot.
        let got = radial_value(r, breaks, &coeffs, nb, last + 1.0, 1);
        let want = reference_value(r, breaks, &coeffs);
        assert_eq!(got.to_bits(), want.to_bits(), "value at {r}");
        let got = radial_slope(r, breaks, &coeffs, nb, last + 1.0, 1);
        let want = reference_slope(r, breaks, &coeffs);
        assert_eq!(got.to_bits(), want.to_bits(), "slope at {r}");
    }
}

#[test]
fn an_even_grid_gives_the_interval_of_the_binary_search() {
    let breaks: Vec<f64> = (0..2001).map(|i| 0.01 + i as f64 * 0.005).collect();
    agree(&breaks);
}

#[test]
fn an_uneven_grid_gives_the_interval_of_the_binary_search() {
    let breaks: Vec<f64> = (0..400)
        .map(|i| {
            let x = i as f64 / 399.0;
            0.02 + 11.0 * x * x * (3.0 - 2.0 * x) + 1e-3 * x
        })
        .collect();
    assert!(breaks.windows(2).all(|w| w[1] > w[0]));
    agree(&breaks);
}

#[test]
fn two_knots_are_one_interval() {
    agree(&[0.5, 2.5]);
}
