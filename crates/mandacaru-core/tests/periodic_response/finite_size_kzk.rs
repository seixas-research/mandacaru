//! KZK finite-size LDA: the fit of Kwee, Zhang and Krakauer, PRL 100, 126404 (2008), checked
//! against its own definitions: the Slater exchange prefactor, the Perdew-Zunger correlation in
//! Rydberg and its analytic slope, the continuity of the cubic branch, the designed `1/L^2`
//! cancellation and the `1/L^3` residual, the uniform-gas identity of the correction, and the
//! refusals.
//!
//! Table I (a1..a3, g1..g4) is TO-VERIFY against the paper; the correlation branch has no
//! independent reference (unpinned).
use mandacaru_models::xc::lda_terms;
use mandacaru_periodic::{finite_size::kzk, finite_size::kzk::Fit, finite_size::kzk::Vacuum};
use std::f64::consts::PI;

/// Largest `|got - want| / max(|want|, floor)` seen, asserted against `rel`.
struct Worst {
    label: &'static str,
    rel: f64,
    seen: f64,
}
impl Worst {
    fn new(label: &'static str, rel: f64) -> Self {
        Self {
            label,
            rel,
            seen: 0.0,
        }
    }
    fn check(&mut self, got: f64, want: f64, floor: f64, what: &str) {
        let err = (got - want).abs() / want.abs().max(floor);
        self.seen = self.seen.max(err);
        assert!(
            err <= self.rel,
            "{} {what}: got {got:e}, want {want:e} (rel {err:e})",
            self.label
        );
    }
    fn report(&self) {
        println!(
            "{}: max relative difference {:.3e} (gate {:.0e})",
            self.label, self.seen, self.rel
        );
    }
}

fn open() -> Vacuum {
    Vacuum {
        floor: kzk::DENSITY_FLOOR,
        max_fraction: 1.0,
    }
}
fn cube(l: f64) -> [[f64; 3]; 3] {
    [[l, 0., 0.], [0., l, 0.], [0., 0., l]]
}
fn neumaier(values: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0, 0.0);
    for v in values {
        let t = s + v;
        c += if s.abs() >= v.abs() {
            (s - t) + v
        } else {
            (v - t) + s
        };
        s = t;
    }
    s + c
}
/// Sum of periodic minimum-image Gaussians on an `n^3` grid, normalized to `charge`.
fn blob(n: usize, l: f64, centers: &[[f64; 3]], sigma: f64, charge: f64) -> (Vec<f64>, f64) {
    let h = l / n as f64;
    let wrap = |x: f64, c: f64| (x - c + 0.5 * l).rem_euclid(l) - 0.5 * l;
    let mut rho = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let (x, y, z) = (i as f64 * h, j as f64 * h, k as f64 * h);
                rho.push(
                    centers
                        .iter()
                        .map(|c| {
                            let r2 = wrap(x, c[0]).powi(2)
                                + wrap(y, c[1]).powi(2)
                                + wrap(z, c[2]).powi(2);
                            (-r2 / (2.0 * sigma * sigma)).exp()
                        })
                        .sum::<f64>(),
                );
            }
        }
    }
    let scale = charge / (neumaier(rho.iter().copied()) * h.powi(3));
    rho.iter_mut().for_each(|v| *v *= scale);
    (rho, h.powi(3))
}

#[test]
fn a0_is_the_slater_constant_in_rydberg() {
    // a0 = -2 (3 / (4 pi)) (9 pi / 4)^(1/3) in Rydberg times r_s (the Hartree value is half),
    // derived independently.
    let independent = -2.0 * (3.0 / (4.0 * PI)) * (9.0 * PI / 4.0).cbrt();
    assert!((kzk::a0() - independent).abs() < 1e-14);
    assert!((kzk::a0() + 0.916).abs() < 5e-4);
}

#[test]
fn slater_exchange_is_a0_over_rs() {
    for rs in [1.0_f64, 2.0, 5.0] {
        let density = 3.0 / (4.0 * PI * rs.powi(3));
        let slater = -0.75 * (3.0 / PI).cbrt() * density.cbrt();
        let got = kzk::a0() / rs * kzk::HARTREE_PER_RYDBERG;
        assert!((got - slater).abs() <= 1e-12 * slater.abs());
    }
}

#[test]
fn perdew_zunger_is_rydberg_and_exact() {
    let rs = [0.3_f64, 0.7, 1.5, 2.0, 3.3, 5.0, 8.0, 15.0, 40.0];
    let mut worst = Worst::new("rydberg_pz", 1e-12);
    for &r in &rs {
        let (value, slope) = kzk::pz_correlation_rydberg(r);
        let (_, _, hartree, v) = lda_terms(3.0 / (4.0 * PI * r.powi(3)));
        assert!((value - 2.0 * hartree).abs() <= 1e-14 * value.abs());
        // v_c = e_c - (r_s / 3) de_c / dr_s, in Hartree.
        worst.check(v, 0.5 * (value - r / 3.0 * slope), 1e-300, "native v_c");
        // The relation v_c = e_c - (r_s/3) de_c/dr_s, against a central difference.
        let step = 1e-6 * r;
        let numeric = (kzk::pz_correlation_rydberg(r + step).0
            - kzk::pz_correlation_rydberg(r - step).0)
            / (2.0 * step);
        if (r - 1.0).abs() > 2e-6 {
            assert!(
                (slope - numeric).abs() <= 1e-6 * numeric.abs().max(1e-3),
                "rs {r}"
            );
        }
    }
    worst.report();
    // The derivative of g against a central difference.
    for grs in [0.5_f64, 1.2, 2.5, 4.0, 9.0] {
        let step = 1e-6 * grs;
        let numeric = (kzk::g_function(grs + step) - kzk::g_function(grs - step)) / (2.0 * step);
        let analytic = kzk::g_derivative(grs);
        assert!(
            (analytic - numeric).abs() <= 1e-6 * numeric.abs().max(1e-3),
            "g' at rs {grs}: {analytic} against {numeric}"
        );
    }
}

#[test]
fn boundaries_and_figure_one() {
    for (l, seen) in [(7.5_f64, 3.7_f64), (10.3, 5.0), (18.0, 8.9)] {
        assert!((Fit::new(l).unwrap().gamma - seen).abs() < 0.15, "L {l}");
    }
    let f = Fit::new(12.0_f64).unwrap();
    assert!(f.gamma_h < f.gamma && f.gamma < f.gamma_l);
}

#[test]
fn the_fit_is_consistent_at_every_box_length() {
    let mut worst = Worst::new("by_L", 1e-12);
    for l in [7.5_f64, 10.0, 12.0, 18.0, 30.0] {
        let fit = Fit::new(l).unwrap();
        for value in [fit.alpha, fit.beta, fit.gamma, fit.gamma_h, fit.gamma_l] {
            assert!(value.is_finite(), "L {l}");
        }
        assert!(
            fit.gamma > 0.0 && fit.gamma_h > 0.0 && fit.gamma_l > 0.0,
            "L {l}"
        );
        let rs: Vec<f64> = (1..=24).map(|i| 0.25 * i as f64).collect();
        for &r in &rs {
            // The infinite-box exchange-correlation is the Slater plus the Perdew-Zunger term.
            let infinite = kzk::infinite_exchange_correlation(r);
            let (_, _, hartree, _) = lda_terms(3.0 / (4.0 * PI * r.powi(3)));
            let slater = kzk::a0() / r * kzk::HARTREE_PER_RYDBERG;
            worst.check(infinite, slater + hartree, 1e-300, "e_xc inf");
        }
        assert!((kzk::effective_length(l.powi(3)) - l).abs() < 1e-12 * l);
        let low: Vec<f64> = rs
            .iter()
            .copied()
            .filter(|&r| r <= fit.gamma.min(fit.gamma_h))
            .collect();
        let cancel = kzk::leading_term_cancellation(&low, l).unwrap();
        assert!(cancel < 1e-12, "L {l}: cancellation {cancel:e}");
    }
    worst.report();
}

#[test]
fn designed_cancellation() {
    for l in [7.5_f64, 18.0, 50.0] {
        let gh = Fit::new(l).unwrap().gamma_h;
        let rs: Vec<f64> = (0..40)
            .map(|i| 0.2 + (0.9 * gh - 0.2) * i as f64 / 39.0)
            .collect();
        assert!(kzk::leading_term_cancellation(&rs, l).unwrap() < 1e-10);
    }
    let diff = |l: f64| {
        (Fit::new(l).unwrap().exchange_correlation(2.0) - kzk::infinite_exchange_correlation(2.0))
            .abs()
    };
    let (e10, e50, e250) = (diff(10.0), diff(50.0), diff(250.0));
    assert!((e10 / e50 / 125.0 - 1.0).abs() < 0.02 && (e50 / e250 / 125.0 - 1.0).abs() < 0.02);
    for rs in [0.8_f64, 2.0, 4.0] {
        let inf = kzk::infinite_exchange_correlation(rs);
        assert!(
            (Fit::new(1e6_f64).unwrap().exchange_correlation(rs) - inf).abs() <= 1e-8 * inf.abs()
        );
    }
    // The 1/L^3 scaling after the a1/L^2 cancellation (log-log slope -3).
    for rs in [0.8_f64, 2.0, 4.0] {
        let mut logs = Vec::new();
        for l in [40.0_f64, 80.0, 160.0, 320.0] {
            let d = (Fit::new(l).unwrap().exchange_correlation(rs)
                - kzk::infinite_exchange_correlation(rs))
            .abs();
            logs.push((l.ln(), d.ln()));
        }
        for w in logs.windows(2) {
            let slope = (w[1].1 - w[0].1) / (w[1].0 - w[0].0);
            assert!((slope + 3.0).abs() < 0.02, "rs {rs}: slope {slope}");
        }
    }
}

#[test]
fn cubic_is_continuous_in_value_and_slope() {
    for l in [7.5_f64, 10.0, 12.0, 20.0] {
        let f = Fit::new(l).unwrap();
        let (hv, hs) = f.high_correlation_rydberg(f.gamma_h);
        let (cv, cs) = f.cubic_rydberg(f.gamma_h);
        assert!(
            (hv - cv).abs() <= 1e-12 * hv.abs() && (hs - cs).abs() <= 1e-12 * hs.abs(),
            "gamma_h, L {l}"
        );
        let (zv, zs) = f.cubic_rydberg(f.gamma_l);
        assert!(zv == 0.0 && zs == 0.0, "gamma_l, L {l}");
        for b in [f.gamma_h, f.gamma_l] {
            let (lo, hi) = (
                f.correlation(b * (1.0 - 1e-9)),
                f.correlation(b * (1.0 + 1e-9)),
            );
            assert!((lo - hi).abs() < 1e-9, "value at {b}");
        }
    }
    // Exchange is DISCONTINUOUS at gamma = r_s(N = 2) (a factor ~2.7 at L = 7.5); whether the
    // paper's Eq. (3) does this is TO-VERIFY (see the FS-1 log entry).
    for l in [7.5_f64, 10.0, 12.0, 20.0] {
        let f = Fit::new(l).unwrap();
        let (below, above) = (
            f.exchange(f.gamma * (1.0 - 1e-9)),
            f.exchange(f.gamma * (1.0 + 1e-9)),
        );
        assert!(
            above > below * 0.5 && above.abs() < below.abs(),
            "jump at gamma, L {l}"
        );
    }
}

#[test]
fn branches_beyond_the_boundaries() {
    let f = Fit::new(10.0_f64).unwrap();
    assert_eq!(f.correlation(f.gamma_l * 1.5), 0.0);
    assert!(f.exchange(f.gamma * 3.0).abs() < f.exchange(f.gamma * 1.01).abs());
}

#[test]
fn effective_length_is_the_equal_volume_cube() {
    assert!((kzk::effective_length(27.0_f64) - 3.0).abs() < 1e-14);
    assert!(Fit::new(0.0).is_err() && Fit::new(f64::NAN).is_err() && Fit::new(-1.0).is_err());
}

#[test]
fn cubic_deviation_is_reported() {
    let cubic = kzk::kzk(&[0.05_f64; 8], 1.0, &cube(2.0), 1, open()).unwrap();
    assert!(cubic.cubic_deviation.abs() < 1e-12);
    let slab = [[1., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
    assert!(
        kzk::kzk(&[0.05_f64; 8], 25.0 / 8.0, &slab, 1, open())
            .unwrap()
            .cubic_deviation
            > 0.3
    );
}

#[test]
fn scopes_are_kept_apart() {
    let r = kzk::kzk(&[0.02_f64; 64], 1.0, &cube(4.0), 4, open()).unwrap();
    assert_eq!((r.scope.n_cells, r.scope.volume), (4, 64.0));
    assert!((r.correction_per_cell() - r.correction / 4.0).abs() < 1e-15);
    assert!((r.corrected_energy_per_cell(-2.0) - (-2.0 + r.correction / 4.0)).abs() < 1e-15);
}

#[test]
fn density_identities() {
    let mut identity = Worst::new("uniform identity N(eps_inf - eps_FS)", 1e-12);
    // Uniform gases: the correction of a box is N (eps_inf - eps_FS) at its rs, exactly.
    for (l, n, rs) in [(7.5_f64, 8usize, 1.5_f64), (12.0, 12, 2.0), (12.0, 12, 4.0)] {
        let density = vec![3.0 / (4.0 * PI * rs * rs * rs); n * n * n];
        let r = kzk::kzk(&density, (l / n as f64).powi(3), &cube(l), 1, open()).unwrap();
        let eps =
            kzk::infinite_exchange_correlation(rs) - Fit::new(l).unwrap().exchange_correlation(rs);
        identity.check(r.correction, r.n_electrons * eps, 1e-300, "uniform");
        assert_eq!(r.electrons_below_floor, 0.0);
        assert!((r.length - l).abs() < 1e-12 * l && (r.scope.volume - l * l * l).abs() < 1e-9);
        assert!((r.rs_range.0 - rs).abs() < 1e-12 * rs && (r.rs_range.1 - rs).abs() < 1e-12 * rs);
        assert!(r.cubic_deviation.abs() < 1e-12);
    }
    identity.report();
    // Inhomogeneous densities and a skewed cell: the correction is the difference of the two
    // exchange-correlation energies, per cell it is divided by the cells, and the corrected
    // energy adds it.
    let (blob_rho, blob_dv) = blob(24, 12.0, &[[6.0; 3]], 1.5, 4.0);
    let (two_rho, two_dv) = blob(24, 12.0, &[[5.0, 6.0, 6.0], [7.0, 6.0, 6.0]], 0.8, 2.0);
    let skewed = [[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [0.0, 0.0, 11.0]];
    let n = 16usize;
    for (name, density, dv, cell, cells) in [
        ("gaussian", blob_rho, blob_dv, cube(12.0), 1usize),
        ("two_site", two_rho, two_dv, cube(12.0), 1),
        (
            "skewed",
            vec![3.0 / (4.0 * PI * 8.0); n * n * n],
            990.0 / (n * n * n) as f64,
            skewed,
            2,
        ),
    ] {
        let r = kzk::kzk(&density, dv, &cell, cells, open()).unwrap();
        assert!(r.n_electrons > 0.0 && r.correction.is_finite(), "{name}");
        assert!(
            (r.xc_infinite - r.xc_finite - r.correction).abs() <= 1e-12 * r.correction.abs(),
            "{name}"
        );
        assert!(
            (r.correction_per_cell() - r.correction / cells as f64).abs() < 1e-15,
            "{name}"
        );
        assert!(
            (r.corrected_energy_per_cell(-1.25) - (-1.25 + r.correction / cells as f64)).abs()
                < 1e-15,
            "{name}"
        );
        assert!(r.rs_range.0 <= r.rs_range.1, "{name}");
    }
}

#[test]
fn edge_cases_raise_or_match() {
    let (l, n) = (12.0_f64, 24usize);
    let dv = (l / n as f64).powi(3);
    let base = vec![3.0 / (4.0 * PI * 8.0); n * n * n];
    let run = |rho: &[f64], v: Vacuum| kzk::kzk(rho, dv, &cube(l), 1, v);
    let with = |f: &dyn Fn(&mut Vec<f64>)| {
        let mut rho = base.clone();
        f(&mut rho);
        rho
    };
    // A negative or non-finite density raises and names the node.
    let neg = with(&|r| r[..100].fill(-1e-3));
    assert!(run(&neg, open())
        .unwrap_err()
        .to_string()
        .contains("negative"));
    let nan = with(&|r| r[5] = f64::NAN);
    assert!(run(&nan, open())
        .unwrap_err()
        .to_string()
        .contains("node 5"));
    let inf = with(&|r| r[7] = f64::INFINITY);
    assert!(run(&inf, open())
        .unwrap_err()
        .to_string()
        .contains("node 7"));
    assert!(
        run(&vec![1e-14; base.len()], open()).is_err()
            && run(&vec![-1e-3; base.len()], open()).is_err()
    );
    assert!(run(&vec![0.0; base.len()], open()).is_err());
    // Zero, below and exactly at the floor are vacuum and skipped alike: the three runs give the
    // same correction and the same electron count.
    let mut worst = Worst::new("edge", 1e-12);
    let mut first: Option<(f64, f64)> = None;
    for (key, value) in [
        ("zero_50_points", 0.0),
        ("below_floor_50_points", 5e-13),
        ("exactly_at_floor_50_points", kzk::DENSITY_FLOOR),
    ] {
        let rho = with(&|r| r[..50].fill(value));
        let k = run(&rho, open()).unwrap();
        let (correction, electrons) = *first.get_or_insert((k.correction, k.n_electrons));
        worst.check(k.correction, correction, 1e-300, key);
        // The electron count includes the vacuum nodes' own charge, `50 * value * dv`.
        worst.check(k.n_electrons - 50.0 * value * dv, electrons, 1e-300, key);
        assert!((k.electrons_below_floor - 50.0 * value * dv).abs() <= 1e-18);
        assert!(
            (k.n_electrons - k.electrons_below_floor - neumaier(rho[50..].iter().map(|v| v * dv)))
                .abs()
                < 1e-12
        );
    }
    let blob_case = |sigma, charge, floor| {
        let (rho, dv) = blob(24, 12.0, &[[6.0; 3]], sigma, charge);
        kzk::kzk(
            &rho,
            dv,
            &cube(12.0),
            1,
            Vacuum {
                floor,
                max_fraction: 1.0,
            },
        )
        .unwrap()
    };
    // Raising the floor to 1e-3 turns the blob's tails into vacuum.
    let raised = blob_case(1.5, 4.0, 1e-3);
    assert!(raised.electrons_below_floor > 0.0 && raised.correction.is_finite());
    let vac = blob_case(1.0, 0.3, kzk::DENSITY_FLOOR);
    assert!(vac.correction.is_finite());
    worst.report();
    // The vacuum gate: the bound is an argument with no default; it raises above the measured fraction.
    let fraction = vac.electrons_beyond_gamma_l / vac.n_electrons;
    let (rho, dv2) = blob(24, 12.0, &[[6.0; 3]], 1.0, 0.3);
    let gate = |bound| {
        kzk::kzk(
            &rho,
            dv2,
            &cube(12.0),
            1,
            Vacuum {
                floor: kzk::DENSITY_FLOOR,
                max_fraction: bound,
            },
        )
    };
    assert!(fraction > 0.0 && fraction < 1.0, "fraction {fraction}");
    assert!(gate(fraction * 0.99).is_err() && gate(fraction * 1.01).is_ok());
    let dilute = vec![3.0 / (4.0 * PI * 12f64.powi(3)); base.len()];
    assert!(run(
        &dilute,
        Vacuum {
            floor: 1e-12,
            max_fraction: 0.1
        }
    )
    .is_err());
    assert!(
        (run(&dilute, open()).unwrap().electrons_beyond_gamma_l
            / run(&dilute, open()).unwrap().n_electrons
            - 1.0)
            .abs()
            < 1e-14
    );
}

#[test]
fn inputs_are_validated() {
    let ok = |floor, fraction| Vacuum {
        floor,
        max_fraction: fraction,
    };
    let d = [0.05_f64; 8];
    assert!(kzk::kzk(&d, 1.0, &cube(2.0), 1, ok(1e-12, 1.0)).is_ok());
    for bad in [
        ok(0.0, 1.0),
        ok(f64::NAN, 1.0),
        ok(1e-40, 1.0),
        ok(1e-12, -0.1),
        ok(1e-12, 1.5),
        ok(1e-12, f64::NAN),
    ] {
        assert!(kzk::kzk(&d, 1.0, &cube(2.0), 1, bad).is_err());
    }
    for dv in [0.0, -1.0, f64::NAN, f64::INFINITY, 2.0] {
        assert!(kzk::kzk(&d, dv, &cube(2.0), 1, open()).is_err(), "dv {dv}");
    }
    let flat = [[1., 0., 0.], [2., 0., 0.], [0., 0., 1.]];
    assert!(kzk::kzk(&d, 1.0, &flat, 1, open()).is_err());
    assert!(kzk::kzk(&d, 1.0, &cube(2.0), 0, open()).is_err());
    assert!(kzk::kzk(&[], 1.0, &cube(2.0), 1, open()).is_err());
}

#[test]
fn the_exchange_branch_approaches_the_infinite_gas_as_the_box_grows() {
    // Exchange branch only; the correlation branch is UNPINNED. The finite-size exchange of the
    // r_s = 2 gas converges to its infinite-gas Slater value, with a decreasing miss.
    let e_inf = kzk::a0() / 2.0 * kzk::HARTREE_PER_RYDBERG;
    let slater = -0.75 * (3.0 / PI).cbrt() * (3.0 / (4.0 * PI * 8.0)).cbrt();
    assert!((e_inf - slater).abs() <= 1e-12 * slater.abs());
    let misses: Vec<f64> = [10.0_f64, 14.0, 20.0, 28.0, 40.0]
        .iter()
        .map(|&l| (Fit::new(l).unwrap().exchange(2.0) - e_inf).abs())
        .collect();
    assert!(
        misses.windows(2).all(|w| w[1] < w[0]),
        "the miss does not fall with the box: {misses:?}"
    );
    assert!(misses[4] < 1e-2 * e_inf.abs(), "{misses:?}");
}
