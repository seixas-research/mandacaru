//! The semilocal functionals evaluated on float32 variables (`GridReal::point` of `f32`) against
//! float64 over a sweep of physical points: densities from 1e-9 to 10, spin polarizations up to
//! the fully polarized point, reduced gradients from 0 to 8 and iso-orbital indicators from 0.05
//! to 6. Every point must be finite (the polarization gap and the gradient floor of the float32
//! arithmetic hold), and the worst relative differences are printed. The screened hybrid is
//! swept as well.
use mandacaru_models::{grid_xc::GridReal, Semilocal};
use std::f64::consts::PI;

/// The point `(up, down, uu, ud, dd, tau_up, tau_down)` of total density `rho`, polarization `z`,
/// reduced gradient `s` (a gradient along one axis, the same direction for both spins) and
/// iso-orbital indicator `alpha`.
fn point(rho: f64, z: f64, s: f64, alpha: f64) -> [f64; 7] {
    let (up, dn) = (0.5 * rho * (1. + z), 0.5 * rho * (1. - z));
    let kf = (3. * PI * PI * rho).cbrt();
    let g2 = (2. * s * kf * rho).powi(2);
    let (fu, fd) = (0.5 * (1. + z), 0.5 * (1. - z));
    let tau_unif = 0.3 * (3. * PI * PI).powf(2. / 3.);
    // The Weizsaecker part of each spin channel, `sigma_ss / (8 n_s)`, and the uniform part.
    let tau_of = |n: f64, fraction: f64| {
        if n <= 0. {
            0.
        } else {
            0.5 * (g2 * fraction * fraction / (8. * n) + alpha * tau_unif * (2. * n).powf(5. / 3.))
        }
    };
    [
        up,
        dn,
        fu * fu * g2,
        fu * fd * g2,
        fd * fd * g2,
        tau_of(up, fu),
        tau_of(dn, fd),
    ]
}

/// The relative energy difference, the worst scaled partial difference of float32 against
/// float64 at `values`, and the partial it is of with the two values.
fn difference(kind: Semilocal, values: [f64; 7], rho: f64) -> (f64, f64, (usize, f64, f64)) {
    let (e64, d64) = <f64 as GridReal>::point(kind, values, false).unwrap();
    let (e32, d32) = <f32 as GridReal>::point(kind, values.map(|v| v as f32), false)
        .unwrap_or_else(|error| panic!("{kind:?} at {values:?}: {error}"));
    let (e32, d32) = (f64::from(e32), d32.map(f64::from));
    let energy = if e64.abs() > 1e-300 {
        (e32 - e64).abs() / e64.abs()
    } else {
        0.
    };
    let scale = e64.abs() / rho;
    let mut worst = (0, 0., 0.);
    let mut slope = 0f64;
    for i in 0..7 {
        let scaled = (d32[i] - d64[i]).abs() / (d64[i].abs() + scale);
        if scaled > slope {
            slope = scaled;
            worst = (i, d32[i], d64[i]);
        }
    }
    (energy, slope, worst)
}

#[test]
fn float32_semilocal_functionals_are_finite_and_close_to_float64_over_a_physical_sweep() {
    for kind in [
        Semilocal::Lda,
        Semilocal::Pbe,
        Semilocal::R2scan,
        Semilocal::Hse06,
    ] {
        let (mut worst_energy, mut worst_slope, mut count) = (0f64, 0f64, 0);
        let mut where_worst = ([0.; 4], (0, 0., 0.));
        for rho in [1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1., 10.] {
            for z in [0., 0.3, 0.9, 0.999999, 1.] {
                for s in [0., 0.3, 1., 3., 8.] {
                    for alpha in [0.05, 0.5, 1., 3., 6.] {
                        let (energy, slope, term) = difference(kind, point(rho, z, s, alpha), rho);
                        worst_energy = worst_energy.max(energy);
                        if slope > worst_slope {
                            worst_slope = slope;
                            where_worst = ([rho, z, s, alpha], term);
                        }
                        count += 1;
                    }
                }
            }
        }
        println!(
            "{kind:?}: {count} points, worst relative energy difference {worst_energy:.3e}, \
             worst partial difference (scaled by |d| + |e| / rho) {worst_slope:.3e} at \
             (rho, z, s, alpha) = {:?}, partial {}: float32 {:.6e}, float64 {:.6e}",
            where_worst.0, where_worst.1 .0, where_worst.1 .1, where_worst.1 .2
        );
        assert!(worst_energy < 1e-3, "{kind:?} energy {worst_energy:.3e}");
        // The partials are reported, not bounded: at a fully polarized point the spin scaling's
        // slope depends on the polarization gap the arithmetic regularizes with (1e-12 in float64,
        // 2^-23 in float32), and float64's own partial moves four orders between `z = 1` and
        // `z = 1 - 1e-6`, so the float32 value is a point of that family, not an error of one.
        assert!(
            worst_slope.is_finite(),
            "{kind:?} partials {worst_slope:.3e}"
        );
    }
}
