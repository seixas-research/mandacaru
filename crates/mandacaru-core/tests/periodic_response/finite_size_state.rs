//! The finite-size corrections of a state on a quadrature (`periodic/finite_size`): the
//! connected structure factor of a determinant, the active-space density matrices, and MPC and
//! CCMH of a Gaussian pair of electrons against the analytic `4 pi sigma^2 / Omega`, in float64
//! and float32.

use mandacaru_math::Context;
use mandacaru_periodic::finite_size::{
    ccmh_extrapolate, connected_structure_factor, lit, mpc, mpc_from_hole_energies, reciprocal,
    reciprocal_shells, two_body, FiniteReal,
};
use num_complex::Complex;
use std::f64::consts::PI;

/// Density matrices of the closed-shell determinant of the first `occupied` of `m` orbitals.
fn determinant(m: usize, occupied: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.; m * m];
    for i in 0..occupied {
        d[i * m + i] = 2.;
    }
    let mut g = vec![0.; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    g[((p * m + q) * m + r) * m + s] =
                        d[p * m + r] * d[q * m + s] - 0.5 * d[p * m + s] * d[q * m + r];
                }
            }
        }
    }
    (d, g)
}

/// For a determinant `S_c = 1 - (2 / N) sum_{i, j occupied} |M_ij|^2`: two-electron states
/// cannot tell the index orders of the 2-RDM apart, four electrons do.
#[test]
fn the_connected_structure_factor_of_a_determinant_is_one_less_its_exchange() {
    let (m, occupied) = (4, 2);
    let (d, g) = determinant(m, occupied);
    let transforms: Vec<Complex<f64>> = (0..m * m)
        .map(|k| {
            let x = k as f64;
            Complex::new((1.3 * x + 0.2).sin(), (0.7 * x * x).cos())
        })
        .collect();
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let (values, electrons) = connected_structure_factor(&ctx, &transforms, m, &d, &g).unwrap();
    let mut want = 0.;
    for i in 0..occupied {
        for j in 0..occupied {
            want += transforms[i * m + j].norm_sqr();
        }
    }
    let want = 1. - want * 2. / electrons;
    assert!((values[0] - want).abs() < 1e-12, "{} {want}", values[0]);
}

/// A frozen orbital plus an active determinant is the determinant of both.
#[test]
fn the_active_density_matrices_expand_to_the_whole_determinant() {
    let m = 4;
    let (d, g) = determinant(m, 2);
    let (da, ga) = determinant(2, 1);
    let (full_d, full_g) =
        two_body::expand_active_rdms(m, (&[0], &[1, 2]), (&da, &ga), None).unwrap();
    for (a, b) in full_d.iter().zip(&d).chain(full_g.iter().zip(&g)) {
        assert!((a - b).abs() < 1e-14);
    }
}

/// `(mpc, ccmh)` of two electrons in the Gaussian density of width `sigma` per axis at the middle
/// of a cube of side `l` (Bohr), on a uniform quadrature.
fn gaussian_pair<R: FiniteReal>(l: f64, sigma: f64) -> (f64, f64) {
    let n = (l / 0.3).round() as usize;
    let h = l / n as f64;
    let mut points = Vec::with_capacity(n * n * n);
    let mut orbital = Vec::with_capacity(n * n * n);
    let norm = (2. * PI * sigma * sigma).powf(-0.75);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let r = [i as f64 * h, j as f64 * h, k as f64 * h];
                let r2: f64 = r.iter().map(|x| (x - l / 2.).powi(2)).sum();
                points.push(r.map(lit::<R>));
                orbital.push(Complex::new(
                    lit::<R>(norm * (-r2 / (4. * sigma * sigma)).exp()),
                    R::ZERO,
                ));
            }
        }
    }
    let weights = vec![lit::<R>(h * h * h); points.len()];
    let quad = reciprocal::Quadrature {
        points: &points,
        weights: &weights,
        orbitals: &orbital,
        m: 1,
    };
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let diagonal =
        |x: f64| [[x, 0., 0.], [0., x, 0.], [0., 0., x]].map(|row: [f64; 3]| row.map(lit::<R>));
    let (a, b) = (diagonal(l), diagonal(2. * PI / l));
    let volume: R = lit(l * l * l);
    // One doubly occupied orbital.
    let d = [lit::<R>(2.)];
    let gamma = [lit::<R>(2.)];

    let indices = reciprocal::half_sphere(&a, &b, lit(7.));
    let zero_wave = reciprocal::pair_transforms(&ctx, &quad, &b, &[[0; 3]]).unwrap();
    let rho = reciprocal::pair_transforms(&ctx, &quad, &b, &indices).unwrap();
    let periodic =
        move |g: [R; 3]| lit::<R>(4. * PI) / (volume * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]));
    let (zero, values) =
        reciprocal::kernel_difference::<R>(&ctx, (&a, &b), &indices, 2, &periodic).unwrap();
    let difference =
        reciprocal::difference_tensor(&ctx, (&zero_wave, zero), (&rho, &values), 1).unwrap();
    // The difference alone: the periodic hole energy cancels in `model - periodic`.
    let (p, t, electrons) = mpc::hole_energies(&[R::ZERO], &difference, &d, &gamma, 1).unwrap();
    let v_madelung: R = lit(-2.837_297_479_480_6 / l);
    let mpc = mpc_from_hole_energies(t, p, v_madelung, electrons, 1, volume).unwrap();

    let waves: Vec<[i32; 3]> = (-2..=2)
        .flat_map(|i| (-2..=2).flat_map(move |j| (-2..=2).map(move |k| [i, j, k])))
        .filter(|n| *n != [0; 3])
        .collect();
    let rho = reciprocal::pair_transforms(&ctx, &quad, &b, &waves).unwrap();
    let (s, electrons) = connected_structure_factor(&ctx, &rho, 1, &d, &gamma).unwrap();
    let magnitudes: Vec<R> = waves
        .iter()
        .map(|&n| {
            let g = reciprocal::wave_vector(&b, n);
            (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).root()
        })
        .collect();
    let shells = reciprocal_shells(&magnitudes, &s, 3);
    let ccmh = ccmh_extrapolate(&shells, volume, 1, electrons).unwrap();
    (mpc.correction.report(), ccmh.correction.report())
}

/// Both schemes remove the same self-image term of a localized hole, `4 pi sigma^2 / Omega`, which
/// falls with the volume of the supercell.
#[test]
fn mpc_and_ccmh_of_a_localized_pair_are_the_analytic_image_term() {
    let sigma = 0.8;
    for l in [10.0_f64, 14.0] {
        let exact = 4. * PI * sigma * sigma / (l * l * l);
        let (mpc, ccmh) = gaussian_pair::<f64>(l, sigma);
        assert!((mpc / exact - 1.).abs() < 0.02, "L {l}: mpc {mpc} {exact}");
        assert!(
            (ccmh / exact - 1.).abs() < 0.03,
            "L {l}: ccmh {ccmh} {exact}"
        );
    }
}

#[test]
fn mpc_and_ccmh_run_in_float32() {
    let (sigma, l) = (0.8, 10.0_f64);
    let exact = 4. * PI * sigma * sigma / (l * l * l);
    let (mpc, ccmh) = gaussian_pair::<f32>(l, sigma);
    assert!((mpc / exact - 1.).abs() < 0.05, "mpc {mpc} {exact}");
    assert!((ccmh / exact - 1.).abs() < 0.05, "ccmh {ccmh} {exact}");
}
