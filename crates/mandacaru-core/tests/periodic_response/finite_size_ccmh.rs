//! Tests for Chiesa-Ceperley-Martin-Holzmann (CCMH) finite-size correction (`periodic/finite_size/ccmh.rs`).
//!
//! Validates:
//! - The extrapolated limit of a Gaussian xc hole against its analytic value.
//! - Quadratic regime detection and `reliable` flag.
//! - Shell grouping, input validation and the RPA correction.

use mandacaru_periodic::{
    finite_size::ccmh_extrapolate, finite_size::dipole_images, finite_size::CcmhShell,
    finite_size::LowDimensional, finite_size::StructureFactor,
};

/// In a Gaussian xc hole, `S(k) = 1 - exp(-k^2 a^2 / 4)`, so `S(k) / k^2 -> a^2 / 4` as `k -> 0`
/// and the correction per electron is `2 pi (a^2 / 4) / Omega`. The linear fit in `k^2` over the
/// first cubic shells (`k^2 = (2 pi / L)^2 n`) misses the limit by the curvature,
/// `a^6 / 384 * k^4`, so the miss falls by sixteen for each doubling of the box.
#[test]
fn the_extrapolated_limit_of_a_gaussian_hole_is_its_analytic_value() {
    let a: f64 = 2.0;
    let exact = a * a / 4.0;
    // Squared lengths of the cubic reciprocal shells.
    let squares = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
    ];
    let mut misses = Vec::new();
    for l in [20.0_f64, 40.0, 80.0] {
        let n_e = 8.0;
        let volume = l * l * l;
        let shells: Vec<CcmhShell> = squares
            .iter()
            .take(3)
            .map(|n| {
                let k = 2.0 * std::f64::consts::PI / l * f64::sqrt(*n);
                CcmhShell {
                    k,
                    s: 1.0 - (-k * k * a * a / 4.0).exp(),
                    count: 1,
                }
            })
            .collect();
        let res = ccmh_extrapolate(&shells, volume, 1, n_e).unwrap();
        let x0 = (2.0 * std::f64::consts::PI / l).powi(2);
        let miss = (res.limit - exact).abs();
        assert!(
            miss < 2.0 * a.powi(6) / 384.0 * (3.0 * x0).powi(2),
            "L = {l}: limit {} against {exact}",
            res.limit
        );
        assert!(res.reliable, "L = {l}: the quadratic regime");
        assert!(
            (res.correction_per_electron - 2.0 * std::f64::consts::PI * res.limit / volume).abs()
                < 1e-15
        );
        // The supercell total carries the electron count.
        assert!((res.correction - n_e * res.correction_per_electron).abs() < 1e-14);
        misses.push(miss);
    }
    assert!(
        misses[1] < misses[0] / 8.0 && misses[2] < misses[1] / 8.0,
        "the miss does not fall as k^4: {misses:?}"
    );
    // A box so small that the first shells leave the quadratic regime is flagged.
    let k = |n: f64| 2.0 * std::f64::consts::PI / 4.0 * n.sqrt();
    let small: Vec<CcmhShell> = [1.0, 2.0, 3.0]
        .iter()
        .map(|&n| CcmhShell {
            k: k(n),
            s: 1.0 - (-k(n) * k(n) * a * a / 4.0).exp(),
            count: 1,
        })
        .collect();
    assert!(!ccmh_extrapolate(&small, 64.0, 1, 8.0).unwrap().reliable);
}

#[test]
fn structure_factor_shells_grouping() {
    let kvecs = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let vals = vec![0.1, 0.1, 0.1, 0.25, 0.25];
    let sf = StructureFactor::new(kvecs, vals, 2.0).unwrap();

    let shells = sf.shells(5);
    assert_eq!(shells.len(), 2);
    assert!((shells[0].k - 1.0).abs() < 1e-6);
    assert_eq!(shells[0].count, 3);
    assert!((shells[0].s - 0.1).abs() < 1e-6);

    assert!((shells[1].k - std::f64::consts::SQRT_2).abs() < 1e-6);
    assert_eq!(shells[1].count, 2);
    assert!((shells[1].s - 0.25).abs() < 1e-6);
}

#[test]
fn input_validation_and_errors() {
    assert!(ccmh_extrapolate(&[], 1000.0, 1, 2.0).is_err());
    let bad_shell = [CcmhShell {
        k: 0.0,
        s: 0.1,
        count: 1,
    }];
    assert!(ccmh_extrapolate(&bad_shell, 1000.0, 1, 2.0).is_err());
    let bad_s = [CcmhShell {
        k: 1.0,
        s: f64::NAN,
        count: 1,
    }];
    assert!(ccmh_extrapolate(&bad_s, 1000.0, 1, 2.0).is_err());
    let valid_shell = [CcmhShell {
        k: 1.0,
        s: 0.1,
        count: 1,
    }];
    assert!(ccmh_extrapolate(&valid_shell, -10.0, 1, 2.0).is_err());
    assert!(ccmh_extrapolate(&valid_shell, 1000.0, 0, 2.0).is_err());
    assert!(ccmh_extrapolate(&valid_shell, 1000.0, 1, -2.0).is_err());
}

#[test]
fn a_uniform_orbital_has_no_structure_at_finite_k() {
    // One orbital constant over a 4^3 box of unit volume: psi^2 dv integrates to one and its FFT
    // vanishes off k = 0, so M'(0) = 1 (zero overlap error). Two electrons in it are uncorrelated
    // and uniform: S(k) = 1 for every k != 0.
    use mandacaru_periodic::finite_size::structure_factor;
    use num_complex::Complex64 as C64;
    let ctx = mandacaru_math::Context::new(Some(1), 64 << 20).unwrap();
    let shape = [4usize, 4, 4];
    let points = 64;
    let dv = 1.0 / points as f64;
    let psi = vec![1.0; points];
    let cell = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let a = [C64::new(1., 0.)];
    let out = structure_factor(&ctx, &psi, (shape, dv, &cell), 1, (&a, 1), (&[2.], &[2.])).unwrap();
    assert_eq!(out.values.len(), 26);
    assert!(out.overlap_error < 1e-14 && out.n_electrons == 2.);
    assert!(out.values.iter().all(|s| (s - 1.).abs() < 1e-14));
    assert!((out.magnitudes[0] - (3f64).sqrt() * 2. * std::f64::consts::PI).abs() < 1e-12);
    assert!(structure_factor(&ctx, &psi, (shape, dv, &cell), 1, (&a, 2), (&[2.], &[0.]),).is_err());
}

/// The images of a dipole fluctuation tensor: a chain sums to `zeta(3)`, a square layer to the
/// lattice sum `sum' 1/R^3 = 9.033621683` over `L^3`; isotropic fluctuations leave nothing.
#[test]
fn the_dipole_images_of_a_chain_and_a_layer_are_their_lattice_sums() {
    let l = 7.0_f64;
    let zeta3 = 1.202_056_903_159_594;
    let diagonal = |a: f64, b: f64, c: f64| [[a, 0., 0.], [0., b, 0.], [0., 0., c]];
    let chain = [[l, 0., 0.]];
    let along = dipole_images::<f64>(&diagonal(1.5, 1.0, 1.0), &chain).unwrap();
    assert!((along - zeta3 / l.powi(3)).abs() < 1e-15);
    let across = dipole_images::<f64>(&diagonal(1.0, 1.5, 1.0), &chain).unwrap();
    assert!((across + 0.5 * zeta3 / l.powi(3)).abs() < 1e-15);
    let square = [[l, 0., 0.], [0., l, 0.]];
    let normal = dipole_images::<f64>(&diagonal(1.0, 1.0, 1.5), &square).unwrap();
    let exact = -0.5 * 9.033_621_683 * 0.5 / l.powi(3);
    assert!((normal / exact - 1.0).abs() < 1e-5, "{normal} {exact}");
    for lattice in [&chain[..], &square[..]] {
        let isotropic = dipole_images::<f64>(&diagonal(1.0, 1.0, 1.0), lattice).unwrap();
        assert!(isotropic.abs() < 1e-9, "{isotropic}");
    }
    let narrow = chain.map(|row| row.map(|x| x as f32));
    let single = dipole_images::<f32>(&[[1.5, 0., 0.], [0., 1., 0.], [0., 0., 1.]], &narrow);
    assert!((f64::from(single.unwrap()) / along - 1.0).abs() < 1e-5);
}

/// The tensor read back from its limits along the sampling waves of a skew layer and of a chain
/// has the images of the tensor itself.
#[test]
fn the_low_dimensional_sampling_recovers_the_fluctuation_tensor() {
    let tensor = [[1.4, 0.3, 0.], [0.3, 0.9, 0.], [0., 0., 0.7]];
    for lattice in [vec![[5.0_f64, 0., 0.], [1.5, 4.0, 0.]], vec![[0., 6.0, 0.]]] {
        let sampling = LowDimensional::new(&lattice).unwrap();
        let limits: Vec<f64> = sampling
            .waves
            .iter()
            .map(|k| {
                let k2: f64 = k.iter().map(|x| x * x).sum();
                let quadratic: f64 = (0..3)
                    .map(|i| (0..3).map(|j| k[i] * tensor[i][j] * k[j]).sum::<f64>())
                    .sum();
                quadratic / k2
            })
            .collect();
        let read = sampling.tensor(&limits).unwrap();
        let images = dipole_images(&read, &lattice).unwrap();
        let reference = dipole_images(&tensor, &lattice).unwrap();
        assert!((images - reference).abs() < 1e-12, "{images} {reference}");
    }
}

#[test]
fn the_rpa_correction_is_pi_over_volume_times_the_plasma_frequency() {
    let shells = [
        CcmhShell {
            k: 1.0,
            s: 0.4,
            count: 1,
        },
        CcmhShell {
            k: 2.0,
            s: 1.7,
            count: 1,
        },
    ];
    let out = ccmh_extrapolate(&shells, 800.0, 1, 4.0).unwrap();
    assert_eq!(
        out.rpa_correction,
        2.0 * std::f64::consts::PI * out.rpa_limit / 800.0
    );
    let by_frequency = std::f64::consts::PI / (800.0 * out.plasma_frequency);
    assert!((out.rpa_correction - by_frequency).abs() < 1e-15 * by_frequency);
}
