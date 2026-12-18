//! The plane-wave sphere of a k-point (`mandacaru_math::wave_sphere`): the count against the
//! volume of the sphere, closure under the lattice's point group, the transfer into an FFT box at
//! both precisions, the plane-wave convention against the FFT, and the refusal of a box that is
//! too small.
use mandacaru_math::{fft::Fft3, random::Rng, wave_sphere::WaveSphere, Context, Real};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;
use std::{collections::HashSet, f64::consts::PI};

fn context() -> Context {
    Context::new(Some(2), 256 << 20).unwrap()
}

fn cube(a: f64) -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(a, a, a))
}

#[test]
fn the_count_of_plane_waves_approaches_the_volume_of_the_cutoff_sphere() {
    let ctx = context();
    let cell = cube(12.);
    let volume = 12f64.powi(3);
    let mut previous = f64::INFINITY;
    for (cutoff, shape) in [(6., 20), (12., 26), (24., 36)] {
        for k in [[0.; 3], [0.1, -0.2, 0.05]] {
            let sphere = WaveSphere::new(&ctx, &cell, k, cutoff, [shape; 3]).unwrap();
            let radius = (2. * cutoff).sqrt();
            let weyl = volume * radius.powi(3) / (6. * PI * PI);
            let error = (sphere.len() as f64 / weyl - 1.).abs();
            println!(
                "E = {cutoff}, k = {k:?}: {} plane waves, Weyl {weyl:.1}, error {error:.4}",
                sphere.len()
            );
            assert!(error < 0.04, "{error}");
            if k == [0.; 3] {
                assert!(
                    error < previous + 0.01,
                    "the count must approach the volume"
                );
                previous = error;
            }
        }
    }
}

#[test]
fn the_set_at_gamma_is_closed_under_the_cubes_point_group_even_on_a_shell() {
    let ctx = context();
    let a = 9.;
    // The cutoff lies exactly on the shell |g|^2 = 9: 123 integer vectors with |g|^2 <= 9.
    let on_shell = 0.5 * (2. * PI / a).powi(2) * 9.;
    for stretch in [[1.; 3], [1. + 3e-7, 1. - 2e-7, 1. + 1e-7]] {
        let cell = Matrix3::from_diagonal(&Vector3::new(
            a * stretch[0],
            a * stretch[1],
            a * stretch[2],
        ));
        let sphere = WaveSphere::new(&ctx, &cell, [0.; 3], on_shell, [16; 3]).unwrap();
        let set: HashSet<[i32; 3]> = sphere.vectors().iter().copied().collect();
        assert_eq!(set.len(), sphere.len(), "no vector twice");
        assert_eq!(sphere.len(), 123, "stretch {stretch:?}");
        assert_eq!(sphere.vectors()[0], [0, 0, 0]);
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for g in sphere.vectors() {
            for p in perms {
                for signs in 0..8 {
                    let image = [0, 1, 2].map(|i| {
                        let s = if signs >> i & 1 == 1 { -1 } else { 1 };
                        s * g[p[i]]
                    });
                    assert!(set.contains(&image), "{g:?} -> {image:?} is missing");
                }
            }
        }
    }
    // Just below the shell nothing of it is kept.
    let below = WaveSphere::new(&ctx, &cube(a), [0.; 3], on_shell * 0.99, [16; 3]).unwrap();
    assert_eq!(below.len(), 123 - 30);
}

fn block<T: Real>(rng: &mut Rng, count: usize) -> Vec<Complex<T>> {
    (0..count)
        .map(|_| Complex::new(T::constant(rng.normal()), T::constant(rng.normal())))
        .collect()
}

fn round_trip<T: Real>() {
    let ctx = context();
    let cell = Matrix3::new(10., 1., 0., 0., 11., 0.5, 0.3, 0., 9.);
    let shape = [24, 25, 20];
    let sphere = WaveSphere::new(&ctx, &cell, [0.2, -0.1, 0.3], 5., shape).unwrap();
    let (bands, n) = (3, sphere.len());
    let mut rng = Rng(7);
    let coefficients = block::<T>(&mut rng, bands * n);
    let mut boxes = vec![Complex::new(T::ZERO, T::ZERO); bands * sphere.box_len()];
    sphere.scatter(bands, &coefficients, &mut boxes).unwrap();
    // Everything outside the sphere is zero, and the box holds the coefficients where told.
    let occupied: HashSet<usize> = sphere.box_index().iter().copied().collect();
    assert_eq!(occupied.len(), n, "no two vectors share a box point");
    for band in 0..bands {
        for (i, v) in boxes[band * sphere.box_len()..(band + 1) * sphere.box_len()]
            .iter()
            .enumerate()
        {
            if !occupied.contains(&i) {
                assert!(v.re == T::ZERO && v.im == T::ZERO);
            }
        }
    }
    let mut back = vec![Complex::new(T::ZERO, T::ZERO); bands * n];
    sphere.gather(bands, &boxes, &mut back).unwrap();
    assert!(
        back.iter().zip(&coefficients).all(|(a, b)| a == b),
        "gather after scatter"
    );
    // A wrong block length is refused.
    assert!(sphere.gather(bands + 1, &boxes, &mut back).is_err());
    assert!(sphere
        .scatter(bands, &coefficients[1..], &mut boxes)
        .is_err());
    // The same integer set and positions whatever the scalar of the arrays handed out.
    let kinetic64 = sphere.norm_squared::<f64>(&ctx).unwrap();
    let kinetic32 = sphere.norm_squared::<f32>(&ctx).unwrap();
    for (a, b) in kinetic64.as_slice().iter().zip(kinetic32.as_slice()) {
        assert!((a - *b as f64).abs() <= 1e-6 * a.max(1.), "{a} {b}");
    }
    let cartesian = sphere.cartesian::<T>(&ctx).unwrap();
    for (i, w) in cartesian.as_slice().chunks(3).enumerate() {
        let squared = w.iter().fold(T::ZERO, |s, &x| s + x * x).report();
        assert!((squared - kinetic64.as_slice()[i]).abs() <= 1e-5 * squared.max(1.));
    }
}

#[test]
fn gather_after_scatter_is_the_identity_at_both_precisions() {
    round_trip::<f64>();
    round_trip::<f32>();
}

fn convention<T: Real>(tolerance: f64) {
    let ctx = context();
    let cell = Matrix3::new(8., 0.5, 0., 0., 9., 0.4, 0.2, 0., 7.5);
    let shape = [16, 18, 15];
    let k = [0.17, -0.11, 0.23];
    let sphere = WaveSphere::new(&ctx, &cell, k, 2.5, shape).unwrap();
    let n = sphere.len();
    // Two plane waves of the sphere with unit and a phase coefficient.
    let (first, second) = (1, n - 1);
    let mut coefficients = vec![Complex::new(T::ZERO, T::ZERO); n];
    coefficients[first] = Complex::new(T::ONE, T::ZERO);
    coefficients[second] = Complex::new(T::constant(0.3), T::constant(-0.4));
    let mut boxed = vec![Complex::new(T::ZERO, T::ZERO); sphere.box_len()];
    sphere.scatter(1, &coefficients, &mut boxed).unwrap();
    let mut fft = Fft3::<T>::new(&ctx, shape).unwrap();
    fft.transform(&mut boxed, true).unwrap();
    // The inverse transform carries 1/N: u(r_j) = N x box.
    let total = sphere.box_len() as f64;
    let wave = |g: &[i32; 3], r: &Vector3<f64>| {
        let reciprocal = 2. * PI * cell.try_inverse().unwrap().transpose();
        let q = Vector3::from(k) + reciprocal * Vector3::new(g[0] as f64, g[1] as f64, g[2] as f64);
        let phase = q.dot(r);
        (phase.cos(), phase.sin())
    };
    let mut worst = 0f64;
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for l in 0..shape[2] {
                let r = cell
                    * Vector3::new(
                        i as f64 / shape[0] as f64,
                        j as f64 / shape[1] as f64,
                        l as f64 / shape[2] as f64,
                    );
                let (c1, s1) = wave(&sphere.vectors()[first], &r);
                let (c2, s2) = wave(&sphere.vectors()[second], &r);
                // psi(r) = exp(i k.r) u(r) = sum_g c_g exp(i (k + G).r)
                let want = Complex::new(c1 + 0.3 * c2 + 0.4 * s2, s1 + 0.3 * s2 - 0.4 * c2);
                let u = boxed[(i * shape[1] + j) * shape[2] + l];
                let phase = Vector3::from(k).dot(&r);
                let (ck, sk) = (phase.cos(), phase.sin());
                let (ur, ui) = (u.re.report() * total, u.im.report() * total);
                let got = Complex::new(ur * ck - ui * sk, ur * sk + ui * ck);
                worst = worst.max((got - want).norm());
            }
        }
    }
    println!(
        "{}: plane waves against the FFT {worst:.2e}",
        T::PRECISION.name()
    );
    assert!(worst < tolerance, "{worst:e}");
}

#[test]
fn a_scattered_plane_wave_transforms_to_the_exponential_on_the_grid_points() {
    convention::<f64>(1e-11);
    convention::<f32>(2e-5);
}

#[test]
fn the_order_is_by_shell_and_the_same_on_every_build() {
    let ctx = context();
    let cell = cube(10.);
    let a = WaveSphere::new(&ctx, &cell, [0.1, 0.2, 0.3], 4., [24; 3]).unwrap();
    let b = WaveSphere::new(&ctx, &cell, [0.1, 0.2, 0.3], 4., [26; 3]).unwrap();
    assert_eq!(
        a.vectors(),
        b.vectors(),
        "the order does not depend on the box"
    );
    let kinetic = a.norm_squared::<f64>(&ctx).unwrap();
    let slack = 1e-5 * (2. * 4f64).sqrt();
    // Lengths never decrease by more than the shell tolerance along the layout.
    for w in kinetic.as_slice().windows(2) {
        assert!(w[1].sqrt() >= w[0].sqrt() - slack);
    }
    // Every kept vector is inside the cutoff to the shell's own spread.
    let limit = (2. * 4f64).sqrt() + 4. * slack;
    assert!(kinetic.as_slice().iter().all(|k| k.sqrt() <= limit));
    let gamma = WaveSphere::new(&ctx, &cell, [0.; 3], 4., [24; 3]).unwrap();
    assert_eq!(gamma.vectors()[0], [0, 0, 0]);
    assert_eq!(gamma.k(), [0.; 3]);
    assert_eq!(gamma.cutoff(), 4.);
}

#[test]
fn a_box_too_small_for_the_sphere_a_bad_cutoff_or_a_singular_cell_raises() {
    let ctx = context();
    let cell = cube(12.);
    // g reaches 7 at 8 Hartree in a cell of 12 Bohr: 16 points hold up to 7, 15 hold up to 7, 14 up to 6.
    assert!(WaveSphere::new(&ctx, &cell, [0.; 3], 8., [16; 3]).is_ok());
    assert!(WaveSphere::new(&ctx, &cell, [0.; 3], 8., [15; 3]).is_ok());
    let error = WaveSphere::new(&ctx, &cell, [0.; 3], 8., [14, 16, 16]).unwrap_err();
    assert!(error.to_string().contains("too small"), "{error}");
    assert!(WaveSphere::new(&ctx, &cell, [0.; 3], 8., [16, 16, 8]).is_err());
    assert!(WaveSphere::new(&ctx, &cell, [0.; 3], 0., [16; 3]).is_err());
    assert!(WaveSphere::new(&ctx, &cell, [0.; 3], f64::NAN, [16; 3]).is_err());
    assert!(WaveSphere::new(&ctx, &cell, [0.; 3], 8., [16, 0, 16]).is_err());
    assert!(WaveSphere::new(&ctx, &Matrix3::zeros(), [0.; 3], 8., [16; 3]).is_err());
    assert!(WaveSphere::new(&ctx, &cell, [f64::INFINITY, 0., 0.], 8., [16; 3]).is_err());
    assert_eq!(ctx.memory_used(), 0);
}

fn pruned_transform<T: Real>(tolerance: f64) {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    // The box a density needs: twice the reach of the sphere along every axis, an odd axis and a
    // composite one among them, and a cell that is not orthogonal.
    let cell = Matrix3::new(10., 1., 0., 0., 11., 0.5, 0.3, 0., 9.);
    let shape = [36, 35, 30];
    let sphere = WaveSphere::new(&ctx, &cell, [0.2, -0.1, 0.3], 5., shape).unwrap();
    let support = sphere.support();
    assert!(
        support.plane_count() < shape[0],
        "the sphere leaves planes empty"
    );
    let n = sphere.len();
    let mut rng = Rng(11);
    let coefficients = block::<T>(&mut rng, n);
    let mut full = vec![Complex::new(T::ZERO, T::ZERO); sphere.box_len()];
    sphere.scatter(1, &coefficients, &mut full).unwrap();
    let mut pruned = full.clone();
    let mut fft = Fft3::<T>::new(&ctx, shape).unwrap();
    // Going in, every skipped line is zero: the box is the whole transform's, bit for bit.
    fft.transform(&mut full, true).unwrap();
    fft.transform_sphere(&mut pruned, true, support).unwrap();
    assert!(
        full.iter().zip(&pruned).all(|(a, b)| a == b),
        "the pruned inverse transform is the whole one"
    );
    // Coming out, the coefficients of the sphere are those of the whole transform to rounding.
    let mut back_full = full.clone();
    let mut back_pruned = full.clone();
    fft.transform(&mut back_full, false).unwrap();
    fft.transform_sphere(&mut back_pruned, false, support)
        .unwrap();
    let mut want = vec![Complex::new(T::ZERO, T::ZERO); n];
    let mut got = want.clone();
    sphere.gather(1, &back_full, &mut want).unwrap();
    sphere.gather(1, &back_pruned, &mut got).unwrap();
    let worst = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a.re - b.re).report().hypot((a.im - b.im).report()))
        .fold(0., f64::max);
    println!(
        "{}: pruned forward against the whole transform {worst:.2e}",
        T::PRECISION.name()
    );
    assert!(worst < tolerance, "{worst:e}");
}

#[test]
fn a_transform_pruned_to_the_sphere_gives_the_whole_transforms_coefficients() {
    pruned_transform::<f64>(1e-9);
    pruned_transform::<f32>(5e-2);
}
