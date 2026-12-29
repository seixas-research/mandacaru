//! The kernels behind the excited-state energies and analytic gradients of molecules
//! (`molecular::excitations::excited_state`), checked by exact identities:
//!
//! - the third-order change of the XC potential of a collinear functional is that of the
//!   noncollinear layer on a collinear state, quadratic in the direction and totally symmetric;
//! - r2SCAN's third-order change with a kinetic curvature holds the kernel applied to the
//!   curvature, is quadratic in the curve and swaps with the spins;
//! - the noncollinear kernel and its second change turn with the spins (the rotation identities
//!   against the potentials, which fix their size) and are symmetric;
//! - the first-order Fock of a Hartree-Fock reference is the change of its Fock matrix (linear,
//!   so the difference is exact), and the fixed-density contraction is quadratic in the density.
use crate::paw_forces_support;

use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_models::{
    xc_kernel::second_change, xc_kernel::second_change_meta, xc_kernel::MetaChange,
    xc_kernel::MetaKernel, xc_kernel::NoncollinearKernel,
};
use mandacaru_molecular::{
    excitations::gradient::seams, excitations::reference_fock, MeanField, MolecularIntegrals,
};
use nalgebra::DMatrix;
use paw_forces_support::synthetic::{integrals, solve, Method, H2};

/// An irregular H4 (Bohr), two occupied orbitals: the occupied-occupied blocks are not 1 x 1.
const H4: [[f64; 3]; 4] = [
    [0., 0., 0.],
    [1.5, 0., 0.2],
    [3.1, 0.3, 0.],
    [4.4, 1.2, 0.4],
];

#[test]
fn the_third_order_change_is_quadratic_symmetric_and_the_noncollinear_one() {
    third_order_check(&[
        ("lda", 1., false),
        ("lda", -1., false),
        ("pbe", 1., false),
        ("pbe", -1., false),
        ("lda", 1., true),
        ("pbe", -1., true),
    ]);
}

fn third_order_check(cases: &[(&str, f64, bool)]) {
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1],
            vec![[3., 3., 3.]],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.3; 3], false, false).unwrap();
        let n = grid.index.points();
        let shape = |k: usize, center: [f64; 3], width: f64| {
            let r = grid.point(k);
            let d2: f64 = (0..3).map(|a| (r[a] - center[a]).powi(2)).sum();
            (-d2 / width).exp()
        };
        let mut rho = vec![0.; 2 * n];
        for k in 0..n {
            rho[k] = 0.3 * shape(k, [3., 3., 3.], 1.2) + 1e-3;
            rho[n + k] = 0.2 * shape(k, [3.2, 2.9, 3.1], 1.0) + 1e-3;
        }
        for &(name, sign, relativistic) in cases {
            let mut delta = vec![0.; 2 * n];
            for k in 0..n {
                delta[k] = 0.01 * shape(k, [2.6, 3.3, 3.], 0.8);
                delta[n + k] = sign * 0.007 * shape(k, [3.4, 3., 2.8], 0.9);
            }
            let kind = mandacaru_models::Semilocal::parse(name).unwrap();
            let c2 = |direction: &[f64]| -> Vec<f64> {
                second_change(&ctx, &grid, &rho, kind, relativistic, direction)
                    .unwrap()
                    .as_slice()
                    .to_vec()
            };
            let c = c2(&delta);
            let scale = c.iter().fold(0f64, |a, v| a.max(v.abs()));
            assert!(scale > 0., "{name}: no third-order change");
            // Quadratic in the direction.
            let twice: Vec<f64> = delta.iter().map(|x| 2. * x).collect();
            let doubled = c2(&twice);
            let worst = (0..2 * n)
                .map(|k| (doubled[k] - 4. * c[k]).abs())
                .fold(0f64, f64::max);
            assert!(worst < 1e-12 * scale, "{name}: {worst:.3e} of {scale:.3e}");
            // The noncollinear layer on the same collinear state: `(n, 0, 0, n_up - n_dn)`.
            let lift = |x: &[f64]| -> Vec<f64> {
                let mut out = vec![0.; 4 * n];
                for k in 0..n {
                    out[k] = x[k] + x[n + k];
                    out[3 * n + k] = x[k] - x[n + k];
                }
                out
            };
            let kernel =
                NoncollinearKernel::new(&ctx, &grid, &lift(&rho), name, relativistic).unwrap();
            let lifted = kernel.second_change(&ctx, &grid, &lift(&delta)).unwrap();
            let worst = (0..n)
                .map(|k| {
                    let lifted = lifted.as_slice();
                    (lifted[k] - 0.5 * (c[k] + c[n + k]))
                        .abs()
                        .max((lifted[3 * n + k] - 0.5 * (c[k] - c[n + k])).abs())
                })
                .fold(0f64, f64::max);
            println!("{name} (sign {sign}, relativistic {relativistic}): parity miss {worst:.3e} of {scale:.3e}");
            assert!(worst < 1e-7 * scale, "{name}: {worst:.3e} of {scale:.3e}");
            // The trilinear form `<a, D2v[b, d]>` of the third derivative of one energy is
            // symmetric in its three directions.
            let e: Vec<f64> = (0..2 * n)
                .map(|k| {
                    let (s, k) = (k / n, k % n);
                    0.004 * shape(k, [3.1, 2.9 + 0.2 * s as f64, 3.2], 0.9)
                })
                .collect();
            let bilinear = |x: &[f64], y: &[f64]| -> Vec<f64> {
                let sum: Vec<f64> = x.iter().zip(y).map(|(x, y)| x + y).collect();
                let difference: Vec<f64> = x.iter().zip(y).map(|(x, y)| x - y).collect();
                let (p, m) = (c2(&sum), c2(&difference));
                (0..2 * n).map(|k| 0.5 * (p[k] - m[k])).collect()
            };
            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
            let (first, second) = (
                dot(&e, &bilinear(&delta, &delta)),
                dot(&delta, &bilinear(&e, &delta)),
            );
            assert!(first.abs() > 0.);
            assert!(
                (first - second).abs() < 1e-7 * first.abs(),
                "{name}: {first:e} against {second:e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_contraction_is_quadratic_in_the_density() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let state = solve(&base, Method::Ks("lda"), [1, 1]);
        let m = base.m();
        let mut d0 = DMatrix::zeros(m, m);
        d0[(0, 0)] = 1.;
        let t = DMatrix::from_fn(m, m, |p, q| {
            if (p == 0) != (q == 0) {
                0.1 * ((p + q) as f64).sin()
            } else {
                0.
            }
        });
        let g = |k: f64, v: Option<&[f64]>| {
            seams::fixed_with(&base, &state, [&(&d0 + &t * k), &(&d0 + &t * k)], v).unwrap()
        };
        let (_, v0) = g(0., None);
        let at = |k: f64| g(k, Some(&v0)).0;
        let (a, b, c, d) = (at(2.), at(1.), at(0.), at(-1.));
        for (k, (name, _)) in a.iter().enumerate() {
            let third: Vec<f64> = (0..a[k].1.len())
                .map(|i| a[k].1[i] - 3. * b[k].1[i] + 3. * c[k].1[i] - d[k].1[i])
                .collect();
            let worst = third.iter().fold(0f64, |x, v| x.max(v.abs()));
            println!("third difference of {name}: {worst:.3e}");
            assert!(worst < 1e-11, "{name}: {worst:.3e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

// Hartree-Fock (CIS and TDHF): exact exchange is the part of the kernel that sees the imaginary
// (antisymmetric) transition density, the `A - B` channel the semilocal kernels lack.

/// The canonical orbitals' `C^T [F(d + C (v_s + i w_s) C^T) - F(d)] C` of the Hartree-Fock
/// builder, real and imaginary parts (exact: the Fock matrix is linear in the density).
fn hartree_fock_change(
    integrals: &MolecularIntegrals,
    state: &MeanField,
    frame: &DMatrix<f64>,
    v: [&DMatrix<f64>; 2],
    w: [&DMatrix<f64>; 2],
) -> ([DMatrix<f64>; 2], [DMatrix<f64>; 2]) {
    let d = &state.densities[0];
    let change = |s: usize| {
        let (a, b) = (
            frame * v[s] * frame.transpose(),
            frame * w[s] * frame.transpose(),
        );
        DMatrix::from_fn(a.nrows(), a.ncols(), |p, q| C64::new(a[(p, q)], b[(p, q)]))
    };
    let a = reference_fock(integrals, state, &[d + change(0), d + change(1)]).unwrap();
    let b = reference_fock(integrals, state, &[d.clone(), d.clone()]).unwrap();
    let part = |re: bool| {
        [0, 1].map(|s| {
            let f = (&a[s] - &b[s]).map(|z| if re { z.re } else { z.im });
            frame.transpose() * f * frame
        })
    };
    (part(true), part(false))
}

#[test]
fn the_hartree_fock_first_order_fock_of_a_real_and_an_imaginary_change_is_the_builders() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H4, "lda");
        let state = solve(&base, Method::Hf("rhf"), [2, 2]);
        let m = base.m();
        let symmetric =
            DMatrix::from_fn(m, m, |p, q| (((p + 1) * (q + 1)) as f64 * 0.31).sin() * 0.1);
        let symmetric = (&symmetric + symmetric.transpose()) * 0.5;
        let antisymmetric =
            DMatrix::from_fn(m, m, |p, q| ((p * 3 + q * 5) as f64 * 0.17).cos() * 0.1);
        let antisymmetric = (&antisymmetric - antisymmetric.transpose()) * 0.5;
        let zero = DMatrix::zeros(m, m);
        for (label, up, down) in [
            ("same", symmetric.clone(), symmetric.clone()),
            ("opposite", symmetric.clone(), -&symmetric),
        ] {
            let (analytic, second, frame) =
                seams::first_and_second(&base, &state, [&up, &down]).unwrap();
            assert!(second.is_empty());
            let (numeric, _) =
                hartree_fock_change(&base, &state, &frame, [&up, &down], [&zero, &zero]);
            let worst = (0..2)
                .map(|s| (&analytic[s] - &numeric[s]).amax())
                .fold(0f64, f64::max);
            println!(
                "HF real ({label}): |F1 - dF| = {worst:.3e} of {:.3e}",
                analytic[0].amax()
            );
            assert!(
                worst < 1e-10 * analytic[0].amax().max(1.),
                "{label}: {worst:.3e}"
            );
        }
        for (label, up, down) in [
            ("same", antisymmetric.clone(), antisymmetric.clone()),
            ("opposite", antisymmetric.clone(), -&antisymmetric),
        ] {
            let analytic = seams::imaginary_fock(&base, &state, [&up, &down])
                .unwrap()
                .unwrap();
            let frame = seams::first_and_second(&base, &state, [&zero, &zero])
                .unwrap()
                .2;
            let (real, numeric) =
                hartree_fock_change(&base, &state, &frame, [&zero, &zero], [&up, &down]);
            let worst = (0..2)
                .map(|s| (&analytic[s] - &numeric[s]).amax())
                .fold(0f64, f64::max);
            println!(
                "HF imaginary ({label}): |Im F1 - Im dF| = {worst:.3e} of {:.3e}, real part {:.1e}",
                analytic[0].amax(),
                real[0].amax()
            );
            assert!(
                worst < 1e-10 * analytic[0].amax().max(1.),
                "{label}: {worst:.3e}"
            );
            assert!(real[0].amax() < 1e-10);
        }
        // A density-only kernel has no imaginary channel.
        let ks = solve(&base, Method::Ks("lda"), [2, 2]);
        assert!(
            seams::imaginary_fock(&base, &ks, [&antisymmetric, &antisymmetric])
                .unwrap()
                .is_none()
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// r2SCAN's third-order change: the `t^2` coefficients of its three potential parts along a curve
/// of densities, gradients and kinetic densities `tau + t dtau + t^2 tau2` (the curvature of the
/// gauge-invariant kinetic density along an imaginary change), on smooth fields whose iso-orbital
/// indicator stays inside the interpolation's smooth branch: the curvature enters as the kernel
/// applied to `tau2`, the change is quadratic in the curve and swaps with the spins.
#[test]
fn the_meta_third_order_change_holds_the_kernel_and_swaps_with_the_spins() {
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1],
            vec![[3., 3., 3.]],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.4; 3], false, false).unwrap();
        let n = grid.index.points();
        let shape = |k: usize, center: [f64; 3], width: f64| {
            let r = grid.point(k);
            let d2: f64 = (0..3).map(|a| (r[a] - center[a]).powi(2)).sum();
            (-d2 / width).exp()
        };
        let mut rho = vec![0.; 2 * n];
        let mut gradient = vec![0.; 6 * n];
        let mut tau = vec![0.; 2 * n];
        for k in 0..n {
            let r = grid.point(k);
            for (s, (scale, center, width)) in
                [(0.3, [3., 3., 3.], 1.2), (0.2, [3.2, 2.9, 3.1], 1.0)]
                    .into_iter()
                    .enumerate()
            {
                let e = scale * shape(k, center, width);
                rho[s * n + k] = e + 1e-3;
                let mut g2 = 0.;
                for a in 0..3 {
                    let g = -2. * (r[a] - center[a]) / width * e;
                    gradient[(3 * s + a) * n + k] = g;
                    g2 += g * g;
                }
                // Von Weizsacker plus a uniform-gas share: alpha near 0.7.
                tau[s * n + k] = g2 / (8. * rho[s * n + k]) + 2.0 * rho[s * n + k].powf(5. / 3.);
            }
        }
        for sign in [1., -1.] {
            let (mut dn, mut dg, mut dtau, mut tau2) = (
                vec![0.; 2 * n],
                vec![0.; 6 * n],
                vec![0.; 2 * n],
                vec![0.; 2 * n],
            );
            for k in 0..n {
                for s in 0..2 {
                    let f = if s == 0 { 1. } else { sign * 0.7 };
                    let e = shape(k, [2.6 + 0.8 * s as f64, 3.3, 3.], 0.8);
                    dn[s * n + k] = 0.01 * f * e;
                    dtau[s * n + k] = 0.004 * f * e;
                    tau2[s * n + k] = -0.002 * shape(k, [3.1, 3.0, 2.8 + 0.3 * s as f64], 0.9);
                    for a in 0..3 {
                        dg[(3 * s + a) * n + k] = 0.003 * f * e * (a as f64 - 1.);
                    }
                }
            }
            let curve = |dn: &[f64], dg: &[f64], dtau: &[f64], tau2: &[f64]| -> Vec<f64> {
                second_change_meta(&ctx, (&rho, &tau, &gradient), (dn, dg, dtau, tau2))
                    .unwrap()
                    .as_slice()
                    .to_vec()
            };
            let c2 = curve(&dn, &dg, &dtau, &tau2);
            let scale =
                |range: std::ops::Range<usize>| c2[range].iter().fold(0f64, |a, v| a.max(v.abs()));
            let parts = [
                ("local", 0..2 * n),
                ("tau", 2 * n..4 * n),
                ("flux", 4 * n..10 * n),
            ];
            // The kinetic curvature enters through the kernel itself: the `t^2` term of
            // `tau + t dtau + t^2 tau2` is the first-order change along `tau2`.
            let zero = vec![0.; 2 * n];
            let straight = curve(&dn, &dg, &dtau, &zero);
            let kernel = MetaKernel::new(&ctx, &rho, &tau, &gradient).unwrap();
            let mut action = vec![0.; 10 * n];
            {
                let (local, rest) = action.split_at_mut(2 * n);
                let (kin, flux) = rest.split_at_mut(2 * n);
                kernel
                    .apply(
                        &zero,
                        &vec![0.; 6 * n],
                        &tau2,
                        MetaChange {
                            local,
                            tau: kin,
                            flux,
                        },
                    )
                    .unwrap();
            }
            // Quadratic in the curve (`t -> 2 t`), and the spins swap.
            let scaled = |x: &[f64], f: f64| -> Vec<f64> { x.iter().map(|x| f * x).collect() };
            let doubled = curve(
                &scaled(&dn, 2.),
                &scaled(&dg, 2.),
                &scaled(&dtau, 2.),
                &scaled(&tau2, 4.),
            );
            let swap = |x: &[f64], blocks: usize| -> Vec<f64> {
                let size = x.len() / blocks;
                (0..blocks)
                    .flat_map(|b| x[(b ^ 1) * size..((b ^ 1) + 1) * size].iter().copied())
                    .collect()
            };
            // Densities and kinetic densities are `[spin][point]`; gradients `[spin][axis][point]`.
            let swap_gradient =
                |x: &[f64]| -> Vec<f64> { x[3 * n..].iter().chain(&x[..3 * n]).copied().collect() };
            let swapped_reference = second_change_meta(
                &ctx,
                (&swap(&rho, 2), &swap(&tau, 2), &swap_gradient(&gradient)),
                (
                    &swap(&dn, 2),
                    &swap_gradient(&dg),
                    &swap(&dtau, 2),
                    &swap(&tau2, 2),
                ),
            )
            .unwrap();
            let swapped_reference = swapped_reference.as_slice();
            for (part, range) in parts {
                let size = scale(range.clone());
                let curvature = range
                    .clone()
                    .map(|k| (c2[k] - straight[k] - action[k]).abs())
                    .fold(0f64, f64::max);
                let quadratic = range
                    .clone()
                    .map(|k| (doubled[k] - 4. * c2[k]).abs())
                    .fold(0f64, f64::max);
                println!("r2scan {part} (sign {sign}): curvature miss {curvature:.3e}, quadratic {quadratic:.3e} of {size:.3e}");
                assert!(
                    size > 0. && curvature < 1e-10 * size,
                    "{part}: {curvature:.3e} of {size:.3e}"
                );
                assert!(
                    quadratic < 1e-10 * size,
                    "{part}: {quadratic:.3e} of {size:.3e}"
                );
            }
            let size = scale(0..10 * n);
            let spins = [
                (0..n, n..2 * n),
                (n..2 * n, 0..n),
                (2 * n..3 * n, 3 * n..4 * n),
                (4 * n..7 * n, 7 * n..10 * n),
            ];
            let worst = spins
                .iter()
                .flat_map(|(own, other)| own.clone().zip(other.clone()))
                .map(|(a, b)| (c2[a] - swapped_reference[b]).abs())
                .fold(0f64, f64::max);
            assert!(worst < 1e-10 * size, "spin swap: {worst:.3e} of {size:.3e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The spins of `fields` (charge and magnetization, `4 x points`) turned about `axis`:
/// `(0, axis x m)`.
fn turned(fields: &[f64], axis: [f64; 3]) -> Vec<f64> {
    let n = fields.len() / 4;
    let mut out = vec![0.; 4 * n];
    for k in 0..n {
        let m: [f64; 3] = std::array::from_fn(|a| fields[(a + 1) * n + k]);
        for a in 0..3 {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            out[(a + 1) * n + k] = axis[b] * m[c] - axis[c] * m[b];
        }
    }
    out
}

/// The axis the rotation identities turn about.
const AXIS: [f64; 3] = [0.48, -0.6, 0.64];

/// The noncollinear kernel of LDA and PBE, on a magnetization that turns in space, a collinear
/// one, an unpolarized state and states with a symmetry point. The functional is invariant under
/// a turn of the spins, so the kernel along the turned state is the turned potential,
/// `K[axis x m] = axis x B` (which fixes its size against the potential), and it is symmetric,
/// `<a, K b> = <b, K a>`.
#[test]
fn the_noncollinear_kernel_turns_with_the_spins() {
    noncollinear_kernel_gate();
}

/// The potentials of the reduction layer on the grid do not depend on the workers: the
/// points are independent and the energy is summed in point order, so one worker and three give the
/// same bits, for a state that turns in space (the mixture), a collinear one and an unpolarized one
/// (the corner), LDA, PBE and the semilocal part of HSE06.
#[test]
fn the_noncollinear_potentials_are_the_same_bits_on_one_worker_and_on_three() {
    use mandacaru_models::noncollinear_xc;
    let (serial, workers) = (
        Context::new(Some(1), 256 << 20).unwrap(),
        Context::new(Some(3), 256 << 20).unwrap(),
    );
    {
        let geometry = Geometry::new(
            vec![1],
            vec![[3., 3., 3.]],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.4; 3], false, false).unwrap();
        let n = grid.index.points();
        // more points than one block of the loop, so that the blocks are stored in order
        assert!(n > 2048, "{n} points");
        let mut turning = vec![0.; 4 * n];
        let mut collinear = vec![0.; 4 * n];
        let mut unpolarized = vec![0.; 4 * n];
        for k in 0..n {
            let r = grid.point(k);
            let d2 = |c: [f64; 3]| -> f64 { (0..3).map(|a| (r[a] - c[a]).powi(2)).sum() };
            let e =
                0.3 * (-d2([3., 3., 3.]) / 1.2).exp() + 0.2 * (-d2([3.3, 2.8, 3.1]) / 1.0).exp();
            let (theta, phi) = (0.6 + 0.3 * (r[0] - 3.), 0.4 * (r[1] - 3.) + 0.2 * r[2]);
            for state in [&mut turning, &mut collinear, &mut unpolarized] {
                state[k] = e + 1e-3;
            }
            turning[n + k] = 0.5 * e * theta.sin() * phi.cos();
            turning[2 * n + k] = 0.5 * e * theta.sin() * phi.sin();
            turning[3 * n + k] = 0.5 * e * theta.cos();
            for a in 0..3 {
                collinear[(a + 1) * n + k] = 0.5 * e * [1., 2., 2.][a] / 3.;
            }
        }
        for name in ["lda", "pbe", "hse06"] {
            for (label, fields) in [
                ("turning", &turning),
                ("collinear", &collinear),
                ("unpolarized", &unpolarized),
            ] {
                let one = noncollinear_xc::evaluate(&serial, &grid, fields, name, false).unwrap();
                let three =
                    noncollinear_xc::evaluate(&workers, &grid, fields, name, false).unwrap();
                assert_eq!(one.energy, three.energy, "{name} {label}: the energy");
                assert_eq!(
                    one.potentials.as_slice(),
                    three.potentials.as_slice(),
                    "{name} {label}: the potentials"
                );
            }
        }
    }
    assert_eq!(serial.memory_used(), 0);
    assert_eq!(workers.memory_used(), 0);
}

/// Magnetized references with a symmetry point: a charge `1e-3 + 0.3 exp(-d^2 / 1.2)` and a
/// magnetization along `z` of half its bulk, even about the node `(2.8, 2.8, 2.8)` of the 0.4
/// grid, so that the stencil gradient of every channel there is round-off, plus a linear tilt of
/// the charge and of the magnetization along `x` (the two gradients parallel, `omega~` of order
/// one) that sets the gradient of the charge at the node to `tilt` (`0`, `1e-14`, `1e-10`, `1e-6`).
fn symmetric_states(grid: &SpatialGrid) -> Vec<(f64, Vec<f64>)> {
    let n = grid.index.points();
    let centre = [2.8; 3];
    assert!(
        (0..n).any(|k| (0..3).all(|a| (grid.point(k)[a] - centre[a]).abs() < 1e-9)),
        "the centre is not a node of the grid"
    );
    [0., 1e-14, 1e-10, 1e-6]
        .into_iter()
        .map(|tilt| {
            let mut state = vec![0.; 4 * n];
            for k in 0..n {
                let r = grid.point(k);
                let d2: f64 = (0..3).map(|a| (r[a] - centre[a]).powi(2)).sum();
                let bulk = 0.3 * (-d2 / 1.2).exp();
                let slope = tilt * (r[0] - centre[0]);
                state[k] = bulk + 1e-3 + slope;
                state[3 * n + k] = 0.5 * (bulk + slope);
            }
            (tilt, state)
        })
        .collect()
}

fn noncollinear_kernel_gate() {
    use mandacaru_models::noncollinear_xc;
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1],
            vec![[3., 3., 3.]],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.4; 3], false, false).unwrap();
        let n = grid.index.points();
        let shape = |k: usize, center: [f64; 3], width: f64| {
            let r = grid.point(k);
            let d2: f64 = (0..3).map(|a| (r[a] - center[a]).powi(2)).sum();
            (-d2 / width).exp()
        };
        let mut charge = vec![0.; n];
        let mut turning = vec![0.; 4 * n];
        // A collinear reference along (1, 2, 2) / 3.
        let mut collinear = vec![0.; 4 * n];
        for k in 0..n {
            let r = grid.point(k);
            let e = 0.3 * shape(k, [3., 3., 3.], 1.2) + 0.2 * shape(k, [3.3, 2.8, 3.1], 1.0);
            charge[k] = e + 1e-3;
            collinear[k] = charge[k];
            for a in 0..3 {
                collinear[(a + 1) * n + k] = 0.5 * e * [1., 2., 2.][a] / 3.;
            }
            let (theta, phi) = (0.6 + 0.3 * (r[0] - 3.), 0.4 * (r[1] - 3.) + 0.2 * r[2]);
            turning[k] = charge[k];
            turning[n + k] = 0.5 * e * theta.sin() * phi.cos();
            turning[2 * n + k] = 0.5 * e * theta.sin() * phi.sin();
            turning[3 * n + k] = 0.5 * e * theta.cos();
        }
        let mut unpolarized = vec![0.; 4 * n];
        unpolarized[..n].copy_from_slice(&charge);
        let tilted = symmetric_states(&grid);
        // Two general changes.
        let mut general = vec![0.; 4 * n];
        let mut other = vec![0.; 4 * n];
        for k in 0..n {
            general[k] = 0.01 * shape(k, [2.6, 3.3, 3.], 0.8);
            other[k] = 0.007 * shape(k, [3.3, 2.7, 3.2], 0.9);
            for a in 0..3 {
                general[(a + 1) * n + k] = 0.005
                    * shape(k, [2.7 + 0.3 * a as f64, 3.2, 2.9 + 0.2 * a as f64], 0.7)
                    * (a as f64 - 0.8);
                other[(a + 1) * n + k] = 0.004
                    * shape(k, [3.1, 2.8 + 0.2 * a as f64, 3.2], 0.8)
                    * (0.7 - a as f64 * 0.6);
            }
        }
        let rows: Vec<(&str, &str, &Vec<f64>)> = vec![
            ("LDA turning", "lda", &turning),
            ("PBE turning", "pbe", &turning),
            ("PBE collinear", "pbe", &collinear),
            ("LDA unpolarized", "lda", &unpolarized),
            ("PBE unpolarized", "pbe", &unpolarized),
            (
                "PBE symmetry point, gradient of round-off",
                "pbe",
                &tilted[0].1,
            ),
            ("PBE symmetry point, gradient 1e-14", "pbe", &tilted[1].1),
            ("PBE symmetry point, gradient 1e-10", "pbe", &tilted[2].1),
            ("PBE symmetry point, gradient 1e-6", "pbe", &tilted[3].1),
        ];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        for (label, name, state) in rows {
            let kernel = NoncollinearKernel::new(&ctx, &grid, state, name, false).unwrap();
            let mut scratch = kernel.scratch(&ctx).unwrap();
            let mut apply = |change: &[f64]| -> Vec<f64> {
                let mut out = vec![0.; 4 * n];
                kernel
                    .apply(&ctx, &grid, change, &mut out, &mut scratch)
                    .unwrap();
                out
            };
            let potentials = noncollinear_xc::evaluate(&ctx, &grid, state, name, false)
                .unwrap()
                .potentials
                .as_slice()
                .to_vec();
            let found = apply(&turned(state, AXIS));
            let expected = turned(&potentials, AXIS);
            let scale = expected.iter().fold(0f64, |a, v| a.max(v.abs()));
            let worst = found
                .iter()
                .zip(&expected)
                .fold(0f64, |a, (x, y)| a.max((x - y).abs()));
            println!("{label}: turned state misses {worst:.3e} of {scale:.3e}");
            assert!(
                worst < 1e-8 * scale.max(1.),
                "{label}: {worst:.3e} of {scale:.3e}"
            );
            let (forward, backward) =
                (dot(&other, &apply(&general)), dot(&general, &apply(&other)));
            assert!(forward.abs() > 0., "{label}");
            assert!(
                (forward - backward).abs() < 1e-9 * forward.abs(),
                "{label}: {forward:e} against {backward:e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The second change of the noncollinear kernel (`NoncollinearKernel::second_change`) turns with
/// the spins: differentiating `K[x](R delta) = R K[x] delta` along the turn `x -> R x` gives
/// `D2v[axis x m, delta] + K[axis x delta] = axis x K[delta]`, where `D2v[a, b]` is the bilinear
/// third derivative `[c2(a + b) - c2(a - b)] / 2`. Checked at unpolarized and magnetized
/// references, one through a node of `m`, one at a symmetry point, for LDA and PBE.
#[test]
fn the_noncollinear_second_change_turns_with_the_spins() {
    noncollinear_second_change_gate(&["lda", "pbe"]);
}

fn noncollinear_second_change_gate(names: &[&str]) {
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1],
            vec![[3., 3., 3.]],
            [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [0.4; 3], false, false).unwrap();
        let n = grid.index.points();
        let shape = |k: usize, center: [f64; 3], width: f64| {
            let r = grid.point(k);
            let d2: f64 = (0..3).map(|a| (r[a] - center[a]).powi(2)).sum();
            (-d2 / width).exp()
        };
        let mut state = vec![0.; 4 * n];
        let mut delta = vec![0.; 4 * n];
        for k in 0..n {
            state[k] =
                0.3 * shape(k, [3., 3., 3.], 1.2) + 0.2 * shape(k, [3.3, 2.8, 3.1], 1.0) + 1e-3;
            delta[k] = 0.01 * shape(k, [2.6, 3.3, 3.], 0.8);
            for a in 0..3 {
                delta[(a + 1) * n + k] = 0.005
                    * shape(k, [2.7 + 0.3 * a as f64, 3.2, 2.9 + 0.2 * a as f64], 0.7)
                    * (a as f64 - 0.8);
            }
        }
        // A magnetized reference whose axis turns in space, and one whose magnetization passes
        // through zero on the plane x = 3.05 Bohr, between grid planes.
        let mut magnetized = vec![0.; 4 * n];
        let mut node = vec![0.; 4 * n];
        for k in 0..n {
            let r = grid.point(k);
            let bulk = 0.3 * shape(k, [3., 3., 3.], 1.2) + 0.2 * shape(k, [3.3, 2.8, 3.1], 1.0);
            let (theta, phi) = (0.6 + 0.3 * (r[0] - 3.), 0.4 * (r[1] - 3.) + 0.2 * r[2]);
            let axis = [
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            ];
            let signed = ((r[0] - 3.05) / 0.3).tanh();
            magnetized[k] = bulk + 1e-3;
            node[k] = bulk + 1e-3;
            for a in 0..3 {
                magnetized[(a + 1) * n + k] = 0.5 * bulk * axis[a];
                node[(a + 1) * n + k] = 0.5 * bulk * signed * axis[a];
            }
        }
        let tilted = symmetric_states(&grid);
        for (label, reference, unpolarized) in [
            ("unpolarized", &state, true),
            ("magnetized", &magnetized, false),
            ("magnetized through a node", &node, false),
            ("magnetized at a symmetry point", &tilted[0].1, false),
            (
                "magnetized at a symmetry point, gradient 1e-10",
                &tilted[2].1,
                false,
            ),
        ] {
            for &name in names {
                let kernel = NoncollinearKernel::new(&ctx, &grid, reference, name, false).unwrap();
                assert_eq!(kernel.unpolarized(), unpolarized);
                let mut scratch = kernel.scratch(&ctx).unwrap();
                let mut apply = |change: &[f64]| -> Vec<f64> {
                    let mut out = vec![0.; 4 * n];
                    kernel
                        .apply(&ctx, &grid, change, &mut out, &mut scratch)
                        .unwrap();
                    out
                };
                let turn = turned(reference, AXIS);
                let at = |sign: f64| -> Vec<f64> {
                    (0..4 * n).map(|k| turn[k] + sign * delta[k]).collect()
                };
                let (plus, minus) = (
                    kernel.second_change(&ctx, &grid, &at(1.)).unwrap(),
                    kernel.second_change(&ctx, &grid, &at(-1.)).unwrap(),
                );
                let bilinear: Vec<f64> = (0..4 * n)
                    .map(|k| 0.5 * (plus.as_slice()[k] - minus.as_slice()[k]))
                    .collect();
                let turned_kernel = apply(&turned(&delta, AXIS));
                let expected = turned(&apply(&delta), AXIS);
                let scale = expected.iter().fold(0f64, |a, v| a.max(v.abs()));
                let worst = (0..4 * n)
                    .map(|k| (bilinear[k] + turned_kernel[k] - expected[k]).abs())
                    .fold(0f64, f64::max);
                println!("{label} {name}: turned second change misses {worst:.3e} of {scale:.3e}");
                assert!(
                    scale > 0. && worst < 1e-7 * scale.max(1.),
                    "{label} {name}: {worst:.3e} of {scale:.3e}"
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

// The memory of the excited-state force: each test below is one half of the 1.3x rule, run
// alone in a fresh process under `/usr/bin/time -l` on the test binary (not on `cargo`): the
// `energy` half is the SCF and the excitation solve, the `force` half is `excited_state` (the same
// solve and the analytic gradient of the root). Compare the two `maximum resident set size` lines
// of a pair; run: `<binary> --ignored --exact <name>`.
