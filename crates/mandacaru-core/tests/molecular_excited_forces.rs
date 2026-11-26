//! Excited-state energies and analytic gradients of closed-shell Kohn-Sham PAW-LCAO molecules
//! (`molecular::excitations::excited_state`, `dev_plan/TDDFT_PLAN.md` T7), checked by the
//! engine's own numbers:
//!
//! - the third-order change of the XC potential is the derivative of the kernel's action;
//! - the first-order Fock change of a general symmetric density (occupied-occupied, virtual-virtual
//!   and occupied-virtual blocks) is the derivative of the reference's Fock builder;
//! - the fixed-density contraction at the reference's own densities is the ground-state force, at a
//!   general density the derivative of the energy at fixed raw-AO matrices, and exactly quadratic
//!   in the density term by term;
//! - the relaxed density `Delta + Z` is the field derivative of `omega`;
//! - each explicit part (relaxed, transition, overlap) against nested central differences;
//! - the analytic gradient of `E_0 + omega` against a Richardson central difference of
//!   independently converged excited-state energies on the same fixed grid, on the synthetic
//!   species and on the library's lithium (a partial core);
//! - tracking by transition-density overlap follows a state through a crossing that tracking by
//!   index jumps;
//! - DFT+U (Dudarev and Liechtenstein on the library's copper 3d): the first-order and imaginary
//!   Fock of the shells are the builder's, the explicit derivative along `i T'` is the derivative
//!   of the shells' second change, and the gradient follows reconverged energies;
//! - HSE06: the coupled screened exchange's gradient is its derivative at fixed orbitals, and the
//!   gradient follows reconverged energies on the library's LiH (`pbe-sr`), closed shell and
//!   unrestricted;
//! - r2SCAN: the third-order change of its three potential parts (with the kinetic curvature of
//!   an imaginary change) is the derivative of its kernel, the current-density imaginary Fock is
//!   the complex builder's, and the gradient follows reconverged energies on the synthetic H4 and
//!   the library's LiH (`pbe-sr`), closed shell and unrestricted.
mod paw_forces_support;
mod paw_molecular_support;

use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_models::{
    xc_kernel::second_change, xc_kernel::second_change_meta, xc_kernel::Kernel,
    xc_kernel::MetaChange, xc_kernel::MetaKernel, xc_kernel::NoncollinearKernel,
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
fn the_third_order_change_is_the_derivative_of_the_kernel() {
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
            let c2 = second_change(
                &ctx,
                &grid,
                &rho,
                mandacaru_models::Semilocal::parse(name).unwrap(),
                relativistic,
                &delta,
            )
            .unwrap();
            let apply = |h: f64| {
                let shifted: Vec<f64> = (0..2 * n).map(|k| rho[k] + h * delta[k]).collect();
                let kernel = Kernel::new(
                    &ctx,
                    &grid,
                    &shifted,
                    mandacaru_models::Semilocal::parse(name).unwrap(),
                    relativistic,
                )
                .unwrap();
                let mut out = vec![0.; 2 * n];
                let mut scratch = kernel.scratch(&ctx).unwrap();
                kernel.apply(&grid, &delta, &mut out, &mut scratch).unwrap();
                out
            };
            // dv/dt at t = +-h is v1 +- 2 h c2.
            let fd = |h: f64| -> Vec<f64> {
                let (a, b) = (apply(h), apply(-h));
                (0..2 * n).map(|k| (a[k] - b[k]) / (4. * h)).collect()
            };
            let (coarse, fine) = (fd(2e-3), fd(1e-3));
            let scale = c2.as_slice().iter().fold(0f64, |a, v| a.max(v.abs()));
            let worst = (0..2 * n)
                .map(|k| ((4. * fine[k] - coarse[k]) / 3. - c2.as_slice()[k]).abs())
                .fold(0f64, f64::max);
            println!("{name} (sign {sign}, relativistic {relativistic}): max |c2 - FD| = {worst:.3e} of max |c2| = {scale:.3e}");
            assert!(
                scale > 0. && worst < 1e-6 * scale,
                "{name}: {worst:.3e} of {scale:.3e}"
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

/// The canonical orbitals' `C^T F C` of the Hartree-Fock builder at `d + h C (v_s + i w_s) C^T`:
/// its central difference in `h`, real and imaginary parts (exact: the Fock matrix is linear).
fn hartree_fock_change(
    integrals: &MolecularIntegrals,
    state: &MeanField,
    frame: &DMatrix<f64>,
    v: [&DMatrix<f64>; 2],
    w: [&DMatrix<f64>; 2],
) -> ([DMatrix<f64>; 2], [DMatrix<f64>; 2]) {
    let d = &state.densities[0];
    let change = |s: usize, h: f64| {
        let (a, b) = (
            frame * v[s] * frame.transpose(),
            frame * w[s] * frame.transpose(),
        );
        DMatrix::from_fn(a.nrows(), a.ncols(), |p, q| {
            C64::new(h * a[(p, q)], h * b[(p, q)])
        })
    };
    let fock =
        |h: f64| reference_fock(integrals, state, &[d + change(0, h), d + change(1, h)]).unwrap();
    let (a, b) = (fock(1e-3), fock(-1e-3));
    let part = |re: bool| {
        [0, 1].map(|s| {
            let f = (&a[s] - &b[s]).map(|z| if re { z.re } else { z.im }) / 2e-3;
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

/// r2SCAN's third-order change: the `t^2` coefficients of its three potential parts along a
/// curve of densities, gradients and kinetic densities `tau + t dtau + t^2 tau2` (the curvature of
/// the gauge-invariant kinetic density along an imaginary change) against a Richardson central
/// difference of the kernel's action along the curve's tangent, on smooth fields whose
/// iso-orbital indicator stays inside the interpolation's smooth branch.
#[test]
fn the_meta_third_order_change_is_the_derivative_of_its_kernel() {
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
            let c2 =
                second_change_meta(&ctx, &rho, &tau, &gradient, &dn, &dg, &dtau, &tau2).unwrap();
            // The kernel at x(t), applied to the tangent x'(t) = (dn, dg, dtau + 2 t tau2).
            let apply = |h: f64| {
                let at = |base: &[f64], change: &[f64]| -> Vec<f64> {
                    base.iter().zip(change).map(|(b, c)| b + h * c).collect()
                };
                let kinetic: Vec<f64> = (0..2 * n)
                    .map(|k| tau[k] + h * dtau[k] + h * h * tau2[k])
                    .collect();
                let kernel =
                    MetaKernel::new(&ctx, &at(&rho, &dn), &kinetic, &at(&gradient, &dg)).unwrap();
                let tangent: Vec<f64> = (0..2 * n).map(|k| dtau[k] + 2. * h * tau2[k]).collect();
                let mut out = vec![0.; 10 * n];
                let (local, rest) = out.split_at_mut(2 * n);
                let (kin, flux) = rest.split_at_mut(2 * n);
                kernel
                    .apply(
                        &dn,
                        &dg,
                        &tangent,
                        MetaChange {
                            local,
                            tau: kin,
                            flux,
                        },
                    )
                    .unwrap();
                out
            };
            let fd = |h: f64| -> Vec<f64> {
                let (a, b) = (apply(h), apply(-h));
                (0..10 * n).map(|k| (a[k] - b[k]) / (4. * h)).collect()
            };
            let (coarse, fine) = (fd(2e-3), fd(1e-3));
            for (part, range) in [
                ("local", 0..2 * n),
                ("tau", 2 * n..4 * n),
                ("flux", 4 * n..10 * n),
            ] {
                let scale = c2.as_slice()[range.clone()]
                    .iter()
                    .fold(0f64, |a, v| a.max(v.abs()));
                let worst = range
                    .map(|k| ((4. * fine[k] - coarse[k]) / 3. - c2.as_slice()[k]).abs())
                    .fold(0f64, f64::max);
                println!("r2scan {part} (sign {sign}): max |c2 - FD| = {worst:.3e} of max |c2| = {scale:.3e}");
                assert!(
                    scale > 0. && worst < 1e-6 * scale,
                    "{part}: {worst:.3e} of {scale:.3e}"
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The noncollinear kernel of LDA and PBE (T8) against a Richardson central difference of the
/// spinor Pauli-channel potentials themselves (`noncollinear_xc::evaluate`, the reduction layer
/// of RD3.24): on a magnetization that turns in space, on a collinear one, and on an unpolarized
/// state. The energy is analytic in `m` everywhere (a function of the polynomial invariants), so
/// every row is a derivative, a turning change from an unpolarized reference included (RD3.24
/// NC-2: with a spin axis or a local frame it was not, and that row was printed, not gated). Each
/// row also checks that the potentials are the derivative of the layer's energy (`dE/dt` along
/// the change against a Richardson difference of `E`).
#[test]
fn the_noncollinear_kernel_is_the_derivative_of_the_spinor_potential() {
    noncollinear_kernel_gate(false);
}

/// The potentials of the reduction layer on the grid do not depend on the workers (NC-3b): the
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

fn noncollinear_kernel_gate(hybrid: bool) {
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
        let potential = |name: &str, fields: &[f64]| -> Vec<f64> {
            noncollinear_xc::evaluate(&ctx, &grid, fields, name, false)
                .unwrap()
                .potentials
                .as_slice()
                .to_vec()
        };
        let mut charge = vec![0.; n];
        let mut turning = vec![0.; 4 * n];
        // A collinear reference along (1, 2, 2) / 3: its axis is the transverse response's origin.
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
        // A general change, and one whose magnetization keeps the direction (1, 2, 2) / 3 and sign.
        let (mut general, mut fixed) = (vec![0.; 4 * n], vec![0.; 4 * n]);
        for k in 0..n {
            general[k] = 0.01 * shape(k, [2.6, 3.3, 3.], 0.8);
            fixed[k] = general[k];
            let amplitude = 0.006 * shape(k, [3.2, 3.1, 2.7], 0.9);
            for a in 0..3 {
                general[(a + 1) * n + k] = 0.005
                    * shape(k, [2.7 + 0.3 * a as f64, 3.2, 2.9 + 0.2 * a as f64], 0.7)
                    * (a as f64 - 0.8);
                fixed[(a + 1) * n + k] = amplitude * [1., 2., 2.][a] / 3.;
            }
        }
        let rows: Vec<(&str, &str, &Vec<f64>, &Vec<f64>)> = if hybrid {
            vec![
                ("HSE06 turning", "hse06", &turning, &general),
                (
                    "HSE06 collinear, general change",
                    "hse06",
                    &collinear,
                    &general,
                ),
                (
                    "HSE06 unpolarized, one direction",
                    "hse06",
                    &unpolarized,
                    &fixed,
                ),
                (
                    "HSE06 unpolarized, turning change",
                    "hse06",
                    &unpolarized,
                    &general,
                ),
            ]
        } else {
            vec![
                ("LDA turning", "lda", &turning, &general),
                ("PBE turning", "pbe", &turning, &general),
                ("PBE collinear, general change", "pbe", &collinear, &general),
                ("LDA unpolarized", "lda", &unpolarized, &general),
                (
                    "PBE unpolarized, one direction",
                    "pbe",
                    &unpolarized,
                    &fixed,
                ),
                (
                    "PBE unpolarized, turning change",
                    "pbe",
                    &unpolarized,
                    &general,
                ),
                // The bond midpoint of a molecule: a gradient of round-off or less (`omega~` of
                // order one, which says nothing there). The branch values of the layer differed
                // by less than their own round-off and the first-order Fock of H2 with three
                // electrons missed its finite difference by 7.4e-3 of its scale (RD3.24 NC-2c).
                (
                    "PBE symmetry point, gradient of round-off",
                    "pbe",
                    &tilted[0].1,
                    &general,
                ),
                (
                    "PBE symmetry point, gradient 1e-14",
                    "pbe",
                    &tilted[1].1,
                    &general,
                ),
                (
                    "PBE symmetry point, gradient 1e-10",
                    "pbe",
                    &tilted[2].1,
                    &general,
                ),
                (
                    "PBE symmetry point, gradient 1e-6",
                    "pbe",
                    &tilted[3].1,
                    &general,
                ),
            ]
        };
        if hybrid {
            // The control for the hole function's slope kink where a spin channel's reduced gradient
            // crosses one: the same Richardson stencil on the collinear HSE06 kernel at a collinear
            // state of the same charge and spin density (`n_up/dn = (n +- s) / 2`, `s` the length of
            // the collinear magnetization), moved along the spin change of the first Pauli channel.
            // Printed, not gated: a miss of the rows above that the control shares is the point
            // function's, not the layer's.
            let n_total = collinear[..n].to_vec();
            let spin: Vec<f64> = (0..n)
                .map(|k| {
                    (1..4)
                        .map(|a| collinear[a * n + k].powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            let densities = |t: f64| -> Vec<f64> {
                (0..n)
                    .map(|k| 0.5 * (n_total[k] + t * general[k] + spin[k] + t * general[n + k]))
                    .chain((0..n).map(|k| {
                        0.5 * (n_total[k] + t * general[k] - spin[k] - t * general[n + k])
                    }))
                    .collect()
            };
            let reference = densities(0.);
            let kernel = Kernel::new(
                &ctx,
                &grid,
                &reference,
                mandacaru_models::Semilocal::parse("hse06").unwrap(),
                false,
            )
            .unwrap();
            let mut scratch = kernel.scratch(&ctx).unwrap();
            let spins: Vec<f64> = (0..n)
                .map(|k| 0.5 * (general[k] + general[n + k]))
                .chain((0..n).map(|k| 0.5 * (general[k] - general[n + k])))
                .collect();
            let mut analytic = vec![0.; 2 * n];
            kernel
                .apply(&grid, &spins, &mut analytic, &mut scratch)
                .unwrap();
            let potential = |t: f64| -> Vec<f64> {
                mandacaru_models::xc::evaluate_fields_relativistic(
                    &ctx,
                    &grid,
                    &densities(t),
                    None,
                    None,
                    "hse06",
                    false,
                )
                .unwrap()
                .potentials
                .as_slice()
                .to_vec()
            };
            let central = |h: f64| -> Vec<f64> {
                let (a, b) = (potential(h), potential(-h));
                (0..2 * n).map(|k| (a[k] - b[k]) / (2. * h)).collect()
            };
            let (coarse, fine) = (central(2e-3), central(1e-3));
            let scale = analytic.iter().fold(0f64, |a, v| a.max(v.abs()));
            let worst = (0..2 * n)
                .map(|k| ((4. * fine[k] - coarse[k]) / 3. - analytic[k]).abs())
                .fold(0f64, f64::max);
            println!(
                "control, the collinear HSE06 kernel on a collinear state: max |dv - FD| = {worst:.3e} of max |dv| = {scale:.3e}"
            );
        }
        for (label, name, state, change) in rows {
            let kernel = NoncollinearKernel::new(&ctx, &grid, state, name, false).unwrap();
            let mut scratch = kernel.scratch(&ctx).unwrap();
            let mut analytic = vec![0.; 4 * n];
            kernel
                .apply(&ctx, &grid, change, &mut analytic, &mut scratch)
                .unwrap();
            let central = |h: f64| -> Vec<f64> {
                let at = |t: f64| -> Vec<f64> {
                    potential(
                        name,
                        &(0..4 * n)
                            .map(|k| state[k] + t * change[k])
                            .collect::<Vec<_>>(),
                    )
                };
                let (a, b) = (at(h), at(-h));
                (0..4 * n).map(|k| (a[k] - b[k]) / (2. * h)).collect()
            };
            let (coarse, fine) = (central(2e-3), central(1e-3));
            let scale = analytic.iter().fold(0f64, |a, v| a.max(v.abs()));
            let worst = (0..4 * n)
                .map(|k| ((4. * fine[k] - coarse[k]) / 3. - analytic[k]).abs())
                .fold(0f64, f64::max);
            println!("{label}: max |dv - FD| = {worst:.3e} of max |dv| = {scale:.3e}");
            assert!(
                scale > 0. && worst < 1e-6 * scale,
                "{label}: {worst:.3e} of {scale:.3e}"
            );
            // The potentials are the derivative of the energy of the same layer: `dE/dt = dv sum
            // v . change` against a Richardson central difference of `E(state + t change)` (the
            // grid-level G2, with no sphere and no exact exchange in it).
            let energy_at = |t: f64| -> f64 {
                let fields: Vec<f64> = (0..4 * n).map(|k| state[k] + t * change[k]).collect();
                noncollinear_xc::evaluate(&ctx, &grid, &fields, name, false)
                    .unwrap()
                    .energy
            };
            let at_state = potential(name, state);
            let predicted =
                grid.index.dv() * (0..4 * n).map(|k| at_state[k] * change[k]).sum::<f64>();
            let difference = |h: f64| (energy_at(h) - energy_at(-h)) / (2. * h);
            let measured = (4. * difference(1e-3) - difference(2e-3)) / 3.;
            println!(
                "{label}: dE/dt from the potentials {predicted:+.10e}, from the energy {measured:+.10e}, miss {:.2e}",
                measured - predicted
            );
            assert!(
                (measured - predicted).abs() < 1e-7 * (1. + predicted.abs()),
                "{label}: the potentials are not the derivative of the energy: {predicted} against {measured}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// T8: the second change of the noncollinear kernel at a Kramers-unpolarized reference
/// (`NoncollinearKernel::second_change`) is the derivative of its action along the reference's
/// charge: `d/ds K(f + s e) delta = [c(e + delta) - c(e - delta)] / 2` for a charge change `e`
/// (the reference stays unpolarized) and a change `delta` whose magnetization turns, against
/// Richardson differences of `apply` (LDA, PBE); and at magnetized references whose axis turns in
/// space, one of them through a node of `m`, along a change `e` with magnetization, for LDA and
/// PBE alike (the reduction layer of RD3.24 has no frame: the second change is the exact
/// derivative of the kernel at every reference).
#[test]
fn the_noncollinear_second_change_is_the_derivative_of_its_kernel() {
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
        let (mut e, mut delta) = (vec![0.; 4 * n], vec![0.; 4 * n]);
        for k in 0..n {
            state[k] =
                0.3 * shape(k, [3., 3., 3.], 1.2) + 0.2 * shape(k, [3.3, 2.8, 3.1], 1.0) + 1e-3;
            e[k] = 0.02 * shape(k, [3.2, 2.9, 3.1], 0.9) - 0.01 * shape(k, [2.8, 3.1, 2.9], 0.6);
            delta[k] = 0.01 * shape(k, [2.6, 3.3, 3.], 0.8);
            for a in 0..3 {
                delta[(a + 1) * n + k] = 0.005
                    * shape(k, [2.7 + 0.3 * a as f64, 3.2, 2.9 + 0.2 * a as f64], 0.7)
                    * (a as f64 - 0.8);
            }
        }
        // A magnetized reference whose axis turns in space, moved along a change `e_m` that
        // carries magnetization too.
        // and one whose magnetization passes through zero on the plane x = 3.05 Bohr, between grid
        // planes (the three 1/|m| pieces of the turn cancel as |m| falls).
        let mut magnetized = vec![0.; 4 * n];
        let mut node = vec![0.; 4 * n];
        let mut e_m = e.clone();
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
                e_m[(a + 1) * n + k] = 0.004
                    * shape(k, [3.1, 2.8 + 0.2 * a as f64, 3.2], 0.8)
                    * (0.7 - a as f64 * 0.6);
            }
        }
        let tilted = symmetric_states(&grid);
        for (label, reference, e, unpolarized) in [
            ("unpolarized", &state, &e, true),
            ("magnetized", &magnetized, &e_m, false),
            ("magnetized through a node", &node, &e_m, false),
            ("magnetized at a symmetry point", &tilted[0].1, &e_m, false),
            (
                "magnetized at a symmetry point, gradient 1e-10",
                &tilted[2].1,
                &e_m,
                false,
            ),
        ] {
            for &name in names {
                // The hybrid's hole function is gated at the point level (the weak-gradient
                // classes of `noncollinear_gga_point.rs`); its second change on the grid costs
                // minutes a row.
                if name == "hse06" && label.contains("symmetry point") {
                    continue;
                }
                let kernel = NoncollinearKernel::new(&ctx, &grid, reference, name, false).unwrap();
                assert_eq!(kernel.unpolarized(), unpolarized);
                let change = |x: &[f64], sign: f64| -> Vec<f64> {
                    (0..4 * n).map(|k| e[k] + sign * x[k]).collect()
                };
                let (plus, minus) = (
                    kernel
                        .second_change(&ctx, &grid, &change(&delta, 1.))
                        .unwrap(),
                    kernel
                        .second_change(&ctx, &grid, &change(&delta, -1.))
                        .unwrap(),
                );
                let analytic: Vec<f64> = (0..4 * n)
                    .map(|k| 0.5 * (plus.as_slice()[k] - minus.as_slice()[k]))
                    .collect();
                let action = |s: f64| -> Vec<f64> {
                    let at: Vec<f64> = (0..4 * n).map(|k| reference[k] + s * e[k]).collect();
                    let moved = NoncollinearKernel::new(&ctx, &grid, &at, name, false).unwrap();
                    let mut scratch = moved.scratch(&ctx).unwrap();
                    let mut out = vec![0.; 4 * n];
                    moved
                        .apply(&ctx, &grid, &delta, &mut out, &mut scratch)
                        .unwrap();
                    out
                };
                let central = |h: f64| -> Vec<f64> {
                    let (a, b) = (action(h), action(-h));
                    (0..4 * n).map(|k| (a[k] - b[k]) / (2. * h)).collect()
                };
                // The Richardson pair of steps; a hybrid also takes a finer pair, and the gate is the
                // finest one: its Gauss rule of the small regimes is not smooth in the state where
                // the hole function's slope kink crosses a node, so a coarse step can straddle it.
                let pairs: &[(f64, f64)] = if name == "hse06" {
                    &[(2e-3, 1e-3), (2e-4, 1e-4)]
                } else {
                    &[(2e-3, 1e-3)]
                };
                let scale = analytic.iter().fold(0f64, |a, v| a.max(v.abs()));
                let mut misses = Vec::new();
                for &(wide, narrow) in pairs {
                    let (coarse, fine) = (central(wide), central(narrow));
                    let channel = |c: usize| {
                        (c * n..(c + 1) * n)
                            .map(|k| ((4. * fine[k] - coarse[k]) / 3. - analytic[k]).abs())
                            .fold(0f64, f64::max)
                    };
                    misses = (0..4).map(channel).collect();
                    println!(
                        "{label} {name}: second change of {scale:.3e}, steps {wide:e} and {narrow:e}, misses per channel {misses:?}"
                    );
                }
                assert!(
                    scale > 0. && misses.iter().all(|&w| w < 1e-6 * scale),
                    "{label} {name}: {misses:?} of {scale:.3e}"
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
