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

use mandacaru_core::{
    math::SpatialGrid,
    models::xc_kernel::{
        second_change, second_change_meta, Kernel, MetaChange, MetaKernel, NoncollinearKernel,
    },
    molecular::{
        excitations::{
            excitations, excited_state, followed_excited_state, gradient::seams, pick,
            reference_fock, Approximation, Request, Spin,
        },
        hubbard::{MolecularHubbard, MolecularHubbardShell},
        multipoles::position_integrals,
        MeanField, MolecularIntegrals,
    },
    paw::molecular::gradient::hubbard_imaginary_force,
    quantum::C64,
    Context, Geometry, LengthUnit,
};
use nalgebra::DMatrix;
use paw_forces_support::synthetic::{displaced, integrals, options, solve, Method, H2};

fn request(spin: Spin, approximation: Approximation) -> Request {
    let mut r = Request::new(3);
    r.approximation = approximation;
    r.spin = Some(spin);
    r.tolerance = 1e-10;
    r.max_iterations = 400;
    r
}
/// A bent H3+ (Bohr): no symmetry, every component of the gradient nonzero.
const H3: [[f64; 3]; 3] = [[0., 0., 0.], [1.7, 0., 0.3], [0.4, 1.6, -0.5]];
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
            let c2 = second_change(&ctx, &grid, &rho, name, relativistic, &delta).unwrap();
            let apply = |h: f64| {
                let shifted: Vec<f64> = (0..2 * n).map(|k| rho[k] + h * delta[k]).collect();
                let kernel = Kernel::new(&ctx, &grid, &shifted, name, relativistic).unwrap();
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

/// `C^T F C` of the reference's Fock builder at the frame densities `d +- h C V_s C^T`.
fn fock_derivative(
    integrals: &MolecularIntegrals,
    state: &MeanField,
    frame: &DMatrix<f64>,
    v: [&DMatrix<f64>; 2],
) -> [DMatrix<f64>; 2] {
    let d = &state.densities[0];
    let change = |s: usize| (frame * v[s] * frame.transpose()).map(|x| C64::new(x, 0.));
    let fock = |h: f64| {
        let f = reference_fock(
            integrals,
            state,
            &[
                d + change(0) * C64::new(h, 0.),
                d + change(1) * C64::new(h, 0.),
            ],
        )
        .unwrap();
        [0, 1].map(|s| frame.transpose() * f[s].map(|z| z.re) * frame)
    };
    let central = |h: f64| {
        let (a, b) = (fock(h), fock(-h));
        [0, 1].map(|s| (&a[s] - &b[s]) / (2. * h))
    };
    let (coarse, fine) = (central(2e-4), central(1e-4));
    [0, 1].map(|s| (&fine[s] * 4. - &coarse[s]) / 3.)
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

/// `E_0 + omega_root` of independently converged states at a displaced atom.
fn excited_energy(
    base: &MolecularIntegrals,
    functional: &'static str,
    spin: Spin,
    approximation: Approximation,
    root: usize,
    atom: usize,
    axis: usize,
    delta: f64,
) -> f64 {
    let moved = displaced(base, atom, axis, delta);
    let state = solve(&moved, Method::Ks(functional), occupied(base));
    let found = excitations(&moved, &state, &request(spin, approximation)).unwrap();
    state.free_energy() + moved.nuclear + found.energies[root]
}

/// A closed shell of one electron per hydrogen atom, minus the H3+ charge.
fn occupied(base: &MolecularIntegrals) -> [usize; 2] {
    let pairs = base.geometry.numbers().len() / 2;
    [pairs, pairs]
}
fn check(
    label: &str,
    base: &MolecularIntegrals,
    functional: &'static str,
    spin: Spin,
    approximation: Approximation,
    components: &[(usize, usize)],
) {
    let state = solve(base, Method::Ks(functional), occupied(base));
    let excited = excited_state(base, &state, &request(spin, approximation), 0).unwrap();
    let mut worst = 0f64;
    for &(atom, axis) in components {
        let e = |d: f64| excited_energy(base, functional, spin, approximation, 0, atom, axis, d);
        let h = 1e-3;
        let coarse = (e(h) - e(-h)) / (2. * h);
        let fine = (e(0.5 * h) - e(-0.5 * h)) / h;
        let reference = (4. * fine - coarse) / 3.;
        let analytic = excited.gradient.total.as_slice()[3 * atom + axis];
        println!(
            "{label} ({atom}, {axis}): analytic {analytic:.10} FD {reference:.10} diff {:.2e}",
            analytic - reference
        );
        worst = worst.max((analytic - reference).abs());
    }
    for (name, values) in &excited.parts {
        println!(
            "  {name}: {:?}",
            components
                .iter()
                .map(|&(a, x)| values[3 * a + x])
                .collect::<Vec<_>>()
        );
    }
    println!(
        "{label}: omega {:.8} Ha, separation {:.2e}, Z residual {:.1e} in {} iterations, max |dE| {worst:.3e} Ha/Bohr",
        excited.excitation, excited.separation, excited.z_residual, excited.z_iterations
    );
    // 1e-5 eV/A, the ground-state force gates' tolerance.
    assert!(worst < 2e-7, "{label}: {worst:.3e} Ha/Bohr");
}

/// Two perpendicular H2 (Bohr): A along z at y = -2.5 with bond `a`, B along x at y = +2.5 with
/// bond 1.45. Their local sigma -> sigma* singlets are odd under z -> -z (A) and under x -> -x
/// (B), so they do not mix, and A's crosses B's where `a` passes 1.45.
fn crossing_pair(a: f64) -> [[f64; 3]; 4] {
    [
        [0., -2.5, -0.5 * a],
        [0., -2.5, 0.5 * a],
        [-0.725, 2.5, 0.],
        [0.725, 2.5, 0.],
    ]
}

/// `E_0 + omega_root` of independently converged unrestricted states at a displaced atom.
fn unrestricted_energy(
    base: &MolecularIntegrals,
    functional: &'static str,
    particles: [usize; 2],
    approximation: Approximation,
    root: usize,
    (atom, axis, delta): (usize, usize, f64),
) -> f64 {
    let moved = displaced(base, atom, axis, delta);
    let state = moved
        .kohn_sham(functional, particles, true, &options())
        .unwrap();
    assert!(state.converged);
    let mut open = request(Spin::Singlet, approximation);
    open.spin = None;
    let found = excitations(&moved, &state, &open).unwrap();
    state.free_energy() + moved.nuclear + found.energies[root]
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

/// `E_0 + omega_root` of an independently converged Hartree-Fock state at a displaced atom.
fn hartree_fock_energy(
    base: &MolecularIntegrals,
    kind: &'static str,
    particles: [usize; 2],
    request: &Request,
    root: usize,
    (atom, axis, delta): (usize, usize, f64),
) -> f64 {
    let moved = displaced(base, atom, axis, delta);
    let state = solve(&moved, Method::Hf(kind), particles);
    let found = excitations(&moved, &state, request).unwrap();
    state.free_energy() + moved.nuclear + found.energies[root]
}

/// The analytic gradient of a Hartree-Fock excited state against Richardson differences of
/// reconverged energies (2e-7 Ha/Bohr).
fn check_hartree_fock(
    label: &str,
    base: &MolecularIntegrals,
    kind: &'static str,
    particles: [usize; 2],
    request: &Request,
    components: &[(usize, usize)],
) {
    let state = solve(base, Method::Hf(kind), particles);
    let excited = excited_state(base, &state, request, 0).unwrap();
    let mut worst = 0f64;
    for &(atom, axis) in components {
        let e = |d: f64| hartree_fock_energy(base, kind, particles, request, 0, (atom, axis, d));
        let h = 1e-3;
        let coarse = (e(h) - e(-h)) / (2. * h);
        let fine = (e(0.5 * h) - e(-0.5 * h)) / h;
        let reference = (4. * fine - coarse) / 3.;
        let analytic = excited.gradient.total.as_slice()[3 * atom + axis];
        println!(
            "{label} ({atom}, {axis}): analytic {analytic:.10} FD {reference:.10} diff {:.2e}",
            analytic - reference
        );
        worst = worst.max((analytic - reference).abs());
    }
    println!(
        "{label}: omega {:.8} Ha, separation {:.2e}, Z residual {:.1e} in {} iterations, max |dE| {worst:.3e} Ha/Bohr",
        excited.excitation, excited.separation, excited.z_residual, excited.z_iterations
    );
    assert!(worst < 2e-7, "{label}: {worst:.3e} Ha/Bohr");
}

/// The two +U forms on copper's 3d shell (eV).
const DUDAREV: (&str, f64, f64) = ("dudarev", 20., 0.);
const LIECHTENSTEIN: (&str, f64, f64) = ("liechtenstein", 20., 3.);

/// A bent, unequal H-Cu-H anion from the `lda-sr` library (`$MANDACARU_PAW_PATH`; a missing
/// library FAILS) with a +U shell on copper's 3d (a real occupation near 10), and its occupied
/// count per spin. The synthetic hydrogen `d` shell holds about 1e-6 electrons: there the +U
/// part of an excited-state force is 1e-13 Ha/Bohr (measured 2026-11-15), unresolvable. A
/// diatomic's nondegenerate roots carry no antisymmetric shell occupation (sigma to sigma: one
/// `m`), so the molecule is bent (Cs: three `d` components in one irrep).
fn copper_dihydride(
    ctx: &Context,
    (form, u, j): (&str, f64, f64),
) -> (MolecularIntegrals, [usize; 2]) {
    use paw_molecular_support::{analytic_shells, dataset, molecule_with};
    let mut arrays = mandacaru_core::paw::molecular::Arrays::new();
    let copper = dataset::read(ctx, "lda-sr", "Cu");
    let electrons = copper.valence_charge.round() as usize + 3;
    let copper = dataset::species(ctx, &mut arrays, &copper);
    let hydrogen = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "lda-sr", "H"));
    let request = format!(r#"{{"Cu": {{"l": "d", "U": {u}, "J": {j}, "form": "{form}"}}}}"#);
    let integrals = molecule_with(
        ctx,
        &[29, 1, 1],
        &[[8.5, 8.5, 7.6], [8.5, 8.5, 10.4], [10.9, 8.6, 6.3]],
        17.,
        0.5,
        (vec![copper, hydrogen], vec![0, 1, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &[("hubbard", serde_json::Value::String(request))],
    );
    (integrals, [electrons / 2, electrons / 2])
}

fn hubbard_of(integrals: &MolecularIntegrals) -> &MolecularHubbard {
    integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
        .expect("a +U molecule")
}

/// The builder's +U Fock additions (`MolecularHubbard::evaluate_complex`) at the frame spin
/// densities `d + C x_s C^T`, in the canonical orbitals `C` (`frame`).
fn hubbard_builder(
    integrals: &MolecularIntegrals,
    state: &MeanField,
    frame: &DMatrix<f64>,
    x: [&DMatrix<C64>; 2],
) -> [DMatrix<C64>; 2] {
    let c = frame.map(|v| C64::new(v, 0.));
    let densities: Vec<DMatrix<C64>> = (0..2)
        .map(|s| &state.densities[0] + &c * x[s] * c.transpose())
        .collect();
    let (_, focks) = hubbard_of(integrals)
        .evaluate_complex(&integrals.context, &densities)
        .unwrap();
    [0, 1].map(|s| c.transpose() * &focks[s] * &c)
}

/// `d^2 E_U / dt^2` along `D + t i A` of the raw-AO spin matrices `a`: the shells evaluated on the
/// raw projections `q_ao` (exact by three points: the energy is quadratic).
fn hubbard_second_change(integrals: &MolecularIntegrals, a: [&DMatrix<f64>; 2]) -> f64 {
    let hubbard = hubbard_of(integrals);
    let raw = MolecularHubbard {
        form: hubbard.form,
        shells: hubbard
            .shells
            .iter()
            .map(|s| MolecularHubbardShell {
                q: s.q_ao.clone(),
                ..s.clone()
            })
            .collect(),
    };
    let energy = |t: f64| {
        let d: Vec<DMatrix<C64>> = a.iter().map(|a| a.map(|v| C64::new(0., t * v))).collect();
        raw.evaluate_complex(&integrals.context, &d).unwrap().0
    };
    energy(1.) + energy(-1.) - 2. * energy(0.)
}

/// `E_0 + omega_root` of independently converged +U states at a displaced atom.
fn hubbard_check(
    label: &str,
    functional: &'static str,
    (base, particles): (&MolecularIntegrals, [usize; 2]),
    spin: Option<Spin>,
    approximation: Approximation,
    components: &[(usize, usize)],
) {
    // Unset spin: an unrestricted reference's spin-conserving roots.
    let request = || {
        let mut r = request(spin.unwrap_or(Spin::Singlet), approximation);
        r.spin = spin;
        r
    };
    let state = solve(base, Method::Ks(functional), particles);
    let excited = excited_state(base, &state, &request(), 0).unwrap();
    let imaginary = &excited
        .parts
        .iter()
        .find(|(name, _)| *name == "hubbard_imaginary")
        .expect("a +U excited state has its imaginary-direction term")
        .1;
    let (mut worst, mut without, mut size) = (0f64, 0f64, 0f64);
    for &(atom, axis) in components {
        let e = |d: f64| {
            let moved = displaced(base, atom, axis, d);
            let state = solve(&moved, Method::Ks(functional), particles);
            let found = excitations(&moved, &state, &request()).unwrap();
            state.free_energy() + moved.nuclear + found.energies[0]
        };
        let h = 1e-3;
        let coarse = (e(h) - e(-h)) / (2. * h);
        let fine = (e(0.5 * h) - e(-0.5 * h)) / h;
        let reference = (4. * fine - coarse) / 3.;
        let k = 3 * atom + axis;
        let analytic = excited.gradient.total.as_slice()[k];
        println!(
            "{label} ({atom}, {axis}): analytic {analytic:.10} FD {reference:.10} diff {:.2e}, i T' term {:.2e}",
            analytic - reference,
            imaginary[k]
        );
        worst = worst.max((analytic - reference).abs());
        without = without.max((analytic - imaginary[k] - reference).abs());
        size = size.max(imaginary[k].abs());
    }
    println!(
        "{label}: omega {:.8} Ha, separation {:.2e}, max |dE| {worst:.3e} Ha/Bohr, without the i T' term {without:.3e}",
        excited.excitation, excited.separation
    );
    assert!(worst < 2e-7, "{label}: {worst:.3e} Ha/Bohr");
    // The term is measured, not passed by being zero: dropping it misses by far more than the gate.
    assert!(
        without > 10. * worst.max(1e-9),
        "{label}: the i T' term {size:.2e} is not resolved"
    );
}

fn lih_minimal(ctx: &Context, positions: &[[f64; 3]; 2]) -> MolecularIntegrals {
    use paw_molecular_support::{analytic_shells, dataset, molecule};
    let mut arrays = mandacaru_core::paw::molecular::Arrays::new();
    let li = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "pbe-sr", "Li"));
    let h = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "pbe-sr", "H"));
    molecule(
        ctx,
        &[3, 1],
        positions,
        9.5,
        0.6,
        (vec![li, h], vec![0, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
    )
}

/// LiH on the shipped `pbe-sr` library (`$MANDACARU_PAW_PATH`; a missing library FAILS): the
/// screened hybrid's compensation charges, one-center tensor and spheres of a real dataset
/// (lithium's single closed 1s core, the hybrid core rule: one valence electron per atom).
fn hse06_lithium_hydride(ctx: &Context) -> MolecularIntegrals {
    use paw_molecular_support::{analytic_shells, dataset, molecule};
    let mut arrays = mandacaru_core::paw::molecular::Arrays::new();
    let li = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "pbe-sr", "Li"));
    let h = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "pbe-sr", "H"));
    molecule(
        ctx,
        &[3, 1],
        &[[0.04, -0.06, -0.08], [0.09, 0.03, 3.07]],
        12.,
        0.5,
        (vec![li, h], vec![0, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
    )
}

fn hse06_lithium_hydride_minimal(ctx: &Context) -> MolecularIntegrals {
    lih_minimal(ctx, &[[0.04, -0.06, -0.08], [0.09, 0.03, 3.07]])
}

/// A converged HSE06 state at 1e-11 in at most `iterations`: the nested steps of 2e-5 need
/// energies below 1e-11 Ha, and a displaced LiH2- did not converge in 400 iterations at 1e-12
/// (measured 2026-11-15). Neutral LiH (one valence electron on lithium) converges in 9 to 11
/// iterations at 1e-10 to 1e-12, all 24 displaced runs of the gate (gap 0.268 Ha; remeasured
/// 2026-11-15 on the current tree: an earlier report of no convergence came from a stale build).
fn hybrid_solve(
    integrals: &MolecularIntegrals,
    particles: [usize; 2],
    iterations: usize,
) -> MeanField {
    let options = mandacaru_core::molecular::ScfOptions {
        tolerance: 1e-11,
        max_iterations: iterations,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham("hse06", particles, particles[0] != particles[1], &options)
        .unwrap();
    assert!(state.converged, "the HSE06 SCF did not converge");
    state
}

/// The HSE06 excited-state gradient against central differences of reconverged excited energies.
/// The hole model's bend at `t = 1` (TDDFT_PLAN Q17) kinks the kernel, so `omega` has a slope
/// jump wherever a grid point crosses it: the analytic gradient is the slope between crossings,
/// and a difference whose interval holds a crossing is off by the jump (central differences of
/// LiH2- at 5e-4, 1e-3 and 2e-3 scatter by 8e-6 Ha/Bohr; one at 2e-5 missed by 9e-4). The
/// reference is the central difference at the first of the steps `h, h/2, h/4` that agrees
/// with the next one to 1e-7 Ha/Bohr (no crossing in either interval); the gate stays 2e-7.
/// The hybrid's own parts are printed and must be resolved.
fn hybrid_check(
    label: &str,
    (base, particles, iterations): (&MolecularIntegrals, [usize; 2], usize),
    spin: Option<Spin>,
    approximation: Approximation,
    components: &[(usize, usize)],
    h: f64,
) {
    let request = || {
        let mut r = request(spin.unwrap_or(Spin::Singlet), approximation);
        r.spin = spin;
        r
    };
    let state = hybrid_solve(base, particles, iterations);
    let excited = excited_state(base, &state, &request(), 0).unwrap();
    let part = |name: &str| {
        excited
            .parts
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("an HSE06 excited state has its {name} part"))
            .1
            .clone()
    };
    let (exchange, spheres) = (part("hybrid_exchange"), part("hybrid_spheres"));
    let (mut worst, mut without) = (0f64, 0f64);
    for &(atom, axis) in components {
        let e = |d: f64| {
            let moved = displaced(base, atom, axis, d);
            let state = hybrid_solve(&moved, particles, iterations);
            let found = excitations(&moved, &state, &request()).unwrap();
            state.free_energy() + moved.nuclear + found.energies[0]
        };
        let c0 = (e(h) - e(-h)) / (2. * h);
        let c1 = (e(0.5 * h) - e(-0.5 * h)) / h;
        let reference = if (c0 - c1).abs() < 1e-7 {
            println!("{label} ({atom}, {axis}): central differences [{c0:?}, {c1:?}]");
            c0
        } else {
            let c2 = (e(0.25 * h) - e(-0.25 * h)) / (0.5 * h);
            println!("{label} ({atom}, {axis}): central differences [{c0:?}, {c1:?}, {c2:?}]");
            if (c1 - c2).abs() < 1e-7 {
                c1
            } else {
                panic!("{label}: every step interval holds a kink: [{c0:?}, {c1:?}, {c2:?}]");
            }
        };
        let k = 3 * atom + axis;
        let analytic = excited.gradient.total.as_slice()[k];
        println!(
            "{label} ({atom}, {axis}): analytic {analytic:.10} FD {reference:.10} diff {:.2e}, exchange {:.2e}, spheres {:.2e}",
            analytic - reference,
            exchange[k],
            spheres[k]
        );
        worst = worst.max((analytic - reference).abs());
        without = without.max((analytic - exchange[k] - reference).abs());
    }
    println!(
        "{label}: omega {:.8} Ha, separation {:.2e}, Z residual {:.1e}, max |dE| {worst:.3e} Ha/Bohr, without the exchange part {without:.3e}",
        excited.excitation, excited.separation, excited.z_residual
    );
    assert!(worst < 2e-7, "{label}: {worst:.3e} Ha/Bohr");
    assert!(
        without > 10. * worst.max(1e-9),
        "{label}: the exchange part is not resolved"
    );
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

/// LiH on the library (`pbe-sr`: lithium's partial core and its kinetic density) for r2SCAN.
fn r2scan_lithium_hydride(ctx: &Context) -> MolecularIntegrals {
    lih_minimal(ctx, &[[0.1, -0.05, -1.5], [-0.05, 0.08, 1.52]])
}

/// A converged r2SCAN state at 1e-11 in at most 300 iterations, restricted or unrestricted.
fn meta_solve(
    integrals: &MolecularIntegrals,
    particles: [usize; 2],
    unrestricted: bool,
) -> MeanField {
    let options = mandacaru_core::molecular::ScfOptions {
        tolerance: 1e-11,
        max_iterations: 300,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham("r2scan", particles, unrestricted, &options)
        .unwrap();
    assert!(state.converged, "the r2SCAN SCF did not converge");
    state
}

/// The r2SCAN excited-state gradient against Richardson differences of reconverged excited
/// energies. On the library's LiH at a 0.5 Bohr grid the energy has a large third derivative
/// along a displacement (cause not isolated): central differences at 1e-3, 5e-4 and 2.5e-4 Bohr
/// fall off as `h^2` with the same coefficient (1.4e3 Ha/Bohr^3, measured 2026-11-15), so the
/// reference is the Richardson value of the steps `h, h/2`, taken where it agrees with that of
/// `h/2, h/4` to 1e-7 Ha/Bohr. The current-density term's explicit part is printed and must be
/// resolved.
fn meta_check(
    label: &str,
    (base, particles): (&MolecularIntegrals, [usize; 2]),
    spin: Option<Spin>,
    approximation: Approximation,
    components: &[(usize, usize)],
    h: f64,
) {
    let request = || {
        let mut r = request(spin.unwrap_or(Spin::Singlet), approximation);
        r.spin = spin;
        r
    };
    let state = meta_solve(base, particles, spin.is_none());
    let excited = excited_state(base, &state, &request(), 0).unwrap();
    let current = excited
        .parts
        .iter()
        .find(|(n, _)| *n == "current")
        .expect("an r2SCAN excited state has its current part")
        .1
        .clone();
    let (mut worst, mut without) = (0f64, 0f64);
    for &(atom, axis) in components {
        let e = |d: f64| {
            let moved = displaced(base, atom, axis, d);
            let state = meta_solve(&moved, particles, spin.is_none());
            let found = excitations(&moved, &state, &request()).unwrap();
            state.free_energy() + moved.nuclear + found.energies[0]
        };
        let central: Vec<f64> = [h, 0.5 * h, 0.25 * h]
            .iter()
            .map(|&step| (e(step) - e(-step)) / (2. * step))
            .collect();
        let richardson = [0, 1].map(|j| (4. * central[j + 1] - central[j]) / 3.);
        let k = 3 * atom + axis;
        let analytic = excited.gradient.total.as_slice()[k];
        println!("{label} ({atom}, {axis}): analytic {analytic:.10}, central {central:?}, Richardson {richardson:?}");
        assert!(
            (richardson[0] - richardson[1]).abs() < 1e-7,
            "{label}: the Richardson differences disagree: {richardson:?}"
        );
        let reference = richardson[1];
        println!(
            "{label} ({atom}, {axis}): analytic {analytic:.10} FD {reference:.10} diff {:.2e}, current {:.2e}",
            analytic - reference,
            current[k]
        );
        worst = worst.max((analytic - reference).abs());
        without = without.max((analytic - current[k] - reference).abs());
    }
    println!(
        "{label}: omega {:.8} Ha, separation {:.2e}, Z residual {:.1e}, max |dE| {worst:.3e} Ha/Bohr, without the current part {without:.3e}",
        excited.excitation, excited.separation, excited.z_residual
    );
    assert!(worst < 2e-7, "{label}: {worst:.3e} Ha/Bohr");
    assert!(
        without > 10. * worst.max(1e-9),
        "{label}: the current part is not resolved"
    );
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
    use mandacaru_core::models::noncollinear_xc;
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
    use mandacaru_core::models::noncollinear_xc;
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
            let kernel = Kernel::new(&ctx, &grid, &reference, "hse06", false).unwrap();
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
                mandacaru_core::models::xc::evaluate_fields_relativistic(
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

fn minimal_synthetic(
    ctx: &Context,
    positions: &[[f64; 3]],
    functional: &str,
) -> MolecularIntegrals {
    use mandacaru_core::paw::molecular::Arrays;
    use paw_forces_support::synthetic::species;
    use paw_molecular_support::molecule;
    let mut arrays = Arrays::new();
    let h = species(ctx, &mut arrays, functional);
    let radii: Vec<f64> = (0..=350).map(|k| 0.02 * k as f64).collect();
    let shells: Vec<(usize, Vec<f64>, Vec<f64>)> = [1.1f64, 0.45]
        .into_iter()
        .map(|exponent| {
            let values = radii
                .iter()
                .map(|&r| {
                    let cut = if r >= 7. {
                        0.
                    } else {
                        (1. - (r / 7.).powi(2)).powi(3)
                    };
                    (-exponent * r).exp() * cut
                })
                .collect();
            (0usize, radii.clone(), values)
        })
        .collect();
    molecule(
        ctx,
        &vec![1; positions.len()],
        positions,
        9.5,
        0.6,
        (vec![h], vec![0; positions.len()], arrays),
        "dual",
        &shells,
    )
}

/// With PBE the force of a magnetized reference stays refused by name
/// (`the_excited_state_force_of_a_magnetized_pbe_reference_is_refused_by_name` of
/// `molecular_spinor_response`). Measured 2026-11-24 with the refusal lifted, on the reduction
/// layer (whose third derivative is exact): the bent H3 followed reconverged energies to 4.1e-10
/// Ha/Bohr (spin-flip, TDA and Casida; the spin-conserving states equal the unrestricted ones to
/// 3.9e-13), but the spin-flip gradient of H2+ missed them by 4e-2 to 1.2e-1.
fn magnetized_gradient_gate(gate_functional: &str) {
    let ctx = Context::new(Some(3), 512 << 20).unwrap();
    let mut failures: Vec<String> = vec![];
    {
        // (label, geometry, particles, functional, spin-flip components per approximation).
        let h2_tda: &[(usize, usize)] = &[(1, 2)];
        let h3_casida: &[(usize, usize)] = &[(1, 2)];
        for (molecule, geometry, particles, functional, tda_components, casida_components) in [
            (
                "H2+",
                &H2[..],
                [1usize, 0usize],
                gate_functional,
                h2_tda,
                &[][..],
            ),
            ("H3", &H3[..], [2, 1], gate_functional, &[][..], h3_casida),
        ] {
            let ion = minimal_synthetic(&ctx, geometry, functional);
            let electrons = particles[0] + particles[1];
            let polarized = ion
                .kohn_sham(functional, particles, true, &options())
                .unwrap();
            let spinor = ion
                .spinor_kohn_sham(functional, electrons, &options())
                .unwrap();
            assert!(spinor.converged);
            for approximation in [Approximation::TammDancoff, Approximation::Casida] {
                let components = match approximation {
                    Approximation::TammDancoff => tda_components,
                    Approximation::Casida => casida_components,
                };
                let mut open = request(Spin::Singlet, approximation);
                open.spin = None;
                let collinear = excited_state(&ion, &polarized, &open, 0).unwrap();
                let unrestricted = excitations(&ion, &polarized, &open).unwrap();
                let mut r = open.clone();
                r.num_states = 6;
                let found = excitations(&ion, &spinor, &r).unwrap();
                let label = format!("{molecule} {functional} {}", approximation.name());
                println!(
                    "{label}: spinor states {:?}, unrestricted {:?}",
                    found
                        .energies
                        .iter()
                        .map(|w| format!("{w:.8}"))
                        .collect::<Vec<_>>(),
                    unrestricted
                        .energies
                        .iter()
                        .map(|w| format!("{w:.8}"))
                        .collect::<Vec<_>>()
                );
                // (omega rebuilt, asymmetry, ground seam, zero modes, |(A + B) n|, share of r).
                let identities = |name: &str,
                                  d: (f64, f64, f64, usize, f64, f64),
                                  omega: f64,
                                  failures: &mut Vec<String>| {
                    println!(
                        "  {name}: omega {omega:.10} rebuilt {:.10}, asymmetry {:.1e}, ground seam {:.1e}, {} zero modes (|(A + B) n| {:.1e}, share of r {:.1e})",
                        d.0, d.1, d.2, d.3, d.4, d.5
                    );
                    if (d.0 - omega).abs() > 1e-9
                        || d.1 > 1e-7
                        || d.2 > 1e-9
                        || d.3 != 2
                        || d.4 > 1e-7
                        || d.5 > 1e-6
                    {
                        failures.push(format!("{label} {name}: identities {d:?}"));
                    }
                };
                // The spin-conserving state against the unrestricted gradient.
                match found
                    .energies
                    .iter()
                    .position(|w| (w - collinear.excitation).abs() < 1e-7)
                {
                    None => failures.push(format!(
                        "{label}: no spinor state at the unrestricted root {}",
                        collinear.excitation
                    )),
                    Some(state) => {
                        let (total, _, d) =
                            seams::spinor_state(&ion, &spinor, &found, state).unwrap();
                        identities(
                            &format!("spin-conserving state {state}"),
                            (
                                d.omega,
                                d.asymmetry,
                                d.ground,
                                d.modes,
                                d.mode_action,
                                d.mode_share,
                            ),
                            found.energies[state],
                            &mut failures,
                        );
                        let expected = collinear.gradient.total.as_slice();
                        let miss = total
                            .iter()
                            .zip(expected)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f64, f64::max);
                        println!(
                            "  spin-conserving: max |spinor - unrestricted| {miss:.2e} Ha/Bohr"
                        );
                        if miss > 1e-8 {
                            failures.push(format!("{label}: spin-conserving gradient {miss:.2e}"));
                        }
                    }
                }
                // The lowest spin-flip state clear of its neighbors and of the zero modes.
                let separation = |energies: &[f64], j: usize| {
                    (0..energies.len())
                        .filter(|&k| k != j)
                        .map(|k| (energies[k] - energies[j]).abs())
                        .fold(f64::INFINITY, f64::min)
                };
                let Some(root) = (0..found.energies.len() - 1).find(|&j| {
                    let w = found.energies[j];
                    w > 1e-3
                        && separation(&found.energies, j) > 1e-3
                        && unrestricted.energies.iter().all(|u| (u - w).abs() > 1e-6)
                }) else {
                    failures.push(format!("{label}: no separated spin-flip state"));
                    continue;
                };
                let excited = excited_state(&ion, &spinor, &r, root).unwrap();
                let (_, _, d) = seams::spinor_state(&ion, &spinor, &found, root).unwrap();
                identities(
                    &format!("spin-flip state {root}"),
                    (
                        d.omega,
                        d.asymmetry,
                        d.ground,
                        d.modes,
                        d.mode_action,
                        d.mode_share,
                    ),
                    excited.excitation,
                    &mut failures,
                );
                let energy = |atom: usize, axis: usize, step: f64| {
                    let moved = displaced(&ion, atom, axis, step);
                    let state = moved
                        .spinor_kohn_sham(functional, electrons, &options())
                        .unwrap();
                    assert!(state.converged);
                    let found = excitations(&moved, &state, &r).unwrap();
                    state.free_energy() + moved.nuclear + found.energies[root]
                };
                for &(atom, axis) in components {
                    let central =
                        |h: f64| (energy(atom, axis, h) - energy(atom, axis, -h)) / (2. * h);
                    let (coarse, fine) = (central(1e-3), central(5e-4));
                    let reference = (4. * fine - coarse) / 3.;
                    let analytic = excited.gradient.total.as_slice()[3 * atom + axis];
                    println!("  spin-flip ({atom}, {axis}): analytic {analytic:+.10} FD {reference:+.10} diff {:.2e}", analytic - reference);
                    if (analytic - reference).abs() > 2e-7 {
                        failures.push(format!(
                            "{label} spin-flip ({atom}, {axis}): {:.2e}",
                            analytic - reference
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
    assert!(failures.is_empty(), "{failures:#?}");
}

// The memory of the excited-state force: each test below is one half of the 1.3x rule, run
// alone in a fresh process under `/usr/bin/time -l` on the test binary (not on `cargo`): the
// `energy` half is the SCF and the excitation solve, the `force` half is `excited_state` (the same
// solve and the analytic gradient of the root). Compare the two `maximum resident set size` lines
// of a pair; run: `<binary> --ignored --exact <name>`.

/// One memory case: the molecule, the reference method, the electrons of each spin and the request.
type MemoryCase = (MolecularIntegrals, Method, [usize; 2], Request);

/// The irregular H4 of the gates (Hartree-Fock: TDHF singlet; Kohn-Sham: LDA TDA singlet).
fn memory_h4(ctx: &Context, hartree_fock: bool) -> MemoryCase {
    let (method, approximation) = if hartree_fock {
        (Method::Hf("rhf"), Approximation::Casida)
    } else {
        (Method::Ks("lda"), Approximation::TammDancoff)
    };
    (
        integrals(ctx, &H4, "lda"),
        method,
        [2, 2],
        request(Spin::Singlet, approximation),
    )
}

/// The library's LiH of the gates (Hartree-Fock: TDHF triplet; Kohn-Sham: LDA TDA singlet).
fn memory_lih(ctx: &Context, hartree_fock: bool) -> MemoryCase {
    use paw_molecular_support::{analytic_shells, dataset, molecule};
    let mut arrays = mandacaru_core::paw::molecular::Arrays::new();
    let li = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "lda-sr", "Li"));
    let h = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "lda-sr", "H"));
    let (method, request) = if hartree_fock {
        (
            Method::Hf("rhf"),
            request(Spin::Triplet, Approximation::Casida),
        )
    } else {
        (
            Method::Ks("lda"),
            request(Spin::Singlet, Approximation::TammDancoff),
        )
    };
    (
        molecule(
            ctx,
            &[3, 1],
            &[[0.1, -0.05, -1.5], [-0.05, 0.08, 1.52]],
            12.,
            0.5,
            (vec![li, h], vec![0, 1], arrays),
            "raw",
            &analytic_shells(&[0, 1]),
        ),
        method,
        [1, 1],
        request,
    )
}

fn excited_memory(system: fn(&Context, bool) -> MemoryCase, hartree_fock: bool, force: bool) {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, method, particles, request) = system(&ctx, hartree_fock);
        let state = solve(&base, method, particles);
        // The root's energy and, for the force half, its gradient to every digit: the numbers a
        // change of memory must leave as they were.
        let (omega, gradient) = if force {
            let excited = excited_state(&base, &state, &request, 0).unwrap();
            (
                excited.excitation,
                excited.gradient.total.as_slice().to_vec(),
            )
        } else {
            (
                excitations(&base, &state, &request).unwrap().energies[0],
                vec![],
            )
        };
        println!(
            "omega {omega:?} Ha, m {}, reserved peak {:.1} MB, gradient {gradient:?}",
            base.m(),
            ctx.memory_peak() as f64 / 1048576.
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
