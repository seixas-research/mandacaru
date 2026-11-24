//! RD3.24, NC-2 and NC-3: the noncollinear gradient functional of the spinor molecule (LDA, PBE,
//! PBE+rVV10 and HSE06, whose spheres take the same layer on their radial fields, on the four Pauli
//! channels, `models::noncollinear_xc`). The hybrid's gates are the `hybrid` tests (ignored, with
//! their measured times); G7 there is the grid's semilocal term (`SpinorEvaluation::xc`), the
//! spheres being local by construction.
//!
//! - **G2** The Fock is the energy derivative, `dE = Re tr(F dD)`, in every Pauli channel and in the
//!   combined direction, on a canted and a 120-degree triangle state of three hydrogens (each
//!   with an unpolarized background of 0.1: the clamp of a pure spinor's minority density is not
//!   differentiable for any frame, the engine's LDA included).
//! - **G6** Global spin-rotation invariance without spin-orbit coupling: `E(D)` equals
//!   `E(U D U^+)` for an `SU(2)` `U` acting on the spin index, and `Re tr(F [i sigma_a, D]) = 0`.
//! - **G7** Locality: two hydrogens 16 Bohr apart with moments along `z` and `x` add. The
//!   cross term of the exchange-correlation energy is the overlap tails' (the parallel cross term
//!   sets its floor).
mod paw_molecular_support;

use mandacaru_core::{
    molecular::{spinor_dft::spinor_response, MolecularIntegrals},
    quantum::C64,
    Context,
};
use nalgebra::{DMatrix, DVector};
use paw_molecular_support::{analytic_shells, integrals, molecule, species, H2};

type Matrix = DMatrix<C64>;

/// An equilateral triangle of hydrogen atoms, 4.5 Bohr apart.
const TRIANGLE: [[f64; 3]; 3] = [
    [-2.25, -1.299038105676658, 0.],
    [2.25, -1.299038105676658, 0.],
    [0., 2.598076211353316, 0.],
];

/// `sum_k |phi_k, chi_k><phi_k, chi_k|` over the atoms in `atoms`: the localized orthonormal
/// function of atom `k` with its spin along `(sin t_k, 0, cos t_k)`.
fn moments(base: &MolecularIntegrals, angles: &[f64], atoms: &[usize]) -> Matrix {
    let m = base.m();
    let mut d = Matrix::zeros(2 * m, 2 * m);
    for &k in atoms {
        let first = base
            .basis
            .orbitals
            .iter()
            .position(|o| o.atom == k)
            .expect("an orbital on every atom");
        let function = (0..m)
            .max_by(|&a, &b| {
                base.lowdin[(first, a)]
                    .abs()
                    .total_cmp(&base.lowdin[(first, b)].abs())
            })
            .unwrap();
        let (up, down) = ((angles[k] / 2.).cos(), (angles[k] / 2.).sin());
        for (s, a) in [(0, up), (1, down)] {
            for (t, b) in [(0, up), (1, down)] {
                d[(s * m + function, t * m + function)] = C64::new(a * b, 0.);
            }
        }
    }
    d
}

/// The unpolarized background `0.1 I` of the states of the gates.
fn background(m: usize) -> Matrix {
    Matrix::identity(2 * m, 2 * m) * C64::new(0.1, 0.)
}

/// `sum |psi><psi|` of two spinors with different spatial parts plus the background (the H2
/// fixture of `molecular_spinor_dft.rs`).
fn noncollinear_density(m: usize) -> Matrix {
    let mut a = DVector::<C64>::zeros(2 * m);
    a[0] = C64::new(0.8, 0.);
    a[m + 1] = C64::from_polar(0.6, 0.7);
    let mut b = DVector::<C64>::zeros(2 * m);
    b[1] = C64::new(0.5, 0.);
    b[m] = C64::new(0., 0.75);
    b[m + 2.min(m - 1)] += C64::new(0.2, 0.1);
    &a * a.adjoint() + &b * b.adjoint() + background(m)
}

fn hermitian_direction(m: usize) -> Matrix {
    let raw = Matrix::from_fn(2 * m, 2 * m, |i, j| {
        C64::new(
            ((i * 7 + j * 3) % 11) as f64 / 11. - 0.5,
            ((i * 5 + j * 13) % 7) as f64 / 7. - 0.5,
        )
    });
    (&raw + raw.adjoint()) * C64::new(0.5, 0.)
}

/// The 2m x 2m Hermitian matrix whose Pauli component `a` is `2 v` and the others zero.
fn pauli(m: usize, a: usize, v: &Matrix) -> Matrix {
    let v = (v + v.adjoint()) * C64::new(0.5, 0.);
    let mut out = Matrix::zeros(2 * m, 2 * m);
    for i in 0..m {
        for j in 0..m {
            let x = v[(i, j)];
            match a {
                0 => {
                    out[(i, j)] += x;
                    out[(m + i, m + j)] += x;
                }
                1 => {
                    out[(i, m + j)] += x;
                    out[(m + i, j)] += x;
                }
                2 => {
                    out[(i, m + j)] -= C64::i() * x;
                    out[(m + i, j)] += C64::i() * x;
                }
                _ => {
                    out[(i, j)] += x;
                    out[(m + i, m + j)] -= x;
                }
            }
        }
    }
    out
}

/// `I_m x sigma_a`.
fn sigma(m: usize, a: usize) -> Matrix {
    let mut out = Matrix::zeros(2 * m, 2 * m);
    for i in 0..m {
        match a {
            0 => {
                out[(i, m + i)] = C64::new(1., 0.);
                out[(m + i, i)] = C64::new(1., 0.);
            }
            1 => {
                out[(i, m + i)] = -C64::i();
                out[(m + i, i)] = C64::i();
            }
            _ => {
                out[(i, i)] = C64::new(1., 0.);
                out[(m + i, m + i)] = C64::new(-1., 0.);
            }
        }
    }
    out
}

/// `exp(i theta sigma_a)` as `cos theta + i sin theta sigma_a` (`sigma_a^2 = 1`).
fn spin_rotation(m: usize, axis: [f64; 3], theta: f64) -> Matrix {
    let mut generator = Matrix::zeros(2 * m, 2 * m);
    for (a, &x) in axis.iter().enumerate() {
        generator += sigma(m, a) * C64::new(x, 0.);
    }
    Matrix::identity(2 * m, 2 * m) * C64::new(theta.cos(), 0.)
        + generator * C64::new(0., theta.sin())
}

fn states(ctx: &Context) -> Vec<(&'static str, MolecularIntegrals, Matrix)> {
    let h2 = integrals(ctx, &H2, "dual");
    let d = noncollinear_density(h2.m());
    let triangle = integrals(ctx, &TRIANGLE, "dual");
    let third = 2. * std::f64::consts::PI / 3.;
    let m = triangle.m();
    let canted = moments(&triangle, &[0.1, -0.1, 0.], &[0, 1, 2]) + background(m);
    let round = moments(&triangle, &[0., third, 2. * third], &[0, 1, 2]) + background(m);
    vec![
        ("canted H2", h2, d),
        ("canted H3", integrals(ctx, &TRIANGLE, "dual"), canted),
        ("120-degree triangle", triangle, round),
    ]
}

#[test]
fn the_spinor_fock_is_the_derivative_of_the_energy_on_canted_and_triangle_states() {
    fock_gate(&["lda", "pbe", "pbe+rvv10"]);
}

#[test]
#[ignore = "slow: 118 s (measured 2026-11-24, with the step scan of the combined direction); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_noncollinear_gga -- --ignored --exact --nocapture the_hybrid_spinor_fock_is_the_derivative_of_the_energy_on_canted_and_triangle_states"]
fn the_hybrid_spinor_fock_is_the_derivative_of_the_energy_on_canted_and_triangle_states() {
    fock_gate(&["hse06"]);
}

fn fock_gate(names: &[&str]) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        for (label, base, d) in states(&ctx) {
            let m = base.m();
            let direction = hermitian_direction(m);
            for &name in names {
                let at = spinor_response(&base, &d, name, None).unwrap();
                let h = 1e-5;
                let mut worst = 0f64;
                let directions: Vec<(String, Matrix)> =
                    std::iter::once(("combined".to_string(), direction.clone()))
                        .chain((0..4).map(|a| {
                            (
                                format!("channel {a}"),
                                pauli(m, a, &direction.map(|z| C64::new(z.re, 0.))),
                            )
                        }))
                        .collect();
                for (which, single) in &directions {
                    let energy = |e: f64| {
                        spinor_response(&base, &(&d + single * C64::new(e, 0.)), name, None)
                            .unwrap()
                            .energy
                    };
                    let fd = (energy(h) - energy(-h)) / (2. * h);
                    let analytic = (&at.fock * single).trace().re;
                    let diff = (fd - analytic).abs();
                    println!("{label} {name} {which}: fd {fd:+.10e}, analytic {analytic:+.10e}, diff {diff:.2e}");
                    worst = worst.max(diff / (1. + analytic.abs()));
                    // The step scan of a hybrid's combined direction (printed): a miss that falls as
                    // `h^2` is the central difference's truncation, one that does not is the
                    // Fock's.
                    if name == "hse06" && which == "combined" {
                        let scan: Vec<String> = [h / 2., h / 4., 2. * h]
                            .iter()
                            .map(|&step| {
                                let fd = (energy(step) - energy(-step)) / (2. * step);
                                format!("h {step:.1e}: {:+.2e}", fd - analytic)
                            })
                            .collect();
                        println!(
                            "{label} {name} combined direction, fd - analytic by step: {scan:?}"
                        );
                    }
                }
                assert!(worst < 1e-7, "{label} {name}: {worst:.3e}");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_global_spin_rotation_leaves_the_energy_and_the_fock_alone() {
    rotation_gate(&["lda", "pbe", "pbe+rvv10"]);
}

#[test]
#[ignore = "slow: 32 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_noncollinear_gga -- --ignored --exact --nocapture a_global_spin_rotation_leaves_the_hybrid_energy_and_fock_alone"]
fn a_global_spin_rotation_leaves_the_hybrid_energy_and_fock_alone() {
    rotation_gate(&["hse06"]);
}

fn rotation_gate(names: &[&str]) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        for (label, base, d) in states(&ctx) {
            let m = base.m();
            for &name in names {
                let at = spinor_response(&base, &d, name, None).unwrap();
                let mut worst = 0f64;
                for (axis, theta) in [
                    ([0., 1., 0.], 0.7),
                    ([1., 0., 0.], 2.1),
                    ([0.6, 0., 0.8], 1.3),
                    ([0.48, 0.64, 0.6], 0.45),
                ] {
                    let u = spin_rotation(m, axis, theta);
                    let turned = &u * &d * u.adjoint();
                    let energy = spinor_response(&base, &turned, name, None).unwrap().energy;
                    worst = worst.max((energy - at.energy).abs());
                }
                // The differential form: `Re tr(F [i sigma_a, D]) = 0`.
                let mut differential = 0f64;
                for a in 0..3 {
                    let generator = sigma(m, a) * C64::i();
                    let commutator = &generator * &d - &d * &generator;
                    differential = differential.max((&at.fock * commutator).trace().re.abs());
                }
                println!("{label} {name}: |E(U D U+) - E(D)| {worst:.3e} Ha, |Re tr(F [i sigma, D])| {differential:.3e}");
                assert!(worst < 1e-12 && differential < 1e-12, "{label} {name}");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 11 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_noncollinear_gga -- --ignored --exact --nocapture two_far_atoms_with_moments_along_z_and_x_add"]
fn two_far_atoms_with_moments_along_z_and_x_add() {
    far_atoms_gate(&["pbe", "pbe+rvv10"]);
}

#[test]
#[ignore = "slow: 22 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_noncollinear_gga -- --ignored --exact --nocapture two_far_atoms_with_moments_along_z_and_x_add_in_the_hybrid_grid_term"]
fn two_far_atoms_with_moments_along_z_and_x_add_in_the_hybrid_grid_term() {
    far_atoms_gate(&["hse06"]);
}

fn far_atoms_gate(names: &[&str]) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let mut arrays = mandacaru_core::paw::molecular::Arrays::new();
        let hydrogen = species(&ctx, &mut arrays);
        let base = molecule(
            &ctx,
            &[1, 1],
            &[[0., 0., -8.], [0., 0., 8.]],
            24.,
            0.5,
            (vec![hydrogen], vec![0, 0], arrays),
            "dual",
            &analytic_shells(&[0, 1]),
        );
        let xc = |angles: [f64; 2], atoms: &[usize], name: &str| {
            spinor_response(&base, &moments(&base, &angles, atoms), name, None)
                .unwrap()
                .xc
        };
        let half = std::f64::consts::FRAC_PI_2;
        for &name in names {
            let cross = |angles: [f64; 2]| {
                xc(angles, &[0, 1], name) - xc(angles, &[0], name) - xc(angles, &[1], name)
            };
            let (parallel, perpendicular) = (cross([0., 0.]), cross([0., half]));
            println!(
                "{name}: cross term parallel {parallel:+.3e}, z and x {perpendicular:+.3e} Ha"
            );
            assert!(
                perpendicular.abs() < 1e-9_f64.max(10. * parallel.abs()),
                "{name}: {perpendicular:e} against the parallel {parallel:e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
