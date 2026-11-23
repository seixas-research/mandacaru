//! RD3.17d: how well the one spin axis of a spinor gradient functional describes a state.
//!
//! PBE, PBE+rVV10 and HSE06 take ONE spin axis `u` for a spinor molecule, the principal axis of
//! `S = sum_x m(x) m(x)^T` (`models::noncollinear`, DECISIONS 2026-11-22). The scope of a state is
//! its off-axis fraction `f = 1 - l_1 / tr S` and its relative gap `g = (l_1 - l_2) / l_1`,
//! reported in `SpinorEvaluation::axis_scope` (nothing refuses a state: RD3.24 replaces the frame
//! for noncollinear ones). LDA keeps the local frame and has no scope.
//!
//! The states are built, not converged: one localized spinor per atom of an H3 triangle, its spin
//! turned to the atom's direction, so `m(x) = sum_k phi_k(x)^2 s_k` and `S` is the sum of the
//! three moments' outer products. A triangle of moments at 120 degrees has `f` near 1/2 and `g`
//! near 0; collinear moments have `f = 0` and `g = 1`; moments canted by 0.1 rad from z are
//! between.
mod paw_molecular_support;

use mandacaru_core::{
    models::noncollinear::AxisScope,
    molecular::{spinor_dft::spinor_response, MolecularIntegrals},
    quantum::C64,
    Context,
};
use nalgebra::DMatrix;
use paw_molecular_support::integrals;

type Matrix = DMatrix<C64>;

/// An equilateral triangle of hydrogen atoms, 4.5 Bohr apart.
const TRIANGLE: [[f64; 3]; 3] = [
    [-2.25, -1.299038105676658, 0.],
    [2.25, -1.299038105676658, 0.],
    [0., 2.598076211353316, 0.],
];

/// `sum_k |phi_k, chi_k><phi_k, chi_k|`: the localized orthonormal function of atom `k` with its
/// spin along `(sin t_k, 0, cos t_k)`.
fn moments(base: &MolecularIntegrals, angles: [f64; 3]) -> Matrix {
    let m = base.m();
    let mut d = Matrix::zeros(2 * m, 2 * m);
    let mut taken = Vec::new();
    for (k, angle) in angles.iter().enumerate() {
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
        assert!(!taken.contains(&function), "atoms share a function");
        taken.push(function);
        let (up, down) = ((angle / 2.).cos(), (angle / 2.).sin());
        for (s, a) in [(0, up), (1, down)] {
            for (t, b) in [(0, up), (1, down)] {
                d[(s * m + function, t * m + function)] = C64::new(a * b, 0.);
            }
        }
    }
    d
}

/// The scope of `state` under `name`, which must be a gradient functional.
fn scope_of(base: &MolecularIntegrals, state: &Matrix, name: &str) -> AxisScope {
    spinor_response(base, state, name, None)
        .unwrap()
        .axis_scope
        .expect("a magnetized gradient-functional state has a scope")
}

#[test]
fn the_scope_of_a_triangle_a_canted_and_a_collinear_set_of_moments() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &TRIANGLE, "dual");
        let third = 2. * std::f64::consts::PI / 3.;
        let triangle = moments(&base, [0., third, 2. * third]);
        let canted = moments(&base, [0.1, -0.1, 0.]);
        let collinear = moments(&base, [0.; 3]);
        for name in ["pbe", "pbe+rvv10"] {
            let (t, c, z) = (
                scope_of(&base, &triangle, name),
                scope_of(&base, &canted, name),
                scope_of(&base, &collinear, name),
            );
            eprintln!("{name}: triangle {t:?}; canted 0.1 rad {c:?}; collinear {z:?}");
            assert!((t.off_axis - 0.5).abs() < 0.05 && t.gap < 0.1, "{t:?}");
            assert!(
                c.off_axis > 1e-4 && c.off_axis < 0.05 && c.gap > 0.9,
                "{c:?}"
            );
            assert!(z.off_axis < 1e-10 && z.gap > 1. - 1e-10, "{z:?}");
        }
        // LDA keeps the local frame: no axis, no scope.
        let lda = spinor_response(&base, &triangle, "lda", None).unwrap();
        assert!(lda.energy.is_finite() && lda.axis_scope.is_none());
    }
    assert_eq!(ctx.memory_used(), 0);
}
