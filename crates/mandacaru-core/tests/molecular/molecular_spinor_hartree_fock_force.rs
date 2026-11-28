//! The analytic force of a spinor (generalized) Hartree-Fock state, `spinor_hartree_fock_gradient`.
//!
//! * The collinear twin: without spin-orbit coupling the Hartree-Fock functional is invariant under
//!   a global spin rotation, so a converged unrestricted state turned to a general axis is a
//!   stationary spinor state with the unrestricted energy and force, term by term.
//!
//! The gate is the plan's: the force of the turned state equals the unrestricted force to 1e-10
//! Ha/Bohr, and every term the two share (the grid terms of the charge channel, the exchange on the
//! grid and in the compensation charges, the sphere projections) agrees to the same bound.
use crate::paw_molecular_support;

use mandacaru_math::{Context, C64};
use mandacaru_molecular::ScfOptions;
use nalgebra::DMatrix;
use paw_molecular_support::integrals;

type Matrix = DMatrix<C64>;

#[test]
fn a_turned_collinear_state_has_the_unrestricted_hartree_fock_force() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &[[0., 0.1, -0.8], [0.05, 0., 0.8]], "dual");
        let m = base.m();
        let options = ScfOptions {
            tolerance: 1e-11,
            max_iterations: 300,
            ..Default::default()
        };
        let (theta, phi) = (1.1f64, 0.7f64);
        let (c, s) = ((theta / 2.).cos(), (theta / 2.).sin());
        let u = [
            [C64::new(c, 0.), -C64::from_polar(s, -phi)],
            [C64::from_polar(s, phi), C64::new(c, 0.)],
        ];
        let mut turn = Matrix::zeros(2 * m, 2 * m);
        for a in 0..2 {
            for b in 0..2 {
                for k in 0..m {
                    turn[(a * m + k, b * m + k)] = u[a][b];
                }
            }
        }
        for particles in [[1usize, 0], [2, 0], [3, 0], [2, 1]] {
            let uhf = base.mean_field("uhf", particles, &options).unwrap();
            assert!(uhf.converged, "UHF {particles:?}");
            let mut d = Matrix::zeros(2 * m, 2 * m);
            d.view_mut((0, 0), (m, m)).copy_from(&uhf.densities[0]);
            d.view_mut((m, m), (m, m)).copy_from(&uhf.densities[1]);
            let turned = &turn * d * turn.adjoint();
            let energy = base.spinor_hartree_fock_energy(&turned).unwrap();
            assert!(
                (energy - uhf.electronic_energy).abs() < 1e-9,
                "{particles:?}: {energy} vs {}",
                uhf.electronic_energy
            );
            let spinor = base
                .spinor_hartree_fock_gradient_of(&turned, energy)
                .unwrap();
            let collinear = base.gradient(&uhf).unwrap();
            let gap = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f64, f64::max)
            };
            for (name, values) in spinor.terms.iter() {
                let other = collinear
                    .terms
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, b)| gap(values.as_slice(), b.as_slice()));
                eprintln!("  {particles:?} {name}: spinor - UHF {other:?}");
            }
            for (name, values) in spinor.terms.iter() {
                if let Some((_, other)) = collinear.terms.iter().find(|(n, _)| n == name) {
                    let miss = gap(values.as_slice(), other.as_slice());
                    assert!(miss < 1e-10, "{particles:?} {name}: {miss:e}");
                }
            }
            let total = gap(spinor.total.as_slice(), collinear.total.as_slice());
            let size = collinear
                .total
                .as_slice()
                .iter()
                .fold(0f64, |m, v| m.max(v.abs()));
            eprintln!("HF {particles:?}, turned: max |F(spinor) - F(UHF)| = {total:.2e} (force {size:.3e})");
            assert!(size > 1e-3, "{particles:?}: no force");
            assert!(
                total < 1e-10,
                "{particles:?}: total force differs by {total:e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
