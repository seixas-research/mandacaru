//! The coupled-perturbed orbital Hessians of the variational gradient
//! (`variational_gradient::cphf::{Closed, Open}`) and their solves in float32 arithmetic, against
//! float64 on the same orbitals.
//!
//! The orbitals and orbital energies are the float64 converged ones of a closed-shell molecule (H2)
//! and of an open-shell one (the linear H3 chain, two alpha and one beta electron), narrowed once
//! to float32, so both precisions answer the same question: the Hessian is assembled from the
//! Coulomb factors of each (`dense`), applied to a fixed vector (`apply`) and the system
//! `H z = rhs` is solved by the dense route and by the matrix-free conjugate gradients. Each is
//! compared as the largest difference over the largest float64 value, in float32 epsilons, printed
//! beside its bound.
use crate::molecular_float32_variational::{compare, narrow};
use crate::paw_forces_support;

use mandacaru_math::Context;
use mandacaru_molecular::variational_gradient::cphf::{self, Closed, Hessian, Open};
use nalgebra::DVector;
use paw_forces_support::synthetic::{integrals, integrals_float32, solve, Method};

/// The bound of an assembled or applied Hessian, in float32 epsilons of the largest float64
/// value of it.
const HESSIAN_ULPS: f64 = 48.;

/// The bound of a solution `z` of `H z = rhs`: the conditioning of the Hessian (the smallest
/// orbital-energy difference over the largest element) times the rounding of the Hessian.
const SOLVE_ULPS: f64 = 64.;

fn rhs(size: usize) -> DVector<f64> {
    DVector::from_fn(size, |i, _| ((i as f64 + 1.) * 0.37).sin() * 0.01)
}

fn narrowed(x: &DVector<f64>) -> DVector<f32> {
    x.map(|v| v as f32)
}

fn widened(x: &DVector<f32>) -> Vec<f64> {
    x.iter().map(|v| f64::from(*v)).collect()
}

#[test]
fn the_float32_closed_shell_hessian_and_solve_are_the_float64_ones() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = [[0., 0., -0.7], [0., 0., 0.7]];
    let wide_integrals = integrals(&ctx, &positions, "lda");
    let narrow_integrals = integrals_float32(&ctx, &positions, "lda", 1);
    let state = solve(&wide_integrals, Method::Hf("rhf"), [1, 1]);
    let c64 = state.model_orbitals.map(|v| v.re);
    let c32 = narrow(&c64);
    let e64 = state.energies[0].clone();
    let e32: Vec<f32> = e64.iter().map(|v| *v as f32).collect();
    let (eri64, eri32) = (
        wide_integrals.eri().unwrap(),
        narrow_integrals.grid_eri().unwrap(),
    );
    let o = state.particles[0];
    let wide_hessian = Closed {
        eri: &*eri64,
        c: &c64,
        o,
        energies: &e64,
        reaction: None,
    };
    let narrow_hessian = Closed {
        eri: &*eri32,
        c: &c32,
        o,
        energies: &e32,
        reaction: None,
    };
    let size = wide_hessian.dimension();
    assert_eq!(size, narrow_hessian.dimension());
    let (dense64, dense32) = (
        wide_hessian.dense().unwrap(),
        narrow_hessian.dense().unwrap(),
    );
    compare(
        "closed-shell Hessian (assembled)",
        dense64.as_slice(),
        &dense32.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
        HESSIAN_ULPS,
    );
    let z = rhs(size);
    compare(
        "closed-shell Hessian (applied)",
        wide_hessian.apply(&z).unwrap().as_slice(),
        &widened(&narrow_hessian.apply(&narrowed(&z)).unwrap()),
        HESSIAN_ULPS,
    );
    for (route, above) in [("dense", 1000), ("matrix-free", 0)] {
        let (x64, _) = cphf::solve(&wide_hessian, &z, above).unwrap();
        let (x32, residual) = cphf::solve(&narrow_hessian, &narrowed(&z), above).unwrap();
        println!("float32 closed-shell {route} solve residual {residual:.3e}");
        compare(
            &format!("closed-shell {route} solution"),
            x64.as_slice(),
            &widened(&x32),
            SOLVE_ULPS,
        );
    }
}

#[test]
fn the_float32_open_shell_hessian_and_solve_are_the_float64_ones() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = [[0., 0., -1.8], [0., 0., 0.], [0., 0., 1.8]];
    let wide_integrals = integrals(&ctx, &positions, "lda");
    let narrow_integrals = integrals_float32(&ctx, &positions, "lda", 1);
    let state = solve(&wide_integrals, Method::Hf("uhf"), [2, 1]);
    let c64 = [
        state.coefficients[0].map(|v| v.re),
        state.coefficients[1].map(|v| v.re),
    ];
    let c32 = [narrow(&c64[0]), narrow(&c64[1])];
    let e64 = [state.energies[0].clone(), state.energies[1].clone()];
    let e32: [Vec<f32>; 2] = [
        e64[0].iter().map(|v| *v as f32).collect(),
        e64[1].iter().map(|v| *v as f32).collect(),
    ];
    let (eri64, eri32) = (
        wide_integrals.eri().unwrap(),
        narrow_integrals.grid_eri().unwrap(),
    );
    let wide_hessian = Open {
        eri: &*eri64,
        c: [&c64[0], &c64[1]],
        nocc: state.particles,
        energies: [e64[0].as_slice(), e64[1].as_slice()],
        reaction: None,
    };
    let narrow_hessian = Open {
        eri: &*eri32,
        c: [&c32[0], &c32[1]],
        nocc: state.particles,
        energies: [e32[0].as_slice(), e32[1].as_slice()],
        reaction: None,
    };
    let size = wide_hessian.dimension();
    assert_eq!(size, narrow_hessian.dimension());
    let (dense64, dense32) = (
        wide_hessian.dense().unwrap(),
        narrow_hessian.dense().unwrap(),
    );
    compare(
        "open-shell Hessian (assembled)",
        dense64.as_slice(),
        &dense32.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
        HESSIAN_ULPS,
    );
    let z = rhs(size);
    compare(
        "open-shell Hessian (applied)",
        wide_hessian.apply(&z).unwrap().as_slice(),
        &widened(&narrow_hessian.apply(&narrowed(&z)).unwrap()),
        HESSIAN_ULPS,
    );
    for (route, above) in [("dense", 1000), ("matrix-free", 0)] {
        let (x64, _) = cphf::solve(&wide_hessian, &z, above).unwrap();
        let (x32, residual) = cphf::solve(&narrow_hessian, &narrowed(&z), above).unwrap();
        println!("float32 open-shell {route} solve residual {residual:.3e}");
        compare(
            &format!("open-shell {route} solution"),
            x64.as_slice(),
            &widened(&x32),
            SOLVE_ULPS,
        );
    }
}
