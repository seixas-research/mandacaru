//! The density gradient of the periodic meta-GGA against the product rule on the orbitals.
//!
//! A one-orbital density has `tau = tau_W = |grad rho|^2 / (8 rho)` at every point, so r2SCAN's
//! `alpha` vanishes. The crystal's kinetic density comes from the orbitals' spectral gradients,
//! its density gradient from the spectral derivative of the sampled density, whose band is twice
//! the orbitals' and so aliases on the orbital grid. This measures what the second choice costs
//! against the product rule `grad rho = 2 Re sum_ab D_ab (grad psi_a) psi_b^*` (the molecular
//! r2SCAN takes it since 2026-10-19): on H2 in a box (one orbital: the product-rule `tau_W` equals
//! `tau` exactly) and on H2O (a partial core, compact 2p orbitals), at Gamma, at two grids.
use crate::setup_shells_support;

use mandacaru_math::fft::Fft3;
use mandacaru_math::C64;
use setup_shells_support::*;

/// `field` (periodic samples on `shape`) Fourier-interpolated onto twice the points per axis:
/// exact for a band-limited field, so the product of two such orbitals is resolved there without
/// aliasing. The coarse points are every second fine point.
fn refine(ctx: &mandacaru_math::Context, field: &[C64], shape: [usize; 3]) -> Vec<C64> {
    let fine = [2 * shape[0], 2 * shape[1], 2 * shape[2]];
    if field.iter().all(|v| *v == C64::default()) {
        return vec![C64::default(); fine[0] * fine[1] * fine[2]];
    }
    let mut coefficients = field.to_vec();
    Fft3::new(ctx, shape)
        .unwrap()
        .transform(&mut coefficients, false)
        .unwrap();
    let mut out = vec![C64::default(); fine[0] * fine[1] * fine[2]];
    let wrap = |i: usize, n: usize, m: usize| if 2 * i <= n { i } else { m + i - n };
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let target = (wrap(i, shape[0], fine[0]) * fine[1] + wrap(j, shape[1], fine[1]))
                    * fine[2]
                    + wrap(k, shape[2], fine[2]);
                out[target] = coefficients[(i * shape[1] + j) * shape[2] + k];
            }
        }
    }
    Fft3::new(ctx, fine)
        .unwrap()
        .transform(&mut out, true)
        .unwrap();
    // The FFT pair's normalization, from the largest coarse value and its fine twin.
    let (index, _) = field
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.norm().total_cmp(&b.1.norm()))
        .unwrap();
    let (i, j, k) = (
        index / (shape[1] * shape[2]),
        (index / shape[2]) % shape[1],
        index % shape[2],
    );
    let twin = ((2 * i) * fine[1] + 2 * j) * fine[2] + 2 * k;
    let scale = field[index] / out[twin];
    for v in &mut out {
        *v *= scale;
    }
    out
}

#[test]
fn refinement_reproduces_a_band_limited_field() {
    let ctx = context();
    let shape = [6usize, 8, 10];
    let n: usize = shape.iter().product();
    let value = |x: f64, y: f64, z: f64| {
        let t = std::f64::consts::TAU;
        C64::new(
            (t * x).cos() + 0.3 * (2. * t * y).sin() + 0.1 * (t * (x + z)).cos(),
            0.2 * (t * z).sin(),
        )
    };
    let field: Vec<C64> = (0..n)
        .map(|i| {
            let (a, b, c) = (
                i / (shape[1] * shape[2]),
                (i / shape[2]) % shape[1],
                i % shape[2],
            );
            value(
                a as f64 / shape[0] as f64,
                b as f64 / shape[1] as f64,
                c as f64 / shape[2] as f64,
            )
        })
        .collect();
    let fine = refine(&ctx, &field, shape);
    let f = [2 * shape[0], 2 * shape[1], 2 * shape[2]];
    let miss = (0..fine.len())
        .map(|i| {
            let (a, b, c) = (i / (f[1] * f[2]), (i / f[2]) % f[1], i % f[2]);
            (fine[i]
                - value(
                    a as f64 / f[0] as f64,
                    b as f64 / f[1] as f64,
                    c as f64 / f[2] as f64,
                ))
            .norm()
        })
        .fold(0f64, f64::max);
    eprintln!(
        "refinement miss {miss:.2e}, |fine| {:.3e}",
        fine.iter().map(|v| v.norm_sqr()).sum::<f64>()
    );
    assert!(miss < 1e-12);
}
