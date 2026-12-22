//! The spin-orbit block between the spinor Bloch sums (`periodic::setup::spin_orbit`) of Si
//! `lda-fr`, SZ: the `(2, M, 2, M)` block (alpha first) is Hermitian, periodic in `G` and
//! Kramers degenerate, and the channels follow the projectors. Needs `MANDACARU_PAW_PATH`.
use crate::setup_shells_support;

use mandacaru_math::{linalg::eigen, Context, Error};
use mandacaru_models::spin_orbit::Coupling;
use mandacaru_periodic::{setup::spin_orbit::labels, setup::spin_orbit::matrices};
use nalgebra::{Cholesky, DMatrix, Matrix3};
use num_complex::Complex64;
use setup_shells_support::*;
use std::collections::BTreeMap;

/// The channels of the crystal's projectors (`models::spin_orbit::channels` on their labels).
fn channels(
    ctx: &Context,
    projectors: &[mandacaru_periodic::setup::spheres::Projector],
    couplings: &BTreeMap<(usize, usize), Coupling>,
) -> mandacaru_math::Result<Vec<mandacaru_models::spin_orbit::Channel>> {
    mandacaru_models::spin_orbit::channels(ctx, &labels(projectors), couplings, false)
}

struct Silicon {
    ctx: Context,
    cell: Cell,
    basis: Basis,
    projectors: Vec<mandacaru_periodic::setup::spheres::Projector>,
    couplings: BTreeMap<(usize, usize), Coupling>,
}
fn silicon() -> Silicon {
    let ctx = context();
    let cell = Cell::read("si_sz_lda_fr");
    let ds = dataset(&ctx, "lda-fr", "Si");
    let basis = minimal_basis(&ctx, &ds, &cell.centers, cell.filter_wavevector);
    let (projectors, couplings) = spin_orbit_list(&ctx, &ds, &cell.centers);
    Silicon {
        ctx,
        cell,
        basis,
        projectors,
        couplings,
    }
}
impl Silicon {
    fn block(&self, ks: &[[f64; 3]]) -> Vec<Complex64> {
        matrices::<f64>(
            &self.ctx,
            &self.basis.shells,
            &self.cell.lattice,
            ks,
            &self.projectors,
            &self.couplings,
        )
        .unwrap()
        .as_slice()
        .to_vec()
    }
}

/// The eigenvalues of `H x = e (S kron I2) x`, ascending.
fn spectrum(h: &[Complex64], s: &[Complex64], m: usize) -> Vec<f64> {
    let n = 2 * m;
    let metric = DMatrix::from_fn(n, n, |i, j| {
        if i / m == j / m {
            s[(i % m) * m + j % m]
        } else {
            Complex64::new(0., 0.)
        }
    });
    let l = Cholesky::new(metric).expect("S is positive definite").l();
    let h = DMatrix::from_fn(n, n, |i, j| h[i * n + j]);
    let left = l.solve_lower_triangular(&h).unwrap();
    let both = l.solve_lower_triangular(&left.adjoint()).unwrap().adjoint();
    eigen(both).unwrap().0
}

/// Gamma, an off-mesh point, and a point with its time-reversed partner.
fn mesh() -> Vec<[f64; 3]> {
    let k = probe().kpoints[0];
    vec![[0.; 3], [0.31, 0.2, -0.1], k, k.map(|x| -x)]
}

#[test]
fn the_block_is_not_empty_couples_the_spins_and_is_not_symmetric_in_alpha_and_beta() {
    let t = silicon();
    let ks = mesh();
    let got = t.block(&ks);
    let m = t.basis.shells.functions();
    assert_eq!(m, 8);
    assert_eq!(got.len(), ks.len() * 4 * m * m);
    // The block is not empty, couples the spins and is not symmetric in alpha and beta.
    let scale = got.iter().map(|v| v.norm()).fold(0., f64::max);
    assert!(scale > 1e-4);
    let (mut off, mut swap) = (0f64, 0f64);
    for i in 0..m {
        for j in 0..m {
            off = off.max(got[i * 2 * m + m + j].norm());
            swap = swap.max((got[i * 2 * m + j] - got[(m + i) * 2 * m + m + j]).norm());
        }
    }
    assert!(off > 1e-5 && swap > 1e-5, "{off:e} {swap:e}");
}

#[test]
fn the_block_is_hermitian_periodic_and_kramers_degenerate() {
    let t = silicon();
    let ks = mesh();
    let m = 8;
    // The spectra are taken in the identity metric: the symmetries that pair the levels are
    // unitary on the basis.
    let identity: Vec<Complex64> = (0..m * m)
        .map(|i| Complex64::new(if i / m == i % m { 1. } else { 0. }, 0.))
        .collect();
    let got = t.block(&ks);
    let size = 4 * m * m;
    // Hermitian.
    for k in 0..ks.len() {
        let h = &got[k * size..(k + 1) * size];
        let mut defect = 0f64;
        for i in 0..2 * m {
            for j in 0..2 * m {
                defect = defect.max((h[i * 2 * m + j] - h[j * 2 * m + i].conj()).norm());
            }
        }
        assert!(defect < 1e-14, "{defect:e}");
    }
    // Periodic in G: k and k + G give the same matrix.
    let a: Matrix3<f64> = t.cell.lattice;
    let b = a.try_inverse().unwrap().transpose() * (2. * std::f64::consts::PI);
    let g = b * nalgebra::Vector3::new(1., -1., 2.);
    let moved = [ks[2][0] + g[0], ks[2][1] + g[1], ks[2][2] + g[2]];
    let shifted = t.block(&[moved]);
    let defect = relative(&shifted, &got[2 * size..3 * size]);
    eprintln!("h^SO(k + G) against h^SO(k): {defect:e}");
    assert!(defect < 1e-11, "{defect:e}");
    // Time reversal: the spectrum at k and at -k, in the metric of the overlap, is the same.
    let metric = |_: usize| identity.as_slice();
    let plus = spectrum(&got[2 * size..3 * size], metric(2), m);
    let minus = spectrum(&got[3 * size..4 * size], metric(3), m);
    let kramers = plus
        .iter()
        .zip(&minus)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    eprintln!("Kramers, k against -k: {kramers:e}");
    assert!(kramers < 1e-11);
    let gamma = spectrum(&got[..size], metric(0), m);
    let pairs_at_gamma = (0..m)
        .map(|i| (gamma[2 * i] - gamma[2 * i + 1]).abs())
        .fold(0., f64::max);
    assert!(pairs_at_gamma < 1e-12, "{pairs_at_gamma:e}");
}

#[test]
fn channels_follow_the_projectors_and_refuse_incomplete_ones() {
    let t = silicon();
    let found = channels(&t.ctx, &t.projectors, &t.couplings).unwrap();
    // One channel per atom and l > 0 that carries the term.
    assert_eq!(found.len(), t.couplings.keys().filter(|k| k.1 > 0).count());
    for c in &found {
        assert_eq!(c.indices.as_slice().len(), (2 * c.l + 1) * c.radial);
        assert!(!c.real);
    }
    // A missing projector of the rectangle, a duplicated label, a coupling of the wrong size.
    let mut missing = t.projectors.clone();
    missing.remove(5);
    assert!(matches!(
        channels(&t.ctx, &missing, &t.couplings),
        Err(Error::Invalid(_))
    ));
    let mut twice = t.projectors.clone();
    twice.push(t.projectors[2].clone());
    assert!(channels(&t.ctx, &twice, &t.couplings).is_err());
    let mut wrong = t.couplings.clone();
    for c in wrong.values_mut() {
        c.values.pop();
    }
    assert!(channels(&t.ctx, &t.projectors, &wrong).is_err());
    // A crystal without the term: zeros of the same shape.
    let none = matrices::<f64>(
        &t.ctx,
        &t.basis.shells,
        &t.cell.lattice,
        &[[0.1, 0.2, 0.3]],
        &[],
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(none.as_slice().len(), 4 * 64);
    assert!(none.as_slice().iter().all(|v| v.norm() == 0.));
}

/// At float32 the block is formed in float32 (the projections and the contraction), not the
/// float64 block rounded once: it follows the float64 block to the float32 error of its
/// projections (amplified by the cancellation of the sum) and more than a tenth of its entries
/// differ from that block rounded to float32.
#[test]
fn the_float32_block_is_formed_in_float32_and_follows_the_float64_one() {
    let t = silicon();
    let ks = mesh();
    let wide = t.block(&ks);
    let narrow = matrices::<f32>(
        &t.ctx,
        &t.basis.shells,
        &t.cell.lattice,
        &ks,
        &t.projectors,
        &t.couplings,
    )
    .unwrap();
    let narrow = narrow.as_slice();
    assert_eq!(narrow.len(), wide.len());
    let scale = wide.iter().map(|v| v.norm()).fold(0., f64::max);
    assert!(scale > 1e-4);
    let (mut gap, mut differ) = (0f64, 0usize);
    for (a, b) in narrow.iter().zip(&wide) {
        let (re, im) = (b.re as f32, b.im as f32);
        if a.re != re || a.im != im {
            differ += 1;
        }
        gap = gap.max((Complex64::new(a.re as f64, a.im as f64) - b).norm());
    }
    println!(
        "float32 spin-orbit block: gap {:.3e} (scale {scale:.3e}), {differ}/{} differ",
        gap / scale,
        wide.len()
    );
    // The block is a cancellation: 64 projector products of size ~0.1 sum to entries of 6e-4, so
    // the 1e-6 error of the float32 projections (11 epsilons) reaches 1.5e-4 Ha in the block
    // (measured). The per-type gate is 3e-4 Ha, half the block's own scale.
    assert!(
        gap < 3e-4 && gap < 0.5 * scale,
        "float32 block mismatch {gap:e}"
    );
    assert!(
        differ * 10 > wide.len(),
        "block looks rounded once: {differ}/{}",
        wide.len()
    );
}
