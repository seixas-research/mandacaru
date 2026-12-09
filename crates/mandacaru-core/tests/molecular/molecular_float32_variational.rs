//! The Coulomb kernels and the Coulomb forms of the variational gradient
//! (`variational_gradient::kernels`, `variational_gradient::forms`) in float32 arithmetic, against
//! float64 on the same molecule.
//!
//! The molecule is H2 with an s and p set on each atom (eight orbitals). The orbitals are one fixed
//! orthonormal set (the Q of a generic matrix), the matrices and tensors the kernels and forms
//! contract with are fixed generic ones, so the two precisions answer the same question. A kernel
//! output (`J(d)`, the model block `(r c | b d)`, the occupied-virtual integrals, `(J, K)` and
//! `J - K/2` of a response) is compared as the largest difference over the largest float64 value,
//! in float32 epsilons. A set of forms is compared through the pair-matrix tensor it stands for,
//! `sum_k lambda_k x_k (x) x_k`, which does not depend on the eigenvector gauge or on the order of
//! the forms. Every value is printed beside its bound.
use crate::paw_forces_support;

use mandacaru_math::Context;
use mandacaru_molecular::variational_gradient::forms::{
    cross_forms, exchange_forms, pair_forms, two_body_forms, Form, FormSet,
};
use mandacaru_molecular::variational_gradient::kernels::{
    coulomb_exchange, fock_response, Factors,
};
use nalgebra::DMatrix;
use paw_forces_support::synthetic::{integrals, integrals_float32};

/// The bound of a kernel output, in float32 epsilons of the largest float64 value of it. Measured
/// 11.9 to 33.5 epsilons (the exchange of a response and the occupied-virtual integrals the
/// largest); the bound is about four times that.
const KERNEL_ULPS: f64 = 128.;

/// The bound of a set of forms (the tensor `sum lambda x (x) x`), in float32 epsilons of its
/// largest float64 value: the eigenvectors of the pair matrix carry the rounding of the matrix,
/// and the eigenpairs below a few roundings of the largest are dropped. Measured 3.3 to 4.9
/// epsilons; the bound is about four times the largest.
const FORM_ULPS: f64 = 20.;

/// A generic matrix with entries of both signs, `m x n`.
pub(crate) fn generic(m: usize, n: usize, seed: f64) -> DMatrix<f64> {
    DMatrix::from_fn(m, n, |i, j| ((i * 7 + j * 3 + 1) as f64 * seed).sin())
}

pub(crate) fn symmetric(m: usize, seed: f64) -> DMatrix<f64> {
    let x = generic(m, m, seed);
    (&x + x.transpose()) * 0.5
}

pub(crate) fn narrow(x: &DMatrix<f64>) -> DMatrix<f32> {
    x.map(|v| v as f32)
}

pub(crate) fn wide(x: &DMatrix<f32>) -> Vec<f64> {
    x.iter().map(|v| f64::from(*v)).collect()
}

/// The tensor `sum_k lambda_k x_k (x) x_k` of a set of forms, row-major `[p][r][q][s]`.
fn tensor(forms: &[(f64, DMatrix<f64>)]) -> Vec<f64> {
    let r = forms.first().map_or(0, |(_, x)| x.nrows());
    let mut out = vec![0.; r.pow(4)];
    for (lambda, x) in forms {
        for p in 0..r {
            for q in 0..r {
                for u in 0..r {
                    for s in 0..r {
                        out[((p * r + q) * r + u) * r + s] += lambda * x[(p, q)] * x[(u, s)];
                    }
                }
            }
        }
    }
    out
}

fn tensor64(forms: &[Form<f64>]) -> Vec<f64> {
    tensor(
        &forms
            .iter()
            .map(|f| (f.lambda, f.dense()))
            .collect::<Vec<_>>(),
    )
}

fn tensor32(forms: &[Form<f32>]) -> Vec<f64> {
    tensor(
        &forms
            .iter()
            .map(|f| (f64::from(f.lambda), f.dense().map(f64::from)))
            .collect::<Vec<_>>(),
    )
}

/// Compares two arrays as the largest difference over the largest float64 value, in float32
/// epsilons, and asserts the bound.
pub(crate) fn compare(name: &str, wide: &[f64], narrow: &[f64], bound: f64) {
    assert_eq!(wide.len(), narrow.len(), "{name}");
    let scale = wide.iter().fold(0f64, |s, v| s.max(v.abs()));
    let worst = wide
        .iter()
        .zip(narrow)
        .fold(0f64, |d, (x, y)| d.max((x - y).abs()));
    let limit = bound * f64::from(f32::EPSILON) * scale;
    println!(
        "float32 against float64 {name}: {worst:.3e} over {scale:.3e} ({:.1} epsilons), bound \
         {limit:.3e} ({bound} epsilons)",
        worst / (f64::from(f32::EPSILON) * scale)
    );
    assert!(scale > 0., "{name} vanishes: the case tests nothing");
    assert!(worst <= limit, "{name}: {worst:e} > {limit:e}");
}

#[test]
fn the_float32_kernels_are_the_float64_ones_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = [[0., 0., -0.7], [0., 0., 0.7]];
    let wide_integrals = integrals(&ctx, &positions, "lda");
    let narrow_integrals = integrals_float32(&ctx, &positions, "lda", 1);
    let (eri64, eri32) = (
        wide_integrals.eri().unwrap(),
        narrow_integrals.grid_eri().unwrap(),
    );
    let m = wide_integrals.m();
    let c64 = generic(m, m, 0.61).qr().q();
    let c32 = narrow(&c64);
    let (f64s, f32s) = (
        Factors::new(&eri64).unwrap(),
        Factors::new(&eri32).unwrap(),
    );

    let d = symmetric(m, 0.37);
    compare(
        "J(d)",
        f64s.coulomb(&d).as_slice(),
        &wide(&f32s.coulomb(&narrow(&d))),
        KERNEL_ULPS,
    );

    let t = 3;
    let ct64 = c64.columns(0, t).into_owned();
    let ct32 = narrow(&ct64);
    compare(
        "the model block (r c | b d)",
        &f64s.model_block(&c64, &ct64),
        &f32s
            .model_block(&c32, &ct32)
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>(),
        KERNEL_ULPS,
    );

    let (co64, cv64) = (
        c64.columns(0, 2).into_owned(),
        c64.columns(2, m - 2).into_owned(),
    );
    compare(
        "the occupied-virtual integrals (ia|jb)",
        f64s.ov_matrix(&co64, &cv64).as_slice(),
        &wide(&f32s.ov_matrix(&narrow(&co64), &narrow(&cv64))),
        KERNEL_ULPS,
    );

    let x = symmetric(m, 0.53);
    let (j64, k64) = coulomb_exchange(&eri64, &c64, &x);
    let (j32, k32) = coulomb_exchange(&eri32, &c32, &narrow(&x));
    compare("J of a response", j64.as_slice(), &wide(&j32), KERNEL_ULPS);
    compare("K of a response", k64.as_slice(), &wide(&k32), KERNEL_ULPS);
    compare(
        "J - K/2 of a response",
        fock_response(&eri64, &c64, &x).as_slice(),
        &wide(&fock_response(&eri32, &c32, &narrow(&x))),
        KERNEL_ULPS,
    );
}

#[test]
fn the_float32_forms_are_the_float64_ones_to_float32_accuracy() {
    let (t, m) = (3usize, 6usize);
    // The model block: a generic two-body tensor over t orbitals (the form builder symmetrizes it).
    let two64: Vec<f64> = (0..t.pow(4)).map(|k| ((k + 1) as f64 * 0.29).sin()).collect();
    let two32: Vec<f32> = two64.iter().map(|v| *v as f32).collect();
    compare(
        "the model-block forms",
        &tensor64(&two_body_forms(&two64, t).unwrap()),
        &tensor32(&two_body_forms(&two32, t).unwrap()),
        FORM_ULPS,
    );

    // A Coulomb cross density and the exchange forms of a Fock-type response.
    let (a64, b64) = (symmetric(m, 0.41), symmetric(m, 0.23));
    let (mut set64, mut set32) = (FormSet::<f64>::new(), FormSet::<f32>::new());
    cross_forms(&mut set64, &a64, &b64, 0.8);
    cross_forms(&mut set32, &narrow(&a64), &narrow(&b64), 0.8);
    let l64 = symmetric(m, 0.47);
    let orbitals64 = DMatrix::<f64>::identity(m, 2);
    exchange_forms(&mut set64, &l64, &orbitals64, -1.).unwrap();
    exchange_forms(&mut set32, &narrow(&l64), &narrow(&orbitals64), -1.).unwrap();
    compare(
        "the cross and exchange forms",
        &tensor64(&set64.finish().unwrap()),
        &tensor32(&set32.finish().unwrap()),
        FORM_ULPS,
    );

    // The forms of an occupied-virtual pair matrix over two spaces.
    let q = generic(m, m, 0.71).qr().q();
    let spaces64 = [
        (q.columns(0, 2).into_owned(), q.columns(2, 4).into_owned()),
        (q.columns(0, 3).into_owned(), q.columns(3, 3).into_owned()),
    ];
    let total = 2 * 4 + 3 * 3;
    let matrix64 = symmetric(total, 0.33);
    let (mut set64, mut set32) = (FormSet::<f64>::new(), FormSet::<f32>::new());
    pair_forms(
        &mut set64,
        &[
            (&spaces64[0].0, &spaces64[0].1),
            (&spaces64[1].0, &spaces64[1].1),
        ],
        &matrix64,
        0.5,
    )
    .unwrap();
    let spaces32: Vec<(DMatrix<f32>, DMatrix<f32>)> = spaces64
        .iter()
        .map(|(o, v)| (narrow(o), narrow(v)))
        .collect();
    pair_forms(
        &mut set32,
        &[
            (&spaces32[0].0, &spaces32[0].1),
            (&spaces32[1].0, &spaces32[1].1),
        ],
        &narrow(&matrix64),
        0.5,
    )
    .unwrap();
    compare(
        "the occupied-virtual pair forms",
        &tensor64(&set64.finish().unwrap()),
        &tensor32(&set32.finish().unwrap()),
        FORM_ULPS,
    );
}
