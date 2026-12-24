//! The double-group labels of the roots of a spinor reference.
//!
//! A root `s = (X, Y)` of the response is a change `dD = sum X_ia |a><i| + Y_ia |i><a|` of the
//! density; an operation `g` of an Abelian subgroup of the double group turns it into `U dD U^+`,
//! whose amplitudes in the reference's own spinors are `X' = conj(W_oo) X W_vv^T` and
//! `Y' = W_oo Y W_vv^+` with `W = C^+ U C` (`C` the canonical spinors; the occupied and the empty
//! spaces are invariant when the reference is). The states of a group of equal roots span a space
//! the operations act on by the unitary matrices `H_g[a, b] = h(s_a, g s_b)` (`h` the
//! indefinite product the states are orthonormal in); their eigenvectors, found jointly through a
//! generic Hermitian combination of the commuting `H_g`, are the states of one irrep each, with
//! the character `+-i` (a half turn or a mirror) or `+-1` (the inversion) as the eigenvalue. A
//! state is labeled when it is an eigenvector of every generator to [`IRREP_PURITY`]; the caller
//! turns each group into those eigenvectors (a unitary combination of the states of a group of
//! equal roots is the same root space, so every sum over the group is unchanged).
use super::{ExcitationSymmetry, IRREP_PURITY, MIXED};
use crate::real::MolecularReal;
use crate::{spinor_irreps::double_generators, MolecularIntegrals};
use mandacaru_math::{linalg::eigen, product, raised_tolerance, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The labels and the unitary turn of each group of equal roots.
pub(super) struct Adapted<R: MolecularReal> {
    pub symmetry: ExcitationSymmetry,
    /// `(first state, V)` of each group of two or more states: the new states are
    /// `X'_j = sum_a V[a, j] X_a`, `Y'_j = sum_a conj(V[a, j]) Y_a`.
    pub rotations: Vec<(usize, Matrix<R>)>,
}

/// The indefinite product of two states `h(s, s') = <X, X'> - conj(<Y, Y'>)`.
fn product_of<R: MolecularReal>(
    a: &(Matrix<R>, Matrix<R>),
    b: &(Matrix<R>, Matrix<R>),
) -> Complex<R> {
    a.0.dotc(&b.0) - a.1.dotc(&b.1).conj()
}

/// The labels of the states with amplitudes `plus = X + Y`, `minus = X - Y` (each `o x v`, in the
/// canonical spinors `orbitals`, occupied first) of energies `energies`, or the reason there are
/// none.
pub(super) fn adapt<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    orbitals: &Matrix<R>,
    o: usize,
    energies: &[R],
    plus: &[Matrix<R>],
    minus: &[Matrix<R>],
) -> Result<Adapted<R>> {
    let unavailable = |reason: String| Adapted {
        symmetry: ExcitationSymmetry::unavailable(reason),
        rotations: Vec::new(),
    };
    let generators = match double_generators(integrals)? {
        Ok(generators) => generators,
        Err(reason) => return Ok(unavailable(reason)),
    };
    let n = orbitals.nrows();
    let v = n - o;
    let _memory = integrals.context.reserve(product(&[
        generators.lifts.len() + 3,
        n,
        n,
        std::mem::size_of::<Complex<R>>(),
    ])?)?;
    let (co, cv) = (orbitals.columns(0, o), orbitals.columns(o, v));
    // `W_oo`, `conj(W_oo)`, `W_vv^T` and `W_vv^+` of every generator, and the occupied-empty
    // blocks: nonzero when the operation does not leave the occupied spinors alone.
    let tolerance = raised_tolerance::<R>(1e-6, 1 << 10);
    let mut turns = Vec::with_capacity(generators.lifts.len());
    for lift in &generators.lifts {
        let woo = co.adjoint() * lift * co;
        let wvv = cv.adjoint() * lift * cv;
        let leak = (co.adjoint() * lift * cv)
            .iter()
            .fold(R::ZERO, |a, z| a.larger(z.re.hyp(z.im)));
        if leak > tolerance {
            return Ok(unavailable(format!(
                "the occupied spinors are not invariant under the group of the molecule (the \
                 operation takes them into the empty ones by {leak:.1e}): an open shell or a \
                 broken symmetry"
            )));
        }
        turns.push((woo.map(|z| z.conj()), woo, wvv.transpose(), wvv.adjoint()));
    }
    let count = plus.len();
    let half = Complex::new(R::constant(0.5), R::ZERO);
    let states: Vec<(Matrix<R>, Matrix<R>)> = (0..count)
        .map(|q| ((&plus[q] + &minus[q]) * half, (&plus[q] - &minus[q]) * half))
        .collect();
    let mut labels = vec![String::new(); count];
    let mut impurity = vec![0.; count];
    let mut rotations = Vec::new();
    let equal = R::constant(super::DEGENERATE_ROOTS);
    let mut first = 0;
    while first < count {
        let mut last = first + 1;
        while last < count && energies[last] - energies[last - 1] < equal {
            last += 1;
        }
        let members = &states[first..last];
        let k = members.len();
        // `H_g[a, b] = h(s_a, g s_b)` of the group.
        let acting: Vec<Matrix<R>> = turns
            .iter()
            .map(|(woo_conj, woo, wvv_t, wvv_adj)| {
                let moved: Vec<(Matrix<R>, Matrix<R>)> = members
                    .iter()
                    .map(|(x, y)| (woo_conj * x * wvv_t, woo * y * wvv_adj))
                    .collect();
                DMatrix::from_fn(k, k, |a, b| product_of(&members[a], &moved[b]))
            })
            .collect();
        // The joint eigenvectors of the commuting unitaries: a generic Hermitian combination of
        // their Hermitian and anti-Hermitian parts.
        let turn = if k > 1 {
            let mut combination = Matrix::<R>::zeros(k, k);
            for (g, h) in acting.iter().enumerate() {
                let (w1, w2) = (1. + 0.37 * g as f64, 0.53 + 0.29 * g as f64);
                let scale = R::constant(0.5 * w1);
                let hermitian = (h + h.adjoint()).map(|z| z * scale);
                let phase = Complex::new(R::ZERO, R::constant(-0.5 * w2));
                let skew = (h - h.adjoint()).map(|z| z * phase);
                combination += hermitian + skew;
            }
            let combination = (&combination + combination.adjoint()) * half;
            let (_, vectors) = eigen(combination)?;
            Some(vectors)
        } else {
            None
        };
        let rotated: Vec<Matrix<R>> = acting
            .iter()
            .map(|h| match &turn {
                Some(vectors) => vectors.adjoint() * h * vectors,
                None => h.clone(),
            })
            .collect();
        for j in 0..k {
            let mut bits = 0usize;
            let mut worst = R::ZERO;
            for (g, h) in rotated.iter().enumerate() {
                let eigenvalue = h[(j, j)];
                let sign = if generators.double_valued[g] {
                    eigenvalue.im
                } else {
                    eigenvalue.re
                };
                if sign < R::ZERO {
                    bits |= 1 << g;
                }
                let kept: R = (0..k).map(|l| h[(l, j)].norm_sqr()).sum();
                worst = worst.larger(R::ONE - kept);
            }
            impurity[first + j] = worst.report().max(0.);
            labels[first + j] = if impurity[first + j] <= IRREP_PURITY {
                generators.irrep_names[bits].clone()
            } else {
                MIXED.to_string()
            };
        }
        if let Some(vectors) = turn {
            rotations.push((first, vectors));
        }
        first = last;
    }
    let mut transitions: Vec<(String, usize)> = Vec::new();
    for label in &labels {
        match transitions.iter_mut().find(|(name, _)| name == label) {
            Some((_, held)) => *held += 1,
            None => transitions.push((label.clone(), 1)),
        }
    }
    Ok(Adapted {
        symmetry: ExcitationSymmetry {
            subgroup: generators.subgroup,
            transitions,
            labels,
            impurity,
            blocked: false,
            reason: None,
            leakage: None,
        },
        rotations,
    })
}
