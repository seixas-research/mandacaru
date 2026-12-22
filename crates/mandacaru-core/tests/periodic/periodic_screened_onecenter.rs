//! The one-center screened terms of the periodic hybrid as a model, without a
//! crystal: the complex harmonics as a rotation of the real ones, the species tables of the
//! record as one physical object in both projector bases, the energy and the operators
//! of `SphereModel` against the older `onecenter_hybrid::Hybrid` evaluator fed with the rotated
//! tensor, the operators as the derivative of the energy, and the controls that a wrong
//! convention fails these gates.
//!
//! Reads the shipped library: `MANDACARU_PAW_PATH`; a missing one fails the tests.
use crate::periodic_screened_onecenter_spinor_support;
use crate::periodic_screened_onecenter_support;

use mandacaru_math::{angular, Context, C64};
use mandacaru_paw::{
    onecenter::Basis, onecenter_hybrid::Hybrid, onecenter_hybrid::HybridAtom, pair_tables::layout,
    screened_atom::screened, screened_atom::ScreenedAtom, species_tables::SpeciesTables,
};
use mandacaru_periodic::{
    screened_augmentation::OneCenter, screened_onecenter::harmonic_rotation,
    screened_onecenter::Species, screened_onecenter::Sphere, screened_onecenter::SphereModel,
};
use nalgebra::DMatrix;
use periodic_screened_onecenter_spinor_support::remainder;
use periodic_screened_onecenter_support::*;

#[test]
fn the_complex_harmonics_are_a_unitary_rotation_of_the_real_ones() {
    let directions: [[f64; 3]; 4] = [
        [0.3, -0.5, 0.81],
        [-0.7, 0.2, -0.4],
        [0.1, 0.9, 0.35],
        [0.6, 0.6, -0.2],
    ];
    let mut worst = 0f64;
    for l in 0..=4usize {
        let s = harmonic_rotation(l);
        worst = worst.max((&s * s.adjoint() - Matrix::identity(2 * l + 1, 2 * l + 1)).norm());
        for d in directions {
            let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let d = [d[0] / norm, d[1] / norm, d[2] / norm];
            for m in -(l as i32)..=l as i32 {
                let mixed: C64 = (-(l as i32)..=l as i32)
                    .map(|k| {
                        s[((m + l as i32) as usize, (k + l as i32) as usize)]
                            * angular::cartesian(l, k, d)
                    })
                    .sum();
                worst = worst.max((mixed - angular::complex(l, m, d)).norm());
            }
        }
    }
    println!("complex harmonics against the rotated real ones, l <= 4: {worst:.2e}");
    assert!(worst < 1e-13);
}

/// The terms of the record's oxygen (pbe-sr, omega 0.11) in one projector basis, and the
/// reference density matrix of the species in that basis, in the projector layout.
fn oxygen(ctx: &Context, basis: Basis) -> (ScreenedAtom, DMatrix<f64>) {
    let record = read(ctx, "pbe-sr", "O");
    let tables = SpeciesTables::from_record(ctx, &record, basis).unwrap();
    let view = tables.view();
    let projectors = layout(&view);
    let atom = screened(ctx, &view, &projectors, OMEGA).unwrap();
    let reference = DMatrix::from_fn(projectors.len(), projectors.len(), |a, b| {
        let (pa, pb) = (&projectors[a], &projectors[b]);
        if pa.channel == pb.channel && pa.m == pb.m {
            view.channels[pa.channel].reference[(pa.radial, pb.radial)]
        } else {
            0.
        }
    });
    (atom, reference)
}

/// `Delta W^SR` as `sum_k w_k F_k (x) F_k` read two ways: the Frobenius norm of the tensor from
/// the overlaps of its factors, and from its weights alone (the factors are orthonormal
/// eigenvectors of the pair tensor, so the norm is `sqrt(sum w^2)`).
fn tensor_norms(atom: &ScreenedAtom) -> (f64, f64) {
    let mut overlaps = 0f64;
    for (a, wa) in atom.factors.iter().zip(&atom.weights) {
        for (b, wb) in atom.factors.iter().zip(&atom.weights) {
            let overlap: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            overlaps += wa * wb * overlap * overlap;
        }
    }
    let weights: f64 = atom.weights.iter().map(|w| w * w).sum();
    (overlaps.sqrt(), weights.sqrt())
}

/// The three one-center terms of the hybrid at the density matrix `d`: the pair term
/// `(1/2) D . Delta W^SR . D`, the one-body term `V . D` and the constant.
fn one_center_terms(atom: &ScreenedAtom, d: &DMatrix<f64>) -> [f64; 3] {
    let dot = |m: &DMatrix<f64>| m.component_mul(d).sum();
    let pair: f64 = atom
        .factors
        .iter()
        .zip(&atom.weights)
        .map(|(f, w)| w * dot(f).powi(2))
        .sum();
    [0.5 * pair, dot(&atom.v), atom.constant]
}

#[test]
fn the_oxygen_terms_of_the_record_are_one_physical_object_in_both_projector_bases() {
    // What the terms of one species must satisfy whatever dataset generation the record is of
    // (the pbe-sr oxygen file was rewritten on 2026-11-13 and 2026-11-16, and the screened
    // core-valence exchange entered `V` and the constant on 2026-11-18; the numbers the
    // earlier pins held have no standing after either, and no number is pinned here):
    //  1. the tensor is the sum of its orthonormal eigen-factors;
    //  2. the screened core-valence exchange lies between the bare one (omega -> 0, Fourier
    //     transform 4 pi / k^2) and zero (omega -> infinity), since `1 - exp(-k^2 / 4 omega^2)`
    //     rises from 0 to 1 and the entries on the diagonal are negative;
    //  3. the three terms evaluated on the species' own reference density matrix do not depend
    //     on the projector basis, raw or dual: they are one-center energies of one state.
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let (raw, d_raw) = oxygen(&ctx, Basis::Raw);
    let (dual, d_dual) = oxygen(&ctx, Basis::Dual);
    for (name, atom) in [("raw", &raw), ("dual", &dual)] {
        let (overlaps, weights) = tensor_norms(atom);
        println!(
            "O pbe-sr {name}: |Delta W^SR| {overlaps:.10} (weights {weights:.10}), constant {:.10}",
            atom.constant
        );
        // Non-empty, not a size: the norm depends on the projector radii of the file (the
        // 2026-12-21 pbe-sr O, p radius 1.25, gives 0.80 in the dual basis).
        assert!(overlaps > 1e-2, "{name}: an empty tensor");
        assert!(
            (overlaps - weights).abs() < 1e-9 * weights,
            "{name}: {overlaps} against {weights}"
        );
        assert!(
            atom.core_exchange.amax() > 1e-2,
            "{name}: oxygen carries a 1s core"
        );
        assert!((&atom.core_exchange - atom.core_exchange.transpose()).amax() < 1e-13);
    }

    let (raw_terms, dual_terms) = (
        one_center_terms(&raw, &d_raw),
        one_center_terms(&dual, &d_dual),
    );
    for (term, (r, d)) in ["pair", "one-body", "constant"]
        .iter()
        .zip(raw_terms.iter().zip(&dual_terms))
    {
        println!("O pbe-sr {term}: raw {r:.10}, dual {d:.10}");
        assert!(
            (r - d).abs() < 1e-7 * r.abs().max(1.),
            "{term}: raw {r} against dual {d}"
        );
    }

    // Screening orders the core-valence exchange: bare <= screened <= 0 on the diagonal.
    let record = read(&ctx, "pbe-sr", "O");
    let tables = SpeciesTables::from_record(&ctx, &record, Basis::Raw).unwrap();
    let view = tables.view();
    let projectors = layout(&view);
    let bare = screened(&ctx, &view, &projectors, 1e-6).unwrap();
    for i in 0..projectors.len() {
        let (b, s) = (bare.core_exchange[(i, i)], raw.core_exchange[(i, i)]);
        assert!(
            b <= s + 1e-9 && s <= 1e-12,
            "projector {i}: bare {b}, screened {s}"
        );
    }
}

fn model_of(ctx: &Context, set: &str, symbol: &str) -> (SphereModel, Hybrid, usize) {
    let (atom, projectors) = terms(ctx, set, symbol, Basis::Raw);
    let n = projectors.len();
    let members: Vec<usize> = (0..n).collect();
    let hybrid = Hybrid::new(
        vec![HybridAtom {
            members,
            tensor: rotated_tensor(&atom, &projectors),
            v: atom.v.clone(),
        }],
        n,
        FRACTION,
        atom.constant,
    )
    .unwrap();
    let (atom_again, _) = terms(ctx, set, symbol, Basis::Raw);
    let model = SphereModel::new(
        vec![Species::new(atom_again, &projectors)],
        vec![Sphere {
            offset: 0,
            species: 0,
        }],
        n,
        FRACTION,
    )
    .unwrap();
    (model, hybrid, n)
}

fn largest(m: &Matrix) -> f64 {
    m.iter().map(|v| v.norm()).fold(0., f64::max)
}

#[test]
fn the_restricted_and_spinor_terms_equal_the_older_evaluator_on_the_rotated_tensor() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let (model, hybrid, n) = model_of(&ctx, "lda-sr", "Si");
    // Restricted: one matrix holding both spins.
    let total = density(n, 0.4, 2.0);
    let mine = model.collinear(&ctx, std::slice::from_ref(&total)).unwrap();
    let theirs = hybrid.evaluate(&ctx, &[&slice(&total)]).unwrap();
    // The older evaluator returns the operator of the Hamiltonian (-fraction included).
    let from_theirs = Matrix::from_fn(n, n, |i, j| theirs.operators[0].as_slice()[i * n + j]);
    let operator_gap =
        largest(&(mine.operators[0].clone() * C64::new(-FRACTION, 0.) - &from_theirs));
    let energy_gap = (mine.energy - theirs.energy).abs();
    println!(
        "Si restricted: energy {:.10} against {:.10} ({energy_gap:.2e}); operator {operator_gap:.2e}",
        mine.energy, theirs.energy
    );
    assert!(energy_gap < 1e-12 * theirs.energy.abs().max(1.));
    assert!(operator_gap < 1e-11);

    // A spinor with no spin-orbit coupling and equal spins is the restricted case.
    let mut spinor = Matrix::zeros(2 * n, 2 * n);
    for s in 0..2 {
        spinor
            .view_mut((s * n, s * n), (n, n))
            .copy_from(&(total.clone() * C64::new(0.5, 0.)));
    }
    let terms = model.spinor(&ctx, &spinor).unwrap();
    assert!((terms.energy - mine.energy).abs() < 1e-12);
    // A general spinor against `evaluate_spinor`.
    let blocks = [
        [density(n, 0.1, 0.7), density(n, 0.9, 0.2)],
        [density(n, 0.9, 0.2).adjoint(), density(n, 1.3, 0.5)],
    ];
    let mut general = Matrix::zeros(2 * n, 2 * n);
    for s in 0..2 {
        for t in 0..2 {
            general
                .view_mut((s * n, t * n), (n, n))
                .copy_from(&blocks[s][t]);
        }
    }
    let flat = [
        [slice(&blocks[0][0]), slice(&blocks[0][1])],
        [slice(&blocks[1][0]), slice(&blocks[1][1])],
    ];
    let theirs = hybrid
        .evaluate_spinor(
            &ctx,
            [[&flat[0][0], &flat[0][1]], [&flat[1][0], &flat[1][1]]],
        )
        .unwrap();
    let mine = model.spinor(&ctx, &general).unwrap();
    // The older evaluator has no magnetization remainder: the model adds `-fraction P` of the
    // sphere's vector magnetization (and its operator), written out independently by `remainder`.
    let (atom, _) = periodic_screened_onecenter_support::terms(&ctx, "lda-sr", "Si", Basis::Raw);
    let (extra_energy, extra_operator) = remainder(&ctx, &atom, &general);
    assert!(
        extra_energy.abs() > 1e-6,
        "the remainder must be active here"
    );
    let from_theirs = Matrix::from_fn(2 * n, 2 * n, |i, j| {
        theirs.operators[0].as_slice()[i * 2 * n + j]
    }) - extra_operator * C64::new(FRACTION, 0.);
    let operator_gap =
        largest(&(mine.operators[0].clone() * C64::new(-FRACTION, 0.) - &from_theirs));
    let expected = theirs.energy + extra_energy;
    println!(
        "Si spinor: energy {:.10} against {expected:.10}; operator {operator_gap:.2e}",
        mine.energy
    );
    assert!((mine.energy - expected).abs() < 1e-12 * expected.abs().max(1.));
    assert!(operator_gap < 1e-11);
}

#[test]
fn the_unrestricted_energy_adds_the_polarization_and_its_operators_are_the_derivative() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let (model, hybrid, n) = model_of(&ctx, "lda-sr", "Si");
    let up = density(n, 0.2, 1.1);
    let down = density(n, 0.8, 0.6);
    let both = model.collinear(&ctx, &[up.clone(), down.clone()]).unwrap();
    // The older evaluator has no polarization: the difference is -fraction P, with the
    // same P the species code gives for these spin densities.
    let theirs = hybrid
        .evaluate(&ctx, &[&slice(&up), &slice(&down)])
        .unwrap();
    let (atom, _) = terms(&ctx, "lda-sr", "Si", Basis::Raw);
    let pol = atom
        .polarization
        .evaluate(&ctx, &up.map(|z| z.re), &down.map(|z| z.re))
        .unwrap();
    println!(
        "Si unrestricted: energy {:.10}; older evaluator {:.10}; -a P {:.10}",
        both.energy,
        theirs.energy,
        -FRACTION * pol.energy
    );
    assert!(
        pol.energy.abs() > 1e-6,
        "the polarization must be active here"
    );
    assert!((both.energy - theirs.energy + FRACTION * pol.energy).abs() < 1e-12);
    // Equal spins: the polarization vanishes and the energy is the restricted one.
    let same = model.collinear(&ctx, &[up.clone(), up.clone()]).unwrap();
    let restricted = model.collinear(&ctx, &[&up * C64::new(2., 0.)]).unwrap();
    assert!((same.energy - restricted.energy).abs() < 1e-12);

    // The operators are dE/dP_s: a Hermitian perturbation, central differences.
    let step = 1e-4;
    let mut worst = 0f64;
    for s in 0..2 {
        let delta = density(n, 2.1 + s as f64, 0.05) - density(n, 3.4, 0.03);
        let mut plus = [up.clone(), down.clone()];
        let mut minus = plus.clone();
        plus[s] += &delta * C64::new(step, 0.);
        minus[s] -= &delta * C64::new(step, 0.);
        let numeric = (model.collinear(&ctx, &plus).unwrap().energy
            - model.collinear(&ctx, &minus).unwrap().energy)
            / (2. * step);
        let analytic = -FRACTION * (&both.operators[s] * &delta).trace().re;
        // The operator is in the convention of K: the energy changes by -fraction tr(O dP).
        worst = worst.max((numeric - analytic).abs() / analytic.abs().max(1e-6));
    }
    println!("Si: operators against the finite-difference derivative of the energy: {worst:.2e}");
    assert!(worst < 1e-5);
}

#[test]
fn a_zero_fraction_adds_no_energy_and_the_model_is_hermitian() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let (atom, projectors) = terms(&ctx, "lda-sr", "Si", Basis::Raw);
    let n = projectors.len();
    let none = SphereModel::new(
        vec![Species::new(atom, &projectors)],
        vec![Sphere {
            offset: 0,
            species: 0,
        }],
        n,
        0.,
    )
    .unwrap();
    let (up, down) = (density(n, 0.2, 1.1), density(n, 0.8, 0.6));
    let terms = none.collinear(&ctx, &[up.clone(), down.clone()]).unwrap();
    // The energy is -fraction times the terms: exactly nothing at fraction 0 (-0.0 == 0.0).
    assert!(terms.energy == 0.);
    // The operators (in the convention of K, which the solver multiplies by the fraction) are
    // Hermitian, as the exchange matrices they join.
    let (model, _, _) = model_of(&ctx, "lda-sr", "Si");
    let both = model.collinear(&ctx, &[up, down]).unwrap();
    for operator in &both.operators {
        let skew = largest(&(operator - operator.adjoint()));
        println!("operator skew part {skew:.2e}");
        assert!(skew < 1e-12 * largest(operator));
    }
}
