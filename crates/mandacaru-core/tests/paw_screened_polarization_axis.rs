//! The spheres' non-collinear remainder in the molecule's one spin axis (RD3.17d,
//! `paw::screened_polarization::vector`, `Polarization::evaluate_vector_about_axis`) on a toy
//! species: no molecule.
//!
//! `P = (F[2 n_+] + F[2 n_-]) / 2 - F[max(n_0, 0)]`, `n_pm = max((n_0 +- u . m) / 2, 0)`, with `u`
//! GIVEN (the axis of the grid, the same for every sphere), is checked against an oracle that
//! rebuilds the radial fields from the waves; the explicit operators `O^a = dP/dQ^a` at `u` held
//! fixed and the axis derivative `dP/du` (which the molecular engine folds into the grid's one axis
//! response) against finite differences of that oracle, also with an active clamp; the collinear
//! limit against `Polarization::evaluate` for a one-signed and for a sign-changing `m_z` (the
//! pointwise `|m|` of the local frame differs from it there); and the symmetries: exactly nothing
//! without an axis, rotation covariance of the energy, the operators and `dP/du`.
mod paw_screened_polarization_vector_support;

use nalgebra::DMatrix;
use paw_screened_polarization_vector_support::*;

const AMPLITUDE: [f64; 3] = [0.25, 0.2, 0.3];
/// The operators and `dP/du` against the finite difference of the oracle (fourth order, the
/// step below).
const GATE: f64 = 1e-8;
const STEP: f64 = 1e-3;
/// The step along `u`. With an active clamp the oracle has kinks at the nodes whose branch `n_pm`
/// the step carries through zero, and the finite difference at the step of 1e-3 misses `dP/du` by
/// 4.7e-6 to 1.7e-5 there (measured 2026-11-22); a tenth of the step crosses fewer of them and
/// gives 1.1e-12 to 9.3e-11 (inactive clamp 6.8e-10 to 4.0e-9 at the round-off of the small
/// derivative), the fourth-order difference staying far above round-off.
const AXIS_STEP: f64 = 1e-4;

/// A unit axis that is not the principal axis of the toy's magnetization, so that `u . m` and
/// `|m|` differ at every node.
fn axis() -> [f64; 3] {
    let v = [0.3, -0.5, 0.8];
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.map(|x| x / norm)
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1e-300)
}
fn zeros(toy: &Toy) -> Pauli {
    std::array::from_fn(|_| DMatrix::zeros(toy.size(), toy.size()))
}
fn along(toy: &Toy, a: usize) -> Pauli {
    let mut dq = zeros(toy);
    dq[a] = toy.varied(0.53 + 0.29 * a as f64);
    dq
}

#[test]
fn the_energy_is_the_oracle_of_the_one_axis_prescription() {
    let (ctx, toy) = (context(), toy());
    let q = toy.pauli(AMPLITUDE);
    let seen = oracle_in(&ctx, &toy, &q, Total::Unclamped, Some(axis()));
    let terms = toy
        .polarization
        .evaluate_vector_about_axis(&ctx, &q, axis())
        .unwrap();
    let local = toy.polarization.evaluate_vector(&ctx, &q).unwrap();
    println!(
        "P(u) {:.12e} oracle {:.12e} ({:.2e}); local frame {:.9e}; F[n_0] {:.9e}",
        terms.energy,
        seen.energy,
        relative(terms.energy, seen.energy),
        local.energy,
        terms.unpolarized
    );
    assert!(terms.energy.abs() > 1e-6, "the remainder must be active");
    assert_eq!(seen.clamped, 0, "no clamp may be active in this gate");
    assert!(relative(terms.energy, seen.energy) < 1e-10);
    assert!(
        relative(terms.energy, local.energy) > 1e-3,
        "the axis frame must differ from the local one on this sphere"
    );
    assert_eq!(terms.unpolarized, local.unpolarized);
}

/// The operators and `dP/du` against the oracle: the five directions in `Q`, then the three
/// components of `u`.
fn against_the_oracle(toy: &Toy, q: &Pauli, total: Total, label: &str) -> ([f64; 5], [f64; 3]) {
    let ctx = context();
    let u = axis();
    let terms = toy
        .polarization
        .evaluate_vector_about_axis(&ctx, q, u)
        .unwrap();
    let mut directions: Vec<Pauli> = (0..4).map(|a| along(toy, a)).collect();
    directions.push(std::array::from_fn(|a| {
        toy.varied(0.71 + 0.17 * a as f64) * 0.5
    }));
    let mut operators = [0.; 5];
    for (i, dq) in directions.iter().enumerate() {
        let numeric = derivative(toy, q, dq, STEP, &|s| {
            oracle_in(&ctx, toy, s, total, Some(u)).energy
        });
        let analytic = contract(&terms.operators, dq);
        assert!(
            analytic.abs() > 1e-6,
            "{label} direction {i}: derivative {analytic:e}"
        );
        operators[i] = relative(numeric, analytic);
    }
    // `u` is a free three-vector here: the derivative is the partial one, `P(u + e)`.
    let mut axis_gaps = [0.; 3];
    for b in 0..3 {
        let at = |e: f64| {
            let mut v = u;
            v[b] += e;
            oracle_in(&ctx, toy, q, total, Some(v)).energy
        };
        let numeric = (-at(2. * AXIS_STEP) + 8. * at(AXIS_STEP) - 8. * at(-AXIS_STEP)
            + at(-2. * AXIS_STEP))
            / (12. * AXIS_STEP);
        let analytic = terms.axis_derivative[b];
        assert!(
            analytic.abs() > 1e-6,
            "{label} axis component {b}: derivative {analytic:e}"
        );
        axis_gaps[b] = relative(numeric, analytic);
    }
    println!(
        "{label}: against the finite difference of the oracle, operators {operators:?}, dP/du {axis_gaps:?} ({:?})",
        terms.axis_derivative
    );
    (operators, axis_gaps)
}

#[test]
fn the_operators_and_the_axis_derivative_are_the_derivatives_of_the_energy() {
    let toy = toy();
    let q = toy.pauli(AMPLITUDE);
    let seen = oracle_in(&context(), &toy, &q, Total::Unclamped, Some(axis()));
    assert_eq!(seen.clamped, 0);
    let (operators, axis_gaps) = against_the_oracle(&toy, &q, Total::Unclamped, "inactive clamp");
    assert!(operators.iter().all(|g| *g < GATE), "{operators:?}");
    assert!(axis_gaps.iter().all(|g| *g < GATE), "{axis_gaps:?}");
}

#[test]
fn with_an_active_clamp_they_are_the_derivatives_of_the_clamped_energy() {
    // `|u . m| > n_0` at some nodes: the derivatives are those of the clamped energy with the
    // UNCLAMPED total.
    let toy = toy();
    let q = toy.pauli([1.6, 1.2, 1.9]);
    let seen = oracle_in(&context(), &toy, &q, Total::Unclamped, Some(axis()));
    println!(
        "clamp gate: {} nodes clamped inside the sphere",
        seen.clamped
    );
    assert!(seen.clamped > 3, "the clamp must be active");
    let (operators, axis_gaps) = against_the_oracle(&toy, &q, Total::Unclamped, "active clamp");
    assert!(operators.iter().all(|g| *g < GATE), "{operators:?}");
    assert!(axis_gaps.iter().all(|g| *g < GATE), "{axis_gaps:?}");
}

/// A sphere whose `m_z(r)` changes sign across the radius: the s channel up, the p channel down.
fn sign_changing(toy: &Toy) -> Pauli {
    let mut q = zeros(toy);
    q[0] = toy.reference() * 1.5;
    q[3] = {
        let d0 = toy.reference();
        DMatrix::from_fn(toy.size(), toy.size(), |a, b| {
            let sign = if toy.projectors[a].channel == 0 {
                1.
            } else {
                -1.8
            };
            0.3 * sign * d0[(a, b)]
        })
    };
    q
}

#[test]
fn along_z_a_sign_changing_m_z_is_the_collinear_two_spin_evaluation() {
    // With `u` along z the spin densities follow `m_z` through zero, as the collinear `evaluate`
    // builds them; the pointwise `|m|` of the local frame swaps `n_+` and `n_-` there.
    let (ctx, toy) = (context(), toy());
    let q = sign_changing(&toy);
    let seen = oracle_in(&ctx, &toy, &q, Total::Unclamped, Some([0., 0., 1.]));
    assert!(
        seen.sign_changes >= 1 && seen.clamped == 0,
        "m_z must change sign (changes {}), no clamp (clamped {})",
        seen.sign_changes,
        seen.clamped
    );
    let terms = toy
        .polarization
        .evaluate_vector_about_axis(&ctx, &q, [0., 0., 1.])
        .unwrap();
    let local = toy.polarization.evaluate_vector(&ctx, &q).unwrap();
    let (up, down) = ((&q[0] + &q[3]) * 0.5, (&q[0] - &q[3]) * 0.5);
    let collinear = toy.polarization.evaluate(&ctx, &up, &down).unwrap();
    let worst = [
        relative(terms.energy, collinear.energy),
        relative(terms.unpolarized, collinear.unpolarized),
        ((&terms.operators[0] + &terms.operators[3]) - &collinear.up)
            .abs()
            .max()
            / collinear.up.abs().max(),
        ((&terms.operators[0] - &terms.operators[3]) - &collinear.down)
            .abs()
            .max()
            / collinear.down.abs().max(),
        terms.operators[1].abs().max() + terms.operators[2].abs().max(),
        terms.axis_derivative[0].abs() + terms.axis_derivative[1].abs(),
    ];
    println!(
        "sign-changing m_z ({} changes), u = z, against evaluate(D_up, D_dn): energy, F, O_up, O_dn, transverse operators, transverse dP/du {worst:?}; local frame {:.9e} against {:.9e}",
        seen.sign_changes, local.energy, terms.energy
    );
    assert!(collinear.energy.abs() > 1e-6);
    assert!(worst[..4].iter().all(|w| *w < 1e-12), "{worst:?}");
    assert_eq!(
        (worst[4], worst[5]),
        (0., 0.),
        "a state along u has no transverse operator and no transverse dP/du"
    );
    assert!(
        relative(local.energy, collinear.energy) > 1e-4,
        "the local frame must differ here"
    );
    // The same axis reversed swaps the spin densities: the same energy, the spin-swapped
    // operators.
    let flipped = toy
        .polarization
        .evaluate_vector_about_axis(&ctx, &q, [0., 0., -1.])
        .unwrap();
    assert_eq!(flipped.energy, terms.energy);
    assert_eq!(flipped.operators[3], terms.operators[3]);
}

#[test]
fn without_an_axis_there_is_exactly_nothing() {
    let (ctx, toy) = (context(), toy());
    let q = toy.pauli(AMPLITUDE);
    let terms = toy
        .polarization
        .evaluate_vector_about_axis(&ctx, &q, [0.; 3])
        .unwrap();
    let local = toy.polarization.evaluate_vector(&ctx, &q).unwrap();
    assert_eq!(terms.energy, 0.);
    assert!(terms.operators.iter().all(|o| o.iter().all(|v| *v == 0.)));
    assert_eq!(terms.axis_derivative, [0.; 3]);
    assert_eq!(terms.unpolarized, local.unpolarized);
}

#[test]
fn the_energy_is_invariant_and_the_operators_and_dp_du_covariant_under_a_global_rotation() {
    let (ctx, toy) = (context(), toy());
    let q = toy.pauli(AMPLITUDE);
    let base = toy
        .polarization
        .evaluate_vector_about_axis(&ctx, &q, axis())
        .unwrap();
    let (mut energy_gap, mut operator_gap, mut axis_gap) = (0f64, 0f64, 0f64);
    for (about, angle) in [
        ([1., 0.4, -0.7], 0.9),
        ([0., 1., 0.], 1.3),
        ([0.3, -0.5, 0.2], 2.6),
    ] {
        let r = rotation(about, angle);
        let turned_axis: [f64; 3] =
            std::array::from_fn(|a| (0..3).map(|b| r[a][b] * axis()[b]).sum());
        let turned = toy
            .polarization
            .evaluate_vector_about_axis(&ctx, &rotate(&q, &r), turned_axis)
            .unwrap();
        energy_gap = energy_gap.max(relative(turned.energy, base.energy));
        let expected = rotate(&base.operators, &r);
        for a in 0..4 {
            operator_gap = operator_gap.max(
                (&turned.operators[a] - &expected[a]).abs().max() / base.operators[a].abs().max(),
            );
        }
        let expected: [f64; 3] = std::array::from_fn(|a| {
            (0..3)
                .map(|b| r[a][b] * base.axis_derivative[b])
                .sum::<f64>()
        });
        let scale = base
            .axis_derivative
            .iter()
            .fold(0f64, |m, v| m.max(v.abs()));
        for a in 0..3 {
            axis_gap = axis_gap.max((turned.axis_derivative[a] - expected[a]).abs() / scale);
        }
    }
    println!(
        "rotation: energy {energy_gap:.2e}, operators {operator_gap:.2e}, dP/du {axis_gap:.2e}"
    );
    assert!(energy_gap < 1e-12 && operator_gap < 1e-12 && axis_gap < 1e-12);
}

fn rotation(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    let u: Vec<f64> = axis.iter().map(|x| x / norm).collect();
    let (s, c) = angle.sin_cos();
    let mut r = [[0.; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let cross = if a == b {
                0.
            } else {
                let k = 3 - a - b;
                let sign = if (b + 3 - a) % 3 == 1 { 1. } else { -1. };
                sign * u[k]
            };
            r[a][b] = c * f64::from(a == b) + (1. - c) * u[a] * u[b] - s * cross;
        }
    }
    r
}
fn rotate(q: &Pauli, r: &[[f64; 3]; 3]) -> Pauli {
    std::array::from_fn(|a| {
        if a == 0 {
            q[0].clone()
        } else {
            (0..3).map(|b| &q[b + 1] * r[a - 1][b]).sum()
        }
    })
}

#[test]
fn a_nonfinite_axis_or_a_component_that_does_not_match_the_layout_is_refused() {
    let (ctx, toy) = (context(), toy());
    let mut q = toy.pauli(AMPLITUDE);
    assert!(toy
        .polarization
        .evaluate_vector_about_axis(&ctx, &q, [f64::NAN, 0., 1.])
        .is_err());
    q[2] = DMatrix::zeros(toy.size() - 1, toy.size() - 1);
    assert!(toy
        .polarization
        .evaluate_vector_about_axis(&ctx, &q, axis())
        .is_err());
}
