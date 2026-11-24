//! The spheres' non-collinear remainder of the molecule's noncollinear gradient functional
//! (RD3.24 NC-3, `paw::screened_polarization::vector`, `Polarization::evaluate_vector_gradient`) on
//! a toy species: no molecule.
//!
//! `P = 4 pi int r^2 f dr - F[max(n_0, 0)]`, `f` the (b2) reduction of the spin-scaled pair of the
//! short-range exchange on the radial charge, magnetization and their radial slopes
//! (`models::noncollinear_gga`), the same function of `(n, m, grad n, grad m)` that the grid takes.
//! It has no axis and no frame, so:
//!
//! - the energy is the closed form of the mixture of an oracle that shares no code with it;
//! - the operators `O^a = dP/dQ^a` are the whole derivative of that energy (finite differences of
//!   the oracle, with an active clamp too);
//! - a collinear density along any direction `e` is `Polarization::evaluate` exactly, a sign
//!   change of `m(r)` inside the sphere included (G5's unit twin), with no transverse operator;
//! - the energy is invariant and the operators covariant under a global rotation of the
//!   magnetization (G6);
//! - without magnetization it is zero.
mod paw_screened_polarization_vector_support;

use nalgebra::DMatrix;
use paw_screened_polarization_vector_support::*;

const AMPLITUDE: [f64; 3] = [0.25, 0.2, 0.3];
/// The operators against the finite difference of the oracle (fourth order, the step below).
const GATE: f64 = 1e-8;
const STEPS: [f64; 4] = [2e-3, 1e-3, 5e-4, 2.5e-4];

/// A unit direction that is none of the coordinate axes.
fn direction() -> [f64; 3] {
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
fn the_energy_is_the_closed_form_of_the_mixture() {
    let (ctx, toy) = (context(), toy());
    let q = toy.pauli(AMPLITUDE);
    let seen = oracle_gradient(&ctx, &toy, &q, direction());
    let terms = toy.polarization.evaluate_vector_gradient(&ctx, &q).unwrap();
    let local = toy.polarization.evaluate_vector(&ctx, &q).unwrap();
    println!(
        "P {:.12e} oracle {:.12e} ({:.2e}); local frame {:.9e}; F[n_0] {:.9e}",
        terms.energy,
        seen.energy,
        relative(terms.energy, seen.energy),
        local.energy,
        terms.unpolarized
    );
    assert!(terms.energy.abs() > 1e-6, "the remainder must be active");
    assert_eq!(seen.clamped, 0, "no clamp may be active in this gate");
    assert!(relative(terms.energy, seen.energy) < 1e-9);
    assert!(
        relative(terms.energy, local.energy) > 1e-4,
        "the gradient functional must differ from the local frame on this sphere"
    );
    assert_eq!(terms.unpolarized, local.unpolarized);
}

/// The five directions in `Q` against the finite difference of the oracle.
fn against_the_oracle(toy: &Toy, q: &Pauli, label: &str) -> [f64; 5] {
    let ctx = context();
    let terms = toy.polarization.evaluate_vector_gradient(&ctx, q).unwrap();
    let mut directions: Vec<Pauli> = (0..4).map(|a| along(toy, a)).collect();
    directions.push(std::array::from_fn(|a| {
        toy.varied(0.71 + 0.17 * a as f64) * 0.5
    }));
    let mut gaps = [0.; 5];
    for (i, dq) in directions.iter().enumerate() {
        let analytic = contract(&terms.operators, dq);
        assert!(
            analytic.abs() > 1e-6,
            "{label} direction {i}: derivative {analytic:e}"
        );
        // The step scan: the fourth-order difference's truncation falls with the step, and the
        // hole function's slope kink (where a spin channel's reduced gradient crosses one) leaves
        // an error that a node crossing it adds at the steps that reach it; the gate is the best
        // resolved step.
        let by_step: Vec<f64> = STEPS
            .iter()
            .map(|&step| {
                let numeric = derivative(toy, q, dq, step, &|s| {
                    oracle_gradient(&ctx, toy, s, direction()).energy
                });
                relative(numeric, analytic)
            })
            .collect();
        println!("{label} direction {i}: gap by step {STEPS:?}: {by_step:?}");
        gaps[i] = by_step.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    }
    println!("{label}: against the finite difference of the oracle {gaps:?}");
    gaps
}

#[test]
fn the_operators_are_the_derivatives_of_the_energy() {
    let toy = toy();
    let q = toy.pauli(AMPLITUDE);
    let seen = oracle_gradient(&context(), &toy, &q, direction());
    assert_eq!(seen.clamped, 0);
    let gaps = against_the_oracle(&toy, &q, "inactive clamp");
    assert!(gaps.iter().all(|g| *g < GATE), "{gaps:?}");
}

#[test]
fn with_an_active_clamp_they_are_the_derivatives_of_the_clamped_energy() {
    // `|m| > n_0` at some nodes: the frame densities are clamped at zero there and the total is
    // the unclamped charge.
    let toy = toy();
    let q = toy.pauli([1.6, 1.2, 1.9]);
    let seen = oracle_gradient(&context(), &toy, &q, direction());
    println!(
        "clamp gate: {} nodes clamped inside the sphere",
        seen.clamped
    );
    assert!(seen.clamped > 3, "the clamp must be active");
    let gaps = against_the_oracle(&toy, &q, "active clamp");
    assert!(gaps.iter().all(|g| *g < GATE), "{gaps:?}");
}

/// A sphere whose magnetization changes sign across the radius along the direction `e`: the s
/// channel up, the p channel down.
fn sign_changing(toy: &Toy, e: [f64; 3]) -> Pauli {
    let d0 = toy.reference();
    let spin = DMatrix::from_fn(toy.size(), toy.size(), |a, b| {
        let sign = if toy.projectors[a].channel == 0 {
            1.
        } else {
            -1.8
        };
        0.3 * sign * d0[(a, b)]
    });
    std::array::from_fn(|a| if a == 0 { &d0 * 1.5 } else { &spin * e[a - 1] })
}

#[test]
fn a_sign_changing_collinear_magnetization_is_the_two_spin_evaluation_in_any_direction() {
    // `m = s(r) e` for a fixed unit `e` (not a coordinate axis): the spin densities follow `s`
    // through zero, as the collinear `evaluate` builds them; the pointwise `|m|` of the local frame
    // swaps `n_+` and `n_-` there.
    let (ctx, toy) = (context(), toy());
    let e = direction();
    let q = sign_changing(&toy, e);
    let seen = oracle_gradient(&ctx, &toy, &q, e);
    assert!(
        seen.sign_changes >= 1 && seen.clamped == 0,
        "m must change sign (changes {}), no clamp (clamped {})",
        seen.sign_changes,
        seen.clamped
    );
    let terms = toy.polarization.evaluate_vector_gradient(&ctx, &q).unwrap();
    let local = toy.polarization.evaluate_vector(&ctx, &q).unwrap();
    // `Q^a = e_a (Q_up - Q_dn)`, so the spin matrices are `(Q^0 +- Q_s) / 2` with `Q_s = e . Q`.
    let spin = (0..3).fold(DMatrix::zeros(toy.size(), toy.size()), |sum, a| {
        sum + &q[a + 1] * e[a]
    });
    let (up, down) = ((&q[0] + &spin) * 0.5, (&q[0] - &spin) * 0.5);
    let collinear = toy.polarization.evaluate(&ctx, &up, &down).unwrap();
    let projected = (0..3).fold(DMatrix::zeros(toy.size(), toy.size()), |sum, a| {
        sum + &terms.operators[a + 1] * e[a]
    });
    let worst = [
        relative(terms.energy, collinear.energy),
        relative(terms.unpolarized, collinear.unpolarized),
        ((&terms.operators[0] + &projected) - &collinear.up)
            .abs()
            .max()
            / collinear.up.abs().max(),
        ((&terms.operators[0] - &projected) - &collinear.down)
            .abs()
            .max()
            / collinear.down.abs().max(),
    ];
    // The part of `O^a` perpendicular to `e` is the transverse operator of a collinear state: zero.
    let transverse = (0..3)
        .map(|a| (&terms.operators[a + 1] - &projected * e[a]).abs().max())
        .fold(0f64, f64::max)
        / projected.abs().max();
    println!(
        "sign-changing m ({} changes) along e, against evaluate(D_up, D_dn): energy, F, O_up, O_dn {worst:?}, transverse operators {transverse:.2e}; local frame {:.9e} against {:.9e}",
        seen.sign_changes, local.energy, terms.energy
    );
    assert!(collinear.energy.abs() > 1e-6);
    assert!(worst.iter().all(|w| *w < 1e-12), "{worst:?}");
    assert!(transverse < 1e-12, "{transverse:e}");
    assert!(
        relative(local.energy, collinear.energy) > 1e-4,
        "the local frame must differ here"
    );
    // The same collinear state with its magnetization reversed swaps the spin densities: the same
    // energy, the reversed magnetization operators.
    let reversed: Pauli = std::array::from_fn(|a| if a == 0 { q[0].clone() } else { -&q[a] });
    let flipped = toy
        .polarization
        .evaluate_vector_gradient(&ctx, &reversed)
        .unwrap();
    assert!(relative(flipped.energy, terms.energy) < 1e-13);
    for a in 1..4 {
        assert!(
            (&flipped.operators[a] + &terms.operators[a]).abs().max()
                < 1e-12 * terms.operators[a].abs().max().max(1e-300)
        );
    }
}

#[test]
fn without_magnetization_there_is_nothing() {
    let (ctx, toy) = (context(), toy());
    let q = toy.pauli(AMPLITUDE);
    let active = toy.polarization.evaluate_vector_gradient(&ctx, &q).unwrap();
    let mut none = zeros(&toy);
    none[0] = q[0].clone();
    let terms = toy
        .polarization
        .evaluate_vector_gradient(&ctx, &none)
        .unwrap();
    let local = toy.polarization.evaluate_vector(&ctx, &none).unwrap();
    let scale = active
        .operators
        .iter()
        .map(|o| o.abs().max())
        .fold(0f64, f64::max);
    let size = terms
        .operators
        .iter()
        .map(|o| o.abs().max())
        .fold(0f64, f64::max);
    println!(
        "m = 0: P {:e} (magnetized {:e}), largest operator {size:e} (magnetized {scale:e})",
        terms.energy, active.energy
    );
    assert!(terms.energy.abs() < 1e-13 * active.energy.abs());
    assert!(size < 1e-12 * scale, "{size:e} of {scale:e}");
    assert_eq!(terms.unpolarized, local.unpolarized);
}

#[test]
fn the_corner_of_the_layer_gives_the_operators_of_the_small_regimes() {
    // The magnetic operators of a magnetization scaled by `e` are `e` times a function that is even in
    // `e`: `O^a(e) / e` at `e = 1e-4` (the small regimes' quotient of first partials, where `|m| / n`
    // and `omega~` are of the order 1e-5) and at `e = 1e-10` (below `ORIGIN`: the point function's
    // Hessian, `SpinScaled::hessian`, multiplies a nonzero `m` there) are the same limit.
    let (ctx, toy) = (context(), toy());
    let q = toy.pauli(AMPLITUDE);
    let at = |e: f64| {
        toy.polarization
            .evaluate_vector_gradient(&ctx, &scaled(&q, e))
            .unwrap()
    };
    let reference = at(1e-4);
    for e in [1e-6, 1e-8, 1e-10] {
        let terms = at(e);
        let mut worst = 0f64;
        let mut size = 0f64;
        for a in 1..4 {
            let (scaled_terms, scaled_reference) = (
                terms.operators[a].map(|v| v / e),
                reference.operators[a].map(|v| v / 1e-4),
            );
            worst = worst.max((&scaled_terms - &scaled_reference).abs().max());
            size = size.max(scaled_reference.abs().max());
        }
        println!("e = {e:e}: |O(e) / e - O(1e-4) / 1e-4| = {worst:.2e} of {size:.2e}");
        assert!(size > 1e-4, "the magnetic operators must be active");
        assert!(worst < 1e-5 * size, "e = {e:e}: {worst:e} of {size:e}");
    }
}

#[test]
fn the_energy_is_invariant_and_the_operators_covariant_under_a_global_rotation() {
    let (ctx, toy) = (context(), toy());
    let q = toy.pauli(AMPLITUDE);
    let base = toy.polarization.evaluate_vector_gradient(&ctx, &q).unwrap();
    let (mut energy_gap, mut operator_gap) = (0f64, 0f64);
    for (about, angle) in [
        ([1., 0.4, -0.7], 0.9),
        ([0., 1., 0.], 1.3),
        ([0.3, -0.5, 0.2], 2.6),
    ] {
        let r = rotation(about, angle);
        let turned = toy
            .polarization
            .evaluate_vector_gradient(&ctx, &rotate(&q, &r))
            .unwrap();
        energy_gap = energy_gap.max(relative(turned.energy, base.energy));
        let expected = rotate(&base.operators, &r);
        for a in 0..4 {
            operator_gap = operator_gap.max(
                (&turned.operators[a] - &expected[a]).abs().max() / base.operators[a].abs().max(),
            );
        }
    }
    println!("rotation: energy {energy_gap:.2e}, operators {operator_gap:.2e}");
    assert!(energy_gap < 1e-12 && operator_gap < 1e-12);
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
fn a_component_that_does_not_match_the_layout_is_refused() {
    let (ctx, toy) = (context(), toy());
    let mut q = toy.pauli(AMPLITUDE);
    q[2] = DMatrix::zeros(toy.size() - 1, toy.size() - 1);
    assert!(toy.polarization.evaluate_vector_gradient(&ctx, &q).is_err());
}
