//! The matrix terms of the crystal stress (`periodic::stress_terms::pulay`, plan S-1..S-5) on a
//! hand-built frozen state: two k-points (the first is Gamma on the periodic fixtures, where the
//! alias-mean symbol of the kinetic term differs from the mean-vector one), fractional
//! occupations, a rough local potential, random channel potentials. Each term of the
//! `Breakdown` is compared, for ALL nine `(a, b)` entries unsymmetrized, with the central
//! difference of the frozen energy piece rebuilt at the strained cell (`oracle::matrix_energies`:
//! Bloch sums, `kinetic_form`, short-range spheres and projections of the carried cell, the
//! node values of the potential and `D`, `W` fixed). Needs `MANDACARU_PAW_PATH`.
//!
//! The LiH case also carries a +U operator `O` in `D_ion + sum_a m_a B_a + O`: the projection
//! contraction must reproduce the difference with `O` in the oracle's operator as well.
mod periodic_gradient_crystals_support;
mod periodic_stress_support;
mod setup_gradients_support;
mod setup_pulay_support;
mod setup_shells_support;
mod strain_samples_support;
mod strain_support;

use mandacaru_periodic::{gradient::Term, stress_terms::SpinMatrices, stress_terms::Strain};
use periodic_stress_support::{
    gates::{bites, gate, map},
    oracle, World, GAMMA,
};

const GATE: f64 = 1e-8;
const STEP: f64 = 1e-5;

/// The kinetic symbol is the alias MEAN of `Q_a Q_b`. At Gamma a frequency sits on the Nyquist
/// faces, where the product of the mean vectors (zero there) is another number; the control forms
/// the term with the wrong symbol and must miss the central difference of `kinetic_form` by more
/// than 100 gates, the right symbol must meet the gate. Needs a cell whose aliases differ.
fn symbol(case: &'static str) {
    let w = World::new(case, &[0], "lda").at(&[GAMMA]);
    let got = w.with_setup(None, |setup, frozen| {
        let density = w.bands[0].density();
        let matrices = [SpinMatrices {
            weighted: density.clone(),
            density,
        }];
        let directions: Vec<_> = setup.directions().as_slice().to_vec();
        let values = setup
            .matrix_strain(0, &frozen.fields, &matrices, &[Term::Kinetic], &directions)
            .unwrap();
        let weight = 2.0 * w.weights[0];
        map(&[[0.; 3]; 3], |a, b, _| weight * values[0][0][a * 3 + b])
    });
    let mut fd = [[0.; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            fd[a][b] = oracle::central(a, b, STEP, |e| [oracle::kinetic_energy(&w, e)])[0];
        }
    }
    gate("kinetic at Gamma", &got, &fd, GATE);
    let [right, wrong] = oracle::symbol_terms(&w);
    let mean_vector = map(&got, |a, b, x| x - right[a][b] + wrong[a][b]);
    bites(
        "kinetic symbol from the mean vectors",
        &mean_vector,
        &fd,
        GATE,
    );
}

#[test]
fn the_alias_mean_kinetic_symbol_si() {
    symbol("si");
}

#[test]
fn the_alias_mean_kinetic_symbol_al2() {
    symbol("al2");
}
