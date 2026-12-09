//! The deferred gradient of an evaluation (`QuantumProblem::probe`) gives the bits of the evaluation
//! it replaces: the energy at once and the gradient when the optimizer asks for it.
use crate::product_ansatz_support;

use mandacaru_algebra::Scalar;
use product_ansatz_support::problem;

/// The deferred gradient of a probe, forced after the energy was read, is the evaluation's: the
/// same energy and gradient bits for a product ansatz, and for a summed one whose derivative rows
/// stay in the forward pass.
fn probe_is_the_evaluation<T: Scalar>(
    threads: usize,
    modes: usize,
    electrons: [usize; 2],
    operators: usize,
) {
    let (problem, indices, theta) = problem::<T>(threads, modes, electrons, operators);
    for trotter in [true, false] {
        if !trotter && modes > 12 {
            continue;
        }
        let full = problem.evaluate(&indices, &theta, trotter).unwrap();
        let probe = problem.probe(&indices, &theta, trotter).unwrap();
        assert_eq!(
            probe.energy.report().to_bits(),
            full.energy.report().to_bits(),
            "{threads} {modes} {trotter}: energy"
        );
        let gradient = probe.into_gradient().unwrap();
        assert_eq!(
            gradient
                .iter()
                .map(|g| g.report().to_bits())
                .collect::<Vec<_>>(),
            full.gradient
                .iter()
                .map(|g| g.report().to_bits())
                .collect::<Vec<_>>(),
            "{threads} {modes} {trotter}: gradient"
        );
    }
}

#[test]
fn a_probe_gives_the_energy_and_gradient_of_an_evaluation() {
    probe_is_the_evaluation::<f64>(1, 12, [3, 3], 6);
    probe_is_the_evaluation::<f32>(1, 12, [3, 3], 6);
    probe_is_the_evaluation::<f64>(8, 20, [4, 4], 8);
    probe_is_the_evaluation::<f32>(8, 20, [4, 4], 8);
}
