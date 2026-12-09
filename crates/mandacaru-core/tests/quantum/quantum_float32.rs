//! A quantum problem in float32: every number from the Hamiltonian to the energy is a float32, and
//! the instance is checked against the float64 one on the same Hamiltonian, with the state-memory
//! saving.
use mandacaru_algebra::{sparse::SparseMatrix, Basis, Encoding, Operator, Scalar};
use mandacaru_math::{storage::Precision, Context, C64};
use mandacaru_quantum::{
    dynamics::qpe, dynamics::Propagator, optimizer, search::vasqa::SearchOptions, QuantumProblem,
    SolveOptions,
};
use num_complex::Complex;

fn context(megabytes: usize) -> Context {
    Context::new(Some(1), megabytes << 20).unwrap()
}
fn entered<T: Scalar>(value: C64) -> Complex<T> {
    Complex::new(T::constant(value.re), T::constant(value.im))
}
/// Half-filled Hubbard chain (t = 1, U = 2), `n` spatial orbitals, Jordan-Wigner.
fn hubbard<T: Scalar>(ctx: &Context, n: usize, sector: bool) -> QuantumProblem<T> {
    let encoding = Encoding::new("jordan_wigner", 2 * n, [n / 2, n / 2]).unwrap();
    let mut h = Operator::<T>::new(ctx, 2 * n, &[]).unwrap();
    let mut add = |ladders: &[(usize, bool)], value: f64| {
        let term = encoding.monomial::<T>(ctx, ladders).unwrap();
        h = h.add(ctx, &term, entered(C64::new(value, 0.))).unwrap();
    };
    for spin in 0..2 {
        for i in 0..n - 1 {
            let (a, b) = (i + spin * n, i + 1 + spin * n);
            add(&[(a, true), (b, false)], -1.);
            add(&[(b, true), (a, false)], -1.);
        }
    }
    for i in 0..n {
        add(&[(i, true), (i, false), (i + n, true), (i + n, false)], 2.);
    }
    QuantumProblem::new(
        ctx,
        Encoding::new("jordan_wigner", 2 * n, [n / 2, n / 2]).unwrap(),
        h,
        sector,
        false,
        true,
    )
    .unwrap()
}
fn parameters<T: Scalar>(count: usize) -> Vec<T> {
    (0..count)
        .map(|k| T::constant(0.3 * ((k * 7 + 3) % 11) as f64 / 11. - 0.1))
        .collect()
}

#[test]
fn a_float32_problem_stores_complex64_and_agrees_with_the_float64_state() {
    let ctx = context(256);
    {
        let problem = hubbard::<f32>(&ctx, 4, true);
        let indices: Vec<usize> = (0..4).collect();
        let value = problem.evaluate(&indices, &[0.1f32; 4], true).unwrap();
        assert_eq!(value.state.precision(), Precision::Float32);
        assert!((value.state.norm_squared() - 1.).abs() < 1e-5);
        let reference = hubbard::<f64>(&ctx, 4, true);
        let exact = reference.evaluate(&indices, &[0.1; 4], true).unwrap();
        assert_eq!(exact.state.precision(), Precision::Float64);
        for (i, w) in exact.state.as_slice().iter().enumerate() {
            let narrow = value.state.amplitude(i);
            assert!((w.re - f64::from(narrow.re)).abs() < 1e-5);
            assert!((w.im - f64::from(narrow.im)).abs() < 1e-5);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn energy_and_gradient_agree_to_float32_rounding_in_both_ansatz_forms() {
    let ctx = context(256);
    {
        for n in [4, 5] {
            for sector in [true, false] {
                let high = hubbard::<f64>(&ctx, n, sector);
                let low = hubbard::<f32>(&ctx, n, sector);
                let count = 6;
                let indices: Vec<usize> = (0..count).collect();
                let theta = parameters::<f64>(count);
                let narrow = parameters::<f32>(count);
                for trotter in [true, false] {
                    let a = high.evaluate(&indices, &theta, trotter).unwrap();
                    let b = low.evaluate(&indices, &narrow, trotter).unwrap();
                    assert!(
                        (a.energy - f64::from(b.energy)).abs() < 2e-5,
                        "{n} {sector} {trotter}"
                    );
                    for (x, y) in a.gradient.iter().zip(&b.gradient) {
                        assert!((x - f64::from(*y)).abs() < 2e-5, "{n} {sector} {trotter}");
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn sparse_dense_and_matrix_free_hamiltonians_agree_in_float32() {
    let ctx = context(256);
    {
        let mut energies = Vec::new();
        for storage in 0..3 {
            let mut problem = hubbard::<f32>(&ctx, 4, true);
            if storage == 1 {
                problem.dense = Some(
                    problem
                        .hamiltonian
                        .dense(&ctx, problem.register("test").unwrap())
                        .unwrap(),
                );
            }
            if storage == 2 {
                problem.sparse = Some(
                    SparseMatrix::new(
                        &ctx,
                        problem.register("test").unwrap(),
                        &problem.hamiltonian,
                    )
                    .unwrap(),
                );
            }
            let value = problem
                .evaluate(&[0, 1, 2], &[0.2f32, -0.1, 0.15], false)
                .unwrap();
            energies.push((value.energy, value.gradient));
        }
        for other in &energies[1..] {
            assert!((other.0 - energies[0].0).abs() < 2e-5);
            for (x, y) in other.1.iter().zip(&energies[0].1) {
                assert!((x - y).abs() < 2e-5);
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn options<T: Scalar>() -> SolveOptions<T> {
    SolveOptions {
        adapt: true,
        trotter: true,
        max_growth: 4,
        gradient_tolerance: Some(1e-4),
        optimizer: optimizer::Options {
            tolerance: Some(1e-5),
            max_iterations: 60,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn a_14_qubit_solve_in_float32_stays_within_the_quantum_gate() {
    // 7 spatial orbitals: 14 qubits. The gate is |dE| <= 5e-4 Ha.
    let ctx = context(512);
    {
        let high = hubbard::<f64>(&ctx, 7, true)
            .solve(&options::<f64>(), None)
            .unwrap();
        let low = hubbard::<f32>(&ctx, 7, true)
            .solve(&options::<f32>(), None)
            .unwrap();
        assert_eq!(low.state.precision(), Precision::Float32);
        println!(
            "ADAPT-VQE on 14 qubits: float64 {:.8}, float32 {:.8}, dE {:e} Ha, {} operators; {}",
            high.energy,
            low.energy,
            high.energy - f64::from(low.energy),
            low.indices.len(),
            ctx.device_report()
        );
        assert!((high.energy - f64::from(low.energy)).abs() < 5e-4);
        assert!((high.reference - f64::from(low.reference)).abs() < 5e-5);
        // The same operators: two of equal gradient (a spin pair) may be taken in either order,
        // which float32 rounding and the carried curvature of BFGS decide.
        let (mut high_set, mut low_set) = (high.indices.clone(), low.indices.clone());
        high_set.sort_unstable();
        low_set.sort_unstable();
        assert_eq!(high_set, low_set);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn propagation_and_phase_estimation_agree_in_float32() {
    let ctx = context(64);
    {
        let terms: Vec<(String, C64)> = vec![
            ("XXI".into(), C64::new(0.7, 0.)),
            ("IYY".into(), C64::new(-0.4, 0.)),
            ("ZIZ".into(), C64::new(0.3, 0.)),
            ("III".into(), C64::new(0.2, 0.)),
        ];
        let narrow_terms: Vec<(String, Complex<f32>)> = terms
            .iter()
            .map(|(label, c)| (label.clone(), entered(*c)))
            .collect();
        let propagator = Propagator::<f64>::new(&ctx, 3, &terms, 2).unwrap();
        let narrow_propagator = Propagator::<f32>::new(&ctx, 3, &narrow_terms, 2).unwrap();
        let mut state = vec![C64::default(); 8];
        state[1] = C64::new(0.6, 0.);
        state[6] = C64::new(0., 0.8);
        let narrow: Vec<Complex<f32>> = state.iter().map(|c| entered(*c)).collect();
        let exact = propagator
            .evolve(&ctx, &state, 0.9, 6, false, true)
            .unwrap();
        let rounded = narrow_propagator
            .evolve(&ctx, &narrow, 0.9, 6, false, true)
            .unwrap();
        for (a, b) in exact.as_slice().iter().zip(rounded.as_slice()) {
            assert!((a - C64::new(f64::from(b.re), f64::from(b.im))).norm() < 5e-5);
        }
        let h = Operator::new(&ctx, 3, &terms).unwrap();
        let h_narrow = Operator::new(&ctx, 3, &narrow_terms).unwrap();
        let reference = qpe(&ctx, &h, &state, 4, [-1.5, 1.5], true).unwrap();
        let low = qpe(&ctx, &h_narrow, &narrow, 4, [-1.5f32, 1.5], true).unwrap();
        // The dense diagonalization, the phases and the transform are all float32: the bound is
        // the per-type one, `2^t` revolutions of the phase times sixteen epsilons.
        let bound = f64::from(16u32) * 16. * f64::from(f32::EPSILON);
        let difference = reference
            .probabilities
            .as_slice()
            .iter()
            .zip(low.probabilities.as_slice())
            .map(|(a, b)| (a - f64::from(*b)).abs())
            .fold(0f64, f64::max);
        let energies = reference.exact_energies.as_ref().unwrap();
        let energy_difference = energies
            .iter()
            .zip(low.exact_energies.as_ref().unwrap())
            .map(|(a, b)| (a - f64::from(*b)).abs())
            .fold(0f64, f64::max);
        println!(
            "float32 QPE: probabilities {difference:.3e}, exact energies {energy_difference:.3e} (bound {bound:.3e})"
        );
        assert!(difference < bound && energy_difference < bound);
        assert_eq!(low.amplitudes.unwrap().precision(), Precision::Float32);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The architecture search of VASQA runs in float32 and finds the ground state of the half-filled
/// Hubbard dimer (t = 1, U = 2: `1 - sqrt(5)`) to float32 rounding; its state is float32. (A
/// search is stochastic and its path depends on rounding, so it is compared with the exact
/// energy, not with the float64 search of the same seed, which stops higher on this fixture.)
#[test]
fn a_float32_vasqa_search_finds_the_exact_ground_state() {
    let ctx = context(256);
    {
        let opts = SearchOptions {
            max_steps: 30,
            max_length: 3,
            seed: 11,
            ..Default::default()
        };
        let exact = 1. - 5f64.sqrt();
        let narrow = hubbard::<f32>(&ctx, 2, true);
        let found = narrow.search(&opts, &[], &[]).unwrap();
        let difference = f64::from(found.solution.energy) - exact;
        println!(
            "float32 VASQA energy {} against the exact {exact}: {difference:e}",
            found.solution.energy
        );
        assert!(
            difference > -1e-5,
            "variational to float32 rounding: {difference:e}"
        );
        assert!(difference < 1e-4, "{difference:e}");
        assert_eq!(found.solution.state.precision(), Precision::Float32);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_action_of_the_hamiltonian_is_one_definition_for_both_precisions() {
    let ctx = context(64);
    {
        let problem = hubbard::<f64>(&ctx, 4, true);
        let narrow_problem = hubbard::<f32>(&ctx, 4, true);
        let basis: &Basis = problem.register("test").unwrap();
        let narrow_basis: &Basis = narrow_problem.register("test").unwrap();
        let state: Vec<C64> = (0..basis.len())
            .map(|k| C64::new(((k * 5 + 1) % 7) as f64 - 3., ((k * 3) % 5) as f64 - 2.))
            .collect();
        let norm = mandacaru_algebra::amplitude::inner(&state, &state)
            .re
            .sqrt();
        let state: Vec<C64> = state.iter().map(|c| c / norm).collect();
        let narrow: Vec<Complex<f32>> = state.iter().map(|c| entered(*c)).collect();
        let mut wide = vec![C64::default(); basis.len()];
        let mut from_narrow = vec![Complex::<f32>::default(); basis.len()];
        problem
            .hamiltonian
            .apply_into(basis, &state, wide.as_mut_slice());
        narrow_problem
            .hamiltonian
            .apply_into(narrow_basis, &narrow, from_narrow.as_mut_slice());
        let error = wide
            .iter()
            .zip(&from_narrow)
            .map(|(a, b)| (a - C64::new(f64::from(b.re), f64::from(b.im))).norm())
            .fold(0., f64::max);
        assert!(error < 5e-5, "{error}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn derivative_peak<T: Scalar>() -> usize {
    // 16 qubits, full register, four parameters, no Trotter product: the three row stacks
    // dominate.
    let ctx = context(512);
    let peak = {
        let problem = hubbard::<T>(&ctx, 8, false);
        let before = ctx.memory_peak();
        let indices: Vec<usize> = (0..4).collect();
        let _ = problem
            .evaluate(&indices, &[T::constant(0.1); 4], false)
            .unwrap();
        ctx.memory_peak().max(before)
    };
    assert_eq!(ctx.memory_used(), 0);
    peak
}

#[test]
fn float32_states_lower_the_context_peak_of_a_derivative_row_evaluation() {
    let peaks = [derivative_peak::<f64>(), derivative_peak::<f32>()];
    assert!(
        (peaks[1] as f64) < 0.7 * peaks[0] as f64,
        "float32 {} float64 {}",
        peaks[1],
        peaks[0]
    );
}
