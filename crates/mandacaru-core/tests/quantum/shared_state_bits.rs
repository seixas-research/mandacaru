//! The state vector split across ranks gives the numbers of one process, bit for bit: the state,
//! the energy, the gradient, the pool gradients, the operator ADAPT-VQE chooses at every growth
//! step and its parameters, at 1, 2 and 4 ranks (and more where the register allows).
use crate::shared_state_support::{
    adapt, assemble, bits, fixed, group, problem, real_bits, solve_on_ranks, solve_whole, Whole,
    FREE,
};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::Context;
use mandacaru_quantum::{shared::SharedProblem, solver::Space, SolveOptions};

/// The runs of `ranks` ranks, each equal to `whole` to the last bit.
fn assert_ranks_equal_whole(
    whole: &Whole,
    m: usize,
    particles: [usize; 2],
    options: &SolveOptions,
    counts: &[usize],
    what: &str,
) {
    for &ranks in counts {
        let runs = solve_on_ranks(ranks, m, particles, options).unwrap();
        assert_eq!(runs.len(), ranks);
        for (r, run) in runs.iter().enumerate() {
            let tag = format!("{what}, {ranks} ranks, rank {r}");
            assert_eq!(
                run.energy.to_bits(),
                whole.energy.to_bits(),
                "{tag}: energy"
            );
            assert_eq!(run.indices, whole.indices, "{tag}: operator choices");
            assert_eq!(
                real_bits(&run.parameters),
                real_bits(&whole.parameters),
                "{tag}: parameters"
            );
            assert_eq!(
                real_bits(&run.history),
                real_bits(&whole.history),
                "{tag}: energies of the optimizer"
            );
            assert_eq!(
                real_bits(&run.pool_gradients),
                real_bits(&whole.pool_gradients),
                "{tag}: pool gradients"
            );
        }
        assert_eq!(
            bits(&assemble(&runs)),
            bits(&whole.state),
            "{what}, {ranks} ranks: the amplitudes"
        );
    }
}

#[test]
fn adapt_vqe_on_four_qubits_is_the_single_process_run_at_any_rank_count() {
    let options = adapt(6);
    let whole = solve_whole(2, [1, 1], &options);
    assert!(!whole.indices.is_empty());
    assert_ranks_equal_whole(&whole, 2, [1, 1], &options, &[1, 2, 4], "H2-sized ADAPT");
}

#[test]
fn a_fixed_ansatz_on_four_qubits_is_the_single_process_run_at_any_rank_count() {
    let options = fixed();
    let whole = solve_whole(2, [1, 1], &options);
    assert_ranks_equal_whole(&whole, 2, [1, 1], &options, &[1, 2, 4], "H2-sized VQE");
}

#[test]
fn adapt_vqe_on_eight_qubits_is_the_single_process_run_at_any_rank_count() {
    let options = adapt(4);
    let whole = solve_whole(4, [2, 2], &options);
    assert!(whole.indices.len() >= 2);
    assert_ranks_equal_whole(
        &whole,
        4,
        [2, 2],
        &options,
        &[1, 2, 4, 8],
        "eight-qubit ADAPT",
    );
}

#[test]
fn a_fixed_ansatz_on_eight_qubits_is_the_single_process_run_at_any_rank_count() {
    let options = SolveOptions {
        optimizer: mandacaru_quantum::optimizer::Options {
            max_iterations: 8,
            ..fixed().optimizer
        },
        ..fixed()
    };
    let whole = solve_whole(4, [2, 2], &options);
    assert_ranks_equal_whole(&whole, 4, [2, 2], &options, &[1, 2, 4], "eight-qubit VQE");
}

/// Twelve qubits, a LiH-sized register.
#[test]
fn adapt_vqe_on_twelve_qubits_is_the_single_process_run_at_any_rank_count() {
    let options = adapt(2);
    let whole = solve_whole(6, [2, 2], &options);
    assert!(!whole.indices.is_empty());
    assert_ranks_equal_whole(&whole, 6, [2, 2], &options, &[1, 2, 4], "LiH-sized ADAPT");
}

/// One process, without a group, is the one slice that is the whole register.
#[test]
fn one_process_without_a_group_is_one_slice_of_the_whole_register() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let built = problem(&ctx, 4, [2, 2], FREE);
    let shared = SharedProblem::new(&built, Ranks::whole()).unwrap();
    assert_eq!(shared.slice().rows(), 1 << 8);
    let run = shared.solve(&adapt(4)).unwrap();
    let whole = solve_whole(4, [2, 2], &adapt(4));
    assert_eq!(run.energy.to_bits(), whole.energy.to_bits());
    assert_eq!(real_bits(&run.parameters), real_bits(&whole.parameters));
    assert_eq!(run.state.rows(), 0..1 << 8);
    assert_eq!(bits(run.state.amplitudes()), bits(&whole.state));
}

/// Ten qubits is the first size at which the one-process route may choose its sparse kernels:
/// the slices run the dense ones, which `sparse_kernels = false` selects.
#[test]
fn an_evaluation_on_ten_qubits_is_the_dense_single_process_evaluation() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let whole = problem(&ctx, 5, [2, 2], Space::Register);
    let picked: Vec<usize> = (0..whole.pool.len())
        .step_by(whole.pool.len() / 5)
        .take(5)
        .collect();
    let theta = [0.31, -0.12, 0.2, 0.05, -0.27];
    let expected = whole
        .evaluate_with_mode(&picked, &theta, true, false)
        .unwrap();
    let state = expected.state.buffer();
    for ranks in [1usize, 2, 4, 8] {
        let outcome = group(ranks)
            .run(|rank| {
                let built = problem(rank.context(), 5, [2, 2], FREE);
                let shared = SharedProblem::new(&built, Ranks::on(rank))?;
                let run = shared.evaluate(&picked, &theta)?;
                Ok((
                    run.energy,
                    run.gradient,
                    run.state.rows(),
                    run.state.amplitudes().to_vec(),
                ))
            })
            .unwrap();
        let mut amplitudes = Vec::new();
        for (energy, gradient, rows, own) in &outcome {
            assert_eq!(energy.to_bits(), expected.energy.to_bits(), "{ranks} ranks");
            assert_eq!(
                real_bits(gradient),
                real_bits(&expected.gradient),
                "{ranks} ranks: gradient"
            );
            assert_eq!(rows.start, amplitudes.len());
            amplitudes.extend_from_slice(own);
        }
        assert_eq!(bits(&amplitudes), bits(state.as_slice()), "{ranks} ranks");
    }
}

/// Sixteen qubits: the generators' overlaps are block-wise (65536 rows of eight terms), and at 32
/// ranks a block of 4096 rows spans two ranks, so the open partial sum is carried across the
/// boundary.
#[test]
fn the_blockwise_overlap_across_rank_boundaries_is_the_single_process_sum() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let whole = problem(&ctx, 8, [1, 1], Space::Register);
    let rows = 1usize << whole.n_qubits();
    let large: Vec<usize> = (0..whole.pool.len())
        .filter(|&i| whole.pool[i].operator.blocked_overlap(rows))
        .collect();
    assert!(large.len() >= 3, "block-wise overlaps: {}", large.len());
    let picked: Vec<usize> = large
        .iter()
        .copied()
        .step_by(large.len() / 3)
        .take(3)
        .collect();
    let theta = [0.21, -0.17, 0.09];
    let expected = whole
        .evaluate_with_mode(&picked, &theta, true, false)
        .unwrap();
    for ranks in [2usize, 32] {
        let outcome = group(ranks)
            .run(|rank| {
                let built = problem(rank.context(), 8, [1, 1], FREE);
                let shared = SharedProblem::new(&built, Ranks::on(rank))?;
                let run = shared.evaluate(&picked, &theta)?;
                Ok((run.energy, run.gradient))
            })
            .unwrap();
        for (energy, gradient) in &outcome {
            assert_eq!(energy.to_bits(), expected.energy.to_bits(), "{ranks} ranks");
            assert_eq!(
                real_bits(gradient),
                real_bits(&expected.gradient),
                "{ranks} ranks: gradient"
            );
        }
    }
}
