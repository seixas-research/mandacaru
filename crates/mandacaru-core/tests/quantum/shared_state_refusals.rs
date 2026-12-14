//! What a state split across ranks does not do, it refuses by name, on every rank alike and before
//! the first message: a sector, float32, a rank count the register cannot be split by, and every
//! solver mode that needs a whole state. Nothing silently becomes another calculation.
use crate::shared_state_support::{
    adapt, assemble, bits, fixed, group, hamiltonian, problem, solve_on_ranks, solve_whole, FREE,
};
use mandacaru_algebra::Encoding;
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::{Context, Error};
use mandacaru_quantum::{shared::SharedProblem, solver::Space, QuantumProblem, SolveOptions};

/// The message of the refusal every rank of `ranks` raises (the run returns the first), or a
/// failure of the test.
fn refusal(
    ranks: usize,
    build: impl Fn(&Context) -> QuantumProblem + Sync,
    options: Option<&SolveOptions>,
) -> String {
    let result = group(ranks).run(|rank| {
        let built = build(rank.context());
        let shared = SharedProblem::new(&built, Ranks::on(rank))?;
        match options {
            Some(options) => shared.solve(options).map(|_| ()),
            None => Ok(()),
        }
    });
    match result {
        Err(Error::Invalid(message)) => message,
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_sector_basis_is_refused_by_name() {
    let message = refusal(2, |ctx| problem(ctx, 2, [1, 1], Space::Sector), None);
    assert!(message.contains("sector"), "{message}");
}

#[test]
fn a_rank_count_the_register_cannot_be_split_by_is_refused() {
    // Three ranks are not a power of two; thirty-two are more than the sixteen rows of four
    // qubits.
    for ranks in [3usize, 32] {
        let message = refusal(ranks, |ctx| problem(ctx, 2, [1, 1], FREE), None);
        assert!(message.contains("power-of-two"), "{ranks} ranks: {message}");
    }
}

#[test]
fn the_solver_modes_that_need_a_whole_state_are_refused_by_name() {
    let cases: Vec<(&str, SolveOptions)> = vec![
        (
            "TETRIS",
            SolveOptions {
                tetris: true,
                ..adapt(3)
            },
        ),
        (
            "pruned",
            SolveOptions {
                prune: true,
                ..adapt(3)
            },
        ),
        (
            "sequential sweep",
            SolveOptions {
                quenching: false,
                ..adapt(3)
            },
        ),
        (
            "continued growth",
            SolveOptions {
                continuation: true,
                ..adapt(3)
            },
        ),
        (
            "seeded Hessian",
            SolveOptions {
                hessian: Some(vec![1.]),
                ..adapt(3)
            },
        ),
        (
            "summed",
            SolveOptions {
                trotter: false,
                ..fixed()
            },
        ),
    ];
    for (name, options) in &cases {
        let message = refusal(2, |ctx| problem(ctx, 2, [1, 1], FREE), Some(options));
        assert!(message.contains(name), "{name}: {message}");
        assert!(message.contains("not distributed"), "{name}: {message}");
    }
}

#[test]
fn a_dense_or_sparse_hamiltonian_matrix_is_refused_by_name() {
    let dense = refusal(
        2,
        |ctx| {
            let encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
            let h = hamiltonian(ctx, &encoding, 2);
            QuantumProblem::new_in(ctx, encoding, h, Space::Register, true, true).unwrap()
        },
        None,
    );
    assert!(dense.contains("matrix"), "{dense}");
    let sparse = refusal(
        2,
        |ctx| {
            let mut built = problem(ctx, 2, [1, 1], Space::Register);
            built.attach_sparse().unwrap();
            built
        },
        None,
    );
    assert!(sparse.contains("matrix"), "{sparse}");
}

#[test]
fn the_sparse_kernels_are_refused_from_one_thousand_rows_on() {
    let sparse = SolveOptions {
        sparse_kernels: true,
        ..adapt(2)
    };
    // Ten qubits are 1024 rows: the one-process route would choose the sparse kernels, which add
    // in another order than the slices do.
    let message = refusal(2, |ctx| problem(ctx, 5, [1, 1], FREE), Some(&sparse));
    assert!(message.contains("sparse kernels"), "{message}");
}

#[test]
fn below_one_thousand_rows_the_sparse_kernel_option_changes_nothing() {
    let options = SolveOptions {
        sparse_kernels: true,
        ..adapt(6)
    };
    let whole = solve_whole(2, [1, 1], &options);
    let runs = solve_on_ranks(2, 2, [1, 1], &options).unwrap();
    assert_eq!(runs[0].energy.to_bits(), whole.energy.to_bits());
    assert_eq!(bits(&assemble(&runs)), bits(&whole.state));
}
