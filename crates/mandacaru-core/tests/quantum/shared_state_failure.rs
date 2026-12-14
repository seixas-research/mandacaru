//! A rank of a split state that fails releases the ranks waiting for it: the run raises with the
//! failing rank's error and never hangs, whether the rank fails before the first message, in the
//! middle of an exchange, or panics.
use crate::shared_state_support::{adapt, group, problem, FREE};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::Error;
use mandacaru_quantum::shared::SharedProblem;

#[test]
fn a_rank_that_returns_an_error_releases_the_others_with_its_error() {
    for ranks in [2usize, 4] {
        let result = group(ranks).run(|rank| {
            let built = problem(rank.context(), 4, [2, 2], FREE);
            let shared = SharedProblem::new(&built, Ranks::on(rank))?;
            if rank.rank() == ranks - 1 {
                return Err(Error::Invalid("the last rank cannot continue".into()));
            }
            shared.solve(&adapt(3)).map(|_| ())
        });
        match result {
            Err(Error::Invalid(message)) => {
                assert!(message.contains("the last rank"), "{message}");
            }
            other => panic!(
                "expected the failing rank's error, got {:?}",
                other.map(|_| ())
            ),
        }
    }
}

#[test]
fn a_rank_that_fails_between_two_evaluations_releases_the_others() {
    let result = group(4).run(|rank| {
        let built = problem(rank.context(), 4, [2, 2], FREE);
        let shared = SharedProblem::new(&built, Ranks::on(rank))?;
        let theta = [0.1, -0.2];
        shared.evaluate(&[0, 1], &theta)?;
        if rank.rank() == 1 {
            return Err(Error::Invalid("rank 1 lost its memory".into()));
        }
        // The others go on into an exchange and an ordered sum that rank 1 never joins.
        shared.evaluate(&[0, 1], &theta).map(|_| ())
    });
    match result {
        Err(Error::Invalid(message)) => assert!(message.contains("rank 1 lost"), "{message}"),
        other => panic!("expected rank 1's error, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_rank_that_panics_is_named_and_the_others_are_released() {
    let result = group(4).run(|rank| {
        let built = problem(rank.context(), 4, [2, 2], FREE);
        let shared = SharedProblem::new(&built, Ranks::on(rank))?;
        shared.evaluate(&[0], &[0.3])?;
        if rank.rank() == 2 {
            panic!("rank 2 broke");
        }
        shared.evaluate(&[0], &[0.3]).map(|_| ())
    });
    match result {
        Err(Error::Kernel(message)) => {
            assert!(message.contains("rank 2"), "{message}");
            assert!(message.contains("broke"), "{message}");
        }
        other => panic!("expected rank 2's panic, got {:?}", other.map(|_| ())),
    }
}
