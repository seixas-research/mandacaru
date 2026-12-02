//! A rank that fails surfaces as an error on the call, never as a hang.

use super::group;
use crate::Transport;
use mandacaru_math::Error;

#[test]
fn a_panic_on_one_rank_is_an_error_naming_it() {
    // Rank 1 panics after rank 0 and rank 2 have sent it their numbers and are waiting for its
    // own: the collective can never complete, and must not hang.
    let result = group(3).run(|rank| {
        if rank.rank() == 1 {
            let _ = rank.receive(0, 1)?;
            panic!("the density failed on this rank");
        }
        if rank.rank() == 0 {
            rank.send(1, 1, &[1.0])?;
        }
        rank.all_gather(&[rank.rank() as f64]).map(|_| ())
    });
    match result {
        Err(Error::Kernel(message)) => {
            assert!(message.contains("rank 1 panicked"), "{message}");
            assert!(message.contains("the density failed"), "{message}");
        }
        other => panic!("expected a rank failure, got {other:?}"),
    }
}

#[test]
fn a_rank_that_returns_an_error_releases_the_ranks_waiting_for_it() {
    let result = group(4).run(|rank| {
        if rank.rank() == 2 {
            return Err(Error::Invalid("rank 2 has no data".into()));
        }
        rank.all_gather(&[0.0]).map(|_| ())
    });
    assert_eq!(
        result.unwrap_err(),
        Error::Invalid("rank 2 has no data".into())
    );
}

#[test]
fn a_rank_that_ends_early_is_named_by_the_rank_waiting_for_it() {
    let result = group(2).run(|rank| match rank.rank() {
        0 => Ok(()),
        _ => rank.receive(0, 0).map(|_| ()),
    });
    assert!(matches!(
        result,
        Err(Error::Kernel(message)) if message.contains("rank 1 waited for rank 0")
    ));
}
