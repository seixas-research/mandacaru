//! A rank holds its own budget: the node's divided by the ranks on it.

use crate::{rank_memory, InProcess, Transport};
use mandacaru_math::Error;

#[test]
fn a_rank_s_budget_is_the_node_budget_divided_by_the_ranks_on_the_node() {
    assert_eq!(rank_memory(1000, 4).unwrap(), 250);
    assert!(matches!(rank_memory(3, 4), Err(Error::Invalid(_))));
    assert!(matches!(rank_memory(1000, 0), Err(Error::Invalid(_))));

    let limits = InProcess::new(4, 4000)
        .unwrap()
        .run(|rank| Ok(rank.context().memory_limit()))
        .unwrap();
    assert_eq!(limits, vec![1000; 4]);
    // Two nodes of two ranks: each rank has half of its node's budget.
    let limits = InProcess::new(4, 4000)
        .unwrap()
        .with_ranks_per_node(2)
        .unwrap()
        .run(|rank| Ok(rank.context().memory_limit()))
        .unwrap();
    assert_eq!(limits, vec![2000; 4]);
}

#[test]
fn a_rank_cannot_reserve_more_than_its_share() {
    let outcomes = InProcess::new(4, 4000)
        .unwrap()
        .run(|rank| {
            let context = rank.context();
            let over = context.reserve(1001).is_err();
            let within = context.reserve(1000).is_ok();
            Ok((over, within))
        })
        .unwrap();
    assert!(outcomes.iter().all(|&(over, within)| over && within));
}

#[test]
fn a_payload_larger_than_the_senders_share_raises() {
    // 4 ranks share 4000 bytes: 1000 numbers need 8000.
    let result = InProcess::new(4, 4000).unwrap().run(|rank| {
        if rank.rank() == 0 {
            rank.send(1, 0, &vec![0.0; 1000])?;
        }
        Ok(())
    });
    assert!(matches!(result, Err(Error::Budget { .. })));
}

#[test]
fn a_group_that_cannot_be_built_raises_by_name() {
    assert!(matches!(InProcess::new(0, 1 << 20), Err(Error::Invalid(_))));
    assert!(matches!(
        InProcess::new(1000, 1 << 20),
        Err(Error::Invalid(_))
    ));
    let group = InProcess::new(2, 1 << 20).unwrap();
    assert!(matches!(
        group.clone().with_ranks_per_node(3),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        group.clone().with_ranks_per_node(0),
        Err(Error::Invalid(_))
    ));
    // More ranks than bytes: no rank can have a share.
    assert!(matches!(
        InProcess::new(8, 4).unwrap().run(|_| Ok(())),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        group.with_threads_per_rank(0).run(|_| Ok(())),
        Err(Error::Invalid(_))
    ));
}
