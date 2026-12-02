//! Broadcast, all-gather and point-to-point messages deliver exactly.

use super::group;
use crate::Transport;
use mandacaru_math::Error;

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Numbers whose bits a lossy path would change: signed zero, a subnormal, infinities and a NaN
/// with a payload.
fn awkward() -> Vec<f64> {
    vec![
        -0.0,
        f64::MIN_POSITIVE / 4.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_beef),
        std::f64::consts::PI,
    ]
}

#[test]
fn a_broadcast_reaches_every_rank_from_every_root() {
    let sent = awkward();
    for root in 0..4 {
        let received = group(4)
            .run(|rank| {
                let mut data = if rank.rank() == root {
                    sent.clone()
                } else {
                    vec![0.0; sent.len()]
                };
                rank.broadcast(root, &mut data)?;
                Ok(bits(&data))
            })
            .unwrap();
        assert!(
            received.iter().all(|data| *data == bits(&sent)),
            "root {root}"
        );
    }
}

#[test]
fn an_all_gather_returns_every_ranks_numbers_in_rank_order() {
    // Rank r contributes r numbers: rank 0 an empty slice, rank 3 three numbers.
    let gathered = group(4)
        .run(|rank| {
            let local: Vec<f64> = (0..rank.rank())
                .map(|i| f64::from_bits(((rank.rank() as u64) << 32) | i as u64))
                .collect();
            rank.all_gather(&local)
        })
        .unwrap();
    for parts in &gathered {
        assert_eq!(parts.len(), 4);
        for (source, part) in parts.iter().enumerate() {
            let expected: Vec<u64> = (0..source as u64)
                .map(|i| ((source as u64) << 32) | i)
                .collect();
            assert_eq!(bits(part), expected);
        }
    }
}

#[test]
fn point_to_point_messages_arrive_exactly_and_in_order() {
    let sent = awkward();
    let received = group(5)
        .run(|rank| {
            let (me, size) = (rank.rank(), rank.size());
            let next = (me + 1) % size;
            let previous = (me + size - 1) % size;
            // Two messages to the next rank, different tags; the first is received first.
            rank.send(next, 7, &sent)?;
            rank.send(next, 9, &[me as f64])?;
            let first = rank.receive(previous, 7)?;
            let second = rank.receive(previous, 9)?;
            Ok((bits(&first), second))
        })
        .unwrap();
    for (me, (first, second)) in received.iter().enumerate() {
        assert_eq!(*first, bits(&sent));
        assert_eq!(*second, vec![((me + 4) % 5) as f64]);
    }
}

#[test]
fn a_misused_operation_raises_by_name() {
    let one = group(2);
    // A rank cannot message itself, a peer must exist, a tag must match.
    assert!(matches!(
        one.run(|rank| rank.send(rank.rank(), 0, &[1.0])),
        Err(Error::Invalid(message)) if message.contains("itself")
    ));
    assert!(matches!(
        one.run(|rank| rank.send(5, 0, &[1.0])),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        one.run(|rank| rank.broadcast(2, &mut [0.0])),
        Err(Error::Invalid(_))
    ));
    let mismatched_tag = one.run(|rank| match rank.rank() {
        0 => rank.send(1, 1, &[1.0]).map(|_| Vec::new()),
        _ => rank.receive(0, 2),
    });
    assert!(matches!(mismatched_tag, Err(Error::Invalid(message)) if message.contains("tag")));
    // A broadcast into a slice of another length.
    let short = one.run(|rank| {
        let mut data = vec![0.0; if rank.rank() == 0 { 3 } else { 2 }];
        rank.broadcast(0, &mut data)
    });
    assert!(matches!(short, Err(Error::Invalid(_))));
}

#[test]
fn ranks_that_call_different_collectives_raise_instead_of_hanging() {
    // Rank 0 broadcasts and then waits for rank 1, which all-gathers: each finds the other's
    // message of the wrong kind.
    let result = group(2).run(|rank| match rank.rank() {
        0 => {
            rank.broadcast(0, &mut [1.0])?;
            rank.receive(1, 0).map(|_| ())
        }
        _ => rank.all_gather(&[2.0]).map(|_| ()),
    });
    assert!(matches!(
        result,
        Err(Error::Invalid(message)) if message.contains("different operations")
    ));
}
