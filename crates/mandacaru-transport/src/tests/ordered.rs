//! The ordered operations (`gather_units`, `fold_in_rank_order`) give the bits of the serial
//! loop at every rank count, and are counted and fail like the other operations.

use super::group;
use crate::{InProcess, Traffic, Transport};
use mandacaru_math::Error;

const UNITS: usize = 13;
const LEN: usize = 3;
const RANK_COUNTS: [usize; 5] = [1, 2, 3, 4, 7];

/// `UNITS` vectors of `LEN` numbers spanning sixteen orders of magnitude, with both signs.
fn units() -> Vec<f64> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..UNITS * LEN)
        .map(|_| {
            let sign = if next() < 0.5 { -1.0 } else { 1.0 };
            sign * (0.5 + next()) * 10f64.powi((next() * 16.0) as i32 - 8)
        })
        .collect()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The serial loop: one accumulator, each unit added to it element by element, in unit order.
fn serial(values: &[f64]) -> Vec<f64> {
    let mut sum = vec![0.25; LEN];
    for unit in values.chunks(LEN) {
        for (s, v) in sum.iter_mut().zip(unit) {
            *s += v;
        }
    }
    sum
}

#[test]
fn the_units_gathered_are_the_units_in_order_at_every_rank_count() {
    let values = units();
    for ranks in RANK_COUNTS {
        let gathered = group(ranks)
            .run(|rank| {
                let own = rank.unit_range(UNITS);
                rank.gather_units(UNITS, LEN, &values[own.start * LEN..own.end * LEN])
            })
            .unwrap();
        for (rank, all) in gathered.iter().enumerate() {
            assert_eq!(bits(all), bits(&values), "rank {rank} of {ranks}");
        }
    }
}

#[test]
fn a_fold_in_rank_order_is_the_serial_loop_at_every_rank_count() {
    let values = units();
    let expected = bits(&serial(&values));
    for ranks in RANK_COUNTS {
        let sums = group(ranks)
            .run(|rank| {
                let own = rank.unit_range(UNITS);
                let mut state = vec![0.25; LEN];
                rank.fold_in_rank_order(&mut state, &mut |state| {
                    for unit in values[own.start * LEN..own.end * LEN].chunks(LEN) {
                        for (s, v) in state.iter_mut().zip(unit) {
                            *s += v;
                        }
                    }
                    Ok(())
                })?;
                Ok(state)
            })
            .unwrap();
        for (rank, sum) in sums.iter().enumerate() {
            assert_eq!(bits(sum), expected, "rank {rank} of {ranks}");
        }
    }
}

#[test]
fn the_test_can_tell_a_per_rank_partial_sum_from_the_serial_loop() {
    // Each rank summing its own units from zero and the partial sums added after give other bits
    // than the serial loop for some rank count: a fold that regrouped would fail the test above.
    let values = units();
    let expected = bits(&serial(&values));
    let differing = RANK_COUNTS
        .iter()
        .filter(|&&ranks| {
            let mut total = vec![0.25; LEN];
            for rank in 0..ranks {
                let own = crate::unit_range(UNITS, rank, ranks);
                let mut partial = vec![0.0; LEN];
                for unit in values[own.start * LEN..own.end * LEN].chunks(LEN) {
                    for (s, v) in partial.iter_mut().zip(unit) {
                        *s += v;
                    }
                }
                for (t, p) in total.iter_mut().zip(&partial) {
                    *t += p;
                }
            }
            bits(&total) != expected
        })
        .count();
    assert!(differing >= 2, "the data does not make the order matter");
}

#[test]
fn a_fold_in_rank_order_counts_one_hand_over_and_one_broadcast() {
    let (ranks, len) = (4usize, 5usize);
    let traffic = group(ranks)
        .run(|rank| {
            let mut state = vec![1.0; len];
            rank.fold_in_rank_order(&mut state, &mut |_| Ok(()))?;
            Ok(rank.traffic())
        })
        .unwrap();
    let bytes = 8 * len as u64;
    for (rank, t) in traffic.iter().enumerate() {
        let last = rank == ranks - 1;
        let expected = Traffic {
            // The hand over to the next rank; the last rank sends the broadcast instead.
            bytes_sent: if last {
                bytes * (ranks as u64 - 1)
            } else {
                bytes
            },
            messages_sent: if last { ranks as u64 - 1 } else { 1 },
            // The hand over from the previous rank (ranks above 0), then the broadcast (all
            // but the last).
            bytes_received: bytes * (u64::from(rank > 0) + u64::from(!last)),
            messages_received: u64::from(rank > 0) + u64::from(!last),
        };
        assert_eq!(*t, expected, "rank {rank}");
    }
}

#[test]
fn one_rank_folds_with_no_communication() {
    let traffic = group(1)
        .run(|rank| {
            let mut state = vec![0.0; 4];
            rank.fold_in_rank_order(&mut state, &mut |state| {
                state.fill(2.0);
                Ok(())
            })?;
            assert_eq!(state, vec![2.0; 4]);
            Ok(rank.traffic())
        })
        .unwrap();
    assert_eq!(traffic[0], Traffic::default());
}

#[test]
fn a_rank_whose_work_fails_ends_the_fold_with_its_error_and_hangs_no_one() {
    for failing in [0usize, 1, 3] {
        let result = group(4).run(|rank| {
            let mut state = vec![0.0; 2];
            rank.fold_in_rank_order(&mut state, &mut |_| {
                if rank.rank() == failing {
                    Err(Error::Invalid(format!("work of rank {failing} failed")))
                } else {
                    Ok(())
                }
            })
        });
        match result {
            Err(Error::Invalid(message)) => {
                assert!(message.contains(&format!("rank {failing}")), "{message}")
            }
            other => panic!("rank {failing}: expected its own error, got {other:?}"),
        }
    }
}

#[test]
fn the_largest_tag_is_an_ordinary_tag_and_never_the_fold() {
    // A caller's message under `u32::MAX` arrives as that tag.
    let received = group(2)
        .run(|rank| {
            if rank.rank() == 0 {
                rank.send(1, u32::MAX, &[1.0, 2.0])?;
                Ok(Vec::new())
            } else {
                rank.receive(0, u32::MAX)
            }
        })
        .unwrap();
    assert_eq!(received[1], vec![1.0, 2.0]);
    // Ahead of a fold it is not taken for the accumulator: the receiver of the fold finds a
    // message of another channel and says so.
    let result = group(2).run(|rank| {
        let mut state = vec![0.0; 2];
        if rank.rank() == 0 {
            rank.send(1, u32::MAX, &[7.0, 7.0])?;
        }
        rank.fold_in_rank_order(&mut state, &mut |_| Ok(()))
    });
    match result {
        Err(Error::Invalid(message)) => {
            assert!(message.contains("tag 4294967295"), "{message}");
            assert!(message.contains("ordered fold"), "{message}");
        }
        other => panic!("expected the receiver to name both channels, got {other:?}"),
    }
}

#[test]
fn the_fold_holds_the_copy_it_receives_in_the_budget_of_its_rank() {
    // A rank has room for one and a half copies of the accumulator. Rank 0 only sends it (one
    // copy); rank 1 holds the copy it receives while the check of the arriving message asks for
    // another, which the budget refuses by name.
    let len = 64usize;
    let rank_bytes = 12 * len;
    let result = InProcess::new(2, 2 * rank_bytes)
        .unwrap()
        .with_ranks_per_node(2)
        .unwrap()
        .run(|rank| {
            let mut state = vec![0.0; len];
            rank.fold_in_rank_order(&mut state, &mut |_| Ok(()))
        });
    assert!(matches!(result, Err(Error::Budget { .. })), "{result:?}");
}

#[test]
fn accumulators_of_different_lengths_raise() {
    let result = group(2).run(|rank| {
        let mut state = vec![0.0; 2 + rank.rank()];
        rank.fold_in_rank_order(&mut state, &mut |_| Ok(()))
    });
    assert!(matches!(result, Err(Error::Invalid(_))), "{result:?}");
}
