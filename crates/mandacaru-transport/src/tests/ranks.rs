//! The `Ranks` wrapper: on one process every operation is the serial statement with no message,
//! and on a group the collective decisions, blocks and ordered gathers are the same on every
//! rank.

use super::group;
use crate::{Ranks, Transport};
use mandacaru_math::Error;

#[test]
fn a_decision_every_rank_takes_alike_is_no_when_one_rank_says_no() {
    for ranks in [2usize, 3, 4] {
        for no in 0..ranks {
            let answers = group(ranks)
                .run(|rank| Ranks::on(rank).all_of(rank.rank() != no))
                .unwrap();
            assert!(
                answers.iter().all(|a| !a),
                "{ranks} ranks, rank {no} says no"
            );
        }
        let yes = group(ranks)
            .run(|rank| Ranks::on(rank).all_of(true))
            .unwrap();
        assert!(yes.iter().all(|a| *a));
    }
}

#[test]
fn one_process_decides_alone_and_sends_nothing() {
    let ranks = Ranks::whole();
    assert!(ranks.all_of(true).unwrap());
    assert!(!ranks.all_of(false).unwrap());
    assert!(ranks.same(true, "a flag").unwrap());
    assert!(!ranks.same(false, "a flag").unwrap());
    assert_eq!(ranks.smallest(7).unwrap(), 7);
    assert_eq!(ranks.largest(2.5).unwrap(), 2.5);
    assert_eq!(ranks.largest_candidate(2.5, 9).unwrap(), (2.5, 9, 0));
    assert_eq!(ranks.position(), (0, 1));
    assert!(ranks.context().is_none());
    let mut data = [1.0, 2.0];
    ranks.broadcast(0, &mut data).unwrap();
    assert_eq!(data, [1.0, 2.0]);
    assert!(matches!(
        ranks.sendrecv(1, 1, 0, &data, 2),
        Err(Error::Invalid(_))
    ));
    let traffic = group(1)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            ranks.all_of(false)?;
            ranks.same(true, "a flag")?;
            ranks.smallest(3)?;
            ranks.largest(1.0)?;
            ranks.broadcast(0, &mut [0.0])?;
            ranks.fold(&mut [0.0], &mut |_| Ok(()))?;
            Ok(rank.traffic())
        })
        .unwrap();
    assert_eq!(traffic[0].messages_sent, 0);
    assert_eq!(traffic[0].messages_received, 0);
}

#[test]
fn ranks_that_disagree_on_a_flag_raise_naming_it() {
    let result =
        group(3).run(|rank| Ranks::on(rank).same(rank.rank() == 1, "whether it converged"));
    match result {
        Err(Error::Invalid(message)) => {
            assert!(message.contains("whether it converged"), "{message}");
            assert!(message.contains("[1]"), "{message}");
        }
        other => panic!("expected the disagreement to be named, got {other:?}"),
    }
    let alike = group(3)
        .run(|rank| Ranks::on(rank).same(true, "whether it converged"))
        .unwrap();
    assert_eq!(alike, vec![true; 3]);
}

#[test]
fn a_rank_that_fails_before_the_decision_releases_the_others_with_its_error() {
    let result = group(3).run(|rank| {
        if rank.rank() == 2 {
            return Err(Error::Budget {
                requested: 2,
                available: 1,
            });
        }
        Ranks::on(rank).all_of(true)
    });
    assert!(matches!(result, Err(Error::Budget { .. })), "{result:?}");
}

#[test]
fn the_repeat_starts_only_if_every_rank_has_the_room_and_one_process_starts_it_alone() {
    assert!(Ranks::whole().repeat_together(|| Ok(false)).unwrap());
    for ranks in 2..=4 {
        for none in 0..ranks {
            let answers = group(ranks)
                .run(|rank| Ranks::on(rank).repeat_together(|| Ok(rank.rank() != none)))
                .unwrap();
            assert_eq!(
                answers,
                vec![false; ranks],
                "{ranks} ranks, rank {none} has no room"
            );
        }
        let roomy = group(ranks)
            .run(|rank| Ranks::on(rank).repeat_together(|| Ok(true)))
            .unwrap();
        assert_eq!(roomy, vec![true; ranks]);
    }
}

#[test]
fn a_rank_whose_room_check_raises_ends_the_group_with_its_error_and_the_others_never_hang() {
    let result = group(3).run(|rank| {
        Ranks::on(rank).repeat_together(|| {
            if rank.rank() == 1 {
                Err(Error::Budget {
                    requested: 7,
                    available: 3,
                })
            } else {
                Ok(true)
            }
        })
    });
    match result {
        Err(Error::Budget {
            requested,
            available,
        }) => assert_eq!((requested, available), (7, 3)),
        other => panic!("expected the squeezed rank's budget error, got {other:?}"),
    }
}

#[test]
fn a_step_all_ranks_take_together_refuses_alike_when_one_rank_cannot_take_it() {
    // One process: the outcome as it is.
    assert_eq!(Ranks::whole().together(Ok(5)).unwrap(), 5);
    assert!(matches!(
        Ranks::whole().together::<()>(Err(Error::Overflow)),
        Err(Error::Overflow)
    ));
    // Every rank holds its room: the group goes on, each rank keeping what it took.
    let held = group(3)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            let room = ranks.together(ranks.hold(16))?;
            Ok(room.map(|r| r.bytes()))
        })
        .unwrap();
    assert_eq!(held, vec![Some(128); 3]);
    // One rank has no room: every rank returns the Budget error, the others drop their room.
    let outcomes = group(3)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            let numbers = if rank.rank() == 1 { 1 << 40 } else { 16 };
            let outcome = ranks.together(ranks.hold(numbers)).map(|_| ());
            Ok((outcome, rank.context().memory_used()))
        })
        .unwrap();
    for (rank, (outcome, used)) in outcomes.iter().enumerate() {
        match outcome {
            Err(Error::Budget {
                requested,
                available,
            }) => assert!(requested > available, "rank {rank}"),
            other => panic!("rank {rank}: expected a Budget refusal, got {other:?}"),
        }
        assert_eq!(*used, 0, "rank {rank} kept its room after the refusal");
    }
    let asked: Vec<_> = outcomes.iter().map(|(o, _)| o.clone()).collect();
    assert!(asked.windows(2).all(|w| w[0] == w[1]), "{asked:?}");
    // Any other failure is named by its rank.
    let named = group(3)
        .run(|rank| {
            let local = if rank.rank() == 2 {
                Err(Error::Kernel("no room".into()))
            } else {
                Ok(())
            };
            Ok(Ranks::on(rank).together(local))
        })
        .unwrap();
    assert!(matches!(&named[2], Err(Error::Kernel(_))));
    for other in &named[..2] {
        match other {
            Err(Error::Invalid(message)) => assert!(message.contains("rank 2"), "{message}"),
            other => panic!("expected the failing rank to be named, got {other:?}"),
        }
    }
}

#[test]
fn the_blocks_of_a_run_are_contiguous_and_cover_it_in_rank_order() {
    assert_eq!(Ranks::whole().block(3..10), 3..10);
    for ranks in 1..=5usize {
        for run in [3..3, 2..9, 0..17] {
            let blocks = group(ranks)
                .run(|rank| {
                    let r = Ranks::on(rank);
                    // A rank's block is the block of its own rank.
                    assert_eq!(r.block(run.clone()), r.block_of(run.clone(), rank.rank()));
                    Ok((0..ranks)
                        .map(|other| r.block_of(run.clone(), other))
                        .collect::<Vec<_>>())
                })
                .unwrap();
            let mut next = run.start;
            for block in &blocks[0] {
                assert_eq!(block.start, next, "{ranks} ranks over {run:?}: {blocks:?}");
                next = block.end;
            }
            assert_eq!(next, run.end, "{ranks} ranks over {run:?}: {blocks:?}");
            assert!(blocks.iter().all(|b| b == &blocks[0]));
        }
    }
}

#[test]
fn every_rank_takes_the_smallest_and_the_largest_of_the_values_the_ranks_pass() {
    for ranks in 2..=4usize {
        let values = group(ranks)
            .run(|rank| {
                let r = Ranks::on(rank);
                Ok((
                    r.smallest(10 + (rank.rank() * 3) % ranks)?,
                    r.largest(rank.rank() as f64 * 0.5)?,
                ))
            })
            .unwrap();
        assert_eq!(
            values,
            vec![(10, (ranks - 1) as f64 * 0.5); ranks],
            "{ranks} ranks"
        );
    }
}

#[test]
fn the_largest_candidate_is_the_last_of_the_largest_values_as_a_serial_max_by_returns() {
    for ranks in 2..=4usize {
        // Every rank holds the same value: the highest rank wins, as `max_by` keeps the last.
        let ties = group(ranks)
            .run(|rank| Ranks::on(rank).largest_candidate(1.0, 100 + rank.rank()))
            .unwrap();
        assert_eq!(ties, vec![(1.0, 100 + ranks - 1, ranks - 1); ranks]);
        // The largest value wins wherever it is.
        for top in 0..ranks {
            let wins = group(ranks)
                .run(|rank| {
                    let value = if rank.rank() == top { 5.0 } else { 1.0 };
                    Ranks::on(rank).largest_candidate(value, rank.rank())
                })
                .unwrap();
            assert_eq!(
                wins,
                vec![(5.0, top, top); ranks],
                "{ranks} ranks, top {top}"
            );
        }
    }
}

#[test]
fn a_broadcast_and_a_paired_exchange_reach_the_ranks_through_the_wrapper() {
    let received = group(3)
        .run(|rank| {
            let r = Ranks::on(rank);
            let mut data = if rank.rank() == 1 {
                [4.0, 5.0]
            } else {
                [0.0; 2]
            };
            r.broadcast(1, &mut data)?;
            // One shift of a ring: to the next rank, from the previous one.
            let (me, size) = r.position();
            let reply = r.sendrecv((me + 1) % size, (me + size - 1) % size, 7, &[me as f64], 1)?;
            Ok((data, reply.payload().to_vec()))
        })
        .unwrap();
    for (me, (data, reply)) in received.iter().enumerate() {
        assert_eq!(*data, [4.0, 5.0]);
        assert_eq!(*reply, vec![((me + 2) % 3) as f64], "rank {me}");
    }
}

#[test]
fn the_numbers_of_every_rank_arrive_in_rank_order_whatever_their_lengths() {
    assert!(matches!(
        Ranks::whole().exchange(&[1.]),
        Err(Error::Invalid(_))
    ));
    for ranks in 2..=4usize {
        let parts = group(ranks)
            .run(|rank| {
                // Rank r sends r numbers (rank 0 none), all equal to r.
                let own = vec![rank.rank() as f64; rank.rank()];
                let held_before = rank.context().memory_used();
                let shared = Ranks::on(rank).exchange(&own)?;
                assert_eq!(
                    rank.context().memory_used() - held_before,
                    8 * (0..ranks).sum::<usize>(),
                    "the gathered numbers are held from the rank's context"
                );
                Ok(shared.parts().to_vec())
            })
            .unwrap();
        let expected: Vec<Vec<f64>> = (0..ranks).map(|r| vec![r as f64; r]).collect();
        for (rank, parts) in parts.iter().enumerate() {
            assert_eq!(parts, &expected, "rank {rank} of {ranks}");
        }
    }
}

#[test]
fn a_payload_held_from_a_rank_is_given_back_and_one_process_holds_none() {
    assert!(Ranks::whole().hold(10).unwrap().is_none());
    let used = group(2)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            let held = ranks.hold(100)?.expect("a group holds its payloads");
            assert_eq!(held.bytes(), 800);
            assert_eq!(rank.context().memory_used(), 800);
            drop(held);
            Ok(rank.context().memory_used())
        })
        .unwrap();
    assert_eq!(used, vec![0, 0]);
}

#[test]
fn the_units_of_every_rank_are_gathered_in_unit_order_and_one_process_checks_its_own() {
    const UNITS: usize = 7;
    const LEN: usize = 3;
    let all: Vec<f64> = (0..UNITS * LEN).map(|i| i as f64 * 0.5).collect();
    assert_eq!(Ranks::whole().gather(UNITS, LEN, &all).unwrap(), all);
    assert!(matches!(
        Ranks::whole().gather(UNITS, LEN, &all[1..]),
        Err(Error::Invalid(_))
    ));
    for ranks in 1..=4usize {
        let gathered = group(ranks)
            .run(|rank| {
                let r = Ranks::on(rank);
                let block = r.block(0..UNITS);
                r.gather(UNITS, LEN, &all[block.start * LEN..block.end * LEN])
            })
            .unwrap();
        assert!(gathered.iter().all(|g| *g == all), "{ranks} ranks");
    }
}

#[test]
fn the_tasks_of_every_set_are_gathered_in_set_major_order() {
    const UNITS: usize = 7;
    const SETS: usize = 2;
    const LEN: usize = 2;
    // Task (set, unit) holds [set, unit].
    let value = |set: usize, unit: usize| [set as f64, unit as f64];
    let expected: Vec<f64> = (0..SETS)
        .flat_map(|l| (0..UNITS).flat_map(move |u| value(l, u)))
        .collect();
    for ranks in 1..=4usize {
        let gathered = group(ranks)
            .run(|rank| {
                let r = Ranks::on(rank);
                let block = r.block(0..UNITS);
                let own: Vec<f64> = (0..SETS)
                    .flat_map(|l| block.clone().flat_map(move |u| value(l, u)))
                    .collect();
                r.gather_sets(UNITS, SETS, LEN, &own)
            })
            .unwrap();
        assert!(gathered.iter().all(|g| *g == expected), "{ranks} ranks");
    }
    assert!(matches!(
        Ranks::whole().gather_sets(UNITS, SETS, LEN, &expected[1..]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn a_message_to_one_rank_arrives_whole_and_in_order_and_a_wrong_length_raises() {
    let sent = [[-0.0, f64::INFINITY, 1.5], [2.0, 3.0, 4.0]];
    let results = group(3)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            if rank.rank() != 0 {
                for part in &sent {
                    ranks.send(0, 5, part)?;
                }
                return Ok(Vec::new());
            }
            let mut got = Vec::new();
            for from in 1..3 {
                for _ in 0..2 {
                    got.push(ranks.receive(from, 5, 3)?.payload().to_vec());
                }
            }
            Ok(got)
        })
        .unwrap();
    let expected: Vec<Vec<f64>> = (0..2)
        .flat_map(|_| sent.iter().map(|p| p.to_vec()))
        .collect();
    let bits = |rows: &[Vec<f64>]| -> Vec<Vec<u64>> {
        rows.iter()
            .map(|row| row.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    assert_eq!(bits(&results[0]), bits(&expected));
    let refused = group(2)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            if rank.rank() == 1 {
                ranks.send(0, 6, &[1.0, 2.0])?;
                return Ok(String::new());
            }
            Ok(ranks.receive::<f64>(1, 6, 3).err().unwrap().to_string())
        })
        .unwrap();
    assert!(refused[0].contains("2 numbers"), "{}", refused[0]);
    assert!(matches!(
        Ranks::whole().send(1, 5, &[1.0]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Ranks::whole().receive::<f64>(1, 5, 1),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn the_fold_passes_the_accumulator_rank_after_rank_and_one_process_runs_it_once() {
    let mut once = [1.0];
    Ranks::whole()
        .fold(&mut once, &mut |s| {
            s[0] += 1.0;
            Ok(())
        })
        .unwrap();
    assert_eq!(once, [2.0]);
    for ranks in 1..=4usize {
        let finals = group(ranks)
            .run(|rank| {
                let mut state = [0.0];
                Ranks::on(rank).fold(&mut state, &mut |s| {
                    // Each rank appends its index in base ten: only rank order gives 0, 1, 2, ...
                    s[0] = s[0] * 10.0 + rank.rank() as f64;
                    Ok(())
                })?;
                Ok(state[0])
            })
            .unwrap();
        let serial = (0..ranks).fold(0.0, |s, r| s * 10.0 + r as f64);
        assert_eq!(finals, vec![serial; ranks], "{ranks} ranks");
    }
}
