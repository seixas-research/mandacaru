//! The transport carries float32 numbers as float32: exact bits, four bytes a number, the same
//! deterministic sums and folds in float32 arithmetic, and a message of the other scalar is
//! refused by name.

use super::group;
use crate::{tree_sum, unit_range, Ranks, Transport, TransportExt};
use mandacaru_math::Error;

const UNITS: usize = 11;
const LEN: usize = 3;
const RANK_COUNTS: [usize; 4] = [1, 2, 3, 5];

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Numbers whose bits a lossy path (a widening to float64 and a rounding back would keep them,
/// a rounding through a narrower type would not) could change: signed zero, a subnormal,
/// infinities and a NaN with a payload.
fn awkward() -> Vec<f32> {
    vec![
        -0.0,
        f32::MIN_POSITIVE / 4.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_beef),
        std::f32::consts::PI,
    ]
}

/// `UNITS` vectors of `LEN` numbers spanning several orders of magnitude, with both signs, so
/// that a change in the order of the additions changes the bits of a float32 sum.
fn units() -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..UNITS * LEN)
        .map(|_| {
            let sign = if next() < 0.5 { -1.0 } else { 1.0 };
            sign * (0.5 + next()) * 10f32.powi((next() * 8.0) as i32 - 4)
        })
        .collect()
}

#[test]
fn a_float32_broadcast_reaches_every_rank_exactly() {
    let sent = awkward();
    for root in 0..3 {
        let received = group(3)
            .run(|rank| {
                let mut data = if rank.rank() == root {
                    sent.clone()
                } else {
                    vec![0.0; sent.len()]
                };
                rank.broadcast_as(root, &mut data)?;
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
fn a_float32_all_gather_returns_every_ranks_numbers_in_rank_order() {
    let gathered = group(4)
        .run(|rank| {
            let local: Vec<f32> = (0..rank.rank())
                .map(|i| f32::from_bits(((rank.rank() as u32) << 16) | i as u32))
                .collect();
            rank.all_gather_as(&local)
        })
        .unwrap();
    for parts in &gathered {
        assert_eq!(parts.len(), 4);
        for (source, part) in parts.iter().enumerate() {
            let expected: Vec<u32> = (0..source as u32)
                .map(|i| ((source as u32) << 16) | i)
                .collect();
            assert_eq!(bits(part), expected);
        }
    }
}

#[test]
fn a_float32_message_costs_four_bytes_a_number_and_a_float64_one_eight() {
    let count = 5usize;
    let traffic = group(2)
        .run(|rank| {
            if rank.rank() == 0 {
                rank.send_as(1, 3, &vec![1.5_f32; count])?;
                rank.send_as(1, 4, &vec![2.5_f64; count])?;
            } else {
                rank.receive_as::<f32>(0, 3)?;
                rank.receive_as::<f64>(0, 4)?;
            }
            Ok(rank.traffic())
        })
        .unwrap();
    let words = (4 * count + 8 * count) as u64;
    assert_eq!(traffic[0].bytes_sent, words);
    assert_eq!(traffic[1].bytes_received, words);
    assert_eq!(traffic[0].messages_sent, 2);
}

#[test]
fn a_message_of_the_other_scalar_is_refused_by_name() {
    let refused = group(2)
        .run(|rank| {
            if rank.rank() == 0 {
                rank.send_as(1, 9, &[1.0_f32, 2.0])?;
                Ok(String::new())
            } else {
                Ok(rank.receive_as::<f64>(0, 9).err().unwrap().to_string())
            }
        })
        .unwrap();
    assert!(
        refused[1].contains("float32") && refused[1].contains("float64"),
        "{}",
        refused[1]
    );
}

#[test]
fn the_float32_reduction_is_the_same_bits_at_every_rank_count_and_adds_in_float32() {
    let values = units();
    let expected = bits(&tree_sum(UNITS, LEN, &values).unwrap());
    // The same tree in float64 rounded once at the end differs from the float32 tree for these
    // data: the float32 sum adds in float32.
    let wide: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    let in_float64: Vec<u32> = tree_sum(UNITS, LEN, &wide)
        .unwrap()
        .into_iter()
        .map(|v| (v as f32).to_bits())
        .collect();
    assert_ne!(in_float64, expected, "the data must make the scalar matter");
    for ranks in RANK_COUNTS {
        let sums = group(ranks)
            .run(|rank| {
                let own = rank.unit_range(UNITS);
                rank.sum_units_as(UNITS, LEN, &values[own.start * LEN..own.end * LEN])
                    .map(|sum| bits(&sum))
            })
            .unwrap();
        for (rank, sum) in sums.iter().enumerate() {
            assert_eq!(*sum, expected, "rank {rank} of {ranks}");
        }
    }
}

#[test]
fn the_float32_fold_is_the_serial_float32_loop_at_every_rank_count() {
    let values = units();
    let mut serial = [0.25_f32; LEN];
    for unit in values.chunks(LEN) {
        for (s, v) in serial.iter_mut().zip(unit) {
            *s += v;
        }
    }
    for ranks in RANK_COUNTS {
        let folded = group(ranks)
            .run(|rank| {
                let mut state = [0.25_f32; LEN];
                rank.fold_in_rank_order_as(&mut state, &mut |state| {
                    for unit in unit_range(UNITS, rank.rank(), rank.size()) {
                        for (s, v) in state.iter_mut().zip(&values[unit * LEN..(unit + 1) * LEN]) {
                            *s += v;
                        }
                    }
                    Ok(())
                })?;
                Ok(bits(&state))
            })
            .unwrap();
        for (rank, state) in folded.iter().enumerate() {
            assert_eq!(*state, bits(&serial), "rank {rank} of {ranks}");
        }
    }
}

#[test]
fn the_group_wide_largest_of_float32_values_is_the_maximum_and_its_candidate_the_last_of_ties() {
    let outcome = group(4)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            // Ranks 1 and 3 tie for the largest value; the candidate is rank 3's.
            let value = [1.5_f32, 7.25, 3.0, 7.25][rank.rank()];
            let largest = ranks.largest(value)?;
            let (best, index, owner) = ranks.largest_candidate(value, 10 + rank.rank())?;
            Ok((largest, best, index, owner))
        })
        .unwrap();
    for (largest, best, index, owner) in outcome {
        assert_eq!(largest, 7.25);
        assert_eq!((best, index, owner), (7.25, 13, 3));
    }
}

#[test]
fn a_candidate_index_beyond_the_float32_mantissa_is_refused_by_name() {
    let refused = group(2)
        .run(|rank| {
            Ok(Ranks::on(rank)
                .largest_candidate(1.0_f32, (1 << 24) + 1)
                .err()
                .map(|error| matches!(error, Error::Invalid(_))))
        })
        .unwrap();
    assert!(refused.iter().all(|r| *r == Some(true)));
}
