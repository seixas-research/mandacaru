//! The reduction of fixed partial-sum units is bit-identical at every rank count.

use super::group;
use crate::{tree_sum, unit_range, InProcess, Transport};
use mandacaru_math::Error;

const UNITS: usize = 13;
const LEN: usize = 3;
const RANK_COUNTS: [usize; 5] = [1, 2, 3, 4, 7];

/// `UNITS` vectors of `LEN` numbers spanning sixteen orders of magnitude, with both signs, so
/// that a change in the order of the additions changes the bits.
fn units() -> Vec<f64> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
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

/// The documented tree, written out again: a node of `n > 1` units splits at `ceil(n / 2)`.
fn reference(units: &[&[f64]]) -> Vec<f64> {
    if units.len() == 1 {
        return units[0].to_vec();
    }
    let middle = units.len().div_ceil(2);
    let left = reference(&units[..middle]);
    let right = reference(&units[middle..]);
    left.iter().zip(&right).map(|(a, b)| a + b).collect()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn serial_tree(values: &[f64]) -> Vec<f64> {
    let rows: Vec<&[f64]> = values.chunks(LEN).collect();
    reference(&rows)
}

#[test]
fn the_reduction_is_the_same_bits_at_every_rank_count() {
    let values = units();
    let expected = bits(&serial_tree(&values));
    assert_eq!(bits(&tree_sum(UNITS, LEN, &values).unwrap()), expected);
    for ranks in RANK_COUNTS {
        let sums = group(ranks)
            .run(|rank| {
                let own = rank.unit_range(UNITS);
                rank.sum_units(UNITS, LEN, &values[own.start * LEN..own.end * LEN])
            })
            .unwrap();
        assert_eq!(sums.len(), ranks);
        for (rank, sum) in sums.iter().enumerate() {
            assert_eq!(bits(sum), expected, "rank {rank} of {ranks}");
        }
    }
}

#[test]
fn the_test_can_tell_a_per_rank_sum_from_the_fixed_tree() {
    // The data must make the order matter: summing each rank's units first and the ranks'
    // sums afterwards gives other bits than the tree for some rank count.
    let values = units();
    let expected = bits(&serial_tree(&values));
    let differing = RANK_COUNTS
        .iter()
        .filter(|&&ranks| {
            let mut total = vec![0.0; LEN];
            for rank in 0..ranks {
                let range = unit_range(UNITS, rank, ranks);
                let mut partial = vec![0.0; LEN];
                for unit in range {
                    for (p, v) in partial
                        .iter_mut()
                        .zip(&values[unit * LEN..(unit + 1) * LEN])
                    {
                        *p += v;
                    }
                }
                for (t, p) in total.iter_mut().zip(&partial) {
                    *t += p;
                }
            }
            bits(&total) != expected
        })
        .count();
    assert!(differing >= 2, "{differing} rank counts changed the bits");
}

#[test]
fn the_unit_ranges_follow_each_other_and_cover_the_units() {
    for ranks in [1, 2, 3, 4, 7, 20] {
        let mut next = 0;
        for rank in 0..ranks {
            let range = unit_range(UNITS, rank, ranks);
            assert_eq!(range.start, next);
            assert!(range.len() <= UNITS.div_ceil(ranks));
            next = range.end;
        }
        assert_eq!(next, UNITS);
    }
}

#[test]
fn more_ranks_than_units_still_reduce() {
    let units = 3;
    let values = &units_of(units);
    let expected = bits(&reference(&values.chunks(LEN).collect::<Vec<_>>()));
    let sums = group(7)
        .run(|rank| {
            let own = rank.unit_range(units);
            rank.sum_units(units, LEN, &values[own.start * LEN..own.end * LEN])
        })
        .unwrap();
    assert!(sums.iter().all(|sum| bits(sum) == expected));
}

fn units_of(count: usize) -> Vec<f64> {
    units()[..count * LEN].to_vec()
}

#[test]
fn a_reduction_over_no_units_or_the_wrong_shape_raises() {
    assert!(matches!(
        tree_sum::<f64>(0, LEN, &[]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        tree_sum(2, LEN, &[0.0; 5]),
        Err(Error::Invalid(_))
    ));
    let one = group(1);
    assert!(matches!(
        one.run(|rank| rank.sum_units(0, LEN, &[])),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        one.run(|rank| rank.sum_units(2, LEN, &[0.0; 5])),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn a_malformed_reduction_is_refused_before_its_memory_is_asked_for() {
    // A size no budget holds: the shape is checked first, so the error is the shape's, not an
    // overflow of the reservation or a refusal of the budget.
    let one = group(1);
    assert!(matches!(
        one.run(|rank| rank.sum_units(0, usize::MAX, &[])),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        one.run(|rank| rank.gather_units(0, usize::MAX, &[])),
        Err(Error::Invalid(_))
    ));
    // A budget of a few bytes: the wrong number of units is still the shape's error.
    let tiny = InProcess::new(1, 64).unwrap();
    assert!(matches!(
        tiny.run(|rank| rank.sum_units(2, LEN, &[0.0; 5])),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        tiny.run(|rank| rank.gather_units(2, LEN, &[0.0; 5])),
        Err(Error::Invalid(_))
    ));
    // The same calls with the right shape reach the reservation and are refused by it.
    assert!(matches!(
        tiny.run(|rank| rank.sum_units(2, LEN, &[0.0; 6])),
        Err(Error::Budget { .. })
    ));
}
