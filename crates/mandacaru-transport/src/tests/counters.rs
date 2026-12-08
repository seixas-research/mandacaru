//! The byte counters equal the analytic count of each operation.

use super::group;
use crate::{unit_range, Traffic, Transport};

const NUMBER: u64 = 8;

#[test]
fn a_broadcast_counts_the_root_s_copies() {
    let (ranks, root, count) = (4usize, 1usize, 5usize);
    let traffic = group(ranks)
        .run(|rank| {
            let mut data = vec![1.5; count];
            rank.broadcast(root, &mut data)?;
            Ok(rank.traffic())
        })
        .unwrap();
    for (rank, t) in traffic.iter().enumerate() {
        let expected = if rank == root {
            Traffic {
                bytes_sent: NUMBER * count as u64 * (ranks as u64 - 1),
                messages_sent: ranks as u64 - 1,
                ..Traffic::default()
            }
        } else {
            Traffic {
                bytes_received: NUMBER * count as u64,
                messages_received: 1,
                ..Traffic::default()
            }
        };
        assert_eq!(*t, expected, "rank {rank}");
    }
}

#[test]
fn an_all_gather_counts_each_ranks_numbers_for_every_other_rank() {
    let ranks = 5usize;
    // Rank r contributes r + 1 numbers.
    let traffic = group(ranks)
        .run(|rank| {
            rank.all_gather(&vec![0.5; rank.rank() + 1])?;
            Ok(rank.traffic())
        })
        .unwrap();
    let total: u64 = (1..=ranks as u64).sum();
    for (rank, t) in traffic.iter().enumerate() {
        let own = rank as u64 + 1;
        assert_eq!(t.bytes_sent, NUMBER * own * (ranks as u64 - 1));
        assert_eq!(t.bytes_received, NUMBER * (total - own));
        assert_eq!(t.messages_sent, ranks as u64 - 1);
        assert_eq!(t.messages_received, ranks as u64 - 1);
    }
}

#[test]
fn a_point_to_point_message_counts_once_on_each_side() {
    let traffic = group(3)
        .run(|rank| {
            match rank.rank() {
                0 => rank.send(2, 4, &[0.0; 6])?,
                2 => {
                    rank.receive(0, 4)?;
                }
                _ => {}
            }
            Ok(rank.traffic())
        })
        .unwrap();
    assert_eq!(
        traffic[0],
        Traffic {
            bytes_sent: 48,
            messages_sent: 1,
            ..Traffic::default()
        }
    );
    assert_eq!(traffic[1], Traffic::default());
    assert_eq!(
        traffic[2],
        Traffic {
            bytes_received: 48,
            messages_received: 1,
            ..Traffic::default()
        }
    );
}

#[test]
fn a_paired_exchange_counts_one_message_each_way() {
    // Rank r sends r + 1 numbers to the next rank and receives the previous rank's.
    let traffic = group(3)
        .run(|rank| {
            let (me, size) = (rank.rank(), rank.size());
            let previous = (me + size - 1) % size;
            rank.sendrecv(
                (me + 1) % size,
                previous,
                4,
                &vec![0.0; me + 1],
                previous + 1,
            )?;
            Ok(rank.traffic())
        })
        .unwrap();
    for (me, t) in traffic.iter().enumerate() {
        let previous = (me + 2) % 3;
        assert_eq!(
            *t,
            Traffic {
                bytes_sent: 8 * (me as u64 + 1),
                bytes_received: 8 * (previous as u64 + 1),
                messages_sent: 1,
                messages_received: 1,
            },
            "rank {me}"
        );
    }
}

#[test]
fn a_reduction_counts_the_ranks_own_units_for_every_other_rank() {
    let (units, len) = (13usize, 3usize);
    for ranks in [1usize, 2, 3, 4, 7] {
        let traffic = group(ranks)
            .run(|rank| {
                let own = rank.unit_range(units);
                rank.sum_units(units, len, &vec![1.0; own.len() * len])?;
                Ok(rank.traffic())
            })
            .unwrap();
        for (rank, t) in traffic.iter().enumerate() {
            let own = unit_range(units, rank, ranks).len() as u64;
            let others = units as u64 - own;
            assert_eq!(t.bytes_sent, NUMBER * own * len as u64 * (ranks as u64 - 1));
            assert_eq!(t.bytes_received, NUMBER * others * len as u64);
            assert_eq!(t.messages_sent, ranks as u64 - 1);
        }
        // One rank has nobody to talk to.
        if ranks == 1 {
            assert_eq!(traffic[0], Traffic::default());
        }
    }
}
