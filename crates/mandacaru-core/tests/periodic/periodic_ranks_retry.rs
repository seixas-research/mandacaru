//! A group of ranks whose SCF does not converge, with one rank short of memory. One process keeps
//! the first run when the repeat does not fit beside it; a group cannot decide that rank by rank (a
//! rank that stops answering the others' collective operations is read as another operation), so
//! the ranks agree before the repeat whether every one of them has the room
//! (`Ranks::repeat_together`, whose decision is unit-tested on the in-process transport), and a
//! memory error anywhere else raises, by name, on the rank that met it and ends the group.
//!
//! Here one rank of two holds back all but a growing amount of its memory. Each squeezed group
//! either runs the whole calculation (the repeat included) with the bits of the roomy run on every
//! rank, or raises the squeezed rank's memory error: never a split group, never a hang. On this
//! cell the room the repeat asks for is what the first run needed to finish, so no squeeze leaves
//! a group that finishes the first run and declines the repeat; that decision is the unit test's.
//! Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{differing, digest, group, options, setup, shared_items, Item};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::{Error, Result};
use mandacaru_periodic::Options;

/// An iteration limit no SCF of the cell converges within, so the repeat is started where it can
/// be.
fn unconverged() -> Options {
    Options {
        max_iterations: 3,
        ..options()
    }
}

const MIB: usize = 1 << 20;
const FINE: usize = 64 * 1024;

/// What a rank of one run reports.
#[derive(Debug)]
struct Report {
    converged: bool,
    /// The messages the rank sent during the solve.
    sent: u64,
    /// The memory the rank had free after its crystal was built.
    free: usize,
    items: Vec<Item>,
}

/// One run of a group of two. Rank 0 holds back all of its free memory but `leave` bytes after
/// the build (`None`: nothing held back), then every rank solves the unconverged cell.
fn run(leave: Option<usize>) -> Result<Vec<Report>> {
    group(2).run(|rank| {
        let ranks = Ranks::on(rank);
        let ctx = rank.context();
        let crystal = setup(ctx).build_on(ranks)?;
        let free = ctx.free_budget_bytes();
        let _held = match leave {
            Some(leave) if rank.rank() == 0 => Some(ctx.reserve(free.saturating_sub(leave))?),
            _ => None,
        };
        let before = rank.traffic().messages_sent;
        let state = crystal.solve_on(ranks, &unconverged())?;
        Ok(Report {
            converged: state.converged(),
            sent: rank.traffic().messages_sent - before,
            free,
            items: shared_items(&state),
        })
    })
}

/// The memory refusals a rank without room may raise.
fn is_memory(error: &Error) -> bool {
    matches!(
        error,
        Error::Budget { .. } | Error::LayoutBudget(_) | Error::Allocation
    )
}

/// The roomy run every squeezed group is held to: its messages per rank and its bits.
struct Roomy {
    sent: Vec<u64>,
    items: Vec<Item>,
}

impl Roomy {
    /// Whether the group finished with `leave` bytes left on rank 0; a group that finished did it
    /// as the roomy run did, on every rank (the messages, the bits), and a group that did not
    /// raised a memory error. A group whose ranks split or differ in a bit fails here.
    fn finishes(&self, leave: usize) -> bool {
        match run(Some(leave)) {
            Ok(reports) => {
                for (rank, report) in reports.iter().enumerate() {
                    assert!(!report.converged, "{leave} bytes, rank {rank}");
                    assert_eq!(
                        report.sent, self.sent[rank],
                        "{leave} bytes: rank {rank} did not run the whole calculation"
                    );
                    assert!(
                        differing(&format!("rank {rank}"), &self.items, &report.items).is_empty(),
                        "{leave} bytes: rank {rank} is not the roomy run"
                    );
                }
                println!("{leave} bytes left on rank 0: the group finishes");
                true
            }
            Err(error) if is_memory(&error) => {
                println!("{leave} bytes left on rank 0: the group ends with its error ({error})");
                false
            }
            Err(other) => panic!("{leave} bytes: the group raised {other:?}"),
        }
    }
}

#[test]
fn a_rank_short_of_memory_ends_the_group_with_its_error_or_the_group_finishes_alike() {
    let roomy = run(None).unwrap();
    assert!(roomy.iter().all(|r| !r.converged));
    let free = roomy[0].free;
    let roomy = Roomy {
        sent: roomy.iter().map(|r| r.sent).collect(),
        items: roomy[0].items.clone(),
    };
    println!(
        "roomy: {:?} messages per rank for the first run and its repeat, {free} bytes free after \
         the build, state digest {:016x}",
        roomy.sent,
        digest(&roomy.items)
    );
    // Rank 0 keeps `leave` bytes: none, then a MiB more at a time until the group finishes, then
    // the last MiB halved down to a fine step. Whatever the budget, the group is one or the other.
    assert!(!roomy.finishes(0), "a rank with no memory cannot run");
    let mut high = MIB;
    while !roomy.finishes(high) {
        high += MIB;
        assert!(high < free, "no squeeze up to the whole budget finishes");
    }
    let mut low = high - MIB;
    while high - low > FINE {
        let middle = low + (high - low) / 2;
        if roomy.finishes(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    println!("the group raises with {low} bytes left on rank 0 and finishes with {high}");
    assert!(
        !roomy.finishes(low),
        "the squeeze that raised must raise again"
    );
}
