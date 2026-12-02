//! The communication a rank is offered.

use crate::units::{tree_sum, unit_range};
use mandacaru_math::{Context, Error, Result};
use std::ops::Range;

/// What one rank has communicated so far, counted at the **logical** level: the payload bytes of
/// each message (eight per number) handed from one rank to another. Headers and the cost of a
/// particular algorithm (a tree broadcast forwards the same payload through other ranks) are not
/// counted, and a rank never counts what it keeps for itself. The counts are therefore a property
/// of the operations called, the same on every backend, and the cluster kit predicts them from the
/// problem alone.
///
/// For `p` ranks, an operation moves, per rank:
///
/// | operation | bytes sent | bytes received |
/// |---|---|---|
/// | `broadcast` of `n` numbers | root `8 n (p - 1)`, others 0 | root 0, others `8 n` |
/// | `all_gather` of `n_r` numbers on rank `r` | `8 n_r (p - 1)` | `8 (sum of n_s) - 8 n_r` |
/// | `send` or `receive` of `n` numbers | `8 n` on the sender | `8 n` on the receiver |
/// | `sum_units` | its `all_gather` of the rank's units | its `all_gather` |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    pub bytes_sent: u64,
    pub bytes_received: u64,
    pub messages_sent: u64,
    pub messages_received: u64,
}

/// Bytes of a payload of `numbers` numbers.
pub(crate) fn payload_bytes(numbers: usize) -> u64 {
    (numbers * std::mem::size_of::<f64>()) as u64
}

/// A rank of a group of `size()` ranks and the operations between them.
///
/// Every rank of the group runs the same program. A **collective** (`broadcast`, `all_gather`,
/// `sum_units`) is called by all ranks, in the same order, with consistent arguments; a rank that
/// breaks this gets an [`Error::Invalid`] naming the mismatch, not a hang. A rank that fails or
/// ends while another waits for it makes that wait an [`Error::Kernel`] naming the rank.
///
/// Numbers travel as `f64`; a complex number is two consecutive numbers, and an integer
/// carried this way is exact only below 2^53. A handle is used by the one thread of its rank
/// (`&self` methods, counters inside), and the trait is object safe: physics code takes
/// `&dyn Transport`.
pub trait Transport {
    /// This rank, in `0..size()`.
    fn rank(&self) -> usize;
    /// The number of ranks.
    fn size(&self) -> usize;
    /// This rank's calculation context: its own memory budget (a node's budget divided by the
    /// ranks on the node, never assumed) and its own worker pool.
    fn context(&self) -> &Context;
    /// Everything this rank has communicated so far.
    fn traffic(&self) -> Traffic;

    /// Collective: `data` on rank `root` is copied into `data` on every other rank, whose slices
    /// must have its length.
    fn broadcast(&self, root: usize, data: &mut [f64]) -> Result<()>;
    /// Collective: every rank's `local` (the lengths may differ, an empty one is allowed) to all
    /// ranks; element `r` of the result is rank `r`'s.
    fn all_gather(&self, local: &[f64]) -> Result<Vec<Vec<f64>>>;
    /// Hands `data` to rank `to` under `tag`; it does not wait for the receiver. A rank cannot
    /// send to itself.
    fn send(&self, to: usize, tag: u32, data: &[f64]) -> Result<()>;
    /// Waits for the next message of rank `from`, which must carry `tag`: messages between two
    /// ranks arrive in the order they were sent.
    fn receive(&self, from: usize, tag: u32) -> Result<Vec<f64>>;

    /// The units of `units` this rank computes ([`unit_range`] for this rank and group).
    fn unit_range(&self, units: usize) -> Range<usize> {
        unit_range(units, self.rank(), self.size())
    }

    /// Collective, **deterministic reduction**: the sum of `units` partial-sum vectors of `len`
    /// numbers, on every rank, bit-identical for any number of ranks.
    ///
    /// `local` holds this rank's units, `self.unit_range(units)`, one after the other. The units
    /// are gathered raw, never summed per rank, and every rank then combines all of them with
    /// [`tree_sum`] in the fixed tree over the unit indices. The communication is that of an
    /// `all_gather` of the rank's own units.
    fn sum_units(&self, units: usize, len: usize, local: &[f64]) -> Result<Vec<f64>> {
        if units == 0 {
            return Err(Error::Invalid(
                "a reduction needs at least one partial-sum unit".into(),
            ));
        }
        let own = self.unit_range(units);
        if own.len().checked_mul(len) != Some(local.len()) {
            return Err(Error::Invalid(format!(
                "rank {} of {} computes units {}..{} of {units}, {} numbers of {len} each; \
                 it passed {} numbers",
                self.rank(),
                self.size(),
                own.start,
                own.end,
                own.len(),
                local.len()
            )));
        }
        // The gathered units, their concatenation and the tree's scratch (one vector per level)
        // are reserved from this rank's budget before they are allocated.
        let levels = (usize::BITS - units.leading_zeros()) as usize;
        let numbers = units
            .checked_mul(2)
            .and_then(|n| n.checked_add(levels + 1))
            .and_then(|n| n.checked_mul(len))
            .ok_or(Error::Overflow)?;
        let _held = self.context().reserve(payload_bytes(numbers) as usize)?;
        let gathered = self.all_gather(local)?;
        let mut all = Vec::with_capacity(units * len);
        for (rank, part) in gathered.iter().enumerate() {
            let expected = unit_range(units, rank, self.size()).len() * len;
            if part.len() != expected {
                return Err(Error::Invalid(format!(
                    "rank {rank} sent {} numbers for its units of the reduction; {expected} expected",
                    part.len()
                )));
            }
            all.extend_from_slice(part);
        }
        tree_sum(units, len, &all)
    }
}
