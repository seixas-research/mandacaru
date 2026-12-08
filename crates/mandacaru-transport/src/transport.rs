//! The communication a rank is offered.

use crate::units::{tree_sum, unit_range};
use mandacaru_math::{Context, Error, Reservation, Result};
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
/// | `sendrecv` of `n` numbers out and `m` in | `8 n` to the one rank | `8 m` from the other |
/// | `sum_units`, `gather_units` | its `all_gather` of the rank's units | its `all_gather` |
/// | `fold_in_rank_order` of `n` numbers | `8 n` to the next rank, plus on the last rank `8 n (p - 1)` | `8 n` from the previous rank (ranks above 0), plus `8 n` from the last rank (all but the last) |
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
    /// Hands `data` to rank `to` on `channel`; the in-process backend does not wait for the
    /// receiver, and a backend over a message library may (a large message goes when the
    /// receiver takes it), so a caller never relies on a send returning before its peer receives.
    /// A rank cannot send to itself. A backend implements this and [`Transport::receive_on`]; a
    /// caller uses [`Transport::send`], whose tags can never reach the channel of an ordered
    /// operation.
    fn send_on(&self, to: usize, channel: Channel, data: &[f64]) -> Result<()>;
    /// Waits for the next message of rank `from`, which must come on `channel`: messages between
    /// two ranks arrive in the order they were sent.
    fn receive_on(&self, from: usize, channel: Channel) -> Result<Vec<f64>>;
    /// Hands `data` to rank `to` on `channel` and returns the next message of rank `from` on it,
    /// as one operation: the send and the receive progress together, so two ranks that call it
    /// at once on each other (or every rank of a ring) cannot wait on each other's send, however
    /// large the messages and whether or not the backend buffers them. A backend implements this
    /// (`MPI_Sendrecv`); a caller uses [`Transport::sendrecv`], which reserves the room for the
    /// reply first, so an implementation does not check the reply against the budget again.
    fn sendrecv_on(
        &self,
        to: usize,
        from: usize,
        channel: Channel,
        data: &[f64],
    ) -> Result<Vec<f64>>;

    /// Paired exchange: hands `data` to rank `to` under `tag` and returns the message of rank
    /// `from`, which must carry `tag` and hold exactly `incoming` numbers. A swap between two
    /// ranks is `to == from`; the shifts of a ring (send to `rank + d`, receive from `rank - d`)
    /// have two ranks. Both ranks of a swap call it, neither sends and then receives. The room
    /// for the `incoming` numbers is reserved from this rank's budget before anything is sent,
    /// and the reply holds it until the caller drops the reply.
    fn sendrecv(
        &self,
        to: usize,
        from: usize,
        tag: u32,
        data: &[f64],
        incoming: usize,
    ) -> Result<Received> {
        let bytes = incoming
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or(Error::Overflow)?;
        let held = self.context().reserve(bytes)?;
        let payload = self.sendrecv_on(to, from, Channel::Tag(tag), data)?;
        if payload.len() != incoming {
            return Err(Error::Invalid(format!(
                "rank {from} sent {} numbers to rank {}; {incoming} expected",
                payload.len(),
                self.rank()
            )));
        }
        Ok(Received::new(payload, held))
    }

    /// Hands `data` to rank `to` under `tag` ([`Transport::send_on`]). A rank cannot send to
    /// itself.
    fn send(&self, to: usize, tag: u32, data: &[f64]) -> Result<()> {
        self.send_on(to, Channel::Tag(tag), data)
    }
    /// Waits for the next message of rank `from`, which must carry `tag`: messages between two
    /// ranks arrive in the order they were sent.
    fn receive(&self, from: usize, tag: u32) -> Result<Vec<f64>> {
        self.receive_on(from, Channel::Tag(tag))
    }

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
        check_units(self, units, len, local)?;
        // The gathered units, their concatenation and the tree's scratch (one vector per level)
        // are reserved from this rank's budget before they are allocated.
        let levels = (usize::BITS - units.leading_zeros()) as usize;
        let numbers = units
            .checked_mul(2)
            .and_then(|n| n.checked_add(levels + 1))
            .and_then(|n| n.checked_mul(len))
            .ok_or(Error::Overflow)?;
        let _held = self.context().reserve(payload_bytes(numbers) as usize)?;
        let all = gathered_units(self, units, len, local)?;
        tree_sum(units, len, &all)
    }

    /// Collective: every rank's units of a problem of `units` units of `len` numbers, all of them,
    /// on every rank, in the order of the unit indices (the raw gather [`Transport::sum_units`]
    /// starts with, without its combination).
    ///
    /// A caller whose own sum is a fold in a fixed order that the fixed tree would regroup (so
    /// the bits of the serial route would change) folds the returned units itself, in index order:
    /// the bits are those of the serial fold at any rank count, because each unit is formed by the
    /// rank that owns it alone. `local` holds this rank's units, `self.unit_range(units)`, one
    /// after the other.
    fn gather_units(&self, units: usize, len: usize, local: &[f64]) -> Result<Vec<f64>> {
        check_units(self, units, len, local)?;
        let numbers = units
            .checked_mul(2)
            .and_then(|n| n.checked_mul(len))
            .ok_or(Error::Overflow)?;
        let _held = self.context().reserve(payload_bytes(numbers) as usize)?;
        gathered_units(self, units, len, local)
    }

    /// Collective: `work` runs on one accumulator, rank after rank in rank order, and every rank
    /// ends with the final accumulator.
    ///
    /// Rank 0 runs `work` on `state` as it is, rank `r` receives the accumulator rank `r - 1`
    /// ended with, runs `work` on it and hands it on, and the last rank broadcasts the result.
    /// What a rank's `work` adds is therefore added after everything the lower ranks added, in
    /// the order of one serial loop over the units `0..units` split into the ranks' contiguous
    /// blocks ([`Transport::unit_range`]): the floating-point operations are the serial loop's,
    /// so the bits do not depend on the rank count. The ranks do their expensive, independent
    /// work before they enter; only the (cheap) accumulation waits for its turn. The
    /// accumulators of the ranks above 0 hold what they are given: their `state` on entry is
    /// overwritten. One rank runs `work` once on `state`, with no communication.
    fn fold_in_rank_order(
        &self,
        state: &mut [f64],
        work: &mut dyn FnMut(&mut [f64]) -> Result<()>,
    ) -> Result<()> {
        let (rank, size) = (self.rank(), self.size());
        // The copy a rank receives is held from this rank's budget while it is copied in.
        let copy = payload_bytes(state.len()) as usize;
        let _held = if rank > 0 {
            Some(self.context().reserve(copy)?)
        } else {
            None
        };
        if rank > 0 {
            let received = self.receive_on(rank - 1, Channel::Fold)?;
            if received.len() != state.len() {
                return Err(Error::Invalid(format!(
                    "rank {rank} holds an accumulator of {} numbers; rank {} handed on {}",
                    state.len(),
                    rank - 1,
                    received.len()
                )));
            }
            state.copy_from_slice(&received);
        }
        work(state)?;
        if rank + 1 < size {
            self.send_on(rank + 1, Channel::Fold, state)?;
        }
        if size > 1 {
            self.broadcast(size - 1, state)?;
        }
        Ok(())
    }
}

/// The reply of a paired exchange ([`Transport::sendrecv`]) and the reservation that holds it
/// from this rank's budget: both end when the reply is dropped.
pub struct Received {
    payload: Vec<f64>,
    _held: Reservation,
}

impl Received {
    /// The reply `payload` and the reservation that holds it.
    pub(crate) fn new(payload: Vec<f64>, held: Reservation) -> Self {
        Self {
            payload,
            _held: held,
        }
    }

    /// The numbers of the other rank's message.
    pub fn payload(&self) -> &[f64] {
        &self.payload
    }
}

/// Where a message between two ranks travels. The ordered operations have a channel of their own,
/// so no tag a caller picks (the largest included) can be mistaken for what they hand on: a
/// message of one channel received as another raises, naming both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    /// The messages of [`Transport::send`] and [`Transport::receive`] under a caller's tag.
    Tag(u32),
    /// The accumulator [`Transport::fold_in_rank_order`] hands from rank to rank.
    Fold,
}

/// The arguments of a reduction against this rank's block of units, before any memory is
/// reserved for it.
fn check_units<T: Transport + ?Sized>(
    transport: &T,
    units: usize,
    len: usize,
    local: &[f64],
) -> Result<()> {
    if units == 0 {
        return Err(Error::Invalid(
            "a reduction needs at least one partial-sum unit".into(),
        ));
    }
    let own = transport.unit_range(units);
    if own.len().checked_mul(len) != Some(local.len()) {
        return Err(Error::Invalid(format!(
            "rank {} of {} computes units {}..{} of {units}, {} numbers of {len} each; \
             it passed {} numbers",
            transport.rank(),
            transport.size(),
            own.start,
            own.end,
            own.len(),
            local.len()
        )));
    }
    Ok(())
}

/// The units of every rank, in unit order, from this rank's own: the raw gather behind
/// [`Transport::sum_units`] and [`Transport::gather_units`], after [`check_units`] (the caller
/// reserves its memory).
fn gathered_units<T: Transport + ?Sized>(
    transport: &T,
    units: usize,
    len: usize,
    local: &[f64],
) -> Result<Vec<f64>> {
    let gathered = transport.all_gather(local)?;
    let mut all = Vec::with_capacity(units * len);
    for (rank, part) in gathered.iter().enumerate() {
        let expected = unit_range(units, rank, transport.size()).len() * len;
        if part.len() != expected {
            return Err(Error::Invalid(format!(
                "rank {rank} sent {} numbers for its units of the reduction; {expected} expected",
                part.len()
            )));
        }
        all.extend_from_slice(part);
    }
    Ok(all)
}
