//! The group of ranks a calculation runs on, as the calculation sees it.
//!
//! [`Ranks`] wraps an optional `&dyn Transport`: one process is a group of one, with no transport
//! at all, so every operation then is the serial statement with nothing to send and the
//! single-process route and a rank of a larger group run the same code. The wrapper adds the
//! pieces every distributed calculation needs on top of the trait: the contiguous block of a run
//! of units a rank owns, the memory a payload holds from the rank's context, the decisions the
//! ranks take alike, and the ordered gather and fold that keep the bits of a serial loop.
//!
//! What a unit is (a k-point, a packed pair, a chunk of a table) is the caller's: nothing here
//! knows a physical model.
use crate::{unit_range, Received, Transport};
use mandacaru_math::{Context, Error, Reservation, Result};
use std::ops::Range;

/// What every rank of a group formed in a window of a run of units, in rank order, and the
/// reservation that holds it ([`Ranks::exchange`]).
pub struct Exchanged {
    parts: Vec<Vec<f64>>,
    _held: Reservation,
}

impl Exchanged {
    /// The ranks' numbers in rank order, so in the order of the units they formed.
    pub fn parts(&self) -> &[Vec<f64>] {
        &self.parts
    }
}

/// The group of ranks a calculation runs on: a transport, or none (one process, no
/// communication: every operation is then the serial loop with nothing to exchange).
#[derive(Clone, Copy)]
pub struct Ranks<'a> {
    group: Option<&'a dyn Transport>,
}

impl<'a> Ranks<'a> {
    /// One process.
    pub fn whole() -> Self {
        Self { group: None }
    }

    /// The ranks of `group`, this being one of them.
    pub fn on(group: &'a dyn Transport) -> Self {
        Self { group: Some(group) }
    }

    pub fn rank(&self) -> usize {
        self.group.map_or(0, |g| g.rank())
    }

    pub fn size(&self) -> usize {
        self.group.map_or(1, |g| g.size())
    }

    /// This rank and the size of its group, which an object built for one rank compares against
    /// the group it is used on.
    pub fn position(&self) -> (usize, usize) {
        (self.rank(), self.size())
    }

    pub fn is_whole(&self) -> bool {
        self.size() == 1
    }

    /// The context of this rank: its own budget and pool. `None` for one process, which runs on
    /// the context of the object it calculates.
    pub fn context(&self) -> Option<&'a Context> {
        self.group.map(|g| g.context())
    }

    /// The units of the consecutive run `units` this rank owns: its contiguous block, the first
    /// ranks taking one more when the run does not divide. The whole run on one process.
    pub fn block(&self, units: Range<usize>) -> Range<usize> {
        self.block_of(units, self.rank())
    }

    /// The block of rank `rank` of the same run.
    pub fn block_of(&self, units: Range<usize>, rank: usize) -> Range<usize> {
        let part = unit_range(units.len(), rank, self.size());
        units.start + part.start..units.start + part.end
    }

    /// Holds `numbers` numbers of a payload this rank is about to build or receive (a packed
    /// accumulator, a gathered list) from its own context; `None` for one process, which holds
    /// no payload.
    pub fn hold(&self, numbers: usize) -> Result<Option<Reservation>> {
        match self.group.filter(|g| g.size() > 1) {
            Some(group) => {
                let bytes = numbers
                    .checked_mul(std::mem::size_of::<f64>())
                    .ok_or(Error::Overflow)?;
                Ok(Some(group.context().reserve(bytes)?))
            }
            None => Ok(None),
        }
    }

    /// Collective: whether every rank answers yes. One process: its own answer, with no message.
    /// A decision the ranks must take alike (whether to start a second attempt) goes through
    /// here, between two operations that every rank reaches in the same order, never from an
    /// error path in the middle of an operation: a message posted there would be read by a peer
    /// waiting inside another operation as that operation's.
    pub fn all_of(&self, yes: bool) -> Result<bool> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(yes);
        };
        let answers = group.all_gather(&[f64::from(u8::from(yes))])?;
        Ok(answers.iter().all(|a| a.first() == Some(&1.0)))
    }

    /// Collective: `local`, the outcome of a step every rank takes between two operations (a
    /// reservation of the room for what the peers are about to send), if every rank's succeeded.
    /// If any rank's failed, every rank returns an error and drops what it took: the failing rank
    /// its own, the others the `Error::Budget` of the first rank that ran out of memory (an
    /// `Error::Invalid` naming it for any other failure). No rank goes on to a send that a peer
    /// cannot receive, and none waits for a peer that already left, so the refusal is the same on
    /// every backend and needs no abort of the group. One process: `local` as it is.
    pub fn together<T>(&self, local: Result<T>) -> Result<T> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return local;
        };
        let note = match &local {
            Ok(_) => [0.0; 3],
            Err(Error::Budget {
                requested,
                available,
            }) => [1.0, *requested as f64, *available as f64],
            Err(_) => [2.0, 0.0, 0.0],
        };
        let notes = group.all_gather(&note)?;
        let failed = notes.iter().position(|n| n.first() != Some(&0.0));
        match (local, failed) {
            (Ok(value), None) => Ok(value),
            (Err(error), _) => Err(error),
            (Ok(_), Some(rank)) => Err(match notes[rank].as_slice() {
                [flag, requested, available] if *flag == 1.0 => Error::Budget {
                    requested: *requested as usize,
                    available: *available as usize,
                },
                _ => Error::Invalid(format!("rank {rank} could not take a step all ranks take")),
            }),
        }
    }

    /// Collective: whether the group starts a repeated attempt. One process starts it (it decides
    /// by trying, and keeps the first attempt if the repeat does not fit). A group starts it only
    /// if every rank says it has the room, asked of `room` here, where every rank is between two
    /// operations; a rank whose `room` raises ends the group with that error, and a rank without
    /// room makes every rank decline, so the ranks return the first attempt alike.
    pub fn repeat_together(&self, room: impl FnOnce() -> Result<bool>) -> Result<bool> {
        if self.is_whole() {
            return Ok(true);
        }
        self.all_of(room()?)
    }

    /// Collective: `flag`, which every rank must hold alike (a value each rank derives from
    /// replicated data, like whether an SCF converged); ranks that differ raise, naming the
    /// quantity and the ranks on each side, instead of taking different branches.
    pub fn same(&self, flag: bool, what: &str) -> Result<bool> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(flag);
        };
        let answers = group.all_gather(&[f64::from(u8::from(flag))])?;
        let yes: Vec<usize> = (0..answers.len())
            .filter(|&r| answers[r].first() == Some(&1.0))
            .collect();
        if !yes.is_empty() && yes.len() != answers.len() {
            return Err(Error::Invalid(format!(
                "the ranks disagree on {what}: ranks {yes:?} say yes, the others say no"
            )));
        }
        Ok(flag)
    }

    /// Collective: the smallest of the `value`s the ranks pass. A quantity every rank derives from
    /// its own free memory (a window of chunks) and the group must take alike goes through here.
    pub fn smallest(&self, value: usize) -> Result<usize> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(value);
        };
        let all = group.all_gather(&[value as f64])?;
        Ok(all
            .iter()
            .filter_map(|v| v.first())
            .map(|v| *v as usize)
            .min()
            .unwrap_or(value))
    }

    /// Collective: the largest of the `value`s the ranks pass, which the order of the ranks does
    /// not change.
    pub fn largest(&self, value: f64) -> Result<f64> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(value);
        };
        let all = group.all_gather(&[value])?;
        Ok(all
            .iter()
            .filter_map(|v| v.first().copied())
            .fold(value, f64::max))
    }

    /// Collective: the candidate `(value, index)` every rank holds, the largest by
    /// [`f64::total_cmp`] and, among equal values, the one of the highest rank: the element a
    /// serial `max_by` over the ranks' blocks in order returns (the last of the largest), so the
    /// choice is the one a single process takes. Returns the winning value and index and the
    /// rank that holds it.
    pub fn largest_candidate(&self, value: f64, index: usize) -> Result<(f64, usize, usize)> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok((value, index, 0));
        };
        let all = group.all_gather(&[value, index as f64])?;
        let (rank, best) = all
            .iter()
            .enumerate()
            .filter(|(_, c)| c.len() == 2)
            .max_by(|a, b| a.1[0].total_cmp(&b.1[0]))
            .ok_or_else(|| Error::Invalid("no rank offered a candidate".into()))?;
        Ok((best[0], best[1] as usize, rank))
    }

    /// Collective: `data` on rank `root` copied to every rank (one process: nothing to do).
    pub fn broadcast(&self, root: usize, data: &mut [f64]) -> Result<()> {
        match self.group.filter(|g| g.size() > 1) {
            Some(group) => group.broadcast(root, data),
            None => Ok(()),
        }
    }

    /// Paired exchange ([`Transport::sendrecv`]): `data` to rank `to` under `tag`, and the
    /// `incoming` numbers of rank `from`, whose room is reserved from this rank's context before
    /// anything is sent and held by the reply. A swap of two ranks has `to == from`; the shifts
    /// of a ring have two. One process has no other rank and raises.
    pub fn sendrecv(
        &self,
        to: usize,
        from: usize,
        tag: u32,
        data: &[f64],
        incoming: usize,
    ) -> Result<Received> {
        match self.group {
            Some(group) => group.sendrecv(to, from, tag, data, incoming),
            None => Err(Error::Invalid(
                "one process has no other rank to exchange with".into(),
            )),
        }
    }

    /// Hands `data` to rank `to` under `tag` ([`Transport::send`]); the pair of
    /// [`Ranks::receive`]. One process has no other rank and raises.
    pub fn send(&self, to: usize, tag: u32, data: &[f64]) -> Result<()> {
        match self.group {
            Some(group) => group.send(to, tag, data),
            None => Err(Error::Invalid(
                "one process has no other rank to send to".into(),
            )),
        }
    }

    /// The next message of rank `from` under `tag`, which must hold exactly `incoming` numbers:
    /// their room is reserved from this rank's context before the message is taken and held by
    /// the reply. One process has no other rank and raises.
    pub fn receive(&self, from: usize, tag: u32, incoming: usize) -> Result<Received> {
        let Some(group) = self.group else {
            return Err(Error::Invalid(
                "one process has no other rank to receive from".into(),
            ));
        };
        let held = group
            .context()
            .reserve(incoming.checked_mul(8).ok_or(Error::Overflow)?)?;
        let payload = group.receive(from, tag)?;
        if payload.len() != incoming {
            return Err(Error::Invalid(format!(
                "rank {from} sent {} numbers to rank {}; {incoming} expected",
                payload.len(),
                group.rank()
            )));
        }
        Ok(Received::new(payload, held))
    }

    /// Collective, a group only: the numbers every rank formed (`own`, whose length may differ
    /// between ranks), in rank order, on every rank. A rank's block of a run of units is
    /// contiguous ([`Ranks::block`]), so the concatenation is in unit order and the caller folds
    /// it as the serial loop does, whatever the number of ranks. What the gather holds is
    /// reserved from this rank's context before it is received, at the sizes the ranks announce.
    pub fn exchange(&self, own: &[f64]) -> Result<Exchanged> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Err(Error::Invalid(
                "one process has no ranks to exchange numbers with".into(),
            ));
        };
        let sizes = group.all_gather(&[own.len() as f64])?;
        let total = sizes
            .iter()
            .filter_map(|s| s.first())
            .try_fold(0usize, |sum, n| sum.checked_add(*n as usize))
            .ok_or(Error::Overflow)?;
        let held = group
            .context()
            .reserve(total.checked_mul(8).ok_or(Error::Overflow)?)?;
        let parts = group.all_gather(own)?;
        for (rank, (part, size)) in parts.iter().zip(&sizes).enumerate() {
            if size.first().map(|n| *n as usize) != Some(part.len()) {
                return Err(Error::Invalid(format!(
                    "rank {rank} announced {:?} numbers and sent {}",
                    size.first(),
                    part.len()
                )));
            }
        }
        Ok(Exchanged { parts, _held: held })
    }

    /// `work` runs on one accumulator rank after rank, in rank order, and every rank ends with the
    /// final accumulator ([`Transport::fold_in_rank_order`]); one process runs `work` once.
    pub fn fold(
        &self,
        state: &mut [f64],
        work: &mut dyn FnMut(&mut [f64]) -> Result<()>,
    ) -> Result<()> {
        match self.group.filter(|g| g.size() > 1) {
            Some(group) => group.fold_in_rank_order(state, work),
            None => work(state),
        }
    }

    /// The `units` units of `len` numbers of every rank, in unit order, on every rank, from this
    /// rank's own `local` (its block of the units, [`Ranks::block`]). The caller folds them in
    /// that order.
    pub fn gather(&self, units: usize, len: usize, local: &[f64]) -> Result<Vec<f64>> {
        match self.group.filter(|g| g.size() > 1) {
            Some(group) => group.gather_units(units, len, local),
            None => {
                if units.checked_mul(len) != Some(local.len()) {
                    return Err(Error::Invalid(format!(
                        "one process holds {units} units of {len} numbers, not {} numbers",
                        local.len()
                    )));
                }
                Ok(local.to_vec())
            }
        }
    }

    /// The numbers of every `(set, unit)` task, `len` per task, from the tasks this rank owns
    /// (`own`: set-major, its block of the `units` within a set), as the `sets * units` tasks
    /// of the whole run in the order `set * units + unit`. A copy of the whole list, on every
    /// rank.
    pub fn gather_sets(
        &self,
        units: usize,
        sets: usize,
        len: usize,
        own: &[f64],
    ) -> Result<Vec<f64>> {
        let own_tasks = sets * self.block(0..units).len();
        if own.len() != own_tasks * len {
            return Err(Error::Invalid(format!(
                "this rank owns {own_tasks} (set, unit) tasks of {len} numbers; it passed {} \
                 numbers",
                own.len()
            )));
        }
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(own.to_vec());
        };
        let _held = group
            .context()
            .reserve((2 * sets * units * len).saturating_mul(std::mem::size_of::<f64>()))?;
        let parts = group.all_gather(own)?;
        let mut all = vec![0.0; sets * units * len];
        for (rank, part) in parts.iter().enumerate() {
            let block = self.block_of(0..units, rank);
            if part.len() != sets * block.len() * len {
                return Err(Error::Invalid(format!(
                    "rank {rank} sent {} numbers for its (set, unit) tasks; {} expected",
                    part.len(),
                    sets * block.len() * len
                )));
            }
            for s in 0..sets {
                for (j, k) in block.clone().enumerate() {
                    let from = (s * block.len() + j) * len;
                    let to = (s * units + k) * len;
                    all[to..to + len].copy_from_slice(&part[from..from + len]);
                }
            }
        }
        Ok(all)
    }
}
