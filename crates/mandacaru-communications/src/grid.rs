//! Sub-communicators (`SubTransport`) and two-level process grids (`PoleGrid`) built on top of
//! [`Transport`], supporting PEXSI's two-level parallelism (embarrassingly parallel across poles
//! and intra-pole subgroup communicators) on **both** `InProcess` and Open MPI backends with exact
//! bit-identity across rank counts and topologies.

use crate::transport::{Channel, Traffic, Transport};
use crate::wire::{Dtype, Payload, WireMut, WireRef};
use mandacaru_math::{Context, Error, Result};
use std::cell::Cell;

/// A sub-communicator partitioned from a parent [`Transport`] by `(color, key)` (the collective
/// semantics of `MPI_Comm_split`), implemented via paired exchanges over the parent transport so
/// it runs identically on `InProcess` and MPI without extra deadlocks.
pub struct SubTransport<'a> {
    parent: &'a dyn Transport,
    /// Parent global ranks belonging to this color, sorted by `(key, global_rank)`.
    members: Vec<usize>,
    /// This rank's local index in `0..members.len()`.
    local_rank: usize,
    /// Disjoint tag space derived from `color` to isolate sub-communicator messages.
    tag_salt: u32,
    traffic: Cell<Traffic>,
}

impl<'a> SubTransport<'a> {
    /// Collective over `parent`: splits `parent` into disjoint sub-communicators by `color`,
    /// ordering ranks within each color by `(key, parent.rank())`.
    pub fn split(parent: &'a dyn Transport, color: usize, key: usize) -> Result<Self> {
        let info = parent.all_gather(&[color as f64, key as f64])?;
        let mut pairs: Vec<(usize, usize)> = info
            .iter()
            .enumerate()
            .filter_map(|(r, v)| {
                if v.len() == 2 && (v[0] as usize) == color {
                    Some((v[1] as usize, r))
                } else {
                    None
                }
            })
            .collect();
        pairs.sort_unstable();
        let members: Vec<usize> = pairs.into_iter().map(|(_, r)| r).collect();
        let me = parent.rank();
        let local_rank = members
            .iter()
            .position(|&r| r == me)
            .ok_or_else(|| Error::Kernel("sub-communicator split lost current rank".into()))?;
        let tag_salt = ((color as u32).wrapping_mul(2654435761) & 0x3FFF) << 12;
        Ok(Self {
            parent,
            members,
            local_rank,
            tag_salt,
            traffic: Cell::new(Traffic::default()),
        })
    }

    fn map_channel(&self, channel: Channel) -> Channel {
        match channel {
            Channel::Fold => Channel::Tag(self.tag_salt | 1),
            Channel::Tag(t) => Channel::Tag(self.tag_salt | (t & 0x0FFF).max(2)),
        }
    }

    fn check_peer(&self, peer: usize, what: &str) -> Result<usize> {
        if peer >= self.members.len() {
            return Err(Error::Invalid(format!(
                "{what} peer {peer} out of range for sub-communicator of size {}",
                self.members.len()
            )));
        }
        Ok(self.members[peer])
    }
}

impl Transport for SubTransport<'_> {
    fn rank(&self) -> usize {
        self.local_rank
    }

    fn size(&self) -> usize {
        self.members.len()
    }

    fn context(&self) -> &Context {
        self.parent.context()
    }

    fn traffic(&self) -> Traffic {
        self.traffic.get()
    }

    fn broadcast_wire(&self, root: usize, mut data: WireMut<'_>) -> Result<()> {
        let p = self.members.len();
        if root >= p {
            return Err(Error::Invalid(format!(
                "sub-communicator broadcast root {root} >= size {p}"
            )));
        }
        if p == 1 {
            return Ok(());
        }
        let ch = Channel::Tag(self.tag_salt | 0x0FFE);
        let dtype = match &data {
            WireMut::F32(_) => Dtype::F32,
            WireMut::F64(_) => Dtype::F64,
        };
        if self.local_rank == root {
            let wire_ref = match &data {
                WireMut::F32(s) => WireRef::F32(s),
                WireMut::F64(s) => WireRef::F64(s),
            };
            for peer in 0..p {
                if peer != root {
                    self.parent.send_on(self.members[peer], ch, wire_ref)?;
                }
            }
        } else {
            let payload = self.parent.receive_on(self.members[root], ch, dtype)?;
            match (&mut data, payload) {
                (WireMut::F64(dst), Payload::F64(src)) if dst.len() == src.len() => {
                    dst.copy_from_slice(&src);
                }
                (WireMut::F32(dst), Payload::F32(src)) if dst.len() == src.len() => {
                    dst.copy_from_slice(&src);
                }
                _ => {
                    return Err(Error::Invalid(
                        "sub-communicator broadcast length or scalar mismatch".into(),
                    ))
                }
            }
        }
        Ok(())
    }

    fn all_gather_wire(&self, local: WireRef<'_>) -> Result<Vec<Payload>> {
        let p = self.members.len();
        let dtype = match local {
            WireRef::F32(_) => Dtype::F32,
            WireRef::F64(_) => Dtype::F64,
        };
        let own = match local {
            WireRef::F32(s) => Payload::F32(s.to_vec()),
            WireRef::F64(s) => Payload::F64(s.to_vec()),
        };
        if p == 1 {
            return Ok(vec![own]);
        }
        // Ring all-gather via deadlock-free `sendrecv_on`: `p - 1` steps around `members`.
        let mut results: Vec<Option<Payload>> = vec![None; p];
        results[self.local_rank] = Some(own);
        let ch = Channel::Tag(self.tag_salt | 0x0FFD);
        for step in 1..p {
            let send_peer = (self.local_rank + step) % p;
            let recv_peer = (self.local_rank + p - step) % p;
            let got = self.parent.sendrecv_on(
                self.members[send_peer],
                self.members[recv_peer],
                ch,
                local,
            )?;
            let got_dtype = match &got {
                Payload::F32(_) => Dtype::F32,
                Payload::F64(_) => Dtype::F64,
            };
            if got_dtype != dtype {
                return Err(Error::Invalid(
                    "sub-communicator all_gather scalar mismatch".into(),
                ));
            }
            results[recv_peer] = Some(got);
        }
        Ok(results.into_iter().map(|v| v.unwrap()).collect())
    }

    fn send_on(&self, to: usize, channel: Channel, data: WireRef<'_>) -> Result<()> {
        let global_to = self.check_peer(to, "send")?;
        if to == self.local_rank {
            return Err(Error::Invalid(
                "sub-communicator cannot send to itself".into(),
            ));
        }
        self.parent
            .send_on(global_to, self.map_channel(channel), data)
    }

    fn receive_on(&self, from: usize, channel: Channel, dtype: Dtype) -> Result<Payload> {
        let global_from = self.check_peer(from, "receive")?;
        if from == self.local_rank {
            return Err(Error::Invalid(
                "sub-communicator cannot receive from itself".into(),
            ));
        }
        self.parent
            .receive_on(global_from, self.map_channel(channel), dtype)
    }

    fn sendrecv_on(
        &self,
        to: usize,
        from: usize,
        channel: Channel,
        data: WireRef<'_>,
    ) -> Result<Payload> {
        let global_to = self.check_peer(to, "sendrecv to")?;
        let global_from = self.check_peer(from, "sendrecv from")?;
        self.parent
            .sendrecv_on(global_to, global_from, self.map_channel(channel), data)
    }
}

/// Two-level process grid for PEXSI: partitions `P_total = pole_groups * intra_size` ranks into:
/// - `pole_group_id in 0..pole_groups` (Level-1 embarrassing parallelism across complex poles)
/// - `intra_comm` of size `intra_size` (Level-2 intra-pole communicator for distributed factorization)
/// - `inter_comm` of size `pole_groups` (orthogonal communicator connecting matching intra-ranks
///   across pole groups for deterministic fixed-order pole reductions!)
pub struct PoleGrid<'a> {
    pub pole_groups: usize,
    pub intra_size: usize,
    pub pole_group_id: usize,
    pub intra_rank: usize,
    pub intra_comm: SubTransport<'a>,
    pub inter_comm: SubTransport<'a>,
}

impl<'a> PoleGrid<'a> {
    /// Collective over `parent`: builds an orthogonal `(pole_groups x intra_size)` process grid.
    /// `pole_groups` must divide `parent.size()` evenly (`1 <= pole_groups <= parent.size()`).
    pub fn new(parent: &'a dyn Transport, pole_groups: usize) -> Result<Self> {
        let total = parent.size();
        if pole_groups == 0 || pole_groups > total || total % pole_groups != 0 {
            return Err(Error::Invalid(format!(
                "PoleGrid requires pole_groups ({pole_groups}) to divide total ranks ({total})"
            )));
        }
        let intra_size = total / pole_groups;
        let global = parent.rank();
        let pole_group_id = global / intra_size;
        let intra_rank = global % intra_size;
        let intra_comm = SubTransport::split(parent, pole_group_id, intra_rank)?;
        let inter_comm = SubTransport::split(parent, pole_groups + intra_rank, pole_group_id)?;
        Ok(Self {
            pole_groups,
            intra_size,
            pole_group_id,
            intra_rank,
            intra_comm,
            inter_comm,
        })
    }

    /// Evaluates `num_poles` poles distributed across `pole_groups` and combines their fixed-length
    /// `f64` payloads via deterministic fixed-order `sum_units`, producing **bit-identical**
    /// outputs across any `(pole_groups, intra_size)` factorization!
    pub fn reduce_poles(
        &self,
        num_poles: usize,
        payload_len: usize,
        eval_pole: &(dyn Fn(usize) -> Result<Vec<f64>> + Sync),
    ) -> Result<Vec<f64>> {
        let own = self.inter_comm.unit_range(num_poles);
        let mut local = Vec::with_capacity(own.len() * payload_len);
        for pole_idx in own {
            let p = eval_pole(pole_idx)?;
            if p.len() != payload_len {
                return Err(Error::Invalid(format!(
                    "pole {pole_idx} returned length {}, expected {payload_len}",
                    p.len()
                )));
            }
            local.extend_from_slice(&p);
        }
        self.inter_comm.sum_units(num_poles, payload_len, &local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::InProcess;

    #[test]
    fn pole_grid_reduction_is_bit_identical_across_rank_counts_and_topologies() {
        let num_poles = 19usize;
        let payload_len = 7usize;
        let eval = |p: usize| -> Result<Vec<f64>> {
            Ok((0..payload_len)
                .map(|j| ((p + 1) as f64 * 0.137 + j as f64 * 0.719).sin())
                .collect())
        };

        let run = |total_ranks: usize, pole_groups: usize| -> Vec<f64> {
            let group = InProcess::new(total_ranks, 64 * 1024 * 1024).unwrap();
            let results = group
                .run(|rank| {
                    let grid = PoleGrid::new(rank, pole_groups)?;
                    grid.reduce_poles(num_poles, payload_len, &eval)
                })
                .unwrap();
            // Every rank must receive bit-identical output.
            for r in 1..results.len() {
                assert_eq!(results[r], results[0]);
            }
            results[0].clone()
        };

        let serial = run(1, 1);
        assert_eq!(run(2, 2), serial);
        assert_eq!(run(4, 4), serial);
        assert_eq!(run(4, 2), serial);
        assert_eq!(run(6, 3), serial);
    }
}
