//! The in-process backend: the ranks of a group are threads of this process.
//!
//! Always built, with no dependency beyond the standard library. It runs a whole distributed
//! algorithm in one test, at any rank count, with the semantics (and the counted traffic) of a
//! real launch. Ranks are not lanes of a [`Context`]: a rank is a thread of its own with its own
//! `Context`, so the context's pool and its no-nesting rule are untouched.
//!
//! One channel joins each ordered pair of ranks, and only the source rank's endpoint owns its
//! sending end. A rank that panics, fails or ends drops its endpoint, which disconnects every
//! channel it sends on: a rank waiting for it gets an error naming it, so a failure cannot hang
//! the group. Sends never block (the channels are unbounded), so a collective in which every
//! rank sends before it receives cannot deadlock. A paired exchange is posted and then taken here,
//! which the unbounded channels make safe; it is an operation of its own so that a backend whose
//! sends block carries it out as one `MPI_Sendrecv`.

use crate::transport::{payload_bytes, Channel, Traffic, Transport};
use crate::wire::{Dtype, Payload, WireMut, WireRef};
use mandacaru_math::{Context, Error, Result};
use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};

/// The most ranks one in-process group simulates (one channel per ordered pair of them).
pub const MAX_RANKS: usize = 256;

/// The stack of a rank's thread, the size of a worker of the context's pool.
const RANK_STACK_BYTES: usize = 8 * 1024 * 1024;

/// A node's memory budget divided by the ranks sharing the node: the budget one rank holds. A
/// budget too small to give every rank at least a byte raises; nothing assumes a rank's share.
pub fn rank_memory(node_bytes: usize, ranks_per_node: usize) -> Result<usize> {
    if ranks_per_node == 0 {
        return Err(Error::Invalid("a node holds at least one rank".into()));
    }
    let share = node_bytes / ranks_per_node;
    if share == 0 {
        return Err(Error::Invalid(format!(
            "a node budget of {node_bytes} bytes cannot be shared by {ranks_per_node} ranks"
        )));
    }
    Ok(share)
}

/// The operation a message belongs to; a receiver expecting another one raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Broadcast(usize),
    AllGather,
    Point(Channel),
}

impl std::fmt::Display for Kind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Broadcast(root) => write!(f, "a broadcast from rank {root}"),
            Self::AllGather => f.write_str("an all-gather"),
            Self::Point(Channel::Tag(tag)) => {
                write!(f, "a point-to-point message with tag {tag}")
            }
            Self::Point(Channel::Fold) => f.write_str("the hand-over of an ordered fold"),
        }
    }
}

struct Message {
    kind: Kind,
    payload: Payload,
}

/// A group of simulated ranks and the resources each one holds.
#[derive(Clone, Debug)]
pub struct InProcess {
    size: usize,
    node_memory_bytes: usize,
    ranks_per_node: usize,
    threads_per_rank: usize,
    device: bool,
}

impl InProcess {
    /// `size` ranks on one simulated node of `node_memory_bytes`, one worker thread each.
    pub fn new(size: usize, node_memory_bytes: usize) -> Result<Self> {
        if size == 0 || size > MAX_RANKS {
            return Err(Error::Invalid(format!(
                "an in-process group holds 1 to {MAX_RANKS} ranks, not {size}"
            )));
        }
        Ok(Self {
            size,
            node_memory_bytes,
            ranks_per_node: size,
            threads_per_rank: 1,
            device: true,
        })
    }

    /// Every rank's context without the accelerator device ([`Context::without_device`]), so that
    /// what a rank holds is the same on every machine.
    pub fn without_device(mut self) -> Self {
        self.device = false;
        self
    }

    /// The ranks that share one node's budget (default: all of them). Each rank's budget is the
    /// node budget divided by it.
    pub fn with_ranks_per_node(mut self, ranks_per_node: usize) -> Result<Self> {
        if ranks_per_node == 0 || ranks_per_node > self.size {
            return Err(Error::Invalid(format!(
                "{ranks_per_node} ranks per node in a group of {}",
                self.size
            )));
        }
        self.ranks_per_node = ranks_per_node;
        Ok(self)
    }

    /// The worker threads of each rank's context (default: one).
    pub fn with_threads_per_rank(mut self, threads: usize) -> Self {
        self.threads_per_rank = threads;
        self
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// The budget of each rank, bytes.
    pub fn rank_memory(&self) -> Result<usize> {
        rank_memory(self.node_memory_bytes, self.ranks_per_node)
    }

    /// Runs `body` on every rank, each on a thread of its own, and returns the results in rank
    /// order. If a rank fails, the call returns the error of the **first** rank that did: its own
    /// error if it returned one, or `Error::Kernel` naming it and its message if it panicked.
    /// Ranks waiting for a rank that failed see that wait fail (with their own errors, not
    /// returned), so the call always returns.
    pub fn run<R: Send>(
        &self,
        body: impl Fn(&InProcessRank) -> Result<R> + Sync,
    ) -> Result<Vec<R>> {
        let share = self.rank_memory()?;
        let contexts = (0..self.size)
            .map(|_| {
                let context = Context::new(Some(self.threads_per_rank), share)?;
                Ok(if self.device {
                    context
                } else {
                    context.without_device()
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut endpoints = self.endpoints(contexts);
        let body = &body;
        // The first rank to fail: recorded before its endpoint ends, so every error of a rank
        // that merely lost it comes after, and the one reported is the root cause.
        let first_failure = AtomicUsize::new(usize::MAX);
        let first_failure = &first_failure;
        let mut outcomes = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.size);
            for endpoint in endpoints.drain(..) {
                let rank = endpoint.rank;
                let spawned = std::thread::Builder::new()
                    .name(format!("mandacaru-rank-{rank}"))
                    .stack_size(RANK_STACK_BYTES)
                    .spawn_scoped(scope, move || {
                        let result = catch_unwind(AssertUnwindSafe(|| body(&endpoint)));
                        if !matches!(result, Ok(Ok(_))) {
                            let _ = first_failure.compare_exchange(
                                usize::MAX,
                                rank,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            );
                        }
                        // The endpoint ends here, before the thread does: peers waiting for this
                        // rank are released whether it returned, failed or panicked.
                        drop(endpoint);
                        result
                    });
                handles.push((rank, spawned));
            }
            handles
                .into_iter()
                .map(|(rank, spawned)| match spawned {
                    Err(error) => Outcome::Failed(format!("rank {rank} could not start: {error}")),
                    Ok(handle) => match handle.join() {
                        Err(_) => Outcome::Failed(format!("rank {rank} ended abnormally")),
                        Ok(Err(payload)) => Outcome::Failed(format!(
                            "rank {rank} panicked: {}",
                            panic_message(payload.as_ref())
                        )),
                        Ok(Ok(result)) => Outcome::Done(result),
                    },
                })
                .collect::<Vec<_>>()
        });
        let culprit = match first_failure.load(Ordering::Acquire) {
            usize::MAX => outcomes
                .iter()
                .position(|outcome| matches!(outcome, Outcome::Failed(_))),
            rank => Some(rank),
        };
        if let Some(rank) = culprit {
            return match outcomes.swap_remove(rank) {
                Outcome::Failed(message) => Err(Error::Kernel(message)),
                Outcome::Done(Err(error)) => Err(error),
                Outcome::Done(Ok(_)) => unreachable!("a rank recorded as failed returned a value"),
            };
        }
        outcomes
            .into_iter()
            .map(|outcome| match outcome {
                Outcome::Done(result) => result,
                Outcome::Failed(_) => unreachable!("failures returned above"),
            })
            .collect()
    }

    /// One endpoint per rank, joined by one channel per ordered pair.
    fn endpoints(&self, contexts: Vec<Context>) -> Vec<InProcessRank> {
        let size = self.size;
        let mut senders: Vec<Vec<Option<Sender<Message>>>> = (0..size)
            .map(|_| (0..size).map(|_| None).collect())
            .collect();
        let mut receivers: Vec<Vec<Option<Receiver<Message>>>> = (0..size)
            .map(|_| (0..size).map(|_| None).collect())
            .collect();
        for source in 0..size {
            for destination in (0..size).filter(|&d| d != source) {
                let (tx, rx) = channel();
                senders[source][destination] = Some(tx);
                receivers[destination][source] = Some(rx);
            }
        }
        contexts
            .into_iter()
            .zip(senders)
            .zip(receivers)
            .enumerate()
            .map(|(rank, ((context, to), from))| InProcessRank {
                rank,
                size,
                context,
                to,
                from,
                traffic: Cell::new(Traffic::default()),
            })
            .collect()
    }
}

enum Outcome<R> {
    Done(Result<R>),
    Failed(String),
}

pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".into())
}

/// One rank of an [`InProcess`] group; the body of [`InProcess::run`] receives it.
pub struct InProcessRank {
    rank: usize,
    size: usize,
    context: Context,
    /// Sending end to each other rank (`None` at this rank's own index).
    to: Vec<Option<Sender<Message>>>,
    /// Receiving end from each other rank.
    from: Vec<Option<Receiver<Message>>>,
    traffic: Cell<Traffic>,
}

impl InProcessRank {
    fn check_peer(&self, peer: usize, what: &str) -> Result<()> {
        if peer >= self.size {
            return Err(Error::Invalid(format!(
                "{what} rank {peer} of a group of {}",
                self.size
            )));
        }
        if peer == self.rank {
            return Err(Error::Invalid(format!(
                "rank {} cannot {what} itself",
                self.rank
            )));
        }
        Ok(())
    }

    /// Copies `data` and hands it to rank `to`. The copy is reserved from this rank's budget
    /// before it is made and released when the call returns, whatever the receiver does: the
    /// peak of a rank does not depend on how the threads are scheduled.
    fn post(&self, to: usize, kind: Kind, data: WireRef<'_>) -> Result<()> {
        let bytes = payload_bytes(data.len(), data.dtype());
        let _copy = self.context.reserve(bytes as usize)?;
        self.to[to]
            .as_ref()
            .expect("a channel joins every ordered pair of distinct ranks")
            .send(Message {
                kind,
                payload: data.to_payload(),
            })
            .map_err(|_| {
                Error::Kernel(format!(
                    "rank {} could not reach rank {to}: it has ended",
                    self.rank
                ))
            })?;
        let mut traffic = self.traffic.get();
        traffic.bytes_sent += bytes;
        traffic.messages_sent += 1;
        self.traffic.set(traffic);
        Ok(())
    }

    /// The next message of rank `from`, counted, with no check of this rank's budget: the caller
    /// has reserved the room for the payload ([`Transport::sendrecv`]).
    fn take_reserved(&self, from: usize, kind: Kind, dtype: Dtype) -> Result<Payload> {
        let message = self.from[from]
            .as_ref()
            .expect("a channel joins every ordered pair of distinct ranks")
            .recv()
            .map_err(|_| {
                Error::Kernel(format!(
                    "rank {} waited for rank {from}, which ended without sending",
                    self.rank
                ))
            })?;
        if message.kind != kind {
            return Err(Error::Invalid(format!(
                "rank {} expected {kind} from rank {from} but received {}: the ranks called \
                 different operations",
                self.rank, message.kind
            )));
        }
        if message.payload.dtype() != dtype {
            return Err(Error::Invalid(format!(
                "rank {} expected {} numbers from rank {from} but received {} numbers: the ranks \
                 called {kind} with different scalars",
                self.rank,
                dtype.name(),
                message.payload.dtype().name()
            )));
        }
        let mut traffic = self.traffic.get();
        traffic.bytes_received += payload_bytes(message.payload.len(), dtype);
        traffic.messages_received += 1;
        self.traffic.set(traffic);
        Ok(message.payload)
    }

    /// The next message of rank `from`, whose payload the receiver's own budget must hold too.
    fn take(&self, from: usize, kind: Kind, dtype: Dtype) -> Result<Payload> {
        let payload = self.take_reserved(from, kind, dtype)?;
        drop(
            self.context
                .reserve(payload_bytes(payload.len(), dtype) as usize)?,
        );
        Ok(payload)
    }
}

impl Transport for InProcessRank {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    fn context(&self) -> &Context {
        &self.context
    }

    fn traffic(&self) -> Traffic {
        self.traffic.get()
    }

    fn broadcast_wire(&self, root: usize, mut data: WireMut<'_>) -> Result<()> {
        if root >= self.size {
            return Err(Error::Invalid(format!(
                "broadcast from rank {root} of a group of {}",
                self.size
            )));
        }
        let kind = Kind::Broadcast(root);
        if self.rank == root {
            for to in (0..self.size).filter(|&to| to != root) {
                self.post(to, kind, data.as_wire())?;
            }
            return Ok(());
        }
        let payload = self.take(root, kind, data.dtype())?;
        if payload.len() != data.len() {
            return Err(Error::Invalid(format!(
                "rank {} receives a broadcast of {} numbers into {}",
                self.rank,
                payload.len(),
                data.len()
            )));
        }
        data.fill_from(&payload)
    }

    fn all_gather_wire(&self, local: WireRef<'_>) -> Result<Vec<Payload>> {
        for to in (0..self.size).filter(|&to| to != self.rank) {
            self.post(to, Kind::AllGather, local)?;
        }
        (0..self.size)
            .map(|from| {
                if from == self.rank {
                    Ok(local.to_payload())
                } else {
                    self.take(from, Kind::AllGather, local.dtype())
                }
            })
            .collect()
    }

    fn send_on(&self, to: usize, channel: Channel, data: WireRef<'_>) -> Result<()> {
        self.check_peer(to, "send to")?;
        self.post(to, Kind::Point(channel), data)
    }

    fn receive_on(&self, from: usize, channel: Channel, dtype: Dtype) -> Result<Payload> {
        self.check_peer(from, "receive from")?;
        self.take(from, Kind::Point(channel), dtype)
    }

    fn sendrecv_on(
        &self,
        to: usize,
        from: usize,
        channel: Channel,
        data: WireRef<'_>,
    ) -> Result<Payload> {
        self.check_peer(to, "send to")?;
        self.check_peer(from, "receive from")?;
        self.post(to, Kind::Point(channel), data)?;
        self.take_reserved(from, Kind::Point(channel), data.dtype())
    }
}
