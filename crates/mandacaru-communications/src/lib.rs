//! Ranks and their communication, below every physics crate.
//!
//! A distributed calculation is a group of **ranks**, each running the same program on its share
//! of the data and talking to the others through a [`Transport`]: broadcast, all-gather,
//! point-to-point messages, a paired exchange and a deterministic reduction. The crate depends on `mandacaru-math`
//! only (its `Context` budget and `Error`), so a molecular, crystal or quantum crate can take a
//! `&dyn Transport` without a dependency on a backend.
//!
//! # What a message carries
//!
//! Numbers travel as the scalar they are, float32 or float64 ([`Wire`], sealed): a float32
//! calculation sends four bytes per number and adds its partial sums in float32, never in a
//! wider scalar. The trait takes the three enums [`WireRef`], [`WireMut`] and [`Payload`] (it
//! must stay object safe); [`TransportExt`] and [`Ranks`] put the type parameter back. A rank
//! that sends one scalar to a rank that expects the other gets an `Error::Invalid` naming both
//! (in process; over MPI the lengths exchanged first carry the scalar).
//!
//! # What every backend guarantees
//!
//! - **Results do not depend on the rank count.** A distributed sum is [`Transport::sum_units`]:
//!   the problem fixes the partial-sum units (see [`units`]), the ranks compute contiguous ranges
//!   of them, the units are gathered raw, and every rank combines all of them in one fixed tree
//!   over the unit indices ([`tree_sum`]). Nothing is summed per rank, so the bits are those of
//!   the serial sum at 1, 2, 3, 4 or 7 ranks, and every rank holds the same bits.
//! - **A sum that is a fixed-order fold keeps its bits.** The fixed tree regroups the additions
//!   of a serial loop, so a calculation whose single-process result must not change uses the
//!   two ordered operations instead: [`Transport::gather_units`] hands every rank all the units
//!   in index order for it to fold itself, and [`Transport::fold_in_rank_order`] passes one
//!   accumulator from rank to rank so that each rank's additions follow the lower ranks', which
//!   is the serial loop's order of floating-point operations at any rank count.
//! - **Every operation is counted.** [`Transport::traffic`] reports the payload bytes and messages
//!   a rank sent and received, by the formulas of [`Traffic`]; they depend on the operations
//!   called and not on the backend, which is what a cluster run is predicted from.
//! - **A rank holds its own budget.** [`Transport::context`] is the rank's `Context`, whose
//!   memory limit is the node's budget divided by the ranks on the node ([`rank_memory`]); a
//!   call reserves the copies it makes from that budget before making them and releases them
//!   when it returns, so a rank's peak does not depend on how the ranks are scheduled.
//! - **A failure is an error, not a hang.** In process, a rank that panics, fails or ends
//!   releases the ranks waiting for it with an error naming it, and a call sequence that
//!   disagrees between ranks raises `Error::Invalid` naming both operations. Over MPI a failing
//!   rank ends the whole group instead (see the `mpi` module documentation, "Failure"); an MPI
//!   collective cannot detect a call sequence that disagrees, so an algorithm is checked on the
//!   in-process backend first.
//! - **Ranks are not lanes.** A rank is a process or a thread of its own with its own `Context`
//!   and pool; the kernels of a rank use the lanes of that context as they do in a single
//!   process, and no region nests another.
//!
//! # The group a calculation sees
//!
//! [`Ranks`] wraps an optional `&dyn Transport` for the crystal and molecular engines: one
//! process is a group of one with nothing to send, so the single-process route and a rank of a
//! larger group run the same code. It adds the contiguous block of a run of units a rank owns,
//! the memory of a payload held from the rank's context, the decisions every rank takes alike
//! (all-of, same, smallest, largest, repeat), and the ordered gather and fold that keep the bits
//! of a serial loop. What a unit is stays with the caller.
//!
//! # Backends
//!
//! [`InProcess`] simulates the ranks as threads of one process. It is always built and is what
//! the tests use: a distributed algorithm and its rank-count independence are checked in a fast
//! test, on any machine. It needs nothing beyond the standard library.
//!
//! `Mpi` and `MpiRank` (Cargo feature `mpi`) are the ranks of one `mpiexec` launch, one per
//! process. The feature is off by default and the wheel build never enables it, so the Python
//! extension links no MPI library; it adds no crate dependency, only a system Open MPI (4 or 5)
//! found through its `mpicc`. The `mpi` module documents the launch, the failure contract
//! and the calls used; the contract of every `unsafe` block is in
//! `crates/mandacaru-kernels/SAFETY.md`, "The MPI backend".
//!
//! # The MPI backend as built
//!
//! It implements the same trait over a hand-written binding of fifteen calls of Open MPI 4 and
//! 5; nothing above this crate changes. The build compiles and runs a probe against the
//! library's `mpi.h` and refuses any other library (MPICH, Intel MPI and their derivatives) or
//! major version, by name; see `build.rs`.
//!
//! - **The fixed-order reduction.** It maps onto MPI as `MPI_Allgatherv` of the units, followed
//!   by [`tree_sum`] on every rank: [`Transport::sum_units`] is a provided method built on
//!   `all_gather`, so a backend gets the same order by implementing `all_gather` alone. An
//!   `MPI_Allreduce` (or `MPI_Reduce`) is never used for a floating-point sum: the library
//!   chooses the order of its additions from the rank count and the algorithm, so the bits would
//!   change with the launch. Integer and logical reductions, whose result does not depend on the
//!   order, may use it.
//! - **A paired exchange** is one `MPI_Sendrecv` ([`Transport::sendrecv`], the method every
//!   caller uses, which knows the reply length), never a blocking send followed by a receive,
//!   which two ranks sending large messages at each other would deadlock on. The bare
//!   `sendrecv_on` does not know the length and exchanges it first (two `MPI_Sendrecv`).
//! - **Point-to-point** is `MPI_Send` (it may wait for the receiver of a large message) and a
//!   probed `MPI_Recv`; the caller's `u32` tag is folded into the tags every library guarantees
//!   (checked against `MPI_TAG_UB` when the group starts), so a receiver that is sent another
//!   tag raises instead of waiting.
//! - **Counts.** The backend keeps the logical [`Traffic`] counters of this crate (payload bytes
//!   handed to each other rank), not what the network moved, so a measured and a predicted volume
//!   compare.
//! - **Budget.** `rank_memory` is taken with the ranks per node the library reports
//!   (`MPI_Comm_split_type` by shared memory), never assumed, and an operation asks the budget for
//!   the room the in-process backend asks for, so a rank is refused at the same size on both.
//! - **One group per process.** An MPI process is one rank; `Mpi::run` runs once per process,
//!   and a program started with no launcher is a group of one.
//! - **Abort contract.** In-process, a rank that fails inside a collective drops its endpoint,
//!   and that releases every peer waiting for it with an error naming the rank (a refused
//!   `reserve` in the middle of an exchange, a failed allocation between two collectives). An
//!   MPI group has no such release: the peers would wait forever for a message that never
//!   comes. So a rank's error inside an operation aborts the whole group (`MPI_Abort`), never
//!   returns from that rank alone; an error a rank can foresee before it enters the collective
//!   (the room for what its peers send) is agreed on by all ranks first ([`Ranks::together`]),
//!   so the group refuses together and no abort is needed.

pub mod grid;
mod in_process;
#[cfg(feature = "mpi")]
pub mod mpi;
mod ranks;
mod transport;
pub mod units;
mod wire;

pub use grid::{PoleGrid, SubTransport};
pub use in_process::{rank_memory, InProcess, InProcessRank, MAX_RANKS};
#[cfg(feature = "mpi")]
pub use mpi::{Mpi, MpiRank};
pub use ranks::{Exchanged, Ranks};
pub use transport::{Channel, Received, Traffic, Transport, TransportExt};
pub use units::{tree_sum, unit_range};
pub use wire::{Dtype, Payload, Wire, WireMut, WireRef};

#[cfg(test)]
mod tests;
