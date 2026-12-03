//! Ranks and their communication, below every physics crate.
//!
//! A distributed calculation is a group of **ranks**, each running the same program on its share
//! of the data and talking to the others through a [`Transport`]: broadcast, all-gather,
//! point-to-point messages and a deterministic reduction. The crate depends on `mandacaru-math`
//! only (its `Context` budget and `Error`), so a molecular, crystal or quantum crate can take a
//! `&dyn Transport` without a dependency on a backend.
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
//! - **A failure is an error, not a hang.** A rank that panics, fails or ends releases the ranks
//!   waiting for it with an error naming it; a call sequence that disagrees between ranks raises
//!   `Error::Invalid` naming both operations.
//! - **Ranks are not lanes.** A rank is a process or a thread of its own with its own `Context`
//!   and pool; the kernels of a rank use the lanes of that context as they do in a single
//!   process, and no region nests another.
//!
//! # Backends
//!
//! [`InProcess`] simulates the ranks as threads of one process. It is always built and is what
//! the tests use: a distributed algorithm and its rank-count independence are checked in a fast
//! test, on any machine. It needs nothing beyond the standard library.
//!
//! # Design note: the MPI backend (not built yet)
//!
//! A backend over an MPI library implements the same trait; nothing above this crate changes.
//!
//! - **Feature.** A Cargo feature of this crate (named `mpi`), off by default and never enabled
//!   by the wheel build, so the Python extension keeps linking no MPI library. The feature is the
//!   only place a new dependency and a system MPI install are required.
//! - **Binding.** The candidates are the `mpi` crate (rsmpi) and a hand-written binding of the
//!   few calls used (`MPI_Send`, `MPI_Recv`, `MPI_Bcast`, `MPI_Allgatherv`, `MPI_Comm_rank`,
//!   `MPI_Comm_size`) over a thin `-sys` layer. The choice is made by evidence when the backend
//!   is built: what builds on the cluster's compilers, the build-time needs (a C compiler,
//!   `libclang`, the MPI wrapper) and the size of the surface actually needed.
//! - **The fixed-order reduction.** It maps onto MPI as `MPI_Allgatherv` of the units, followed
//!   by [`tree_sum`] on every rank: [`Transport::sum_units`] is a provided method built on
//!   `all_gather`, so a backend gets the same order by implementing `all_gather` alone. An
//!   `MPI_Allreduce` (or `MPI_Reduce`) is never used for a floating-point sum: the library
//!   chooses the order of its additions from the rank count and the algorithm, so the bits would
//!   change with the launch. Integer and logical reductions, whose result does not depend on the
//!   order, may use it.
//! - **Counts.** The backend keeps the logical [`Traffic`] counters of this crate (payload bytes
//!   handed to each other rank), not what the network moved, so a measured and a predicted volume
//!   compare.
//! - **Budget.** `rank_memory` is taken with the ranks per node the launcher reports
//!   (`MPI_Comm_split_type` by shared memory), never assumed.
//! - **`unsafe`.** The calls cross a foreign boundary: the contract belongs in
//!   `crates/mandacaru-kernels/SAFETY.md` before the feature is merged. It states that a buffer
//!   passed to a call is a live slice of the counted length for the whole call; that the library
//!   is initialized once, before the first rank handle, and finalized after the last; that a
//!   handle is used by one thread (the library is requested at its funneled thread level, and
//!   the lanes of a rank never call it); and that a library error code becomes an
//!   `mandacaru_math::Error`, never a panic across the boundary.

mod in_process;
mod transport;
pub mod units;

pub use in_process::{rank_memory, InProcess, InProcessRank, MAX_RANKS};
pub use transport::{Channel, Traffic, Transport};
pub use units::{tree_sum, unit_range};

#[cfg(test)]
mod tests;
