//! The MPI backend: the ranks of a group are the processes of one `mpiexec` launch.
//!
//! Behind the off-by-default Cargo feature `mpi`, never enabled by the wheel build. The binding
//! is hand written over Open MPI 4 and 5, whose handles are pointers (`ffi.rs`); `build.rs`
//! compiles and runs a C probe against the library's own `mpi.h` and refuses, by name, any other
//! library (MPICH, Intel MPI and their derivatives), any other Open MPI major, a wrapper that is
//! missing, and a library whose ABI differs from what the binding declares. The backend adds no
//! crate dependency, so the lock file gains no package.
//!
//! # One process, one rank
//!
//! [`Mpi::run`] initializes the library (at the funneled thread level), hands the body this
//! process's [`MpiRank`], and finalizes the library when the body has returned. It can run once
//! per process: the library cannot be initialized again after it is finalized, so a second call
//! returns an error. An MPI process holds **one** rank; threads and lanes run inside it. They
//! are the lanes of the rank's own [`mandacaru_math::Context`], which is built here from the
//! rank's budget (the node's budget divided by the ranks the library reports on the node) and
//! `threads_per_rank` workers. The rank handle is neither `Send` nor `Sync`: the library is
//! called only by the thread that runs the body, inside or outside
//! [`mandacaru_math::Context::run`] of the rank's context (that lock serializes calculations on
//! one context, and an MPI process has exactly one), never by a lane of a parallel region.
//!
//! The in-process backend is not a second kind of rank of the same group: its simulated ranks
//! are threads with groups of their own. A body may run an in-process group beside its MPI
//! rank, as long as it does not call the MPI rank meanwhile (the parity program does exactly
//! that on rank 0, to compute the references the launch is compared with, while the other ranks
//! wait in a collective). The two groups share nothing.
//!
//! # A launch without a launcher
//!
//! A program started directly, with no `mpiexec`, is one process: Open MPI starts it as a
//! singleton, and the group is a group of one (rank 0 of size 1), which every operation serves
//! with nothing to send. The parity program was run so (`LOG/PARALLEL_LOG.md`); it is a
//! behavior of the library, not something this crate adds or checks.
//!
//! # Failure
//!
//! A peer waiting inside an MPI collective is not released when another rank fails: it would
//! wait for a message that never comes. So the backend never lets a rank fail alone. An error
//! inside an operation of the transport, a body that returns an error and a body that panics
//! each print the error and call `MPI_Abort`, which ends the whole job with a nonzero status.
//! The library's own error handler stays the default (fatal), so a library error ends the job
//! too; the return codes are checked all the same. The library is never finalized on a failure
//! (a finalize would wait for the ranks that are not there).
//!
//! What the in-process backend checks and this one does not: that every rank called the same
//! operation with consistent arguments. MPI collectives cannot tell (a mismatch is a hang or
//! garbage), so a distributed algorithm is checked against the in-process backend, where the
//! mismatch raises. Point-to-point messages are checked by tag (see `wire_tag`) and by length.
//!
//! # Memory
//!
//! The all-gather and the point-to-point operations ask the rank's budget for the same room as
//! the in-process backend (the largest message of an all-gather, the payload of a receive, the
//! reply of a paired exchange), so a rank is refused at the same size on both. What an MPI
//! backend holds beyond that (the staging buffer of the gather, the sum of the parts once) is
//! the caller's to reserve with the gathered result, as the reductions do.

mod ffi;
mod rank;

#[cfg(test)]
pub(crate) use rank::wire_tag;
pub use rank::MpiRank;

use crate::in_process::panic_message;
use mandacaru_math::{Error, Result};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether this process has started its one MPI group.
static STARTED: AtomicBool = AtomicBool::new(false);

/// The resources of the rank a launch gives this process.
#[derive(Clone, Debug)]
pub struct Mpi {
    node_memory_bytes: usize,
    /// `None`: the automatic count, each rank's share of the hardware threads of its node.
    threads_per_rank: Option<usize>,
}

impl Mpi {
    /// A launch whose nodes each have `node_memory_bytes` for their ranks, one worker thread per
    /// rank.
    pub fn new(node_memory_bytes: usize) -> Self {
        Self {
            node_memory_bytes,
            threads_per_rank: Some(1),
        }
    }

    /// The worker threads of the rank's context (default: one).
    pub fn with_threads_per_rank(mut self, threads: usize) -> Self {
        self.threads_per_rank = Some(threads);
        self
    }

    /// The worker threads of the rank's context are the automatic count of a calculation
    /// (`MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then the hardware threads of the node
    /// divided by the ranks the library reports on it, at least one).
    pub fn with_automatic_threads(mut self) -> Self {
        self.threads_per_rank = None;
        self
    }

    /// Initializes the library and returns this process's rank, for a process that outlives any
    /// one body (an extension module of an interpreter): the caller keeps the handle on the
    /// thread that started it, calls the library from that thread only (the library is
    /// initialized at the funneled level), and ends the group with [`MpiRank::finish`] when it
    /// has no more work, on every rank. [`Mpi::run`] is this and the finish around a body. It can
    /// be called once per process; the second call returns an error without touching the library.
    pub fn start(&self) -> Result<MpiRank> {
        if STARTED.swap(true, Ordering::SeqCst) {
            return Err(Error::Invalid(
                "this process has started its MPI group already: the library is initialized and \
                 finalized once per process"
                    .into(),
            ));
        }
        MpiRank::start(self.node_memory_bytes, self.threads_per_rank)
    }

    /// Runs `body` as this process's rank of the launch and returns what it returns. The budget
    /// of the rank is the node's divided by the ranks on the node, taken from the library.
    ///
    /// An error or a panic of `body` ends the whole group (`MPI_Abort`) instead of returning:
    /// the peers may be waiting for this rank. The call returns an error only before the group
    /// exists (the process started one already, or the library did not initialize).
    pub fn run<R>(&self, body: impl FnOnce(&MpiRank) -> Result<R>) -> Result<R> {
        let rank = self.start()?;
        // `body` runs inside the group, so a failure of it is the end of the group.
        match catch_unwind(AssertUnwindSafe(|| body(&rank))) {
            Ok(Ok(value)) => rank.finish().map(|()| value),
            Ok(Err(error)) => rank.abort(&format!("{error}")),
            Err(payload) => rank.abort(&format!("panicked: {}", panic_message(payload.as_ref()))),
        }
    }
}
