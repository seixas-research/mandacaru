//! Tests of the transport layer, one file per topic, run on the in-process backend.

mod budget;
mod counters;
mod exchange;
mod failure;
#[cfg(feature = "mpi")]
mod mpi_tags;
mod ordered;
mod ranks;
mod reduction;
mod scalar;

use crate::InProcess;

/// Memory of the simulated node: far above what any test moves.
pub(crate) const NODE_BYTES: usize = 1 << 30;

pub(crate) fn group(ranks: usize) -> InProcess {
    InProcess::new(ranks, NODE_BYTES).expect("a group of this size")
}
