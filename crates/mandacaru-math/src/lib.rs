//! The numerical foundation of Mandacaru: grids, FFTs, linear algebra, splines, quadrature,
//! the calculation context and its memory budget, geometry, units and the error type. It
//! depends on no physical model and on no Python.

pub mod angular;
pub mod assignment;
pub mod autodiff;
pub mod block_eigen;
pub mod checkpoint;
pub mod constrained;
pub mod context;
pub mod csr;
pub mod davidson;
pub mod derived;
mod device;
pub mod farm;
pub mod fft;
pub mod files;
pub mod gemm;
pub mod geometry;
pub mod grid;
pub mod harmonics;
mod hermitian;
pub mod index;
pub mod isosurface;
pub mod kernels;
pub mod lanczos;
mod lapack;
pub mod lattice;
pub mod linalg;
pub mod localization;
pub mod nufft;
pub mod numpy_rules;
pub mod partial_charges;
pub mod peaks;
pub mod pexsi;
pub mod pivoted_cholesky;
#[doc(hidden)]
pub mod plane;
pub mod progress;
pub mod projection;
pub mod propagator;
pub mod pulay;
pub mod radial;
pub mod random;
pub mod reciprocal;
pub mod rigid;
pub mod roots;
pub mod scan;
pub mod separable;
pub mod sha256;
pub mod smearing;
pub mod sparse;
pub mod special;
pub mod spline;
mod stages;
pub mod storage;
pub mod symmetric_solve;
pub mod symmetry;
pub mod units;
pub mod viewer;
pub mod volumetric;
pub mod wave_sphere;
pub mod wigner_seitz;

pub use grid::SpatialGrid;
/// The complex scalar of every complex array in the crate.
pub use num_complex::Complex64 as C64;

fn invalid(message: impl Into<String>) -> crate::Error {
    crate::Error::Invalid(message.into())
}
pub mod archive;
pub use archive::{SpillBuffer, SpillWriter};

pub use context::{
    default_threads, hardware_threads, share_node_threads, worker_threads, Buffer, Context, Layout,
    Lazy, Level, Reclaim, Reservation,
};
pub use device::TRANSFORM_POINTS;
pub use gemm::{
    raised_tolerance, running_sum, Accumulator, Real, DEVICE_GRAM_FLOPS, DEVICE_PRODUCT_FLOPS,
};
pub use geometry::Geometry;
pub use index::Grid;
/// The float32 accelerator (Metal), whose device the [`Context`] hands to the kernels above.
pub use mandacaru_gpu as gpu;
pub use mandacaru_kernels::bloch::Complex64;
pub use mandacaru_kernels::runtime::WorkerStats;
pub use stages::StageGuard;
pub use units::LengthUnit;

/// Release freed memory pages back to the operating system.
pub fn release_freed_memory() -> bool {
    mandacaru_kernels::heap::release_freed_memory()
}

/// Active native BLAS / LAPACK backend name and resolved shared-library path (empty when using
/// the built-in pure-Rust fallback).
pub fn math_backend_info() -> (String, String) {
    lapack::backend_info()
}

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Invalid(String),
    /// A well-formed request for something the engine does not implement: the caller
    /// raises it, never substitutes another calculation.
    Unsupported(String),
    Overflow,
    Budget {
        requested: usize,
        available: usize,
    },
    Allocation,
    /// A parallel layout whose tasks do not fit in the memory budget; the message names the
    /// largest layout that does.
    LayoutBudget(String),
    Kernel(String),
    /// An external executor ended the run on purpose (for example, its run
    /// budget is exhausted). Not a fault: solvers that can keep their best
    /// point catch it, every other caller propagates it.
    Interrupted(String),
    /// The calculation was cancelled by an interrupt signal (e.g. Ctrl+C / SIGINT).
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message)
            | Self::Unsupported(message)
            | Self::Kernel(message)
            | Self::LayoutBudget(message)
            | Self::Interrupted(message) => {
                f.write_str(message)
            }
            Self::Overflow => f.write_str("array shape or byte count exceeds addressable size"),
            Self::Budget { requested, available } => write!(f, "calculation memory budget exceeded: requested {requested} bytes, {available} available"),
            Self::Allocation => f.write_str("could not allocate calculation buffer"),
            Self::Cancelled => f.write_str("calculation cancelled by interrupt"),
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

pub fn product(values: &[usize]) -> Result<usize> {
    values
        .iter()
        .try_fold(1usize, |n, &v| n.checked_mul(v).ok_or(Error::Overflow))
}

pub fn finite<R: Real>(values: &[R], name: &str) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{name} must contain only finite values"
        )))
    }
}
