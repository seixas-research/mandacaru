//! The float32 accelerator of Mandacaru: a Metal device with its kernels on macOS, page-aligned
//! storage everywhere.
//!
//! Apple GPUs compute in float32 at best, so everything here is float32 (single-precision real and
//! complex numbers). The device is the process's system Metal device ([`Device::system`]); its
//! command queue, shader library and compiled graphs are created once per process. A device
//! result is reproducible run to run on its device; it is not bit-equal to the CPU's.
//!
//! The crate holds every `unsafe` of the device route (contracts in `SAFETY.md`) and depends on no
//! other Mandacaru crate: the memory budget is the caller's (`mandacaru-math` reserves the bytes
//! that the `*_bytes` functions here report before it calls a kernel).
//!
//! Off macOS, or on a machine without a Metal device, [`Device::system`] is `None` and the kernels
//! are not reachable; [`Shared`] stays a plain page-aligned allocation.

mod shared;
mod types;
pub use shared::{Plain, Shared, Source, Target, ALIGNMENT};
pub use types::{
    staging_bytes, GemmJob, GemmOperand, GemmResult, Rotation, RotationF64, MAX_STRINGS,
    OVERLAP_BLOCK,
};

/// A device failure: what the system reported, or why a request cannot run on the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
/// `Result` of a device operation.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::{Device, Fft3Plan, Fft3PlanF64};

#[cfg(target_os = "linux")]
mod cuda;
#[cfg(target_os = "linux")]
pub use cuda::{Device, Fft3Plan, Fft3PlanF64};

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod absent;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub use absent::{Device, Fft3Plan, Fft3PlanF64};
