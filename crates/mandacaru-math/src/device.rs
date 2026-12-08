//! The device routes of the float32 transforms: a transform or a Poisson solve of enough points
//! runs on the context's device (Metal on Apple silicon), in float32 like the host's; the products
//! have their route in [`crate::gemm`].
//!
//! A route is a function of the shape: at least [`TRANSFORM_POINTS`] points, an extent the device
//! can transform, and a context with a device. Never the thread count, the lane or the free
//! memory. The device's staging copies are reserved in the context's budget for the call (a
//! budget that cannot hold them is an error of the call, as for any other allocation).
use crate::{Context, Error, Real, Result};
use mandacaru_gpu::{Source, Target};
use num_complex::Complex;
use num_complex::Complex32;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The device kernels a calculation can use.
#[derive(Clone, Copy)]
pub enum Kernel {
    Product,
    Transform,
    Solve,
    Rotation,
    Overlap,
}

/// How many times each device kernel ran in a calculation, for the run log.
#[derive(Debug, Default)]
pub struct DeviceUse {
    counts: [AtomicUsize; 5],
}
impl DeviceUse {
    /// Counts one run of `kernel`.
    pub fn note(&self, kernel: Kernel) {
        self.counts[kernel as usize].fetch_add(1, Ordering::Relaxed);
    }
    /// The runs of each kernel: products, transforms, Poisson solves, rotations, overlaps.
    pub fn counts(&self) -> [usize; 5] {
        std::array::from_fn(|i| self.counts[i].load(Ordering::Relaxed))
    }
}

/// Points of a float32 transform from which it runs on the device (`32^3`): the floor under
/// which the fixed cost of a launch is the whole transform. The measured host and device times at
/// and above it are in `dev_plan/LOG/PARALLEL_LOG.md`, PX-8.7.
pub const TRANSFORM_POINTS: usize = 32 * 32 * 32;

/// The precisions with no device (float64: the device computes in float32 at best) transform on
/// the host.
pub(crate) fn no_transform<T: Real>(
    _ctx: &Context,
    _shape: [usize; 3],
    _values: &mut [Complex<T>],
    _inverse: bool,
) -> Result<bool> {
    Ok(false)
}

/// See [`no_transform`].
pub(crate) fn no_solve<T: Real>(
    _ctx: &Context,
    _shape: [usize; 3],
    _workspace: &mut [Complex<T>],
    _kernel: &[Complex<T>],
) -> Result<bool> {
    Ok(false)
}

/// The plan of `shape` when the shape rule sends a transform of `len` numbers to the device.
fn plan(
    ctx: &Context,
    shape: [usize; 3],
    len: usize,
) -> Result<
    Option<(
        &'static mandacaru_gpu::Device,
        std::sync::Arc<mandacaru_gpu::Fft3Plan>,
    )>,
> {
    let Some(device) = ctx.device() else {
        return Ok(None);
    };
    let points = shape.iter().fold(1usize, |p, &n| p.saturating_mul(n));
    if points < TRANSFORM_POINTS || len != points {
        return Ok(None);
    }
    let plan = device
        .fft3_plan(shape)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    Ok(plan.map(|plan| (device, plan)))
}

/// The float32 transform on the device (see [`no_transform`] for the host's).
pub(crate) fn float32_transform(
    ctx: &Context,
    shape: [usize; 3],
    values: &mut [Complex32],
    inverse: bool,
) -> Result<bool> {
    let Some((device, plan)) = plan(ctx, shape, values.len())? else {
        return Ok(false);
    };
    // The input copy and the output of the graph, each a staging buffer of its class.
    let _staging = ctx.reserve(
        mandacaru_gpu::staging_bytes(values.len().saturating_mul(8)).saturating_mul(2),
    )?;
    device
        .fft3(&plan, Target::Host(values), inverse)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    ctx.note_device(Kernel::Transform);
    Ok(true)
}

/// The float32 fused solve on the device (see [`no_solve`] for the host's).
pub(crate) fn float32_solve(
    ctx: &Context,
    shape: [usize; 3],
    workspace: &mut [Complex32],
    kernel: &[Complex32],
) -> Result<bool> {
    if kernel.len() != workspace.len() {
        return Ok(false);
    }
    let Some((device, plan)) = plan(ctx, shape, workspace.len())? else {
        return Ok(false);
    };
    // The input copy, the output and the kernel copy, each a staging buffer of its class.
    let _staging = ctx.reserve(
        mandacaru_gpu::staging_bytes(workspace.len().saturating_mul(8)).saturating_mul(3),
    )?;
    device
        .poisson(&plan, Target::Host(workspace), Source::Host(kernel))
        .map_err(|e| Error::Kernel(e.to_string()))?;
    ctx.note_device(Kernel::Solve);
    Ok(true)
}
