//! The device routes of the transforms, Poisson solves and Gram tiles: enough points run on the
//! context's device (CUDA on Linux, in float32 and in float64; Metal on Apple silicon, in float32
//! only), in the precision of the host's; the products have their route in [`crate::gemm`].
//!
//! A route is a function of the shape: at least [`TRANSFORM_POINTS`] points, an extent the device
//! can transform, and a context with a device. Never the thread count, the lane or the free
//! memory.
//!
//! The device keeps no memory between calls, and every byte it holds during one is charged to the
//! context's budget while the call runs (a budget that cannot hold them leaves the call to the
//! host, which runs the same calculation and counts it as work the device could not take): the
//! staging buffers a call makes, reserved at their
//! [`mandacaru_gpu::staging_bytes`] before the call and released when it returns, and the
//! page-aligned arrays of a solver ([`crate::plane`]), reserved for as long as the solver holds
//! them. A solve whose workspace and kernel are page-aligned stages only its output.
use crate::plane::{Pages, Plane};
use crate::{Context, Error, Real, Result};
use mandacaru_gpu::{Shared, Target};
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

/// Where the float32 kernels of a calculation ran, for the run log: how many times each device
/// kernel ran, and how many times the same kernel ran on the host although the context has a
/// device: below the kernel's break-even (the host does it faster), or above it with a shape or a
/// budget the device could not take (a fallback that remains). The one owner of the counts is the
/// `device` line of `[PERFORMANCE]`.
#[derive(Debug, Default)]
pub struct DeviceUse {
    counts: [AtomicUsize; 5],
    host: [AtomicUsize; 5],
    refused: [AtomicUsize; 5],
}
impl DeviceUse {
    /// Counts one run of `kernel` on the device.
    pub fn note(&self, kernel: Kernel) {
        self.counts[kernel as usize].fetch_add(1, Ordering::Relaxed);
    }
    /// Counts one run of `kernel` on the host in a context that has a device.
    pub fn note_host(&self, kernel: Kernel) {
        self.host[kernel as usize].fetch_add(1, Ordering::Relaxed);
    }
    /// Counts one run of `kernel` on the host that the device could not take although it was
    /// above the break-even (a shape the kernel does not handle, a budget that cannot hold the
    /// staging, a failed submission).
    pub fn note_refused(&self, kernel: Kernel) {
        self.refused[kernel as usize].fetch_add(1, Ordering::Relaxed);
    }
    /// The runs of each kernel on the device: products, transforms, Poisson solves, rotations,
    /// overlaps.
    pub fn counts(&self) -> [usize; 5] {
        std::array::from_fn(|i| self.counts[i].load(Ordering::Relaxed))
    }
    /// The runs of each kernel on the host below the break-even, in the order of
    /// [`DeviceUse::counts`].
    pub fn host_counts(&self) -> [usize; 5] {
        std::array::from_fn(|i| self.host[i].load(Ordering::Relaxed))
    }
    /// The runs of each kernel on the host that the device could not take above the break-even,
    /// in the order of [`DeviceUse::counts`].
    pub fn refused_counts(&self) -> [usize; 5] {
        std::array::from_fn(|i| self.refused[i].load(Ordering::Relaxed))
    }
}

/// Points of a 3D transform from which it runs on the device.
///
/// - **Linux (CUDA):** `128^3` (2,097,152 points). Grids smaller than `128^3` run on CPU;
///   grids of `128^3` points or more run on CUDA by default when a GPU is available.
/// - **macOS (Metal, unified memory):** `64^3` (262,144 points).
#[cfg(target_os = "linux")]
pub const TRANSFORM_POINTS: usize = 128 * 128 * 128;
#[cfg(not(target_os = "linux"))]
pub const TRANSFORM_POINTS: usize = 64 * 64 * 64;

/// Float64 Gram tile on CUDA when the device supports float64 (`cublasDgemm_v2`).
pub(crate) fn float64_gram_tile(
    ctx: &Context,
    planes: [&[f64]; 2],
    count: usize,
    n: usize,
    real: &mut [f64],
    imag: &mut [f64],
) -> Result<bool> {
    let Some(device) = ctx.device() else {
        return Ok(false);
    };
    if !device.supports_f64() {
        return Ok(false);
    }
    if count == 0 || n == 0 {
        return Ok(false);
    }
    if count.saturating_mul(n).saturating_mul(n).saturating_mul(8) < crate::gemm::DEVICE_GRAM_FLOPS
    {
        return Ok(false);
    }
    // Two planes and one result staged, and the four host results held until all have run.
    let staged = mandacaru_gpu::staging_bytes(crate::product(&[count, n, 8])?)
        .saturating_mul(2)
        .saturating_add(mandacaru_gpu::staging_bytes(crate::product(&[n, n, 8])?))
        .saturating_add(crate::product(&[n, n, 4, 8])?);
    let Ok(_held) = ctx.reserve(staged) else {
        ctx.note_host_or_refused(Kernel::Product, false);
        return Ok(false);
    };
    let ops = [
        (planes[0], planes[0]),
        (planes[1], planes[1]),
        (planes[0], planes[1]),
        (planes[1], planes[0]),
    ];
    // `real` and `imag` are written only after all four products have run: a failure part way
    // leaves them as they were, and the host forms the whole tile.
    let mut products = [(); 4].map(|_| vec![0.0f64; n * n]);
    for ((left, right), out) in ops.into_iter().zip(&mut products) {
        if device
            .gemm_f64(
                true, n, n, count, 1.0, left, count, right, count, 0.0, out, n,
            )
            .is_err()
        {
            ctx.note_host_or_refused(Kernel::Product, false);
            return Ok(false);
        }
    }
    for (index, product) in products.iter().enumerate() {
        ctx.note_device(Kernel::Product);
        let dst = if index < 2 { &mut *real } else { &mut *imag };
        let sign = if index == 3 { -1.0f64 } else { 1.0 };
        for (d, &t) in dst.iter_mut().zip(product) {
            *d += sign * t;
        }
    }
    Ok(true)
}

/// Float64 3D FFT on CUDA when `points >= TRANSFORM_POINTS` (`128^3`).
pub(crate) fn float64_transform(
    ctx: &Context,
    shape: [usize; 3],
    values: &mut [Complex<f64>],
    inverse: bool,
) -> Result<bool> {
    let Some(device) = ctx.device() else {
        return Ok(false);
    };
    if !device.supports_f64() {
        return Ok(false);
    }
    let points = shape.iter().fold(1usize, |p, &n| p.saturating_mul(n));
    if points < TRANSFORM_POINTS || values.len() != points {
        ctx.note_host_or_refused(Kernel::Transform, values.len() < TRANSFORM_POINTS);
        return Ok(false);
    }
    let Ok(Some(plan)) = device.fft3_plan_f64(shape) else {
        ctx.note_host_or_refused(Kernel::Transform, false);
        return Ok(false);
    };
    let Ok(_staging) = ctx.reserve(mandacaru_gpu::staging_bytes(
        values.len().saturating_mul(16),
    )) else {
        ctx.note_host_or_refused(Kernel::Transform, false);
        return Ok(false);
    };
    if device.fft3_f64(&plan, values, inverse).is_err() {
        ctx.note_host_or_refused(Kernel::Transform, false);
        return Ok(false);
    }
    ctx.note_device(Kernel::Transform);
    Ok(true)
}

/// Float64 fused Poisson solve on CUDA when `points >= TRANSFORM_POINTS` (`128^3`).
pub(crate) fn float64_solve(
    ctx: &Context,
    shape: [usize; 3],
    workspace: &mut Plane<f64>,
    kernel: &Plane<f64>,
) -> Result<bool> {
    let Some(device) = ctx.device() else {
        return Ok(false);
    };
    if !device.supports_f64() {
        return Ok(false);
    }
    let len = workspace.as_slice().len();
    if kernel.as_slice().len() != len {
        return Ok(false);
    }
    let points = shape.iter().fold(1usize, |p, &n| p.saturating_mul(n));
    if points < TRANSFORM_POINTS || len != points {
        ctx.note_host_or_refused(Kernel::Solve, len < TRANSFORM_POINTS);
        return Ok(false);
    }
    let Ok(Some(plan)) = device.fft3_plan_f64(shape) else {
        ctx.note_host_or_refused(Kernel::Solve, false);
        return Ok(false);
    };
    let Ok(_staging) =
        ctx.reserve(mandacaru_gpu::staging_bytes(len.saturating_mul(16)).saturating_mul(2))
    else {
        ctx.note_host_or_refused(Kernel::Solve, false);
        return Ok(false);
    };
    if device
        .poisson_f64(&plan, workspace.as_mut_slice(), kernel.as_slice())
        .is_err()
    {
        ctx.note_host_or_refused(Kernel::Solve, false);
        return Ok(false);
    }
    ctx.note_device(Kernel::Solve);
    Ok(true)
}

/// The precisions with no device (float64: the device computes in float32 at best) form the
/// products of a Gram tile on the host, one by one.
#[allow(dead_code)]
pub(crate) fn no_gram_tile<T: Real>(
    _ctx: &Context,
    _planes: [&[T]; 2],
    _count: usize,
    _n: usize,
    _real: &mut [T],
    _imag: &mut [T],
) -> Result<bool> {
    Ok(false)
}

/// The four real products of a float32 Gram tile (`Re = Ar^T Ar + Ai^T Ai`, `Im = Ar^T Ai - Ai^T
/// Ar`, the planes `count x n` column-major with leading dimension `count`) in one device
/// submission instead of four, when the four are above the submission's break-even
/// ([`crate::gemm::DEVICE_GRAM_FLOPS`], lower than four single products' floor); whether it ran. A tile below it is left to the
/// products of [`crate::gemm::multiply_in`], which count their own host route; a tile the device
/// cannot take (a budget that cannot hold its staging, a layout the shaders refuse, a failed
/// submission) is left to them too, counted as work the device could not take.
///
/// The four products go to four separate result matrices (a device job stages its own result, so
/// two jobs cannot accumulate in one) and the host adds them in the order the single-product
/// route accumulates them, so the sum differs from that route's by float32 rounding only; the
/// float64 Gram is not touched.
pub(crate) fn float32_gram_tile(
    ctx: &Context,
    planes: [&[f32]; 2],
    count: usize,
    n: usize,
    real: &mut [f32],
    imag: &mut [f32],
) -> Result<bool> {
    // `real` and `imag` are written only after the four products have run.
    match gram_tile_on_device(ctx, planes, count, n, real, imag) {
        Ok(ran) => Ok(ran),
        Err(_) => {
            ctx.note_host_or_refused(Kernel::Product, false);
            Ok(false)
        }
    }
}

fn gram_tile_on_device(
    ctx: &Context,
    planes: [&[f32]; 2],
    count: usize,
    n: usize,
    real: &mut [f32],
    imag: &mut [f32],
) -> Result<bool> {
    use mandacaru_gpu::{GemmJob, GemmOperand, GemmResult, Source, Target};
    let Some(device) = ctx.device() else {
        return Ok(false);
    };
    if count.saturating_mul(n).saturating_mul(n).saturating_mul(8) < crate::gemm::DEVICE_GRAM_FLOPS
    {
        return Ok(false);
    }
    let (leading_in, leading_out) = (count.next_multiple_of(4), n.next_multiple_of(4));
    let held = crate::product(&[leading_in, n, 4])?
        .saturating_mul(2)
        .saturating_add(crate::product(&[leading_out, n, 4])?.saturating_mul(4));
    let staged = mandacaru_gpu::staging_bytes(crate::product(&[leading_in, n, 4])?)
        .saturating_mul(8)
        .saturating_add(
            mandacaru_gpu::staging_bytes(crate::product(&[leading_out, n, 4])?).saturating_mul(4),
        );
    let _held = ctx.reserve(held.saturating_add(staged))?;
    let pad = |plane: &[f32]| -> Vec<f32> {
        let mut out = vec![0f32; leading_in * n];
        for j in 0..n {
            out[j * leading_in..j * leading_in + count]
                .copy_from_slice(&plane[j * count..j * count + count]);
        }
        out
    };
    let (re, im) = (pad(planes[0]), pad(planes[1]));
    let mut products = vec![vec![0f32; leading_out * n]; 4];
    let operands = [(&re, &re), (&im, &im), (&re, &im), (&im, &re)];
    let mut jobs: Vec<GemmJob<'_>> = operands
        .iter()
        .zip(products.iter_mut())
        .map(|((left, right), out)| GemmJob {
            a: GemmOperand {
                source: Source::Host(left.as_slice()),
                rows: count,
                columns: n,
                leading: leading_in,
            },
            transpose_a: true,
            b: GemmOperand {
                source: Source::Host(right.as_slice()),
                rows: count,
                columns: n,
                leading: leading_in,
            },
            c: GemmResult {
                target: Target::Host(out.as_mut_slice()),
                rows: n,
                columns: n,
                leading: leading_out,
            },
            alpha: 1.,
            beta: 0.,
        })
        .collect();
    if jobs.iter().any(|job| !device.supports_gemm(job)) {
        return Err(Error::Kernel(
            "the device cannot take the products of a float32 Gram tile".into(),
        ));
    }
    device
        .gemm_f32(&mut jobs)
        .map_err(|e| Error::Kernel(e.to_string()))?;
    drop(jobs);
    for _ in 0..4 {
        ctx.note_device(Kernel::Product);
    }
    for j in 0..n {
        for i in 0..n {
            let at = i + leading_out * j;
            real[i + n * j] += products[0][at];
            real[i + n * j] += products[1][at];
            imag[i + n * j] += products[2][at];
            imag[i + n * j] -= products[3][at];
        }
    }
    Ok(true)
}

/// The precisions with no device (float64: the device computes in float32 at best) transform on
/// the host.
#[allow(dead_code)]
pub(crate) fn no_transform<T: Real>(
    _ctx: &Context,
    _shape: [usize; 3],
    _values: &mut [Complex<T>],
    _inverse: bool,
) -> Result<bool> {
    Ok(false)
}

/// See [`no_transform`].
#[allow(dead_code)]
pub(crate) fn no_solve<T: Real>(
    _ctx: &Context,
    _shape: [usize; 3],
    _workspace: &mut Plane<T>,
    _kernel: &Plane<T>,
) -> Result<bool> {
    Ok(false)
}

/// The precisions with no device make no page-aligned array.
pub(crate) fn no_pages<T: Real>(_ctx: &Context, _shape: [usize; 3]) -> Result<Option<Pages<T>>> {
    Ok(None)
}

/// See [`no_pages`].
pub(crate) fn no_pages_bytes(_ctx: &Context, _shape: [usize; 3]) -> Option<usize> {
    None
}

/// See [`no_pages`]: no page-aligned array exists to view.
pub(crate) fn no_view<T: Real>(_shared: &Shared<Complex32>) -> Option<&[Complex<T>]> {
    None
}

/// See [`no_view`].
pub(crate) fn no_view_mut<T: Real>(_shared: &mut Shared<Complex32>) -> Option<&mut [Complex<T>]> {
    None
}

/// Whether an array of the points of `shape` is page-aligned for the device: the context has a
/// device and the shape rule sends a transform of this extent to it.
fn paged(ctx: &Context, shape: [usize; 3]) -> Option<usize> {
    ctx.device()?;
    let points = shape.iter().try_fold(1usize, |p, &n| p.checked_mul(n))?;
    (points >= TRANSFORM_POINTS).then_some(points)
}

/// The float32 array of `shape` in pages for the device (see [`no_pages`]).
pub(crate) fn float32_pages(ctx: &Context, shape: [usize; 3]) -> Result<Option<Pages<f32>>> {
    paged(ctx, shape)
        .map(|points| Pages::allocate(ctx, points))
        .transpose()
}

/// The bytes [`float32_pages`] reserves.
pub(crate) fn float32_pages_bytes(ctx: &Context, shape: [usize; 3]) -> Option<usize> {
    paged(ctx, shape).and_then(Shared::<Complex32>::capacity_for)
}

/// The numbers of a float32 page-aligned array.
pub(crate) fn float32_view(shared: &Shared<Complex32>) -> Option<&[Complex32]> {
    Some(shared.as_slice())
}

/// See [`float32_view`].
pub(crate) fn float32_view_mut(shared: &mut Shared<Complex32>) -> Option<&mut [Complex32]> {
    Some(shared.as_mut_slice())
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
    // A transform the device cannot take (a budget that cannot hold its staging, a failed
    // submission) is the host's, counted; `values` is written only when the device has finished.
    match transform_on_device(ctx, shape, values, inverse) {
        Ok(ran) => Ok(ran),
        Err(_) => {
            ctx.note_host_or_refused(Kernel::Transform, false);
            Ok(false)
        }
    }
}

fn transform_on_device(
    ctx: &Context,
    shape: [usize; 3],
    values: &mut [Complex32],
    inverse: bool,
) -> Result<bool> {
    let Some((device, plan)) = plan(ctx, shape, values.len())? else {
        if ctx.device().is_some() {
            ctx.note_host_or_refused(Kernel::Transform, values.len() < TRANSFORM_POINTS);
        }
        return Ok(false);
    };
    // The input copy and the output of the graph, each a staging buffer, reserved for the call.
    let _staging = ctx
        .reserve(mandacaru_gpu::staging_bytes(values.len().saturating_mul(8)).saturating_mul(2))?;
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
    workspace: &mut Plane<f32>,
    kernel: &Plane<f32>,
) -> Result<bool> {
    // As for the transform: what the device cannot take the host solves, counted.
    match solve_on_device(ctx, shape, workspace, kernel) {
        Ok(ran) => Ok(ran),
        Err(_) => {
            ctx.note_host_or_refused(Kernel::Solve, false);
            Ok(false)
        }
    }
}

fn solve_on_device(
    ctx: &Context,
    shape: [usize; 3],
    workspace: &mut Plane<f32>,
    kernel: &Plane<f32>,
) -> Result<bool> {
    let len = workspace.as_slice().len();
    if kernel.as_slice().len() != len {
        return Ok(false);
    }
    let Some((device, plan)) = plan(ctx, shape, len)? else {
        if ctx.device().is_some() {
            ctx.note_host_or_refused(Kernel::Solve, len < TRANSFORM_POINTS);
        }
        return Ok(false);
    };
    // The output of the graph is a staging buffer; so is a copy of each array that is not in
    // pages. All are reserved for the call.
    let staged = 1 + usize::from(!workspace.in_pages()) + usize::from(!kernel.in_pages());
    let _staging =
        ctx.reserve(mandacaru_gpu::staging_bytes(len.saturating_mul(8)).saturating_mul(staged))?;
    device
        .poisson(&plan, workspace.target(), kernel.source())
        .map_err(|e| Error::Kernel(e.to_string()))?;
    ctx.note_device(Kernel::Solve);
    Ok(true)
}
