//! The Metal device: queue, buffers over host memory, the shader library and the command
//! submission every kernel shares.
//!
//! The Objective-C bindings (`objc2-metal` and its Performance Shaders crates) expose their calls
//! as `unsafe fn`; each `unsafe` block below states what it relies on, and `SAFETY.md` holds the
//! contracts in full.
#![allow(unused_unsafe)]

mod fft;
mod gemm;
mod state;

pub use fft::Fft3Plan;

/// Placeholder float64 FFT plan (unsupported on Metal).
pub enum Fft3PlanF64 {}

use crate::{Error, Plain, Result, Shared, Source, Target};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLMathMode, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;

/// The system Metal device, its command queue and what is compiled for it.
///
/// One command is submitted at a time (`gate`): the kernels of a process take turns on the one
/// device, which keeps every result independent of which thread asked.
pub struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    name: String,
    gate: Mutex<()>,
    pipelines: OnceLock<std::result::Result<Pipelines, String>>,
    /// The plan of each transform shape asked for; `None` for a shape the device cannot transform.
    plans: Mutex<HashMap<[usize; 3], Option<Arc<Fft3Plan>>>>,
    /// The matrix-product kernels made for each shape and scale pair ([`gemm::Kernels`]).
    products: gemm::Kernels,
}

use crate::staging_bytes;

// SAFETY: a Metal device and its command queue are thread-safe objects by Apple's contract
// (any thread may create buffers and encode on its own command buffer), and every submission and
// every use of a compiled graph or a pipeline here happens under `gate`.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

pub(crate) struct Pipelines {
    pub(crate) rotate: Pipeline,
    pub(crate) overlap: Pipeline,
}

static SYSTEM: OnceLock<Option<Device>> = OnceLock::new();

impl Device {
    /// The system Metal device, opened once per process; `None` on a machine without one.
    pub fn system() -> Option<&'static Device> {
        SYSTEM
            .get_or_init(|| {
                let device = MTLCreateSystemDefaultDevice()?;
                let queue = device.newCommandQueue()?;
                let name = device.name().to_string();
                Some(Device {
                    device,
                    queue,
                    name,
                    gate: Mutex::new(()),
                    pipelines: OnceLock::new(),
                    plans: Mutex::new(HashMap::new()),
                    products: Mutex::default(),
                })
            })
            .as_ref()
    }

    /// The device's name, for example `Apple M3`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The backend name (`"Metal"`).
    pub fn backend(&self) -> &'static str {
        "Metal"
    }

    /// Whether this device supports native float64 matrix products.
    pub fn supports_f64(&self) -> bool {
        false
    }

    /// Float64 matrix product (unsupported on Metal).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f64(
        &self,
        _transpose_a: bool,
        _m: usize,
        _n: usize,
        _k: usize,
        _alpha: f64,
        _a: &[f64],
        _lda: usize,
        _b: &[f64],
        _ldb: usize,
        _beta: f64,
        _c: &mut [f64],
        _ldc: usize,
    ) -> Result<()> {
        Err(Error("float64 GEMM is not supported on Metal".into()))
    }
    pub fn fft3_plan_f64(&self, _shape: [usize; 3]) -> Result<Option<Arc<Fft3PlanF64>>> {
        Ok(None)
    }
    pub fn fft3_f64(
        &self,
        plan: &Fft3PlanF64,
        _data: &mut [num_complex::Complex64],
        _inverse: bool,
    ) -> Result<()> {
        match *plan {}
    }
    pub fn poisson_f64(
        &self,
        plan: &Fft3PlanF64,
        _data: &mut [num_complex::Complex64],
        _kernel: &[num_complex::Complex64],
    ) -> Result<()> {
        match *plan {}
    }
    pub fn rotate_chain_f64(
        &self,
        _state: &mut [num_complex::Complex64],
        _rotations: &[crate::RotationF64<'_>],
    ) -> Result<()> {
        Err(Error("float64 rotation is not supported on Metal".into()))
    }
    pub fn overlap_f64(
        &self,
        _bra: &[num_complex::Complex64],
        _ket: &[num_complex::Complex64],
        _flip: u64,
        _strings: &[(u64, [f64; 2])],
    ) -> Result<[f64; 2]> {
        Err(Error("float64 overlap is not supported on Metal".into()))
    }

    /// The shader library, compiled once per process.
    pub(crate) fn pipelines(&self) -> Result<&Pipelines> {
        self.pipelines
            .get_or_init(|| self.compile_pipelines())
            .as_ref()
            .map_err(|message| Error(message.clone()))
    }

    fn compile_pipelines(&self) -> std::result::Result<Pipelines, String> {
        let options = MTLCompileOptions::new();
        // The kernels are written with `fp contract(off)`: with the default fused multiply-add the
        // device rounds differently from a sequence of separate multiplications and additions.
        options.setMathMode(MTLMathMode::Safe);
        let source = NSString::from_str(state::SOURCE);
        let library = self
            .device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|error| {
                format!(
                    "Metal shader compile failed: {}",
                    error.localizedDescription()
                )
            })?;
        let pipeline = |name: &str| -> std::result::Result<Pipeline, String> {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("Metal function {name} is missing"))?;
            self.device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|error| {
                    format!(
                        "Metal pipeline {name} failed: {}",
                        error.localizedDescription()
                    )
                })
        };
        Ok(Pipelines {
            rotate: pipeline("rotate_pairs")?,
            overlap: pipeline("overlap_partials")?,
        })
    }

    /// A new shared buffer of exactly `bytes`.
    fn fresh(&self, bytes: usize) -> Result<Buf> {
        self.device
            .newBufferWithLength_options(bytes, SHARED)
            .ok_or_else(|| Error(format!("the device refused a buffer of {bytes} bytes")))
    }

    /// A shared staging buffer of [`staging_bytes`] of `bytes` (at least 16), zeroed. It is made
    /// for the call and freed when its owner drops it: the device keeps no staging memory between
    /// calls, so the bytes the caller reserves for it while the call runs are every byte held.
    pub(crate) fn empty(&self, bytes: usize) -> Result<Buf> {
        self.fresh(staging_bytes(bytes))
    }

    /// A shared buffer of at least `min_bytes` holding a copy of `values`.
    pub(crate) fn copy_in<T: Plain>(&self, values: &[T], min_bytes: usize) -> Result<Buf> {
        let bytes = std::mem::size_of_val(values);
        let buffer = self.empty(bytes.max(min_bytes))?;
        // SAFETY: the buffer holds at least `bytes` bytes of shared (CPU-visible) memory, and the
        // slice is `bytes` bytes of initialized plain numbers; they do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                buffer.contents().as_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(buffer)
    }

    /// A buffer over a [`Shared`] allocation with no copy, when its pages cover `min_bytes`.
    pub(crate) fn wrap<T: Plain>(
        &self,
        shared: &Shared<T>,
        min_bytes: usize,
    ) -> Result<Option<Buf>> {
        if shared.capacity_bytes() < min_bytes {
            return Ok(None);
        }
        // SAFETY: `Shared` memory starts on a 16 KiB boundary and spans whole 16 KiB units (its
        // `capacity_bytes`), which is what a no-copy buffer needs. The buffer is released before
        // the caller's borrow of `shared` ends (every kernel waits for completion and drops its
        // buffers before returning), and no deallocator is given: Rust frees the memory.
        let buffer = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    shared.base(),
                    shared.capacity_bytes(),
                    SHARED,
                    None,
                )
        };
        buffer
            .map(Some)
            .ok_or_else(|| Error("the device refused to wrap shared memory".into()))
    }

    /// The device buffer of an input array of at least `min_bytes`.
    pub(crate) fn bind_source<T: Plain>(
        &self,
        source: &Source<'_, T>,
        min_bytes: usize,
    ) -> Result<Buf> {
        if let Source::Shared(shared) = source {
            if let Some(buffer) = self.wrap(shared, min_bytes)? {
                return Ok(buffer);
            }
        }
        self.copy_in(source.as_slice(), min_bytes)
    }

    /// The device buffer of an output array of at least `min_bytes`, holding the array's current
    /// values when `initial` (a product that accumulates, a transform in place), and whether it is
    /// a staging copy to read back with [`Device::finish_target`].
    pub(crate) fn bind_target<T: Plain>(
        &self,
        target: &Target<'_, T>,
        min_bytes: usize,
        initial: bool,
    ) -> Result<(Buf, bool)> {
        if let Target::Shared(shared) = target {
            if let Some(buffer) = self.wrap(shared, min_bytes)? {
                return Ok((buffer, false));
            }
        }
        let buffer = if initial {
            self.copy_in(target.as_slice(), min_bytes)?
        } else {
            self.empty(min_bytes.max(std::mem::size_of_val(target.as_slice())))?
        };
        Ok((buffer, true))
    }

    /// Copies a staged output back into the caller's array.
    pub(crate) fn finish_target<T: Plain>(buffer: &Buf, target: &mut Target<'_, T>, staged: bool) {
        if !staged {
            return;
        }
        let values = target.as_mut_slice();
        let bytes = std::mem::size_of_val(values);
        // SAFETY: the kernel has completed, so the buffer's shared memory is stable; it holds at
        // least `bytes` bytes (it was created at least as long as the array), and the destination
        // is `bytes` bytes of the caller's array.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buffer.contents().as_ptr().cast::<u8>(),
                values.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
    }

    /// Copies the `rows x columns` matrix of a staged output (columns `leading` entries apart)
    /// back into the caller's array, leaving the entries between the columns' rows untouched:
    /// they belong to the caller (a block of a larger matrix) and were never the kernel's.
    pub(crate) fn finish_columns<T: Plain>(
        buffer: &Buf,
        target: &mut Target<'_, T>,
        staged: bool,
        (rows, columns, leading): (usize, usize, usize),
    ) {
        if !staged {
            return;
        }
        let values = target.as_mut_slice();
        let width = std::mem::size_of::<T>();
        for column in 0..columns {
            let at = column * leading;
            // SAFETY: the kernel has completed, so the buffer's shared memory is stable. The
            // request was checked to cover `(columns - 1) * leading + rows` entries of `values`
            // and the buffer was made at least `columns * leading` entries long, so both ranges
            // of `rows` entries lie inside their arrays and do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buffer.contents().as_ptr().cast::<u8>().add(at * width),
                    values.as_mut_ptr().add(at).cast::<u8>(),
                    rows * width,
                );
            }
        }
    }

    /// Encodes with `encode` into a fresh command buffer, commits it and waits for it, holding the
    /// device for the whole command. The command runs inside an autorelease pool, so the buffers
    /// and encoders Metal autoreleased are freed when it returns, not when the thread exits.
    pub(crate) fn submit(
        &self,
        encode: impl FnOnce(&ProtocolObject<dyn MTLCommandBuffer>) -> Result<()>,
    ) -> Result<()> {
        objc2::rc::autoreleasepool(|_| self.submit_in_pool(encode))
    }

    fn submit_in_pool(
        &self,
        encode: impl FnOnce(&ProtocolObject<dyn MTLCommandBuffer>) -> Result<()>,
    ) -> Result<()> {
        let _turn = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        let command = self
            .queue
            .commandBuffer()
            .ok_or_else(|| Error("the device refused a command buffer".into()))?;
        encode(&command)?;
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let why = command.error().map_or_else(
                || "unknown".to_string(),
                |e| e.localizedDescription().to_string(),
            );
            return Err(Error(format!("the device command failed: {why}")));
        }
        Ok(())
    }

    /// Dispatches `grid` threads of `pipeline` in groups of at most `group`, with the buffers and
    /// constant bytes given in argument order.
    pub(crate) fn dispatch(
        command: &ProtocolObject<dyn MTLCommandBuffer>,
        pipeline: &Pipeline,
        arguments: &[Argument<'_>],
        grid: usize,
        group: usize,
        whole_groups: bool,
    ) -> Result<()> {
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| Error("the device refused a compute encoder".into()))?;
        encoder.setComputePipelineState(pipeline);
        for (index, argument) in arguments.iter().enumerate() {
            match argument {
                Argument::Buffer(buffer) => {
                    // SAFETY: `buffer` is a live Metal buffer, used at an index the kernel declares.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(&***buffer), 0, index) }
                }
                Argument::Bytes(bytes) => {
                    // SAFETY: Metal copies the bytes during the call; the pointer is to a live
                    // slice of `bytes.len()` bytes, nonnull as a slice's is.
                    unsafe {
                        encoder.setBytes_length_atIndex(
                            NonNull::new_unchecked(bytes.as_ptr().cast_mut().cast::<c_void>()),
                            bytes.len(),
                            index,
                        )
                    }
                }
            }
        }
        let group = group.min(pipeline.maxTotalThreadsPerThreadgroup()).max(1);
        if whole_groups {
            // `grid` is a count of threadgroups.
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: grid,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: group,
                    height: 1,
                    depth: 1,
                },
            );
        } else {
            encoder.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: grid,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: group,
                    height: 1,
                    depth: 1,
                },
            );
        }
        encoder.endEncoding();
        Ok(())
    }
}

/// One argument of a compute kernel.
pub(crate) enum Argument<'a> {
    Buffer(&'a Buf),
    Bytes(&'a [u8]),
}

/// The bytes of a plain `repr(C)` value or slice of them.
pub(crate) fn as_bytes<T>(values: &[T]) -> &[u8] {
    // SAFETY: a slice of `Copy`-like plain data (the `repr(C)` parameter structs and numbers
    // here have no padding that is read as anything but bytes the kernel ignores) is viewed as the
    // bytes it occupies, for as long as the slice is borrowed.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}
