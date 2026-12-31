//! The NVIDIA CUDA device: primary context, stream, cuBLAS handle, NVRTC-compiled kernels, and
//! RAII device staging buffers.
//!
//! All `unsafe` CUDA FFI calls live inside this module; contracts are documented in `SAFETY.md`.

mod ffi;
mod fft;
mod gemm;
mod state;

pub use fft::{Fft3Plan, Fft3PlanF64};

use crate::{Error, Plain, Result};
use ffi::{
    cublasHandle_t, CUcontext, CUdeviceptr, CUfunction, CUmodule, CUstream, CudaApi,
    CUBLAS_DEFAULT_MATH, CUBLAS_STATUS_SUCCESS, CUDA_SUCCESS,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_STREAM_NON_BLOCKING, NVRTC_SUCCESS,
};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::{Arc, Mutex, OnceLock};

/// Compiled CUDA C++ module and entry points (built once per process with NVRTC).
pub(crate) struct Kernels {
    _module: CUmodule,
    pub(crate) rotate: CUfunction,
    pub(crate) overlap: CUfunction,
    pub(crate) scale_complex: CUfunction,
    pub(crate) mul_kernel_complex: CUfunction,
    pub(crate) rotate_f64: CUfunction,
    pub(crate) overlap_f64: CUfunction,
    pub(crate) scale_complex_f64: CUfunction,
    pub(crate) mul_kernel_complex_f64: CUfunction,
}

// SAFETY: CUDA module/function handles are immutable after load and only launched under `gate`
// after `cuCtxSetCurrent`.
unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

/// RAII wrapper for a CUDA device memory allocation (`cuMemAlloc_v2` / `cuMemFree_v2`).
/// Guarantees zero device memory is retained once a kernel call returns.
pub(crate) struct DeviceBuf {
    ptr: CUdeviceptr,
    bytes: usize,
    free: ffi::CuMemFreeFn,
}

impl DeviceBuf {
    pub(crate) fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }
    pub(crate) fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }
    pub(crate) fn as_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` and has not been freed yet.
            unsafe {
                let _ = (self.free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

/// The system NVIDIA CUDA device, its primary context, stream, cuBLAS handle, and compiled kernels.
///
/// Every GPU submission executes under `gate` after binding `ctx` to the calling thread via
/// `cuCtxSetCurrent`, keeping results deterministic and independent of which host thread called.
pub struct Device {
    pub(crate) api: CudaApi,
    ctx: CUcontext,
    pub(crate) stream: CUstream,
    pub(crate) cublas: cublasHandle_t,
    name: String,
    cc_major: i32,
    cc_minor: i32,
    pub(crate) gate: Mutex<()>,
    kernels: OnceLock<std::result::Result<Kernels, String>>,
    pub(crate) plans: Mutex<HashMap<[usize; 3], Option<Arc<Fft3Plan>>>>,
    pub(crate) plans_f64: Mutex<HashMap<[usize; 3], Option<Arc<Fft3PlanF64>>>>,
}

// SAFETY: CUDA primary contexts, streams, and cuBLAS handles are safe to use from any host thread
// once bound via `cuCtxSetCurrent`, and every use here is serialized under `self.gate`.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

static SYSTEM: OnceLock<Option<Device>> = OnceLock::new();

impl Device {
    /// The system CUDA device (device 0), opened once per process; `None` if no NVIDIA GPU or
    /// CUDA runtime libraries are available.
    pub fn system() -> Option<&'static Device> {
        SYSTEM
            .get_or_init(|| {
                if std::env::var_os("MANDACARU_DISABLE_GPU").is_some() {
                    return None;
                }
                let api = CudaApi::load()?;
                // SAFETY: initializes the CUDA driver and queries device 0.
                unsafe {
                    if (api.cu_init)(0) != CUDA_SUCCESS {
                        return None;
                    }
                    let mut count: i32 = 0;
                    if (api.cu_device_get_count)(&mut count) != CUDA_SUCCESS || count <= 0 {
                        return None;
                    }
                    let mut dev = 0;
                    if (api.cu_device_get)(&mut dev, 0) != CUDA_SUCCESS {
                        return None;
                    }
                    let mut name_buf = [0 as c_char; 256];
                    if (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) != CUDA_SUCCESS {
                        return None;
                    }
                    let name = CStr::from_ptr(name_buf.as_ptr())
                        .to_string_lossy()
                        .trim()
                        .to_string();
                    let mut cc_major = 7;
                    let mut cc_minor = 5;
                    let _ = (api.cu_device_get_attribute)(
                        &mut cc_major,
                        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        dev,
                    );
                    let _ = (api.cu_device_get_attribute)(
                        &mut cc_minor,
                        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        dev,
                    );
                    let mut ctx: CUcontext = std::ptr::null_mut();
                    if (api.cu_device_primary_ctx_retain)(&mut ctx, dev) != CUDA_SUCCESS
                        || ctx.is_null()
                    {
                        return None;
                    }
                    if (api.cu_ctx_set_current)(ctx) != CUDA_SUCCESS {
                        return None;
                    }
                    let mut stream: CUstream = std::ptr::null_mut();
                    if (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS {
                        return None;
                    }
                    let mut cublas: cublasHandle_t = std::ptr::null_mut();
                    if (api.cublas.create)(&mut cublas) != CUBLAS_STATUS_SUCCESS {
                        return None;
                    }
                    if (api.cublas.set_stream)(cublas, stream) != CUBLAS_STATUS_SUCCESS {
                        return None;
                    }
                    // Strict IEEE FP32 (no implicit TF32 downcasting) for deterministic accuracy.
                    let _ = (api.cublas.set_math_mode)(cublas, CUBLAS_DEFAULT_MATH);
                    Some(Device {
                        api,
                        ctx,
                        stream,
                        cublas,
                        name,
                        cc_major,
                        cc_minor,
                        gate: Mutex::new(()),
                        kernels: OnceLock::new(),
                        plans: Mutex::new(HashMap::new()),
                        plans_f64: Mutex::new(HashMap::new()),
                    })
                }
            })
            .as_ref()
    }

    /// The device's name, for example `NVIDIA GeForce RTX 5060 Ti`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The backend name (`"CUDA"`).
    pub fn backend(&self) -> &'static str {
        "CUDA"
    }

    /// Whether this device supports native float64 matrix products (`true` for CUDA).
    pub fn supports_f64(&self) -> bool {
        true
    }

    /// Bind this device's primary CUDA context to the calling thread.
    pub(crate) fn bind_ctx(&self) -> Result<()> {
        // SAFETY: `self.ctx` is a retained primary context valid for the process lifetime.
        let status = unsafe { (self.api.cu_ctx_set_current)(self.ctx) };
        self.api.check(status, "cuCtxSetCurrent")
    }

    /// Wait for all work queued on `self.stream` to complete.
    pub(crate) fn sync(&self) -> Result<()> {
        // SAFETY: `self.stream` belongs to the bound primary context.
        let status = unsafe { (self.api.cu_stream_synchronize)(self.stream) };
        self.api.check(status, "cuStreamSynchronize")
    }

    /// Allocate `bytes` (at least 16) on the device.
    pub(crate) fn alloc(&self, bytes: usize) -> Result<DeviceBuf> {
        let size = bytes.max(16);
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: allocates `size` bytes in the bound CUDA context.
        let status = unsafe { (self.api.cu_mem_alloc)(&mut ptr, size) };
        self.api.check(status, "cuMemAlloc")?;
        Ok(DeviceBuf {
            ptr,
            bytes: size,
            free: self.api.cu_mem_free,
        })
    }

    /// Allocate a device buffer and copy `values` into it on `self.stream`.
    pub(crate) fn copy_in<T: Plain>(&self, values: &[T], min_bytes: usize) -> Result<DeviceBuf> {
        let bytes = std::mem::size_of_val(values);
        let buf = self.alloc(bytes.max(min_bytes))?;
        if bytes > 0 {
            // SAFETY: `buf` holds at least `bytes` device bytes; `values` holds `bytes` readable
            // host bytes; callers synchronize `self.stream` before `values` is dropped.
            let status = unsafe {
                (self.api.cu_memcpy_htod_async)(
                    buf.ptr(),
                    values.as_ptr().cast::<c_void>(),
                    bytes,
                    self.stream,
                )
            };
            self.api.check(status, "cuMemcpyHtoDAsync")?;
        }
        Ok(buf)
    }

    /// Copy `values.len()` elements from `buf` back to host slice `values` on `self.stream`.
    pub(crate) fn copy_out<T: Plain>(&self, buf: &DeviceBuf, values: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        if bytes > buf.bytes() {
            return Err(Error("device buffer smaller than host target".into()));
        }
        if bytes > 0 {
            // SAFETY: `buf` holds at least `bytes` device bytes and `values` holds `bytes`
            // writable host bytes.
            let status = unsafe {
                (self.api.cu_memcpy_dtoh_async)(
                    values.as_mut_ptr().cast::<c_void>(),
                    buf.ptr(),
                    bytes,
                    self.stream,
                )
            };
            self.api.check(status, "cuMemcpyDtoHAsync")?;
        }
        Ok(())
    }

    /// Zero a device buffer on `self.stream`.
    pub(crate) fn zero_buf(&self, buf: &DeviceBuf) -> Result<()> {
        // SAFETY: zeroes `buf.bytes()` allocated device bytes.
        let status =
            unsafe { (self.api.cu_memset_d8_async)(buf.ptr(), 0, buf.bytes(), self.stream) };
        self.api.check(status, "cuMemsetD8Async")
    }

    /// Compile (once per process) and return the NVRTC CUDA kernels.
    pub(crate) fn kernels(&self) -> Result<&Kernels> {
        self.kernels
            .get_or_init(|| self.compile_kernels())
            .as_ref()
            .map_err(|msg| Error(msg.clone()))
    }

    fn compile_kernels(&self) -> std::result::Result<Kernels, String> {
        self.bind_ctx().map_err(|e| e.0)?;
        let src = CString::new(state::SOURCE).map_err(|e| e.to_string())?;
        let name = CString::new("mandacaru_kernels.cu").map_err(|e| e.to_string())?;
        let mut prog: ffi::nvrtcProgram = std::ptr::null_mut();
        // SAFETY: creates an NVRTC program from valid NUL-terminated C strings.
        let status = unsafe {
            (self.api.nvrtc.create_program)(
                &mut prog,
                src.as_ptr(),
                name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if status != NVRTC_SUCCESS {
            return Err(format!("nvrtcCreateProgram failed ({status})"));
        }

        // Request virtual PTX targeting the GPU's compute capability (falling back to generic PTX
        // if an older NVRTC does not know the newest architecture). `--fmad=false` matches Metal's
        // `fp contract(off)` for predictable float32 rounding.
        let arch_str = format!(
            "--gpu-architecture=compute_{}{}",
            self.cc_major, self.cc_minor
        );
        let compile_with = |opts: &[&str]| -> std::result::Result<(), String> {
            let c_opts: Vec<CString> = opts.iter().map(|s| CString::new(*s).unwrap()).collect();
            let ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();
            // SAFETY: `prog` is valid and `ptrs` holds `ptrs.len()` valid C strings.
            let res =
                unsafe { (self.api.nvrtc.compile_program)(prog, ptrs.len() as i32, ptrs.as_ptr()) };
            if res == NVRTC_SUCCESS {
                return Ok(());
            }
            let mut log_len = 0usize;
            let log = unsafe {
                if (self.api.nvrtc.get_log_size)(prog, &mut log_len) == NVRTC_SUCCESS && log_len > 1
                {
                    let mut buf = vec![0u8; log_len];
                    let _ = (self.api.nvrtc.get_log)(prog, buf.as_mut_ptr().cast::<c_char>());
                    String::from_utf8_lossy(&buf)
                        .trim_end_matches('\0')
                        .to_string()
                } else {
                    format!("nvrtcCompileProgram failed ({res})")
                }
            };
            Err(log)
        };

        let compiled = compile_with(&["--fmad=false", &arch_str])
            .or_else(|_| compile_with(&["--fmad=false", "--gpu-architecture=compute_80"]))
            .or_else(|_| compile_with(&["--fmad=false"]));

        if let Err(err) = compiled {
            // SAFETY: destroy valid program handle before returning error.
            unsafe {
                let _ = (self.api.nvrtc.destroy_program)(&mut prog);
            }
            return Err(format!("NVRTC kernel compilation failed: {err}"));
        }

        let mut ptx_len = 0usize;
        // SAFETY: `prog` compiled successfully; extract its PTX bytes and destroy `prog`.
        let ptx = unsafe {
            if (self.api.nvrtc.get_ptx_size)(prog, &mut ptx_len) != NVRTC_SUCCESS {
                let _ = (self.api.nvrtc.destroy_program)(&mut prog);
                return Err("nvrtcGetPTXSize failed".into());
            }
            let mut buf = vec![0u8; ptx_len];
            let res = (self.api.nvrtc.get_ptx)(prog, buf.as_mut_ptr().cast::<c_char>());
            let _ = (self.api.nvrtc.destroy_program)(&mut prog);
            if res != NVRTC_SUCCESS {
                return Err("nvrtcGetPTX failed".into());
            }
            buf
        };

        let mut module: CUmodule = std::ptr::null_mut();
        // SAFETY: `ptx` is a NUL-terminated PTX buffer produced by NVRTC.
        let load = unsafe { (self.api.cu_module_load_data)(&mut module, ptx.as_ptr().cast()) };
        self.api.check(load, "cuModuleLoadData").map_err(|e| e.0)?;

        let get_fn = |fname: &str| -> std::result::Result<CUfunction, String> {
            let cname = CString::new(fname).unwrap();
            let mut func: CUfunction = std::ptr::null_mut();
            // SAFETY: `module` is loaded and `cname` is NUL-terminated.
            let st =
                unsafe { (self.api.cu_module_get_function)(&mut func, module, cname.as_ptr()) };
            self.api.check(st, fname).map_err(|e| e.0)?;
            Ok(func)
        };

        Ok(Kernels {
            _module: module,
            rotate: get_fn("rotate_pairs")?,
            overlap: get_fn("overlap_partials")?,
            scale_complex: get_fn("scale_complex")?,
            mul_kernel_complex: get_fn("mul_kernel_complex")?,
            rotate_f64: get_fn("rotate_pairs_f64")?,
            overlap_f64: get_fn("overlap_partials_f64")?,
            scale_complex_f64: get_fn("scale_complex_f64")?,
            mul_kernel_complex_f64: get_fn("mul_kernel_complex_f64")?,
        })
    }
}
