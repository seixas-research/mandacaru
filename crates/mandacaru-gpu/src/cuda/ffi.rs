//! Runtime dynamic loading (`dlopen`) of the NVIDIA CUDA driver, cuBLAS, cuFFT, and NVRTC
//! libraries on Linux.
//!
//! No link-time CUDA dependency is required: on a Linux machine without an NVIDIA driver or CUDA
//! libraries, [`CudaApi::load`] returns `None` and Mandacaru falls back cleanly to CPU execution.
#![allow(non_camel_case_types, dead_code)]

use crate::{Error, Result};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUdeviceptr = u64;

pub type cublasHandle_t = *mut c_void;
pub type cublasStatus_t = c_int;
pub type cublasOperation_t = c_int;
pub type cublasMath_t = c_int;

pub type cufftHandle = c_int;
pub type cufftResult = c_int;
pub type cufftType = c_int;

pub type nvrtcProgram = *mut c_void;
pub type nvrtcResult = c_int;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: cublasOperation_t = 0;
pub const CUBLAS_OP_T: cublasOperation_t = 1;
pub const CUBLAS_DEFAULT_MATH: cublasMath_t = 0;

pub const CUFFT_SUCCESS: cufftResult = 0;
pub const CUFFT_C2C: cufftType = 0x29;
pub const CUFFT_Z2Z: cufftType = 0x69;
pub const CUFFT_FORWARD: c_int = -1;
pub const CUFFT_INVERSE: c_int = 1;

pub const NVRTC_SUCCESS: nvrtcResult = 0;

pub type CuInitFn = unsafe extern "C" fn(c_uint) -> CUresult;
pub type CuDeviceGetCountFn = unsafe extern "C" fn(*mut c_int) -> CUresult;
pub type CuDeviceGetFn = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
pub type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
pub type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
pub type CuDevicePrimaryCtxRetainFn = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
pub type CuCtxSetCurrentFn = unsafe extern "C" fn(CUcontext) -> CUresult;
pub type CuStreamCreateFn = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
pub type CuStreamSynchronizeFn = unsafe extern "C" fn(CUstream) -> CUresult;
pub type CuMemAllocFn = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
pub type CuMemFreeFn = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
pub type CuMemcpyHtoDAsyncFn =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
pub type CuMemcpyDtoHAsyncFn =
    unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
pub type CuMemsetD8AsyncFn = unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult;
pub type CuModuleLoadDataFn = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
pub type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
pub type CuLaunchKernelFn = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
pub type CuGetErrorStringFn = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

pub type CublasCreateFn = unsafe extern "C" fn(*mut cublasHandle_t) -> cublasStatus_t;
pub type CublasSetStreamFn = unsafe extern "C" fn(cublasHandle_t, CUstream) -> cublasStatus_t;
pub type CublasSetMathModeFn = unsafe extern "C" fn(cublasHandle_t, cublasMath_t) -> cublasStatus_t;
pub type CublasSgemmFn = unsafe extern "C" fn(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    *const f32,
    *mut f32,
    c_int,
) -> cublasStatus_t;
pub type CublasDgemmFn = unsafe extern "C" fn(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    c_int,
    c_int,
    c_int,
    *const f64,
    *const f64,
    c_int,
    *const f64,
    c_int,
    *const f64,
    *mut f64,
    c_int,
) -> cublasStatus_t;

pub type CufftPlan3dFn =
    unsafe extern "C" fn(*mut cufftHandle, c_int, c_int, c_int, cufftType) -> cufftResult;
pub type CufftSetStreamFn = unsafe extern "C" fn(cufftHandle, CUstream) -> cufftResult;
pub type CufftExecC2CFn =
    unsafe extern "C" fn(cufftHandle, *mut c_void, *mut c_void, c_int) -> cufftResult;
pub type CufftExecZ2ZFn =
    unsafe extern "C" fn(cufftHandle, *mut c_void, *mut c_void, c_int) -> cufftResult;
pub type CufftDestroyFn = unsafe extern "C" fn(cufftHandle) -> cufftResult;

pub type NvrtcCreateProgramFn = unsafe extern "C" fn(
    *mut nvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> nvrtcResult;
pub type NvrtcCompileProgramFn =
    unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult;
pub type NvrtcGetPTXSizeFn = unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult;
pub type NvrtcGetPTXFn = unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult;
pub type NvrtcGetProgramLogSizeFn = unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult;
pub type NvrtcGetProgramLogFn = unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult;
pub type NvrtcDestroyProgramFn = unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult;

pub struct CublasApi {
    _lib: *mut c_void,
    pub create: CublasCreateFn,
    pub set_stream: CublasSetStreamFn,
    pub set_math_mode: CublasSetMathModeFn,
    pub sgemm: CublasSgemmFn,
    pub dgemm: CublasDgemmFn,
}

pub struct CufftApi {
    _lib: *mut c_void,
    pub plan3d: CufftPlan3dFn,
    pub set_stream: CufftSetStreamFn,
    pub exec_c2c: CufftExecC2CFn,
    pub exec_z2z: CufftExecZ2ZFn,
    pub destroy: CufftDestroyFn,
}

pub struct NvrtcApi {
    _lib: *mut c_void,
    pub create_program: NvrtcCreateProgramFn,
    pub compile_program: NvrtcCompileProgramFn,
    pub get_ptx_size: NvrtcGetPTXSizeFn,
    pub get_ptx: NvrtcGetPTXFn,
    pub get_log_size: NvrtcGetProgramLogSizeFn,
    pub get_log: NvrtcGetProgramLogFn,
    pub destroy_program: NvrtcDestroyProgramFn,
}

pub struct CudaApi {
    _lib: *mut c_void,
    pub cu_init: CuInitFn,
    pub cu_device_get_count: CuDeviceGetCountFn,
    pub cu_device_get: CuDeviceGetFn,
    pub cu_device_get_name: CuDeviceGetNameFn,
    pub cu_device_get_attribute: CuDeviceGetAttributeFn,
    pub cu_device_primary_ctx_retain: CuDevicePrimaryCtxRetainFn,
    pub cu_ctx_set_current: CuCtxSetCurrentFn,
    pub cu_stream_create: CuStreamCreateFn,
    pub cu_stream_synchronize: CuStreamSynchronizeFn,
    pub cu_mem_alloc: CuMemAllocFn,
    pub cu_mem_free: CuMemFreeFn,
    pub cu_memcpy_htod_async: CuMemcpyHtoDAsyncFn,
    pub cu_memcpy_dtoh_async: CuMemcpyDtoHAsyncFn,
    pub cu_memset_d8_async: CuMemsetD8AsyncFn,
    pub cu_module_load_data: CuModuleLoadDataFn,
    pub cu_module_get_function: CuModuleGetFunctionFn,
    pub cu_launch_kernel: CuLaunchKernelFn,
    pub cu_get_error_string: CuGetErrorStringFn,
    pub cublas: CublasApi,
    pub cufft: CufftApi,
    pub nvrtc: NvrtcApi,
}

// SAFETY: loaded dynamic library handles and C function pointers live for the entire process
// (they are stored inside the `OnceLock<Option<Device>>` singleton and never unloaded).
unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

fn dlopen_any(candidates: &[&str]) -> Option<*mut c_void> {
    for name in candidates {
        let Ok(cstr) = CString::new(*name) else {
            continue;
        };
        // SAFETY: `cstr` is a valid NUL-terminated library name; RTLD_NOW | RTLD_LOCAL resolves
        // symbols eagerly without polluting the global symbol table.
        let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            return Some(handle);
        }
    }
    None
}

/// Resolve a C function pointer from a `dlopen` handle.
///
/// # Safety
/// `T` must be a `extern "C" fn` type whose signature matches the exported symbol `name`.
unsafe fn sym<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
    let cstr = CString::new(name).ok()?;
    let ptr = libc::dlsym(handle, cstr.as_ptr());
    if ptr.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
}

impl CudaApi {
    pub fn load() -> Option<Self> {
        let cuda = dlopen_any(&["libcuda.so.1", "libcuda.so"])?;
        let cublas_lib = dlopen_any(&[
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        ])?;
        let cufft_lib = dlopen_any(&[
            "libcufft.so.11",
            "libcufft.so.12",
            "libcufft.so.10",
            "libcufft.so",
        ])?;
        let nvrtc_lib = dlopen_any(&[
            "libnvrtc.so.12",
            "libnvrtc.so.13",
            "libnvrtc.so.11",
            "libnvrtc.so",
        ])?;

        // SAFETY: each symbol name matches the official NVIDIA CUDA Driver / cuBLAS / cuFFT /
        // NVRTC C ABI prototypes declared above.
        unsafe {
            let cublas = CublasApi {
                _lib: cublas_lib,
                create: sym(cublas_lib, "cublasCreate_v2")?,
                set_stream: sym(cublas_lib, "cublasSetStream_v2")?,
                set_math_mode: sym(cublas_lib, "cublasSetMathMode")?,
                sgemm: sym(cublas_lib, "cublasSgemm_v2")?,
                dgemm: sym(cublas_lib, "cublasDgemm_v2")?,
            };
            let cufft = CufftApi {
                _lib: cufft_lib,
                plan3d: sym(cufft_lib, "cufftPlan3d")?,
                set_stream: sym(cufft_lib, "cufftSetStream")?,
                exec_c2c: sym(cufft_lib, "cufftExecC2C")?,
                exec_z2z: sym(cufft_lib, "cufftExecZ2Z")?,
                destroy: sym(cufft_lib, "cufftDestroy")?,
            };
            let nvrtc = NvrtcApi {
                _lib: nvrtc_lib,
                create_program: sym(nvrtc_lib, "nvrtcCreateProgram")?,
                compile_program: sym(nvrtc_lib, "nvrtcCompileProgram")?,
                get_ptx_size: sym(nvrtc_lib, "nvrtcGetPTXSize")?,
                get_ptx: sym(nvrtc_lib, "nvrtcGetPTX")?,
                get_log_size: sym(nvrtc_lib, "nvrtcGetProgramLogSize")?,
                get_log: sym(nvrtc_lib, "nvrtcGetProgramLog")?,
                destroy_program: sym(nvrtc_lib, "nvrtcDestroyProgram")?,
            };
            Some(Self {
                _lib: cuda,
                cu_init: sym(cuda, "cuInit")?,
                cu_device_get_count: sym(cuda, "cuDeviceGetCount")?,
                cu_device_get: sym(cuda, "cuDeviceGet")?,
                cu_device_get_name: sym(cuda, "cuDeviceGetName")?,
                cu_device_get_attribute: sym(cuda, "cuDeviceGetAttribute")?,
                cu_device_primary_ctx_retain: sym(cuda, "cuDevicePrimaryCtxRetain")?,
                cu_ctx_set_current: sym(cuda, "cuCtxSetCurrent")?,
                cu_stream_create: sym(cuda, "cuStreamCreate")?,
                cu_stream_synchronize: sym(cuda, "cuStreamSynchronize")?,
                cu_mem_alloc: sym(cuda, "cuMemAlloc_v2")?,
                cu_mem_free: sym(cuda, "cuMemFree_v2")?,
                cu_memcpy_htod_async: sym(cuda, "cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh_async: sym(cuda, "cuMemcpyDtoHAsync_v2")?,
                cu_memset_d8_async: sym(cuda, "cuMemsetD8Async")?,
                cu_module_load_data: sym(cuda, "cuModuleLoadData")?,
                cu_module_get_function: sym(cuda, "cuModuleGetFunction")?,
                cu_launch_kernel: sym(cuda, "cuLaunchKernel")?,
                cu_get_error_string: sym(cuda, "cuGetErrorString")?,
                cublas,
                cufft,
                nvrtc,
            })
        }
    }

    pub fn check(&self, code: CUresult, label: &str) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut msg: *const c_char = std::ptr::null();
        // SAFETY: `cuGetErrorString` writes a pointer to a static error string.
        let desc = unsafe {
            if (self.cu_get_error_string)(code, &mut msg) == CUDA_SUCCESS && !msg.is_null() {
                CStr::from_ptr(msg).to_string_lossy().into_owned()
            } else {
                format!("code {code}")
            }
        };
        Err(Error(format!("CUDA {label} failed: {desc}")))
    }
}
