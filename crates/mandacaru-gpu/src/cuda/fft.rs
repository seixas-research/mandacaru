//! Three-dimensional complex float32 FFT and fused Poisson solve on CUDA via cuFFT + NVRTC.
//!
//! Data is a row-major `Complex32` array of `[nx, ny, nz]` (first axis slowest). Forward
//! transforms are unscaled; inverse transforms carry `1/N`.

use super::ffi::{
    cufftHandle, CufftDestroyFn, CUFFT_C2C, CUFFT_FORWARD, CUFFT_INVERSE, CUFFT_SUCCESS, CUFFT_Z2Z,
};
use super::Device;
use crate::{Error, Result, Source, Target};
use num_complex::{Complex32, Complex64};
use std::ffi::{c_int, c_void};
use std::sync::Arc;

/// Cached 3D cuFFT plan for one `[nx, ny, nz]` grid shape.
pub struct Fft3Plan {
    shape: [usize; 3],
    handle: cufftHandle,
    destroy: CufftDestroyFn,
}

// SAFETY: cuFFT plan handles are only executed under `Device::gate` after `cuCtxSetCurrent`.
unsafe impl Send for Fft3Plan {}
unsafe impl Sync for Fft3Plan {}

impl Drop for Fft3Plan {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created by `cufftPlan3d` and has not been destroyed.
        unsafe {
            let _ = (self.destroy)(self.handle);
        }
    }
}

impl Fft3Plan {
    /// The transform's shape.
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }
    /// Complex numbers per array.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    /// Whether the plan has no points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Device {
    /// Create or return the cached 3D cuFFT plan for `shape`.
    pub fn fft3_plan(&self, shape: [usize; 3]) -> Result<Option<Arc<Fft3Plan>>> {
        if shape.contains(&0) {
            return Err(Error("FFT extents must be positive".into()));
        }
        let plans = self
            .plans
            .lock()
            .map_err(|_| Error("the plan cache was poisoned".into()))?;
        if let Some(plan) = plans.get(&shape) {
            return Ok(plan.clone());
        }
        drop(plans);

        let points = shape
            .iter()
            .try_fold(1usize, |p, &n| p.checked_mul(n))
            .filter(|p| p.checked_mul(8).is_some())
            .ok_or_else(|| Error("the transform is too large".into()))?;
        let (Ok(nx), Ok(ny), Ok(nz)) = (
            c_int::try_from(shape[0]),
            c_int::try_from(shape[1]),
            c_int::try_from(shape[2]),
        ) else {
            return Ok(None);
        };

        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let mut handle: cufftHandle = 0;
        // SAFETY: creates a 3D C2C plan in the bound primary CUDA context.
        let plan_res = unsafe { (self.api.cufft.plan3d)(&mut handle, nx, ny, nz, CUFFT_C2C) };
        let plan = if plan_res == CUFFT_SUCCESS {
            let stream_res = unsafe { (self.api.cufft.set_stream)(handle, self.stream) };
            if stream_res == CUFFT_SUCCESS {
                let candidate = Arc::new(Fft3Plan {
                    shape,
                    handle,
                    destroy: self.api.cufft.destroy,
                });
                // Verify with a quick trial execution (matching Metal's plan contract).
                let trial = self.alloc(points * 8);
                let ok = match trial {
                    Ok(buf) => {
                        let z = self.zero_buf(&buf);
                        let exec = if z.is_ok() {
                            unsafe {
                                (self.api.cufft.exec_c2c)(
                                    candidate.handle,
                                    buf.as_mut_ptr::<c_void>(),
                                    buf.as_mut_ptr::<c_void>(),
                                    CUFFT_FORWARD,
                                )
                            }
                        } else {
                            -1
                        };
                        let sync_ok = self.sync().is_ok();
                        exec == CUFFT_SUCCESS && sync_ok
                    }
                    Err(_) => false,
                };
                ok.then_some(candidate)
            } else {
                unsafe {
                    let _ = (self.api.cufft.destroy)(handle);
                }
                None
            }
        } else {
            None
        };
        drop(_guard);

        self.plans
            .lock()
            .map_err(|_| Error("the plan cache was poisoned".into()))?
            .insert(shape, plan.clone());
        Ok(plan)
    }

    /// Transform `data` in place (`inverse` carries the factor `1/N`).
    pub fn fft3(
        &self,
        plan: &Fft3Plan,
        mut data: Target<'_, Complex32>,
        inverse: bool,
    ) -> Result<()> {
        let n = plan.len();
        if data.as_slice().len() != n {
            return Err(Error("FFT data does not match its plan".into()));
        }
        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_data = self.copy_in(data.as_slice(), n * 8)?;
        let direction = if inverse {
            CUFFT_INVERSE
        } else {
            CUFFT_FORWARD
        };
        // SAFETY: `d_data` holds `n` Complex32 values matching `plan`; runs on `self.stream`.
        let status = unsafe {
            (self.api.cufft.exec_c2c)(
                plan.handle,
                d_data.as_mut_ptr::<c_void>(),
                d_data.as_mut_ptr::<c_void>(),
                direction,
            )
        };
        if status != CUFFT_SUCCESS {
            let _ = self.sync();
            return Err(Error(format!("cufftExecC2C failed with status {status}")));
        }

        if inverse {
            let mut ptr = d_data.ptr();
            let mut inv_n: f32 = 1.0f32 / (n as f32);
            let mut count: u64 = n as u64;
            let mut params: [*mut c_void; 3] = [
                (&mut ptr as *mut u64).cast(),
                (&mut inv_n as *mut f32).cast(),
                (&mut count as *mut u64).cast(),
            ];
            let block = 256u32;
            let grid = ((n as u64).div_ceil(block as u64)) as u32;
            // SAFETY: `scale_complex(float2* data, float scale, unsigned long long n)` matches
            // `params` in type and order.
            let st = unsafe {
                (self.api.cu_launch_kernel)(
                    kernels.scale_complex,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            self.api.check(st, "scale_complex")?;
        }

        self.copy_out(&d_data, data.as_mut_slice())?;
        self.sync()?;
        Ok(())
    }

    /// Fused Poisson solve `data <- ifft(fft(data) * kernel)` on GPU with a single PCIe round-trip.
    pub fn poisson(
        &self,
        plan: &Fft3Plan,
        mut data: Target<'_, Complex32>,
        kernel: Source<'_, Complex32>,
    ) -> Result<()> {
        let n = plan.len();
        if data.as_slice().len() != n {
            return Err(Error("FFT data does not match its plan".into()));
        }
        if kernel.as_slice().len() != n {
            return Err(Error("the kernel does not match its plan".into()));
        }
        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_data = self.copy_in(data.as_slice(), n * 8)?;
        let d_kernel = self.copy_in(kernel.as_slice(), n * 8)?;

        // 1. Forward 3D FFT in place on GPU.
        // SAFETY: `d_data` holds `n` Complex32 values matching `plan`.
        let st1 = unsafe {
            (self.api.cufft.exec_c2c)(
                plan.handle,
                d_data.as_mut_ptr::<c_void>(),
                d_data.as_mut_ptr::<c_void>(),
                CUFFT_FORWARD,
            )
        };
        if st1 != CUFFT_SUCCESS {
            let _ = self.sync();
            return Err(Error(format!("cufftExecC2C forward failed ({st1})")));
        }

        // 2. Pointwise complex multiply by kernel * (1/N) on GPU.
        let mut data_ptr = d_data.ptr();
        let mut kern_ptr = d_kernel.ptr();
        let mut inv_n: f32 = 1.0f32 / (n as f32);
        let mut count: u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut data_ptr as *mut u64).cast(),
            (&mut kern_ptr as *mut u64).cast(),
            (&mut inv_n as *mut f32).cast(),
            (&mut count as *mut u64).cast(),
        ];
        let block = 256u32;
        let grid = ((n as u64).div_ceil(block as u64)) as u32;
        // SAFETY: `mul_kernel_complex(float2* data, const float2* kernel, float scale, u64 n)`.
        let st2 = unsafe {
            (self.api.cu_launch_kernel)(
                kernels.mul_kernel_complex,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.api.check(st2, "mul_kernel_complex")?;

        // 3. Inverse 3D FFT in place on GPU (1/N already applied above).
        // SAFETY: `d_data` holds `n` Complex32 values matching `plan`.
        let st3 = unsafe {
            (self.api.cufft.exec_c2c)(
                plan.handle,
                d_data.as_mut_ptr::<c_void>(),
                d_data.as_mut_ptr::<c_void>(),
                CUFFT_INVERSE,
            )
        };
        if st3 != CUFFT_SUCCESS {
            let _ = self.sync();
            return Err(Error(format!("cufftExecC2C inverse failed ({st3})")));
        }

        self.copy_out(&d_data, data.as_mut_slice())?;
        self.sync()?;
        Ok(())
    }

    /// Create or return the cached 3D double-precision cuFFT plan for `shape`.
    pub fn fft3_plan_f64(&self, shape: [usize; 3]) -> Result<Option<Arc<Fft3PlanF64>>> {
        if shape.contains(&0) {
            return Err(Error("FFT extents must be positive".into()));
        }
        let plans = self
            .plans_f64
            .lock()
            .map_err(|_| Error("the plan cache was poisoned".into()))?;
        if let Some(plan) = plans.get(&shape) {
            return Ok(plan.clone());
        }
        drop(plans);

        let points = shape
            .iter()
            .try_fold(1usize, |p, &n| p.checked_mul(n))
            .filter(|p| p.checked_mul(16).is_some())
            .ok_or_else(|| Error("the transform is too large".into()))?;
        let (Ok(nx), Ok(ny), Ok(nz)) = (
            c_int::try_from(shape[0]),
            c_int::try_from(shape[1]),
            c_int::try_from(shape[2]),
        ) else {
            return Ok(None);
        };

        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let mut handle: cufftHandle = 0;
        let plan_res = unsafe { (self.api.cufft.plan3d)(&mut handle, nx, ny, nz, CUFFT_Z2Z) };
        let plan = if plan_res == CUFFT_SUCCESS {
            let stream_res = unsafe { (self.api.cufft.set_stream)(handle, self.stream) };
            if stream_res == CUFFT_SUCCESS {
                let candidate = Arc::new(Fft3PlanF64 {
                    shape,
                    handle,
                    destroy: self.api.cufft.destroy,
                });
                let trial = self.alloc(points * 16);
                let ok = match trial {
                    Ok(buf) => {
                        let z = self.zero_buf(&buf);
                        let exec = if z.is_ok() {
                            unsafe {
                                (self.api.cufft.exec_z2z)(
                                    candidate.handle,
                                    buf.as_mut_ptr::<c_void>(),
                                    buf.as_mut_ptr::<c_void>(),
                                    CUFFT_FORWARD,
                                )
                            }
                        } else {
                            -1
                        };
                        let sync_ok = self.sync().is_ok();
                        exec == CUFFT_SUCCESS && sync_ok
                    }
                    Err(_) => false,
                };
                ok.then_some(candidate)
            } else {
                unsafe {
                    let _ = (self.api.cufft.destroy)(handle);
                }
                None
            }
        } else {
            None
        };
        drop(_guard);

        self.plans_f64
            .lock()
            .map_err(|_| Error("the plan cache was poisoned".into()))?
            .insert(shape, plan.clone());
        Ok(plan)
    }

    /// Transform `data` (Complex64) in place on CUDA (`inverse` carries the factor `1/N`).
    pub fn fft3_f64(
        &self,
        plan: &Fft3PlanF64,
        data: &mut [Complex64],
        inverse: bool,
    ) -> Result<()> {
        let n = plan.len();
        if data.len() != n {
            return Err(Error("FFT data does not match its plan".into()));
        }
        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_data = self.copy_in(data, n * 16)?;
        let direction = if inverse {
            CUFFT_INVERSE
        } else {
            CUFFT_FORWARD
        };
        let status = unsafe {
            (self.api.cufft.exec_z2z)(
                plan.handle,
                d_data.as_mut_ptr::<c_void>(),
                d_data.as_mut_ptr::<c_void>(),
                direction,
            )
        };
        if status != CUFFT_SUCCESS {
            let _ = self.sync();
            return Err(Error(format!("cufftExecZ2Z failed with status {status}")));
        }

        if inverse {
            let mut ptr = d_data.ptr();
            let mut inv_n: f64 = 1.0f64 / (n as f64);
            let mut count: u64 = n as u64;
            let mut params: [*mut c_void; 3] = [
                (&mut ptr as *mut u64).cast(),
                (&mut inv_n as *mut f64).cast(),
                (&mut count as *mut u64).cast(),
            ];
            let block = 256u32;
            let grid = ((n as u64).div_ceil(block as u64)) as u32;
            let st = unsafe {
                (self.api.cu_launch_kernel)(
                    kernels.scale_complex_f64,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            self.api.check(st, "scale_complex_f64")?;
        }

        self.copy_out(&d_data, data)?;
        self.sync()?;
        Ok(())
    }

    /// Fused float64 Poisson solve `data <- ifft(fft(data) * kernel)` on CUDA.
    pub fn poisson_f64(
        &self,
        plan: &Fft3PlanF64,
        data: &mut [Complex64],
        kernel: &[Complex64],
    ) -> Result<()> {
        let n = plan.len();
        if data.len() != n || kernel.len() != n {
            return Err(Error("FFT data or kernel does not match its plan".into()));
        }
        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_data = self.copy_in(data, n * 16)?;
        let d_kernel = self.copy_in(kernel, n * 16)?;

        let st1 = unsafe {
            (self.api.cufft.exec_z2z)(
                plan.handle,
                d_data.as_mut_ptr::<c_void>(),
                d_data.as_mut_ptr::<c_void>(),
                CUFFT_FORWARD,
            )
        };
        if st1 != CUFFT_SUCCESS {
            let _ = self.sync();
            return Err(Error(format!("cufftExecZ2Z forward failed ({st1})")));
        }

        let mut data_ptr = d_data.ptr();
        let mut kern_ptr = d_kernel.ptr();
        let mut inv_n: f64 = 1.0f64 / (n as f64);
        let mut count: u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut data_ptr as *mut u64).cast(),
            (&mut kern_ptr as *mut u64).cast(),
            (&mut inv_n as *mut f64).cast(),
            (&mut count as *mut u64).cast(),
        ];
        let block = 256u32;
        let grid = ((n as u64).div_ceil(block as u64)) as u32;
        let st2 = unsafe {
            (self.api.cu_launch_kernel)(
                kernels.mul_kernel_complex_f64,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.api.check(st2, "mul_kernel_complex_f64")?;

        let st3 = unsafe {
            (self.api.cufft.exec_z2z)(
                plan.handle,
                d_data.as_mut_ptr::<c_void>(),
                d_data.as_mut_ptr::<c_void>(),
                CUFFT_INVERSE,
            )
        };
        if st3 != CUFFT_SUCCESS {
            let _ = self.sync();
            return Err(Error(format!("cufftExecZ2Z inverse failed ({st3})")));
        }

        self.copy_out(&d_data, data)?;
        self.sync()?;
        Ok(())
    }
}

/// Cached 3D double-precision cuFFT plan for one `[nx, ny, nz]` grid shape.
pub struct Fft3PlanF64 {
    shape: [usize; 3],
    handle: cufftHandle,
    destroy: CufftDestroyFn,
}

unsafe impl Send for Fft3PlanF64 {}
unsafe impl Sync for Fft3PlanF64 {}

impl Drop for Fft3PlanF64 {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.destroy)(self.handle);
        }
    }
}

impl Fft3PlanF64 {
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
