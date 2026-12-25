//! Column-major matrix products on CUDA via cuBLAS (`cublasSgemm_v2` and `cublasDgemm_v2`).
//!
//! cuBLAS natively uses column-major layout (`C = alpha op(A) B + beta C`), matching Mandacaru's
//! [`GemmJob`] directly without any transpose inversion.

use super::{Device, DeviceBuf};
use crate::{Error, GemmJob, Result};
use super::ffi::{CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS};
use std::ffi::c_int;

fn extent_bytes(rows: usize, columns: usize, leading: usize, elem_bytes: usize) -> Result<usize> {
    if rows == 0 || columns == 0 {
        return Ok(0);
    }
    if leading < rows {
        return Err(Error(
            "a matrix's leading dimension is below its rows".into(),
        ));
    }
    (columns - 1)
        .checked_mul(leading)
        .and_then(|n| n.checked_add(rows))
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| Error("a matrix is too large".into()))
}

fn to_i32(v: usize, label: &str) -> Result<c_int> {
    c_int::try_from(v).map_err(|_| Error(format!("{label} exceeds 32-bit cuBLAS extent")))
}

impl Device {
    /// Whether this device accepts the product layout: positive extents, `leading >= rows`, and
    /// 16-byte aligned column strides (`leading % 4 == 0`), matching the cross-platform contract.
    pub fn supports_gemm(&self, job: &GemmJob<'_>) -> bool {
        let operands = [
            (job.a.rows, job.a.columns, job.a.leading),
            (job.b.rows, job.b.columns, job.b.leading),
            (job.c.rows, job.c.columns, job.c.leading),
        ];
        operands.iter().all(|&(rows, columns, leading)| {
            rows > 0 && columns > 0 && leading >= rows && leading % 4 == 0
        })
    }

    /// Run a batch of float32 column-major products `C = alpha op(A) B + beta C` on CUDA in one
    /// synchronized stream submission.
    pub fn gemm_f32(&self, jobs: &mut [GemmJob<'_>]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        // Validate all jobs before acquiring GPU resources.
        for job in jobs.iter() {
            if !self.supports_gemm(job) {
                return Err(Error(
                    "the device does not take this product's layout (see supports_gemm)".into(),
                ));
            }
            let (m, k, n) = if job.transpose_a {
                (job.a.columns, job.a.rows, job.b.columns)
            } else {
                (job.a.rows, job.a.columns, job.b.columns)
            };
            if job.b.rows != k || job.c.rows != m || job.c.columns != n {
                return Err(Error("product dimensions disagree".into()));
            }
            if m == 0 || n == 0 || k == 0 {
                return Err(Error("an empty product is not sent to the device".into()));
            }
            let a_bytes = extent_bytes(job.a.rows, job.a.columns, job.a.leading, 4)?;
            let b_bytes = extent_bytes(job.b.rows, job.b.columns, job.b.leading, 4)?;
            let c_bytes = extent_bytes(job.c.rows, job.c.columns, job.c.leading, 4)?;
            if job.a.source.as_slice().len() * 4 < a_bytes
                || job.b.source.as_slice().len() * 4 < b_bytes
                || job.c.target.as_slice().len() * 4 < c_bytes
            {
                return Err(Error("a matrix is shorter than its dimensions".into()));
            }
        }

        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        struct Bound {
            _a: DeviceBuf,
            _b: DeviceBuf,
            c: DeviceBuf,
            c_elems: usize,
        }

        let mut prepared = Vec::with_capacity(jobs.len());
        for job in jobs.iter() {
            let a_elems = (job.a.columns - 1) * job.a.leading + job.a.rows;
            let b_elems = (job.b.columns - 1) * job.b.leading + job.b.rows;
            let c_elems = (job.c.columns - 1) * job.c.leading + job.c.rows;

            let a_buf = self.copy_in(&job.a.source.as_slice()[..a_elems], a_elems * 4)?;
            let b_buf = self.copy_in(&job.b.source.as_slice()[..b_elems], b_elems * 4)?;
            let c_buf = if job.beta != 0.0 {
                self.copy_in(&job.c.target.as_slice()[..c_elems], c_elems * 4)?
            } else {
                let buf = self.alloc(c_elems * 4)?;
                self.zero_buf(&buf)?;
                buf
            };

            let (m, k) = if job.transpose_a {
                (job.a.columns, job.a.rows)
            } else {
                (job.a.rows, job.a.columns)
            };
            let n = job.b.columns;
            let transa = if job.transpose_a {
                CUBLAS_OP_T
            } else {
                CUBLAS_OP_N
            };

            // SAFETY: device pointers cover the full column-major extents checked above; stream
            // and cuBLAS handle belong to the bound primary context; buffers stay alive in
            // `prepared` until `self.sync()` returns.
            let status = unsafe {
                (self.api.cublas.sgemm)(
                    self.cublas,
                    transa,
                    CUBLAS_OP_N,
                    to_i32(m, "m")?,
                    to_i32(n, "n")?,
                    to_i32(k, "k")?,
                    &job.alpha,
                    a_buf.as_ptr::<f32>(),
                    to_i32(job.a.leading, "lda")?,
                    b_buf.as_ptr::<f32>(),
                    to_i32(job.b.leading, "ldb")?,
                    &job.beta,
                    c_buf.as_mut_ptr::<f32>(),
                    to_i32(job.c.leading, "ldc")?,
                )
            };
            if status != CUBLAS_STATUS_SUCCESS {
                let _ = self.sync();
                return Err(Error(format!("cublasSgemm failed with status {status}")));
            }
            prepared.push(Bound {
                _a: a_buf,
                _b: b_buf,
                c: c_buf,
                c_elems,
            });
        }

        // Copy results back into host staging vectors, then write only the active rows of each
        // column so caller padding rows (`rows..leading`) are never modified.
        let mut host_outs: Vec<Vec<f32>> = prepared
            .iter()
            .map(|b| vec![0f32; b.c_elems])
            .collect();
        for (bound, out) in prepared.iter().zip(host_outs.iter_mut()) {
            self.copy_out(&bound.c, out)?;
        }
        self.sync()?;

        for (job, out) in jobs.iter_mut().zip(host_outs.iter()) {
            let target = job.c.target.as_mut_slice();
            let (rows, cols, ld) = (job.c.rows, job.c.columns, job.c.leading);
            if ld == rows {
                target[..rows * cols].copy_from_slice(&out[..rows * cols]);
            } else {
                for j in 0..cols {
                    let start = j * ld;
                    target[start..start + rows].copy_from_slice(&out[start..start + rows]);
                }
            }
        }
        Ok(())
    }

    /// Run a single float64 column-major matrix product `C = alpha op(A) B + beta C` on CUDA
    /// (`cublasDgemm_v2`). Useful for benchmarking FP64 throughput on consumer vs data-center GPUs.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f64(
        &self,
        transpose_a: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        lda: usize,
        b: &[f64],
        ldb: usize,
        beta: f64,
        c: &mut [f64],
        ldc: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (a_rows, a_cols) = if transpose_a { (k, m) } else { (m, k) };
        let a_bytes = extent_bytes(a_rows, a_cols, lda, 8)?;
        let b_bytes = extent_bytes(k, n, ldb, 8)?;
        let c_bytes = extent_bytes(m, n, ldc, 8)?;
        if a.len() * 8 < a_bytes || b.len() * 8 < b_bytes || c.len() * 8 < c_bytes {
            return Err(Error("a float64 matrix is shorter than its dimensions".into()));
        }
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let a_elems = (a_cols - 1) * lda + a_rows;
        let b_elems = (n - 1) * ldb + k;
        let c_elems = (n - 1) * ldc + m;

        let a_buf = self.copy_in(&a[..a_elems], a_bytes)?;
        let b_buf = self.copy_in(&b[..b_elems], b_bytes)?;
        let c_buf = if beta != 0.0 {
            self.copy_in(&c[..c_elems], c_bytes)?
        } else {
            let buf = self.alloc(c_bytes)?;
            self.zero_buf(&buf)?;
            buf
        };
        let transa = if transpose_a {
            CUBLAS_OP_T
        } else {
            CUBLAS_OP_N
        };
        // SAFETY: validated column-major device buffers on bound CUDA context.
        let status = unsafe {
            (self.api.cublas.dgemm)(
                self.cublas,
                transa,
                CUBLAS_OP_N,
                to_i32(m, "m")?,
                to_i32(n, "n")?,
                to_i32(k, "k")?,
                &alpha,
                a_buf.as_ptr::<f64>(),
                to_i32(lda, "lda")?,
                b_buf.as_ptr::<f64>(),
                to_i32(ldb, "ldb")?,
                &beta,
                c_buf.as_mut_ptr::<f64>(),
                to_i32(ldc, "ldc")?,
            )
        };
        if status != CUBLAS_STATUS_SUCCESS {
            let _ = self.sync();
            return Err(Error(format!("cublasDgemm failed with status {status}")));
        }
        let mut out = vec![0f64; c_elems];
        self.copy_out(&c_buf, &mut out)?;
        self.sync()?;
        if ldc == m {
            c[..m * n].copy_from_slice(&out[..m * n]);
        } else {
            for j in 0..n {
                let start = j * ldc;
                c[start..start + m].copy_from_slice(&out[start..start + m]);
            }
        }
        Ok(())
    }
}
