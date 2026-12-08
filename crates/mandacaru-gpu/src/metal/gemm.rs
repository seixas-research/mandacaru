//! Float32 matrix products on the device, by Metal Performance Shaders.
//!
//! The request is column-major (`C = alpha op(A) B + beta C`); the shaders are row-major. A
//! column-major `r x c` matrix with leading dimension `ld` is the row-major `c x r` matrix with
//! rows of `ld` numbers, so the product is formed as `C^T = alpha B^T op(A)^T + beta C^T` in the
//! shaders' terms, with no copy or transposition of any operand.
use super::{Buf, Device, Lease};
use crate::{Error, GemmJob, Result};
use objc2::rc::Retained;
use objc2::AllocAnyThread;
use objc2_metal_performance_shaders::{
    MPSDataType, MPSMatrix, MPSMatrixDescriptor, MPSMatrixMultiplication,
};
use std::collections::HashMap;
use std::sync::Mutex;

/// What a product kernel is made for: the transposition of the left factor, the result's and
/// interior extents and the two scale factors (as bits, so that the key is exact).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ProductKey {
    transpose_left: bool,
    result_rows: usize,
    result_columns: usize,
    interior: usize,
    alpha: u32,
    beta: u32,
}

/// The product kernels made so far, one per [`ProductKey`]: a kernel is made once per shape and
/// reused by every later product of it (a `Retained` kernel is used only under the device gate).
pub(crate) type Kernels = Mutex<HashMap<ProductKey, Retained<MPSMatrixMultiplication>>>;

/// The most kernels kept: a calculation uses a handful of shapes, and the table is emptied past
/// this rather than grown without bound.
const KERNEL_LIMIT: usize = 256;

/// Bytes of a float32 matrix `rows x columns` with `leading` entries between the starts of
/// consecutive columns.
fn extent(rows: usize, columns: usize, leading: usize) -> Result<usize> {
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
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error("a matrix is too large".into()))
}

struct Prepared<'d> {
    a: Lease<'d>,
    b: Lease<'d>,
    c: Lease<'d>,
    staged: bool,
}

impl Device {
    /// Whether the shaders take this product as laid out: every extent positive, the operands'
    /// leading dimensions at least their rows and whole 16-byte rows in the shaders' row-major
    /// view. A product that fails is run by the host's float32 product; the rule looks at the
    /// shape and strides alone, so the route of a product never depends on anything else.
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

    /// Runs the products in order in one command, so that a batch of small products pays the
    /// cost of a submission once. Every product is `C = alpha op(A) B + beta C` of float32
    /// column-major matrices.
    pub fn gemm_f32(&self, jobs: &mut [GemmJob<'_>]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut prepared = Vec::with_capacity(jobs.len());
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
            let a_bytes = extent(job.a.rows, job.a.columns, job.a.leading)?;
            let b_bytes = extent(job.b.rows, job.b.columns, job.b.leading)?;
            let c_bytes = extent(job.c.rows, job.c.columns, job.c.leading)?;
            if job.a.source.as_slice().len() * 4 < a_bytes
                || job.b.source.as_slice().len() * 4 < b_bytes
                || job.c.target.as_slice().len() * 4 < c_bytes
            {
                return Err(Error("a matrix is shorter than its dimensions".into()));
            }
            // The shaders check a matrix against `rows x rowBytes` of its row-major view, which is
            // the whole last column's padding of the column-major one: buffers are padded to it.
            let whole = |columns: usize, leading: usize| columns * leading * 4;
            let a = self.bind_source(&job.a.source, whole(job.a.columns, job.a.leading))?;
            let b = self.bind_source(&job.b.source, whole(job.b.columns, job.b.leading))?;
            let (c, staged) = self.bind_target(
                &job.c.target,
                whole(job.c.columns, job.c.leading),
                job.beta != 0.,
            )?;
            prepared.push(Prepared { a, b, c, staged });
        }
        let descriptor = |rows: usize, columns: usize, leading: usize| {
            // SAFETY: a plain descriptor of the given extents; the system validates nothing here.
            unsafe {
                MPSMatrixDescriptor::matrixDescriptorWithRows_columns_rowBytes_dataType(
                    rows,
                    columns,
                    leading * 4,
                    MPSDataType::Float32,
                )
            }
        };
        let matrix = |buffer: &Buf, descriptor: &MPSMatrixDescriptor| -> Retained<MPSMatrix> {
            // SAFETY: the buffer is live (kept in `prepared` until the command completes) and holds
            // at least the extent the descriptor declares (checked above).
            unsafe { MPSMatrix::initWithBuffer_descriptor(MPSMatrix::alloc(), buffer, descriptor) }
        };
        self.submit(|command| {
            for (job, bound) in jobs.iter().zip(&prepared) {
                // Row-major views: A' is `a.columns x a.rows`, B' is `b.columns x b.rows`, C' is
                // `c.columns x c.rows`; the product is C' = B' op'(A').
                let left = matrix(&bound.b, &descriptor(job.b.columns, job.b.rows, job.b.leading));
                let right = matrix(&bound.a, &descriptor(job.a.columns, job.a.rows, job.a.leading));
                let result = matrix(&bound.c, &descriptor(job.c.columns, job.c.rows, job.c.leading));
                let (m, k) = if job.transpose_a {
                    (job.a.columns, job.a.rows)
                } else {
                    (job.a.rows, job.a.columns)
                };
                // The kernel of this shape and scale pair, made once and kept. The dimensions were
                // checked against the matrices above; the shaders read `left` and `right` and
                // write `result` only inside the extents declared. MPS takes its scale factors as
                // doubles (an exact widening of the float32 values).
                let key = ProductKey {
                    transpose_left: job.transpose_a,
                    result_rows: job.c.columns,
                    result_columns: m,
                    interior: k,
                    alpha: job.alpha.to_bits(),
                    beta: job.beta.to_bits(),
                };
                let mut made = self
                    .products
                    .lock()
                    .map_err(|_| Error("the kernel table lock was poisoned".into()))?;
                if made.len() >= KERNEL_LIMIT && !made.contains_key(&key) {
                    made.clear();
                }
                let kernel = made
                    .entry(key)
                    .or_insert_with(|| {
                            // SAFETY: a plain kernel of the given extents on this device.
                            unsafe {
                                MPSMatrixMultiplication::initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta(
                                    MPSMatrixMultiplication::alloc(),
                                    &self.device,
                                    false,
                                    job.transpose_a,
                                    job.c.columns,
                                    m,
                                    k,
                                    f64::from(job.alpha),
                                    f64::from(job.beta),
                                )
                            }
                    })
                    .clone();
                drop(made);
                // SAFETY: the matrices belong to this device and stay alive until the command
                // completes (`submit` waits before it returns).
                unsafe {
                    kernel.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix(
                        command, &left, &right, &result,
                    );
                }
            }
            Ok(())
        })?;
        for (job, bound) in jobs.iter_mut().zip(&prepared) {
            Device::finish_columns(
                &bound.c,
                &mut job.c.target,
                bound.staged,
                (job.c.rows, job.c.columns, job.c.leading),
            );
        }
        Ok(())
    }
}
