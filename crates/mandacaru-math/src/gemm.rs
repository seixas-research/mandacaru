//! Checked column-major multiplication, including padded grid tiles.
//! Platform math kernels execute on the calling thread; they never change
//! a process-wide thread setting or introduce a second scientific engine.
use crate::{Error, Result};
use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut};
use num_complex::{Complex32, Complex64};

/// Hermitian Gram matrix of column-major complex samples, with no adjoint copy.
pub fn complex_gram(
    values: &[Complex64],
    rows: usize,
    columns: usize,
    scale: f64,
) -> Result<DMatrix<Complex64>> {
    validate(values.len(), rows, columns, rows)?;
    if rows == 0 || columns == 0 || !scale.is_finite() {
        return Err(Error::Invalid(
            "invalid complex Gram dimensions or scale".into(),
        ));
    }
    let mut out = DMatrix::zeros(columns, columns);
    let input = DMatrixView::from_slice(values, rows, columns);
    for i in 0..columns {
        for j in i..columns {
            let value = input.column(i).dotc(&input.column(j)) * scale;
            out[(i, j)] = value;
            out[(j, i)] = value.conj();
        }
    }
    Ok(out)
}

/// Float32-input variant of [`complex_gram`], accumulating inner products in `Complex64` without
/// allocating a `Complex64` copy of the input.
pub fn complex_gram_f32(
    values: &[Complex32],
    rows: usize,
    columns: usize,
    scale: f64,
) -> Result<DMatrix<Complex64>> {
    validate(values.len(), rows, columns, rows)?;
    if rows == 0 || columns == 0 || !scale.is_finite() {
        return Err(Error::Invalid(
            "invalid complex Gram dimensions or scale".into(),
        ));
    }
    let mut out = DMatrix::zeros(columns, columns);
    for i in 0..columns {
        let col_i = &values[i * rows..(i + 1) * rows];
        for j in i..columns {
            let col_j = &values[j * rows..(j + 1) * rows];
            let mut sum = Complex64::new(0., 0.);
            for (&a, &b) in col_i.iter().zip(col_j) {
                let ca = Complex64::new(f64::from(a.re), f64::from(a.im));
                let cb = Complex64::new(f64::from(b.re), f64::from(b.im));
                sum += ca.conj() * cb;
            }
            let value = sum * scale;
            out[(i, j)] = value;
            out[(j, i)] = value.conj();
        }
    }
    Ok(out)
}

/// `op(A) B` for complex column-major matrices, `op` the identity or (with `adjoint`) the
/// conjugate transpose, by four real products of the real and imaginary planes (the platform
/// `multiply`): a complex matrix product in nalgebra's generic loops is several times slower.
pub fn complex_product(
    a: DMatrixView<'_, Complex64>,
    adjoint: bool,
    b: DMatrixView<'_, Complex64>,
) -> Result<DMatrix<Complex64>> {
    let (rows, inner) = if adjoint {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    let columns = b.ncols();
    if inner != b.nrows() {
        return Err(Error::Invalid(
            "complex matrix product dimensions disagree".into(),
        ));
    }
    if rows == 0 || columns == 0 || inner == 0 {
        return Ok(DMatrix::zeros(rows, columns));
    }
    // The planes of `op(A)` (`rows x inner`) and of `B` (`inner x columns`), column-major.
    // Packed in the order `a` is stored (column by column), whichever way it is read.
    let mut left = [vec![0.; rows * inner], vec![0.; rows * inner]];
    for column in 0..a.ncols() {
        for row in 0..a.nrows() {
            let (i, j, value) = if adjoint {
                (column, row, a[(row, column)].conj())
            } else {
                (row, column, a[(row, column)])
            };
            left[0][i + rows * j] = value.re;
            left[1][i + rows * j] = value.im;
        }
    }
    let mut right = [vec![0.; inner * columns], vec![0.; inner * columns]];
    for j in 0..columns {
        for i in 0..inner {
            let value = b[(i, j)];
            right[0][i + inner * j] = value.re;
            right[1][i + inner * j] = value.im;
        }
    }
    let mut planes = [vec![0.; rows * columns], vec![0.; rows * columns]];
    // Re = Ar Br - Ai Bi, Im = Ar Bi + Ai Br.
    for (plane, l, r, alpha) in [(0, 0, 0, 1.), (0, 1, 1, -1.), (1, 0, 1, 1.), (1, 1, 0, 1.)] {
        multiply(
            MatrixRef {
                values: &left[l],
                rows,
                columns: inner,
                leading: rows,
            },
            MatrixRef {
                values: &right[r],
                rows: inner,
                columns,
                leading: inner,
            },
            MatrixMut {
                values: &mut planes[plane],
                rows,
                columns,
                leading: rows,
            },
            alpha,
            1.,
        )?;
    }
    Ok(DMatrix::from_fn(rows, columns, |i, j| {
        Complex64::new(planes[0][i + rows * j], planes[1][i + rows * j])
    }))
}

pub struct MatrixRef<'a> {
    pub values: &'a [f64],
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}
pub struct MatrixMut<'a> {
    pub values: &'a mut [f64],
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}
fn validate(length: usize, rows: usize, columns: usize, leading: usize) -> Result<()> {
    let size = if rows == 0 || columns == 0 {
        0
    } else {
        (columns - 1)
            .checked_mul(leading)
            .and_then(|n| n.checked_add(rows))
            .ok_or(Error::Overflow)?
    };
    if leading < rows || size > length {
        return Err(Error::Invalid(
            "matrix multiplication storage disagrees with its dimensions and leading stride".into(),
        ));
    }
    Ok(())
}
pub fn multiply(
    a: MatrixRef<'_>,
    b: MatrixRef<'_>,
    c: MatrixMut<'_>,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    #[cfg(target_os = "macos")]
    let mut c = c;
    validate(a.values.len(), a.rows, a.columns, a.leading)?;
    validate(b.values.len(), b.rows, b.columns, b.leading)?;
    validate(c.values.len(), c.rows, c.columns, c.leading)?;
    if a.columns != b.rows
        || c.rows != a.rows
        || c.columns != b.columns
        || !alpha.is_finite()
        || !beta.is_finite()
    {
        return Err(Error::Invalid(
            "matrix multiplication dimensions or scale factors disagree".into(),
        ));
    }
    if c.rows == 0 || c.columns == 0 {
        return Ok(());
    }
    if a.columns == 0 {
        for column in 0..c.columns {
            for row in 0..c.rows {
                let value = &mut c.values[row + column * c.leading];
                *value = if beta == 0. { 0. } else { *value * beta };
            }
        }
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    if accelerate::multiply(&a, &b, &mut c, alpha, beta) {
        return Ok(());
    }
    let left = DMatrixView::from_slice_with_strides(a.values, a.rows, a.columns, 1, a.leading);
    let right = DMatrixView::from_slice_with_strides(b.values, b.rows, b.columns, 1, b.leading);
    let mut result =
        DMatrixViewMut::from_slice_with_strides_mut(c.values, c.rows, c.columns, 1, c.leading);
    result.gemm(alpha, &left, &right, beta);
    Ok(())
}

#[cfg(target_os = "macos")]
mod accelerate {
    use super::*;
    use std::{
        ffi::{c_char, c_int, c_uint, c_void},
        sync::OnceLock,
    };
    type Gemm = unsafe extern "C" fn(
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f64,
        *const f64,
        c_int,
        *const f64,
        c_int,
        f64,
        *mut f64,
        c_int,
    );
    type SetThreads = unsafe extern "C" fn(c_uint) -> c_int;
    type GetThreads = unsafe extern "C" fn() -> c_uint;
    struct Functions {
        gemm: Gemm,
        set: SetThreads,
        get: GetThreads,
    }
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {}
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    static FUNCTIONS: OnceLock<Option<Functions>> = OnceLock::new();
    fn functions() -> Option<&'static Functions> {
        FUNCTIONS
            .get_or_init(|| {
                // Darwin's RTLD_DEFAULT searches the linked system framework.
                // Runtime lookup preserves the package's deployment target on
                // systems predating the per-thread BLAS policy API.
                let handle = (-2isize) as *mut c_void;
                // SAFETY: fixed, NUL-terminated SDK symbol names; no library is
                // unloaded. The NEWLAPACK symbol has the 32-bit integer ABI.
                let (gemm, set, get) = unsafe {
                    (
                        dlsym(handle, c"cblas_dgemm$NEWLAPACK".as_ptr()),
                        dlsym(handle, c"BLASSetThreading".as_ptr()),
                        dlsym(handle, c"BLASGetThreading".as_ptr()),
                    )
                };
                if gemm.is_null() || set.is_null() || get.is_null() {
                    return None;
                }
                // SAFETY: signatures match cblas_new.h and thread_api.h in the
                // platform SDK. All pointers were checked and remain valid.
                Some(unsafe {
                    Functions {
                        gemm: std::mem::transmute::<*mut c_void, Gemm>(gemm),
                        set: std::mem::transmute::<*mut c_void, SetThreads>(set),
                        get: std::mem::transmute::<*mut c_void, GetThreads>(get),
                    }
                })
            })
            .as_ref()
    }
    struct Restore<'a> {
        functions: &'a Functions,
        previous: c_uint,
    }
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            // SAFETY: restores the model returned for this same calling thread.
            unsafe {
                (self.functions.set)(self.previous);
            }
        }
    }
    pub(super) fn multiply(
        a: &MatrixRef<'_>,
        b: &MatrixRef<'_>,
        c: &mut MatrixMut<'_>,
        alpha: f64,
        beta: f64,
    ) -> bool {
        let Some(functions) = functions() else {
            return false;
        };
        let sizes = [
            a.rows, b.columns, a.columns, a.leading, b.leading, c.leading,
        ];
        let mut abi = [0i32; 6];
        for (to, &from) in abi.iter_mut().zip(&sizes) {
            let Ok(size) = i32::try_from(from) else {
                return false;
            };
            *to = size;
        }
        // SAFETY: the API reads and changes only this calling thread's model.
        let previous = unsafe { (functions.get)() };
        if unsafe { (functions.set)(1) } != 0 {
            return false;
        }
        let _restore = Restore {
            functions,
            previous,
        };
        // SAFETY: the public wrapper checked every storage extent and matrix
        // dimension. Column-major views use unit row stride and the supplied
        // leading dimensions; Rust borrows guarantee disjoint mutable output.
        // BLAS runs single-threaded and the prior policy is restored on return.
        unsafe {
            (functions.gemm)(
                102,
                111,
                111,
                abi[0],
                abi[1],
                abi[2],
                alpha,
                a.values.as_ptr(),
                abi[3],
                b.values.as_ptr(),
                abi[4],
                beta,
                c.values.as_mut_ptr(),
                abi[5],
            );
        }
        true
    }
    #[cfg(test)]
    #[test]
    fn calling_thread_policy_is_restored() {
        if let Some(f) = functions() {
            eprintln!("Using the system GEMM with a calling-thread BLAS policy");
            let previous = unsafe { (f.get)() };
            let mut output = [0.];
            super::multiply(
                MatrixRef {
                    values: &[2.],
                    rows: 1,
                    columns: 1,
                    leading: 1,
                },
                MatrixRef {
                    values: &[3.],
                    rows: 1,
                    columns: 1,
                    leading: 1,
                },
                MatrixMut {
                    values: &mut output,
                    rows: 1,
                    columns: 1,
                    leading: 1,
                },
                1.,
                0.,
            )
            .unwrap();
            assert_eq!(output, [6.]);
            assert_eq!(unsafe { (f.get)() }, previous);
        }
    }
}
