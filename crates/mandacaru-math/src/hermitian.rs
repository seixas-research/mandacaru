//! The eigendecomposition of a Hermitian matrix on the threads of the calling context, generic
//! over the real scalar ([`Real`]): at `f32` every plane, product, reflector and rotation is
//! float32.
//!
//! Three stages, each of which gives the same bits on any number of threads because its
//! partition and every sum order are fixed by the dimension of the matrix, never by the width of
//! the pool:
//!
//! 1. **Reduction to a real tridiagonal matrix** by Householder reflectors taken in panels of
//!    [`PANEL`] columns. The matrix-vector product of each reflector divides its rows into fixed
//!    blocks (every row is a sum in column order, whichever task forms it); the trailing matrix is
//!    updated once per panel by four real products ([`multiply`]).
//! 2. **The implicit QL iteration** on the tridiagonal matrix, with the rotations it generates
//!    recorded. They are then applied to the rows of the real eigenvector matrix, which are
//!    independent of each other under rotations of its columns, in tiles of [`TILE`] rows
//!    divided among the tasks.
//! 3. **The back-transformation** by the reflectors, in block reflectors of [`BLOCK`] columns
//!    whose applications are products.
//!
//! The eigenvalues are returned unsorted (the iteration's order) with orthonormal eigenvectors;
//! [`super::linalg::eigen`] orders them, fixes their phases and checks the decomposition.
use crate::gemm::{multiply, MatrixMut, MatrixRef};
use crate::{Error, Real, Result};
use mandacaru_kernels::runtime::run_tasks;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// Reflectors reduced between two updates of the trailing matrix.
const PANEL: usize = 32;
/// Reflectors gathered in one block reflector of the back-transformation.
const BLOCK: usize = 64;
/// Rows of the matrix-vector product one task forms.
const ROW_BLOCK: usize = 256;
/// Rows of the eigenvector matrix rotated together: the lanes of one pass over the rotations.
const TILE: usize = 8;
/// Tiles one task rotates.
const TILES_PER_TASK: usize = 4;
/// Rotations recorded before they are applied to the eigenvectors.
const LOG_LIMIT: usize = 1 << 17;
/// QL iterations allowed per eigenvalue.
const ITERATIONS: usize = 60;

fn zero<T: Real>() -> Complex<T> {
    Complex::new(T::ZERO, T::ZERO)
}

/// The planes of a complex matrix, column-major, `n` rows.
struct Planes<T> {
    re: Vec<T>,
    im: Vec<T>,
}

impl<T: Real> Planes<T> {
    fn zeros(len: usize) -> Self {
        Self {
            re: vec![T::ZERO; len],
            im: vec![T::ZERO; len],
        }
    }
}

/// One plane rotation of the QL iteration: columns `index` and `index + 1`.
#[derive(Clone, Copy)]
struct Rotation<T> {
    index: usize,
    cosine: T,
    sine: T,
}

/// The eigenvalues (the QL iteration's order) and the orthonormal eigenvectors of the Hermitian
/// matrix whose lower triangle is `matrix`, or `None` when the iteration does not converge.
pub(crate) fn decompose<T: Real>(
    matrix: &DMatrix<Complex<T>>,
) -> Result<Option<(DVector<T>, DMatrix<Complex<T>>)>> {
    decompose_with(matrix, false)
}

/// [`decompose`] whose iteration also deflates an off-diagonal element negligible against the
/// norm of the tridiagonal matrix. The test against its two neighbors alone cannot be met where
/// both diagonal elements vanish, as a spectrum symmetric about zero can leave them; the caller
/// takes this only where the other fails, and checks the result.
pub(crate) fn decompose_by_norm<T: Real>(
    matrix: &DMatrix<Complex<T>>,
) -> Result<Option<(DVector<T>, DMatrix<Complex<T>>)>> {
    decompose_with(matrix, true)
}

fn decompose_with<T: Real>(
    matrix: &DMatrix<Complex<T>>,
    by_norm: bool,
) -> Result<Option<(DVector<T>, DMatrix<Complex<T>>)>> {
    let n = matrix.nrows();
    if matrix.ncols() != n {
        return Err(Error::Invalid("a Hermitian matrix must be square".into()));
    }
    if n == 0 {
        return Ok(Some((DVector::zeros(0), DMatrix::zeros(0, 0))));
    }
    if n == 1 {
        return Ok(Some((
            DVector::from_element(1, matrix[(0, 0)].re),
            DMatrix::from_element(1, 1, Complex::new(T::ONE, T::ZERO)),
        )));
    }
    let mut reduction = Reduction::new(matrix);
    reduction.reduce()?;
    let Tridiagonal {
        mut diagonal,
        mut off,
    } = reduction.take_tridiagonal();
    let floor = if by_norm {
        let norm = diagonal.iter().zip(&off).fold(T::ZERO, |norm, (d, e)| {
            let row = d.mag() + e.mag();
            if row > norm {
                row
            } else {
                norm
            }
        });
        T::EPS * norm
    } else {
        T::ZERO
    };
    let Some(mut vectors) = ql_vectors(&mut diagonal, &mut off, floor) else {
        return Ok(None);
    };
    let mut imaginary = vec![T::ZERO; n * n];
    reduction.back_transform(&mut vectors, &mut imaginary)?;
    let eigenvectors = DMatrix::from_fn(n, n, |i, j| {
        Complex::new(vectors[i + n * j], imaginary[i + n * j])
    });
    Ok(Some((DVector::from_vec(diagonal), eigenvectors)))
}

/// The tridiagonal matrix of a reduction.
struct Tridiagonal<T> {
    diagonal: Vec<T>,
    off: Vec<T>,
}

/// The reduction `A = Q T Q^H` of a Hermitian matrix to a real symmetric tridiagonal matrix `T`
/// by `n - 1` reflectors `H_i = I - tau_i v_i v_i^H` (`v_i` is zero above row `i + 1` and one on
/// it), `Q = H_0 H_1 ... H_{n-2}`.
struct Reduction<T> {
    n: usize,
    /// The matrix: whole (both triangles) while it is reduced, with the tails of the reflectors
    /// below the subdiagonal of the columns already reduced.
    a: Planes<T>,
    diagonal: Vec<T>,
    /// `off[i]` couples rows `i` and `i + 1`; `off[n - 1]` is zero.
    off: Vec<T>,
    tau: Vec<Complex<T>>,
}

impl<T: Real> Reduction<T> {
    fn new(matrix: &DMatrix<Complex<T>>) -> Self {
        let n = matrix.nrows();
        let mut re = vec![T::ZERO; n * n];
        let mut im = vec![T::ZERO; n * n];
        for j in 0..n {
            re[j + n * j] = matrix[(j, j)].re;
            for i in j + 1..n {
                let value = matrix[(i, j)];
                re[i + n * j] = value.re;
                im[i + n * j] = value.im;
                re[j + n * i] = value.re;
                im[j + n * i] = -value.im;
            }
        }
        Self {
            n,
            a: Planes { re, im },
            diagonal: vec![T::ZERO; n],
            off: vec![T::ZERO; n],
            tau: vec![zero(); n],
        }
    }

    fn take_tridiagonal(&mut self) -> Tridiagonal<T> {
        Tridiagonal {
            diagonal: std::mem::take(&mut self.diagonal),
            off: std::mem::take(&mut self.off),
        }
    }

    fn reduce(&mut self) -> Result<()> {
        let n = self.n;
        let mut first = 0;
        while first + 1 < n {
            let width = PANEL.min(n - 1 - first);
            self.reduce_panel(first, width)?;
            first += width;
        }
        self.diagonal[n - 1] = self.a.re[(n - 1) + n * (n - 1)];
        Ok(())
    }

    /// The reflectors `first..first + width`, then one update of the trailing matrix by all of
    /// them. The panel's own columns are brought up to date one at a time from the reflectors
    /// before them (`v`, and `w = tau (A v - ...)` with the half-correction that makes the update
    /// `A - v w^H - w v^H` the two-sided application of the reflector).
    fn reduce_panel(&mut self, first: usize, width: usize) -> Result<()> {
        let n = self.n;
        let mut v = Planes::<T>::zeros(n * width);
        let mut w = Planes::<T>::zeros(n * width);
        for t in 0..width {
            let i = first + t;
            let length = n - i;
            // Column `i` of the matrix as the earlier reflectors of this panel leave it.
            let mut x_re = self.a.re[i + n * i..i + n * i + length].to_vec();
            let mut x_im = self.a.im[i + n * i..i + n * i + length].to_vec();
            for q in 0..t {
                let (wr, wi) = (w.re[i + n * q], -w.im[i + n * q]);
                let (vr, vi) = (v.re[i + n * q], -v.im[i + n * q]);
                for r in 0..length {
                    let row = i + r + n * q;
                    x_re[r] -= v.re[row] * wr - v.im[row] * wi + w.re[row] * vr - w.im[row] * vi;
                    x_im[r] -= v.re[row] * wi + v.im[row] * wr + w.re[row] * vi + w.im[row] * vr;
                }
            }
            self.diagonal[i] = x_re[0];
            let (beta, tau) = reflect(&mut x_re[1..], &mut x_im[1..]);
            self.off[i] = beta;
            self.tau[i] = tau;
            // The reflector: one on row `i + 1`, the scaled tail below it.
            v.re[i + 1 + n * t] = T::ONE;
            v.re[i + 2 + n * t..n + n * t].copy_from_slice(&x_re[2..]);
            v.im[i + 2 + n * t..n + n * t].copy_from_slice(&x_im[2..]);
            // w = A v on the trailing matrix as it was when the panel began.
            let rows = length - 1;
            let mut wt_re = vec![T::ZERO; rows];
            let mut wt_im = vec![T::ZERO; rows];
            self.multiply_vector(
                i + 1,
                &v.re[i + 1 + n * t..n + n * t],
                &v.im[i + 1 + n * t..n + n * t],
                &mut wt_re,
                &mut wt_im,
            );
            // Remove what the panel's earlier reflectors have already done to the matrix.
            for q in 0..t {
                for (left, right) in [(&w, &v), (&v, &w)] {
                    let (mut dot_re, mut dot_im) = (T::ZERO, T::ZERO);
                    for r in 0..rows {
                        let row = i + 1 + r + n * q;
                        let (lr, li) = (left.re[row], -left.im[row]);
                        let (xr, xi) = (v.re[i + 1 + r + n * t], v.im[i + 1 + r + n * t]);
                        dot_re += lr * xr - li * xi;
                        dot_im += lr * xi + li * xr;
                    }
                    for r in 0..rows {
                        let row = i + 1 + r + n * q;
                        wt_re[r] -= right.re[row] * dot_re - right.im[row] * dot_im;
                        wt_im[r] -= right.re[row] * dot_im + right.im[row] * dot_re;
                    }
                }
            }
            for r in 0..rows {
                let (re, im) = (wt_re[r], wt_im[r]);
                wt_re[r] = tau.re * re - tau.im * im;
                wt_im[r] = tau.re * im + tau.im * re;
            }
            // alpha = -tau <w, v> / 2, then w += alpha v.
            let (mut dot_re, mut dot_im) = (T::ZERO, T::ZERO);
            for r in 0..rows {
                let (xr, xi) = (v.re[i + 1 + r + n * t], v.im[i + 1 + r + n * t]);
                dot_re += wt_re[r] * xr + wt_im[r] * xi;
                dot_im += wt_re[r] * xi - wt_im[r] * xr;
            }
            let alpha =
                Complex::new(T::constant(-0.5), T::ZERO) * tau * Complex::new(dot_re, dot_im);
            for r in 0..rows {
                let (xr, xi) = (v.re[i + 1 + r + n * t], v.im[i + 1 + r + n * t]);
                w.re[i + 1 + r + n * t] = wt_re[r] + alpha.re * xr - alpha.im * xi;
                w.im[i + 1 + r + n * t] = wt_im[r] + alpha.re * xi + alpha.im * xr;
            }
        }
        self.update_trailing(first + width, width, &v, &w)?;
        // The reflectors' tails stay in the reduced columns for the back-transformation.
        for t in 0..width {
            let column = first + t;
            let (to, from) = (
                column + 2 + n * column..n + n * column,
                column + 2 + n * t..n + n * t,
            );
            self.a.re[to.clone()].copy_from_slice(&v.re[from.clone()]);
            self.a.im[to].copy_from_slice(&v.im[from]);
        }
        Ok(())
    }

    /// `w = A[from.., from..] v` of the whole matrix, divided into blocks of rows. Each element
    /// of `w` adds the products of its row in the order of the columns, whichever task forms it.
    fn multiply_vector(&self, from: usize, v_re: &[T], v_im: &[T], w_re: &mut [T], w_im: &mut [T]) {
        let n = self.n;
        let count = v_re.len();
        let a = &self.a;
        let tasks = w_re
            .chunks_mut(ROW_BLOCK)
            .zip(w_im.chunks_mut(ROW_BLOCK))
            .enumerate()
            .map(|(block, (out_re, out_im))| {
                move || {
                    let first_row = from + block * ROW_BLOCK;
                    let rows = out_re.len();
                    out_re.fill(T::ZERO);
                    out_im.fill(T::ZERO);
                    for c in 0..count {
                        let (vr, vi) = (v_re[c], v_im[c]);
                        let base = first_row + n * (from + c);
                        let column_re = &a.re[base..base + rows];
                        let column_im = &a.im[base..base + rows];
                        for r in 0..rows {
                            out_re[r] += column_re[r] * vr - column_im[r] * vi;
                            out_im[r] += column_re[r] * vi + column_im[r] * vr;
                        }
                    }
                }
            });
        run_tasks(tasks);
    }

    /// `A[from.., from..] -= V W^H + W V^H` for the reflectors `V` (and `W`) of the panel just
    /// reduced, as four products of `m x 2 width` by `2 width x m` real matrices.
    fn update_trailing(
        &mut self,
        from: usize,
        width: usize,
        v: &Planes<T>,
        w: &Planes<T>,
    ) -> Result<()> {
        let n = self.n;
        let m = n - from;
        if m == 0 {
            return Ok(());
        }
        let k = 2 * width;
        // X = [V | W] (m x k) and Y^T = [W | V]^T (k x m), planes of each.
        let mut x = Planes::<T>::zeros(m * k);
        let mut y = Planes::<T>::zeros(k * m);
        for t in 0..width {
            let source = from + n * t..from + n * t + m;
            x.re[m * t..m * (t + 1)].copy_from_slice(&v.re[source.clone()]);
            x.im[m * t..m * (t + 1)].copy_from_slice(&v.im[source.clone()]);
            x.re[m * (width + t)..m * (width + t + 1)].copy_from_slice(&w.re[source.clone()]);
            x.im[m * (width + t)..m * (width + t + 1)].copy_from_slice(&w.im[source.clone()]);
            for (r, row) in source.enumerate() {
                y.re[width + t + k * r] = v.re[row];
                y.im[width + t + k * r] = v.im[row];
                y.re[t + k * r] = w.re[row];
                y.im[t + k * r] = w.im[row];
            }
        }
        let offset = from + n * from;
        let (minus, plus) = (-T::ONE, T::ONE);
        // Re = Xr Yr^T + Xi Yi^T and Im = Xi Yr^T - Xr Yi^T, subtracted from the trailing matrix.
        for (target_is_im, left, right, alpha) in [
            (false, &x.re, &y.re, minus),
            (false, &x.im, &y.im, minus),
            (true, &x.im, &y.re, minus),
            (true, &x.re, &y.im, plus),
        ] {
            let plane = if target_is_im {
                &mut self.a.im
            } else {
                &mut self.a.re
            };
            multiply(
                MatrixRef {
                    values: left,
                    rows: m,
                    columns: k,
                    leading: m,
                },
                MatrixRef {
                    values: right,
                    rows: k,
                    columns: m,
                    leading: k,
                },
                MatrixMut {
                    values: &mut plane[offset..],
                    rows: m,
                    columns: m,
                    leading: n,
                },
                alpha,
                T::ONE,
            )?;
        }
        Ok(())
    }

    /// `X <- Q X` for the planes of a matrix `X` of `n` rows, by the block reflectors
    /// `I - V T V^H` of groups of [`BLOCK`] reflectors, the last group first.
    fn back_transform(&self, x_re: &mut [T], x_im: &mut [T]) -> Result<()> {
        let n = self.n;
        let reflectors = n - 1;
        let (minus, plus) = (-T::ONE, T::ONE);
        let mut starts: Vec<usize> = (0..reflectors).step_by(BLOCK).collect();
        starts.reverse();
        for first in starts {
            let width = BLOCK.min(reflectors - first);
            let rows = n - 1 - first;
            // V (rows x width): one on the diagonal of its block, the stored tails below.
            let mut v = Planes::<T>::zeros(rows * width);
            for t in 0..width {
                v.re[t + rows * t] = T::ONE;
                let from = first + 2 + t + n * (first + t)..n + n * (first + t);
                let to = t + 1 + rows * t..rows * (t + 1);
                v.re[to.clone()].copy_from_slice(&self.a.re[from.clone()]);
                v.im[to].copy_from_slice(&self.a.im[from]);
            }
            let t_factor = self.triangular_factor(first, width, &v, rows);
            // V^H (width x rows), its planes.
            let mut vh = Planes::<T>::zeros(width * rows);
            for t in 0..width {
                for r in 0..rows {
                    vh.re[t + width * r] = v.re[r + rows * t];
                    vh.im[t + width * r] = -v.im[r + rows * t];
                }
            }
            let offset = first + 1;
            // Y = V^H X (width x n).
            let mut y = Planes::<T>::zeros(width * n);
            for (target_is_im, left, right, alpha) in [
                (false, &vh.re, false, plus),
                (false, &vh.im, true, minus),
                (true, &vh.re, true, plus),
                (true, &vh.im, false, plus),
            ] {
                let right_plane: &[T] = if right {
                    &x_im[offset..]
                } else {
                    &x_re[offset..]
                };
                let target = if target_is_im { &mut y.im } else { &mut y.re };
                multiply(
                    MatrixRef {
                        values: left,
                        rows: width,
                        columns: rows,
                        leading: width,
                    },
                    MatrixRef {
                        values: right_plane,
                        rows,
                        columns: n,
                        leading: n,
                    },
                    MatrixMut {
                        values: target,
                        rows: width,
                        columns: n,
                        leading: width,
                    },
                    alpha,
                    T::ONE,
                )?;
            }
            // Z = T Y (width x n).
            let mut z = Planes::<T>::zeros(width * n);
            for (target_is_im, left, right_is_im, alpha) in [
                (false, &t_factor.re, false, plus),
                (false, &t_factor.im, true, minus),
                (true, &t_factor.re, true, plus),
                (true, &t_factor.im, false, plus),
            ] {
                let right_plane = if right_is_im { &y.im } else { &y.re };
                let target = if target_is_im { &mut z.im } else { &mut z.re };
                multiply(
                    MatrixRef {
                        values: left,
                        rows: width,
                        columns: width,
                        leading: width,
                    },
                    MatrixRef {
                        values: right_plane,
                        rows: width,
                        columns: n,
                        leading: width,
                    },
                    MatrixMut {
                        values: target,
                        rows: width,
                        columns: n,
                        leading: width,
                    },
                    alpha,
                    T::ONE,
                )?;
            }
            // X -= V Z on the rows the reflectors act on.
            for (target_is_im, left, right_is_im, alpha) in [
                (false, &v.re, false, minus),
                (false, &v.im, true, plus),
                (true, &v.re, true, minus),
                (true, &v.im, false, minus),
            ] {
                let right_plane = if right_is_im { &z.im } else { &z.re };
                let target: &mut [T] = if target_is_im {
                    &mut x_im[offset..]
                } else {
                    &mut x_re[offset..]
                };
                multiply(
                    MatrixRef {
                        values: left,
                        rows,
                        columns: width,
                        leading: rows,
                    },
                    MatrixRef {
                        values: right_plane,
                        rows: width,
                        columns: n,
                        leading: width,
                    },
                    MatrixMut {
                        values: target,
                        rows,
                        columns: n,
                        leading: n,
                    },
                    alpha,
                    T::ONE,
                )?;
            }
        }
        Ok(())
    }

    /// The upper triangular `T` (`width x width`, planes) with `H_first ... H_{first + width - 1}
    /// = I - V T V^H`: column `i` is `-tau_i T[..i, ..i] V[.., ..i]^H v_i` above the diagonal and
    /// `tau_i` on it.
    fn triangular_factor(
        &self,
        first: usize,
        width: usize,
        v: &Planes<T>,
        rows: usize,
    ) -> Planes<T> {
        let mut t = vec![zero::<T>(); width * width];
        for i in 0..width {
            let tau = self.tau[first + i];
            t[i + width * i] = tau;
            if tau == zero() {
                continue;
            }
            let mut column = vec![zero::<T>(); i];
            for (j, entry) in column.iter_mut().enumerate() {
                let mut sum = zero::<T>();
                for r in i..rows {
                    let left = Complex::new(v.re[r + rows * j], -v.im[r + rows * j]);
                    let right = Complex::new(v.re[r + rows * i], v.im[r + rows * i]);
                    sum += left * right;
                }
                *entry = -tau * sum;
            }
            for j in 0..i {
                let mut sum = zero::<T>();
                for l in j..i {
                    sum += t[j + width * l] * column[l];
                }
                t[j + width * i] = sum;
            }
        }
        Planes {
            re: t.iter().map(|z| z.re).collect(),
            im: t.iter().map(|z| z.im).collect(),
        }
    }
}

/// The reflector that reduces a column to `(beta, 0, ..., 0)` with `beta` real. The first
/// element of the planes `re` and `im` is `alpha`, the rest is the tail, scaled in place to the
/// reflector's (whose leading element is one). Returns `beta` and `tau`, with
/// `H = I - tau v v^H` and `H^H (alpha, tail) = (beta, 0)`; `alpha` is left as it was.
fn reflect<T: Real>(re: &mut [T], im: &mut [T]) -> (T, Complex<T>) {
    let (alpha_re, alpha_im) = (re[0], im[0]);
    let norm = re[1..]
        .iter()
        .zip(&im[1..])
        .fold(T::ZERO, |acc: T, (&a, &b)| acc.hyp(a).hyp(b));
    if norm == T::ZERO && alpha_im == T::ZERO {
        return (alpha_re, zero());
    }
    let magnitude = alpha_re.hyp(alpha_im).hyp(norm);
    let beta = -magnitude.copy_sign(alpha_re);
    let tau = Complex::new((beta - alpha_re) / beta, -alpha_im / beta);
    let scale = Complex::new(T::ONE, T::ZERO) / Complex::new(alpha_re - beta, alpha_im);
    for (a, b) in re[1..].iter_mut().zip(im[1..].iter_mut()) {
        let value = Complex::new(*a, *b) * scale;
        *a = value.re;
        *b = value.im;
    }
    (beta, tau)
}

/// The eigenvalues of the real tridiagonal matrix (`diagonal`, `off`) in place, and its
/// eigenvectors as the columns of a real `n x n` column-major matrix, by the implicit QL
/// iteration with Wilkinson shifts; `None` when an eigenvalue does not converge in
/// [`ITERATIONS`] iterations. An off-diagonal element no larger than `floor` is also taken as zero.
fn ql_vectors<T: Real>(diagonal: &mut [T], off: &mut [T], floor: T) -> Option<Vec<T>> {
    let n = diagonal.len();
    let tiles = n.div_ceil(TILE);
    let two = T::constant(2.);
    // Tile `t` holds rows `TILE t..TILE (t + 1)` of the eigenvector matrix, lane-interleaved:
    // element `(row, column)` is at `(t n + column) TILE + lane`.
    let mut storage = vec![T::ZERO; tiles * n * TILE];
    for row in 0..n {
        storage[((row / TILE) * n + row) * TILE + row % TILE] = T::ONE;
    }
    // The QL iteration records a few `n^2` rotations in all: the log starts at `4 n^2` (up to the
    // flush threshold, which bounds it) and a rarer longer one only grows it, so a small matrix
    // does not hold the room of a large one. Its rotations then take at most six complex
    // `n x n` matrices (at float64), which is what the callers' reservations for an eigensolve
    // have room for (the flush threshold's 3 MB is that at `n = 181`).
    let mut log: Vec<Rotation<T>> = Vec::with_capacity((4 * n * n).min(LOG_LIMIT) + n);
    for l in 0..n {
        let mut iterations = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let scale = diagonal[m].mag() + diagonal[m + 1].mag();
                if off[m].mag() <= T::EPS * scale
                    || off[m].mag() <= T::TINY
                    || off[m].mag() <= floor
                {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            if iterations == ITERATIONS {
                return None;
            }
            iterations += 1;
            let mut g = (diagonal[l + 1] - diagonal[l]) / (two * off[l]);
            let mut r = g.hyp(T::ONE);
            g = diagonal[m] - diagonal[l] + off[l] / (g + if g >= T::ZERO { r } else { -r });
            let (mut s, mut c, mut p) = (T::ONE, T::ONE, T::ZERO);
            let mut i = m;
            let mut broke = false;
            while i > l {
                i -= 1;
                let f = s * off[i];
                let b = c * off[i];
                r = f.hyp(g);
                off[i + 1] = r;
                if r == T::ZERO {
                    diagonal[i + 1] -= p;
                    off[m] = T::ZERO;
                    broke = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = diagonal[i + 1] - p;
                r = (diagonal[i] - g) * s + two * c * b;
                p = s * r;
                diagonal[i + 1] = g + p;
                g = c * r - b;
                log.push(Rotation {
                    index: i,
                    cosine: c,
                    sine: s,
                });
            }
            if log.len() >= LOG_LIMIT {
                rotate_tiles(&mut storage, n, &log);
                log.clear();
            }
            if broke {
                continue;
            }
            diagonal[l] -= p;
            off[l] = g;
            off[m] = T::ZERO;
        }
    }
    rotate_tiles(&mut storage, n, &log);
    let mut vectors = vec![T::ZERO; n * n];
    for (tile, block) in storage.chunks_exact(n * TILE).enumerate() {
        let lanes = TILE.min(n - tile * TILE);
        for column in 0..n {
            vectors[tile * TILE + n * column..tile * TILE + lanes + n * column]
                .copy_from_slice(&block[column * TILE..column * TILE + lanes]);
        }
    }
    Some(vectors)
}

/// Applies the recorded rotations, in order, to every tile of the eigenvector matrix. A row is
/// rotated by its own elements alone, so the tiles are independent and any division of them
/// among tasks gives the same bits.
fn rotate_tiles<T: Real>(storage: &mut [T], n: usize, log: &[Rotation<T>]) {
    if log.is_empty() {
        return;
    }
    let tasks = storage.chunks_mut(TILES_PER_TASK * n * TILE).map(|chunk| {
        move || {
            for tile in chunk.chunks_exact_mut(n * TILE) {
                for rotation in log {
                    let at = rotation.index * TILE;
                    let (head, tail) = tile[at..at + 2 * TILE].split_at_mut(TILE);
                    let (c, s) = (rotation.cosine, rotation.sine);
                    for lane in 0..TILE {
                        let a = head[lane];
                        let f = tail[lane];
                        tail[lane] = s * a + c * f;
                        head[lane] = c * a - s * f;
                    }
                }
            }
        }
    });
    run_tasks(tasks);
}
