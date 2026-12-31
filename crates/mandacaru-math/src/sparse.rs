//! Compressed sparse matrix formats (`Csc`, `Csr`, atom-block `Bsr`, and real-space lattice
//! `LatticeSparse`) for localized `NAO` Hamiltonians, overlaps, density matrices, and PEXSI.
//!
//! All storage is `float64`-first and tracks allocations against [`Context`] when built through
//! budgeted constructors.

use crate::{invalid, Context, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Trait for scalar values stored in sparse linear-algebra containers (`f64` and `Complex<f64>`).
pub trait SparseScalar:
    Copy + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static
{
    fn zero() -> Self;
    fn is_zero(self) -> bool;
    fn add_assign(&mut self, rhs: Self);
    fn mul(self, rhs: Self) -> Self;
    fn conj(self) -> Self;
    fn abs_sq(self) -> f64;
}

impl SparseScalar for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline]
    fn conj(self) -> Self {
        self
    }
    #[inline]
    fn abs_sq(self) -> f64 {
        self * self
    }
}

impl SparseScalar for Complex<f64> {
    #[inline]
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }
    #[inline]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }
    #[inline]
    fn abs_sq(self) -> f64 {
        self.norm_sqr()
    }
}

/// Compressed Sparse Column (CSC) matrix with sorted row indices per column.
#[derive(Clone, Debug)]
pub struct Csc<T: SparseScalar> {
    pub nrows: usize,
    pub ncols: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<T>,
}

impl<T: SparseScalar> Csc<T> {
    /// Creates an empty `nrows x ncols` CSC matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            col_ptr: vec![0; ncols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Approximate heap bytes of the CSC arrays.
    pub fn memory_bytes(&self) -> usize {
        (self.col_ptr.len() + self.row_idx.len()) * std::mem::size_of::<usize>()
            + self.values.len() * std::mem::size_of::<T>()
    }

    /// Reserves memory matching this matrix from `ctx`.
    pub fn reserve(&self, ctx: &Context) -> Result<Reservation> {
        ctx.reserve(self.memory_bytes())
    }

    /// Builds a CSC matrix from `(row, col, value)` triplets, summing duplicate entries and
    /// dropping exact zeros.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: impl IntoIterator<Item = (usize, usize, T)>,
    ) -> Result<Self> {
        let mut cols: Vec<Vec<(usize, T)>> = vec![Vec::new(); ncols];
        for (r, c, v) in triplets {
            if r >= nrows || c >= ncols {
                return Err(invalid(format!(
                    "sparse triplet ({r}, {c}) out of bounds for {nrows}x{ncols} matrix"
                )));
            }
            if !v.is_zero() {
                cols[c].push((r, v));
            }
        }
        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);
        for mut col in cols {
            col.sort_unstable_by_key(|&(r, _)| r);
            let mut idx = 0;
            while idx < col.len() {
                let r = col[idx].0;
                let mut acc = col[idx].1;
                idx += 1;
                while idx < col.len() && col[idx].0 == r {
                    acc.add_assign(col[idx].1);
                    idx += 1;
                }
                if !acc.is_zero() {
                    row_idx.push(r);
                    values.push(acc);
                }
            }
            col_ptr.push(row_idx.len());
        }
        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Builds a CSC matrix from a dense matrix, keeping entries with `|v| > tol` (or diagonal
    /// entries when `keep_diagonal` is true).
    pub fn from_dense(dense: &DMatrix<T>, tol: f64, keep_diagonal: bool) -> Self {
        let (nrows, ncols) = dense.shape();
        let tol2 = tol * tol;
        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);
        for c in 0..ncols {
            for r in 0..nrows {
                let v = dense[(r, c)];
                if (keep_diagonal && r == c) || v.abs_sq() > tol2 {
                    row_idx.push(r);
                    values.push(v);
                }
            }
            col_ptr.push(row_idx.len());
        }
        Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Converts to a dense `DMatrix`.
    pub fn to_dense(&self) -> DMatrix<T> {
        let mut out = DMatrix::from_element(self.nrows, self.ncols, T::zero());
        for c in 0..self.ncols {
            for idx in self.col_ptr[c]..self.col_ptr[c + 1] {
                out[(self.row_idx[idx], c)] = self.values[idx];
            }
        }
        out
    }

    /// Looks up entry `(row, col)` via binary search (`O(log nnz_col)`).
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> T {
        let start = self.col_ptr[col];
        let end = self.col_ptr[col + 1];
        match self.row_idx[start..end].binary_search(&row) {
            Ok(pos) => self.values[start + pos],
            Err(_) => T::zero(),
        }
    }

    /// Sparse matrix-vector product `y = A * x`.
    pub fn spmv(&self, x: &[T]) -> Result<Vec<T>> {
        if x.len() != self.ncols {
            return Err(invalid("spmv vector length mismatch"));
        }
        let mut y = vec![T::zero(); self.nrows];
        for (c, &xc) in x.iter().enumerate() {
            if xc.is_zero() {
                continue;
            }
            for idx in self.col_ptr[c]..self.col_ptr[c + 1] {
                y[self.row_idx[idx]].add_assign(self.values[idx].mul(xc));
            }
        }
        Ok(y)
    }

    /// Converts CSC to CSR (Compressed Sparse Row).
    pub fn to_csr(&self) -> Csr<T> {
        let mut counts = vec![0usize; self.nrows];
        for &r in &self.row_idx {
            counts[r] += 1;
        }
        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        row_ptr.push(0);
        for &c in &counts {
            row_ptr.push(row_ptr.last().copied().unwrap_or(0) + c);
        }
        let mut col_idx = vec![0usize; self.nnz()];
        let mut values = vec![T::zero(); self.nnz()];
        let mut cursor = row_ptr[..self.nrows].to_vec();
        for c in 0..self.ncols {
            for idx in self.col_ptr[c]..self.col_ptr[c + 1] {
                let r = self.row_idx[idx];
                let dst = cursor[r];
                col_idx[dst] = c;
                values[dst] = self.values[idx];
                cursor[r] += 1;
            }
        }
        Csr {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Computes `Tr(A^T B) = sum_{i,j} A_{ij} B_{ij}` in `O(nnz(A) + nnz(B))` via merge-join
    /// over sorted column slices (exact for symmetric matrices: `Tr(A B)`).
    pub fn frobenius_dot(&self, other: &Self) -> Result<T> {
        if self.nrows != other.nrows || self.ncols != other.ncols {
            return Err(invalid("sparse frobenius_dot dimension mismatch"));
        }
        let mut total = T::zero();
        for c in 0..self.ncols {
            let (mut i, i_end) = (self.col_ptr[c], self.col_ptr[c + 1]);
            let (mut j, j_end) = (other.col_ptr[c], other.col_ptr[c + 1]);
            while i < i_end && j < j_end {
                let ri = self.row_idx[i];
                let rj = other.row_idx[j];
                if ri == rj {
                    total.add_assign(self.values[i].mul(other.values[j]));
                    i += 1;
                    j += 1;
                } else if ri < rj {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }
        Ok(total)
    }
}

impl Csc<f64> {
    /// Builds the union sparsity pattern of two symmetric real CSC matrices as a symmetric
    /// pattern (preserving all `(r, c)` and `(c, r)` entries plus diagonal).
    pub fn union_pattern(a: &Self, b: &Self) -> Result<Self> {
        if a.nrows != b.nrows || a.ncols != b.ncols || a.nrows != a.ncols {
            return Err(invalid(
                "union_pattern expects square matrices of equal dimension",
            ));
        }
        let n = a.nrows;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (c, col) in adj.iter_mut().enumerate() {
            col.push(c);
        }
        for mat in [a, b] {
            for c in 0..n {
                for idx in mat.col_ptr[c]..mat.col_ptr[c + 1] {
                    let r = mat.row_idx[idx];
                    adj[c].push(r);
                    adj[r].push(c);
                }
            }
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for mut col in adj {
            col.sort_unstable();
            col.dedup();
            row_idx.extend_from_slice(&col);
            col_ptr.push(row_idx.len());
        }
        let nnz = row_idx.len();
        Ok(Self {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values: vec![0.0; nnz],
        })
    }

    /// Evaluates `z * self - other` on the union pattern `pattern`, returning complex values
    /// aligned with `pattern.row_idx` / `pattern.col_ptr`.
    pub fn combine_complex(
        &self,
        other: &Self,
        pattern: &Self,
        z: Complex<f64>,
    ) -> Result<Csc<Complex<f64>>> {
        let n = pattern.nrows;
        if self.nrows != n || other.nrows != n || self.ncols != n || other.ncols != n {
            return Err(invalid("combine_complex dimension mismatch"));
        }
        let mut values = vec![Complex::new(0.0, 0.0); pattern.nnz()];
        for c in 0..n {
            let p_start = pattern.col_ptr[c];
            let p_end = pattern.col_ptr[c + 1];
            let p_rows = &pattern.row_idx[p_start..p_end];
            // Scatter z * self[:, c]
            let mut p_cursor = 0usize;
            for idx in self.col_ptr[c]..self.col_ptr[c + 1] {
                let r = self.row_idx[idx];
                while p_cursor < p_rows.len() && p_rows[p_cursor] < r {
                    p_cursor += 1;
                }
                if p_cursor < p_rows.len() && p_rows[p_cursor] == r {
                    values[p_start + p_cursor] += z * self.values[idx];
                }
            }
            // Subtract other[:, c]
            p_cursor = 0;
            for idx in other.col_ptr[c]..other.col_ptr[c + 1] {
                let r = other.row_idx[idx];
                while p_cursor < p_rows.len() && p_rows[p_cursor] < r {
                    p_cursor += 1;
                }
                if p_cursor < p_rows.len() && p_rows[p_cursor] == r {
                    values[p_start + p_cursor] -= Complex::new(other.values[idx], 0.0);
                }
            }
        }
        Ok(Csc {
            nrows: n,
            ncols: n,
            col_ptr: pattern.col_ptr.clone(),
            row_idx: pattern.row_idx.clone(),
            values,
        })
    }

    /// Evaluates `self - sigma * other` (real symmetric) on `pattern`.
    pub fn combine_real(&self, other: &Self, pattern: &Self, sigma: f64) -> Result<Csc<f64>> {
        let n = pattern.nrows;
        if self.nrows != n || other.nrows != n || self.ncols != n || other.ncols != n {
            return Err(invalid("combine_real dimension mismatch"));
        }
        let mut values = vec![0.0; pattern.nnz()];
        for c in 0..n {
            let p_start = pattern.col_ptr[c];
            let p_end = pattern.col_ptr[c + 1];
            let p_rows = &pattern.row_idx[p_start..p_end];
            let mut p_cursor = 0usize;
            for idx in self.col_ptr[c]..self.col_ptr[c + 1] {
                let r = self.row_idx[idx];
                while p_cursor < p_rows.len() && p_rows[p_cursor] < r {
                    p_cursor += 1;
                }
                if p_cursor < p_rows.len() && p_rows[p_cursor] == r {
                    values[p_start + p_cursor] += self.values[idx];
                }
            }
            p_cursor = 0;
            for idx in other.col_ptr[c]..other.col_ptr[c + 1] {
                let r = other.row_idx[idx];
                while p_cursor < p_rows.len() && p_rows[p_cursor] < r {
                    p_cursor += 1;
                }
                if p_cursor < p_rows.len() && p_rows[p_cursor] == r {
                    values[p_start + p_cursor] -= sigma * other.values[idx];
                }
            }
        }
        Ok(Csc {
            nrows: n,
            ncols: n,
            col_ptr: pattern.col_ptr.clone(),
            row_idx: pattern.row_idx.clone(),
            values,
        })
    }
}

/// Compressed Sparse Row (CSR) matrix with sorted column indices per row.
#[derive(Clone, Debug)]
pub struct Csr<T: SparseScalar> {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<T>,
}

impl<T: SparseScalar> Csr<T> {
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn spmv(&self, x: &[T]) -> Result<Vec<T>> {
        if x.len() != self.ncols {
            return Err(invalid("csr spmv vector length mismatch"));
        }
        let mut y = vec![T::zero(); self.nrows];
        for r in 0..self.nrows {
            let mut acc = T::zero();
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc.add_assign(self.values[idx].mul(x[self.col_idx[idx]]));
            }
            y[r] = acc;
        }
        Ok(y)
    }
}

/// Atom-block sparse matrix (BSR): maps `(atom_i, atom_j)` pairs to dense `(n_i x n_j)` blocks.
#[derive(Clone, Debug)]
pub struct Bsr<T: SparseScalar> {
    /// Starting orbital index of each atom block, length `n_atoms + 1`.
    pub offsets: Vec<usize>,
    /// Nonzero `(atom_i, atom_j)` blocks.
    pub blocks: BTreeMap<(usize, usize), DMatrix<T>>,
}

impl<T: SparseScalar> Bsr<T> {
    pub fn new(block_sizes: &[usize]) -> Self {
        let mut offsets = Vec::with_capacity(block_sizes.len() + 1);
        offsets.push(0);
        for &s in block_sizes {
            offsets.push(offsets.last().copied().unwrap_or(0) + s);
        }
        Self {
            offsets,
            blocks: BTreeMap::new(),
        }
    }

    pub fn dim(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0)
    }

    pub fn n_blocks(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn block_size(&self, atom: usize) -> usize {
        self.offsets[atom + 1] - self.offsets[atom]
    }

    pub fn block_mut(&mut self, ai: usize, aj: usize) -> &mut DMatrix<T> {
        let ni = self.block_size(ai);
        let nj = self.block_size(aj);
        self.blocks
            .entry((ai, aj))
            .or_insert_with(|| DMatrix::from_element(ni, nj, T::zero()))
    }

    /// Converts atom-block storage to a sorted CSC matrix.
    pub fn to_csc(&self, tol: f64) -> Result<Csc<T>> {
        let n = self.dim();
        let tol2 = tol * tol;
        let mut triplets = Vec::new();
        for (&(ai, aj), blk) in &self.blocks {
            let r0 = self.offsets[ai];
            let c0 = self.offsets[aj];
            for c in 0..blk.ncols() {
                for r in 0..blk.nrows() {
                    let v = blk[(r, c)];
                    if v.abs_sq() > tol2 {
                        triplets.push((r0 + r, c0 + c, v));
                    }
                }
            }
        }
        Csc::from_triplets(n, n, triplets)
    }
}

/// Real-space periodic cell-pair sparse storage mapping lattice translations `R = [nx, ny, nz]`
/// to atom-block sparse matrices `H(R)` / `S(R)`.
#[derive(Clone, Debug)]
pub struct LatticeSparse {
    pub block_sizes: Vec<usize>,
    pub cells: BTreeMap<[i32; 3], Bsr<f64>>,
}

impl LatticeSparse {
    pub fn new(block_sizes: Vec<usize>) -> Self {
        Self {
            block_sizes,
            cells: BTreeMap::new(),
        }
    }

    pub fn cell_mut(&mut self, translation: [i32; 3]) -> &mut Bsr<f64> {
        let sizes = &self.block_sizes;
        self.cells
            .entry(translation)
            .or_insert_with(|| Bsr::new(sizes))
    }

    /// Folds all real-space cells `sum_R A(R)` into a real Gamma-point CSC matrix.
    pub fn fold_gamma(&self, tol: f64) -> Result<Csc<f64>> {
        let mut sum = Bsr::<f64>::new(&self.block_sizes);
        for bsr in self.cells.values() {
            for (&(ai, aj), blk) in &bsr.blocks {
                let dst = sum.block_mut(ai, aj);
                *dst += blk;
            }
        }
        sum.to_csc(tol)
    }

    /// Folds real-space cells with Bloch phases `sum_R exp(2 pi i k . R) A(R)` into a complex CSC
    /// matrix at fractional k-point `k_frac`.
    pub fn fold_k(&self, k_frac: [f64; 3], tol: f64) -> Result<Csc<Complex<f64>>> {
        let mut sum = Bsr::<Complex<f64>>::new(&self.block_sizes);
        for (&r, bsr) in &self.cells {
            let angle = 2.0
                * PI
                * (k_frac[0] * r[0] as f64 + k_frac[1] * r[1] as f64 + k_frac[2] * r[2] as f64);
            let phase = Complex::new(angle.cos(), angle.sin());
            for (&(ai, aj), blk) in &bsr.blocks {
                let dst = sum.block_mut(ai, aj);
                for c in 0..blk.ncols() {
                    for row in 0..blk.nrows() {
                        dst[(row, c)] += phase * blk[(row, c)];
                    }
                }
            }
        }
        sum.to_csc(tol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csc_csr_spmv_and_frobenius_dot_match_dense() {
        let a = DMatrix::from_row_slice(
            4,
            4,
            &[
                2.0, -0.5, 0.0, 0.0, //
                -0.5, 3.0, -0.25, 0.0, //
                0.0, -0.25, 4.0, -0.1, //
                0.0, 0.0, -0.1, 1.5,
            ],
        );
        let b = DMatrix::from_row_slice(
            4,
            4,
            &[
                1.0, 0.2, 0.0, 0.0, //
                0.2, 1.0, 0.1, 0.0, //
                0.0, 0.1, 1.0, 0.05, //
                0.0, 0.0, 0.05, 1.0,
            ],
        );
        let sa = Csc::from_dense(&a, 1e-14, true);
        let sb = Csc::from_dense(&b, 1e-14, true);
        assert_eq!(sa.to_dense(), a);
        let x = [1.0, -2.0, 0.5, 3.0];
        let y_csc = sa.spmv(&x).unwrap();
        let y_csr = sa.to_csr().spmv(&x).unwrap();
        for i in 0..4 {
            let exact: f64 = (0..4).map(|j| a[(i, j)] * x[j]).sum();
            assert!((y_csc[i] - exact).abs() < 1e-14);
            assert!((y_csr[i] - exact).abs() < 1e-14);
        }
        let dot_sparse = sa.frobenius_dot(&sb).unwrap();
        let dot_dense: f64 = a.iter().zip(b.iter()).map(|(u, v)| u * v).sum();
        assert!((dot_sparse - dot_dense).abs() < 1e-14);
    }

    #[test]
    fn lattice_sparse_folds_gamma_and_k() {
        let mut lat = LatticeSparse::new(vec![2, 2]);
        lat.cell_mut([0, 0, 0])
            .block_mut(0, 0)
            .copy_from(&DMatrix::from_row_slice(2, 2, &[1.0, 0.1, 0.1, 2.0]));
        lat.cell_mut([1, 0, 0])
            .block_mut(0, 1)
            .copy_from(&DMatrix::from_row_slice(2, 2, &[0.3, 0.0, 0.0, 0.4]));
        lat.cell_mut([-1, 0, 0])
            .block_mut(1, 0)
            .copy_from(&DMatrix::from_row_slice(2, 2, &[0.3, 0.0, 0.0, 0.4]));
        let g = lat.fold_gamma(1e-15).unwrap();
        assert!((g.get(0, 2) - 0.3).abs() < 1e-15);
        assert!((g.get(2, 0) - 0.3).abs() < 1e-15);
        // At k = (0.5, 0, 0), exp(+- i pi) = -1
        let kh = lat.fold_k([0.5, 0.0, 0.0], 1e-15).unwrap();
        assert!((kh.get(0, 2).re + 0.3).abs() < 1e-14);
        assert!(kh.get(0, 2).im.abs() < 1e-14);
    }
}
