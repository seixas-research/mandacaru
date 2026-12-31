//! Selected Inversion (`SelInv`) of a complex-symmetric `LDL^T` factorization.
//!
//! Given `P A P^T = L D L^T` with symbolic sparsity pattern `S(L)`, computes **only** the entries
//! of `G = A^{-1}` lying in `S(L + L^T) >= S(A)` via the exact top-down elimination-tree
//! recurrence (Lin et al., *ACM Trans. Math. Softw.* **37**, 40 (2011)):
//!
//! For `j = n - 1` down to `0`, letting `I_j = { i > j : L_{i, j} != 0 }`:
//!   1. `G[k, j] = -sum_{i in I_j} G[k, i] * L[i, j]`  for all `k in I_j`
//!   2. `G[j, j] = 1 / D[j] - sum_{i in I_j} L[i, j] * G[i, j]`
//!
//! Because `S(L + L^T)` is chordal (every pair `(k, i)` with `k, i in I_j` lies in `S(L + L^T)`),
//! every required `G[k, i]` with `min(k, i) > j` is already present in the sparse lower triangle
//! of `G` when column `j` is processed. Never allocates a dense `n x n` matrix!

use super::factor::ComplexLdlt;
use super::symbolic::SymbolicFactor;
use crate::sparse::Csc;
use crate::Result;
use num_complex::Complex;

/// Selected inverse `G = (P A P^T)^{-1}` restricted to the lower-triangular sparsity pattern
/// `S(L)` (plus diagonal `diag`), in permuted coordinates.
#[derive(Clone, Debug)]
pub struct SelectedInverse {
    pub diag: Vec<Complex<f64>>,
    pub l_vals: Vec<Complex<f64>>,
}

/// Computes the exact selected inverse `G = (P A P^T)^{-1}` on the sparsity pattern `sym`
/// directly from its complex-symmetric `LDL^T` factor.
pub fn selected_inversion(fac: &ComplexLdlt, sym: &SymbolicFactor) -> SelectedInverse {
    let n = sym.n;
    let zero = Complex::new(0.0, 0.0);
    let mut g_diag = vec![zero; n];
    let mut g_l = vec![zero; sym.nnz_l()];

    // Reusable column buffers sized to the largest column of `L`.
    let max_col = (0..n)
        .map(|j| sym.l_col_ptr[j + 1] - sym.l_col_ptr[j])
        .max()
        .unwrap_or(0);
    let mut g_col = Vec::with_capacity(max_col);
    // Map row index -> local position `0..k` inside `I_j` for O(1) lookup during symmetric matvec.
    let mut local_pos = vec![usize::MAX; n];

    for j in (0..n).rev() {
        let j_start = sym.l_col_ptr[j];
        let j_end = sym.l_col_ptr[j + 1];
        let rows = &sym.l_row_idx[j_start..j_end];
        let l_j = &fac.l_vals[j_start..j_end];
        let k_len = rows.len();

        if k_len == 0 {
            g_diag[j] = Complex::new(1.0, 0.0) / fac.diag[j];
            continue;
        }

        g_col.clear();
        g_col.resize(k_len, zero);
        for (a, &r) in rows.iter().enumerate() {
            local_pos[r] = a;
        }

        // Compute `g_col[a] = -sum_{b=0..k_len} G[rows[a], rows[b]] * l_j[b]` using symmetry
        // `G[r, c] = G[c, r]` and storing only lower-triangular entries `G[row > col]`:
        // For each `b in 0..k_len` with `col = rows[b]`:
        //   - Diagonal: `g_col[b] -= g_diag[col] * l_j[b]`
        //   - Strictly lower entries `r > col` in column `col` of `G` that also belong to `rows`:
        //       `a = local_pos[r]` (so `a > b`)
        //       `g_col[a] -= G[r, col] * l_j[b]`
        //       `g_col[b] -= G[r, col] * l_j[a]`
        for b in 0..k_len {
            let col = rows[b];
            let lb = l_j[b];
            let mut acc_b = g_diag[col] * lb;
            let c_start = sym.l_col_ptr[col];
            let c_end = sym.l_col_ptr[col + 1];
            for pos in c_start..c_end {
                let r = sym.l_row_idx[pos];
                let a = local_pos[r];
                if a != usize::MAX {
                    let g_rc = g_l[pos];
                    g_col[a] -= g_rc * lb;
                    acc_b += g_rc * l_j[a];
                }
            }
            g_col[b] -= acc_b;
        }

        // Clear local_pos markers in O(k_len).
        for &r in rows {
            local_pos[r] = usize::MAX;
        }

        // Store `G[rows[a], j]` and compute diagonal `G[j, j] = 1 / D[j] - sum_a l_j[a] * g_col[a]`.
        let mut diag_val = Complex::new(1.0, 0.0) / fac.diag[j];
        for a in 0..k_len {
            g_l[j_start + a] = g_col[a];
            diag_val -= l_j[a] * g_col[a];
        }
        g_diag[j] = diag_val;
    }

    SelectedInverse {
        diag: g_diag,
        l_vals: g_l,
    }
}

/// Extracts the entries of the permuted selected inverse `sel` onto the original (unpermuted)
/// symmetric CSC sparsity pattern `pattern`, returning a complex vector aligned with
/// `pattern.row_idx` / `pattern.col_ptr`.
pub fn extract_on_pattern(
    sel: &SelectedInverse,
    sym: &SymbolicFactor,
    pattern: &Csc<f64>,
) -> Result<Vec<Complex<f64>>> {
    let n = sym.n;
    let mut out = vec![Complex::new(0.0, 0.0); pattern.nnz()];
    for old_c in 0..n {
        let new_c = sym.inv_perm[old_c];
        for idx in pattern.col_ptr[old_c]..pattern.col_ptr[old_c + 1] {
            let old_r = pattern.row_idx[idx];
            let new_r = sym.inv_perm[old_r];
            let val = if new_r == new_c {
                sel.diag[new_c]
            } else {
                let (lo, hi) = if new_r > new_c {
                    (new_c, new_r)
                } else {
                    (new_r, new_c)
                };
                let start = sym.l_col_ptr[lo];
                let end = sym.l_col_ptr[lo + 1];
                match sym.l_row_idx[start..end].binary_search(&hi) {
                    Ok(off) => sel.l_vals[start + off],
                    Err(_) => Complex::new(0.0, 0.0),
                }
            };
            out[idx] = val;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pexsi::factor::factor_complex_symmetric;

    #[test]
    fn selinv_matches_exact_dense_inverse_on_2d_sparse_graph() {
        // 5x5 2D complex-symmetric sparse matrix (n = 25).
        let side = 5usize;
        let n = side * side;
        let mut triplets = Vec::new();
        let mut coords = Vec::with_capacity(n);
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                coords.push([x as f64, y as f64, 0.0]);
                triplets.push((
                    u,
                    u,
                    Complex::new(3.5 + 0.1 * u as f64, 0.4 + 0.01 * x as f64),
                ));
                if x + 1 < side {
                    let v = u + 1;
                    let w = Complex::new(-0.8, 0.05);
                    triplets.push((u, v, w));
                    triplets.push((v, u, w));
                }
                if y + 1 < side {
                    let v = u + side;
                    let w = Complex::new(-0.6, 0.03);
                    triplets.push((u, v, w));
                    triplets.push((v, u, w));
                }
            }
        }
        let a = Csc::from_triplets(n, n, triplets).unwrap();
        let pat = Csc::from_dense(&a.to_dense().map(|z| z.norm()), 1e-15, true);
        let sym = SymbolicFactor::analyze(&pat, Some(&coords)).unwrap();
        let fac = factor_complex_symmetric(&a, &sym).unwrap();
        let sel = selected_inversion(&fac, &sym);
        let g_sparse = extract_on_pattern(&sel, &sym, &pat).unwrap();

        let exact_inv = a.to_dense().try_inverse().expect("invertible");
        for c in 0..n {
            for idx in pat.col_ptr[c]..pat.col_ptr[c + 1] {
                let r = pat.row_idx[idx];
                let err = (g_sparse[idx] - exact_inv[(r, c)]).norm();
                assert!(err < 1e-13, "({r},{c}): err={err:.3e}");
            }
        }
    }
}
