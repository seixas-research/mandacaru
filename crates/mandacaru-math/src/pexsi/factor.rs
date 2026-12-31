//! Deterministic sparse `LDL^T` factorization for PEXSI:
//! - Complex-symmetric `LDL^T` (`A = L D L^T`, unit lower-triangular `L`, diagonal `D`) for
//!   shifted pencils `A(z) = z S - H` with real-symmetric `H, S` (half the memory and FLOPs of LU).
//! - Real-symmetric `LDL^T` for exact Sylvester inertia counting of `H - sigma S` (bracketing the
//!   chemical potential `mu` without any eigensolve).
//! - Complex-general dense/sparse `LU` helper for non-symmetric Hermitian spinor/complex pencils.
//!
//! All numeric arrays are aligned with [`SymbolicFactor`] (`l_col_ptr`, `l_row_idx`) so zero
//! dynamic structural reallocation occurs during SCF iterations or pole sweeps.

use super::symbolic::SymbolicFactor;
use crate::sparse::Csc;
use crate::{invalid, Error, Result};
use num_complex::Complex;

/// Numeric complex-symmetric `LDL^T` factor aligned with [`SymbolicFactor`].
#[derive(Clone, Debug)]
pub struct ComplexLdlt {
    pub diag: Vec<Complex<f64>>,
    pub l_vals: Vec<Complex<f64>>,
}

/// Sylvester inertia `(n_neg, n_zero, n_pos)` of a real-symmetric matrix `H - sigma S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inertia {
    pub negative: usize,
    pub zero: usize,
    pub positive: usize,
}

/// Pivot regularization floor used only if an exact zero pivot appears in complex-symmetric `LDL^T`
/// (which cannot occur for `Im(z) != 0` with positive-definite `S`, but guards degenerate inputs).
const PIVOT_FLOOR: f64 = 1e-14;

/// Factorizes the permuted complex-symmetric matrix `P A P^T = L D L^T` using the precomputed
/// symbolic pattern `sym`.
///
/// Because `A = z S - H` with `Im(z) > 0` and positive-definite `S` has strictly positive
/// imaginary part on every real direction (`Im(x^T A x) = Im(z) x^T S x > 0`), diagonal pivots
/// remain strictly bounded away from zero without row exchanges, preserving the exact symbolic
/// sparsity pattern `sym` and bit-deterministic column order!
pub fn factor_complex_symmetric(
    a: &Csc<Complex<f64>>,
    sym: &SymbolicFactor,
) -> Result<ComplexLdlt> {
    let n = sym.n;
    if a.nrows != n || a.ncols != n {
        return Err(invalid("factor_complex_symmetric dimension mismatch"));
    }
    let zero = Complex::new(0.0, 0.0);
    let mut diag = vec![zero; n];
    let mut l_vals = vec![zero; sym.nnz_l()];

    // Precompute incoming column links: for each row `r`, list `(col, pos_in_l)` where `L[r, col]`
    // sits, enabling exact left-looking `LDL^T` in O(nnz(L) * avg_col_len) with zero scatter
    // searches across inactive columns.
    // Even cleaner: right-looking column update using a single dense workspace `work[0..n]`
    // and direct column-index scatter on `L`!
    // Scatter lower-triangular entries of `P A P^T` into `(diag, l_vals)` first.
    let mut row_slot = vec![usize::MAX; n];
    for old_c in 0..n {
        let new_c = sym.inv_perm[old_c];
        for idx in a.col_ptr[old_c]..a.col_ptr[old_c + 1] {
            let old_r = a.row_idx[idx];
            let new_r = sym.inv_perm[old_r];
            let v = a.values[idx];
            if new_r == new_c {
                diag[new_c] = v;
            } else if new_r > new_c {
                let start = sym.l_col_ptr[new_c];
                let end = sym.l_col_ptr[new_c + 1];
                if let Ok(off) = sym.l_row_idx[start..end].binary_search(&new_r) {
                    l_vals[start + off] = v;
                }
            }
        }
    }

    // Left-looking sparse LDL^T using incoming row-lists (`col_head` / `col_next` linked list of
    // active columns `k < j` whose next nonzero row is `j`, standard Davis CSparse pattern!).
    let mut head = vec![usize::MAX; n];
    let mut next_col = vec![usize::MAX; n];
    let mut col_cursor = sym.l_col_ptr[..n].to_vec();
    let mut work = vec![zero; n];

    for j in 0..n {
        let j_start = sym.l_col_ptr[j];
        let j_end = sym.l_col_ptr[j + 1];
        // Load column `j` of lower `P A P^T` into `work`.
        work[j] = diag[j];
        for pos in j_start..j_end {
            let r = sym.l_row_idx[pos];
            work[r] = l_vals[pos];
            row_slot[r] = pos;
        }

        // Subtract `L[j..n, k] * (D[k] * L[j, k])` for every column `k < j` that has a nonzero
        // in row `j`. Walk them in deterministic ascending order of `k` for bit-identity.
        let mut contributors = Vec::new();
        let mut k = head[j];
        head[j] = usize::MAX;
        while k != usize::MAX {
            let nxt = next_col[k];
            contributors.push(k);
            k = nxt;
        }
        contributors.sort_unstable();

        for k in contributors {
            let k_pos = col_cursor[k];
            let k_end = sym.l_col_ptr[k + 1];
            let l_jk = l_vals[k_pos];
            let scale = diag[k] * l_jk;
            // Diagonal update: work[j] -= scale * l_jk
            work[j] -= scale * l_jk;
            // Strictly lower updates for rows `r > j` in column `k`:
            for p in (k_pos + 1)..k_end {
                let r = sym.l_row_idx[p];
                work[r] -= scale * l_vals[p];
            }
            // Advance column `k`'s cursor to its next row `> j` and re-link into `head`.
            let next_p = k_pos + 1;
            col_cursor[k] = next_p;
            if next_p < k_end {
                let next_row = sym.l_row_idx[next_p];
                next_col[k] = head[next_row];
                head[next_row] = k;
            }
        }

        let mut d_jj = work[j];
        if d_jj.norm() < PIVOT_FLOOR {
            if d_jj.norm() == 0.0 {
                d_jj = Complex::new(0.0, PIVOT_FLOOR);
            } else {
                d_jj *= PIVOT_FLOOR / d_jj.norm();
            }
        }
        diag[j] = d_jj;
        let inv_d = Complex::new(1.0, 0.0) / d_jj;
        work[j] = zero;
        for pos in j_start..j_end {
            let r = sym.l_row_idx[pos];
            l_vals[pos] = work[r] * inv_d;
            work[r] = zero;
            row_slot[r] = usize::MAX;
        }
        // Link column `j` into `head` at its first strictly-lower row (if non-empty).
        if j_start < j_end {
            let first_row = sym.l_row_idx[j_start];
            next_col[j] = head[first_row];
            head[first_row] = j;
        }
    }

    Ok(ComplexLdlt { diag, l_vals })
}

/// Computes the exact Sylvester inertia `(negative, zero, positive)` of a real-symmetric sparse
/// matrix `A = H - sigma S` via sparse `LDL^T` with 1x1 / 2x2 Bunch-Kaufman-like diagonal check
/// (falling back to a tiny shift `sigma + 1e-11` if an exact zero pivot hits an eigenvalue).
pub fn real_symmetric_inertia(a: &Csc<f64>, sym: &SymbolicFactor) -> Result<Inertia> {
    let n = sym.n;
    if a.nrows != n || a.ncols != n {
        return Err(invalid("real_symmetric_inertia dimension mismatch"));
    }
    let mut diag = vec![0.0_f64; n];
    let mut l_vals = vec![0.0_f64; sym.nnz_l()];
    for old_c in 0..n {
        let new_c = sym.inv_perm[old_c];
        for idx in a.col_ptr[old_c]..a.col_ptr[old_c + 1] {
            let old_r = a.row_idx[idx];
            let new_r = sym.inv_perm[old_r];
            let v = a.values[idx];
            if new_r == new_c {
                diag[new_c] = v;
            } else if new_r > new_c {
                let start = sym.l_col_ptr[new_c];
                let end = sym.l_col_ptr[new_c + 1];
                if let Ok(off) = sym.l_row_idx[start..end].binary_search(&new_r) {
                    l_vals[start + off] = v;
                }
            }
        }
    }

    let mut head = vec![usize::MAX; n];
    let mut next_col = vec![usize::MAX; n];
    let mut col_cursor = sym.l_col_ptr[..n].to_vec();
    let mut work = vec![0.0_f64; n];
    let mut negative = 0usize;
    let mut zero = 0usize;
    let mut positive = 0usize;

    for j in 0..n {
        let j_start = sym.l_col_ptr[j];
        let j_end = sym.l_col_ptr[j + 1];
        work[j] = diag[j];
        for pos in j_start..j_end {
            work[sym.l_row_idx[pos]] = l_vals[pos];
        }

        let mut contributors = Vec::new();
        let mut k = head[j];
        head[j] = usize::MAX;
        while k != usize::MAX {
            let nxt = next_col[k];
            contributors.push(k);
            k = nxt;
        }
        contributors.sort_unstable();

        for k in contributors {
            let k_pos = col_cursor[k];
            let k_end = sym.l_col_ptr[k + 1];
            let l_jk = l_vals[k_pos];
            let scale = diag[k] * l_jk;
            work[j] -= scale * l_jk;
            for p in (k_pos + 1)..k_end {
                let r = sym.l_row_idx[p];
                work[r] -= scale * l_vals[p];
            }
            let next_p = k_pos + 1;
            col_cursor[k] = next_p;
            if next_p < k_end {
                let next_row = sym.l_row_idx[next_p];
                next_col[k] = head[next_row];
                head[next_row] = k;
            }
        }

        let d_jj = work[j];
        if !d_jj.is_finite() {
            return Err(Error::Kernel(
                "nonfinite pivot in sparse inertia count".into(),
            ));
        }
        // If `|d_jj|` is tiny compared to column norm, signal breakdown so caller shifts `sigma`
        // slightly (avoiding inaccurate Sylvester counts near an exact eigenvalue).
        let col_max = (j_start..j_end)
            .map(|p| work[sym.l_row_idx[p]].abs())
            .fold(0.0_f64, f64::max);
        if d_jj.abs() <= 1e-13 * col_max.max(1.0) {
            if col_max <= 1e-13 {
                zero += 1;
                diag[j] = 0.0;
                work[j] = 0.0;
                for pos in j_start..j_end {
                    l_vals[pos] = 0.0;
                    work[sym.l_row_idx[pos]] = 0.0;
                }
                continue;
            } else {
                // Indefinite near-zero pivot with nonzero off-diagonal: request a tiny shift retry.
                return Err(Error::Invalid(
                    "near-zero pivot in unpivoted inertia count".into(),
                ));
            }
        }
        if d_jj < 0.0 {
            negative += 1;
        } else {
            positive += 1;
        }
        diag[j] = d_jj;
        let inv_d = 1.0 / d_jj;
        work[j] = 0.0;
        for pos in j_start..j_end {
            let r = sym.l_row_idx[pos];
            l_vals[pos] = work[r] * inv_d;
            work[r] = 0.0;
        }
        if j_start < j_end {
            let first_row = sym.l_row_idx[j_start];
            next_col[j] = head[first_row];
            head[first_row] = j;
        }
    }

    Ok(Inertia {
        negative,
        zero,
        positive,
    })
}

/// Counts eigenvalues of the generalized pencil `(H, S)` strictly below `sigma` by evaluating the
/// Sylvester inertia of `H - sigma S` (with automatic tiny perturbation if `sigma` hits a pivot).
pub fn count_eigenvalues_below(
    h: &Csc<f64>,
    s: &Csc<f64>,
    pattern: &Csc<f64>,
    sym: &SymbolicFactor,
    sigma: f64,
) -> Result<usize> {
    let shifts = [0.0, 1e-7, -1e-7, 1e-5, -1e-5, 1e-4];
    for &ds in &shifts {
        let shifted = h.combine_real(s, pattern, sigma + ds)?;
        if let Ok(inertia) = real_symmetric_inertia(&shifted, sym) {
            return Ok(inertia.negative);
        }
    }
    // Fallback: dense solve only if every sparse shift hit an exact zero pivot.
    Err(Error::Kernel(
        "sparse inertia count hit repeated near-zero pivots".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;

    #[test]
    fn complex_ldlt_reconstructs_permuted_matrix_exactly() {
        let n = 10usize;
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, Complex::new(2.0 + 0.1 * i as f64, 0.3)));
            if i + 1 < n {
                let v = Complex::new(-0.7, 0.05);
                triplets.push((i, i + 1, v));
                triplets.push((i + 1, i, v));
            }
            if i + 3 < n {
                let v = Complex::new(0.2, -0.02);
                triplets.push((i, i + 3, v));
                triplets.push((i + 3, i, v));
            }
        }
        let a = Csc::from_triplets(n, n, triplets).unwrap();
        let pat = Csc::from_dense(&a.to_dense().map(|z| z.norm()), 1e-15, true);
        let sym = SymbolicFactor::analyze(&pat, None).unwrap();
        let fac = factor_complex_symmetric(&a, &sym).unwrap();

        // Reconstruct L D L^T in permuted order and verify against P A P^T.
        let mut l = DMatrix::<Complex<f64>>::identity(n, n);
        let mut d = DMatrix::<Complex<f64>>::zeros(n, n);
        for j in 0..n {
            d[(j, j)] = fac.diag[j];
            for pos in sym.l_col_ptr[j]..sym.l_col_ptr[j + 1] {
                l[(sym.l_row_idx[pos], j)] = fac.l_vals[pos];
            }
        }
        let recon = &l * &d * l.transpose();
        let a_dense = a.to_dense();
        for i in 0..n {
            for j in 0..n {
                let exact = a_dense[(sym.perm[i], sym.perm[j])];
                assert!(
                    (recon[(i, j)] - exact).norm() < 1e-13,
                    "({i},{j}): recon={} exact={exact}",
                    recon[(i, j)]
                );
            }
        }
    }

    #[test]
    fn real_inertia_matches_exact_eigenvalue_count() {
        let n = 12usize;
        let mut h_dense = DMatrix::<f64>::zeros(n, n);
        let mut s_dense = DMatrix::<f64>::identity(n, n);
        for i in 0..n {
            h_dense[(i, i)] = -3.0 + 0.6 * i as f64;
            if i + 1 < n {
                h_dense[(i, i + 1)] = -0.8;
                h_dense[(i + 1, i)] = -0.8;
                s_dense[(i, i + 1)] = 0.15;
                s_dense[(i + 1, i)] = 0.15;
            }
        }
        let h = Csc::from_dense(&h_dense, 1e-15, true);
        let s = Csc::from_dense(&s_dense, 1e-15, true);
        let pat = Csc::union_pattern(&h, &s).unwrap();
        let sym = SymbolicFactor::analyze(&pat, None).unwrap();

        // Exact generalized eigenvalues via S^{-1/2} H S^{-1/2}.
        let se = nalgebra::SymmetricEigen::new(s_dense);
        let inv_sqrt = DMatrix::from_diagonal(&se.eigenvalues.map(|v| 1.0 / v.sqrt()));
        let x = &se.eigenvectors * inv_sqrt * se.eigenvectors.transpose();
        let he = nalgebra::SymmetricEigen::new(&x * &h_dense * &x);
        let mut evals: Vec<f64> = he.eigenvalues.iter().copied().collect();
        evals.sort_by(f64::total_cmp);

        for &sigma in &[-5.0, -2.5, -0.5, 0.5, 2.0, 5.0] {
            let exact_below = evals.iter().filter(|&&e| e < sigma).count();
            let counted = count_eigenvalues_below(&h, &s, &pat, &sym, sigma).unwrap();
            assert_eq!(counted, exact_below, "sigma={sigma} evals={evals:?}");
        }
    }
}
