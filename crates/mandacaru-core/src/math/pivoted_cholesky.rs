//! The derivative of a fixed-pivot pivoted Cholesky factorization, on dense matrices.
//!
//! For a symmetric positive semidefinite `W` and an ordered pivot set `S` (`r` indices),
//! `W_SS = T T^T` with `T` lower triangular and `L = W[:,S] T^-T`, so that `L T^T = W[:,S]`,
//! `L[S,:] = T` and `L L^T = W[:,S] W_SS^-1 W[S,:]`: the Nystrom approximant of `W` on `S`. The
//! pivots are a discrete choice, so at fixed `S` the factors are a smooth function of `W`, and a
//! scalar `E = <M, L>` (`M` any `N x r` matrix, `<A, B> = sum A_ij B_ij`) has the differential
//!
//! ```text
//! dE = <A, dW[:,S]> - <C, dW_SS>,    A = M T^-1,    C = T^-T P~ T^-1,
//! P = M^T L,    P~ = (tril_strict(P) + tril_strict(P)^T) / 2 + diag(P) / 2.
//! ```
//!
//! `dL` is never formed: the differential is read off the two pieces `A` (`N x r`) and `C`
//! (`r x r`, symmetric), which a caller contracts with the exact derivative of `W[:,S]` and of
//! `W_SS`. When `M = Gamma L` with `Gamma` symmetric (the quadratic form
//! `E2 = <Gamma, L L^T> / 2`), `P` is symmetric, `P~ = P / 2`, and the pieces collapse to the
//! closed form
//!
//! ```text
//! dE2 = <Gamma B^T, dW[:,S]> - (1/2) <B Gamma B^T, dW_SS>,    B = W_SS^-1 W[S,:],
//! ```
//!
//! the gradient of a density fit with the pivot-pair functions as the auxiliary basis, which
//! does not depend on the gauge of `L` (the order of the pivots) and needs no `T`: it is
//! [`nystrom_gradient`].
//!
//! The module knows no physical model: `W` is any symmetric matrix and `Gamma` any symmetric
//! (possibly indefinite) matrix of the same order.
use super::invalid;
use crate::Result;
use nalgebra::DMatrix;

/// The two pieces of a differential `dE = <columns, dW[:,S]> - <block, dW_SS>` at the pivots
/// of a factorization (see the module documentation). `columns` is `N x r` with column `s`
/// belonging to pivot `S[s]`; `block` is `r x r`, symmetric.
#[derive(Clone, Debug)]
pub struct PivotGradient {
    pub columns: DMatrix<f64>,
    pub block: DMatrix<f64>,
}

/// The fixed-pivot Cholesky factors of a symmetric positive semidefinite matrix.
#[derive(Clone, Debug)]
pub struct PivotedCholesky {
    pivots: Vec<usize>,
    /// `T`, `r x r` lower triangular with positive diagonal: `W_SS = T T^T`.
    triangle: DMatrix<f64>,
    /// `L`, `N x r`: `L T^T = W[:,S]`.
    factors: DMatrix<f64>,
}

fn check_pivots(n: usize, pivots: &[usize]) -> Result<()> {
    if pivots.is_empty() || pivots.len() > n {
        return Err(invalid("a pivoted Cholesky needs between one and N pivots"));
    }
    let mut seen = vec![false; n];
    for &p in pivots {
        if p >= n || std::mem::replace(&mut seen[p], true) {
            return Err(invalid(
                "the pivots of a Cholesky factorization must be distinct indices of the matrix",
            ));
        }
    }
    Ok(())
}

fn check_symmetric(w: &DMatrix<f64>, what: &str) -> Result<()> {
    if !w.is_square() || w.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!("{what} must be a finite square matrix")));
    }
    let scale = w.iter().fold(0f64, |a, v| a.max(v.abs()));
    let n = w.nrows();
    if (0..n).any(|i| (0..i).any(|j| (w[(i, j)] - w[(j, i)]).abs() > 1e-10 * scale)) {
        return Err(invalid(format!("{what} must be symmetric")));
    }
    Ok(())
}

/// `W[:,S]` and `W[S,S]`.
fn pivot_blocks(w: &DMatrix<f64>, pivots: &[usize]) -> (DMatrix<f64>, DMatrix<f64>) {
    let columns = DMatrix::from_fn(w.nrows(), pivots.len(), |i, s| w[(i, pivots[s])]);
    let block = DMatrix::from_fn(pivots.len(), pivots.len(), |a, b| w[(pivots[a], pivots[b])]);
    (columns, block)
}

impl PivotedCholesky {
    /// The factors of `w` at exactly `pivots`, in that order (the replay of a recorded pivot list).
    /// A pivot whose Schur complement is not positive (the pivot set has lost rank) is refused by name.
    pub fn with_pivots(w: &DMatrix<f64>, pivots: &[usize]) -> Result<Self> {
        check_symmetric(w, "the matrix to factor")?;
        check_pivots(w.nrows(), pivots)?;
        let (columns, block) = pivot_blocks(w, pivots);
        let triangle = nalgebra::Cholesky::new(block)
            .ok_or_else(|| {
                invalid(
                    "a pivot of the Cholesky factorization has no positive Schur complement: \
                     the pivot block is not positive definite",
                )
            })?
            .l();
        // L T^T = W[:,S]  <=>  T L^T = W[:,S]^T, a forward substitution per row of W[:,S].
        let transposed = triangle
            .solve_lower_triangular(&columns.transpose())
            .ok_or_else(|| invalid("a Cholesky pivot is singular"))?;
        Ok(Self {
            pivots: pivots.to_vec(),
            triangle,
            factors: transposed.transpose(),
        })
    }

    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// `T`, with `W[S,S] = T T^T`.
    pub fn triangle(&self) -> &DMatrix<f64> {
        &self.triangle
    }

    /// `L` (`N x r`), with `L L^T = W[:,S] W[S,S]^-1 W[S,:]`.
    pub fn factors(&self) -> &DMatrix<f64> {
        &self.factors
    }

    /// The differential of `E = <M, L>` for any `N x r` matrix `M` (see the module
    /// documentation): `A = M T^-1` and `C = T^-T P~ T^-1`. Costs `O(N r^2)`; nothing of
    /// order `N^2` is formed.
    pub fn adjoint(&self, m: &DMatrix<f64>) -> Result<PivotGradient> {
        let r = self.pivots.len();
        if m.shape() != self.factors.shape() {
            return Err(invalid(
                "the matrix contracted with the Cholesky factors must be N x r",
            ));
        }
        if m.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "the matrix contracted with the Cholesky factors is not finite",
            ));
        }
        let t = &self.triangle;
        // A = M T^-1  <=>  T^T A^T = M^T (backward substitution with the upper triangle T^T).
        let columns = t
            .transpose()
            .solve_upper_triangular(&m.transpose())
            .ok_or_else(|| invalid("a Cholesky pivot is singular"))?
            .transpose();
        let p = m.transpose() * &self.factors;
        let mut tilde = DMatrix::<f64>::zeros(r, r);
        for i in 0..r {
            tilde[(i, i)] = 0.5 * p[(i, i)];
            for j in 0..i {
                let v = 0.5 * p[(i, j)];
                tilde[(i, j)] = v;
                tilde[(j, i)] = v;
            }
        }
        // C = T^-T P~ T^-1: first X = T^-T P~ (T^T X = P~), then C^T = T^-T X^T (symmetric).
        let ut = t.transpose();
        let x = ut
            .solve_upper_triangular(&tilde)
            .ok_or_else(|| invalid("a Cholesky pivot is singular"))?;
        let c = ut
            .solve_upper_triangular(&x.transpose())
            .ok_or_else(|| invalid("a Cholesky pivot is singular"))?;
        // C is symmetric; remove the roundoff asymmetry.
        let block = (&c + c.transpose()) * 0.5;
        Ok(PivotGradient { columns, block })
    }
}

/// The closed-form differential of `E2 = <Gamma, W[:,S] W_SS^-1 W[S,:]> / 2` for a symmetric
/// `Gamma` (see the module documentation): `columns = Gamma B^T` and `block = B Gamma B^T / 2`
/// with `B = W_SS^-1 W[S,:]`. `B` is the solution of a general (LU) solve against `W_SS`, so the
/// result needs no Cholesky factor and does not depend on the order of the pivots beyond the
/// order of its columns. Costs `O(N^2 r)` for the product with `Gamma`.
pub fn nystrom_gradient(
    w: &DMatrix<f64>,
    pivots: &[usize],
    gamma: &DMatrix<f64>,
) -> Result<PivotGradient> {
    check_symmetric(w, "the matrix to factor")?;
    check_symmetric(gamma, "the density")?;
    if gamma.shape() != w.shape() {
        return Err(invalid(
            "the density and the matrix to factor must have one order",
        ));
    }
    check_pivots(w.nrows(), pivots)?;
    let (columns, block) = pivot_blocks(w, pivots);
    // B = W_SS^-1 W[S,:]; W[S,:] is the transpose of W[:,S] for a symmetric W.
    let b = block
        .lu()
        .solve(&columns.transpose())
        .ok_or_else(|| invalid("the pivot block of the Nystrom approximant is singular"))?;
    let gamma_bt = gamma * b.transpose();
    let fitted = &b * &gamma_bt * 0.5;
    let block = (&fitted + fitted.transpose()) * 0.5;
    Ok(PivotGradient {
        columns: gamma_bt,
        block,
    })
}
