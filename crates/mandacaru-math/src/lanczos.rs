//! The Lanczos recursion of a Hermitian operator from one start vector, with full
//! reorthogonalization: the Gauss quadrature of the operator's spectral measure in that vector.
//!
//! For `K` steps from `|u>` the tridiagonal `T` has the Ritz values `E_j` and eigenvectors `U`;
//! the poles are `E_j` with weights `<u|u> U_0j^2`. Their resolvent `sum_j w_j / (z - E_j)` is the
//! `K`-level continued fraction of `<u| (z - H)^-1 |u>` (Haydock's recursion) and reproduces the
//! first `2K` moments of the measure; it is exact once `K` reaches the dimension of the Krylov
//! space (the recursion stops there on its own). The total weight is `<u|u>` whatever `K` is.
//!
//! Nothing here knows what the operator is; every step is serial and in a fixed order and runs in
//! the real scalar [`Real`] of the start vector (float32 vectors are orthogonalized, summed and
//! diagonalized in float32). Callers: the Lehmann spectral functions of a correlated state
//! (`molecular::spectral`) and the Bethe-Salpeter spectrum of a crystal
//! (`periodic::optics::bse`).
use super::invalid;
use crate::gemm::running_sum;
use crate::{product, Context, Real, Result};
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex;

/// The Ritz poles of [`poles`]: ascending energies and their weights.
#[derive(Clone, Debug, Default)]
pub struct Ritz<T: Real = f64> {
    pub energies: Vec<T>,
    pub weights: Vec<T>,
}

impl<T: Real> Ritz<T> {
    /// `sum_j w_j / (z - E_j)`.
    pub fn resolvent(&self, z: Complex<T>) -> Complex<T> {
        self.energies
            .iter()
            .zip(&self.weights)
            .map(|(e, w)| Complex::new(*w, T::ZERO) / (z - *e))
            .sum()
    }
}

/// The relative size of a new Krylov vector below which the recursion has closed its space: one
/// part in `10^12` at float64; at float32 sixty-four epsilons, since the orthogonalized remainder
/// of a closed space is the rounding of the subtraction (the per-type unit `TOLERANCE_UNIT`).
fn breakdown<T: Real>() -> T {
    let floor = T::TOLERANCE_UNIT * T::constant(64.);
    let fixed = T::constant(1e-12);
    if floor > fixed {
        floor
    } else {
        fixed
    }
}

/// [`Ritz`] of the Hermitian operator `apply` (`apply(v, out)` writes `H v`) from `start` (not
/// normalized), with at most `krylov` vectors. A zero start has no poles.
pub fn poles<T: Real>(
    ctx: &Context,
    start: &[Complex<T>],
    krylov: usize,
    mut apply: impl FnMut(&[Complex<T>], &mut [Complex<T>]) -> Result<()>,
) -> Result<Ritz<T>> {
    let d = start.len();
    if start
        .iter()
        .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    {
        return Err(invalid("a Lanczos start vector must be finite"));
    }
    let norm2: T = running_sum(start.iter().map(|v| v.norm_sqr()));
    if norm2 <= T::constant(1e-28) {
        return Ok(Ritz::default());
    }
    let steps = krylov.min(d).max(1);
    let _memory = ctx.reserve(product(&[steps + 2, d, std::mem::size_of::<Complex<T>>()])?)?;
    let zero = Complex::new(T::ZERO, T::ZERO);
    let mut basis: Vec<Vec<Complex<T>>> = Vec::with_capacity(steps);
    let scale = T::ONE / norm2.root();
    basis.push(start.iter().map(|v| v * scale).collect());
    let mut alpha: Vec<T> = Vec::with_capacity(steps);
    let mut beta: Vec<T> = Vec::with_capacity(steps);
    let mut w = vec![zero; d];
    for i in 0..steps {
        apply(&basis[i], &mut w)?;
        let a: T = running_sum(basis[i].iter().zip(&w).map(|(v, x)| (v.conj() * x).re));
        if !a.is_finite_value() {
            return Err(invalid("the Lanczos operator is not finite"));
        }
        alpha.push(a);
        if i + 1 == steps {
            break;
        }
        // Full reorthogonalization, twice (classical Gram-Schmidt is stable when repeated).
        for _ in 0..2 {
            for v in &basis {
                let overlap: Complex<T> = v.iter().zip(&w).map(|(v, x)| v.conj() * x).sum();
                for (x, v) in w.iter_mut().zip(v) {
                    *x -= overlap * v;
                }
            }
        }
        let b = running_sum(w.iter().map(|v| v.norm_sqr())).root();
        let spread = alpha
            .iter()
            .map(|v| v.mag())
            .fold(T::ONE, |most, v| if v > most { v } else { most });
        if b <= breakdown::<T>() * spread {
            break;
        }
        beta.push(b);
        basis.push(w.iter().map(|v| v / b).collect());
    }
    let k = alpha.len();
    let t = DMatrix::from_fn(k, k, |i, j| {
        if i == j {
            alpha[i]
        } else if i + 1 == j {
            beta[i]
        } else if j + 1 == i {
            beta[j]
        } else {
            T::ZERO
        }
    });
    let (eigenvalues, eigenvectors) = crate::linalg::checked_lower_symmetric(t)?;
    let eigen = SymmetricEigen {
        eigenvalues,
        eigenvectors,
    };
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_order(eigen.eigenvalues[b]));
    Ok(Ritz {
        energies: order.iter().map(|&j| eigen.eigenvalues[j]).collect(),
        weights: order
            .iter()
            .map(|&j| {
                let first = eigen.eigenvectors[(0, j)];
                norm2 * (first * first)
            })
            .collect(),
    })
}
