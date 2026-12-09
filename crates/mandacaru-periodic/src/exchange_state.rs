//! The exact exchange K_s(k) of a hybrid crystal as part of the periodic SCF state.
//!
//! The operator that defines the next diagonalization is the same kind of object as the
//! density it was built from, so it is mixed with the density and checked for convergence with
//! it. `Crystal::screened_exchange` is the one place the periodic code reads the range
//! separation and the exact-exchange fraction: the functional registry, as the molecular path.
//! The operators are held in the scalar of the crystal.
use super::{invalid, spinor, Crystal};
use crate::real::PeriodicReal;
use mandacaru_math::{Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

impl<R: Real> Crystal<R> {
    /// `(omega, exact fraction)` of a hybrid functional, `None` for a semilocal one.
    pub fn screened_exchange(&self) -> Result<Option<(f64, f64)>> {
        Ok(mandacaru_models::functional(&self.functional)?.screened_exchange)
    }
    /// The screened exchange of a crystal that must be a hybrid.
    pub fn require_screened_exchange(&self) -> Result<(f64, f64)> {
        self.screened_exchange()?.ok_or_else(|| {
            invalid(format!(
                "exact exchange needs a hybrid functional, not '{}'",
                self.functional
            ))
        })
    }
}

/// Number of operators: one per k-point, for each collinear spin channel (one for a spinor).
pub fn operators<R: Real>(c: &Crystal<R>) -> usize {
    c.points.len() * if c.spinor { 1 } else { c.spins }
}

/// Side of one operator: the basis, doubled for a spinor.
pub fn dimension<R: Real>(c: &Crystal<R>) -> usize {
    if c.spinor {
        2 * c.m
    } else {
        c.m
    }
}

/// Complex numbers in the mixed state.
pub fn len<R: Real>(c: &Crystal<R>) -> usize {
    operators(c) * dimension(c) * dimension(c)
}

/// The start of the SCF: no exchange, as the first diagonalization of a semilocal functional.
pub fn zeros<R: Real>(c: &Crystal<R>) -> Vec<Matrix<R>> {
    let d = dimension(c);
    (0..operators(c)).map(|_| Matrix::zeros(d, d)).collect()
}

/// The operators as one vector, column-major per operator, for the mixer.
pub fn flatten<R: Real>(k: &[Matrix<R>]) -> Vec<Complex<R>> {
    k.iter().flat_map(|m| m.iter().copied()).collect()
}

/// Inverse of [`flatten`]; the matrices are made exactly Hermitian, as K is.
pub fn restore<R: Real>(k: &mut [Matrix<R>], flat: &[Complex<R>]) {
    let half = R::constant(0.5);
    let mut at = 0;
    for matrix in k.iter_mut() {
        let d = matrix.nrows();
        let raw = &flat[at..at + d * d];
        for j in 0..d {
            for i in 0..d {
                let sum = raw[i + j * d] + raw[j + i * d].conj();
                matrix[(i, j)] = Complex::new(half * sum.re, half * sum.im);
            }
        }
        at += d * d;
    }
}

/// Largest change of the Hamiltonian that the exchange makes from `used` to `built`, in Hartree.
///
/// The diagonalization added `-fraction * K(used)`; the density it produced asks for
/// `-fraction * K(built)`. The difference is taken in the orthonormal frame the eigenproblem is
/// solved in, and measured by its Frobenius norm, which bounds the shift of every eigenvalue
/// (Hoffman-Wielandt): when it is below `t`, no band of the SCF is more than `t` Hartree away
/// from the band of the Hamiltonian that the converged density defines. Maximum over k and spin.
/// Formed in the scalar of the crystal and reported in float64 (the convergence test's own).
pub fn residual<R: PeriodicReal>(
    c: &Crystal<R>,
    fraction: f64,
    used: &[Matrix<R>],
    built: &[Matrix<R>],
) -> f64 {
    let nk = c.points.len();
    let fraction = Complex::new(R::constant(fraction), R::ZERO);
    used.iter()
        .zip(built)
        .enumerate()
        .map(|(index, (used, built))| {
            let frame = spinor::lowdin_block(&c.points[index % nk], c.m, c.spinor);
            let change = (built - used) * fraction;
            (frame.adjoint() * change * &frame).norm().report()
        })
        .fold(0., f64::max)
}
