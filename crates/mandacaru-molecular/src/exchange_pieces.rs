//! The pieces of a screened hybrid's exact-exchange energy on a PAW molecule.
//!
//! The pair integrals of the hybrid are a sum of independent sets of pair
//! vectors, so its exchange energy is the sum of one term per set: the grid's
//! screened Cholesky factors, the one-center tensor `Delta W^SR` and the
//! compensation charges. Beside them stand the spheres' frozen semilocal
//! short-range exchange the hybrid replaces (its linear term and its constant)
//! and the spin polarization of that term. [`ExchangePieces`] reports each,
//! already multiplied by `-fraction`, so they add up to the hybrid's
//! `exact_energy` that the Kohn-Sham energy includes. It exists for diagnosis:
//! which piece of the exchange energy moves with the grid, the basis or the
//! dataset.
use super::{integrals::Eri, scf, MolecularIntegrals};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The terms of the hybrid's exact-exchange energy (Hartree), each with its sign.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExchangePieces {
    /// `-a E_x[grid pairs]`: the smooth pair densities on the grid.
    pub grid: f64,
    /// `-a E_x[Delta W^SR]`: the one-center remainder of the spheres.
    pub one_center: f64,
    /// `-a E_x[compensation]`: the compensation charges (their grid matrices
    /// and mutual repulsion).
    pub compensation: f64,
    /// `-a V . D`: the linear term of the frozen semilocal exchange.
    pub frozen_linear: f64,
    /// `-a (X0 - V . D0)`: its constant.
    pub constant: f64,
    /// `-a P`: the polarization of the semilocal term (zero for a restricted density).
    pub polarization: f64,
    /// Not part of [`total`](Self::total): `-a (exact - frozen)`, the energy the
    /// spheres' semilocal short-range exchange would add if it were evaluated on
    /// the current density instead of linearized at the reference atom.
    pub linearization: f64,
}

impl ExchangePieces {
    /// The sum, the hybrid's exact-exchange energy.
    pub fn total(&self) -> f64 {
        self.grid
            + self.one_center
            + self.compensation
            + self.frozen_linear
            + self.constant
            + self.polarization
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The pieces of the exact-exchange energy of `functional` at the orthonormal
    /// frame spin densities `d` (one restricted or two); `None` for a functional
    /// without screened exchange. Every piece is formed in the scalar `R` of the calculation and
    /// reported as the float64 number it rounds to.
    pub fn exchange_pieces(
        &self,
        functional: &str,
        d: &[Matrix<R>],
    ) -> Result<Option<ExchangePieces>> {
        let Some(screening) = self.screening(functional)? else {
            return Ok(None);
        };
        let m = self.m();
        let spins = R::constant(if d.len() == 1 { 2. } else { 1. });
        let a = R::constant(screening.fraction);
        let half = R::constant(0.5);
        let (mut grid, mut one_center, mut compensation) = (R::ZERO, R::ZERO, R::ZERO);
        let (mut frozen_linear, mut polarization, mut linearization) = (R::ZERO, R::ZERO, R::ZERO);
        let constant = -(a * R::constant(screening.constant));
        let pieces = |grid: R,
                      one_center: R,
                      compensation: R,
                      frozen_linear: R,
                      polarization: R,
                      linearization: R| {
            Some(ExchangePieces {
                grid: grid.report(),
                one_center: one_center.report(),
                compensation: compensation.report(),
                frozen_linear: frozen_linear.report(),
                constant: constant.report(),
                polarization: polarization.report(),
                linearization: linearization.report(),
            })
        };
        let Eri::Augmented {
            base, correction, ..
        } = &*screening.eri
        else {
            for density in d {
                let (_, k) = scf::jk(&screening.eri, m, density);
                grid -= half * a * (density * &k).trace().re * spins;
            }
            return Ok(pieces(
                grid,
                one_center,
                compensation,
                frozen_linear,
                polarization,
                linearization,
            ));
        };
        for density in d {
            let (_, k) = scf::jk(base, m, density);
            grid -= half * a * (density * &k).trace().re * spins;
            let real = density.map(|v| v.re);
            for (index, (weight, factor)) in correction.iter().enumerate() {
                let value = -half * a * R::constant(weight) * factor.trace_square(&real) * spins;
                if index < correction.centered_count() {
                    one_center += value;
                } else {
                    compensation += value;
                }
            }
            if let Some(frozen) = &screening.one_body {
                frozen_linear -= a * (&real * frozen.map(R::constant)).trace() * spins;
            }
        }
        if let Some(spin) = &screening.spin {
            let up = d[0].map(|v| v.re);
            let down = d.get(1).map_or_else(|| up.clone(), |d| d.map(|v| v.re));
            if d.len() == 2 {
                polarization = -(a * spin.polarization(&self.context, &up, &down)?.0);
            }
            let (exact, frozen) = spin.semilocal(&self.context, &up, &down)?;
            linearization = -(a * (exact - frozen));
        }
        Ok(pieces(
            grid,
            one_center,
            compensation,
            frozen_linear,
            polarization,
            linearization,
        ))
    }
}
