//! Finite-size corrections for supercell calculations (Hartree atomic units).
//!
//! Includes:
//! - `kzk`: The Kwee-Zhang-Krakauer size-dependent LDA (density functional).
//! - `mpc`: The Model Periodic Coulomb scheme with Madelung double-counting correction.
//! - `ccmh`: The Chiesa-Ceperley-Martin-Holzmann structure factor extrapolation.
//! - `two_body`: Pair tensors, density matrices and densities the schemes read.
//! - `reciprocal`: The Fourier side of MPC and CCMH on a quadrature grid.
//!
//! Every kernel runs in float32 or float64 arithmetic ([`FiniteReal`]).

pub mod ccmh;
pub mod geometry;
pub mod kzk;
pub mod mpc;
pub mod reciprocal;
pub mod two_body;

pub use ccmh::{
    ccmh_extrapolate, ccmh_images, connected_structure_factor, dipole_images, grid_transforms,
    reciprocal_shells, structure_factor, wave_magnitudes, Ccmh, CcmhShell, LowDimensional,
    StructureFactor, DEFAULT_SHELLS, LOW_DIMENSIONAL_MULTIPLES, QUADRATIC_REGIME_SPREAD,
};
pub use kzk::{
    branch_densities, kzk, kzk_flexible, kzk_weighted, Fit, Kzk, Vacuum, DENSITY_FLOOR,
    HARTREE_PER_RYDBERG,
};
pub use mpc::{mpc_from_hole_energies, verify_hole_trace, Mpc};

use mandacaru_math::smearing::Erfc;
use mandacaru_math::{Error, Real, Result};

/// The scalar of the finite-size kernels: f32 or f64.
pub trait FiniteReal: Real + Erfc + std::iter::Sum + mandacaru_models::xc::Scalar {}
impl<R: Real + Erfc + std::iter::Sum + mandacaru_models::xc::Scalar> FiniteReal for R {}

/// A float64 constant (or a geometry number) rounded once into `R`.
pub fn lit<R: Real>(value: f64) -> R {
    nalgebra::convert(value)
}

/// The two scopes of a supercell result, kept apart: `volume` and the totals are per
/// supercell, `n_cells` is the number of primitive cells it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scope<R = f64> {
    pub n_cells: usize,
    pub volume: R,
}

impl<R: Real> Scope<R> {
    pub fn new(n_cells: usize, volume: R) -> Result<Self> {
        if n_cells == 0 {
            return Err(Error::Invalid(
                "a supercell holds at least one primitive cell".into(),
            ));
        }
        if !nalgebra::ComplexField::is_finite(&volume) || volume <= R::ZERO {
            return Err(Error::Invalid(format!(
                "the supercell volume must be finite and positive, got {volume}"
            )));
        }
        Ok(Self { n_cells, volume })
    }

    /// A per-supercell total expressed per primitive cell.
    pub fn per_cell(&self, supercell_total: R) -> R {
        supercell_total / lit(self.n_cells as f64)
    }
}
