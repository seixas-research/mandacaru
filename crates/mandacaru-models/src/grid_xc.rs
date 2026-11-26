//! The grid side of every exchange-correlation evaluation, shared by the molecular and crystal
//! engines, their kernels and the spinor (Pauli) channels: the gradients of a set of fields, the
//! spin-gradient contractions a point function reads, the flux it returns, and the divergence
//! that turns the flux into a potential. The gradient operator is the one difference between the
//! engines ([`GradientOperator`]: the molecular nine-point [`Stencil`], the crystal's spectral
//! derivative), so each piece is written once and monomorphized per operator.
//!
//! The pieces keep the arithmetic of the loops they replaced exactly (the order of every sum), so
//! a caller's numbers do not move. What differs between callers stays with them: the clamps and
//! the smooth core of the densities, the points a mask leaves out, and the order the energy is
//! summed in.
use super::xc;
use mandacaru_math::{Result, SpatialGrid};

/// A total density (the sum of the two spin densities) at or below this is a point the gradient
/// terms leave out: no contraction, no flux.
pub const WEIGHT_CUTOFF: f64 = 1e-10;

/// The derivative of a grid field along a Cartesian axis.
pub trait GradientOperator {
    /// `out = d field / d x_axis` on the grid's `n` points.
    fn derivative(&mut self, field: &[f64], axis: usize, out: &mut [f64]) -> Result<()>;
}

/// The molecular operator: [`xc::derivative`], the orthorhombic nine-point stencil.
pub struct Stencil<'a>(pub &'a SpatialGrid);

impl GradientOperator for Stencil<'_> {
    fn derivative(&mut self, field: &[f64], axis: usize, out: &mut [f64]) -> Result<()> {
        xc::derivative(self.0, field, axis, out)
    }
}

/// The three axis derivatives of each of `channels` fields of `n` points: `gradients` is
/// `[channel][axis][point]`.
pub fn field_gradients<G: GradientOperator>(
    op: &mut G,
    fields: &[f64],
    channels: usize,
    n: usize,
    gradients: &mut [f64],
) -> Result<()> {
    for c in 0..channels {
        for a in 0..3 {
            op.derivative(
                &fields[c * n..(c + 1) * n],
                a,
                &mut gradients[(c * 3 + a) * n..(c * 3 + a + 1) * n],
            )?;
        }
    }
    Ok(())
}

/// `potentials[c] -= div flux[c]` for each of `channels` channels: `flux` is
/// `[channel][axis][point]`, `work` one field of `n` points.
pub fn subtract_divergence<G: GradientOperator>(
    op: &mut G,
    flux: &[f64],
    channels: usize,
    n: usize,
    potentials: &mut [f64],
    work: &mut [f64],
) -> Result<()> {
    for c in 0..channels {
        for a in 0..3 {
            op.derivative(&flux[(c * 3 + a) * n..(c * 3 + a + 1) * n], a, work)?;
            for k in 0..n {
                potentials[c * n + k] -= work[k];
            }
        }
    }
    Ok(())
}

/// `(s_uu, s_ud, s_dd)` at point `k` of the two spin gradients `gradients` (`[spin][axis][n]`).
pub fn contractions(gradients: &[f64], n: usize, k: usize) -> [f64; 3] {
    let mut sigma = [0.; 3];
    for a in 0..3 {
        let u = gradients[a * n + k];
        let d = gradients[(3 + a) * n + k];
        sigma[0] += u * u;
        sigma[1] += u * d;
        sigma[2] += d * d;
    }
    sigma
}

/// The flux `dE/d(grad n_s)` at point `k` from the contraction partials `(f_uu, f_ud, f_dd)`
/// and the spin gradients, into `flux` (`[spin][axis][n]`).
pub fn store_flux(partials: [f64; 3], gradients: &[f64], n: usize, k: usize, flux: &mut [f64]) {
    for a in 0..3 {
        let u = gradients[a * n + k];
        let d = gradients[(3 + a) * n + k];
        flux[a * n + k] = 2. * partials[0] * u + partials[1] * d;
        flux[(3 + a) * n + k] = 2. * partials[2] * d + partials[1] * u;
    }
}
