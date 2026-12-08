//! The grid side of every exchange-correlation evaluation, shared by the molecular and crystal
//! engines, their kernels and the spinor (Pauli) channels: the gradients of a set of fields, the
//! spin-gradient contractions a point function reads, the flux it returns, and the divergence
//! that turns the flux into a potential. The gradient operator is the one difference between the
//! engines ([`GradientOperator`]: the molecular nine-point [`Stencil`], the crystal's spectral
//! derivative), so each piece is written once and monomorphized per operator and per real type.
//!
//! The pieces keep the arithmetic of the loops they replaced exactly (the order of every sum), so
//! a caller's numbers do not move. What differs between callers stays with them: the clamps and
//! the smooth core of the densities, the points a mask leaves out, and the order the energy is
//! summed in.
use super::xc;
use mandacaru_math::gemm::Real;
use mandacaru_math::{Context, Result, SpatialGrid};
use std::iter::Sum;
use std::ops::SubAssign;

/// The real type of a grid evaluation: `f64` or `f32`. Every grid routine below is written once
/// over it, so a float32 run holds its fields, its stencil sums and its point values in float32
/// and a stray float64 is a type error.
pub trait GridReal: Real + Sum {
    /// A total density (the sum of the two spin densities) at or below this is a point the
    /// gradient terms leave out.
    const WEIGHT_CUTOFF: Self;
    /// How many grid points a sum adds up before the partial sum joins the running total: `1` is
    /// the plain running sum, which is what a float64 calculation has always done; a float32 sum
    /// over a few hundred thousand points adds in runs, so that the running total never absorbs
    /// terms below its own rounding ([`RunningSum`], [`chunked_sum`]).
    const SUM_CHUNK: usize;
    /// The energy per volume and seven partials of `kind` at one point
    /// ([`xc::point_partials_as`]).
    fn point(
        kind: super::Semilocal,
        values: [Self; 7],
        relativistic: bool,
    ) -> Result<(Self, [Self; 7])>;
    /// The nonlocal correlation of a total density and its gradient contraction.
    fn nonlocal(
        ctx: &Context,
        grid: &SpatialGrid,
        total: &[Self],
        sigma: &[Self],
        b: f64,
    ) -> Result<super::nonlocal::TermsOf<Self>>;
}

/// A total density (the sum of the two spin densities) at or below this is a point the gradient
/// terms leave out: no contraction, no flux.
pub const WEIGHT_CUTOFF: f64 = 1e-10;

/// The sum of `terms` in runs of [`GridReal::SUM_CHUNK`]: each run is added up from zero and
/// joins the running total. Where a run is one term this is the plain running sum.
pub fn chunked_sum<R: GridReal>(terms: impl Iterator<Item = R>) -> R {
    let mut sum = RunningSum::new();
    for term in terms {
        sum.add(term);
    }
    sum.value()
}

/// A sum that terms join one at a time, in runs of [`GridReal::SUM_CHUNK`] (as [`chunked_sum`]
/// adds an iterator): for a sum over a grid taken a block of points at a time.
pub struct RunningSum<R: GridReal> {
    total: R,
    run: R,
    length: usize,
}

impl<R: GridReal> RunningSum<R> {
    /// The empty sum.
    pub fn new() -> Self {
        Self {
            total: R::ZERO,
            run: R::ZERO,
            length: 0,
        }
    }
    /// Add `term`.
    pub fn add(&mut self, term: R) {
        self.run += term;
        self.length += 1;
        if self.length == R::SUM_CHUNK {
            self.total += self.run;
            self.run = R::ZERO;
            self.length = 0;
        }
    }
    /// The sum of the terms added.
    pub fn value(&self) -> R {
        self.total + self.run
    }
}

impl<R: GridReal> Default for RunningSum<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// The derivative of a grid field along a Cartesian axis.
pub trait GradientOperator<T = f64> {
    /// `out = d field / d x_axis` on the grid's `n` points.
    fn derivative(&mut self, field: &[T], axis: usize, out: &mut [T]) -> Result<()>;
}

/// The molecular operator: [`xc::derivative`], the orthorhombic nine-point stencil.
pub struct Stencil<'a>(pub &'a SpatialGrid);

impl<T: GridReal> GradientOperator<T> for Stencil<'_> {
    fn derivative(&mut self, field: &[T], axis: usize, out: &mut [T]) -> Result<()> {
        xc::derivative(self.0, field, axis, out)
    }
}

/// The three axis derivatives of each of `channels` fields of `n` points: `gradients` is
/// `[channel][axis][point]`.
pub fn field_gradients<T, G: GradientOperator<T>>(
    op: &mut G,
    fields: &[T],
    channels: usize,
    n: usize,
    gradients: &mut [T],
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
pub fn subtract_divergence<T: Copy + SubAssign, G: GradientOperator<T>>(
    op: &mut G,
    flux: &[T],
    channels: usize,
    n: usize,
    potentials: &mut [T],
    work: &mut [T],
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
pub fn contractions<T: GridReal>(gradients: &[T], n: usize, k: usize) -> [T; 3] {
    let mut sigma = [T::default(); 3];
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
pub fn store_flux<T: GridReal>(
    partials: [T; 3],
    gradients: &[T],
    n: usize,
    k: usize,
    flux: &mut [T],
) {
    let two = T::constant(2.);
    for a in 0..3 {
        let u = gradients[a * n + k];
        let d = gradients[(3 + a) * n + k];
        flux[a * n + k] = two * partials[0] * u + partials[1] * d;
        flux[(3 + a) * n + k] = two * partials[2] * d + partials[1] * u;
    }
}
