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
    /// `mu / n` or `omega~` below which the noncollinear gradient reduction takes a Gauss-rule
    /// estimate of the removable quotient `d`
    /// ([`noncollinear_gga::SERIES_BELOW`](super::noncollinear_gga::SERIES_BELOW) is the float64 value).
    const SERIES_BELOW: Self;
    /// `mu / n` or `omega~` below which the quantities that carry `1 / mu` or `1 / omega` come
    /// from the point Hessian: about the square root of the rounding, where the quotient's error
    /// and the series' truncation meet.
    const FLOOR: Self;
    /// The resolved `omega~` below which `omega` is taken as small whatever the ratio says: the
    /// mixture quotient carries `eps / (mu~ NOISE_BELOW)` of relative error at best.
    const NOISE_BELOW: Self;
    /// `mu / n` and `omega~` both below which `d` is the Hessian's mixed derivative.
    const ORIGIN: Self;
    /// The relative size of a frame density `(n -+ |m|) / 2` around zero that is the rounding of a
    /// difference of two numbers of size `n` ([`crate::frame_clamp::DENSITY_NOISE`] is the
    /// float64 value).
    const DENSITY_NOISE: Self;
    /// The relative size of a kinetic frame density below zero that is the same rounding.
    const KINETIC_NOISE: Self;
    /// The energy per volume of `kind`, its five partials and their symmetric second partials at
    /// `(up, down, uu, ud, dd)` ([`xc::point_hessian_as`]).
    fn point_hessian(
        kind: super::Semilocal,
        values: [Self; 5],
        relativistic: bool,
    ) -> Result<(Self, [Self; 5], [[Self; 5]; 5])>;
    /// The value and the five partials along a curve whose arguments are series to second order
    /// ([`xc::curve_function`]).
    fn point_curve(
        kind: super::Semilocal,
        values: [[Self; 3]; 5],
        relativistic: bool,
    ) -> Result<([Self; 3], [[Self; 3]; 5])>;
    /// The value, partials and second partials along such a curve ([`xc::curve_hessian`]).
    fn point_curve_hessian(
        kind: super::Semilocal,
        values: [[Self; 3]; 5],
        relativistic: bool,
    ) -> Result<([Self; 3], [[Self; 3]; 5], [[[Self; 3]; 5]; 5])>;
    /// The seven partials of r2SCAN along a curve whose arguments are series to second order
    /// ([`xc::curve_partials_meta_relativistic`]).
    fn point_curve_meta(values: [[Self; 3]; 7], relativistic: bool) -> Result<[[Self; 3]; 7]>;
    /// The slope kink of the exchange hole inside a spin channel of density `n`
    /// ([`xc::hole_kink_gradient_as`]).
    fn hole_kink(n: Self) -> Option<[Self; 3]>;
    /// The energy per volume and seven partials of `kind` at one point
    /// ([`xc::point_partials_as`]).
    fn point(
        kind: super::Semilocal,
        values: [Self; 7],
        relativistic: bool,
    ) -> Result<(Self, [Self; 7])>;
    /// The relative size (`mu / n`, `2 omega / (g + C)`, `|T| / tau_0`) below which a quotient of
    /// the noncollinear meta-GGA takes the Gauss mean along that variable
    /// ([`noncollinear_meta::SERIES_META`](super::noncollinear_meta::SERIES_META) is the float64
    /// value).
    const META_SERIES: Self;
    /// `sqrt(g + C) <= META_GRADIENT_NOISE n^(4/3)`: the gradients of the meta-GGA point are
    /// round-off ([`noncollinear_meta::GRADIENT_NOISE`](super::noncollinear_meta::GRADIENT_NOISE)).
    const META_GRADIENT_NOISE: Self;
    /// The relative size of `mu`, `omega` or `|T|` below which the meta-GGA kernel takes the
    /// shifted mean ([`noncollinear_meta::FLOOR`](super::noncollinear_meta::FLOOR)).
    const META_FLOOR: Self;
    /// The relative shift of that mean ([`noncollinear_meta::SHIFT`](super::noncollinear_meta::SHIFT)).
    const META_SHIFT: Self;
    /// The relative size of every spin quantity below which a point is unpolarized for the
    /// meta-GGA kernel ([`noncollinear_meta::UNPOLARIZED`](super::noncollinear_meta::UNPOLARIZED)).
    const META_UNPOLARIZED: Self;
    /// The relative step of the central difference of the meta-GGA kernel along a change (its
    /// second change at a magnetized point).
    const META_STEP: Self;
    /// The energy per volume of r2SCAN, its seven partials and their second partials at one
    /// point ([`xc::point_hessian_meta_as`]).
    #[allow(clippy::type_complexity)]
    fn point_hessian_meta(
        values: [Self; 7],
        relativistic: bool,
    ) -> Result<(Self, [Self; 7], [[Self; 7]; 7])>;
    /// The same with the third partials ([`xc::point_third_meta_as`]).
    fn point_third_meta(
        values: [Self; 7],
        relativistic: bool,
    ) -> Result<xc::MetaThirdPartials<Self>>;
    /// The energy density and the 16 partials of the noncollinear gradient reduction at `fields`
    /// ([`noncollinear_gga::evaluate`](super::noncollinear_gga::evaluate) in this type): the
    /// point of the potential, in the arithmetic of the kernel's [`Self::noncollinear_record`].
    fn noncollinear_point(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<Self>,
    ) -> Result<super::noncollinear_gga::Partials<Self>>;
    /// The Hessian tape of the noncollinear gradient reduction at `fields`
    /// ([`noncollinear_gga::record`](super::noncollinear_gga::record) in this type).
    fn noncollinear_record(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<Self>,
    ) -> Result<Vec<Self>>;
    /// The slope of the reduction's partials along `change` from the tape of `fields`
    /// ([`noncollinear_gga::directional_replayed`](super::noncollinear_gga::directional_replayed)).
    fn noncollinear_slope(
        point: &super::noncollinear_gga::Semilocal,
        tape: &[Self],
        fields: &super::noncollinear_gga::Fields<Self>,
        change: &super::noncollinear_gga::Fields<Self>,
    ) -> Result<super::noncollinear_gga::Partials<Self>>;
    /// Half the second change of the reduction's partials along `change`
    /// ([`noncollinear_gga::second_change`](super::noncollinear_gga::second_change)).
    fn noncollinear_second(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<Self>,
        change: &super::noncollinear_gga::Fields<Self>,
    ) -> Result<super::noncollinear_gga::Partials<Self>>;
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
