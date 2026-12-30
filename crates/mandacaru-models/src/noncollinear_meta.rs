//! The noncollinear meta-GGA (r2SCAN) on the Pauli fields: the four-branch extension of the
//! noncollinear gradient reduction.
//!
//! A spinor state's meta-GGA sees the charge `n`, the magnetization `m`, their gradients, the
//! kinetic density `tau_0` and the spin kinetic density `T = tau_vec`: twenty quantities a point.
//! The collinear point function `f(n_up, n_dn, s_uu, s_ud, s_dd, tau_up, tau_dn)` is lifted to them
//! with no frame, no axis and no `|m|`-kink:
//!
//! ```text
//! H(mu', beta, gamma) = f(max((n + mu') / 2, 0), max((n - mu') / 2, 0),
//!                         S + beta / 2, (g - C) / 4, S - beta / 2,
//!                         max((tau_0 + gamma) / 2, 0), max((tau_0 - gamma) / 2, 0))
//! f~ = A + kappa q1 + kappa_T q2 + lambda q3
//! A  = mean of H(mu, +-omega, +-|T|)
//! q1 = [mixed difference of H in (mu, beta), averaged over gamma = +-|T|] / (mu omega)
//! q2 = [mixed difference of H in (mu, gamma), averaged over beta = +-omega] / (mu |T|)
//! q3 = [mixed difference of H in (beta, gamma) at mu] / (omega |T|)
//! ```
//!
//! with `g = |grad n|^2`, `C = sum (d_i m_a)^2`, `S = (g + C) / 4`, `w_a = grad n . grad m_a`,
//! `mu = |m|`, `omega = |w|`, `kappa = m . w`, `kappa_T = m . T`, `lambda = w . T`, and the mixed
//! difference `D(a, b) = (Phi(a, b) - Phi(a, -b) - Phi(-a, b) + Phi(-a, -b)) / 4`. It is the
//! four-branch mixture `sum_{b, b'} (1 + b c + b' c_T + b b' w^.T^) h(b, b') / 4` written so that
//! each quotient is analytic (the swap symmetry of `f` makes each mixed difference odd in both of
//! its variables). A collinear state (`m`, `w`, `T` along one axis) gives the unrestricted `f`
//! exactly; the energy is invariant under a global rotation of the spin vectors.
//!
//! Each quotient is evaluated in the regimes of the gradient layer ([`super::noncollinear_gga`]),
//! chosen by the relative sizes `mu / n`, `2 omega / (g + C)` and `|T| / tau_0` (`omega` small where
//! the gradients are round-off, [`GRADIENT_NOISE`]): the quotient of branch values where both
//! variables are at least [`SERIES_META`]; a Gauss mean of the first derivative along the
//! smaller one otherwise; the mean of the mixed second derivative (a value, its slope not carried)
//! where both are below `ORIGIN`. The partials are carried through by a dual number with twenty
//! slopes, the point function entering through its partials and, at the Gauss nodes, its Hessian.
//!
//! # The kernel
//!
//! [`hessian`] is the twenty-by-twenty matrix of second partials of the energy density, the
//! kernel of the response: the same reduction carried on a dual number whose value is itself a
//! dual number with twenty slopes, so one pass gives every column (the point function entering
//! through its Hessian and, at the Gauss nodes, its third partials). Where `mu`, `omega`
//! or `|T|` is below [`FLOOR`] of its scale the unit vectors `m^`, `w^`, `T^` are not defined. Where
//! all three spin quantities are (the whole grid of a Kramers-unpolarized reference) the Hessian has
//! a closed form in the point function's Hessian ([`unpolarized_hessian`]); where only some are,
//! it is the mean of the Hessians at the two points shifted by `+-` [`SHIFT`] along one axis in `m`,
//! `grad m` and `T` together. The
//! energy density is even in that shift (the spin swap) and analytic, so the mean is the Hessian to
//! `SHIFT^2` of its scale. There the three quotients enter as values: their prefactors `kappa`,
//! `kappa_T`, `lambda` are of the shift's order, so every term their slopes reach is odd in the
//! shift (it cancels in the mean) or of its second order.
//!
//! # The real type
//!
//! Every routine is written once over the real type `T` of the fields ([`GridReal`]: `f64` or
//! `f32`): the fields, the point function's partials, the reduction, the quotients' regimes and
//! their thresholds are numbers of `T` (the thresholds are the per-type constants of
//! [`GridReal`]; [`SERIES_META`] and the others here are their float64 values). A literal of the
//! algorithm is rounded once into `T`. There is no float64 island in a float32 evaluation.
use super::grid_xc::GridReal;
use super::noncollinear_gga::RULE;
use super::{invalid, Semilocal};
use crate::frame_clamp::Clamp;
use mandacaru_math::{running_sum, Real, Result};
use nalgebra::RealField;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The relative size (`mu / n`, `2 omega / (g + C)`, `|T| / tau_0`) below which a quotient takes the
/// Gauss mean along that variable instead of the quotient of branch values. Lower than the
/// gradient layer's `SERIES_BELOW` (3e-2): a meta-GGA's iso-orbital indicator `alpha` is steep in
/// the density and the contractions where `tau` is near the von Weizsaecker `tau_W` (a one-orbital
/// minority channel in a density tail: `d f / d s_dd` from -9e-3 to +2.4 over the last quarter of a
/// branch interval of 13 % in `s`, H2 with three electrons, 2026-11-25), so a four-node rule over
/// a finite interval misses; the quotient's round-off, about `1e-16 / ratio`, is 1e-12 here.
pub const SERIES_META: f64 = 1e-4;
/// `sqrt(g + C) <= GRADIENT_NOISE n^(4/3)`: the gradients are round-off (a symmetry point of a
/// molecule, a bond midpoint), and `omega / (g + C)` says nothing about the gradient split; it is
/// then taken as small (its interval is round-off, where any rule is exact).
pub const GRADIENT_NOISE: f64 = 1e-9;
/// The relative size of `mu`, `omega` or `|T|` below which the kernel takes the shifted mean.
pub const FLOOR: f64 = 2e-8;
/// The relative shift of the kernel's mean (of `n` in `m`, of `grad n` in `grad m`, of `tau_0` in
/// `T`): its error is `SHIFT^2`, its points' ratios `SHIFT`, above [`FLOOR`].
pub const SHIFT: f64 = 1e-6;

/// A literal of an algorithm, rounded once into `T`.
fn lit<T: Real>(v: f64) -> T {
    T::constant(v)
}
/// The larger of two numbers of `T` (`RealField::max`: the `f64::max` of a float64 run).
fn max<T: Real>(a: T, b: T) -> T {
    RealField::max(a, b)
}
/// The smaller of two numbers of `T`.
fn min<T: Real>(a: T, b: T) -> T {
    RealField::min(a, b)
}
/// `x^(4/3)` of a nonnegative density: the scale of the gradients' round-off.
fn four_thirds<T: Real>(x: T) -> T {
    nalgebra::ComplexField::powf(x, lit(4. / 3.))
}

/// A collinear meta-GGA point function of `(n_up, n_dn, s_uu, s_ud, s_dd, tau_up, tau_dn)` with
/// the swap symmetry of the spins.
/// Value and first partials of a 7-variable meta-GGA point function.
pub type MetaPointPartials<T = f64> = (T, [T; 7]);
/// Value, first partials, and symmetric Hessian of a 7-variable meta-GGA point function.
pub type MetaPointHessian<T = f64> = (T, [T; 7], [[T; 7]; 7]);
/// Value, first, second, and third partials of a 7-variable meta-GGA point function.
pub type MetaPointThird<T = f64> = (T, [T; 7], [[T; 7]; 7], [[[T; 7]; 7]; 7]);

pub trait MetaPoint<T: GridReal = f64> {
    /// The value and the seven partials.
    fn partials(&self, x: [T; 7]) -> Result<MetaPointPartials<T>>;
    /// The value, the partials and the symmetric matrix of second partials.
    fn hessian(&self, x: [T; 7]) -> Result<MetaPointHessian<T>>;
    /// [`Self::hessian`] with the third partials `T[i][j][k]`.
    fn third(&self, x: [T; 7]) -> Result<MetaPointThird<T>>;
    /// The seven partials along the curve `x(t) = x[.][0] + t x[.][1] + t^2 x[.][2]`: their
    /// coefficients of `1`, `t` and `t^2` (`h x_1` and `h x_2 + T(x_1, x_1) / 2` for the last two),
    /// with no third partial formed. The default forms them ([`Self::third`]); the engine's
    /// r2SCAN evaluates the curve itself.
    fn curve(&self, x: [[T; 3]; 7]) -> Result<[[T; 3]; 7]> {
        let (_, p, h, t) = self.third(x.map(|c| c[0]))?;
        Ok(std::array::from_fn(|j| {
            let mut c1 = T::ZERO;
            let mut c2 = T::ZERO;
            for k in 0..7 {
                c1 += h[j][k] * x[k][1];
                c2 += h[j][k] * x[k][2];
                for l in 0..7 {
                    c2 += lit::<T>(0.5) * t[j][k][l] * x[k][1] * x[l][1];
                }
            }
            [p[j], c1, c2]
        }))
    }
}

/// The engine's r2SCAN.
pub struct R2scan;

impl<T: GridReal> MetaPoint<T> for R2scan {
    fn partials(&self, x: [T; 7]) -> Result<MetaPointPartials<T>> {
        T::point(Semilocal::R2scan, x, false)
    }
    fn hessian(&self, x: [T; 7]) -> Result<MetaPointHessian<T>> {
        T::point_hessian_meta(x, false)
    }
    fn third(&self, x: [T; 7]) -> Result<MetaPointThird<T>> {
        T::point_third_meta(x, false)
    }
    fn curve(&self, x: [[T; 3]; 7]) -> Result<[[T; 3]; 7]> {
        T::point_curve_meta(x, false)
    }
}

/// The r2SCAN meta-GGA point function with optional scalar-relativistic exchange.
pub struct R2scanRelativistic(pub bool);

impl<T: GridReal> MetaPoint<T> for R2scanRelativistic {
    fn partials(&self, x: [T; 7]) -> Result<MetaPointPartials<T>> {
        T::point(Semilocal::R2scan, x, self.0)
    }
    fn hessian(&self, x: [T; 7]) -> Result<MetaPointHessian<T>> {
        T::point_hessian_meta(x, self.0)
    }
    fn third(&self, x: [T; 7]) -> Result<MetaPointThird<T>> {
        T::point_third_meta(x, self.0)
    }
    fn curve(&self, x: [[T; 3]; 7]) -> Result<[[T; 3]; 7]> {
        T::point_curve_meta(x, self.0)
    }
}

/// The twenty quantities at a point.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaFields<T = f64> {
    pub n: T,
    pub m: [T; 3],
    pub grad_n: [T; 3],
    /// `grad_m[i][a] = d_i m_a`.
    pub grad_m: [[T; 3]; 3],
    pub tau: T,
    /// The spin kinetic density `T = tau_vec`.
    pub t: [T; 3],
}

impl<T: Real> MetaFields<T> {
    /// The twenty quantities in the order of [`MetaPartials::to_array`].
    pub fn to_array(&self) -> [T; K] {
        let mut out = [T::ZERO; K];
        out[0] = self.n;
        out[1..4].copy_from_slice(&self.m);
        out[4..7].copy_from_slice(&self.grad_n);
        for i in 0..3 {
            out[7 + 3 * i..10 + 3 * i].copy_from_slice(&self.grad_m[i]);
        }
        out[16] = self.tau;
        out[17..20].copy_from_slice(&self.t);
        out
    }
    pub fn from_array(a: [T; K]) -> Self {
        Self {
            n: a[0],
            m: [a[1], a[2], a[3]],
            grad_n: [a[4], a[5], a[6]],
            grad_m: std::array::from_fn(|i| [a[7 + 3 * i], a[8 + 3 * i], a[9 + 3 * i]]),
            tau: a[16],
            t: [a[17], a[18], a[19]],
        }
    }
}

/// The energy density per volume and its partials in the twenty quantities.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaPartials<T = f64> {
    pub energy: T,
    pub n: T,
    pub m: [T; 3],
    pub flux_n: [T; 3],
    /// `flux_m[i][a] = d f / d (d_i m_a)`.
    pub flux_m: [[T; 3]; 3],
    pub tau: T,
    pub t: [T; 3],
}

impl<T: Real> MetaPartials<T> {
    /// The twenty partials, in the order of [`MetaFields::to_array`].
    pub fn to_array(&self) -> [T; K] {
        MetaFields {
            n: self.n,
            m: self.m,
            grad_n: self.flux_n,
            grad_m: self.flux_m,
            tau: self.tau,
            t: self.t,
        }
        .to_array()
    }
}

/// The number of quantities at a point.
pub const K: usize = 20;

/// The arithmetic the reduction runs in: the base type itself for the potential, [`Grad`] for the
/// kernel. Every one carries its numbers in [`Self::Base`], so a float32 reduction holds no
/// float64.
trait Num:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The real type of the numbers: `f64` or `f32`.
    type Base: GridReal;
    /// A base number as a quantity with no slope.
    fn of_base(v: Self::Base) -> Self;
    /// The plain value, for branches and floors.
    fn re(self) -> Self::Base;
    fn sqrt(self) -> Self;
    /// The point function's value and partials at `x`.
    fn partials<P: MetaPoint<Self::Base>>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7])>;
    /// The point function's value, partials and second partials at `x`.
    fn hessian<P: MetaPoint<Self::Base>>(f: &P, x: [Self; 7]) -> Result<MetaPointHessian<Self>>;
    /// A literal of the algorithm, rounded once into the base type.
    fn c(v: f64) -> Self {
        Self::of_base(lit(v))
    }
}

impl<T: GridReal> Num for T {
    type Base = T;
    fn of_base(v: T) -> Self {
        v
    }
    fn re(self) -> T {
        self
    }
    fn sqrt(self) -> Self {
        self.root()
    }
    fn partials<P: MetaPoint<T>>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7])> {
        f.partials(x)
    }
    fn hessian<P: MetaPoint<T>>(f: &P, x: [Self; 7]) -> Result<MetaPointHessian<T>> {
        f.hessian(x)
    }
}

/// A value and its slopes along the twenty quantities, the inner arithmetic of the kernel (the
/// outer [`D`] carries the first partials, this one their slopes: one pass gives the Hessian).
#[derive(Clone, Copy, Debug)]
struct Grad<T> {
    v: T,
    s: [T; K],
}

impl<T: GridReal> Add for Grad<T> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            s: std::array::from_fn(|i| self.s[i] + o.s[i]),
        }
    }
}
impl<T: GridReal> Sub for Grad<T> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            s: std::array::from_fn(|i| self.s[i] - o.s[i]),
        }
    }
}
// The product rule adds the two slope terms.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: GridReal> Mul for Grad<T> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            s: std::array::from_fn(|i| self.s[i] * o.v + self.v * o.s[i]),
        }
    }
}
// The quotient rule subtracts the slope of the divisor.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: GridReal> Div for Grad<T> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let v = self.v / o.v;
        Self {
            v,
            s: std::array::from_fn(|i| (self.s[i] - v * o.s[i]) / o.v),
        }
    }
}
impl<T: GridReal> Neg for Grad<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            s: self.s.map(|x| -x),
        }
    }
}

impl<T: GridReal> Num for Grad<T> {
    type Base = T;
    fn of_base(v: T) -> Self {
        Self { v, s: [T::ZERO; K] }
    }
    fn re(self) -> T {
        self.v
    }
    fn sqrt(self) -> Self {
        let v = self.v.root();
        let k = if v > T::ZERO {
            lit::<T>(0.5) / v
        } else {
            T::ZERO
        };
        Self {
            v,
            s: self.s.map(|x| x * k),
        }
    }
    fn partials<P: MetaPoint<T>>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7])> {
        let (value, p, h) = f.hessian(x.map(|v| v.v))?;
        let along = |row: &[T; 7]| -> [T; K] {
            std::array::from_fn(|q| running_sum((0..7).map(|j| row[j] * x[j].s[q])))
        };
        Ok((
            Grad {
                v: value,
                s: along(&p),
            },
            std::array::from_fn(|i| Grad {
                v: p[i],
                s: along(&h[i]),
            }),
        ))
    }
    fn hessian<P: MetaPoint<T>>(f: &P, x: [Self; 7]) -> Result<MetaPointHessian<Self>> {
        let (value, p, h, third) = f.third(x.map(|v| v.v))?;
        let along = |row: &[T; 7]| -> [T; K] {
            std::array::from_fn(|q| running_sum((0..7).map(|j| row[j] * x[j].s[q])))
        };
        Ok((
            Grad {
                v: value,
                s: along(&p),
            },
            std::array::from_fn(|i| Grad {
                v: p[i],
                s: along(&h[i]),
            }),
            std::array::from_fn(|i| {
                std::array::from_fn(|j| Grad {
                    v: h[i][j],
                    s: along(&third[i][j]),
                })
            }),
        ))
    }
}

/// A value and its slopes along the twenty quantities.
#[derive(Clone, Copy, Debug)]
struct D<S> {
    v: S,
    d: [S; K],
}

impl<S: Num> D<S> {
    fn c(v: f64) -> Self {
        Self::of_base(lit(v))
    }
    /// A base number with no slope.
    fn of_base(v: S::Base) -> Self {
        Self {
            v: S::of_base(v),
            d: [S::c(0.); K],
        }
    }
    /// The quantity times a literal.
    fn scale(self, s: f64) -> Self {
        self.scale_by(lit(s))
    }
    /// The quantity times a base number.
    fn scale_by(self, s: S::Base) -> Self {
        let k = S::of_base(s);
        Self {
            v: self.v * k,
            d: self.d.map(|x| x * k),
        }
    }
    /// `sqrt` of a nonnegative square, with a zero slope at zero (the analytic quantities that
    /// carry it are even in it).
    fn root(self) -> Self {
        if self.v.re() > S::Base::ZERO {
            let v = self.v.sqrt();
            let k = S::c(0.5) / v;
            Self {
                v,
                d: self.d.map(|x| x * k),
            }
        } else {
            Self::c(0.)
        }
    }
    /// `max(self, 0)` of a KINETIC frame density with the indicator of the unclamped branch (one
    /// at zero), one-sided: a value in `[-noise, 0)` is round-off of a nonnegative quantity, so it
    /// clamps to zero and keeps its slopes and the indicator one, and a tiny positive value is left
    /// as it is ([`Clamp::of`]).
    fn clamp_kinetic(self, noise: S::Base) -> (Self, S::Base) {
        self.clamped(Clamp::of(self.v.re(), noise))
    }
    /// The clamp of a frame DENSITY, two-sided: a value within `noise` of zero on either side is
    /// round-off, so a tiny positive value is set to exactly zero too (the collinear code has no
    /// minority density there, and the functional's slope in it is not continuous at zero;
    /// [`Clamp::of_density`]).
    fn clamp_density(self, noise: S::Base) -> (Self, S::Base) {
        let clamp = Clamp::of_density(self.v.re(), noise);
        let (mut kept, indicator) = self.clamped(clamp);
        // The empty spin channel keeps the slopes of its value: a spin flip fills it at second
        // order, and its kernel carries `f_{up,dn}`. Float64 only: the float32 kernel is
        // unchanged while float32 work is paused.
        if clamp == Clamp::Rounded && S::Base::TOLERANCE_UNIT == S::Base::ZERO {
            kept.v = self.v - S::of_base(self.v.re());
        }
        (kept, indicator)
    }
    fn clamped(self, clamp: Clamp) -> (Self, S::Base) {
        let kept = match clamp {
            Clamp::Open => self,
            Clamp::Rounded => Self {
                v: S::c(0.),
                d: self.d,
            },
            Clamp::Cut => Self::c(0.),
        };
        (kept, lit(clamp.indicator()))
    }
}

impl<S: Num> Add for D<S> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: std::array::from_fn(|i| self.d[i] + o.d[i]),
        }
    }
}
impl<S: Num> Sub for D<S> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: std::array::from_fn(|i| self.d[i] - o.d[i]),
        }
    }
}
// The product rule adds the two slope terms.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<S: Num> Mul for D<S> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: std::array::from_fn(|i| self.d[i] * o.v + self.v * o.d[i]),
        }
    }
}
impl<S: Num> Div for D<S> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let inv = S::c(1.) / o.v;
        let v = self.v * inv;
        Self {
            v,
            d: std::array::from_fn(|i| (self.d[i] - v * o.d[i]) * inv),
        }
    }
}
impl<S: Num> Neg for D<S> {
    type Output = Self;
    fn neg(self) -> Self {
        self.scale(-1.)
    }
}

fn dot<S: Num>(a: &[D<S>; 3], b: &[D<S>; 3]) -> D<S> {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The three odd variables of the branch function: the magnetization length `mu`, the gradient
/// split `beta` and the kinetic split `gamma`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Odd {
    Mu,
    Beta,
    Gamma,
}

/// `H` at one point: its first derivatives in the odd variables (with their own slopes, at the
/// Gauss nodes) and the second ones (plain values).
struct Eval<S: Num> {
    first: [D<S>; 3],
    second: [[S::Base; 3]; 3],
}

/// The invariants and branch inputs of a point.
struct Point<'a, P, S: Num> {
    f: &'a P,
    n: D<S>,
    /// `(s_uu, s_ud, s_dd)` of the branches `beta = +omega` and `-omega`, as sums of squares of
    /// exact differences (the gradient layer's `u_b`, `v_b`, `C_perp`): a minority gradient far
    /// below the majority's keeps its digits.
    plus: [D<S>; 3],
    minus: [D<S>; 3],
    tau: D<S>,
    /// The round-off band of the frame kinetic densities `(tau_0 -+ |T|) / 2` below zero.
    kinetic_band: S::Base,
    /// The magnitudes `mu`, `omega`, `|T|` and their relative sizes.
    size: [D<S>; 3],
    ratio: [S::Base; 3],
    /// The branch values `H(mu, +-omega, +-|T|)`, `[beta sign][gamma sign]` (`+` first): every
    /// corner of the mixture quotients is one of them (`H(-mu, -beta, -gamma) = H(mu, beta, gamma)`,
    /// the spin swap, as functions of the fields).
    corners: [[D<S>; 2]; 2],
    /// Only values are wanted (the kernel's frozen quotients): the Gauss nodes take the first
    /// partials alone.
    values_only: bool,
}

/// A point of the branch function: `mu'` and `gamma` as values, `beta` as its position `x` in
/// `[-1, 1]` between the branches `-omega` and `+omega` (the contractions are linear in it).
struct At<S: Num> {
    mu: D<S>,
    x: S::Base,
    gamma: D<S>,
}

impl<P: MetaPoint<S::Base>, S: Num> Point<'_, P, S> {
    /// The seven arguments of `f` at a point and their slopes in the odd variables (with the
    /// indicators of the density and kinetic clamps).
    fn arguments(&self, at: &At<S>) -> ([D<S>; 7], [[S::Base; 7]; 3]) {
        let (zero, half) = (S::Base::ZERO, lit::<S::Base>(0.5));
        // The frame densities are nonnegative in exact arithmetic: a value within the band of zero,
        // on either side, is rounding and is set to zero with its slopes kept. The kinetic frame
        // density has a one-sided band (see `DENSITY_NOISE` and `KINETIC_NOISE`).
        let noise = S::Base::DENSITY_NOISE * self.n.v.re().mag();
        let (up, iu) = ((self.n + at.mu).scale(0.5)).clamp_density(noise);
        let (dn, id) = ((self.n - at.mu).scale(0.5)).clamp_density(noise);
        let band = self.kinetic_band;
        let (tu, itu) = ((self.tau + at.gamma).scale(0.5)).clamp_kinetic(band);
        let (td, itd) = ((self.tau - at.gamma).scale(0.5)).clamp_kinetic(band);
        // The mean of the two branches with nonnegative weights.
        let (wp, wm) = (half * (S::Base::ONE + at.x), half * (S::Base::ONE - at.x));
        let [uu, ud, dd] =
            std::array::from_fn(|i| self.plus[i].scale_by(wp) + self.minus[i].scale_by(wm));
        let mut slopes = [[zero; 7]; 3];
        slopes[0][0] = half * iu;
        slopes[0][1] = -half * id;
        slopes[1][2] = half;
        slopes[1][4] = -half;
        slopes[2][5] = half * itu;
        slopes[2][6] = -half * itd;
        ([up, dn, uu, ud, dd, tu, td], slopes)
    }

    fn plain(x: &[D<S>; 7]) -> [S; 7] {
        // A diagonal contraction is nonnegative up to round-off (`omega <= (g + C) / 2`).
        let mut out = x.map(|v| v.v);
        for i in [2, 4] {
            if out[i].re() < S::Base::ZERO {
                out[i] = S::c(0.);
            }
        }
        out
    }

    /// The value of `H` and its slopes (first partials of `f`).
    fn value(&self, at: &At<S>) -> Result<D<S>> {
        let (x, _) = self.arguments(at);
        let (f, p) = S::partials(self.f, Self::plain(&x))?;
        let mut out = D {
            v: f,
            d: [S::c(0.); K],
        };
        for (j, xj) in x.iter().enumerate() {
            for i in 0..K {
                out.d[i] = out.d[i] + p[j] * xj.d[i];
            }
        }
        Ok(out)
    }

    /// The first derivatives of `H` in the odd variables with their slopes, and the second ones.
    fn full(&self, at: &At<S>, second: bool) -> Result<Eval<S>> {
        let (x, s) = self.arguments(at);
        if self.values_only && !second {
            let (_, p) = S::partials(self.f, Self::plain(&x))?;
            let first = std::array::from_fn(|a| {
                D::of_base(running_sum((0..7).map(|j| p[j].re() * s[a][j])))
            });
            return Ok(Eval {
                first,
                second: [[S::Base::ZERO; 3]; 3],
            });
        }
        let (_, p, h) = S::hessian(self.f, Self::plain(&x))?;
        let first = std::array::from_fn(|a| {
            let mut out = D {
                v: (0..7).fold(S::c(0.), |acc, j| acc + p[j] * S::of_base(s[a][j])),
                d: [S::c(0.); K],
            };
            for (k, xk) in x.iter().enumerate() {
                let weight = (0..7).fold(S::c(0.), |acc, j| acc + h[j][k] * S::of_base(s[a][j]));
                for i in 0..K {
                    out.d[i] = out.d[i] + weight * xk.d[i];
                }
            }
            out
        });
        let second = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                let mut sum = S::Base::ZERO;
                for j in 0..7 {
                    for k in 0..7 {
                        sum += h[j][k].re() * s[a][j] * s[b][k];
                    }
                }
                sum
            })
        });
        Ok(Eval { first, second })
    }

    /// The point with the pair `(a, b)` at `x a`, `y b` and the third variable at `sign c`.
    fn at(&self, pair: (Odd, Odd), x: S::Base, y: S::Base, third: (Odd, S::Base)) -> At<S> {
        let mut out = At {
            mu: D::c(0.),
            x: S::Base::ZERO,
            gamma: D::c(0.),
        };
        for (which, t) in [(pair.0, x), (pair.1, y), third] {
            match which {
                Odd::Mu => out.mu = self.size[0].scale_by(t),
                Odd::Beta => out.x = t,
                Odd::Gamma => out.gamma = self.size[2].scale_by(t),
            }
        }
        out
    }

    /// The third variable's signs: averaged over `+-` (`q1`, `q2`), or fixed at `+` (`q3`, `mu`).
    fn signs(average: bool) -> &'static [(f64, f64)] {
        if average {
            &[(1., 0.5), (-1., 0.5)]
        } else {
            &[(1., 1.)]
        }
    }

    /// The quotient `D(a, b) / (a b)` of the mixed difference over the pair `(a, b)`, the third
    /// variable `c` averaged over its signs or fixed.
    fn quotient(&self, a: Odd, b: Odd, c: Odd, average: bool) -> Result<D<S>> {
        let (size_a, size_b) = (self.size[a as usize], self.size[b as usize]);
        let (ra, rb) = (self.ratio[a as usize], self.ratio[b as usize]);
        // A corner of the mixture: the cached branch value of its signs, `mu`'s made `+` by the
        // spin swap.
        let corner = |signs: [f64; 3]| -> D<S> {
            let [sm, sb, sg] = if signs[0] < 0. {
                signs.map(|v| -v)
            } else {
                signs
            };
            debug_assert!(sm > 0.);
            self.corners[usize::from(sb < 0.)][usize::from(sg < 0.)]
        };
        let phi = |x: f64, y: f64| -> Result<D<S>> {
            let mut sum = D::c(0.);
            for &(sign, weight) in Self::signs(average) {
                let mut signs = [0.; 3];
                for (which, value) in [(a, x), (b, y), (c, sign)] {
                    signs[which as usize] = value;
                }
                sum = sum + corner(signs).scale(weight);
            }
            Ok(sum)
        };
        if min(ra, rb) >= S::Base::META_SERIES {
            let corners = [phi(1., 1.)?, phi(1., -1.)?, phi(-1., 1.)?, phi(-1., -1.)?];
            let mixed = (corners[0] - corners[1] - corners[2] + corners[3]).scale(0.25);
            return Ok(mixed / (size_a * size_b));
        }
        let rule = RULE.map(|(x, w)| (lit::<S::Base>(x), lit::<S::Base>(w)));
        if max(ra, rb) < S::Base::ORIGIN {
            // The corner: the mean of the mixed second derivative, a value.
            let mut sum = S::Base::ZERO;
            for &(sign, weight) in Self::signs(average) {
                let (sign, weight) = (lit::<S::Base>(sign), lit::<S::Base>(weight));
                for (x, wx) in rule {
                    for (y, wy) in rule {
                        let e = self.full(&self.at((a, b), x, y, (c, sign)), true)?;
                        sum += weight * wx * wy * e.second[a as usize][b as usize];
                    }
                }
            }
            return Ok(D::of_base(sum));
        }
        // One variable small: a Gauss mean of the first derivative along it, the other a
        // difference of its two signs.
        let (small, size_large, swap) = if ra <= rb {
            (a, size_b, false)
        } else {
            (b, size_a, true)
        };
        let mean = |sign_large: f64| -> Result<D<S>> {
            let sign_large = lit::<S::Base>(sign_large);
            let mut sum = D::c(0.);
            for &(sign, weight) in Self::signs(average) {
                let (sign, weight) = (lit::<S::Base>(sign), lit::<S::Base>(weight));
                for (t, w) in rule {
                    let (x, y) = if swap {
                        (sign_large, t)
                    } else {
                        (t, sign_large)
                    };
                    let e = self.full(&self.at((a, b), x, y, (c, sign)), false)?;
                    sum = sum + e.first[small as usize].scale_by(weight * w);
                }
            }
            Ok(sum)
        };
        Ok((mean(1.)? - mean(-1.)?) / size_large.scale(2.))
    }
}

/// The energy density and its slopes of the point function `f` lifted to the twenty quantities
/// `x` (each with its own slope in the arithmetic `S`).
/// With `frozen` the three quotients take those values, their slopes not carried (the kernel's
/// shifted points, where every term their slopes reach is odd in the shift or of its second
/// order). Returns the energy density with its slopes and the quotients' values.
fn lift<P: MetaPoint<S::Base>, S: Num>(
    f: &P,
    x: [S; K],
    frozen: Option<[S::Base; 3]>,
) -> Result<(D<S>, [S::Base; 3])> {
    lift_with(f, x, frozen, false)
}

/// [`lift`]; with `values_only` the quotients' slopes are not wanted (their Gauss nodes take the
/// first partials alone).
fn lift_with<P: MetaPoint<S::Base>, S: Num>(
    f: &P,
    x: [S; K],
    frozen: Option<[S::Base; 3]>,
    values_only: bool,
) -> Result<(D<S>, [S::Base; 3])> {
    type B<S> = <S as Num>::Base;
    let zero = B::<S>::ZERO;
    if x.iter().any(|v| !v.re().is_finite_value()) {
        return Err(invalid("the noncollinear meta-GGA needs finite fields"));
    }
    let var = |i: usize| {
        let mut d = [S::c(0.); K];
        d[i] = S::c(1.);
        D { v: x[i], d }
    };
    let n = var(0);
    let m: [D<S>; 3] = std::array::from_fn(|a| var(1 + a));
    let gn: [D<S>; 3] = std::array::from_fn(|i| var(4 + i));
    let gm: [[D<S>; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|a| var(7 + 3 * i + a)));
    let tau = var(16);
    let t: [D<S>; 3] = std::array::from_fn(|a| var(17 + a));
    let mu = dot(&m, &m).root();
    // Below the engine's weight cutoff (on the clamped sum of the frame densities) the meta-GGA is
    // zero, as the collinear evaluation's.
    let half = lit::<B<S>>(0.5);
    let (nv, muv) = (n.v.re(), mu.v.re());
    let total = max(nv + muv, zero) * half + max(nv - muv, zero) * half;
    if total <= B::<S>::WEIGHT_CUTOFF {
        return Ok((D::c(0.), [zero; 3]));
    }
    let g = dot(&gn, &gn);
    let cc = (0..3).fold(D::c(0.), |s, i| s + dot(&gm[i], &gm[i]));
    let w: [D<S>; 3] = std::array::from_fn(|a| (0..3).fold(D::c(0.), |s, i| s + gn[i] * gm[i][a]));
    let omega = dot(&w, &w).root();
    let t_size = dot(&t, &t).root();
    // The branch contractions from `u_b = (grad n + b q) / 2`, `v_b = (grad n - b q) / 2`,
    // `q_i = w^ . d_i m` and `C_perp = sum (d_i m_a - w^_a q_i)^2` (`C_perp = C` where `w = 0`).
    let w_hat: [D<S>; 3] = if omega.v.re() > zero {
        std::array::from_fn(|a| w[a] / omega)
    } else {
        [D::c(0.); 3]
    };
    let q: [D<S>; 3] = std::array::from_fn(|i| dot(&w_hat, &gm[i]));
    let mut c_perp = D::c(0.);
    for i in 0..3 {
        for a in 0..3 {
            let d = gm[i][a] - w_hat[a] * q[i];
            c_perp = c_perp + d * d;
        }
    }
    let quarter = c_perp.scale(0.25);
    let branch = |b: f64| -> [D<S>; 3] {
        let u: [D<S>; 3] = std::array::from_fn(|i| (gn[i] + q[i].scale(b)).scale(0.5));
        let v: [D<S>; 3] = std::array::from_fn(|i| (gn[i] - q[i].scale(b)).scale(0.5));
        [
            dot(&u, &u) + quarter,
            dot(&u, &v) - quarter,
            dot(&v, &v) + quarter,
        ]
    };
    let ratio = |x: B<S>, scale: B<S>| {
        if scale > zero {
            x / scale
        } else if x > zero {
            B::<S>::ONE
        } else {
            zero
        }
    };
    // The kinetic channels are sums over the orbital gradients, and where the exact `tau_0` and `T`
    // vanish (a stationary point of a one-orbital channel, such as the bond midpoint of H2+) each
    // is the rounding of those sums, of either sign and size `eps` times the sums, not times
    // itself. The band is therefore measured on `|tau_0|` plus the uniform-gas kinetic density
    // `0.3 (3 pi^2 n)^(2/3) n`, the scale r2SCAN's `alpha` divides by. On `|tau_0|` alone, at
    // that midpoint the clamp of `tau_0` made a negative one zero while `T_z` kept its sign, the
    // minority frame density fell below a band of zero width, and its indicator dropped the
    // point's kinetic potential, moving virtual levels of the spinor r2SCAN H2+ cation by
    // 3.9e-4 and 9.9e-3 Ha (float64) with one ulp of the density matrix
    // (`a_float32_fully_polarized_spinor_r2scan_reference_responds`). The quotient ratio of
    // `|T|` takes the same scale: where `|T|` is small on it, the corner form, which divides by
    // `mu |T|`, is a quotient of roundings, and the Gauss form is taken.
    let density = max(nv, zero);
    let fermi = nalgebra::ComplexField::powf(
        lit::<B<S>>(3. * std::f64::consts::PI * std::f64::consts::PI) * density,
        lit(2. / 3.),
    );
    let kinetic_scale = tau.v.re().mag() + lit::<B<S>>(0.3) * fermi * density;
    let mut point = Point {
        f,
        n,
        plus: branch(1.),
        minus: branch(-1.),
        tau,
        kinetic_band: B::<S>::KINETIC_NOISE * kinetic_scale,
        size: [mu, omega, t_size],
        ratio: [
            ratio(muv, nv.mag()),
            ratio(lit::<B<S>>(2.) * omega.v.re(), g.v.re() + cc.v.re()),
            ratio(t_size.v.re(), kinetic_scale),
        ],
        corners: [[D::c(0.); 2]; 2],
        values_only,
    };
    if (g.v.re() + cc.v.re()).root() <= B::<S>::META_GRADIENT_NOISE * four_thirds(max(nv, zero)) {
        point.ratio[1] = zero;
    }
    let mut a = D::c(0.);
    for (i, sb) in [1., -1.].into_iter().enumerate() {
        for (j, st) in [1., -1.].into_iter().enumerate() {
            let at = At {
                mu,
                x: lit::<B<S>>(sb),
                gamma: t_size.scale(st),
            };
            point.corners[i][j] = point.value(&at)?;
            a = a + point.corners[i][j].scale(0.25);
        }
    }
    let kappa = dot(&m, &w);
    let kappa_t = dot(&m, &t);
    let lambda = dot(&w, &t);
    // Every quotient enters, its prefactor zero or not: the prefactor's slope (`m . grad w` where
    // `w = 0`) carries it into the partials.
    let q = match frozen {
        Some(q) => q.map(D::of_base),
        None => [
            point.quotient(Odd::Mu, Odd::Beta, Odd::Gamma, true)?,
            point.quotient(Odd::Mu, Odd::Gamma, Odd::Beta, true)?,
            point.quotient(Odd::Beta, Odd::Gamma, Odd::Mu, false)?,
        ],
    };
    // `a + mu omega q0 + mu |T| q1 + omega |T| q2` is the corner `H(mu, +omega, +|T|)` exactly
    // when each quotient is its corner mixture (every ratio at least `META_SERIES`), so the same
    // sum is that corner plus the quotients times `kappa - mu omega`, `kappa_t - mu |T|` and
    // `lambda - omega |T|`. At float32 it is evaluated in that order: near a collinear point the
    // three differences vanish to second order and come from cross products without
    // cancellation, while the other corners of a fully polarized point are far larger than the
    // corner kept (r2SCAN's `alpha` of a channel without its gradient), and their float32 sum
    // biased the potential of the H2+ tail by 1.6e-4 to 2.8e-4 of itself
    // (`a_float32_fully_polarized_spinor_r2scan_reference_responds`). float64 keeps the sum as
    // it was.
    let ratios = point.ratio;
    let corner_form =
        frozen.is_none() && min(ratios[0], min(ratios[1], ratios[2])) >= B::<S>::META_SERIES;
    let out = if B::<S>::TOLERANCE_UNIT > zero && corner_form {
        let excess = |x: &[D<S>; 3], y: &[D<S>; 3], inner: D<S>, sizes: D<S>| {
            // `inner - sizes` with `sizes = |x| |y|`: `-|x × y|^2 / (sizes + inner)` where the two
            // are aligned (no cancellation), the plain difference where they are opposed.
            if inner.v.re() >= zero {
                let c = [
                    x[1] * y[2] - x[2] * y[1],
                    x[2] * y[0] - x[0] * y[2],
                    x[0] * y[1] - x[1] * y[0],
                ];
                -(dot(&c, &c) / (sizes + inner))
            } else {
                inner - sizes
            }
        };
        point.corners[0][0]
            + excess(&m, &w, kappa, mu * omega) * q[0]
            + excess(&m, &t, kappa_t, mu * t_size) * q[1]
            + excess(&w, &t, lambda, omega * t_size) * q[2]
    } else {
        a + kappa * q[0] + kappa_t * q[1] + lambda * q[2]
    };
    if !out.v.re().is_finite_value() || out.d.iter().any(|v| !v.re().is_finite_value()) {
        return Err(invalid("nonfinite noncollinear meta-GGA evaluation"));
    }
    Ok((out, q.map(|v| v.v.re())))
}

/// The energy density and its partials of the point function `f` lifted to the Pauli fields.
pub fn evaluate<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
) -> Result<MetaPartials<T>> {
    if let Some(frame) = LocalFrame::of(fields) {
        return Ok(frame.partials(&evaluate(f, &frame.reference(fields))?));
    }
    let zero = T::ZERO;
    if fields.m == [zero; 3] && fields.grad_m == [[zero; 3]; 3] && fields.t == [zero; 3] {
        if !fields.n.is_finite_value()
            || !fields.tau.is_finite_value()
            || fields.grad_n.iter().any(|v| !v.is_finite_value())
        {
            return Err(invalid("the noncollinear meta-GGA needs finite fields"));
        }
        let total = max(fields.n, zero);
        if total <= T::WEIGHT_CUTOFF {
            return Ok(MetaPartials::default());
        }
        let (half, quarter) = (lit::<T>(0.5), lit::<T>(0.25));
        let gn = fields.grad_n;
        let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
        let tau_half = max(half * fields.tau, zero);
        let (energy, p) = f.partials([
            half * total,
            half * total,
            quarter * g,
            quarter * g,
            quarter * g,
            tau_half,
            tau_half,
        ])?;
        let slope = half * (p[2] + p[3] + p[4]);
        return Ok(MetaPartials {
            energy,
            n: half * (p[0] + p[1]),
            m: [zero; 3],
            flux_n: [slope * gn[0], slope * gn[1], slope * gn[2]],
            flux_m: [[zero; 3]; 3],
            tau: half * (p[5] + p[6]),
            t: [zero; 3],
        });
    }
    let (out, _) = lift(f, fields.to_array(), None)?;
    let d = out.d;
    Ok(MetaPartials {
        energy: out.v,
        n: d[0],
        m: [d[1], d[2], d[3]],
        flux_n: [d[4], d[5], d[6]],
        flux_m: std::array::from_fn(|i| std::array::from_fn(|a| d[7 + 3 * i + a])),
        tau: d[16],
        t: [d[17], d[18], d[19]],
    })
}

/// Whether a quantity's unit vector is defined: its relative size at least [`FLOOR`].
fn regular<T: GridReal>(fields: &MetaFields<T>) -> bool {
    let zero = T::ZERO;
    let d = |a: [T; 3], b: [T; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mu = d(fields.m, fields.m).root();
    let w: [T; 3] = std::array::from_fn(|a| {
        running_sum((0..3).map(|i| fields.grad_n[i] * fields.grad_m[i][a]))
    });
    let omega = d(w, w).root();
    let g = d(fields.grad_n, fields.grad_n);
    let c: T = running_sum(fields.grad_m.iter().flatten().map(|v| *v * *v));
    let t = d(fields.t, fields.t).root();
    let noise = (g + c).root() <= T::META_GRADIENT_NOISE * four_thirds(max(fields.n, zero));
    mu >= T::META_FLOOR * fields.n.mag()
        && t >= T::META_FLOOR * fields.tau.mag()
        && (noise || lit::<T>(2.) * omega >= T::META_FLOOR * (g + c))
}

/// The second partials in `(tau_0, T)` along the magnetization `m^` of the collinear point function
/// at the frame values of `fields` (`n_up/dn = (n +- |m|) / 2`, the gradients' and the kinetic
/// densities' components along `m^`, each frame value clamped at zero): `[0][0]` is
/// `(tau_0, tau_0)`, `[0][1 + a]` is `(tau_0, T_a)` and `[1 + a][1 + b]` is `(T_a, T_b)`, all
/// carried by `m^_a m^_b`. `None` where `m` is zero.
fn kinetic_along_magnetization<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
) -> Result<Option<[[T; 4]; 4]>> {
    let (zero, half, quarter) = (T::ZERO, lit::<T>(0.5), lit::<T>(0.25));
    let d = |a: [T; 3], b: [T; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mu = d(fields.m, fields.m).root();
    if !(mu > zero) {
        return Ok(None);
    }
    let e: [T; 3] = std::array::from_fn(|a| fields.m[a] / mu);
    let along: [T; 3] = std::array::from_fn(|i| d(fields.grad_m[i], e));
    let up: [T; 3] = std::array::from_fn(|i| half * (fields.grad_n[i] + along[i]));
    let dn: [T; 3] = std::array::from_fn(|i| half * (fields.grad_n[i] - along[i]));
    let t = d(fields.t, e);
    let x = [
        max(half * (fields.n + mu), zero),
        max(half * (fields.n - mu), zero),
        d(up, up),
        d(up, dn),
        d(dn, dn),
        max(half * (fields.tau + t), zero),
        max(half * (fields.tau - t), zero),
    ];
    let (_, _, h) = f.hessian(x)?;
    let even = quarter * (h[5][5] + lit::<T>(2.) * h[5][6] + h[6][6]);
    let odd = quarter * (h[5][5] - lit::<T>(2.) * h[5][6] + h[6][6]);
    let mixed = quarter * (h[5][5] - h[6][6]);
    let mut out = [[zero; 4]; 4];
    out[0][0] = even;
    for a in 0..3 {
        out[0][1 + a] = mixed * e[a];
        out[1 + a][0] = mixed * e[a];
        for b in 0..3 {
            out[1 + a][1 + b] = odd * e[a] * e[b];
        }
    }
    Ok(Some(out))
}

/// The relative size of every spin quantity below which a point is unpolarized for the kernel:
/// round-off (a Kramers-unpolarized state's), where the closed form's neglect of their first
/// order is below the round-off of the rest.
pub const UNPOLARIZED: f64 = 1e-12;

/// Whether every spin quantity (`m`, `grad m`, `T`) is below [`UNPOLARIZED`] of its scale: an
/// unpolarized point, whose Hessian is [`unpolarized_hessian`].
fn unpolarized<T: GridReal>(fields: &MetaFields<T>) -> bool {
    let d = |a: [T; 3], b: [T; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let g = d(fields.grad_n, fields.grad_n).root();
    let c: T = running_sum(fields.grad_m.iter().flatten().map(|v| *v * *v)).root();
    let g_scale = max(
        g,
        T::META_GRADIENT_NOISE * four_thirds(max(fields.n, T::ZERO)),
    );
    d(fields.m, fields.m).root() <= T::META_UNPOLARIZED * fields.n.mag()
        && c <= T::META_UNPOLARIZED * g_scale
        && d(fields.t, fields.t).root() <= T::META_UNPOLARIZED * fields.tau.mag()
}

/// The Hessian at an unpolarized point (`m = 0`, `grad m = 0`, `T = 0`) in closed form from the
/// point function's Hessian at the restricted arguments `x0 = (n/2, n/2, g/4, g/4, g/4, tau/2,
/// tau/2)`: the restricted Hessian in `(n, grad n, tau_0)`; in the spin quantities the second
/// derivatives of the branch function along the odd variables, `H_ab = e_a . h . e_b` with
/// `e_mu = (1, -1, 0, 0, 0, 0, 0) / 2`, `e_beta = (0, 0, 1, 0, -1, 0, 0) / 2`, `e_gamma = (0, 0, 0,
/// 0, 0, 1, -1) / 2` (`A` is even in `mu`, `omega`, `|T|`, so `A_nu = H_mumu / 2` and so on), the
/// slope of the branch function in `C` (`H_C = (f_uu - f_ud + f_dd) / 4`), and the quotients at the
/// origin (`q1 = H_mubeta`, `q2 = H_mugamma`, `q3 = H_betagamma`) on the second partials of their
/// prefactors `m . w`, `m . T`, `w . T`.
fn unpolarized_hessian<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
) -> Result<[[T; K]; K]> {
    let zero = T::ZERO;
    let (half, quarter) = (lit::<T>(0.5), lit::<T>(0.25));
    let n = fields.n;
    let gn = fields.grad_n;
    let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
    let total = max(n, zero);
    let mut out = [[zero; K]; K];
    if total <= T::WEIGHT_CUTOFF {
        return Ok(out);
    }
    let tau_half = max(half * fields.tau, zero);
    let x0 = [
        half * total,
        half * total,
        quarter * g,
        quarter * g,
        quarter * g,
        tau_half,
        tau_half,
    ];
    let (_, p, h) = f.hessian(x0)?;
    // The charge block: the arguments' slopes in (n, grad n, tau_0) and their second partials.
    let mut jac = [[zero; 7]; K];
    jac[0][0] = half;
    jac[0][1] = half;
    for i in 0..3 {
        for j in [2, 3, 4] {
            jac[4 + i][j] = half * gn[i];
        }
    }
    jac[16][5] = half;
    jac[16][6] = half;
    let charge = [0, 4, 5, 6, 16];
    for &u in &charge {
        for &v in &charge {
            let mut value = zero;
            for j in 0..7 {
                for k in 0..7 {
                    value += h[j][k] * jac[u][j] * jac[v][k];
                }
            }
            out[u][v] = value;
        }
    }
    // d2 (g / 4) / d(d_i n) d(d_j n) = delta_ij / 2, in s_uu, s_ud and s_dd.
    for i in 0..3 {
        out[4 + i][4 + i] += half * (p[2] + p[3] + p[4]);
    }
    // The odd variables.
    let e = [
        [half, -half, zero, zero, zero, zero, zero],
        [zero, zero, half, zero, -half, zero, zero],
        [zero, zero, zero, zero, zero, half, -half],
    ];
    let odd = |a: usize, b: usize| -> T {
        let mut value = zero;
        for j in 0..7 {
            for k in 0..7 {
                value += h[j][k] * e[a][j] * e[b][k];
            }
        }
        value
    };
    let (mumu, betabeta, gammagamma) = (odd(0, 0), odd(1, 1), odd(2, 2));
    let (q1, q2, q3) = (odd(0, 1), odd(0, 2), odd(1, 2));
    let h_c = quarter * (p[2] - p[3] + p[4]);
    let two = lit::<T>(2.);
    for a in 0..3 {
        out[1 + a][1 + a] = mumu;
        out[17 + a][17 + a] = gammagamma;
        out[1 + a][17 + a] = q2;
        out[17 + a][1 + a] = q2;
        for i in 0..3 {
            let gma = 7 + 3 * i + a;
            out[1 + a][gma] = q1 * gn[i];
            out[gma][1 + a] = q1 * gn[i];
            out[gma][17 + a] = q3 * gn[i];
            out[17 + a][gma] = q3 * gn[i];
            for j in 0..3 {
                let gmb = 7 + 3 * j + a;
                out[gma][gmb] += betabeta * gn[i] * gn[j];
            }
            out[gma][gma] += two * h_c;
        }
    }
    Ok(out)
}

/// The local spin frame of a fully polarized point whose moment is off the `z` axis: the rotation
/// (rows) taking the moment to `z`. There the empty channel is zero exactly, so the second and
/// third derivatives are those of the collinear point, whatever the moment's direction.
struct LocalFrame<T>([[T; 3]; 3]);

impl<T: GridReal> LocalFrame<T> {
    fn of(fields: &MetaFields<T>) -> Option<Self> {
        // Float64 only, as the slopes of the empty channel (`Num::clamp_density`).
        if T::TOLERANCE_UNIT > T::ZERO {
            return None;
        }
        let e = fully_polarized_moment(fields)?;
        if e[0] == T::ZERO && e[1] == T::ZERO {
            return None;
        }
        let cross = |a: [T; 3], b: [T; 3]| -> [T; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        // The axis farthest from the moment.
        let k = (1..3).fold(0, |k, a| if e[a].mag() < e[k].mag() { a } else { k });
        let mut axis = [T::ZERO; 3];
        axis[k] = T::ONE;
        let a = cross(axis, e);
        let size = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).root();
        let a = a.map(|x| x / size);
        Some(Self([a, cross(e, a), e]))
    }

    fn vector(&self, v: [T; 3]) -> [T; 3] {
        std::array::from_fn(|i| running_sum((0..3).map(|a| self.0[i][a] * v[a])))
    }

    fn transposed(&self, v: [T; 3]) -> [T; 3] {
        std::array::from_fn(|a| running_sum((0..3).map(|i| self.0[i][a] * v[i])))
    }

    fn fields(&self, x: &MetaFields<T>) -> MetaFields<T> {
        MetaFields {
            n: x.n,
            m: self.vector(x.m),
            grad_n: x.grad_n,
            grad_m: x.grad_m.map(|v| self.vector(v)),
            tau: x.tau,
            t: self.vector(x.t),
        }
    }

    /// [`Self::fields`] of the reference itself, the rounding across the moment dropped.
    fn reference(&self, x: &MetaFields<T>) -> MetaFields<T> {
        let along = |v: T| [T::ZERO, T::ZERO, v];
        // The empty channel is zero to the rounding of the sums: set it to zero exactly.
        MetaFields {
            n: x.n,
            m: along(x.n),
            grad_n: x.grad_n,
            grad_m: x.grad_n.map(along),
            tau: x.tau,
            t: along(x.tau),
        }
    }

    /// Partials against local-frame fields, taken back to the frame of the fields.
    fn back(&self, v: [T; K]) -> [T; K] {
        let mut out = v;
        for first in [1, 7, 10, 13, 17] {
            let turned = self.transposed([v[first], v[first + 1], v[first + 2]]);
            out[first..first + 3].copy_from_slice(&turned);
        }
        out
    }

    fn partials(&self, out: &MetaPartials<T>) -> MetaPartials<T> {
        let v = self.back(out.to_array());
        MetaPartials {
            energy: out.energy,
            n: v[0],
            m: [v[1], v[2], v[3]],
            flux_n: [v[4], v[5], v[6]],
            flux_m: std::array::from_fn(|i| std::array::from_fn(|a| v[7 + 3 * i + a])),
            tau: v[16],
            t: [v[17], v[18], v[19]],
        }
    }

    fn matrix(&self, h: [[T; K]; K]) -> [[T; K]; K] {
        let rows: [[T; K]; K] = h.map(|row| self.back(row));
        let columns: [[T; K]; K] =
            std::array::from_fn(|c| self.back(std::array::from_fn(|r| rows[r][c])));
        std::array::from_fn(|r| std::array::from_fn(|c| columns[c][r]))
    }

    fn tau2(&self, tau2: [T; 4]) -> [T; 4] {
        let t = self.vector([tau2[1], tau2[2], tau2[3]]);
        [tau2[0], t[0], t[1], t[2]]
    }
}

/// The twenty-by-twenty symmetric matrix of second partials of the energy density at `fields`
/// (the kernel; module docs), row-major in the order of [`MetaFields::to_array`].
pub fn hessian<T: GridReal, P: MetaPoint<T>>(f: &P, fields: &MetaFields<T>) -> Result<[[T; K]; K]> {
    if let Some(frame) = LocalFrame::of(fields) {
        return Ok(frame.matrix(hessian(f, &frame.reference(fields))?));
    }
    let zero = T::ZERO;
    let columns = |x: [T; K], frozen: Option<[T; 3]>| -> Result<[[T; K]; K]> {
        let point: [Grad<T>; K] = std::array::from_fn(|i| {
            let mut s = [zero; K];
            s[i] = T::ONE;
            Grad { v: x[i], s }
        });
        let d = lift(f, point, frozen)?.0.d;
        Ok(std::array::from_fn(|i| d[i].s))
    };
    let mut out = if unpolarized(fields) {
        unpolarized_hessian(f, fields)?
    } else if regular(fields) {
        columns(fields.to_array(), None)?
    } else {
        // The mean of the two shifted points, along z in `m`, `grad m` and `T` together.
        let mut sum = [[zero; K]; K];
        let half = lit::<T>(0.5);
        for sign in [T::ONE, -T::ONE] {
            let mut shifted = *fields;
            // A density below the smallest normal number is below the weight cutoff.
            let scale_n = max(fields.n.mag(), T::TINY);
            shifted.m[2] += sign * T::META_SHIFT * scale_n;
            for i in 0..3 {
                shifted.grad_m[i][2] += sign * T::META_SHIFT * fields.grad_n[i];
            }
            shifted.t[2] += sign * T::META_SHIFT * fields.tau.mag();
            // The quotients as values, from the first partials alone (module docs).
            let (_, q) = lift_with(f, shifted.to_array(), None, true)?;
            let h = columns(shifted.to_array(), Some(q))?;
            for i in 0..K {
                for j in 0..K {
                    sum[i][j] += half * h[i][j];
                }
            }
        }
        sum
    };
    // At float32 the forward chain through the lifted arguments can pass the float32 range on the
    // way to a kinetic entry that fits: measured at fully polarized points of a far tail (total
    // densities of 1e-10 to 2e-9, the empty channel's kinetic density zero), where the `tau_0` and
    // `T` rows along the magnetization (`(tau_0, tau_0)`, `(tau_0, T_z)`, `(T_z, T_z)`, about
    // -2.9e8 and 1.2e8 at n = 1.06e-9) came out not finite. Along the magnetization the lift is
    // the collinear point function itself, so those entries are its kinetic Hessian in
    // `tau_up = (tau_0 + m^.T) / 2`, `tau_dn = (tau_0 - m^.T) / 2` (the point kernels' float32
    // route, which takes [`super::xc::Wide`] where float32 overflows; equal to float64's lift
    // there to 3e-5). Any other entry that is not finite is zero, as the collinear point kernels
    // drop it (`xc::unseed_partial`). float64 keeps every entry, unchanged.
    if T::TOLERANCE_UNIT > zero && out.iter().flatten().any(|v| !v.is_finite_value()) {
        let kinetic = kinetic_along_magnetization(f, fields)?;
        for (i, row) in out.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                if !v.is_finite_value() {
                    *v = match (&kinetic, i >= 16 && j >= 16) {
                        (Some(k), true) => k[i - 16][j - 16],
                        _ => zero,
                    };
                }
            }
        }
    }
    // The two mixed orders differ by round-off; their mean is symmetric exactly.
    let half = lit::<T>(0.5);
    for i in 0..K {
        for j in 0..i {
            let mean = half * (out[i][j] + out[j][i]);
            out[i][j] = mean;
            out[j][i] = mean;
        }
    }
    Ok(out)
}

/// Exact analytic `t^2` coefficient of the twenty partials at an unpolarized point (`m = 0`,
/// `grad m = 0`, `T = 0`) along `fields + t change + t^2 tau2` (where `tau2` is the kinetic
/// curvature `[tau2_0, T2_x, T2_y, T2_z]` from paramagnetic spin currents). Uses spin-swap
/// symmetry and one `MetaPoint::third` call: zero finite differences, exact to machine precision.
#[inline(never)]
fn unpolarized_second_change<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
    change: &MetaFields<T>,
    tau2: [T; 4],
) -> Result<[T; K]> {
    let zero = T::ZERO;
    let (half, quarter, two) = (lit::<T>(0.5), lit::<T>(0.25), lit::<T>(2.));
    let mut out = [zero; K];
    let n = fields.n;
    let total = max(n, zero);
    if total <= T::WEIGHT_CUTOFF {
        return Ok(out);
    }
    let gn = fields.grad_n;
    let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
    let tau_half = max(half * fields.tau, zero);
    let x0 = [
        half * total,
        half * total,
        quarter * g,
        quarter * g,
        quarter * g,
        tau_half,
        tau_half,
    ];
    let (_, _, h, t3) = f.third(x0)?;
    let dgn = change.grad_n;
    let gn_dot_dgn: T = running_sum((0..3).map(|i| gn[i] * dgn[i]));
    let dgn_sq: T = running_sum((0..3).map(|i| dgn[i] * dgn[i]));
    // Charge Jacobian jac[u][j] = dx_j / du for u in {0, 4, 5, 6, 16}.
    let mut jac = [[zero; 7]; K];
    jac[0][0] = half;
    jac[0][1] = half;
    for i in 0..3 {
        for j in [2, 3, 4] {
            jac[4 + i][j] = half * gn[i];
        }
    }
    jac[16][5] = half;
    jac[16][6] = half;
    let dx1 = [
        half * change.n,
        half * change.n,
        half * gn_dot_dgn,
        half * gn_dot_dgn,
        half * gn_dot_dgn,
        half * change.tau,
        half * change.tau,
    ];
    let dx2 = [
        zero,
        zero,
        quarter * dgn_sq,
        quarter * dgn_sq,
        quarter * dgn_sq,
        half * tau2[0],
        half * tau2[0],
    ];
    let mut p1 = [zero; 7];
    let mut p2 = [zero; 7];
    for j in 0..7 {
        for k in 0..7 {
            p1[j] += h[j][k] * dx1[k];
            p2[j] += h[j][k] * dx2[k];
            for l in 0..7 {
                p2[j] += half * t3[j][k][l] * dx1[k] * dx1[l];
            }
        }
    }
    let charge = [0, 4, 5, 6, 16];
    for &u in &charge {
        for j in 0..7 {
            out[u] += p2[j] * jac[u][j];
        }
    }
    for i in 0..3 {
        out[4 + i] += half * dgn[i] * (p1[2] + p1[3] + p1[4]);
    }
    // Spin block M(c) and its derivatives wrt x_k.
    let e = [
        [half, -half, zero, zero, zero, zero, zero],
        [zero, zero, half, zero, -half, zero, zero],
        [zero, zero, zero, zero, zero, half, -half],
    ];
    let odd = |a: usize, b: usize| -> T {
        let mut value = zero;
        for j in 0..7 {
            for k in 0..7 {
                value += h[j][k] * e[a][j] * e[b][k];
            }
        }
        value
    };
    let dodd = |a: usize, b: usize, k: usize| -> T {
        let mut value = zero;
        for r in 0..7 {
            for s in 0..7 {
                value += t3[r][s][k] * e[a][r] * e[b][s];
            }
        }
        value
    };
    let (betabeta, gammagamma) = (odd(1, 1), odd(2, 2));
    let (q1, q2, q3) = (odd(0, 1), odd(0, 2), odd(1, 2));
    let dmumu: [T; 7] = std::array::from_fn(|k| dodd(0, 0, k));
    let dbetabeta: [T; 7] = std::array::from_fn(|k| dodd(1, 1, k));
    let dgammagamma: [T; 7] = std::array::from_fn(|k| dodd(2, 2, k));
    let dq1: [T; 7] = std::array::from_fn(|k| dodd(0, 1, k));
    let dq2: [T; 7] = std::array::from_fn(|k| dodd(0, 2, k));
    let dq3: [T; 7] = std::array::from_fn(|k| dodd(1, 2, k));
    let dh_c: [T; 7] = std::array::from_fn(|k| quarter * (h[2][k] - h[3][k] + h[4][k]));

    // 1. Charge-spin-spin: 1/2 s1^T (dM / dc) s1.
    let mut s_m2 = zero;
    let mut s_w2 = zero;
    let mut s_t2 = zero;
    let mut s_mw = zero;
    let mut s_mt = zero;
    let mut s_wt = zero;
    let mut s_c = zero;
    let mut w_a = [zero; 3];
    let mut dw_a = [zero; 3];
    for a in 0..3 {
        let ma = change.m[a];
        let ta = change.t[a];
        let mut wa = zero;
        let mut dwa = zero;
        let mut ca = zero;
        for i in 0..3 {
            let g_ia = change.grad_m[i][a];
            wa += gn[i] * g_ia;
            dwa += dgn[i] * g_ia;
            ca += g_ia * g_ia;
        }
        w_a[a] = wa;
        dw_a[a] = dwa;
        s_m2 += ma * ma;
        s_w2 += wa * wa;
        s_t2 += ta * ta;
        s_mw += ma * wa;
        s_mt += ma * ta;
        s_wt += wa * ta;
        s_c += ca;
    }
    let mut dform_dx = [zero; 7];
    for k in 0..7 {
        dform_dx[k] = half
            * (dmumu[k] * s_m2
                + dbetabeta[k] * s_w2
                + dgammagamma[k] * s_t2
                + two * dq1[k] * s_mw
                + two * dq2[k] * s_mt
                + two * dq3[k] * s_wt
                + two * dh_c[k] * s_c);
    }
    for &u in &charge {
        for k in 0..7 {
            out[u] += dform_dx[k] * jac[u][k];
        }
    }
    for i in 0..3 {
        let mut extra = zero;
        for a in 0..3 {
            extra +=
                (betabeta * w_a[a] + q1 * change.m[a] + q3 * change.t[a]) * change.grad_m[i][a];
        }
        out[4 + i] += extra;
    }

    // 2. Spin-charge-spin + spin-tau2: (dM/dt) s1 + M s2.
    let dot7 = |v: &[T; 7]| -> T { running_sum((0..7).map(|k| v[k] * dx1[k])) };
    let (d_mumu, d_betabeta, d_gammagamma) = (dot7(&dmumu), dot7(&dbetabeta), dot7(&dgammagamma));
    let (d_q1, d_q2, d_q3, d_hc) = (dot7(&dq1), dot7(&dq2), dot7(&dq3), dot7(&dh_c));
    for a in 0..3 {
        let (ma, ta, wa, dwa) = (change.m[a], change.t[a], w_a[a], dw_a[a]);
        out[1 + a] += d_mumu * ma + d_q1 * wa + q1 * dwa + d_q2 * ta + q2 * tau2[1 + a];
        out[17 + a] +=
            d_q2 * ma + d_q3 * wa + q3 * dwa + d_gammagamma * ta + gammagamma * tau2[1 + a];
        let coeff = q1 * ma + betabeta * wa + q3 * ta;
        let dcoeff = d_q1 * ma + d_betabeta * wa + betabeta * dwa + d_q3 * ta;
        for i in 0..3 {
            let gma = 7 + 3 * i + a;
            out[gma] += dcoeff * gn[i]
                + coeff * dgn[i]
                + two * d_hc * change.grad_m[i][a]
                + q3 * gn[i] * tau2[1 + a];
        }
    }
    Ok(out)
}

/// [`unpolarized_second_change`] in float32, with every third partial contracted along a curve
/// ([`MetaPoint::curve`]) instead of formed. At a tail point the third partials leave the float32
/// range while their contractions with the change do not (measured at `n = 7.2e-10`: `T[n][s][s]
/// = 9.5e38` against a charge potential of `-0.98`); a third partial past the range is dropped
/// ([`crate::xc::point_third_meta_as`]), and the contraction of the rest gave `-7.4e6`. The
/// contractions are: `T(dx1, dx1)` and the Hessian terms from the curve along `(dx1, dx2)`; the
/// spin quadratic form `sum_ab C_ab T(e_a, e_b)`, whose Gram matrix `C` of `(m, w, T)` is
/// `sum_a g_a g_a^T`, as `sum_a T(v_a, v_a)` with `v_a = m_a e_0 + w_a e_1 + t_a e_2`; and
/// `T(v_a, dx1)` by the polarization `C2(v / s + s d) - C2(v) / s^2 - s^2 C2(d)` with `s` the
/// fourth root of the ratio of the two curvatures (balanced terms: the cancellation costs a
/// float32 rounding of their size).
fn unpolarized_second_change_by_curves<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
    change: &MetaFields<T>,
    tau2: [T; 4],
) -> Result<[T; K]> {
    let zero = T::ZERO;
    let (half, quarter, two) = (lit::<T>(0.5), lit::<T>(0.25), lit::<T>(2.));
    let mut out = [zero; K];
    let n = fields.n;
    let total = max(n, zero);
    if total <= T::WEIGHT_CUTOFF {
        return Ok(out);
    }
    let gn = fields.grad_n;
    let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
    let tau_half = max(half * fields.tau, zero);
    let x0 = [
        half * total,
        half * total,
        quarter * g,
        quarter * g,
        quarter * g,
        tau_half,
        tau_half,
    ];
    let (_, _, h) = f.hessian(x0)?;
    let dgn = change.grad_n;
    let gn_dot_dgn: T = running_sum((0..3).map(|i| gn[i] * dgn[i]));
    let dgn_sq: T = running_sum((0..3).map(|i| dgn[i] * dgn[i]));
    let mut jac = [[zero; 7]; K];
    jac[0][0] = half;
    jac[0][1] = half;
    for i in 0..3 {
        for j in [2, 3, 4] {
            jac[4 + i][j] = half * gn[i];
        }
    }
    jac[16][5] = half;
    jac[16][6] = half;
    let dx1 = [
        half * change.n,
        half * change.n,
        half * gn_dot_dgn,
        half * gn_dot_dgn,
        half * gn_dot_dgn,
        half * change.tau,
        half * change.tau,
    ];
    let dx2 = [
        zero,
        zero,
        quarter * dgn_sq,
        quarter * dgn_sq,
        quarter * dgn_sq,
        half * tau2[0],
        half * tau2[0],
    ];
    let curve = |x1: [T; 7], x2: [T; 7]| -> Result<[[T; 3]; 7]> {
        f.curve(std::array::from_fn(|i| [x0[i], x1[i], x2[i]]))
    };
    // `C2(x) = T(x, x) / 2`, the `t^2` coefficient of the partials along `x` alone.
    let c2 = |x1: [T; 7]| -> Result<[T; 7]> {
        let c = curve(x1, [zero; 7])?;
        Ok(std::array::from_fn(|j| c[j][2]))
    };
    let along = curve(dx1, dx2)?;
    let p1: [T; 7] = std::array::from_fn(|j| along[j][1]);
    let p2: [T; 7] = std::array::from_fn(|j| along[j][2]);
    let charge = [0, 4, 5, 6, 16];
    for &u in &charge {
        for j in 0..7 {
            out[u] += p2[j] * jac[u][j];
        }
    }
    for i in 0..3 {
        out[4 + i] += half * dgn[i] * (p1[2] + p1[3] + p1[4]);
    }
    let e = [
        [half, -half, zero, zero, zero, zero, zero],
        [zero, zero, half, zero, -half, zero, zero],
        [zero, zero, zero, zero, zero, half, -half],
    ];
    let odd = |a: usize, b: usize| -> T {
        let mut value = zero;
        for j in 0..7 {
            for k in 0..7 {
                value += h[j][k] * e[a][j] * e[b][k];
            }
        }
        value
    };
    let (betabeta, gammagamma) = (odd(1, 1), odd(2, 2));
    let (q1, q2, q3) = (odd(0, 1), odd(0, 2), odd(1, 2));
    let dh_c: [T; 7] = std::array::from_fn(|k| quarter * (h[2][k] - h[3][k] + h[4][k]));

    let mut s_c = zero;
    let mut w_a = [zero; 3];
    let mut dw_a = [zero; 3];
    for a in 0..3 {
        let mut wa = zero;
        let mut dwa = zero;
        for i in 0..3 {
            let g_ia = change.grad_m[i][a];
            wa += gn[i] * g_ia;
            dwa += dgn[i] * g_ia;
            s_c += g_ia * g_ia;
        }
        w_a[a] = wa;
        dw_a[a] = dwa;
    }
    let v: [[T; 7]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|r| change.m[a] * e[0][r] + w_a[a] * e[1][r] + change.t[a] * e[2][r])
    });
    let mut half_tvv = [[zero; 7]; 3];
    for a in 0..3 {
        half_tvv[a] = c2(v[a])?;
    }
    // 1. Charge-spin-spin: 1/2 s1^T (dM / dc) s1.
    let mut dform_dx = [zero; 7];
    for k in 0..7 {
        dform_dx[k] = half_tvv[0][k] + half_tvv[1][k] + half_tvv[2][k] + dh_c[k] * s_c;
    }
    for &u in &charge {
        for k in 0..7 {
            out[u] += dform_dx[k] * jac[u][k];
        }
    }
    for i in 0..3 {
        let mut extra = zero;
        for a in 0..3 {
            extra +=
                (betabeta * w_a[a] + q1 * change.m[a] + q3 * change.t[a]) * change.grad_m[i][a];
        }
        out[4 + i] += extra;
    }

    // 2. Spin-charge-spin + spin-tau2: (dM/dt) s1 + M s2.
    let d_hc: T = running_sum((0..7).map(|k| dh_c[k] * dx1[k]));
    let half_tdd = c2(dx1)?;
    let size = |x: &[T; 7]| x.iter().fold(zero, |a, y| max(a, y.mag()));
    let project = |x: &[T; 7], b: usize| -> T { running_sum((0..7).map(|r| e[b][r] * x[r])) };
    for a in 0..3 {
        let (sv, sd) = (size(&half_tvv[a]), size(&half_tdd));
        let s = if sv > zero && sd > zero {
            (sv / sd).root().root()
        } else {
            T::ONE
        };
        let mixed = c2(std::array::from_fn(|r| v[a][r] / s + s * dx1[r]))?;
        // `T(v_a, dx1)`, a vector over the free slot.
        let tvd: [T; 7] =
            std::array::from_fn(|j| mixed[j] - half_tvv[a][j] / (s * s) - s * s * half_tdd[j]);
        let (ma, ta, wa, dwa) = (change.m[a], change.t[a], w_a[a], dw_a[a]);
        out[1 + a] += project(&tvd, 0) + q1 * dwa + q2 * tau2[1 + a];
        out[17 + a] += project(&tvd, 2) + q3 * dwa + gammagamma * tau2[1 + a];
        let coeff = q1 * ma + betabeta * wa + q3 * ta;
        let dcoeff = project(&tvd, 1) + betabeta * dwa;
        for i in 0..3 {
            let gma = 7 + 3 * i + a;
            out[gma] += dcoeff * gn[i]
                + coeff * dgn[i]
                + two * d_hc * change.grad_m[i][a]
                + q3 * gn[i] * tau2[1 + a];
        }
    }
    Ok(out)
}

#[inline(never)]
fn add_hessian_vec<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    at: &MetaFields<T>,
    vec: &[T; K],
    scale: T,
    out: &mut [T; K],
) -> Result<()> {
    let h = hessian(f, at)?;
    for i in 0..K {
        let mut s = T::ZERO;
        for j in 0..K {
            s += h[i][j] * vec[j];
        }
        out[i] += scale * s;
    }
    Ok(())
}

/// A quantity and its first and second Taylor coefficients along a curve: the arithmetic of the
/// second change. The point function enters through [`MetaPoint::curve`], so no step is taken.
#[derive(Clone, Copy, Debug)]
struct Series<T>([T; 3]);

impl<T: GridReal> Add for Series<T> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }
}
impl<T: GridReal> Sub for Series<T> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }
}
// The product of two series convolves their coefficients.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: GridReal> Mul for Series<T> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let (a, b) = (self.0, o.0);
        Self([
            a[0] * b[0],
            a[1] * b[0] + a[0] * b[1],
            a[2] * b[0] + a[1] * b[1] + a[0] * b[2],
        ])
    }
}
// The quotient solves the product for its coefficients in turn.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: GridReal> Div for Series<T> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let (a, b) = (self.0, o.0);
        let q0 = a[0] / b[0];
        let q1 = (a[1] - q0 * b[1]) / b[0];
        let q2 = (a[2] - q1 * b[1] - q0 * b[2]) / b[0];
        Self([q0, q1, q2])
    }
}
impl<T: GridReal> Neg for Series<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0.map(|x| -x))
    }
}

impl<T: GridReal> Num for Series<T> {
    type Base = T;
    fn of_base(v: T) -> Self {
        Self([v, T::ZERO, T::ZERO])
    }
    fn re(self) -> T {
        self.0[0]
    }
    fn sqrt(self) -> Self {
        let s0 = self.0[0].root();
        if !(s0 > T::ZERO) {
            return Self([s0, T::ZERO, T::ZERO]);
        }
        let k = lit::<T>(0.5) / s0;
        let s1 = k * self.0[1];
        Self([s0, s1, k * (self.0[2] - s1 * s1)])
    }
    fn partials<P: MetaPoint<T>>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7])> {
        let value = f.partials(x.map(|v| v.0[0]))?.0;
        let r = f.curve(x.map(|v| v.0))?;
        let v1 = running_sum((0..7).map(|j| r[j][0] * x[j].0[1]));
        let v2 =
            running_sum((0..7).map(|j| r[j][0] * x[j].0[2] + lit::<T>(0.5) * r[j][1] * x[j].0[1]));
        Ok((Self([value, v1, v2]), r.map(Self)))
    }
    fn hessian<P: MetaPoint<T>>(f: &P, x: [Self; 7]) -> Result<MetaPointHessian<Self>> {
        let [x0, x1, x2]: [[T; 7]; 3] = std::array::from_fn(|c| x.map(|v| v.0[c]));
        let (value, p, h, third) = f.third(x0)?;
        let (_, along) = <Self as Num>::partials(f, x)?;
        let v1 = running_sum((0..7).map(|j| p[j] * x1[j]));
        let v2 = running_sum((0..7).map(|j| p[j] * x2[j] + lit::<T>(0.5) * along[j].0[1] * x1[j]));
        // The fourth partials contracted twice with `x1`: the central difference of the third
        // ones along the curve's tangent, in the point function's own arguments (no frame, no
        // clamp and no regime is crossed).
        let groups = [[0, 1].as_slice(), &[2, 3, 4], &[5, 6]];
        let mut rel = T::ZERO;
        for group in groups {
            let scale = group.iter().fold(T::TINY, |a, &j| max(a, x0[j].mag()));
            rel = group.iter().fold(rel, |a, &j| max(a, x1[j].mag() / scale));
        }
        let mut fourth = [[T::ZERO; 7]; 7];
        if rel > T::ZERO {
            let step = T::META_STEP / rel;
            let at = |sign: T| {
                f.third(std::array::from_fn(|j| {
                    let v = x0[j] + sign * step * x1[j];
                    if matches!(j, 0 | 1 | 5 | 6) {
                        max(v, T::ZERO)
                    } else {
                        v
                    }
                }))
            };
            let (plus, minus) = (at(T::ONE)?.3, at(-T::ONE)?.3);
            let inv = lit::<T>(0.5) / step;
            for i in 0..7 {
                for j in 0..7 {
                    fourth[i][j] =
                        inv * running_sum((0..7).map(|k| (plus[i][j][k] - minus[i][j][k]) * x1[k]));
                }
            }
        }
        let second = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                Self([
                    h[i][j],
                    running_sum((0..7).map(|k| third[i][j][k] * x1[k])),
                    running_sum((0..7).map(|k| third[i][j][k] * x2[k]))
                        + lit::<T>(0.5) * fourth[i][j],
                ])
            })
        });
        Ok((Self([value, v1, v2]), along, second))
    }
}

#[inline(never)]
fn magnetized_second_change<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
    change: &MetaFields<T>,
    tau2: [T; 4],
) -> Result<[T; K]> {
    let zero = T::ZERO;
    let (half, quarter) = (lit::<T>(0.5), lit::<T>(0.25));
    let mu =
        (fields.m[0] * fields.m[0] + fields.m[1] * fields.m[1] + fields.m[2] * fields.m[2]).root();
    let total = half * max(fields.n + mu, zero) + half * max(fields.n - mu, zero);
    if total <= T::WEIGHT_CUTOFF {
        return Ok([zero; K]);
    }
    let x0 = fields.to_array();
    let x1 = change.to_array();
    let mut out = [zero; K];
    // H(x0) * x2 (only tau2 slots 16..20 are nonzero).
    if tau2.iter().any(|&v| v != zero) {
        let mut x2 = [zero; K];
        x2[16..20].copy_from_slice(&tau2);
        add_hessian_vec(f, fields, &x2, T::ONE, &mut out)?;
    }
    // 1/2 d/dt [H(x0 + t x1) x1] by central difference of `hessian`.
    let floor = lit::<T>(1e-12);
    let g_scale = max(
        (x0[4] * x0[4] + x0[5] * x0[5] + x0[6] * x0[6]).root(),
        T::META_GRADIENT_NOISE * four_thirds(max(fields.n, zero)),
    );
    let scales = [
        max(fields.n.mag(), floor),
        max(g_scale, floor),
        max(fields.tau.mag(), floor),
    ];
    let mut rel = zero;
    for k in 0..4 {
        rel = max(rel, x1[k].mag() / scales[0]);
    }
    for k in 4..16 {
        rel = max(rel, x1[k].mag() / scales[1]);
    }
    for k in 16..20 {
        rel = max(rel, x1[k].mag() / scales[2]);
    }
    if rel > zero {
        let h_step = min(T::META_STEP / rel, quarter / rel);
        let plus = MetaFields::from_array(std::array::from_fn(|k| x0[k] + h_step * x1[k]));
        let minus = MetaFields::from_array(std::array::from_fn(|k| x0[k] - h_step * x1[k]));
        let inv = quarter / h_step;
        add_hessian_vec(f, &plus, &x1, inv, &mut out)?;
        add_hessian_vec(f, &minus, &x1, -inv, &mut out)?;
    }
    Ok(out)
}

/// Half the second change (`t^2` coefficient) of the twenty partials of the noncollinear meta-GGA
/// along the curve `fields + t change + t^2 tau2` (`tau2 = [tau2_0, T2_x, T2_y, T2_z]` from
/// paramagnetic spin currents). Uses exact analytic third partials at unpolarized points and a
/// central difference of [`hessian`] plus `H(fields) * tau2` at magnetized points.
pub fn second_change<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
    change: &MetaFields<T>,
    tau2: [T; 4],
) -> Result<MetaPartials<T>> {
    if let Some(frame) = LocalFrame::of(fields) {
        let out = second_change(
            f,
            &frame.reference(fields),
            &frame.fields(change),
            frame.tau2(tau2),
        )?;
        return Ok(frame.partials(&out));
    }
    let arr = if unpolarized(fields) {
        if T::TOLERANCE_UNIT > T::ZERO {
            unpolarized_second_change_by_curves(f, fields, change, tau2)?
        } else {
            unpolarized_second_change(f, fields, change, tau2)?
        }
    } else {
        magnetized_second_change(f, fields, change, tau2)?
    };
    Ok(partials_from_array(arr))
}

/// [`second_change`] with magnetized points differentiated by the reduction itself on series: no
/// step is taken in the fields (the difference of [`hessian`] steps across a small minority
/// density, where r2SCAN's derivatives change on a relative scale of 1e-4). Points where a unit
/// vector of the reduction is undefined, or whose series leaves the range of the real type, take
/// [`second_change`]. For the atom-centered kernel.
pub fn second_change_on_series<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
    change: &MetaFields<T>,
    tau2: [T; 4],
) -> Result<MetaPartials<T>> {
    if let Some(frame) = LocalFrame::of(fields) {
        let out = second_change_on_series(
            f,
            &frame.reference(fields),
            &frame.fields(change),
            frame.tau2(tau2),
        )?;
        return Ok(frame.partials(&out));
    }
    if !unpolarized(fields) && regular(fields) {
        if let Ok(out) = series_second_change(f, fields, change, tau2) {
            return Ok(partials_from_array(out));
        }
    }
    second_change(f, fields, change, tau2)
}

fn series_second_change<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
    change: &MetaFields<T>,
    tau2: [T; 4],
) -> Result<[T; K]> {
    let (x0, x1) = (fields.to_array(), change.to_array());
    let x: [Series<T>; K] = std::array::from_fn(|i| {
        let x2 = if i >= 16 { tau2[i - 16] } else { T::ZERO };
        Series([x0[i], x1[i], x2])
    });
    let d = lift(f, x, None)?.0.d;
    Ok(std::array::from_fn(|i| d[i].0[2]))
}

/// The unit moment `m / |m|` of a fully polarized point: no minority density, the gradient and
/// the kinetic density of the moment along the moment (all within the rounding of the sums that
/// make them). `None` anywhere else.
pub(crate) fn fully_polarized_moment<T: GridReal>(fields: &MetaFields<T>) -> Option<[T; 3]> {
    let m = fields.m;
    let mu = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).root();
    let n = fields.n;
    if !(n > T::ZERO && mu > T::ZERO) {
        return None;
    }
    let noise = T::DENSITY_NOISE * n;
    if Clamp::of_density((n - mu) * lit(0.5), noise) == Clamp::Open {
        return None;
    }
    let unit = [m[0] / mu, m[1] / mu, m[2] / mu];
    // The relative size of what may remain across the moment: the square root of the rounding of
    // the densities (a transverse amplitude enters the minority density quadratically).
    let across = T::DENSITY_NOISE.sqrt();
    let off = |v: [T; 3], along: T| {
        let d: [T; 3] = std::array::from_fn(|a| v[a] - along * unit[a]);
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).root()
    };
    let g = (0..3)
        .map(|i| fields.grad_n[i] * fields.grad_n[i])
        .fold(T::ZERO, |a, b| a + b)
        .root();
    for i in 0..3 {
        if off(fields.grad_m[i], fields.grad_n[i]) > across * (g + n) {
            return None;
        }
    }
    if off(fields.t, fields.tau) > across * (fields.tau.mag() + n) {
        return None;
    }
    Some(unit)
}

/// [`second_change`] at a fully polarized point, for a `change` that keeps the states of one spin
/// (its part across the moment, a spin flip, is ignored: the caller refuses it). The change is
/// then one of the unrestricted majority channel, whose partials come from the point function's
/// analytic third derivative: the difference of [`hessian`] that [`second_change`] takes would
/// step off the clamped minority density, and off the iso-orbital boundary of a one-orbital
/// density. `None` where the point is not fully polarized.
pub fn second_change_fully_polarized<T: GridReal, P: MetaPoint<T>>(
    f: &P,
    fields: &MetaFields<T>,
    change: &MetaFields<T>,
    tau2: [T; 4],
) -> Result<Option<MetaPartials<T>>> {
    let Some(unit) = fully_polarized_moment(fields) else {
        return Ok(None);
    };
    let zero = T::ZERO;
    let mut out = [zero; K];
    if fields.n <= T::WEIGHT_CUTOFF {
        return Ok(Some(partials_from_array(out)));
    }
    if tau2.iter().any(|&v| v != zero) {
        let mut x2 = [zero; K];
        x2[16..20].copy_from_slice(&tau2);
        add_hessian_vec(f, fields, &x2, T::ONE, &mut out)?;
    }
    let half = lit::<T>(0.5);
    let along = |v: [T; 3]| v[0] * unit[0] + v[1] * unit[1] + v[2] * unit[2];
    let dot = |a: [T; 3], b: [T; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let c_n = half * (change.n + along(change.m));
    let c_g: [T; 3] = std::array::from_fn(|i| half * (change.grad_n[i] + along(change.grad_m[i])));
    let c_tau = half * (change.tau + along(change.t));
    let g = fields.grad_n;
    let mut curve = [[zero; 3]; 7];
    curve[0] = [fields.n, c_n, zero];
    curve[2] = [dot(g, g), lit::<T>(2.) * dot(g, c_g), dot(c_g, c_g)];
    curve[5] = [fields.tau, c_tau, zero];
    let r = f.curve(curve)?;
    // The majority potential `v` enters the charge and the moment as `v / 2` each.
    out[0] += half * r[0][2];
    out[16] += half * r[5][2];
    for a in 0..3 {
        out[1 + a] += half * r[0][2] * unit[a];
        out[17 + a] += half * r[5][2] * unit[a];
    }
    for i in 0..3 {
        // The flux `2 v_s grad n_up`, its `t^2` coefficient, halved as above.
        let flux = r[2][2] * g[i] + r[2][1] * c_g[i];
        out[4 + i] += flux;
        for a in 0..3 {
            out[7 + 3 * i + a] += flux * unit[a];
        }
    }
    Ok(Some(partials_from_array(out)))
}

fn partials_from_array<T: Real>(d: [T; K]) -> MetaPartials<T> {
    MetaPartials {
        energy: T::ZERO,
        n: d[0],
        m: [d[1], d[2], d[3]],
        flux_n: [d[4], d[5], d[6]],
        flux_m: std::array::from_fn(|i| std::array::from_fn(|a| d[7 + 3 * i + a])),
        tau: d[16],
        t: [d[17], d[18], d[19]],
    }
}

#[cfg(test)]
mod tests;
