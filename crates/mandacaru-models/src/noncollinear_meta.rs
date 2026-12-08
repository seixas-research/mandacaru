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
use super::noncollinear_gga::{ORIGIN, RULE, WEIGHT_CUTOFF};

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
use super::{invalid, xc, Semilocal};
use crate::frame_clamp::{Clamp, DENSITY_NOISE, KINETIC_NOISE};
use mandacaru_math::Result;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A collinear meta-GGA point function of `(n_up, n_dn, s_uu, s_ud, s_dd, tau_up, tau_dn)` with
/// the swap symmetry of the spins.
/// Value and first partials of a 7-variable meta-GGA point function.
pub type MetaPointPartials<T = f64> = (T, [T; 7]);
/// Value, first partials, and symmetric Hessian of a 7-variable meta-GGA point function.
pub type MetaPointHessian<T = f64> = (T, [T; 7], [[T; 7]; 7]);
/// Value, first, second, and third partials of a 7-variable meta-GGA point function.
pub type MetaPointThird = (f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7]);

pub trait MetaPoint {
    /// The value and the seven partials.
    fn partials(&self, x: [f64; 7]) -> Result<MetaPointPartials>;
    /// The value, the partials and the symmetric matrix of second partials.
    fn hessian(&self, x: [f64; 7]) -> Result<MetaPointHessian>;
    /// [`Self::hessian`] with the third partials `T[i][j][k]`.
    fn third(&self, x: [f64; 7]) -> Result<MetaPointThird>;
}

/// The engine's r2SCAN.
pub struct R2scan;

impl MetaPoint for R2scan {
    fn partials(&self, x: [f64; 7]) -> Result<(f64, [f64; 7])> {
        xc::point_partials(Semilocal::R2scan, x, false)
    }
    fn hessian(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
        xc::point_hessian_meta(x)
    }
    fn third(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7])> {
        xc::point_third_meta(x)
    }
}

/// The r2SCAN meta-GGA point function with optional scalar-relativistic exchange.
pub struct R2scanRelativistic(pub bool);

impl MetaPoint for R2scanRelativistic {
    fn partials(&self, x: [f64; 7]) -> Result<(f64, [f64; 7])> {
        xc::point_partials(Semilocal::R2scan, x, self.0)
    }
    fn hessian(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
        xc::point_hessian_meta_relativistic(x, self.0)
    }
    fn third(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7])> {
        xc::point_third_meta_relativistic(x, self.0)
    }
}

/// The twenty quantities at a point.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaFields {
    pub n: f64,
    pub m: [f64; 3],
    pub grad_n: [f64; 3],
    /// `grad_m[i][a] = d_i m_a`.
    pub grad_m: [[f64; 3]; 3],
    pub tau: f64,
    /// The spin kinetic density `T = tau_vec`.
    pub t: [f64; 3],
}

impl MetaFields {
    /// The twenty quantities in the order of [`MetaPartials::to_array`].
    pub fn to_array(&self) -> [f64; K] {
        let mut out = [0.; K];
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
    pub fn from_array(a: [f64; K]) -> Self {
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
pub struct MetaPartials {
    pub energy: f64,
    pub n: f64,
    pub m: [f64; 3],
    pub flux_n: [f64; 3],
    /// `flux_m[i][a] = d f / d (d_i m_a)`.
    pub flux_m: [[f64; 3]; 3],
    pub tau: f64,
    pub t: [f64; 3],
}

impl MetaPartials {
    /// The twenty partials, in the order of [`MetaFields::to_array`].
    pub fn to_array(&self) -> [f64; K] {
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

/// The arithmetic the reduction runs in: `f64` for the potential, [`Grad`] for the kernel.
trait Num:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn c(v: f64) -> Self;
    fn re(self) -> f64;
    fn sqrt(self) -> Self;
    /// The point function's value and partials at `x`.
    fn partials<P: MetaPoint>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7])>;
    /// The point function's value, partials and second partials at `x`.
    fn hessian<P: MetaPoint>(f: &P, x: [Self; 7]) -> Result<MetaPointHessian<Self>>;
}

impl Num for f64 {
    fn c(v: f64) -> Self {
        v
    }
    fn re(self) -> f64 {
        self
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn partials<P: MetaPoint>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7])> {
        f.partials(x)
    }
    fn hessian<P: MetaPoint>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7], [[Self; 7]; 7])> {
        f.hessian(x)
    }
}

/// A value and its slopes along the twenty quantities, the inner arithmetic of the kernel (the
/// outer [`D`] carries the first partials, this one their slopes: one pass gives the Hessian).
#[derive(Clone, Copy, Debug)]
struct Grad {
    v: f64,
    s: [f64; K],
}

impl Add for Grad {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            s: std::array::from_fn(|i| self.s[i] + o.s[i]),
        }
    }
}
impl Sub for Grad {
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
impl Mul for Grad {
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
impl Div for Grad {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let v = self.v / o.v;
        Self {
            v,
            s: std::array::from_fn(|i| (self.s[i] - v * o.s[i]) / o.v),
        }
    }
}
impl Neg for Grad {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            s: self.s.map(|x| -x),
        }
    }
}

impl Num for Grad {
    fn c(v: f64) -> Self {
        Self { v, s: [0.; K] }
    }
    fn re(self) -> f64 {
        self.v
    }
    fn sqrt(self) -> Self {
        let v = self.v.sqrt();
        let k = if v > 0. { 0.5 / v } else { 0. };
        Self {
            v,
            s: self.s.map(|x| x * k),
        }
    }
    fn partials<P: MetaPoint>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7])> {
        let (value, p, h) = f.hessian(x.map(|v| v.v))?;
        let along = |row: &[f64; 7]| -> [f64; K] {
            std::array::from_fn(|q| (0..7).map(|j| row[j] * x[j].s[q]).sum())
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
    fn hessian<P: MetaPoint>(f: &P, x: [Self; 7]) -> Result<(Self, [Self; 7], [[Self; 7]; 7])> {
        let (value, p, h, third) = f.third(x.map(|v| v.v))?;
        let along = |row: &[f64; 7]| -> [f64; K] {
            std::array::from_fn(|q| (0..7).map(|j| row[j] * x[j].s[q]).sum())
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
        Self {
            v: S::c(v),
            d: [S::c(0.); K],
        }
    }
    fn scale(self, s: f64) -> Self {
        let k = S::c(s);
        Self {
            v: self.v * k,
            d: self.d.map(|x| x * k),
        }
    }
    /// `sqrt` of a nonnegative square, with a zero slope at zero (the analytic quantities that
    /// carry it are even in it).
    fn root(self) -> Self {
        if self.v.re() > 0. {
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
    fn clamp_kinetic(self, noise: f64) -> (Self, f64) {
        self.clamped(Clamp::of(self.v.re(), noise))
    }
    /// The clamp of a frame DENSITY, two-sided: a value within `noise` of zero on either side is
    /// round-off, so a tiny positive value is set to exactly zero too (the collinear code has no
    /// minority density there, and the functional's slope in it is not continuous at zero;
    /// [`Clamp::of_density`]).
    fn clamp_density(self, noise: f64) -> (Self, f64) {
        self.clamped(Clamp::of_density(self.v.re(), noise))
    }
    fn clamped(self, clamp: Clamp) -> (Self, f64) {
        let kept = match clamp {
            Clamp::Open => self,
            Clamp::Rounded => Self {
                v: S::c(0.),
                d: self.d,
            },
            Clamp::Cut => Self::c(0.),
        };
        (kept, clamp.indicator())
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
struct Eval<S> {
    first: [D<S>; 3],
    second: [[f64; 3]; 3],
}

/// The invariants and branch inputs of a point.
struct Point<'a, P, S> {
    f: &'a P,
    n: D<S>,
    /// `(s_uu, s_ud, s_dd)` of the branches `beta = +omega` and `-omega`, as sums of squares of
    /// exact differences (the gradient layer's `u_b`, `v_b`, `C_perp`): a minority gradient far
    /// below the majority's keeps its digits.
    plus: [D<S>; 3],
    minus: [D<S>; 3],
    tau: D<S>,
    /// The magnitudes `mu`, `omega`, `|T|` and their relative sizes.
    size: [D<S>; 3],
    ratio: [f64; 3],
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
struct At<S> {
    mu: D<S>,
    x: f64,
    gamma: D<S>,
}

impl<P: MetaPoint, S: Num> Point<'_, P, S> {
    /// The seven arguments of `f` at a point and their slopes in the odd variables (with the
    /// indicators of the density and kinetic clamps).
    fn arguments(&self, at: &At<S>) -> ([D<S>; 7], [[f64; 7]; 3]) {
        // The frame densities are nonnegative in exact arithmetic: a value within the band of zero,
        // on either side, is rounding and is set to zero with its slopes kept. The kinetic frame
        // density has a one-sided band (see `DENSITY_NOISE` and `KINETIC_NOISE`).
        let noise = DENSITY_NOISE * self.n.v.re().abs();
        let (up, iu) = ((self.n + at.mu).scale(0.5)).clamp_density(noise);
        let (dn, id) = ((self.n - at.mu).scale(0.5)).clamp_density(noise);
        let band = KINETIC_NOISE * self.tau.v.re().abs();
        let (tu, itu) = ((self.tau + at.gamma).scale(0.5)).clamp_kinetic(band);
        let (td, itd) = ((self.tau - at.gamma).scale(0.5)).clamp_kinetic(band);
        // The mean of the two branches with nonnegative weights.
        let (wp, wm) = (0.5 * (1. + at.x), 0.5 * (1. - at.x));
        let [uu, ud, dd] =
            std::array::from_fn(|i| self.plus[i].scale(wp) + self.minus[i].scale(wm));
        let mut slopes = [[0.; 7]; 3];
        slopes[0][0] = 0.5 * iu;
        slopes[0][1] = -0.5 * id;
        slopes[1][2] = 0.5;
        slopes[1][4] = -0.5;
        slopes[2][5] = 0.5 * itu;
        slopes[2][6] = -0.5 * itd;
        ([up, dn, uu, ud, dd, tu, td], slopes)
    }

    fn plain(x: &[D<S>; 7]) -> [S; 7] {
        // A diagonal contraction is nonnegative up to round-off (`omega <= (g + C) / 2`).
        let mut out = x.map(|v| v.v);
        for i in [2, 4] {
            if out[i].re() < 0. {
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
            let first = std::array::from_fn(|a| D::c((0..7).map(|j| p[j].re() * s[a][j]).sum()));
            return Ok(Eval {
                first,
                second: [[0.; 3]; 3],
            });
        }
        let (_, p, h) = S::hessian(self.f, Self::plain(&x))?;
        let first = std::array::from_fn(|a| {
            let mut out = D {
                v: (0..7).fold(S::c(0.), |acc, j| acc + p[j] * S::c(s[a][j])),
                d: [S::c(0.); K],
            };
            for (k, xk) in x.iter().enumerate() {
                let weight = (0..7).fold(S::c(0.), |acc, j| acc + h[j][k] * S::c(s[a][j]));
                for i in 0..K {
                    out.d[i] = out.d[i] + weight * xk.d[i];
                }
            }
            out
        });
        let second = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                let mut sum = 0.;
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
    fn at(&self, pair: (Odd, Odd), x: f64, y: f64, third: (Odd, f64)) -> At<S> {
        let mut out = At {
            mu: D::c(0.),
            x: 0.,
            gamma: D::c(0.),
        };
        for (which, t) in [(pair.0, x), (pair.1, y), third] {
            match which {
                Odd::Mu => out.mu = self.size[0].scale(t),
                Odd::Beta => out.x = t,
                Odd::Gamma => out.gamma = self.size[2].scale(t),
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
        if ra.min(rb) >= SERIES_META {
            let corners = [phi(1., 1.)?, phi(1., -1.)?, phi(-1., 1.)?, phi(-1., -1.)?];
            let mixed = (corners[0] - corners[1] - corners[2] + corners[3]).scale(0.25);
            return Ok(mixed / (size_a * size_b));
        }
        if ra.max(rb) < ORIGIN {
            // The corner: the mean of the mixed second derivative, a value.
            let mut sum = 0.;
            for &(sign, weight) in Self::signs(average) {
                for (x, wx) in RULE {
                    for (y, wy) in RULE {
                        let e = self.full(&self.at((a, b), x, y, (c, sign)), true)?;
                        sum += weight * wx * wy * e.second[a as usize][b as usize];
                    }
                }
            }
            return Ok(D::c(sum));
        }
        // One variable small: a Gauss mean of the first derivative along it, the other a
        // difference of its two signs.
        let (small, size_large, swap) = if ra <= rb {
            (a, size_b, false)
        } else {
            (b, size_a, true)
        };
        let mean = |sign_large: f64| -> Result<D<S>> {
            let mut sum = D::c(0.);
            for &(sign, weight) in Self::signs(average) {
                for (t, w) in RULE {
                    let (x, y) = if swap {
                        (sign_large, t)
                    } else {
                        (t, sign_large)
                    };
                    let e = self.full(&self.at((a, b), x, y, (c, sign)), false)?;
                    sum = sum + e.first[small as usize].scale(weight * w);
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
fn lift<P: MetaPoint, S: Num>(
    f: &P,
    x: [S; K],
    frozen: Option<[f64; 3]>,
) -> Result<(D<S>, [f64; 3])> {
    lift_with(f, x, frozen, false)
}

/// [`lift`]; with `values_only` the quotients' slopes are not wanted (their Gauss nodes take the
/// first partials alone).
fn lift_with<P: MetaPoint, S: Num>(
    f: &P,
    x: [S; K],
    frozen: Option<[f64; 3]>,
    values_only: bool,
) -> Result<(D<S>, [f64; 3])> {
    if x.iter().any(|v| !v.re().is_finite()) {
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
    let (nv, muv) = (n.v.re(), mu.v.re());
    let total = (nv + muv).max(0.) * 0.5 + (nv - muv).max(0.) * 0.5;
    if total <= WEIGHT_CUTOFF {
        return Ok((D::c(0.), [0.; 3]));
    }
    let g = dot(&gn, &gn);
    let cc = (0..3).fold(D::c(0.), |s, i| s + dot(&gm[i], &gm[i]));
    let w: [D<S>; 3] = std::array::from_fn(|a| (0..3).fold(D::c(0.), |s, i| s + gn[i] * gm[i][a]));
    let omega = dot(&w, &w).root();
    let t_size = dot(&t, &t).root();
    // The branch contractions from `u_b = (grad n + b q) / 2`, `v_b = (grad n - b q) / 2`,
    // `q_i = w^ . d_i m` and `C_perp = sum (d_i m_a - w^_a q_i)^2` (`C_perp = C` where `w = 0`).
    let w_hat: [D<S>; 3] = if omega.v.re() > 0. {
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
    let ratio = |x: f64, scale: f64| {
        if scale > 0. {
            x / scale
        } else if x > 0. {
            1.
        } else {
            0.
        }
    };
    let mut point = Point {
        f,
        n,
        plus: branch(1.),
        minus: branch(-1.),
        tau,
        size: [mu, omega, t_size],
        ratio: [
            ratio(muv, nv.abs()),
            ratio(2. * omega.v.re(), g.v.re() + cc.v.re()),
            ratio(t_size.v.re(), tau.v.re().abs()),
        ],
        corners: [[D::c(0.); 2]; 2],
        values_only,
    };
    if (g.v.re() + cc.v.re()).sqrt() <= GRADIENT_NOISE * nv.max(0.).powf(4. / 3.) {
        point.ratio[1] = 0.;
    }
    let mut a = D::c(0.);
    for (i, sb) in [1., -1.].into_iter().enumerate() {
        for (j, st) in [1., -1.].into_iter().enumerate() {
            let at = At {
                mu,
                x: sb,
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
        Some(q) => q.map(D::c),
        None => [
            point.quotient(Odd::Mu, Odd::Beta, Odd::Gamma, true)?,
            point.quotient(Odd::Mu, Odd::Gamma, Odd::Beta, true)?,
            point.quotient(Odd::Beta, Odd::Gamma, Odd::Mu, false)?,
        ],
    };
    let out = a + kappa * q[0] + kappa_t * q[1] + lambda * q[2];
    if !out.v.re().is_finite() || out.d.iter().any(|v| !v.re().is_finite()) {
        return Err(invalid("nonfinite noncollinear meta-GGA evaluation"));
    }
    Ok((out, q.map(|v| v.v.re())))
}

/// The energy density and its partials of the point function `f` lifted to the Pauli fields.
pub fn evaluate<P: MetaPoint>(f: &P, fields: &MetaFields) -> Result<MetaPartials> {
    if fields.m == [0.; 3] && fields.grad_m == [[0.; 3]; 3] && fields.t == [0.; 3] {
        if !fields.n.is_finite()
            || !fields.tau.is_finite()
            || fields.grad_n.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("the noncollinear meta-GGA needs finite fields"));
        }
        let total = fields.n.max(0.);
        if total <= WEIGHT_CUTOFF {
            return Ok(MetaPartials::default());
        }
        let gn = fields.grad_n;
        let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
        let tau_half = (0.5 * fields.tau).max(0.);
        let (energy, p) = f.partials([
            0.5 * total,
            0.5 * total,
            0.25 * g,
            0.25 * g,
            0.25 * g,
            tau_half,
            tau_half,
        ])?;
        let slope = 0.5 * (p[2] + p[3] + p[4]);
        return Ok(MetaPartials {
            energy,
            n: 0.5 * (p[0] + p[1]),
            m: [0.; 3],
            flux_n: [slope * gn[0], slope * gn[1], slope * gn[2]],
            flux_m: [[0.; 3]; 3],
            tau: 0.5 * (p[5] + p[6]),
            t: [0.; 3],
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
fn regular(fields: &MetaFields) -> bool {
    let d = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mu = d(fields.m, fields.m).sqrt();
    let w: [f64; 3] =
        std::array::from_fn(|a| (0..3).map(|i| fields.grad_n[i] * fields.grad_m[i][a]).sum());
    let omega = d(w, w).sqrt();
    let g = d(fields.grad_n, fields.grad_n);
    let c: f64 = fields.grad_m.iter().flatten().map(|v| v * v).sum();
    let t = d(fields.t, fields.t).sqrt();
    let noise = (g + c).sqrt() <= GRADIENT_NOISE * fields.n.max(0.).powf(4. / 3.);
    mu >= FLOOR * fields.n.abs()
        && t >= FLOOR * fields.tau.abs()
        && (noise || 2. * omega >= FLOOR * (g + c))
}

/// The relative size of every spin quantity below which a point is unpolarized for the kernel:
/// round-off (a Kramers-unpolarized state's), where the closed form's neglect of their first
/// order is below the round-off of the rest.
pub const UNPOLARIZED: f64 = 1e-12;

/// Whether every spin quantity (`m`, `grad m`, `T`) is below [`UNPOLARIZED`] of its scale: an
/// unpolarized point, whose Hessian is [`unpolarized_hessian`].
fn unpolarized(fields: &MetaFields) -> bool {
    let d = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let g = d(fields.grad_n, fields.grad_n).sqrt();
    let c: f64 = fields
        .grad_m
        .iter()
        .flatten()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    let g_scale = g.max(GRADIENT_NOISE * fields.n.max(0.).powf(4. / 3.));
    d(fields.m, fields.m).sqrt() <= UNPOLARIZED * fields.n.abs()
        && c <= UNPOLARIZED * g_scale
        && d(fields.t, fields.t).sqrt() <= UNPOLARIZED * fields.tau.abs()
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
fn unpolarized_hessian<P: MetaPoint>(f: &P, fields: &MetaFields) -> Result<[[f64; K]; K]> {
    let n = fields.n;
    let gn = fields.grad_n;
    let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
    let total = n.max(0.);
    let mut out = [[0.; K]; K];
    if total <= WEIGHT_CUTOFF {
        return Ok(out);
    }
    let tau_half = (0.5 * fields.tau).max(0.);
    let x0 = [
        0.5 * total,
        0.5 * total,
        0.25 * g,
        0.25 * g,
        0.25 * g,
        tau_half,
        tau_half,
    ];
    let (_, p, h) = f.hessian(x0)?;
    // The charge block: the arguments' slopes in (n, grad n, tau_0) and their second partials.
    let mut jac = [[0.; 7]; K];
    jac[0][0] = 0.5;
    jac[0][1] = 0.5;
    for i in 0..3 {
        for j in [2, 3, 4] {
            jac[4 + i][j] = 0.5 * gn[i];
        }
    }
    jac[16][5] = 0.5;
    jac[16][6] = 0.5;
    let charge = [0, 4, 5, 6, 16];
    for &u in &charge {
        for &v in &charge {
            let mut value = 0.;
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
        out[4 + i][4 + i] += 0.5 * (p[2] + p[3] + p[4]);
    }
    // The odd variables.
    let e = [
        [0.5, -0.5, 0., 0., 0., 0., 0.],
        [0., 0., 0.5, 0., -0.5, 0., 0.],
        [0., 0., 0., 0., 0., 0.5, -0.5],
    ];
    let odd = |a: usize, b: usize| -> f64 {
        let mut value = 0.;
        for j in 0..7 {
            for k in 0..7 {
                value += h[j][k] * e[a][j] * e[b][k];
            }
        }
        value
    };
    let (mumu, betabeta, gammagamma) = (odd(0, 0), odd(1, 1), odd(2, 2));
    let (q1, q2, q3) = (odd(0, 1), odd(0, 2), odd(1, 2));
    let h_c = 0.25 * (p[2] - p[3] + p[4]);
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
            out[gma][gma] += 2. * h_c;
        }
    }
    Ok(out)
}

/// The twenty-by-twenty symmetric matrix of second partials of the energy density at `fields`
/// (the kernel; module docs), row-major in the order of [`MetaFields::to_array`].
pub fn hessian<P: MetaPoint>(f: &P, fields: &MetaFields) -> Result<[[f64; K]; K]> {
    let columns = |x: [f64; K], frozen: Option<[f64; 3]>| -> Result<[[f64; K]; K]> {
        let point: [Grad; K] = std::array::from_fn(|i| {
            let mut s = [0.; K];
            s[i] = 1.;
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
        let mut sum = [[0.; K]; K];
        for sign in [1., -1.] {
            let mut shifted = *fields;
            let scale_n = fields.n.abs().max(f64::MIN_POSITIVE);
            shifted.m[2] += sign * SHIFT * scale_n;
            for i in 0..3 {
                shifted.grad_m[i][2] += sign * SHIFT * fields.grad_n[i];
            }
            shifted.t[2] += sign * SHIFT * fields.tau.abs();
            // The quotients as values, from the first partials alone (module docs).
            let (_, q) = lift_with(f, shifted.to_array(), None, true)?;
            let h = columns(shifted.to_array(), Some(q))?;
            for i in 0..K {
                for j in 0..K {
                    sum[i][j] += 0.5 * h[i][j];
                }
            }
        }
        sum
    };
    // The two mixed orders differ by round-off; their mean is symmetric exactly.
    for i in 0..K {
        for j in 0..i {
            let mean = 0.5 * (out[i][j] + out[j][i]);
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
fn unpolarized_second_change<P: MetaPoint>(
    f: &P,
    fields: &MetaFields,
    change: &MetaFields,
    tau2: [f64; 4],
) -> Result<[f64; K]> {
    let mut out = [0.; K];
    let n = fields.n;
    let total = n.max(0.);
    if total <= WEIGHT_CUTOFF {
        return Ok(out);
    }
    let gn = fields.grad_n;
    let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
    let tau_half = (0.5 * fields.tau).max(0.);
    let x0 = [
        0.5 * total,
        0.5 * total,
        0.25 * g,
        0.25 * g,
        0.25 * g,
        tau_half,
        tau_half,
    ];
    let (_, _, h, t3) = f.third(x0)?;
    let dgn = change.grad_n;
    let gn_dot_dgn: f64 = (0..3).map(|i| gn[i] * dgn[i]).sum();
    let dgn_sq: f64 = (0..3).map(|i| dgn[i] * dgn[i]).sum();
    // Charge Jacobian jac[u][j] = dx_j / du for u in {0, 4, 5, 6, 16}.
    let mut jac = [[0.; 7]; K];
    jac[0][0] = 0.5;
    jac[0][1] = 0.5;
    for i in 0..3 {
        for j in [2, 3, 4] {
            jac[4 + i][j] = 0.5 * gn[i];
        }
    }
    jac[16][5] = 0.5;
    jac[16][6] = 0.5;
    let dx1 = [
        0.5 * change.n,
        0.5 * change.n,
        0.5 * gn_dot_dgn,
        0.5 * gn_dot_dgn,
        0.5 * gn_dot_dgn,
        0.5 * change.tau,
        0.5 * change.tau,
    ];
    let dx2 = [
        0.,
        0.,
        0.25 * dgn_sq,
        0.25 * dgn_sq,
        0.25 * dgn_sq,
        0.5 * tau2[0],
        0.5 * tau2[0],
    ];
    let mut p1 = [0.; 7];
    let mut p2 = [0.; 7];
    for j in 0..7 {
        for k in 0..7 {
            p1[j] += h[j][k] * dx1[k];
            p2[j] += h[j][k] * dx2[k];
            for l in 0..7 {
                p2[j] += 0.5 * t3[j][k][l] * dx1[k] * dx1[l];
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
        out[4 + i] += 0.5 * dgn[i] * (p1[2] + p1[3] + p1[4]);
    }
    // Spin block M(c) and its derivatives wrt x_k.
    let e = [
        [0.5, -0.5, 0., 0., 0., 0., 0.],
        [0., 0., 0.5, 0., -0.5, 0., 0.],
        [0., 0., 0., 0., 0., 0.5, -0.5],
    ];
    let odd = |a: usize, b: usize| -> f64 {
        let mut value = 0.;
        for j in 0..7 {
            for k in 0..7 {
                value += h[j][k] * e[a][j] * e[b][k];
            }
        }
        value
    };
    let dodd = |a: usize, b: usize, k: usize| -> f64 {
        let mut value = 0.;
        for r in 0..7 {
            for s in 0..7 {
                value += t3[r][s][k] * e[a][r] * e[b][s];
            }
        }
        value
    };
    let (betabeta, gammagamma) = (odd(1, 1), odd(2, 2));
    let (q1, q2, q3) = (odd(0, 1), odd(0, 2), odd(1, 2));
    let dmumu: [f64; 7] = std::array::from_fn(|k| dodd(0, 0, k));
    let dbetabeta: [f64; 7] = std::array::from_fn(|k| dodd(1, 1, k));
    let dgammagamma: [f64; 7] = std::array::from_fn(|k| dodd(2, 2, k));
    let dq1: [f64; 7] = std::array::from_fn(|k| dodd(0, 1, k));
    let dq2: [f64; 7] = std::array::from_fn(|k| dodd(0, 2, k));
    let dq3: [f64; 7] = std::array::from_fn(|k| dodd(1, 2, k));
    let dh_c: [f64; 7] = std::array::from_fn(|k| 0.25 * (h[2][k] - h[3][k] + h[4][k]));

    // 1. Charge-spin-spin: 1/2 s1^T (dM / dc) s1.
    let mut s_m2 = 0.;
    let mut s_w2 = 0.;
    let mut s_t2 = 0.;
    let mut s_mw = 0.;
    let mut s_mt = 0.;
    let mut s_wt = 0.;
    let mut s_c = 0.;
    let mut w_a = [0.; 3];
    let mut dw_a = [0.; 3];
    for a in 0..3 {
        let ma = change.m[a];
        let ta = change.t[a];
        let mut wa = 0.;
        let mut dwa = 0.;
        let mut ca = 0.;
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
    let mut dform_dx = [0.; 7];
    for k in 0..7 {
        dform_dx[k] = 0.5
            * (dmumu[k] * s_m2
                + dbetabeta[k] * s_w2
                + dgammagamma[k] * s_t2
                + 2. * dq1[k] * s_mw
                + 2. * dq2[k] * s_mt
                + 2. * dq3[k] * s_wt
                + 2. * dh_c[k] * s_c);
    }
    for &u in &charge {
        for k in 0..7 {
            out[u] += dform_dx[k] * jac[u][k];
        }
    }
    for i in 0..3 {
        let mut extra = 0.;
        for a in 0..3 {
            extra +=
                (betabeta * w_a[a] + q1 * change.m[a] + q3 * change.t[a]) * change.grad_m[i][a];
        }
        out[4 + i] += extra;
    }

    // 2. Spin-charge-spin + spin-tau2: (dM/dt) s1 + M s2.
    let dot7 = |v: &[f64; 7]| -> f64 { (0..7).map(|k| v[k] * dx1[k]).sum() };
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
                + 2. * d_hc * change.grad_m[i][a]
                + q3 * gn[i] * tau2[1 + a];
        }
    }
    Ok(out)
}

#[inline(never)]
fn add_hessian_vec<P: MetaPoint>(
    f: &P,
    at: &MetaFields,
    vec: &[f64; K],
    scale: f64,
    out: &mut [f64; K],
) -> Result<()> {
    let h = hessian(f, at)?;
    for i in 0..K {
        let mut s = 0.;
        for j in 0..K {
            s += h[i][j] * vec[j];
        }
        out[i] += scale * s;
    }
    Ok(())
}

#[inline(never)]
fn magnetized_second_change<P: MetaPoint>(
    f: &P,
    fields: &MetaFields,
    change: &MetaFields,
    tau2: [f64; 4],
) -> Result<[f64; K]> {
    let mu =
        (fields.m[0] * fields.m[0] + fields.m[1] * fields.m[1] + fields.m[2] * fields.m[2]).sqrt();
    let total = 0.5 * (fields.n + mu).max(0.) + 0.5 * (fields.n - mu).max(0.);
    if total <= WEIGHT_CUTOFF {
        return Ok([0.; K]);
    }
    let x0 = fields.to_array();
    let x1 = change.to_array();
    let mut out = [0.; K];
    // H(x0) * x2 (only tau2 slots 16..20 are nonzero).
    if tau2.iter().any(|&v| v != 0.) {
        let mut x2 = [0.; K];
        x2[16..20].copy_from_slice(&tau2);
        add_hessian_vec(f, fields, &x2, 1., &mut out)?;
    }
    // 1/2 d/dt [H(x0 + t x1) x1] by central difference of `hessian`.
    let g_scale = (x0[4] * x0[4] + x0[5] * x0[5] + x0[6] * x0[6])
        .sqrt()
        .max(GRADIENT_NOISE * fields.n.max(0.).powf(4. / 3.));
    let scales = [
        fields.n.abs().max(1e-12),
        g_scale.max(1e-12),
        fields.tau.abs().max(1e-12),
    ];
    let mut rel = 0f64;
    for k in 0..4 {
        rel = rel.max(x1[k].abs() / scales[0]);
    }
    for k in 4..16 {
        rel = rel.max(x1[k].abs() / scales[1]);
    }
    for k in 16..20 {
        rel = rel.max(x1[k].abs() / scales[2]);
    }
    if rel > 0. {
        let h_step = (1e-4 / rel).min(0.25 / rel);
        let plus = MetaFields::from_array(std::array::from_fn(|k| x0[k] + h_step * x1[k]));
        let minus = MetaFields::from_array(std::array::from_fn(|k| x0[k] - h_step * x1[k]));
        let inv = 0.25 / h_step;
        add_hessian_vec(f, &plus, &x1, inv, &mut out)?;
        add_hessian_vec(f, &minus, &x1, -inv, &mut out)?;
    }
    Ok(out)
}

/// Half the second change (`t^2` coefficient) of the twenty partials of the noncollinear meta-GGA
/// along the curve `fields + t change + t^2 tau2` (`tau2 = [tau2_0, T2_x, T2_y, T2_z]` from
/// paramagnetic spin currents). Uses exact analytic third partials at unpolarized points and a
/// central difference of [`hessian`] plus `H(fields) * tau2` at magnetized points.
pub fn second_change<P: MetaPoint>(
    f: &P,
    fields: &MetaFields,
    change: &MetaFields,
    tau2: [f64; 4],
) -> Result<MetaPartials> {
    let arr = if unpolarized(fields) {
        unpolarized_second_change(f, fields, change, tau2)?
    } else {
        magnetized_second_change(f, fields, change, tau2)?
    };
    Ok(partials_from_array(arr))
}

fn partials_from_array(d: [f64; K]) -> MetaPartials {
    MetaPartials {
        energy: 0.,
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
