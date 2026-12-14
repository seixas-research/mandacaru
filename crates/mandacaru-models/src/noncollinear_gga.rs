//! The noncollinear gradient functional: the (b2) reduction layer.
//!
//! A magnetic spinor state has the Pauli fields `n` and `m = (m_x, m_y, m_z)` and their gradients.
//! The engine's collinear (unrestricted) functionals are a point function
//! `f(n_up, n_dn, s_uu, s_ud, s_dd)` of the two spin densities and the contractions `s_st = grad
//! n_s . grad n_t` of their gradients. This module turns that point function into a function of
//! the 16 Pauli quantities `(n, m, d_i n, d_i m_a)` that is exact for every collinear state, a
//! sign change of `m` included, and analytic in the fields everywhere (the nodes of `m` included),
//! with its first partials (the potentials and the fluxes) and their directional derivative (the
//! kernel). It is a smoothed form of the Scalmani-Frisch variables, J. Chem. Theory Comput. 8,
//! 2193 (2012), doi:10.1021/ct300441z: the sign function of their spin-gradient variable is
//! replaced by smooth branch weights.
//!
//! # The functional
//!
//! With the polynomial invariants
//!
//! ```text
//! g = |grad n|^2,   C = sum_{ia} (d_i m_a)^2,   w_a = sum_i d_i n d_i m_a,
//! nu = m.m,   W = w.w,   kappa = w.m,
//! ```
//!
//! and `mu = sqrt(nu)`, `omega = sqrt(W)` (the argument of the engine's `f` needs
//! `n_pm = (n +- mu) / 2`; no sign function, unit vector `m / |m|` or axis enters the definition),
//! the two branch points of the collinear function are
//!
//! ```text
//! h_b = f(n_+, n_-, s_uu^b, s_ud, s_dd^b),   b = +-1,   n_pm = max((n +- mu) / 2, 0),
//! s_uu^b = (g + C) / 4 + b omega / 2,   s_dd^b = (g + C) / 4 - b omega / 2,   s_ud = (g - C) / 4,
//! ```
//!
//! and the energy density is their mixture
//!
//! ```text
//! f~ = p_+ h_+ + p_- h_-,   p_b = (1 + b c) / 2,   c = kappa / (mu omega)  clamped to [-1, 1].
//! ```
//!
//! Exactly, `f~ = a(nu, W) + kappa d(nu, W)` with `a = (h_+ + h_-) / 2` and `d = (h_+ - h_-) /
//! (2 mu omega)`, both analytic in the polynomial invariants (the swap symmetry
//! `f(n_up, n_dn, s_uu, s_ud, s_dd) = f(n_dn, n_up, s_dd, s_ud, s_uu)` makes `h(mu, beta)` even
//! under `(mu, beta) -> (-mu, -beta)`), so `f~` is as smooth as `f` and a node of `m` is a regular
//! point. For `m = s e` and `grad m_a = e_a grad s`, `w = (grad n . grad s) e`, `c = +-1`, the
//! mixture keeps one branch, whose arguments are the unrestricted function's, so `f~` equals the
//! collinear `f` to round-off, whatever the sign of `s`. `C = Tr S` (not `|grad mu|^2`) makes the
//! branch pair the gradients of two real vectors (`omega^2 <= g C`), so both branch gradients
//! stay nonnegative. They are evaluated as sums of squares of exact differences, `s_uu^b = |u_b|^2 +
//! C_perp / 4`, `s_dd^b = |v_b|^2 + C_perp / 4`, `s_ud = u_b . v_b - C_perp / 4`, with `u_b, v_b
//! = (grad n +- b q) / 2`, `q_i = w^ . d_i m`, `w^ = w / omega` and `C_perp = sum_ia (d_i m_a -
//! w^_a q_i)^2`: the same numbers as above, without the cancellation of `g - C` and `g + C - 2
//! omega` where the minority gradient is far below the majority's (a huge partial of `f`
//! multiplies it there).
//!
//! # The partials
//!
//! With `f_1..f_5` the partials of `f` at branch `b`, `ind_pm` the indicators of the clamps and
//! `h_n = (ind_+ f_1 + ind_- f_2) / 2`, `h_mu = (ind_+ f_1 - ind_- f_2) / 2`,
//! `h_beta = (f_3 - f_5) / 2`:
//!
//! ```text
//! d f~/d n        = sum_b p_b h_n^b
//! d f~/d m        = L_mu m + d w,                   L_mu = (sum_b p_b h_mu^b - c omega d) / mu
//! d f~/d(d_i n)   = sum_b p_b [(f_3 + f_4/2) u_b + (f_5 + f_4/2) v_b] + d m_perp . d_i m
//! d f~/d(d_i m_a) = sum_b p_b [(f_3 - f_4/2) A_b + (f_5 - f_4/2) B_b] + d m_perp_a d_i n
//! ```
//!
//! with the branch's own virtual spin gradients `u_b, v_b = (d_i n +- b q_i) / 2`, `A_b, B_b =
//! (d_i m_a +- b w^_a d_i n) / 2`, `q_i = w^ . d_i m`, `w^ = w / omega` and `m_perp = m - c mu w^`.
//! This is the derivative of `f~` regrouped so that a large engine partial multiplies the gradient
//! it belongs to: a collinear state keeps one branch (`p_- = 0`), and `u_b - v_b` is the exact
//! difference of the field gradients. The torque is `m x (d f~/d m) = d (m x w)`, and the rigid
//! rotation identity `m x d f~/d m + sum_i d_i m x d f~/d(d_i m) = 0` holds pointwise.
//!
//! # The removable singularities
//!
//! `d`, `L_mu` and the weights of `w^` are quotients of differences that vanish where `m` or `w`
//! does. They are evaluated in the regimes below, chosen by `mu / n` and `omega~ = 2 omega /
//! (g + C)`, so that the potential and the fluxes are accurate to a few `1e-15` of their largest
//! entry at every point (measured against the exact closed form of a swap-symmetric model, by
//! decade of both ratios from `1e-14` to `0.9`, with fifth-order terms in `mu` and in the branch
//! gradient) and the directional derivative to a few `1e-8`.
//!
//! * **Mixture** (both at least [`SERIES_BELOW`]): `d = (h_+ - h_-) / (2 mu omega)`. The two
//!   branch values agree to `omega~`, so the quotient carries `1e-16 |h| / (omega~ |gradient part of
//!   h|)` of relative error in the fluxes: `6e-16 / omega~` on a model whose gradient part is of the
//!   density part's size (`1e-12` at `1e-3`, `1e-14` at `3e-2`), and up to about a hundred times more
//!   in weak-gradient states of the engine's functions (the step between the mixture and the small
//!   regime at the switch reaches `3e-12` for `pbe` and `4e-12` for `hse06`, in the states of the
//!   crossover gate with the gradient scale `a` at 0.3, and falls as `a` grows).
//! * **Small `mu`**: `d = mean over x in [-mu, mu] of h_mu(x, +omega) / omega`, a four-node Gauss
//!   rule on this exact identity, with no cancellation. The rule is exact to degree seven in `x`, so
//!   it errs by the eighth Taylor coefficient times `mu~^8` (a small factor: about `6e-3 mu~^8` of the
//!   coefficient); on the model, with terms of order nine in `mu` and in the branch gradient, the
//!   whole sweep stays within `1.2e-14` at the switch. A function with a slope kink inside a spin
//!   channel ([`CollinearPoint::kink`]: the hybrid's hole model at `t = 1`) has its rule applied
//!   piece by piece between the kinks that fall inside the interval, since a Gauss rule is exact
//!   for a smooth integrand and not across a kink (the canted H2 Fock of the hybrid missed
//!   its energy by 4.1e-8 with the rule across the kink, 1.9e-10 with the pieces). The kink's
//!   position moves with the fields, so it is carried in the layer's arithmetic (two Newton steps
//!   of its equation from the root on the values): the kernel and the second change are the
//!   derivatives of the split rule, the moving kink included.
//! * **Small `omega`**: the same in the other variable, `d = mean over y in [-omega, omega] of
//!   h_beta(mu, y) / mu`, split at the kinks alike.
//! * **Corner** (both below [`ORIGIN`]): the mixed second derivative from the point Hessian.
//!
//! Below [`FLOOR`] in `mu / n` or in `omega~` the layer uses the invariant form `f~ = a + kappa d`:
//! the derivatives of `a` and `d` in `nu` and `W` that carry `1 / mu` or `1 / omega` come from the
//! point Hessian, and their weights are polynomial. The value of `f~` never depends on the
//! regime. Where every gradient is zero (LDA, a point under the weight cutoff) the two branches
//! coincide, `w`, `kappa` and the fluxes vanish, and the layer takes one evaluation of the point
//! function (`gradient_free`), value-identical to the general path.
//!
//! `omega~` is a ratio, so it says nothing about a point whose gradients are themselves round-off
//! (the bond midpoint of a molecule, a symmetry point: `|grad n|` of `1e-14` with `omega~` of order
//! one): there the branch values `h_+` and `h_-` differ by `omega f_beta`, far below their own
//! round-off, and the mixture quotient `(h_+ - h_-) / (2 mu omega)` has no digits (it multiplied
//! `m_a d_i n` in the flux of `m_a`, and the first-order Fock of a magnetized H2 with PBE missed by
//! 7e-3 of its scale). The regime is therefore chosen by `omega~` **as the branch
//! values and partials resolve it**: the largest same-slot relative separation of `h`, `f3`, `f4`
//! and `f5` between the two branches, `|a_+ - a_-| / (|a_+| + |a_-|)`, over `mu~`. The values alone
//! would read `omega~` times the share of the energy that depends on the gradient contraction, which
//! is `1e-8` at a strongly polarized point whose minority channel has a reduced gradient of order
//! one, where the partials of the branches differ by order one; the series would then be used where
//! it is invalid and the layer's partials would not be the derivative of its energy. The regime is
//! taken from it whenever that falls below [`NOISE_BELOW`] (and `mu~` is above [`FLOOR`]): the point
//! then takes the small-`omega` rule and, below [`FLOOR`], the Hessian, whose partials are evaluated
//! directly at the tiny contractions and carry no difference of branches. Above [`NOISE_BELOW`] the
//! choice is the ratios' own, so a state whose gradients are not negligible against its density
//! keeps the regimes it had.
//!
//! Two thresholds trade two errors against each other. [`SERIES_BELOW`] balances the mixture
//! quotient's round-off (falling as `1 / omega~`) against the rule's truncation (rising as
//! `omega~^8`). [`ORIGIN`] balances the corner's value-only `d`, whose slope would need a third
//! derivative of the point function (the directional derivative errs by about `omega~` times that
//! scale), against the small-regime quotient's directional round-off (about `2e-15 / omega~`); the
//! two scalings cross near `3e-8`. What is left is a band around `FLOOR` and `ORIGIN`
//! (`omega~` in `[1.8e-8, 3.3e-8]`) where the directional derivative of the model errs by up to
//! `1.4e-7`; the engine's functions stay below `5e-8` there in the finite-difference gates.
//!
//! # The kernel
//!
//! [`directional`] evaluates the layer on dual numbers (value and slope along a change of the 16
//! fields), lifting the collinear point function with its Hessian
//! ([`CollinearPoint::hessian`]), so the returned slope is the directional derivative of the
//! partials by construction. The dual number is local to this module: the engine's `Scalar` has no
//! clamp or square root with a zero slope at zero, and its `Jet` carries seven slopes along the
//! point function's arguments, where the kernel needs one slope along a change of 16 fields. The
//! corner terms (the Hessian entries of the removable singularities) are constants there: they
//! multiply a quantity of second order at a reference near `m = 0`.
//!
//! [`second_change`] is the same layer on second-order series in the parameter of the change
//! (`Taylor2`), the point function lifted through [`CollinearPoint::curve`] and
//! [`CollinearPoint::curve_hessian`] (its third and fourth derivatives along the curve). There the
//! corner terms carry their slopes, since a change much larger than the reference's `m` makes
//! `kappa` and `nu` first and second order: the Hessian entries are series, the derivatives of
//! `d` in `n, g, C` and the third derivatives `h_mu_mu_mu`, `h_beta_beta_beta` are the series'
//! slope along the direction (`Real::third`), and the norm of a vector that starts at zero is the
//! series of `t |v1 + t v2|` (a start below `ZERO_START` of the first-order change is taken as
//! zero: the square root's second coefficient would grow as `|v1|^2 / |v0|` where the exact
//! function, even in the vector, has none).
//!
//! # Conventions of the engine, mirrored
//!
//! The total density cutoff is [`WEIGHT_CUTOFF`] on the clamped sum `n_+ + n_-`: at or below it
//! the gradients are zero and so are the fluxes. A frame density is clamped at zero, and its
//! derivative is the indicator of the unclamped branch (zero below zero, one at zero). A value
//! within `DENSITY_NOISE` of `|n|` of zero, on either side, is the rounding of a nonnegative
//! quantity (a fully polarized state has no minority density; the collinear code has exactly zero
//! there and applies the slope of the functional at zero spin density, never clamping): it is set
//! to exactly zero and keeps its slopes and indicator one.

use super::grid_xc::GridReal;
use super::invalid;
use super::xc::{Scalar, Taylor2};
use crate::frame_clamp::Clamp;
use mandacaru_math::Real as _;
use mandacaru_math::Result;
use nalgebra::RealField;

/// The real types the reduction runs in: `f64`, and `f32` with its own thresholds
/// ([`GridReal::FLOOR`] and the others), the point function's second partials and the series
/// types of the second change.
pub trait PointReal: GridReal + Scalar {}
impl<T: GridReal + Scalar> PointReal for T {}

/// The engine's total-density cutoff ([`super::grid_xc::WEIGHT_CUTOFF`]): at or below it (on the
/// clamped sum `n_+ + n_-`) the gradients are zero.
pub const WEIGHT_CUTOFF: f64 = super::grid_xc::WEIGHT_CUTOFF;
/// `mu / n` or `omega~` below which `d` is a Gauss-rule estimate instead of the mixture quotient
/// (the quotient's fluxes carry `6e-16 / omega~` at least; the four-node rule errs by `min^8`).
pub const SERIES_BELOW: f64 = 3e-2;
/// `mu / n` or `omega~` below which the quantities that carry `1 / mu` or `1 / omega` come from
/// the point Hessian instead of a quotient of first partials (about the square root of the
/// round-off, where the quotient's error and the series' truncation meet).
pub const FLOOR: f64 = 2e-8;
/// The resolved `omega~` (the largest same-slot separation of `h`, `f3`, `f4`, `f5` over `mu~`)
/// below which `omega` is taken as small whatever the ratio `omega~` of the contractions says: the
/// mixture quotient then
/// carries `1e-16 / (mu~ NOISE_BELOW)` of relative error at best.
pub const NOISE_BELOW: f64 = 1e-5;
/// `mu / n` and `omega~` both below which `d` is the Hessian's mixed derivative (a value: its slope
/// is not carried, so the directional derivative errs by about this much).
pub const ORIGIN: f64 = 3e-8;
/// The Gauss-Legendre rule of the small regimes on `[-1, 1]`: `(node, weight / 2)`, so a sum over it
/// is the mean of the integrand over the interval. It is exact to degree `2 K - 1`.
pub(crate) const RULE: [(f64, f64); 4] = [
    (-0.861_136_311_594_052_6, 0.173_927_422_568_726_9),
    (-0.339_981_043_584_856_3, 0.326_072_577_431_273_1),
    (0.339_981_043_584_856_3, 0.326_072_577_431_273_1),
    (0.861_136_311_594_052_6, 0.173_927_422_568_726_9),
];

/// A collinear point function: the engine's spin-resolved energy density per volume of
/// `x = (n_up, n_dn, s_uu, s_ud, s_dd)` with its partials, and the Hessian for the kernel.
///
/// It must have the exact swap symmetry `f(n_up, n_dn, s_uu, s_ud, s_dd) = f(n_dn, n_up, s_dd,
/// s_ud, s_uu)` (the engine's semilocal functionals do, to round-off).
/// Value, first partials, and second partials along a 3-point curve.
pub type CurveHessian<T = f64> = ([T; 3], [[T; 3]; 5], [[[T; 3]; 5]; 5]);

pub trait CollinearPoint<T: GridReal = f64> {
    /// The value and the five partials.
    fn partials(&self, x: [T; 5]) -> Result<(T, [T; 5])>;
    /// The value, the five partials and the symmetric matrix of second partials.
    fn hessian(&self, x: [T; 5]) -> Result<(T, [T; 5], [[T; 5]; 5])>;
    /// The slope kink of the function inside a spin channel of density `n`, as the gradient
    /// contraction at which it sits and its first two derivatives in `n`, `[s*, ds*/dn, d2s*/dn2]`
    /// (the channel is above its kink for `s > s*`), `None` where the channel has none. The default
    /// is a smooth function. The small-argument rules of the layer integrate a function of the
    /// density or of the gradient along one interval, and split it at the kink: a Gauss rule is exact
    /// for a smooth integrand, and the slope kink of the hybrid's hole model (`t = 1`) inside the
    /// interval was the largest error of the band [`SERIES_BELOW`] away from the mixture. The
    /// derivatives carry the kink's position into the kernel and the second change.
    fn kink_gradient(&self, _n: T) -> Option<[T; 3]> {
        None
    }
    /// The value and the five partials along the curve `x(t)` whose argument `i` is the series
    /// `x[i][0] + x[i][1] t + x[i][2] t^2`: the series of the value and of every partial (the
    /// `t^2` coefficient of a partial carries the third derivative, for the second change).
    fn curve(&self, _x: [[T; 3]; 5]) -> Result<([T; 3], [[T; 3]; 5])> {
        Err(invalid("this point function has no third derivatives"))
    }
    /// The value, the partials and the second partials along the curve `x(t)` (series as in
    /// [`Self::curve`]); the `t` coefficient of a second partial is its derivative along the
    /// curve.
    fn curve_hessian(&self, _x: [[T; 3]; 5]) -> Result<CurveHessian<T>> {
        Err(invalid("this point function has no third derivatives"))
    }
}

/// The engine's semilocal functional (`lda`, `pbe`, `hse06`; the registry names that share a
/// semilocal part, such as `pbe+rvv10`, are resolved through the registry).
pub struct Semilocal {
    kind: crate::Semilocal,
    relativistic: bool,
}

impl Semilocal {
    /// The semilocal part of `functional`; `relativistic` is the engine's relativistic exchange.
    pub fn new(functional: &str, relativistic: bool) -> Result<Self> {
        let kind = super::functional(functional)?.semilocal;
        if !kind.noncollinear() {
            return Err(invalid(
                "the noncollinear gradient reduction is defined for lda, pbe and hse06",
            ));
        }
        if relativistic && !kind.relativistic_exchange() {
            crate::capability::check(
                crate::capability::Feature::RelativisticExchange,
                crate::capability::System::Any,
                crate::capability::Property::Options,
                kind.name(),
            )?;
        }
        Ok(Self { kind, relativistic })
    }
}

impl<T: GridReal> CollinearPoint<T> for Semilocal {
    fn partials(&self, x: [T; 5]) -> Result<(T, [T; 5])> {
        let (f, d) = T::point(
            self.kind,
            [x[0], x[1], x[2], x[3], x[4], T::ZERO, T::ZERO],
            self.relativistic,
        )?;
        Ok((f, [d[0], d[1], d[2], d[3], d[4]]))
    }
    fn hessian(&self, x: [T; 5]) -> Result<(T, [T; 5], [[T; 5]; 5])> {
        T::point_hessian(self.kind, x, self.relativistic)
    }
    /// The hybrid's hole model bends its reduced gradient at `t = 1` with a slope jump;
    /// LDA and PBE are smooth.
    fn kink_gradient(&self, n: T) -> Option<[T; 3]> {
        if self.kind != crate::Semilocal::Hse06 {
            return None;
        }
        T::hole_kink(n)
    }
    fn curve(&self, x: [[T; 3]; 5]) -> Result<([T; 3], [[T; 3]; 5])> {
        T::point_curve(self.kind, x, self.relativistic)
    }
    fn curve_hessian(&self, x: [[T; 3]; 5]) -> Result<CurveHessian<T>> {
        T::point_curve_hessian(self.kind, x, self.relativistic)
    }
}

/// A point function that remembers its last `partials` and its last `hessian` call. A point whose
/// spin gradient vanishes (`omega = 0`: an unpolarized point, or a gradient along the charge's) has
/// the same arguments in both branches, and the corner asks for the Hessian at them up to three
/// times; one evaluation serves them all. The result is the stored result of the same function at
/// the same arguments, so nothing changes in value, and the arguments are the plain values of the
/// point function, independent of the slopes the layer's arithmetic carries: the calls a
/// [`record`]ed tape holds are the calls [`directional_replayed`] makes.
struct Remember<'a, P, T> {
    point: &'a P,
    partials: std::cell::RefCell<Option<([T; 5], (T, [T; 5]))>>,
    hessian: std::cell::RefCell<Option<([T; 5], (T, [T; 5], [[T; 5]; 5]))>>,
}

impl<'a, P, T> Remember<'a, P, T> {
    fn new(point: &'a P) -> Self {
        Self {
            point,
            partials: std::cell::RefCell::new(None),
            hessian: std::cell::RefCell::new(None),
        }
    }
}

impl<T: GridReal, P: CollinearPoint<T>> CollinearPoint<T> for Remember<'_, P, T> {
    fn partials(&self, x: [T; 5]) -> Result<(T, [T; 5])> {
        if let Some((at, value)) = self.partials.borrow().as_ref() {
            if *at == x {
                return Ok(*value);
            }
        }
        let value = self.point.partials(x)?;
        *self.partials.borrow_mut() = Some((x, value));
        Ok(value)
    }
    fn hessian(&self, x: [T; 5]) -> Result<(T, [T; 5], [[T; 5]; 5])> {
        if let Some((at, value)) = self.hessian.borrow().as_ref() {
            if *at == x {
                return Ok(*value);
            }
        }
        let value = self.point.hessian(x)?;
        *self.hessian.borrow_mut() = Some((x, value));
        Ok(value)
    }
    fn kink_gradient(&self, n: T) -> Option<[T; 3]> {
        self.point.kink_gradient(n)
    }
    fn curve(&self, x: [[T; 3]; 5]) -> Result<([T; 3], [[T; 3]; 5])> {
        self.point.curve(x)
    }
    fn curve_hessian(&self, x: [[T; 3]; 5]) -> Result<CurveHessian<T>> {
        self.point.curve_hessian(x)
    }
}

/// The estimate of `d = (h_+ - h_-) / (2 mu omega)` the layer uses (see the module docs).
/// [`Regime::Auto`] is the one the layer chooses; the others force it at a point, for the gates
/// that compare two estimates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    Auto,
    Mixture,
    SmallMu,
    SmallOmega,
    Corner,
}

/// The 16 Pauli quantities at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fields<T = f64> {
    /// The charge density.
    pub n: T,
    /// The magnetization.
    pub m: [T; 3],
    /// `d_i n`.
    pub grad_n: [T; 3],
    /// `grad_m[i][a] = d_i m_a`.
    pub grad_m: [[T; 3]; 3],
}

impl<T: GridReal> Fields<T> {
    /// `(n, m_a, d_i n, d_i m_a)` in this order, the `i`-major flattening of `d_i m_a`.
    pub fn to_array(&self) -> [T; 16] {
        let mut out = [T::ZERO; 16];
        out[0] = self.n;
        out[1..4].copy_from_slice(&self.m);
        out[4..7].copy_from_slice(&self.grad_n);
        for i in 0..3 {
            out[7 + 3 * i..10 + 3 * i].copy_from_slice(&self.grad_m[i]);
        }
        out
    }
    pub fn from_array(a: [T; 16]) -> Self {
        Self {
            n: a[0],
            m: [a[1], a[2], a[3]],
            grad_n: [a[4], a[5], a[6]],
            grad_m: std::array::from_fn(|i| [a[7 + 3 * i], a[8 + 3 * i], a[9 + 3 * i]]),
        }
    }
}

/// The energy density per volume and its 16 partials: `n` and `m` are the potentials, `flux_n`
/// and `flux_m` the derivatives with respect to `d_i n` and `d_i m_a` (same layout as [`Fields`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Partials<T = f64> {
    pub energy: T,
    pub n: T,
    pub m: [T; 3],
    pub flux_n: [T; 3],
    pub flux_m: [[T; 3]; 3],
}

impl<T: GridReal> Partials<T> {
    /// The 16 partials in the order of [`Fields::to_array`] (the energy is not included).
    pub fn to_array(&self) -> [T; 16] {
        Fields {
            n: self.n,
            m: self.m,
            grad_n: self.flux_n,
            grad_m: self.flux_m,
        }
        .to_array()
    }
}

mod ad;
use ad::{lit, Dual, Real};

fn dot<S: Real>(a: [S; 3], b: [S; 3]) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a^T h b`.
fn bilinear<S: Real>(h: &[[S; 5]; 5], a: [S::Base; 5], b: [S::Base; 5]) -> S {
    let mut s = S::constant(0.);
    let zero = S::Base::ZERO;
    for i in 0..5 {
        for j in 0..5 {
            if a[i] != zero && b[j] != zero {
                s = s + h[i][j].scale_by(a[i] * b[j]);
            }
        }
    }
    s
}

/// The directions `d/dn`, `d/dmu`, `d/dg`, `d/dC`, `d/dbeta` in the five arguments of `f`
/// (`beta` moves `s_uu` and `s_dd` by `+-1/2`), the clamp indicators on the frame densities.
fn directions<T: GridReal>(ind: (T, T)) -> [[T; 5]; 5] {
    let (zero, half, quarter) = (T::ZERO, lit::<T>(0.5), lit::<T>(0.25));
    [
        [half * ind.0, half * ind.1, zero, zero, zero],
        [half * ind.0, -half * ind.1, zero, zero, zero],
        [zero, zero, quarter, quarter, quarter],
        [zero, zero, quarter, -quarter, quarter],
        [zero, zero, half, zero, -half],
    ]
}
const DN: usize = 0;
const DMU: usize = 1;
const DG: usize = 2;
const DC: usize = 3;
const DBETA: usize = 4;

struct Field<S> {
    n: S,
    m: [S; 3],
    gn: [S; 3],
    gm: [[S; 3]; 3],
}

/// The partials in the arithmetic `S`.
struct Out<S: Real> {
    energy: S::Base,
    n: S,
    m: [S; 3],
    flux_n: [S; 3],
    flux_m: [[S; 3]; 3],
}

/// The invariants of the fields and the arguments of the two branches.
struct Invariants<S: Real> {
    n: S,
    mu: S,
    np: S,
    nm: S,
    ind: (S::Base, S::Base),
    gn: [S; 3],
    gm: [[S; 3]; 3],
    g: S,
    c_tr: S,
    w: [S; 3],
    kappa: S,
    omega: S,
    half: S,
    /// The contractions of branch `+`: `s_uu`, `s_ud`, `s_dd` (branch `-` swaps the diagonal ones).
    suu: S,
    sud: S,
    sdd: S,
    /// Whether every gradient is zero (value and slopes): LDA, a point under the weight cutoff.
    plain: bool,
}

/// The frame densities `max((n +- mu) / 2, 0)` and the indicators of their unclamped branches.
/// A frame density within [`DENSITY_NOISE`] of `|n|` of zero, on either side, is the rounding of a
/// nonnegative quantity (zero minority density of a fully polarized state or at the node of a
/// minority orbital): its value is exactly zero and its slopes and indicator stay, as the
/// collinear code applies the slope at zero spin density (a positive rounding of `1e-16 n` would
/// move the plain-PBE minority potential by 1e-3 Ha, see `frame_clamp`).
fn frame<S: Real>(n: S, mu: S) -> (S, S, S::Base, S::Base) {
    let noise = S::Base::DENSITY_NOISE * n.re().mag();
    let (np, ip) = (n + mu).scale(0.5).clamp_density(noise);
    let (nm, im) = (n - mu).scale(0.5).clamp_density(noise);
    (np, nm, ip, im)
}

fn invariants<S: Real>(f: &Field<S>) -> Invariants<S> {
    let zero = S::constant(0.);
    let mu = S::norm3(f.m);
    let (np, nm, ip, im) = frame(f.n, mu);
    let weighted = np.re() + nm.re() > S::Base::WEIGHT_CUTOFF;
    let (gn, gm) = if weighted {
        (f.gn, f.gm)
    } else {
        ([zero; 3], [[zero; 3]; 3])
    };
    let g = dot(gn, gn);
    let mut c_tr = zero;
    for row in &gm {
        c_tr = c_tr + dot(*row, *row);
    }
    let w: [S; 3] = std::array::from_fn(|a| gn[0] * gm[0][a] + gn[1] * gm[1][a] + gn[2] * gm[2][a]);
    let kappa = dot(w, f.m);
    let omega = S::norm3(w);
    let half = (g + c_tr).scale(0.25);
    let gc = (g + c_tr).re();
    let (suu, sud, sdd) =
        if gc > S::Base::ZERO && lit::<S::Base>(2.) * omega.re() / gc >= S::Base::FLOOR {
            // The branch gradients as sums of squares of exact differences: `u, v = (grad n +- q) / 2`
            // with `q_i = w^ . d_i m` are the branch's own up and down gradients, and
            // `C_perp = sum |d_i m - w^ q_i|^2` is what the branch pair does not carry. Then
            // `s_uu = |u|^2 + C_perp / 4`, `s_dd = |v|^2 + C_perp / 4`, `s_ud = u.v - C_perp / 4` are
            // `(g + C) / 4 +- omega / 2` and `(g - C) / 4` without the cancellation of `g - C` and
            // `g + C - 2 omega` (a minority gradient far below the majority's keeps its relative
            // accuracy, which a huge partial of the point function needs).
            let what: [S; 3] = std::array::from_fn(|a| w[a] / omega);
            let q: [S; 3] = std::array::from_fn(|i| dot(what, gm[i]));
            let u: [S; 3] = std::array::from_fn(|i| (gn[i] + q[i]).scale(0.5));
            let v: [S; 3] = std::array::from_fn(|i| (gn[i] - q[i]).scale(0.5));
            let mut perp = zero;
            for i in 0..3 {
                let r: [S; 3] = std::array::from_fn(|a| gm[i][a] - what[a] * q[i]);
                perp = perp + dot(r, r);
            }
            let quarter = perp.scale(0.25);
            (
                dot(u, u) + quarter,
                dot(u, v) - quarter,
                dot(v, v) + quarter,
            )
        } else {
            (
                half + omega.scale(0.5),
                (g - c_tr).scale(0.25),
                half - omega.scale(0.5),
            )
        };
    let plain = gn.iter().all(|v| v.is_zero()) && gm.iter().flatten().all(|v| v.is_zero());
    Invariants {
        n: f.n,
        mu,
        np,
        nm,
        ind: (ip, im),
        gn,
        gm,
        g,
        c_tr,
        w,
        kappa,
        omega,
        half,
        suu,
        sud,
        sdd,
        plain,
    }
}

/// `mu / n` and `omega~ = 2 omega / (g + C)`.
fn ratios<S: Real>(inv: &Invariants<S>) -> (S::Base, S::Base) {
    let zero = S::Base::ZERO;
    let (n, mu) = (inv.n.re(), inv.mu.re());
    let gc = (inv.g + inv.c_tr).re();
    (
        if n > zero {
            mu / n
        } else if mu > zero {
            lit(f64::INFINITY)
        } else {
            zero
        },
        if gc > zero {
            lit::<S::Base>(2.) * inv.omega.re() / gc
        } else {
            zero
        },
    )
}

/// The relative separation of two numbers, `|a - b| / (|a| + |b|)`; `None` when both are zero.
/// A NaN or infinite number gives NaN, never `None`: a slot that failed must not read as a slot
/// that agrees (or as one that is absent), since the separation picks the regime.
fn relative_separation<T: GridReal>(a: T, b: T) -> Option<T> {
    if !(a.is_finite_value() && b.is_finite_value()) {
        return Some(lit(f64::NAN));
    }
    let scale = a.mag() + b.mag();
    (scale > T::ZERO).then(|| (a - b).mag() / scale)
}

/// Whether a number is NaN.
fn is_nan<T: GridReal>(x: T) -> bool {
    x.partial_cmp(&x).is_none()
}

/// The largest relative separation of the slot pairs, NaN if any slot is non-finite (`f64::max`
/// would drop it); `None` when every slot is zero on both sides.
fn largest_separation<T: GridReal>(slots: [(T, T); 4]) -> Option<T> {
    slots
        .into_iter()
        .filter_map(|(a, b)| relative_separation(a, b))
        .reduce(|x, y| {
            if is_nan(x) || is_nan(y) {
                lit(f64::NAN)
            } else {
                RealField::max(x, y)
            }
        })
}

/// The largest relative separation of the same slot of the two branches: the value `h` and the
/// partials `f3`, `f4`, `f5` (`bp.f3` against `bm.f3`, never against another slot); `None` when
/// every slot is zero on both, NaN when any slot is non-finite (NaN is below no threshold, so it
/// can never resolve a small `omega~`; `reduce` and `regime_of` refuse such a branch with an error
/// before the separation is read, [`finite_branch`]). The values alone are not enough: the gradient part of
/// the energy can be a share of `1e-8` of it while the partial of a polarized point's minority
/// channel is huge, so the energies agree where the partials differ by order one.
fn branch_separation<S: Real>(bp: &Branch<S>, bm: &Branch<S>) -> Option<S::Base> {
    largest_separation([
        (bp.h.re(), bm.h.re()),
        (bp.f3.re(), bm.f3.re()),
        (bp.f4.re(), bm.f4.re()),
        (bp.f5.re(), bm.f5.re()),
    ])
}

/// `omega~` as the branches resolve it: their [`branch_separation`] over `mu~` when that is below
/// [`NOISE_BELOW`] (the smaller of it and the ratio `om_t`), else `om_t`. A point with `mu~` below
/// [`FLOOR`], or whose branches are zero everywhere, keeps its ratio (its `d` multiplies `m`).
fn resolved_omega<S: Real>(
    mu_t: S::Base,
    om_t: S::Base,
    bp: &Branch<S>,
    bm: &Branch<S>,
) -> S::Base {
    let Some(separation) = branch_separation(bp, bm).filter(|_| mu_t >= S::Base::FLOOR) else {
        return om_t;
    };
    let resolved = separation / mu_t;
    if resolved < S::Base::NOISE_BELOW {
        RealField::min(om_t, resolved)
    } else {
        om_t
    }
}

fn select<T: GridReal>(mu_t: T, om_t: T) -> Regime {
    if RealField::max(mu_t, om_t) < T::ORIGIN {
        Regime::Corner
    } else if RealField::min(mu_t, om_t) >= T::SERIES_BELOW {
        Regime::Mixture
    } else if mu_t <= om_t {
        Regime::SmallMu
    } else {
        Regime::SmallOmega
    }
}

/// The root in `(-1, 1)` of a channel's kink indicator (positive above its kink), bisected to the
/// last bit where it changes sign between the interval's ends: the indicator is monotone along the
/// interval (the density of a channel grows, or its gradient, with the position), so there is one.
fn kink_root<T: GridReal>(indicator: &dyn Fn(T) -> Option<T>) -> Option<T> {
    let (zero, half) = (T::ZERO, lit::<T>(0.5));
    let (low, high) = (indicator(-T::ONE)?, indicator(T::ONE)?);
    if (low > zero) == (high > zero) {
        return None;
    }
    let (mut a, mut b) = (-T::ONE, T::ONE);
    for _ in 0..64 {
        let c = half * (a + b);
        match indicator(c) {
            Some(v) if (v > zero) == (low > zero) => a = c,
            _ => b = c,
        }
    }
    Some(half * (a + b))
}

/// The kinks the small-`mu` rule must be split at, as positions `tau` of `x = mu tau` in `(-1, 1)`
/// in increasing order, with their slopes: the channel with `sign` (+1 up, -1 down) has the density
/// `(n + sign mu tau) / 2` and the gradient contraction `s` (`s_uu` or `s_dd` of the branch), and
/// sits at its kink where `s = s*(n_sigma)`. The root is found on the values; its slopes (the
/// kernel) and series (the second change) follow from two Newton steps of that equation in the
/// layer's arithmetic, with the kink curve expanded to second order about the root, which
/// are exact to the order the arithmetic carries (a step doubles it).
fn mu_cuts<S: Real, P: CollinearPoint<S::Base>>(point: &P, inv: &Invariants<S>) -> Vec<S> {
    let (n, mu) = (inv.n.re(), inv.mu.re());
    let (zero, half) = (S::Base::ZERO, lit::<S::Base>(0.5));
    let mut cuts: Vec<S> = Vec::new();
    for (sign, s) in [(lit::<S::Base>(1.), inv.suu), (lit(-1.), inv.sdd)] {
        // The density the kink is looked up at, not a frame-density clamp: it only keeps the
        // argument of `kink_gradient` nonnegative where `n + sign mu tau` is a rounding below zero,
        // and no slope or indicator of the potential comes from it.
        let density = |tau: S::Base| RealField::max((n + sign * mu * tau) * half, zero);
        let indicator = |tau: S::Base| point.kink_gradient(density(tau)).map(|k| s.re() - k[0]);
        let Some(root) = kink_root(&indicator) else {
            continue;
        };
        let at = density(root);
        let Some([k0, k1, k2]) = point.kink_gradient(at) else {
            continue;
        };
        let mut tau = S::of_base(root);
        for _ in 0..2 {
            let delta = (inv.n + (inv.mu * tau).scale_by(sign)).scale(0.5) - S::of_base(at);
            let curve = S::of_base(k0) + delta.scale_by(k1) + (delta * delta).scale_by(half * k2);
            let slope = (S::of_base(k1) + delta.scale_by(k2)).scale_by(lit::<S::Base>(-0.5) * sign)
                * inv.mu;
            tau = tau - (s - curve) / slope;
        }
        cuts.push(tau);
    }
    cuts.sort_by(|a, b| a.re().total_order(b.re()));
    cuts
}

/// The kinks the small-`omega` rule must be split at (`y = omega tau / 2`, the branch gradients
/// `half +- y`), as in [`mu_cuts`]: the channel with `sign` has the density `n_sigma` (`n_+` or
/// `n_-`, fixed along the interval) and sits at its kink where `half + sign omega tau / 2 =
/// s*(n_sigma)`, which is linear in `tau`.
fn omega_cuts<S: Real, P: CollinearPoint<S::Base>>(point: &P, inv: &Invariants<S>) -> Vec<S> {
    if inv.omega.re() <= S::Base::ZERO {
        return Vec::new();
    }
    let mut cuts: Vec<S> = Vec::new();
    for (sign, n) in [(lit::<S::Base>(1.), inv.np), (lit(-1.), inv.nm)] {
        let Some([k0, k1, k2]) = point.kink_gradient(n.re()) else {
            continue;
        };
        let delta = n - S::of_base(n.re());
        let curve = S::of_base(k0)
            + delta.scale_by(k1)
            + (delta * delta).scale_by(lit::<S::Base>(0.5) * k2);
        let tau = ((curve - inv.half) / inv.omega).scale_by(lit::<S::Base>(2.) * sign);
        if tau.re().mag() < S::Base::ONE {
            cuts.push(tau);
        }
    }
    cuts.sort_by(|a, b| a.re().total_order(b.re()));
    cuts
}

/// The estimate [`reduce`] uses at a point.
pub fn regime_of<T: PointReal, P: CollinearPoint<T>>(
    point: &P,
    fields: &Fields<T>,
) -> Result<Regime> {
    let inv = invariants(&plain(fields));
    let bp = branch(point, [inv.np, inv.nm, inv.suu, inv.sud, inv.sdd], inv.ind)?;
    let bm = branch(point, [inv.np, inv.nm, inv.sdd, inv.sud, inv.suu], inv.ind)?;
    finite_branch("plus", &bp)?;
    finite_branch("minus", &bm)?;
    let (mu_t, om_t) = ratios(&inv);
    Ok(select(mu_t, resolved_omega(mu_t, om_t, &bp, &bm)))
}

/// One branch of the collinear function: its value, the derivatives with respect to
/// `n, mu, g, C, beta` (the clamp indicators applied) and the partials in the gradient
/// contractions.
struct Branch<S: Real> {
    h: S,
    n: S,
    mu: S,
    g: S,
    c: S,
    beta: S,
    f3: S,
    f4: S,
    f5: S,
}

fn branch<S: Real, P: CollinearPoint<S::Base>>(
    point: &P,
    args: [S; 5],
    ind: (S::Base, S::Base),
) -> Result<Branch<S>> {
    let (h, mut p) = S::lift(point, args)?;
    // At float32 the partial of a frame channel clamped to zero keeps its value (the potential of
    // the empty channel, which the SCF and the transverse kernel read) without its slopes. Those
    // slopes diverge with the polarization gap (LDA's `f''(zeta)` grows as `(1 - zeta)^(-2/3)`):
    // at a fully polarized H2+ the empty channel's second change is 3.3e4 at float32, and the
    // Pauli channels `(p_up +- p_dn) / 2` then hold the occupied channel's 0.46 only to the
    // float32 rounding of 1.65e4 (0.4619 against 0.4594 at float64). They contract with the empty
    // channel's density, zero there, and cancel in a gradient: dropped at float64 too, the
    // excited-state force of H2+ moves by 1.5e-8 of 0.565 Ha/Bohr, the gap's own regularization
    // (`molecular_float32_excited_forces`; float64 keeps them, unchanged).
    if <S::Base as mandacaru_math::Real>::TOLERANCE_UNIT > S::Base::ZERO {
        for c in 0..2 {
            if args[c].re() == S::Base::ZERO {
                p[c] = S::of_base(p[c].re());
            }
        }
    }
    Ok(Branch {
        h,
        n: (p[0].scale_by(ind.0) + p[1].scale_by(ind.1)).scale(0.5),
        mu: (p[0].scale_by(ind.0) - p[1].scale_by(ind.1)).scale(0.5),
        g: (p[2] + p[3] + p[4]).scale(0.25),
        c: (p[2] - p[3] + p[4]).scale(0.25),
        beta: (p[2] - p[4]).scale(0.5),
        f3: p[2],
        f4: p[3],
        f5: p[4],
    })
}

/// `d = (h_+ - h_-) / (2 mu omega)` in the regime `regime`.
fn removable<S: Real, P: CollinearPoint<S::Base>>(
    point: &P,
    regime: Regime,
    inv: &Invariants<S>,
    bp: &Branch<S>,
    bm: &Branch<S>,
) -> Result<S> {
    let (mu, omega) = (inv.mu, inv.omega);
    match regime {
        Regime::Mixture => {
            if (mu * omega).re() <= S::Base::ZERO {
                return Err(invalid(
                    "the mixture estimate of d needs |m| and |w| nonzero",
                ));
            }
            Ok((bp.h - bm.h).scale(0.5) / (mu * omega))
        }
        Regime::SmallMu => {
            if omega.re() <= S::Base::ZERO {
                return Err(invalid("the small-|m| estimate of d needs |w| nonzero"));
            }
            // `d = mean over [-mu, mu] of h_mu(x, +omega), over omega`; a function with a kink
            // inside a spin channel takes the rule on each piece between the kinks (`x = mu tau`,
            // the pieces of `tau` in [-1, 1])
            let mut sum = S::constant(0.);
            let cuts = mu_cuts(point, inv);
            if cuts.is_empty() {
                for (t, weight) in RULE {
                    let (t, weight) = (lit::<S::Base>(t), lit::<S::Base>(weight));
                    let x = mu.scale_by(t);
                    let (np, nm, ip, im) = frame(inv.n, x);
                    let node = branch(point, [np, nm, inv.suu, inv.sud, inv.sdd], (ip, im))?;
                    sum = sum + node.mu.scale_by(weight);
                }
                return Ok(sum / omega);
            }
            let mut start = S::constant(-1.);
            for end in cuts.into_iter().chain([S::constant(1.)]) {
                let (middle, half) = ((start + end).scale(0.5), (end - start).scale(0.5));
                for (t, weight) in RULE {
                    let (t, weight) = (lit::<S::Base>(t), lit::<S::Base>(weight));
                    let x = mu * (middle + half.scale_by(t));
                    let (np, nm, ip, im) = frame(inv.n, x);
                    let node = branch(point, [np, nm, inv.suu, inv.sud, inv.sdd], (ip, im))?;
                    sum = sum + (node.mu * half).scale_by(weight);
                }
                start = end;
            }
            Ok(sum / omega)
        }
        Regime::SmallOmega => {
            if mu.re() <= S::Base::ZERO {
                return Err(invalid("the small-|w| estimate of d needs |m| nonzero"));
            }
            // `d = mean over [-omega, omega] of h_beta(mu, y), over mu`; split at the kinks of the
            // spin channels alike (`y = omega tau / 2`, `tau` in [-1, 1])
            let mut sum = S::constant(0.);
            let cuts = omega_cuts(point, inv);
            if cuts.is_empty() {
                for (t, weight) in RULE {
                    let (t, weight) = (lit::<S::Base>(t), lit::<S::Base>(weight));
                    let y = omega.scale_by(t * lit::<S::Base>(0.5));
                    let args = [inv.np, inv.nm, inv.half + y, inv.sud, inv.half - y];
                    sum = sum + branch(point, args, inv.ind)?.beta.scale_by(weight);
                }
                return Ok(sum / mu);
            }
            let mut start = S::constant(-1.);
            for end in cuts.into_iter().chain([S::constant(1.)]) {
                let (middle, half) = ((start + end).scale(0.5), (end - start).scale(0.5));
                for (t, weight) in RULE {
                    let (t, weight) = (lit::<S::Base>(t), lit::<S::Base>(weight));
                    let y = (omega * (middle + half.scale_by(t))).scale(0.5);
                    let args = [inv.np, inv.nm, inv.half + y, inv.sud, inv.half - y];
                    sum = sum + (branch(point, args, inv.ind)?.beta * half).scale_by(weight);
                }
                start = end;
            }
            Ok(sum / mu)
        }
        Regime::Corner => {
            let (_, h) = S::hess(point, [inv.np, inv.nm, inv.suu, inv.sud, inv.sdd])?;
            let dirs = directions(inv.ind);
            Ok(bilinear(&h, dirs[DMU], dirs[DBETA]))
        }
        Regime::Auto => unreachable!("the regime is resolved before the estimate"),
    }
}

/// The partials where every gradient is zero (LDA, a point under the weight cutoff): the two
/// branches coincide and `w`, `kappa` and the fluxes vanish, so `f~ = h(n_+, n_-)` with one
/// evaluation. The value is the general path's.
fn gradient_free<S: Real, P: CollinearPoint<S::Base>>(
    point: &P,
    inv: &Invariants<S>,
    m: [S; 3],
) -> Result<Out<S>> {
    let zero = S::constant(0.);
    let args = [inv.np, inv.nm, zero, zero, zero];
    let b = branch(point, args, inv.ind)?;
    let lambda = if ratios(inv).0 < S::Base::FLOOR {
        let (_, h) = S::hess(point, args)?;
        let dirs = directions(inv.ind);
        bilinear(&h, dirs[DMU], dirs[DMU])
    } else {
        b.mu / inv.mu
    };
    Ok(Out {
        energy: b.h.re(),
        n: b.n,
        m: m.map(|a| lambda * a),
        flux_n: [zero; 3],
        flux_m: [[zero; 3]; 3],
    })
}

/// The two branches' value and partials of the point function and the outputs of the layer, which
/// must be finite: a NaN slot would otherwise take the ratio's regime in [`resolved_omega`] and
/// reach the energy and the potential as a number. Raises, naming the cause.
fn finite_branch<S: Real>(name: &str, b: &Branch<S>) -> Result<()> {
    let slots = [
        ("value", b.h),
        ("n", b.n),
        ("mu", b.mu),
        ("g", b.g),
        ("C", b.c),
        ("beta", b.beta),
        ("f3", b.f3),
        ("f4", b.f4),
        ("f5", b.f5),
    ];
    match slots.iter().find(|(_, v)| !v.re().is_finite_value()) {
        Some((slot, _)) => Err(invalid(format!(
            "nonfinite noncollinear GGA evaluation: the {name} branch of the point function has a \
             nonfinite {slot}"
        ))),
        None => Ok(()),
    }
}

fn finite_out<S: Real>(out: &Out<S>) -> Result<()> {
    let fluxes = out.flux_n.iter().chain(out.flux_m.iter().flatten());
    let outputs = std::iter::once(("energy", out.energy))
        .chain(std::iter::once(("density partial", out.n.re())))
        .chain(out.m.iter().map(|v| ("moment partial", v.re())))
        .chain(fluxes.map(|v| ("flux", v.re())));
    match outputs.into_iter().find(|(_, v)| !v.is_finite_value()) {
        Some((what, _)) => Err(invalid(format!(
            "nonfinite noncollinear GGA evaluation: the {what} is not finite"
        ))),
        None => Ok(()),
    }
}

/// The numbers a public entry point returns, which must be finite: [`finite_out`] reads the value of
/// each output of the layer only (`.re()`), so the slope of [`directional`], the series of
/// [`second_change`] and the closed-shell fast path of [`evaluate`] (which does not pass through
/// [`reduce`]) are checked here, on the [`Partials`] they return. Raises, naming the entry point and
/// the number.
fn finite_partials<T: GridReal>(entry: &str, p: &Partials<T>) -> Result<()> {
    let outputs = std::iter::once(("energy", p.energy))
        .chain(std::iter::once(("density partial", p.n)))
        .chain(p.m.iter().map(|&v| ("moment partial", v)))
        .chain(p.flux_n.iter().map(|&v| ("density flux", v)))
        .chain(p.flux_m.iter().flatten().map(|&v| ("moment flux", v)));
    match outputs.into_iter().find(|(_, v)| !v.is_finite_value()) {
        Some((what, _)) => Err(invalid(format!(
            "nonfinite noncollinear GGA evaluation: the {what} returned by {entry} is not finite"
        ))),
        None => Ok(()),
    }
}

fn reduce<S: Real, P: CollinearPoint<S::Base>>(
    point: &P,
    f: &Field<S>,
    force: Regime,
) -> Result<Out<S>> {
    let out = reduce_branches(point, f, force)?;
    finite_out(&out)?;
    Ok(out)
}

fn reduce_branches<S: Real, P: CollinearPoint<S::Base>>(
    point: &P,
    f: &Field<S>,
    force: Regime,
) -> Result<Out<S>> {
    let remembered = Remember::new(point);
    let point = &remembered;
    let zero = S::constant(0.);
    let one = S::constant(1.);
    let inv = invariants(f);
    if inv.plain && force == Regime::Auto {
        return gradient_free(point, &inv, f.m);
    }
    let (mu, omega, kappa) = (inv.mu, inv.omega, inv.kappa);
    let args_p = [inv.np, inv.nm, inv.suu, inv.sud, inv.sdd];
    let args_m = [inv.np, inv.nm, inv.sdd, inv.sud, inv.suu];
    let bp = branch(point, args_p, inv.ind)?;
    let bm = branch(point, args_m, inv.ind)?;
    finite_branch("plus", &bp)?;
    finite_branch("minus", &bm)?;

    let mu_omega = mu * omega;
    let c = if mu_omega.re() > S::Base::ZERO {
        (kappa / mu_omega).clamp_unit()
    } else {
        zero
    };
    let wp = (one + c).scale(0.5);
    let wm = (one - c).scale(0.5);
    let energy = wp.re() * bp.h.re() + wm.re() * bm.h.re();

    let (mu_t, om_ratio) = ratios(&inv);
    let om_t = resolved_omega(mu_t, om_ratio, &bp, &bm);
    let regime = if force == Regime::Auto {
        select(mu_t, om_t)
    } else {
        force
    };
    let d = removable(point, regime, &inv, &bp, &bm)?;
    let (mu_floor, om_floor) = (mu_t < S::Base::FLOOR, om_t < S::Base::FLOOR);
    let (gn, gm, m) = (inv.gn, inv.gm, f.m);
    let (w, dirs) = (inv.w, directions(inv.ind));
    let mut flux_n = [zero; 3];
    let mut flux_m = [[zero; 3]; 3];

    if !mu_floor && !om_floor {
        // The mixture form: the weights `p_b` keep a collinear state on one branch, so a large
        // engine partial of the other never meets a gradient it does not belong to.
        let pn = wp * bp.n + wm * bm.n;
        let km = wp * bp.mu + wm * bm.mu - c * omega * d;
        let ym: [S; 3] = std::array::from_fn(|a| (km / mu) * m[a] + d * w[a]);
        let what: [S; 3] = std::array::from_fn(|a| w[a] / omega);
        let mperp: [S; 3] = std::array::from_fn(|a| m[a] - c * mu * what[a]);
        let q: [S; 3] = std::array::from_fn(|i| dot(what, gm[i]));
        for i in 0..3 {
            let mut fl = zero;
            for (b, weight, br) in [(1., wp, &bp), (-1., wm, &bm)] {
                let u = (gn[i] + q[i].scale(b)).scale(0.5);
                let v = (gn[i] - q[i].scale(b)).scale(0.5);
                fl =
                    fl + weight * ((br.f3 + br.f4.scale(0.5)) * u + (br.f5 + br.f4.scale(0.5)) * v);
            }
            flux_n[i] = fl + d * dot(mperp, gm[i]);
            for a in 0..3 {
                let mut fm = zero;
                for (b, weight, br) in [(1., wp, &bp), (-1., wm, &bm)] {
                    let shift = (what[a] * gn[i]).scale(b);
                    let aa = (gm[i][a] + shift).scale(0.5);
                    let bb = (gm[i][a] - shift).scale(0.5);
                    fm = fm
                        + weight
                            * ((br.f3 - br.f4.scale(0.5)) * aa + (br.f5 - br.f4.scale(0.5)) * bb);
                }
                flux_m[i][a] = fm + d * mperp[a] * gn[i];
            }
        }
        return Ok(Out {
            energy,
            n: pn,
            m: ym,
            flux_n,
            flux_m,
        });
    }

    // The invariant form `f~ = a + kappa d`. The derivatives of `a` and `d` in `nu` and `W`
    // that carry `1 / mu` or `1 / omega` (`E` for `a`, `Dhat` for `d`) and the derivatives of `d`
    // in `n, g, C` come from the series of the point function around the small variable, with the
    // Hessian (values only: their own slopes multiply `kappa` or `m` and are below the floor).
    let second = if mu_floor || om_floor {
        Some((S::hess(point, args_p)?.1, S::hess(point, args_m)?.1))
    } else {
        None
    };
    let curvature = |x: usize| -> S {
        second.as_ref().map_or(zero, |(hp, hm)| {
            (bilinear(hp, dirs[x], dirs[x]) + bilinear(hm, dirs[x], dirs[x])).scale(0.5)
        })
    };
    let e_mu = if mu_floor {
        curvature(DMU)
    } else {
        (bp.mu + bm.mu).scale(0.5) / mu
    };
    let e_om = if om_floor {
        curvature(DBETA)
    } else {
        (bp.beta - bm.beta).scale(0.5) / omega
    };
    let mut dhat_mu = zero;
    let mut dhat_om = zero;
    // At float32 the second changes `kappa dhat` are formed with `kappa` divided first:
    // `(kappa / x) ((s' - s / x) / x)` and `(kappa / 3x) h'''`, where `kappa / x` is bounded by
    // the other invariant, while `x * x` and `h''' / 3x` overflow in the tail of a magnetic state
    // (at `n` 1e-9 to 1e-8 with `|m| / n` 1e-2, `omega` near 6e-19 gave `dhat_om = -inf`, a third
    // derivative of -8.5e33 over `3 mu = 4e-10`, and an infinite flux). Float64 keeps its
    // products, bit for bit.
    let wide = <S::Base as mandacaru_math::Real>::TOLERANCE_UNIT == S::Base::ZERO;
    let mut kd_mu: Option<S> = None;
    let mut kd_om: Option<S> = None;
    let mut dx = [zero; 3]; // d(d)/dn, d(d)/dg, d(d)/dC
    let wanted = [DN, DG, DC];
    let one_base = S::Base::ONE;
    if mu_floor && om_floor && inv.n.re() > S::Base::ZERO {
        // `d(0, 0) = h_mu_beta` at `n_up = n_dn = n / 2`: its derivatives multiply `kappa`, a
        // quantity of second order, so only the second change carries them.
        let half_n = lit::<S::Base>(0.5) * inv.n.re();
        let at = [half_n, half_n, inv.half.re(), inv.sud.re(), inv.half.re()];
        let both = directions((one_base, one_base));
        for (slot, &x) in dx.iter_mut().zip(&wanted) {
            *slot = S::third(point, at, both[x], both[DMU], both[DBETA])?;
        }
    } else if mu_floor && !om_floor && inv.n.re() > S::Base::ZERO {
        // `d(0, W) = h_mu(0, +omega) / omega`, at `n_up = n_dn = n / 2`
        let half_n = inv.n.scale(0.5);
        let (p, h) = S::hess(point, [half_n, half_n, inv.suu, inv.sud, inv.sdd])?;
        let both = directions((one_base, one_base));
        let (t, t_om) = (
            (p[0] - p[1]).scale(0.5),
            bilinear(&h, both[DMU], both[DBETA]),
        );
        let om = omega.fixed();
        if wide {
            dhat_om = (t_om - t / om) / (om * om);
        } else {
            kd_om = Some((kappa / om) * ((t_om - t / om) / om));
        }
        // `2 d_nu(0, W) = h_mu_mu_mu(0, omega) / 3 omega`; it multiplies `kappa m`, of second
        // order unless `m` itself changes by more than the floor.
        let at = [
            half_n.re(),
            half_n.re(),
            inv.suu.re(),
            inv.sud.re(),
            inv.sdd.re(),
        ];
        let h3 = S::third(point, at, both[DMU], both[DMU], both[DMU])?;
        let third = lit::<S::Base>(1.) / (lit::<S::Base>(3.) * omega.re());
        if wide {
            dhat_mu = h3.scale_by(third);
        } else {
            kd_mu = Some(kappa.scale_by(third) * h3);
        }
        for (slot, &x) in dx.iter_mut().zip(&wanted) {
            *slot = bilinear(&h, both[x], both[DMU]) / om;
        }
    } else if om_floor && !mu_floor {
        // `d(nu, 0) = h_beta(mu, 0) / mu`
        let (p, h) = S::hess(point, [inv.np, inv.nm, inv.half, inv.sud, inv.half])?;
        let (s, s_mu) = (
            (p[2] - p[4]).scale(0.5),
            bilinear(&h, dirs[DMU], dirs[DBETA]),
        );
        let mv = mu.fixed();
        if wide {
            dhat_mu = (s_mu - s / mv) / (mv * mv);
        } else {
            kd_mu = Some((kappa / mv) * ((s_mu - s / mv) / mv));
        }
        // `2 d_W(nu, 0) = h_beta_beta_beta(mu, 0) / 3 mu`, likewise
        let at = [
            inv.np.re(),
            inv.nm.re(),
            inv.half.re(),
            inv.sud.re(),
            inv.half.re(),
        ];
        let h3 = S::third(point, at, dirs[DBETA], dirs[DBETA], dirs[DBETA])?;
        let third = lit::<S::Base>(1.) / (lit::<S::Base>(3.) * mu.re());
        if wide {
            dhat_om = h3.scale_by(third);
        } else {
            kd_om = Some(kappa.scale_by(third) * h3);
        }
        for (slot, &x) in dx.iter_mut().zip(&wanted) {
            *slot = bilinear(&h, dirs[x], dirs[DBETA]) / mv;
        }
    }
    let kd = |p: S, q: S, k: usize| (p + q).scale(0.5) + kappa * dx[k];
    let pn = kd(bp.n, bm.n, 0);
    let fg = kd(bp.g, bm.g, 1);
    let fc = kd(bp.c, bm.c, 2);
    let lam_mu = e_mu + kd_mu.unwrap_or(kappa * dhat_mu);
    let lam_om = e_om + kd_om.unwrap_or(kappa * dhat_om);
    let ym: [S; 3] = std::array::from_fn(|a| lam_mu * m[a] + d * w[a]);
    let yw: [S; 3] = std::array::from_fn(|a| lam_om * w[a] + d * m[a]);
    for i in 0..3 {
        flux_n[i] = fg.scale(2.) * gn[i] + dot(yw, gm[i]);
        for a in 0..3 {
            flux_m[i][a] = fc.scale(2.) * gm[i][a] + yw[a] * gn[i];
        }
    }
    Ok(Out {
        energy,
        n: pn,
        m: ym,
        flux_n,
        flux_m,
    })
}

fn plain<T: GridReal>(fields: &Fields<T>) -> Field<T> {
    Field {
        n: fields.n,
        m: fields.m,
        gn: fields.grad_n,
        gm: fields.grad_m,
    }
}

fn check<T: GridReal>(fields: &Fields<T>) -> Result<()> {
    if fields.to_array().iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("the noncollinear fields must be finite"));
    }
    Ok(())
}

/// The energy density and its 16 partials at `fields` (the potentials and the fluxes).
pub fn evaluate<T: PointReal, P: CollinearPoint<T>>(
    point: &P,
    fields: &Fields<T>,
) -> Result<Partials<T>> {
    // Exact closed-shell fast path: `SpinorFields::new` scrubs `< 1e-11` round-off magnetization on
    // Kramers-unpolarized states, so `m == 0` and `grad_m == 0` needs one `partials` call and no
    // Hessian.
    let zero = T::ZERO;
    if fields.m == [zero; 3] && fields.grad_m == [[zero; 3]; 3] {
        check(fields)?;
        // Both frame densities are `n / 2`: the same rule as [`frame`] (the band is `|n|` times a
        // relative width, so it holds only an exact zero here).
        let half = lit::<T>(0.5);
        let raw = half * fields.n;
        let clamp = Clamp::of_density(raw, T::DENSITY_NOISE * fields.n.mag());
        let n_half = if clamp == Clamp::Open { raw } else { zero };
        let ind = lit::<T>(clamp.indicator());
        let weighted = n_half + n_half > T::WEIGHT_CUTOFF;
        let gn = if weighted { fields.grad_n } else { [zero; 3] };
        let g = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
        let s = lit::<T>(0.25) * g;
        let (energy, p) = point.partials([n_half, n_half, s, s, s])?;
        let slope = half * (p[2] + p[3] + p[4]);
        let partials = Partials {
            energy,
            n: half * (p[0] + p[1]) * ind,
            m: [zero; 3],
            flux_n: if weighted {
                [slope * gn[0], slope * gn[1], slope * gn[2]]
            } else {
                [zero; 3]
            },
            flux_m: [[zero; 3]; 3],
        };
        finite_partials("evaluate", &partials)?;
        return Ok(partials);
    }
    evaluate_with(point, fields, Regime::Auto)
}

/// [`evaluate`] with the estimate of `d` forced (for the gates that compare two estimates).
pub fn evaluate_with<T: PointReal, P: CollinearPoint<T>>(
    point: &P,
    fields: &Fields<T>,
    regime: Regime,
) -> Result<Partials<T>> {
    check(fields)?;
    let out = reduce(point, &plain(fields), regime)?;
    Ok(Partials {
        energy: out.energy,
        n: out.n,
        m: out.m,
        flux_n: out.flux_n,
        flux_m: out.flux_m,
    })
}

/// Half the second derivative of the partials along `change`: the `t^2` coefficient of the
/// partials at `fields + t change`, the third derivative of the energy density contracted twice
/// with `change` over two (the second change of the kernel). Its `energy` is not carried (zero).
/// The partials are evaluated on second-order series in `t`, the point function through
/// [`CollinearPoint::curve`] and [`CollinearPoint::curve_hessian`].
pub fn second_change<T: PointReal, P: CollinearPoint<T>>(
    point: &P,
    fields: &Fields<T>,
    change: &Fields<T>,
) -> Result<Partials<T>> {
    check(fields)?;
    check(change)?;
    let (f, c) = (fields.to_array(), change.to_array());
    let lifted: [Taylor2<T>; 16] = std::array::from_fn(|k| Taylor2::new([f[k], c[k], T::ZERO]));
    let field = Field {
        n: lifted[0],
        m: [lifted[1], lifted[2], lifted[3]],
        gn: [lifted[4], lifted[5], lifted[6]],
        gm: std::array::from_fn(|i| [lifted[7 + 3 * i], lifted[8 + 3 * i], lifted[9 + 3 * i]]),
    };
    let out = reduce(point, &field, Regime::Auto)?;
    let second = |s: Taylor2<T>| s.c[2];
    let partials = Partials {
        energy: T::ZERO,
        n: second(out.n),
        m: out.m.map(second),
        flux_n: out.flux_n.map(second),
        flux_m: out.flux_m.map(|r| r.map(second)),
    };
    finite_partials("second_change", &partials)?;
    Ok(partials)
}

/// The partials at `fields` and their derivative along `change` (a change of the 16 fields):
/// `(partials, d partials / dt)`, where the slope of the energy is `sum_k partial_k change_k`.
/// This is the kernel's action on `change`, the derivative of the potentials and fluxes by
/// construction.
pub fn directional<T: PointReal, P: CollinearPoint<T>>(
    point: &P,
    fields: &Fields<T>,
    change: &Fields<T>,
) -> Result<(Partials<T>, Partials<T>)> {
    check(fields)?;
    check(change)?;
    let (f, c) = (fields.to_array(), change.to_array());
    let lifted: [Dual<T>; 16] = std::array::from_fn(|k| Dual { v: f[k], t: c[k] });
    let field = Field {
        n: lifted[0],
        m: [lifted[1], lifted[2], lifted[3]],
        gn: [lifted[4], lifted[5], lifted[6]],
        gm: std::array::from_fn(|i| [lifted[7 + 3 * i], lifted[8 + 3 * i], lifted[9 + 3 * i]]),
    };
    let out = reduce(point, &field, Regime::Auto)?;
    let value = Partials {
        energy: out.energy,
        n: out.n.v,
        m: out.m.map(|d| d.v),
        flux_n: out.flux_n.map(|d| d.v),
        flux_m: out.flux_m.map(|r| r.map(|d| d.v)),
    };
    let slope = Partials {
        energy: value.to_array().iter().zip(&c).map(|(p, d)| *p * *d).sum(),
        n: out.n.t,
        m: out.m.map(|d| d.t),
        flux_n: out.flux_n.map(|d| d.t),
        flux_m: out.flux_m.map(|r| r.map(|d| d.t)),
    };
    finite_partials("directional (partials)", &value)?;
    finite_partials("directional (slope)", &slope)?;
    Ok((value, slope))
}

/// The numbers of one `hessian` call of the point function: its arguments, the value, the five
/// partials and the 25 second partials.
const CALL: usize = 36;

/// A point function that records every `hessian` call of [`directional`] at one reference.
struct Record<'a, P, T> {
    point: &'a P,
    tape: std::cell::RefCell<Vec<T>>,
}

impl<T: GridReal, P: CollinearPoint<T>> CollinearPoint<T> for Record<'_, P, T> {
    fn partials(&self, x: [T; 5]) -> Result<(T, [T; 5])> {
        self.point.partials(x)
    }
    fn kink_gradient(&self, n: T) -> Option<[T; 3]> {
        self.point.kink_gradient(n)
    }
    fn hessian(&self, x: [T; 5]) -> Result<(T, [T; 5], [[T; 5]; 5])> {
        let (f, p, h) = self.point.hessian(x)?;
        let mut tape = self.tape.borrow_mut();
        tape.extend_from_slice(&x);
        tape.push(f);
        tape.extend_from_slice(&p);
        h.iter().for_each(|row| tape.extend_from_slice(row));
        Ok((f, p, h))
    }
}

/// A point function that replays the `hessian` calls [`record`] took, in order.
struct Replay<'a, P, T> {
    point: &'a P,
    tape: &'a [T],
    next: std::cell::Cell<usize>,
}

impl<T: GridReal, P: CollinearPoint<T>> CollinearPoint<T> for Replay<'_, P, T> {
    fn partials(&self, x: [T; 5]) -> Result<(T, [T; 5])> {
        self.point.partials(x)
    }
    fn kink_gradient(&self, n: T) -> Option<[T; 3]> {
        self.point.kink_gradient(n)
    }
    fn hessian(&self, x: [T; 5]) -> Result<(T, [T; 5], [[T; 5]; 5])> {
        let at = self.next.get() * CALL;
        if let Some(call) = self.tape.get(at..at + CALL) {
            if call[..5] == x {
                self.next.set(self.next.get() + 1);
                let p = std::array::from_fn(|i| call[6 + i]);
                let h = std::array::from_fn(|i| std::array::from_fn(|j| call[11 + 5 * i + j]));
                return Ok((call[5], p, h));
            }
        }
        // a call the tape does not hold: computed, never wrong
        self.point.hessian(x)
    }
}

/// The `hessian` calls [`directional`] makes at the reference `fields`: they depend on the
/// reference alone, not on the change, so a kernel applied to many changes at one reference takes
/// them once ([`directional_replayed`]).
pub fn record<T: PointReal, P: CollinearPoint<T>>(point: &P, fields: &Fields<T>) -> Result<Vec<T>> {
    let recorder = Record {
        point,
        tape: std::cell::RefCell::new(vec![]),
    };
    directional(&recorder, fields, &Fields::from_array([T::ZERO; 16]))?;
    Ok(recorder.tape.into_inner())
}

/// [`directional`] with the point function's Hessians replayed from `tape` ([`record`] at the
/// same `fields`): the same numbers, with no evaluation of the point function's second partials.
pub fn directional_replayed<T: PointReal, P: CollinearPoint<T>>(
    point: &P,
    tape: &[T],
    fields: &Fields<T>,
    change: &Fields<T>,
) -> Result<(Partials<T>, Partials<T>)> {
    let replay = Replay {
        point,
        tape,
        next: std::cell::Cell::new(0),
    };
    directional(&replay, fields, change)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Counted<'a, P> {
        inner: &'a P,
        partials_calls: Cell<usize>,
        hessian_calls: Cell<usize>,
    }

    impl<P: CollinearPoint> CollinearPoint for Counted<'_, P> {
        fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
            self.partials_calls.set(self.partials_calls.get() + 1);
            self.inner.partials(x)
        }
        fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
            self.hessian_calls.set(self.hessian_calls.get() + 1);
            self.inner.hessian(x)
        }
        fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
            self.inner.kink_gradient(n)
        }
    }

    #[test]
    fn a_non_finite_slot_propagates_through_the_branch_separation() {
        let agree = [(1., 1.), (2., 2.), (3., 3.), (4., 4. * (1. + 1e-9))];
        let separation = largest_separation(agree).expect("nonzero slots");
        assert!(separation > 0. && separation < 1e-8);
        assert_eq!(largest_separation([(0., 0.); 4]), None);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for slot in 0..4 {
                let mut slots = agree;
                slots[slot].1 = bad;
                let separation = largest_separation(slots).expect("a failed slot is reported");
                assert!(separation.is_nan(), "slot {slot} = {bad}: {separation}");
            }
        }
        let mut both_zero_but_one_nan = [(0., 0.); 4];
        both_zero_but_one_nan[2] = (f64::NAN, 0.);
        assert!(largest_separation(both_zero_but_one_nan).unwrap().is_nan());
    }

    /// A point function whose value or one partial is replaced by `bad`.
    struct Poisoned<'a, P> {
        inner: &'a P,
        slot: Option<usize>,
        bad: f64,
    }

    impl<P: CollinearPoint> CollinearPoint for Poisoned<'_, P> {
        fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
            let (mut value, mut partials) = self.inner.partials(x)?;
            match self.slot {
                Some(slot) => partials[slot] = self.bad,
                None => value = self.bad,
            }
            Ok((value, partials))
        }
        fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
            self.inner.hessian(x)
        }
        fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
            self.inner.kink_gradient(n)
        }
    }

    #[test]
    fn a_non_finite_branch_slot_is_an_error_not_a_number() {
        let fields = Fields {
            n: 0.37,
            m: [0.05, -0.03, 0.1],
            grad_n: [0.14, -0.22, 0.09],
            grad_m: [[0.03, 0.01, -0.02], [0.02, 0.04, 0.01], [-0.01, 0.02, 0.05]],
        };
        let point = Semilocal::new("pbe", false).expect("valid semilocal functional");
        evaluate(&point, &fields).expect("the unpoisoned point evaluates");
        for bad in [f64::NAN, f64::INFINITY] {
            for slot in [None, Some(0), Some(1), Some(2), Some(3), Some(4)] {
                let poisoned = Poisoned {
                    inner: &point,
                    slot,
                    bad,
                };
                let message = evaluate(&poisoned, &fields)
                    .expect_err("a non-finite slot must not give a result")
                    .to_string();
                assert!(
                    message.contains("nonfinite noncollinear GGA evaluation"),
                    "slot {slot:?} = {bad}: {message}"
                );
            }
        }
    }

    fn closed_shell(n: f64) -> Fields {
        Fields {
            n,
            m: [0.; 3],
            grad_n: [0.14, -0.22, 0.09],
            grad_m: [[0.; 3]; 3],
        }
    }

    #[test]
    fn a_non_finite_closed_shell_partial_is_an_error_not_a_number() {
        let point = Semilocal::new("pbe", false).expect("valid semilocal functional");
        // the unpoisoned fast path returns a result at a weighted, an unweighted and an empty point
        for n in [0.37, 0.5 * WEIGHT_CUTOFF, 0.] {
            evaluate(&point, &closed_shell(n))
                .unwrap_or_else(|e| panic!("n = {n}: the healthy fast path refused: {e}"));
        }
        let fields = closed_shell(0.37);
        for bad in [f64::NAN, f64::INFINITY] {
            for slot in [None, Some(0), Some(1), Some(2), Some(3), Some(4)] {
                let poisoned = Poisoned {
                    inner: &point,
                    slot,
                    bad,
                };
                let message = evaluate(&poisoned, &fields)
                    .expect_err("a non-finite closed-shell partial must not give a result")
                    .to_string();
                assert!(
                    message.contains("returned by evaluate is not finite"),
                    "slot {slot:?} = {bad}: {message}"
                );
            }
        }
    }

    /// A point function whose derivative data are replaced by `bad` while its value and its first
    /// partials stay intact: every second partial (read by the slope of [`directional`]) and the
    /// `t` and `t^2` coefficients of the partials along a curve (read by [`second_change`]). The
    /// value of every output is then finite and only a slope or a series is not.
    struct PoisonedDerivatives<'a, P> {
        inner: &'a P,
        bad: f64,
    }

    impl<P: CollinearPoint> CollinearPoint for PoisonedDerivatives<'_, P> {
        fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
            self.inner.partials(x)
        }
        fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
            let (f, p, _) = self.inner.hessian(x)?;
            Ok((f, p, [[self.bad; 5]; 5]))
        }
        fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
            self.inner.kink_gradient(n)
        }
        fn curve(&self, x: [[f64; 3]; 5]) -> Result<([f64; 3], [[f64; 3]; 5])> {
            let (f, mut p) = self.inner.curve(x)?;
            for series in &mut p {
                series[1] = self.bad;
                series[2] = self.bad;
            }
            Ok((f, p))
        }
        fn curve_hessian(&self, x: [[f64; 3]; 5]) -> Result<CurveHessian> {
            self.inner.curve_hessian(x)
        }
    }

    #[test]
    fn a_non_finite_slope_or_series_is_an_error_not_a_number() {
        let fields = Fields {
            n: 0.37,
            m: [0.05, -0.03, 0.1],
            grad_n: [0.14, -0.22, 0.09],
            grad_m: [[0.03, 0.01, -0.02], [0.02, 0.04, 0.01], [-0.01, 0.02, 0.05]],
        };
        let change = Fields {
            n: 0.02,
            m: [0.01, -0.02, 0.015],
            grad_n: [0.01, 0.02, -0.01],
            grad_m: [[0.005; 3]; 3],
        };
        let point = Semilocal::new("pbe", false).expect("valid semilocal functional");
        directional(&point, &fields, &change).expect("the healthy slope is returned");
        second_change(&point, &fields, &change).expect("the healthy series is returned");
        for bad in [f64::NAN, f64::INFINITY] {
            let poisoned = PoisonedDerivatives { inner: &point, bad };
            // the value path reads no second partial at this point: only the slope is poisoned
            evaluate(&poisoned, &fields).expect("the values of the poisoned point are finite");
            let message = directional(&poisoned, &fields, &change)
                .expect_err("a non-finite slope must not give a result")
                .to_string();
            assert!(
                message.contains("returned by directional (slope) is not finite"),
                "{bad}: {message}"
            );
            let message = second_change(&poisoned, &fields, &change)
                .expect_err("a non-finite second change must not give a result")
                .to_string();
            assert!(
                message.contains("returned by second_change is not finite"),
                "{bad}: {message}"
            );
        }
    }

    #[test]
    fn closed_shell_fast_path_matches_general_corner_with_zero_hessian_calls() {
        for name in ["lda", "pbe", "hse06"] {
            let point = Semilocal::new(name, false).expect("valid semilocal functional");
            for fields in [
                Fields {
                    n: 0.37,
                    m: [0.; 3],
                    grad_n: [0.14, -0.22, 0.09],
                    grad_m: [[0.; 3]; 3],
                },
                Fields {
                    n: 0.5 * WEIGHT_CUTOFF,
                    m: [0.; 3],
                    grad_n: [0.14, -0.22, 0.09],
                    grad_m: [[0.; 3]; 3],
                },
            ] {
                let counted = Counted {
                    inner: &point,
                    partials_calls: Cell::new(0),
                    hessian_calls: Cell::new(0),
                };
                let fast = evaluate(&counted, &fields).expect("fast path");
                assert_eq!(counted.partials_calls.get(), 1, "{name}: one partials call");
                assert_eq!(counted.hessian_calls.get(), 0, "{name}: zero hessian calls");

                let mut tiny_m = fields;
                tiny_m.m = [1e-13 * fields.n.min(1.), 0., 0.];
                let corner = evaluate_with(&point, &tiny_m, Regime::Corner).expect("corner path");
                let exact_corner =
                    evaluate_with(&point, &fields, Regime::Corner).expect("exact corner path");

                assert!(
                    (fast.energy - exact_corner.energy).abs() < 1e-15,
                    "{name} exact energy: fast={} corner={}",
                    fast.energy,
                    exact_corner.energy
                );
                assert!(
                    (fast.energy - corner.energy).abs() < 1e-13,
                    "{name} energy: fast={} corner={}",
                    fast.energy,
                    corner.energy
                );
                let fast_arr = fast.to_array();
                let corner_arr = corner.to_array();
                let exact_arr = exact_corner.to_array();
                for (k, ((a, b), c)) in fast_arr.iter().zip(&corner_arr).zip(&exact_arr).enumerate()
                {
                    let scale = 1.0_f64.max(a.abs()).max(b.abs());
                    assert!(
                        (a - c).abs() < 1e-15 * scale,
                        "{name} exact partial[{k}]: fast={a} corner={c}"
                    );
                    assert!(
                        (a - b).abs() < 1e-13 * scale,
                        "{name} partial[{k}]: fast={a} corner={b}"
                    );
                }
            }
        }
    }

    /// A fully polarized state along z, `|m|` a few ulp off `n`: its minority frame density
    /// `(n - |m|) / 2` is exactly zero up to a rounding of either sign.
    fn polarized(name: &str, magnitude: f64) -> Partials {
        let point = Semilocal::new(name, false).expect("valid semilocal functional");
        let gn = [0.11, -0.07, 0.05];
        let fields = Fields {
            n: 0.3,
            m: [0., 0., magnitude],
            grad_n: gn,
            grad_m: std::array::from_fn(|i| [0., 0., gn[i]]),
        };
        evaluate(&point, &fields).expect("finite partials")
    }

    /// The potentials of a fully polarized state, `|m|` a few ulp of `n` off `n` on either side
    /// (a minority frame density that is a rounding above or below zero), are those of the
    /// collinear point function at exactly zero minority density: within round-off of zero the
    /// clamp sets the density to zero and keeps its slopes, as the collinear code does at zero spin
    /// density (a positive rounding would move the plain-PBE potential by 1e-3 Ha). A clearly
    /// positive frame density is untouched and a clearly negative one is cut off.
    #[test]
    fn the_potential_of_a_polarized_state_does_not_depend_on_the_sign_of_a_rounding() {
        let n = 0.3_f64;
        let ulp = |k: i64| f64::from_bits((n.to_bits() as i64 + k) as u64);
        for name in ["lda", "pbe"] {
            let point = Semilocal::new(name, false).expect("valid semilocal functional");
            let gn = [0.11, -0.07, 0.05];
            let (_, p) = point
                .partials([n, 0., dot(gn, gn), 0., 0.])
                .expect("finite partials");
            let (want_n, want_m) = (0.5 * (p[0] + p[1]), 0.5 * (p[0] - p[1]));
            let exact = polarized(name, n);
            // `|m|` is `k` ulp of `n` from `n`: the minority frame density is `-k / 2` ulp, so
            // `k = -4` and `k = 4` are the frame densities `+2` and `-2` ulp of `n`.
            for k in [-4, -3, -2, -1, 0, 1, 2, 3, 4] {
                let nearby = polarized(name, ulp(k));
                let gaps = [
                    nearby.n - want_n,
                    nearby.m[2] - want_m,
                    nearby.n - exact.n,
                    nearby.flux_m[1][2] - exact.flux_m[1][2],
                ];
                let worst = gaps.iter().fold(0f64, |a, g| a.max(g.abs()));
                assert!(
                    worst < 1e-8 * want_n.abs().max(1.),
                    "{name}, {k} ulp: {gaps:?}"
                );
            }
            // A minority density of `1e-6 n` is far above the band: it is left as it is, and the
            // potentials are those of the collinear point function there, not those at zero.
            let (_, q) = point
                .partials([n * (1. - 1e-6), n * 1e-6, dot(gn, gn), 0., 0.])
                .expect("finite partials");
            let open = polarized(name, n * (1. - 2e-6));
            let (open_n, open_m) = (0.5 * (q[0] + q[1]), 0.5 * (q[0] - q[1]));
            assert!(
                (open.n - open_n).abs() < 1e-8 * open_n.abs().max(1.)
                    && (open.m[2] - open_m).abs() < 1e-8 * open_m.abs().max(1.),
                "{name}: open v_n {} against {open_n}, v_mz {} against {open_m}",
                open.n,
                open.m[2]
            );
            assert!(
                (open.n - exact.n).abs() > 1e-4,
                "{name}: the potential of a density of 1e-6 n equals that at zero"
            );
            // `|m|` above `n` by `1e-3` of it: the minority density is negative by far more than
            // the band, so it is cut off with its slopes and the potentials step.
            let cut = polarized(name, n * (1. + 1e-3));
            assert!(
                (cut.n - exact.n).abs() > 1e-2 && (cut.m[2] - exact.m[2]).abs() > 1e-2,
                "{name}: v_n {} -> {}, v_mz {} -> {}",
                exact.n,
                cut.n,
                exact.m[2],
                cut.m[2]
            );
        }
    }

    /// The frame densities of the three arithmetics of the layer (`f64` for the potentials, [`Dual`]
    /// for the kernel, [`Taylor2`] for the second change) at `|m|` 1 to 4 ulp of `n` off `n`, on
    /// either side: the minority value is exactly zero, its slopes (the series coefficients) stay,
    /// and the indicator is one. A clearly negative one is cut with its slopes. An exact zero is the
    /// rounded branch and gives a zero value with an indicator of one (no NaN).
    #[test]
    fn a_rounded_frame_density_is_zero_with_its_slopes_in_every_arithmetic() {
        let n = 0.3_f64;
        let ulp = |k: i64| f64::from_bits((n.to_bits() as i64 + k) as u64);
        for k in -4..=4 {
            let mu = ulp(k);
            // `f64`
            let (np, nm, ip, im) = frame(n, mu);
            assert_eq!((nm, ip, im), (0., 1., 1.), "f64, {k} ulp");
            assert!((np - n).abs() < 1e-15, "f64, {k} ulp: {np}");
            // `Dual`: the minority density `(n - mu) / 2` has the slope `(0.7 - 0.2) / 2`.
            let (n_d, mu_d) = (Dual { v: n, t: 0.7 }, Dual { v: mu, t: 0.2 });
            let (np, nm, ip, im) = frame(n_d, mu_d);
            assert_eq!((nm.v, ip, im), (0., 1., 1.), "dual, {k} ulp");
            assert!((nm.t - 0.25).abs() < 1e-15, "dual, {k} ulp: {}", nm.t);
            assert!((np.t - 0.45).abs() < 1e-15, "dual, {k} ulp: {}", np.t);
            // `Taylor2`
            let n_t = Taylor2::new([n, 0.7, 0.1]);
            let mu_t = Taylor2::new([mu, 0.2, 0.06]);
            let (np, nm, ip, im) = frame(n_t, mu_t);
            assert_eq!((nm.c[0], ip, im), (0., 1., 1.), "taylor, {k} ulp");
            assert!(
                (nm.c[1] - 0.25).abs() < 1e-15,
                "taylor, {k} ulp: {:?}",
                nm.c
            );
            assert!(
                (nm.c[2] - 0.02).abs() < 1e-15,
                "taylor, {k} ulp: {:?}",
                nm.c
            );
            assert!((np.c[1] - 0.45).abs() < 1e-15 && (np.c[2] - 0.08).abs() < 1e-15);
        }
        // A clearly negative minority density (`|m|` above `n` by `1e-3` of it) is cut off.
        let mu = n * (1. + 1e-3);
        let (_, nm, _, im) = frame(Dual { v: n, t: 0.7 }, Dual { v: mu, t: 0.2 });
        assert_eq!((nm.v, nm.t, im), (0., 0., 0.));
        let (_, nm, _, im) = frame(Taylor2::new([n, 0.7, 0.1]), Taylor2::new([mu, 0.2, 0.06]));
        assert_eq!((nm.c, im), ([0.; 3], 0.));
        // An exact zero density (`n = |m| = 0`) is the rounded branch: zero value, indicator one.
        let (np, nm, ip, im) = frame(0., 0.);
        assert_eq!((np, nm, ip, im), (0., 0., 1., 1.));
        let (np, nm, ip, im) = frame(Dual::<f64> { v: 0., t: 0.7 }, Dual { v: 0., t: 0.2 });
        assert_eq!((np.v, nm.v, ip, im), (0., 0., 1., 1.));
        assert!(np.t.is_finite() && nm.t.is_finite());
    }

    /// At float32 the second change of a fully polarized LDA point leaves out the slopes of the
    /// empty channel's partial (`branch`), which diverge with the polarization gap: along a
    /// transverse change (a spin flip of a fully polarized density) the empty channel's
    /// combination `n - m_z` stays of the size of the occupied one's `n + m_z`, and the occupied
    /// one is float64's to the gap's own regularization (the two precisions' gaps differ).
    /// Measured at n = 0.3, 0.02, 1e-3: the empty channel 1.65, 1.78, 1.99 times the occupied
    /// one (1.0e4, 2.4e4, 6.0e4 times before), the occupied one 1.6e-3 to 8.4e-3 of float64's.
    #[test]
    fn float32_second_change_of_a_fully_polarized_point_leaves_out_the_empty_channel() {
        fn run<T: PointReal>(n: f64, flip: f64) -> (f64, f64)
        where
            Semilocal: CollinearPoint<T>,
        {
            let c = |v: f64| <T as mandacaru_math::Real>::constant(v);
            let point = Semilocal::new("lda", false).expect("valid semilocal functional");
            let zero = [c(0.); 3];
            let fields = Fields {
                n: c(n),
                m: [c(0.), c(0.), c(n)],
                grad_n: zero,
                grad_m: [zero; 3],
            };
            let change = Fields {
                n: c(0.),
                m: [c(flip), c(0.), c(0.)],
                grad_n: zero,
                grad_m: [zero; 3],
            };
            let second = second_change(&point, &fields, &change).expect("second change");
            let report = mandacaru_math::Real::report;
            (
                report(second.n + second.m[2]),
                report(second.n - second.m[2]),
            )
        }
        for n in [3e-1, 2e-2, 1e-3] {
            let ((wide, _), (narrow, empty)) = (run::<f64>(n, 0.4 * n), run::<f32>(n, 0.4 * n));
            assert!(
                (narrow - wide).abs() <= 2e-2 * wide.abs(),
                "n {n}: float32 {narrow:e} against float64 {wide:e}"
            );
            assert!(
                empty.abs() <= 4. * narrow.abs(),
                "n {n}: the empty channel's {empty:e}"
            );
        }
    }
}
