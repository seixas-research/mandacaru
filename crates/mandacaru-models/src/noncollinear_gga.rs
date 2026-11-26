//! The noncollinear gradient functional: the (b2) reduction layer (RD3.24, NC-1).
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
//!   for a smooth integrand and not across a kink (NC-3b: the canted H2 Fock of the hybrid missed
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
//! 7e-3 of its scale, RD3.24 NC-2c). The regime is therefore chosen by `omega~` **as the branch
//! values resolve it**, `|h_+ - h_-| / ((|h_+| + |h_-|) mu~)` (the relative separation of the
//! branches over `mu~`, which is `omega~` up to the share of the energy that depends on the gradient
//! contraction), whenever that falls below [`NOISE_BELOW`] (and `mu~` is above [`FLOOR`]): the point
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
//! derivative is the indicator of the unclamped branch (zero below zero, one at zero).

use super::invalid;
use super::xc::{
    curve_function, curve_hessian, hole_kink_gradient, point_hessian, point_partials, Taylor2,
};
use mandacaru_math::Result;
use std::ops::{Add, Div, Mul, Neg, Sub};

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
/// The resolved `omega~` (the branches' relative separation over `mu~`) below which `omega` is
/// taken as small whatever the ratio `omega~` of the contractions says: the mixture quotient then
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
pub trait CollinearPoint {
    /// The value and the five partials.
    fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])>;
    /// The value, the five partials and the symmetric matrix of second partials.
    fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])>;
    /// The slope kink of the function inside a spin channel of density `n`, as the gradient
    /// contraction at which it sits and its first two derivatives in `n`, `[s*, ds*/dn, d2s*/dn2]`
    /// (the channel is above its kink for `s > s*`), `None` where the channel has none. The default
    /// is a smooth function. The small-argument rules of the layer integrate a function of the
    /// density or of the gradient along one interval, and split it at the kink: a Gauss rule is exact
    /// for a smooth integrand, and the slope kink of the hybrid's hole model (`t = 1`) inside the
    /// interval was the largest error of the band [`SERIES_BELOW`] away from the mixture. The
    /// derivatives carry the kink's position into the kernel and the second change.
    fn kink_gradient(&self, _n: f64) -> Option<[f64; 3]> {
        None
    }
    /// The value and the five partials along the curve `x(t)` whose argument `i` is the series
    /// `x[i][0] + x[i][1] t + x[i][2] t^2`: the series of the value and of every partial (the
    /// `t^2` coefficient of a partial carries the third derivative, for the second change).
    fn curve(&self, _x: [[f64; 3]; 5]) -> Result<([f64; 3], [[f64; 3]; 5])> {
        Err(invalid("this point function has no third derivatives"))
    }
    /// The value, the partials and the second partials along the curve `x(t)` (series as in
    /// [`Self::curve`]); the `t` coefficient of a second partial is its derivative along the
    /// curve.
    #[allow(clippy::type_complexity)]
    fn curve_hessian(
        &self,
        _x: [[f64; 3]; 5],
    ) -> Result<([f64; 3], [[f64; 3]; 5], [[[f64; 3]; 5]; 5])> {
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

impl CollinearPoint for Semilocal {
    fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
        let (f, d) = point_partials(
            self.kind,
            [x[0], x[1], x[2], x[3], x[4], 0., 0.],
            self.relativistic,
        )?;
        Ok((f, [d[0], d[1], d[2], d[3], d[4]]))
    }
    fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
        point_hessian(self.kind, x, self.relativistic)
    }
    /// The hybrid's hole model bends its reduced gradient at `t = 1` with a slope jump (RD3.25);
    /// LDA and PBE are smooth.
    fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
        if self.kind != crate::Semilocal::Hse06 {
            return None;
        }
        hole_kink_gradient(n)
    }
    fn curve(&self, x: [[f64; 3]; 5]) -> Result<([f64; 3], [[f64; 3]; 5])> {
        let (f, p) = curve_function(self.kind, x.map(Taylor2::new), self.relativistic)?;
        Ok((f.c, p.map(|v| v.c)))
    }
    fn curve_hessian(
        &self,
        x: [[f64; 3]; 5],
    ) -> Result<([f64; 3], [[f64; 3]; 5], [[[f64; 3]; 5]; 5])> {
        let (f, p, h) = curve_hessian(self.kind, x.map(Taylor2::new), self.relativistic)?;
        Ok((f.c, p.map(|v| v.c), h.map(|row| row.map(|v| v.c))))
    }
}

/// A point function that remembers its last `partials` and its last `hessian` call. A point whose
/// spin gradient vanishes (`omega = 0`: an unpolarized point, or a gradient along the charge's) has
/// the same arguments in both branches, and the corner asks for the Hessian at them up to three
/// times; one evaluation serves them all. The result is the stored result of the same function at
/// the same arguments, so nothing changes in value, and the arguments are the plain values of the
/// point function, independent of the slopes the layer's arithmetic carries: the calls a
/// [`record`]ed tape holds are the calls [`directional_replayed`] makes.
struct Remember<'a, P> {
    point: &'a P,
    partials: std::cell::RefCell<Option<([f64; 5], (f64, [f64; 5]))>>,
    hessian: std::cell::RefCell<Option<([f64; 5], (f64, [f64; 5], [[f64; 5]; 5]))>>,
}

impl<'a, P> Remember<'a, P> {
    fn new(point: &'a P) -> Self {
        Self {
            point,
            partials: std::cell::RefCell::new(None),
            hessian: std::cell::RefCell::new(None),
        }
    }
}

impl<P: CollinearPoint> CollinearPoint for Remember<'_, P> {
    fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
        if let Some((at, value)) = self.partials.borrow().as_ref() {
            if *at == x {
                return Ok(*value);
            }
        }
        let value = self.point.partials(x)?;
        *self.partials.borrow_mut() = Some((x, value));
        Ok(value)
    }
    fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
        if let Some((at, value)) = self.hessian.borrow().as_ref() {
            if *at == x {
                return Ok(*value);
            }
        }
        let value = self.point.hessian(x)?;
        *self.hessian.borrow_mut() = Some((x, value));
        Ok(value)
    }
    fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
        self.point.kink_gradient(n)
    }
    fn curve(&self, x: [[f64; 3]; 5]) -> Result<([f64; 3], [[f64; 3]; 5])> {
        self.point.curve(x)
    }
    fn curve_hessian(
        &self,
        x: [[f64; 3]; 5],
    ) -> Result<([f64; 3], [[f64; 3]; 5], [[[f64; 3]; 5]; 5])> {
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
pub struct Fields {
    /// The charge density.
    pub n: f64,
    /// The magnetization.
    pub m: [f64; 3],
    /// `d_i n`.
    pub grad_n: [f64; 3],
    /// `grad_m[i][a] = d_i m_a`.
    pub grad_m: [[f64; 3]; 3],
}

impl Fields {
    /// `(n, m_a, d_i n, d_i m_a)` in this order, the `i`-major flattening of `d_i m_a`.
    pub fn to_array(&self) -> [f64; 16] {
        let mut out = [0.; 16];
        out[0] = self.n;
        out[1..4].copy_from_slice(&self.m);
        out[4..7].copy_from_slice(&self.grad_n);
        for i in 0..3 {
            out[7 + 3 * i..10 + 3 * i].copy_from_slice(&self.grad_m[i]);
        }
        out
    }
    pub fn from_array(a: [f64; 16]) -> Self {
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
pub struct Partials {
    pub energy: f64,
    pub n: f64,
    pub m: [f64; 3],
    pub flux_n: [f64; 3],
    pub flux_m: [[f64; 3]; 3],
}

impl Partials {
    /// The 16 partials in the order of [`Fields::to_array`] (the energy is not included).
    pub fn to_array(&self) -> [f64; 16] {
        Fields {
            n: self.n,
            m: self.m,
            grad_n: self.flux_n,
            grad_m: self.flux_m,
        }
        .to_array()
    }
}

/// The partials and the matrix of second partials of the point function, in some arithmetic.
type Second<S> = ([S; 5], [[S; 5]; 5]);

/// The arithmetic the layer is written in: `f64` for the partials, [`Dual`] for their
/// directional derivative (the kernel), [`Taylor2`] for their second derivative along a change
/// (the second change).
trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn constant(v: f64) -> Self;
    fn re(self) -> f64;
    fn scale(self, k: f64) -> Self;
    /// `|v|`, with a zero slope at a zero vector for [`Dual`] (an even function of its root has no
    /// slope there), and the series of `t |v1 + t v2|` for a [`Taylor2`] vector that starts at zero.
    fn norm3(v: [Self; 3]) -> Self;
    /// Whether the value and every slope are zero.
    fn is_zero(self) -> bool;
    /// The quantity as the corner terms of the first-order kernel see it: the value alone for
    /// [`Dual`] (those terms are constants), itself for `f64` and [`Taylor2`].
    fn fixed(self) -> Self;
    /// `max(x, 0)`; below zero the slope is zero too, the clamp's derivative.
    fn clamp_zero(self) -> Self;
    fn clamp_unit(self) -> Self;
    /// The point function and its five partials at `x`, in this arithmetic.
    fn lift<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])>;
    /// The partials and the second partials at `x`: values for `f64` and [`Dual`] (whose slopes
    /// they do not carry), series along the curve for [`Taylor2`].
    fn hess<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<Second<Self>>;
    /// `a^T (dH / d dir) b`, the derivative of the second partials at `x` along the direction
    /// `dir` of the five arguments: zero for `f64` and [`Dual`], whose corner terms it multiplies
    /// by a quantity of second order.
    fn third<P: CollinearPoint>(
        point: &P,
        x: [f64; 5],
        dir: [f64; 5],
        a: [f64; 5],
        b: [f64; 5],
    ) -> Result<Self>;
}

impl Real for f64 {
    fn constant(v: f64) -> Self {
        v
    }
    fn re(self) -> f64 {
        self
    }
    fn scale(self, k: f64) -> Self {
        self * k
    }
    fn norm3(v: [Self; 3]) -> Self {
        dot(v, v).sqrt()
    }
    fn is_zero(self) -> bool {
        self == 0.
    }
    fn fixed(self) -> Self {
        self
    }
    fn clamp_zero(self) -> Self {
        self.max(0.)
    }
    fn clamp_unit(self) -> Self {
        self.clamp(-1., 1.)
    }
    fn lift<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])> {
        point.partials(x)
    }
    fn hess<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<Second<Self>> {
        let (_, p, h) = point.hessian(x)?;
        Ok((p, h))
    }
    fn third<P: CollinearPoint>(
        _: &P,
        _: [f64; 5],
        _: [f64; 5],
        _: [f64; 5],
        _: [f64; 5],
    ) -> Result<Self> {
        Ok(0.)
    }
}

/// A value and its slope along one change of the fields.
#[derive(Clone, Copy, Debug)]
struct Dual {
    v: f64,
    t: f64,
}

impl Add for Dual {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            v: self.v + b.v,
            t: self.t + b.t,
        }
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            v: self.v - b.v,
            t: self.t - b.t,
        }
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            v: self.v * b.v,
            t: self.t * b.v + self.v * b.t,
        }
    }
}
impl Div for Dual {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let v = self.v / b.v;
        Self {
            v,
            t: (self.t - v * b.t) / b.v,
        }
    }
}
impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            t: -self.t,
        }
    }
}

impl Real for Dual {
    fn constant(v: f64) -> Self {
        Self { v, t: 0. }
    }
    fn re(self) -> f64 {
        self.v
    }
    fn scale(self, k: f64) -> Self {
        Self {
            v: self.v * k,
            t: self.t * k,
        }
    }
    fn norm3(v: [Self; 3]) -> Self {
        let s = dot(v, v);
        if s.v > 0. {
            let r = s.v.sqrt();
            Self {
                v: r,
                t: s.t / (2. * r),
            }
        } else {
            Self::constant(0.)
        }
    }
    fn is_zero(self) -> bool {
        self.v == 0. && self.t == 0.
    }
    fn fixed(self) -> Self {
        Self::constant(self.v)
    }
    fn clamp_zero(self) -> Self {
        if self.v < 0. {
            Self::constant(0.)
        } else {
            self
        }
    }
    fn clamp_unit(self) -> Self {
        if self.v > 1. {
            Self::constant(1.)
        } else if self.v < -1. {
            Self::constant(-1.)
        } else {
            self
        }
    }
    fn lift<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])> {
        let value: [f64; 5] = std::array::from_fn(|i| x[i].v);
        let (f, p, h) = point.hessian(value)?;
        Ok((
            Self {
                v: f,
                t: (0..5).map(|i| p[i] * x[i].t).sum(),
            },
            std::array::from_fn(|j| Self {
                v: p[j],
                t: (0..5).map(|i| h[j][i] * x[i].t).sum(),
            }),
        ))
    }
    fn hess<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<Second<Self>> {
        let (_, p, h) = point.hessian(std::array::from_fn(|i| x[i].v))?;
        Ok((p.map(Self::constant), h.map(|row| row.map(Self::constant))))
    }
    fn third<P: CollinearPoint>(
        _: &P,
        _: [f64; 5],
        _: [f64; 5],
        _: [f64; 5],
        _: [f64; 5],
    ) -> Result<Self> {
        Ok(Self::constant(0.))
    }
}

/// The size of a vector's start, relative to its first-order change, below which its norm along a
/// curve is the series of a vector that starts at zero (the corner's own tolerance, [`FLOOR`]).
const ZERO_START: f64 = FLOOR;

/// `sqrt` of a series with a positive constant term.
fn sqrt_series(a: Taylor2) -> Taylor2 {
    let [a0, a1, a2] = a.c;
    let r = a0.sqrt();
    let s1 = a1 / (2. * r);
    Taylor2::new([r, s1, (a2 - s1 * s1) / (2. * r)])
}

impl Real for Taylor2 {
    fn constant(v: f64) -> Self {
        Self::new([v, 0., 0.])
    }
    fn re(self) -> f64 {
        self.c[0]
    }
    fn scale(self, k: f64) -> Self {
        Self::new(self.c.map(|v| v * k))
    }
    fn norm3(v: [Self; 3]) -> Self {
        let s = dot(v, v);
        let (v0, v1, v2) = (v.map(|x| x.c[0]), v.map(|x| x.c[1]), v.map(|x| x.c[2]));
        let (start, first) = (dot(v0, v0).sqrt(), dot(v1, v1).sqrt());
        if s.c[0] > 0. && start > ZERO_START * first {
            return sqrt_series(s);
        }
        // A vector that starts at zero, `v = t v1 + t^2 v2`, has `|v| = t |v1 + t v2|` for `t > 0`
        // (the series of a quantity even in the vector, as every use of it is). A start below
        // `ZERO_START` of the first-order change is taken as zero: the square root's second
        // coefficient grows as `|v1|^2 / |v0|`, and the exact function (even in the vector) has no
        // such term.
        if first > 0. {
            Self::new([0., first, dot(v1, v2) / first])
        } else {
            Self::new([0., 0., dot(v2, v2).sqrt()])
        }
    }
    fn is_zero(self) -> bool {
        self.c == [0.; 3]
    }
    fn fixed(self) -> Self {
        self
    }
    fn clamp_zero(self) -> Self {
        if self.c[0] < 0. {
            Self::constant(0.)
        } else {
            self
        }
    }
    fn clamp_unit(self) -> Self {
        if self.c[0] > 1. {
            Self::constant(1.)
        } else if self.c[0] < -1. {
            Self::constant(-1.)
        } else {
            self
        }
    }
    fn lift<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])> {
        let (f, p) = point.curve(x.map(|v| v.c))?;
        Ok((Self::new(f), p.map(Self::new)))
    }
    fn hess<P: CollinearPoint>(point: &P, x: [Self; 5]) -> Result<Second<Self>> {
        let (_, p, h) = point.curve_hessian(x.map(|v| v.c))?;
        Ok((p.map(Self::new), h.map(|row| row.map(Self::new))))
    }
    fn third<P: CollinearPoint>(
        point: &P,
        x: [f64; 5],
        dir: [f64; 5],
        a: [f64; 5],
        b: [f64; 5],
    ) -> Result<Self> {
        let curve = std::array::from_fn(|i| [x[i], dir[i], 0.]);
        let (_, _, h) = point.curve_hessian(curve)?;
        let mut s = 0.;
        for i in 0..5 {
            for j in 0..5 {
                s += a[i] * h[i][j][1] * b[j];
            }
        }
        Ok(Self::constant(s))
    }
}

fn dot<S: Real>(a: [S; 3], b: [S; 3]) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a^T h b`.
fn bilinear<S: Real>(h: &[[S; 5]; 5], a: [f64; 5], b: [f64; 5]) -> S {
    let mut s = S::constant(0.);
    for i in 0..5 {
        for j in 0..5 {
            if a[i] != 0. && b[j] != 0. {
                s = s + h[i][j].scale(a[i] * b[j]);
            }
        }
    }
    s
}

/// The directions `d/dn`, `d/dmu`, `d/dg`, `d/dC`, `d/dbeta` in the five arguments of `f`
/// (`beta` moves `s_uu` and `s_dd` by `+-1/2`), the clamp indicators on the frame densities.
fn directions(ind: (f64, f64)) -> [[f64; 5]; 5] {
    [
        [0.5 * ind.0, 0.5 * ind.1, 0., 0., 0.],
        [0.5 * ind.0, -0.5 * ind.1, 0., 0., 0.],
        [0., 0., 0.25, 0.25, 0.25],
        [0., 0., 0.25, -0.25, 0.25],
        [0., 0., 0.5, 0., -0.5],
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
struct Out<S> {
    energy: f64,
    n: S,
    m: [S; 3],
    flux_n: [S; 3],
    flux_m: [[S; 3]; 3],
}

/// The invariants of the fields and the arguments of the two branches.
struct Invariants<S> {
    n: S,
    mu: S,
    np: S,
    nm: S,
    ind: (f64, f64),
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
fn frame<S: Real>(n: S, mu: S) -> (S, S, f64, f64) {
    let raw_p = (n + mu).scale(0.5);
    let raw_m = (n - mu).scale(0.5);
    (
        raw_p.clamp_zero(),
        raw_m.clamp_zero(),
        f64::from(raw_p.re() >= 0.),
        f64::from(raw_m.re() >= 0.),
    )
}

fn invariants<S: Real>(f: &Field<S>) -> Invariants<S> {
    let zero = S::constant(0.);
    let mu = S::norm3(f.m);
    let (np, nm, ip, im) = frame(f.n, mu);
    let weighted = np.re() + nm.re() > WEIGHT_CUTOFF;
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
    let (suu, sud, sdd) = if gc > 0. && 2. * omega.re() / gc >= FLOOR {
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
fn ratios<S: Real>(inv: &Invariants<S>) -> (f64, f64) {
    let (n, mu) = (inv.n.re(), inv.mu.re());
    let gc = (inv.g + inv.c_tr).re();
    (
        if n > 0. {
            mu / n
        } else if mu > 0. {
            f64::INFINITY
        } else {
            0.
        },
        if gc > 0. {
            2. * inv.omega.re() / gc
        } else {
            0.
        },
    )
}

/// `omega~` as the branch values `h_+` and `h_-` resolve it: their relative separation over `mu~`
/// when that is below [`NOISE_BELOW`] (the smaller of it and the ratio `om_t`), else `om_t`. A
/// point with `mu~` below [`FLOOR`] keeps its ratio (its `d` multiplies `m`).
fn resolved_omega(mu_t: f64, om_t: f64, h_plus: f64, h_minus: f64) -> f64 {
    let scale = h_plus.abs() + h_minus.abs();
    if mu_t < FLOOR || scale <= 0. {
        return om_t;
    }
    let resolved = (h_plus - h_minus).abs() / scale / mu_t;
    if resolved < NOISE_BELOW {
        om_t.min(resolved)
    } else {
        om_t
    }
}

fn select(mu_t: f64, om_t: f64) -> Regime {
    if mu_t.max(om_t) < ORIGIN {
        Regime::Corner
    } else if mu_t.min(om_t) >= SERIES_BELOW {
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
fn kink_root(indicator: &dyn Fn(f64) -> Option<f64>) -> Option<f64> {
    let (low, high) = (indicator(-1.)?, indicator(1.)?);
    if (low > 0.) == (high > 0.) {
        return None;
    }
    let (mut a, mut b) = (-1., 1.);
    for _ in 0..64 {
        let c = 0.5 * (a + b);
        match indicator(c) {
            Some(v) if (v > 0.) == (low > 0.) => a = c,
            _ => b = c,
        }
    }
    Some(0.5 * (a + b))
}

/// The kinks the small-`mu` rule must be split at, as positions `tau` of `x = mu tau` in `(-1, 1)`
/// in increasing order, with their slopes: the channel with `sign` (+1 up, -1 down) has the density
/// `(n + sign mu tau) / 2` and the gradient contraction `s` (`s_uu` or `s_dd` of the branch), and
/// sits at its kink where `s = s*(n_sigma)`. The root is found on the values; its slopes (the
/// kernel) and series (the second change) follow from two Newton steps of that equation in the
/// layer's arithmetic, with the kink curve expanded to second order about the root, which
/// are exact to the order the arithmetic carries (a step doubles it).
fn mu_cuts<S: Real, P: CollinearPoint>(point: &P, inv: &Invariants<S>) -> Vec<S> {
    let (n, mu) = (inv.n.re(), inv.mu.re());
    let mut cuts: Vec<S> = Vec::new();
    for (sign, s) in [(1., inv.suu), (-1., inv.sdd)] {
        let density = |tau: f64| ((n + sign * mu * tau) * 0.5).max(0.);
        let indicator = |tau: f64| point.kink_gradient(density(tau)).map(|k| s.re() - k[0]);
        let Some(root) = kink_root(&indicator) else {
            continue;
        };
        let at = density(root);
        let Some([k0, k1, k2]) = point.kink_gradient(at) else {
            continue;
        };
        let mut tau = S::constant(root);
        for _ in 0..2 {
            let delta = (inv.n + (inv.mu * tau).scale(sign)).scale(0.5) - S::constant(at);
            let curve = S::constant(k0) + delta.scale(k1) + (delta * delta).scale(0.5 * k2);
            let slope = (S::constant(k1) + delta.scale(k2)).scale(-0.5 * sign) * inv.mu;
            tau = tau - (s - curve) / slope;
        }
        cuts.push(tau);
    }
    cuts.sort_by(|a, b| a.re().total_cmp(&b.re()));
    cuts
}

/// The kinks the small-`omega` rule must be split at (`y = omega tau / 2`, the branch gradients
/// `half +- y`), as in [`mu_cuts`]: the channel with `sign` has the density `n_sigma` (`n_+` or
/// `n_-`, fixed along the interval) and sits at its kink where `half + sign omega tau / 2 =
/// s*(n_sigma)`, which is linear in `tau`.
fn omega_cuts<S: Real, P: CollinearPoint>(point: &P, inv: &Invariants<S>) -> Vec<S> {
    if inv.omega.re() <= 0. {
        return Vec::new();
    }
    let mut cuts: Vec<S> = Vec::new();
    for (sign, n) in [(1., inv.np), (-1., inv.nm)] {
        let Some([k0, k1, k2]) = point.kink_gradient(n.re()) else {
            continue;
        };
        let delta = n - S::constant(n.re());
        let curve = S::constant(k0) + delta.scale(k1) + (delta * delta).scale(0.5 * k2);
        let tau = ((curve - inv.half) / inv.omega).scale(2. * sign);
        if tau.re().abs() < 1. {
            cuts.push(tau);
        }
    }
    cuts.sort_by(|a, b| a.re().total_cmp(&b.re()));
    cuts
}

/// The estimate [`reduce`] uses at a point.
pub fn regime_of<P: CollinearPoint>(point: &P, fields: &Fields) -> Result<Regime> {
    let inv = invariants(&plain(fields));
    let bp = branch(point, [inv.np, inv.nm, inv.suu, inv.sud, inv.sdd], inv.ind)?;
    let bm = branch(point, [inv.np, inv.nm, inv.sdd, inv.sud, inv.suu], inv.ind)?;
    let (mu_t, om_t) = ratios(&inv);
    Ok(select(mu_t, resolved_omega(mu_t, om_t, bp.h, bm.h)))
}

/// One branch of the collinear function: its value, the derivatives with respect to
/// `n, mu, g, C, beta` (the clamp indicators applied) and the partials in the gradient
/// contractions.
struct Branch<S> {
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

fn branch<S: Real, P: CollinearPoint>(
    point: &P,
    args: [S; 5],
    ind: (f64, f64),
) -> Result<Branch<S>> {
    let (h, p) = S::lift(point, args)?;
    Ok(Branch {
        h,
        n: (p[0].scale(ind.0) + p[1].scale(ind.1)).scale(0.5),
        mu: (p[0].scale(ind.0) - p[1].scale(ind.1)).scale(0.5),
        g: (p[2] + p[3] + p[4]).scale(0.25),
        c: (p[2] - p[3] + p[4]).scale(0.25),
        beta: (p[2] - p[4]).scale(0.5),
        f3: p[2],
        f4: p[3],
        f5: p[4],
    })
}

/// `d = (h_+ - h_-) / (2 mu omega)` in the regime `regime`.
fn removable<S: Real, P: CollinearPoint>(
    point: &P,
    regime: Regime,
    inv: &Invariants<S>,
    bp: &Branch<S>,
    bm: &Branch<S>,
) -> Result<S> {
    let (mu, omega) = (inv.mu, inv.omega);
    match regime {
        Regime::Mixture => {
            if (mu * omega).re() <= 0. {
                return Err(invalid(
                    "the mixture estimate of d needs |m| and |w| nonzero",
                ));
            }
            Ok((bp.h - bm.h).scale(0.5) / (mu * omega))
        }
        Regime::SmallMu => {
            if omega.re() <= 0. {
                return Err(invalid("the small-|m| estimate of d needs |w| nonzero"));
            }
            // `d = mean over [-mu, mu] of h_mu(x, +omega), over omega`; a function with a kink
            // inside a spin channel takes the rule on each piece between the kinks (`x = mu tau`,
            // the pieces of `tau` in [-1, 1])
            let mut sum = S::constant(0.);
            let cuts = mu_cuts(point, inv);
            if cuts.is_empty() {
                for (t, weight) in RULE {
                    let x = mu.scale(t);
                    let (np, nm, ip, im) = frame(inv.n, x);
                    let node = branch(point, [np, nm, inv.suu, inv.sud, inv.sdd], (ip, im))?;
                    sum = sum + node.mu.scale(weight);
                }
                return Ok(sum / omega);
            }
            let mut start = S::constant(-1.);
            for end in cuts.into_iter().chain([S::constant(1.)]) {
                let (middle, half) = ((start + end).scale(0.5), (end - start).scale(0.5));
                for (t, weight) in RULE {
                    let x = mu * (middle + half.scale(t));
                    let (np, nm, ip, im) = frame(inv.n, x);
                    let node = branch(point, [np, nm, inv.suu, inv.sud, inv.sdd], (ip, im))?;
                    sum = sum + (node.mu * half).scale(weight);
                }
                start = end;
            }
            Ok(sum / omega)
        }
        Regime::SmallOmega => {
            if mu.re() <= 0. {
                return Err(invalid("the small-|w| estimate of d needs |m| nonzero"));
            }
            // `d = mean over [-omega, omega] of h_beta(mu, y), over mu`; split at the kinks of the
            // spin channels alike (`y = omega tau / 2`, `tau` in [-1, 1])
            let mut sum = S::constant(0.);
            let cuts = omega_cuts(point, inv);
            if cuts.is_empty() {
                for (t, weight) in RULE {
                    let y = omega.scale(t * 0.5);
                    let args = [inv.np, inv.nm, inv.half + y, inv.sud, inv.half - y];
                    sum = sum + branch(point, args, inv.ind)?.beta.scale(weight);
                }
                return Ok(sum / mu);
            }
            let mut start = S::constant(-1.);
            for end in cuts.into_iter().chain([S::constant(1.)]) {
                let (middle, half) = ((start + end).scale(0.5), (end - start).scale(0.5));
                for (t, weight) in RULE {
                    let y = (omega * (middle + half.scale(t))).scale(0.5);
                    let args = [inv.np, inv.nm, inv.half + y, inv.sud, inv.half - y];
                    sum = sum + (branch(point, args, inv.ind)?.beta * half).scale(weight);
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
fn gradient_free<S: Real, P: CollinearPoint>(
    point: &P,
    inv: &Invariants<S>,
    m: [S; 3],
) -> Result<Out<S>> {
    let zero = S::constant(0.);
    let args = [inv.np, inv.nm, zero, zero, zero];
    let b = branch(point, args, inv.ind)?;
    let lambda = if ratios(inv).0 < FLOOR {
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

fn reduce<S: Real, P: CollinearPoint>(point: &P, f: &Field<S>, force: Regime) -> Result<Out<S>> {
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

    let mu_omega = mu * omega;
    let c = if mu_omega.re() > 0. {
        (kappa / mu_omega).clamp_unit()
    } else {
        zero
    };
    let wp = (one + c).scale(0.5);
    let wm = (one - c).scale(0.5);
    let energy = wp.re() * bp.h.re() + wm.re() * bm.h.re();

    let (mu_t, om_ratio) = ratios(&inv);
    let om_t = resolved_omega(mu_t, om_ratio, bp.h.re(), bm.h.re());
    let regime = if force == Regime::Auto {
        select(mu_t, om_t)
    } else {
        force
    };
    let d = removable(point, regime, &inv, &bp, &bm)?;
    let (mu_floor, om_floor) = (mu_t < FLOOR, om_t < FLOOR);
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
    let mut dx = [zero; 3]; // d(d)/dn, d(d)/dg, d(d)/dC
    let wanted = [DN, DG, DC];
    if mu_floor && om_floor && inv.n.re() > 0. {
        // `d(0, 0) = h_mu_beta` at `n_up = n_dn = n / 2`: its derivatives multiply `kappa`, a
        // quantity of second order, so only the second change carries them.
        let half_n = 0.5 * inv.n.re();
        let at = [half_n, half_n, inv.half.re(), inv.sud.re(), inv.half.re()];
        let both = directions((1., 1.));
        for (slot, &x) in dx.iter_mut().zip(&wanted) {
            *slot = S::third(point, at, both[x], both[DMU], both[DBETA])?;
        }
    } else if mu_floor && !om_floor && inv.n.re() > 0. {
        // `d(0, W) = h_mu(0, +omega) / omega`, at `n_up = n_dn = n / 2`
        let half_n = inv.n.scale(0.5);
        let (p, h) = S::hess(point, [half_n, half_n, inv.suu, inv.sud, inv.sdd])?;
        let both = directions((1., 1.));
        let (t, t_om) = (
            (p[0] - p[1]).scale(0.5),
            bilinear(&h, both[DMU], both[DBETA]),
        );
        let om = omega.fixed();
        dhat_om = (t_om - t / om) / (om * om);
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
        dhat_mu = h3.scale(1. / (3. * omega.re()));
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
        dhat_mu = (s_mu - s / mv) / (mv * mv);
        // `2 d_W(nu, 0) = h_beta_beta_beta(mu, 0) / 3 mu`, likewise
        let at = [
            inv.np.re(),
            inv.nm.re(),
            inv.half.re(),
            inv.sud.re(),
            inv.half.re(),
        ];
        let h3 = S::third(point, at, dirs[DBETA], dirs[DBETA], dirs[DBETA])?;
        dhat_om = h3.scale(1. / (3. * mu.re()));
        for (slot, &x) in dx.iter_mut().zip(&wanted) {
            *slot = bilinear(&h, dirs[x], dirs[DBETA]) / mv;
        }
    }
    let kd = |p: S, q: S, k: usize| (p + q).scale(0.5) + kappa * dx[k];
    let pn = kd(bp.n, bm.n, 0);
    let fg = kd(bp.g, bm.g, 1);
    let fc = kd(bp.c, bm.c, 2);
    let lam_mu = e_mu + kappa * dhat_mu;
    let lam_om = e_om + kappa * dhat_om;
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

fn plain(fields: &Fields) -> Field<f64> {
    Field {
        n: fields.n,
        m: fields.m,
        gn: fields.grad_n,
        gm: fields.grad_m,
    }
}

fn check(fields: &Fields) -> Result<()> {
    if fields.to_array().iter().any(|v| !v.is_finite()) {
        return Err(invalid("the noncollinear fields must be finite"));
    }
    Ok(())
}

/// The energy density and its 16 partials at `fields` (the potentials and the fluxes).
pub fn evaluate<P: CollinearPoint>(point: &P, fields: &Fields) -> Result<Partials> {
    evaluate_with(point, fields, Regime::Auto)
}

/// [`evaluate`] with the estimate of `d` forced (for the gates that compare two estimates).
pub fn evaluate_with<P: CollinearPoint>(
    point: &P,
    fields: &Fields,
    regime: Regime,
) -> Result<Partials> {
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
pub fn second_change<P: CollinearPoint>(
    point: &P,
    fields: &Fields,
    change: &Fields,
) -> Result<Partials> {
    check(fields)?;
    check(change)?;
    let (f, c) = (fields.to_array(), change.to_array());
    let lifted: [Taylor2; 16] = std::array::from_fn(|k| Taylor2::new([f[k], c[k], 0.]));
    let field = Field {
        n: lifted[0],
        m: [lifted[1], lifted[2], lifted[3]],
        gn: [lifted[4], lifted[5], lifted[6]],
        gm: std::array::from_fn(|i| [lifted[7 + 3 * i], lifted[8 + 3 * i], lifted[9 + 3 * i]]),
    };
    let out = reduce(point, &field, Regime::Auto)?;
    let second = |s: Taylor2| s.c[2];
    Ok(Partials {
        energy: 0.,
        n: second(out.n),
        m: out.m.map(second),
        flux_n: out.flux_n.map(second),
        flux_m: out.flux_m.map(|r| r.map(second)),
    })
}

/// The partials at `fields` and their derivative along `change` (a change of the 16 fields):
/// `(partials, d partials / dt)`, where the slope of the energy is `sum_k partial_k change_k`.
/// This is the kernel's action on `change`, the derivative of the potentials and fluxes by
/// construction.
pub fn directional<P: CollinearPoint>(
    point: &P,
    fields: &Fields,
    change: &Fields,
) -> Result<(Partials, Partials)> {
    check(fields)?;
    check(change)?;
    let (f, c) = (fields.to_array(), change.to_array());
    let lifted: [Dual; 16] = std::array::from_fn(|k| Dual { v: f[k], t: c[k] });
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
        energy: value.to_array().iter().zip(&c).map(|(p, d)| p * d).sum(),
        n: out.n.t,
        m: out.m.map(|d| d.t),
        flux_n: out.flux_n.map(|d| d.t),
        flux_m: out.flux_m.map(|r| r.map(|d| d.t)),
    };
    Ok((value, slope))
}

/// The numbers of one `hessian` call of the point function: its arguments, the value, the five
/// partials and the 25 second partials.
const CALL: usize = 36;

/// A point function that records every `hessian` call of [`directional`] at one reference.
struct Record<'a, P> {
    point: &'a P,
    tape: std::cell::RefCell<Vec<f64>>,
}

impl<P: CollinearPoint> CollinearPoint for Record<'_, P> {
    fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
        self.point.partials(x)
    }
    fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
        self.point.kink_gradient(n)
    }
    fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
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
struct Replay<'a, P> {
    point: &'a P,
    tape: &'a [f64],
    next: std::cell::Cell<usize>,
}

impl<P: CollinearPoint> CollinearPoint for Replay<'_, P> {
    fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
        self.point.partials(x)
    }
    fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
        self.point.kink_gradient(n)
    }
    fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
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
pub fn record<P: CollinearPoint>(point: &P, fields: &Fields) -> Result<Vec<f64>> {
    let recorder = Record {
        point,
        tape: std::cell::RefCell::new(vec![]),
    };
    directional(&recorder, fields, &Fields::from_array([0.; 16]))?;
    Ok(recorder.tape.into_inner())
}

/// [`directional`] with the point function's Hessians replayed from `tape` ([`record`] at the
/// same `fields`): the same numbers, with no evaluation of the point function's second partials.
pub fn directional_replayed<P: CollinearPoint>(
    point: &P,
    tape: &[f64],
    fields: &Fields,
    change: &Fields,
) -> Result<(Partials, Partials)> {
    let replay = Replay {
        point,
        tape,
        next: std::cell::Cell::new(0),
    };
    directional(&replay, fields, change)
}
