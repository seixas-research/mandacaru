//! Spin-resolved local, gradient, meta-GGA and screened exchange kernels.
//! Forward derivatives of the energy expression and
//! skew-adjoint grid differences make the potential a derivative by construction.
use super::grid_xc::{self, Stencil};
use super::{invalid, Semilocal};
use mandacaru_math::SpatialGrid;
use mandacaru_math::{product, Buffer, Context, Result};
use std::{
    f64::consts::PI,
    ops::{Add, Div, Mul, Neg, Sub},
};

/// The arithmetic a [`Jet`] carries its value and slopes in: `f64` for the potential, and a
/// `Jet<f64>` itself for the second derivatives of the kernel (forward over forward), so the
/// functionals below are written once for both.
pub(crate) trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn constant(v: f64) -> Self;
    /// The plain value, for branches and floors.
    fn re(self) -> f64;
    fn powf(self, p: f64) -> Self;
    fn ln(self) -> Self;
    fn ln_1p(self) -> Self;
    fn exp_m1(self) -> Self;
    fn exp(self) -> Self;
    fn recip(self) -> Self;
    fn sqrt(self) -> Self;
    fn asinh(self) -> Self;
    fn erfc(self) -> Self;
    fn tanh(self) -> Self;
    /// `exp(x^2) erfc(x)`.
    fn erfcx(self) -> Self;
}
impl Scalar for f64 {
    fn constant(v: f64) -> Self {
        v
    }
    fn re(self) -> f64 {
        self
    }
    fn powf(self, p: f64) -> Self {
        f64::powf(self, p)
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
    fn ln_1p(self) -> Self {
        f64::ln_1p(self)
    }
    fn exp_m1(self) -> Self {
        f64::exp_m1(self)
    }
    fn exp(self) -> Self {
        f64::exp(self)
    }
    fn recip(self) -> Self {
        f64::recip(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn asinh(self) -> Self {
        f64::asinh(self)
    }
    fn erfc(self) -> Self {
        libm::erfc(self)
    }
    fn tanh(self) -> Self {
        f64::tanh(self)
    }
    fn erfcx(self) -> Self {
        (self * self).exp() * libm::erfc(self)
    }
}
impl<S: Scalar> Scalar for Jet<S> {
    fn constant(v: f64) -> Self {
        Self::c(v)
    }
    fn re(self) -> f64 {
        self.v.re()
    }
    fn powf(self, p: f64) -> Self {
        self.pow(p)
    }
    fn ln(self) -> Self {
        Jet::ln(self)
    }
    fn ln_1p(self) -> Self {
        self.ln1p()
    }
    fn exp_m1(self) -> Self {
        self.expm1()
    }
    fn exp(self) -> Self {
        Jet::exp(self)
    }
    fn recip(self) -> Self {
        Self::c(1.) / self
    }
    fn sqrt(self) -> Self {
        self.pow(0.5)
    }
    fn asinh(self) -> Self {
        self.unary(
            self.v.asinh(),
            (S::constant(1.) + self.v * self.v).sqrt().recip(),
        )
    }
    fn erfc(self) -> Self {
        Jet::erfc(self)
    }
    fn tanh(self) -> Self {
        Jet::tanh(self)
    }
    fn erfcx(self) -> Self {
        let value = self.v.erfcx();
        self.unary(
            value,
            S::constant(2.) * self.v * value - S::constant(2. / PI.sqrt()),
        )
    }
}

/// A value along a curve `x(t)` to second order: `c[0] + c[1] t + c[2] t^2`. Evaluating a
/// functional's [`Jet`] on it gives its partials along the curve, so the `t^2` coefficient of the
/// potential at `n + t dn` is half the third derivative of the energy contracted twice with `dn`
/// (the excited-state gradient's third-order term), from the same expression as the potential.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taylor2 {
    pub(crate) c: [f64; 3],
}
impl Taylor2 {
    pub(crate) fn new(c: [f64; 3]) -> Self {
        Self { c }
    }
    /// `g(a(t))` from `g`, `g'` and `g''` at `a(0)`. A coefficient of `a` that is zero takes
    /// no part, whatever the derivative it multiplies, as in a nested forward derivative: `t^p`
    /// at `t = 0` along a curve that does not move has no change, not `0 * inf`.
    fn unary(self, g0: f64, g1: f64, g2: f64) -> Self {
        let [_, a1, a2] = self.c;
        let times = |g: f64, a: f64| if a == 0. { 0. } else { g * a };
        Self {
            c: [g0, times(g1, a1), times(g1, a2) + times(0.5 * g2 * a1, a1)],
        }
    }
}
impl Add for Taylor2 {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] + b.c[i]),
        }
    }
}
impl Sub for Taylor2 {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] - b.c[i]),
        }
    }
}
impl Neg for Taylor2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            c: self.c.map(|v| -v),
        }
    }
}
impl Mul for Taylor2 {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let (a, b) = (self.c, b.c);
        Self {
            c: [
                a[0] * b[0],
                a[0] * b[1] + a[1] * b[0],
                a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
            ],
        }
    }
}
impl Div for Taylor2 {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let (a, b) = (self.c, b.c);
        let q0 = a[0] / b[0];
        let q1 = (a[1] - q0 * b[1]) / b[0];
        let q2 = (a[2] - q0 * b[2] - q1 * b[1]) / b[0];
        Self { c: [q0, q1, q2] }
    }
}
impl Scalar for Taylor2 {
    fn constant(v: f64) -> Self {
        Self { c: [v, 0., 0.] }
    }
    fn re(self) -> f64 {
        self.c[0]
    }
    fn powf(self, p: f64) -> Self {
        let a = self.c[0];
        self.unary(a.powf(p), p * a.powf(p - 1.), p * (p - 1.) * a.powf(p - 2.))
    }
    fn ln(self) -> Self {
        let a = self.c[0];
        self.unary(a.ln(), 1. / a, -1. / (a * a))
    }
    fn ln_1p(self) -> Self {
        let a = self.c[0];
        let b = 1. + a;
        self.unary(a.ln_1p(), 1. / b, -1. / (b * b))
    }
    fn exp_m1(self) -> Self {
        let a = self.c[0];
        let e = a.exp();
        self.unary(a.exp_m1(), e, e)
    }
    fn exp(self) -> Self {
        let e = self.c[0].exp();
        self.unary(e, e, e)
    }
    fn recip(self) -> Self {
        let a = self.c[0];
        self.unary(1. / a, -1. / (a * a), 2. / (a * a * a))
    }
    fn sqrt(self) -> Self {
        let a = self.c[0];
        let r = a.sqrt();
        self.unary(r, 0.5 / r, -0.25 / (r * a))
    }
    fn asinh(self) -> Self {
        let a = self.c[0];
        let q = 1. + a * a;
        self.unary(a.asinh(), 1. / q.sqrt(), -a / (q * q.sqrt()))
    }
    fn erfc(self) -> Self {
        let a = self.c[0];
        let g = (-a * a).exp() * 2. / PI.sqrt();
        self.unary(libm::erfc(a), -g, 2. * a * g)
    }
    fn tanh(self) -> Self {
        let t = self.c[0].tanh();
        let d = 1. - t * t;
        self.unary(t, d, -2. * t * d)
    }
    fn erfcx(self) -> Self {
        let a = self.c[0];
        let e = Scalar::erfcx(a);
        let first = 2. * a * e - 2. / PI.sqrt();
        self.unary(e, first, 2. * e + 2. * a * first)
    }
}

/// A value and its first derivatives along the seven XC variables
/// `(n_up, n_dn, s_uu, s_ud, s_dd, tau_up, tau_dn)`.
#[derive(Clone, Copy)]
pub(crate) struct Jet<S = f64> {
    v: S,
    d: [S; 7],
}
impl<S: Scalar> Jet<S> {
    fn c(v: f64) -> Self {
        Self {
            v: S::constant(v),
            d: [S::constant(0.); 7],
        }
    }
    fn variable(v: S, axis: usize) -> Self {
        let mut out = Self {
            v,
            d: [S::constant(0.); 7],
        };
        out.d[axis] = S::constant(1.);
        out
    }
    fn re(self) -> f64 {
        self.v.re()
    }
    fn unary(self, v: S, derivative: S) -> Self {
        Self {
            v,
            d: self.d.map(|d| d * derivative),
        }
    }
    fn pow(self, p: f64) -> Self {
        self.unary(self.v.powf(p), S::constant(p) * self.v.powf(p - 1.))
    }
    fn ln(self) -> Self {
        self.unary(self.v.ln(), self.v.recip())
    }
    fn ln1p(self) -> Self {
        self.unary(self.v.ln_1p(), (S::constant(1.) + self.v).recip())
    }
    fn expm1(self) -> Self {
        self.unary(self.v.exp_m1(), self.v.exp())
    }
    fn exp(self) -> Self {
        self.unary(self.v.exp(), self.v.exp())
    }
    fn erfc(self) -> Self {
        self.unary(
            self.v.erfc(),
            S::constant(-2. / PI.sqrt()) * (-self.v * self.v).exp(),
        )
    }
    fn tanh(self) -> Self {
        let v = self.v.tanh();
        self.unary(v, S::constant(1.) - v * v)
    }
}

impl<S: Scalar> Add for Jet<S> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            v: self.v + b.v,
            d: std::array::from_fn(|i| self.d[i] + b.d[i]),
        }
    }
}
impl<S: Scalar> Neg for Jet<S> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(-self.v, S::constant(-1.))
    }
}
impl<S: Scalar> Sub for Jet<S> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + -b
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl<S: Scalar> Mul for Jet<S> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            v: self.v * b.v,
            d: std::array::from_fn(|i| self.d[i] * b.v + self.v * b.d[i]),
        }
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl<S: Scalar> Div for Jet<S> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let v = self.v / b.v;
        Self {
            v,
            d: std::array::from_fn(|i| (self.d[i] - v * b.d[i]) / b.v),
        }
    }
}
macro_rules! scalar_ops {($trait:ident,$method:ident,$op:tt) => {
    impl<S: Scalar> $trait<f64> for Jet<S> {type Output=Self;fn $method(self,b:f64)->Self {self $op Self::c(b)}}
    impl<S: Scalar> $trait<Jet<S>> for f64 {type Output=Jet<S>;fn $method(self,b:Jet<S>)->Jet<S> {Jet::c(self) $op b}}
};}
scalar_ops!(Add,add,+);
scalar_ops!(Sub,sub,-);
scalar_ops!(Mul,mul,*);
scalar_ops!(Div,div,/);

/// The LDA or PBE point function of `name`: the two functionals of the atomic and radial
/// solvers.
pub fn lda_or_pbe(name: &str) -> Result<Semilocal> {
    match Semilocal::parse(name) {
        Some(kind @ (Semilocal::Lda | Semilocal::Pbe)) => Ok(kind),
        _ => Err(invalid("expected canonical XC name lda or pbe")),
    }
}
/// `kind` where it is LDA or PBE (the five-variable collinear functions).
fn collinear(kind: Semilocal) -> Result<Semilocal> {
    match kind {
        Semilocal::Lda | Semilocal::Pbe => Ok(kind),
        _ => Err(invalid("expected canonical XC name lda or pbe")),
    }
}
fn pz<S: Scalar>(rs: Jet<S>, ferro: bool) -> Jet<S> {
    let (gamma, b1, b2, a, b) = if ferro {
        (-0.0843, 1.3981, 0.2611, 0.01555, -0.0269)
    } else {
        (-0.1423, 1.0529, 0.3334, 0.0311, -0.048)
    };
    if rs.re() >= 1. {
        return gamma / (1. + b1 * rs.pow(0.5) + b2 * rs);
    }
    let denominator = 1. + b1 + b2;
    let d = gamma / denominator - b;
    let c = -gamma * (b1 / 2. + b2) / (denominator * denominator) - a - d;
    a * rs.ln() + b + c * rs * rs.ln() + d * rs
}
fn pw<S: Scalar>(rs: Jet<S>, params: [f64; 6]) -> Jet<S> {
    let [a, a1, b1, b2, b3, b4] = params;
    let q = 2. * a * (b1 * rs.pow(0.5) + b2 * rs + b3 * rs.pow(1.5) + b4 * rs * rs);
    -2. * a * (1. + a1 * rs) * (1. / q).ln1p()
}
/// f and its five partials with respect to (up, down, uu, ud, dd).
pub fn partials(kind: Semilocal, values: [f64; 5]) -> Result<(f64, [f64; 5])> {
    partials_relativistic(kind, values, false)
}
pub fn partials_relativistic(
    kind: Semilocal,
    values: [f64; 5],
    relativistic: bool,
) -> Result<(f64, [f64; 5])> {
    let kind = collinear(kind)?;
    check_semilocal(values)?;
    let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
    let f = semilocal(kind, variables, relativistic);
    if !f.v.is_finite() || f.d.iter().any(|d| !d.is_finite()) {
        return Err(invalid("nonfinite XC evaluation"));
    }
    Ok((f.v, std::array::from_fn(|i| f.d[i])))
}
fn check_semilocal(values: [f64; 5]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite())
        || values[0] < 0.
        || values[1] < 0.
        || values[2] < 0.
        || values[4] < 0.
    {
        return Err(invalid(
            "XC densities and diagonal gradient contractions must be finite and nonnegative",
        ));
    }
    Ok(())
}
/// The LDA or PBE energy per volume of `(up, down, uu, ud, dd)`, in any [`Scalar`]: `f64`
/// variables give the potential, `Jet<f64>` variables the kernel.
fn semilocal<S: Scalar>(kind: Semilocal, variables: [Jet<S>; 5], relativistic: bool) -> Jet<S> {
    let [up, dn, suu, sud, sdd] = variables;
    let beta = 0.06672455060314922;
    let gamma = (1. - 2f64.ln()) / (PI * PI);
    let mut f = Jet::c(0.);
    for (rho, sigma) in [(up * 2., suu * 4.), (dn * 2., sdd * 4.)] {
        if rho.re() <= 2e-12 {
            continue;
        }
        let mut fx = -0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.);
        if kind == Semilocal::Pbe {
            let kf = (3. * PI * PI * rho).pow(1. / 3.);
            let s2 = sigma / (4. * kf * kf * rho * rho);
            fx = fx * (1. + 0.804 - 0.804 / (1. + (beta * PI * PI / 3.) * s2 / 0.804));
        }
        if relativistic {
            let beta = (3. * PI * PI * rho).pow(1. / 3.) / 137.035999177;
            let factor = if beta.re() < 1e-2 {
                1. - (2. / 3.) * beta.pow(2.) + (2. / 5.) * beta.pow(4.)
            } else {
                let asinh = beta.unary(
                    beta.v.asinh(),
                    (S::constant(1.) + beta.v * beta.v).sqrt().recip(),
                );
                let f = (1. + beta * beta).pow(0.5) / beta - asinh / (beta * beta);
                1. - 1.5 * f * f
            };
            fx = fx * factor;
        }
        f = f + 0.5 * fx;
    }
    let rho = up + dn;
    if rho.re() > 1e-12 {
        let z = (1. - 1e-12) * ((up - dn) / rho);
        let fz = ((1. + z).pow(4. / 3.) + (1. - z).pow(4. / 3.) - 2.) / (2f64.powf(4. / 3.) - 2.);
        let rs = (3. / (4. * PI) / rho).pow(1. / 3.);
        let ec = if kind == Semilocal::Lda {
            let para = pz(rs, false);
            para + fz * (pz(rs, true) - para)
        } else {
            let para = pw(rs, [0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294]);
            let ferro = pw(rs, [0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517]);
            let stiffness = -pw(rs, [0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671]);
            para + stiffness * fz * (1. - z.pow(4.)) / 1.709921 + (ferro - para) * fz * z.pow(4.)
        };
        let mut correlation = ec;
        if kind == Semilocal::Pbe {
            let phi = 0.5 * ((1. + z).pow(2. / 3.) + (1. - z).pow(2. / 3.));
            let kf = (3. * PI * PI * rho).pow(1. / 3.);
            let t2 = (suu + 2. * sud + sdd) / (4. * phi * phi * (4. / PI * kf) * rho * rho);
            let ratio = beta / gamma;
            let a = ratio / (-ec / (gamma * phi.pow(3.))).expm1();
            let at = a * t2;
            correlation = correlation
                + gamma * phi.pow(3.) * (ratio * t2 * (1. + at) / (1. + at + at * at)).ln1p();
        }
        f = f + rho * correlation;
    }
    f
}
/// The energy per volume of LDA, PBE or the HSE06 semilocal part at `(up, down, uu, ud, dd)`, its five partials and
/// their 5 x 5 symmetric matrix of second partials (the point kernel), from the same
/// expression as [`partials_relativistic`] evaluated forward over forward. Exact up to
/// round-off, with the same floors and branches as the potential: on a branch boundary
/// (`rs = 1` of Perdew-Zunger, a density at a floor) it is the one-sided derivative of the
/// branch the value takes.
pub fn point_hessian(
    kind: Semilocal,
    values: [f64; 5],
    relativistic: bool,
) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
    check_semilocal(values)?;
    let variables = std::array::from_fn(|i| Jet::variable(Jet::<f64>::variable(values[i], i), i));
    let f = match kind {
        Semilocal::Lda | Semilocal::Pbe => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
        )?,
        Semilocal::R2scan => {
            return Err(invalid("the XC kernel is defined for lda, pbe and hse06"))
        }
    };
    let first: [f64; 5] = std::array::from_fn(|i| f.d[i].v);
    let mut second = [[0.; 5]; 5];
    for (i, row) in second.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            // The two mixed orders differ only by round-off; their mean is symmetric exactly.
            *value = 0.5 * (f.d[i].d[j] + f.d[j].d[i]);
        }
    }
    if !f.v.v.is_finite()
        || first.iter().any(|v| !v.is_finite())
        || second.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite XC kernel evaluation"));
    }
    Ok((f.v.v, first, second))
}
/// The five partials of LDA, PBE or the HSE06 semilocal part along the curve `values(t)` (each variable a [`Taylor2`]),
/// from the same expression as [`partials_relativistic`] with the same floors and branches (the
/// branch the value at `t = 0` takes). Their `t` and `t^2` coefficients are the kernel and half
/// the third derivative contracted with the curve.
pub(crate) fn curve_partials(
    kind: Semilocal,
    values: [Taylor2; 5],
    relativistic: bool,
) -> Result<[Taylor2; 5]> {
    Ok(curve_function(kind, values, relativistic)?.1)
}
/// [`curve_partials`] with the value of the energy per volume along the curve.
pub(crate) fn curve_function(
    kind: Semilocal,
    values: [Taylor2; 5],
    relativistic: bool,
) -> Result<(Taylor2, [Taylor2; 5])> {
    check_semilocal(values.map(|v| v.c[0]))?;
    let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
    let f = match kind {
        Semilocal::Lda | Semilocal::Pbe => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
        )?,
        Semilocal::R2scan => {
            return Err(invalid(
                "the third-order XC kernel is defined for lda, pbe and hse06",
            ))
        }
    };
    if f.d.iter().take(5).flat_map(|d| d.c).any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite third-order XC evaluation"));
    }
    Ok((f.v, std::array::from_fn(|i| f.d[i])))
}
/// The point function, its five partials and their 5 x 5 symmetric matrix of second partials
/// along the curve `values(t)` (each variable a [`Taylor2`]): [`point_hessian`] forward over
/// forward on a curve, so the `t` coefficient of a second partial is the third derivative along
/// the curve and the `t^2` coefficient carries the fourth.
pub(crate) fn curve_hessian(
    kind: Semilocal,
    values: [Taylor2; 5],
    relativistic: bool,
) -> Result<(Taylor2, [Taylor2; 5], [[Taylor2; 5]; 5])> {
    check_semilocal(values.map(|v| v.c[0]))?;
    let variables = std::array::from_fn(|i| Jet::variable(Jet::variable(values[i], i), i));
    let f = match kind {
        Semilocal::Lda | Semilocal::Pbe => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
        )?,
        Semilocal::R2scan => {
            return Err(invalid("the XC kernel is defined for lda, pbe and hse06"))
        }
    };
    let half = Taylor2::constant(0.5);
    let first: [Taylor2; 5] = std::array::from_fn(|i| f.d[i].v);
    let second: [[Taylor2; 5]; 5] =
        std::array::from_fn(|i| std::array::from_fn(|j| (f.d[i].d[j] + f.d[j].d[i]) * half));
    if first
        .iter()
        .chain(second.iter().flatten())
        .chain([&f.v.v])
        .any(|v| v.c.iter().any(|c| !c.is_finite()))
    {
        return Err(invalid("nonfinite XC curve Hessian"));
    }
    Ok((f.v.v, first, second))
}
/// Unpolarized LDA split into its parts at total density `rho` (floored at 1e-30):
/// `(e_x, v_x, e_c, v_c)`, the Slater exchange and Perdew-Zunger correlation energies per
/// electron and potentials (Hartree). The same `pz` as the grid kernels, differentiated once.
pub fn lda_terms(rho: f64) -> (f64, f64, f64, f64) {
    let rho = rho.max(1e-30);
    let density = Jet::variable(rho, 0);
    let exchange = -0.75 * (3. / PI).cbrt() * density.pow(4. / 3.);
    let rs = (3. / (4. * PI) / density).pow(1. / 3.);
    let correlation = density * pz(rs, false);
    (
        exchange.v / rho,
        exchange.d[0],
        correlation.v / rho,
        correlation.d[0],
    )
}
/// Energy per volume and derivatives in (up, down, uu, ud, dd, tau_up, tau_down).
/// Meta-GGA evaluation is separate from the density-only grid API: callers
/// must supply the kinetic-energy densities rather than silently substituting.
pub fn point_partials(
    kind: Semilocal,
    values: [f64; 7],
    relativistic: bool,
) -> Result<(f64, [f64; 7])> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("point XC variables must be finite"));
    }
    match kind {
        Semilocal::Lda | Semilocal::Pbe => {
            let (energy, derivative) =
                partials_relativistic(kind, std::array::from_fn(|i| values[i]), relativistic)?;
            Ok((
                energy,
                std::array::from_fn(|i| if i < 5 { derivative[i] } else { 0. }),
            ))
        }
        Semilocal::Hse06 => hse_partials(values, relativistic),
        Semilocal::R2scan => {
            if relativistic {
                crate::capability::check(
                    crate::capability::Feature::RelativisticExchange,
                    crate::capability::System::Any,
                    crate::capability::Property::Options,
                    kind.name(),
                )?;
            }
            if values.iter().any(|v| !v.is_finite())
                || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i] < 0.)
            {
                return Err(invalid("point XC requires finite physical densities, diagonal contractions and kinetic densities"));
            }
            let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
            let f = meta(variables)?;
            if !f.v.is_finite() || f.d.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite meta-GGA evaluation"));
            }
            Ok((f.v, f.d))
        }
    }
}
/// The relative rounding allowed in a total density-gradient contraction, in units of `suu + sdd`:
/// 16 f64 epsilons (about 3.6e-15), against a measured 0.3 epsilon (the H2 midpoint of a spin-flip
/// trial density).
const CONTRACTION_ROUNDING: f64 = 16. * f64::EPSILON;

/// The r2SCAN energy per volume of `(up, down, uu, ud, dd, tau_up, tau_down)` in any [`Scalar`]
/// (zero at a total density at or below 1e-12).
fn meta<S: Scalar>(variables: [Jet<S>; 7]) -> Result<Jet<S>> {
    let [up, dn, suu, sud, sdd, tu, td] = variables;
    let total = up + dn;
    if total.re() <= 1e-12 {
        return Ok(Jet::c(0.));
    }
    let mut f = Jet::c(0.);
    for (rho, sigma, tau) in [(2. * up, 4. * suu, 2. * tu), (2. * dn, 4. * sdd, 2. * td)] {
        if rho.re() > 2e-12 {
            f = f + 0.5 * r2_exchange(rho, sigma, tau);
        }
    }
    let mut sigma = suu + 2. * sud + sdd;
    if sigma.re() < 0. {
        // `|grad rho_up + grad rho_down|^2` assembled from its three contractions cancels to
        // rounding where the two spin gradients are opposite (a bond midpoint under a
        // spin-flip trial density; a node of the total density in a polarized ground state).
        // The sum of three products each good to a few ulps leaves at most
        // `CONTRACTION_ROUNDING * (suu + sdd)` (`2 |sud| <= suu + sdd`), so a negative within
        // that bound is zero; the value is shifted, the derivatives are kept. Beyond it the
        // inputs are not a gradient field and the call raises. A nonnegative contraction does
        // not reach this branch, so its result is unchanged.
        if sigma.re() < -CONTRACTION_ROUNDING * (suu.re() + sdd.re()) {
            return Err(invalid(
                "total density-gradient contraction must be nonnegative",
            ));
        }
        sigma = sigma - sigma.re();
    }
    let z = (1. - 1e-12) * (up - dn) / total;
    Ok(f + r2_correlation(total, z, sigma, tu + td))
}

/// The r2SCAN energy per volume at `(up, down, uu, ud, dd, tau_up, tau_down)`, its seven partials
/// and their 7 x 7 symmetric matrix of second partials (the meta-GGA point kernel), forward over
/// forward through the same expression as [`point_partials`]. On a branch boundary (the floor of
/// the iso-orbital indicator below zero, the interpolation's tail above 2.5, a density at a floor)
/// it is the one-sided derivative of the branch the value takes; zero at a total density at or
/// below 1e-12, as the potential.
pub fn point_hessian_meta(values: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
    if values.iter().any(|v| !v.is_finite()) || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i] < 0.) {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let variables = std::array::from_fn(|i| Jet::variable(Jet::<f64>::variable(values[i], i), i));
    let f = meta(variables)?;
    let first: [f64; 7] = std::array::from_fn(|i| f.d[i].v);
    let mut second = [[0.; 7]; 7];
    for (i, row) in second.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = 0.5 * (f.d[i].d[j] + f.d[j].d[i]);
        }
    }
    if !f.v.v.is_finite()
        || first.iter().any(|v| !v.is_finite())
        || second.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite meta-GGA kernel evaluation"));
    }
    Ok((f.v.v, first, second))
}

/// The r2SCAN value, partials, second partials and third partials at `values` (`T[i][j][k]`),
/// forward over forward over forward, with the floors and branches of [`point_hessian_meta`] (the
/// branch the value takes).
#[allow(clippy::type_complexity)]
pub fn point_third_meta(
    values: [f64; 7],
) -> Result<(f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7])> {
    if values.iter().any(|v| !v.is_finite()) || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i] < 0.) {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let variables = std::array::from_fn(|i| {
        Jet::variable(Jet::variable(Jet::<f64>::variable(values[i], i), i), i)
    });
    let f = meta(variables)?;
    let first: [f64; 7] = std::array::from_fn(|i| f.d[i].v.v);
    let second: [[f64; 7]; 7] =
        std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (f.d[i].d[j].v + f.d[j].d[i].v)));
    let third: [[[f64; 7]; 7]; 7] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                (f.d[i].d[j].d[k]
                    + f.d[i].d[k].d[j]
                    + f.d[j].d[i].d[k]
                    + f.d[j].d[k].d[i]
                    + f.d[k].d[i].d[j]
                    + f.d[k].d[j].d[i])
                    / 6.
            })
        })
    });
    if !f.v.v.v.is_finite()
        || first
            .iter()
            .chain(second.iter().flatten())
            .chain(third.iter().flatten().flatten())
            .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite third-order meta-GGA evaluation"));
    }
    Ok((f.v.v.v, first, second, third))
}

/// The seven partials of r2SCAN along the curve `values(t)` in `(up, down, uu, ud, dd, tau_up,
/// tau_down)` (each a [`Taylor2`]), from the same expression as [`point_partials`] with the same
/// floors and branches (the branch the value at `t = 0` takes): their `t` and `t^2` coefficients
/// are the meta-GGA kernel and half its third derivative contracted with the curve.
pub(crate) fn curve_partials_meta(values: [Taylor2; 7]) -> Result<[Taylor2; 7]> {
    let start = values.map(|v| v.c[0]);
    if start.iter().any(|v| !v.is_finite()) || [0, 1, 2, 4, 5, 6].iter().any(|&i| start[i] < 0.) {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let f = meta(std::array::from_fn(|i| Jet::variable(values[i], i)))?;
    if f.d.iter().flat_map(|d| d.c).any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite third-order meta-GGA evaluation"));
    }
    Ok(f.d)
}

/// Where the hole model's slope has its kink in one spin channel of density `n`: the gradient
/// contraction `s = |grad n|^2` at which the reduced gradient [`hole_parameters`] starts from,
/// `t = sigma / (4 kf^2 rho^2)` (`rho = 2 n`, `sigma = 4 s`, `kf^3 = 3 pi^2 rho`), reaches 1 and is
/// bent. `t` is linear in `s`, so the kink is the curve `s* = kf^2 rho^2 = (3 pi^2 rho)^(2/3)
/// rho^2`, a power `8/3` of `n`, and the function returns `[s*, ds*/dn, d2s*/dn2]` (the point
/// function's channel is above its kink for `s > s*`). `None` where the channel takes no part in
/// the model (`rho` at or below the floor of 2e-12).
pub fn hole_kink_gradient(n: f64) -> Option<[f64; 3]> {
    let rho = 2. * n;
    if rho <= 2e-12 {
        return None;
    }
    let kink = (3. * PI * PI * rho).powf(2. / 3.) * rho * rho;
    Some([
        kink,
        8. / 3. * kink / n,
        8. / 3. * (8. / 3. - 1.) * kink / (n * n),
    ])
}

/// The hole model's reduced-gradient parameters. Above `t = s^2 = 1` the reduced gradient is bent
/// by a softplus cap; the bend meets `t` with a slope jump of about 5e-4, so the functional is not
/// smooth there. The kernel at such a point is the one-sided derivative of its branch, and a finite
/// difference of the HSE06 potential needs steps that keep tail points on one side (steps of 1e-5
/// relative; 1e-3 can miss by tens of percent at a crossing point). Kept by the owner (TDDFT_PLAN
/// Q17, 2026-11-12): smoothing it would move every frozen HSE06 number.
fn hole_parameters<S: Scalar>(rho: Jet<S>, sigma: Jet<S>) -> (Jet<S>, Jet<S>, Jet<S>, Jet<S>) {
    let kf = (3. * PI * PI * rho).pow(1. / 3.);
    let mut t = sigma / (4. * kf * kf * rho * rho);
    if t.re() > 1. {
        let s = t.pow(0.5);
        let x = 8.572844 - s;
        let softplus = if x.re() > 0. {
            x + (-x).exp().ln1p()
        } else {
            x.exp().ln1p()
        };
        let bent = 8.572844 - softplus + (1. - 8.572844f64).exp().ln_1p();
        t = bent * bent;
    }
    let t2 = t * t;
    let h = t * (0.00979681 + 0.0410834 * t)
        / (1. + 0.187440 * t2 + 0.00120824 * t.pow(2.5) + 0.0347188 * t * t2);
    let hs = t * h;
    let f = 6.4753871 * h + 0.47965830;
    let eg = if t.re() <= 0.08 * 0.08 {
        -0.02628417880 - 0.07117647788 * t + 0.08534541323 * t2
    } else {
        let p = 0.57786348 + hs;
        let x = (9. / (4. * 1.0161144) * hs).pow(0.5);
        let scaled_erfc = positive_erfcx(x);
        let bracket = 0.75 * PI
            + PI.sqrt()
                * (15. * -0.051955731
                    + 6. * -0.077215461 * (f * t + 1.) * p
                    + 4. * -0.37170836 * p * p
                    + 8. * 1.0161144 * p.pow(3.))
                / (16. * p.pow(3.5))
            - 0.75 * PI * 1.0161144f64.sqrt() * scaled_erfc;
        -16. / 15. * bracket * p.pow(3.5) / (PI.sqrt() * t)
    };
    (t, hs, f, eg)
}
fn positive_erfcx<S: Scalar>(x: Jet<S>) -> Jet<S> {
    if x.re() < 8. {
        let value = x.v.erfcx();
        x.unary(
            value,
            S::constant(2.) * x.v * value - S::constant(2. / PI.sqrt()),
        )
    } else {
        let mut fraction = x;
        for i in (1..=64).rev() {
            fraction = x + (0.5 * i as f64) / fraction;
        }
        1. / (PI.sqrt() * fraction)
    }
}
fn e1_plus_log<S: Scalar>(x: Jet<S>) -> Jet<S> {
    const EULER: f64 = 0.577_215_664_901_532_9;
    if x.re() == 0. {
        return Jet::c(-EULER);
    }
    if x.re() < 3. {
        let mut term = x;
        let mut sum = x;
        for k in 2..=40 {
            term = -term * x / k as f64;
            sum = sum + term / k as f64;
        }
        x.exp() * (sum - EULER) - x.expm1() * x.ln()
    } else {
        let mut f = x + 81.;
        for k in (1..=40).rev() {
            f = x + (2 * k - 1) as f64 - (k * k) as f64 / f;
        }
        1. / f + x.ln()
    }
}
fn hole_exchange<S: Scalar>(rho: Jet<S>, sigma: Jet<S>, omega: f64) -> Result<Jet<S>> {
    let (t, hs, f, eg) = hole_parameters(rho, sigma);
    let p = 0.57786348 + hs;
    let enhancement = if omega == 0. {
        let c = 9. / (4. * 1.0161144);
        let long = 0.5 * 1.0161144 * (e1_plus_log(c * hs) - c.ln() - p.ln());
        let gaussian = -4. / 9.
            * (-0.37170836 * p * p - 0.077215461 * p * (1. + f * t) + 2. * (-0.051955731 + eg * t))
            / p.pow(3.);
        -8. / 9. * long + gaussian
    } else {
        let nu = omega / (3. * PI * PI * rho).pow(1. / 3.);
        let integrand = |y: f64| {
            let y2 = y * y;
            let c = 9. / (4. * 1.0161144);
            let bracket = -y2 / (c + y2) - (-0.57786348 * y2).exp_m1();
            let long = -1.0161144 / y * (-hs * y2).exp() * bracket;
            let gaussian = y
                * (-p * y2).exp()
                * (-0.37170836 - 0.077215461 * (1. + f * t) * y2
                    + (-0.051955731 + eg * t) * y2 * y2);
            (long + gaussian) * (nu * y).erfc()
        };
        let maximum = 8.5 / nu.re();
        if !maximum.is_finite() {
            return Err(invalid("screened exchange integration range overflows"));
        }
        let mut low = 0.;
        let mut high = maximum.min(1.);
        let mut sum = Jet::c(0.);
        let mut budget = 16384;
        while low < maximum {
            sum = sum + integrate_hole(&integrand, low, high, 0, &mut budget)?;
            low = high;
            high = (2. * high).min(maximum);
        }
        -8. / 9. * sum
    };
    Ok(-0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.) * enhancement)
}
fn gauss_nodes<const N: usize>() -> [(f64, f64); N] {
    std::array::from_fn(|i| {
        let mut z = (PI * (i as f64 + 0.75) / (N as f64 + 0.5)).cos();
        let mut derivative = 0.;
        for _ in 0..64 {
            let (mut a, mut b) = (1., z);
            for k in 2..=N {
                let p = ((2 * k - 1) as f64 * z * b - (k - 1) as f64 * a) / k as f64;
                a = b;
                b = p;
            }
            derivative = N as f64 * (z * b - a) / (z * z - 1.);
            let next = z - b / derivative;
            if (next - z).abs() < 2e-16 {
                z = next;
                break;
            }
            z = next;
        }
        (z, 2. / ((1. - z * z) * derivative * derivative))
    })
}
fn integrate_hole<S: Scalar>(
    f: &impl Fn(f64) -> Jet<S>,
    lo: f64,
    hi: f64,
    depth: usize,
    budget: &mut usize,
) -> Result<Jet<S>> {
    static LOW: std::sync::OnceLock<[(f64, f64); 16]> = std::sync::OnceLock::new();
    static HIGH: std::sync::OnceLock<[(f64, f64); 32]> = std::sync::OnceLock::new();
    if *budget == 0 {
        return Err(invalid("screened exchange quadrature budget exhausted"));
    }
    *budget -= 1;
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let eval = |nodes: &[(f64, f64)]| {
        nodes.iter().fold(Jet::c(0.), |sum, &(x, w)| {
            sum + w * half * f(mid + half * x)
        })
    };
    let coarse = eval(LOW.get_or_init(gauss_nodes::<16>));
    let fine = eval(HIGH.get_or_init(gauss_nodes::<32>));
    // The refinement reads the values and first slopes only, so every scalar type takes the
    // same panels as the potential.
    let good = std::iter::once((coarse.v.re(), fine.v.re()))
        .chain(
            coarse
                .d
                .iter()
                .map(|d| d.re())
                .zip(fine.d.iter().map(|d| d.re())),
        )
        .all(|(a, b)| (a - b).abs() <= 1e-12 + 1e-10 * b.abs());
    if good {
        return Ok(fine);
    }
    if depth >= 16 {
        return Err(invalid("screened exchange quadrature did not converge"));
    }
    Ok(integrate_hole(f, lo, mid, depth + 1, budget)?
        + integrate_hole(f, mid, hi, depth + 1, budget)?)
}
fn hse_partials(values: [f64; 7], relativistic: bool) -> Result<(f64, [f64; 7])> {
    hybrid_partials(
        values,
        relativistic,
        super::HSE06_OMEGA,
        super::HSE06_EXACT_FRACTION,
    )
}
fn hybrid_partials(
    values: [f64; 7],
    relativistic: bool,
    omega: f64,
    fraction: f64,
) -> Result<(f64, [f64; 7])> {
    if [0, 1, 2, 4].iter().any(|&i| values[i] < 0.) {
        return Err(invalid(
            "hse06 needs nonnegative spin densities and diagonal gradients",
        ));
    }
    check_semilocal(std::array::from_fn(|i| values[i]))?;
    let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
    let result = hybrid(variables, relativistic, omega, fraction)?;
    if !result.v.is_finite() || result.d.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite screened hybrid evaluation"));
    }
    Ok((result.v, result.d))
}
/// The screened hybrid's semilocal energy per volume of `(up, down, uu, ud, dd)`: PBE with its
/// exchange replaced by the hole model, less `fraction` of the hole model's short-range part
/// (the part exact exchange takes), in any [`Scalar`].
fn hybrid<S: Scalar>(
    variables: [Jet<S>; 5],
    relativistic: bool,
    omega: f64,
    fraction: f64,
) -> Result<Jet<S>> {
    let mut result = semilocal(Semilocal::Pbe, variables, relativistic);
    for (rho, sigma) in [
        (2. * variables[0], 4. * variables[2]),
        (2. * variables[1], 4. * variables[4]),
    ] {
        if rho.re() <= 2e-12 {
            continue;
        }
        let kf = (3. * PI * PI * rho).pow(1. / 3.);
        let s2 = sigma / (4. * kf * kf * rho * rho);
        let beta = 0.06672455060314922;
        let pbe = -0.75
            * (3. / PI).cbrt()
            * rho.pow(4. / 3.)
            * (1. + 0.804 - 0.804 / (1. + (beta * PI * PI / 3.) * s2 / 0.804));
        result = result + 0.5 * (hole_exchange(rho, sigma, 0.)? - pbe);
        if fraction != 0. {
            result = result - 0.5 * fraction * hole_exchange(rho, sigma, omega)?;
        }
    }
    Ok(result)
}
/// The full or short-range unpolarized exchange hole and its second derivatives: input
/// `(rho, sigma)` pairs, output per pair `(e, e_rho, e_sigma, e_rho_rho, e_rho_sigma,
/// e_sigma_sigma)`, zero at `rho <= 1e-12` as in [`exchange_hole_batch`] (forward over forward,
/// the same expression and quadrature panels).
pub fn exchange_hole_hessian_batch(
    ctx: &Context,
    values: &[f64],
    omega: f64,
) -> Result<Buffer<f64>> {
    ctx.run(|| {
        if !omega.is_finite()
            || omega < 0.
            || values.len() % 2 != 0
            || values.iter().any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(invalid(
                "exchange hole requires nonnegative finite density, sigma and screening",
            ));
        }
        let mut out = ctx.allocate::<f64>(product(&[values.len() / 2, 6])?)?;
        for (x, y) in values
            .chunks_exact(2)
            .zip(out.as_mut_slice().chunks_exact_mut(6))
        {
            if x[0] > 1e-12 {
                let rho = Jet::variable(Jet::<f64>::variable(x[0], 0), 0);
                let sigma = Jet::variable(Jet::<f64>::variable(x[1], 1), 1);
                let e = hole_exchange(rho, sigma, omega)?;
                y.copy_from_slice(&[
                    e.v.v,
                    e.d[0].v,
                    e.d[1].v,
                    e.d[0].d[0],
                    0.5 * (e.d[0].d[1] + e.d[1].d[0]),
                    e.d[1].d[1],
                ]);
                if y.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("nonfinite exchange hole kernel"));
                }
            }
        }
        Ok(out)
    })
}
/// The partials `(e_rho, e_sigma)` of the full or short-range unpolarized exchange hole along the
/// curve `(rho(t), sigma(t))` (each `[c0, c1, c2]`, the coefficients of `1, t, t^2`), as the same
/// coefficients: their `t^2` terms are half the third derivative of the hole energy contracted
/// twice with the curve (the spheres' polarization in the excited-state gradient). Zero at
/// `rho <= 1e-12`, as in [`exchange_hole_batch`]; the same expression and quadrature panels.
pub fn exchange_hole_curve(
    rho: [f64; 3],
    sigma: [f64; 3],
    omega: f64,
) -> Result<([f64; 3], [f64; 3])> {
    if !omega.is_finite() || omega < 0. || rho.iter().chain(&sigma).any(|v| !v.is_finite()) {
        return Err(invalid(
            "exchange hole requires a finite curve and screening",
        ));
    }
    if rho[0] <= 1e-12 {
        return Ok(([0.; 3], [0.; 3]));
    }
    let e = hole_exchange(
        Jet::variable(Taylor2::new(rho), 0),
        Jet::variable(Taylor2::new(sigma), 1),
        omega,
    )?;
    let (a, b) = (e.d[0].c, e.d[1].c);
    if a.iter().chain(&b).any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite exchange hole curve"));
    }
    Ok((a, b))
}
/// Full or short-range unpolarized exchange hole: input (rho,sigma),
/// output (energy density, d/drho, d/dsigma).
pub fn exchange_hole_batch(ctx: &Context, values: &[f64], omega: f64) -> Result<Buffer<f64>> {
    ctx.run(|| {
        if !omega.is_finite()
            || omega < 0.
            || values.len() % 2 != 0
            || values.iter().any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(invalid(
                "exchange hole requires nonnegative finite density, sigma and screening",
            ));
        }
        let mut out = ctx.allocate::<f64>(product(&[values.len() / 2, 3])?)?;
        for (x, y) in values
            .chunks_exact(2)
            .zip(out.as_mut_slice().chunks_exact_mut(3))
        {
            if x[0] > 1e-12 {
                let result = hole_exchange(Jet::variable(x[0], 0), Jet::variable(x[1], 1), omega)?;
                y.copy_from_slice(&[result.v, result.d[0], result.d[1]]);
                if y.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("nonfinite exchange hole result"));
                }
            }
        }
        Ok(out)
    })
}
/// Hybrid semilocal intermediate with explicit range and exact-exchange fraction.
pub fn hybrid_batch(
    ctx: &Context,
    values: &[f64],
    omega: f64,
    fraction: f64,
) -> Result<Buffer<f64>> {
    ctx.run(|| {
        if !omega.is_finite()
            || omega < 0.
            || !fraction.is_finite()
            || !(0. ..=1.).contains(&fraction)
            || values.len() % 7 != 0
            || values.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "invalid hybrid fields, screening or exact-exchange fraction",
            ));
        }
        let mut out = ctx.allocate::<f64>(product(&[values.len() / 7, 8])?)?;
        for (x, y) in values
            .chunks_exact(7)
            .zip(out.as_mut_slice().chunks_exact_mut(8))
        {
            let (f, d) = hybrid_partials(x.try_into().unwrap(), false, omega, fraction)?;
            y[0] = f;
            y[1..].copy_from_slice(&d);
        }
        Ok(out)
    })
}
pub fn point_batch(
    ctx: &Context,
    kind: Semilocal,
    values: &[f64],
    relativistic: bool,
) -> Result<Buffer<f64>> {
    ctx.run(|| {
        if values.len() % 7 != 0 {
            return Err(invalid(
                "point XC input must contain seven variables per row",
            ));
        }
        let mut out = ctx.allocate::<f64>(product(&[values.len() / 7, 8])?)?;
        for (input, output) in values
            .chunks_exact(7)
            .zip(out.as_mut_slice().chunks_exact_mut(8))
        {
            let (energy, partials) = point_partials(kind, input.try_into().unwrap(), relativistic)?;
            output[0] = energy;
            output[1..].copy_from_slice(&partials);
        }
        Ok(out)
    })
}
const R2_CX: [f64; 8] = [
    1.,
    -0.667,
    -0.4445555,
    -0.663086601049,
    1.451297044490,
    -0.887998041597,
    0.234528941479,
    -0.023185843322,
];
const R2_CC: [f64; 8] = [
    1.,
    -0.64,
    -0.4352,
    -1.535685604549,
    3.061560252175,
    -1.915710236206,
    0.516884468372,
    -0.051848879792,
];
fn slope(c: &[f64; 8]) -> f64 {
    c.iter().enumerate().map(|(i, c)| i as f64 * c).sum()
}
fn alpha_floor<S: Scalar>(a: Jet<S>) -> Jet<S> {
    if a.re() < 0. {
        0.5 * (a / 0.5).tanh()
    } else {
        a
    }
}
fn interpolation<S: Scalar>(a: Jet<S>, c: &[f64; 8], tail: f64, scale: f64) -> Jet<S> {
    if a.re() > 2.5 {
        -scale * (tail / (1. - a)).exp()
    } else {
        c.iter().rev().fold(Jet::c(0.), |value, &c| value * a + c)
    }
}
fn r2_exchange<S: Scalar>(rho: Jet<S>, sigma: Jet<S>, tau: Jet<S>) -> Jet<S> {
    let kf2 = (3. * PI * PI * rho).pow(2. / 3.);
    let p = sigma / (4. * kf2 * rho * rho);
    let tw = sigma / (8. * rho);
    let alpha = alpha_floor((tau - tw) / (0.3 * kf2 * rho + 0.001 * tw));
    let damping = (-p * p / 0.361f64.powi(4)).exp();
    let restored = -slope(&R2_CX) * (1. - 1.174);
    let x = ((20. / 27. + 5. * 0.001 / 3.) * restored * damping + 10. / 81.) * p;
    let h1 = 1. + 0.065 - 0.065 / (1. + x / 0.065);
    let fx = interpolation(alpha, &R2_CX, 0.8, 1.24);
    let safe = if p.re() < 1e-30 { Jet::c(1e-30) } else { p };
    let gx = 1. - (-4.9479 / safe.pow(0.25)).exp();
    -0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.) * (h1 + fx * (1.174 - h1)) * gx
}
fn pw_slope<S: Scalar>(rs: Jet<S>, params: [f64; 6]) -> Jet<S> {
    let [a, a1, b1, b2, b3, b4] = params;
    let q = 2. * a * (b1 * rs.pow(0.5) + b2 * rs + b3 * rs.pow(1.5) + b4 * rs * rs);
    let dq = a * (b1 / rs.pow(0.5) + 2. * b2 + 3. * b3 * rs.pow(0.5) + 4. * b4 * rs);
    -2. * a * a1 * (1. / q).ln1p() + 2. * a * (1. + a1 * rs) * dq / (q * q + q)
}
fn polarized_pw<S: Scalar>(rs: Jet<S>, z: Jet<S>, derivative: bool) -> Jet<S> {
    let fz = ((1. + z).pow(4. / 3.) + (1. - z).pow(4. / 3.) - 2.) / (2f64.powf(4. / 3.) - 2.);
    let evaluate: fn(Jet<S>, [f64; 6]) -> Jet<S> = if derivative { pw_slope::<S> } else { pw::<S> };
    let para = evaluate(rs, [0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294]);
    let ferro = evaluate(rs, [0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517]);
    let stiffness = -evaluate(rs, [0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671]);
    para + stiffness * fz * (1. - z.pow(4.)) / 1.709921 + (ferro - para) * fz * z.pow(4.)
}
fn r2_correlation<S: Scalar>(rho: Jet<S>, z: Jet<S>, sigma: Jet<S>, tau: Jet<S>) -> Jet<S> {
    let gamma = (1. - 2f64.ln()) / (PI * PI);
    let kf2 = (3. * PI * PI * rho).pow(2. / 3.);
    let p = sigma / (4. * kf2 * rho * rho);
    let tw = sigma / (8. * rho);
    let ds = 0.5 * ((1. + z).pow(5. / 3.) + (1. - z).pow(5. / 3.));
    let dx = 0.5 * ((1. + z).pow(4. / 3.) + (1. - z).pow(4. / 3.));
    let phi = 0.5 * ((1. + z).pow(2. / 3.) + (1. - z).pow(2. / 3.));
    let phi3 = phi.pow(3.);
    let alpha = alpha_floor((tau - tw) / (0.3 * kf2 * rho * ds + 0.001 * tw));
    let damping = (-p * p / 0.361f64.powi(4)).exp();
    let rs = (3. / (4. * PI * rho)).pow(1. / 3.);
    let e1 = polarized_pw(rs, z, false);
    let de1 = polarized_pw(rs, z, true);
    let gc = (1. - 2.3631 * (dx - 1.)) * (1. - z.pow(12.));
    let den = 1. + 0.0889 * rs.pow(0.5) + 0.125541 * rs;
    let e0 = -0.0285764 / den;
    let de0 = 0.0285764 * (0.5 * 0.0889 / rs.pow(0.5) + 0.125541) / (den * den);
    let w1 = (-e1 / (gamma * phi3)).expm1();
    let beta = 0.066725 * (1. + 0.1 * rs) / (1. + 0.1778 * rs);
    let ks2 = 4. * (3. * PI * PI * rho).pow(1. / 3.) / PI;
    let t2 = sigma / (4. * phi * phi * ks2 * rho * rho);
    let y = beta / (gamma * w1) * t2;
    let dy = slope(&R2_CC) / (27. * gamma * ds * phi3 * w1)
        * (20. * rs * (de0 * gc - de1) - 45. * 0.001 * (e0 * gc - e1))
        * p
        * damping;
    let g = (1. + 4. * (y - dy)).pow(-0.25);
    let e1_full = e1 + gamma * phi3 * (w1 * (1. - g)).ln1p();
    let w0 = (-e0 / 0.0285764).expm1();
    let g_inf = (1. + 4. * 0.128026 * p).pow(-0.25);
    let e0_full = (e0 + 0.0285764 * (w0 * (1. - g_inf)).ln1p()) * gc;
    rho * (e1_full + interpolation(alpha, &R2_CC, 1.5, 0.7) * (e0_full - e1_full))
}
/// Molecular orthorhombic ninth-point periodic-wrap stencil, also at boundaries.
pub fn derivative(grid: &SpatialGrid, field: &[f64], axis: usize, out: &mut [f64]) -> Result<()> {
    let n = grid.index.points();
    if axis > 2 || field.len() != n || out.len() != n {
        return Err(invalid("invalid XC derivative shape"));
    }
    if (0..3).any(|a| (0..3).any(|b| a != b && grid.step[(a, b)].abs() > 1e-14)) || grid.periodic {
        return Err(invalid(
            "native molecular XC derivatives require an orthorhombic isolated grid",
        ));
    }
    let shape = grid.index.shape();
    let stride = [shape[1] * shape[2], shape[2], 1][axis];
    let length = shape[axis];
    for (k, out) in out.iter_mut().enumerate() {
        let index = k / stride % length;
        let base = k - index * stride;
        *out = [0.8, -0.2, 4. / 105., -1. / 280.]
            .iter()
            .enumerate()
            .map(|(m, c)| {
                let ahead = (index + m + 1) % length;
                let back = (index + length - (m + 1) % length) % length;
                c * (field[base + ahead * stride] - field[base + back * stride])
            })
            .sum::<f64>()
            / grid.step[(axis, axis)];
    }
    Ok(())
}
pub struct Xc {
    pub energy: f64,
    pub potentials: Buffer<f64>,
    pub tau_potentials: Option<Buffer<f64>>,
    /// Flux `dE/d(grad rho_s)` of each spin (`[spin][axis][point]`), returned
    /// only when the caller supplied the density gradient itself: the caller
    /// then contracts it with the gradient's own dependence on its density
    /// matrix, and `potentials` leaves out the divergence of the flux.
    pub gradient_potentials: Option<Buffer<f64>>,
}
pub fn evaluate(ctx: &Context, grid: &SpatialGrid, densities: &[f64], name: &str) -> Result<Xc> {
    let name = lda_or_pbe(name)?.name();
    evaluate_fields(ctx, grid, densities, None, name)
}
pub fn evaluate_fields(
    ctx: &Context,
    grid: &SpatialGrid,
    densities: &[f64],
    kinetic: Option<&[f64]>,
    name: &str,
) -> Result<Xc> {
    evaluate_fields_relativistic(ctx, grid, densities, kinetic, None, name, false)
}
/// Semilocal exchange-correlation of two spin densities on a molecular grid.
///
/// `gradient` (`[spin][axis][point]`) is the density gradient a meta-GGA sees
/// when the caller builds it from the orbitals, `2 sum D phi grad phi`, so that
/// the Weizsaecker `|grad rho|^2 / 8 rho` of a single orbital equals the `tau`
/// built from the same orbital gradients (an iso-orbital indicator of exactly
/// zero). Without it the sampled density is differentiated on the grid. With
/// it the flux `dE/d(grad rho)` is returned in `Xc::gradient_potentials` and
/// its divergence is not subtracted from the potentials. The nonlocal
/// correlation keeps the grid derivative of the density. Only a meta-GGA
/// accepts the field.
pub fn evaluate_fields_relativistic(
    ctx: &Context,
    grid: &SpatialGrid,
    densities: &[f64],
    kinetic: Option<&[f64]>,
    gradient: Option<&[f64]>,
    name: &str,
    relativistic: bool,
) -> Result<Xc> {
    let definition = crate::functional(name)?;
    let kind = definition.semilocal;
    let nonlocal_b = definition.nonlocal_b;
    let n = grid.index.points();
    if densities.len() != product(&[2, n])?
        || kinetic.is_some_and(|t| {
            t.len() != densities.len() || t.iter().any(|v| !v.is_finite() || *v < 0.)
        })
    {
        return Err(invalid("XC requires two grid densities"));
    }
    if kind.meta() && kinetic.is_none() {
        return Err(invalid("r2scan requires both kinetic-energy densities"));
    }
    if let Some(field) = gradient {
        if !kind.meta() {
            return Err(invalid(
                "an orbital density gradient is defined only for a meta-GGA",
            ));
        }
        if field.len() != product(&[6, n])? || field.iter().any(|v| !v.is_finite()) {
            return Err(invalid("XC requires a finite density gradient per spin"));
        }
    }
    let mut potentials = ctx.allocate::<f64>(2 * n)?;
    let mut tau_potentials = if kind.meta() {
        Some(ctx.allocate::<f64>(2 * n)?)
    } else {
        None
    };
    let mut gradients = ctx.allocate::<f64>(6 * n)?;
    if kind.gradient() && (gradient.is_none() || nonlocal_b.is_some()) {
        grid_xc::field_gradients(
            &mut Stencil(grid),
            densities,
            2,
            n,
            gradients.as_mut_slice(),
        )?;
    }
    let nonlocal = if let Some(b) = nonlocal_b {
        let mut total = ctx.allocate::<f64>(n)?;
        let mut sigma = ctx.allocate::<f64>(n)?;
        for k in 0..n {
            total.as_mut_slice()[k] = densities[k] + densities[n + k];
            if total.as_slice()[k] > 1e-10 {
                sigma.as_mut_slice()[k] = (0..3)
                    .map(|a| {
                        (gradients.as_slice()[a * n + k] + gradients.as_slice()[(3 + a) * n + k])
                            .powi(2)
                    })
                    .sum();
            }
        }
        Some(super::nonlocal::evaluate(
            ctx,
            grid,
            total.as_slice(),
            sigma.as_slice(),
            super::nonlocal::Options {
                b,
                ..Default::default()
            },
        )?)
    } else {
        None
    };
    let mut flux = ctx.allocate::<f64>(6 * n)?;
    let mut product_flux = if gradient.is_some() {
        Some(ctx.allocate::<f64>(6 * n)?)
    } else {
        None
    };
    let semilocal = gradient.unwrap_or(gradients.as_slice());
    let mut work = ctx.allocate::<f64>(n)?;
    let mut energy = 0.;
    for k in 0..n {
        let weighted = densities[k] + densities[n + k] > grid_xc::WEIGHT_CUTOFF;
        let sigma = if weighted {
            grid_xc::contractions(semilocal, n, k)
        } else {
            [0.; 3]
        };
        let (f, mut df) = if kind.meta() && !weighted {
            (0., [0.; 7])
        } else {
            point_partials(
                kind,
                [
                    densities[k],
                    densities[n + k],
                    sigma[0],
                    sigma[1],
                    sigma[2],
                    kinetic.map(|v| v[k]).unwrap_or(0.),
                    kinetic.map(|v| v[n + k]).unwrap_or(0.),
                ],
                relativistic,
            )?
        };
        if let Some(ref nonlocal) = nonlocal {
            df[0] += nonlocal.density.as_slice()[k];
            df[1] += nonlocal.density.as_slice()[k];
            // With a supplied gradient the semilocal flux is returned whole
            // and the nonlocal one, on the grid derivative, stays here.
            if product_flux.is_none() {
                df[2] += nonlocal.sigma.as_slice()[k];
                df[3] += 2. * nonlocal.sigma.as_slice()[k];
                df[4] += nonlocal.sigma.as_slice()[k];
            } else if weighted {
                let s = nonlocal.sigma.as_slice()[k];
                for a in 0..3 {
                    let u = gradients.as_slice()[a * n + k];
                    let d = gradients.as_slice()[(3 + a) * n + k];
                    flux.as_mut_slice()[a * n + k] = 2. * s * u + 2. * s * d;
                    flux.as_mut_slice()[(3 + a) * n + k] = 2. * s * d + 2. * s * u;
                }
            }
        }
        energy += f;
        potentials.as_mut_slice()[k] = df[0];
        potentials.as_mut_slice()[n + k] = df[1];
        if let Some(ref mut tau) = tau_potentials {
            tau.as_mut_slice()[k] = df[5];
            tau.as_mut_slice()[n + k] = df[6];
        }
        if weighted && kind.gradient() {
            let target = product_flux.as_mut().unwrap_or(&mut flux).as_mut_slice();
            grid_xc::store_flux([df[2], df[3], df[4]], semilocal, n, k, target);
        }
    }
    if kind.gradient() && (product_flux.is_none() || nonlocal.is_some()) {
        grid_xc::subtract_divergence(
            &mut Stencil(grid),
            flux.as_slice(),
            2,
            n,
            potentials.as_mut_slice(),
            work.as_mut_slice(),
        )?;
    }
    Ok(Xc {
        energy: energy * grid.index.dv() + nonlocal.map_or(0., |v| v.energy),
        potentials,
        tau_potentials,
        gradient_potentials: product_flux,
    })
}
