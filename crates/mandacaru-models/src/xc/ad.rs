use std::f64::consts::PI;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The arithmetic a [`Jet`] carries its value and slopes in: `f64` for the potential, and a
/// `Jet<f64>` itself for the second derivatives of the kernel (forward over forward), so the
/// functionals below are written once for both.
pub trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// How far inside `|z| = 1` the spin polarization of a functional is held, so that the
    /// powers `(1 -+ z)^p` of a fully polarized point keep a finite slope: the smallest gap the
    /// arithmetic resolves (`1e-12` in float64, 2^-23 in float32).
    const POLARIZATION_GAP: f64;
    /// The floor of a reduced density gradient below which the exchange enhancement's
    /// `exp(-c / p^(1/4))` is replaced by its exact limit zero (`1e-30` in float64, `1e-12` in
    /// float32, where `p^(-5/4)` of the floor stays under the largest finite number).
    const GRADIENT_FLOOR: f64;
    /// The spin density below which a radial meta-GGA evaluation (`spherical`) takes the point as
    /// empty; 0 for none. In the far tail of an atom the reduced gradient `sigma / rho^(8/3)` is of
    /// order `rho^(-2/3)`, and the powers of it that the functional forms take (`p^6` and beyond)
    /// leave the range of float32 (3e38) at about 1e-12 (a non-finite far-tail value of the
    /// reference spheres of a float32 molecule): 1e-9 there; float64's range (1e308) needs none.
    const META_DENSITY_FLOOR: f64;
    /// The relative rounding of one operation, which bounds how negative a contraction assembled
    /// from three rounded products may come out.
    const ROUNDING: f64;
    /// The absolute and relative agreement of the coarse and the fine Gauss rule of the screened
    /// exchange hole at which a panel is accepted: a few thousand and a few hundred thousand
    /// roundings in float64 (`1e-12`, `1e-10`), a few roundings above the sum of 32 terms in
    /// float32, which cannot agree more closely than it rounds.
    const QUADRATURE_ABSOLUTE: f64;
    const QUADRATURE_RELATIVE: f64;
    /// The largest finite number of the arithmetic (`f64::MAX`, `f32::MAX`): an expression whose
    /// direct form forms a power beyond it takes an equal form that does not.
    const LARGEST: f64;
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
    fn atan(self) -> Self;
    fn erfc(self) -> Self;
    fn tanh(self) -> Self;
    /// `exp(x^2) erfc(x)`.
    fn erfcx(self) -> Self;
}
impl Scalar for f32 {
    const POLARIZATION_GAP: f64 = 1.1920929e-7;
    const GRADIENT_FLOOR: f64 = 1e-12;
    const META_DENSITY_FLOOR: f64 = 1e-9;
    const ROUNDING: f64 = f32::EPSILON as f64;
    const QUADRATURE_ABSOLUTE: f64 = 1e-6;
    const QUADRATURE_RELATIVE: f64 = 3e-6;
    const LARGEST: f64 = f32::MAX as f64;
    fn constant(v: f64) -> Self {
        v as f32
    }
    fn re(self) -> f64 {
        f64::from(self)
    }
    fn powf(self, p: f64) -> Self {
        f32::powf(self, p as f32)
    }
    fn ln(self) -> Self {
        f32::ln(self)
    }
    fn ln_1p(self) -> Self {
        f32::ln_1p(self)
    }
    fn exp_m1(self) -> Self {
        f32::exp_m1(self)
    }
    fn exp(self) -> Self {
        f32::exp(self)
    }
    fn recip(self) -> Self {
        f32::recip(self)
    }
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    fn asinh(self) -> Self {
        f32::asinh(self)
    }
    fn atan(self) -> Self {
        f32::atan(self)
    }
    fn erfc(self) -> Self {
        libm::erfcf(self)
    }
    fn tanh(self) -> Self {
        f32::tanh(self)
    }
    fn erfcx(self) -> Self {
        (self * self).exp() * libm::erfcf(self)
    }
}
impl Scalar for f64 {
    const POLARIZATION_GAP: f64 = 1e-12;
    const GRADIENT_FLOOR: f64 = 1e-30;
    const META_DENSITY_FLOOR: f64 = 0.;
    const ROUNDING: f64 = f64::EPSILON;
    const QUADRATURE_ABSOLUTE: f64 = 1e-12;
    const QUADRATURE_RELATIVE: f64 = 1e-10;
    const LARGEST: f64 = f64::MAX;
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
    fn atan(self) -> Self {
        f64::atan(self)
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
impl<S: Scalar, const N: usize> Scalar for Jet<S, N> {
    const POLARIZATION_GAP: f64 = S::POLARIZATION_GAP;
    const GRADIENT_FLOOR: f64 = S::GRADIENT_FLOOR;
    const META_DENSITY_FLOOR: f64 = S::META_DENSITY_FLOOR;
    const ROUNDING: f64 = S::ROUNDING;
    const QUADRATURE_ABSOLUTE: f64 = S::QUADRATURE_ABSOLUTE;
    const QUADRATURE_RELATIVE: f64 = S::QUADRATURE_RELATIVE;
    const LARGEST: f64 = S::LARGEST;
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
    fn atan(self) -> Self {
        self.unary(self.v.atan(), (S::constant(1.) + self.v * self.v).recip())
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

/// The tangents the variables of one point are seeded with in a forward derivative: `1` in an
/// arithmetic with the range of float64; in float32, the power of two nearest `n^p` for the
/// point's total density `n` and the variable's power `p`. A partial of a thin density is a large
/// power of `n` (`d^2 f / d sigma^2 ~ n^(-11/3)`) that the chain rule forms from larger ones
/// (`(d s^2 / d sigma)^2 ~ n^(-16/3)`), which overflow float32 from `n ~ 1e-7` although the
/// partial itself fits; a seed `c_i` carries every tangent of its variable scaled by `c_i`, and
/// [`unseed`] divides it out. A seed of the variable's own size (`n^(8/3)` for a contraction)
/// cures the overflow but sends a product of seeds (`n^(11/3)` for a density and a contraction)
/// below the smallest normal float32 before it meets the large factor it multiplies, which
/// silently changes the partial; the powers the callers pass sit between the two. A power of two
/// scales a tangent exactly, so the result is the one of unit seeds wherever that one is finite.
pub(crate) fn tangent_seeds<S: Scalar, const N: usize>(n: f64, powers: [f64; N]) -> [f64; N] {
    if S::LARGEST >= f64::MAX || !n.is_finite() || n <= 0. {
        return [1.; N];
    }
    powers.map(|p| 2f64.powi((p * n.log2()).round().clamp(-100., 100.) as i32))
}
/// A partial computed from seeded tangents, with the seed of one of its variables divided out.
pub(crate) fn unseed<S: Scalar>(x: S, seed: f64) -> S {
    if seed == 1. {
        x
    } else {
        x * S::constant(1. / seed)
    }
}
/// A second or third partial with the seeds of its variables divided out in turn. A partial
/// whose seeded value is finite but whose own value passes the largest finite number of the
/// arithmetic has no value in it, and is dropped (zero), as the gradient terms of a point below
/// the weight cutoff are: in float32 these are mostly partials in the gradient contractions of
/// a thin density (`d^2 f / d sigma^2 ~ n^(-11/3)`, a spin channel's `n_s^(-4)`, below a few
/// 1e-10 in total or 2e-11 in a channel). Unit seeds (float64) divide nothing and drop nothing.
pub(crate) fn unseed_partial<S: Scalar>(x: S, seeds: &[f64]) -> S {
    let value = seeds.iter().fold(x, |v, &c| unseed(v, c));
    if x.re().is_finite() && !value.re().is_finite() {
        S::constant(0.)
    } else {
        value
    }
}

/// A value along a curve `x(t)` to second order: `c[0] + c[1] t + c[2] t^2`. Evaluating a
/// functional's [`Jet`] on it gives its partials along the curve, so the `t^2` coefficient of the
/// potential at `n + t dn` is half the third derivative of the energy contracted twice with `dn`
/// (the excited-state gradient's third-order term), from the same expression as the potential.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taylor2<T = f64> {
    pub(crate) c: [T; 3],
}
impl<T: Scalar> Taylor2<T> {
    pub(crate) fn new(c: [T; 3]) -> Self {
        Self { c }
    }
    /// `g(a(t))` from `g`, `g'` and `g''` at `a(0)`. A coefficient of `a` that is zero takes
    /// no part, whatever the derivative it multiplies, as in a nested forward derivative: `t^p`
    /// at `t = 0` along a curve that does not move has no change, not `0 * inf`.
    pub(super) fn unary(self, g0: T, g1: T, g2: T) -> Self {
        let [_, a1, a2] = self.c;
        let zero = T::constant(0.);
        let times = |g: T, a: T| if a.re() == 0. { zero } else { g * a };
        Self {
            c: [
                g0,
                times(g1, a1),
                times(g1, a2) + times(T::constant(0.5) * g2 * a1, a1),
            ],
        }
    }
}
impl<T: Scalar> Add for Taylor2<T> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] + b.c[i]),
        }
    }
}
impl<T: Scalar> Sub for Taylor2<T> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] - b.c[i]),
        }
    }
}
impl<T: Scalar> Neg for Taylor2<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            c: self.c.map(|v| -v),
        }
    }
}
impl<T: Scalar> Mul for Taylor2<T> {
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
impl<T: Scalar> Div for Taylor2<T> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let (a, b) = (self.c, b.c);
        let q0 = a[0] / b[0];
        let q1 = (a[1] - q0 * b[1]) / b[0];
        let q2 = (a[2] - q0 * b[2] - q1 * b[1]) / b[0];
        Self { c: [q0, q1, q2] }
    }
}
impl<T: Scalar> Scalar for Taylor2<T> {
    const POLARIZATION_GAP: f64 = T::POLARIZATION_GAP;
    const GRADIENT_FLOOR: f64 = T::GRADIENT_FLOOR;
    const META_DENSITY_FLOOR: f64 = T::META_DENSITY_FLOOR;
    const ROUNDING: f64 = T::ROUNDING;
    const QUADRATURE_ABSOLUTE: f64 = T::QUADRATURE_ABSOLUTE;
    const QUADRATURE_RELATIVE: f64 = T::QUADRATURE_RELATIVE;
    const LARGEST: f64 = T::LARGEST;
    fn constant(v: f64) -> Self {
        Self {
            c: [T::constant(v), T::constant(0.), T::constant(0.)],
        }
    }
    fn re(self) -> f64 {
        self.c[0].re()
    }
    fn powf(self, p: f64) -> Self {
        let a = self.c[0];
        if T::LARGEST < f64::MAX {
            // `a^p (1 + p r1 t + (p r2 + p (p - 1) r1^2 / 2) t^2)` with `r_k = a_k / a`: the
            // same series without `a^(p - 2)`, which passes the largest float32 at a small `a`
            // and a negative `p` although the series itself fits (LYP's `rho^(-11/3)` under the
            // two forward levels of the curve Hessian). Float64 keeps the direct form.
            let [_, a1, a2] = self.c;
            let zero = T::constant(0.);
            let value = a.powf(p);
            let r1 = if a1.re() == 0. { zero } else { a1 / a };
            let r2 = if a2.re() == 0. { zero } else { a2 / a };
            let pc = T::constant(p);
            return Self {
                c: [
                    value,
                    value * (pc * r1),
                    value * (pc * r2 + T::constant(0.5 * p * (p - 1.)) * r1 * r1),
                ],
            };
        }
        self.unary(
            a.powf(p),
            T::constant(p) * a.powf(p - 1.),
            T::constant(p * (p - 1.)) * a.powf(p - 2.),
        )
    }
    fn ln(self) -> Self {
        let a = self.c[0];
        self.unary(a.ln(), T::constant(1.) / a, T::constant(-1.) / (a * a))
    }
    fn ln_1p(self) -> Self {
        let a = self.c[0];
        let b = T::constant(1.) + a;
        self.unary(a.ln_1p(), T::constant(1.) / b, T::constant(-1.) / (b * b))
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
        self.unary(
            T::constant(1.) / a,
            T::constant(-1.) / (a * a),
            T::constant(2.) / (a * a * a),
        )
    }
    fn sqrt(self) -> Self {
        let a = self.c[0];
        let r = a.sqrt();
        self.unary(r, T::constant(0.5) / r, T::constant(-0.25) / (r * a))
    }
    fn asinh(self) -> Self {
        let a = self.c[0];
        let q = T::constant(1.) + a * a;
        self.unary(a.asinh(), T::constant(1.) / q.sqrt(), -a / (q * q.sqrt()))
    }
    fn atan(self) -> Self {
        let a = self.c[0];
        let q = T::constant(1.) + a * a;
        self.unary(a.atan(), q.recip(), T::constant(-2.) * a / (q * q))
    }
    fn erfc(self) -> Self {
        let a = self.c[0];
        let g = (-a * a).exp() * T::constant(2.) / T::constant(PI.sqrt());
        self.unary(a.erfc(), -g, T::constant(2.) * a * g)
    }
    fn tanh(self) -> Self {
        let t = self.c[0].tanh();
        let d = T::constant(1.) - t * t;
        self.unary(t, d, T::constant(-2.) * t * d)
    }
    fn erfcx(self) -> Self {
        let a = self.c[0];
        let e = Scalar::erfcx(a);
        let first = T::constant(2.) * a * e - T::constant(2. / PI.sqrt());
        self.unary(e, first, T::constant(2.) * e + T::constant(2.) * a * first)
    }
}

/// A value and its first derivatives along the seven XC variables
/// `(n_up, n_dn, s_uu, s_ud, s_dd, tau_up, tau_dn)`; a density-only or gradient functional carries
/// the first five alone (`N = 5`), each derivative being formed by the same operations at either
/// width.
#[derive(Clone, Copy)]
pub(crate) struct Jet<S = f64, const N: usize = 7> {
    pub(super) v: S,
    pub(super) d: [S; N],
}
impl<S: Scalar, const N: usize> Jet<S, N> {
    pub(super) fn c(v: f64) -> Self {
        Self {
            v: S::constant(v),
            d: [S::constant(0.); N],
        }
    }
    pub(super) fn variable(v: S, axis: usize) -> Self {
        let mut out = Self {
            v,
            d: [S::constant(0.); N],
        };
        out.d[axis] = S::constant(1.);
        out
    }
    /// [`Self::variable`] with the tangent `seed` in place of `1` ([`tangent_seeds`]).
    pub(super) fn seeded(v: S, axis: usize, seed: f64) -> Self {
        let mut out = Self {
            v,
            d: [S::constant(0.); N],
        };
        out.d[axis] = S::constant(seed);
        out
    }
    pub(super) fn re(self) -> f64 {
        self.v.re()
    }
    pub(super) fn unary(self, v: S, derivative: S) -> Self {
        Self {
            v,
            d: self.d.map(|d| d * derivative),
        }
    }
    pub(super) fn pow(self, p: f64) -> Self {
        self.unary(self.v.powf(p), S::constant(p) * self.v.powf(p - 1.))
    }
    pub(super) fn ln(self) -> Self {
        self.unary(self.v.ln(), self.v.recip())
    }
    pub(super) fn ln1p(self) -> Self {
        self.unary(self.v.ln_1p(), (S::constant(1.) + self.v).recip())
    }
    pub(super) fn expm1(self) -> Self {
        self.unary(self.v.exp_m1(), self.v.exp())
    }
    pub(super) fn exp(self) -> Self {
        self.unary(self.v.exp(), self.v.exp())
    }
    pub(super) fn erfc(self) -> Self {
        self.unary(
            self.v.erfc(),
            S::constant(-2. / PI.sqrt()) * (-self.v * self.v).exp(),
        )
    }
    pub(super) fn tanh(self) -> Self {
        let v = self.v.tanh();
        self.unary(v, S::constant(1.) - v * v)
    }
}

impl<S: Scalar, const N: usize> Add for Jet<S, N> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            v: self.v + b.v,
            d: std::array::from_fn(|i| self.d[i] + b.d[i]),
        }
    }
}
impl<S: Scalar, const N: usize> Neg for Jet<S, N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(-self.v, S::constant(-1.))
    }
}
impl<S: Scalar, const N: usize> Sub for Jet<S, N> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + -b
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl<S: Scalar, const N: usize> Mul for Jet<S, N> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            v: self.v * b.v,
            d: std::array::from_fn(|i| self.d[i] * b.v + self.v * b.d[i]),
        }
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl<S: Scalar, const N: usize> Div for Jet<S, N> {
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
    impl<S: Scalar, const N: usize> $trait<f64> for Jet<S, N> {type Output=Self;fn $method(self,b:f64)->Self {self $op Self::c(b)}}
    impl<S: Scalar, const N: usize> $trait<Jet<S, N>> for f64 {type Output=Jet<S, N>;fn $method(self,b:Jet<S, N>)->Jet<S, N> {Jet::c(self) $op b}}
};}
scalar_ops!(Add,add,+);
scalar_ops!(Sub,sub,-);
scalar_ops!(Mul,mul,*);
scalar_ops!(Div,div,/);
