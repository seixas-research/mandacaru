//! Float32 with an exponent of its own, for the point functions whose float32 evaluation passes
//! the float32 range on the way to a result that does not.
//!
//! A [`Wide`] is `m 2^e`: a float32 mantissa `m` in `[0.5, 1)` (or a zero, an infinity, a NaN)
//! and an integer exponent `e`. Its products, quotients and sums round the mantissa as float32
//! rounds the number, so they are float32's own operations, rounding for rounding, wherever
//! float32 has the range; an elementary function takes float32's own value wherever its argument
//! and its value lie inside the float32 range, and an exact reduction of the exponent outside it.
//! Nothing here is float64: the only wider numbers are the integer exponents.
//!
//! The chain rule of a thin density's kernel forms powers like `(d s^2 / d sigma)^2 ~
//! n^(-16/3)` and `(A t^2)^2` of a steep gradient's PBE correlation, which pass the largest
//! float32 while the partial they make fits; the float32 point functions evaluate in [`Wide`]
//! when their float32 evaluation is not finite, and round the result back ([`Wide::value`],
//! [`Wide::partial`]).
use super::ad::Scalar;
use std::f32::consts::{FRAC_PI_2, LN_2, LOG2_E, PI};
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Wide {
    m: f32,
    e: i32,
}

/// `2^k` for `k` in the normal float32 exponents `[-126, 127]`.
fn power_of_two(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

/// `x 2^k`, by steps that each stay inside the normal exponents (exact unless the result is
/// subnormal, where it rounds once as float32 does).
fn scale(mut x: f32, mut k: i32) -> f32 {
    while k > 127 {
        x *= power_of_two(127);
        k -= 127;
    }
    while k < -126 {
        x *= power_of_two(-126);
        k += 126;
    }
    x * power_of_two(k)
}

/// Exponent distance beyond which the smaller addend is under half a rounding of the larger, so
/// float32's sum is the larger one.
const SPAN: i32 = 26;

impl Wide {
    /// `m 2^e`, with the mantissa brought into `[0.5, 1)`.
    fn new(m: f32, e: i32) -> Self {
        if m == 0. || !m.is_finite() {
            return Self { m, e: 0 };
        }
        let (m, e) = if m.abs() < f32::MIN_POSITIVE {
            (m * power_of_two(24), e - 24)
        } else {
            (m, e)
        };
        let bits = m.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32;
        Self {
            m: f32::from_bits((bits & 0x807f_ffff) | (126 << 23)),
            e: e.saturating_add(exponent - 126),
        }
    }
    /// The float32 `x`, exactly.
    pub(crate) fn of(x: f32) -> Self {
        Self::new(x, 0)
    }
    /// The float32 nearest `self`: an infinity past the largest float32, zero below the
    /// smallest.
    fn narrow(self) -> f32 {
        if self.m == 0. || !self.m.is_finite() {
            self.m
        } else if self.e > 129 {
            self.m * f32::INFINITY
        } else if self.e < -151 {
            self.m * 0.
        } else {
            scale(self.m, self.e)
        }
    }
    /// A value or a first partial in float32: `None` past the float32 range, where it has no
    /// float32 value.
    pub(crate) fn value(self) -> Option<f32> {
        let x = self.narrow();
        (x.is_finite() || !self.m.is_finite()).then_some(x)
    }
    /// A second or third partial in float32: one past the float32 range has no value in it and is
    /// dropped (zero), as the gradient terms of a point below the weight cutoff are.
    pub(crate) fn partial(self) -> f32 {
        let x = self.narrow();
        if self.m.is_finite() && !x.is_finite() {
            0.
        } else {
            x
        }
    }
    /// `self` as a float32 that keeps its value, when it has one.
    fn inside(self) -> Option<f32> {
        let x = self.narrow();
        (x.is_normal() || (x == 0. && self.m == 0.)).then_some(x)
    }
    /// A float32 result `y` of an elementary function, when it lies inside the float32 range.
    fn kept(y: f32) -> Option<Self> {
        (y.is_normal() || y == 0. || y.is_nan()).then(|| Self::of(y))
    }
    fn sign(self) -> f32 {
        if self.m < 0. {
            -1.
        } else {
            1.
        }
    }
}

impl Add for Wide {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        if b.m == 0. {
            return self;
        }
        if self.m == 0. {
            return b;
        }
        if !self.m.is_finite() || !b.m.is_finite() {
            return Self::of(self.m + b.m);
        }
        let (a, b) = if self.e >= b.e { (self, b) } else { (b, self) };
        let distance = a.e - b.e;
        if distance > SPAN {
            return a;
        }
        Self::new(a.m + b.m * power_of_two(-distance), a.e)
    }
}
impl Sub for Wide {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + -b
    }
}
impl Neg for Wide {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }
}
impl Mul for Wide {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self::new(self.m * b.m, self.e.saturating_add(b.e))
    }
}
impl Div for Wide {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        Self::new(self.m / b.m, self.e.saturating_sub(b.e))
    }
}

impl Scalar for Wide {
    const POLARIZATION_GAP: f64 = <f32 as Scalar>::POLARIZATION_GAP;
    const GRADIENT_FLOOR: f64 = <f32 as Scalar>::GRADIENT_FLOOR;
    /// The range is float64's: none.
    const META_DENSITY_FLOOR: f64 = <f64 as Scalar>::META_DENSITY_FLOOR;
    const ROUNDING: f64 = <f32 as Scalar>::ROUNDING;
    const QUADRATURE_ABSOLUTE: f64 = <f32 as Scalar>::QUADRATURE_ABSOLUTE;
    const QUADRATURE_RELATIVE: f64 = <f32 as Scalar>::QUADRATURE_RELATIVE;
    /// No power the point functions form passes this range, so they take their direct forms.
    const LARGEST: f64 = f64::MAX;
    fn constant(v: f64) -> Self {
        Self::of(v as f32)
    }
    fn re(self) -> f64 {
        f64::from(self.m) * 2f64.powi(self.e)
    }
    fn powf(self, p: f64) -> Self {
        let q = p as f32;
        if let Some(y) = self.inside().and_then(|x| Self::kept(x.powf(q))) {
            return y;
        }
        if self.m <= 0. || !self.m.is_finite() {
            return Self::of(self.narrow().powf(q));
        }
        // `m^p 2^(e p)`, with `2^(e p)` split into its integer and fractional exponents.
        let t = self.e as f32 * q;
        let whole = t.floor();
        let fraction = t - whole;
        let whole = if whole.abs() < 2e9 {
            whole as i32
        } else {
            whole.signum() as i32 * 2_000_000_000
        };
        let m = Self::of(self.m.powf(q) * fraction.exp2());
        Self::new(m.m, m.e.saturating_add(whole))
    }
    fn ln(self) -> Self {
        if self.m <= 0. || !self.m.is_finite() {
            return Self::of(self.m.ln());
        }
        Self::of(self.m.ln() + self.e as f32 * LN_2)
    }
    fn ln_1p(self) -> Self {
        if self.m == 0. || self.e < -30 {
            return self;
        }
        if self.e > 30 {
            return self.ln();
        }
        Self::of(self.narrow().ln_1p())
    }
    fn exp_m1(self) -> Self {
        if self.m == 0. || self.e < -30 {
            return self;
        }
        let x = self.narrow();
        if x > 80. {
            return self.exp();
        }
        Self::of(x.exp_m1())
    }
    fn exp(self) -> Self {
        let x = self.narrow();
        if let Some(y) = Self::kept(x.exp()) {
            return y;
        }
        if !x.is_finite() {
            return Self::of(x.exp());
        }
        // `exp(r) 2^k` with `x = k ln 2 + r`, `ln 2` split in two so that `k ln 2` is exact.
        const LN_2_HIGH: f32 = 0.693_145_75;
        const LN_2_LOW: f32 = 1.428_606_8e-6;
        let k = (x * LOG2_E).round();
        let r = (x - k * LN_2_HIGH) - k * LN_2_LOW;
        let m = Self::of(r.exp());
        Self::new(m.m, m.e.saturating_add(k as i32))
    }
    fn recip(self) -> Self {
        Self::new(1. / self.m, self.e.saturating_neg())
    }
    fn sqrt(self) -> Self {
        if self.m <= 0. || !self.m.is_finite() {
            return Self::of(self.m.sqrt());
        }
        if self.e % 2 == 0 {
            Self::new(self.m.sqrt(), self.e / 2)
        } else {
            Self::new((2. * self.m).sqrt(), (self.e - 1) / 2)
        }
    }
    fn asinh(self) -> Self {
        if self.m == 0. || self.e < -30 {
            return self;
        }
        if !self.m.is_finite() {
            return Self::of(self.m.asinh());
        }
        if self.e > 30 {
            // `ln(2 |x|)`: `1 / (4 x^2)` is below the rounding.
            let magnitude = Self::new(self.m.abs(), self.e.saturating_add(1)).ln();
            return Self::of(self.sign()) * magnitude;
        }
        Self::of(self.narrow().asinh())
    }
    fn atan(self) -> Self {
        if self.m == 0. || self.e < -30 {
            return self;
        }
        if self.e > 30 {
            return Self::of(self.sign() * FRAC_PI_2) - self.recip();
        }
        Self::of(self.narrow().atan())
    }
    fn erfc(self) -> Self {
        if self.re() > 9. {
            return self.erfcx() * (-(self * self)).exp();
        }
        Self::of(libm::erfcf(self.narrow()))
    }
    fn tanh(self) -> Self {
        if self.e > 5 {
            return Self::of(self.sign());
        }
        Self::of(self.narrow().tanh())
    }
    fn erfcx(self) -> Self {
        let x = self.re();
        if x > 9. {
            // `exp(x^2) erfc(x) = (1 - 1/(2x^2) + 3/(4x^4) - 15/(8x^6)) / (x sqrt(pi))`, to a
            // rounding at `x = 9`.
            let u = (self * self).recip();
            let series =
                Self::of(1.) + u * (Self::of(-0.5) + u * (Self::of(0.75) + u * Self::of(-1.875)));
            return series / (self * Self::of(PI.sqrt()));
        }
        if x < -9. {
            return Self::of(2.) * (self * self).exp();
        }
        let v = self.narrow();
        Self::of((v * v).exp() * libm::erfcf(v))
    }
}
