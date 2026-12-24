//! A power series in one variable to order four: the arithmetic the hole model is differentiated
//! in at one point, `value + c1 t + .. + c4 t^4`. Along a direction of the `(rho, sigma)` plane
//! the series of the hole holds the homogeneous polynomials of its Taylor tensor evaluated on the
//! direction ([`super::hole_channel`] reads them back).
use super::hole_series::Plain;
use super::*;
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug)]
pub(super) struct Series<B> {
    c: [B; 5],
}

impl<B: Plain> Series<B> {
    pub(super) fn from_coefficients(c: [B; 5]) -> Self {
        Self { c }
    }
    pub(super) fn coefficients(self) -> [B; 5] {
        self.c
    }
    fn zero() -> B {
        B::constant(0.)
    }
    /// The series `e` of `exp` from the recurrence `n e_n = sum k a_k e_{n-k}`, `e_0` given.
    fn exp_from(self, e0: B) -> Self {
        let mut e = [Self::zero(); 5];
        e[0] = e0;
        for n in 1..5 {
            let mut s = Self::zero();
            for k in 1..=n {
                s = s + B::constant(k as f64) * self.c[k] * e[n - k];
            }
            e[n] = s / B::constant(n as f64);
        }
        Self { c: e }
    }
    /// The series `b` with `b' = a' g` and `b_0` given: `n b_n = sum k a_k g_{n-k}`.
    fn integrate(self, b0: B, g: Self) -> Self {
        let mut b = [Self::zero(); 5];
        b[0] = b0;
        for n in 1..5 {
            let mut s = Self::zero();
            for k in 1..=n {
                s = s + B::constant(k as f64) * self.c[k] * g.c[n - k];
            }
            b[n] = s / B::constant(n as f64);
        }
        Self { c: b }
    }
    /// `ln` of the series whose leading coefficient is `base` (and whose logarithm's is `l0`):
    /// `a b' = a'`.
    fn log_with(self, base: B, l0: B) -> Self {
        let mut l = [Self::zero(); 5];
        l[0] = l0;
        for n in 1..5 {
            let mut s = Self::zero();
            for k in 1..n {
                s = s + B::constant(k as f64) * l[k] * self.c[n - k];
            }
            l[n] = (self.c[n] - s / B::constant(n as f64)) / base;
        }
        Self { c: l }
    }
    fn pow(self, p: f64) -> Self {
        let mut b = [Self::zero(); 5];
        b[0] = self.c[0].powf(p);
        for n in 1..5 {
            let mut s = Self::zero();
            for k in 1..=n {
                s = s + B::constant(p * k as f64 - (n - k) as f64) * self.c[k] * b[n - k];
            }
            b[n] = s / (B::constant(n as f64) * self.c[0]);
        }
        Self { c: b }
    }
}

impl<B: Plain> Add for Series<B> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] + o.c[i]),
        }
    }
}
impl<B: Plain> Sub for Series<B> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| self.c[i] - o.c[i]),
        }
    }
}
impl<B: Plain> Neg for Series<B> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            c: self.c.map(|x| -x),
        }
    }
}
impl<B: Plain> Mul for Series<B> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            c: std::array::from_fn(|n| {
                (0..=n).fold(Self::zero(), |s, k| s + self.c[k] * o.c[n - k])
            }),
        }
    }
}
impl<B: Plain> Div for Series<B> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let mut q = [Self::zero(); 5];
        for n in 0..5 {
            let mut s = self.c[n];
            for k in 1..=n {
                s = s - o.c[k] * q[n - k];
            }
            q[n] = s / o.c[0];
        }
        Self { c: q }
    }
}

impl<B: Plain> Scalar for Series<B> {
    const POLARIZATION_GAP: f64 = B::POLARIZATION_GAP;
    const GRADIENT_FLOOR: f64 = B::GRADIENT_FLOOR;
    const META_DENSITY_FLOOR: f64 = B::META_DENSITY_FLOOR;
    const ROUNDING: f64 = B::ROUNDING;
    const QUADRATURE_ABSOLUTE: f64 = B::QUADRATURE_ABSOLUTE;
    const QUADRATURE_RELATIVE: f64 = B::QUADRATURE_RELATIVE;
    const LARGEST: f64 = B::LARGEST;
    fn constant(v: f64) -> Self {
        let mut c = [Self::zero(); 5];
        c[0] = B::constant(v);
        Self { c }
    }
    fn re(self) -> f64 {
        self.c[0].re()
    }
    fn powf(self, p: f64) -> Self {
        self.pow(p)
    }
    fn ln(self) -> Self {
        self.log_with(self.c[0], self.c[0].ln())
    }
    fn ln_1p(self) -> Self {
        self.log_with(B::constant(1.) + self.c[0], self.c[0].ln_1p())
    }
    fn exp_m1(self) -> Self {
        let mut e = self.exp_from(self.c[0].exp());
        e.c[0] = self.c[0].exp_m1();
        e
    }
    fn exp(self) -> Self {
        self.exp_from(self.c[0].exp())
    }
    fn recip(self) -> Self {
        Self::constant(1.) / self
    }
    fn sqrt(self) -> Self {
        self.pow(0.5)
    }
    fn asinh(self) -> Self {
        let s = (Self::constant(1.) + self * self).pow(-0.5);
        self.integrate(self.c[0].asinh(), s)
    }
    fn atan(self) -> Self {
        let g = (Self::constant(1.) + self * self).recip();
        self.integrate(self.c[0].atan(), g)
    }
    fn erfc(self) -> Self {
        let w = (-(self * self)).exp();
        let g = Self::constant(-2. / PI.sqrt()) * w;
        self.integrate(self.c[0].erfc(), g)
    }
    fn tanh(self) -> Self {
        let mut b = [Self::zero(); 5];
        b[0] = self.c[0].tanh();
        let mut g = [Self::zero(); 5];
        g[0] = B::constant(1.) - b[0] * b[0];
        for n in 1..5 {
            let mut s = Self::zero();
            for k in 1..=n {
                s = s + B::constant(k as f64) * self.c[k] * g[n - k];
            }
            b[n] = s / B::constant(n as f64);
            let square = (0..=n).fold(Self::zero(), |t, k| t + b[k] * b[n - k]);
            g[n] = -square;
        }
        Self { c: b }
    }
    fn erfcx(self) -> Self {
        let mut b = [Self::zero(); 5];
        b[0] = self.c[0].erfcx();
        let two = B::constant(2.);
        let offset = B::constant(2. / PI.sqrt());
        for n in 1..5 {
            // `m = 2 a b - 2 / sqrt(pi)`; its coefficient `n - 1` needs `b` up to `n - 1`.
            let m = |i: usize| {
                let mut s = (0..=i).fold(Self::zero(), |t, k| t + self.c[k] * b[i - k]);
                s = two * s;
                if i == 0 {
                    s = s - offset;
                }
                s
            };
            let mut s = Self::zero();
            for k in 1..=n {
                s = s + B::constant(k as f64) * self.c[k] * m(n - k);
            }
            b[n] = s / B::constant(n as f64);
        }
        Self { c: b }
    }
}
