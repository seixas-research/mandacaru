use super::{dot, CollinearPoint, FLOOR};
use crate::frame_clamp::Clamp;
use crate::xc::Taylor2;
use mandacaru_math::Result;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The partials and the matrix of second partials of the point function, in some arithmetic.
pub(super) type Second<S> = ([S; 5], [[S; 5]; 5]);

/// The arithmetic the layer is written in: `f64` for the partials, [`Dual`] for their
/// directional derivative (the kernel), [`Taylor2`] for their second derivative along a change
/// (the second change).
pub(super) trait Real:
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
    /// `max(x, 0)` of a frame density with the indicator of its unclamped branch: below zero by
    /// more than `noise` the value and every slope are zero (indicator 0); within `noise` of zero,
    /// on either side, the value is exactly zero and the slopes stay (indicator 1), as that is the
    /// rounding of a nonnegative quantity (`Clamp::of_density`).
    fn clamp_density(self, noise: f64) -> (Self, f64);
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
    fn clamp_density(self, noise: f64) -> (Self, f64) {
        let clamp = Clamp::of_density(self, noise);
        (
            if clamp == Clamp::Open { self } else { 0. },
            clamp.indicator(),
        )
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
pub(super) struct Dual {
    pub(super) v: f64,
    pub(super) t: f64,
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
    fn clamp_density(self, noise: f64) -> (Self, f64) {
        let clamp = Clamp::of_density(self.v, noise);
        let kept = match clamp {
            Clamp::Open => self,
            Clamp::Rounded => Self { v: 0., t: self.t },
            Clamp::Cut => Self::constant(0.),
        };
        (kept, clamp.indicator())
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
    fn clamp_density(self, noise: f64) -> (Self, f64) {
        let clamp = Clamp::of_density(self.c[0], noise);
        let kept = match clamp {
            Clamp::Open => self,
            Clamp::Rounded => Self::new([0., self.c[1], self.c[2]]),
            Clamp::Cut => Self::constant(0.),
        };
        (kept, clamp.indicator())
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
