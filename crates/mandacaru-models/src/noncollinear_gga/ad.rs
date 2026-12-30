use super::{dot, CollinearPoint};
use crate::frame_clamp::Clamp;
use crate::grid_xc::GridReal;
use crate::xc::{Scalar, Taylor2};
use mandacaru_math::Result;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A literal of an algorithm, rounded once to the base type.
pub(super) fn lit<T: GridReal>(v: f64) -> T {
    <T as mandacaru_math::Real>::constant(v)
}

/// The partials and the matrix of second partials of the point function, in some arithmetic.
pub(super) type Second<S> = ([S; 5], [[S; 5]; 5]);

/// The arithmetic the layer is written in: the base type itself (`f64` or `f32`) for the partials,
/// [`Dual`] for their directional derivative (the kernel), [`Taylor2`] for their second derivative
/// along a change (the second change). Every one of them carries its numbers in [`Self::Base`], so
/// a float32 reduction holds no float64.
pub(super) trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The real type of the numbers: `f64` or `f32`.
    type Base: GridReal;
    /// A literal of the algorithm, rounded once to the base type.
    fn constant(v: f64) -> Self;
    /// A base number as a quantity with no slope.
    fn of_base(v: Self::Base) -> Self;
    fn re(self) -> Self::Base;
    /// The quantity times a literal.
    fn scale(self, k: f64) -> Self;
    /// The quantity times a base number.
    fn scale_by(self, k: Self::Base) -> Self;
    /// `|v|`, with a zero slope at a zero vector for [`Dual`] (an even function of its root has no
    /// slope there), and the series of `t |v1 + t v2|` for a [`Taylor2`] vector that starts at zero.
    fn norm3(v: [Self; 3]) -> Self;
    /// Whether the value and every slope are zero.
    fn is_zero(self) -> bool;
    /// The quantity as the corner terms of the first-order kernel see it: the value alone for
    /// [`Dual`] (those terms are constants), itself for the base types and [`Taylor2`].
    fn fixed(self) -> Self;
    /// `max(x, 0)` of a frame density with the indicator of its unclamped branch: below zero by
    /// more than `noise` the value and every slope are zero (indicator 0); within `noise` of zero,
    /// on either side, the value is exactly zero and the slopes stay (indicator 1), as that is the
    /// rounding of a nonnegative quantity (`Clamp::of_density`).
    fn clamp_density(self, noise: Self::Base) -> (Self, Self::Base);
    fn clamp_unit(self) -> Self;
    /// The point function and its five partials at `x`, in this arithmetic.
    fn lift<P: CollinearPoint<Self::Base>>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])>;
    /// The partials and the second partials at `x`: values for the base types and [`Dual`] (whose
    /// slopes they do not carry), series along the curve for [`Taylor2`].
    fn hess<P: CollinearPoint<Self::Base>>(point: &P, x: [Self; 5]) -> Result<Second<Self>>;
    /// `a^T (dH / d dir) b`, the derivative of the second partials at `x` along the direction
    /// `dir` of the five arguments: zero for the base types and [`Dual`], whose corner terms it
    /// multiplies by a quantity of second order.
    fn third<P: CollinearPoint<Self::Base>>(
        point: &P,
        x: [Self::Base; 5],
        dir: [Self::Base; 5],
        a: [Self::Base; 5],
        b: [Self::Base; 5],
    ) -> Result<Self>;
}

impl<T: GridReal> Real for T {
    type Base = T;
    fn constant(v: f64) -> Self {
        lit(v)
    }
    fn of_base(v: T) -> Self {
        v
    }
    fn re(self) -> T {
        self
    }
    fn scale(self, k: f64) -> Self {
        self * lit::<T>(k)
    }
    fn scale_by(self, k: T) -> Self {
        self * k
    }
    fn norm3(v: [Self; 3]) -> Self {
        dot(v, v).root()
    }
    fn is_zero(self) -> bool {
        self == T::ZERO
    }
    fn fixed(self) -> Self {
        self
    }
    fn clamp_density(self, noise: T) -> (Self, T) {
        let clamp = Clamp::of_density(self, noise);
        (
            if clamp == Clamp::Open { self } else { T::ZERO },
            lit(clamp.indicator()),
        )
    }
    fn clamp_unit(self) -> Self {
        if self > T::ONE {
            T::ONE
        } else if self < -T::ONE {
            -T::ONE
        } else {
            self
        }
    }
    fn lift<P: CollinearPoint<T>>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])> {
        point.partials(x)
    }
    fn hess<P: CollinearPoint<T>>(point: &P, x: [Self; 5]) -> Result<Second<Self>> {
        let (_, p, h) = point.hessian(x)?;
        Ok((p, h))
    }
    fn third<P: CollinearPoint<T>>(_: &P, _: [T; 5], _: [T; 5], _: [T; 5], _: [T; 5]) -> Result<T> {
        Ok(T::ZERO)
    }
}

/// A value and its slope along one change of the fields.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dual<T = f64> {
    pub(super) v: T,
    pub(super) t: T,
}

impl<T: GridReal> Add for Dual<T> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            v: self.v + b.v,
            t: self.t + b.t,
        }
    }
}
impl<T: GridReal> Sub for Dual<T> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            v: self.v - b.v,
            t: self.t - b.t,
        }
    }
}
impl<T: GridReal> Mul for Dual<T> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            v: self.v * b.v,
            t: self.t * b.v + self.v * b.t,
        }
    }
}
impl<T: GridReal> Div for Dual<T> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let v = self.v / b.v;
        Self {
            v,
            t: (self.t - v * b.t) / b.v,
        }
    }
}
impl<T: GridReal> Neg for Dual<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            t: -self.t,
        }
    }
}

impl<T: GridReal> Real for Dual<T> {
    type Base = T;
    fn constant(v: f64) -> Self {
        Self {
            v: lit(v),
            t: T::ZERO,
        }
    }
    fn of_base(v: T) -> Self {
        Self { v, t: T::ZERO }
    }
    fn re(self) -> T {
        self.v
    }
    fn scale(self, k: f64) -> Self {
        let k = lit::<T>(k);
        Self {
            v: self.v * k,
            t: self.t * k,
        }
    }
    fn scale_by(self, k: T) -> Self {
        Self {
            v: self.v * k,
            t: self.t * k,
        }
    }
    fn norm3(v: [Self; 3]) -> Self {
        let s = dot(v, v);
        if s.v > T::ZERO {
            let r = s.v.root();
            Self {
                v: r,
                t: s.t / (lit::<T>(2.) * r),
            }
        } else {
            Self::of_base(T::ZERO)
        }
    }
    fn is_zero(self) -> bool {
        self.v == T::ZERO && self.t == T::ZERO
    }
    fn fixed(self) -> Self {
        Self::of_base(self.v)
    }
    fn clamp_density(self, noise: T) -> (Self, T) {
        let clamp = Clamp::of_density(self.v, noise);
        let kept = match clamp {
            Clamp::Open => self,
            Clamp::Rounded => Self {
                v: T::ZERO,
                t: self.t,
            },
            Clamp::Cut => Self::of_base(T::ZERO),
        };
        (kept, lit(clamp.indicator()))
    }
    fn clamp_unit(self) -> Self {
        // A cosine passes one by rounding alone: only its value is clamped, its slope stays.
        if self.v > T::ONE {
            Self {
                v: T::ONE,
                t: self.t,
            }
        } else if self.v < -T::ONE {
            Self {
                v: -T::ONE,
                t: self.t,
            }
        } else {
            self
        }
    }
    fn lift<P: CollinearPoint<T>>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])> {
        let value: [T; 5] = std::array::from_fn(|i| x[i].v);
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
    fn hess<P: CollinearPoint<T>>(point: &P, x: [Self; 5]) -> Result<Second<Self>> {
        let (_, p, h) = point.hessian(std::array::from_fn(|i| x[i].v))?;
        Ok((p.map(Self::of_base), h.map(|row| row.map(Self::of_base))))
    }
    fn third<P: CollinearPoint<T>>(
        _: &P,
        _: [T; 5],
        _: [T; 5],
        _: [T; 5],
        _: [T; 5],
    ) -> Result<Self> {
        Ok(Self::of_base(T::ZERO))
    }
}

/// `sqrt` of a series with a positive constant term.
fn sqrt_series<T: GridReal + Scalar>(a: Taylor2<T>) -> Taylor2<T> {
    let [a0, a1, a2] = a.c;
    let r = a0.root();
    let s1 = a1 / (lit::<T>(2.) * r);
    Taylor2::new([r, s1, (a2 - s1 * s1) / (lit::<T>(2.) * r)])
}

impl<T: GridReal + Scalar> Real for Taylor2<T> {
    type Base = T;
    fn constant(v: f64) -> Self {
        Self::new([lit(v), T::ZERO, T::ZERO])
    }
    fn of_base(v: T) -> Self {
        Self::new([v, T::ZERO, T::ZERO])
    }
    fn re(self) -> T {
        self.c[0]
    }
    fn scale(self, k: f64) -> Self {
        let k = lit::<T>(k);
        Self::new(self.c.map(|v| v * k))
    }
    fn scale_by(self, k: T) -> Self {
        Self::new(self.c.map(|v| v * k))
    }
    fn norm3(v: [Self; 3]) -> Self {
        let s = dot(v, v);
        let (v0, v1, v2) = (v.map(|x| x.c[0]), v.map(|x| x.c[1]), v.map(|x| x.c[2]));
        let (start, first) = (dot(v0, v0).root(), dot(v1, v1).root());
        // The size of a vector's start, relative to its first-order change, below which its norm
        // along a curve is the series of a vector that starts at zero (the corner's own
        // tolerance, `FLOOR`).
        if s.c[0] > T::ZERO && start > T::FLOOR * first {
            return sqrt_series(s);
        }
        // A vector that starts at zero, `v = t v1 + t^2 v2`, has `|v| = t |v1 + t v2|` for `t > 0`
        // (the series of a quantity even in the vector, as every use of it is). A start below
        // `FLOOR` of the first-order change is taken as zero: the square root's second
        // coefficient grows as `|v1|^2 / |v0|`, and the exact function (even in the vector) has no
        // such term.
        if first > T::ZERO {
            Self::new([T::ZERO, first, dot(v1, v2) / first])
        } else {
            Self::new([T::ZERO, T::ZERO, dot(v2, v2).root()])
        }
    }
    fn is_zero(self) -> bool {
        self.c == [T::ZERO; 3]
    }
    fn fixed(self) -> Self {
        self
    }
    fn clamp_density(self, noise: T) -> (Self, T) {
        let clamp = Clamp::of_density(self.c[0], noise);
        let kept = match clamp {
            Clamp::Open => self,
            Clamp::Rounded => Self::new([T::ZERO, self.c[1], self.c[2]]),
            Clamp::Cut => Self::of_base(T::ZERO),
        };
        (kept, lit(clamp.indicator()))
    }
    fn clamp_unit(self) -> Self {
        // As for [`Dual`]: the series of the cosine stays.
        if self.c[0] > T::ONE {
            Self::new([T::ONE, self.c[1], self.c[2]])
        } else if self.c[0] < -T::ONE {
            Self::new([-T::ONE, self.c[1], self.c[2]])
        } else {
            self
        }
    }
    fn lift<P: CollinearPoint<T>>(point: &P, x: [Self; 5]) -> Result<(Self, [Self; 5])> {
        let (f, p) = point.curve(x.map(|v| v.c))?;
        Ok((Self::new(f), p.map(Self::new)))
    }
    fn hess<P: CollinearPoint<T>>(point: &P, x: [Self; 5]) -> Result<Second<Self>> {
        let (_, p, h) = point.curve_hessian(x.map(|v| v.c))?;
        Ok((p.map(Self::new), h.map(|row| row.map(Self::new))))
    }
    fn third<P: CollinearPoint<T>>(
        point: &P,
        x: [T; 5],
        dir: [T; 5],
        a: [T; 5],
        b: [T; 5],
    ) -> Result<Self> {
        let curve = std::array::from_fn(|i| [x[i], dir[i], T::ZERO]);
        let (_, _, h) = point.curve_hessian(curve)?;
        let mut s = T::ZERO;
        for i in 0..5 {
            for j in 0..5 {
                s += a[i] * h[i][j][1] * b[j];
            }
        }
        Ok(Self::of_base(s))
    }
}
