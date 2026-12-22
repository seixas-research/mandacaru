//! Not-a-knot cubic interpolation on increasing, nonuniform nodes, in the scalar of the table
//! (`f32` or `f64`: one implementation, the arithmetic of each is its own).
use super::invalid;
use crate::{finite, Buffer, Context, Real, Result};

pub fn compute_not_a_knot_second_derivatives<R: Real>(
    x: &[R],
    y: &[R],
    second: &mut [R],
    upper: &mut [R],
) {
    let n = x.len();
    let (zero, one, two, six) = (R::ZERO, R::ONE, R::constant(2.), R::constant(6.));
    for i in 1..n - 1 {
        let h0 = x[i] - x[i - 1];
        let h1 = x[i + 1] - x[i];
        let (lower, diagonal, up) = if i == 1 {
            (
                zero,
                h0 * (one + h0 / h1) + two * (h0 + h1),
                h1 - h0 * h0 / h1,
            )
        } else if i == n - 2 {
            (
                h0 - h1 * h1 / h0,
                two * (h0 + h1) + h1 * (one + h1 / h0),
                zero,
            )
        } else {
            (h0, two * (h0 + h1), h1)
        };
        let rhs = six * ((y[i + 1] - y[i]) / h1 - (y[i] - y[i - 1]) / h0);
        let pivot = diagonal - lower * upper[i - 1];
        upper[i] = up / pivot;
        second[i] = (rhs - lower * second[i - 1]) / pivot;
    }
    for i in (1..n - 2).rev() {
        second[i] -= upper[i] * second[i + 1];
    }
    let first = (x[1] - x[0]) / (x[2] - x[1]);
    let last = (x[n - 1] - x[n - 2]) / (x[n - 2] - x[n - 3]);
    second[0] = (one + first) * second[1] - first * second[2];
    second[n - 1] = (one + last) * second[n - 2] - last * second[n - 3];
}

/// The interval `[x[i], x[i + 1])` of the strictly increasing knots `x` (at least two) that holds
/// `at`, as its index `i`: the last interval from the last knot on, the first below the first
/// knot, and the first for a NaN.
///
/// The knots of a table are an almost uniform grid, so the position of `at` on the uniform grid
/// of the same ends is a guess that is right or one interval off; the guess is accepted only
/// when the knots themselves say so (`x[i] <= at < x[i + 1]`, the first interval open below and
/// the last open above), and then it is the one interval such a test can accept on increasing
/// knots. Any other `at` (a NaN, a grid that is far from uniform) takes the binary search of
/// the whole table. The interval is therefore the same as that of the search whatever the
/// guess, and everything computed from it is bit for bit what it was.
#[inline]
pub fn interval<R: Real>(x: &[R], at: R) -> usize {
    let last = x.len() - 2;
    let span = x[last + 1] - x[0];
    // The guess is a position, an index: it leaves the scalar through `report` only to be cast.
    let mut i = ((at - x[0]) / span * R::constant((last + 1) as f64)).report() as usize;
    i = i.min(last);
    if i > 0 && at < x[i] {
        i -= 1;
    } else if i < last && x[i + 1] <= at {
        i += 1;
    }
    if (i == 0 || x[i] <= at) && (i == last || at < x[i + 1]) {
        i
    } else {
        x.partition_point(|v| *v <= at).saturating_sub(1).min(last)
    }
}

/// [`interval`] of the float64 knots `x` for a point of the scalar `R`: each knot is rounded once
/// to `R` where it is compared, so for `R = f64` it is `interval`, bit for bit.
#[inline]
pub fn interval_in<R: Real>(x: &[f64], at: R) -> usize {
    let knot = |k: usize| R::constant(x[k]);
    let last = x.len() - 2;
    let span = knot(last + 1) - knot(0);
    let mut i = ((at - knot(0)) / span * R::constant((last + 1) as f64)).report() as usize;
    i = i.min(last);
    if i > 0 && at < knot(i) {
        i -= 1;
    } else if i < last && knot(i + 1) <= at {
        i += 1;
    }
    if (i == 0 || knot(i) <= at) && (i == last || at < knot(i + 1)) {
        i
    } else {
        x.partition_point(|v| R::constant(*v) <= at)
            .saturating_sub(1)
            .min(last)
    }
}

/// The value and the slope at `at` of the not-a-knot cubic through `(x, y)` whose curvature at the
/// knots is `s`; `x` increases strictly (see [`interval`]).
#[inline]
pub fn eval_cubic<R: Real>(x: &[R], y: &[R], s: &[R], at: R) -> (R, R) {
    let i = interval(x, at);
    let h = x[i + 1] - x[i];
    let b = (at - x[i]) / h;
    let a = R::ONE - b;
    let (three, six) = (R::constant(3.), R::constant(6.));
    (
        a * y[i]
            + b * y[i + 1]
            + ((a * a * a - a) * s[i] + (b * b * b - b) * s[i + 1]) * h * h / six,
        (y[i + 1] - y[i]) / h
            + ((R::ONE - three * a * a) * s[i] + (three * b * b - R::ONE) * s[i + 1]) * h / six,
    )
}

#[derive(Debug)]
pub struct Cubic<R: Real = f64> {
    pub knots: Buffer<R>,
    pub values: Buffer<R>,
    second: Buffer<R>,
}
impl Cubic<f64> {
    /// The spline of float64 tables whose curvature is formed in the scalar `R`: the knots and
    /// values enter `R` rounded once, the tridiagonal solve runs in `R`, and the curvature is
    /// stored widened beside the tables (the convention of a species stored in float64 storage).
    /// For `R = f64` this is [`Cubic::new`], bit for bit.
    pub fn new_in<R: Real>(ctx: &Context, knots: Buffer<f64>, values: Buffer<f64>) -> Result<Self> {
        if R::PRECISION == crate::storage::Precision::Float64 {
            return Self::new(ctx, knots, values);
        }
        let n = knots.as_slice().len();
        if n < 4
            || values.as_slice().len() != n
            || knots.as_slice().windows(2).any(|w| w[1] <= w[0])
        {
            return Err(invalid(
                "cubic spline needs four increasing knots and matching values",
            ));
        }
        finite(knots.as_slice(), "spline knots")?;
        finite(values.as_slice(), "spline values")?;
        let round = |v: &[f64]| v.iter().map(|x| R::constant(*x)).collect::<Vec<R>>();
        let (x, y) = (round(knots.as_slice()), round(values.as_slice()));
        let mut second = vec![R::ZERO; n];
        let mut upper = vec![R::ZERO; n];
        compute_not_a_knot_second_derivatives(&x, &y, &mut second, &mut upper);
        let mut widened = ctx.allocate::<f64>(n)?;
        for (w, s) in widened.as_mut_slice().iter_mut().zip(&second) {
            *w = s.report();
        }
        finite(widened.as_slice(), "spline curvature")?;
        Ok(Self {
            knots,
            values,
            second: widened,
        })
    }
}
impl Cubic<f64> {
    /// The value and the slope at `at` in the scalar `R`: the tables are the stored float64
    /// numbers, each entry the formula reads is rounded once to `R`, and the arithmetic is
    /// `R`'s. For `R = f64` it is [`Cubic::value_slope`], bit for bit.
    #[inline]
    pub fn value_slope_in<R: Real>(&self, at: R) -> (R, R) {
        let (x, y, s) = (
            self.knots.as_slice(),
            self.values.as_slice(),
            self.second.as_slice(),
        );
        let i = interval_in(x, at);
        let (xi, xj) = (R::constant(x[i]), R::constant(x[i + 1]));
        let (yi, yj) = (R::constant(y[i]), R::constant(y[i + 1]));
        let (si, sj) = (R::constant(s[i]), R::constant(s[i + 1]));
        let h = xj - xi;
        let b = (at - xi) / h;
        let a = R::ONE - b;
        let (three, six) = (R::constant(3.), R::constant(6.));
        (
            a * yi + b * yj + ((a * a * a - a) * si + (b * b * b - b) * sj) * h * h / six,
            (yj - yi) / h
                + ((R::ONE - three * a * a) * si + (three * b * b - R::ONE) * sj) * h / six,
        )
    }
    /// [`Cubic::value_slope_regular`] in the scalar `R` ([`Cubic::value_slope_in`]).
    #[inline]
    pub fn value_slope_regular_in<R: Real>(&self, r: R, l: usize) -> (R, R) {
        self.value_slope_regular_with_in(r, l, |at| self.value_slope_in(at))
    }
    /// [`Cubic::value_slope_regular_with`] in the scalar `R`: `sample` returns
    /// `self.value_slope_in(at)` for the `at` it is given.
    #[inline]
    pub fn value_slope_regular_with_in<R: Real>(
        &self,
        r: R,
        l: usize,
        mut sample: impl FnMut(R) -> (R, R),
    ) -> (R, R) {
        let r0 = R::constant(self.knots.as_slice()[0]);
        if r < r0 {
            if r0 > R::ZERO {
                let (y0, y0p) = sample(r0);
                return Cubic::<R>::small_r_continue(y0, y0p, l, r0, r);
            }
            return (R::constant(self.values.as_slice()[0]), R::ZERO);
        }
        sample(r)
    }
}
impl<R: Real> Cubic<R> {
    pub fn new(ctx: &Context, knots: Buffer<R>, values: Buffer<R>) -> Result<Self> {
        let n = knots.as_slice().len();
        let x = knots.as_slice();
        let y = values.as_slice();
        if n < 4 || y.len() != n || x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(invalid(
                "cubic spline needs four increasing knots and matching values",
            ));
        }
        finite(x, "spline knots")?;
        finite(y, "spline values")?;
        let mut second = ctx.allocate::<R>(n)?;
        let mut upper = ctx.allocate::<R>(n)?;
        compute_not_a_knot_second_derivatives(x, y, second.as_mut_slice(), upper.as_mut_slice());
        finite(second.as_slice(), "spline curvature")?;
        Ok(Self {
            knots,
            values,
            second,
        })
    }
    pub fn clone_with(&self, ctx: &Context) -> Result<Self> {
        Ok(Self {
            knots: ctx.copy_slice(self.knots.as_slice())?,
            values: ctx.copy_slice(self.values.as_slice())?,
            second: ctx.copy_slice(self.second.as_slice())?,
        })
    }
    /// Second derivatives at the knots (the spline's curvature).
    pub fn curvature(&self) -> &[R] {
        self.second.as_slice()
    }
    #[inline]
    pub fn value_slope(&self, at: R) -> (R, R) {
        eval_cubic(
            self.knots.as_slice(),
            self.values.as_slice(),
            self.second.as_slice(),
            at,
        )
    }

    /// Regular small-$r$ $C^1$ continuation $R(r) = (r/r_0)^l (c_0 + c_2 (r/r_0)^2)$ for $0 \le r < r_0$
    /// matching $(y_0, y'_0)$ at $r_0 > 0$; returns `(R(r), dR/dr)`.
    pub fn small_r_continue(y0: R, y0_prime: R, l: usize, r0: R, r: R) -> (R, R) {
        if r0 <= R::ZERO || !r.is_finite() {
            return (y0, R::ZERO);
        }
        let r = if r > R::ZERO { r } else { R::ZERO };
        let t = r / r0;
        let lf = R::constant(l as f64);
        let (half, two) = (R::constant(0.5), R::constant(2.));
        let c0 = half * ((lf + two) * y0 - r0 * y0_prime);
        let c2 = y0 - c0;
        if l == 0 {
            return (c0 + c2 * t * t, y0_prime * t);
        }
        let tl_1 = t.powi((l - 1) as i32);
        let tl = tl_1 * t;
        (
            (c0 + c2 * t * t) * tl,
            (lf * c0 * tl_1 + (lf + two) * c2 * tl * t) / r0,
        )
    }

    /// Reduced regular continuation factor $(R(r) / r^l, \frac{d}{dr}(R(r) / r^l))$ for $0 \le r < r_0$.
    pub fn small_r_factor(y0: R, y0_prime: R, l: usize, r0: R, r: R) -> (R, R) {
        if r0 <= R::ZERO || !r.is_finite() {
            return (y0, R::ZERO);
        }
        let r = if r > R::ZERO { r } else { R::ZERO };
        let t = r / r0;
        let lf = R::constant(l as f64);
        let (half, two) = (R::constant(0.5), R::constant(2.));
        let c0 = half * ((lf + two) * y0 - r0 * y0_prime);
        let c2 = y0 - c0;
        let rl = r0.powi(l as i32);
        ((c0 + c2 * t * t) / rl, two * c2 * r / (rl * r0 * r0))
    }

    /// Evaluate `(R(r), dR/dr)` with regular $r^l(a + b r^2)$ $C^1$ continuation below `knots[0]`.
    #[inline]
    pub fn value_slope_regular(&self, r: R, l: usize) -> (R, R) {
        self.value_slope_regular_with(r, l, |at| self.value_slope(at))
    }

    /// [`Self::value_slope_regular`] with the spline sampled by `sample` (which must return
    /// `self.value_slope(at)` for the `at` it is given): a caller that holds the sample of a point
    /// already passes it back without evaluating the spline again.
    #[inline]
    pub fn value_slope_regular_with(
        &self,
        r: R,
        l: usize,
        mut sample: impl FnMut(R) -> (R, R),
    ) -> (R, R) {
        let r0 = self.knots.as_slice()[0];
        if r < r0 {
            if r0 > R::ZERO {
                let (y0, y0p) = sample(r0);
                return Self::small_r_continue(y0, y0p, l, r0, r);
            }
            return (self.values.as_slice()[0], R::ZERO);
        }
        sample(r)
    }
}

/// Quadrature weights for [`simpson`] on strictly increasing nodes `x`, so
/// `simpson_weights(x).dot(y)` matches `simpson(x, y)` on uniform and non-uniform meshes.
pub fn simpson_weights<R: Real>(x: &[R]) -> Result<Vec<R>> {
    if x.len() < 2 || x.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid("invalid Simpson nodes"));
    }
    finite(x, "quadrature nodes")?;
    let n = x.len();
    let (two, three, six) = (R::constant(2.), R::constant(3.), R::constant(6.));
    let mut w = vec![R::ZERO; n];
    if n == 2 {
        let half = R::constant(0.5) * (x[1] - x[0]);
        w[0] = half;
        w[1] = half;
        return Ok(w);
    }
    for i in (0..n - 2).step_by(2) {
        let a = x[i + 1] - x[i];
        let b = x[i + 2] - x[i + 1];
        let scale = (a + b) / six;
        w[i] += scale * (two - b / a);
        w[i + 1] += scale * (a + b).powi(2) / (a * b);
        w[i + 2] += scale * (two - a / b);
    }
    if n % 2 == 0 {
        let a = x[n - 2] - x[n - 3];
        let b = x[n - 1] - x[n - 2];
        w[n - 1] += (two * b * b + three * a * b) / (six * (a + b));
        w[n - 2] += (b * b + three * a * b) / (six * a);
        w[n - 3] -= b.powi(3) / (six * a * (a + b));
    }
    Ok(w)
}

/// Composite quadratic interpolation, including the last-interval correction
/// on an even number of nodes. Supports unequal radial steps.
pub fn simpson<R: Real>(x: &[R], y: &[R]) -> Result<R> {
    if x.len() != y.len() {
        return Err(invalid("invalid Simpson nodes"));
    }
    let weights = simpson_weights(x)?;
    finite(y, "quadrature samples")?;
    // The sum starts from negative zero and runs in order, as the sum of a float iterator does.
    let mut sum = -R::ZERO;
    for (w, y) in weights.iter().zip(y) {
        sum += *w * *y;
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::{eval_cubic, interval, simpson, simpson_weights};

    /// The interval of the binary search over the whole table.
    fn searched(x: &[f64], at: f64) -> usize {
        x.partition_point(|v| *v <= at)
            .saturating_sub(1)
            .min(x.len() - 2)
    }

    /// The cubic as it was evaluated with the binary search.
    fn searched_cubic(x: &[f64], y: &[f64], s: &[f64], at: f64) -> (f64, f64) {
        let i = searched(x, at);
        let h = x[i + 1] - x[i];
        let b = (at - x[i]) / h;
        let a = 1. - b;
        (
            a * y[i]
                + b * y[i + 1]
                + ((a * a * a - a) * s[i] + (b * b * b - b) * s[i + 1]) * h * h / 6.,
            (y[i + 1] - y[i]) / h
                + ((1. - 3. * a * a) * s[i] + (3. * b * b - 1.) * s[i + 1]) * h / 6.,
        )
    }

    /// The points that decide an interval: every knot and the floats next to it, a point inside
    /// each interval, and the points off the table.
    fn probes(x: &[f64]) -> Vec<f64> {
        let mut at = vec![
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::MIN,
            0.,
            -0.,
            -1.,
        ];
        for (k, &knot) in x.iter().enumerate() {
            at.push(knot);
            at.push(f64::from_bits(knot.to_bits().wrapping_add(1)));
            at.push(f64::from_bits(knot.to_bits().wrapping_sub(1)));
            if k + 1 < x.len() {
                at.push(0.5 * (knot + x[k + 1]));
                at.push(knot + 0.999 * (x[k + 1] - knot));
            }
        }
        at.push(x[x.len() - 1] + 1.);
        at.push(x[0] - 1.);
        at
    }

    fn tables() -> Vec<Vec<f64>> {
        // A table stored to ten digits: its steps differ in the last stored digit, and its first
        // knot is one step, not zero.
        let rounded = |n: usize, step: f64| -> Vec<f64> {
            (1..=n)
                .map(|k| (k as f64 * step * 1e10).round() / 1e10)
                .collect()
        };
        vec![
            rounded(3000, 0.009_999_166_736),
            rounded(1500, 0.019_996_667_22),
            (0..200).map(|k| 0.01 * k as f64).collect(),
            // far from uniform: logarithmic, and a few steps of very different size
            (0..300).map(|k| 1e-4 * (0.05 * k as f64).exp()).collect(),
            vec![0., 1e-6, 1., 1.0 + 1e-9, 2., 1e3],
            vec![0., 1., 2., 3.],
            vec![-2., -1., 0.5, 4.],
            vec![0., 1., 3.],
            vec![0.5, 2.],
        ]
    }

    #[test]
    fn the_interval_is_the_one_the_binary_search_finds_at_every_knot_and_beside_it() {
        for x in tables() {
            for at in probes(&x) {
                assert_eq!(
                    interval(&x, at),
                    searched(&x, at),
                    "{} knots, at {at:e}",
                    x.len()
                );
            }
        }
    }

    #[test]
    fn the_cubic_is_bit_for_bit_the_one_of_the_binary_search() {
        for x in tables().into_iter().filter(|x| x.len() >= 4) {
            let y: Vec<f64> = x.iter().map(|v| (1.3 * v).sin() + 0.1 * v).collect();
            let mut s = vec![0.; x.len()];
            let mut upper = vec![0.; x.len()];
            super::compute_not_a_knot_second_derivatives(&x, &y, &mut s, &mut upper);
            for at in probes(&x) {
                let new = eval_cubic(&x, &y, &s, at);
                let old = searched_cubic(&x, &y, &s, at);
                assert_eq!(
                    (new.0.to_bits(), new.1.to_bits()),
                    (old.0.to_bits(), old.1.to_bits()),
                    "{} knots, at {at:e}",
                    x.len()
                );
            }
        }
    }

    #[test]
    fn simpson_weights_reproduce_basis_and_polynomial_integrals() {
        for n in [2usize, 5, 6, 17, 18] {
            let x: Vec<f64> = (0..n)
                .map(|i| 0.1 * (i as f64) + 0.01 * ((i * i) as f64))
                .collect();
            let weights = simpson_weights(&x).unwrap();
            for i in 0..n {
                let mut basis = vec![0.0; n];
                basis[i] = 1.0;
                let direct = simpson(&x, &basis).unwrap();
                assert!((weights[i] - direct).abs() < 1e-15);
            }
            let poly: Vec<f64> = x.iter().map(|&t| 1.0 - 2.0 * t + 3.0 * t * t).collect();
            let quad = weights.iter().zip(&poly).map(|(w, y)| w * y).sum::<f64>();
            let a = x[0];
            let b = x[n - 1];
            let exact = (b - a) - (b * b - a * a) + (b * b * b - a * a * a);
            if n >= 3 {
                assert!((quad - exact).abs() < 1e-13, "n={n}: {quad} vs {exact}");
            }
        }
    }
}
