//! Checked uniform-grid radial eigensolves and cubic interpolation of functions that end at a wall.
use super::invalid;
use mandacaru_math::{product, spline::Cubic, Buffer, Context, Real, Result};
use nalgebra::ComplexField;

#[derive(Debug)]
pub struct Table {
    pub step: f64,
    end: f64,
    support_end: f64,
    pub values: Buffer<f64>,
    second: Buffer<f64>,
    pub energy: f64,
    pub kinetic: f64,
    /// The radial function of its channel that a `+U` request acts on
    /// ([`super::Basis::correlated_function`]).
    valence: bool,
}
impl Table {
    pub fn new(
        ctx: &Context,
        step: f64,
        values: Buffer<f64>,
        energy: f64,
        l: usize,
    ) -> Result<Self> {
        let end = (values.as_slice().len().saturating_sub(1)) as f64 * step;
        Self::with_radius(ctx, step, values, energy, l, end)
    }
    /// The final wall knot need not be an integer multiple of the radial step.
    pub fn with_radius(
        ctx: &Context,
        step: f64,
        values: Buffer<f64>,
        energy: f64,
        l: usize,
        end: f64,
    ) -> Result<Self> {
        let n = values.as_slice().len();
        if n < 4
            || !step.is_finite()
            || step <= 0.
            || !end.is_finite()
            || end <= (n.saturating_sub(2)) as f64 * step
            || values.as_slice().iter().any(|v| !v.is_finite())
        {
            return Err(invalid("invalid radial spline table"));
        }
        let knot = |i: usize| if i == n - 1 { end } else { i as f64 * step };
        let mut second = ctx.allocate::<f64>(n)?;
        let mut upper = ctx.allocate::<f64>(n)?;
        let y = values.as_slice();
        // Not-a-knot at the nucleus, whose equation is eliminated before the Thomas solve, and a
        // flat end at the wall: the function is zero from the wall on, so its interpolant has to
        // arrive with slope zero. A grid point that crosses the wall then adds to the integrals
        // continuously, and the energy of a geometry has no step there.
        for i in 1..n {
            let left = knot(i) - knot(i - 1);
            let (lower, diagonal, up, rhs) = if i == n - 1 {
                (left, 2. * left, 0., -6. * (y[i] - y[i - 1]) / left)
            } else {
                let right = knot(i + 1) - knot(i);
                let rhs = 6. * ((y[i + 1] - y[i]) / right - (y[i] - y[i - 1]) / left);
                if i == 1 {
                    (
                        0.,
                        left * (1. + left / right) + 2. * (left + right),
                        right - left * left / right,
                        rhs,
                    )
                } else {
                    (left, 2. * (left + right), right, rhs)
                }
            };
            let pivot = diagonal - lower * upper.as_slice()[i - 1];
            upper.as_mut_slice()[i] = up / pivot;
            second.as_mut_slice()[i] = (rhs - lower * second.as_slice()[i - 1]) / pivot;
        }
        for i in (1..n - 1).rev() {
            second.as_mut_slice()[i] -= upper.as_slice()[i] * second.as_slice()[i + 1];
        }
        second.as_mut_slice()[0] = 2. * second.as_slice()[1] - second.as_slice()[2];
        let mut kinetic = 0.;
        for i in 1..n - 1 {
            let r = i as f64 * step;
            let u = r * y[i];
            let left = (r - step) * y[i - 1];
            let hr = knot(i + 1) - r;
            let right = knot(i + 1) * y[i + 1];
            kinetic += u
                * (-((right - u) / hr - (u - left) / step) / (step + hr)
                    + l as f64 * (l + 1) as f64 / (2. * r * r) * u)
                * step;
        }
        // Tight numerical support radius where |R(r)| and |R'(r)| fall permanently below 1e-12
        // (density/overlap contribution < 1e-24). Critical for all-electron heavy atoms (e.g. Au
        // 1s..4f core shells vanish at 0.3..3.8 Bohr even though the valence wall sits at ~10 Bohr).
        const SUPPORT_TOL: f64 = 1e-12;
        let mut last_nz = 0usize;
        for i in (1..n).rev() {
            let h_i = knot(i) - knot(i - 1);
            let slope = (y[i] - y[i - 1]).abs() / h_i.max(1e-15);
            if y[i].abs() > SUPPORT_TOL || slope > SUPPORT_TOL {
                last_nz = (i + 1).min(n - 1);
                break;
            }
        }
        let support_end = if last_nz == 0 {
            end
        } else {
            knot(last_nz).min(end)
        };
        Ok(Self {
            step,
            end,
            support_end,
            values,
            second,
            energy,
            kinetic,
            valence: false,
        })
    }
    /// This table marked as the valence shell of its channel.
    pub(crate) fn into_valence(mut self) -> Self {
        self.valence = true;
        self
    }
    /// Whether this is the valence shell of its channel.
    pub fn is_valence(&self) -> bool {
        self.valence
    }
    pub fn radius(&self) -> f64 {
        self.end
    }
    /// Tight numerical support radius (Bohr) beyond which `|R(r)|` and `|R'(r)|` stay below
    /// `1e-12` (never exceeds [`Self::radius`]).
    pub fn support_radius(&self) -> f64 {
        self.support_end
    }
    /// [`Self::value_slope`] in the scalar `R`: the step, the radius and every table entry the
    /// formula reads are rounded once to `R`, and the arithmetic is `R`'s. For `R = f64` it is
    /// `value_slope`, bit for bit.
    /// The second derivative of the interpolant at `r`, in the scalar `R`.
    pub fn curvature_in<R: mandacaru_math::Real>(&self, r: R) -> R {
        if r >= R::constant(self.radius()) || !r.is_finite_value() || r < R::ZERO {
            return R::ZERO;
        }
        let step = R::constant(self.step);
        let n = self.values.as_slice().len();
        let i = ((r / step).floor().report() as usize).min(n - 2);
        let h = if i == n - 2 {
            R::constant(self.end) - R::constant(i as f64) * step
        } else {
            step
        };
        let b = (r - R::constant(i as f64) * step) / h;
        let m = self.second.as_slice();
        (R::ONE - b) * R::constant(m[i]) + b * R::constant(m[i + 1])
    }
    pub fn value_slope_in<R: mandacaru_math::Real>(&self, r: R) -> (R, R) {
        if r >= R::constant(self.radius()) || !r.is_finite_value() || r < R::ZERO {
            return (R::ZERO, R::ZERO);
        }
        let step = R::constant(self.step);
        let n = self.values.as_slice().len();
        let i = ((r / step).floor().report() as usize).min(n - 2);
        let h = if i == n - 2 {
            R::constant(self.end) - R::constant(i as f64) * step
        } else {
            step
        };
        let b = (r - R::constant(i as f64) * step) / h;
        let a = R::ONE - b;
        let (y, m) = (self.values.as_slice(), self.second.as_slice());
        let (yi, yj) = (R::constant(y[i]), R::constant(y[i + 1]));
        let (mi, mj) = (R::constant(m[i]), R::constant(m[i + 1]));
        let (three, six) = (R::constant(3.), R::constant(6.));
        (
            a * yi + b * yj + ((a * a * a - a) * mi + (b * b * b - b) * mj) * h * h / six,
            (yj - yi) / h
                + ((-three * a * a + R::ONE) * mi + (three * b * b - R::ONE) * mj) * h / six,
        )
    }
    /// Simultaneous `(value, slope, curvature)` at `r` in ONE spline interval lookup.
    pub fn value_slope_curvature_in<R: mandacaru_math::Real>(&self, r: R) -> (R, R, R) {
        if r >= R::constant(self.radius()) || !r.is_finite_value() || r < R::ZERO {
            return (R::ZERO, R::ZERO, R::ZERO);
        }
        let step = R::constant(self.step);
        let n = self.values.as_slice().len();
        let i = ((r / step).floor().report() as usize).min(n - 2);
        let h = if i == n - 2 {
            R::constant(self.end) - R::constant(i as f64) * step
        } else {
            step
        };
        let b = (r - R::constant(i as f64) * step) / h;
        let a = R::ONE - b;
        let (y, m) = (self.values.as_slice(), self.second.as_slice());
        let (yi, yj) = (R::constant(y[i]), R::constant(y[i + 1]));
        let (mi, mj) = (R::constant(m[i]), R::constant(m[i + 1]));
        let (three, six) = (R::constant(3.), R::constant(6.));
        let hh_over_6 = h * h / six;
        (
            a * yi + b * yj + ((a * a * a - a) * mi + (b * b * b - b) * mj) * hh_over_6,
            (yj - yi) / h
                + ((-three * a * a + R::ONE) * mi + (three * b * b - R::ONE) * mj) * h / six,
            a * mi + b * mj,
        )
    }
    pub fn value_slope(&self, r: f64) -> (f64, f64) {
        if r >= self.radius() || !r.is_finite() || r < 0. {
            return (0., 0.);
        }
        let i = ((r / self.step).floor() as usize).min(self.values.as_slice().len() - 2);
        let h = if i == self.values.as_slice().len() - 2 {
            self.end - i as f64 * self.step
        } else {
            self.step
        };
        let b = (r - i as f64 * self.step) / h;
        let a = 1. - b;
        let y = self.values.as_slice();
        let m = self.second.as_slice();
        (
            a * y[i]
                + b * y[i + 1]
                + ((a * a * a - a) * m[i] + (b * b * b - b) * m[i + 1]) * h * h / 6.,
            (y[i + 1] - y[i]) / h
                + ((-3. * a * a + 1.) * m[i] + (3. * b * b - 1.) * m[i + 1]) * h / 6.,
        )
    }
}
/// The extra zetas of a first-zeta table `(r, first)` by the split-valence
/// construction; `r` is any increasing grid with `r[0] >= 0` (a PAW table starts
/// at its step, not at zero). The result holds a copy of `first` followed by up to
/// `count - 1` normalized refinements, one fewer when the split leaves nothing.
///
/// Without `tail_norms` each zeta splits the previous one at the radius leaving
/// `split_norm` of its squared norm outside, halved for every further zeta. With
/// them every zeta splits the first one, leaving `tail_norms[k]^2` outside.
pub fn zeta_values<R: Real>(
    ctx: &Context,
    r: &[R],
    first: &[R],
    l: usize,
    count: usize,
    split_norm: f64,
    tail_norms: Option<&[f64]>,
) -> Result<Vec<Buffer<R>>> {
    // The squares are formed in `R` (the options are rounded once).
    let fractions = tail_norms.map(|v| {
        v.iter()
            .map(|&x| ComplexField::powi(R::constant(x), 2))
            .collect::<Vec<_>>()
    });
    split_zetas(ctx, r, first, l, count, split_norm, fractions.as_deref())
}
/// [`zeta_values`] with the first-zeta tails given as the squared-norm fractions
/// left outside the split radius (`tail_fractions[k]` rather than its square
/// root): the convention of the polarization zetas.
pub fn zeta_values_by_fraction<R: Real>(
    ctx: &Context,
    r: &[R],
    first: &[R],
    l: usize,
    count: usize,
    split_norm: f64,
    tail_fractions: Option<&[f64]>,
) -> Result<Vec<Buffer<R>>> {
    let fractions = tail_fractions.map(|v| v.iter().map(|&x| R::constant(x)).collect::<Vec<_>>());
    split_zetas(ctx, r, first, l, count, split_norm, fractions.as_deref())
}
/// The split of [`zeta_values_by_fraction`] with every number in `R`.
fn split_zetas<R: Real>(
    ctx: &Context,
    r: &[R],
    first: &[R],
    l: usize,
    count: usize,
    split_norm: f64,
    tail_fractions: Option<&[R]>,
) -> Result<Vec<Buffer<R>>> {
    if count == 0
        || count > 4
        || !split_norm.is_finite()
        || !(0. ..1.).contains(&split_norm)
        || split_norm == 0.
        || tail_fractions.is_some_and(|v| {
            v.len() < count - 1
                || v.iter()
                    .any(|x| !x.is_finite_value() || *x <= R::ZERO || *x >= R::ONE)
        })
    {
        return Err(invalid("invalid zeta count or tail norms"));
    }
    let n = r.len();
    if n < 4 || first.len() != n || r[0] < R::ZERO || r.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "the zeta split needs matching values on an increasing grid from r >= 0",
        ));
    }
    mandacaru_math::finite(r, "zeta grid")?;
    mandacaru_math::finite(first, "zeta values")?;
    let l_i = i32::try_from(l).map_err(|_| invalid("angular momentum too large"))?;
    let half = R::constant(0.5);
    let trapezoid = |f: &[R]| {
        (1..n)
            .map(|i| half * (f[i - 1] + f[i]) * (r[i] - r[i - 1]))
            .fold(-R::ZERO, |sum, term| sum + term)
    };
    let _work = ctx.reserve(product(&[n, 24])?)?;
    let mut out = vec![ctx.copy_slice(first)?];
    let mut fraction = R::constant(split_norm);
    for zeta in 1..count {
        let previous = out[if tail_fractions.is_some() {
            0
        } else {
            out.len() - 1
        }]
        .as_slice();
        if let Some(tails) = tail_fractions {
            fraction = tails[zeta - 1];
        }
        let density = (0..n)
            .map(|i| ComplexField::powi(previous[i], 2) * ComplexField::powi(r[i], 2))
            .collect::<Vec<_>>();
        let total = trapezoid(&density);
        if total <= R::ZERO {
            return Err(invalid("zero-norm radial function"));
        }
        let mut inner = R::ZERO;
        let mut best = 0;
        let mut error = R::constant(f64::INFINITY);
        for i in 0..n {
            if i > 0 {
                inner += half * (density[i - 1] + density[i]) * (r[i] - r[i - 1]);
            }
            let diff = ((total - inner) / total - fraction).mag();
            if diff < error {
                error = diff;
                best = i;
            }
        }
        let radius = r[best.max(1)];
        let spline = Cubic::<R>::new(ctx, ctx.copy_slice(r)?, ctx.copy_slice(previous)?)?;
        let (value, slope) = spline.value_slope(radius);
        let b = (R::constant(l as f64) * value / radius - slope)
            / (R::constant(2.) * ComplexField::powi(radius, l_i + 1));
        let a = value / ComplexField::powi(radius, l_i) + b * radius * radius;
        let mut values = ctx.allocate::<R>(n)?;
        for i in 0..n {
            if r[i] < radius {
                values.as_mut_slice()[i] =
                    previous[i] - ComplexField::powi(r[i], l_i) * (a - b * r[i] * r[i]);
            }
        }
        let zero = R::constant(1e-12);
        if !values.as_slice().iter().any(|v| v.mag() > zero) {
            break;
        }
        let weight = (0..n)
            .map(|i| ComplexField::powi(values.as_slice()[i], 2) * ComplexField::powi(r[i], 2))
            .collect::<Vec<_>>();
        let norm = ComplexField::sqrt(trapezoid(&weight));
        for value in values.as_mut_slice() {
            *value /= norm;
        }
        out.push(values);
        fraction *= half;
    }
    Ok(out)
}
