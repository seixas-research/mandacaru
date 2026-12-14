//! rVV10 correlation, atomic units. The same reciprocal kernel defines the
//! energy and its variational derivatives. No external functional runtime.
//!
//! Vydrov & Van Voorhis, JCP 133, 244103 (2010),
//! Sabatini, Gorni & de Gironcoli, PRB 87, 041108 (2013),
//! Román-Pérez & Soler, PRL 103, 096102 (2009).
use super::invalid;
use mandacaru_math::SpatialGrid;
use mandacaru_math::{fft::fast_len, fft::wave_squared, fft::Fft3};
use mandacaru_math::{finite, product, running_sum, Buffer, Context, Real as Scalar, Result};
use num_complex::{Complex, Complex64 as C64};
use std::f64::consts::PI;

#[derive(Clone, Copy)]
pub struct Options {
    pub b: f64,
    pub c: f64,
    pub q_min: f64,
    pub q_cut: f64,
    pub nodes: usize,
    pub padding: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            b: 11.95,
            c: 0.0093,
            q_min: 1e-4,
            q_cut: 0.5,
            nodes: 16,
            padding: 2,
        }
    }
}
/// The nonlocal correlation: its energy and its partials with respect to the density and to
/// the gradient contraction, on a grid field of the real type `T`.
pub struct TermsOf<T> {
    pub energy: T,
    pub density: Buffer<T>,
    pub sigma: Buffer<T>,
}
pub type Terms = TermsOf<f64>;
pub fn beta(b: f64) -> f64 {
    (3. / (b * b)).powf(0.75) / 32.
}

/// Fourier transform of 1/[(a R²+1)(b R²+1)((a+b)R²+2)].
pub fn kernel_transform(a: f64, b: f64, k: f64) -> Result<f64> {
    if !a.is_finite() || !b.is_finite() || !k.is_finite() || a <= 0. || b <= 0. || k < 0. {
        return Err(invalid(
            "nonlocal kernel needs positive q and nonnegative wave number",
        ));
    }
    if (a - b).abs() <= 1e-12 * a.max(b) {
        let mu = a.sqrt().recip();
        return Ok(PI * PI * (-k * mu).exp() * (1. + k * mu) * mu.powi(3) / 8.);
    }
    let d2 = (a - b).powi(2);
    let mut result = 0.;
    for (coefficient, alpha) in [
        (a * a / d2, a),
        (b * b / d2, b),
        (-0.5 * (a + b).powi(2) / d2, 0.5 * (a + b)),
    ] {
        let mu = alpha.sqrt().recip();
        result += if k < 1e-12 {
            -coefficient * mu.powi(3)
        } else {
            coefficient * (-k * mu).exp_m1() / (alpha * k)
        };
    }
    Ok(2. * PI * PI * result)
}

/// Natural cardinal splines on a uniform log(q) mesh; storage is bounded by
/// the context. Each column is the curvature of one cardinal function.
struct Cardinals {
    nodes: usize,
    lo: f64,
    hi: f64,
    step: f64,
    second: Buffer<f64>,
}
impl Cardinals {
    fn new(ctx: &Context, options: &Options) -> Result<Self> {
        let n = options.nodes;
        let step = (options.q_cut.ln() - options.q_min.ln()) / (n - 1) as f64;
        let mut second = ctx.allocate::<f64>(product(&[n, n])?)?;
        let mut diagonal = ctx.allocate::<f64>(n)?;
        let mut rhs = ctx.allocate::<f64>(n)?;
        for column in 0..n {
            diagonal.as_mut_slice().fill(4.);
            rhs.as_mut_slice().fill(0.);
            for i in 1..n - 1 {
                rhs.as_mut_slice()[i] = 6. / step.powi(2)
                    * (f64::from(i - 1 == column) - 2. * f64::from(i == column)
                        + f64::from(i + 1 == column));
                if i > 1 {
                    diagonal.as_mut_slice()[i] -= 1. / diagonal.as_slice()[i - 1];
                    rhs.as_mut_slice()[i] -= rhs.as_slice()[i - 1] / diagonal.as_slice()[i - 1];
                }
            }
            for i in (1..n - 1).rev() {
                second.as_mut_slice()[i * n + column] = (rhs.as_slice()[i]
                    - second.as_slice()[(i + 1) * n + column])
                    / diagonal.as_slice()[i];
            }
        }
        Ok(Self {
            nodes: n,
            lo: options.q_min,
            hi: options.q_cut,
            step,
            second,
        })
    }
    /// The cardinal function of `column` and its slope at `q`, in the scalar `S` (the mesh and the
    /// curvatures are float64 tables, rounded once where they are read).
    fn value<S: Scalar>(&self, q: S, column: usize) -> (S, S) {
        let (lo, hi, step) = (
            S::constant(self.lo),
            S::constant(self.hi),
            S::constant(self.step),
        );
        let clipped = q.clamp(lo, hi);
        let x = (clipped.ln() - S::constant(self.lo.ln())) / step;
        let i = (x.floor().report() as usize).min(self.nodes - 2);
        let t = x - S::constant(i as f64);
        let a = S::ONE - t;
        let yi = S::constant(f64::from(i == column));
        let yj = S::constant(f64::from(i + 1 == column));
        let mi = S::constant(self.second.as_slice()[i * self.nodes + column]);
        let mj = S::constant(self.second.as_slice()[(i + 1) * self.nodes + column]);
        let value = a * yi
            + t * yj
            + ((a.powi(3) - a) * mi + (t.powi(3) - t) * mj) * step.powi(2) / S::constant(6.);
        let derivative = if q <= lo || q > hi {
            S::ZERO
        } else {
            ((yj - yi) / step
                + ((S::constant(-3.) * a * a + S::ONE) * mi
                    + (S::constant(3.) * t * t - S::ONE) * mj)
                    * step
                    / S::constant(6.))
                / clipped
        };
        (value, derivative)
    }
}
fn saturation<S: Scalar>(q: S, cut: f64) -> (S, S) {
    // Above 2 q_c exp(-sum x^m/m) underflows; skip powers which could overflow.
    let cut_s = S::constant(cut);
    if q >= S::constant(2. * cut) {
        return (cut_s, S::ZERO);
    }
    let x = q / cut_s;
    let (mut sum, mut slope, mut power) = (S::ZERO, S::ZERO, S::ONE);
    for m in 1..=12 {
        slope += power;
        power *= x;
        sum += power / S::constant(m as f64);
    }
    let damping = (-sum).exp();
    (-cut_s * (-sum).exp_m1(), damping * slope)
}
fn local<S: Scalar>(
    n: S,
    sigma: S,
    options: &Options,
    splines: &Cardinals,
    column: usize,
) -> (S, S, S) {
    if n <= S::constant(1e-12) {
        return (S::ZERO, S::ZERO, S::ZERO);
    }
    let kappa =
        S::constant(options.b * 1.5 * PI * (9. * PI).powf(-1. / 6.)) * n.powf(S::constant(1. / 6.));
    let ratio = sigma / (n * n);
    let gap2 = S::constant(options.c) * ratio.powi(2);
    let omega = (gap2 + S::constant(4. * PI) * n / S::constant(3.)).sqrt();
    let q = omega / kappa;
    let dqdn = (S::constant(-4.) * gap2 / n + S::constant(4. * PI / 3.))
        / (S::constant(2.) * omega * kappa)
        - q / (S::constant(6.) * n);
    // `n^4` underflows float32 below n ~ 1e-10 (0 / 0 at sigma = 0): there the same quotient is
    // taken as `c (sigma / n^2) / (omega kappa) / n^2`, whose `ratio / omega` is at most
    // `1 / sqrt(c)`. Float64 keeps the expression as written.
    let dqds = if S::TOLERANCE_UNIT > S::ZERO {
        S::constant(options.c) * (ratio / (omega * kappa)) / (n * n)
    } else {
        S::constant(options.c) * sigma / (n.powi(4) * omega * kappa)
    };
    let (h, dh) = saturation(q, options.q_cut);
    let (p, dp) = splines.value(h, column);
    let weight = n * kappa.powf(S::constant(-1.5));
    (
        weight * p,
        S::constant(0.75) * weight / n * p + weight * dp * dh * dqdn,
        weight * dp * dh * dqds,
    )
}

pub fn calculate(
    ctx: &Context,
    grid: &SpatialGrid,
    density: &[f64],
    sigma: &[f64],
    options: Options,
) -> Result<Terms> {
    ctx.run(|| evaluate(ctx, grid, density, sigma, options))
}

/// The fields a correlation energy was evaluated on (the charge and its squared gradient, as
/// [`evaluate`] receives them): what the strain derivative of the same energy needs.
pub struct Source<T = f64> {
    pub density: Buffer<T>,
    pub sigma: Buffer<T>,
}

/// What the energy and its strain derivative share: the interpolation mesh, the FFTs of the local
/// functions `theta_a` (half spectrum along z) and the wave number of each stored frequency.
struct Spectra<S: Scalar = f64> {
    shape: [usize; 3],
    padded: [usize; 3],
    half: usize,
    spectrum: usize,
    nodes: usize,
    splines: Cardinals,
    mesh: Buffer<f64>,
    transforms: Buffer<Complex<S>>,
    wave: Buffer<S>,
    fft: Fft3<S>,
    work: Buffer<Complex<S>>,
}

fn spectra<S: Scalar>(
    ctx: &Context,
    grid: &SpatialGrid,
    density: &[S],
    sigma: &[S],
    options: &Options,
) -> Result<Spectra<S>> {
    let shape = grid.index.shape();
    let n = grid.index.points();
    let widen = |values: &[S]| values.iter().map(|v| v.report()).collect::<Vec<f64>>();
    finite(&widen(density), "nonlocal density")?;
    finite(&widen(sigma), "nonlocal gradient contraction")?;
    if density.len() != n || sigma.len() != n || density.iter().chain(sigma).any(|v| *v < S::ZERO) {
        return Err(invalid(
            "nonlocal fields must be nonnegative and match the grid",
        ));
    }
    if !options.b.is_finite()
        || options.b <= 0.
        || !options.c.is_finite()
        || options.c < 0.
        || !options.q_min.is_finite()
        || options.q_min <= 0.
        || !options.q_cut.is_finite()
        || options.q_cut <= options.q_min
        || !(2..=64).contains(&options.nodes)
        || !(2..=8).contains(&options.padding)
    {
        return Err(invalid("invalid nonlocal parameters or interpolation mesh"));
    }
    if (options.q_cut / options.q_min).ln() / ((options.nodes - 1) as f64) < 1e-2 {
        return Err(invalid(
            "nonlocal log-mesh nodes must be separated by at least 0.01",
        ));
    }
    let mut padded = shape;
    if !grid.periodic {
        for a in 0..3 {
            padded[a] = fast_len(
                shape[a]
                    .checked_mul(options.padding)
                    .ok_or(mandacaru_math::Error::Overflow)?,
            )?;
        }
    }
    let size = product(&padded)?;
    let half = padded[2] / 2 + 1;
    let spectrum = product(&[padded[0], padded[1], half])?;
    let nodes = options.nodes;
    let splines = Cardinals::new(ctx, options)?;
    let mut mesh = ctx.allocate::<f64>(nodes)?;
    for a in 0..nodes {
        mesh.as_mut_slice()[a] = (options.q_min.ln() + a as f64 * splines.step).exp();
    }
    let mut transforms = ctx.allocate::<Complex<S>>(product(&[nodes, spectrum])?)?;
    let mut fft = Fft3::<S>::new(ctx, padded)?;
    let mut work = ctx.allocate::<Complex<S>>(size)?;
    let mut wave = ctx.allocate::<S>(spectrum)?;
    {
        let periodic = if grid.periodic {
            Some(mandacaru_math::reciprocal::norms(ctx, grid)?)
        } else {
            None
        };
        for i in 0..padded[0] {
            for j in 0..padded[1] {
                for k in 0..half {
                    // The wave numbers are float64 geometry, rounded once into `S`.
                    wave.as_mut_slice()[(i * padded[1] + j) * half + k] =
                        S::constant(if let Some(ref norms) = periodic {
                            norms.as_slice()[(i * padded[1] + j) * padded[2] + k]
                        } else {
                            wave_squared(padded, &grid.step, [i, j, k], false).sqrt()
                        });
                }
            }
        }
    }
    for a in 0..nodes {
        work.as_mut_slice().fill(Complex::<S>::default());
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let g = (i * shape[1] + j) * shape[2] + k;
                    work.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] =
                        Complex::new(local(density[g], sigma[g], options, &splines, a).0, S::ZERO);
                }
            }
        }
        fft.transform(work.as_mut_slice(), false)?;
        for row in 0..padded[0] * padded[1] {
            transforms.as_mut_slice()[a * spectrum + row * half..a * spectrum + (row + 1) * half]
                .copy_from_slice(&work.as_slice()[row * padded[2]..row * padded[2] + half]);
        }
    }
    Ok(Spectra {
        shape,
        padded,
        half,
        spectrum,
        nodes,
        splines,
        mesh,
        transforms,
        wave,
        fft,
        work,
    })
}

/// Tabulating the smooth analytic radial transform avoids exponentials on every FFT frequency.
/// The same table, interpolated linearly, is used in the energy, the response and the strain.
const TABLE_SCALE: f64 = 800.;

struct Table<S: Scalar = f64> {
    values: Buffer<S>,
    count: usize,
    nodes: usize,
}
impl<S: Scalar> Table<S> {
    /// The table is the analytic float64 transform sampled on its grid, each value rounded once.
    fn new(ctx: &Context, mesh: &[f64], wave: &[S]) -> Result<Self> {
        let nodes = mesh.len();
        let maximum = wave.iter().map(|k| k.report()).fold(0f64, f64::max);
        let count_float = (maximum * TABLE_SCALE).ceil() + 2.;
        if count_float > usize::MAX as f64 {
            return Err(mandacaru_math::Error::Overflow);
        }
        let count = count_float as usize;
        let mut values = ctx.allocate::<S>(product(&[nodes, nodes, count])?)?;
        for a in 0..nodes {
            for b in a..nodes {
                for k in 0..count {
                    let value =
                        S::constant(kernel_transform(mesh[a], mesh[b], k as f64 / TABLE_SCALE)?);
                    values.as_mut_slice()[(a * nodes + b) * count + k] = value;
                    values.as_mut_slice()[(b * nodes + a) * count + k] = value;
                }
            }
        }
        Ok(Self {
            values,
            count,
            nodes,
        })
    }
    /// The kernel of the mesh pair `(a, b)` at wave number `k`, and the slope in `k` of the
    /// chord it is interpolated on (the derivative of the energy as discretized).
    fn kernel(&self, a: usize, b: usize, k: S) -> (S, S) {
        let position = k * S::constant(TABLE_SCALE);
        let index = position.report() as usize;
        let fraction = position - S::constant(index as f64);
        let row = (a * self.nodes + b) * self.count;
        let low = self.values.as_slice()[row + index];
        let high = self.values.as_slice()[row + index + 1];
        (
            low * (S::ONE - fraction) + high * fraction,
            (high - low) * S::constant(TABLE_SCALE),
        )
    }
}

pub fn evaluate<S: Scalar>(
    ctx: &Context,
    grid: &SpatialGrid,
    density: &[S],
    sigma: &[S],
    options: Options,
) -> Result<TermsOf<S>> {
    let n = grid.index.points();
    let mut s = spectra(ctx, grid, density, sigma, &options)?;
    let (shape, padded, nodes) = (s.shape, s.padded, s.nodes);
    let table = Table::new(ctx, s.mesh.as_slice(), s.wave.as_slice())?;
    let correction = S::constant(beta(options.b));
    let dv = S::constant(grid.index.dv());
    let mut result = TermsOf {
        energy: correction * running_sum(density.iter().copied()) * dv,
        density: ctx.allocate::<S>(n)?,
        sigma: ctx.allocate::<S>(n)?,
    };
    result.density.as_mut_slice().fill(correction);
    for a in 0..nodes {
        convolve(&mut s, &table, None, a)?;
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let g = (i * shape[1] + j) * shape[2] + k;
                    let u = s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
                    let (theta, dn, ds) = local(density[g], sigma[g], &options, &s.splines, a);
                    result.energy -= S::constant(0.75) * theta * u * dv;
                    result.density.as_mut_slice()[g] -= S::constant(1.5) * u * dn;
                    result.sigma.as_mut_slice()[g] -= S::constant(1.5) * u * ds;
                }
            }
        }
    }
    if !result.energy.report().is_finite()
        || result
            .density
            .as_slice()
            .iter()
            .chain(result.sigma.as_slice())
            .any(|v| !v.report().is_finite())
    {
        return Err(invalid("nonfinite nonlocal correlation result"));
    }
    Ok(result)
}

/// `u_a = sum_b Phi_ab * f_b` of mesh node `a` into `s.work` (real space, the padded grid): the
/// convolution of the local functions' transforms `f_b` (`s.transforms` when `source` is `None`)
/// with the tabulated kernel, the negative z frequencies rebuilt from Hermitian symmetry.
fn convolve<S: Scalar>(
    s: &mut Spectra<S>,
    table: &Table<S>,
    source: Option<&[Complex<S>]>,
    a: usize,
) -> Result<()> {
    let (padded, half, spectrum, nodes) = (s.padded, s.half, s.spectrum, s.nodes);
    s.work.as_mut_slice().fill(Complex::<S>::default());
    for b in 0..nodes {
        for g in 0..spectrum {
            let kernel = table.kernel(a, b, s.wave.as_slice()[g]).0;
            let full_index = (g / half) * padded[2] + g % half;
            let value = match source {
                Some(f) => f[b * spectrum + g],
                None => s.transforms.as_slice()[b * spectrum + g],
            };
            s.work.as_mut_slice()[full_index] += value * kernel;
        }
    }
    // Reconstruct negative z frequencies from Hermitian symmetry. Real
    // inputs need only half-spectrum storage across the interpolation mesh.
    for i in 0..padded[0] {
        for j in 0..padded[1] {
            for k in half..padded[2] {
                let mirror = (((padded[0] - i) % padded[0]) * padded[1]
                    + (padded[1] - j) % padded[1])
                    * padded[2]
                    + padded[2]
                    - k;
                s.work.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] =
                    s.work.as_slice()[mirror].conj();
            }
        }
    }
    s.fft.transform(s.work.as_mut_slice(), true)
}

/// Real numbers and forward-mode duals over them: the exact derivatives of the local functions
/// `theta_a(n, sigma)` the nonlocal kernel needs (the energy is a quadratic form in them, so its
/// second derivative takes their first and second derivatives and nothing else).
trait Real:
    Copy
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    fn constant(v: f64) -> Self;
    fn value(self) -> f64;
    fn exp(self) -> Self;
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn powf(self, p: f64) -> Self;
}

impl Real for f64 {
    fn constant(v: f64) -> Self {
        v
    }
    fn value(self) -> f64 {
        self
    }
    fn exp(self) -> Self {
        f64::exp(self)
    }
    fn exp_m1(self) -> Self {
        f64::exp_m1(self)
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn powf(self, p: f64) -> Self {
        f64::powf(self, p)
    }
}

/// `v + d e` with `e^2 = 0`.
#[derive(Clone, Copy, Debug)]
struct Dual<T> {
    v: T,
    d: T,
}

impl<T: Real> std::ops::Add for Dual<T> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Dual {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }
}
impl<T: Real> std::ops::Sub for Dual<T> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Dual {
            v: self.v - o.v,
            d: self.d - o.d,
        }
    }
}
impl<T: Real> std::ops::Mul for Dual<T> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Dual {
            v: self.v * o.v,
            d: self.v * o.d + self.d * o.v,
        }
    }
}
// The quotient rule subtracts the slope of the divisor.
#[allow(clippy::suspicious_arithmetic_impl)]
impl<T: Real> std::ops::Div for Dual<T> {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        Dual {
            v: self.v / o.v,
            d: (self.d * o.v - self.v * o.d) / (o.v * o.v),
        }
    }
}
impl<T: Real> std::ops::Neg for Dual<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Dual {
            v: -self.v,
            d: -self.d,
        }
    }
}
impl<T: Real> Real for Dual<T> {
    fn constant(v: f64) -> Self {
        Dual {
            v: T::constant(v),
            d: T::constant(0.),
        }
    }
    fn value(self) -> f64 {
        self.v.value()
    }
    fn exp(self) -> Self {
        let e = self.v.exp();
        Dual {
            v: e,
            d: self.d * e,
        }
    }
    fn exp_m1(self) -> Self {
        Dual {
            v: self.v.exp_m1(),
            d: self.d * self.v.exp(),
        }
    }
    fn ln(self) -> Self {
        Dual {
            v: self.v.ln(),
            d: self.d / self.v,
        }
    }
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Dual {
            v: s,
            d: self.d / (s * T::constant(2.)),
        }
    }
    fn powf(self, p: f64) -> Self {
        Dual {
            v: self.v.powf(p),
            d: self.d * self.v.powf(p - 1.) * T::constant(p),
        }
    }
}

/// Truncated second-order Taylor series `c[0] + c[1] t + c[2] t^2` (for the third derivative of
/// the nonlocal correlation energy along a density curve).
#[derive(Clone, Copy, Debug)]
struct Taylor2([f64; 3]);

impl std::ops::Add for Taylor2 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
}
impl std::ops::Sub for Taylor2 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl std::ops::Mul for Taylor2 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self([
            self.0[0] * o.0[0],
            self.0[0] * o.0[1] + self.0[1] * o.0[0],
            self.0[0] * o.0[2] + self.0[1] * o.0[1] + self.0[2] * o.0[0],
        ])
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl std::ops::Div for Taylor2 {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let q0 = self.0[0] / o.0[0];
        let q1 = (self.0[1] - q0 * o.0[1]) / o.0[0];
        let q2 = (self.0[2] - q1 * o.0[1] - q0 * o.0[2]) / o.0[0];
        Self([q0, q1, q2])
    }
}
impl std::ops::Neg for Taylor2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2]])
    }
}
impl Real for Taylor2 {
    fn constant(v: f64) -> Self {
        Self([v, 0., 0.])
    }
    fn value(self) -> f64 {
        self.0[0]
    }
    fn exp(self) -> Self {
        let e0 = self.0[0].exp();
        Self([
            e0,
            e0 * self.0[1],
            e0 * (self.0[2] + 0.5 * self.0[1] * self.0[1]),
        ])
    }
    fn exp_m1(self) -> Self {
        let e0 = self.0[0].exp();
        Self([
            self.0[0].exp_m1(),
            e0 * self.0[1],
            e0 * (self.0[2] + 0.5 * self.0[1] * self.0[1]),
        ])
    }
    fn ln(self) -> Self {
        let inv = 1. / self.0[0];
        let l1 = self.0[1] * inv;
        Self([self.0[0].ln(), l1, (self.0[2] - 0.5 * self.0[1] * l1) * inv])
    }
    fn sqrt(self) -> Self {
        let s0 = self.0[0].sqrt();
        let s1 = 0.5 * self.0[1] / s0;
        Self([s0, s1, (0.5 * self.0[2] - 0.5 * s1 * s1) / s0])
    }
    fn powf(self, p: f64) -> Self {
        let p1 = p * self.0[0].powf(p - 1.);
        let p2 = 0.5 * p * (p - 1.) * self.0[0].powf(p - 2.);
        Self([
            self.0[0].powf(p),
            p1 * self.0[1],
            p1 * self.0[2] + p2 * self.0[1] * self.0[1],
        ])
    }
}

/// `theta_a(n, sigma)` of [`local`] in any [`Real`]: the same function, its derivatives exact.
fn theta<T: Real>(n: T, sigma: T, options: &Options, splines: &Cardinals, column: usize) -> T {
    let c = T::constant;
    if n.value() <= 1e-12 {
        return c(0.);
    }
    let kappa = n.powf(1. / 6.) * c(options.b * 1.5 * PI * (9. * PI).powf(-1. / 6.));
    let ratio = sigma / (n * n);
    let gap2 = ratio * ratio * c(options.c);
    let omega = (gap2 + n * c(4. * PI / 3.)).sqrt();
    let q = omega / kappa;
    // The saturation `h(q)`, constant above `2 q_c` as in [`saturation`].
    let cut = options.q_cut;
    let h = if q.value() >= 2. * cut {
        c(cut)
    } else {
        let x = q / c(cut);
        let (mut sum, mut power) = (c(0.), c(1.));
        for m in 1..=12 {
            power = power * x;
            sum = sum + power / c(m as f64);
        }
        -(-sum).exp_m1() * c(cut)
    };
    // The cardinal spline, clipped (and so constant) outside its mesh as in [`Cardinals::value`].
    let clipped = if h.value() <= splines.lo {
        c(splines.lo)
    } else if h.value() > splines.hi {
        c(splines.hi)
    } else {
        h
    };
    let x = (clipped.ln() - c(splines.lo.ln())) / c(splines.step);
    let i = (x.value().floor() as usize).min(splines.nodes - 2);
    let t = x - c(i as f64);
    let a = c(1.) - t;
    let yi = f64::from(i == column);
    let yj = f64::from(i + 1 == column);
    let mi = splines.second.as_slice()[i * splines.nodes + column];
    let mj = splines.second.as_slice()[(i + 1) * splines.nodes + column];
    let p = a * c(yi)
        + t * c(yj)
        + ((a * a * a - a) * c(mi) + (t * t * t - t) * c(mj)) * c(splines.step.powi(2) / 6.);
    let weight = n * kappa.powf(-1.5);
    weight * p
}

/// The reference fields of a total-density response of the rVV10 correlation: the total density
/// (partial core included), its gradient through the ground state's operator, the squared
/// gradient as the ground state contracts it (zero where the density is below `1e-10`), and the
/// ground state's `dE/dsigma`.
pub struct Reference {
    pub total: Buffer<f64>,
    pub gradient: Buffer<f64>,
    pub sigma: Buffer<f64>,
    pub v_sigma: Buffer<f64>,
    pub options: Options,
}

impl Reference {
    /// The reference of the total density `total` with the gradient operator `op` (the one the
    /// ground state differentiates with).
    pub fn new<G: crate::grid_xc::GradientOperator>(
        ctx: &Context,
        grid: &SpatialGrid,
        op: &mut G,
        total: &[f64],
        options: Options,
    ) -> Result<Self> {
        let n = grid.index.points();
        let total = ctx.copy_slice(total)?;
        let mut gradient = ctx.allocate::<f64>(product(&[3, n])?)?;
        crate::grid_xc::field_gradients(op, total.as_slice(), 1, n, gradient.as_mut_slice())?;
        let mut sigma = ctx.allocate::<f64>(n)?;
        for k in 0..n {
            sigma.as_mut_slice()[k] = if total.as_slice()[k] > 1e-10 {
                (0..3).map(|a| gradient.as_slice()[a * n + k].powi(2)).sum()
            } else {
                0.
            };
        }
        let terms = evaluate(ctx, grid, total.as_slice(), sigma.as_slice(), options)?;
        Ok(Self {
            total,
            gradient,
            sigma,
            v_sigma: terms.sigma,
            options,
        })
    }

    /// The change of the rVV10 potential `v = dE/dn - div(2 dE/dsigma grad n)` caused by the
    /// total-density change `change`, through `op`: `dv = dv_n - div(2 dv_sigma grad n + 2
    /// v_sigma grad dn)` with `(dv_n, dv_sigma)` the kernel of [`response`] along
    /// `(dn, dsigma = 2 grad n . grad dn)` (zero where the reference's `sigma` is cut).
    pub fn potential_change<G: crate::grid_xc::GradientOperator>(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        op: &mut G,
        change: &[f64],
    ) -> Result<Buffer<f64>> {
        let n = grid.index.points();
        let mut slope = ctx.allocate::<f64>(product(&[3, n])?)?;
        crate::grid_xc::field_gradients(op, change, 1, n, slope.as_mut_slice())?;
        let (g, s) = (self.gradient.as_slice(), slope.as_slice());
        let mut dsigma = ctx.allocate::<f64>(n)?;
        for k in 0..n {
            dsigma.as_mut_slice()[k] = if self.total.as_slice()[k] > 1e-10 {
                2. * (0..3).map(|a| g[a * n + k] * s[a * n + k]).sum::<f64>()
            } else {
                0.
            };
        }
        let (mut dv, dv_sigma) = response(
            ctx,
            grid,
            (self.total.as_slice(), self.sigma.as_slice()),
            (change, dsigma.as_slice()),
            self.options,
        )?;
        let mut flux = ctx.allocate::<f64>(product(&[3, n])?)?;
        for a in 0..3 {
            for k in 0..n {
                flux.as_mut_slice()[a * n + k] = 2.
                    * (dv_sigma.as_slice()[k] * g[a * n + k]
                        + self.v_sigma.as_slice()[k] * s[a * n + k]);
            }
        }
        let mut work = ctx.allocate::<f64>(n)?;
        crate::grid_xc::subtract_divergence(
            op,
            flux.as_slice(),
            1,
            n,
            dv.as_mut_slice(),
            work.as_mut_slice(),
        )?;
        Ok(dv)
    }

    /// First and half-second changes `(dv1, dv2)` of the rVV10 potential along the total-density
    /// curve `T(t) = T_0 + t change + t^2 curvature` (`d^2 v / dt^2 = 2 dv2`): the third-order
    /// nonlocal response needed for excited-state forces.
    pub fn second_change<G: crate::grid_xc::GradientOperator>(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        op: &mut G,
        change: &[f64],
        curvature: Option<&[f64]>,
    ) -> Result<(Buffer<f64>, Buffer<f64>)> {
        let n = grid.index.points();
        if change.len() != n {
            return Err(invalid("a nonlocal second change must match the grid"));
        }
        finite(change, "nonlocal density change")?;
        if let Some(c) = curvature {
            if c.len() != n {
                return Err(invalid("a nonlocal curvature must match the grid"));
            }
            finite(c, "nonlocal density curvature")?;
        }
        let mut slope1 = ctx.allocate::<f64>(product(&[3, n])?)?;
        crate::grid_xc::field_gradients(op, change, 1, n, slope1.as_mut_slice())?;
        let slope2 = if let Some(c) = curvature {
            let mut s2 = ctx.allocate::<f64>(product(&[3, n])?)?;
            crate::grid_xc::field_gradients(op, c, 1, n, s2.as_mut_slice())?;
            Some(s2)
        } else {
            None
        };
        let (g0, g1) = (self.gradient.as_slice(), slope1.as_slice());
        let g2 = slope2.as_ref().map(|b| b.as_slice());
        let mut dsigma1 = ctx.allocate::<f64>(n)?;
        let mut dsigma2 = ctx.allocate::<f64>(n)?;
        for k in 0..n {
            if self.total.as_slice()[k] > 1e-10 {
                let mut dot01 = 0.;
                let mut sq1 = 0.;
                let mut dot02 = 0.;
                for a in 0..3 {
                    let v0 = g0[a * n + k];
                    let v1 = g1[a * n + k];
                    dot01 += v0 * v1;
                    sq1 += v1 * v1;
                    if let Some(g2) = g2 {
                        dot02 += v0 * g2[a * n + k];
                    }
                }
                dsigma1.as_mut_slice()[k] = 2. * dot01;
                dsigma2.as_mut_slice()[k] = sq1 + 2. * dot02;
            }
        }
        let (mut dv1, mut dv2, dv_s1, dv_s2) = second_response(
            ctx,
            grid,
            (self.total.as_slice(), self.sigma.as_slice()),
            (change, dsigma1.as_slice()),
            (curvature, dsigma2.as_slice()),
            self.options,
        )?;
        let mut flux1 = ctx.allocate::<f64>(product(&[3, n])?)?;
        let mut flux2 = ctx.allocate::<f64>(product(&[3, n])?)?;
        let v_s0 = self.v_sigma.as_slice();
        let (vs1, vs2) = (dv_s1.as_slice(), dv_s2.as_slice());
        for a in 0..3 {
            for k in 0..n {
                let idx = a * n + k;
                flux1.as_mut_slice()[idx] = 2. * (vs1[k] * g0[idx] + v_s0[k] * g1[idx]);
                flux2.as_mut_slice()[idx] = 2.
                    * (vs2[k] * g0[idx] + vs1[k] * g1[idx] + v_s0[k] * g2.map_or(0., |s| s[idx]));
            }
        }
        let mut work = ctx.allocate::<f64>(n)?;
        crate::grid_xc::subtract_divergence(
            op,
            flux1.as_slice(),
            1,
            n,
            dv1.as_mut_slice(),
            work.as_mut_slice(),
        )?;
        crate::grid_xc::subtract_divergence(
            op,
            flux2.as_slice(),
            1,
            n,
            dv2.as_mut_slice(),
            work.as_mut_slice(),
        )?;
        Ok((dv1, dv2))
    }
}

/// First and half-second changes `(dv_n1, dv_n2, dv_s1, dv_s2)` of `(dE/dn, dE/dsigma)` along the
/// curve `n(t) = n_0 + t dn1 + t^2 dn2`, `sigma(t) = sigma_0 + t ds1 + t^2 ds2`.
type SecondResponse = (Buffer<f64>, Buffer<f64>, Buffer<f64>, Buffer<f64>);

fn second_response(
    ctx: &Context,
    grid: &SpatialGrid,
    fields: (&[f64], &[f64]),
    first: (&[f64], &[f64]),
    second: (Option<&[f64]>, &[f64]),
    options: Options,
) -> Result<SecondResponse> {
    ctx.run(|| {
        let (density, sigma) = fields;
        let (dn1, ds1) = first;
        let (dn2, ds2) = second;
        let n = grid.index.points();
        let mut s = spectra(ctx, grid, density, sigma, &options)?;
        let (shape, padded, half, spectrum, nodes) =
            (s.shape, s.padded, s.half, s.spectrum, s.nodes);
        let table = Table::new(ctx, s.mesh.as_slice(), s.wave.as_slice())?;
        let local = |splines: &Cardinals, g: usize, a: usize, inner_n: bool| {
            let (on, os) = if inner_n { (1., 0.) } else { (0., 1.) };
            let x = Dual {
                v: Taylor2([density[g], dn1[g], dn2.map_or(0., |c| c[g])]),
                d: Taylor2([on, 0., 0.]),
            };
            let y = Dual {
                v: Taylor2([sigma[g], ds1[g], ds2[g]]),
                d: Taylor2([os, 0., 0.]),
            };
            theta(x, y, &options, splines, a)
        };
        let mut first_spec = ctx.allocate::<C64>(product(&[nodes, spectrum])?)?;
        let mut second_spec = ctx.allocate::<C64>(product(&[nodes, spectrum])?)?;
        let mut work2 = ctx.allocate::<C64>(product(&padded)?)?;
        for a in 0..nodes {
            s.work.as_mut_slice().fill(C64::default());
            work2.as_mut_slice().fill(C64::default());
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    for k in 0..shape[2] {
                        let g = (i * shape[1] + j) * shape[2] + k;
                        let val = local(&s.splines, g, a, true).v.0;
                        let dst = (i * padded[1] + j) * padded[2] + k;
                        s.work.as_mut_slice()[dst] = C64::new(val[1], 0.);
                        work2.as_mut_slice()[dst] = C64::new(val[2], 0.);
                    }
                }
            }
            s.fft.transform(s.work.as_mut_slice(), false)?;
            s.fft.transform(work2.as_mut_slice(), false)?;
            for row in 0..padded[0] * padded[1] {
                let dst = a * spectrum + row * half..a * spectrum + (row + 1) * half;
                let src = row * padded[2]..row * padded[2] + half;
                first_spec.as_mut_slice()[dst.clone()]
                    .copy_from_slice(&s.work.as_slice()[src.clone()]);
                second_spec.as_mut_slice()[dst].copy_from_slice(&work2.as_slice()[src]);
            }
        }
        drop(work2);
        let mut dv_n1 = ctx.allocate::<f64>(n)?;
        let mut dv_n2 = ctx.allocate::<f64>(n)?;
        let mut dv_s1 = ctx.allocate::<f64>(n)?;
        let mut dv_s2 = ctx.allocate::<f64>(n)?;
        let mut u0 = ctx.allocate::<f64>(n)?;
        let mut u1 = ctx.allocate::<f64>(n)?;
        for a in 0..nodes {
            convolve(&mut s, &table, None, a)?;
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    for k in 0..shape[2] {
                        let g = (i * shape[1] + j) * shape[2] + k;
                        u0.as_mut_slice()[g] =
                            s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
                    }
                }
            }
            convolve(&mut s, &table, Some(first_spec.as_slice()), a)?;
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    for k in 0..shape[2] {
                        let g = (i * shape[1] + j) * shape[2] + k;
                        u1.as_mut_slice()[g] =
                            s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
                    }
                }
            }
            convolve(&mut s, &table, Some(second_spec.as_slice()), a)?;
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    for k in 0..shape[2] {
                        let g = (i * shape[1] + j) * shape[2] + k;
                        let u2g = s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
                        let (u0g, u1g) = (u0.as_slice()[g], u1.as_slice()[g]);
                        let pn = local(&s.splines, g, a, true).d.0;
                        let ps = local(&s.splines, g, a, false).d.0;
                        dv_n1.as_mut_slice()[g] -= 1.5 * (u1g * pn[0] + u0g * pn[1]);
                        dv_n2.as_mut_slice()[g] -= 1.5 * (u2g * pn[0] + u1g * pn[1] + u0g * pn[2]);
                        dv_s1.as_mut_slice()[g] -= 1.5 * (u1g * ps[0] + u0g * ps[1]);
                        dv_s2.as_mut_slice()[g] -= 1.5 * (u2g * ps[0] + u1g * ps[1] + u0g * ps[2]);
                    }
                }
            }
        }
        if dv_n1
            .as_slice()
            .iter()
            .chain(dv_n2.as_slice())
            .chain(dv_s1.as_slice())
            .chain(dv_s2.as_slice())
            .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite nonlocal second response"));
        }
        Ok((dv_n1, dv_n2, dv_s1, dv_s2))
    })
}

/// The kernel of the rVV10 correlation: the change `(dv_n, dv_sigma)` of its
/// potentials `dE/dn`, `dE/dsigma` along the change `(dn, dsigma)` of the fields it reads, the
/// density and its squared gradient (`sigma` is an independent field here; the caller carries
/// `dsigma = 2 grad n . grad dn` and contracts `dv_sigma` back, as for a GGA). The energy
/// `E = beta int n - 3/4 sum_ab int int theta_a Phi_ab theta_b` is a quadratic form in the local
/// functions `theta_a`, so
/// `dv_n = -3/2 sum_a [du_a d(theta_a)/dn + u_a d(d theta_a / dn)]` with `u_a = sum_b Phi_ab *
/// theta_b` and `du_a = sum_b Phi_ab * d theta_b` (and the same for `sigma`): the convolution is
/// the energy's own (the same table and padding), the local derivatives exact (forward-mode duals
/// over the same function).
pub fn response(
    ctx: &Context,
    grid: &SpatialGrid,
    fields: (&[f64], &[f64]),
    change: (&[f64], &[f64]),
    options: Options,
) -> Result<(Buffer<f64>, Buffer<f64>)> {
    ctx.run(|| {
        let (density, sigma) = fields;
        let (dn, dsigma) = change;
        let n = grid.index.points();
        if dn.len() != n || dsigma.len() != n {
            return Err(invalid("a nonlocal change must match the grid"));
        }
        finite(dn, "nonlocal density change")?;
        finite(dsigma, "nonlocal gradient-contraction change")?;
        let mut s = spectra(ctx, grid, density, sigma, &options)?;
        let (shape, padded, half, spectrum, nodes) =
            (s.shape, s.padded, s.half, s.spectrum, s.nodes);
        let table = Table::new(ctx, s.mesh.as_slice(), s.wave.as_slice())?;
        // The local derivatives at every node and point: `(theta_n, theta_s)` and their changes
        // `(d theta_n, d theta_s)` from two nested duals (inner: the partial; outer: the change),
        // and `d theta` itself.
        let local = |splines: &Cardinals, g: usize, a: usize, inner_n: bool| {
            let (on, os) = if inner_n { (1., 0.) } else { (0., 1.) };
            let x = Dual {
                v: Dual {
                    v: density[g],
                    d: on,
                },
                d: Dual { v: dn[g], d: 0. },
            };
            let y = Dual {
                v: Dual { v: sigma[g], d: os },
                d: Dual {
                    v: dsigma[g],
                    d: 0.,
                },
            };
            theta(x, y, &options, splines, a)
        };
        let mut changes = ctx.allocate::<C64>(product(&[nodes, spectrum])?)?;
        for a in 0..nodes {
            s.work.as_mut_slice().fill(C64::default());
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    for k in 0..shape[2] {
                        let g = (i * shape[1] + j) * shape[2] + k;
                        let change = local(&s.splines, g, a, true).d.v;
                        s.work.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] =
                            C64::new(change, 0.);
                    }
                }
            }
            s.fft.transform(s.work.as_mut_slice(), false)?;
            for row in 0..padded[0] * padded[1] {
                changes.as_mut_slice()[a * spectrum + row * half..a * spectrum + (row + 1) * half]
                    .copy_from_slice(&s.work.as_slice()[row * padded[2]..row * padded[2] + half]);
            }
        }
        let mut dv_n = ctx.allocate::<f64>(n)?;
        let mut dv_sigma = ctx.allocate::<f64>(n)?;
        dv_n.as_mut_slice().fill(0.);
        dv_sigma.as_mut_slice().fill(0.);
        let mut u = ctx.allocate::<f64>(n)?;
        for a in 0..nodes {
            convolve(&mut s, &table, None, a)?;
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    for k in 0..shape[2] {
                        let g = (i * shape[1] + j) * shape[2] + k;
                        u.as_mut_slice()[g] =
                            s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
                    }
                }
            }
            convolve(&mut s, &table, Some(changes.as_slice()), a)?;
            for i in 0..shape[0] {
                for j in 0..shape[1] {
                    for k in 0..shape[2] {
                        let g = (i * shape[1] + j) * shape[2] + k;
                        let du = s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
                        let (by_n, by_s) = (
                            local(&s.splines, g, a, true),
                            local(&s.splines, g, a, false),
                        );
                        let ug = u.as_slice()[g];
                        dv_n.as_mut_slice()[g] -= 1.5 * (du * by_n.v.d + ug * by_n.d.d);
                        dv_sigma.as_mut_slice()[g] -= 1.5 * (du * by_s.v.d + ug * by_s.d.d);
                    }
                }
            }
        }
        if dv_n
            .as_slice()
            .iter()
            .chain(dv_sigma.as_slice())
            .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite nonlocal kernel"));
        }
        Ok((dv_n, dv_sigma))
    })
}

/// `dE_nl / d eps_ab` at fixed node values of the density and its gradient contraction, WITHOUT
/// the volume element: the part of the strain derivative of the correlation energy that the
/// grid-integral Jacobian `delta_ab E_nl`, the spectral gradient (through the `sigma` response of
/// [`Terms`]) and the density response do not carry.
///
/// The energy on a periodic grid of `N` nodes is
/// `E = beta dv sum n - 3/4 (dv / N) sum_G w_G sum_ab Phi_ab(|G|) Re[conj(theta_a(G)) theta_b(G)]`
/// over the stored half spectrum (`w_G = 2` off the `k_z = 0` and Nyquist planes, which Hermitian
/// symmetry repeats), `theta_a(G)` the unnormalized FFT of the local function of mesh node `a`.
/// `dv` carries the Jacobian; the node values `theta_a` are fixed, so only the kernel's wave
/// number moves, `d |G| / d eps_ab = -G_a G_b / |G|` per alias vector, through the chord of the
/// interpolation table the energy uses:
/// `g_ab = +3/4 (dv / N) sum_G w_G sum_ab Phi'_ab(|G|) Re[...] G_a G_b / |G|`.
pub fn strain<S: Scalar>(
    ctx: &Context,
    grid: &SpatialGrid,
    density: &[S],
    sigma: &[S],
    options: Options,
) -> Result<[[S; 3]; 3]> {
    ctx.run(|| {
        if !grid.periodic {
            return Err(invalid(
                "the nonlocal strain derivative is defined for a periodic grid",
            ));
        }
        let s = spectra(ctx, grid, density, sigma, &options)?;
        let table = Table::new(ctx, s.mesh.as_slice(), s.wave.as_slice())?;
        let n = grid.index.points();
        let prefactor = S::constant(-0.75 * grid.index.dv() / n as f64);
        let mut weights = ctx.allocate::<S>(n)?;
        for row in 0..s.padded[0] * s.padded[1] {
            for k in 0..s.half {
                let g = row * s.half + k;
                // Planes that are their own Hermitian mirror count once.
                let multiplicity = S::constant(
                    if k == 0 || (s.padded[2] % 2 == 0 && k == s.padded[2] / 2) {
                        1.
                    } else {
                        2.
                    },
                );
                let mut sum = S::ZERO;
                for a in 0..s.nodes {
                    let ta = s.transforms.as_slice()[a * s.spectrum + g];
                    for b in 0..s.nodes {
                        let tb = s.transforms.as_slice()[b * s.spectrum + g];
                        let slope = table.kernel(a, b, s.wave.as_slice()[g]).1;
                        sum += slope * (ta.re * tb.re + ta.im * tb.im);
                    }
                }
                weights.as_mut_slice()[row * s.padded[2] + k] = prefactor * multiplicity * sum;
            }
        }
        mandacaru_math::reciprocal::norm_strain(ctx, grid, weights.as_slice())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The float32 local functions stay finite down to the density cut, where `n^4` underflows
    /// float32 (`0 / 0` at `sigma = 0`, `inf` past it): `sigma dtheta/dsigma` follows float64 to
    /// float32 rounding of its largest value over each density.
    #[test]
    fn float32_local_functions_are_finite_where_the_fourth_power_underflows() {
        let ctx = Context::new(Some(1), 1 << 24).unwrap();
        let options = Options::default();
        let splines = Cardinals::new(&ctx, &options).unwrap();
        for n in [2e-12f64, 1e-11, 3e-11, 1e-10, 1e-8, 1e-4, 1e-1] {
            for column in [0, options.nodes / 2, options.nodes - 1] {
                let mut wide: Vec<f64> = vec![];
                let mut narrow: Vec<f64> = vec![];
                for s in [0f64, 1e-30, 1e-24, 1e-20, 1e-12, 1e-6, 1.] {
                    let sigma = s * n;
                    let (t, dn, ds): (f64, f64, f64) = local(n, sigma, &options, &splines, column);
                    let (t32, dn32, ds32) =
                        local(n as f32, sigma as f32, &options, &splines, column);
                    assert!(
                        t32.is_finite() && dn32.is_finite() && ds32.is_finite(),
                        "{n} {s}"
                    );
                    assert!(t.is_finite() && dn.is_finite() && ds.is_finite());
                    wide.push(sigma * ds);
                    narrow.push(f64::from(sigma as f32) * f64::from(ds32));
                }
                let scale = wide.iter().fold(0f64, |a, v| a.max(v.abs()));
                for (a, b) in wide.iter().zip(&narrow) {
                    assert!(
                        (a - b).abs() <= 1e-3 * scale + 1e-30,
                        "{n}: {a} against {b}"
                    );
                }
            }
        }
    }
    #[test]
    fn analytic_transform_matches_independent_radial_quadrature() {
        let steps = 200_000;
        let maximum = 400.;
        let h = maximum / steps as f64;
        for (a, b) in [(0.05, 0.05), (0.01, 0.3), (0.2, 0.07)] {
            for k in [0., 0.4, 2.] {
                let mut value = 0.;
                for i in 0..=steps {
                    let r = i as f64 * h;
                    let kr: f64 = k * r;
                    let sinc = if kr == 0. { 1. } else { kr.sin() / kr };
                    let r2 = r * r;
                    let phi = 1. / ((a * r2 + 1.) * (b * r2 + 1.) * ((a + b) * r2 + 2.));
                    let weight = if i == 0 || i == steps {
                        1.
                    } else if i % 2 == 0 {
                        2.
                    } else {
                        4.
                    };
                    value += weight * 4. * PI * r2 * phi * sinc;
                }
                value *= h / 3.;
                if k == 0. {
                    value += 4. * PI / (3. * a * b * (a + b) * maximum.powi(3));
                }
                let analytic = kernel_transform(a, b, k).unwrap();
                assert!((analytic - value).abs() < 1e-6 * value.abs());
            }
        }
    }
    #[test]
    fn nonorthogonal_reciprocal_alias_norms_match_reference() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let grid = SpatialGrid::new(
            [6, 6, 4],
            [0.; 3],
            [1., 0.5, 0., 0., 3f64.sqrt() / 2., 0., 0., 0., 1.2],
            true,
        )
        .unwrap();
        let norms = mandacaru_math::reciprocal::norms(&ctx, &grid).unwrap();
        for (index, expected) in [
            ([0, 0, 0], 0.),
            ([3, 0, 0], 3.627598728468436),
            ([3, 3, 0], 3.627598728468436),
            ([0, 3, 2], 4.473629899755539),
            ([5, 3, 1], 3.968283205650369),
        ] {
            let k = (index[0] * 6 + index[1]) * 4 + index[2];
            assert!((norms.as_slice()[k] - expected).abs() < 2e-14);
        }
        drop(norms);
        assert_eq!(ctx.memory_used(), 0);
    }

    type FieldPerturbation = (Vec<f64>, Vec<f64>);
    type TestFields = (SpatialGrid, Vec<f64>, Vec<f64>, [FieldPerturbation; 2]);

    /// A periodic 8^3 grid of 0.45 Bohr, a smooth density with a floor (no point is cut), an
    /// independent `sigma` field, and two changes of both.
    fn fields() -> TestFields {
        let shape = [8, 8, 8];
        let h = 0.45;
        let grid =
            SpatialGrid::new(shape, [0.; 3], [h, 0., 0., 0., h, 0., 0., 0., h], true).unwrap();
        let points: Vec<[f64; 3]> = (0..512)
            .map(|g| {
                let (i, j, k) = (g / 64, (g / 8) % 8, g % 8);
                [i as f64, j as f64, k as f64].map(|v| 2. * PI * v / 8.)
            })
            .collect();
        let density: Vec<f64> = points
            .iter()
            .map(|p| 0.05 + 0.2 * (1. + p[0].cos()) * (1. + 0.5 * p[1].sin()) * (1.2 + p[2].cos()))
            .collect();
        let sigma: Vec<f64> = density
            .iter()
            .zip(&points)
            .map(|(n, p)| 0.3 * n.powf(8. / 3.) * (1. + 0.8 * (p[0] + p[2]).sin()))
            .collect();
        let change = |a: f64, b: f64| -> (Vec<f64>, Vec<f64>) {
            (
                points
                    .iter()
                    .map(|p| 0.01 * (a * p[0] + p[1]).sin())
                    .collect(),
                points
                    .iter()
                    .map(|p| 0.003 * (b * p[2] - p[0]).cos())
                    .collect(),
            )
        };
        (grid, density, sigma, [change(1., 2.), change(2., 1.)])
    }

    /// The generic local function is the energy's own: its value and its dual derivatives are the
    /// hand-written `local` (which the energy and its potentials use) at every point and node, to
    /// 1e-11 relative (measured 2.0e-12: the hand `dq/dn` subtracts two terms the duals never
    /// form).
    #[test]
    fn the_generic_local_function_is_the_energys_own() {
        let ctx = Context::new(Some(1), 64 << 20).unwrap();
        let (_, density, sigma, _) = fields();
        let options = Options::default();
        let splines = Cardinals::new(&ctx, &options).unwrap();
        let mut worst = 0f64;
        for a in 0..options.nodes {
            for g in 0..512 {
                let (value, dn, ds) = local(density[g], sigma[g], &options, &splines, a);
                let by = |on: f64, os: f64| {
                    theta(
                        Dual {
                            v: density[g],
                            d: on,
                        },
                        Dual { v: sigma[g], d: os },
                        &options,
                        &splines,
                        a,
                    )
                };
                let (n, s) = (by(1., 0.), by(0., 1.));
                for (want, got) in [(value, n.v), (dn, n.d), (ds, s.d)] {
                    worst = worst.max((want - got).abs() / want.abs().max(1e-300));
                }
            }
        }
        assert!(worst <= 1e-11, "{worst:e}");
        drop(splines);
        assert_eq!(ctx.memory_used(), 0);
    }

    /// The kernel is a Hessian: symmetric, `<d2, K d1> = <d1, K d2>`.
    #[test]
    fn the_nonlocal_kernel_is_symmetric() {
        let ctx = Context::new(Some(1), 256 << 20).unwrap();
        let (grid, density, sigma, [one, two]) = fields();
        let apply = |d: &(Vec<f64>, Vec<f64>)| {
            response(
                &ctx,
                &grid,
                (&density, &sigma),
                (&d.0, &d.1),
                Options::default(),
            )
            .unwrap()
        };
        let pair = |d: &(Vec<f64>, Vec<f64>), k: &(Buffer<f64>, Buffer<f64>)| -> f64 {
            (0..512)
                .map(|g| d.0[g] * k.0.as_slice()[g] + d.1[g] * k.1.as_slice()[g])
                .sum()
        };
        let (k1, k2) = (apply(&one), apply(&two));
        let (a, b) = (pair(&two, &k1), pair(&one, &k2));
        assert!(a.abs() > 1e-8, "a vacuous kernel {a:e}");
        assert!(
            (a - b).abs() <= 1e-10 * a.abs(),
            "<2,K1> {a:e}, <1,K2> {b:e}"
        );
        drop((k1, k2));
        assert_eq!(ctx.memory_used(), 0);
    }

    /// The potential change carries the kernel to `v = dE/dn - div(2 dE/dsigma grad n)` with the
    /// right factors and signs: the stencil derivative of a periodic grid is antisymmetric, so
    /// `<dn, dv> = <dn, dv_n> + <dsigma, dv_sigma> + 2 <v_sigma, |grad dn|^2>` exactly, with
    /// `dsigma = 2 grad n . grad dn` and the right side from `response` directly.
    #[test]
    fn the_potential_change_integrates_by_parts_to_the_kernel() {
        use crate::grid_xc::Stencil;
        let ctx = Context::new(Some(1), 256 << 20).unwrap();
        let (_, density, _, [d, _]) = fields();
        // The molecular stencil takes an isolated grid (its eighth-order central difference wraps,
        // so it is antisymmetric there too); the convolution pads it, as for a molecule.
        let h = 0.45;
        let grid =
            SpatialGrid::new([8, 8, 8], [0.; 3], [h, 0., 0., 0., h, 0., 0., 0., h], false).unwrap();
        let options = Options::default();
        let reference =
            Reference::new(&ctx, &grid, &mut Stencil(&grid), &density, options).unwrap();
        let dv = reference
            .potential_change(&ctx, &grid, &mut Stencil(&grid), &d.0)
            .unwrap();
        let n = 512;
        let mut slope = vec![0.; 3 * n];
        crate::grid_xc::field_gradients(&mut Stencil(&grid), &d.0, 1, n, &mut slope).unwrap();
        let g = reference.gradient.as_slice();
        let dsigma: Vec<f64> = (0..n)
            .map(|k| 2. * (0..3).map(|a| g[a * n + k] * slope[a * n + k]).sum::<f64>())
            .collect();
        let (dv_n, dv_s) = response(
            &ctx,
            &grid,
            (reference.total.as_slice(), reference.sigma.as_slice()),
            (&d.0, &dsigma),
            options,
        )
        .unwrap();
        let left: f64 = (0..n).map(|k| d.0[k] * dv.as_slice()[k]).sum();
        let right: f64 = (0..n)
            .map(|k| {
                let square: f64 = (0..3).map(|a| slope[a * n + k].powi(2)).sum();
                d.0[k] * dv_n.as_slice()[k]
                    + dsigma[k] * dv_s.as_slice()[k]
                    + 2. * reference.v_sigma.as_slice()[k] * square
            })
            .sum();
        assert!(left.abs() > 1e-8, "a vacuous potential change {left:e}");
        assert!(
            (left - right).abs() <= 1e-10 * left.abs(),
            "{left:e} vs {right:e}"
        );
        drop((dv, dv_n, dv_s, reference));
        assert_eq!(ctx.memory_used(), 0);
    }

    /// The kernel is the energy's own second derivative: `<d, K d>` equals `d^2 E / dt^2` along
    /// `d`, the latter from a second-order dual through the energy's quadratic form
    /// (`E'' = -3/2 dv sum_a (theta'_a du_a + theta''_a u_a)`), a different code path.
    #[test]
    fn the_nonlocal_kernel_is_the_second_derivative_of_the_energy() {
        let ctx = Context::new(Some(1), 256 << 20).unwrap();
        let (grid, density, sigma, [d, _]) = fields();
        let options = Options::default();
        let (dv_n, dv_s) =
            response(&ctx, &grid, (&density, &sigma), (&d.0, &d.1), options).unwrap();
        let dv = grid.index.dv();
        let quadratic: f64 = dv
            * (0..512)
                .map(|g| d.0[g] * dv_n.as_slice()[g] + d.1[g] * dv_s.as_slice()[g])
                .sum::<f64>();
        let mut s = spectra(&ctx, &grid, &density, &sigma, &options).unwrap();
        let table = Table::new(&ctx, s.mesh.as_slice(), s.wave.as_slice()).unwrap();
        let (nodes, spectrum, half, padded) = (s.nodes, s.spectrum, s.half, s.padded);
        let along = |g: usize, a: usize, splines: &Cardinals| {
            let x = Dual {
                v: Dual {
                    v: density[g],
                    d: d.0[g],
                },
                d: Dual { v: d.0[g], d: 0. },
            };
            let y = Dual {
                v: Dual {
                    v: sigma[g],
                    d: d.1[g],
                },
                d: Dual { v: d.1[g], d: 0. },
            };
            theta(x, y, &options, splines, a)
        };
        let mut first = ctx.allocate::<C64>(nodes * spectrum).unwrap();
        for a in 0..nodes {
            s.work.as_mut_slice().fill(C64::default());
            for g in 0..512 {
                let (i, j, k) = (g / 64, (g / 8) % 8, g % 8);
                s.work.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] =
                    C64::new(along(g, a, &s.splines).v.d, 0.);
            }
            s.fft.transform(s.work.as_mut_slice(), false).unwrap();
            for row in 0..padded[0] * padded[1] {
                first.as_mut_slice()[a * spectrum + row * half..a * spectrum + (row + 1) * half]
                    .copy_from_slice(&s.work.as_slice()[row * padded[2]..row * padded[2] + half]);
            }
        }
        let mut second = 0.;
        let mut u = vec![0.; 512];
        for a in 0..nodes {
            convolve(&mut s, &table, None, a).unwrap();
            for (g, value) in u.iter_mut().enumerate() {
                let (i, j, k) = (g / 64, (g / 8) % 8, g % 8);
                *value = s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
            }
            convolve(&mut s, &table, Some(first.as_slice()), a).unwrap();
            for (g, &ug) in u.iter().enumerate() {
                let (i, j, k) = (g / 64, (g / 8) % 8, g % 8);
                let du = s.work.as_slice()[(i * padded[1] + j) * padded[2] + k].re;
                let t = along(g, a, &s.splines);
                second -= 1.5 * dv * (t.v.d * du + t.d.d * ug);
            }
        }
        assert!(
            second.abs() > 1e-10,
            "a vacuous second derivative {second:e}"
        );
        assert!(
            (quadratic - second).abs() <= 1e-10 * second.abs(),
            "<d, K d> {quadratic:e}, E'' {second:e}"
        );
        drop((dv_n, dv_s, first, table, s));
        assert_eq!(ctx.memory_used(), 0);
    }

    /// `Reference::second_change` gives the first and half-second derivatives of the rVV10
    /// potential along a density curve `T(t) = T_0 + t d1 + t^2 d2`, checked against central
    /// finite differences of `Reference::potential_change`.
    #[test]
    fn the_nonlocal_second_change_is_the_derivative_of_the_kernel() {
        use crate::grid_xc::Stencil;
        let ctx = Context::new(Some(1), 256 << 20).unwrap();
        let (_, density, _, [d1, d2]) = fields();
        let h_grid = 0.45;
        let grid = SpatialGrid::new(
            [8, 8, 8],
            [0.; 3],
            [h_grid, 0., 0., 0., h_grid, 0., 0., 0., h_grid],
            false,
        )
        .unwrap();
        let options = Options::default();
        let reference =
            Reference::new(&ctx, &grid, &mut Stencil(&grid), &density, options).unwrap();
        let (dv1, dv2) = reference
            .second_change(&ctx, &grid, &mut Stencil(&grid), &d1.0, Some(&d2.0))
            .unwrap();
        let dv1_ref = reference
            .potential_change(&ctx, &grid, &mut Stencil(&grid), &d1.0)
            .unwrap();
        let n = 512;
        let scale1 = dv1_ref.as_slice().iter().fold(0f64, |a, v| a.max(v.abs()));
        let miss1 = (0..n)
            .map(|k| (dv1.as_slice()[k] - dv1_ref.as_slice()[k]).abs())
            .fold(0f64, f64::max);
        assert!(miss1 < 1e-12 * scale1, "dv1 miss {miss1:e} of {scale1:e}");
        let eval_at = |t: f64| {
            let shifted: Vec<f64> = (0..n)
                .map(|k| density[k] + t * d1.0[k] + t * t * d2.0[k])
                .collect();
            let dir: Vec<f64> = (0..n).map(|k| d1.0[k] + 2. * t * d2.0[k]).collect();
            let r = Reference::new(&ctx, &grid, &mut Stencil(&grid), &shifted, options).unwrap();
            r.potential_change(&ctx, &grid, &mut Stencil(&grid), &dir)
                .unwrap()
        };
        let step = 1e-3;
        let (vp, vm) = (eval_at(step), eval_at(-step));
        let scale2 = dv2.as_slice().iter().fold(0f64, |a, v| a.max(v.abs()));
        let miss2 = (0..n)
            .map(|k| {
                let fd = (vp.as_slice()[k] - vm.as_slice()[k]) / (4. * step);
                (fd - dv2.as_slice()[k]).abs()
            })
            .fold(0f64, f64::max);
        assert!(
            scale2 > 1e-10 && miss2 < 1e-5 * scale2,
            "dv2 miss {miss2:e} of {scale2:e}"
        );
        drop((dv1, dv2, dv1_ref, vp, vm, reference));
        assert_eq!(ctx.memory_used(), 0);
    }
}
