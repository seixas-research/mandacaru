//! The Fourier filter of a radial basis function: the spherical Bessel pair
//! `F_l(k) = int R(r) j_l(kr) r^2 dr`, `R(r) = (2/pi) int F_l(k) j_l(kr) k^2 dk`
//! with a raised-cosine window on `F_l`, evaluated on the function's own radial mesh.
//!
//! The kernel `j_l(k_i r_j)` is never stored. Each output element is a reduction over
//! the other index that evaluates the kernel on the fly, so the memory is a fixed
//! number of arrays of the radial length and of the wave-vector length, independent
//! of the cutoff `k_c` (the wave-vector mesh length grows with `k_c`, but only
//! three arrays of that length are held; there is no `n_k x n_r` matrix). Every
//! array is reserved from the `Context` before it is allocated.
use super::invalid;
use mandacaru_math::{special::spherical_bessel, Buffer, Context, Real, Result};
use nalgebra::{ComplexField, RealField};
use std::f64::consts::PI;

/// The default filter cutoff as a fraction of the grid's Nyquist wave vector: 1 leaves nothing aliased,
/// every smaller fraction is worse in both ripple and cost.
pub const NYQUIST_FRACTION: f64 = 1.0;

/// The grid spacing, in Angstrom, whose Nyquist cutoff is the default filter cutoff: the default
/// `grid_spacing` of a calculation, so a cell at the default grid gets the same cutoff as the
/// automatic (Nyquist) filter gives it, and a finer grid keeps the basis.
pub const DEFAULT_SPACING_ANGSTROM: f64 = 0.2;

/// The default cutoff is reported as capped, with a warning, when the grid spacing in use exceeds
/// the default's by more than this ratio: a crystal's node count is rounded, which moves its
/// spacing by a few percent either way.
pub const CAP_WARN_RATIO: f64 = 1.1;

/// The default filter cutoff on a grid: the Nyquist cutoff of the default grid, capped by the
/// Nyquist cutoff of the grid in use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefaultCutoff {
    /// The cutoff wave vector (1/Bohr).
    pub k_c: f64,
    /// The grid in use is coarser than the default grid, so the cap is the cutoff.
    pub capped: bool,
    /// The grid is coarser than the default by more than [`CAP_WARN_RATIO`].
    pub clearly_coarser: bool,
}

/// The default cutoff for a grid whose coarsest step is `spacing_bohr`.
pub fn default_cutoff(spacing_bohr: f64) -> Result<DefaultCutoff> {
    let default_spacing = DEFAULT_SPACING_ANGSTROM * mandacaru_math::units::ANGSTROM_TO_BOHR;
    let k_default = mandacaru_math::derived::nyquist_wavevector(NYQUIST_FRACTION, default_spacing)?;
    let k_grid = mandacaru_math::derived::nyquist_wavevector(NYQUIST_FRACTION, spacing_bohr)?;
    // A spacing equal to the default's up to rounding of its last digits is the default grid.
    let capped = spacing_bohr > default_spacing * (1.0 + 1e-9);
    Ok(DefaultCutoff {
        k_c: if capped { k_grid } else { k_default },
        capped,
        clearly_coarser: spacing_bohr > CAP_WARN_RATIO * default_spacing,
    })
}

/// What a `filter_cutoff` option that is on says.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spec {
    /// The Nyquist cutoff of the grid in use (`"auto"`).
    Auto,
    /// The Nyquist cutoff of the default grid, capped by the grid in use (`"default"`).
    Default,
    /// A kinetic-energy cutoff in eV.
    EnergyEv(f64),
}

/// A resolved `filter_cutoff` option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Resolution {
    /// The cutoff wave vector (1/Bohr).
    pub k_c: f64,
    /// What a crystal request carries: `None` when the cutoff follows the grid in use (`Auto`, or
    /// `Default` capped), which the setup holds across a fixed-count scan; else `k_c`.
    pub request: Option<f64>,
    /// The default is capped by a grid coarser than the default grid.
    pub capped: bool,
    /// The grid is coarser than the default by more than [`CAP_WARN_RATIO`].
    pub clearly_coarser: bool,
}

/// Resolve `spec` on a grid whose coarsest step is `spacing_bohr` (needed unless `spec` is an energy).
pub fn resolve(spec: Spec, spacing_bohr: Option<f64>) -> Result<Resolution> {
    let spacing = |name: &str| -> Result<f64> {
        let h = spacing_bohr.ok_or_else(|| {
            invalid(format!(
                "filter_cutoff={name:?} needs the grid spacing; pass spacing_bohr (or give an explicit cutoff in eV)"
            ))
        })?;
        if h <= 0.0 {
            return Err(invalid(format!(
                "the grid spacing must be positive, got {h}"
            )));
        }
        Ok(h)
    };
    match spec {
        Spec::EnergyEv(e) => {
            let k_c = mandacaru_math::derived::free_wavevector(e)?;
            Ok(Resolution {
                k_c,
                request: Some(k_c),
                capped: false,
                clearly_coarser: false,
            })
        }
        Spec::Auto => {
            let k_c =
                mandacaru_math::derived::nyquist_wavevector(NYQUIST_FRACTION, spacing("auto")?)?;
            Ok(Resolution {
                k_c,
                request: None,
                capped: false,
                clearly_coarser: false,
            })
        }
        Spec::Default => {
            let d = default_cutoff(spacing("default")?)?;
            Ok(Resolution {
                k_c: d.k_c,
                request: if d.capped { None } else { Some(d.k_c) },
                capped: d.capped,
                clearly_coarser: d.clearly_coarser,
            })
        }
    }
}

/// Width of the `k`-space roll-off, as a fraction of `k_c`: the window is 1 below
/// `(1 - rolloff) k_c` and reaches 0 at `k_c`. A hard step rings with a
/// `sin(k_c r)/r` tail that only decays as `1/r`; a raised cosine over a quarter of
/// the band decays as `1/r^3`. Measured with the switch-off in place, a hard step
/// leaves 5x more residual weight above `k_c` on the compact split zetas.
pub const ROLLOFF_FRACTION: f64 = 0.25;
/// Points per oscillation of `j_l(k r_max)` in the `k` quadrature. The round trip
/// does not move between 4 and 16; 8 is margin.
pub const TRANSFORM_OVERSAMPLE: usize = 8;
/// A function's support radius is where its remaining tail norm drops below this
/// fraction of the total: where the switch-off (or the mask) is placed.
pub const SUPPORT_TAIL_NORM: f64 = 1e-6;
/// The switch-off reaches zero at this multiple of the support radius, clipped to
/// the end of the table. The filtered function needs room for its ringing tail:
/// 1.25 / 1.5 / 2.0 / 3.0 leave 5.6e-4 / 2.8e-4 / 9.9e-5 / 1.9e-5 of the norm above
/// `k_c` (O 2s zeta 3) at 1.44 / 1.73 / 2.30 / 3.46 Bohr of range; 1.5 is the knee.
pub const SWITCH_MARGIN: f64 = 1.5;
/// The mask method's window is exactly 1 below this fraction of its outer radius,
/// i.e. it starts decaying inside the support.
pub const MASK_INNER_FRACTION: f64 = 0.6;
/// Largest angular momentum: the upward recurrence of `j_l` is stable for `x >= 8 > l`.
pub const MAX_L: usize = 6;
/// Largest wave-vector mesh length (a larger one is a request, not a calculation).
const MAX_WAVEVECTORS: f64 = 1e9;

/// Real-space treatment of the filtered function; see `mandacaru.basis.filtering`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Filter and keep the tail.
    Plain,
    /// Filter, then multiply by a window that is 1 out to the support radius.
    Switch,
    /// Divide by a window that starts decaying inside the support, filter, multiply back.
    Mask,
}
impl Method {
    /// The names, default first.
    pub const NAMES: [&'static str; 3] = ["switch", "plain", "mask"];
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "plain" => Ok(Self::Plain),
            "switch" => Ok(Self::Switch),
            "mask" => Ok(Self::Mask),
            _ => Err(invalid(format!(
                "unknown filter method {name:?}; use one of {:?}",
                Self::NAMES
            ))),
        }
    }
}

/// Options of [`filter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub method: Method,
    pub rolloff: f64,
    pub oversample: usize,
    /// Rescale the result to the original norm.
    pub renormalize: bool,
    pub switch_margin: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::Switch,
            rolloff: ROLLOFF_FRACTION,
            oversample: TRANSFORM_OVERSAMPLE,
            renormalize: true,
            switch_margin: SWITCH_MARGIN,
        }
    }
}

/// What the filter measured: the numbers the guide quotes and the tests assert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub residual_before: f64,
    pub residual_after: f64,
    pub support_radius: f64,
    pub mask_radius: f64,
    pub masked: bool,
    pub norm_kept: f64,
    pub max_change: f64,
}

/// Warn when the filter throws away more than this fraction of a function's norm: at that point
/// the cutoff is not smoothing the basis, it is replacing it.
pub const WEIGHT_WARN: f64 = 0.05;

impl Report {
    /// The percentage of the norm the filter removed, when that is more than [`WEIGHT_WARN`] of
    /// it; `None` for a filter that kept enough of the function to be a smoothing.
    pub fn norm_loss_percent(&self) -> Option<f64> {
        let lost = 1.0 - self.norm_kept;
        (lost > WEIGHT_WARN).then_some(100.0 * lost)
    }
}

fn check_table<R: Real>(r: &[R], values: &[R]) -> Result<()> {
    if r.len() != values.len() {
        return Err(invalid("the radial mesh and the values differ in length"));
    }
    if r.len() < 2 {
        return Err(invalid("a radial table needs at least two nodes to filter"));
    }
    if r.iter().chain(values).any(|x| !x.is_finite_value()) {
        return Err(invalid("the radial table must be finite"));
    }
    if r[0] < R::ZERO || r.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "the radial mesh must be non-negative and strictly increasing",
        ));
    }
    Ok(())
}

/// `r` and `values` with the node `r = 0` prepended using the `r^l` continuation
/// (the tables start at `r_0 > 0`; a plain quadrature would drop `[0, r_0]`).
fn augment<R: Real>(
    ctx: &Context,
    r: &[R],
    values: &[R],
    l: usize,
) -> Result<(Buffer<R>, Buffer<R>)> {
    let extra = usize::from(r[0] > R::ZERO);
    let mut ra = ctx.allocate::<R>(r.len() + extra)?;
    let mut va = ctx.allocate::<R>(r.len() + extra)?;
    if extra == 1 {
        va.as_mut_slice()[0] = if l == 0 { values[0] } else { R::ZERO };
    }
    ra.as_mut_slice()[extra..].copy_from_slice(r);
    va.as_mut_slice()[extra..].copy_from_slice(values);
    Ok((ra, va))
}

fn trapezoid<R: Real>(f: impl Fn(usize) -> R, x: &[R]) -> R {
    let half = R::constant(0.5);
    let mut total = R::ZERO;
    let mut previous = f(0);
    for i in 1..x.len() {
        let current = f(i);
        total += half * (previous + current) * (x[i] - x[i - 1]);
        previous = current;
    }
    total
}

/// `int R^2 r^2 dr`.
fn radial_norm<R: Real>(r: &[R], values: &[R]) -> R {
    trapezoid(|i| values[i] * values[i] * r[i] * r[i], r)
}

/// Run `f(start, chunk)` over contiguous chunks of `out`, one per context thread.
fn parallel<R: Real>(
    ctx: &Context,
    out: &mut [R],
    f: impl Fn(usize, &mut [R]) + Sync,
) -> Result<()> {
    let workers = ctx.width().max(1).min(out.len().max(1));
    if workers == 1 {
        f(0, out);
        return Ok(());
    }
    let chunk = out.len().div_ceil(workers);
    let f = &f;
    ctx.run(|| {
        mandacaru_kernels::runtime::run_tasks(
            out.chunks_mut(chunk)
                .enumerate()
                .map(|(i, part)| move || f(i * chunk, part)),
        );
    });
    Ok(())
}

/// The uniform wave-vector mesh `[0, k_max]` that resolves `j_l(k r_max)`.
fn wavevectors<R: Real>(ctx: &Context, r_max: R, k_max: R, oversample: usize) -> Result<Buffer<R>> {
    let step = R::constant(PI) / (R::constant(oversample as f64) * r_max);
    // An integer read off the quotient of `R` (`report` is exact).
    let count = (k_max / step).report().ceil() + 1.;
    if !(count <= MAX_WAVEVECTORS) {
        return Err(invalid(format!(
            "the cutoff {k_max} needs {count:e} wave-vectors on a table reaching {r_max}"
        )));
    }
    let count = (count as usize).max(8);
    let mut k = ctx.allocate::<R>(count)?;
    let step = k_max / R::constant((count - 1) as f64);
    for (i, x) in k.as_mut_slice().iter_mut().enumerate() {
        *x = R::constant(i as f64) * step;
    }
    k.as_mut_slice()[count - 1] = k_max;
    Ok(k)
}

/// `F(k_i) = int values(r) j_l(k_i r) r^2 dr` for every `k_i`.
fn forward<R: Real>(ctx: &Context, l: usize, k: &[R], r: &[R], values: &[R]) -> Result<Buffer<R>> {
    let mut weighted = ctx.allocate::<R>(r.len())?;
    for ((w, &v), &x) in weighted.as_mut_slice().iter_mut().zip(values).zip(r) {
        *w = v * (x * x);
    }
    let weighted = weighted.as_slice();
    let mut out = ctx.allocate::<R>(k.len())?;
    let order = l as i32;
    parallel(ctx, out.as_mut_slice(), |start, part| {
        for (slot, &ki) in part.iter_mut().zip(&k[start..]) {
            *slot = trapezoid(|j| spherical_bessel(order, ki * r[j]) * weighted[j], r);
        }
    })?;
    Ok(out)
}

/// `(2/pi) int G(k) j_l(k r_j) dk` for every `r_j`, with `G = F k^2`.
fn inverse<R: Real>(ctx: &Context, l: usize, k: &[R], g: &[R], r: &[R]) -> Result<Buffer<R>> {
    let mut out = ctx.allocate::<R>(r.len())?;
    let order = l as i32;
    let norm = R::constant(2. / PI);
    parallel(ctx, out.as_mut_slice(), |start, part| {
        for (slot, &rj) in part.iter_mut().zip(&r[start..]) {
            *slot = norm * trapezoid(|i| spherical_bessel(order, k[i] * rj) * g[i], k);
        }
    })?;
    Ok(out)
}

/// Fraction of `total` carried below `k_c`, from the transform `f` on the mesh `k`.
fn inside_fraction<R: Real>(k: &[R], f: &[R], total: R) -> R {
    R::constant(2. / PI) * trapezoid(|i| f[i] * f[i] * k[i] * k[i], k) / total
}

/// Fraction of `int R^2 r^2 dr` carried by wave-vectors below `k_c`.
///
/// Computed from below, never by integrating a truncated high-`k` tail: the
/// quadrature of `j_l(kr)` on the tabulated radial mesh degrades once `k`
/// approaches `pi / dr`.
pub fn band_weight<R: Real>(
    ctx: &Context,
    r: &[R],
    values: &[R],
    l: usize,
    k_c: f64,
    oversample: usize,
) -> Result<R> {
    check_table(r, values)?;
    check_cutoff(l, k_c, oversample)?;
    let (ra, va) = augment(ctx, r, values, l)?;
    let total = radial_norm(ra.as_slice(), va.as_slice());
    if total <= R::ZERO {
        return Ok(R::ONE);
    }
    let ra = ra.as_slice();
    let k = wavevectors(ctx, ra[ra.len() - 1], R::constant(k_c), oversample)?;
    let f = forward(ctx, l, k.as_slice(), ra, va.as_slice())?;
    Ok(inside_fraction(k.as_slice(), f.as_slice(), total))
}

fn check_cutoff(l: usize, k_c: f64, oversample: usize) -> Result<()> {
    if l > MAX_L {
        return Err(invalid(format!(
            "the radial filter supports l <= {MAX_L}, got {l}"
        )));
    }
    if !(k_c.is_finite() && k_c > 0.) {
        return Err(invalid(format!(
            "the filter cutoff must be positive and finite, got {k_c}"
        )));
    }
    if oversample == 0 {
        return Err(invalid("the transform oversampling must be at least 1"));
    }
    Ok(())
}

/// Radius beyond which the function carries less than `tail` of its norm.
fn support_radius<R: Real>(r: &[R], values: &[R], tail: f64) -> R {
    let last = r[r.len() - 1];
    let density = |i: usize| values[i] * values[i] * r[i] * r[i];
    let total = trapezoid(density, r);
    if total <= R::ZERO {
        return last;
    }
    let tail = R::constant(tail);
    let half = R::constant(0.5);
    if R::PRECISION != mandacaru_math::storage::Precision::Float64 {
        // `total - cumulative` cannot resolve a tail near the scalar's rounding of the total:
        // the tail is summed from the outer end instead.
        let (mut outside, mut i) = (R::ZERO, r.len() - 1);
        while i > 0 {
            let wider = outside + half * (density(i) + density(i - 1)) * (r[i] - r[i - 1]);
            if wider / total > tail {
                break;
            }
            outside = wider;
            i -= 1;
        }
        return r[i.max(1)];
    }
    let mut cumulative = R::ZERO;
    for i in 0..r.len() {
        if i > 0 {
            cumulative += half * (density(i) + density(i - 1)) * (r[i] - r[i - 1]);
        }
        if (total - cumulative) / total <= tail {
            return r[i.max(1)];
        }
    }
    last
}

/// Raised-cosine mask: 1 below `inner`, 0 at and beyond `outer`.
pub fn mask_at<R: Real>(x: R, inner: R, outer: R) -> R {
    if !(outer > inner) {
        return if x < outer { R::ONE } else { R::ZERO };
    }
    if x >= outer {
        return R::ZERO;
    }
    let s = RealField::clamp((x - inner) / (outer - inner), R::ZERO, R::ONE);
    raised_cosine(s)
}

/// `(1 + cos(pi s)) / 2`.
fn raised_cosine<R: Real>(s: R) -> R {
    R::constant(0.5) * (R::ONE + ComplexField::cos(R::constant(PI) * s))
}

/// Raised-cosine window in `k`: 1 below `(1 - rolloff) k_c`, 0 at `k_c`.
pub fn window_at<R: Real>(k: R, k_c: R, rolloff: f64) -> R {
    if k >= k_c {
        return R::ZERO;
    }
    let inner = (R::ONE - R::constant(rolloff)) * k_c;
    if k_c > inner {
        let s = RealField::clamp((k - inner) / (k_c - inner), R::ZERO, R::ONE);
        raised_cosine(s)
    } else {
        R::ONE
    }
}

/// Remove the content above `k_c` from one radial table.
///
/// Returns the filtered values and the [`Report`]. The result is rescaled to the
/// original norm (not to 1) when `renormalize` is set, so the filter is the
/// identity in the `k_c -> infinity` limit.
pub fn filter<R: Real>(
    ctx: &Context,
    r: &[R],
    values: &[R],
    l: usize,
    k_c: f64,
    options: &Options,
) -> Result<(Vec<R>, Report)> {
    check_table(r, values)?;
    check_cutoff(l, k_c, options.oversample)?;
    if !(options.rolloff.is_finite() && (0. ..=1.).contains(&options.rolloff)) {
        return Err(invalid("the roll-off fraction must lie in [0, 1]"));
    }
    if !(options.switch_margin.is_finite() && options.switch_margin > 0.) {
        return Err(invalid("the switch margin must be positive and finite"));
    }
    let (ra, va) = augment(ctx, r, values, l)?;
    let (ra, va) = (ra.as_slice(), va.as_slice());
    let n = ra.len();
    let r_end = ra[n - 1];
    let original_norm = radial_norm(ra, va);

    let r_support = support_radius(ra, va, SUPPORT_TAIL_NORM);
    let r_outer = RealField::min(R::constant(options.switch_margin) * r_support, r_end);
    let r_inner = if options.method == Method::Mask {
        R::constant(MASK_INNER_FRACTION) * r_outer
    } else {
        RealField::min(r_support, r_outer)
    };
    let windowed = options.method != Method::Plain && r_outer < r_end;

    let cutoff = R::constant(k_c);
    let k = wavevectors(ctx, r_end, cutoff, options.oversample)?;
    let k = k.as_slice();
    let (before, mut spectrum) = {
        let f = forward(ctx, l, k, ra, va)?;
        let before = if original_norm <= R::ZERO {
            R::ZERO
        } else {
            R::ONE - inside_fraction(k, f.as_slice(), original_norm)
        };
        (before, f)
    };

    let mut mask = ctx.allocate::<R>(if windowed { n } else { 0 })?;
    if windowed {
        for (m, &x) in mask.as_mut_slice().iter_mut().zip(ra) {
            *m = mask_at(x, r_inner, r_outer);
        }
        if options.method == Method::Mask {
            // Pre-compensate the multiplication that follows; the mask is zero
            // beyond the support, so the divisor is never small where the function
            // is not.
            let mut work = ctx.allocate::<R>(n)?;
            for (i, w) in work.as_mut_slice().iter_mut().enumerate() {
                if ra[i] < r_outer && mask.as_slice()[i] > R::ZERO {
                    *w = va[i] / mask.as_slice()[i];
                }
            }
            spectrum = forward(ctx, l, k, ra, work.as_slice())?;
        }
    }

    // F(k) times the window, times k^2 for the inverse measure.
    for (g, &ki) in spectrum.as_mut_slice().iter_mut().zip(k) {
        *g = *g * window_at(ki, cutoff, options.rolloff) * ki * ki;
    }
    let mut filtered = inverse(ctx, l, k, spectrum.as_slice(), ra)?;
    drop(spectrum);
    if windowed {
        for (f, &m) in filtered.as_mut_slice().iter_mut().zip(mask.as_slice()) {
            *f *= m;
        }
    }
    drop(mask);

    let new_norm = radial_norm(ra, filtered.as_slice());
    let kept = if original_norm > R::ZERO {
        new_norm / original_norm
    } else {
        R::ONE
    };
    if options.renormalize && new_norm > R::ZERO && original_norm > R::ZERO {
        let scale = ComplexField::sqrt(original_norm / new_norm);
        for f in filtered.as_mut_slice() {
            *f *= scale;
        }
    }
    let offset = n - r.len();
    let out = ctx.copy_slice(&filtered.as_slice()[offset..])?;
    drop(filtered);
    let (out, _held) = out.into_parts();

    let after = R::ONE - band_weight(ctx, r, &out, l, k_c, options.oversample)?;
    let scale = values
        .iter()
        .fold(R::ZERO, |a, v| RealField::max(a, v.mag()));
    let scale = if scale > R::ZERO { scale } else { R::ONE };
    let change = out
        .iter()
        .zip(values)
        .fold(R::ZERO, |a, (&f, &v)| RealField::max(a, (f - v).mag()))
        / scale;
    let report = Report {
        residual_before: before.report(),
        residual_after: after.report(),
        support_radius: r_support.report(),
        mask_radius: r_outer.report(),
        masked: windowed,
        norm_kept: kept.report(),
        max_change: change.report(),
    };
    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        Context::new(Some(1), 256 << 20).unwrap()
    }

    fn linspace(first: f64, last: f64, n: usize) -> Vec<f64> {
        let step = (last - first) / (n - 1) as f64;
        let mut out = (0..n).map(|i| first + i as f64 * step).collect::<Vec<_>>();
        out[n - 1] = last;
        out
    }

    /// `r^l exp(-alpha r^2)`: its transform is analytic, and it is as close to band-limited
    /// as a localized function gets.
    fn gaussian(r: &[f64], l: usize, alpha: f64) -> Vec<f64> {
        r.iter()
            .map(|x| x.powi(l as i32) * (-alpha * x * x).exp())
            .collect()
    }

    /// The weight above `k_c` of `r^l exp(-alpha r^2)`. Its transform is
    /// `F_l(k) ~ k^l exp(-k^2 / 4 alpha)`, so with Parseval the fraction above `k_c` is the
    /// regularized upper incomplete gamma function `Q(l + 3/2, k_c^2 / 2 alpha)`, built from
    /// `Q(s + 1, x) = Q(s, x) + x^s e^-x / Gamma(s + 1)` and `Q(1/2, x) = erfc(sqrt x)`.
    #[test]
    fn the_band_weight_of_a_gaussian_is_its_closed_form() {
        let ctx = context();
        let alpha = 1.;
        let r = linspace(0., 30., 3001);
        for l in 0..3usize {
            let values = gaussian(&r, l, alpha);
            for k_c in [2., 3., 4.] {
                let x: f64 = k_c * k_c / (2. * alpha);
                let closed = libm::erfc(x.sqrt())
                    + (0..=l)
                        .map(|s| x.powf(s as f64 + 0.5) * (-x).exp() / libm::tgamma(s as f64 + 1.5))
                        .sum::<f64>();
                assert!(closed > 1e-3, "a number worth matching");
                // The error is the wave-vector quadrature, not the radial mesh: 6.6e-6 at the
                // default oversampling (8), 4.1e-7 at 32 (the worst of these cases).
                let default =
                    1. - band_weight(&ctx, &r, &values, l, k_c, TRANSFORM_OVERSAMPLE).unwrap();
                let fine = 1. - band_weight(&ctx, &r, &values, l, k_c, 32).unwrap();
                assert!(
                    (default - closed).abs() < 1e-5,
                    "l = {l}, k_c = {k_c}: {default} vs {closed}"
                );
                assert!(
                    (fine - closed).abs() < 1e-6,
                    "l = {l}, k_c = {k_c}: {fine} vs {closed}"
                );
            }
        }
        assert_eq!(ctx.memory_used(), 0);
    }

    /// A smooth Gaussian already lives below the cutoff (3.3e-7 of its norm above 8 Bohr^-1),
    /// and what the filter leaves above it is what the band weight of its output measures.
    #[test]
    fn a_band_limited_function_has_no_weight_above_the_cutoff() {
        let ctx = context();
        let r = linspace(0.005, 30., 1500);
        let smooth = gaussian(&r, 0, 0.3);
        assert!(1. - band_weight(&ctx, &r, &smooth, 0, 8., TRANSFORM_OVERSAMPLE).unwrap() < 1e-6);
        for l in [0usize, 1] {
            let compact = gaussian(&r, l, 6.);
            let (out, report) = filter(&ctx, &r, &compact, l, 4., &Options::default()).unwrap();
            let after = 1. - band_weight(&ctx, &r, &out, l, 4., TRANSFORM_OVERSAMPLE).unwrap();
            assert!((after - report.residual_after).abs() < 1e-12, "l = {l}");
            assert!(
                report.residual_after < 0.1 * report.residual_before,
                "l = {l}"
            );
        }
    }
}
