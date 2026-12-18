//! Radial kernels of the PAW one-center electron-electron terms: the Slater
//! integral, the multipole components of the screened Coulomb kernel, the
//! potential of a compensation shape under it, and the small helpers the
//! one-center assembly shares (the `np.gradient` of the first edge order, the
//! squared 3j symbol).
use super::{invalid, multipole::shape_function};
use mandacaru_math::{
    radial::gauss_legendre, spline::simpson_weights, spline::Cubic, Accumulator, Context, Real,
    Result,
};
use std::f64::consts::PI;

/// Gauss-Legendre nodes of the long-range kernel's angular projection, at least;
/// the rule grows with omega times the largest radius.
pub const KERNEL_POINTS: usize = 24;
/// Extra nodes per unit of omega r: near mu = 1 the integrand varies on a scale
/// about `1 / (omega^2 r r')`, which a fixed rule misses once omega r is large.
pub const KERNEL_POINTS_PER_OMEGA_R: f64 = 8.;
/// Gauss-Legendre nodes over a compensation shape (its long-range potential).
pub const SHAPE_POINTS: usize = 48;
/// The most nodes the Gauss-Legendre rule provides.
pub const MAX_KERNEL_POINTS: usize = 4096;
/// Radial step (Bohr) of the long-range compensation potential table.
pub const SHAPE_TABLE_STEP: f64 = 0.02;

/// The largest multipole `L` of [`radial_coulomb`]. The integrand carries `r^(L+2)`
/// and `r^(-L)`, which stay finite in `f64` for radii of tens of Bohr up to this
/// order (the PAW one-center sums use `L` below 12); a larger one is refused, not
/// wrapped into a smaller one by an integer conversion.
pub const MAX_RADIAL_L: usize = 64;

/// `int int rho_1(r) rho_2(r') r_<^L / r_>^(L+1) r^2 r'^2 dr dr'` using
/// precomputed Simpson quadrature `weights` on `r`, in the scalar `R` of the tables.
pub fn radial_coulomb_weighted<R: Real>(
    r: &[R],
    rho_1: &[R],
    rho_2: &[R],
    l: usize,
    weights: &[R],
) -> Result<R> {
    if l > MAX_RADIAL_L {
        return Err(invalid(format!(
            "the radial Coulomb integral is computed for L up to {MAX_RADIAL_L}, got {l}"
        )));
    }
    let n = r.len();
    if rho_1.len() != n || rho_2.len() != n || weights.len() != n {
        return Err(invalid("radial Coulomb arrays differ in length"));
    }
    if n < 2 {
        return Err(invalid(format!(
            "the radial Coulomb integral needs at least two grid points, got {n}"
        )));
    }
    let l = l as i32;
    let zero = R::ZERO;
    let (mut below, mut above) = (vec![zero; n], vec![zero; n]);
    let weight_in = |i: usize| rho_2[i] * r[i].powi(l + 2);
    let weight_out = |i: usize| {
        if r[i] > zero {
            rho_2[i] * r[i].powi(1 - l)
        } else {
            zero
        }
    };
    let half = R::constant(0.5);
    for i in 1..n {
        let h = half * (r[i] - r[i - 1]);
        below[i] = below[i - 1] + h * (weight_in(i - 1) + weight_in(i));
        above[i] = above[i - 1] + h * (weight_out(i - 1) + weight_out(i));
    }
    let total = above[n - 1];
    let mut sum = zero;
    for i in 0..n {
        let tail = total - above[i];
        let potential = if r[i] > zero {
            below[i] / r[i].powi(l + 1)
        } else {
            zero
        } + r[i].powi(l) * tail;
        let sample = rho_1[i] * potential * r[i] * r[i];
        if !sample.is_finite() {
            return Err(invalid("quadrature samples must be finite"));
        }
        sum += weights[i] * sample;
    }
    Ok(sum)
}

/// `int int rho_1(r) rho_2(r') r_<^L / r_>^(L+1) r^2 r'^2 dr dr'`: the inner
/// integral is accumulated once (cumulative trapezoid), the outer one is Simpson.
/// `L` is at most [`MAX_RADIAL_L`].
pub fn radial_coulomb<R: Real>(r: &[R], rho_1: &[R], rho_2: &[R], l: usize) -> Result<R> {
    if l > MAX_RADIAL_L {
        return Err(invalid(format!(
            "the radial Coulomb integral is computed for L up to {MAX_RADIAL_L}, got {l}"
        )));
    }
    let n = r.len();
    if rho_1.len() != n || rho_2.len() != n {
        return Err(invalid("radial Coulomb arrays differ in length"));
    }
    if n < 2 {
        return Err(invalid(format!(
            "the radial Coulomb integral needs at least two grid points, got {n}"
        )));
    }
    let weights = simpson_weights(r)?;
    radial_coulomb_weighted(r, rho_1, rho_2, l, &weights)
}

/// `P_L(x)` by the three-term recurrence.
pub fn legendre(l: usize, x: f64) -> f64 {
    let (mut prior, mut current) = (1., x);
    if l == 0 {
        return prior;
    }
    for k in 2..=l {
        let next = ((2 * k - 1) as f64 * x * current - (k - 1) as f64 * prior) / k as f64;
        prior = current;
        current = next;
    }
    current
}

/// `f_L(r1_i, r2_j)` for every requested level (`out[level][i * r2.len() + j]`):
/// the multipole components of `erf(omega R) / R`,
/// `(2L+1)/2 int_{-1}^{1} erf(omega R) / R P_L(mu) dmu`, `R^2 = r^2 + r'^2 - 2 r r' mu`.
/// `points` overrides the node count; `omega = 0` gives zeros.
pub fn long_range_radial_kernel(
    ctx: &Context,
    r1: &[f64],
    r2: &[f64],
    levels: &[usize],
    omega: f64,
    points: Option<usize>,
) -> Result<Vec<Vec<f64>>> {
    long_range_radial_kernel_rows(ctx, r1, r2, levels, omega, points, 0..r1.len())
}

/// The rows `rows` of [`long_range_radial_kernel`] (`out[level][(i - rows.start) * r2.len() + j]`
/// for `i` in `rows`), for a caller that contracts the kernel row by row and cannot hold all
/// `levels x r1.len() x r2.len()` entries. Every entry is the one the whole kernel holds: the node
/// count comes from the largest radius of the whole of `r1` and `r2`, not of the rows, and each
/// entry is accumulated over the nodes in the same order. Only the rows' share is reserved.
pub fn long_range_radial_kernel_rows(
    ctx: &Context,
    r1: &[f64],
    r2: &[f64],
    levels: &[usize],
    omega: f64,
    points: Option<usize>,
    rows: std::ops::Range<usize>,
) -> Result<Vec<Vec<f64>>> {
    if !omega.is_finite() || omega < 0. {
        return Err(invalid("omega must be finite and nonnegative"));
    }
    if rows.start > rows.end || rows.end > r1.len() {
        return Err(invalid("the kernel rows lie outside the first radial grid"));
    }
    let cells = (rows.end - rows.start)
        .checked_mul(r2.len())
        .ok_or(mandacaru_math::Error::Overflow)?;
    let _memory = ctx.reserve(mandacaru_math::product(&[cells, levels.len(), 8])?)?;
    let mut out = vec![vec![0.; cells]; levels.len()];
    if omega == 0. || levels.is_empty() || cells == 0 {
        return Ok(out);
    }
    let points = match points {
        Some(p) => p,
        None => {
            let reach = omega * r1.iter().chain(r2).fold(0_f64, |m, v| m.max(*v));
            KERNEL_POINTS + (KERNEL_POINTS_PER_OMEGA_R * reach).ceil() as usize
        }
    };
    if points > MAX_KERNEL_POINTS {
        return Err(invalid(format!(
            "the screened kernel needs {points} Gauss-Legendre nodes (omega times the largest \
             radius is too large); the rule supports {MAX_KERNEL_POINTS}"
        )));
    }
    let rule = gauss_legendre(points)?;
    let projections = rule
        .iter()
        .map(|(mu, w)| {
            levels
                .iter()
                .map(|&l| 0.5 * (2 * l + 1) as f64 * w * legendre(l, *mu))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let limit = 2. * omega / PI.sqrt();
    for (i, &a) in r1[rows].iter().enumerate() {
        for (j, &b) in r2.iter().enumerate() {
            for ((mu, _), projection) in rule.iter().zip(&projections) {
                let square = (a * a + b * b - 2. * a * b * mu).max(0.);
                let r = square.sqrt();
                let x = omega * r;
                let f = if x < 1e-4 {
                    limit * (1. - x * x / 3.)
                } else {
                    libm::erf(x) / r
                };
                for (level, value) in out.iter_mut().zip(projection) {
                    level[i * r2.len() + j] += f * value;
                }
            }
        }
    }
    Ok(out)
}

/// Potential of the compensation multipole `g_L Y_LM` under `erf(omega r)/r`,
/// without the `Y_LM` factor: `4 pi / (2L+1) int_0^{r_g} f_L(r, s) g_L(s) s^2 ds`,
/// tabulated every [`SHAPE_TABLE_STEP`] Bohr out to the largest radius asked
/// for and interpolated by a not-a-knot cubic spline.
pub fn long_range_shape_potential(
    ctx: &Context,
    radius: &[f64],
    r_g: f64,
    l: usize,
    omega: f64,
) -> Result<Vec<f64>> {
    if omega == 0. {
        return Ok(vec![0.; radius.len()]);
    }
    let spline = long_range_shape_spline(
        ctx,
        radius.iter().fold(0_f64, |m, v| m.max(*v)),
        r_g,
        l,
        omega,
    )?;
    Ok(radius.iter().map(|&r| spline.value_slope(r).0).collect())
}

/// The spline of [`long_range_shape_potential`] for radii up to `largest`: its
/// value is the potential and its slope is the exact derivative of that
/// potential as the setup evaluates it.
pub fn long_range_shape_spline(
    ctx: &Context,
    largest: f64,
    r_g: f64,
    l: usize,
    omega: f64,
) -> Result<Cubic> {
    if r_g.is_nan() || r_g <= 0. || !r_g.is_finite() {
        return Err(invalid("the compensation radius must be positive"));
    }
    let reach = largest + 1.;
    let r_max = reach.max(2. * r_g);
    // np.arange(0, r_max + step, step)
    let count = ((r_max + SHAPE_TABLE_STEP) / SHAPE_TABLE_STEP).ceil() as usize;
    let table = (0..count)
        .map(|i| i as f64 * SHAPE_TABLE_STEP)
        .collect::<Vec<_>>();
    let rule = gauss_legendre(SHAPE_POINTS)?;
    let s = rule
        .iter()
        .map(|(x, _)| 0.5 * r_g * (x + 1.))
        .collect::<Vec<_>>();
    let shape = shape_function(&s, r_g, l)?;
    let weight = rule
        .iter()
        .zip(&s)
        .zip(&shape)
        .map(|(((_, w), s), g)| 0.5 * r_g * w * s * s * g)
        .collect::<Vec<_>>();
    let kernel = long_range_radial_kernel(ctx, &table, &s, &[l], omega, None)?;
    let scale = 4. * PI / (2 * l + 1) as f64;
    let values = (0..table.len())
        .map(|i| {
            scale
                * (0..s.len())
                    .map(|j| kernel[0][i * s.len() + j] * weight[j])
                    .sum::<f64>()
        })
        .collect::<Vec<_>>();
    Cubic::new(ctx, ctx.copy_slice(&table)?, ctx.copy_slice(&values)?)
}

/// `np.gradient(f, x)` with the default first-order edges.
/// The radial nodes `x` are geometry (float64) and the values `f` are in the scalar `R` of the
/// calculation: each step and weight is formed in float64 and rounded once.
pub fn gradient_first_edge<R: Real>(x: &[f64], f: &[R]) -> Result<Vec<R>> {
    let n = x.len();
    if n < 2 || f.len() != n {
        return Err(invalid("a gradient needs matching arrays of two points"));
    }
    let steps = x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
    let uniform = steps.iter().all(|s| *s == steps[0]);
    let mut out = vec![R::ZERO; n];
    out[0] = (f[1] - f[0]) / R::constant(steps[0]);
    out[n - 1] = (f[n - 1] - f[n - 2]) / R::constant(steps[n - 2]);
    for i in 1..n.saturating_sub(1) {
        out[i] = if uniform {
            (f[i + 1] - f[i - 1]) / R::constant(2. * steps[0])
        } else {
            let (hs, hd) = (steps[i - 1], steps[i]);
            (R::constant(hs * hs) * f[i + 1] - R::constant(hd * hd) * f[i - 1]
                + R::constant(hd * hd - hs * hs) * f[i])
                / R::constant(hs * hd * (hd + hs))
        };
    }
    Ok(out)
}

/// Composite trapezoid (`np.trapezoid`) of values in the scalar `R` over float64 nodes, summed
/// with the compensation of the scalar (the plain sum at float64).
pub fn trapezoid<R: Real>(x: &[f64], y: &[R]) -> R {
    let mut sum = Accumulator::new(-R::ZERO);
    for (x, y) in x.windows(2).zip(y.windows(2)) {
        sum.add(R::constant(0.5 * (x[1] - x[0])) * (y[0] + y[1]));
    }
    sum.total()
}

/// The largest `a`, `b` or `c` [`three_j_squared`] accepts. The formula below is
/// computed in `f64` from binomial coefficients, whose largest intermediate is
/// `3^(a + b + c)` (about 1e183 at this bound), and its relative error grows with
/// the number of factors, about `a + b + c` units of round-off; the bound keeps both
/// far from their limits (the PAW one-center sums use `l` below 6).
pub const MAX_THREE_J: usize = 128;

/// `C(n, k)` by the multiplicative formula (`c <- c (n - k + i) / i`): every
/// intermediate is an integer, exact in `f64` below 2^53.
fn binomial(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    (1..=k).fold(1_f64, |c, i| c * (n - k + i) as f64 / i as f64)
}

/// [`three_j_squared`] in the scalar `R`. Float64 is the binomial formula below; float32 squares the
/// Wigner symbol of [`mandacaru_math::angular::wigner`], whose terms are ratios of integers kept
/// near one, so no intermediate leaves the float32 range (the binomials do, beyond `l` of about 40).
pub fn three_j_squared_in<R: Real>(a: usize, b: usize, c: usize) -> Result<R> {
    if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
        return Ok(R::constant(three_j_squared(a, b, c)?));
    }
    if a.max(b).max(c) > MAX_THREE_J {
        return Err(invalid(format!(
            "the squared 3j symbol is computed for angular momenta up to {MAX_THREE_J}, got \
             ({a}, {b}, {c})"
        )));
    }
    if (a + b + c) % 2 == 1 || c < a.abs_diff(b) || c > a + b {
        return Ok(R::ZERO);
    }
    let symbol = mandacaru_math::angular::wigner::<R>([a as i32, b as i32, c as i32], [0; 3]);
    Ok(symbol * symbol)
}

/// `n! / (x! y! z!)` for `x + y + z = n`, as two binomial coefficients.
fn multinomial(x: usize, y: usize, z: usize) -> f64 {
    binomial(x + y + z, x) * binomial(y + z, y)
}

/// `(a b c; 0 0 0)^2`, zero when `a + b + c` is odd or the triangle rule fails.
///
/// With `j = a + b + c` and `g = j / 2`,
/// `(a b c; 0 0 0)^2 = [g! / ((g-a)! (g-b)! (g-c)!)]^2 (j-2a)! (j-2b)! (j-2c)! / (j+1)!
/// = multinomial(g; g-a, g-b, g-c)^2 / ((j + 1) multinomial(j; j-2a, j-2b, j-2c))`,
/// which never forms a factorial (the factorial form returns 0 at (60, 60, 60) and NaN
/// at (100, 100, 100)). Each of `a`, `b`, `c` must be at most [`MAX_THREE_J`]; a larger
/// one is refused rather than computed with an unstated error.
pub fn three_j_squared(a: usize, b: usize, c: usize) -> Result<f64> {
    if a.max(b).max(c) > MAX_THREE_J {
        return Err(invalid(format!(
            "the squared 3j symbol is computed for angular momenta up to {MAX_THREE_J}, got \
             ({a}, {b}, {c})"
        )));
    }
    let j = a + b + c;
    if j % 2 == 1 || c < a.abs_diff(b) || c > a + b {
        return Ok(0.);
    }
    let g = j / 2;
    let half = multinomial(g - a, g - b, g - c);
    let full = multinomial(j - 2 * a, j - 2 * b, j - 2 * c);
    Ok(half * half / ((j + 1) as f64 * full))
}
