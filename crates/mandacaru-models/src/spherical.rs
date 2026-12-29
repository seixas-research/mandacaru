//! Spherical electrostatic and exchange-correlation models shared by atoms and PAW.
use super::{invalid, xc};
use mandacaru_math::{radial::validate, Buffer, Context, Real, Result};
use std::f64::consts::PI;

pub fn hartree(ctx: &Context, r: &[f64], density: &[f64]) -> Result<Buffer<f64>> {
    validate(r, density)?;
    let mut out = ctx.allocate::<f64>(r.len())?;
    let outer_total = r
        .windows(2)
        .zip(density.windows(2))
        .map(|(r, d)| 0.5 * (r[1] - r[0]) * (r[0] * d[0] + r[1] * d[1]))
        .sum::<f64>();
    let (mut inner, mut outer) = (0., 0.);
    for i in 0..r.len() {
        if i > 0 {
            let h = r[i] - r[i - 1];
            inner += 0.5 * h * (r[i - 1].powi(2) * density[i - 1] + r[i].powi(2) * density[i]);
            outer += 0.5 * h * (r[i - 1] * density[i - 1] + r[i] * density[i]);
        }
        out.as_mut_slice()[i] =
            4. * PI * (if r[i] == 0. { 0. } else { inner / r[i] } + outer_total - outer);
    }
    Ok(out)
}

/// The radial exchange-correlation of [`exchange_correlation_in`], in the scalar `R` of the
/// radial arrays.
pub struct RadialXc<R: Real = f64> {
    pub energy: R,
    pub per_particle: Buffer<R>,
    pub potential: Buffer<R>,
}

/// Smallest half-width of the radial gradient stencil, as a fraction of the radius.
///
/// A gradient-corrected potential is the transpose of the gradient that enters the energy, so
/// it carries a second derivative of the density. A nearest-neighbour difference on the fine
/// uniform grid of a heavy reference atom (1500 Z points to 30 Bohr: 3.4e-4 Bohr for cerium)
/// lets the self-consistent loop lock into a five-point density ripple: PBE cerium "converged"
/// with `v_xc` swinging by +-6 Ha at 4.7 Bohr on a density smooth to 2e-5, and a total energy
/// 111 Ha above the LDA one where it is 6 Ha below on half the points; the lanthanide reference
/// atoms did not converge at all. Physics does not vary on a scale below about one percent of
/// the radius (the legacy atom scheme reached the same value for the same reason), so the
/// gradient is the neighbour difference averaged with a biweight kernel `(1 - x^2)^2` of
/// half-width `min(GRADIENT_HALF_WIDTH r, GRADIENT_SMOOTHING_LENGTH)`: the neighbour difference
/// itself where the grid is that coarse, and blind to shorter wavelengths, which therefore no
/// longer feed back. (A difference across interpolated points `r +- s` was tried first: its
/// transpose deposits on points that beat against the grid and left a one-percent moire in the
/// potential, roughness 7.8e4 on cerium; a triangular kernel still leaked 650 through its
/// sidelobes.)
pub const GRADIENT_HALF_WIDTH: f64 = 0.01;
/// Largest half-width of the smoothing (Bohr). The ripple is a grid-scale mode (cerium is
/// stable at a spacing of 7.5e-4 Bohr and locks in at 3.4e-4), so a width of a few fine-grid
/// steps removes it; a wider kernel only costs accuracy where the density is steep (one percent
/// of the radius missed oxygen's continuum potential by 4.6e-3 Ha in [0.2, 1) Bohr, five times
/// the legacy scheme). Every grid coarser than this (all Z <= 20 generation grids, the stored
/// tables of a dataset) keeps the neighbour difference exactly.
pub const GRADIENT_SMOOTHING_LENGTH: f64 = 1e-3;

/// The neighbour difference of node `j`: `d_j = (rho_b - rho_a) * scale`.
fn neighbours<R: Real>(r: &[R], j: usize) -> (usize, usize, R) {
    let a = j.saturating_sub(1);
    let b = (j + 1).min(r.len() - 1);
    (a, b, R::ONE / (r[b] - r[a]))
}

/// The smoothing window of node `i`: `None` where the grid spacing already exceeds
/// `min(GRADIENT_HALF_WIDTH r_i, GRADIENT_SMOOTHING_LENGTH)` (the gradient is the neighbour
/// difference itself), else the first
/// node and the normalized biweight weights `(1 - ((r_j - r_i) / s)^2)^2` over `|r_j - r_i| < s`.
fn window<R: Real>(r: &[R], i: usize) -> Option<(usize, Vec<R>)> {
    let (a, b, _) = neighbours(r, i);
    let (reach, ceiling) = (
        <R as Real>::constant(GRADIENT_HALF_WIDTH) * r[i],
        <R as Real>::constant(GRADIENT_SMOOTHING_LENGTH),
    );
    let width = if ceiling < reach { ceiling } else { reach };
    if <R as Real>::constant(2.) * width <= r[b] - r[a] {
        return None;
    }
    let start = r.partition_point(|v| *v <= r[i] - width);
    let end = r.partition_point(|v| *v < r[i] + width);
    let mut weights = (start..end)
        .map(|j| (R::ONE - ((r[j] - r[i]) / width).powi(2)).powi(2))
        .collect::<Vec<_>>();
    let total = weights.iter().fold(-R::ZERO, |sum, w| sum + *w);
    for w in weights.iter_mut() {
        *w /= total;
    }
    Some((start, weights))
}

/// The checks of [`validate`] on arrays of the scalar of the run.
fn check<R: Real>(r: &[R], values: &[R]) -> Result<()> {
    if r.len() < 4
        || values.len() != r.len()
        || r[0] < R::ZERO
        || r.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(invalid(
            "radial arrays need at least four increasing nonnegative radii and matching values",
        ));
    }
    if r.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("radial mesh must be finite"));
    }
    if values.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("radial values must be finite"));
    }
    Ok(())
}

/// Variational radial LDA/PBE. The transpose derivative differentiates the same
/// discrete energy quadrature, including boundary nodes and unequal spacings; the gradient is
/// taken across at least `GRADIENT_HALF_WIDTH r` on either side.
pub fn exchange_correlation(
    ctx: &Context,
    r: &[f64],
    rho: &[f64],
    functional: &str,
    relativistic: bool,
) -> Result<RadialXc> {
    exchange_correlation_in::<f64>(ctx, r, rho, functional, relativistic)
}

/// [`exchange_correlation`] in the scalar `R` of the radial arrays: the radial weights, the
/// gradient stencil, the point functional and the transpose derivative are all formed in `R`
/// (one implementation: float64 is the arithmetic it always was).
pub fn exchange_correlation_in<R: Real + xc::Scalar>(
    ctx: &Context,
    r: &[R],
    rho: &[R],
    functional: &str,
    relativistic: bool,
) -> Result<RadialXc<R>> {
    Ok(evaluate(ctx, r, rho, functional, relativistic, None)?.0)
}

/// A radial meta-GGA at an explicit kinetic-energy density: the energy and the potentials at
/// fixed `tau` (the derivative of the energy in the density, through the density and its
/// gradient only) and `tau_derivative`, `de/dtau` per spin channel at every node. The orbital
/// equation of a generalized Kohn-Sham atom carries it as `-1/2 div(de/dtau grad phi)`.
pub struct RadialMetaXc<R: Real = f64> {
    pub xc: RadialXc<R>,
    pub tau_derivative: Buffer<R>,
}

/// Radial meta-GGA of the density `rho` and the spin-summed orbital kinetic-energy density `tau`
/// (`1/2 sum f |grad phi|^2`, nonnegative). The von Weizsaecker form of [`exchange_correlation`]
/// is not used: a functional that is not a meta-GGA raises.
pub fn exchange_correlation_meta(
    ctx: &Context,
    r: &[f64],
    rho: &[f64],
    tau: &[f64],
    functional: &str,
    relativistic: bool,
) -> Result<RadialMetaXc> {
    exchange_correlation_meta_in::<f64>(ctx, r, rho, tau, functional, relativistic)
}

/// [`exchange_correlation_meta`] in the scalar `R`; at `f64` it is that function.
pub fn exchange_correlation_meta_in<R: Real + xc::Scalar>(
    ctx: &Context,
    r: &[R],
    rho: &[R],
    tau: &[R],
    functional: &str,
    relativistic: bool,
) -> Result<RadialMetaXc<R>> {
    let kind = xc::semilocal_atomic(functional)?;
    if !kind.meta() {
        return Err(invalid("a radial kinetic-energy density needs a meta-GGA"));
    }
    if tau.len() != rho.len() || tau.iter().any(|t| !t.is_finite_value() || *t < R::ZERO) {
        return Err(invalid(
            "the radial kinetic-energy density must be finite, nonnegative and on the density's grid",
        ));
    }
    let (xc, derivative) = evaluate(ctx, r, rho, functional, relativistic, Some(tau))?;
    Ok(RadialMetaXc {
        xc,
        tau_derivative: derivative.ok_or_else(|| invalid("no kinetic-energy derivative"))?,
    })
}

/// The shared body: `tau` `None` is the von Weizsaecker form of the density itself (a
/// meta-GGA of [`exchange_correlation`]), `Some` an explicit spin-summed `tau`.
fn evaluate<R: Real + xc::Scalar>(
    ctx: &Context,
    r: &[R],
    rho: &[R],
    functional: &str,
    relativistic: bool,
    given_tau: Option<&[R]>,
) -> Result<(RadialXc<R>, Option<Buffer<R>>)> {
    check(r, rho)?;
    let Ok(kind) = xc::semilocal_atomic(functional) else {
        return Err(invalid(
            "radial XC needs positive radii, nonnegative density and a semilocal functional",
        ));
    };
    if r[0] <= R::ZERO || rho.iter().any(|v| *v < R::ZERO) {
        return Err(invalid(
            "radial XC needs positive radii, nonnegative density and lda or pbe",
        ));
    }
    let n = r.len();
    let mut weights = ctx.allocate::<R>(n)?;
    let mut flux = ctx.allocate::<R>(n)?;
    let mut potential = ctx.allocate::<R>(n)?;
    let mut per_particle = ctx.allocate::<R>(n)?;
    let mut tau_derivative = match given_tau {
        Some(_) => Some(ctx.allocate::<R>(n)?),
        None => None,
    };
    let gga = kind.gradient();
    let windows = if gga {
        (0..n).map(|i| window(r, i)).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let differences = if gga {
        (0..n)
            .map(|j| {
                let (a, b, scale) = neighbours(r, j);
                (rho[b] - rho[a]) * scale
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut energy = R::ZERO;
    for i in 0..n {
        let half = <R as Real>::constant(0.5);
        let width = if i == 0 {
            half * (r[1] - r[0])
        } else if i == n - 1 {
            half * (r[n - 1] - r[n - 2])
        } else {
            half * (r[i + 1] - r[i - 1])
        };
        let weight = <R as Real>::constant(4.) * <R as Real>::constant(PI) * r[i] * r[i] * width;
        weights.as_mut_slice()[i] = weight;
        let gradient = match windows.get(i) {
            None => R::ZERO,
            Some(None) => differences[i],
            Some(Some((start, weights))) => weights
                .iter()
                .enumerate()
                .map(|(k, w)| *w * differences[start + k])
                .fold(-R::ZERO, |sum, term| sum + term),
        };
        let sigma = gradient * gradient / <R as Real>::constant(4.);
        let density = rho[i] / <R as Real>::constant(2.);
        let meta = kind.meta() && density > <R as Real>::constant(1e-30);
        let tau = match given_tau {
            Some(given) => {
                if meta {
                    <R as Real>::constant(0.5) * given[i]
                } else {
                    R::ZERO
                }
            }
            None => {
                if meta {
                    sigma / (<R as Real>::constant(2.) * density)
                } else {
                    R::ZERO
                }
            }
        };
        // The far tail of a float32 atom, below the range of the functional's powers, is empty.
        let (f, df) = if kind.meta() && density.report() <= <R as xc::Scalar>::META_DENSITY_FLOOR {
            (R::ZERO, [R::ZERO; 7])
        } else {
            xc::point_partials_as(
                kind,
                [density, density, sigma, sigma, sigma, tau, tau],
                relativistic,
            )?
        };
        energy += weight * f;
        per_particle.as_mut_slice()[i] = if rho[i] > R::ZERO {
            f / rho[i]
        } else {
            R::ZERO
        };
        if let Some(derivative) = tau_derivative.as_mut() {
            derivative.as_mut_slice()[i] = if meta {
                half * (df[5] + df[6])
            } else {
                R::ZERO
            };
        }
        let (d_rho_tau, d_sigma_tau) = if meta && given_tau.is_none() {
            (
                -half * (df[5] + df[6]) * (tau / density),
                (df[5] + df[6]) / (<R as Real>::constant(2.) * density),
            )
        } else {
            (R::ZERO, R::ZERO)
        };
        potential.as_mut_slice()[i] = half * (df[0] + df[1]) + d_rho_tau;
        flux.as_mut_slice()[i] = half * weight * gradient * (df[2] + df[3] + df[4] + d_sigma_tau);
    }
    if gga {
        // The transpose of the smoothing, then of the neighbour difference.
        let mut spread = vec![R::ZERO; n];
        for (i, window) in windows.iter().enumerate() {
            let value = flux.as_slice()[i];
            match window {
                None => spread[i] += value,
                Some((start, weights)) => {
                    for (k, w) in weights.iter().enumerate() {
                        spread[start + k] += *w * value;
                    }
                }
            }
        }
        for (j, value) in spread.iter().enumerate() {
            let (a, b, scale) = neighbours(r, j);
            let value = *value * scale;
            potential.as_mut_slice()[a] -= value / weights.as_slice()[a];
            potential.as_mut_slice()[b] += value / weights.as_slice()[b];
        }
    }
    Ok((
        RadialXc {
            energy,
            per_particle,
            potential,
        },
        tau_derivative,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn radial_pbe_potential_differentiates_discrete_energy() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let r = (1..201).map(|i| i as f64 * 0.025).collect::<Vec<_>>();
        let rho = r.iter().map(|r| (-2. * r).exp() / PI).collect::<Vec<_>>();
        let result = exchange_correlation(&ctx, &r, &rho, "pbe", false).unwrap();
        for index in [0, 1, 70, 199] {
            let mut plus = rho.clone();
            let mut minus = rho.clone();
            let step = 1e-5 * rho[index];
            plus[index] += step;
            minus[index] -= step;
            let ep = exchange_correlation(&ctx, &r, &plus, "pbe", false)
                .unwrap()
                .energy;
            let em = exchange_correlation(&ctx, &r, &minus, "pbe", false)
                .unwrap()
                .energy;
            let weight = 4.
                * PI
                * r[index]
                * r[index]
                * 0.025
                * if index == 0 || index == 199 { 0.5 } else { 1. };
            assert!(
                ((ep - em) / (2. * step) - weight * result.potential.as_slice()[index]).abs()
                    < 2e-7
            );
        }
    }
    #[test]
    fn radial_rpbe_pbesol_and_r2scan_potentials_differentiate_discrete_energy() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let r = (1..201).map(|i| i as f64 * 0.025).collect::<Vec<_>>();
        let rho = r.iter().map(|r| (-2. * r).exp() / PI).collect::<Vec<_>>();
        for functional in ["rpbe", "pbesol", "r2scan"] {
            let result = exchange_correlation(&ctx, &r, &rho, functional, false).unwrap();
            for index in [0, 1, 70, 199] {
                let mut plus = rho.clone();
                let mut minus = rho.clone();
                let step = 1e-5 * rho[index];
                plus[index] += step;
                minus[index] -= step;
                let ep = exchange_correlation(&ctx, &r, &plus, functional, false)
                    .unwrap()
                    .energy;
                let em = exchange_correlation(&ctx, &r, &minus, functional, false)
                    .unwrap()
                    .energy;
                let weight = 4.
                    * PI
                    * r[index]
                    * r[index]
                    * 0.025
                    * if index == 0 || index == 199 { 0.5 } else { 1. };
                let miss =
                    ((ep - em) / (2. * step) - weight * result.potential.as_slice()[index]).abs();
                assert!(miss < 2e-6, "{functional} node {index}: miss {miss:e}");
            }
        }
    }
    /// The smoothed branch (a grid finer than `GRADIENT_SMOOTHING_LENGTH`): the potential is
    /// still the exact derivative of the discrete energy, inside the window, at the edge where
    /// the window switches on, and at the clipped last node.
    #[test]
    fn the_smoothed_gradient_potential_differentiates_discrete_energy() {
        let ctx = Context::new(Some(1), 1 << 24).unwrap();
        let h = 2e-4;
        let r = (1..10001).map(|i| i as f64 * h).collect::<Vec<_>>();
        let rho = r
            .iter()
            .map(|r| (-2. * r).exp() / PI + 0.05 * (-0.5 * (r - 1.2f64).powi(2) / 0.04).exp())
            .collect::<Vec<_>>();
        assert!(window(&r, 5000).is_some() && window(&r, 50).is_none());
        let result = exchange_correlation(&ctx, &r, &rho, "pbe", false).unwrap();
        let n = r.len();
        for index in [99, 100, 101, 400, 3000, 6000, n - 2, n - 1] {
            let energy = |step: f64| {
                let mut d = rho.clone();
                d[index] += step;
                exchange_correlation(&ctx, &r, &d, "pbe", false)
                    .unwrap()
                    .energy
            };
            let step = 1e-5 * rho[index];
            let central = |s: f64| (energy(s) - energy(-s)) / (2. * s);
            let fd = (4. * central(step) - central(2. * step)) / 3.;
            let width = if index == n - 1 { 0.5 * h } else { h };
            let weight = 4. * PI * r[index] * r[index] * width;
            let got = result.potential.as_slice()[index];
            // Near the switch-on radius (r = 0.02 Bohr) a node weighs 1e-6 and the difference of
            // the energy cannot resolve better than about 1e-5 (node 99 at steps 1e-4 / 1e-5 /
            // 1e-6: 2.5e-5 / 2.2e-6 / 1.1e-4, round-off taking over; node 101: 9.9e-6). From
            // r = 0.08 on the measured miss is 2.4e-7 to 3.6e-9.
            let gate = if r[index] < 0.05 { 3e-5 } else { 1e-6 };
            assert!(
                (fd / weight - got).abs() < gate * got.abs().max(1.),
                "node {index}: {} against {got}",
                fd / weight
            );
        }
    }
}
