//! Spin-resolved local, gradient, meta-GGA and screened exchange kernels.
//! Forward derivatives of the energy expression and
//! skew-adjoint grid differences make the potential a derivative by construction.
use super::grid_xc::{self, Stencil};
use super::{invalid, Semilocal};
use mandacaru_math::SpatialGrid;
use mandacaru_math::{product, Buffer, Context, Result};
use std::f64::consts::PI;

mod ad;
mod hybrid;

pub(crate) use ad::{Jet, Scalar, Taylor2};
pub use hybrid::{
    exchange_hole_batch, exchange_hole_curve, exchange_hole_hessian_batch, hole_kink_gradient,
    hybrid_batch, point_batch,
};
use hybrid::{hse_partials, hybrid_eval};

/// The LDA or PBE point function of `name`: the two functionals of the atomic and radial
/// solvers.
pub fn lda_or_pbe(name: &str) -> Result<Semilocal> {
    match Semilocal::parse(name) {
        Some(kind @ (Semilocal::Lda | Semilocal::Pbe | Semilocal::RegPbe)) => Ok(kind),
        _ => Err(invalid("expected canonical XC name lda or pbe")),
    }
}
/// `kind` where it is LDA or PBE (the five-variable collinear functions).
fn collinear(kind: Semilocal) -> Result<Semilocal> {
    match kind {
        Semilocal::Lda | Semilocal::Pbe | Semilocal::RegPbe => Ok(kind),
        _ => Err(invalid("expected canonical XC name lda or pbe")),
    }
}
fn pz<S: Scalar>(rs: Jet<S>, ferro: bool) -> Jet<S> {
    let (gamma, b1, b2, a, b) = if ferro {
        (-0.0843, 1.3981, 0.2611, 0.01555, -0.0269)
    } else {
        (-0.1423, 1.0529, 0.3334, 0.0311, -0.048)
    };
    if rs.re() >= 1. {
        return gamma / (1. + b1 * rs.pow(0.5) + b2 * rs);
    }
    let denominator = 1. + b1 + b2;
    let d = gamma / denominator - b;
    let c = -gamma * (b1 / 2. + b2) / (denominator * denominator) - a - d;
    a * rs.ln() + b + c * rs * rs.ln() + d * rs
}
fn pw<S: Scalar>(rs: Jet<S>, params: [f64; 6]) -> Jet<S> {
    let [a, a1, b1, b2, b3, b4] = params;
    let q = 2. * a * (b1 * rs.pow(0.5) + b2 * rs + b3 * rs.pow(1.5) + b4 * rs * rs);
    -2. * a * (1. + a1 * rs) * (1. / q).ln1p()
}
/// f and its five partials with respect to (up, down, uu, ud, dd).
pub fn partials(kind: Semilocal, values: [f64; 5]) -> Result<(f64, [f64; 5])> {
    partials_relativistic(kind, values, false)
}
pub fn partials_relativistic(
    kind: Semilocal,
    values: [f64; 5],
    relativistic: bool,
) -> Result<(f64, [f64; 5])> {
    let kind = collinear(kind)?;
    check_semilocal(values)?;
    let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
    let f = semilocal(kind, variables, relativistic);
    if !f.v.is_finite() || f.d.iter().any(|d| !d.is_finite()) {
        return Err(invalid("nonfinite XC evaluation"));
    }
    Ok((f.v, std::array::from_fn(|i| f.d[i])))
}
fn check_semilocal(values: [f64; 5]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite())
        || values[0] < 0.
        || values[1] < 0.
        || values[2] < 0.
        || values[4] < 0.
    {
        return Err(invalid(
            "XC densities and diagonal gradient contractions must be finite and nonnegative",
        ));
    }
    Ok(())
}
/// MacDonald-Vosko scalar-relativistic exchange factor Phi(r_s).
fn relativistic_exchange_factor<S: Scalar>(rho: Jet<S>) -> Jet<S> {
    let beta = (3. * PI * PI * rho).pow(1. / 3.) / 137.035999177;
    if beta.re() < 1e-2 {
        1. - (2. / 3.) * beta.pow(2.) + (2. / 5.) * beta.pow(4.)
    } else {
        let asinh = beta.unary(
            beta.v.asinh(),
            (S::constant(1.) + beta.v * beta.v).sqrt().recip(),
        );
        let f = (1. + beta * beta).pow(0.5) / beta - asinh / (beta * beta);
        1. - 1.5 * f * f
    }
}

/// The LDA or PBE energy per volume of `(up, down, uu, ud, dd)`, in any [`Scalar`]: `f64`
/// variables give the potential, `Jet<f64>` variables the kernel.
fn semilocal<S: Scalar>(kind: Semilocal, variables: [Jet<S>; 5], relativistic: bool) -> Jet<S> {
    let [up, dn, suu, sud, sdd] = variables;
    let beta = 0.06672455060314922;
    let gamma = (1. - 2f64.ln()) / (PI * PI);
    let mut f = Jet::c(0.);
    for (rho, sigma) in [(up * 2., suu * 4.), (dn * 2., sdd * 4.)] {
        if rho.re() <= 2e-12 {
            continue;
        }
        let mut fx = -0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.);
        if matches!(kind, Semilocal::Pbe | Semilocal::RegPbe) {
            let kf = (3. * PI * PI * rho).pow(1. / 3.);
            let s2 = sigma / (4. * kf * kf * rho * rho);
            fx = fx * (1. + 0.804 - 0.804 / (1. + (beta * PI * PI / 3.) * s2 / 0.804));
        }
        if relativistic {
            fx = fx * relativistic_exchange_factor(rho);
        }
        f = f + 0.5 * fx;
    }
    let rho = up + dn;
    if rho.re() > 1e-12 {
        let eps2 = 1e-4;
        let z = if kind == Semilocal::RegPbe {
            (up - dn) / rho
        } else {
            (1. - 1e-12) * ((up - dn) / rho)
        };
        let fz = if kind == Semilocal::RegPbe {
            let p = ((1. + z) * (1. + z) + eps2).pow(2. / 3.);
            let m = ((1. - z) * (1. - z) + eps2).pow(2. / 3.);
            (p + m - 2.) / (2f64.powf(4. / 3.) - 2.)
        } else {
            ((1. + z).pow(4. / 3.) + (1. - z).pow(4. / 3.) - 2.) / (2f64.powf(4. / 3.) - 2.)
        };
        let rs = (3. / (4. * PI) / rho).pow(1. / 3.);
        let ec = if kind == Semilocal::Lda {
            let para = pz(rs, false);
            para + fz * (pz(rs, true) - para)
        } else {
            let para = pw(rs, [0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294]);
            let ferro = pw(rs, [0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517]);
            let stiffness = -pw(rs, [0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671]);
            para + stiffness * fz * (1. - z.pow(4.)) / 1.709921 + (ferro - para) * fz * z.pow(4.)
        };
        let mut correlation = ec;
        if matches!(kind, Semilocal::Pbe | Semilocal::RegPbe) {
            let phi = if kind == Semilocal::RegPbe {
                let p = ((1. + z) * (1. + z) + eps2).pow(1. / 3.);
                let m = ((1. - z) * (1. - z) + eps2).pow(1. / 3.);
                0.5 * (p + m)
            } else {
                0.5 * ((1. + z).pow(2. / 3.) + (1. - z).pow(2. / 3.))
            };
            let kf = (3. * PI * PI * rho).pow(1. / 3.);
            let t2 = (suu + 2. * sud + sdd) / (4. * phi * phi * (4. / PI * kf) * rho * rho);
            let ratio = beta / gamma;
            let a = ratio / (-ec / (gamma * phi.pow(3.))).expm1();
            let at = a * t2;
            correlation = correlation
                + gamma * phi.pow(3.) * (ratio * t2 * (1. + at) / (1. + at + at * at)).ln1p();
        }
        f = f + rho * correlation;
    }
    f
}
/// The energy per volume of LDA, PBE or the HSE06 semilocal part at `(up, down, uu, ud, dd)`, its five partials and
/// their 5 x 5 symmetric matrix of second partials (the point kernel), from the same
/// expression as [`partials_relativistic`] evaluated forward over forward. Exact up to
/// round-off, with the same floors and branches as the potential: on a branch boundary
/// (`rs = 1` of Perdew-Zunger, a density at a floor) it is the one-sided derivative of the
/// branch the value takes.
pub fn point_hessian(
    kind: Semilocal,
    values: [f64; 5],
    relativistic: bool,
) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
    check_semilocal(values)?;
    let variables = std::array::from_fn(|i| Jet::variable(Jet::<f64>::variable(values[i], i), i));
    let f = match kind {
        Semilocal::Lda | Semilocal::Pbe | Semilocal::RegPbe => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid_eval(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
        )?,
        Semilocal::R2scan => {
            return Err(invalid("the XC kernel is defined for lda, pbe and hse06"))
        }
    };
    let first: [f64; 5] = std::array::from_fn(|i| f.d[i].v);
    let mut second = [[0.; 5]; 5];
    for (i, row) in second.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            // The two mixed orders differ only by round-off; their mean is symmetric exactly.
            *value = 0.5 * (f.d[i].d[j] + f.d[j].d[i]);
        }
    }
    if !f.v.v.is_finite()
        || first.iter().any(|v| !v.is_finite())
        || second.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite XC kernel evaluation"));
    }
    Ok((f.v.v, first, second))
}
/// The five partials of LDA, PBE or the HSE06 semilocal part along the curve `values(t)` (each variable a [`Taylor2`]),
/// from the same expression as [`partials_relativistic`] with the same floors and branches (the
/// branch the value at `t = 0` takes). Their `t` and `t^2` coefficients are the kernel and half
/// the third derivative contracted with the curve.
pub(crate) fn curve_partials(
    kind: Semilocal,
    values: [Taylor2; 5],
    relativistic: bool,
) -> Result<[Taylor2; 5]> {
    Ok(curve_function(kind, values, relativistic)?.1)
}
/// [`curve_partials`] with the value of the energy per volume along the curve.
pub(crate) fn curve_function(
    kind: Semilocal,
    values: [Taylor2; 5],
    relativistic: bool,
) -> Result<(Taylor2, [Taylor2; 5])> {
    check_semilocal(values.map(|v| v.c[0]))?;
    let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
    let f = match kind {
        Semilocal::Lda | Semilocal::Pbe | Semilocal::RegPbe => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid_eval(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
        )?,
        Semilocal::R2scan => {
            return Err(invalid(
                "the third-order XC kernel is defined for lda, pbe and hse06",
            ))
        }
    };
    if f.d.iter().take(5).flat_map(|d| d.c).any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite third-order XC evaluation"));
    }
    Ok((f.v, std::array::from_fn(|i| f.d[i])))
}
/// The point function, its five partials and their 5 x 5 symmetric matrix of second partials
/// along the curve `values(t)` (each variable a [`Taylor2`]): [`point_hessian`] forward over
/// forward on a curve, so the `t` coefficient of a second partial is the third derivative along
/// the curve and the `t^2` coefficient carries the fourth.
pub(crate) fn curve_hessian(
    kind: Semilocal,
    values: [Taylor2; 5],
    relativistic: bool,
) -> Result<(Taylor2, [Taylor2; 5], [[Taylor2; 5]; 5])> {
    check_semilocal(values.map(|v| v.c[0]))?;
    let variables = std::array::from_fn(|i| Jet::variable(Jet::variable(values[i], i), i));
    let f = match kind {
        Semilocal::Lda | Semilocal::Pbe | Semilocal::RegPbe => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid_eval(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
        )?,
        Semilocal::R2scan => {
            return Err(invalid("the XC kernel is defined for lda, pbe and hse06"))
        }
    };
    let half = Taylor2::constant(0.5);
    let first: [Taylor2; 5] = std::array::from_fn(|i| f.d[i].v);
    let second: [[Taylor2; 5]; 5] =
        std::array::from_fn(|i| std::array::from_fn(|j| (f.d[i].d[j] + f.d[j].d[i]) * half));
    if first
        .iter()
        .chain(second.iter().flatten())
        .chain([&f.v.v])
        .any(|v| v.c.iter().any(|c| !c.is_finite()))
    {
        return Err(invalid("nonfinite XC curve Hessian"));
    }
    Ok((f.v.v, first, second))
}
/// Unpolarized LDA split into its parts at total density `rho` (floored at 1e-30):
/// `(e_x, v_x, e_c, v_c)`, the Slater exchange and Perdew-Zunger correlation energies per
/// electron and potentials (Hartree). The same `pz` as the grid kernels, differentiated once.
pub fn lda_terms(rho: f64) -> (f64, f64, f64, f64) {
    let rho = rho.max(1e-30);
    let density = Jet::variable(rho, 0);
    let exchange = -0.75 * (3. / PI).cbrt() * density.pow(4. / 3.);
    let rs = (3. / (4. * PI) / density).pow(1. / 3.);
    let correlation = density * pz(rs, false);
    (
        exchange.v / rho,
        exchange.d[0],
        correlation.v / rho,
        correlation.d[0],
    )
}
/// Energy per volume and derivatives in (up, down, uu, ud, dd, tau_up, tau_down).
/// Meta-GGA evaluation is separate from the density-only grid API: callers
/// must supply the kinetic-energy densities rather than silently substituting.
pub fn point_partials(
    kind: Semilocal,
    values: [f64; 7],
    relativistic: bool,
) -> Result<(f64, [f64; 7])> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("point XC variables must be finite"));
    }
    match kind {
        Semilocal::Lda | Semilocal::Pbe | Semilocal::RegPbe => {
            let (energy, derivative) =
                partials_relativistic(kind, std::array::from_fn(|i| values[i]), relativistic)?;
            Ok((
                energy,
                std::array::from_fn(|i| if i < 5 { derivative[i] } else { 0. }),
            ))
        }
        Semilocal::Hse06 => hse_partials(values, relativistic),
        Semilocal::R2scan => {
            if values.iter().any(|v| !v.is_finite())
                || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i] < 0.)
            {
                return Err(invalid("point XC requires finite physical densities, diagonal contractions and kinetic densities"));
            }
            let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
            let f = meta(variables, relativistic)?;
            if !f.v.is_finite() || f.d.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite meta-GGA evaluation"));
            }
            Ok((f.v, f.d))
        }
    }
}
/// The relative rounding allowed in a total density-gradient contraction, in units of `suu + sdd`:
/// 16 f64 epsilons (about 3.6e-15), against a measured 0.3 epsilon (the H2 midpoint of a spin-flip
/// trial density).
const CONTRACTION_ROUNDING: f64 = 16. * f64::EPSILON;

/// The r2SCAN energy per volume of `(up, down, uu, ud, dd, tau_up, tau_down)` in any [`Scalar`]
/// (zero at a total density at or below 1e-12).
fn meta<S: Scalar>(variables: [Jet<S>; 7], relativistic: bool) -> Result<Jet<S>> {
    let [up, dn, suu, sud, sdd, tu, td] = variables;
    let total = up + dn;
    if total.re() <= 1e-12 {
        return Ok(Jet::c(0.));
    }
    let mut f = Jet::c(0.);
    for (rho, sigma, tau) in [(2. * up, 4. * suu, 2. * tu), (2. * dn, 4. * sdd, 2. * td)] {
        if rho.re() > 2e-12 {
            let mut fx = r2_exchange(rho, sigma, tau);
            if relativistic {
                fx = fx * relativistic_exchange_factor(rho);
            }
            f = f + 0.5 * fx;
        }
    }
    let mut sigma = suu + 2. * sud + sdd;
    if sigma.re() < 0. {
        // `|grad rho_up + grad rho_down|^2` assembled from its three contractions cancels to
        // rounding where the two spin gradients are opposite (a bond midpoint under a
        // spin-flip trial density; a node of the total density in a polarized ground state).
        // The sum of three products each good to a few ulps leaves at most
        // `CONTRACTION_ROUNDING * (suu + sdd)` (`2 |sud| <= suu + sdd`), so a negative within
        // that bound is zero; the value is shifted, the derivatives are kept. Beyond it the
        // inputs are not a gradient field and the call raises. A nonnegative contraction does
        // not reach this branch, so its result is unchanged.
        if sigma.re() < -CONTRACTION_ROUNDING * (suu.re() + sdd.re()) {
            return Err(invalid(
                "total density-gradient contraction must be nonnegative",
            ));
        }
        sigma = sigma - sigma.re();
    }
    let z = (1. - 1e-12) * (up - dn) / total;
    Ok(f + r2_correlation(total, z, sigma, tu + td))
}

/// The r2SCAN energy per volume at `(up, down, uu, ud, dd, tau_up, tau_down)`, its seven partials
/// and their 7 x 7 symmetric matrix of second partials (the meta-GGA point kernel), forward over
/// forward through the same expression as [`point_partials`]. On a branch boundary (the floor of
/// the iso-orbital indicator below zero, the interpolation's tail above 2.5, a density at a floor)
/// it is the one-sided derivative of the branch the value takes; zero at a total density at or
/// below 1e-12, as the potential.
pub fn point_hessian_meta(values: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
    point_hessian_meta_relativistic(values, false)
}

pub fn point_hessian_meta_relativistic(
    values: [f64; 7],
    relativistic: bool,
) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
    if values.iter().any(|v| !v.is_finite()) || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i] < 0.) {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let variables = std::array::from_fn(|i| Jet::variable(Jet::<f64>::variable(values[i], i), i));
    let f = meta(variables, relativistic)?;
    let first: [f64; 7] = std::array::from_fn(|i| f.d[i].v);
    let mut second = [[0.; 7]; 7];
    for (i, row) in second.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = 0.5 * (f.d[i].d[j] + f.d[j].d[i]);
        }
    }
    if !f.v.v.is_finite()
        || first.iter().any(|v| !v.is_finite())
        || second.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite meta-GGA kernel evaluation"));
    }
    Ok((f.v.v, first, second))
}

/// The r2SCAN value, partials, second partials and third partials at `values` (`T[i][j][k]`),
/// forward over forward over forward, with the floors and branches of [`point_hessian_meta`] (the
/// Value, first, second, and third partials of a 7-variable meta-GGA point function.
pub type MetaThirdPartials = (f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7]);

/// branch the value takes).
pub fn point_third_meta(values: [f64; 7]) -> Result<MetaThirdPartials> {
    point_third_meta_relativistic(values, false)
}

pub fn point_third_meta_relativistic(
    values: [f64; 7],
    relativistic: bool,
) -> Result<MetaThirdPartials> {
    if values.iter().any(|v| !v.is_finite()) || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i] < 0.) {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let variables = std::array::from_fn(|i| {
        Jet::variable(Jet::variable(Jet::<f64>::variable(values[i], i), i), i)
    });
    let f = meta(variables, relativistic)?;
    let first: [f64; 7] = std::array::from_fn(|i| f.d[i].v.v);
    let second: [[f64; 7]; 7] =
        std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (f.d[i].d[j].v + f.d[j].d[i].v)));
    let third: [[[f64; 7]; 7]; 7] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                (f.d[i].d[j].d[k]
                    + f.d[i].d[k].d[j]
                    + f.d[j].d[i].d[k]
                    + f.d[j].d[k].d[i]
                    + f.d[k].d[i].d[j]
                    + f.d[k].d[j].d[i])
                    / 6.
            })
        })
    });
    if !f.v.v.v.is_finite()
        || first
            .iter()
            .chain(second.iter().flatten())
            .chain(third.iter().flatten().flatten())
            .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite third-order meta-GGA evaluation"));
    }
    Ok((f.v.v.v, first, second, third))
}

/// The seven partials of r2SCAN along the curve `values(t)` in `(up, down, uu, ud, dd, tau_up,
/// tau_down)` (each a [`Taylor2`]), from the same expression as [`point_partials`] with the same
/// floors and branches (the branch the value at `t = 0` takes): their `t` and `t^2` coefficients
/// are the meta-GGA kernel and half its third derivative contracted with the curve.
pub(crate) fn curve_partials_meta_relativistic(
    values: [Taylor2; 7],
    relativistic: bool,
) -> Result<[Taylor2; 7]> {
    let start = values.map(|v| v.c[0]);
    if start.iter().any(|v| !v.is_finite()) || [0, 1, 2, 4, 5, 6].iter().any(|&i| start[i] < 0.) {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let f = meta(
        std::array::from_fn(|i| Jet::variable(values[i], i)),
        relativistic,
    )?;
    if f.d.iter().flat_map(|d| d.c).any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite third-order meta-GGA evaluation"));
    }
    Ok(f.d)
}

const R2_CX: [f64; 8] = [
    1.,
    -0.667,
    -0.4445555,
    -0.663086601049,
    1.451297044490,
    -0.887998041597,
    0.234528941479,
    -0.023185843322,
];
const R2_CC: [f64; 8] = [
    1.,
    -0.64,
    -0.4352,
    -1.535685604549,
    3.061560252175,
    -1.915710236206,
    0.516884468372,
    -0.051848879792,
];
fn slope(c: &[f64; 8]) -> f64 {
    c.iter().enumerate().map(|(i, c)| i as f64 * c).sum()
}
fn alpha_floor<S: Scalar>(a: Jet<S>) -> Jet<S> {
    if a.re() < 0. {
        0.5 * (a / 0.5).tanh()
    } else {
        a
    }
}
fn interpolation<S: Scalar>(a: Jet<S>, c: &[f64; 8], tail: f64, scale: f64) -> Jet<S> {
    if a.re() > 2.5 {
        -scale * (tail / (1. - a)).exp()
    } else {
        c.iter().rev().fold(Jet::c(0.), |value, &c| value * a + c)
    }
}
fn r2_exchange<S: Scalar>(rho: Jet<S>, sigma: Jet<S>, tau: Jet<S>) -> Jet<S> {
    let kf2 = (3. * PI * PI * rho).pow(2. / 3.);
    let p = sigma / (4. * kf2 * rho * rho);
    let tw = sigma / (8. * rho);
    let alpha = alpha_floor((tau - tw) / (0.3 * kf2 * rho + 0.001 * tw));
    let damping = (-p * p / 0.361f64.powi(4)).exp();
    let restored = -slope(&R2_CX) * (1. - 1.174);
    let x = ((20. / 27. + 5. * 0.001 / 3.) * restored * damping + 10. / 81.) * p;
    let h1 = 1. + 0.065 - 0.065 / (1. + x / 0.065);
    let fx = interpolation(alpha, &R2_CX, 0.8, 1.24);
    let safe = if p.re() < 1e-30 { Jet::c(1e-30) } else { p };
    let gx = 1. - (-4.9479 / safe.pow(0.25)).exp();
    -0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.) * (h1 + fx * (1.174 - h1)) * gx
}
fn pw_slope<S: Scalar>(rs: Jet<S>, params: [f64; 6]) -> Jet<S> {
    let [a, a1, b1, b2, b3, b4] = params;
    let q = 2. * a * (b1 * rs.pow(0.5) + b2 * rs + b3 * rs.pow(1.5) + b4 * rs * rs);
    let dq = a * (b1 / rs.pow(0.5) + 2. * b2 + 3. * b3 * rs.pow(0.5) + 4. * b4 * rs);
    -2. * a * a1 * (1. / q).ln1p() + 2. * a * (1. + a1 * rs) * dq / (q * q + q)
}
fn polarized_pw<S: Scalar>(rs: Jet<S>, z: Jet<S>, derivative: bool) -> Jet<S> {
    let fz = ((1. + z).pow(4. / 3.) + (1. - z).pow(4. / 3.) - 2.) / (2f64.powf(4. / 3.) - 2.);
    let evaluate: fn(Jet<S>, [f64; 6]) -> Jet<S> = if derivative { pw_slope::<S> } else { pw::<S> };
    let para = evaluate(rs, [0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294]);
    let ferro = evaluate(rs, [0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517]);
    let stiffness = -evaluate(rs, [0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671]);
    para + stiffness * fz * (1. - z.pow(4.)) / 1.709921 + (ferro - para) * fz * z.pow(4.)
}
fn r2_correlation<S: Scalar>(rho: Jet<S>, z: Jet<S>, sigma: Jet<S>, tau: Jet<S>) -> Jet<S> {
    let gamma = (1. - 2f64.ln()) / (PI * PI);
    let kf2 = (3. * PI * PI * rho).pow(2. / 3.);
    let p = sigma / (4. * kf2 * rho * rho);
    let tw = sigma / (8. * rho);
    let ds = 0.5 * ((1. + z).pow(5. / 3.) + (1. - z).pow(5. / 3.));
    let dx = 0.5 * ((1. + z).pow(4. / 3.) + (1. - z).pow(4. / 3.));
    let phi = 0.5 * ((1. + z).pow(2. / 3.) + (1. - z).pow(2. / 3.));
    let phi3 = phi.pow(3.);
    let alpha = alpha_floor((tau - tw) / (0.3 * kf2 * rho * ds + 0.001 * tw));
    let damping = (-p * p / 0.361f64.powi(4)).exp();
    let rs = (3. / (4. * PI * rho)).pow(1. / 3.);
    let e1 = polarized_pw(rs, z, false);
    let de1 = polarized_pw(rs, z, true);
    let gc = (1. - 2.3631 * (dx - 1.)) * (1. - z.pow(12.));
    let den = 1. + 0.0889 * rs.pow(0.5) + 0.125541 * rs;
    let e0 = -0.0285764 / den;
    let de0 = 0.0285764 * (0.5 * 0.0889 / rs.pow(0.5) + 0.125541) / (den * den);
    let w1 = (-e1 / (gamma * phi3)).expm1();
    let beta = 0.066725 * (1. + 0.1 * rs) / (1. + 0.1778 * rs);
    let ks2 = 4. * (3. * PI * PI * rho).pow(1. / 3.) / PI;
    let t2 = sigma / (4. * phi * phi * ks2 * rho * rho);
    let y = beta / (gamma * w1) * t2;
    let dy = slope(&R2_CC) / (27. * gamma * ds * phi3 * w1)
        * (20. * rs * (de0 * gc - de1) - 45. * 0.001 * (e0 * gc - e1))
        * p
        * damping;
    let g = (1. + 4. * (y - dy)).pow(-0.25);
    let e1_full = e1 + gamma * phi3 * (w1 * (1. - g)).ln1p();
    let w0 = (-e0 / 0.0285764).expm1();
    let g_inf = (1. + 4. * 0.128026 * p).pow(-0.25);
    let e0_full = (e0 + 0.0285764 * (w0 * (1. - g_inf)).ln1p()) * gc;
    rho * (e1_full + interpolation(alpha, &R2_CC, 1.5, 0.7) * (e0_full - e1_full))
}
/// Molecular orthorhombic ninth-point periodic-wrap stencil, also at boundaries.
pub fn derivative(grid: &SpatialGrid, field: &[f64], axis: usize, out: &mut [f64]) -> Result<()> {
    let n = grid.index.points();
    if axis > 2 || field.len() != n || out.len() != n {
        return Err(invalid("invalid XC derivative shape"));
    }
    if (0..3).any(|a| (0..3).any(|b| a != b && grid.step[(a, b)].abs() > 1e-14)) || grid.periodic {
        return Err(invalid(
            "native molecular XC derivatives require an orthorhombic isolated grid",
        ));
    }
    let shape = grid.index.shape();
    let stride = [shape[1] * shape[2], shape[2], 1][axis];
    let length = shape[axis];
    for (k, out) in out.iter_mut().enumerate() {
        let index = k / stride % length;
        let base = k - index * stride;
        *out = [0.8, -0.2, 4. / 105., -1. / 280.]
            .iter()
            .enumerate()
            .map(|(m, c)| {
                let ahead = (index + m + 1) % length;
                let back = (index + length - (m + 1) % length) % length;
                c * (field[base + ahead * stride] - field[base + back * stride])
            })
            .sum::<f64>()
            / grid.step[(axis, axis)];
    }
    Ok(())
}
pub struct Xc {
    pub energy: f64,
    pub potentials: Buffer<f64>,
    pub tau_potentials: Option<Buffer<f64>>,
    /// Flux `dE/d(grad rho_s)` of each spin (`[spin][axis][point]`), returned
    /// only when the caller supplied the density gradient itself: the caller
    /// then contracts it with the gradient's own dependence on its density
    /// matrix, and `potentials` leaves out the divergence of the flux.
    pub gradient_potentials: Option<Buffer<f64>>,
}
pub fn evaluate(ctx: &Context, grid: &SpatialGrid, densities: &[f64], name: &str) -> Result<Xc> {
    let name = lda_or_pbe(name)?.name();
    evaluate_fields(ctx, grid, densities, None, name)
}
pub fn evaluate_fields(
    ctx: &Context,
    grid: &SpatialGrid,
    densities: &[f64],
    kinetic: Option<&[f64]>,
    name: &str,
) -> Result<Xc> {
    evaluate_fields_relativistic(ctx, grid, densities, kinetic, None, name, false)
}
/// Semilocal exchange-correlation of two spin densities on a molecular grid.
///
/// `gradient` (`[spin][axis][point]`) is the density gradient a meta-GGA sees
/// when the caller builds it from the orbitals, `2 sum D phi grad phi`, so that
/// the Weizsaecker `|grad rho|^2 / 8 rho` of a single orbital equals the `tau`
/// built from the same orbital gradients (an iso-orbital indicator of exactly
/// zero). Without it the sampled density is differentiated on the grid. With
/// it the flux `dE/d(grad rho)` is returned in `Xc::gradient_potentials` and
/// its divergence is not subtracted from the potentials. The nonlocal
/// correlation keeps the grid derivative of the density. Only a meta-GGA
/// accepts the field.
pub fn evaluate_fields_relativistic(
    ctx: &Context,
    grid: &SpatialGrid,
    densities: &[f64],
    kinetic: Option<&[f64]>,
    gradient: Option<&[f64]>,
    name: &str,
    relativistic: bool,
) -> Result<Xc> {
    let definition = crate::functional(name)?;
    let kind = definition.semilocal;
    let nonlocal_b = definition.nonlocal_b;
    let n = grid.index.points();
    if densities.len() != product(&[2, n])?
        || kinetic.is_some_and(|t| {
            t.len() != densities.len() || t.iter().any(|v| !v.is_finite() || *v < 0.)
        })
    {
        return Err(invalid("XC requires two grid densities"));
    }
    if kind.meta() && kinetic.is_none() {
        return Err(invalid("r2scan requires both kinetic-energy densities"));
    }
    if let Some(field) = gradient {
        if !kind.meta() {
            return Err(invalid(
                "an orbital density gradient is defined only for a meta-GGA",
            ));
        }
        if field.len() != product(&[6, n])? || field.iter().any(|v| !v.is_finite()) {
            return Err(invalid("XC requires a finite density gradient per spin"));
        }
    }
    let mut potentials = ctx.allocate::<f64>(2 * n)?;
    let mut tau_potentials = if kind.meta() {
        Some(ctx.allocate::<f64>(2 * n)?)
    } else {
        None
    };
    let mut gradients = ctx.allocate::<f64>(6 * n)?;
    if kind.gradient() && (gradient.is_none() || nonlocal_b.is_some()) {
        grid_xc::field_gradients(
            &mut Stencil(grid),
            densities,
            2,
            n,
            gradients.as_mut_slice(),
        )?;
    }
    let nonlocal = if let Some(b) = nonlocal_b {
        let mut total = ctx.allocate::<f64>(n)?;
        let mut sigma = ctx.allocate::<f64>(n)?;
        for k in 0..n {
            total.as_mut_slice()[k] = densities[k] + densities[n + k];
            if total.as_slice()[k] > 1e-10 {
                sigma.as_mut_slice()[k] = (0..3)
                    .map(|a| {
                        (gradients.as_slice()[a * n + k] + gradients.as_slice()[(3 + a) * n + k])
                            .powi(2)
                    })
                    .sum();
            }
        }
        Some(super::nonlocal::evaluate(
            ctx,
            grid,
            total.as_slice(),
            sigma.as_slice(),
            super::nonlocal::Options {
                b,
                ..Default::default()
            },
        )?)
    } else {
        None
    };
    let mut flux = ctx.allocate::<f64>(6 * n)?;
    let mut product_flux = if gradient.is_some() {
        Some(ctx.allocate::<f64>(6 * n)?)
    } else {
        None
    };
    let semilocal = gradient.unwrap_or(gradients.as_slice());
    let mut work = ctx.allocate::<f64>(n)?;
    let mut energy = 0.;
    for k in 0..n {
        let weighted = densities[k] + densities[n + k] > grid_xc::WEIGHT_CUTOFF;
        let sigma = if weighted {
            grid_xc::contractions(semilocal, n, k)
        } else {
            [0.; 3]
        };
        let (f, mut df) = if kind.meta() && !weighted {
            (0., [0.; 7])
        } else {
            point_partials(
                kind,
                [
                    densities[k],
                    densities[n + k],
                    sigma[0],
                    sigma[1],
                    sigma[2],
                    kinetic.map(|v| v[k]).unwrap_or(0.),
                    kinetic.map(|v| v[n + k]).unwrap_or(0.),
                ],
                relativistic,
            )?
        };
        if let Some(ref nonlocal) = nonlocal {
            df[0] += nonlocal.density.as_slice()[k];
            df[1] += nonlocal.density.as_slice()[k];
            // With a supplied gradient the semilocal flux is returned whole
            // and the nonlocal one, on the grid derivative, stays here.
            if product_flux.is_none() {
                df[2] += nonlocal.sigma.as_slice()[k];
                df[3] += 2. * nonlocal.sigma.as_slice()[k];
                df[4] += nonlocal.sigma.as_slice()[k];
            } else if weighted {
                let s = nonlocal.sigma.as_slice()[k];
                for a in 0..3 {
                    let u = gradients.as_slice()[a * n + k];
                    let d = gradients.as_slice()[(3 + a) * n + k];
                    flux.as_mut_slice()[a * n + k] = 2. * s * u + 2. * s * d;
                    flux.as_mut_slice()[(3 + a) * n + k] = 2. * s * d + 2. * s * u;
                }
            }
        }
        energy += f;
        potentials.as_mut_slice()[k] = df[0];
        potentials.as_mut_slice()[n + k] = df[1];
        if let Some(ref mut tau) = tau_potentials {
            tau.as_mut_slice()[k] = df[5];
            tau.as_mut_slice()[n + k] = df[6];
        }
        if weighted && kind.gradient() {
            let target = product_flux.as_mut().unwrap_or(&mut flux).as_mut_slice();
            grid_xc::store_flux([df[2], df[3], df[4]], semilocal, n, k, target);
        }
    }
    if kind.gradient() && (product_flux.is_none() || nonlocal.is_some()) {
        grid_xc::subtract_divergence(
            &mut Stencil(grid),
            flux.as_slice(),
            2,
            n,
            potentials.as_mut_slice(),
            work.as_mut_slice(),
        )?;
    }
    Ok(Xc {
        energy: energy * grid.index.dv() + nonlocal.map_or(0., |v| v.energy),
        potentials,
        tau_potentials,
        gradient_potentials: product_flux,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r2scan_relativistic_exchange_matches_central_finite_difference() {
        let pt = [0.18, 0.09, 0.04, 0.015, 0.02, 0.22, 0.11];
        let (e0, grad, hess) = point_hessian_meta_relativistic(pt, true).unwrap();
        let (e_nr, grad_nr) = point_partials(Semilocal::R2scan, pt, false).unwrap();
        assert!((e0 - e_nr).abs() > 1e-6);
        assert!((grad[0] - grad_nr[0]).abs() > 1e-6);
        let h = 1e-6;
        for i in 0..7 {
            let mut p = pt;
            let mut m = pt;
            p[i] += h;
            m[i] -= h;
            let (ep, gp) = point_partials(Semilocal::R2scan, p, true).unwrap();
            let (em, gm) = point_partials(Semilocal::R2scan, m, true).unwrap();
            let fd_g = (ep - em) / (2. * h);
            assert!(
                (grad[i] - fd_g).abs() < 1e-10,
                "r2scan relativistic grad[{i}]: got {}, fd {fd_g}",
                grad[i]
            );
            for j in 0..7 {
                let fd_h = (gp[j] - gm[j]) / (2. * h);
                assert!(
                    (hess[i][j] - fd_h).abs() < 1e-8,
                    "r2scan relativistic hess[{i}][{j}]: got {}, fd {fd_h}",
                    hess[i][j]
                );
            }
        }
    }
}
