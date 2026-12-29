//! Spin-resolved local, gradient, meta-GGA and screened exchange kernels.
//! Forward derivatives of the energy expression and
//! skew-adjoint grid differences make the potential a derivative by construction.
use super::grid_xc::{self, GridReal, Stencil};
use super::{invalid, Semilocal};
use mandacaru_math::SpatialGrid;
use mandacaru_math::{product, Buffer, Context, Level, Result};
use std::f64::consts::PI;

/// Points per task of the exchange-correlation point loop of [`evaluate_fields_relativistic`]: the
/// unit handed to a lane, fixed by the grid and not by the number of lanes.
const POINT_TASK: usize = 2048;

mod ad;
mod hole_channel;
mod hole_series;
mod hybrid;
mod series;
mod wide;

pub use ad::Scalar;
use ad::{tangent_seeds, unseed, unseed_partial};
pub(crate) use ad::{Jet, Taylor2};
pub use hybrid::{
    exchange_hole_batch, exchange_hole_curve, exchange_hole_hessian_batch,
    exchange_hole_hessian_replaced_batch, exchange_hole_replaced_batch,
    exchange_hole_replaced_curve, exchange_hole_replaced_curve_hessian_in,
    exchange_hole_replaced_curve_in, hole_kink_gradient, hybrid_batch, hybrid_batch_as,
    point_batch, point_batch_as,
};
use hybrid::{
    hole_kink_gradient_as, hse_partials, hybrid_eval, hybrid_eval_scaled, hybrid_partials,
    Quadrature,
};
use wide::Wide;

/// The LDA or PBE point function of `name`: the two functionals of the atomic and radial
/// solvers.
pub fn lda_or_pbe(name: &str) -> Result<Semilocal> {
    match Semilocal::parse(name) {
        Some(kind @ (Semilocal::Lda | Semilocal::Pbe | Semilocal::RegPbe)) => Ok(kind),
        _ => Err(invalid("expected canonical XC name lda or pbe")),
    }
}

/// Semilocal functionals supported by the spherical radial XC and PAW-LCAO dataset generator.
pub fn semilocal_atomic(name: &str) -> Result<Semilocal> {
    match Semilocal::parse(name) {
        Some(
            kind @ (Semilocal::Lda
            | Semilocal::Pbe
            | Semilocal::RegPbe
            | Semilocal::Rpbe
            | Semilocal::Pbesol
            | Semilocal::R2scan),
        ) => Ok(kind),
        _ => Err(invalid(
            "expected canonical semilocal XC name lda, pbe, reg-pbe, rpbe, pbesol or r2scan",
        )),
    }
}
/// `kind` where it is LDA, PBE, RPBE, PBEsol, PBE0, B3LYP, B2PLYP, or PBE0-DH semilocal (the five-variable collinear functions).
fn collinear(kind: Semilocal) -> Result<Semilocal> {
    match kind {
        Semilocal::Lda
        | Semilocal::Pbe
        | Semilocal::RegPbe
        | Semilocal::Rpbe
        | Semilocal::Pbesol
        | Semilocal::Pbe0
        | Semilocal::B3lyp
        | Semilocal::B2plyp
        | Semilocal::Pbe0Dh
        | Semilocal::Hf => Ok(kind),
        _ => Err(invalid(
            "expected canonical XC name lda, pbe, rpbe, pbesol, pbe0, b3lyp, b2plyp or pbe0-dh",
        )),
    }
}
fn pz<S: Scalar, const N: usize>(rs: Jet<S, N>, ferro: bool) -> Jet<S, N> {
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
fn pw<S: Scalar, const N: usize>(rs: Jet<S, N>, params: [f64; 6]) -> Jet<S, N> {
    let [a, a1, b1, b2, b3, b4] = params;
    let q = 2. * a * (b1 * rs.pow(0.5) + b2 * rs + b3 * rs.pow(1.5) + b4 * rs * rs);
    -2. * a * (1. + a1 * rs) * (1. / q).ln1p()
}
fn vwn_channel<S: Scalar, const N: usize>(
    rs: Jet<S, N>,
    a: f64,
    x0: f64,
    b: f64,
    c: f64,
) -> Jet<S, N> {
    let x = rs.pow(0.5);
    let cap_x = x * x + b * x + c;
    let cap_x0 = x0 * x0 + b * x0 + c;
    let q = (4. * c - b * b).sqrt();
    let atan_term = (q / (2. * x + b)).atan();
    let dx = x - x0;
    a * ((x * x / cap_x).ln() + (2. * b / q) * atan_term
        - (b * x0 / cap_x0) * ((dx * dx / cap_x).ln() + (2. * (b + 2. * x0) / q) * atan_term))
}
fn lyp<S: Scalar, const N: usize>(
    up: Jet<S, N>,
    dn: Jet<S, N>,
    suu: Jet<S, N>,
    sud: Jet<S, N>,
    sdd: Jet<S, N>,
) -> Jet<S, N> {
    let a = 0.04918;
    let b = 0.132;
    let c = 0.2533;
    let d = 0.349;
    let cf = 0.3 * (3. * PI * PI).powf(2. / 3.);
    let rho = up + dn;
    let rho_m13 = rho.pow(-1. / 3.);
    let gamma = 1. + d * rho_m13;
    // `exp(-c rho^(-1/3)) rho^(-11/3)`. Its second partials form `rho^(-17/3)`, which passes the
    // largest float32 below a density of about 1.6e-7 while the exponential has already gone to
    // zero (an infinity times zero). There the one exponential of the summed exponents is taken
    // instead: the same number, with no power that overflows. Float64 never reaches the branch
    // (`rho^(-17/3)` is 1e68 at the 1e-12 floor), so its bits are those of the direct form.
    let omega = if rho.re().powf(-17. / 3.) < S::LARGEST {
        (-c * rho_m13).exp() / gamma * rho.pow(-11. / 3.)
    } else {
        (-c * rho_m13 - (11. / 3.) * rho.ln()).exp() / gamma
    };
    let delta = c * rho_m13 + d * rho_m13 / gamma;
    let sigma_tot = suu + 2. * sud + sdd;
    let local = -4. * a / gamma * (up * dn) / rho;
    let bracket = 2f64.powf(11. / 3.) * cf * (up.pow(8. / 3.) + dn.pow(8. / 3.))
        + (47. - 7. * delta) / 18. * sigma_tot
        - (45. - delta) / 18. * (suu + sdd)
        - (delta - 11.) / 9. * (up / rho * suu + dn / rho * sdd);
    let rho2 = rho * rho;
    let grad = -a
        * b
        * omega
        * (up * dn * bracket - (2. / 3.) * rho2 * sigma_tot
            + ((2. / 3.) * rho2 - up * up) * sdd
            + ((2. / 3.) * rho2 - dn * dn) * suu);
    local + grad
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
    let variables: [Jet<f64, 5>; 5] = std::array::from_fn(|i| Jet::variable(values[i], i));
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
fn relativistic_exchange_factor<S: Scalar, const N: usize>(rho: Jet<S, N>) -> Jet<S, N> {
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
fn b88_correction<S: Scalar, const N: usize>(rho: Jet<S, N>, sigma: Jet<S, N>) -> Jet<S, N> {
    let n_s = 0.5 * rho;
    let s_s = 0.25 * sigma;
    let x2 = s_s / n_s.pow(8. / 3.);
    let x_asinh = if x2.re() < 1e-8 {
        x2 * (1. - x2 / 6. + (3. / 40.) * x2 * x2)
    } else {
        let x = x2.pow(0.5);
        x * x.asinh()
    };
    let b_b88 = 0.0042;
    -2. * b_b88 * n_s.pow(4. / 3.) * x2 / (1. + 6. * b_b88 * x_asinh)
}
fn semilocal<S: Scalar, const N: usize>(
    kind: Semilocal,
    variables: [Jet<S, N>; 5],
    relativistic: bool,
) -> Jet<S, N> {
    semilocal_with_corr_scale(kind, variables, relativistic, 1.)
}
pub(super) fn semilocal_with_corr_scale<S: Scalar, const N: usize>(
    kind: Semilocal,
    variables: [Jet<S, N>; 5],
    relativistic: bool,
    corr_scale: f64,
) -> Jet<S, N> {
    let [up, dn, suu, sud, sdd] = variables;
    let beta = 0.06672455060314922;
    let gamma = (1. - 2f64.ln()) / (PI * PI);
    let mut f = Jet::c(0.);
    for (rho, sigma) in [(up * 2., suu * 4.), (dn * 2., sdd * 4.)] {
        if rho.re() <= 2e-12 {
            continue;
        }
        let mut fx = -0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.);
        if matches!(
            kind,
            Semilocal::Pbe
                | Semilocal::RegPbe
                | Semilocal::Pbesol
                | Semilocal::Pbe0
                | Semilocal::Pbe0Dh
        ) {
            let kf = (3. * PI * PI * rho).pow(1. / 3.);
            let s2 = sigma / (4. * kf * kf * rho * rho);
            let mu = if kind == Semilocal::Pbesol {
                10. / 81.
            } else {
                beta * PI * PI / 3.
            };
            fx = fx * (1. + 0.804 - 0.804 / (1. + mu * s2 / 0.804));
            if kind == Semilocal::Pbe0 {
                fx = (1. - super::PBE0_EXACT_FRACTION) * fx;
            } else if kind == Semilocal::Pbe0Dh {
                fx = (1. - super::PBE0_DH_EXACT_FRACTION) * fx;
            }
        } else if kind == Semilocal::Rpbe {
            let kf = (3. * PI * PI * rho).pow(1. / 3.);
            let s2 = sigma / (4. * kf * kf * rho * rho);
            let mu = beta * PI * PI / 3.;
            fx = fx * (1. - 0.804 * (-mu * s2 / 0.804).expm1());
        } else if kind == Semilocal::B3lyp {
            fx = 0.80 * fx + 0.72 * b88_correction(rho, sigma);
        } else if kind == Semilocal::B2plyp {
            fx = (1. - super::B2PLYP_EXACT_FRACTION) * (fx + b88_correction(rho, sigma));
        }
        if relativistic {
            fx = fx * relativistic_exchange_factor(rho);
        }
        f = f + 0.5 * fx;
    }
    let rho = up + dn;
    if rho.re() > 1e-12 {
        let eps2 = 1e-4;
        // `z` with its spin-scaling arguments `1 +- z`. float32 cannot carry `1 - z` as a
        // difference near full polarization (its minority slope there was 6e-4 Ha off
        // float64's), so `spin_split` forms both from the densities.
        let gap = <f64 as Scalar>::POLARIZATION_GAP;
        let [z, opz, omz] = if kind == Semilocal::RegPbe {
            let z = (up - dn) / rho;
            [z, 1. + z, 1. - z]
        } else if S::POLARIZATION_GAP > gap {
            spin_split(up, dn, rho)
        } else {
            let z = (1. - S::POLARIZATION_GAP) * ((up - dn) / rho);
            [z, 1. + z, 1. - z]
        };
        let fz = if kind == Semilocal::RegPbe {
            let p = (opz * opz + eps2).pow(2. / 3.);
            let m = (omz * omz + eps2).pow(2. / 3.);
            (p + m - 2.) / (2f64.powf(4. / 3.) - 2.)
        } else {
            (opz.pow(4. / 3.) + omz.pow(4. / 3.) - 2.) / (2f64.powf(4. / 3.) - 2.)
        };
        let rs = (3. / (4. * PI) / rho).pow(1. / 3.);
        if kind == Semilocal::B3lyp {
            let para = vwn_channel(rs, 0.0310907, -0.409286, 13.0720, 42.7198);
            let ferro = vwn_channel(rs, 0.01554535, -0.743294, 20.1231, 101.578);
            let vwn3 = para + fz * (ferro - para);
            f = f + 0.19 * rho * vwn3 + 0.81 * lyp(up, dn, suu, sud, sdd);
        } else if kind == Semilocal::B2plyp {
            f = f + (1. - super::B2PLYP_MP2_FRACTION) * lyp(up, dn, suu, sud, sdd);
        } else {
            let ec = if kind == Semilocal::Lda {
                let para = pz(rs, false);
                para + fz * (pz(rs, true) - para)
            } else {
                let para = pw(rs, [0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294]);
                let ferro = pw(rs, [0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517]);
                let stiffness = -pw(rs, [0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671]);
                para + stiffness * fz * (1. - z.pow(4.)) / 1.709921
                    + (ferro - para) * fz * z.pow(4.)
            };
            let mut correlation = ec;
            if matches!(
                kind,
                Semilocal::Pbe
                    | Semilocal::RegPbe
                    | Semilocal::Rpbe
                    | Semilocal::Pbesol
                    | Semilocal::Pbe0
                    | Semilocal::Pbe0Dh
            ) {
                let phi = if kind == Semilocal::RegPbe {
                    let p = (opz * opz + eps2).pow(1. / 3.);
                    let m = (omz * omz + eps2).pow(1. / 3.);
                    0.5 * (p + m)
                } else {
                    0.5 * (opz.pow(2. / 3.) + omz.pow(2. / 3.))
                };
                let kf = (3. * PI * PI * rho).pow(1. / 3.);
                let t2 = (suu + 2. * sud + sdd) / (4. * phi * phi * (4. / PI * kf) * rho * rho);
                let beta_c = if kind == Semilocal::Pbesol {
                    0.046
                } else {
                    beta
                };
                let ratio = beta_c / gamma;
                let a = ratio / (-ec / (gamma * phi.pow(3.))).expm1();
                let at = a * t2;
                correlation = correlation
                    + gamma * phi.pow(3.) * (ratio * t2 * (1. + at) / (1. + at + at * at)).ln1p();
            }
            let c_weight = if kind == Semilocal::Pbe0Dh {
                (1. - super::PBE0_DH_MP2_FRACTION) * corr_scale
            } else {
                corr_scale
            };
            f = f + c_weight * rho * correlation;
        }
    }
    f
}
/// The powers of the total density the variables of a point are seeded with in float32
/// ([`tangent_seeds`]): `(up, down, uu, ud, dd)` for the semilocal Hessians and their curves, and
/// r2SCAN's `(.., tau_up, tau_down)` for its second and third partials (the third, one level
/// deeper, needs the larger contraction seed). Scanned against float64 over total densities
/// 1e-12 to 10, polarizations 0 to 1 and reduced gradients 0 to 1000 (every second partial of
/// PBE, B3LYP and HSE06, every second and third of r2SCAN): no partial within the float32 range
/// comes out nonfinite, and none further from float64 than with unit seeds by more than 1e-6 of
/// the largest entry of its rows. The seeds are the cheap tier: a point they leave nonfinite (a
/// steeper gradient) takes the [`Wide`] evaluation of `impl GridReal for f32`, seven to nine
/// times the cost of float32, which unit seeds alone would send a quarter to a third of the
/// sweep to.
const GGA_SEED_POWERS: [f64; 5] = [0.25, 0.25, 4. / 3., 4. / 3., 4. / 3.];
const META_SEED_POWERS: [f64; 7] = [1., 1., 2., 2., 2., 1., 1.];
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
    point_hessian_as(kind, values, relativistic)
}
/// [`point_hessian`] in the arithmetic of `T`: the value, the five partials and the second
/// partials are formed from `T` variables through the one expression of each functional, and are
/// returned as `T`.
pub fn point_hessian_as<T: Scalar>(
    kind: Semilocal,
    values: [T; 5],
    relativistic: bool,
) -> Result<(T, [T; 5], [[T; 5]; 5])> {
    check_semilocal(values.map(Scalar::re))?;
    if kind == Semilocal::Hf {
        return Ok((
            T::constant(0.),
            [T::constant(0.); 5],
            [[T::constant(0.); 5]; 5],
        ));
    }
    let seeds = tangent_seeds::<T, 5>(values[0].re() + values[1].re(), GGA_SEED_POWERS);
    let variables =
        std::array::from_fn(|i| Jet::seeded(Jet::<T>::seeded(values[i], i, seeds[i]), i, seeds[i]));
    let f = match kind {
        Semilocal::Lda
        | Semilocal::Pbe
        | Semilocal::RegPbe
        | Semilocal::Rpbe
        | Semilocal::Pbesol
        | Semilocal::Pbe0
        | Semilocal::B3lyp
        | Semilocal::B2plyp
        | Semilocal::Pbe0Dh => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid_eval(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
            Quadrature::Direct,
        )?,
        Semilocal::Hse06Dh => hybrid_eval_scaled(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_DH_EXACT_FRACTION,
            1. - super::HSE06_DH_MP2_FRACTION,
            Quadrature::Direct,
        )?,
        Semilocal::R2scan | Semilocal::Hf => {
            return Err(invalid("the XC kernel is defined for lda, pbe and hse06"))
        }
    };
    let first: [T; 5] = std::array::from_fn(|i| unseed(f.d[i].v, seeds[i]));
    let mut second = [[T::constant(0.); 5]; 5];
    for (i, row) in second.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            // The two mixed orders differ only by round-off; their mean is symmetric exactly.
            let mean = T::constant(0.5) * (f.d[i].d[j] + f.d[j].d[i]);
            *value = unseed_partial(mean, &[seeds[i], seeds[j]]);
        }
    }
    if !f.v.v.re().is_finite()
        || first.iter().any(|v| !v.re().is_finite())
        || second.iter().flatten().any(|v| !v.re().is_finite())
    {
        return Err(invalid("nonfinite XC kernel evaluation"));
    }
    Ok((f.v.v, first, second))
}
/// The value of the energy per volume and its five partials (LDA, PBE or the HSE06 semilocal
/// part) along the curve `values(t)` (each variable a [`Taylor2`]), from the same expression as
/// [`partials_relativistic`] with the same floors and branches (the branch the value at `t = 0`
/// takes). The `t` and `t^2` coefficients of the partials are the kernel and half the third
/// derivative contracted with the curve.
pub(crate) fn curve_function<T: Scalar>(
    kind: Semilocal,
    values: [Taylor2<T>; 5],
    relativistic: bool,
) -> Result<(Taylor2<T>, [Taylor2<T>; 5])> {
    check_semilocal(values.map(|v| v.c[0].re()))?;
    if kind == Semilocal::Hf {
        let z = Taylor2::<T>::constant(0.);
        return Ok((z, [z; 5]));
    }
    let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
    let f = match kind {
        Semilocal::Lda
        | Semilocal::Pbe
        | Semilocal::RegPbe
        | Semilocal::Rpbe
        | Semilocal::Pbesol
        | Semilocal::Pbe0
        | Semilocal::B3lyp
        | Semilocal::B2plyp
        | Semilocal::Pbe0Dh => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid_eval(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
            Quadrature::Series(3),
        )?,
        Semilocal::Hse06Dh => hybrid_eval_scaled(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_DH_EXACT_FRACTION,
            1. - super::HSE06_DH_MP2_FRACTION,
            Quadrature::Series(3),
        )?,
        Semilocal::R2scan | Semilocal::Hf => {
            return Err(invalid(
                "the third-order XC kernel is defined for lda, pbe and hse06",
            ))
        }
    };
    if f.d
        .iter()
        .take(5)
        .flat_map(|d| d.c)
        .any(|v| !v.re().is_finite())
    {
        return Err(invalid("nonfinite third-order XC evaluation"));
    }
    Ok((f.v, std::array::from_fn(|i| f.d[i])))
}
/// The point function, its five partials and their 5 x 5 symmetric matrix of second partials
/// along the curve `values(t)` (each variable a [`Taylor2`]): [`point_hessian`] forward over
/// forward on a curve, so the `t` coefficient of a second partial is the third derivative along
/// the curve and the `t^2` coefficient carries the fourth.
pub(crate) fn curve_hessian<T: Scalar>(
    kind: Semilocal,
    values: [Taylor2<T>; 5],
    relativistic: bool,
) -> Result<(Taylor2<T>, [Taylor2<T>; 5], [[Taylor2<T>; 5]; 5])> {
    check_semilocal(values.map(|v| v.c[0].re()))?;
    if kind == Semilocal::Hf {
        let z = Taylor2::<T>::constant(0.);
        return Ok((z, [z; 5], [[z; 5]; 5]));
    }
    let seeds = tangent_seeds::<T, 5>(values[0].c[0].re() + values[1].c[0].re(), GGA_SEED_POWERS);
    let variables = std::array::from_fn(|i| {
        Jet::<_, 7>::seeded(Jet::<_, 7>::seeded(values[i], i, seeds[i]), i, seeds[i])
    });
    let f = match kind {
        Semilocal::Lda
        | Semilocal::Pbe
        | Semilocal::RegPbe
        | Semilocal::Rpbe
        | Semilocal::Pbesol
        | Semilocal::Pbe0
        | Semilocal::B3lyp
        | Semilocal::B2plyp
        | Semilocal::Pbe0Dh => semilocal(kind, variables, relativistic),
        Semilocal::Hse06 => hybrid_eval(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_EXACT_FRACTION,
            Quadrature::Series(4),
        )?,
        Semilocal::Hse06Dh => hybrid_eval_scaled(
            variables,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_DH_EXACT_FRACTION,
            1. - super::HSE06_DH_MP2_FRACTION,
            Quadrature::Series(4),
        )?,
        Semilocal::R2scan | Semilocal::Hf => {
            return Err(invalid("the XC kernel is defined for lda, pbe and hse06"))
        }
    };
    let half = Taylor2::<T>::constant(0.5);
    let first: [Taylor2<T>; 5] = std::array::from_fn(|i| unseed(f.d[i].v, seeds[i]));
    let second: [[Taylor2<T>; 5]; 5] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mean = (f.d[i].d[j] + f.d[j].d[i]) * half;
            Taylor2::new(mean.c.map(|c| unseed_partial(c, &[seeds[i], seeds[j]])))
        })
    });
    if first
        .iter()
        .chain(second.iter().flatten())
        .chain([&f.v.v])
        .any(|v| v.c.iter().any(|c| !c.re().is_finite()))
    {
        return Err(invalid("nonfinite XC curve Hessian"));
    }
    Ok((f.v.v, first, second))
}
/// Unpolarized LDA split into its parts at total density `rho` (floored at 1e-30):
/// `(e_x, v_x, e_c, v_c)`, the Slater exchange and Perdew-Zunger correlation energies per
/// electron and potentials (Hartree). The same `pz` as the grid kernels, differentiated once.
pub fn lda_terms(rho: f64) -> (f64, f64, f64, f64) {
    lda_terms_in(rho.max(1e-30))
}
/// [`lda_terms`] in the arithmetic of `S` (float64 or float32).
pub fn lda_terms_in<S: Scalar>(rho: S) -> (S, S, S, S) {
    let rho = if rho.re() < 1e-30 {
        S::constant(1e-30)
    } else {
        rho
    };
    let density = Jet::<S, 1>::variable(rho, 0);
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
    point_partials_as(kind, values, relativistic)
}
/// [`point_partials`] in the arithmetic of `S`: the point's energy and seven partials are formed
/// from `S` variables through the one expression of each functional (`Jet<S>`; the polarization
/// gap, the gradient floor and the contraction rounding of [`Scalar`] are those of `S`), and are
/// returned as `S`. A variable that is not finite, or a result that is not finite, is an error by
/// name. The `f64` views of `re()` only decide validity and branches.
pub(crate) fn point_partials_as<S: Scalar>(
    kind: Semilocal,
    values: [S; 7],
    relativistic: bool,
) -> Result<(S, [S; 7])> {
    let plain = values.map(Scalar::re);
    if plain.iter().any(|v| !v.is_finite()) {
        return Err(invalid("point XC variables must be finite"));
    }
    let finite = |value: S, partials: &[S; 7]| {
        value.re().is_finite() && partials.iter().all(|d| d.re().is_finite())
    };
    match kind {
        Semilocal::Hf => Ok((S::constant(0.), [S::constant(0.); 7])),
        Semilocal::Lda
        | Semilocal::Pbe
        | Semilocal::RegPbe
        | Semilocal::Rpbe
        | Semilocal::Pbesol
        | Semilocal::Pbe0
        | Semilocal::B3lyp
        | Semilocal::B2plyp
        | Semilocal::Pbe0Dh => {
            let kind = collinear(kind)?;
            check_semilocal(std::array::from_fn(|i| plain[i]))?;
            // The five variables of a density-only or gradient functional: no tangent for the
            // two kinetic densities it never reads.
            let variables: [Jet<S, 5>; 5] = std::array::from_fn(|i| Jet::variable(values[i], i));
            let f = semilocal(kind, variables, relativistic);
            let partials = std::array::from_fn(|i| if i < 5 { f.d[i] } else { S::constant(0.) });
            if !finite(f.v, &partials) {
                return Err(invalid("nonfinite XC evaluation"));
            }
            Ok((f.v, partials))
        }
        Semilocal::Hse06 => hse_partials(values, relativistic),
        Semilocal::Hse06Dh => hybrid_partials(
            values,
            relativistic,
            super::HSE06_OMEGA,
            super::HSE06_DH_EXACT_FRACTION,
            1. - super::HSE06_DH_MP2_FRACTION,
        ),
        Semilocal::R2scan => {
            if [0, 1, 2, 4, 5, 6].iter().any(|&i| plain[i] < 0.) {
                return Err(invalid("point XC requires finite physical densities, diagonal contractions and kinetic densities"));
            }
            let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
            let f = meta(variables, relativistic)?;
            if !finite(f.v, &f.d) {
                return Err(invalid("nonfinite meta-GGA evaluation"));
            }
            Ok((f.v, f.d))
        }
    }
}
/// The relative rounding allowed in a total density-gradient contraction, in units of `suu + sdd`:
/// 16 epsilons of the arithmetic ([`Scalar::ROUNDING`]; about 3.6e-15 in float64), against a
/// measured 0.3 epsilon (the H2 midpoint of a spin-flip trial density).
const CONTRACTION_EPSILONS: f64 = 16.;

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
        // `CONTRACTION_EPSILONS * ROUNDING * (suu + sdd)` (`2 |sud| <= suu + sdd`), so a negative within
        // that bound is zero; the value is shifted, the derivatives are kept. Beyond it the
        // inputs are not a gradient field and the call raises. A nonnegative contraction does
        // not reach this branch, so its result is unchanged.
        if sigma.re() < -CONTRACTION_EPSILONS * S::ROUNDING * (suu.re() + sdd.re()) {
            return Err(invalid(
                "total density-gradient contraction must be nonnegative",
            ));
        }
        sigma = sigma - sigma.re();
    }
    Ok(f + r2_correlation(total, spin_split(up, dn, total), sigma, tu + td))
}

/// The polarization `z = (1 - gap) (up - dn) / total` of a spin-polarized correlation with `1 + z`
/// and `1 - z`, its spin-scaling arguments. In float64 they are `1 +- z` at its gap of 1e-12. In
/// float32 that gap is the float64 one too, which `1 - z` cannot carry as a difference (`1 - 1e-12`
/// rounds to one; the arithmetic's own gap was 1.2e-7, and the minority slope of a fully polarized
/// point, `phi' ~ (1 - z)^(-1/3)`, came out 50 times smaller than float64's), so the two are formed
/// without the cancellation: `1 -+ z = (2 dn + gap (up - dn)) / total` and
/// `(2 up - gap (up - dn)) / total`, the same functions of the densities.
fn spin_split<S: Scalar, const N: usize>(
    up: Jet<S, N>,
    dn: Jet<S, N>,
    total: Jet<S, N>,
) -> [Jet<S, N>; 3] {
    const GAP: f64 = <f64 as Scalar>::POLARIZATION_GAP;
    if S::POLARIZATION_GAP > GAP {
        let d = up - dn;
        let z = (1. - GAP) * d / total;
        [z, (2. * up - GAP * d) / total, (2. * dn + GAP * d) / total]
    } else {
        let z = (1. - S::POLARIZATION_GAP) * (up - dn) / total;
        [z, 1. + z, 1. - z]
    }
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
    point_hessian_meta_as(values, relativistic)
}

/// [`point_hessian_meta_relativistic`] in the arithmetic of `S` (the point, the value and the
/// partials are numbers of `S`; the floors and the branches are those of `S`).
pub fn point_hessian_meta_as<S: Scalar>(
    values: [S; 7],
    relativistic: bool,
) -> Result<(S, [S; 7], [[S; 7]; 7])> {
    if values.iter().any(|v| !v.re().is_finite())
        || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i].re() < 0.)
    {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let seeds = tangent_seeds::<S, 7>(values[0].re() + values[1].re(), META_SEED_POWERS);
    let variables =
        std::array::from_fn(|i| Jet::seeded(Jet::<S>::seeded(values[i], i, seeds[i]), i, seeds[i]));
    let f = meta(variables, relativistic)?;
    let first: [S; 7] = std::array::from_fn(|i| unseed(f.d[i].v, seeds[i]));
    let half = S::constant(0.5);
    let mut second = [[S::constant(0.); 7]; 7];
    for (i, row) in second.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = unseed_partial(half * (f.d[i].d[j] + f.d[j].d[i]), &[seeds[i], seeds[j]]);
        }
    }
    if !f.v.v.re().is_finite()
        || first.iter().any(|v| !v.re().is_finite())
        || second.iter().flatten().any(|v| !v.re().is_finite())
    {
        return Err(invalid("nonfinite meta-GGA kernel evaluation"));
    }
    Ok((f.v.v, first, second))
}

/// Value, first, second, and third partials of a 7-variable meta-GGA point function.
pub type MetaThirdPartials<T = f64> = (T, [T; 7], [[T; 7]; 7], [[[T; 7]; 7]; 7]);

/// The r2SCAN value, partials, second partials and third partials at `values` (`T[i][j][k]`),
/// forward over forward over forward, with the floors and branches of [`point_hessian_meta`] (the
/// branch the value takes).
pub fn point_third_meta(values: [f64; 7]) -> Result<MetaThirdPartials> {
    point_third_meta_relativistic(values, false)
}

pub fn point_third_meta_relativistic(
    values: [f64; 7],
    relativistic: bool,
) -> Result<MetaThirdPartials> {
    point_third_meta_as(values, relativistic)
}

/// [`point_third_meta_relativistic`] in the arithmetic of `S`.
pub(crate) fn point_third_meta_as<S: Scalar>(
    values: [S; 7],
    relativistic: bool,
) -> Result<MetaThirdPartials<S>> {
    if values.iter().any(|v| !v.re().is_finite())
        || [0, 1, 2, 4, 5, 6].iter().any(|&i| values[i].re() < 0.)
    {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let seeds = tangent_seeds::<S, 7>(values[0].re() + values[1].re(), META_SEED_POWERS);
    let variables = std::array::from_fn(|i| {
        let inner = Jet::<S>::seeded(values[i], i, seeds[i]);
        Jet::<_, 7>::seeded(Jet::<_, 7>::seeded(inner, i, seeds[i]), i, seeds[i])
    });
    let f = meta(variables, relativistic)?;
    let half = S::constant(0.5);
    let sixth = S::constant(6.);
    let first: [S; 7] = std::array::from_fn(|i| unseed(f.d[i].v.v, seeds[i]));
    let second: [[S; 7]; 7] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            unseed_partial(
                half * (f.d[i].d[j].v + f.d[j].d[i].v),
                &[seeds[i], seeds[j]],
            )
        })
    });
    let third: [[[S; 7]; 7]; 7] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                let mean = (f.d[i].d[j].d[k]
                    + f.d[i].d[k].d[j]
                    + f.d[j].d[i].d[k]
                    + f.d[j].d[k].d[i]
                    + f.d[k].d[i].d[j]
                    + f.d[k].d[j].d[i])
                    / sixth;
                unseed_partial(mean, &[seeds[i], seeds[j], seeds[k]])
            })
        })
    });
    if !f.v.v.v.re().is_finite()
        || first
            .iter()
            .chain(second.iter().flatten())
            .chain(third.iter().flatten().flatten())
            .any(|v| !v.re().is_finite())
    {
        return Err(invalid("nonfinite third-order meta-GGA evaluation"));
    }
    Ok((f.v.v.v, first, second, third))
}

/// The seven partials of r2SCAN along the curve `values(t)` in `(up, down, uu, ud, dd, tau_up,
/// tau_down)` (each a [`Taylor2`]), from the same expression as [`point_partials`] with the same
/// floors and branches (the branch the value at `t = 0` takes): their `t` and `t^2` coefficients
/// are the meta-GGA kernel and half its third derivative contracted with the curve.
pub(crate) fn curve_partials_meta_relativistic<T: Scalar>(
    values: [Taylor2<T>; 7],
    relativistic: bool,
) -> Result<[Taylor2<T>; 7]> {
    let start = values.map(|v| v.c[0].re());
    if start.iter().any(|v| !v.is_finite()) || [0, 1, 2, 4, 5, 6].iter().any(|&i| start[i] < 0.) {
        return Err(invalid(
            "point XC requires finite physical densities, diagonal contractions and kinetic densities",
        ));
    }
    let f = meta(
        std::array::from_fn(|i| Jet::variable(values[i], i)),
        relativistic,
    )?;
    if f.d.iter().flat_map(|d| d.c).any(|v| !v.re().is_finite()) {
        return Err(invalid("nonfinite third-order meta-GGA evaluation"));
    }
    Ok(f.d)
}
/// [`curve_partials_meta_relativistic`] on plain coefficient arrays.
fn curve_meta_series<T: Scalar>(values: [[T; 3]; 7], relativistic: bool) -> Result<[[T; 3]; 7]> {
    Ok(curve_partials_meta_relativistic(values.map(Taylor2::new), relativistic)?.map(|v| v.c))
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
    let safe = if p.re() < S::GRADIENT_FLOOR {
        Jet::c(S::GRADIENT_FLOOR)
    } else {
        p
    };
    let gx = 1. - (-4.9479 / safe.pow(0.25)).exp();
    -0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.) * (h1 + fx * (1.174 - h1)) * gx
}
fn pw_slope<S: Scalar>(rs: Jet<S>, params: [f64; 6]) -> Jet<S> {
    let [a, a1, b1, b2, b3, b4] = params;
    let q = 2. * a * (b1 * rs.pow(0.5) + b2 * rs + b3 * rs.pow(1.5) + b4 * rs * rs);
    let dq = a * (b1 / rs.pow(0.5) + 2. * b2 + 3. * b3 * rs.pow(0.5) + 4. * b4 * rs);
    -2. * a * a1 * (1. / q).ln1p() + 2. * a * (1. + a1 * rs) * dq / (q * q + q)
}
fn polarized_pw<S: Scalar>(rs: Jet<S>, [z, plus, minus]: [Jet<S>; 3], derivative: bool) -> Jet<S> {
    let fz = (plus.pow(4. / 3.) + minus.pow(4. / 3.) - 2.) / (2f64.powf(4. / 3.) - 2.);
    let evaluate: fn(Jet<S>, [f64; 6]) -> Jet<S> = if derivative {
        pw_slope::<S>
    } else {
        pw::<S, 7>
    };
    let para = evaluate(rs, [0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294]);
    let ferro = evaluate(rs, [0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517]);
    let stiffness = -evaluate(rs, [0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671]);
    para + stiffness * fz * (1. - z.pow(4.)) / 1.709921 + (ferro - para) * fz * z.pow(4.)
}
fn r2_correlation<S: Scalar>(
    rho: Jet<S>,
    split: [Jet<S>; 3],
    sigma: Jet<S>,
    tau: Jet<S>,
) -> Jet<S> {
    let [z, plus, minus] = split;
    let gamma = (1. - 2f64.ln()) / (PI * PI);
    let kf2 = (3. * PI * PI * rho).pow(2. / 3.);
    let p = sigma / (4. * kf2 * rho * rho);
    let tw = sigma / (8. * rho);
    let ds = 0.5 * (plus.pow(5. / 3.) + minus.pow(5. / 3.));
    let dx = 0.5 * (plus.pow(4. / 3.) + minus.pow(4. / 3.));
    let phi = 0.5 * (plus.pow(2. / 3.) + minus.pow(2. / 3.));
    let phi3 = phi.pow(3.);
    let alpha = alpha_floor((tau - tw) / (0.3 * kf2 * rho * ds + 0.001 * tw));
    let damping = (-p * p / 0.361f64.powi(4)).exp();
    let rs = (3. / (4. * PI * rho)).pow(1. / 3.);
    let e1 = polarized_pw(rs, split, false);
    let de1 = polarized_pw(rs, split, true);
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
pub fn derivative<T: GridReal>(
    grid: &SpatialGrid,
    field: &[T],
    axis: usize,
    out: &mut [T],
) -> Result<()> {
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
                T::constant(*c) * (field[base + ahead * stride] - field[base + back * stride])
            })
            .sum::<T>()
            / T::constant(grid.step[(axis, axis)]);
    }
    Ok(())
}
pub struct Xc<T = f64> {
    pub energy: T,
    pub potentials: Buffer<T>,
    pub tau_potentials: Option<Buffer<T>>,
    /// Flux `dE/d(grad rho_s)` of each spin (`[spin][axis][point]`), returned
    /// only when the caller supplied the density gradient itself: the caller
    /// then contracts it with the gradient's own dependence on its density
    /// matrix, and `potentials` leaves out the divergence of the flux.
    pub gradient_potentials: Option<Buffer<T>>,
}
/// [`curve_function`] on plain coefficient arrays.
fn curve_series<T: Scalar>(
    kind: Semilocal,
    values: [[T; 3]; 5],
    relativistic: bool,
) -> Result<([T; 3], [[T; 3]; 5])> {
    let (f, p) = curve_function(kind, values.map(Taylor2::new), relativistic)?;
    Ok((f.c, p.map(|v| v.c)))
}
/// [`curve_hessian`] on plain coefficient arrays.
#[allow(clippy::type_complexity)]
fn curve_hessian_series<T: Scalar>(
    kind: Semilocal,
    values: [[T; 3]; 5],
    relativistic: bool,
) -> Result<([T; 3], [[T; 3]; 5], [[[T; 3]; 5]; 5])> {
    let (f, p, h) = curve_hessian(kind, values.map(Taylor2::new), relativistic)?;
    Ok((f.c, p.map(|v| v.c), h.map(|row| row.map(|v| v.c))))
}
impl GridReal for f64 {
    const WEIGHT_CUTOFF: Self = grid_xc::WEIGHT_CUTOFF;
    const SUM_CHUNK: usize = 1;
    const SERIES_BELOW: Self = super::noncollinear_gga::SERIES_BELOW;
    const FLOOR: Self = super::noncollinear_gga::FLOOR;
    const NOISE_BELOW: Self = super::noncollinear_gga::NOISE_BELOW;
    const ORIGIN: Self = super::noncollinear_gga::ORIGIN;
    const DENSITY_NOISE: Self = crate::frame_clamp::DENSITY_NOISE;
    const KINETIC_NOISE: Self = crate::frame_clamp::KINETIC_NOISE;
    const META_SERIES: Self = super::noncollinear_meta::SERIES_META;
    const META_GRADIENT_NOISE: Self = super::noncollinear_meta::GRADIENT_NOISE;
    const META_FLOOR: Self = super::noncollinear_meta::FLOOR;
    const META_SHIFT: Self = super::noncollinear_meta::SHIFT;
    const META_UNPOLARIZED: Self = super::noncollinear_meta::UNPOLARIZED;
    const META_STEP: Self = 1e-4;
    fn point_hessian_meta(
        values: [f64; 7],
        relativistic: bool,
    ) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
        point_hessian_meta_as(values, relativistic)
    }
    fn noncollinear_point(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<f64>,
    ) -> Result<super::noncollinear_gga::Partials<f64>> {
        super::noncollinear_gga::evaluate(point, fields)
    }
    fn noncollinear_record(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<f64>,
    ) -> Result<Vec<f64>> {
        super::noncollinear_gga::record(point, fields)
    }
    fn noncollinear_slope(
        point: &super::noncollinear_gga::Semilocal,
        tape: &[f64],
        fields: &super::noncollinear_gga::Fields<f64>,
        change: &super::noncollinear_gga::Fields<f64>,
    ) -> Result<super::noncollinear_gga::Partials<f64>> {
        Ok(super::noncollinear_gga::directional_replayed(point, tape, fields, change)?.1)
    }
    fn noncollinear_second(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<f64>,
        change: &super::noncollinear_gga::Fields<f64>,
    ) -> Result<super::noncollinear_gga::Partials<f64>> {
        super::noncollinear_gga::second_change(point, fields, change)
    }
    fn point_third_meta(values: [f64; 7], relativistic: bool) -> Result<MetaThirdPartials<f64>> {
        point_third_meta_as(values, relativistic)
    }
    fn point_hessian(
        kind: Semilocal,
        values: [f64; 5],
        relativistic: bool,
    ) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
        point_hessian_as(kind, values, relativistic)
    }
    fn point_curve(
        kind: Semilocal,
        values: [[f64; 3]; 5],
        relativistic: bool,
    ) -> Result<([f64; 3], [[f64; 3]; 5])> {
        curve_series(kind, values, relativistic)
    }
    fn point_curve_hessian(
        kind: Semilocal,
        values: [[f64; 3]; 5],
        relativistic: bool,
    ) -> Result<([f64; 3], [[f64; 3]; 5], [[[f64; 3]; 5]; 5])> {
        curve_hessian_series(kind, values, relativistic)
    }
    fn point_curve_meta(values: [[f64; 3]; 7], relativistic: bool) -> Result<[[f64; 3]; 7]> {
        curve_meta_series(values, relativistic)
    }
    fn hole_kink(n: f64) -> Option<[f64; 3]> {
        hole_kink_gradient_as(n)
    }
    fn point(kind: Semilocal, values: [f64; 7], relativistic: bool) -> Result<(f64, [f64; 7])> {
        point_partials_as(kind, values, relativistic)
    }
    fn nonlocal(
        ctx: &Context,
        grid: &SpatialGrid,
        total: &[f64],
        sigma: &[f64],
        b: f64,
    ) -> Result<super::nonlocal::TermsOf<f64>> {
        super::nonlocal::evaluate(
            ctx,
            grid,
            total,
            sigma,
            super::nonlocal::Options {
                b,
                ..Default::default()
            },
        )
    }
}
/// A value or a first partial of a [`Wide`] evaluation in float32: one past the float32 range has
/// no float32 value, and refuses.
fn narrow_value(x: Wide) -> Result<f32> {
    x.value()
        .ok_or_else(|| invalid("an XC value or potential beyond the float32 range"))
}
fn narrow_values<const N: usize>(x: [Wide; N]) -> Result<[f32; N]> {
    let mut out = [0f32; N];
    for (o, v) in out.iter_mut().zip(x) {
        *o = narrow_value(v)?;
    }
    Ok(out)
}
/// A value or a partial along a curve: its value at the curve's start is a value
/// ([`narrow_value`]), its `t` and `t^2` coefficients kernels ([`Wide::partial`]).
fn narrow_series(x: [Wide; 3]) -> Result<[f32; 3]> {
    Ok([narrow_value(x[0])?, x[1].partial(), x[2].partial()])
}
fn narrow_all<A: Copy, B: Copy + Default, const N: usize>(
    x: [A; N],
    narrow: impl Fn(A) -> Result<B>,
) -> Result<[B; N]> {
    let mut out = [B::default(); N];
    for (o, v) in out.iter_mut().zip(x) {
        *o = narrow(v)?;
    }
    Ok(out)
}
impl GridReal for f32 {
    const WEIGHT_CUTOFF: Self = 1e-10;
    const SUM_CHUNK: usize = 256;
    // The float32 thresholds of the noncollinear reduction, scanned against float64 over
    // `mu / n` from 1e-7 to 1e-1 and `omega~` from 1e-6 to 1e-1 (`noncollinear_point_f32.rs`):
    // the branches that divide twice by `mu` or `omega` carry `eps / floor^2` of noise, against
    // the series' `floor^2`, which puts the floor near the cube root of the rounding (1e-2, where
    // float64's 2e-8 is its square root); the Gauss rule is taken up to a wide ratio and the
    // branch-separation band is wide because float32 branches agree only to its rounding. The
    // frame band is a hundred roundings.
    const SERIES_BELOW: Self = 0.3;
    const FLOOR: Self = 1e-2;
    const NOISE_BELOW: Self = 5e-2;
    const ORIGIN: Self = 1.5e-2;
    const DENSITY_NOISE: Self = 1e-5;
    const KINETIC_NOISE: Self = 1e-5;
    // The float32 thresholds of the noncollinear meta-GGA, set from the same reasoning as the
    // gradient layer's: the quotients carry `eps / ratio` of rounding, so the quotient of branch
    // values is taken down to a hundred roundings' ratio; the gradients are round-off below a
    // thousand roundings of `n^(4/3)` (a hundred, 1e-5, kept the corner quotient of the
    // magnetization's gradient at the bond midpoint of the spinor r2SCAN H2+ cation, where
    // `sqrt(g + C) = 1.5e-6` is 4e-6 of `n^(4/3)`: its transverse `(grad m_x, grad m_x)` entry came
    // out -3.5e-2 against float64's -1.78e-2, and the spin-flip root 1.3e-4 Ha off); the
    // kernel's shifted mean sits two decades above its floor; the floor is 1e-4 of the scale
    // (1e-6 gave 12 of 60 points above a hundredth of the largest kernel entry, 1e-4 gave 6,
    // and the worst entry above 1e-2 is the `tau`-`T` coupling, 1.2 mu in float64, which the
    // shifted mean averages to zero where `|T|` is below the floor); every spin quantity below
    // ten roundings is zero; the central difference steps by a twentieth
    // (5e-2 gave the smaller distance from float64 than 1e-2). `noncollinear_meta_f32.rs`
    // measures each against float64: the kernel holds to 5e-2 of its largest entry, and the second
    // change at a magnetized point, the central difference of that kernel, stays far from float64
    // (printed there; `SpinorMetaKernel`, its only consumer, takes the kernel and the second
    // change at the reference's precision, float32 included).
    const META_SERIES: Self = 1e-2;
    const META_GRADIENT_NOISE: Self = 1e-4;
    const META_FLOOR: Self = 1e-4;
    const META_SHIFT: Self = 2e-2;
    const META_UNPOLARIZED: Self = 1e-6;
    const META_STEP: Self = 5e-2;
    // Each point function evaluates in float32, and where that is not finite (an intermediate
    // passed the float32 range), in [`Wide`], rounded back by [`narrow_value`] and
    // [`narrow_series`] (a value, a potential) or [`Wide::partial`] (a kernel).
    fn point_hessian_meta(
        values: [f32; 7],
        relativistic: bool,
    ) -> Result<(f32, [f32; 7], [[f32; 7]; 7])> {
        point_hessian_meta_as(values, relativistic).or_else(|_| {
            let (f, p, h) = point_hessian_meta_as(values.map(Wide::of), relativistic)?;
            Ok((
                narrow_value(f)?,
                narrow_values(p)?,
                h.map(|r| r.map(Wide::partial)),
            ))
        })
    }
    fn noncollinear_point(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<f32>,
    ) -> Result<super::noncollinear_gga::Partials<f32>> {
        super::noncollinear_gga::evaluate(point, fields)
    }
    fn noncollinear_record(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<f32>,
    ) -> Result<Vec<f32>> {
        super::noncollinear_gga::record(point, fields)
    }
    fn noncollinear_slope(
        point: &super::noncollinear_gga::Semilocal,
        tape: &[f32],
        fields: &super::noncollinear_gga::Fields<f32>,
        change: &super::noncollinear_gga::Fields<f32>,
    ) -> Result<super::noncollinear_gga::Partials<f32>> {
        Ok(super::noncollinear_gga::directional_replayed(point, tape, fields, change)?.1)
    }
    fn noncollinear_second(
        point: &super::noncollinear_gga::Semilocal,
        fields: &super::noncollinear_gga::Fields<f32>,
        change: &super::noncollinear_gga::Fields<f32>,
    ) -> Result<super::noncollinear_gga::Partials<f32>> {
        super::noncollinear_gga::second_change(point, fields, change)
    }
    fn point_third_meta(values: [f32; 7], relativistic: bool) -> Result<MetaThirdPartials<f32>> {
        point_third_meta_as(values, relativistic).or_else(|_| {
            let (f, p, h, t) = point_third_meta_as(values.map(Wide::of), relativistic)?;
            Ok((
                narrow_value(f)?,
                narrow_values(p)?,
                h.map(|r| r.map(Wide::partial)),
                t.map(|h| h.map(|r| r.map(Wide::partial))),
            ))
        })
    }
    fn point_hessian(
        kind: Semilocal,
        values: [f32; 5],
        relativistic: bool,
    ) -> Result<(f32, [f32; 5], [[f32; 5]; 5])> {
        point_hessian_as(kind, values, relativistic).or_else(|_| {
            let (f, p, h) = point_hessian_as(kind, values.map(Wide::of), relativistic)?;
            Ok((
                narrow_value(f)?,
                narrow_values(p)?,
                h.map(|r| r.map(Wide::partial)),
            ))
        })
    }
    fn point_curve(
        kind: Semilocal,
        values: [[f32; 3]; 5],
        relativistic: bool,
    ) -> Result<([f32; 3], [[f32; 3]; 5])> {
        curve_series(kind, values, relativistic).or_else(|_| {
            let (f, p) = curve_series(kind, values.map(|c| c.map(Wide::of)), relativistic)?;
            Ok((narrow_series(f)?, narrow_all(p, narrow_series)?))
        })
    }
    fn point_curve_hessian(
        kind: Semilocal,
        values: [[f32; 3]; 5],
        relativistic: bool,
    ) -> Result<([f32; 3], [[f32; 3]; 5], [[[f32; 3]; 5]; 5])> {
        curve_hessian_series(kind, values, relativistic).or_else(|_| {
            let wide = values.map(|c| c.map(Wide::of));
            let (f, p, h) = curve_hessian_series(kind, wide, relativistic)?;
            Ok((
                narrow_series(f)?,
                narrow_all(p, narrow_series)?,
                h.map(|r| r.map(|c| c.map(Wide::partial))),
            ))
        })
    }
    fn point_curve_meta(values: [[f32; 3]; 7], relativistic: bool) -> Result<[[f32; 3]; 7]> {
        curve_meta_series(values, relativistic).or_else(|_| {
            let p = curve_meta_series(values.map(|c| c.map(Wide::of)), relativistic)?;
            narrow_all(p, narrow_series)
        })
    }
    fn hole_kink(n: f32) -> Option<[f32; 3]> {
        hole_kink_gradient_as(n)
    }
    fn point(kind: Semilocal, values: [f32; 7], relativistic: bool) -> Result<(f32, [f32; 7])> {
        point_partials_as(kind, values, relativistic).or_else(|_| {
            let (f, p) = point_partials_as(kind, values.map(Wide::of), relativistic)?;
            Ok((narrow_value(f)?, narrow_values(p)?))
        })
    }
    /// The rVV10 kernel in float32: the local functions, the transforms, the kernel table and the
    /// convolution all run in `f32` ([`super::nonlocal::evaluate`] over the scalar).
    fn nonlocal(
        ctx: &Context,
        grid: &SpatialGrid,
        total: &[f32],
        sigma: &[f32],
        b: f64,
    ) -> Result<super::nonlocal::TermsOf<f32>> {
        super::nonlocal::evaluate(
            ctx,
            grid,
            total,
            sigma,
            super::nonlocal::Options {
                b,
                ..Default::default()
            },
        )
    }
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
    evaluate_fields_in(ctx, grid, densities, kinetic, gradient, name, relativistic)
}
/// [`evaluate_fields_relativistic`] on grid fields of the real type `T`: the stencil
/// derivatives, the point energies and partials, the flux and its divergence, the potentials and
/// the energy sum are all formed and held in `T`.
pub fn evaluate_fields_in<T: GridReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    densities: &[T],
    kinetic: Option<&[T]>,
    gradient: Option<&[T]>,
    name: &str,
    relativistic: bool,
) -> Result<Xc<T>> {
    let definition = crate::functional(name)?;
    let kind = definition.semilocal;
    let nonlocal_b = definition.nonlocal_b;
    let n = grid.index.points();
    if densities.len() != product(&[2, n])?
        || kinetic.is_some_and(|t| {
            t.len() != densities.len()
                || t.iter().any(|v| !v.is_finite_value() || *v < T::default())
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
        if field.len() != product(&[6, n])? || field.iter().any(|v| !v.is_finite_value()) {
            return Err(invalid("XC requires a finite density gradient per spin"));
        }
    }
    let mut potentials = ctx.allocate::<T>(2 * n)?;
    let mut tau_potentials = if kind.meta() {
        Some(ctx.allocate::<T>(2 * n)?)
    } else {
        None
    };
    let mut gradients = ctx.allocate::<T>(6 * n)?;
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
        let mut total = ctx.allocate::<T>(n)?;
        let mut sigma = ctx.allocate::<T>(n)?;
        for k in 0..n {
            total.as_mut_slice()[k] = densities[k] + densities[n + k];
            if total.as_slice()[k] > T::WEIGHT_CUTOFF {
                sigma.as_mut_slice()[k] = (0..3)
                    .map(|a| {
                        let both =
                            gradients.as_slice()[a * n + k] + gradients.as_slice()[(3 + a) * n + k];
                        both * both
                    })
                    .sum();
            }
        }
        Some(T::nonlocal(
            ctx,
            grid,
            total.as_slice(),
            sigma.as_slice(),
            b,
        )?)
    } else {
        None
    };
    let mut flux = ctx.allocate::<T>(6 * n)?;
    let mut product_flux = if gradient.is_some() {
        Some(ctx.allocate::<T>(6 * n)?)
    } else {
        None
    };
    let semilocal = gradient.unwrap_or(gradients.as_slice());
    let mut work = ctx.allocate::<T>(n)?;
    let mut energy = T::default();
    let two = T::constant(2.);
    // The energy and its partials at point `k` depend on that point alone, and they are the
    // costly part of the loop: they are formed on lanes, in tasks of `POINT_TASK` points, a window
    // of tasks at a time, and the points are then taken in order on this thread, which adds the
    // energy in point order and writes every field as the serial loop did.
    let at_point = |k: usize| -> Result<(T, [T; 7])> {
        if kind.meta() && densities[k] + densities[n + k] <= T::WEIGHT_CUTOFF {
            return Ok((T::default(), [T::default(); 7]));
        }
        let sigma = if densities[k] + densities[n + k] > T::WEIGHT_CUTOFF {
            grid_xc::contractions(semilocal, n, k)
        } else {
            [T::default(); 3]
        };
        T::point(
            kind,
            [
                densities[k],
                densities[n + k],
                sigma[0],
                sigma[1],
                sigma[2],
                kinetic.map(|v| v[k]).unwrap_or_default(),
                kinetic.map(|v| v[n + k]).unwrap_or_default(),
            ],
            relativistic,
        )
    };
    let tasks = n.div_ceil(POINT_TASK);
    let per_task = product(&[POINT_TASK, size_of::<(T, [T; 7])>()])?;
    let lanes = ctx
        .lanes(Level::Threads, tasks)
        .min(ctx.free_budget_bytes() / 2 / per_task)
        .max(1);
    let window = (4 * lanes)
        .min(tasks)
        .min(ctx.free_budget_bytes() / 2 / per_task)
        .max(1);
    let _window = ctx.reserve(product(&[window, per_task])?)?;
    for first in (0..tasks).step_by(window) {
        let count = window.min(tasks - first);
        let partials = ctx.map_tasks(Level::Threads, &mut vec![(); lanes], count, |_, t| {
            let begin = (first + t) * POINT_TASK;
            (begin..(begin + POINT_TASK).min(n))
                .map(&at_point)
                .collect::<Result<Vec<_>>>()
        })?;
        for (k, (f, mut df)) in (first * POINT_TASK..).zip(partials.into_iter().flatten()) {
            let weighted = densities[k] + densities[n + k] > T::WEIGHT_CUTOFF;
            if let Some(ref nonlocal) = nonlocal {
                df[0] += nonlocal.density.as_slice()[k];
                df[1] += nonlocal.density.as_slice()[k];
                // With a supplied gradient the semilocal flux is returned whole
                // and the nonlocal one, on the grid derivative, stays here.
                if product_flux.is_none() {
                    df[2] += nonlocal.sigma.as_slice()[k];
                    df[3] += two * nonlocal.sigma.as_slice()[k];
                    df[4] += nonlocal.sigma.as_slice()[k];
                } else if weighted {
                    let s = nonlocal.sigma.as_slice()[k];
                    for a in 0..3 {
                        let u = gradients.as_slice()[a * n + k];
                        let d = gradients.as_slice()[(3 + a) * n + k];
                        flux.as_mut_slice()[a * n + k] = two * s * u + two * s * d;
                        flux.as_mut_slice()[(3 + a) * n + k] = two * s * d + two * s * u;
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
        energy: energy * T::constant(grid.index.dv()) + nonlocal.map_or(T::default(), |v| v.energy),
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

    #[test]
    fn hse06_relativistic_exchange_matches_central_finite_difference() {
        let pt = [0.18, 0.09, 0.04, 0.015, 0.02, 0.0, 0.0];
        let (e0, grad) = point_partials(Semilocal::Hse06, pt, true).unwrap();
        let (e_nr, grad_nr) = point_partials(Semilocal::Hse06, pt, false).unwrap();
        assert!((e0 - e_nr).abs() > 1e-6);
        assert!((grad[0] - grad_nr[0]).abs() > 1e-6);
        let h = 1e-6;
        for i in 0..5 {
            let mut p = pt;
            let mut m = pt;
            p[i] += h;
            m[i] -= h;
            let (ep, _) = point_partials(Semilocal::Hse06, p, true).unwrap();
            let (em, _) = point_partials(Semilocal::Hse06, m, true).unwrap();
            let fd_g = (ep - em) / (2. * h);
            assert!(
                (grad[i] - fd_g).abs() < 1e-10,
                "hse06 relativistic grad[{i}]: got {}, fd {fd_g}",
                grad[i]
            );
        }
    }

    /// The spin-resolved points `(up, down, uu, ud, dd, tau_up, tau_down)` of a sweep over the
    /// total density (1e-12 to 10), the polarization and the reduced gradient `s` (0 to 1e7: a
    /// grid stencil of a steep tail reaches 1e7), as in a molecule's tail and core: every point
    /// is representable in float32.
    fn sweep_points() -> Vec<[f64; 7]> {
        let mut points = vec![];
        for k in 0..=26 {
            let n = 10f64.powf(-12. + 0.5 * f64::from(k));
            for z in [0., 0.3, 0.9, 1.] {
                for s in [0., 0.1, 1., 10., 100., 1000., 1e4, 1e5, 1e7] {
                    let kf = (3. * PI * PI * n).cbrt();
                    let sigma = (2. * kf * s * n).powi(2);
                    let (a, b) = ((1. + z) / 2., (1. - z) / 2.);
                    let (up, dn) = (n * a, n * b);
                    let tau = |rho: f64, sig: f64| {
                        if rho <= 0. {
                            0.
                        } else {
                            sig / (8. * rho)
                                + 0.3 * (6. * PI * PI).powf(2. / 3.) * rho.powf(5. / 3.)
                        }
                    };
                    let (suu, sud, sdd) = (sigma * a * a, sigma * a * b, sigma * b * b);
                    points.push([up, dn, suu, sud, sdd, tau(up, suu), tau(dn, sdd)]);
                }
            }
        }
        points
    }

    /// Every functional's float32 energy and partials (the SCF potential) are finite over the
    /// sweep wherever float64's are: no power of a small density overflows float32 against an
    /// exponential that has already gone to zero (LYP's `exp(-c rho^(-1/3)) rho^(-11/3)` below
    /// a density of 3e-11 gave "nonfinite XC evaluation" for B3LYP and B2PLYP), and no
    /// intermediate of a steep gradient passes the float32 range (the PBE family and r2SCAN at
    /// reduced gradients of 1e4 and more in a thin tail, which a grid stencil gives at a steep
    /// density).
    #[test]
    fn float32_point_partials_stay_finite_over_tail_densities() {
        let kinds = [
            Semilocal::Lda,
            Semilocal::Pbe,
            Semilocal::RegPbe,
            Semilocal::Rpbe,
            Semilocal::Pbesol,
            Semilocal::Pbe0,
            Semilocal::B3lyp,
            Semilocal::B2plyp,
            Semilocal::Pbe0Dh,
            Semilocal::Hse06,
            Semilocal::R2scan,
        ];
        let mut failures = vec![];
        for kind in kinds {
            for point in sweep_points() {
                let narrow = point.map(|v| v as f32);
                if point_partials(kind, point, false).is_ok()
                    && <f32 as GridReal>::point(kind, narrow, false).is_err()
                {
                    failures.push(format!("{kind:?} at {point:?}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} float32 points not finite where float64 is:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    /// Every float32 kernel (the semilocal second partials and their curves along a density
    /// change, r2SCAN's second and third partials, the screened exchange hole's) is finite over
    /// the sweep wherever float64's is. "nonfinite XC kernel evaluation" came below a density of
    /// 1e-7 for every gradient functional, and in a thin tail at reduced gradients of 1e4 and
    /// more, from intermediates of the chain rule past the float32 range; a partial whose own
    /// value passes it is dropped, not an error. The density block agrees with float64 to 1e-3
    /// of its largest entry wherever both spins are present (a fully polarized point's
    /// minority-spin curvature is set by the polarization gap, which is float32's own).
    #[test]
    fn float32_point_kernels_stay_finite_over_tail_densities() {
        let kinds = [
            Semilocal::Lda,
            Semilocal::Pbe,
            Semilocal::RegPbe,
            Semilocal::Rpbe,
            Semilocal::Pbesol,
            Semilocal::Pbe0,
            Semilocal::B3lyp,
            Semilocal::B2plyp,
            Semilocal::Pbe0Dh,
            Semilocal::Hse06,
        ];
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let mut failures = vec![];
        let mut worst = 0f64;
        for point in sweep_points() {
            let narrow = point.map(|v| v as f32);
            let wide5 = [point[0], point[1], point[2], point[3], point[4]];
            let narrow5 = [narrow[0], narrow[1], narrow[2], narrow[3], narrow[4]];
            let total = point[0] + point[1];
            let both_spins = point[0] > 0. && point[1] > 0.;
            for kind in kinds {
                if let Ok((_, _, wide)) = point_hessian(kind, wide5, false) {
                    match <f32 as GridReal>::point_hessian(kind, narrow5, false) {
                        Err(e) => failures.push(format!("{kind:?} kernel at {point:?}: {e}")),
                        Ok((_, _, kernel)) if both_spins => {
                            let block = [(0, 0), (0, 1), (1, 0), (1, 1)];
                            let scale = block
                                .iter()
                                .map(|&(i, j)| wide[i][j].abs())
                                .fold(0f64, f64::max);
                            let error = block
                                .iter()
                                .map(|&(i, j)| (f64::from(kernel[i][j]) - wide[i][j]).abs())
                                .fold(0f64, f64::max);
                            worst = worst.max(error / scale.max(f64::MIN_POSITIVE));
                        }
                        Ok(_) => {}
                    }
                }
                let curve = wide5.map(|v| [v, 0.1 * v, 0.01 * v]);
                if curve_hessian_series(kind, curve, false).is_ok() {
                    if let Err(e) = <f32 as GridReal>::point_curve_hessian(
                        kind,
                        curve.map(|c| c.map(|v| v as f32)),
                        false,
                    ) {
                        failures.push(format!("{kind:?} curve kernel at {point:?}: {e}"));
                    }
                }
            }
            if point_hessian_meta_as::<f64>(point, false).is_ok() {
                if let Err(e) = <f32 as GridReal>::point_hessian_meta(narrow, false) {
                    failures.push(format!("r2SCAN kernel at {point:?}: {e}"));
                }
            }
            if point_third_meta_as::<f64>(point, false).is_ok() {
                if let Err(e) = <f32 as GridReal>::point_third_meta(narrow, false) {
                    failures.push(format!("r2SCAN third partials at {point:?}: {e}"));
                }
            }
            let hole = [total, point[2] + 2. * point[3] + point[4]];
            if exchange_hole_hessian_batch(&ctx, &hole, crate::HSE06_OMEGA).is_ok() {
                if let Err(e) =
                    exchange_hole_hessian_batch(&ctx, &hole.map(|v| v as f32), crate::HSE06_OMEGA)
                {
                    failures.push(format!("exchange hole kernel at {hole:?}: {e}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} float32 kernels not finite where float64 is:\n{}",
            failures.len(),
            failures.join("\n")
        );
        assert!(
            worst < 1e-3,
            "float32 density kernel off float64 by {worst:e}"
        );
    }
}
