use super::*;
use mandacaru_math::Real;

/// Where the hole model's slope has its kink in one spin channel of density `n`: the gradient
/// contraction `s = |grad n|^2` at which the reduced gradient [`hole_parameters`] starts from,
/// `t = sigma / (4 kf^2 rho^2)` (`rho = 2 n`, `sigma = 4 s`, `kf^3 = 3 pi^2 rho`), reaches 1 and is
/// bent. `t` is linear in `s`, so the kink is the curve `s* = kf^2 rho^2 = (3 pi^2 rho)^(2/3)
/// rho^2`, a power `8/3` of `n`, and the function returns `[s*, ds*/dn, d2s*/dn2]` (the point
/// function's channel is above its kink for `s > s*`). `None` where the channel takes no part in
/// the model (`rho` at or below the floor of 2e-12).
pub fn hole_kink_gradient<T: Scalar>(n: T) -> Option<[T; 3]> {
    hole_kink_gradient_as(n)
}
/// [`hole_kink_gradient`] in the arithmetic of `T`.
pub(crate) fn hole_kink_gradient_as<T: Scalar>(n: T) -> Option<[T; 3]> {
    let rho = T::constant(2.) * n;
    if rho.re() <= 2e-12 {
        return None;
    }
    let kink = (T::constant(3. * PI * PI) * rho).powf(2. / 3.) * rho * rho;
    let eight_thirds = T::constant(8. / 3.);
    Some([
        kink,
        eight_thirds * kink / n,
        eight_thirds * T::constant(8. / 3. - 1.) * kink / (n * n),
    ])
}

/// The hole model's reduced-gradient parameters. Above `t = s^2 = 1` the reduced gradient is bent
/// by a softplus cap; the bend meets `t` with a slope jump of about 5e-4, so the functional is not
/// smooth there. The kernel at such a point is the one-sided derivative of its branch, and a finite
/// difference of the HSE06 potential needs steps that keep tail points on one side (steps of 1e-5
/// relative; 1e-3 can miss by tens of percent at a crossing point). The bend is kept as it is:
/// smoothing it would move every HSE06 energy.
fn hole_parameters<S: Scalar, const N: usize>(
    rho: Jet<S, N>,
    sigma: Jet<S, N>,
) -> (Jet<S, N>, Jet<S, N>, Jet<S, N>, Jet<S, N>) {
    let kf = (3. * PI * PI * rho).pow(1. / 3.);
    let mut t = sigma / (4. * kf * kf * rho * rho);
    if t.re() > 1. {
        let s = t.pow(0.5);
        let x = 8.572844 - s;
        let softplus = if x.re() > 0. {
            x + (-x).exp().ln1p()
        } else {
            x.exp().ln1p()
        };
        let bent = 8.572844 - softplus + (1. - 8.572844f64).exp().ln_1p();
        t = bent * bent;
    }
    let t2 = t * t;
    // `t^(5/2)` and its first two derivatives are zero at a vanishing contraction, where its third
    // derivative is not finite: the curve arithmetic of the third-order kernel would form
    // `0 * inf` there (a grid point of exactly zero density gradient). Its contribution to every
    // coefficient of such a curve is zero.
    let tail = if t.re() == 0. { Jet::c(0.) } else { t.pow(2.5) };
    let h = t * (0.00979681 + 0.0410834 * t)
        / (1. + 0.187440 * t2 + 0.00120824 * tail + 0.0347188 * t * t2);
    let hs = t * h;
    let f = 6.4753871 * h + 0.47965830;
    let eg = if t.re() <= 0.08 * 0.08 {
        -0.02628417880 - 0.07117647788 * t + 0.08534541323 * t2
    } else {
        let p = 0.57786348 + hs;
        let x = (9. / (4. * 1.0161144) * hs).pow(0.5);
        let scaled_erfc = positive_erfcx(x);
        let bracket = 0.75 * PI
            + PI.sqrt()
                * (15. * -0.051955731
                    + 6. * -0.077215461 * (f * t + 1.) * p
                    + 4. * -0.37170836 * p * p
                    + 8. * 1.0161144 * p.pow(3.))
                / (16. * p.pow(3.5))
            - 0.75 * PI * 1.0161144f64.sqrt() * scaled_erfc;
        -16. / 15. * bracket * p.pow(3.5) / (PI.sqrt() * t)
    };
    (t, hs, f, eg)
}
fn positive_erfcx<S: Scalar, const N: usize>(x: Jet<S, N>) -> Jet<S, N> {
    if x.re() < 8. {
        let value = x.v.erfcx();
        x.unary(
            value,
            S::constant(2.) * x.v * value - S::constant(2. / PI.sqrt()),
        )
    } else {
        let mut fraction = x;
        for i in (1..=64).rev() {
            fraction = x + (0.5 * i as f64) / fraction;
        }
        1. / (PI.sqrt() * fraction)
    }
}
fn e1_plus_log<S: Scalar, const N: usize>(x: Jet<S, N>) -> Jet<S, N> {
    const EULER: f64 = 0.577_215_664_901_532_9;
    if x.re() == 0. {
        return Jet::c(-EULER);
    }
    // In an arithmetic without float64's range the logarithm's slope `1/x` and its square pass
    // the largest number as `x -> 0` (`x ~ t^2`: a flat density, a small squared slope), and the
    // chain rule gives `0 * inf`. Below 1e-20 the analytic part is all of the value: the dropped
    // `-x ln x` is under 5e-19, against `gamma` at one rounding (6e-8).
    if S::LARGEST < f64::MAX && x.re() < 1e-20 {
        return (1. - EULER) * x - EULER;
    }
    if x.re() < 3. {
        let mut term = x;
        let mut sum = x;
        for k in 2..=40 {
            term = -term * x / k as f64;
            sum = sum + term / k as f64;
        }
        x.exp() * (sum - EULER) - x.expm1() * x.ln()
    } else {
        let mut f = x + 81.;
        for k in (1..=40).rev() {
            f = x + (2 * k - 1) as f64 - (k * k) as f64 / f;
        }
        1. / f + x.ln()
    }
}
/// The hole model of a point's channel carried on the seven tangent slots of the semilocal
/// functions: the hole depends on `(rho, sigma)` only, so it is evaluated on two slots and its two
/// partials are chained into the caller's (the scalings by two and four the callers apply are
/// exact in binary arithmetic, so the slots are the ones a seven-slot evaluation gives).
fn hole_exchange<S: Scalar>(
    rho: Jet<S>,
    sigma: Jet<S>,
    omega: f64,
    quad: Quadrature,
) -> Result<Jet<S>> {
    let e = hole_exchange_in(
        Jet::<S, 2>::variable(rho.v, 0),
        Jet::<S, 2>::variable(sigma.v, 1),
        omega,
        quad,
    )?;
    Ok(Jet {
        v: e.v,
        d: std::array::from_fn(|k| e.d[0] * rho.d[k] + e.d[1] * sigma.d[k]),
    })
}
/// How the screened hole's quadrature is carried through the tangent arithmetic: node by node
/// (`Direct`, the potential and the kernels) or as the Taylor polynomial of its tensor in `nu`
/// and `hs` to the order the arithmetic holds (`Series`, the excited-state gradient's curves;
/// [`super::hole_series`]).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Quadrature {
    Direct,
    Series(usize),
}
pub(super) fn hole_exchange_in<S: Scalar, const N: usize>(
    rho: Jet<S, N>,
    sigma: Jet<S, N>,
    omega: f64,
    quad: Quadrature,
) -> Result<Jet<S, N>> {
    let (t, hs, f, eg) = hole_parameters(rho, sigma);
    let p = 0.57786348 + hs;
    let enhancement = if omega == 0. {
        let c = 9. / (4. * 1.0161144);
        let long = 0.5 * 1.0161144 * (e1_plus_log(c * hs) - c.ln() - p.ln());
        let gaussian = -4. / 9.
            * (-0.37170836 * p * p - 0.077215461 * p * (1. + f * t) + 2. * (-0.051955731 + eg * t))
            / p.pow(3.);
        -8. / 9. * long + gaussian
    } else {
        let nu = omega / (3. * PI * PI * rho).pow(1. / 3.);
        if let Quadrature::Series(order) = quad {
            let sum = super::hole_series::screened_integral(
                nu,
                hs,
                1. + f * t,
                -0.051955731 + eg * t,
                order,
            )?;
            return Ok(-0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.) * (-8. / 9. * sum));
        }
        let integrand = |y: f64| {
            let y2 = y * y;
            let c = 9. / (4. * 1.0161144);
            let bracket = -y2 / (c + y2) - (-0.57786348 * y2).exp_m1();
            let long = -1.0161144 / y * (-hs * y2).exp() * bracket;
            let gaussian = y
                * (-p * y2).exp()
                * (-0.37170836 - 0.077215461 * (1. + f * t) * y2
                    + (-0.051955731 + eg * t) * y2 * y2);
            (long + gaussian) * (nu * y).erfc()
        };
        let maximum = 8.5 / nu.re();
        if !maximum.is_finite() {
            return Err(invalid("screened exchange integration range overflows"));
        }
        let mut low = 0.;
        let mut high = maximum.min(1.);
        let mut sum = Jet::c(0.);
        let mut budget = 16384;
        while low < maximum {
            sum = sum + integrate_hole(&integrand, low, high, 0, &mut budget)?;
            low = high;
            high = (2. * high).min(maximum);
        }
        -8. / 9. * sum
    };
    Ok(-0.75 * (3. / PI).cbrt() * rho.pow(4. / 3.) * enhancement)
}
/// PBE's exchange energy per volume of an unpolarized `(rho, sigma)`: the semilocal part the hybrid's
/// hole model replaces.
fn pbe_exchange<S: Scalar, const N: usize>(rho: Jet<S, N>, sigma: Jet<S, N>) -> Jet<S, N> {
    let kf = (3. * PI * PI * rho).pow(1. / 3.);
    let s2 = sigma / (4. * kf * kf * rho * rho);
    let beta = 0.06672455060314922;
    -0.75
        * (3. / PI).cbrt()
        * rho.pow(4. / 3.)
        * (1. + 0.804 - 0.804 / (1. + (beta * PI * PI / 3.) * s2 / 0.804))
}
/// The hole model at screening `omega` less `replacement` times what the hybrid's grid puts in
/// place of PBE's exchange, `hole(0) - PBE_x`: `hole(omega) - replacement (hole(0) - PBE_x)`. With
/// `replacement = 0` it is the hole model alone, the same expression.
fn replaced_hole<S: Scalar, const N: usize>(
    rho: Jet<S, N>,
    sigma: Jet<S, N>,
    omega: f64,
    replacement: f64,
    quad: Quadrature,
) -> Result<Jet<S, N>> {
    let screened = hole_exchange_in(rho, sigma, omega, quad)?;
    if replacement == 0. {
        return Ok(screened);
    }
    let replaced = hole_exchange_in(rho, sigma, 0., quad)? - pbe_exchange(rho, sigma);
    Ok(screened - replacement * replaced)
}
pub(super) fn gauss_nodes<const N: usize>() -> [(f64, f64); N] {
    std::array::from_fn(|i| {
        let mut z = (PI * (i as f64 + 0.75) / (N as f64 + 0.5)).cos();
        let mut derivative = 0.;
        for _ in 0..64 {
            let (mut a, mut b) = (1., z);
            for k in 2..=N {
                let p = ((2 * k - 1) as f64 * z * b - (k - 1) as f64 * a) / k as f64;
                a = b;
                b = p;
            }
            derivative = N as f64 * (z * b - a) / (z * z - 1.);
            let next = z - b / derivative;
            if (next - z).abs() < 2e-16 {
                z = next;
                break;
            }
            z = next;
        }
        (z, 2. / ((1. - z * z) * derivative * derivative))
    })
}
fn integrate_hole<S: Scalar, const N: usize>(
    f: &impl Fn(f64) -> Jet<S, N>,
    lo: f64,
    hi: f64,
    depth: usize,
    budget: &mut usize,
) -> Result<Jet<S, N>> {
    static LOW: std::sync::OnceLock<[(f64, f64); 16]> = std::sync::OnceLock::new();
    static HIGH: std::sync::OnceLock<[(f64, f64); 32]> = std::sync::OnceLock::new();
    if *budget == 0 {
        return Err(invalid("screened exchange quadrature budget exhausted"));
    }
    *budget -= 1;
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let eval = |nodes: &[(f64, f64)]| {
        nodes.iter().fold(Jet::c(0.), |sum, &(x, w)| {
            sum + w * half * f(mid + half * x)
        })
    };
    let coarse = eval(LOW.get_or_init(gauss_nodes::<16>));
    let fine = eval(HIGH.get_or_init(gauss_nodes::<32>));
    // The refinement reads the values and first slopes only, so every scalar type takes the
    // same panels as the potential.
    let good = std::iter::once((coarse.v.re(), fine.v.re()))
        .chain(
            coarse
                .d
                .iter()
                .map(|d| d.re())
                .zip(fine.d.iter().map(|d| d.re())),
        )
        .all(|(a, b)| (a - b).abs() <= S::QUADRATURE_ABSOLUTE + S::QUADRATURE_RELATIVE * b.abs());
    if good {
        return Ok(fine);
    }
    if depth >= 16 {
        return Err(invalid("screened exchange quadrature did not converge"));
    }
    Ok(integrate_hole(f, lo, mid, depth + 1, budget)?
        + integrate_hole(f, mid, hi, depth + 1, budget)?)
}
pub(super) fn hse_partials<S: Scalar>(values: [S; 7], relativistic: bool) -> Result<(S, [S; 7])> {
    hybrid_partials(
        values,
        relativistic,
        crate::HSE06_OMEGA,
        crate::HSE06_EXACT_FRACTION,
        1.,
    )
}
pub(super) fn hybrid_partials<S: Scalar>(
    values: [S; 7],
    relativistic: bool,
    omega: f64,
    fraction: f64,
    corr_scale: f64,
) -> Result<(S, [S; 7])> {
    let plain = values.map(Scalar::re);
    if [0, 1, 2, 4].iter().any(|&i| plain[i] < 0.) {
        return Err(invalid(
            "hse06 needs nonnegative spin densities and diagonal gradients",
        ));
    }
    check_semilocal(std::array::from_fn(|i| plain[i]))?;
    let variables = std::array::from_fn(|i| Jet::variable(values[i], i));
    let result = hybrid_eval_scaled(
        variables,
        relativistic,
        omega,
        fraction,
        corr_scale,
        Quadrature::Direct,
    )?;
    if !result.v.re().is_finite() || result.d.iter().any(|v| !v.re().is_finite()) {
        return Err(invalid("nonfinite screened hybrid evaluation"));
    }
    Ok((result.v, result.d))
}
/// The screened hybrid's semilocal energy per volume of `(up, down, uu, ud, dd)`: PBE with its
/// exchange replaced by the hole model, less `fraction` of the hole model's short-range part
/// (the part exact exchange takes), in any [`Scalar`].
pub(super) fn hybrid_eval<S: Scalar>(
    variables: [Jet<S>; 5],
    relativistic: bool,
    omega: f64,
    fraction: f64,
    quad: Quadrature,
) -> Result<Jet<S>> {
    hybrid_eval_scaled(variables, relativistic, omega, fraction, 1., quad)
}
pub(super) fn hybrid_eval_scaled<S: Scalar>(
    variables: [Jet<S>; 5],
    relativistic: bool,
    omega: f64,
    fraction: f64,
    corr_scale: f64,
    quad: Quadrature,
) -> Result<Jet<S>> {
    let mut result = semilocal_with_corr_scale(Semilocal::Pbe, variables, relativistic, corr_scale);
    for (rho, sigma) in [
        (2. * variables[0], 4. * variables[2]),
        (2. * variables[1], 4. * variables[4]),
    ] {
        if rho.re() <= 2e-12 {
            continue;
        }
        let pbe = pbe_exchange(rho, sigma);
        if let Quadrature::Series(order) = quad {
            // The channel's hole as the polynomial of its memoized Taylor tensor.
            let hole = super::hole_channel::hole_difference(rho, sigma, omega, fraction, order)?;
            if relativistic {
                let phi = super::relativistic_exchange_factor(rho);
                result = result + 0.5 * (hole - pbe) * phi;
            } else {
                result = result + 0.5 * (hole - pbe);
            }
            continue;
        }
        if relativistic {
            let phi = super::relativistic_exchange_factor(rho);
            let mut hole_corr = hole_exchange(rho, sigma, 0., quad)? - pbe;
            if fraction != 0. {
                hole_corr = hole_corr - fraction * hole_exchange(rho, sigma, omega, quad)?;
            }
            result = result + 0.5 * hole_corr * phi;
        } else {
            result = result + 0.5 * (hole_exchange(rho, sigma, 0., quad)? - pbe);
            if fraction != 0. {
                result = result - 0.5 * fraction * hole_exchange(rho, sigma, omega, quad)?;
            }
        }
    }
    Ok(result)
}
/// The full or short-range unpolarized exchange hole and its second derivatives: input
/// `(rho, sigma)` pairs, output per pair `(e, e_rho, e_sigma, e_rho_rho, e_rho_sigma,
/// e_sigma_sigma)`, zero at `rho <= 1e-12` as in [`exchange_hole_batch`] (forward over forward,
/// the same expression and quadrature panels).
pub fn exchange_hole_hessian_batch<S: Real + Scalar>(
    ctx: &Context,
    values: &[S],
    omega: f64,
) -> Result<Buffer<S>> {
    exchange_hole_hessian_replaced_batch(ctx, values, omega, 0.)
}
/// [`exchange_hole_hessian_batch`] of the hole model less `replacement` times `hole(0) - PBE_x`
/// (see [`exchange_hole_replaced_batch`]).
pub fn exchange_hole_hessian_replaced_batch<S: Real + Scalar>(
    ctx: &Context,
    values: &[S],
    omega: f64,
    replacement: f64,
) -> Result<Buffer<S>> {
    ctx.run(|| {
        if !omega.is_finite()
            || omega < 0.
            || !replacement.is_finite()
            || values.len() % 2 != 0
            || values
                .iter()
                .any(|v| !Real::is_finite_value(*v) || *v < S::ZERO)
        {
            return Err(invalid(
                "exchange hole requires nonnegative finite density, sigma and screening",
            ));
        }
        let mut out = ctx.allocate::<S>(product(&[values.len() / 2, 6])?)?;
        for (x, y) in values
            .chunks_exact(2)
            .zip(out.as_mut_slice().chunks_exact_mut(6))
        {
            if Scalar::re(x[0]) > 1e-12 {
                // The seeds of the semilocal kernels ([`super::tangent_seeds`]): unit in float64.
                let c = super::tangent_seeds::<S, 2>(Scalar::re(x[0]), [0.25, 4. / 3.]);
                let rho = Jet::<_, 2>::seeded(Jet::<S, 2>::seeded(x[0], 0, c[0]), 0, c[0]);
                let sigma = Jet::<_, 2>::seeded(Jet::<S, 2>::seeded(x[1], 1, c[1]), 1, c[1]);
                let e = replaced_hole(rho, sigma, omega, replacement, Quadrature::Direct)?;
                let mixed = <S as Scalar>::constant(0.5) * (e.d[0].d[1] + e.d[1].d[0]);
                y.copy_from_slice(&[
                    e.v.v,
                    super::unseed(e.d[0].v, c[0]),
                    super::unseed(e.d[1].v, c[1]),
                    super::unseed_partial(e.d[0].d[0], &[c[0], c[0]]),
                    super::unseed_partial(mixed, &[c[0], c[1]]),
                    super::unseed_partial(e.d[1].d[1], &[c[1], c[1]]),
                ]);
                if y.iter().any(|v| !Real::is_finite_value(*v)) {
                    return Err(invalid("nonfinite exchange hole kernel"));
                }
            }
        }
        Ok(out)
    })
}
/// The partials `(e_rho, e_sigma)` of the full or short-range unpolarized exchange hole along the
/// curve `(rho(t), sigma(t))` (each `[c0, c1, c2]`, the coefficients of `1, t, t^2`), as the same
/// coefficients: their `t^2` terms are half the third derivative of the hole energy contracted
/// twice with the curve (the spheres' polarization in the excited-state gradient). Zero at
/// `rho <= 1e-12`, as in [`exchange_hole_batch`]; the same expression and quadrature panels.
pub fn exchange_hole_curve(
    rho: [f64; 3],
    sigma: [f64; 3],
    omega: f64,
) -> Result<([f64; 3], [f64; 3])> {
    exchange_hole_replaced_curve(rho, sigma, omega, 0.)
}
/// [`exchange_hole_curve`] of the hole model less `replacement` times `hole(0) - PBE_x`.
pub fn exchange_hole_replaced_curve(
    rho: [f64; 3],
    sigma: [f64; 3],
    omega: f64,
    replacement: f64,
) -> Result<([f64; 3], [f64; 3])> {
    exchange_hole_replaced_curve_in::<f64>(rho, sigma, omega, replacement)
}
/// [`exchange_hole_replaced_curve`] along a curve of the scalar `S`: the expression, its
/// quadrature and the Taylor coefficients are `S`'s. At `f64` the same operations.
pub fn exchange_hole_replaced_curve_in<S: Real + Scalar>(
    rho: [S; 3],
    sigma: [S; 3],
    omega: f64,
    replacement: f64,
) -> Result<([S; 3], [S; 3])> {
    if !omega.is_finite()
        || omega < 0.
        || !replacement.is_finite()
        || rho.iter().chain(&sigma).any(|v| !Real::is_finite_value(*v))
    {
        return Err(invalid(
            "exchange hole requires a finite curve and screening",
        ));
    }
    if Scalar::re(rho[0]) <= 1e-12 {
        return Ok(([S::ZERO; 3], [S::ZERO; 3]));
    }
    let e = replaced_hole(
        Jet::<_, 2>::variable(Taylor2::new(rho), 0),
        Jet::<_, 2>::variable(Taylor2::new(sigma), 1),
        omega,
        replacement,
        Quadrature::Direct,
    )?;
    let (a, b) = (e.d[0].c, e.d[1].c);
    if a.iter().chain(&b).any(|v| !Real::is_finite_value(*v)) {
        return Err(invalid("nonfinite exchange hole curve"));
    }
    Ok((a, b))
}
/// The energy density, partials and second partials of the unpolarized exchange hole along the
/// curve `(rho(t), sigma(t))` (each `[c0, c1, c2]`), as the coefficients of `1, t, t^2`: the `t`
/// coefficient of a second partial is the third derivative along the curve (the noncollinear
/// second change of a sphere's polarization). Zero at `rho <= 1e-12`.
#[allow(clippy::type_complexity)]
pub fn exchange_hole_replaced_curve_hessian_in<S: Real + Scalar>(
    rho: [S; 3],
    sigma: [S; 3],
    omega: f64,
    replacement: f64,
) -> Result<([S; 3], [[S; 3]; 2], [[[S; 3]; 2]; 2])> {
    if !omega.is_finite()
        || omega < 0.
        || !replacement.is_finite()
        || rho.iter().chain(&sigma).any(|v| !Real::is_finite_value(*v))
    {
        return Err(invalid(
            "exchange hole requires a finite curve and screening",
        ));
    }
    let zero = [S::ZERO; 3];
    if Scalar::re(rho[0]) <= 1e-12 {
        return Ok((zero, [zero; 2], [[zero; 2]; 2]));
    }
    let c = super::tangent_seeds::<S, 2>(Scalar::re(rho[0]), [0.25, 4. / 3.]);
    let seeded = |value: [S; 3], i: usize| {
        Jet::<_, 2>::seeded(Jet::<_, 2>::seeded(Taylor2::new(value), i, c[i]), i, c[i])
    };
    let e = replaced_hole(
        seeded(rho, 0),
        seeded(sigma, 1),
        omega,
        replacement,
        Quadrature::Direct,
    )?;
    let half = Taylor2::new([<S as Scalar>::constant(0.5), S::ZERO, S::ZERO]);
    let first: [[S; 3]; 2] = std::array::from_fn(|i| e.d[i].v.c.map(|v| super::unseed(v, c[i])));
    let second: [[[S; 3]; 2]; 2] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mean = (e.d[i].d[j] + e.d[j].d[i]) * half;
            mean.c.map(|v| super::unseed_partial(v, &[c[i], c[j]]))
        })
    });
    if first
        .iter()
        .chain(second.iter().flatten())
        .flatten()
        .chain(&e.v.v.c)
        .any(|v| !Real::is_finite_value(*v))
    {
        return Err(invalid("nonfinite exchange hole curve"));
    }
    Ok((e.v.v.c, first, second))
}
/// Full or short-range unpolarized exchange hole: input (rho,sigma),
/// output (energy density, d/drho, d/dsigma).
pub fn exchange_hole_batch<S: Real + Scalar>(
    ctx: &Context,
    values: &[S],
    omega: f64,
) -> Result<Buffer<S>> {
    exchange_hole_replaced_batch(ctx, values, omega, 0.)
}
/// [`exchange_hole_batch`] of the hole model less `replacement` times `hole(0) - PBE_x`: the
/// functional of a screened hybrid's sphere whose exact-exchange fraction is `1 / replacement`
/// (the sphere weights the replacement at one and the short-range hole at `-fraction`).
pub fn exchange_hole_replaced_batch<S: Real + Scalar>(
    ctx: &Context,
    values: &[S],
    omega: f64,
    replacement: f64,
) -> Result<Buffer<S>> {
    ctx.run(|| {
        if !omega.is_finite()
            || omega < 0.
            || !replacement.is_finite()
            || values.len() % 2 != 0
            || values
                .iter()
                .any(|v| !Real::is_finite_value(*v) || *v < S::ZERO)
        {
            return Err(invalid(
                "exchange hole requires nonnegative finite density, sigma and screening",
            ));
        }
        let mut out = ctx.allocate::<S>(product(&[values.len() / 2, 3])?)?;
        for (x, y) in values
            .chunks_exact(2)
            .zip(out.as_mut_slice().chunks_exact_mut(3))
        {
            if Scalar::re(x[0]) > 1e-12 {
                let result = replaced_hole(
                    Jet::<_, 2>::variable(x[0], 0),
                    Jet::<_, 2>::variable(x[1], 1),
                    omega,
                    replacement,
                    Quadrature::Direct,
                )?;
                y.copy_from_slice(&[result.v, result.d[0], result.d[1]]);
                if y.iter().any(|v| !Real::is_finite_value(*v)) {
                    return Err(invalid("nonfinite exchange hole result"));
                }
            }
        }
        Ok(out)
    })
}
/// Hybrid semilocal intermediate with explicit range and exact-exchange fraction.
pub fn hybrid_batch(
    ctx: &Context,
    values: &[f64],
    omega: f64,
    fraction: f64,
) -> Result<Buffer<f64>> {
    hybrid_batch_as(ctx, values, omega, fraction)
}
/// [`hybrid_batch`] in the arithmetic of `S` (the one expression of the functional, formed from
/// `S` variables): eight numbers per row of seven.
pub fn hybrid_batch_as<S: Real + Scalar>(
    ctx: &Context,
    values: &[S],
    omega: f64,
    fraction: f64,
) -> Result<Buffer<S>> {
    ctx.run(|| {
        if !omega.is_finite()
            || omega < 0.
            || !fraction.is_finite()
            || !(0. ..=1.).contains(&fraction)
            || values.len() % 7 != 0
            || values.iter().any(|v| !Real::is_finite_value(*v))
        {
            return Err(invalid(
                "invalid hybrid fields, screening or exact-exchange fraction",
            ));
        }
        let mut out = ctx.allocate::<S>(product(&[values.len() / 7, 8])?)?;
        for (x, y) in values
            .chunks_exact(7)
            .zip(out.as_mut_slice().chunks_exact_mut(8))
        {
            let (f, d) = hybrid_partials(
                [x[0], x[1], x[2], x[3], x[4], x[5], x[6]],
                false,
                omega,
                fraction,
                1.,
            )?;
            y[0] = f;
            y[1..].copy_from_slice(&d);
        }
        Ok(out)
    })
}
pub fn point_batch(
    ctx: &Context,
    kind: Semilocal,
    values: &[f64],
    relativistic: bool,
) -> Result<Buffer<f64>> {
    point_batch_as(ctx, kind, values, relativistic)
}
/// [`point_batch`] in the arithmetic of `S` (the one expression of each functional, formed from
/// `S` variables): eight numbers per row of seven, the energy and the seven partials.
pub fn point_batch_as<S: Real + Scalar>(
    ctx: &Context,
    kind: Semilocal,
    values: &[S],
    relativistic: bool,
) -> Result<Buffer<S>> {
    ctx.run(|| {
        if values.len() % 7 != 0 {
            return Err(invalid(
                "point XC input must contain seven variables per row",
            ));
        }
        let mut out = ctx.allocate::<S>(product(&[values.len() / 7, 8])?)?;
        for (input, output) in values
            .chunks_exact(7)
            .zip(out.as_mut_slice().chunks_exact_mut(8))
        {
            let (energy, partials) = point_partials_as(
                kind,
                [
                    input[0], input[1], input[2], input[3], input[4], input[5], input[6],
                ],
                relativistic,
            )?;
            output[0] = energy;
            output[1..].copy_from_slice(&partials);
        }
        Ok(out)
    })
}

#[cfg(test)]
mod replacement_tests {
    use super::*;

    /// `(rho, sigma)` pairs of an atom's core, bond and tail.
    const PAIRS: [f64; 8] = [0.3, 0.05, 0.02, 4e-4, 1.2, 0.8, 0.07, 0.02];

    fn batch(ctx: &Context, omega: f64, replacement: f64) -> Vec<f64> {
        exchange_hole_replaced_batch(ctx, &PAIRS, omega, replacement)
            .unwrap()
            .as_slice()
            .to_vec()
    }

    #[test]
    fn no_replacement_is_the_hole_model_to_the_bit() {
        let ctx = Context::new(Some(1), 1 << 24).unwrap();
        let plain = exchange_hole_batch(&ctx, &PAIRS, 0.11).unwrap();
        assert_eq!(plain.as_slice(), batch(&ctx, 0.11, 0.));
        let (plain, replaced) = (
            exchange_hole_hessian_batch(&ctx, &PAIRS, 0.11).unwrap(),
            exchange_hole_hessian_replaced_batch(&ctx, &PAIRS, 0.11, 0.).unwrap(),
        );
        assert_eq!(plain.as_slice(), replaced.as_slice());
    }

    #[test]
    fn the_replacement_is_the_hole_less_weight_times_hole_at_zero_less_pbe_exchange() {
        let ctx = Context::new(Some(1), 1 << 24).unwrap();
        let weight = 4.;
        let screened = batch(&ctx, 0.11, 0.);
        let replaced = batch(&ctx, 0.11, weight);
        for (i, pair) in PAIRS.chunks_exact(2).enumerate() {
            // PBE's exchange of the unpolarized pair, from the point functions: the hybrid with no
            // exact exchange is PBE with its exchange replaced by `hole(0)`.
            let half = [
                0.5 * pair[0],
                0.5 * pair[0],
                0.25 * pair[1],
                0.25 * pair[1],
                0.25 * pair[1],
                0.,
                0.,
            ];
            let hybrid = hybrid_batch(&ctx, &half, 0., 0.).unwrap();
            let pbe = point_batch(&ctx, Semilocal::Pbe, &half, false).unwrap();
            let owed = hybrid.as_slice()[0] - pbe.as_slice()[0];
            let expected = screened[3 * i] - weight * owed;
            assert!(
                (replaced[3 * i] - expected).abs() < 1e-12 * (1. + expected.abs()),
                "pair {i}: {} against {expected}",
                replaced[3 * i]
            );
        }
    }

    #[test]
    fn the_replaced_hessian_is_the_derivative_of_the_replaced_gradient() {
        let ctx = Context::new(Some(1), 1 << 24).unwrap();
        for weight in [0., 4.] {
            let hessian = exchange_hole_hessian_replaced_batch(&ctx, &PAIRS, 0.11, weight).unwrap();
            for (i, pair) in PAIRS.chunks_exact(2).enumerate() {
                let h = hessian.as_slice();
                for axis in 0..2 {
                    let step = 1e-5 * pair[axis];
                    let at = |sign: f64| {
                        let mut moved = [pair[0], pair[1]];
                        moved[axis] += sign * step;
                        let e = exchange_hole_replaced_batch(&ctx, &moved, 0.11, weight).unwrap();
                        (e.as_slice()[1], e.as_slice()[2])
                    };
                    let (plus, minus) = (at(1.), at(-1.));
                    let numeric = [
                        (plus.0 - minus.0) / (2. * step),
                        (plus.1 - minus.1) / (2. * step),
                    ];
                    // `(e_rho_rho, e_rho_sigma)` along rho, `(e_rho_sigma, e_sigma_sigma)` along sigma.
                    let analytic = if axis == 0 {
                        [h[6 * i + 3], h[6 * i + 4]]
                    } else {
                        [h[6 * i + 4], h[6 * i + 5]]
                    };
                    for k in 0..2 {
                        assert!(
                            (numeric[k] - analytic[k]).abs() < 1e-5 * (1. + analytic[k].abs()),
                            "weight {weight}, pair {i}, axis {axis}: {} against {}",
                            numeric[k],
                            analytic[k]
                        );
                    }
                }
            }
        }
    }
}
