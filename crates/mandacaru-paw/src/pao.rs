//! The bound state of an empty channel in a PAW dataset's own operator: the
//! lowest level and the orbital of a channel the atom leaves empty.
use super::confinement::{ChannelData, Prepared};
use mandacaru_math::{spline::Cubic, Context, Real, Result};
use nalgebra::RealField;

/// Spacing (Bohr) of the finest grid of a bound-state solve.
pub const SPECTRUM_SPACING: f64 = 0.005;
/// Strides (in units of [`SPECTRUM_SPACING`]) of the two Richardson grids.
pub const STRIDES: [usize; 2] = [2, 4];

fn uniform<R: Real>(r_max: R, stride: usize) -> Result<Vec<R>> {
    let h = R::constant(stride as f64 * SPECTRUM_SPACING);
    if !(r_max.is_finite_value() && r_max >= R::constant(2.) * h) {
        return Err(super::invalid("the bound-state box is too small"));
    }
    // An integer read off the quotient of `R` (`report` is exact).
    Ok((1..=(r_max / h).report() as usize)
        .map(|i| R::constant(i as f64) * h)
        .collect())
}

/// Lowest eigenvalue (Hartree) of the channel in the dataset's own operator,
/// Richardson-extrapolated from the two spectrum grids in a box `r_max`.
pub fn bound_level<R: Real>(ctx: &Context, data: ChannelData<'_, R>, r_max: R) -> Result<R> {
    let prepared = Prepared::new(ctx, data)?;
    let mut levels = [R::ZERO; 2];
    for (level, stride) in levels.iter_mut().zip(STRIDES) {
        let r = uniform(r_max, stride)?;
        *level = prepared.solve_on(ctx, &r, None, 0, false)?.0;
    }
    Ok((R::constant(4.) * levels[0] - levels[1]) / R::constant(3.))
}

/// `R(r)` on the dataset grid of the channel's lowest eigenstate in the
/// dataset's own operator, zero past the box it was solved in; with its level.
pub fn bound_radial<R: Real>(
    ctx: &Context,
    data: ChannelData<'_, R>,
    r_max: R,
) -> Result<(Vec<R>, R)> {
    let prepared = Prepared::new(ctx, data)?;
    let solve_stride = |stride| -> Result<(Vec<R>, mandacaru_math::Buffer<R>, R, R)> {
        let r = uniform(r_max, stride)?;
        let (energy, u) = prepared.solve_on(ctx, &r, None, 0, true)?;
        let u = u.ok_or_else(|| super::invalid("bound-state eigenvector was not computed"))?;
        let sign = prepared.sign_of(&r, u.as_slice());
        Ok((r, u, sign, energy))
    };
    let (r_f, u_f, sign_f, e_f) = solve_stride(STRIDES[0])?;
    let (r_c, u_c, sign_c, e_c) = solve_stride(STRIDES[1])?;
    if r_f.len() < 2 * r_c.len() {
        return Err(super::invalid("the two bound-state grids do not nest"));
    }
    let mut knots = Vec::with_capacity(r_c.len() + 1);
    knots.push(R::ZERO);
    knots.extend_from_slice(&r_c);
    let mut values = Vec::with_capacity(r_c.len() + 1);
    values.push(R::ZERO);
    let (four, three) = (R::constant(4.), R::constant(3.));
    values.extend(
        (0..r_c.len()).map(|i| {
            (four * sign_f * u_f.as_slice()[2 * i + 1] - sign_c * u_c.as_slice()[i]) / three
        }),
    );
    let curve = Cubic::<R>::new(ctx, ctx.copy_slice(&knots)?, ctx.copy_slice(&values)?)?;
    let end = *r_c
        .last()
        .ok_or_else(|| super::invalid("empty bound-state radial grid"))?;
    let radial = data
        .table
        .iter()
        .map(|&x| {
            if x < end {
                curve.value_slope(RealField::min(x, end)).0 / x
            } else {
                R::ZERO
            }
        })
        .collect();
    Ok((radial, (four * e_f - e_c) / three))
}
