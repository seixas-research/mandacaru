//! Radial core models and bounded placement on molecular or periodic grids.
use super::invalid;
use mandacaru_math::{
    finite, product, spline::Cubic, storage::Precision, Buffer, Context, Real, Result, SpatialGrid,
};
use nalgebra::{Matrix3, Vector3};

pub struct RadialSource {
    pub knots: Buffer<f64>,
    pub values: Buffer<f64>,
    /// The kinetic-energy density of the core a version 4 record stores, on `knots`; sampled in
    /// place of the von Weizsaecker form of `values` when kinetic densities are asked for.
    pub kinetic: Option<Buffer<f64>>,
    pub centers: Buffer<[f64; 3]>,
}
pub fn sample_many(
    ctx: &Context,
    grid: &SpatialGrid,
    sources: &[RadialSource],
    kinetic: bool,
) -> Result<Buffer<f64>> {
    sample_many_in::<f64>(ctx, grid, sources, kinetic)
}

/// [`sample_many`] in the scalar `R`: the splines' curvature is formed in `R` from the stored
/// tables ([`Cubic::new_in`]), each placed value is evaluated in `R` ([`Cubic::value_slope_in`]
/// at the distance, a geometric float64 quantity rounded once) and the images are summed in `R`.
/// For `R = f64` it is `sample_many`.
pub fn sample_many_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    sources: &[RadialSource],
    kinetic: bool,
) -> Result<Buffer<R>> {
    ctx.run(|| {
        let mut total = ctx.allocate::<R>(grid.index.points())?;
        for source in sources {
            let profile = match (&source.kinetic, kinetic) {
                (Some(stored), true) => Cubic::new_in::<R>(
                    ctx,
                    ctx.copy_slice(source.knots.as_slice())?,
                    ctx.copy_slice(stored.as_slice())?,
                )?,
                (_, kinetic) => {
                    let density = Cubic::new_in::<R>(
                        ctx,
                        ctx.copy_slice(source.knots.as_slice())?,
                        ctx.copy_slice(source.values.as_slice())?,
                    )?;
                    if kinetic {
                        core_kinetic_in::<R>(ctx, &density)?
                    } else {
                        density
                    }
                }
            };
            let field = place_in::<R>(ctx, grid, &profile, source.centers.as_slice())?;
            for (to, from) in total.as_mut_slice().iter_mut().zip(field.as_slice()) {
                *to += *from;
            }
        }
        Ok(total)
    })
}

/// Radial von Weizsaecker kinetic density, with the same core-tail floor as
/// the molecular one-center model. The returned spline owns its tables.
pub fn core_kinetic(ctx: &Context, density: &Cubic) -> Result<Cubic> {
    let floor = density
        .values
        .as_slice()
        .iter()
        .map(|v| v.abs())
        .fold(0f64, f64::max)
        * 1e-12;
    let mut values = ctx.allocate::<f64>(density.knots.as_slice().len())?;
    for (to, &r) in values
        .as_mut_slice()
        .iter_mut()
        .zip(density.knots.as_slice())
    {
        let (value, slope) = density.value_slope(r);
        *to = if value > floor {
            slope * slope / (8. * value)
        } else {
            0.
        };
    }
    Cubic::new(ctx, ctx.copy_slice(density.knots.as_slice())?, values)
}

/// [`core_kinetic`] with the density's value and slope, the floor and the quotient formed in the
/// scalar `R` from the spline's float64 tables (each rounded once), and the result's curvature
/// formed in `R` too (float64: [`core_kinetic`] itself).
pub fn core_kinetic_in<R: Real>(ctx: &Context, density: &Cubic) -> Result<Cubic> {
    if R::PRECISION == Precision::Float64 {
        return core_kinetic(ctx, density);
    }
    let narrow = |v: &[f64]| v.iter().map(|x| R::constant(*x)).collect::<Vec<R>>();
    let (x, y, second) = (
        narrow(density.knots.as_slice()),
        narrow(density.values.as_slice()),
        narrow(density.curvature()),
    );
    let floor = y
        .iter()
        .map(|v| v.mag())
        .fold(R::ZERO, |m, v| if v > m { v } else { m })
        * R::constant(1e-12);
    let mut values = ctx.allocate::<f64>(x.len())?;
    for (to, &r) in values.as_mut_slice().iter_mut().zip(&x) {
        let (value, slope) = mandacaru_math::spline::eval_cubic(&x, &y, &second, r);
        *to = if value > floor {
            (slope * slope / (R::constant(8.) * value)).report()
        } else {
            0.
        };
    }
    Cubic::new_in::<R>(ctx, ctx.copy_slice(density.knots.as_slice())?, values)
}

pub fn place(
    ctx: &Context,
    grid: &SpatialGrid,
    radial: &Cubic,
    centers: &[[f64; 3]],
) -> Result<Buffer<f64>> {
    place_by(ctx, grid, radial, centers, &|distance, _| {
        radial.value_slope(distance).0
    })
}

/// [`place`] in the scalar `R` (see [`sample_many_in`]).
pub fn place_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    radial: &Cubic,
    centers: &[[f64; 3]],
) -> Result<Buffer<R>> {
    place_by_support(ctx, grid, radial, centers, None, &|distance, _| {
        radial.value_slope_in::<R>(R::constant(distance)).0
    })
}

/// [`place`] with the sampled quantity `sample(distance, r - center)` in place of the radial
/// value, over the same images and the same support: the placed gradient of a core, for one.
pub fn place_by(
    ctx: &Context,
    grid: &SpatialGrid,
    radial: &Cubic,
    centers: &[[f64; 3]],
    sample: &dyn Fn(f64, [f64; 3]) -> f64,
) -> Result<Buffer<f64>> {
    place_by_support(ctx, grid, radial, centers, None, sample)
}

/// Place a radial field using an explicit cutoff while retaining its complete
/// spline table. This separates the support rule from spline boundary data.
pub fn place_with_support(
    ctx: &Context,
    grid: &SpatialGrid,
    radial: &Cubic,
    centers: &[[f64; 3]],
    support: f64,
) -> Result<Buffer<f64>> {
    place_with_support_by(ctx, grid, radial, centers, support, &|distance, _| {
        radial.value_slope(distance).0
    })
}

/// [`place_with_support`] in the scalar `R` (see [`sample_many_in`]).
pub fn place_with_support_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    radial: &Cubic,
    centers: &[[f64; 3]],
    support: f64,
) -> Result<Buffer<R>> {
    place_with_support_by(ctx, grid, radial, centers, support, &|distance, _| {
        radial.value_slope_in::<R>(R::constant(distance)).0
    })
}

fn place_with_support_by<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    radial: &Cubic,
    centers: &[[f64; 3]],
    support: f64,
    sample: &dyn Fn(f64, [f64; 3]) -> R,
) -> Result<Buffer<R>> {
    let Some(&max_knot) = radial.knots.as_slice().last() else {
        return Err(invalid("radial field table is empty"));
    };
    if !support.is_finite() || support < 0. || support > max_knot {
        return Err(invalid("radial field support is outside its table"));
    }
    place_by_support(ctx, grid, radial, centers, Some(support), sample)
}

fn place_by_support<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    radial: &Cubic,
    centers: &[[f64; 3]],
    explicit_support: Option<f64>,
    sample: &dyn Fn(f64, [f64; 3]) -> R,
) -> Result<Buffer<R>> {
    if radial.knots.as_slice()[0] < 0. {
        return Err(invalid("radial field nodes must be nonnegative"));
    }
    for center in centers {
        finite(center, "radial field centers")?;
    }
    let peak = radial
        .values
        .as_slice()
        .iter()
        .map(|v| v.abs())
        .fold(0f64, f64::max);
    let support = explicit_support.unwrap_or_else(|| {
        radial
            .knots
            .as_slice()
            .iter()
            .zip(radial.values.as_slice())
            .filter_map(|(&r, &v)| (v.abs() > 1e-14 * peak).then_some(r))
            .next_back()
            .unwrap_or(0.)
    });
    let shape = grid.index.shape();
    let origin = Vector3::from(grid.origin);
    let step_inverse = grid
        .step
        .try_inverse()
        .ok_or_else(|| invalid("singular radial placement grid"))?;
    let cell = grid.step
        * Matrix3::from_diagonal(&Vector3::from_fn(|a, _| {
            (shape[a] - usize::from(!grid.periodic)) as f64
        }));
    let inverse = if grid.periodic {
        cell.try_inverse()
            .ok_or_else(|| invalid("singular radial placement cell"))?
    } else {
        Matrix3::identity()
    };
    let midpoint = origin + cell * Vector3::repeat(0.5);
    let radius = (0..8)
        .map(|bits| {
            let corner = Vector3::from_fn(|a, _| if bits & (1 << a) == 0 { -0.5 } else { 0.5 });
            (cell * corner).norm()
        })
        .fold(0f64, f64::max);
    let mut limits = [0i32; 3];
    if grid.periodic {
        for (a, limit) in limits.iter_mut().enumerate() {
            let count = ((support + 2. * radius) * inverse.row(a).norm()).ceil() + 1.;
            if count > i32::MAX as f64 / 2. {
                return Err(mandacaru_math::Error::Overflow);
            }
            *limit = count as i32;
        }
    }
    product(&limits.map(|v| 2 * v as usize + 1))?;
    let mut field = ctx.allocate::<R>(grid.index.points())?;
    if peak == 0. {
        return Ok(field);
    }
    for center in centers {
        let center = if grid.periodic {
            let fractional = inverse * (Vector3::from(*center) - origin);
            origin + cell * fractional.map(|v| v - v.floor())
        } else {
            Vector3::from(*center)
        };
        for i in -limits[0]..=limits[0] {
            for j in -limits[1]..=limits[1] {
                for k in -limits[2]..=limits[2] {
                    let position = center + cell * Vector3::new(i as f64, j as f64, k as f64);
                    if (position - midpoint).norm() > support + radius {
                        continue;
                    }
                    let fractional = step_inverse * (position - origin);
                    let mut lower = [0usize; 3];
                    let mut upper = [0usize; 3];
                    let mut intersects = true;
                    for a in 0..3 {
                        let reach = support * step_inverse.row(a).norm();
                        let low = (fractional[a] - reach - 1e-12).ceil().max(0.);
                        let high = (fractional[a] + reach + 1e-12)
                            .floor()
                            .min((shape[a] - 1) as f64);
                        if high < low {
                            intersects = false;
                            break;
                        }
                        lower[a] = low as usize;
                        upper[a] = high as usize;
                    }
                    if !intersects {
                        continue;
                    }
                    for x in lower[0]..=upper[0] {
                        for y in lower[1]..=upper[1] {
                            for z in lower[2]..=upper[2] {
                                let at = (x * shape[1] + y) * shape[2] + z;
                                let offset = Vector3::from(grid.point(at)) - position;
                                let distance = offset.norm();
                                if distance <= support {
                                    field.as_mut_slice()[at] += sample(distance, offset.into());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(field)
}
