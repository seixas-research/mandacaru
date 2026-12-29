//! Confined pseudo-atomic orbitals of a PAW channel: the generalized radial
//! problem on two uniform grids with a Richardson extrapolation, the cutoff
//! radius that realizes an `energy_shift`, and the orbital tabulated on the
//! dataset's own grid. The potential and the grids are `basis::confinement`.
use super::{invalid, spectrum};
use mandacaru_basis::{
    confinement::grid, confinement::potential, confinement::Potential, confinement::BRACKET_GROWTH,
    confinement::RADIUS_TOLERANCE, confinement::TABLE_FRACTION,
};
use mandacaru_math::{
    product, roots::brent_in, spline::Cubic, units::HARTREE_TO_EV, Buffer, Context, Real, Result,
};
use nalgebra::RealField;

/// One angular-momentum channel of a PAW dataset, as arrays on the dataset grid, in the
/// arithmetic of the run.
#[derive(Clone, Copy)]
pub struct ChannelData<'a, R = f64> {
    /// The dataset's radial grid.
    pub table: &'a [R],
    /// The screened local potential on `table`.
    pub local: &'a [R],
    /// Projectors `p(r)` on `table`, row-major `(rank, table.len())`.
    pub projectors: &'a [R],
    pub rank: usize,
    /// Screened coupling `D` and overlap correction `q`, `(rank, rank)`.
    pub coupling: &'a [R],
    pub overlap: &'a [R],
    /// The channel's bound smooth wave on `table`: the sign reference.
    pub wave: &'a [R],
    pub l: usize,
    /// The channel's cutoff radius.
    pub r_cut: R,
}

/// The channel's splines, built once and evaluated on any uniform grid.
pub struct Prepared<'a, R: Real = f64> {
    data: ChannelData<'a, R>,
    local: Cubic<R>,
    projectors: Vec<Cubic<R>>,
    wave: Cubic<R>,
}

fn spline<R: Real>(ctx: &Context, knots: &[R], values: &[R]) -> Result<Cubic<R>> {
    Cubic::<R>::new(ctx, ctx.copy_slice(knots)?, ctx.copy_slice(values)?)
}

impl<'a, R: Real> Prepared<'a, R> {
    pub fn new(ctx: &Context, data: ChannelData<'a, R>) -> Result<Self> {
        let n = data.table.len();
        if data.local.len() != n
            || data.wave.len() != n
            || data.projectors.len() != product(&[data.rank, n])?
            || data.coupling.len() != product(&[data.rank, data.rank])?
            || data.overlap.len() != product(&[data.rank, data.rank])?
            || !data.r_cut.is_finite_value()
            || data.r_cut <= R::ZERO
        {
            return Err(invalid("invalid PAW channel arrays for a confined orbital"));
        }
        Ok(Self {
            local: spline(ctx, data.table, data.local)?,
            projectors: (0..data.rank)
                .map(|j| spline(ctx, data.table, &data.projectors[j * n..(j + 1) * n]))
                .collect::<Result<_>>()?,
            wave: spline(ctx, data.table, data.wave)?,
            data,
        })
    }
    /// Last point of the dataset grid.
    pub fn table_end(&self) -> R {
        self.data.table.last().copied().unwrap_or(R::ZERO)
    }
    /// The potential (with the centrifugal term) and the `u`-form projectors
    /// `p(r) r` on the nodes `r`.
    pub fn operator_on(&self, ctx: &Context, r: &[R]) -> Result<(Buffer<R>, Buffer<R>)> {
        let n = r.len();
        let l = R::constant(self.data.l as f64);
        let two = R::constant(2.);
        let mut v = ctx.allocate::<R>(n)?;
        let mut p = ctx.allocate::<R>(product(&[self.data.rank, n])?)?;
        for (i, &x) in r.iter().enumerate() {
            v.as_mut_slice()[i] = self.local.value_slope(x).0 + l * (l + R::ONE) / (two * x * x);
        }
        for (j, spline) in self.projectors.iter().enumerate() {
            for (i, &x) in r.iter().enumerate() {
                p.as_mut_slice()[j * n + i] = spline.value_slope(x).0 * x;
            }
        }
        Ok((v, p))
    }
    /// The `state`-th eigenpair of the generalized problem on the uniform
    /// interior nodes `r`, with `extra` added to the potential.
    pub fn solve_on(
        &self,
        ctx: &Context,
        r: &[R],
        extra: Option<&[R]>,
        state: usize,
        vectors: bool,
    ) -> Result<(R, Option<Buffer<R>>)> {
        let (mut v, p) = self.operator_on(ctx, r)?;
        if let Some(extra) = extra {
            for (v, &e) in v.as_mut_slice().iter_mut().zip(extra) {
                *v += e;
            }
        }
        let out = spectrum::eigenpair(
            ctx,
            spectrum::Channel {
                radii: r,
                potential: v.as_slice(),
                projectors: p.as_slice(),
                coupling: self.data.coupling,
                overlap: self.data.overlap,
                rank: self.data.rank,
            },
            state,
            vectors,
        )?;
        Ok((out.energy, out.vector))
    }
    /// `+1` if `u` overlaps the stored bound wave positively on `r`, else `-1`.
    pub fn sign_of(&self, r: &[R], u: &[R]) -> R {
        let y = |i: usize| u[i] * self.wave.value_slope(r[i]).0 * r[i];
        let h = r[1] - r[0];
        let two = R::constant(2.);
        // A float sum starts from negative zero.
        let total = (1..r.len())
            .map(|i| h * (y(i) + y(i - 1)) / two)
            .fold(-R::ZERO, |a, b| a + b);
        if total < R::ZERO {
            -R::ONE
        } else {
            R::ONE
        }
    }
}

fn check_wall<R: Real>(prepared: &Prepared<'_, R>, r_c: R) -> Result<()> {
    if r_c.is_finite_value() && r_c > R::ZERO && r_c < prepared.table_end() {
        Ok(())
    } else {
        Err(invalid(
            "the confinement radius must lie inside the dataset's radial table",
        ))
    }
}

struct Solved<R> {
    r: Vec<R>,
    u: Option<Buffer<R>>,
    energy: R,
}

/// `(4 fine - coarse) / 3`.
fn richardson<R: Real>(fine: R, coarse: R) -> R {
    (R::constant(4.) * fine - coarse) / R::constant(3.)
}

fn solve<R: Real>(
    ctx: &Context,
    prepared: &Prepared<'_, R>,
    r_c: R,
    options: &Potential,
    state: usize,
    vectors: bool,
) -> Result<[Solved<R>; 2]> {
    options.check()?;
    check_wall(prepared, r_c)?;
    let solve_grid = |doubling| -> Result<Solved<R>> {
        let r = grid(r_c, doubling);
        let wall = potential(&r, r_c, options.amplitude, options.inner_fraction);
        let (energy, u) = prepared.solve_on(ctx, &r, Some(&wall), state, vectors)?;
        Ok(Solved { r, u, energy })
    };
    let fine = solve_grid(0)?;
    let coarse = solve_grid(1)?;
    Ok([fine, coarse])
}

/// The `state`-th eigenvalue (Hartree) of the channel confined at `r_c`,
/// Richardson-extrapolated from the two grids.
pub fn energy<R: Real>(
    ctx: &Context,
    prepared: &Prepared<'_, R>,
    r_c: R,
    options: &Potential,
    state: usize,
) -> Result<R> {
    let [fine, coarse] = solve(ctx, prepared, r_c, options, state, false)?;
    Ok(richardson(fine.energy, coarse.energy))
}

/// `(r, u, energy)` of the confined channel's `state`-th eigenstate: `u = r R`
/// on the coarse grid (wall excluded), Richardson-extrapolated pointwise,
/// normalized in the dataset's metric and signed like its bound wave.
pub fn eigenstate<R: Real>(
    ctx: &Context,
    prepared: &Prepared<'_, R>,
    r_c: R,
    options: &Potential,
    state: usize,
) -> Result<(Vec<R>, Vec<R>, R)> {
    let [fine, coarse] = solve(ctx, prepared, r_c, options, state, true)?;
    let signed = |s: &Solved<R>| -> Result<Vec<R>> {
        let u =
            s.u.as_ref()
                .ok_or_else(|| invalid("confined eigenvector was not computed"))?
                .as_slice();
        let sign = prepared.sign_of(&s.r, u);
        Ok(u.iter().map(|&v| sign * v).collect::<Vec<_>>())
    };
    let (u_f, u_c) = (signed(&fine)?, signed(&coarse)?);
    let u = (0..u_c.len())
        .map(|i| richardson(u_f[2 * i + 1], u_c[i]))
        .collect();
    Ok((coarse.r, u, richardson(fine.energy, coarse.energy)))
}

/// Eigenvalue (Hartree) of the channel's free bound state in the dataset's own
/// operator: the confined problem with the wall at the end of the radial table.
pub fn free_energy<R: Real>(ctx: &Context, prepared: &Prepared<'_, R>, state: usize) -> Result<R> {
    energy(
        ctx,
        prepared,
        R::constant(TABLE_FRACTION) * prepared.table_end(),
        &Potential::default(),
        state,
    )
}

/// What the radius search found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Radius<R = f64> {
    /// The cutoff radius (Bohr) realizing the shift.
    Found(R),
    /// The shift would cut into the sphere and `tightest` was set: the tightest
    /// wall the sphere allows.
    Tightest(R),
    /// The shift is too large to reach outside the sphere; the largest usable
    /// shift (eV).
    TooLarge { largest_ev: R },
    /// The shift is too small to reach inside the table (whose reach, Bohr).
    TooSmall { reach: R },
}

/// Cutoff radius at which the channel's eigenvalue lies `shift_ev` above
/// `free` (Hartree): bracketed by an outward scan from the channel's cutoff
/// radius, refined by Brent's method.
pub fn radius<R: Real>(
    ctx: &Context,
    prepared: &Prepared<'_, R>,
    free: R,
    shift_ev: f64,
    options: &Potential,
    tightest: bool,
    state: usize,
) -> Result<Radius<R>> {
    if !(shift_ev.is_finite() && shift_ev > 0.) {
        return Err(invalid(
            "the confinement radius needs a positive energy shift",
        ));
    }
    options.check()?;
    let shift = R::constant(shift_ev) * R::constant(1. / HARTREE_TO_EV);
    let target = free + shift;
    let excess = |r_c: R| Ok(energy(ctx, prepared, r_c, options, state)? - target);
    let mut low = prepared.data.r_cut / R::constant(options.inner_fraction);
    let end = R::constant(TABLE_FRACTION) * prepared.table_end();
    let f_low = excess(low)?;
    if f_low <= R::ZERO {
        return Ok(if tightest {
            Radius::Tightest(low)
        } else {
            Radius::TooLarge {
                largest_ev: (f_low + shift) * R::constant(HARTREE_TO_EV),
            }
        });
    }
    let mut high = low;
    loop {
        high = RealField::min(R::constant(BRACKET_GROWTH) * high, end);
        if excess(high)? < R::ZERO {
            break;
        }
        if high >= end {
            return Ok(Radius::TooSmall { reach: end });
        }
        low = high;
    }
    Ok(Radius::Found(brent_in(
        excess,
        low,
        high,
        R::constant(RADIUS_TOLERANCE),
        R::constant(4.) * R::EPS,
        100,
    )?))
}

/// A confined first zeta on the dataset's grid.
#[derive(Clone, Debug)]
pub struct Orbital<R = f64> {
    pub r_c: R,
    /// Confined eigenvalue (Hartree).
    pub energy: R,
    /// Free eigenvalue (Hartree).
    pub free_energy: R,
    /// `R(r)` on the dataset grid, zero from `r_c` on.
    pub radial: Vec<R>,
}

/// The orbital of the channel confined so that its level lies `shift_ev` above
/// the free one (`free_energy`, or solved when `None`). A shift too large to
/// reach takes the tightest wall; one too small to reach is an error carrying
/// the table's reach.
pub fn orbital<R: Real>(
    ctx: &Context,
    prepared: &Prepared<'_, R>,
    shift_ev: f64,
    options: &Potential,
    state: usize,
    given_free: Option<R>,
) -> Result<std::result::Result<Orbital<R>, R>> {
    let free = match given_free {
        Some(value) => value,
        None => free_energy(ctx, prepared, state)?,
    };
    let r_c = match radius(ctx, prepared, free, shift_ev, options, true, state)? {
        Radius::Found(r) | Radius::Tightest(r) => r,
        Radius::TooSmall { reach } => return Ok(Err(reach)),
        Radius::TooLarge { .. } => unreachable!("the tightest wall was requested"),
    };
    let (r, u, level) = eigenstate(ctx, prepared, r_c, options, state)?;
    // u(0) = u(r_c) = 0 close the table; R = u / r is then regular at the origin.
    let mut knots = Vec::with_capacity(r.len() + 2);
    knots.push(R::ZERO);
    knots.extend_from_slice(&r);
    knots.push(r_c);
    let mut values = Vec::with_capacity(u.len() + 2);
    values.push(R::ZERO);
    values.extend_from_slice(&u);
    values.push(R::ZERO);
    let curve = spline(ctx, &knots, &values)?;
    let radial = prepared
        .data
        .table
        .iter()
        .map(|&x| {
            if x < r_c {
                curve.value_slope(RealField::min(x, r_c)).0 / x
            } else {
                R::ZERO
            }
        })
        .collect();
    Ok(Ok(Orbital {
        r_c,
        energy: level,
        free_energy: free,
        radial,
    }))
}
