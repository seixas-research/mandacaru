//! The exchange-correlation of a spinor molecule on the grid, on the four Pauli channels:
//! LDA, PBE, PBE+rVV10 and the semilocal part of HSE06 through the (b2)
//! reduction layer ([`super::noncollinear_gga`]). The hybrid's one-center spheres take the same
//! layer on their radial fields (`paw::screened_polarization::vector`).
//!
//! The fields are the charge `n` and the magnetization `m = (m_x, m_y, m_z)` on the grid (the
//! smooth core in the charge, as the potential sees it), `[n | m_x | m_y | m_z]`. Their gradients are
//! the molecular nine-point stencil of [`grid_xc::Stencil`] applied to each channel (twelve arrays);
//! the layer turns the sixteen quantities at a point into the energy density and its sixteen
//! partials; the potential of a channel is its partial less the divergence of its three fluxes
//! with the same skew-adjoint stencil, so the potentials are the exact derivative of the discrete
//! energy `E = dv sum_k f~`. The one function [`evaluate`] serves the spinor Fock, the force and
//! the reference of the kernel's derivative gate; [`Kernel`] is the derivative of that potential
//! (the layer's directional derivative along a change of the four channels, through the same
//! stencil) and its second change the second derivative (the third derivative of the energy).
//!
//! rVV10 sees the total density alone (the sum of the two clamped frame densities, `n` wherever
//! both are positive): its energy, potential and flux are evaluated once on it and `|grad|^2`, and
//! carried to the channels.
//!
//! Atomic units: densities in Bohr^-3, potentials in Hartree.
use super::grid_xc::{self, GridReal, RunningSum, Stencil};
use super::{
    functional, invalid,
    noncollinear_gga::{self, Fields, Partials, Semilocal},
    nonlocal,
};
use crate::frame_clamp::{Clamp, DENSITY_NOISE};
use mandacaru_math::{product, Buffer, Context, Result, SpatialGrid};
use nalgebra::RealField;

/// The indicators of the unclamped branches of the frame densities `raw_p`, `raw_m` of a state of
/// charge density `n`: the gradient layer's rule, a value within round-off of zero (a band of
/// `DENSITY_NOISE * |n|`, on either side) keeps its slope (see [`noncollinear_gga`]). A positive
/// value is unclamped under either rule, but a value that is negative within the band is cut under
/// the plain clamp and kept here, so the shares change at those points. The total density `T` they
/// weight is unchanged: it adds the plain positive parts of the frame densities, which differ from
/// the zeroed ones by at most the band.
///
/// The clamp is decided in float64 from the values (`Real::report`), a float64 island of the
/// float32 grid layer (the result is 0 or 1 or a share between, rounded once into `T`).
fn frame_indicators<T: GridReal>(raw_p: T, raw_m: T, n: T) -> (T, T) {
    let noise = DENSITY_NOISE * n.report().abs();
    (
        T::constant(Clamp::of_density(raw_p.report(), noise).indicator()),
        T::constant(Clamp::of_density(raw_m.report(), noise).indicator()),
    )
}

/// The energy and the four Pauli-channel potentials (`[v_0 | v_x | v_y | v_z]`) of a spinor
/// state.
pub struct Evaluation {
    pub energy: f64,
    pub potentials: Buffer<f64>,
}

/// [`Evaluation`] with the fields the energy was evaluated on, for a caller that differentiates
/// the gradients themselves (the crystal stress): `gradients` and `flux` are `[channel][axis][n]`
/// of the four Pauli channels and, with rVV10, a fifth channel, the total density `T` the
/// nonlocal correlation sees and its flux; `None` for LDA.
pub struct Lifted<T = f64> {
    pub energy: T,
    pub potentials: Buffer<T>,
    pub gradients: Option<Buffer<T>>,
    pub flux: Option<Buffer<T>>,
    /// The density `T` and `|grad T|^2` the rVV10 correlation was evaluated on.
    pub nonlocal_source: Option<nonlocal::Source<T>>,
}

/// The total density `T` of the rVV10 block, its gradient and flux (`[axis][n]`).
struct Rvv10Fields<T = f64> {
    slope: Buffer<T>,
    flux: Buffer<T>,
    source: nonlocal::Source<T>,
}

/// The rVV10 correlation of a spinor state: the total density the collinear evaluation sees and
/// its gradient by `op`, its potential carried to the channels of `potentials` (`[4][n]`), and
/// the fields it was evaluated on.
fn rvv10_block<T: GridReal, G: grid_xc::GradientOperator<T>>(
    ctx: &Context,
    grid: &SpatialGrid,
    op: &mut G,
    fields: &[T],
    n: usize,
    b: f64,
    potentials: &mut [T],
) -> Result<(T, Rvv10Fields<T>)> {
    // The nonlocal correlation of the total density the engine's collinear evaluation sees,
    // the sum of the two clamped frame densities `T = max((n + |m|) / 2, 0) + max((n - |m|) / 2,
    // 0)` (`n` wherever both are positive), with `sigma = |grad T|^2` (zero under the weight
    // cutoff). Its potential and flux are those of `T`, carried to the channels by `dT / dn`
    // and `dT / dm`.
    let (mut total, mut sigma) = (ctx.allocate::<T>(n)?, ctx.allocate::<T>(n)?);
    let mut share = ctx.allocate::<T>(2 * n)?;
    let (half, two) = (T::constant(0.5), T::constant(2.));
    for k in 0..n {
        let mu = (1..4)
            .map(|a| fields[a * n + k] * fields[a * n + k])
            .sum::<T>()
            .root();
        let rho = RealField::max(fields[k], T::ZERO);
        let (raw_p, raw_m) = (half * (rho + mu), half * (rho - mu));
        total.as_mut_slice()[k] = RealField::max(raw_p, T::ZERO) + RealField::max(raw_m, T::ZERO);
        let (ind_p, ind_m) = frame_indicators(raw_p, raw_m, fields[k]);
        share.as_mut_slice()[k] = half * (ind_p + ind_m);
        share.as_mut_slice()[n + k] = half * (ind_p - ind_m);
    }
    let mut slope = ctx.allocate::<T>(product(&[3, n])?)?;
    grid_xc::field_gradients(op, total.as_slice(), 1, n, slope.as_mut_slice())?;
    for k in 0..n {
        if total.as_slice()[k] > T::WEIGHT_CUTOFF {
            sigma.as_mut_slice()[k] = (0..3)
                .map(|i| slope.as_slice()[i * n + k] * slope.as_slice()[i * n + k])
                .sum();
        }
    }
    let terms = T::nonlocal(ctx, grid, total.as_slice(), sigma.as_slice(), b)?;
    let mut v_total = ctx.copy_slice(terms.density.as_slice())?;
    let mut total_flux = ctx.allocate::<T>(product(&[3, n])?)?;
    for axis in 0..3 {
        for k in 0..n {
            let weighted = total.as_slice()[k] > T::WEIGHT_CUTOFF;
            total_flux.as_mut_slice()[axis * n + k] = if weighted {
                two * terms.sigma.as_slice()[k] * slope.as_slice()[axis * n + k]
            } else {
                T::ZERO
            };
        }
    }
    let mut work = ctx.allocate::<T>(n)?;
    grid_xc::subtract_divergence(
        op,
        total_flux.as_slice(),
        1,
        n,
        v_total.as_mut_slice(),
        work.as_mut_slice(),
    )?;
    for k in 0..n {
        let v = v_total.as_slice()[k];
        potentials[k] += v * share.as_slice()[k];
        let mu = (1..4)
            .map(|a| fields[a * n + k] * fields[a * n + k])
            .sum::<T>()
            .root();
        if mu > T::ZERO {
            for a in 0..3 {
                potentials[(a + 1) * n + k] +=
                    v * share.as_slice()[n + k] * fields[(a + 1) * n + k] / mu;
            }
        }
    }
    Ok((
        terms.energy,
        Rvv10Fields {
            slope,
            flux: total_flux,
            source: nonlocal::Source {
                density: total,
                sigma,
            },
        },
    ))
}

/// First-order spinor meta-GGA kernel response `(potentials, tau_potentials, flux)`.
pub type SpinorMetaResponse<T = f64> = (Buffer<T>, Buffer<T>, Buffer<T>);

/// Optional cached GGA slopes, flux, and nonlocal rVV10 source.
type PackagedFields<T = f64> = (
    Option<Buffer<T>>,
    Option<Buffer<T>>,
    Option<nonlocal::Source<T>>,
);

/// The gradients and fluxes a caller keeps (four Pauli channels, the rVV10 total density a fifth)
/// and the rVV10 source.
fn package<T: GridReal>(
    ctx: &Context,
    keep: bool,
    slopes: Buffer<T>,
    flux: Buffer<T>,
    nonlocal: Option<Rvv10Fields<T>>,
) -> Result<PackagedFields<T>> {
    Ok(match (keep, nonlocal) {
        (false, _) => (None, None, None),
        (true, None) => (Some(slopes), Some(flux), None),
        (true, Some(rvv10)) => {
            let join = |a: &[T], b: &[T]| -> Result<Buffer<T>> {
                let mut out = ctx.allocate::<T>(a.len() + b.len())?;
                out.as_mut_slice()[..a.len()].copy_from_slice(a);
                out.as_mut_slice()[a.len()..].copy_from_slice(b);
                Ok(out)
            };
            (
                Some(join(slopes.as_slice(), rvv10.slope.as_slice())?),
                Some(join(flux.as_slice(), rvv10.flux.as_slice())?),
                Some(rvv10.source),
            )
        }
    })
}

/// The gradient of every channel of `fields` (`[channel][axis][point]`, twelve arrays).
fn gradients<T: GridReal>(ctx: &Context, grid: &SpatialGrid, fields: &[T]) -> Result<Buffer<T>> {
    let n = grid.index.points();
    let mut out = ctx.allocate::<T>(product(&[12, n])?)?;
    grid_xc::field_gradients(&mut Stencil(grid), fields, 4, n, out.as_mut_slice())?;
    Ok(out)
}

/// `potentials -= div(flux)` per channel with the molecular stencil (the kernel's).
fn subtract_divergence<T: GridReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    potentials: &mut [T],
    flux: &[T],
) -> Result<()> {
    let n = grid.index.points();
    let mut work = ctx.allocate::<T>(n)?;
    grid_xc::subtract_divergence(
        &mut Stencil(grid),
        flux,
        4,
        n,
        potentials,
        work.as_mut_slice(),
    )
}

fn check<T: GridReal>(grid: &SpatialGrid, fields: &[T]) -> Result<usize> {
    let n = grid.index.points();
    if fields.len() != product(&[4, n])? || fields.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the noncollinear exchange-correlation needs four finite Pauli-channel fields",
        ));
    }
    Ok(n)
}

/// The points the grid loop hands to the workers at once: the partials of a block (18 numbers a
/// point) are held until the block is stored, so the loop's own memory stays a few hundred kB.
const BLOCK: usize = 2048;

/// The partials at the points `range`, in point order, on the context's workers
/// ([`Context::map_independent`]: each point is independent and pure, so a point's partials do not
/// depend on which worker took it, and an error is that of the smallest failing point), in the
/// arithmetic of `T` ([`GridReal::noncollinear_point`]): the same reduction, regimes and
/// thresholds as the kernel's [`Kernel`], so the potential and its response agree. At a fully
/// polarized point the minority potential is set by the polarization gap of `T`, and the
/// response's spin-flip block cancels against the reference's exchange splitting only when both
/// are taken with the same gap.
fn evaluate_points<T: GridReal>(
    ctx: &Context,
    point: &Semilocal,
    fields: &[T],
    slopes: &[T],
    n: usize,
    range: std::ops::Range<usize>,
) -> Result<Vec<Partials<T>>> {
    ctx.map_independent(range.len(), |j| {
        T::noncollinear_point(point, &fields_at(fields, slopes, n, range.start + j))
    })
}

/// The exchange-correlation energy and Pauli-channel potentials of the fields `fields`
/// (`[n | m_x | m_y | m_z]`) for the functional `name` (`lda`, `pbe`, `pbe+rvv10`, with the
/// relativistic exchange when `relativistic`).
pub fn evaluate(
    ctx: &Context,
    grid: &SpatialGrid,
    fields: &[f64],
    name: &str,
    relativistic: bool,
) -> Result<Evaluation> {
    let lifted = evaluate_on(
        ctx,
        grid,
        &mut Stencil(grid),
        fields,
        name,
        relativistic,
        false,
    )?;
    Ok(Evaluation {
        energy: lifted.energy,
        potentials: lifted.potentials,
    })
}

/// [`evaluate`] with the gradient operator `op` (the molecular [`Stencil`] or a crystal's
/// spectral derivative); `keep` returns the gradients, the flux and the rVV10 source.
///
/// Written over the real type `T` of the fields: the arrays, the gradients, the sums, the
/// potentials and the point reduction (`noncollinear_gga::evaluate` with the thresholds of `T`,
/// [`GridReal::noncollinear_point`]) are `T`.
pub fn evaluate_on<T: GridReal, G: grid_xc::GradientOperator<T>>(
    ctx: &Context,
    grid: &SpatialGrid,
    op: &mut G,
    fields: &[T],
    name: &str,
    relativistic: bool,
    keep: bool,
) -> Result<Lifted<T>> {
    let n = check(grid, fields)?;
    let definition = functional(name)?;
    if !definition.semilocal.noncollinear() {
        return Err(invalid(
            "the noncollinear exchange-correlation is defined for lda, pbe, pbe+rvv10 and the semilocal part of hse06 (a meta-GGA takes the four-branch layer of noncollinear_meta)",
        ));
    }
    let point = Semilocal::new(name, relativistic)?;
    let gradient = definition.semilocal.gradient();
    let slopes = if gradient {
        let mut out = ctx.allocate::<T>(product(&[12, n])?)?;
        grid_xc::field_gradients(op, fields, 4, n, out.as_mut_slice())?;
        out
    } else {
        ctx.allocate::<T>(0)?
    };
    let mut potentials = ctx.allocate::<T>(product(&[4, n])?)?;
    let mut flux = ctx.allocate::<T>(if gradient { product(&[12, n])? } else { 0 })?;
    let mut sum = RunningSum::<T>::new();
    for first in (0..n).step_by(BLOCK) {
        let last = (first + BLOCK).min(n);
        let outs = evaluate_points(ctx, &point, fields, slopes.as_slice(), n, first..last)?;
        // In point order, as the serial loop: the energy is the same sum whatever the workers.
        for (k, out) in (first..last).zip(&outs) {
            sum.add(out.energy);
            store_in(out, potentials.as_mut_slice(), flux.as_mut_slice(), n, k);
        }
    }
    let mut energy = sum.value() * T::constant(grid.index.dv());
    let mut nonlocal = None;
    if let Some(b) = definition.nonlocal_b {
        let (e, fields_rvv10) =
            rvv10_block(ctx, grid, op, fields, n, b, potentials.as_mut_slice())?;
        energy += e;
        nonlocal = Some(fields_rvv10);
    }
    if gradient {
        let mut work = ctx.allocate::<T>(n)?;
        grid_xc::subtract_divergence(
            op,
            flux.as_slice(),
            4,
            n,
            potentials.as_mut_slice(),
            work.as_mut_slice(),
        )?;
    }
    let (gradients, flux, nonlocal_source) =
        package(ctx, keep && gradient, slopes, flux, nonlocal)?;
    Ok(Lifted {
        energy,
        potentials,
        gradients,
        flux,
        nonlocal_source,
    })
}

/// The meta-GGA lift's result: the energy, the four charge-and-magnetization potentials
/// (`[v_0 | v_m]`, the flux divergence subtracted when asked), the four kinetic potentials
/// (`[v_tau0 | v_T]`), and the Pauli gradients and fluxes (`[channel][axis][n]`; the rVV10 total
/// density a fifth channel) with the rVV10 source.
pub struct MetaLifted<T = f64> {
    pub energy: T,
    pub potentials: Buffer<T>,
    pub kinetic: Buffer<T>,
    pub gradients: Buffer<T>,
    pub flux: Buffer<T>,
    pub nonlocal_source: Option<nonlocal::Source<T>>,
}

/// The noncollinear meta-GGA (r2SCAN, r2SCAN+rVV10) on the Pauli fields `fields` (`[n | m]`) and
/// kinetic densities `tau` (`[tau_0 | T]`), the four-branch reduction of
/// [`super::noncollinear_meta`]. The channel gradients are `supplied`
/// (`[channel][axis][n]`, the molecule's product rule) or taken by `op` (a crystal's spectral
/// derivative). With `divergence` the potentials take `- div flux` by `op`; without it the caller
/// contracts the returned flux (the molecule's orbital-product gradients). The rVV10 part is the
/// GGA lift's: the total density, its gradient and divergence by `op`.
///
/// Written over the real type `T` as [`evaluate_on`] is; the four-branch point reduction
/// (`noncollinear_meta::evaluate`) runs in `T` as well.
pub fn evaluate_meta_on<T: GridReal, G: grid_xc::GradientOperator<T>>(
    ctx: &Context,
    grid: &SpatialGrid,
    op: &mut G,
    (fields, tau, supplied): (&[T], &[T], Option<&[T]>),
    name: &str,
    (relativistic, divergence): (bool, bool),
) -> Result<MetaLifted<T>> {
    let n = check(grid, fields)?;
    let definition = functional(name)?;
    if !definition.semilocal.meta() {
        return Err(invalid(
            "the noncollinear meta-GGA lift is defined for r2scan and r2scan+rvv10",
        ));
    }
    if tau.len() != 4 * n || tau.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the noncollinear meta-GGA needs four finite kinetic channels",
        ));
    }
    let slopes = match supplied {
        Some(given) => {
            if given.len() != 12 * n || given.iter().any(|v| !v.is_finite_value()) {
                return Err(invalid(
                    "the supplied Pauli gradients are four channels of three finite axes",
                ));
            }
            ctx.copy_slice(given)?
        }
        None => {
            let mut out = ctx.allocate::<T>(product(&[12, n])?)?;
            grid_xc::field_gradients(op, fields, 4, n, out.as_mut_slice())?;
            out
        }
    };
    let mut potentials = ctx.allocate::<T>(product(&[4, n])?)?;
    let mut kinetic = ctx.allocate::<T>(product(&[4, n])?)?;
    let mut flux = ctx.allocate::<T>(product(&[12, n])?)?;
    let mut sum = RunningSum::<T>::new();
    let slope = slopes.as_slice();
    for first in (0..n).step_by(BLOCK) {
        let last = (first + BLOCK).min(n);
        let outs = ctx.map_independent(last - first, |j| {
            let point = meta_point(fields, tau, slope, n, first + j);
            super::noncollinear_meta::evaluate(
                &super::noncollinear_meta::R2scanRelativistic(relativistic),
                &point,
            )
        })?;
        // In point order, as the serial loop: the energy is the same sum whatever the workers.
        for (k, out) in (first..last).zip(&outs) {
            sum.add(out.energy);
            potentials.as_mut_slice()[k] = out.n;
            kinetic.as_mut_slice()[k] = out.tau;
            for a in 0..3 {
                potentials.as_mut_slice()[(a + 1) * n + k] = out.m[a];
                kinetic.as_mut_slice()[(a + 1) * n + k] = out.t[a];
            }
            for i in 0..3 {
                flux.as_mut_slice()[i * n + k] = out.flux_n[i];
                for a in 0..3 {
                    flux.as_mut_slice()[((a + 1) * 3 + i) * n + k] = out.flux_m[i][a];
                }
            }
        }
    }
    let mut energy = sum.value() * T::constant(grid.index.dv());
    let mut nonlocal = None;
    if let Some(b) = definition.nonlocal_b {
        let (e, fields_rvv10) =
            rvv10_block(ctx, grid, op, fields, n, b, potentials.as_mut_slice())?;
        energy += e;
        nonlocal = Some(fields_rvv10);
    }
    if divergence {
        let mut work = ctx.allocate::<T>(n)?;
        grid_xc::subtract_divergence(
            op,
            flux.as_slice(),
            4,
            n,
            potentials.as_mut_slice(),
            work.as_mut_slice(),
        )?;
    }
    let (gradients, flux, nonlocal_source) = package(ctx, true, slopes, flux, nonlocal)?;
    let (Some(gradients), Some(flux)) = (gradients, flux) else {
        return Err(mandacaru_math::Error::Invalid(
            "missing meta-GGA gradient buffers".into(),
        ));
    };
    Ok(MetaLifted {
        energy,
        potentials,
        kinetic,
        gradients,
        flux,
        nonlocal_source,
    })
}

/// The kernel of the noncollinear meta-GGA of [`evaluate_meta_on`] at one reference: per point,
/// the twenty-by-twenty matrix of second partials of the energy density
/// ([`super::noncollinear_meta::hessian`]), applied to a change of the twenty quantities (the four
/// Pauli fields, their twelve gradients and the four kinetic channels). It carries the local part
/// only: the caller contracts the changed potentials, kinetic potentials and fluxes as the SCF
/// contracts its own (the molecule's orbital products), and adds the Hartree term.
pub struct SpinorMetaKernel<T: GridReal = f64> {
    points: usize,
    /// Whether the reference is Kramers-unpolarized (its magnetization is roundoff).
    unpolarized: bool,
    /// Whether the reference has no minority spin at any point of appreciable density.
    polarized: bool,
    relativistic: bool,
    /// Ground-state Pauli fields (`4 n`), kinetic densities (`4 n`), and gradients (`12 n`), kept
    /// for [`Self::second_change`].
    fields: Buffer<T>,
    tau: Buffer<T>,
    slopes: Buffer<T>,
    /// `[point][210]`: the upper triangle of each point's matrix, row-major.
    packed: Buffer<T>,
    /// The rVV10 nonlocal correlation kernel (`r2scan+rvv10`).
    nonlocal: Option<Rvv10Kernel<T>>,
}

/// The entries of the upper triangle of a symmetric 20 x 20 matrix.
const META_PACKED: usize = 210;

fn meta_index(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 20 - a * (a + 1) / 2 + b
}

/// Whether the Pauli fields `fields` (`[n | m]`) carry a magnetization of round-off size only:
/// `max |m| <= bound max |n|` with the bound of [`crate::xc_kernel::unpolarized_bound`].
fn unpolarized_fields<T: GridReal>(fields: &[T], n: usize) -> bool {
    let largest = fields[..n]
        .iter()
        .fold(T::ZERO, |a, v| RealField::max(a, v.mag()));
    let norm = (0..n)
        .map(|k| (1..4).map(|a| fields[a * n + k].powi(2)).sum::<T>().sqrt())
        .fold(T::ZERO, RealField::max);
    norm <= crate::xc_kernel::unpolarized_bound::<T>() * largest
}

impl<T: GridReal> SpinorMetaKernel<T> {
    /// The kernel at the reference `fields` (`[n | m]`, the core in the charge), `tau`
    /// (`[tau_0 | T]`, the core's in `tau_0`) and the Pauli gradients `slopes`
    /// (`[channel][axis][n]`), with `nonlocal_b` for `r2scan+rvv10`.
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        fields: &[T],
        tau: &[T],
        slopes: &[T],
        nonlocal_b: Option<f64>,
    ) -> Result<Self> {
        Self::new_relativistic(ctx, grid, fields, tau, slopes, nonlocal_b, false)
    }

    pub fn new_relativistic(
        ctx: &Context,
        grid: &SpatialGrid,
        fields: &[T],
        tau: &[T],
        slopes: &[T],
        nonlocal_b: Option<f64>,
        relativistic: bool,
    ) -> Result<Self> {
        let n = check(grid, fields)?;
        if tau.len() != 4 * n || slopes.len() != 12 * n {
            return Err(invalid(
                "the noncollinear meta-GGA kernel needs four kinetic channels and twelve gradients",
            ));
        }
        let unpolarized = unpolarized_fields(fields, n);
        let polarized = (0..n).all(|k| {
            fields[k] <= T::constant(1e-6)
                || super::noncollinear_meta::fully_polarized_moment(&meta_point(
                    fields, tau, slopes, n, k,
                ))
                .is_some()
        });
        let mut packed = ctx.allocate::<T>(product(&[n, META_PACKED])?)?;
        for first in (0..n).step_by(BLOCK) {
            let last = (first + BLOCK).min(n);
            let blocks = ctx.map_independent(last - first, |j| {
                let k = first + j;
                let point = meta_point(fields, tau, slopes, n, k);
                let h = super::noncollinear_meta::hessian(
                    &super::noncollinear_meta::R2scanRelativistic(relativistic),
                    &point,
                )?;
                let mut row = [T::ZERO; META_PACKED];
                for i in 0..20 {
                    for j in i..20 {
                        row[meta_index(i, j)] = h[i][j];
                    }
                }
                Ok(row)
            })?;
            for (k, row) in (first..last).zip(&blocks) {
                packed.as_mut_slice()[k * META_PACKED..(k + 1) * META_PACKED].copy_from_slice(row);
            }
        }
        let nonlocal = nonlocal_b
            .map(|b| Rvv10Kernel::new(ctx, grid, fields, n, b))
            .transpose()?;
        Ok(Self {
            points: n,
            unpolarized,
            polarized,
            relativistic,
            fields: ctx.copy_slice(fields)?,
            tau: ctx.copy_slice(tau)?,
            slopes: ctx.copy_slice(slopes)?,
            packed,
            nonlocal,
        })
    }

    pub fn points(&self) -> usize {
        self.points
    }

    /// Whether the reference is Kramers-unpolarized (its magnetization is roundoff).
    pub fn unpolarized(&self) -> bool {
        self.unpolarized
    }

    /// The changes of the potentials (`[v_0 | v_m]`), kinetic potentials (`[v_tau0 | v_T]`) and
    /// Pauli fluxes (`[channel][axis][n]`) along the change of the fields `dfields`, kinetic
    /// channels `dtau` and Pauli gradients `dslopes` (the same layouts).
    pub fn apply(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        dfields: &[T],
        dtau: &[T],
        dslopes: &[T],
    ) -> Result<SpinorMetaResponse<T>> {
        let n = self.points;
        if dfields.len() != 4 * n || dtau.len() != 4 * n || dslopes.len() != 12 * n {
            return Err(invalid(
                "the noncollinear meta-GGA kernel and its change disagree in size",
            ));
        }
        let mut potentials = ctx.allocate::<T>(product(&[4, n])?)?;
        let mut kinetic = ctx.allocate::<T>(product(&[4, n])?)?;
        let mut flux = ctx.allocate::<T>(product(&[12, n])?)?;
        for k in 0..n {
            let change = meta_point(dfields, dtau, dslopes, n, k).to_array();
            let row = &self.packed.as_slice()[k * META_PACKED..(k + 1) * META_PACKED];
            let out: [T; 20] =
                std::array::from_fn(|i| (0..20).map(|j| row[meta_index(i, j)] * change[j]).sum());
            let p = super::noncollinear_meta::MetaFields::from_array(out);
            potentials.as_mut_slice()[k] = p.n;
            kinetic.as_mut_slice()[k] = p.tau;
            for a in 0..3 {
                potentials.as_mut_slice()[(a + 1) * n + k] = p.m[a];
                kinetic.as_mut_slice()[(a + 1) * n + k] = p.t[a];
            }
            for i in 0..3 {
                flux.as_mut_slice()[i * n + k] = p.grad_n[i];
                for a in 0..3 {
                    flux.as_mut_slice()[((a + 1) * 3 + i) * n + k] = p.grad_m[i][a];
                }
            }
        }
        if let Some(nl) = &self.nonlocal {
            nl.apply(ctx, grid, n, dfields, potentials.as_mut_slice())?;
        }
        Ok((potentials, kinetic, flux))
    }

    /// Half the second change (`t^2` coefficient) of `(potentials, kinetic, flux)` along the curve
    /// `(fields + t dfields, tau + t dtau + t^2 tau2, slopes + t dslopes)` (plus rVV10 when
    /// configured): the third-order response needed for spinor meta-GGA excited-state forces.
    pub fn second_change(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        dfields: &[T],
        dtau: &[T],
        dslopes: &[T],
        tau2: &[T],
    ) -> Result<SpinorMetaResponse<T>> {
        let n = self.points;
        if dfields.len() != 4 * n
            || dtau.len() != 4 * n
            || dslopes.len() != 12 * n
            || tau2.len() != 4 * n
        {
            return Err(invalid(
                "the noncollinear meta-GGA second change disagrees with the grid",
            ));
        }
        let mut potentials = ctx.allocate::<T>(product(&[4, n])?)?;
        let mut kinetic = ctx.allocate::<T>(product(&[4, n])?)?;
        let mut flux = ctx.allocate::<T>(product(&[12, n])?)?;
        let (f0, t0, s0) = (
            self.fields.as_slice(),
            self.tau.as_slice(),
            self.slopes.as_slice(),
        );
        for first in (0..n).step_by(BLOCK) {
            let last = (first + BLOCK).min(n);
            let outs = ctx.map_independent(last - first, |j| {
                let k = first + j;
                let base = meta_point(f0, t0, s0, n, k);
                let delta = meta_point(dfields, dtau, dslopes, n, k);
                let curv = [tau2[k], tau2[n + k], tau2[2 * n + k], tau2[3 * n + k]];
                let f = super::noncollinear_meta::R2scanRelativistic(self.relativistic);
                if self.polarized {
                    if let Some(p) = super::noncollinear_meta::second_change_fully_polarized(
                        &f, &base, &delta, curv,
                    )? {
                        return Ok(p);
                    }
                }
                super::noncollinear_meta::second_change(&f, &base, &delta, curv)
            })?;
            for (k, p) in (first..last).zip(&outs) {
                potentials.as_mut_slice()[k] = p.n;
                kinetic.as_mut_slice()[k] = p.tau;
                for a in 0..3 {
                    potentials.as_mut_slice()[(a + 1) * n + k] = p.m[a];
                    kinetic.as_mut_slice()[(a + 1) * n + k] = p.t[a];
                }
                for i in 0..3 {
                    flux.as_mut_slice()[i * n + k] = p.flux_n[i];
                    for a in 0..3 {
                        flux.as_mut_slice()[((a + 1) * 3 + i) * n + k] = p.flux_m[i][a];
                    }
                }
            }
        }
        if let Some(nl) = &self.nonlocal {
            nl.second_change(ctx, grid, n, dfields, potentials.as_mut_slice())?;
        }
        Ok((potentials, kinetic, flux))
    }
}

/// The twenty quantities at point `k` of the Pauli layouts.
fn meta_point<T: GridReal>(
    fields: &[T],
    tau: &[T],
    slopes: &[T],
    n: usize,
    k: usize,
) -> super::noncollinear_meta::MetaFields<T> {
    let at = |c: usize, i: usize| slopes[(c * 3 + i) * n + k];
    super::noncollinear_meta::MetaFields {
        n: fields[k],
        m: std::array::from_fn(|a| fields[(a + 1) * n + k]),
        grad_n: std::array::from_fn(|i| at(0, i)),
        grad_m: std::array::from_fn(|i| std::array::from_fn(|a| at(a + 1, i))),
        tau: tau[k],
        t: std::array::from_fn(|a| tau[(a + 1) * n + k]),
    }
}

/// The rVV10 nonlocal part of [`Kernel`] and [`SpinorMetaKernel`]: the reference on the ground
/// state's clamped total density `T(n, |m|)`, its chain-rule shares `[share_n | share_m]`, and
/// (when any point has `share_m != 0`) the ground-state potential `v_total` and magnetization
/// `magnetization` for the transverse curvature term.
struct Rvv10Kernel<T: GridReal = f64> {
    /// The response reference of the rVV10 correlation, held in float64 whatever `T` (its
    /// kernel's dual-number derivatives are float64: [`nonlocal::Reference`], as the collinear
    /// response's rVV10 reference).
    reference: nonlocal::Reference,
    share: Buffer<T>,
    v_total: Buffer<T>,
    magnetization: Buffer<T>,
}

/// `|m|` at point `k` of the magnetization `mag` (`[m_x | m_y | m_z]`).
fn magnitude<T: GridReal>(mag: &[T], n: usize, k: usize) -> ([T; 3], T) {
    let m = [mag[k], mag[n + k], mag[2 * n + k]];
    (m, (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt())
}

impl<T: GridReal> Rvv10Kernel<T> {
    fn new(ctx: &Context, grid: &SpatialGrid, fields: &[T], n: usize, b: f64) -> Result<Self> {
        let half = T::constant(0.5);
        let mut total = ctx.allocate::<f64>(n)?;
        let mut share = ctx.allocate::<T>(2 * n)?;
        let mut any_clamped = false;
        for k in 0..n {
            let mu = (1..4).map(|a| fields[a * n + k].powi(2)).sum::<T>().sqrt();
            let rho = RealField::max(fields[k], T::ZERO);
            let (raw_p, raw_m) = (half * (rho + mu), half * (rho - mu));
            total.as_mut_slice()[k] =
                (RealField::max(raw_p, T::ZERO) + RealField::max(raw_m, T::ZERO)).report();
            let (ind_p, ind_m) = frame_indicators(raw_p, raw_m, fields[k]);
            share.as_mut_slice()[k] = half * (ind_p + ind_m);
            let sm = half * (ind_p - ind_m);
            share.as_mut_slice()[n + k] = sm;
            if sm != T::ZERO {
                any_clamped = true;
            }
        }
        let opts = nonlocal::Options {
            b,
            ..Default::default()
        };
        let nl_ref =
            nonlocal::Reference::new(ctx, grid, &mut Stencil(grid), total.as_slice(), opts)?;
        let (v_total, magnetization) = if any_clamped {
            let terms = nonlocal::evaluate(
                ctx,
                grid,
                nl_ref.total.as_slice(),
                nl_ref.sigma.as_slice(),
                opts,
            )?;
            let mut vt = ctx.copy_slice(terms.density.as_slice())?;
            let mut total_flux = ctx.allocate::<f64>(product(&[3, n])?)?;
            for axis in 0..3 {
                for k in 0..n {
                    if nl_ref.total.as_slice()[k] > noncollinear_gga::WEIGHT_CUTOFF {
                        total_flux.as_mut_slice()[axis * n + k] = 2.
                            * terms.sigma.as_slice()[k]
                            * nl_ref.gradient.as_slice()[axis * n + k];
                    }
                }
            }
            let mut work = ctx.allocate::<f64>(n)?;
            grid_xc::subtract_divergence(
                &mut Stencil(grid),
                total_flux.as_slice(),
                1,
                n,
                vt.as_mut_slice(),
                work.as_mut_slice(),
            )?;
            let mut rounded = ctx.allocate::<T>(n)?;
            for (r, v) in rounded.as_mut_slice().iter_mut().zip(vt.as_slice()) {
                *r = T::constant(*v);
            }
            (rounded, ctx.copy_slice(&fields[n..4 * n])?)
        } else {
            (ctx.allocate::<T>(0)?, ctx.allocate::<T>(0)?)
        };
        Ok(Self {
            reference: nl_ref,
            share,
            v_total,
            magnetization,
        })
    }

    /// `values` read into the float64 reference's lane.
    fn wide(ctx: &Context, values: &[T]) -> Result<Buffer<f64>> {
        let mut out = ctx.allocate::<f64>(values.len())?;
        for (o, v) in out.as_mut_slice().iter_mut().zip(values) {
            *o = v.report();
        }
        Ok(out)
    }

    fn apply(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        n: usize,
        delta: &[T],
        out: &mut [T],
    ) -> Result<()> {
        let mut d_total = ctx.allocate::<T>(n)?;
        let share = self.share.as_slice();
        let mag = self.magnetization.as_slice();
        for k in 0..n {
            let mut dt = share[k] * delta[k];
            let sm = share[n + k];
            if sm != T::ZERO {
                let (m, mu) = magnitude(mag, n, k);
                if mu > T::ZERO {
                    dt += sm
                        * (m[0] * delta[n + k] + m[1] * delta[2 * n + k] + m[2] * delta[3 * n + k])
                        / mu;
                }
            }
            d_total.as_mut_slice()[k] = dt;
        }
        let any_nonzero = d_total.as_slice().iter().any(|&v| v != T::ZERO);
        if !any_nonzero && self.v_total.as_slice().is_empty() {
            return Ok(());
        }
        let dv_buf = if any_nonzero {
            Some(self.reference.potential_change(
                ctx,
                grid,
                &mut Stencil(grid),
                Self::wide(ctx, d_total.as_slice())?.as_slice(),
            )?)
        } else {
            None
        };
        let dv = dv_buf.as_ref().map(|b| b.as_slice());
        let vt = self.v_total.as_slice();
        for k in 0..n {
            let dvk = dv.map_or(T::ZERO, |s| T::constant(s[k]));
            out[k] += dvk * share[k];
            let sm = share[n + k];
            if sm != T::ZERO {
                let (m, mu) = magnitude(mag, n, k);
                if mu > T::ZERO {
                    let m_hat = [m[0] / mu, m[1] / mu, m[2] / mu];
                    let dm = [delta[n + k], delta[2 * n + k], delta[3 * n + k]];
                    let m_dot_dm = m_hat[0] * dm[0] + m_hat[1] * dm[1] + m_hat[2] * dm[2];
                    let v0 = vt[k];
                    for a in 0..3 {
                        out[(a + 1) * n + k] +=
                            dvk * sm * m_hat[a] + v0 * sm * (dm[a] - m_hat[a] * m_dot_dm) / mu;
                    }
                }
            }
        }
        Ok(())
    }

    fn second_change(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        n: usize,
        delta: &[T],
        out: &mut [T],
    ) -> Result<()> {
        let half = T::constant(0.5);
        let any_clamped = !self.v_total.as_slice().is_empty();
        let share = self.share.as_slice();
        let mag = self.magnetization.as_slice();
        let mut t1 = ctx.allocate::<T>(n)?;
        let mut t2 = if any_clamped {
            Some(ctx.allocate::<T>(n)?)
        } else {
            None
        };
        for k in 0..n {
            let mut dt1 = share[k] * delta[k];
            let sm = share[n + k];
            if sm != T::ZERO {
                let (m, mu) = magnitude(mag, n, k);
                if mu > T::ZERO {
                    let dm = [delta[n + k], delta[2 * n + k], delta[3 * n + k]];
                    let mu1 = (m[0] * dm[0] + m[1] * dm[1] + m[2] * dm[2]) / mu;
                    let dm2 = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2];
                    let mu2 = half * (dm2 - mu1 * mu1) / mu;
                    dt1 += sm * mu1;
                    if let Some(t2) = t2.as_mut() {
                        t2.as_mut_slice()[k] = sm * mu2;
                    }
                }
            }
            t1.as_mut_slice()[k] = dt1;
        }
        let any_nonzero = t1.as_slice().iter().any(|&v| v != T::ZERO)
            || t2
                .as_ref()
                .is_some_and(|b| b.as_slice().iter().any(|&v| v != T::ZERO));
        if !any_nonzero && !any_clamped {
            return Ok(());
        }
        let (dv1_buf, dv2_buf) = if any_nonzero {
            let wide_t2 = t2
                .as_ref()
                .map(|b| Self::wide(ctx, b.as_slice()))
                .transpose()?;
            let (dv1, dv2) = self.reference.second_change(
                ctx,
                grid,
                &mut Stencil(grid),
                Self::wide(ctx, t1.as_slice())?.as_slice(),
                wide_t2.as_ref().map(|b| b.as_slice()),
            )?;
            (Some(dv1), Some(dv2))
        } else {
            (None, None)
        };
        let dv1 = dv1_buf.as_ref().map(|b| b.as_slice());
        let dv2 = dv2_buf.as_ref().map(|b| b.as_slice());
        let vt = self.v_total.as_slice();
        for k in 0..n {
            let v1k = dv1.map_or(T::ZERO, |s| T::constant(s[k]));
            let v2k = dv2.map_or(T::ZERO, |s| T::constant(s[k]));
            out[k] += v2k * share[k];
            let sm = share[n + k];
            if sm != T::ZERO {
                let (m, mu) = magnitude(mag, n, k);
                if mu > T::ZERO {
                    let dm = [delta[n + k], delta[2 * n + k], delta[3 * n + k]];
                    let m_hat = [m[0] / mu, m[1] / mu, m[2] / mu];
                    let mu1 = m_hat[0] * dm[0] + m_hat[1] * dm[1] + m_hat[2] * dm[2];
                    let dm2 = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2];
                    let mu2 = half * (dm2 - mu1 * mu1) / mu;
                    // Taylor series of v(t) * (m + t dm) / mu(t) to order t^2.
                    let inv0 = T::ONE / mu;
                    let inv1 = -mu1 * inv0 * inv0;
                    let inv2 = (mu1 * mu1 * inv0 - mu2) * inv0 * inv0;
                    let v0 = vt[k];
                    for a in 0..3 {
                        // u(t) = (m_a + t dm_a) / mu(t)
                        let u0 = m[a] * inv0;
                        let u1 = m[a] * inv1 + dm[a] * inv0;
                        let u2 = m[a] * inv2 + dm[a] * inv1;
                        out[(a + 1) * n + k] += sm * (v2k * u0 + v1k * u1 + v0 * u2);
                    }
                }
            }
        }
        Ok(())
    }
}

/// The kernel of the noncollinear semilocal potential of [`evaluate`] at one reference: the
/// derivative of the four Pauli-channel potentials along a change of the four channels, and the
/// second change (the `t^2` coefficient of the potentials at `fields + t change`). LDA, PBE,
/// PBE+rVV10 and the semilocal part of HSE06 (the spheres' polarization and the exact exchange of
/// the hybrid are not part of it).
pub struct Kernel<T: GridReal = f64> {
    point: Semilocal,
    gradient: bool,
    points: usize,
    /// `[point][16]`: the reference's sixteen quantities ([`Fields::to_array`]).
    reference: Buffer<T>,
    /// The point function's Hessians at the reference, point after point
    /// ([`noncollinear_gga::record`]): a kernel applied to many changes takes them once.
    tape: Buffer<T>,
    /// The start of each point's calls in `tape` (`points + 1` entries).
    starts: Vec<usize>,
    /// The rVV10 nonlocal correlation kernel (`pbe+rvv10`).
    nonlocal: Option<Rvv10Kernel<T>>,
}

/// The sixteen quantities at point `k` in the real type of the fields (the kernel's point
/// reduction runs in `T`, with the float32 thresholds of [`GridReal`] at float32).
fn fields_at<T: GridReal>(fields: &[T], slopes: &[T], n: usize, k: usize) -> Fields<T> {
    let slope = |c: usize, axis: usize| {
        if slopes.is_empty() {
            T::ZERO
        } else {
            slopes[(c * 3 + axis) * n + k]
        }
    };
    Fields {
        n: fields[k],
        m: std::array::from_fn(|a| fields[(a + 1) * n + k]),
        grad_n: std::array::from_fn(|i| slope(0, i)),
        grad_m: std::array::from_fn(|i| std::array::from_fn(|a| slope(a + 1, i))),
    }
}

/// Writes the partials of point `k` into the potential and flux arrays (`[channel][axis][n]`).
fn store_in<T: GridReal>(
    out: &Partials<T>,
    potentials: &mut [T],
    flux: &mut [T],
    n: usize,
    k: usize,
) {
    potentials[k] = out.n;
    for a in 0..3 {
        potentials[(a + 1) * n + k] = out.m[a];
    }
    if flux.is_empty() {
        return;
    }
    for i in 0..3 {
        flux[i * n + k] = out.flux_n[i];
        for a in 0..3 {
            flux[((a + 1) * 3 + i) * n + k] = out.flux_m[i][a];
        }
    }
}

impl<T: GridReal> Kernel<T> {
    /// The kernel of the functional `name` at `fields` (`[n | m_x | m_y | m_z]`, the smooth core
    /// in the charge as the potential sees it).
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        fields: &[T],
        name: &str,
        relativistic: bool,
    ) -> Result<Self> {
        let n = check(grid, fields)?;
        let definition = functional(name)?;
        if !definition.semilocal.noncollinear() {
            return Err(invalid(
                "the noncollinear kernel is defined for lda, pbe, pbe+rvv10 and the semilocal part of hse06",
            ));
        }
        let point = Semilocal::new(name, relativistic)?;
        let gradient = definition.semilocal.gradient();
        let slopes = if gradient {
            gradients(ctx, grid, fields)?
        } else {
            ctx.allocate::<T>(0)?
        };
        let mut reference = ctx.allocate::<T>(product(&[n, 16])?)?;
        let mut recorded = Vec::new();
        let mut starts = Vec::with_capacity(n + 1);
        starts.push(0);
        let slopes_slice = slopes.as_slice();
        for first in (0..n).step_by(BLOCK) {
            let last = (first + BLOCK).min(n);
            let chunk = ctx.map_independent(last - first, |j| {
                let k = first + j;
                let at = fields_at(fields, slopes_slice, n, k);
                let tape = T::noncollinear_record(&point, &at)?;
                Ok((at.to_array(), tape))
            })?;
            for (j, (arr, tape)) in chunk.into_iter().enumerate() {
                let k = first + j;
                reference.as_mut_slice()[k * 16..(k + 1) * 16].copy_from_slice(&arr);
                recorded.extend(tape);
                starts.push(recorded.len());
            }
        }
        let nonlocal = definition
            .nonlocal_b
            .map(|b| Rvv10Kernel::new(ctx, grid, fields, n, b))
            .transpose()?;
        Ok(Self {
            point,
            gradient,
            points: n,
            reference,
            tape: ctx.copy_slice(&recorded)?,
            starts,
            nonlocal,
        })
    }

    pub fn points(&self) -> usize {
        self.points
    }

    /// The change of the four potentials `out` (`4 x points`) along `delta` (`4 x points`).
    pub fn apply(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        delta: &[T],
        out: &mut [T],
    ) -> Result<()> {
        let n = check_change(grid, self.points, delta)?;
        if out.len() != 4 * n {
            return Err(invalid(
                "the noncollinear kernel and its change disagree in size",
            ));
        }
        let slopes = self.slopes_of(ctx, grid, delta)?;
        let mut flux = ctx.allocate::<T>(if self.gradient { product(&[12, n])? } else { 0 })?;
        let slopes_slice = slopes.as_slice();
        let point = &self.point;
        let refs = self.reference.as_slice();
        let starts = self.starts.as_slice();
        let tape_all = self.tape.as_slice();
        for first in (0..n).step_by(BLOCK) {
            let last = (first + BLOCK).min(n);
            let chunk = ctx.map_independent(last - first, |j| {
                let k = first + j;
                let (at, change) = ref_and_change(refs, delta, slopes_slice, n, k);
                let tape = &tape_all[starts[k]..starts[k + 1]];
                T::noncollinear_slope(point, tape, &at, &change)
            })?;
            for (j, slope) in chunk.iter().enumerate() {
                store_in(slope, out, flux.as_mut_slice(), n, first + j);
            }
        }
        if self.gradient {
            subtract_divergence(ctx, grid, out, flux.as_slice())?;
        }
        if let Some(nl) = &self.nonlocal {
            nl.apply(ctx, grid, n, delta, out)?;
        }
        Ok(())
    }

    /// Half the second change of the four potentials along `delta`: the `t^2` coefficient of
    /// `(v_0, v_x, v_y, v_z)` at `fields + t delta` (`d^2 v / dt^2 = 2 out`), the derivative of
    /// [`Self::apply`] along the reference.
    pub fn second_change(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        delta: &[T],
    ) -> Result<Buffer<T>> {
        let n = check_change(grid, self.points, delta)?;
        let slopes = self.slopes_of(ctx, grid, delta)?;
        let mut out = ctx.allocate::<T>(product(&[4, n])?)?;
        let mut flux = ctx.allocate::<T>(if self.gradient { product(&[12, n])? } else { 0 })?;
        let slopes_slice = slopes.as_slice();
        let point = &self.point;
        let refs = self.reference.as_slice();
        for first in (0..n).step_by(BLOCK) {
            let last = (first + BLOCK).min(n);
            let chunk = ctx.map_independent(last - first, |j| {
                let k = first + j;
                let (at, change) = ref_and_change(refs, delta, slopes_slice, n, k);
                T::noncollinear_second(point, &at, &change)
            })?;
            for (j, second) in chunk.iter().enumerate() {
                store_in(
                    second,
                    out.as_mut_slice(),
                    flux.as_mut_slice(),
                    n,
                    first + j,
                );
            }
        }
        if self.gradient {
            subtract_divergence(ctx, grid, out.as_mut_slice(), flux.as_slice())?;
        }
        if let Some(nl) = &self.nonlocal {
            nl.second_change(ctx, grid, n, delta, out.as_mut_slice())?;
        }
        Ok(out)
    }

    fn slopes_of(&self, ctx: &Context, grid: &SpatialGrid, delta: &[T]) -> Result<Buffer<T>> {
        if self.gradient {
            gradients(ctx, grid, delta)
        } else {
            ctx.allocate::<T>(0)
        }
    }
}

fn ref_and_change<T: GridReal>(
    refs: &[T],
    delta: &[T],
    slopes: &[T],
    n: usize,
    k: usize,
) -> (Fields<T>, Fields<T>) {
    let r = &refs[k * 16..(k + 1) * 16];
    (
        Fields::from_array(std::array::from_fn(|j| r[j])),
        fields_at(delta, slopes, n, k),
    )
}

fn check_change<T: GridReal>(grid: &SpatialGrid, points: usize, delta: &[T]) -> Result<usize> {
    let n = grid.index.points();
    if n != points || delta.len() != 4 * n || delta.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the noncollinear kernel and its change disagree in size",
        ));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_math::SpatialGrid;

    fn test_grid() -> SpatialGrid {
        SpatialGrid::new(
            [8, 8, 8],
            [-2., -2., -2.],
            [0.5, 0., 0., 0., 0.5, 0., 0., 0., 0.5],
            false,
        )
        .unwrap()
    }

    fn smooth_fields(grid: &SpatialGrid, seed: f64) -> Vec<f64> {
        let n = grid.index.points();
        let mut fields = vec![0.; 4 * n];
        for k in 0..n {
            let [x, y, z] = grid.point(k);
            let r2 = x * x + y * y + z * z;
            let env = (-0.8 * r2).exp();
            fields[k] = 0.25 * env + 0.05 * (-0.5 * ((x - 0.3).powi(2) + y * y + z * z)).exp();
            fields[n + k] = 0.08 * env * (0.4 * x + seed).sin();
            fields[2 * n + k] = 0.07 * env * (0.3 * y - seed).cos();
            fields[3 * n + k] = 0.09 * env * (0.5 * z + 0.2 * seed).cos();
        }
        fields
    }

    /// A fully polarized state, `|m|` a few ulp off `n` on either side: the frame density
    /// `(n - |m|) / 2` is a rounding of either sign, and the shares of the rVV10 chain rule must
    /// not depend on it (the plain clamp cut the negative ones and kept the positive ones).
    #[test]
    fn the_shares_of_a_rounded_frame_density_do_not_depend_on_the_sign_of_the_rounding() {
        let n = 0.3_f64;
        let ulp = |k: i64| f64::from_bits((n.to_bits() as i64 + k) as u64);
        for k in -4..=4 {
            let mu = ulp(k);
            let (raw_p, raw_m) = (0.5 * (n + mu), 0.5 * (n - mu));
            assert_eq!(frame_indicators(raw_p, raw_m, n), (1., 1.), "{k} ulp");
            // the band is relative to `|n|`: the same state with the sign of the charge flipped
            assert_eq!(frame_indicators(raw_p, raw_m, -n), (1., 1.), "{k} ulp, -n");
        }
        // `|m|` above `n` by `1e-3` of it is a clearly negative minority density: cut off.
        let mu = n * (1. + 1e-3);
        assert_eq!(
            frame_indicators(0.5 * (n + mu), 0.5 * (n - mu), n),
            (1., 0.)
        );
    }

    #[test]
    fn spinor_rvv10_kernel_is_symmetric_and_differs_from_pbe() {
        let ctx = Context::new(Some(2), 1 << 29).unwrap();
        let grid = test_grid();
        let n = grid.index.points();
        let fields = smooth_fields(&grid, 0.2);
        let d1 = smooth_fields(&grid, 0.9);
        let d2 = smooth_fields(&grid, -0.7);
        let k_rvv10 = Kernel::new(&ctx, &grid, &fields, "pbe+rvv10", false).unwrap();
        let k_pbe = Kernel::new(&ctx, &grid, &fields, "pbe", false).unwrap();
        let (mut o1, mut o2, mut o1_pbe) = (vec![0.; 4 * n], vec![0.; 4 * n], vec![0.; 4 * n]);
        k_rvv10.apply(&ctx, &grid, &d1, &mut o1).unwrap();
        k_rvv10.apply(&ctx, &grid, &d2, &mut o2).unwrap();
        k_pbe.apply(&ctx, &grid, &d1, &mut o1_pbe).unwrap();
        let lhs: f64 = d2.iter().zip(&o1).map(|(a, b)| a * b).sum();
        let rhs: f64 = d1.iter().zip(&o2).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() <= 1e-10 * lhs.abs().max(1.),
            "asymmetry: lhs={lhs:.12e} rhs={rhs:.12e}"
        );
        let nl_diff: f64 = o1
            .iter()
            .zip(&o1_pbe)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(
            nl_diff > 1e-5,
            "rVV10 kernel had no effect: max diff {nl_diff:.3e}"
        );
    }

    #[test]
    fn spinor_rvv10_kernel_matches_collinear_twin() {
        let ctx = Context::new(Some(2), 1 << 29).unwrap();
        let grid = test_grid();
        let n = grid.index.points();
        let mut fields = vec![0.; 4 * n];
        let mut delta = vec![0.; 4 * n];
        let (mut up, mut dn, mut dup, mut ddn) =
            (vec![0.; n], vec![0.; n], vec![0.; n], vec![0.; n]);
        for k in 0..n {
            let [x, y, z] = grid.point(k);
            let env = (-0.8 * (x * x + y * y + z * z)).exp();
            let rho = 0.25 * env;
            let mz = 0.08 * env * (0.4 * x).sin();
            let drho = 0.04 * env * (0.5 * y).cos();
            let dmz = 0.02 * env * (0.3 * z).sin();
            fields[k] = rho;
            fields[3 * n + k] = mz;
            delta[k] = drho;
            delta[3 * n + k] = dmz;
            up[k] = 0.5 * (rho + mz);
            dn[k] = 0.5 * (rho - mz);
            dup[k] = 0.5 * (drho + dmz);
            ddn[k] = 0.5 * (drho - dmz);
        }
        let k_spinor = Kernel::new(&ctx, &grid, &fields, "pbe+rvv10", false).unwrap();
        let mut out_spinor = vec![0.; 4 * n];
        k_spinor
            .apply(&ctx, &grid, &delta, &mut out_spinor)
            .unwrap();

        let mut col_fields = vec![0.; 2 * n];
        let mut col_delta = vec![0.; 2 * n];
        col_fields[..n].copy_from_slice(&up);
        col_fields[n..].copy_from_slice(&dn);
        col_delta[..n].copy_from_slice(&dup);
        col_delta[n..].copy_from_slice(&ddn);
        let k_col =
            crate::xc_kernel::Kernel::new(&ctx, &grid, &col_fields, crate::Semilocal::Pbe, false)
                .unwrap();
        let mut col_out = vec![0.; 2 * n];
        let mut scratch = k_col.scratch(&ctx).unwrap();
        k_col
            .apply(&grid, &col_delta, &mut col_out, &mut scratch)
            .unwrap();
        let (col_up, col_dn) = (&col_out[..n], &col_out[n..]);
        let b = functional("pbe+rvv10").unwrap().nonlocal_b.unwrap();
        let nl_ref = nonlocal::Reference::new(
            &ctx,
            &grid,
            &mut Stencil(&grid),
            &fields[..n],
            nonlocal::Options {
                b,
                ..Default::default()
            },
        )
        .unwrap();
        let dv_nl = nl_ref
            .potential_change(&ctx, &grid, &mut Stencil(&grid), &delta[..n])
            .unwrap();
        let mut worst = 0f64;
        for k in 0..n {
            let v0_ref = 0.5 * (col_up[k] + col_dn[k]) + dv_nl.as_slice()[k];
            let vz_ref = 0.5 * (col_up[k] - col_dn[k]);
            worst = worst
                .max((out_spinor[k] - v0_ref).abs())
                .max((out_spinor[3 * n + k] - vz_ref).abs())
                .max(out_spinor[n + k].abs())
                .max(out_spinor[2 * n + k].abs());
        }
        assert!(
            worst < 1e-11,
            "spinor vs collinear pbe+rvv10 kernel mismatch: {worst:.3e}"
        );
    }

    #[test]
    fn kernel_new_and_apply_are_bit_identical_across_worker_counts() {
        let grid = SpatialGrid::new(
            [16, 12, 11],
            [-4., -3., -2.75],
            [0.5, 0., 0., 0., 0.5, 0., 0., 0., 0.5],
            false,
        )
        .unwrap();
        let n = grid.index.points();
        assert!(n > BLOCK, "grid must span multiple blocks");
        let fields = smooth_fields(&grid, 0.2);
        let delta = smooth_fields(&grid, 0.9);
        let ctx1 = Context::new(Some(1), 1 << 29).unwrap();
        let ctx3 = Context::new(Some(3), 1 << 29).unwrap();

        for name in ["pbe", "pbe+rvv10"] {
            let k1 = Kernel::new(&ctx1, &grid, &fields, name, false).unwrap();
            let k3 = Kernel::new(&ctx3, &grid, &fields, name, false).unwrap();
            assert_eq!(k1.starts, k3.starts, "{name}: tape starts differ");
            assert_eq!(
                k1.tape.as_slice().len(),
                k3.tape.as_slice().len(),
                "{name}: tape lengths differ"
            );
            for (i, (&a, &b)) in k1
                .tape
                .as_slice()
                .iter()
                .zip(k3.tape.as_slice())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}: tape differs at index {i}: {a} vs {b}"
                );
            }

            let mut out1 = vec![0.; 4 * n];
            let mut out3 = vec![0.; 4 * n];
            k1.apply(&ctx1, &grid, &delta, &mut out1).unwrap();
            k3.apply(&ctx3, &grid, &delta, &mut out3).unwrap();
            for (i, (&a, &b)) in out1.iter().zip(&out3).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}: apply output differs at index {i}: {a} vs {b}"
                );
            }

            if name == "pbe" {
                let sec1 = k1.second_change(&ctx1, &grid, &delta).unwrap();
                let sec3 = k3.second_change(&ctx3, &grid, &delta).unwrap();
                for (i, (&a, &b)) in sec1.as_slice().iter().zip(sec3.as_slice()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{name}: second_change differs at index {i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn spinor_pbe_rvv10_and_meta_second_change_match_finite_difference_of_kernel() {
        let ctx = Context::new(Some(2), 1 << 29).unwrap();
        let grid = SpatialGrid::new(
            [3, 3, 3],
            [-0.75, -0.75, -0.75],
            [0.5, 0., 0., 0., 0.5, 0., 0., 0., 0.5],
            false,
        )
        .unwrap();
        let n = grid.index.points();
        let fields = smooth_fields(&grid, 0.2);
        let delta = smooth_fields(&grid, 0.9);
        // 1. PBE+rVV10 second_change vs central FD of Kernel::apply.
        let k_rvv10 = Kernel::new(&ctx, &grid, &fields, "pbe+rvv10", false).unwrap();
        let sec = k_rvv10.second_change(&ctx, &grid, &delta).unwrap();
        let apply_pbe_rvv10 = |h: f64| {
            let shifted: Vec<f64> = (0..4 * n).map(|k| fields[k] + h * delta[k]).collect();
            let k = Kernel::new(&ctx, &grid, &shifted, "pbe+rvv10", false).unwrap();
            let mut out = vec![0.; 4 * n];
            k.apply(&ctx, &grid, &delta, &mut out).unwrap();
            out
        };
        let step = 1e-3;
        let (ap, am) = (apply_pbe_rvv10(step), apply_pbe_rvv10(-step));
        let scale = sec.as_slice().iter().fold(0f64, |a, v| a.max(v.abs()));
        let miss = (0..4 * n)
            .map(|k| ((ap[k] - am[k]) / (4. * step) - sec.as_slice()[k]).abs())
            .fold(0f64, f64::max);
        assert!(
            scale > 1e-6 && miss < 1e-4 * scale,
            "pbe+rvv10 second_change: miss {miss:e} of {scale:e}"
        );

        // 2. SpinorMetaKernel::second_change (r2scan & r2scan+rvv10) on unpolarized & magnetized fields.
        let mut tau0 = vec![0.; 4 * n];
        let mut dtau = vec![0.; 4 * n];
        let mut tau2 = vec![0.; 4 * n];
        let mut slopes0 = vec![0.; 12 * n];
        let mut dslopes = vec![0.; 12 * n];
        for k in 0..n {
            let [x, y, z] = grid.point(k);
            let env = (-0.5 * (x * x + y * y + z * z)).exp();
            tau0[k] = 0.4 * env + 0.05;
            dtau[k] = 0.05 * env * (0.3 * x).cos();
            tau2[k] = -0.02 * env;
            for a in 1..4 {
                tau0[a * n + k] = 0.05 * env * (0.2 * y + a as f64).sin();
                dtau[a * n + k] = 0.01 * env * (0.4 * z - a as f64).cos();
                tau2[a * n + k] = 0.005 * env * (a as f64).sin();
            }
            for c in 0..4 {
                for axis in 0..3 {
                    let s = if c == 0 { 0.15 } else { 0.04 };
                    slopes0[(3 * c + axis) * n + k] =
                        s * env * (0.3 * x + 0.2 * y + (c + axis) as f64).cos();
                    dslopes[(3 * c + axis) * n + k] =
                        0.02 * env * (0.5 * z - (c + axis) as f64).sin();
                }
            }
        }
        // Unpolarized case (m = 0, grad m = 0, T = 0) with spin-breaking delta & tau2.
        let mut fields_unpol = fields.clone();
        let mut tau_unpol = tau0.clone();
        let mut slopes_unpol = slopes0.clone();
        fields_unpol[n..].fill(0.);
        tau_unpol[n..].fill(0.);
        slopes_unpol[3 * n..].fill(0.);
        for (label, f_ref, t_ref, s_ref, b) in [
            (
                "r2scan unpol",
                &fields_unpol,
                &tau_unpol,
                &slopes_unpol,
                None,
            ),
            (
                "r2scan+rvv10 unpol",
                &fields_unpol,
                &tau_unpol,
                &slopes_unpol,
                Some(11.95),
            ),
            ("r2scan mag", &fields, &tau0, &slopes0, None),
        ] {
            let mk = SpinorMetaKernel::new(&ctx, &grid, f_ref, t_ref, s_ref, b).unwrap();
            let (sv, sk, sf) = mk
                .second_change(&ctx, &grid, &delta, &dtau, &dslopes, &tau2)
                .unwrap();
            let apply_at = |h: f64| {
                let ff: Vec<f64> = (0..4 * n).map(|k| f_ref[k] + h * delta[k]).collect();
                let tt: Vec<f64> = (0..4 * n)
                    .map(|k| t_ref[k] + h * dtau[k] + h * h * tau2[k])
                    .collect();
                let ss: Vec<f64> = (0..12 * n).map(|k| s_ref[k] + h * dslopes[k]).collect();
                let dt_h: Vec<f64> = (0..4 * n).map(|k| dtau[k] + 2. * h * tau2[k]).collect();
                let k = SpinorMetaKernel::new(&ctx, &grid, &ff, &tt, &ss, b).unwrap();
                k.apply(&ctx, &grid, &delta, &dt_h, &dslopes).unwrap()
            };
            let h = 1e-3;
            let (vp, kp, fp) = apply_at(h);
            let (vm, km, fm) = apply_at(-h);
            for (part, a, p, m) in [
                ("v", sv.as_slice(), vp.as_slice(), vm.as_slice()),
                ("k", sk.as_slice(), kp.as_slice(), km.as_slice()),
                ("f", sf.as_slice(), fp.as_slice(), fm.as_slice()),
            ] {
                let sc = a.iter().fold(0f64, |acc, v| acc.max(v.abs()));
                let (mut ms, mut worst_k) = (0f64, 0usize);
                for k in 0..a.len() {
                    let fd = (p[k] - m[k]) / (4. * h);
                    let d = (fd - a[k]).abs();
                    if d > ms {
                        ms = d;
                        worst_k = k;
                    }
                }
                eprintln!(
                    "{label} {part}: worst at ch={} pt={} analytic={:.6e} fd={:.6e} miss={ms:.2e} scale={sc:.2e}",
                    worst_k / n,
                    worst_k % n,
                    a[worst_k],
                    (p[worst_k] - m[worst_k]) / (4. * h)
                );
                assert!(
                    sc > 1e-6 && ms < 1e-3 * sc,
                    "{label} {part}: miss {ms:e} of {sc:e}"
                );
            }
        }
    }
}
