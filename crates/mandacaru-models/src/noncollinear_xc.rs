//! The exchange-correlation of a spinor molecule on the grid, on the four Pauli channels
//! (RD3.24, NC-2 and NC-3): LDA, PBE, PBE+rVV10 and the semilocal part of HSE06 through the (b2)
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
use super::grid_xc::{self, Stencil};
use super::{
    functional, invalid,
    noncollinear_gga::{self, Fields, Partials, Semilocal},
    nonlocal,
};
use mandacaru_math::{product, Buffer, Context, Result, SpatialGrid};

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
pub struct Lifted {
    pub energy: f64,
    pub potentials: Buffer<f64>,
    pub gradients: Option<Buffer<f64>>,
    pub flux: Option<Buffer<f64>>,
    /// The density `T` and `|grad T|^2` the rVV10 correlation was evaluated on.
    pub nonlocal_source: Option<nonlocal::Source>,
}

/// The total density `T` of the rVV10 block, its gradient and flux (`[axis][n]`).
struct Rvv10Fields {
    slope: Buffer<f64>,
    flux: Buffer<f64>,
    source: nonlocal::Source,
}

/// The rVV10 correlation of a spinor state: the total density the collinear evaluation sees and
/// its gradient by `op`, its potential carried to the channels of `potentials` (`[4][n]`), and
/// the fields it was evaluated on.
fn rvv10_block<G: grid_xc::GradientOperator>(
    ctx: &Context,
    grid: &SpatialGrid,
    op: &mut G,
    fields: &[f64],
    n: usize,
    b: f64,
    potentials: &mut [f64],
) -> Result<(f64, Rvv10Fields)> {
    // The nonlocal correlation of the total density the engine's collinear evaluation sees,
    // the sum of the two clamped frame densities `T = max((n + |m|) / 2, 0) + max((n - |m|) / 2,
    // 0)` (`n` wherever both are positive), with `sigma = |grad T|^2` (zero under the weight
    // cutoff). Its potential and flux are those of `T`, carried to the channels by `dT / dn`
    // and `dT / dm`.
    let (mut total, mut sigma) = (ctx.allocate::<f64>(n)?, ctx.allocate::<f64>(n)?);
    let mut share = ctx.allocate::<f64>(2 * n)?;
    for k in 0..n {
        let mu = (1..4)
            .map(|a| fields[a * n + k].powi(2))
            .sum::<f64>()
            .sqrt();
        let (raw_p, raw_m) = (0.5 * (fields[k] + mu), 0.5 * (fields[k] - mu));
        total.as_mut_slice()[k] = raw_p.max(0.) + raw_m.max(0.);
        let (ind_p, ind_m) = (f64::from(raw_p >= 0.), f64::from(raw_m >= 0.));
        share.as_mut_slice()[k] = 0.5 * (ind_p + ind_m);
        share.as_mut_slice()[n + k] = 0.5 * (ind_p - ind_m);
    }
    let mut slope = ctx.allocate::<f64>(product(&[3, n])?)?;
    grid_xc::field_gradients(op, total.as_slice(), 1, n, slope.as_mut_slice())?;
    for k in 0..n {
        if total.as_slice()[k] > noncollinear_gga::WEIGHT_CUTOFF {
            sigma.as_mut_slice()[k] = (0..3).map(|i| slope.as_slice()[i * n + k].powi(2)).sum();
        }
    }
    let terms = nonlocal::evaluate(
        ctx,
        grid,
        total.as_slice(),
        sigma.as_slice(),
        nonlocal::Options {
            b,
            ..Default::default()
        },
    )?;
    let mut v_total = ctx.copy_slice(terms.density.as_slice())?;
    let mut total_flux = ctx.allocate::<f64>(product(&[3, n])?)?;
    for axis in 0..3 {
        for k in 0..n {
            let weighted = total.as_slice()[k] > noncollinear_gga::WEIGHT_CUTOFF;
            total_flux.as_mut_slice()[axis * n + k] = if weighted {
                2. * terms.sigma.as_slice()[k] * slope.as_slice()[axis * n + k]
            } else {
                0.
            };
        }
    }
    let mut work = ctx.allocate::<f64>(n)?;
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
            .map(|a| fields[a * n + k].powi(2))
            .sum::<f64>()
            .sqrt();
        if mu > 0. {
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

/// The gradients and fluxes a caller keeps (four Pauli channels, the rVV10 total density a fifth)
/// and the rVV10 source.
#[allow(clippy::type_complexity)]
fn package(
    ctx: &Context,
    keep: bool,
    slopes: Buffer<f64>,
    flux: Buffer<f64>,
    nonlocal: Option<Rvv10Fields>,
) -> Result<(
    Option<Buffer<f64>>,
    Option<Buffer<f64>>,
    Option<nonlocal::Source>,
)> {
    Ok(match (keep, nonlocal) {
        (false, _) => (None, None, None),
        (true, None) => (Some(slopes), Some(flux), None),
        (true, Some(rvv10)) => {
            let join = |a: &[f64], b: &[f64]| -> Result<Buffer<f64>> {
                let mut out = ctx.allocate::<f64>(a.len() + b.len())?;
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
fn gradients(ctx: &Context, grid: &SpatialGrid, fields: &[f64]) -> Result<Buffer<f64>> {
    let n = grid.index.points();
    let mut out = ctx.allocate::<f64>(product(&[12, n])?)?;
    grid_xc::field_gradients(&mut Stencil(grid), fields, 4, n, out.as_mut_slice())?;
    Ok(out)
}

/// `potentials -= div(flux)` per channel with the molecular stencil (the kernel's).
fn subtract_divergence(
    ctx: &Context,
    grid: &SpatialGrid,
    potentials: &mut [f64],
    flux: &[f64],
) -> Result<()> {
    let n = grid.index.points();
    let mut work = ctx.allocate::<f64>(n)?;
    grid_xc::subtract_divergence(
        &mut Stencil(grid),
        flux,
        4,
        n,
        potentials,
        work.as_mut_slice(),
    )
}

/// The sixteen quantities at point `k`: `fields` is `[4][n]`, `slopes` is `[channel][axis][n]` or
/// empty for a functional without gradients.
fn point_fields(fields: &[f64], slopes: &[f64], n: usize, k: usize) -> Fields {
    let slope = |c: usize, axis: usize| {
        if slopes.is_empty() {
            0.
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
fn store(out: &Partials, potentials: &mut [f64], flux: &mut [f64], n: usize, k: usize) {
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

fn check(grid: &SpatialGrid, fields: &[f64]) -> Result<usize> {
    let n = grid.index.points();
    if fields.len() != product(&[4, n])? || fields.iter().any(|v| !v.is_finite()) {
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
/// depend on which worker took it, and an error is that of the smallest failing point).
fn evaluate_points(
    ctx: &Context,
    point: &Semilocal,
    fields: &[f64],
    slopes: &[f64],
    n: usize,
    range: std::ops::Range<usize>,
) -> Result<Vec<Partials>> {
    ctx.map_independent(range.len(), |j| {
        noncollinear_gga::evaluate(point, &point_fields(fields, slopes, n, range.start + j))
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
pub fn evaluate_on<G: grid_xc::GradientOperator>(
    ctx: &Context,
    grid: &SpatialGrid,
    op: &mut G,
    fields: &[f64],
    name: &str,
    relativistic: bool,
    keep: bool,
) -> Result<Lifted> {
    let n = check(grid, fields)?;
    let definition = functional(name)?;
    if !definition.semilocal.noncollinear() {
        return Err(invalid(
            "the noncollinear exchange-correlation is defined for lda, pbe, pbe+rvv10 and the semilocal part of hse06 (a meta-GGA takes the layer in RD3.24 NC-5)",
        ));
    }
    let point = Semilocal::new(name, relativistic)?;
    let gradient = definition.semilocal.gradient();
    let slopes = if gradient {
        let mut out = ctx.allocate::<f64>(product(&[12, n])?)?;
        grid_xc::field_gradients(op, fields, 4, n, out.as_mut_slice())?;
        out
    } else {
        ctx.allocate::<f64>(0)?
    };
    let mut potentials = ctx.allocate::<f64>(product(&[4, n])?)?;
    let mut flux = ctx.allocate::<f64>(if gradient { product(&[12, n])? } else { 0 })?;
    let mut energy = 0.;
    for first in (0..n).step_by(BLOCK) {
        let last = (first + BLOCK).min(n);
        let outs = evaluate_points(ctx, &point, fields, slopes.as_slice(), n, first..last)?;
        // In point order, as the serial loop: the energy is the same sum whatever the workers.
        for (k, out) in (first..last).zip(&outs) {
            energy += out.energy;
            store(out, potentials.as_mut_slice(), flux.as_mut_slice(), n, k);
        }
    }
    energy *= grid.index.dv();
    let mut nonlocal = None;
    if let Some(b) = definition.nonlocal_b {
        let (e, fields_rvv10) =
            rvv10_block(ctx, grid, op, fields, n, b, potentials.as_mut_slice())?;
        energy += e;
        nonlocal = Some(fields_rvv10);
    }
    if gradient {
        let mut work = ctx.allocate::<f64>(n)?;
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
pub struct MetaLifted {
    pub energy: f64,
    pub potentials: Buffer<f64>,
    pub kinetic: Buffer<f64>,
    pub gradients: Buffer<f64>,
    pub flux: Buffer<f64>,
    pub nonlocal_source: Option<nonlocal::Source>,
}

/// The noncollinear meta-GGA (r2SCAN, r2SCAN+rVV10) on the Pauli fields `fields` (`[n | m]`) and
/// kinetic densities `tau` (`[tau_0 | T]`), the four-branch reduction of
/// [`super::noncollinear_meta`] (RD3.24 NC-5). The channel gradients are `supplied`
/// (`[channel][axis][n]`, the molecule's product rule) or taken by `op` (a crystal's spectral
/// derivative). With `divergence` the potentials take `- div flux` by `op`; without it the caller
/// contracts the returned flux (the molecule's orbital-product gradients). The rVV10 part is the
/// GGA lift's: the total density, its gradient and divergence by `op`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_meta_on<G: grid_xc::GradientOperator>(
    ctx: &Context,
    grid: &SpatialGrid,
    op: &mut G,
    fields: &[f64],
    tau: &[f64],
    supplied: Option<&[f64]>,
    name: &str,
    relativistic: bool,
    divergence: bool,
) -> Result<MetaLifted> {
    let n = check(grid, fields)?;
    let definition = functional(name)?;
    if !definition.semilocal.meta() {
        return Err(invalid(
            "the noncollinear meta-GGA lift is defined for r2scan and r2scan+rvv10",
        ));
    }
    if relativistic {
        crate::capability::check(
            crate::capability::Feature::RelativisticExchange,
            crate::capability::System::Any,
            crate::capability::Property::Options,
            definition.semilocal.name(),
        )?;
    }
    if tau.len() != 4 * n || tau.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "the noncollinear meta-GGA needs four finite kinetic channels",
        ));
    }
    let slopes = match supplied {
        Some(given) => {
            if given.len() != 12 * n || given.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "the supplied Pauli gradients are four channels of three finite axes",
                ));
            }
            ctx.copy_slice(given)?
        }
        None => {
            let mut out = ctx.allocate::<f64>(product(&[12, n])?)?;
            grid_xc::field_gradients(op, fields, 4, n, out.as_mut_slice())?;
            out
        }
    };
    let mut potentials = ctx.allocate::<f64>(product(&[4, n])?)?;
    let mut kinetic = ctx.allocate::<f64>(product(&[4, n])?)?;
    let mut flux = ctx.allocate::<f64>(product(&[12, n])?)?;
    let mut energy = 0.;
    let slope = slopes.as_slice();
    for first in (0..n).step_by(BLOCK) {
        let last = (first + BLOCK).min(n);
        let outs = ctx.map_independent(last - first, |j| {
            let point = meta_point(fields, tau, slope, n, first + j);
            super::noncollinear_meta::evaluate(&super::noncollinear_meta::R2scan, &point)
        })?;
        // In point order, as the serial loop: the energy is the same sum whatever the workers.
        for (k, out) in (first..last).zip(&outs) {
            energy += out.energy;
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
    energy *= grid.index.dv();
    let mut nonlocal = None;
    if let Some(b) = definition.nonlocal_b {
        let (e, fields_rvv10) =
            rvv10_block(ctx, grid, op, fields, n, b, potentials.as_mut_slice())?;
        energy += e;
        nonlocal = Some(fields_rvv10);
    }
    if divergence {
        let mut work = ctx.allocate::<f64>(n)?;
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
    Ok(MetaLifted {
        energy,
        potentials,
        kinetic,
        gradients: gradients.expect("kept"),
        flux: flux.expect("kept"),
        nonlocal_source,
    })
}

/// The kernel of the noncollinear meta-GGA of [`evaluate_meta_on`] at one reference: per point,
/// the twenty-by-twenty matrix of second partials of the energy density
/// ([`super::noncollinear_meta::hessian`]), applied to a change of the twenty quantities (the four
/// Pauli fields, their twelve gradients and the four kinetic channels). It carries the local part
/// only: the caller contracts the changed potentials, kinetic potentials and fluxes as the SCF
/// contracts its own (the molecule's orbital products), and adds the Hartree term.
pub struct SpinorMetaKernel {
    points: usize,
    /// `[point][210]`: the upper triangle of each point's matrix, row-major.
    packed: Buffer<f64>,
}

/// The entries of the upper triangle of a symmetric 20 x 20 matrix.
const META_PACKED: usize = 210;

fn meta_index(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 20 - a * (a + 1) / 2 + b
}

impl SpinorMetaKernel {
    /// The kernel at the reference `fields` (`[n | m]`, the core in the charge), `tau`
    /// (`[tau_0 | T]`, the core's in `tau_0`) and the Pauli gradients `slopes`
    /// (`[channel][axis][n]`).
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        fields: &[f64],
        tau: &[f64],
        slopes: &[f64],
    ) -> Result<Self> {
        let n = check(grid, fields)?;
        if tau.len() != 4 * n || slopes.len() != 12 * n {
            return Err(invalid(
                "the noncollinear meta-GGA kernel needs four kinetic channels and twelve gradients",
            ));
        }
        let mut packed = ctx.allocate::<f64>(product(&[n, META_PACKED])?)?;
        for first in (0..n).step_by(BLOCK) {
            let last = (first + BLOCK).min(n);
            let blocks = ctx.map_independent(last - first, |j| {
                let k = first + j;
                let point = meta_point(fields, tau, slopes, n, k);
                let h =
                    super::noncollinear_meta::hessian(&super::noncollinear_meta::R2scan, &point)?;
                let mut row = [0.; META_PACKED];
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
        Ok(Self { points: n, packed })
    }

    pub fn points(&self) -> usize {
        self.points
    }

    /// The changes of the potentials (`[v_0 | v_m]`), kinetic potentials (`[v_tau0 | v_T]`) and
    /// Pauli fluxes (`[channel][axis][n]`) along the change of the fields `dfields`, kinetic
    /// channels `dtau` and Pauli gradients `dslopes` (the same layouts).
    #[allow(clippy::type_complexity)]
    pub fn apply(
        &self,
        ctx: &Context,
        dfields: &[f64],
        dtau: &[f64],
        dslopes: &[f64],
    ) -> Result<(Buffer<f64>, Buffer<f64>, Buffer<f64>)> {
        let n = self.points;
        if dfields.len() != 4 * n || dtau.len() != 4 * n || dslopes.len() != 12 * n {
            return Err(invalid(
                "the noncollinear meta-GGA kernel and its change disagree in size",
            ));
        }
        let mut potentials = ctx.allocate::<f64>(product(&[4, n])?)?;
        let mut kinetic = ctx.allocate::<f64>(product(&[4, n])?)?;
        let mut flux = ctx.allocate::<f64>(product(&[12, n])?)?;
        for k in 0..n {
            let change = meta_point(dfields, dtau, dslopes, n, k).to_array();
            let row = &self.packed.as_slice()[k * META_PACKED..(k + 1) * META_PACKED];
            let out: [f64; 20] =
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
        Ok((potentials, kinetic, flux))
    }
}

/// The twenty quantities at point `k` of the Pauli layouts.
fn meta_point(
    fields: &[f64],
    tau: &[f64],
    slopes: &[f64],
    n: usize,
    k: usize,
) -> super::noncollinear_meta::MetaFields {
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

/// The kernel of the noncollinear semilocal potential of [`evaluate`] at one reference: the
/// derivative of the four Pauli-channel potentials along a change of the four channels, and the
/// second change (the `t^2` coefficient of the potentials at `fields + t change`). LDA, PBE and
/// the semilocal part of HSE06 (the spheres' polarization and the exact exchange of the hybrid
/// are not part of it).
pub struct Kernel {
    point: Semilocal,
    gradient: bool,
    points: usize,
    /// `[point][16]`: the reference's sixteen quantities ([`Fields::to_array`]).
    reference: Buffer<f64>,
    /// The point function's Hessians at the reference, point after point
    /// ([`noncollinear_gga::record`]): a kernel applied to many changes takes them once.
    tape: Buffer<f64>,
    /// The start of each point's calls in `tape` (`points + 1` entries).
    starts: Vec<usize>,
}

impl Kernel {
    /// The kernel of the functional `name` at `fields` (`[n | m_x | m_y | m_z]`, the smooth core
    /// in the charge as the potential sees it).
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        fields: &[f64],
        name: &str,
        relativistic: bool,
    ) -> Result<Self> {
        let n = check(grid, fields)?;
        let definition = functional(name)?;
        if definition.nonlocal_b.is_some() || !definition.semilocal.noncollinear() {
            return Err(invalid(
                "the noncollinear kernel is defined for lda, pbe and the semilocal part of hse06",
            ));
        }
        let point = Semilocal::new(name, relativistic)?;
        let gradient = definition.semilocal.gradient();
        let slopes = if gradient {
            gradients(ctx, grid, fields)?
        } else {
            ctx.allocate::<f64>(0)?
        };
        let mut reference = ctx.allocate::<f64>(product(&[n, 16])?)?;
        let (mut recorded, mut starts) = (Vec::new(), vec![0]);
        for k in 0..n {
            let at = point_fields(fields, slopes.as_slice(), n, k);
            reference.as_mut_slice()[k * 16..(k + 1) * 16].copy_from_slice(&at.to_array());
            recorded.extend(noncollinear_gga::record(&point, &at)?);
            starts.push(recorded.len());
        }
        Ok(Self {
            point,
            gradient,
            points: n,
            reference,
            tape: ctx.copy_slice(&recorded)?,
            starts,
        })
    }

    pub fn points(&self) -> usize {
        self.points
    }

    /// The reference's fields at point `k` and the change `delta` (`[4][n]`, its slopes in
    /// `slopes`).
    fn at(&self, delta: &[f64], slopes: &[f64], k: usize) -> (Fields, Fields) {
        let n = self.points;
        let r = &self.reference.as_slice()[k * 16..(k + 1) * 16];
        (
            Fields::from_array(std::array::from_fn(|j| r[j])),
            point_fields(delta, slopes, n, k),
        )
    }

    /// The change of the four potentials `out` (`4 x points`) along `delta` (`4 x points`).
    pub fn apply(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        delta: &[f64],
        out: &mut [f64],
    ) -> Result<()> {
        let n = check_change(grid, self.points, delta)?;
        if out.len() != 4 * n {
            return Err(invalid(
                "the noncollinear kernel and its change disagree in size",
            ));
        }
        let slopes = self.slopes_of(ctx, grid, delta)?;
        let mut flux = ctx.allocate::<f64>(if self.gradient { product(&[12, n])? } else { 0 })?;
        for k in 0..n {
            let (at, change) = self.at(delta, slopes.as_slice(), k);
            let tape = &self.tape.as_slice()[self.starts[k]..self.starts[k + 1]];
            let (_, slope) =
                noncollinear_gga::directional_replayed(&self.point, tape, &at, &change)?;
            store(&slope, out, flux.as_mut_slice(), n, k);
        }
        if self.gradient {
            subtract_divergence(ctx, grid, out, flux.as_slice())?;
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
        delta: &[f64],
    ) -> Result<Buffer<f64>> {
        let n = check_change(grid, self.points, delta)?;
        let slopes = self.slopes_of(ctx, grid, delta)?;
        let mut out = ctx.allocate::<f64>(product(&[4, n])?)?;
        let mut flux = ctx.allocate::<f64>(if self.gradient { product(&[12, n])? } else { 0 })?;
        for k in 0..n {
            let (at, change) = self.at(delta, slopes.as_slice(), k);
            let second = noncollinear_gga::second_change(&self.point, &at, &change)?;
            store(&second, out.as_mut_slice(), flux.as_mut_slice(), n, k);
        }
        if self.gradient {
            subtract_divergence(ctx, grid, out.as_mut_slice(), flux.as_slice())?;
        }
        Ok(out)
    }

    fn slopes_of(&self, ctx: &Context, grid: &SpatialGrid, delta: &[f64]) -> Result<Buffer<f64>> {
        if self.gradient {
            gradients(ctx, grid, delta)
        } else {
            ctx.allocate::<f64>(0)
        }
    }
}

fn check_change(grid: &SpatialGrid, points: usize, delta: &[f64]) -> Result<usize> {
    let n = grid.index.points();
    if n != points || delta.len() != 4 * n || delta.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "the noncollinear kernel and its change disagree in size",
        ));
    }
    Ok(n)
}
