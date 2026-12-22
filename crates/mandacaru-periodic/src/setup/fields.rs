//! The density-independent fields of a crystal on its grid: the superposed
//! smooth valence density and its magnetization, the smooth cores, the
//! reference monopoles, and the mixing and phase arrays of the reciprocal set.
use super::shapes::Sites;
use crate::invalid;
use crate::real::PeriodicReal;
use mandacaru_math::{reciprocal, spline::Cubic, Buffer, Context, Real, Result, SpatialGrid};
use mandacaru_paw::{
    fields::place_with_support, fields::place_with_support_in, fields::sample_many_in,
    fields::RadialSource,
};
use num_complex::{Complex, Complex64};
use std::f64::consts::PI;

/// The radial tables of one species the fields read.
pub struct Tables<'a> {
    pub radius: &'a [f64],
    pub valence_density: &'a [f64],
    /// The smooth core the dataset was unscreened with, if any.
    pub core: Option<&'a [f64]>,
    /// The kinetic-energy density of that core the record stores (version 4), if it does.
    pub core_tau: Option<&'a [f64]>,
}
/// One atom: its species (an index into the tables) and its center (Bohr).
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub species: usize,
    pub center: [f64; 3],
}

/// The core table a dataset's record selects: its smooth core when the
/// unscreening applied it, none when it did not or the table is all zero; any
/// other source (a core re-pseudized at an unstored radius) raises.
pub fn core_table<'a>(applied: bool, source: &str, smooth: &'a [f64]) -> Result<Option<&'a [f64]>> {
    if !applied {
        return Ok(None);
    }
    if source != "smooth_core" {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "the dataset was unscreened with a core re-pseudized ({source:?}), which it does not store"
        )));
    }
    Ok(smooth.iter().any(|v| *v != 0.).then_some(smooth))
}

/// `|G|^2 / (|G|^2 + 1)` on the FFT box (`G = 0` is one): the Kerker weights.
pub fn kerker(ctx: &Context, grid: &SpatialGrid) -> Result<Buffer<f64>> {
    kerker_in::<f64>(ctx, grid)
}

/// [`kerker`] in the scalar `R`: each wave vector of the box is rounded once, the weight is
/// formed in `R`.
pub fn kerker_in<R: Real>(ctx: &Context, grid: &SpatialGrid) -> Result<Buffer<R>> {
    let b = reciprocal::reciprocal_cell(grid)?;
    let shape = grid.index.shape();
    let mut out = ctx.allocate::<R>(grid.index.points())?;
    for (at, value) in out.as_mut_slice().iter_mut().enumerate() {
        let g = reciprocal::box_vector(&b, shape, at).map(R::constant);
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        *value = g2 / (g2 + R::ONE);
    }
    out.as_mut_slice()[0] = R::ONE;
    Ok(out)
}

/// `exp(-i G.r0)` on the FFT box, `r0` the grid's first node.
pub fn phase(ctx: &Context, grid: &SpatialGrid) -> Result<Buffer<Complex64>> {
    phase_in::<f64>(ctx, grid)
}

/// [`phase`] in the scalar `R`: the wave vectors and the origin are rounded once, the angle and
/// its cosine and sine are `R`'s.
pub fn phase_in<R: Real>(ctx: &Context, grid: &SpatialGrid) -> Result<Buffer<Complex<R>>> {
    let b = reciprocal::reciprocal_cell(grid)?;
    let shape = grid.index.shape();
    let origin = grid.origin.map(R::constant);
    let mut out = ctx.allocate::<Complex<R>>(grid.index.points())?;
    for (at, value) in out.as_mut_slice().iter_mut().enumerate() {
        let g = reciprocal::box_vector(&b, shape, at).map(R::constant);
        let angle = -(g[0] * origin[0] + g[1] * origin[1] + g[2] * origin[2]);
        *value = Complex::new(angle.cos(), angle.sin());
    }
    Ok(out)
}

/// `2 pi sigma^2 sum Z / Omega`: the potential shift of the Gaussian ions.
pub fn reference(sites: &Sites) -> f64 {
    reference_in::<f64>(sites)
}

/// [`reference`] in the scalar `R`: the width, the charges and the volume are rounded once, the
/// product and the sum are `R`'s.
pub fn reference_in<R: Real>(sites: &Sites) -> R {
    let charges = sites
        .atoms
        .iter()
        .map(|a| R::constant(a.charge))
        .fold(R::ZERO, |sum, z| sum + z);
    let sigma = R::constant(sites.sigma);
    R::constant(2. * PI) * sigma * sigma * charges / R::constant(sites.volume())
}

/// A valence density counts out to the last radius where it exceeds this
/// fraction of its peak. The oracle's threshold (1e-12), kept so that the
/// superposed density reproduces its number; the shared placement alone would
/// reach to 1e-14 of the peak.
pub const SUPPORT_TOLERANCE: f64 = 1e-12;

/// The full not-a-knot spline (its curvature formed in `R`) and the independent
/// significant-radius cutoff.
fn profile<R: Real>(ctx: &Context, radius: &[f64], values: &[f64]) -> Result<(Cubic, f64)> {
    if radius.len() != values.len() || radius.len() < 4 {
        return Err(invalid("a radial table needs one value per radius"));
    }
    let peak = values.iter().fold(0f64, |m, v| m.max(v.abs()));
    let last = values
        .iter()
        .rposition(|v| v.abs() > SUPPORT_TOLERANCE * peak)
        .map_or(0., |index| radius[index]);
    let curve = Cubic::new_in::<R>(ctx, ctx.copy_slice(radius)?, ctx.copy_slice(values)?)?;
    Ok((curve, last))
}

/// Place one species' complete valence spline using the production cutoff.
pub fn valence_field(
    ctx: &Context,
    grid: &SpatialGrid,
    radius: &[f64],
    values: &[f64],
    center: [f64; 3],
) -> Result<Buffer<f64>> {
    let (curve, support) = profile::<f64>(ctx, radius, values)?;
    place_with_support(ctx, grid, &curve, &[center], support)
}

/// The smooth valence densities of the placed atoms summed over their images.
pub fn superposed_valence(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
    weights: &[f64],
) -> Result<Buffer<f64>> {
    superposed_valence_in::<f64>(ctx, grid, tables, atoms, weights)
}

/// [`superposed_valence`] in the scalar `R`: the splines' curvature, the placed values and the
/// sum over atoms and images are `R`'s (the weights are rounded once).
pub fn superposed_valence_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
    weights: &[f64],
) -> Result<Buffer<R>> {
    if weights.len() != atoms.len() || atoms.iter().any(|a| a.species >= tables.len()) {
        return Err(invalid("one weight and a known species per placed atom"));
    }
    let mut total = ctx.allocate::<R>(grid.index.points())?;
    for (species, table) in tables.iter().enumerate() {
        if !atoms
            .iter()
            .zip(weights)
            .any(|(a, &w)| a.species == species && w != 0.)
        {
            continue;
        }
        let (curve, support) = profile::<R>(ctx, table.radius, table.valence_density)?;
        for (atom, &weight) in atoms.iter().zip(weights) {
            if atom.species != species || weight == 0. {
                continue;
            }
            let field = place_with_support_in::<R>(ctx, grid, &curve, &[atom.center], support)?;
            let weight = R::constant(weight);
            for (to, from) in total.as_mut_slice().iter_mut().zip(field.as_slice()) {
                *to += weight * *from;
            }
        }
    }
    Ok(total)
}

/// `(atoms, points)` row-major: each atom's share `n_A / sum_B n_B` of the superposed smooth
/// valence density, the Hirshfeld weights of the free atoms' densities; zero where the sum is not
/// positive. A lone atom's share is one wherever it is positive.
pub fn valence_shares(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
) -> Result<Buffer<f64>> {
    let n = grid.index.points();
    let mut shares = ctx.allocate::<f64>(mandacaru_math::product(&[atoms.len(), n])?)?;
    for a in 0..atoms.len() {
        let mut weights = vec![0.; atoms.len()];
        weights[a] = 1.;
        let piece = superposed_valence(ctx, grid, tables, atoms, &weights)?;
        shares.as_mut_slice()[a * n..(a + 1) * n].copy_from_slice(piece.as_slice());
    }
    for i in 0..n {
        let total: f64 = (0..atoms.len()).map(|a| shares.as_slice()[a * n + i]).sum();
        for a in 0..atoms.len() {
            let share = &mut shares.as_mut_slice()[a * n + i];
            *share = if total > 0. { *share / total } else { 0. };
        }
    }
    Ok(shares)
}

/// Superposed smooth valence densities.
pub fn initial_density(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
) -> Result<Buffer<f64>> {
    initial_density_in::<f64>(ctx, grid, tables, atoms)
}

/// [`initial_density`] in the scalar `R` ([`superposed_valence_in`]).
pub fn initial_density_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
) -> Result<Buffer<R>> {
    superposed_valence_in::<R>(ctx, grid, tables, atoms, &vec![1.; atoms.len()])
}

/// The starting magnetization `n_up - n_down`: each atom's valence density times
/// its initial moment over its valence charge, the ratio clamped to `[-1, 1]` so
/// that neither spin density starts negative.
pub fn initial_magnetization(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
    charges: &[f64],
    moments: &[f64],
) -> Result<Buffer<f64>> {
    initial_magnetization_in::<f64>(ctx, grid, tables, atoms, charges, moments)
}

/// [`initial_magnetization`] in the scalar `R` ([`superposed_valence_in`]; the clamped ratio of
/// moment to charge is a decision of the input, rounded once as the weight).
pub fn initial_magnetization_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
    charges: &[f64],
    moments: &[f64],
) -> Result<Buffer<R>> {
    if charges.len() != atoms.len() || moments.len() != atoms.len() {
        return Err(invalid("one charge and one moment per placed atom"));
    }
    let fractions: Vec<f64> = charges
        .iter()
        .zip(moments)
        .map(|(&z, &m)| {
            if m == 0. || z <= 0. {
                0.
            } else {
                (m / z).clamp(-1., 1.)
            }
        })
        .collect();
    superposed_valence_in::<R>(ctx, grid, tables, atoms, &fractions)
}

/// The smooth cores (or, with `kinetic`, their kinetic densities: the record's own where it has
/// one, else the von Weizsaecker form) on the grid, with their images; zero when no species has one.
pub fn core(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
    kinetic: bool,
) -> Result<Buffer<f64>> {
    core_in::<f64>(ctx, grid, tables, atoms, kinetic)
}

/// [`core`] in the scalar `R` (`mandacaru_paw::fields::sample_many_in`).
pub fn core_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    tables: &[Tables],
    atoms: &[Placed],
    kinetic: bool,
) -> Result<Buffer<R>> {
    let mut sources = Vec::new();
    for (species, table) in tables.iter().enumerate() {
        let Some(core) = table.core else { continue };
        let centers: Vec<[f64; 3]> = atoms
            .iter()
            .filter(|a| a.species == species)
            .map(|a| a.center)
            .collect();
        if centers.is_empty() {
            continue;
        }
        sources.push(RadialSource {
            knots: ctx.copy_slice(table.radius)?,
            values: ctx.copy_slice(core)?,
            kinetic: table.core_tau.map(|t| ctx.copy_slice(t)).transpose()?,
            centers: ctx.copy_slice(&centers)?,
        });
    }
    sample_many_in::<R>(ctx, grid, &sources, kinetic)
}

/// The reference monopoles: `compensation_charge / sqrt(4 pi)` on the monopole
/// of each atom, zero on every other channel.
pub fn initial_charges(sites: &Sites, compensation_charges: &[f64]) -> Result<Vec<Complex64>> {
    initial_charges_in::<f64>(sites, compensation_charges)
}

/// [`initial_charges`] in the scalar `R`.
pub fn initial_charges_in<R: Real>(
    sites: &Sites,
    compensation_charges: &[f64],
) -> Result<Vec<Complex<R>>> {
    sites.check()?;
    if compensation_charges.len() != sites.atoms.len() {
        return Err(invalid("one compensation charge per atom"));
    }
    initial_monopoles_in::<R>(sites.channels, compensation_charges)
}

/// Reference compensation moments in the caller's channel order.
pub fn initial_monopoles(
    channels: &[(usize, usize, i32)],
    charges: &[f64],
) -> Result<Vec<Complex64>> {
    initial_monopoles_in::<f64>(channels, charges)
}

/// [`initial_monopoles`] in the scalar `R`: the charge and `sqrt(4 pi)` are rounded once, the
/// quotient is `R`'s.
pub fn initial_monopoles_in<R: Real>(
    channels: &[(usize, usize, i32)],
    charges: &[f64],
) -> Result<Vec<Complex<R>>> {
    if charges.iter().any(|z| !z.is_finite())
        || channels.iter().any(|(a, _, _)| *a >= charges.len())
    {
        return Err(invalid(
            "compensation channels need a finite charge for each atom",
        ));
    }
    let root = R::constant((4. * PI).sqrt());
    Ok(channels
        .iter()
        .map(|&(atom, l, m)| {
            if l == 0 && m == 0 {
                Complex::new(R::constant(charges[atom]) / root, R::ZERO)
            } else {
                Complex::new(R::ZERO, R::ZERO)
            }
        })
        .collect())
}

/// Constant energy shift of a species (Hartree): `one_center_energy + core_correction_offset`.
pub fn species_constant(
    ctx: &Context,
    one_center_energy: f64,
    r: &[f64],
    valence: &[f64],
    core: Option<&[f64]>,
    xc: &str,
    relativistic: bool,
) -> Result<f64> {
    species_constant_in::<f64>(ctx, one_center_energy, r, valence, core, xc, relativistic)
}

/// [`species_constant`] in the scalar `R`: the dataset's tables are rounded once; the dressed
/// density, the radial exchange-correlation, the integrals and the offset are `R`'s.
pub fn species_constant_in<R: PeriodicReal>(
    ctx: &Context,
    one_center_energy: f64,
    r: &[f64],
    valence: &[f64],
    core: Option<&[f64]>,
    xc: &str,
    relativistic: bool,
) -> Result<R> {
    let Some(core) = core else {
        return Ok(R::constant(one_center_energy));
    };
    let n = r.len();
    if valence.len() != n || core.len() != n {
        return Ok(R::constant(one_center_energy));
    }
    let round = |values: &[f64]| values.iter().map(|x| R::constant(*x)).collect::<Vec<R>>();
    let (r, valence, core) = (round(r), round(valence), round(core));
    let mut dressed_rho = ctx.allocate::<R>(n)?;
    for i in 0..n {
        dressed_rho.as_mut_slice()[i] = valence[i] + core[i];
    }
    let bare_xc = R::radial_xc(ctx, &r, &valence, xc, relativistic)?;
    let dressed_xc = R::radial_xc(ctx, &r, dressed_rho.as_slice(), xc, relativistic)?;

    let four_pi = R::constant(4. * PI);
    let valence_potential = |potential: &[R]| -> Result<R> {
        let values: Vec<R> = (0..n)
            .map(|k| four_pi * r[k].powi(2) * valence[k] * potential[k])
            .collect();
        mandacaru_math::radial::integrate_in::<R>(&r, &values)
    };
    let bare_term = bare_xc.energy - valence_potential(bare_xc.potential.as_slice())?;
    let dressed_term = dressed_xc.energy - valence_potential(dressed_xc.potential.as_slice())?;
    let core_offset = bare_term - dressed_term;
    Ok(R::constant(one_center_energy) + core_offset)
}

/// The sum of species constants for all atoms of the crystal.
pub fn constant(
    ctx: &Context,
    atoms_species: &[usize],
    species_tables: &[Tables<'_>],
    one_center_energies: &[f64],
    xc: &str,
    relativistic: bool,
) -> Result<f64> {
    let mut per_species = Vec::with_capacity(species_tables.len());
    for (i, table) in species_tables.iter().enumerate() {
        let e1 = one_center_energies.get(i).copied().unwrap_or(0.0);
        per_species.push(species_constant(
            ctx,
            e1,
            table.radius,
            table.valence_density,
            table.core,
            xc,
            relativistic,
        )?);
    }
    let total: f64 = atoms_species
        .iter()
        .map(|&s| per_species.get(s).copied().unwrap_or(0.0))
        .sum();
    Ok(total)
}
