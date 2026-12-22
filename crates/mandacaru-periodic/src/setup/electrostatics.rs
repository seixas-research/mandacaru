//! Electrostatics of the compact charges: the Coulomb kernel, the Gaussian ions
//! and the compensation shapes on the grid's reciprocal set (each frequency the
//! mean over its lattice aliases), and the dense lattice sums `U`, `U_ion` and
//! `E_ion` of the shapes and ions among themselves.
//!
//! Every dense sum runs in column blocks whose bytes are reserved from the
//! context; the block size follows `Transient::dense_bytes`, never the grid.
use super::shapes::{visit_lattice, Shapes, Sites, Transient, Units};
use crate::real::PeriodicReal;
use mandacaru_math::{reciprocal, storage::Precision, Buffer, Context, Real, Result, SpatialGrid};
use num_complex::{Complex, Complex64};
use std::f64::consts::PI;

/// A float32 sum of the dense lattice sums closes its unit after this many times fewer wave
/// vectors than a float64 one.
const UNIT_FLOAT32: usize = 64;

/// `4 pi / G^2`, with `G = 0` dropped.
pub fn coulomb(g: [f64; 3]) -> f64 {
    let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if g2 > 0. {
        4. * PI / g2
    } else {
        0.
    }
}

/// The Coulomb kernel of charges in a box of open boundaries: `4 pi (1 - cos(|G| R)) / G^2`, the
/// kernel truncated at the radius `R` (spherical truncation), with `G = 0` dropped like
/// [`coulomb`]. For a neutral set of charges that lie in a sphere of a quarter of the shortest
/// lattice vector the periodic sum with this kernel is their open-space interaction, and the
/// dropped `G = 0` term (the total charge times `2 pi R^2`) is zero.
pub fn truncated_coulomb(g: [f64; 3], radius: f64) -> f64 {
    let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if g2 > 0. {
        4. * PI * (1. - (g2.sqrt() * radius).cos()) / g2
    } else {
        0.
    }
}

/// The kernel of `truncation`: [`coulomb`] for a periodic crystal (`None`), [`truncated_coulomb`]
/// of that radius for a cluster in a box.
pub fn coulomb_of(g: [f64; 3], truncation: Option<f64>) -> f64 {
    coulomb_in::<f64>(g, truncation)
}

/// [`coulomb_of`] at a wave vector in the scalar `R`; at `f64` it is `coulomb_of`, operation for
/// operation.
pub fn coulomb_in<R: Real>(g: [R; 3], truncation: Option<f64>) -> R {
    let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if g2 <= R::ZERO {
        return R::ZERO;
    }
    let four_pi = R::constant(4. * PI);
    match truncation {
        None => four_pi / g2,
        Some(radius) => four_pi * (R::ONE - (g2.sqrt() * R::constant(radius)).cos()) / g2,
    }
}

/// The Coulomb kernel on the grid's reciprocal set (C order), alias-averaged.
pub fn kernel(ctx: &Context, grid: &SpatialGrid) -> Result<Buffer<f64>> {
    kernel_of(ctx, grid, None)
}

/// [`kernel`] of the boundary `truncation` ([`coulomb_of`]).
pub fn kernel_of(
    ctx: &Context,
    grid: &SpatialGrid,
    truncation: Option<f64>,
) -> Result<Buffer<f64>> {
    kernel_in::<f64>(ctx, grid, truncation)
}

/// [`kernel_of`] in the scalar `R`: the wave vectors rounded once, the kernel and its alias
/// average formed in `R`.
pub fn kernel_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    truncation: Option<f64>,
) -> Result<Buffer<R>> {
    reciprocal::alias_mean_in::<R, R>(ctx, grid, move |g| coulomb_in(g, truncation))
}

/// The Gaussian ions at `g` (electron sign): `sum_A -Z_A exp(-sigma^2 G^2 / 2) exp(-i G.R_A)`.
pub fn ion_transform(sites: &Sites, g: [f64; 3]) -> Complex64 {
    ion_transform_in::<f64>(sites, g)
}

/// [`ion_transform`] at a wave vector in the scalar `R` (the centers, charges and the width are
/// rounded once); at `f64` it is `ion_transform`, operation for operation.
pub fn ion_transform_in<R: Real>(sites: &Sites, g: [R; 3]) -> Complex<R> {
    let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    let sigma = R::constant(sites.sigma);
    let envelope = (R::constant(-0.5) * sigma * sigma * g2).exp();
    let mut total = Complex::new(R::ZERO, R::ZERO);
    for atom in sites.atoms {
        let center = atom.center.map(R::constant);
        let angle = -(g[0] * center[0] + g[1] * center[1] + g[2] * center[2]);
        total += Complex::new(angle.cos(), angle.sin()) * (-R::constant(atom.charge) * envelope);
    }
    total
}

/// The Gaussian ions on the grid's reciprocal set, alias-averaged.
pub fn ion_charge(ctx: &Context, grid: &SpatialGrid, sites: &Sites) -> Result<Buffer<Complex64>> {
    ion_charge_in::<f64>(ctx, grid, sites)
}

/// [`ion_charge`] in the scalar `R`.
pub fn ion_charge_in<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    sites: &Sites,
) -> Result<Buffer<Complex<R>>> {
    sites.check()?;
    reciprocal::alias_mean_in::<R, Complex<R>>(ctx, grid, |g| ion_transform_in(sites, g))
}

/// Largest wave number `hats` and `ion_charge` evaluate on this grid, aliases
/// included: the `q_max` its `Shapes` must cover.
pub fn max_wavenumber(ctx: &Context, grid: &SpatialGrid) -> Result<f64> {
    let b = reciprocal::reciprocal_cell(grid)?;
    let shape = grid.index.shape();
    let norm = |g: [f64; 3]| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    let plain = (0..grid.index.points()).map(|at| norm(reciprocal::box_vector(&b, shape, at)));
    let table = reciprocal::alias_table(ctx, grid)?;
    Ok(plain
        .chain(table.vectors.iter().map(|v| norm(*v)))
        .fold(0., f64::max))
}

/// The bytes one wave vector of a block of `rows` transforms holds in the scalar `R` (16 per row
/// at float64).
fn vector_bytes<R>(rows: usize) -> usize {
    rows * 2 * std::mem::size_of::<R>() + 64
}

fn columns<R>(ctx: &Context, rows: usize) -> usize {
    (Transient::of(ctx).dense_bytes / vector_bytes::<R>(rows)).max(1)
}

/// `(channels, n)` row-major: every channel's compensation shape on the grid's
/// reciprocal set, alias-averaged. Grid points are processed in blocks of
/// `Transient::dense_bytes`.
pub fn hats(
    ctx: &Context,
    grid: &SpatialGrid,
    shapes: &Shapes,
    sites: &Sites,
) -> Result<Buffer<Complex64>> {
    hats_in::<f64>(ctx, grid, shapes, sites)
}

/// [`hats`] in the scalar `R`, formed and alias-averaged in `R` (the shape tables are `R`'s).
pub fn hats_in<R: PeriodicReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    shapes: &Shapes<R>,
    sites: &Sites,
) -> Result<Buffer<Complex<R>>> {
    sites.check()?;
    let rows = sites.channels.len();
    let shape = grid.index.shape();
    let n = grid.index.points();
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut out = ctx.allocate::<Complex<R>>(rows * n)?;
    if rows == 0 {
        return Ok(out);
    }
    let block = columns::<R>(ctx, rows);
    let _scratch = ctx.reserve(mandacaru_math::product(&[block, vector_bytes::<R>(rows)])?)?;
    let b = reciprocal::reciprocal_cell(grid)?;
    for start in (0..n).step_by(block) {
        let vectors: Vec<[f64; 3]> = (start..(start + block).min(n))
            .map(|at| reciprocal::box_vector(&b, shape, at))
            .collect();
        shapes.transforms(sites, &vectors, &mut out.as_mut_slice()[start..], n)?;
    }
    let table = reciprocal::alias_table(ctx, grid)?;
    let mut alias = vec![zero; block.min(table.len()).max(1) * rows];
    for range in table.blocks(block) {
        let count = range.len();
        if alias.len() < count * rows {
            alias.resize(count * rows, zero);
        }
        shapes.transforms(sites, &table.vectors[range.clone()], &mut alias, count)?;
        for row in 0..rows {
            table.combine_in::<R, Complex<R>>(
                &mut out.as_mut_slice()[row * n..(row + 1) * n],
                range.clone(),
                &alias[row * count..(row + 1) * count],
            );
        }
    }
    Ok(out)
}

/// `U[a, b]` (row-major, `channels x channels`), `U_ion[a]` and `E_ion`.
pub struct Couplings<R: Real = f64> {
    pub u: Buffer<Complex<R>>,
    pub u_ion: Buffer<Complex<R>>,
    pub e_ion: R,
}

/// `U[a,b] = (1/Omega) sum_{G != 0, |G| <= cutoff} g_a^*(G) (4 pi / G^2) g_b(G)`
/// plus the on-site tail beyond the cutoff on the diagonal, `U_ion[a]` the same
/// sum against the Gaussian ions and `E_ion = (1/2 Omega) sum 4 pi/G^2 |ion|^2`.
///
/// The sums over `G` add their terms in fixed units of [`Transient::unit`] vectors, each unit
/// into a running sum joined to the total when the unit is complete; the memory limit only sizes
/// the blocks of vectors held at a time (`Transient::chunk`), so it leaves the bits alone.
pub fn couplings(ctx: &Context, shapes: &Shapes, sites: &Sites, cutoff: f64) -> Result<Couplings> {
    couplings_of(ctx, shapes, sites, cutoff, None)
}

/// [`couplings`] with the kernel of the boundary `truncation` ([`coulomb_of`]). The on-site tail
/// beyond the cutoff is the periodic kernel's: its oscillating truncated part is below the
/// tail itself, which the compensation cutoff makes negligible.
pub fn couplings_of(
    ctx: &Context,
    shapes: &Shapes,
    sites: &Sites,
    cutoff: f64,
    truncation: Option<f64>,
) -> Result<Couplings> {
    couplings_in::<f64>(ctx, shapes, sites, cutoff, truncation)
}

/// [`couplings_of`] in the scalar `R`: the shape transforms, the kernel, the products and the
/// running sums are `R`'s. A float32 sum closes its unit every `UNIT_FLOAT32` times fewer wave
/// vectors than the float64 one (a long sequential float32 sum of positive terms loses
/// `sqrt(n)` epsilons); the float64 grouping is untouched.
pub fn couplings_in<R: PeriodicReal>(
    ctx: &Context,
    shapes: &Shapes<R>,
    sites: &Sites,
    cutoff: f64,
    truncation: Option<f64>,
) -> Result<Couplings<R>> {
    sites.check()?;
    let rows = sites.channels.len();
    let volume = R::constant(sites.volume());
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut u = ctx.allocate::<Complex<R>>(rows * rows)?;
    let mut u_ion = ctx.allocate::<Complex<R>>(rows)?;
    let mut e_ion = R::ZERO;
    let per_vector = vector_bytes::<R>(rows.max(1));
    let finer = if R::PRECISION == Precision::Float32 {
        UNIT_FLOAT32
    } else {
        1
    };
    let unit = Transient::unit(per_vector * finer);
    let block = Transient::of(ctx).chunk(per_vector).min(unit);
    let _scratch = ctx.reserve(mandacaru_math::product(&[block, vector_bytes::<R>(rows)])?)?;
    let _running = ctx.reserve(mandacaru_math::product(&[
        rows * rows + rows,
        2 * std::mem::size_of::<R>(),
    ])?)?;
    let mut f = vec![zero; rows * block];
    let mut weighted = vec![zero; block];
    let (mut k, mut ion) = (vec![R::ZERO; block], vec![zero; block]);
    // The running sums of the open unit, added to `u` and `u_ion` when it closes.
    let mut unit_u = vec![zero; rows * rows];
    let mut unit_ion = vec![zero; rows];
    let close = |total: &mut [Complex<R>], running: &mut [Complex<R>]| {
        for (t, r) in total.iter_mut().zip(running.iter_mut()) {
            *t += *r;
            *r = zero;
        }
    };
    // `E_ion` follows the same grouping at float32 (its terms are all positive, so a sequential
    // float32 sum over every wave vector loses `sqrt(n)` epsilons); the float64 sum stays one
    // sequential accumulator, bit for bit.
    let grouped = R::PRECISION == Precision::Float32;
    let mut unit_e = R::ZERO;
    let mut units = Units::new(unit);
    visit_lattice(&sites.reciprocal()?, cutoff, true, block, &mut |all| {
        for (piece, closes) in units.pieces(all.len()) {
            let vectors = &all[piece];
            let m = vectors.len();
            shapes.transforms(sites, vectors, &mut f[..rows * m], m)?;
            for (g, v) in vectors.iter().enumerate() {
                let v = v.map(R::constant);
                k[g] = coulomb_in(v, truncation);
                ion[g] = ion_transform_in(sites, v);
                let term = R::constant(0.5) * k[g] * ion[g].norm_sqr();
                if grouped {
                    unit_e += term;
                } else {
                    e_ion += term;
                }
            }
            for a in 0..rows {
                for g in 0..m {
                    weighted[g] = f[a * m + g].conj() * k[g];
                }
                for b in a..rows {
                    let mut sum = unit_u[a * rows + b];
                    for g in 0..m {
                        sum += weighted[g] * f[b * m + g];
                    }
                    unit_u[a * rows + b] = sum;
                }
                let mut sum = unit_ion[a];
                for g in 0..m {
                    sum += weighted[g] * ion[g];
                }
                unit_ion[a] = sum;
            }
            if closes {
                close(u.as_mut_slice(), &mut unit_u);
                close(u_ion.as_mut_slice(), &mut unit_ion);
                e_ion += std::mem::replace(&mut unit_e, R::ZERO);
            }
        }
        Ok(())
    })?;
    if units.open() {
        close(u.as_mut_slice(), &mut unit_u);
        close(u_ion.as_mut_slice(), &mut unit_ion);
        e_ion += std::mem::replace(&mut unit_e, R::ZERO);
    }
    if let Some(radius) = truncation {
        // The sums above leave out `G = 0`, where a periodic crystal's neutral cell has no term.
        // A cluster in a box has it: the interaction of the compact charges among themselves is
        // the whole `1 / r` inside the cut, and the density's own interaction with them and with
        // itself is solved in open space on the grid ([`crate::solver::open`]), not by the
        // kernel, so nothing else carries the `G = 0` term of the kernel's `2 pi R^2` times the
        // product of their charges.
        let k0 = R::constant(2. * PI * radius * radius);
        let mut at_zero = vec![zero; rows];
        shapes.transforms(sites, &[[0.; 3]], &mut at_zero, 1)?;
        let ion_zero = ion_transform_in(sites, [R::ZERO; 3]);
        e_ion += R::constant(0.5) * k0 * ion_zero.norm_sqr();
        for a in 0..rows {
            for b in a..rows {
                u.as_mut_slice()[a * rows + b] += at_zero[a].conj() * k0 * at_zero[b];
            }
            u_ion.as_mut_slice()[a] += at_zero[a].conj() * k0 * ion_zero;
        }
    }
    for a in 0..rows {
        for b in a..rows {
            let value = u.as_slice()[a * rows + b] / volume;
            u.as_mut_slice()[a * rows + b] = value;
            u.as_mut_slice()[b * rows + a] = value.conj();
        }
        u_ion.as_mut_slice()[a] /= volume;
        let (atom, l, _) = sites.channels[a];
        u.as_mut_slice()[a * rows + a] +=
            shapes.tail(sites.atoms[atom].compensation_radius, l, cutoff)?;
    }
    Ok(Couplings {
        u,
        u_ion,
        e_ion: e_ion / volume,
    })
}
