//! The exchange-correlation of a spinor molecule on the grid, on the four Pauli channels
//! (RD3.24, NC-2 and NC-3): LDA, PBE, PBE+rVV10 and the semilocal part of HSE06 through the (b2)
//! reduction layer ([`super::noncollinear_gga`]). The hybrid's one-center spheres take the same
//! layer on their radial fields (`paw::screened_polarization::vector`).
//!
//! The fields are the charge `n` and the magnetization `m = (m_x, m_y, m_z)` on the grid (the
//! smooth core in the charge, as the potential sees it), `[n | m_x | m_y | m_z]`. Their gradients are
//! the molecular nine-point stencil of [`xc::derivative`] applied to each channel (twelve arrays);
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
use super::{
    functional, invalid,
    noncollinear_gga::{self, Fields, Partials, Semilocal},
    nonlocal, xc,
};
use crate::{math::SpatialGrid, product, Buffer, Context, Result};

/// The energy and the four Pauli-channel potentials (`[v_0 | v_x | v_y | v_z]`) of a spinor
/// state.
pub struct Evaluation {
    pub energy: f64,
    pub potentials: Buffer<f64>,
}

/// The gradient of every channel of `fields` (`[channel][axis][point]`, twelve arrays).
fn gradients(ctx: &Context, grid: &SpatialGrid, fields: &[f64]) -> Result<Buffer<f64>> {
    let n = grid.index.points();
    let mut out = ctx.allocate::<f64>(product(&[12, n])?)?;
    for c in 0..4 {
        for axis in 0..3 {
            let at = (c * 3 + axis) * n..(c * 3 + axis + 1) * n;
            xc::derivative(
                grid,
                &fields[c * n..(c + 1) * n],
                axis,
                &mut out.as_mut_slice()[at],
            )?;
        }
    }
    Ok(out)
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

/// `potentials -= div(flux)` per channel, with the grid's skew-adjoint stencil.
fn subtract_divergence(
    ctx: &Context,
    grid: &SpatialGrid,
    potentials: &mut [f64],
    flux: &[f64],
) -> Result<()> {
    let n = grid.index.points();
    let mut work = ctx.allocate::<f64>(n)?;
    for c in 0..4 {
        for axis in 0..3 {
            let at = (c * 3 + axis) * n..(c * 3 + axis + 1) * n;
            xc::derivative(grid, &flux[at], axis, work.as_mut_slice())?;
            for k in 0..n {
                potentials[c * n + k] -= work.as_slice()[k];
            }
        }
    }
    Ok(())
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
    let n = check(grid, fields)?;
    let definition = functional(name)?;
    if !matches!(definition.semilocal, "lda" | "pbe" | "hse06") {
        return Err(invalid(
            "the noncollinear exchange-correlation is defined for lda, pbe, pbe+rvv10 and the semilocal part of hse06 (a meta-GGA takes the layer in RD3.24 NC-5)",
        ));
    }
    let point = Semilocal::new(name, relativistic)?;
    let gradient = definition.semilocal != "lda";
    let slopes = if gradient {
        gradients(ctx, grid, fields)?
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
    if let Some(b) = definition.nonlocal_b {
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
        for axis in 0..3 {
            xc::derivative(
                grid,
                total.as_slice(),
                axis,
                &mut slope.as_mut_slice()[axis * n..(axis + 1) * n],
            )?;
        }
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
        energy += terms.energy;
        let mut v_total = ctx.copy_slice(terms.density.as_slice())?;
        let mut work = ctx.allocate::<f64>(n)?;
        for axis in 0..3 {
            for k in 0..n {
                let weighted = total.as_slice()[k] > noncollinear_gga::WEIGHT_CUTOFF;
                work.as_mut_slice()[k] = if weighted {
                    2. * terms.sigma.as_slice()[k] * slope.as_slice()[axis * n + k]
                } else {
                    0.
                };
            }
            let mut divergence = ctx.allocate::<f64>(n)?;
            xc::derivative(grid, work.as_slice(), axis, divergence.as_mut_slice())?;
            for k in 0..n {
                v_total.as_mut_slice()[k] -= divergence.as_slice()[k];
            }
        }
        for k in 0..n {
            let v = v_total.as_slice()[k];
            potentials.as_mut_slice()[k] += v * share.as_slice()[k];
            let mu = (1..4)
                .map(|a| fields[a * n + k].powi(2))
                .sum::<f64>()
                .sqrt();
            if mu > 0. {
                for a in 0..3 {
                    potentials.as_mut_slice()[(a + 1) * n + k] +=
                        v * share.as_slice()[n + k] * fields[(a + 1) * n + k] / mu;
                }
            }
        }
    }
    if gradient {
        subtract_divergence(ctx, grid, potentials.as_mut_slice(), flux.as_slice())?;
    }
    Ok(Evaluation { energy, potentials })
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
        if definition.nonlocal_b.is_some()
            || !matches!(definition.semilocal, "lda" | "pbe" | "hse06")
        {
            return Err(invalid(
                "the noncollinear kernel is defined for lda, pbe and the semilocal part of hse06",
            ));
        }
        let point = Semilocal::new(name, relativistic)?;
        let gradient = definition.semilocal != "lda";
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
