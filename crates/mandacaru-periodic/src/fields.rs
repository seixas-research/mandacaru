//! Periodic meta-GGA fields, Bloch kinetic densities and their matrix action.
use super::{
    invalid,
    solver::{sym_field, sym_spin_fields, Spectral},
    Crystal, KPoint,
};
use crate::real::PeriodicReal;
use mandacaru_math::{
    fft::Fft3, product, projection::hermitian_density, projection::ComplexProjector, reciprocal,
    reciprocal::BlochSymbols, storage::MatrixSource, Buffer, Real, Result, C64,
};
use mandacaru_models::{self as models, grid_xc, grid_xc::GridReal, nonlocal};
use nalgebra::{DMatrix, RealField};
use num_complex::Complex;

/// Cartesian Bloch gradients for row-major orbital samples in the scalar `R` (the Bloch phase and
/// the wave-vector symbols are float64 geometry, rounded once into `R`).
pub fn bloch_gradients<R: Real>(
    ctx: &mandacaru_math::Context,
    grid: &mandacaru_math::SpatialGrid,
    k: [f64; 3],
    samples: &[Complex<R>],
    functions: usize,
) -> Result<Buffer<Complex<R>>> {
    let n = grid.index.points();
    if functions == 0
        || samples.len() != product(&[functions, n])?
        || k.iter().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "Bloch gradients need finite k and matching nonempty orbital samples",
        ));
    }
    let symbols = reciprocal::bloch(ctx, grid, k)?;
    let mut fft = Fft3::new(ctx, grid.index.shape())?;
    let mut phase = ctx.allocate::<Complex<R>>(n)?;
    for (index, value) in phase.as_mut_slice().iter_mut().enumerate() {
        let r = grid.point(index);
        let wide = C64::from_polar(1., k[0] * r[0] + k[1] * r[1] + k[2] * r[2]);
        *value = Complex::new(R::constant(wide.re), R::constant(wide.im));
    }
    let mut transformed = ctx.allocate::<Complex<R>>(n)?;
    let mut gradients = ctx.allocate::<Complex<R>>(product(&[3, functions, n])?)?;
    for orbital in 0..functions {
        for j in 0..n {
            transformed.as_mut_slice()[j] = samples[orbital * n + j] * phase.as_slice()[j].conj();
        }
        fft.transform(transformed.as_mut_slice(), false)?;
        for axis in 0..3 {
            let start = (axis * functions + orbital) * n;
            let row = &mut gradients.as_mut_slice()[start..start + n];
            for j in 0..n {
                row[j] = transformed.as_slice()[j]
                    * Complex::new(
                        R::ZERO,
                        R::constant(symbols.vectors.as_slice()[axis * n + j]),
                    );
            }
            fft.transform(row, true)?;
            for j in 0..n {
                row[j] *= phase.as_slice()[j];
            }
        }
    }
    Ok(gradients)
}

/// A kinetic-density guess from actual core-Hamiltonian Bloch orbitals.
/// Each SCF iteration replaces it with the new occupied orbital density.
pub(super) fn initial_kinetic_density<R: PeriodicReal>(
    c: &Crystal<R>,
    options: &super::Options,
) -> Result<Buffer<R>> {
    let m = c.m;
    let mut energies = Vec::new();
    let mut coefficients = Vec::new();
    let mut weights = Vec::new();
    for _ in 0..c.spins {
        for point in &c.points {
            let (eps, vectors) = mandacaru_math::linalg::eigen(
                point.lowdin.adjoint() * &point.fixed * &point.lowdin,
            )?;
            energies.push(eps);
            coefficients.push(&point.lowdin * vectors);
            weights.push(point.weight);
        }
    }
    // The orbitals are scalar: each holds a spin pair, also on a spinor crystal (whose own levels
    // hold one electron), or the guess would fill them with half the electrons they carry.
    let (_, occupations, _) = super::solver::occupations_of_levels(
        c,
        &energies,
        options,
        R::constant(mandacaru_math::derived::level_degeneracy(c.spins, false)),
    )?;
    let matrices: Vec<_> = coefficients
        .iter()
        .zip(&occupations)
        .map(|(vectors, occs)| {
            vectors
                * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                    m,
                    occs.iter().map(|f| Complex::new(*f, R::ZERO)),
                ))
                * vectors.adjoint()
        })
        .collect();
    let scalar = scalar_kinetic_density(c, &matrices)?;
    if !c.spinor || c.time_reversal {
        return Ok(scalar);
    }
    // A magnetic spinor starts from the unpolarized core-Hamiltonian tau in the charge channel.
    let n = c.grid.index.points();
    let mut out = c.context.allocate::<R>(c.field_channels() * n)?;
    out.as_mut_slice()[..n].copy_from_slice(scalar.as_slice());
    Ok(out)
}

pub struct Terms<R = f64> {
    pub energy: R,
    pub potential: Buffer<R>,
    pub kinetic_potential: Option<Buffer<R>>,
    /// `partial_c n_s` of the channels the functional differentiates, `(3 channels, n)` with row
    /// `3 s + c`: the two spin channels (half core included) of a collinear functional, the four
    /// Pauli channels (core in the charge) and, with rVV10, the total density of a magnetic spinor
    /// (`spinor::exchange_correlation`); a GGA only (the crystal stress differentiates the spectral
    /// gradient).
    pub gradients: Option<Buffer<R>>,
    /// `d f / d (partial_c n_s)`, the same layout: the flux whose divergence is in `potential`.
    pub flux: Option<Buffer<R>>,
    /// The charge and its squared gradient the rVV10 correlation was evaluated on (half core
    /// included, clamped as the energy saw them); `None` for a functional without it. The
    /// crystal stress differentiates the kernel's wave numbers on these ([`nonlocal::strain`]).
    pub nonlocal_source: Option<nonlocal::Source<R>>,
}

/// What the functional gives at its nodes before the flux divergence: the frame of
/// [`partials`].
pub(super) struct Partials<R = f64> {
    pub energy: R,
    /// `d f / d n_s`, two blocks of `n`, without the divergence of the flux.
    pub local: Buffer<R>,
    /// A meta-GGA's `d f / d tau_s`, `spins` blocks of `n`, zero where the kinetic density is
    /// negative.
    pub kinetic_potential: Option<Buffer<R>>,
    /// `partial_c n_s` the functional saw, `(6, n)` with row `3 s + c` (half core included).
    pub gradients: Buffer<R>,
    /// `d f / d (partial_c n_s)`, the same layout.
    pub flux: Buffer<R>,
    pub nonlocal_source: Option<nonlocal::Source<R>>,
}

/// The grid nodes of one task of the point evaluation of [`partials_in`].
const POINT_BLOCK: usize = 4096;

/// The semilocal functional of the spin layout `spins` of `rho` (and `tau`): one block holds the
/// total, two the spin channels. `spins` is an argument because a spinor crystal (`c.spins = 1`)
/// hands its own layout: one block for time reversal, two frame spin fields for the meta-GGA's
/// local frame; every other caller passes `c.spins`.
pub fn evaluate(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    tau: Option<&[f64]>,
    spins: usize,
) -> Result<Terms> {
    evaluate_with(c, super::solver::GridFftRef::Float64(fft), rho, tau, spins)
}

pub(crate) fn evaluate_with(
    c: &Crystal,
    fft: super::solver::GridFftRef<'_>,
    rho: &[f64],
    tau: Option<&[f64]>,
    spins: usize,
) -> Result<Terms> {
    match fft {
        super::solver::GridFftRef::Float64(fft) => evaluate_in(c, fft, rho, tau, spins),
        fft @ super::solver::GridFftRef::Float32(_) => evaluate_twin(c, fft, rho, tau, spins),
    }
}

/// [`evaluate`] in the scalar `R` of the crystal: the fields, the functional and the sums are all
/// of it.
pub fn evaluate_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    tau: Option<&[R]>,
    spins: usize,
) -> Result<Terms<R>> {
    let _stage = c.context.stage("exchange-correlation");
    let gradient = models::functional(&c.functional)?.semilocal.gradient();
    let Partials {
        energy,
        mut local,
        kinetic_potential,
        gradients,
        flux,
        nonlocal_source,
    } = partials_in(c, fft, rho, tau, spins)?;
    if gradient {
        let n = c.grid.index.points();
        let mut work = c.context.allocate::<R>(n)?;
        grid_xc::subtract_divergence(
            &mut super::solver::SpectralIn::new(c, fft)?,
            flux.as_slice(),
            2,
            n,
            local.as_mut_slice(),
            work.as_mut_slice(),
        )?;
    }
    Ok(Terms {
        energy,
        potential: vanish_below_zero(c, rho, spins, local.as_slice())?,
        kinetic_potential,
        gradients: gradient.then_some(gradients),
        flux: gradient.then_some(flux),
        nonlocal_source,
    })
}

/// [`evaluate_with`] of a crystal whose grid fields are float64 buffers solved with float32
/// transforms and point functions (the twin the generic [`evaluate_in`] replaces).
fn evaluate_twin(
    c: &Crystal,
    mut fft: super::solver::GridFftRef<'_>,
    rho: &[f64],
    tau: Option<&[f64]>,
    spins: usize,
) -> Result<Terms> {
    let _stage = c.context.stage("exchange-correlation");
    let gradient = models::functional(&c.functional)?.semilocal.gradient();
    let Partials {
        energy,
        mut local,
        kinetic_potential,
        gradients,
        flux,
        nonlocal_source,
    } = partials_twin(c, &mut fft, rho, tau, spins)?;
    if gradient {
        let n = c.grid.index.points();
        let mut work = c.context.allocate::<f64>(n)?;
        grid_xc::subtract_divergence(
            &mut Spectral::new(c, fft.reborrow())?,
            flux.as_slice(),
            2,
            n,
            local.as_mut_slice(),
            work.as_mut_slice(),
        )?;
    }
    Ok(Terms {
        energy,
        potential: vanish_below_zero(c, rho, spins, local.as_slice())?,
        kinetic_potential,
        gradients: gradient.then_some(gradients),
        flux: gradient.then_some(flux),
        nonlocal_source,
    })
}

/// The exchange-correlation energy of [`evaluate`], without its potentials.
pub(super) fn energy_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    spins: usize,
) -> Result<R> {
    Ok(partials_in(c, fft, rho, None, spins)?.energy)
}

/// [`energy_in`] of a meta-GGA: the energy at the kinetic-energy density `tau` of the states.
pub(super) fn energy_with_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    tau: Option<&[R]>,
    spins: usize,
) -> Result<R> {
    Ok(partials_in(c, fft, rho, tau, spins)?.energy)
}

/// [`energy_in`] of a crystal whose grid fields are float64 buffers (the float32 twin included).
pub(super) fn energy(
    c: &Crystal,
    fft: super::solver::GridFftRef<'_>,
    rho: &[f64],
    spins: usize,
) -> Result<f64> {
    match fft {
        super::solver::GridFftRef::Float64(fft) => energy_in(c, fft, rho, spins),
        mut fft @ super::solver::GridFftRef::Float32(_) => {
            Ok(partials_twin(c, &mut fft, rho, None, spins)?.energy)
        }
    }
}

/// `local` of the spin layout `spins` of `rho` where the density the functional saw is positive,
/// zero where its clamp at zero acted.
pub(super) fn vanish_below_zero<R: PeriodicReal>(
    c: &Crystal<R>,
    rho: &[R],
    spins: usize,
    local: &[R],
) -> Result<Buffer<R>> {
    let n = c.grid.index.points();
    let half = R::constant(0.5);
    let mut potential = c.context.allocate::<R>(spins * n)?;
    for s in 0..spins {
        for k in 0..n {
            let raw = if spins == 1 {
                rho[k] + c.core.as_slice()[k]
            } else {
                rho[s * n + k] + half * c.core.as_slice()[k]
            };
            potential.as_mut_slice()[s * n + k] = if raw < R::ZERO {
                R::ZERO
            } else {
                local[s * n + k]
            };
        }
    }
    Ok(potential)
}

/// The functional at the nodes of `rho` (and `tau`) in the scalar `R` of the crystal, as
/// [`evaluate`] but without the divergence of the flux in `local`; the gradients of the two spin
/// channels are the spectral derivatives of the clamped densities (see [`partials_twin`] for the
/// gradients a spinor crystal supplies).
pub(super) fn partials_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut Fft3<R>,
    rho: &[R],
    tau: Option<&[R]>,
    spins: usize,
) -> Result<Partials<R>> {
    let ctx = &c.context;
    let definition = models::functional(&c.functional)?;
    let gradient = definition.semilocal.gradient();
    let n = c.grid.index.points();
    if rho.len() != product(&[spins, n])?
        || rho.iter().any(|v| !v.is_finite_value())
        || tau.is_some_and(|v| v.len() != rho.len() || v.iter().any(|v| !v.is_finite_value()))
        || (definition.requires_tau && (tau.is_none() || c.core_tau.is_none()))
    {
        return Err(invalid(
            "periodic XC needs matching spin fields and actual kinetic densities for a meta-GGA",
        ));
    }
    let (half, two) = (R::constant(0.5), R::constant(2.));
    let mut densities = ctx.allocate::<R>(2 * n)?;
    let mut kinetic = ctx.allocate::<R>(2 * n)?;
    for s in 0..2 {
        for k in 0..n {
            densities.as_mut_slice()[s * n + k] = RealField::max(
                if spins == 1 {
                    half * rho[k]
                } else {
                    rho[s * n + k]
                } + half * c.core.as_slice()[k],
                R::ZERO,
            );
            kinetic.as_mut_slice()[s * n + k] = RealField::max(
                tau.map_or(R::ZERO, |t| {
                    if spins == 1 {
                        half * t[k]
                    } else {
                        t[s * n + k]
                    }
                }),
                R::ZERO,
            ) + half
                * c.core_tau.as_ref().map_or(R::ZERO, |t| t.as_slice()[k]);
        }
    }
    let mut gradients = ctx.allocate::<R>(6 * n)?;
    let mut sigma = ctx.allocate::<R>(3 * n)?;
    // LDA reads no gradient: its contractions stay zero.
    if gradient {
        grid_xc::field_gradients(
            &mut super::solver::SpectralIn::new(c, fft)?,
            densities.as_slice(),
            2,
            n,
            gradients.as_mut_slice(),
        )?;
    }
    for k in 0..n {
        if densities.as_slice()[k] + densities.as_slice()[n + k] > R::WEIGHT_CUTOFF {
            let s = grid_xc::contractions(gradients.as_slice(), n, k);
            sigma.as_mut_slice()[k] = s[0];
            sigma.as_mut_slice()[n + k] = s[1];
            sigma.as_mut_slice()[2 * n + k] = s[2];
        }
    }
    let mut nonlocal_source = None;
    let nonlocal = if let Some(b) = definition.nonlocal_b {
        let mut total = ctx.allocate::<R>(n)?;
        let mut total_sigma = ctx.allocate::<R>(n)?;
        for k in 0..n {
            total.as_mut_slice()[k] = densities.as_slice()[k] + densities.as_slice()[n + k];
            total_sigma.as_mut_slice()[k] = RealField::max(
                sigma.as_slice()[k] + two * sigma.as_slice()[n + k] + sigma.as_slice()[2 * n + k],
                R::ZERO,
            );
        }
        let terms = R::nonlocal(ctx, &c.grid, total.as_slice(), total_sigma.as_slice(), b)?;
        nonlocal_source = Some(nonlocal::Source {
            density: total,
            sigma: total_sigma,
        });
        Some(terms)
    } else {
        None
    };
    let mut local = ctx.allocate::<R>(2 * n)?;
    let mut vtau = definition
        .requires_tau
        .then(|| ctx.allocate::<R>(spins * n))
        .transpose()?;
    let mut flux = ctx.allocate::<R>(6 * n)?;
    // The point values summed first (in runs, for the scalar that needs them) and scaled once by
    // the volume element.
    let mut sum = grid_xc::RunningSum::<R>::new();
    let relativistic = c.relativistic && definition.semilocal.relativistic_exchange();
    // The functional at every node, a block of nodes to a worker (the nodes do not read each
    // other); everything that depends on the order of the nodes, the sum above all, is done below
    // in the order of the nodes, so the numbers are the same on any number of workers.
    let evaluated = {
        let (dens, sig, kin) = (densities.as_slice(), sigma.as_slice(), kinetic.as_slice());
        let kind = definition.semilocal;
        let blocks: Vec<Result<Vec<(R, [R; 7])>>> = ctx.run(|| {
            mandacaru_kernels::runtime::run_tasks((0..n).step_by(POINT_BLOCK).map(|first| {
                move || {
                    (first..(first + POINT_BLOCK).min(n))
                        .map(|k| {
                            R::point(
                                kind,
                                [
                                    dens[k],
                                    dens[n + k],
                                    sig[k],
                                    sig[n + k],
                                    sig[2 * n + k],
                                    kin[k],
                                    kin[n + k],
                                ],
                                relativistic,
                            )
                        })
                        .collect()
                }
            }))
        });
        let mut all = Vec::with_capacity(n);
        for block in blocks {
            all.extend(block?);
        }
        all
    };
    for (k, &(value, mut partial)) in evaluated.iter().enumerate() {
        sum.add(value);
        if let Some(nl) = &nonlocal {
            partial[0] += nl.density.as_slice()[k];
            partial[1] += nl.density.as_slice()[k];
            partial[2] += nl.sigma.as_slice()[k];
            partial[3] += two * nl.sigma.as_slice()[k];
            partial[4] += nl.sigma.as_slice()[k];
        }
        local.as_mut_slice()[k] = partial[0];
        local.as_mut_slice()[n + k] = partial[1];
        if let (Some(v), Some(tau)) = (&mut vtau, tau) {
            for s in 0..spins {
                v.as_mut_slice()[s * n + k] = if tau[s * n + k] < R::ZERO {
                    R::ZERO
                } else {
                    partial[5 + s]
                };
            }
        }
        if gradient && densities.as_slice()[k] + densities.as_slice()[n + k] > R::WEIGHT_CUTOFF {
            grid_xc::store_flux(
                [partial[2], partial[3], partial[4]],
                gradients.as_slice(),
                n,
                k,
                flux.as_mut_slice(),
            );
        }
    }
    let energy = nonlocal.as_ref().map_or(R::ZERO, |t| t.energy)
        + sum.value() * R::constant(c.grid.index.dv());
    Ok(Partials {
        energy,
        local,
        kinetic_potential: vtau,
        gradients,
        flux,
        nonlocal_source,
    })
}

/// The functional at the nodes of `rho` (and `tau`), as [`evaluate`] but without the divergence
/// of the flux in `local`. The gradients of the two spin channels are the spectral derivatives of
/// the clamped densities, or the gradients `supplied` (`(6, n)`, row `3 s + c`, of the valence
/// densities `rho` only: the half core's gradient is added here, and the clamp does not touch
/// them): a spinor meta-GGA hands the frame projections of the Pauli gradients
/// (`models::noncollinear::rotate_gradients`), and takes the divergence on the Pauli channels.
pub(super) fn partials_twin(
    c: &Crystal,
    fft: &mut super::solver::GridFftRef<'_>,
    rho: &[f64],
    tau: Option<&[f64]>,
    spins: usize,
) -> Result<Partials> {
    let ctx = &c.context;
    let definition = models::functional(&c.functional)?;
    let gradient = definition.semilocal.gradient();
    let n = c.grid.index.points();
    if rho.len() != product(&[spins, n])?
        || rho.iter().any(|v| !v.is_finite())
        || tau.is_some_and(|v| v.len() != rho.len() || v.iter().any(|v| !v.is_finite()))
        || (definition.requires_tau && (tau.is_none() || c.core_tau.is_none()))
    {
        return Err(invalid(
            "periodic XC needs matching spin fields and actual kinetic densities for a meta-GGA",
        ));
    }
    let mut densities = ctx.allocate::<f64>(2 * n)?;
    let mut kinetic = ctx.allocate::<f64>(2 * n)?;
    for s in 0..2 {
        for k in 0..n {
            densities.as_mut_slice()[s * n + k] = (if spins == 1 {
                0.5 * rho[k]
            } else {
                rho[s * n + k]
            } + 0.5 * c.core.as_slice()[k])
                .max(0.);
            kinetic.as_mut_slice()[s * n + k] = tau
                .map_or(0., |t| if spins == 1 { 0.5 * t[k] } else { t[s * n + k] })
                .max(0.)
                + 0.5 * c.core_tau.as_ref().map_or(0., |t| t.as_slice()[k]);
        }
    }
    let mut gradients = ctx.allocate::<f64>(6 * n)?;
    let mut sigma = ctx.allocate::<f64>(3 * n)?;
    // LDA reads no gradient: its contractions stay zero.
    if gradient {
        grid_xc::field_gradients(
            &mut Spectral::new(c, fft.reborrow())?,
            densities.as_slice(),
            2,
            n,
            gradients.as_mut_slice(),
        )?;
    }
    for k in 0..n {
        if densities.as_slice()[k] + densities.as_slice()[n + k] > grid_xc::WEIGHT_CUTOFF {
            let s = grid_xc::contractions(gradients.as_slice(), n, k);
            sigma.as_mut_slice()[k] = s[0];
            sigma.as_mut_slice()[n + k] = s[1];
            sigma.as_mut_slice()[2 * n + k] = s[2];
        }
    }
    let mut nonlocal_source = None;
    let nonlocal = if let Some(b) = definition.nonlocal_b {
        let mut total = ctx.allocate::<f64>(n)?;
        let mut total_sigma = ctx.allocate::<f64>(n)?;
        for k in 0..n {
            total.as_mut_slice()[k] = densities.as_slice()[k] + densities.as_slice()[n + k];
            total_sigma.as_mut_slice()[k] =
                (sigma.as_slice()[k] + 2. * sigma.as_slice()[n + k] + sigma.as_slice()[2 * n + k])
                    .max(0.);
        }
        let terms = nonlocal::evaluate(
            ctx,
            &c.grid,
            total.as_slice(),
            total_sigma.as_slice(),
            nonlocal::Options {
                b,
                ..Default::default()
            },
        )?;
        nonlocal_source = Some(nonlocal::Source {
            density: total,
            sigma: total_sigma,
        });
        Some(terms)
    } else {
        None
    };
    let mut local = ctx.allocate::<f64>(2 * n)?;
    let mut vtau = definition
        .requires_tau
        .then(|| ctx.allocate::<f64>(spins * n))
        .transpose()?;
    let mut flux = ctx.allocate::<f64>(6 * n)?;
    // The point values summed first and scaled once by the volume element.
    let mut sum = 0.;
    for k in 0..n {
        let point = [
            densities.as_slice()[k],
            densities.as_slice()[n + k],
            sigma.as_slice()[k],
            sigma.as_slice()[n + k],
            sigma.as_slice()[2 * n + k],
            kinetic.as_slice()[k],
            kinetic.as_slice()[n + k],
        ];
        let relativistic = c.relativistic && definition.semilocal.relativistic_exchange();
        // The twin's grid fields are float64 buffers: the point is formed in float32 and widened
        // (a float64 island that goes with the twin).
        let (value, mut partial) = {
            let (value, partial) = <f32 as GridReal>::point(
                definition.semilocal,
                point.map(|v| v as f32),
                relativistic,
            )?;
            (f64::from(value), partial.map(f64::from))
        };
        sum += value;
        if let Some(nl) = &nonlocal {
            partial[0] += nl.density.as_slice()[k];
            partial[1] += nl.density.as_slice()[k];
            partial[2] += nl.sigma.as_slice()[k];
            partial[3] += 2. * nl.sigma.as_slice()[k];
            partial[4] += nl.sigma.as_slice()[k];
        }
        local.as_mut_slice()[k] = partial[0];
        local.as_mut_slice()[n + k] = partial[1];
        if let (Some(v), Some(tau)) = (&mut vtau, tau) {
            for s in 0..spins {
                v.as_mut_slice()[s * n + k] = if tau[s * n + k] < 0. {
                    0.
                } else {
                    partial[5 + s]
                };
            }
        }
        if gradient
            && densities.as_slice()[k] + densities.as_slice()[n + k] > grid_xc::WEIGHT_CUTOFF
        {
            grid_xc::store_flux(
                [partial[2], partial[3], partial[4]],
                gradients.as_slice(),
                n,
                k,
                flux.as_mut_slice(),
            );
        }
    }
    let energy = nonlocal.as_ref().map_or(0., |t| t.energy) + sum * c.grid.index.dv();
    Ok(Partials {
        energy,
        local,
        kinetic_potential: vtau,
        gradients,
        flux,
        nonlocal_source,
    })
}

/// The Cartesian gradient of every Bloch orbital of a k-point along `axis` on the grid, in the
/// scalar `R` of the crystal.
fn orbital_gradient_in<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    axis: usize,
    symbols: &BlochSymbols,
    fft: &mut Fft3<R>,
) -> Result<Buffer<Complex<R>>> {
    let n = c.grid.index.points();
    let mut gradient = c.context.allocate::<Complex<R>>(product(&[c.m, n])?)?;
    let mut phase = c.context.allocate::<Complex<R>>(n)?;
    let mut staged = c.context.allocate::<Complex<R>>(n)?;
    for (k, value) in phase.as_mut_slice().iter_mut().enumerate() {
        let r = c.grid.point(k);
        let wide = C64::from_polar(1., (0..3).map(|a| data.k[a] * r[a]).sum());
        *value = Complex::new(R::constant(wide.re), R::constant(wide.im));
    }
    for a in 0..c.m {
        // One orbital row at a time: a stack on disk is never read back whole.
        let samples = R::rows(&data.psi, a * n, staged.as_mut_slice())?;
        let row = &mut gradient.as_mut_slice()[a * n..(a + 1) * n];
        for (k, value) in row.iter_mut().enumerate() {
            *value = samples[k] * phase.as_slice()[k].conj();
        }
        fft.transform(row, false)?;
        for (k, value) in row.iter_mut().enumerate() {
            *value *= Complex::new(
                R::ZERO,
                R::constant(symbols.vectors.as_slice()[axis * n + k]),
            );
        }
        fft.transform(row, true)?;
        for (k, value) in row.iter_mut().enumerate() {
            *value *= phase.as_slice()[k];
        }
    }
    Ok(gradient)
}

/// The group average of polar vector fields over the crystal's kept operations (`fields` and
/// `out` hold `[channel][axis][node]`, one block of three components per channel): the current
/// density a k-sum over the stars of the operations leaves incomplete, `j(r) <- (1/|G|) sum_g
/// R_g^T j(g r)`. A unitary operation only: a crystal that exchanges its spin channels or keeps
/// an anti-unitary operation is refused, since a current is odd under time reversal and the
/// exchange is not built for it. The identity on a crystal that kept no operation.
pub fn sym_polar_fields<R: PeriodicReal>(
    c: &Crystal<R>,
    fields: &[R],
    out: &mut [R],
) -> Result<()> {
    let block = 3 * c.grid.index.points();
    if fields.len() != out.len() || fields.len() % block != 0 {
        return Err(invalid(
            "polar vector fields must be whole [axis][node] blocks of the grid",
        ));
    }
    if c.permutations.is_empty() {
        out.copy_from_slice(fields);
        return Ok(());
    }
    let rotations = unitary_rotations(c)?;
    if super::solver::spin_flips(c)?.is_some() {
        return Err(invalid(
            "a current is symmetrized by unitary operations that keep each spin channel",
        ));
    }
    // The rotations are geometry (float64) and are rounded once to the scalar of the fields.
    let inverse: Vec<nalgebra::Matrix3<R>> = rotations
        .iter()
        .map(|r| r.transpose().map(R::constant))
        .collect();
    for (field, out) in fields.chunks(block).zip(out.chunks_mut(block)) {
        crate::node_map::average_blocks(
            c.grid.index.shape(),
            &c.permutations,
            &inverse,
            field,
            out,
        );
    }
    Ok(())
}

/// The rotations of the operations a reduced crystal kept, which must all be unitary: a current
/// is odd under time reversal, so an anti-unitary operation does not complete it as it does a
/// density.
fn unitary_rotations<R: PeriodicReal>(c: &Crystal<R>) -> Result<&[nalgebra::Matrix3<f64>]> {
    let description = c.description.as_ref();
    let group = description
        .and_then(|d| d.point_group.as_ref())
        .filter(|g| g.len() == c.permutations.len())
        .ok_or_else(|| {
            invalid("symmetrizing a current needs the point group of the kept operations")
        })?;
    let anti_unitary = description
        .and_then(|d| d.operations.as_ref())
        .and_then(|o| o.anti_unitary.as_ref())
        .is_some_and(|flags| flags.iter().any(|&anti| anti));
    if anti_unitary {
        return Err(invalid(
            "a current is symmetrized by unitary operations that keep each spin channel",
        ));
    }
    Ok(group.rotations())
}

/// The group average of a spinor crystal's current densities (`fields` and `out` hold
/// `[channel][axis][node]`, `channel` the Pauli channels of [`Crystal::field_channels`]): the
/// charge current (channel 0) is a polar vector and completed as [`sym_polar_fields`] does; the
/// spin current of channels 1 to 3 has a spin index (an axial vector) and a space index (a polar
/// one), so an operation maps its nine components by `det R (R^T kron R^T)`:
/// `j(r) <- (1/|G|) sum_g det(R_g) (R_g^T kron R_g^T) j(g r)`. Unitary operations only, and the
/// identity on a crystal that kept none.
pub fn sym_spinor_currents<R: PeriodicReal>(
    c: &Crystal<R>,
    fields: &[R],
    out: &mut [R],
) -> Result<()> {
    let block = 3 * c.grid.index.points();
    if !c.spinor
        || fields.len() != out.len()
        || fields.len() != c.field_channels() * block
        || !matches!(fields.len() / block, 1 | 4)
    {
        return Err(invalid(
            "spinor currents must be one charge block or four Pauli blocks of [axis][node]",
        ));
    }
    if c.permutations.is_empty() {
        out.copy_from_slice(fields);
        return Ok(());
    }
    let rotations = unitary_rotations(c)?;
    let shape = c.grid.index.shape();
    let transposed: Vec<nalgebra::Matrix3<f64>> = rotations.iter().map(|r| r.transpose()).collect();
    let polar: Vec<nalgebra::Matrix3<R>> = transposed.iter().map(|r| r.map(R::constant)).collect();
    crate::node_map::average_blocks(
        shape,
        &c.permutations,
        &polar,
        &fields[..block],
        &mut out[..block],
    );
    if fields.len() > block {
        let tensor: Vec<nalgebra::SMatrix<R, 9, 9>> = transposed
            .iter()
            .zip(rotations)
            .map(|(transposed, rotation)| {
                let sign = rotation.determinant().signum();
                // The component of spin axis `a` and space axis `i` sits at `3 a + i`; the table
                // is geometry, rounded once to the scalar of the currents.
                nalgebra::SMatrix::from_fn(|row, col| {
                    R::constant(
                        sign * transposed[(row / 3, col / 3)] * transposed[(row % 3, col % 3)],
                    )
                })
            })
            .collect();
        crate::node_map::average_blocks(
            shape,
            &c.permutations,
            &tensor,
            &fields[block..],
            &mut out[block..],
        );
    }
    Ok(())
}

/// `tau` of a spinor crystal summed over its k-points (`raw`, one block per field channel),
/// completed by the kept operations and clamped: a time-reversal crystal keeps its charge
/// channel, a magnetic one its four Pauli channels (an axial vector in the last three).
pub(crate) fn complete_spinor_kinetic<R: PeriodicReal>(
    c: &Crystal<R>,
    raw: &[R],
) -> Result<Buffer<R>> {
    let n = c.grid.index.points();
    let channels = c.field_channels();
    if raw.len() != channels * n {
        return Err(invalid(
            "a spinor kinetic density has one block per field channel",
        ));
    }
    let mut out = c.context.allocate::<R>(channels * n)?;
    if c.time_reversal {
        sym_field(c, &raw[..n], out.as_mut_slice());
    } else {
        super::solver::sym_pauli_fields(c, raw, out.as_mut_slice())?;
    }
    for value in &mut out.as_mut_slice()[..n] {
        *value = value.max(R::ZERO);
    }
    Ok(out)
}

/// `tau` of the density matrices, one block per field channel: the spin channels of a collinear
/// crystal, or for a spinor the Pauli channels `(tau_0, tau_x, tau_y, tau_z)` (only `tau_0` with
/// time reversal), in the layout of [`super::spinor::density`].
pub fn kinetic_density<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<Buffer<R>> {
    if c.spinor {
        return spinor_kinetic_density(c, matrices);
    }
    scalar_kinetic_density(c, matrices)
}

/// The spinor kinetic density: `tau_a = 1/2 sum_k w_k sum_axis (d chi)^+ D_a (d chi)` with
/// `D_a = models::noncollinear::component(D_k, m, a)`, the components [`super::spinor::density`] builds the
/// charge and magnetization from, so `tau` and the density share one convention. Like the spinor
/// density, a time-reversal crystal keeps the symmetrized charge channel only, and a magnetic one
/// keeps its four Pauli channels, completed by the kept operations ([`complete_spinor_kinetic`]:
/// the charge channel as a scalar, the last three as an axial vector).
fn spinor_kinetic_density<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<Buffer<R>> {
    if matrices.len() != c.points.len() {
        return Err(invalid(
            "a spinor kinetic density needs one matrix per k-point",
        ));
    }
    let n = c.grid.index.points();
    let channels = c.field_channels();
    let half = R::constant(0.5);
    let mut raw = c.context.allocate::<R>(channels * n)?;
    let mut fft = Fft3::<R>::new(&c.context, c.grid.index.shape())?;
    for (k, data) in c.points.iter().enumerate() {
        let matrix = matrices[k].matrix(&c.context)?;
        if matrix.shape() != (2 * c.m, 2 * c.m) {
            return Err(invalid("spinor matrix dimensions disagree with the basis"));
        }
        let symbols = reciprocal::bloch(&c.context, &c.grid, data.k)?;
        for axis in 0..3 {
            let gradient = orbital_gradient_in(c, data, axis, &symbols, &mut fft)?;
            for a in 0..channels {
                let d = mandacaru_models::noncollinear::component(&matrix, c.m, a);
                let density = hermitian_density(&c.context, gradient.as_slice(), &d, n)?;
                for i in 0..n {
                    raw.as_mut_slice()[a * n + i] += half * data.weight * density.as_slice()[i];
                }
            }
        }
    }
    complete_spinor_kinetic(c, raw.as_slice())
}

fn scalar_kinetic_density<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<Buffer<R>> {
    if matrices.len() != c.spins * c.points.len() {
        return Err(invalid(
            "kinetic density needs a matrix for each spin and k-point",
        ));
    }
    let n = c.grid.index.points();
    let half = R::constant(0.5);
    let mut raw = c.context.allocate::<R>(c.spins * n)?;
    let mut fft = Fft3::<R>::new(&c.context, c.grid.index.shape())?;
    for (k, data) in c.points.iter().enumerate() {
        let symbols = reciprocal::bloch(&c.context, &c.grid, data.k)?;
        for axis in 0..3 {
            let gradient = orbital_gradient_in(c, data, axis, &symbols, &mut fft)?;
            for s in 0..c.spins {
                let matrix = matrices[s * c.points.len() + k].matrix(&c.context)?;
                let density = hermitian_density(&c.context, gradient.as_slice(), &matrix, n)?;
                for i in 0..n {
                    raw.as_mut_slice()[s * n + i] += half * data.weight * density.as_slice()[i];
                }
            }
        }
    }
    let mut result = c.context.allocate::<R>(c.spins * n)?;
    sym_spin_fields(c, raw.as_slice(), result.as_mut_slice())?;
    for value in result.as_mut_slice() {
        *value = value.max(R::ZERO);
    }
    Ok(result)
}

pub fn kinetic_operator(c: &Crystal, data: &KPoint, potential: &[f64]) -> Result<Buffer<C64>> {
    kinetic_operator_in(c, data, potential)
}

/// [`kinetic_operator`] in the scalar `R` of the crystal: the orbital gradients, the field and the
/// projections are all of it (the phases and the wave vectors are geometry, rounded once).
pub fn kinetic_operator_in<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    potential: &[R],
) -> Result<Buffer<Complex<R>>> {
    let n = c.grid.index.points();
    if potential.len() != n {
        return Err(invalid("kinetic potential must match the periodic grid"));
    }
    let mut result = c.context.allocate::<Complex<R>>(product(&[c.m, c.m])?)?;
    let mut field = c.context.allocate::<R>(n)?;
    for (to, from) in field.as_mut_slice().iter_mut().zip(potential) {
        *to = R::constant(0.5) * R::constant(c.grid.index.dv()) * *from;
    }
    let symbols = reciprocal::bloch(&c.context, &c.grid, data.k)?;
    let mut fft = Fft3::<R>::new(&c.context, c.grid.index.shape())?;
    for axis in 0..3 {
        let gradient = orbital_gradient_in(c, data, axis, &symbols, &mut fft)?;
        let mut projector = ComplexProjector::new(&c.context, gradient.as_slice(), c.m, n)?;
        let matrix = projector.project(field.as_slice())?;
        for (to, from) in result.as_mut_slice().iter_mut().zip(matrix) {
            *to += from;
        }
    }
    Ok(result)
}
