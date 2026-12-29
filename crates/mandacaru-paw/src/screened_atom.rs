//! The one-center terms of a screened hybrid for one species, independent of any
//! molecule or crystal: `Delta W` under `erfc(omega R)/R`, built from the bare
//! tensor minus its `erf` part, and the reference atom's frozen short-range
//! semilocal exchange.
//!
//! The input is a species (its radial tables as a [`SpeciesView`], with the
//! reference density matrix of every channel), its projector layout and the
//! screening `omega`; nothing here knows how the projectors are projected on a
//! basis, so the molecular and the periodic engines call it alike.
use super::{
    invalid,
    onecenter::{Basis as ProjectorBasis, Channel as WaveChannel},
    onecenter_terms::{frozen_terms_in, lit, Occupied, SphereExchange},
    pair_tables::{check, pair_tensor, Projector, SpeciesView, Tables, POINTS},
    screened_polarization::Polarization,
};
use mandacaru_math::{
    linalg::real_eigen, product, raised_tolerance, smearing::Erfc, spline::simpson_weights,
    Context, Real, Result,
};
use mandacaru_models::xc::Scalar;
use nalgebra::DMatrix;

/// The scalars the one-center screened terms of a species can be formed in: the arithmetic of the
/// radial kernels, the error function and the semilocal exchange functionals.
pub trait ScreenedReal: Real + Erfc + Scalar {}
impl<T: Real + Erfc + Scalar> ScreenedReal for T {}

/// The long-range part `erf(omega R)/R` of the Coulomb kernel, contracted once
/// with every pair table: `ae[l][pair][i] = w_i (K_l (w rho_pair))_i`, so that the
/// long-range form of two pair densities is a dot product.
pub struct LongRange<R: Real = f64> {
    pub ae: Vec<Vec<Vec<R>>>,
    pub compensated: Vec<Vec<Vec<R>>>,
}
impl<R: Real + Erfc> LongRange<R> {
    fn new(ctx: &Context, t: &Tables<R>, omega: f64) -> Result<Self> {
        let levels: Vec<usize> = (0..=t.lmax).collect();
        let kernels = crate::onecenter_radial::long_range_radial_kernel_rows_in(
            ctx,
            &t.r,
            &t.r,
            &levels,
            omega,
            None,
            0..t.r.len(),
        )?;
        let weights: Vec<R> = simpson_weights(&t.r)?
            .into_iter()
            .zip(&t.r)
            .map(|(w, &r)| w * r * r)
            .collect();
        let contract = |kernel: &[R], pair: &[R]| -> Vec<R> {
            let weighted: Vec<R> = pair.iter().zip(&weights).map(|(v, w)| *v * *w).collect();
            (0..POINTS)
                .map(|i| {
                    weights[i]
                        * kernel[i * POINTS..(i + 1) * POINTS]
                            .iter()
                            .zip(&weighted)
                            .map(|(k, v)| *k * *v)
                            .fold(-R::ZERO, |sum, term| sum + term)
                })
                .collect()
        };
        Ok(Self {
            ae: kernels
                .iter()
                .map(|kernel| {
                    t.ae_pair
                        .iter()
                        .map(|pair| contract(kernel, pair))
                        .collect()
                })
                .collect(),
            compensated: kernels
                .iter()
                .zip(&t.compensated)
                .map(|(kernel, pairs)| pairs.iter().map(|pair| contract(kernel, pair)).collect())
                .collect(),
        })
    }
}
impl<R: Real> LongRange<R> {
    /// The long-range form of the pair densities `ab` and `cd` at level `l`, from
    /// their raw tables and the contracted ones, averaged over the two orders (the
    /// kernel is symmetric; this removes the round-off).
    pub fn form(raw: [&[R]; 2], contracted: [&[R]; 2]) -> R {
        let dot = |a: &[R], b: &[R]| -> R {
            a.iter()
                .zip(b)
                .map(|(a, b)| *a * *b)
                .fold(-R::ZERO, |sum, x| sum + x)
        };
        R::constant(0.5) * (dot(raw[0], contracted[1]) + dot(raw[1], contracted[0]))
    }
}
/// The one-center terms of a screened hybrid for one species, geometry independent.
pub struct ScreenedAtom {
    /// Low-rank factors of `Delta W^SR[(ab), (cd)]` in the projector layout.
    pub factors: Vec<DMatrix<f64>>,
    pub weights: Vec<f64>,
    /// The one-body short-range potential `V` in the projector layout: frozen short-range
    /// semilocal exchange minus the screened core-valence exact exchange `X_cv^SR(omega)`.
    /// Since the hybrid adds `-a V . D` to the energy and `-a V` to the Fock matrix, `-X_cv^SR`
    /// enters with `+a X_cv^SR`.
    pub v: DMatrix<f64>,
    /// Screened core-valence exact exchange `X_cv^SR(omega)` (`<= 0` diagonal entries) in the
    /// projector layout; zeros when the species has no frozen core.
    pub core_exchange: DMatrix<f64>,
    /// `X0 - V_semilocal . D0`, summed over the channels.
    pub constant: f64,
    /// The spin-scaled remainder of the spheres' semilocal short-range exchange,
    /// which an open shell adds to the unpolarized linearization above.
    pub polarization: Polarization,
}
/// `Delta W` under `erfc(omega R)/R`, the reference atom's frozen short-range
/// semilocal exchange and its low-rank factors, for `terms`' projector layout.
pub fn screened(
    ctx: &Context,
    species: &SpeciesView<'_>,
    projectors: &[Projector],
    omega: f64,
) -> Result<ScreenedAtom> {
    screened_in::<f64>(ctx, species, projectors, omega)
}

/// [`screened`] formed in the scalar `R`: the species' float64 tables enter `R` rounded once, and
/// the pair tables, the long-range kernel, the eigenproblem of the pair tensor, the frozen
/// semilocal exchange and the core-valence exchange are `R`'s (at `f64` the same operations).
/// The result is stored as the exact float64 widenings of the `R` numbers (the species' table
/// convention), so a calculation in `R` reads them back without rounding. The threshold below
/// which an eigenvalue of the pair tensor is dropped, `1e-10` of the largest, is never below the
/// rounding of `R`.
pub fn screened_in<R: ScreenedReal>(
    ctx: &Context,
    species: &SpeciesView<'_>,
    projectors: &[Projector],
    omega: f64,
) -> Result<ScreenedAtom> {
    if !omega.is_finite() || omega < 0. {
        return Err(invalid("the screening of a hybrid must be nonnegative"));
    }
    check(species)?;
    let p = projectors.len();
    let pp = product(&[p, p])?;
    let lmax = projectors.iter().map(|p| p.l).max().unwrap_or(0) * 2;
    let _memory = ctx.reserve(
        product(&[pp, pp, 8, 6])?
            .checked_add(product(&[pp, POINTS, 8, 3 * (lmax + 1) + 3])?)
            .and_then(|v| v.checked_add(product(&[POINTS, POINTS, lmax + 1, 8]).ok()?))
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let tables = Tables::<R>::new(species, projectors)?;
    let long_range = if omega > 0. {
        Some(LongRange::new(ctx, &tables, omega)?)
    } else {
        None
    };
    let w = pair_tensor(&tables, long_range.as_ref())?;
    let (values, vectors) = real_eigen(w)?;
    let floor = values
        .iter()
        .map(|v| v.mag())
        .fold(R::ZERO, |m, v| nalgebra::RealField::max(m, v))
        * raised_tolerance::<R>(1e-10, 16);
    let keep: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.mag() > floor)
        .map(|(i, _)| i)
        .collect();
    let polarization = Polarization::new_in::<R>(species, projectors, omega)?;
    let (constant, blocks) = frozen_exchange::<R>(ctx, species, SphereExchange::ShortRange(omega))?;
    let mut v = projector_layout(projectors, &blocks, p);
    let mut core_exchange = DMatrix::<R>::zeros(p, p);
    if let Some(core) = species.frozen_core {
        let knots: Vec<R> = species.knots.iter().map(|k| lit::<R>(*k)).collect();
        let mut channel_blocks = Vec::with_capacity(species.channels.len());
        for ch in &species.channels {
            let waves: Vec<Vec<R>> = ch
                .ae
                .iter()
                .map(|w| w.iter().map(|x| lit::<R>(*x)).collect())
                .collect();
            let block = if omega > 0. {
                core.screened_exchange_in(ctx, &knots, ch.l, &waves, omega)?
            } else {
                core.exchange_in(&knots, ch.l, &waves)?
            };
            channel_blocks.push(block);
        }
        for (a, pa) in projectors.iter().enumerate() {
            for (b, pb) in projectors.iter().enumerate() {
                if pa.channel == pb.channel && pa.m == pb.m {
                    core_exchange[(a, b)] = channel_blocks[pa.channel][(pa.radial, pb.radial)];
                }
            }
        }
        v -= &core_exchange;
    }
    Ok(ScreenedAtom {
        factors: keep
            .iter()
            .map(|&k| {
                DMatrix::from_fn(p, p, |a, b| {
                    (lit::<R>(0.5) * (vectors[(a * p + b, k)] + vectors[(b * p + a, k)])).report()
                })
            })
            .collect(),
        weights: keep.iter().map(|&k| values[k].report()).collect(),
        v: v.map(|x| x.report()),
        core_exchange: core_exchange.map(|x| x.report()),
        constant: constant.report(),
        polarization,
    })
}
/// The channel blocks `blocks` as one matrix in the projector layout.
fn projector_layout<R: Real>(
    projectors: &[Projector],
    blocks: &[DMatrix<R>],
    p: usize,
) -> DMatrix<R> {
    let mut v = DMatrix::zeros(p, p);
    for (a, pa) in projectors.iter().enumerate() {
        for (b, pb) in projectors.iter().enumerate() {
            if pa.channel == pb.channel && pa.m == pb.m {
                v[(a, b)] = blocks[pa.channel][(pa.radial, pb.radial)];
            }
        }
    }
    v
}

/// [`screened`] for a hybrid of exact-exchange `fraction`: with `omega > 0` the grid's functional
/// puts the hole model's `hole(0) - PBE_x` in place of PBE's exchange on the smooth density, and
/// the sphere owes the all-electron side of that replacement (all-electron minus smooth, the
/// frozen core's own removed), which the grid cannot see. It is linearized about the reference
/// atom like the short-range term, and enters at weight one: as `1/fraction` inside `constant`
/// and `v`, which the hybrid weights by `-fraction`. With `omega = 0` the atom is
/// [`screened`]'s unchanged.
pub fn screened_hybrid(
    ctx: &Context,
    species: &SpeciesView<'_>,
    projectors: &[Projector],
    omega: f64,
    fraction: f64,
) -> Result<ScreenedAtom> {
    screened_hybrid_in::<f64>(ctx, species, projectors, omega, fraction)
}

/// [`screened_hybrid`] formed in the scalar `R` ([`screened_in`]); the replacement terms, their
/// division by `fraction` and the polarization's replacement weight (`1/fraction` rounded once
/// into `R` and stored widened) are `R`'s.
pub fn screened_hybrid_in<R: ScreenedReal>(
    ctx: &Context,
    species: &SpeciesView<'_>,
    projectors: &[Projector],
    omega: f64,
    fraction: f64,
) -> Result<ScreenedAtom> {
    let mut atom = screened_in::<R>(ctx, species, projectors, omega)?;
    if omega > 0. {
        if !fraction.is_finite() || fraction <= 0. || fraction > 1. {
            return Err(invalid(
                "the exact-exchange fraction of a screened hybrid must be in (0, 1]",
            ));
        }
        let (constant, blocks) = frozen_exchange::<R>(ctx, species, SphereExchange::Replacement)?;
        let p = projectors.len();
        let fraction = lit::<R>(fraction);
        atom.constant = (lit::<R>(atom.constant) - constant / fraction).report();
        atom.polarization.replacing((R::ONE / fraction).report());
        let replaced = projector_layout(projectors, &blocks, p) / fraction;
        atom.v = (atom.v.map(lit::<R>) - replaced).map(|x| x.report());
    }
    Ok(atom)
}

/// `(X0 - V . D0, [V_channel])` of the reference atom in the projector basis of each
/// channel: the short-range semilocal exchange of the all-electron valence density
/// minus the smooth valence density plus the smooth core the grid carries, linearized at the
/// reference occupations.
///
/// The reference density matrix of a channel need not be diagonal in the projector
/// basis, so its waves are rotated to the eigenvectors of that matrix, where it is
/// the occupation list [`frozen_exchange_terms`] takes, and `V` is rotated back.
fn frozen_exchange<R: ScreenedReal>(
    ctx: &Context,
    species: &SpeciesView<'_>,
    exchange: SphereExchange,
) -> Result<(R, Vec<DMatrix<R>>)> {
    let grid = species.knots;
    let n = grid.len();
    let mut order: Vec<usize> = (0..species.channels.len()).collect();
    order.sort_by_key(|&idx| species.channels[idx].l);
    let mut rotated = Vec::new();
    let floor = -raised_tolerance::<R>(1e-10, 64);
    for ch in &species.channels {
        let refs = ch.ae.len();
        let (eigenvalues, eigenvectors) =
            mandacaru_math::linalg::checked_lower_symmetric(ch.reference.map(lit::<R>))?;
        let eigen = nalgebra::SymmetricEigen {
            eigenvalues,
            eigenvectors,
        };
        let mix = |waves: &[&[f64]]| -> Vec<R> {
            let mut out = vec![R::ZERO; refs * n];
            for k in 0..refs {
                for (i, wave) in waves.iter().enumerate() {
                    let weight = eigen.eigenvectors[(i, k)];
                    for (slot, value) in out[k * n..(k + 1) * n].iter_mut().zip(wave.iter()) {
                        *slot += weight * lit::<R>(*value);
                    }
                }
            }
            out
        };
        if eigen.eigenvalues.iter().any(|o| *o < floor) {
            return Err(invalid("a PAW reference density matrix must be positive"));
        }
        let occupations: Vec<R> = eigen
            .eigenvalues
            .iter()
            .map(|o| nalgebra::RealField::max(*o, R::ZERO) * lit::<R>((2 * ch.l + 1) as f64))
            .collect();
        let identity: Vec<R> = DMatrix::<R>::identity(refs, refs)
            .transpose()
            .as_slice()
            .to_vec();
        rotated.push((
            mix(&ch.ae),
            mix(&ch.ps),
            occupations,
            identity,
            eigen.eigenvectors,
        ));
    }
    let occupied: Vec<Occupied<'_, R>> = species
        .channels
        .iter()
        .zip(&rotated)
        .map(|(ch, (ae, ps, occupations, identity, _))| Occupied {
            channel: WaveChannel {
                l: ch.l,
                waves: ch.ae.len(),
                ae,
                ps,
                vanderbilt: identity,
                r_cut: lit::<R>(ch.radius),
            },
            occupations,
            projector_radius: ch.radius,
        })
        .collect();
    let (constant, blocks) = frozen_terms_in(
        ctx,
        grid,
        species.core_density,
        species.smooth_core,
        &occupied,
        exchange,
        ProjectorBasis::Dual,
    )?;
    let mut block_for = vec![0usize; species.channels.len()];
    for (pos, &idx) in order.iter().enumerate() {
        block_for[idx] = pos;
    }
    let matrices = rotated
        .iter()
        .enumerate()
        .map(|(idx, (.., vectors))| {
            let block = blocks
                .get(block_for[idx])
                .ok_or_else(|| invalid("a channel has no frozen exchange block"))?;
            Ok(vectors * &block.matrix * vectors.transpose())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((constant, matrices))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pair_tables::ChannelView;

    #[test]
    fn frozen_exchange_supports_multiple_channels_with_same_l() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let knots: Vec<f64> = (1..=60).map(|i| i as f64 * 0.05).collect();
        let wave1: Vec<f64> = knots.iter().map(|&r| r * (-1.5 * r).exp()).collect();
        let wave2: Vec<f64> = knots.iter().map(|&r| r * (-0.8 * r).exp()).collect();
        let smooth_core: Vec<f64> = knots.iter().map(|&r| 0.1 * (-2.0 * r).exp()).collect();
        let reference = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.5]));
        let ch1 = ChannelView {
            l: 0,
            radius: 1.5,
            ae: vec![&wave1],
            ps: vec![&wave1],
            reference: &reference,
        };
        let ch2 = ChannelView {
            l: 0,
            radius: 1.5,
            ae: vec![&wave2],
            ps: vec![&wave2],
            reference: &reference,
        };
        let view = SpeciesView {
            knots: &knots,
            core_density: None,
            smooth_core: &smooth_core,
            channels: vec![ch1, ch2],
            frozen_core: None,
            compensation_radius: 1.5,
        };
        let (constant, matrices) =
            frozen_exchange::<f64>(&ctx, &view, SphereExchange::ShortRange(0.11)).unwrap();
        assert!(constant.is_finite());
        assert_eq!(matrices.len(), 2);
        assert!(matrices.iter().all(|m| m[(0, 0)].is_finite()));
    }
}
