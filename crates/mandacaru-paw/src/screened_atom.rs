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
    onecenter_terms::{frozen_terms, Occupied, SphereExchange},
    pair_tables::{check, pair_tensor, Projector, SpeciesView, Tables, POINTS},
    screened_polarization::Polarization,
};
use mandacaru_math::{linalg::real_eigen, product, spline::simpson_weights, Context, Result};
use nalgebra::DMatrix;

/// The long-range part `erf(omega R)/R` of the Coulomb kernel, contracted once
/// with every pair table: `ae[l][pair][i] = w_i (K_l (w rho_pair))_i`, so that the
/// long-range form of two pair densities is a dot product.
pub struct LongRange {
    pub ae: Vec<Vec<Vec<f64>>>,
    pub compensated: Vec<Vec<Vec<f64>>>,
}
impl LongRange {
    fn new(ctx: &Context, t: &Tables, omega: f64) -> Result<Self> {
        let levels: Vec<usize> = (0..=t.lmax).collect();
        let kernels = crate::onecenter_radial::long_range_radial_kernel(
            ctx, &t.r, &t.r, &levels, omega, None,
        )?;
        let weights: Vec<f64> = simpson_weights(&t.r)?
            .into_iter()
            .zip(&t.r)
            .map(|(w, &r)| w * r * r)
            .collect();
        let contract = |kernel: &[f64], pair: &[f64]| -> Vec<f64> {
            let weighted: Vec<f64> = pair.iter().zip(&weights).map(|(v, w)| v * w).collect();
            (0..POINTS)
                .map(|i| {
                    weights[i]
                        * kernel[i * POINTS..(i + 1) * POINTS]
                            .iter()
                            .zip(&weighted)
                            .map(|(k, v)| k * v)
                            .sum::<f64>()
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
    /// The long-range form of the pair densities `ab` and `cd` at level `l`, from
    /// their raw tables and the contracted ones, averaged over the two orders (the
    /// kernel is symmetric; this removes the round-off).
    pub fn form(raw: [&[f64]; 2], contracted: [&[f64]; 2]) -> f64 {
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
        0.5 * (dot(raw[0], contracted[1]) + dot(raw[1], contracted[0]))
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
    let tables = Tables::new(species, projectors)?;
    let long_range = if omega > 0. {
        Some(LongRange::new(ctx, &tables, omega)?)
    } else {
        None
    };
    let w = pair_tensor(&tables, long_range.as_ref())?;
    let (values, vectors) = real_eigen(w)?;
    let floor = values.iter().map(|v| v.abs()).fold(0., f64::max) * 1e-10;
    let keep: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.abs() > floor)
        .map(|(i, _)| i)
        .collect();
    let polarization = Polarization::new(species, projectors, omega)?;
    let (constant, blocks) = frozen_exchange(ctx, species, SphereExchange::ShortRange(omega))?;
    let mut v = projector_layout(projectors, &blocks, p);
    let mut core_exchange = DMatrix::zeros(p, p);
    if let Some(core) = species.frozen_core {
        let mut channel_blocks = Vec::with_capacity(species.channels.len());
        for ch in &species.channels {
            let block = if omega > 0. {
                core.screened_exchange(ctx, species.knots, ch.l, &ch.ae, omega)?
            } else {
                core.exchange(species.knots, ch.l, &ch.ae)?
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
                    0.5 * (vectors[(a * p + b, k)] + vectors[(b * p + a, k)])
                })
            })
            .collect(),
        weights: keep.iter().map(|&k| values[k]).collect(),
        v,
        core_exchange,
        constant,
        polarization,
    })
}
/// The channel blocks `blocks` as one matrix in the projector layout.
fn projector_layout(projectors: &[Projector], blocks: &[DMatrix<f64>], p: usize) -> DMatrix<f64> {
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
    let mut atom = screened(ctx, species, projectors, omega)?;
    if omega > 0. {
        if !fraction.is_finite() || fraction <= 0. || fraction > 1. {
            return Err(invalid(
                "the exact-exchange fraction of a screened hybrid must be in (0, 1]",
            ));
        }
        let (constant, blocks) = frozen_exchange(ctx, species, SphereExchange::Replacement)?;
        let p = projectors.len();
        atom.constant -= constant / fraction;
        atom.polarization.replacing(1. / fraction);
        atom.v -= projector_layout(projectors, &blocks, p) / fraction;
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
fn frozen_exchange(
    ctx: &Context,
    species: &SpeciesView<'_>,
    exchange: SphereExchange,
) -> Result<(f64, Vec<DMatrix<f64>>)> {
    let grid = species.knots;
    let n = grid.len();
    let mut order: Vec<usize> = (0..species.channels.len()).collect();
    order.sort_by_key(|&idx| species.channels[idx].l);
    let mut rotated = Vec::new();
    for ch in &species.channels {
        let refs = ch.ae.len();
        let eigen = nalgebra::SymmetricEigen::new(ch.reference.clone());
        let mix = |waves: &[&[f64]]| -> Vec<f64> {
            let mut out = vec![0.; refs * n];
            for k in 0..refs {
                for (i, wave) in waves.iter().enumerate() {
                    let weight = eigen.eigenvectors[(i, k)];
                    for (slot, value) in out[k * n..(k + 1) * n].iter_mut().zip(wave.iter()) {
                        *slot += weight * value;
                    }
                }
            }
            out
        };
        if eigen.eigenvalues.iter().any(|o| *o < -1e-10) {
            return Err(invalid("a PAW reference density matrix must be positive"));
        }
        let occupations: Vec<f64> = eigen
            .eigenvalues
            .iter()
            .map(|o| o.max(0.) * (2 * ch.l + 1) as f64)
            .collect();
        let identity: Vec<f64> = DMatrix::<f64>::identity(refs, refs)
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
    let occupied: Vec<Occupied<'_>> = species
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
                r_cut: ch.radius,
            },
            occupations,
            projector_radius: ch.radius,
        })
        .collect();
    let (constant, blocks) = frozen_terms(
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
            frozen_exchange(&ctx, &view, SphereExchange::ShortRange(0.11)).unwrap();
        assert!(constant.is_finite());
        assert_eq!(matrices.len(), 2);
        assert!(matrices.iter().all(|m| m[(0, 0)].is_finite()));
    }
}
