//! The reference atom's one-center exchange-correlation and frozen-core exchange blocks of a PAW
//! dataset, and the constant `core_offset` of its smooth core, in the scalar `R` of the
//! calculation: the one owner of the molecule's `Species::from_dataset` terms (`Channel::xc`,
//! `Channel::core_exchange`, `dft_constant`'s offset), and the molecular Hartree-Fock one-center
//! operator's `xc` and `core_exchange` ([`crate::atom_terms::HartreeFockChannel`]).
//!
//! ```text
//! xc_ij = integral [ v_xc[n_ae] phi_i phi_j - v_xc[n_ps] tilde-phi_i tilde-phi_j ] r^2 dr,   X_ij = core_exchange
//! ```
//!
//! each rotated by the raw-projector transform `V^-1 (.) V^-T`. The record's tables (the waves, the
//! densities, the radial grid, the Bessel coefficients of the smooth waves) are the data of the
//! dataset and are rounded once into `R`; every sum, the radial functional, the quadrature, the
//! Bessel functions of the smooth waves and the Slater integrals of the core exchange are formed in `R`.
use super::{core_exchange::FrozenCore, data::core_facts, invalid, record::PawDataset};
use mandacaru_math::{special::spherical_bessel, Context, Real, Result};
use mandacaru_models::{spherical::exchange_correlation_in, xc::Scalar};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// The blocks of one channel `l` (`refs x refs`, raw projectors, the same for every `m`).
pub struct ReferenceBlocks<R: Real> {
    pub l: usize,
    pub xc: DMatrix<R>,
    pub core_exchange: DMatrix<R>,
}

fn narrow<R: Real>(values: &[f64]) -> Vec<R> {
    values.iter().map(|v| <R as Real>::constant(*v)).collect()
}

/// The composite trapezoid of `values` on `r`, summed in `R`.
fn trapezoid<R: Real>(r: &[R], values: &[R]) -> Result<R> {
    if r.len() < 4 || values.len() != r.len() || values.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "radial values must be finite on at least four nodes",
        ));
    }
    Ok(r.windows(2)
        .zip(values.windows(2))
        .map(|(r, v)| <R as Real>::constant(0.5) * (r[1] - r[0]) * (v[0] + v[1]))
        .fold(-R::ZERO, |sum, term| sum + term))
}

/// The blocks of every channel of `ds` below `l = 8`, in the order of its channel table, in the
/// raw projector basis, for the record's own functional. A core the record cannot form an exchange
/// operator for is refused with the reason, as the molecule refuses it.
pub fn reference_blocks<R: Real + Scalar>(
    ctx: &Context,
    ds: &PawDataset,
) -> Result<Vec<ReferenceBlocks<R>>> {
    let facts = core_facts::<R>(ctx, ds)?;
    if let Some(reason) = facts.support.refusal {
        return Err(invalid(reason));
    }
    Ok(reference_terms(ctx, ds, facts.support.frozen.as_ref(), true)?.blocks)
}

/// What `Species::from_dataset` takes from the reference atom: the channels' blocks and the
/// constant by which the smooth valence's exchange-correlation differs from the all-electron one.
pub(crate) struct ReferenceTerms<R: Real> {
    pub blocks: Vec<ReferenceBlocks<R>>,
    /// `E_xc[n_v] - int v_xc[n_v] n_v - E_xc[n_v + n_c~] + int v_xc[n_v + n_c~] n_v` (Hartree).
    pub core_offset: R,
    /// The all-electron reference density (core and valence partial waves) and the smooth one
    /// (valence and smooth core), per volume on the record's grid.
    pub all_electron: Vec<R>,
    pub smooth: Vec<R>,
    /// The number of grid nodes of the sphere the blocks are integrated over.
    pub inside: usize,
}

/// The [`ReferenceTerms`] of `ds` in `R`, in the raw projector basis (`raw`) or the dual one, with
/// the exchange of the frozen core `frozen` (`None`: a zero block). A core without exchange
/// operator is not refused here: the caller decides.
pub(crate) fn reference_terms<R: Real + Scalar>(
    ctx: &Context,
    ds: &PawDataset,
    frozen: Option<&FrozenCore>,
    raw: bool,
) -> Result<ReferenceTerms<R>> {
    if ds.nlcc.applied
        && ds.nlcc.source.as_deref() != Some("smooth_core")
        && ds.nlcc.r_nlcc.is_some()
    {
        return Err(invalid(
            "native PAW reference XC currently reads the dataset's stored smooth-core correction",
        ));
    }
    let zeros = vec![0.0; ds.r.as_slice().len()];
    let mut channels = Vec::new();
    for (&l_u32, ch) in &ds.channels {
        let l = l_u32 as usize;
        if l >= 8 {
            continue;
        }
        if ch.n as usize <= l || ch.r_cut <= 0. || ch.occupations.data().is_empty() {
            return Err(invalid("invalid PAW channel"));
        }
        if ch.ae_waves.len() != ch.occupations.data().len() {
            return Err(invalid("invalid PAW channel"));
        }
        channels.push(ReferenceChannel {
            l,
            radius: ch.r_cut,
            occupations: ch.occupations.data(),
            vanderbilt: ch.vanderbilt.data(),
            ae: ch.ae_waves.iter().map(|w| w.as_slice()).collect(),
            wavevectors: ch.wavevectors.iter().map(|w| w.data()).collect(),
            coefficients: ch.wave_coefficients.iter().map(|w| w.data()).collect(),
            stored: ch.pseudo_waves.iter().map(|w| w.as_slice()).collect(),
        });
    }
    reference_terms_of(
        ctx,
        &ReferenceInput {
            r: ds.r.as_slice(),
            core_density: ds.core_density.as_slice(),
            valence_density: ds.valence_density.as_slice(),
            smooth_core: if ds.nlcc.applied {
                ds.smooth_core_density.as_slice()
            } else {
                &zeros
            },
            xc: &ds.xc,
            relativistic_exchange: ds.relativistic_exchange,
            r_cut_local: ds.r_cut_local,
            channels,
        },
        frozen,
        raw,
    )
}

/// One channel of a [`ReferenceInput`]: the record's numbers, borrowed.
pub(crate) struct ReferenceChannel<'a> {
    pub l: usize,
    pub radius: f64,
    pub occupations: &'a [f64],
    /// The `refs x refs` Vanderbilt matrix, row-major.
    pub vanderbilt: &'a [f64],
    pub ae: Vec<&'a [f64]>,
    pub wavevectors: Vec<&'a [f64]>,
    pub coefficients: Vec<&'a [f64]>,
    /// The record's stored smooth waves (empty: none). At float32 they stand in for the Bessel
    /// sums, whose cancelling coefficients lose what the raw-basis combinations amplify.
    pub stored: Vec<&'a [f64]>,
}

/// The numbers [`reference_terms_of`] reads, from a dataset record or from a species given as
/// radial tables (the payload route): one implementation of the reference atom's terms for both.
pub(crate) struct ReferenceInput<'a> {
    pub r: &'a [f64],
    pub core_density: &'a [f64],
    pub valence_density: &'a [f64],
    /// The smooth core density (zeros when the record applies none).
    pub smooth_core: &'a [f64],
    pub xc: &'a str,
    pub relativistic_exchange: bool,
    pub r_cut_local: f64,
    pub channels: Vec<ReferenceChannel<'a>>,
}

/// [`reference_terms`] over the borrowed numbers of `input`.
pub(crate) fn reference_terms_of<R: Real + Scalar>(
    ctx: &Context,
    input: &ReferenceInput<'_>,
    frozen: Option<&FrozenCore>,
    raw: bool,
) -> Result<ReferenceTerms<R>> {
    let r_slice = input.r;
    let n = r_slice.len();
    let r: Vec<R> = narrow(r_slice);
    let smooth_core = input.smooth_core;
    let four_pi = <R as Real>::constant(4.) * <R as Real>::constant(PI);
    let mut all_density: Vec<R> = narrow(input.core_density);
    struct Waves<R: Real> {
        l: usize,
        radius: f64,
        ae: Vec<Vec<R>>,
        ps: Vec<Vec<R>>,
        transform: DMatrix<R>,
    }
    let mut channels: Vec<Waves<R>> = Vec::new();
    for ch in &input.channels {
        let (l, radius) = (ch.l, ch.radius);
        let occupations = ch.occupations;
        let refs = occupations.len();
        let transform = if raw {
            DMatrix::from_row_slice(refs, refs, ch.vanderbilt)
                .map(<R as Real>::constant)
                .try_inverse()
                .ok_or_else(|| invalid("singular PAW projector transform"))?
        } else {
            DMatrix::identity(refs, refs)
        };
        let ae: Vec<Vec<R>> = ch.ae.iter().map(|w| narrow(w)).collect();
        let mut ps = Vec::with_capacity(refs);
        let stored = <R as Real>::PRECISION == mandacaru_math::storage::Precision::Float32
            && ch.stored.len() == refs
            && ch.stored.iter().all(|w| w.len() == n);
        for i in 0..refs {
            let q: Vec<R> = narrow(ch.wavevectors[i]);
            let c: Vec<R> = narrow(ch.coefficients[i]);
            if q.len() != c.len() {
                return Err(invalid("PAW Bessel expansion dimensions disagree"));
            }
            let cut = <R as Real>::constant(radius);
            ps.push(if stored {
                narrow(ch.stored[i])
            } else {
                (0..n)
                    .map(|k| {
                        if r[k] <= cut {
                            (0..c.len())
                                .map(|z| c[z] * spherical_bessel(l as i32, q[z] * r[k]))
                                .fold(-R::ZERO, |sum, term| sum + term)
                        } else {
                            ae[i][k]
                        }
                    })
                    .collect::<Vec<R>>()
            });
            let occupation = <R as Real>::constant(occupations[i]);
            for k in 0..n {
                all_density[k] += occupation * ae[i][k].powi(2) / four_pi;
            }
        }
        channels.push(Waves {
            l,
            radius,
            ae,
            ps,
            transform,
        });
    }
    let smooth_density: Vec<R> = input
        .valence_density
        .iter()
        .zip(smooth_core)
        .map(|(a, b)| <R as Real>::constant(*a) + <R as Real>::constant(*b))
        .collect();
    let ae_xc =
        exchange_correlation_in(ctx, &r, &all_density, input.xc, input.relativistic_exchange)?;
    let ps_xc = exchange_correlation_in(
        ctx,
        &r,
        &smooth_density,
        input.xc,
        input.relativistic_exchange,
    )?;
    let sphere = channels
        .iter()
        .map(|c| c.radius)
        .fold(input.r_cut_local, f64::max);
    let inside = (r_slice.partition_point(|x| *x < sphere) + 1).min(n);
    let mut out = Vec::with_capacity(channels.len());
    for c in channels {
        let refs = c.ae.len();
        let mut vx = DMatrix::<R>::zeros(refs, refs);
        for i in 0..refs {
            for j in 0..refs {
                let values: Vec<R> = (0..inside)
                    .map(|k| {
                        (ae_xc.potential.as_slice()[k] * c.ae[i][k] * c.ae[j][k]
                            - ps_xc.potential.as_slice()[k] * c.ps[i][k] * c.ps[j][k])
                            * r[k].powi(2)
                    })
                    .collect();
                vx[(i, j)] = trapezoid(&r[..inside], &values)?;
            }
        }
        let xc = &c.transform * vx * c.transform.transpose();
        let core_exchange = match frozen {
            Some(core) => {
                let exchange = core.exchange_in(&r, c.l, &c.ae)?;
                &c.transform * exchange * c.transform.transpose()
            }
            None => DMatrix::zeros(refs, refs),
        };
        out.push(ReferenceBlocks {
            l: c.l,
            xc,
            core_exchange,
        });
    }
    let valence: Vec<R> = narrow(input.valence_density);
    let bare_xc =
        exchange_correlation_in(ctx, &r, &valence, input.xc, input.relativistic_exchange)?;
    let valence_potential = |potential: &[R]| -> Result<R> {
        trapezoid(
            &r,
            &(0..n)
                .map(|k| four_pi * r[k].powi(2) * valence[k] * potential[k])
                .collect::<Vec<R>>(),
        )
    };
    let core_offset =
        bare_xc.energy - valence_potential(bare_xc.potential.as_slice())? - ps_xc.energy
            + valence_potential(ps_xc.potential.as_slice())?;
    Ok(ReferenceTerms {
        blocks: out,
        core_offset,
        all_electron: all_density,
        smooth: smooth_density,
        inside,
    })
}
