//! Typed radial tables decoded by the Python file-format adapter.
use super::invalid;
use crate::{core_exchange::FrozenCore, core_exchange::StoredShell};
use mandacaru_math::{product, Buffer, Context, Real, Result};
use mandacaru_math::{radial::validate, spline::Cubic};
use nalgebra::DMatrix;
use serde_json::Value;
use std::collections::BTreeMap;
use std::{f64::consts::PI, sync::Arc};

pub type Arrays = BTreeMap<String, Buffer<f64>>;
pub fn table(arrays: &mut Arrays, value: &Value) -> Result<Buffer<f64>> {
    let key = value
        .as_str()
        .ok_or_else(|| invalid("PAW table must name a typed array"))?;
    let out = arrays
        .remove(key)
        .ok_or_else(|| invalid(format!("missing PAW array {key}")))?;
    mandacaru_math::finite(out.as_slice(), key)?;
    Ok(out)
}
pub fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid("PAW metadata needs a finite number"))
}
pub fn count(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("PAW metadata needs a nonnegative integer"))
}
fn matrix(arrays: &mut Arrays, v: &Value, n: usize) -> Result<DMatrix<f64>> {
    let values = table(arrays, v)?;
    if values.as_slice().len() != product(&[n, n])? {
        return Err(invalid("PAW channel matrix dimensions disagree"));
    }
    Ok(DMatrix::from_row_slice(n, n, values.as_slice()))
}
/// A reference density matrix held at the scalar `R`: at float32 the rounded matrix of a channel
/// with a zero occupation has eigenvalues of rounding size below zero, which the screened-hybrid
/// terms refuse as "not positive". Those within a few float32 epsilons of the largest eigenvalue
/// are set to zero; a deeper negative one is kept, and still refused. The decomposition, the
/// floor and the rebuilt matrix are all formed in `R`; the result is stored widened. Float64
/// returns the matrix unchanged.
fn positive_in<R: Real>(matrix: DMatrix<R>) -> Result<DMatrix<f64>> {
    let stored = |m: DMatrix<R>| m.map(|x| x.report());
    if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
        return Ok(stored(matrix));
    }
    let (values, vectors) = mandacaru_math::linalg::checked_lower_symmetric(matrix.clone())?;
    let scale = values
        .iter()
        .fold(R::ZERO, |m, o| if o.mag() > m { o.mag() } else { m });
    let floor = -R::constant(64.) * R::EPS * scale;
    let lowest = values
        .iter()
        .fold(R::ZERO, |m, &o| if o < m { o } else { m });
    if lowest >= R::ZERO || lowest < floor {
        return Ok(stored(matrix));
    }
    // Only the negative part is taken off: rebuilding the whole matrix from its modes would
    // round every entry again, this leaves the entries the clipping does not reach as they are.
    let lifted = values.map(|o| if o < R::ZERO { -o } else { R::ZERO });
    Ok(stored(
        matrix + &vectors * DMatrix::from_diagonal(&lifted) * vectors.transpose(),
    ))
}
pub struct Channel {
    pub l: usize,
    pub radius: f64,
    pub projectors: Vec<Arc<Cubic>>,
    pub ae: Vec<Vec<f64>>,
    pub ps: Vec<Vec<f64>>,
    pub coupling: DMatrix<f64>,
    pub overlap: DMatrix<f64>,
    pub reference: DMatrix<f64>,
    pub xc: DMatrix<f64>,
    pub core_exchange: DMatrix<f64>,
    pub weights: Option<Vec<f64>>,
    pub sphere_fraction: Option<f64>,
    /// The map from this channel's dual-basis waves and matrices to its own basis,
    /// `X_own = T X_dual T^T`: `V^-1` for the raw projectors, the identity for the dual ones.
    pub transform: DMatrix<f64>,
}
pub struct Species {
    pub atomic_number: u8,
    pub charge: f64,
    pub local_radius: f64,
    pub compensation_radius: f64,
    /// The radius where the partial core joins the all-electron core, when it is applied (a
    /// payload of tables carries none).
    pub nlcc_radius: Option<f64>,
    pub ionic: Cubic,
    pub channels: Vec<Channel>,
    pub xc_core: Cubic,
    pub xc_core_tau: Cubic,
    /// All-electron frozen core density on `ionic.knots`, when `core_charge > 1e-6`.
    pub core_density: Option<Vec<f64>>,
    /// Closed frozen-core subshells for core-valence exact exchange, when available.
    pub frozen_core: Option<FrozenCore>,
    pub dft_constant: f64,
    pub relativistic_exchange: bool,
    /// Why this species' frozen core has no Hartree-Fock exchange operator (its record carries no
    /// core states for a nonzero core, or the states do not reproduce the stored core density),
    /// naming the element; `None` for an empty core and for a core whose core-valence exchange is
    /// in `Channel::core_exchange`. Semilocal Kohn-Sham never reads it.
    pub core_refusal: Option<String>,
    /// Whether a screened hybrid is available: empty core or a valid closed `FrozenCore`
    /// (`core_refusal.is_none()` and all core subshells closed).
    pub hybrid_core_supported: bool,
    /// The spin-orbit channels of a fully relativistic dataset (empty unless the molecule was
    /// built with spin-orbit allowed): read as the crystal reads them
    /// (`periodic::response::setup::spin_orbit`).
    pub spin_orbit: Vec<SpinOrbitChannel>,
    /// The reference atom's spherical densities on the knots of `ionic` that its linearized
    /// one-center exchange-correlation (`Channel::xc`) is taken at.
    pub xc_reference: XcReference,
    /// The same species in the dual projector basis, kept beside a raw-basis species of a float32
    /// run: the one-center terms are formed there, where the partial waves are not the large
    /// combinations of the raw ones, and carried to the raw layout by [`Channel::transform`]
    /// (`atom_terms::build_in`). `None` at float64, in the dual basis and for a payload species.
    pub dual: Option<Box<Species>>,
    _memory: mandacaru_math::Reservation,
}
/// The densities, per volume, at which a species' one-center exchange-correlation is linearized:
/// the all-electron reference (valence partial waves and core) and the smooth valence density
/// with the smooth core, and the knots of the sphere the difference is integrated over.
pub struct XcReference {
    pub all_electron: Vec<f64>,
    pub smooth: Vec<f64>,
    pub inside: usize,
}
/// One `l` of a species' spin-orbit term: its projectors' radial tables, the sphere they live in
/// (`max(r_cut of the scalar channel, r_cut_local)`) and the radial coupling `D^SO`.
pub struct SpinOrbitChannel {
    pub l: usize,
    pub radius: f64,
    pub radials: Vec<Cubic>,
    pub coupling: mandacaru_models::spin_orbit::Coupling,
}
/// What a species' frozen core allows: the core of its stored states (the exchange with every
/// channel's partial waves, [`FrozenCore::exchange`]) or the reason it has none, and whether
/// the core is one a screened hybrid supports.
pub(crate) struct CoreSupport {
    pub frozen: Option<FrozenCore>,
    pub refusal: Option<String>,
    pub hybrid: bool,
}

/// The [`CoreSupport`] of a species of `atomic_number` and valence `charge` whose stored core
/// `density` is `core_charge` electrons on `r`, from its stored `states` (`None` for a record
/// that carries none).
fn core_support<R: Real>(
    symbol: &str,
    atomic_number: u8,
    charge: f64,
    (r, density): (&[f64], &[f64]),
    core_charge: f64,
    states: Option<&[StoredShell<'_>]>,
) -> CoreSupport {
    if core_charge <= 1e-6 {
        return CoreSupport {
            frozen: None,
            refusal: None,
            hybrid: true,
        };
    }
    let electrons = atomic_number as f64 - charge;
    match states.map(|s| FrozenCore::from_states_in::<R>(symbol, r, density, electrons, s)) {
        Some(Ok(core)) => {
            let hybrid = core.is_closed();
            CoreSupport {
                frozen: Some(core),
                refusal: None,
                hybrid,
            }
        }
        Some(Err(reason)) => CoreSupport {
            frozen: None,
            refusal: Some(reason),
            hybrid: false,
        },
        None => CoreSupport {
            frozen: None,
            refusal: Some(format!(
                "{symbol}: the dataset carries no core states, which the core-valence exchange \
                 of Hartree-Fock and screened hybrids needs"
            )),
            hybrid: false,
        },
    }
}

/// The charge of the stored core density, `int 4 pi r^2 n dr` by the trapezoid, summed in the scalar
/// `R` from the record's numbers (each rounded once; float64: the sum it always was).
fn core_charge_in<R: Real>(r: &[f64], density: &[f64]) -> Result<f64> {
    validate(r, density)?;
    let four_pi = R::constant(4.) * R::constant(PI);
    let (x, n): (Vec<R>, Vec<R>) = (
        r.iter().map(|v| R::constant(*v)).collect(),
        density.iter().map(|v| R::constant(*v)).collect(),
    );
    Ok(x.windows(2)
        .zip(n.windows(2))
        .map(|(x, n)| {
            let (a, b) = (four_pi * x[0] * x[0] * n[0], four_pi * x[1] * x[1] * n[1]);
            R::constant(0.5) * (x[1] - x[0]) * (a + b)
        })
        .fold(-R::ZERO, |sum, term| sum + term)
        .report())
}

/// What a record says about its frozen core: the atomic number, the stored core charge, and the
/// [`CoreSupport`] (the frozen core of the stored states, or the reason it has none), with the
/// memory reserved for them. One owner for the species and for the sphere blocks of any scalar.
pub(crate) struct CoreFacts {
    pub atomic_number: u8,
    pub core_charge: f64,
    pub support: CoreSupport,
    pub _memory: mandacaru_math::Reservation,
}

pub(crate) fn core_facts<R: Real>(
    ctx: &Context,
    ds: &crate::record::PawDataset,
) -> Result<CoreFacts> {
    let atomic_number = u8::try_from(ds.atomic_number)
        .ok()
        .filter(|z| (1..=118).contains(z))
        .ok_or_else(|| invalid("invalid PAW atomic number"))?;
    let charge = ds.valence_charge;
    let r_slice = ds.r.as_slice();
    let ionic_slice = ds.v_local.as_slice();
    validate(r_slice, ionic_slice)?;
    let core_slice = ds.core_density.as_slice();
    validate(r_slice, core_slice)?;
    let core_charge = core_charge_in::<R>(r_slice, core_slice)?;
    if core_slice.iter().any(|v| *v < 0.) {
        return Err(invalid("core density must be nonnegative"));
    }
    let stored: Option<Vec<StoredShell<'_>>> = ds.core_states.as_ref().map(|states| {
        states
            .iter()
            .map(|s| StoredShell {
                n: s.n,
                l: s.l,
                occupation: s.occupation,
                orbital: s.orbital.as_slice(),
            })
            .collect()
    });
    let memory = ctx.reserve(product(&[
        r_slice.len(),
        stored.as_ref().map_or(0, Vec::len) + 3,
        8,
    ])?)?;
    let support = core_support::<R>(
        &ds.symbol,
        atomic_number,
        charge,
        (r_slice, core_slice),
        core_charge,
        stored.as_deref(),
    );
    Ok(CoreFacts {
        atomic_number,
        core_charge,
        support,
        _memory: memory,
    })
}

/// The smooth partial wave of one reference of a channel `l` of radius `radius`: its Bessel
/// expansion (`q`, `c`) inside the sphere and the all-electron wave `ae` outside.
pub(crate) fn dual_pseudo_wave(
    ctx: &Context,
    l: usize,
    r: &[f64],
    radius: f64,
    ae: &[f64],
    q: &[f64],
    c: &[f64],
) -> Result<Vec<f64>> {
    if q.len() != c.len() {
        return Err(invalid("PAW Bessel expansion dimensions disagree"));
    }
    let j = mandacaru_math::kernels::bessel(ctx, l as i32, r, q)?;
    Ok((0..r.len())
        .map(|k| {
            if r[k] <= radius {
                (0..c.len())
                    .map(|z| c[z] * j.as_slice()[k * c.len() + z])
                    .sum()
            } else {
                ae[k]
            }
        })
        .collect())
}

/// [`dual_pseudo_wave`] with the Bessel sum formed in the scalar `R` from the record's numbers
/// (each rounded once) and the wave stored widened; at float64 it is [`dual_pseudo_wave`] itself.
pub(crate) fn dual_pseudo_wave_in<R: Real>(
    ctx: &Context,
    l: usize,
    r: &[f64],
    radius: f64,
    ae: &[f64],
    q: &[f64],
    c: &[f64],
) -> Result<Vec<f64>> {
    if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
        return dual_pseudo_wave(ctx, l, r, radius, ae, q, c);
    }
    if q.len() != c.len() {
        return Err(invalid("PAW Bessel expansion dimensions disagree"));
    }
    let cut = R::constant(radius);
    let (q, c): (Vec<R>, Vec<R>) = (
        q.iter().map(|x| R::constant(*x)).collect(),
        c.iter().map(|x| R::constant(*x)).collect(),
    );
    Ok(r.iter()
        .zip(ae)
        .map(|(&node, &outside)| {
            let at = R::constant(node);
            if at <= cut {
                (0..c.len())
                    .map(|z| c[z] * mandacaru_math::special::spherical_bessel(l as i32, q[z] * at))
                    .fold(-R::ZERO, |sum, term| sum + term)
                    .report()
            } else {
                R::constant(outside).report()
            }
        })
        .collect())
}

impl Species {
    pub fn local(&self, r: f64) -> f64 {
        self.local_in::<f64>(r)
    }
    /// [`Self::local`] in the scalar `R`: the table's entries and the charge are rounded once
    /// where they are read. For `R = f64` it is `local`, bit for bit.
    pub fn local_in<R: Real>(&self, r: R) -> R {
        let knots = self.ionic.knots.as_slice();
        if r > R::constant(knots[knots.len() - 1]) {
            -R::constant(self.charge) / r
        } else {
            self.ionic.value_slope_regular_in(r, 0).0
        }
    }
    pub fn parse(ctx: &Context, v: &Value, arrays: &mut Arrays, raw: bool) -> Result<Self> {
        Self::parse_with_options_in::<f64>(ctx, v, arrays, raw)
    }

    pub fn from_dataset(ctx: &Context, ds: &crate::record::PawDataset, raw: bool) -> Result<Self> {
        Self::from_dataset_for(ctx, ds, raw, None)
    }

    /// [`Species::from_dataset`] for a calculation with `functional` (`None`: the record's own).
    /// A meta-GGA the record was not generated with (r2SCAN on a PBE record) takes its sphere
    /// terms from that functional ([`crate::meta_sphere`]); every other case reads the record as
    /// it is.
    pub fn from_dataset_for(
        ctx: &Context,
        ds: &crate::record::PawDataset,
        raw: bool,
        functional: Option<&str>,
    ) -> Result<Self> {
        Self::from_dataset_in::<f64>(ctx, ds, raw, functional)
    }

    /// [`Species::from_dataset_for`] with the reference atom's terms formed in the scalar `R` of
    /// the calculation ([`crate::reference_blocks`]: the one-center exchange-correlation blocks,
    /// the frozen-core exchange, the smooth core's energy offset and the reference densities),
    /// stored widened. The record's own tables and every other field of the species are float64.
    pub fn from_dataset_in<R: mandacaru_math::Real + mandacaru_models::xc::Scalar>(
        ctx: &Context,
        ds: &crate::record::PawDataset,
        raw: bool,
        functional: Option<&str>,
    ) -> Result<Self> {
        let CoreFacts {
            atomic_number,
            core_charge,
            support,
            _memory: _core_memory,
        } = core_facts::<R>(ctx, ds)?;
        let charge = ds.valence_charge;
        let r_slice = ds.r.as_slice();
        let ionic_slice = ds.v_local.as_slice();
        let core_slice = ds.core_density.as_slice();
        if ds.nlcc.applied
            && ds.nlcc.source.as_deref() != Some("smooth_core")
            && ds.nlcc.r_nlcc.is_some()
        {
            return Err(invalid(
                "native PAW reference XC currently reads the dataset's stored smooth-core correction",
            ));
        }
        let xc_core_vec: Vec<f64>;
        let xc_core_slice: &[f64] = if ds.nlcc.applied {
            ds.smooth_core_density.as_slice()
        } else {
            xc_core_vec = vec![0.0; r_slice.len()];
            &xc_core_vec
        };
        validate(r_slice, xc_core_slice)?;
        validate(r_slice, ds.valence_density.as_slice())?;

        let total_refs: usize = ds.channels.values().map(|c| c.occupations.len()).sum();
        let memory = ctx.reserve(
            product(&[
                r_slice.len(),
                total_refs
                    .checked_add(4)
                    .ok_or(mandacaru_math::Error::Overflow)?,
                8,
                8,
            ])?
            .checked_add(product(&[total_refs, total_refs, 8, 12])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
        )?;

        let terms =
            crate::reference_blocks::reference_terms::<R>(ctx, ds, support.frozen.as_ref(), raw)?;
        let mut channels = Vec::new();
        let n = r_slice.len();
        let mut transforms = Vec::new();

        for (&l_u32, ch) in &ds.channels {
            let l = l_u32 as usize;
            if l >= 8 {
                continue;
            }
            let principal_n = ch.n as usize;
            let radius = ch.r_cut;
            if principal_n <= l || radius <= 0. {
                return Err(invalid("invalid PAW angular momentum or radius"));
            }
            let occupations = ch.occupations.data();
            let refs = occupations.len();
            if refs == 0 {
                return Err(invalid("a PAW channel needs reference waves"));
            }
            if ch.ae_waves.len() != refs {
                return Err(invalid("PAW wave table dimensions disagree"));
            }
            let proj_buffers = if raw {
                &ch.raw_projectors
            } else {
                &ch.projectors
            };
            if proj_buffers.len() != refs {
                return Err(invalid("PAW wave table dimensions disagree"));
            }
            for i in 0..refs {
                if ch.ae_waves[i].as_slice().len() != n || proj_buffers[i].as_slice().len() != n {
                    return Err(invalid("PAW wave table dimensions disagree"));
                }
            }
            let n_sq = product(&[refs, refs])?;
            if ch.coupling.len() != n_sq
                || ch.overlap_correction.len() != n_sq
                || ch.vanderbilt.len() != n_sq
            {
                return Err(invalid("PAW channel matrix dimensions disagree"));
            }
            // The channel's matrices are the file's numbers rounded once to `R`; the transform,
            // the products and the mixed waves below are formed in `R`.
            let round = |values: &[f64]| {
                DMatrix::from_row_slice(refs, refs, values).map(|x| <R as Real>::constant(x))
            };
            let coupling = round(ch.coupling.data());
            let overlap = round(ch.overlap_correction.data());
            let b_file = DMatrix::from_row_slice(refs, refs, ch.vanderbilt.data());
            let b = round(ch.vanderbilt.data());
            let transform: DMatrix<R> = if raw {
                b.clone()
                    .try_inverse()
                    .ok_or_else(|| invalid("singular PAW projector transform"))?
            } else {
                DMatrix::identity(refs, refs)
            };
            let ae_waves: Vec<Vec<f64>> = (0..refs)
                .map(|i| ch.ae_waves[i].as_slice().to_vec())
                .collect();
            let mut dual_ps = Vec::with_capacity(refs);
            // At float32 the smooth waves are the record's stored tables, each number rounded
            // once: its Bessel sum has cancelling coefficients, whose float32 evaluation loses
            // what the raw-basis combinations then amplify. A record without the tables (or on
            // another grid) sums the series.
            let stored = <R as Real>::PRECISION == mandacaru_math::storage::Precision::Float32
                && ch.pseudo_waves.len() == refs
                && ch
                    .pseudo_waves
                    .iter()
                    .all(|w| w.as_slice().len() == r_slice.len());
            for i in 0..refs {
                dual_ps.push(if stored {
                    ch.pseudo_waves[i]
                        .as_slice()
                        .iter()
                        .map(|x| <R as Real>::constant(*x).report())
                        .collect()
                } else {
                    dual_pseudo_wave_in::<R>(
                        ctx,
                        l,
                        r_slice,
                        radius,
                        &ae_waves[i],
                        ch.wavevectors[i].data(),
                        ch.wave_coefficients[i].data(),
                    )?
                });
            }
            let projectors = (0..refs)
                .map(|i| {
                    Cubic::new_in::<R>(
                        ctx,
                        ctx.copy_slice(r_slice)?,
                        ctx.copy_slice(proj_buffers[i].as_slice())?,
                    )
                    .map(Arc::new)
                })
                .collect::<Result<Vec<_>>>()?;
            let reference = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                refs,
                occupations
                    .iter()
                    .map(|o| <R as Real>::constant(*o) / <R as Real>::constant((2 * l + 1) as f64)),
            ));
            let shell_weights = crate::shell::channel_weights_in::<R>(
                ctx,
                &ae_waves,
                b_file.as_slice(),
                radius,
                r_slice,
                occupations,
                if raw {
                    crate::onecenter::Basis::Raw
                } else {
                    crate::onecenter::Basis::Dual
                },
            )
            .ok();
            let shell_sphere_fraction = crate::shell::channel_sphere_fraction_in::<R>(
                ctx,
                &ae_waves,
                b_file.as_slice(),
                radius,
                r_slice,
                occupations,
            )
            .ok();
            channels.push(Channel {
                l,
                radius,
                projectors,
                ae: ae_waves,
                ps: dual_ps,
                coupling: (&transform * coupling * transform.transpose()).map(|x| x.report()),
                overlap: (&transform * overlap * transform.transpose()).map(|x| x.report()),
                reference: positive_in::<R>(if raw {
                    b.transpose() * reference * b
                } else {
                    reference
                })?,
                xc: DMatrix::zeros(refs, refs),
                core_exchange: DMatrix::zeros(refs, refs),
                weights: shell_weights,
                sphere_fraction: shell_sphere_fraction,
                transform: transform.map(|x| x.report()),
            });
            transforms.push(transform);
        }

        let shift = functional
            .and_then(|f| crate::meta_sphere::sphere_functional(f, ds))
            .map(|target| crate::meta_sphere::SphereShift::new_in::<R>(ctx, ds, target))
            .transpose()?;
        // The record's constant is rounded once to `R` and every sum is formed in `R`.
        let mut dft_constant = <R as Real>::constant(ds.one_center_energy) + terms.core_offset;
        if let Some(shift) = &shift {
            dft_constant += <R as Real>::constant(shift.constant);
        }
        let dft_constant = dft_constant.report();
        let xc_core = Cubic::new_in::<R>(
            ctx,
            ctx.copy_slice(r_slice)?,
            ctx.copy_slice(xc_core_slice)?,
        )?;
        // A version 4 record stores the kinetic-energy density of its core; a version 3 one has
        // the von Weizsaecker form of the smooth core.
        let xc_core_tau = match &ds.smooth_core_tau {
            Some(stored) => Cubic::new_in::<R>(
                ctx,
                ctx.copy_slice(r_slice)?,
                ctx.copy_slice(stored.as_slice())?,
            )?,
            None => crate::fields::core_kinetic_in::<R>(ctx, &xc_core)?,
        };
        let local_radius = ds.r_cut_local;
        for ((ch, transform), block) in channels.iter_mut().zip(transforms).zip(&terms.blocks) {
            let refs = ch.ae.len();
            if block.l != ch.l {
                return Err(invalid("the reference blocks disagree with the channels"));
            }
            ch.xc = block.xc.map(|x| x.report());
            if let Some(block) = shift.as_ref().and_then(|s| s.blocks.get(&(ch.l as u32))) {
                // The record's coupling holds its own functional's block; the calculation's
                // meta-GGA block replaces it (`ch.xc` stays the record's, which the Hartree-Fock
                // removal of the semilocal part subtracts).
                let block = block.map(|x| <R as Real>::constant(x));
                ch.coupling = (ch.coupling.map(<R as Real>::constant)
                    + &transform * block * transform.transpose())
                .map(|x| x.report());
            }
            ch.core_exchange = block.core_exchange.map(|x| x.report());
            let mix = |waves: &Vec<Vec<f64>>| {
                (0..refs)
                    .map(|i| {
                        (0..n)
                            .map(|k| {
                                (0..refs)
                                    .map(|j| transform[(i, j)] * <R as Real>::constant(waves[j][k]))
                                    .fold(-<R as Real>::ZERO, |sum, x| sum + x)
                                    .report()
                            })
                            .collect()
                    })
                    .collect()
            };
            ch.ae = mix(&ch.ae);
            ch.ps = mix(&ch.ps);
        }
        let compensation_radius = ds.compensation_radius;
        if charge <= 0. || local_radius <= 0. || compensation_radius <= 0. {
            return Err(invalid("PAW charges and radii must be positive"));
        }
        let mut spin_orbit = Vec::new();
        for (&l, entry) in &ds.spin_orbit {
            let scalar = ds.channels.get(&l).ok_or_else(|| {
                invalid("a spin-orbit channel of the dataset has no scalar channel")
            })?;
            let radials = entry
                .projectors
                .iter()
                .map(|t| {
                    Cubic::new_in::<R>(ctx, ctx.copy_slice(r_slice)?, ctx.copy_slice(t.as_slice())?)
                })
                .collect::<Result<Vec<_>>>()?;
            spin_orbit.push(SpinOrbitChannel {
                l: l as usize,
                radius: scalar.r_cut.max(ds.r_cut_local),
                radials,
                coupling: mandacaru_models::spin_orbit::Coupling {
                    radial: entry.coupling.shape()[0],
                    values: entry.coupling.data().to_vec(),
                },
            });
        }
        // A float32 run in the raw projector basis forms its one-center terms in the dual basis,
        // where the waves are not the large combinations of the raw ones ([`Species::dual`]).
        let dual = if raw && <R as Real>::PRECISION == mandacaru_math::storage::Precision::Float32 {
            Some(Box::new(Self::from_dataset_in::<R>(
                ctx, ds, false, functional,
            )?))
        } else {
            None
        };
        Ok(Self {
            atomic_number,
            charge,
            local_radius,
            compensation_radius,
            nlcc_radius: ds.nlcc.r_nlcc.filter(|_| ds.nlcc.applied),
            ionic: Cubic::new_in::<R>(ctx, ctx.copy_slice(r_slice)?, ctx.copy_slice(ionic_slice)?)?,
            channels,
            xc_core,
            xc_core_tau,
            core_density: (core_charge > 1e-6).then(|| core_slice.to_vec()),
            frozen_core: support.frozen,
            dft_constant,
            relativistic_exchange: ds.relativistic_exchange,
            core_refusal: support.refusal,
            hybrid_core_supported: support.hybrid,
            spin_orbit,
            xc_reference: XcReference {
                all_electron: terms.all_electron.iter().map(|x| x.report()).collect(),
                smooth: terms.smooth.iter().map(|x| x.report()).collect(),
                inside: terms.inside,
            },
            dual,
            _memory: memory,
        })
    }

    /// [`Species::parse`] with the reference atom's terms, the smooth waves, the
    /// matrices and the splines' curvature formed in the scalar `R` of the calculation, from the
    /// payload's float64 tables each rounded once (the same one-center terms as
    /// [`Species::from_dataset_in`], by [`crate::reference_blocks::reference_terms_of`]); stored
    /// widened. Float64 is the arithmetic it always was.
    pub fn parse_with_options_in<R: Real + mandacaru_models::xc::Scalar>(
        ctx: &Context,
        v: &Value,
        arrays: &mut Arrays,
        raw: bool,
    ) -> Result<Self> {
        // A float32 species in the raw projector basis carries its dual-basis companion
        // ([`Species::dual`]), read from the payload's dual projectors when it has them.
        let mut companion: Option<Arrays> = None;
        if raw && R::PRECISION == mandacaru_math::storage::Precision::Float32 {
            let named = v["channels"].as_array().is_some_and(|entries| {
                entries.iter().all(|e| {
                    e["projectors"]
                        .as_str()
                        .is_some_and(|key| arrays.contains_key(key))
                })
            });
            if named {
                let mut copy = Arrays::new();
                for (key, buffer) in arrays.iter() {
                    copy.insert(key.clone(), ctx.copy_slice(buffer.as_slice())?);
                }
                companion = Some(copy);
            }
        }
        if v["spin_orbit"].as_bool() != Some(false) {
            return Err(invalid(
                "a PAW species given as radial tables carries no spin-orbit projector terms; \
                 give its dataset record",
            ));
        }
        let atomic_number = u8::try_from(count(&v["atomic_number"])?)
            .ok()
            .filter(|z| (1..=118).contains(z))
            .ok_or_else(|| invalid("invalid PAW atomic number"))?;
        let charge = number(&v["charge"])?;
        let r = table(arrays, &v["r"])?;
        let ionic = table(arrays, &v["ionic"])?;
        validate(r.as_slice(), ionic.as_slice())?;
        let core = table(arrays, &v["core"])?;
        validate(r.as_slice(), core.as_slice())?;
        let core_charge = core_charge_in::<R>(r.as_slice(), core.as_slice())?;
        let entries = v["channels"]
            .as_array()
            .ok_or_else(|| invalid("PAW channels must be a list"))?;
        if core.as_slice().iter().any(|v| *v < 0.) {
            return Err(invalid("core density must be nonnegative"));
        }
        // The core states of a species given as tables, as a record stores them (`n`, `l`,
        // `occupation` and the table of `u = r R`); a species without the key has none.
        let states = match v.get("core_states") {
            None | Some(Value::Null) => None,
            Some(list) => Some(
                list.as_array()
                    .ok_or_else(|| invalid("PAW core states must be a list"))?
                    .iter()
                    .map(|e| {
                        Ok((
                            u32::try_from(count(&e["n"])?)
                                .map_err(|_| invalid("invalid core state n"))?,
                            u32::try_from(count(&e["l"])?)
                                .map_err(|_| invalid("invalid core state l"))?,
                            number(&e["occupation"])?,
                            table(arrays, &e["orbital"])?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?,
            ),
        };
        let stored: Option<Vec<StoredShell<'_>>> = states.as_ref().map(|states| {
            states
                .iter()
                .map(|(n, l, occupation, orbital)| StoredShell {
                    n: *n,
                    l: *l,
                    occupation: *occupation,
                    orbital: orbital.as_slice(),
                })
                .collect()
        });
        let _core_memory = ctx.reserve(product(&[
            r.as_slice().len(),
            stored.as_ref().map_or(0, Vec::len) + 3,
            8,
        ])?)?;
        let support = core_support::<R>(
            &format!("Z = {atomic_number}"),
            atomic_number,
            charge,
            (r.as_slice(), core.as_slice()),
            core_charge,
            stored.as_deref(),
        );
        let valence = table(arrays, &v["valence"])?;
        validate(r.as_slice(), valence.as_slice())?;
        let xc_core = table(arrays, &v["xc_core"])?;
        validate(r.as_slice(), xc_core.as_slice())?;
        let total_refs: usize = entries
            .iter()
            .map(|e| e["occupations"].as_array().map_or(0, Vec::len))
            .sum();
        let memory = ctx.reserve(
            product(&[
                r.as_slice().len(),
                total_refs
                    .checked_add(4)
                    .ok_or(mandacaru_math::Error::Overflow)?,
                8,
                8,
            ])?
            .checked_add(product(&[total_refs, total_refs, 8, 12])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        // The channels' tables, read first so the reference terms borrow them.
        struct Read {
            l: usize,
            radius: f64,
            occupations: Vec<f64>,
            ae: Buffer<f64>,
            projectors: Buffer<f64>,
            coupling: DMatrix<f64>,
            overlap: DMatrix<f64>,
            vanderbilt: DMatrix<f64>,
            wavevectors: Vec<Buffer<f64>>,
            coefficients: Vec<Buffer<f64>>,
        }
        let n = r.as_slice().len();
        let mut read = Vec::new();
        for entry in entries {
            let l = count(&entry["l"])?;
            let principal_n = count(&entry["principal_n"])?;
            let radius = number(&entry["radius"])?;
            if l > mandacaru_models::atom::MAX_L || principal_n <= l || radius <= 0. {
                return Err(invalid("invalid PAW angular momentum or radius"));
            }
            let occupations = entry["occupations"]
                .as_array()
                .ok_or_else(|| invalid("missing PAW occupations"))?
                .iter()
                .map(number)
                .collect::<Result<Vec<_>>>()?;
            let refs = occupations.len();
            if refs == 0 {
                return Err(invalid("a PAW channel needs reference waves"));
            }
            let ae = table(arrays, &entry["ae"])?;
            let projectors = table(
                arrays,
                &entry[if raw { "raw_projectors" } else { "projectors" }],
            )?;
            if ae.as_slice().len() != product(&[refs, n])?
                || projectors.as_slice().len() != product(&[refs, n])?
            {
                return Err(invalid("PAW wave table dimensions disagree"));
            }
            let coupling = matrix(arrays, &entry["coupling"], refs)?;
            let overlap = matrix(arrays, &entry["overlap"], refs)?;
            let vanderbilt = matrix(arrays, &entry["vanderbilt"], refs)?;
            let (mut wavevectors, mut coefficients) = (Vec::new(), Vec::new());
            for i in 0..refs {
                let q = table(arrays, &entry["wavevectors"][i])?;
                let c = table(arrays, &entry["wave_coefficients"][i])?;
                if q.as_slice().len() != c.as_slice().len() {
                    return Err(invalid("PAW Bessel expansion dimensions disagree"));
                }
                wavevectors.push(q);
                coefficients.push(c);
            }
            read.push(Read {
                l,
                radius,
                occupations,
                ae,
                projectors,
                coupling,
                overlap,
                vanderbilt,
                wavevectors,
                coefficients,
            });
        }
        let functional = v["functional"]
            .as_str()
            .ok_or_else(|| invalid("missing reference functional"))?;
        let relativistic = v["relativistic_exchange"]
            .as_bool()
            .ok_or_else(|| invalid("missing reference exchange convention"))?;
        let local_radius = number(&v["local_radius"])?;
        let flat: Vec<Vec<f64>> = read
            .iter()
            .map(|c| {
                let refs = c.occupations.len();
                (0..refs * refs)
                    .map(|k| c.vanderbilt[(k / refs, k % refs)])
                    .collect()
            })
            .collect();
        let terms = crate::reference_blocks::reference_terms_of::<R>(
            ctx,
            &crate::reference_blocks::ReferenceInput {
                r: r.as_slice(),
                core_density: core.as_slice(),
                valence_density: valence.as_slice(),
                smooth_core: xc_core.as_slice(),
                xc: functional,
                relativistic_exchange: relativistic,
                r_cut_local: local_radius,
                channels: read
                    .iter()
                    .zip(&flat)
                    .map(|(c, flat)| {
                        let refs = c.occupations.len();
                        crate::reference_blocks::ReferenceChannel {
                            l: c.l,
                            radius: c.radius,
                            occupations: &c.occupations,
                            vanderbilt: flat,
                            ae: (0..refs)
                                .map(|i| &c.ae.as_slice()[i * n..(i + 1) * n])
                                .collect(),
                            wavevectors: c.wavevectors.iter().map(|q| q.as_slice()).collect(),
                            coefficients: c.coefficients.iter().map(|q| q.as_slice()).collect(),
                            stored: Vec::new(),
                        }
                    })
                    .collect(),
            },
            support.frozen.as_ref(),
            raw,
        )?;
        let mut channels = Vec::new();
        let mut transforms = Vec::new();
        for (c, flat) in read.iter().zip(&flat) {
            let (l, radius, occupations) = (c.l, c.radius, &c.occupations);
            let refs = occupations.len();
            let round = |m: &DMatrix<f64>| m.map(|x| <R as Real>::constant(x));
            let (coupling, overlap, b) =
                (round(&c.coupling), round(&c.overlap), round(&c.vanderbilt));
            let transform: DMatrix<R> = if raw {
                b.clone()
                    .try_inverse()
                    .ok_or_else(|| invalid("singular PAW projector transform"))?
            } else {
                DMatrix::identity(refs, refs)
            };
            let ae_waves: Vec<Vec<f64>> = (0..refs)
                .map(|i| c.ae.as_slice()[i * n..(i + 1) * n].to_vec())
                .collect();
            let mut dual_ps = Vec::with_capacity(refs);
            for i in 0..refs {
                dual_ps.push(dual_pseudo_wave_in::<R>(
                    ctx,
                    l,
                    r.as_slice(),
                    radius,
                    &ae_waves[i],
                    c.wavevectors[i].as_slice(),
                    c.coefficients[i].as_slice(),
                )?);
            }
            let projectors = (0..refs)
                .map(|i| {
                    Cubic::new_in::<R>(
                        ctx,
                        ctx.copy_slice(r.as_slice())?,
                        ctx.copy_slice(&c.projectors.as_slice()[i * n..(i + 1) * n])?,
                    )
                    .map(Arc::new)
                })
                .collect::<Result<Vec<_>>>()?;
            let reference = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                refs,
                occupations
                    .iter()
                    .map(|o| <R as Real>::constant(*o) / <R as Real>::constant((2 * l + 1) as f64)),
            ));
            let b_file = DMatrix::from_row_slice(refs, refs, flat);
            let shell_weights = crate::shell::channel_weights_in::<R>(
                ctx,
                &ae_waves,
                b_file.as_slice(),
                radius,
                r.as_slice(),
                occupations,
                if raw {
                    crate::onecenter::Basis::Raw
                } else {
                    crate::onecenter::Basis::Dual
                },
            )
            .ok();
            let shell_sphere_fraction = crate::shell::channel_sphere_fraction_in::<R>(
                ctx,
                &ae_waves,
                b_file.as_slice(),
                radius,
                r.as_slice(),
                occupations,
            )
            .ok();
            channels.push(Channel {
                l,
                radius,
                projectors,
                ae: ae_waves,
                ps: dual_ps,
                coupling: (&transform * coupling * transform.transpose()).map(|x| x.report()),
                overlap: (&transform * overlap * transform.transpose()).map(|x| x.report()),
                reference: positive_in::<R>(if raw {
                    b.transpose() * reference * b
                } else {
                    reference
                })?,
                xc: DMatrix::zeros(refs, refs),
                core_exchange: DMatrix::zeros(refs, refs),
                weights: shell_weights,
                sphere_fraction: shell_sphere_fraction,
                transform: transform.map(|x| x.report()),
            });
            transforms.push(transform);
        }
        let dft_constant =
            (<R as Real>::constant(number(&v["one_center_energy"])?) + terms.core_offset).report();
        let xc_core = Cubic::new_in::<R>(ctx, ctx.copy_slice(r.as_slice())?, xc_core)?;
        // A payload that names the stored kinetic-energy density of its core (a version 4
        // record's `smooth_core_tau`) is read; one without it has the von Weizsaecker form of
        // the smooth core, as a version 3 record does.
        let xc_core_tau = match v.get("smooth_core_tau").filter(|t| !t.is_null()) {
            Some(entry) => {
                let stored = table(arrays, entry)?;
                validate(r.as_slice(), stored.as_slice())?;
                Cubic::new_in::<R>(ctx, ctx.copy_slice(r.as_slice())?, stored)?
            }
            None => crate::fields::core_kinetic_in::<R>(ctx, &xc_core)?,
        };
        for ((ch, transform), block) in channels.iter_mut().zip(transforms).zip(&terms.blocks) {
            let refs = ch.ae.len();
            ch.xc = block.xc.map(|x| x.report());
            ch.core_exchange = block.core_exchange.map(|x| x.report());
            let mix = |waves: &Vec<Vec<f64>>| {
                (0..refs)
                    .map(|i| {
                        (0..n)
                            .map(|k| {
                                (0..refs)
                                    .map(|j| transform[(i, j)] * <R as Real>::constant(waves[j][k]))
                                    .fold(-<R as Real>::ZERO, |sum, x| sum + x)
                                    .report()
                            })
                            .collect()
                    })
                    .collect()
            };
            ch.ae = mix(&ch.ae);
            ch.ps = mix(&ch.ps);
        }
        let compensation_radius = number(&v["compensation_radius"])?;
        if charge <= 0. || local_radius <= 0. || compensation_radius <= 0. {
            return Err(invalid("PAW charges and radii must be positive"));
        }
        let dual = match companion {
            Some(mut copy) => Some(Box::new(Self::parse_with_options_in::<R>(
                ctx, v, &mut copy, false,
            )?)),
            None => None,
        };
        Ok(Self {
            atomic_number,
            charge,
            local_radius,
            compensation_radius,
            nlcc_radius: None,
            ionic: Cubic::new_in::<R>(ctx, r, ionic)?,
            channels,
            xc_core,
            xc_core_tau,
            core_density: (core_charge > 1e-6).then(|| core.as_slice().to_vec()),
            frozen_core: support.frozen,
            dft_constant,
            relativistic_exchange: relativistic,
            core_refusal: support.refusal,
            hybrid_core_supported: support.hybrid,
            spin_orbit: Vec::new(),
            xc_reference: XcReference {
                all_electron: terms.all_electron.iter().map(|x| x.report()).collect(),
                smooth: terms.smooth.iter().map(|x| x.report()).collect(),
                inside: terms.inside,
            },
            dual,
            _memory: memory,
        })
    }
}
