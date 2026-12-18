//! Typed radial tables decoded by the Python file-format adapter.
use super::invalid;
use crate::{core_exchange::FrozenCore, core_exchange::StoredShell};
use mandacaru_math::{product, Buffer, Context, Result};
use mandacaru_math::{radial::integrate, radial::validate, spline::Cubic};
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
fn core_support(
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
    match states.map(|s| FrozenCore::from_states(symbol, r, density, electrons, s)) {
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

/// What a record says about its frozen core: the atomic number, the stored core charge, and the
/// [`CoreSupport`] (the frozen core of the stored states, or the reason it has none), with the
/// memory reserved for them. One owner for the species and for the sphere blocks of any scalar.
pub(crate) struct CoreFacts {
    pub atomic_number: u8,
    pub core_charge: f64,
    pub support: CoreSupport,
    pub _memory: mandacaru_math::Reservation,
}

pub(crate) fn core_facts(ctx: &Context, ds: &crate::record::PawDataset) -> Result<CoreFacts> {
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
    let core_charge = integrate(
        r_slice,
        &r_slice
            .iter()
            .zip(core_slice)
            .map(|(r, n)| 4. * PI * r * r * n)
            .collect::<Vec<_>>(),
    )?;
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
    let support = core_support(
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

impl Species {
    pub fn local(&self, r: f64) -> f64 {
        let knots = self.ionic.knots.as_slice();
        if r > knots[knots.len() - 1] {
            -self.charge / r
        } else {
            self.ionic.value_slope_regular(r, 0).0
        }
    }
    pub fn parse(ctx: &Context, v: &Value, arrays: &mut Arrays, raw: bool) -> Result<Self> {
        Self::parse_with_options(ctx, v, arrays, raw, false)
    }

    pub fn from_dataset(
        ctx: &Context,
        ds: &crate::record::PawDataset,
        raw: bool,
        allow_spin_orbit: bool,
    ) -> Result<Self> {
        Self::from_dataset_for(ctx, ds, raw, allow_spin_orbit, None)
    }

    /// [`Species::from_dataset`] for a calculation with `functional` (`None`: the record's own).
    /// A meta-GGA the record was not generated with (r2SCAN on a PBE record) takes its sphere
    /// terms from that functional ([`crate::meta_sphere`]); every other case reads the record as
    /// it is.
    pub fn from_dataset_for(
        ctx: &Context,
        ds: &crate::record::PawDataset,
        raw: bool,
        allow_spin_orbit: bool,
        functional: Option<&str>,
    ) -> Result<Self> {
        Self::from_dataset_in::<f64>(ctx, ds, raw, allow_spin_orbit, functional)
    }

    /// [`Species::from_dataset_for`] with the reference atom's terms formed in the scalar `R` of
    /// the calculation ([`crate::reference_blocks`]: the one-center exchange-correlation blocks,
    /// the frozen-core exchange, the smooth core's energy offset and the reference densities),
    /// stored widened. The record's own tables and every other field of the species are float64.
    pub fn from_dataset_in<R: mandacaru_math::Real + mandacaru_models::xc::Scalar>(
        ctx: &Context,
        ds: &crate::record::PawDataset,
        raw: bool,
        allow_spin_orbit: bool,
        functional: Option<&str>,
    ) -> Result<Self> {
        if !allow_spin_orbit && !ds.spin_orbit.is_empty() {
            return Err(invalid(
                "native molecular PAW spin-orbit projector terms are not yet implemented",
            ));
        }
        let CoreFacts {
            atomic_number,
            core_charge,
            support,
            _memory: _core_memory,
        } = core_facts(ctx, ds)?;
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
            let coupling = DMatrix::from_row_slice(refs, refs, ch.coupling.data());
            let overlap = DMatrix::from_row_slice(refs, refs, ch.overlap_correction.data());
            let b = DMatrix::from_row_slice(refs, refs, ch.vanderbilt.data());
            let transform = if raw {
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
            for i in 0..refs {
                dual_ps.push(dual_pseudo_wave(
                    ctx,
                    l,
                    r_slice,
                    radius,
                    &ae_waves[i],
                    ch.wavevectors[i].data(),
                    ch.wave_coefficients[i].data(),
                )?);
            }
            let projectors = (0..refs)
                .map(|i| {
                    Cubic::new(
                        ctx,
                        ctx.copy_slice(r_slice)?,
                        ctx.copy_slice(proj_buffers[i].as_slice())?,
                    )
                    .map(Arc::new)
                })
                .collect::<Result<Vec<_>>>()?;
            let reference = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                refs,
                occupations.iter().map(|o| o / (2 * l + 1) as f64),
            ));
            let shell_weights = crate::shell::channel_weights(
                ctx,
                &ae_waves,
                b.as_slice(),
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
            let shell_sphere_fraction = crate::shell::channel_sphere_fraction(
                ctx,
                &ae_waves,
                b.as_slice(),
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
                coupling: &transform * coupling * transform.transpose(),
                overlap: &transform * overlap * transform.transpose(),
                reference: if raw {
                    b.transpose() * reference * b
                } else {
                    reference
                },
                xc: DMatrix::zeros(refs, refs),
                core_exchange: DMatrix::zeros(refs, refs),
                weights: shell_weights,
                sphere_fraction: shell_sphere_fraction,
            });
            transforms.push(transform);
        }

        let core_offset = terms.core_offset.report();
        let shift = functional
            .and_then(|f| crate::meta_sphere::sphere_functional(f, ds))
            .map(|target| crate::meta_sphere::SphereShift::new(ctx, ds, target))
            .transpose()?;
        let mut dft_constant = ds.one_center_energy + core_offset;
        if let Some(shift) = &shift {
            dft_constant += shift.constant;
        }
        let xc_core = Cubic::new(
            ctx,
            ctx.copy_slice(r_slice)?,
            ctx.copy_slice(xc_core_slice)?,
        )?;
        // A version 4 record stores the kinetic-energy density of its core; a version 3 one has
        // the von Weizsaecker form of the smooth core.
        let xc_core_tau = match &ds.smooth_core_tau {
            Some(stored) => Cubic::new(
                ctx,
                ctx.copy_slice(r_slice)?,
                ctx.copy_slice(stored.as_slice())?,
            )?,
            None => crate::fields::core_kinetic(ctx, &xc_core)?,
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
                ch.coupling += &transform * block * transform.transpose();
            }
            ch.core_exchange = block.core_exchange.map(|x| x.report());
            let mix = |waves: &Vec<Vec<f64>>| {
                (0..refs)
                    .map(|i| {
                        (0..n)
                            .map(|k| (0..refs).map(|j| transform[(i, j)] * waves[j][k]).sum())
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
        if allow_spin_orbit {
            for (&l, entry) in &ds.spin_orbit {
                let scalar = ds.channels.get(&l).ok_or_else(|| {
                    invalid("a spin-orbit channel of the dataset has no scalar channel")
                })?;
                let radials = entry
                    .projectors
                    .iter()
                    .map(|t| {
                        Cubic::new(ctx, ctx.copy_slice(r_slice)?, ctx.copy_slice(t.as_slice())?)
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
        }
        Ok(Self {
            atomic_number,
            charge,
            local_radius,
            compensation_radius,
            nlcc_radius: ds.nlcc.r_nlcc.filter(|_| ds.nlcc.applied),
            ionic: Cubic::new(ctx, ctx.copy_slice(r_slice)?, ctx.copy_slice(ionic_slice)?)?,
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
            _memory: memory,
        })
    }

    pub fn parse_with_options(
        ctx: &Context,
        v: &Value,
        arrays: &mut Arrays,
        raw: bool,
        allow_spin_orbit: bool,
    ) -> Result<Self> {
        if !allow_spin_orbit && v["spin_orbit"].as_bool() != Some(false) {
            return Err(invalid(
                "native molecular PAW spin-orbit projector terms are not yet implemented",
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
        let core_charge = integrate(
            r.as_slice(),
            &r.as_slice()
                .iter()
                .zip(core.as_slice())
                .map(|(r, n)| 4. * PI * r * r * n)
                .collect::<Vec<_>>(),
        )?;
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
        let support = core_support(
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
        let mut all_density = core.as_slice().to_vec();
        let mut channels = Vec::new();
        let n = r.as_slice().len();
        let mut transforms = Vec::new();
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
            let b = matrix(arrays, &entry["vanderbilt"], refs)?;
            let transform = if raw {
                b.clone()
                    .try_inverse()
                    .ok_or_else(|| invalid("singular PAW projector transform"))?
            } else {
                DMatrix::identity(refs, refs)
            };
            let mut dual_ps = vec![vec![0.; n]; refs];
            for i in 0..refs {
                let q = table(arrays, &entry["wavevectors"][i])?;
                let c = table(arrays, &entry["wave_coefficients"][i])?;
                if q.as_slice().len() != c.as_slice().len() {
                    return Err(invalid("PAW Bessel expansion dimensions disagree"));
                }
                let j = mandacaru_math::kernels::bessel(ctx, l as i32, r.as_slice(), q.as_slice())?;
                for k in 0..n {
                    dual_ps[i][k] = if r.as_slice()[k] <= radius {
                        (0..c.as_slice().len())
                            .map(|z| c.as_slice()[z] * j.as_slice()[k * c.as_slice().len() + z])
                            .sum()
                    } else {
                        ae.as_slice()[i * n + k]
                    };
                    all_density[k] += occupations[i] * ae.as_slice()[i * n + k].powi(2) / (4. * PI);
                }
            }
            let ae_waves: Vec<Vec<f64>> = (0..refs)
                .map(|i| ae.as_slice()[i * n..(i + 1) * n].to_vec())
                .collect();
            let projectors = (0..refs)
                .map(|i| {
                    Cubic::new(
                        ctx,
                        ctx.copy_slice(r.as_slice())?,
                        ctx.copy_slice(&projectors.as_slice()[i * n..(i + 1) * n])?,
                    )
                    .map(Arc::new)
                })
                .collect::<Result<Vec<_>>>()?;
            let reference = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                refs,
                occupations.iter().map(|o| o / (2 * l + 1) as f64),
            ));
            let shell_weights = crate::shell::channel_weights(
                ctx,
                &ae_waves,
                b.as_slice(),
                radius,
                r.as_slice(),
                &occupations,
                if raw {
                    crate::onecenter::Basis::Raw
                } else {
                    crate::onecenter::Basis::Dual
                },
            )
            .ok();
            let shell_sphere_fraction = crate::shell::channel_sphere_fraction(
                ctx,
                &ae_waves,
                b.as_slice(),
                radius,
                r.as_slice(),
                &occupations,
            )
            .ok();
            channels.push(Channel {
                l,
                radius,
                projectors,
                ae: ae_waves,
                ps: dual_ps,
                coupling: &transform * coupling * transform.transpose(),
                overlap: &transform * overlap * transform.transpose(),
                reference: if raw {
                    b.transpose() * reference * b
                } else {
                    reference
                },
                xc: DMatrix::zeros(refs, refs),
                core_exchange: DMatrix::zeros(refs, refs),
                weights: shell_weights,
                sphere_fraction: shell_sphere_fraction,
            });
            transforms.push(transform);
        }
        let functional = v["functional"]
            .as_str()
            .ok_or_else(|| invalid("missing reference functional"))?;
        let relativistic = v["relativistic_exchange"]
            .as_bool()
            .ok_or_else(|| invalid("missing reference exchange convention"))?;
        let ae_xc = mandacaru_models::spherical::exchange_correlation(
            ctx,
            r.as_slice(),
            &all_density,
            functional,
            relativistic,
        )?;
        let smooth_density = valence
            .as_slice()
            .iter()
            .zip(xc_core.as_slice())
            .map(|(a, b)| a + b)
            .collect::<Vec<_>>();
        let ps_xc = mandacaru_models::spherical::exchange_correlation(
            ctx,
            r.as_slice(),
            &smooth_density,
            functional,
            relativistic,
        )?;
        let bare_xc = mandacaru_models::spherical::exchange_correlation(
            ctx,
            r.as_slice(),
            valence.as_slice(),
            functional,
            relativistic,
        )?;
        let valence_potential = |potential: &[f64]| -> Result<f64> {
            integrate(
                r.as_slice(),
                &(0..n)
                    .map(|k| {
                        4. * PI * r.as_slice()[k].powi(2) * valence.as_slice()[k] * potential[k]
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let core_offset =
            bare_xc.energy - valence_potential(bare_xc.potential.as_slice())? - ps_xc.energy
                + valence_potential(ps_xc.potential.as_slice())?;
        let dft_constant = number(&v["one_center_energy"])? + core_offset;
        let xc_core = Cubic::new(ctx, ctx.copy_slice(r.as_slice())?, xc_core)?;
        // A payload that names the stored kinetic-energy density of its core (a version 4
        // record's `smooth_core_tau`) is read; one without it has the von Weizsaecker form of
        // the smooth core, as a version 3 record does.
        let xc_core_tau = match v.get("smooth_core_tau").filter(|t| !t.is_null()) {
            Some(entry) => {
                let stored = table(arrays, entry)?;
                validate(r.as_slice(), stored.as_slice())?;
                Cubic::new(ctx, ctx.copy_slice(r.as_slice())?, stored)?
            }
            None => crate::fields::core_kinetic(ctx, &xc_core)?,
        };
        let local_radius = number(&v["local_radius"])?;
        let sphere = channels
            .iter()
            .map(|c| c.radius)
            .fold(local_radius, f64::max);
        let inside = (r.as_slice().partition_point(|x| *x < sphere) + 1).min(n);
        for (ch, transform) in channels.iter_mut().zip(transforms) {
            let refs = ch.ae.len();
            let mut vx = DMatrix::zeros(refs, refs);
            for i in 0..refs {
                for j in 0..refs {
                    let values: Vec<_> = (0..inside)
                        .map(|k| {
                            (ae_xc.potential.as_slice()[k] * ch.ae[i][k] * ch.ae[j][k]
                                - ps_xc.potential.as_slice()[k] * ch.ps[i][k] * ch.ps[j][k])
                                * r.as_slice()[k].powi(2)
                        })
                        .collect();
                    vx[(i, j)] = integrate(&r.as_slice()[..inside], &values)?;
                }
            }
            ch.xc = &transform * vx * transform.transpose();
            if let Some(core) = &support.frozen {
                let exchange = core.exchange(r.as_slice(), ch.l, &ch.ae)?;
                ch.core_exchange = &transform * exchange * transform.transpose();
            }
            let mix = |waves: &Vec<Vec<f64>>| {
                (0..refs)
                    .map(|i| {
                        (0..n)
                            .map(|k| (0..refs).map(|j| transform[(i, j)] * waves[j][k]).sum())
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
        Ok(Self {
            atomic_number,
            charge,
            local_radius,
            compensation_radius,
            nlcc_radius: None,
            ionic: Cubic::new(ctx, r, ionic)?,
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
                all_electron: all_density,
                smooth: smooth_density,
                inside,
            },
            _memory: memory,
        })
    }
}
