//! The one-center (sphere) exchange-correlation of an r2SCAN calculation on a record that was
//! generated with another semilocal functional (the `pbe-sr` and `pbe-fr` libraries).
//!
//! A record stores the sphere operator its generator linearized at the reference atom: the
//! coupling `D_ij` holds the generating functional's exchange-correlation block
//! `int (v^AE R_i R_j - v^ps R~_i R~_j) r^2 dr`, and `one_center_energy` the double-counting
//! constant of the same functional. A meta-GGA reads the grid part (the smooth density, its
//! gradient and `tau` on the real-space grid) with its own functional; its sphere part has to be
//! the same functional, or the sphere and the grid disagree. This module re-derives the sphere
//! part for the functional of the calculation from facts the record already carries, and returns
//! the *change* from what the record holds, so the record's other terms (kinetic, Hartree, ionic,
//! core exchange) stay as they are:
//!
//! * the all-electron and smooth densities of the reference atom (the partial waves with their
//!   occupations, the stored cores);
//! * the matching kinetic-energy densities: the valence `tau` of the partial waves and their
//!   occupations and the all-electron core's `tau` from its stored orbitals
//!   ([`generate::tau::kinetic_density`], the single source), and the smooth core's `tau` from
//!   the record's `smooth_core_tau` (the von Weizsaecker form for a version 3 record).
//!
//! The linearized operator of a meta-GGA has two parts: the potential `v_xc` (the derivative in the
//! density through the density and its gradient) and the derivative `mu = de/dtau` of the energy in
//! the kinetic-energy density, whose block is `int mu (R_i' R_j' + l (l + 1) R_i R_j / r^2) r^2 / 2 dr`
//! (the matrix element of `tau = 1/2 |grad psi|^2` between two partial waves of the same `l`, `m`).
//! The constant carries the double counting of both, `E_xc - int rho v_xc - int tau mu`, of the
//! all-electron and the smooth valence side, and the smooth core's offset as the library's own
//! functional has it (`data::Species::from_dataset`).
//!
//! A record whose own functional is already the calculation's meta-GGA, and every calculation
//! with a functional that is not a meta-GGA, is left exactly as it is: nothing here runs.
use crate::{
    data::dual_pseudo_wave,
    generate::tau::{kinetic_density, Orbital},
    invalid,
    record::PawDataset,
};
use mandacaru_math::{
    radial::{gradient, integrate},
    spline::Cubic,
    Buffer, Context, Result,
};
use mandacaru_models::spherical::{exchange_correlation, exchange_correlation_meta};
use nalgebra::DMatrix;
use std::{collections::BTreeMap, f64::consts::PI, sync::Arc};

/// The semilocal point function of `functional` that the spheres of `record` are evaluated with
/// when the calculation's functional is a meta-GGA the record was not generated with; `None`
/// where nothing changes (any other functional, an unknown name, a record that already carries
/// this one, or one that was shifted before: [`PawDataset::sphere_functional`]).
pub fn sphere_functional(functional: &str, record: &PawDataset) -> Option<&'static str> {
    let kind = mandacaru_models::functional(functional).ok()?.semilocal;
    (kind.meta() && record.xc != kind.name() && record.sphere_functional.is_none())
        .then(|| kind.name())
}

/// What an r2SCAN calculation changes in the sphere part of one record, relative to the record's
/// own functional.
pub struct SphereShift {
    /// Per angular momentum `l`, the change of the linearized exchange-correlation block
    /// (`refs x refs`, the record's partial-wave basis, the one its `coupling` is in).
    pub blocks: BTreeMap<u32, DMatrix<f64>>,
    /// The change of the one-center constant, Hartree: what `one_center_energy` plus the smooth
    /// core's offset gains.
    pub constant: f64,
}

/// One channel's waves and occupations, in the record's basis.
struct Channel {
    l: usize,
    occupations: Vec<f64>,
    ae: Vec<Vec<f64>>,
    ps: Vec<Vec<f64>>,
}

/// The `(energy, int rho v + int tau mu)` of a density: the exchange-correlation energy and its
/// double-counting term of one side of the sphere.
struct Counting {
    energy: f64,
    potential: f64,
}

impl SphereShift {
    /// The change the spheres of `record` take for the semilocal functional `target` (`"r2scan"`).
    pub fn new(ctx: &Context, record: &PawDataset, target: &str) -> Result<Self> {
        let r = record.r.as_slice();
        let n = r.len();
        let relativistic = record.relativistic_exchange;
        let channels = channels(ctx, record)?;
        let radius = record
            .channels
            .iter()
            .filter(|(l, _)| **l < 8)
            .map(|(_, c)| c.r_cut)
            .fold(record.r_cut_local, f64::max);
        let inside = (r.partition_point(|x| *x < radius) + 1).min(n);

        // The densities of the reference atom, per volume, as `Species::from_dataset` forms them.
        let core = record.core_density.as_slice();
        let mut ae_valence = vec![0.; n];
        let mut ae_total = core.to_vec();
        for channel in &channels {
            for (wave, &occupation) in channel.ae.iter().zip(&channel.occupations) {
                for k in 0..n {
                    let part = occupation * wave[k].powi(2) / (4. * PI);
                    ae_total[k] += part;
                    ae_valence[k] += part;
                }
            }
        }
        let smooth_core: Vec<f64> = if record.nlcc.applied {
            record.smooth_core_density.as_slice().to_vec()
        } else {
            vec![0.; n]
        };
        let ps_valence = record.valence_density.as_slice();
        let ps_total: Vec<f64> = ps_valence
            .iter()
            .zip(&smooth_core)
            .map(|(a, b)| a + b)
            .collect();

        // The kinetic-energy densities that go with them.
        let orbitals = |waves: fn(&Channel) -> &Vec<Vec<f64>>| -> Vec<Orbital<'_>> {
            channels
                .iter()
                .flat_map(|c| {
                    waves(c)
                        .iter()
                        .zip(&c.occupations)
                        .map(|(radial, &electrons)| Orbital {
                            l: c.l,
                            electrons,
                            radial,
                        })
                })
                .collect()
        };
        let tau_ae_valence = kinetic_density(r, &orbitals(|c| &c.ae))?;
        let tau_ps_valence = kinetic_density(r, &orbitals(|c| &c.ps))?;
        let tau_core = core_tau(ctx, record)?;
        let tau_smooth_core = smooth_core_tau(ctx, record, &smooth_core)?;
        let sum =
            |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
        let tau_ae_total = sum(&tau_ae_valence, &tau_core);
        let tau_ps_total = sum(&tau_ps_valence, &tau_smooth_core);

        let weight = |f: &dyn Fn(usize) -> f64| -> Result<f64> {
            integrate(r, &(0..n).map(f).collect::<Vec<_>>())
        };
        let shell = |k: usize| 4. * PI * r[k] * r[k];

        // The record's own functional at the same densities.
        let own = |rho: &[f64]| exchange_correlation(ctx, r, rho, &record.xc, relativistic);
        let own_ae = own(&ae_total)?;
        let own_ps = own(&ps_total)?;
        let own_ae_valence = own(&ae_valence)?;
        let own_ps_valence = own(ps_valence)?;
        // The meta-GGA at the pair (density, kinetic-energy density).
        let meta = |rho: &[f64], tau: &[f64]| {
            exchange_correlation_meta(ctx, r, rho, tau, target, relativistic)
        };
        let new_ae = meta(&ae_total, &tau_ae_total)?;
        let new_ps = meta(&ps_total, &tau_ps_total)?;
        let new_ae_valence = meta(&ae_valence, &tau_ae_valence)?;
        let new_ps_valence = meta(ps_valence, &tau_ps_valence)?;

        // The blocks.
        let mut blocks = BTreeMap::new();
        for channel in &channels {
            let refs = channel.ae.len();
            let centrifugal = (channel.l * (channel.l + 1)) as f64;
            let slopes = |waves: &[Vec<f64>]| -> Result<Vec<Vec<f64>>> {
                waves.iter().map(|w| gradient(r, w)).collect()
            };
            let (ae_slope, ps_slope) = (slopes(&channel.ae)?, slopes(&channel.ps)?);
            let mut block = DMatrix::zeros(refs, refs);
            for i in 0..refs {
                for j in 0..refs {
                    let mut change = Vec::with_capacity(inside);
                    for k in 0..inside {
                        let (ae, ps) = (
                            channel.ae[i][k] * channel.ae[j][k],
                            channel.ps[i][k] * channel.ps[j][k],
                        );
                        let r2 = r[k] * r[k];
                        let density = new_ae.xc.potential.as_slice()[k] * ae
                            - new_ps.xc.potential.as_slice()[k] * ps
                            - (own_ae.potential.as_slice()[k] * ae
                                - own_ps.potential.as_slice()[k] * ps);
                        let kinetic = 0.5
                            * (new_ae.tau_derivative.as_slice()[k]
                                * (ae_slope[i][k] * ae_slope[j][k] + centrifugal * ae / r2)
                                - new_ps.tau_derivative.as_slice()[k]
                                    * (ps_slope[i][k] * ps_slope[j][k] + centrifugal * ps / r2));
                        change.push((density + kinetic) * r2);
                    }
                    block[(i, j)] = integrate(&r[..inside], &change)?;
                }
            }
            blocks.insert(channel.l as u32, block);
        }

        // The constant: the double counting of both sides, then the smooth core's offset.
        let potential_own = |rho: &[f64], v: &[f64]| weight(&|k| shell(k) * rho[k] * v[k]);
        let counting_own =
            |rho: &[f64], field: &mandacaru_models::spherical::RadialXc| -> Result<Counting> {
                Ok(Counting {
                    energy: field.energy,
                    potential: potential_own(rho, field.potential.as_slice())?,
                })
            };
        let counting_new = |rho: &[f64],
                            tau: &[f64],
                            field: &mandacaru_models::spherical::RadialMetaXc|
         -> Result<Counting> {
            Ok(Counting {
                energy: field.xc.energy,
                potential: potential_own(rho, field.xc.potential.as_slice())?
                    + weight(&|k| shell(k) * tau[k] * field.tau_derivative.as_slice()[k])?,
            })
        };
        let side =
            |ae: &Counting, ps: &Counting| (ae.energy - ae.potential) - (ps.energy - ps.potential);
        let old_valence = side(
            &counting_own(&ae_valence, &own_ae_valence)?,
            &counting_own(ps_valence, &own_ps_valence)?,
        );
        let new_valence = side(
            &counting_new(&ae_valence, &tau_ae_valence, &new_ae_valence)?,
            &counting_new(ps_valence, &tau_ps_valence, &new_ps_valence)?,
        );
        // The smooth core's offset: the valence-only smooth side against the smooth side with its
        // core, each with the double counting of the valence density alone.
        let valence_term = |energy: f64, rho_potential: f64| energy - rho_potential;
        let old_offset = valence_term(
            own_ps_valence.energy,
            potential_own(ps_valence, own_ps_valence.potential.as_slice())?,
        ) - valence_term(
            own_ps.energy,
            potential_own(ps_valence, own_ps.potential.as_slice())?,
        );
        let new_offset = valence_term(
            new_ps_valence.xc.energy,
            potential_own(ps_valence, new_ps_valence.xc.potential.as_slice())?
                + weight(&|k| {
                    shell(k) * tau_ps_valence[k] * new_ps_valence.tau_derivative.as_slice()[k]
                })?,
        ) - valence_term(
            new_ps.xc.energy,
            potential_own(ps_valence, new_ps.xc.potential.as_slice())?
                + weight(&|k| shell(k) * tau_ps_valence[k] * new_ps.tau_derivative.as_slice()[k])?,
        );
        Ok(Self {
            blocks,
            constant: (new_valence - old_valence) + (new_offset - old_offset),
        })
    }
}

/// The partial waves of every channel with `l < 8` of `record`, in its basis, and their occupations.
fn channels(ctx: &Context, record: &PawDataset) -> Result<Vec<Channel>> {
    let r = record.r.as_slice();
    let mut out = Vec::new();
    for (&l, channel) in &record.channels {
        if l >= 8 {
            continue;
        }
        let occupations = channel.occupations.data().to_vec();
        let refs = occupations.len();
        if refs == 0 || channel.ae_waves.len() != refs {
            return Err(invalid("a PAW channel needs reference waves"));
        }
        let ae: Vec<Vec<f64>> = channel
            .ae_waves
            .iter()
            .map(|w| w.as_slice().to_vec())
            .collect();
        let mut ps = Vec::with_capacity(refs);
        for i in 0..refs {
            ps.push(dual_pseudo_wave(
                ctx,
                l as usize,
                r,
                channel.r_cut,
                &ae[i],
                channel.wavevectors[i].data(),
                channel.wave_coefficients[i].data(),
            )?);
        }
        out.push(Channel {
            l: l as usize,
            occupations,
            ae,
            ps,
        });
    }
    Ok(out)
}

/// The kinetic-energy density of the all-electron core: its stored orbitals (`u = r R`), or the
/// von Weizsaecker form of its density for a record that carries no core states.
fn core_tau(ctx: &Context, record: &PawDataset) -> Result<Vec<f64>> {
    let r = record.r.as_slice();
    match &record.core_states {
        Some(states) => {
            let radial: Vec<Vec<f64>> = states
                .iter()
                .map(|s| {
                    s.orbital
                        .as_slice()
                        .iter()
                        .zip(r)
                        .map(|(u, r)| u / r)
                        .collect()
                })
                .collect();
            let orbitals: Vec<Orbital<'_>> = states
                .iter()
                .zip(&radial)
                .map(|(s, radial)| Orbital {
                    l: s.l as usize,
                    electrons: s.occupation,
                    radial,
                })
                .collect();
            kinetic_density(r, &orbitals)
        }
        None => {
            let density = Cubic::new(
                ctx,
                ctx.copy_slice(r)?,
                ctx.copy_slice(record.core_density.as_slice())?,
            )?;
            Ok(crate::fields::core_kinetic(ctx, &density)?
                .values
                .as_slice()
                .to_vec())
        }
    }
}

/// The kinetic-energy density of the smooth core the grid part sees: the record's table, or the
/// von Weizsaecker form of the smooth core (a version 3 record).
fn smooth_core_tau(ctx: &Context, record: &PawDataset, smooth_core: &[f64]) -> Result<Vec<f64>> {
    let r = record.r.as_slice();
    if !record.nlcc.applied {
        return Ok(vec![0.; r.len()]);
    }
    match &record.smooth_core_tau {
        Some(stored) => Ok(stored.as_slice().to_vec()),
        None => {
            let density = Cubic::new(ctx, ctx.copy_slice(r)?, ctx.copy_slice(smooth_core)?)?;
            Ok(crate::fields::core_kinetic(ctx, &density)?
                .values
                .as_slice()
                .to_vec())
        }
    }
}

impl PawDataset {
    /// A copy of the record with its sphere terms changed by `shift`: the coupling of every
    /// channel gains the shift's block and `one_center_energy` its constant. The record is
    /// rebuilt through its own file layout, so every other field is carried exactly.
    pub fn with_sphere_shift(
        &self,
        ctx: &Context,
        shift: &SphereShift,
        target: &'static str,
    ) -> Result<PawDataset> {
        let parts = self.parts(ctx)?;
        let tables = parts
            .tables
            .iter()
            .map(|(name, values)| Ok((name.clone(), ctx.copy_slice(values)?)))
            .collect::<Result<Vec<(String, Buffer<f64>)>>>()?;
        let mut copy = PawDataset::from_parts(ctx, &parts.text, tables)?;
        copy.one_center_energy += shift.constant;
        copy.sphere_functional = Some(target);
        for (l, block) in &shift.blocks {
            let channel = copy
                .channels
                .get_mut(l)
                .ok_or_else(|| invalid("the sphere shift names a channel the record lacks"))?;
            let refs = block.nrows();
            let data = channel.coupling.data.as_mut_slice();
            if data.len() != refs * refs {
                return Err(invalid("a sphere shift and a coupling disagree in size"));
            }
            for i in 0..refs {
                for j in 0..refs {
                    data[i * refs + j] += block[(i, j)];
                }
            }
        }
        Ok(copy)
    }
}

/// The records a calculation with `functional` reads: each one as it is, or, for a meta-GGA the
/// record was not generated with, with the sphere terms of that functional
/// ([`SphereShift`]). A record that changes is a new `Arc`; the others are shared.
pub fn spheres_for(
    ctx: &Context,
    records: Vec<Arc<PawDataset>>,
    functional: &str,
) -> Result<Vec<Arc<PawDataset>>> {
    records
        .into_iter()
        .map(|record| match sphere_functional(functional, &record) {
            None => Ok(record),
            Some(target) => {
                let shift = SphereShift::new(ctx, &record, target)?;
                record.with_sphere_shift(ctx, &shift, target).map(Arc::new)
            }
        })
        .collect()
}
