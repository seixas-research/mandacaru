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
    data::dual_pseudo_wave_in,
    generate::tau::{kinetic_density_in, Orbital},
    invalid,
    record::PawDataset,
};
use mandacaru_math::{
    radial::{gradient_in, integrate_in},
    spline::Cubic,
    storage::Precision,
    Buffer, Context, Real, Result,
};
use mandacaru_models::spherical::{exchange_correlation_in, exchange_correlation_meta_in};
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
struct Channel<R> {
    l: usize,
    occupations: Vec<f64>,
    ae: Vec<Vec<R>>,
    ps: Vec<Vec<R>>,
}

/// The `(energy, int rho v + int tau mu)` of a density: the exchange-correlation energy and its
/// double-counting term of one side of the sphere.
struct Counting<R> {
    energy: R,
    potential: R,
}

/// The record's float64 numbers, each rounded once to `R`.
fn narrow<R: Real>(values: &[f64]) -> Vec<R> {
    values.iter().map(|v| R::constant(*v)).collect()
}

/// One number rounded to `R` (the functionals' scalar trait names a `constant` of its own).
fn lit<R: Real>(value: f64) -> R {
    R::constant(value)
}

impl SphereShift {
    /// The change the spheres of `record` take for the semilocal functional `target` (`"r2scan"`).
    pub fn new(ctx: &Context, record: &PawDataset, target: &str) -> Result<Self> {
        Self::new_in::<f64>(ctx, record, target)
    }

    /// [`SphereShift::new`] with the densities, the functionals and every integral formed in the
    /// scalar `R` from the record's numbers, each rounded once; the change is stored widened. At
    /// `f64` it is `new`.
    pub fn new_in<R: Real + mandacaru_models::xc::Scalar>(
        ctx: &Context,
        record: &PawDataset,
        target: &str,
    ) -> Result<Self> {
        let nodes: Vec<R> = narrow(record.r.as_slice());
        let r = nodes.as_slice();
        let n = r.len();
        let relativistic = record.relativistic_exchange;
        let channels = channels::<R>(ctx, record)?;
        let (four_pi, half) = (lit::<R>(4.) * lit::<R>(PI), lit::<R>(0.5));
        let radius = record
            .channels
            .iter()
            .filter(|(l, _)| **l < 8)
            .map(|(_, c)| c.r_cut)
            .fold(record.r_cut_local, f64::max);
        let radius = lit::<R>(radius);
        let inside = (r.partition_point(|x| *x < radius) + 1).min(n);

        // The densities of the reference atom, per volume, as `Species::from_dataset` forms them.
        let mut ae_valence = vec![R::ZERO; n];
        let mut ae_total: Vec<R> = narrow(record.core_density.as_slice());
        for channel in &channels {
            for (wave, &occupation) in channel.ae.iter().zip(&channel.occupations) {
                let occupation = lit::<R>(occupation);
                for k in 0..n {
                    let part = occupation * wave[k].powi(2) / four_pi;
                    ae_total[k] += part;
                    ae_valence[k] += part;
                }
            }
        }
        let smooth_core: Vec<R> = if record.nlcc.applied {
            narrow(record.smooth_core_density.as_slice())
        } else {
            vec![R::ZERO; n]
        };
        let valence: Vec<R> = narrow(record.valence_density.as_slice());
        let ps_valence = valence.as_slice();
        let ps_total: Vec<R> = ps_valence
            .iter()
            .zip(&smooth_core)
            .map(|(&a, &b)| a + b)
            .collect();

        // The kinetic-energy densities that go with them.
        let orbitals = |waves: fn(&Channel<R>) -> &Vec<Vec<R>>| -> Vec<Orbital<'_, R>> {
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
        let tau_ae_valence = kinetic_density_in(r, &orbitals(|c| &c.ae))?;
        let tau_ps_valence = kinetic_density_in(r, &orbitals(|c| &c.ps))?;
        let tau_core = core_tau::<R>(ctx, record)?;
        let tau_smooth_core = smooth_core_tau::<R>(ctx, record)?;
        let sum = |a: &[R], b: &[R]| -> Vec<R> { a.iter().zip(b).map(|(&a, &b)| a + b).collect() };
        let tau_ae_total = sum(&tau_ae_valence, &tau_core);
        let tau_ps_total = sum(&tau_ps_valence, &tau_smooth_core);

        let weight = |f: &dyn Fn(usize) -> R| -> Result<R> {
            integrate_in(r, &(0..n).map(f).collect::<Vec<_>>())
        };
        let shell = |k: usize| four_pi * r[k] * r[k];

        // The record's own functional at the same densities.
        let own = |rho: &[R]| exchange_correlation_in(ctx, r, rho, &record.xc, relativistic);
        let own_ae = own(&ae_total)?;
        let own_ps = own(&ps_total)?;
        let own_ae_valence = own(&ae_valence)?;
        let own_ps_valence = own(ps_valence)?;
        // The meta-GGA at the pair (density, kinetic-energy density).
        let meta = |rho: &[R], tau: &[R]| {
            exchange_correlation_meta_in(ctx, r, rho, tau, target, relativistic)
        };
        let new_ae = meta(&ae_total, &tau_ae_total)?;
        let new_ps = meta(&ps_total, &tau_ps_total)?;
        let new_ae_valence = meta(&ae_valence, &tau_ae_valence)?;
        let new_ps_valence = meta(ps_valence, &tau_ps_valence)?;

        // The blocks.
        let mut blocks = BTreeMap::new();
        for channel in &channels {
            let refs = channel.ae.len();
            let centrifugal = lit::<R>((channel.l * (channel.l + 1)) as f64);
            let slopes = |waves: &[Vec<R>]| -> Result<Vec<Vec<R>>> {
                waves.iter().map(|w| gradient_in(r, w)).collect()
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
                        let kinetic = half
                            * (new_ae.tau_derivative.as_slice()[k]
                                * (ae_slope[i][k] * ae_slope[j][k] + centrifugal * ae / r2)
                                - new_ps.tau_derivative.as_slice()[k]
                                    * (ps_slope[i][k] * ps_slope[j][k] + centrifugal * ps / r2));
                        change.push((density + kinetic) * r2);
                    }
                    block[(i, j)] = integrate_in(&r[..inside], &change)?.report();
                }
            }
            blocks.insert(channel.l as u32, block);
        }

        // The constant: the double counting of both sides, then the smooth core's offset.
        let potential_own = |rho: &[R], v: &[R]| weight(&|k| shell(k) * rho[k] * v[k]);
        let counting_own =
            |rho: &[R], field: &mandacaru_models::spherical::RadialXc<R>| -> Result<Counting<R>> {
                Ok(Counting {
                    energy: field.energy,
                    potential: potential_own(rho, field.potential.as_slice())?,
                })
            };
        let counting_new = |rho: &[R],
                            tau: &[R],
                            field: &mandacaru_models::spherical::RadialMetaXc<R>|
         -> Result<Counting<R>> {
            Ok(Counting {
                energy: field.xc.energy,
                potential: potential_own(rho, field.xc.potential.as_slice())?
                    + weight(&|k| shell(k) * tau[k] * field.tau_derivative.as_slice()[k])?,
            })
        };
        let side = |ae: &Counting<R>, ps: &Counting<R>| {
            (ae.energy - ae.potential) - (ps.energy - ps.potential)
        };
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
        let valence_term = |energy: R, rho_potential: R| energy - rho_potential;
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
            constant: ((new_valence - old_valence) + (new_offset - old_offset)).report(),
        })
    }
}

/// The partial waves of every channel with `l < 8` of `record`, in its basis, and their occupations.
fn channels<R: Real>(ctx: &Context, record: &PawDataset) -> Result<Vec<Channel<R>>> {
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
        // At float32 the record's stored smooth waves, as `Species::from_dataset_in` reads them
        // (the Bessel sum's cancelling coefficients lose digits there).
        let stored = R::PRECISION == Precision::Float32
            && channel.pseudo_waves.len() == refs
            && channel
                .pseudo_waves
                .iter()
                .all(|w| w.as_slice().len() == r.len());
        let mut ps = Vec::with_capacity(refs);
        for i in 0..refs {
            ps.push(if stored {
                narrow(channel.pseudo_waves[i].as_slice())
            } else {
                narrow(&dual_pseudo_wave_in::<R>(
                    ctx,
                    l as usize,
                    r,
                    channel.r_cut,
                    channel.ae_waves[i].as_slice(),
                    channel.wavevectors[i].data(),
                    channel.wave_coefficients[i].data(),
                )?)
            });
        }
        out.push(Channel {
            l: l as usize,
            occupations,
            ae: channel
                .ae_waves
                .iter()
                .map(|w| narrow(w.as_slice()))
                .collect(),
            ps,
        });
    }
    Ok(out)
}

/// The kinetic-energy density of the all-electron core: its stored orbitals (`u = r R`), or the
/// von Weizsaecker form of its density for a record that carries no core states.
fn core_tau<R: Real>(ctx: &Context, record: &PawDataset) -> Result<Vec<R>> {
    let r = record.r.as_slice();
    match &record.core_states {
        Some(states) => {
            let nodes: Vec<R> = narrow(r);
            let radial: Vec<Vec<R>> = states
                .iter()
                .map(|s| {
                    s.orbital
                        .as_slice()
                        .iter()
                        .zip(&nodes)
                        .map(|(&u, &r)| R::constant(u) / r)
                        .collect()
                })
                .collect();
            let orbitals: Vec<Orbital<'_, R>> = states
                .iter()
                .zip(&radial)
                .map(|(s, radial)| Orbital {
                    l: s.l as usize,
                    electrons: s.occupation,
                    radial,
                })
                .collect();
            kinetic_density_in(&nodes, &orbitals)
        }
        None => {
            let density = Cubic::new_in::<R>(
                ctx,
                ctx.copy_slice(r)?,
                ctx.copy_slice(record.core_density.as_slice())?,
            )?;
            Ok(narrow(
                crate::fields::core_kinetic_in::<R>(ctx, &density)?
                    .values
                    .as_slice(),
            ))
        }
    }
}

/// The kinetic-energy density of the smooth core the grid part sees: the record's table, or the
/// von Weizsaecker form of the smooth core (a version 3 record).
fn smooth_core_tau<R: Real>(ctx: &Context, record: &PawDataset) -> Result<Vec<R>> {
    let r = record.r.as_slice();
    if !record.nlcc.applied {
        return Ok(vec![R::ZERO; r.len()]);
    }
    match &record.smooth_core_tau {
        Some(stored) => Ok(narrow(stored.as_slice())),
        None => {
            let density = Cubic::new_in::<R>(
                ctx,
                ctx.copy_slice(r)?,
                ctx.copy_slice(record.smooth_core_density.as_slice())?,
            )?;
            Ok(narrow(
                crate::fields::core_kinetic_in::<R>(ctx, &density)?
                    .values
                    .as_slice(),
            ))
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
        self.with_sphere_shift_in::<f64>(ctx, shift, target)
    }

    /// [`PawDataset::with_sphere_shift`] with the sums formed in the scalar `R` of the
    /// calculation (the record's number and the shift each rounded once).
    pub fn with_sphere_shift_in<R: Real>(
        &self,
        ctx: &Context,
        shift: &SphereShift,
        target: &'static str,
    ) -> Result<PawDataset> {
        let add = |a: f64, b: f64| (R::constant(a) + R::constant(b)).report();
        let parts = self.parts(ctx)?;
        let tables = parts
            .tables
            .iter()
            .map(|(name, values)| Ok((name.clone(), ctx.copy_slice(values)?)))
            .collect::<Result<Vec<(String, Buffer<f64>)>>>()?;
        let mut copy = PawDataset::from_parts(ctx, &parts.text, tables)?;
        copy.one_center_energy = add(copy.one_center_energy, shift.constant);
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
                    data[i * refs + j] = add(data[i * refs + j], block[(i, j)]);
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
    spheres_for_in::<f64>(ctx, records, functional)
}

/// [`spheres_for`] with each shift formed in the scalar `R` of the calculation.
pub fn spheres_for_in<R: Real + mandacaru_models::xc::Scalar>(
    ctx: &Context,
    records: Vec<Arc<PawDataset>>,
    functional: &str,
) -> Result<Vec<Arc<PawDataset>>> {
    records
        .into_iter()
        .map(|record| match sphere_functional(functional, &record) {
            None => Ok(record),
            Some(target) => {
                let shift = SphereShift::new_in::<R>(ctx, &record, target)?;
                record
                    .with_sphere_shift_in::<R>(ctx, &shift, target)
                    .map(Arc::new)
            }
        })
        .collect()
}
