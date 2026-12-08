//! The Fock matrix of a molecular reference as a function of complex densities, for the
//! propagator of `math::propagator`.
//!
//! It is the builder the SCF and the linear response use, so the propagated matrix is the first
//! derivative of the same energy whose second derivative the linear response assembles: Kohn-Sham through
//! `dft::fock_and_energy` (the grid terms read `Re D`, exact in the real basis; the PAW one-center
//! terms are linearized at the reference atom and live in the constant core matrix, so nothing in
//! the spheres is recomputed), Hartree-Fock as `h + J[D] - K[D]` with the SCF's pair factors and
//! the whole complex `D` in the exchange. The Poisson solver, the screening of a hybrid, the
//! orbital gradients of a meta-GGA and the grid scratch are built once. A meta-GGA sees the
//! gauge-invariant kinetic density `tau~ = tau - |j|^2 / (2 n)` of the complex orbitals
//! (`dft::evaluate_with`).
//!
//! A uniform vector potential `A` along `e` (the velocity gauge) adds `A e.P + (A^2 / 2) 1` to
//! every channel, `P = -i <a|grad|b>` the Hermitian momentum matrix (the momentum operator with its
//! one-center part), and the matching terms to the energy; a meta-GGA's `tau~` reads the kinetic
//! `tau` and current in it (`dft::fock_and_energy`), so with a partial core it keeps the core's
//! share as the length kick's does, and the energy's slope in `A` gains the exchange-correlation
//! current `dE_xc / dA` ([`MolecularMap::xc_current`]).
use crate::{dft, integrals::Eri, spinor_dft, MolecularIntegrals};
use mandacaru_math::fft::Poisson;
use mandacaru_math::{propagator::Evaluation, propagator::FockMap};
use mandacaru_math::{Buffer, Result, C64};
use nalgebra::DMatrix;
use std::sync::Arc;

type Matrix = DMatrix<C64>;

// Built once per run and matched in place; boxing the large variant buys nothing.
#[allow(clippy::large_enum_variant)]
enum Theory {
    KohnSham {
        name: String,
        core: Matrix,
        poisson: Poisson,
        screening: Option<dft::Screening>,
        scratch: (Buffer<C64>, Buffer<C64>),
        /// The orbital gradients of a meta-GGA (its kinetic density and current), built once.
        gradients: Option<mandacaru_math::storage::RealSamples>,
    },
    SpinorKohnSham {
        name: String,
        spin_orbit: Option<Matrix>,
        shared: spinor_dft::Shared,
    },
    HartreeFock {
        core: Matrix,
        eri: Arc<Eri>,
    },
    SpinorHartreeFock {
        core: Matrix,
        eri: Arc<Eri>,
    },
}

/// `kernel="hartree"` state when freezing ground-state XC, kinetic (`tau~`), and +U terms at
/// `t = 0`: only the Hartree potential `Delta J[rho(t) - rho(0)]` updates each step.
struct FrozenHartree {
    reference_densities: Vec<Matrix>,
    reference_focks: Vec<Matrix>,
    reference_energy: f64,
    reference_rho: Buffer<f64>,
    poisson: Poisson,
    scratch: (Buffer<C64>, Buffer<C64>),
}

/// The Fock map of a reference (`functional` `None` is Hartree-Fock), with an optional constant
/// vector potential `strength` along the unit `direction` and its momentum matrix `momentum`
/// (already `e . P`).
pub(super) struct MolecularMap<'a> {
    integrals: &'a MolecularIntegrals,
    theory: Theory,
    field: Option<(Matrix, f64)>,
    /// The vector potential `A e` (Bohr^-1) a meta-GGA's kinetic fields carry.
    potential: Option<[f64; 3]>,
    /// Evaluations so far (the record of the run).
    pub(super) evaluations: usize,
    /// `dE_xc / dA` at fixed `D` per spin (`[spin][axis]`) of the last [`MolecularMap::bare`]
    /// build: a meta-GGA with a partial core; zero otherwise.
    pub(super) xc_current: [[f64; 3]; 2],
    /// `kernel="independent"`: the reference's matrices, frozen.
    frozen: Option<Vec<Matrix>>,
    /// `kernel="hartree"`: the exchange-correlation term at its expansion about the reference.
    frozen_xc: Option<dft::FrozenXc>,
    /// `kernel="hartree"` for +U, meta-GGA, and spinor references: freezes all non-Hartree terms at
    /// `t = 0` and updates only `Delta J[rho(t) - rho(0)]`.
    frozen_hartree: Option<FrozenHartree>,
}

impl<'a> MolecularMap<'a> {
    pub(super) fn new_spinor(integrals: &'a MolecularIntegrals, name: &str) -> Result<Self> {
        let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
        let shared = spinor_dft::Shared::new(integrals, name)?;
        Ok(Self {
            integrals,
            theory: Theory::SpinorKohnSham {
                name: name.to_string(),
                spin_orbit,
                shared,
            },
            field: None,
            potential: None,
            evaluations: 0,
            xc_current: [[0.; 3]; 2],
            frozen: None,
            frozen_xc: None,
            frozen_hartree: None,
        })
    }

    pub(super) fn new_spinor_hf(integrals: &'a MolecularIntegrals) -> Result<Self> {
        integrals.require_hartree_fock_core()?;
        let core = integrals.core_operator(mandacaru_models::spin::SpinRep::Spinor)?;
        let eri = integrals.eri()?;
        Ok(Self {
            integrals,
            theory: Theory::SpinorHartreeFock { core, eri },
            field: None,
            potential: None,
            evaluations: 0,
            xc_current: [[0.; 3]; 2],
            frozen: None,
            frozen_xc: None,
            frozen_hartree: None,
        })
    }

    pub(super) fn new(integrals: &'a MolecularIntegrals, functional: Option<&str>) -> Result<Self> {
        let m = integrals.m();
        let theory = match functional {
            Some(name) => {
                let n = integrals.grid.index.points();
                let ctx = &integrals.context;
                Theory::KohnSham {
                    name: name.to_string(),
                    core: integrals.kohn_sham_core(),
                    poisson: Poisson::isolated(ctx, &integrals.grid)?,
                    screening: integrals.screening(name)?,
                    scratch: (ctx.allocate::<C64>(n)?, ctx.allocate::<C64>(n)?),
                    gradients: if mandacaru_models::functional(name)?.requires_tau {
                        Some(dft::orbital_gradients(integrals)?)
                    } else {
                        None
                    },
                }
            }
            None => {
                // Real-time TDHF is a Hartree-Fock entry point: the shared guard owns the
                // frozen-core exchange refusal.
                integrals.require_hartree_fock_core()?;
                Theory::HartreeFock {
                    core: DMatrix::from_fn(m, m, |a, b| {
                        C64::new(integrals.one.as_slice()[a * m + b], 0.)
                    }),
                    eri: integrals.eri()?,
                }
            }
        };
        Ok(Self {
            integrals,
            theory,
            field: None,
            potential: None,
            evaluations: 0,
            xc_current: [[0.; 3]; 2],
            frozen: None,
            frozen_xc: None,
            frozen_hartree: None,
        })
    }

    /// Switches on the constant vector potential `strength` along the unit `direction`, whose
    /// momentum matrix is `momentum` (`e . P`).
    pub(super) fn set_field(&mut self, momentum: Matrix, strength: f64, direction: [f64; 3]) {
        self.field = Some((momentum, strength));
        self.potential = Some(direction.map(|e| strength * e));
    }
    /// The vector potential alone, without its one-body terms (the oracle of [`super::fock_matrices`]).
    pub(super) fn set_potential(&mut self, potential: Option<[f64; 3]>) {
        self.potential = potential;
    }

    /// Masks the builder's terms by `kernel` at the reference `densities`, whose adiabatic
    /// matrices are `focks`: `Independent` freezes them all, `Hartree` the exchange-correlation
    /// term (its potential at the reference, its energy to first order about it), `Adiabatic`
    /// nothing. The Hartree kernel of a density-only functional freezes the exchange-correlation
    /// potential; a meta-GGA's `tau~` (with its current), a spinor reference and a `+U` shell
    /// freeze every term but the Hartree potential at the reference; a hybrid's exact exchange
    /// and Hartree-Fock are refused by name.
    pub(super) fn freeze(
        &mut self,
        kernel: mandacaru_models::realtime::Kernel,
        densities: &[Matrix],
        focks: &[Matrix],
        energy: f64,
    ) -> Result<()> {
        use mandacaru_models::realtime::Kernel;
        let unsupported = |what: &str| {
            Err(mandacaru_math::Error::Unsupported(format!(
                "kernel='hartree' freezes a density-only exchange-correlation potential; {what}: \
                 run kernel='adiabatic' or 'independent'"
            )))
        };
        let has_hubbard = self
            .integrals
            .corrections
            .as_ref()
            .is_some_and(|c| c.hubbard.is_some());
        let frozen_hartree =
            |integrals: &MolecularIntegrals, spinor: bool| -> Result<FrozenHartree> {
                let ctx = &integrals.context;
                let n = integrals.grid.index.points();
                Ok(FrozenHartree {
                    reference_densities: densities.to_vec(),
                    reference_focks: focks.to_vec(),
                    reference_energy: energy,
                    reference_rho: charge_density(integrals, densities, spinor)?,
                    poisson: Poisson::isolated(ctx, &integrals.grid)?,
                    scratch: (ctx.allocate::<C64>(n)?, ctx.allocate::<C64>(n)?),
                })
            };
        match kernel {
            Kernel::Adiabatic => {}
            Kernel::Independent => self.frozen = Some(focks.to_vec()),
            Kernel::Hartree => match &self.theory {
                Theory::KohnSham {
                    name,
                    screening: None,
                    gradients: None,
                    ..
                } if !has_hubbard => {
                    self.frozen_xc = Some(dft::FrozenXc::new(self.integrals, densities, name)?);
                }
                Theory::KohnSham {
                    screening: None, ..
                } => {
                    self.frozen_hartree = Some(frozen_hartree(self.integrals, false)?);
                }
                Theory::KohnSham { .. } => {
                    return unsupported("a hybrid's exact exchange is not frozen")
                }
                Theory::SpinorKohnSham { name, .. } => {
                    if mandacaru_models::functional(name)?
                        .screened_exchange
                        .is_some()
                    {
                        return unsupported("a hybrid's exact exchange is not frozen");
                    }
                    self.frozen_hartree = Some(frozen_hartree(self.integrals, true)?);
                }
                Theory::HartreeFock { .. } | Theory::SpinorHartreeFock { .. } => {
                    return unsupported("a Hartree-Fock reference has none")
                }
            },
        }
        Ok(())
    }

    /// The matrices and the energy without the field's one-body terms, at `densities` (one
    /// per-spin matrix of a restricted state, or both spin matrices); a meta-GGA's kinetic fields
    /// carry the field.
    pub(super) fn bare(&mut self, densities: &[Matrix]) -> Result<(Vec<Matrix>, f64)> {
        self.evaluations += 1;
        let integrals = self.integrals;
        let m = integrals.m();
        let field = self.potential;
        if let Some(frozen) = &self.frozen {
            // Independent particles: `E = g sum_s tr(D_s H_s)`, `g` 2 for one restricted channel.
            let spinor = matches!(
                self.theory,
                Theory::SpinorKohnSham { .. } | Theory::SpinorHartreeFock { .. }
            );
            let g = if spinor || densities.len() > 1 {
                1.
            } else {
                2.
            };
            let energy = g * densities
                .iter()
                .zip(frozen)
                .map(|(d, h)| (d * h).trace().re)
                .sum::<f64>();
            self.xc_current = [[0.; 3]; 2];
            return Ok((frozen.clone(), energy));
        }
        if let Some(frozen) = &mut self.frozen_hartree {
            let spinor = matches!(self.theory, Theory::SpinorKohnSham { .. });
            let rho_now = charge_density(integrals, densities, spinor)?;
            let n = integrals.grid.index.points();
            let (source, solved) = (&mut frozen.scratch.0, &mut frozen.scratch.1);
            for k in 0..n {
                source.as_mut_slice()[k] = C64::new(
                    rho_now.as_slice()[k] - frozen.reference_rho.as_slice()[k],
                    0.,
                );
            }
            frozen
                .poisson
                .solve_into(source.as_slice(), solved.as_mut_slice())?;
            let hartree: Vec<f64> = solved.as_slice().iter().map(|z| z.re).collect();
            let mut delta_j =
                spinor_dft::local_matrix(integrals, &hartree)?.map(|x| C64::new(x, 0.));
            let delta_charge = if spinor {
                let d = &densities[0] - &frozen.reference_densities[0];
                mandacaru_models::noncollinear::component(&d, m, 0).map(|z| z.re)
            } else if densities.len() == 1 {
                (&densities[0] - &frozen.reference_densities[0]).map(|z| 2. * z.re)
            } else {
                (&densities[0] - &frozen.reference_densities[0] + &densities[1]
                    - &frozen.reference_densities[1])
                    .map(|z| z.re)
            };
            if let Some(paw) = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref()) {
                for (weight, factor) in paw.pairs.iter() {
                    let moment = factor.trace_with(&delta_charge);
                    factor.add_scaled(&mut delta_j, C64::new(weight * moment, 0.));
                }
            }
            let focks = if spinor {
                let mut f = frozen.reference_focks[0].clone();
                mandacaru_models::noncollinear::assemble_into(&mut f, &[delta_j.clone()], m);
                vec![f]
            } else {
                frozen
                    .reference_focks
                    .iter()
                    .map(|f| f + &delta_j)
                    .collect()
            };
            let g = if spinor || densities.len() > 1 {
                1.
            } else {
                2.
            };
            let first_order = g * densities
                .iter()
                .zip(&frozen.reference_focks)
                .zip(&frozen.reference_densities)
                .map(|((d, f), d0)| ((d - d0) * f).trace().re)
                .sum::<f64>();
            let second_order = 0.5 * (&delta_charge * delta_j.map(|z| z.re)).trace();
            let energy = frozen.reference_energy + first_order + second_order;
            self.xc_current = [[0.; 3]; 2];
            return Ok((focks, energy));
        }
        let frozen_xc = self.frozen_xc.as_ref();
        match &mut self.theory {
            Theory::KohnSham {
                name,
                core,
                poisson,
                screening,
                scratch,
                gradients,
            } => {
                let (focks, energy, current) = dft::fock_and_energy(
                    integrals,
                    core,
                    densities,
                    name,
                    poisson,
                    dft::EvalExtras {
                        orbital_gradients: gradients.as_ref(),
                        screened: screening.as_ref(),
                        field,
                        frozen_xc,
                    },
                    (scratch.0.as_mut_slice(), scratch.1.as_mut_slice()),
                )?;
                self.xc_current = current;
                Ok((focks, energy))
            }
            Theory::SpinorKohnSham {
                name,
                spin_orbit,
                shared,
            } => {
                let eval = spinor_dft::spinor_parts_realtime(
                    integrals,
                    &densities[0],
                    name,
                    spin_orbit.as_ref(),
                    shared,
                    field,
                )?;
                self.xc_current = [eval.xc_current, [0.; 3]];
                Ok((vec![eval.fock], eval.energy))
            }
            Theory::HartreeFock { core, eri } => {
                let parts: Vec<_> = densities
                    .iter()
                    .map(|d| crate::scf::jk(eri, m, d))
                    .collect();
                let focks: Vec<Matrix> = if densities.len() == 1 {
                    let (j, k) = &parts[0];
                    vec![&*core + j * C64::new(2., 0.) - k]
                } else {
                    let total = &parts[0].0 + &parts[1].0;
                    parts.iter().map(|(_, k)| &*core + &total - k).collect()
                };
                // E = (g / 2) sum_s tr[D_s (h + F_s)], g = 2 for one restricted channel.
                let g = if densities.len() == 1 { 2. } else { 1. };
                let energy = 0.5
                    * g
                    * densities
                        .iter()
                        .zip(&focks)
                        .map(|(d, f)| (d * (&*core + f)).trace().re)
                        .sum::<f64>();
                Ok((focks, energy))
            }
            Theory::SpinorHartreeFock { core, eri } => {
                let focks = crate::scf::fock(
                    eri.as_ref(),
                    core,
                    densities,
                    mandacaru_models::spin::SpinRep::Spinor,
                )?;
                let energy = crate::scf::energy(
                    densities,
                    &focks,
                    core,
                    mandacaru_models::spin::SpinRep::Spinor,
                );
                Ok((focks, energy))
            }
        }
    }
}

/// Total valence charge density on the grid (`n` points) for a spinor or collinear density slice.
fn charge_density(
    integrals: &MolecularIntegrals,
    densities: &[Matrix],
    spinor: bool,
) -> Result<Buffer<f64>> {
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let rho = if spinor {
        let d = &densities[0];
        let blocks = [
            d.view((0, 0), (m, m)).into_owned(),
            d.view((m, m), (m, m)).into_owned(),
        ];
        dft::grid_densities(integrals, &blocks)?
    } else {
        dft::grid_densities(integrals, densities)?
    };
    let mut total = integrals.context.allocate::<f64>(n)?;
    for k in 0..n {
        total.as_mut_slice()[k] = rho.as_slice()[k] + rho.as_slice()[n + k];
    }
    Ok(total)
}

impl FockMap for MolecularMap<'_> {
    fn evaluate(&mut self, _time: f64, densities: &[Matrix]) -> Result<Evaluation> {
        let spinor = matches!(
            self.theory,
            Theory::SpinorKohnSham { .. } | Theory::SpinorHartreeFock { .. }
        );
        let (mut matrices, mut energy) = self.bare(densities)?;
        if let Some((momentum, strength)) = &self.field {
            let g = if spinor || densities.len() > 1 {
                1.
            } else {
                2.
            };
            let m = momentum.nrows();
            let shift = Matrix::identity(m, m) * C64::new(0.5 * strength * strength, 0.);
            for (f, d) in matrices.iter_mut().zip(densities) {
                *f += momentum * C64::new(*strength, 0.) + &shift;
                energy += g
                    * (strength * (d * momentum).trace().re
                        + 0.5 * strength * strength * d.trace().re);
            }
        }
        Ok(Evaluation { matrices, energy })
    }
}
