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
//!
//! The matrices, the densities and the energy are `R`, the arithmetic of the run. The PAW pair
//! factors of the frozen-Hartree term are tables of the dataset (`PairFactor`): every contraction
//! with the density change runs at `R`, the tables rounded once into it.
use super::ordered_sum;
use crate::real::MolecularReal;
use crate::{dft, integrals::Eri, spinor_dft, MolecularIntegrals};
use mandacaru_math::fft::Poisson;
use mandacaru_math::{propagator::Evaluation, propagator::FockMap};
use mandacaru_math::{Buffer, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

type Matrix<R> = DMatrix<Complex<R>>;

// Built once per run and matched in place; boxing the large variant buys nothing.
#[allow(clippy::large_enum_variant)]
enum Theory<R: MolecularReal> {
    KohnSham {
        name: String,
        core: Matrix<R>,
        poisson: Poisson<R>,
        screening: Option<dft::Screening<R>>,
        scratch: (Buffer<Complex<R>>, Buffer<Complex<R>>),
        /// The orbital gradients of a meta-GGA (its kinetic density and current), built once.
        gradients: Option<mandacaru_math::storage::RealSamples>,
    },
    SpinorKohnSham {
        name: String,
        spin_orbit: Option<Matrix<R>>,
        shared: spinor_dft::Shared<R>,
    },
    HartreeFock {
        core: Matrix<R>,
        eri: Arc<Eri<R>>,
    },
    SpinorHartreeFock {
        core: Matrix<R>,
        eri: Arc<Eri<R>>,
    },
}

/// `kernel="hartree"` state when freezing ground-state XC, kinetic (`tau~`), and +U terms at
/// `t = 0`: only the Hartree potential `Delta J[rho(t) - rho(0)]` updates each step.
struct FrozenHartree<R: MolecularReal> {
    reference_densities: Vec<Matrix<R>>,
    reference_focks: Vec<Matrix<R>>,
    reference_energy: R,
    /// The uniform grid's Hartree solve; an all-electron basis takes the Hartree matrix of the
    /// density's change from its atom-centered engine instead.
    grid: Option<FrozenGrid<R>>,
}

struct FrozenGrid<R: MolecularReal> {
    reference_rho: Buffer<R>,
    poisson: Poisson<R>,
    scratch: (Buffer<Complex<R>>, Buffer<Complex<R>>),
}

/// The channels of a restricted state hold two electrons each, those of a spin-polarized or
/// spinor state one.
fn degeneracy<R: MolecularReal>(spinor: bool, channels: usize) -> R {
    if spinor || channels > 1 {
        R::ONE
    } else {
        R::constant(2.)
    }
}

/// `tr(a b)`, real part.
fn trace_re<R: MolecularReal>(a: &Matrix<R>, b: &Matrix<R>) -> R {
    (a * b).trace().re
}

/// The Fock map of a reference (`functional` `None` is Hartree-Fock), with an optional constant
/// vector potential `strength` along the unit `direction` and its momentum matrix `momentum`
/// (already `e . P`).
pub(super) struct MolecularMap<'a, R: MolecularReal> {
    integrals: &'a MolecularIntegrals<R>,
    theory: Theory<R>,
    field: Option<(Matrix<R>, f64)>,
    /// The vector potential `A e` (Bohr^-1) a meta-GGA's kinetic fields carry.
    potential: Option<[f64; 3]>,
    /// Evaluations so far (the record of the run).
    pub(super) evaluations: usize,
    /// `dE_xc / dA` at fixed `D` per spin (`[spin][axis]`) of the last [`MolecularMap::bare`]
    /// build: a meta-GGA with a partial core; zero otherwise.
    pub(super) xc_current: [[R; 3]; 2],
    /// `kernel="independent"`: the reference's matrices, frozen.
    frozen: Option<Vec<Matrix<R>>>,
    /// `kernel="hartree"`: the exchange-correlation term at its expansion about the reference.
    frozen_xc: Option<dft::FrozenXc<R>>,
    /// `kernel="hartree"` for +U, meta-GGA, and spinor references: freezes all non-Hartree terms at
    /// `t = 0` and updates only `Delta J[rho(t) - rho(0)]`.
    frozen_hartree: Option<FrozenHartree<R>>,
}

impl<'a, R: MolecularReal> MolecularMap<'a, R> {
    fn with_theory(integrals: &'a MolecularIntegrals<R>, theory: Theory<R>) -> Self {
        Self {
            integrals,
            theory,
            field: None,
            potential: None,
            evaluations: 0,
            xc_current: [[R::ZERO; 3]; 2],
            frozen: None,
            frozen_xc: None,
            frozen_hartree: None,
        }
    }

    pub(super) fn new_spinor(integrals: &'a MolecularIntegrals<R>, name: &str) -> Result<Self> {
        let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
        let shared = spinor_dft::Shared::new(integrals, name)?;
        Ok(Self::with_theory(
            integrals,
            Theory::SpinorKohnSham {
                name: name.to_string(),
                spin_orbit,
                shared,
            },
        ))
    }

    pub(super) fn new_spinor_hf(integrals: &'a MolecularIntegrals<R>) -> Result<Self> {
        integrals.require_hartree_fock_core()?;
        let core = integrals.core_operator(mandacaru_models::spin::SpinRep::Spinor)?;
        let eri = R::whole_eri(integrals)?;
        Ok(Self::with_theory(
            integrals,
            Theory::SpinorHartreeFock { core, eri },
        ))
    }

    pub(super) fn new(
        integrals: &'a MolecularIntegrals<R>,
        functional: Option<&str>,
    ) -> Result<Self> {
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
                    scratch: (
                        ctx.allocate::<Complex<R>>(n)?,
                        ctx.allocate::<Complex<R>>(n)?,
                    ),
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
                        Complex::new(integrals.one.as_slice()[a * m + b], R::ZERO)
                    }),
                    eri: R::whole_eri(integrals)?,
                }
            }
        };
        Ok(Self::with_theory(integrals, theory))
    }

    /// Switches on the constant vector potential `strength` along the unit `direction`, whose
    /// momentum matrix is `momentum` (`e . P`).
    pub(super) fn set_field(&mut self, momentum: Matrix<R>, strength: f64, direction: [f64; 3]) {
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
        densities: &[Matrix<R>],
        focks: &[Matrix<R>],
        energy: R,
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
            |integrals: &MolecularIntegrals<R>, spinor: bool| -> Result<FrozenHartree<R>> {
                let ctx = &integrals.context;
                let n = integrals.grid.index.points();
                Ok(FrozenHartree {
                    reference_densities: densities.to_vec(),
                    reference_focks: focks.to_vec(),
                    reference_energy: energy,
                    grid: match integrals.atomic {
                        Some(_) => None,
                        None => Some(FrozenGrid {
                            reference_rho: charge_density(integrals, densities, spinor)?,
                            poisson: Poisson::isolated(ctx, &integrals.grid)?,
                            scratch: (
                                ctx.allocate::<Complex<R>>(n)?,
                                ctx.allocate::<Complex<R>>(n)?,
                            ),
                        }),
                    },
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
                    if self.integrals.atomic.is_some() {
                        return unsupported(
                            "the frozen exchange-correlation of a spinor state on the NAO-AE \
                             basis (its Hartree matrix is the engine's multipole map)",
                        );
                    }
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
    pub(super) fn bare(&mut self, densities: &[Matrix<R>]) -> Result<(Vec<Matrix<R>>, R)> {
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
            let g = degeneracy::<R>(spinor, densities.len());
            let energy = g * ordered_sum(densities.iter().zip(frozen).map(|(d, h)| trace_re(d, h)));
            self.xc_current = [[R::ZERO; 3]; 2];
            return Ok((frozen.clone(), energy));
        }
        let sphere_functional = match &self.theory {
            Theory::KohnSham { name, .. } | Theory::SpinorKohnSham { name, .. } => {
                Some(name.as_str())
            }
            _ => None,
        };
        if let Some(frozen) = &mut self.frozen_hartree {
            let spinor = matches!(self.theory, Theory::SpinorKohnSham { .. });
            let two = R::constant(2.);
            let delta_charge = if spinor {
                let d = &densities[0] - &frozen.reference_densities[0];
                mandacaru_models::noncollinear::component(&d, m, 0).map(|z| z.re)
            } else if densities.len() == 1 {
                (&densities[0] - &frozen.reference_densities[0]).map(|z| two * z.re)
            } else {
                (&densities[0] - &frozen.reference_densities[0] + &densities[1]
                    - &frozen.reference_densities[1])
                    .map(|z| z.re)
            };
            let mut delta_j = match frozen.grid.as_mut() {
                Some(grid) => {
                    let rho_now = charge_density(integrals, densities, spinor)?;
                    let n = integrals.grid.index.points();
                    let (source, solved) = (&mut grid.scratch.0, &mut grid.scratch.1);
                    for k in 0..n {
                        source.as_mut_slice()[k] = Complex::new(
                            rho_now.as_slice()[k] - grid.reference_rho.as_slice()[k],
                            R::ZERO,
                        );
                    }
                    grid.poisson
                        .solve_into(source.as_slice(), solved.as_mut_slice())?;
                    let hartree: Vec<R> = solved.as_slice().iter().map(|z| z.re).collect();
                    spinor_dft::local_matrix(integrals, &hartree)?
                }
                None => {
                    let engine = integrals.atomic.as_deref().ok_or_else(|| {
                        mandacaru_math::Error::Invalid(
                            "the integrals carry no atom-centered engine".into(),
                        )
                    })?;
                    let l = &integrals.lowdin;
                    let ao = l * &delta_charge * l.transpose();
                    l.transpose() * engine.hartree_matrix(&ao)? * l
                }
            }
            .map(|x| Complex::new(x, R::ZERO));
            // The spheres' Hartree term: the pair factors are tables of the dataset, borrowed at
            // float64 and rounded once at float32 inside each contraction.
            if let Some(paw) = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref()) {
                for (weight, factor) in paw.pairs.iter() {
                    let moment = R::pair_trace(factor, &delta_charge);
                    R::pair_add_scaled(
                        factor,
                        &mut delta_j,
                        Complex::new(R::constant(weight) * moment, R::ZERO),
                    );
                }
            }
            // The spheres' Hartree remainder, quadratic in the change of the density from the
            // reference: its operator joins the Hartree one (their exchange-correlation is
            // frozen with the grid's).
            if let (Some(spheres), Some(name)) = (
                integrals
                    .corrections
                    .as_ref()
                    .and_then(|c| c.spheres.as_ref()),
                sphere_functional,
            ) {
                let ctx = &integrals.context;
                let reference = &frozen.reference_densities;
                let operator = if spinor {
                    let delta = &densities[0] - &reference[0];
                    let (first, _) =
                        spheres.spinor_changes(ctx, name, false, false, &reference[0], &delta)?;
                    // The charge channel of the operator: the Fock carries it on both spin
                    // blocks, `component` adds them.
                    mandacaru_models::noncollinear::component(&first, m, 0)
                        .map(|z| z * R::constant(0.5))
                } else {
                    let d0 = [
                        reference[0].clone(),
                        reference.get(1).unwrap_or(&reference[0]).clone(),
                    ];
                    let delta = [
                        &densities[0] - &reference[0],
                        densities.get(1).map_or_else(
                            || &densities[0] - &reference[0],
                            |d| d - reference.get(1).unwrap_or(&reference[0]),
                        ),
                    ];
                    let (first, _) = spheres.changes(ctx, name, false, false, &d0, &delta)?;
                    first[0].clone()
                };
                delta_j += operator;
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
            let g = degeneracy::<R>(spinor, densities.len());
            let first_order = g * ordered_sum(
                densities
                    .iter()
                    .zip(&frozen.reference_focks)
                    .zip(&frozen.reference_densities)
                    .map(|((d, f), d0)| ((d - d0) * f).trace().re),
            );
            let second_order = R::constant(0.5) * (&delta_charge * delta_j.map(|z| z.re)).trace();
            let energy = frozen.reference_energy + first_order + second_order;
            self.xc_current = [[R::ZERO; 3]; 2];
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
                self.xc_current = [eval.xc_current, [R::ZERO; 3]];
                Ok((vec![eval.fock], eval.energy))
            }
            Theory::HartreeFock { core, eri } => {
                let parts: Vec<_> = densities
                    .iter()
                    .map(|d| crate::scf::jk(eri, m, d))
                    .collect();
                let focks: Vec<Matrix<R>> = if densities.len() == 1 {
                    let (j, k) = &parts[0];
                    vec![&*core + j * Complex::new(R::constant(2.), R::ZERO) - k]
                } else {
                    let total = &parts[0].0 + &parts[1].0;
                    parts.iter().map(|(_, k)| &*core + &total - k).collect()
                };
                // E = (g / 2) sum_s tr[D_s (h + F_s)], g = 2 for one restricted channel.
                let g = if densities.len() == 1 {
                    R::constant(2.)
                } else {
                    R::ONE
                };
                let energy = R::constant(0.5)
                    * g
                    * ordered_sum(
                        densities
                            .iter()
                            .zip(&focks)
                            .map(|(d, f)| trace_re(d, &(&*core + f))),
                    );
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
fn charge_density<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    densities: &[Matrix<R>],
    spinor: bool,
) -> Result<Buffer<R>> {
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
    let mut total = integrals.context.allocate::<R>(n)?;
    for k in 0..n {
        total.as_mut_slice()[k] = rho.as_slice()[k] + rho.as_slice()[n + k];
    }
    Ok(total)
}

impl<R: MolecularReal> FockMap<R> for MolecularMap<'_, R> {
    fn evaluate(&mut self, _time: f64, densities: &[Matrix<R>]) -> Result<Evaluation<R>> {
        let spinor = matches!(
            self.theory,
            Theory::SpinorKohnSham { .. } | Theory::SpinorHartreeFock { .. }
        );
        let (mut matrices, mut energy) = self.bare(densities)?;
        if let Some((momentum, strength)) = &self.field {
            let g = degeneracy::<R>(spinor, densities.len());
            let a = R::constant(*strength);
            let half_square = R::constant(0.5) * a * a;
            let m = momentum.nrows();
            let shift = Matrix::<R>::identity(m, m) * Complex::new(half_square, R::ZERO);
            for (f, d) in matrices.iter_mut().zip(densities) {
                *f += momentum * Complex::new(a, R::ZERO) + &shift;
                energy += g * (a * trace_re(d, momentum) + half_square * d.trace().re);
            }
        }
        Ok(Evaluation { matrices, energy })
    }
}
