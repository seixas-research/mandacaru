//! Analytic geometry derivative of the isolated PAW-LCAO energy at a converged
//! state: the terms that belong to the PAW setup (projections, compensation
//! multipoles, short-range and long-range ionic potentials, partial core).
//!
//! The derivative is the partial derivative of the energy at fixed
//! atomic-orbital density, `tr[D dh] - tr[W dS]` and the like, in which `W` is
//! the energy-weighted density of the occupied orbitals. Every piece that
//! depends on the geometry through the projections `C` is `tr[Gamma dC]`; the
//! pieces that move on the grid (basis functions, potentials centered on an
//! atom) are contracted by the caller or here, term by term.
mod compensation;
mod coupled;
mod densities;
mod hubbard;
mod projections;
mod radial;
mod screened;
mod sphere_remainders;
mod spheres;
mod spinor_screened;

pub use densities::{FormTerms, Increment, Prepared, PreparedTerms};
pub use hubbard::{
    imaginary_force as hubbard_imaginary_force, spinor_force as hubbard_spinor_force,
};
pub use radial::{core_slope, local_slope, long_range_slope, multipole_gradient, potential_slope};
pub use screened::HybridResponse;
pub(crate) use sphere_remainders::{
    derivative_samples as sphere_samples, operator_force as sphere_operator_force,
    spinor_force as sphere_spinor_force, spinor_operator_force_at as sphere_spinor_operator_force,
    Operators as SphereOperators,
};
pub use spinor_screened::{pseudo_index, SpinorExchange};

use super::Setup;
use crate::{real::MolecularReal, MolecularIntegrals};
use compensation::{Channel, Moments};
use mandacaru_math::{Buffer, Result};
use nalgebra::DVector;

/// An occupied spin orbital of the converged state in the atomic-orbital
/// (non-orthogonal) basis: `ao` are its coefficients over the basis functions.
///
/// It enters the force in two roles: the density `D = sum weight a a^T` and the
/// energy-weighted density `W = sum w_weight a a^T` of the overlap derivative
/// `-tr[W dS]`. A state's own orbitals have `w_weight = weight * energy`; a
/// spinor state's pseudo-orbitals carry the two roles in separate entries
/// (`w_weight = 0` for a density orbital, `weight = 0` for a `W` orbital),
/// because its `W` is not diagonal in the eigenbasis of its density.
pub struct Occupied<R = f64> {
    pub spin: usize,
    pub weight: R,
    pub energy: R,
    pub w_weight: R,
    pub ao: Vec<R>,
}
/// The occupied orbitals and the valence density on the grid, as the energy
/// builds them.
pub struct GridState<'a, R = f64> {
    /// `psi[i * n + k]`: orbital `i` at grid point `k`.
    pub psi: &'a [R],
    /// The valence density of both spins at each grid point.
    pub rho: &'a [R],
}
/// One named part of the nuclear gradient, `3 * atoms` values in Ha/Bohr.
/// The name is `term/part`; the term is the energy term the part belongs to.
pub struct Contribution<R = f64> {
    pub name: &'static str,
    pub gradient: Vec<R>,
}

/// The state-dependent quantities of the PAW terms, built once per gradient.
pub struct Response<'a, R: MolecularReal = f64> {
    setup: &'a Setup,
    integrals: &'a MolecularIntegrals<R>,
    occupied: &'a [Occupied<R>],
    grid: GridState<'a, R>,
    hf: bool,
    /// Whether the exchange pairs of the occupied orbitals themselves belong to the contraction
    /// (Hartree-Fock only; a spinor state contracts its own).
    pair_exchange: bool,
    unrestricted: bool,
    /// The functional of a Kohn-Sham state (the spheres' exact xc is the one of this functional).
    functional: Option<&'a str>,
    channels: Vec<Channel<'a, R>>,
    projected: Vec<Vec<DVector<R>>>,
    moments: Moments<R>,
}
impl Setup {
    /// `hf` selects the Hartree-Fock model (frozen-core exchange and one-center
    /// tensor in the model, exact exchange in the pairs when `pair_exchange`); otherwise the
    /// Kohn-Sham model. `unrestricted` is whether the state carries two spin channels.
    pub fn response<'a, R: MolecularReal>(
        &'a self,
        integrals: &'a MolecularIntegrals<R>,
        occupied: &'a [Occupied<R>],
        grid: GridState<'a, R>,
        hf: bool,
        unrestricted: bool,
        pair_exchange: bool,
        functional: Option<&'a str>,
    ) -> Result<Response<'a, R>> {
        let pair_exchange = hf && pair_exchange;
        if hf
            && integrals
                .corrections
                .as_ref()
                .is_some_and(|c| c.hubbard.is_some())
        {
            // The Hartree-Fock energy has no +U term: a +U force would not be its derivative.
            return Err(mandacaru_math::Error::Unsupported(
                "DFT+U is a Kohn-Sham correction: the Hartree-Fock gradient of a molecule with hubbard_u is not defined"
                    .into(),
            ));
        }
        let n = integrals.grid.index.points();
        let m = integrals.m();
        if grid.rho.len() != n
            || grid.psi.len() != occupied.len() * n
            || occupied.iter().any(|o| o.ao.len() != m)
        {
            return Err(super::invalid(
                "the occupied orbitals and the density must match the molecular grid",
            ));
        }
        let channels = compensation::channels::<R>(self);
        let stage = integrals.context.stage("force projections");
        let (_, projected) = projections::project(self, integrals, occupied)?;
        drop(stage);
        let _stage = integrals.context.stage("force multipole moments");
        // The bare channels match the calculation's cached electrostatic matrices.
        let cached = integrals
            .corrections
            .as_ref()
            .and_then(|c| Some((c.electrostatic.as_ref()?, c.ionic.as_deref()?)));
        let moments = compensation::moments(
            self,
            integrals,
            &channels,
            cached,
            (occupied, &projected),
            (grid.psi, grid.rho, pair_exchange),
        )?;
        Ok(Response {
            setup: self,
            integrals,
            occupied,
            grid,
            hf,
            pair_exchange,
            unrestricted,
            functional,
            channels,
            projected,
            moments,
        })
    }
}
impl<R: MolecularReal> Response<'_, R> {
    fn atoms(&self) -> usize {
        self.integrals.geometry.numbers().len()
    }
    /// The potential `sum_A q[A] phi_A(r)` of the compensation charges that the
    /// valence density feels, on the grid (the Coulomb action's local part).
    pub fn coulomb_potential(&self) -> Result<Buffer<R>> {
        let n = self.integrals.grid.index.points();
        let mut out = self.integrals.context.allocate::<R>(n)?;
        compensation::grid_actions(
            self.integrals,
            &self.channels,
            &self.moments,
            self.occupied,
            self.grid.psi,
            None,
            out.as_mut_slice(),
        )?;
        Ok(out)
    }
    /// The compensation part of the exact-exchange action on every occupied
    /// orbital, `nocc * n` values (Hartree-Fock only).
    pub fn exchange_action(&self) -> Result<Buffer<R>> {
        debug_assert!(
            self.pair_exchange,
            "the exchange action needs the exchange pairs"
        );
        let n = self.integrals.grid.index.points();
        let mut out = self
            .integrals
            .context
            .allocate::<R>(self.occupied.len() * n)?;
        let mut scratch = self.integrals.context.allocate::<R>(n)?;
        compensation::grid_actions(
            self.integrals,
            &self.channels,
            &self.moments,
            self.occupied,
            self.grid.psi,
            Some(out.as_mut_slice()),
            scratch.as_mut_slice(),
        )?;
        Ok(out)
    }
    /// Every part of the gradient that the caller does not contract on the grid
    /// orbitals: the projections, the short-range sphere, the compensation
    /// charges and the ionic potentials. `core` are what the partial core
    /// density feels (see the caller), for its motion. When `include_hubbard` is false, the
    /// collinear DFT+U projection term is omitted (a spinor state evaluates its `2p x 2p` spinor
    /// term itself via [`hubbard_spinor_force`]).
    pub fn contributions(
        &self,
        core: Option<(&[R], Option<&[R]>)>,
        include_hubbard: bool,
    ) -> Result<Vec<Contribution<R>>> {
        let (setup, integrals) = (self.setup, self.integrals);
        let nocc = self.occupied.len();
        let n = integrals.grid.index.points();
        // The derivative samples of the projections (three per matrix element of
        // `C`), the projection derivatives of the four terms and the matrices
        // `Gamma` contracted with them.
        let pmax = setup
            .atoms
            .iter()
            .map(|&s| setup.species_terms[s].projectors.len())
            .max()
            .unwrap_or(0);
        let atoms = self.atoms();
        let _memory = integrals.context.reserve(
            mandacaru_math::product(&[
                integrals
                    .m()
                    .checked_mul(pmax)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or(mandacaru_math::Error::Overflow)?,
                atoms.max(1),
                8,
            ])?
            .checked_add(mandacaru_math::product(&[
                nocc.max(1),
                pmax.max(1),
                atoms.max(1),
                4,
                8,
            ])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let mut out = Vec::new();
        let ctx = &integrals.context;
        let stage = ctx.stage("force projection terms");
        let samples = projections::derivative_samples(setup, integrals)?;
        let pi = projections::derivatives(
            setup,
            &self.channels,
            &self.moments,
            self.occupied,
            &self.projected,
            self.hf,
            self.pair_exchange,
        );
        let contract =
            |pi: &Vec<Vec<DVector<R>>>| projections::force(integrals, self.occupied, &samples, pi);
        out.push(Contribution {
            name: "projector_potential/projection",
            gradient: contract(&pi.potential),
        });
        out.push(Contribution {
            name: "pulay_projector/projection",
            gradient: contract(&pi.overlap),
        });
        out.push(Contribution {
            name: "pairs_coulomb/projection",
            gradient: contract(&pi.coulomb),
        });
        if include_hubbard {
            if let Some(grad) = hubbard::collinear_force(
                setup,
                integrals,
                self.occupied,
                &self.projected,
                &samples,
                self.unrestricted,
            )? {
                out.push(Contribution {
                    name: "hubbard/projection",
                    gradient: grad,
                });
            }
        }
        // The sphere remainders are the collinear Kohn-Sham ones (`include_hubbard` is the
        // collinear path's flag: a spinor state has its own terms).
        if let (true, false, Some(functional)) = (include_hubbard, self.hf, self.functional) {
            if let Some(grad) = sphere_remainders::projection_force(
                setup,
                integrals,
                self.occupied,
                &self.projected,
                &samples,
                (self.unrestricted, functional),
            )? {
                out.push(Contribution {
                    name: "sphere_remainders/projection",
                    gradient: grad,
                });
            }
        }
        drop(stage);
        let stage = ctx.stage("force local sphere");
        out.push(Contribution {
            name: "projector_potential/local_sphere",
            gradient: spheres::local_force(setup, integrals, self.occupied)?,
        });
        drop(stage);
        // The ionic potentials in the compensation spheres are weighted by the
        // moments of the projections.
        let stage = ctx.stage("force ionic spheres");
        out.push(Contribution {
            name: "projector_potential/ionic",
            gradient: compensation::ionic_force(setup, integrals, &self.channels, &self.moments.q)?,
        });
        drop(stage);
        let stage = ctx.stage("force electrostatic spheres");
        let weights = compensation::pair_weights(&self.moments, self.occupied, self.pair_exchange);
        out.push(Contribution {
            name: "pairs_coulomb/electrostatic",
            gradient: compensation::electrostatic_force(
                setup,
                integrals,
                &self.channels,
                &weights.coulomb,
            )?,
        });
        drop(stage);
        let stage = ctx.stage("force compensation centers");
        let q = &self.moments.q;
        let rho = self.grid.rho;
        out.push(Contribution {
            name: "pairs_coulomb/compensation_center",
            gradient: compensation::field_force(integrals, &self.channels, |a, k| q[a] * rho[k])?,
        });
        drop(stage);
        let stage = ctx.stage("force centered potentials");
        out.push(Contribution {
            name: "external/center",
            gradient: spheres::external_force(setup, integrals, rho),
        });
        if let Some((potential, tau)) = core {
            out.push(Contribution {
                name: "xc/core",
                gradient: spheres::core_force(setup, integrals, potential, tau),
            });
        }
        drop(stage);
        if self.pair_exchange {
            let stage = ctx.stage("force exchange spheres");
            out.push(Contribution {
                name: "pairs_exchange/projection",
                gradient: contract(&pi.exchange),
            });
            out.push(Contribution {
                name: "pairs_exchange/electrostatic",
                gradient: compensation::electrostatic_force(
                    setup,
                    integrals,
                    &self.channels,
                    &weights.exchange,
                )?,
            });
            let (xq, psi) = (&self.moments.xq, self.grid.psi);
            let occupied = self.occupied;
            out.push(Contribution {
                name: "pairs_exchange/compensation_center",
                gradient: compensation::field_force(integrals, &self.channels, |a, k| {
                    let mut sum = R::ZERO;
                    for i in 0..nocc {
                        for j in 0..nocc {
                            if occupied[i].spin == occupied[j].spin {
                                sum += occupied[i].weight
                                    * xq[(a * nocc + i) * nocc + j]
                                    * psi[i * n + k]
                                    * psi[j * n + k];
                            }
                        }
                    }
                    -sum
                })?,
            });
            drop(stage);
        }
        debug_assert!(out.iter().all(|c| c.gradient.len() == 3 * self.atoms()));
        Ok(out)
    }
}
