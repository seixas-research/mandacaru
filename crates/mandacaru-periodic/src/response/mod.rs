//! The force and the stress of a converged crystal, from the crystal itself.
//!
//! The engines ([`gradient`](super::gradient), [`stress_terms`](super::stress_terms)) differentiate
//! the discretized free energy of the SCF crystal given the Rust setup of the same structure. This
//! module builds that setup from what the snapshot carries: the `setup` block
//! ([`Description`](super::description::Description): the radial tables and the function and
//! projector lists), the `sites` block's atom centers and dataset files (read here, checked by
//! SHA-256), and the crystal's own grid, k-points and channel blocks. Nothing is taken from Python
//! at run time. A snapshot without the block raises, naming it; the energy never needed it.
//!
//! Units are atomic: [`forces`] returns `-dF/dtau` (Hartree/Bohr) per atom, [`stress`] the engine's
//! [`Stress`] (`sigma = (g + g^T) / (2 Omega)` in Hartree/Bohr^3, `g_ab = dF/d eps_ab`). A
//! state that is not converged is refused: the force is first order in the SCF residual.
//!
//! What is refused, with its cause (the engines' own words): a DFT+U hybrid that is
//! a spinor, more than two spin channels, a mesh reduced by symmetry in a snapshot without its
//! operations, a magnetic spin-orbit crystal on a reduced mesh whose snapshot carries no magnetic
//! group, a hybrid without its PAW spheres and projectors in the dual basis. A DFT+U crystal is
//! differentiated, a hybrid one when it is collinear (one or two spin channels, on any mesh the
//! setup builds).
//!
//! A DFT+U crystal is rebuilt from three parts of its snapshot: the `hubbard` table (shells, `U`,
//! `J`, the form and the seed), the `sites` block the hybrid's PAW spheres and projectors are
//! formed from, and the `setup` block. The scope is the in-memory engine's, through
//! [`crate::scope`] (one list for both engines). A result and a crystal that
//! disagree on the table are refused by name ([`belongs`]): a snapshot saved without its table
//! reloads as the plain functional, and the DFT+U density of the result is not its density.
use super::{
    description::Description,
    gradient::{
        contract as contract_forces, contract_on as contract_forces_on, freeze_on, scf, Bands,
        Breakdown, Derivatives, Frozen, State,
    },
    invalid,
    point_group::PointGroup,
    ranks::{Distributed, SharedState},
    scope::{check_request, Derivative},
    setup::{
        projection_table::SetupTables,
        provider::{Fields, SetupDerivatives},
    },
    stress_terms::{
        crystal::{crystal_strain_reusing_on, crystal_stress_along, Reuse, SpinOrbitInputs},
        directions::Directions,
        stress_on, Stress,
    },
    Crystal, PeriodicResult,
};
use mandacaru_math::{product, storage::MatrixSource, Error, Result};
use mandacaru_transport::Ranks;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) mod setup;
pub mod supercell;
use setup::Setup;

pub(crate) fn description(c: &Crystal) -> Result<&Description> {
    if let Some(cause) = &c.description_unavailable {
        return Err(Error::Unsupported(format!(
            "crystal forces and stress are not available for this crystal: {cause}"
        )));
    }
    c.description.as_ref().ok_or_else(|| {
        Error::Unsupported(
            "this crystal snapshot has no 'setup' block (the radial tables of its basis, its \
             function and projector lists and its symmetry operations), which forces and stress \
             are rebuilt from; rebuild and save the crystal with this version (its energy does \
             not need the block)"
                .into(),
        )
    })
}

/// Refuses a result and a crystal that disagree on the DFT+U table. The report of a DFT+U run
/// exists exactly when its crystal carried a table (an inert one included), so a snapshot edited
/// or saved without its `hubbard` table, reloaded and handed the result of the crystal it was saved
/// from, would be differentiated as the plain functional at a density that is not its own.
fn belongs(c: &Crystal, r: &PeriodicResult) -> Result<()> {
    match (&c.hubbard, &r.hubbard) {
        (None, Some(_)) => Err(invalid(
            "the result carries a DFT+U report but this crystal has no +U table: a snapshot \
             saved or edited without its 'hubbard' table is the plain functional, and the force \
             and stress of a DFT+U density cannot be taken from it; reload the snapshot with its \
             table",
        )),
        (Some(_), None) => Err(invalid(
            "the result has no DFT+U report but this crystal carries a +U table: the density \
             was converged without it, so the +U force and stress would be those of a state that \
             is not the table's; solve the crystal with its table",
        )),
        _ => Ok(()),
    }
}

/// The converged bands as the engine's state: all bands of every `(spin, k)`, occupations per
/// spin channel. Refuses a state that did not converge.
fn state(c: &Crystal, r: &PeriodicResult) -> Result<State> {
    c.require_listed_share()?;
    if !r.converged {
        return Err(Error::Unsupported(
            "crystal forces and stress need a converged SCF: the derivative is first order in \
             the residual of an unconverged state"
                .into(),
        ));
    }
    let nk = c.points.len();
    if r.coefficients.len() != c.spins * nk {
        return Err(invalid("the result does not belong to this crystal"));
    }
    let degeneracy = c.degeneracy();
    let bands = (0..c.spins)
        .map(|s| {
            (0..nk)
                .map(|k| {
                    // A point another rank owns has no bands here.
                    if !c.share.owns(k) {
                        return Ok(Bands::elsewhere(c.m));
                    }
                    Ok(Bands {
                        coefficients: (*r.coefficients[s * nk + k].matrix(&c.context)?).clone(),
                        eigenvalues: r.eigenvalues[s * nk + k].clone(),
                        occupations: r.occupations[s * nk + k]
                            .iter()
                            .map(|f| f / degeneracy)
                            .collect(),
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(State { bands })
}

/// The bytes the engine's copy of the bands takes outside the `Context`'s buffers.
fn reserve_state(c: &Crystal) -> Result<mandacaru_math::Reservation> {
    c.context.reserve(product(&[
        c.spins,
        c.share.points.len(),
        c.bands(),
        c.bands(),
        16,
    ])?)
}

/// The operations of the crystal's reduced mesh, `None` for a whole mesh.
fn own_group(c: &Crystal) -> Option<PointGroup> {
    c.description.as_ref().and_then(|d| d.point_group.clone())
}

/// What a force and a stress of one converged crystal share: the geometry rebuilt from the
/// snapshot, the quadrature of the projections of every k-point, the engine's copy of the bands and
/// the frozen output-density state (potentials and re-diagonalized bands). The first call forms
/// each, the next ones read it; build one per [`PeriodicResult`] and ask it for both.
pub struct Response {
    setup: Setup,
    projections: Arc<SetupTables>,
    state: OnceLock<State>,
    frozen: OnceLock<Frozen<Fields>>,
    forming: Mutex<()>,
}

impl Response {
    /// Rebuilds the geometry of `c` from its snapshot; raises, naming the cause, for a crystal
    /// the engines do not differentiate.
    pub fn new(c: &Crystal) -> Result<Self> {
        // A reduced mesh's cause first: without its operations the setup block is moot.
        if scf::is_reduced(c) {
            scf::reduced_mesh(c).map_err(|cause| {
                Error::Unsupported(format!(
                    "crystal forces and stress are not available for {cause}"
                ))
            })?;
        }
        Ok(Self {
            setup: Setup::new(c)?,
            projections: Arc::new(SetupTables::new()),
            state: OnceLock::new(),
            frozen: OnceLock::new(),
            forming: Mutex::new(()),
        })
    }

    fn state(&self, c: &Crystal, r: &PeriodicResult) -> Result<&State> {
        let _forming = self.forming.lock().unwrap_or_else(|e| e.into_inner());
        if self.state.get().is_none() {
            let _ = self.state.set(state(c, r)?);
        }
        self.state
            .get()
            .ok_or_else(|| invalid("the engine's bands were not formed"))
    }

    /// The frozen state of the output density of `r`, formed once with `provider`.
    fn frozen<'s>(
        &'s self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
        provider: &SetupDerivatives<'_>,
    ) -> Result<&'s Frozen<Fields>> {
        let state = self.state(c, r)?;
        let _forming = self.forming.lock().unwrap_or_else(|e| e.into_inner());
        if self.frozen.get().is_none() {
            let frozen = freeze_on(provider, ranks, state, c.hubbard_hook())?;
            let _ = self.frozen.set(frozen);
        }
        self.frozen
            .get()
            .ok_or_else(|| invalid("the frozen state was not formed"))
    }

    /// `-dF/dtau` per atom (Hartree/Bohr), the engines' sum of every term averaged over the
    /// symmetry operations of a reduced mesh.
    pub fn forces(&self, c: &Crystal, r: &PeriodicResult) -> Result<Vec<[f64; 3]>> {
        Ok(self.breakdown(c, r)?.forces())
    }

    /// The per-term [`Breakdown`] (`dF/dtau`) behind [`Response::forces`].
    pub fn breakdown(&self, c: &Crystal, r: &PeriodicResult) -> Result<Breakdown> {
        self.breakdown_with_group(Ranks::whole(), c, r, own_group(c))
    }

    /// [`Response::breakdown`] of a crystal split across `ranks` ([`PeriodicSetup::build_on`],
    /// [`Distributed::solve_on`]): every rank differentiates the points it owns and the sums over
    /// the points are taken in the order of the points, so every rank returns the breakdown of one
    /// process, bit for bit. A scalar semilocal crystal only. The engine is the one of the same
    /// crystal ([`Distributed::response`]).
    ///
    /// [`PeriodicSetup::build_on`]: crate::setup::PeriodicSetup::build_on
    /// [`Distributed::solve_on`]: crate::ranks::Distributed::solve_on
    /// [`Distributed::response`]: crate::ranks::Distributed::response
    pub fn breakdown_on(
        &self,
        ranks: Ranks<'_>,
        d: &Distributed,
        r: &SharedState,
    ) -> Result<Breakdown> {
        d.require_splittable(ranks)?;
        let c = d.crystal();
        self.breakdown_with_group(ranks, c, r.result(), own_group(c))
    }

    /// Runs `f` on the force provider of the setup, tied to the SCF crystal, with the shared
    /// projections and the averaging over `group`.
    fn with_provider<T>(
        &self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
        group: Option<PointGroup>,
        f: impl FnOnce(&SetupDerivatives<'_>) -> Result<T>,
    ) -> Result<T> {
        belongs(c, r)?;
        crate::scope::forces(c)?;
        let _held = reserve_state(c)?;
        let setup = &self.setup;
        let cores = setup.cores()?;
        let (so_projectors, so_couplings) = setup.spin_orbit(c)?;
        let mut provider = SetupDerivatives::new(
            &c.context,
            setup.inputs(c, &cores),
            setup.layout(c),
            setup.operators(),
        )?
        .with_scf(c, r.options.clone())?
        .with_projections(self.projections.clone());
        // The tables of a group are formed by all of its ranks together, at `prepare`.
        self.projections.serve(ranks);
        if c.spinor {
            provider = provider.with_spin_orbit(&so_projectors, &so_couplings)?;
        }
        provider.set_point_group(group);
        f(&provider)
    }

    fn ensure_frozen(
        &self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
    ) -> Result<&Frozen<Fields>> {
        match self.frozen.get() {
            Some(frozen) => Ok(frozen),
            None => self.with_provider(ranks, c, r, None, |provider| {
                self.frozen(ranks, c, r, provider)
            }),
        }
    }

    fn breakdown_with_group(
        &self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
        group: Option<PointGroup>,
    ) -> Result<Breakdown> {
        c.agree(ranks)?;
        let _stage = c.context.stage("crystal forces");
        self.with_provider(ranks, c, r, group, |provider| {
            check_request(&provider.layout().request, Derivative::Force)?;
            contract_forces_on(provider, ranks, self.frozen(ranks, c, r, provider)?)
        })
    }

    /// The analytic stress of the converged crystal `r` at the pins of its snapshot (node counts,
    /// ion width, basis): `g_ab = dF/d eps_ab` and `sigma = (g + g^T) / (2 Omega)`, averaged over
    /// the symmetry operations of a reduced mesh.
    pub fn stress(&self, c: &Crystal, r: &PeriodicResult) -> Result<Stress> {
        self.stress_along(Ranks::whole(), c, r, own_group(c), None, None)
    }

    /// [`Response::stress`] of a crystal split across `ranks` (see [`Response::breakdown_on`]).
    pub fn stress_on(&self, ranks: Ranks<'_>, d: &Distributed, r: &SharedState) -> Result<Stress> {
        d.require_splittable(ranks)?;
        let c = d.crystal();
        self.stress_along(ranks, c, r.result(), own_group(c), None, None)
    }

    fn stress_along(
        &self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
        group: Option<PointGroup>,
        entries: Option<Directions>,
        frozen: Option<&Frozen<Fields>>,
    ) -> Result<Stress> {
        c.agree(ranks)?;
        belongs(c, r)?;
        crate::scope::stress(c)?;
        let _held = reserve_state(c)?;
        let setup = &self.setup;
        let cores = setup.cores()?;
        let (so_projectors, so_couplings) = setup.spin_orbit(c)?;
        let spin_orbit = c.spinor.then_some(SpinOrbitInputs {
            projectors: &so_projectors,
            couplings: &so_couplings,
        });
        let state = self.state(c, r)?;
        let reuse = Reuse {
            frozen: Some(match frozen {
                Some(frozen) => frozen,
                None => self.ensure_frozen(ranks, c, r)?,
            }),
            projections: Some(self.projections.clone()),
        };
        let (inputs, layout, operators) =
            (setup.inputs(c, &cores), setup.layout(c), setup.operators());
        if c.screened_exchange()?.is_some() {
            // On a reduced mesh the directions of the group handed in (invariant tensors, or the
            // six symmetric ones without it: the unaveraged control), as the semilocal stress takes
            // them below; a whole mesh keeps its own.
            let entries = match entries {
                Some(entries) => Some(entries),
                None if crate::star::reduced(c) => Some(Directions::invariant(group.as_ref())?),
                None => None,
            };
            return crystal_stress_along(
                &c.context,
                inputs,
                (layout, operators),
                c,
                (&r.options, state),
                (spin_orbit, entries),
                reuse,
            );
        }
        let mut strain = crystal_strain_reusing_on(
            &c.context,
            ranks,
            inputs,
            (layout, operators),
            c,
            (&r.options, state),
            spin_orbit,
            reuse,
        )?;
        match entries {
            Some(entries) => strain.strain.set_directions(entries),
            None => strain.strain.set_point_group(group)?,
        }
        stress_on(&strain.strain, ranks, &strain.frozen)
    }
}

/// `-dF/dtau` per atom (Hartree/Bohr) of the converged crystal `r`, the engines' sum of every term
/// averaged over the symmetry operations of a reduced mesh. A fresh [`Response`]: a caller that
/// asks for the stress too builds one and asks it for both.
pub fn forces(c: &Crystal, r: &PeriodicResult) -> Result<Vec<[f64; 3]>> {
    Response::new(c)?.forces(c, r)
}

/// [`forces`] with the averaging over `group` instead of the crystal's own: the controls of the
/// symmetrizer (a wrong atom map, no average) call it; a caller of the engine does not. `None`
/// runs the k-sum of a reduced mesh UNAVERAGED, a symmetry-broken number: hidden from the docs like
/// the other test seams, and [`forces`] never takes it.
#[doc(hidden)]
pub fn forces_with_group(
    c: &Crystal,
    r: &PeriodicResult,
    group: Option<PointGroup>,
) -> Result<Vec<[f64; 3]>> {
    Ok(Response::new(c)?
        .breakdown_with_group(Ranks::whole(), c, r, group)?
        .forces())
}

/// The per-term [`Breakdown`] (`dF/dtau`) behind [`forces`], for the tests that check a term is
/// not vacuous. A caller of the engine uses [`forces`].
#[doc(hidden)]
pub fn breakdown(c: &Crystal, r: &PeriodicResult) -> Result<Breakdown> {
    Response::new(c)?.breakdown(c, r)
}

/// The analytic stress of the converged crystal `r` ([`Response::stress`]) from a fresh
/// [`Response`].
pub fn stress(c: &Crystal, r: &PeriodicResult) -> Result<Stress> {
    Response::new(c)?.stress(c, r)
}

/// [`stress`] with the averaging over `group` instead of the crystal's own (see
/// [`forces_with_group`]); a hybrid takes none. Hidden for the same reason.
#[doc(hidden)]
pub fn stress_with_group(
    c: &Crystal,
    r: &PeriodicResult,
    group: Option<PointGroup>,
) -> Result<Stress> {
    Response::new(c)?.stress_along(Ranks::whole(), c, r, group.clone(), None, None)
}

/// The stress along the nine unit strain tensors ([`Directions::all_entries`]): every entry of
/// `g_ab` unsymmetrized, averaged over the crystal's own operations, and the antisymmetric part.
/// The finite-difference tests gate these entries; the production stress contracts along the
/// invariant directions only.
#[doc(hidden)]
pub fn stress_all_entries(c: &Crystal, r: &PeriodicResult) -> Result<Stress> {
    let group = own_group(c);
    Response::new(c)?.stress_along(
        Ranks::whole(),
        c,
        r,
        group.clone(),
        Some(Directions::all_entries(group)),
        None,
    )
}

/// What a control may damage in the frozen state of a converged crystal before a force or a
/// stress reads it: the provider that formed it and the state itself (bands, fields, `q` and the
/// +U operator).
#[doc(hidden)]
pub type Damage<'d> = dyn Fn(&SetupDerivatives<'_>, &mut Frozen<Fields>) -> Result<()> + 'd;

impl Response {
    /// The frozen state of the output density of `r` that `damage` has altered.
    fn damaged(
        &self,
        c: &Crystal,
        r: &PeriodicResult,
        damage: &Damage<'_>,
    ) -> Result<Frozen<Fields>> {
        self.with_provider(Ranks::whole(), c, r, None, |provider| {
            let mut frozen =
                crate::gradient::freeze(provider, self.state(c, r)?, c.hubbard_hook())?;
            damage(provider, &mut frozen)?;
            Ok(frozen)
        })
    }
}

/// [`forces`] from a frozen state `damage` has altered: the negative control of a force term (a
/// quantity left out or built from the wrong density), which must miss its oracle. A caller of the
/// engine uses [`forces`]; a `damage` that changes nothing gives the same force.
#[doc(hidden)]
pub fn forces_damaged(
    c: &Crystal,
    r: &PeriodicResult,
    damage: &Damage<'_>,
) -> Result<Vec<[f64; 3]>> {
    let response = Response::new(c)?;
    let frozen = response.damaged(c, r, damage)?;
    response.with_provider(Ranks::whole(), c, r, own_group(c), |provider| {
        check_request(&provider.layout().request, Derivative::Force)?;
        Ok(contract_forces(provider, &frozen)?.forces())
    })
}

/// [`stress_all_entries`] from a frozen state `damage` has altered (see [`forces_damaged`]).
#[doc(hidden)]
pub fn stress_damaged(c: &Crystal, r: &PeriodicResult, damage: &Damage<'_>) -> Result<Stress> {
    let response = Response::new(c)?;
    let frozen = response.damaged(c, r, damage)?;
    let group = own_group(c);
    response.stress_along(
        Ranks::whole(),
        c,
        r,
        group.clone(),
        Some(Directions::all_entries(group)),
        Some(&frozen),
    )
}
