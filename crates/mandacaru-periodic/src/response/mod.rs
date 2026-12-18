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
        contract_on as contract_forces_on, freeze_on, scf, Bands, Breakdown, Derivatives, Frozen,
        State,
    },
    invalid,
    point_group::PointGroup,
    ranks::{Distributed, SharedState},
    scope::{check_request, Derivative},
    setup::{
        projection_table::SetupTables,
        provider::{Fields, SetupDerivatives, Ties},
    },
    stress_terms::{
        crystal::{crystal_strain_reusing_on, crystal_stress_along, Reuse, SpinOrbitInputs},
        directions::Directions,
        stress_on, Stress,
    },
    Crystal, PeriodicResult,
};
use crate::real::PeriodicReal;
use mandacaru_communications::Ranks;
use mandacaru_math::{
    archive::Scalar, product, storage::MatrixSource, storage::Precision, Context, Error, Reclaim,
    Result,
};
use num_complex::Complex;
use std::sync::{Arc, Mutex, OnceLock, Weak};

pub(crate) mod setup;
pub mod supercell;
use setup::Setup;

/// The geometry tables of a crystal (the projections of every k-point and the short-range
/// spheres, image resolved), kept with the crystal across its force and stress calls so that each
/// is formed once. They depend on the geometry alone, never on the state: the key is a hash of
/// everything they are formed from (lattice, atom centers, ion width, k-points, dataset digests,
/// function and projector lists), so a crystal whose geometry changed forms them again. The
/// datasets are immutable, so their digests stand for their contents.
///
/// While no engine reads them the tables are kept only for reuse: their memory counts as free to
/// the crystal's context and is given back, through [`Reclaim`], when another reservation would
/// not fit, so a held crystal never makes a call that fits without it fail; the next engine forms
/// them again, to the same bits. They are released with the crystal.
#[derive(Default)]
pub struct Cache {
    held: Arc<Held>,
}

#[derive(Default)]
struct Held {
    slot: Mutex<Option<Kept>>,
}

struct Kept {
    key: u64,
    tables: Lent,
}

enum Lent {
    /// Read by an engine now, whose handle the cache cannot count: others may be taken from it
    /// while it lives.
    Reading(Weak<SetupTables>),
    /// Read by none: marked reclaimable, `bytes` of it.
    Idle(Arc<SetupTables>, usize),
}

impl Reclaim for Held {
    fn reclaim(&self) -> usize {
        // Waited for, not tried: nothing under this lock reserves from the context (the tables
        // an engine forms are formed outside it).
        let Ok(mut slot) = self.slot.lock() else {
            return 0;
        };
        match slot.take() {
            Some(Kept {
                tables: Lent::Idle(_, bytes),
                ..
            }) => bytes,
            other => {
                *slot = other;
                0
            }
        }
    }
}

impl Cache {
    /// The tables of the geometry `key`: those held when the key is the same (reclaimed ones
    /// are formed again), fresh ones otherwise. The lease returns them to the cache when its
    /// last reader goes.
    fn lease(&self, ctx: &Context, key: u64) -> Lease {
        let mut slot = self.held.slot.lock().unwrap_or_else(|e| e.into_inner());
        let tables = match slot.take() {
            Some(Kept {
                key: held,
                tables: Lent::Idle(mut tables, _),
            }) if held == key => {
                // In use from here on: its bytes count as used before anyone reads it.
                if let Some(only) = Arc::get_mut(&mut tables) {
                    only.set_reclaimable(false);
                }
                tables
            }
            Some(Kept {
                key: held,
                tables: Lent::Reading(reading),
            }) if held == key => reading
                .upgrade()
                .unwrap_or_else(|| Arc::new(SetupTables::new())),
            _ => Arc::new(SetupTables::new()),
        };
        *slot = Some(Kept {
            key,
            tables: Lent::Reading(Arc::downgrade(&tables)),
        });
        Lease {
            tables,
            key,
            home: self.held.clone(),
            context: ctx.clone(),
        }
    }
}

/// The geometry tables an engine reads; given back to the [`Cache`] they came from when the last
/// reader of them is dropped.
struct Lease {
    tables: Arc<SetupTables>,
    key: u64,
    home: Arc<Held>,
    context: Context,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.give_back();
    }
}

impl Lease {
    /// Gives the tables back to the cache as kept for reuse, if this is their only reader.
    fn give_back(&mut self) {
        let as_holder: Arc<dyn Reclaim> = self.home.clone();
        self.context.enroll_reclaimable(&as_holder);
        let mut slot = self.home.slot.lock().unwrap_or_else(|e| e.into_inner());
        let ours = matches!(
            slot.as_ref(),
            Some(Kept { key, tables: Lent::Reading(reading) })
                if *key == self.key && std::ptr::eq(reading.as_ptr(), Arc::as_ptr(&self.tables))
        );
        if !ours || Arc::strong_count(&self.tables) != 1 {
            return;
        }
        // The cache's own weak handle goes first, so that this one is the only handle.
        *slot = None;
        let tables = std::mem::replace(&mut self.tables, Arc::new(SetupTables::new()));
        let mut tables = tables;
        let Some(only) = Arc::get_mut(&mut tables) else {
            return;
        };
        // Marked under the lock that `reclaim` waits for, in the step that stores it.
        let bytes = only.set_reclaimable(true);
        *slot = Some(Kept {
            key: self.key,
            tables: Lent::Idle(tables, bytes),
        });
    }
}

/// A fingerprint of what the geometry tables of `c` are formed from.
fn geometry_key(c: &Crystal, setup: &Setup) -> Result<u64> {
    use std::hash::{Hash, Hasher};
    let d = description(c)?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let mut floats = |values: &[f64]| values.iter().for_each(|x| x.to_bits().hash(&mut hasher));
    floats(setup.lattice().as_slice());
    floats(&[d.sigma]);
    d.centers.iter().for_each(|x| floats(x));
    c.points.iter().for_each(|p| floats(&p.k));
    d.datasets.hash(&mut hasher);
    d.function_atom.hash(&mut hasher);
    d.function_m.hash(&mut hasher);
    d.function_table.hash(&mut hasher);
    d.projectors.hash(&mut hasher);
    d.channels.hash(&mut hasher);
    d.projector_basis.hash(&mut hasher);
    c.grid.index.shape().hash(&mut hasher);
    Ok(hasher.finish())
}

pub(crate) fn description<R: PeriodicReal>(c: &Crystal<R>) -> Result<&Description> {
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
fn state<R: PeriodicReal>(c: &Crystal<R>, r: &PeriodicResult<R>) -> Result<State<R>>
where
    Complex<R>: Scalar,
{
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
    let degeneracy = R::constant(c.degeneracy());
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
                            .map(|f| *f / degeneracy)
                            .collect(),
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(State { bands })
}

/// The bytes the engine's copy of the bands takes outside the `Context`'s buffers.
fn reserve_state<R: PeriodicReal>(c: &Crystal<R>) -> Result<mandacaru_math::Reservation> {
    c.context.reserve(product(&[
        c.spins,
        c.share.points.len(),
        c.bands(),
        c.bands(),
        std::mem::size_of::<Complex<R>>(),
    ])?)
}

/// Whether the forces and the stress of `c` run in float32: a float32 crystal, semilocal or hybrid.
fn runs_in_float32(c: &Crystal) -> Result<bool> {
    Ok(c.precision == Precision::Float32)
}

/// The float32 crystal and result a float32 force runs on (the float64 view of the run, narrowed
/// once: its Bloch samples are shared, the rest rounded once), with the engine's own state and
/// frozen output density at float32, formed once.
struct Narrow {
    crystal: Crystal<f32>,
    result: PeriodicResult<f32>,
    state: OnceLock<State<f32>>,
    frozen: OnceLock<Frozen<Fields<f32>, f32>>,
}

impl Narrow {
    /// The converged bands as the float32 engine's state, formed once.
    fn state(&self, forming: &Mutex<()>) -> Result<&State<f32>> {
        let _forming = forming.lock().unwrap_or_else(|e| e.into_inner());
        if self.state.get().is_none() {
            let _ = self.state.set(state(&self.crystal, &self.result)?);
        }
        self.state
            .get()
            .ok_or_else(|| invalid("the engine's bands were not formed"))
    }

    /// The frozen output density at float32, formed once with `provider`.
    fn frozen(
        &self,
        forming: &Mutex<()>,
        ranks: Ranks<'_>,
        provider: &SetupDerivatives<'_, f32>,
    ) -> Result<&Frozen<Fields<f32>, f32>> {
        let state = self.state(forming)?;
        let _forming = forming.lock().unwrap_or_else(|e| e.into_inner());
        if self.frozen.get().is_none() {
            let frozen = freeze_on(provider, ranks, state, self.crystal.hubbard_hook())?;
            let _ = self.frozen.set(frozen);
        }
        self.frozen
            .get()
            .ok_or_else(|| invalid("the frozen state was not formed"))
    }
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
    projections: Lease,
    state: OnceLock<State>,
    frozen: OnceLock<Frozen<Fields>>,
    narrow: OnceLock<Narrow>,
    forming: Mutex<()>,
}

impl Drop for Response {
    fn drop(&mut self) {
        // What the engine formed holds handles on the tables too: they go first, so that the
        // tables can be given back to the crystal's cache as the last reader's.
        self.narrow.take();
        self.frozen.take();
        self.state.take();
    }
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
        let setup = Setup::new(c)?;
        let projections = c
            .response_tables
            .lease(&c.context, geometry_key(c, &setup)?);
        Ok(Self {
            setup,
            projections,
            state: OnceLock::new(),
            frozen: OnceLock::new(),
            narrow: OnceLock::new(),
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

    /// Whether this engine and `other` read the same geometry tables.
    #[doc(hidden)]
    pub fn shares_tables_with(&self, other: &Response) -> bool {
        Arc::ptr_eq(&self.projections.tables, &other.projections.tables)
    }

    /// The float32 crystal and result of `c` and `r`, narrowed once.
    fn narrow(&self, c: &Crystal, r: &PeriodicResult) -> Result<&Narrow> {
        let _forming = self.forming.lock().unwrap_or_else(|e| e.into_inner());
        if self.narrow.get().is_none() {
            let narrow = Narrow {
                crystal: c.converted::<f32>()?,
                result: r.converted::<f32>(&c.context)?,
                state: OnceLock::new(),
                frozen: OnceLock::new(),
            };
            let _ = self.narrow.set(narrow);
        }
        self.narrow
            .get()
            .ok_or_else(|| invalid("the float32 crystal was not formed"))
    }

    /// The forces of a float32 crystal in float32: the geometry stays the float64 setup, rounded
    /// once where the engine reads it, and every state, field and contraction is `f32`.
    fn breakdown_narrow(
        &self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
        group: Option<PointGroup>,
    ) -> Result<Breakdown> {
        let narrow = self.narrow(c, r)?;
        c.agree(ranks)?;
        let _stage = c.context.stage("crystal forces");
        self.with_provider_in(
            ranks,
            (c, r),
            (&narrow.crystal, &narrow.result),
            group,
            |provider| {
                check_request(&provider.layout().request, Derivative::Force)?;
                let frozen = narrow.frozen(&self.forming, ranks, provider)?;
                contract_forces_on(provider, ranks, frozen)
            },
        )
    }

    /// What the ties of the geometry to the SCF crystal measured (ion table, spin-orbit block)
    /// against their per-type gates, on the route the forces take: the diagnostic the float32
    /// force test prints next to the gates.
    #[doc(hidden)]
    pub fn ties(&self, c: &Crystal, r: &PeriodicResult) -> Result<Ties> {
        if runs_in_float32(c)? {
            let narrow = self.narrow(c, r)?;
            return self.with_provider_in(
                Ranks::whole(),
                (c, r),
                (&narrow.crystal, &narrow.result),
                None,
                |provider| Ok(provider.ties()),
            );
        }
        self.with_provider(Ranks::whole(), c, r, None, |provider| Ok(provider.ties()))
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
        self.with_provider_in(ranks, (c, r), (c, r), group, f)
    }

    /// [`Self::with_provider`] in the scalar `R` of `solved`, the crystal and result the provider
    /// is tied to: the setup reads `original` (the float64 crystal the geometry is rebuilt from)
    /// and `solved` is that crystal itself at float64 or its narrowing at float32.
    fn with_provider_in<R: PeriodicReal, T>(
        &self,
        ranks: Ranks<'_>,
        original: (&Crystal, &PeriodicResult),
        solved: (&Crystal<R>, &PeriodicResult<R>),
        group: Option<PointGroup>,
        f: impl FnOnce(&SetupDerivatives<'_, R>) -> Result<T>,
    ) -> Result<T>
    where
        Complex<R>: Scalar,
    {
        let ((c, r), (cr, rr)) = (original, solved);
        belongs(c, r)?;
        crate::scope::forces(cr)?;
        let _held = reserve_state(cr)?;
        let setup = &self.setup;
        let cores = setup.cores()?;
        let (so_projectors, so_couplings) = setup.spin_orbit(c)?;
        let mut provider = SetupDerivatives::new(
            &cr.context,
            setup.inputs(c, &cores),
            setup.layout(c),
            setup.operators().rounded::<R>(),
        )?
        .with_scf(cr, rr.options.clone())?
        .with_projections(self.projections.tables.clone());
        // The tables of a group are formed by all of its ranks together, at `prepare`.
        self.projections.tables.serve(ranks);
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
        if runs_in_float32(c)? {
            return self.breakdown_narrow(ranks, c, r, group);
        }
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
        self.stress_along(Ranks::whole(), c, r, own_group(c), None)
    }

    /// [`Response::stress`] of a crystal split across `ranks` (see [`Response::breakdown_on`]).
    pub fn stress_on(&self, ranks: Ranks<'_>, d: &Distributed, r: &SharedState) -> Result<Stress> {
        d.require_splittable(ranks)?;
        let c = d.crystal();
        self.stress_along(ranks, c, r.result(), own_group(c), None)
    }

    /// The stress of a float32 crystal in float32 (semilocal, meta-GGA, spinor, DFT+U): the
    /// strain provider and its frozen output density run on the narrowed crystal, the geometry
    /// stays float64 and is rounded once where the contraction reads it.
    fn stress_narrow(
        &self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
        group: Option<PointGroup>,
        entries: Option<Directions>,
    ) -> Result<Stress> {
        c.agree(ranks)?;
        belongs(c, r)?;
        let narrow = self.narrow(c, r)?;
        crate::scope::stress(&narrow.crystal)?;
        let _held = reserve_state(&narrow.crystal)?;
        let setup = &self.setup;
        let cores = setup.cores()?;
        let (so_projectors, so_couplings) = setup.spin_orbit(c)?;
        let spin_orbit = c.spinor.then_some(SpinOrbitInputs {
            projectors: &so_projectors,
            couplings: &so_couplings,
        });
        let state = narrow.state(&self.forming)?;
        let frozen = match narrow.frozen.get() {
            Some(frozen) => frozen,
            None => self.with_provider_in(
                ranks,
                (c, r),
                (&narrow.crystal, &narrow.result),
                None,
                |provider| narrow.frozen(&self.forming, ranks, provider),
            )?,
        };
        let reuse = Reuse {
            frozen: Some(frozen),
            projections: Some(self.projections.tables.clone()),
        };
        if c.screened_exchange()?.is_some() {
            // The hybrid keeps the directions the float64 route gives it.
            let entries = match entries {
                Some(entries) => Some(entries),
                None if crate::star::reduced(c) => Some(Directions::invariant(group.as_ref())?),
                None => None,
            };
            return crystal_stress_along(
                &c.context,
                setup.inputs(c, &cores),
                (setup.layout(c), setup.operators().rounded::<f32>()),
                &narrow.crystal,
                (&narrow.result.options, state),
                (spin_orbit, entries),
                reuse,
            );
        }
        let mut strain = crystal_strain_reusing_on(
            &c.context,
            ranks,
            setup.inputs(c, &cores),
            (setup.layout(c), setup.operators().rounded::<f32>()),
            &narrow.crystal,
            (&narrow.result.options, state),
            spin_orbit,
            reuse,
        )?;
        match entries {
            Some(entries) => strain.strain.set_directions(entries),
            None => strain.strain.set_point_group(group)?,
        }
        stress_on(&strain.strain, ranks, &strain.frozen)
    }

    fn stress_along(
        &self,
        ranks: Ranks<'_>,
        c: &Crystal,
        r: &PeriodicResult,
        group: Option<PointGroup>,
        entries: Option<Directions>,
    ) -> Result<Stress> {
        if runs_in_float32(c)? {
            return self.stress_narrow(ranks, c, r, group, entries);
        }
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
            frozen: Some(self.ensure_frozen(ranks, c, r)?),
            projections: Some(self.projections.tables.clone()),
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
    Response::new(c)?.stress_along(Ranks::whole(), c, r, group.clone(), None)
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
    )
}
