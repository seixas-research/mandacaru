//! The SCF state a crystal force reads: the public API over `solver.rs` that the engine and the
//! strain differencing need.
//!
//! * [`state_energy`]: band + electrostatic + xc + constant at FIXED density matrices (the energy
//!   of `PeriodicResult::matrices`, without the entropy), the quantity the force differences.
//! * [`output_fields`]: the potentials, channel potentials and reciprocal weights of the OUTPUT
//!   density of a set of density matrices (the traps of `solve()` are the engine's to close).
//! * [`rediagonalize`]: one more diagonalization with those fields, the Fermi level over the whole
//!   mesh and the occupations of the Mermin free energy, as the engine's [`Bands`]. A hybrid crystal
//!   is diagonalized with `-fraction K[D_out]` ([`exchange_operators`]): the eigenvalues, hence the
//!   energy-weighted density `W`, are those of the hybrid Hamiltonian.
//! * [`hybrid_state_energy`]: the same energy for a hybrid crystal, with its exact exchange and,
//!   when the crystal carries an active DFT+U table, `E_U` of the same density matrices.
//! * The crystals this engine does not differentiate are refused by [`crate::scope`].
//!
//! Eigenvalues are returned shifted by `Crystal::reference`, as `solve()` returns them; the
//! engine removes it again through `Layout::reference`. Occupations are per spin channel
//! (`0..=1`); the solver's own occupations carry the degeneracy.
use super::{ordered_sum, Bands, Matrix, Request};
use crate::{
    invalid, real::PeriodicReal, screened_exchange::ExxDivTreatment, solver, solver::Options,
    Crystal,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{
    archive::Scalar, fft::Fft3, storage::StoredMatrix, Buffer, Error, Real, Result,
};
use mandacaru_models::term::EnergySlot;
use mandacaru_models::{
    self as models, hubbard_request::check_crystal_case, hubbard_request::check_scope,
    hubbard_request::Use,
};
use num_complex::Complex;

/// The scope of an active DFT+U table on a screened hybrid for the consumer `scope`
/// ([`Use::CrystalForce`] or [`Use::CrystalStress`]): the table of
/// [`models::hubbard_request`] and the case its hybrid arm leaves out, which the setup and the
/// snapshot loader refuse by the same name (a spinor). Without an active table or a hybrid there
/// is nothing to refuse here: an inert table is the plain hybrid.
pub fn require_hubbard_hybrid_scope<R: Real>(c: &Crystal<R>, scope: Use) -> Result<()> {
    if c.hubbard.as_ref().is_some_and(|h| h.is_active()) && c.screened_exchange()?.is_some() {
        check_scope(&c.functional, c.precision.name(), scope)?;
        check_crystal_case(&c.functional, c.spinor)?;
    }
    Ok(())
}

/// Whether the crystal's mesh is reduced by space-group operations: it carries node
/// permutations or a k-point symmetrizer other than the identity.
pub fn is_reduced<R: Real>(c: &Crystal<R>) -> bool {
    let identity = c.qsym.as_slice().iter().enumerate().all(|(i, v)| {
        let want = if i / c.channels == i % c.channels {
            R::ONE
        } else {
            R::ZERO
        };
        (v - Complex::new(want, R::ZERO)).norm_sqr().report().sqrt() < 1e-12
    });
    !c.permutations.is_empty() || !identity
}

/// Whether a mesh reduced by space-group operations can be differentiated: the snapshot must
/// carry the operations (its `setup` block) to average the k-sum over. A time-reversal-symmetric
/// spin-orbit crystal is (it carries the charge alone, a scalar under the spin rotation); a
/// magnetic one is only with the magnetic group in the snapshot (else its moment would need the
/// spin rotation of every operation). A hybrid is:
/// its exact exchange rotates the states of the listed points, with the SU(2) factor of every
/// operation for a spinor ([`crate::star`]). The cause names what to do.
pub fn reduced_mesh<R: Real>(c: &Crystal<R>) -> std::result::Result<(), String> {
    if let Some(note) = &c.description_unavailable {
        return Err(format!(
            "a k mesh reduced by space-group symmetry whose symmetry operations are unavailable ({note})"
        ));
    }
    let has_magnetic_group = c.description.as_ref().is_some_and(|d| {
        d.point_group.is_some()
            && d.operations
                .as_ref()
                .and_then(|o| o.anti_unitary.as_ref())
                .is_some_and(|f| f.len() == c.permutations.len() && !c.permutations.is_empty())
    });
    let has_spatial_group = c.description.as_ref().is_some_and(|d| {
        d.point_group.is_some()
            && d.operations.as_ref().is_some_and(|o| {
                o.rotations.len() == c.permutations.len() && !c.permutations.is_empty()
            })
    });
    let needs_magnetic_group =
        c.hubbard.is_some() || super::is_hybrid(&request(c)).unwrap_or(false);
    if c.spinor
        && !c.time_reversal
        && !has_magnetic_group
        && (needs_magnetic_group || !has_spatial_group)
    {
        return Err(
            "a spin-orbit crystal on a k mesh reduced by space-group symmetry (it is magnetic: \
                    its magnetization would need the spin rotation of every operation; use \
                    symmetry=False)"
                .into(),
        );
    }
    match c.description.as_ref() {
        None => Err(
            "a k mesh reduced by space-group symmetry in a snapshot without the \
                     'setup' block (its symmetry operations): rebuild the crystal with this \
                     version, or use symmetry=False"
                .into(),
        ),
        Some(d) if d.point_group.is_none() => Err("a k mesh reduced by space-group symmetry \
                     whose 'setup' block lists no operations"
            .into()),
        Some(_) => Ok(()),
    }
}

/// The request the engine refuses by: what the crystal is.
pub fn request<R: Real>(c: &Crystal<R>) -> Request {
    Request {
        functional: c.functional.clone(),
        spinor: c.spinor,
    }
}

/// `E = band + electrostatic + xc + constant` (Hartree) of the density matrices `densities`
/// (`spin * nk + k`, `C f C^+` with the solver's occupations): `PeriodicResult::energy` for the
/// converged ones, with no entropy, including `E_U` of the same densities when the crystal
/// carries an active DFT+U table. Raises for a hybrid or a meta-GGA, whose energies have more
/// terms ([`hybrid_state_energy`] covers the hybrid).
pub fn state_energy(c: &Crystal, densities: &[StoredMatrix]) -> Result<f64> {
    let definition = models::functional(&c.functional)?;
    if definition.screened_exchange.is_some() || definition.requires_tau {
        return Err(Error::Unsupported(
            "state_energy covers the semilocal crystal without exact exchange or meta-GGA".into(),
        ));
    }
    if densities.len() != c.spins * c.points.len() {
        return Err(invalid("one density matrix per spin and k-point"));
    }
    let (rho, q) = solver::density(c, densities)?;
    let mut fft = mandacaru_math::fft::Fft3::new(&c.context, c.grid.index.shape())?;
    let mut terms = solver::energy_in(
        c,
        mandacaru_communications::Ranks::whole(),
        &mut fft,
        densities,
        rho.as_slice(),
        q.as_slice(),
        None,
    )?;
    terms.add(EnergySlot::Hubbard, hubbard_energy(c, densities)?);
    let (sphere_hartree, sphere_xc) = sphere_energies(c, densities)?;
    terms.add(EnergySlot::Hartree, sphere_hartree);
    terms.add(EnergySlot::Xc, sphere_xc);
    Ok(terms.total())
}

/// The sphere Hartree and exchange-correlation energies ([`crate::sphere_hartree`]) of the density
/// matrices `densities`, zero for a crystal without its setup block.
fn sphere_energies(c: &Crystal, densities: &[StoredMatrix]) -> Result<(f64, f64)> {
    Ok(c.sphere_terms(Ranks::whole(), densities)?
        .map_or((0.0, 0.0), |terms| (terms.hartree, terms.xc)))
}

/// `E_U` (Hartree) of the density matrices `densities`: the energy of the active DFT+U table, zero
/// without one (an inert table included).
fn hubbard_energy(c: &Crystal, densities: &[StoredMatrix]) -> Result<f64> {
    match &c.hubbard {
        Some(h) if h.is_active() => {
            let n = h.occupations(c, densities)?;
            h.energy(c, &n)
        }
        _ => Ok(0.0),
    }
}

/// `E = band + electrostatic + xc + exact exchange + constant` (Hartree) of a hybrid crystal, with
/// the divergence treatment of the SCF (`options.exxdiv_treatment`): the energy of the converged
/// `PeriodicResult::matrices`, with no entropy, plus `E_U` of the same densities when the crystal
/// carries an active DFT+U table (`E = E_hybrid[D] + E_U[n(D)]`).
pub fn hybrid_state_energy(
    c: &Crystal,
    densities: &[StoredMatrix],
    exxdiv: ExxDivTreatment,
) -> Result<f64> {
    let definition = models::functional(&c.functional)?;
    if definition.screened_exchange.is_none() || definition.requires_tau {
        return Err(Error::Unsupported(
            "hybrid_state_energy covers the hybrid crystal without meta-GGA".into(),
        ));
    }
    if densities.len() != c.spins * c.points.len() {
        return Err(invalid("one density matrix per spin and k-point"));
    }
    let (rho, q) = solver::density(c, densities)?;
    let mut fft = mandacaru_math::fft::Fft3::new(&c.context, c.grid.index.shape())?;
    let mut terms = solver::energy_in(
        c,
        mandacaru_communications::Ranks::whole(),
        &mut fft,
        densities,
        rho.as_slice(),
        q.as_slice(),
        None,
    )?;
    // The SCF's own sum: the exact exchange in the exchange-correlation slot.
    terms.add(EnergySlot::Xc, c.hybrid_exchange(densities, exxdiv)?.energy);
    terms.add(EnergySlot::Hubbard, hubbard_energy(c, densities)?);
    let (sphere_hartree, sphere_xc) = sphere_energies(c, densities)?;
    terms.add(EnergySlot::Hartree, sphere_hartree);
    terms.add(EnergySlot::Xc, sphere_xc);
    Ok(terms.total())
}

/// The exact-exchange matrices `K_s(k)` (`spin * nk + k`) of the density matrices `densities`,
/// the operators `-fraction K` is subtracted with in the Hamiltonian; empty for a semilocal
/// crystal.
pub fn exchange_operators<R: PeriodicReal>(
    c: &Crystal<R>,
    densities: &[StoredMatrix<R>],
    exxdiv: ExxDivTreatment,
) -> Result<Vec<Matrix<R>>>
where
    Complex<R>: Scalar,
{
    if c.screened_exchange()?.is_none() {
        return Ok(Vec::new());
    }
    Ok(c.hybrid_exchange(densities, exxdiv)?.operators)
}

/// The projector-space operators `O_s` (`p x p`, one per spin channel; a spinor's `2p x 2p`) of the
/// density matrices `densities`: the +U operators of the active shells and, for a crystal with its
/// setup block, the sphere Hartree operator ([`crate::sphere_hartree`]) added to each channel.
/// Empty when the crystal has neither.
pub fn hubbard_operators<R: PeriodicReal>(
    c: &Crystal<R>,
    densities: &[StoredMatrix<R>],
) -> Result<Vec<Matrix<R>>>
where
    Complex<R>: Scalar,
{
    hubbard_operators_on(c, Ranks::whole(), densities)
}

/// [`hubbard_operators`] of a crystal split across `ranks`: the density matrices of the points
/// other ranks own are placeholders, and the sphere operator reads the sum over all of them. A DFT+U
/// crystal does not split.
pub fn hubbard_operators_on<R: PeriodicReal>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    densities: &[StoredMatrix<R>],
) -> Result<Vec<Matrix<R>>>
where
    Complex<R>: Scalar,
{
    let mut operators = match &c.hubbard {
        Some(h) if h.is_active() => {
            if !ranks.is_whole() {
                return Err(Error::Unsupported(
                    "the force of a DFT+U crystal does not split its k-points across ranks".into(),
                ));
            }
            let n = h.occupations(c, densities)?;
            h.operators(c, &n)?
        }
        _ => Vec::new(),
    };
    if let Some(sphere) = c.sphere_terms(ranks, densities)? {
        add_sphere(c, &mut operators, &sphere.operators);
    }
    Ok(operators)
}

/// The sphere operator (`p x p`) added to every spin channel of `operators`, or made the only one
/// (`c.spins` copies) when there are none; into both spin blocks of a spinor's `2p x 2p` one.
fn add_sphere<R: PeriodicReal>(
    c: &Crystal<R>,
    operators: &mut Vec<Matrix<R>>,
    sphere: &[Matrix<R>],
) {
    let own = |s: usize| &sphere[s.min(sphere.len() - 1)];
    if operators.is_empty() {
        let channels = if c.spinor { 1 } else { c.spins };
        *operators = (0..channels)
            .map(|s| crate::sphere_hartree::lifted(c.spinor, c.p, own(s)))
            .collect();
        return;
    }
    for (s, operator) in operators.iter_mut().enumerate() {
        crate::sphere_hartree::add_to(operator, own(s));
    }
}

/// Per-(spin, k) projector-space operators `O_s(k)` (`[spin][k]`) of the density matrices
/// `densities`, as [`hubbard_operators`] with the orthonormalized +U projector's per-k form;
/// empty when the crystal has neither +U shells nor sphere terms.
pub fn hubbard_operators_per_k<R: PeriodicReal>(
    c: &Crystal<R>,
    densities: &[StoredMatrix<R>],
) -> Result<Vec<Vec<Matrix<R>>>>
where
    Complex<R>: Scalar,
{
    hubbard_operators_per_k_on(c, Ranks::whole(), densities)
}

/// [`hubbard_operators_per_k`] of a crystal split across `ranks`.
pub fn hubbard_operators_per_k_on<R: PeriodicReal>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    densities: &[StoredMatrix<R>],
) -> Result<Vec<Vec<Matrix<R>>>>
where
    Complex<R>: Scalar,
{
    let nk = c.points.len();
    let mut operators = match &c.hubbard {
        Some(h) if h.is_active() => {
            if !ranks.is_whole() {
                return Err(Error::Unsupported(
                    "the force of a DFT+U crystal does not split its k-points across ranks".into(),
                ));
            }
            let n = h.occupations(c, densities)?;
            h.operators_per_k(c, &n)?
        }
        _ => Vec::new(),
    };
    if let Some(sphere) = c.sphere_terms(ranks, densities)? {
        if operators.is_empty() {
            let channels = if c.spinor { 1 } else { c.spins };
            operators = (0..channels)
                .map(|s| {
                    let own = &sphere.operators[s.min(sphere.operators.len() - 1)];
                    vec![crate::sphere_hartree::lifted(c.spinor, c.p, own); nk]
                })
                .collect();
        } else {
            for (s, per_k) in operators.iter_mut().enumerate() {
                let own = &sphere.operators[s.min(sphere.operators.len() - 1)];
                for operator in per_k.iter_mut() {
                    crate::sphere_hartree::add_to(operator, own);
                }
            }
        }
    }
    Ok(operators)
}

/// The fields of an output density, on the mesh.
pub struct OutputFields<R: Real = f64> {
    /// `v_ee + v_xc` the basis sees, one block of `n` per spin channel.
    pub local: Buffer<R>,
    /// The channel potentials `m_a`.
    pub moments: Buffer<Complex<R>>,
    /// `v_xc` alone, spin-averaged (`(v_up + v_dn) / 2` of a polarized run): the potential the
    /// partial core is differentiated against. The core is split in halves between the spin
    /// densities, so `dE_xc / d core = 1/2 (v_up + v_dn)`; `v_up` alone would be wrong by the
    /// half difference of the two potentials. A spinor meta-GGA's is the frame's, before the
    /// unrotation ([`CoreSources`](super::super::fields::CoreSources)).
    pub xc: Buffer<R>,
    /// A meta-GGA's `dE_xc / d tau_core`, the spin average `(v_tau,up + v_tau,dn) / 2` of the
    /// frame's kinetic potentials (the core tau is split in halves between the spins, as the core
    /// density is); `None` for every other functional.
    pub core_kinetic: Option<Buffer<R>>,
    /// `K rho^* / V`, the reciprocal weights of the hats and ions.
    pub weights: Buffer<Complex<R>>,
    /// A meta-GGA's `v_tau = dE_xc / d tau`, one block of `n` per spin channel, evaluated on the
    /// output density's own `tau`; `None` for every other functional.
    pub kinetic: Option<Buffer<R>>,
}

/// The potentials of the density of `densities` with the channel moments `q`.
pub fn output_fields<R: PeriodicReal>(
    c: &Crystal<R>,
    densities: &[StoredMatrix<R>],
    q: &[Complex<R>],
) -> Result<OutputFields<R>>
where
    Complex<R>: Scalar,
{
    output_fields_on(c, Ranks::whole(), densities, q)
}

/// [`output_fields`] of a crystal split across `ranks`: `densities` holds the density matrices of
/// the points this rank owns, and the density on the grid is the sum over all of them, in the
/// order of the points ([`solver::density_on`]).
pub(crate) fn output_fields_on<R: PeriodicReal>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    densities: &[StoredMatrix<R>],
    q: &[Complex<R>],
) -> Result<OutputFields<R>>
where
    Complex<R>: Scalar,
{
    if c.solvent.is_some() {
        return Err(crate::Error::Unsupported(
            "analytical forces and stress with implicit solvation are not yet implemented; use single-point calculations".into(),
        ));
    }
    R::output_fields_on(c, ranks, densities, q)
}

/// [`output_fields_on`] in the scalar `R` of the crystal: every field on a grid transform of `R`.
pub(crate) fn output_fields_in<R: PeriodicReal>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    densities: &[StoredMatrix<R>],
    q: &[Complex<R>],
) -> Result<OutputFields<R>>
where
    Complex<R>: Scalar,
{
    let n = c.grid.index.points();
    let (rho, _) = solver::density_on(c, ranks, densities)?;
    let mut fft = Fft3::<R>::new(&c.context, c.grid.index.shape())?;
    // A meta-GGA is evaluated on the output density's own kinetic density, as the SCF does,
    // in the local potential and in the xc terms alike.
    let tau = if mandacaru_models::functional(&c.functional)?.requires_tau {
        Some(super::super::fields::kinetic_density(c, densities)?)
    } else {
        None
    };
    let tau = tau.as_ref().map(|t| t.as_slice());
    let terms = solver::exchange_correlation_in(c, &mut fft, rho.as_slice(), tau)?;
    let potential = solver::local_potential_in(
        c,
        &mut fft,
        rho.as_slice(),
        q,
        c.context.copy_slice(terms.potential.as_slice())?,
        terms
            .kinetic_potential
            .as_ref()
            .map(|v| c.context.copy_slice(v.as_slice()))
            .transpose()?,
    )?;
    // One block of `n` per field channel. The unpolarized partial core is differentiated against
    // the first `c.spins` blocks: the spin average of a collinear run, the Pauli charge channel
    // `dE / dn` of a spinor (the core sits in the charge and its kinetic density in `tau_0`; a
    // time-reversal crystal has that block only). The magnetization blocks never reach it.
    if terms.potential.as_slice().len() != c.field_channels() * n {
        return Err(invalid("one xc potential block per field channel"));
    }
    let spins = R::constant(c.spins as f64);
    let (xc, core_kinetic) = {
        let mut xc = c.context.allocate::<R>(n)?;
        for (k, to) in xc.as_mut_slice().iter_mut().enumerate() {
            *to = ordered_sum((0..c.spins).map(|s| terms.potential.as_slice()[s * n + k])) / spins;
        }
        let average = match terms.kinetic_potential.as_ref() {
            Some(v) => {
                let mut average = c.context.allocate::<R>(n)?;
                for (k, to) in average.as_mut_slice().iter_mut().enumerate() {
                    *to = ordered_sum((0..c.spins).map(|s| v.as_slice()[s * n + k])) / spins;
                }
                Some(average)
            }
            None => None,
        };
        (xc, average)
    };
    let mut total = c.context.allocate::<R>(n)?;
    for (k, to) in total.as_mut_slice().iter_mut().enumerate() {
        *to = ordered_sum((0..c.spins).map(|s| rho.as_slice()[s * n + k]));
    }
    let mut weights = solver::reciprocal_in(c, &mut fft, total.as_slice())?;
    solver::fields::weigh_by_coulomb(c, weights.as_mut_slice())?;
    Ok(OutputFields {
        local: potential.local,
        moments: potential.moments,
        xc,
        core_kinetic,
        weights,
        kinetic: terms.kinetic_potential,
    })
}

/// Diagonalizes every `(spin, k)` with `fields`, finds the Fermi level over the whole mesh and
/// returns the bands with their Mermin occupations (`bands[spin][k]`, all `m` of them; `2m` for a
/// spinor, whose single block holds both spin components).
///
/// `exchange` is [`exchange_operators`] of the density the fields come from: one `m x m` matrix per
/// `(spin, k)` for a hybrid crystal (a hybrid refuses an empty list, never a silent semilocal
/// Hamiltonian), empty otherwise.
///
/// `hubbard` is [`hubbard_operators`] of the density the fields come from: one `p x p` matrix per
/// spin channel for a DFT+U crystal, empty otherwise.
///
/// The returned bands hold `spins * nk * (16 m^2 + 16 m)` bytes (coefficients, eigenvalues,
/// occupations) outside the `Context`'s buffers; the caller that keeps them reserves that size
/// from the `Context` first (`SetupDerivatives::fields` does, before this call).
pub fn rediagonalize<R: PeriodicReal>(
    c: &Crystal<R>,
    fields: &OutputFields<R>,
    options: &Options,
    exchange: &[Matrix<R>],
    hubbard: &[Matrix<R>],
) -> Result<Vec<Vec<Bands<R>>>>
where
    Complex<R>: Scalar,
{
    let nk = c.points.len();
    let per_k: Vec<Vec<Matrix<R>>> = hubbard.iter().map(|o| vec![o.clone(); nk]).collect();
    rediagonalize_per_k(c, fields, options, exchange, &per_k)
}

/// [`rediagonalize`] with per-(spin, k) +U operators (`[spin][k]`) for `Projector::Orthonormal`.
pub fn rediagonalize_per_k<R: PeriodicReal>(
    c: &Crystal<R>,
    fields: &OutputFields<R>,
    options: &Options,
    exchange: &[Matrix<R>],
    hubbard: &[Vec<Matrix<R>>],
) -> Result<Vec<Vec<Bands<R>>>>
where
    Complex<R>: Scalar,
{
    rediagonalize_per_k_on(c, Ranks::whole(), fields, options, exchange, hubbard)
}

/// [`rediagonalize_per_k`] of a crystal split across `ranks`: every rank diagonalizes the points
/// it owns, the eigenvalues of all of them are gathered for the Fermi level, and the bands of the
/// points of other ranks are empty ([`Bands::elsewhere`]).
pub(crate) fn rediagonalize_per_k_on<R: PeriodicReal>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    fields: &OutputFields<R>,
    options: &Options,
    exchange: &[Matrix<R>],
    hubbard: &[Vec<Matrix<R>>],
) -> Result<Vec<Vec<Bands<R>>>>
where
    Complex<R>: Scalar,
{
    c.agree(ranks)?;
    let n = c.grid.index.points();
    let hybrid = c.screened_exchange()?.is_some();
    if exchange.len() != if hybrid { c.spins * c.points.len() } else { 0 } {
        return Err(invalid(
            "one exchange matrix per spin and k-point for a hybrid crystal, none otherwise",
        ));
    }
    let active_hubbard = c.hubbard.as_ref().is_some_and(|h| h.is_active());
    let projector_terms = active_hubbard || c.has_sphere();
    if hubbard.len() != if projector_terms { c.spins } else { 0 } {
        return Err(invalid(
            "one projector-space operator per spin channel for a crystal with DFT+U or sphere \
             terms, none otherwise",
        ));
    }
    // One task per spin channel and k-point (`s * nk + k`) on the k-point lanes, each the serial
    // diagonalization; the bands come back in that order, whatever the layout.
    let nk = c.points.len();
    if !ranks.is_whole() && (c.spinor || hybrid || active_hubbard) {
        return Err(mandacaru_math::Error::Unsupported(
            "only a scalar semilocal crystal re-diagonalizes on a group of ranks".into(),
        ));
    }
    // The tasks this rank owns, in the order of the whole crystal's.
    let owned_tasks: Vec<usize> = (0..c.spins)
        .flat_map(|s| c.share.points.clone().map(move |k| s * nk + k))
        .collect();
    let tasks = owned_tasks.len();
    let per_lane = mandacaru_math::product(&[c.m, c.m, 16, 4])?;
    let lane_count = c.context.fit_lanes(
        mandacaru_math::Level::Kpts,
        c.context.lanes(mandacaru_math::Level::Kpts, tasks),
        per_lane,
    )?;
    let mut lanes = vec![(); lane_count];
    let solved =
        c.context
            .map_tasks(mandacaru_math::Level::Kpts, &mut lanes, tasks, |_, task| {
                let idx = owned_tasks[task];
                let (s, k) = (idx / nk, idx % nk);
                // A spinor diagonalization takes every Pauli field channel at once, as `solve` does.
                let local = if c.spinor {
                    fields.local.as_slice()
                } else {
                    &fields.local.as_slice()[s * n..(s + 1) * n]
                };
                // A spinor's single spin block holds every Pauli channel of v_tau.
                let kinetic = fields.kinetic.as_ref().map(|v| {
                    if c.spinor {
                        v.as_slice()
                    } else {
                        &v.as_slice()[s * n..(s + 1) * n]
                    }
                });
                let (eps, coefficient, _, _) = solver::diagonalize_point(
                    c,
                    &c.points[k],
                    crate::terms::Potentials {
                        local,
                        moments: fields.moments.as_slice(),
                        kinetic,
                        hubbard: hubbard.get(s).and_then(|per_k| per_k.get(k)),
                        sphere: None,
                        exchange: exchange.get(idx),
                    },
                    solver::scalar::DiagOptions {
                        eigensolver: solver::Eigensolver::Direct,
                        switch_tolerance: 1e-2,
                        current_residual: 0.0,
                        previous_y: None,
                        irrep_projectors: None,
                    },
                    None,
                )?;
                Ok((eps, coefficient))
            })?;
    // The eigenvalues of every task for the Fermi level: this rank's own, and the other ranks'
    // gathered in the order of the whole crystal's.
    let mut eigenvalues: Vec<Vec<R>> = vec![Vec::new(); c.spins * nk];
    for (&idx, (eps, _)) in owned_tasks.iter().zip(&solved) {
        eigenvalues[idx] = eps.clone();
    }
    if !ranks.is_whole() {
        let bands = c.bands();
        let mut own = Vec::with_capacity(owned_tasks.len() * bands);
        for &idx in &owned_tasks {
            if eigenvalues[idx].len() != bands {
                return Err(invalid("a k-point returned the wrong number of bands"));
            }
            own.extend(eigenvalues[idx].iter().map(|x| x.report()));
        }
        let all = ranks.gather_sets(c.share.total, c.spins, bands, &own)?;
        for (idx, eps) in eigenvalues.iter_mut().enumerate() {
            if !c.share.owns(idx % nk) {
                *eps = all[idx * bands..(idx + 1) * bands]
                    .iter()
                    .map(|&x| R::constant(x))
                    .collect();
            }
        }
    }
    let (_, occupations, _) = crate::solver::compute_occupations(c, &eigenvalues, options)?;
    let deg = R::constant(c.degeneracy());
    let mut flat = solved.into_iter();
    (0..c.spins)
        .map(|s| {
            (0..c.points.len())
                .map(|k| {
                    if !c.share.owns(k) {
                        return Ok(Bands::elsewhere(c.m));
                    }
                    let (eps, coefficients): (Vec<R>, Matrix<R>) = flat
                        .next()
                        .ok_or_else(|| invalid("missing eigensystem entry for (s, k)"))?;
                    Ok(Bands {
                        occupations: occupations[s * c.points.len() + k]
                            .iter()
                            .map(|&f| f / deg)
                            .collect(),
                        eigenvalues: eps.iter().map(|e| *e + c.reference).collect(),
                        coefficients,
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect()
}

/// The density matrices `C (deg f) C^+` of engine bands, in the solver's layout and
/// normalization (`spin * nk + k`).
pub fn densities<R: PeriodicReal>(
    c: &Crystal<R>,
    bands: &[Vec<Bands<R>>],
) -> Result<Vec<StoredMatrix<R>>>
where
    Complex<R>: Scalar,
{
    // The points this rank does not own get no matrix below: a share that counts another list
    // would drop owned points without any other symptom.
    c.require_listed_share()?;
    if bands.len() != c.spins || bands.iter().any(|s| s.len() != c.points.len()) {
        return Err(invalid("one set of bands per spin and k-point"));
    }
    let degeneracy = Complex::new(R::constant(c.degeneracy()), R::ZERO);
    let nk = c.points.len();
    bands
        .iter()
        .flatten()
        .enumerate()
        .map(|(i, b)| {
            // The points of other ranks have no band and no density matrix.
            if c.share.owns(i % nk) {
                StoredMatrix::new(&c.context, b.density() * degeneracy, false)
            } else {
                StoredMatrix::new(&c.context, Matrix::<R>::zeros(0, 0), false)
            }
        })
        .collect()
}

impl<R: PeriodicReal> super::Hubbard<R> for Crystal<R>
where
    Complex<R>: Scalar,
{
    fn operators(&self, state: &super::State<R>) -> Result<Vec<Matrix<R>>> {
        self.operators_on(Ranks::whole(), state)
    }

    fn operators_on(&self, ranks: Ranks<'_>, state: &super::State<R>) -> Result<Vec<Matrix<R>>> {
        let densities = densities(self, &state.bands)?;
        hubbard_operators_on(self, ranks, &densities)
    }

    fn orthonormal(
        &self,
        input: &super::State<R>,
        bands_state: &super::State<R>,
    ) -> Result<Option<super::OrthonormalHubbard<R>>> {
        let Some(h) = self.hubbard.as_ref().filter(|h| {
            h.is_active() && h.projector == mandacaru_models::hubbard::Projector::Orthonormal
        }) else {
            return Ok(None);
        };
        let densities = densities(self, &input.bands)?;
        let n = h.occupations(self, &densities)?;
        let mut terms = h.orthonormal_gradient_terms(self, &n, bands_state)?;
        // The projector-space operator of the force is the +U operator in its orthonormal frame
        // plus the spheres' (raw layout, the same at every k-point): the sphere terms have no
        // metric derivative of their own.
        if let Some(sphere) = self.sphere_terms(Ranks::whole(), &densities)? {
            for (s, per_k) in terms.operators.iter_mut().enumerate() {
                let own = &sphere.operators[s.min(sphere.operators.len() - 1)];
                for operator in per_k.iter_mut() {
                    crate::sphere_hartree::add_to(operator, own);
                }
            }
        }
        Ok(Some(terms))
    }
}

impl<R: PeriodicReal> Crystal<R>
where
    Complex<R>: Scalar,
{
    /// The +U hook of this crystal, `None` when the crystal carries no active DFT+U. The hook is
    /// the operator `O_s` of the density of a state whatever the functional: a hybrid crystal's
    /// exact exchange is a separate operator of the same density
    /// ([`exchange_operators`]), so the provider re-diagonalizes with both and the hook adds
    /// nothing of its own to the exchange.
    pub fn hubbard_hook(&self) -> Option<&dyn super::Hubbard<R>> {
        if self.hubbard.as_ref().is_some_and(|h| h.is_active()) || self.has_sphere() {
            Some(self)
        } else {
            None
        }
    }
}
