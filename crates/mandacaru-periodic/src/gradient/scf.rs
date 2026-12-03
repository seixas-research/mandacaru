//! The SCF state a crystal force reads: the public API over `solver.rs` that the engine and the
//! strain differencing need.
//!
//! * [`state_energy`]: band + electrostatic + xc + constant at FIXED density matrices (the energy
//!   of `PeriodicResult::matrices`, without the entropy), the quantity CF-5 differences.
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
use super::{Bands, Matrix, Request};
use crate::{
    invalid, ranks::Ranks, screened_exchange::ExxDivTreatment, solver, solver::Options, spectrum,
    Crystal,
};
use mandacaru_math::{fft::Fft3, storage::StoredMatrix, Buffer, Error, Result, C64};
use mandacaru_models::term::EnergySlot;
use mandacaru_models::{
    self as models, hubbard_request::check_crystal_case, hubbard_request::check_scope,
    hubbard_request::Use,
};

/// The scope of an active DFT+U table on a screened hybrid for the consumer `scope`
/// ([`Use::CrystalForce`] or [`Use::CrystalStress`]): the table of
/// [`models::hubbard_request`] and the case its hybrid arm leaves out, which the setup and the
/// snapshot loader refuse by the same name (a spinor). Without an active table or a hybrid there
/// is nothing to refuse here: an inert table is the plain hybrid.
pub fn require_hubbard_hybrid_scope(c: &Crystal, scope: Use) -> Result<()> {
    if c.hubbard.as_ref().is_some_and(|h| h.is_active()) && c.screened_exchange()?.is_some() {
        check_scope(&c.functional, c.precision.name(), scope)?;
        check_crystal_case(&c.functional, c.spinor)?;
    }
    Ok(())
}

/// Whether the crystal's mesh is reduced by space-group operations: it carries node
/// permutations or a k-point symmetrizer other than the identity.
pub fn is_reduced(c: &Crystal) -> bool {
    let identity = c.qsym.as_slice().iter().enumerate().all(|(i, v)| {
        let want = if i / c.channels == i % c.channels {
            1.
        } else {
            0.
        };
        (v - C64::new(want, 0.)).norm() < 1e-12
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
pub fn reduced_mesh(c: &Crystal) -> std::result::Result<(), String> {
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
    if c.spinor && !c.time_reversal && !has_magnetic_group {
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
pub fn request(c: &Crystal) -> Request {
    Request {
        functional: c.functional.clone(),
        spinor: c.spinor,
        single_precision: c.precision.name() != "float64",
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
    let mut fft = Fft3::new(&c.context, c.grid.index.shape())?;
    let mut terms = solver::energy(c, &mut fft, densities, rho.as_slice(), q.as_slice(), None)?;
    terms.add(EnergySlot::Hubbard, hubbard_energy(c, densities)?);
    Ok(terms.total())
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
    let mut fft = Fft3::new(&c.context, c.grid.index.shape())?;
    let mut terms = solver::energy(c, &mut fft, densities, rho.as_slice(), q.as_slice(), None)?;
    // The SCF's own sum: the exact exchange in the exchange-correlation slot.
    terms.add(EnergySlot::Xc, c.hybrid_exchange(densities, exxdiv)?.energy);
    terms.add(EnergySlot::Hubbard, hubbard_energy(c, densities)?);
    Ok(terms.total())
}

/// The exact-exchange matrices `K_s(k)` (`spin * nk + k`) of the density matrices `densities`,
/// the operators `-fraction K` is subtracted with in the Hamiltonian; empty for a semilocal
/// crystal.
pub fn exchange_operators(
    c: &Crystal,
    densities: &[StoredMatrix],
    exxdiv: ExxDivTreatment,
) -> Result<Vec<Matrix>> {
    if c.screened_exchange()?.is_none() {
        return Ok(Vec::new());
    }
    Ok(c.hybrid_exchange(densities, exxdiv)?.operators)
}

/// The +U operators `O_s` (`p x p`, one per spin channel) of the density matrices `densities`;
/// empty when the crystal has no active +U shells.
pub fn hubbard_operators(c: &Crystal, densities: &[StoredMatrix]) -> Result<Vec<Matrix>> {
    match &c.hubbard {
        Some(h) if h.is_active() => {
            let n = h.occupations(c, densities)?;
            h.operators(c, &n)
        }
        _ => Ok(Vec::new()),
    }
}

/// Per-(spin, k) +U operators `O_s(k)` (`[spin][k]`) of the density matrices `densities`;
/// empty when the crystal has no active +U shells.
pub fn hubbard_operators_per_k(
    c: &Crystal,
    densities: &[StoredMatrix],
) -> Result<Vec<Vec<Matrix>>> {
    match &c.hubbard {
        Some(h) if h.is_active() => {
            let n = h.occupations(c, densities)?;
            h.operators_per_k(c, &n)
        }
        _ => Ok(Vec::new()),
    }
}

/// The fields of an output density, on the mesh.
pub struct OutputFields {
    /// `v_ee + v_xc` the basis sees, one block of `n` per spin channel.
    pub local: Buffer<f64>,
    /// The channel potentials `m_a`.
    pub moments: Buffer<C64>,
    /// `v_xc` alone, spin-averaged (`(v_up + v_dn) / 2` of a polarized run): the potential the
    /// partial core is differentiated against. The core is split in halves between the spin
    /// densities, so `dE_xc / d core = 1/2 (v_up + v_dn)`; `v_up` alone would be wrong by the
    /// half difference of the two potentials. A spinor meta-GGA's is the frame's, before the
    /// unrotation ([`CoreSources`](super::super::fields::CoreSources)).
    pub xc: Buffer<f64>,
    /// A meta-GGA's `dE_xc / d tau_core`, the spin average `(v_tau,up + v_tau,dn) / 2` of the
    /// frame's kinetic potentials (the core tau is split in halves between the spins, as the core
    /// density is); `None` for every other functional.
    pub core_kinetic: Option<Buffer<f64>>,
    /// `K rho^* / V`, the reciprocal weights of the hats and ions.
    pub weights: Buffer<C64>,
    /// A meta-GGA's `v_tau = dE_xc / d tau`, one block of `n` per spin channel, evaluated on the
    /// output density's own `tau`; `None` for every other functional.
    pub kinetic: Option<Buffer<f64>>,
}

/// The potentials of the density of `densities` with the channel moments `q`.
pub fn output_fields(c: &Crystal, densities: &[StoredMatrix], q: &[C64]) -> Result<OutputFields> {
    output_fields_on(c, Ranks::whole(), densities, q)
}

/// [`output_fields`] of a crystal split across `ranks`: `densities` holds the density matrices of
/// the points this rank owns, and the density on the grid is the sum over all of them, in the
/// order of the points ([`solver::density_on`]).
pub(crate) fn output_fields_on(
    c: &Crystal,
    ranks: Ranks<'_>,
    densities: &[StoredMatrix],
    q: &[C64],
) -> Result<OutputFields> {
    let n = c.grid.index.points();
    let (rho, _) = solver::density_on(c, ranks, densities)?;
    let mut fft = Fft3::new(&c.context, c.grid.index.shape())?;
    // A meta-GGA is evaluated on the output density's own kinetic density, as the SCF does,
    // in the local potential and in the xc terms alike.
    let tau = if mandacaru_models::functional(&c.functional)?.requires_tau {
        Some(super::super::fields::kinetic_density(c, densities)?)
    } else {
        None
    };
    let potential = solver::local_potential(
        c,
        &mut fft,
        rho.as_slice(),
        q,
        tau.as_ref().map(|t| t.as_slice()),
    )?;
    let terms = solver::exchange_correlation(
        c,
        &mut fft,
        rho.as_slice(),
        tau.as_ref().map(|t| t.as_slice()),
    )?;
    // One block of `n` per field channel. The unpolarized partial core is differentiated against
    // the first `c.spins` blocks: the spin average of a collinear run, the Pauli charge channel
    // `dE / dn` of a spinor (the core sits in the charge and its kinetic density in `tau_0`; a
    // time-reversal crystal has that block only). The magnetization blocks never reach it.
    if terms.potential.as_slice().len() != c.field_channels() * n {
        return Err(invalid("one xc potential block per field channel"));
    }
    let (xc, core_kinetic) = {
        let mut xc = c.context.allocate::<f64>(n)?;
        for (k, to) in xc.as_mut_slice().iter_mut().enumerate() {
            *to = (0..c.spins)
                .map(|s| terms.potential.as_slice()[s * n + k])
                .sum::<f64>()
                / c.spins as f64;
        }
        let average = match terms.kinetic_potential.as_ref() {
            Some(v) => {
                let mut average = c.context.allocate::<f64>(n)?;
                for (k, to) in average.as_mut_slice().iter_mut().enumerate() {
                    *to =
                        (0..c.spins).map(|s| v.as_slice()[s * n + k]).sum::<f64>() / c.spins as f64;
                }
                Some(average)
            }
            None => None,
        };
        (xc, average)
    };
    let mut total = c.context.allocate::<f64>(n)?;
    for (k, to) in total.as_mut_slice().iter_mut().enumerate() {
        *to = (0..c.spins).map(|s| rho.as_slice()[s * n + k]).sum();
    }
    let mut weights = solver::reciprocal(c, &mut fft, total.as_slice())?;
    let volume = n as f64 * c.grid.index.dv();
    for (w, kernel) in weights.as_mut_slice().iter_mut().zip(c.kernel.as_slice()) {
        *w = w.conj() * (kernel / volume);
    }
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
pub fn rediagonalize(
    c: &Crystal,
    fields: &OutputFields,
    options: &Options,
    exchange: &[Matrix],
    hubbard: &[Matrix],
) -> Result<Vec<Vec<Bands>>> {
    let nk = c.points.len();
    let per_k: Vec<Vec<Matrix>> = hubbard.iter().map(|o| vec![o.clone(); nk]).collect();
    rediagonalize_per_k(c, fields, options, exchange, &per_k)
}

/// [`rediagonalize`] with per-(spin, k) +U operators (`[spin][k]`) for `Projector::Orthonormal`.
pub fn rediagonalize_per_k(
    c: &Crystal,
    fields: &OutputFields,
    options: &Options,
    exchange: &[Matrix],
    hubbard: &[Vec<Matrix>],
) -> Result<Vec<Vec<Bands>>> {
    rediagonalize_per_k_on(c, Ranks::whole(), fields, options, exchange, hubbard)
}

/// [`rediagonalize_per_k`] of a crystal split across `ranks`: every rank diagonalizes the points
/// it owns, the eigenvalues of all of them are gathered for the Fermi level, and the bands of the
/// points of other ranks are empty ([`Bands::elsewhere`]).
pub(crate) fn rediagonalize_per_k_on(
    c: &Crystal,
    ranks: Ranks<'_>,
    fields: &OutputFields,
    options: &Options,
    exchange: &[Matrix],
    hubbard: &[Vec<Matrix>],
) -> Result<Vec<Vec<Bands>>> {
    ranks.agree(&c.share)?;
    let n = c.grid.index.points();
    let hybrid = c.screened_exchange()?.is_some();
    if exchange.len() != if hybrid { c.spins * c.points.len() } else { 0 } {
        return Err(invalid(
            "one exchange matrix per spin and k-point for a hybrid crystal, none otherwise",
        ));
    }
    let active_hubbard = c.hubbard.as_ref().is_some_and(|h| h.is_active());
    if hubbard.len() != if active_hubbard { c.spins } else { 0 } {
        return Err(invalid(
            "one Hubbard matrix per spin channel for a DFT+U crystal, none otherwise",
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
                let (eps, coefficient, _) = solver::diagonalize_with_exchange(
                    c,
                    &c.points[k],
                    local,
                    fields.moments.as_slice(),
                    kinetic,
                    hubbard.get(s).and_then(|per_k| per_k.get(k)),
                    exchange.get(idx),
                )?;
                Ok((eps, coefficient))
            })?;
    // The eigenvalues of every task for the Fermi level: this rank's own, and the other ranks'
    // gathered in the order of the whole crystal's.
    let mut eigenvalues: Vec<Vec<f64>> = vec![Vec::new(); c.spins * nk];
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
            own.extend_from_slice(&eigenvalues[idx]);
        }
        let all = ranks.gather_tasks(&c.share, c.spins, bands, &own)?;
        for (idx, eps) in eigenvalues.iter_mut().enumerate() {
            if !c.share.owns(idx % nk) {
                *eps = all[idx * bands..(idx + 1) * bands].to_vec();
            }
        }
    }
    let weights: Vec<f64> = (0..c.spins)
        .flat_map(|_| c.points.iter().map(|p| p.weight))
        .collect();
    let mu = spectrum::fermi(
        &eigenvalues,
        &weights,
        c.electrons,
        options.smearing,
        options.width,
        c.degeneracy(),
    )?;
    let mut flat = solved.into_iter();
    (0..c.spins)
        .map(|_| {
            (0..c.points.len())
                .map(|k| {
                    if !c.share.owns(k) {
                        return Ok(Bands::elsewhere(c.m));
                    }
                    let (eps, coefficients): (Vec<f64>, Matrix) = flat
                        .next()
                        .ok_or_else(|| invalid("missing eigensystem entry for (s, k)"))?;
                    Ok(Bands {
                        occupations: eps
                            .iter()
                            .map(|e| options.smearing.occupation((e - mu) / options.width))
                            .collect(),
                        eigenvalues: eps.iter().map(|e| e + c.reference).collect(),
                        coefficients,
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect()
}

/// The density matrices `C (deg f) C^+` of engine bands, in the solver's layout and
/// normalization (`spin * nk + k`).
pub fn densities(c: &Crystal, bands: &[Vec<Bands>]) -> Result<Vec<StoredMatrix>> {
    if bands.len() != c.spins || bands.iter().any(|s| s.len() != c.points.len()) {
        return Err(invalid("one set of bands per spin and k-point"));
    }
    let degeneracy = C64::new(c.degeneracy(), 0.);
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
                StoredMatrix::new(&c.context, Matrix::zeros(0, 0), false)
            }
        })
        .collect()
}

impl super::Hubbard for Crystal {
    fn operators(&self, state: &super::State) -> Result<Vec<Matrix>> {
        let densities = densities(self, &state.bands)?;
        hubbard_operators(self, &densities)
    }

    fn orthonormal(
        &self,
        input: &super::State,
        bands_state: &super::State,
    ) -> Result<Option<super::OrthonormalHubbard>> {
        let Some(h) = self.hubbard.as_ref().filter(|h| {
            h.is_active() && h.projector == mandacaru_models::hubbard::Projector::Orthonormal
        }) else {
            return Ok(None);
        };
        let densities = densities(self, &input.bands)?;
        let n = h.occupations(self, &densities)?;
        Ok(Some(h.orthonormal_gradient_terms(self, &n, bands_state)?))
    }
}

impl Crystal {
    /// The +U hook of this crystal, `None` when the crystal carries no active DFT+U. The hook is
    /// the operator `O_s` of the density of a state whatever the functional: a hybrid crystal's
    /// exact exchange is a separate operator of the same density
    /// ([`exchange_operators`]), so the provider re-diagonalizes with both and the hook adds
    /// nothing of its own to the exchange.
    pub fn hubbard_hook(&self) -> Option<&dyn super::Hubbard> {
        if self.hubbard.as_ref().is_some_and(|h| h.is_active()) {
            Some(self)
        } else {
            None
        }
    }
}
