//! Real-time propagation of a crystal in the velocity gauge.
//!
//! A spatially uniform vector potential `A(t) = A_0 s(t) e` (`A = A_phys / c`, a momentum in
//! Bohr^-1) enters the fixed-basis Hamiltonian of every k-point (formulation F1):
//! `H_o(k; A) = L^dagger H(k)[D] L + A . P_o(k) + (A^2 / 2) 1`, with `P_o = L^dagger P L` the
//! momentum of the Bloch basis functions ([`super::momentum::basis_momenta`]: the exact
//! derivative of the SCF's own kinetic matrix plus the PAW one-center momentum) and `L` the
//! Loewdin frame of the SCF. The occupied orbitals `C_k(t)` of every spin channel and k-point are
//! propagated by `math::propagator` (ETRS by default) and the macroscopic
//! current density is `j(t) = -(1 / Omega) sum_{s,k} w_k tr[D_o (P_o + A 1)]` (electron charge
//! `-1`; `D_o` carries the band degeneracy), `-(1 / Omega) dE / dA` at fixed `D` (with a
//! meta-GGA's partial core, plus the exchange-correlation current below).
//!
//! **The mesh is rebuilt, never the SCF's.** A uniform `A` breaks time reversal and every
//! operation that moves `e`; the SCF's symmetrization would project the response out without an
//! error. The propagation therefore builds its own setup from the SCF's recipe
//! and starts each k-point from the converged potential of the SCF; no SCF code runs with a
//! symmetrizer. The whole mesh is closed under `-k` (checked) and has uniform weights.
//!
//! **The little group of the field** reduces that mesh when the SCF itself used symmetry
//! (`Request::reduce`, on by default). The kicked Hamiltonian `H(k; A)` with `A` along `e` is
//! invariant under every unitary space-group operation with `R e = e`, which maps `k` to `R k` and
//! carries the evolved density matrix with it, so the propagation keeps one k-point per star of
//! that group (a cubic cell with `e = z`: the 8 operations of C4v). Time reversal is no symmetry
//! of a kick: it turns the evolution backward, so `T g` is dropped whatever `R e` is, and the
//! mesh is not halved by `k -> -k`. The setup of the run
//! ([`create_setup_in_field`](super::super::setup::parse::create_setup_in_field)) keeps only
//! those operations, so the density, the multipoles and the potentials are symmetrized
//! with them ([`sym_spin_fields`]) exactly as the SCF does, and the vector sums over k (the
//! paramagnetic momentum, whose part along `e` is the stars' sum itself) are completed by
//! `(1/|G|) sum R v` ([`sym_vector`]). The observable along `e` is the whole-mesh one up to
//! round-off. The band sum of the diamagnetic balance is taken on the same stars
//! ([`Prepared::band_stars`], one pass of the SCF's potential at each): its scalars are the
//! stars' sums, and its vector `N_dia e` is completed by the same group average. A run stays on
//! the whole mesh, and says why ([`CrystalRealTime::whole_because`]), only when the SCF used no
//! symmetry (it may hold a broken symmetry the group would project out;
//! `symmetry="time_reversal"` is one of these, and the reason says so) or `Request::mesh` is
//! not the SCF's mesh (the group of another mesh may hold operations the SCF's own mesh
//! dropped). `direction="all"` prepares each axis on its own mesh.
//!
//! **A spinor crystal** is reduced by the same unitary operations. Its charge is a scalar and
//! its magnetization (a magnetic crystal's, four Pauli channels) an axial vector that an
//! operation maps by `det(R) R`; both are completed where the spinor density is built
//! (`spinor::density` through `sym_field` and `sym_pauli_fields`), the potentials
//! likewise, and the spin-orbit term is the same at every k. The SU(2) lift of an operation
//! acts on the states, which the sums over k read only through the grid fields and the current
//! (none of which needs the lift) and, with DFT+U, through the shell occupations: a spinor
//! shell's `(2(2l+1))^2` occupation matrix is completed with the lift against the orbital table
//! (`Averager::apply_spinor`), whose sense only a spin-orbit crystal can tell apart.
//! The anti-unitary operations of a magnetic group are dropped like time reversal, so
//! the group of the field is the unitary part of the SCF's magnetic group with `R e = e`; the
//! setup takes the SCF's moment directions for it.
//!
//! **`formulation="moved"`** propagates the bands field-free on the mesh shifted by the field,
//! `k + A e`. An operation with `R e = e` maps `k + A e` to `R k + A e`, so the shifted mesh has
//! the stars of the unshifted one: the run lists the same representatives, with the same weights
//! and operations, shifted ([`create_setup_in_field`](super::super::setup::parse::create_setup_in_field)
//! takes the shift), and the static current of the moved basis, the one vector it sums over k,
//! is completed by the group average like the momentum.
//!
//! **DFT+U and a meta-GGA** are reduced the same way, with what each adds to the k sums
//! completed by the same operations and no time reversal. The shell occupations of every build
//! are the complex Hermitian sum over the stars (their imaginary part is what a current-carrying
//! shell responds with), completed by `n^a <- (1/|G|) sum_g T_g n^{g(a)} T_g^dagger`
//! ([`Averager::in_field`]), so the +U operator and its energy are those of the whole mesh. The
//! current density `j` of a meta-GGA, which `tau~`, the `|j|^2` term of the potential, `F^j` and
//! the exchange-correlation current read point by point, is a polar vector field that the star
//! sum leaves incomplete: it is completed by `(1/|G|) sum_g R_g^T j(g r)`
//! ([`sym_polar_fields`]) before they read it, as `tau` is by [`sym_spin_fields`]. The static
//! response `N_dia e` measured at a fixed field builds its Fock matrices through the same
//! routes, so it is the whole mesh's.
//!
//! **The diamagnetic balance.** In a finite basis the static paramagnetic
//! response `N_dia` (the band sum of [`super::momentum::transitions`]) does not cancel the
//! diamagnetic `N`, and a kick leaves a constant current `-A_0 (N - N_dia) / Omega`. The run
//! reports `N`, `N_dia` and the deficit, and `corrected` is the current along `e` with it
//! removed, `j + A (N - N_dia) / Omega`. The band sum is exact for the static part of a
//! density-only kernel only; DFT+U (through its shell occupations) and a meta-GGA (through the
//! current term of `tau~`) respond to `Im D`, so with the adiabatic or Hartree kernel their `N_dia e` is
//! measured first by self-consistency at a static `+-A_0` (cross-checked by
//! two adiabatic ramps) and the correction uses that.
//!
//! The kernels: the functional's own (`Adiabatic`), the exchange-correlation potential frozen at
//! the ground state (`Hartree`: TD-Hartree, the linear response of the functional the SCF
//! minimizes, whose PAW one-center terms are frozen at the reference atoms; the frequency tensor
//! of `optics::dielectric` is the random-phase approximation on the complete pair densities, with
//! the on-site remainder, and the two agree only without that remainder,
//! `periodic_realtime_hubbard.rs`), or the whole Hamiltonian frozen (`Independent`).
//!
//! **A meta-GGA reads the gauge-invariant `tau~ = tau - |j|^2 / (2 n)`**: `j` is the current of the propagated Bloch orbitals, from their Bloch
//! gradients, and the Fock matrix gains `v_tau |u|^2 / (2 n^2)` in the local potential and the
//! imaginary-antisymmetric `F^j` of `u`, so it stays the derivative of the energy. In the field
//! `A` the fixed basis's gradients carry no `A`, so `tau` and `j` are made kinetic,
//! `tau + A . j + n_v A^2 / 2` and `j + n_v A`, and `u = j - n A` (`n` with half the partial
//! core): the core carries no current, as after a length kick, and `tau~` keeps its share
//! `(1 - n_v / n)(A . j + n_v A^2 / 2)`. The energy then depends on `A` through `tau~` too, so the
//! current `-(1 / Omega) dE / dA` carries the exchange-correlation term
//! `dE_xc / dA = sum_s int v_tau,s (1 - n_v,s / n_s) j_s` (`j_s` kinetic), zero without a partial
//! core: the run's current and the static field's trace both read it.
//!
//! Refused: hybrids, a meta-GGA with
//! `formulation="moved"` or `kernel="hartree"`, `formulation="moved"` with a time-dependent `A`,
//! metals and fractional occupations, a mesh not closed under
//! `-k`, and a snapshot without a setup recipe. DFT+U is not refused with `formulation="moved"`
//! or `kernel="hartree"`: `periodic_realtime_hubbard.rs` gates the Hartree run against the linear
//! response of the pair densities of the self-consistent field (`dielectric_without_remainders`)
//! and the moved run's first moment for its independence of the kick strength and, as a ratio to
//! the fixed one, of U, besides the energy drift of `periodic_realtime.rs`.
use super::{
    super::{
        bloch_mesh::{MeshIndex, Sampler},
        fields::{bloch_gradients, complete_spinor_kinetic, sym_polar_fields, sym_spinor_currents},
        hubbard_symmetry::Averager,
        invalid,
        real::PeriodicReal,
        setup::{
            parse::{create_setup, create_setup_in_field},
            pulay::Mesh,
            PeriodicSetup,
        },
        solver::{
            density, diagonalize_with_exchange, energy_in, exchange_correlation_in,
            local_potential_in, star_average, sym_spin_fields, sym_vector,
        },
        spinor::lowdin_block,
        wannier::sampling::Frame,
        Crystal, KPoint, PeriodicResult,
    },
    dielectric::read_block,
    momentum::{
        basis_momenta_with_operators, check_inversion_closed, hubbard_operator, kinetic_potential,
        one_center_momentum, transitions_formed, Stars, VelocityOperators,
    },
};
use mandacaru_math::{
    archive::Scalar, fft::Fft3, gemm::complex_product, linalg::eigen, product, propagator::Channel,
    propagator::Evaluation, propagator::FockMap, propagator::Options, propagator::Propagator,
    propagator::Scheme, storage::MatrixSource, storage::Precision, storage::StoredMatrix, Buffer,
    Error, Level, Real, Result,
};
use mandacaru_models::realtime::Kernel;
use mandacaru_models::term::EnergySlot;
use nalgebra::DMatrix;
use num_complex::Complex;

/// A matrix of the scalar `R` the crystal is propagated in.
type Matrix<R = f64> = DMatrix<Complex<R>>;

/// How the vector potential enters the static LCAO basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Formulation {
    /// F1: the basis stays at `k` and `A . P + A^2 / 2` enters the Hamiltonian; the velocity
    /// form, any `A(t)`.
    Fixed,
    /// F2: the gauge transform `exp(i A . r)` moves the occupied bands into the Bloch basis at
    /// `k + A`, where they evolve field-free; the current is `-(1/Omega) sum w tr[D P(k + A)]`. A
    /// constant `A` only (a kick); the length form of the intra-atomic position.
    Moved,
}
impl Formulation {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "fixed" => Ok(Self::Fixed),
            "moved" => Ok(Self::Moved),
            _ => Err(invalid(format!(
                "unknown formulation {name:?}; expected 'fixed' or 'moved'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Moved => "moved",
        }
    }
}

/// The time profile `s(t)` of `A(t) = A_0 s(t) e`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Field {
    /// `s = 1` for `t >= 0`: the electric field `-A_0 delta(t) e` (the `t = 0` sample is `0+`).
    Kick,
    /// `s = sin^2(pi t / 2 T)` up to `T = duration`, then 1: the adiabatic switch-on of a static
    /// `A` and a smooth pulse for the power balance.
    Ramp { duration: f64 },
}
impl Field {
    pub fn profile(self, time: f64) -> f64 {
        match self {
            Self::Kick => 1.,
            Self::Ramp { duration } => {
                if time >= duration {
                    1.
                } else if time <= 0. {
                    0.
                } else {
                    (std::f64::consts::FRAC_PI_2 * time / duration)
                        .sin()
                        .powi(2)
                }
            }
        }
    }
    /// `ds / dt`.
    pub fn rate(self, time: f64) -> f64 {
        match self {
            Self::Kick => 0.,
            Self::Ramp { duration } => {
                if time <= 0. || time >= duration {
                    0.
                } else {
                    let x = std::f64::consts::PI * time / duration;
                    std::f64::consts::FRAC_PI_2 / duration * x.sin()
                }
            }
        }
    }
}

/// A crystal run, in atomic units.
#[derive(Clone, Debug)]
pub struct Request {
    pub direction: [f64; 3],
    /// `A_0`, Bohr^-1.
    pub strength: f64,
    pub field: Field,
    pub kernel: Kernel,
    pub formulation: Formulation,
    pub scheme: Scheme,
    pub time_step: f64,
    pub steps: usize,
    /// The ETRS corrector tolerance at the default kick, scaled with the kick as for a molecule.
    pub corrector_tolerance: f64,
    pub max_corrector_iterations: usize,
    /// The largest energy deviation after a kick, in kick energies; `None` checks nothing. A
    /// ramp changes the energy by design and is never checked.
    pub max_energy_drift: Option<f64>,
    /// The Gamma-anchored propagation mesh; `None` takes the SCF's mesh, whole.
    pub mesh: Option<[usize; 3]>,
    /// The static response `N_dia e` the correction uses when known (a run along the same
    /// direction measured it); `None` reads the band sum, or measures it by self-consistency at a
    /// static field for a kernel with an `Im D` channel.
    pub statics: Option<[f64; 3]>,
    /// Reduce the mesh to the stars of the field's little group (module documentation) when the
    /// run allows it; `false` propagates the whole mesh. No calculator option sets it: it is the
    /// whole-mesh oracle the tests hold the reduced run to, from the same SCF state (the traces
    /// agree to round-off, which a second, symmetry-free SCF would only match to its own
    /// tolerance).
    pub reduce: bool,
}
impl Request {
    /// The molecular defaults: ETRS, 1e-6 at the default kick, 8 iterations, a drift of
    /// at most 0.05 kick energies; a kick on the SCF's mesh with the adiabatic kernel.
    pub fn new(direction: [f64; 3], strength: f64, time_step: f64, steps: usize) -> Self {
        Self {
            direction,
            strength,
            field: Field::Kick,
            kernel: Kernel::Adiabatic,
            formulation: Formulation::Fixed,
            scheme: Scheme::Etrs,
            time_step,
            steps,
            corrector_tolerance: 1e-6,
            max_corrector_iterations: 8,
            max_energy_drift: Some(0.05),
            mesh: None,
            statics: None,
            reduce: true,
        }
    }
    /// [`Request::new`] from user units (`atomic`: already atomic): `strength` in 1/Angstrom,
    /// `time_step` and `duration` in femtoseconds, as the molecular request
    /// (`models::realtime::Request::from_user_units`, which owns the step count rule).
    pub fn from_user_units(
        direction: [f64; 3],
        strength: f64,
        time_step: f64,
        duration: f64,
        atomic: bool,
    ) -> Result<Self> {
        let user = mandacaru_models::realtime::Request::from_user_units(
            direction, strength, time_step, duration, atomic,
        )?;
        Ok(Self::new(
            direction,
            user.strength,
            user.time_step,
            user.steps,
        ))
    }
    /// The tolerance the run applies: `corrector_tolerance x abs(strength) / default_strength()`.
    pub fn effective_corrector_tolerance(&self) -> f64 {
        self.corrector_tolerance * self.strength.abs()
            / mandacaru_models::realtime::default_strength()
    }
}

/// Refuses the molecular options a crystal does not take: a crystal is kicked by a uniform
/// vector potential (`kick="density"`) in the velocity gauge (`gauge` `None` or `"velocity"`);
/// the position operator of a crystal is not periodic.
pub fn check_options(kick: &str, gauge: Option<&str>) -> Result<()> {
    if kick != "density" {
        return Err(invalid(format!(
            "a crystal takes kick='density' only (a vector-potential kick), not {kick:?}"
        )));
    }
    if let Some(gauge) = gauge.filter(|g| *g != "velocity") {
        return Err(invalid(format!(
            "a crystal runs in the velocity gauge: gauge must be None or 'velocity', not \
             {gauge:?} (the position operator of a crystal is not periodic)"
        )));
    }
    Ok(())
}

/// The trajectory of a crystal run and its record.
#[derive(Clone, Debug)]
pub struct CrystalRealTime {
    /// The scalar the propagation ran in: every matrix, density, field and sum of the run is of
    /// it, and only the report (this record) is carried to `f64`.
    pub precision: Precision,
    pub times: Vec<f64>,
    /// `j(t) = -(1 / Omega) dE / dA` at fixed `D`, the macroscopic current density (Cartesian,
    /// e / (Bohr^2 a.u. of time)): with a meta-GGA's partial core it carries the
    /// exchange-correlation current (module documentation).
    pub current: Vec<[f64; 3]>,
    /// `e . j(t)`.
    pub along: Vec<f64>,
    /// `e . j(t) + A(t) (N - N_dia) / Omega`: the current without the basis's static deficit.
    pub corrected: Vec<f64>,
    /// `j(t) + A(t) (N e - N_dia e) / Omega` along the three axes (F2: `j(t)` without the moved
    /// basis's static current): `e .` of it is `corrected`; a kick along each axis gives the
    /// tensor of [`propagate_axes`].
    pub corrected_current: Vec<[f64; 3]>,
    /// `A(t) . e`, Bohr^-1.
    pub vector_potential: Vec<f64>,
    pub energy: Vec<f64>,
    pub norm_error: Vec<f64>,
    pub ground_energy: f64,
    /// `E(0+) - E_ground` (a kick; `N A_0^2 / 2` for a ground state without current, plus a
    /// meta-GGA's partial-core share of `tau~`).
    pub kick_energy: f64,
    pub energy_drift: f64,
    /// `W = e_max - e_min` of the matrices at `t = 0`, the largest over the run, and `dt W`.
    pub width: f64,
    pub largest_width: f64,
    pub step_width: f64,
    pub worst_norm_error: f64,
    pub corrector_tolerance: f64,
    /// The share of the bare band sum `N_dia` carried by transitions above `pi / dt`.
    pub aliased_weight: f64,
    pub builds: usize,
    pub corrector_iterations: usize,
    /// The valence electrons of the cell, the band sum along `e` and their difference.
    pub electrons: f64,
    pub diamagnetic: f64,
    pub deficit: f64,
    /// The column `N_dia e` of the static paramagnetic response, and whether it was measured by
    /// self-consistency at a static field ([`Prepared::static_response`]; DFT+U and meta-GGAs,
    /// whose kernels respond to `Im D`) instead of read from the band sum
    /// `band_sum` (a density-only kernel).
    pub diamagnetic_vector: [f64; 3],
    pub self_consistent: bool,
    pub band_sum: f64,
    /// The largest anti-Hermitian residual of `P` before Hermitization.
    pub momentum_residual: f64,
    /// The cell volume (Bohr^3), the propagation mesh and the k-points it was propagated on.
    pub volume: f64,
    pub mesh: [usize; 3],
    pub kpoints: usize,
    /// The whole mesh's k count, the operations of the field's little group the run symmetrizes
    /// with (1 on a whole mesh), and, for a whole mesh, why the run is not reduced.
    pub kpoints_whole: usize,
    pub operations: usize,
    pub whole_because: Option<&'static str>,
    /// The largest change of the `t = 0` density over the SCF's, per grid point.
    pub initial_density_change: f64,
    pub formulation: Formulation,
    /// F2: the static current density of the moved basis's ground state along `e` (removed from
    /// `corrected`) and the transfer's departure from orthonormality; F1: zero.
    pub static_current: f64,
    pub transfer_defect: f64,
}

fn unit(direction: [f64; 3]) -> Result<[f64; 3]> {
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm == 0. {
        return Err(invalid("the direction must be a finite nonzero vector"));
    }
    Ok(direction.map(|v| v / norm))
}

/// The units of the scalar's rounding that the stationarity gate `1e-5` of a start is raised by
/// (the occupied bands of the start's own Hamiltonian against the SCF potential's): none at
/// float64.
const STATIONARITY_UNITS: u32 = 512;

/// The refusals of the module documentation that a crystal decides by itself.
fn check_crystal<R: PeriodicReal>(_crystal: &Crystal<R>, _setup: &PeriodicSetup) -> Result<()> {
    Ok(())
}

/// The occupied bands of each spin channel of an insulating SCF: every occupation is 0 or the
/// band degeneracy (to 1e-6), with the same count at every k-point.
/// For insulators, every band has occupation `0` or `degeneracy` with the same count at every k-point.
/// For metals / fractional occupations (`is_metal = true`), returns the highest partially-occupied
/// band count per spin channel so `Channel` propagates with exact fractional `occupations`.
fn occupied_bands<R: PeriodicReal>(
    crystal: &Crystal<R>,
    state: &PeriodicResult<R>,
) -> Result<(Vec<usize>, bool)> {
    let degeneracy = crystal.degeneracy();
    let nk = crystal.points.len();
    let mut out = vec![];
    let mut is_metal = false;
    for s in 0..crystal.spins {
        let mut max_occ = 0usize;
        let mut first_count: Option<usize> = None;
        for k in 0..nk {
            let occupations = &state.occupations[s * nk + k];
            let mut here = 0;
            for (b, f) in occupations.iter().map(|f| f.report()).enumerate() {
                if f > 1e-8 {
                    here = b + 1;
                    if (f - degeneracy).abs() > 1e-6 {
                        is_metal = true;
                    }
                }
            }
            if let Some(prev) = first_count {
                if prev != here {
                    is_metal = true;
                }
            } else {
                first_count = Some(here);
            }
            max_occ = max_occ.max(here);
        }
        out.push(max_occ.max(1));
    }
    Ok((out, is_metal))
}

/// The Gamma-anchored mesh the SCF's k-points were made from: the recipe's Monkhorst-Pack mesh
/// (Gamma-centered only), or an explicit whole list on uniform weights.
pub fn scf_mesh(setup: &PeriodicSetup) -> Result<[usize; 3]> {
    let recipe = setup.recipe.as_ref().ok_or_else(|| {
        Error::Unsupported(
            "real-time propagation needs the crystal's setup recipe; a snapshot without one \
             cannot rebuild its mesh"
                .into(),
        )
    })?;
    if let Some((size, gamma)) = recipe.mesh {
        if !gamma && size.iter().any(|n| n % 2 == 0) {
            return Err(invalid(
                "the SCF used a shifted Monkhorst-Pack mesh; pass kpts for the propagation mesh \
                 (Gamma-anchored, closed under k -> -k)",
            ));
        }
        return Ok(size);
    }
    let points = &setup.kpoints_frac;
    let size: [usize; 3] = std::array::from_fn(|a| {
        let mut values: Vec<f64> = points.iter().map(|k| k[a] - k[a].floor()).collect();
        values.sort_by(f64::total_cmp);
        values.dedup_by(|x, y| (*x - *y).abs() < 1e-9);
        values.len()
    });
    let whole = size.iter().product::<usize>() == points.len()
        && setup
            .weights
            .iter()
            .all(|w| (w - 1. / points.len() as f64).abs() < 1e-12);
    if !whole {
        return Err(invalid(
            "the SCF's explicit k-points are not a whole uniform mesh; pass kpts for the \
             propagation mesh",
        ));
    }
    Ok(size)
}

/// Why a run of `request` on the SCF `sampler` holds stays on the whole mesh, or `None` when the
/// little group of the field may reduce it (module documentation). The one eligibility rule: a
/// run is reduced only where every sum over k that the reduction replaces by a sum over stars is
/// either a scalar field of the grid (symmetrized there with the same operations), a magnetization
/// (a spinor crystal's axial vector, `sym_pauli_fields`), a polar vector field or a spinor's
/// spin-current tensor ([`sym_polar_fields`], [`sym_spinor_currents`]), the shell occupations of
/// DFT+U ([`Averager::in_field`]) or a vector (symmetrized by [`sym_vector`]). Every such sum
/// is completed, so what stays whole is a property of the SCF and the mesh, not of the model.
pub fn whole_because<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    request: &Request,
) -> Option<&'static str> {
    if !request.reduce {
        return Some("the reduction was switched off");
    }
    let recipe = sampler.setup.recipe.as_ref();
    if !recipe.is_some_and(|r| r.symmetry) {
        // `symmetry="time_reversal"` keeps no operation either: it pairs `k` with `-k`, which a
        // kick turns backward, so the run lists the whole mesh.
        return Some(if recipe.is_some_and(|r| r.collinear.time_reversal) {
            "the SCF used no symmetry, only time reversal pairing k with -k, which a kick breaks"
        } else {
            "the SCF used no symmetry"
        });
    }
    // The SCF kept the operations its own mesh carries; the little group of another mesh may
    // hold operations the SCF's state does not have, and symmetrizing with them would project it.
    if request
        .mesh
        .is_some_and(|size| scf_mesh(sampler.setup).ok() != Some(size))
    {
        return Some("the propagation mesh is not the SCF's, whose operations kept its own mesh");
    }
    None
}

/// The field a mesh is reduced for: its unit direction, and the fractional shift of the listed
/// points (zero in F1, the field's wave vector `A e` in F2: `R (k + A e) = R k + A e`, so the
/// shifted mesh has the stars of the unshifted one).
#[derive(Clone, Copy)]
struct LittleGroup {
    axis: [f64; 3],
    shift: [f64; 3],
}

/// The setup and crystal of the propagation (module documentation): the whole mesh without
/// symmetry, or, with `group` the field, the mesh reduced to the stars of the field's little
/// group and symmetrized by it.
fn propagation_mesh<R: PeriodicReal>(
    ctx: &mandacaru_math::Context,
    setup: &PeriodicSetup,
    size: [usize; 3],
    group: Option<LittleGroup>,
) -> Result<(PeriodicSetup, Crystal<R>)> {
    let mut recipe = setup
        .recipe
        .clone()
        .ok_or_else(|| Error::Unsupported("a crystal without a setup recipe".into()))?;
    let mesh = MeshIndex::new(size, [0.; 3])?;
    check_inversion_closed(&mesh)?;
    // The propagation lists the whole mesh itself (or the field's little group's), so the
    // request to pair `k` with `-k` of a magnet without symmetry has nothing to pair here.
    recipe.collinear.time_reversal = false;
    let whole = match group {
        Some(LittleGroup { axis, shift }) => {
            recipe.mesh = Some((size, true));
            recipe.kpoints_frac = vec![];
            recipe.weights = vec![];
            create_setup_in_field(
                ctx,
                recipe,
                setup.datasets.clone(),
                setup.directions.clone(),
                axis,
                shift,
            )?
        }
        None => {
            recipe.mesh = None;
            recipe.symmetry = false;
            recipe.kpoints_frac = (0..mesh.points()).map(|i| mesh.point(i)).collect();
            recipe.weights = vec![1. / mesh.points() as f64; mesh.points()];
            create_setup(ctx, recipe, setup.datasets.clone())?
        }
    };
    let crystal = whole.build_in::<R>(ctx)?;
    Ok((whole, crystal))
}

/// The setup and crystal on the explicit fractional `points` (uniform weights, no symmetry): F2's
/// mesh moved by `A`, which is not closed under `-k` by design.
fn whole_mesh_at<R: PeriodicReal>(
    ctx: &mandacaru_math::Context,
    setup: &PeriodicSetup,
    points: Vec<[f64; 3]>,
) -> Result<(PeriodicSetup, Crystal<R>)> {
    let mut recipe = setup
        .recipe
        .clone()
        .ok_or_else(|| Error::Unsupported("a crystal without a setup recipe".into()))?;
    recipe.mesh = None;
    recipe.symmetry = false;
    recipe.collinear.time_reversal = false;
    recipe.weights = vec![1. / points.len() as f64; points.len()];
    recipe.kpoints_frac = points;
    let whole = create_setup(ctx, recipe, setup.datasets.clone())?;
    let crystal = whole.build_in::<R>(ctx)?;
    Ok((whole, crystal))
}

/// The bytes one channel's product `L D_o L^dagger` holds besides its result: `L`, `L D_o`,
/// `L^dagger` and the product before it is stored, four `n x n` complex matrices.
fn basis_density_bytes<R: Real>(n: usize) -> Result<usize> {
    mandacaru_math::product(&[n, n, 4, std::mem::size_of::<Complex<R>>()])
}

/// The non-orthogonal-basis density matrices `L D_o L^dagger` of every channel, one channel to a
/// lane (each is one serial product, the matrices in channel order whatever the lane count).
/// A lane reserves its temporaries before forming them and the lanes held at once are cut by the
/// free budget ([`Context::map_independent_within`]); a budget that does not hold one lane
/// refuses with `Budget`.
fn basis_densities<R: PeriodicReal>(
    c: &Crystal<R>,
    densities: &[Matrix<R>],
) -> Result<Vec<StoredMatrix<R>>>
where
    Complex<R>: Scalar,
{
    let nk = c.points.len();
    let widest = densities.iter().map(Matrix::nrows).max().unwrap_or(0);
    c.context
        .map_independent_within(densities.len(), basis_density_bytes::<R>(widest)?, |idx| {
            let _temporaries = c
                .context
                .reserve(basis_density_bytes::<R>(densities[idx].nrows())?)?;
            let lowdin = lowdin_block(&c.points[idx % nk], c.m, c.spinor);
            StoredMatrix::new(
                &c.context,
                &lowdin * &densities[idx] * lowdin.adjoint(),
                false,
            )
        })
}

/// `Re tr(A B)` of two square matrices from the diagonal of the product alone, to the bit of
/// `(a * b).trace().re`: each diagonal element is summed over the inner index in ascending order,
/// starting from its first term (the order the matrix product sums it in), and the diagonal from
/// zero (as `trace` does); the real part of a sum of products never reads an imaginary part
/// of the running sum. It is the `n^2` of the traces the field terms and the current need, in
/// place of the `n^3` product they discarded.
fn trace_of_product<R: Real>(a: &Matrix<R>, b: &Matrix<R>) -> R {
    let n = a.nrows();
    let term = |i: usize, k: usize| a[(i, k)].re * b[(k, i)].re - a[(i, k)].im * b[(k, i)].im;
    let mut total = R::ZERO;
    for i in 0..n {
        let mut diagonal = if n > 0 { term(i, 0) } else { R::ZERO };
        for k in 1..n {
            diagonal += term(i, k);
        }
        total += diagonal;
    }
    total
}

/// The orbital samples `Phi` (`n x m`, column `a` the Bloch function `phi_a`) of a k-point and
/// their Bloch gradients `G_axis` (same layout), from [`super::super::fields::bloch_gradients`].
fn samples_and_gradients<R: PeriodicReal>(
    c: &Crystal<R>,
    point: &KPoint<R>,
) -> Result<(Matrix<R>, [Matrix<R>; 3])> {
    let (m, n) = (c.m, c.grid.index.points());
    let mut rows = c.context.allocate::<Complex<R>>(product(&[m, n])?)?;
    for a in 0..m {
        let row = read_block::<R>(&point.psi, a * n, n)?;
        rows.as_mut_slice()[a * n..(a + 1) * n].copy_from_slice(&row);
    }
    let gradients = bloch_gradients(&c.context, &c.grid, point.k, rows.as_slice(), m)?;
    let samples = Matrix::from_column_slice(n, m, rows.as_slice());
    let gradients = std::array::from_fn(|axis| {
        Matrix::from_column_slice(
            n,
            m,
            &gradients.as_slice()[axis * m * n..(axis + 1) * m * n],
        )
    });
    Ok((samples, gradients))
}

mod gauge;
mod static_response;
use gauge::{gauge_invariant_kinetic, meta_operator, Gradients};
pub use static_response::{KineticFields, StaticResponse, STATIC_ITERATIONS, STATIC_TOLERANCE};

/// The ground state's frozen exchange-correlation fields, for `kernel="hartree"`.
struct FrozenXc<R> {
    local: Buffer<R>,
    kinetic: Option<Buffer<R>>,
    energy: R,
    density: Buffer<R>,
    tau: Option<Buffer<R>>,
}

/// The Fock map of the propagation: every `(spin, k)` channel's `H_o(k; A(t))`.
struct CrystalMap<'a, R: PeriodicReal> {
    crystal: &'a Crystal<R>,
    request: &'a Request,
    direction: [f64; 3],
    /// `P_o(k)` along the three axes, per k-point.
    momenta: &'a [[Matrix<R>; 3]],
    /// The ground-state `H_o` of each channel, for the independent kernel.
    frozen: Option<Vec<Matrix<R>>>,
    /// The ground state's exchange-correlation potential (`[spin][point]`), kinetic potential,
    /// energy, density, and kinetic density, for the Hartree kernel: `E_xc` is then linear in
    /// `rho` and `tau~` about them.
    frozen_xc: Option<FrozenXc<R>>,
    /// Whether `A` enters the Hamiltonian (F1); F2 propagates field-free in the moved basis.
    field_on: bool,
    /// A meta-GGA: the kinetic density is the gauge-invariant `tau~` of the propagated state.
    meta: bool,
    /// A screened hybrid functional (`hse06`): propagates `K[D(t)]` at every step.
    hybrid: bool,
    exxdiv: crate::screened_exchange::ExxDivTreatment,
    fft: Fft3<R>,
    workspaces: Vec<Option<mandacaru_math::projection::ComplexProjectorWorkspace<R>>>,
    /// What completes the shell occupations of DFT+U on a mesh reduced to the stars of the
    /// field's little group (`None`: a whole mesh, or no +U).
    hubbard_field: Option<Averager>,
    /// A meta-GGA's orbital samples and Bloch gradients, shared by `j` and `F^j`.
    gradients: Gradients<R>,
    /// `dE_xc / dA` at fixed `D` of the last [`CrystalMap::bare`] build (a meta-GGA with a partial
    /// core; zero otherwise). The propagator's last build of a step is at the state it returns, so
    /// the run's current reads it there.
    xc_current: [R; 3],
    /// The matrix [`sym_vector`] applies to a vector summed over the stars (`None`: a whole
    /// mesh), taken once at construction so the sums that cannot fail never refuse.
    star_average: Option<nalgebra::Matrix3<R>>,
}

impl<'a, R: PeriodicReal> CrystalMap<'a, R>
where
    Complex<R>: Scalar,
{
    fn new(
        crystal: &'a Crystal<R>,
        momenta: &'a [[Matrix<R>; 3]],
        request: &'a Request,
        direction: [f64; 3],
        exxdiv: crate::screened_exchange::ExxDivTreatment,
    ) -> Result<Self> {
        let ctx = &crystal.context;
        let (m, n) = (crystal.m, crystal.grid.index.points());
        let tasks = product(&[crystal.spins, crystal.points.len()])?;
        let lanes = super::super::solver::kpoint_lanes(crystal, tasks)?;
        let definition = mandacaru_models::functional(&crystal.functional)?;
        let meta = definition.requires_tau;
        let hybrid = definition.screened_exchange.is_some();
        let hubbard_field = match crystal.hubbard.as_ref().filter(|h| h.is_active()) {
            Some(spec) => Averager::in_field(spec, crystal)?,
            None => None,
        };
        Ok(Self {
            crystal,
            request,
            direction,
            momenta,
            frozen: None,
            frozen_xc: None,
            field_on: request.formulation == Formulation::Fixed,
            meta,
            hybrid,
            exxdiv,
            fft: Fft3::<R>::new(&crystal.context, crystal.grid.index.shape())?,
            workspaces: (0..lanes)
                .map(|_| mandacaru_math::projection::ComplexProjectorWorkspace::new(ctx, m, n).ok())
                .collect(),
            hubbard_field,
            gradients: Gradients::new(crystal, meta)?,
            xc_current: [R::ZERO; 3],
            star_average: star_average(crystal)?,
        })
    }

    /// `A(t)`: the request's field (a float64 input) rounded once to the scalar of the run.
    fn field(&self, time: f64) -> [R; 3] {
        if !self.field_on {
            return [R::ZERO; 3];
        }
        let a = R::constant(self.request.strength * self.request.field.profile(time));
        self.direction.map(|e| a * R::constant(e))
    }

    /// `H_o[D]` of every channel without the field's one-body terms `A . P + A^2 / 2` and the
    /// energy, from the orthonormal-frame densities, in the uniform vector potential `field`
    /// (which only a meta-GGA's kinetic fields read); sets [`CrystalMap::xc_current`].
    fn bare(&mut self, densities: &[Matrix<R>], field: [R; 3]) -> Result<(Vec<Matrix<R>>, R)> {
        let c = self.crystal;
        let ctx = &c.context;
        let nk = c.points.len();
        let n = c.grid.index.points();
        let densities_stage = ctx.stage("real-time densities");
        let matrices = basis_densities(c, densities)?;
        let (rho, q) = density(c, &matrices)?;
        drop(densities_stage);
        let meta = if self.meta {
            Some(gauge_invariant_kinetic(
                c,
                &matrices,
                rho.as_slice(),
                &self.gradients,
                field,
            )?)
        } else {
            None
        };
        // The Hartree kernel masks the exchange-correlation term: the ground state's potentials
        // in place of this density's (the moment potentials are electrostatic only).
        let potentials_stage = ctx.stage("real-time potentials");
        let mut potential = match &self.frozen_xc {
            Some(frozen) => local_potential_in(
                c,
                &mut self.fft,
                rho.as_slice(),
                q.as_slice(),
                c.context.copy_slice(frozen.local.as_slice())?,
                frozen
                    .kinetic
                    .as_ref()
                    .map(|t| c.context.copy_slice(t.as_slice()))
                    .transpose()?,
            )?,
            None => {
                let terms = exchange_correlation_in(
                    c,
                    &mut self.fft,
                    rho.as_slice(),
                    meta.as_ref().map(|m| m.tau.as_slice()),
                )?;
                local_potential_in(
                    c,
                    &mut self.fft,
                    rho.as_slice(),
                    q.as_slice(),
                    terms.potential,
                    terms.kinetic_potential,
                )?
            }
        };
        drop(potentials_stage);
        // The current's share of the Fock matrix:
        // d tau~ / d n_s adds v_tau |u_s|^2 / (2 n_s^2) to the local potential, and the weights
        // (v_tau,s / n_s) u_s give F^j below; d tau~ / dA gives the exchange-correlation current.
        self.xc_current = [R::ZERO; 3];
        let current_weights = match (meta.as_ref(), potential.kinetic.as_ref()) {
            (Some(meta), Some(v_tau)) => {
                self.xc_current = meta.exchange_correlation_current(c, v_tau.as_slice());
                Some(meta.current_terms(c, v_tau.as_slice(), potential.local.as_mut_slice()))
            }
            _ => None,
        };
        let (v, w) = (potential.local.as_slice(), potential.moments.as_slice());
        let kinetic = potential.kinetic.as_ref().map(|t| t.as_slice());
        // DFT+U on the complex Hermitian shell occupations of the propagation mesh (their Im part
        // is what a current-carrying shell responds with), with no time reversal: summed over
        // the whole mesh, including the moved meshes at k + A that break k -> -k, or completed
        // by the unitary operations of the field's little group on a reduced one.
        let hubbard = match c.hubbard.as_ref().filter(|h| h.is_active()) {
            Some(spec) => {
                let mut n = spec.raw_occupations(c, &matrices)?;
                if let Some(averager) = &self.hubbard_field {
                    averager.apply(spec, &mut n);
                }
                Some((spec.operators_per_k(c, &n)?, spec.energy(c, &n)?))
            }
            None => None,
        };
        // The one-center Hartree of the spheres on the propagating density (the operator joins
        // every k-point's projector-space operator, its energy the Hartree slot).
        let sphere = c.sphere_terms_in_field(&matrices)?;
        let (sphere_hartree, sphere_xc) = sphere
            .as_ref()
            .map_or((R::ZERO, R::ZERO), |s| (s.hartree, s.xc));
        let hubbard = match sphere {
            None => hubbard,
            Some(sphere) => {
                let channels = if c.spinor { 1 } else { c.spins };
                let (mut operators, energy) = hubbard.unwrap_or_else(|| {
                    let size = if c.spinor { 2 * c.p } else { c.p };
                    (
                        (0..channels)
                            .map(|_| vec![nalgebra::DMatrix::zeros(size, size); c.points.len()])
                            .collect(),
                        R::ZERO,
                    )
                });
                for (spin, per_spin) in operators.iter_mut().enumerate() {
                    let own = &sphere.operators[spin.min(sphere.operators.len() - 1)];
                    for operator in per_spin {
                        crate::sphere_hartree::add_to(operator, own);
                    }
                }
                Some((operators, energy))
            }
        };
        let exchange = if self.hybrid {
            Some(c.hybrid_exchange(&matrices, self.exxdiv)?)
        } else {
            None
        };
        let exchange_ops = exchange.as_ref().map(|e| e.operators.as_slice());
        let operators = hubbard.as_ref().map(|(o, _)| o);
        let gradients = &self.gradients;
        let matrices_stage = ctx.stage("real-time matrices");
        let focks = ctx.map_tasks(
            Level::Kpts,
            &mut self.workspaces,
            densities.len(),
            |ws, idx| {
                let (s, k) = (idx / nk, idx % nk);
                let point = &c.points[k];
                let ex_op = exchange_ops.map(|ops| &ops[s * nk + k]);
                let h = if c.spinor {
                    let shared = meta.is_some();
                    let mut h = crate::terms::spinor_hamiltonian(
                        c,
                        point,
                        &crate::terms::Potentials {
                            local: v,
                            moments: w,
                            kinetic: kinetic.filter(|_| !shared),
                            hubbard: operators.map(|o| &o[0][k]),
                            sphere: None,
                            exchange: ex_op,
                        },
                    )?;
                    if let Some(t) = kinetic.filter(|_| shared) {
                        let channels = c.field_channels();
                        let mut ops = Vec::with_capacity(channels);
                        for a in 0..channels {
                            let weights = current_weights.as_ref().map(|w| w[a].as_slice());
                            let operator =
                                meta_operator(c, k, &t[a * n..(a + 1) * n], weights, gradients)?;
                            ops.push(
                                (&operator + operator.adjoint())
                                    * Complex::new(R::constant(0.5), R::ZERO),
                            );
                        }
                        mandacaru_models::noncollinear::assemble_into(&mut h, &ops, c.m);
                    }
                    let lowdin = lowdin_block(point, c.m, true);
                    lowdin.adjoint() * h * lowdin
                } else {
                    // A meta-GGA's tau operator joins F^j on the shared gradients.
                    let shared = meta.is_some();
                    let h = crate::terms::hamiltonian(
                        c,
                        point,
                        &crate::terms::Potentials {
                            local: &v[s * n..(s + 1) * n],
                            moments: w,
                            kinetic: kinetic.filter(|_| !shared).map(|t| &t[s * n..(s + 1) * n]),
                            hubbard: operators.map(|o| &o[s][k]),
                            sphere: None,
                            exchange: ex_op,
                        },
                        ws.as_mut(),
                    )?;
                    let h = match kinetic.filter(|_| shared) {
                        Some(t) => {
                            let weights = current_weights.as_ref().map(|w| w[s].as_slice());
                            let operator =
                                meta_operator(c, k, &t[s * n..(s + 1) * n], weights, gradients)?;
                            h + (&operator + operator.adjoint())
                                * Complex::new(R::constant(0.5), R::ZERO)
                        }
                        None => h,
                    };
                    point.lowdin.adjoint() * h * &point.lowdin
                };
                Ok((&h + h.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))
            },
        )?;
        drop(matrices_stage);
        let energy_stage = ctx.stage("real-time energy");
        let mut terms = energy_in(
            c,
            mandacaru_communications::Ranks::whole(),
            &mut self.fft,
            &matrices,
            rho.as_slice(),
            q.as_slice(),
            meta.as_ref().map(|m| m.tau.as_slice()),
        )?;
        if let Some(ex) = &exchange {
            terms.add(EnergySlot::Xc, ex.energy);
        }
        drop(energy_stage);
        if let Some(frozen) = &self.frozen_xc {
            let dv = R::constant(c.grid.index.dv());
            // The frozen kernel: the exchange-correlation term at its ground-state expansion.
            let mut frozen_energy = frozen.energy
                + dv * frozen
                    .local
                    .as_slice()
                    .iter()
                    .zip(rho.as_slice())
                    .zip(frozen.density.as_slice())
                    .map(|((v, r), r0)| *v * (*r - *r0))
                    .sum::<R>();
            if let (Some(v_tau), Some(tau0), Some(meta_fields)) =
                (&frozen.kinetic, &frozen.tau, meta.as_ref())
            {
                frozen_energy += dv
                    * v_tau
                        .as_slice()
                        .iter()
                        .zip(meta_fields.tau.as_slice())
                        .zip(tau0.as_slice())
                        .map(|((v, t), t0)| *v * (*t - *t0))
                        .sum::<R>();
            }
            terms.set(EnergySlot::Xc, frozen_energy);
        }
        terms.add(EnergySlot::Hubbard, hubbard.map_or(R::ZERO, |(_, e)| e));
        terms.add(EnergySlot::Hartree, sphere_hartree);
        terms.add(EnergySlot::Xc, sphere_xc);
        Ok((focks, terms.total()))
    }

    /// `sum_{s,k} w_k tr[D_o P_o]` along the three axes (the paramagnetic momentum), over the
    /// whole mesh: on stars of the field's little group, brought back by [`sym_vector`] (the
    /// part along the field, the only one the energy reads, is the stars' sum itself).
    fn momentum(&self, densities: &[Matrix<R>]) -> [R; 3] {
        let _stage = self.crystal.context.stage("real-time momentum");
        let nk = self.crystal.points.len();
        let mut out = [R::ZERO; 3];
        for (idx, d) in densities.iter().enumerate() {
            let k = idx % nk;
            let weight = self.crystal.points[k].weight;
            for (axis, value) in out.iter_mut().enumerate() {
                *value += weight * trace_of_product(d, &self.momenta[idx][axis]);
            }
        }
        match &self.star_average {
            Some(average) => (average * nalgebra::Vector3::from(out)).into(),
            None => out,
        }
    }

    /// `H_o(k; A)` of every channel and the energy with the field's one-body terms, in the
    /// uniform vector potential `a`.
    fn in_field(&mut self, densities: &[Matrix<R>], a: [R; 3]) -> Result<(Vec<Matrix<R>>, R)> {
        let nk = self.crystal.points.len();
        let (mut matrices, mut energy) = match &self.frozen {
            Some(frozen) => {
                let energy = densities
                    .iter()
                    .zip(frozen)
                    .enumerate()
                    .map(|(idx, (d, h))| {
                        self.crystal.points[idx % nk].weight * trace_of_product(d, h)
                    })
                    .sum();
                self.xc_current = [R::ZERO; 3];
                (frozen.clone(), energy)
            }
            None => self.bare(densities, a)?,
        };
        let squared: R = a.iter().map(|v| *v * *v).sum();
        let paramagnetic = self.momentum(densities);
        energy += (0..3).map(|axis| a[axis] * paramagnetic[axis]).sum::<R>()
            + R::constant(0.5) * squared * self.crystal.electrons;
        for (idx, h) in matrices.iter_mut().enumerate() {
            let p = &self.momenta[idx];
            for axis in 0..3 {
                if a[axis] != R::ZERO {
                    *h += &p[axis] * Complex::new(a[axis], R::ZERO);
                }
            }
            for i in 0..h.nrows() {
                h[(i, i)] += Complex::new(R::constant(0.5) * squared, R::ZERO);
            }
        }
        Ok((matrices, energy))
    }
}

impl<R: PeriodicReal> FockMap<R> for CrystalMap<'_, R>
where
    Complex<R>: Scalar,
{
    fn evaluate(&mut self, time: f64, densities: &[Matrix<R>]) -> Result<Evaluation<R>> {
        let _stage = self.crystal.context.stage("Fock build");
        let (matrices, energy) = self.in_field(densities, self.field(time))?;
        Ok(Evaluation { matrices, energy })
    }
}

/// The state a run starts from, on the whole mesh (module documentation): everything the
/// propagation reads, exposed so the frozen-Hamiltonian identity can be checked against an
/// exact spectral evolution.
pub struct Prepared<R: PeriodicReal = f64> {
    pub setup: PeriodicSetup,
    pub crystal: Crystal<R>,
    pub mesh: [usize; 3],
    pub direction: [f64; 3],
    /// The points of the diamagnetic band sum: the whole mesh, or the stars of the field's little
    /// group (the propagation's own, unshifted in F2, whose bands sit at `k + A`).
    pub band_stars: Stars,
    /// `P_o(k)` per k-point along the three axes, Hermitian, in the Loewdin frame.
    pub momenta: Vec<[Matrix<R>; 3]>,
    /// The occupied orbitals of every `(spin, k)` channel (index `s * nk + k`), the lowest bands of
    /// `ground[idx]`.
    pub channels: Vec<Channel<R>>,
    /// `H_o[D_0]` of every channel without the field, and the energy of `D_0`.
    pub ground: Vec<Matrix<R>>,
    /// The report of the energy of `D_0` (carried to `f64` from the scalar of the run).
    pub ground_energy: f64,
    /// `W` of the ground-state matrices.
    pub width: f64,
    /// The largest change of the occupied projector from the SCF potential's bands to the start's.
    pub stationarity: f64,
    /// The largest difference of the start's density from the SCF's, per grid point.
    pub initial_density_change: f64,
    pub momentum_residual: f64,
    pub formulation: Formulation,
    /// F2: the paramagnetic momentum `sum w tr[D_g P(k + A)]` of the moved basis's own ground
    /// state (a static current the basis carries, removed from `corrected`), and the largest
    /// departure of the transferred occupied overlap from the identity before it was
    /// orthonormalized (the basis's incompleteness at first order in `A`). F1: zero.
    pub offset: [R; 3],
    pub transfer_defect: f64,
    /// The whole mesh's k count and, for a whole mesh, why the start is not reduced
    /// ([`whole_because`]).
    pub kpoints_whole: usize,
    pub whole_because: Option<&'static str>,
    pub exxdiv: crate::screened_exchange::ExxDivTreatment,
}

/// [`Prepared`] for `request` (its mesh, direction and functional checks).
pub fn prepare<R: PeriodicReal>(sampler: &Sampler<'_, R>, request: &Request) -> Result<Prepared<R>>
where
    Complex<R>: Scalar,
{
    // A start is made in the scalar of the sampler; a float32 crystal is read in float32 through
    // `propagate` (or `with_sampler!`), never prepared in float64 under its own label.
    if sampler.crystal.precision != R::PRECISION {
        return Err(invalid(format!(
            "a {:?} crystal is prepared in its own scalar: take its sampler from \
             `with_sampler!` (or propagate it with `propagate`)",
            sampler.crystal.precision
        )));
    }
    check_crystal(sampler.crystal, sampler.setup)?;
    let direction = unit(request.direction)?;
    if !(request.strength.is_finite() && request.strength != 0.) {
        return Err(invalid("the field strength must be finite and nonzero"));
    }
    if !(request.time_step.is_finite() && request.time_step > 0.) || request.steps == 0 {
        return Err(invalid(
            "real-time propagation needs a positive time step and at least one step",
        ));
    }
    if let Field::Ramp { duration } = request.field {
        if !(duration.is_finite() && duration > 0.) {
            return Err(invalid("a ramp needs a positive finite duration"));
        }
    }
    let (occupied, _is_metal) = occupied_bands(sampler.crystal, sampler.state)?;
    let size = match request.mesh {
        Some(size) => size,
        None => scf_mesh(sampler.setup)?,
    };
    if request.formulation == Formulation::Moved && request.field != Field::Kick {
        return Err(invalid(
            "formulation='moved' takes a kick (a constant A); a time-dependent A needs \
             formulation='fixed'",
        ));
    }
    sampler.crystal.context.run(|| {
        let fixed = prepare_on(sampler, request, direction, &occupied, size)?;
        match request.formulation {
            Formulation::Fixed => Ok(fixed),
            Formulation::Moved => prepare_moved(sampler, request, &occupied, fixed),
        }
    })
}

/// F2 from the F1 start `fixed` (its mesh, its ground energy): the mesh moved by `A` (the stars of
/// the field's little group when the start listed them, the whole mesh otherwise), the
/// occupied bands transferred by `exp(i A . r)` (`<psi_n(k + A)| exp(i A . r) |psi_v(k)>` from the
/// periodic-part overlaps of `Sampler::overlap`) and orthonormalized, the momentum at `k + A`.
fn prepare_moved<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    request: &Request,
    occupied: &[usize],
    fixed: Prepared<R>,
) -> Result<Prepared<R>>
where
    Complex<R>: Scalar,
{
    let ctx = &sampler.crystal.context;
    let state = sampler.state;
    let a: [f64; 3] = fixed.direction.map(|e| request.strength * e);
    let shift = sampler
        .reciprocal
        .try_inverse()
        .ok_or_else(|| invalid("singular reciprocal lattice"))?
        * nalgebra::Vector3::from(a);
    let (setup, c): (PeriodicSetup, Crystal<R>) = if fixed.whole_because.is_none() {
        // The start listed the stars of the field's little group; the same stars, shifted by the
        // field, are the moved basis's mesh, with the same operations and weights.
        let group = LittleGroup {
            axis: fixed.direction,
            shift: [shift[0], shift[1], shift[2]],
        };
        let (setup, c) = propagation_mesh(ctx, sampler.setup, fixed.mesh, Some(group))?;
        let at = |m: &KPoint<R>, f: &KPoint<R>| {
            (m.weight - f.weight).mag() < R::constant(1e-12)
                && (0..3).all(|i| (m.fractional[i] - f.fractional[i] - shift[i]).abs() < 1e-9)
        };
        let mut pairs = c.points.iter().zip(&fixed.crystal.points);
        let follows = c.points.len() == fixed.crystal.points.len() && pairs.all(|(m, f)| at(m, f));
        if !follows {
            return Err(Error::Kernel(
                "the moved mesh does not list the stars of the propagation mesh, shifted by the \
                 field"
                    .into(),
            ));
        }
        (setup, c)
    } else {
        let points: Vec<[f64; 3]> = fixed
            .crystal
            .points
            .iter()
            .map(|p| std::array::from_fn(|i| p.fractional[i] + shift[i]))
            .collect();
        whole_mesh_at(ctx, sampler.setup, points)?
    };
    let (k_crystal, nk) = (&fixed.crystal, fixed.crystal.points.len());
    let degeneracy = R::constant(c.degeneracy());
    let bands: Vec<usize> = (0..c.bands()).collect();
    let one_center = one_center_momentum(ctx, &setup)?;
    let grid_mesh = Mesh::new(ctx, &setup.grid)?;
    let mut momentum_residual = fixed.momentum_residual;
    let mut momenta = Vec::with_capacity(c.spins * nk);
    let is_hybrid = sampler.crystal.screened_exchange()?.is_some();
    for s in 0..c.spins {
        let hub = hubbard_operator(sampler.crystal, state, s);
        let kin = kinetic_potential(sampler.crystal, state, s)?;
        let operators = VelocityOperators {
            hubbard: hub,
            kinetic: kin,
            exchange: is_hybrid.then_some((sampler.crystal, state.matrices.as_slice(), s)),
        };
        for point in &c.points {
            let basis = basis_momenta_with_operators(
                ctx,
                &setup,
                &grid_mesh,
                point,
                &one_center,
                c.spinor,
                operators,
            )?;
            momentum_residual = momentum_residual.max(basis.residual.report());
            let lowdin = lowdin_block(point, c.m, c.spinor);
            momenta.push(basis.matrices.map(|p| {
                let p = lowdin.adjoint() * p * &lowdin;
                (&p + p.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
            }));
        }
    }
    drop(grid_mesh);
    let mut channels = Vec::with_capacity(fixed.channels.len());
    let mut offset = [R::ZERO; 3];
    let mut transfer_defect = 0f64;
    for s in 0..c.spins {
        let o = occupied[s];
        for k in 0..nk {
            let here = Frame::from_point(k_crystal, state, &k_crystal.points[k], s, &bands)?;
            let point = &c.points[k];
            let there = Frame::from_point(&c, state, point, s, &bands)?;
            // <psi_m(k)| exp(-i A . r) |psi_n(k + A)>, so the transferred band v has the amplitude
            // conj(M_vn) on psi_n(k + A).
            let overlap = sampler.overlap(&here, &there, a)?;
            let loewdin_overlap = point.lowdin.adjoint() * &point.overlap;
            let frame = if c.spinor {
                let m = c.m;
                let mut big = Matrix::zeros(2 * m, bands.len());
                big.view_mut((0, 0), (m, bands.len()))
                    .copy_from(&(&loewdin_overlap * there.coefficients.rows(0, m)));
                big.view_mut((m, 0), (m, bands.len()))
                    .copy_from(&(&loewdin_overlap * there.coefficients.rows(m, m)));
                big
            } else {
                loewdin_overlap * &there.coefficients
            };
            let amplitudes = Matrix::from_fn(bands.len(), o, |n, v| overlap[(v, n)].conj());
            let moved = &frame * amplitudes;
            let gram = moved.adjoint() * &moved;
            let (values, vectors) = eigen(gram.clone())?;
            for value in &values {
                transfer_defect = transfer_defect.max((R::ONE - *value).mag().report());
            }
            if values[0] <= R::ZERO {
                return Err(Error::Kernel(
                    "the occupied bands lost their rank in the moved basis".into(),
                ));
            }
            let inverse_root = &vectors
                * Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
                    o,
                    values
                        .iter()
                        .map(|v| Complex::new(R::ONE / v.root(), R::ZERO)),
                ))
                * vectors.adjoint();
            channels.push(Channel {
                orbitals: moved * inverse_root,
                occupations: vec![degeneracy; o],
            });
            // The moved basis's own ground state at k + A and its momentum.
            let ground = frame.columns(0, o);
            let density = ground * ground.adjoint() * Complex::new(degeneracy, R::ZERO);
            for (axis, value) in offset.iter_mut().enumerate() {
                *value += point.weight * (&density * &momenta[s * nk + k][axis]).trace().re;
            }
        }
    }
    // The stars' sum of this vector is the whole mesh's only along the field.
    let offset = sym_vector(&c, offset)?;
    let (ground, width) = {
        let mut map = CrystalMap::new(
            &c,
            &momenta,
            request,
            fixed.direction,
            state.options.exxdiv_treatment,
        )?;
        let densities: Vec<Matrix<R>> = channels.iter().map(Channel::density).collect();
        let (ground, _) = map.bare(&densities, [R::ZERO; 3])?;
        let mut width = 0f64;
        for h in &ground {
            let (levels, _) = eigen(h.clone())?;
            width = width.max((levels[levels.len() - 1] - levels[0]).report());
        }
        (ground, width)
    };
    Ok(Prepared {
        setup,
        crystal: c,
        mesh: fixed.mesh,
        direction: fixed.direction,
        band_stars: fixed.band_stars,
        momenta,
        channels,
        ground,
        ground_energy: fixed.ground_energy,
        width,
        stationarity: fixed.stationarity,
        initial_density_change: fixed.initial_density_change,
        momentum_residual,
        formulation: Formulation::Moved,
        offset,
        transfer_defect,
        kpoints_whole: fixed.kpoints_whole,
        whole_because: fixed.whole_because,
        exxdiv: state.options.exxdiv_treatment,
    })
}

fn prepare_on<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    request: &Request,
    direction: [f64; 3],
    occupied: &[usize],
    size: [usize; 3],
) -> Result<Prepared<R>>
where
    Complex<R>: Scalar,
{
    let (scf, state) = (sampler.crystal, sampler.state);
    let ctx = &scf.context;
    let whole_because = whole_because(sampler, request);
    let (setup, c): (PeriodicSetup, Crystal<R>) = propagation_mesh(
        ctx,
        sampler.setup,
        size,
        whole_because.is_none().then_some(LittleGroup {
            axis: direction,
            shift: [0.; 3],
        }),
    )?;
    let nk = c.points.len();
    // What follows the setup: the momenta, the SCF potential's bands, the start's own bands.
    let _start = ctx.stage("real-time start");
    // The diamagnetic band sum visits the propagation's own points at their own weights: the
    // stars of the field's little group, or the whole mesh in mesh order.
    let band_stars = if whole_because.is_none() {
        Stars::listed(setup.kpoints_frac.clone(), setup.weights.clone())?
    } else {
        Stars::whole(&MeshIndex::new(size, [0.; 3])?)?
    };
    let n = c.grid.index.points();
    let bands = c.bands();
    let tasks = product(&[c.spins, nk])?;
    let degeneracy = R::constant(c.degeneracy());
    let (_, is_metal) = occupied_bands(scf, state)?;
    if occupied.iter().any(|&o| o == 0 || o >= bands) {
        return Err(invalid(
            "every spin channel of the crystal needs occupied and empty bands",
        ));
    }
    // The momentum of the Bloch basis, in the Loewdin frame of each (spin, k) channel.
    let one_center = one_center_momentum(ctx, &setup)?;
    let grid_mesh = Mesh::new(ctx, &setup.grid)?;
    let mut momentum_residual = 0f64;
    let mut momenta = Vec::with_capacity(tasks);
    let is_hybrid = scf.screened_exchange()?.is_some();
    for s in 0..c.spins {
        let hub = hubbard_operator(scf, state, s);
        // For `kernel="independent"`, `bare()` is never called during propagation, so the
        // frozen-Hamiltonian velocity carries the meta-GGA commutator `1/2 (v_tau p + p v_tau)`.
        // For `kernel="adiabatic"`, `gauge_invariant_kinetic` already couples `A` into `tau~`.
        let kin = if request.kernel == Kernel::Independent {
            kinetic_potential(scf, state, s)?
        } else {
            None
        };
        let operators = VelocityOperators {
            hubbard: hub,
            kinetic: kin,
            exchange: is_hybrid.then_some((scf, state.matrices.as_slice(), s)),
        };
        for point in &c.points {
            let basis = basis_momenta_with_operators(
                ctx,
                &setup,
                &grid_mesh,
                point,
                &one_center,
                c.spinor,
                operators,
            )?;
            momentum_residual = momentum_residual.max(basis.residual.report());
            let lowdin = lowdin_block(point, c.m, c.spinor);
            momenta.push(basis.matrices.map(|p| {
                let p = lowdin.adjoint() * p * &lowdin;
                (&p + p.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
            }));
        }
    }
    drop(grid_mesh);
    // The SCF's converged potential at every point of the whole mesh.
    let potential = state.potential.as_slice();
    let mut densities = Vec::with_capacity(tasks);
    for s in 0..c.spins {
        for point in &c.points {
            let hub_op = match (
                c.hubbard.as_ref().filter(|h| h.is_active()),
                state.hubbard.as_ref(),
            ) {
                (Some(spec), Some(rep)) => Some(spec.operator_at_matrices(
                    &c,
                    &rep.occupations,
                    if c.spinor { 0 } else { s },
                    &point.projections,
                    &point.lowdin,
                )?),
                _ => None,
            };
            let hub_op = state.with_sphere(hub_op, s, c.spinor);
            let ex_op = if is_hybrid {
                Some(scf.hybrid_exchange_at_k(
                    &state.matrices,
                    point,
                    s,
                    state.options.exxdiv_treatment,
                )?)
            } else {
                None
            };
            let (levels_k, _, y) = if c.spinor {
                crate::spinor::diagonalize_with_solver(
                    &c,
                    point,
                    potential,
                    state.moment_potential.as_slice(),
                    state.kinetic_potential.as_ref().map(|v| v.as_slice()),
                    hub_op.as_ref(),
                    ex_op.as_ref(),
                    crate::solver::Eigensolver::Direct,
                    1e-2,
                    0.0,
                    None,
                )?
            } else {
                diagonalize_with_exchange(
                    &c,
                    point,
                    &potential[s * n..(s + 1) * n],
                    state.moment_potential.as_slice(),
                    state
                        .kinetic_potential
                        .as_ref()
                        .map(|v| &v.as_slice()[s * n..(s + 1) * n]),
                    hub_op.as_ref(),
                    ex_op.as_ref(),
                )?
            };
            let occ = y.columns(0, occupied[s]);
            if is_metal {
                let smear = state.options.smearing;
                let w_smear = R::constant(state.options.width.max(1e-6));
                let mu_unshifted = state.fermi - c.reference;
                let mut d_mat = Matrix::zeros(occ.nrows(), occ.nrows());
                for n in 0..occupied[s] {
                    let w_n = degeneracy * smear.occupation((levels_k[n] - mu_unshifted) / w_smear);
                    if w_n > R::constant(1e-12) {
                        let col = occ.column(n);
                        d_mat += col * col.adjoint() * Complex::new(w_n, R::ZERO);
                    }
                }
                densities.push(d_mat);
            } else {
                densities.push(occ * occ.adjoint() * Complex::new(degeneracy, R::ZERO));
            }
        }
    }
    let (channels, ground, ground_energy, width, stationarity) = {
        let mut map = CrystalMap::new(
            &c,
            &momenta,
            request,
            direction,
            state.options.exxdiv_treatment,
        )?;
        // The start is the lowest bands of H_o[D_0]: a state that is not its own fixed point
        // would move without a field.
        let (focks, _) = map.bare(&densities, [R::ZERO; 3])?;
        let mut channels = Vec::with_capacity(tasks);
        let mut width = 0f64;
        let mut stationarity = 0f64;
        // The gap below which a propagation mesh point is a metal's, per type.
        let gap_floor: R = mandacaru_math::raised_tolerance(1e-6, 8);
        for (idx, fock) in focks.iter().enumerate() {
            let o = occupied[idx / nk];
            let (levels, vectors) = eigen(fock.clone())?;
            if !is_metal && o < levels.len() && levels[o] - levels[o - 1] <= gap_floor {
                return Err(Error::Unsupported(format!(
                    "the crystal has no gap at k-point {} of the propagation mesh (a metal)",
                    idx % nk
                )));
            }
            width = width.max((levels[levels.len() - 1] - levels[0]).report());
            let occ = vectors.columns(0, o).into_owned();
            let occ_weights: Vec<R> = if is_metal {
                let smear = state.options.smearing;
                let w_smear = R::constant(state.options.width.max(1e-6));
                let mu_unshifted = state.fermi - c.reference;
                (0..o)
                    .map(|n| degeneracy * smear.occupation((levels[n] - mu_unshifted) / w_smear))
                    .collect()
            } else {
                vec![degeneracy; o]
            };
            let mut start = Matrix::zeros(occ.nrows(), occ.nrows());
            for n in 0..o {
                let w_n = occ_weights[n];
                if w_n > R::constant(1e-12) {
                    let col = occ.column(n);
                    start += col * col.adjoint() * Complex::new(w_n, R::ZERO);
                }
            }
            stationarity = stationarity.max(
                ((&start - &densities[idx])
                    .iter()
                    .map(|v| v.re.hyp(v.im))
                    .fold(R::ZERO, |t, v| if v > t { v } else { t })
                    / degeneracy)
                    .report(),
            );
            channels.push(Channel {
                orbitals: occ,
                occupations: occ_weights,
            });
        }
        let densities: Vec<Matrix<R>> = channels.iter().map(Channel::density).collect();
        let (ground, ground_energy) = map.bare(&densities, [R::ZERO; 3])?;
        (
            channels,
            ground,
            ground_energy.report(),
            width,
            stationarity,
        )
    };
    if stationarity > mandacaru_math::raised_tolerance::<R>(1e-5, STATIONARITY_UNITS).report() {
        return Err(invalid(format!(
            "the crystal's SCF is not stationary on the propagation mesh: the occupied bands of \
             its own Hamiltonian differ from the SCF potential's by {stationarity:.2e} (above \
             1e-5); converge the SCF tighter"
        )));
    }
    let densities: Vec<Matrix<R>> = channels.iter().map(Channel::density).collect();
    let (rho, _) = density(&c, &basis_densities(&c, &densities)?)?;
    let initial_density_change = rho
        .as_slice()
        .iter()
        .zip(state.density.as_slice())
        .map(|(a, b)| (*a - *b).mag())
        .fold(R::ZERO, |t, v| if v > t { v } else { t })
        .report();
    Ok(Prepared {
        setup,
        crystal: c,
        mesh: size,
        direction,
        band_stars,
        momenta,
        channels,
        ground,
        ground_energy,
        width,
        stationarity,
        initial_density_change,
        momentum_residual,
        formulation: Formulation::Fixed,
        offset: [R::ZERO; 3],
        transfer_defect: 0.,
        kpoints_whole: size.iter().product(),
        whole_because,
        exxdiv: state.options.exxdiv_treatment,
    })
}

/// Propagates the crystal `sampler` holds after the field of `request` (module documentation), in
/// the scalar of its precision: a float32 crystal and its state are narrowed once and every
/// matrix, density and sum of the run is float32.
pub fn propagate<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    request: &Request,
) -> Result<CrystalRealTime>
where
    Complex<R>: Scalar,
{
    {
        let read = sampler;
        propagate_in(read, request)
    }
}

fn propagate_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    request: &Request,
) -> Result<CrystalRealTime>
where
    Complex<R>: Scalar,
{
    let prepared = prepare(sampler, request)?;
    sampler
        .crystal
        .context
        .run(|| prepared.propagate(sampler, request))
}

/// The three runs of `request` with the field along x, y and z (`direction="all"`): column `b`
/// of the tensor is the run along axis `b`, `corrected_current[t][a]` of it the element `ab`.
/// On the whole mesh F1 shares one start (its state does not depend on the direction); F2 moves
/// the mesh by each field, and a run reduced to the little group of its field has a mesh of its
/// own for each axis.
pub fn propagate_axes<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    request: &Request,
) -> Result<Vec<CrystalRealTime>>
where
    Complex<R>: Scalar,
{
    {
        let read = sampler;
        propagate_axes_in(read, request)
    }
}

fn propagate_axes_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    request: &Request,
) -> Result<Vec<CrystalRealTime>>
where
    Complex<R>: Scalar,
{
    let along = |axis: usize| {
        let mut one = request.clone();
        one.direction = std::array::from_fn(|i| if i == axis { 1. } else { 0. });
        one
    };
    if request.formulation == Formulation::Moved || whole_because(sampler, request).is_none() {
        // Three runs that share nothing (each has its own mesh and setup), one after the other,
        // each with the whole width: on lanes (a width-1 run each) they took as long and held
        // three propagations in memory at once.
        return (0..3)
            .map(|axis| propagate_in(sampler, &along(axis)))
            .collect();
    }
    let mut prepared = prepare(sampler, &along(0))?;
    let mut runs = Vec::with_capacity(3);
    for axis in 0..3 {
        let one = along(axis);
        prepared.direction = one.direction;
        runs.push(
            sampler
                .crystal
                .context
                .run(|| prepared.propagate(sampler, &one))?,
        );
    }
    Ok(runs)
}
