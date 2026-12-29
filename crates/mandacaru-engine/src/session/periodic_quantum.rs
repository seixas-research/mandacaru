//! A quantum method (VQE, ADAPT-VQE) on a crystal, run by the engine from one request: the
//! Born-von Karman supercell of a Gaussian basis at a geometry, its mean-field
//! reference, the model, the quantum problem and the variational solve
//! ([`PeriodicQuantum::supercell_energy`]); and the central-difference force on the primitive
//! atoms ([`PeriodicQuantum::finite_difference_forces`]), whose 6N displaced energies are full
//! calculations of the same request. The Gaussian supercell keeps finite differences; the PAW-LCAO
//! supercell has its analytic force elsewhere.
//!
//! Every stage takes typed options, parsed once ([`PeriodicQuantum::parse`]) from the values the
//! interface hands to the stage bindings: [`Supercell`], [`Electrons`], [`ScfOptions`],
//! [`ModelChoice`], [`ProblemOptions`], [`HvaOptions`] and [`GroundSolve`]. What this route cannot
//! run is refused by name, never replaced by another calculation: an architecture search, a
//! shot-based (register-free) problem, a circuit executor, a resume, a checkpoint, carried
//! parameters, an excited state, a spin-orbit supercell.

use crate::format::repr;
use crate::methods::{self, Capability};
use crate::request::{self, Entries, Value};
use crate::RequestError;
use mandacaru_algebra::CrystalMomentum;
use mandacaru_math::geometry::repeat_cell;
use mandacaru_math::storage::Precision;
use mandacaru_math::units::{self, energy_factor, EnergyConversion, Quantity};
use mandacaru_math::{derived, Context, Error, Geometry, LengthUnit, Result};
use mandacaru_molecular::double_factorized::Representation;
use mandacaru_molecular::real::MolecularReal;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use mandacaru_quantum::hva::HvaOptions;
use mandacaru_quantum::model::{Measurement, ProblemOptions};
use mandacaru_quantum::optimizer;
use mandacaru_quantum::periodic_response::{periodic_quantum_forces_fd, FORCE_STEP};
use mandacaru_quantum::{GroundSolve, ModelProblem};
use std::sync::Arc;

/// The supercell Hamiltonian: the Gamma-centered `mesh` of the primitive cell on the basis of
/// `basis_spec` (JSON), on a grid of `spacing_bohr`, with the Cholesky tolerance of its two-body
/// integrals (`None`: the engine's default).
#[derive(Clone, Debug, PartialEq)]
pub struct Supercell {
    pub mesh: [usize; 3],
    pub basis_spec: String,
    pub spacing_bohr: f64,
    pub cholesky_tolerance: Option<f64>,
    pub precision: Precision,
}

/// The electron count: the charge of the primitive cell, or an explicit count of the supercell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Electrons {
    pub charge: i32,
    pub n_electrons: Option<usize>,
}

/// The orbitals of the model: the crystal-momentum (Bloch) orbitals or the real-space ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrystalOrbitals {
    KSpace,
    RealSpace,
}

impl CrystalOrbitals {
    /// `"k-space"` or `"real-space"`.
    pub fn parse(name: &str) -> std::result::Result<Self, RequestError> {
        match name {
            "k-space" => Ok(Self::KSpace),
            "real-space" => Ok(Self::RealSpace),
            other => Err(RequestError::Value(format!(
                "crystal_orbitals must be 'k-space' or 'real-space', got {other:?}"
            ))),
        }
    }
}

/// Which model of the mean-field reference the problem is built from: its orbitals, the active
/// space (its JSON specification, `None`: every orbital) and the two-body representation.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelChoice {
    pub orbitals: CrystalOrbitals,
    pub active_space: Option<String>,
    pub representation: Representation,
}

/// The request as the interface hands it over: the typed values of the calculator and the option
/// dictionaries it passes to the SCF, the problem, the ansatz and the solve.
pub struct Request<'a> {
    pub method: &'a str,
    pub supercell: Supercell,
    pub electrons: Electrons,
    pub crystal_orbitals: &'a str,
    pub active_space: Option<String>,
    pub representation: &'a str,
    pub truncation: Option<f64>,
    pub scf: &'a Entries,
    pub problem: &'a Entries,
    pub hva: Option<&'a Entries>,
    pub solve: &'a Entries,
}

/// One quantum calculation on a crystal, validated: what every stage runs with.
#[derive(Clone, Debug)]
pub struct PeriodicQuantum {
    pub supercell: Supercell,
    pub electrons: Electrons,
    pub scf: ScfOptions,
    pub model: ModelChoice,
    pub problem: ProblemOptions,
    pub hva: Option<HvaOptions>,
    pub solve: GroundSolve,
}

/// The central-difference forces on the primitive atoms, with the displaced energies they come
/// from (Hartree per primitive cell, as the calculator reports them).
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteDifferenceForces {
    /// `E(R_{atom, axis} + h)`.
    pub energies_plus: Vec<[f64; 3]>,
    /// `E(R_{atom, axis} - h)`.
    pub energies_minus: Vec<[f64; 3]>,
    /// Hartree/Bohr.
    pub forces: Vec<[f64; 3]>,
    pub scheme: &'static str,
    /// The step `h`, Bohr.
    pub step_bohr: f64,
    /// What the displaced solves reported that a calculation warns about (an unconverged solve,
    /// inner minimizations that did not converge, the solver's notes), each naming its
    /// displacement; empty when every displaced run converged cleanly.
    pub warnings: Vec<String>,
}

/// The variational ground energy of a supercell and what its solve reported.
#[derive(Clone, Debug, PartialEq)]
pub struct SupercellEnergy {
    /// Hartree, the whole supercell.
    pub energy: f64,
    /// Primitive cells in the supercell.
    pub cells: usize,
    pub converged: bool,
    pub message: String,
    /// `(growth step, message)` of each inner minimization that did not converge.
    pub inner_failures: Vec<(usize, String)>,
    pub notes: Vec<String>,
}

impl SupercellEnergy {
    /// The warnings a calculation writes for this solve, each prefixed by `label`.
    fn warnings(&self, label: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .notes
            .iter()
            .map(|note| format!("{label}: {note}"))
            .collect();
        if let Some((_, last)) = self.inner_failures.last() {
            out.push(format!(
                "{label}: the inner optimizer did not converge in {} inner minimizations; last \
                 message: {}; outer convergence: {} ({})",
                self.inner_failures.len(),
                repr(last),
                if self.converged { "True" } else { "False" },
                self.message
            ));
        } else if !self.converged {
            out.push(format!(
                "{label}: the solve did not converge ({})",
                self.message
            ));
        }
        out
    }
}

fn unsupported(message: String) -> RequestError {
    RequestError::Engine(Error::Unsupported(message))
}

/// The options that replace the supercell Hamiltonian a geometry builds: a force of the
/// geometry would not be the derivative of the energy they give.
pub const SUPPLIED_HAMILTONIANS: [&str; 3] = ["hamiltonian", "load_hamiltonian", "native_model"];

/// Refuses a crystal force the finite differences of this runner cannot give: a method without a
/// periodic quantum form; an architecture search, whose displaced runs would be separate searches
/// (their difference is not a derivative); and a calculation whose Hamiltonian is supplied
/// (`supplied`, the names of [`SUPPLIED_HAMILTONIANS`] given), which no displacement moves.
pub fn refuse_finite_difference(
    capability: Capability,
    supplied: &[&str],
) -> std::result::Result<(), RequestError> {
    if let Some(name) = supplied.first() {
        if !SUPPLIED_HAMILTONIANS.contains(name) {
            return Err(RequestError::Value(format!(
                "{} is not an option that supplies a Hamiltonian",
                repr(name)
            )));
        }
        return Err(unsupported(format!(
            "{name}= supplies the Hamiltonian, which a displaced geometry does not move: the \
             crystal force of a quantum method on a Gaussian basis differences supercells built \
             from the geometry; leave {name} out to take the force"
        )));
    }
    if !capability.quantum || !capability.periodic {
        return Err(RequestError::Value(format!(
            "method={} has no quantum form on a crystal",
            repr(capability.name)
        )));
    }
    if capability.solver == "search" || capability.objective != "single" {
        return Err(unsupported(format!(
            "method={} has no crystal force on a Gaussian basis: the force is a central difference \
             of full calculations at displaced geometries, and an architecture search at each of \
             them is a separate search, so the difference is not a derivative; use \
             method='vqe' or method='adapt-vqe'",
            repr(capability.name)
        )));
    }
    Ok(())
}

/// Options that carry state from one run to the next, or leave the local state vector: none is
/// part of a displaced run, so each is refused by name when it is set.
const NOT_RERUN: [&str; 8] = [
    "executor",
    "resume",
    "callback",
    "checkpoint_path",
    "checkpoint_every",
    "initial_parameters",
    "initial_indices",
    "initial_hessian",
];

/// The named values of one stage, read by key with their types checked.
struct Fields<'a> {
    what: &'static str,
    entries: &'a Entries,
}

impl<'a> Fields<'a> {
    /// The values of `entries`, every key among `known`; a key of [`NOT_RERUN`] that is set is
    /// refused by name.
    fn new(
        what: &'static str,
        entries: &'a Entries,
        known: &[&str],
    ) -> std::result::Result<Self, RequestError> {
        for (key, value) in entries {
            if NOT_RERUN.contains(&key.as_str()) {
                if !matches!(value, Value::None | Value::Int(0)) {
                    return Err(unsupported(format!(
                        "{key} does not apply to the finite-difference crystal force: every \
                         displaced calculation runs from scratch on the local state vector"
                    )));
                }
            } else if !known.contains(&key.as_str()) {
                return Err(RequestError::Value(format!(
                    "the {what} have no option {key:?}"
                )));
            }
        }
        Ok(Self { what, entries })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn required(&self, key: &str) -> std::result::Result<&'a Value, RequestError> {
        self.get(key)
            .ok_or_else(|| RequestError::Value(format!("the {} name no {key}", self.what)))
    }

    fn mistyped(&self, key: &str, kind: &str, value: &Value) -> RequestError {
        RequestError::Type(format!(
            "the {} option {key} must be {kind}, got {}",
            self.what,
            value.repr()
        ))
    }

    fn as_flag(&self, key: &str, value: &Value) -> std::result::Result<bool, RequestError> {
        match value {
            Value::Bool(b) => Ok(*b),
            other => Err(self.mistyped(key, "True or False", other)),
        }
    }

    fn as_count(&self, key: &str, value: &Value) -> std::result::Result<usize, RequestError> {
        match value {
            Value::Int(i) if *i >= 0 => Ok(*i as usize),
            other => Err(self.mistyped(key, "a nonnegative integer", other)),
        }
    }

    fn as_real(&self, key: &str, value: &Value) -> std::result::Result<f64, RequestError> {
        value
            .number()
            .ok_or_else(|| self.mistyped(key, "a number", value))
    }

    fn flag(&self, key: &str) -> std::result::Result<bool, RequestError> {
        self.as_flag(key, self.required(key)?)
    }

    fn count(&self, key: &str) -> std::result::Result<usize, RequestError> {
        self.as_count(key, self.required(key)?)
    }

    fn text(&self, key: &str) -> std::result::Result<&'a str, RequestError> {
        let value = self.required(key)?;
        value
            .as_str()
            .ok_or_else(|| self.mistyped(key, "a string", value))
    }

    /// A number or `None`.
    fn optional_real(&self, key: &str) -> std::result::Result<Option<f64>, RequestError> {
        match self.required(key)? {
            Value::None => Ok(None),
            value => self.as_real(key, value).map(Some),
        }
    }

    fn flag_or(&self, key: &str, default: bool) -> std::result::Result<bool, RequestError> {
        self.get(key).map_or(Ok(default), |v| self.as_flag(key, v))
    }

    fn count_or(&self, key: &str, default: usize) -> std::result::Result<usize, RequestError> {
        self.get(key).map_or(Ok(default), |v| self.as_count(key, v))
    }

    fn real_or(&self, key: &str, default: f64) -> std::result::Result<f64, RequestError> {
        self.get(key).map_or(Ok(default), |v| self.as_real(key, v))
    }
}

/// The SCF controls (`scf_options=`); a control left out takes [`ScfOptions::default`]. An
/// excited state is refused: the force is the derivative of the ground state.
pub fn scf_options(entries: &Entries) -> std::result::Result<ScfOptions, RequestError> {
    let fields = Fields::new(
        "SCF options",
        entries,
        &[
            "max_iterations",
            "tolerance",
            "diis",
            "guesses",
            "symmetrize",
            "excited_state",
        ],
    )?;
    if fields
        .get("excited_state")
        .is_some_and(|v| *v != Value::None)
    {
        return Err(unsupported(
            "excited_state follows one excited state of a molecule; the crystal force of a \
             quantum method differentiates its variational ground state"
                .into(),
        ));
    }
    let default = ScfOptions::default();
    Ok(ScfOptions {
        max_iterations: fields.count_or("max_iterations", default.max_iterations)?,
        tolerance: fields.real_or("tolerance", default.tolerance)?,
        diis: fields.flag_or("diis", default.diis)?,
        guesses: fields.count_or("guesses", default.guesses)?,
        // Passed on as asked: the supercell SCF refuses it by name.
        symmetrize: request::scf_symmetrize(fields.get("symmetrize"), default.symmetrize)?,
    })
}

/// The quantum problem options, every one named (the calculator passes them all): the mapping,
/// the sector and whether it is the symmetry sector, the sparse matrix, the singles, the pool, the precision, the tapering and the
/// register-free flag, which must be off (a shot-based problem holds no state vector to difference
/// energies of). The problem stores no dense matrix and measures nothing.
pub fn problem_options(entries: &Entries) -> std::result::Result<ProblemOptions, RequestError> {
    let fields = Fields::new(
        "quantum problem options",
        entries,
        &[
            "mapping",
            "sector",
            "symmetry_sector",
            "sparse",
            "include_singles",
            "pool",
            "precision",
            "taper",
            "register_free",
        ],
    )?;
    if fields.flag("register_free")? {
        return Err(unsupported(
            "a shot-based (register-free) problem holds no state vector: the crystal force of a \
             quantum method differences state-vector energies"
                .into(),
        ));
    }
    Ok(ProblemOptions {
        mapping: fields.text("mapping")?.to_string(),
        sector: fields.flag("sector")?,
        symmetry_sector: fields.flag("symmetry_sector")?,
        dense: false,
        include_singles: fields.flag("include_singles")?,
        sparse: fields.flag("sparse")?,
        pool: fields.text("pool")?.to_string(),
        precision: Precision::parse(fields.text("precision")?)?,
        taper: fields.flag("taper")?,
        register_free: false,
        measurement: Measurement::Qwc,
        bloch_momentum: None,
        // The finite-difference crystal force builds collinear models only (a spinor model is
        // refused before its problem is built), and a scalar crystal's pruning never reads it.
        whole_pool: None,
    })
}

/// The Hamiltonian-variational ansatz options (`ansatz={"name": "hva", ...}` without the name);
/// an option left out takes [`HvaOptions::default`].
pub fn hva_options(entries: &Entries) -> std::result::Result<HvaOptions, RequestError> {
    let fields = Fields::new(
        "HVA options",
        entries,
        &["layers", "evolution", "order", "steps", "seed_angle"],
    )?;
    let default = HvaOptions::default();
    Ok(HvaOptions {
        layers: fields.count_or("layers", default.layers)?,
        evolution: match fields.get("evolution") {
            Some(_) => fields.text("evolution")?.to_string(),
            None => default.evolution,
        },
        order: fields.count_or("order", default.order)?,
        steps: fields.count_or("steps", default.steps)?,
        seed_angle: fields.real_or("seed_angle", default.seed_angle)?,
    })
}

/// The ground-state solve, every option named (the calculator passes them all).
pub fn ground_solve(entries: &Entries) -> std::result::Result<GroundSolve, RequestError> {
    let fields = Fields::new(
        "solve options",
        entries,
        &[
            "adapt",
            "trotter",
            "quenching",
            "tetris",
            "prune",
            "max_growth",
            "gradient_tolerance",
            "energy_tolerance",
            "optimizer",
            "max_iterations",
            "max_evaluations",
            "tolerance",
            "track_best",
        ],
    )?;
    Ok(GroundSolve {
        adapt: fields.flag("adapt")?,
        trotter: fields.flag("trotter")?,
        quenching: fields.flag("quenching")?,
        tetris: fields.flag("tetris")?,
        prune: fields.flag("prune")?,
        max_growth: fields.count("max_growth")?,
        gradient_tolerance: fields.optional_real("gradient_tolerance")?,
        energy_tolerance: fields.optional_real("energy_tolerance")?,
        optimizer: optimizer::Method::parse(fields.text("optimizer")?)?,
        max_iterations: fields.count("max_iterations")?,
        max_evaluations: fields.count("max_evaluations")?,
        tolerance: fields.optional_real("tolerance")?,
        track_best: fields.flag("track_best")?,
    })
}

/// `values` (Bohr) in Angstrom, as the interface converts a geometry for ASE.
fn to_angstrom(rows: &[[f64; 3]]) -> Result<Vec<[f64; 3]>> {
    let flat: Vec<f64> = rows.iter().flatten().copied().collect();
    let converted = units::to_user(&flat, Quantity::Length, false, 1)?;
    Ok(converted
        .chunks_exact(3)
        .map(|r| [r[0], r[1], r[2]])
        .collect())
}

impl PeriodicQuantum {
    /// The request validated: the method's crystal force must be one this runner can give
    /// ([`refuse_finite_difference`]) and every stage's options parse.
    pub fn parse(request: Request<'_>) -> std::result::Result<Self, RequestError> {
        refuse_finite_difference(methods::resolve(request.method)?, &[])?;
        Ok(Self {
            supercell: request.supercell,
            electrons: request.electrons,
            scf: scf_options(request.scf)?,
            model: ModelChoice {
                orbitals: CrystalOrbitals::parse(request.crystal_orbitals)?,
                active_space: request.active_space,
                representation: Representation::parse(request.representation, request.truncation)?,
            },
            problem: problem_options(request.problem)?,
            hva: request.hva.map(hva_options).transpose()?,
            solve: ground_solve(request.solve)?,
        })
    }

    /// The variational ground energy of the supercell at `geometry` (Bohr, the primitive cell;
    /// `moments`, one initial magnetic moment per primitive atom), with the number of primitive
    /// cells and what the solve reported. The stages run in the calculator's order: the supercell
    /// integrals, the electron counts of the repeated moments, the restricted or unrestricted
    /// Hartree-Fock reference, the model, the problem (with the crystal momentum of a Bloch
    /// model), the ansatz and the solve.
    pub fn supercell_energy(
        &self,
        ctx: &Context,
        geometry: &Geometry,
        moments: &[f64],
    ) -> Result<SupercellEnergy> {
        if moments.len() != geometry.numbers().len() {
            return Err(Error::Invalid("one moment per atom".into()));
        }
        let cell = &self.supercell;
        match cell.precision {
            Precision::Float64 => self.supercell_energy_of(
                MolecularIntegrals::supercell(
                    ctx,
                    geometry,
                    cell.mesh,
                    &cell.basis_spec,
                    cell.spacing_bohr,
                    cell.cholesky_tolerance,
                )?,
                geometry,
                moments,
            ),
            Precision::Float32 => self.supercell_energy_of(
                MolecularIntegrals::<f32>::supercell_in(
                    ctx,
                    geometry,
                    cell.mesh,
                    &cell.basis_spec,
                    cell.spacing_bohr,
                    cell.cholesky_tolerance,
                )?,
                geometry,
                moments,
            ),
        }
    }

    /// [`Self::supercell_energy`] from the supercell integrals, in their scalar.
    fn supercell_energy_of<R: MolecularReal>(
        &self,
        integrals: MolecularIntegrals<R>,
        geometry: &Geometry,
        moments: &[f64],
    ) -> Result<SupercellEnergy> {
        let cell = &self.supercell;
        let cells = integrals
            .supercell
            .as_ref()
            .ok_or_else(|| Error::Invalid("these integrals are not a periodic supercell".into()))?
            .n_cells();
        let repeated = repeat_cell(
            geometry.cell(),
            geometry.positions(),
            geometry.numbers(),
            cell.mesh,
        )?;
        let repeated_moments: Vec<f64> = repeated.source.iter().map(|&i| moments[i]).collect();
        let particles = integrals.particles_from_moments(
            self.electrons.charge,
            &repeated_moments,
            self.electrons.n_electrons,
        )?;
        if integrals.has_spin_orbit() {
            return Err(Error::Unsupported(
                "the finite-difference crystal force runs on a Gaussian supercell, which has no \
                 spin-orbit term; this supercell has one"
                    .into(),
            ));
        }
        let kind = if particles[0] == particles[1] {
            "rhf"
        } else {
            "uhf"
        };
        let reference = integrals.mean_field(kind, particles, &self.scf)?;
        let active = self.model.active_space.as_deref();
        let (model, momentum) = match self.model.orbitals {
            CrystalOrbitals::KSpace => {
                let (model, momentum) =
                    reference.bloch_model(&integrals, active, self.model.representation)?;
                // The momentum the interface hands back to the problem: its mesh and labels.
                let momentum = CrystalMomentum::new(momentum.mesh, momentum.orbital_k)?;
                (model, Some(momentum))
            }
            CrystalOrbitals::RealSpace => {
                let model =
                    if active.is_none() && self.model.representation == Representation::Dense {
                        reference.model(&integrals)?
                    } else {
                        Arc::new(reference.active_model_with(
                            &integrals,
                            active.unwrap_or("{}"),
                            self.model.representation,
                        )?)
                    };
                (model, None)
            }
        };
        if model.spinor {
            return Err(Error::Unsupported(
                "the finite-difference crystal force builds collinear models; this one is a \
                 spinor"
                    .into(),
            ));
        }
        let options = ProblemOptions {
            bloch_momentum: momentum,
            ..self.problem.clone()
        };
        let mut problem = model.problem_with(&integrals.context, &options)?;
        if let Some(hva) = &self.hva {
            problem = problem.with_hva(hva)?;
        }
        let solved = problem.solve_sequence(&self.solve.options(None, None), None, None)?;
        Ok(SupercellEnergy {
            energy: solved.energy,
            cells,
            converged: solved.success,
            message: solved.message,
            inner_failures: solved
                .iterations
                .iter()
                .enumerate()
                .filter(|(_, it)| !it.success)
                .map(|(step, it)| (step + 1, it.message.clone()))
                .collect(),
            notes: solved.notes,
        })
    }

    /// The energy per primitive cell (Hartree) at `geometry` as the calculator reports it (the
    /// supercell energy in eV per cell, `get_potential_energy`, read back in Hartree), with what
    /// the solve reported.
    pub fn energy_per_cell(
        &self,
        ctx: &Context,
        geometry: &Geometry,
        moments: &[f64],
    ) -> Result<(f64, SupercellEnergy)> {
        let solved = self.supercell_energy(ctx, geometry, moments)?;
        let reported = units::to_user(
            &[solved.energy],
            Quantity::Energy,
            false,
            solved.cells as u64,
        )?[0];
        let energy = EnergyConversion::ToHartree(energy_factor("eV")?).apply(reported);
        Ok((energy, solved))
    }

    /// The central-difference force on each primitive atom of `geometry` (Bohr): every atom
    /// moves by plus and minus [`FORCE_STEP`] along each axis, and each displaced energy per cell
    /// is a full calculation of this request. Displacing a primitive atom moves every image of
    /// it, so the derivative of the energy per cell is the force on that atom. The geometry is
    /// displaced as the interface displaces an ASE structure: the positions and the cell in
    /// Angstrom, the atom moved by the step in Angstrom, the result read back in Bohr.
    pub fn finite_difference_forces(
        &self,
        ctx: &Context,
        geometry: &Geometry,
        moments: &[f64],
    ) -> Result<FiniteDifferenceForces> {
        let numbers = geometry.numbers().to_vec();
        let positions = to_angstrom(geometry.positions())?;
        let lattice = to_angstrom(geometry.cell())?;
        let lattice = [lattice[0], lattice[1], lattice[2]];
        let step = units::to_user(&[FORCE_STEP], Quantity::Length, false, 1)?[0];
        let mut energies_plus = vec![[0.; 3]; numbers.len()];
        let mut energies_minus = vec![[0.; 3]; numbers.len()];
        let mut warnings = Vec::new();
        for atom in 0..numbers.len() {
            for axis in 0..3 {
                for (sign, energies) in [(1.0, &mut energies_plus), (-1.0, &mut energies_minus)] {
                    let moved = derived::displaced(positions.clone(), atom, axis, sign, step)?;
                    let displaced = Geometry::new(
                        numbers.clone(),
                        moved,
                        lattice,
                        geometry.pbc(),
                        LengthUnit::Angstrom,
                    )?;
                    let (energy, solved) = self.energy_per_cell(ctx, &displaced, moments)?;
                    energies[atom][axis] = energy;
                    let label = format!(
                        "displaced run (atom {atom}, {}{}h)",
                        ["x", "y", "z"][axis],
                        if sign > 0. { "+" } else { "-" }
                    );
                    warnings.extend(solved.warnings(&label));
                    // The displaced run's arrays go back to the system before the next one.
                    mandacaru_math::release_freed_memory();
                }
            }
        }
        let difference = periodic_quantum_forces_fd(&energies_plus, &energies_minus, FORCE_STEP)?;
        Ok(FiniteDifferenceForces {
            energies_plus,
            energies_minus,
            forces: difference.forces,
            scheme: difference.scheme,
            step_bohr: FORCE_STEP,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(pairs: &[(&str, Value)]) -> Entries {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    fn problem() -> Entries {
        entries(&[
            ("mapping", Value::Str("jordan_wigner".into())),
            ("sector", Value::Bool(true)),
            ("symmetry_sector", Value::Bool(false)),
            ("sparse", Value::Bool(false)),
            ("include_singles", Value::Bool(true)),
            ("pool", Value::Str("fermionic".into())),
            ("precision", Value::Str("float64".into())),
            ("taper", Value::Bool(false)),
            ("register_free", Value::Bool(false)),
        ])
    }

    fn refused(error: RequestError) -> String {
        match error {
            RequestError::Engine(Error::Unsupported(message)) => message,
            other => panic!("expected a refusal by name, got {other:?}"),
        }
    }

    #[test]
    fn a_search_and_a_method_without_a_crystal_form_are_refused_by_name() {
        for name in ["vasqa", "valsqa", "subspace-vasqa", "subspace-valsqa"] {
            let capability = methods::resolve(name).unwrap();
            let message = refused(refuse_finite_difference(capability, &[]).unwrap_err());
            assert!(message.contains(name) && message.contains("separate search"));
        }
        for name in ["vqe", "adapt-vqe"] {
            refuse_finite_difference(methods::resolve(name).unwrap(), &[]).unwrap();
        }
        let dft = methods::resolve("dft").unwrap();
        assert!(matches!(
            refuse_finite_difference(dft, &[]),
            Err(RequestError::Value(_))
        ));
    }

    #[test]
    fn a_supplied_hamiltonian_is_refused_by_name() {
        let vqe = methods::resolve("vqe").unwrap();
        for name in SUPPLIED_HAMILTONIANS {
            let message = refused(refuse_finite_difference(vqe, &[name]).unwrap_err());
            assert!(message.starts_with(&format!("{name}= supplies the Hamiltonian")));
        }
        assert!(matches!(
            refuse_finite_difference(vqe, &["basis"]),
            Err(RequestError::Value(_))
        ));
    }

    #[test]
    fn a_displaced_solve_that_did_not_converge_says_so_by_displacement() {
        let mut solved = SupercellEnergy {
            energy: -1.,
            cells: 2,
            converged: true,
            message: "converged".into(),
            inner_failures: vec![],
            notes: vec![],
        };
        assert!(solved.warnings("run").is_empty());
        solved.notes.push("a note".into());
        solved.converged = false;
        solved.message = "maximum growth".into();
        assert_eq!(
            solved.warnings("run"),
            [
                "run: a note",
                "run: the solve did not converge (maximum growth)"
            ]
        );
        solved.inner_failures.push((2, "line search".into()));
        assert!(solved.warnings("run")[1]
            .contains("did not converge in 1 inner minimizations; last message: 'line search'"));
    }

    #[test]
    fn state_carried_between_runs_is_refused_by_name() {
        for key in NOT_RERUN {
            let mut options = problem();
            options.push((key.to_string(), Value::Other("<object>".into())));
            assert!(refused(problem_options(&options).unwrap_err()).starts_with(key));
        }
        // Unset, they are no request at all.
        let mut options = problem();
        options.push(("resume".into(), Value::None));
        options.push(("checkpoint_every".into(), Value::Int(0)));
        problem_options(&options).unwrap();
    }

    #[test]
    fn a_shot_based_problem_and_an_excited_state_are_refused_by_name() {
        let mut options = problem();
        options.retain(|(k, _)| k != "register_free");
        options.push(("register_free".into(), Value::Bool(true)));
        assert!(refused(problem_options(&options).unwrap_err()).contains("state vector"));
        let scf = entries(&[("excited_state", Value::Other("<target>".into()))]);
        assert!(refused(scf_options(&scf).unwrap_err()).contains("excited_state"));
    }

    #[test]
    fn left_out_controls_take_the_stage_defaults_and_unknown_ones_raise() {
        let scf = scf_options(&entries(&[("tolerance", Value::Float(1e-10))])).unwrap();
        assert_eq!(scf.tolerance, 1e-10);
        assert_eq!(scf.max_iterations, ScfOptions::default().max_iterations);
        assert_eq!(
            hva_options(&entries(&[("layers", Value::Int(3))])).unwrap(),
            HvaOptions {
                layers: 3,
                ..HvaOptions::default()
            }
        );
        assert!(matches!(
            scf_options(&entries(&[("level_shift", Value::Float(0.1))])),
            Err(RequestError::Value(_))
        ));
        let mut options = problem();
        options.retain(|(k, _)| k != "pool");
        assert!(matches!(
            problem_options(&options),
            Err(RequestError::Value(m)) if m.contains("pool")
        ));
    }
}
