mod adapt;
mod hessian;
mod options;
mod probes;

pub(crate) use adapt::{converged, grown_operators, screen};
pub use adapt::{prune_candidate, PRUNE_ALPHA, PRUNE_FRACTION, PRUNE_MIN_OPERATORS, PRUNE_RECENT};
pub(crate) use hessian::{
    drop_parameter, drop_parameter_of_inverse, extend_hessian, insert_hessian,
    reset_hessian_parameter,
};
pub use options::{
    CheckpointState, CheckpointWriter, Checkpointing, GroundSolve, Iteration, SeedRelaxation,
    SolveOptions, SolveResult,
};

use super::amplitude::{Scalar, State};
use super::factorized_measurement::FactorizedMeasurement;
use super::{algebra::Generator, evolution, tapering::Taper, Basis, Encoding, Operator};
use mandacaru_math::{storage::Precision, Buffer, Context, Error, Reservation, Result};
use num_complex::Complex;

/// The pool screen takes the support-restricted route when fewer than one amplitude in this many
/// is nonzero. Only a cost threshold: the restricted route gives the dense bits
/// (`Operator::apply_support_into` refuses whenever it could not), so no value depends on it.
const RESTRICTED_SUPPORT: usize = 32;

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
/// What a problem holds its states in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// The particle-number sector: a basis of the determinants with the requested counts.
    Sector,
    /// The whole `2^n` register.
    Register,
    /// No register: the Hamiltonian, the pool and the measured observables are Pauli operators
    /// and nothing else, so no object of size `2^n` or of the sector's size exists. This is the
    /// shot-based mode: only a circuit executor can evaluate it. With `number_conserving`, the
    /// Hamiltonian and every generator are checked algebraically to commute with the alpha and
    /// beta number operators.
    Pauli { number_conserving: bool },
}

impl Space {
    /// The space of a problem: register-free (shot-based) with the sector's number check, else
    /// the particle-number sector or the whole register.
    pub fn of(register_free: bool, sector: bool) -> Self {
        if register_free {
            Space::Pauli {
                number_conserving: sector,
            }
        } else if sector {
            Space::Sector
        } else {
            Space::Register
        }
    }
}

impl Space {
    /// The space a problem is built in for the options a caller holds, with the symmetry sector:
    /// the sector is a state-vector basis of the number sector, restricted once the pool, the
    /// crystal momentum, the point characters and the tapering (the sector of a tapered register
    /// is the image of the same one) are fixed ([`QuantumProblem::attach_register`]). Until then
    /// the problem holds Pauli operators only, so the whole number sector is never listed.
    /// Refuses the symmetry sector with a shot-based run or without the number sector, naming
    /// the combination.
    pub fn requested(register_free: bool, sector: bool, symmetry_sector: bool) -> Result<Self> {
        if !symmetry_sector {
            return Ok(Self::of(register_free, sector));
        }
        if register_free {
            return Err(invalid(
                "the symmetry sector is a state-vector basis; a shot-based run builds none. Use \
                 taper=True to spend symmetry on qubits",
            ));
        }
        if !sector {
            return Err(invalid(
                "the symmetry sector restricts the particle-number sector: it needs the sector \
                 enabled",
            ));
        }
        Ok(Self::Pauli {
            number_conserving: true,
        })
    }
}

/// Which register [`QuantumProblem::attach_register`] builds for a problem that was built
/// without one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Register {
    /// The whole `2^n` register.
    Whole,
    /// The particle-number sector.
    Number,
    /// The particle-number sector restricted to the labels of the reference determinant (the Z2
    /// parities of the Hamiltonian, the crystal momentum and the Abelian point characters).
    Symmetry,
}

/// The symmetry sector a problem's basis is restricted to (`Register::Symmetry`).
#[derive(Clone, Debug)]
pub struct SectorSymmetry {
    /// The labels the sector fixes, and the label of the reference determinant.
    pub labels: mandacaru_algebra::SectorLabels,
    /// The determinants of the particle-number sector this sector is a part of (the basis holds
    /// `basis.len()` of them).
    pub number_dimension: usize,
    /// What the sector's own Z2 search ignored and dropped from the Hamiltonian
    /// ([`crate::tapering::Taper::cleaned`]): the one owner of that fact for an untapered problem.
    /// `None` on a tapered problem, whose tapering report holds it (the sector there takes the
    /// generators the problem was tapered by and finds nothing).
    pub cut: Option<crate::tapering::TaperReport>,
}

/// The refusal of a state-vector operation on a register-free problem, naming the operation.
pub fn register_free_refusal(what: &str) -> Error {
    Error::Invalid(format!(
        "{what} needs a state-vector register, but this problem is register-free (a shot-based \
         run holds Pauli operators only and builds no 2^n or sector-sized object); run with \
         shots=0 on a register that fits in memory"
    ))
}

/// `Basis::check_invariants` when there is a basis; otherwise the commutation of each operator
/// with the particle number operators when the register-free problem asked for it (nothing to
/// check without them). The first refusal is returned.
fn check_invariants<'a, T: Scalar>(
    basis: Option<&Basis>,
    conserved: &[Operator<T>],
    ctx: &Context,
    operators: impl IntoIterator<Item = &'a Operator<T>>,
) -> Result<()> {
    if let Some(basis) = basis {
        return basis.check_invariants(operators);
    }
    for operator in operators {
        for number in conserved {
            if !operator.commutes_with(ctx, number)? {
                return Err(invalid(
                    "operator does not preserve the requested particle sector",
                ));
            }
        }
    }
    Ok(())
}
pub type GrowthObserver<'a, T = f64> = dyn FnMut(&[usize], &[T], T) -> Result<()> + 'a;

/// External circuit execution. Optimization and operator construction stay native. A circuit
/// executor is an outside interface that works in float64 (the SDKs of the hardware and the
/// simulators): [`crate::execution::CircuitExecution`] serves a problem of any precision `T` and
/// meets that interface at one place, widening the angles exactly on the way out and rounding the
/// energies, gradients and states it reads once into `T` on the way in.
pub trait Execution<T: Scalar = f64> {
    fn evaluate(
        &mut self,
        problem: &QuantumProblem<T>,
        indices: &[usize],
        parameters: &[T],
        gradients: bool,
    ) -> Result<evolution::Evaluation<T>>;
    /// The standard error (Hartree) of the measured energy `energy`, `None` for an executor that
    /// measured none.
    fn standard_error(&self, energy: T) -> Option<f64> {
        let _ = energy;
        None
    }
    fn pool_gradients(
        &mut self,
        problem: &QuantumProblem<T>,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<Vec<T>>;
    fn evaluate_row(
        &mut self,
        problem: &QuantumProblem<T>,
        ref_row: usize,
        indices: &[usize],
        parameters: &[T],
        gradients: bool,
    ) -> Result<evolution::Evaluation<T>> {
        let _ = (problem, ref_row, indices, parameters, gradients);
        Err(Error::Unsupported(
            "this executor does not support multi-reference subspace evaluation".into(),
        ))
    }
    fn pool_gradients_row(
        &mut self,
        problem: &QuantumProblem<T>,
        ref_row: usize,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<Vec<T>> {
        let _ = (problem, ref_row, indices, parameters);
        Err(Error::Unsupported(
            "this executor does not support multi-reference subspace pool gradients".into(),
        ))
    }
}

pub struct QuantumProblem<T: Scalar = f64> {
    pub context: Context,
    pub encoding: Encoding,
    pub hamiltonian: Operator<T>,
    /// The state-vector register (the particle sector or the whole register), or `None` for a
    /// register-free problem: Pauli operators only, built for shot-based execution, where no
    /// `2^n` or sector-sized object may exist. Read it through [`QuantumProblem::register`].
    pub basis: Option<Basis>,
    /// The alpha and beta number operators a register-free problem checks its Hamiltonian and
    /// pool generators against (algebraically, in place of `Basis::check_invariant`); empty when
    /// a basis checks them, or when the register-free problem asked for no check.
    pub conserved: Vec<Operator<T>>,
    pub pool: Vec<Generator<T>>,
    pub dense: Option<Buffer<Complex<T>>>,
    pub sparse: Option<mandacaru_algebra::sparse::SparseMatrix<T>>,
    pub pool_screenable: Vec<bool>,
    pub growth_members: Vec<Vec<usize>>,
    pub hva: Option<crate::hva::HVA<T>>,
    /// The name of the pool `pool` was built from (`pools::kind` describes it).
    pub pool_name: String,
    /// Whether the electron count is the one conserved number: a spinor (generalized-orbital)
    /// model, whose states mix alpha and beta slots, so its sector is every determinant of
    /// `N_alpha + N_beta` electrons and the slot labels carry no spin (`QuantumProblem::spinor_in`).
    /// A collinear problem conserves both counts.
    pub total_number: bool,
    /// The Z2 symmetries removed from the register, when [`QuantumProblem::taper`] found any. Then
    /// `hamiltonian`, `pool` and `basis` live on the tapered register while `encoding` still
    /// describes the fermionic problem.
    pub taper: Option<Taper>,
    /// The pool generators dropped as symmetry-changing by `taper`: their index in the pool as
    /// built, and their label.
    pub dropped: Vec<(usize, String)>,
    /// The `O(M)` basis-rotation measurement of the energy, when the problem was built from a
    /// molecular model and asked for it (`QuantumProblem::factorize`). Circuit execution then
    /// measures the energy in its `L + 1` bases instead of the qubit-wise commuting groups of
    /// `hamiltonian`; pool gradients stay on the commuting groups.
    pub factorized: Option<FactorizedMeasurement<T>>,
    pub momentum: Option<mandacaru_algebra::CrystalMomentum>,
    pub point_symmetry: Option<mandacaru_algebra::CrystalPointSymmetry>,
    /// What the point group did to the pool, the one owner of the pruned count the run log
    /// states ([`crate::symmetries::PoolPruning`]); `None` when nothing asked for a pruning.
    pub pool_pruning: Option<crate::symmetries::PoolPruning>,
    /// The symmetry sector `basis` is restricted to, when [`QuantumProblem::attach_register`]
    /// built it so, with the labels in the untapered register's bit order. On a tapered problem
    /// `basis` is the image of this sector on the tapered register; `taper` is a field of its
    /// own, never this one.
    pub symmetry_sector: Option<SectorSymmetry>,
    pub(crate) _pool_metadata: Reservation,
}
/// Shared slot capturing `(parameters, energy, gradient, state, centered_hpsi)` at an optimizer's
/// evaluated step (`centered_hpsi` is `Some` when the gradient pass left `(H - I) psi` intact).
pub(crate) struct CapturedPoint<T: Scalar> {
    pub parameters: Vec<T>,
    pub energy: T,
    pub gradient: Vec<T>,
    pub state: State<T>,
    pub centered_hpsi: Option<Buffer<Complex<T>>>,
}

/// Shared capture slot filled whenever an optimizer requests the deferred gradient of a trial.
pub(crate) type CapturedScreen<T> = std::rc::Rc<std::cell::RefCell<Option<CapturedPoint<T>>>>;

struct PoolBuild<'a> {
    pool_name: &'a str,
    total_number: bool,
    dense: bool,
    singles: bool,
}

impl<T: Scalar> QuantumProblem<T> {
    pub fn new(
        ctx: &Context,
        encoding: Encoding,
        hamiltonian: Operator<T>,
        sector: bool,
        dense: bool,
        singles: bool,
    ) -> Result<Self> {
        let space = if sector {
            Space::Sector
        } else {
            Space::Register
        };
        Self::new_in(ctx, encoding, hamiltonian, space, dense, singles)
    }

    /// A problem in the given [`Space`]: the particle sector, the whole register, or no register
    /// at all (Pauli operators only, for shot-based execution).
    pub fn new_in(
        ctx: &Context,
        encoding: Encoding,
        hamiltonian: Operator<T>,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<Self> {
        if hamiltonian.n != encoding.n_qubits() || !hamiltonian.is_hermitian() {
            return Err(invalid(
                "Hamiltonian must be Hermitian and match its encoding",
            ));
        }
        if !matches!(space, Space::Register) && Self::spin_mixed(ctx, &encoding, &hamiltonian)? {
            return Err(Error::Unsupported(
                "the Hamiltonian mixes alpha and beta spin orbitals (a spinor model): it conserves \
                 the electron count only, so a per-spin particle sector cannot hold it. A supplied \
                 Hamiltonian is built as a spinor problem on its own; a Hamiltonian file of one is \
                 flagged when it is saved (`save_hamiltonian(..., spinor=True)`, schema version 2), \
                 and this file is not"
                    .into(),
            ));
        }
        let (basis, conserved) = match space {
            Space::Sector => (Some(Basis::new(ctx, &encoding, true)?), Vec::new()),
            Space::Register => (Some(Basis::new(ctx, &encoding, false)?), Vec::new()),
            Space::Pauli { number_conserving } => {
                if dense {
                    return Err(register_free_refusal("a dense Hamiltonian matrix"));
                }
                let conserved = if number_conserving {
                    encoding.number_operators::<T>(ctx)?.into()
                } else {
                    Vec::new()
                };
                (None, conserved)
            }
        };
        Self::build_with_pool(
            ctx,
            encoding,
            hamiltonian,
            basis,
            conserved,
            PoolBuild {
                pool_name: "fermionic",
                total_number: false,
                dense,
                singles,
            },
        )
    }

    /// Whether `hamiltonian` conserves the electron count but not the alpha and beta counts
    /// separately: its spin slots are not spins, so only a spinor problem can hold it. A
    /// Hamiltonian that conserves both counts, or conserves no count, is not spin-mixed (the
    /// first is collinear, the second is refused by whichever problem it reaches). The
    /// `parity_reduced` register has no alpha parity to test, so it is never spin-mixed.
    pub fn spin_mixed(
        ctx: &Context,
        encoding: &Encoding,
        hamiltonian: &Operator<T>,
    ) -> Result<bool> {
        if encoding.mapping == "parity_reduced" || hamiltonian.n != encoding.n_qubits() {
            return Ok(false);
        }
        let [alpha, beta] = encoding.number_operators::<T>(ctx)?;
        if hamiltonian.commutes_with(ctx, &alpha)? {
            return Ok(false);
        }
        let total = alpha.add(ctx, &beta, Complex::new(T::ONE, T::ZERO))?;
        hamiltonian.commutes_with(ctx, &total)
    }

    /// The problem of a Hamiltonian that arrives as an operator (supplied, or read from a file
    /// that records no spinor flag): a spinor problem when it is spin-mixed (see
    /// [`Self::spin_mixed`]), the collinear per-spin one otherwise.
    pub fn from_operator_in(
        ctx: &Context,
        encoding: Encoding,
        hamiltonian: Operator<T>,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<Self> {
        if Self::spin_mixed(ctx, &encoding, &hamiltonian)? {
            Self::spinor_in(ctx, encoding, hamiltonian, space, dense, singles)
        } else {
            Self::new_in(ctx, encoding, hamiltonian, space, dense, singles)
        }
    }

    /// Construct a relativistic two-component spinor / GHF problem conserving total particle number
    /// with the `"spin-orbit"` excitation pool (allowing spin-flipping SOC couplings).
    pub fn spinor_in(
        ctx: &Context,
        encoding: Encoding,
        hamiltonian: Operator<T>,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<Self> {
        if hamiltonian.n != encoding.n_qubits() || !hamiltonian.is_hermitian() {
            return Err(invalid(
                "Hamiltonian must be Hermitian and match its encoding",
            ));
        }
        let (basis, conserved) = match space {
            Space::Sector => (Some(Basis::total_number(ctx, &encoding)?), Vec::new()),
            Space::Register => (Some(Basis::new(ctx, &encoding, false)?), Vec::new()),
            Space::Pauli { number_conserving } => {
                if dense {
                    return Err(register_free_refusal("a dense Hamiltonian matrix"));
                }
                let mut ops = Vec::new();
                if number_conserving {
                    let [na, nb] = encoding.number_operators::<T>(ctx)?;
                    ops.push(na.add(ctx, &nb, Complex::new(T::ONE, T::ZERO))?);
                }
                (None, ops)
            }
        };
        Self::build_with_pool(
            ctx,
            encoding,
            hamiltonian,
            basis,
            conserved,
            PoolBuild {
                pool_name: "spin-orbit",
                total_number: true,
                dense,
                singles,
            },
        )
    }

    fn build_with_pool(
        ctx: &Context,
        encoding: Encoding,
        hamiltonian: Operator<T>,
        basis: Option<Basis>,
        conserved: Vec<Operator<T>>,
        spec: PoolBuild<'_>,
    ) -> Result<Self> {
        let PoolBuild {
            pool_name,
            total_number,
            dense,
            singles,
        } = spec;
        check_invariants(basis.as_ref(), &conserved, ctx, [&hamiltonian])?;
        let built = crate::pools::build::<T>(ctx, &encoding, pool_name, singles)?;
        let pool = built.operators;
        check_invariants(
            basis.as_ref(),
            &conserved,
            ctx,
            pool.iter().map(|g| &g.operator),
        )?;
        let dense = match (&basis, dense) {
            (Some(basis), true) => Some(hamiltonian.dense(ctx, basis)?),
            _ => None,
        };
        Ok(Self {
            context: ctx.clone(),
            encoding,
            hamiltonian,
            basis,
            conserved,
            pool,
            dense,
            sparse: None,
            pool_screenable: built.screenable,
            growth_members: built.growth_members,
            hva: None,
            pool_name: pool_name.into(),
            total_number,
            taper: None,
            dropped: Vec::new(),
            factorized: None,
            momentum: None,
            point_symmetry: None,
            pool_pruning: None,
            symmetry_sector: None,
            _pool_metadata: built.memory,
        })
    }
    /// Whether this problem holds no state-vector register (see [`Space::Pauli`]).
    pub fn is_register_free(&self) -> bool {
        self.basis.is_none()
    }
    /// The state-vector register, or a refusal that names `what` needed it. Every state-vector
    /// method reaches the basis through here, so a register-free problem can never compute one
    /// silently.
    pub fn register(&self, what: &str) -> Result<&Basis> {
        self.basis
            .as_ref()
            .ok_or_else(|| register_free_refusal(what))
    }
    /// Check that `operator` preserves the particle sector: with the basis when there is one,
    /// with the number operators when the problem is register-free and asked for the check.
    pub fn check_invariant(&self, operator: &Operator<T>) -> Result<()> {
        check_invariants(
            self.basis.as_ref(),
            &self.conserved,
            &self.context,
            [operator],
        )
    }
    /// The state a result carries: the prepared one, or the empty state of a register-free problem.
    pub(crate) fn result_state(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
    ) -> Result<State<T>> {
        if self.is_register_free() {
            return State::zeros(&self.context, 0);
        }
        self.prepare_state(indices, parameters, trotter)
    }
    /// `<r| [H, G_k] |r>` for every pool generator at the reference determinant `r`: the first
    /// ADAPT screening of a register-free problem, exact, with no state. Each commutator is
    /// never formed: only its `x == 0` strings are summed, from the terms of the Hamiltonian that
    /// share an `x` mask with the generator (the same bits as the formed commutator's
    /// expectation), so a generator costs its own terms times the Hamiltonian terms of equal `x`,
    /// not the whole Hamiltonian.
    pub(crate) fn reference_gradients(&self) -> Result<Vec<T>> {
        let reference = self.register_reference();
        let _stage = self.context.stage("pool commutators");
        self.pool
            .iter()
            .map(|g| {
                Ok(self
                    .hamiltonian
                    .commutator_expectation_at(&g.operator, reference)?
                    .re)
            })
            .collect()
    }
    /// The register width the Hamiltonian and the states live on: the encoding's, or the tapered
    /// one.
    pub fn n_qubits(&self) -> usize {
        self.hamiltonian.n
    }
    /// The reference determinant on that register (occupation bits, qubit zero the most
    /// significant).
    pub fn register_reference(&self) -> u64 {
        let reference = self.encoding.reference();
        self.taper.as_ref().map_or(reference, |t| t.bits(reference))
    }
    /// The precision of the problem's numbers and states: that of its real type.
    pub fn precision(&self) -> Precision {
        T::PRECISION
    }
    /// Build and keep the sparse matrix of the Hamiltonian on the register (refused when the
    /// problem is register-free).
    pub fn attach_sparse(&mut self) -> Result<()> {
        let matrix = mandacaru_algebra::sparse::SparseMatrix::new(
            &self.context,
            self.register("a sparse Hamiltonian matrix")?,
            &self.hamiltonian,
        )?;
        self.sparse = Some(matrix);
        Ok(())
    }
    /// Measure the energy of circuit executions in the `L + 1` bases of `plan`, the double
    /// factorization of the molecular model this problem was built from. Maps the plan onto this
    /// problem's encoding (`jordan_wigner`, `parity`, `parity_reduced`, or `bravyi_kitaev`) and
    /// Z2 taper when present, and works with HVA as well as excitation/Pauli pools. Refuses a plan
    /// of another register width.
    pub fn factorize(&mut self, plan: FactorizedMeasurement<T>) -> Result<()> {
        if plan
            .bases
            .iter()
            .any(|b| b.observable.n != self.encoding.modes)
        {
            return Err(invalid("the measurement plan is not for this register"));
        }
        let mut mapped = plan.map_encoding(&self.context, &self.encoding)?;
        if let Some(taper) = &self.taper {
            mapped = mapped.map_taper(&self.context, taper)?;
        }
        self.factorized = Some(mapped);
        Ok(())
    }
    pub fn use_pool(&mut self, name: &str, singles: bool) -> Result<()> {
        if self.taper.is_some() {
            return Err(invalid("choose the pool before tapering the register"));
        }
        if self.symmetry_sector.is_some() {
            return Err(invalid(
                "choose the pool before the symmetry sector: the basis was restricted to the \
                 sector with the pool in hand, and a new pool is not checked against it",
            ));
        }
        if self.total_number && !(crate::pools::is_spin_orbit(name) || name == "qubit") {
            return Err(Error::Unsupported(format!(
                "the {name} pool keeps the spin of each excitation, and the spin slots of a \
                 spinor model are not spins: use pool='spin-orbit' or 'spin-orbit-generalized' \
                 (the defaults for a spinor model, which conserve the electron count and mix \
                 the slots) or 'qubit'"
            )));
        }
        let pool = crate::pools::build_with_crystal_symmetry(
            &self.context,
            &self.encoding,
            name,
            singles,
            self.momentum.as_ref(),
            self.point_symmetry.as_ref(),
        )?;
        // The new pool is built already restricted to the point characters the problem holds, so
        // the record is rebuilt against the same pool without them.
        let pruning = match &self.point_symmetry {
            Some(symmetry) => {
                let whole = crate::pools::build_with_crystal_symmetry::<T>(
                    &self.context,
                    &self.encoding,
                    name,
                    singles,
                    self.momentum.as_ref(),
                    None,
                )?;
                Some(crate::symmetries::PoolPruning::Pruned {
                    built: whole.operators.len(),
                    dropped: whole.operators.len().saturating_sub(pool.operators.len()),
                    generators: symmetry.labels.clone(),
                })
            }
            None => None,
        };
        check_invariants(
            self.basis.as_ref(),
            &self.conserved,
            &self.context,
            pool.operators.iter().map(|g| &g.operator),
        )?;
        self.pool = pool.operators;
        self.pool_screenable = pool.screenable;
        self.growth_members = pool.growth_members;
        self._pool_metadata = pool.memory;
        self.pool_name = name.into();
        // The record describes the pool that was pruned, which this one replaces.
        self.pool_pruning = pruning;
        self.hva = None;
        Ok(())
    }
    pub(crate) fn growth_steps(&self, indices: &[usize]) -> Result<usize> {
        let mut count = 0;
        let mut i = 0;
        while i < indices.len() {
            let index = indices[i];
            if index >= self.pool.len() {
                return Err(invalid("generator index exceeds pool"));
            }
            if self.pool_screenable[index] {
                i += 1;
            } else {
                if i + 1 >= indices.len()
                    || !self
                        .growth_members
                        .iter()
                        .any(|m| m.as_slice() == &indices[i..i + 2])
                {
                    return Err(invalid("checkpoint splits a coupled-exchange growth step"));
                }
                i += 2;
            }
            count += 1;
        }
        Ok(count)
    }
}
