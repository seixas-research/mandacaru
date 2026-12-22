//! The quantum problem and the factorized measurement of a molecular [`Model`]. The molecular
//! layer builds the second-quantized model; the quantum layer turns it into a problem, so the
//! constructors live here, as an extension trait on `Model`.
use super::{
    factorized_measurement::FactorizedMeasurement, solver::Register, symmetries::PoolPruning,
    QuantumProblem, Space,
};
use mandacaru_algebra::{CrystalMomentum, Encoding, Operator, PointGroupKind, Scalar};
use mandacaru_math::{storage::Precision, Context, Error, Result};
use mandacaru_molecular::{real::MolecularReal, transform::Model};
use std::any::Any;

/// What the quantum layer builds from a molecular [`Model`].
pub trait ModelProblem {
    /// The `O(M)` basis-rotation measurement plan of the model's energy (see the implementation).
    fn factorized_measurement<T: Scalar>(&self, ctx: &Context) -> Result<FactorizedMeasurement<T>>;
    /// The quantum problem of the model in its particle sector (`sector`) or the whole register.
    fn problem(
        &self,
        ctx: &Context,
        mapping: &str,
        sector: bool,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem>;
    /// The quantum problem of the model in `space` (see [`Space`]).
    fn problem_in(
        &self,
        ctx: &Context,
        mapping: &str,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem>;
    /// The quantum problem of the model as `options` ask for it, in this order: the space and
    /// precision, the pool, the factorized measurement, the crystal momentum (with the model's
    /// point symmetry), the tapering, the symmetry sector (the basis, built last and counted
    /// before it is listed: `ProblemOptions::symmetry_sector`) and the sparse matrix.
    fn problem_with(&self, ctx: &Context, options: &ProblemOptions) -> Result<QuantumProblem> {
        self.problem_with_as::<f64>(ctx, options)
    }
    /// [`Self::problem_with`] at the precision `T`, which `options.precision` must name: the
    /// Hamiltonian of the model is formed from the model's float64 integrals and each Pauli
    /// coefficient is rounded once into `T`, so a float32 problem holds no float64 from its
    /// operator on.
    fn problem_with_as<T: Scalar>(
        &self,
        ctx: &Context,
        options: &ProblemOptions,
    ) -> Result<QuantumProblem<T>>;
    /// [`Self::problem_in`] at the precision `T`.
    fn problem_in_as<T: Scalar>(
        &self,
        ctx: &Context,
        mapping: &str,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem<T>>;
}

/// The Hamiltonian of `model` as an operator over `T`: the model's float64 operator with every
/// Pauli coefficient rounded once into `T` (the operator itself, unmoved, for float64).
fn operator_as<R: MolecularReal, T: Scalar>(
    model: &Model<R>,
    ctx: &Context,
    mapping: &str,
) -> Result<Operator<T>> {
    let wide = model.operator(ctx, mapping)?;
    let any: Box<dyn Any> = Box::new(wide);
    match any.downcast::<Operator<T>>() {
        Ok(same) => Ok(*same),
        Err(other) => match other.downcast::<Operator<R>>() {
            Ok(wide) => wide.rounded(ctx),
            Err(_) => unreachable!("the operator is over float64"),
        },
    }
}

impl<R: MolecularReal> ModelProblem for Model<R> {
    /// The `O(M)` basis-rotation measurement plan of this model's energy, Jordan-Wigner, with the
    /// Givens networks and the diagonal observables.
    ///
    /// A model that holds a double factorization (`two_body` representation `double-factorized`)
    /// is measured from its own leaves, in the parts its operator pairs with themselves
    /// ([`FactorizedMeasurement::from_pairings`], [`FactorizedMeasurement::from_spinor_pairings`]):
    /// the measured operator is the model's `operator()` by construction, with the model's
    /// truncation and, over Bloch orbitals, its crystal-momentum selection. Any other model is
    /// factorized here from its dense tensor: a spinor one takes the complex plan over its `2m`
    /// spinors ([`FactorizedMeasurement::from_spinor`]), a spin-free one must have real integrals.
    fn factorized_measurement<T: Scalar>(&self, ctx: &Context) -> Result<FactorizedMeasurement<T>> {
        plan_of(self, ctx)?.rounded::<T>(ctx)
    }
    fn problem(
        &self,
        ctx: &Context,
        mapping: &str,
        sector: bool,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem> {
        let space = if sector {
            Space::Sector
        } else {
            Space::Register
        };
        self.problem_in(ctx, mapping, space, dense, singles)
    }
    /// The quantum problem of this model in `space` (see [`Space`]).
    ///
    /// For two-component GHF / spinor models (`spinor = true`), occupies `n_e = particles[0] +
    /// particles[1]` lowest spinor orbitals in canonical `[0..n_a, m..m+n_b]` slots, builds the
    /// total-electron-number sector (or register/Pauli space) with the `"spin-orbit"` pool. The
    /// double-group [`mandacaru_algebra::CrystalPointSymmetry`] of a spinor model prunes in
    /// [`ModelProblem::problem_with`].
    fn problem_in(
        &self,
        ctx: &Context,
        mapping: &str,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem> {
        self.problem_in_as::<f64>(ctx, mapping, space, dense, singles)
    }
    fn problem_in_as<T: Scalar>(
        &self,
        ctx: &Context,
        mapping: &str,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem<T>> {
        if self.spinor {
            if mapping == "parity_reduced" {
                return Err(Error::Invalid(
                    "GHF spinors do not have a fixed alpha parity".into(),
                ));
            }
            let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
            let h = operator_as::<R, T>(self, ctx, mapping)?;
            // The characters of a spinor model, a molecule's or a crystal's, prune in
            // `problem_with`, which asks the method whether its pool stays whole: pruning them
            // here would prune the problem of every method, `problem` included.
            return QuantumProblem::spinor_in(ctx, encoding, h, space, dense, singles);
        }
        let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
        let h = operator_as::<R, T>(self, ctx, mapping)?;
        QuantumProblem::new_in(ctx, encoding, h, space, dense, singles)
    }
    fn problem_with_as<T: Scalar>(
        &self,
        ctx: &Context,
        options: &ProblemOptions,
    ) -> Result<QuantumProblem<T>> {
        let precision = <T as mandacaru_math::Real>::PRECISION;
        if options.precision != precision {
            return Err(Error::Invalid(format!(
                "the problem options ask for precision {} but the problem is built in {}",
                options.precision.name(),
                precision.name()
            )));
        }
        if options.sparse && options.dense {
            return Err(Error::Invalid(
                "choose either dense or sparse storage".into(),
            ));
        }
        if options.register_free && (options.sparse || options.dense) {
            return Err(Error::Invalid(
                "a dense or sparse Hamiltonian matrix needs a state-vector register; a register-free (shot-based) problem builds none".into(),
            ));
        }
        // A symmetry sector is attached last, once the pool, the crystal momentum and the point
        // characters are fixed: until then the problem holds Pauli operators only.
        let space = Space::requested(
            options.register_free,
            options.sector,
            options.symmetry_sector,
        )?;
        let mut problem = self.problem_in_as::<T>(
            ctx,
            &options.mapping,
            space,
            options.dense && !options.symmetry_sector,
            options.include_singles,
        )?;
        // The model's own pool (the collinear fermionic one, or the spinor model's spin-orbit one)
        // stays as built; any other name replaces it, and a spinor model refuses the names that
        // keep the spin of an excitation.
        if options.pool != problem.pool_name {
            problem.use_pool(&options.pool, options.include_singles)?;
        }
        // A molecule's point group prunes the pool in place, with the pool final and before the
        // factorized measurement, the momentum, the taper and the sector read it. A method that
        // keeps the whole pool (`options.whole_pool`, with its reason) is left alone.
        prune_by_point_group(self, &mut problem, options.whole_pool.as_deref())?;
        // A spinor crystal's characters are its double group's, labeled like a spinor molecule's:
        // only a method whose pool the point group prunes uses them, and one that keeps the whole
        // pool records why. A scalar crystal's characters prune with its momentum, for every
        // method.
        let labels = self.crystal_point_symmetry.as_ref();
        let spinor_crystal =
            self.spinor && labels.is_some_and(|l| l.kind == PointGroupKind::Crystal);
        let labels = match (&options.whole_pool, spinor_crystal) {
            (Some(reason), true) => {
                problem.pool_pruning = Some(PoolPruning::Skipped(reason.clone()));
                None
            }
            _ => labels,
        };
        // The restrictions filter the problem in place: the problem built above is the only one,
        // not a copy beside it (a copy would hold a second Hamiltonian and a second pool, built
        // whole, while the first still lives).
        if let Some(momentum) = options.bloch_momentum.as_ref() {
            problem.restrict_momentum(momentum)?;
        }
        if let Some(labels) = labels.filter(|_| spinor_crystal || options.bloch_momentum.is_some())
        {
            problem.restrict_point_symmetry(labels)?;
        }
        // The plan is attached after the crystal symmetry, so that no step copies it.
        if options.measurement == Measurement::DoubleFactorized {
            let plan = self.factorized_measurement(ctx)?;
            problem.factorize(plan)?;
        }
        if options.taper {
            problem.taper()?;
        }
        if options.symmetry_sector {
            problem.attach_register(Register::Symmetry, options.dense)?;
        }
        if options.sparse {
            problem.attach_sparse()?;
        }
        Ok(problem)
    }
}

/// The factorized measurement plan of `model` at its own scalar: from its own double-factorized
/// leaves, or from its dense tensor (see [`ModelProblem::factorized_measurement`]).
fn plan_of<R: MolecularReal>(model: &Model<R>, ctx: &Context) -> Result<FactorizedMeasurement<R>> {
    if let Some(factorized) = &model.spinor_factorized {
        return FactorizedMeasurement::from_spinor_pairings(
            ctx,
            factorized.n,
            model.one.as_slice(),
            factorized.pairings().map(|p| (p.sign, p.matrix)),
            model.constant,
        );
    }
    if let Some(factorized) = &model.factorized {
        return FactorizedMeasurement::from_pairings(
            ctx,
            factorized.n,
            model.one.as_slice(),
            factorized.pairings().map(|p| (p.sign, p.matrix)),
            model.constant,
        );
    }
    if model.spinor {
        let two = model.dense_two(ctx, "measurement_scheme='double-factorized'")?;
        return FactorizedMeasurement::from_spinor(
            ctx,
            2 * model.m,
            model.one.as_slice(),
            &two,
            model.constant,
        );
    }
    let (one, two) = (
        model.one.as_slice(),
        model.two_body("measurement_scheme='double-factorized'")?,
    );
    let scale = one
        .iter()
        .fold(R::ONE, |a: R, c| a.larger(c.re.hyp(c.im)))
        .larger(two.max_norm());
    let imaginary = one.iter().fold(R::ZERO, |a, c| a.larger(c.im.mag()));
    if imaginary.larger(two.max_imaginary()) > R::constant(1e-10) * scale {
        return Err(Error::Invalid(
            "the factorized measurement needs real integrals; this model has an imaginary part"
                .into(),
        ));
    }
    let h: Vec<R> = one.iter().map(|c| c.re).collect();
    let eri = two.real_dense(ctx)?;
    FactorizedMeasurement::from_integrals(ctx, model.m, &h, eri.as_slice(), model.constant)
}

/// Prune the pool of `problem` by the point group of a molecular `model` built with the active
/// space's `symmetry` on (it then carries [`Model::orbital_irreps`]): an excitation whose irrep
/// product is not totally symmetric has a zero gradient at a determinant, so it is dropped before
/// the taper. Only orbitals with a signature give characters
/// ([`mandacaru_molecular::irreps::OrbitalIrreps::point_characters`]): when any active orbital has
/// none, the irreps are unavailable, or no generator separates the orbitals, nothing is pruned
/// and the problem records why ([`crate::symmetries::PoolPruning::Skipped`]). A spinor model's
/// irreps are those of its double group (`mandacaru_molecular::spinor_irreps`): the characters of a
/// lifted half turn or mirror are `+-i`, and the same routine prunes. A model without irreps
/// (symmetry off, a crystal) is left to its own routes. With `whole_pool` (the method's reason to
/// keep the pool whole) the pool stays whole and the record says why.
fn prune_by_point_group<R: MolecularReal, T: Scalar>(
    model: &Model<R>,
    problem: &mut QuantumProblem<T>,
    whole_pool: Option<&str>,
) -> Result<()> {
    let Some(irreps) = &model.orbital_irreps else {
        return Ok(());
    };
    if let Some(reason) = whole_pool {
        problem.pool_pruning = Some(PoolPruning::Skipped(reason.to_string()));
        return Ok(());
    }
    // The characters the model carries, or the cause there are none (asked of the irreps again,
    // which decides it in one place).
    let characters = match &model.crystal_point_symmetry {
        Some(characters) => Ok(characters.clone()),
        None => irreps.point_characters(&model.orbital_indices, model)?,
    };
    match characters {
        Ok(characters) => problem.prune_by_point_group(&characters),
        Err(reason) => {
            problem.pool_pruning = Some(PoolPruning::Skipped(reason));
            Ok(())
        }
    }
}

/// How a circuit run measures the energy (`measurement_scheme=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measurement {
    /// The Pauli terms in qubit-wise commuting groups.
    Qwc,
    /// The `L + 1` bases of the double factorization of the molecular integrals.
    DoubleFactorized,
}

impl Measurement {
    /// `"qwc"` or `"double-factorized"`; any other name is refused, naming both.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "qwc" => Ok(Self::Qwc),
            "double-factorized" => Ok(Self::DoubleFactorized),
            other => Err(Error::Invalid(format!(
                "unknown measurement scheme {other:?}; choose 'qwc' or 'double-factorized'"
            ))),
        }
    }
}

/// What the quantum problem of a model is built with ([`ModelProblem::problem_with`]): the
/// mapping, the space (the particle sector or the register, with a state vector or register-free),
/// the stored Hamiltonian matrix, the pool, the state precision, the measurement scheme, the
/// crystal momentum a Bloch model conserves, and the Z2 tapering.
#[derive(Clone, Debug)]
pub struct ProblemOptions {
    pub mapping: String,
    pub sector: bool,
    /// Restrict the particle-number sector to the labels of the reference determinant (the Z2
    /// parities of the Hamiltonian, the crystal momentum and the point characters): the
    /// `sector="symmetry"` option. Needs `sector` and a state-vector register; with `taper` it is
    /// the image of the same sector on the tapered register.
    pub symmetry_sector: bool,
    pub dense: bool,
    pub include_singles: bool,
    pub sparse: bool,
    pub pool: String,
    pub precision: Precision,
    pub taper: bool,
    pub register_free: bool,
    pub measurement: Measurement,
    pub bloch_momentum: Option<CrystalMomentum>,
    /// Why the method keeps the operator pool of a molecule or a spinor crystal whole (`None`: the
    /// point group prunes it): a run that can look for excited states (a pruned pool stays in the
    /// reference's irrep and would skip a lower state of another) or a learned-proposal one (the
    /// proposal graph has the pool as nodes). The text goes in the `pool_pruning` record.
    /// `Capability::whole_pool_reason` in the engine decides it; the pruning of a scalar crystal
    /// (`bloch_momentum`) does not read it.
    pub whole_pool: Option<String>,
}
