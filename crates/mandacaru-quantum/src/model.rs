//! The quantum problem and the factorized measurement of a molecular [`Model`]. The molecular
//! layer builds the second-quantized model; the quantum layer turns it into a problem, so the
//! constructors live here, as an extension trait on `Model`.
use super::{factorized_measurement::FactorizedMeasurement, QuantumProblem, Space};
use mandacaru_algebra::{CrystalMomentum, Encoding};
use mandacaru_math::{storage::Precision, Context, Error, Result};
use mandacaru_molecular::transform::Model;

/// What the quantum layer builds from a molecular [`Model`].
pub trait ModelProblem {
    /// The `O(M)` basis-rotation measurement plan of the model's energy (see the implementation).
    fn factorized_measurement(&self, ctx: &Context) -> Result<FactorizedMeasurement>;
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
    /// point symmetry), the tapering and the sparse matrix.
    fn problem_with(&self, ctx: &Context, options: &ProblemOptions) -> Result<QuantumProblem>;
}

impl ModelProblem for Model {
    /// The `O(M)` basis-rotation measurement plan of this model's energy: its double
    /// factorization, Jordan-Wigner, with the Givens networks and the diagonal observables.
    /// A spinor model takes the complex plan over its `2m` spinors
    /// ([`FactorizedMeasurement::from_spinor`]); a spin-free one must have real integrals.
    fn factorized_measurement(&self, ctx: &Context) -> Result<FactorizedMeasurement> {
        if self.spinor {
            let two = self.dense_two("measurement_scheme='double-factorized'")?;
            return FactorizedMeasurement::from_spinor(
                ctx,
                2 * self.m,
                self.one.as_slice(),
                two,
                self.constant,
            );
        }
        let (one, two) = (
            self.one.as_slice(),
            self.dense_two("measurement_scheme='double-factorized'")?,
        );
        let scale = one.iter().chain(two).fold(1., |a: f64, c| a.max(c.norm()));
        if one.iter().chain(two).any(|c| c.im.abs() > 1e-10 * scale) {
            return Err(Error::Invalid(
                "the factorized measurement needs real integrals; this model has an imaginary part"
                    .into(),
            ));
        }
        let h: Vec<f64> = one.iter().map(|c| c.re).collect();
        let eri: Vec<f64> = two.iter().map(|c| c.re).collect();
        FactorizedMeasurement::from_integrals(ctx, self.m, &h, &eri, self.constant)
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
    /// total-electron-number sector (or register/Pauli space) with the `"spin-orbit"` pool, and
    /// applies any double-group [`mandacaru_algebra::CrystalPointSymmetry`].
    fn problem_in(
        &self,
        ctx: &Context,
        mapping: &str,
        space: Space,
        dense: bool,
        singles: bool,
    ) -> Result<QuantumProblem> {
        if self.spinor {
            if mapping == "parity_reduced" {
                return Err(Error::Invalid(
                    "GHF spinors do not have a fixed alpha parity".into(),
                ));
            }
            let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
            let h = self.operator(ctx, mapping)?;
            let mut prob = QuantumProblem::spinor_in(ctx, encoding, h, space, dense, singles)?;
            if let Some(sym) = &self.crystal_point_symmetry {
                prob = prob.with_point_symmetry(sym)?;
            }
            return Ok(prob);
        }
        let encoding = Encoding::new(mapping, 2 * self.m, self.particles)?;
        let h = self.operator(ctx, mapping)?;
        QuantumProblem::new_in(ctx, encoding, h, space, dense, singles)
    }
    fn problem_with(&self, ctx: &Context, options: &ProblemOptions) -> Result<QuantumProblem> {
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
        let mut problem = self
            .problem_in(
                ctx,
                &options.mapping,
                Space::of(options.register_free, options.sector),
                options.dense,
                options.include_singles,
            )?
            .with_precision(options.precision);
        // The model's own pool (the collinear fermionic one, or the spinor model's spin-orbit one)
        // stays as built; any other name replaces it, and a spinor model refuses the names that
        // keep the spin of an excitation.
        if options.pool != problem.pool_name {
            problem.use_pool(&options.pool, options.include_singles)?;
        }
        if options.measurement == Measurement::DoubleFactorized {
            let plan = self.factorized_measurement(ctx)?;
            problem.factorize(plan)?;
        }
        if let Some(momentum) = &options.bloch_momentum {
            problem = problem
                .with_crystal_symmetry(Some(momentum), self.crystal_point_symmetry.as_ref())?;
        }
        if options.taper {
            problem.taper()?;
        }
        if options.sparse {
            problem.attach_sparse()?;
        }
        Ok(problem)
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
    pub dense: bool,
    pub include_singles: bool,
    pub sparse: bool,
    pub pool: String,
    pub precision: Precision,
    pub taper: bool,
    pub register_free: bool,
    pub measurement: Measurement,
    pub bloch_momentum: Option<CrystalMomentum>,
}
