//! The quantum problem and the factorized measurement of a molecular [`Model`]. The molecular
//! layer builds the second-quantized model; the quantum layer turns it into a problem, so the
//! constructors live here, as an extension trait on `Model`.
use super::{factorized_measurement::FactorizedMeasurement, QuantumProblem, Space};
use mandacaru_algebra::Encoding;
use mandacaru_math::{Context, Error, Result};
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
}

impl ModelProblem for Model {
    /// The `O(M)` basis-rotation measurement plan of this model's energy: its double
    /// factorization, Jordan-Wigner, with the Givens networks and the diagonal observables.
    /// Refuses a spinor model and complex integrals (the scheme is spin-free and real).
    fn factorized_measurement(&self, ctx: &Context) -> Result<FactorizedMeasurement> {
        if self.spinor {
            return Err(Error::Invalid(
                "the factorized measurement needs a spin-free model; this one is a spinor".into(),
            ));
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
}
