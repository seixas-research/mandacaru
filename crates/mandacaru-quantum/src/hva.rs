//! Hamiltonian variational groups with shared-angle product-formula stages.
use super::{algebra::Generator, Encoding, Operator, QuantumProblem, Scalar, Space};
use mandacaru_math::{product, Error, Reservation, Result};
use num_complex::Complex;

/// The options of the Hamiltonian-variational ansatz (`ansatz={"name": "hva", ...}`), with the
/// defaults an option left out takes.
#[derive(Clone, Debug, PartialEq)]
pub struct HvaOptions {
    pub layers: usize,
    /// `"exact"` or `"trotter"`.
    pub evolution: String,
    pub order: usize,
    pub steps: usize,
    pub seed_angle: f64,
}

impl Default for HvaOptions {
    fn default() -> Self {
        Self {
            layers: 2,
            evolution: "exact".into(),
            order: 2,
            steps: 1,
            seed_angle: 0.1,
        }
    }
}

impl<T: Scalar> QuantumProblem<T> {
    /// The same Hamiltonian with the Hamiltonian-variational ansatz of `options` in place of the
    /// pool: rebuilt from the untapered encoding on the same space and precision, restricted to
    /// the same crystal momentum and point symmetry, with the sparse matrix when this problem
    /// holds one.
    ///
    /// A tapered problem is copied ([`QuantumProblem::copy`]: the groups of its decomposition
    /// were tapered with the Hamiltonian, and each commutes with the symmetries, so every stage
    /// stays in the sector) and given the ansatz on its register, which must be the whole tapered
    /// one: a stage of a product formula is a single Pauli term, which leaves the particle-number
    /// sector.
    pub fn with_hva(&self, options: &HvaOptions) -> Result<QuantumProblem<T>> {
        if self.taper.is_some() {
            if self.basis.as_ref().is_some_and(|b| !b.is_register()) {
                return Err(Error::Invalid(
                    "the Hamiltonian-variational ansatz simulates the whole tapered register: its \
                     Trotter stages leave the particle-number sector, so it does not combine with \
                     a tapered sector (sector=False or unset)"
                        .into(),
                ));
            }
            // The untapered branch re-checks every group against the crystal momentum and the
            // point symmetry (`restrict_momentum`, `restrict_point_symmetry`), which reads the
            // charge of each determinant. A tapered problem's determinants are tapered bits, so
            // that check reads none and would pass every group unchecked: refuse instead.
            if self.momentum.is_some() || self.point_symmetry.is_some() {
                return Err(Error::Invalid(
                    "the Hamiltonian-variational ansatz does not combine with taper=True and a \
                     crystal momentum or point symmetry: the groups of a tapered register cannot \
                     be checked against those labels (taper=False keeps the check)"
                        .into(),
                ));
            }
            let mut problem = self.copy()?;
            problem.use_hva(
                options.layers,
                &options.evolution,
                options.order,
                options.steps,
                options.seed_angle,
            )?;
            return Ok(problem);
        }
        if self.symmetry_sector.is_some() {
            return Err(Error::Invalid(
                "the Hamiltonian-variational ansatz is rebuilt on the whole register, and its \
                 Trotter stages leave the number sector: it does not combine with the symmetry \
                 sector"
                    .into(),
            ));
        }
        let encoding = Encoding::new(
            &self.encoding.mapping,
            self.encoding.modes,
            self.encoding.particles,
        )?;
        let h = self.hamiltonian.copy_into(&self.context)?;
        let mut problem = QuantumProblem::new_in(
            &self.context,
            encoding,
            h,
            if self.is_register_free() {
                Space::Pauli {
                    number_conserving: false,
                }
            } else {
                Space::Register
            },
            self.dense.is_some(),
            true,
        )?;
        problem.use_hva(
            options.layers,
            &options.evolution,
            options.order,
            options.steps,
            options.seed_angle,
        )?;
        if let Some(momentum) = &self.momentum {
            problem.restrict_momentum(momentum)?;
        }
        if let Some(point_symmetry) = &self.point_symmetry {
            problem.restrict_point_symmetry(point_symmetry)?;
        }
        if let Some(plan) = &self.factorized {
            problem.factorized = Some(plan.copy_into(&self.context)?);
        }
        if self.sparse.is_some() {
            problem.attach_sparse()?;
        }
        Ok(problem)
    }
}

pub struct HVA<T: Scalar = f64> {
    stages: Vec<Vec<(Operator<T>, T)>>,
    pub seed_angle: T,
    pub trotter: bool,
    _memory: Reservation,
}
pub struct Expanded<'a, T: Scalar = f64> {
    pub operators: Vec<&'a Operator<T>>,
    pub parameters: Vec<T>,
    pub links: Vec<(usize, T)>,
}
impl<T: Scalar> HVA<T> {
    pub fn expand<'a>(
        &'a self,
        pool: &'a [Generator<T>],
        indices: &[usize],
        parameters: &[T],
    ) -> Result<Expanded<'a, T>> {
        if indices.len() != parameters.len() || indices.iter().any(|&i| i >= pool.len()) {
            return Err(Error::Invalid(
                "HVA logical parameters do not match the group sequence".into(),
            ));
        }
        let mut out = Expanded {
            operators: vec![],
            parameters: vec![],
            links: vec![],
        };
        for (j, (&i, &t)) in indices.iter().zip(parameters).enumerate() {
            if !t.is_finite_value() {
                return Err(Error::Invalid("HVA parameters must be finite".into()));
            }
            if self.trotter {
                for (op, weight) in &self.stages[i] {
                    out.operators.push(op);
                    out.parameters.push(t * *weight);
                    out.links.push((j, *weight));
                }
            } else {
                out.operators.push(&pool[i].operator);
                out.parameters.push(t);
                out.links.push((j, T::ONE));
            }
        }
        Ok(out)
    }
}
impl<T: Scalar> QuantumProblem<T> {
    /// `seed_angle` is the caller's number (a Python float); it enters the run once, in `T`.
    pub fn use_hva(
        &mut self,
        layers: usize,
        mode: &str,
        order: usize,
        steps: usize,
        seed_angle: f64,
    ) -> Result<()> {
        if layers == 0
            || layers > 1000
            || !["exact", "trotter"].contains(&mode)
            || ![1, 2].contains(&order)
            || steps == 0
            || !seed_angle.is_finite()
        {
            return Err(Error::Invalid("HVA needs positive layers/steps, exact or trotter evolution, order 1 or 2 and a finite seed angle".into()));
        }
        if self.symmetry_sector.is_some() {
            return Err(Error::Invalid(
                "the Hamiltonian-variational ansatz does not combine with the symmetry sector: \
                 its Trotter stages leave the sector the basis was restricted to"
                    .into(),
            ));
        }
        if self.hamiltonian.decomposition.is_empty() {
            return Err(Error::Invalid("HVA requires the physical one-/two-body decomposition of a native molecular Hamiltonian".into()));
        }
        let count = product(&[layers, self.hamiltonian.decomposition.len()])?;
        let stage_count = product(&[
            layers,
            steps,
            order,
            self.hamiltonian
                .decomposition
                .iter()
                .map(|g| g.terms.len())
                .sum::<usize>(),
        ])?;
        if stage_count > 1_000_000 {
            return Err(Error::Invalid(
                "HVA product-formula schedule exceeds one million stages".into(),
            ));
        }
        let memory = self.context.reserve(product(&[stage_count, 128])?)?;
        let pool_memory = self.context.reserve(product(&[count, 192])?)?;
        let mut pool = Vec::new();
        let mut stages = Vec::new();
        for layer in 0..layers {
            for (index, group) in self.hamiltonian.decomposition.iter().enumerate() {
                if !group.is_hermitian() {
                    return Err(Error::Invalid("HVA groups must be Hermitian".into()));
                }
                let operator = Operator::from_terms(
                    &self.context,
                    group.n,
                    group
                        .terms
                        .iter()
                        .map(|t| super::algebra::Term {
                            coefficient: -Complex::new(T::ZERO, T::ONE) * t.coefficient,
                            ..*t
                        })
                        .collect(),
                )?;
                self.check_invariant(&operator)?;
                pool.push(Generator {
                    label: format!("HVA({layer},{index})"),
                    operator,
                });
                let mut sequence = Vec::new();
                if mode == "trotter" {
                    for _ in 0..steps {
                        let weight = T::ONE / T::constant((steps * order) as f64);
                        let mut terms: Vec<_> = group.terms.iter().collect();
                        if order == 2 {
                            terms.extend(group.terms.iter().rev());
                        }
                        for term in terms {
                            let operator = Operator::from_terms(
                                &self.context,
                                group.n,
                                vec![super::algebra::Term {
                                    coefficient: -Complex::new(T::ZERO, T::ONE)
                                        * term.coefficient,
                                    ..*term
                                }],
                            )?;
                            self.check_invariant(&operator)?;
                            sequence.push((operator, weight));
                        }
                    }
                }
                stages.push(sequence);
            }
        }
        self.pool = pool;
        self.pool_screenable = vec![true; count];
        self.growth_members = vec![vec![]; count];
        self._pool_metadata = pool_memory;
        self.hva = Some(HVA {
            stages,
            seed_angle: T::constant(seed_angle),
            trotter: mode == "trotter",
            _memory: memory,
        });
        Ok(())
    }
}
