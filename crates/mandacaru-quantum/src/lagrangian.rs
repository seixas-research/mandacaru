//! The parameter-space half of the Lagrangian (Z-vector) force correction.
//!
//! A variational state `psi(theta)` that stopped at `theta~ = theta* + delta` has a parameter
//! gradient `g = dE/dtheta` that is not zero. With `H` the parameter Hessian at fixed geometry,
//! `delta = H^-1 g` to first order, and the force of the optimized surface is the geometry
//! derivative of `E(theta~, R) - z . g(theta~, R)` with `H z = g` held fixed. This module finds `g`
//! and `z` and the tangent `psi' = sum_k z_k d psi / d theta_k`, so that
//! `z . g(R) = 2 Re <psi'| H(R) |psi>` at any geometry `R`. That is a quadratic form: with
//! `phi± = psi ± s psi'` (not normalized), `z . g(R) = (E[phi+](R) - E[phi-](R)) / (2 s)` exactly,
//! and the molecular response route contracts the reduced density matrices of `phi±` against the
//! Hamiltonian of every geometry.
//!
//! The Hessian of a product-form state (every ADAPT-VQE state and every Trotterized one) is exact:
//! one forward sweep stores every partial state, one reverse sweep every adjoint, and each
//! derivative state `d psi / d theta_j` is propagated once to the end, collecting the second
//! derivatives on the way; one Hamiltonian action per parameter gives the rest. The summed UCC
//! exponential differences its analytic gradients (its Frechet recurrence has no second order).
//! The truncated solve of [`symmetric_solve`] inverts either.
//!
//! A solver's last accepted point can be a loose stop: its optimizer ends on an iteration budget or
//! on an energy line search that no longer resolves roundoff, and a parameter surface as sloppy as
//! the ADAPT-VQE ones (Hessian eigenvalues from 1e-8 to 15 Ha/rad^2) leaves `|g|` of 1e-9 to 1e-7
//! along the soft directions, up to 0.02 rad from the minimum. The Hessian there is not that of the
//! minimum (measured on linear H4 with 6 orbitals: lowest eigenvalue -1.2e-8 against a noise cutoff
//! of 1.5e-9 at the stop, -1e-12 after the optimization continued), and the same state was
//! refused or accepted on the last digit of the integrals. [`QuantumProblem::polish`] therefore
//! continues the solver's own optimizer (BFGS) from a state within [`Polishing::ceiling`] of
//! stationary to the force-grade gradient [`Polishing::tolerance`], at the fixed operator
//! sequence; the force is then taken at the polished state, whose energy is the one the force
//! reports. A state farther from stationary than the ceiling was left off the optimum on purpose
//! and is corrected exactly as before; a state at a genuine saddle is still refused by name.
//! [`QuantumProblem::subspace_polish_verdict`] does the same for a weighted subspace ensemble: the
//! objective is `sum_j w_j E_j` of the reference determinants evolved by the one ansatz, the polish
//! stops on the largest component of `sum_j w_j g_j` (the stationarity of the ensemble, not of one
//! state), and the state the force differentiates, `sum_j c_j psi_j` at fixed `c`, is followed to
//! the polished parameters. Both run the one [`QuantumProblem::continue_polish`].
//!
//! References (`utils/bibliography.py`): the z-vector, Handy and Schaefer, J. Chem. Phys. 81,
//! 5031 (1984); the Lagrangian formulation, Helgaker and Jorgensen, Theor. Chim. Acta 75, 111
//! (1989); variational quantum states, Mitarai, Nakagawa and Mizukami, Phys. Rev. Research 2,
//! 013129 (2020).
use super::amplitude::{inner_wide, stack, Amplitude};
use super::evolution::{exponential, inner};
use super::{optimizer, solver::QuantumProblem, Basis, Operator, State, C64};
use mandacaru_math::{storage::Precision, symmetric_solve, Error, Result};
use nalgebra::DMatrix;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// The optimized ansatz a state came from: the operator sequence, its parameters, and whether
/// the state was prepared in product form (every ADAPT-VQE state and every Trotterized one).
#[derive(Clone, Copy, Debug)]
pub struct Ansatz<'a> {
    pub indices: &'a [usize],
    pub parameters: &'a [f64],
    pub product_form: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// A parameter gradient with `|g|` below this is a stationary state: no solve, no correction.
    pub floor: f64,
    /// Length of the central step along each parameter that differences the analytic gradients
    /// into the Hessian of the summed exponential (a product-form Hessian is exact).
    pub hessian_step: f64,
    /// The truncation of the flat directions of the Hessian (see [`symmetric_solve`]).
    pub solver: symmetric_solve::Options,
    /// More parameters than this refuse: the exact Hessian holds two states per generator.
    pub max_parameters: usize,
    /// The force-grade polish of a loosely converged state ([`QuantumProblem::polish`]); `None`
    /// takes the state as given.
    pub polish: Option<Polishing>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            floor: 1e-10,
            hessian_step: 1e-4,
            solver: symmetric_solve::Options::default(),
            max_parameters: 1500,
            polish: Some(Polishing::default()),
        }
    }
}

/// When and how far a loosely converged state is polished (see the module documentation).
#[derive(Clone, Copy, Debug)]
pub struct Polishing {
    /// The polish stops when the largest `|g_k|` is at most this (Ha/rad): a tenth of the default
    /// `floor`, which is a 2-norm, so that a polished state of up to 100 parameters is stationary
    /// to the floor.
    pub tolerance: f64,
    /// A state whose `|g|` (2-norm) is above this was left off the optimum on purpose (a
    /// displaced ansatz, a checkpoint, a noisy optimizer) and is not polished: the Lagrangian
    /// correction corrects its first-order displacement. Ten times the ADAPT pool-gradient stop
    /// (1e-7) and a thousand times the optimizer's (1e-9 on the largest component) of the defaults.
    pub ceiling: f64,
    /// Most BFGS iterations of the polish (measured on a 39-parameter state: 228 from the loose
    /// stop; 3000 is a bound, not a tuning).
    pub max_iterations: usize,
}
impl Default for Polishing {
    fn default() -> Self {
        Self {
            tolerance: 1e-11,
            ceiling: 1e-6,
            max_iterations: 3000,
        }
    }
}

/// What the polish did to a loosely converged state: its parameters were optimized further at the
/// fixed operator sequence and the force is taken at the result.
#[derive(Clone, Debug)]
pub struct Polish {
    /// `|g|` (2-norm) before and after.
    pub gradient_before: f64,
    pub gradient_after: f64,
    /// The largest `|g_k|` after (the quantity [`Polishing::tolerance`] bounds).
    pub max_gradient_after: f64,
    /// `E(polished) - E(held)` (Ha): the energy of the state the force belongs to against the
    /// state that was given. For a subspace root it is that root's energy: first order in the
    /// move and of either sign, since only the ensemble is stationary.
    pub energy_change: f64,
    /// A subspace ensemble: `sum_j w_j (E_j(polished) - E_j(held))`, the objective the polish
    /// lowered (never positive); `None` for a single state.
    pub ensemble_change: Option<f64>,
    /// `|theta_polished - theta_held|` (rad).
    pub distance: f64,
    pub steps: usize,
    pub evaluations: usize,
    /// The continued point had the lower `|g|` and replaced the held one (otherwise the held
    /// state came back and the force is taken at it).
    pub kept: bool,
    /// The optimizer reached [`Polishing::tolerance`].
    pub converged: bool,
    pub message: String,
}

impl Polish {
    /// The one clause of the run log for a polish that ran: what the continuation did, which
    /// state the force and its energy belong to, and how that energy differs from the given
    /// state's (the energy a result reports is the solver's).
    pub fn clause(&self) -> String {
        let (gradient, energy) = match self.ensemble_change {
            None => ("|g|", format!("energy {:+.3e} Ha", self.energy_change)),
            Some(ensemble) => (
                "ensemble |g|",
                format!(
                    "root energy {:+.3e} Ha, ensemble {ensemble:+.3e} Ha",
                    self.energy_change
                ),
            ),
        };
        let outcome = if self.kept {
            "continued the loose stop"
        } else {
            "continued without gain, kept the held state"
        };
        format!(
            "{outcome}: {gradient} {:.3e} -> {:.3e} Ha/rad (largest {:.3e}), {} steps, moved {:.3e} \
             rad, {energy}; the force and energy_ha belong to the {} state (the reported energy is \
             the solver's)",
            self.gradient_before,
            self.gradient_after,
            self.max_gradient_after,
            self.steps,
            self.distance,
            if self.kept { "polished" } else { "held" },
        )
    }
}

/// A polished state: its parameters, the state they prepare and its energy (a subspace root:
/// the eigenstate the force differentiates and its energy).
pub struct Polished {
    pub parameters: Vec<f64>,
    pub state: State,
    pub energy: f64,
    pub report: Polish,
}

/// Why the polish left a state as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// `Options::polish` is `None`.
    Off,
    /// `|g|` is within `Options::floor`: nothing to do.
    Stationary,
    /// The largest `|g_k|` is already within [`Polishing::tolerance`].
    ForceGrade,
    /// `|g|` is above [`Polishing::ceiling`] (or not finite): left off the optimum on purpose.
    Displaced,
}

/// What [`QuantumProblem::polish_verdict`] did with a state.
pub enum Verdict {
    Skipped(Skip),
    Polished(Polished),
}

/// One point of the objective a polish minimizes: its energy, its gradient and what the caller
/// keeps of it (the prepared state).
struct Point<T> {
    energy: f64,
    gradient: Vec<f64>,
    kept: T,
}

/// The result of [`QuantumProblem::continue_polish`]: the parameters and point it ended on
/// (the held ones when the continued point did not lower `|g|`: `kept` false) and its report.
struct Continued<T> {
    parameters: Vec<f64>,
    point: Point<T>,
    report: Polish,
    kept: bool,
}

enum Run<T> {
    Skipped(Skip),
    Continued(Continued<T>),
}

/// How the Hessian was built and inverted: its spectrum, the noise that limits it and what was
/// dropped.
#[derive(Clone, Debug)]
pub struct Solve {
    pub parameters: usize,
    /// Whether the Hessian is exact (product form) or differenced analytic gradients (the summed
    /// exponential).
    pub exact: bool,
    /// Gradient evaluations spent on the Hessian (`2 n` for the summed exponential, none when exact).
    pub gradient_evaluations: usize,
    /// Hamiltonian actions spent on the Hessian (one per generator when exact).
    pub hamiltonian_actions: usize,
    /// `|H - H^T|_F`: the measured error of the Hessian.
    pub noise: f64,
    pub cutoff: f64,
    pub lowest: f64,
    pub highest: f64,
    pub smallest_kept: Option<f64>,
    /// Eigen-directions with `|eigenvalue| <= cutoff` carry no correction (the minimum-norm solve).
    pub dropped: usize,
    /// The norm of `g` along the dropped directions, and `|g_dropped| / cutoff`, a floor on the
    /// `|z|` they would add.
    pub dropped_gradient: f64,
    pub neglected_scale: f64,
}

/// The solved Z vector and the two states whose energy difference is `z . g`.
pub struct ZVector {
    pub z: Vec<f64>,
    pub z_norm: f64,
    /// `z . g`, the first-order energy lowering a Newton step would bring.
    pub z_dot_g: f64,
    pub solve: Solve,
    /// `phi± = psi ± scale psi'`, `psi'` the exact tangent along `z` (not normalized).
    pub scale: f64,
    pub plus: State,
    pub minus: State,
}

// Built once per run and matched in place; boxing the large variant buys nothing.
#[allow(clippy::large_enum_variant)]
pub enum Residual {
    /// `|g|` is under the floor: the state is stationary and the correction is skipped.
    Stationary {
        gradient_norm: f64,
    },
    Corrected {
        gradient_norm: f64,
        z: ZVector,
    },
}
impl Residual {
    pub fn gradient_norm(&self) -> f64 {
        match self {
            Self::Stationary { gradient_norm } | Self::Corrected { gradient_norm, .. } => {
                *gradient_norm
            }
        }
    }
}

/// Shifted states for one ensemble weight `w_j` in [`SubspaceResidual::Corrected`].
pub struct SubspaceTerm {
    pub weight: f64,
    pub state: State,
    pub plus: State,
    pub minus: State,
    pub scale: f64,
}

/// Weighted subspace Lagrangian correction solving `H_ens z_n = grad <psi_n | H | psi_n>`.
pub enum SubspaceResidual {
    Stationary {
        gradient_norm: f64,
    },
    Corrected {
        gradient_norm: f64,
        z: Vec<f64>,
        z_norm: f64,
        z_dot_g_ens: f64,
        solve: Solve,
        terms: Vec<SubspaceTerm>,
    },
}

/// What a Hessian with a negative curvature beyond its noise cutoff means, appended to the refusal.
const SADDLE: &str =
    ". The state is not at a minimum of the parameter surface (a saddle point or a \
     maximum: the energy falls along that direction) and the Lagrangian correction needs a \
     minimum: re-optimize it (another optimizer, start or operator sequence), or continue the \
     optimization to a force-grade gradient";

/// The coefficients `<prepared_j|eigenstate>` of an eigenstate over the prepared states that must
/// span it (to `1e-8` in the squared norm).
fn subspace_coefficients(prepared: &[&[C64]], eigenstate: &[C64]) -> Result<Vec<C64>> {
    let coeffs: Vec<C64> = prepared.iter().map(|p| inner(p, eigenstate)).collect();
    let proj_sq: f64 = coeffs.iter().map(|c| c.norm_sqr()).sum();
    if (1. - proj_sq).abs() > 1e-8 {
        return Err(invalid(format!(
            "eigenstate lies outside the prepared subspace span (projection norm^2 = {proj_sq:.6e})"
        )));
    }
    Ok(coeffs)
}

/// `state` must be the state `prepared` (the ansatz's own), to a global phase.
fn check_prepared(prepared: &[C64], state: &[C64]) -> Result<()> {
    if prepared.len() != state.len() {
        return Err(invalid(
            "the state and the ansatz live in different registers",
        ));
    }
    let overlap: C64 = prepared.iter().zip(state).map(|(a, b)| a.conj() * b).sum();
    if (1. - overlap.norm()).abs() > 1e-8 {
        return Err(invalid(format!(
            "the state is not the one the operator sequence and parameters prepare (overlap {:.3e}): \
             the Lagrangian correction needs the optimized ansatz it differentiates",
            overlap.norm()
        )));
    }
    Ok(())
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The generators and angles a product-form state applies, in order, and how each angle
/// derives from the parameters (`links[j] = (parameter, weight)`; one to one without a
/// Hamiltonian-variational expansion).
struct Product<'a> {
    ops: Vec<&'a Operator>,
    angles: Vec<f64>,
    links: Vec<(usize, f64)>,
}

/// `out = G input` for one generator.
fn act(generator: &Operator, basis: &Basis, input: &[C64], out: &mut [C64]) {
    generator.apply_into(basis, input, out);
}

impl QuantumProblem {
    fn product<'a>(&'a self, indices: &[usize], parameters: &[f64]) -> Result<Product<'a>> {
        if let Some(hva) = &self.hva {
            let expanded = hva.expand(&self.pool, indices, parameters)?;
            return Ok(Product {
                ops: expanded.operators,
                angles: expanded.parameters,
                links: expanded.links,
            });
        }
        let ops = indices
            .iter()
            .map(|&i| {
                self.pool
                    .get(i)
                    .map(|g| &g.operator)
                    .ok_or_else(|| invalid("generator index exceeds pool"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Product {
            ops,
            angles: parameters.to_vec(),
            links: (0..parameters.len()).map(|i| (i, 1.)).collect(),
        })
    }

    /// `out = H input` in float64.
    fn hamiltonian_into(&self, basis: &Basis, input: &[C64], out: &mut [C64]) {
        match &self.sparse {
            Some(sparse) => sparse.apply_into(input, out),
            None => self.hamiltonian.apply_into(basis, input, out),
        }
    }

    fn reference_vector(&self, basis: &Basis) -> Result<mandacaru_math::Buffer<C64>> {
        let mut out = self.context.allocate::<C64>(basis.len())?;
        out.as_mut_slice()[basis.reference] = C64::new(1., 0.);
        Ok(out)
    }

    /// The state `psi` and its tangent `psi' = sum_k v_k d psi / d theta_k` of a product-form
    /// ansatz from an arbitrary `initial` state vector, by one forward sweep.
    fn forward_tangent_from(
        &self,
        basis: &Basis,
        product: &Product<'_>,
        initial: &[C64],
        v: &[f64],
    ) -> Result<mandacaru_math::Buffer<C64>> {
        let ctx = &self.context;
        let d = basis.len();
        let mut rows = stack::<C64>(ctx, 2, d)?;
        rows.as_mut_slice()[..d].copy_from_slice(initial);
        let mut acc = ctx.allocate::<C64>(C64::accumulator_len(d))?;
        let mut action = ctx.allocate::<C64>(d)?;
        for (j, (g, &angle)) in product.ops.iter().zip(&product.angles).enumerate() {
            exponential(
                ctx,
                basis,
                &[*g],
                &[angle],
                rows.as_mut_slice(),
                2,
                &[None],
                acc.as_mut_slice(),
            )?;
            let (i, w) = product.links[j];
            let direction = w * v[i];
            if direction != 0. {
                let (psi, tangent) = rows.as_mut_slice().split_at_mut(d);
                act(g, basis, psi, action.as_mut_slice());
                for (t, a) in tangent.iter_mut().zip(action.as_slice()) {
                    *t += a * direction;
                }
            }
        }
        Ok(rows)
    }

    fn exact_angle_hessian_from(
        &self,
        basis: &Basis,
        product: &Product<'_>,
        initial: &[C64],
    ) -> Result<DMatrix<f64>> {
        let ctx = &self.context;
        let d = basis.len();
        let n = product.ops.len();
        let mut states = stack::<C64>(ctx, n.max(1), d)?;
        let mut adjoints = stack::<C64>(ctx, n.max(1), d)?;
        let mut acc = ctx.allocate::<C64>(C64::accumulator_len(d))?;
        let mut row = ctx.allocate::<C64>(d)?;
        row.as_mut_slice().copy_from_slice(initial);
        for (j, (g, &angle)) in product.ops.iter().zip(&product.angles).enumerate() {
            exponential(
                ctx,
                basis,
                &[*g],
                &[angle],
                row.as_mut_slice(),
                1,
                &[],
                acc.as_mut_slice(),
            )?;
            states.as_mut_slice()[j * d..(j + 1) * d].copy_from_slice(row.as_slice());
        }
        let mut lambda = ctx.allocate::<C64>(d)?;
        self.hamiltonian_into(basis, row.as_slice(), lambda.as_mut_slice());
        let energy = inner(row.as_slice(), lambda.as_slice()).re;
        for (l, p) in lambda.as_mut_slice().iter_mut().zip(row.as_slice()) {
            *l -= energy * p;
        }
        for k in (0..n).rev() {
            let target = &mut adjoints.as_mut_slice()[k * d..(k + 1) * d];
            act(product.ops[k], basis, lambda.as_slice(), target);
            for v in target.iter_mut() {
                *v = -*v;
            }
            if k > 0 {
                exponential(
                    ctx,
                    basis,
                    &[product.ops[k]],
                    &[-product.angles[k]],
                    lambda.as_mut_slice(),
                    1,
                    &[],
                    acc.as_mut_slice(),
                )?;
            }
        }
        drop(lambda);
        let mut second = DMatrix::<f64>::zeros(n, n);
        for j in 0..n {
            act(
                product.ops[j],
                basis,
                &states.as_slice()[j * d..(j + 1) * d],
                row.as_mut_slice(),
            );
            second[(j, j)] = inner(&adjoints.as_slice()[j * d..(j + 1) * d], row.as_slice()).re;
            for k in j + 1..n {
                exponential(
                    ctx,
                    basis,
                    &[product.ops[k]],
                    &[product.angles[k]],
                    row.as_mut_slice(),
                    1,
                    &[],
                    acc.as_mut_slice(),
                )?;
                second[(j, k)] = inner(&adjoints.as_slice()[k * d..(k + 1) * d], row.as_slice()).re;
                second[(k, j)] = second[(j, k)];
            }
            // `row` is now d_j psi; psi_j is no longer needed.
            states.as_mut_slice()[j * d..(j + 1) * d].copy_from_slice(row.as_slice());
        }
        drop(adjoints);
        // <d_j psi|(H - E)|d_k psi>: the n independent actions on the derivative states, one per
        // worker (`Operator::apply_each`, `parallel::parallel_each`; each the single action's bits).
        let all = states.as_slice();
        let derivatives: Vec<&[C64]> = (0..n).map(|k| &all[k * d..(k + 1) * d]).collect();
        let finish = |k: usize, row: &mut [C64]| -> Vec<f64> {
            for (r, p) in row.iter_mut().zip(derivatives[k]) {
                *r -= energy * p;
            }
            (0..n).map(|j| inner(derivatives[j], row).re).collect()
        };
        let columns = match &self.sparse {
            Some(sparse) => super::parallel::parallel_each(
                &self.context,
                n,
                d,
                n.saturating_mul(d),
                |k, row| {
                    sparse.apply_into(derivatives[k], row);
                    finish(k, row)
                },
            )?,
            None => self
                .hamiltonian
                .apply_each(basis, &derivatives, false, finish)?,
        };
        let first = DMatrix::from_fn(n, n, |j, k| columns[k][j]);
        drop(row);
        let hessian = (first + second) * 2.;
        if hessian.iter().any(|v| !v.is_finite()) {
            return Err(Error::Kernel("nonfinite parameter Hessian".into()));
        }
        Ok(hessian)
    }

    /// The parameter Hessian of the ansatz, the gradient evaluations and the Hamiltonian actions it
    /// cost: exact in product form (the angle Hessian pulled back
    /// through the links of a Hamiltonian-variational expansion), columns of central differences
    /// of the analytic gradients for the summed exponential.
    pub fn parameter_hessian(
        &self,
        ansatz: &Ansatz<'_>,
        options: &Options,
    ) -> Result<(DMatrix<f64>, usize, usize)> {
        self.parameter_hessian_from(ansatz, None, options)
    }

    fn parameter_hessian_from(
        &self,
        ansatz: &Ansatz<'_>,
        initial: Option<&[C64]>,
        options: &Options,
    ) -> Result<(DMatrix<f64>, usize, usize)> {
        let basis = self.register("the parameter Hessian")?;
        let n = ansatz.parameters.len();
        if ansatz.product_form {
            let owned;
            let seed = match initial {
                Some(state) => state,
                None => {
                    owned = self.reference_vector(basis)?;
                    owned.as_slice()
                }
            };
            let product = self.product(ansatz.indices, ansatz.parameters)?;
            let angles = self.exact_angle_hessian_from(basis, &product, seed)?;
            let mut hessian = DMatrix::<f64>::zeros(n, n);
            for (a, &(i, wi)) in product.links.iter().enumerate() {
                for (b, &(k, wk)) in product.links.iter().enumerate() {
                    hessian[(i, k)] += wi * wk * angles[(a, b)];
                }
            }
            return Ok((hessian, 0, product.ops.len() + 1));
        }
        let mut hessian = DMatrix::<f64>::zeros(n, n);
        for column in 0..n {
            let shifted = |sign: f64| -> Result<Vec<f64>> {
                let mut theta = ansatz.parameters.to_vec();
                theta[column] += sign * options.hessian_step;
                match initial {
                    Some(state) => Ok(self
                        .evaluate_from_state(ansatz.indices, &theta, false, state)?
                        .gradient),
                    None => Ok(self.evaluate(ansatz.indices, &theta, false)?.gradient),
                }
            };
            let (up, down) = (shifted(1.)?, shifted(-1.)?);
            for row in 0..n {
                hessian[(row, column)] = (up[row] - down[row]) / (2. * options.hessian_step);
            }
        }
        Ok((hessian, 2 * n, 2 * n))
    }

    /// The exact tangent `psi' = sum_k z_k d psi / d theta_k` of the ansatz state from `initial`
    /// (`basis.reference` when `None`).
    fn tangent_from(
        &self,
        ansatz: &Ansatz<'_>,
        initial: Option<&[C64]>,
        z: &[f64],
    ) -> Result<mandacaru_math::Buffer<C64>> {
        let ctx = &self.context;
        let basis = self.register("the Lagrangian tangent state")?;
        let d = basis.len();
        let mut out = ctx.allocate::<C64>(d)?;
        if ansatz.product_form {
            let owned;
            let seed = match initial {
                Some(state) => state,
                None => {
                    owned = self.reference_vector(basis)?;
                    owned.as_slice()
                }
            };
            let product = self.product(ansatz.indices, ansatz.parameters)?;
            let rows = self.forward_tangent_from(basis, &product, seed, z)?;
            out.as_mut_slice().copy_from_slice(&rows.as_slice()[d..]);
            return Ok(out);
        }
        let product = self.product(ansatz.indices, ansatz.parameters)?;
        let rows = super::evolution::state_from::<C64>(
            ctx,
            basis,
            &product.ops,
            &product.angles,
            false,
            true,
            initial,
        )?;
        for (j, &(i, w)) in product.links.iter().enumerate() {
            let coefficient = w * z[i];
            for (o, r) in out
                .as_mut_slice()
                .iter_mut()
                .zip(&rows.as_slice()[(j + 1) * d..(j + 2) * d])
            {
                *o += r * coefficient;
            }
        }
        Ok(out)
    }

    fn tangent(&self, ansatz: &Ansatz<'_>, z: &[f64]) -> Result<mandacaru_math::Buffer<C64>> {
        self.tangent_from(ansatz, None, z)
    }

    /// The loosely converged objective at `parameters` continued to the force-grade gradient
    /// `options.polish`, for any objective `evaluate` (a state's energy, a subspace ensemble's
    /// weighted energy): skipped when polishing is off, when `|g|` is within `options.floor`
    /// (stationary: nothing to do), above [`Polishing::ceiling`] (left off the optimum on purpose)
    /// or when the largest component is already within [`Polishing::tolerance`]. The optimizer is
    /// the solver's own (BFGS) at the fixed operator sequence; the polished point is kept only if
    /// its `|g|` is below the start's, otherwise the held parameters come back (`converged`
    /// false). `check_held` validates what the held point kept (that it is the state the caller
    /// holds).
    fn continue_polish<T>(
        &self,
        options: &Options,
        parameters: &[f64],
        evaluate: impl Fn(&[f64]) -> Result<Point<T>>,
        check_held: impl FnOnce(&T) -> Result<()>,
    ) -> Result<Run<T>> {
        let Some(polishing) = options.polish else {
            return Ok(Run::Skipped(Skip::Off));
        };
        if self.precision != Precision::Float64 {
            return Err(invalid("the force-grade polish needs float64 states"));
        }
        if !(polishing.tolerance > 0.)
            || !(polishing.ceiling >= 0.)
            || polishing.max_iterations == 0
        {
            return Err(invalid(
                "the force-grade polish needs a positive tolerance, a nonnegative ceiling and an iteration budget",
            ));
        }
        self.context.run(|| {
            let held = evaluate(parameters)?;
            check_held(&held.kept)?;
            let before = norm(&held.gradient);
            let largest = held.gradient.iter().fold(0f64, |m, g| m.max(g.abs()));
            // A nonfinite gradient is the Lagrangian correction's to refuse by name.
            let skip = if !before.is_finite() || before > polishing.ceiling {
                Some(Skip::Displaced)
            } else if before <= options.floor {
                Some(Skip::Stationary)
            } else if largest <= polishing.tolerance {
                Some(Skip::ForceGrade)
            } else {
                None
            };
            if let Some(skip) = skip {
                return Ok(Run::Skipped(skip));
            }
            let bfgs = optimizer::Options {
                method: optimizer::Method::Bfgs,
                tolerance: Some(polishing.tolerance),
                max_iterations: polishing.max_iterations,
                max_evaluations: 10 * polishing.max_iterations,
                ..Default::default()
            };
            let outcome = optimizer::minimize(&self.context, parameters, &bfgs, |theta| {
                let at = evaluate(theta)?;
                Ok((at.energy, at.gradient))
            })?;
            let after = evaluate(&outcome.parameters)?;
            let after_norm = norm(&after.gradient);
            let max_after = after.gradient.iter().fold(0f64, |m, g| m.max(g.abs()));
            let report = |kept: bool| Polish {
                gradient_before: before,
                gradient_after: if kept { after_norm } else { before },
                max_gradient_after: if kept { max_after } else { largest },
                energy_change: if kept { after.energy - held.energy } else { 0. },
                ensemble_change: None,
                distance: if kept {
                    norm(
                        &outcome
                            .parameters
                            .iter()
                            .zip(parameters)
                            .map(|(a, b)| a - b)
                            .collect::<Vec<_>>(),
                    )
                } else {
                    0.
                },
                steps: outcome.steps,
                evaluations: outcome.history.len(),
                kept,
                converged: kept && max_after <= polishing.tolerance,
                message: outcome.message.clone(),
            };
            Ok(Run::Continued(
                if after_norm.is_finite() && after_norm < before {
                    Continued {
                        report: report(true),
                        parameters: outcome.parameters,
                        point: after,
                        kept: true,
                    }
                } else {
                    Continued {
                        report: report(false),
                        parameters: parameters.to_vec(),
                        point: held,
                        kept: false,
                    }
                },
            ))
        })
    }

    /// The loosely converged state `state` of `ansatz` continued to the force-grade gradient
    /// `options.polish`, or the reason it was left as it was (see [`Self::continue_polish`]).
    pub fn polish_verdict(
        &self,
        ansatz: &Ansatz<'_>,
        state: &[C64],
        options: &Options,
    ) -> Result<Verdict> {
        let Ansatz {
            indices,
            parameters,
            product_form,
        } = *ansatz;
        let run = self.continue_polish(
            options,
            parameters,
            |theta| {
                let at = self.evaluate(indices, theta, product_form)?;
                Ok(Point {
                    energy: at.energy,
                    gradient: at.gradient,
                    kept: at.state,
                })
            },
            |held| check_prepared(held.complex128()?, state),
        )?;
        Ok(match run {
            Run::Skipped(skip) => Verdict::Skipped(skip),
            Run::Continued(c) => Verdict::Polished(Polished {
                parameters: c.parameters,
                energy: c.point.energy,
                state: c.point.kept,
                report: c.report,
            }),
        })
    }

    /// [`Self::polish_verdict`] as the polished state, `None` when it was left as it was.
    pub fn polish(
        &self,
        ansatz: &Ansatz<'_>,
        state: &[C64],
        options: &Options,
    ) -> Result<Option<Polished>> {
        Ok(match self.polish_verdict(ansatz, state, options)? {
            Verdict::Polished(polished) => Some(polished),
            Verdict::Skipped(_) => None,
        })
    }

    /// The loosely converged subspace ensemble of `ansatz` (minimized under `weights`) continued
    /// to a force-grade ensemble gradient, and the state `eigenstate` followed to the polished
    /// parameters: the objective is `sum_j w_j E_j` of the reference determinants `j` evolved by
    /// the one ansatz, its gradient `sum_j w_j g_j`. `eigenstate` is `sum_j c_j psi_j` over the
    /// evolved determinants (a bare ensemble member, or a Rayleigh-Ritz root), and the force
    /// differentiates it at fixed `c` ([`Self::subspace_lagrangian`]): the polished state is
    /// `sum_j c_j psi_j(theta_polished)`. `Polished::state` is that state, `Polished::energy` its
    /// energy and `Polish::energy_change` its change (first order in the move and of either sign,
    /// as only the ensemble is stationary); `Polish::ensemble_change` is the objective's.
    pub fn subspace_polish_verdict(
        &self,
        ansatz: &Ansatz<'_>,
        weights: &[f64],
        eigenstate: &[C64],
        options: &Options,
    ) -> Result<Verdict> {
        if options.polish.is_none() {
            return Ok(Verdict::Skipped(Skip::Off));
        }
        super::subspace::validate_subspace_weights(weights)?;
        let Ansatz {
            indices,
            parameters,
            product_form,
        } = *ansatz;
        if parameters.is_empty() {
            return Ok(Verdict::Skipped(Skip::Stationary));
        }
        self.context.run(|| {
            let basis = self.register("the subspace force-grade polish")?;
            let d = basis.len();
            if eigenstate.len() != d {
                return Err(invalid(
                    "the eigenstate and the ansatz live in different registers",
                ));
            }
            let (_, seeds) = self.subspace_seeds(d, weights.len())?;
            let mut coefficients = Vec::new();
            let run = self.continue_polish(
                options,
                parameters,
                |theta| {
                    let mut energy = 0.;
                    let mut gradient = vec![0.; theta.len()];
                    let mut prepared = Vec::with_capacity(weights.len());
                    for (&w, seed) in weights.iter().zip(&seeds) {
                        let at = self.evaluate_from_state(
                            indices,
                            theta,
                            product_form,
                            seed.as_slice(),
                        )?;
                        energy += w * at.energy;
                        for (g, x) in gradient.iter_mut().zip(&at.gradient) {
                            *g += w * x;
                        }
                        prepared.push(at.state);
                    }
                    Ok(Point {
                        energy,
                        gradient,
                        kept: prepared,
                    })
                },
                |held| {
                    let views = held
                        .iter()
                        .map(|s| s.complex128())
                        .collect::<Result<Vec<_>>>()?;
                    coefficients = subspace_coefficients(&views, eigenstate)?;
                    Ok(())
                },
            )?;
            let c = match run {
                Run::Skipped(skip) => return Ok(Verdict::Skipped(skip)),
                Run::Continued(c) => c,
            };
            let held_energy = self.expectation(basis, eigenstate)?;
            let mut buffer = self.context.allocate::<C64>(d)?;
            if c.kept {
                let polished = c
                    .point
                    .kept
                    .iter()
                    .map(|s| s.complex128())
                    .collect::<Result<Vec<_>>>()?;
                for (i, out) in buffer.as_mut_slice().iter_mut().enumerate() {
                    *out = coefficients
                        .iter()
                        .zip(&polished)
                        .map(|(&coefficient, state)| coefficient * state[i])
                        .sum();
                }
            } else {
                buffer.as_mut_slice().copy_from_slice(eigenstate);
            }
            let energy = if c.kept {
                self.expectation(basis, buffer.as_slice())?
            } else {
                held_energy
            };
            let mut report = c.report;
            report.ensemble_change = Some(report.energy_change);
            report.energy_change = energy - held_energy;
            let parameters = c.parameters;
            Ok(Verdict::Polished(Polished {
                parameters,
                state: C64::wrap(buffer),
                energy,
                report,
            }))
        })
    }

    /// `<state|H|state>` (float64).
    fn expectation(&self, basis: &Basis, state: &[C64]) -> Result<f64> {
        let mut out = self.context.allocate::<C64>(state.len())?;
        self.hamiltonian_into(basis, state, out.as_mut_slice());
        Ok(inner(state, out.as_slice()).re)
    }

    /// The determinants `|row_j>` of the first `count` references of the particle sector (the
    /// seeds a subspace ensemble evolves) and their rows.
    fn subspace_seeds(
        &self,
        d: usize,
        count: usize,
    ) -> Result<(Vec<usize>, Vec<mandacaru_math::Buffer<C64>>)> {
        let rows = self.subspace_ref_rows(count)?;
        let seeds = rows
            .iter()
            .map(|&row| {
                let mut seed = self.context.allocate::<C64>(d)?;
                seed.as_mut_slice()[row] = C64::new(1., 0.);
                Ok(seed)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((rows, seeds))
    }

    /// The parameter gradient of the state `state`, which must be this ansatz's state, and the
    /// solution of `H z = g` with the states `psi ± s psi'`.
    pub fn lagrangian(
        &self,
        ansatz: &Ansatz<'_>,
        state: &[C64],
        options: &Options,
    ) -> Result<Residual> {
        if self.precision != Precision::Float64 {
            return Err(invalid(
                "the Lagrangian force correction needs float64 states",
            ));
        }
        let Ansatz {
            indices,
            parameters,
            product_form,
        } = *ansatz;
        if parameters.iter().any(|v| !v.is_finite())
            || !(options.floor >= 0.)
            || !(options.hessian_step > 0.)
        {
            return Err(invalid("the Lagrangian correction needs finite parameters, a nonnegative floor and a positive step"));
        }
        self.context.run(|| {
            let at = self.evaluate(indices, parameters, product_form)?;
            let prepared = at.state.complex128()?;
            check_prepared(prepared, state)?;
            let gradient = at.gradient;
            let gradient_norm = norm(&gradient);
            if gradient.len() != parameters.len() || !gradient_norm.is_finite() {
                return Err(invalid("the parameter gradient is nonfinite or mis-sized"));
            }
            if gradient_norm <= options.floor {
                return Ok(Residual::Stationary { gradient_norm });
            }
            let n = parameters.len();
            if n > options.max_parameters {
                return Err(invalid(format!(
                    "the Lagrangian force correction refuses {n} parameters (limit {})",
                    options.max_parameters
                )));
            }
            let (hessian, gradient_evaluations, hamiltonian_actions) =
                self.parameter_hessian(ansatz, options)?;
            let solution = symmetric_solve::solve(&hessian, &gradient, &options.solver).map_err(|e| {
                let saddle = if e.to_string().contains("negative curvature") {
                    SADDLE
                } else {
                    ""
                };
                invalid(format!(
                    "the parameter Hessian cannot be inverted for the Lagrangian force correction \
                     (|g| = {gradient_norm:.3e}): {e}{saddle}"
                ))
            })?;
            let z_norm = norm(&solution.x);
            if !(z_norm > 0.) || !z_norm.is_finite() {
                return Err(invalid(format!(
                    "every direction of the parameter Hessian lies below its noise cutoff {:.3e} (|g| = {gradient_norm:.3e}): \
                     there is no curvature to build the Lagrangian force correction from",
                    solution.cutoff
                )));
            }
            let z_dot_g = solution.x.iter().zip(&gradient).map(|(z, g)| z * g).sum();
            let solve = Solve {
                parameters: n,
                exact: product_form,
                gradient_evaluations,
                hamiltonian_actions,
                noise: solution.noise,
                cutoff: solution.cutoff,
                lowest: solution.eigenvalues[0],
                highest: solution.eigenvalues[n - 1],
                smallest_kept: solution.smallest_kept,
                dropped: solution.dropped,
                dropped_gradient: solution.dropped_rhs,
                neglected_scale: solution.neglected_scale(),
            };
            let tangent = self.tangent(ansatz, &solution.x)?;
            let tangent_norm = inner_wide(tangent.as_slice(), tangent.as_slice()).re.sqrt();
            if !(tangent_norm > 0.) || !tangent_norm.is_finite() {
                return Err(invalid("the tangent of the ansatz along z vanishes: z lies in the redundant parameter directions"));
            }
            let scale = 1. / tangent_norm;
            let shifted = |sign: f64| -> Result<State> {
                let mut buffer = self.context.allocate::<C64>(state.len())?;
                for ((o, p), t) in buffer.as_mut_slice().iter_mut().zip(prepared).zip(tangent.as_slice()) {
                    *o = p + t * (sign * scale);
                }
                Ok(C64::wrap(buffer))
            };
            let (plus, minus) = (shifted(1.)?, shifted(-1.)?);
            Ok(Residual::Corrected {
                gradient_norm,
                z: ZVector {
                    z: solution.x.clone(),
                    z_norm,
                    z_dot_g,
                    solve,
                    scale,
                    plus,
                    minus,
                },
            })
        })
    }

    /// Weighted subspace Lagrangian correction for any Rayleigh–Ritz eigenstate `eigenstate` of a
    /// subspace ensemble minimized under `weights`. Solves `H_ens z_n = grad <psi_n | H | psi_n>`,
    /// returning per-weight shifted states `tilde_phi_j ± s * tilde_phi_j'` and `z_n . g_ens`.
    pub fn subspace_lagrangian(
        &self,
        ansatz: &Ansatz<'_>,
        weights: &[f64],
        eigenstate: &[C64],
        options: &Options,
    ) -> Result<SubspaceResidual> {
        if self.precision != Precision::Float64 {
            return Err(invalid(
                "the subspace Lagrangian force correction needs float64 states",
            ));
        }
        super::subspace::validate_subspace_weights(weights)?;
        let Ansatz {
            indices,
            parameters,
            product_form,
        } = *ansatz;
        if parameters.iter().any(|v| !v.is_finite())
            || !(options.floor >= 0.)
            || !(options.hessian_step > 0.)
        {
            return Err(invalid("the subspace Lagrangian correction needs finite parameters, a nonnegative floor and a positive step"));
        }
        self.context.run(|| {
            let basis = self.register("the subspace Lagrangian force correction")?;
            let d = basis.len();
            if eigenstate.len() != d {
                return Err(invalid(
                    "the eigenstate and the ansatz live in different registers",
                ));
            }
            let (ref_rows, ref_states) = self.subspace_seeds(d, weights.len())?;
            let mut evals = Vec::with_capacity(weights.len());
            for seed in &ref_states {
                evals.push(self.evaluate_from_state(
                    indices,
                    parameters,
                    product_form,
                    seed.as_slice(),
                )?);
            }
            let prepared = evals
                .iter()
                .map(|e| e.state.complex128())
                .collect::<Result<Vec<_>>>()?;
            let coeffs = subspace_coefficients(&prepared, eigenstate)?;
            let mut chi0 = self.context.allocate::<C64>(d)?;
            for (&row, &c) in ref_rows.iter().zip(&coeffs) {
                chi0.as_mut_slice()[row] = c;
            }
            let eval_n =
                self.evaluate_from_state(indices, parameters, product_form, chi0.as_slice())?;
            let gradient = eval_n.gradient;
            let gradient_norm = norm(&gradient);
            if gradient.len() != parameters.len() || !gradient_norm.is_finite() {
                return Err(invalid("the eigenstate parameter gradient is nonfinite or mis-sized"));
            }
            if parameters.is_empty() || gradient_norm <= options.floor {
                return Ok(SubspaceResidual::Stationary { gradient_norm });
            }
            let n = parameters.len();
            if n > options.max_parameters {
                return Err(invalid(format!(
                    "the subspace Lagrangian force correction refuses {n} parameters (limit {})",
                    options.max_parameters
                )));
            }
            let mut hessian = DMatrix::<f64>::zeros(n, n);
            let mut gradient_evaluations = 0;
            let mut hamiltonian_actions = 0;
            for (j, &w) in weights.iter().enumerate() {
                let (h_j, g_ev, h_act) = self.parameter_hessian_from(
                    ansatz,
                    Some(ref_states[j].as_slice()),
                    options,
                )?;
                hessian += h_j * w;
                gradient_evaluations += g_ev;
                hamiltonian_actions += h_act;
            }
            let solution = symmetric_solve::solve(&hessian, &gradient, &options.solver).map_err(
                |e| {
                    let saddle = if e.to_string().contains("negative curvature") {
                        SADDLE
                    } else {
                        ""
                    };
                    invalid(format!(
                        "the subspace parameter Hessian cannot be inverted for the Lagrangian force correction \
                         (|g| = {gradient_norm:.3e}): {e}{saddle}"
                    ))
                },
            )?;
            let z_norm = norm(&solution.x);
            if !(z_norm > 0.) || !z_norm.is_finite() {
                return Err(invalid(format!(
                    "every direction of the subspace Hessian lies below its noise cutoff {:.3e} (|g| = {gradient_norm:.3e})",
                    solution.cutoff
                )));
            }
            let z_dot_g_ens: f64 = weights
                .iter()
                .zip(&evals)
                .map(|(&w, ev)| w * solution.x.iter().zip(&ev.gradient).map(|(a, b)| a * b).sum::<f64>())
                .sum();
            let solve = Solve {
                parameters: n,
                exact: product_form,
                gradient_evaluations,
                hamiltonian_actions,
                noise: solution.noise,
                cutoff: solution.cutoff,
                lowest: solution.eigenvalues[0],
                highest: solution.eigenvalues[n - 1],
                smallest_kept: solution.smallest_kept,
                dropped: solution.dropped,
                dropped_gradient: solution.dropped_rhs,
                neglected_scale: solution.neglected_scale(),
            };
            let mut weighted_tangent_sq = 0.;
            let mut terms = Vec::with_capacity(weights.len());
            for (j, &w) in weights.iter().enumerate() {
                let tangent =
                    self.tangent_from(ansatz, Some(ref_states[j].as_slice()), &solution.x)?;
                let t_norm = inner_wide(tangent.as_slice(), tangent.as_slice())
                    .re
                    .sqrt();
                weighted_tangent_sq += w * t_norm * t_norm;
                let prepared = evals[j].state.complex128()?;
                let (scale, plus, minus) = if t_norm > 0. {
                    let s = 1. / t_norm;
                    let mut p = self.context.allocate::<C64>(d)?;
                    let mut m = self.context.allocate::<C64>(d)?;
                    for ((po, mo), (&pr, &tg)) in p
                        .as_mut_slice()
                        .iter_mut()
                        .zip(m.as_mut_slice())
                        .zip(prepared.iter().zip(tangent.as_slice()))
                    {
                        *po = pr + tg * s;
                        *mo = pr - tg * s;
                    }
                    (s, C64::wrap(p), C64::wrap(m))
                } else {
                    (
                        0.,
                        C64::wrap(self.context.allocate::<C64>(d)?),
                        C64::wrap(self.context.allocate::<C64>(d)?),
                    )
                };
                terms.push(SubspaceTerm {
                    weight: w,
                    state: C64::wrap({
                        let mut buf = self.context.allocate::<C64>(d)?;
                        buf.as_mut_slice().copy_from_slice(prepared);
                        buf
                    }),
                    plus,
                    minus,
                    scale,
                });
            }
            if !(weighted_tangent_sq > 0.) || !weighted_tangent_sq.is_finite() {
                return Err(invalid(
                    "every subspace tangent along z vanishes: z lies in redundant directions",
                ));
            }
            Ok(SubspaceResidual::Corrected {
                gradient_norm,
                z: solution.x,
                z_norm,
                z_dot_g_ens,
                solve,
                terms,
            })
        })
    }
}

/// How one energy measured on a device enters the measured gradient and Hessian, with its
/// standard error: `g[i] += c E` for every `(i, c)` of `gradient` and `H[p][q] += c E` for every
/// `(p, q, c)` of `hessian` (both triangles listed). The energies of one batch are independent
/// (distinct circuits, independent shots), so these give the covariance of `z` exactly to first
/// order: `Cov(z) = M diag(sigma_e^2) M^T`, `M = dz/dE`.
#[derive(Clone, Debug, Default)]
pub struct MeasuredEnergy {
    pub error: f64,
    pub gradient: Vec<(usize, f64)>,
    pub hessian: Vec<(usize, usize, f64)>,
}

/// A measured Hessian eigenvalue must lie this many of its own standard errors from zero.
///
/// `z = sum_i v_i (v_i . g) / lambda_i`, and the error of `z` is propagated to first order. At
/// `|lambda| = k sigma` the first-order relative error of `1 / lambda` is `1/k` and the term the
/// propagation drops, the bias of `1 / lambda` itself, is `(sigma / lambda)^2 = 1/k^2`: with
/// `k = 5` the reported error is right to about 4 percent, well inside the precision with which
/// any sampled error bar is known, and a significant eigenvalue fluctuates below the threshold
/// (or through zero) with a probability under 3e-7. Below it the correction is set by shot noise
/// and the force refuses rather than report an error bar that does not describe it.
pub const CURVATURE_SIGNIFICANCE: f64 = 5.;

/// The Z vector of a gradient and Hessian measured on a device, by the same truncated solve
/// ([`symmetric_solve`]): `solution` is `None` when `|g|` is under the floor. A measured Hessian
/// is symmetric by construction (each pair's four energies give one element), so its measured
/// noise is zero and the cutoff is the relative one. On a sampled device every eigenvalue's
/// standard error `sigma(lambda_i)^2 = sum_e (v_i^T dH/dE_e v_i)^2 sigma_e^2` is checked first: an
/// eigenvalue within [`CURVATURE_SIGNIFICANCE`] of its error raises by name with both numbers, of
/// either sign; a negative curvature beyond it (the optimization did not reach a minimum) raises
/// in the solve. `z_covariance` is `Cov(z)` from the energies' errors (`None` on an exact device).
pub struct MeasuredZ {
    pub gradient_norm: f64,
    pub solution: Option<symmetric_solve::Solution>,
    /// `sigma(lambda_i)`, in the solution's eigenvalue order (empty without a solution).
    pub curvature_errors: Vec<f64>,
    pub z_covariance: Option<DMatrix<f64>>,
    /// `|z|` (zero without a solution).
    pub z_norm: f64,
    /// On a sampled device with a solution: the error of the lowest eigenvalue, and the smallest
    /// `|lambda_i| / sigma(lambda_i)` over the eigenvalues with an error (`None` otherwise).
    pub lowest_curvature_error: Option<f64>,
    pub curvature_significance: Option<f64>,
}

/// `out += dH_e x`.
fn add_hessian_action(energy: &MeasuredEnergy, x: &[f64], out: &mut [f64]) {
    for &(p, q, c) in &energy.hessian {
        out[p] += c * x[q];
    }
}

pub fn measured_z(
    gradient: &[f64],
    hessian: &DMatrix<f64>,
    energies: &[MeasuredEnergy],
    options: &Options,
) -> Result<MeasuredZ> {
    let n = gradient.len();
    let gradient_norm = norm(gradient);
    if !gradient_norm.is_finite() || hessian.shape() != (n, n) {
        return Err(invalid(
            "the measured gradient and Hessian must be finite and of one size",
        ));
    }
    if energies.iter().any(|e| {
        !(e.error >= 0.)
            || e.gradient.iter().any(|&(i, c)| i >= n || !c.is_finite())
            || e.hessian
                .iter()
                .any(|&(p, q, c)| p >= n || q >= n || !c.is_finite())
    }) {
        return Err(invalid(
            "a measured energy's error and dependences must be finite and within the parameters",
        ));
    }
    if gradient_norm <= options.floor {
        return Ok(MeasuredZ {
            gradient_norm,
            solution: None,
            curvature_errors: vec![],
            z_covariance: None,
            z_norm: 0.,
            lowest_curvature_error: None,
            curvature_significance: None,
        });
    }
    let sampled = energies.iter().any(|e| e.error > 0.);
    let mut curvature_errors = vec![0.; n];
    if sampled {
        // Checked before the solve, so a noise-swamped eigenvalue that came out negative is
        // reported as what it is, not as a negative curvature.
        let symmetric = (hessian + hessian.transpose()) * 0.5;
        let (values, vectors) = mandacaru_math::linalg::real_eigen(symmetric)?;
        for (i, error) in curvature_errors.iter_mut().enumerate() {
            let v = vectors.column(i);
            *error = energies
                .iter()
                .filter(|e| e.error > 0.)
                .map(|e| {
                    let d: f64 = e.hessian.iter().map(|&(p, q, c)| c * v[p] * v[q]).sum();
                    (d * e.error).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            if *error > 0. && values[i].abs() < CURVATURE_SIGNIFICANCE * *error {
                return Err(invalid(format!(
                    "the measured parameter Hessian has the curvature {:.3e} Ha with a shot-noise standard \
                     error of {:.3e} Ha (eigenvalue {} of {n}), within {CURVATURE_SIGNIFICANCE} standard \
                     errors of zero: the device force's Z-vector correction along that direction would be \
                     set by shot noise (|g| = {gradient_norm:.3e}). Raise shots by at least a factor {:.1} \
                     (the error falls as 1/sqrt(shots)), or optimize closer to the minimum",
                    values[i],
                    *error,
                    i + 1,
                    (CURVATURE_SIGNIFICANCE * *error / values[i].abs().max(f64::MIN_POSITIVE)).powi(2).min(1e12),
                )));
            }
        }
    }
    let solution = symmetric_solve::solve(hessian, gradient, &options.solver).map_err(|e| {
        invalid(format!(
            "the measured parameter Hessian cannot be inverted for the device force's Z-vector correction \
             (|g| = {gradient_norm:.3e}): {e}"
        ))
    })?;
    if !(norm(&solution.x) > 0.) {
        return Err(invalid(format!(
            "every direction of the measured parameter Hessian lies below its cutoff {:.3e} (|g| = {gradient_norm:.3e})",
            solution.cutoff
        )));
    }
    let z_covariance = sampled.then(|| covariance(&solution, gradient, energies));
    let z_norm = norm(&solution.x);
    let lowest_curvature_error = sampled.then(|| curvature_errors[0]);
    let curvature_significance = sampled.then(|| {
        solution
            .eigenvalues
            .iter()
            .zip(&curvature_errors)
            .filter(|(_, e)| **e > 0.)
            .map(|(v, e)| v.abs() / e)
            .fold(f64::INFINITY, f64::min)
    });
    Ok(MeasuredZ {
        gradient_norm,
        solution: Some(solution),
        curvature_errors,
        z_covariance,
        z_norm,
        lowest_curvature_error,
        curvature_significance,
    })
}

/// `Cov(z) = sum_e sigma_e^2 dz_e dz_e^T` with `dz_e` the first-order change of the truncated
/// solve `z = H^+ g` per unit of energy `e` (the pseudo-inverse at constant rank, Golub and
/// Pereyra, SIAM J. Numer. Anal. 10, 413 (1973)): `dz = H^+ (dg - dH z) + H^+ H^+ dH P g +
/// P dH H^+ z`, `P` the projector on the dropped directions (both last terms vanish when none is
/// dropped).
fn covariance(
    solution: &symmetric_solve::Solution,
    gradient: &[f64],
    energies: &[MeasuredEnergy],
) -> DMatrix<f64> {
    let n = gradient.len();
    let v = &solution.vectors;
    let mut pseudo = DMatrix::<f64>::zeros(n, n);
    let mut dropped = DMatrix::<f64>::zeros(n, n);
    for (i, &value) in solution.eigenvalues.iter().enumerate() {
        let column = v.column(i);
        if value.abs() <= solution.cutoff {
            dropped += column * column.transpose();
        } else {
            pseudo += column * column.transpose() / value;
        }
    }
    let z = &solution.x;
    let rest: Option<(Vec<f64>, Vec<f64>)> = (solution.dropped > 0).then(|| {
        let g = nalgebra::DVector::from_column_slice(gradient);
        let r = &dropped * &g;
        let y = &pseudo * nalgebra::DVector::from_column_slice(z);
        (r.iter().copied().collect(), y.iter().copied().collect())
    });
    let mut out = DMatrix::<f64>::zeros(n, n);
    let mut u = vec![0.; n];
    for energy in energies.iter().filter(|e| e.error > 0.) {
        u.iter_mut().for_each(|x| *x = 0.);
        for &(i, c) in &energy.gradient {
            u[i] += c;
        }
        let mut action = vec![0.; n];
        add_hessian_action(energy, z, &mut action);
        for (a, b) in u.iter_mut().zip(&action) {
            *a -= b;
        }
        let mut dz = &pseudo * nalgebra::DVector::from_column_slice(&u);
        if let Some((r, y)) = &rest {
            let mut on_r = vec![0.; n];
            add_hessian_action(energy, r, &mut on_r);
            let on_r = nalgebra::DVector::from_column_slice(&on_r);
            dz += &pseudo * (&pseudo * on_r);
            let mut on_y = vec![0.; n];
            add_hessian_action(energy, y, &mut on_y);
            dz += &dropped * nalgebra::DVector::from_column_slice(&on_y);
        }
        out.ger(energy.error * energy.error, &dz, &dz, 1.);
    }
    out
}
