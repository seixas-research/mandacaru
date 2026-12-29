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
use super::amplitude::{inner, stack};
use super::evolution::exponential;
use super::{optimizer, solver::QuantumProblem, Basis, Operator, Scalar, State};
use mandacaru_math::{raised_tolerance, running_sum, symmetric_solve, Error, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

// The Lagrangian of a variational state is formed in the precision `T` of its problem. The
// numbers a caller enters (`Options`, `Polishing`, the weights of an ensemble) are `f64` and are
// rounded once to `T` where they are used; the numbers that leave (`Polish`, `Solve`) are the
// run log's `f64`, widened exactly. A tolerance below the rounding of `T` is raised to it
// (`polish_tolerance`), never an error.

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// The optimized ansatz a state came from: the operator sequence, its parameters, and whether
/// the state was prepared in product form (every ADAPT-VQE state and every Trotterized one).
#[derive(Clone, Copy, Debug)]
pub struct Ansatz<'a, T: Scalar = f64> {
    pub indices: &'a [usize],
    pub parameters: &'a [T],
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
pub struct Polished<T: Scalar = f64> {
    pub parameters: Vec<T>,
    pub state: State<T>,
    pub energy: T,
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
pub enum Verdict<T: Scalar = f64> {
    Skipped(Skip),
    Polished(Polished<T>),
}

/// One point of the objective a polish minimizes: its energy, its gradient and what the caller
/// keeps of it (the prepared state).
struct Point<K, T: Scalar> {
    energy: T,
    gradient: Vec<T>,
    kept: K,
}

/// The result of [`QuantumProblem::continue_polish`]: the parameters and point it ended on
/// (the held ones when the continued point did not lower `|g|`: `kept` false) and its report.
struct Continued<K, T: Scalar> {
    parameters: Vec<T>,
    point: Point<K, T>,
    report: Polish,
    kept: bool,
}

enum Run<K, T: Scalar> {
    Skipped(Skip),
    Continued(Continued<K, T>),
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
pub struct ZVector<T: Scalar = f64> {
    pub z: Vec<T>,
    pub z_norm: T,
    /// `z . g`, the first-order energy lowering a Newton step would bring.
    pub z_dot_g: T,
    pub solve: Solve,
    /// `phi± = psi ± scale psi'`, `psi'` the exact tangent along `z` (not normalized).
    pub scale: T,
    pub plus: State<T>,
    pub minus: State<T>,
}

// Built once per run and matched in place; boxing the large variant buys nothing.
#[allow(clippy::large_enum_variant)]
pub enum Residual<T: Scalar = f64> {
    /// `|g|` is under the floor: the state is stationary and the correction is skipped.
    Stationary {
        gradient_norm: T,
    },
    Corrected {
        gradient_norm: T,
        z: ZVector<T>,
    },
}
impl<T: Scalar> Residual<T> {
    pub fn gradient_norm(&self) -> T {
        match self {
            Self::Stationary { gradient_norm } | Self::Corrected { gradient_norm, .. } => {
                *gradient_norm
            }
        }
    }
}

/// Shifted states for one ensemble weight `w_j` in [`SubspaceResidual::Corrected`].
pub struct SubspaceTerm<T: Scalar = f64> {
    pub weight: T,
    pub state: State<T>,
    pub plus: State<T>,
    pub minus: State<T>,
    pub scale: T,
}

/// Weighted subspace Lagrangian correction solving `H_ens z_n = grad <psi_n | H | psi_n>`.
pub enum SubspaceResidual<T: Scalar = f64> {
    Stationary {
        gradient_norm: T,
    },
    Corrected {
        gradient_norm: T,
        z: Vec<T>,
        z_norm: T,
        z_dot_g_ens: T,
        solve: Solve,
        terms: Vec<SubspaceTerm<T>>,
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
fn subspace_coefficients<T: Scalar>(
    prepared: &[&[Complex<T>]],
    eigenstate: &[Complex<T>],
) -> Result<Vec<Complex<T>>> {
    let coeffs: Vec<Complex<T>> = prepared.iter().map(|p| inner(p, eigenstate)).collect();
    let proj_sq: T = running_sum(coeffs.iter().map(|c| c.norm_sqr()));
    if (T::ONE - proj_sq).mag() > T::STATE_OVERLAP_TOLERANCE {
        return Err(invalid(format!(
            "eigenstate lies outside the prepared subspace span (projection norm^2 = {:.6e})",
            proj_sq.report()
        )));
    }
    Ok(coeffs)
}

/// `state` must be the state `prepared` (the ansatz's own), to a global phase.
fn check_prepared<T: Scalar>(prepared: &[Complex<T>], state: &[Complex<T>]) -> Result<()> {
    if prepared.len() != state.len() {
        return Err(invalid(
            "the state and the ansatz live in different registers",
        ));
    }
    let overlap: Complex<T> = inner(prepared, state);
    if (T::ONE - overlap.re.hyp(overlap.im)).mag() > T::STATE_OVERLAP_TOLERANCE {
        return Err(invalid(format!(
            "the state is not the one the operator sequence and parameters prepare (overlap {:.3e}): \
             the Lagrangian correction needs the optimized ansatz it differentiates",
            overlap.re.hyp(overlap.im).report()
        )));
    }
    Ok(())
}

fn norm<T: Scalar>(v: &[T]) -> T {
    running_sum(v.iter().map(|&x| x * x)).root()
}
/// The largest magnitude of a vector (zero for none).
fn largest_of<T: Scalar>(v: &[T]) -> T {
    v.iter()
        .fold(T::ZERO, |m, g| if g.mag() > m { g.mag() } else { m })
}

/// The report of a solve for the run log (`f64`, the widening exact).
fn solve_report<T: Scalar>(
    solution: &symmetric_solve::Solution<T>,
    n: usize,
    exact: bool,
    gradient_evaluations: usize,
    hamiltonian_actions: usize,
) -> Solve {
    Solve {
        parameters: n,
        exact,
        gradient_evaluations,
        hamiltonian_actions,
        noise: solution.noise.report(),
        cutoff: solution.cutoff.report(),
        lowest: solution.eigenvalues[0].report(),
        highest: solution.eigenvalues[n - 1].report(),
        smallest_kept: solution.smallest_kept.map(|v| v.report()),
        dropped: solution.dropped,
        dropped_gradient: solution.dropped_rhs.report(),
        neglected_scale: solution.neglected_scale().report(),
    }
}

/// The generators and angles a product-form state applies, in order, and how each angle
/// derives from the parameters (`links[j] = (parameter, weight)`; one to one without a
/// Hamiltonian-variational expansion).
struct Product<'a, T: Scalar> {
    ops: Vec<&'a Operator<T>>,
    angles: Vec<T>,
    links: Vec<(usize, T)>,
}

/// `out = G input` for one generator.
fn act<T: Scalar>(
    generator: &Operator<T>,
    basis: &Basis,
    input: &[Complex<T>],
    out: &mut [Complex<T>],
) {
    generator.apply_into(basis, input, out);
}

impl<T: Scalar> QuantumProblem<T> {
    fn product<'a>(&'a self, indices: &[usize], parameters: &[T]) -> Result<Product<'a, T>> {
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
            links: (0..parameters.len()).map(|i| (i, T::ONE)).collect(),
        })
    }

    /// `out = H input`.
    fn hamiltonian_into(&self, basis: &Basis, input: &[Complex<T>], out: &mut [Complex<T>]) {
        match &self.sparse {
            Some(sparse) => sparse.apply_into(input, out),
            None => self.hamiltonian.apply_into(basis, input, out),
        }
    }

    fn reference_vector(&self, basis: &Basis) -> Result<mandacaru_math::Buffer<Complex<T>>> {
        let mut out = self.context.allocate::<Complex<T>>(basis.len())?;
        out.as_mut_slice()[basis.reference] = Complex::new(T::ONE, T::ZERO);
        Ok(out)
    }

    /// The state `psi` and its tangent `psi' = sum_k v_k d psi / d theta_k` of a product-form
    /// ansatz from an arbitrary `initial` state vector, by one forward sweep.
    fn forward_tangent_from(
        &self,
        basis: &Basis,
        product: &Product<'_, T>,
        initial: &[Complex<T>],
        v: &[T],
    ) -> Result<mandacaru_math::Buffer<Complex<T>>> {
        let ctx = &self.context;
        let d = basis.len();
        let mut rows = stack::<T>(ctx, 2, d)?;
        rows.as_mut_slice()[..d].copy_from_slice(initial);
        let mut action = ctx.allocate::<Complex<T>>(d)?;
        for (j, (g, &angle)) in product.ops.iter().zip(&product.angles).enumerate() {
            exponential(
                ctx,
                basis,
                (&[*g], &[angle]),
                rows.as_mut_slice(),
                2,
                &[None],
            )?;
            let (i, w) = product.links[j];
            let direction = w * v[i];
            if direction != T::ZERO {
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
        product: &Product<'_, T>,
        initial: &[Complex<T>],
    ) -> Result<DMatrix<T>> {
        let ctx = &self.context;
        let d = basis.len();
        let n = product.ops.len();
        let mut states = stack::<T>(ctx, n.max(1), d)?;
        let mut adjoints = stack::<T>(ctx, n.max(1), d)?;
        let mut row = ctx.allocate::<Complex<T>>(d)?;
        row.as_mut_slice().copy_from_slice(initial);
        for (j, (g, &angle)) in product.ops.iter().zip(&product.angles).enumerate() {
            exponential(ctx, basis, (&[*g], &[angle]), row.as_mut_slice(), 1, &[])?;
            states.as_mut_slice()[j * d..(j + 1) * d].copy_from_slice(row.as_slice());
        }
        let mut lambda = ctx.allocate::<Complex<T>>(d)?;
        self.hamiltonian_into(basis, row.as_slice(), lambda.as_mut_slice());
        let energy = inner(row.as_slice(), lambda.as_slice()).re;
        for (l, p) in lambda.as_mut_slice().iter_mut().zip(row.as_slice()) {
            *l -= *p * energy;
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
                    (&[product.ops[k]], &[-product.angles[k]]),
                    lambda.as_mut_slice(),
                    1,
                    &[],
                )?;
            }
        }
        drop(lambda);
        let mut second = DMatrix::<T>::zeros(n, n);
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
                    (&[product.ops[k]], &[product.angles[k]]),
                    row.as_mut_slice(),
                    1,
                    &[],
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
        let derivatives: Vec<&[Complex<T>]> = (0..n).map(|k| &all[k * d..(k + 1) * d]).collect();
        let finish = |k: usize, row: &mut [Complex<T>]| -> Vec<T> {
            for (r, p) in row.iter_mut().zip(derivatives[k]) {
                *r -= *p * energy;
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
        let hessian = (first + second) * T::constant(2.);
        if hessian.iter().any(|v| !v.is_finite_value()) {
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
        ansatz: &Ansatz<'_, T>,
        options: &Options,
    ) -> Result<(DMatrix<T>, usize, usize)> {
        self.parameter_hessian_from(ansatz, None, options)
    }

    fn parameter_hessian_from(
        &self,
        ansatz: &Ansatz<'_, T>,
        initial: Option<&[Complex<T>]>,
        options: &Options,
    ) -> Result<(DMatrix<T>, usize, usize)> {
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
            let mut hessian = DMatrix::<T>::zeros(n, n);
            for (a, &(i, wi)) in product.links.iter().enumerate() {
                for (b, &(k, wk)) in product.links.iter().enumerate() {
                    hessian[(i, k)] += wi * wk * angles[(a, b)];
                }
            }
            return Ok((hessian, 0, product.ops.len() + 1));
        }
        let mut hessian = DMatrix::<T>::zeros(n, n);
        let step = T::constant(options.hessian_step);
        for column in 0..n {
            let shifted = |sign: T| -> Result<Vec<T>> {
                let mut theta = ansatz.parameters.to_vec();
                theta[column] += sign * step;
                match initial {
                    Some(state) => Ok(self
                        .evaluate_from_state(ansatz.indices, &theta, false, state)?
                        .gradient),
                    None => Ok(self.evaluate(ansatz.indices, &theta, false)?.gradient),
                }
            };
            let (up, down) = (shifted(T::ONE)?, shifted(-T::ONE)?);
            for row in 0..n {
                hessian[(row, column)] = (up[row] - down[row]) / (T::constant(2.) * step);
            }
        }
        Ok((hessian, 2 * n, 2 * n))
    }

    /// The exact tangent `psi' = sum_k z_k d psi / d theta_k` of the ansatz state from `initial`
    /// (`basis.reference` when `None`).
    fn tangent_from(
        &self,
        ansatz: &Ansatz<'_, T>,
        initial: Option<&[Complex<T>]>,
        z: &[T],
    ) -> Result<mandacaru_math::Buffer<Complex<T>>> {
        let ctx = &self.context;
        let basis = self.register("the Lagrangian tangent state")?;
        let d = basis.len();
        let mut out = ctx.allocate::<Complex<T>>(d)?;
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
        let rows = super::evolution::state_from::<T>(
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

    fn tangent(
        &self,
        ansatz: &Ansatz<'_, T>,
        z: &[T],
    ) -> Result<mandacaru_math::Buffer<Complex<T>>> {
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
    fn continue_polish<K>(
        &self,
        options: &Options,
        parameters: &[T],
        evaluate: impl Fn(&[T]) -> Result<Point<K, T>>,
        check_held: impl FnOnce(&K) -> Result<()>,
    ) -> Result<Run<K, T>> {
        let Some(polishing) = options.polish else {
            return Ok(Run::Skipped(Skip::Off));
        };
        if !(polishing.tolerance > 0.)
            || !(polishing.ceiling >= 0.)
            || polishing.max_iterations == 0
        {
            return Err(invalid(
                "the force-grade polish needs a positive tolerance, a nonnegative ceiling and an iteration budget",
            ));
        }
        let (tolerance, ceiling, floor) = (
            raised_tolerance(polishing.tolerance, 32),
            raised_tolerance(polishing.ceiling, 1024),
            raised_tolerance(options.floor, 32),
        );
        self.context.run(|| {
            let held = evaluate(parameters)?;
            check_held(&held.kept)?;
            let before = norm(&held.gradient);
            let largest = largest_of(&held.gradient);
            // A nonfinite gradient is the Lagrangian correction's to refuse by name.
            let skip = if !before.is_finite_value() || before > ceiling {
                Some(Skip::Displaced)
            } else if before <= floor {
                Some(Skip::Stationary)
            } else if largest <= tolerance {
                Some(Skip::ForceGrade)
            } else {
                None
            };
            if let Some(skip) = skip {
                return Ok(Run::Skipped(skip));
            }
            let bfgs = optimizer::Options {
                method: optimizer::Method::Bfgs,
                tolerance: Some(tolerance.report()),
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
            let max_after = largest_of(&after.gradient);
            let report = |kept: bool| Polish {
                gradient_before: before.report(),
                gradient_after: if kept {
                    after_norm.report()
                } else {
                    before.report()
                },
                max_gradient_after: if kept {
                    max_after.report()
                } else {
                    largest.report()
                },
                energy_change: if kept {
                    (after.energy - held.energy).report()
                } else {
                    0.
                },
                ensemble_change: None,
                distance: if kept {
                    norm(
                        &outcome
                            .parameters
                            .iter()
                            .zip(parameters)
                            .map(|(&a, &b)| a - b)
                            .collect::<Vec<_>>(),
                    )
                    .report()
                } else {
                    0.
                },
                steps: outcome.steps,
                evaluations: outcome.history.len(),
                kept,
                converged: kept && max_after <= tolerance,
                message: outcome.message.clone(),
            };
            Ok(Run::Continued(
                if after_norm.is_finite_value() && after_norm < before {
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
        ansatz: &Ansatz<'_, T>,
        state: &[Complex<T>],
        options: &Options,
    ) -> Result<Verdict<T>> {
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
            |held| check_prepared(held.as_slice(), state),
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
        ansatz: &Ansatz<'_, T>,
        state: &[Complex<T>],
        options: &Options,
    ) -> Result<Option<Polished<T>>> {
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
        ansatz: &Ansatz<'_, T>,
        weights: &[f64],
        eigenstate: &[Complex<T>],
        options: &Options,
    ) -> Result<Verdict<T>> {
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
                    let mut energy = T::ZERO;
                    let mut gradient = vec![T::ZERO; theta.len()];
                    let mut prepared = Vec::with_capacity(weights.len());
                    for (&w, seed) in weights.iter().zip(&seeds) {
                        let w = T::constant(w);
                        let at = self.evaluate_from_state(
                            indices,
                            theta,
                            product_form,
                            seed.as_slice(),
                        )?;
                        energy += w * at.energy;
                        for (g, x) in gradient.iter_mut().zip(&at.gradient) {
                            *g += w * *x;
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
                    let views = held.iter().map(|s| s.as_slice()).collect::<Vec<_>>();
                    coefficients = subspace_coefficients(&views, eigenstate)?;
                    Ok(())
                },
            )?;
            let c = match run {
                Run::Skipped(skip) => return Ok(Verdict::Skipped(skip)),
                Run::Continued(c) => c,
            };
            let held_energy = self.expectation(basis, eigenstate)?;
            let mut buffer = self.context.allocate::<Complex<T>>(d)?;
            if c.kept {
                let polished = c
                    .point
                    .kept
                    .iter()
                    .map(|s| s.as_slice())
                    .collect::<Vec<_>>();
                for (i, out) in buffer.as_mut_slice().iter_mut().enumerate() {
                    *out = coefficients
                        .iter()
                        .zip(&polished)
                        .map(|(&coefficient, state)| coefficient * state[i])
                        .fold(Complex::new(T::ZERO, T::ZERO), |a, b| a + b);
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
            report.energy_change = (energy - held_energy).report();
            let parameters = c.parameters;
            Ok(Verdict::Polished(Polished {
                parameters,
                state: State::new(buffer),
                energy,
                report,
            }))
        })
    }

    /// `<state|H|state>`.
    fn expectation(&self, basis: &Basis, state: &[Complex<T>]) -> Result<T> {
        let mut out = self.context.allocate::<Complex<T>>(state.len())?;
        self.hamiltonian_into(basis, state, out.as_mut_slice());
        Ok(inner(state, out.as_slice()).re)
    }

    /// The determinants `|row_j>` of the first `count` references of the particle sector (the
    /// seeds a subspace ensemble evolves) and their rows.
    fn subspace_seeds(
        &self,
        d: usize,
        count: usize,
    ) -> Result<(Vec<usize>, Vec<mandacaru_math::Buffer<Complex<T>>>)> {
        let rows = self.subspace_ref_rows(count)?;
        let seeds = rows
            .iter()
            .map(|&row| {
                let mut seed = self.context.allocate::<Complex<T>>(d)?;
                seed.as_mut_slice()[row] = Complex::new(T::ONE, T::ZERO);
                Ok(seed)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((rows, seeds))
    }

    /// The parameter gradient of the state `state`, which must be this ansatz's state, and the
    /// solution of `H z = g` with the states `psi ± s psi'`.
    pub fn lagrangian(
        &self,
        ansatz: &Ansatz<'_, T>,
        state: &[Complex<T>],
        options: &Options,
    ) -> Result<Residual<T>> {
        let Ansatz {
            indices,
            parameters,
            product_form,
        } = *ansatz;
        if parameters.iter().any(|v| !v.is_finite_value())
            || !(options.floor >= 0.)
            || !(options.hessian_step > 0.)
        {
            return Err(invalid("the Lagrangian correction needs finite parameters, a nonnegative floor and a positive step"));
        }
        self.context.run(|| {
            let at = self.evaluate(indices, parameters, product_form)?;
            check_prepared(at.state.as_slice(), state)?;
            let gradient = at.gradient;
            let gradient_norm = norm(&gradient);
            if gradient.len() != parameters.len() || !gradient_norm.is_finite_value() {
                return Err(invalid("the parameter gradient is nonfinite or mis-sized"));
            }
            if gradient_norm <= raised_tolerance::<T>(options.floor, 32) {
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
                     (|g| = {:.3e}): {e}{saddle}",
                    gradient_norm.report()
                ))
            })?;
            let z_norm = norm(&solution.x);
            if !(z_norm > T::ZERO) || !z_norm.is_finite_value() {
                return Err(invalid(format!(
                    "every direction of the parameter Hessian lies below its noise cutoff {:.3e} (|g| = {:.3e}): \
                     there is no curvature to build the Lagrangian force correction from",
                    solution.cutoff.report(),
                    gradient_norm.report()
                )));
            }
            let z_dot_g = running_sum(solution.x.iter().zip(&gradient).map(|(&z, &g)| z * g));
            let solve = solve_report(&solution, n, product_form, gradient_evaluations, hamiltonian_actions);
            let tangent = self.tangent(ansatz, &solution.x)?;
            let tangent_norm = inner(tangent.as_slice(), tangent.as_slice()).re.root();
            if !(tangent_norm > T::ZERO) || !tangent_norm.is_finite_value() {
                return Err(invalid("the tangent of the ansatz along z vanishes: z lies in the redundant parameter directions"));
            }
            let scale = T::ONE / tangent_norm;
            let shifted = |sign: T| -> Result<State<T>> {
                let mut buffer = self.context.allocate::<Complex<T>>(state.len())?;
                for ((o, p), t) in buffer
                    .as_mut_slice()
                    .iter_mut()
                    .zip(at.state.as_slice())
                    .zip(tangent.as_slice())
                {
                    *o = p + t * (sign * scale);
                }
                Ok(State::new(buffer))
            };
            let (plus, minus) = (shifted(T::ONE)?, shifted(-T::ONE)?);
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
        ansatz: &Ansatz<'_, T>,
        weights: &[f64],
        eigenstate: &[Complex<T>],
        options: &Options,
    ) -> Result<SubspaceResidual<T>> {
        super::subspace::validate_subspace_weights(weights)?;
        let Ansatz {
            indices,
            parameters,
            product_form,
        } = *ansatz;
        if parameters.iter().any(|v| !v.is_finite_value())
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
            let views: Vec<&[Complex<T>]> = evals.iter().map(|e| e.state.as_slice()).collect();
            let coeffs = subspace_coefficients(&views, eigenstate)?;
            let mut chi0 = self.context.allocate::<Complex<T>>(d)?;
            for (&row, &c) in ref_rows.iter().zip(&coeffs) {
                chi0.as_mut_slice()[row] = c;
            }
            let eval_n =
                self.evaluate_from_state(indices, parameters, product_form, chi0.as_slice())?;
            let gradient = eval_n.gradient;
            let gradient_norm = norm(&gradient);
            if gradient.len() != parameters.len() || !gradient_norm.is_finite_value() {
                return Err(invalid("the eigenstate parameter gradient is nonfinite or mis-sized"));
            }
            if parameters.is_empty() || gradient_norm <= raised_tolerance::<T>(options.floor, 32) {
                return Ok(SubspaceResidual::Stationary { gradient_norm });
            }
            let n = parameters.len();
            if n > options.max_parameters {
                return Err(invalid(format!(
                    "the subspace Lagrangian force correction refuses {n} parameters (limit {})",
                    options.max_parameters
                )));
            }
            let weights: Vec<T> = weights.iter().map(|&w| T::constant(w)).collect();
            let mut hessian = DMatrix::<T>::zeros(n, n);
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
                         (|g| = {:.3e}): {e}{saddle}",
                        gradient_norm.report()
                    ))
                },
            )?;
            let z_norm = norm(&solution.x);
            if !(z_norm > T::ZERO) || !z_norm.is_finite_value() {
                return Err(invalid(format!(
                    "every direction of the subspace Hessian lies below its noise cutoff {:.3e} (|g| = {:.3e})",
                    solution.cutoff.report(),
                    gradient_norm.report()
                )));
            }
            let z_dot_g_ens: T = running_sum(weights.iter().zip(&evals).map(|(&w, ev)| {
                w * running_sum(solution.x.iter().zip(&ev.gradient).map(|(&a, &b)| a * b))
            }));
            let solve = solve_report(&solution, n, product_form, gradient_evaluations, hamiltonian_actions);
            let mut weighted_tangent_sq = T::ZERO;
            let mut terms = Vec::with_capacity(weights.len());
            for (j, &w) in weights.iter().enumerate() {
                let tangent =
                    self.tangent_from(ansatz, Some(ref_states[j].as_slice()), &solution.x)?;
                let t_norm = inner(tangent.as_slice(), tangent.as_slice())
                    .re
                    .root();
                weighted_tangent_sq += w * t_norm * t_norm;
                let prepared = &evals[j].state;
                let (scale, plus, minus) = if t_norm > T::ZERO {
                    let s = T::ONE / t_norm;
                    let mut p = self.context.allocate::<Complex<T>>(d)?;
                    let mut m = self.context.allocate::<Complex<T>>(d)?;
                    for ((po, mo), (&pr, &tg)) in p
                        .as_mut_slice()
                        .iter_mut()
                        .zip(m.as_mut_slice())
                        .zip(prepared.as_slice().iter().zip(tangent.as_slice()))
                    {
                        *po = pr + tg * s;
                        *mo = pr - tg * s;
                    }
                    (s, State::new(p), State::new(m))
                } else {
                    (
                        T::ZERO,
                        State::new(self.context.allocate::<Complex<T>>(d)?),
                        State::new(self.context.allocate::<Complex<T>>(d)?),
                    )
                };
                terms.push(SubspaceTerm {
                    weight: w,
                    state: State::new({
                        let mut buf = self.context.allocate::<Complex<T>>(d)?;
                        buf.as_mut_slice().copy_from_slice(prepared.as_slice());
                        buf
                    }),
                    plus,
                    minus,
                    scale,
                });
            }
            if !(weighted_tangent_sq > T::ZERO) || !weighted_tangent_sq.is_finite_value() {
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
/// Every number is the run's scalar `T`.
#[derive(Clone, Debug, Default)]
pub struct MeasuredEnergy<T = f64> {
    pub error: T,
    pub gradient: Vec<(usize, T)>,
    pub hessian: Vec<(usize, usize, T)>,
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
pub struct MeasuredZ<T: Scalar = f64> {
    pub gradient_norm: T,
    pub solution: Option<symmetric_solve::Solution<T>>,
    /// `sigma(lambda_i)`, in the solution's eigenvalue order (empty without a solution).
    pub curvature_errors: Vec<T>,
    pub z_covariance: Option<DMatrix<T>>,
    /// `|z|` (zero without a solution).
    pub z_norm: T,
    /// On a sampled device with a solution: the error of the lowest eigenvalue, and the smallest
    /// `|lambda_i| / sigma(lambda_i)` over the eigenvalues with an error (`None` otherwise).
    pub lowest_curvature_error: Option<T>,
    pub curvature_significance: Option<T>,
}

/// `out += dH_e x`.
fn add_hessian_action<T: Scalar>(energy: &MeasuredEnergy<T>, x: &[T], out: &mut [T]) {
    for &(p, q, c) in &energy.hessian {
        out[p] += c * x[q];
    }
}

pub fn measured_z<T: Scalar>(
    gradient: &[T],
    hessian: &DMatrix<T>,
    energies: &[MeasuredEnergy<T>],
    options: &Options,
) -> Result<MeasuredZ<T>> {
    let n = gradient.len();
    let gradient_norm = norm(gradient);
    if !gradient_norm.is_finite_value() || hessian.shape() != (n, n) {
        return Err(invalid(
            "the measured gradient and Hessian must be finite and of one size",
        ));
    }
    if energies.iter().any(|e| {
        !(e.error >= T::ZERO)
            || e.gradient
                .iter()
                .any(|&(i, c)| i >= n || !c.is_finite_value())
            || e.hessian
                .iter()
                .any(|&(p, q, c)| p >= n || q >= n || !c.is_finite_value())
    }) {
        return Err(invalid(
            "a measured energy's error and dependences must be finite and within the parameters",
        ));
    }
    if gradient_norm <= raised_tolerance::<T>(options.floor, 32) {
        return Ok(MeasuredZ {
            gradient_norm,
            solution: None,
            curvature_errors: vec![],
            z_covariance: None,
            z_norm: T::ZERO,
            lowest_curvature_error: None,
            curvature_significance: None,
        });
    }
    let sampled = energies.iter().any(|e| e.error > T::ZERO);
    let mut curvature_errors = vec![T::ZERO; n];
    if sampled {
        // Checked before the solve, so a noise-swamped eigenvalue that came out negative is
        // reported as what it is, not as a negative curvature.
        let symmetric = (hessian + hessian.transpose()) * T::constant(0.5);
        let (values, vectors) = mandacaru_math::linalg::real_eigen(symmetric)?;
        let significance = T::constant(CURVATURE_SIGNIFICANCE);
        for (i, error) in curvature_errors.iter_mut().enumerate() {
            let v = vectors.column(i);
            // Sums from -0, as `Sum` of floats starts.
            *error = energies
                .iter()
                .filter(|e| e.error > T::ZERO)
                .fold(-T::ZERO, |total, e| {
                    let d = e
                        .hessian
                        .iter()
                        .fold(-T::ZERO, |d, &(p, q, c)| d + c * v[p] * v[q]);
                    let term = d * e.error;
                    total + term * term
                })
                .root();
            if *error > T::ZERO && values[i].mag() < significance * *error {
                return Err(invalid(format!(
                    "the measured parameter Hessian has the curvature {:.3e} Ha with a shot-noise standard \
                     error of {:.3e} Ha (eigenvalue {} of {n}), within {CURVATURE_SIGNIFICANCE} standard \
                     errors of zero: the device force's Z-vector correction along that direction would be \
                     set by shot noise (|g| = {:.3e}). Raise shots by at least a factor {:.1} \
                     (the error falls as 1/sqrt(shots)), or optimize closer to the minimum",
                    values[i].report(),
                    error.report(),
                    i + 1,
                    gradient_norm.report(),
                    (CURVATURE_SIGNIFICANCE * error.report() / values[i].report().abs().max(f64::MIN_POSITIVE))
                        .powi(2)
                        .min(1e12),
                )));
            }
        }
    }
    let solution = symmetric_solve::solve(hessian, gradient, &options.solver).map_err(|e| {
        invalid(format!(
            "the measured parameter Hessian cannot be inverted for the device force's Z-vector correction \
             (|g| = {:.3e}): {e}",
            gradient_norm.report()
        ))
    })?;
    if !(norm(&solution.x) > T::ZERO) {
        return Err(invalid(format!(
            "every direction of the measured parameter Hessian lies below its cutoff {:.3e} (|g| = {:.3e})",
            solution.cutoff.report(),
            gradient_norm.report()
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
            .filter(|(_, e)| **e > T::ZERO)
            .map(|(&v, &e)| v.mag() / e)
            .fold(
                T::constant(f64::INFINITY),
                |low, x| if x < low { x } else { low },
            )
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
fn covariance<T: Scalar>(
    solution: &symmetric_solve::Solution<T>,
    gradient: &[T],
    energies: &[MeasuredEnergy<T>],
) -> DMatrix<T> {
    let n = gradient.len();
    let v = &solution.vectors;
    let mut pseudo = DMatrix::<T>::zeros(n, n);
    let mut dropped = DMatrix::<T>::zeros(n, n);
    for (i, &value) in solution.eigenvalues.iter().enumerate() {
        let column = v.column(i);
        if value.mag() <= solution.cutoff {
            dropped += column * column.transpose();
        } else {
            pseudo += column * column.transpose() / value;
        }
    }
    let z = &solution.x;
    let rest: Option<(Vec<T>, Vec<T>)> = (solution.dropped > 0).then(|| {
        let g = nalgebra::DVector::from_column_slice(gradient);
        let r = &dropped * &g;
        let y = &pseudo * nalgebra::DVector::from_column_slice(z);
        (r.iter().copied().collect(), y.iter().copied().collect())
    });
    let mut out = DMatrix::<T>::zeros(n, n);
    let mut u = vec![T::ZERO; n];
    for energy in energies.iter().filter(|e| e.error > T::ZERO) {
        u.iter_mut().for_each(|x| *x = T::ZERO);
        for &(i, c) in &energy.gradient {
            u[i] += c;
        }
        let mut action = vec![T::ZERO; n];
        add_hessian_action(energy, z, &mut action);
        for (a, &b) in u.iter_mut().zip(&action) {
            *a -= b;
        }
        let mut dz = &pseudo * nalgebra::DVector::from_column_slice(&u);
        if let Some((r, y)) = &rest {
            let mut on_r = vec![T::ZERO; n];
            add_hessian_action(energy, r, &mut on_r);
            let on_r = nalgebra::DVector::from_column_slice(&on_r);
            dz += &pseudo * (&pseudo * on_r);
            let mut on_y = vec![T::ZERO; n];
            add_hessian_action(energy, y, &mut on_y);
            dz += &dropped * nalgebra::DVector::from_column_slice(&on_y);
        }
        out.ger(energy.error * energy.error, &dz, &dz, T::constant(1.));
    }
    out
}
