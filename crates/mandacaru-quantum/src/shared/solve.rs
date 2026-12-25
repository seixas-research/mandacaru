//! VQE and ADAPT-VQE on the slices of a state.
//!
//! The same loop the one-process solver runs for a product ansatz, on the same optimizer and the
//! same selection rules (`solver::screen`, `grown_operators`, `converged`), over the evaluations
//! of [`SharedProblem`]: the energies, gradients and pool gradients it reads are the one-process
//! bits, so the operator chosen at every growth step, the parameters and the energy are too, at
//! any rank count. Every rank runs the loop itself on replicated numbers (the optimizer, the
//! argmax, the Hessian) and meets the others inside the evaluations.
use super::{invalid, SharedProblem, SharedState};
use crate::{
    optimizer,
    solver::{converged, extend_hessian, grown_operators, screen, Iteration, SolveOptions},
};
use mandacaru_algebra::Scalar;
use mandacaru_math::Result;
use std::time::Instant;

/// What a distributed solve returns: the numbers of a [`crate::solver::SolveResult`] and this
/// rank's slice of the state, never a whole state.
pub struct SharedSolve<T: Scalar = f64> {
    pub energy: T,
    /// The energy of the reference determinant.
    pub reference: T,
    pub parameters: Vec<T>,
    pub state: SharedState<T>,
    pub indices: Vec<usize>,
    pub labels: Vec<String>,
    pub iterations: Vec<Iteration<T>>,
    pub history: Vec<T>,
    pub optimizer_steps: usize,
    pub success: bool,
    pub message: String,
    pub final_gradient: T,
    pub elapsed_seconds: f64,
}

impl<T: Scalar> SharedProblem<'_, '_, T> {
    /// A product-ansatz solve on the slices: ADAPT-VQE (`options.adapt`) or a fixed ansatz of
    /// every screenable pool operator (`options.trotter`), re-optimizing every parameter
    /// (`options.quenching`). A collective: every rank passes the same options.
    ///
    /// The one-process solver's other modes raise, by name and before the first collective:
    /// TETRIS, pruning, mid-run checkpoints, a carried or seeded Hessian and a continuation, the
    /// sequential sweep, the summed (non-product) ansatz, and the sparse kernels at 1024 rows or
    /// more (the slices run the dense ones, which `sparse_kernels = false` selects in one
    /// process).
    pub fn solve(&self, options: &SolveOptions<T>) -> Result<SharedSolve<T>> {
        self.refuse(options)?;
        options.validate()?;
        self.ctx().run(|| self.solve_inner(options))
    }

    fn refuse(&self, options: &SolveOptions<T>) -> Result<()> {
        let what = if options.tetris || options.prune {
            "TETRIS and pruned ADAPT"
        } else if options.checkpoint.is_some() {
            "mid-run checkpoints"
        } else if options.hessian.is_some() || options.continuation {
            "a seeded Hessian or a continued growth"
        } else if !options.quenching {
            "the sequential sweep (quenching = false)"
        } else if !options.adapt && !options.trotter {
            "the summed (non-product) ansatz"
        } else if options.sparse_kernels && self.slice.rows() >= 1024 {
            "the sparse kernels at 1024 rows or more (set sparse_kernels = false: the slices run \
             the dense kernels)"
        } else {
            return Ok(());
        };
        Err(invalid(format!(
            "{what} is not distributed: a state split across ranks runs ADAPT-VQE and a fixed \
             product ansatz with every parameter re-optimized"
        )))
    }

    fn solve_inner(&self, options: &SolveOptions<T>) -> Result<SharedSolve<T>> {
        let start = Instant::now();
        let problem = self.problem;
        let ctx = self.ctx();
        let reference = self.forward(&[], &[])?.energy();
        let (mut indices, mut parameters) = (Vec::new(), Vec::new());
        let (mut iterations, mut history, mut steps) = (Vec::new(), Vec::new(), 0);
        let (mut success, mut message) = (false, "growth budget exhausted".to_owned());
        let mut final_gradient = T::ZERO;
        let (energy, state);
        if !options.adapt {
            indices = (0..problem.pool.len())
                .filter(|&i| problem.pool_screenable[i])
                .collect();
            parameters = vec![T::ZERO; indices.len()];
            let outcome = optimizer::minimize_interruptible_deferred_from(
                ctx,
                &parameters,
                &options.optimizer,
                None,
                |t| self.probe(&indices, t),
            )?;
            (parameters, history, steps) = (outcome.parameters, outcome.history, outcome.steps);
            (success, message) = (outcome.success, outcome.message);
            let last = self.evaluate(&indices, &parameters)?;
            final_gradient = optimizer::max_magnitude(&last.gradient);
            (energy, state) = (last.energy, last.state);
        } else {
            let carries_curvature =
                options.carry_hessian && options.optimizer.method.carries_curvature();
            let mut curvature: Option<Vec<T>> = None;
            let mut delta = None;
            let mut last = None;
            for growth in problem.growth_steps(&indices)?..=options.max_growth {
                let forward = self.forward(&indices, &parameters)?;
                let energy = forward.energy();
                let signed = self.pool_gradients(forward.state(), forward.centered_hpsi())?;
                let (gradients, selected, largest) = screen(&problem.pool_screenable, signed);
                final_gradient = largest;
                let stop = converged(options, largest, delta);
                if stop || growth == options.max_growth {
                    if stop {
                        success = true;
                        message = "pool gradients converged".into();
                    }
                    last = Some(forward);
                    break;
                }
                let accepted = indices.len();
                for index in grown_operators(&problem.growth_members, &gradients, selected) {
                    indices.push(index);
                    parameters.push(T::ZERO);
                }
                let start_curvature = curvature
                    .as_deref()
                    .filter(|h| carries_curvature && h.len() == accepted * accepted)
                    .map(|h| extend_hessian(h, accepted, parameters.len()));
                let mut outcome = optimizer::minimize_interruptible_deferred_from(
                    ctx,
                    &parameters,
                    &options.optimizer,
                    start_curvature.as_deref(),
                    |t| self.probe(&indices, t),
                )?;
                parameters = std::mem::take(&mut outcome.parameters);
                curvature = if carries_curvature {
                    outcome.hessian.take()
                } else {
                    None
                };
                delta = Some(outcome.energy - energy);
                steps += outcome.steps;
                iterations.push(Iteration {
                    pool_index: selected,
                    energy: outcome.energy,
                    max_gradient: largest,
                    optimizer_steps: outcome.steps,
                    num_evaluations: outcome.history.len(),
                    success: outcome.success,
                    message: outcome.message.clone(),
                    num_parameters: parameters.len(),
                });
                ctx.report(|| {
                    mandacaru_math::progress::Progress::new("growth")
                        .count("iteration", iterations.len())
                        .energy("reference", reference.report())
                        .energy("energy", outcome.energy.report())
                        .number("gradient_ha", largest.report())
                        .count("optimizer_steps", outcome.steps)
                        .count("pool_index", selected)
                        .text("operator", problem.pool[selected].label.clone())
                });
                history.extend(outcome.history);
            }
            let last = last.ok_or_else(|| invalid("the growth loop ended without a state"))?;
            (energy, state) = (last.energy(), last.state);
        }
        let labels = indices
            .iter()
            .map(|&i| problem.pool[i].label.clone())
            .collect();
        Ok(SharedSolve {
            energy,
            reference,
            parameters,
            state,
            indices,
            labels,
            iterations,
            history,
            optimizer_steps: steps,
            success,
            message,
            final_gradient,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        })
    }
}
