use super::evaluator::{adapt_hessian, parameter_bits, Ensemble, Evaluated, Evaluator};
use super::invalid;
use crate::{
    search::kernel, search::kernel::Action, search::kernel::Kernel, search::kernel::Move,
    solver::Execution, QuantumProblem, Scalar,
};
use mandacaru_math::random::Rng;
use mandacaru_math::{Real, Result};
use serde_json::{json, Value};

/// One replica: its current state and its own random stream.
pub(super) struct Replica<T: Scalar = f64> {
    pub(super) current: Evaluated<T>,
    pub(super) random: Rng,
}
/// Replica `replica`'s stream: replica 0 draws the stream of a single chain at `seed`.
pub(super) fn replica_stream(seed: u64, replica: usize) -> Rng {
    if replica == 0 {
        Rng(seed)
    } else {
        let mut mixer = Rng(seed ^ (replica as u64).wrapping_mul(0xa0761d6478bd642f));
        Rng(mixer.next_u64())
    }
}
type StepOutcome<T> = (T, Option<(T, T)>, bool);

/// A vector of the calculation as the `f64` numbers of the JSON record (an outside interface: the
/// run log and the training data are `f64`); the widening is exact.
fn widened<T: Scalar>(values: &[T]) -> Vec<f64> {
    values.iter().map(|v| v.report()).collect()
}

pub(super) fn record<T: Scalar>(
    step: usize,
    action: Action,
    source: &Evaluated<T>,
    proposed: &Evaluated<T>,
    temperature: f64,
    outcome: Option<StepOutcome<T>>,
    vectors: bool,
) -> Result<Value> {
    let outcome = outcome.map(|(forward, reverse, accepted)| {
        (
            forward.report(),
            reverse.map(|(reverse, ratio)| (reverse.report(), ratio.report())),
            accepted,
        )
    });
    let (source_energy, energy) = (source.energy.report(), proposed.energy.report());
    let (source_cost, cost) = (source.cost.report(), proposed.cost.report());
    let mut row = json!({"step":step,"move":action.kind.name(),"position":action.position,
        "operator":if matches!(action.kind,Move::Insert|Move::Replace) {Some(action.operator)} else {None},
        "source":source.sequence,"proposed":proposed.sequence,"source_parameters":widened(&source.parameters),"parameters":widened(&proposed.parameters),
        "source_energy":source_energy,"energy":energy,"source_cost":source_cost,"cost":cost,
        "delta_energy":(proposed.energy-source.energy).report(),"delta_cost":(proposed.cost-source.cost).report(),
        "temperature":temperature,"log_q_forward":outcome.as_ref().map(|v|v.0),
        "log_q_reverse":outcome.as_ref().and_then(|v|v.1.map(|r|r.0)),
        "log_acceptance":outcome.as_ref().and_then(|v|v.1.map(|r|r.1)),
        "accepted":outcome.as_ref().map(|v|v.2),"screened":outcome.is_none(),
        "optimizer_success":proposed.success,"optimizer_message":proposed.message});
    // The four source vectors (pool and sequence long) are the recorded edit's training data: a
    // step row of a chain that records nothing does not copy them.
    if vectors {
        let (screen, weights) = (source.screened()?, source.weighed()?);
        row["source_gradients"] = json!(widened(&screen.gradients));
        row["source_probabilities"] = json!(widened(&screen.probabilities));
        row["source_removal"] = json!(widened(&weights.removal));
        if let Some(curvs) = &screen.curvatures {
            row["source_curvatures"] = json!(widened(curvs));
        }
    }
    Ok(row)
}
/// An operator whose angle has a magnitude at or below this is the identity: `strip_zero_operators`
/// and [`canonical_architecture`] both drop it.
const ZERO_ANGLE: f64 = 1e-14;
/// The architecture of a product ansatz $\prod_k e^{\theta_k G_{\mu_k}}$ in canonical form, by one
/// pass over a stack: an identity (a zero angle) is skipped on arrival; an operator equal to the
/// top of the stack adds its angle into it (exact, since $e^{aG} e^{bG} = e^{(a+b)G}$), and a top
/// whose angle becomes an identity is popped, so $(+t, -t)$ cancels and an identity between two
/// equal operators does not separate them. Two equal operators with a real operator between them
/// are an edit and stay. `parameters` pairs with `indices` one for one, else an error.
pub fn canonical_architecture<T: Real>(indices: &[usize], parameters: &[T]) -> Result<Vec<usize>> {
    if indices.len() != parameters.len() {
        return Err(invalid(
            "an architecture pairs one angle with each operator",
        ));
    }
    let zero_angle = T::constant(ZERO_ANGLE);
    let mut stack: Vec<(usize, T)> = Vec::with_capacity(indices.len());
    for (&index, &angle) in indices.iter().zip(parameters) {
        if angle.mag() <= zero_angle {
            continue;
        }
        match stack.last_mut() {
            Some((top, total)) if *top == index => {
                *total += angle;
                if total.mag() <= zero_angle {
                    stack.pop();
                }
            }
            _ => stack.push((index, angle)),
        }
    }
    Ok(stack.into_iter().map(|(index, _)| index).collect())
}
pub(super) fn strip_zeros_from<T: Scalar>(
    problem: &QuantumProblem<T>,
    state: &mut Evaluated<T>,
    length_penalty: f64,
    sparse_kernels: bool,
    ensemble: Option<&Ensemble<'_, T>>,
    execution: Option<&mut (dyn Execution<T> + '_)>,
) -> Result<()> {
    let zero_angle = T::constant(ZERO_ANGLE);
    let keep: Vec<usize> = state
        .parameters
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p.mag() > zero_angle)
        .map(|(i, _)| i)
        .collect();
    if keep.len() == state.sequence.len() {
        return Ok(());
    }
    state.sequence = keep.iter().map(|&i| state.sequence[i]).collect();
    state.parameters = keep.iter().map(|&i| state.parameters[i]).collect();
    let energy = if let Some(exec) = execution {
        exec.evaluate(problem, &state.sequence, &state.parameters, false)?
            .energy
    } else {
        match ensemble {
            Some(ens) => {
                problem
                    .subspace_probe_capturing(
                        &state.sequence,
                        &state.parameters,
                        true,
                        ens.weights,
                        ens.ref_rows,
                        None,
                        sparse_kernels,
                    )?
                    .energy
            }
            None => {
                problem
                    .evaluate_with_mode(&state.sequence, &state.parameters, true, sparse_kernels)?
                    .energy
            }
        }
    };
    state.energy = energy;
    state.cost = energy + T::constant(length_penalty) * T::constant(state.sequence.len() as f64);
    state.screen = None;
    state.weights = None;
    state.hessian = None;
    Ok(())
}
pub(super) struct ReplicaStepData<T: Scalar = f64> {
    pub(super) row: Value,
    pub(super) move_index: usize,
    pub(super) accepted: bool,
    pub(super) proposed: Evaluated<T>,
}
pub(super) fn step_replica<T: Scalar>(
    evaluator: &mut Evaluator<'_, T>,
    chain: &mut Replica<T>,
    kernel: &Kernel<T>,
    step: usize,
    replica: usize,
    replicas: usize,
    temperature: f64,
    mut execution: Option<&mut (dyn Execution<T> + '_)>,
) -> Result<ReplicaStepData<T>> {
    let ctx = &evaluator.problem.context;
    let options = evaluator.options;
    let current = &mut chain.current;
    let random = &mut chain.random;
    let (screen, weights) = (current.screened()?, current.weighed()?);
    let action = kernel.draw_with(
        ctx,
        &current.sequence,
        &screen.probabilities,
        &screen.insertion,
        &weights.removal,
        current.move_weights,
        random,
    )?;
    let sequence = action.apply(&current.sequence);
    let initial = if options.warm_start {
        action.transfer(&current.parameters, options.replace_inherit)
    } else {
        vec![T::ZERO; sequence.len()]
    };
    let init_bits = (options.warm_start && options.memoize_warm).then(|| parameter_bits(&initial));
    let start_hessian = if options.carry_hessian && options.warm_start {
        current.hessian.as_deref().and_then(|h| {
            adapt_hessian(
                action,
                h,
                current.sequence.len(),
                options.optimizer.method,
                options.replace_inherit,
            )
        })
    } else {
        None
    };
    let (mut proposed, proposed_cache) = evaluator.evaluate(
        sequence,
        initial,
        start_hessian.as_deref(),
        step + 1,
        execution.as_deref_mut(),
    )?;
    let forward = kernel.log_q_with(
        ctx,
        &proposed.sequence,
        &current.sequence,
        &screen.probabilities,
        &screen.insertion,
        &weights.removal,
        current.move_weights,
    )?;
    let mut drawn_log_u = None;
    let mut early_rejected = false;
    if options.early_reject {
        let bound = kernel::log_acceptance(
            T::constant(temperature),
            current.cost,
            proposed.cost,
            forward,
            T::constant(1e-12),
        );
        if bound < T::ZERO {
            let log_u = T::constant(random.uniform()).ln();
            if log_u >= bound {
                early_rejected = true;
            } else {
                drawn_log_u = Some(log_u);
            }
        }
    }
    let (record_outcome, accepted) = if early_rejected {
        (Some((forward, None, false)), false)
    } else {
        if matches!(action.kind, Move::Insert | Move::Replace) {
            evaluator.weigh(
                &mut proposed,
                init_bits.as_deref(),
                execution.as_deref_mut(),
            )?;
        }
        if matches!(action.kind, Move::Delete | Move::Replace) {
            evaluator.screen(
                &mut proposed,
                proposed_cache.as_ref(),
                init_bits.as_deref(),
                execution.as_deref_mut(),
            )?;
        }
        let reverse = kernel.log_q_matched_with(
            &current.sequence,
            &proposed.sequence,
            proposed.screen.as_ref().map(|s| &s.probabilities[..]),
            proposed.screen.as_ref().map(|s| &s.insertion[..]),
            proposed.weights.as_ref().map(|w| &w.removal[..]),
            proposed.move_weights,
        )?;
        let ratio = kernel::log_acceptance(
            T::constant(temperature),
            current.cost,
            proposed.cost,
            forward,
            reverse,
        );
        let accepted = if ratio >= T::ZERO {
            true
        } else {
            let log_u = drawn_log_u.unwrap_or_else(|| T::constant(random.uniform()).ln());
            log_u < ratio
        };
        (Some((forward, Some((reverse, ratio)), accepted)), accepted)
    };
    if accepted {
        evaluator.complete(
            &mut proposed,
            proposed_cache.as_ref(),
            init_bits.as_deref(),
            execution,
        )?;
    }
    let mut row = record(
        step + 1,
        action,
        current,
        &proposed,
        temperature,
        record_outcome,
        options.record,
    )?;
    if replicas > 1 {
        row["replica"] = json!(replica);
    }
    let move_index = match action.kind {
        Move::Insert => 0,
        Move::Delete => 1,
        Move::Replace => 2,
    };
    let recorded_proposed = if accepted {
        let copy = proposed.clone();
        *current = proposed;
        copy
    } else {
        proposed
    };
    Ok(ReplicaStepData {
        row,
        move_index,
        accepted,
        proposed: recorded_proposed,
    })
}
