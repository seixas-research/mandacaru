use super::*;
use mandacaru_math::Real as _;

/// A real number argument that is not a `bool` (Python would read `True` as 1.0); every other
/// value is the binding's own float conversion. A `bool` or a value that is not a number is a
/// `TypeError`; its range is the search's to validate (`ValueError`).
pub struct Real(pub f64);

impl<'a, 'py> FromPyObject<'a, 'py> for Real {
    type Error = PyErr;
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if value.is_instance_of::<pyo3::types::PyBool>() {
            return Err(PyTypeError::new_err("a number is required, not a bool"));
        }
        value.extract::<f64>().map(Self)
    }
}

/// The cooling curve `value` of the option `name` (`temperature` or `transfer_temperature`) in
/// `unit`: a number is a constant temperature, a dict has exactly `initial` and `final` and an
/// optional `schedule`; the result is the endpoints in Hartree and the schedule's name. `None`
/// is the default of `temperature` (0.1 to 0.001 eV, geometric, whatever `unit` is). A missing
/// or stray key is a `ValueError`, a value that is not a number (a `bool` included) or a schedule
/// that is not a string a `TypeError`, and an unknown schedule name a `ValueError`; the range of
#[pyfunction]
pub fn adaptive_exploration_step(
    enabled: bool,
    edit_distance: usize,
    streak: usize,
    boost: f64,
) -> (usize, f64) {
    if !enabled {
        return (0, 1.0);
    }
    if edit_distance == 0 {
        let next_streak = streak.saturating_add(1);
        let next_boost = if next_streak >= 2 {
            (boost * 1.5).min(4.0)
        } else {
            boost
        };
        (next_streak, next_boost)
    } else {
        (0, 1.0)
    }
}

#[pyfunction]
pub fn scale_exploration_options(
    temperatures: Vec<f64>,
    proposal_temperature: f64,
    boost: f64,
) -> (Vec<f64>, f64) {
    (
        temperatures.into_iter().map(|t| t * boost).collect(),
        proposal_temperature * boost,
    )
}

/// the numbers is the search's to validate ([`validate_search`], when the calculator is built).
#[pyfunction]
pub fn search_temperature(
    value: Option<&Bound<'_, PyAny>>,
    unit: &str,
    name: &str,
) -> PyResult<([f64; 2], &'static str)> {
    use mandacaru_quantum::search::vasqa::{Schedule, SearchOptions};
    let Some(value) = value else {
        let default = SearchOptions::default();
        return Ok((default.temperatures, default.schedule.name()));
    };
    let to_hartree = mandacaru_math::units::EnergyConversion::between(unit, "Ha").map_err(error)?;
    let number = |item: &Bound<'_, PyAny>| -> PyResult<f64> {
        if item.is_instance_of::<pyo3::types::PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "{name} takes numbers, not a bool"
            )));
        }
        Ok(to_hartree.apply(item.extract::<f64>()?))
    };
    let Ok(dict) = value.cast::<PyDict>() else {
        let constant = number(value)?;
        return Ok(([constant; 2], Schedule::default().name()));
    };
    let shape = || {
        PyValueError::new_err(format!(
            "an annealed {name} takes initial and final values and an optional schedule"
        ))
    };
    let (mut ends, mut schedule) = ([None; 2], Schedule::default());
    for (key, item) in dict.iter() {
        match key.extract::<String>().map_err(|_| shape())?.as_str() {
            "initial" => ends[0] = Some(number(&item)?),
            "final" => ends[1] = Some(number(&item)?),
            "schedule" => {
                schedule = Schedule::parse(&item.extract::<String>()?).map_err(error)?;
            }
            _ => return Err(shape()),
        }
    }
    match ends {
        [Some(initial), Some(last)] => Ok(([initial, last], schedule.name())),
        _ => Err(shape()),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_search_options(
    max_steps: usize,
    transfer_steps: Option<usize>,
    max_length: usize,
    move_weights: [f64; 3],
    temperatures: [f64; 2],
    schedule: &str,
    length_penalty: f64,
    proposal_temperature: f64,
    position_temperature: f64,
    proposal: &str,
    warm_start: bool,
    replace_start: &str,
    screen_insertions: usize,
    record: bool,
    seed: u64,
    optimizer: &str,
    max_iterations: usize,
    max_evaluations: usize,
    tolerance: Option<f64>,
    track_best: bool,
    replicas: usize,
    replica_spacing: f64,
    carry_hessian: bool,
    memoize_warm: bool,
    early_reject: bool,
    strip_zero_operators: bool,
    transfer_annealing: Option<([f64; 2], String)>,
    sparse_kernels: bool,
    screen_hamiltonian_terms: Option<usize>,
) -> PyResult<mandacaru_quantum::search::vasqa::SearchOptions> {
    use mandacaru_quantum::search::vasqa::{Annealing, Schedule};
    if !["gradient", "uniform"].contains(&proposal) || !["zero", "inherit"].contains(&replace_start)
    {
        return Err(PyValueError::new_err(
            "search proposals are gradient or uniform; replacement starts are zero or inherit",
        ));
    }
    Ok(mandacaru_quantum::search::vasqa::SearchOptions {
        max_steps,
        transfer_steps,
        max_length,
        move_weights,
        temperatures,
        schedule: Schedule::parse(schedule).map_err(error)?,
        length_penalty,
        proposal_temperature,
        position_temperature,
        uniform: proposal == "uniform",
        warm_start,
        replace_inherit: replace_start == "inherit",
        screen_insertions,
        record,
        seed,
        optimizer: optimizer::Options {
            method: optimizer::Method::parse(optimizer).map_err(error)?,
            max_iterations,
            max_evaluations,
            tolerance,
            seed,
            track_best,
            ..Default::default()
        },
        replicas,
        replica_spacing,
        carry_hessian,
        memoize_warm,
        sparse_kernels,
        early_reject,
        strip_zero_operators,
        seeded: transfer_annealing
            .map(|(temperatures, schedule)| {
                Schedule::parse(&schedule).map(|schedule| Annealing {
                    temperatures,
                    schedule,
                })
            })
            .transpose()
            .map_err(error)?,
        screen_hamiltonian_terms,
        record_curvatures: false,
    })
}

/// Refuse, when the calculator is built, the search controls the search would refuse when it
/// runs: the same `SearchOptions::validate` on the options `search` would build from them. The
/// optimizer, which the calculator validates on its own, is left at its default. `ValueError`
/// for a number or name outside what the search accepts, `TypeError` for a `bool`
/// `position_temperature`.
#[pyfunction]
#[pyo3(signature=(*,max_steps,max_length,move_weights,temperatures,schedule,length_penalty,proposal_temperature,position_temperature,proposal,warm_start,replace_start,screen_insertions,record,seed,replicas,replica_spacing,carry_hessian,early_reject,strip_zero_operators,transfer_annealing,screen_hamiltonian_terms))]
#[allow(clippy::too_many_arguments)]
pub fn validate_search(
    max_steps: usize,
    max_length: usize,
    move_weights: [f64; 3],
    temperatures: [f64; 2],
    schedule: &str,
    length_penalty: f64,
    proposal_temperature: f64,
    position_temperature: Real,
    proposal: &str,
    warm_start: bool,
    replace_start: &str,
    screen_insertions: usize,
    record: bool,
    seed: u64,
    replicas: usize,
    replica_spacing: f64,
    carry_hessian: bool,
    early_reject: bool,
    strip_zero_operators: bool,
    transfer_annealing: Option<([f64; 2], String)>,
    screen_hamiltonian_terms: Option<usize>,
) -> PyResult<()> {
    let defaults = mandacaru_quantum::search::vasqa::SearchOptions::default();
    build_search_options(
        max_steps,
        None,
        max_length,
        move_weights,
        temperatures,
        schedule,
        length_penalty,
        proposal_temperature,
        position_temperature.0,
        proposal,
        warm_start,
        replace_start,
        screen_insertions,
        record,
        seed,
        "BFGS",
        defaults.optimizer.max_iterations,
        defaults.optimizer.max_evaluations,
        defaults.optimizer.tolerance,
        defaults.optimizer.track_best,
        replicas,
        replica_spacing,
        carry_hessian,
        defaults.memoize_warm,
        early_reject,
        strip_zero_operators,
        transfer_annealing,
        defaults.sparse_kernels,
        screen_hamiltonian_terms,
    )?
    .validate()
    .map_err(error)
}

#[allow(clippy::too_many_arguments)]
fn search_details_json<T: mandacaru_math::Real>(
    acceptance: [(usize, usize); 3],
    optimal_cost: T,
    best_energy: T,
    best_energy_indices: &[usize],
    best_energy_parameters: &[T],
    final_energy: T,
    final_indices: &[usize],
    final_parameters: &[T],
    num_architectures: usize,
    num_screenings: usize,
    failures: &[(usize, String)],
    seed: u64,
    num_gradient_evaluations: usize,
    replicas: usize,
    swap_acceptance: (usize, usize),
    swaps: Vec<serde_json::Value>,
    steps: Vec<serde_json::Value>,
    records: Vec<serde_json::Value>,
    checkpoint: &mandacaru_quantum::search::vasqa::SearchCheckpoint,
) -> PyResult<String> {
    let mut details = serde_json::json!({
        "acceptance_by_move": acceptance,
        "optimal_cost_ha": optimal_cost.report(),
        "best_energy_ha": best_energy.report(),
        "best_energy_indices": best_energy_indices,
        "best_energy_parameters": reported(best_energy_parameters),
        "final_energy_ha": final_energy.report(),
        "final_indices": final_indices,
        "final_parameters": reported(final_parameters),
        "num_architectures": num_architectures,
        "num_screenings": num_screenings,
        "optimizer_failures": failures,
        "seed": seed,
        "completed": true,
        "num_gradient_evaluations": num_gradient_evaluations,
        "search_chain": checkpoint.to_json(),
    });
    if replicas > 1 {
        details["swap_acceptance"] = serde_json::json!(swap_acceptance);
        details["swaps"] = serde_json::Value::Array(swaps);
    }
    details["steps"] = serde_json::Value::Array(steps);
    details["records"] = serde_json::Value::Array(records);
    serde_json::to_string(&details).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The problems of an architecture search are built from the untapered register.
fn check_untapered<T: Scalar>(problem: &QuantumProblem<T>) -> PyResult<()> {
    if problem.taper.is_some() {
        return Err(PyValueError::new_err(
            "architecture search builds its reference from the untapered register and cannot run on a tapered one",
        ));
    }
    Ok(())
}
/// The chain a resume continues, read from the checkpoint text (`f64`, as the file holds it).
fn resume_checkpoint<T: Scalar>(
    resume_json: Option<&str>,
    problem: &QuantumProblem<T>,
    options: &mandacaru_quantum::search::vasqa::SearchOptions,
) -> PyResult<Option<mandacaru_quantum::search::vasqa::SearchCheckpoint>> {
    resume_json
        .map(|raw| {
            let v: serde_json::Value =
                serde_json::from_str(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
            mandacaru_quantum::search::vasqa::SearchCheckpoint::from_json(
                &v,
                problem.pool.len(),
                options.max_length,
            )
            .map_err(error)
        })
        .transpose()
}
/// The learned proposal model of a model file (its numbers are the `f64` that holds a `float32`
/// model's exactly), each rounded once into the precision `T` of the search that draws from it.
fn load_model<T: mandacaru_math::Real>(
    context: &Context,
    proposal_model: Option<&str>,
) -> mandacaru_math::Result<Option<mandacaru_quantum::search::learning::training::Model<T>>> {
    proposal_model
        .map(|s| mandacaru_quantum::search::learning::training::Model::from_json(context, s))
        .transpose()
}
/// The run log of a finished search (a plain or a subspace result: the same fields), with the
/// heavy rows taken out of the result.
macro_rules! search_details {
    ($result:expr, $seed:expr, $replicas:expr) => {
        search_details_json(
            $result.acceptance,
            $result.optimal_cost,
            $result.best_energy,
            &$result.best_energy_indices,
            &$result.best_energy_parameters,
            $result.final_energy,
            &$result.final_indices,
            &$result.final_parameters,
            $result.num_architectures,
            $result.num_screenings,
            &$result.failures,
            $seed,
            $result.num_gradient_evaluations,
            $replicas,
            $result.swap_acceptance,
            std::mem::take(&mut $result.swaps),
            std::mem::take(&mut $result.steps),
            std::mem::take(&mut $result.records),
            &$result.checkpoint,
        )
    };
}
fn search_output<'py, T: Scalar + numpy::Element>(
    py: Python<'py>,
    mut result: mandacaru_quantum::search::vasqa::SearchResult<T>,
    seed: u64,
    replicas: usize,
) -> PyResult<Bound<'py, PyDict>>
where
    Complex<T>: numpy::Element,
{
    let details = search_details!(result, seed, replicas)?;
    let out = solution_dict(py, result.solution)?;
    out.set_item("search_json", details)?;
    Ok(out)
}

impl PyQuantumProblem {
    pub(super) fn search_impl<'py>(
        &self,
        py: Python<'py>,
        max_steps: usize,
        max_length: usize,
        move_weights: [f64; 3],
        temperatures: [f64; 2],
        schedule: &str,
        length_penalty: f64,
        proposal_temperature: f64,
        position_temperature: f64,
        proposal: &str,
        warm_start: bool,
        replace_start: &str,
        screen_insertions: usize,
        record: bool,
        seed: u64,
        optimizer: &str,
        max_iterations: usize,
        max_evaluations: usize,
        tolerance: Option<f64>,
        track_best: bool,
        initial_indices: Option<Vec<usize>>,
        initial_parameters: Option<Vec<f64>>,
        proposal_model: Option<&str>,
        transfer_steps: Option<usize>,
        replicas: usize,
        replica_spacing: f64,
        carry_hessian: bool,
        memoize_warm: bool,
        early_reject: bool,
        strip_zero_operators: bool,
        transfer_annealing: Option<([f64; 2], String)>,
        sparse_kernels: bool,
        screen_hamiltonian_terms: Option<usize>,
        executor: Option<Py<PyAny>>,
        shots: u64,
        resume_json: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = build_search_options(
            max_steps,
            transfer_steps,
            max_length,
            move_weights,
            temperatures,
            schedule,
            length_penalty,
            proposal_temperature,
            position_temperature,
            proposal,
            warm_start,
            replace_start,
            screen_insertions,
            record,
            seed,
            optimizer,
            max_iterations,
            max_evaluations,
            tolerance,
            track_best,
            replicas,
            replica_spacing,
            carry_hessian,
            memoize_warm,
            early_reject,
            strip_zero_operators,
            transfer_annealing,
            sparse_kernels,
            screen_hamiltonian_terms,
        )?;
        if let Some(executor) = executor.as_ref() {
            // The executor says whether the pool gradients are measured by the shift rule of the
            // energy (a fit-leaf Hamiltonian whose commutators pass the observable budget).
            let shifted_pool = match executor.bind(py).getattr("shifted_pool_gradients") {
                Ok(flag) => flag.extract::<bool>()?,
                Err(_) => false,
            };
            // A circuit executor is an outside interface of 64 bits: the run keeps its own
            // precision and the circuit is widened, the readings rounded, at that interface
            // (`quantum::execution`).
            return with_problem!(&self.inner, problem => {
            check_untapered(problem)?;
            let resume_ckpt = resume_checkpoint(resume_json, problem, &options)?;
            let mut execution_error = None;
            let result_or_err = crate::cancel::detach_cancellable_here(py, &problem.context, || {
                let model = load_model(&problem.context, proposal_model)?;
                let init_idx = initial_indices.unwrap_or_default();
                let init_params: Vec<_> = entered(&initial_parameters.unwrap_or_default());
                use mandacaru_quantum::{execution::CircuitExecution, execution::Request};
                let mut invoke = |requests: &[Request]| {
                    call_executor(&problem.context, executor, requests).map_err(|error| {
                        execution_error = Some(error);
                        mandacaru_math::Error::Kernel("circuit execution failed".into())
                    })
                };
                let mut exec = CircuitExecution::new(&mut invoke)
                    .with_shots(shots)
                    .with_shifted_pool_gradients(shifted_pool);
                if let Some(ckpt) = resume_ckpt.as_ref() {
                    problem.resume_search(&options, ckpt, model.as_ref(), Some(&mut exec))
                } else {
                    problem.search_with_execution(
                        &options,
                        &init_idx,
                        &init_params,
                        model.as_ref(),
                        Some(&mut exec),
                    )
                }
            });
            if let Some(err) = execution_error {
                return Err(err);
            }
            search_output(py, result_or_err?, seed, replicas)
            });
        }
        with_problem!(&self.inner, problem => {
            check_untapered(problem)?;
            let resume_ckpt = resume_checkpoint(resume_json, problem, &options)?;
            let init_params: Vec<_> = entered(&initial_parameters.unwrap_or_default());
            let result = self
                .detached(py, || {
                    let model = load_model(&problem.context, proposal_model)?;
                    let init_idx = initial_indices.unwrap_or_default();
                    if let Some(ckpt) = resume_ckpt.as_ref() {
                        problem.resume_search(&options, ckpt, model.as_ref(), None)
                    } else {
                        problem.search_with_model(&options, &init_idx, &init_params, model.as_ref())
                    }
                })
                .map_err(error)?;
            search_output(py, result, seed, replicas)
        })
    }

    pub(super) fn search_subspace_impl<'py>(
        &self,
        py: Python<'py>,
        weights: Vec<f64>,
        max_steps: usize,
        max_length: usize,
        move_weights: [f64; 3],
        temperatures: [f64; 2],
        schedule: &str,
        length_penalty: f64,
        proposal_temperature: f64,
        position_temperature: f64,
        proposal: &str,
        warm_start: bool,
        replace_start: &str,
        screen_insertions: usize,
        record: bool,
        seed: u64,
        optimizer: &str,
        max_iterations: usize,
        max_evaluations: usize,
        tolerance: Option<f64>,
        track_best: bool,
        initial_indices: Option<Vec<usize>>,
        initial_parameters: Option<Vec<f64>>,
        proposal_model: Option<&str>,
        transfer_steps: Option<usize>,
        replicas: usize,
        replica_spacing: f64,
        carry_hessian: bool,
        memoize_warm: bool,
        early_reject: bool,
        strip_zero_operators: bool,
        transfer_annealing: Option<([f64; 2], String)>,
        sparse_kernels: bool,
        screen_hamiltonian_terms: Option<usize>,
        resume_json: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = build_search_options(
            max_steps,
            transfer_steps,
            max_length,
            move_weights,
            temperatures,
            schedule,
            length_penalty,
            proposal_temperature,
            position_temperature,
            proposal,
            warm_start,
            replace_start,
            screen_insertions,
            record,
            seed,
            optimizer,
            max_iterations,
            max_evaluations,
            tolerance,
            track_best,
            replicas,
            replica_spacing,
            carry_hessian,
            memoize_warm,
            early_reject,
            strip_zero_operators,
            transfer_annealing,
            sparse_kernels,
            screen_hamiltonian_terms,
        )?;
        let dimension = self.dimension()?;
        with_problem!(&self.inner, problem => {
            check_untapered(problem)?;
            let resume_ckpt = resume_checkpoint(resume_json, problem, &options)?;
            let initial_parameters: Vec<_> = entered(&initial_parameters.unwrap_or_default());
            let mut result = self
                .detached(py, || {
                    let model = load_model(&problem.context, proposal_model)?;
                    if let Some(ckpt) = resume_ckpt.as_ref() {
                        problem.resume_search_subspace(&options, &weights, ckpt, model.as_ref())
                    } else {
                        problem.search_subspace_with_model(
                            &options,
                            &weights,
                            &initial_indices.unwrap_or_default(),
                            &initial_parameters,
                            model.as_ref(),
                        )
                    }
                })
                .map_err(error)?;
            let details = search_details!(result, seed, replicas)?;
            let out = solution_dict(py, result.solution)?;
            out.set_item("energies_ha", reported(&result.energies))?;
            out.set_item("ensemble_energies_ha", reported(&result.ensemble_energies))?;
            out.set_item(
                "states",
                state_array(py, &[weights.len(), dimension], result.states)?,
            )?;
            out.set_item("weights", weights)?;
            out.set_item("reference_indices", result.reference_indices)?;
            out.set_item("search_json", details)?;
            Ok(out)
        })
    }

    pub(super) fn solve_subspace_impl<'py>(
        &self,
        py: Python<'py>,
        weights: Vec<f64>,
        adapt: bool,
        trotter: bool,
        optimizer: &str,
        max_iterations: usize,
        max_evaluations: usize,
        tolerance: Option<f64>,
        track_best: bool,
        max_growth: usize,
        gradient_tolerance: Option<f64>,
        energy_tolerance: Option<f64>,
        initial_parameters: Option<Vec<f64>>,
        resume: Option<&crate::persistence::PySnapshot>,
        sparse_kernels: bool,
        reuse_evaluations: bool,
        executor: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let method = optimizer::Method::parse(optimizer).map_err(error)?;
        if resume.is_some() && initial_parameters.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "choose initial parameters or a resume checkpoint",
            ));
        }
        // The subspace methods always re-optimize every parameter and grow one operator per
        // step (`quenching=False`, `tetris` and `prune` are refused by the calculator).
        let optimizer = optimizer::Options {
            method,
            max_iterations,
            max_evaluations,
            tolerance,
            seed: 0,
            track_best,
            ..Default::default()
        };
        let dimension = self.dimension()?;
        let out = PyDict::new(py);
        with_problem!(&self.inner, problem => {
            let options = SolveOptions {
                adapt,
                trotter,
                quenching: true,
                tetris: false,
                prune: false,
                checkpoint: None,
                max_growth,
                gradient_tolerance,
                energy_tolerance,
                sparse_kernels,
                reuse_evaluations,
                optimizer,
                hessian: None,
                continuation: false,
                ..Default::default()
            };
            let initial: Option<Vec<_>> = initial_parameters.as_deref().map(entered);
            let mut execution_error = None;
            let shots_and_verifier = match executor.as_ref() {
                Some(exec) => {
                    let shots: u64 = exec.bind(py).getattr("shots")?.extract()?;
                    let verifier = crate::verification::of_executor(py, exec, shots)?;
                    Some((shots, verifier))
                }
                None => None,
            };
            let local = executor.is_none();
            let route = (resume, executor.as_ref(), shots_and_verifier);
            let result = py
                .detach(crate::cancel::pooled_if(&problem.context, local, || match route {
                    (Some(snapshot), None, _) => {
                        snapshot.inner.resume_subspace(problem, &options, &weights)
                    }
                    (Some(_), Some(_), _) => Err(mandacaru_math::Error::Unsupported(
                        "resuming a subspace checkpoint on a circuit executor is not supported"
                            .into(),
                    )),
                    (None, Some(exec), Some((shots, verifier))) => {
                        use mandacaru_quantum::{execution::CircuitExecution, execution::Request};
                        let mut invoke = |requests: &[Request]| {
                            call_executor(&problem.context, exec, requests).map_err(|err| {
                                execution_error = Some(err);
                                mandacaru_math::Error::Kernel("circuit execution failed".into())
                            })
                        };
                        let mut circuit_exec =
                            CircuitExecution::new(&mut invoke).with_shots(shots);
                        if let Some(v) = verifier {
                            circuit_exec = circuit_exec.with_verifier(v);
                        }
                        problem.solve_subspace_with_executor(
                            &options,
                            &weights,
                            initial.as_deref(),
                            None,
                            Some(&mut circuit_exec),
                        )
                    }
                    (None, _, _) => problem.solve_subspace(&options, &weights, initial.as_deref()),
                }))
                .map_err(|err| execution_error.unwrap_or_else(|| error(err)))?;
            out.set_item("energies_ha", reported(&result.energies))?;
            let parameters = reported(&result.parameters);
            out.set_item("parameters", array(py, &[parameters.len()], parameters)?)?;
            out.set_item(
                "states",
                state_array(py, &[weights.len(), dimension], result.states)?,
            )?;
            out.set_item("weights", weights)?;
            out.set_item("reference_ha", result.reference.report())?;
            out.set_item(
                "operators",
                result
                    .indices
                    .iter()
                    .map(|&i| problem.pool[i].label.clone())
                    .collect::<Vec<_>>(),
            )?;
            let operators = result.indices.len();
            out.set_item("indices", result.indices)?;
            out.set_item(
                "hessian",
                match result.hessian {
                    Some(h) => Some(array(py, &[operators, operators], h)?),
                    None => None,
                },
            )?;
            out.set_item("notes", result.notes)?;
            out.set_item("reference_indices", result.reference_indices)?;
            out.set_item("history_ha", reported(&result.history))?;
            out.set_item("optimizer_failures", result.optimizer_failures)?;
            out.set_item("success", result.success)?;
            out.set_item("message", result.message)?;
            out.set_item("final_max_gradient", result.final_gradient.report())?;
            out.set_item("elapsed_seconds", result.elapsed_seconds)?;
        });
        Ok(out)
    }

    pub(super) fn device_hessian_impl<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        parameters: Vec<f64>,
        executor: Py<PyAny>,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_quantum::{execution::CircuitExecution, execution::Request};
        let mut execution_error = None;
        let mut options = mandacaru_quantum::lagrangian::Options::default();
        if let Some(floor) = gradient_floor {
            options.floor = floor;
        }
        // The executor's shots per basis (0 for an exact device): read, never assumed, so an
        // executor without them refuses instead of measuring an exact-device Hessian.
        let shots: u64 = executor.bind(py).getattr("shots")?.extract()?;
        let verifier = crate::verification::of_executor(py, &executor, shots)?;
        let out = PyDict::new(py);
        with_problem!(&self.inner, problem => {
            let (measured, solved) = py
                .detach(|| {
                    let parameters: Vec<_> = entered(&parameters);
                    let mut invoke = |requests: &[Request]| {
                        call_executor(&problem.context, &executor, requests).map_err(|error| {
                            execution_error = Some(error);
                            mandacaru_math::Error::Kernel("circuit execution failed".into())
                        })
                    };
                    let mut execution = CircuitExecution::new(&mut invoke).with_shots(shots);
                    if let Some(verifier) = verifier {
                        execution = execution.with_verifier(verifier);
                    }
                    let measured =
                        execution.gradient_and_hessian(problem, &indices, &parameters)?;
                    let solved = mandacaru_quantum::lagrangian::measured_z(
                        &measured.gradient,
                        &measured.hessian,
                        &measured.energies,
                        &options,
                    )?;
                    Ok((measured, solved))
                })
                .map_err(|e| execution_error.take().unwrap_or_else(|| error(e)))?;
            set_device_hessian(py, &out, measured, solved)?;
        });
        Ok(out)
    }

    pub(super) fn solve_impl<'py>(
        &self,
        py: Python<'py>,
        adapt: bool,
        trotter: bool,
        quenching: bool,
        tetris: bool,
        prune: bool,
        max_growth: usize,
        gradient_tolerance: Option<f64>,
        energy_tolerance: Option<f64>,
        max_iterations: usize,
        max_evaluations: usize,
        tolerance: Option<f64>,
        track_best: bool,
        initial_parameters: Option<Vec<f64>>,
        initial_indices: Option<Vec<usize>>,
        initial_hessian: Option<&Bound<'_, PyAny>>,
        optimizer: &str,
        resume: Option<&crate::persistence::PySnapshot>,
        callback: Option<Py<PyAny>>,
        executor: Option<Py<PyAny>>,
        checkpoint_path: Option<String>,
        checkpoint_every: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let method = optimizer::Method::parse(optimizer).map_err(error)?;
        if checkpoint_path.is_some() != (checkpoint_every > 0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a mid-run checkpoint needs both a path and a positive cadence",
            ));
        }
        let ground = GroundSolve {
            adapt,
            trotter,
            quenching,
            tetris,
            prune,
            max_growth,
            gradient_tolerance,
            energy_tolerance,
            optimizer: method,
            max_iterations,
            max_evaluations,
            tolerance,
            track_best,
        };
        let initial_hessian = crate::arrays::hessian_in(initial_hessian)?;
        if resume.is_some() && (initial_parameters.is_some() || initial_indices.is_some()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "choose initial parameters or a resume checkpoint",
            ));
        }
        if executor.is_some() && initial_indices.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "transferred sequences currently require local native execution",
            ));
        }
        // On a group of ranks the state is split into slices: every rank runs the loop on the
        // numbers all ranks hold alike and meets the others inside each evaluation. What the
        // slices do not run is refused here, by name, before any message.
        if crate::group::size() > 1
            && (executor.is_some()
                || resume.is_some()
                || callback.is_some()
                || initial_parameters.is_some()
                || initial_indices.is_some())
        {
            return Err(error(mandacaru_math::Error::Unsupported(
                "a state split across ranks starts from the reference determinant and is \
                 solved without a circuit executor, a resume, a growth callback or carried \
                 parameters"
                    .into(),
            )));
        }
        if executor.is_none() {
            let local = Local {
                ground,
                initial_hessian,
                checkpoint: checkpoint_path.map(|path| (path, checkpoint_every)),
                resume,
                callback,
                initial_parameters,
                initial_indices,
            };
            return with_problem!(&self.inner, problem => solve_local(py, problem, local));
        }
        // The circuit device is an outside interface of 64 bits: the run keeps its precision,
        // and the circuit is widened and the readings rounded at that interface.
        with_problem!(&self.inner, problem => {
        let checkpoint = checkpoint_path
            .map(|path| {
                mandacaru_core::persistence::checkpointing(
                    path,
                    checkpoint_every,
                    if adapt { "adapt-vqe" } else { "vqe" },
                )
            })
            .transpose()
            .map_err(error)?;
        let options = ground.options(initial_hessian, checkpoint);
        let initial_parameters: Option<Vec<_>> = initial_parameters.as_deref().map(entered);
        let mut callback_error = None;
        let mut execution_error = None;
        let mut energy_errors: Option<(Option<f64>, Vec<Option<f64>>)> = None;
        let mut energy_error_reason: Option<String> = None;
        // Shots per basis of the executor's device (0 for an exact one), for the energy errors.
        // Only an executor without the attribute is exact; any other failure to read it is raised.
        let shots: u64 = match executor.as_ref() {
            Some(executor) => match executor.bind(py).getattr("shots") {
                Ok(shots) => shots.extract()?,
                Err(missing)
                    if missing.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) =>
                {
                    0
                }
                Err(other) => return Err(other),
            },
            None => 0,
        };
        // The reader of the executor's counts, when the run post-selects on the symmetries.
        let verifier = match executor.as_ref() {
            Some(executor) => crate::verification::of_executor(py, executor, shots)?,
            None => None,
        };
        // Whether the executor measures the pool gradients by the shift rule of the energy (a
        // fit-leaf Hamiltonian whose commutators pass the observable budget).
        let shifted_pool = match executor.as_ref() {
            Some(executor) => match executor.bind(py).getattr("shifted_pool_gradients") {
                Ok(flag) => flag.extract::<bool>()?,
                Err(_) => false,
            },
            None => false,
        };
        let mut verification: Option<String> = None;
        if executor.is_some() && (resume.is_some() || (!adapt && !trotter)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "circuit execution requires a product ansatz and a fresh solve",
            ));
        }
        let result = py
            .detach(|| {
                let mut observer = observing(problem, |indices: &[usize], parameters, energy| {
                    Python::attach(|py| {
                        let invoke = || -> PyResult<()> {
                            let info = PyDict::new(py);
                            info.set_item("indices", indices.to_vec())?;
                            info.set_item(
                                "parameters",
                                parameters.iter().map(|v| v.report()).collect::<Vec<f64>>(),
                            )?;
                            info.set_item("energy_ha", energy.report())?;
                            info.set_item("num_operators", indices.len())?;
                            if let Some(callback) = callback.as_ref() {
                                callback.bind(py).call1((info,))?;
                            }
                            Ok(())
                        };
                        invoke().map_err(|error| {
                            callback_error = Some(error);
                            mandacaru_math::Error::Kernel("growth observer failed".into())
                        })
                    })
                });
                let executor = executor.as_ref().ok_or_else(|| {
                    mandacaru_math::Error::Invalid("a circuit executor is required".into())
                })?;
                use mandacaru_quantum::{execution::CircuitExecution, execution::Request};
                let mut invoke = |requests: &[Request]| {
                    call_executor(&problem.context, executor, requests).map_err(|error| {
                        execution_error = Some(error);
                        mandacaru_math::Error::Kernel("circuit execution failed".into())
                    })
                };
                let mut execution = CircuitExecution::new(&mut invoke)
                    .with_shots(shots)
                    .with_shifted_pool_gradients(shifted_pool);
                if let Some(verifier) = &verifier {
                    execution = execution.with_verifier(verifier.clone());
                }
                let solved = problem.solve_executed(
                    &options,
                    initial_parameters.as_deref(),
                    if callback.is_some() {
                        Some(&mut observer)
                    } else {
                        None
                    },
                    &mut execution,
                );
                if let Ok(result) = &solved {
                    if let Some(verifier) = &verifier {
                        verification = Some(verifier.report()?.text());
                    }
                    energy_error_reason = execution.energy_error_reason().map(str::to_owned);
                    energy_errors = Some((
                        execution.energy_error(result.energy),
                        result
                            .iterations
                            .iter()
                            .map(|it| execution.energy_error(it.energy))
                            .collect::<Vec<_>>(),
                    ));
                }
                solved
            })
            .map_err(|e| {
                callback_error
                    .or(execution_error)
                    .unwrap_or_else(|| error(e))
            })?;
        let out = solution_dict(py, result)?;
        // A sampled run's standard errors (Hartree): of the final energy and of each iteration's.
        if let Some((energy, iterations)) = energy_errors {
            out.set_item("energy_error_ha", energy)?;
            out.set_item("iteration_energy_errors_ha", iterations)?;
            out.set_item("energy_error_reason", energy_error_reason)?;
        }
        if let Some(text) = verification {
            out.set_item("symmetry_verification", text)?;
        }
        Ok(out)
        })
    }
}

/// A growth observer typed to the precision of `problem` (its parameters and energy are the run's
/// `T`, widened exactly where the callback reports them).
fn observing<T: Scalar, R, F: FnMut(&[usize], &[T], T) -> R>(
    _problem: &QuantumProblem<T>,
    observer: F,
) -> F {
    observer
}

/// What a solve on the state vector (no circuit executor) is asked for, in the user's f64
/// numbers: each enters the run of the problem's precision once.
pub(super) struct Local<'a> {
    ground: GroundSolve,
    initial_hessian: Option<Vec<f64>>,
    checkpoint: Option<(String, usize)>,
    resume: Option<&'a crate::persistence::PySnapshot>,
    callback: Option<Py<PyAny>>,
    initial_parameters: Option<Vec<f64>>,
    initial_indices: Option<Vec<usize>>,
}

/// The solve of `problem` at its own precision: the shared slices of a group of ranks, a resume,
/// a growth observer or a plain sequence.
pub(super) fn solve_local<'py, T: Scalar + numpy::Element>(
    py: Python<'py>,
    problem: &QuantumProblem<T>,
    local: Local<'_>,
) -> PyResult<Bound<'py, PyDict>>
where
    Complex<T>: numpy::Element,
{
    let Local {
        ground,
        initial_hessian,
        checkpoint,
        resume,
        callback,
        initial_parameters,
        initial_indices,
    } = local;
    let checkpoint = checkpoint
        .map(|(path, every)| {
            mandacaru_core::persistence::checkpointing::<T>(
                path,
                every,
                if ground.adapt { "adapt-vqe" } else { "vqe" },
            )
        })
        .transpose()
        .map_err(error)?;
    let options = ground.options::<T>(initial_hessian, checkpoint);
    let initial_parameters: Option<Vec<T>> = initial_parameters.as_deref().map(entered);
    if crate::group::size() > 1 {
        let solved = py
            .detach(|| {
                crate::group::with_ranks(|ranks| {
                    mandacaru_quantum::shared::SharedProblem::new(problem, ranks)?.solve(&options)
                })
            })
            .map_err(error)?;
        return super::helpers::shared_solution_dict(py, solved);
    }
    let mut callback_error = None;
    let local = callback.is_none();
    let result = py
        .detach(crate::cancel::pooled_if(&problem.context, local, || {
            let mut observer = |indices: &[usize], parameters: &[T], energy: T| {
                Python::attach(|py| {
                    let invoke = || -> PyResult<()> {
                        let info = PyDict::new(py);
                        info.set_item("indices", indices.to_vec())?;
                        info.set_item("parameters", reported(parameters))?;
                        info.set_item("energy_ha", energy.report())?;
                        info.set_item("num_operators", indices.len())?;
                        if let Some(callback) = callback.as_ref() {
                            callback.bind(py).call1((info,))?;
                        }
                        Ok(())
                    };
                    invoke().map_err(|error| {
                        callback_error = Some(error);
                        mandacaru_math::Error::Kernel("growth observer failed".into())
                    })
                })
            };
            if callback.is_some() {
                return if let Some(resume) = resume {
                    resume
                        .inner
                        .resume_observed(problem, &options, Some(&mut observer))
                } else {
                    problem.solve_observed(
                        &options,
                        initial_parameters.as_deref(),
                        initial_indices.as_deref(),
                        &mut observer,
                    )
                };
            }
            if let Some(resume) = resume {
                resume.inner.resume(problem, &options)
            } else {
                problem.solve_sequence(
                    &options,
                    initial_parameters.as_deref(),
                    initial_indices.as_deref(),
                )
            }
        }))
        .map_err(|e| callback_error.unwrap_or_else(|| error(e)))?;
    super::helpers::solution_dict(py, result)
}

/// The measured Hessian and its Z vector as the dictionary `device_hessian` returns: the arrays
/// in the run's scalar, the single numbers as Python floats.
fn set_device_hessian<T: Scalar + numpy::Element>(
    py: Python<'_>,
    out: &Bound<'_, PyDict>,
    measured: mandacaru_quantum::execution::DeviceHessian<T>,
    solved: mandacaru_quantum::lagrangian::MeasuredZ<T>,
) -> PyResult<()> {
    let n = measured.gradient.len();
    out.set_item("energy", measured.energy.report())?;
    out.set_item("gradient", array(py, &[n], measured.gradient.clone())?)?;
    out.set_item(
        "hessian",
        array(
            py,
            &[n, n],
            measured.hessian.transpose().iter().copied().collect(),
        )?,
    )?;
    out.set_item("rotations", measured.rotations)?;
    out.set_item("energy_evaluations", measured.energy_evaluations)?;
    out.set_item("circuits", measured.circuits)?;
    out.set_item(
        "hessian_error_unavailable",
        measured.error_unavailable.clone(),
    )?;
    out.set_item("gradient_norm", solved.gradient_norm.report())?;
    match solved.solution {
        None => out.set_item("z", py.None())?,
        Some(solution) => {
            out.set_item("z", array(py, &[n], solution.x.clone())?)?;
            out.set_item("z_vector_norm", solved.z_norm.report())?;
            out.set_item("hessian_cutoff", solution.cutoff.report())?;
            out.set_item("hessian_lowest_curvature", solution.eigenvalues[0].report())?;
            out.set_item(
                "hessian_highest_curvature",
                solution.eigenvalues[n - 1].report(),
            )?;
            out.set_item("z_vector_dropped", solution.dropped)?;
            out.set_item(
                "z_vector_dropped_gradient_norm",
                solution.dropped_rhs.report(),
            )?;
            out.set_item(
                "hessian_lowest_curvature_error",
                solved.lowest_curvature_error.map(|v| v.report()),
            )?;
            out.set_item(
                "hessian_curvature_significance",
                solved.curvature_significance.map(|v| v.report()),
            )?;
            match &solved.z_covariance {
                None => out.set_item("z_covariance", py.None())?,
                Some(cov) => out.set_item(
                    "z_covariance",
                    array(py, &[n, n], cov.transpose().iter().copied().collect())?,
                )?,
            }
        }
    }
    Ok(())
}
