use super::*;

#[allow(clippy::too_many_arguments)]
fn build_search_options(
    max_steps: usize,
    transfer_steps: Option<usize>,
    max_length: usize,
    move_weights: [f64; 3],
    temperatures: [f64; 2],
    length_penalty: f64,
    proposal_temperature: f64,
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
    seeded_temperatures: Option<[f64; 2]>,
    sparse_kernels: bool,
    screen_hamiltonian_terms: Option<usize>,
) -> PyResult<mandacaru_quantum::search::vasqa::SearchOptions> {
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
        length_penalty,
        proposal_temperature,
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
        seeded_temperatures,
        screen_hamiltonian_terms,
        record_curvatures: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn search_details_json(
    acceptance: [(usize, usize); 3],
    optimal_cost: f64,
    best_energy: f64,
    best_energy_indices: &[usize],
    best_energy_parameters: &[f64],
    final_energy: f64,
    final_indices: &[usize],
    final_parameters: &[f64],
    num_architectures: usize,
    num_screenings: usize,
    failures: &[(usize, String)],
    seed: u64,
    num_importance_evaluations: usize,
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
        "optimal_cost_ha": optimal_cost,
        "best_energy_ha": best_energy,
        "best_energy_indices": best_energy_indices,
        "best_energy_parameters": best_energy_parameters,
        "final_energy_ha": final_energy,
        "final_indices": final_indices,
        "final_parameters": final_parameters,
        "num_architectures": num_architectures,
        "num_screenings": num_screenings,
        "optimizer_failures": failures,
        "seed": seed,
        "completed": true,
        "num_importance_evaluations": num_importance_evaluations,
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

impl PyQuantumProblem {
    pub(super) fn search_impl<'py>(
        &self,
        py: Python<'py>,
        max_steps: usize,
        max_length: usize,
        move_weights: [f64; 3],
        temperatures: [f64; 2],
        length_penalty: f64,
        proposal_temperature: f64,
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
        seeded_temperatures: Option<[f64; 2]>,
        sparse_kernels: bool,
        screen_hamiltonian_terms: Option<usize>,
        executor: Option<Py<PyAny>>,
        shots: u64,
        resume_json: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.inner.taper.is_some() {
            return Err(PyValueError::new_err(
                "architecture search builds its reference from the untapered register and cannot run on a tapered one",
            ));
        }
        let options = build_search_options(
            max_steps,
            transfer_steps,
            max_length,
            move_weights,
            temperatures,
            length_penalty,
            proposal_temperature,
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
            seeded_temperatures,
            sparse_kernels,
            screen_hamiltonian_terms,
        )?;
        let resume_ckpt = resume_json
            .map(|raw| {
                let v: serde_json::Value =
                    serde_json::from_str(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
                mandacaru_quantum::search::vasqa::SearchCheckpoint::from_json(
                    &v,
                    self.inner.pool.len(),
                    options.max_length,
                )
                .map_err(error)
            })
            .transpose()?;
        let mut execution_error = None;
        let result_or_err = py.detach(|| {
            let model = proposal_model
                .map(|s| {
                    mandacaru_quantum::search::learning::training::Model::from_json(
                        &self.inner.context,
                        s,
                    )
                })
                .transpose()?;
            let init_idx = initial_indices.unwrap_or_default();
            let init_params = initial_parameters.unwrap_or_default();
            if let Some(executor) = executor.as_ref() {
                use mandacaru_quantum::{execution::CircuitExecution, execution::Request};
                let mut invoke = |requests: &[Request]| {
                    call_executor(&self.inner.context, executor, requests).map_err(|error| {
                        execution_error = Some(error);
                        mandacaru_math::Error::Kernel("circuit execution failed".into())
                    })
                };
                let mut exec = CircuitExecution::new(&mut invoke).with_shots(shots);
                if let Some(ckpt) = resume_ckpt.as_ref() {
                    self.inner
                        .resume_search(&options, ckpt, model.as_ref(), Some(&mut exec))
                } else {
                    self.inner.search_with_execution(
                        &options,
                        &init_idx,
                        &init_params,
                        model.as_ref(),
                        Some(&mut exec),
                    )
                }
            } else if let Some(ckpt) = resume_ckpt.as_ref() {
                self.inner
                    .resume_search(&options, ckpt, model.as_ref(), None)
            } else {
                self.inner
                    .search_with_model(&options, &init_idx, &init_params, model.as_ref())
            }
        });
        if let Some(err) = execution_error {
            return Err(err);
        }
        let mut result = result_or_err.map_err(error)?;
        let details = search_details_json(
            result.acceptance,
            result.optimal_cost,
            result.best_energy,
            &result.best_energy_indices,
            &result.best_energy_parameters,
            result.final_energy,
            &result.final_indices,
            &result.final_parameters,
            result.num_architectures,
            result.num_screenings,
            &result.failures,
            seed,
            result.num_importance_evaluations,
            result.num_gradient_evaluations,
            replicas,
            result.swap_acceptance,
            std::mem::take(&mut result.swaps),
            std::mem::take(&mut result.steps),
            std::mem::take(&mut result.records),
            &result.checkpoint,
        )?;
        let out = solution_dict(py, result.solution)?;
        out.set_item("search_json", details)?;
        Ok(out)
    }

    pub(super) fn search_subspace_impl<'py>(
        &self,
        py: Python<'py>,
        weights: Vec<f64>,
        max_steps: usize,
        max_length: usize,
        move_weights: [f64; 3],
        temperatures: [f64; 2],
        length_penalty: f64,
        proposal_temperature: f64,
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
        seeded_temperatures: Option<[f64; 2]>,
        sparse_kernels: bool,
        screen_hamiltonian_terms: Option<usize>,
        resume_json: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.inner.taper.is_some() {
            return Err(PyValueError::new_err(
                "architecture search builds its reference from the untapered register and cannot run on a tapered one",
            ));
        }
        let options = build_search_options(
            max_steps,
            transfer_steps,
            max_length,
            move_weights,
            temperatures,
            length_penalty,
            proposal_temperature,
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
            seeded_temperatures,
            sparse_kernels,
            screen_hamiltonian_terms,
        )?;
        let resume_ckpt = resume_json
            .map(|raw| {
                let v: serde_json::Value =
                    serde_json::from_str(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
                mandacaru_quantum::search::vasqa::SearchCheckpoint::from_json(
                    &v,
                    self.inner.pool.len(),
                    options.max_length,
                )
                .map_err(error)
            })
            .transpose()?;
        let dimension = self.dimension()?;
        let mut result = py
            .detach(|| {
                let model = proposal_model
                    .map(|s| {
                        mandacaru_quantum::search::learning::training::Model::from_json(
                            &self.inner.context,
                            s,
                        )
                    })
                    .transpose()?;
                if let Some(ckpt) = resume_ckpt.as_ref() {
                    self.inner
                        .resume_search_subspace(&options, &weights, ckpt, model.as_ref())
                } else {
                    self.inner.search_subspace_with_model(
                        &options,
                        &weights,
                        &initial_indices.unwrap_or_default(),
                        &initial_parameters.unwrap_or_default(),
                        model.as_ref(),
                    )
                }
            })
            .map_err(error)?;
        let details = search_details_json(
            result.acceptance,
            result.optimal_cost,
            result.best_energy,
            &result.best_energy_indices,
            &result.best_energy_parameters,
            result.final_energy,
            &result.final_indices,
            &result.final_parameters,
            result.num_architectures,
            result.num_screenings,
            &result.failures,
            seed,
            result.num_importance_evaluations,
            result.num_gradient_evaluations,
            replicas,
            result.swap_acceptance,
            std::mem::take(&mut result.swaps),
            std::mem::take(&mut result.steps),
            std::mem::take(&mut result.records),
            &result.checkpoint,
        )?;
        let out = solution_dict(py, result.solution)?;
        out.set_item("energies_ha", result.energies)?;
        out.set_item("ensemble_energies_ha", result.ensemble_energies)?;
        out.set_item(
            "states",
            state_array(py, &[weights.len(), dimension], result.states)?,
        )?;
        out.set_item("weights", weights)?;
        out.set_item("reference_indices", result.reference_indices)?;
        out.set_item("search_json", details)?;
        Ok(out)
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
    ) -> PyResult<Bound<'py, PyDict>> {
        let method = optimizer::Method::parse(optimizer).map_err(error)?;
        if resume.is_some() && initial_parameters.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "choose initial parameters or a resume checkpoint",
            ));
        }
        // The subspace methods always re-optimize every parameter and grow one operator per
        // step (`quenching=False`, `tetris` and `prune` are refused by the calculator).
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
            optimizer: optimizer::Options {
                method,
                max_iterations,
                max_evaluations,
                tolerance,
                seed: 0,
                track_best,
                ..Default::default()
            },
            hessian: None,
            continuation: false,
            ..Default::default()
        };
        let dimension = self.dimension()?;
        let result = py
            .detach(|| match resume {
                Some(snapshot) => snapshot
                    .inner
                    .resume_subspace(&self.inner, &options, &weights),
                None => {
                    self.inner
                        .solve_subspace(&options, &weights, initial_parameters.as_deref())
                }
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energies_ha", result.energies)?;
        out.set_item(
            "parameters",
            array(py, &[result.parameters.len()], result.parameters)?,
        )?;
        out.set_item(
            "states",
            state_array(py, &[weights.len(), dimension], result.states)?,
        )?;
        out.set_item("weights", weights)?;
        out.set_item("reference_ha", result.reference)?;
        out.set_item(
            "operators",
            result
                .indices
                .iter()
                .map(|&i| self.inner.pool[i].label.clone())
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
        out.set_item("history_ha", result.history)?;
        out.set_item("optimizer_failures", result.optimizer_failures)?;
        out.set_item("success", result.success)?;
        out.set_item("message", result.message)?;
        out.set_item("final_max_gradient", result.final_gradient)?;
        out.set_item("elapsed_seconds", result.elapsed_seconds)?;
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
        let (measured, solved) = py
            .detach(|| {
                let mut invoke = |requests: &[Request]| {
                    call_executor(&self.inner.context, &executor, requests).map_err(|error| {
                        execution_error = Some(error);
                        mandacaru_math::Error::Kernel("circuit execution failed".into())
                    })
                };
                let mut execution = CircuitExecution::new(&mut invoke).with_shots(shots);
                let measured =
                    execution.gradient_and_hessian(&self.inner, &indices, &parameters)?;
                let solved = mandacaru_quantum::lagrangian::measured_z(
                    &measured.gradient,
                    &measured.hessian,
                    &measured.energies,
                    &options,
                )?;
                Ok((measured, solved))
            })
            .map_err(|e| execution_error.take().unwrap_or_else(|| error(e)))?;
        let out = PyDict::new(py);
        let n = measured.gradient.len();
        out.set_item("energy", measured.energy)?;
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
        out.set_item("gradient_norm", solved.gradient_norm)?;
        match solved.solution {
            None => out.set_item("z", py.None())?,
            Some(solution) => {
                out.set_item("z", array(py, &[n], solution.x.clone())?)?;
                out.set_item("z_vector_norm", solved.z_norm)?;
                out.set_item("hessian_cutoff", solution.cutoff)?;
                out.set_item("hessian_lowest_curvature", solution.eigenvalues[0])?;
                out.set_item("hessian_highest_curvature", solution.eigenvalues[n - 1])?;
                out.set_item("z_vector_dropped", solution.dropped)?;
                out.set_item("z_vector_dropped_gradient_norm", solution.dropped_rhs)?;
                out.set_item(
                    "hessian_lowest_curvature_error",
                    solved.lowest_curvature_error,
                )?;
                out.set_item(
                    "hessian_curvature_significance",
                    solved.curvature_significance,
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
        initial_hessian: Option<PyReadonlyArray2<'_, f64>>,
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
        let options = GroundSolve {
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
        }
        .options(
            initial_hessian.map(|h| h.as_array().iter().copied().collect()),
            checkpoint,
        );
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
        let mut callback_error = None;
        let mut execution_error = None;
        let mut energy_errors: Option<(Option<f64>, Vec<Option<f64>>)> = None;
        let mut energy_error_reason: Option<String> = None;
        // Shots per basis of the executor's device (0 for an exact one), for the energy errors.
        let shots: u64 = match executor.as_ref() {
            Some(executor) => executor
                .bind(py)
                .getattr("shots")
                .and_then(|s| s.extract())
                .unwrap_or(0),
            None => 0,
        };
        if executor.is_some() && (resume.is_some() || (!adapt && !trotter)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "circuit execution requires a product ansatz and a fresh solve",
            ));
        }
        let result = py
            .detach(|| {
                let mut observer = |indices: &[usize], parameters: &[f64], energy: f64| {
                    Python::attach(|py| {
                        let invoke = || -> PyResult<()> {
                            let info = PyDict::new(py);
                            info.set_item("indices", indices.to_vec())?;
                            info.set_item("parameters", parameters.to_vec())?;
                            info.set_item("energy_ha", energy)?;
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
                if let Some(executor) = executor.as_ref() {
                    use mandacaru_quantum::{execution::CircuitExecution, execution::Request};
                    let mut invoke = |requests: &[Request]| {
                        call_executor(&self.inner.context, executor, requests).map_err(|error| {
                            execution_error = Some(error);
                            mandacaru_math::Error::Kernel("circuit execution failed".into())
                        })
                    };
                    let mut execution = CircuitExecution::new(&mut invoke).with_shots(shots);
                    let solved = self.inner.solve_executed(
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
                    return solved;
                }
                if callback.is_some() {
                    return if let Some(resume) = resume {
                        resume
                            .inner
                            .resume_observed(&self.inner, &options, Some(&mut observer))
                    } else {
                        self.inner.solve_observed(
                            &options,
                            initial_parameters.as_deref(),
                            initial_indices.as_deref(),
                            &mut observer,
                        )
                    };
                }
                if let Some(resume) = resume {
                    resume.inner.resume(&self.inner, &options)
                } else {
                    self.inner.solve_sequence(
                        &options,
                        initial_parameters.as_deref(),
                        initial_indices.as_deref(),
                    )
                }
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
        Ok(out)
    }
}
