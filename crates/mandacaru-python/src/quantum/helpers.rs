use super::*;

pub(super) fn solution_dict<'py, T: Scalar + numpy::Element>(
    py: Python<'py>,
    result: mandacaru_quantum::SolveResult<T>,
) -> PyResult<Bound<'py, PyDict>>
where
    Complex<T>: numpy::Element,
{
    let out = PyDict::new(py);
    out.set_item("energy_ha", result.energy.report())?;
    out.set_item("reference_ha", result.reference.report())?;
    let parameters = reported(&result.parameters);
    out.set_item("parameters", array(py, &[parameters.len()], parameters)?)?;
    // A register-free (shot-based) result carries no state vector, so the key is absent.
    let length = result.state.len();
    if length > 0 {
        out.set_item("state", state_array(py, &[length], result.state)?)?;
    }
    out.set_item("success", result.success)?;
    out.set_item("message", result.message)?;
    out.set_item("budget_stopped", result.budget_stopped)?;
    out.set_item("pruned", result.pruned.clone())?;
    out.set_item("operators", result.labels)?;
    let operators = result.indices.len();
    out.set_item("indices", result.indices)?;
    // The final ansatz's Hessian approximation, `(n, n)`, for the next growth, resume or handover.
    out.set_item(
        "hessian",
        match result.hessian {
            Some(h) => Some(array(py, &[operators, operators], h)?),
            None => None,
        },
    )?;
    out.set_item("notes", result.notes)?;
    out.set_item("history_ha", reported(&result.history))?;
    out.set_item("optimizer_steps", result.optimizer_steps)?;
    out.set_item("final_max_gradient", result.final_gradient.report())?;
    out.set_item("elapsed_seconds", result.elapsed_seconds)?;
    if let Some(seed) = result.seed {
        let details = PyDict::new(py);
        details.set_item("kept", seed.kept)?;
        details.set_item("energy_ha", seed.energy.report())?;
        details.set_item("success", seed.success)?;
        details.set_item("message", seed.message)?;
        details.set_item("num_evaluations", seed.evaluations)?;
        details.set_item("optimizer_steps", seed.steps)?;
        details.set_item("warm_hessian", seed.warm)?;
        out.set_item("seed_relaxation", details)?;
    }
    let iterations: Vec<_> = result
        .iterations
        .into_iter()
        .map(|it| {
            (
                it.pool_index,
                it.energy.report(),
                it.max_gradient.report(),
                it.optimizer_steps,
                it.num_evaluations,
                it.success,
                it.message,
                it.num_parameters,
            )
        })
        .collect();
    out.set_item("iterations", iterations)?;
    Ok(out)
}

/// The result of a solve on the slices of a group, in the shape of [`solution_dict`] of a
/// register-free run: every number the ranks hold alike, and no state (a rank holds a slice of
/// it, and no rank can read the rest).
pub(super) fn shared_solution_dict<'py, T: Scalar>(
    py: Python<'py>,
    result: mandacaru_quantum::shared::SharedSolve<T>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("energy_ha", result.energy.report())?;
    out.set_item("reference_ha", result.reference.report())?;
    let parameters = reported(&result.parameters);
    out.set_item("parameters", array(py, &[parameters.len()], parameters)?)?;
    out.set_item("success", result.success)?;
    out.set_item("message", result.message)?;
    out.set_item("budget_stopped", false)?;
    out.set_item("pruned", Vec::<usize>::new())?;
    out.set_item("operators", result.labels)?;
    out.set_item("indices", result.indices)?;
    out.set_item("hessian", py.None())?;
    out.set_item("notes", Vec::<String>::new())?;
    out.set_item("history_ha", reported(&result.history))?;
    out.set_item("optimizer_steps", result.optimizer_steps)?;
    out.set_item("final_max_gradient", result.final_gradient.report())?;
    out.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let iterations: Vec<_> = result
        .iterations
        .into_iter()
        .map(|it| {
            (
                it.pool_index,
                it.energy.report(),
                it.max_gradient.report(),
                it.optimizer_steps,
                it.num_evaluations,
                it.success,
                it.message,
                it.num_parameters,
            )
        })
        .collect();
    out.set_item("iterations", iterations)?;
    Ok(out)
}

pub fn operator(
    context: &Context,
    n: usize,
    terms: Vec<(String, f64, f64)>,
) -> PyResult<PyOperator> {
    let terms: Vec<_> = terms
        .into_iter()
        .map(|(s, re, im)| (s, C64::new(re, im)))
        .collect();
    Ok(PyOperator {
        context: context.clone(),
        inner: Operator::new(context, n, &terms).map_err(error)?,
    })
}
pub type FermionTerms = Vec<(Vec<(usize, bool)>, f64, f64)>;
/// A fermionic operator mapped to qubits. `particles` fixes the spin-blocked sector (required by
/// `parity_reduced`); without it any mode count is taken and the reduced mapping is refused.
pub fn fermion(
    context: &Context,
    modes: usize,
    particles: Option<[usize; 2]>,
    mapping: &str,
    terms: FermionTerms,
) -> PyResult<PyOperator> {
    let encoding = match particles {
        Some(particles) => Encoding::new(mapping, modes, particles),
        None => Encoding::plain(mapping, modes),
    }
    .map_err(error)?;
    let terms: Vec<_> = terms
        .into_iter()
        .map(|(ladders, re, im)| (ladders, C64::new(re, im)))
        .collect();
    Ok(PyOperator {
        context: context.clone(),
        inner: encoding.map_fermion(context, &terms).map_err(error)?,
    })
}
/// A real or complex array as complex values, with its shape; the reservation keeps the copy
/// charged to the budget.
fn complex_values(
    context: &Context,
    values: &Bound<'_, PyAny>,
) -> PyResult<(Vec<usize>, Vec<C64>, Reservation)> {
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'_, C64>>() {
        let (data, reservation) = copy(context, &array)?;
        return Ok((array.shape().to_vec(), data, reservation));
    }
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let (data, reservation) = copy(context, &array)?;
        let data = data.into_iter().map(|v| C64::new(v, 0.)).collect();
        return Ok((array.shape().to_vec(), data, reservation));
    }
    Err(PyTypeError::new_err(
        "integrals must be float64 or complex128 arrays",
    ))
}
fn fermion_term_list(terms: Vec<mandacaru_quantum::fermion_terms::FermionTerm>) -> FermionTerms {
    terms
        .into_iter()
        .map(|(ladders, c)| (ladders, c.re, c.im))
        .collect()
}
/// The terms of `H = sum h_pq a+_p a_q + 1/2 sum <pq|rs> a+_p a+_q a_s a_r` from spin-orbital
/// integrals, entries at or below `tol` skipped.
pub fn fermion_integral_terms(
    py: Python<'_>,
    context: &Context,
    one: &Bound<'_, PyAny>,
    two: Option<&Bound<'_, PyAny>>,
    tol: f64,
) -> PyResult<FermionTerms> {
    let (shape, one, _one) = complex_values(context, one)?;
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err(format!(
            "one-body integrals must be square, got {shape:?}"
        )));
    }
    let n = shape[0];
    let two = two.map(|g| complex_values(context, g)).transpose()?;
    if let Some((shape, _, _)) = &two {
        if shape != &[n; 4] {
            return Err(PyValueError::new_err(format!(
                "two-body integrals must be ({n}, {n}, {n}, {n}), got {shape:?}"
            )));
        }
    }
    let terms = py
        .detach(|| {
            mandacaru_quantum::fermion_terms::from_spin_orbital(
                context,
                n,
                &one,
                two.as_ref().map(|(_, g, _)| g.as_slice()),
                tol,
            )
        })
        .map_err(error)?;
    Ok(fermion_term_list(terms))
}
/// The terms of spatial integrals over `M` orbitals in the spin-orbital order `P = p + sigma M`,
/// the `(2M)^4` tensor never formed; `(2, M, M)` and `(2, 2, M, M, M, M)` are spin-resolved.
pub fn fermion_spatial_terms(
    py: Python<'_>,
    context: &Context,
    one: &Bound<'_, PyAny>,
    two: Option<&Bound<'_, PyAny>>,
    spin: Option<&Bound<'_, PyAny>>,
    tol: f64,
) -> PyResult<(usize, FermionTerms)> {
    let (shape, one, _one) = complex_values(context, one)?;
    let resolved = shape.len() == 3;
    if resolved && shape[0] != 2 {
        return Err(PyValueError::new_err(format!(
            "spin-resolved one-body integrals are (2, M, M), got {shape:?}"
        )));
    }
    if !(shape.len() == 2 || resolved) || shape[shape.len() - 1] != shape[shape.len() - 2] {
        return Err(PyValueError::new_err(format!(
            "one-body integrals are (M, M) or (2, M, M), got {shape:?}"
        )));
    }
    let m = shape[shape.len() - 1];
    let n = 2 * m;
    let spin = spin.map(|h| complex_values(context, h)).transpose()?;
    if let Some((shape, _, _)) = &spin {
        if shape != &[n, n] {
            return Err(PyValueError::new_err(format!(
                "h_spin must be ({n}, {n}) for {m} spatial orbitals, got {shape:?}"
            )));
        }
    }
    let two = two.map(|g| complex_values(context, g)).transpose()?;
    if let Some((shape, _, _)) = &two {
        let expected: Vec<usize> = if resolved {
            vec![2, 2, m, m, m, m]
        } else {
            vec![m; 4]
        };
        if shape != &expected {
            return Err(PyValueError::new_err(if resolved {
                format!(
                    "spin-resolved two-body integrals are (2, 2, {m}, {m}, {m}, {m}), got {shape:?}"
                )
            } else {
                format!("two-body integrals are ({m}, {m}, {m}, {m}), got {shape:?}")
            }));
        }
    }
    let terms = py
        .detach(|| {
            mandacaru_quantum::fermion_terms::from_spatial(
                context,
                m,
                resolved,
                &one,
                spin.as_ref().map(|(_, h, _)| h.as_slice()),
                two.as_ref().map(|(_, g, _)| g.as_slice()),
                tol,
            )
        })
        .map_err(error)?;
    Ok((n, fermion_term_list(terms)))
}

/// The RDM plan of a problem, in the problem's scalar.
pub(super) enum RdmPlan {
    Float64(mandacaru_quantum::rdm_measurement::RdmMeasurement<f64>),
    Float32(mandacaru_quantum::rdm_measurement::RdmMeasurement<f32>),
}
macro_rules! with_rdm {
    ($plan:expr, $p:ident => $body:expr) => {
        match $plan {
            RdmPlan::Float64($p) => $body,
            RdmPlan::Float32($p) => $body,
        }
    };
}
/// The assembled matrices of `plan` as real arrays of its scalar.
fn assemble_arrays<'py, T: Scalar + numpy::Element>(
    py: Python<'py>,
    context: &mandacaru_math::Context,
    plan: &mandacaru_quantum::rdm_measurement::RdmMeasurement<T>,
    values: &[f64],
    errors: Option<&[f64]>,
    shots: Option<u64>,
) -> PyResult<RdmAssembleOut<'py>> {
    let (rdms, spread) = py
        .detach(|| plan.assemble(context, values, errors, shots))
        .map_err(error)?;
    let m = rdms.m;
    let (one_error, two_error) = match spread {
        Some((a, b)) => (
            Some(array(py, &[m, m], a)?.into_any()),
            Some(array(py, &[m, m, m, m], b)?.into_any()),
        ),
        None => (None, None),
    };
    let one = rdms.one.as_slice().iter().map(|c| c.re).collect();
    let two = rdms.two.as_slice().iter().map(|c| c.re).collect();
    Ok((
        array(py, &[m, m], one)?.into_any(),
        array(py, &[m, m, m, m], two)?.into_any(),
        one_error,
        two_error,
    ))
}
/// The Pauli strings of the spatial RDMs and their assembly (`quantum::rdm_measurement`).
#[pyclass(name = "RdmMeasurement", module = "mandacaru._native", frozen)]
pub struct PyRdmMeasurement {
    pub(super) context: mandacaru_math::Context,
    pub(super) inner: RdmPlan,
}
#[pymethods]
impl PyRdmMeasurement {
    #[getter]
    fn n_spatial_orbitals(&self) -> usize {
        with_rdm!(&self.inner, plan => plan.m)
    }
    #[getter]
    fn observables(&self) -> Vec<String> {
        with_rdm!(&self.inner, plan => plan.observables())
    }
    #[getter]
    fn bases(&self) -> usize {
        with_rdm!(&self.inner, plan => plan.bases())
    }
    /// The number of values `assemble` takes (the strings, then the covariance products).
    #[getter]
    fn measured(&self) -> usize {
        with_rdm!(&self.inner, plan => plan.measured())
    }
    /// One `(rotations, observables)` per measurement basis (`RdmMeasurement::requests`).
    fn requests(
        &self,
        py: Python<'_>,
    ) -> Vec<mandacaru_quantum::rdm_measurement::MeasurementRequest> {
        py.detach(|| with_rdm!(&self.inner, plan => plan.requests()))
    }
    /// `(one, two, one_error, two_error)`: real `(m, m)` and `(m, m, m, m)` arrays of the run's
    /// scalar, the errors `None` without `errors`.
    #[pyo3(signature=(values, errors=None, shots=None))]
    fn assemble<'py>(
        &self,
        py: Python<'py>,
        values: Vec<f64>,
        errors: Option<Vec<f64>>,
        shots: Option<u64>,
    ) -> PyResult<RdmAssembleOut<'py>> {
        with_rdm!(&self.inner, plan => assemble_arrays(
            py,
            &self.context,
            plan,
            &values,
            errors.as_deref(),
            shots
        ))
    }
}
