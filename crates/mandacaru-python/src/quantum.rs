use super::{array, copy, error, Array};
use mandacaru_algebra::{Basis, Encoding, Operator, Scalar, State};
use mandacaru_math::{storage::Precision, Context, Real, Reservation, C64};
use mandacaru_quantum::hva::HvaOptions;
use mandacaru_quantum::{optimizer, GroundSolve, QuantumProblem, SolveOptions};
use num_complex::Complex;
use numpy::{Complex32, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

type MomentumTuple = ([usize; 3], Vec<[i64; 3]>);
type PointSymmetryTuple = (Vec<String>, Vec<Vec<(f64, f64)>>);
/// `(one, two, one_error, two_error)` as arrays of the run's scalar.
type RdmAssembleOut<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
);

/// One executor call: hand `requests` to the Python executor and copy its answer (states,
/// expectations or a stop) into Rust. The executor holds the GIL only for the call.
fn call_executor(
    context: &Context,
    executor: &Py<PyAny>,
    requests: &[mandacaru_quantum::execution::Request],
) -> PyResult<mandacaru_quantum::execution::Response> {
    use mandacaru_quantum::execution::Response;
    Python::attach(|py| {
        let batch: Vec<_> = requests
            .iter()
            .map(|r| {
                (
                    r.labels.clone(),
                    r.angles.clone(),
                    r.observables.clone(),
                    r.priced,
                )
            })
            .collect();
        let response = executor.bind(py).call1((batch,))?;
        if let Ok(stop) = response.get_item("stop") {
            return Ok(Response::Stop(stop.extract()?));
        }
        if let Ok(states) = response.get_item("states") {
            // A float32 problem's executor answers complex64 arrays.
            if let Ok(states) = states.extract::<Vec<PyReadonlyArray1<'_, Complex32>>>() {
                let mut owned = Vec::with_capacity(states.len());
                for state in &states {
                    let mut copy = context.allocate(state.len()).map_err(error)?;
                    for (out, value) in copy.as_mut_slice().iter_mut().zip(state.as_array()) {
                        *out = *value;
                    }
                    owned.push(copy);
                }
                return Ok(Response::States32(owned));
            }
            let states: Vec<PyReadonlyArray1<'_, C64>> = states.extract()?;
            let mut owned = Vec::with_capacity(states.len());
            for state in &states {
                let mut copy = context.allocate(state.len()).map_err(error)?;
                for (out, value) in copy.as_mut_slice().iter_mut().zip(state.as_array()) {
                    *out = *value;
                }
                owned.push(copy);
            }
            Ok(Response::States(owned))
        } else {
            Ok(Response::Expectations(
                response.get_item("expectations")?.extract()?,
            ))
        }
    })
}

/// A validated state copied in from NumPy, in the dtype of its precision.
/// The reservation keeps the copy charged to the budget while it is alive.
#[allow(dead_code)]
pub(crate) enum Input {
    Float64(Vec<C64>, Reservation),
    Float32(Vec<Complex32>, Reservation),
}
impl Input {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Float64(v, _) => v.len(),
            Self::Float32(v, _) => v.len(),
        }
    }
}
/// A quantum problem at the precision it was built for: every number of a float32 problem is a
/// float32 from the Hamiltonian to the energy, and a float64 problem is the unchanged float64
/// calculation. A Python class cannot be generic, so the precision is a variant.
pub enum Problem {
    Float64(QuantumProblem<f64>),
    Float32(QuantumProblem<f32>),
}
/// Run `$body` once per precision with `$p` bound to the problem (or its parts) of that variant.
macro_rules! with_problem {
    ($problem:expr, $p:ident => $body:expr) => {
        match $problem {
            $crate::quantum::Problem::Float64($p) => $body,
            $crate::quantum::Problem::Float32($p) => $body,
        }
    };
}
pub(crate) use with_problem;
/// Run `$body`, which makes a problem of the variant's own type from `$p`, and wrap it again.
macro_rules! map_problem {
    ($problem:expr, $p:ident => $body:expr) => {
        match $problem {
            $crate::quantum::Problem::Float64($p) => $crate::quantum::Problem::Float64($body),
            $crate::quantum::Problem::Float32($p) => $crate::quantum::Problem::Float32($body),
        }
    };
}
/// Run `$body` with `$p` the problem and `$values` the state of the same precision; a state of the
/// other precision is the error the dtype check raises (`input_state` rejects it first).
macro_rules! with_state {
    ($problem:expr, $input:expr, $p:ident, $values:ident => $body:expr) => {
        match ($problem, &$input) {
            (
                $crate::quantum::Problem::Float64($p),
                $crate::quantum::Input::Float64($values, _),
            ) => $body,
            (
                $crate::quantum::Problem::Float32($p),
                $crate::quantum::Input::Float32($values, _),
            ) => $body,
            _ => Err(mandacaru_math::Error::Invalid(
                "a state must have the precision of the problem".into(),
            )),
        }
    };
}
/// Build the problem `$body` at the precision `$precision`: `$t` names the run's type inside.
macro_rules! by_precision {
    ($precision:expr, $t:ident => $body:expr) => {
        match $precision {
            ::mandacaru_math::storage::Precision::Float64 => {
                type $t = f64;
                $crate::quantum::Problem::Float64($body)
            }
            ::mandacaru_math::storage::Precision::Float32 => {
                type $t = f32;
                $crate::quantum::Problem::Float32($body)
            }
        }
    };
}
pub(crate) use by_precision;
/// A Pauli operator of the Python interface (float64 coefficients) rounded once into the run's
/// type `T`.
pub(crate) fn operator_in<T: Scalar>(
    ctx: &Context,
    operator: &Operator,
) -> mandacaru_math::Result<Operator<T>> {
    let terms: Vec<(String, Complex<T>)> = operator
        .labels()
        .into_iter()
        .map(|(label, c)| (label, Complex::new(T::constant(c.re), T::constant(c.im))))
        .collect();
    Operator::new(ctx, operator.n, &terms)
}
/// What a freshly built problem is shaped into before it is handed to Python: the pool, the
/// Z2 taper, the symmetry sector register and the sparse Hamiltonian.
pub(crate) struct Shape<'a> {
    pub pool: &'a str,
    pub taper: bool,
    pub symmetry_sector: bool,
    pub dense: bool,
    pub sparse: bool,
    pub include_singles: bool,
}
/// `built` shaped as `shape` asks.
pub(crate) fn shaped<T: Scalar>(
    py: Python<'_>,
    mut built: QuantumProblem<T>,
    shape: &Shape<'_>,
) -> PyResult<QuantumProblem<T>> {
    let context = built.context.clone();
    if shape.pool != built.pool_name {
        py.detach(crate::cancel::pooled(&context, || {
            built.use_pool(shape.pool, shape.include_singles)
        }))
        .map_err(error)?;
    }
    if shape.taper {
        py.detach(crate::cancel::pooled(&context, || built.taper()))
            .map_err(error)?;
    }
    if shape.symmetry_sector {
        py.detach(crate::cancel::pooled(&context, || {
            built.attach_register(mandacaru_quantum::Register::Symmetry, shape.dense)
        }))
        .map_err(error)?;
    }
    if shape.sparse {
        py.detach(crate::cancel::pooled(&context, || built.attach_sparse()))
            .map_err(error)?;
    }
    Ok(built)
}
impl Problem {
    pub fn context(&self) -> &Context {
        with_problem!(self, p => &p.context)
    }
    pub fn precision(&self) -> Precision {
        match self {
            Self::Float64(_) => Precision::Float64,
            Self::Float32(_) => Precision::Float32,
        }
    }
}
/// The values as the Python floats they leave the run as: the one place a number of the run's
/// precision becomes a `float64` is the boundary that hands it to Python.
pub(crate) fn reported<T: Real>(values: &[T]) -> Vec<f64> {
    values.iter().map(|v| v.report()).collect()
}
/// The numbers of a Python call as the run's type: rounded once, where they enter.
pub(crate) fn entered<T: Real>(values: &[f64]) -> Vec<T> {
    values.iter().map(|&v| T::constant(v)).collect()
}
/// The pool generators a default run screens: those marked screenable.
pub(crate) fn screenable<T: Scalar>(problem: &QuantumProblem<T>) -> Vec<usize> {
    (0..problem.pool.len())
        .filter(|&i| problem.pool_screenable[i])
        .collect()
}
pub(crate) fn parse_precision(name: &str) -> PyResult<Precision> {
    Precision::parse(name).map_err(error)
}
fn dtype_name(precision: Precision) -> &'static str {
    match precision {
        Precision::Float64 => "complex128",
        Precision::Float32 => "complex64",
    }
}
/// Copy a state array in. Its dtype must be the one of `precision`; a state
/// of the other dtype raises `TypeError` instead of being cast.
pub(crate) fn input_state(
    ctx: &Context,
    precision: Precision,
    state: &Bound<'_, PyAny>,
) -> PyResult<Input> {
    let mismatch = || -> PyErr {
        let got = state
            .getattr("dtype")
            .and_then(|d| d.str().map(|s| s.to_string()))
            .unwrap_or_else(|_| "a non-array".into());
        PyTypeError::new_err(format!(
            "state has dtype {got}, but precision='{}' requires {}; convert it explicitly",
            precision.name(),
            dtype_name(precision)
        ))
    };
    match precision {
        Precision::Float64 => {
            let array: PyReadonlyArray1<'_, C64> = state.extract().map_err(|_| mismatch())?;
            let (values, memory) = copy(ctx, &array)?;
            Ok(Input::Float64(values, memory))
        }
        Precision::Float32 => {
            let array: PyReadonlyArray1<'_, Complex32> = state.extract().map_err(|_| mismatch())?;
            let (values, memory) = copy(ctx, &array)?;
            Ok(Input::Float32(values, memory))
        }
    }
}
/// Complex values of either precision, handed to NumPy in their own dtype.
pub(crate) enum AnyComplex {
    Float64(Vec<C64>),
    Float32(Vec<Complex<f32>>),
}
impl From<Vec<C64>> for AnyComplex {
    fn from(values: Vec<C64>) -> Self {
        Self::Float64(values)
    }
}
impl From<Vec<Complex<f32>>> for AnyComplex {
    fn from(values: Vec<Complex<f32>>) -> Self {
        Self::Float32(values)
    }
}
impl AnyComplex {
    pub(crate) fn array<'py>(
        self,
        py: Python<'py>,
        shape: &[usize],
    ) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            Self::Float64(v) => array(py, shape, v)?.into_any(),
            Self::Float32(v) => array(py, shape, v)?.into_any(),
        })
    }
}
/// A state of either precision, for a result the two arms of a dispatch both produce.
pub(crate) enum AnyState {
    Float64(State<f64>),
    Float32(State<f32>),
}
impl From<State<f64>> for AnyState {
    fn from(state: State<f64>) -> Self {
        Self::Float64(state)
    }
}
impl From<State<f32>> for AnyState {
    fn from(state: State<f32>) -> Self {
        Self::Float32(state)
    }
}
impl AnyState {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Float64(s) => s.len(),
            Self::Float32(s) => s.len(),
        }
    }
    /// The state as an owned NumPy array of its own dtype.
    pub(crate) fn array<'py>(
        self,
        py: Python<'py>,
        shape: &[usize],
    ) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Self::Float64(s) => state_array(py, shape, s),
            Self::Float32(s) => state_array(py, shape, s),
        }
    }
}
/// Hand a state to NumPy as an owned array of its own dtype (moved, not copied).
pub(crate) fn state_array<'py, T: Scalar>(
    py: Python<'py>,
    shape: &[usize],
    state: State<T>,
) -> PyResult<Bound<'py, PyAny>>
where
    Complex<T>: numpy::Element,
{
    Ok(array(py, shape, state.into_buffer().into_parts().0)?.into_any())
}

/// Run `$body` with `$values` bound to the slice of a complex64 or complex128
/// state array; any other array raises `TypeError`. The array is only read,
/// under the GIL and its read-only borrow, so nothing is copied or detached.
macro_rules! read_state {
    ($state:expr, $values:ident => $body:expr) => {{
        let state = $state;
        if let Ok(array) = state.extract::<PyReadonlyArray1<'_, C64>>() {
            let $values = array
                .as_slice()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            $body
        } else if let Ok(array) = state.extract::<PyReadonlyArray1<'_, Complex32>>() {
            let $values = array
                .as_slice()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            $body
        } else {
            return Err(PyTypeError::new_err(
                "a state must be a one-dimensional complex64 or complex128 array",
            ));
        }
    }};
}

/// The operator sequence of `indices` with the angles `parameters` in canonical form, by one stack
/// pass: identities (zero angles) skipped, equal neighbors merged with their angles summed, a
/// merged identity popped (`search::vasqa::canonical_architecture`). The two lists pair one for
/// one, else `ValueError`.
#[pyfunction]
pub fn canonical_architecture(indices: Vec<usize>, parameters: Vec<f64>) -> PyResult<Vec<usize>> {
    mandacaru_quantum::search::vasqa::canonical_architecture(&indices, &parameters).map_err(error)
}

/// `sqrt(<psi|psi>)` of a stored state, summed in the precision of its dtype.
#[pyfunction]
pub fn state_norm(state: &Bound<'_, PyAny>) -> PyResult<f64> {
    read_state!(state, values => Ok(mandacaru_algebra::amplitude::norm(values).report()))
}

/// Raise `ValueError` unless `|<psi|psi> - 1|` is within the dtype's input
/// tolerance (1e-10 for complex128, 1e-5 for complex64), summed in that dtype.
#[pyfunction]
pub fn require_normalized_state(state: &Bound<'_, PyAny>) -> PyResult<()> {
    fn off<T: Scalar>(values: &[Complex<T>]) -> PyResult<()> {
        let norm = mandacaru_algebra::amplitude::norm_squared(values);
        if (norm - T::ONE).mag() <= T::INPUT_NORM_TOLERANCE {
            Ok(())
        } else {
            Err(PyValueError::new_err("initial_state must be normalized"))
        }
    }
    read_state!(state, values => off(values))
}

mod helpers;
mod operator;
use helpers::solution_dict;
pub use helpers::{
    fermion, fermion_integral_terms, fermion_spatial_terms, operator, FermionTerms,
    PyRdmMeasurement,
};
pub use operator::{optimizer_evaluation_bound, PyOperator};
pub use search::{
    adaptive_exploration_step, scale_exploration_options, search_temperature, validate_search,
};

#[pyclass(name = "QuantumProblem", module = "mandacaru._native", frozen)]
pub struct PyQuantumProblem {
    pub inner: Problem,
}

mod search;

#[pymethods]
impl PyQuantumProblem {
    #[pyo3(signature=(*,max_steps=200,max_length=20,move_weights=[1.0;3],temperatures=[0.003674932217565499,0.00003674932217565499],schedule="geometric",length_penalty=0.0,proposal_temperature=0.1,position_temperature=search::Real(0.5),proposal="gradient",warm_start=true,replace_start="zero",screen_insertions=0,record=false,seed=0,optimizer="BFGS",max_iterations=300,max_evaluations=5000,tolerance=Some(1e-9),track_best=true,initial_indices=None,initial_parameters=None,proposal_model=None,transfer_steps=None,replicas=1,replica_spacing=2.0,carry_hessian=false,memoize_warm=false,early_reject=false,strip_zero_operators=false,transfer_annealing=None,sparse_kernels=true,screen_hamiltonian_terms=None,executor=None,shots=0,resume_json=None))]
    #[allow(clippy::too_many_arguments)]
    fn search<'py>(
        &self,
        py: Python<'py>,
        max_steps: usize,
        max_length: usize,
        move_weights: [f64; 3],
        temperatures: [f64; 2],
        schedule: &str,
        length_penalty: f64,
        proposal_temperature: f64,
        position_temperature: search::Real,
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
        self.search_impl(
            py,
            max_steps,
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
            optimizer,
            max_iterations,
            max_evaluations,
            tolerance,
            track_best,
            initial_indices,
            initial_parameters,
            proposal_model,
            transfer_steps,
            replicas,
            replica_spacing,
            carry_hessian,
            memoize_warm,
            early_reject,
            strip_zero_operators,
            transfer_annealing,
            sparse_kernels,
            screen_hamiltonian_terms,
            executor,
            shots,
            resume_json,
        )
    }
    #[pyo3(signature=(weights,*,max_steps=200,max_length=20,move_weights=[1.0;3],temperatures=[0.003674932217565499,0.00003674932217565499],schedule="geometric",length_penalty=0.0,proposal_temperature=0.1,position_temperature=search::Real(0.5),proposal="gradient",warm_start=true,replace_start="zero",screen_insertions=0,record=false,seed=0,optimizer="BFGS",max_iterations=300,max_evaluations=5000,tolerance=Some(1e-9),track_best=true,initial_indices=None,initial_parameters=None,proposal_model=None,transfer_steps=None,replicas=1,replica_spacing=2.0,carry_hessian=false,memoize_warm=true,early_reject=false,strip_zero_operators=false,transfer_annealing=None,sparse_kernels=true,screen_hamiltonian_terms=None,resume_json=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_subspace<'py>(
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
        position_temperature: search::Real,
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
        self.search_subspace_impl(
            py,
            weights,
            max_steps,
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
            optimizer,
            max_iterations,
            max_evaluations,
            tolerance,
            track_best,
            initial_indices,
            initial_parameters,
            proposal_model,
            transfer_steps,
            replicas,
            replica_spacing,
            carry_hessian,
            memoize_warm,
            early_reject,
            strip_zero_operators,
            transfer_annealing,
            sparse_kernels,
            screen_hamiltonian_terms,
            resume_json,
        )
    }
    #[pyo3(signature=(indices,*,pairs=3000,seed=0,product_form=true))]
    fn sample_fidelities<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        pairs: usize,
        seed: u64,
        product_form: bool,
    ) -> PyResult<Array<'py, f64>> {
        let samples: Vec<f64> = self
            .detached(py, || {
                with_problem!(&self.inner, p => p
                    .sample_fidelities(&indices, pairs, seed, product_form)
                    .map(|s| s.as_slice().iter().map(|x| x.report()).collect()))
            })
            .map_err(error)?;
        array(py, &[pairs], samples)
    }
    /// The Hamiltonian-variational ansatz on this Hamiltonian (`QuantumProblem::with_hva`); an
    /// option left out takes the default of `quantum::hva::HvaOptions`.
    #[pyo3(signature=(*,layers=None,evolution=None,order=None,steps=None,seed_angle=None))]
    fn hva(
        &self,
        py: Python<'_>,
        layers: Option<usize>,
        evolution: Option<String>,
        order: Option<usize>,
        steps: Option<usize>,
        seed_angle: Option<f64>,
    ) -> PyResult<Self> {
        let default = HvaOptions::default();
        let options = HvaOptions {
            layers: layers.unwrap_or(default.layers),
            evolution: evolution.unwrap_or(default.evolution),
            order: order.unwrap_or(default.order),
            steps: steps.unwrap_or(default.steps),
            seed_angle: seed_angle.unwrap_or(default.seed_angle),
        };
        let inner = self
            .detached(py, || {
                Ok::<_, mandacaru_math::Error>(
                    map_problem!(&self.inner, p => p.with_hva(&options)?),
                )
            })
            .map_err(error)?;
        Ok(Self { inner })
    }
    #[getter]
    fn exact_hva(&self) -> bool {
        with_problem!(&self.inner, p => p.hva.as_ref().is_some_and(|h| !h.trotter))
    }
    #[pyo3(signature=(*,num_states=2,restarts=4,beta=None,seed=0,trotter=false,optimizer="BFGS",max_iterations=300,max_evaluations=5000,tolerance=1e-9))]
    fn energy_levels<'py>(
        &self,
        py: Python<'py>,
        num_states: usize,
        restarts: usize,
        beta: Option<f64>,
        seed: u64,
        trotter: bool,
        optimizer: &str,
        max_iterations: usize,
        max_evaluations: usize,
        tolerance: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dimension = self.dimension()?;
        let method = optimizer::Method::parse(optimizer).map_err(error)?;
        let options = optimizer::Options {
            method,
            max_iterations,
            max_evaluations,
            tolerance: Some(tolerance),
            seed,
            track_best: true,
            ..Default::default()
        };
        let out = PyDict::new(py);
        with_problem!(&self.inner, p => {
            let options = SolveOptions {
                trotter,
                optimizer: options,
                ..Default::default()
            };
            let result = self
                .detached(py, || p.energy_levels(&options, num_states, restarts, beta, seed))
                .map_err(error)?;
            out.set_item(
                "energies_ha",
                array(py, &[num_states], reported(&result.energies))?,
            )?;
            out.set_item(
                "states",
                state_array(py, &[num_states, dimension], result.states)?,
            )?;
            out.set_item(
                "parameters",
                result.parameters.iter().map(|row| reported(row)).collect::<Vec<_>>(),
            )?;
            out.set_item("success", result.success)?;
            out.set_item("messages", result.messages)?;
            out.set_item("num_evaluations", result.evaluations)?;
            out.set_item("reference_ha", result.reference.report())?;
            out.set_item("elapsed_seconds", result.elapsed_seconds)?;
        });
        Ok(out)
    }
    fn expand_state<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let shape: Vec<usize> = state.getattr("shape")?.extract()?;
        let basis = self.register("expand_state")?;
        let dimension = basis.len();
        if !(1..=2).contains(&shape.len()) || shape[shape.len() - 1] != dimension {
            return Err(PyValueError::new_err(
                "states need shape (sector_dimension,) or (states,sector_dimension)",
            ));
        }
        let rows = if shape.len() == 1 { 1 } else { shape[0] };
        let n = 1usize
            .checked_shl(basis.n as u32)
            .ok_or_else(|| error(mandacaru_math::Error::Overflow))?;
        let flat = state.call_method1("reshape", (rows * dimension,))?;
        let input = input_state(self.inner.context(), self.inner.precision(), &flat)?;
        let out = self
            .detached(py, || {
                with_state!(&self.inner, input, p, values => {
                    expand_rows(p, values, rows, n).map(AnyState::from)
                })
            })
            .map_err(error)?;
        let output_shape = if shape.len() == 1 {
            vec![n]
        } else {
            vec![rows, n]
        };
        out.array(py, &output_shape)
    }
    #[pyo3(signature=(parameters,*,trotter=false,indices=None))]
    fn state<'py>(
        &self,
        py: Python<'py>,
        parameters: Vec<f64>,
        trotter: bool,
        indices: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let out = self
            .detached(py, || {
                with_problem!(&self.inner, p => {
                    let indices = indices.unwrap_or_else(|| screenable(p));
                    let parameters = entered(&parameters);
                    let state = p.prepare_state(&indices, &parameters, trotter)?;
                    let basis = p.register("state")?;
                    Ok::<_, mandacaru_math::Error>(AnyState::from(State::new(
                        basis.expand_state(&p.context, state.as_slice())?,
                    )))
                })
            })
            .map_err(error)?;
        let length = out.len();
        out.array(py, &[length])
    }
    #[pyo3(signature=(indices,parameters,*,product_form=true,energy_ha,status_json="{}",method="adapt-vqe",hessian=None,hessian_optimizer=None))]
    #[allow(clippy::too_many_arguments)]
    fn checkpoint(
        &self,
        py: Python<'_>,
        indices: Vec<usize>,
        parameters: Vec<f64>,
        product_form: bool,
        energy_ha: f64,
        status_json: &str,
        method: &str,
        hessian: Option<&Bound<'_, PyAny>>,
        hessian_optimizer: Option<&str>,
    ) -> PyResult<super::persistence::PySnapshot> {
        let hessian = crate::arrays::hessian_in(hessian)?;
        if hessian.is_some() && hessian_optimizer.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a checkpoint Hessian needs the optimizer that kept it (hessian_optimizer)",
            ));
        }
        let inner = self
            .detached(py, || {
                if status_json.len() > mandacaru_core::persistence::MAX_JSON_BYTES {
                    return Err(mandacaru_math::Error::Invalid(
                        "checkpoint status exceeds JSON limit".into(),
                    ));
                }
                let _status = self
                    .inner
                    .context()
                    .reserve(mandacaru_math::product(&[status_json.len() + 1, 32])?)?;
                let status = serde_json::from_str(status_json)
                    .map_err(|e| mandacaru_math::Error::Invalid(e.to_string()))?;
                let status = mandacaru_core::persistence::status_with_hessian(
                    status,
                    hessian_optimizer.unwrap_or(""),
                    hessian.as_deref(),
                )?;
                with_problem!(&self.inner, p => {
                    mandacaru_core::persistence::checkpoint(
                        &p.context,
                        p,
                        &indices,
                        &entered(&parameters),
                        product_form,
                        method,
                        status,
                        Real::constant(energy_ha),
                    )
                })
            })
            .map_err(error)?;
        Ok(super::persistence::PySnapshot {
            context: self.inner.context().clone(),
            inner,
        })
    }
    /// A subspace checkpoint: the shared ansatz, the state weights and the sorted energies.
    #[pyo3(signature=(indices, parameters, *, adapt, product_form, weights, energies_ha, status_json, hessian=None, hessian_optimizer=None))]
    #[allow(clippy::too_many_arguments)]
    fn subspace_checkpoint(
        &self,
        py: Python<'_>,
        indices: Vec<usize>,
        parameters: Vec<f64>,
        adapt: bool,
        product_form: bool,
        weights: Vec<f64>,
        energies_ha: Vec<f64>,
        status_json: &str,
        hessian: Option<&Bound<'_, PyAny>>,
        hessian_optimizer: Option<&str>,
    ) -> PyResult<super::persistence::PySnapshot> {
        let hessian = crate::arrays::hessian_in(hessian)?;
        if hessian.is_some() && hessian_optimizer.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a checkpoint Hessian needs the optimizer that kept it (hessian_optimizer)",
            ));
        }
        let inner = self
            .detached(py, || {
                if status_json.len() > mandacaru_core::persistence::MAX_JSON_BYTES {
                    return Err(mandacaru_math::Error::Invalid(
                        "checkpoint status exceeds JSON limit".into(),
                    ));
                }
                let status = serde_json::from_str(status_json)
                    .map_err(|e| mandacaru_math::Error::Invalid(e.to_string()))?;
                let status = mandacaru_core::persistence::status_with_hessian(
                    status,
                    hessian_optimizer.unwrap_or(""),
                    hessian.as_deref(),
                )?;
                with_problem!(&self.inner, p => {
                    mandacaru_core::persistence::subspace_checkpoint(
                        &p.context,
                        p,
                        &indices,
                        &entered(&parameters),
                        adapt,
                        product_form,
                        &weights,
                        &entered(&energies_ha),
                        status,
                    )
                })
            })
            .map_err(error)?;
        Ok(super::persistence::PySnapshot {
            context: self.inner.context().clone(),
            inner,
        })
    }
    #[pyo3(signature=(weights,*,adapt=false,trotter=false,optimizer="BFGS",max_iterations=300,max_evaluations=5000,tolerance=Some(1e-9),track_best=true,max_growth=50,gradient_tolerance=Some(1e-7),energy_tolerance=None,initial_parameters=None,resume=None,sparse_kernels=true,reuse_evaluations=true,executor=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_subspace<'py>(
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
        resume: Option<&super::persistence::PySnapshot>,
        sparse_kernels: bool,
        reuse_evaluations: bool,
        executor: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.solve_subspace_impl(
            py,
            weights,
            adapt,
            trotter,
            optimizer,
            max_iterations,
            max_evaluations,
            tolerance,
            track_best,
            max_growth,
            gradient_tolerance,
            energy_tolerance,
            initial_parameters,
            resume,
            sparse_kernels,
            reuse_evaluations,
            executor,
        )
    }
    /// Filter the operator pool to Bloch crystal-momentum conserving excitations modulo `mesh`.
    fn with_momentum(
        &self,
        py: Python<'_>,
        mesh: [usize; 3],
        orbital_k: Vec<[i64; 3]>,
    ) -> PyResult<Self> {
        let inner = self
            .detached(py, || {
                let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, orbital_k)?;
                Ok::<_, mandacaru_math::Error>(
                    map_problem!(&self.inner, p => p.with_momentum(&momentum)?),
                )
            })
            .map_err(error)?;
        Ok(Self { inner })
    }
    /// Filter the operator pool to excitations conserving Abelian crystal point-/space-group characters.
    fn with_point_symmetry(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        characters: Vec<Vec<(f64, f64)>>,
    ) -> PyResult<Self> {
        let chars: Vec<Vec<C64>> = characters
            .into_iter()
            .map(|row| row.into_iter().map(|(re, im)| C64::new(re, im)).collect())
            .collect();
        let inner = self
            .detached(py, || {
                let symmetry = mandacaru_algebra::CrystalPointSymmetry::new(labels, chars)?;
                Ok::<_, mandacaru_math::Error>(
                    map_problem!(&self.inner, p => p.with_point_symmetry(&symmetry)?),
                )
            })
            .map_err(error)?;
        Ok(Self { inner })
    }
    /// Filter the operator pool to excitations conserving crystal momentum and Abelian point symmetry.
    fn with_crystal_symmetry(
        &self,
        py: Python<'_>,
        mesh: [usize; 3],
        orbital_k: Vec<[i64; 3]>,
        labels: Vec<String>,
        characters: Vec<Vec<(f64, f64)>>,
    ) -> PyResult<Self> {
        let chars: Vec<Vec<C64>> = characters
            .into_iter()
            .map(|row| row.into_iter().map(|(re, im)| C64::new(re, im)).collect())
            .collect();
        let inner = self
            .detached(py, || {
                let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, orbital_k)?;
                let symmetry = mandacaru_algebra::CrystalPointSymmetry::new(labels, chars)?;
                Ok::<_, mandacaru_math::Error>(map_problem!(&self.inner, p => p
                    .with_crystal_symmetry(Some(&momentum), Some(&symmetry))?))
            })
            .map_err(error)?;
        Ok(Self { inner })
    }
    /// Return a Z2-tapered copy of this problem (preserving prior momentum/point-symmetry filtering).
    fn with_taper(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = self
            .detached(py, || {
                Ok::<_, mandacaru_math::Error>(map_problem!(&self.inner, p => p.with_taper()?))
            })
            .map_err(error)?;
        Ok(Self { inner })
    }
    #[getter]
    fn num_qubits(&self) -> usize {
        with_problem!(&self.inner, p => p.n_qubits())
    }
    /// What Z2 tapering removed, or `None` for an untapered register: the register widths, the
    /// anchor qubits, the sector signs, the symmetry generators with what each is (`kinds`: a
    /// number parity or spatial; a label on the reduced row echelon basis of the generators, so a
    /// parity folded into a spatial generator reads spatial, and under `parity_reduced`, whose
    /// register fixes both parities, every generator does), the independent spatial count
    /// (`spatial`), what the noise cut of the search dropped (`cut`) and the pool generators
    /// dropped as symmetry-changing.
    #[getter]
    fn taper<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        with_problem!(&self.inner, p => {
            let Some(taper) = &p.taper else {
                return Ok(None);
            };
            let out = PyDict::new(py);
            out.set_item("qubits_before", taper.n)?;
            out.set_item("qubits", taper.width())?;
            out.set_item("removed", taper.anchors.len())?;
            out.set_item("anchors", taper.anchors.clone())?;
            out.set_item("signs", taper.signs.clone())?;
            out.set_item("generators", taper.labels())?;
            out.set_item(
                "kinds",
                taper
                    .kinds(&p.encoding)
                    .map_err(error)?
                    .into_iter()
                    .map(|kind| kind.name())
                    .collect::<Vec<_>>(),
            )?;
            out.set_item(
                "spatial",
                taper.spatial_count(&p.encoding).map_err(error)?,
            )?;
            let cut = PyDict::new(py);
            cut.set_item("tolerance", taper.report.tolerance.report())?;
            cut.set_item("dropped", taper.report.dropped)?;
            cut.set_item("norm", taper.report.norm.report())?;
            out.set_item("cut", cut)?;
            out.set_item(
                "dropped",
                p.dropped
                    .iter()
                    .map(|(_, label)| label.clone())
                    .collect::<Vec<_>>(),
            )?;
            Ok(Some(out))
        })
    }
    /// The symmetry sector this problem's basis is restricted to, or `None` (the number sector or
    /// the whole register): the Z2 generators as `I`/`Z` labels over the register, the crystal
    /// momentum mesh and the Abelian point-symmetry labels it also conserves, the size of the
    /// restricted basis (`dimension`), the size of the number sector it is a part of
    /// (`number_dimension`), the noise cut of the sector's own generator search (`cut`: the
    /// tolerance, the symmetry-breaking terms below it that the Hamiltonian lost, and their
    /// 1-norm, in Hartree; `None` on a tapered problem, whose `taper["cut"]` holds it) and the
    /// pool generators dropped as symmetry-changing.
    #[getter]
    fn symmetry_sector<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        with_problem!(&self.inner, p => {
            let (Some(sector), Some(z2)) = (&p.symmetry_sector, p.sector_z2_labels()) else {
                return Ok(None);
            };
            let out = PyDict::new(py);
            out.set_item("z2", z2)?;
            out.set_item(
                "momentum_mesh",
                sector.labels.momentum().map(|momentum| momentum.mesh),
            )?;
            out.set_item("point", sector.labels.point_labels().to_vec())?;
            out.set_item("dimension", self.register("dimension")?.len())?;
            out.set_item("number_dimension", sector.number_dimension)?;
            match &sector.cut {
                Some(report) => {
                    let cut = PyDict::new(py);
                    cut.set_item("tolerance", report.tolerance.report())?;
                    cut.set_item("dropped", report.dropped)?;
                    cut.set_item("norm", report.norm.report())?;
                    out.set_item("cut", cut)?;
                }
                None => out.set_item("cut", py.None())?,
            }
            out.set_item(
                "dropped",
                p.dropped
                    .iter()
                    .map(|(_, label)| label.clone())
                    .collect::<Vec<_>>(),
            )?;
            Ok(Some(out))
        })
    }
    /// The factorized energy measurement this problem was built with, or `None` for the
    /// qubit-wise commuting groups: the number of measurement bases (`L + 1`, each a single
    /// commuting group), the largest number of Givens rotations a basis change needs, and the
    /// Frobenius norm of the two-body tensor the leaf cutoff discarded.
    #[getter]
    fn factorized_measurement<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        with_problem!(&self.inner, p => {
            let Some(plan) = &p.factorized else {
                return Ok(None);
            };
            let out = PyDict::new(py);
            out.set_item("bases", plan.measurement_bases())?;
            // Each Givens rotation is two strings with an `X`; a spinor plan's phase gates are `Z`.
            out.set_item(
                "rotations",
                plan.bases
                    .iter()
                    .map(|b| b.rotation.iter().filter(|(l, _)| l.contains('X')).count() / 2)
                    .max()
                    .unwrap_or(0),
            )?;
            out.set_item("truncation_error", plan.truncation_error)?;
            Ok(Some(out))
        })
    }
    #[getter]
    fn n_spatial_orbitals(&self) -> usize {
        with_problem!(&self.inner, p => p.encoding.modes / 2)
    }
    #[getter]
    fn num_particles(&self) -> [usize; 2] {
        with_problem!(&self.inner, p => p.encoding.particles)
    }
    /// Whether the problem is a spinor model: the electron count is the one conserved number.
    #[getter]
    fn spinor(&self) -> bool {
        with_problem!(&self.inner, p => p.total_number)
    }
    #[getter]
    fn reference_qubits(&self) -> Vec<usize> {
        with_problem!(&self.inner, p => {
            let n = p.n_qubits();
            let reference = p.register_reference();
            (0..n)
                .filter(|&q| reference & (1u64 << (n - 1 - q)) != 0)
                .collect()
        })
    }
    #[getter]
    fn mapping(&self) -> String {
        with_problem!(&self.inner, p => p.encoding.mapping.clone())
    }
    #[getter]
    fn momentum(&self) -> Option<MomentumTuple> {
        with_problem!(&self.inner, p => p
            .momentum
            .as_ref()
            .map(|m| (m.mesh, m.orbital_k.clone())))
    }
    #[getter]
    fn point_symmetry(&self) -> Option<PointSymmetryTuple> {
        with_problem!(&self.inner, p => p.point_symmetry.as_ref().map(|s| {
            (
                s.labels.clone(),
                s.characters
                    .iter()
                    .map(|row| row.iter().map(|c| (c.re, c.im)).collect())
                    .collect(),
            )
        }))
    }
    #[getter]
    fn dimension(&self) -> PyResult<usize> {
        Ok(self.register("dimension")?.len())
    }
    /// The Haar dimension of the problem's expressivity (`QuantumProblem::haar_dimension`): the
    /// number sector's, or the restricted or tapered sector's size.
    #[getter]
    fn haar_dimension(&self, py: Python<'_>) -> PyResult<usize> {
        self.detached(py, || with_problem!(&self.inner, p => p.haar_dimension()))
            .map_err(error)
    }
    /// The name of the operator pool the problem was built from (`pool_capabilities` describes it).
    #[getter]
    fn pool_name(&self) -> String {
        with_problem!(&self.inner, p => p.pool_name.clone())
    }
    /// Why no circuit can run the problem's pool (so a circuit profile is skipped), or `None`.
    #[getter]
    fn circuit_unavailable(&self) -> Option<String> {
        with_problem!(&self.inner, p => mandacaru_quantum::pools::circuit_refusal(&p.pool_name))
    }
    #[getter]
    fn pool_labels(&self) -> Vec<String> {
        with_problem!(&self.inner, p => p.pool.iter().map(|g| g.label.clone()).collect())
    }
    /// Every pool commutator `[H, A_k]` as its Pauli terms, all at once: for the independent
    /// checks of small problems. A measured run reads `pool_paulis`, which never holds them all.
    #[getter]
    fn pool_observables(&self, py: Python<'_>) -> PyResult<Vec<Vec<(String, f64, f64)>>> {
        self.detached(py, || {
            with_problem!(&self.inner, p => p
                .pool
                .iter()
                .map(|g| {
                    let operator = p.hamiltonian.commutator(&p.context, &g.operator)?;
                    Ok(operator
                        .labels()
                        .into_iter()
                        .map(|(l, c)| (l, c.re.report(), c.im.report()))
                        .collect())
                })
                .collect::<mandacaru_math::Result<Vec<_>>>())
        })
        .map_err(error)
    }
    /// The distinct Pauli strings of every pool commutator `[H, A_k]` and how many of the
    /// commutators are not zero, found in bounded batches (`quantum::pool_measurement`). With a
    /// `limit` the walk stops as soon as the distinct strings pass it: `labels` is then empty
    /// and `over` holds the strings and generators seen (a lower bound of what the pool needs).
    #[pyo3(signature = (limit=None))]
    fn pool_paulis<'py>(
        &self,
        py: Python<'py>,
        limit: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_quantum::{pool_measurement::batch_bytes, pool_measurement::PoolWalk};
        let (walk, pool_size) = with_problem!(&self.inner, p => self
            .detached(py, || {
                p.pool_paulis_within(batch_bytes(&p.context), limit)
                    .map(|walk| (walk, p.pool.len()))
            })
            .map_err(error)?);
        let out = PyDict::new(py);
        out.set_item("pool_size", pool_size)?;
        // The first fields of the run log's "GRADIENT MEASUREMENT" block, in the order the log
        // prints them: the commutator route when the walk finished, else the shift rule of the
        // factorized energy (the caller adds what only the device knows: bases, jobs, shots).
        let measurement = PyDict::new(py);
        let first_step = "classical (exact at the reference determinant)";
        match walk {
            PoolWalk::Planned(paulis) => {
                measurement.set_item(
                    "scheme",
                    "native commutators [H, A_k], merged QWC measurement bases",
                )?;
                measurement.set_item("first_step", first_step)?;
                measurement.set_item("measured_operators", paulis.measured)?;
                measurement.set_item("strings_per_step", paulis.set.len())?;
                out.set_item("labels", paulis.set.labels())?;
                out.set_item("measured_operators", paulis.measured)?;
                out.set_item("over", py.None())?;
            }
            PoolWalk::Over {
                distinct,
                generators,
            } => {
                measurement.set_item(
                    "scheme",
                    "parameter shift of the leaf-basis energy (two energies per Pauli rotation)",
                )?;
                measurement.set_item("first_step", first_step)?;
                measurement.set_item("pool_size", pool_size)?;
                out.set_item("labels", Vec::<String>::new())?;
                out.set_item("measured_operators", 0)?;
                let over = PyDict::new(py);
                over.set_item("strings", distinct)?;
                over.set_item("generators", generators)?;
                out.set_item("over", over)?;
            }
        }
        out.set_item("measurement", measurement)?;
        Ok(out)
    }
    #[getter]
    fn pool_terms(&self) -> Vec<Vec<(String, f64, f64)>> {
        with_problem!(&self.inner, p => p
            .pool
            .iter()
            .map(|g| {
                g.operator
                    .labels()
                    .into_iter()
                    .map(|(l, c)| (l, c.re.report(), c.im.report()))
                    .collect()
            })
            .collect())
    }
    #[getter]
    fn basis_indices<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, u64>> {
        let basis = self.register("basis_indices")?;
        array(py, &[basis.len()], basis.indices.as_slice().to_vec())
    }
    #[getter]
    fn register_free(&self) -> bool {
        with_problem!(&self.inner, p => p.is_register_free())
    }
    /// The verifier a sampling device reads its bit strings through (`enabled`), or `None`: the
    /// Z2 symmetries of this problem and the signs of its reference determinant, refused by name
    /// on a tapered register (`verification::Verifier::find`).
    fn symmetry_verifier(
        &self,
        py: Python<'_>,
        enabled: bool,
    ) -> PyResult<Option<crate::verification::PyVerifier>> {
        if !enabled {
            return Ok(None);
        }
        let verifier = with_problem!(&self.inner, problem => self
            .detached(py, || mandacaru_quantum::verification::Verifier::find(&problem.context, problem))
            .map_err(error)?);
        Ok(Some(crate::verification::PyVerifier::new(verifier)))
    }
    #[getter]
    fn hamiltonian_terms(&self) -> Vec<(String, f64, f64)> {
        with_problem!(&self.inner, p => p
            .hamiltonian
            .labels()
            .into_iter()
            .map(|(l, c)| (l, c.re.report(), c.im.report()))
            .collect())
    }
    /// The plan that measures the spatial RDMs on a circuit device (`quantum::rdm_measurement`).
    #[pyo3(signature=(limit=None))]
    fn rdm_measurement(&self, py: Python<'_>, limit: Option<usize>) -> PyResult<PyRdmMeasurement> {
        use helpers::RdmPlan;
        use mandacaru_quantum::rdm_measurement::RdmMeasurement;
        let (context, inner) = match &self.inner {
            Problem::Float64(problem) => (
                problem.context.clone(),
                self.detached(py, || RdmMeasurement::of_problem(problem, limit))
                    .map(RdmPlan::Float64),
            ),
            Problem::Float32(problem) => (
                problem.context.clone(),
                self.detached(py, || RdmMeasurement::of_problem(problem, limit))
                    .map(RdmPlan::Float32),
            ),
        };
        Ok(PyRdmMeasurement {
            context,
            inner: inner.map_err(error)?,
        })
    }
    /// The (labels, angles) of the ansatz circuit at `indices` and `parameters`
    /// (`quantum::execution::circuit_rotations`).
    fn circuit(
        &self,
        indices: Vec<usize>,
        parameters: Vec<f64>,
    ) -> PyResult<(Vec<String>, Vec<f64>)> {
        with_problem!(&self.inner, problem => {
            mandacaru_quantum::execution::circuit_rotations(problem, &indices, &entered(&parameters))
                .map_err(error)
        })
    }
    /// The cost of the device Hessian before any job: `(rotations, energy evaluations,
    /// circuits)`, the circuits of a `sampled` device counted in the bases of the energy measured
    /// with its error (`quantum::execution::device_hessian_plan`).
    #[pyo3(signature=(indices,parameters,*,sampled=false))]
    fn device_hessian_plan(
        &self,
        indices: Vec<usize>,
        parameters: Vec<f64>,
        sampled: bool,
    ) -> PyResult<(usize, usize, usize)> {
        with_problem!(&self.inner, problem => {
            mandacaru_quantum::execution::device_hessian_plan(
                problem,
                &indices,
                &entered(&parameters),
                sampled,
            )
            .map_err(error)
        })
    }
    /// The energy, gradient and Hessian measured on the device through `executor` (one call),
    /// and the Z vector of the native truncated solve (`None` under the gradient floor). On a
    /// sampled executor (`executor.shots > 0`) every energy carries its standard error, the
    /// Hessian's eigenvalues are checked against theirs and `z_covariance` is `Cov(z)`
    /// (`quantum::lagrangian::measured_z`).
    #[pyo3(signature=(indices,parameters,executor,*,gradient_floor=None))]
    fn device_hessian<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        parameters: Vec<f64>,
        executor: Py<PyAny>,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.device_hessian_impl(py, indices, parameters, executor, gradient_floor)
    }
    /// The `2 R` shifted circuits `(labels, angles, parameter, coefficient)` whose energies give
    /// `z . g = sum z_parameter coefficient E`.
    fn shifted_circuits(
        &self,
        indices: Vec<usize>,
        parameters: Vec<f64>,
        z: Vec<f64>,
    ) -> PyResult<Vec<(Vec<String>, Vec<f64>, usize, f64)>> {
        // The coefficients are formed in the run's scalar and handed back as Python floats.
        with_problem!(&self.inner, problem => {
            let shifted = mandacaru_quantum::execution::shifted_circuits(
                problem,
                &indices,
                &entered(&parameters),
                &entered(&z),
            )
            .map_err(error)?;
            Ok(shifted
                .into_iter()
                .map(|(labels, angles, k, c)| (labels, angles, k, c.report()))
                .collect())
        })
    }
    #[pyo3(signature=(state,*,two_body=true))]
    fn rdms<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'py, PyAny>,
        two_body: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>)> {
        let input = input_state(self.inner.context(), self.inner.precision(), state)?;
        let (one, two, n) = self
            .detached(py, || {
                with_state!(&self.inner, input, p, values => p.rdms(values, two_body).map(|rdms| {
                    (
                        AnyComplex::from(rdms.one.as_slice().to_vec()),
                        rdms.two.map(|two| AnyComplex::from(two.as_slice().to_vec())),
                        p.encoding.modes,
                    )
                }))
            })
            .map_err(error)?;
        Ok((
            one.array(py, &[n, n])?,
            two.map(|two| two.array(py, &[n, n, n, n])).transpose()?,
        ))
    }
    /// Total spin expectation `<psi | S^2 | psi> / <psi | psi>` on a spin-blocked fermionic state.
    fn spin_squared(&self, py: Python<'_>, state: &Bound<'_, PyAny>) -> PyResult<f64> {
        let input = input_state(self.inner.context(), self.inner.precision(), state)?;
        self.detached(py, || {
            with_state!(&self.inner, input, p, values => p.spin_squared(values).map(|s| s.report()))
        })
        .map_err(error)
    }
    /// Exact diagonal second derivatives `<psi | [[H, G_i], G_i] | psi>` for every pool generator.
    fn pool_curvatures<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'_, PyAny>,
    ) -> PyResult<Array<'py, f64>> {
        let input = input_state(self.inner.context(), self.inner.precision(), state)?;
        let values = self
            .detached(py, || {
                with_state!(&self.inner, input, p, values => p
                    .pool_curvatures_of(values)
                    .map(|v| reported(&v)))
            })
            .map_err(error)?;
        array(py, &[values.len()], values)
    }
    /// Spin-summed spatial transition density matrices `(<bra | E_pq | ket>, ...)` of two states.
    fn transition_rdms<'py>(
        &self,
        py: Python<'py>,
        bra: &Bound<'py, PyAny>,
        ket: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let bra_in = input_state(self.inner.context(), self.inner.precision(), bra)?;
        let ket_in = input_state(self.inner.context(), self.inner.precision(), ket)?;
        let (one, two, m) = self
            .detached(py, || match (&self.inner, bra_in, ket_in) {
                (Problem::Float64(p), Input::Float64(b, _), Input::Float64(k, _)) => {
                    p.transition_rdms(&b, &k).map(|rdms| {
                        (
                            AnyComplex::from(rdms.one.as_slice().to_vec()),
                            AnyComplex::from(rdms.two.as_slice().to_vec()),
                            rdms.m,
                        )
                    })
                }
                (Problem::Float32(p), Input::Float32(b, _), Input::Float32(k, _)) => {
                    p.transition_rdms(&b, &k).map(|rdms| {
                        (
                            AnyComplex::from(rdms.one.as_slice().to_vec()),
                            AnyComplex::from(rdms.two.as_slice().to_vec()),
                            rdms.m,
                        )
                    })
                }
                _ => Err(mandacaru_math::Error::Invalid(
                    "transition_rdms requires bra and ket of matching precision".into(),
                )),
            })
            .map_err(error)?;
        Ok((one.array(py, &[m, m])?, two.array(py, &[m, m, m, m])?))
    }
    #[getter]
    fn precision(&self) -> &'static str {
        self.inner.precision().name()
    }
    #[pyo3(signature=(parameters,*,trotter=false,indices=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        parameters: Vec<f64>,
        trotter: bool,
        indices: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (energy, gradient, state) = self
            .detached(py, || {
                with_problem!(&self.inner, p => {
                    let indices = indices.unwrap_or_else(|| screenable(p));
                    p.evaluate(&indices, &entered(&parameters), trotter).map(|value| {
                        (
                            value.energy.report(),
                            reported(&value.gradient),
                            AnyState::from(value.state),
                        )
                    })
                })
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energy_ha", energy)?;
        out.set_item("gradient", array(py, &[gradient.len()], gradient)?)?;
        let length = state.len();
        out.set_item("state", state.array(py, &[length])?)?;
        Ok(out)
    }
    #[pyo3(signature=(*,adapt=false,trotter=false,quenching=true,tetris=false,prune=false,max_growth=50,gradient_tolerance=Some(1e-7),energy_tolerance=None,max_iterations=300,max_evaluations=5000,tolerance=Some(1e-9),track_best=true,initial_parameters=None,initial_indices=None,initial_hessian=None,optimizer="BFGS",resume=None,callback=None,executor=None,checkpoint_path=None,checkpoint_every=0))]
    #[allow(clippy::too_many_arguments)]
    fn solve<'py>(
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
        resume: Option<&super::persistence::PySnapshot>,
        callback: Option<Py<PyAny>>,
        executor: Option<Py<PyAny>>,
        checkpoint_path: Option<String>,
        checkpoint_every: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.solve_impl(
            py,
            adapt,
            trotter,
            quenching,
            tetris,
            prune,
            max_growth,
            gradient_tolerance,
            energy_tolerance,
            max_iterations,
            max_evaluations,
            tolerance,
            track_best,
            initial_parameters,
            initial_indices,
            initial_hessian,
            optimizer,
            resume,
            callback,
            executor,
            checkpoint_path,
            checkpoint_every,
        )
    }
}

impl PyQuantumProblem {
    /// Runs `f` detached from the GIL on the problem's own pool (`cancel::on_pool`).
    fn detached<T: Send>(&self, py: Python<'_>, f: impl FnOnce() -> T + Send) -> T {
        py.detach(crate::cancel::pooled(self.inner.context(), f))
    }
    /// The state-vector register, refusing by name when the problem is register-free.
    fn register(&self, what: &str) -> PyResult<&Basis> {
        with_problem!(&self.inner, p => p.register(what)).map_err(error)
    }
}
/// The states of `rows` rows of a sector, each expanded to the whole register of `n` amplitudes.
fn expand_rows<T: Scalar>(
    problem: &QuantumProblem<T>,
    values: &[Complex<T>],
    rows: usize,
    n: usize,
) -> mandacaru_math::Result<State<T>> {
    let ctx = &problem.context;
    let basis = problem.register("expand_state")?;
    let dimension = basis.len();
    let mut out = ctx.allocate::<Complex<T>>(mandacaru_math::product(&[rows, n])?)?;
    for row in 0..rows {
        let expanded = basis.expand_state(ctx, &values[row * dimension..(row + 1) * dimension])?;
        out.as_mut_slice()[row * n..(row + 1) * n].copy_from_slice(expanded.as_slice());
    }
    Ok(State::new(out))
}
