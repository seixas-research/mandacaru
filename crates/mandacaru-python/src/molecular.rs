//! Python/ASE boundary for the Python-independent molecular engine.
use super::excitations::{excited_gradient, snapshot_excited, Excited, PyExcitedStateTarget};
use super::quantum::{PyOperator, PyQuantumProblem};
use super::{array, copy, error, Array, PySpatialGrid};
use held::typed_model;
use mandacaru_algebra::Scalar;
use mandacaru_algebra::{Basis, Encoding};
use mandacaru_core::persistence::ModelDocument;
use mandacaru_math::{Context, Real, C64};
use mandacaru_models::spin::SpinRep;
use mandacaru_molecular::real::MolecularReal;
use mandacaru_molecular::{
    transform::Model, MeanField, MolecularIntegrals, ProjectionGroup, ScfOptions,
};
use mandacaru_quantum::model::{Measurement, ProblemOptions};
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::QuantumProblem;
use num_complex::Complex;
use numpy::{Complex64, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::sync::Arc;

pub(crate) type VariationalAnsatz<T> = (Vec<usize>, Vec<T>, mandacaru_math::Reservation);
pub(crate) type VariationalInputs<T> = (
    Vec<Complex<T>>,
    mandacaru_math::Reservation,
    Option<VariationalAnsatz<T>>,
    mandacaru_quantum::lagrangian::Options,
);
/// A device reading of either precision, as the caller holds it.
#[derive(FromPyObject)]
enum DeviceArray<'py> {
    Float32(PyReadonlyArray1<'py, f32>),
    Float64(PyReadonlyArray1<'py, f64>),
}
/// The covariance of the Z vector, of either precision.
#[derive(FromPyObject)]
enum DeviceMatrix<'py> {
    Float32(PyReadonlyArray2<'py, f32>),
    Float64(PyReadonlyArray2<'py, f64>),
}
/// The owned copy of one of them, with the reservation that accounts for it (held, never read).
enum DeviceNumbers {
    Float32(Vec<f32>, #[allow(dead_code)] mandacaru_math::Reservation),
    Float64(Vec<f64>, #[allow(dead_code)] mandacaru_math::Reservation),
}
impl DeviceNumbers {
    fn len(&self) -> usize {
        match self {
            Self::Float32(v, _) => v.len(),
            Self::Float64(v, _) => v.len(),
        }
    }
    /// The numbers in the scalar of the calculation (the identity where it is theirs).
    fn numbers<R: MolecularReal>(&self) -> Vec<R> {
        match self {
            Self::Float32(v, _) => v.iter().map(|&x| R::from_stored(x)).collect(),
            Self::Float64(v, _) => v.iter().map(|&x| R::from_stored(x)).collect(),
        }
    }
}
impl DeviceArray<'_> {
    fn copy(&self, ctx: &Context) -> PyResult<DeviceNumbers> {
        Ok(match self {
            Self::Float32(a) => {
                let (v, held) = copy(ctx, a)?;
                DeviceNumbers::Float32(v, held)
            }
            Self::Float64(a) => {
                let (v, held) = copy(ctx, a)?;
                DeviceNumbers::Float64(v, held)
            }
        })
    }
}
impl DeviceMatrix<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Float32(a) => a.shape(),
            Self::Float64(a) => a.shape(),
        }
    }
    fn copy(&self, ctx: &Context) -> PyResult<DeviceNumbers> {
        Ok(match self {
            Self::Float32(a) => {
                let (v, held) = copy(ctx, a)?;
                DeviceNumbers::Float32(v, held)
            }
            Self::Float64(a) => {
                let (v, held) = copy(ctx, a)?;
                DeviceNumbers::Float64(v, held)
            }
        })
    }
}
type ShiftedDeviceDensity<'py> = (
    usize,
    f64,
    DeviceArray<'py>,
    DeviceArray<'py>,
    Option<DeviceArray<'py>>,
    Option<DeviceArray<'py>>,
);
type BlochMomentumSpec = ([usize; 3], Vec<[i64; 3]>);
type BlochModelOut = (PyModel, [usize; 3], Vec<[i64; 3]>);
type PointSymmetryTuple = (Vec<String>, Vec<Vec<(f64, f64)>>);

/// The `embedding` option of a calculation (the entry of its options `options`; `None` when it is
/// not given), validated, with its defaults filled in. `quantum` says whether the method is a
/// quantum one; the embedding builds the Hamiltonian itself, so a Hamiltonian, an active space or
/// particle counts supplied beside it are refused.
#[pyfunction]
pub fn embedding_spec<'py>(
    options: &Bound<'py, PyDict>,
    quantum: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(embedding) = options.get_item("embedding")?.filter(|e| !e.is_none()) else {
        return Ok(None);
    };
    if !quantum {
        return Err(PyValueError::new_err(
            "embedding applies to the quantum methods: the active subsystem is solved by the \
             variational solver",
        ));
    }
    for name in mandacaru_engine::embedding::SUPPLIED_HAMILTONIAN {
        if options.get_item(name)?.is_some_and(|v| !v.is_none()) {
            return Err(PyValueError::new_err(
                "embedding builds the Hamiltonian of the active subsystem: it cannot be combined with \
                 active_space, hamiltonian, load_hamiltonian, native_model, n_spatial_orbitals or \
                 num_particles",
            ));
        }
    }
    let spec = mandacaru_molecular::embedding::EmbeddingSpec::parse(&crate::request::json_text(
        &embedding,
    )?)
    .map_err(error)?;
    crate::request::json_value(options.py(), &spec.describe().to_string()).map(Some)
}

/// The bibliography keys of a validated `embedding` option (a dict; none for `None`).
#[pyfunction]
pub fn embedding_citations(embedding: &Bound<'_, PyAny>) -> PyResult<Vec<&'static str>> {
    if embedding.is_none() {
        return Ok(Vec::new());
    }
    mandacaru_molecular::embedding::EmbeddingSpec::parse(&crate::request::json_text(embedding)?)
        .map(|spec| spec.citations())
        .map_err(error)
}

/// Record the final `energies` (Hartree) of the candidates of an embedded open shell in its
/// diagnostics (`"energy"` of each entry of `"candidates"`) and mark the lowest one as selected;
/// returns its position.
#[pyfunction]
pub fn embedding_select(diagnostics: &Bound<'_, PyDict>, energies: Vec<f64>) -> PyResult<usize> {
    let winner = mandacaru_engine::embedding::lowest(&energies)
        .ok_or_else(|| PyValueError::new_err("no candidate was run"))?;
    let candidates = diagnostics
        .get_item("candidates")?
        .ok_or_else(|| PyValueError::new_err("the embedding diagnostics hold no candidates"))?;
    for (index, energy) in energies.iter().enumerate() {
        let entry = candidates.get_item(index)?;
        entry.set_item("energy", energy)?;
        if index == winner {
            entry.set_item("selected", true)?;
        }
    }
    Ok(winner)
}

fn matrix<'py, R>(
    py: Python<'py>,
    value: &nalgebra::DMatrix<Complex<R>>,
) -> PyResult<Array<'py, Complex<R>>>
where
    R: Copy,
    Complex<R>: numpy::Element,
{
    array(
        py,
        &[value.nrows(), value.ncols()],
        (0..value.nrows())
            .flat_map(|i| (0..value.ncols()).map(move |j| value[(i, j)]))
            .collect(),
    )
}
/// Whether a resolved basis specification (JSON) is the all-electron `NAO` one.
pub(crate) fn is_all_electron(basis_spec: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(basis_spec)
        .ok()
        .and_then(|v| v.get("name").and_then(|n| n.as_str()).map(|s| s == "NAO"))
        .unwrap_or(false)
}

mod held;
mod integrals;
mod model;
mod single;
pub(crate) use held::{
    precisions_differ, with_held, with_held_model, with_held_problem, with_molecule, with_source,
    Native,
};
pub use held::{Held, Molecule, Source};
pub(crate) use integrals::sampled_grid;
pub use integrals::PyIntegrals;
pub use model::PyModel;
pub use single::{PyIntegralsF32, PyMeanFieldF32};

#[pyclass(name = "MolecularHandover", module = "mandacaru._native", frozen)]
pub struct PyHandover {
    inner: HandoverIn,
}

/// A captured handover at the precision of the problem it was captured from.
enum HandoverIn {
    Float64(mandacaru_quantum::transfer::Handover<f64>),
    Float32(mandacaru_quantum::transfer::Handover<f32>),
}

/// The handover of the angles `parameters` (and the Hessian) of `problem`, the numbers rounded
/// once into the run's type.
fn capture_in<T: Scalar>(
    py: Python<'_>,
    held: &Held,
    model: &PyModel,
    problem: &mandacaru_quantum::QuantumProblem<T>,
    indices: &[usize],
    parameters: &[f64],
    hessian: Option<Vec<f64>>,
) -> PyResult<mandacaru_quantum::transfer::Handover<T>> {
    use mandacaru_quantum::transfer::{self, Frame};
    let parameters = crate::quantum::entered::<T>(parameters);
    let hessian = hessian.map(|h| crate::quantum::entered::<T>(&h));
    with_held_model!(held, &model.source, (R, integrals, reference, source) => py
        .detach(crate::cancel::pooled(&integrals.context, || {
            transfer::capture(
                Frame {
                    integrals,
                    reference,
                    model: source,
                    problem,
                },
                indices,
                &parameters,
            )
            .and_then(|handover| match hessian {
                Some(h) => handover.with_hessian(h),
                None => Ok(handover),
            })
        }))
        .map_err(error))
}

/// The seed `previous` (of any precision) gives the frame of `problem`, as the dict the interface
/// returns: the angles as Python floats and the Hessian as an array of the problem's precision
/// (`float32` at float32), as every other Hessian leaves the binding.
fn carry_in<'py, T: Scalar + numpy::Element, P: Scalar>(
    py: Python<'py>,
    held: &Held,
    previous: &mandacaru_quantum::transfer::Handover<P>,
    model: &PyModel,
    problem: &mandacaru_quantum::QuantumProblem<T>,
    threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_quantum::transfer::{self, Frame};
    let seed = with_held_model!(held, &model.source, (R, integrals, reference, source) => py
        .detach(crate::cancel::pooled(&integrals.context, || {
            transfer::carry(
                previous,
                Frame {
                    integrals,
                    reference,
                    model: source,
                    problem,
                },
                threshold,
            )
        }))
        .map_err(error))?;
    let out = PyDict::new(py);
    let carried = seed.indices.len();
    out.set_item("indices", seed.indices)?;
    out.set_item("parameters", crate::quantum::reported(&seed.parameters))?;
    out.set_item(
        "hessian",
        match seed.hessian {
            Some(h) => Some(array(py, &[carried, carried], h)?),
            None => None,
        },
    )?;
    out.set_item("accepted", seed.accepted)?;
    out.set_item("confidence", seed.confidence)?;
    out.set_item("reason", seed.reason)?;
    out.set_item("incompatible", seed.incompatible)?;
    Ok(out)
}

#[pyclass(name = "MeanField", module = "mandacaru._native", frozen)]
pub struct PyMeanField {
    /// The converged state and the integrals it ran on, at the precision of the calculation.
    pub(crate) held: Held,
    /// The excited state of an `excited_state=` request: its energy and gradient are the
    /// snapshot's and `gradient()`'s; the excitations of `get_excitations` stay the reference's.
    pub(crate) excited: Option<Arc<Excited>>,
}
/// The force-grade polish of a quantum force (`quantum::response::Gradient::polish`): `None`
/// without an ansatz (the state is taken as stationary), else `{"status": ...}` with the numbers
/// of the polish when it ran. The force, its `energy_ha` and the stationarity block belong to the
/// polished state.
fn polish_dict<'py>(
    py: Python<'py>,
    polish: &Option<mandacaru_quantum::lagrangian::Polish>,
    polish_skipped: Option<mandacaru_quantum::lagrangian::Skip>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    use mandacaru_quantum::lagrangian::Skip;
    let out = PyDict::new(py);
    match (polish, polish_skipped) {
        (Some(polish), _) => {
            out.set_item(
                "status",
                if polish.kept {
                    "polished"
                } else {
                    "continued, not improved: the held state is kept"
                },
            )?;
            out.set_item("gradient_before", polish.gradient_before)?;
            out.set_item("gradient_after", polish.gradient_after)?;
            out.set_item("max_gradient_after", polish.max_gradient_after)?;
            out.set_item("energy_change", polish.energy_change)?;
            out.set_item("ensemble_change", polish.ensemble_change)?;
            out.set_item("distance", polish.distance)?;
            out.set_item("steps", polish.steps)?;
            out.set_item("evaluations", polish.evaluations)?;
            out.set_item("converged", polish.converged)?;
            out.set_item("message", polish.message.as_str())?;
        }
        (None, Some(skip)) => out.set_item(
            "status",
            match skip {
                Skip::Off => "off",
                Skip::Stationary => "not needed: the parameter gradient is within its floor",
                Skip::ForceGrade => "not needed: the parameter gradient is force-grade",
                Skip::Displaced => "displaced, not polished",
            },
        )?,
        (None, None) => return Ok(None),
    }
    Ok(Some(out))
}

pub(crate) fn write_stationarity<'py>(
    out: &Bound<'py, PyDict>,
    stationarity: &mandacaru_quantum::response::Stationarity,
) -> PyResult<()> {
    use mandacaru_quantum::response::Stationarity;
    match stationarity {
        Stationarity::Assumed => {
            out.set_item("stationarity", "assumed")?;
        }
        Stationarity::Stationary { gradient_norm } => {
            out.set_item("stationarity", "stationary")?;
            out.set_item("parameter_gradient_norm", gradient_norm)?;
        }
        Stationarity::Lagrangian {
            gradient_norm,
            z_norm,
            solve,
        } => {
            out.set_item("stationarity", "lagrangian")?;
            out.set_item("parameter_gradient_norm", gradient_norm)?;
            out.set_item("z_vector_norm", z_norm)?;
            out.set_item("hessian_parameters", solve.parameters)?;
            out.set_item("z_vector_gradient_evaluations", solve.gradient_evaluations)?;
            out.set_item("hessian_exact", solve.exact)?;
            out.set_item("hessian_hamiltonian_actions", solve.hamiltonian_actions)?;
            out.set_item("hessian_noise", solve.noise)?;
            out.set_item("hessian_cutoff", solve.cutoff)?;
            out.set_item("hessian_lowest_curvature", solve.lowest)?;
            out.set_item("hessian_highest_curvature", solve.highest)?;
            out.set_item("hessian_smallest_kept_curvature", solve.smallest_kept)?;
            out.set_item("z_vector_dropped", solve.dropped)?;
            out.set_item("z_vector_dropped_gradient_norm", solve.dropped_gradient)?;
            out.set_item("z_vector_neglected_scale", solve.neglected_scale)?;
        }
    }
    Ok(())
}

fn quantum_gradient_dict<'py, R: mandacaru_molecular::real::MolecularReal + numpy::Element>(
    py: Python<'py>,
    response: mandacaru_quantum::response::Gradient<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    // One row per atom of the result: a PAW-LCAO supercell's force is per primitive atom.
    let shape = [response.gradient.as_slice().len() / 3, 3];
    out.set_item(
        "gradient",
        array(py, &shape, response.gradient.as_slice().to_vec())?,
    )?;
    out.set_item("energy_ha", response.energy)?;
    out.set_item("directions", response.directions)?;
    out.set_item("scheme", response.scheme)?;
    out.set_item("orbital_response", "CPHF-and-natural-orbital-Lagrangian")?;
    out.set_item("reference_stationarity", response.reference_stationarity)?;
    out.set_item("cphf_residual", response.cphf_residual)?;
    out.set_item("coulomb_forms", response.forms)?;
    out.set_item(
        "polish",
        polish_dict(py, &response.polish, response.polish_skipped)?,
    )?;
    if let Some(polish) = &response.polish {
        out.set_item("polish_clause", polish.clause())?;
    }
    write_stationarity(&out, &response.stationarity)?;
    Ok(out)
}

fn quantum_stress_dict<'py, R: mandacaru_molecular::real::MolecularReal + numpy::Element>(
    py: Python<'py>,
    response: mandacaru_quantum::response::Stress<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("sigma", array(py, &[6], response.sigma.to_vec())?)?;
    out.set_item(
        "gradient",
        array(
            py,
            &[3, 3],
            response.gradient.into_iter().flatten().collect(),
        )?,
    )?;
    out.set_item("volume_bohr3", response.volume.report())?;
    out.set_item("energy_ha", response.energy)?;
    out.set_item("scheme", response.scheme)?;
    out.set_item("orbital_response", "CPHF-and-natural-orbital-Lagrangian")?;
    out.set_item("reference_stationarity", response.reference_stationarity)?;
    out.set_item("cphf_residual", response.cphf_residual)?;
    out.set_item("coulomb_forms", response.forms)?;
    out.set_item(
        "polish",
        polish_dict(py, &response.polish, response.polish_skipped)?,
    )?;
    if let Some(polish) = &response.polish {
        out.set_item("polish_clause", polish.clause())?;
    }
    write_stationarity(&out, &response.stationarity)?;
    Ok(out)
}

/// The state of a variational calculation in the precision of its problem: a state of that
/// precision is copied, a state of the other one (complex64 or complex128) is rounded once into it.
fn copy_complex_state<'py, T: Scalar>(
    ctx: &mandacaru_math::Context,
    state: &Bound<'py, PyAny>,
) -> PyResult<(Vec<Complex<T>>, mandacaru_math::Reservation)>
where
    Complex<T>: numpy::Element,
{
    if let Ok(arr) = state.extract::<PyReadonlyArray1<'py, Complex<T>>>() {
        return copy(ctx, &arr);
    }
    let rounded = |parts: Vec<(f64, f64)>| -> PyResult<_> {
        let reservation = ctx
            .reserve(parts.len() * std::mem::size_of::<Complex<T>>())
            .map_err(error)?;
        let values = parts
            .into_iter()
            .map(|(re, im)| Complex::new(T::constant(re), T::constant(im)))
            .collect();
        Ok((values, reservation))
    };
    if let Ok(arr) = state.extract::<PyReadonlyArray1<'py, numpy::Complex32>>() {
        let slice = arr
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        rounded(
            slice
                .iter()
                .map(|v| (f64::from(v.re), f64::from(v.im)))
                .collect(),
        )
    } else if let Ok(arr) = state.extract::<PyReadonlyArray1<'py, C64>>() {
        let slice = arr
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        rounded(slice.iter().map(|v| (v.re, v.im)).collect())
    } else {
        Err(PyValueError::new_err(
            "state must be a one-dimensional complex64 or complex128 array",
        ))
    }
}

pub(crate) fn prepare_variational_inputs<'py, T: Scalar>(
    context: &Context,
    _problem: &QuantumProblem<T>,
    state: &Bound<'py, PyAny>,
    indices: &Option<Vec<usize>>,
    parameters: &Option<PyReadonlyArray1<'py, f64>>,
    gradient_floor: Option<f64>,
) -> PyResult<VariationalInputs<T>>
where
    Complex<T>: numpy::Element,
{
    let (values, mem) = copy_complex_state::<T>(context, state)?;
    let ansatz_inputs = match (indices, parameters) {
        (Some(indices), Some(parameters)) => {
            let (copied, memory) = copy(context, parameters)?;
            Some((indices.clone(), crate::quantum::entered::<T>(&copied), memory))
        }
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "the Lagrangian force correction needs both the operator indices and the parameters of the optimized ansatz",
            ))
        }
    };
    let mut lagrangian = mandacaru_quantum::lagrangian::Options::default();
    if let Some(floor) = gradient_floor {
        lagrangian.floor = floor;
    }
    Ok((values, mem, ansatz_inputs, lagrangian))
}

#[pymethods]
impl PyMeanField {
    #[pyo3(signature=(model,problem,indices,parameters,hessian=None))]
    fn capture_transfer(
        &self,
        py: Python<'_>,
        model: &PyModel,
        problem: &PyQuantumProblem,
        indices: Vec<usize>,
        parameters: Vec<f64>,
        hessian: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyHandover> {
        use crate::quantum::Problem;
        let hessian = crate::arrays::hessian_in(hessian)?;
        let inner = match &problem.inner {
            Problem::Float64(p) => HandoverIn::Float64(capture_in(
                py,
                &self.held,
                model,
                p,
                &indices,
                &parameters,
                hessian,
            )?),
            Problem::Float32(p) => HandoverIn::Float32(capture_in(
                py,
                &self.held,
                model,
                p,
                &indices,
                &parameters,
                hessian,
            )?),
        };
        Ok(PyHandover { inner })
    }
    #[pyo3(signature=(previous,model,problem,*,threshold=0.9))]
    fn transfer_from<'py>(
        &self,
        py: Python<'py>,
        previous: &PyHandover,
        model: &PyModel,
        problem: &PyQuantumProblem,
        threshold: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        use crate::quantum::Problem;
        match (&previous.inner, &problem.inner) {
            (HandoverIn::Float64(h), Problem::Float64(p)) => {
                carry_in(py, &self.held, h, model, p, threshold)
            }
            (HandoverIn::Float64(h), Problem::Float32(p)) => {
                carry_in(py, &self.held, h, model, p, threshold)
            }
            (HandoverIn::Float32(h), Problem::Float64(p)) => {
                carry_in(py, &self.held, h, model, p, threshold)
            }
            (HandoverIn::Float32(h), Problem::Float32(p)) => {
                carry_in(py, &self.held, h, model, p, threshold)
            }
        }
    }

    #[pyo3(signature=(problem,model,state,*,internal=false,indices=None,parameters=None,product_form=false,gradient_floor=None))]
    #[allow(clippy::too_many_arguments)]
    fn quantum_gradient<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        state: Bound<'py, PyAny>,
        internal: bool,
        indices: Option<Vec<usize>>,
        parameters: Option<PyReadonlyArray1<'py, f64>>,
        product_form: bool,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_held_problem!(&self.held, &model.source, &problem.inner, (R, integrals, state_of, source, problem_f64) => {
        let (values, _memory, ansatz_inputs, lagrangian) = prepare_variational_inputs(
            self.held.context(),
            problem_f64,
            &state,
            &indices,
            &parameters,
            gradient_floor,
        )?;
        let ansatz =
            ansatz_inputs
                .as_ref()
                .map(|(idx, theta, _)| mandacaru_quantum::lagrangian::Ansatz {
                    indices: idx,
                    parameters: theta.as_slice(),
                    product_form,
                });
        {
        let response = py
            .detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_quantum::response::gradient(
                    integrals,
                    state_of,
                    source,
                    problem_f64,
                    values.as_slice(),
                    &mandacaru_quantum::response::Options {
                        ansatz,
                        lagrangian,
                        internal,
                    },
                )
            }))
            .map_err(error)?;
        quantum_gradient_dict(py, response)
        }
        })
    }

    #[pyo3(signature=(problem,model,state,*,indices=None,parameters=None,product_form=false,gradient_floor=None))]
    #[allow(clippy::too_many_arguments)]
    fn quantum_stress<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        state: Bound<'py, PyAny>,
        indices: Option<Vec<usize>>,
        parameters: Option<PyReadonlyArray1<'py, f64>>,
        product_form: bool,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_held_problem!(&self.held, &model.source, &problem.inner, (R, integrals, state_of, source, problem_f64) => {
        let (values, _memory, ansatz_inputs, lagrangian) = prepare_variational_inputs(
            self.held.context(),
            problem_f64,
            &state,
            &indices,
            &parameters,
            gradient_floor,
        )?;
        let ansatz =
            ansatz_inputs
                .as_ref()
                .map(|(idx, theta, _)| mandacaru_quantum::lagrangian::Ansatz {
                    indices: idx,
                    parameters: theta.as_slice(),
                    product_form,
                });
        {
        let response = py
            .detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_quantum::response::stress(
                    integrals,
                    state_of,
                    source,
                    problem_f64,
                    values.as_slice(),
                    &mandacaru_quantum::response::Options {
                        ansatz,
                        lagrangian,
                        internal: false,
                    },
                )
            }))
            .map_err(error)?;
        quantum_stress_dict(py, response)
        }
        })
    }

    #[pyo3(signature=(problem,model,weights,eigenstate,*,internal=false,indices=None,parameters=None,product_form=false,gradient_floor=None))]
    #[allow(clippy::too_many_arguments)]
    fn quantum_subspace_gradient<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        weights: Vec<f64>,
        eigenstate: Bound<'py, PyAny>,
        internal: bool,
        indices: Option<Vec<usize>>,
        parameters: Option<PyReadonlyArray1<'py, f64>>,
        product_form: bool,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_held_problem!(&self.held, &model.source, &problem.inner, (R, integrals, state_of, source, problem_f64) => {
        let (values, _memory, ansatz_inputs, lagrangian) = prepare_variational_inputs(
            self.held.context(),
            problem_f64,
            &eigenstate,
            &indices,
            &parameters,
            gradient_floor,
        )?;
        let ansatz =
            ansatz_inputs
                .as_ref()
                .map(|(idx, theta, _)| mandacaru_quantum::lagrangian::Ansatz {
                    indices: idx,
                    parameters: theta.as_slice(),
                    product_form,
                });
        {
        let response = py
            .detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_quantum::response::subspace_gradient(
                    integrals,
                    state_of,
                    source,
                    problem_f64,
                    values.as_slice(),
                    &mandacaru_quantum::response::SubspaceOptions {
                        weights: &weights,
                        ansatz,
                        lagrangian,
                        internal,
                    },
                )
            }))
            .map_err(error)?;
        quantum_gradient_dict(py, response)
        }
        })
    }

    #[pyo3(signature=(problem,model,weights,eigenstate,*,indices=None,parameters=None,product_form=false,gradient_floor=None))]
    #[allow(clippy::too_many_arguments)]
    fn quantum_subspace_stress<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        weights: Vec<f64>,
        eigenstate: Bound<'py, PyAny>,
        indices: Option<Vec<usize>>,
        parameters: Option<PyReadonlyArray1<'py, f64>>,
        product_form: bool,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_held_problem!(&self.held, &model.source, &problem.inner, (R, integrals, state_of, source, problem_f64) => {
        let (values, _memory, ansatz_inputs, lagrangian) = prepare_variational_inputs(
            self.held.context(),
            problem_f64,
            &eigenstate,
            &indices,
            &parameters,
            gradient_floor,
        )?;
        let ansatz =
            ansatz_inputs
                .as_ref()
                .map(|(idx, theta, _)| mandacaru_quantum::lagrangian::Ansatz {
                    indices: idx,
                    parameters: theta.as_slice(),
                    product_form,
                });
        {
        let response = py
            .detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_quantum::response::subspace_stress(
                    integrals,
                    state_of,
                    source,
                    problem_f64,
                    values.as_slice(),
                    &mandacaru_quantum::response::SubspaceOptions {
                        weights: &weights,
                        ansatz,
                        lagrangian,
                        internal: false,
                    },
                )
            }))
            .map_err(error)?;
        quantum_stress_dict(py, response)
        }
        })
    }
    /// The analytic force of density matrices measured on a device (flattened `m^2` and `m^4`,
    /// with their standard errors) and of the shifted circuits `(parameter, coefficient, one,
    /// two, one_error, two_error)` that carry the Z-vector correction of `z` (with its covariance
    /// `z_covariance`, `n x n`, on a sampled device); the statistical error is propagated
    /// exactly (`quantum::response::device_gradient`).
    #[pyo3(signature=(model,one,two,one_error=None,two_error=None,*,z=None,z_covariance=None,shifted=Vec::new(),internal=false))]
    #[allow(clippy::too_many_arguments)]
    fn device_gradient<'py>(
        &self,
        py: Python<'py>,
        model: &PyModel,
        one: DeviceArray<'py>,
        two: DeviceArray<'py>,
        one_error: Option<DeviceArray<'py>>,
        two_error: Option<DeviceArray<'py>>,
        z: Option<DeviceArray<'py>>,
        z_covariance: Option<DeviceMatrix<'py>>,
        shifted: Vec<ShiftedDeviceDensity<'py>>,
        internal: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_quantum::{
            response::device_gradient, response::DeviceCorrection, response::MeasuredDensities,
        };
        let ctx = self.held.context();
        let take = |a: &DeviceArray<'py>| a.copy(ctx);
        let take_optional =
            |a: &Option<DeviceArray<'py>>| a.as_ref().map(|a| a.copy(ctx)).transpose();
        let base = (
            take(&one)?,
            take(&two)?,
            take_optional(&one_error)?,
            take_optional(&two_error)?,
        );
        let mut copies = Vec::with_capacity(shifted.len());
        for (parameter, coefficient, one, two, one_error, two_error) in &shifted {
            copies.push((
                *parameter,
                *coefficient,
                take(one)?,
                take(two)?,
                take_optional(one_error)?,
                take_optional(two_error)?,
            ));
        }
        if z.is_none() && (!shifted.is_empty() || z_covariance.is_some()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "shifted circuits and a Z-vector covariance need the Z vector z",
            ));
        }
        let z = z.as_ref().map(take).transpose()?;
        let parameters = z.as_ref().map_or(0, DeviceNumbers::len);
        let z_covariance = match &z_covariance {
            None => None,
            Some(cov) => {
                if cov.shape() != [parameters, parameters] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "z_covariance must be n x n, n the length of z",
                    ));
                }
                Some(cov.copy(ctx)?)
            }
        };
        type Owned = DeviceNumbers;
        // The readings arrive in the run's scalar (float64 arrays are rounded once into it).
        with_held_model!(&self.held, &model.source, (R, integrals, state_of, source) => {
        let round = |o: &Owned| -> Vec<R> { o.numbers::<R>() };
        let round_optional = |o: &Option<Owned>| o.as_ref().map(round);
        let base = (round(&base.0), round(&base.1), round_optional(&base.2), round_optional(&base.3));
        let copies: Vec<_> = copies
            .iter()
            .map(|(k, c, o, t, oe, te)| {
                (*k, R::constant(*c), round(o), round(t), round_optional(oe), round_optional(te))
            })
            .collect();
        fn view<'a, R>(
            one: &'a [R],
            two: &'a [R],
            one_error: &'a Option<Vec<R>>,
            two_error: &'a Option<Vec<R>>,
        ) -> MeasuredDensities<'a, R> {
            MeasuredDensities {
                one,
                two,
                one_error: one_error.as_deref(),
                two_error: two_error.as_deref(),
            }
        }
        let base_view = view(&base.0, &base.1, &base.2, &base.3);
        let z = z.as_ref().map(round);
        let z_covariance = z_covariance.as_ref().map(round);
        let correction = z.as_ref().map(|z| DeviceCorrection {
            z,
            z_covariance: z_covariance.as_deref(),
            shifted: copies
                .iter()
                .map(|(k, c, o, t, oe, te)| (*k, *c, view(o, t, oe, te)))
                .collect(),
        });
        let result = py
            .detach(crate::cancel::pooled(&integrals.context, || {
                device_gradient(
                    integrals,
                    state_of,
                    source,
                    &base_view,
                    correction.as_ref(),
                    internal,
                )
            }))
            .map_err(error)?;
        let out = PyDict::new(py);
        // One row per atom of the result: a PAW-LCAO supercell's force is per primitive atom.
        let shape = [result.gradient.as_slice().len() / 3, 3];
        out.set_item(
            "gradient",
            array(py, &shape, result.gradient.as_slice().to_vec())?,
        )?;
        out.set_item(
            "gradient_error",
            array(py, &shape, result.error.as_slice().to_vec())?,
        )?;
        out.set_item(
            "z_vector_error",
            array(py, &shape, result.z_vector_error.as_slice().to_vec())?,
        )?;
        out.set_item("error_elements", result.elements)?;
        out.set_item("directions", result.directions)?;
        out.set_item("reference_stationarity", result.reference_stationarity)?;
        out.set_item("cphf_residual", result.cphf_residual)?;
        Ok(out)
        })
    }

    /// The analytic crystal stress of density matrices measured on a device, with exact
    /// statistical error propagation (`quantum::response::device_stress`).
    #[pyo3(signature=(model,one,two,one_error=None,two_error=None,*,z=None,z_covariance=None,shifted=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn device_stress<'py>(
        &self,
        py: Python<'py>,
        model: &PyModel,
        one: DeviceArray<'py>,
        two: DeviceArray<'py>,
        one_error: Option<DeviceArray<'py>>,
        two_error: Option<DeviceArray<'py>>,
        z: Option<DeviceArray<'py>>,
        z_covariance: Option<DeviceMatrix<'py>>,
        shifted: Vec<ShiftedDeviceDensity<'py>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_quantum::{
            response::device_stress, response::DeviceCorrection, response::MeasuredDensities,
        };
        let ctx = self.held.context();
        let take = |a: &DeviceArray<'py>| a.copy(ctx);
        let take_optional =
            |a: &Option<DeviceArray<'py>>| a.as_ref().map(|a| a.copy(ctx)).transpose();
        let base = (
            take(&one)?,
            take(&two)?,
            take_optional(&one_error)?,
            take_optional(&two_error)?,
        );
        let mut copies = Vec::with_capacity(shifted.len());
        for (parameter, coefficient, one, two, one_error, two_error) in &shifted {
            copies.push((
                *parameter,
                *coefficient,
                take(one)?,
                take(two)?,
                take_optional(one_error)?,
                take_optional(two_error)?,
            ));
        }
        if z.is_none() && (!shifted.is_empty() || z_covariance.is_some()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "shifted circuits and a Z-vector covariance need the Z vector z",
            ));
        }
        let z = z.as_ref().map(take).transpose()?;
        let parameters = z.as_ref().map_or(0, DeviceNumbers::len);
        let z_covariance = match &z_covariance {
            None => None,
            Some(cov) => {
                if cov.shape() != [parameters, parameters] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "z_covariance must be n x n, n the length of z",
                    ));
                }
                Some(cov.copy(ctx)?)
            }
        };
        type Owned = DeviceNumbers;
        // The readings arrive in the run's scalar (float64 arrays are rounded once into it).
        with_held_model!(&self.held, &model.source, (R, integrals, state_of, source) => {
        let round = |o: &Owned| -> Vec<R> { o.numbers::<R>() };
        let round_optional = |o: &Option<Owned>| o.as_ref().map(round);
        let base = (round(&base.0), round(&base.1), round_optional(&base.2), round_optional(&base.3));
        let copies: Vec<_> = copies
            .iter()
            .map(|(k, c, o, t, oe, te)| {
                (*k, R::constant(*c), round(o), round(t), round_optional(oe), round_optional(te))
            })
            .collect();
        fn view<'a, R>(
            one: &'a [R],
            two: &'a [R],
            one_error: &'a Option<Vec<R>>,
            two_error: &'a Option<Vec<R>>,
        ) -> MeasuredDensities<'a, R> {
            MeasuredDensities {
                one,
                two,
                one_error: one_error.as_deref(),
                two_error: two_error.as_deref(),
            }
        }
        let base_view = view(&base.0, &base.1, &base.2, &base.3);
        let z = z.as_ref().map(round);
        let z_covariance = z_covariance.as_ref().map(round);
        let correction = z.as_ref().map(|z| DeviceCorrection {
            z,
            z_covariance: z_covariance.as_deref(),
            shifted: copies
                .iter()
                .map(|(k, c, o, t, oe, te)| (*k, *c, view(o, t, oe, te)))
                .collect(),
        });
        let result = py
            .detach(crate::cancel::pooled(&integrals.context, || {
                device_stress(
                    integrals,
                    state_of,
                    source,
                    &base_view,
                    correction.as_ref(),
                )
            }))
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("sigma", array(py, &[6], result.sigma.to_vec())?)?;
        out.set_item("sigma_error", array(py, &[6], result.error.to_vec())?)?;
        out.set_item(
            "z_vector_error",
            array(py, &[6], result.z_vector_error.to_vec())?,
        )?;
        out.set_item(
            "gradient",
            array(py, &[3, 3], result.gradient.into_iter().flatten().collect())?,
        )?;
        // A Python float is float64: the interface.
        out.set_item("volume_bohr3", result.volume.report())?;
        out.set_item("error_elements", result.elements)?;
        out.set_item("reference_stationarity", result.reference_stationarity)?;
        out.set_item("cphf_residual", result.cphf_residual)?;
        Ok::<_, PyErr>(out)
        })
    }
    #[pyo3(signature=(*,gamma=None,active=None,frozen=Vec::new(),model=None,grid=None,quantity=None,index=0,component="auto"))]
    fn observables<'py>(
        &self,
        py: Python<'py>,
        gamma: Option<PyReadonlyArray2<'py, C64>>,
        active: Option<Vec<usize>>,
        frozen: Vec<usize>,
        model: Option<&PyModel>,
        grid: Option<&PySpatialGrid>,
        quantity: Option<&str>,
        index: usize,
        component: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        if let Some(quantity) =
            quantity.filter(|q| mandacaru_molecular::observables::kinetic::is_kinetic(q))
        {
            // The field of the reference's own orbitals: an option that selects orbitals or a
            // component has nothing to select, so it is refused rather than ignored.
            for (name, set) in [
                ("index", index != 0),
                ("component", component != "auto"),
                ("active", active.is_some()),
                ("frozen", !frozen.is_empty()),
            ] {
                if set {
                    return Err(PyValueError::new_err(format!(
                        "{quantity} is the field of the reference's orbitals and takes no `{name}` option"
                    )));
                }
            }
        }
        with_held!(&self.held, (R, integrals, state) => {
        let (active, frozen, rotation, gamma) = prepare_active_density::<R>(
            integrals,
            state,
            gamma,
            active,
            frozen,
            typed_model::<R>(model)?,
        )?;
        let grid = grid.map_or_else(|| integrals.output_grid(), |grid| &grid.inner);
        let (analysis, field) = py
            .detach(crate::cancel::pooled(&integrals.context, || {
                use mandacaru_molecular::{observables, observables::ActiveDensity};
                let input = gamma.as_ref().map(|(values, _)| ActiveDensity {
                    gamma: values,
                    active: &active,
                    frozen: &frozen,
                    rotation: rotation.as_ref().map(|r| &r.matrix),
                });
                let analysis = observables::analyze(integrals, state, input)?;
                let field = quantity
                    .map(|quantity| {
                        if observables::kinetic::is_kinetic(quantity) {
                            if gamma.is_some() {
                                return Err(mandacaru_math::Error::Invalid(format!(
                                    "{quantity} is the field of a mean-field state's orbitals: use \
                                     method=\"dft\" (or \"rhf\", \"uhf\"), not a correlated state"
                                )));
                            }
                            return observables::kinetic::sample(
                                integrals,
                                state,
                                grid,
                                quantity,
                            );
                        }
                        observables::sample(
                            integrals,
                            &analysis,
                            grid,
                            quantity,
                            index,
                            component,
                        )
                    })
                    .transpose()?;
                Ok::<_, mandacaru_math::Error>((analysis, field))
            }))
            .map_err(error)?;
        let m = integrals.m();
        let out = PyDict::new(py);
        out.set_item("occupations", array(py, &[m], analysis.occupations)?)?;
        out.set_item("coefficients", matrix(py, &analysis.coefficients)?)?;
        out.set_item(
            "mo_coefficients",
            analysis
                .mo_coefficients
                .as_ref()
                .map(|c| matrix(py, c))
                .transpose()?,
        )?;
        out.set_item("n_electrons", analysis.electrons)?;
        if let Some(field) = field {
            out.set_item(
                "data",
                array(py, &grid.index.shape(), field.values.as_slice().to_vec())?,
            )?;
            out.set_item("integral", field.integral)?;
            out.set_item("norm", field.norm)?;
            out.set_item("component", field.component)?;
            out.set_item("augmentation_charge", field.augmentation_charge)?;
            out.set_item("n_electrons", field.electrons)?;
            out.set_item(
                "units",
                mandacaru_molecular::observables::field_units(quantity.unwrap_or("density"))
                    .map_err(error)?,
            )?;
            out.set_item(
                "charges",
                integrals.corrections.as_ref().map_or_else(
                    || {
                        integrals
                            .geometry
                            .numbers()
                            .iter()
                            .map(|&z| z as f64)
                            .collect::<Vec<_>>()
                    },
                    |c| c.charges.clone(),
                ),
            )?;
            out.set_item(
                "grid",
                PySpatialGrid {
                    inner: grid.clone(),
                },
            )?;
            out.set_item(
                "numbers",
                integrals
                    .geometry
                    .numbers()
                    .iter()
                    .map(|&z| usize::from(z))
                    .collect::<Vec<_>>(),
            )?;
            out.set_item("positions", integrals.geometry.positions().to_vec())?;
        }
        Ok(out)
        })
    }

    #[pyo3(signature=(method="bader", *, gamma=None, active=None, frozen=Vec::new(), model=None, grid=None, interpolate=true))]
    fn partial_charges<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        gamma: Option<PyReadonlyArray2<'py, C64>>,
        active: Option<Vec<usize>>,
        frozen: Vec<usize>,
        model: Option<&PyModel>,
        grid: Option<&PySpatialGrid>,
        interpolate: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let grid_ref = grid.map(|g| &g.inner);
        let out = with_held!(&self.held, (R, integrals, state) => {
            let (active, frozen, rotation, gamma) = prepare_active_density::<R>(
                integrals,
                state,
                gamma,
                active,
                frozen,
                typed_model::<R>(model)?,
            )?;
            py.detach(crate::cancel::pooled(&integrals.context, || {
                use mandacaru_molecular::{observables, observables::ActiveDensity};
                let input = gamma.as_ref().map(|(values, _)| ActiveDensity {
                    gamma: values,
                    active: &active,
                    frozen: &frozen,
                    rotation: rotation.as_ref().map(|r| &r.matrix),
                });
                observables::partial_charges(
                    integrals,
                    state,
                    input,
                    method,
                    grid_ref,
                    interpolate,
                )
            }))
            .map_err(error)?
        });
        crate::arrays::partial_charges_dict(py, out)
    }
    #[pyo3(signature=(*, gamma=None, active=None, frozen=Vec::new(), model=None, grid=None))]
    pub(crate) fn hirshfeld_volume_ratios<'py>(
        &self,
        py: Python<'py>,
        gamma: Option<PyReadonlyArray2<'py, C64>>,
        active: Option<Vec<usize>>,
        frozen: Vec<usize>,
        model: Option<&PyModel>,
        grid: Option<&PySpatialGrid>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let grid_ref = grid.map(|g| &g.inner);
        let out = with_held!(&self.held, (R, integrals, state) => {
            let (active, frozen, rotation, gamma) = prepare_active_density::<R>(
                integrals,
                state,
                gamma,
                active,
                frozen,
                typed_model::<R>(model)?,
            )?;
            py.detach(crate::cancel::pooled(&integrals.context, || {
                use mandacaru_molecular::{observables, observables::ActiveDensity};
                let input = gamma.as_ref().map(|(values, _)| ActiveDensity {
                    gamma: values,
                    active: &active,
                    frozen: &frozen,
                    rotation: rotation.as_ref().map(|r| &r.matrix),
                });
                observables::hirshfeld_volume_ratios(integrals, state, input, grid_ref)
            }))
            .map_err(error)?
        });
        Ok(numpy::PyArray1::from_vec(py, out))
    }
    #[pyo3(signature=(*,grid=None))]
    fn magnetic_moments<'py>(
        &self,
        py: Python<'py>,
        grid: Option<&PySpatialGrid>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let grid_ref = grid.map(|g| &g.inner);
        let out = with_held!(&self.held, (R, integrals, state) => py
            .detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_molecular::observables::magnetic_moments(integrals, state, grid_ref)
            }))
            .map_err(error)?);
        Ok(numpy::PyArray1::from_vec(py, out))
    }
    #[getter]
    fn n_iterations(&self) -> usize {
        with_held!(&self.held, (R, integrals, state) => state.iterations.len())
    }
    #[getter]
    fn num_particles(&self) -> [usize; 2] {
        with_held!(&self.held, (R, integrals, state) => state.particles)
    }
    #[getter]
    fn n_occupied(&self) -> PyResult<usize> {
        let (method, particles) =
            with_held!(&self.held, (R, integrals, state) => (state.method, state.particles));
        if method == SpinRep::Spinor {
            return Ok(particles.iter().sum());
        }
        if particles[0] != particles[1] {
            return Err(PyValueError::new_err(
                "open-shell orbitals have separate spin occupations",
            ));
        }
        Ok(particles[0])
    }
    /// The orbital energies, in the scalar of the calculation (float32 for a float32 molecule).
    #[getter]
    fn mo_energies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        with_held!(&self.held, (R, integrals, state) => {
            let energies = &state.energies;
            Ok(if energies.len() == 1 {
                array(py, &[energies[0].len()], energies[0].clone())?.into_any()
            } else {
                array(
                    py,
                    &[energies.len(), energies[0].len()],
                    energies.iter().flatten().copied().collect(),
                )?
                .into_any()
            })
        })
    }
    #[getter]
    fn has_model(&self) -> bool {
        with_held!(&self.held, (R, integrals, state) => state.has_model())
    }

    /// Highest occupied orbital energy in eV (`derived::highest_occupied`); the levels reach it
    /// as the Python floats of the outside interface.
    fn highest_occupied_ev(&self) -> PyResult<f64> {
        let (method, particles, levels): (SpinRep, [usize; 2], Vec<Vec<f64>>) = with_held!(&self.held, (R, integrals, state) => (
            state.method,
            state.particles,
            state
                .energies
                .iter()
                .map(|channel| channel.iter().map(|e| e.report()).collect())
                .collect()
        ));
        let bands = levels.first().map_or(0, Vec::len);
        let flat: Vec<f64> = levels.iter().flatten().copied().collect();
        let counts: Vec<usize> = if method == SpinRep::Spinor {
            vec![particles.iter().sum()]
        } else if levels.len() == 1 {
            vec![particles[0]]
        } else {
            particles.to_vec()
        };
        let highest_ha =
            mandacaru_math::derived::highest_occupied(&flat, bands, &counts).map_err(error)?;
        let out = mandacaru_math::units::to_user_values(
            &[highest_ha],
            mandacaru_math::units::Quantity::Energy,
            false,
            1,
            None,
        )
        .map_err(error)?;
        Ok(out[0])
    }

    /// The scaled-ZORA levels and total-energy correction of a scalar-relativistic `NAO`
    /// state (`MolecularIntegrals::scaled_zora`), in Hartree; raises for another basis.
    fn scaled_zora<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_held!(&self.held, (R, integrals, state) => {
        let scaled = integrals
            .scaled_zora(state)
            .map_err(error)?
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "the scaled ZORA correction needs a scalar-relativistic NAO basis",
                )
            })?;
        let out = PyDict::new(py);
        let widen = |rows: &Vec<Vec<R>>| -> Vec<Vec<f64>> {
            rows.iter().map(|r| r.iter().map(|v| v.report()).collect()).collect()
        };
        out.set_item("energies_hartree", widen(&scaled.energies))?;
        out.set_item("scalings", widen(&scaled.scalings))?;
        out.set_item("energy_correction_hartree", scaled.energy_correction.report())?;
        Ok(out)
        })
    }

    fn gradient<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(excited) = &self.excited {
            return excited_gradient(py, excited, &self.held);
        }
        with_held!(&self.held, (R, integrals, state) => {
        let gradient = crate::cancel::detach_cancellable(py, &integrals.context, || {
            integrals.gradient(state)
        })?;
        let shape = [gradient.total.as_slice().len() / 3, 3];
        let out = PyDict::new(py);
        out.set_item(
            "gradient",
            array(py, &shape, gradient.total.as_slice().to_vec())?,
        )?;
        for (key, part) in [
            ("hellmann_feynman", &gradient.hellmann_feynman),
            ("pulay", &gradient.pulay),
        ] {
            if let Some(part) = part {
                out.set_item(key, array(py, &shape, part.as_slice().to_vec())?)?;
            }
        }
        out.set_item("scheme", gradient.scheme)?;
        if let Some(stationarity) = gradient.stationarity {
            out.set_item("stationarity", stationarity)?;
        }
        Ok(out)
        })
    }

    fn stress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_held!(&self.held, (R, integrals, state) => {
            let stress = py
                .detach(crate::cancel::pooled(&integrals.context, || R::supercell_stress(integrals, state)))
                .map_err(error)?;
            let out = PyDict::new(py);
            out.set_item("sigma", array(py, &[6], stress.voigt().to_vec())?)?;
            out.set_item(
                "gradient",
                array(py, &[3, 3], stress.gradient.into_iter().flatten().collect())?,
            )?;
            // A Python float is float64: the interface.
            out.set_item("volume_bohr3", stress.volume.report())?;
            out.set_item("scheme", stress.scheme)?;
            Ok(out)
        })
    }
    /// The reference's electric dipole moment about the origin of the coordinates, e Angstrom
    /// (e Bohr with `atomic_units`): `molecular::multipoles::dipole_moment` of its densities.
    #[pyo3(signature=(*, atomic_units=false))]
    fn dipole_moment<'py>(&self, py: Python<'py>, atomic_units: bool) -> PyResult<Array<'py, f64>> {
        use mandacaru_math::units;
        use mandacaru_molecular::multipoles;
        let moment = with_held!(&self.held, (R, integrals, state) => py
            .detach(crate::cancel::pooled(&integrals.context, || multipoles::dipole_moment(integrals, &state.densities, [0.; 3])))
            .map_err(error)?);
        let user =
            units::to_user(&moment, units::Quantity::Length, atomic_units, 1).map_err(error)?;
        array(py, &[3], user)
    }

    /// Electric dipole moment (e*Angstrom or e*Bohr) from a converged quantum statevector's 1-RDM.
    #[pyo3(signature=(problem, model, state, *, atomic_units=false))]
    fn quantum_dipole_moment<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        state: Bound<'py, PyAny>,
        atomic_units: bool,
    ) -> PyResult<Array<'py, f64>> {
        use mandacaru_math::units;
        let moment = with_held_problem!(&self.held, &model.source, &problem.inner, (R, integrals, state_of, source, problem_r) => {
            let (values, _memory, _, _) = prepare_variational_inputs(
                self.held.context(),
                problem_r,
                &state,
                &None,
                &None,
                None,
            )?;
            py.detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_quantum::born_charges::quantum_dipole_moment(
                    integrals,
                    state_of,
                    source,
                    problem_r,
                    values.as_slice(),
                    [0.0; 3],
                )
            }))
            .map_err(error)?
        });
        let user =
            units::to_user(&moment, units::Quantity::Length, atomic_units, 1).map_err(error)?;
        array(py, &[3], user)
    }

    /// Molecular Born effective charges $Z^*_{\kappa,\alpha\beta}$ (in units of $e$).
    #[pyo3(signature=(*, method="dipole_derivative", displacement=0.01, field_step=0.001, impose_asr=false, origin=[0.0, 0.0, 0.0], tolerance=1e-10, max_iterations=300))]
    #[allow(clippy::too_many_arguments)]
    fn born_charges<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        displacement: f64,
        field_step: f64,
        impose_asr: bool,
        origin: [f64; 3],
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_models::spin::SpinRep;
        use mandacaru_molecular::born_charges::{
            born_effective_charges, MolecularBornMethod, MolecularBornRequest,
        };
        use mandacaru_molecular::nlo::NloMethod;
        let born_method = match method.to_ascii_lowercase().as_str() {
            "dipole_derivative" | "dipole-derivative" => MolecularBornMethod::DipoleDerivative,
            "finite_field_force" | "finite-field-force" => MolecularBornMethod::FiniteFieldForce,
            other => {
                return Err(PyValueError::new_err(format!(
                    "method must be 'dipole_derivative' or 'finite_field_force', got {other:?}"
                )))
            }
        };
        let req = MolecularBornRequest {
            method: born_method,
            displacement,
            field_step,
            scf_options: ScfOptions {
                tolerance,
                max_iterations,
                ..Default::default()
            },
            origin,
            impose_asr,
        };
        let res = with_held!(&self.held, (R, integrals, state) => {
            let nlo_method = match (&state.functional, state.method) {
                (Some(xc), SpinRep::Spinor) => NloMethod::SpinorKohnSham { functional: xc.clone() },
                (Some(xc), SpinRep::Unrestricted) => NloMethod::KohnSham { functional: xc.clone(), unrestricted: true },
                (Some(xc), SpinRep::Restricted) => NloMethod::KohnSham { functional: xc.clone(), unrestricted: false },
                (None, SpinRep::Spinor) => NloMethod::SpinorHartreeFock,
                (None, SpinRep::Unrestricted) => NloMethod::HartreeFock { unrestricted: true },
                (None, SpinRep::Restricted) => NloMethod::HartreeFock { unrestricted: false },
            };
            let particles = state.particles;
            py.detach(crate::cancel::pooled(&integrals.context, || born_effective_charges(integrals, &nlo_method, particles, &req)))
                .map_err(error)?
        });
        let d = PyDict::new(py);
        d.set_item(
            "charges",
            super::properties_ext::born_tensors_array(py, &res.charges)?,
        )?;
        match &res.corrected {
            Some(c) => d.set_item(
                "corrected",
                super::properties_ext::born_tensors_array(py, c)?,
            )?,
            None => d.set_item("corrected", py.None())?,
        }
        d.set_item(
            "sum_rule",
            super::properties_ext::asr_dict(py, &res.sum_rule)?,
        )?;
        d.set_item("method", res.method)?;
        d.set_item("step", res.step)?;
        d.set_item("dipole_au", array(py, &[3], res.dipole.to_vec())?)?;
        Ok(d)
    }

    /// Born effective charges $Z^*_{\kappa,\alpha\beta}$ from a converged variational quantum
    /// wavefunction (VQE, ADAPT-VQE, VASQA, or VALSQA).
    #[pyo3(signature=(problem, model, state, indices, parameters, *, solver="vqe", method="dipole_derivative", mapping="jordan_wigner", pool="fermionic", sector=true, symmetry_sector=false, include_singles=true, sparse=false, taper=false, whole_pool=None, trotter=false, displacement=0.01, field_step=0.001, impose_asr=false, origin=[0.0, 0.0, 0.0], tolerance=1e-10, max_iterations=200))]
    #[allow(clippy::too_many_arguments)]
    fn quantum_born_charges<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        state: Bound<'py, PyAny>,
        indices: Vec<usize>,
        parameters: PyReadonlyArray1<'py, f64>,
        solver: &str,
        method: &str,
        mapping: &str,
        pool: &str,
        sector: bool,
        symmetry_sector: bool,
        include_singles: bool,
        sparse: bool,
        taper: bool,
        whole_pool: Option<String>,
        trotter: bool,
        displacement: f64,
        field_step: f64,
        impose_asr: bool,
        origin: [f64; 3],
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_quantum::born_charges::{
            born_effective_charges as q_born_charges, QuantumBornMethod, QuantumBornRequest,
            QuantumSolverKind,
        };
        use mandacaru_quantum::model::{Measurement, ProblemOptions};
        use mandacaru_quantum::SolveOptions;
        let solver_kind = match solver.to_ascii_lowercase().as_str() {
            "vqe" => QuantumSolverKind::Vqe,
            "adapt-vqe" | "adapt_vqe" => QuantumSolverKind::AdaptVqe,
            "vasqa" => QuantumSolverKind::Vasqa,
            "valsqa" => QuantumSolverKind::Valsqa,
            other => {
                return Err(PyValueError::new_err(format!(
                    "solver must be 'vqe', 'adapt-vqe', 'vasqa', or 'valsqa', got {other:?}"
                )))
            }
        };
        let born_method = match method.to_ascii_lowercase().as_str() {
            "dipole_derivative" | "dipole-derivative" => QuantumBornMethod::DipoleDerivative,
            "finite_field_force" | "finite-field-force" => QuantumBornMethod::FiniteFieldForce,
            other => {
                return Err(PyValueError::new_err(format!(
                    "method must be 'dipole_derivative' or 'finite_field_force', got {other:?}"
                )))
            }
        };
        let params_f64: Vec<f64> = parameters.as_slice()?.to_vec();
        let res = with_held_problem!(&self.held, &model.source, &problem.inner, (R, integrals, state_of, source, problem_r) => {
            let (values, _memory, _, _) = prepare_variational_inputs(
                self.held.context(),
                problem_r,
                &state,
                &None,
                &None,
                None,
            )?;
            let params_r: Vec<R> = params_f64.iter().map(|&v| R::constant(v)).collect();
            let problem_opts = ProblemOptions {
                mapping: mapping.to_string(),
                sector,
                symmetry_sector,
                dense: false,
                include_singles,
                sparse,
                pool: pool.to_string(),
                precision: R::precision(),
                taper,
                register_free: false,
                measurement: Measurement::Qwc,
                bloch_momentum: None,
                whole_pool,
            };
            let solve_opts = SolveOptions::<R> {
                trotter,
                optimizer: mandacaru_quantum::optimizer::Options {
                    tolerance: Some(tolerance),
                    max_iterations,
                    ..Default::default()
                },
                ..Default::default()
            };
            let req = QuantumBornRequest {
                solver: solver_kind,
                method: born_method,
                displacement,
                field_step,
                origin,
                scf_options: ScfOptions {
                    tolerance,
                    max_iterations: max_iterations.max(200),
                    ..Default::default()
                },
                impose_asr,
            };
            crate::cancel::detach_cancellable(py, &integrals.context, || {
                q_born_charges(
                    integrals,
                    state_of,
                    source,
                    problem_r,
                    &indices,
                    &params_r,
                    values.as_slice(),
                    &problem_opts,
                    &solve_opts,
                    &req,
                )
            })?
        });
        let d = PyDict::new(py);
        d.set_item(
            "charges",
            super::properties_ext::born_tensors_array(py, &res.charges)?,
        )?;
        match &res.corrected {
            Some(c) => d.set_item(
                "corrected",
                super::properties_ext::born_tensors_array(py, c)?,
            )?,
            None => d.set_item("corrected", py.None())?,
        }
        d.set_item(
            "sum_rule",
            super::properties_ext::asr_dict(py, &res.sum_rule)?,
        )?;
        d.set_item("solver", res.solver)?;
        d.set_item("method", res.method)?;
        d.set_item("step", res.step)?;
        d.set_item("dipole_au", array(py, &[3], res.dipole.to_vec())?)?;
        Ok(d)
    }

    /// Molecular vibrational modes, IR intensities, and optional Placzek Raman activities.
    #[pyo3(signature=(*, displacement=0.01, field_step=0.002, compute_raman=true, impose_asr=true, masses_amu=None, tolerance=1e-10, max_iterations=300))]
    #[allow(clippy::too_many_arguments)]
    fn ir_raman<'py>(
        &self,
        py: Python<'py>,
        displacement: f64,
        field_step: f64,
        compute_raman: bool,
        impose_asr: bool,
        masses_amu: Option<Vec<f64>>,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_models::spin::SpinRep;
        use mandacaru_molecular::nlo::NloMethod;
        use mandacaru_molecular::vibrations::{molecular_ir_raman, MolecularSpectroscopyRequest};
        let req = MolecularSpectroscopyRequest {
            displacement,
            field_step,
            compute_raman,
            masses_amu,
            impose_asr,
            scf_options: ScfOptions {
                tolerance,
                max_iterations,
                ..Default::default()
            },
            origin: [0.0, 0.0, 0.0],
        };
        let res = with_held!(&self.held, (R, integrals, state) => {
            let nlo_method = match (&state.functional, state.method) {
                (Some(xc), SpinRep::Spinor) => NloMethod::SpinorKohnSham { functional: xc.clone() },
                (Some(xc), SpinRep::Unrestricted) => NloMethod::KohnSham { functional: xc.clone(), unrestricted: true },
                (Some(xc), SpinRep::Restricted) => NloMethod::KohnSham { functional: xc.clone(), unrestricted: false },
                (None, SpinRep::Spinor) => NloMethod::SpinorHartreeFock,
                (None, SpinRep::Unrestricted) => NloMethod::HartreeFock { unrestricted: true },
                (None, SpinRep::Restricted) => NloMethod::HartreeFock { unrestricted: false },
            };
            let particles = state.particles;
            py.detach(crate::cancel::pooled(&integrals.context, || molecular_ir_raman(integrals, &nlo_method, particles, &req)))
                .map_err(error)?
        });
        let n = res.force_constants.len();
        let d = PyDict::new(py);
        d.set_item(
            "force_constants",
            array(
                py,
                &[n, n],
                res.force_constants.iter().flatten().copied().collect(),
            )?,
        )?;
        d.set_item("modes", super::properties_ext::modes_dict(py, &res.modes)?)?;
        d.set_item(
            "born_charges",
            super::properties_ext::born_tensors_array(py, &res.born_charges)?,
        )?;
        d.set_item(
            "sum_rule",
            super::properties_ext::asr_dict(py, &res.sum_rule)?,
        )?;
        d.set_item("ir", super::properties_ext::ir_list(py, &res.ir)?)?;
        match &res.polarizability_au {
            Some(a) => d.set_item(
                "polarizability_au",
                array(py, &[3, 3], a.iter().flatten().copied().collect())?,
            )?,
            None => d.set_item("polarizability_au", py.None())?,
        }
        match &res.raman {
            Some(r) => d.set_item("raman", super::properties_ext::raman_list(py, r)?)?,
            None => d.set_item("raman", py.None())?,
        }
        Ok(d)
    }

    /// Finite-field molecular static polarizability $\alpha$, first hyperpolarizability $\beta$,
    /// and optional diagonal second hyperpolarizability $\gamma_{ijjj}$ (`mandacaru_molecular::nlo`).
    #[pyo3(signature=(*, field_step=0.005, compute_gamma=false, origin=[0.0, 0.0, 0.0], tolerance=1e-10, max_iterations=400))]
    fn hyperpolarizability<'py>(
        &self,
        py: Python<'py>,
        field_step: f64,
        compute_gamma: bool,
        origin: [f64; 3],
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_models::spin::SpinRep;
        use mandacaru_molecular::nlo::{hyperpolarizability, MolecularNloRequest, NloMethod};
        let req = MolecularNloRequest {
            field_step,
            scf_options: ScfOptions {
                tolerance,
                max_iterations,
                ..Default::default()
            },
            origin,
            compute_gamma,
        };
        let res = match &self.held {
            Held::Float64(integrals, state) => {
                use mandacaru_molecular::real::MolecularReal;
                let nlo_method = match (&state.functional, state.method) {
                    (Some(xc), SpinRep::Spinor) => NloMethod::SpinorKohnSham {
                        functional: xc.clone(),
                    },
                    (Some(xc), SpinRep::Unrestricted) => NloMethod::KohnSham {
                        functional: xc.clone(),
                        unrestricted: true,
                    },
                    (Some(xc), SpinRep::Restricted) => NloMethod::KohnSham {
                        functional: xc.clone(),
                        unrestricted: false,
                    },
                    (None, SpinRep::Spinor) => NloMethod::SpinorHartreeFock,
                    (None, SpinRep::Unrestricted) => NloMethod::HartreeFock { unrestricted: true },
                    (None, SpinRep::Restricted) => NloMethod::HartreeFock {
                        unrestricted: false,
                    },
                };
                let particles = state.particles;
                py.detach(crate::cancel::pooled(&integrals.context, || {
                    let mut owned = f64::continue_at(integrals, integrals.geometry.clone())?;
                    hyperpolarizability(&mut owned, &nlo_method, particles, &req)
                }))
                .map_err(error)?
            }
            Held::Float32(_, _) => {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "molecular finite-field hyperpolarizability requires precision='float64'",
                ));
            }
        };
        let d = PyDict::new(py);
        d.set_item("dipole_au", array(py, &[3], res.dipole.to_vec())?)?;
        d.set_item(
            "alpha_au",
            array(py, &[3, 3], res.alpha.iter().flatten().copied().collect())?,
        )?;
        d.set_item("alpha_iso_au", res.alpha_iso)?;
        d.set_item(
            "beta_au",
            array(
                py,
                &[3, 3, 3],
                res.beta
                    .iter()
                    .flat_map(|a| a.iter().flatten())
                    .copied()
                    .collect(),
            )?,
        )?;
        d.set_item(
            "beta_esu_e30",
            array(
                py,
                &[3, 3, 3],
                res.beta_esu_e30
                    .iter()
                    .flat_map(|a| a.iter().flatten())
                    .copied()
                    .collect(),
            )?,
        )?;
        d.set_item("beta_vec_au", array(py, &[3], res.beta_vec.to_vec())?)?;
        d.set_item("beta_tot_au", res.beta_tot)?;
        d.set_item("beta_tot_esu_e30", res.beta_tot_esu_e30)?;
        d.set_item("beta_parallel_au", res.beta_parallel)?;
        match res.gamma_diagonal {
            Some(g) => d.set_item(
                "gamma_diagonal_au",
                array(py, &[3, 3], g.iter().flatten().copied().collect())?,
            )?,
            None => d.set_item("gamma_diagonal_au", py.None())?,
        }
        d.set_item("json", res.to_json().map_err(error)?)?;
        Ok(d)
    }

    /// Energy-windowed 3D molecular LDOS on `grid` (default: the integrals' output grid).
    #[pyo3(signature=(e_min_ha, e_max_ha, *, fermi_ha=None, fermi_referenced=true, smearing="step", smearing_width_ha=0.005, grid=None))]
    #[allow(clippy::too_many_arguments)]
    fn ldos<'py>(
        &self,
        py: Python<'py>,
        e_min_ha: f64,
        e_max_ha: f64,
        fermi_ha: Option<f64>,
        fermi_referenced: bool,
        smearing: &str,
        smearing_width_ha: f64,
        grid: Option<&PySpatialGrid>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_molecular::ldos::{molecular_ldos_grid, LdosWindow};
        let sm = super::properties_ext::parse_smearing(smearing, smearing_width_ha)?;
        let window = LdosWindow {
            e_min_ha,
            e_max_ha,
            fermi_referenced,
            smearing: sm,
        };
        let res = with_held!(&self.held, (R, integrals, state) => {
            let ef = match fermi_ha {
                Some(v) => v,
                None => {
                    let occ_e = state
                        .energies
                        .iter()
                        .zip(&state.occupations)
                        .flat_map(|(es, os)| {
                            es.iter()
                                .zip(os)
                                .filter_map(|(e, o)| (o.report() > 0.5).then_some(e.report()))
                        })
                        .fold(f64::NEG_INFINITY, f64::max);
                    if occ_e.is_finite() { occ_e } else { 0.0 }
                }
            };
            let grid = grid.map_or_else(|| integrals.output_grid(), |grid| &grid.inner);
            py.detach(crate::cancel::pooled(&integrals.context, || molecular_ldos_grid(integrals, state, grid, ef, &window)))
                .map_err(error)?
        });
        super::properties_ext::ldos_dict(py, &res)
    }
    #[getter]
    fn converged(&self) -> bool {
        with_held!(&self.held, (R, integrals, state) => state.converged)
    }
    /// The run-log lines for the thresholds float32 raised above the ones asked for, empty in
    /// float64 (`MeanField::raised_labels`).
    #[getter]
    fn raised_thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let lines = with_held!(&self.held, (R, integrals, state) => state.raised_labels());
        let out = PyDict::new(py);
        for (key, value) in lines {
            out.set_item(key, value)?;
        }
        Ok(out)
    }
    /// `aufbau`, `fractional (Fermi-Dirac, width W Ha, -TS X Ha)` or `not aufbau (inversion X Ha)` (`MeanField::occupation_label`).
    #[getter]
    fn occupation(&self) -> String {
        with_held!(&self.held, (R, integrals, state) => state.occupation_label())
    }
    /// Evaluates linear-response Hubbard U parameters on this converged molecular DFT state.
    #[pyo3(signature=(functional, *, alphas=None, energy_scale=1.0, unit="Ha"))]
    fn hubbard_response(
        &self,
        py: Python<'_>,
        functional: &str,
        alphas: Option<Vec<f64>>,
        energy_scale: f64,
        unit: &str,
    ) -> PyResult<super::hubbard::PyHubbardResponse> {
        let alphas = alphas.unwrap_or_else(|| vec![0.001837466, 0.003674932]);
        let res = with_held!(&self.held, (R, integrals, state) => py
            .detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_molecular::hubbard_response::hubbard_response(
                    integrals,
                    state,
                    functional,
                    &alphas,
                )
            }))
            .map_err(error)?);
        Ok(super::hubbard::PyHubbardResponse::from_molecular(
            res,
            energy_scale,
            unit.to_string(),
        ))
    }
    #[getter]
    fn hubbard_energy(&self) -> Option<f64> {
        with_held!(&self.held, (R, integrals, state) => state.hubbard_energy.map(|e| e.report()))
    }
    /// What of the PAW spheres' one-center Hartree and exchange-correlation stays at the datasets'
    /// linearization in this Kohn-Sham state, and why; `None` when both are exact (and for
    /// Hartree-Fock, which carries the one-center tensor whole).
    #[getter]
    fn sphere_linearization(&self) -> PyResult<Option<String>> {
        with_held!(&self.held, (R, integrals, state) => match state.functional.as_deref() {
            Some(functional) => integrals.sphere_linearization(functional).map_err(error),
            None => Ok(None),
        })
    }
    #[pyo3(signature=(mapping="jordan_wigner"))]
    fn state<'py>(&self, py: Python<'py>, mapping: &str) -> PyResult<Bound<'py, PyAny>> {
        with_held!(&self.held, (R, integrals, state) => {
            let out = py
                .detach(crate::cancel::pooled(&integrals.context, || state.reference_state(integrals, mapping)))
                .map_err(error)?;
            Ok(array(py, &[out.as_slice().len()], out.as_slice().to_vec())?.into_any())
        })
    }
    fn rdm<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        with_held!(&self.held, (R, integrals, state) => {
            let m = integrals.m();
            let out = py
                .detach(crate::cancel::pooled(&integrals.context, || state.model_rdm(integrals)))
                .map_err(error)?;
            Ok(array(py, &[2 * m, 2 * m], out.as_slice().to_vec())?.into_any())
        })
    }
    /// The Hamiltonian of the active subsystem of a projection-based embedding of this converged
    /// Kohn-Sham state (a dict, `mandacaru_molecular::embedding::EmbeddingSpec`'s keys), with the
    /// diagnostics of the partition, the projector and the energies (a dict). The embedding and
    /// the Hamiltonian it returns are in the scalar of the molecule. `two_body_truncation`
    /// (Hartree) double-factorizes the models; a spin-blocked one keeps its dense tensor and says
    /// so in a `RuntimeWarning`.
    #[pyo3(signature=(spec, *, two_body_truncation=None, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, symmetrize=false))]
    #[allow(clippy::too_many_arguments)]
    fn embedded_model<'py>(
        &self,
        py: Python<'py>,
        spec: &Bound<'py, PyAny>,
        two_body_truncation: Option<f64>,
        max_iterations: usize,
        tolerance: f64,
        diis: bool,
        guesses: usize,
        symmetrize: bool,
    ) -> PyResult<(PyModel, Vec<PyModel>, Bound<'py, PyAny>)> {
        let spec =
            mandacaru_molecular::embedding::EmbeddingSpec::parse(&crate::request::json_text(spec)?)
                .map_err(error)?;
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let context = self.held.context().clone();
        let mut spin_blocked = false;
        let mut spin_orbit = false;
        let (model, alternatives, diagnostics) = with_held!(&self.held, (R, integrals, state) => {
            let mut problem = py
                .detach(crate::cancel::pooled(&integrals.context, || integrals.embedded_problem(state, &spec, &options)))
                .map_err(error)?;
            if let Some(truncation) = two_body_truncation {
                spin_orbit = problem.model.embedded.as_deref().is_some_and(|data| data.spinor.is_some());
                spin_blocked = problem.model.spinor && !spin_orbit;
                if !problem.model.spinor || spin_orbit {
                    let models = std::iter::once(&mut problem.model).chain(&mut problem.alternatives);
                    for model in models {
                        *model = py
                            .detach(crate::cancel::pooled(&integrals.context, || model.double_factorize(&integrals.context, truncation)))
                            .map_err(error)?;
                    }
                }
            }
            let wrap = |model| PyModel {
                context: context.clone(),
                source: R::source(Arc::new(model)),
            };
            let alternatives = problem.alternatives.into_iter().map(wrap).collect::<Vec<_>>();
            (wrap(problem.model), alternatives, problem.diagnostics)
        });
        if spin_blocked {
            let category = py.get_type::<pyo3::exceptions::PyRuntimeWarning>();
            PyErr::warn(py, &category, c"two_body 'double-factorized' is not built for a spin-blocked embedded model (alpha and beta orbitals differ): the dense two-body tensor is used", 2)?;
        }
        Ok((
            model,
            alternatives,
            crate::request::json_value(py, &diagnostics.to_string())?,
        ))
    }
    /// Self-Interaction Correction summary for a molecular `NAO` run with `sic=...`,
    /// or `None` when solved without SIC.
    fn sic_info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        with_held!(&self.held, (R, _integrals, state) => {
            let Some(rep) = state.sic.as_ref() else {
                return Ok(None);
            };
            let out = PyDict::new(py);
            out.set_item("method", rep.method.as_str())?;
            out.set_item("scale", rep.scale)?;
            out.set_item("lsic", rep.lsic)?;
            out.set_item("lsic_mode", rep.lsic_mode.as_str())?;
            out.set_item("lsic_power", rep.lsic_power)?;
            out.set_item("lsic_mean_z", rep.lsic_mean_z)?;
            out.set_item("dft_energy_ha", rep.dft_energy_ha)?;
            out.set_item("sic_energy_ha", rep.sic_energy_ha)?;
            out.set_item("total_electronic_energy_ha", rep.total_electronic_energy_ha)?;
            out.set_item("pederson_residual", rep.pederson_residual)?;
            out.set_item("fod_gradient_norm", rep.fod_gradient_norm)?;
            if let Some(fods) = &rep.fods_bohr {
                out.set_item("fods_bohr", fods.clone())?;
                let bohr_to_ang = 1.0 / mandacaru_math::LengthUnit::Angstrom.to_bohr(1.0);
                let fods_ang: Vec<Vec<[f64; 3]>> = fods
                    .iter()
                    .map(|ch| {
                        ch.iter()
                            .map(|p| [p[0] * bohr_to_ang, p[1] * bohr_to_ang, p[2] * bohr_to_ang])
                            .collect()
                    })
                    .collect();
                out.set_item("fods_angstrom", fods_ang)?;
            } else {
                out.set_item("fods_bohr", py.None())?;
                out.set_item("fods_angstrom", py.None())?;
            }
            out.set_item("ov_residual", rep.ov_residual)?;
            out.set_item("scf_iterations", rep.scf_iterations)?;
            out.set_item("inner_iterations", rep.inner_iterations)?;
            out.set_item("converged", rep.converged)?;
            out.set_item("orbital_sic_energies_ha", rep.orbital_sic_energies_ha.clone())?;
            out.set_item("homo_ha", rep.homo_ha)?;
            out.set_item("lumo_ha", rep.lumo_ha)?;
            Ok(Some(out))
        })
    }
    /// The implicit continuum solvation summary for a molecular `NAO` run with `solvent=...`,
    /// or `None` when solved in vacuum.
    #[pyo3(signature=(*, atomic_units=false))]
    fn solvation<'py>(
        &self,
        py: Python<'py>,
        atomic_units: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        with_held!(&self.held, (R, integrals, state) => {
            match (integrals.solvent_workspace(), state.solvation.as_ref()) {
                (Some(ws), Some(s)) => Ok(Some(crate::periodic::solvation_dict(
                    py,
                    &ws.model,
                    s,
                    &ws.box_txt(),
                    atomic_units,
                )?)),
                _ => Ok(None),
            }
        })
    }
    #[pyo3(signature=(spec,*,representation="dense",truncation=None))]
    fn active_model(
        &self,
        py: Python<'_>,
        spec: &str,
        representation: &str,
        truncation: Option<f64>,
    ) -> PyResult<PyModel> {
        let representation = mandacaru_molecular::double_factorized::Representation::parse(
            representation,
            truncation,
        )
        .map_err(error)?;
        with_held!(&self.held, (R, integrals, state) => {
            let inner = py
                .detach(crate::cancel::pooled(&integrals.context, || state.active_model_with(integrals, spec, representation)))
                .map_err(error)?;
            Ok(PyModel {
                context: integrals.context.clone(),
                source: R::source(Arc::new(inner)),
            })
        })
    }
    /// The exactly degenerate orbital groups `model` splits where no deterministic frame fixes
    /// them (`MeanField::split_groups`).
    fn split_groups<'py>(
        &self,
        py: Python<'py>,
        model: &PyModel,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let groups = with_held_model!(&self.held, &model.source, (R, integrals, state, source) => py
            .detach(crate::cancel::pooled(&integrals.context, || state.split_groups(integrals, source)))
            .map_err(error))?;
        groups
            .into_iter()
            .map(|group| {
                let out = PyDict::new(py);
                out.set_item("label", group.label)?;
                out.set_item("value", group.value)?;
                out.set_item("frozen", group.frozen.clone())?;
                out.set_item("active", group.active.clone())?;
                out.set_item("deleted", group.deleted.clone())?;
                out.set_item("description", group.to_string())?;
                Ok(out)
            })
            .collect()
    }
    /// Raise `NotImplementedError` naming the group when `model` splits one
    /// (`MeanField::require_unsplit`); `what` names the refused result.
    fn require_unsplit(&self, py: Python<'_>, model: &PyModel, what: &str) -> PyResult<()> {
        with_held_model!(&self.held, &model.source, (R, integrals, state, source) => py
            .detach(crate::cancel::pooled(&integrals.context, || state.require_unsplit(integrals, source, what)))
            .map_err(error))
    }
    #[getter]
    fn model(&self, py: Python<'_>) -> PyResult<PyModel> {
        with_held!(&self.held, (R, integrals, state) => {
            let model = py.detach(crate::cancel::pooled(&integrals.context, || state.model(integrals))).map_err(error)?;
            Ok(PyModel {
                context: integrals.context.clone(),
                source: R::source(model),
            })
        })
    }

    #[pyo3(signature=(spec=None, *, representation="dense", truncation=None))]
    fn bloch_model(
        &self,
        py: Python<'_>,
        spec: Option<&str>,
        representation: &str,
        truncation: Option<f64>,
    ) -> PyResult<BlochModelOut> {
        let representation = mandacaru_molecular::double_factorized::Representation::parse(
            representation,
            truncation,
        )
        .map_err(error)?;
        with_held!(&self.held, (R, integrals, state) => {
            let (model, momentum) = py
                .detach(crate::cancel::pooled(&integrals.context, || state.bloch_model(integrals, spec, representation)))
                .map_err(error)?;
            Ok((
                PyModel {
                    context: integrals.context.clone(),
                    source: R::source(model),
                },
                momentum.mesh,
                momentum.orbital_k,
            ))
        })
    }
    /// The exact-exchange energy (Hartree) of a converged hybrid state on an all-electron
    /// molecule, `None` for a state without exact exchange.
    fn exact_exchange_energy(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        with_held!(&self.held, (R, integrals, state_arc) => {
            let state = state_arc.clone();
            let value = py
                .detach(crate::cancel::pooled(&integrals.context, || integrals.exact_exchange_energy(&state)))
                .map_err(error)?;
            Ok(value.map(|v| v.report()))
        })
    }
    #[pyo3(signature=(*,include_hamiltonian=false))]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        include_hamiltonian: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_held!(&self.held, (R, integrals, state_arc) => {
        let value = &**state_arc;
        let n = value.model_orbitals.ncols();
        let out = PyDict::new(py);
        out.set_item("method", value.method.name())?;
        out.set_item("functional", &value.functional)?;
        out.set_item("hartree_energy", value.hartree_energy)?;
        out.set_item("xc_energy", value.xc_energy)?;
        out.set_item("electronic_energy", value.electronic_energy)?;
        out.set_item("reference_energy", value.reference_energy)?;
        out.set_item("nuclear_repulsion", integrals.nuclear)?;
        out.set_item("converged", value.converged)?;
        out.set_item("n_iterations", value.iterations.len())?;
        out.set_item("energies", value.energies.clone())?;
        let c: PyResult<Vec<_>> = value.coefficients.iter().map(|c| matrix(py, c)).collect();
        out.set_item("coefficients", c?)?;
        let d: PyResult<Vec<_>> = value.densities.iter().map(|d| matrix(py, d)).collect();
        out.set_item("densities", d?)?;
        out.set_item("model_orbitals", matrix(py, &value.model_orbitals)?)?;
        out.set_item("natural_occupations", value.natural_occupations.clone())?;
        out.set_item("occupation_numbers", value.occupation_numbers())?;
        out.set_item("ensemble", value.is_ensemble())?;
        out.set_item("entropy_energy", value.entropy_energy)?;
        out.set_item("smearing_width", value.smearing_width)?;
        out.set_item("free_energy", value.total_free_energy(integrals))?;
        out.set_item("aufbau_inversion", value.aufbau_inversion)?;
        out.set_item(
            "projection_group",
            value.projection.as_ref().map(ProjectionGroup::describe),
        )?;
        out.set_item(
            "grid_wedge",
            value.grid_wedge.as_ref().map(|wedge| wedge.describe()),
        )?;
        if let Some(excited) = &self.excited {
            snapshot_excited(&out, excited)?;
        }
        if include_hamiltonian {
            let model = py.detach(crate::cancel::pooled(&integrals.context, || value.model(integrals))).map_err(error)?;
            out.set_item("h_mo", array(py, &[n, n], model.one.as_slice().to_vec())?)?;
            let two = model
                .dense_two(&integrals.context, "the eri_mo snapshot")
                .map_err(error)?;
            out.set_item("eri_mo", array(py, &[n, n, n, n], two.to_vec())?)?;
        }
        out.set_item("has_model", value.has_model())?;
        out.set_item("has_eri", integrals.has_eri())?;
        if let Some(hubbard_energy) = value.hubbard_energy {
            out.set_item("hubbard_energy", hubbard_energy)?;
        }
        if let Some(hubbard_report) = &value.hubbard {
            let list = pyo3::types::PyList::empty(py);
            for r in hubbard_report {
                let item = PyDict::new(py);
                item.set_item("atom", r.atom)?;
                item.set_item("symbol", &r.symbol)?;
                item.set_item("l", r.l)?;
                item.set_item(
                    "shell",
                    mandacaru_models::hubbard::shell_letter(r.l).map(String::from),
                )?;
                item.set_item("u_ha", r.u_ha)?;
                item.set_item("j_ha", r.j_ha)?;
                item.set_item("u_eff_ha", r.u_eff_ha)?;
                item.set_item("energy_ha", r.energy_ha)?;
                item.set_item("trace", r.trace.clone())?;
                let p = 2 * r.l + 1;
                let count = r.n.len() * p * p;
                let mut vals = Vec::with_capacity(count);
                for n_spin in &r.n {
                    vals.extend(n_spin.iter().map(|z| Complex64::new(z.re, z.im)));
                }
                item.set_item("n", array(py, &[r.n.len(), p, p], vals)?)?;
                item.set_item("sphere_fraction", r.sphere_fraction)?;
                item.set_item("projector", r.projector.name())?;
                if (r.u_eff_ha != 0.0 || r.j_ha != 0.0)
                    && r.projector == mandacaru_models::hubbard::Projector::Raw
                {
                    if let Some(warning) = mandacaru_paw::shell::low_sphere_fraction_warning(
                        &r.symbol,
                        mandacaru_models::hubbard::shell_letter(r.l).unwrap_or('?'),
                        r.sphere_fraction,
                    ) {
                        item.set_item("sphere_fraction_warning", warning)?;
                    }
                }
                list.append(item)?;
            }
            out.set_item("hubbard", list)?;
        }
        out.set_item("num_particles", value.particles)?;
        out.set_item("kramers_pairing", value.kramers_pairing)?;
        out.set_item(
            "history",
            value
                .iterations
                .iter()
                .map(|it| (it.iteration, it.energy, it.delta, it.residual))
                .collect::<Vec<_>>(),
        )?;
        Ok(out)
        })
    }
}

type ActiveDensityInputs<R> = (
    Vec<usize>,
    Vec<usize>,
    Option<Arc<mandacaru_molecular::transform::OrbitalRotation<R>>>,
    Option<(Vec<Complex<R>>, mandacaru_math::Reservation)>,
);

/// The active and frozen orbitals, the orbital rotation and the one-particle RDM a request asks
/// for, in the scalar `R` of the calculation: the RDM the caller hands in (Python complex128) is
/// rounded once into it.
fn prepare_active_density<R: mandacaru_molecular::real::MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &MeanField<R>,
    gamma: Option<PyReadonlyArray2<'_, C64>>,
    active: Option<Vec<usize>>,
    frozen: Vec<usize>,
    model: Option<&Model<R>>,
) -> PyResult<ActiveDensityInputs<R>> {
    let m = integrals.m();
    let (active, frozen, rotation) = if let Some(model) = model {
        if active.is_some() || !frozen.is_empty() {
            return Err(PyValueError::new_err(
                "choose a native orbital model or explicit active/frozen indices",
            ));
        }
        // The spinors of such a model are turned inside the reference's degenerate clusters:
        // lifting its reduced density with the reference's columns would be the wrong frame.
        model
            .require_reference_spinors("a density of its state in the reference's orbitals")
            .map_err(error)?;
        (
            model.orbital_indices.clone(),
            model.frozen_indices.clone(),
            model.orbital_rotation.clone(),
        )
    } else {
        (
            active.unwrap_or_else(|| (0..m).filter(|p| !frozen.contains(p)).collect()),
            frozen,
            None,
        )
    };
    let gamma = if let Some(gamma) = gamma {
        let is_spinor =
            model.is_some_and(|m| m.spinor) || (model.is_none() && state.method == SpinRep::Spinor);
        let n = if is_spinor {
            active.len()
        } else {
            active
                .len()
                .checked_mul(2)
                .ok_or_else(|| error(mandacaru_math::Error::Overflow))?
        };
        if gamma.shape() != [n, n] {
            return Err(PyValueError::new_err(
                "one-particle RDM shape must match the active spin orbitals",
            ));
        }
        let (values, memory) = copy(&integrals.context, &gamma)?;
        let rounded = values
            .iter()
            .map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
            .collect();
        Some((rounded, memory))
    } else {
        None
    };
    Ok((active, frozen, rotation, gamma))
}
pub fn poisson<'py>(
    py: Python<'py>,
    ctx: &Context,
    grid: &PySpatialGrid,
    density: PyReadonlyArray1<'py, C64>,
    periodic: bool,
    slab_axis: Option<usize>,
) -> PyResult<Array<'py, C64>> {
    let (rho, _memory) = copy(ctx, &density)?;
    let out = py
        .detach(crate::cancel::pooled(ctx, || {
            let mut solver = if let Some(axis) = slab_axis {
                mandacaru_math::fft::Poisson::slab(ctx, &grid.inner, axis)?
            } else if periodic {
                mandacaru_math::fft::Poisson::periodic(ctx, &grid.inner)?
            } else {
                mandacaru_math::fft::Poisson::isolated(ctx, &grid.inner)?
            };
            let mut out = ctx.allocate(rho.len())?;
            solver.solve_into(&rho, out.as_mut_slice())?;
            Ok::<_, mandacaru_math::Error>(out)
        }))
        .map_err(error)?;
    array(py, &[out.as_slice().len()], out.as_slice().to_vec())
}

impl PyMeanField {
    pub(crate) fn mbd_nl_aim_parameters_rust(
        &self,
        py: Python<'_>,
        n_freq: usize,
    ) -> PyResult<mandacaru_models::mbd::AimParameters> {
        with_held!(&self.held, (R, integrals, state) => py
            .detach(crate::cancel::pooled(&integrals.context, || {
                mandacaru_molecular::observables::mbd_nl_aim_parameters(
                    integrals, state, None, None, n_freq,
                )
            }))
            .map_err(error))
    }
}
