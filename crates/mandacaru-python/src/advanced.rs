//! Thin boundaries for native dynamics and correlation.
use super::quantum::{input_state, parse_precision, state_array, typed};
use super::{array, copy, error};
use mandacaru_math::{storage::Precision, Context, C64};
use mandacaru_quantum::dynamics;
use numpy::{PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{prelude::*, types::PyDict};

#[pyclass(name = "Propagator", module = "mandacaru._native", frozen)]
pub struct PyPropagator {
    context: Context,
    inner: dynamics::Propagator,
    /// Storage precision of the states this propagator takes and returns.
    precision: Precision,
}
impl PyPropagator {
    fn same_precision(&self, others: &[&PyPropagator]) -> PyResult<()> {
        if others.iter().any(|other| other.precision != self.precision) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "every propagator of one workflow must store states at one precision",
            ));
        }
        Ok(())
    }
}

impl PyPropagator {
    pub fn new(
        context: &Context,
        n: usize,
        terms: Vec<(String, f64, f64)>,
        order: usize,
        precision: &str,
    ) -> PyResult<Self> {
        let precision = parse_precision(precision)?;
        let terms: Vec<_> = terms
            .into_iter()
            .map(|(l, r, i)| (l, C64::new(r, i)))
            .collect();
        Ok(Self {
            context: context.clone(),
            inner: dynamics::Propagator::new(context, n, &terms, order).map_err(error)?,
            precision,
        })
    }
}
#[pymethods]
impl PyPropagator {
    fn schedule(&self) -> (f64, Vec<(String, f64)>) {
        self.inner.schedule()
    }

    /// `(global phase, [(label, angle)])` of an exported circuit of `steps` slices of `time`:
    /// the angles of one slice (`Propagator::circuit_plan`).
    fn circuit_plan(&self, time: f64, steps: usize) -> PyResult<(f64, Vec<(String, f64)>)> {
        self.inner.circuit_plan(time, steps).map_err(error)
    }

    #[getter]
    fn precision(&self) -> &'static str {
        self.precision.name()
    }
    #[pyo3(signature=(state,time,*,steps=1,inverse=false,normalized=true))]
    fn evolve<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'py, PyAny>,
        time: f64,
        steps: usize,
        inverse: bool,
        normalized: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let input = input_state(&self.context, self.precision, state)?;
        let length = input.len();
        let out = py
            .detach(|| {
                typed!(input, values => {
                    self.inner
                        .evolve(&self.context, values, time, steps, inverse, normalized)
                        .map(mandacaru_algebra::Amplitude::wrap)
                })
            })
            .map_err(error)?;
        state_array(py, &[length], out)
    }
    fn apply<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let input = input_state(&self.context, self.precision, state)?;
        let length = input.len();
        let out = py
            .detach(|| {
                typed!(input, values => {
                    self.inner
                        .apply(&self.context, values)
                        .map(mandacaru_algebra::Amplitude::wrap)
                })
            })
            .map_err(error)?;
        state_array(py, &[length], out)
    }
    /// `C(t_i) = <U(t_i) V psi | V U(t_i) psi>`, `i < samples` (`Propagator::echo_correlation`),
    /// with `V` the operator of `kick`.
    fn echo_correlation<'py>(
        &self,
        py: Python<'py>,
        kick: PyRef<'_, PyPropagator>,
        state: &Bound<'py, PyAny>,
        dt: f64,
        samples: usize,
        steps: usize,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        self.same_precision(&[&kick])?;
        let input = input_state(&self.context, self.precision, state)?;
        let kick_operator: &mandacaru_quantum::dynamics::Propagator = &kick.inner;
        let values = py
            .detach(|| {
                typed!(input, values => {
                    self.inner.echo_correlation(&self.context, kick_operator, values, dt, samples, steps)
                })
            })
            .map_err(error)?;
        Ok(numpy::PyArray1::from_vec(py, values))
    }
    /// `(U_k psi, C^(2k), <M>, eigenvalue)` (`Propagator::nested_otoc`).
    #[allow(clippy::too_many_arguments)]
    fn nested_otoc<'py>(
        &self,
        py: Python<'py>,
        butterfly: PyRef<'_, PyPropagator>,
        measurement: PyRef<'_, PyPropagator>,
        state: &Bound<'py, PyAny>,
        time: f64,
        steps: usize,
        order: usize,
        tolerance: f64,
    ) -> PyResult<(Bound<'py, PyAny>, (f64, f64), f64, Option<i8>)> {
        self.same_precision(&[&butterfly, &measurement])?;
        let input = input_state(&self.context, self.precision, state)?;
        let length = input.len();
        let (b, m): (
            &mandacaru_quantum::dynamics::Propagator,
            &mandacaru_quantum::dynamics::Propagator,
        ) = (&butterfly.inner, &measurement.inner);
        let mut scalars = (num_complex::Complex64::new(0., 0.), 0., None);
        let out = py
            .detach(|| {
                typed!(input, values => {
                    self.inner
                        .nested_otoc(&self.context, (b, m), values, (time, steps), (order, tolerance))
                        .map(|(state, correlator, measured, eigenvalue)| {
                            scalars = (correlator, measured, eigenvalue);
                            mandacaru_algebra::Amplitude::wrap(state)
                        })
                })
            })
            .map_err(error)?;
        Ok((
            state_array(py, &[length], out)?,
            (scalars.0.re, scalars.0.im),
            scalars.1,
            scalars.2,
        ))
    }
    /// `C^(2k)(j dt)`, `j < samples` (`Propagator::nested_otoc_series`).
    #[allow(clippy::too_many_arguments)]
    fn nested_otoc_series<'py>(
        &self,
        py: Python<'py>,
        butterfly: PyRef<'_, PyPropagator>,
        measurement: PyRef<'_, PyPropagator>,
        state: &Bound<'py, PyAny>,
        dt: f64,
        samples: usize,
        steps: usize,
        order: usize,
        tolerance: f64,
    ) -> PyResult<Bound<'py, numpy::PyArray1<num_complex::Complex64>>> {
        self.same_precision(&[&butterfly, &measurement])?;
        let input = input_state(&self.context, self.precision, state)?;
        let (b, m): (
            &mandacaru_quantum::dynamics::Propagator,
            &mandacaru_quantum::dynamics::Propagator,
        ) = (&butterfly.inner, &measurement.inner);
        let values = py
            .detach(|| {
                typed!(input, values => {
                    self.inner.nested_otoc_series(&self.context, (b, m), values, (dt, samples, steps), (order, tolerance))
                })
            })
            .map_err(error)?;
        Ok(numpy::PyArray1::from_vec(py, values))
    }

    /// Execute one dipole-kicked quantum echo (`mandacaru_engine::workflows::run_quantum_echo`).
    #[allow(clippy::too_many_arguments)]
    fn quantum_echo<'py>(
        &self,
        py: Python<'py>,
        kick: PyRef<'_, PyPropagator>,
        state: &Bound<'py, PyAny>,
        time: f64,
        tau_p: f64,
        steps: usize,
        kick_steps: usize,
        max_perturbation: f64,
        kick_norm_bound: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.same_precision(&[&kick])?;
        let input = input_state(&self.context, self.precision, state)?;
        let length = input.len();
        let kick_op: &mandacaru_quantum::dynamics::Propagator = &kick.inner;
        let mut meta = (C64::new(0.0, 0.0), 0.0, 0.0, C64::new(0.0, 0.0), 0.0);
        let echo_state = py
            .detach(|| {
                typed!(input, values => {
                    mandacaru_engine::workflows::run_quantum_echo(
                        &self.context,
                        &self.inner,
                        kick_op,
                        values,
                        mandacaru_engine::workflows::EchoParams {
                            time,
                            tau_p,
                            steps,
                            kick_steps,
                            max_perturbation,
                            kick_norm_bound,
                        },
                    )
                    .map(|res| {
                        meta = (
                            res.amplitude,
                            res.fidelity,
                            res.response,
                            res.correlation,
                            res.perturbation_bound,
                        );
                        mandacaru_algebra::Amplitude::wrap(res.state)
                    })
                })
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("state", state_array(py, &[length], echo_state)?)?;
        out.set_item("amplitude", (meta.0.re, meta.0.im))?;
        out.set_item("fidelity", meta.1)?;
        out.set_item("response", meta.2)?;
        out.set_item("correlation", (meta.3.re, meta.3.im))?;
        out.set_item("perturbation_bound", meta.4)?;
        Ok(out)
    }

    /// Sample the echo correlation and compute its Fourier spectrum view in one call.
    #[allow(clippy::too_many_arguments)]
    fn echo_spectrum<'py>(
        &self,
        py: Python<'py>,
        kick: PyRef<'_, PyPropagator>,
        state: &Bound<'py, PyAny>,
        dt: f64,
        samples: usize,
        steps: usize,
        remove_elastic: bool,
        window: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let hann = match window {
            "hann" => true,
            "none" => false,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "window must be 'hann' or 'none'",
                ))
            }
        };
        self.same_precision(&[&kick])?;
        let input = input_state(&self.context, self.precision, state)?;
        let kick_op: &mandacaru_quantum::dynamics::Propagator = &kick.inner;
        let (correlation, elastic, view) = py
            .detach(|| {
                typed!(input, values => {
                    mandacaru_engine::workflows::run_echo_spectrum(
                        &self.context,
                        &self.inner,
                        kick_op,
                        values,
                        mandacaru_engine::workflows::EchoSpectrumParams {
                            dt,
                            samples,
                            steps,
                            remove_elastic,
                            hann,
                        },
                    )
                })
            })
            .map_err(error)?;
        let out = super::workflows::spectrum_view_dict(py, view)?;
        out.set_item("correlation", numpy::PyArray1::from_vec(py, correlation))?;
        out.set_item("elastic", elastic)?;
        Ok(out)
    }

    /// Sample the nested OTOC correlator series and compute its Fourier spectrum view.
    #[allow(clippy::too_many_arguments)]
    fn nested_otoc_spectrum<'py>(
        &self,
        py: Python<'py>,
        butterfly: PyRef<'_, PyPropagator>,
        measurement: PyRef<'_, PyPropagator>,
        state: &Bound<'py, PyAny>,
        dt: f64,
        samples: usize,
        steps: usize,
        order: usize,
        tolerance: f64,
        window: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let hann = match window {
            "hann" => true,
            "none" => false,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "window must be 'hann' or 'none'",
                ))
            }
        };
        self.same_precision(&[&butterfly, &measurement])?;
        let input = input_state(&self.context, self.precision, state)?;
        let (b, m): (
            &mandacaru_quantum::dynamics::Propagator,
            &mandacaru_quantum::dynamics::Propagator,
        ) = (&butterfly.inner, &measurement.inner);
        let (correlation, view) = py
            .detach(|| {
                typed!(input, values => {
                    mandacaru_engine::workflows::run_nested_otoc_spectrum(
                        &self.context,
                        &self.inner,
                        b,
                        m,
                        values,
                        mandacaru_engine::workflows::OtocSpectrumParams {
                            dt,
                            samples,
                            steps,
                            order,
                            tolerance,
                            hann,
                        },
                    )
                })
            })
            .map_err(error)?;
        let out = super::workflows::spectrum_view_dict(py, view)?;
        out.set_item("correlation", numpy::PyArray1::from_vec(py, correlation))?;
        Ok(out)
    }
}
pub fn qpe<'py>(
    py: Python<'py>,
    operator: &super::quantum::PyOperator,
    state: &Bound<'py, PyAny>,
    evaluation_qubits: usize,
    window: [f64; 2],
    keep: bool,
    precision: Precision,
) -> PyResult<Bound<'py, PyDict>> {
    let input = input_state(&operator.context, precision, state)?;
    let length = input.len();
    let out = py
        .detach(|| {
            typed!(input, values => dynamics::qpe(
                &operator.context,
                &operator.inner,
                values,
                evaluation_qubits,
                window,
                keep,
            ))
        })
        .map_err(error)?;
    let result = PyDict::new(py);
    let bins = out.probabilities.as_slice().len();
    result.set_item(
        "probabilities",
        array(py, &[bins], out.probabilities.as_slice().to_vec())?,
    )?;
    if let Some(amplitudes) = out.amplitudes {
        result.set_item("amplitudes", state_array(py, &[bins, length], amplitudes)?)?;
    } else {
        result.set_item("amplitudes", py.None())?;
    }
    result.set_item("exact_energies", out.exact_energies)?;
    result.set_item("overlaps", out.overlaps)?;
    Ok(result)
}
pub fn mp2_result<'py>(
    py: Python<'py>,
    out: mandacaru_molecular::correlation::Mp2Result,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let o = out.occupied_occupations.as_slice().len();
    let v = out.virtual_occupations.as_slice().len();
    result.set_item("correlation_energy", out.correlation_energy)?;
    result.set_item(
        "occupied_occupations",
        array(py, &[o], out.occupied_occupations.as_slice().to_vec())?,
    )?;
    result.set_item(
        "virtual_occupations",
        array(py, &[v], out.virtual_occupations.as_slice().to_vec())?,
    )?;
    result.set_item(
        "rotation",
        array(py, &[o + v, o + v], out.rotation.as_slice().to_vec())?,
    )?;
    result.set_item(
        "occupied_density",
        array(py, &[o, o], out.occupied_density.as_slice().to_vec())?,
    )?;
    Ok(result)
}
pub fn mp2<'py>(
    py: Python<'py>,
    ctx: &Context,
    one: PyReadonlyArray2<'py, C64>,
    two: PyReadonlyArrayDyn<'py, C64>,
    occupied: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let m = one.shape()[0];
    if one.shape() != [m, m] || two.shape() != [m, m, m, m] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "MP2 requires square one-body and matching four-index integrals",
        ));
    }
    let (one, _one) = copy(ctx, &one)?;
    let (two, _two) = copy(ctx, &two)?;
    let out = py
        .detach(|| {
            // Integrals given without a lattice: a molecule's MP2, no occupied-level shift.
            mandacaru_molecular::correlation::natural_orbitals(ctx, m, &one, &two, occupied, 0.)
        })
        .map_err(error)?;
    mp2_result(py, out)
}
