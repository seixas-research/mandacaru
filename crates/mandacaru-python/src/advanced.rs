//! Thin boundaries for native dynamics and correlation.
use super::quantum::{
    input_state, parse_precision, reported, state_array, AnyComplex, AnyState, Input,
};
use super::{array, copy, error};
use mandacaru_algebra::Scalar;
use mandacaru_math::{storage::Precision, Context, Real, C64};
use mandacaru_quantum::dynamics;
use num_complex::Complex;
use numpy::{PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{prelude::*, types::PyDict};

/// A propagator at the precision of the states it takes and returns: a float32 propagator
/// rounds its Pauli terms once and does every step in float32.
enum Engine {
    Float64(dynamics::Propagator<f64>),
    Float32(dynamics::Propagator<f32>),
}
impl Engine {
    fn precision(&self) -> Precision {
        match self {
            Self::Float64(_) => Precision::Float64,
            Self::Float32(_) => Precision::Float32,
        }
    }
}
/// The states and the propagators of one call must all have one precision.
fn mismatch() -> mandacaru_math::Error {
    mandacaru_math::Error::Invalid(
        "every propagator and state of one workflow must have one precision".into(),
    )
}
/// Run `$body` with the propagator `$p` and the state `$values` of one precision.
macro_rules! with_one {
    ($engine:expr, $input:expr, $p:ident, $values:ident => $body:expr) => {
        match ($engine, &$input) {
            (Engine::Float64($p), Input::Float64($values, _)) => $body,
            (Engine::Float32($p), Input::Float32($values, _)) => $body,
            _ => Err(mismatch()),
        }
    };
}
/// The same with a second propagator `$q`.
macro_rules! with_two {
    ($engine:expr, $other:expr, $input:expr, $p:ident, $q:ident, $values:ident => $body:expr) => {
        match ($engine, $other, &$input) {
            (Engine::Float64($p), Engine::Float64($q), Input::Float64($values, _)) => $body,
            (Engine::Float32($p), Engine::Float32($q), Input::Float32($values, _)) => $body,
            _ => Err(mismatch()),
        }
    };
}
/// The same with two further propagators `$b` and `$m`.
macro_rules! with_three {
    ($engine:expr, $first:expr, $second:expr, $input:expr, $p:ident, $b:ident, $m:ident, $values:ident => $body:expr) => {
        match ($engine, $first, $second, &$input) {
            (
                Engine::Float64($p),
                Engine::Float64($b),
                Engine::Float64($m),
                Input::Float64($values, _),
            ) => $body,
            (
                Engine::Float32($p),
                Engine::Float32($b),
                Engine::Float32($m),
                Input::Float32($values, _),
            ) => $body,
            _ => Err(mismatch()),
        }
    };
}

#[pyclass(name = "Propagator", module = "mandacaru._native", frozen)]
pub struct PyPropagator {
    context: Context,
    inner: Engine,
}
impl PyPropagator {
    fn same_precision(&self, others: &[&PyPropagator]) -> PyResult<()> {
        if others
            .iter()
            .any(|other| other.inner.precision() != self.inner.precision())
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "every propagator of one workflow must store states at one precision",
            ));
        }
        Ok(())
    }
    fn precision_of(&self) -> Precision {
        self.inner.precision()
    }
}

/// The terms of a Python call as the complex coefficients of the run's type, rounded once.
fn terms_in<T: Real>(terms: Vec<(String, f64, f64)>) -> Vec<(String, Complex<T>)> {
    terms
        .into_iter()
        .map(|(label, re, im)| (label, Complex::new(T::constant(re), T::constant(im))))
        .collect()
}

impl PyPropagator {
    pub fn new(
        context: &Context,
        n: usize,
        terms: Vec<(String, f64, f64)>,
        order: usize,
        precision: &str,
    ) -> PyResult<Self> {
        let inner = match parse_precision(precision)? {
            Precision::Float64 => Engine::Float64(
                dynamics::Propagator::new(context, n, &terms_in::<f64>(terms), order)
                    .map_err(error)?,
            ),
            Precision::Float32 => Engine::Float32(
                dynamics::Propagator::new(context, n, &terms_in::<f32>(terms), order)
                    .map_err(error)?,
            ),
        };
        Ok(Self {
            context: context.clone(),
            inner,
        })
    }
}
/// A complex value as the pair of Python floats it leaves the run as.
fn pair<T: Real>(value: Complex<T>) -> (f64, f64) {
    (value.re.report(), value.im.report())
}
#[pymethods]
impl PyPropagator {
    fn schedule(&self) -> (f64, Vec<(String, f64)>) {
        match &self.inner {
            Engine::Float64(p) => p.schedule(),
            Engine::Float32(p) => {
                let (phase, rotations) = p.schedule();
                (
                    phase.report(),
                    rotations
                        .into_iter()
                        .map(|(label, angle)| (label, angle.report()))
                        .collect(),
                )
            }
        }
    }

    /// `(global phase, [(label, angle)])` of an exported circuit of `steps` slices of `time`:
    /// the angles of one slice (`Propagator::circuit_plan`).
    fn circuit_plan(&self, time: f64, steps: usize) -> PyResult<(f64, Vec<(String, f64)>)> {
        match &self.inner {
            Engine::Float64(p) => p.circuit_plan(time, steps).map_err(error),
            Engine::Float32(p) => {
                let (phase, rotations) = p
                    .circuit_plan(<f32 as Real>::constant(time), steps)
                    .map_err(error)?;
                Ok((
                    phase.report(),
                    rotations
                        .into_iter()
                        .map(|(label, angle)| (label, angle.report()))
                        .collect(),
                ))
            }
        }
    }

    #[getter]
    fn precision(&self) -> &'static str {
        self.precision_of().name()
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
        let input = input_state(&self.context, self.precision_of(), state)?;
        let length = input.len();
        let out = py
            .detach(|| {
                with_one!(&self.inner, input, p, values => {
                    p.evolve(&self.context, values, Real::constant(time), steps, inverse, normalized)
                        .map(|buffer| AnyState::from(mandacaru_algebra::State::new(buffer)))
                })
            })
            .map_err(error)?;
        out.array(py, &[length])
    }
    fn apply<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let input = input_state(&self.context, self.precision_of(), state)?;
        let length = input.len();
        let out = py
            .detach(|| {
                with_one!(&self.inner, input, p, values => {
                    p.apply(&self.context, values)
                        .map(|buffer| AnyState::from(mandacaru_algebra::State::new(buffer)))
                })
            })
            .map_err(error)?;
        out.array(py, &[length])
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
    ) -> PyResult<Bound<'py, PyAny>> {
        self.same_precision(&[&kick])?;
        let input = input_state(&self.context, self.precision_of(), state)?;
        let kick_engine = &kick.inner;
        let values = py
            .detach(|| {
                with_two!(&self.inner, kick_engine, input, p, k, values => {
                    p.echo_correlation(&self.context, k, values, Real::constant(dt), samples, steps)
                        .map(AnyComplex::from)
                })
            })
            .map_err(error)?;
        values.array(py, &[samples])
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
        let input = input_state(&self.context, self.precision_of(), state)?;
        let length = input.len();
        let (butterfly_engine, measurement_engine) = (&butterfly.inner, &measurement.inner);
        let (out, scalars) = py
            .detach(|| {
                with_three!(&self.inner, butterfly_engine, measurement_engine, input, p, b, m, values => {
                    p.nested_otoc(
                        &self.context,
                        (b, m),
                        values,
                        (Real::constant(time), steps),
                        (order, Real::constant(tolerance)),
                    )
                    .map(|(state, correlator, measured, eigenvalue)| {
                        (
                            AnyState::from(mandacaru_algebra::State::new(state)),
                            (pair(correlator), measured.report(), eigenvalue),
                        )
                    })
                })
            })
            .map_err(error)?;
        Ok((out.array(py, &[length])?, scalars.0, scalars.1, scalars.2))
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
    ) -> PyResult<Bound<'py, PyAny>> {
        self.same_precision(&[&butterfly, &measurement])?;
        let input = input_state(&self.context, self.precision_of(), state)?;
        let (butterfly_engine, measurement_engine) = (&butterfly.inner, &measurement.inner);
        let values = py
            .detach(|| {
                with_three!(&self.inner, butterfly_engine, measurement_engine, input, p, b, m, values => {
                    p.nested_otoc_series(
                        &self.context,
                        (b, m),
                        values,
                        (Real::constant(dt), samples, steps),
                        (order, Real::constant(tolerance)),
                    )
                    .map(AnyComplex::from)
                })
            })
            .map_err(error)?;
        values.array(py, &[samples])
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
        let input = input_state(&self.context, self.precision_of(), state)?;
        let length = input.len();
        let params = mandacaru_engine::workflows::EchoParams {
            time,
            tau_p,
            steps,
            kick_steps,
            max_perturbation,
            kick_norm_bound,
        };
        let kick_engine = &kick.inner;
        let (echo_state, meta) = py
            .detach(|| {
                with_two!(&self.inner, kick_engine, input, p, k, values => {
                    mandacaru_engine::workflows::run_quantum_echo(&self.context, p, k, values, params)
                        .map(|res| {
                            (
                                AnyState::from(mandacaru_algebra::State::new(res.state)),
                                (
                                    pair(res.amplitude),
                                    res.fidelity.report(),
                                    res.response.report(),
                                    pair(res.correlation),
                                    res.perturbation_bound.report(),
                                ),
                            )
                        })
                })
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("state", echo_state.array(py, &[length])?)?;
        out.set_item("amplitude", meta.0)?;
        out.set_item("fidelity", meta.1)?;
        out.set_item("response", meta.2)?;
        out.set_item("correlation", meta.3)?;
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
        let input = input_state(&self.context, self.precision_of(), state)?;
        let params = mandacaru_engine::workflows::EchoSpectrumParams {
            dt,
            samples,
            steps,
            remove_elastic,
            hann,
        };
        match (&self.inner, &kick.inner, &input) {
            (Engine::Float64(p), Engine::Float64(k), Input::Float64(values, _)) => {
                let (correlation, elastic, view) = py
                    .detach(|| {
                        mandacaru_engine::workflows::run_echo_spectrum(
                            &self.context,
                            p,
                            k,
                            values,
                            params,
                        )
                    })
                    .map_err(error)?;
                let out = super::workflows::spectrum_view_dict(py, view)?;
                out.set_item("correlation", numpy::PyArray1::from_vec(py, correlation))?;
                out.set_item("elastic", elastic.report())?;
                Ok(out)
            }
            (Engine::Float32(p), Engine::Float32(k), Input::Float32(values, _)) => {
                let (correlation, elastic, view) = py
                    .detach(|| {
                        mandacaru_engine::workflows::run_echo_spectrum(
                            &self.context,
                            p,
                            k,
                            values,
                            params,
                        )
                    })
                    .map_err(error)?;
                let out = super::workflows::spectrum_view_dict(py, view)?;
                out.set_item("correlation", numpy::PyArray1::from_vec(py, correlation))?;
                out.set_item("elastic", elastic.report())?;
                Ok(out)
            }
            _ => Err(error(mismatch())),
        }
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
        let input = input_state(&self.context, self.precision_of(), state)?;
        let params = mandacaru_engine::workflows::OtocSpectrumParams {
            dt,
            samples,
            steps,
            order,
            tolerance,
            hann,
        };
        match (&self.inner, &butterfly.inner, &measurement.inner, &input) {
            (
                Engine::Float64(p),
                Engine::Float64(b),
                Engine::Float64(m),
                Input::Float64(values, _),
            ) => {
                let (correlation, view) = py
                    .detach(|| {
                        mandacaru_engine::workflows::run_nested_otoc_spectrum(
                            &self.context,
                            p,
                            b,
                            m,
                            values,
                            params,
                        )
                    })
                    .map_err(error)?;
                let out = super::workflows::spectrum_view_dict(py, view)?;
                out.set_item("correlation", numpy::PyArray1::from_vec(py, correlation))?;
                Ok(out)
            }
            (
                Engine::Float32(p),
                Engine::Float32(b),
                Engine::Float32(m),
                Input::Float32(values, _),
            ) => {
                let (correlation, view) = py
                    .detach(|| {
                        mandacaru_engine::workflows::run_nested_otoc_spectrum(
                            &self.context,
                            p,
                            b,
                            m,
                            values,
                            params,
                        )
                    })
                    .map_err(error)?;
                let out = super::workflows::spectrum_view_dict(py, view)?;
                out.set_item("correlation", numpy::PyArray1::from_vec(py, correlation))?;
                Ok(out)
            }
            _ => Err(error(mismatch())),
        }
    }
}
/// The QPE of a Pauli operator at the precision of `state` (a float32 call rounds the operator
/// and the window once and does every step in float32).
pub fn qpe<'py>(
    py: Python<'py>,
    operator: &super::quantum::PyOperator,
    state: &Bound<'py, PyAny>,
    evaluation_qubits: usize,
    window: [f64; 2],
    keep: bool,
    precision: Precision,
) -> PyResult<Bound<'py, PyDict>> {
    fn run<'py, T: Scalar + numpy::Element>(
        py: Python<'py>,
        context: &Context,
        operator: &mandacaru_algebra::Operator<T>,
        values: &[Complex<T>],
        evaluation_qubits: usize,
        window: [f64; 2],
        keep: bool,
    ) -> PyResult<Bound<'py, PyDict>>
    where
        Complex<T>: numpy::Element,
    {
        let out = py
            .detach(|| {
                dynamics::qpe(
                    context,
                    operator,
                    values,
                    evaluation_qubits,
                    [T::constant(window[0]), T::constant(window[1])],
                    keep,
                )
            })
            .map_err(error)?;
        let result = PyDict::new(py);
        let bins = out.probabilities.as_slice().len();
        result.set_item(
            "probabilities",
            array(py, &[bins], out.probabilities.as_slice().to_vec())?,
        )?;
        if let Some(amplitudes) = out.amplitudes {
            result.set_item(
                "amplitudes",
                state_array(py, &[bins, values.len()], amplitudes)?,
            )?;
        } else {
            result.set_item("amplitudes", py.None())?;
        }
        result.set_item(
            "exact_energies",
            out.exact_energies.as_deref().map(reported),
        )?;
        result.set_item("overlaps", out.overlaps.as_deref().map(reported))?;
        Ok(result)
    }
    let input = input_state(&operator.context, precision, state)?;
    match &input {
        Input::Float64(values, _) => run(
            py,
            &operator.context,
            &operator.inner,
            values,
            evaluation_qubits,
            window,
            keep,
        ),
        Input::Float32(values, _) => {
            let terms: Vec<(String, Complex<f32>)> = operator
                .inner
                .labels()
                .into_iter()
                .map(|(label, c)| {
                    (
                        label,
                        Complex::new(<f32 as Real>::constant(c.re), <f32 as Real>::constant(c.im)),
                    )
                })
                .collect();
            let rounded = mandacaru_algebra::Operator::<f32>::new(
                &operator.context,
                operator.inner.n,
                &terms,
            )
            .map_err(error)?;
            run(
                py,
                &operator.context,
                &rounded,
                values,
                evaluation_qubits,
                window,
                keep,
            )
        }
    }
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
