//! Bindings of workflow orchestration (`mandacaru_engine::workflows`, `quantum::dynamics`,
//! `quantum::term_lists`, and `math::numpy_rules`): Fourier spectrum views, echo peaks, QPE
//! readout / collapsed state / exact comparison, energy-level differences, state scaling, and
//! real Pauli terms. Validated copies in, owned arrays out.
use crate::arrays::{array, error, layout};
use crate::context::default_context;
use mandacaru_engine::workflows as engine_workflows;
use mandacaru_math::{derived, numpy_rules, C64};
use mandacaru_quantum::{dynamics, term_lists};
use numpy::{Complex32, IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyDict};

fn floats(input: &PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    layout(input)?;
    Ok(input.as_slice()?.to_vec())
}

/// A run type whose series reach Python as NumPy arrays of the run's own precision: float64 and
/// complex128 at float64, float32 and complex64 at float32. The scalars a spectrum reports
/// (`resolution`, `nyquist`, the elastic part) are Python floats.
pub(crate) trait Series: mandacaru_algebra::Scalar + numpy::Element
where
    num_complex::Complex<Self>: numpy::Element,
{
}
impl Series for f64 {}
impl Series for f32 {}

/// Convert an engine `SpectrumView` into a Python dict with owned NumPy arrays of the run's
/// precision (float64 and complex128, or float32 and complex64).
pub(crate) fn spectrum_view_dict<'py, T: Series>(
    py: Python<'py>,
    view: engine_workflows::SpectrumView<T>,
) -> PyResult<Bound<'py, PyDict>>
where
    num_complex::Complex<T>: numpy::Element,
{
    let out = PyDict::new(py);
    out.set_item("energies", view.energies.into_pyarray(py))?;
    out.set_item("amplitudes", view.amplitudes.into_pyarray(py))?;
    out.set_item("intensities", view.intensities.into_pyarray(py))?;
    out.set_item("times", view.times.into_pyarray(py))?;
    out.set_item("resolution", view.resolution.report())?;
    out.set_item("nyquist", view.nyquist.report())?;
    Ok(out)
}

/// Complete Fourier spectrum view (`energies`, `amplitudes`, `intensities`, `times`,
/// `resolution`, `nyquist`) of a uniformly sampled correlation series.
#[pyfunction]
#[pyo3(signature = (signal, dt, *, elastic = 0.0, window = "hann"))]
pub fn fourier_spectrum<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, numpy::Complex64>,
    dt: f64,
    elastic: f64,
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
    layout(&signal)?;
    let signal = signal.as_slice()?.to_vec();
    let ctx = default_context(Some(1))?;
    let view = py
        .detach(|| engine_workflows::fourier_spectrum_view(&ctx, &signal, dt, elastic, hann))
        .map_err(error)?;
    spectrum_view_dict(py, view)
}

/// The positive-energy peak indices of an echo spectrum (`dynamics::echo_peaks`).
#[pyfunction]
pub fn echo_peaks<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    intensities: PyReadonlyArray1<'py, f64>,
    relative_threshold: f64,
) -> PyResult<crate::arrays::Array<'py, i64>> {
    let (energies, intensities) = (floats(&energies)?, floats(&intensities)?);
    let peaks = dynamics::echo_peaks(&energies, &intensities, relative_threshold).map_err(error)?;
    let count = peaks.len();
    array(py, &[count], peaks.into_iter().map(|i| i as i64).collect())
}

/// `{"phases", "energies", "peaks", "resolution"}` of a QPE register (`dynamics::qpe_readout`).
#[pyfunction]
pub fn qpe_readout<'py>(
    py: Python<'py>,
    probabilities: PyReadonlyArray1<'py, f64>,
    evaluation: usize,
    lo: f64,
    hi: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let probabilities = floats(&probabilities)?;
    let readout = dynamics::qpe_readout(&probabilities, evaluation, [lo, hi]).map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("phases", readout.phases.into_pyarray(py))?;
    out.set_item("energies", readout.energies.into_pyarray(py))?;
    out.set_item("peaks", readout.peaks)?;
    out.set_item("resolution", readout.resolution)?;
    Ok(out)
}

/// The probability in the ground eigenspace (`dynamics::qpe_ground_overlap`).
#[pyfunction]
pub fn qpe_ground_overlap(
    exact: PyReadonlyArray1<'_, f64>,
    overlaps: PyReadonlyArray1<'_, f64>,
    hartree: bool,
) -> PyResult<f64> {
    dynamics::qpe_ground_overlap(&floats(&exact)?, &floats(&overlaps)?, hartree).map_err(error)
}

/// Collapsed normalized system-register state for QPE evaluation bin `index` (or the most
/// probable bin when `index` is `None`), preserving the complex64/complex128 dtype.
#[pyfunction]
#[pyo3(signature = (probabilities, amplitudes, index = None))]
pub fn qpe_collapsed_state<'py>(
    py: Python<'py>,
    probabilities: PyReadonlyArray1<'py, f64>,
    amplitudes: &Bound<'py, PyAny>,
    index: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let probs = floats(&probabilities)?;
    let bin = engine_workflows::qpe_select_bin(&probs, index).map_err(error)?;
    if let Ok(arr) = amplitudes.extract::<PyReadonlyArray2<'py, numpy::Complex64>>() {
        layout(&arr)?;
        let rows = arr.shape()[0];
        let cols = arr.shape()[1];
        if bin >= rows {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "index {bin} is out of bounds for axis 0 with size {rows}"
            )));
        }
        let slice = &arr.as_slice()?[bin * cols..(bin + 1) * cols];
        let norm = slice
            .iter()
            .map(|v| v.re * v.re + v.im * v.im)
            .sum::<f64>()
            .sqrt();
        if norm == 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "evaluation bin {bin} has zero probability"
            )));
        }
        let out: Vec<numpy::Complex64> = slice
            .iter()
            .map(|v| numpy_rules::divide_by_real(C64::new(v.re, v.im), norm))
            .map(|z| numpy::Complex64::new(z.re, z.im))
            .collect();
        Ok(out.into_pyarray(py).into_any())
    } else if let Ok(arr) = amplitudes.extract::<PyReadonlyArray2<'py, Complex32>>() {
        layout(&arr)?;
        let rows = arr.shape()[0];
        let cols = arr.shape()[1];
        if bin >= rows {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "index {bin} is out of bounds for axis 0 with size {rows}"
            )));
        }
        let slice = &arr.as_slice()?[bin * cols..(bin + 1) * cols];
        let norm = slice
            .iter()
            .map(|v| {
                let re = f64::from(v.re);
                let im = f64::from(v.im);
                re * re + im * im
            })
            .sum::<f64>()
            .sqrt();
        if norm == 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "evaluation bin {bin} has zero probability"
            )));
        }
        let out: Vec<Complex32> = slice
            .iter()
            .map(|&v| numpy_rules::divide_by_real_single(v, norm))
            .collect();
        Ok(out.into_pyarray(py).into_any())
    } else {
        Err(PyTypeError::new_err(
            "amplitudes must be a two-dimensional complex64 or complex128 array",
        ))
    }
}

/// `(exact_ground_energy, reading_error)` for QPE summary reporting.
#[pyfunction]
pub fn qpe_exact_comparison(
    exact_energies: PyReadonlyArray1<'_, f64>,
    energy: f64,
) -> PyResult<(f64, f64)> {
    engine_workflows::qpe_exact_comparison(&floats(&exact_energies)?, energy).map_err(error)
}

/// `(excitation_energies, gaps)` from a sequence of energy levels, optionally converted
/// from `from_unit` to `to_unit`.
#[pyfunction]
#[pyo3(signature = (energies, from_unit = None, to_unit = None))]
pub fn energy_level_differences<'py>(
    py: Python<'py>,
    energies: Vec<f64>,
    from_unit: Option<&str>,
    to_unit: Option<&str>,
) -> PyResult<(
    Bound<'py, numpy::PyArray1<f64>>,
    Bound<'py, numpy::PyArray1<f64>>,
)> {
    let (rel, gaps) =
        engine_workflows::energy_level_differences(&energies, from_unit, to_unit).map_err(error)?;
    Ok((rel.into_pyarray(py), gaps.into_pyarray(py)))
}

/// `state / divisor` of a complex64 or complex128 state by a Python float, by NumPy's complex
/// quotient (`numpy_rules::divide_by_real`), in the state's own dtype.
#[pyfunction]
pub fn divide_state<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    divisor: f64,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(values) = state.extract::<PyReadonlyArray1<'py, numpy::Complex64>>() {
        layout(&values)?;
        let out: Vec<numpy::Complex64> = values
            .as_slice()?
            .iter()
            .map(|v| numpy_rules::divide_by_real(C64::new(v.re, v.im), divisor))
            .map(|z| numpy::Complex64::new(z.re, z.im))
            .collect();
        Ok(out.into_pyarray(py).into_any())
    } else if let Ok(values) = state.extract::<PyReadonlyArray1<'py, Complex32>>() {
        layout(&values)?;
        let out: Vec<Complex32> = values
            .as_slice()?
            .iter()
            .map(|&v| numpy_rules::divide_by_real_single(v, divisor))
            .collect();
        Ok(out.into_pyarray(py).into_any())
    } else {
        Err(PyTypeError::new_err(
            "a state must be a one-dimensional complex64 or complex128 array",
        ))
    }
}

/// `(terms, norm_bound)`: the real terms of a Hermitian Pauli sum and the sum of their magnitudes
/// (`term_lists::real_pauli_terms`). Terms cross as `(label, re, im)`.
#[pyfunction]
pub fn real_pauli_terms(
    n_qubits: usize,
    terms: Vec<(String, f64, f64)>,
) -> PyResult<(Vec<(String, f64)>, f64)> {
    let terms: Vec<(String, C64)> = terms
        .into_iter()
        .map(|(k, re, im)| (k, C64::new(re, im)))
        .collect();
    term_lists::real_pauli_terms(n_qubits, &terms).map_err(error)
}

/// The sizes of a QPE simulation of `system + evaluation` qubits against `available` bytes
/// (`dynamics::qpe_memory`): `statevector`, `working`, `unitary`, `dense`, `total`, `qubits`
/// (`system + evaluation`), `fraction` (`total / available`, `None` for no available memory) and
/// `gibibytes` (the available memory).
#[pyfunction]
#[pyo3(signature = (system, evaluation, available, dense = None, precision = "float64"))]
fn qpe_memory_report<'py>(
    py: Python<'py>,
    system: usize,
    evaluation: usize,
    available: u128,
    dense: Option<bool>,
    precision: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let bytes: u128 = match precision {
        "float64" => 16,
        "float32" => 8,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "precision must be 'float32' or 'float64', not {other:?}"
            )))
        }
    };
    let memory = dynamics::qpe_memory(system, evaluation, dense, bytes).map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("statevector", memory.statevector)?;
    out.set_item("working", memory.working)?;
    out.set_item("unitary", memory.unitary)?;
    out.set_item("dense", memory.dense)?;
    out.set_item("total", memory.total())?;
    out.set_item("qubits", system + evaluation)?;
    out.set_item(
        "fraction",
        (available > 0).then(|| memory.total() as f64 / available as f64),
    )?;
    out.set_item("gibibytes", derived::gibibytes(available))?;
    Ok(out)
}

/// `(shift, time)` of the QPE unitary of the window `[lo, hi]` (`dynamics::qpe_unitary`).
#[pyfunction]
fn qpe_unitary(lo: f64, hi: f64) -> PyResult<(f64, f64)> {
    dynamics::qpe_unitary(lo, hi).map_err(error)
}

/// `(width, system wires)` of a QPE circuit (`dynamics::qpe_layout`).
#[pyfunction]
fn qpe_layout(evaluation: usize, system: usize) -> PyResult<(usize, Vec<usize>)> {
    dynamics::qpe_layout(evaluation, system).map_err(error)
}

/// The qubits of a state vector of `amplitudes` entries (`dynamics::state_qubits`).
#[pyfunction]
fn state_qubits(amplitudes: usize) -> PyResult<usize> {
    dynamics::state_qubits(amplitudes).map_err(error)
}

/// The global phase of a Pauli string with real sign `sign`, optionally added to `current`
/// (`dynamics::sign_phase`).
#[pyfunction]
#[pyo3(signature = (sign, current = 0.0))]
fn sign_phase(sign: f64, current: f64) -> f64 {
    let phase = dynamics::sign_phase(sign);
    if current == 0.0 {
        phase
    } else {
        derived::total(&[current, phase])
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fourier_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(qpe_memory_report, m)?)?;
    m.add_function(wrap_pyfunction!(qpe_unitary, m)?)?;
    m.add_function(wrap_pyfunction!(qpe_layout, m)?)?;
    m.add_function(wrap_pyfunction!(state_qubits, m)?)?;
    m.add_function(wrap_pyfunction!(sign_phase, m)?)?;
    m.add_function(wrap_pyfunction!(echo_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(qpe_readout, m)?)?;
    m.add_function(wrap_pyfunction!(qpe_ground_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(qpe_collapsed_state, m)?)?;
    m.add_function(wrap_pyfunction!(qpe_exact_comparison, m)?)?;
    m.add_function(wrap_pyfunction!(energy_level_differences, m)?)?;
    m.add_function(wrap_pyfunction!(divide_state, m)?)?;
    m.add_function(wrap_pyfunction!(real_pauli_terms, m)?)?;
    Ok(())
}
