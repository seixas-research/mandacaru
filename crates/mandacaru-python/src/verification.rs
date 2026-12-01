//! Symmetry verification of measured bit strings (`mandacaru_quantum::verification`): the
//! object a sampling device reads its counts through. No numerics here.
use super::arrays::error;
use mandacaru_quantum::verification::Verifier;
use pyo3::exceptions::{PyAttributeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

/// The Z2 symmetries of a measured problem and the tally of what checking them did. The device's
/// reader (`Context.count_statistics`) and the executing solver hold the same object.
#[pyclass(name = "Verifier", module = "mandacaru._native", frozen)]
pub struct PyVerifier {
    pub inner: Arc<Verifier>,
}

#[pymethods]
impl PyVerifier {
    /// The one line of the run log: what verification did to the shots read so far.
    fn text(&self) -> PyResult<String> {
        Ok(self.inner.report().map_err(error)?.text())
    }
}

impl PyVerifier {
    pub(crate) fn new(inner: Verifier) -> Self {
        Self {
            inner: Arc::new(inner),
        }
    }
}

/// The verifier an executor reads its counts through (its `verifier` attribute), `None` when the
/// run post-selects on nothing. An executor that takes `shots` per basis reads bit strings, so it
/// must declare the attribute (`None` for no verification): without it the run would go
/// unverified whatever the caller asked, and it is refused by name. An exact executor (no
/// shots) reads no bit strings and needs none. An attribute of another type and any error
/// other than the attribute being absent are errors, never ignored.
pub(crate) fn of_executor(
    py: Python<'_>,
    executor: &Py<PyAny>,
    shots: u64,
) -> PyResult<Option<Arc<Verifier>>> {
    let found = match executor.bind(py).getattr("verifier") {
        Ok(found) => found,
        Err(missing) if missing.is_instance_of::<PyAttributeError>(py) => {
            return if shots == 0 {
                Ok(None)
            } else {
                Err(PyValueError::new_err(format!(
                    "the circuit executor takes {shots} shots per basis but declares no \
                     `verifier` attribute: a sampling executor must set it, to the verifier it \
                     reads its counts through or to None, so that a run that asked for \
                     symmetry_verification is never executed unverified"
                )))
            };
        }
        Err(other) => return Err(other),
    };
    if found.is_none() {
        return Ok(None);
    }
    Ok(Some(
        found.extract::<PyRef<'_, PyVerifier>>()?.inner.clone(),
    ))
}
