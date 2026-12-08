use super::error;
use mandacaru_core::persistence::Document;
use mandacaru_math::Context;
use pyo3::{prelude::*, types::PyDict};
use std::{path::Path, sync::Mutex};

#[pyclass(name = "Snapshot", module = "mandacaru._native", frozen)]
pub struct PySnapshot {
    pub context: Context,
    pub inner: Document,
}
#[pymethods]
impl PySnapshot {
    #[getter]
    fn json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.text()).map_err(error)
    }
    /// Whether the snapshot records a spinor model (`problem` then builds a spinor problem).
    #[getter]
    fn spinor(&self) -> bool {
        self.inner.spinor()
    }
    fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        // On a group of ranks only the rank 0 writes.
        if !crate::group::writes_output() {
            return Ok(());
        }
        py.detach(|| self.inner.save(Path::new(path)))
            .map_err(error)
    }
    #[pyo3(signature = (path, compression = "zstd"))]
    fn save_parquet(&self, py: Python<'_>, path: &str, compression: &str) -> PyResult<()> {
        let codec = mandacaru_parquet::Codec::parse(compression).map_err(error)?;
        if !crate::group::writes_output() {
            return Ok(());
        }
        py.detach(|| {
            self.inner
                .save_parquet(&self.context, Path::new(path), codec)
        })
        .map_err(error)
    }
    #[pyo3(signature=(*,precision="float64"))]
    fn state<'py>(&self, py: Python<'py>, precision: &str) -> PyResult<Bound<'py, PyAny>> {
        use super::quantum::AnyState;
        let precision = super::quantum::parse_precision(precision)?;
        let state = py
            .detach(|| match precision {
                mandacaru_math::storage::Precision::Float64 => {
                    self.inner.state::<f64>(&self.context).map(AnyState::from)
                }
                mandacaru_math::storage::Precision::Float32 => {
                    self.inner.state::<f32>(&self.context).map(AnyState::from)
                }
            })
            .map_err(error)?;
        let len = state.len();
        state.array(py, &[len])
    }
    fn expectation(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| self.inner.expectation::<f64>(&self.context))
            .map_err(error)
    }
    #[pyo3(signature=(*,sector=true,symmetry_sector=false,dense=false,include_singles=true,sparse=false,pool="fermionic",precision="float64",taper=false,register_free=false))]
    fn problem(
        &self,
        py: Python<'_>,
        sector: bool,
        symmetry_sector: bool,
        dense: bool,
        include_singles: bool,
        sparse: bool,
        pool: &str,
        precision: &str,
        taper: bool,
        register_free: bool,
    ) -> PyResult<super::quantum::PyQuantumProblem> {
        let precision = super::quantum::parse_precision(precision)?;
        if register_free && (sparse || dense) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a dense or sparse Hamiltonian matrix needs a state-vector register; a register-free (shot-based) problem builds none",
            ));
        }
        let space =
            crate::group::problem_space(register_free, sector, symmetry_sector).map_err(error)?;
        let shape = super::quantum::Shape {
            pool,
            taper,
            symmetry_sector,
            dense,
            sparse,
            include_singles,
        };
        let inner = super::quantum::by_precision!(precision, T => {
            let built = py
                .detach(|| {
                    self.inner.problem_in::<T>(
                        &self.context,
                        space,
                        dense && !symmetry_sector,
                        include_singles,
                    )
                })
                .map_err(error)?;
            super::quantum::shaped(py, built, &shape)?
        });
        Ok(super::quantum::PyQuantumProblem { inner })
    }
}
#[pyclass(name = "RunLedger", module = "mandacaru._native", frozen)]
pub struct PyLedger {
    pub inner: Mutex<mandacaru_quantum::measurement::RunLedger>,
}
#[pymethods]
impl PyLedger {
    fn reserve(&self, py: Python<'_>, jobs: u64, shots: u64) -> PyResult<Vec<u64>> {
        py.detach(|| {
            self.inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reserve(jobs, shots)
        })
        .map_err(error)
    }
    fn finish(&self, py: Python<'_>, ticket: u64, success: bool) -> PyResult<()> {
        py.detach(|| {
            self.inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .finish(ticket, success)
        })
        .map_err(error)
    }
    #[getter]
    fn usage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let usage = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .usage
            .clone();
        let out = PyDict::new(py);
        out.set_item("attempted_jobs", usage.attempted_jobs)?;
        out.set_item("completed_jobs", usage.completed_jobs)?;
        out.set_item("failed_jobs", usage.failed_jobs)?;
        out.set_item("total_shots", usage.total_shots)?;
        Ok(out)
    }
}
