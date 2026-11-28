use super::*;

#[pyclass(name = "PauliOperator", module = "mandacaru._native", frozen)]
pub struct PyOperator {
    pub context: Context,
    pub inner: Operator,
}
#[pymethods]
impl PyOperator {
    #[pyo3(signature=(state,evaluation_qubits,window,*,keep_amplitudes=true,precision="float64"))]
    fn qpe<'py>(
        &self,
        py: Python<'py>,
        state: &Bound<'py, PyAny>,
        evaluation_qubits: usize,
        window: [f64; 2],
        keep_amplitudes: bool,
        precision: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::advanced::qpe(
            py,
            self,
            state,
            evaluation_qubits,
            window,
            keep_amplitudes,
            parse_precision(precision)?,
        )
    }
    /// `(lo, hi)`: `window`, or the Gershgorin bound widened by `1 + 2/2^t` (`dynamics::qpe_window`).
    #[pyo3(signature=(evaluation_qubits, window=None))]
    fn qpe_window(
        &self,
        evaluation_qubits: usize,
        window: Option<[f64; 2]>,
    ) -> PyResult<(f64, f64)> {
        let [lo, hi] =
            mandacaru_quantum::dynamics::qpe_window(&self.inner, evaluation_qubits, window)
                .map_err(error)?;
        Ok((lo, hi))
    }
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.n
    }
    #[getter]
    fn terms(&self) -> Vec<(String, f64, f64)> {
        self.inner
            .labels()
            .into_iter()
            .map(|(l, c)| (l, c.re, c.im))
            .collect()
    }
    fn dagger(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.dagger(&self.context))
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            inner,
        })
    }
    #[pyo3(signature=(other,real=1.0,imaginary=0.0))]
    fn add(&self, py: Python<'_>, other: &Self, real: f64, imaginary: f64) -> PyResult<Self> {
        let inner = py
            .detach(|| {
                self.inner
                    .add(&self.context, &other.inner, C64::new(real, imaginary))
            })
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            inner,
        })
    }
    fn compose(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.compose(&self.context, &other.inner))
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            inner,
        })
    }
    fn commutator(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.commutator(&self.context, &other.inner))
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            inner,
        })
    }
    fn map_to(&self, py: Python<'_>, mapping: &str, num_particles: [usize; 2]) -> PyResult<Self> {
        let inner = py
            .detach(|| {
                Encoding::new(mapping, self.inner.n, num_particles)?
                    .map_operator(&self.context, &self.inner)
            })
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            inner,
        })
    }
    /// `(A + A^dagger) / 2`: the real parts of the coefficients.
    fn hermitian_part(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.hermitian_part(&self.context))
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            inner,
        })
    }
    /// The matrix on the whole register as a compressed-row sparse matrix.
    fn sparse_matrix(&self, py: Python<'_>) -> PyResult<crate::sparse::PyCSRMatrix> {
        let (d, csr) = py
            .detach(|| {
                let basis = Basis::register(&self.context, self.inner.n)?;
                let csr = self.inner.csr(&self.context, &basis)?;
                Ok::<_, mandacaru_math::Error>((basis.len(), csr))
            })
            .map_err(error)?;
        let nnz = csr.nnz;
        Ok(crate::sparse::PyCSRMatrix {
            inner: mandacaru_math::csr::ComplexCsr {
                rows: d,
                cols: d,
                offsets: csr.offsets.as_slice().to_vec(),
                columns: csr.columns.as_slice()[..nnz].to_vec(),
                values: csr.values.as_slice()[..nnz].to_vec(),
            },
        })
    }
    fn matrix<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let (d, out) = py
            .detach(|| {
                let basis = Basis::register(&self.context, self.inner.n)?;
                let out = self.inner.dense(&self.context, &basis)?;
                Ok::<_, mandacaru_math::Error>((basis.len(), out))
            })
            .map_err(error)?;
        array(py, &[d, d], out.as_slice().to_vec())
    }
    fn apply<'py>(
        &self,
        py: Python<'py>,
        state: PyReadonlyArray1<'py, C64>,
    ) -> PyResult<Array<'py, C64>> {
        let (input, _memory) = copy(&self.context, &state)?;
        let out = py
            .detach(|| {
                let basis = Basis::register(&self.context, self.inner.n)?;
                self.inner.apply(&self.context, &basis, &input)
            })
            .map_err(error)?;
        array(py, &[input.len()], out.as_slice().to_vec())
    }
}

/// Most energy evaluations the named optimizer can request, or `None` when
/// an objective call is not one energy evaluation (the gradient methods).
#[pyfunction]
#[pyo3(signature=(method,max_iterations,max_evaluations,track_best=true))]
pub fn optimizer_evaluation_bound(
    method: &str,
    max_iterations: usize,
    max_evaluations: usize,
    track_best: bool,
) -> PyResult<Option<usize>> {
    Ok(optimizer::Options {
        method: optimizer::Method::parse(method).map_err(error)?,
        max_iterations,
        max_evaluations,
        track_best,
        ..Default::default()
    }
    .evaluation_bound())
}
