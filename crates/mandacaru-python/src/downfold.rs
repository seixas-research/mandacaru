//! The downfolded many-body problem of a Wannier fragment as owned arrays. No numerics here:
//! `mandacaru_periodic::wannier::downfold` builds the problem, this only hands it over.
use super::{array, error, Array};
use mandacaru_math::C64;
use mandacaru_periodic::{wannier::downfold::problem::Matrix, wannier::downfold::Downfolded};
use pyo3::{prelude::*, types::PyDict};

#[pyclass(name = "Downfolded", module = "mandacaru._native", frozen)]
pub struct PyDownfolded {
    pub inner: Downfolded,
    pub screening: Option<String>,
    pub coulomb: String,
}

fn stacked(matrices: &[Matrix]) -> Vec<C64> {
    matrices
        .iter()
        .flat_map(|m| (0..m.nrows()).flat_map(move |i| (0..m.ncols()).map(move |j| m[(i, j)])))
        .collect()
}

#[pymethods]
impl PyDownfolded {
    /// The fragment's modes `(function, (R1, R2, R3))`.
    #[getter]
    fn functions(&self) -> Vec<(usize, [i64; 3])> {
        self.inner.problem.modes.clone()
    }
    /// One channel for a restricted or spinor crystal, two (up, down) for a spin-polarized one.
    #[getter]
    fn spins(&self) -> usize {
        self.inner.problem.spins
    }
    /// True when the downfolded modes are two-component spinor orbitals (spin-orbital integrals).
    #[getter]
    fn spinor(&self) -> bool {
        self.inner.problem.spinor
    }
    #[getter]
    fn n_spatial_orbitals(&self) -> usize {
        self.inner.problem.n
    }
    /// The spatial orbitals: the spin pairs of a spinor fragment (`Problem::spatial_orbitals`).
    #[getter]
    fn spatial_orbitals(&self) -> PyResult<usize> {
        self.inner.problem.spatial_orbitals().map_err(error)
    }
    /// The electrons of both spins (`Problem::electrons`).
    #[getter]
    fn electrons(&self) -> usize {
        self.inner.problem.electrons()
    }
    #[getter]
    fn num_particles(&self) -> (usize, usize) {
        let [up, down] = self.inner.problem.num_particles;
        (up, down)
    }
    #[getter]
    fn dielectric_head(&self) -> Option<f64> {
        self.inner.problem.dielectric_head
    }
    #[getter]
    fn screening(&self) -> Option<String> {
        self.screening.clone()
    }
    /// What the screening computed of its mesh vectors: `mesh`, `paired` (what time reversal
    /// alone leaves), `computed`, `operations` (of the space group, 0: none used) and `declined`
    /// (why the space group was not used, `None` when it was); `None` without a screening.
    #[getter]
    fn q_reduction<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(reduction) = &self.inner.q_reduction else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("mesh", reduction.mesh)?;
        out.set_item("paired", reduction.paired)?;
        out.set_item("computed", reduction.computed)?;
        out.set_item("operations", reduction.operations)?;
        out.set_item("declined", reduction.declined.clone())?;
        Ok(Some(out))
    }
    #[getter]
    fn coulomb(&self) -> String {
        self.coulomb.clone()
    }
    /// Truncation radius of the interaction (Bohr).
    #[getter]
    fn radius(&self) -> f64 {
        self.inner.radius
    }
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }
    #[getter]
    fn kohn_sham<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let p = &self.inner.problem;
        array(py, &[p.spins, p.n, p.n], stacked(&p.kohn_sham))
    }
    #[getter]
    fn density_matrix<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let p = &self.inner.problem;
        array(py, &[p.spins, p.n, p.n], stacked(&p.density_matrix))
    }
    #[getter]
    fn double_counting<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let p = &self.inner.problem;
        array(py, &[p.spins, p.n, p.n], stacked(&p.double_counting))
    }
    /// `h - V^dc` in the Wannier functions (`basis="wannier"`) or the natural orbitals.
    fn one_body<'py>(&self, py: Python<'py>, basis: &str) -> PyResult<Array<'py, C64>> {
        let p = &self.inner.problem;
        array(
            py,
            &[p.spins, p.n, p.n],
            stacked(&p.basis(basis).map_err(error)?.one_body),
        )
    }
    /// `<pq|rs>` of spin pair `(s, t)` in the Wannier functions or the natural orbitals.
    fn two_body<'py>(&self, py: Python<'py>, basis: &str) -> PyResult<Array<'py, C64>> {
        let p = &self.inner.problem;
        let data = p
            .basis(basis)
            .map_err(error)?
            .two_body
            .iter()
            .flat_map(|v| v.iter().copied())
            .collect();
        array(py, &[p.spins, p.spins, p.n, p.n, p.n, p.n], data)
    }
    /// Occupations of the natural orbitals, most occupied first, per spin channel.
    #[getter]
    fn natural_occupations<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, f64>> {
        let p = &self.inner.problem;
        array(
            py,
            &[p.spins, p.n],
            p.occupations.iter().flatten().copied().collect(),
        )
    }
    /// The natural orbitals as columns in the fragment's functions, per spin channel.
    #[getter]
    fn natural_rotation<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let p = &self.inner.problem;
        array(py, &[p.spins, p.n, p.n], stacked(&p.rotation))
    }
}
