//! The downfolded many-body problem of a Wannier fragment as owned arrays. No numerics here:
//! `mandacaru_periodic::wannier::downfold` builds the problem, this only hands it over.
use super::{array, error};
use mandacaru_periodic::{wannier::downfold::problem::Matrix, wannier::downfold::Downfolded};
use num_complex::Complex;
use numpy::Element;
use pyo3::{prelude::*, types::PyDict};

/// The downfolded problem in the scalar of the crystal.
pub enum Fragment {
    Wide(Box<Downfolded<f64>>),
    Narrow(Box<Downfolded<f32>>),
}
impl From<Downfolded<f64>> for Fragment {
    fn from(problem: Downfolded<f64>) -> Self {
        Self::Wide(Box::new(problem))
    }
}
impl From<Downfolded<f32>> for Fragment {
    fn from(problem: Downfolded<f32>) -> Self {
        Self::Narrow(Box::new(problem))
    }
}

/// Runs `$body` with `$owner` the downfolded problem in its own scalar.
macro_rules! fragment {
    ($held:expr, $owner:ident => $body:expr) => {
        match $held {
            Fragment::Wide($owner) => $body,
            Fragment::Narrow($owner) => $body,
        }
    };
}

#[pyclass(name = "Downfolded", module = "mandacaru._native", frozen)]
pub struct PyDownfolded {
    pub inner: Fragment,
    pub screening: Option<String>,
    pub coulomb: String,
}

fn stacked<R: Element + Copy>(matrices: &[Matrix<R>]) -> Vec<Complex<R>>
where
    Complex<R>: nalgebra::Scalar + Copy,
{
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
        fragment!(&self.inner, d => d.problem.modes.clone())
    }
    /// One channel for a restricted or spinor crystal, two (up, down) for a spin-polarized one.
    #[getter]
    fn spins(&self) -> usize {
        fragment!(&self.inner, d => d.problem.spins)
    }
    /// True when the downfolded modes are two-component spinor orbitals (spin-orbital integrals).
    #[getter]
    fn spinor(&self) -> bool {
        fragment!(&self.inner, d => d.problem.spinor)
    }
    #[getter]
    fn n_spatial_orbitals(&self) -> usize {
        fragment!(&self.inner, d => d.problem.n)
    }
    /// The spatial orbitals: the spin pairs of a spinor fragment (`Problem::spatial_orbitals`).
    #[getter]
    fn spatial_orbitals(&self) -> PyResult<usize> {
        fragment!(&self.inner, d => d.problem.spatial_orbitals()).map_err(error)
    }
    /// The electrons of both spins (`Problem::electrons`).
    #[getter]
    fn electrons(&self) -> usize {
        fragment!(&self.inner, d => d.problem.electrons())
    }
    #[getter]
    fn num_particles(&self) -> (usize, usize) {
        let [up, down] = fragment!(&self.inner, d => d.problem.num_particles);
        (up, down)
    }
    #[getter]
    fn dielectric_head(&self) -> Option<f64> {
        // A Python float is float64: the interface.
        match &self.inner {
            Fragment::Wide(d) => d.problem.dielectric_head,
            Fragment::Narrow(d) => d.problem.dielectric_head.map(f64::from),
        }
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
        let Some(reduction) = fragment!(&self.inner, d => d.q_reduction.as_ref()) else {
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
        fragment!(&self.inner, d => d.radius)
    }
    #[getter]
    fn warnings(&self) -> Vec<String> {
        fragment!(&self.inner, d => d.warnings.clone())
    }
    #[getter]
    fn kohn_sham<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        fragment!(&self.inner, d => {
            let p = &d.problem;
            Ok(array(py, &[p.spins, p.n, p.n], stacked(&p.kohn_sham))?.into_any())
        })
    }
    #[getter]
    fn density_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        fragment!(&self.inner, d => {
            let p = &d.problem;
            Ok(array(py, &[p.spins, p.n, p.n], stacked(&p.density_matrix))?.into_any())
        })
    }
    #[getter]
    fn double_counting<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        fragment!(&self.inner, d => {
            let p = &d.problem;
            Ok(array(py, &[p.spins, p.n, p.n], stacked(&p.double_counting))?.into_any())
        })
    }
    /// `h - V^dc` in the Wannier functions (`basis="wannier"`) or the natural orbitals.
    fn one_body<'py>(&self, py: Python<'py>, basis: &str) -> PyResult<Bound<'py, PyAny>> {
        fragment!(&self.inner, d => {
            let p = &d.problem;
            let one = stacked(&p.basis(basis).map_err(error)?.one_body);
            Ok(array(py, &[p.spins, p.n, p.n], one)?.into_any())
        })
    }
    /// `<pq|rs>` of spin pair `(s, t)` in the Wannier functions or the natural orbitals.
    fn two_body<'py>(&self, py: Python<'py>, basis: &str) -> PyResult<Bound<'py, PyAny>> {
        fragment!(&self.inner, d => {
            let p = &d.problem;
            let data = p
                .basis(basis)
                .map_err(error)?
                .two_body
                .iter()
                .flat_map(|v| v.iter().copied())
                .collect();
            Ok(array(py, &[p.spins, p.spins, p.n, p.n, p.n, p.n], data)?.into_any())
        })
    }
    /// Occupations of the natural orbitals, most occupied first, per spin channel.
    #[getter]
    fn natural_occupations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        fragment!(&self.inner, d => {
            let p = &d.problem;
            let data = p.occupations.iter().flatten().copied().collect();
            Ok(array(py, &[p.spins, p.n], data)?.into_any())
        })
    }
    /// The natural orbitals as columns in the fragment's functions, per spin channel.
    #[getter]
    fn natural_rotation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        fragment!(&self.inner, d => {
            let p = &d.problem;
            Ok(array(py, &[p.spins, p.n, p.n], stacked(&p.rotation))?.into_any())
        })
    }
}
