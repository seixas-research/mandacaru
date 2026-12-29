//! The float32 molecule: the integrals and the Hartree-Fock state of the generic driver in the
//! scalar `f32` (`MolecularIntegrals<f32>`, `MeanField<f32>`). The arrays it returns are
//! `float32` and `complex64`; a Python `float` (the energy of a run, the width of a threshold)
//! is the one number that leaves as `f64`, rounded nowhere. Built beside the float64 binding
//! and not yet reached from `Mandacaru`: the entry switches to it after the parity of the float32
//! route is accepted.
use super::{array, error, Array, PySpatialGrid};
use mandacaru_math::{storage::Precision, Context, SpatialGrid};
use mandacaru_molecular::{
    integrals::{orbital_samples, output_grid_of, OUTPUT_GRID_SPACING},
    MeanField, MolecularIntegrals, ScfOptions,
};
use numpy::Complex32;
use pyo3::prelude::*;
use std::sync::Arc;

/// The molecule's integrals in float32 (`MolecularIntegralsF32`).
#[pyclass(name = "MolecularIntegralsF32", module = "mandacaru._native", frozen)]
pub struct PyIntegralsF32 {
    pub(crate) inner: Arc<MolecularIntegrals<f32>>,
}

impl Drop for PyIntegralsF32 {
    fn drop(&mut self) {
        let _ = mandacaru_math::release_freed_memory();
    }
}

impl PyIntegralsF32 {
    /// The integrals of `geometry` on `grid` (or on a grid of `spacing_bohr`), sampled and
    /// built in float32.
    pub(crate) fn build(
        py: Python<'_>,
        ctx: &Context,
        geometry: &crate::PyGeometry,
        basis_spec: &str,
        grid: Option<&PySpatialGrid>,
        spacing_bohr: f64,
        (kinetic, cholesky_tolerance): (&str, Option<f64>),
    ) -> PyResult<Self> {
        let geometry = geometry.inner.clone();
        // An all-electron molecule builds no grid from the requested spacing: its integrals are
        // atom-centered, and the default grid of its sampled output does not follow the request.
        let all_electron = super::is_all_electron(basis_spec);
        let grid = match grid {
            Some(grid) => grid.inner.clone(),
            None if all_electron => output_grid_of(
                &geometry,
                OUTPUT_GRID_SPACING * mandacaru_math::units::ANGSTROM_TO_BOHR,
            )
            .map_err(error)?,
            None => SpatialGrid::from_geometry(&geometry, [spacing_bohr; 3], false, false)
                .map_err(error)?,
        };
        let inner = py
            .detach(crate::cancel::pooled(ctx, || {
                let basis = mandacaru_basis::Basis::build(ctx, &geometry, basis_spec)?;
                let samples = orbital_samples(ctx, &basis, &grid, Precision::Float32)?;
                MolecularIntegrals::<f32>::build(
                    ctx,
                    (geometry, grid, basis),
                    samples,
                    (kinetic, cholesky_tolerance),
                )
            }))
            .map_err(error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }
}

#[pymethods]
impl PyIntegralsF32 {
    /// The number of spatial orbitals.
    fn m(&self) -> usize {
        self.inner.m()
    }
    /// The nuclear repulsion energy, Hartree.
    fn nuclear_repulsion(&self) -> f64 {
        f64::from(self.inner.nuclear)
    }
    /// Hartree-Fock (`"rhf"`, `"uhf"` or `"ghf"`) in float32. On a group of ranks the Cholesky
    /// vectors are split and the Fock matrices are folded over them in the order of the pivots:
    /// the state of one process, bit for bit (`"ghf"` and `symmetrize` are not run on a group).
    #[pyo3(signature=(method,num_particles,*,max_iterations=300,tolerance=1e-9,diis=true,guesses=3,symmetrize=false))]
    #[allow(clippy::too_many_arguments)]
    fn mean_field(
        &self,
        py: Python<'_>,
        method: &str,
        num_particles: [usize; 2],
        max_iterations: usize,
        tolerance: f64,
        diis: bool,
        guesses: usize,
        symmetrize: bool,
    ) -> PyResult<PyMeanFieldF32> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let distributed = crate::group::size() > 1 && self.inner.atomic.is_none();
        let inner = py
            .detach(crate::cancel::pooled(&self.inner.context, || {
                if distributed {
                    crate::group::with_ranks(|ranks| {
                        let shared = self.inner.cholesky_on(ranks)?;
                        self.inner
                            .mean_field_on(&shared, ranks, method, num_particles, &options)
                    })
                } else {
                    self.inner.mean_field(method, num_particles, &options)
                }
            }))
            .map_err(error)?;
        Ok(PyMeanFieldF32 {
            inner: Arc::new(inner),
        })
    }
}

/// The Hartree-Fock state of [`PyIntegralsF32::mean_field`] (`MeanFieldF32`).
#[pyclass(name = "MeanFieldF32", module = "mandacaru._native", frozen)]
pub struct PyMeanFieldF32 {
    inner: Arc<MeanField<f32>>,
}

fn matrix<'py>(
    py: Python<'py>,
    value: &nalgebra::DMatrix<num_complex::Complex<f32>>,
) -> PyResult<Array<'py, Complex32>> {
    array(
        py,
        &[value.nrows(), value.ncols()],
        (0..value.nrows())
            .flat_map(|i| (0..value.ncols()).map(move |j| value[(i, j)]))
            .collect(),
    )
}

#[pymethods]
impl PyMeanFieldF32 {
    /// Whether the iteration met its thresholds.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    /// The iterations the run made.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations.len()
    }
    /// The electronic energy, Hartree.
    #[getter]
    fn electronic_energy(&self) -> f64 {
        f64::from(self.inner.electronic_energy)
    }
    /// The orbital energies of each spin channel, float32.
    fn orbital_energies<'py>(&self, py: Python<'py>) -> PyResult<Vec<Array<'py, f32>>> {
        self.inner
            .energies
            .iter()
            .map(|levels| array(py, &[levels.len()], levels.clone()))
            .collect()
    }
    /// The orbital coefficients of each spin channel, complex64.
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Vec<Array<'py, Complex32>>> {
        self.inner
            .coefficients
            .iter()
            .map(|c| matrix(py, c))
            .collect()
    }
    /// The density matrix of each spin channel, complex64.
    fn densities<'py>(&self, py: Python<'py>) -> PyResult<Vec<Array<'py, Complex32>>> {
        self.inner.densities.iter().map(|d| matrix(py, d)).collect()
    }
}
