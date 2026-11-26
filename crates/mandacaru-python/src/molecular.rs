//! Python/ASE boundary for the Python-independent molecular engine.
use super::excitations::{
    excited_gradient, refuse_excited_state, snapshot_excited, Excited, PyExcitedStateTarget,
};
use super::quantum::{PyOperator, PyQuantumProblem};
use super::{array, copy, error, Array, PySpatialGrid};
use mandacaru_algebra::{Basis, Encoding};
use mandacaru_core::persistence::ModelDocument;
use mandacaru_math::{Context, C64};
use mandacaru_models::spin::SpinRep;
use mandacaru_molecular::{transform::Model, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_quantum::ModelProblem;
use numpy::{Complex64, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::sync::Arc;

fn matrix<'py>(py: Python<'py>, value: &nalgebra::DMatrix<C64>) -> PyResult<Array<'py, C64>> {
    array(
        py,
        &[value.nrows(), value.ncols()],
        (0..value.nrows())
            .flat_map(|i| (0..value.ncols()).map(move |j| value[(i, j)]))
            .collect(),
    )
}
#[pyclass(name = "MolecularIntegrals", module = "mandacaru._native", frozen)]
pub struct PyIntegrals {
    pub inner: Arc<MolecularIntegrals>,
}

impl Drop for PyIntegrals {
    fn drop(&mut self) {
        let _ = mandacaru_math::release_freed_memory();
    }
}
impl PyIntegrals {
    /// The excited state `target` picks of a converged `reference`, with the reference: an
    /// unconverged SCF is reported as such by the caller, not as a response error.
    fn excited(
        &self,
        reference: MeanField,
        target: Option<&PyExcitedStateTarget>,
    ) -> mandacaru_math::Result<(MeanField, Option<Arc<Excited>>)> {
        let excited = match target.filter(|_| reference.converged) {
            Some(target) => Some(Arc::new(target.solve(&self.inner, &reference)?)),
            None => None,
        };
        Ok((reference, excited))
    }
}
#[pymethods]
impl PyIntegrals {
    fn at_geometry(&self, py: Python<'_>, geometry: &super::PyGeometry) -> PyResult<Self> {
        py.detach(|| self.inner.at_geometry(geometry.inner.clone()))
            .map(|inner| Self {
                inner: Arc::new(inner),
            })
            .map_err(error)
    }
    #[getter]
    fn has_eri(&self) -> bool {
        self.inner.has_eri()
    }

    #[getter]
    fn resolution_ratios(&self) -> Vec<f64> {
        self.inner.resolution_ratios.clone()
    }
    #[pyo3(signature=(*,charge=0,magnetic_moments=Vec::new(),n_electrons=None))]
    fn particles(
        &self,
        charge: i32,
        magnetic_moments: Vec<f64>,
        n_electrons: Option<usize>,
    ) -> PyResult<[usize; 2]> {
        self.inner
            .particles_from_moments(charge, &magnetic_moments, n_electrons)
            .map_err(error)
    }
    #[getter]
    fn n_orbitals(&self) -> usize {
        self.inner.m()
    }
    #[getter]
    fn has_spin_orbit(&self) -> bool {
        self.inner.has_spin_orbit()
    }
    #[getter]
    fn grid(&self) -> PySpatialGrid {
        PySpatialGrid {
            inner: self.inner.grid.clone(),
        }
    }
    #[pyo3(signature=(*,include_samples=false,include_hamiltonian=false))]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        include_samples: bool,
        include_hamiltonian: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let m = self.inner.m();
        let out = PyDict::new(py);
        out.set_item("precision", self.inner.samples.precision().name())?;
        for (name, buffer) in [
            ("overlap", &self.inner.overlap),
            ("kinetic", &self.inner.kinetic),
            ("potential", &self.inner.potential),
            ("one_body", &self.inner.one),
        ] {
            out.set_item(name, array(py, &[m, m], buffer.as_slice().to_vec())?)?;
        }
        let lowdin: Vec<_> = (0..m)
            .flat_map(|i| (0..m).map(move |j| self.inner.lowdin[(i, j)]))
            .collect();
        out.set_item("lowdin", array(py, &[m, m], lowdin)?)?;
        if include_hamiltonian {
            let eri = py
                .detach(|| self.inner.eri()?.dense(&self.inner.context))
                .map_err(error)?;
            out.set_item(
                "two_body",
                array(py, &[m, m, m, m], eri.as_slice().to_vec())?,
            )?;
        }
        out.set_item("nuclear_repulsion", self.inner.nuclear)?;
        out.set_item("overlap_min", self.inner.overlap_min)?;
        out.set_item(
            "atom_of_orbital",
            self.inner
                .basis
                .orbitals
                .iter()
                .map(|o| o.atom)
                .collect::<Vec<_>>(),
        )?;
        if include_samples {
            use mandacaru_math::storage::RealSamples;
            for (name, samples) in [
                ("samples", &self.inner.samples),
                ("orthonormal_samples", &self.inner.orthonormal_samples),
            ] {
                match samples {
                    RealSamples::Float64(values) => out.set_item(
                        name,
                        array(
                            py,
                            &[m, self.inner.grid.index.points()],
                            values.as_slice().to_vec(),
                        )?,
                    )?,
                    RealSamples::Float32(values) => out.set_item(
                        name,
                        array(
                            py,
                            &[m, self.inner.grid.index.points()],
                            values.as_slice().to_vec(),
                        )?,
                    )?,
                }
            }
        }
        out.set_item("has_eri", self.inner.has_eri())?;
        if self.inner.has_eri() {
            let report = self.inner.eri().map_err(error)?.report();
            out.set_item("representation", report.representation)?;
            if let Some(rank) = report.augmentation_rank {
                out.set_item("augmentation_rank", rank)?;
            }
            if let Some((rank, residual)) = report.cholesky {
                out.set_item("cholesky_rank", rank)?;
                out.set_item("cholesky_residual", residual)?;
            }
        }
        Ok(out)
    }
    /// Hartree-Fock (`"rhf"`, `"uhf"` or `"ghf"`); `excited_state` (from
    /// `excited_state_options`) adds the energy and gradient of one CIS or TDHF excited state of
    /// a converged collinear reference.
    #[pyo3(signature=(method,num_particles,*,max_iterations=300,tolerance=1e-9,diis=true,guesses=3,excited_state=None))]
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
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        if method == "ghf" {
            refuse_excited_state(&excited_state)?;
        }
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let inner = self.inner.mean_field(method, num_particles, &options)?;
                self.excited(inner, target)
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
        })
    }
    /// Kohn-Sham DFT; `excited_state` (from `excited_state_options`) adds the energy and
    /// gradient of one excited state of the converged reference.
    #[pyo3(signature = (functional, num_particles, *, unrestricted=false, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, smearing="fermi-dirac", width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None))]
    #[allow(clippy::too_many_arguments)]
    fn kohn_sham(
        &self,
        py: Python<'_>,
        functional: &str,
        num_particles: [usize; 2],
        unrestricted: bool,
        max_iterations: usize,
        tolerance: f64,
        diis: bool,
        guesses: usize,
        smearing: &str,
        width: f64,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let inner = self.inner.kohn_sham_smeared(
                    functional,
                    num_particles,
                    unrestricted,
                    &options,
                    smearing,
                    width,
                )?;
                self.excited(inner, target)
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
        })
    }
    /// Spinor (noncollinear) Kohn-Sham with `electrons` in one `2m x 2m` set of orbitals, the
    /// spin-orbit term of a spin-orbit dataset included: a `ghf` state with a functional.
    /// `smearing="fermi-dirac"` fills the spinors with Fermi-Dirac occupations of `width` Hartree
    /// (the reference of `hubbard_response`); another smearing raises.
    #[pyo3(signature = (functional, electrons, *, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, smearing=None, width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None))]
    #[allow(clippy::too_many_arguments)]
    fn spinor_kohn_sham(
        &self,
        py: Python<'_>,
        functional: &str,
        electrons: usize,
        max_iterations: usize,
        tolerance: f64,
        diis: bool,
        guesses: usize,
        smearing: Option<&str>,
        width: f64,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let inner = match smearing {
                    None => self.inner.spinor_kohn_sham(functional, electrons, &options)?,
                    Some("fermi-dirac") => {
                        self.inner
                            .spinor_kohn_sham_smeared(functional, electrons, width, &options)?
                    }
                    Some(other) => {
                        return Err(mandacaru_math::Error::Unsupported(format!(
                            "a spinor molecule fills its spinors with Fermi-Dirac occupations only, not {other:?}"
                        )))
                    }
                };
                self.excited(inner, target)
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
        })
    }
    /// Spinor Kohn-Sham from a noncollinear start: one initial moment vector per atom (Bohr
    /// magneton), the collinear state with the moments' lengths turned per atom.
    #[pyo3(signature = (functional, moments, *, charge=0, n_electrons=None, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, excited_state=None))]
    #[allow(clippy::too_many_arguments)]
    fn spinor_kohn_sham_noncollinear(
        &self,
        py: Python<'_>,
        functional: &str,
        moments: Vec<[f64; 3]>,
        charge: i32,
        n_electrons: Option<usize>,
        max_iterations: usize,
        tolerance: f64,
        diis: bool,
        guesses: usize,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let inner = self.inner.spinor_kohn_sham_noncollinear(
                    functional,
                    charge,
                    &moments,
                    n_electrons,
                    &options,
                )?;
                self.excited(inner, target)
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
        })
    }
}
#[pyclass(name = "MolecularHandover", module = "mandacaru._native", frozen)]
pub struct PyHandover {
    inner: mandacaru_quantum::transfer::Handover,
}

#[pyclass(name = "MeanField", module = "mandacaru._native", frozen)]
pub struct PyMeanField {
    pub(crate) inner: Arc<MeanField>,
    pub(crate) integrals: Arc<MolecularIntegrals>,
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
    response: &mandacaru_quantum::response::Gradient,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    use mandacaru_quantum::lagrangian::Skip;
    let out = PyDict::new(py);
    match (&response.polish, response.polish_skipped) {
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

fn quantum_gradient_dict<'py>(
    py: Python<'py>,
    response: mandacaru_quantum::response::Gradient,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_quantum::response::Stationarity;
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
    out.set_item("polish", polish_dict(py, &response)?)?;
    if let Some(polish) = &response.polish {
        out.set_item("polish_clause", polish.clause())?;
    }
    match response.stationarity {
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
    Ok(out)
}

#[allow(clippy::type_complexity)]
fn prepare_variational_inputs<'py>(
    integrals: &mandacaru_molecular::MolecularIntegrals,
    problem: &PyQuantumProblem,
    state: &PyReadonlyArray1<'py, C64>,
    indices: &Option<Vec<usize>>,
    parameters: &Option<PyReadonlyArray1<'py, f64>>,
    gradient_floor: Option<f64>,
) -> PyResult<(
    Vec<C64>,
    mandacaru_math::Reservation,
    Option<(Vec<usize>, Vec<f64>, mandacaru_math::Reservation)>,
    mandacaru_quantum::lagrangian::Options,
)> {
    // The refusal of a truncated double-factorized model is the core's, per force route
    // (`response::validate_response_setup`): the state-vector force has its derivative.
    if problem.inner.precision != mandacaru_math::storage::Precision::Float64 {
        return Err(PyValueError::new_err(
            "quantum forces need a complex128 state: the parameter Hessian of the Lagrangian \
             correction is solved in float64; use precision='float64'",
        ));
    }
    let (values, mem) = copy(&integrals.context, state)?;
    let ansatz_inputs = match (indices, parameters) {
        (Some(indices), Some(parameters)) => {
            let (copied, memory) = copy(&integrals.context, parameters)?;
            Some((indices.clone(), copied, memory))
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
        hessian: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<PyHandover> {
        use mandacaru_quantum::{transfer, transfer::Frame};
        let hessian: Option<Vec<f64>> = hessian.map(|h| h.as_array().iter().copied().collect());
        let inner = py
            .detach(|| {
                transfer::capture(
                    Frame {
                        integrals: &self.integrals,
                        reference: &self.inner,
                        model: model.inner(),
                        problem: &problem.inner,
                    },
                    &indices,
                    &parameters,
                )
                .and_then(|handover| match hessian {
                    Some(h) => handover.with_hessian(h),
                    None => Ok(handover),
                })
            })
            .map_err(error)?;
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
        use mandacaru_quantum::{transfer, transfer::Frame};
        let seed = py
            .detach(|| {
                transfer::carry(
                    &previous.inner,
                    Frame {
                        integrals: &self.integrals,
                        reference: &self.inner,
                        model: model.inner(),
                        problem: &problem.inner,
                    },
                    threshold,
                )
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        let carried = seed.indices.len();
        out.set_item("indices", seed.indices)?;
        out.set_item("parameters", seed.parameters)?;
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
        Ok(out)
    }

    #[pyo3(signature=(problem,model,state,*,internal=false,indices=None,parameters=None,product_form=false,gradient_floor=None))]
    #[allow(clippy::too_many_arguments)]
    fn quantum_gradient<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        state: PyReadonlyArray1<'py, C64>,
        internal: bool,
        indices: Option<Vec<usize>>,
        parameters: Option<PyReadonlyArray1<'py, f64>>,
        product_form: bool,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (values, _memory, ansatz_inputs, lagrangian) = prepare_variational_inputs(
            &self.integrals,
            problem,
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
        let response = py
            .detach(|| {
                mandacaru_quantum::response::gradient(
                    &self.integrals,
                    &self.inner,
                    model.inner(),
                    &problem.inner,
                    values.as_slice(),
                    &mandacaru_quantum::response::Options {
                        ansatz,
                        lagrangian,
                        internal,
                    },
                )
            })
            .map_err(error)?;
        quantum_gradient_dict(py, response)
    }

    #[pyo3(signature=(problem,model,weights,eigenstate,*,internal=false,indices=None,parameters=None,product_form=false,gradient_floor=None))]
    #[allow(clippy::too_many_arguments)]
    fn quantum_subspace_gradient<'py>(
        &self,
        py: Python<'py>,
        problem: &PyQuantumProblem,
        model: &PyModel,
        weights: Vec<f64>,
        eigenstate: PyReadonlyArray1<'py, C64>,
        internal: bool,
        indices: Option<Vec<usize>>,
        parameters: Option<PyReadonlyArray1<'py, f64>>,
        product_form: bool,
        gradient_floor: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (values, _memory, ansatz_inputs, lagrangian) = prepare_variational_inputs(
            &self.integrals,
            problem,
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
        let response = py
            .detach(|| {
                mandacaru_quantum::response::subspace_gradient(
                    &self.integrals,
                    &self.inner,
                    model.inner(),
                    &problem.inner,
                    values.as_slice(),
                    &mandacaru_quantum::response::SubspaceOptions {
                        weights: &weights,
                        ansatz,
                        lagrangian,
                        internal,
                    },
                )
            })
            .map_err(error)?;
        quantum_gradient_dict(py, response)
    }
    /// The analytic force of density matrices measured on a device (flattened `m^2` and `m^4`,
    /// with their standard errors) and of the shifted circuits `(parameter, coefficient, one,
    /// two, one_error, two_error)` that carry the Z-vector correction of `z` (with its covariance
    /// `z_covariance`, `n x n`, on a sampled device); the statistical error is propagated
    /// exactly (`quantum::response::device_gradient`).
    #[pyo3(signature=(model,one,two,one_error=None,two_error=None,*,z=None,z_covariance=None,shifted=Vec::new(),internal=false))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn device_gradient<'py>(
        &self,
        py: Python<'py>,
        model: &PyModel,
        one: PyReadonlyArray1<'py, f64>,
        two: PyReadonlyArray1<'py, f64>,
        one_error: Option<PyReadonlyArray1<'py, f64>>,
        two_error: Option<PyReadonlyArray1<'py, f64>>,
        z: Option<PyReadonlyArray1<'py, f64>>,
        z_covariance: Option<PyReadonlyArray2<'py, f64>>,
        shifted: Vec<(
            usize,
            f64,
            PyReadonlyArray1<'py, f64>,
            PyReadonlyArray1<'py, f64>,
            Option<PyReadonlyArray1<'py, f64>>,
            Option<PyReadonlyArray1<'py, f64>>,
        )>,
        internal: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_quantum::{
            response::device_gradient, response::DeviceCorrection, response::MeasuredDensities,
        };
        let ctx = &self.integrals.context;
        let take = |a: &PyReadonlyArray1<'py, f64>| copy(ctx, a);
        let take_optional =
            |a: &Option<PyReadonlyArray1<'py, f64>>| a.as_ref().map(|a| copy(ctx, a)).transpose();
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
        let parameters = z.as_ref().map_or(0, |z| z.0.len());
        let z_covariance = match &z_covariance {
            None => None,
            Some(cov) => {
                if cov.shape() != [parameters, parameters] {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "z_covariance must be n x n, n the length of z",
                    ));
                }
                Some(copy(ctx, cov)?)
            }
        };
        type Owned = (Vec<f64>, mandacaru_math::Reservation);
        fn view<'a>(
            one: &'a Owned,
            two: &'a Owned,
            one_error: &'a Option<Owned>,
            two_error: &'a Option<Owned>,
        ) -> MeasuredDensities<'a> {
            MeasuredDensities {
                one: &one.0,
                two: &two.0,
                one_error: one_error.as_ref().map(|e| e.0.as_slice()),
                two_error: two_error.as_ref().map(|e| e.0.as_slice()),
            }
        }
        let base_view = view(&base.0, &base.1, &base.2, &base.3);
        let correction = z.as_ref().map(|z| DeviceCorrection {
            z: &z.0,
            z_covariance: z_covariance.as_ref().map(|c| c.0.as_slice()),
            shifted: copies
                .iter()
                .map(|(k, c, o, t, oe, te)| (*k, *c, view(o, t, oe, te)))
                .collect(),
        });
        let result = py
            .detach(|| {
                device_gradient(
                    &self.integrals,
                    &self.inner,
                    model.inner(),
                    &base_view,
                    correction.as_ref(),
                    internal,
                )
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        let shape = [self.integrals.geometry.numbers().len(), 3];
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
        let (active, frozen, rotation, gamma) =
            self.prepare_active_density(gamma, active, frozen, model)?;
        let grid = grid.map_or(&self.integrals.grid, |grid| &grid.inner);
        let (analysis, field) = py
            .detach(|| {
                use mandacaru_molecular::{observables, observables::ActiveDensity};
                let input = gamma.as_ref().map(|(values, _)| ActiveDensity {
                    gamma: values,
                    active: &active,
                    frozen: &frozen,
                    rotation: rotation.as_ref().map(|r| &r.matrix),
                });
                let analysis = observables::analyze(&self.integrals, &self.inner, input)?;
                let field = quantity
                    .map(|quantity| {
                        observables::sample(
                            &self.integrals,
                            &analysis,
                            grid,
                            quantity,
                            index,
                            component,
                        )
                    })
                    .transpose()?;
                Ok::<_, mandacaru_math::Error>((analysis, field))
            })
            .map_err(error)?;
        let m = self.integrals.m();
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
                "charges",
                self.integrals.corrections.as_ref().map_or_else(
                    || {
                        self.integrals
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
                self.integrals
                    .geometry
                    .numbers()
                    .iter()
                    .map(|&z| usize::from(z))
                    .collect::<Vec<_>>(),
            )?;
            out.set_item("positions", self.integrals.geometry.positions().to_vec())?;
        }
        Ok(out)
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
        let (active, frozen, rotation, gamma) =
            self.prepare_active_density(gamma, active, frozen, model)?;
        let grid_ref = grid.map(|g| &g.inner);
        let out = py
            .detach(|| {
                use mandacaru_molecular::{observables, observables::ActiveDensity};
                let input = gamma.as_ref().map(|(values, _)| ActiveDensity {
                    gamma: values,
                    active: &active,
                    frozen: &frozen,
                    rotation: rotation.as_ref().map(|r| &r.matrix),
                });
                observables::partial_charges(
                    &self.integrals,
                    &self.inner,
                    input,
                    method,
                    grid_ref,
                    interpolate,
                )
            })
            .map_err(error)?;
        crate::arrays::partial_charges_dict(py, out)
    }
    #[getter]
    fn n_iterations(&self) -> usize {
        self.inner.iterations.len()
    }
    #[getter]
    fn num_particles(&self) -> [usize; 2] {
        self.inner.particles
    }
    #[getter]
    fn n_occupied(&self) -> PyResult<usize> {
        if self.inner.method == SpinRep::Spinor {
            return Ok(self.inner.particles.iter().sum());
        }
        if self.inner.particles[0] != self.inner.particles[1] {
            return Err(PyValueError::new_err(
                "open-shell orbitals have separate spin occupations",
            ));
        }
        Ok(self.inner.particles[0])
    }
    #[getter]
    fn mo_energies<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, f64>> {
        let energies = &self.inner.energies;
        if energies.len() == 1 {
            array(py, &[energies[0].len()], energies[0].clone())
        } else {
            array(
                py,
                &[energies.len(), energies[0].len()],
                energies.iter().flatten().copied().collect(),
            )
        }
    }
    #[getter]
    fn has_model(&self) -> bool {
        self.inner.has_model()
    }

    fn gradient<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(excited) = &self.excited {
            return excited_gradient(py, excited, &self.integrals, &self.inner);
        }
        let gradient = py
            .detach(|| self.integrals.gradient(&self.inner))
            .map_err(error)?;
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
    }
    /// The reference's electric dipole moment about the origin of the coordinates, e Angstrom
    /// (e Bohr with `atomic_units`): `molecular::multipoles::dipole_moment` of its densities.
    #[pyo3(signature=(*, atomic_units=false))]
    fn dipole_moment<'py>(&self, py: Python<'py>, atomic_units: bool) -> PyResult<Array<'py, f64>> {
        use mandacaru_math::units;
        use mandacaru_molecular::multipoles;
        let moment = py
            .detach(|| multipoles::dipole_moment(&self.integrals, &self.inner.densities, [0.; 3]))
            .map_err(error)?;
        let user =
            units::to_user(&moment, units::Quantity::Length, atomic_units, 1).map_err(error)?;
        array(py, &[3], user)
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    /// `aufbau`, `fractional (Fermi-Dirac, width W Ha, -TS X Ha)` or `not aufbau (inversion X Ha)` (`MeanField::occupation_label`).
    #[getter]
    fn occupation(&self) -> String {
        self.inner.occupation_label()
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
        let res = py
            .detach(|| {
                mandacaru_molecular::hubbard_response::hubbard_response(
                    &self.integrals,
                    &self.inner,
                    functional,
                    &alphas,
                )
            })
            .map_err(error)?;
        Ok(super::hubbard::PyHubbardResponse::from_molecular(
            res,
            energy_scale,
            unit.to_string(),
        ))
    }
    #[getter]
    fn hubbard_energy(&self) -> Option<f64> {
        self.inner.hubbard_energy
    }
    #[pyo3(signature=(mapping="jordan_wigner"))]
    fn state<'py>(&self, py: Python<'py>, mapping: &str) -> PyResult<Array<'py, C64>> {
        let out = py
            .detach(|| self.inner.reference_state(&self.integrals, mapping))
            .map_err(error)?;
        array(py, &[out.as_slice().len()], out.as_slice().to_vec())
    }
    fn rdm<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        if self.inner.method == SpinRep::Spinor {
            return Err(PyValueError::new_err(
                "GHF spinor population densities are not yet wired",
            ));
        }
        let m = self.integrals.m();
        let out = py
            .detach(|| self.inner.model_rdm(&self.integrals))
            .map_err(error)?;
        array(py, &[2 * m, 2 * m], out.as_slice().to_vec())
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
        let inner = py
            .detach(|| {
                self.inner
                    .active_model_with(&self.integrals, spec, representation)
            })
            .map_err(error)?;
        Ok(PyModel {
            context: self.integrals.context.clone(),
            source: Arc::new(inner),
        })
    }
    /// The exactly degenerate orbital groups `model` splits where no deterministic frame fixes
    /// them (`MeanField::split_groups`).
    fn split_groups<'py>(
        &self,
        py: Python<'py>,
        model: &PyModel,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let groups = py
            .detach(|| self.inner.split_groups(&self.integrals, model.inner()))
            .map_err(error)?;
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
        py.detach(|| {
            self.inner
                .require_unsplit(&self.integrals, model.inner(), what)
        })
        .map_err(error)
    }
    #[getter]
    fn model(&self, py: Python<'_>) -> PyResult<PyModel> {
        let model = py
            .detach(|| self.inner.model(&self.integrals))
            .map_err(error)?;
        Ok(PyModel {
            context: self.integrals.context.clone(),
            source: model,
        })
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature=(spec=None, *, representation="dense", truncation=None))]
    fn bloch_model(
        &self,
        py: Python<'_>,
        spec: Option<&str>,
        representation: &str,
        truncation: Option<f64>,
    ) -> PyResult<(PyModel, [usize; 3], Vec<[i64; 3]>)> {
        let representation = mandacaru_molecular::double_factorized::Representation::parse(
            representation,
            truncation,
        )
        .map_err(error)?;
        let (model, momentum) = py
            .detach(|| {
                self.inner
                    .bloch_model(&self.integrals, spec, representation)
            })
            .map_err(error)?;
        Ok((
            PyModel {
                context: self.integrals.context.clone(),
                source: model,
            },
            momentum.mesh,
            momentum.orbital_k,
        ))
    }
    #[pyo3(signature=(*,include_hamiltonian=false))]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        include_hamiltonian: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let value = &self.inner;
        let n = value.model_orbitals.ncols();
        let out = PyDict::new(py);
        out.set_item("method", value.method.name())?;
        out.set_item("functional", &value.functional)?;
        out.set_item("hartree_energy", value.hartree_energy)?;
        out.set_item("xc_energy", value.xc_energy)?;
        out.set_item("electronic_energy", value.electronic_energy)?;
        out.set_item("reference_energy", value.reference_energy)?;
        out.set_item("nuclear_repulsion", self.integrals.nuclear)?;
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
        out.set_item("free_energy", value.total_free_energy(&self.integrals))?;
        out.set_item("aufbau_inversion", value.aufbau_inversion)?;
        if let Some(excited) = &self.excited {
            snapshot_excited(&out, excited)?;
        }
        if include_hamiltonian {
            let model = py.detach(|| value.model(&self.integrals)).map_err(error)?;
            out.set_item("h_mo", array(py, &[n, n], model.one.as_slice().to_vec())?)?;
            out.set_item(
                "eri_mo",
                array(py, &[n, n, n, n], model.two.as_slice().to_vec())?,
            )?;
        }
        out.set_item("has_model", value.has_model())?;
        out.set_item("has_eri", self.integrals.has_eri())?;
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
    }
}

type ActiveDensityInputs = (
    Vec<usize>,
    Vec<usize>,
    Option<Arc<mandacaru_molecular::transform::OrbitalRotation>>,
    Option<(Vec<C64>, mandacaru_math::Reservation)>,
);

impl PyMeanField {
    fn prepare_active_density(
        &self,
        gamma: Option<PyReadonlyArray2<'_, C64>>,
        active: Option<Vec<usize>>,
        frozen: Vec<usize>,
        model: Option<&PyModel>,
    ) -> PyResult<ActiveDensityInputs> {
        let m = self.integrals.m();
        let (active, frozen, rotation) = if let Some(model) = model {
            if active.is_some() || !frozen.is_empty() {
                return Err(PyValueError::new_err(
                    "choose a native orbital model or explicit active/frozen indices",
                ));
            }
            (
                model.inner().orbital_indices.clone(),
                model.inner().frozen_indices.clone(),
                model.inner().orbital_rotation.clone(),
            )
        } else {
            (
                active.unwrap_or_else(|| (0..m).filter(|p| !frozen.contains(p)).collect()),
                frozen,
                None,
            )
        };
        let gamma = if let Some(gamma) = gamma {
            let is_spinor = model.is_some_and(|m| m.inner().spinor)
                || (model.is_none() && self.inner.method == SpinRep::Spinor);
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
            Some(copy(&self.integrals.context, &gamma)?)
        } else {
            None
        };
        Ok((active, frozen, rotation, gamma))
    }
}
/// The canonical name of a two-body representation, or `ValueError` for a name or truncation
/// (Hartree) it does not take (`molecular::double_factorized::Representation::parse`).
#[pyfunction]
#[pyo3(signature=(name, truncation=None))]
pub fn two_body_representation(name: &str, truncation: Option<f64>) -> PyResult<&'static str> {
    use mandacaru_molecular::double_factorized::Representation;
    Ok(
        match Representation::parse(name, truncation).map_err(error)? {
            Representation::Dense => "dense",
            Representation::DoubleFactorized { .. } => "double-factorized",
        },
    )
}
#[pyclass(name = "MolecularModel", module = "mandacaru._native", frozen)]
pub struct PyModel {
    context: Context,
    pub(crate) source: Arc<Model>,
}
impl PyModel {
    fn inner(&self) -> &Model {
        &self.source
    }
}
#[pymethods]
impl PyModel {
    #[getter]
    fn orbital_symmetry_sets(&self) -> Vec<Vec<usize>> {
        self.inner().orbital_symmetry_sets.clone()
    }
    #[getter]
    #[allow(clippy::type_complexity)]
    fn crystal_point_symmetry(&self) -> Option<(Vec<String>, Vec<Vec<(f64, f64)>>)> {
        self.inner().crystal_point_symmetry.as_ref().map(|s| {
            (
                s.labels.clone(),
                s.characters
                    .iter()
                    .map(|row| row.iter().map(|c| (c.re, c.im)).collect())
                    .collect(),
            )
        })
    }
    #[getter]
    fn one_body<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let n = if self.inner().spinor {
            2 * self.inner().m
        } else {
            self.inner().m
        };
        array(py, &[n, n], self.inner().one.as_slice().to_vec())
    }
    #[getter]
    fn two_body<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let n = if self.inner().spinor {
            2 * self.inner().m
        } else {
            self.inner().m
        };
        let two = self.inner().dense_two("two_body").map_err(error)?;
        array(py, &[n, n, n, n], two.to_vec())
    }
    /// The two-body representation and, when double-factorized, its truncation and size.
    #[getter]
    fn two_body_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let model = self.inner();
        let out = PyDict::new(py);
        out.set_item("representation", model.representation())?;
        if let Some(f) = &model.factorized {
            out.set_item("truncation_ha", f.truncation)?;
            out.set_item("leaves", f.leaves.len())?;
            out.set_item("candidates", f.candidates)?;
            out.set_item("eigenpairs", f.eigenpairs)?;
            out.set_item("kept", f.kept)?;
            out.set_item("stored_numbers", f.stored_numbers())?;
            out.set_item("error_bound_ha", f.error_bound)?;
            if let Some(gap) = f.truncation_gap {
                out.set_item("truncation_gap", gap.relative)?;
                out.set_item("truncation_gap_leaf", gap.leaf)?;
            }
            if let Some(crossing) = f.crossing() {
                out.set_item("crossing_leaf", crossing.leaf)?;
                out.set_item("crossing_gap", crossing.gap)?;
                out.set_item("crossing_rate_per_bohr", crossing.rate)?;
                out.set_item("crossing_distance_bohr", crossing.distance)?;
            }
        } else if let Some(f) = &model.spinor_factorized {
            out.set_item("truncation_ha", f.truncation)?;
            out.set_item("leaves", f.leaves.len())?;
            out.set_item("candidates", f.candidates)?;
            out.set_item("eigenpairs", f.eigenpairs)?;
            out.set_item("kept", f.kept)?;
            out.set_item("stored_numbers", f.stored_numbers())?;
            out.set_item("error_bound_ha", f.error_bound)?;
        }
        Ok(out)
    }
    #[getter]
    fn orbital_rotation<'py>(&self, py: Python<'py>) -> PyResult<Option<Array<'py, C64>>> {
        self.inner()
            .orbital_rotation
            .as_ref()
            .map(|r| matrix(py, &r.matrix))
            .transpose()
    }
    #[getter]
    fn selection_occupations<'py>(&self, py: Python<'py>) -> PyResult<Option<Array<'py, f64>>> {
        self.inner()
            .orbital_rotation
            .as_ref()
            .map(|r| array(py, &[r.occupations.len()], r.occupations.clone()))
            .transpose()
    }
    #[getter]
    fn mp2_correlation_energy(&self) -> Option<f64> {
        self.inner()
            .orbital_rotation
            .as_ref()
            .map(|r| r.correlation_energy)
    }
    fn mp2<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let model = self.inner();
        if model.spinor || model.particles[0] != model.particles[1] {
            return Err(PyValueError::new_err(
                "native MP2 requires a closed-shell spatial model",
            ));
        }
        let two = model.dense_two("mp2_natural_orbitals").map_err(error)?;
        let out = py
            .detach(|| {
                mandacaru_molecular::correlation::natural_orbitals(
                    &self.context,
                    model.m,
                    model.one.as_slice(),
                    two,
                    model.particles[0],
                    model.exchange_madelung,
                )
            })
            .map_err(error)?;
        super::advanced::mp2_result(py, out)
    }
    #[getter]
    fn orbital_indices(&self) -> Vec<usize> {
        self.inner().orbital_indices.clone()
    }
    #[getter]
    fn frozen_indices(&self) -> Vec<usize> {
        self.inner().frozen_indices.clone()
    }
    #[getter]
    fn context(&self) -> super::PyContext {
        super::PyContext {
            inner: self.context.clone(),
        }
    }
    #[pyo3(signature=(path,*,mapping="jordan_wigner"))]
    fn save(&self, py: Python<'_>, path: String, mapping: &str) -> PyResult<()> {
        py.detach(|| {
            self.inner()
                .save(&self.context, std::path::Path::new(&path), mapping)
        })
        .map_err(error)
    }
    #[pyo3(signature=(path,*,mapping="jordan_wigner",compression="zstd"))]
    fn save_parquet(
        &self,
        py: Python<'_>,
        path: String,
        mapping: &str,
        compression: &str,
    ) -> PyResult<()> {
        let codec = mandacaru_parquet::Codec::parse(compression).map_err(error)?;
        py.detach(|| {
            self.inner()
                .save_parquet(&self.context, std::path::Path::new(&path), mapping, codec)
        })
        .map_err(error)
    }
    #[getter]
    fn n_spatial_orbitals(&self) -> usize {
        self.inner().m
    }
    #[getter]
    fn num_particles(&self) -> [usize; 2] {
        self.inner().particles
    }
    #[getter]
    fn constant_energy(&self) -> f64 {
        self.inner().constant
    }
    #[getter]
    fn spinor(&self) -> bool {
        self.inner().spinor
    }
    fn reduce(&self, py: Python<'_>, frozen: Vec<usize>, active: Vec<usize>) -> PyResult<Self> {
        let model = py
            .detach(|| self.inner().reduce(&self.context, &frozen, &active))
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            source: Arc::new(model),
        })
    }
    fn fermion_terms(&self, py: Python<'_>) -> PyResult<super::quantum::FermionTerms> {
        let n = 2 * self.inner().m;
        let _terms = self
            .context
            .reserve(mandacaru_math::product(&[n, n, n, n, 128]).map_err(error)?)
            .map_err(error)?;
        Ok(py
            .detach(|| self.inner().fermion_terms())
            .map_err(error)?
            .into_iter()
            .map(|(l, c)| (l, c.re, c.im))
            .collect())
    }
    #[pyo3(signature=(mapping="jordan_wigner"))]
    fn operator(&self, py: Python<'_>, mapping: &str) -> PyResult<PyOperator> {
        let inner = py
            .detach(|| self.inner().operator(&self.context, mapping))
            .map_err(error)?;
        Ok(PyOperator {
            context: self.context.clone(),
            inner,
        })
    }
    #[pyo3(signature=(*,mapping="jordan_wigner",sector=true,dense=false,include_singles=true,sparse=false,pool="fermionic",precision="float64",taper=false,register_free=false,measurement="qwc",bloch_momentum=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn problem(
        &self,
        py: Python<'_>,
        mapping: &str,
        sector: bool,
        dense: bool,
        include_singles: bool,
        sparse: bool,
        pool: &str,
        precision: &str,
        taper: bool,
        register_free: bool,
        measurement: &str,
        bloch_momentum: Option<([usize; 3], Vec<[i64; 3]>)>,
    ) -> PyResult<PyQuantumProblem> {
        let factorized = match measurement {
            "qwc" => false,
            "double-factorized" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown measurement scheme {other:?}; choose 'qwc' or 'double-factorized'"
                )))
            }
        };
        if sparse && dense {
            return Err(PyValueError::new_err(
                "choose either dense or sparse storage",
            ));
        }
        if register_free && (sparse || dense) {
            return Err(PyValueError::new_err(
                "a dense or sparse Hamiltonian matrix needs a state-vector register; a register-free (shot-based) problem builds none",
            ));
        }
        let precision = super::quantum::parse_precision(precision)?;
        let mut inner = py
            .detach(|| {
                self.inner().problem_in(
                    &self.context,
                    mapping,
                    super::quantum::space(register_free, sector),
                    dense,
                    include_singles,
                )
            })
            .map_err(error)?
            .with_precision(precision);
        // The model's own pool (the collinear fermionic one, or the spinor model's spin-orbit one)
        // stays as built; any other name replaces it, and a spinor model refuses the names that
        // keep the spin of an excitation.
        if pool != inner.pool_name {
            py.detach(|| inner.use_pool(pool, include_singles))
                .map_err(error)?;
        }
        if factorized {
            py.detach(|| {
                let plan = self.inner().factorized_measurement(&self.context)?;
                inner.factorize(plan)
            })
            .map_err(error)?;
        }
        if let Some((mesh, orbital_k)) = bloch_momentum {
            py.detach(|| {
                let momentum = mandacaru_algebra::CrystalMomentum::new(mesh, orbital_k)?;
                inner = inner.with_crystal_symmetry(
                    Some(&momentum),
                    self.inner().crystal_point_symmetry.as_ref(),
                )?;
                Ok::<_, mandacaru_math::Error>(())
            })
            .map_err(error)?;
        }
        if taper {
            py.detach(|| inner.taper()).map_err(error)?;
        }
        if sparse {
            super::quantum::attach_sparse(py, &mut inner)?;
        }
        Ok(PyQuantumProblem { inner })
    }
    #[pyo3(signature=(mapping="jordan_wigner"))]
    fn reference_state<'py>(&self, py: Python<'py>, mapping: &str) -> PyResult<Array<'py, C64>> {
        let out = py
            .detach(|| {
                let encoding = Encoding::new(mapping, 2 * self.inner().m, self.inner().particles)?;
                let basis = Basis::register(&self.context, encoding.n_qubits())?;
                let mut state = self.context.allocate::<C64>(basis.len())?;
                state.as_mut_slice()[encoding.reference() as usize] = C64::new(1., 0.);
                Ok::<_, mandacaru_math::Error>(state)
            })
            .map_err(error)?;
        array(py, &[out.as_slice().len()], out.as_slice().to_vec())
    }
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
        .detach(|| {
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
        })
        .map_err(error)?;
    array(py, &[out.as_slice().len()], out.as_slice().to_vec())
}
