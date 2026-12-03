use super::*;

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
    fn at_geometry(&self, py: Python<'_>, geometry: &crate::PyGeometry) -> PyResult<Self> {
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
    /// a converged collinear reference. `symmetrize` projects the density onto the molecule's
    /// point group at every iteration (`rhf` and `uhf`; `ghf` refuses it).
    #[pyo3(signature=(method,num_particles,*,max_iterations=300,tolerance=1e-9,diis=true,guesses=3,symmetrize=false,moment_vectors=None,charge=0,n_electrons=None,excited_state=None))]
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
        moment_vectors: Option<Vec<[f64; 3]>>,
        charge: i32,
        n_electrons: Option<usize>,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let inner = match moment_vectors.as_deref() {
                    Some(moments) => self.inner.mean_field_noncollinear(
                        method,
                        charge,
                        moments,
                        n_electrons,
                        &options,
                    )?,
                    None => self.inner.mean_field(method, num_particles, &options)?,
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
    /// Kohn-Sham DFT; `excited_state` (from `excited_state_options`) adds the energy and
    /// gradient of one excited state of the converged reference.
    #[pyo3(signature = (functional, num_particles, *, unrestricted=false, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, symmetrize=false, smearing="fermi-dirac", width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None))]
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
        symmetrize: bool,
        smearing: &str,
        width: f64,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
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
    /// `smearing` (`"fermi-dirac"`, `"gaussian"`, or `"methfessel-paxton"`) fills the spinors
    /// with ensemble occupations of `width` Hartree.
    #[pyo3(signature = (functional, electrons, *, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, symmetrize=false, smearing=None, width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None))]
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
        symmetrize: bool,
        smearing: Option<&str>,
        width: f64,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let inner = match smearing {
                    None => self
                        .inner
                        .spinor_kohn_sham(functional, electrons, &options)?,
                    Some(name) => {
                        let scheme = mandacaru_math::smearing::Smearing::parse(name)?;
                        self.inner.spinor_kohn_sham_with_smearing(
                            functional, electrons, scheme, width, &options,
                        )?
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
    #[pyo3(signature = (functional, moments, *, charge=0, n_electrons=None, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, symmetrize=false, smearing=None, width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None))]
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
        symmetrize: bool,
        smearing: Option<&str>,
        width: f64,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let inner = match smearing {
                    None => self.inner.spinor_kohn_sham_noncollinear(
                        functional,
                        charge,
                        &moments,
                        n_electrons,
                        &options,
                    )?,
                    Some(name) => {
                        let scheme = mandacaru_math::smearing::Smearing::parse(name)?;
                        self.inner.spinor_kohn_sham_noncollinear_with_smearing(
                            functional,
                            charge,
                            &moments,
                            n_electrons,
                            scheme,
                            width,
                            &options,
                        )?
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
}
