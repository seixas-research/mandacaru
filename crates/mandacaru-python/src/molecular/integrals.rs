use super::*;

#[pyclass(name = "MolecularIntegrals", module = "mandacaru._native")]
pub struct PyIntegrals {
    pub inner: Arc<MolecularIntegrals>,
    /// TEMPORARY (the float32 bridge): the float32 integrals `inner` was widened from. A
    /// float32 molecule runs its SCF on these in float32; the response, excited state and
    /// real-time propagation (collinear and spinor) run on them too ([`PyMeanField::narrow`]),
    /// and the state is handed widened to the other consumers until every consumer takes the
    /// generic scalar.
    pub narrow: Option<Arc<MolecularIntegrals<f32>>>,
}

impl Drop for PyIntegrals {
    fn drop(&mut self) {
        let _ = mandacaru_math::release_freed_memory();
    }
}
impl PyIntegrals {
    /// A float64-typed molecule: the integrals as they are.
    pub fn wide(inner: MolecularIntegrals) -> Self {
        Self {
            inner: Arc::new(inner),
            narrow: None,
        }
    }
    /// A float32 molecule: the integrals in float32, and their float64-typed widening for the
    /// consumers that are not generic in the scalar yet.
    pub fn float32(narrow: MolecularIntegrals<f32>) -> mandacaru_math::Result<Self> {
        let narrow = Arc::new(narrow);
        Ok(Self {
            inner: Arc::new(narrow.widened()?),
            narrow: Some(narrow),
        })
    }
    /// The excited state `target` picks of a converged `reference`, with the reference: an
    /// unconverged SCF is reported as such by the caller, not as a response error.
    /// A float32 molecule's state (`narrow`) picks its excited state in float32.
    fn excited(
        &self,
        reference: MeanField,
        narrow: &Narrow,
        target: Option<&PyExcitedStateTarget>,
    ) -> mandacaru_math::Result<(MeanField, Option<Arc<Excited>>)> {
        let excited = match (target.filter(|_| reference.converged), narrow) {
            (Some(target), Some((integrals, state))) => {
                Some(Arc::new(target.solve_narrow(integrals, state)?))
            }
            (Some(target), _) => Some(Arc::new(target.solve(&self.inner, &reference)?)),
            (None, _) => None,
        };
        Ok((reference, excited))
    }
    /// A float32 molecule's `state` widened for the consumers that are not generic in the
    /// scalar yet, and kept as it is, with these float32 integrals, for those that are.
    fn widened_keeping(
        &self,
        narrow: &Arc<MolecularIntegrals<f32>>,
        state: MeanField<f32>,
    ) -> mandacaru_math::Result<(MeanField, Narrow)> {
        let wide = state.widened(&self.inner.context)?;
        Ok((wide, Some((narrow.clone(), Arc::new(state)))))
    }
}
/// A float32 molecule's state and the integrals it ran on ([`PyMeanField::narrow`]).
type Narrow = Option<(Arc<MolecularIntegrals<f32>>, Arc<MeanField<f32>>)>;
#[pymethods]
impl PyIntegrals {
    fn at_geometry(&self, py: Python<'_>, geometry: &crate::PyGeometry) -> PyResult<Self> {
        py.detach(|| match &self.narrow {
            Some(narrow) => Self::float32(narrow.at_geometry(geometry.inner.clone())?),
            None => Ok(Self::wide(self.inner.at_geometry(geometry.inner.clone())?)),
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
    fn apply_electric_field(&mut self, field_v_per_ang: [f64; 3]) -> PyResult<()> {
        const V_PER_ANG_TO_HA_PER_BOHR: f64 = 1.0 / 51.422_067_476_325_89;
        let field = field_v_per_ang.map(|v| v * V_PER_ANG_TO_HA_PER_BOHR);
        let integrals = std::sync::Arc::get_mut(&mut self.inner).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(
                "molecular integrals are shared and cannot be perturbed in place",
            )
        })?;
        mandacaru_molecular::nlo::apply_electric_field(integrals, field, [0.0, 0.0, 0.0])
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
                match samples.as_ref() {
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
    /// a converged reference, collinear or two-component (`"ghf"`). `symmetrize` projects the density onto the molecule's
    /// point group at every iteration (`rhf` and `uhf`; `ghf` refuses it).
    #[pyo3(signature=(method,num_particles,*,max_iterations=300,tolerance=1e-9,diis=true,guesses=3,symmetrize=false,moment_vectors=None,charge=0,n_electrons=None,excited_state=None,checkpoint=None,checkpoint_every=None,resume=None))]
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
        checkpoint: Option<String>,
        checkpoint_every: Option<usize>,
        resume: Option<String>,
    ) -> PyResult<PyMeanField> {
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let schedule = mandacaru_math::checkpoint::Schedule::new(
            checkpoint.as_deref(),
            checkpoint_every,
            resume.as_deref(),
        )
        .map_err(error)?;
        if schedule.is_some() && (moment_vectors.is_some() || target.is_some()) {
            return Err(error(mandacaru_math::Error::Unsupported(
                "noncollinear initial moments and excited states are not checkpointed: \
                 Hartree-Fock energies are ('rhf' and 'uhf')"
                    .into(),
            )));
        }
        // On a group of ranks the Cholesky vectors are split and the Fock matrices are folded
        // over them in the order of the pivots: the energy and the orbitals of one process, bit
        // for bit. What the split does not run is refused here, by name, and on every rank alike.
        let distributed = crate::group::size() > 1;
        if distributed && (moment_vectors.is_some() || target.is_some()) {
            return Err(error(mandacaru_math::Error::Unsupported(
                "noncollinear initial moments and excited states are not run on a group of ranks: \
                 Hartree-Fock energies are ('rhf' and 'uhf')"
                    .into(),
            )));
        }
        // A float32 molecule runs its SCF in float32 (the state is widened for the consumers
        // that are not generic in the scalar yet); a float64 one runs as it is.
        let (inner, excited, narrow) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let request = HartreeFock {
                    method,
                    num_particles,
                    options: &options,
                    moments: moment_vectors
                        .as_deref()
                        .map(|moments| (moments, charge, n_electrons)),
                    schedule: &schedule,
                    distributed,
                };
                let (inner, narrow) = match &self.narrow {
                    Some(narrow) => self.widened_keeping(narrow, request.run(narrow)?)?,
                    None => (request.run(&self.inner)?, None),
                };
                let (inner, excited) = self.excited(inner, &narrow, target)?;
                Ok((inner, excited, narrow))
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
            narrow,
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
        crate::group::require_alone("a molecule's Kohn-Sham calculation").map_err(error)?;
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited, narrow) = py
            .detach(|| -> mandacaru_math::Result<_> {
                // A float32 molecule runs the Kohn-Sham driver in float32 (the state is widened
                // for the consumers that are not generic in the scalar yet, and kept for those
                // that are).
                let (inner, narrow) = match &self.narrow {
                    Some(narrow) => self.widened_keeping(
                        narrow,
                        narrow.kohn_sham_smeared(
                            functional,
                            num_particles,
                            unrestricted,
                            &options,
                            smearing,
                            width,
                        )?,
                    )?,
                    None => (
                        self.inner.kohn_sham_smeared(
                            functional,
                            num_particles,
                            unrestricted,
                            &options,
                            smearing,
                            width,
                        )?,
                        None,
                    ),
                };
                let (inner, excited) = self.excited(inner, &narrow, target)?;
                Ok((inner, excited, narrow))
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
            narrow,
        })
    }

    /// Post-SCF MP2 correlation energy and double-hybrid energy breakdown (in Hartree)
    /// evaluated directly on converged Kohn-Sham orbitals and eigenvalues.
    #[pyo3(signature = (reference, *, scale = 1.0))]
    fn kohn_sham_mp2<'py>(
        &self,
        py: Python<'py>,
        reference: &PyMeanField,
        scale: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = py
            .detach(|| {
                mandacaru_molecular::correlation::kohn_sham_mp2(&self.inner, &reference.inner)
            })
            .map_err(error)?;
        let scf_ha = reference.inner.electronic_energy + self.inner.nuclear;
        let scaled_ha = scale * out.correlation_energy;
        let dict = PyDict::new(py);
        dict.set_item("hybrid_scf_energy_ha", scf_ha)?;
        dict.set_item("correlation_energy", out.correlation_energy)?;
        dict.set_item("os_energy", out.os_energy)?;
        dict.set_item("ss_energy", out.ss_energy)?;
        dict.set_item("mp2_scale", scale)?;
        dict.set_item("mp2_scaled_ha", scaled_ha)?;
        dict.set_item("total_energy_ha", scf_ha + scaled_ha)?;
        Ok(dict)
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
        crate::group::require_alone("a molecule's spinor Kohn-Sham calculation").map_err(error)?;
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited, narrow) = py
            .detach(|| -> mandacaru_math::Result<_> {
                // A float32 molecule runs the spinor driver in float32 and keeps its state for
                // the consumers generic in the scalar (it is widened for the others).
                let scheme = smearing
                    .map(mandacaru_math::smearing::Smearing::parse)
                    .transpose()?;
                let (inner, narrow) = match (&self.narrow, scheme) {
                    (Some(narrow), None) => self.widened_keeping(
                        narrow,
                        narrow.spinor_kohn_sham(functional, electrons, &options)?,
                    )?,
                    (Some(narrow), Some(scheme)) => self.widened_keeping(
                        narrow,
                        narrow.spinor_kohn_sham_with_smearing(
                            functional, electrons, scheme, width, &options,
                        )?,
                    )?,
                    (None, None) => (
                        self.inner
                            .spinor_kohn_sham(functional, electrons, &options)?,
                        None,
                    ),
                    (None, Some(scheme)) => (
                        self.inner.spinor_kohn_sham_with_smearing(
                            functional, electrons, scheme, width, &options,
                        )?,
                        None,
                    ),
                };
                let (inner, excited) = self.excited(inner, &narrow, target)?;
                Ok((inner, excited, narrow))
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
            narrow,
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
        crate::group::require_alone("a molecule's noncollinear spinor Kohn-Sham calculation")
            .map_err(error)?;
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        let (inner, excited, narrow) = py
            .detach(|| -> mandacaru_math::Result<_> {
                let scheme = smearing
                    .map(mandacaru_math::smearing::Smearing::parse)
                    .transpose()?;
                let (inner, narrow) = match (&self.narrow, scheme) {
                    (Some(narrow), None) => self.widened_keeping(
                        narrow,
                        narrow.spinor_kohn_sham_noncollinear(
                            functional,
                            charge,
                            &moments,
                            n_electrons,
                            &options,
                        )?,
                    )?,
                    (Some(narrow), Some(scheme)) => self.widened_keeping(
                        narrow,
                        narrow.spinor_kohn_sham_noncollinear_with_smearing(
                            functional,
                            charge,
                            &moments,
                            n_electrons,
                            scheme,
                            width,
                            &options,
                        )?,
                    )?,
                    (None, None) => (
                        self.inner.spinor_kohn_sham_noncollinear(
                            functional,
                            charge,
                            &moments,
                            n_electrons,
                            &options,
                        )?,
                        None,
                    ),
                    (None, Some(scheme)) => (
                        self.inner.spinor_kohn_sham_noncollinear_with_smearing(
                            functional,
                            charge,
                            &moments,
                            n_electrons,
                            scheme,
                            width,
                            &options,
                        )?,
                        None,
                    ),
                };
                let (inner, excited) = self.excited(inner, &narrow, target)?;
                Ok((inner, excited, narrow))
            })
            .map_err(error)?;
        Ok(PyMeanField {
            inner: Arc::new(inner),
            integrals: self.inner.clone(),
            excited,
            narrow,
        })
    }
}

/// The Hartree-Fock SCF a request of `mean_field` asks for, run in the scalar of the integrals
/// it is handed.
struct HartreeFock<'a> {
    method: &'a str,
    num_particles: [usize; 2],
    options: &'a ScfOptions,
    /// The noncollinear start: one moment vector per atom, the charge and the electron count.
    moments: Option<(&'a [[f64; 3]], i32, Option<usize>)>,
    schedule: &'a Option<mandacaru_math::checkpoint::Schedule>,
    distributed: bool,
}
impl HartreeFock<'_> {
    fn run<R: mandacaru_molecular::real::MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
    ) -> mandacaru_math::Result<mandacaru_molecular::MeanField<R>> {
        let (method, particles, options) = (self.method, self.num_particles, self.options);
        if self.distributed {
            return crate::group::with_ranks(|ranks| {
                let shared = integrals.cholesky_on(ranks)?;
                match self.schedule {
                    Some(schedule) => integrals.mean_field_checkpointed_on(
                        &shared, ranks, method, particles, options, schedule,
                    ),
                    None => integrals.mean_field_on(&shared, ranks, method, particles, options),
                }
            });
        }
        if let Some(schedule) = self.schedule {
            return integrals.mean_field_checkpointed(method, particles, options, schedule);
        }
        match self.moments {
            Some((moments, charge, electrons)) => {
                integrals.mean_field_noncollinear(method, charge, moments, electrons, options)
            }
            None => integrals.mean_field(method, particles, options),
        }
    }
}
