use super::*;

#[pyclass(name = "MolecularIntegrals", module = "mandacaru._native")]
pub struct PyIntegrals {
    /// The integrals at the precision of the calculation (float32 for a float32 molecule).
    pub inner: Molecule,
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
            inner: Molecule::Float64(Arc::new(inner)),
        }
    }
    /// A float32 molecule: the integrals in float32, which every consumer takes as they are.
    pub fn float32(inner: MolecularIntegrals<f32>) -> Self {
        Self {
            inner: Molecule::Float32(Arc::new(inner)),
        }
    }
}
/// The state `state` of `integrals` with the excited state `target` picks of it (an unconverged
/// reference is reported as such by the caller, not as a response error), at the scalar of the
/// integrals.
fn finished<R: Native>(
    integrals: &Arc<MolecularIntegrals<R>>,
    state: MeanField<R>,
    target: Option<&PyExcitedStateTarget>,
) -> mandacaru_math::Result<PyMeanField> {
    let excited = match target.filter(|_| state.converged) {
        Some(target) => Some(Arc::new(R::excite(target, integrals, &state)?)),
        None => None,
    };
    Ok(PyMeanField {
        held: R::held(integrals.clone(), Arc::new(state)),
        excited,
    })
}
/// The run log's note of an explicit mode on a route it does not reach.
fn unused_multigrid(
    mode: mandacaru_molecular::MultigridScf,
    reason: &'static str,
) -> Option<mandacaru_molecular::scf::MultigridNote> {
    use mandacaru_molecular::{scf::MultigridNote, MultigridScf};
    let name = match mode {
        MultigridScf::Cascadic => "cascadic",
        MultigridScf::VCycle => "vcycle",
        MultigridScf::Auto | MultigridScf::Off => return None,
    };
    Some(MultigridNote::not_run(name, reason))
}

#[pymethods]
impl PyIntegrals {
    fn at_geometry(&self, py: Python<'_>, geometry: &crate::PyGeometry) -> PyResult<Self> {
        with_molecule!(&self.inner, (R, integrals) => py
            .detach(crate::cancel::pooled(&integrals.context, || {
                Ok::<_, mandacaru_math::Error>(Self {
                    inner: R::molecule(Arc::new(integrals.at_geometry(geometry.inner.clone())?)),
                })
            }))
            .map_err(error))
    }
    #[getter]
    fn has_eri(&self) -> bool {
        with_molecule!(&self.inner, (R, integrals) => integrals.has_eri())
    }

    #[getter]
    fn resolution_ratios(&self) -> Vec<f64> {
        with_molecule!(&self.inner, (R, integrals) => integrals
            .resolution_ratios
            .iter()
            .map(|ratio| ratio.report())
            .collect())
    }
    #[pyo3(signature=(*,charge=0,magnetic_moments=Vec::new(),n_electrons=None))]
    fn particles(
        &self,
        charge: i32,
        magnetic_moments: Vec<f64>,
        n_electrons: Option<usize>,
    ) -> PyResult<[usize; 2]> {
        with_molecule!(&self.inner, (R, integrals) => integrals
            .particles_from_moments(charge, &magnetic_moments, n_electrons)
            .map_err(error))
    }
    fn apply_electric_field(&mut self, field_v_per_ang: [f64; 3]) -> PyResult<()> {
        const V_PER_ANG_TO_HA_PER_BOHR: f64 = 1.0 / 51.422_067_476_325_89;
        let field = field_v_per_ang.map(|v| v * V_PER_ANG_TO_HA_PER_BOHR);
        with_molecule!(&mut self.inner, (R, integrals) => {
            let integrals = std::sync::Arc::get_mut(integrals).ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "molecular integrals are shared and cannot be perturbed in place",
                )
            })?;
            mandacaru_molecular::nlo::apply_electric_field(integrals, field, [0.0, 0.0, 0.0])
                .map_err(error)
        })
    }
    fn apply_solvent(&mut self, solvent_json: &str) -> PyResult<()> {
        let value: serde_json::Value = serde_json::from_str(solvent_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let Some(model) =
            mandacaru_periodic::setup::parse::parse_solvent_json(&value).map_err(error)?
        else {
            return Ok(());
        };
        with_molecule!(&mut self.inner, (R, integrals) => {
            let integrals = std::sync::Arc::get_mut(integrals).ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "molecular integrals are shared and cannot attach implicit solvent in place",
                )
            })?;
            if integrals.atomic.is_none() || integrals.corrections.is_some() {
                let msg = if integrals.atomic.is_some() && integrals.corrections.is_some() {
                    "molecular implicit solvation is not implemented for PAW-NAO yet; use basis='NAO'"
                } else {
                    "molecular implicit solvation is implemented for the NAO basis (use basis='NAO', or a periodic box with PAW-LCAO)"
                };
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(msg));
            }
            let centers = integrals.geometry.positions();
            let solv = mandacaru_molecular::solvation::MolecularSolvation::new(
                &integrals.context,
                &integrals.basis,
                centers,
                model,
            )
            .map_err(error)?;
            integrals.solvent = Some(std::sync::Arc::new(solv));
            Ok(())
        })
    }
    #[getter]
    fn n_orbitals(&self) -> usize {
        with_molecule!(&self.inner, (R, integrals) => integrals.m())
    }
    #[getter]
    fn has_spin_orbit(&self) -> bool {
        with_molecule!(&self.inner, (R, integrals) => integrals.has_spin_orbit())
    }
    #[getter]
    fn grid(&self) -> PySpatialGrid {
        with_molecule!(&self.inner, (R, integrals) => PySpatialGrid {
            inner: integrals.output_grid().clone(),
        })
    }
    #[pyo3(signature=(*,include_samples=false,include_hamiltonian=false))]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        include_samples: bool,
        include_hamiltonian: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_molecule!(&self.inner, (R, integrals) => {
        let m = integrals.m();
        let out = PyDict::new(py);
        out.set_item("precision", integrals.samples.precision().name())?;
        for (name, buffer) in [
            ("overlap", &integrals.overlap),
            ("kinetic", &integrals.kinetic),
            ("potential", &integrals.potential),
            ("one_body", &integrals.one),
        ] {
            out.set_item(name, array(py, &[m, m], buffer.as_slice().to_vec())?)?;
        }
        let lowdin: Vec<_> = (0..m)
            .flat_map(|i| (0..m).map(move |j| integrals.lowdin[(i, j)]))
            .collect();
        out.set_item("lowdin", array(py, &[m, m], lowdin)?)?;
        if include_hamiltonian {
            let eri = py
                .detach(crate::cancel::pooled(&integrals.context, || R::whole_eri(integrals)?.dense(&integrals.context)))
                .map_err(error)?;
            out.set_item(
                "two_body",
                array(py, &[m, m, m, m], eri.as_slice().to_vec())?,
            )?;
        }
        out.set_item("nuclear_repulsion", integrals.nuclear)?;
        out.set_item("overlap_min", integrals.overlap_min)?;
        out.set_item(
            "atom_of_orbital",
            integrals
                .basis
                .orbitals
                .iter()
                .map(|o| o.atom)
                .collect::<Vec<_>>(),
        )?;
        if include_samples {
            use mandacaru_math::storage::RealSamples;
            for (name, samples) in [
                ("samples", &integrals.samples),
                ("orthonormal_samples", &integrals.orthonormal_samples),
            ] {
                match samples.as_ref() {
                    RealSamples::Float64(values) => out.set_item(
                        name,
                        array(
                            py,
                            &[m, values.as_slice().len() / m.max(1)],
                            values.as_slice().to_vec(),
                        )?,
                    )?,
                    RealSamples::Float32(values) => out.set_item(
                        name,
                        array(
                            py,
                            &[m, values.as_slice().len() / m.max(1)],
                            values.as_slice().to_vec(),
                        )?,
                    )?,
                }
            }
        }
        out.set_item("has_eri", integrals.has_eri())?;
        if integrals.has_eri() {
            let report = R::whole_eri(integrals).map_err(error)?.report();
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
        })
    }
    /// Hartree-Fock (`"rhf"`, `"uhf"` or `"ghf"`); `excited_state` (from
    /// `excited_state_options`) adds the energy and gradient of one CIS or TDHF excited state of
    /// a converged reference, collinear or two-component (`"ghf"`). `symmetrize` projects the density onto the molecule's
    /// point group at every iteration (`rhf` and `uhf`; `ghf` refuses it).
    #[pyo3(signature=(method,num_particles,*,max_iterations=300,tolerance=1e-9,diis=true,guesses=3,symmetrize=false,moment_vectors=None,charge=0,n_electrons=None,excited_state=None,checkpoint=None,checkpoint_every=None,resume=None,multigrid_scf="auto",initial_guess=None))]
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
        multigrid_scf: &str,
        initial_guess: Option<&str>,
    ) -> PyResult<PyMeanField> {
        let guess_mode = match initial_guess {
            None => 0u8, // auto: SAP on float64 NAO, H_core otherwise
            Some(g) if g.eq_ignore_ascii_case("auto") => 0u8,
            Some(g) if g.eq_ignore_ascii_case("hcore") => 1u8,
            Some(g) if g.eq_ignore_ascii_case("sap") => 2u8,
            Some(other) => {
                return Err(error(mandacaru_math::Error::Invalid(format!(
                    "unknown molecular initial_guess {other:?}; use 'auto', 'sap' or 'hcore'"
                ))));
            }
        };
        use mandacaru_molecular::MultigridScf;
        // Hartree-Fock forms its integrals once and has no grid Fock build to coarsen: an
        // explicit mode runs the single level and the run log says why.
        let unused = unused_multigrid(
            MultigridScf::parse(multigrid_scf).map_err(error)?,
            "Hartree-Fock forms its integrals once and has no grid Fock build to coarsen",
        );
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
        // Every rank of an all-electron molecule holds its own factors: only the grid Cholesky
        // factors split.
        let distributed = crate::group::size() > 1
            && with_molecule!(&self.inner, (R, integrals) => integrals.atomic.is_none());
        if distributed && (moment_vectors.is_some() || target.is_some()) {
            return Err(error(mandacaru_math::Error::Unsupported(
                "noncollinear initial moments and excited states are not run on a group of ranks: \
                 Hartree-Fock energies are ('rhf' and 'uhf')"
                    .into(),
            )));
        }
        // In an implicit solvent the state comes with the integrals that hold its frozen
        // reaction field. What that route does not carry is refused by name.
        let solvated = with_molecule!(&self.inner, (R, integrals) => integrals.solvent.is_some());
        if solvated && (schedule.is_some() || distributed) {
            return Err(error(mandacaru_math::Error::Unsupported(
                "Hartree-Fock in an implicit solvent is run without checkpoints or process groups"
                    .into(),
            )));
        }
        // The SCF runs in the scalar of the molecule.
        with_molecule!(&self.inner, (R, integrals) => crate::cancel::detach_cancellable(
            py,
            &integrals.context,
            || -> mandacaru_math::Result<_> {
                if guess_mode == 2 {
                    if std::mem::size_of::<R>() == 4 {
                        return Err(mandacaru_math::Error::Unsupported(
                            "initial_guess='sap' is built at float64 only".into(),
                        ));
                    }
                    if integrals.atomic.is_none() {
                        return Err(mandacaru_math::Error::Unsupported(
                            "initial_guess='sap' is built for the NAO basis only".into(),
                        ));
                    }
                }
                let use_sap = match guess_mode {
                    2 => true,
                    1 => false,
                    _ => std::mem::size_of::<R>() == 8 && integrals.atomic.is_some() && integrals.corrections.is_none(),
                };
                if let Some(engine) = integrals.atomic.as_ref() {
                    engine.set_sap_guess(use_sap);
                }
                if solvated {
                    let noncollinear = moment_vectors
                        .as_deref()
                        .map(|moments| (moments, charge, n_electrons));
                    let (dressed, mut state) = integrals.solvated_hartree_fock(
                        method,
                        num_particles,
                        noncollinear,
                        &options,
                    )?;
                    state.raised.multigrid = unused;
                    return finished(&std::sync::Arc::new(dressed), state, target);
                }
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
                let mut state = request.run(integrals)?;
                state.raised.multigrid = unused;
                finished(integrals, state, target)
            },
        ))
    }
    /// Kohn-Sham DFT; `excited_state` (from `excited_state_options`) adds the energy and
    /// gradient of one excited state of the converged reference. `spinor=True` solves the
    /// spinor problem of `spinor_kohn_sham` with the same number of electrons (the reference of
    /// a spin-orbit embedding).
    #[pyo3(signature = (functional, num_particles, *, spinor=false, unrestricted=false, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, symmetrize=false, smearing="fermi-dirac", width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None, multigrid_scf="auto", initial_guess=None, sic=None, fix_frame=true))]
    #[allow(clippy::too_many_arguments)]
    fn kohn_sham(
        &self,
        py: Python<'_>,
        functional: &str,
        num_particles: [usize; 2],
        spinor: bool,
        unrestricted: bool,
        max_iterations: usize,
        tolerance: f64,
        diis: bool,
        guesses: usize,
        symmetrize: bool,
        smearing: &str,
        width: f64,
        excited_state: Option<Bound<'_, PyExcitedStateTarget>>,
        multigrid_scf: &str,
        initial_guess: Option<&str>,
        sic: Option<Bound<'_, PyAny>>,
        fix_frame: bool,
    ) -> PyResult<PyMeanField> {
        let sic_options = match sic {
            None => None,
            Some(ref obj) if obj.is_none() => None,
            Some(ref obj) => {
                if let Ok(b) = obj.extract::<bool>() {
                    if !b {
                        None
                    } else {
                        Some(mandacaru_molecular::sic::SicOptions::default())
                    }
                } else {
                    let text = crate::request::json_text(obj)?;
                    Some(mandacaru_molecular::sic::SicOptions::from_json(&text).map_err(error)?)
                }
            }
        };
        let guess_mode = match initial_guess {
            None => 0u8, // auto: SAP on float64 NAO, H_core otherwise
            Some(g) if g.eq_ignore_ascii_case("auto") => 0u8,
            Some(g) if g.eq_ignore_ascii_case("hcore") => 1u8,
            Some(g) if g.eq_ignore_ascii_case("sap") => 2u8,
            Some(other) => {
                return Err(error(mandacaru_math::Error::Invalid(format!(
                    "unknown molecular initial_guess {other:?}; use 'auto', 'sap' or 'hcore'"
                ))));
            }
        };
        if spinor {
            return self.spinor_kohn_sham(
                py,
                functional,
                num_particles[0] + num_particles[1],
                max_iterations,
                tolerance,
                diis,
                guesses,
                symmetrize,
                None,
                width,
                excited_state,
                multigrid_scf,
            );
        }
        crate::group::require_alone("a molecule's Kohn-Sham calculation").map_err(error)?;
        let mg_mode = mandacaru_molecular::MultigridScf::parse(multigrid_scf).map_err(error)?;
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        if let Some(sic_opts) = sic_options {
            let super::Molecule::Float64(integrals) = &self.inner else {
                return Err(error(mandacaru_math::Error::Unsupported(
                    "Self-Interaction Correction (SIC) is built at float64 only".into(),
                )));
            };
            return crate::cancel::detach_cancellable(
                py,
                &integrals.context,
                || -> mandacaru_math::Result<_> {
                    if guess_mode == 2 && integrals.atomic.is_none() {
                        return Err(mandacaru_math::Error::Unsupported(
                            "initial_guess='sap' is built for the NAO basis only".into(),
                        ));
                    }
                    let use_sap = match guess_mode {
                        2 => true,
                        1 => false,
                        _ => integrals.atomic.is_some() && integrals.corrections.is_none(),
                    };
                    if let Some(engine) = integrals.atomic.as_ref() {
                        engine.set_sap_guess(use_sap);
                    }
                    let ks_state = integrals.kohn_sham_smeared(
                        functional,
                        num_particles,
                        unrestricted,
                        &options,
                        smearing,
                        width,
                    )?;
                    let sic_state = mandacaru_molecular::sic::solve_sic(
                        integrals, functional, ks_state, &sic_opts, &options,
                    )?;
                    finished(integrals, sic_state, target)
                },
            );
        }
        with_molecule!(&self.inner, (R, integrals) => crate::cancel::detach_cancellable(
            py,
            &integrals.context,
            || -> mandacaru_math::Result<_> {
                if guess_mode == 2 {
                    if std::mem::size_of::<R>() == 4 {
                        return Err(mandacaru_math::Error::Unsupported(
                            "initial_guess='sap' is built at float64 only".into(),
                        ));
                    }
                    if integrals.atomic.is_none() {
                        return Err(mandacaru_math::Error::Unsupported(
                            "initial_guess='sap' is built for the NAO basis only".into(),
                        ));
                    }
                }
                let use_sap = match guess_mode {
                    2 => true,
                    1 => false,
                    _ => std::mem::size_of::<R>() == 8 && integrals.atomic.is_some() && integrals.corrections.is_none(),
                };
                if let Some(engine) = integrals.atomic.as_ref() {
                    engine.set_sap_guess(use_sap);
                }
                let mg_for_solve = if target.is_none() {
                    mg_mode
                } else {
                    mandacaru_molecular::MultigridScf::Off
                };
                let mut state = integrals.kohn_sham_multigrid_framed(
                    functional,
                    num_particles,
                    unrestricted,
                    &options,
                    smearing,
                    width,
                    mg_for_solve,
                    fix_frame || target.is_some(),
                )?;
                if target.is_some() {
                    state.raised.multigrid = unused_multigrid(
                        mg_mode,
                        "the reference of an excited state is converged on its own grid",
                    );
                }
                finished(integrals, state, target)
            },
        ))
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
        with_molecule!(&self.inner, (R, integrals) => {
        let state = R::state_of(&reference.held).ok_or_else(held::precisions_differ)?;
        let out = py
            .detach(crate::cancel::pooled(&integrals.context, || mandacaru_molecular::correlation::kohn_sham_mp2(integrals, state)))
            .map_err(error)?;
        // The energies are Python floats (the outside interface): `report`.
        let scf_ha = (state.electronic_energy + integrals.nuclear).report();
        let correlation = out.correlation_energy.report();
        let scaled_ha = scale * correlation;
        let dict = PyDict::new(py);
        dict.set_item("hybrid_scf_energy_ha", scf_ha)?;
        dict.set_item("correlation_energy", correlation)?;
        dict.set_item("os_energy", out.os_energy.report())?;
        dict.set_item("ss_energy", out.ss_energy.report())?;
        dict.set_item("mp2_scale", scale)?;
        dict.set_item("mp2_scaled_ha", scaled_ha)?;
        dict.set_item("total_energy_ha", scf_ha + scaled_ha)?;
        Ok(dict)
        })
    }
    /// Spinor (noncollinear) Kohn-Sham with `electrons` in one `2m x 2m` set of orbitals, the
    /// spin-orbit term of a spin-orbit dataset included: a `ghf` state with a functional.
    /// `smearing` (`"fermi-dirac"`, `"gaussian"`, or `"methfessel-paxton"`) fills the spinors
    /// with ensemble occupations of `width` Hartree.
    #[pyo3(signature = (functional, electrons, *, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, symmetrize=false, smearing=None, width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None, multigrid_scf="auto"))]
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
        multigrid_scf: &str,
    ) -> PyResult<PyMeanField> {
        let mg_mode = mandacaru_molecular::MultigridScf::parse(multigrid_scf).map_err(error)?;
        crate::group::require_alone("a molecule's spinor Kohn-Sham calculation").map_err(error)?;
        let options = ScfOptions {
            max_iterations,
            tolerance,
            diis,
            guesses,
            symmetrize,
        };
        let target = excited_state.as_ref().map(|t| t.get());
        with_molecule!(&self.inner, (R, integrals) => py
            .detach(|| crate::cancel::on_pool(&integrals.context, || -> mandacaru_math::Result<_> {
                let scheme = smearing
                    .map(mandacaru_math::smearing::Smearing::parse)
                    .transpose()?;
                let explicit = matches!(
                    mg_mode,
                    mandacaru_molecular::MultigridScf::Cascadic
                        | mandacaru_molecular::MultigridScf::VCycle
                );
                let mut state = match scheme {
                    _ if explicit && target.is_none() => integrals.spinor_kohn_sham_multigrid(
                        functional,
                        electrons,
                        scheme.map(|s| (s, width)),
                        &options,
                        mg_mode,
                    )?,
                    None => integrals.spinor_kohn_sham(functional, electrons, &options)?,
                    Some(scheme) => integrals.spinor_kohn_sham_with_smearing(
                        functional, electrons, scheme, width, &options,
                    )?,
                };
                if target.is_some() {
                    state.raised.multigrid = unused_multigrid(
                        mg_mode,
                        "the reference of an excited state is converged on its own grid",
                    );
                }
                finished(integrals, state, target)
            }))
            .map_err(error))
    }
    /// Spinor Kohn-Sham from a noncollinear start: one initial moment vector per atom (Bohr
    /// magneton), the collinear state with the moments' lengths turned per atom.
    #[pyo3(signature = (functional, moments, *, charge=0, n_electrons=None, max_iterations=300, tolerance=1e-9, diis=true, guesses=3, symmetrize=false, smearing=None, width=mandacaru_molecular::occupation::DEFAULT_WIDTH, excited_state=None, multigrid_scf="auto"))]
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
        multigrid_scf: &str,
    ) -> PyResult<PyMeanField> {
        let mg_mode = mandacaru_molecular::MultigridScf::parse(multigrid_scf).map_err(error)?;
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
        with_molecule!(&self.inner, (R, integrals) => py
            .detach(|| crate::cancel::on_pool(&integrals.context, || -> mandacaru_math::Result<_> {
                let scheme = smearing
                    .map(mandacaru_math::smearing::Smearing::parse)
                    .transpose()?;
                let explicit = matches!(
                    mg_mode,
                    mandacaru_molecular::MultigridScf::Cascadic
                        | mandacaru_molecular::MultigridScf::VCycle
                );
                let mut state = match scheme {
                    _ if explicit && target.is_none() => integrals
                        .spinor_kohn_sham_noncollinear_multigrid(
                            functional,
                            charge,
                            &moments,
                            n_electrons,
                            scheme.map(|s| (s, width)),
                            &options,
                            mg_mode,
                        )?,
                    None => integrals.spinor_kohn_sham_noncollinear(
                        functional,
                        charge,
                        &moments,
                        n_electrons,
                        &options,
                    )?,
                    Some(scheme) => integrals.spinor_kohn_sham_noncollinear_with_smearing(
                        functional,
                        charge,
                        &moments,
                        n_electrons,
                        scheme,
                        width,
                        &options,
                    )?,
                };
                if target.is_some() {
                    state.raised.multigrid = unused_multigrid(
                        mg_mode,
                        "the reference of an excited state is converged on its own grid",
                    );
                }
                finished(integrals, state, target)
            }))
            .map_err(error))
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

/// The grid of a sampled output: `grid`, or a grid of `grid_spacing` Angstrom over the molecule
/// of `integrals` (`MolecularIntegrals::sampling_grid`); `None` asks for the default.
#[pyfunction]
#[pyo3(signature=(integrals, grid=None, grid_spacing=None))]
pub(crate) fn sampled_grid(
    integrals: Option<PyRef<'_, PyIntegrals>>,
    grid: Option<PyRef<'_, PySpatialGrid>>,
    grid_spacing: Option<f64>,
) -> PyResult<Option<PySpatialGrid>> {
    let Some(spacing) = grid_spacing else {
        return Ok(grid.map(|grid| PySpatialGrid {
            inner: grid.inner.clone(),
        }));
    };
    if grid.is_some() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "specify grid or grid_spacing, not both",
        ));
    }
    let Some(integrals) = integrals else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "grid_spacing samples a converged molecule",
        ));
    };
    let spacing = spacing * mandacaru_math::units::ANGSTROM_TO_BOHR;
    with_molecule!(&integrals.inner, (R, integrals) => integrals
        .sampling_grid(spacing)
        .map(|inner| Some(PySpatialGrid { inner }))
        .map_err(error))
}
