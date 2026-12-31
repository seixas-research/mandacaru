//! Owned periodic inputs and results. Numerical loops run detached in Rust.
use super::periodic_held::{reported, with_built, with_solved, Built, Precise, Solved};
use super::{array, copy, error, Array, PyContext};
use mandacaru_math::{product, storage::MatrixSource, Real, C64};
use mandacaru_periodic::{spectrum::Smearing, Crystal, KPoint, Options};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{prelude::*, types::PyDict};
use std::sync::Arc;
fn corep_label(corep: mandacaru_periodic::space_group::double_group::CorepKind) -> &'static str {
    use mandacaru_periodic::space_group::double_group::CorepKind;
    match corep {
        CorepKind::UnitaryOnly => "unitary",
        CorepKind::TypeA => "a",
        CorepKind::TypeB => "b",
        CorepKind::TypeC { .. } => "c",
    }
}

fn crystal_band_irreps_to_py<'py>(
    py: Python<'py>,
    out_data: &mandacaru_periodic::irreps::CrystalBandIrreps,
) -> PyResult<Bound<'py, PyDict>> {
    use pyo3::types::PyList;
    let out = PyDict::new(py);
    out.set_item("k_fractional", out_data.double_group.k_frac.to_vec())?;
    out.set_item("n_unitary", out_data.double_group.unitary.len())?;
    out.set_item("bar_e", out_data.double_group.bar_e)?;
    out.set_item("max_unitarity_error", out_data.irreps.max_unitarity_error)?;
    out.set_item("overlap_residual", out_data.overlap_residual)?;

    let irreps_list = PyList::empty(py);
    for irrep in &out_data.double_group.irreps {
        let d = PyDict::new(py);
        d.set_item("index", irrep.index)?;
        d.set_item("dimension", irrep.dimension)?;
        d.set_item("spinor", irrep.spinor)?;
        d.set_item("corep", corep_label(irrep.corep))?;
        d.set_item(
            "characters",
            irrep
                .characters
                .iter()
                .map(|c| (c.re, c.im))
                .collect::<Vec<_>>(),
        )?;
        irreps_list.append(d)?;
    }
    out.set_item("irreps", irreps_list)?;

    let clusters_list = PyList::empty(py);
    for cl in &out_data.irreps.clusters {
        let d = PyDict::new(py);
        d.set_item("lo", cl.lo)?;
        d.set_item("hi", cl.hi)?;
        d.set_item("energy", cl.energy)?;
        d.set_item("dominant_irrep", cl.dominant_irrep)?;
        d.set_item(
            "spinor",
            out_data.double_group.irreps[cl.dominant_irrep].spinor,
        )?;
        d.set_item("corep", corep_label(cl.corep))?;
        d.set_item("irreps", cl.irreps.clone())?;
        clusters_list.append(d)?;
    }
    out.set_item("clusters", clusters_list)?;
    Ok(out)
}

fn crystal_band_irreps_from_parts<'py>(
    py: Python<'py>,
    dg: &mandacaru_periodic::space_group::double_group::DoubleGroup,
    irreps: &mandacaru_periodic::irreps::BandIrreps,
    overlap_residual: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let wrapped = mandacaru_periodic::irreps::CrystalBandIrreps {
        double_group: dg.clone(),
        irreps: irreps.clone(),
        overlap_residual,
    };
    crystal_band_irreps_to_py(py, &wrapped)
}

fn dipole_selection_to_py<'py>(
    py: Python<'py>,
    sel: &mandacaru_periodic::irreps::DipoleSelection,
) -> PyResult<Bound<'py, PyDict>> {
    let out =
        crystal_band_irreps_from_parts(py, &sel.double_group, &sel.irreps, sel.overlap_residual)?;
    out.set_item("n_valence", sel.n_valence)?;
    out.set_item("n_conduction", sel.n_conduction)?;
    out.set_item("allowed", sel.allowed.clone())?;
    out.set_item(
        "allowed_axes",
        (
            sel.allowed_axes[0].clone(),
            sel.allowed_axes[1].clone(),
            sel.allowed_axes[2].clone(),
        ),
    )?;
    out.set_item("weights", sel.weights.clone())?;
    Ok(out)
}

pub(super) fn input_arrays(
    ctx: &mandacaru_math::Context,
    values: &Bound<'_, PyDict>,
    metadata: &str,
    precision: Option<mandacaru_math::storage::Precision>,
    consume: bool,
) -> PyResult<mandacaru_periodic::input::InputArrays> {
    use mandacaru_math::{storage::ComplexSamples, storage::Precision};
    use mandacaru_periodic::{input::InputArray, input::InputArrays};
    let _metadata = ctx
        .reserve(product(&[metadata.len(), 32]).map_err(error)?)
        .map_err(error)?;
    let metadata: serde_json::Value = serde_json::from_str(metadata)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let precision = match precision {
        Some(p) => p,
        None => {
            Precision::parse(metadata["precision"].as_str().unwrap_or("float64")).map_err(error)?
        }
    };
    let raw = metadata
        .as_array()
        .or_else(|| metadata["kpoints"].as_array());
    let sample_keys: std::collections::BTreeSet<_> = raw
        .into_iter()
        .flatten()
        .filter_map(|row| row["psi"].as_str())
        .collect();
    let mut out = InputArrays::default();
    let mut sample_bytes = 0usize;
    for key in &sample_keys {
        if let Some(value) = values.get_item(*key)? {
            let length = if let Ok(data) = value.extract::<PyReadonlyArrayDyn<'_, C64>>() {
                data.len()
            } else {
                value
                    .extract::<PyReadonlyArrayDyn<'_, numpy::Complex32>>()?
                    .len()
            };
            let bytes = product(&[
                length,
                if precision == Precision::Float32 {
                    8
                } else {
                    16
                },
            ])
            .map_err(error)?;
            sample_bytes = sample_bytes
                .checked_add(bytes)
                .ok_or_else(|| error(mandacaru_math::Error::Overflow))?;
        }
    }
    let archive = ctx.offloads(sample_bytes);
    // A private, disposable handoff dictionary can release each Python array
    // as soon as Rust has copied or archived it. Public callers keep ownership.
    for py_key in values.keys().iter() {
        let value = values.get_item(&py_key)?.ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err("input array disappeared during transfer")
        })?;
        let key: String = py_key.extract()?;
        let owned = if let Ok(array) = value.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            super::layout(&array)?;
            InputArray::Real(ctx.copy_slice(array.as_slice()?).map_err(error)?)
        } else if let Ok(array) = value.extract::<PyReadonlyArrayDyn<'_, C64>>() {
            super::layout(&array)?;
            if sample_keys.contains(key.as_str()) || metadata["hats"].as_str() == Some(key.as_str())
            {
                let is_hat = metadata["hats"].as_str() == Some(key.as_str());
                let precision = if is_hat {
                    Precision::Float64
                } else {
                    precision
                };
                let archive = if is_hat {
                    ctx.offloads(product(&[array.len(), 16]).map_err(error)?)
                } else {
                    archive
                };
                InputArray::Samples(
                    if archive {
                        ComplexSamples::archived_copy(ctx, array.as_slice()?, precision)
                    } else {
                        ComplexSamples::copy(ctx, array.as_slice()?, precision)
                    }
                    .map_err(error)?,
                )
            } else {
                InputArray::Complex(ctx.copy_slice(array.as_slice()?).map_err(error)?)
            }
        } else if let Ok(array) = value.extract::<PyReadonlyArrayDyn<'_, numpy::Complex32>>() {
            super::layout(&array)?;
            if !sample_keys.contains(key.as_str()) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "complex64 inputs are reserved for Bloch samples",
                ));
            }
            InputArray::Samples(
                ComplexSamples::copy_float32(ctx, array.as_slice()?, precision, archive)
                    .map_err(error)?,
            )
        } else if let Ok(array) = value.extract::<PyReadonlyArrayDyn<'_, u64>>() {
            super::layout(&array)?;
            InputArray::Indices(ctx.copy_slice(array.as_slice()?).map_err(error)?)
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "array {key} must have float64, complex128, complex64 Bloch samples or uint64 dtype"
            )));
        };
        out.0.insert(key, owned);
        if consume {
            values.del_item(&py_key)?;
        }
    }
    Ok(out)
}
fn matrix_values<R: mandacaru_math::Real>(
    a: &nalgebra::DMatrix<num_complex::Complex<R>>,
) -> Vec<C64> {
    (0..a.nrows())
        .flat_map(|i| {
            (0..a.ncols()).map(move |j| C64::new(a[(i, j)].re.report(), a[(i, j)].im.report()))
        })
        .collect()
}
#[pyclass(name = "PeriodicSymmetry", module = "mandacaru._native", frozen)]
pub struct PyPeriodicSymmetry {
    pub n_operations: usize,
}

#[pymethods]
impl PyPeriodicSymmetry {
    #[getter]
    fn n_operations(&self) -> usize {
        self.n_operations
    }
}

/// The SCF options of a crystal solve, parsed and validated: one parser for the crystal of one
/// process and the crystal split over a group of ranks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scf_options(
    max_iterations: usize,
    tolerance: f64,
    density_tolerance: f64,
    smearing: &str,
    width_ha: f64,
    mixing: f64,
    history: usize,
    exxdiv_treatment: &str,
    algorithm: &str,
    spin_mixing: Option<f64>,
    eigensolver: &str,
    switch_tolerance: f64,
) -> PyResult<Options> {
    let exxdiv = mandacaru_periodic::screened_exchange::ExxDivTreatment::parse(exxdiv_treatment)
        .map_err(error)?;
    let scf_algo = mandacaru_periodic::solver::ScfAlgorithm::parse(algorithm).map_err(error)?;
    let eigen_algo = mandacaru_periodic::solver::Eigensolver::parse(eigensolver).map_err(error)?;
    Ok(Options {
        max_iterations,
        tolerance,
        density_tolerance,
        smearing: Smearing::parse(smearing).map_err(error)?,
        width: width_ha,
        mixing,
        history,
        exxdiv_treatment: exxdiv,
        algorithm: scf_algo,
        spin_mixing,
        eigensolver: eigen_algo,
        switch_tolerance,
        electrons_override: None,
    })
}

/// The `(atom, l)` of every basis function of a crystal's description, spinor copies included.
pub(crate) fn orbital_groups_of<R: mandacaru_periodic::real::PeriodicReal>(
    crystal: &Crystal<R>,
) -> Vec<(usize, usize)> {
    let Some(desc) = &crystal.description else {
        return Vec::new();
    };
    let mut groups = Vec::with_capacity(desc.function_atom.len());
    for (&atom, &table_idx) in desc.function_atom.iter().zip(&desc.function_table) {
        let l = desc.tables.get(table_idx).map(|t| t.l).unwrap_or(0);
        groups.push((atom, l));
    }
    if crystal.spinor {
        let len = groups.len();
        for i in 0..len {
            groups.push(groups[i]);
        }
    }
    groups
}

#[pyclass(name = "PeriodicProblem", module = "mandacaru._native", frozen)]
pub struct PyCrystal {
    pub inner: Built,
    pub setup: Option<Arc<mandacaru_periodic::setup::PeriodicSetup>>,
}

impl Drop for PyCrystal {
    fn drop(&mut self) {
        let _ = mandacaru_math::release_freed_memory();
    }
}
#[pymethods]
impl PyCrystal {
    #[getter]
    fn context(&self) -> PyContext {
        PyContext {
            inner: self.inner.context().clone(),
        }
    }
    #[getter]
    fn functional(&self) -> &str {
        with_built!(&self.inner, (R, c) => &c.functional)
    }
    #[getter]
    fn precision(&self) -> &'static str {
        with_built!(&self.inner, (R, c) => c.precision.name())
    }
    #[getter]
    fn spins(&self) -> usize {
        with_built!(&self.inner, (R, c) => c.spins)
    }
    #[getter]
    fn spinor(&self) -> bool {
        with_built!(&self.inner, (R, c) => c.spinor)
    }
    #[getter]
    fn time_reversal(&self) -> bool {
        with_built!(&self.inner, (R, c) => c.time_reversal)
    }
    #[getter]
    pub(crate) fn kpoints(&self) -> Option<Vec<[f64; 3]>> {
        self.setup.as_ref().map(|s| s.kpoints_cart.clone())
    }
    /// The pins of the discretization this crystal was set up with, `(filter_cutoff, sigma)` in
    /// Bohr^-1 and Bohr: what a later setup at the same grid count holds, so that the basis of a
    /// fixed-count volume scan does not follow the cell.
    #[getter]
    fn discretization(&self) -> Option<(f64, f64)> {
        self.setup
            .as_ref()
            .map(|s| (s.pins.filter_cutoff, s.pins.sigma))
    }
    #[getter]
    fn kpoints_fractional(&self) -> Option<Vec<[f64; 3]>> {
        self.setup.as_ref().map(|s| s.kpoints_frac.clone())
    }
    #[getter]
    pub(crate) fn weights(&self) -> Option<Vec<f64>> {
        self.setup.as_ref().map(|s| s.weights.clone())
    }
    #[getter]
    fn symmetry(&self) -> Option<PyPeriodicSymmetry> {
        self.setup.as_ref().and_then(|s| {
            s.symmetry.as_ref().map(|sym| PyPeriodicSymmetry {
                n_operations: sym.len(),
            })
        })
    }
    /// The DFT+U shells the crystal carries, `(atom, symbol, l, u_ha, j_ha)`; `None` without.
    #[getter]
    fn hubbard(&self) -> Option<Vec<(usize, String, usize, f64, f64)>> {
        with_built!(&self.inner, (R, c) => super::hubbard::definition(c))
    }
    /// Raises unless the `hubbard_u` option (JSON text) agrees with the DFT+U table this crystal
    /// carries; the file owns the correction.
    fn check_hubbard_u(&self, spec: &str) -> PyResult<()> {
        with_built!(&self.inner, (R, c) => super::hubbard::check_loaded(spec, c))
    }
    #[getter]
    fn n_orbitals(&self) -> usize {
        with_built!(&self.inner, (R, c) => c.m)
    }
    /// The real-space grid of the cell (periodic).
    #[getter]
    fn grid(&self) -> super::geometry::PySpatialGrid {
        super::geometry::PySpatialGrid {
            inner: with_built!(&self.inner, (R, c) => c.grid.clone()),
        }
    }
    /// Valence electrons per cell, the charge of the cell included.
    #[getter]
    fn electrons(&self) -> f64 {
        with_built!(&self.inner, (R, c) => c.electrons.report())
    }
    /// Solve Grand-Canonical DFT (GC-DFT) at constant electrode potential $U$.
    #[pyo3(signature=(*, target_potential=0.0, potential_ref="SHE", she_reference=4.44, potential_tol=1e-3, max_outer_steps=16, surface_area_bohr2=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_constant_potential<'py>(
        &self,
        py: Python<'py>,
        target_potential: f64,
        potential_ref: &str,
        she_reference: f64,
        potential_tol: f64,
        max_outer_steps: usize,
        surface_area_bohr2: Option<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use mandacaru_periodic::electrochemistry::{
            solve_constant_potential, ElectrochemistryConfig, PotentialReference,
        };
        let cfg = ElectrochemistryConfig {
            target_potential,
            potential_ref: PotentialReference::parse(potential_ref).map_err(error)?,
            she_reference,
            potential_tol,
            max_outer_steps,
            surface_area_bohr2,
            initial_capacitance_e_per_ha: None,
        };
        let opts = mandacaru_periodic::solver::Options::default();
        let (gc_txt, gc_dict, result) = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_built!(&self.inner, (R, c) => {
                    let gc = solve_constant_potential(&**c, &opts, &cfg, None)?;
                    let txt = gc.to_txt(&cfg);
                    let held = <R as Precise>::solved(c.clone(), Arc::new(gc.result));
                    Ok::<_, mandacaru_math::Error>((
                        txt,
                        (
                            gc.grand_potential_ha,
                            gc.excess_charge_e,
                            gc.surface_charge_uc_cm2,
                            gc.potential_she_v,
                            gc.pzc_she_v,
                            gc.work_function_ev,
                            gc.converged_electrons,
                            gc.outer_iterations,
                            gc.converged,
                        ),
                        held,
                    ))
                })
            }))
            .map_err(error)?;
        let (grand, excess, surface, potential, pzc, work, electrons, outer, converged) = gc_dict;
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("grand_potential_ev", grand * 27.211386245988)?;
        dict.set_item("excess_charge_e", excess)?;
        dict.set_item("surface_charge_uc_cm2", surface)?;
        dict.set_item("potential_she_v", potential)?;
        dict.set_item("pzc_she_v", pzc)?;
        dict.set_item("work_function_ev", work)?;
        dict.set_item("converged_electrons", electrons)?;
        dict.set_item("outer_iterations", outer)?;
        dict.set_item("converged", converged)?;
        dict.set_item("electrochemistry_txt", gc_txt)?;
        dict.set_item(
            "result",
            PyPeriodicResult {
                inner: result,
                setup: self.setup.clone(),
                rebuilt_setup: std::sync::OnceLock::new(),
                response: std::sync::OnceLock::new(),
            },
        )?;
        Ok(dict)
    }
    /// The crystal's atoms `(symbols, centers)` (Bohr, `n x 3`) from its own description
    /// (`Description::atoms`), `None` for a crystal without one (an older snapshot).
    #[getter]
    fn atoms<'py>(&self, py: Python<'py>) -> PyResult<Option<(Vec<String>, Array<'py, f64>)>> {
        let Some(description) = with_built!(&self.inner, (R, c) => c.description.as_ref()) else {
            return Ok(None);
        };
        let atoms = description.atoms();
        let centers: Vec<f64> = atoms.iter().flat_map(|(_, c)| *c).collect();
        Ok(Some((
            atoms.into_iter().map(|(symbol, _)| symbol).collect(),
            array(py, &[centers.len() / 3, 3], centers)?,
        )))
    }
    #[getter]
    fn orbital_groups(&self) -> PyResult<Vec<(usize, usize)>> {
        Ok(with_built!(&self.inner, (R, c) => orbital_groups_of(c)))
    }
    fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        py.detach(|| with_built!(&self.inner, (R, c) => c.save(path)))
            .map_err(error)
    }
    #[pyo3(signature=(*,max_iterations=300,tolerance=1e-7,density_tolerance=1e-5,smearing="fermi-dirac",width_ha=0.003674932217565499,mixing=0.25,history=7,exxdiv_treatment="none",algorithm="diis",spin_mixing=None,eigensolver="davidson",switch_tolerance=1e-2,checkpoint=None,checkpoint_every=None,resume=None,save_state=None,load_state=None))]
    fn solve(
        &self,
        py: Python<'_>,
        max_iterations: usize,
        tolerance: f64,
        density_tolerance: f64,
        smearing: &str,
        width_ha: f64,
        mixing: f64,
        history: usize,
        exxdiv_treatment: &str,
        algorithm: &str,
        spin_mixing: Option<f64>,
        eigensolver: &str,
        switch_tolerance: f64,
        checkpoint: Option<String>,
        checkpoint_every: Option<usize>,
        resume: Option<String>,
        save_state: Option<String>,
        load_state: Option<String>,
    ) -> PyResult<PyPeriodicResult> {
        let options = scf_options(
            max_iterations,
            tolerance,
            density_tolerance,
            smearing,
            width_ha,
            mixing,
            history,
            exxdiv_treatment,
            algorithm,
            spin_mixing,
            eigensolver,
            switch_tolerance,
        )?;
        let schedule = mandacaru_math::checkpoint::Schedule::new(
            checkpoint.as_deref(),
            checkpoint_every,
            resume.as_deref(),
        )
        .map_err(error)?;
        if load_state.is_some() && (schedule.is_some() || save_state.is_some()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "load_state reads a converged state instead of running the SCF: it cannot be \
                 combined with checkpoint, resume or save_state",
            ));
        }
        if save_state.is_some() {
            // Before the SCF, not after it: a crystal the file cannot carry is refused at once.
            with_built!(&self.inner, (R, c) => c.require_state_support()).map_err(error)?;
        }
        let inner = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_built!(&self.inner, (R, c) => {
                    if let Some(path) = &load_state {
                        let state = c.load_state(&options, std::path::Path::new(path))?;
                        return Ok(<R as Precise>::solved(c.clone(), Arc::new(state)));
                    }
                    let solved = match &schedule {
                        Some(schedule) => c.solve_checkpointed(&options, schedule),
                        None => c.solve(&options),
                    }?;
                    if let Some(path) = &save_state {
                        c.save_state(&solved, &options, std::path::Path::new(path))?;
                    }
                    Ok(<R as Precise>::solved(c.clone(), Arc::new(solved)))
                })
            }))
            .map_err(error)?;
        Ok(PyPeriodicResult {
            inner,
            setup: self.setup.clone(),
            rebuilt_setup: std::sync::OnceLock::new(),
            response: std::sync::OnceLock::new(),
        })
    }
    #[pyo3(signature=(result, *, alphas=None, self_consistent=false, damping=0.5, max_iterations=10, tolerance_ha=None, kernel="spin-summed", spread_tolerance_ha=None, energy_scale=1.0, unit="Ha"))]
    #[allow(clippy::too_many_arguments)]
    fn hubbard_response(
        &self,
        py: Python<'_>,
        result: &PyPeriodicResult,
        alphas: Option<Vec<f64>>,
        self_consistent: bool,
        damping: f64,
        max_iterations: usize,
        tolerance_ha: Option<f64>,
        kernel: &str,
        spread_tolerance_ha: Option<f64>,
        energy_scale: f64,
        unit: &str,
    ) -> PyResult<super::hubbard::PyHubbardResponse> {
        result.hubbard_response(
            py,
            alphas,
            self_consistent,
            damping,
            max_iterations,
            tolerance_ha,
            kernel,
            spread_tolerance_ha,
            energy_scale,
            unit,
        )
    }
}
#[pyclass(name = "PeriodicResult", module = "mandacaru._native", frozen)]
pub struct PyPeriodicResult {
    pub inner: Solved,
    pub setup: Option<Arc<mandacaru_periodic::setup::PeriodicSetup>>,
    rebuilt_setup: std::sync::OnceLock<Arc<mandacaru_periodic::setup::PeriodicSetup>>,
    /// The geometry, quadrature and frozen state a force and a stress of this result share, formed
    /// by the first of them.
    response: std::sync::OnceLock<Forces>,
}

/// The force and stress engine of a result, at the precision of its crystal.
/// Forces per atom as an `(atoms, 3)` array of the run's scalar.
fn force_array<R: numpy::Element>(
    py: Python<'_>,
    forces: Vec<[R; 3]>,
) -> PyResult<Bound<'_, PyAny>> {
    let atoms = forces.len();
    Ok(array(py, &[atoms, 3], forces.into_iter().flatten().collect())?.into_any())
}

/// The stress record with its tensors in the run's scalar; the volume is a Python float (float64:
/// the interface).
fn stress_dict<R: numpy::Element>(
    py: Python<'_>,
    stress: mandacaru_periodic::stress_terms::Stress<R>,
) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    for (name, tensor) in [("sigma", stress.sigma), ("gradient", stress.gradient)] {
        out.set_item(
            name,
            array(py, &[3, 3], tensor.into_iter().flatten().collect())?,
        )?;
    }
    out.set_item("volume", stress.volume)?;
    Ok(out)
}

pub(crate) enum Forces {
    Float64(mandacaru_periodic::response::Response<f64>),
    Float32(mandacaru_periodic::response::Response<f32>),
}

impl PyPeriodicResult {
    /// The implicit-solvation terms of the SCF, `None` without a solvent.
    fn solvation_state(&self) -> Option<&mandacaru_periodic::solvation::SolvationState> {
        with_solved!(&self.inner, (R, c, r) => r.solvation.as_ref())
    }
    /// The exchange-correlation functional of the calculation.
    pub(crate) fn functional_name(&self) -> String {
        with_solved!(&self.inner, (R, c, r) => c.functional.clone())
    }
    /// The options the SCF ran with.
    pub(crate) fn options(&self) -> &mandacaru_periodic::Options {
        with_solved!(&self.inner, (R, c, r) => &r.options)
    }
    /// The iteration record.
    pub(crate) fn history(&self) -> &[mandacaru_periodic::solver::Iteration] {
        with_solved!(&self.inner, (R, c, r) => r.history.as_slice())
    }
    pub(crate) fn resolve_setup(
        &self,
        py: Python<'_>,
    ) -> PyResult<Arc<mandacaru_periodic::setup::PeriodicSetup>> {
        if let Some(setup) = &self.setup {
            return Ok(setup.clone());
        }
        if let Some(setup) = self.rebuilt_setup.get() {
            return Ok(setup.clone());
        }
        let rebuilt = py
            .detach(|| {
                with_solved!(&self.inner, (R, c, s) => {
                    mandacaru_periodic::setup::PeriodicSetup::from_crystal(c)
                })
            })
            .map(Arc::new)
            .map_err(error)?;
        Ok(self.rebuilt_setup.get_or_init(|| rebuilt).clone())
    }

    /// The force and stress engine of this result, formed by the first call.
    fn response(&self) -> mandacaru_math::Result<&Forces> {
        if let Some(response) = self.response.get() {
            return Ok(response);
        }
        let response = match &self.inner {
            Solved::Float64(c, _) => {
                Forces::Float64(mandacaru_periodic::response::Response::new(c)?)
            }
            Solved::Float32(c, _) => {
                Forces::Float32(mandacaru_periodic::response::Response::new(c)?)
            }
        };
        Ok(self.response.get_or_init(|| response))
    }
}

impl Drop for PyPeriodicResult {
    fn drop(&mut self) {
        let _ = mandacaru_math::release_freed_memory();
    }
}
/// Build the standard Python `solvation` dictionary from `(model, state)` in user units.
pub(crate) fn solvation_dict<'py>(
    py: Python<'py>,
    model: &mandacaru_periodic::solvation::SolventModel,
    state: &mandacaru_periodic::solvation::SolvationState,
    box_txt: &str,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::units::{to_user, Quantity};
    let user = |value: f64, quantity| to_user(&[value], quantity, atomic_units, 1).map_err(error);
    let dict = PyDict::new(py);
    dict.set_item("solvent", model.name.clone())?;
    dict.set_item("eps_static", model.eps_static)?;
    dict.set_item("eps_optical", model.eps_optical)?;
    dict.set_item("optical_mode", format!("{:?}", model.optical_mode))?;
    dict.set_item("total", user(state.e_total, Quantity::Energy)?[0])?;
    dict.set_item(
        "electrostatic",
        user(state.e_electrostatic, Quantity::Energy)?[0],
    )?;
    dict.set_item("cavitation", user(state.e_cavitation, Quantity::Energy)?[0])?;
    dict.set_item("ionic", user(state.e_ionic, Quantity::Energy)?[0])?;
    dict.set_item("diffuse_ionic_charge", state.diffuse_ionic_charge)?;
    dict.set_item("surface_area", user(state.surface_area, Quantity::Area)?[0])?;
    dict.set_item(
        "bulk_potential_plateau",
        user(state.bulk_potential_plateau, Quantity::Energy)?[0],
    )?;
    dict.set_item("gpe_iterations", state.gpe_iterations)?;
    dict.set_item("residual", state.residual)?;
    dict.set_item("energy_unit", if atomic_units { "Ha" } else { "eV" })?;
    dict.set_item("txt", state.to_txt(model) + box_txt)?;
    Ok(dict)
}

#[pymethods]
impl PyPeriodicResult {
    /// The electrons of each spin of this crystal from its `(spins, kpoints, bands)` occupations
    /// and k-point weights (`derived::electron_counts`).
    #[getter]
    fn electron_counts(&self) -> PyResult<(f64, f64)> {
        let [a, b] = with_solved!(&self.inner, (R, c, r) => r.electron_counts(c)).map_err(error)?;
        Ok((a, b))
    }
    #[getter]
    fn e_solvation_ev(&self) -> Option<f64> {
        self.solvation_state().map(|s| s.e_total * 27.211386245988)
    }
    #[getter]
    fn e_electrostatic_ev(&self) -> Option<f64> {
        self.solvation_state()
            .map(|s| s.e_electrostatic * 27.211386245988)
    }
    #[getter]
    fn e_cavitation_ev(&self) -> Option<f64> {
        self.solvation_state()
            .map(|s| s.e_cavitation * 27.211386245988)
    }
    #[getter]
    fn e_ionic_ev(&self) -> Option<f64> {
        self.solvation_state().map(|s| s.e_ionic * 27.211386245988)
    }
    #[getter]
    fn diffuse_ionic_charge(&self) -> Option<f64> {
        self.solvation_state().map(|s| s.diffuse_ionic_charge)
    }
    #[getter]
    fn solvation_txt(&self) -> Option<String> {
        with_solved!(&self.inner, (R, c, r) => r.solvation_txt(c))
    }
    /// The implicit-solvent terms of the SCF in the user's units (eV, Angstrom^2; Hartree and
    /// Bohr^2 with `atomic_units`), or `None` for a crystal with no solvent.
    #[pyo3(signature=(*, atomic_units=false))]
    fn solvation<'py>(
        &self,
        py: Python<'py>,
        atomic_units: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        use mandacaru_math::units::{to_user, Quantity};
        let (Some(state), Some(model)) = (
            self.solvation_state(),
            with_solved!(&self.inner, (R, c, r) => c.solvent.as_ref()),
        ) else {
            return Ok(None);
        };
        let user =
            |value: f64, quantity| to_user(&[value], quantity, atomic_units, 1).map_err(error);
        let dict = PyDict::new(py);
        dict.set_item("solvent", model.name.clone())?;
        dict.set_item("eps_static", model.eps_static)?;
        dict.set_item("eps_optical", model.eps_optical)?;
        dict.set_item("optical_mode", format!("{:?}", model.optical_mode))?;
        dict.set_item("total", user(state.e_total, Quantity::Energy)?[0])?;
        dict.set_item(
            "electrostatic",
            user(state.e_electrostatic, Quantity::Energy)?[0],
        )?;
        dict.set_item("cavitation", user(state.e_cavitation, Quantity::Energy)?[0])?;
        dict.set_item("ionic", user(state.e_ionic, Quantity::Energy)?[0])?;
        dict.set_item("diffuse_ionic_charge", state.diffuse_ionic_charge)?;
        dict.set_item("surface_area", user(state.surface_area, Quantity::Area)?[0])?;
        dict.set_item(
            "bulk_potential_plateau",
            user(state.bulk_potential_plateau, Quantity::Energy)?[0],
        )?;
        dict.set_item("gpe_iterations", state.gpe_iterations)?;
        dict.set_item("residual", state.residual)?;
        dict.set_item("energy_unit", if atomic_units { "Ha" } else { "eV" })?;
        dict.set_item(
            "txt",
            with_solved!(&self.inner, (R, c, r) => r.solvation_txt(c)),
        )?;
        Ok(Some(dict))
    }
    #[getter]
    fn electric_field_info<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let Some(ef) = with_solved!(&self.inner, (R, c, r) => r.electric_field.as_ref()) else {
            return Ok(py.None());
        };
        let dict = PyDict::new(py);
        dict.set_item("dipole", ef.dipole.to_vec())?;
        dict.set_item("e_ext", ef.e_ext)?;
        dict.set_item("e_dipole", ef.e_dipole)?;
        dict.set_item("center_frac", ef.center_frac.to_vec())?;
        Ok(dict.into_any().unbind())
    }
    /// A crystal has no dipole moment (`MeanField.dipole_moment` is a molecule's): raises
    /// `NotImplementedError` naming `get_polarization`.
    #[pyo3(signature=(*, atomic_units=false))]
    fn dipole_moment(&self, atomic_units: bool) -> PyResult<()> {
        let _ = atomic_units;
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "a crystal has no dipole moment: its polarization is get_polarization (the Berry phase \
             of the occupied bands)",
        ))
    }
    /// A crystal has no sampled molecular field (density, natural orbital, kinetic energy density,
    /// ELF): raises `NotImplementedError` naming the missing volumetric field. The options are the
    /// molecular reference's `observables` and are not read.
    #[pyo3(signature=(**options))]
    fn observables(&self, options: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<()> {
        let _ = options;
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "the volumetric field of a crystal (density, natural orbital, kinetic energy density, \
             ELF) is not built: fields are sampled for a molecule",
        ))
    }
    /// Evaluates the linear-response Hubbard U parameters for this converged crystal.
    /// Returns a native `HubbardResponse` view scaled by `energy_scale`.
    #[pyo3(signature=(*, alphas=None, self_consistent=false, damping=0.5, max_iterations=10, tolerance_ha=None, kernel="spin-summed", spread_tolerance_ha=None, energy_scale=1.0, unit="Ha"))]
    #[allow(clippy::too_many_arguments)]
    fn hubbard_response(
        &self,
        py: Python<'_>,
        alphas: Option<Vec<f64>>,
        self_consistent: bool,
        damping: f64,
        max_iterations: usize,
        tolerance_ha: Option<f64>,
        kernel: &str,
        spread_tolerance_ha: Option<f64>,
        energy_scale: f64,
        unit: &str,
    ) -> PyResult<super::hubbard::PyHubbardResponse> {
        let alphas = alphas.unwrap_or_else(|| vec![0.001837466, 0.003674932]); // ~0.05, 0.1 eV in Ha
        if self_consistent {
            use mandacaru_models::hubbard::Form;
            use mandacaru_periodic::{response_scf::converge_hubbard_u, response_scf::Options};
            let kern = super::hubbard::parse_kernel(kernel)?;
            let form = with_solved!(&self.inner, (R, c, r) => c.hubbard.as_ref())
                .map_or(Form::Dudarev, |h| h.form);
            let mut opts = Options {
                max_iterations,
                damping,
                kernel: kern,
                form,
                alphas,
                ..Options::default()
            };
            if let Some(t) = tolerance_ha {
                opts.tolerance = t;
            }
            if let Some(st) = spread_tolerance_ha {
                opts.spread_tolerance = st;
            }
            let out = py
                .detach(crate::cancel::pooled(self.inner.context(), || {
                    with_solved!(&self.inner, (R, c, r) => {
                        converge_hubbard_u(&**c, &**r, &opts).map(|out| out.response)
                    })
                }))
                .map_err(error)?;
            return Ok(super::hubbard::PyHubbardResponse::from_periodic(
                out,
                energy_scale,
                unit.to_string(),
            ));
        }
        let res = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::hubbard_response(&**c, &**r, &alphas)
                })
            }))
            .map_err(error)?;
        Ok(super::hubbard::PyHubbardResponse::from_periodic(
            res,
            energy_scale,
            unit.to_string(),
        ))
    }
    /// Maximally localized Wannier functions of the converged crystal, as `request_json` asks
    /// (`size`, `trials`, `n_functions`, `windows` in Hartree, `bands`). The mesh frames, the
    /// PAW geometry and the localization are native; a crystal loaded from a snapshot rebuilds its
    /// setup when needed.
    #[pyo3(signature=(request_json, *, max_iterations=2000, tolerance=1e-10, step=0.5))]
    fn wannier(
        &self,
        py: Python<'_>,
        request_json: &str,
        max_iterations: usize,
        tolerance: f64,
        step: f64,
    ) -> PyResult<super::wannier::PyWannierResult> {
        let setup = self.resolve_setup(py)?;
        let options = mandacaru_periodic::wannier::Options {
            max_iterations,
            tolerance,
            step,
            ..Default::default()
        };
        // A float32 crystal is localized, screened and downfolded in float32, any other in
        // float64 (the arrays handed to Python are widened exactly).
        let inner = py
            .detach(crate::cancel::pooled(
                self.inner.context(),
                || -> mandacaru_math::Result<super::wannier::Held> {
                    Ok(match &self.inner {
                        Solved::Float32(crystal, state) => super::wannier::Held::Narrow(Arc::new(
                            mandacaru_periodic::wannier::setup::Wannier::build(
                                crystal.clone(),
                                state.clone(),
                                setup,
                                request_json,
                                &options,
                            )?,
                        )),
                        Solved::Float64(crystal, state) => super::wannier::Held::Wide(Arc::new(
                            mandacaru_periodic::wannier::setup::Wannier::build(
                                crystal.clone(),
                                state.clone(),
                                setup,
                                request_json,
                                &options,
                            )?,
                        )),
                    })
                },
            ))
            .map_err(error)?;
        Ok(super::wannier::PyWannierResult { inner })
    }
    /// The analytic force `-dF/dtau` per atom, Hartree/Bohr, shape `(n_atoms, 3)`, of the
    /// converged crystal, rebuilt in Rust from the crystal's own setup description. Raises
    /// `NotImplementedError` naming the cause for everything the engine does not differentiate.
    fn forces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match (self.response().map_err(error)?, &self.inner) {
            (Forces::Float64(e), Solved::Float64(c, r)) => {
                let forces = py
                    .detach(crate::cancel::pooled(self.inner.context(), || {
                        e.forces_in(c, r)
                    }))
                    .map_err(error)?;
                force_array(py, forces)
            }
            (Forces::Float32(e), Solved::Float32(c, r)) => {
                let forces = py
                    .detach(crate::cancel::pooled(self.inner.context(), || {
                        e.forces_in(c, r)
                    }))
                    .map_err(error)?;
                force_array(py, forces)
            }
            _ => unreachable!("the engine of a result is of its precision"),
        }
    }
    /// The analytic stress at the pins of the crystal, Hartree/Bohr^3: `sigma = (g + g^T) / (2 Omega)`
    /// with `g_ab = dF/d eps_ab` (`gradient`, Hartree, symmetrized and averaged over the point group
    /// of the mesh) and the cell `volume` (Bohr^3). The 3x3 arrays are row-major `[a][b]`; the
    /// Voigt order and units are the Python caller's.
    fn stress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match (self.response().map_err(error)?, &self.inner) {
            (Forces::Float64(e), Solved::Float64(c, r)) => {
                let stress = py
                    .detach(crate::cancel::pooled(self.inner.context(), || {
                        e.stress_in(c, r)
                    }))
                    .map_err(error)?;
                stress_dict(py, stress)
            }
            (Forces::Float32(e), Solved::Float32(c, r)) => {
                let stress = py
                    .detach(crate::cancel::pooled(self.inner.context(), || {
                        e.stress_in(c, r)
                    }))
                    .map_err(error)?;
                stress_dict(py, stress)
            }
            _ => unreachable!("the engine of a result is of its precision"),
        }
    }
    /// Berry phases and Wilson loops of the strings along `G_direction` of the mesh `size`
    /// (`periodic::berry::strings`); `bands` is `None` (an insulator's occupied bands) or a
    /// half-open `(lo, hi)`. Radians, fractional centers, Bohr.
    #[pyo3(signature=(direction, size, *, bands=None))]
    fn berry_phase<'py>(
        &self,
        py: Python<'py>,
        direction: usize,
        size: [usize; 3],
        bands: Option<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        super::berry::berry_phase(self, py, direction, size, bands)
    }
    /// The Berry curvature and Chern number of the plane normal to `G_normal`
    /// (`periodic::berry::curvature`) on the in-plane entries of the mesh `size` (the entry along
    /// the normal is not used), at the fractional `offset` along the normal. Radians, Bohr^2.
    #[pyo3(signature=(normal, size, *, offset=0.0, bands=None))]
    fn berry_curvature<'py>(
        &self,
        py: Python<'py>,
        normal: usize,
        size: [usize; 3],
        offset: f64,
        bands: Option<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        super::berry::berry_curvature(self, py, normal, size, offset, bands)
    }
    /// The Wannier-center flow of the plane normal to `G_normal` at the fractional `offset`, with
    /// strings along `G_direction` (or the default cyclic in-plane axis when `None`) of the mesh
    /// `size` (`periodic::berry::flow`).
    #[pyo3(signature=(normal, direction, size, *, offset=0.0, bands=None))]
    fn wannier_flow<'py>(
        &self,
        py: Python<'py>,
        normal: usize,
        direction: Option<usize>,
        size: [usize; 3],
        offset: f64,
        bands: Option<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        super::berry::wannier_flow(self, py, normal, direction, size, offset, bands)
    }
    /// The Z2 indices `(nu_0; nu_1 nu_2 nu_3)` of the occupied bands, from the Wannier-center flows
    /// of the six time-reversal-invariant planes (`method="flow"`, `periodic::berry::flow`) or the
    /// Fu-Kane parity product (`method="parity"`, `periodic::berry::parity`).
    #[pyo3(signature=(size, *, method="flow"))]
    fn z2_invariant<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 3],
        method: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        super::berry::z2_invariant(self, py, size, method)
    }
    /// The Berry-phase polarization of an insulator from the string mesh `size`
    /// (`periodic::berry::polarization`), e/Bohr^2.
    fn polarization<'py>(&self, py: Python<'py>, size: [usize; 3]) -> PyResult<Bound<'py, PyDict>> {
        super::berry::polarization(self, py, size)
    }
    /// The Chern numbers of the three plane families of the mesh `size` and the Hall
    /// conductivity of an insulator (`periodic::berry::hall`), e^2/(hbar Bohr).
    fn anomalous_hall<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 3],
    ) -> PyResult<Bound<'py, PyDict>> {
        super::berry::anomalous_hall(self, py, size)
    }
    /// Born effective charges (`periodic::berry::perturbation::born_effective_charges`), e.
    #[pyo3(signature=(size, displacement=0.01, richardson=false, impose_rule=false, atomic_units=false))]
    fn born_charges<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 3],
        displacement: f64,
        richardson: bool,
        impose_rule: bool,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        super::berry::born_charges(
            self,
            py,
            size,
            displacement,
            richardson,
            impose_rule,
            atomic_units,
        )
    }
    /// Clamped- or relaxed-ion proper piezoelectric tensor (`periodic::berry::perturbation::piezoelectric_tensor`), e/Bohr^2.
    #[pyo3(signature=(size, strain=0.005, displacement=0.01, richardson=false, impose_rule=false, relaxed_ions=false, atomic_units=false, dispersion_xc=None))]
    #[allow(clippy::too_many_arguments)]
    fn piezoelectric<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 3],
        strain: f64,
        displacement: f64,
        richardson: bool,
        impose_rule: bool,
        relaxed_ions: bool,
        atomic_units: bool,
        dispersion_xc: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        super::berry::piezoelectric(
            self,
            py,
            size,
            strain,
            displacement,
            richardson,
            impose_rule,
            relaxed_ions,
            atomic_units,
            dispersion_xc,
        )
    }
    #[getter]
    fn spin_orbit_energy(&self) -> Option<f64> {
        with_solved!(&self.inner, (R, c, r) => r.spin_orbit_energy.map(|e| e.report()))
    }
    #[getter]
    fn hubbard_energy(&self) -> Option<f64> {
        with_solved!(&self.inner, (R, c, r) => r.hubbard_energy.map(|e| e.report()))
    }
    /// What of the PAW spheres' one-center Hartree and exchange-correlation stays at the datasets'
    /// linearization in this crystal, and why; `None` when both are exact.
    #[getter]
    fn sphere_linearization(&self) -> Option<String> {
        with_solved!(&self.inner, (R, c, r) => r.sphere_linearization.clone())
    }
    #[getter]
    fn n_iterations(&self) -> usize {
        self.history().len()
    }
    #[getter]
    fn exxdiv_treatment(&self) -> &'static str {
        self.options().exxdiv_treatment.as_str()
    }
    fn projectability<'py>(
        &self,
        py: Python<'py>,
        trials: PyReadonlyArray2<'py, C64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let targets = trials.shape()[1];
        with_solved!(&self.inner, (R, c, r) => {
            if trials.shape()[0] != c.bands() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "trials need shape (n_basis,n_targets)",
                ));
            }
            let (values, _input) = copy(&c.context, &trials)?;
            let out = py
                .detach(crate::cancel::pooled(self.inner.context(), || mandacaru_periodic::analysis::projectability(&**c, &**r, &values, targets)))
                .map_err(error)?;
            let result = PyDict::new(py);
            result.set_item(
                "weights",
                array(
                    py,
                    &[c.spins, c.points.len(), c.bands()],
                    out.weights.as_slice().to_vec(),
                )?,
            )?;
            result.set_item(
                "hamiltonians",
                array(
                    py,
                    &[c.spins, c.points.len(), targets, targets],
                    out.hamiltonians.as_slice().to_vec(),
                )?,
            )?;
            Ok(result)
        })
    }
    #[getter]
    fn converged(&self) -> bool {
        with_solved!(&self.inner, (R, c, r) => r.converged)
    }
    /// Raises unless the crystal's k points serve a readout that follows one spin channel
    /// (`what`; `None` is a spin-summed readout, which every crystal serves): not when its
    /// operations exchange the channels (`Crystal::require_spin_summed`).
    #[pyo3(signature=(what=None))]
    fn require_spin_summed(&self, what: Option<&str>) -> PyResult<()> {
        what.map_or(
            Ok(()),
            |what| with_solved!(&self.inner, (R, c, r) => c.require_spin_summed(what)),
        )
        .map_err(error)
    }
    #[pyo3(signature=(*,include_matrices=true))]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        include_matrices: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_solved!(&self.inner, (R, c, r) => {
        let (c, r) = (&**c, &**r);
        let nk = c.points.len();
        let m = c.bands();
        let s = c.spins;
        let n = c.grid.index.points();
        let out = PyDict::new(py);
        for (name, value) in [
            ("energy", r.energy.report()),
            ("free_energy", r.free_energy.report()),
            ("extrapolated_energy", r.extrapolated_energy.report()),
            ("fermi_level", r.fermi.report()),
            ("magnetic_moment", r.magnetization.report()),
        ] {
            out.set_item(name, value)?;
        }
        out.set_item("functional", &c.functional)?;
        out.set_item("n_spins", s)?;
        out.set_item("spinor", c.spinor)?;
        out.set_item("time_reversal", c.time_reversal)?;
        out.set_item("spin_orbit_energy", r.spin_orbit_energy.map(|e| e.report()))?;
        if c.hubbard.is_some() && r.hubbard.is_some() {
            if let Some(view) = super::hubbard::view(py, c, r)? {
                out.set_item("hubbard_energy", r.hubbard_energy.map(|e| e.report()))?;
                out.set_item("hubbard", view)?;
            }
        }
        out.set_item("converged", r.converged)?;
        out.set_item("n_iterations", r.history.len())?;
        out.set_item("precision", c.precision.name())?;
        out.set_item("exxdiv_treatment", r.options.exxdiv_treatment.as_str())?;
        if let Some(tau) = &r.kinetic_density {
            out.set_item(
                "kinetic_density",
                array(py, &[c.field_channels(), n], reported(tau.as_slice()))?,
            )?;
            out.set_item(
                "kinetic_residuals",
                r.history
                    .iter()
                    .map(|it| it.kinetic_residual)
                    .collect::<Vec<_>>(),
            )?;
        }
        if c.screened_exchange().map_err(error)?.is_some() {
            out.set_item(
                "exchange_residuals",
                r.history
                    .iter()
                    .filter_map(|it| it.exchange_residual)
                    .collect::<Vec<_>>(),
            )?;
        }
        out.set_item("smearing", (r.options.smearing.name(), r.options.width))?;
        out.set_item(
            "eigenvalues",
            array(
                py,
                &[s, nk, m],
                r.eigenvalues.iter().flatten().map(|x| x.report()).collect(),
            )?,
        )?;
        out.set_item(
            "occupations",
            array(
                py,
                &[s, nk, m],
                r.occupations.iter().flatten().map(|x| x.report()).collect(),
            )?,
        )?;
        if include_matrices {
            let coefficients = r
                .coefficients
                .iter()
                .map(|v| v.matrix(&c.context).map(|v| matrix_values(&v)))
                .collect::<mandacaru_math::Result<Vec<_>>>()
                .map_err(error)?;
            out.set_item(
                "coefficients",
                array(
                    py,
                    &[s, nk, m, m],
                    coefficients.into_iter().flatten().collect(),
                )?,
            )?;
            let matrices = r
                .matrices
                .iter()
                .map(|v| v.matrix(&c.context).map(|v| matrix_values(&v)))
                .collect::<mandacaru_math::Result<Vec<_>>>()
                .map_err(error)?;
            out.set_item(
                "density_matrices",
                array(py, &[s, nk, m, m], matrices.into_iter().flatten().collect())?,
            )?;
        }
        out.set_item(
            "density",
            array(py, &[c.field_channels(), n], reported(r.density.as_slice()))?,
        )?;
        out.set_item(
            "moments",
            array(
                py,
                &[c.channels],
                r.moments
                    .as_slice()
                    .iter()
                    .map(|z| C64::new(z.re.report(), z.im.report()))
                    .collect(),
            )?,
        )?;
        out.set_item(
            "kpoints",
            array(py, &[nk, 3], c.points.iter().flat_map(|p| p.k).collect())?,
        )?;
        out.set_item(
            "fractional_kpoints",
            array(
                py,
                &[nk, 3],
                c.points.iter().flat_map(|p| p.fractional).collect(),
            )?,
        )?;
        out.set_item(
            "weights",
            c.points.iter().map(|p| p.weight.report()).collect::<Vec<_>>(),
        )?;
        let terms = PyDict::new(py);
        for (name, value) in ["band_fixed", "electrostatic", "xc", "constant", "entropy"]
            .iter()
            .zip(r.terms)
        {
            terms.set_item(*name, value.report())?;
        }
        if let Some(energy) = r.hubbard_energy {
            terms.set_item("hubbard", energy.report())?;
        }
        out.set_item("terms", terms)?;
        out.set_item(
            "history",
            r.history
                .iter()
                .map(|i| {
                    (
                        i.iteration,
                        i.free_energy,
                        i.delta,
                        i.residual,
                        i.moment_residual,
                        i.magnetization,
                    )
                })
                .collect::<Vec<_>>(),
        )?;
        Ok(out)
        })
    }
    #[pyo3(signature=(energies_ha,*,width_ha,projected=false))]
    fn dos<'py>(
        &self,
        py: Python<'py>,
        energies_ha: PyReadonlyArray1<'py, f64>,
        width_ha: f64,
        projected: bool,
    ) -> PyResult<Array<'py, f64>> {
        with_solved!(&self.inner, (R, c, r) => {
            let (energies, _memory) = copy(&c.context, &energies_ha)?;
            let out = py
                .detach(crate::cancel::pooled(self.inner.context(), || {
                    mandacaru_periodic::analysis::density_of_states(
                        &**c,
                        &**r,
                        &energies,
                        width_ha,
                        projected,
                    )
                }))
                .map_err(error)?;
            array(
                py,
                &[energies.len(), if projected { c.bands() } else { 1 }],
                out.as_slice().to_vec(),
            )
        })
    }
    /// Extra density-independent k-point matrices supplied by the setup adapter.
    fn bands<'py>(
        &self,
        py: Python<'py>,
        data_json: &str,
        arrays: &Bound<'_, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        with_solved!(&self.inner, (R, c, r) => {
        let (c, r) = (&**c, &**r);
        let mut arrays = input_arrays(&c.context, arrays, data_json, Some(c.precision), false)?;
        let _parse = c
            .context
            .reserve(product(&[data_json.len(), 32]).map_err(error)?)
            .map_err(error)?;
        let owned = data_json.to_owned();
        let (eps, projections) = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                let v: serde_json::Value = serde_json::from_str(&owned)
                    .map_err(|e| mandacaru_math::Error::Invalid(e.to_string()))?;
                let raw = v.as_array().filter(|a| !a.is_empty()).ok_or_else(|| {
                    mandacaru_math::Error::Invalid("bands need a nonempty k-point list".into())
                })?;
                let points = raw
                    .iter()
                    .map(|v| {
                        mandacaru_periodic::input::kpoint_arrays(
                            &c.context,
                            v,
                            c.m,
                            c.p,
                            c.grid.index.points(),
                            &mut arrays,
                            c.precision,
                        )
                    })
                    .collect::<mandacaru_math::Result<Vec<KPoint>>>()?;
                let points: Vec<KPoint<R>> = points.into_iter().map(KPoint::in_scalar::<R>).collect();
                if !arrays.0.is_empty() {
                    return Err(mandacaru_math::Error::Invalid(
                        "unreferenced band input arrays".into(),
                    ));
                }
                let bands = mandacaru_periodic::analysis::bands_of_points(c, r, &points)?;
                Ok::<_, mandacaru_math::Error>((bands.eigenvalues, bands.projections))
            }))
            .map_err(error)?;
        let nk = eps.len() / (c.spins * c.bands());
        let out = PyDict::new(py);
        out.set_item("eigenvalues", array(py, &[c.spins, nk, c.bands()], eps)?)?;
        out.set_item(
            "projections",
            array(py, &[c.spins, nk, c.bands(), c.bands()], projections)?,
        )?;
        Ok(out)
        })
    }

    /// Native off-mesh band structure computed directly from the crystal's setup recipe.
    #[pyo3(signature=(fractional_k))]
    fn bands_at<'py>(
        &self,
        py: Python<'py>,
        fractional_k: Vec<[f64; 3]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let setup = self.resolve_setup(py)?;
        with_solved!(&self.inner, (R, c, r) => {
            let bands = py
                .detach(crate::cancel::pooled(self.inner.context(), || mandacaru_periodic::analysis::bands_at(&**c, &setup, &**r, &fractional_k)))
                .map_err(error)?;
            let nk = fractional_k.len();
            let out = PyDict::new(py);
            out.set_item(
                "eigenvalues",
                array(py, &[c.spins, nk, c.bands()], bands.eigenvalues)?,
            )?;
            out.set_item(
                "projections",
                array(py, &[c.spins, nk, c.bands(), c.bands()], bands.projections)?,
            )?;
            Ok(out)
        })
    }

    /// Projected band structure (fatbands) with real-orbital Löwdin weights and SOC spin textures.
    #[pyo3(signature=(fractional_k))]
    fn fatbands_at<'py>(
        &self,
        py: Python<'py>,
        fractional_k: Vec<[f64; 3]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let setup = self.resolve_setup(py)?;
        let data = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::fatbands::fatbands_at(&**c, &setup, &**r, &fractional_k)
                })
            }))
            .map_err(error)?;
        let n_orb = data.orbitals.len();
        let out = PyDict::new(py);
        out.set_item("spins", data.spins)?;
        out.set_item("spinor", data.spinor)?;
        out.set_item("n_k", data.n_k)?;
        out.set_item("n_bands", data.n_bands)?;
        out.set_item(
            "eigenvalues",
            array(py, &[data.spins, data.n_k, data.n_bands], data.eigenvalues)?,
        )?;
        out.set_item(
            "weights",
            array(
                py,
                &[data.spins, data.n_k, data.n_bands, n_orb],
                data.weights,
            )?,
        )?;
        if data.spinor {
            out.set_item(
                "spin_texture",
                array(py, &[data.n_k, data.n_bands, 3], data.spin_texture)?,
            )?;
        } else {
            out.set_item("spin_texture", py.None())?;
        }
        let orb_atoms: Vec<usize> = data.orbitals.iter().map(|o| o.atom).collect();
        let orb_species: Vec<String> = data.orbitals.iter().map(|o| o.species.clone()).collect();
        let orb_ls: Vec<usize> = data.orbitals.iter().map(|o| o.l).collect();
        let orb_labels: Vec<String> = data.orbitals.iter().map(|o| o.label.clone()).collect();
        out.set_item("orbital_atoms", orb_atoms)?;
        out.set_item("orbital_species", orb_species)?;
        out.set_item("orbital_ls", orb_ls)?;
        out.set_item("orbital_labels", orb_labels)?;
        Ok(out)
    }

    /// Band unfolding of a supercell calculation onto a primitive-cell fractional k-path.
    #[pyo3(signature=(fractional_k, *, supercell_matrix=None, primitive_cell_bohr=None, tol=1e-4))]
    fn unfold_bands<'py>(
        &self,
        py: Python<'py>,
        fractional_k: Vec<[f64; 3]>,
        supercell_matrix: Option<[[i64; 3]; 3]>,
        primitive_cell_bohr: Option<[[f64; 3]; 3]>,
        tol: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_periodic::{bloch_mesh::Sampler, unfolding};
        let setup = self.resolve_setup(py)?;
        let m_mat = match (supercell_matrix, primitive_cell_bohr) {
            (Some(m), _) => m,
            (None, Some(pc_rows)) => {
                let pc_cols = nalgebra::Matrix3::new(
                    pc_rows[0][0],
                    pc_rows[1][0],
                    pc_rows[2][0],
                    pc_rows[0][1],
                    pc_rows[1][1],
                    pc_rows[2][1],
                    pc_rows[0][2],
                    pc_rows[1][2],
                    pc_rows[2][2],
                );
                unfolding::infer_supercell_matrix(&pc_cols, &setup.lattice, tol).map_err(error)?
            }
            (None, None) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "provide either supercell_matrix or primitive_cell_bohr",
                ))
            }
        };
        let unfolded = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    let sampler = Sampler::new(&**c, &**r, &setup)?;
                    unfolding::unfold_bands(&sampler, &fractional_k, &m_mat)
                })
            }))
            .map_err(error)?;

        let out = PyDict::new(py);
        out.set_item(
            "supercell_matrix",
            array(
                py,
                &[3, 3],
                unfolded
                    .matrix
                    .iter()
                    .flatten()
                    .map(|&v| v as f64)
                    .collect::<Vec<_>>(),
            )?,
        )?;
        out.set_item("multiplicity", unfolded.multiplicity)?;
        out.set_item("spins", unfolded.spins)?;
        out.set_item("n_k_pc", unfolded.n_k_pc)?;
        out.set_item("n_unique_k_sc", unfolded.n_unique_k_sc)?;
        out.set_item("n_bands", unfolded.n_bands)?;
        out.set_item(
            "unique_k_sc",
            array(
                py,
                &[unfolded.n_unique_k_sc, 3],
                unfolded.unique_k_sc.iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item(
            "path_unique_indices",
            unfolded
                .path_map
                .iter()
                .map(|(u, _)| *u)
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            "eigenvalues",
            array(
                py,
                &[unfolded.spins, unfolded.n_k_pc, unfolded.n_bands],
                unfolded.eigenvalues,
            )?,
        )?;
        out.set_item(
            "weights",
            array(
                py,
                &[unfolded.spins, unfolded.n_k_pc, unfolded.n_bands],
                unfolded.weights,
            )?,
        )?;
        Ok(out)
    }

    /// Evaluates the unfolded spectral function A(k, E) from unfolded eigenvalues and weights.
    #[staticmethod]
    #[pyo3(signature=(eigenvalues, weights, spins, n_k_pc, n_bands, energies_ha, eta_ha, *, broadening="gaussian", projection_weights=None))]
    #[allow(clippy::too_many_arguments)]
    fn spectral_function_from_unfolded<'py>(
        py: Python<'py>,
        eigenvalues: Vec<f64>,
        weights: Vec<f64>,
        spins: usize,
        n_k_pc: usize,
        n_bands: usize,
        energies_ha: Vec<f64>,
        eta_ha: f64,
        broadening: &str,
        projection_weights: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_periodic::unfolding::{spectral_function, BroadeningKind, UnfoldedBands};
        let kind = BroadeningKind::parse(broadening).map_err(error)?;
        let ub = UnfoldedBands {
            matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            multiplicity: 1,
            spins,
            n_k_pc,
            n_unique_k_sc: n_k_pc,
            n_bands,
            unique_k_sc: Vec::new(),
            path_map: Vec::new(),
            eigenvalues,
            weights,
        };
        let sf = spectral_function(
            &ub,
            &energies_ha,
            eta_ha,
            kind,
            projection_weights.as_deref(),
        )
        .map_err(error)?;
        let n_e = sf.energies.len();
        let out = PyDict::new(py);
        out.set_item("energies", array(py, &[n_e], sf.energies)?)?;
        out.set_item("values", array(py, &[spins, n_k_pc, n_e], sf.values)?)?;
        out.set_item("sum_rule", array(py, &[spins, n_k_pc], sf.sum_rule)?)?;
        Ok(out)
    }

    /// Interpolates coarse-grid unfolded spectral function A(k, E) onto a target primitive path.
    #[staticmethod]
    #[pyo3(signature=(coarse_k_pc, coarse_values, coarse_sum_rule, energies_ha, spins, target_k_pc, sigma_k))]
    #[allow(clippy::too_many_arguments)]
    fn interpolate_unfolded_spectral<'py>(
        py: Python<'py>,
        coarse_k_pc: Vec<[f64; 3]>,
        coarse_values: Vec<f64>,
        coarse_sum_rule: Vec<f64>,
        energies_ha: Vec<f64>,
        spins: usize,
        target_k_pc: Vec<[f64; 3]>,
        sigma_k: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_periodic::unfolding::{
            interpolate_spectral_function, UnfoldedSpectralFunction,
        };
        let coarse_sf = UnfoldedSpectralFunction {
            energies: energies_ha,
            values: coarse_values,
            sum_rule: coarse_sum_rule,
        };
        let interp =
            interpolate_spectral_function(&coarse_k_pc, &coarse_sf, spins, &target_k_pc, sigma_k)
                .map_err(error)?;
        let n_t = target_k_pc.len();
        let n_e = interp.energies.len();
        let out = PyDict::new(py);
        out.set_item("energies", array(py, &[n_e], interp.energies)?)?;
        out.set_item("values", array(py, &[spins, n_t, n_e], interp.values)?)?;
        out.set_item("sum_rule", array(py, &[spins, n_t], interp.sum_rule)?)?;
        Ok(out)
    }

    /// The linear-tetrahedron density of states on the Gamma-centered `size` mesh (eV and states
    /// per eV per cell, spin summed). The crystal is diagonalized at every point of the mesh, or,
    /// with `irreducible`, at one point of each star of the operations its setup kept, and the
    /// bands are unfolded (`periodic::unfold`; a crystal that cannot be reduced raises by name).
    /// `axis` (eV) or, without it, `npoints` over the bands widened by `margin_ev`.
    #[pyo3(signature=(size, *, gamma=true, axis=None, npoints=2001, margin_ev=0.5, projected=false, irreducible=false))]
    #[allow(clippy::too_many_arguments)]
    fn tetrahedron_dos<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 3],
        gamma: bool,
        axis: Option<PyReadonlyArray1<'py, f64>>,
        npoints: usize,
        margin_ev: f64,
        projected: bool,
        irreducible: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_periodic::unfold::{tetrahedron_dos, Axis, Reduction};
        let setup = self.resolve_setup(py)?;
        let given = match &axis {
            Some(values) => Some(copy(self.inner.context(), values)?),
            None => None,
        };
        let dos = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                let reduction = {
                    let _clock = c.context.stage("dos reduction");
                    if irreducible {
                        Reduction::of(&**c, size, gamma)?
                    } else {
                        Reduction::whole(&c.context, size, gamma)?
                    }
                };
                let axis = match &given {
                    Some((energies, _)) => Axis::Given(energies),
                    None => Axis::Spanning { npoints, margin_ev },
                };
                tetrahedron_dos(&**c, &setup, &**r, &reduction, axis, projected)
                })
            }))
            .map_err(error)?;
        let out = PyDict::new(py);
        let points = dos.axis.len();
        out.set_item("axis", array(py, &[points], dos.axis)?)?;
        out.set_item("dos", array(py, &[points], dos.dos)?)?;
        out.set_item("integrated", array(py, &[points], dos.integrated)?)?;
        if let Some(values) = dos.projected {
            out.set_item("projected", array(py, &[points, dos.groups.len()], values)?)?;
            out.set_item("groups", dos.groups)?;
        }
        out.set_item("representatives", dos.representatives)?;
        out.set_item("points", dos.points)?;
        out.set_item("operations", dos.operations)?;
        Ok(out)
    }

    /// Double-group irreducible representation classification of converged Bloch bands at mesh
    /// index `k_index`.
    #[pyo3(signature=(k_index=0, *, spin=0, degeneracy_tol=1e-5))]
    fn band_irreps<'py>(
        &self,
        py: Python<'py>,
        k_index: usize,
        spin: usize,
        degeneracy_tol: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let classified = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::irreps::classify_crystal_kpoint(
                        &**c,
                        &**r,
                        spin,
                        k_index,
                        degeneracy_tol,
                    )
                })
            }))
            .map_err(error)?;
        crystal_band_irreps_to_py(py, &classified)
    }

    /// Double-group irreducible representation classification at arbitrary `fractional_k` using
    /// the native periodic setup.
    #[pyo3(signature=(fractional_k, *, spin=0, degeneracy_tol=1e-5))]
    fn band_irreps_at<'py>(
        &self,
        py: Python<'py>,
        fractional_k: [f64; 3],
        spin: usize,
        degeneracy_tol: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let setup = self.resolve_setup(py)?;
        let classified = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::irreps::classify_crystal_at(
                        &**c,
                        &setup,
                        &**r,
                        spin,
                        fractional_k,
                        degeneracy_tol,
                    )
                    .map(|(classified, _, _)| classified)
                })
            }))
            .map_err(error)?;
        crystal_band_irreps_to_py(py, &classified)
    }

    /// Double-group Cartesian electric-dipole selection rules (`x`, `y`, `z`, combined) for
    /// occupied -> virtual transitions at mesh `k_index`.
    #[pyo3(signature=(k_index=0, *, spin=0, degeneracy_tol=1e-5))]
    fn dipole_selection<'py>(
        &self,
        py: Python<'py>,
        k_index: usize,
        spin: usize,
        degeneracy_tol: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sel = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::irreps::crystal_dipole_selection(
                        &**c,
                        &**r,
                        spin,
                        k_index,
                        degeneracy_tol,
                    )
                })
            }))
            .map_err(error)?;
        dipole_selection_to_py(py, &sel)
    }

    /// Double-group Cartesian electric-dipole selection rules at arbitrary `fractional_k` using
    /// the native periodic setup.
    #[pyo3(signature=(fractional_k, *, spin=0, degeneracy_tol=1e-5))]
    fn dipole_selection_at<'py>(
        &self,
        py: Python<'py>,
        fractional_k: [f64; 3],
        spin: usize,
        degeneracy_tol: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let setup = self.resolve_setup(py)?;
        let sel = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::irreps::crystal_dipole_selection_at(
                        &**c,
                        &setup,
                        &**r,
                        spin,
                        fractional_k,
                        degeneracy_tol,
                    )
                })
            }))
            .map_err(error)?;
        dipole_selection_to_py(py, &sel)
    }

    /// Double-group irrep classification and step-by-step band connectivity along a path of
    /// `fractional_k` coordinates using the native periodic setup.
    #[pyo3(signature=(fractional_k, *, spin=0, degeneracy_tol=1e-5))]
    fn band_path_irreps<'py>(
        &self,
        py: Python<'py>,
        fractional_k: Vec<[f64; 3]>,
        spin: usize,
        degeneracy_tol: f64,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let setup = self.resolve_setup(py)?;
        let steps = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::irreps::classify_kpath(
                        &**c,
                        &setup,
                        &**r,
                        spin,
                        &fractional_k,
                        degeneracy_tol,
                    )
                })
            }))
            .map_err(error)?;
        let mut out = Vec::with_capacity(steps.len());
        for step in steps {
            let d = crystal_band_irreps_to_py(py, &step.classification)?;
            d.set_item("energies", step.energies)?;
            d.set_item("links_from_prev", step.links_from_prev)?;
            out.push(d);
        }
        Ok(out)
    }

    fn resolve_atom_setup(
        &self,
        py: Python<'_>,
        numbers: Option<Vec<i64>>,
        positions: Option<Vec<[f64; 3]>>,
        valence_charges: Option<Vec<f64>>,
        caller: &str,
    ) -> PyResult<(Vec<u8>, Option<Vec<[f64; 3]>>, Option<Vec<f64>>)> {
        let resolved_setup =
            if numbers.is_none() || valence_charges.is_none() || positions.is_none() {
                self.resolve_setup(py).ok()
            } else {
                None
            };
        let numbers_u8: Vec<u8> = match numbers {
            Some(nums) => nums
                .into_iter()
                .map(|z| {
                    u8::try_from(z).map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err("atomic number out of range")
                    })
                })
                .collect::<PyResult<_>>()?,
            None => {
                let setup = resolved_setup.as_ref().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "{caller} require atomic numbers without a native setup"
                    ))
                })?;
                setup
                    .atoms_species
                    .iter()
                    .map(|&sp| {
                        u8::try_from(setup.datasets[sp].atomic_number).map_err(|_| {
                            pyo3::exceptions::PyValueError::new_err("atomic number out of range")
                        })
                    })
                    .collect::<PyResult<_>>()?
            }
        };
        let valence_charges = valence_charges.or_else(|| {
            resolved_setup.as_ref().map(|setup| {
                setup
                    .atoms_species
                    .iter()
                    .map(|&sp| setup.datasets[sp].valence_charge)
                    .collect()
            })
        });
        let positions =
            positions.or_else(|| resolved_setup.as_ref().map(|setup| setup.centers.clone()));
        Ok((numbers_u8, positions, valence_charges))
    }

    #[pyo3(signature=(method="bader", *, numbers=None, positions=None, valence_charges=None, interpolate=true))]
    fn partial_charges<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        numbers: Option<Vec<i64>>,
        positions: Option<Vec<[f64; 3]>>,
        valence_charges: Option<Vec<f64>>,
        interpolate: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (numbers_u8, positions, valence_charges) = self.resolve_atom_setup(
            py,
            numbers,
            positions,
            valence_charges,
            "periodic partial charges",
        )?;
        let out = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::analysis::partial_charges(
                        &**c,
                        &**r,
                        method,
                        &numbers_u8,
                        positions.as_deref(),
                        valence_charges.as_deref(),
                        interpolate,
                    )
                })
            }))
            .map_err(error)?;
        crate::arrays::partial_charges_dict(py, out)
    }
    #[pyo3(signature=(*, numbers=None, positions=None, valence_charges=None))]
    pub(crate) fn hirshfeld_volume_ratios<'py>(
        &self,
        py: Python<'py>,
        numbers: Option<Vec<i64>>,
        positions: Option<Vec<[f64; 3]>>,
        valence_charges: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let (numbers_u8, positions, valence_charges) = self.resolve_atom_setup(
            py,
            numbers,
            positions,
            valence_charges,
            "periodic hirshfeld volume ratios",
        )?;
        let out = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::analysis::hirshfeld_volume_ratios(
                        &**c,
                        &**r,
                        &numbers_u8,
                        positions.as_deref(),
                        valence_charges.as_deref(),
                    )
                })
            }))
            .map_err(error)?;
        Ok(numpy::PyArray1::from_vec(py, out))
    }
    #[pyo3(signature=(*,numbers=None,positions=None,valence_charges=None))]
    fn magnetic_moments<'py>(
        &self,
        py: Python<'py>,
        numbers: Option<Vec<i64>>,
        positions: Option<Vec<[f64; 3]>>,
        valence_charges: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let (numbers_u8, positions, valence_charges) = self.resolve_atom_setup(
            py,
            numbers,
            positions,
            valence_charges,
            "periodic magnetic moments",
        )?;
        let out = py
            .detach(crate::cancel::pooled(self.inner.context(), || {
                with_solved!(&self.inner, (R, c, r) => {
                    mandacaru_periodic::analysis::magnetic_moments(
                        &**c,
                        &**r,
                        &numbers_u8,
                        positions.as_deref(),
                        valence_charges.as_deref(),
                    )
                })
            }))
            .map_err(error)?;
        Ok(numpy::PyArray1::from_vec(py, out))
    }
}

impl PyPeriodicResult {
    pub(crate) fn mbd_nl_aim_parameters_rust(
        &self,
        py: Python<'_>,
        n_freq: usize,
    ) -> PyResult<mandacaru_models::mbd::AimParameters> {
        let (numbers_u8, positions, valence_charges) =
            self.resolve_atom_setup(py, None, None, None, "periodic MBD-NL polarizabilities")?;
        py.detach(crate::cancel::pooled(self.inner.context(), || {
            with_solved!(&self.inner, (R, c, r) => {
                mandacaru_periodic::analysis::mbd_nl_aim_parameters(
                    &**c,
                    &**r,
                    &numbers_u8,
                    positions.as_deref(),
                    valence_charges.as_deref(),
                    n_freq,
                )
            })
        }))
        .map_err(error)
    }
}

/// Sum fatband weights over the selected boolean orbital mask along the last axis.
#[pyfunction]
pub(crate) fn project_fatbands<'py>(
    py: Python<'py>,
    weights: numpy::PyReadonlyArrayDyn<'py, f64>,
    mask: Vec<bool>,
) -> PyResult<crate::arrays::Array<'py, f64>> {
    let shape = weights.shape();
    if shape.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "fatband weights array must have at least one dimension",
        ));
    }
    let n_orb = *shape.last().unwrap();
    let out_shape = &shape[..shape.len() - 1];
    let flat: Vec<f64> = weights.as_array().iter().copied().collect();
    let summed =
        mandacaru_periodic::fatbands::project_fatbands(&flat, n_orb, &mask).map_err(error)?;
    array(py, out_shape, summed)
}
