//! Linear-response excitations of a converged molecular reference: the request is copied in,
//! Python is detached for the solve, and owned arrays come back. No numerics here;
//! `mandacaru_molecular::excitations` computes every value (atomic units).
use super::{array, error, molecular::PyMeanField, Array, PySpatialGrid};
use mandacaru_math::{units, Context, C64};
use mandacaru_models::realtime::Kernel;
use mandacaru_models::{spectrum::line_spectrum as broaden, spectrum::LineShape};
use mandacaru_molecular::{
    excitations, excitations::Approximation, excitations::Excitations, excitations::ExcitedState,
    excitations::Followed, excitations::Picked, excitations::Request, excitations::Spin,
    excitations::Track, MeanField, MolecularIntegrals,
};
use nalgebra::DMatrix;
use numpy::PyReadonlyArray1;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::sync::{Arc, Mutex};

fn rows<'py, T: numpy::Element + nalgebra::Scalar>(
    py: Python<'py>,
    m: &DMatrix<T>,
) -> PyResult<Array<'py, T>> {
    array(
        py,
        &[m.nrows(), m.ncols()],
        (0..m.nrows())
            .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)].clone()))
            .collect(),
    )
}
/// A spinor reference has one channel (of spinors): `channel` must be 0.
fn set_geometry_items(
    out: &Bound<'_, PyDict>,
    geometry: &mandacaru_math::Geometry,
    charges: Option<&[f64]>,
) -> PyResult<()> {
    out.set_item(
        "numbers",
        geometry
            .numbers()
            .iter()
            .map(|&z| usize::from(z))
            .collect::<Vec<_>>(),
    )?;
    out.set_item("positions", geometry.positions().to_vec())?;
    out.set_item(
        "charges",
        charges.map_or_else(
            || {
                geometry
                    .numbers()
                    .iter()
                    .map(|&z| f64::from(z))
                    .collect::<Vec<_>>()
            },
            |c| c.to_vec(),
        ),
    )?;
    Ok(())
}

fn one_spinor_channel(channel: usize) -> PyResult<()> {
    if channel != 0 {
        return Err(PyValueError::new_err(
            "a spinor reference has one channel of spinors: channel must be 0",
        ));
    }
    Ok(())
}
fn stack<'py, T: numpy::Element + nalgebra::Scalar>(
    py: Python<'py>,
    ms: &[&DMatrix<T>],
) -> PyResult<Array<'py, T>> {
    let (r, c) = ms.first().map_or((0, 0), |m| m.shape());
    array(
        py,
        &[ms.len(), r, c],
        ms.iter()
            .flat_map(|m| (0..r).flat_map(move |i| (0..c).map(move |j| m[(i, j)].clone())))
            .collect(),
    )
}

/// The solved roots of one request, kept for the methods that read their amplitudes, with the
/// integrals their transition densities are sampled on.
#[pyclass(name = "MolecularExcitations", module = "mandacaru._native", frozen)]
pub struct PyExcitations {
    inner: Excitations,
    integrals: Arc<MolecularIntegrals>,
}

#[pymethods]
impl PyExcitations {
    /// Every value of the roots, atomic units: `energies_ha`, `wavelengths_nm`,
    /// `oscillator_strengths`, `transition_dipoles_bohr` `(n, 3)`, `plus` and `minus`
    /// `(n, occupied, virtual)`, `transitions` (per root, `(occupied, virtual, weight)` with
    /// orbital indices of the reference), `nto_weights`, `one_center_hartree_ha` and
    /// `one_center_xc_ha` (or `None`),
    /// `orbital_energies_ha`, `occupied`, `virtual` (per spin channel: one for a closed shell,
    /// alpha and beta otherwise), `spin_squared` and `reference_spin_squared` (unrestricted
    /// references; else `None`), the request and the solver's counters. `plus` and `minus` are a
    /// list over the channels of `(n, occupied, virtual)` arrays, and each transition is
    /// `(channel, occupied, virtual, weight)`. A spinor reference has one channel of spinors and
    /// complex moments and amplitudes (`Excitations::spinor`). `irreps` is the irrep of each root
    /// in an Abelian subgroup of the point group (`"mixed"` for a root in more than one; `None`
    /// when the orbitals have no irreps) and `irrep_blocking` the line that says which subgroup,
    /// how many transitions each irrep holds, and whether the operator was applied by irrep (with
    /// the measured leakage of the packed operator) or why not (`ExcitationSymmetry::summary`).
    /// `work` counts what the solve did: `pair_products` (the orbital-pair multiply-adds),
    /// `grid_lanes` built, `grid_passes`, `poisson_solves` and `xc_evaluations` (all zero for a
    /// spinor reference; the grid counts are zero for Hartree-Fock).
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let e = &self.inner;
        let n = e.energies.len();
        let out = PyDict::new(py);
        out.set_item("approximation", e.approximation.name())?;
        out.set_item("spin", e.spin.name())?;
        out.set_item("kernel", e.coupling.name())?;
        out.set_item("functional", e.functional.clone())?;
        out.set_item("energies_ha", array(py, &[n], e.energies.clone())?)?;
        let wavelengths = e
            .energies
            .iter()
            .map(|&w| units::wavelength_nm(w))
            .collect::<mandacaru_math::Result<Vec<f64>>>()
            .map_err(error)?;
        out.set_item("wavelengths_nm", array(py, &[n], wavelengths)?)?;
        out.set_item(
            "oscillator_strengths",
            array(py, &[n], e.oscillator_strengths.clone())?,
        )?;
        let moments = |real: &[[f64; 3]], complex: Option<&Vec<[C64; 3]>>| match complex {
            Some(c) => {
                array(py, &[n, 3], c.iter().flatten().copied().collect()).map(|a| a.into_any())
            }
            None => {
                array(py, &[n, 3], real.iter().flatten().copied().collect()).map(|a| a.into_any())
            }
        };
        let spinor = e.spinor.as_ref();
        out.set_item(
            "transition_dipoles_bohr",
            moments(&e.transition_dipoles, spinor.map(|s| &s.transition_dipoles))?,
        )?;
        out.set_item(
            "velocity_oscillator_strengths",
            array(py, &[n], e.velocity_oscillator_strengths.clone())?,
        )?;
        out.set_item(
            "transition_velocities_bohr_inverse",
            moments(
                &e.transition_velocities,
                spinor.map(|s| &s.transition_velocities),
            )?,
        )?;
        let channels = e.channels.len();
        let per_channel = |all: &[Vec<DMatrix<f64>>]| -> PyResult<Vec<Array<'py, f64>>> {
            (0..channels)
                .map(|c| stack(py, &all.iter().map(|root| &root[c]).collect::<Vec<_>>()))
                .collect()
        };
        if let Some(s) = spinor {
            out.set_item("plus", vec![stack(py, &s.plus.iter().collect::<Vec<_>>())?])?;
            out.set_item(
                "minus",
                vec![stack(py, &s.minus.iter().collect::<Vec<_>>())?],
            )?;
        } else {
            out.set_item("plus", per_channel(&e.plus)?)?;
            out.set_item("minus", per_channel(&e.minus)?)?;
        }
        let transitions: Vec<Vec<(usize, usize, usize, f64)>> = e
            .transitions
            .iter()
            .map(|root| {
                root.iter()
                    .map(|t| (t.channel, t.occupied, t.virtual_orbital, t.weight))
                    .collect()
            })
            .collect();
        out.set_item("transitions", transitions)?;
        out.set_item("nto_weights", e.nto_weights.clone())?;
        out.set_item("one_center_hartree_ha", e.one_center_hartree.clone())?;
        out.set_item("one_center_xc_ha", e.one_center_xc.clone())?;
        out.set_item(
            "occupied",
            e.channels.iter().map(|c| c.occupied).collect::<Vec<_>>(),
        )?;
        out.set_item(
            "virtual",
            e.channels
                .iter()
                .map(|c| c.virtual_orbitals)
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            "orbital_energies_ha",
            e.channels
                .iter()
                .map(|c| c.orbital_energies.clone())
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            "spin_squared",
            e.spin_squared
                .as_ref()
                .map(|s| array(py, &[s.len()], s.clone()))
                .transpose()?,
        )?;
        out.set_item("reference_spin_squared", e.reference_spin_squared)?;
        out.set_item(
            "irreps",
            e.symmetry.labeled().then(|| e.symmetry.labels.clone()),
        )?;
        out.set_item("irrep_blocking", e.symmetry.summary())?;
        out.set_item("requested", e.requested)?;
        out.set_item("added", e.added)?;
        out.set_item("degenerate_tolerance_ha", excitations::DEGENERATE_ROOTS)?;
        out.set_item("residuals", e.residuals.clone())?;
        out.set_item("iterations", e.iterations)?;
        out.set_item("applications", e.applications)?;
        let work = PyDict::new(py);
        work.set_item("pair_products", e.products)?;
        work.set_item("grid_lanes", e.work.lanes)?;
        work.set_item("grid_passes", e.work.passes)?;
        work.set_item("poisson_solves", e.work.poisson)?;
        work.set_item("xc_evaluations", e.work.xc)?;
        out.set_item("work", work)?;
        Ok(out)
    }
    /// `(weights, occupied, empty)`: the natural transition orbitals of `root` in spin channel
    /// `channel` (0 for a closed shell; 0 alpha, 1 beta), columns in the nonorthogonal atomic
    /// basis, descending weight. On a spinor reference (one channel) the hole and particle
    /// spinors are complex `2m`-row columns, spin-up block first
    /// (`Excitations::spinor_natural_transition_orbitals`).
    #[pyo3(signature=(root, channel=0))]
    fn natural_transition_orbitals<'py>(
        &self,
        py: Python<'py>,
        root: usize,
        channel: usize,
    ) -> PyResult<(Vec<f64>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        if self.inner.spinor.is_some() {
            one_spinor_channel(channel)?;
            let (weights, holes, particles) = self
                .inner
                .spinor_natural_transition_orbitals(root)
                .map_err(error)?;
            return Ok((
                weights,
                rows(py, &holes)?.into_any(),
                rows(py, &particles)?.into_any(),
            ));
        }
        let (weights, occupied, empty) = self
            .inner
            .natural_transition_orbitals(root, channel)
            .map_err(error)?;
        Ok((
            weights,
            rows(py, &occupied)?.into_any(),
            rows(py, &empty)?.into_any(),
        ))
    }
    /// The symmetrized transition density matrix of `root` in spin channel `channel` in the
    /// nonorthogonal atomic basis. On a spinor reference it is the complex `2m x 2m` matrix
    /// `<0| psi+_s' psi_s |n>` over the basis, spin-up block first (`Spinors::transition_density_matrix`).
    #[pyo3(signature=(root, channel=0))]
    fn transition_density<'py>(
        &self,
        py: Python<'py>,
        root: usize,
        channel: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(spinors) = &self.inner.spinor {
            one_spinor_channel(channel)?;
            let p = spinors.transition_density_matrix(root).map_err(error)?;
            return Ok(rows(py, &p)?.into_any());
        }
        Ok(rows(
            py,
            &self
                .inner
                .transition_density(root, channel)
                .map_err(error)?,
        )?
        .into_any())
    }
    /// The transition density of `root` sampled on `grid` (the integration grid by default;
    /// `Excitations::transition_field`): `channel=None` the charge transition density (a
    /// closed-shell triplet raises), a channel index its spatial factor. A dict with `data`
    /// (the grid's shape, e/Bohr^3), `integral`, `norm`, `moment_bohr` (the field's dipole),
    /// `augmentation_charge` and `augmentation_dipole_bohr` (the PAW one-center part it leaves
    /// out), `grid`, `numbers`, `positions` and `charges`. On a spinor reference the density is
    /// complex: `channel` is its Pauli component (`None` or 0 the charge, 1 to 3 the
    /// magnetization along x, y, z) and `component` its `"real"` or `"imag"` part
    /// (`Excitations::spinor_transition_field`); a real reference takes `"real"` only.
    #[pyo3(signature=(root, channel=None, grid=None, component="real"))]
    fn transition_field<'py>(
        &self,
        py: Python<'py>,
        root: usize,
        channel: Option<usize>,
        grid: Option<&PySpatialGrid>,
        component: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let integrals = &self.integrals;
        let grid = grid.map_or(&integrals.grid, |grid| &grid.inner);
        let imaginary = match component {
            "real" => false,
            "imag" => true,
            _ => {
                return Err(PyValueError::new_err(
                    "component must be \"real\" or \"imag\"",
                ))
            }
        };
        let field = if self.inner.spinor.is_some() {
            let [real, imag] = py
                .detach(|| {
                    self.inner
                        .spinor_transition_field(integrals, root, channel.unwrap_or(0), grid)
                })
                .map_err(error)?;
            if imaginary {
                imag
            } else {
                real
            }
        } else {
            if imaginary {
                return Err(PyValueError::new_err(
                    "the transition density of a real reference is real: component=\"real\"",
                ));
            }
            py.detach(|| self.inner.transition_field(integrals, root, channel, grid))
                .map_err(error)?
        };
        let out = PyDict::new(py);
        out.set_item(
            "data",
            array(py, &grid.index.shape(), field.values.as_slice().to_vec())?,
        )?;
        out.set_item("integral", field.integral)?;
        out.set_item("norm", field.norm)?;
        out.set_item("moment_bohr", field.moment.to_vec())?;
        out.set_item("augmentation_charge", field.augmentation_charge)?;
        out.set_item(
            "augmentation_dipole_bohr",
            field.augmentation_dipole.to_vec(),
        )?;
        out.set_item(
            "grid",
            PySpatialGrid {
                inner: grid.clone(),
            },
        )?;
        set_geometry_items(
            &out,
            &integrals.geometry,
            integrals.corrections.as_ref().map(|c| c.charges.as_slice()),
        )?;
        Ok(out)
    }
    #[pyo3(signature=(root, index=0, kind="occupied", channel=0, grid=None, component="auto", spin_component=None))]
    #[allow(clippy::too_many_arguments)]
    fn natural_transition_orbital_field<'py>(
        &self,
        py: Python<'py>,
        root: usize,
        index: usize,
        kind: &str,
        channel: usize,
        grid: Option<&PySpatialGrid>,
        component: &str,
        spin_component: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let integrals = &self.integrals;
        let grid = grid.map_or(&integrals.grid, |g| &g.inner);
        let (weight, field) = py
            .detach(|| {
                self.inner.natural_transition_orbital_field(
                    integrals,
                    root,
                    index,
                    kind,
                    channel,
                    grid,
                    component,
                    spin_component,
                )
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item(
            "data",
            array(py, &grid.index.shape(), field.values.as_slice().to_vec())?,
        )?;
        out.set_item("weight", weight)?;
        out.set_item("integral", field.integral)?;
        out.set_item("norm", field.norm)?;
        out.set_item("component", field.component)?;
        out.set_item(
            "grid",
            PySpatialGrid {
                inner: grid.clone(),
            },
        )?;
        set_geometry_items(
            &out,
            &integrals.geometry,
            integrals.corrections.as_ref().map(|c| c.charges.as_slice()),
        )?;
        Ok(out)
    }
}

/// The lowest `num_states` excitations of a converged closed-shell molecular reference
/// (`molecular::excitations::excitations`), completed to whole multiplets.
#[pyfunction]
#[pyo3(signature=(mean_field, *, num_states, approximation="tda", spin=None, kernel="adiabatic", tolerance=1e-5, max_iterations=200))]
#[allow(clippy::too_many_arguments)]
pub fn molecular_excitations(
    py: Python<'_>,
    mean_field: &PyMeanField,
    num_states: usize,
    approximation: &str,
    spin: Option<&str>,
    kernel: &str,
    tolerance: f64,
    max_iterations: usize,
) -> PyResult<PyExcitations> {
    let request = Request {
        num_states,
        approximation: Approximation::parse(approximation).map_err(error)?,
        spin: spin.map(Spin::parse).transpose().map_err(error)?,
        coupling: Kernel::parse(kernel).map_err(error)?,
        tolerance,
        max_iterations,
        ..Request::new(num_states)
    };
    let (integrals, reference) = (mean_field.integrals.clone(), mean_field.inner.clone());
    let inner = py
        .detach(|| excitations::excitations(&integrals, &reference, &request))
        .map_err(error)?;
    Ok(PyExcitations { inner, integrals })
}

/// The calculator's `excited_state=` request (`Mandacaru(method="dft", "rhf" or "uhf",
/// excited_state={...})`, a spinor Kohn-Sham reference included),
/// parsed here, and the state it followed at the previous geometry of a scan.
#[pyclass(name = "ExcitedStateTarget", module = "mandacaru._native", frozen)]
pub struct PyExcitedStateTarget {
    request: Request,
    root: usize,
    track: Track,
    previous: Mutex<Option<Followed>>,
}

/// One excited state of a Kohn-Sham or Hartree-Fock reference, how its root was picked, and its gradient once
/// asked for (an energy alone needs only the excitation solve).
pub struct Excited {
    picked: Picked,
    approximation: Approximation,
    track: Track,
    /// The root the previous geometry followed (`Track::Overlap`), if any.
    from: Option<usize>,
    gradient: Mutex<Option<Arc<ExcitedState>>>,
}

impl PyExcitedStateTarget {
    /// The excited state of `reference` this request picks: the requested root at the first
    /// geometry and with `track="index"`, the root of largest transition-density overlap with
    /// the previous geometry's with `track="overlap"`. It becomes the state followed next.
    pub(crate) fn solve(
        &self,
        integrals: &MolecularIntegrals,
        reference: &MeanField,
    ) -> mandacaru_math::Result<Excited> {
        let mut previous = self.previous.lock().unwrap_or_else(|p| p.into_inner());
        let followed = previous.as_ref().filter(|_| self.track == Track::Overlap);
        let picked = excitations::pick(integrals, reference, &self.request, self.root, followed)?;
        let from = followed.map(|f| f.root);
        *previous = Some(picked.followed.clone());
        Ok(Excited {
            picked,
            approximation: self.request.approximation,
            track: self.track,
            from,
            gradient: Mutex::new(None),
        })
    }
}

/// The SCF keywords of the calculator's `excited_state=` option: none for `None`, else
/// `excited_state` with the parsed request: `root` (0-based among the roots of `spin`, default
/// 0), `spin` (`"singlet"` or `"triplet"`; unset, a closed shell's singlets and a spin-polarized
/// reference's spin-conserving roots), `approximation` (`"tda"` or `"casida"`) and `track`
/// (`"index"` or `"overlap"`, how a scan picks the root at each new geometry).
#[pyfunction]
#[pyo3(signature=(value))]
pub fn excited_state_options<'py>(
    py: Python<'py>,
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let Some(value) = value else {
        return Ok(out);
    };
    let given = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(
            "excited_state must be a dict with the keys 'root', 'spin', 'approximation' and 'track', or None",
        )
    })?;
    for key in given.keys() {
        let key: String = key.extract()?;
        if !["root", "spin", "approximation", "track"].contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown excited_state key {key:?}; expected 'root', 'spin', 'approximation' or 'track'"
            )));
        }
    }
    let text = |key: &str, default: &str| -> PyResult<String> {
        given
            .get_item(key)?
            .map_or(Ok(default.into()), |v| v.extract())
    };
    let root: usize = match given.get_item("root")? {
        Some(v) if !v.is_instance_of::<pyo3::types::PyBool>() => v.extract().ok(),
        Some(_) => None,
        None => Some(0),
    }
    .ok_or_else(|| {
        PyValueError::new_err("excited_state root must be an integer of at least 0 (0-based)")
    })?;
    let request = Request {
        num_states: root + 1,
        approximation: Approximation::parse(&text("approximation", "tda")?).map_err(error)?,
        // Unset is a closed shell's singlet and an unrestricted reference's spin-conserving roots.
        spin: given
            .get_item("spin")?
            .map(|v| v.extract::<String>())
            .transpose()?
            .map(|name| Spin::parse(&name))
            .transpose()
            .map_err(error)?,
        coupling: Kernel::Adiabatic,
        tolerance: 1e-9,
        max_iterations: 400,
        ..Request::new(root + 1)
    };
    let target = PyExcitedStateTarget {
        request,
        root,
        track: Track::parse(&text("track", "index")?).map_err(error)?,
        previous: Mutex::new(None),
    };
    out.set_item("excited_state", Bound::new(py, target)?)?;
    Ok(out)
}

fn energy_text(value: f64) -> String {
    format!("{value:.10} Ha ({:.6} eV)", value * units::HARTREE_TO_EV)
}

/// The excited state's lines of a molecular snapshot: `excitation` (Hartree), the
/// `free_energy` of the excited state and the `excited_state` facts of `[SCF SUMMARY]`.
pub(crate) fn snapshot_excited(out: &Bound<'_, PyDict>, excited: &Excited) -> PyResult<()> {
    let state = &excited.picked;
    out.set_item("excitation", state.excitation)?;
    out.set_item("free_energy", state.energy)?;
    let facts = PyDict::new(out.py());
    let picked = match (state.overlap, excited.from) {
        (Some(overlap), Some(from)) => {
            format!("followed by transition-density overlap {overlap:.6} from root {from} at the previous geometry")
        }
        _ if excited.track == Track::Overlap => {
            "picked by index at the first geometry (track=\"overlap\" follows it from the next)"
                .to_string()
        }
        _ => "picked by index (track=\"index\")".to_string(),
    };
    facts.set_item(
        "excited_state",
        format!(
            "root {} of the {} roots ({}, adiabatic kernel), {picked}",
            state.root,
            state.spin.name(),
            excited.approximation.name()
        ),
    )?;
    facts.set_item("excitation_energy", energy_text(state.excitation))?;
    facts.set_item(
        "ground_state_energy",
        format!(
            "{}; the energy above is it plus the excitation",
            energy_text(state.energy - state.excitation)
        ),
    )?;
    facts.set_item("nearest_root_separation", energy_text(state.separation))?;
    facts.set_item("root_residual", format!("{:.1e}", state.root_residual))?;
    out.set_item("excited_state", facts)?;
    Ok(())
}

/// The analytic gradient of the excited state (`MeanField.gradient()` of an `excited_state=`
/// reference, computed on the first call): `gradient` (atoms x 3, Hartree per Bohr) and the
/// details the forces block logs.
pub(crate) fn excited_gradient<'py>(
    py: Python<'py>,
    excited: &Excited,
    integrals: &MolecularIntegrals,
    reference: &MeanField,
) -> PyResult<Bound<'py, PyDict>> {
    let state = py
        .detach(|| -> mandacaru_math::Result<Arc<ExcitedState>> {
            let mut held = excited.gradient.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(state) = held.as_ref() {
                return Ok(state.clone());
            }
            let state = Arc::new(excited.picked.gradient(integrals, reference)?);
            *held = Some(state.clone());
            Ok(state)
        })
        .map_err(error)?;
    let gradient = state.gradient.total.as_slice().to_vec();
    let out = PyDict::new(py);
    out.set_item("gradient", array(py, &[gradient.len() / 3, 3], gradient)?)?;
    out.set_item(
        "scheme",
        format!(
            "analytic excited-state Lagrangian (relaxed Z-vector) gradient of root {} ({}, {})",
            state.root,
            state.spin.name(),
            excited.approximation.name()
        ),
    )?;
    out.set_item("excitation_ha", state.excitation)?;
    out.set_item("z_vector_residual", state.z_residual)?;
    out.set_item("z_vector_iterations", state.z_iterations)?;
    out.set_item("nearest_root_separation_ha", state.separation)?;
    Ok(out)
}

/// `sum_n s_n g(x - x_n)` on `axis`, unit-area Gaussian or Lorentzian lines of `width`
/// (`models::spectrum::line_spectrum`); units are the caller's.
#[pyfunction]
#[pyo3(signature=(context, positions, strengths, axis, *, width, shape="gaussian"))]
pub fn line_spectrum<'py>(
    py: Python<'py>,
    context: &super::PyContext,
    positions: PyReadonlyArray1<'py, f64>,
    strengths: PyReadonlyArray1<'py, f64>,
    axis: PyReadonlyArray1<'py, f64>,
    width: f64,
    shape: &str,
) -> PyResult<Array<'py, f64>> {
    let shape = LineShape::parse(shape).map_err(error)?;
    let (positions, strengths, axis) = (
        positions.as_slice()?.to_vec(),
        strengths.as_slice()?.to_vec(),
        axis.as_slice()?.to_vec(),
    );
    let ctx: Context = context.inner.clone();
    let values = py
        .detach(|| broaden(&ctx, &positions, &strengths, &axis, width, shape))
        .map_err(error)?;
    let n = values.as_slice().len();
    array(py, &[n], values.as_slice().to_vec())
}
