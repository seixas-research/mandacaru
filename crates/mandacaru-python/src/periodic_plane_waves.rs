//! Bindings of the plane-wave PAW ground state of a crystal (`mandacaru_periodic::plane_waves`).
//! The request is the one of a crystal setup (`Context.periodic_problem_from_request`), built
//! without an orbital basis; the arrays that come back are owned. No numerics here.
use super::plane_wave_levels::{Level, PyPlaneWaveLevels};
use super::{array, error, PyContext};
use mandacaru_math::storage::Precision;
use mandacaru_periodic::plane_waves::{self, PlaneWaveResult, Request};
use mandacaru_periodic::real::PeriodicReal;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// The result of a solve as a dictionary: the arrays are owned and in the precision of the solve
/// (float32 arrays for a float32 solve); the scalars are Python floats, which are 64 bits.
fn result_dict<'py, R: Level>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    result: &PlaneWaveResult<R>,
    setup: &mandacaru_periodic::setup::PeriodicSetup,
    options: &mandacaru_periodic::Options,
    cutoff: f64,
    atomic_units: bool,
    per_spin_refusal: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("energy_hartree", result.energy.into())?;
    out.set_item("free_energy_hartree", result.free_energy.into())?;
    out.set_item(
        "extrapolated_energy_hartree",
        result.extrapolated_energy.into(),
    )?;
    out.set_item("fermi_hartree", result.fermi.into())?;
    out.set_item("converged", result.converged)?;
    out.set_item("magnetic_moment", result.magnetization.into())?;
    out.set_item("spins", result.spins)?;
    out.set_item("spinor", setup.spinor)?;
    out.set_item("iterations", result.iterations)?;
    out.set_item("plane_waves", result.plane_waves.clone())?;
    out.set_item("worst_residual", result.worst_residual.into())?;
    // The levels and occupations as `(spins, k-points, bands)`: the rows are spin-major.
    let bands = result.eigenvalues.first().map_or(0, Vec::len);
    let table = |rows: &[Vec<R>]| {
        array(
            py,
            &[result.spins, rows.len() / result.spins.max(1), bands],
            rows.concat(),
        )
    };
    out.set_item("eigenvalues_hartree", table(&result.eigenvalues)?)?;
    out.set_item("occupations", table(&result.occupations)?)?;
    out.set_item(
        "levels",
        PyPlaneWaveLevels::new(
            result,
            &setup.weights,
            &setup.kpoints_frac,
            per_spin_refusal,
        ),
    )?;
    out.set_item("terms_hartree", array(py, &[4], result.terms.to_vec())?)?;
    out.set_item("hubbard_energy_hartree", result.hubbard_energy.into())?;
    out.set_item("sphere_linearization", result.sphere_linearization.clone())?;
    let history = result
        .history
        .iter()
        .flat_map(|&(energy, residual)| [energy, residual])
        .collect::<Vec<R>>();
    out.set_item("history", array(py, &[result.history.len(), 2], history)?)?;
    // Standardized `scf_iterations` rows and resolved `scf_setup` dict matching NAO/PAW-NAO.
    let unit = if atomic_units { "Ha" } else { "eV" };
    let scf_rows = pyo3::types::PyList::empty(py);
    let mut prev_e: Option<f64> = None;
    for (idx, &(energy_r, residual_r)) in result.history.iter().enumerate() {
        let e_ha: f64 = energy_r.into();
        let res: f64 = residual_r.into();
        let de_ha = prev_e.map(|p| e_ha - p);
        prev_e = Some(e_ha);
        let item = PyDict::new(py);
        item.set_item("iter", idx + 1)?;
        item.set_item(
            "energy",
            mandacaru_engine::run_log::from_hartree(e_ha, unit).map_err(error)?,
        )?;
        item.set_item(
            "dE",
            de_ha
                .map(|d| mandacaru_engine::run_log::from_hartree(d, unit))
                .transpose()
                .map_err(error)?,
        )?;
        item.set_item("residual", res)?;
        scf_rows.append(item)?;
    }
    out.set_item("scf_iterations", scf_rows)?;
    let scf_setup = PyDict::new(py);
    scf_setup.set_item("functional", &setup.functional)?;
    scf_setup.set_item("scf_eigensolver", options.eigensolver.name())?;
    scf_setup.set_item("scf_mixer", options.algorithm.name())?;
    scf_setup.set_item("scf_mixing", format!("{:.3}", options.mixing))?;
    if let Some(sb) = options.spin_mixing {
        scf_setup.set_item("scf_spin_mixing", format!("{sb:.3}"))?;
    }
    scf_setup.set_item("scf_history", options.history)?;
    scf_setup.set_item("kpoints", result.plane_waves.len())?;
    scf_setup.set_item("spin_polarized", result.spins == 2)?;
    scf_setup.set_item(
        "compute_device",
        match ctx.device() {
            Some(dev) => format!("GPU ({}, {})", dev.name(), dev.backend()),
            None => ctx.device_report(),
        },
    )?;
    out.set_item("scf_setup", scf_setup)?;
    out.set_item(
        "weights",
        array(
            py,
            &[setup.weights.len()],
            setup.weights.iter().map(|&w| R::constant(w)).collect(),
        )?,
    )?;
    out.set_item("grid_shape", setup.grid.index.shape().to_vec())?;
    // The step vectors of the grid (rows, Bohr): the lattice vector of each axis over its points.
    let shape = setup.grid.index.shape();
    let step = (0..3)
        .flat_map(|axis| {
            (0..3).map(move |component| {
                R::constant(setup.lattice[(component, axis)] / shape[axis] as f64)
            })
        })
        .collect::<Vec<R>>();
    out.set_item("grid_step_bohr", array(py, &[3, 3], step)?)?;
    if let Some(stress) = &result.stress {
        out.set_item("stress_hartree_bohr3", array(py, &[3, 3], stress.concat())?)?;
        out.set_item(
            "stress_cutoff_ev",
            plane_waves::STRESS_CUTOFF * mandacaru_math::units::HARTREE_TO_EV,
        )?;
        out.set_item("stress_below_cutoff", cutoff < plane_waves::STRESS_CUTOFF)?;
    }
    if let Some(forces) = &result.forces {
        out.set_item(
            "forces_hartree_bohr",
            array(py, &[forces.len(), 3], forces.concat())?,
        )?;
    }
    let fractional = setup
        .kpoints_frac
        .iter()
        .flatten()
        .map(|&x| R::constant(x))
        .collect();
    out.set_item(
        "kpoints_fractional",
        array(py, &[setup.kpoints_frac.len(), 3], fractional)?,
    )?;
    Ok(out)
}

/// The plane-wave ground state of the crystal of `request_json` (a crystal setup request: the
/// symmetry is off and the mesh whole), up to the kinetic energy `cutoff_hartree`; `bands` is
/// the number of levels per k-point (`None`: the occupied ones and a margin). The precision of the
/// solve is the request's.
#[pyfunction]
#[pyo3(signature = (context, request_json, dataset_paths, cutoff_hartree, *, bands = None, fit_grid = false, max_iterations = 60, tolerance = 1e-7, density_tolerance = 1e-5, smearing = "fermi-dirac", width_ha = 0.003674932217565499, mixing = 0.25, history = 7, algorithm = "diis", spin_mixing = None, switch_tolerance = 1e-2, forces = false, stress = false, eigensolver = "davidson", path_kpoints = None, density = false, orbital = None, save_state = None, load_state = None, isolated = false, exxdiv_treatment = "none", atomic_units = true))]
#[allow(clippy::too_many_arguments)]
fn plane_wave_ground_state<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    request_json: &str,
    dataset_paths: Vec<String>,
    cutoff_hartree: f64,
    bands: Option<usize>,
    fit_grid: bool,
    max_iterations: usize,
    tolerance: f64,
    density_tolerance: f64,
    smearing: &str,
    width_ha: f64,
    mixing: f64,
    history: usize,
    algorithm: &str,
    spin_mixing: Option<f64>,
    switch_tolerance: f64,
    forces: bool,
    stress: bool,
    eigensolver: &str,
    path_kpoints: Option<Vec<[f64; 3]>>,
    density: bool,
    orbital: Option<(usize, usize, usize)>,
    save_state: Option<String>,
    load_state: Option<String>,
    isolated: bool,
    exxdiv_treatment: &str,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let mut value: serde_json::Value =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    // The request's `lattice` holds the vectors as columns (Bohr).
    let lattice: Vec<f64> = value["lattice"]
        .as_array()
        .map(|a| a.iter().filter_map(serde_json::Value::as_f64).collect())
        .unwrap_or_default();
    if lattice.len() != 9 {
        return Err(PyValueError::new_err("the request has no 3 x 3 lattice"));
    }
    let cell = nalgebra::Matrix3::from_column_slice(&lattice);
    if fit_grid {
        // The grid of the request is replaced by the smallest that holds the products of the
        // waves of the cutoff.
        let shape = plane_waves::fitting_shape(&cell, cutoff_hartree).map_err(error)?;
        value["grid_shape"] = serde_json::json!(shape);
    }
    // The ion width and the filter cutoff follow the cutoff, not the grid: a finer grid asked for
    // refines the representation without changing the energy.
    let (sigma, filter_cutoff) =
        plane_waves::cutoff_widths(&cell, cutoff_hartree).map_err(error)?;
    for (key, width) in [("sigma", sigma), ("filter_cutoff", filter_cutoff)] {
        if value.get(key).is_none_or(serde_json::Value::is_null) {
            value[key] = serde_json::json!(width);
        }
    }
    let setup = super::context::medium_setup_from_request(ctx, &value, &dataset_paths)?;
    // A cluster in its cell: the Coulomb kernel of the whole calculation is truncated.
    let setup = if isolated {
        if path_kpoints.is_some() {
            return Err(PyValueError::new_err(
                "the bands of a cluster in a box along a path are not built",
            ));
        }
        setup.with_open_boundaries().map_err(error)?
    } else {
        setup
    };
    // The bands along a path are solved on a second setup of the same cell: the path's k-points,
    // whole and without symmetry.
    let path_setup = match &path_kpoints {
        None => None,
        Some(points) if points.is_empty() => {
            return Err(PyValueError::new_err("the band path has no k-point"))
        }
        Some(points) => {
            let mut along = value.clone();
            if let Some(map) = along.as_object_mut() {
                map.remove("mesh");
                map.insert("symmetry".into(), serde_json::json!(false));
                map.insert(
                    "kpoints".into(),
                    serde_json::Value::Array(
                        points
                            .iter()
                            .map(|k| {
                                serde_json::json!({"fractional": k, "weight": 1. / points.len() as f64})
                            })
                            .collect(),
                    ),
                );
            }
            Some(
                super::context::medium_setup_from_request(ctx, &along, &dataset_paths)?
                    .with_exchange_targets(),
            )
        }
    };
    let options = super::periodic::scf_options(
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
    let request = Request {
        cutoff: cutoff_hartree,
        bands,
        forces,
        stress,
    };
    let wanted = Wanted {
        path: path_setup.as_ref(),
        density,
        orbital,
        save: save_state.as_deref().map(std::path::Path::new),
        load: load_state.as_deref().map(std::path::Path::new),
    };
    match setup.precision {
        Precision::Float64 => {
            let found = crate::cancel::detach_cancellable(py, ctx, || {
                solve_wanted::<f64>(ctx, &setup, &request, &options, &wanted)
            })?;
            let out = result_dict(
                py,
                ctx,
                &found.result,
                &setup,
                &options,
                cutoff_hartree,
                atomic_units,
                found.per_spin_refusal.clone(),
            )?;
            set_extras(py, &out, found)?;
            Ok(out)
        }
        Precision::Float32 => {
            let found = crate::cancel::detach_cancellable(py, ctx, || {
                solve_wanted::<f32>(ctx, &setup, &request, &options, &wanted)
            })?;
            let out = result_dict(
                py,
                ctx,
                &found.result,
                &setup,
                &options,
                cutoff_hartree,
                atomic_units,
                found.per_spin_refusal.clone(),
            )?;
            set_extras(py, &out, found)?;
            Ok(out)
        }
    }
}

/// What a solve is asked for besides the ground state.
struct Wanted<'a> {
    /// The setup of a band path (the path's k-points, whole and without symmetry).
    path: Option<&'a mandacaru_periodic::setup::PeriodicSetup>,
    /// Whether the smooth density comes back on the grid.
    density: bool,
    /// The `(spin, k-point, band)` whose one-state density comes back on the grid.
    orbital: Option<(usize, usize, usize)>,
    /// The file the converged state is written to.
    save: Option<&'a std::path::Path>,
    /// The file the self-consistency starts from.
    load: Option<&'a std::path::Path>,
}

/// A solve with what was asked for besides it.
struct Found<R: PeriodicReal> {
    result: PlaneWaveResult<R>,
    bands: Option<plane_waves::PathBands<R>>,
    density: Option<plane_waves::Field<R>>,
    orbital: Option<plane_waves::Field<R>>,
    /// The valence electrons of the cell.
    electrons: f64,
    /// Why the levels of ONE spin channel are not served (the k points are representatives of
    /// stars reached by operations that exchange the channels); `None` when they are.
    per_spin_refusal: Option<String>,
}

/// The solve of `setup` (from a saved state when asked) and what `wanted` asks of the solved state.
fn solve_wanted<R: PeriodicReal>(
    ctx: &mandacaru_math::Context,
    setup: &mandacaru_periodic::setup::PeriodicSetup,
    request: &Request,
    options: &mandacaru_periodic::Options,
    wanted: &Wanted<'_>,
) -> mandacaru_math::Result<Found<R>>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let medium = setup.medium_in::<R>(ctx)?;
    let start = match wanted.load {
        Some(path) => Some(plane_waves::load_state(
            path, setup, &medium, request, options,
        )?),
        None => None,
    };
    let result = plane_waves::solve_from(setup, &medium, request, options, start)?;
    if let Some(path) = wanted.save {
        plane_waves::save_state(path, &medium, request, options, &result)?;
    }
    let bands = match wanted.path {
        None => None,
        Some(along) => {
            let along_medium = along.medium_in::<R>(ctx)?;
            let ground = plane_waves::Ground {
                setup,
                medium: &medium,
                result: &result,
                options,
            };
            Some(plane_waves::bands(along, &along_medium, &ground, request)?)
        }
    };
    let density = wanted
        .density
        .then(|| plane_waves::total_density(&medium, &result));
    let orbital = match wanted.orbital {
        Some((spin, kpoint, band)) => Some(plane_waves::orbital_density(
            setup, &medium, &result, request, spin, kpoint, band,
        )?),
        None => None,
    };
    Ok(Found {
        result,
        bands,
        density,
        orbital,
        electrons: medium.electrons.report(),
        per_spin_refusal: medium
            .require_spin_summed(
                "a per-spin readout of the levels (get_eigenvalues, get_occupation_numbers)",
            )
            .err()
            .map(|why| why.to_string()),
    })
}

/// The grid fields asked for, with their integrals: `density`, `density_integral`, `density_norm`,
/// `augmentation_charge` (the electrons the spheres hold: the valence electrons less the integral),
/// `orbital_density`, `orbital_integral`, `orbital_norm`, `orbital_augmentation`; and `electrons`.
fn set_fields<'py, R: PeriodicReal + Into<f64> + numpy::Element>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    found: &Found<R>,
) -> PyResult<()> {
    out.set_item("electrons", found.electrons)?;
    if let Some(field) = &found.density {
        out.set_item(
            "density",
            array(py, &[field.values.len()], field.values.clone())?,
        )?;
        let integral: f64 = field.integral.into();
        out.set_item("density_integral", integral)?;
        out.set_item("density_norm", field.norm.into())?;
        out.set_item("augmentation_charge", found.electrons - integral)?;
    }
    if let Some(field) = &found.orbital {
        out.set_item(
            "orbital_density",
            array(py, &[field.values.len()], field.values.clone())?,
        )?;
        let integral: f64 = field.integral.into();
        out.set_item("orbital_integral", integral)?;
        out.set_item("orbital_norm", field.norm.into())?;
        out.set_item("orbital_augmentation", 1. - integral)?;
    }
    Ok(())
}

/// The path bands and the fields of a solve.
fn set_extras<'py, R: PeriodicReal + Into<f64> + numpy::Element>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    found: Found<R>,
) -> PyResult<()> {
    set_fields(py, out, &found)?;
    set_bands(py, out, found.bands)
}

/// `bands_hartree` (rows spin-major per path point) of a solve that asked for a path.
fn set_bands<'py, R: PeriodicReal + numpy::Element>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    found: Option<plane_waves::PathBands<R>>,
) -> PyResult<()> {
    if let Some(found) = found {
        let rows = found.levels.len();
        let width = found.levels.first().map_or(0, Vec::len);
        let channels = found.shells.len();
        out.set_item(
            "bands_hartree",
            array(py, &[rows, width], found.levels.concat())?,
        )?;
        out.set_item("band_shells", found.shells)?;
        out.set_item(
            "band_weights",
            array(py, &[rows, width, channels], found.weights.concat())?,
        )?;
    }
    Ok(())
}

/// The cutoff `cutoff_energy` (eV) of a plane-wave basis in Hartree. Anything but a positive finite
/// number of eV (a bool, a string, zero, NaN) raises `ValueError` naming `cutoff_energy`.
#[pyfunction]
pub(crate) fn plane_wave_cutoff(cutoff_energy: &Bound<'_, PyAny>) -> PyResult<f64> {
    let refused = || {
        PyValueError::new_err(format!(
            "cutoff_energy must be a positive number of eV, not {}",
            cutoff_energy
                .repr()
                .map_or_else(|_| "this value".to_owned(), |text| text.to_string())
        ))
    };
    if cutoff_energy.is_instance_of::<pyo3::types::PyBool>() {
        return Err(refused());
    }
    let ev: f64 = cutoff_energy.extract().map_err(|_| refused())?;
    if !(ev.is_finite() && ev > 0.) {
        return Err(refused());
    }
    Ok(ev / mandacaru_math::units::HARTREE_TO_EV)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_wave_ground_state, m)?)?;
    m.add_function(wrap_pyfunction!(plane_wave_cutoff, m)?)?;
    Ok(())
}
