//! NumPy/PyO3 bindings. Scientific algorithms live in mandacaru-core.
// Scientific controls are exposed as named keyword arguments.
#![allow(clippy::too_many_arguments)]
use pyo3::prelude::*;
mod advanced;
mod angular;
mod arrays;
mod atom;
mod basis_confinement;
mod basis_filter;
mod basis_table;
mod basis_zetas;
mod berry;
mod bloch;
mod bloch_reference;
mod cancel;
mod context;
mod dfpt_ext;
mod dipole;
mod downfold;
mod excitations;
mod farm;
mod finite_size_state;
mod geometry;
mod group;
mod hubbard;
mod kpath;
mod measurement;
mod models;
mod molecular;
mod nao_crystal;
mod nao_crystal_response;
mod parquet;
mod paw_basis;
mod paw_diagnose;
mod paw_generate;
mod paw_multipole;
mod paw_pseudize;
mod paw_record;
mod paw_validate;
mod periodic;
mod periodic_group;
mod periodic_held;
mod periodic_plane_waves;
mod persistence;
mod plane_wave_levels;
mod plane_wave_options;
mod properties_ext;
mod quantum;
mod real_time;
mod request;
mod run_log;
mod run_log_render;
mod sparse;
mod symmetry;
mod term_lists;
mod units;
mod verification;
mod viewer;
mod wannier;
mod workflows;
use arrays::{array, complex, complex_array, copy, error, layout, Array};
use context::PyContext;
use geometry::{PyGeometry, PyGrid, PySpatialGrid, Workspace};

/// Embedded bibliography database as a JSON array (`mandacaru_engine::bibliography::records_json`).
#[pyfunction]
fn bibliography_records() -> &'static str {
    mandacaru_engine::bibliography::records_json()
}

/// The bibliography keys an architecture-search run cites for its method and annealing schedule
/// (`mandacaru_engine::bibliography::search_citations`); `ValueError` for an unknown schedule.
#[pyfunction]
#[pyo3(signature = (method, schedule=None))]
fn search_citations(method: Option<&str>, schedule: Option<&str>) -> PyResult<Vec<&'static str>> {
    mandacaru_engine::bibliography::search_citations(method, schedule).map_err(error)
}

/// Active native BLAS / LAPACK backend description and resolved shared-library path.
#[pyfunction]
fn math_backend() -> (String, String) {
    mandacaru_math::math_backend_info()
}
// Importing this module into a free-threaded interpreter re-enables the GIL.
// NumPy input snapshots are taken while attached; only Rust-owned data is used
// in detached work. Free-threaded support needs a separate NumPy alias audit.
#[pymodule(gil_used = true)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BOHR_TO_ANGSTROM", mandacaru_math::units::BOHR_TO_ANGSTROM)?;
    m.add("HARTREE_TO_EV", mandacaru_math::units::HARTREE_TO_EV)?;
    m.add("ANGSTROM_TO_BOHR", mandacaru_math::units::ANGSTROM_TO_BOHR)?;
    m.add("EV_TO_HARTREE", mandacaru_math::units::EV_TO_HARTREE)?;
    // The defaults of the basis options, one definition, in Rust.
    m.add(
        "DEFAULT_ENERGY_SHIFT",
        mandacaru_paw::basis_recipe::DEFAULT_ENERGY_SHIFT,
    )?;
    m.add(
        "DEFAULT_SEMICORE_ZETAS",
        mandacaru_paw::basis_recipe::DEFAULT_SEMICORE_ZETAS,
    )?;
    m.add(
        "MIN_ENERGY_SHIFT",
        mandacaru_paw::basis_recipe::MIN_ENERGY_SHIFT,
    )?;
    m.add(
        "CONFINEMENT_AMPLITUDE",
        mandacaru_basis::confinement::AMPLITUDE,
    )?;
    m.add(
        "CONFINEMENT_INNER_FRACTION",
        mandacaru_basis::confinement::INNER_FRACTION,
    )?;
    m.add("PAW_FORMAT_VERSION", mandacaru_paw::record::FORMAT_VERSION)?;
    m.add(
        "PAW_OLDEST_FORMAT_VERSION",
        mandacaru_paw::record::OLDEST_VERSION,
    )?;
    m.add(
        "FILTER_NYQUIST_FRACTION",
        mandacaru_basis::filter::NYQUIST_FRACTION,
    )?;
    m.add(
        "DEFAULT_RMS_RATIO",
        mandacaru_basis::diffuse::DEFAULT_RMS_RATIO,
    )?;
    m.add(
        "DEFAULT_SHELL_RATIO",
        mandacaru_basis::diffuse::default_shell_ratio(),
    )?;
    m.add(
        "DEFAULT_CUTOFF_NORM",
        mandacaru_basis::diffuse::DEFAULT_CUTOFF_NORM,
    )?;
    m.add("MAX_CUTOFF_NORM", mandacaru_basis::diffuse::MAX_CUTOFF_NORM)?;
    m.add(
        "LINEAR_DEPENDENCE_TOL",
        mandacaru_paw::basis_recipe::DIFFUSE_LINEAR_DEPENDENCE_TOL,
    )?;
    m.add(
        "FUNCTIONALS",
        mandacaru_models::FUNCTIONALS
            .iter()
            .filter(|f| f.name != "hf")
            .map(|f| f.name)
            .collect::<Vec<_>>(),
    )?;
    m.add(
        "EMBEDDING_LOCALIZERS",
        mandacaru_molecular::embedding::localize::LOCALIZERS.to_vec(),
    )?;
    m.add(
        "ACTIVE_SPACE_METHODS",
        mandacaru_molecular::active::METHODS.to_vec(),
    )?;
    m.add("OPERATOR_POOLS", mandacaru_quantum::pools::names())?;
    m.add(
        "PLANE_WAVE_SCF_KEYS",
        mandacaru_engine::plane_waves::SCF_KEYS.to_vec(),
    )?;
    m.add(
        "ANSATZ_NAMES",
        mandacaru_engine::request::ANSATZ_NAMES.to_vec(),
    )?;
    m.add(
        "TWO_BODY_METHODS",
        mandacaru_engine::request::TWO_BODY_METHODS.to_vec(),
    )?;
    m.add("MAPPINGS", mandacaru_engine::request::MAPPINGS.to_vec())?;
    m.add(
        "EXCHANGE_DIVERGENCE",
        mandacaru_engine::request::EXCHANGE_DIVERGENCE.to_vec(),
    )?;
    m.add("HAS_MPI", group::MPI_AVAILABLE)?;
    m.add_class::<group::PyProcessGroup>()?;
    m.add_function(wrap_pyfunction!(group::process_group, m)?)?;
    m.add_function(wrap_pyfunction!(group::finish_group, m)?)?;
    m.add_function(wrap_pyfunction!(group::py_writes_output, m)?)?;
    m.add_function(wrap_pyfunction!(group::py_description, m)?)?;
    m.add_function(wrap_pyfunction!(context::num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(request::method_table, m)?)?;
    m.add_class::<request::PySession>()?;
    m.add_function(wrap_pyfunction!(models::capability_table, m)?)?;
    m.add_function(wrap_pyfunction!(models::functional_table, m)?)?;
    m.add_function(wrap_pyfunction!(molecular::embedding_spec, m)?)?;
    m.add_function(wrap_pyfunction!(molecular::embedding_citations, m)?)?;
    m.add_function(wrap_pyfunction!(molecular::embedding_select, m)?)?;
    m.add_function(wrap_pyfunction!(models::dispersion_total, m)?)?;
    m.add_function(wrap_pyfunction!(bibliography_records, m)?)?;
    m.add_function(wrap_pyfunction!(search_citations, m)?)?;
    m.add_function(wrap_pyfunction!(math_backend, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::validate_search, m)?)?;
    m.add_class::<excitations::PyExcitedStateTarget>()?;
    m.add_function(wrap_pyfunction!(excitations::line_spectrum, m)?)?;
    m.add_class::<excitations::PyExcitations>()?;
    m.add_function(wrap_pyfunction!(real_time::time_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(context::grid_blas_threads, m)?)?;
    m.add_function(wrap_pyfunction!(context::worker_threads, m)?)?;
    m.add_function(wrap_pyfunction!(farm::farm_layout, m)?)?;
    m.add_function(wrap_pyfunction!(farm::scan_range, m)?)?;
    m.add_function(wrap_pyfunction!(farm::scan_bond, m)?)?;
    m.add_function(wrap_pyfunction!(farm::scan_cell, m)?)?;
    m.add_function(wrap_pyfunction!(farm::scan_displacements, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::optimizer_evaluation_bound, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::shot_noise, m)?)?;
    units::register(m)?;
    m.add_function(wrap_pyfunction!(term_lists::pauli_term_sum, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::pauli_term_scale, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::pauli_term_drop, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::pauli_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::pauli_term_hermitian, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::fermion_term_sum, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::fermion_term_scale, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::fermion_term_product, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::fermion_term_dagger, m)?)?;
    m.add_function(wrap_pyfunction!(term_lists::fermion_term_modes, m)?)?;
    m.add_function(wrap_pyfunction!(dipole::electric_field_vector, m)?)?;
    m.add_function(wrap_pyfunction!(dipole::dipole_one_body, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::twirled_instances, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::budget_check, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::run_cost, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::budget_refusal, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::pool_refusal, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::pool_gradients_measured, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::estimator_precision, m)?)?;
    m.add_function(wrap_pyfunction!(measurement::mps_job_gigabytes, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::canonical_architecture, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::search_temperature, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::adaptive_exploration_step, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::scale_exploration_options, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::state_norm, m)?)?;
    m.add_function(wrap_pyfunction!(quantum::require_normalized_state, m)?)?;
    m.add_function(wrap_pyfunction!(
        bloch::periodic_quantum_finite_difference_forces,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(bloch::supercell_integrals, m)?)?;
    m.add_function(wrap_pyfunction!(bloch::paw_supercell_integrals, m)?)?;
    m.add_class::<bloch_reference::PyBlochReference>()?;
    m.add_function(wrap_pyfunction!(bloch::bloch_check_options, m)?)?;
    m.add_function(wrap_pyfunction!(bloch::bloch_supercell, m)?)?;
    m.add_function(wrap_pyfunction!(bloch::bloch_bands, m)?)?;
    m.add_function(wrap_pyfunction!(bloch::bloch_correlated_bands, m)?)?;
    m.add_function(wrap_pyfunction!(bloch::bloch_spectral_function, m)?)?;
    m.add_function(wrap_pyfunction!(bloch::bloch_path_spectral_function, m)?)?;
    m.add_function(wrap_pyfunction!(bloch::tetrahedron_dos, m)?)?;
    m.add_function(wrap_pyfunction!(periodic::project_fatbands, m)?)?;
    kpath::register(m)?;
    paw_basis::register(m)?;
    paw_diagnose::register(m)?;
    paw_generate::register(m)?;
    paw_multipole::register(m)?;
    paw_pseudize::register(m)?;
    paw_record::register(m)?;
    paw_validate::register(m)?;
    nao_crystal::register(m)?;
    nao_crystal_response::register(m)?;
    dfpt_ext::register(m)?;
    properties_ext::register(m)?;
    periodic_plane_waves::register(m)?;
    plane_wave_levels::register(m)?;
    plane_wave_options::register(m)?;
    parquet::register(m)?;
    basis_confinement::register(m)?;
    basis_filter::register(m)?;
    basis_table::register(m)?;
    basis_zetas::register(m)?;
    run_log::register(m)?;
    hubbard::register(m)?;
    symmetry::register(m)?;
    finite_size_state::register(m)?;
    viewer::register(m)?;
    workflows::register(m)?;
    angular::register(m)?;
    models::register(m)?;
    geometry::register(m)?;
    sparse::register(m)?;
    measurement::register(m)?;
    m.add_class::<PyContext>()?;
    m.add_class::<context::PyLiveProgress>()?;
    m.add_class::<persistence::PySnapshot>()?;
    m.add_class::<persistence::PyLedger>()?;
    m.add_class::<PyGrid>()?;
    m.add_class::<PyGeometry>()?;
    m.add_class::<Workspace>()?;
    m.add_class::<quantum::PyOperator>()?;
    m.add_class::<advanced::PyPropagator>()?;
    m.add_class::<quantum::PyQuantumProblem>()?;
    m.add_class::<quantum::PyRdmMeasurement>()?;
    m.add_class::<verification::PyVerifier>()?;
    m.add_class::<PySpatialGrid>()?;
    m.add_class::<molecular::PyIntegrals>()?;
    m.add_function(wrap_pyfunction!(molecular::sampled_grid, m)?)?;
    m.add_class::<molecular::PyMeanField>()?;
    m.add_class::<molecular::PyIntegralsF32>()?;
    m.add_class::<molecular::PyMeanFieldF32>()?;
    m.add_class::<molecular::PyHandover>()?;
    m.add_class::<molecular::PyModel>()?;
    m.add_class::<periodic::PyCrystal>()?;
    m.add_class::<periodic_group::PyDistributedCrystal>()?;
    m.add_class::<periodic_group::PyDistributedResult>()?;
    m.add_class::<periodic::PyPeriodicSymmetry>()?;
    m.add_class::<periodic::PyPeriodicResult>()?;
    m.add_class::<wannier::PyWannierResult>()?;
    m.add_class::<downfold::PyDownfolded>()?;
    Ok(())
}
