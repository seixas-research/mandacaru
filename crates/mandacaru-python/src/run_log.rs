//! Bindings of the small facts a run log states about native objects: the term
//! count of a Hamiltonian, how the two-body integrals are stored, what a
//! checkpoint was written by and what a pool generates. Each reads a field of
//! an object that already exists; nothing is computed here and no array is
//! copied.
use super::error;
use super::molecular::PyIntegrals;
use super::persistence::PySnapshot;
use super::quantum::PyQuantumProblem;
use mandacaru_algebra::Encoding;
use mandacaru_math::derived;
use mandacaru_quantum::pools;
use pyo3::{prelude::*, types::PyDict};

/// Number of Pauli terms of the problem's qubit Hamiltonian.
#[pyfunction]
fn problem_term_count(problem: PyRef<'_, PyQuantumProblem>) -> usize {
    problem.inner.hamiltonian.terms.len()
}

/// How the integrals are stored. `representation`, `augmentation_rank`,
/// `cholesky_rank` and `cholesky_residual` are `None` while the two-body
/// integrals are not built (this call never builds them), and the rank and
/// residual are `None` for a representation without them. `cholesky_tolerance_ha`
/// is the tolerance the engine factors with. `atom_of_orbital` maps each basis
/// function to its atom. `overlap_min` is the smallest eigenvalue of the overlap
/// matrix the Lowdin frame inverts (`MolecularIntegrals::overlap_min`).
#[pyfunction]
fn integrals_report<'py>(
    py: Python<'py>,
    integrals: PyRef<'_, PyIntegrals>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let report = if integrals.inner.has_eri() {
        Some(integrals.inner.eri().map_err(error)?.report())
    } else {
        None
    };
    out.set_item("representation", report.as_ref().map(|r| r.representation))?;
    out.set_item(
        "augmentation_rank",
        report.as_ref().and_then(|r| r.augmentation_rank),
    )?;
    let cholesky = report.as_ref().and_then(|r| r.cholesky);
    out.set_item("cholesky_rank", cholesky.map(|(rank, _)| rank))?;
    out.set_item("cholesky_residual", cholesky.and_then(|(_, r)| r))?;
    out.set_item(
        "cholesky_tolerance_ha",
        integrals.inner.cholesky_tolerance(),
    )?;
    out.set_item("n_orbitals", integrals.inner.m())?;
    out.set_item("overlap_min", integrals.inner.overlap_min)?;
    out.set_item(
        "atom_of_orbital",
        integrals
            .inner
            .basis
            .orbitals
            .iter()
            .map(|o| o.atom)
            .collect::<Vec<_>>(),
    )?;
    Ok(out)
}

/// What a checkpoint was written by: `method`, `energy_ha`, `num_operators`,
/// `num_parameters` and `status` (JSON text). Raises for a Hamiltonian snapshot.
#[pyfunction]
fn snapshot_lineage<'py>(
    py: Python<'py>,
    snapshot: PyRef<'_, PySnapshot>,
) -> PyResult<Bound<'py, PyDict>> {
    let lineage = snapshot.inner.lineage().map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("method", lineage.method)?;
    out.set_item("energy_ha", lineage.energy)?;
    out.set_item("num_operators", lineage.operators)?;
    out.set_item("num_parameters", lineage.parameters)?;
    out.set_item("status", lineage.status)?;
    Ok(out)
}

/// The two-body record of a qubit-Hamiltonian file, `None` for a dense one
/// (`persistence::Document::two_body`).
#[pyfunction]
fn snapshot_two_body<'py>(
    py: Python<'py>,
    snapshot: PyRef<'_, PySnapshot>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(record) = snapshot.inner.two_body().map_err(error)? else {
        return Ok(None);
    };
    let out = PyDict::new(py);
    out.set_item("representation", record.representation)?;
    out.set_item("truncation_ev", record.truncation_ev)?;
    out.set_item("error_bound_ev", record.error_bound_ev)?;
    Ok(Some(out))
}

/// What the ADAPT pool `name` generates. Raises for an unknown pool.
#[pyfunction]
fn pool_kind(name: &str) -> PyResult<&'static str> {
    pools::kind(name).map_err(error)
}

/// The box diagnostic of a molecule's diffuse functions (`molecular::paw::Setup::diffuse_box`):
/// `cuts[atom]` are that atom's accepted `r_cut` values.
/// `{"ratios": [(function, atom, ratio)], "rows": [(atom, r_cut, face_distance, smallest_ratio)],
/// "short": n, "worst": (function, atom, ratio) | None}`, `None` when the basis has no diffuse
/// function or is not a PAW basis.
#[pyfunction]
fn paw_diffuse_box<'py>(
    py: Python<'py>,
    integrals: PyRef<'_, PyIntegrals>,
    cuts: Vec<Vec<f64>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let inner = &integrals.inner;
    let Some(setup) = inner
        .paw_setup
        .as_ref()
        .filter(|s| s.diffuse_functions() > 0)
    else {
        return Ok(None);
    };
    let report = py
        .detach(|| setup.diffuse_box(&inner.grid, &cuts))
        .map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("ratios", report.ratios)?;
    out.set_item("rows", report.rows)?;
    out.set_item("short", report.short)?;
    out.set_item("worst", report.worst)?;
    Ok(Some(out))
}

/// `a - b` (`derived::difference`).
#[pyfunction]
fn difference(a: f64, b: f64) -> f64 {
    derived::difference(a, b)
}

/// `100 fraction` (`derived::percent`).
#[pyfunction]
fn percent(fraction: f64) -> f64 {
    derived::percent(fraction)
}

/// Whether `value <= limit` (`derived::at_most`).
#[pyfunction]
fn at_most(value: f64, limit: f64) -> bool {
    derived::at_most(value, limit)
}

/// The sum of `values` rounded to `digits` decimals as Python's `round` does
/// (`derived::round_total`).
#[pyfunction]
fn round_total(values: Vec<f64>, digits: usize) -> f64 {
    derived::round_total(&values, digits)
}

/// `(moment, multiplicity, polarized)` of `alpha` and `beta` electrons (`derived::spin_summary`).
#[pyfunction]
fn spin_summary(alpha: u64, beta: u64) -> (f64, u64, bool) {
    derived::spin_summary(alpha, beta)
}

/// The spin-orbitals of `n_spatial` spatial orbitals, `2 n_spatial`.
#[pyfunction]
fn spin_orbital_count(n_spatial: usize) -> PyResult<usize> {
    n_spatial
        .checked_mul(2)
        .ok_or_else(|| error(mandacaru_math::Error::Overflow))
}

/// The qubits `modes` spin-orbitals need under `mapping` (`Encoding::register_qubits`).
#[pyfunction]
fn register_qubits(mapping: &str, modes: usize) -> PyResult<usize> {
    Encoding::register_qubits(mapping, modes).map_err(error)
}

/// A byte count as `"512 B"`, `"1.50 GiB"` (`derived::human_bytes`).
#[pyfunction]
fn human_bytes(bytes: u128) -> String {
    derived::human_bytes(bytes)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(difference, m)?)?;
    m.add_function(wrap_pyfunction!(percent, m)?)?;
    m.add_function(wrap_pyfunction!(at_most, m)?)?;
    m.add_function(wrap_pyfunction!(round_total, m)?)?;
    m.add_function(wrap_pyfunction!(spin_summary, m)?)?;
    m.add_function(wrap_pyfunction!(spin_orbital_count, m)?)?;
    m.add_function(wrap_pyfunction!(register_qubits, m)?)?;
    m.add_function(wrap_pyfunction!(human_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(paw_diffuse_box, m)?)?;
    m.add_function(wrap_pyfunction!(problem_term_count, m)?)?;
    m.add_function(wrap_pyfunction!(integrals_report, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_lineage, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_two_body, m)?)?;
    m.add_function(wrap_pyfunction!(pool_kind, m)?)?;
    Ok(())
}
