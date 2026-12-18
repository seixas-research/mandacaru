//! The options of the plane-wave basis (`mandacaru_engine::plane_waves`): the basis dict, the
//! family, the options of the calculator it cannot carry and the cell it solves. The policy and
//! the messages are the engine's; this file reads the Python objects and raises what it returns.
use crate::request::raise;
use mandacaru_engine::plane_waves as policy;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

/// The plane-wave specification of a `basis` option (`cutoff_energy`, `grid_given`, and the
/// `family` as the user gave it, `"PAW-LCAO"` by default), or `None` when `basis` is another
/// basis. A bare name raises `ValueError` naming the missing cutoff, a key outside the basis
/// dict's `TypeError`, and the cutoff (eV) is checked by `plane_wave_cutoff`.
#[pyfunction]
fn plane_wave_basis<'py>(
    basis: &Bound<'py, PyAny>,
    grid_given: bool,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = basis.py();
    let dict = basis.cast::<PyDict>().ok();
    let name = match dict {
        Some(dict) => dict.get_item("name")?,
        None => Some(basis.clone()),
    };
    let is_planewave = name
        .and_then(|name| name.cast_into::<PyString>().ok())
        .is_some_and(|name| name.to_string().trim().to_lowercase() == "planewave");
    if !is_planewave {
        return Ok(None);
    }
    let Some(dict) = dict else {
        return Err(raise(policy::bare_name()));
    };
    let unknown = PyList::empty(py);
    for key in dict.keys() {
        let known = key
            .extract::<String>()
            .is_ok_and(|key| key == "name" || policy::KEYS.contains(&key.as_str()));
        if !known {
            unknown.append(key)?;
        }
    }
    if !unknown.is_empty() {
        return Err(raise(policy::unknown_keys(&unknown.repr()?.to_string())));
    }
    let Some(cutoff) = dict.get_item("cutoff_energy")? else {
        return Err(raise(policy::missing_cutoff()));
    };
    crate::periodic_plane_waves::plane_wave_cutoff(&cutoff)?;
    let spec = PyDict::new(py);
    spec.set_item("cutoff_energy", cutoff)?;
    spec.set_item("grid_given", grid_given)?;
    let family = match dict.get_item("family")? {
        Some(family) => family,
        None => PyString::new(py, "PAW-LCAO").into_any(),
    };
    spec.set_item("family", family)?;
    Ok(Some(spec))
}

/// The canonical family name of the route (`canonical`: what the family registry resolved the
/// user's value to, `None` when it knows none; `given`: that value as its repr), or
/// `ValueError` naming the families the route reads.
#[pyfunction]
fn plane_wave_family(canonical: Option<&str>, given: &str) -> PyResult<String> {
    policy::family(canonical, given).map_err(raise)
}

/// The names of the entries of `mapping` (a dict, or `None`) as strings.
fn names(mapping: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    match mapping.cast::<PyDict>() {
        Ok(dict) => dict.keys().iter().map(|key| key.str()?.extract()).collect(),
        Err(_) => Ok(Vec::new()),
    }
}

/// Refuse, naming each one (`NotImplementedError`), the options of a plane-wave calculation the
/// route does not build: `options` is the constructor's whole option dict, the rest what the
/// calculator resolved from it.
#[pyfunction]
#[pyo3(signature = (options, method, xc, vdw, solvent, electric_field, n_electrons, charge))]
#[allow(clippy::too_many_arguments)]
fn plane_wave_refusals(
    options: &Bound<'_, PyDict>,
    method: &str,
    xc: &str,
    vdw: Option<&str>,
    solvent: &Bound<'_, PyAny>,
    electric_field: &Bound<'_, PyAny>,
    n_electrons: &Bound<'_, PyAny>,
    charge: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let eigensolver = match options.get_item("eigensolver")? {
        Some(given) if !given.is_none() => Some(given.str()?.to_string()),
        _ => None,
    };
    let mut given = Vec::new();
    for key in policy::REFUSED_OPTIONS {
        if options.get_item(key)?.is_some_and(|value| !value.is_none()) {
            given.push(key);
        }
    }
    let scf = match options.get_item("periodic_scf_options")? {
        Some(scf) => names(&scf)?,
        None => Vec::new(),
    };
    policy::refusals(&policy::Options {
        method,
        xc,
        vdw,
        solvent: solvent.is_truthy()?,
        electric_field: electric_field.is_truthy()?,
        charged: !n_electrons.is_none() || charge.is_truthy()?,
        eigensolver: eigensolver.as_deref(),
        given,
        scf_keys: scf.iter().map(String::as_str).collect(),
    })
    .map_err(raise)
}

/// Whether the structure is solved as one cluster in its box (`True`) or as a crystal (`False`);
/// `cell` is `None` without a structure, else `(pbc, has_extent)`. What the route does not build
/// raises `NotImplementedError` by name.
#[pyfunction]
fn plane_wave_cluster(cell: Option<([bool; 3], bool)>) -> PyResult<bool> {
    policy::cluster(cell).map_err(raise)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_wave_basis, m)?)?;
    m.add_function(wrap_pyfunction!(plane_wave_family, m)?)?;
    m.add_function(wrap_pyfunction!(plane_wave_refusals, m)?)?;
    m.add_function(wrap_pyfunction!(plane_wave_cluster, m)?)?;
    Ok(())
}
