//! Bindings of the PAW dataset validation entry (`mandacaru_paw::validate`): every per-file
//! gate on one record, returned as data. No threshold and no comparison lives here; the rows come
//! back as the core made them.
use super::{error, paw_record, PyContext};
use mandacaru_paw::{
    record::PawDataset,
    validate::confinement,
    validate::geometry::{self, Kind},
    validate::validate,
    validate::GateReport,
    validate::Options,
    validate::Row,
    validate::GATES,
};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use std::path::Path;

/// One row as `{"gate", "check", "value", "threshold", "relation", "status", "detail", "finding"}`.
fn row_dict<'py>(py: Python<'py>, row: &Row) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("gate", row.gate)?;
    item.set_item("check", &row.check)?;
    item.set_item("value", row.value)?;
    item.set_item("threshold", row.threshold)?;
    item.set_item("relation", row.relation.symbol())?;
    item.set_item("status", row.status.name())?;
    item.set_item("detail", &row.detail)?;
    item.set_item("finding", row.finding)?;
    Ok(item)
}

/// A gate report as `{"symbol", "xc", "relativity", "passed", "rows", "gates"}`: `rows` is a list
/// of `{"gate", "check", "value", "threshold", "relation", "status", "detail"}` (`value` and
/// `threshold` are `None` when the row has none; `relation` is `"<="`, `"<"`, `">="` or `""`) and
/// `gates` maps each gate to `{"name", "status"}`, its worst row.
pub(crate) fn report_dict<'py>(
    py: Python<'py>,
    report: &GateReport,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("symbol", &report.symbol)?;
    out.set_item("xc", &report.xc)?;
    out.set_item("relativity", &report.relativity)?;
    out.set_item("passed", report.passed())?;
    let rows = PyList::empty(py);
    for row in &report.rows {
        rows.append(row_dict(py, row)?)?;
    }
    out.set_item("rows", rows)?;
    let gates = PyDict::new(py);
    for (gate, name) in GATES {
        let item = PyDict::new(py);
        item.set_item("name", name)?;
        item.set_item("status", report.gate_status(gate).name())?;
        gates.set_item(gate, item)?;
    }
    out.set_item("gates", gates)?;
    Ok(out)
}

fn run<'py>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    dataset: &PawDataset,
    twin: Option<&PawDataset>,
    bond: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let report = py
        .detach(|| {
            validate(
                ctx,
                dataset,
                &Options {
                    twin,
                    bond,
                    atom_solver: Some(mandacaru_periodic::atom_scf::levels),
                    ..Options::default()
                },
            )
        })
        .map_err(error)?;
    report_dict(py, &report)
}

/// Every per-file gate (G1-G11 and G13) of a record `(payload, tables)`, against the all-electron
/// atom solved again from it. `twin` is the `(payload, tables)` of the same element's other set,
/// whose core/valence partition must equal this one's; `bond` (Bohr) replaces the element's own
/// hydride, homonuclear and oxide bonds in the sphere gate, which reports a finding (never a refusal) for a file whose widest sphere reaches one. G1 is not applicable to a record read alone.
#[pyfunction]
#[pyo3(signature = (context, payload, tables, *, twin = None, bond = None))]
fn paw_validate<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
    twin: Option<(String, Bound<'py, PyDict>)>,
    bond: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let dataset = paw_record::import(ctx, payload, tables)?;
    let other = match &twin {
        Some((p, t)) => Some(paw_record::import(ctx, p, t)?),
        None => None,
    };
    run(py, ctx, &dataset, other.as_ref(), bond)
}

/// [`paw_validate`] on the dataset file at `path` (and the twin file at `twin`): the tables never
/// cross into Python.
#[pyfunction]
#[pyo3(signature = (context, path, *, twin = None, bond = None))]
fn paw_validate_file<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    path: &str,
    twin: Option<&str>,
    bond: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let read = |path: &str| {
        py.detach(|| PawDataset::read(ctx, Path::new(path)))
            .map_err(error)
    };
    let dataset = read(path)?;
    let other = match twin {
        Some(path) => Some(read(path)?),
        None => None,
    };
    run(py, ctx, &dataset, other.as_ref(), bond)
}

/// The G15 geometry gate's reference of `system`, `{"system", "kind" ("molecule" or "crystal"),
/// "structure", "length" (Angstrom), "source", "mesh", "smearing" (eV), "tolerance" (Angstrom)}`; an unknown system raises.
#[pyfunction]
fn paw_geometry_reference<'py>(py: Python<'py>, system: &str) -> PyResult<Bound<'py, PyDict>> {
    let reference = geometry::reference(system).map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("system", reference.system)?;
    out.set_item(
        "kind",
        match reference.kind {
            Kind::Molecule => "molecule",
            Kind::Crystal => "crystal",
        },
    )?;
    out.set_item("structure", reference.structure)?;
    out.set_item("length", reference.length)?;
    out.set_item("source", reference.source)?;
    out.set_item("mesh", reference.mesh)?;
    out.set_item("smearing", reference.smearing)?;
    out.set_item("tolerance", geometry::tolerance(reference))?;
    Ok(out)
}

/// Every system of the G15 reference table, in table order.
#[pyfunction]
fn paw_geometry_systems() -> Vec<&'static str> {
    geometry::REFERENCES.iter().map(|r| r.system).collect()
}

/// The scan of the G15 gate for `system` on a grid of spacing `spacing` (Angstrom):
/// `{"scales", "pin_ev", "basis"}`, the scale factors on the reference length (largest cell first),
/// the pinned filter energy (eV, crystals only) and the basis the gate holds its target at.
#[pyfunction]
fn paw_geometry_plan<'py>(
    py: Python<'py>,
    system: &str,
    spacing: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = geometry::plan(system, spacing).map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("scales", plan.scales)?;
    out.set_item("pin_ev", plan.pin_ev)?;
    out.set_item("basis", geometry::GATE_BASIS)?;
    Ok(out)
}

/// The G15 row of `system` at `basis` from a scan's `(scale, energy)` points: a row dict as in
/// `paw_validate`, with `finding` set when the length misses its target. A miss never raises.
#[pyfunction]
fn paw_geometry_row<'py>(
    py: Python<'py>,
    system: &str,
    basis: &str,
    points: Vec<(f64, f64)>,
) -> PyResult<Bound<'py, PyDict>> {
    let row = geometry::row(system, basis, &points).map_err(error)?;
    row_dict(py, &row)
}

/// The settings of the G16 reference atoms: `{"basis", "energy_shift", "spacing"}`.
#[pyfunction]
fn paw_confined_atom_limits<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("basis", confinement::LARGE_SIZE)?;
    out.set_item("energy_shift", confinement::LARGE_SHIFT)?;
    out.set_item("spacing", confinement::FINE_SPACING)?;
    Ok(out)
}

/// The three G16 rows of the dataset file at `path`: `atom_ev` is the total energy (eV) of the
/// isolated atom in `basis` on a grid of `spacing` Angstrom, `large_ev` in the largest basis on
/// the same grid and `fine_ev` in the largest basis on the fine grid, all computed with the
/// engine. Findings (never refusals) above the reporting levels.
#[pyfunction]
fn paw_confined_atom_rows<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    path: &str,
    basis: &str,
    spacing: f64,
    atom_ev: f64,
    large_ev: f64,
    fine_ev: f64,
) -> PyResult<Bound<'py, PyList>> {
    let ctx = &context.inner;
    let dataset = py
        .detach(|| PawDataset::read(ctx, Path::new(path)))
        .map_err(error)?;
    let rows =
        confinement::rows(&dataset, basis, spacing, atom_ev, large_ev, fine_ev).map_err(error)?;
    let out = PyList::empty(py);
    for row in &rows {
        out.append(row_dict(py, row)?)?;
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(paw_geometry_reference, m)?)?;
    m.add_function(wrap_pyfunction!(paw_geometry_systems, m)?)?;
    m.add_function(wrap_pyfunction!(paw_geometry_plan, m)?)?;
    m.add_function(wrap_pyfunction!(paw_geometry_row, m)?)?;
    m.add_function(wrap_pyfunction!(paw_confined_atom_limits, m)?)?;
    m.add_function(wrap_pyfunction!(paw_confined_atom_rows, m)?)?;
    m.add_function(wrap_pyfunction!(paw_validate, m)?)?;
    m.add_function(wrap_pyfunction!(paw_validate_file, m)?)?;
    Ok(())
}
