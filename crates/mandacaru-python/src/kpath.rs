//! Bindings of the band-path and irreducible-zone views: validated inputs are copied in, owned
//! arrays come back; the numerics are in `mandacaru_periodic::kpath`.
use crate::arrays::{array, error};
use crate::context::PyContext;
use mandacaru_periodic::kpath::{detect_used, SpinFlipRequest};
use mandacaru_periodic::space_group::{Magnetism, Structure, Tolerances};
use mandacaru_periodic::spectrum;
use mandacaru_periodic::{
    kpath::interpolate, kpath::irreducible_zone as reduce, kpath::select, kpath::BandPath,
    kpath::Metric, kpath::PathPoints,
};
use nalgebra::Matrix3;
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The cell vectors as rows.
pub(crate) fn lattice(cell: &PyReadonlyArray2<'_, f64>) -> PyResult<Matrix3<f64>> {
    if cell.shape() != [3, 3] {
        return Err(PyValueError::new_err("cell must have shape (3, 3)"));
    }
    let values = cell.as_array();
    Ok(Matrix3::from_fn(|i, j| values[[i, j]]))
}

/// The band path of `path` (named points, `None` for the lattice's default path) or of the
/// explicit `points`, and the reciprocal metric of the periodic axes.
pub(crate) fn band_path_of(
    cell: &Matrix3<f64>,
    pbc: [bool; 3],
    path: Option<&str>,
    points: Option<Vec<(String, [f64; 3])>>,
) -> PyResult<(BandPath, Metric)> {
    let metric = Metric::new(cell, pbc).map_err(error)?;
    let band = match points {
        Some(points) => {
            if path.is_some() {
                return Err(PyValueError::new_err(
                    "give the band path as text or as explicit points, not both",
                ));
            }
            BandPath::explicit(&points)
        }
        None => BandPath::named(cell, pbc, path),
    }
    .map_err(error)?;
    Ok((band, metric))
}

pub(crate) fn path_dict<'py>(
    py: Python<'py>,
    selected: &PathPoints,
) -> PyResult<Bound<'py, PyDict>> {
    let n = selected.kpoints.len();
    let out = PyDict::new(py);
    out.set_item("convention", &selected.convention)?;
    out.set_item("kpoints", array(py, &[n, 3], selected.kpoints.concat())?)?;
    out.set_item("mesh_index", selected.mesh_index.clone())?;
    out.set_item("distances", array(py, &[n], selected.distances.clone())?)?;
    out.set_item("labels", selected.labels.clone())?;
    out.set_item(
        "label_distances",
        array(
            py,
            &[selected.label_distances.len()],
            selected.label_distances.clone(),
        )?,
    )?;
    out.set_item("missing", selected.missing.clone())?;
    out.set_item("complete", selected.complete())?;
    Ok(out)
}

/// The mesh points on a band path of the cell (`cell` rows, `pbc`), for the `size` mesh (more than
/// one point along an axis the cell is not periodic along raises `ValueError`).
#[pyfunction]
#[pyo3(signature=(context, cell, pbc, size, *, gamma=false, path=None, points=None))]
#[allow(clippy::too_many_arguments)]
pub fn band_path<'py>(
    py: Python<'py>,
    context: &PyContext,
    cell: PyReadonlyArray2<'py, f64>,
    pbc: [bool; 3],
    size: [usize; 3],
    gamma: bool,
    path: Option<&str>,
    points: Option<Vec<(String, [f64; 3])>>,
) -> PyResult<Bound<'py, PyDict>> {
    let lattice = lattice(&cell)?;
    mandacaru_periodic::kpath::require_periodic_axes(pbc, size).map_err(error)?;
    let (band, metric) = band_path_of(&lattice, pbc, path, points)?;
    let selected = py
        .detach(|| {
            let mesh = spectrum::mesh(&context.inner, size, gamma, &[], false)?;
            select(&band, &metric, &mesh.full)
        })
        .map_err(error)?;
    path_dict(py, &selected)
}

/// The band path of `path` (named points, `None` for the lattice's default path) or of the
/// explicit `points` (no lattice convention is read) through the cell (`cell` rows, `pbc`)
/// sampled with `npoints` points shared among its segments by their lengths, as a band-structure
/// plot wants it (`kpath::interpolate`): `{"kpoints" (n, 3) fractional, "distances",
/// "vertex_distances", "path" (the text; the labels joined for explicit points), "labels",
/// "special_points" (every named point of the lattice, or the labeled explicit ones, fractional),
/// "convention"}`.
#[pyfunction]
#[pyo3(signature=(cell, pbc, npoints, path=None, points=None))]
pub fn ase_band_path<'py>(
    py: Python<'py>,
    cell: PyReadonlyArray2<'py, f64>,
    pbc: [bool; 3],
    npoints: usize,
    path: Option<&str>,
    points: Option<Vec<(String, [f64; 3])>>,
) -> PyResult<Bound<'py, PyDict>> {
    let lattice = lattice(&cell)?;
    let explicit = points.clone();
    let (band, metric) = band_path_of(&lattice, pbc, path, points)?;
    let sampled = interpolate(&band, &metric, npoints).map_err(error)?;
    let special = PyDict::new(py);
    let text = match explicit {
        Some(points) => {
            for (label, fractional) in points.iter().filter(|(label, _)| !label.is_empty()) {
                special.set_item(label, *fractional)?;
            }
            let labels: Vec<&str> = points.iter().map(|(label, _)| label.as_str()).collect();
            if labels.iter().all(|label| !label.is_empty()) {
                labels.concat()
            } else {
                String::new()
            }
        }
        None => {
            let convention = mandacaru_periodic::kpath::convention(&lattice, pbc).map_err(error)?;
            let axes: Vec<usize> = (0..3).filter(|&a| pbc[a]).collect();
            for (label, local) in &convention.points {
                let mut fractional = [0.; 3];
                for (component, &axis) in axes.iter().enumerate() {
                    fractional[axis] = local[component];
                }
                special.set_item(*label, fractional)?;
            }
            path.unwrap_or(convention.default_path).to_string()
        }
    };
    let n = sampled.kpoints.len();
    let out = PyDict::new(py);
    out.set_item("kpoints", array(py, &[n, 3], sampled.kpoints.concat())?)?;
    out.set_item("distances", array(py, &[n], sampled.distances.clone())?)?;
    out.set_item("vertex_distances", sampled.vertex_distances.clone())?;
    out.set_item("path", text)?;
    out.set_item(
        "labels",
        band.vertices
            .iter()
            .map(|v| v.label.clone())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("special_points", special)?;
    out.set_item("convention", &band.convention)?;
    Ok(out)
}

/// The irreducible zone of the `size` mesh under the operations the setup would keep for
/// `geometry` (the native geometry, Bohr) and its initial moments: the one detection
/// (`space_group::detect`) of the calculation, with the operations that exchange the spin
/// channels where the setup would keep them (`detect_used`: the `functional` can average with the
/// exchange, no DFT+U, and they list fewer irreducible points than the operations without them),
/// or as the calculation's `crystal` says once it has one. A `size` with more than one point along
/// an axis `geometry` is not periodic along raises `ValueError`.
#[pyfunction]
#[pyo3(signature=(
    context,
    geometry,
    size,
    *,
    gamma=false,
    moments=None,
    moment_vectors=None,
    spinor=false,
    functional="lda",
    hubbard_u=None,
    crystal=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn irreducible_zone<'py>(
    py: Python<'py>,
    context: &PyContext,
    geometry: PyRef<'py, crate::geometry::PyGeometry>,
    size: [usize; 3],
    gamma: bool,
    moments: Option<Bound<'py, PyAny>>,
    moment_vectors: Option<Bound<'py, PyAny>>,
    spinor: bool,
    functional: &str,
    hubbard_u: Option<&str>,
    crystal: Option<PyRef<'py, crate::periodic::PyCrystal>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let geometry = &geometry.inner;
    mandacaru_periodic::kpath::require_periodic_axes(geometry.pbc(), size).map_err(error)?;
    let vectors = crate::symmetry::parse_moments(
        moments.as_ref(),
        moment_vectors.as_ref(),
        geometry.positions().len(),
    )?;
    let species: Vec<u32> = geometry.numbers().iter().map(|&z| u32::from(z)).collect();
    let tolerances = Tolerances::DEFAULT;
    let used = crate::symmetry::used_by(crystal.as_deref());
    let zone = py
        .detach(|| -> mandacaru_math::Result<_> {
            let structure =
                Structure::from_positions(*geometry.cell(), geometry.positions(), &species)?;
            let magnetism = Magnetism::of(spinor, vectors.as_deref().unwrap_or(&[]), &tolerances)?;
            let request = SpinFlipRequest {
                functional,
                hubbard: hubbard_u.is_some(),
                mesh: Some((size, gamma)),
                used,
            };
            let detection = detect_used(ctx, &structure, magnetism, tolerances, &request)?;
            reduce(ctx, &detection, size, gamma)
        })
        .map_err(error)?;
    let out = PyDict::new(py);
    let mesh = &zone.mesh;
    out.set_item(
        "full",
        array(py, &[mesh.full.len(), 3], mesh.full.concat())?,
    )?;
    out.set_item(
        "points",
        array(py, &[mesh.points.len(), 3], mesh.points.concat())?,
    )?;
    out.set_item("weights", mesh.weights.clone())?;
    out.set_item("mapping", mesh.mapping.clone())?;
    out.set_item(
        "rotations",
        array(py, &[zone.rotations.len(), 3, 3], zone.rotations.concat())?,
    )?;
    out.set_item("space_group_operations", zone.space_group_operations)?;
    out.set_item("distinct_rotations", zone.distinct_rotations)?;
    out.set_item("time_reversal", zone.time_reversal)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(band_path, m)?)?;
    m.add_function(wrap_pyfunction!(ase_band_path, m)?)?;
    m.add_function(wrap_pyfunction!(irreducible_zone, m)?)?;
    Ok(())
}
