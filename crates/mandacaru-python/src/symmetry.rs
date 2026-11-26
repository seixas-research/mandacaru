//! Python bindings for crystal symmetry detection and space group identification.
use crate::arrays::{array, error, layout};
use crate::context::PyContext;
use mandacaru_periodic::{
    space_group::find, space_group::find_with_context, space_group::identify, space_group::Cell,
};
use nalgebra::Matrix3;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature = (cell, positions, numbers, symprec=1e-5, _context=None))]
pub fn crystal_symmetry<'py>(
    py: Python<'py>,
    cell: PyReadonlyArray2<'py, f64>,
    positions: PyReadonlyArray2<'py, f64>,
    numbers: PyReadonlyArray1<'py, i64>,
    symprec: f64,
    _context: Option<&Bound<'py, PyContext>>,
) -> PyResult<Bound<'py, PyDict>> {
    layout(&cell)?;
    layout(&positions)?;
    layout(&numbers)?;

    let cell_shape = cell.shape();
    if cell_shape != [3, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "cell must have shape (3, 3), got {:?}",
            cell_shape
        )));
    }

    let pos_shape = positions.shape();
    if pos_shape.len() != 2 || pos_shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "positions must have shape (N, 3), got {:?}",
            pos_shape
        )));
    }

    let n_atoms = pos_shape[0];
    if numbers.shape() != [n_atoms] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "numbers length ({}) does not match positions count ({})",
            numbers.shape()[0],
            n_atoms
        )));
    }

    let cell_slice = cell.as_slice()?;
    let lat_matrix = Matrix3::new(
        cell_slice[0],
        cell_slice[1],
        cell_slice[2],
        cell_slice[3],
        cell_slice[4],
        cell_slice[5],
        cell_slice[6],
        cell_slice[7],
        cell_slice[8],
    );

    let pos_slice = positions.as_slice()?;
    let mut frac_positions = Vec::with_capacity(n_atoms);
    for i in 0..n_atoms {
        frac_positions.push([pos_slice[3 * i], pos_slice[3 * i + 1], pos_slice[3 * i + 2]]);
    }

    let num_slice = numbers.as_slice()?;
    let labels: Vec<u32> = num_slice.iter().map(|&z| z as u32).collect();

    let ctx_opt = _context.map(|c| c.borrow().inner.clone());
    let (ops, id) = py
        .detach(|| {
            let crystal_cell = Cell {
                lattice: lat_matrix,
                fractional: &frac_positions,
                labels: &labels,
            };
            let ops = match &ctx_opt {
                Some(ctx) => find_with_context(ctx, &crystal_cell, symprec)?,
                None => find(&crystal_cell, symprec)?,
            };
            let id = identify(&ops, &crystal_cell)?;
            Ok::<_, mandacaru_math::Error>((ops, id))
        })
        .map_err(error)?;

    let n_ops = ops.rotations.len();
    let mut rot_flat = Vec::with_capacity(n_ops * 9);
    for r in &ops.rotations {
        rot_flat.push(r[(0, 0)]);
        rot_flat.push(r[(0, 1)]);
        rot_flat.push(r[(0, 2)]);
        rot_flat.push(r[(1, 0)]);
        rot_flat.push(r[(1, 1)]);
        rot_flat.push(r[(1, 2)]);
        rot_flat.push(r[(2, 0)]);
        rot_flat.push(r[(2, 1)]);
        rot_flat.push(r[(2, 2)]);
    }

    let mut trans_flat = Vec::with_capacity(n_ops * 3);
    for t in &ops.translations {
        trans_flat.extend_from_slice(t);
    }

    let py_rotations = array(py, &[n_ops, 3, 3], rot_flat)?;
    let py_translations = array(py, &[n_ops, 3], trans_flat)?;

    let pg_symbol = mandacaru_periodic::space_group::catalog::lookup(id.number)
        .map(|g| g.point_group)
        .unwrap_or(ops.point_group.symbol);
    let dict = PyDict::new(py);
    dict.set_item("number", id.number)?;
    dict.set_item("international", id.symbol)?;
    dict.set_item("point_group", pg_symbol)?;
    dict.set_item("rotations", py_rotations)?;
    dict.set_item("translations", py_translations)?;
    dict.set_item("n_operations", n_ops)?;
    dict.set_item("n_pure_translations", ops.n_pure_translations)?;
    dict.set_item("symprec", symprec)?;
    dict.set_item("symprec_used", ops.tolerance_used)?;

    Ok(dict)
}

fn parse_moments<'py>(
    moments: Option<&Bound<'py, PyAny>>,
    vectors: Option<&Bound<'py, PyAny>>,
    n_atoms: usize,
) -> PyResult<(Option<Vec<[f64; 3]>>, bool)> {
    if let Some(obj) = vectors {
        if !obj.is_none() {
            let arr2 = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
            layout(&arr2)?;
            if arr2.shape() != [n_atoms, 3] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "moment_vectors array must have shape (N, 3)",
                ));
            }
            let s = arr2.as_slice()?;
            let vecs: Vec<[f64; 3]> = (0..n_atoms)
                .map(|i| [s[3 * i], s[3 * i + 1], s[3 * i + 2]])
                .collect();
            let nonzero = vecs.iter().flatten().any(|v| v.abs() > 1e-4);
            return Ok((Some(vecs), nonzero));
        }
    }
    let Some(obj) = moments else {
        return Ok((None, false));
    };
    if obj.is_none() {
        return Ok((None, false));
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        layout(&arr2)?;
        if arr2.shape() != [n_atoms, 3] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "moments array must have shape (N, 3)",
            ));
        }
        let s = arr2.as_slice()?;
        let vecs: Vec<[f64; 3]> = (0..n_atoms)
            .map(|i| [s[3 * i], s[3 * i + 1], s[3 * i + 2]])
            .collect();
        let nonzero = vecs.iter().flatten().any(|v| v.abs() > 1e-4);
        return Ok((Some(vecs), nonzero));
    }
    if let Ok(arr1) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        layout(&arr1)?;
        if arr1.shape() != [n_atoms] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "collinear moments array must have shape (N,)",
            ));
        }
        let s = arr1.as_slice()?;
        let vecs: Vec<[f64; 3]> = s.iter().map(|&mz| [0.0, 0.0, mz]).collect();
        let nonzero = vecs.iter().flatten().any(|v| v.abs() > 1e-4);
        return Ok((Some(vecs), nonzero));
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "moments must be a 1D (N,) or 2D (N, 3) float64 array",
    ))
}

/// The `[SYMMETRY]` block of a run on `geometry` (the native geometry, Bohr): the point or space
/// group, the magnetic group and the spin-orbit double group. The spin state is read from the
/// native result's record `raw` (`n_spins`, `num_particles`, `magnetization`), from `problem`'s
/// particle numbers when the run built one, and from the initial `moments` (collinear, `(N,)`)
/// or `moment_vectors` (`(N, 3)`); a crystal's k mesh is reduced when its setup kept symmetry
/// operations (`crystal`) or `periodic_symmetry` asked for it.
#[pyfunction]
#[pyo3(signature = (
    geometry,
    raw,
    problem,
    crystal,
    *,
    method,
    moments = None,
    moment_vectors = None,
    unrestricted = false,
    spin_orbit = false,
    periodic_symmetry = false,
    context = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn symmetry_log_fields<'py>(
    py: Python<'py>,
    geometry: PyRef<'py, crate::geometry::PyGeometry>,
    raw: &Bound<'py, PyDict>,
    problem: Option<PyRef<'py, crate::quantum::PyQuantumProblem>>,
    crystal: Option<PyRef<'py, crate::periodic::PyCrystal>>,
    method: &str,
    moments: Option<Bound<'py, PyAny>>,
    moment_vectors: Option<Bound<'py, PyAny>>,
    unrestricted: bool,
    spin_orbit: bool,
    periodic_symmetry: bool,
    context: Option<&Bound<'py, PyContext>>,
) -> PyResult<Bound<'py, PyDict>> {
    let geometry = &geometry.inner;
    let positions_bohr = geometry.positions().to_vec();
    let n_atoms = positions_bohr.len();
    let numbers_u8 = geometry.numbers().to_vec();
    let labels: Vec<u32> = numbers_u8.iter().map(|&z| u32::from(z)).collect();
    let item = |key: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(raw.get_item(key)?.filter(|value| !value.is_none()))
    };
    let spins: usize = match item("n_spins")? {
        Some(spins) => spins.extract()?,
        None => 1,
    };
    let num_particles: Option<[usize; 2]> = match &problem {
        Some(problem) => Some(problem.inner.encoding.particles),
        None => item("num_particles")?.map(|n| n.extract()).transpose()?,
    };
    let magnetization: Option<f64> = item("magnetization")?.map(|m| m.extract()).transpose()?;
    let kept_operations = crystal.as_ref().and_then(|c| {
        c.setup
            .as_ref()
            .and_then(|s| s.symmetry.as_ref().map(|sym| sym.len()))
    });
    let kmesh_reduced = kept_operations.is_some() || periodic_symmetry;
    let has_noncollinear = moment_vectors.as_ref().is_some_and(|v| !v.is_none());
    let (moment_vecs, moments_nonzero) =
        parse_moments(moments.as_ref(), moment_vectors.as_ref(), n_atoms)?;
    let is_ghf = method.eq_ignore_ascii_case("ghf");
    let spin_orbit = spin_orbit || is_ghf || has_noncollinear;
    let magnetic = unrestricted
        || spins > 1
        || num_particles.is_some_and(|[a, b]| a != b)
        || magnetization.is_some_and(|m| m.abs() > 1e-4)
        || moments_nonzero;
    let time_reversal = !(magnetic && spin_orbit);
    let is_periodic = geometry.pbc().iter().any(|&flag| flag);
    let lattice_rows = *geometry.cell();
    let ctx = match context {
        Some(c) => c.borrow().inner.clone(),
        None => mandacaru_math::Context::new(Some(1), usize::MAX).map_err(error)?,
    };

    let pairs = py
        .detach(|| {
            if is_periodic {
                return mandacaru_periodic::space_group::report::crystal_symmetry_fields(
                    &ctx,
                    lattice_rows,
                    &positions_bohr,
                    &labels,
                    moment_vecs.as_deref(),
                    magnetic,
                    spin_orbit,
                    time_reversal,
                    kmesh_reduced,
                    kept_operations,
                );
            }
            mandacaru_molecular::symmetry::molecular_symmetry_fields(
                &positions_bohr,
                &numbers_u8,
                moment_vecs.as_deref(),
                magnetic,
                spin_orbit,
            )
        })
        .map_err(error)?;

    let dict = PyDict::new(py);
    for (k, v) in pairs {
        dict.set_item(k, v)?;
    }
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crystal_symmetry, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry_log_fields, m)?)?;
    Ok(())
}
