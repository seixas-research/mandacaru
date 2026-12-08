//! Binding of the task farm's split of the machine (`mandacaru_math::farm`). Python builds each
//! task's command; the cores and the memory are shared out here.
use crate::arrays::error;
use mandacaru_math::farm::{self, TaskDemand};
use mandacaru_math::scan;
use pyo3::prelude::*;

/// `(workers, threads, memory_mb, cores, node_memory_mb)` of a farm of `tasks`, each
/// `(label, memory_mb or None, processor counts)`, on this machine (`farm::farm_layout`); a
/// layout that cannot be served raises `ValueError` naming the option that fixes it.
#[pyfunction]
#[pyo3(signature = (tasks, workers, threads = None, node_memory_mb = None))]
pub fn farm_layout(
    tasks: Vec<(String, Option<i64>, Vec<i64>)>,
    workers: i64,
    threads: Option<i64>,
    node_memory_mb: Option<i64>,
) -> PyResult<(usize, usize, u64, usize, u64)> {
    let demands: Vec<TaskDemand> = tasks
        .into_iter()
        .map(|(label, memory_mb, counts)| TaskDemand {
            label,
            memory_mb,
            counts,
        })
        .collect();
    let layout = farm::farm_layout(
        mandacaru_math::hardware_threads(),
        farm::installed_memory_mb(),
        &demands,
        workers,
        threads,
        node_memory_mb,
    )
    .map_err(error)?;
    Ok((
        layout.workers,
        layout.threads,
        layout.memory_mb,
        layout.cores,
        layout.node_memory_mb,
    ))
}

/// The points of a scan range, both ends included (`scan::range_points`).
#[pyfunction]
pub fn scan_range(start: f64, stop: f64, count: i64) -> PyResult<Vec<f64>> {
    scan::range_points(start, stop, count).map_err(error)
}

/// The positions of every point of a bond scan (`scan::bond_scan`): `atoms` is the pair whose
/// distance takes each value of `distances`, `moving` the atoms translated with the second.
#[pyfunction]
pub fn scan_bond(
    positions: Vec<[f64; 3]>,
    atoms: [i64; 2],
    moving: Vec<i64>,
    distances: Vec<f64>,
) -> PyResult<Vec<Vec<[f64; 3]>>> {
    scan::bond_scan(&positions, atoms, &moving, &distances).map_err(error)
}

/// The `(cell, positions)` of every point of an equation-of-state scan (`scan::cell_scan`).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn scan_cell(
    cell: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    scales: Vec<f64>,
) -> PyResult<Vec<([[f64; 3]; 3], Vec<[f64; 3]>)>> {
    scan::cell_scan(&cell, &positions, &scales).map_err(error)
}

/// The `6 N` displacements of a geometry (`scan::displacement_scan`): `(atom, axis, sign,
/// positions)` for each atom moved by plus and minus `step` along x, y and z.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn scan_displacements(
    positions: Vec<[f64; 3]>,
    step: f64,
) -> PyResult<Vec<(usize, usize, i64, Vec<[f64; 3]>)>> {
    let set = scan::displacement_scan(&positions, step).map_err(error)?;
    Ok(set
        .into_iter()
        .map(|d| (d.atom, d.axis, i64::from(d.sign), d.positions))
        .collect())
}
