//! Binding of the task farm's split of the machine (`mandacaru_math::farm`). Python builds each
//! task's command; the cores and the memory are shared out here.
use crate::arrays::error;
use mandacaru_math::farm::{self, TaskDemand};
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
