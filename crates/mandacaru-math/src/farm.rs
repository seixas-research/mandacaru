//! The split of one machine between the concurrent tasks of a task farm (one process each): how
//! many threads each worker gets and how much memory each task may ask for. A layout that cannot
//! be served is refused by name before anything starts.
use crate::{invalid, Result};

/// What one task of a farm asks of its worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskDemand {
    /// How the task is named in a refusal.
    pub label: String,
    /// The memory the task asks for in MiB; `None` takes an equal share of the node.
    pub memory_mb: Option<i64>,
    /// The counts of its processor layout (`kpts`, `bands`, `threads`); a count below one is one.
    pub counts: Vec<i64>,
}

/// How many tasks run at once and what each one is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FarmLayout {
    pub workers: usize,
    pub threads: usize,
    /// The memory in MiB of a task that asks for none: an equal share of the node.
    pub memory_mb: u64,
    pub cores: usize,
    pub node_memory_mb: u64,
}

/// The memory installed in this machine in MiB, `None` where the platform does not say.
pub fn installed_memory_mb() -> Option<u64> {
    mandacaru_kernels::heap::installed_memory_bytes().map(|bytes| bytes / (1 << 20))
}

/// Shares `cores` hardware threads and `node_memory_mb` of memory (`installed_mb` when `None`)
/// between `workers` concurrent tasks of `tasks`.
///
/// Each worker runs `threads` threads (the cores divided by the workers unless given), so
/// `workers x threads` never exceeds the cores, and no more workers start than there are tasks.
/// A task without memory gets an equal share of the node; the memory of the `workers` largest
/// tasks must fit in the node. A task whose layout needs more processors than a worker has is
/// refused. Each refusal names the option that fixes it.
pub fn farm_layout(
    cores: usize,
    installed_mb: Option<u64>,
    tasks: &[TaskDemand],
    workers: i64,
    threads: Option<i64>,
    node_memory_mb: Option<i64>,
) -> Result<FarmLayout> {
    if workers < 1 {
        return Err(invalid(format!(
            "--workers must be at least 1, got {workers}"
        )));
    }
    let workers = usize::try_from(workers).unwrap_or(usize::MAX);
    if workers > cores {
        return Err(invalid(format!(
            "--workers {workers} exceeds the {cores} cores of this machine: a worker needs at \
             least one thread"
        )));
    }
    let workers = workers.min(tasks.len());
    let threads = match threads {
        None => (cores / workers.max(1)).max(1),
        Some(count) if count < 1 => {
            return Err(invalid(format!(
                "--threads must be at least 1, got {count}"
            )));
        }
        Some(count) => {
            let count = usize::try_from(count).unwrap_or(usize::MAX);
            match workers.checked_mul(count) {
                Some(total) if total <= cores => count,
                _ => {
                    let total = workers
                        .checked_mul(count)
                        .map_or_else(|| "more than".to_string(), |t| t.to_string());
                    return Err(invalid(format!(
                        "{workers} workers x {count} threads = {total} threads exceed the \
                         {cores} cores of this machine"
                    )));
                }
            }
        }
    };
    let node = match node_memory_mb {
        Some(mb) if mb < 1 => {
            return Err(invalid(format!(
                "--node-memory-mb must be positive, got {mb}"
            )));
        }
        Some(mb) => mb as u64,
        None => installed_mb
            .ok_or_else(|| invalid("cannot read the machine's memory; pass --node-memory-mb"))?,
    };
    let share = (node / workers.max(1) as u64).max(1);
    let mut budgets = Vec::with_capacity(tasks.len());
    for task in tasks {
        let width = task
            .counts
            .iter()
            .try_fold(1u64, |width, &count| width.checked_mul(count.max(1) as u64))
            .unwrap_or(u64::MAX);
        if width > threads as u64 {
            return Err(invalid(format!(
                "{}: parallelization asks for {width} processors but each worker has {threads} \
                 threads",
                task.label
            )));
        }
        budgets.push(match task.memory_mb {
            Some(mb) if mb < 1 => {
                return Err(invalid(format!(
                    "{}: memory_mb must be positive, got {mb}",
                    task.label
                )));
            }
            Some(mb) => mb as u64,
            None => share,
        });
    }
    budgets.sort_unstable_by(|a, b| b.cmp(a));
    let needed = budgets
        .iter()
        .take(workers)
        .try_fold(0u64, |sum, &mb| sum.checked_add(mb))
        .unwrap_or(u64::MAX);
    if needed > node {
        return Err(invalid(format!(
            "{workers} concurrent tasks need up to {needed} MiB (their memory_mb, the largest \
             first) but the node has {node} MiB: lower memory_mb or --workers, or pass \
             --node-memory-mb"
        )));
    }
    Ok(FarmLayout {
        workers,
        threads,
        memory_mb: share,
        cores,
        node_memory_mb: node,
    })
}
