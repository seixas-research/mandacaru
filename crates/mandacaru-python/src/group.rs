//! The process group of this interpreter: the ranks of the launch (`mpiexec`, a batch scheduler)
//! it belongs to.
//!
//! The ranks come from the launcher and from nothing else: no option of a calculation sets them.
//! A calculation joins the group when its resources are made ([`process_group`]); the first join
//! decides it for the process and every later one must agree with it.
//!
//! * A build **without** the `mpi` feature serves one process. Launched as part of a group of
//!   more ranks it raises, by name, naming the rebuild (`mandacaru_engine::ranks`): every rank
//!   would otherwise compute the same calculation.
//! * A build **with** the feature starts the MPI library once, at the first join, on the main
//!   thread of the interpreter, and ends it once at exit (`finish_group`, registered with
//!   `atexit` when the library starts). Every process a launcher started starts it, a launch of
//!   one rank included. A process the launcher did not start is a group of one and never
//!   touches the library.
//!
//! The worker threads of a rank, when the calculation names no count, are the automatic count of
//! a context under the group: `MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then the hardware
//! threads of the node divided by the ranks on it, which the library reports (so the ranks of a
//! node never ask for more workers than it has threads).
//!
//! The library is initialized at the funneled thread level: its calls come from the thread that
//! started it, which holds the rank handle in a thread-local slot. A calculation of a group of
//! more than one rank run from another thread raises.
//!
//! Only the rank 0 of a group writes: [`writes_output`] is the one predicate every file writer of
//! the bindings and the run log ask.

use crate::request::raise;
use mandacaru_communications::Ranks;
use mandacaru_engine::ranks::Launch;
use mandacaru_engine::RequestError;
use mandacaru_math::{Error, Result};
use pyo3::prelude::*;
use std::sync::{Mutex, OnceLock};

/// What the launch of this process turned out to be, fixed at the first join.
#[derive(Clone, Debug)]
struct Group {
    rank: usize,
    size: usize,
    /// The memory of the node the ranks share (the calculation's `memory_limit_bytes`).
    node_memory_bytes: usize,
    /// The worker threads of each rank: the count the calculation asked for, or the automatic
    /// count of a rank (`MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then its share of the
    /// node's hardware threads), the one every context of the calculation takes.
    threads_per_rank: usize,
    /// Whether this process started the MPI library, which it then ends at exit: any process a
    /// launcher started, a launch of one rank included.
    mpi: bool,
}

impl Group {
    /// A process with no peers, which never touches the library.
    fn alone(memory_limit_bytes: usize, threads: Option<usize>) -> Self {
        Self {
            rank: 0,
            size: 1,
            node_memory_bytes: memory_limit_bytes,
            threads_per_rank: threads.unwrap_or_else(mandacaru_math::default_threads),
            mpi: false,
        }
    }
}

/// The node memory of a calculation that sets no `memory_limit_bytes` (the context's default).
pub(crate) const DEFAULT_NODE_MEMORY_BYTES: usize = 34_359_738_368;

static GROUP: OnceLock<Group> = OnceLock::new();
/// Serializes the first join, so two threads cannot start the library twice.
static START: Mutex<()> = Mutex::new(());

fn environment() -> Launch {
    Launch::read(|name| std::env::var(name).ok())
}

/// The ranks of the launch this process belongs to: one when it is alone or has not joined.
pub(crate) fn size() -> usize {
    GROUP.get().map_or(1, |group| group.size)
}

/// This process's rank (zero when it is alone).
pub(crate) fn rank() -> usize {
    GROUP.get().map_or(0, |group| group.rank)
}

/// Whether this process writes files and the run log: the rank 0 of its group, or a process that
/// is alone. Every other rank writes nothing.
pub(crate) fn writes_output() -> bool {
    rank() == 0
}

/// The run log's `mpi` line (`[PERFORMANCE]`): the one place the fact is written.
pub(crate) fn description() -> String {
    match GROUP.get() {
        Some(group) if group.mpi => format!(
            "used (Open MPI, {} ranks, {} worker threads per rank)",
            group.size, group.threads_per_rank
        ),
        _ => "not used (single process, shared-memory scoped threads)".to_string(),
    }
}

/// Runs `work` on the group of this process: its ranks when it holds more than one, the whole
/// calculation when it is alone. Raises when the group's library is called from a thread other
/// than the one that started it.
pub(crate) fn with_ranks<T>(work: impl FnOnce(Ranks<'_>) -> Result<T>) -> Result<T> {
    if size() <= 1 {
        return work(Ranks::whole());
    }
    backend::with(work)
}

/// Refuses, by name, a route with no distributed version when this process belongs to a group of
/// more than one rank: its result would be computed on every rank alike.
pub(crate) fn require_alone(what: &str) -> Result<()> {
    if size() > 1 {
        return Err(Error::Unsupported(format!(
            "{what} is not run on a group of {} ranks: launch one process for it",
            size()
        )));
    }
    Ok(())
}

/// The space a quantum problem is built in: on a group of ranks the state is split into slices of
/// the whole `2^n` register, so the problem holds Pauli operators only (register-free), and the
/// sector and the symmetry sector, which are bases of determinants, are not available.
pub(crate) fn problem_space(
    register_free: bool,
    sector: bool,
    symmetry_sector: bool,
) -> Result<mandacaru_quantum::Space> {
    mandacaru_quantum::Space::requested(
        register_free_on_ranks(register_free, symmetry_sector)?,
        sector,
        symmetry_sector,
    )
}

/// The states the run log states a problem holds: the determinants of its particle-number sector
/// (`sector`) or the whole register, as a single process lists them. A problem split over ranks
/// holds no register, so the number is found without listing it, by the rule the sector's basis
/// is built with. A tapered register is refused on a group: its sector is the image of this one.
pub(crate) fn state_dimension<T: mandacaru_algebra::Scalar>(
    problem: &mandacaru_quantum::QuantumProblem<T>,
    sector: bool,
) -> Result<usize> {
    if size() == 1 {
        return Ok(problem.register("dimension")?.len());
    }
    if problem.taper.is_some() {
        return Err(Error::Unsupported(format!(
            "the dimension of a tapered register is not stated on a group of {} ranks",
            size()
        )));
    }
    if sector {
        return mandacaru_algebra::Basis::sector_dimension(&problem.encoding);
    }
    1usize
        .checked_shl(problem.n_qubits() as u32)
        .ok_or(Error::Overflow)
}

/// Whether a quantum problem is built register-free: on a group of ranks always (see
/// [`problem_space`]), and a symmetry sector is refused there.
pub(crate) fn register_free_on_ranks(register_free: bool, symmetry_sector: bool) -> Result<bool> {
    if size() > 1 && symmetry_sector {
        return Err(Error::Unsupported(format!(
            "the symmetry sector is a basis of determinants and is not run on a group of {} \
             ranks: the state is split into slices of the whole register",
            size()
        )));
    }
    Ok(register_free || size() > 1)
}

/// Joins the group (the first call decides it), as `memory_limit_bytes` of node memory and
/// `threads` workers per rank (`None`: the automatic count of a rank).
fn join(
    memory_limit_bytes: usize,
    threads: Option<usize>,
    main_thread: bool,
) -> std::result::Result<Group, RequestError> {
    // A build without the backend serves one process and keeps no group: the launcher's
    // environment is read at every call, so a launch is refused whenever it is made.
    if backend::AVAILABLE {
        if let Some(group) = GROUP.get() {
            return agree(group, memory_limit_bytes, threads);
        }
    }
    let _first = START
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if backend::AVAILABLE {
        if let Some(group) = GROUP.get() {
            return agree(group, memory_limit_bytes, threads);
        }
    }
    let launch = environment();
    let group = backend::start(&launch, memory_limit_bytes, threads, main_thread)?;
    if backend::AVAILABLE {
        return Ok(GROUP.get_or_init(|| group).clone());
    }
    Ok(group)
}

/// A later calculation must ask for the resources the group was started with: the library cannot
/// be started again, and its ranks' budgets are fixed. A calculation that asks for no thread count
/// takes the group's.
fn agree(
    group: &Group,
    memory_limit_bytes: usize,
    threads: Option<usize>,
) -> std::result::Result<Group, RequestError> {
    let threads_differ = threads.is_some_and(|asked| asked != group.threads_per_rank);
    if group.size > 1 && (group.node_memory_bytes != memory_limit_bytes || threads_differ) {
        return Err(RequestError::Value(format!(
            "this process belongs to a group of {} ranks started with memory_limit_bytes={} and \
             {} worker threads per rank; a calculation asked for memory_limit_bytes={} and {}: \
             the resources of a launch are fixed by its first calculation",
            group.size,
            group.node_memory_bytes,
            group.threads_per_rank,
            memory_limit_bytes,
            threads.map_or_else(
                || format!("the automatic {} worker threads", group.threads_per_rank),
                |asked| format!("{asked} worker threads")
            )
        )));
    }
    Ok(group.clone())
}

#[cfg(feature = "mpi")]
mod backend {
    use super::*;
    use mandacaru_communications::{Mpi, MpiRank, Transport};
    use std::cell::RefCell;

    thread_local! {
        /// This rank's handle, on the thread that started the library.
        static HANDLE: RefCell<Option<MpiRank>> = const { RefCell::new(None) };
    }

    pub(super) fn start(
        launch: &Launch,
        memory_limit_bytes: usize,
        threads: Option<usize>,
        main_thread: bool,
    ) -> std::result::Result<Group, RequestError> {
        // A process the launcher did not start has no peers: it never touches the library. One
        // it started, a launch of one rank included, starts the library and ends it at exit.
        if launch.source.is_none() {
            return Ok(Group::alone(memory_limit_bytes, threads));
        }
        if !main_thread {
            return Err(RequestError::Engine(Error::Unsupported(
                "the MPI group of this process is started by its main thread (the library is \
                 initialized there and finalized at exit): run the first calculation from the \
                 main thread"
                    .into(),
            )));
        }
        let mpi = Mpi::new(memory_limit_bytes);
        let rank = match threads {
            Some(threads) => mpi.with_threads_per_rank(threads),
            None => mpi.with_automatic_threads(),
        }
        .start()?;
        let group = Group {
            rank: rank.rank(),
            size: rank.size(),
            node_memory_bytes: memory_limit_bytes,
            threads_per_rank: rank.threads_per_rank(),
            mpi: true,
        };
        HANDLE.with(|handle| *handle.borrow_mut() = Some(rank));
        Ok(group)
    }

    pub(super) fn with<T>(work: impl FnOnce(Ranks<'_>) -> Result<T>) -> Result<T> {
        HANDLE.with(|handle| match handle.borrow().as_ref() {
            Some(rank) => work(Ranks::on(rank)),
            None => Err(Error::Unsupported(
                "this calculation runs on a group of ranks, and the group belongs to the thread \
                 that started it: run it from the main thread"
                    .into(),
            )),
        })
    }

    /// Ends the whole group with `why`; the process exits when this thread holds no handle.
    pub(super) fn abort(why: &str) -> ! {
        HANDLE.with(|handle| {
            if let Some(rank) = handle.borrow().as_ref() {
                rank.abort(why)
            }
        });
        std::process::exit(1)
    }

    /// Whether this thread holds the library's handle, for the finish at exit.
    pub(super) fn finish() -> Result<()> {
        match HANDLE.with(|handle| handle.borrow_mut().take()) {
            Some(rank) => rank.finish(),
            None => Ok(()),
        }
    }

    pub(super) const AVAILABLE: bool = true;
}

#[cfg(not(feature = "mpi"))]
mod backend {
    use super::*;
    use mandacaru_engine::ranks::refuse_unserved_launch;

    pub(super) fn start(
        launch: &Launch,
        memory_limit_bytes: usize,
        threads: Option<usize>,
        _main_thread: bool,
    ) -> std::result::Result<Group, RequestError> {
        refuse_unserved_launch(launch)?;
        Ok(Group::alone(memory_limit_bytes, threads))
    }

    pub(super) fn with<T>(_work: impl FnOnce(Ranks<'_>) -> Result<T>) -> Result<T> {
        Err(Error::Unsupported(
            "this build of Mandacaru has no MPI backend, so it has no group of ranks".into(),
        ))
    }

    pub(super) fn finish() -> Result<()> {
        Ok(())
    }

    /// No group starts in this build, so no hook that calls this is ever installed.
    pub(super) fn abort(_why: &str) -> ! {
        std::process::exit(1)
    }

    pub(super) const AVAILABLE: bool = false;
}

/// Whether this build has the MPI backend.
pub(crate) const MPI_AVAILABLE: bool = backend::AVAILABLE;

/// The group a calculation runs on.
#[pyclass(name = "ProcessGroup", module = "mandacaru._native", frozen)]
pub struct PyProcessGroup {
    rank: usize,
    size: usize,
}

#[pymethods]
impl PyProcessGroup {
    /// This process's rank in its launch (0 when alone).
    #[getter]
    fn rank(&self) -> usize {
        self.rank
    }

    /// The ranks of the launch (1 when alone).
    #[getter]
    fn size(&self) -> usize {
        self.size
    }

    /// Whether this rank writes files and the run log (only the rank 0 does).
    #[getter]
    fn writes_output(&self) -> bool {
        self.rank == 0
    }

    fn __repr__(&self) -> String {
        format!("ProcessGroup(rank={}, size={})", self.rank, self.size)
    }
}

/// Joins the process group for a calculation with `memory_limit_bytes` of node memory and
/// `threads` workers per rank (`None`: the automatic count of a rank). Raises when the process
/// was launched as part of a group this build cannot serve, or when an earlier calculation
/// started the group with other resources.
#[pyfunction]
#[pyo3(signature = (memory_limit_bytes, threads=None))]
pub(crate) fn process_group(
    py: Python<'_>,
    memory_limit_bytes: usize,
    threads: Option<usize>,
) -> PyResult<PyProcessGroup> {
    join_group(py, memory_limit_bytes, threads)
}

/// The join a calculation makes when its session is created (`process_group`).
pub(crate) fn join_group(
    py: Python<'_>,
    memory_limit_bytes: usize,
    threads: Option<usize>,
) -> PyResult<PyProcessGroup> {
    let main_thread = {
        let threading = py.import("threading")?;
        threading
            .call_method0("current_thread")?
            .is(&threading.call_method0("main_thread")?)
    };
    let first = GROUP.get().is_none();
    let group = join(memory_limit_bytes, threads, main_thread).map_err(raise)?;
    if first && group.mpi {
        // The library is initialized, so it is finalized at exit, a launch of one rank too (the
        // launcher reports a process that exits without it as failed).
        py.import("atexit")?
            .call_method1("register", (wrap_pyfunction!(finish_group, py)?,))?;
    }
    if first && group.size > 1 {
        // An exception no code caught ends one rank while its peers may wait for it in a
        // collective, and a finalize at exit would wait for them in turn: the whole group ends.
        py.import("sys")?
            .setattr("excepthook", wrap_pyfunction!(abort_on_exception, py)?)?;
    }
    Ok(PyProcessGroup {
        rank: group.rank,
        size: group.size,
    })
}

/// The interpreter's hook for an uncaught exception on a group of ranks: the traceback is
/// printed as usual, then the whole group is aborted (a rank that failed alone must not leave its
/// peers waiting for it).
#[pyfunction]
pub(crate) fn abort_on_exception(
    py: Python<'_>,
    kind: Bound<'_, PyAny>,
    value: Bound<'_, PyAny>,
    trace: Bound<'_, PyAny>,
) -> PyResult<()> {
    py.import("sys")?
        .getattr("__excepthook__")?
        .call1((kind, value, trace))?;
    backend::abort("an uncaught exception ended this rank")
}

/// Ends the library at exit (registered when the process starts it, a launch of one rank
/// included); a no-op for a process that is alone.
#[pyfunction]
pub(crate) fn finish_group() -> PyResult<()> {
    backend::finish().map_err(crate::error)
}

/// Whether this process writes files and the run log.
#[pyfunction(name = "writes_output")]
pub(crate) fn py_writes_output() -> bool {
    writes_output()
}

/// The `mpi` line of the run log's `[PERFORMANCE]` block.
#[pyfunction(name = "group_description")]
pub(crate) fn py_description() -> String {
    description()
}
