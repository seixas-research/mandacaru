use crate::{archive::ScratchDir, product, Error, Result, WorkerStats};
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Process-wide interrupt flag flipped from an async-signal-safe SIGINT handler while native
/// work runs detached from the Python GIL. Checked with a single relaxed atomic load in hot loops.
static GLOBAL_CANCEL: AtomicBool = AtomicBool::new(false);

/// Set or clear the process-wide interrupt flag (safe to call from a POSIX signal handler).
pub fn set_global_cancel(cancelled: bool) {
    GLOBAL_CANCEL.store(cancelled, Ordering::Relaxed);
}

/// Whether the process-wide interrupt flag is currently set.
#[inline]
pub fn is_globally_cancelled() -> bool {
    GLOBAL_CANCEL.load(Ordering::Relaxed)
}
// Which contexts a thread runs for, with the width it runs at and whether it is a lane of a
// parallel region, are the runtime's scopes (`mandacaru_kernels::runtime::enter_scope`): a
// kernel's own scoped workers inherit them, so they see their parent's share, not the
// processor count, and re-enter the context instead of waiting for it.
use mandacaru_kernels::runtime::{as_worker, enter_scope, scope_of, Executor};

/// How a calculation's processors are arranged: `kpts` groups of k-point (and spin channel)
/// tasks, each split into `bands` groups of states, each running its kernels on `threads`
/// workers. The processor count is the product. A level a calculation does not have leaves its
/// processors to the levels below it: outside a k-point region every kernel runs on all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub kpts: usize,
    pub bands: usize,
    pub threads: usize,
}
impl Layout {
    /// The processor count, `kpts * bands * threads`.
    pub fn workers(&self) -> usize {
        self.kpts * self.bands * self.threads
    }
}

/// The level of a [`Layout`] a parallel region distributes over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Independent k-point and spin-channel tasks: `kpts` lanes.
    Kpts,
    /// Independent states inside one task: `bands` lanes.
    Bands,
    /// Independent pieces of one kernel (grid ranges): one lane per worker of the region.
    Threads,
}
impl Level {
    fn name(self) -> &'static str {
        match self {
            Self::Kpts => "kpts",
            Self::Bands => "bands",
            Self::Threads => "threads",
        }
    }
}

/// Size (bytes) at which a calculation's bulk arrays (Bloch orbital stacks, the mixing history,
/// the band matrices of a finished run) leave memory for the scratch folder when the caller sets
/// no threshold of its own.
pub const DEFAULT_OFFLOAD_BYTES: usize = 8 << 20;

#[derive(Debug)]
struct Memory {
    limit: usize,
    offload: usize,
    /// Bytes ever written to the scratch folder by this context's archives.
    archived: AtomicUsize,
    used: AtomicUsize,
    peak: AtomicUsize,
    /// The holders of memory kept only to be reused ([`Reclaim`]), asked to give it back when a
    /// reservation would not fit.
    reclaimable: Mutex<Vec<std::sync::Weak<dyn Reclaim>>>,
    /// The part of `used` the holders keep for reuse ([`Reservation::make_reclaimable`]).
    reclaimable_bytes: AtomicUsize,
}

impl Memory {
    /// Asks every holder to give back what it keeps for reuse; the bytes released. The holders
    /// are asked outside the registry's lock.
    fn reclaim(&self) -> usize {
        // Holders give back only what they marked reclaimable: with nothing marked there is
        // nothing to ask for, and a refused reserve allocates nothing while no reservation is
        // marked.
        if self.reclaimable_bytes.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let holders: Vec<Arc<dyn Reclaim>> = {
            let Ok(mut registered) = self.reclaimable.lock() else {
                return 0;
            };
            registered.retain(|holder| holder.strong_count() > 0);
            registered
                .iter()
                .filter_map(std::sync::Weak::upgrade)
                .collect()
        };
        holders.iter().map(|holder| holder.reclaim()).sum()
    }
}

/// Memory a holder keeps only to reuse it later (a result held for the next call that asks for
/// the same thing): its reservation is the holder's own, and the context takes it back, through
/// [`Reclaim::reclaim`], when another reservation would not fit, so that keeping it never makes
/// a call that fits without it fail. `reclaim` is called from whichever thread is reserving,
/// holding none of the context's locks. Holders are asked only while some reservation is marked
/// ([`Context::memory_reclaimable`] above zero): a context with nothing marked asks none of them,
/// so a holder that is enrolled with nothing marked is never called, and what it holds
/// unmarked is never taken back.
///
/// The guarantee is the holder's: the context counts as free ([`Context::memory_used`],
/// [`Context::free_budget_bytes`], [`Context::check_lanes`]) every byte of a reservation marked
/// [`Reservation::make_reclaimable`], so a holder must give back, from the moment it marks one,
/// everything it marked. A holder that never holds its lock across a reservation waits for the
/// lock and keeps that promise. A holder whose lock may be held by the very thread that is
/// reserving must use `try_lock` and give back nothing when it is busy; it keeps the promise only
/// when it is not busy, and a reservation that relied on its bytes is then refused as before
/// (`Error::Budget`), never served wrongly.
pub trait Reclaim: Send + Sync {
    /// Gives back what can be given back now and returns the bytes released (0 when none).
    fn reclaim(&self) -> usize;
}

/// A shared, calculation-scoped allocation budget, independent of Python.
#[derive(Clone, Debug)]
pub struct Context {
    layout: Layout,
    /// The `auto` layout: the processors, `kpts = bands = 1` in `layout`, spread over the
    /// k-point tasks of each region (see [`Context::with_auto_layout`]).
    auto: bool,
    /// Whether the kernels may run on the system device ([`Context::device`]).
    device: bool,
    /// The device kernels this calculation has run ([`Context::device_report`]).
    device_use: Arc<crate::device::DeviceUse>,
    memory: Arc<Memory>,
    workers: Arc<WorkerStats>,
    execution: Arc<Mutex<()>>,
    scratch: Arc<ScratchDir>,
    /// The persistent worker pool of the threaded kernels, built on first use ([`Context::pool`]).
    pool: Arc<std::sync::OnceLock<Option<rayon::ThreadPool>>>,
    /// The pool as the executor the kernels' regions run on ([`Context::run`] hands it down).
    executor: Arc<PoolExecutor>,
    /// The exclusive wall time of the stages the calculation has timed ([`Context::stage`]).
    stages: Arc<crate::stages::StageClock>,
    /// Where the solvers' completed rows go ([`Context::report`]); shared by every clone.
    progress: crate::progress::ProgressSlot,
    /// Per-context cancellation flag, checked alongside [`GLOBAL_CANCEL`] in hot loops.
    cancel: Arc<AtomicBool>,
}

/// The pool of one worker per processor of a layout, with the threads named and sized as the
/// calculation's kernels expect.
fn build_pool(workers: usize) -> Option<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .stack_size(8 * 1024 * 1024)
        .thread_name(|i| format!("mandacaru-worker-{i}"))
        .build()
        .ok()
}

/// A context's persistent pool as the [`Executor`] of the kernels' regions: the grid kernels, the
/// FFT stripes and the per-atom regions run their tasks on the pool's threads, never more than
/// its width at a time and with no thread started per call. Each task runs as one counted
/// worker with a width of one, in the lane scope of its context: a region it opens runs on its
/// own thread (no executor), and a call back into the context re-enters it instead of waiting
/// for the calculation the driving thread holds.
#[derive(Debug)]
struct PoolExecutor {
    id: usize,
    workers: usize,
    pool: Arc<std::sync::OnceLock<Option<rayon::ThreadPool>>>,
    stats: Arc<WorkerStats>,
}
// SAFETY: `run` returns only after every task has ended. Either it runs the tasks one after
// another on the calling thread, or `pool.install` blocks the caller until the parallel
// iterator has finished every task, and a panic of a task resumes on the caller only after the
// others have ended (rayon joins all the pieces of an iterator before it unwinds).
unsafe impl Executor for PoolExecutor {
    fn run(&self, count: usize, task: &(dyn Fn(usize) + Sync)) {
        use rayon::prelude::*;
        let Some(pool) = self.pool.get_or_init(|| build_pool(self.workers)).as_ref() else {
            (0..count).for_each(task);
            return;
        };
        pool.install(|| {
            (0..count).into_par_iter().for_each(|i| {
                let _lane = enter_scope(self.id, 1, true);
                as_worker(1, self.stats.clone(), || task(i));
            });
        });
    }
}

#[derive(Debug)]
pub struct Reservation {
    memory: Arc<Memory>,
    bytes: usize,
    /// Held by a [`Reclaim`] holder ([`Reservation::make_reclaimable`]): counted as free by
    /// [`Context::memory_used`] and [`Context::free_budget_bytes`], since the context takes it
    /// back when a reservation needs it.
    reclaimable: bool,
}
impl Reservation {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// Marks these bytes as kept only for reuse, so that the context counts them as free
    /// ([`Context::memory_used`], [`Context::free_budget_bytes`], [`Context::check_lanes`]) and
    /// takes them back when a reservation would not fit. Call it only once the reservation is in
    /// the hands of an enrolled [`Reclaim`] holder that gives it up in `reclaim` (a holder that
    /// marks it under its own lock cannot be asked before it holds it): a byte counted free that
    /// no holder can give back would let a region be sized for memory that is not there. The
    /// bytes count as used until this returns, never the other way round.
    pub fn make_reclaimable(&mut self) {
        if !self.reclaimable {
            self.reclaimable = true;
            // After `used` rose, and `memory_used` reads the two consistently: never more free
            // than there is.
            self.memory
                .reclaimable_bytes
                .fetch_add(self.bytes, Ordering::AcqRel);
        }
    }
    /// The reverse of [`Reservation::make_reclaimable`]: the bytes count as used again, for a
    /// holder that hands what it kept to a user. The bytes count as used before this returns
    /// being free, never the other way round.
    pub fn make_reserved(&mut self) {
        if self.reclaimable {
            self.reclaimable = false;
            self.memory
                .reclaimable_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
    /// Release unused workspace capacity while continuously accounting for
    /// storage retained by a result. This operation cannot grow a reservation.
    pub fn shrink_to(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.bytes {
            return Err(Error::Invalid(
                "cannot grow a memory reservation with shrink_to".into(),
            ));
        }
        // The reclaimable count falls before the total does, so a reader never sees more free
        // than there is (`Context::memory_used` rereads until the two agree).
        if self.reclaimable {
            self.memory
                .reclaimable_bytes
                .fetch_sub(self.bytes - bytes, Ordering::AcqRel);
        }
        self.memory
            .used
            .fetch_sub(self.bytes - bytes, Ordering::AcqRel);
        self.bytes = bytes;
        Ok(())
    }
    /// Takes `other`'s bytes into this reservation, which then holds both (a store that grows in
    /// steps reserves each step before it allocates it and keeps one reservation for the whole).
    /// The two must belong to one context, or the call is refused (an error, not a panic) and
    /// `other`, consumed by the call, gives its bytes back to its own context; the bytes keep this
    /// reservation's reclaimable mark.
    pub fn absorb(&mut self, mut other: Reservation) -> Result<()> {
        if !Arc::ptr_eq(&self.memory, &other.memory) {
            return Err(Error::Invalid(
                "reservations of two contexts cannot be absorbed into one".into(),
            ));
        }
        let bytes = std::mem::take(&mut other.bytes);
        if other.reclaimable {
            self.memory
                .reclaimable_bytes
                .fetch_sub(bytes, Ordering::AcqRel);
        }
        if self.reclaimable {
            self.memory
                .reclaimable_bytes
                .fetch_add(bytes, Ordering::AcqRel);
        }
        self.bytes += bytes;
        Ok(())
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if self.reclaimable {
            self.memory
                .reclaimable_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
        self.memory.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Rust-owned storage. Its budget reservation outlives the creating context.
#[derive(Debug)]
pub struct Buffer<T> {
    data: Storage<T>,
    _reservation: Arc<Reservation>,
}
/// Owned by its buffer, or shared read-only by every handle made by [`Buffer::share_handle`].
#[derive(Debug)]
enum Storage<T> {
    Owned(Vec<T>),
    Shared(Arc<Vec<T>>),
}
impl<T> Buffer<T> {
    pub fn as_slice(&self) -> &[T] {
        match &self.data {
            Storage::Owned(values) => values,
            Storage::Shared(values) => values,
        }
    }
    /// The entries to write. A buffer made shareable ([`Buffer::make_shareable`]) is read-only:
    /// writing to one is a bug of the caller, and raises.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.data {
            Storage::Owned(values) => values,
            Storage::Shared(_) => panic!("a shared buffer is read-only"),
        }
    }
    /// Marks the buffer's bytes as kept only for reuse (`on`, [`Reservation::make_reclaimable`])
    /// or as in use again, and returns the bytes whose mark changed. A buffer whose charge is
    /// shared with another handle is left as it is (0): its bytes are not this holder's to give.
    pub fn set_reclaimable(&mut self, on: bool) -> usize {
        match Arc::get_mut(&mut self._reservation) {
            Some(reservation) if reservation.reclaimable != on => {
                if on {
                    reservation.make_reclaimable();
                } else {
                    reservation.make_reserved();
                }
                reservation.bytes
            }
            _ => 0,
        }
    }
    /// Makes the storage shareable: read-only from here on, so that [`Buffer::share_handle`]
    /// can hand out other handles on it. The bytes stay charged once.
    pub fn make_shareable(&mut self) {
        if let Storage::Owned(values) = &mut self.data {
            self.data = Storage::Shared(Arc::new(std::mem::take(values)));
        }
    }
    /// Another handle on the same storage and the same budget charge, nothing copied, or `None`
    /// for a buffer not made shareable. The storage is released, and its bytes returned to the
    /// budget, when the last handle goes.
    pub fn share_handle(&self) -> Option<Self> {
        match &self.data {
            Storage::Shared(values) => Some(Self {
                data: Storage::Shared(values.clone()),
                _reservation: self._reservation.clone(),
            }),
            Storage::Owned(_) => None,
        }
    }
    /// The storage and its budget reservation, separated so the storage can
    /// move into an owner (an array handed to Python) without a copy while
    /// the caller keeps the bytes charged for as long as it holds the guard.
    /// A shareable buffer cannot be taken apart.
    pub fn into_parts(self) -> (Vec<T>, Reservation) {
        match (self.data, Arc::try_unwrap(self._reservation)) {
            (Storage::Owned(values), Ok(reservation)) => (values, reservation),
            _ => panic!("a shared buffer cannot be taken apart"),
        }
    }
}

/// Storage whose capacity is laid out in virtual memory at once but charged to the budget as it
/// is written: the zero pages are mapped, not touched, so only what the owner writes is resident
/// (a factorization that does not know its rank in advance addresses a row per pair of the
/// largest rank it could reach and fills the rows' first entries). [`Lazy::charge`] makes the
/// bytes about to be written part of the reservation, [`Lazy::finish`] returns the first
/// `len` entries as a [`Buffer`] with exactly the bytes charged.
pub struct Lazy<T> {
    context: Context,
    data: Vec<T>,
    reservation: Reservation,
}
impl<T> Lazy<T> {
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
    /// Charges `entries` more entries to the budget (the caller writes them next).
    pub fn charge(&mut self, entries: usize) -> Result<()> {
        let mut grown = self.context.reserve(product(&[entries, size_of::<T>()])?)?;
        self.reservation.bytes += std::mem::take(&mut grown.bytes);
        Ok(())
    }
    /// The first `len` entries, with the capacity beyond them released; the charge is cut to
    /// `len` entries.
    pub fn finish(mut self, len: usize) -> Result<Buffer<T>> {
        self.data.truncate(len);
        self.data.shrink_to_fit();
        self.reservation
            .shrink_to(product(&[len, size_of::<T>()])?)?;
        Ok(Buffer {
            data: Storage::Owned(self.data),
            _reservation: Arc::new(self.reservation),
        })
    }
}

/// The worker count a context takes when none is requested: `MANDACARU_NUM_THREADS`, then
/// `OMP_NUM_THREADS`, then the parallelism the operating system offers this process divided by
/// the ranks of a launch that share this node ([`share_node_threads`]).
pub fn default_threads() -> usize {
    mandacaru_kernels::runtime::thread_count()
}

/// Records that `ranks` ranks of a launch run on this node: the automatic worker count of each
/// is then its share of the node's hardware threads, not all of them. Called once by the group
/// that starts the ranks, before any context takes the automatic count.
pub fn share_node_threads(ranks: usize) {
    mandacaru_kernels::runtime::share_node(ranks);
}

/// The hardware threads this process may run on, whatever the environment asks for: the width at
/// which a dense product over a grid still gains from more threads.
pub fn hardware_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// The workers each of `workers` concurrent jobs may use: the hardware threads shared out, at
/// least one. Without it every job opens a pool as wide as the machine (seven jobs ran 48 threads
/// each on 12 cores and built a library at a quarter of its speed).
pub fn worker_threads(workers: usize) -> usize {
    (hardware_threads() / workers.max(1)).max(1)
}

impl Context {
    pub fn new(threads: Option<usize>, memory_bytes: usize) -> Result<Self> {
        Self::with_offload(threads, memory_bytes, DEFAULT_OFFLOAD_BYTES)
    }
    /// A context whose bulk arrays of at least `offload_bytes` live on disk (`0`: every one does;
    /// `usize::MAX`: none does, short of the memory-limit rule of [`Context::offloads`]).
    pub fn with_offload(
        threads: Option<usize>,
        memory_bytes: usize,
        offload_bytes: usize,
    ) -> Result<Self> {
        Self::with_offload_and_scratch(threads, memory_bytes, offload_bytes, None)
    }
    /// Select the parent directory for this context's private scratch folder.
    pub fn with_offload_and_scratch(
        threads: Option<usize>,
        memory_bytes: usize,
        offload_bytes: usize,
        scratch_parent: Option<std::path::PathBuf>,
    ) -> Result<Self> {
        let threads = threads.unwrap_or_else(default_threads);
        if threads == 0 || threads > mandacaru_kernels::runtime::MAX_THREADS {
            return Err(Error::Invalid("threads must be in 1..1024".into()));
        }
        if memory_bytes == 0 || memory_bytes > isize::MAX as usize {
            return Err(Error::Invalid(
                "memory budget must be positive and addressable".into(),
            ));
        }
        let workers: Arc<WorkerStats> = Arc::default();
        let execution: Arc<Mutex<()>> = Arc::default();
        let pool: Arc<std::sync::OnceLock<Option<rayon::ThreadPool>>> = Arc::default();
        Ok(Self {
            layout: Layout {
                kpts: 1,
                bands: 1,
                threads,
            },
            auto: false,
            device: true,
            device_use: Arc::default(),
            memory: Arc::new(Memory {
                limit: memory_bytes,
                offload: offload_bytes,
                archived: AtomicUsize::new(0),
                used: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                reclaimable: Mutex::new(Vec::new()),
                reclaimable_bytes: AtomicUsize::new(0),
            }),
            executor: Arc::new(PoolExecutor {
                id: Arc::as_ptr(&execution) as usize,
                workers: threads,
                pool: pool.clone(),
                stats: workers.clone(),
            }),
            workers,
            execution,
            scratch: Arc::new(ScratchDir::with_base(scratch_parent)),
            pool,
            stages: Arc::default(),
            progress: crate::progress::ProgressSlot::default(),
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }
    /// This context with the device off: every kernel, float32 and float64, runs on the host. A
    /// calculation that must give the same bits on a machine without a device asks for it.
    pub fn without_device(mut self) -> Self {
        self.device = false;
        self
    }
    /// The system device the kernels of large shapes run on (CUDA on Linux, float32 and float64;
    /// Metal on Apple silicon, float32), or `None` on a machine without one or in a context [`without_device`](Self::without_device).
    /// It is opened on the first call in the process.
    pub fn device(&self) -> Option<&'static mandacaru_gpu::Device> {
        if self.device {
            mandacaru_gpu::Device::system()
        } else {
            None
        }
    }
    /// The name of [`Context::device`].
    pub fn device_name(&self) -> Option<&'static str> {
        self.device().map(mandacaru_gpu::Device::name)
    }
    /// Counts one run of a device kernel.
    pub(crate) fn note_device(&self, kernel: crate::device::Kernel) {
        self.device_use.note(kernel);
    }
    /// Counts one run of a device kernel of a crate above this one (the state-vector kernels).
    pub fn note_device_rotation(&self) {
        self.device_use.note(crate::device::Kernel::Rotation);
    }
    /// Counts one run of the device's overlap kernel.
    pub fn note_device_overlap(&self) {
        self.device_use.note(crate::device::Kernel::Overlap);
    }
    /// Counts one run of a float32 kernel on the host in a context that has a device (a shape
    /// below the kernel's break-even).
    pub(crate) fn note_host(&self, kernel: crate::device::Kernel) {
        self.device_use.note_host(kernel);
    }
    /// Counts a run on the host in a context that has a device: below the break-even when
    /// `below`, else one the device could not take.
    pub(crate) fn note_host_or_refused(&self, kernel: crate::device::Kernel, below: bool) {
        if below {
            self.device_use.note_host(kernel);
        } else {
            self.device_use.note_refused(kernel);
        }
    }
    /// Counts one state-vector rotation that ran on the host in a context that has a device.
    pub fn note_host_rotation(&self, below: bool) {
        self.note_host_or_refused(crate::device::Kernel::Rotation, below);
    }
    /// Counts one state-vector overlap that ran on the host in a context that has a device.
    pub fn note_host_overlap(&self, below: bool) {
        self.note_host_or_refused(crate::device::Kernel::Overlap, below);
    }
    /// The `device` line of the run log's `[PERFORMANCE]` block: clearly states `GPU` or `CPU`
    /// and reports which kernels ran on the GPU versus on the CPU.
    pub fn device_report(&self) -> String {
        let Some(device) = self.device() else {
            return if self.device {
                #[cfg(target_os = "linux")]
                {
                    "CPU (CUDA not found; running on CPU)".to_string()
                }
                #[cfg(not(target_os = "linux"))]
                {
                    "CPU (no supported GPU device found; running on CPU)".to_string()
                }
            } else {
                "CPU (GPU disabled for this calculation)".to_string()
            };
        };
        let name = device.name();
        let backend = device.backend();
        let [products, transforms, solves, rotations, overlaps] = self.device_use.counts();
        let [h_products, h_transforms, h_solves, h_rotations, h_overlaps] =
            self.device_use.host_counts();
        let [r_products, r_transforms, r_solves, r_rotations, r_overlaps] =
            self.device_use.refused_counts();
        let on_device = products + transforms + solves + rotations + overlaps;
        let on_host_below = h_products + h_transforms + h_solves + h_rotations + h_overlaps;
        let on_host_refused = r_products + r_transforms + r_solves + r_rotations + r_overlaps;
        if on_device == 0 && on_host_below + on_host_refused == 0 {
            let f32_only = if device.supports_f64() {
                ""
            } else {
                "; float32 only"
            };
            return format!(
                "CPU (GPU available: {name}, {backend}; no GPU kernels dispatched{f32_only})"
            );
        }
        let prefix = if on_device > 0 {
            format!("GPU ({name}, {backend})")
        } else {
            format!("CPU (GPU available: {name}, {backend})")
        };
        // A device with no float64 (Metal) leaves every float64 kernel to the host; that route
        // is not in the counts.
        let note = if device.supports_f64() {
            ""
        } else {
            "; float64 kernels run on the host (the device computes float32 only)"
        };
        format!(
            "{prefix}: {products} matrix products, {transforms} transforms, {solves} \
             Poisson solves, {rotations} rotations, {overlaps} overlaps on the device; on the \
             host, below the device's break-even: {h_products} matrix products, {h_transforms} \
             transforms, {h_solves} Poisson solves, {h_rotations} rotations, {h_overlaps} \
             overlaps; on the host, above it but not taken by the device: {r_products} matrix \
             products, {r_transforms} transforms, {r_solves} Poisson solves, {r_rotations} \
             rotations, {r_overlaps} overlaps{note}"
        )
    }
    /// This context with its processors arranged as `kpts x bands x threads`, `threads` being the
    /// worker count it was created with. Call it before the context is shared: its pool is
    /// rebuilt for the new processor count.
    pub fn with_layout(mut self, kpts: usize, bands: usize) -> Result<Self> {
        let threads = self.layout.threads;
        let workers = kpts
            .checked_mul(bands)
            .and_then(|n| n.checked_mul(threads))
            .ok_or(Error::Overflow)?;
        if kpts == 0 || bands == 0 || workers > mandacaru_kernels::runtime::MAX_THREADS {
            return Err(Error::Invalid(format!(
                "parallelization kpts={kpts}, bands={bands}, threads={threads} needs every level \
                 at least 1 and at most {} processors in all",
                mandacaru_kernels::runtime::MAX_THREADS
            )));
        }
        self.layout = Layout {
            kpts,
            bands,
            threads,
        };
        self.pool = Arc::default();
        self.executor = Arc::new(PoolExecutor {
            id: self.id(),
            workers: self.layout.workers(),
            pool: self.pool.clone(),
            stats: self.workers.clone(),
        });
        self.auto = false;
        Ok(self)
    }
    /// This context with the `auto` layout, for a calculation that names no layout: every
    /// k-point region runs on as many lanes as it has tasks, up to the processor count, each lane
    /// with an equal share of the processors, and with fewer lanes when the free budget holds
    /// fewer (never a refusal: the same calculation on one lane runs). Results do not depend on
    /// the lanes (every task is a serial computation, read in a fixed order), so this layout gives
    /// the bits of any explicit one. Only for a context of one k-point and one band group.
    pub fn with_auto_layout(mut self) -> Result<Self> {
        if self.layout.kpts != 1 || self.layout.bands != 1 {
            return Err(Error::Invalid(
                "the auto layout spreads the threads over the k-point tasks itself; it takes no \
                 explicit kpts or bands"
                    .into(),
            ));
        }
        self.auto = true;
        Ok(self)
    }
    /// Whether this context runs the `auto` layout ([`Context::with_auto_layout`]).
    pub fn auto_layout(&self) -> bool {
        self.auto
    }
    /// The calculation's persistent pool of one worker per processor, built on its first parallel
    /// action and shared by every clone of this context; `None` for a one-processor context, or
    /// when the operating system refuses the threads. A kernel then runs on the calling thread,
    /// with the same numbers: every threaded kernel computes each row or block in a fixed order.
    ///
    /// Inside a lane of a parallel region (and in the workers its kernels start) there is no
    /// pool: a row or block region opened there runs on the lane's own thread, since the pool's
    /// threads carry no share of it. The lanes of a nested level are started by
    /// [`Context::run_lanes`] itself, which gives each its share.
    pub fn pool(&self) -> Option<&rayon::ThreadPool> {
        if scope_of(self.id()).is_some_and(|scope| scope.lane) {
            return None;
        }
        self.shared_pool()
    }
    fn shared_pool(&self) -> Option<&rayon::ThreadPool> {
        if self.layout.workers() == 1 {
            return None;
        }
        self.pool
            .get_or_init(|| build_pool(self.layout.workers()))
            .as_ref()
    }
    /// The arrangement of the processors.
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// The workers a kernel called from this thread may use: the processor count outside any
    /// parallel region, the share of one task inside a region of [`Context::map_tasks`] or
    /// [`Context::run_lanes`]. Every kernel sizes its workers by it, so a task never takes more
    /// than its share. Inside a lane the regions a kernel opens still run on the lane's own
    /// thread ([`Context::run`] gives a lane no executor), so the share bounds the kernel's
    /// partition, not the threads it starts.
    pub fn width(&self) -> usize {
        scope_of(self.id()).map_or(self.layout.workers(), |scope| scope.width)
    }
    fn id(&self) -> usize {
        Arc::as_ptr(&self.execution) as usize
    }
    pub fn memory_limit(&self) -> usize {
        self.memory.limit
    }
    /// The size from which bulk arrays are written to the scratch folder.
    pub fn offload_threshold(&self) -> usize {
        self.memory.offload
    }
    /// Whether a bulk array of `bytes` lives on disk: at the context's offload threshold, and
    /// always above an eighth of the memory limit, which no stack may take.
    pub fn offloads(&self, bytes: usize) -> bool {
        bytes >= self.memory.offload || bytes > self.memory.limit / 8
    }
    /// Bytes this context's archives have written to the scratch folder (an evidence counter:
    /// it never decreases when an archive is dropped).
    pub fn archived_bytes(&self) -> usize {
        self.memory.archived.load(Ordering::Relaxed)
    }
    pub(crate) fn note_archived(&self, bytes: usize) {
        self.memory.archived.fetch_add(bytes, Ordering::Relaxed);
    }
    /// Returns the pages the allocator holds free to the operating system (see
    /// [`mandacaru_kernels::heap`]); `false` where the platform has no such call. Live arrays,
    /// the budget and every result are untouched.
    pub fn release_freed_memory(&self) -> bool {
        mandacaru_kernels::heap::release_freed_memory()
    }
    /// The calculation's scratch folder (created by the first archive, removed with the context).
    pub fn scratch(&self) -> &Arc<ScratchDir> {
        &self.scratch
    }
    /// The bytes reserved that no reservation can take back: what a [`Reclaim`] holder keeps for
    /// reuse ([`Context::memory_reclaimable`]) is not counted, since it is free to whoever asks.
    pub fn memory_used(&self) -> usize {
        // `used` and the reclaimable count are two counters that change one after the other
        // (the count rises after `used` and falls before it), so the pair read while the count
        // is steady is exact, and any other reading is of more used than there is, never less.
        loop {
            let reclaimable = self.memory.reclaimable_bytes.load(Ordering::Acquire);
            let used = self.memory.used.load(Ordering::Acquire);
            if reclaimable == self.memory.reclaimable_bytes.load(Ordering::Acquire) {
                return used.saturating_sub(reclaimable);
            }
        }
    }
    /// The bytes reserved by [`Reclaim`] holders for reuse ([`Reservation::make_reclaimable`]).
    pub fn memory_reclaimable(&self) -> usize {
        self.memory.reclaimable_bytes.load(Ordering::Acquire)
    }
    pub fn memory_peak(&self) -> usize {
        self.memory.peak.load(Ordering::Acquire)
    }
    pub fn workers_peak(&self) -> usize {
        self.workers.peak()
    }
    pub fn workers_total(&self) -> usize {
        self.workers.total()
    }
    /// Times `name` until the guard drops: its wall time, less that of the stages opened inside
    /// it, is added to the stage's total ([`Context::stage_seconds`]). Open a stage around a
    /// phase of the driving thread, never inside an inner loop; on a lane of a parallel region
    /// the guard times nothing, since the lanes run side by side.
    pub fn stage(&self, name: &'static str) -> crate::StageGuard {
        let id = self.id();
        // Inside a calculation only its driving thread times: a lane, a thread a kernel started
        // (it inherits the scope, not the mark) and a pool thread would add their own wall time
        // to the driving thread's. Outside any calculation the calling thread times, unless it
        // is a pool thread.
        let driving = match scope_of(id) {
            Some(scope) => !scope.lane && crate::stages::is_driving(id),
            None => rayon::current_thread_index().is_none(),
        };
        if !driving {
            return crate::StageGuard::inert();
        }
        crate::StageGuard::start(&self.stages, name)
    }
    /// Runs `f` inside this context's Rayon thread pool so every nested `.par_iter()` /
    /// `.into_par_iter()` obeys `parallelization` (never leaking onto Rayon's global pool),
    /// while marking the driving thread so [`Context::report`] and [`Context::stage`] remain
    /// active. A pool of more than one worker records its width in [`Context::workers_peak`];
    /// a one-processor context runs `f` on a pool of one thread and records no worker. Inside a
    /// lane of a parallel region, or when the operating system refuses the threads, `f` runs on
    /// the calling thread.
    pub fn install_pool<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        let workers = self.layout.workers().max(1);
        let pool = if workers == 1 {
            // Without a pool of its own a `.par_iter()` would run on Rayon's global pool.
            self.pool.get_or_init(|| build_pool(1)).as_ref()
        } else {
            self.pool()
        };
        let Some(pool) = pool else {
            return f();
        };
        if workers > 1 {
            self.workers.record_peak(workers);
        }
        let id = self.id();
        let executor = (workers > 1).then(|| self.executor.clone() as Arc<dyn Executor>);
        pool.install(|| {
            let _scope = enter_scope(id, workers, false);
            let _driver = crate::stages::DriverMark::enter(id);
            mandacaru_kernels::runtime::with_policy(workers, executor, f)
        })
    }
    /// Temporarily suspends live progress reporting on this context while running `f` (for
    /// example, backup SCF guesses that should not open duplicate iteration tables).
    pub fn without_progress<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Restore<'a>(&'a Context, Option<crate::progress::ProgressSink>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.progress.set(self.1.take());
            }
        }
        let saved = self.progress.get();
        self.progress.set(None);
        let _restore = Restore(self, saved);
        f()
    }
    /// Marks this context as cancelled so running loops exit promptly with [`Error::Cancelled`].
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
    /// Clears this context's cancellation flag before starting a new calculation.
    pub fn clear_cancel(&self) {
        self.cancel.store(false, Ordering::Release);
    }
    /// Whether this context or the process-wide SIGINT flag has requested cancellation.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) || GLOBAL_CANCEL.load(Ordering::Relaxed)
    }
    /// Returns `Err(Error::Cancelled)` if cancellation has been requested; ~1 ns fast path.
    #[inline]
    pub fn check_cancelled(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
    /// Installs `sink` to receive every row the solvers of this context (and of its clones)
    /// report, or removes it (`None`).
    pub fn set_progress(&self, sink: Option<crate::progress::ProgressSink>) {
        self.progress.set(sink);
    }
    /// Hands the completed row `row` builds to the installed sink. Only the calculation's
    /// driving thread reports (a lane, a kernel's thread or a pool thread runs beside it), and
    /// without a sink `row` is not built: a report costs nothing and changes no number.
    pub fn report(&self, row: impl FnOnce() -> crate::progress::Progress) {
        let Some(sink) = self.progress.get() else {
            return;
        };
        let id = self.id();
        let driving = match scope_of(id) {
            Some(scope) => !scope.lane && crate::stages::is_driving(id),
            None => rayon::current_thread_index().is_none(),
        };
        if driving {
            sink(&row());
        }
    }
    /// The seconds of every stage timed so far, exclusive of the stages inside each, in the order
    /// the stages first closed. They add up over the calculations the context has run.
    pub fn stage_seconds(&self) -> Vec<(&'static str, f64)> {
        self.stages.seconds()
    }
    /// What each stage has gained since `marks`, an earlier [`Context::stage_seconds`]: the
    /// stages that gained nothing are left out.
    pub fn stage_seconds_since(&self, marks: &[(String, f64)]) -> Vec<(&'static str, f64)> {
        self.stages.seconds_since(marks)
    }
    /// The reservation peak in MiB, as the run log writes it.
    pub fn memory_peak_mib(&self) -> f64 {
        self.memory_peak() as f64 / (1u64 << 20) as f64
    }
    /// Runs `f` as this context's calculation: one at a time per context, the kernels inside on
    /// [`Context::width`] workers. Re-entered from a thread that already runs for this context
    /// (a nested call, or a task of a parallel region) it keeps that thread's width.
    pub fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        let id = self.id();
        // The kernels' regions run on the pool only where the thread has the whole width: not on
        // a lane of a parallel region or a task of a kernel's region, which run their regions on
        // their own thread.
        let executor = |width: usize| -> Option<Arc<dyn Executor>> {
            (width > 1).then(|| self.executor.clone() as Arc<dyn Executor>)
        };
        if let Some(scope) = scope_of(id) {
            let executor = executor(scope.width).filter(|_| !scope.lane);
            return mandacaru_kernels::runtime::with_policy(scope.width, executor, f);
        }
        let _execution = self.execution.lock().unwrap_or_else(|e| e.into_inner());
        let width = self.layout.workers();
        let _active = enter_scope(id, width, false);
        let _driving = crate::stages::DriverMark::enter(id);
        mandacaru_kernels::runtime::with_policy(width, executor(width), f)
    }
    /// The lanes a region of `level` over `count` independent pieces runs on: the level's size in
    /// the layout (for [`Level::Threads`], the calling thread's width), at most `count`, and one
    /// when the context has no pool.
    pub fn lanes(&self, level: Level, count: usize) -> usize {
        if self.shared_pool().is_none() {
            return 1;
        }
        self.configured_lanes(level).min(count).max(1)
    }
    fn configured_lanes(&self, level: Level) -> usize {
        match level {
            Level::Kpts if self.auto => self.width(),
            Level::Kpts => self.layout.kpts,
            Level::Bands => self.layout.bands,
            Level::Threads => self.width(),
        }
    }
    /// Refuses a region of `lanes` lanes of `level` when `per_lane` bytes each do not fit in the
    /// free budget, naming the largest lane count that does: a layout never silently runs fewer
    /// lanes than it asked for.
    pub fn check_lanes(&self, level: Level, lanes: usize, per_lane: usize) -> Result<()> {
        let needed = product(&[lanes, per_lane])?;
        let available = self.memory.limit.saturating_sub(self.memory_used());
        if needed <= available || lanes <= 1 {
            return Ok(());
        }
        let fits = (available / per_lane.max(1)).max(1);
        Err(Error::LayoutBudget(format!(
            "the parallel layout {}={lanes} needs {per_lane} bytes per task ({needed} in all) and \
             {available} bytes of the memory budget are free; the largest {} that fits is {fits}",
            level.name(),
            level.name()
        )))
    }
    /// The bytes a region may still take: the smaller of the context's budget and the memory
    /// the machine has installed, less what the context holds now. The one cap every region that
    /// sizes itself by the free memory reads (the lanes of an `auto` layout, the windows of a
    /// table), so that the context's budget and the machine's are never counted twice.
    pub fn free_budget_bytes(&self) -> usize {
        let installed = mandacaru_kernels::heap::installed_memory_bytes()
            .and_then(|bytes| usize::try_from(bytes).ok())
            .unwrap_or(usize::MAX);
        self.memory
            .limit
            .min(installed)
            .saturating_sub(self.memory_used())
    }
    /// The lanes a region of `level` runs on when `per_lane` bytes each must fit in the free
    /// budget: `lanes` itself, refused as [`Context::check_lanes`] refuses it, except for the
    /// k-point level of the `auto` layout, which takes the largest count that fits (at least one)
    /// in the smaller of the context's budget and the machine's installed memory.
    pub fn fit_lanes(&self, level: Level, lanes: usize, per_lane: usize) -> Result<usize> {
        if self.auto && level == Level::Kpts {
            return Ok(lanes.min(self.free_budget_bytes() / per_lane.max(1)).max(1));
        }
        self.check_lanes(level, lanes, per_lane)?;
        Ok(lanes)
    }
    /// Runs `f(lane, state)` once per entry of `states`, the entries on separate workers of the
    /// context's pool (on the calling thread without one, or with one entry). Each lane runs as
    /// one counted worker for this context with the width `width() / lanes of the level` (at
    /// least one), so a nested [`Context::run`] re-enters instead of waiting for the context and
    /// runs its regions on the lane's own thread. Returns the first error by lane order.
    pub fn run_lanes<S: Send>(
        &self,
        level: Level,
        states: &mut [S],
        f: impl Fn(usize, &mut S) -> Result<()> + Sync,
    ) -> Result<()> {
        // The region is one calculation of this context: the calling thread holds it (or already
        // runs for it) while the lanes run.
        self.run(|| {
            let lanes = states.len();
            let pool = self.shared_pool().filter(|_| lanes > 1);
            let Some(pool) = pool else {
                for (lane, state) in states.iter_mut().enumerate() {
                    f(lane, state)?;
                }
                return Ok(());
            };
            // An auto k-point region shares the processors among the lanes it has; an explicit
            // level among the lanes the layout names.
            let divisor = if self.auto && level == Level::Kpts {
                lanes
            } else {
                self.configured_lanes(level)
            };
            let width = (self.width() / divisor.max(1)).max(1);
            let id = self.id();
            let stats = self.workers.clone();
            use rayon::prelude::*;
            let outcomes: Vec<Result<()>> = pool.install(|| {
                states
                    .par_iter_mut()
                    .enumerate()
                    .map(|(lane, state)| {
                        let _active = enter_scope(id, width, true);
                        mandacaru_kernels::runtime::as_worker(width, stats.clone(), || {
                            f(lane, state)
                        })
                    })
                    .collect()
            });
            outcomes.into_iter().collect()
        })
    }
    /// `task(i)` for every `i` in `0..count`, independent serial computations, the results in
    /// index order: on the layout's k-point lanes when it has more than one, else one lane per
    /// worker of the calling thread's width (the post-processing of a converged crystal). A
    /// result depends neither on the lane count nor on the lane that ran it.
    pub fn map_independent<T: Send>(
        &self,
        count: usize,
        task: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        self.map_independent_within(count, 0, task)
    }
    /// [`Context::map_independent`] for tasks that each hold `per_lane` bytes (reserved by the
    /// task itself, before it allocates them): at most as many lanes as fit `per_lane` bytes each
    /// in half the free budget, and at least one, so the memory the lanes hold at once never
    /// exceeds what the budget leaves. The tasks and the order the results are read in do not
    /// depend on the lane count, so neither do the results. A task whose `per_lane` does not fit
    /// even alone is refused by its own reservation, with [`Error::Budget`]. `0` bounds nothing.
    pub fn map_independent_within<T: Send>(
        &self,
        count: usize,
        per_lane: usize,
        task: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        self.map_independent_capped(count, per_lane, usize::MAX, task)
    }
    /// [`Context::map_independent_within`] on at most `cap` lanes (and at least one), for a
    /// caller that bounds its own parallelism (a request for fewer workers than the layout has).
    /// The tasks and the order of the results do not depend on the cap. A single lane runs as a
    /// region of this context like any other ([`Context::run`]: the context's width and its
    /// pool for the kernels the tasks call); a task that opens a region of the pool through
    /// [`Context::pool`] itself, whose workers call back into the context, must not run there
    /// (the region holds the calculation while the workers wait for it): such a caller reads
    /// [`Context::independent_lanes`] and runs a single lane on its own thread.
    pub fn map_independent_capped<T: Send>(
        &self,
        count: usize,
        per_lane: usize,
        cap: usize,
        task: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let lanes = self.independent_lanes(count, per_lane, cap);
        self.map_independent_lanes(lanes, count, task)
    }
    /// The lanes [`Context::map_independent_capped`] runs `count` tasks of `per_lane` bytes each
    /// on, at most `cap` (and at least one): the layout's lanes for the tasks, cut to what half
    /// the free budget holds.
    pub fn independent_lanes(&self, count: usize, per_lane: usize, cap: usize) -> usize {
        let mut lanes = self.lanes(self.independent_level(), count).min(cap.max(1));
        if let Some(fit) = (self.free_budget_bytes() / 2).checked_div(per_lane) {
            lanes = lanes.min(fit).max(1);
        }
        lanes
    }
    /// `task(i)` for every `i` in `0..count` on `lanes` lanes ([`Context::independent_lanes`]),
    /// the results in index order.
    pub fn map_independent_lanes<T: Send>(
        &self,
        lanes: usize,
        count: usize,
        task: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        self.map_tasks(
            self.independent_level(),
            &mut vec![(); lanes.max(1)],
            count,
            |_, i| task(i),
        )
    }
    fn independent_level(&self) -> Level {
        if self.layout.kpts > 1 || self.auto {
            Level::Kpts
        } else {
            Level::Threads
        }
    }
    /// `task(state, i)` for every `i` in `0..count`, the results in index order whatever lane ran
    /// them: the lanes (one per entry of `states`, see [`Context::run_lanes`]) take the next
    /// index as they finish one. A task is one serial computation on its lane's state, so a
    /// result depends neither on the lane count nor on which lane computed it. Returns the error
    /// of the smallest failing index.
    pub fn map_tasks<S: Send, T: Send>(
        &self,
        level: Level,
        states: &mut [S],
        count: usize,
        task: impl Fn(&mut S, usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        use std::sync::atomic::AtomicBool;
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let mut done: Vec<Vec<(usize, Result<T>)>> =
            (0..states.len()).map(|_| Vec::new()).collect();
        let mut lanes: Vec<(&mut S, &mut Vec<(usize, Result<T>)>)> =
            states.iter_mut().zip(done.iter_mut()).collect();
        self.run_lanes(level, &mut lanes, |_, (state, out)| {
            while !failed.load(Ordering::Relaxed) {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                let result = task(state, i);
                if result.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
                out.push((i, result));
            }
            Ok(())
        })?;
        drop(lanes);
        let mut slots: Vec<Option<Result<T>>> = (0..count).map(|_| None).collect();
        for (i, result) in done.into_iter().flatten() {
            slots[i] = Some(result);
        }
        let mut out = Vec::with_capacity(count);
        for slot in slots {
            match slot {
                Some(result) => out.push(result?),
                None => {
                    return Err(Error::Kernel(
                        "a parallel task was not run after another one failed".into(),
                    ))
                }
            }
        }
        Ok(out)
    }
    /// Enrolls `holder` among the holders this context's budget takes memory back from
    /// ([`Reclaim`]); the context keeps no strong reference, and enrolling twice is one entry.
    pub fn enroll_reclaimable(&self, holder: &Arc<dyn Reclaim>) {
        if let Ok(mut registered) = self.memory.reclaimable.lock() {
            let weak = Arc::downgrade(holder);
            registered.retain(|known| known.strong_count() > 0);
            if !registered.iter().any(|known| known.ptr_eq(&weak)) {
                registered.push(weak);
            }
        }
    }
    pub fn reserve(&self, bytes: usize) -> Result<Reservation> {
        let mut used = self.memory.used.load(Ordering::Acquire);
        loop {
            let next = used.checked_add(bytes).ok_or(Error::Overflow)?;
            if next > self.memory.limit {
                // What holders keep for reuse is given back before a reservation is refused.
                if self.memory.reclaim() > 0 {
                    used = self.memory.used.load(Ordering::Acquire);
                    continue;
                }
                // Another lane may have taken the holders' memory back, or released its own,
                // since `used` was read: it is refused only on the memory as it is now.
                let now = self.memory.used.load(Ordering::Acquire);
                if now != used {
                    used = now;
                    continue;
                }
                return Err(Error::Budget {
                    requested: bytes,
                    available: self.memory.limit - used,
                });
            }
            match self.memory.used.compare_exchange_weak(
                used,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.memory.peak.fetch_max(next, Ordering::Relaxed);
                    break;
                }
                Err(now) => used = now,
            }
        }
        Ok(Reservation {
            memory: self.memory.clone(),
            bytes,
            reclaimable: false,
        })
    }
    pub fn allocate<T: Default + Clone>(&self, len: usize) -> Result<Buffer<T>> {
        let bytes = product(&[len, size_of::<T>()])?;
        if bytes > isize::MAX as usize {
            return Err(Error::Overflow);
        }
        let reservation = self.reserve(bytes)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| Error::Allocation)?;
        data.resize(len, T::default());
        Ok(Buffer {
            data: Storage::Owned(data),
            _reservation: Arc::new(reservation),
        })
    }
    /// `len` zero entries mapped but not charged ([`Lazy`]; `vec![T::default(); len]` is a zeroed
    /// allocation, whose pages the operating system maps on first write); the owner charges what it
    /// writes.
    pub fn allocate_lazily<T: Default + Clone>(&self, len: usize) -> Result<Lazy<T>> {
        let bytes = product(&[len, size_of::<T>()])?;
        if bytes > isize::MAX as usize {
            return Err(Error::Overflow);
        }
        Ok(Lazy {
            context: self.clone(),
            data: vec![T::default(); len],
            reservation: self.reserve(0)?,
        })
    }
    pub fn copy_slice<T: Default + Clone + Copy>(&self, values: &[T]) -> Result<Buffer<T>> {
        let mut out = self.allocate(values.len())?;
        out.as_mut_slice().copy_from_slice(values);
        Ok(out)
    }
}
