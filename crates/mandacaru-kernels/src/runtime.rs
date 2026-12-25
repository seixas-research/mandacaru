//! Shared thread policy of the kernels and the calculation contexts.
//!
//! Context overrides are thread-local and restored on unwind. Independent calculations never
//! mutate process environment.
//!
//! A kernel never starts a thread. It splits a region into tasks of its own choosing and hands
//! them to [`run_tasks`], which runs them on the [`Executor`] of the policy the calling thread
//! runs under: the persistent pool of the calculation's `Context`, at most its width at a time.
//! A thread without an executor (no calculation, or a task that already runs inside a region)
//! runs the tasks one after another in index order, so regions never nest and the number of
//! threads never exceeds the width of the calculation.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub const MAX_THREADS: usize = 1024;

/// The threads a calculation lends to its kernels, implemented by the calculation context that
/// owns them (this crate is below it and knows no pool).
///
/// # Safety
///
/// The raw kernels hand their tasks raw pointers into the caller's arrays and rely on the
/// postcondition of [`Executor::run`]: it returns only after every task it started has ended
/// (a panic of a task included, which resumes on the caller after the others have ended). An
/// implementation that returns earlier, or leaves a task running behind a panic, leaves those
/// tasks with dangling pointers. Every implementor states why it holds this (`SAFETY.md`).
pub unsafe trait Executor: Send + Sync {
    /// Calls `task(i)` once for every `i` in `0..count`, on at most the executor's width of
    /// threads at a time, and returns only after every call has finished: a panic of a task
    /// resumes on the caller after the others have ended. The tasks borrow from the caller's
    /// stack, so a return before they end would leave them with dangling references.
    fn run(&self, count: usize, task: &(dyn Fn(usize) + Sync));
}

#[derive(Default, Debug)]
pub struct WorkerStats {
    active: AtomicUsize,
    peak: AtomicUsize,
    total: AtomicUsize,
}

impl WorkerStats {
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }
    pub fn total(&self) -> usize {
        self.total.load(Ordering::Relaxed)
    }
    /// Record a peak worker count observed when running Rayon tasks inside a context's own pool.
    pub fn record_peak(&self, workers: usize) {
        self.peak.fetch_max(workers, Ordering::Relaxed);
    }
}

#[derive(Clone)]
struct Policy {
    threads: usize,
    /// The threads the kernels of this thread may run their regions on; none on a thread that
    /// already runs one task of a region.
    executor: Option<Arc<dyn Executor>>,
}

thread_local! {
    static POLICY: RefCell<Option<Policy>> = const { RefCell::new(None) };
    /// The calculation contexts this thread runs for, innermost last ([`enter_scope`]).
    static SCOPES: RefCell<Vec<ContextScope>> = const { RefCell::new(Vec::new()) };
}

/// One calculation context a thread runs for: its identity, the workers a kernel called from
/// the thread may take, and whether the thread runs one lane of a parallel region of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextScope {
    pub id: usize,
    pub width: usize,
    pub lane: bool,
}

/// Leaves the scope [`enter_scope`] entered, on drop (and on unwind).
pub struct ScopeGuard(usize);
impl Drop for ScopeGuard {
    fn drop(&mut self) {
        SCOPES.with(|scopes| {
            let entry = scopes.borrow_mut().pop();
            debug_assert_eq!(entry.map(|scope| scope.id), Some(self.0));
        });
    }
}

/// Records on this thread that it runs for the context `id` with `width` workers (`lane`: as one
/// lane of a parallel region), until the guard drops.
pub fn enter_scope(id: usize, width: usize, lane: bool) -> ScopeGuard {
    SCOPES.with(|scopes| scopes.borrow_mut().push(ContextScope { id, width, lane }));
    ScopeGuard(id)
}

/// The innermost scope of the context `id` on this thread, if the thread runs for it.
pub fn scope_of(id: usize) -> Option<ContextScope> {
    SCOPES.with(|scopes| {
        scopes
            .borrow()
            .iter()
            .rev()
            .find(|scope| scope.id == id)
            .copied()
    })
}

struct Restore(Option<Policy>);
impl Drop for Restore {
    fn drop(&mut self) {
        POLICY.with(|p| *p.borrow_mut() = self.0.take());
    }
}

/// The ranks of this process's launch that run on this node and so share its hardware threads
/// (one for a process nothing launched).
static RANKS_ON_NODE: AtomicUsize = AtomicUsize::new(1);

/// Records that `ranks` ranks of a launch share the hardware threads of this node, so the
/// automatic worker count of each is its share of them. Set once, by the group that starts the
/// ranks, before any context takes the automatic count.
pub fn share_node(ranks: usize) {
    RANKS_ON_NODE.store(ranks.max(1), Ordering::Relaxed);
}

/// The worker count a calculation takes when none is requested: `MANDACARU_NUM_THREADS`, then
/// `OMP_NUM_THREADS`, each as given (a count somebody chose is never divided), then the
/// `hardware` threads divided by the `ranks_on_node` that share them, at least one.
pub fn automatic_threads(
    lookup: impl Fn(&str) -> Option<String>,
    hardware: usize,
    ranks_on_node: usize,
) -> usize {
    for key in ["MANDACARU_NUM_THREADS", "OMP_NUM_THREADS"] {
        if let Some(n) = lookup(key).and_then(|s| s.parse::<usize>().ok()) {
            if n > 0 {
                return n.min(MAX_THREADS);
            }
        }
    }
    (hardware / ranks_on_node.max(1)).clamp(1, MAX_THREADS)
}

pub fn thread_count() -> usize {
    if let Some(n) = POLICY.with(|p| p.borrow().as_ref().map(|p| p.threads)) {
        return n;
    }
    automatic_threads(
        |key| std::env::var(key).ok(),
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        RANKS_ON_NODE.load(Ordering::Relaxed),
    )
}

/// Runs `f` under a policy of `threads` with the given executor (`None`: the regions `f` opens
/// run on the calling thread), restored when `f` returns or unwinds.
pub fn with_policy<T>(
    threads: usize,
    executor: Option<Arc<dyn Executor>>,
    f: impl FnOnce() -> T,
) -> T {
    assert!((1..=MAX_THREADS).contains(&threads));
    let previous = POLICY.with(|p| p.replace(Some(Policy { threads, executor })));
    let _restore = Restore(previous);
    f()
}

/// The tasks a region of the calling thread splits into: the width of its executor, or one when
/// it has none (a thread outside a calculation, or one that runs a task of a region already).
/// A kernel sizes its region by it. The results of every kernel are the same for any value of
/// it: each task works on units the problem fixes and the partials are combined in a fixed
/// order, so the value only decides how many tasks there are, not what they add up to.
pub fn parallelism() -> usize {
    POLICY.with(|p| {
        p.borrow()
            .as_ref()
            .filter(|policy| policy.executor.is_some())
            .map_or(1, |policy| policy.threads)
    })
}

/// Runs every task and returns the results in the order of the tasks, whichever thread ran
/// which: on the executor of the calling thread's policy, at most its width at a time, or one
/// after another in order on the calling thread without one (and for fewer than two tasks).
/// Returns after every task has finished; a panic of a task resumes on the caller.
pub fn run_tasks<T, F>(tasks: impl IntoIterator<Item = F>) -> Vec<T>
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    let tasks: Vec<Mutex<Option<F>>> = tasks.into_iter().map(|f| Mutex::new(Some(f))).collect();
    let results: Vec<Mutex<Option<T>>> = tasks.iter().map(|_| Mutex::new(None)).collect();
    let executor = POLICY.with(|p| p.borrow().as_ref().and_then(|p| p.executor.clone()));
    let work = |i: usize| {
        let task = tasks[i]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .expect("a task runs once");
        let value = task();
        *results[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
    };
    match executor {
        Some(executor) if tasks.len() > 1 => executor.run(tasks.len(), &work),
        _ => (0..tasks.len()).for_each(work),
    }
    results
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .expect("every task ran")
        })
        .collect()
}

/// The tasks of one region, collected by [`region`] before any of them starts.
pub struct Region<'a, T> {
    tasks: Vec<Box<dyn FnOnce() -> T + Send + 'a>>,
}

impl<'a, T> Region<'a, T> {
    /// Adds a task; it starts when the closure of [`region`] returns.
    pub fn spawn(&mut self, task: impl FnOnce() -> T + Send + 'a) {
        self.tasks.push(Box::new(task));
    }
}

/// Collects the tasks `f` adds to its [`Region`] and runs them as [`run_tasks`] does, returning
/// their results in the order they were added.
pub fn region<'a, T: Send>(f: impl FnOnce(&mut Region<'a, T>)) -> Vec<T> {
    let mut region = Region { tasks: Vec::new() };
    f(&mut region);
    run_tasks(region.tasks)
}

/// Runs `f` on the calling thread as one counted worker of `stats` under a policy of `threads`
/// and no executor: the regions `f` opens run on this thread. It is what the executor of a pool
/// does for each task it gives a pool thread, and what a lane of a parallel region is.
pub fn as_worker<T>(threads: usize, stats: Arc<WorkerStats>, f: impl FnOnce() -> T) -> T {
    struct Active(Arc<WorkerStats>);
    impl Drop for Active {
        fn drop(&mut self) {
            self.0.active.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let current = stats.active.fetch_add(1, Ordering::Relaxed) + 1;
    stats.peak.fetch_max(current, Ordering::Relaxed);
    stats.total.fetch_add(1, Ordering::Relaxed);
    let _active = Active(stats);
    with_policy(threads, None, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `width` threads started for one region, each taking the next task as it finishes one and
    /// running it as a counted worker with no executor of its own: what a context's pool does.
    struct Threads {
        width: usize,
        stats: Arc<WorkerStats>,
    }
    // SAFETY: `std::thread::scope` joins every thread it started before it returns.
    unsafe impl Executor for Threads {
        fn run(&self, count: usize, task: &(dyn Fn(usize) + Sync)) {
            let next = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..self.width.min(count) {
                    scope.spawn(|| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        as_worker(1, self.stats.clone(), || task(i));
                    });
                }
            });
        }
    }

    fn threaded<T>(width: usize, f: impl FnOnce() -> T) -> (T, Arc<WorkerStats>) {
        let stats = Arc::new(WorkerStats::default());
        let executor: Arc<dyn Executor> = Arc::new(Threads {
            width,
            stats: stats.clone(),
        });
        let value = with_policy(width, Some(executor), f);
        (value, stats)
    }

    #[test]
    fn scoped_policy_survives_nested_calls_and_unwind() {
        with_policy(2, None, || {
            assert_eq!(thread_count(), 2);
            let _ = std::panic::catch_unwind(|| with_policy(1, None, || panic!("test")));
            assert_eq!(thread_count(), 2);
        });
    }

    #[test]
    fn without_an_executor_the_tasks_run_in_order_on_the_calling_thread() {
        let caller = std::thread::current().id();
        let seen = std::sync::Mutex::new(Vec::new());
        let out = with_policy(4, None, || {
            assert_eq!(parallelism(), 1);
            run_tasks((0..6).map(|i| {
                let seen = &seen;
                move || {
                    assert_eq!(std::thread::current().id(), caller);
                    seen.lock().unwrap().push(i);
                    i * i
                }
            }))
        });
        assert_eq!(out, [0, 1, 4, 9, 16, 25]);
        assert_eq!(*seen.lock().unwrap(), [0, 1, 2, 3, 4, 5]);
        // No policy at all is the same.
        assert_eq!(parallelism(), 1);
        assert_eq!(run_tasks((0..3).map(|i| move || i)), [0, 1, 2]);
    }

    #[test]
    fn an_executor_runs_at_most_its_width_and_returns_the_results_in_task_order() {
        let (out, stats) = threaded(3, || {
            assert_eq!(parallelism(), 3);
            run_tasks((0..40).map(|i| {
                move || {
                    // A task runs on the executor's thread: its own regions stay on that thread.
                    assert_eq!(parallelism(), 1);
                    let inner = run_tasks((0..3).map(|j| move || 10 * i + j));
                    inner.iter().sum::<usize>()
                }
            }))
        });
        assert_eq!(out, (0..40).map(|i| 30 * i + 3).collect::<Vec<_>>());
        assert!(stats.peak() <= 3, "{} workers at once", stats.peak());
        assert_eq!(stats.total(), 40, "the inner regions started no worker");
    }

    #[test]
    fn one_task_and_no_task_start_no_worker() {
        let (out, stats) = threaded(4, || {
            (
                run_tasks(std::iter::once(|| 7)),
                run_tasks(std::iter::empty::<fn() -> i32>()),
            )
        });
        assert_eq!(out, (vec![7], vec![]));
        assert_eq!(stats.total(), 0);
    }

    #[test]
    fn a_panic_of_a_task_reaches_the_caller_after_the_others_ended() {
        let finished = AtomicUsize::new(0);
        let caught = std::panic::catch_unwind(|| {
            threaded(2, || {
                run_tasks((0..8).map(|i| {
                    let finished = &finished;
                    move || {
                        if i == 3 {
                            panic!("task 3");
                        }
                        finished.fetch_add(1, Ordering::Relaxed);
                    }
                }))
            })
        });
        assert!(caught.is_err());
        assert_eq!(finished.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn scopes_nest_and_leave_in_order() {
        let outer = enter_scope(7, 6, false);
        let lane = enter_scope(7, 2, true);
        assert_eq!(
            scope_of(7),
            Some(ContextScope {
                id: 7,
                width: 2,
                lane: true
            })
        );
        assert_eq!(scope_of(8), None);
        drop(lane);
        assert_eq!(scope_of(7).map(|scope| scope.width), Some(6));
        drop(outer);
        assert_eq!(scope_of(7), None);
    }

    #[test]
    fn concurrent_contexts_are_independent() {
        std::thread::scope(|s| {
            for n in [1, 3, 5] {
                s.spawn(move || {
                    with_policy(n, None, || {
                        for _ in 0..100 {
                            assert_eq!(thread_count(), n);
                        }
                    })
                });
            }
        });
    }
}
