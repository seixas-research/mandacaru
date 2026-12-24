//! Consolidated counting-allocator integration tests.
//!
//! All fifteen memory-accounting test suites share one `#[global_allocator]` (`Counting`) that
//! forwards every call unchanged to `System` and maintains both process-wide atomic counters (with
//! an optional scoped hard limit) and thread-local counters. Every test acquires `gate()` so only
//! one measurement runs at a time.
//!
//! Safety contract: `crates/mandacaru-kernels/SAFETY.md`, "Test-only counting allocators".

mod parquet_support;

#[path = "../common/hubbard_support/mod.rs"]
mod hubbard_support;
#[path = "../common/paw_forces_support/mod.rs"]
mod paw_forces_support;
#[path = "../common/paw_record_support/mod.rs"]
mod paw_record_support;
#[path = "../common/paw_supercell_support/mod.rs"]
mod paw_supercell_support;
#[path = "../common/periodic_gradient_crystals_support/mod.rs"]
mod periodic_gradient_crystals_support;
#[path = "../periodic/periodic_reduced_mesh_support/mod.rs"]
mod periodic_reduced_mesh_support;
#[path = "../common/periodic_response_support/mod.rs"]
mod periodic_response_support;
#[path = "../common/setup_shells_support/mod.rs"]
mod setup_shells_support;
#[path = "../common/setup_support/mod.rs"]
mod setup_support;

pub(crate) mod alloc_harness {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, MutexGuard};

    struct Counting;

    static GLOBAL_LIVE: AtomicUsize = AtomicUsize::new(0);
    static GLOBAL_PEAK: AtomicUsize = AtomicUsize::new(0);
    static HARD_LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

    thread_local! {
        static TL_LIVE: Cell<usize> = const { Cell::new(0) };
        static TL_PEAK: Cell<usize> = const { Cell::new(0) };
        static TL_TOTAL: Cell<usize> = const { Cell::new(0) };
        static TL_ARMED: Cell<bool> = const { Cell::new(false) };
        static TL_ARMED_LIVE: Cell<usize> = const { Cell::new(0) };
        static TL_ARMED_PEAK: Cell<usize> = const { Cell::new(0) };
    }

    fn global_grow(size: usize) -> bool {
        let now = GLOBAL_LIVE.fetch_add(size, Ordering::Relaxed) + size;
        if now > HARD_LIMIT.load(Ordering::Relaxed) {
            GLOBAL_LIVE.fetch_sub(size, Ordering::Relaxed);
            return false;
        }
        GLOBAL_PEAK.fetch_max(now, Ordering::Relaxed);
        true
    }

    fn global_shrink(size: usize) {
        GLOBAL_LIVE.fetch_sub(size, Ordering::Relaxed);
    }

    fn tl_grow(bytes: usize) {
        let live = TL_LIVE
            .try_with(|c| {
                c.set(c.get() + bytes);
                c.get()
            })
            .unwrap_or(0);
        let _ = TL_PEAK.try_with(|p| p.set(p.get().max(live)));
        let _ = TL_TOTAL.try_with(|t| t.set(t.get() + bytes));
        if TL_ARMED.try_with(Cell::get).unwrap_or(false) {
            let _ = TL_ARMED_LIVE.try_with(|l| {
                let now = l.get() + bytes;
                l.set(now);
                let _ = TL_ARMED_PEAK.try_with(|p| p.set(p.get().max(now)));
            });
        }
    }

    fn tl_shrink(bytes: usize) {
        let _ = TL_LIVE.try_with(|c| c.set(c.get().saturating_sub(bytes)));
        if TL_ARMED.try_with(Cell::get).unwrap_or(false) {
            let _ = TL_ARMED_LIVE.try_with(|l| l.set(l.get().saturating_sub(bytes)));
        }
    }

    // SAFETY: every call is forwarded unchanged to `System`, which upholds the `GlobalAlloc`
    // contract; the bookkeeping uses only atomic counters and const-initialized thread-locals read
    // with `try_with` (never allocating, safe on thread teardown), and a refused growth returns
    // null as the contract allows.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if !global_grow(layout.size()) {
                return std::ptr::null_mut();
            }
            let pointer = System.alloc(layout);
            if pointer.is_null() {
                global_shrink(layout.size());
            } else {
                tl_grow(layout.size());
            }
            pointer
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if !global_grow(layout.size()) {
                return std::ptr::null_mut();
            }
            let pointer = System.alloc_zeroed(layout);
            if pointer.is_null() {
                global_shrink(layout.size());
            } else {
                tl_grow(layout.size());
            }
            pointer
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            tl_shrink(layout.size());
            global_shrink(layout.size());
            System.dealloc(pointer, layout)
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if new_size > layout.size() {
                if !global_grow(new_size - layout.size()) {
                    return std::ptr::null_mut();
                }
            } else {
                global_shrink(layout.size() - new_size);
            }
            let moved = System.realloc(pointer, layout, new_size);
            if moved.is_null() {
                if new_size > layout.size() {
                    global_shrink(new_size - layout.size());
                } else {
                    GLOBAL_LIVE.fetch_add(layout.size() - new_size, Ordering::Relaxed);
                }
            } else {
                tl_shrink(layout.size());
                tl_grow(new_size);
            }
            moved
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    static GATE: Mutex<()> = Mutex::new(());

    /// Serializes all counting-allocator tests in this binary so measurements never interfere.
    pub fn gate() -> MutexGuard<'static, ()> {
        GATE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Scoped hard limit on process-wide live bytes; restores `usize::MAX` on drop.
    pub struct HardLimitGuard;

    impl Drop for HardLimitGuard {
        fn drop(&mut self) {
            HARD_LIMIT.store(usize::MAX, Ordering::Relaxed);
        }
    }

    /// Holds `gate()` and a scoped `HARD_LIMIT`. Field drop order restores `HARD_LIMIT` before
    /// releasing the mutex.
    pub struct ScopedGate {
        _limit: HardLimitGuard,
        _gate: MutexGuard<'static, ()>,
    }

    /// Acquire `gate()` and enforce `limit` on process-wide live bytes until dropped.
    pub fn gate_with_limit(limit: usize) -> ScopedGate {
        let g = gate();
        HARD_LIMIT.store(limit, Ordering::Relaxed);
        ScopedGate {
            _limit: HardLimitGuard,
            _gate: g,
        }
    }

    /// Current process-wide live bytes.
    pub fn global_live() -> usize {
        GLOBAL_LIVE.load(Ordering::Relaxed)
    }

    /// Peak live bytes above the level at entry, across all threads, while `f` runs.
    /// Caller must hold `gate()`.
    pub fn measured_global<T>(f: impl FnOnce() -> T) -> (T, usize) {
        let base = GLOBAL_LIVE.load(Ordering::Relaxed);
        GLOBAL_PEAK.store(base, Ordering::Relaxed);
        let value = f();
        (
            value,
            GLOBAL_PEAK.load(Ordering::Relaxed).saturating_sub(base),
        )
    }

    /// Live bytes allocated on this thread and not yet freed on it. Read it twice around a
    /// stretch of work with nothing printed in between (the capture buffer of the test harness
    /// grows on the printing thread), to measure what the stretch released.
    pub fn thread_live() -> usize {
        TL_LIVE.with(Cell::get)
    }

    /// `(value, peak_growth, total_allocated, left_alive)` on this thread while `f` runs.
    pub fn measured_thread<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
        let before = TL_LIVE.with(Cell::get);
        TL_PEAK.with(|p| p.set(before));
        let total = TL_TOTAL.with(Cell::get);
        let value = f();
        let peak = TL_PEAK.with(Cell::get) - before;
        let allocated = TL_TOTAL.with(Cell::get) - total;
        let left = TL_LIVE.with(Cell::get).saturating_sub(before);
        (value, peak, allocated, left)
    }

    /// Peak live bytes allocated on this thread while `f` runs (armed mode: resets to 0 on entry).
    pub fn measured_thread_armed<T>(f: impl FnOnce() -> T) -> (T, usize) {
        TL_ARMED_LIVE.with(|l| l.set(0));
        TL_ARMED_PEAK.with(|p| p.set(0));
        TL_ARMED.with(|a| a.set(true));
        let value = f();
        TL_ARMED.with(|a| a.set(false));
        (value, TL_ARMED_PEAK.with(Cell::get))
    }
}

mod archive_tile_memory;
mod basis_filter;
mod excited_gradient_memory;
mod nao_ae_crystal_state_memory;
mod parquet_errors;
mod parquet_memory;
mod paw_onecenter_memory;
mod paw_record_memory;
mod periodic_bloch_force;
mod periodic_description_memory;
mod periodic_irrep_blocks_memory;
mod periodic_load_memory;
mod periodic_node_map_memory;
mod periodic_pair_engine_memory;
mod periodic_state_memory;
mod periodic_stress_memory;
mod two_body_memory;
mod variational_gradient_factor_memory;
