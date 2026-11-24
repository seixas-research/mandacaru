//! The memory of the streamed pair engine of the PAW-LCAO supercell's analytic force
//! (`molecular::periodic::paw::two_body_gradient`, `periodic::wannier::downfold::basis`, FF-5c):
//! the force's Coulomb forms are contracted a block at a time, so the stage holds no object
//! indexed by the number of forms, and its heap and its reservation are the same at ten forms as
//! at a hundred. The frame's functions on the grid are formed a block of grid points at a time
//! from the Bloch samples, by every sweep of the grid that reads them (FF-5f; FF-5d held them
//! whole, once), and a pass forms the moving functions a block at a time from the derivative
//! states, so no function of the frame is held on the grid. The force of an integrals object reads the grid tables and the setup of
//! the energy engine it keeps (`PawSupercellSource::engine`, FF-5e) instead of building its own
//! (the compensation shapes alone are `channels x points x 16` bytes): the same force, a smaller
//! heap, and an engine of another supercell is refused by name.
//!
//! The probes (`#[ignore]`) print the live heap of the call above its entry level (a counting
//! allocator, process-wide, the contract of `periodic_bloch_force.rs` in
//! `crates/mandacaru-kernels/SAFETY.md`) for a full-space frame (`r = N m` orbitals) and `f`
//! symmetric forms, and the forces to 17 digits (the frozen numbers of a change to the engine).
//! Needs `MANDACARU_PAW_PATH`; run each test alone.
mod paw_supercell_support;
mod setup_shells_support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use mandacaru_core::periodic::wannier::downfold::basis::FORM_BLOCK;
use mandacaru_core::{
    molecular::{
        periodic::paw::{two_body_energies, two_body_gradient, two_body_gradient_on, PawSupercell},
        MolecularIntegrals,
    },
    periodic::setup::PeriodicSetup,
    Context,
};
use nalgebra::DMatrix;
use paw_supercell_support::{cells_of, hydrogen_chain_cell};
use std::sync::Arc;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Live bytes past which an allocation fails: a run that is too big stops its process instead of
/// swapping the machine.
const HARD_LIMIT: usize = 2 << 30;

fn grow(size: usize) -> bool {
    let now = LIVE.fetch_add(size, Ordering::Relaxed) + size;
    if now > HARD_LIMIT {
        LIVE.fetch_sub(size, Ordering::Relaxed);
        return false;
    }
    PEAK.fetch_max(now, Ordering::Relaxed);
    true
}

fn shrink(size: usize) {
    LIVE.fetch_sub(size, Ordering::Relaxed);
}

// SAFETY: every call is forwarded unchanged to `System`, which upholds the `GlobalAlloc`
// contract; the additions are atomic counters that never allocate, and a refused growth returns
// null as the contract allows.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !grow(layout.size()) {
            return std::ptr::null_mut();
        }
        let pointer = System.alloc(layout);
        if pointer.is_null() {
            shrink(layout.size());
        }
        pointer
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !grow(layout.size()) {
            return std::ptr::null_mut();
        }
        let pointer = System.alloc_zeroed(layout);
        if pointer.is_null() {
            shrink(layout.size());
        }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        shrink(layout.size());
        System.dealloc(pointer, layout)
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() {
            if !grow(new_size - layout.size()) {
                return std::ptr::null_mut();
            }
        } else {
            shrink(layout.size() - new_size);
        }
        let moved = System.realloc(pointer, layout, new_size);
        if moved.is_null() {
            if new_size > layout.size() {
                shrink(new_size - layout.size());
            } else {
                LIVE.fetch_add(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        moved
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

static GATE: Mutex<()> = Mutex::new(());

fn gate() -> MutexGuard<'static, ()> {
    GATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Peak live bytes above the level at entry, on every thread, while `f` runs.
fn measured<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let value = f();
    (value, PEAK.load(Ordering::Relaxed).saturating_sub(base))
}

/// The H2 chain (one s function per atom) on a mesh of `cells` cells along `a1`.
fn chain(ctx: &Context, cells: usize) -> (PeriodicSetup, [usize; 3], usize) {
    let setup = cells_of(ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let mesh = [cells, 1, 1];
    let rows = PawSupercell::new(ctx, &setup, mesh)
        .unwrap()
        .overlap
        .nrows();
    (setup, mesh, rows)
}

/// A frame of `rows x r` raw-AO coefficients (the identity with a smooth perturbation).
fn frame(rows: usize, r: usize) -> DMatrix<f64> {
    DMatrix::from_fn(rows, r, |i, j| {
        let diagonal = if i == j { 1. } else { 0. };
        diagonal + 0.1 * (0.7 * i as f64 + 1.3 * j as f64 + 0.2).sin()
    })
}

/// `count` symmetric forms over `r` orbitals (the `r (r + 1) / 2` exchange pairs of a closed
/// shell come first, then repeated), with signed weights.
fn forms(r: usize, count: usize) -> Vec<(f64, DMatrix<f64>)> {
    let pairs: Vec<(usize, usize)> = (0..r).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    (0..count)
        .map(|k| {
            let (i, j) = pairs[k % pairs.len()];
            let mut x = DMatrix::<f64>::zeros(r, r);
            if i == j {
                x[(i, i)] = 1.;
            } else {
                x[(i, j)] = std::f64::consts::FRAC_1_SQRT_2;
                x[(j, i)] = std::f64::consts::FRAC_1_SQRT_2;
            }
            (if k % 2 == 0 { -2. } else { 1.5 }, x)
        })
        .collect()
}

/// One call with `f` forms over a full-space frame of a chain built by [`chain`]: the rows of the
/// frame, the heap of the call above its entry, the reserved peak of its context, the time, and
/// the forces.
fn run(
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    rows: usize,
    f: usize,
) -> (usize, usize, usize, f64, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let frame = frame(rows, rows);
    let forms = forms(rows, f);
    let start = Instant::now();
    let (gradient, heap) = measured(|| two_body_gradient(&ctx, setup, mesh, &frame, &forms));
    let gradient = gradient.unwrap();
    (
        rows,
        heap,
        ctx.memory_peak(),
        start.elapsed().as_secs_f64(),
        gradient.functions,
        gradient.shapes,
    )
}

/// [`run`] on a chain of `cells` cells built for the call.
fn call(cells: usize, f: usize) -> (usize, usize, usize, f64, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (setup, mesh, rows) = chain(&ctx, cells);
    run(&setup, mesh, rows, f)
}

fn print(label: &str, cells: usize, f: usize) {
    let (r, heap, reserved, seconds, functions, shapes) = call(cells, f);
    println!(
        "PROBE {label}: cells {cells} r {r} forms {f}: heap {heap} B ({:.2} B/m^4), reserved peak {reserved} B, {seconds:.1} s",
        heap as f64 / (r as f64).powi(4)
    );
    for (atom, (a, b)) in functions.iter().zip(&shapes).enumerate() {
        println!("FORCE {label} {cells} {f} atom {atom}: functions {:.17e} {:.17e} {:.17e} shapes {:.17e} {:.17e} {:.17e}", a[0], a[1], a[2], b[0], b[1], b[2]);
    }
}

/// The frozen forces of two small cells (every form of a full-space closed shell).
#[test]
#[ignore = "probe: prints the frozen forces; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact frozen_forces --nocapture"]
fn frozen_forces() {
    let _gate = gate();
    print("frozen", 2, 10);
    print("frozen", 3, 21);
}

/// The heap of the call at one form and at every form of the closed shell, on growing cells.
#[test]
#[ignore = "probe: prints the heap by form count; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact heap_by_form_count --nocapture"]
fn heap_by_form_count() {
    let _gate = gate();
    for cells in [2, 3, 4] {
        let r = 2 * cells;
        for f in [1, r * (r + 1) / 2] {
            print("heap", cells, f);
        }
    }
}

/// The same call at more forms, on larger cells (the m^4 coefficient of the stage).
#[test]
#[ignore = "probe: prints the heap by form count on larger cells; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact heap_on_larger_cells --nocapture"]
fn heap_on_larger_cells() {
    let _gate = gate();
    for cells in [6, 8] {
        let r = 2 * cells;
        for f in [1, r * (r + 1) / 2] {
            print("larger", cells, f);
        }
    }
}

/// The peak resident set of the energy path: the supercell's integrals, built and factored
/// (`/usr/bin/time -l` on this test alone gives the number).
fn integrals(cells: usize) -> (Context, Arc<PeriodicSetup>, [usize; 3], MolecularIntegrals) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let setup = Arc::new(cells_of(
        &ctx,
        "lda-sr",
        false,
        &hydrogen_chain_cell(),
        1,
        [0.; 3],
    ));
    let mesh = [cells, 1, 1];
    let integrals = MolecularIntegrals::paw_supercell(&ctx, setup.clone(), mesh, None).unwrap();
    let _ = integrals.eri().unwrap();
    (ctx, setup, mesh, integrals)
}

fn rss_energy_at(cells: usize) {
    let _gate = gate();
    let start = Instant::now();
    let (ctx, _, _, integrals) = integrals(cells);
    println!(
        "RSS energy: m {}, reserved peak {} B, {:.1} s",
        integrals.m(),
        ctx.memory_peak(),
        start.elapsed().as_secs_f64()
    );
}

/// The energy path's state, then the pair engine at `f` forms of a full-space closed shell (all of
/// them when `f` is `None`): on grid tables and a setup of its own (`shared` false) or on the
/// energy engine's (`shared` true, what `fixed_density_gradient` does).
fn rss_force_at(cells: usize, f: Option<usize>, shared: bool) {
    let _gate = gate();
    let start = Instant::now();
    let (ctx, setup, mesh, integrals) = integrals(cells);
    let r = integrals.m();
    let held = ctx.memory_peak();
    let frame = frame(r, r);
    let forms = forms(r, f.unwrap_or(r * (r + 1) / 2));
    let call = Instant::now();
    let (gradient, heap) = measured(|| {
        if shared {
            let engine = &integrals.paw_supercell.as_ref().unwrap().engine;
            two_body_gradient_on(&ctx, &setup, mesh, &frame, &forms, engine)
        } else {
            two_body_gradient(&ctx, &setup, mesh, &frame, &forms)
        }
    });
    let seconds = call.elapsed().as_secs_f64();
    let gradient = gradient.unwrap();
    println!(
        "RSS force ({}): m {r}, forms {}, energy state reserved peak {held} B, whole reserved peak {} B, engine heap {heap} B, {:.1} s in all, the force call {seconds:.2} s, force {:.12e}",
        if shared { "energy engine's tables" } else { "own tables" },
        forms.len(),
        ctx.memory_peak(),
        start.elapsed().as_secs_f64(),
        gradient.functions[0][0] + gradient.shapes[0][0]
    );
}

#[test]
#[ignore = "probe: the energy path's peak RSS (m = 12); run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_energy --nocapture"]
fn rss_energy() {
    rss_energy_at(6);
}

#[test]
#[ignore = "probe: the force path's peak RSS (the energy path's state, then the pair engine at every form of a full-space closed shell, m = 12); run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_force --nocapture"]
fn rss_force() {
    rss_force_at(6, None, false);
}

#[test]
#[ignore = "probe: the energy path's peak RSS on the larger cell (m = 16); run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_energy_larger --nocapture"]
fn rss_energy_larger() {
    rss_energy_at(8);
}

#[test]
#[ignore = "probe: the force path's peak RSS on the larger cell (m = 16, two blocks of forms: the heap does not follow the number of forms); run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_force_larger --nocapture"]
fn rss_force_larger() {
    rss_force_at(8, Some(2 * FORM_BLOCK), false);
}

#[test]
#[ignore = "probe: the force path's peak RSS on the energy engine's tables (m = 12, every form); run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_force_shared --nocapture"]
fn rss_force_shared() {
    rss_force_at(6, None, true);
}

#[test]
#[ignore = "probe: the force path's peak RSS on the energy engine's tables (m = 16, two blocks of forms); run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_force_shared_larger --nocapture"]
fn rss_force_shared_larger() {
    rss_force_at(8, Some(2 * FORM_BLOCK), true);
}

#[test]
#[ignore = "probe: the energy path's peak RSS on the largest cell (m = 24); run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_energy_largest --nocapture"]
fn rss_energy_largest() {
    rss_energy_at(12);
}

#[test]
#[ignore = "probe: the force path's peak RSS on the largest cell (m = 24, one block of forms), own tables; run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_force_largest --nocapture"]
fn rss_force_largest() {
    rss_force_at(12, Some(FORM_BLOCK), false);
}

#[test]
#[ignore = "probe: the force path's peak RSS on the largest cell (m = 24, one block of forms), the energy engine's tables; run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_force_shared_largest --nocapture"]
fn rss_force_shared_largest() {
    rss_force_at(12, Some(FORM_BLOCK), true);
}

#[test]
#[ignore = "probe: the force path's time on the largest cell (m = 24, two blocks of forms), the energy engine's tables, against rss_force_shared_largest (one block): the time of a block of forms; run: MANDACARU_PAW_PATH=... /usr/bin/time -l cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact rss_force_shared_largest_twice --nocapture"]
fn rss_force_shared_largest_twice() {
    rss_force_at(12, Some(2 * FORM_BLOCK), true);
}

/// The regression test: the heap and the reserved peak of the engine do not grow with the number
/// of forms. Before FF-5c the stage held `(2r)^2` complex weights, `r^2` base weights, the dense
/// `r x r` matrices and `2 r^2` contracted values of every form at once (113 `r^2` bytes a form
/// measured, 69 B/m^4 at `f = m^2/2` with the forms'); now it holds one block of [`FORM_BLOCK`] forms. A chain
/// of one cell (`r = 2`) with 8 and with 200 forms (the three distinct pairs repeated): the heap
/// of the call is the same to the byte (the slope measured before the change, 113 `r^2` bytes a
/// form, would make it about 90 kB larger), the reserved peak is equal.
#[test]
#[ignore = "slow: 8 to 16 s (two calls of the engine on one cell, measured 2026-11-23 before and after FF-5d, under load); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact the_pair_engine_holds_no_object_indexed_by_the_form_count"]
fn the_pair_engine_holds_no_object_indexed_by_the_form_count() {
    let _gate = gate();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (setup, mesh, rows) = chain(&ctx, 1);
    let (_, few, few_reserved, _, _, _) = run(&setup, mesh, rows, FORM_BLOCK);
    let (_, many, many_reserved, _, _, _) = run(&setup, mesh, rows, 25 * FORM_BLOCK);
    println!("heap: {few} B at {FORM_BLOCK} forms, {many} B at 200; reserved peak {few_reserved} and {many_reserved} B");
    assert_eq!(
        few_reserved, many_reserved,
        "the reserved peak follows the number of forms"
    );
    assert!(
        many <= few + 8 * 1024,
        "the heap follows the number of forms: {few} B at {FORM_BLOCK}, {many} B at 200"
    );
}

/// The force's frozen numbers on two cells (`r = 4`, ten forms: [`frozen_forces`]), per atom the
/// motion of the functions and of the shapes (Ha/Bohr), from before FF-5f, when the frame's
/// functions were held whole on the grid.
const FROZEN: [([f64; 3], [f64; 3]); 2] = [
    (
        [
            4.44271843686945070e-2,
            -1.15452263915870735e-3,
            -1.44791525449837412e-4,
        ],
        [
            -1.15514384288819280e-3,
            -9.47984560862678019e-5,
            3.78378548114180543e-6,
        ],
    ),
    (
        [
            -4.39151043969664145e-2,
            1.16008080632229167e-3,
            1.42035905656462738e-4,
        ],
        [
            6.43098946716836478e-4,
            8.89419608285069006e-5,
            -9.96332829186381627e-7,
        ],
    ),
];

/// The force with the Bloch samples in memory and on disk (an offload threshold of 0 archives every
/// bulk array: the samples are read in small ranges from the archive by every sweep): the time of
/// the call, the bytes archived, the force.
#[test]
#[ignore = "probe: the force call with the Bloch samples in memory and archived (m = 12, 8 forms); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_pair_engine_memory -- --ignored --exact force_with_archived_samples --nocapture"]
fn force_with_archived_samples() {
    let _gate = gate();
    for offload in [usize::MAX, 0] {
        let ctx = Context::with_offload(Some(2), 2 << 30, offload).unwrap();
        let (setup, mesh, rows) = chain(&ctx, 6);
        let (frame, forms) = (frame(rows, rows), forms(rows, FORM_BLOCK));
        let start = Instant::now();
        let gradient = two_body_gradient(&ctx, &setup, mesh, &frame, &forms).unwrap();
        println!(
            "PROBE archived samples: offload {offload}: {} B archived, the force call {:.2} s, force {:.12e}",
            ctx.archived_bytes(),
            start.elapsed().as_secs_f64(),
            gradient.functions[0][0] + gradient.shapes[0][0]
        );
    }
}

/// The force's engine forms the frame's functions a block of grid points at a time, from the
/// Bloch samples, and holds none of them on the grid: a call at `r = 8`, eight forms, four cells
/// holds 5.40 times the frame's functions on the grid (`r` functions of the supercell's points,
/// 16 bytes each, 3 276 800 B) in all (17 704 898 B), where it held 6.31 times before (20 673 450
/// B, the frame's functions held whole once, with the potentials, one block of the moving
/// functions and the tables of the pair engine); the bound is 5.8. The numbers stay: the forces
/// of two cells are those of the frame held whole (the `FROZEN` ones, to 1e-12 Ha/Bohr; the
/// values of a block are those of the whole functions to the bit, the sums over the grid are
/// taken in the order of the blocks).
#[test]
fn the_force_engine_forms_the_frames_functions_by_blocks_of_grid_points() {
    let _gate = gate();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let cells = 4;
    let (setup, mesh, rows) = chain(&ctx, cells);
    let (_, heap, ..) = run(&setup, mesh, rows, FORM_BLOCK);
    let functions = rows * setup.grid.index.points() * cells * 16;
    println!(
        "heap: force {heap} B, {:.3} of the {functions} B of the frame's functions",
        heap as f64 / functions as f64
    );
    assert!(
        (heap as f64) < 5.8 * functions as f64,
        "the force's engine holds {heap} B: the frame's functions ({functions} B) are held whole again"
    );
    let (_, _, _, _, moved, shapes) = call(2, 10);
    let miss = FROZEN
        .iter()
        .zip(moved.iter().zip(&shapes))
        .flat_map(|((f, s), (g, t))| {
            (0..3).flat_map(move |x| [(f[x] - g[x]).abs(), (s[x] - t[x]).abs()])
        })
        .fold(0f64, f64::max);
    println!("largest difference from the frozen forces {miss:e} Ha/Bohr");
    assert!(
        miss <= 1e-12,
        "the force moved by {miss:e} Ha/Bohr from the frozen numbers"
    );
}

/// The energies of more forms than one block are those of the same forms taken in lists shorter
/// than a block, entry for entry and to the bit (each form's value does not see the others in
/// its call): the multi-block path of `two_body_energies`, which no gradient reaches.
#[test]
fn the_energies_of_many_forms_are_those_of_their_blocks() {
    let _gate = gate();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (setup, mesh, rows) = chain(&ctx, 1);
    let frame = frame(rows, rows);
    let all = forms(rows, 2 * FORM_BLOCK + 4);
    let together = two_body_energies(&ctx, &setup, mesh, &frame, &all).unwrap();
    assert_eq!(together.len(), all.len());
    let mut apart = Vec::new();
    for part in [
        &all[..FORM_BLOCK - 1],
        &all[FORM_BLOCK - 1..2 * FORM_BLOCK - 1],
        &all[2 * FORM_BLOCK - 1..],
    ] {
        assert!(part.len() <= FORM_BLOCK);
        apart.extend(two_body_energies(&ctx, &setup, mesh, &frame, &part.to_vec()).unwrap());
    }
    println!("energies of {} forms: {:?}", all.len(), &together[..3]);
    assert_eq!(
        together, apart,
        "a form's energy depends on the block it is in"
    );
}

/// The force on the energy engine's grid tables and setup is the force on tables of its own to
/// the bit (the tables are the same numbers), and the call holds less: it does not build the
/// supercell grid again. Two cells (`r = 4`), ten forms; the heap saved is at least one complex
/// function on the supercell's grid (the compensation shapes alone are several: `channels x
/// points x 16` bytes).
#[test]
fn the_force_on_the_energy_engines_tables_is_the_force_on_its_own_and_holds_less() {
    let _gate = gate();
    let (ctx, setup, mesh, integrals) = integrals(2);
    let r = integrals.m();
    let frame = frame(r, r);
    let forms = forms(r, 10);
    let engine = &integrals.paw_supercell.as_ref().unwrap().engine;
    let (own, own_heap) = measured(|| two_body_gradient(&ctx, &setup, mesh, &frame, &forms));
    let (shared, shared_heap) =
        measured(|| two_body_gradient_on(&ctx, &setup, mesh, &frame, &forms, engine));
    let (own, shared) = (own.unwrap(), shared.unwrap());
    let miss = own
        .functions
        .iter()
        .chain(&own.shapes)
        .zip(shared.functions.iter().chain(&shared.shapes))
        .flat_map(|(a, b)| (0..3).map(move |x| (a[x] - b[x]).abs()))
        .fold(0f64, f64::max);
    let function = 16 * integrals.grid.index.shape().iter().product::<usize>();
    println!(
        "own tables {own_heap} B, energy engine's {shared_heap} B, saved {} B; largest force difference {miss:e}",
        own_heap.saturating_sub(shared_heap)
    );
    assert!(miss <= 1e-12, "the forces differ by {miss:e} Ha/Bohr");
    assert!(
        own_heap > shared_heap + function,
        "the call on the energy engine's tables holds {shared_heap} B, on its own {own_heap} B"
    );
}

/// The tables of another supercell are refused by name, not read.
#[test]
fn the_tables_of_another_supercell_are_refused_by_name() {
    let _gate = gate();
    let (ctx, _, _, one_cell) = integrals(1);
    let (setup, mesh, rows) = chain(&ctx, 2);
    let engine = &one_cell.paw_supercell.as_ref().unwrap().engine;
    let error = two_body_gradient_on(
        &ctx,
        &setup,
        mesh,
        &frame(rows, rows),
        &forms(rows, 2),
        engine,
    )
    .err()
    .expect("an engine of a one-cell supercell must not serve two cells");
    assert!(
        error.to_string().contains("shared supercell engine"),
        "the refusal does not name the engine: {error}"
    );
}
