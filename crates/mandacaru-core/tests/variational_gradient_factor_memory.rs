//! The memory of the factor-contracted relaxation of the variational gradient (FF-2, gates G-F2
//! (a) and (c)): on a synthetic Cholesky-factored Coulomb pair matrix of `m` orbitals, a closed-shell
//! reference and an MP2 active space, the whole relaxation (`closed_shell::relax`: the model
//! block, the MP2 amplitudes and their Lagrangian, the Fock-type responses, the CPHF Hessian and
//! its solve) holds nothing but the factors the energy calculation already holds, `m x m`
//! matrices, the `(o v)^2` amplitude pieces and the forms. The dense frame it replaces needs
//! `32 m^4` bytes (2.7 GB at `m = 96`).
//!
//! This binary installs a counting global allocator (process-wide atomics; contract in
//! `crates/mandacaru-kernels/SAFETY.md`) so the live bytes of the relaxation are measured, not
//! inferred from the reservation, and refuses allocations past 2 GB so a run that is too big stops
//! the process instead of the machine swapping. The factors are random (`rank = ratio x pairs`,
//! the Cholesky rank of a real molecule is 0.72 to 1 of the pairs): the relaxation needs a
//! stationary reference, which is built exactly (`h` chosen so the Fock matrix is diagonal in the
//! chosen orbitals), not converged.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use mandacaru_core::{
    molecular::{
        integrals::{cholesky_from_columns, Eri, PairColumns},
        variational_gradient::{
            closed_shell::{relax, ClosedShell, Rotation},
            cphf::{self, Closed},
            kernels::{coulomb_exchange, fock_response, Factors},
        },
    },
    Context,
};
use nalgebra::{DMatrix, DVector};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Live bytes past which an allocation fails.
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

fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

fn megabytes(bytes: usize) -> f64 {
    bytes as f64 / 1048576.
}

/// Deterministic pseudo-random numbers in `[-1, 1]`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
}

/// A Cholesky-factored pair matrix of `m` orbitals: `ratio x m (m + 1) / 2` random vectors.
fn factored(ctx: &Context, m: usize, ratio: f64, rng: &mut Rng) -> Eri {
    let pairs = m * (m + 1) / 2;
    let rank = ((ratio * pairs as f64) as usize).max(1);
    let scale = (0.45 / rank as f64).sqrt();
    let mut factors = ctx.allocate::<f64>(pairs * rank).unwrap();
    for value in factors.as_mut_slice() {
        *value = scale * rng.next();
    }
    let pivots = ctx.allocate::<usize>(rank).unwrap();
    Eri::Cholesky {
        m,
        rank,
        factors,
        residual: None,
        pivots,
    }
}

/// A positive semi-definite pair matrix `F F^T` of rank `rank`, read one column at a time: the
/// `PairColumns` provider of a source that has no grid to integrate on.
struct Columns {
    m: usize,
    f: DMatrix<f64>,
}

impl PairColumns for Columns {
    fn m(&self) -> usize {
        self.m
    }
    fn diagonal(&self) -> mandacaru_core::Result<Vec<f64>> {
        Ok((0..self.f.nrows())
            .map(|a| self.f.row(a).norm_squared())
            .collect())
    }
    fn column(&self, pivot: usize) -> mandacaru_core::Result<Vec<f64>> {
        let row = self.f.row(pivot).transpose();
        Ok((&self.f * row).as_slice().to_vec())
    }
    fn departures(&self) -> (f64, f64) {
        (0., 0.)
    }
}

/// The factors of a synthetic `PairColumns` of `rank` random vectors, by the pivoted Cholesky of
/// the energy path (`cholesky_from_columns`).
fn from_columns(ctx: &Context, m: usize, rank: usize, rng: &mut Rng) -> Eri {
    let pairs = m * (m + 1) / 2;
    let scale = (0.45 / rank as f64).sqrt();
    let f = DMatrix::from_fn(pairs, rank, |_, _| scale * rng.next());
    cholesky_from_columns(ctx, &Columns { m, f }, 1e-12, None).unwrap()
}

/// The report of one relaxation.
struct Measured {
    factors: usize,
    peak: usize,
    reserved: usize,
    forms: usize,
    seconds: f64,
}

/// The relaxation of `o` doubly occupied orbitals with the first frozen and an MP2 selection
/// (`active` orbitals), on `m` orbitals whose factors have rank `ratio` of the pairs, under a
/// `Context` of `budget` bytes.
fn relaxation(m: usize, o: usize, active: usize, ratio: f64, budget: usize) -> Measured {
    relaxation_of(m, o, active, budget, |ctx, rng| {
        factored(ctx, m, ratio, rng)
    })
}

/// [`relaxation`] on the factors `build` makes in the `Context`.
fn relaxation_of(
    m: usize,
    o: usize,
    active: usize,
    budget: usize,
    build: impl FnOnce(&Context, &mut Rng) -> Eri,
) -> Measured {
    let started = std::time::Instant::now();
    let mut rng = Rng(11);
    let ctx = Context::new(Some(2), budget).unwrap();
    let v = m - o;
    let base = live();
    let eri = build(&ctx, &mut rng);
    let factors_bytes = live() - base;
    let c = DMatrix::from_fn(m, m, |_, _| rng.next()).qr().q();
    let energies: Vec<f64> = (0..m)
        .map(|p| {
            if p < o {
                -2. + 0.15 * p as f64
            } else {
                0.5 + 0.02 * p as f64
            }
        })
        .collect();
    // h chosen so that the Fock matrix of the determinant is exactly diag(energies) in `c`:
    // h = c diag(eps) c^T - (2 J - K)(P).
    let identity = DMatrix::<f64>::identity(m, m);
    let occupied = c.columns(0, o).into_owned();
    let density = &occupied * occupied.transpose();
    let (j, k) = coulomb_exchange(&eri, &identity, &density);
    let one = &c * DMatrix::from_diagonal(&DVector::from_vec(energies.clone())) * c.transpose()
        - (j * 2. - k);
    // The MP2 densities of the canonical orbitals and the natural orbitals diagonalizing them.
    let (co, cv) = (c.columns(0, o).into_owned(), c.columns(o, v).into_owned());
    let (rotation, occupations, correlation, keep) = {
        let factors = Factors::new(&eri).unwrap();
        let iajb = factors.ov_matrix(&co, &cv);
        let idx = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
        let mut amp = vec![0.; o * o * v * v];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        amp[idx(i, j, a, b)] = iajb[(i * v + a, j * v + b)]
                            / (energies[i] + energies[j] - energies[o + a] - energies[o + b]);
                    }
                }
            }
        }
        let tilde = |i, j, a, b| 2. * amp[idx(i, j, a, b)] - amp[idx(i, j, b, a)];
        let mut correlation = 0.;
        let mut dvv = DMatrix::<f64>::zeros(v, v);
        let mut doo = DMatrix::<f64>::zeros(o, o);
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        correlation += tilde(i, j, a, b) * iajb[(i * v + a, j * v + b)];
                        let x = tilde(i, j, a, b);
                        for e in 0..v {
                            dvv[(a, e)] +=
                                x * amp[idx(i, j, e, b)] + tilde(i, j, e, b) * amp[idx(i, j, a, b)];
                        }
                        for l in 0..o {
                            doo[(i, l)] -=
                                x * amp[idx(l, j, a, b)] + tilde(l, j, a, b) * amp[idx(i, j, a, b)];
                        }
                    }
                }
            }
        }
        // Natural orbitals: the frozen orbital 0 stays, the others of each block are rotated;
        // occupations in descending order within the virtual block.
        let keep: Vec<usize> = (1..o).collect();
        let local = DMatrix::from_fn(keep.len(), keep.len(), |a, b| doo[(keep[a], keep[b])]);
        let (occ_values, occ_vectors) = mandacaru_core::math::linalg::real_eigen(local).unwrap();
        let (vir_values, vir_vectors) = mandacaru_core::math::linalg::real_eigen(dvv).unwrap();
        let mut rotation = DMatrix::<f64>::zeros(m, m);
        let mut occupations = vec![0.; m];
        rotation[(0, 0)] = 1.;
        occupations[0] = 2.;
        for (a, &ia) in keep.iter().enumerate() {
            for (b, &ib) in keep.iter().enumerate() {
                rotation[(ia, ib)] = occ_vectors[(a, b)];
            }
            occupations[ia] = 2. + occ_values[a];
        }
        for a in 0..v {
            // descending natural occupation
            let source = v - 1 - a;
            for b in 0..v {
                rotation[(o + b, o + a)] = vir_vectors[(b, source)];
            }
            occupations[o + a] = vir_values[source];
        }
        (rotation, occupations, correlation, keep)
    };
    let _ = keep;
    // The active space: every orbital but the frozen one among the occupied, then the leading
    // virtual natural orbitals.
    let frozen = [0usize];
    let orbitals: Vec<usize> = (1..o).chain(o..o + active).collect();
    let na = orbitals.len();
    let mut state = Rng(5);
    let mut active_one = vec![0.; na * na];
    for p in 0..na {
        for q in 0..=p {
            let value = 0.1 * state.next() + if p == q { 1.0 } else { 0. };
            active_one[p * na + q] = value;
            active_one[q * na + p] = value;
        }
    }
    let active_two: Vec<f64> = (0..na.pow(4)).map(|_| 0.05 * state.next()).collect();
    let before = live();
    let (relaxed, peak) = measured(|| {
        relax(
            &ctx,
            &ClosedShell {
                eri: &eri,
                one: &one,
                nuclear: 0.,
                orbitals: &c,
                energies: &energies,
                occupied: o,
                frozen: &frozen,
                active: &orbitals,
                rotation: Some(Rotation {
                    matrix: &rotation,
                    occupations: &occupations,
                    correlation,
                }),
                active_one: &active_one,
                active_two: &active_two,
                matrix_free_above: cphf::MATRIX_FREE_ABOVE,
            },
        )
        .unwrap()
    });
    let retained = live() - before;
    println!(
        "m = {m}, o = {o}, v = {v}, rank {} of {} pairs: factors {:.1} MB; the relaxation peaked at {:.1} MB above \
         them (reserved peak of the Context {:.1} MB, retained {:.2} MB in {} forms), stationarity {:.1e}, CPHF \
         residual {:.1e}, {:.0} s; the dense frame would need {:.0} MB",
        eri.factor_count().unwrap(),
        m * (m + 1) / 2,
        megabytes(factors_bytes),
        megabytes(peak),
        megabytes(ctx.memory_peak()),
        megabytes(retained),
        relaxed.forms.len(),
        relaxed.stationarity,
        relaxed.cphf_residual,
        started.elapsed().as_secs_f64(),
        megabytes(32 * m.pow(4)),
    );
    assert!(
        relaxed.stationarity < 1e-9,
        "the synthetic reference must be stationary"
    );
    let forms = relaxed.forms.len();
    drop(relaxed);
    drop(eri);
    Measured {
        factors: factors_bytes,
        peak,
        reserved: ctx.memory_peak(),
        forms,
        seconds: started.elapsed().as_secs_f64(),
    }
}

#[test]
fn the_matrix_free_cphf_solve_runs_on_the_96_orbital_reference_and_equals_the_stored_hessian() {
    let _gate = gate();
    let (m, o) = (96, 5);
    let mut rng = Rng(21);
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let eri = factored(&ctx, m, 0.1, &mut rng);
    let c = DMatrix::from_fn(m, m, |_, _| rng.next()).qr().q();
    let energies: Vec<f64> = (0..m)
        .map(|p| {
            if p < o {
                -2. + 0.15 * p as f64
            } else {
                0.5 + 0.02 * p as f64
            }
        })
        .collect();
    let hessian = Closed {
        eri: &eri,
        c: &c,
        o,
        energies: &energies,
    };
    let rhs = DVector::from_fn(o * (m - o), |_, _| rng.next());
    let (stored, stored_residual) = cphf::solve(&hessian, &rhs, usize::MAX).unwrap();
    let ((free, free_residual), peak) = measured(|| cphf::solve(&hessian, &rhs, 0).unwrap());
    let difference = (&stored - &free).abs().max();
    println!(
        "m = 96: stored Hessian residual {stored_residual:.1e}, matrix-free residual {free_residual:.1e}, \
         solutions differ by {difference:.2e}, the matrix-free solve peaked at {:.2} MB",
        megabytes(peak)
    );
    assert!(difference < 1e-10);
    assert!(peak < 64 << 20);
}

#[test]
#[ignore = "slow: 10 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test variational_gradient_factor_memory -- --ignored the_relaxation_of_96_orbitals_runs"]
fn the_relaxation_of_96_orbitals_runs_under_a_512_mb_context() {
    let _gate = gate();
    let measured = relaxation(96, 5, 6, 0.72, 512 << 20);
    // The factors, the held matrices and the forms: far below the 2.7 GB of the dense frame.
    assert!(measured.reserved < 512 << 20);
    assert!(measured.peak < 512 << 20, "{} MB", megabytes(measured.peak));
    assert!(measured.peak < 32 * 96usize.pow(4) / 4);
    let _ = (measured.factors, measured.forms, measured.seconds);
}

/// Gate G-F2 (a) as the plan words it: at `m = 96` on a synthetic `PairColumns`, the relaxation runs
/// under a 512 MB `Context` (here the factors come out of the pivoted Cholesky of the columns, 800
/// vectors of the 4656 pairs, so the rank is 17 percent; the 72 percent rank of a real molecule is
/// the test above).
#[test]
fn the_relaxation_of_96_orbitals_from_synthetic_pair_columns_runs_under_a_512_mb_context() {
    let _gate = gate();
    let measured = relaxation_of(96, 5, 6, 512 << 20, |ctx, rng| {
        from_columns(ctx, 96, 800, rng)
    });
    assert!(measured.reserved < 512 << 20);
    assert!(measured.peak < 512 << 20, "{} MB", megabytes(measured.peak));
}

/// The size of the factors against the largest basis a 2 GB run holds: the force adds `peak` to the
/// factors of the energy calculation, so the ceiling is where `factors + peak` reaches 2 GB.
#[test]
#[ignore = "slow: 28 s at m = 128, 87 s at 160, about 3 minutes at 176 (FF2_SIZES=128,160 selects the sizes); run: cargo test --profile release-test -p mandacaru-core --test variational_gradient_factor_memory -- --ignored the_largest_basis"]
fn the_largest_basis_the_relaxation_holds_under_2_gb() {
    let _gate = gate();
    let sizes: Vec<usize> = std::env::var("FF2_SIZES")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![128]);
    for m in sizes {
        let measured = relaxation(m, 5, 6, 0.72, 2 << 30);
        println!(
            "SIZE m = {m}: factors {:.0} MB, relaxation peak {:.0} MB above them ({:.1} percent of the factors), total {:.0} MB",
            megabytes(measured.factors),
            megabytes(measured.peak),
            100. * measured.peak as f64 / measured.factors as f64,
            megabytes(measured.factors + measured.peak)
        );
        assert!(measured.factors + measured.peak < 2 << 30);
    }
}

/// The heap each kernel of the relaxation takes above the factors, one stage at a time: the
/// record of where the remaining memory goes.
#[test]
#[ignore = "slow: 29 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test variational_gradient_factor_memory -- --ignored the_heap_of_each_stage"]
fn the_heap_of_each_stage_of_the_relaxation() {
    let _gate = gate();
    let (m, o, t) = (128usize, 5usize, 7usize);
    let v = m - o;
    let mut rng = Rng(31);
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let base = live();
    let eri = factored(&ctx, m, 0.72, &mut rng);
    let factors_bytes = live() - base;
    let c = DMatrix::from_fn(m, m, |_, _| rng.next()).qr().q();
    let energies: Vec<f64> = (0..m)
        .map(|p| {
            if p < o {
                -2. + 0.15 * p as f64
            } else {
                0.5 + 0.02 * p as f64
            }
        })
        .collect();
    let (co, cv) = (c.columns(0, o).into_owned(), c.columns(o, v).into_owned());
    let ct = c.columns(0, t).into_owned();
    let x = DMatrix::from_fn(m, m, |_, _| rng.next());
    let x = (&x + x.transpose()) * 0.5;
    let factors = Factors::new(&eri).unwrap();
    let report = |stage: &str, peak: usize| {
        println!(
            "STAGE {stage}: {:.2} MB above the factors ({:.1} MB)",
            megabytes(peak),
            megabytes(factors_bytes)
        );
    };
    let (_, peak) = measured(|| fock_response(&eri, &c, &x));
    report("J - K/2 of one matrix (one jk build)", peak);
    let (_, peak) = measured(|| factors.ov_matrix(&co, &cv));
    report("occupied-virtual integrals (ia|jb)", peak);
    let (_, peak) = measured(|| factors.model_block(&c, &ct));
    report("model block (r c|b d), t = 7", peak);
    let hessian = Closed {
        eri: &eri,
        c: &c,
        o,
        energies: &energies,
    };
    let rhs = DVector::from_fn(o * v, |_, _| rng.next());
    let (_, peak) = measured(|| cphf::solve(&hessian, &rhs, usize::MAX).unwrap());
    report("CPHF, stored Hessian (blocks of each factor)", peak);
    let (_, peak) = measured(|| cphf::solve(&hessian, &rhs, 0).unwrap());
    report("CPHF, matrix-free", peak);
}
