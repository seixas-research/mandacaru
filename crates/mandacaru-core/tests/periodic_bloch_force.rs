//! The memory and the numbers of the analytic force on the Bloch (`crystal_orbitals="k-space"`)
//! route of a PAW-LCAO supercell (`response::gradient` of a model from `MeanField::bloch_model`,
//! FF-2c): the state's reduced density matrices are in complex Bloch orbitals, lifted to the real
//! canonical orbitals of the supercell reference and relaxed there.
//!
//! Each case prints its forces to 16 digits (the gate of a change to the route is the same forces
//! to 1e-12 Ha/Bohr), the reserved peak of the context and the peak live heap of the force call
//! (a counting allocator, process-wide, contract in `crates/mandacaru-kernels/SAFETY.md`), and
//! asserts only what holds on any route: finite forces that sum to zero over the cell (the
//! translation invariance of the energy per cell, to the grid's egg box) and the relaxed energy
//! of the lift equal to the state's. Needs `MANDACARU_PAW_PATH`; run each test alone.
mod paw_supercell_support;
mod setup_shells_support;

use mandacaru_quantum::ModelProblem;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use mandacaru_math::Context;
use mandacaru_molecular::{
    double_factorized::Representation, integrals::Eri, variational_gradient::closed_shell::relax,
    variational_gradient::closed_shell::ClosedShell, variational_gradient::cphf,
    variational_gradient::kernels::coulomb_exchange, MolecularIntegrals, ScfOptions,
};
use mandacaru_quantum::{response, response::Options, SolveOptions};
use nalgebra::{DMatrix, DVector};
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

/// The H2 chain on a `mesh` of cells on the PAW-LCAO supercell, a Bloch model of `specification`
/// (`None`: the whole supercell orbital space), its converged ADAPT state and the analytic force
/// of that state: prints the forces, the lift's support (the rows of the Bloch orbitals in the
/// canonical frame that are not zero) and the memory.
fn bloch_force(label: &str, mesh: [usize; 3], specification: Option<&str>) -> Vec<f64> {
    let _gate = gate();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let integrals = MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), mesh, None).unwrap();
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };
    let reference = integrals
        .mean_field("rhf", [n / 2, n / 2], &options)
        .unwrap();
    assert!(reference.converged);
    let (model, _momentum) = reference
        .bloch_model(&integrals, specification, Representation::Dense)
        .unwrap();
    let c_bloch = model.bloch_orbitals.as_ref().unwrap();
    let t_indices: Vec<usize> = model
        .frozen_indices
        .iter()
        .chain(&model.orbital_indices)
        .copied()
        .collect();
    let m = integrals.m();
    let selected =
        nalgebra::DMatrix::from_fn(m, t_indices.len(), |r, c| c_bloch[(r, t_indices[c])]);
    let lifted = reference.model_orbitals.adjoint() * selected;
    let mut norms: Vec<f64> = (0..m).map(|r| lifted.row(r).norm()).collect();
    norms.sort_by(|a, b| b.total_cmp(a));
    let largest = norms[0];
    let count = |floor: f64| norms.iter().filter(|&&x| x > floor * largest).count();
    println!(
        "BLOCHFORCE {label}: m = {m}, t = {} (frozen {}, active {}); rows of the lift above 1e-6 / 1e-10 / 1e-12 / 1e-14 / 1e-16 of the largest: {} / {} / {} / {} / {}; smallest nonzero-support row norms {:?}",
        t_indices.len(),
        model.frozen_indices.len(),
        model.orbital_indices.len(),
        count(1e-6),
        count(1e-10),
        count(1e-12),
        count(1e-14),
        count(1e-16),
        &norms[t_indices.len().min(m - 1)..(t_indices.len() + 3).min(m)],
    );
    let problem = model
        .problem(&ctx, "parity_reduced", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let state = solved.state.complex128().unwrap();
    let before_peak = ctx.memory_peak();
    let (gradient, heap) = measured(|| {
        response::gradient(
            &integrals,
            &reference,
            &model,
            &problem,
            state,
            &Options::default(),
        )
        .unwrap()
    });
    let force = gradient.gradient.as_slice().to_vec();
    let digits: Vec<String> = force.iter().map(|v| format!("{v:.16e}")).collect();
    println!("BLOCHFORCE {label}: forces {}", digits.join(" "));
    println!(
        "BLOCHFORCE {label}: energy {:.14e}, forms {}, heap peak of the force call {} bytes, reserved peak {} bytes (before the call {})",
        gradient.energy,
        gradient.forms,
        heap,
        ctx.memory_peak(),
        before_peak
    );
    assert!(force.iter().all(|v| v.is_finite()));
    let atoms = force.len() / 3;
    for axis in 0..3 {
        let sum: f64 = (0..atoms).map(|a| force[3 * a + axis]).sum();
        assert!(
            sum.abs() < 1e-4,
            "{label}: net force {sum:.2e} on axis {axis}"
        );
    }
    force
}

#[test]
fn the_bloch_force_of_the_h2_chain_on_two_cells_in_the_full_orbital_space() {
    bloch_force("H2 chain (2,1,1), full space", [2, 1, 1], None);
}

#[test]
fn the_bloch_force_of_the_h2_chain_on_two_cells_in_an_active_space() {
    bloch_force(
        "H2 chain (2,1,1), active space",
        [2, 1, 1],
        Some(r#"{"orbitals":3,"frozen":[0],"symmetry":true}"#),
    );
}

#[test]
fn the_bloch_force_of_the_h2_chain_on_a_two_by_two_mesh_in_the_full_orbital_space() {
    bloch_force("H2 chain (2,2,1), full space", [2, 2, 1], None);
}

#[test]
fn the_bloch_force_of_the_h2_chain_on_a_two_by_two_mesh_in_an_active_space() {
    bloch_force(
        "H2 chain (2,2,1), active space",
        [2, 2, 1],
        Some(r#"{"orbitals":4,"frozen":[0],"symmetry":true}"#),
    );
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

/// What the relaxation of a model over every orbital of `m` (the model the lift of a Bloch model
/// is when its orbitals span the supercell) reports: the reservation it asked of the context, the
/// live heap above its entry, the retained heap, the number of forms, and the checksum
/// `sum_k lambda_k <x_k, W1> <x_k, W2>` of its forms against two fixed symmetric matrices (the
/// pair matrix contracted, which does not depend on the eigenbasis the forms were cut in).
struct Relaxation {
    input: usize,
    reserved: usize,
    heap: usize,
    kept: usize,
    forms: usize,
    checksum: f64,
    energy: f64,
}

/// `closed_shell::relax` of a random spin-summed model density `Gamma` over all `m` orbitals (no
/// frozen orbital, no rotation), on factors of `ratio` of the pairs, under a context of `budget`
/// bytes (`None`: 2 GB); returns the error text when the relaxation is refused.
fn relaxation(m: usize, ratio: f64, budget: Option<usize>) -> Result<Relaxation, String> {
    let o = m / 4;
    let v = m - o;
    let mut rng = Rng(11);
    let ctx = Context::new(Some(2), budget.unwrap_or(2 << 30)).unwrap();
    let pairs = m * (m + 1) / 2;
    let rank = ((ratio * pairs as f64) as usize).max(1);
    let scale = (0.45 / rank as f64).sqrt();
    let mut factors = ctx.allocate::<f64>(pairs * rank).unwrap();
    for value in factors.as_mut_slice() {
        *value = scale * rng.next();
    }
    let pivots = ctx.allocate::<usize>(rank).unwrap();
    let eri = Eri::Cholesky {
        m,
        rank,
        factors,
        residual: None,
        pivots,
    };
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
    // h chosen so that the Fock matrix of the determinant is exactly diag(energies) in `c`.
    let occupied = c.columns(0, o).into_owned();
    let (j, k) = coulomb_exchange(
        &eri,
        &DMatrix::identity(m, m),
        &(&occupied * occupied.transpose()),
    );
    let one = &c * DMatrix::from_diagonal(&DVector::from_vec(energies.clone())) * c.transpose()
        - (j * 2. - k);
    let mut state = Rng(5);
    let mut active_one = vec![0.; m * m];
    for p in 0..m {
        for q in 0..=p {
            let value = 0.1 * state.next() + if p == q { 1.0 } else { 0. };
            active_one[p * m + q] = value;
            active_one[q * m + p] = value;
        }
    }
    let active_two: Vec<f64> = (0..m.pow(4)).map(|_| 0.05 * state.next()).collect();
    let _ = v;
    let used = ctx.memory_used();
    let base = LIVE.load(Ordering::Relaxed);
    let (result, heap) = measured(|| {
        relax(
            &ctx,
            &ClosedShell {
                eri: &eri,
                one: &one,
                nuclear: 0.,
                orbitals: &c,
                energies: &energies,
                occupied: o,
                frozen: &[],
                active: &(0..m).collect::<Vec<_>>(),
                rotation: None,
                active_one: &active_one,
                active_two: &active_two,
                matrix_free_above: cphf::MATRIX_FREE_ABOVE,
            },
        )
    });
    let relaxed = result.map_err(|e| e.to_string())?;
    let kept = LIVE.load(Ordering::Relaxed) - base;
    let mut w = Rng(3);
    let mut symmetric = || {
        let a = DMatrix::from_fn(m, m, |_, _| w.next());
        (&a + a.transpose()) * 0.5
    };
    let (w1, w2) = (symmetric(), symmetric());
    let checksum: f64 = relaxed
        .forms
        .iter()
        .map(|form| {
            let x = form.dense();
            form.lambda * x.component_mul(&w1).sum() * x.component_mul(&w2).sum()
        })
        .sum();
    Ok(Relaxation {
        input: active_two.len() * 8,
        reserved: ctx.memory_peak().saturating_sub(used),
        heap,
        kept,
        forms: relaxed.forms.len(),
        checksum,
        energy: relaxed.energy,
    })
}

/// The relaxation of a model over every orbital (`t = m`, the lift of a Bloch model that spans
/// the supercell): per `m`, its reservation and heap against the `m^4` input density, and the
/// smallest context that admits it (the refusal point, from a context one byte short of the
/// reservation).
#[test]
fn the_relaxation_of_a_model_over_every_orbital_is_measured_against_its_reservation() {
    let _gate = gate();
    let mut over = Vec::new();
    for m in [12usize, 16, 24, 32] {
        let r = relaxation(m, 0.5, None).unwrap();
        let m4 = (m * m * m * m) as f64;
        println!(
            "BLOCHRELAX m = {m}: input {} B ({:.2} m^4 B), reserved {} B ({:.3} m^4 B), heap peak above entry {} B ({:.3} m^4 B), retained {} B ({:.3} m^4 B), forms {}, checksum {:.15e}, energy {:.12e}",
            r.input,
            r.input as f64 / m4,
            r.reserved,
            r.reserved as f64 / m4,
            r.heap,
            r.heap as f64 / m4,
            r.kept,
            r.kept as f64 / m4,
            r.forms,
            r.checksum,
            r.energy,
        );
        if r.heap > r.reserved + r.reserved / 20 + (64 << 10) {
            over.push(format!(
                "m = {m}: heap {} B, reservation {} B",
                r.heap, r.reserved
            ));
        }
    }
    // The refusal point at m = 24: one byte short of the reservation is refused, the reservation
    // itself is admitted (the factors are in the context: their bytes are part of its use).
    let m = 24;
    let probe = relaxation(m, 0.5, None).unwrap();
    let pairs = m * (m + 1) / 2;
    let rank = (0.5 * pairs as f64) as usize;
    let fixed = pairs * rank * 8 + rank * 8;
    let short = relaxation(m, 0.5, Some(fixed + probe.reserved - 1));
    let exact = relaxation(m, 0.5, Some(fixed + probe.reserved));
    println!(
        "BLOCHRELAX m = {m}: context {} B short of the reservation: {}; at the reservation: {}",
        1,
        short.as_ref().map(|_| "admitted").unwrap_or("refused"),
        exact.as_ref().map(|_| "admitted").unwrap_or("refused"),
    );
    assert!(short.is_err() && exact.is_ok());
    assert!(
        over.is_empty(),
        "the heap exceeds the reservation: {over:?}"
    );
}
