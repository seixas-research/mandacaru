//! The two-body density of a Hartree-Fock excited-state gradient (FF-2d,
//! `molecular::excitations::two_body`): the Coulomb forms of
//! `C[D, D] + C[D, P] + C[P, D] + 2 C[T, T] + 2 C[iT', iT']` reproduce the dense `m^4` density they
//! replace, and they hold `forms x m` numbers, not `m^4` and not an `m^2 x m^2` eigenproblem.
//!
//! The Kohn-Sham gradient adds no heap peak to its excitation solve: the Hessian of the
//! Z-vector is dropped before the explicit derivative and the force contraction holds one Poisson
//! solver, not two (`the_kohn_sham_force_peaks_no_higher_than_its_excitation_solve`).
//!
//! This binary installs a counting global allocator (process-wide atomics; contract in
//! `crates/mandacaru-kernels/SAFETY.md`) so the live bytes of the builder are measured, and
//! refuses allocations past 1.7 GB so a run that is too big stops the process instead of the
//! machine swapping.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

mod paw_forces_support;

use mandacaru_core::molecular::{
    excitations::{
        excitations, excited_state,
        gradient::seams::{hartree_fock_forms, SpinDensities},
        Approximation, Request, Spin,
    },
    variational_gradient::Form,
};
use mandacaru_core::Context;
use nalgebra::DMatrix;
use paw_forces_support::synthetic::{integrals, solve, Method};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Live bytes past which an allocation fails.
const HARD_LIMIT: usize = 1700 << 20;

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

/// The allocator's counters are process-wide: one measuring test at a time.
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

/// The matrices of an excited state of `m` orbitals, `o` of them occupied in each spin, as the
/// gradient hands them to the builder: canonical orbitals in the raw basis, the relaxed
/// difference density (every block), the occupied-virtual symmetric transition density and the
/// occupied-virtual antisymmetric imaginary one.
struct Spins {
    raw: [DMatrix<f64>; 2],
    o: [usize; 2],
    p: [DMatrix<f64>; 2],
    t: [DMatrix<f64>; 2],
    imaginary: [DMatrix<f64>; 2],
}

impl Spins {
    fn new(m: usize, o: [usize; 2], seed: u64) -> Self {
        let mut rng = Rng(seed);
        let raw = [0, 1].map(|_| DMatrix::from_fn(m, m, |_, _| rng.next()).qr().q());
        let p = [0, 1].map(|_| {
            let x = DMatrix::from_fn(m, m, |_, _| rng.next());
            (&x + x.transpose()) * 0.5
        });
        let blocks = |rng: &mut Rng, s: usize, sign: f64| {
            let (o, v) = (o[s], m - o[s]);
            let x = DMatrix::from_fn(o, v, |_, _| rng.next());
            let mut t = DMatrix::zeros(m, m);
            t.view_mut((0, o), (o, v)).copy_from(&(&x * 0.5));
            t.view_mut((o, 0), (v, o))
                .copy_from(&(x.transpose() * (0.5 * sign)));
            t
        };
        let t = [0, 1].map(|s| blocks(&mut rng, s, 1.));
        let imaginary = [0, 1].map(|s| blocks(&mut rng, s, -1.));
        Self {
            raw,
            o,
            p,
            t,
            imaginary,
        }
    }

    /// A closed shell: the beta channel is the alpha one's, the transition and imaginary
    /// densities of a triplet with the opposite sign.
    fn closed(m: usize, o: usize, seed: u64, sign: f64) -> Self {
        let mut spins = Self::new(m, [o, o], seed);
        spins.raw[1] = spins.raw[0].clone();
        spins.p[1] = spins.p[0].clone();
        spins.t[1] = &spins.t[0] * sign;
        spins.imaginary[1] = &spins.imaginary[0] * sign;
        spins
    }

    fn forms(&self, closed: bool) -> Vec<Form> {
        let channel = |s: usize| SpinDensities {
            raw: &self.raw[s],
            occupied: self.o[s],
            relaxed: &self.p[s],
            transition: &self.t[s],
            imaginary: &self.imaginary[s],
        };
        hartree_fock_forms([channel(0), channel(1)], closed).unwrap()
    }

    /// The dense `m^4` two-body density `C[D, D] + C[D, P] + C[P, D] + 2 C[T, T] + 2 C[iT', iT']`
    /// of the module documentation (`Gamma_pqrs = C_(pr),(qs)`), as the old builder wrote it: the
    /// oracle the forms replace.
    fn dense(&self, m: usize) -> Vec<f64> {
        let ao = |x: &[DMatrix<f64>; 2]| {
            [0, 1].map(|s| {
                let c = &self.raw[s];
                c * &x[s] * c.transpose()
            })
        };
        let d0 = [0, 1].map(|s| {
            let mut d = DMatrix::zeros(m, m);
            d.view_mut((0, 0), (self.o[s], self.o[s]))
                .fill_with_identity();
            d
        });
        let (d, p, t, imaginary) = (ao(&d0), ao(&self.p), ao(&self.t), ao(&self.imaginary));
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
        let mut two = vec![0.; m.pow(4)];
        let mut add = |x: &[DMatrix<f64>; 2], y: &[DMatrix<f64>; 2], c: f64, coulomb: bool| {
            if coulomb {
                let (x, y) = (&x[0] + &x[1], &y[0] + &y[1]);
                for p in 0..m {
                    for q in 0..m {
                        for r in 0..m {
                            for s in 0..m {
                                two[at(p, r, q, s)] += c * x[(p, q)] * y[(r, s)];
                            }
                        }
                    }
                }
            }
            for spin in 0..2 {
                let (x, y) = (&x[spin], &y[spin]);
                for p in 0..m {
                    for q in 0..m {
                        for r in 0..m {
                            for s in 0..m {
                                two[at(p, q, s, r)] -= c * x[(p, q)] * y[(r, s)];
                            }
                        }
                    }
                }
            }
        };
        add(&d, &d, 1., true);
        add(&d, &p, 1., true);
        add(&p, &d, 1., true);
        add(&t, &t, 2., true);
        add(&imaginary, &imaginary, -2., false);
        two
    }
}

/// The pair matrix `G_(pr),(qs)` the energy `1/2 sum_pqrs Gamma_pqrs (pr|qs)` sees: `Gamma`
/// symmetrized over `p <-> r`, `q <-> s` and the two pairs (the symmetries of `(pr|qs)` with real
/// orbitals).
fn symmetrized(two: &[f64], m: usize) -> Vec<f64> {
    let at = |p: usize, q: usize, r: usize, s: usize| two[((p * m + q) * m + r) * m + s];
    let raw = |p: usize, r: usize, q: usize, s: usize| {
        0.25 * (at(p, q, r, s) + at(r, q, p, s) + at(p, s, r, q) + at(r, s, p, q))
    };
    let mut out = vec![0.; m.pow(4)];
    for p in 0..m {
        for r in 0..m {
            for q in 0..m {
                for s in 0..m {
                    out[((p * m + r) * m + q) * m + s] = 0.5 * (raw(p, r, q, s) + raw(q, s, p, r));
                }
            }
        }
    }
    out
}

/// `sum_k lambda_k vec(x_k) vec(x_k)^T` of the forms, `x_k = sym(U V^T)`.
fn pair_matrix(forms: &[Form], m: usize) -> Vec<f64> {
    let mut out = vec![0.; m.pow(4)];
    for form in forms {
        let x = form.dense();
        for p in 0..m {
            for r in 0..m {
                for q in 0..m {
                    for s in 0..m {
                        out[((p * m + r) * m + q) * m + s] += form.lambda * x[(p, r)] * x[(q, s)];
                    }
                }
            }
        }
    }
    out
}

fn worst_difference(forms: &[Form], dense: &[f64], m: usize) -> (f64, f64) {
    let (reference, built) = (symmetrized(dense, m), pair_matrix(forms, m));
    let scale = reference.iter().fold(0f64, |a, v| a.max(v.abs()));
    let worst = reference
        .iter()
        .zip(&built)
        .fold(0f64, |a, (x, y)| a.max((x - y).abs()));
    (worst, scale)
}

/// The heap a form holds: `u` and `v`, `m x c` each.
fn form_bytes(forms: &[Form]) -> usize {
    forms.iter().map(|f| 8 * (f.u.len() + f.v.len())).sum()
}

#[test]
fn the_forms_are_the_dense_two_body_density_of_every_spin_structure() {
    let _gate = gate();
    let m = 7;
    // Unequal spins (an unrestricted reference), a closed-shell singlet and a closed-shell
    // triplet (whose beta transition and imaginary densities carry the opposite sign), a spin
    // with no occupied orbital and one with no virtual.
    let cases: [(&str, Spins, bool); 5] = [
        ("unrestricted 2/3", Spins::new(m, [2, 3], 11), false),
        ("closed singlet", Spins::closed(m, 2, 12, 1.), true),
        ("closed triplet", Spins::closed(m, 3, 13, -1.), true),
        ("fully polarized", Spins::new(m, [3, 0], 14), false),
        ("filled spin", Spins::new(m, [m, 2], 15), false),
    ];
    for (label, spins, closed) in cases {
        let forms = spins.forms(closed);
        let (worst, scale) = worst_difference(&forms, &spins.dense(m), m);
        println!(
            "{label}: {} forms, largest pair-matrix entry {scale:.3e}, worst difference {worst:.2e}",
            forms.len()
        );
        // The eigensolver accepts a decomposition at a residual of about 1e-13 of the matrix.
        assert!(worst < 1e-12 * scale.max(1.), "{label}: {worst:.3e}");
    }
    // The closed-shell shortcut counts the beta exchange as the alpha one's: the same forms as the
    // unrestricted build of the same two channels.
    let closed = Spins::closed(m, 2, 16, -1.);
    let (shortcut, general) = (closed.forms(true), closed.forms(false));
    let dense = closed.dense(m);
    let (a, _) = worst_difference(&shortcut, &dense, m);
    let (b, _) = worst_difference(&general, &dense, m);
    println!(
        "closed triplet: {} forms by the shortcut ({a:.2e}), {} unrestricted ({b:.2e})",
        shortcut.len(),
        general.len()
    );
    assert!(shortcut.len() < general.len() && a < 1e-12 && b < 1e-12);
}

#[test]
fn the_density_of_96_orbitals_holds_forms_not_an_m_to_the_fourth_tensor() {
    let _gate = gate();
    let (m, o) = (96, 16);
    let spins = Spins::new(m, [o, o], 21);
    let (forms, peak) = measured(|| spins.forms(false));
    let stored = form_bytes(&forms);
    let dense = 8 * m.pow(4);
    println!(
        "m {m}, o {o}: {} forms, {:.2} MB stored, builder peak {:.2} MB (the dense tensor {:.0} MB)",
        forms.len(),
        megabytes(stored),
        megabytes(peak),
        megabytes(dense)
    );
    // The peak is the forms and a handful of `m x m` matrices, not the `8 m^4` tensor the
    // builder replaces (nor the `m^2 x m^2` eigenproblem's `32 m^4`).
    assert!(peak < stored + 80 * 8 * m * m);
    assert!(peak < dense / 40);
}

/// An irregular H4 (Bohr), as `molecular_excited_forces.rs` has it.
const H4: [[f64; 3]; 4] = [
    [0., 0., 0.],
    [1.5, 0., 0.2],
    [3.1, 0.3, 0.],
    [4.4, 1.2, 0.4],
];

/// The live heap of the Kohn-Sham excited-state force (the excitation solve and the
/// gradient) against that of the excitation solve alone, above the entry level of each call. The
/// gradient's stages (the Z-vector, the ground gradient and the six fixed-density contractions)
/// stay under the solve's own peak. A Hessian kept past the Z-vector and two Poisson solvers alive
/// in each contraction made the force peak 57 percent higher (35.9 against 22.9 MB on this case).
#[test]
#[ignore = "slow (about 20 s: an LDA SCF of H4 and two excitation solves): run: cargo test --profile release-test -p mandacaru-core --test excited_gradient_memory -- --ignored the_kohn_sham_force_peaks_no_higher_than_its_excitation_solve"]
fn the_kohn_sham_force_peaks_no_higher_than_its_excitation_solve() {
    let _gate = gate();
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H4, "lda");
        let state = solve(&base, Method::Ks("lda"), [2, 2]);
        let mut request = Request::new(3);
        request.approximation = Approximation::TammDancoff;
        request.spin = Some(Spin::Singlet);
        request.tolerance = 1e-10;
        request.max_iterations = 400;
        let (found, solve_peak) = measured(|| excitations(&base, &state, &request).unwrap());
        let (excited, force_peak) = measured(|| excited_state(&base, &state, &request, 0).unwrap());
        println!(
            "H4 LDA TDA: omega {:.10} Ha, excitation solve peak {:.2} MB, force peak {:.2} MB",
            excited.excitation,
            megabytes(solve_peak),
            megabytes(force_peak)
        );
        assert!((found.energies[0] - excited.excitation).abs() < 1e-12);
        assert!(
            (force_peak as f64) < 1.05 * solve_peak as f64,
            "the force peaks at {:.2} MB, the excitation solve at {:.2} MB",
            megabytes(force_peak),
            megabytes(solve_peak)
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
