//! The memory of the active-space two-body tensor (`molecular::two_body`): for six real orbitals
//! the packed tensor stores `21 * 22 / 2 = 231` numbers, 1848 bytes, where the dense tensor needs
//! `6^4 * 16 = 20736`. This binary installs a counting global allocator (contract in
//! `crates/mandacaru-kernels/SAFETY.md`), so the bytes the build really allocates are measured
//! against the `Context` reservation, not inferred from it. The build runs on the calling thread
//! and is measured by that thread's own counters, so what the test harness allocates on other
//! threads, or into its capture buffer when a test prints, never enters the measurement. The
//! build's own transients
//! (the Cholesky vector's `n x n` products) are inside the workspace the transform reserves; a
//! reader that expands the tensor to the dense slice reserves and allocates `n^4` complex numbers,
//! and says so.
use crate::alloc_harness::{self, ScopedGate};

use mandacaru_algebra::IrrepBlocks;
use mandacaru_math::{Context, C64};
use mandacaru_molecular::{integrals::Eri, transform, two_body::packed_tensor_len};
use nalgebra::DMatrix;

/// Live bytes past which an allocation fails.
const HARD_LIMIT: usize = 64 << 20;

fn gate() -> ScopedGate {
    alloc_harness::gate_with_limit(HARD_LIMIT)
}

/// Deterministic numbers in `[-0.5, 0.5]`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

#[test]
fn the_packed_active_tensor_allocates_inside_its_reservation() {
    let _gate = gate();
    let (m, n, rank) = (6usize, 6usize, 8usize);
    let pairs = m * (m + 1) / 2;
    let mut rng = Rng(3);
    let source = Context::new(Some(1), 16 << 20).unwrap();
    let mut factors = source.allocate::<f64>(pairs * rank).unwrap();
    factors
        .as_mut_slice()
        .iter_mut()
        .for_each(|v| *v = rng.next());
    let eri = Eri::Cholesky {
        m,
        rank,
        factors: mandacaru_math::storage::RealSamples::Float64(factors),
        residual: None,
        pivots: source.allocate::<usize>(rank).unwrap(),
    };
    let c = DMatrix::from_fn(m, n, |_, _| C64::new(rng.next(), 0.));
    // The build has a context of its own, so its peak reservation is the transform's alone.
    let ctx = Context::new(Some(1), 16 << 20).unwrap();
    let (two, peak, _, kept) =
        alloc_harness::measured_thread(|| transform::two_electron(&ctx, &eri, &c).unwrap());
    let packed_bytes = 8 * packed_tensor_len(n).unwrap();
    let dense_bytes = 16 * n * n * n * n;
    eprintln!(
        "{n} orbitals: stored {} bytes (dense {dense_bytes}); reserved {}, reserved peak {}; \
         allocated: kept {kept}, peak {peak}",
        two.stored_bytes(),
        ctx.memory_used(),
        ctx.memory_peak()
    );
    assert!(two.is_packed());
    assert_eq!(packed_bytes, 1848);
    assert_eq!(two.stored_bytes(), packed_bytes);
    // What stays alive is the reserved packed tensor, byte for byte.
    assert_eq!(ctx.memory_used(), packed_bytes);
    assert_eq!(kept, packed_bytes);
    // The whole build, transients included, allocates no more than the transform reserved, and
    // less than the dense tensor alone.
    assert!(peak <= ctx.memory_peak(), "{peak} > {}", ctx.memory_peak());
    assert!(peak < dense_bytes, "{peak} >= {dense_bytes}");

    // A reader that needs the dense slice reserves the `n^4` complex numbers before it
    // allocates them, and holds nothing once it is dropped.
    let before = ctx.memory_used();
    let (view, _, _, kept) = alloc_harness::measured_thread(|| two.dense(&ctx).unwrap());
    assert_eq!(ctx.memory_used() - before, dense_bytes);
    assert_eq!(kept, dense_bytes);
    let live = alloc_harness::thread_live();
    drop(view);
    assert_eq!(live - alloc_harness::thread_live(), dense_bytes);
    assert_eq!(ctx.memory_used(), before);
}

#[test]
fn the_blocked_active_tensor_allocates_inside_its_reservation() {
    let _gate = gate();
    let (m, n, rank) = (6usize, 6usize, 8usize);
    let pairs = m * (m + 1) / 2;
    let mut rng = Rng(3);
    let source = Context::new(Some(1), 16 << 20).unwrap();
    let mut factors = source.allocate::<f64>(pairs * rank).unwrap();
    factors
        .as_mut_slice()
        .iter_mut()
        .for_each(|v| *v = rng.next());
    let eri = Eri::Cholesky {
        m,
        rank,
        factors: mandacaru_math::storage::RealSamples::Float64(factors),
        residual: None,
        pivots: source.allocate::<usize>(rank).unwrap(),
    };
    let c = DMatrix::from_fn(m, n, |_, _| C64::new(rng.next(), 0.));
    // Three orbitals of one irrep, two of a second and one of a third: 85 of the 231 packed
    // numbers are stored, and the index tables of the pair classes are reserved with them.
    let rule = IrrepBlocks::new(vec![0, 0, 0, 1, 1, 2], 2).unwrap();
    let ctx = Context::new(Some(1), 16 << 20).unwrap();
    let ((two, cut), peak, _, kept) = alloc_harness::measured_thread(|| {
        transform::two_electron_blocked(&ctx, &eri, &c, &rule).unwrap()
    });
    let packed_bytes = 8 * packed_tensor_len(n).unwrap();
    let dense_bytes = 16 * n * n * n * n;
    eprintln!(
        "{n} orbitals: stored {} bytes ({} numbers of {}; dense {dense_bytes}, packed \
         {packed_bytes}); reserved {}, reserved peak {}; allocated: kept {kept}, peak {peak}",
        two.stored_bytes(),
        cut.stored,
        cut.packed,
        ctx.memory_used(),
        ctx.memory_peak()
    );
    assert!(two.is_blocked());
    assert_eq!(cut.stored, 85);
    // What stays alive is the reserved tensor, the index tables included, byte for byte, and it
    // is smaller than the packed tensor it replaces.
    assert_eq!(ctx.memory_used(), two.stored_bytes());
    assert_eq!(kept, two.stored_bytes());
    assert!(two.stored_bytes() < packed_bytes);
    // The whole build, transients included, allocates no more than the transform reserved, and
    // less than the dense tensor alone.
    assert!(peak <= ctx.memory_peak(), "{peak} > {}", ctx.memory_peak());
    assert!(peak < dense_bytes, "{peak} >= {dense_bytes}");
    let stored = two.stored_bytes();
    let live = alloc_harness::thread_live();
    drop(two);
    assert_eq!(live - alloc_harness::thread_live(), stored);
    assert_eq!(ctx.memory_used(), 0);
}
