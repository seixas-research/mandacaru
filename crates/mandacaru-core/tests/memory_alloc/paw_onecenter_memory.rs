//! The memory reserved by `exact_atom` covers what it allocates: a counting allocator
//! measures the heap the call really takes and compares it with the `Context` peak.
//! One test only: the counters are per thread, but a second test would make the
//! baseline depend on the harness.
use crate::alloc_harness;
use mandacaru_math::Context;
use mandacaru_paw::{onecenter_hybrid::exact_atom, onecenter_hybrid::exact_atom_peak_bytes};
use nalgebra::DMatrix;

fn tensor(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    };
    let m = n * n;
    let mut out = vec![0.; m * m];
    for ab in 0..m {
        for cd in 0..=ab {
            let value = next();
            out[ab * m + cd] = value;
            out[cd * m + ab] = value;
        }
    }
    out
}

#[test]
fn the_reservation_of_the_exact_atom_covers_the_heap_it_takes() {
    let _gate = alloc_harness::gate();
    for n in [4usize, 6] {
        let m = n * n;
        let tensor = tensor(n, 11);
        let (v, k, d0) = (
            DMatrix::zeros(n, n),
            DMatrix::zeros(n, n),
            DMatrix::from_fn(n, n, |i, j| 1. / (1. + (i + j) as f64)),
        );
        let ctx = Context::new(Some(1), 64 << 20).unwrap();
        let (atom, measured, _, _) =
            alloc_harness::measured_thread(|| exact_atom(&ctx, n, &tensor, v, k, d0).unwrap());
        let reserved = ctx.memory_peak();
        assert_eq!(reserved, exact_atom_peak_bytes(n).unwrap());
        // Allowed: the reservation is the bound, not a tight fit. It must hold the real
        // heap, and the real heap must be a sizeable part of it (the bound is not vacuous).
        assert!(
            measured <= reserved,
            "n = {n}: the call took {measured} bytes, {reserved} were reserved"
        );
        assert!(
            2 * measured >= reserved,
            "n = {n}: {measured} of {reserved} reserved bytes were used (m = {m})"
        );
        drop(atom);
    }
}
