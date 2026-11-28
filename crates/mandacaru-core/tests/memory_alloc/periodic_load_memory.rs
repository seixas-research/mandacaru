//! Loading a saved crystal reserves what it allocates: a counting allocator measures the heap
//! `Crystal::load` really takes and compares it with the `Context` peak, and the 512 MiB budget
//! of the guides is enough for a file that a fixed multiple of the text length once refused.
//! One test only: the counters are per thread, and a second test would make the baseline depend
//! on the harness.
use crate::alloc_harness;
use crate::hubbard_support;

use hubbard_support::load;
use mandacaru_math::Context;
use mandacaru_periodic::Crystal;

#[test]
fn the_reservation_of_a_crystal_load_covers_the_heap_and_fits_the_default_budget() {
    let _gate = alloc_harness::gate();
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("load_memory_cuh.json");
    {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        load(&ctx, "cuh_7").save(path.to_str().unwrap()).unwrap();
    }
    let bytes = std::fs::metadata(&path).unwrap().len() as usize;
    // The budget of the guides.
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (crystal, measured, _, _) =
        alloc_harness::measured_thread(|| Crystal::load(&ctx, path.to_str().unwrap()).unwrap());
    let reserved = ctx.memory_peak();
    println!(
        "file {bytes} bytes: the load took {measured}, {reserved} were reserved (peak {:.2} of the file)",
        reserved as f64 / bytes as f64
    );
    // The reservation is a bound, not a tight fit: it must hold the real heap, and the real heap
    // must be a sizeable part of it (the bound is not vacuous).
    assert!(
        measured <= reserved,
        "the load took {measured} bytes, {reserved} were reserved"
    );
    assert!(
        3 * measured >= reserved,
        "{measured} of {reserved} reserved bytes were used"
    );
    assert!(reserved < 512 << 20);
    drop(crystal);
    std::fs::remove_file(&path).unwrap();
}
