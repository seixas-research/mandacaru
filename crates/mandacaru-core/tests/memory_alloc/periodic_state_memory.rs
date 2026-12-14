//! Reading a saved converged state reserves what it allocates: a counting allocator measures the
//! heap `Crystal::load_state` takes, and the state is refused by the budget, before the big
//! sections are allocated, when the context cannot hold it. A file whose section sizes the crystal
//! does not give it is refused before any reservation. One measurement at a time (`gate`).
use crate::alloc_harness;
use crate::periodic_reduced_mesh_support::{build_with_setup, silicon, solve, Points, HARTREE_EV};
use mandacaru_math::{Context, Error};
use mandacaru_periodic::Options;

const LIMIT: usize = 1 << 30;

#[test]
fn the_state_read_is_reserved_and_a_budget_that_cannot_hold_it_refuses_it_first() {
    let _gate = alloc_harness::gate();
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("state_memory_si.mnd");
    let options = Options {
        tolerance: 1e-6,
        density_tolerance: 1e-4,
        width: 0.1 / HARTREE_EV,
        ..Default::default()
    };
    let cell = silicon("lda-sr", "lda", false, 20, 0.);
    let ctx = Context::new(Some(1), LIMIT).unwrap();
    let (_setup, crystal) = build_with_setup(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let result = solve(&crystal, &options);
    crystal.save_state(&result, &options, &path).unwrap();
    let bytes = std::fs::metadata(&path).unwrap().len() as usize;
    drop(result);
    // The control: an ample budget reads it, and the heap the read takes is inside what it
    // reserved. The context's peak is a high-water mark of the whole run, so a reservation
    // larger than every earlier peak lifts the baseline above it: the peak that follows is the
    // baseline plus what the read reserved at its most.
    let lift = ctx.reserve(ctx.memory_peak()).unwrap();
    let baseline = ctx.memory_used();
    let (loaded, measured, _, _) =
        alloc_harness::measured_thread(|| crystal.load_state(&options, &path).unwrap());
    let reserved = ctx.memory_peak() - baseline;
    println!(
        "state file {bytes} bytes: the read took {measured} heap bytes and reserved {reserved}"
    );
    assert!(loaded.converged);
    // Every size the file declares (the header's texts, the manifest, each section and the
    // copies made of it) is reserved before it is allocated: the file's own allocations are
    // inside the reservation (the header alone took 66,472 bytes of heap for 66,088 reserved,
    // the rest being the refusal message of the probe). What the crystal's own identity costs to
    // compute (its digests, formatted once; they do not depend on the file) is the allowance.
    const IDENTITY_BOOKKEEPING: usize = 2048;
    assert!(
        measured <= reserved + IDENTITY_BOOKKEEPING,
        "the read took {measured} heap bytes and reserved {reserved}"
    );
    assert!(
        4 * measured >= reserved,
        "{measured} of the {reserved} reserved bytes were used"
    );
    // The file is more than twice the reader's 64 KiB checksum buffer: the sections are what the
    // measurement is about, not the hash pass.
    assert!(bytes > 2 * 65536, "a state file of {bytes} bytes");
    drop(loaded);
    drop(lift);
    // A budget with a sliver left: the read is refused by the budget, and the heap it took
    // before refusing is a fraction of the state's.
    let free = ctx.memory_limit() - ctx.memory_used() - ctx.memory_reclaimable();
    // The checksum buffer (64 KiB) fits, the density and the matrices do not: the refusal comes
    // from a section, not from the hash pass.
    let sliver = 80 * 1024;
    let _all_but_a_sliver = ctx.reserve(free - sliver).unwrap();
    let (refused, taken, _, _) =
        alloc_harness::measured_thread(|| crystal.load_state(&options, &path));
    match refused {
        Err(Error::Budget { .. }) => {}
        Err(other) => panic!("expected a budget refusal, got {other}"),
        Ok(_) => panic!("a state of {measured} bytes was read with {sliver} bytes free"),
    }
    assert!(
        taken < measured,
        "the refused read allocated {taken} bytes of the {measured} the state needs"
    );
    std::fs::remove_file(&path).unwrap();
}
