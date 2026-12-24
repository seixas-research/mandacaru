//! Reading the state file of a NAO-AE crystal reserves what it allocates: a counting allocator
//! measures the heap of `state_file::load` over the whole process (the zstd decoder runs on its own
//! thread), the heap stays inside what the read reserved from the `Context`, and a budget that
//! cannot hold the Fock blocks refuses the read with `Error::Budget`. A file of another problem
//! is refused before any column is read.
use crate::alloc_harness;
use mandacaru_math::{Context, Error};
use mandacaru_molecular::atom_centered::periodic::{solid::StateBlocks, state_file};

const IDENTITY: &str = "0123456789abcdef";
/// Blocks and their length (two numbers per matrix element of a 300-function cell).
const BLOCKS: usize = 4;
const LENGTH: usize = 2 * 300 * 300;
/// What a read allocates without reserving it: the footer's text, paths, error messages and the
/// thread bookkeeping of the decoder.
const SLACK: usize = 1 << 20;

fn blocks() -> StateBlocks {
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    StateBlocks::F64(
        (0..BLOCKS)
            .map(|_| {
                (0..LENGTH)
                    .map(|_| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                    })
                    .collect()
            })
            .collect(),
    )
}

#[test]
fn the_state_read_is_reserved_and_a_budget_that_cannot_hold_it_refuses_it() {
    let _gate = alloc_harness::gate();
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("nao_state_memory.parquet");
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let held = blocks();
    state_file::save(&ctx, &path, IDENTITY, &held).unwrap();
    let bytes = std::fs::metadata(&path).unwrap().len() as usize;
    // The context's peak is a high-water mark of the whole run: lift the baseline above it, then
    // the peak that follows is the baseline plus what the read reserved at its most.
    let lift = ctx.reserve(ctx.memory_peak()).unwrap();
    let baseline = ctx.memory_used();
    let (loaded, measured) =
        alloc_harness::measured_global(|| state_file::load(&ctx, &path, IDENTITY).unwrap());
    let reserved = ctx.memory_peak() - baseline;
    println!(
        "state file {bytes} bytes: the read took {measured} heap bytes and reserved {reserved}"
    );
    // The round trip is bit-identical.
    assert_eq!(loaded.len(), BLOCKS);
    assert_eq!(loaded, held);
    let payload = BLOCKS * LENGTH * 8;
    assert!(
        measured <= reserved + SLACK + payload,
        "the read took {measured} heap bytes, reserved {reserved}"
    );
    // The returned blocks are the one copy outside the reservation of the read: the table and the
    // copy made from it are inside it.
    assert!(
        reserved >= payload,
        "the read reserved {reserved} bytes for {payload} bytes of numbers"
    );
    drop(loaded);
    drop(lift);
    // Another problem's identity: refused from the footer alone.
    let (refused, taken) = alloc_harness::measured_global(|| {
        state_file::load(&ctx, &path, "another problem's digest")
    });
    assert!(refused.unwrap_err().to_string().contains("another problem"));
    assert!(taken < payload / 4, "the refusal allocated {taken} bytes");
    // A budget with a sliver left refuses the read by the budget.
    let free = ctx.memory_limit() - ctx.memory_used() - ctx.memory_reclaimable();
    let sliver = payload / 2;
    let _all_but_a_sliver = ctx.reserve(free - sliver).unwrap();
    let (refused, taken) =
        alloc_harness::measured_global(|| state_file::load(&ctx, &path, IDENTITY));
    match refused {
        Err(Error::Budget { .. }) => {}
        Err(other) => panic!("expected a budget refusal, got {other}"),
        Ok(_) => panic!("a state of {payload} bytes was read with {sliver} bytes free"),
    }
    assert!(
        taken < payload,
        "the refused read allocated {taken} bytes of the {payload} the state needs"
    );
    std::fs::remove_file(&path).unwrap();
}
