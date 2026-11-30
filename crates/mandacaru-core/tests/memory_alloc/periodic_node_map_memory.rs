//! A crystal keeps one affine node map (120 bytes) per symmetry operation, not a table of images
//! per operation: a counting allocator measures what a saved snapshot of fcc Al (48 operations on an
//! 8^3 grid, 512 nodes) really allocates when it is loaded, compares it with the `Context`
//! reservation, and measures the heap of the maps alone when they are read back from the tables
//! the file lists. The table of one operation per node would be `48 * 512 * 8 = 196608` bytes.
//! One test only: the counters are per thread, and a second test would make the baseline depend on
//! the harness. Needs `MANDACARU_PAW_PATH` (the crystal is built by the setup).
use crate::alloc_harness;
use crate::setup_support;

use mandacaru_math::Context;
use mandacaru_periodic::{node_map::NodeMap, Crystal};

#[test]
fn the_node_maps_of_a_crystal_are_reserved_and_take_a_record_per_operation() {
    let _gate = alloc_harness::gate();
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("node_map_memory_al.json");
    let (operations, nodes, grid, tables) = {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let crystal = setup_support::fixture_spec("al_fcc_gamma").crystal(&ctx);
        crystal.save(path.to_str().unwrap()).unwrap();
        let nodes = crystal.grid.index.points();
        // The tables of images the file lists, one row per operation.
        let tables: Vec<Vec<usize>> = crystal
            .permutations
            .iter()
            .map(|map| (0..nodes).map(|flat| map.image_flat(flat)).collect())
            .collect();
        (
            crystal.permutations.len(),
            nodes,
            crystal.grid.index.shape(),
            tables,
        )
    };
    assert_eq!(operations, 48, "fcc Al on an 8^3 grid keeps the full group");
    let record = std::mem::size_of::<NodeMap>();
    let table = operations * nodes * std::mem::size_of::<usize>();
    let maps = operations * record;

    // The load of the whole snapshot: the heap it took against what it reserved.
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (crystal, peak, _, left) =
        alloc_harness::measured_thread(|| Crystal::load(&ctx, path.to_str().unwrap()).unwrap());
    let (reserved, held) = (ctx.memory_peak(), ctx.memory_used());
    println!(
        "load of a {operations}-operation snapshot on {nodes} nodes: {peak} bytes at the peak, \
         {reserved} reserved at the peak; {left} left alive, {held} held"
    );
    assert!(
        peak <= reserved,
        "the load took {peak}, {reserved} were reserved"
    );
    assert_eq!(crystal.permutations.len(), operations);
    // The heap the crystal keeps is inside what the load holds in the `Context`: a table per
    // operation alive (190848 bytes more than the maps) or an unreserved record per k-point would
    // show here. The slack (45 bytes measured) is reserved and not resident, read as the 48 bytes
    // of anti-unitary flags that `Operations::bytes` counts for a description that stores none,
    // less the few bytes of the functional's name that the reservation leaves out: the bound
    // rests on that small over-reservation, not on an exact count.
    assert!(
        left <= held,
        "the crystal keeps {left} bytes, {held} are held: something alive is not reserved"
    );
    println!(
        "symmetry bytes held: {maps} as maps, {table} as tables ({} fewer); the reservation of \
         the same load was {} with the tables",
        table - maps,
        reserved + table - maps
    );
    drop(crystal);
    std::fs::remove_file(&path).unwrap();

    // The maps alone, read back from the tables: one `Vec` of records and nothing else.
    let (read, peak, allocated, left) = alloc_harness::measured_thread(|| {
        tables
            .iter()
            .map(|row| NodeMap::from_table(grid, |flat| Ok(row[flat])).unwrap())
            .collect::<Vec<_>>()
    });
    println!(
        "{operations} maps read from their tables: {peak} bytes at the peak, {allocated} \
         allocated, {left} left alive; the tables hold {table}"
    );
    assert_eq!(read.len(), operations);
    assert_eq!(
        (peak, allocated, left),
        (maps, maps, maps),
        "the maps are one record per operation and nothing else"
    );
    assert!(
        maps * 30 < table,
        "{maps} bytes of maps against {table} of tables"
    );
}
