//! The memory of the irrep projectors of a crystal's `k` point (`irreps::IrrepProjectors`): they
//! are built from the matrix `D_ao[g]` of each element of the little group, one at a time, so the
//! construction holds a fixed number of `n x n` matrices whatever the order of the group, where
//! holding the whole list takes `|G|` of them. This binary installs a counting global allocator
//! (process-wide atomics; contract in `crates/mandacaru-kernels/SAFETY.md`), so the bytes the
//! construction really allocates are measured against what it reserved from the `Context`.
//! Needs `MANDACARU_PAW_PATH` (the PAW-LCAO sets `lda-sr` and `lda-fr`).
use crate::alloc_harness;
use crate::periodic_reduced_mesh_support;

use mandacaru_math::Context;
use mandacaru_periodic::irreps::{
    crystal_ao_layout, crystal_double_group, full_overlap, irrep_blocking, IrrepProjectors,
    KBlocking, WholeReason,
};
use mandacaru_periodic::space_group::double_group::DoubleGroup;
use mandacaru_periodic::Crystal;
use periodic_reduced_mesh_support::{build, silicon, Cell, Points};

/// The point of `c` with the largest little group, with its double group.
fn largest_little_group(c: &Crystal) -> (usize, DoubleGroup) {
    (0..c.points.len())
        .map(|index| {
            (
                index,
                crystal_double_group(c, c.points[index].fractional).unwrap(),
            )
        })
        .max_by_key(|(_, group)| group.unitary.len())
        .unwrap()
}

/// Builds the projectors of the largest little group of `cell`'s reduced mesh once, and compares
/// what they allocated at the peak with what they reserved, the matrices apart from the group's
/// tables: the group is allocated by the caller before the construction, and its bytes are
/// reserved with the rest because the projectors keep it.
fn compare(label: &str, cell: &Cell) {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let c = build(
        &ctx,
        &cell.lattice,
        cell,
        Points::Reduced { symmetry: true },
    );
    let (index, group) = largest_little_group(&c);
    let point = &c.points[index];
    let layout = crystal_ao_layout(&c).unwrap();
    let overlap = full_overlap(&c, point);
    let n = overlap.nrows();
    let order = group.unitary.len();
    // The construction has a context of its own, so its peak reservation is its own.
    let fresh = Context::new(Some(1), 1 << 30).unwrap();
    // The first print of the process allocates a few bytes that stay: do it before the baseline.
    eprintln!("{label}: n {n}, little group of {order} elements");
    let (built, peak) = alloc_harness::measured_global(|| {
        IrrepProjectors::from_source(&fresh, group, &overlap, |group, g| {
            layout.action(group, &group.unitary[g])
        })
        .unwrap()
        .expect("the point is blocked")
    });
    let matrix = n * n * 16;
    let blocks: usize = built.blocks.iter().map(|b| 2 * b.q_low.len() * 16).sum();
    let tables = built.bytes() - blocks;
    let reserved = fresh.memory_peak();
    let listed = order * matrix;
    eprintln!(
        "{label}: allocated at the peak {peak} bytes ({:.1} matrices of {matrix}), reserved \
         {reserved} of which the group's tables {tables}; the list of all {order} elements \
         would take {listed} alone",
        peak as f64 / matrix as f64
    );
    // The allocation, the matrices that are not the group's tables, is inside the reservation...
    assert!(
        peak <= reserved - tables,
        "{label}: {peak} bytes allocated, {} reserved",
        reserved - tables
    );
    // ...and the reservation does not grow with the order of the group: it is less than the list.
    assert!(
        reserved - tables < listed,
        "{label}: {reserved} >= {listed}"
    );
    assert_eq!(
        fresh.memory_used(),
        0,
        "{label}: the reservation is released"
    );
}

#[test]
fn the_scalar_projectors_allocate_inside_their_reservation_and_not_one_matrix_per_element() {
    let _gate = alloc_harness::gate();
    compare("scalar Si", &silicon("lda-sr", "lda", false, 8, 0.));
}

#[test]
fn the_spinor_projectors_allocate_inside_their_reservation_and_not_one_matrix_per_element() {
    let _gate = alloc_harness::gate();
    compare("spinor Si", &silicon("lda-fr", "lda", true, 8, 0.));
}

#[test]
fn a_budget_that_cannot_hold_the_construction_gives_a_whole_point_having_allocated_nothing() {
    let _gate = alloc_harness::gate();
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let cell = silicon("lda-sr", "lda", false, 8, 0.);
    let c = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let (index, group) = largest_little_group(&c);
    let layout = crystal_ao_layout(&c).unwrap();
    let overlap = full_overlap(&c, &c.points[index]);
    let n = overlap.nrows();
    // Room for two matrices: the construction asks for more than twenty.
    let tight = Context::new(Some(1), 2 * n * n * 16).unwrap();
    eprintln!("tight budget: n {n}");
    let (outcome, peak) = alloc_harness::measured_global(|| {
        IrrepProjectors::from_source(&tight, group, &overlap, |group, g| {
            layout.action(group, &group.unitary[g])
        })
        .unwrap()
    });
    assert!(
        matches!(outcome, Err(WholeReason::Budget)),
        "the construction was not refused for the budget"
    );
    // It refused before it allocated a matrix.
    assert!(peak < n * n * 16, "{peak} bytes allocated before refusing");
    assert_eq!(tight.memory_used(), 0);
}

#[test]
fn a_point_whose_group_tables_do_not_fit_is_whole_before_the_group_is_built() {
    let _gate = alloc_harness::gate();
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let cell = silicon("lda-sr", "lda", false, 8, 0.);
    let c = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let (index, group) = largest_little_group(&c);
    // The tables hold at least one complex multiplier and one index per pair of elements.
    let tables = group.unitary.len() * group.unitary.len() * 24;
    // Leave the context 16 KiB: far less than the tables of this group.
    let room = 16 << 10;
    let _taken = ctx
        .reserve((1 << 30) - ctx.memory_used() - room)
        .expect("the rest of the budget");
    let (how, peak) = alloc_harness::measured_global(|| {
        IrrepProjectors::for_crystal_point(&c, &c.points[index]).unwrap()
    });
    eprintln!("tables {tables} bytes, allocated before refusing {peak}");
    assert!(
        matches!(how, KBlocking::Whole(WholeReason::Budget)),
        "the point was not refused for the budget"
    );
    // The group's tables were not allocated: the refusal came before them.
    assert!(peak < tables, "{peak} bytes allocated, tables {tables}");
}

#[test]
fn the_blocks_of_every_point_are_reserved_as_they_are_built_and_released_with_the_record() {
    let _gate = alloc_harness::gate();
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let cell = silicon("lda-sr", "lda", false, 8, 0.);
    let c = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let before = ctx.memory_used();
    let (blocking, held) = irrep_blocking(&c).unwrap();
    let kept: usize = blocking
        .iter()
        .filter_map(|how| how.projectors())
        .map(IrrepProjectors::bytes)
        .sum();
    assert!(kept > 0, "a blocked point");
    assert_eq!(ctx.memory_used() - before, kept);
    drop(held);
    assert_eq!(ctx.memory_used(), before);
}
