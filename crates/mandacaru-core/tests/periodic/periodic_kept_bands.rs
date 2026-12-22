//! The bands a result solves at a list of k-points (`analysis::bands_at`, the one door of the
//! density of states, the projected one and the band structure) are kept for the next call that
//! asks for the same list, and the crystal's own points are read when the list is theirs. What
//! comes back must be what a fresh formation of the list gives, to the bit, on every route.
//!
//! Whether a call formed anything is read from the budget, not from a clock: the free memory is
//! squeezed to a sliver (`squeeze`), and a route that forms matrices (megabytes a point) is
//! refused with `Error::Budget` while one that reads kept bands, or the points the SCF formed,
//! succeeds. Each test first shows that forming is refused under the same squeeze (the control),
//! so a success cannot be vacuous.
//!
//! * `the_crystals_own_points_are_read_not_formed`: the zone a density of states asks for is the
//!   list the SCF formed, so no matrix is formed (the bands need only their own reservation) and
//!   the bands equal the unshared route (`matrices_at`, then `bands_of_points`) at 1 and 4 threads;
//! * `the_own_points_route_holds_for_spin_and_gradient_crystals`: the same for a collinear
//!   spin-polarized crystal and a gradient functional;
//! * `a_list_the_crystal_does_not_hold_is_formed_once_and_kept`: the whole mesh is another list
//!   (twice the points, so another call size): formed by the first call, read by the second, the
//!   same bits both times and at 1 and 4 threads;
//! * `bands_kept_for_one_crystal_are_not_read_for_another`: a result asked with another crystal
//!   and setup forms its own;
//! * `a_crystal_built_where_another_was_dropped_does_not_read_its_bands`: the key is a number drawn
//!   when the crystal and the setup are built, not their address, so a new pair at a dropped
//!   pair's address forms its own;
//! * `the_kept_bands_are_given_back_to_a_reservation_that_needs_the_memory`: the bands the first
//!   call kept are reserved from the context, and a reservation that would not fit without
//!   them is served, after which the list is formed again and gives the same bits.
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::periodic_reduced_mesh_support::{
    build_with_setup, silicon, solve, Cell, Points, HARTREE_EV,
};
use mandacaru_math::{Context, Error, Level, Reservation};
use mandacaru_periodic::{
    analysis::{self, OffMeshBands},
    setup::PeriodicSetup,
    unfold::Reduction,
    Crystal, Options, PeriodicResult,
};

const MESH: [usize; 3] = [2, 2, 2];
const LIMIT: usize = 1 << 30;

struct Solved {
    ctx: Context,
    setup: PeriodicSetup,
    crystal: Crystal,
    result: PeriodicResult,
}

fn solved_cell(threads: usize, cell: &Cell) -> Solved {
    let ctx = Context::new(Some(threads), LIMIT).unwrap();
    let (setup, crystal) = build_with_setup(
        &ctx,
        &cell.lattice,
        cell,
        Points::Reduced { symmetry: true },
    );
    let result = solve(
        &crystal,
        &Options {
            tolerance: 1e-6,
            density_tolerance: 1e-4,
            width: 0.1 / HARTREE_EV,
            ..Default::default()
        },
    );
    Solved {
        ctx,
        setup,
        crystal,
        result,
    }
}

fn solved(threads: usize) -> Solved {
    solved_cell(threads, &silicon("lda-sr", "lda", false, 8, 0.))
}

fn bits(bands: &OffMeshBands) -> (Vec<u64>, Vec<u64>) {
    (
        bands.eigenvalues.iter().map(|x| x.to_bits()).collect(),
        bands.projections.iter().map(|x| x.to_bits()).collect(),
    )
}

/// The unshared route: the matrices of the list formed in one call, then the bands of those.
fn formed(s: &Solved, list: &[[f64; 3]]) -> OffMeshBands {
    let weights = vec![1. / list.len() as f64; list.len()];
    let points = s.setup.matrices_at(&s.ctx, list, &weights).unwrap();
    analysis::bands_of_points(&s.crystal, &s.result, &points).unwrap()
}

/// Holds all of the budget but `sliver` bytes, the kept bands counted as held: a reservation
/// beyond `sliver` first takes the kept bands back, then fits or is refused.
fn squeeze(ctx: &Context, sliver: usize) -> Reservation {
    let raw_free = ctx.memory_limit() - ctx.memory_used() - ctx.memory_reclaimable();
    ctx.reserve(raw_free - sliver).unwrap()
}

fn refused<T>(outcome: Result<T, Error>) -> bool {
    matches!(outcome.err(), Some(Error::Budget { .. }))
}

/// What `bands_of_points` reserves for `points` points (`analysis.rs`): the one reservation of the
/// route that reads the points the SCF formed.
fn bands_reservation(c: &Crystal, points: usize) -> usize {
    points * c.spins * c.bands() * (c.bands() + c.p) * 16 * 16
}

/// The list of the crystal's own points, as a call that asks for them gives it.
fn own_list(c: &Crystal) -> Vec<[f64; 3]> {
    c.points.iter().map(|p| p.fractional).collect()
}

/// The own-points route of `s` against the unshared one, to the bit, with the budget squeezed
/// to what the bands themselves need; returns the reference bits.
fn own_points_are_read(s: &Solved, threads: usize) -> (Vec<u64>, Vec<u64>) {
    let list = own_list(&s.crystal);
    let reference = bits(&formed(s, &list));
    // The diagonalization needs the bands' own reservation and a few small workspaces beyond it
    // (kilobytes): the least sliver, doubling from the reservation, under which the own-points
    // route succeeds. Forming the list needs megabytes, and must be refused at that same sliver.
    let mut sliver = bands_reservation(&s.crystal, list.len());
    let read = loop {
        let _squeeze = squeeze(&s.ctx, sliver);
        match analysis::bands_at(&s.crystal, &s.setup, &s.result, &list) {
            Ok(read) => break read,
            Err(Error::Budget { .. }) if sliver < LIMIT / 1024 => sliver *= 2,
            Err(error) => panic!("{threads} threads: {error:?} at a sliver of {sliver} bytes"),
        }
    };
    eprintln!("{threads} threads: own points read within a sliver of {sliver} bytes");
    assert!(
        reference == bits(&read),
        "{threads} threads: read points differ"
    );
    {
        let _squeeze = squeeze(&s.ctx, sliver);
        let weights = vec![1. / list.len() as f64; list.len()];
        assert!(
            refused(s.setup.matrices_at::<f64>(&s.ctx, &list, &weights)),
            "control: forming the list needs more than the {sliver} bytes the bands needed"
        );
    }
    // Stored by this call, read by the next one, which needs no memory at all.
    let stored = analysis::bands_at(&s.crystal, &s.setup, &s.result, &list).unwrap();
    assert!(reference == bits(&stored));
    let _squeeze = squeeze(&s.ctx, 0);
    let kept = analysis::bands_at(&s.crystal, &s.setup, &s.result, &list)
        .expect("the kept bands were solved again");
    assert!(
        reference == bits(&kept),
        "{threads} threads: kept bands differ"
    );
    reference
}

#[test]
fn the_crystals_own_points_are_read_not_formed() {
    let mut first: Option<(Vec<u64>, Vec<u64>)> = None;
    for threads in [1, 4] {
        let s = solved(threads);
        let zone = Reduction::of(&s.crystal, MESH, true).unwrap().mesh.points;
        assert!(
            zone.len() == s.crystal.points.len()
                && zone
                    .iter()
                    .zip(&s.crystal.points)
                    .all(|(k, p)| k.map(f64::to_bits) == p.fractional.map(f64::to_bits)),
            "the zone is the list the SCF formed, in its order"
        );
        let reference = own_points_are_read(&s, threads);
        match &first {
            None => first = Some(reference),
            Some(one) => assert!(*one == reference, "{threads} threads differ from 1"),
        }
    }
}

#[test]
fn the_own_points_route_holds_for_spin_and_gradient_crystals() {
    let mut polarized = silicon("lda-sr", "lda", false, 8, 0.);
    polarized.spin = true;
    polarized.moments = Some(vec![0., 0.]);
    let spin = solved_cell(2, &polarized);
    assert_eq!(spin.crystal.spins, 2);
    own_points_are_read(&spin, 2);
    own_points_are_read(&solved_cell(2, &silicon("pbe-sr", "pbe", false, 8, 0.)), 2);
}

#[test]
fn a_list_the_crystal_does_not_hold_is_formed_once_and_kept() {
    let mut first: Option<(Vec<u64>, Vec<u64>)> = None;
    for threads in [1, 4] {
        let s = solved(threads);
        let whole = Reduction::whole(&s.ctx, MESH, true).unwrap().mesh.full;
        assert!(whole.len() > s.crystal.points.len());
        let reference = bits(&formed(&s, &whole));
        {
            let _squeeze = squeeze(&s.ctx, 0);
            assert!(
                refused(analysis::bands_at(&s.crystal, &s.setup, &s.result, &whole)),
                "control: a list the crystal does not hold has matrices to form"
            );
        }
        let cold = analysis::bands_at(&s.crystal, &s.setup, &s.result, &whole).unwrap();
        assert!(
            reference == bits(&cold),
            "{threads} threads: formed bands differ"
        );
        let _squeeze = squeeze(&s.ctx, 0);
        let kept = analysis::bands_at(&s.crystal, &s.setup, &s.result, &whole)
            .expect("the second call formed or solved again");
        assert!(
            reference == bits(&kept),
            "{threads} threads: kept bands differ"
        );
        // The same points in another order are another list: formed, not read.
        let mut reversed = whole.clone();
        reversed.reverse();
        assert!(refused(analysis::bands_at(
            &s.crystal, &s.setup, &s.result, &reversed
        )));
        match &first {
            None => first = Some(reference),
            Some(one) => assert!(*one == reference, "{threads} threads differ from 1"),
        }
    }
}

#[test]
fn bands_kept_for_one_crystal_are_not_read_for_another() {
    let first = solved(2);
    let whole = Reduction::whole(&first.ctx, MESH, true).unwrap().mesh.full;
    analysis::bands_at(&first.crystal, &first.setup, &first.result, &whole).unwrap();
    {
        let _squeeze = squeeze(&first.ctx, 0);
        analysis::bands_at(&first.crystal, &first.setup, &first.result, &whole)
            .expect("control: the pair that formed the list reads it");
    }
    // Another crystal and setup of the same system, asked of the same result.
    let other = solved(2);
    let _squeeze = squeeze(&other.ctx, 0);
    assert!(
        refused(analysis::bands_at(
            &other.crystal,
            &other.setup,
            &first.result,
            &whole
        )),
        "a result paired with another crystal read the first pair's bands"
    );
}

#[test]
fn a_crystal_built_where_another_was_dropped_does_not_read_its_bands() {
    // The result outlives the crystal and the setup it was solved with (it does not own them).
    // A crystal and a setup built after the first pair is dropped are, on the heap, likely at the
    // same addresses: the kept key must not be the address, or they would read the first pair's
    // bands. Whether the allocator reuses the address or not, the list must be formed.
    let Solved {
        ctx,
        setup,
        crystal,
        result,
    } = solved(2);
    let whole = Reduction::whole(&ctx, MESH, true).unwrap().mesh.full;
    let (setup, crystal) = (Box::new(setup), Box::new(crystal));
    let addresses = (
        std::ptr::from_ref::<PeriodicSetup>(&setup),
        std::ptr::from_ref::<Crystal>(&crystal),
    );
    analysis::bands_at(&crystal, &setup, &result, &whole).unwrap();
    {
        let _squeeze = squeeze(&ctx, 0);
        analysis::bands_at(&crystal, &setup, &result, &whole)
            .expect("control: the pair that formed the list reads it");
    }
    drop((setup, crystal));
    let cell: Cell = silicon("lda-sr", "lda", false, 8, 0.);
    let (setup, crystal) = build_with_setup(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let (setup, crystal) = (Box::new(setup), Box::new(crystal));
    eprintln!(
        "the new pair is at the old addresses: setup {}, crystal {}",
        std::ptr::from_ref::<PeriodicSetup>(&setup) == addresses.0,
        std::ptr::from_ref::<Crystal>(&crystal) == addresses.1
    );
    let _squeeze = squeeze(&ctx, 0);
    assert!(
        refused(analysis::bands_at(&crystal, &setup, &result, &whole)),
        "a crystal built after another was dropped read the dropped one's bands"
    );
}

#[test]
fn the_kept_bands_are_given_back_to_a_reservation_that_needs_the_memory() {
    let s = solved(2);
    let whole = Reduction::whole(&s.ctx, MESH, true).unwrap().mesh.full;
    let reference = bits(&formed(&s, &whole));
    let idle = s.ctx.memory_used();
    assert_eq!(s.ctx.memory_reclaimable(), 0);
    let cold = analysis::bands_at(&s.crystal, &s.setup, &s.result, &whole).unwrap();
    assert!(reference == bits(&cold));
    let held = s.ctx.memory_reclaimable();
    assert!(held > 0, "the kept bands are reserved from the context");
    assert_eq!(
        s.ctx.memory_used(),
        idle,
        "and counted as free: no region is sized or refused for them"
    );
    assert!(
        4 * held <= s.ctx.free_budget_bytes(),
        "within a quarter of what was free"
    );
    // A layout that fills the free memory is not refused for the kept bands.
    let free = s.ctx.memory_limit() - s.ctx.memory_used();
    s.ctx
        .check_lanes(Level::Kpts, 4, free / 4)
        .expect("the kept bands are free to a layout");
    // More than what is free beside them, less than what is free once they are given back.
    let need = free - held / 2;
    let big = s
        .ctx
        .reserve(need)
        .expect("the kept bands are taken back for it");
    assert_eq!(s.ctx.memory_reclaimable(), 0, "the store was given back");
    assert_eq!(s.ctx.memory_used(), idle + need);
    drop(big);
    {
        let _squeeze = squeeze(&s.ctx, 0);
        assert!(
            refused(analysis::bands_at(&s.crystal, &s.setup, &s.result, &whole)),
            "the bands were given back, so the list has to be formed again"
        );
    }
    let again = analysis::bands_at(&s.crystal, &s.setup, &s.result, &whole).unwrap();
    assert!(reference == bits(&again), "formed again, the same bits");
    assert!(s.ctx.memory_reclaimable() > 0, "and kept again");
}
