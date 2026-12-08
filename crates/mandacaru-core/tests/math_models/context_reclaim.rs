//! Memory a holder keeps only to reuse (`Reclaim`, `Reservation::make_reclaimable`): it counts as
//! free (`memory_used`, `free_budget_bytes`, `check_lanes`) only from the moment it is marked, a
//! reservation that would not fit is served by taking it back, a reservation that fits asks
//! nothing of the holder, a holder that is busy gives back nothing and the reservation is refused
//! as before, a reservation refused on memory another lane has since given back is tried again on
//! the memory as it is now, and a holder that is gone is forgotten.

use mandacaru_math::{Context, Error, Level, Reclaim, Reservation};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// A holder of one reservation, given back on request unless its lock is taken.
struct Cache {
    held: Mutex<Option<Reservation>>,
}

impl Reclaim for Cache {
    fn reclaim(&self) -> usize {
        let Ok(mut held) = self.held.try_lock() else {
            return 0;
        };
        held.take().map_or(0, |r| r.bytes())
    }
}

fn cache(ctx: &Context, bytes: usize) -> Arc<Cache> {
    let mut hold = ctx.reserve(bytes).unwrap();
    hold.make_reclaimable();
    let cache = Arc::new(Cache {
        held: Mutex::new(Some(hold)),
    });
    let holder: Arc<dyn Reclaim> = cache.clone();
    ctx.enroll_reclaimable(&holder);
    // Enrolling twice is one entry.
    ctx.enroll_reclaimable(&holder);
    cache
}

fn holds(cache: &Cache) -> bool {
    cache.held.lock().unwrap().is_some()
}

#[test]
fn a_reservation_that_would_not_fit_takes_back_what_a_holder_keeps() {
    let ctx = Context::new(Some(1), 1000).unwrap();
    let kept = cache(&ctx, 600);
    let fits = ctx.reserve(300).unwrap();
    assert!(
        holds(&kept),
        "a reservation that fits asks nothing of the holder"
    );
    drop(fits);
    let served = ctx.reserve(900).unwrap();
    assert!(!holds(&kept), "the holder was asked before the refusal");
    assert_eq!(ctx.memory_used(), 900);
    assert_eq!(ctx.memory_reclaimable(), 0);
    drop(served);
    assert_eq!(ctx.memory_used(), 0);
    // What nothing holds is refused as ever.
    assert!(matches!(
        ctx.reserve(1001),
        Err(Error::Budget {
            requested: 1001,
            available: 1000
        })
    ));
}

#[test]
fn what_a_holder_keeps_counts_as_free_to_every_region_that_sizes_or_refuses() {
    let ctx = Context::new(Some(1), 1000).unwrap();
    let kept = cache(&ctx, 600);
    assert_eq!(ctx.memory_reclaimable(), 600);
    assert_eq!(ctx.memory_used(), 0);
    assert_eq!(ctx.free_budget_bytes(), 1000);
    ctx.check_lanes(Level::Kpts, 4, 250)
        .expect("a layout that fills the budget is not refused for the holder's bytes");
    assert!(holds(&kept), "nothing was asked of the holder");
    // The same bytes held as ordinary memory refuse that layout.
    let ordinary = Context::new(Some(1), 1000).unwrap();
    let _held = ordinary.reserve(600).unwrap();
    assert!(matches!(
        ordinary.check_lanes(Level::Kpts, 4, 250),
        Err(Error::LayoutBudget(_))
    ));
}

#[test]
fn a_busy_holder_gives_back_nothing_and_the_reservation_is_refused() {
    let ctx = Context::new(Some(1), 1000).unwrap();
    let kept = cache(&ctx, 600);
    let busy = kept.held.lock().unwrap();
    assert!(
        matches!(
            ctx.reserve(700),
            Err(Error::Budget {
                requested: 700,
                available: 400
            })
        ),
        "a holder whose lock is taken is not waited for"
    );
    drop(busy);
    assert!(
        ctx.reserve(700).is_ok(),
        "served once the holder can be asked"
    );
}

/// A holder asked after another lane's `reclaim` has already taken what it kept: it has nothing
/// to give (0), and what that lane released is free by the time this one looks again.
struct Raced {
    released_meanwhile: Mutex<Option<Reservation>>,
}

impl Reclaim for Raced {
    fn reclaim(&self) -> usize {
        drop(self.released_meanwhile.lock().unwrap().take());
        0
    }
}

#[test]
fn a_reservation_refused_on_memory_another_lane_released_is_tried_again() {
    let ctx = Context::new(Some(2), 1000).unwrap();
    // What the holder keeps is marked, as a holder's reuse memory always is: a context with
    // nothing marked asks no holder.
    let mut kept = ctx.reserve(600).unwrap();
    kept.make_reclaimable();
    let raced = Arc::new(Raced {
        released_meanwhile: Mutex::new(Some(kept)),
    });
    let holder: Arc<dyn Reclaim> = raced.clone();
    ctx.enroll_reclaimable(&holder);
    // 700 does not fit beside the 600 read at first; the holder finds nothing to give (0) but the
    // 600 is released while it is asked, so the memory as it is now holds the reservation.
    let served = ctx
        .reserve(700)
        .expect("refused on a total that was no longer true");
    assert_eq!(ctx.memory_used(), 700);
    drop(served);
    // The same holder with nothing released meanwhile: the refusal stands.
    let _full = ctx.reserve(600).unwrap();
    assert!(matches!(
        ctx.reserve(700),
        Err(Error::Budget {
            requested: 700,
            available: 400
        })
    ));
}

/// A holder that counts the times it is asked.
struct Counted {
    asked: AtomicUsize,
    held: Mutex<Option<Reservation>>,
}

impl Reclaim for Counted {
    fn reclaim(&self) -> usize {
        self.asked.fetch_add(1, Ordering::SeqCst);
        self.held.lock().unwrap().take().map_or(0, |r| r.bytes())
    }
}

/// Holders are asked only while some reservation is marked: one enrolled with an unmarked
/// reservation is not asked when a reserve is refused, and keeps what it holds.
#[test]
fn a_holder_with_nothing_marked_is_not_asked_when_a_reserve_is_refused() {
    let ctx = Context::new(Some(1), 1000).unwrap();
    let counted = Arc::new(Counted {
        asked: AtomicUsize::new(0),
        held: Mutex::new(Some(ctx.reserve(600).unwrap())),
    });
    let holder: Arc<dyn Reclaim> = counted.clone();
    ctx.enroll_reclaimable(&holder);
    assert_eq!(ctx.memory_reclaimable(), 0);
    assert!(matches!(
        ctx.reserve(700),
        Err(Error::Budget {
            requested: 700,
            available: 400
        })
    ));
    assert_eq!(
        counted.asked.load(Ordering::SeqCst),
        0,
        "the holder was asked"
    );
    assert!(
        counted.held.lock().unwrap().is_some(),
        "its reservation was taken"
    );
    assert_eq!(ctx.memory_used(), 600);
    // Marked, the same holder is asked and gives the reservation back.
    counted
        .held
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .make_reclaimable();
    let served = ctx.reserve(700).unwrap();
    assert_eq!(counted.asked.load(Ordering::SeqCst), 1);
    assert!(counted.held.lock().unwrap().is_none());
    drop(served);
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn what_is_marked_reclaimable_is_free_only_from_the_mark() {
    let ctx = Context::new(Some(1), 1000).unwrap();
    let mut hold = ctx.reserve(600).unwrap();
    assert_eq!(ctx.memory_used(), 600, "an ordinary reservation is used");
    assert_eq!(ctx.memory_reclaimable(), 0);
    hold.make_reclaimable();
    hold.make_reclaimable();
    assert_eq!(ctx.memory_used(), 0, "marked, it is free (once)");
    assert_eq!(ctx.memory_reclaimable(), 600);
    hold.shrink_to(200).unwrap();
    assert_eq!(ctx.memory_reclaimable(), 200);
    drop(hold);
    assert_eq!(ctx.memory_used(), 0);
    assert_eq!(ctx.memory_reclaimable(), 0);
}

#[test]
fn a_holder_that_is_gone_is_forgotten() {
    let ctx = Context::new(Some(1), 1000).unwrap();
    drop(cache(&ctx, 600));
    assert_eq!(ctx.memory_used(), 0);
    assert_eq!(ctx.memory_reclaimable(), 0);
    assert!(matches!(ctx.reserve(1001), Err(Error::Budget { .. })));
    let kept = cache(&ctx, 100);
    assert!(ctx.reserve(1000).is_ok());
    assert!(!holds(&kept));
}
