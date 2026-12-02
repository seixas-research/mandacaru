//! Exclusive wall time of the named stages a calculation spends its time in.
//!
//! A [`Context`](crate::Context) owns one [`StageClock`]; `Context::stage(name)` returns a guard
//! that adds the wall time between its creation and its drop to the stage `name`, less the time
//! of the stages opened and closed inside it, so the sum over the stages never counts a second
//! twice. Only the thread that drives a calculation times: a guard opened on a lane of a pooled
//! parallel region does nothing (the lanes run side by side, and their wall times would sum to
//! more than the wall time of the region). A region of one worker has no lanes: it runs on the
//! calling thread, and a guard there times. So a stage opened inside a region shows at one
//! worker and vanishes above it; the sites are placed on the driving thread, outside any
//! region, for that reason. A guard costs two clock reads and one lock, so a
//! stage is opened around a phase (a factorization, a Fock build, a loop over the mesh), never
//! inside an inner loop.
use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};
use std::time::Instant;

thread_local! {
    /// The seconds the stages opened inside each stage open on this thread have taken, innermost
    /// last: the part of a stage's wall time that belongs to its children.
    static NESTED: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// The contexts this thread is the driving thread of: the threads that entered
    /// [`Context::run`](crate::Context::run) for them (and did not re-enter it). A thread a kernel
    /// started inherits the scopes of its parent but not this mark.
    static DRIVING: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Marks the calling thread as the driving thread of the context `id` until it drops.
pub(crate) struct DriverMark(usize);

impl DriverMark {
    pub(crate) fn enter(id: usize) -> Self {
        DRIVING.with(|driving| driving.borrow_mut().push(id));
        Self(id)
    }
}

impl Drop for DriverMark {
    fn drop(&mut self) {
        DRIVING.with(|driving| {
            let mut driving = driving.borrow_mut();
            if let Some(at) = driving.iter().rposition(|&id| id == self.0) {
                driving.remove(at);
            }
        });
    }
}

/// Whether the calling thread is the driving thread of the context `id`.
pub(crate) fn is_driving(id: usize) -> bool {
    DRIVING.with(|driving| driving.borrow().contains(&id))
}

/// The accumulated exclusive seconds of every stage a context has timed, in the order each stage
/// first closed.
#[derive(Debug, Default)]
pub(crate) struct StageClock {
    totals: Mutex<Vec<(&'static str, f64)>>,
}

impl StageClock {
    fn add(&self, name: &'static str, seconds: f64) {
        let mut totals = self.totals.lock().unwrap_or_else(|e| e.into_inner());
        match totals.iter_mut().find(|(known, _)| *known == name) {
            Some((_, total)) => *total += seconds,
            None => totals.push((name, seconds)),
        }
    }
    pub(crate) fn seconds(&self) -> Vec<(&'static str, f64)> {
        self.totals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
    /// The seconds each stage has gained since `marks` (an earlier [`StageClock::seconds`]),
    /// the stages that gained none left out.
    pub(crate) fn seconds_since(&self, marks: &[(String, f64)]) -> Vec<(&'static str, f64)> {
        self.seconds()
            .into_iter()
            .filter_map(|(name, total)| {
                let before = marks
                    .iter()
                    .find(|(known, _)| known == name)
                    .map_or(0., |(_, seconds)| *seconds);
                (total > before).then_some((name, total - before))
            })
            .collect()
    }
}

/// Times one stage until it drops ([`Context::stage`](crate::Context::stage)).
#[must_use = "a stage is timed until its guard drops"]
pub struct StageGuard {
    running: Option<(Arc<StageClock>, &'static str, Instant)>,
    /// The guard closes on the thread that opened it, where its nested stages are kept.
    _thread: PhantomData<*const ()>,
}

impl StageGuard {
    pub(crate) fn start(clock: &Arc<StageClock>, name: &'static str) -> Self {
        NESTED.with(|nested| nested.borrow_mut().push(0.));
        Self {
            running: Some((clock.clone(), name, Instant::now())),
            _thread: PhantomData,
        }
    }
    /// A guard that times nothing (opened where no stage is timed).
    pub(crate) fn inert() -> Self {
        Self {
            running: None,
            _thread: PhantomData,
        }
    }
    /// Closes the stage after `elapsed` seconds (a guard dropped reads its own clock): the stage
    /// is credited those seconds less the ones its nested stages took, and its parent is told
    /// how long the whole took.
    fn close(&mut self, elapsed: f64) {
        let Some((clock, name, _)) = self.running.take() else {
            return;
        };
        let inside = NESTED.with(|nested| {
            let mut nested = nested.borrow_mut();
            let inside = nested.pop().unwrap_or(0.);
            if let Some(parent) = nested.last_mut() {
                *parent += elapsed;
            }
            inside
        });
        clock.add(name, (elapsed - inside).max(0.));
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        if let Some((_, _, start)) = &self.running {
            let elapsed = start.elapsed().as_secs_f64();
            self.close(elapsed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{StageClock, StageGuard};
    use crate::Context;
    use std::sync::Arc;

    #[test]
    fn nested_stages_never_count_a_second_twice_and_repeated_ones_accumulate() {
        let clock = Arc::new(StageClock::default());
        // An outer stage of 5 s with a stage of 3 s inside it, then the inner stage again for 1 s.
        let mut outer = StageGuard::start(&clock, "outer");
        let mut inner = StageGuard::start(&clock, "inner");
        inner.close(3.);
        outer.close(5.);
        let mut again = StageGuard::start(&clock, "inner");
        again.close(1.);
        // The inner stage closes first and its second visit joins the first; the outer stage
        // keeps the 2 s that are its own; the whole is the 6 s of wall time, counted once.
        assert_eq!(clock.seconds(), [("inner", 4.), ("outer", 2.)]);
    }

    #[test]
    fn a_stage_nested_two_deep_credits_each_level_with_its_own_seconds() {
        let clock = Arc::new(StageClock::default());
        let mut a = StageGuard::start(&clock, "a");
        let mut b = StageGuard::start(&clock, "b");
        let mut c = StageGuard::start(&clock, "c");
        c.close(1.);
        b.close(3.);
        a.close(7.);
        assert_eq!(clock.seconds(), [("c", 1.), ("b", 2.), ("a", 4.)]);
    }

    #[test]
    fn what_a_stage_gained_since_a_mark_is_reported_alone() {
        let clock = Arc::new(StageClock::default());
        StageGuard::start(&clock, "before").close(2.);
        let marks: Vec<_> = clock
            .seconds()
            .into_iter()
            .map(|(name, seconds)| (name.to_string(), seconds))
            .collect();
        StageGuard::start(&clock, "after").close(5.);
        StageGuard::start(&clock, "before").close(1.);
        assert_eq!(clock.seconds_since(&marks), [("before", 1.), ("after", 5.)]);
        // Nothing gained since the latest totals; a mark of nothing reports everything.
        let latest: Vec<_> = clock
            .seconds()
            .into_iter()
            .map(|(name, seconds)| (name.to_string(), seconds))
            .collect();
        assert!(clock.seconds_since(&latest).is_empty());
        assert_eq!(clock.seconds_since(&[]), clock.seconds());
    }

    #[test]
    fn a_context_names_the_stages_in_the_order_they_close_and_its_clones_share_them() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        drop(ctx.stage("first"));
        drop(ctx.stage("second"));
        drop(ctx.stage("first"));
        let names: Vec<_> = ctx.clone().stage_seconds().iter().map(|s| s.0).collect();
        assert_eq!(names, ["first", "second"]);
    }

    #[test]
    fn the_driving_mark_belongs_to_the_thread_that_entered_and_ends_with_its_guard() {
        use super::{is_driving, DriverMark};
        assert!(!is_driving(7));
        let mark = DriverMark::enter(7);
        assert!(is_driving(7) && !is_driving(8));
        // A thread started from here does not inherit the mark.
        assert!(!std::thread::spawn(|| is_driving(7)).join().unwrap());
        drop(mark);
        assert!(!is_driving(7));
    }

    #[test]
    fn only_the_driving_thread_of_a_calculation_times() {
        let ctx = Context::new(Some(2), 1 << 20).unwrap();
        ctx.run(|| {
            drop(ctx.stage("driver"));
            // A pool thread, inside the calculation, adds nothing beside the driving thread.
            ctx.pool().unwrap().install(|| drop(ctx.stage("pool")));
        });
        drop(ctx.stage("outside"));
        ctx.pool()
            .unwrap()
            .install(|| drop(ctx.stage("pool outside")));
        let names: Vec<_> = ctx.stage_seconds().iter().map(|s| s.0).collect();
        assert_eq!(names, ["driver", "outside"]);
    }

    #[test]
    fn a_lane_times_nothing() {
        let ctx = Context::new(Some(2), 1 << 20).unwrap();
        ctx.run_lanes(crate::Level::Threads, &mut [(), ()], |_, _| {
            let _stage = ctx.stage("lane");
            Ok(())
        })
        .unwrap();
        assert!(ctx.stage_seconds().is_empty());
    }
}
