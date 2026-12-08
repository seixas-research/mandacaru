//! The processor layout of a context (`kpts x bands x threads`): the effective width outside and
//! inside a parallel region, the lanes of a region on the persistent pool, re-entry into the
//! context from a lane without a deadlock, the share of the threads a lane's kernels inherit, the
//! counted workers, the order of results and errors, and the refusals.

use mandacaru_math::{fft::Fft3, Context, Error, Layout, Level, C64};

#[test]
fn a_context_has_one_level_until_its_processors_are_arranged() {
    let ctx = Context::new(Some(3), 1 << 20).unwrap();
    assert_eq!(
        ctx.layout(),
        Layout {
            kpts: 1,
            bands: 1,
            threads: 3
        }
    );
    assert_eq!(ctx.width(), 3);
    let ctx = Context::new(Some(2), 1 << 20)
        .unwrap()
        .with_layout(3, 2)
        .unwrap();
    assert_eq!(
        ctx.layout(),
        Layout {
            kpts: 3,
            bands: 2,
            threads: 2
        }
    );
    assert_eq!(ctx.layout().workers(), 12);
    assert_eq!(
        ctx.width(),
        12,
        "outside a region a kernel takes every processor"
    );
    for (kpts, bands) in [(0, 1), (1, 0)] {
        let refused = Context::new(Some(1), 1 << 20)
            .unwrap()
            .with_layout(kpts, bands);
        assert!(
            matches!(refused, Err(Error::Invalid(_))),
            "kpts={kpts} bands={bands}"
        );
    }
    let message = Context::new(Some(2), 1 << 20)
        .unwrap()
        .with_layout(32, 32)
        .expect_err("2048 processors exceed the limit")
        .to_string();
    assert!(message.contains("1024"), "{message}");
}

#[test]
fn k_point_tasks_run_on_their_lanes_with_their_share_and_return_in_index_order() {
    let ctx = Context::new(Some(2), 64 << 20)
        .unwrap()
        .with_layout(3, 1)
        .unwrap();
    assert_eq!(ctx.lanes(Level::Kpts, 10), 3);
    assert_eq!(ctx.lanes(Level::Kpts, 2), 2);
    let mut lanes = vec![0usize; ctx.lanes(Level::Kpts, 10)];
    let before = ctx.workers_total();
    let out = ctx
        .map_tasks(Level::Kpts, &mut lanes, 10, |done, i| {
            *done += 1;
            Ok((i, ctx.width(), mandacaru_kernels::runtime::thread_count()))
        })
        .unwrap();
    for (i, &(index, width, threads)) in out.iter().enumerate() {
        assert_eq!((index, width, threads), (i, 2, 2), "task {i}");
    }
    assert_eq!(lanes.iter().sum::<usize>(), 10, "every task ran once");
    assert_eq!(
        ctx.workers_total() - before,
        3,
        "each lane is one counted worker"
    );
    assert!(ctx.workers_peak() <= 3);
    assert_eq!(ctx.width(), 6, "the width is restored after the region");
}

#[test]
fn a_lane_reenters_its_context_and_runs_its_kernels_on_its_own_thread() {
    // 32^3 points: outside a lane the transform splits its lines over workers in each pass.
    let shape = [32, 32, 32];
    let input = |i: usize| -> Vec<C64> {
        (0..32768)
            .map(|j| C64::new(((j * 7 + i) % 11) as f64, ((j + 3 * i) % 5) as f64))
            .collect()
    };
    let serial = Context::new(Some(1), 512 << 20).unwrap();
    let expected: Vec<Vec<C64>> = (0..2)
        .map(|i| {
            let mut values = input(i);
            Fft3::new(&serial, shape)
                .unwrap()
                .transform(&mut values, false)
                .unwrap();
            values
        })
        .collect();
    let ctx = Context::new(Some(2), 512 << 20)
        .unwrap()
        .with_layout(2, 1)
        .unwrap();
    let before = ctx.workers_total();
    let mut units = vec![(); 2];
    // `Fft3::transform` runs `Context::run` on the pool thread of its lane: without the lane
    // marked as running for the context it would wait for the calling thread's region forever.
    let out = ctx
        .map_tasks(Level::Kpts, &mut units, 2, |_, i| {
            let mut values = input(i);
            Fft3::new(&ctx, shape)?.transform(&mut values, false)?;
            Ok(values)
        })
        .unwrap();
    // Two lanes, each one counted worker; a region opened inside a lane runs on the lane's own
    // thread (the pool's other threads serve the other lanes), so the passes start no worker.
    assert_eq!(ctx.workers_total() - before, 2);
    for (got, want) in out.iter().zip(&expected) {
        assert!(
            got.iter().zip(want).all(|(a, b)| a == b),
            "the transform depends on its lane"
        );
    }
}

#[test]
fn the_first_failing_task_by_index_is_reported() {
    let ctx = Context::new(Some(1), 1 << 20)
        .unwrap()
        .with_layout(4, 1)
        .unwrap();
    let mut units = vec![(); 4];
    for _ in 0..20 {
        let error = ctx
            .map_tasks(Level::Kpts, &mut units, 40, |_, i| {
                if i == 5 || i == 9 {
                    Err(Error::Invalid(format!("task {i}")))
                } else {
                    Ok(i)
                }
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "task 5");
    }
}

#[test]
fn lanes_that_do_not_fit_in_the_budget_are_refused_with_the_largest_that_does() {
    let ctx = Context::new(Some(1), 10_000)
        .unwrap()
        .with_layout(4, 1)
        .unwrap();
    assert!(ctx.check_lanes(Level::Kpts, 3, 3000).is_ok());
    let error = ctx.check_lanes(Level::Kpts, 4, 3000).unwrap_err();
    assert!(matches!(error, Error::LayoutBudget(_)), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("kpts=4") && message.contains("the largest kpts that fits is 3"),
        "{message}"
    );
    let _held = ctx.reserve(4000).unwrap();
    let message = ctx
        .check_lanes(Level::Kpts, 3, 3000)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("the largest kpts that fits is 2"),
        "{message}"
    );
}

#[test]
fn a_one_processor_context_runs_its_lanes_on_the_calling_thread() {
    let ctx = Context::new(Some(1), 1 << 20).unwrap();
    assert_eq!(ctx.lanes(Level::Kpts, 8), 1);
    assert_eq!(ctx.lanes(Level::Threads, 8), 1);
    let caller = std::thread::current().id();
    let mut units = vec![(); 1];
    let out = ctx
        .map_tasks(Level::Kpts, &mut units, 3, |_, i| {
            Ok((i, std::thread::current().id()))
        })
        .unwrap();
    assert!(out
        .iter()
        .enumerate()
        .all(|(i, &(j, id))| i == j && id == caller));
    assert_eq!(ctx.workers_total(), 0);
}

#[test]
fn the_auto_layout_spreads_the_processors_over_the_tasks_it_has_and_shrinks_to_the_budget() {
    let ctx = Context::new(Some(6), 64 << 20)
        .unwrap()
        .with_auto_layout()
        .unwrap();
    assert!(ctx.auto_layout());
    assert_eq!(ctx.layout().workers(), 6);
    assert_eq!(
        ctx.lanes(Level::Kpts, 4),
        4,
        "one lane per task up to the processors"
    );
    assert_eq!(ctx.lanes(Level::Kpts, 10), 6);
    assert_eq!(ctx.lanes(Level::Bands, 10), 1);
    // Three tasks on six processors: three lanes of two workers each.
    let mut lanes = vec![(); ctx.lanes(Level::Kpts, 3)];
    let out = ctx
        .map_tasks(Level::Kpts, &mut lanes, 3, |_, i| Ok((i, ctx.width())))
        .unwrap();
    assert_eq!(out, vec![(0, 2), (1, 2), (2, 2)]);
    assert_eq!(ctx.width(), 6);
    // Lanes that do not fit are fewer lanes, never a refusal.
    let small = Context::new(Some(4), 10_000)
        .unwrap()
        .with_auto_layout()
        .unwrap();
    assert_eq!(small.fit_lanes(Level::Kpts, 4, 3000).unwrap(), 3);
    let _held = small.reserve(9_500).unwrap();
    assert_eq!(small.fit_lanes(Level::Kpts, 4, 3000).unwrap(), 1);
    // An explicit layout is refused as before, and asks for no auto on top of it.
    let explicit = Context::new(Some(1), 10_000)
        .unwrap()
        .with_layout(4, 1)
        .unwrap();
    assert!(explicit.fit_lanes(Level::Kpts, 4, 3000).is_err());
    assert!(explicit.with_auto_layout().is_err());
    // Arranging the processors explicitly ends the auto layout.
    let arranged = Context::new(Some(2), 1 << 20)
        .unwrap()
        .with_auto_layout()
        .unwrap()
        .with_layout(2, 1)
        .unwrap();
    assert!(!arranged.auto_layout());
}

#[test]
fn independent_tasks_that_hold_memory_run_on_the_lanes_the_budget_leaves_and_return_the_same() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const PER_LANE: usize = 200 << 10;
    // Eight tasks that each reserve their bytes before they work, and count how many are inside.
    let run = |ctx: &Context| {
        let inside = AtomicUsize::new(0);
        let most = AtomicUsize::new(0);
        let out = ctx
            .map_independent_within(8, PER_LANE, |i| {
                let _held = ctx.reserve(PER_LANE)?;
                let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                let value =
                    (0..20_000u64).fold(i as u64, |a, k| a.wrapping_mul(31).wrapping_add(k));
                inside.fetch_sub(1, Ordering::SeqCst);
                Ok(value)
            })
            .unwrap();
        (out, most.load(Ordering::SeqCst))
    };
    let roomy = Context::new(Some(4), 64 << 20).unwrap();
    let (reference, _) = run(&roomy);
    assert_eq!(reference.len(), 8);
    // 1 MiB: half of it is 2 lanes of 200 KiB, never the 4 workers.
    let tight = Context::new(Some(4), 1 << 20).unwrap();
    let (out, most) = run(&tight);
    assert_eq!(out, reference, "the results do not depend on the lanes");
    assert!(most <= 2, "{most} tasks held their memory at once");
    assert!(tight.workers_peak() <= 2);
    assert!(tight.memory_peak() <= 1 << 20);
    // Room for one lane only: one task at a time, the same results.
    let one = Context::new(Some(4), 2 * PER_LANE).unwrap();
    let (out, most) = run(&one);
    assert_eq!(out, reference);
    assert_eq!(most, 1);
    // A budget that does not hold even one lane refuses, by name.
    let none = Context::new(Some(4), PER_LANE / 2).unwrap();
    let refused = none.map_independent_within(8, PER_LANE, |_| {
        let _held = none.reserve(PER_LANE)?;
        Ok(())
    });
    assert!(matches!(refused, Err(Error::Budget { .. })));
}

#[test]
fn independent_tasks_run_on_at_most_the_lanes_a_cap_names_and_return_the_same() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let ctx = Context::new(Some(4), 64 << 20).unwrap();
    let run = |cap: usize| {
        let inside = AtomicUsize::new(0);
        let most = AtomicUsize::new(0);
        let out = ctx
            .map_independent_capped(8, 0, cap, |i| {
                let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                let value =
                    (0..200_000u64).fold(i as u64, |a, k| a.wrapping_mul(31).wrapping_add(k));
                inside.fetch_sub(1, Ordering::SeqCst);
                Ok(value)
            })
            .unwrap();
        (out, most.load(Ordering::SeqCst))
    };
    let (reference, _) = run(usize::MAX);
    assert_eq!(reference.len(), 8);
    for cap in [0, 1, 2, 3] {
        let (out, most) = run(cap);
        assert_eq!(
            out, reference,
            "the results do not depend on a cap of {cap}"
        );
        assert!(
            most <= cap.max(1),
            "{most} tasks at once under a cap of {cap}"
        );
    }
}

#[test]
fn a_single_lane_keeps_the_context_policy_and_returns_the_bits_of_many_lanes() {
    // A task on the one lane of a cap of one still has the context's pool and its whole width
    // (the regions its kernels open run on the pool), and the results are those of four lanes.
    let ctx = Context::new(Some(4), 64 << 20).unwrap();
    assert_eq!(ctx.independent_lanes(8, 0, 1), 1);
    assert_eq!(ctx.independent_lanes(8, 0, usize::MAX), 4);
    let seen = |lanes: usize| {
        ctx.map_independent_lanes(lanes, 8, |i| {
            let value = (0..50_000u64).fold(i as u64, |a, k| a.wrapping_mul(31).wrapping_add(k));
            Ok((value, ctx.pool().is_some(), ctx.width()))
        })
        .unwrap()
    };
    let one = seen(1);
    let many = seen(4);
    for (i, (value, pool, width)) in one.iter().enumerate() {
        assert!(*pool, "task {i} on a single lane lost the pool");
        assert_eq!(
            *width,
            ctx.width(),
            "task {i} on a single lane lost the width"
        );
        assert_eq!(*value, many[i].0, "task {i} differs from the many-lane run");
    }
}

#[test]
fn the_free_budget_is_what_a_region_may_still_take_and_never_more_than_the_machine_has() {
    let ctx = Context::new(Some(1), 1 << 20).unwrap();
    let before = ctx.free_budget_bytes();
    assert!(before <= 1 << 20);
    let held = ctx.reserve(4096).unwrap();
    assert_eq!(ctx.free_budget_bytes(), before - 4096);
    drop(held);
    assert_eq!(ctx.free_budget_bytes(), before);
    // A budget larger than the machine is cut to what the machine has installed.
    if let Some(installed) = mandacaru_math::farm::installed_memory_mb() {
        let huge = Context::new(Some(1), isize::MAX as usize).unwrap();
        assert!(huge.free_budget_bytes() <= ((installed + 1) as usize) << 20);
    }
}
