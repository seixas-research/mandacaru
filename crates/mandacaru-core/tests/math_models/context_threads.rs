//! The worker counts a context reports: the default a context takes and the hardware width.

use mandacaru_math::{default_threads, hardware_threads, Context};

#[test]
fn a_context_without_a_request_takes_the_default_and_a_request_overrides_it() {
    let default = default_threads();
    assert!((1..=mandacaru_kernels::runtime::MAX_THREADS).contains(&default));
    assert_eq!(Context::new(None, 1 << 20).unwrap().width(), default);
    assert_eq!(Context::new(Some(3), 1 << 20).unwrap().width(), 3);
}

#[test]
fn the_automatic_count_of_a_rank_is_its_share_of_the_node_unless_a_count_was_chosen() {
    use mandacaru_kernels::runtime::{automatic_threads, MAX_THREADS};
    use std::collections::HashMap;
    let count = |pairs: &[(&str, &str)], hardware: usize, ranks: usize| {
        let environment: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        automatic_threads(|name| environment.get(name).cloned(), hardware, ranks)
    };
    // The hardware threads of the node are shared out, at least one each, and a process alone
    // (or a launch of one rank) takes them all.
    assert_eq!(count(&[], 8, 1), 8);
    assert_eq!(count(&[], 8, 2), 4);
    assert_eq!(count(&[], 8, 3), 2);
    assert_eq!(count(&[], 8, 8), 1);
    assert_eq!(count(&[], 8, 64), 1);
    assert_eq!(count(&[], 8, 0), 8);
    // A count somebody chose is honored as given, never divided: the variable of this program
    // first, then the one of the threading libraries; text that is not a positive count is
    // not a choice.
    assert_eq!(count(&[("MANDACARU_NUM_THREADS", "3")], 8, 2), 3);
    assert_eq!(count(&[("OMP_NUM_THREADS", "5")], 8, 2), 5);
    assert_eq!(
        count(
            &[("MANDACARU_NUM_THREADS", "3"), ("OMP_NUM_THREADS", "5")],
            8,
            2
        ),
        3
    );
    assert_eq!(count(&[("MANDACARU_NUM_THREADS", "0")], 8, 2), 4);
    assert_eq!(count(&[("OMP_NUM_THREADS", "many")], 8, 2), 4);
    assert_eq!(
        count(&[("MANDACARU_NUM_THREADS", "100000")], 8, 2),
        MAX_THREADS
    );
}

#[test]
fn the_hardware_width_is_at_least_one_thread_and_does_not_follow_a_context() {
    let width = hardware_threads();
    assert!(width >= 1);
    let _one = Context::new(Some(1), 1 << 20).unwrap();
    assert_eq!(hardware_threads(), width);
}

#[test]
fn concurrent_jobs_share_the_hardware_threads_and_each_keeps_one() {
    use mandacaru_math::worker_threads;
    assert_eq!(worker_threads(1), hardware_threads());
    assert_eq!(worker_threads(0), hardware_threads());
    assert_eq!(worker_threads(hardware_threads() * 1000), 1);
}
