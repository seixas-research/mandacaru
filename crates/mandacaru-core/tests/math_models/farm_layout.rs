//! The split of a machine between the concurrent tasks of a task farm: the threads of each worker,
//! the memory of each task, and the layouts that are refused by name.

use mandacaru_math::farm::{farm_layout, TaskDemand};

fn task(index: usize, memory_mb: Option<i64>, counts: &[i64]) -> TaskDemand {
    TaskDemand {
        label: format!("task {index} (t{index})"),
        memory_mb,
        counts: counts.to_vec(),
    }
}

fn refused(result: mandacaru_math::Result<mandacaru_math::farm::FarmLayout>) -> String {
    result.expect_err("the layout must be refused").to_string()
}

#[test]
fn the_cores_are_shared_out_and_never_exceeded() {
    let tasks: Vec<_> = (0..4).map(|i| task(i, Some(100), &[])).collect();
    for workers in 1..=8 {
        let layout = farm_layout(8, None, &tasks, workers, None, Some(1 << 20)).unwrap();
        assert_eq!(layout.workers, (workers as usize).min(4));
        assert_eq!(layout.threads, 8 / layout.workers);
        assert!(layout.workers * layout.threads <= 8);
        assert_eq!((layout.cores, layout.node_memory_mb), (8, 1 << 20));
    }
    // Workers beyond the tasks are not started, and the threads follow the workers that run.
    let two = farm_layout(8, None, &tasks[..2], 8, None, Some(1 << 20)).unwrap();
    assert_eq!((two.workers, two.threads), (2, 4));
    let message = refused(farm_layout(8, None, &tasks, 9, None, Some(1 << 20)));
    assert!(
        message.contains("--workers 9 exceeds the 8 cores"),
        "{message}"
    );
    let message = refused(farm_layout(8, None, &tasks, 0, None, Some(1 << 20)));
    assert!(
        message.contains("--workers must be at least 1"),
        "{message}"
    );
}

#[test]
fn an_explicit_thread_count_must_fit_in_the_cores() {
    let tasks: Vec<_> = (0..4).map(|i| task(i, Some(100), &[])).collect();
    let layout = farm_layout(8, None, &tasks, 2, Some(4), Some(1 << 20)).unwrap();
    assert_eq!((layout.workers, layout.threads), (2, 4));
    let message = refused(farm_layout(8, None, &tasks, 2, Some(5), Some(1 << 20)));
    assert!(
        message.contains("2 workers x 5 threads = 10 threads exceed the 8 cores"),
        "{message}"
    );
    let message = refused(farm_layout(8, None, &tasks, 2, Some(0), Some(1 << 20)));
    assert!(
        message.contains("--threads must be at least 1"),
        "{message}"
    );
    // A count that overflows the product is refused too, not wrapped.
    let message = refused(farm_layout(
        8,
        None,
        &tasks,
        2,
        Some(i64::MAX),
        Some(1 << 20),
    ));
    assert!(message.contains("exceed the 8 cores"), "{message}");
}

#[test]
fn a_task_without_memory_takes_an_equal_share_of_the_node() {
    let tasks = [task(0, None, &[]), task(1, None, &[])];
    let layout = farm_layout(4, None, &tasks, 2, None, Some(4096)).unwrap();
    assert_eq!(layout.memory_mb, 2048);
    // The machine's memory is the node's when none is given, and its absence is refused.
    let layout = farm_layout(4, Some(8192), &tasks, 2, None, None).unwrap();
    assert_eq!((layout.node_memory_mb, layout.memory_mb), (8192, 4096));
    let message = refused(farm_layout(4, None, &tasks, 2, None, None));
    assert!(message.contains("--node-memory-mb"), "{message}");
    let message = refused(farm_layout(4, None, &tasks, 2, None, Some(0)));
    assert!(
        message.contains("--node-memory-mb must be positive"),
        "{message}"
    );
}

#[test]
fn the_memory_of_the_largest_concurrent_tasks_must_fit_in_the_node() {
    let tasks = [
        task(0, Some(1024), &[]),
        task(1, Some(64), &[]),
        task(2, Some(1024), &[]),
    ];
    farm_layout(4, None, &tasks, 2, None, Some(2048)).unwrap();
    let message = refused(farm_layout(4, None, &tasks, 2, None, Some(1500)));
    assert!(
        message.contains("2 concurrent tasks need up to 2048 MiB"),
        "{message}"
    );
    // One worker holds only the largest task.
    farm_layout(4, None, &tasks, 1, None, Some(1500)).unwrap();
    let message = refused(farm_layout(
        4,
        None,
        &[task(0, Some(-1), &[])],
        1,
        None,
        Some(1500),
    ));
    assert!(
        message.contains("task 0 (t0): memory_mb must be positive"),
        "{message}"
    );
}

#[test]
fn a_task_that_needs_more_processors_than_its_worker_has_is_refused_by_name() {
    let tasks = [task(0, Some(100), &[2, 1]), task(1, Some(100), &[2, 3])];
    // Two workers on 8 cores have 4 threads each: 2 x 1 fits, 2 x 3 does not.
    let message = refused(farm_layout(8, None, &tasks, 2, None, Some(1 << 20)));
    assert!(
        message.contains(
            "task 1 (t1): parallelization asks for 6 processors but each worker has 4 threads"
        ),
        "{message}"
    );
    // A count below one is one.
    farm_layout(
        8,
        None,
        &[task(0, Some(100), &[0, -3, 4])],
        2,
        None,
        Some(1 << 20),
    )
    .unwrap();
}
