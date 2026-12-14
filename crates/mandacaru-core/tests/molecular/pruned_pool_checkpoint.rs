//! A checkpoint written on one pool is refused on a pool the point group pruned, by name: a
//! fixed-ansatz document holds its generators as operators and finds them in the pool it resumes
//! in; a search chain holds raw pool indices and records its pool.
use crate::point_group_support::{bent_h3_problems, hydrogens};

use mandacaru_quantum::SolveOptions;

#[test]
fn a_checkpoint_written_on_another_pool_is_refused_by_name() {
    // A fixed-ansatz checkpoint holds its generators as operators and finds them in the pool of
    // the problem it resumes in; a search chain holds raw pool indices and records the pool. Both
    // refuse a pool pruned by the point group, and name it.
    use mandacaru_core::persistence::checkpoint;
    use mandacaru_quantum::search::vasqa::{SearchCheckpoint, SearchOptions};
    let (a, b, c) = (1.3, 0.8, 1.0);
    let (ctx, points) = hydrogens(&[[a, 0., -b], [-a, 0., -b], [0., 0., c]]);
    {
        // The second problem is the one of an excited-state run: the pool left whole.
        let (pruned, whole, _) = bent_h3_problems(&ctx, &points, "an excited-state method");
        assert!(pruned.pool.len() < whole.pool.len());

        let indices: Vec<usize> = (0..whole.pool.len()).collect();
        let energy = whole.evaluate(&[], &[], true).unwrap().energy;
        let document = checkpoint(
            &ctx,
            &whole,
            &indices,
            &vec![0.; indices.len()],
            false,
            "vqe",
            serde_json::json!({}),
            energy,
        )
        .unwrap();
        let error = document
            .resume(&pruned, &SolveOptions::default())
            .err()
            .expect("another pool")
            .to_string();
        assert!(
            error.contains("absent from native pool") && error.contains("point-group pruning"),
            "{error}"
        );

        let options = SearchOptions {
            max_steps: 2,
            max_length: 3,
            temperatures: [0.01, 0.01],
            seed: 5,
            ..Default::default()
        };
        let written = whole.search(&options, &[], &[]).unwrap();
        let longer = SearchOptions {
            max_steps: 3,
            ..options.clone()
        };
        // The record survives the JSON of the checkpoint document, and the same pool resumes.
        let restored =
            SearchCheckpoint::from_json(&written.checkpoint.to_json(), whole.pool.len(), 3)
                .unwrap();
        whole.resume_search(&longer, &restored, None, None).unwrap();
        let error = pruned
            .resume_search(&longer, &written.checkpoint, None, None)
            .err()
            .expect("another pool")
            .to_string();
        assert!(
            error.contains("search checkpoint pool differs from the problem's"),
            "{error}"
        );
        // A chain that records no pool cannot be checked, and is refused as such.
        let mut stored = written.checkpoint.to_json();
        stored.as_object_mut().unwrap().remove("pool");
        let error = SearchCheckpoint::from_json(&stored, whole.pool.len(), 3)
            .expect_err("no pool record")
            .to_string();
        assert!(error.contains("records no pool"), "{error}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_chain_on_the_pruned_pool_resumes_with_a_larger_step_limit_and_refuses_the_rest_by_name() {
    // The chain's identity is its pool, replicas, position temperature and schedule; the step
    // limit is not part of it (a chain stopped at its limit continues with a larger one, as a
    // loop checkpoint does with `max_iterations`), and a limit below the chain's step is
    // refused by name.
    use mandacaru_quantum::search::vasqa::SearchOptions;
    let (a, b, c) = (1.3, 0.8, 1.0);
    let (ctx, points) = hydrogens(&[[a, 0., -b], [-a, 0., -b], [0., 0., c]]);
    {
        let (pruned, whole, _) = bent_h3_problems(&ctx, &points, "an excited-state method");
        assert!(pruned.pool.len() < whole.pool.len());
        let options = SearchOptions {
            max_steps: 2,
            max_length: 3,
            temperatures: [0.01, 0.01],
            seed: 5,
            ..Default::default()
        };
        let written = pruned.search(&options, &[], &[]).unwrap();
        assert_eq!(written.checkpoint.step, 2);
        let longer = SearchOptions {
            max_steps: 3,
            ..options.clone()
        };
        let resumed = pruned
            .resume_search(&longer, &written.checkpoint, None, None)
            .unwrap();
        assert_eq!(resumed.checkpoint.step, 3);
        assert!(resumed.steps.len() < written.steps.len() + 3);
        let shorter = SearchOptions {
            max_steps: 1,
            ..options.clone()
        };
        let error = pruned
            .resume_search(&shorter, &written.checkpoint, None, None)
            .err()
            .expect("a limit below the chain's step")
            .to_string();
        assert!(error.contains("already exceeds max_steps"), "{error}");
        let hotter = SearchOptions {
            position_temperature: longer.position_temperature * 2.,
            ..longer.clone()
        };
        let error = pruned
            .resume_search(&hotter, &written.checkpoint, None, None)
            .err()
            .expect("another position temperature")
            .to_string();
        assert!(error.contains("position temperature"), "{error}");
        // The chain of the pruned pool is not the whole pool's.
        let error = whole
            .resume_search(&longer, &written.checkpoint, None, None)
            .err()
            .expect("another pool")
            .to_string();
        assert!(
            error.contains("search checkpoint pool differs from the problem's"),
            "{error}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
