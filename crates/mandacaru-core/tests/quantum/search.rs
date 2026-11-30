use mandacaru_algebra::{Encoding, Operator};
use mandacaru_math::{random::Rng, Context, C64};
use mandacaru_quantum::{
    search::kernel, search::kernel::Action, search::kernel::Kernel, search::kernel::Move,
    search::vasqa::canonical_architecture, search::vasqa::SearchCheckpoint,
    search::vasqa::SearchOptions, QuantumProblem,
};
use serde_json::json;
use std::collections::BTreeMap;

fn architectures(pool: usize, maximum: usize) -> Vec<Vec<usize>> {
    let mut all = vec![vec![]];
    let mut last = vec![vec![]];
    for _ in 0..maximum {
        let next: Vec<_> = last
            .iter()
            .flat_map(|source| {
                (0..pool).map(move |op| {
                    let mut next = source.clone();
                    next.push(op);
                    next
                })
            })
            .collect();
        all.extend(next.clone());
        last = next;
    }
    all
}

#[test]
fn proposal_mass_and_metropolis_balance_include_every_duplicate_edit() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    let kernel = Kernel::new(3, 3, [1.; 3]).unwrap();
    // Weights that depend on the whole state (position and operator), as a learned proposal's do:
    // the kernel is exact for any positive normalized weights, not only the positional ones.
    let normalized = |raw: Vec<f64>| {
        let total: f64 = raw.iter().sum();
        raw.into_iter().map(|w| w / total).collect::<Vec<_>>()
    };
    let removal = |state: &[usize]| {
        normalized(
            state
                .iter()
                .enumerate()
                .map(|(i, &op)| 1. / (1. + i as f64) + 0.1 * op as f64)
                .collect(),
        )
    };
    let insertion = |state: &[usize]| {
        normalized(
            (0..=state.len())
                .map(|s| 0.5 + 0.3 * s as f64 + 0.1 * state.iter().sum::<usize>() as f64)
                .collect(),
        )
    };
    let states = architectures(3, 3);
    let probabilities =
        |state: &[usize]| kernel::softmax(&[1. + state.len() as f64, 0.2, 0.5], 0.4).unwrap();
    let cost =
        |state: &[usize]| 0.1 * state.len() as f64 + 0.03 * state.iter().sum::<usize>() as f64;
    for source in &states {
        let p = probabilities(source);
        let actions = kernel
            .actions(&context, source, &p, &insertion(source), &removal(source))
            .unwrap();
        assert!((actions.items.iter().map(|(_, p)| p).sum::<f64>() - 1.).abs() < 1e-12);
        let mut exhaustive = BTreeMap::<Vec<usize>, f64>::new();
        for &(action, probability) in &actions.items {
            *exhaustive.entry(action.apply(source)).or_default() += probability;
        }
        for target in &states {
            let forward = kernel
                .log_q(
                    &context,
                    target,
                    source,
                    &p,
                    &insertion(source),
                    &removal(source),
                )
                .unwrap();
            assert!((forward.exp() - exhaustive.get(target).copied().unwrap_or(0.)).abs() < 1e-13);
            let reverse = kernel
                .log_q(
                    &context,
                    source,
                    target,
                    &probabilities(target),
                    &insertion(target),
                    &removal(target),
                )
                .unwrap();
            if forward.is_finite() && reverse.is_finite() {
                let temperature = 0.2;
                let lhs = (-cost(source) / temperature).exp()
                    * forward.exp()
                    * kernel::log_acceptance(
                        temperature,
                        cost(source),
                        cost(target),
                        forward,
                        reverse,
                    )
                    .min(0.)
                    .exp();
                let rhs = (-cost(target) / temperature).exp()
                    * reverse.exp()
                    * kernel::log_acceptance(
                        temperature,
                        cost(target),
                        cost(source),
                        reverse,
                        forward,
                    )
                    .min(0.)
                    .exp();
                assert!((lhs - rhs).abs() < 1e-13);
            }
        }
    }
    let q = kernel
        .log_q(
            &context,
            &[0, 0],
            &[0],
            &[0.2, 0.3, 0.5],
            &[0.3, 0.7],
            &[1.],
        )
        .unwrap()
        .exp();
    // Inserting operator 0 next to a 0 matches both slots: their masses are summed.
    assert!((q - 0.2 / 3.).abs() < 1e-14);
    let action = Action {
        kind: Move::Insert,
        position: 1,
        operator: 2,
    };
    assert_eq!(action.transfer(&[0.1, 0.2], false), vec![0.1, 0., 0.2]);
    assert_eq!(kernel::log_acceptance(0., 1., 0., -1., -2.), f64::INFINITY);
    assert_eq!(
        kernel::log_acceptance(0., 0., 1., -1., -2.),
        f64::NEG_INFINITY
    );
    assert!(kernel::softmax(&[1., 0.], 1e-10).is_err());
    let mut random = Rng(17);
    for _ in 0..100 {
        assert!(random.index(7) < 7);
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn native_search_reaches_the_independent_ground_state_and_screening_preserves_chain_draws() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let operator = Operator::new(
            &context,
            4,
            &[
                ("ZIII".into(), C64::new(0.3, 0.)),
                ("XXII".into(), C64::new(0.2, 0.)),
                ("YYII".into(), C64::new(0.2, 0.)),
            ],
        )
        .unwrap();
        let problem = QuantumProblem::new(
            &context,
            Encoding::new("jordan_wigner", 4, [1, 0]).unwrap(),
            operator,
            true,
            false,
            true,
        )
        .unwrap();
        let mut options = SearchOptions {
            max_steps: 40,
            max_length: 4,
            warm_start: false,
            seed: 7,
            ..Default::default()
        };
        let first = problem.search(&options, &[], &[]).unwrap();
        assert!((first.solution.energy + 0.5).abs() < 1e-9);
        assert!(!first.solution.success);
        assert!(first
            .solution
            .message
            .contains("no eigenstate convergence certificate"));
        let action = problem
            .hamiltonian
            .apply(
                &context,
                problem.register("test").unwrap(),
                first.solution.state.complex128().unwrap(),
            )
            .unwrap();
        let expected = mandacaru_quantum::evolution::inner(
            first.solution.state.complex128().unwrap(),
            action.as_slice(),
        )
        .re;
        assert!((expected - first.solution.energy).abs() < 1e-12);
        options.record = true;
        options.screen_insertions = 1;
        let recorded = problem.search(&options, &[], &[]).unwrap();
        // A chain that records nothing does not copy the four source vectors into its step rows;
        // the other fields, and so the chain, are the recorded chain's.
        let vectors = ["source_gradients", "source_probabilities", "source_removal"];
        assert!(first
            .steps
            .iter()
            .all(|row| vectors.iter().all(|name| row.get(*name).is_none())));
        let stripped: Vec<_> = recorded
            .steps
            .iter()
            .map(|row| {
                assert!(vectors.iter().all(|name| row.get(*name).is_some()));
                let mut row = row.clone();
                for name in vectors {
                    row.as_object_mut().unwrap().remove(name);
                }
                row
            })
            .collect();
        assert_eq!(first.steps, stripped);
        // Nothing is measured to weigh a position: the recorded removal weights are the
        // positional ones of the source's length, and no importance is recorded.
        for row in &recorded.steps {
            let removal: Vec<f64> = row["source_removal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w.as_f64().unwrap())
                .collect();
            let length = row["source"].as_array().unwrap().len();
            assert_eq!(
                removal,
                kernel::position_weights(length, options.position_temperature).unwrap()
            );
        }
        assert!(recorded.records.iter().any(|r| r["screened"] == true));
        assert_eq!(
            recorded
                .acceptance
                .iter()
                .map(|(_, tried)| tried)
                .sum::<usize>(),
            40
        );
        options.length_penalty = 1.;
        let penalized = problem.search(&options, &[], &[]).unwrap();
        assert!(penalized.solution.indices.is_empty());
        assert!((penalized.optimal_cost - penalized.solution.energy).abs() < 1e-12);
        options.transfer_steps = Some(3);
        options.length_penalty = 0.;
        let carried = problem
            .search(
                &options,
                &first.solution.indices,
                &first.solution.parameters,
            )
            .unwrap();
        assert!(carried.solution.seed.as_ref().unwrap().kept);
        assert_eq!(carried.steps.len(), 3);
        // With `warm_start = false` a sequence's cost is the optimum from zeros and its removal
        // weights are positional, both functions of the sequence alone: the transferred seed's rows
        // equal the rows of a chain that was never transferred.
        let seed_sequence = json!(first.solution.indices);
        let mut compared = 0;
        for carried_row in carried
            .records
            .iter()
            .filter(|r| r["source"] == seed_sequence)
        {
            for cold_row in recorded
                .records
                .iter()
                .filter(|r| r["source"] == seed_sequence)
            {
                assert_eq!(carried_row["source_cost"], cold_row["source_cost"]);
                assert_eq!(carried_row["source_removal"], cold_row["source_removal"]);
                compared += 1;
            }
        }
        assert!(
            compared > 0,
            "the seed sequence is not a source in both chains"
        );
        options.length_penalty = 1.;
        let refused = problem
            .search(
                &options,
                &first.solution.indices,
                &first.solution.parameters,
            )
            .unwrap();
        assert!(!refused.solution.seed.as_ref().unwrap().kept);
        assert_eq!(refused.steps.len(), 40);
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn the_checkpoint_records_the_position_temperature_and_a_resume_must_agree() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let operator = Operator::new(
            &context,
            4,
            &[
                ("ZIII".into(), C64::new(0.3, 0.)),
                ("XXII".into(), C64::new(0.2, 0.)),
                ("YYII".into(), C64::new(0.2, 0.)),
            ],
        )
        .unwrap();
        let problem = QuantumProblem::new(
            &context,
            Encoding::new("jordan_wigner", 4, [1, 0]).unwrap(),
            operator,
            true,
            false,
            true,
        )
        .unwrap();
        // 0.3 is not a dyadic fraction: the round trip through JSON must keep every bit.
        let options = SearchOptions {
            max_steps: 6,
            max_length: 4,
            position_temperature: 0.3,
            seed: 3,
            ..Default::default()
        };
        let first = problem.search(&options, &[], &[]).unwrap();
        assert_eq!(
            first.checkpoint.position_temperature.to_bits(),
            0.3_f64.to_bits()
        );
        let stored = first.checkpoint.to_json();
        let restored =
            SearchCheckpoint::from_json(&stored, problem.pool.len(), options.max_length).unwrap();
        assert_eq!(
            restored.position_temperature.to_bits(),
            options.position_temperature.to_bits()
        );
        let longer = SearchOptions {
            max_steps: 9,
            ..options.clone()
        };
        let resumed = problem
            .resume_search(&longer, &restored, None, None)
            .unwrap();
        assert_eq!(resumed.steps.len(), 3);
        // Another position temperature is another kernel: the resume raises.
        let other = SearchOptions {
            position_temperature: 0.5,
            ..longer
        };
        assert!(problem
            .resume_search(&other, &restored, None, None)
            .is_err());
        // A checkpoint without the field, or with an invalid one, is refused, never defaulted.
        for broken in [None, Some(json!(0.)), Some(json!(-1.)), Some(json!("0.3"))] {
            let mut value = stored.clone();
            match broken {
                None => {
                    value
                        .as_object_mut()
                        .unwrap()
                        .remove("position_temperature");
                }
                Some(bad) => value["position_temperature"] = bad,
            }
            assert!(SearchCheckpoint::from_json(&value, problem.pool.len(), 4).is_err());
        }
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn position_temperature_is_validated() {
    let base = SearchOptions::default();
    assert_eq!(base.position_temperature, 0.5);
    for bad in [0., -0.5, f64::NAN, f64::INFINITY] {
        assert!(SearchOptions {
            position_temperature: bad,
            ..base.clone()
        }
        .validate()
        .is_err());
    }
    // A temperature whose weights underflow (exp(-(1 - 1/L) / tau_p) below the smallest normal
    // number at the longest sequence) would lose the reverse support of an edit: refused, by name.
    let underflow = SearchOptions {
        position_temperature: 1e-3,
        ..base.clone()
    }
    .validate()
    .unwrap_err()
    .to_string();
    assert!(underflow.contains("position_temperature"), "{underflow}");
    // One operator at most has no spread at all, so even a tiny temperature is harmless there.
    assert!(SearchOptions {
        position_temperature: 1e-3,
        max_length: 1,
        ..base.clone()
    }
    .validate()
    .is_ok());
    assert!(SearchOptions {
        position_temperature: 0.25,
        ..base
    }
    .validate()
    .is_ok());
}

#[test]
fn the_canonical_architecture_merges_adjacent_operators_and_drops_identities() {
    let canonical = |indices: &[usize], parameters: &[f64]| {
        canonical_architecture(indices, parameters).expect("paired lists")
    };
    // A zero angle is an identity gate.
    assert_eq!(canonical(&[3, 5], &[0., 0.2]), [5]);
    assert_eq!(canonical(&[3, 5], &[1e-14, 0.2]), [5]);
    assert_eq!(canonical(&[3, 5], &[2e-14, 0.2]), [3, 5]);
    // Adjacent equal operators are one: e^{aG} e^{bG} = e^{(a+b)G}.
    assert_eq!(canonical(&[5, 5], &[0.1, 0.1]), [5]);
    assert_eq!(canonical(&[5, 5, 5], &[0.1, 0.1, 0.1]), [5]);
    // One stack pass: an equal operator adds its angle into the top, and a top whose angle falls to
    // zero is popped, so (+t, -t) cancels and a run that sums to zero leaves no operator.
    assert_eq!(canonical(&[5, 5], &[0.1, -0.1]), Vec::<usize>::new());
    assert_eq!(canonical(&[2, 5, 5, 7], &[0.3, 0.1, -0.1, 0.4]), [2, 7]);
    // Equal operators with another between them are a real edit: nothing merges.
    assert_eq!(canonical(&[5, 7, 5], &[0.1, 0.2, 0.1]), [5, 7, 5]);
    assert_eq!(canonical(&[], &[]), Vec::<usize>::new());
    // An identity between equal operators does not separate them: the state is e^{(a+b)G}.
    assert_eq!(canonical(&[5, 7, 5], &[0.1, 0., 0.1]), [5]);
    assert_eq!(canonical(&[5, 7, 5], &[0.1, 0., -0.1]), Vec::<usize>::new());
    assert_eq!(canonical(&[5, 7, 5], &[0.1, 1e-14, 0.1]), [5]);
    // A pair that cancels leaves its neighbors adjacent, and they merge in turn.
    assert_eq!(canonical(&[5, 7, 7, 5], &[0.1, 0.2, -0.2, 0.1]), [5]);
    // The lists pair one for one: a shorter or a longer angle list is an error, not a truncation.
    assert!(canonical_architecture(&[5, 7], &[0.1]).is_err());
    assert!(canonical_architecture(&[5], &[0.1, 0.2]).is_err());
    // The same architecture however it was reached compares equal.
    assert_eq!(
        canonical(&[2, 2, 7, 0], &[0.4, 0.1, 0.2, 0.]),
        canonical(&[2, 7], &[0.5, 0.2])
    );
}

#[test]
fn replica_options_are_validated() {
    let base = SearchOptions::default();
    assert!(SearchOptions {
        replicas: 0,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SearchOptions {
        replicas: 2,
        replica_spacing: 0.5,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SearchOptions {
        replicas: 2,
        replica_spacing: f64::INFINITY,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SearchOptions {
        replicas: 2,
        temperatures: [0.; 2],
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SearchOptions {
        replicas: 2,
        ..base.clone()
    }
    .validate()
    .is_ok());
    assert!(SearchOptions {
        replicas: 1,
        temperatures: [0.; 2],
        ..base
    }
    .validate()
    .is_ok());
}
