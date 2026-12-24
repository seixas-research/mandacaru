//! The numbers an SDK adapter consumes (`execution`): device-force sizing, job packing and gate
//! tallies, each against a count made by hand.
use mandacaru_quantum::{
    measurement::device_force_cost, measurement::equal_chunks, measurement::gate_tally,
    measurement::pack_jobs, measurement::reversed_wire, measurement::submission_key,
    measurement::SubmittedCircuit,
};

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn a_device_force_costs_one_plus_two_rdm_circuits_per_rotation_and_their_shots() {
    // 5 rotations: 11 RDM circuits of 4 bases each, plus 21 Hessian circuits, at 1000 shots.
    assert_eq!(device_force_cost(5, 21, 4, 1000).unwrap(), (11, 65, 65_000));
    assert_eq!(device_force_cost(0, 0, 3, 10).unwrap(), (1, 3, 30));
    assert!(device_force_cost(u64::MAX, 1, 1, 1).is_err());
}

#[test]
fn requests_pack_into_jobs_in_order_and_an_oversized_one_fills_a_job_alone() {
    assert_eq!(
        pack_jobs(&[3, 3, 3, 3, 3], Some(7)),
        vec![(vec![0, 1], 6), (vec![2, 3], 6), (vec![4], 3)]
    );
    assert_eq!(
        pack_jobs(&[9, 2, 2], Some(4)),
        vec![(vec![0], 9), (vec![1, 2], 4)]
    );
    assert_eq!(pack_jobs(&[5, 5, 5], None), vec![(vec![0, 1, 2], 15)]);
    assert_eq!(pack_jobs(&[5, 5], Some(0)), vec![(vec![0, 1], 10)]);
    assert!(pack_jobs(&[], Some(4)).is_empty());
}

#[test]
fn a_submission_key_ignores_the_order_it_is_listed_in_and_changes_with_anything_measured() {
    let generator = vec![("XY".to_string(), 0.0, 1.0), ("YX".to_string(), 0.0, -1.0)];
    let reversed: Vec<_> = generator.iter().cloned().rev().collect();
    let strings = names(&["ZI", "IZ"]);
    let settings = names(&["device", "1000"]);
    let key = |occupied: &[usize], angles: &[f64], generators: &[Vec<(String, f64, f64)>]| {
        let circuit = SubmittedCircuit {
            n_qubits: 2,
            occupied,
            angles,
            generators,
        };
        submission_key(&circuit, &strings, Some(4), &settings)
    };
    let listed = std::slice::from_ref(&generator);
    let base = key(&[0, 1], &[0.25], listed);
    assert_eq!(base.len(), 64);
    // The same submission: occupied qubits and terms in another order, an angle's sign of zero, and
    // an angle that differs below the twelfth place.
    assert_eq!(base, key(&[1, 0], &[0.25 + 1e-14], &[reversed]));
    assert_eq!(key(&[0], &[0.0], &[]), key(&[0], &[-0.0], &[]));
    // Another one: the reference, an angle, a coefficient, the strings, the limit, the settings.
    assert_ne!(base, key(&[0], &[0.25], listed));
    assert_ne!(base, key(&[0, 1], &[0.26], listed));
    let scaled = vec![("XY".to_string(), 0.0, 2.0), ("YX".to_string(), 0.0, -1.0)];
    assert_ne!(base, key(&[0, 1], &[0.25], &[scaled]));
    let circuit = SubmittedCircuit {
        n_qubits: 2,
        occupied: &[0, 1],
        angles: &[0.25],
        generators: listed,
    };
    assert_ne!(base, submission_key(&circuit, &strings, Some(5), &settings));
    assert_ne!(
        base,
        submission_key(&circuit, &strings[..1], Some(4), &settings)
    );
    assert_ne!(
        base,
        submission_key(&circuit, &strings, Some(4), &settings[..1])
    );
}

#[test]
fn gates_tally_by_arity_or_by_name_with_the_skipped_ones_left_out() {
    let gates = vec![
        ("h".to_string(), 1, 4),
        ("cx".to_string(), 2, 3),
        ("rzz".to_string(), 2, 2),
        ("barrier".to_string(), 3, 1),
        ("measure".to_string(), 1, 4),
    ];
    let skipped = names(&["barrier", "measure"]);
    // by arity: rzz counts as an entangler though it is not on the list
    assert_eq!(gate_tally(&gates, &skipped, None), (5, 4, 14));
    // by name: only cx is named, rzz is then single-qubit
    assert_eq!(
        gate_tally(&gates, &skipped, Some(&names(&["CX"]))),
        (3, 6, 14)
    );
    assert_eq!(gate_tally(&[], &[], None), (0, 0, 0));
}

#[test]
fn a_qubit_sits_on_the_wire_counted_from_the_other_end_and_chunks_are_equal_and_whole() {
    assert_eq!(
        (0..4)
            .map(|k| reversed_wire(4, k).unwrap())
            .collect::<Vec<_>>(),
        vec![3, 2, 1, 0]
    );
    assert!(reversed_wire(4, 4).is_err() && reversed_wire(0, 0).is_err());
    assert_eq!(equal_chunks(12, 3), vec![(0, 4), (4, 8), (8, 12)]);
    assert_eq!(
        equal_chunks(7, 3),
        vec![(0, 2), (2, 4), (4, 6)],
        "the remainder belongs to no chunk"
    );
    assert_eq!(equal_chunks(5, 0), Vec::<(usize, usize)>::new());
    assert_eq!(equal_chunks(0, 2), vec![(0, 0), (0, 0)]);
}

#[test]
fn circuits_share_their_common_leading_steps_and_a_readout_rotates_x_and_y_qubits() {
    use mandacaru_quantum::measurement::{budget_overrun, readout_rotation, shared_prefix};
    let batch = vec![vec![1, 2, 3, 4, 5], vec![1, 2, 3, 9], vec![1, 2, 3]];
    assert_eq!(shared_prefix(&batch), 3);
    assert_eq!(
        shared_prefix(&batch[..1]),
        0,
        "a single circuit shares with nothing"
    );
    assert_eq!(
        shared_prefix(&[vec![1, 2], vec![1, 3]]),
        0,
        "one step saves nothing"
    );
    assert_eq!(shared_prefix(&[vec![1, 2], vec![1, 2]]), 2);
    assert_eq!(shared_prefix::<u8>(&[]), 0);
    assert_eq!(
        readout_rotation("XYZI"),
        vec![("h", 0), ("sdg", 1), ("h", 1)]
    );
    let over = [("jobs".to_string(), 2000, 1500)];
    let message = budget_overrun("Provider(x)", (1234, 5), &over);
    assert!(
        message.contains("(jobs 2,000 > 1,500) after 1,234 jobs and 5 shots")
            && message.contains("backend_options={\"run_budget\": {'jobs': 2000}}"),
        "{message}"
    );
}
