//! The annealing schedules of the architecture search (`search::vasqa::Schedule`): the curve
//! each one runs along, its endpoints, the replica ladder, and the checkpoint that records it.
//! The temperature of every step is read from the step rows, which carry the value the chain used.
use crate::search_support;
use mandacaru_math::Context;
use mandacaru_quantum::search::vasqa::{Annealing, Schedule, SearchCheckpoint, SearchOptions};
use mandacaru_quantum::QuantumProblem;

const SCHEDULES: [Schedule; 2] = [Schedule::Geometric, Schedule::Logarithmic];
const ENDPOINTS: [f64; 2] = [0.02, 0.0005];

fn options(schedule: Schedule, steps: usize) -> SearchOptions {
    SearchOptions {
        max_steps: steps,
        max_length: 2,
        temperatures: ENDPOINTS,
        schedule,
        seed: 5,
        ..Default::default()
    }
}

fn temperatures(steps: &[serde_json::Value], replica: Option<usize>) -> Vec<f64> {
    steps
        .iter()
        .filter(|row| replica.is_none_or(|r| row["replica"] == r))
        .map(|row| row["temperature"].as_f64().unwrap())
        .collect()
}

/// The schedule written out from its definition, independently of the driver.
fn expected(schedule: Schedule, k: usize, steps: usize) -> f64 {
    let [hot, cold] = ENDPOINTS;
    match schedule {
        Schedule::Geometric => hot * (cold / hot).powf(k as f64 / (steps - 1) as f64),
        Schedule::Logarithmic => {
            let a = (hot / cold - 1.) / (steps as f64).ln();
            hot / (1. + a * (1. + k as f64).ln())
        }
    }
}

#[test]
fn both_schedules_start_at_the_initial_and_end_at_the_final_temperature_monotonically() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let problem = search_support::problem(&context);
        let steps = 12;
        for schedule in SCHEDULES {
            let result = problem.search(&options(schedule, steps), &[], &[]).unwrap();
            let t = temperatures(&result.steps, None);
            assert_eq!(t.len(), steps);
            // k = 0 is exact; k = N - 1 reaches the final temperature to rounding.
            assert_eq!(t[0], ENDPOINTS[0], "{schedule:?}");
            assert!(
                (t[steps - 1] / ENDPOINTS[1] - 1.).abs() < 1e-12,
                "{schedule:?}: {} vs {}",
                t[steps - 1],
                ENDPOINTS[1]
            );
            assert!(t.windows(2).all(|w| w[1] < w[0]), "{schedule:?}: {t:?}");
            for (k, value) in t.iter().enumerate() {
                let wanted = expected(schedule, k, steps);
                assert!(
                    (value / wanted - 1.).abs() < 1e-14,
                    "{schedule:?} k={k}: {value} vs {wanted}"
                );
            }
        }
        // The logarithmic curve cools early and then crawls: far below the geometric one at k = 2.
        let geometric = temperatures(
            &problem
                .search(&options(Schedule::Geometric, steps), &[], &[])
                .unwrap()
                .steps,
            None,
        );
        let logarithmic = temperatures(
            &problem
                .search(&options(Schedule::Logarithmic, steps), &[], &[])
                .unwrap()
                .steps,
            None,
        );
        assert!(logarithmic[2] < geometric[2]);
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn one_step_and_equal_endpoints_are_a_constant_temperature() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let problem = search_support::problem(&context);
        for schedule in SCHEDULES {
            let single = problem.search(&options(schedule, 1), &[], &[]).unwrap();
            assert_eq!(temperatures(&single.steps, None), [ENDPOINTS[0]]);
            let flat = SearchOptions {
                temperatures: [0.003; 2],
                ..options(schedule, 6)
            };
            let result = problem.search(&flat, &[], &[]).unwrap();
            assert_eq!(temperatures(&result.steps, None), [0.003; 6]);
        }
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn replica_r_runs_at_the_spacing_to_the_r_times_the_schedule() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let problem = search_support::problem(&context);
        let (steps, spacing) = (6, 1.5_f64);
        for schedule in SCHEDULES {
            let ladder = SearchOptions {
                replicas: 3,
                replica_spacing: spacing,
                ..options(schedule, steps)
            };
            let result = problem.search(&ladder, &[], &[]).unwrap();
            let base = temperatures(&result.steps, Some(0));
            assert_eq!(base.len(), steps);
            for (k, value) in base.iter().enumerate() {
                assert!((value / expected(schedule, k, steps) - 1.).abs() < 1e-14);
            }
            for replica in 1..3 {
                let scaled = temperatures(&result.steps, Some(replica));
                assert_eq!(scaled.len(), steps);
                for (cold, hot) in base.iter().zip(&scaled) {
                    assert_eq!(*hot, cold * spacing.powi(replica as i32), "{schedule:?}");
                }
            }
        }
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn an_unknown_schedule_is_refused_and_each_name_round_trips() {
    for schedule in SCHEDULES {
        assert_eq!(Schedule::parse(schedule.name()).unwrap(), schedule);
    }
    assert_eq!(Schedule::default(), Schedule::Geometric);
    assert_eq!(
        options(Schedule::Geometric, 3).schedule,
        Schedule::Geometric
    );
    for bad in ["linear", "Geometric", "log", "", "exponential"] {
        assert!(Schedule::parse(bad).is_err(), "{bad:?}");
    }
    // The same validation holds for both schedules: negative, or zero ends that differ.
    for schedule in SCHEDULES {
        for ends in [[-0.1, 0.001], [0.1, 0.], [0., 0.1], [f64::NAN, 0.1]] {
            let bad = SearchOptions {
                temperatures: ends,
                ..options(schedule, 5)
            };
            assert!(bad.validate().is_err(), "{schedule:?} {ends:?}");
        }
        let greedy = SearchOptions {
            temperatures: [0.; 2],
            ..options(schedule, 5)
        };
        assert!(greedy.validate().is_ok());
    }
}

#[test]
fn the_checkpoint_records_the_schedule_and_a_resume_must_agree() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let problem = search_support::problem(&context);
        let max_length = 2;
        // A constant temperature makes the chain independent of the number of steps its first
        // leg was asked for, so the resumed chain can be compared with the uninterrupted one.
        let flat = |schedule, steps| SearchOptions {
            temperatures: [0.01; 2],
            ..options(schedule, steps)
        };
        let full = problem
            .search(&flat(Schedule::Logarithmic, 10), &[], &[])
            .unwrap();
        let first = problem
            .search(&flat(Schedule::Logarithmic, 5), &[], &[])
            .unwrap();
        assert_eq!(first.checkpoint.schedule, Schedule::Logarithmic);
        let stored = first.checkpoint.to_json();
        assert_eq!(stored["schedule"], "logarithmic");
        let restored =
            SearchCheckpoint::from_json(&stored, problem.pool.len(), max_length).unwrap();
        assert_eq!(restored.schedule, Schedule::Logarithmic);
        assert_eq!(restored.step, 5);
        let resumed = problem
            .resume_search(&flat(Schedule::Logarithmic, 10), &restored, None, None)
            .unwrap();
        // Bit for bit: every row of the second half, and the outcome.
        assert_eq!(resumed.steps, full.steps[5..]);
        assert_eq!(resumed.final_indices, full.final_indices);
        assert_eq!(resumed.acceptance, full.acceptance);
        assert_eq!(resumed.best_energy.to_bits(), full.best_energy.to_bits());
        assert_eq!(resumed.final_energy.to_bits(), full.final_energy.to_bits());
        // Another schedule is another anneal: the resume raises, as it does for another tau_p.
        assert!(problem
            .resume_search(&flat(Schedule::Geometric, 10), &restored, None, None)
            .is_err());
        let other_tau = SearchOptions {
            position_temperature: 0.25,
            ..flat(Schedule::Logarithmic, 10)
        };
        assert!(problem
            .resume_search(&other_tau, &restored, None, None)
            .is_err());
        // A checkpoint without the field, or naming an unknown one, is refused, never defaulted.
        for broken in [
            None,
            Some(serde_json::json!("linear")),
            Some(serde_json::json!(3)),
        ] {
            let mut value = stored.clone();
            match broken {
                None => {
                    value.as_object_mut().unwrap().remove("schedule");
                }
                Some(bad) => value["schedule"] = bad,
            }
            assert!(SearchCheckpoint::from_json(&value, problem.pool.len(), max_length).is_err());
        }
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn an_annealed_resume_continues_the_curve_of_the_longer_chain() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let problem = search_support::problem(&context);
        let (half, whole) = (5, 10);
        for schedule in SCHEDULES {
            let first = problem.search(&options(schedule, half), &[], &[]).unwrap();
            let restored =
                SearchCheckpoint::from_json(&first.checkpoint.to_json(), problem.pool.len(), 2)
                    .unwrap();
            let resumed = problem
                .resume_search(&options(schedule, whole), &restored, None, None)
                .unwrap();
            // The second leg runs steps 5..9 of the ten-step curve, not the first leg's.
            let t = temperatures(&resumed.steps, None);
            assert_eq!(t.len(), whole - half);
            for (offset, value) in t.iter().enumerate() {
                let wanted = expected(schedule, half + offset, whole);
                assert!(
                    (value / wanted - 1.).abs() < 1e-14,
                    "{schedule:?} k={}: {value} vs {wanted}",
                    half + offset
                );
            }
            // The same restored state resumed twice is the same chain.
            let again = problem
                .resume_search(&options(schedule, whole), &restored, None, None)
                .unwrap();
            assert_eq!(again.steps, resumed.steps);
        }
    }
    assert_eq!(context.memory_used(), 0);
}

/// A one-operator start that the relaxation keeps (it lowers the energy of the reference).
fn kept_start(problem: &QuantumProblem) -> (Vec<usize>, Vec<f64>) {
    (0..problem.pool.len())
        .find_map(|index| {
            let probe = problem
                .search(&options(Schedule::Geometric, 1), &[index], &[0.1])
                .unwrap();
            probe
                .solution
                .seed
                .is_some_and(|seed| seed.kept)
                .then(|| (vec![index], vec![0.1]))
        })
        .expect("one operator of the pool lowers the energy of the reference")
}

const SEEDED: Annealing = Annealing {
    temperatures: [0.004, 0.001],
    schedule: Schedule::Logarithmic,
};

#[test]
fn a_kept_seed_runs_its_own_curve_and_any_other_start_the_main_one() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let problem = search_support::problem(&context);
        let (start, angles) = kept_start(&problem);
        let (main_steps, seeded_steps) = (12, 5);
        let asked = SearchOptions {
            transfer_steps: Some(seeded_steps),
            seeded: Some(SEEDED),
            ..options(Schedule::Geometric, main_steps)
        };
        // A kept seed: `transfer_steps` steps on the seeded logarithmic curve, from 0.004 to
        // 0.001, strictly decreasing, and the checkpoint records the curve the chain ran on.
        let kept = problem.search(&asked, &start, &angles).unwrap();
        let t = temperatures(&kept.steps, None);
        assert_eq!(t.len(), seeded_steps);
        assert_eq!(t[0], SEEDED.temperatures[0]);
        assert!((t[seeded_steps - 1] / SEEDED.temperatures[1] - 1.).abs() < 1e-12);
        assert!(t.windows(2).all(|w| w[1] < w[0]), "{t:?}");
        let rate =
            (SEEDED.temperatures[0] / SEEDED.temperatures[1] - 1.) / (seeded_steps as f64).ln();
        for (k, value) in t.iter().enumerate() {
            let wanted = SEEDED.temperatures[0] / (1. + rate * (1. + k as f64).ln());
            assert!(
                (value / wanted - 1.).abs() < 1e-14,
                "k={k}: {value} vs {wanted}"
            );
        }
        assert!(kept.checkpoint.seeded_kept);
        assert_eq!(kept.checkpoint.schedule, Schedule::Logarithmic);
        // No start, or one the relaxation does not keep: the full chain on the main curve.
        let unseeded = problem.search(&asked, &[], &[]).unwrap();
        let t = temperatures(&unseeded.steps, None);
        assert_eq!(t.len(), main_steps);
        for (k, value) in t.iter().enumerate() {
            let wanted = expected(Schedule::Geometric, k, main_steps);
            assert!(
                (value / wanted - 1.).abs() < 1e-14,
                "k={k}: {value} vs {wanted}"
            );
        }
        assert!(!unseeded.checkpoint.seeded_kept);
        assert_eq!(unseeded.checkpoint.schedule, Schedule::Geometric);
        // The seeded curve is validated like the main one, whatever its schedule.
        for ends in [[-0.1, 0.001], [0.1, 0.], [f64::NAN, 0.1]] {
            let bad = SearchOptions {
                seeded: Some(Annealing {
                    temperatures: ends,
                    ..SEEDED
                }),
                ..asked.clone()
            };
            assert!(bad.validate().is_err(), "{ends:?}");
        }
    }
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn a_kept_seeded_resume_is_the_uninterrupted_chain_and_another_seeded_schedule_raises() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let problem = search_support::problem(&context);
        let (start, angles) = kept_start(&problem);
        // A constant seeded temperature makes the chain independent of the number of steps its
        // first leg was asked for (the same device as the main-curve resume above).
        let flat = |schedule, steps| SearchOptions {
            transfer_steps: Some(steps),
            seeded: Some(Annealing {
                temperatures: [0.003; 2],
                schedule,
            }),
            ..options(Schedule::Geometric, 12)
        };
        let full = problem
            .search(&flat(Schedule::Logarithmic, 6), &start, &angles)
            .unwrap();
        let first = problem
            .search(&flat(Schedule::Logarithmic, 3), &start, &angles)
            .unwrap();
        assert!(first.checkpoint.seeded_kept);
        assert_eq!(first.checkpoint.schedule, Schedule::Logarithmic);
        let stored = first.checkpoint.to_json();
        assert_eq!(stored["schedule"], "logarithmic");
        let restored = SearchCheckpoint::from_json(&stored, problem.pool.len(), 2).unwrap();
        let resumed = problem
            .resume_search(&flat(Schedule::Logarithmic, 6), &restored, None, None)
            .unwrap();
        // Bit for bit: every row of the second half, and the outcome.
        assert_eq!(resumed.steps, full.steps[3..]);
        assert_eq!(resumed.final_indices, full.final_indices);
        assert_eq!(resumed.acceptance, full.acceptance);
        assert_eq!(resumed.best_energy.to_bits(), full.best_energy.to_bits());
        assert_eq!(resumed.final_energy.to_bits(), full.final_energy.to_bits());
        // The schedule the resume compares is the active one: the seeded curve of a kept
        // chain, so another main schedule is accepted and another seeded one is refused.
        let other_main = SearchOptions {
            schedule: Schedule::Logarithmic,
            ..flat(Schedule::Logarithmic, 6)
        };
        assert!(problem
            .resume_search(&other_main, &restored, None, None)
            .is_ok());
        let error = problem
            .resume_search(&flat(Schedule::Geometric, 6), &restored, None, None)
            .map(|_| ())
            .unwrap_err();
        assert!(error.to_string().contains("active schedule"), "{error}");
    }
    assert_eq!(context.memory_used(), 0);
}
