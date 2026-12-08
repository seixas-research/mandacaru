//! The pairwise ranker of VALSQA's learned proposals (`quantum::search::learning::ranker`): the
//! standardization, the pair count and the weights. The weights are checked to be the minimizer
//! to round-off independently: the gradient of the objective vanishes at them.
use mandacaru_quantum::{
    search::learning::ranker::Ranker,
    search::learning::ranker::Sample,
    search::learning::ranker::{floored_spread, DESCRIPTORS, MAXIMUM_STANDARDIZED},
};

/// Deterministic pseudo-random numbers in [-1, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
}

type State = (Vec<[f64; DESCRIPTORS]>, Vec<f64>);

/// Six states of eight candidates: random descriptors with a constant fifth column, and a target
/// that follows a hidden linear score with noise, with one tied pair per state.
fn states() -> Vec<State> {
    let mut rng = Lcg(2024);
    let hidden = [0.8, -0.5, 0.3, 0.9, 0., -0.2, 0.4, 0.1];
    (0..6)
        .map(|_| {
            let rows: Vec<[f64; DESCRIPTORS]> = (0..8)
                .map(|_| {
                    std::array::from_fn(|c| {
                        if c == 4 {
                            1.
                        } else {
                            rng.next() * (1. + c as f64)
                        }
                    })
                })
                .collect();
            let mut targets: Vec<f64> = rows
                .iter()
                .map(|r| {
                    -r.iter()
                        .zip(hidden.iter().cycle())
                        .map(|(x, w)| x * w)
                        .sum::<f64>()
                        + 0.2 * rng.next()
                })
                .collect();
            targets[1] = targets[0];
            (rows, targets)
        })
        .collect()
}

#[test]
fn the_ranker_is_the_minimizer_of_its_pairwise_objective() {
    let states = states();
    let samples: Vec<Sample> = states
        .iter()
        .map(|(d, t)| Sample {
            descriptors: d,
            targets: t,
        })
        .collect();
    let l2 = 1e-2;
    let ranker = Ranker::fit(&samples, l2).unwrap().unwrap();
    // Every pair of different targets inside a state counts once.
    let pairs: usize = states
        .iter()
        .map(|(_, t)| {
            (0..t.len())
                .flat_map(|a| (a + 1..t.len()).map(move |b| (a, b)))
                .filter(|&(a, b)| t[a] != t[b])
                .count()
        })
        .sum();
    assert_eq!(ranker.pairs, pairs);
    // The standardization is the mean over all candidates.
    let count = states.iter().map(|(rows, _)| rows.len()).sum::<usize>() as f64;
    for c in 0..DESCRIPTORS {
        let mean = states
            .iter()
            .flat_map(|(rows, _)| rows.iter().map(move |r| r[c]))
            .sum::<f64>()
            / count;
        assert!((ranker.mean[c] - mean).abs() <= 1e-12, "mean of column {c}");
    }
    // The constant column carries no weight.
    assert_eq!(ranker.weights[4], 0.);
    // The objective's gradient at the weights vanishes: they are the minimizer.
    let standard = |row: &[f64; DESCRIPTORS]| -> Vec<f64> {
        (0..DESCRIPTORS)
            .map(|c| (row[c] - ranker.mean[c]) / ranker.std[c])
            .collect()
    };
    let ridge = 2. * l2 * ranker.pairs as f64;
    let mut gradient: Vec<f64> = ranker.weights.iter().map(|w| ridge * w).collect();
    for (rows, targets) in &states {
        for a in 0..targets.len() {
            for b in a + 1..targets.len() {
                if targets[a] == targets[b] {
                    continue;
                }
                let (i, j) = if targets[a] < targets[b] {
                    (a, b)
                } else {
                    (b, a)
                };
                let d: Vec<f64> = standard(&rows[i])
                    .iter()
                    .zip(standard(&rows[j]))
                    .map(|(x, y)| x - y)
                    .collect();
                let margin: f64 = d.iter().zip(&ranker.weights).map(|(x, w)| x * w).sum();
                for c in 0..DESCRIPTORS {
                    gradient[c] -= d[c] / (1. + margin.exp());
                }
            }
        }
    }
    let norm = gradient.iter().fold(0f64, |m, g| m.max(g.abs()));
    println!("gradient at the Rust weights {norm:.1e}");
    assert!(norm <= 1e-9, "{norm:e}");
    // A higher score is a larger predicted decrease: on the data the score was learned from, the
    // best candidate of a state ranks above the worst.
    for (rows, targets) in &states {
        let best = (0..targets.len())
            .min_by(|&a, &b| targets[a].total_cmp(&targets[b]))
            .unwrap();
        let worst = (0..targets.len())
            .max_by(|&a, &b| targets[a].total_cmp(&targets[b]))
            .unwrap();
        assert!(ranker.score(&rows[best]) > ranker.score(&rows[worst]));
    }
}

#[test]
fn a_ranker_needs_a_pair() {
    let rows = [[0.; DESCRIPTORS]; 2];
    let tied = [Sample {
        descriptors: &rows,
        targets: &[1., 1.],
    }];
    assert!(Ranker::fit(&tied, 1e-2).unwrap().is_none());
    assert!(Ranker::fit(&[], 1e-2).unwrap().is_none());
    assert!(Ranker::fit(&tied, 0.).is_err());
}

#[test]
fn the_spread_floor_leaves_a_flat_feature_unscaled_and_the_clip_bounds_a_score() {
    // The floor is relative to the feature's scale `max(1, |mean|)`.
    assert_eq!(floored_spread(1e-9, 1.), 1.);
    assert_eq!(floored_spread(0.1, 1.), 0.1);
    assert_eq!(floored_spread(5e-3, 10.), 1.);
    assert_eq!(floored_spread(2e-2, 10.), 2e-2);
    // Column 0 varies by 1e-9 (below the floor), column 1 by 0.1 (a real feature), column 2 is
    // random and carries the rest of the target; the others are constant.
    let mut rng = Lcg(77);
    let states: Vec<State> = (0..4)
        .map(|_| {
            let rows: Vec<[f64; DESCRIPTORS]> = (0..8)
                .map(|k| {
                    let sign = if k % 2 == 0 { 1. } else { -1. };
                    let mut row = [0.; DESCRIPTORS];
                    row[0] = 1. + 1e-9 * sign;
                    row[1] = 0.5 + 0.1 * sign;
                    row[2] = rng.next();
                    row
                })
                .collect();
            let targets = rows
                .iter()
                .map(|r| -(r[1] + r[2]) + 0.1 * rng.next())
                .collect();
            (rows, targets)
        })
        .collect();
    let samples: Vec<Sample> = states
        .iter()
        .map(|(d, t)| Sample {
            descriptors: d,
            targets: t,
        })
        .collect();
    let ranker = Ranker::fit(&samples, 1e-2).unwrap().unwrap();
    assert_eq!(
        ranker.std[0], 1.,
        "a 1e-9 spread is below the floor: unscaled"
    );
    assert!(
        (ranker.std[1] - 0.1).abs() <= 1e-12,
        "a 0.1 spread is standardized: {}",
        ranker.std[1]
    );
    assert!(
        ranker.weights[1].abs() > 0.1,
        "the real feature carries weight"
    );
    // An out-of-sample value of the flat feature enters unscaled, not amplified by 1e9.
    let center = ranker.mean;
    let score_at = |column: usize, value: f64| {
        let mut row = center;
        row[column] = value;
        ranker.score(&row)
    };
    let base = ranker.score(&center);
    assert_eq!(base, 0.);
    let flat = score_at(0, center[0] + 0.5) - base;
    assert!((flat - ranker.weights[0] * 0.5).abs() <= 1e-12, "{flat}");
    // The standardized value is clipped at apply time: 5 sigma passes, 1e6 sigma is 10.
    let five = score_at(1, center[1] + 0.5) - base;
    assert!((five - ranker.weights[1] * 5.).abs() <= 1e-12, "{five}");
    for sign in [1., -1.] {
        let far = score_at(1, center[1] + sign * 1e5) - base;
        assert!(
            (far - sign * ranker.weights[1] * MAXIMUM_STANDARDIZED).abs() <= 1e-12,
            "{far}"
        );
    }
}
