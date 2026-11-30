//! The positional kernel of the architecture search (`search::kernel`): the weights of a position
//! in a sequence, the exact proposal probability of an edit and the frequencies of its draws.
use mandacaru_math::{random::Rng, Context};
use mandacaru_quantum::search::{
    kernel,
    kernel::{Kernel, Move},
};

const TEMPERATURES: [f64; 3] = [0.25, 0.5, 1.];

#[test]
fn position_weights_are_positive_normalized_and_rise_to_the_end() {
    for tau in TEMPERATURES {
        for length in 1..=8usize {
            let weights = kernel::position_weights(length, tau).unwrap();
            assert_eq!(weights.len(), length);
            assert!(weights.iter().all(|w| *w > 0.));
            assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
            // The first operator is the most important and the last the least, so the weight of
            // being edited rises strictly along the sequence.
            assert!(
                weights.windows(2).all(|w| w[0] < w[1]),
                "{length}: {weights:?}"
            );
            // The last-to-first ratio is exp((1 - 1/L) / tau).
            let ratio = weights[length - 1] / weights[0];
            let expected = ((1. - 1. / length as f64) / tau).exp();
            assert!(
                (ratio / expected - 1.).abs() < 1e-12,
                "L={length} tau={tau}: {ratio} vs {expected}"
            );
        }
    }
    // The importance of position i is (L - i + 1) / L, so the weight ratio of neighbors is
    // exp(1 / (L tau)): the formula, position by position.
    let (length, tau) = (5usize, 0.5);
    let weights = kernel::position_weights(length, tau).unwrap();
    for i in 1..length {
        let neighbors = weights[i] / weights[i - 1];
        assert!((neighbors - (1. / (length as f64 * tau)).exp()).abs() < 1e-12);
    }
    assert!(kernel::position_weights(0, 0.5).unwrap().is_empty());
}

#[test]
fn position_weights_refuse_a_temperature_that_loses_support() {
    for tau in [0., -0.5, f64::NAN, f64::INFINITY] {
        assert!(kernel::position_weights(3, tau).is_err(), "{tau}");
    }
    // exp(-0.5 / 1e-4) underflows: the first position would have no probability, so its reverse
    // move would have none either.
    assert!(kernel::position_weights(2, 1e-4).is_err());
}

#[test]
fn an_insertion_slot_weighs_as_that_position_of_the_longer_sequence() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    let kernel = Kernel::new(3, 9, [1.; 3]).unwrap();
    let probabilities = [0.2, 0.3, 0.5];
    for tau in TEMPERATURES {
        for length in 0..=8usize {
            let source: Vec<usize> = (0..length).map(|i| i % 3).collect();
            let slots = kernel::position_weights(length + 1, tau).unwrap();
            let removal = kernel::position_weights(length, tau).unwrap();
            // a_s(L) = r_s(L + 1) from the plan's closed form, with the importance
            // I_i(L') = (L' - i + 1) / L' of the longer sequence L' = L + 1, written independently
            // of `position_weights`.
            let longer = (length + 1) as f64;
            let raw: Vec<f64> = (1..=length + 1)
                .map(|s| (-(longer - s as f64 + 1.) / longer / tau).exp())
                .collect();
            let total: f64 = raw.iter().sum();
            for (slot, weight) in slots.iter().enumerate() {
                assert!(
                    (weight - raw[slot] / total).abs() < 1e-14,
                    "L={length} tau={tau} slot {slot}: {weight} vs {}",
                    raw[slot] / total
                );
            }
            let actions = kernel
                .actions(&context, &source, &probabilities, &slots, &removal)
                .unwrap();
            let inserted: f64 = actions
                .items
                .iter()
                .filter(|(a, _)| a.kind == Move::Insert)
                .map(|(_, p)| p)
                .sum();
            for (slot, weight) in slots.iter().enumerate() {
                let at_slot: f64 = actions
                    .items
                    .iter()
                    .filter(|(a, _)| a.kind == Move::Insert && a.position == slot)
                    .map(|(_, p)| p)
                    .sum();
                assert!((at_slot / inserted - weight).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn a_position_keeps_its_removal_share_and_a_replace_never_repeats_the_operator() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    let kernel = Kernel::new(3, 4, [1.; 3]).unwrap();
    let source = [0, 1, 2];
    let probabilities = [0.2, 0.3, 0.5];
    let slots = kernel::position_weights(source.len() + 1, 0.5).unwrap();
    let removal = kernel::position_weights(source.len(), 0.5).unwrap();
    let actions = kernel
        .actions(&context, &source, &probabilities, &slots, &removal)
        .unwrap();
    let mass = |kind: Move, position: usize| -> f64 {
        actions
            .items
            .iter()
            .filter(|(a, _)| a.kind == kind && a.position == position)
            .map(|(_, q)| q)
            .sum()
    };
    for kind in [Move::Delete, Move::Replace] {
        assert!(
            mass(kind, 0) < mass(kind, 1) && mass(kind, 1) < mass(kind, 2),
            "{kind:?}"
        );
        // Each position's share of the move is its removal weight.
        let total: f64 = (0..3).map(|i| mass(kind, i)).sum();
        for (i, weight) in removal.iter().enumerate() {
            assert!((mass(kind, i) / total - weight).abs() < 1e-14);
        }
    }
    // There is no swap move, and a replacement changes the operator.
    assert!(actions
        .items
        .iter()
        .all(|(a, _)| a.kind != Move::Replace || a.operator != source[a.position]));
}

#[test]
fn the_exact_proposal_probability_is_bit_equal_to_the_matched_one() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    // Three operators in sequences of up to six: duplicates are the rule, so the masses of the
    // several edits that reach one target are summed.
    let kernel = Kernel::new(3, 6, [1., 0.7, 1.3]).unwrap();
    let mut random = Rng(20_251_129);
    let (mut duplicated, mut checked) = (0usize, 0usize);
    for _ in 0..400 {
        let length = random.index(6);
        let source: Vec<usize> = (0..length).map(|_| random.index(3)).collect();
        let gradients: Vec<f64> = (0..3).map(|_| random.uniform()).collect();
        let probabilities = kernel::softmax(&gradients, 0.3).unwrap();
        let tau = TEMPERATURES[random.index(3)];
        let slots = kernel::position_weights(length + 1, tau).unwrap();
        let removal = kernel::position_weights(length, tau).unwrap();
        for _ in 0..4 {
            let action = kernel
                .draw(
                    &context,
                    &source,
                    &probabilities,
                    &slots,
                    &removal,
                    &mut random,
                )
                .unwrap();
            let target = action.apply(&source);
            let exact = kernel
                .log_q(&context, &target, &source, &probabilities, &slots, &removal)
                .unwrap();
            // Each kind reads only its own weights.
            let (probs, ins, rem) = match target.len().cmp(&source.len()) {
                std::cmp::Ordering::Greater => (Some(&probabilities[..]), Some(&slots[..]), None),
                std::cmp::Ordering::Less => (None, None, Some(&removal[..])),
                std::cmp::Ordering::Equal => (Some(&probabilities[..]), None, Some(&removal[..])),
            };
            let matched = kernel
                .log_q_matched(&target, &source, probs, ins, rem)
                .unwrap();
            assert_eq!(
                exact.to_bits(),
                matched.to_bits(),
                "{source:?} -> {target:?}"
            );
            // The drawn edit is one of the edits that reach the target, so its mass is part of
            // the probability of the target.
            let actions = kernel
                .actions(&context, &source, &probabilities, &slots, &removal)
                .unwrap();
            let reaching = actions
                .items
                .iter()
                .filter(|(a, _)| a.apply(&source) == target)
                .count();
            duplicated += usize::from(reaching > 1);
            checked += 1;
        }
        // A sequence that no single edit reaches has probability zero in both forms.
        let far: Vec<usize> = source.iter().map(|_| 0).chain([1, 1, 1]).collect();
        if far.len() <= 6 && far.len() > source.len() + 1 {
            let exact = kernel
                .log_q(&context, &far, &source, &probabilities, &slots, &removal)
                .unwrap();
            let matched = kernel
                .log_q_matched(&far, &source, Some(&probabilities), Some(&slots), None)
                .unwrap();
            assert_eq!(exact, f64::NEG_INFINITY);
            assert_eq!(matched, f64::NEG_INFINITY);
        }
    }
    assert_eq!(checked, 1600);
    assert!(
        duplicated > 100,
        "only {duplicated} drawn edits had duplicates"
    );
}

#[test]
fn deletion_and_insertion_draws_rise_with_the_position() {
    let context = Context::new(Some(1), 16 << 20).unwrap();
    let kernel = Kernel::new(3, 8, [1.; 3]).unwrap();
    let source = [0, 1, 2, 0, 1, 2];
    let (tau, draws) = (0.5, 20_000usize);
    let probabilities = [1. / 3.; 3];
    let slots = kernel::position_weights(source.len() + 1, tau).unwrap();
    let removal = kernel::position_weights(source.len(), tau).unwrap();
    let mut random = Rng(0x5eed_cafe);
    let mut counts = [[0usize; 7]; 3];
    for _ in 0..draws {
        let action = kernel
            .draw(
                &context,
                &source,
                &probabilities,
                &slots,
                &removal,
                &mut random,
            )
            .unwrap();
        let kind = match action.kind {
            Move::Insert => 0,
            Move::Delete => 1,
            Move::Replace => 2,
        };
        counts[kind][action.position] += 1;
    }
    let moves = [slots.as_slice(), removal.as_slice(), removal.as_slice()];
    for (kind, name) in ["insert", "delete", "replace"].iter().enumerate() {
        let used = &counts[kind][..moves[kind].len()];
        assert!(
            used.windows(2).all(|c| c[0] < c[1]),
            "{name} counts do not rise with the position: {used:?}"
        );
        // Each count is binomial around its exact mass (every move has weight 1/3).
        for (position, &count) in used.iter().enumerate() {
            let p = moves[kind][position] / 3.;
            let mean = draws as f64 * p;
            let sigma = (draws as f64 * p * (1. - p)).sqrt();
            assert!(
                (count as f64 - mean).abs() < 5. * sigma,
                "{name} position {position}: {count} against {mean:.0} +- {sigma:.0}"
            );
        }
    }
    assert_eq!(counts[1][6], 0);
}
