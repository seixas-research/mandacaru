//! The check that an operator keeps the kets of a basis inside it, on bases of explicit kets
//! large enough to span several chunks of the scan: the verdict (and the refusal's text) is the
//! one of the plain definition at 1, 2 and 4 threads, whichever way the basis tests membership
//! (its lookup table, a bitset of the register, a binary search).
use mandacaru_algebra::{excitation_pool, Basis, Encoding, Operator};
use mandacaru_math::{Context, Result, C64};

/// Register widths that reach each membership test with `PAIRS` pairs of kets: 14 qubits
/// (a lookup table: the register is within 32 times the kets), 17 (no table, a register
/// small enough for a bitset) and 24 (neither: a binary search).
const REGISTERS: [usize; 3] = [14, 17, 24];
const PAIRS: usize = 1500;
const THREADS: [usize; 3] = [1, 2, 4];

/// The kets `{2 a s, 2 a s + 1}` for `a = 1..=PAIRS` (closed under the flip of qubit `n - 1`,
/// the lowest bit) and the `extra` ones, sorted; the reference is the first.
fn basis(ctx: &Context, n: usize, extra: &[u64]) -> Basis {
    let stride = (1u64 << (n - 1)) / (PAIRS as u64 + 1);
    let mut kets: Vec<u64> = (1..=PAIRS as u64)
        .flat_map(|a| [2 * a * stride, 2 * a * stride + 1])
        .chain(extra.iter().copied())
        .collect();
    kets.sort_unstable();
    kets.dedup();
    let reference = kets[0];
    Basis::from_kets(ctx, n, ctx.copy_slice(&kets).unwrap(), reference).unwrap()
}

/// A Pauli string on `n` qubits from the letters of its last qubits (`tail`, qubit `n - 1`
/// last) and identities before them.
fn label(n: usize, tail: &str) -> String {
    format!("{}{tail}", "I".repeat(n - tail.len()))
}

fn operator(ctx: &Context, n: usize, terms: &[(&str, f64)]) -> Operator {
    let terms: Vec<_> = terms
        .iter()
        .map(|&(tail, c)| (label(n, tail), C64::new(c, 0.)))
        .collect();
    Operator::new(ctx, n, &terms).unwrap()
}

/// The definition: every ket, every flip, the summed amplitude of its terms where the partner
/// is outside.
fn plain(basis: &Basis, op: &Operator) -> bool {
    let mut flips = std::collections::BTreeMap::<u64, Vec<_>>::new();
    for term in &op.terms {
        flips.entry(term.x).or_default().push(term);
    }
    basis.indices.as_slice().iter().all(|&ket| {
        flips.iter().all(|(&flip, terms)| {
            let amplitude: C64 = terms.iter().map(|term| term.amplitude(ket)).sum();
            basis.index(ket ^ flip).is_some() || amplitude.norm() <= 1e-11
        })
    })
}

/// The verdict as text: `None` when the operator is preserved, the refusal otherwise.
fn verdict(result: Result<()>) -> Option<String> {
    result.err().map(|error| error.to_string())
}

/// Runs `case` on the three registers at every thread count: the verdict must be the plain
/// definition's and the same everywhere. Returns the verdict of the first run.
fn everywhere(
    extra: impl Fn(usize) -> Vec<u64>,
    ops: impl Fn(&Context, usize) -> Vec<Operator>,
) -> Vec<Option<String>> {
    let mut first = None;
    for n in REGISTERS {
        for threads in THREADS {
            let ctx = Context::new(Some(threads), 256 << 20).unwrap();
            let basis = basis(&ctx, n, &extra(n));
            let jobs = ctx.workers_total();
            let verdicts: Vec<_> = ops(&ctx, n)
                .iter()
                .map(|op| {
                    let verdict = verdict(basis.check_invariant(op));
                    assert_eq!(verdict.is_none(), plain(&basis, op), "{n} qubits");
                    verdict
                })
                .collect();
            if threads > 1 {
                assert!(
                    ctx.workers_total() > jobs,
                    "the chunks of the scan ran on lanes at {threads} threads"
                );
            }
            match &first {
                None => first = Some(verdicts),
                Some(first) => assert_eq!(&verdicts, first, "{n} qubits, {threads} threads"),
            }
        }
    }
    first.unwrap()
}

const REFUSAL: &str = "operator does not preserve the requested particle sector";

#[test]
fn an_operator_that_keeps_the_kets_inside_passes_and_one_that_leaves_is_refused() {
    let verdicts = everywhere(
        |_| vec![],
        |ctx, n| {
            vec![
                // The flip of the lowest qubit keeps every pair inside.
                operator(ctx, n, &[("X", 1.)]),
                operator(ctx, n, &[("X", 0.5), ("ZX", -0.25)]),
                // Terms that do not flip a ket move none.
                operator(ctx, n, &[("Z", 1.), ("ZZ", 0.5)]),
                // The flip of the top qubit takes kets out of the basis.
                operator(ctx, n, &[(&format!("X{}", "I".repeat(n - 1)), 1.)]),
                // Two qubits: half of the pairs leave.
                operator(ctx, n, &[("XX", 1.)]),
            ]
        },
    );
    assert_eq!(verdicts[0], None);
    assert_eq!(verdicts[2], None);
    assert_eq!(verdicts[3].as_deref(), Some(REFUSAL));
    assert_eq!(verdicts[4].as_deref(), Some(REFUSAL));
}

#[test]
fn a_leak_on_the_last_or_the_first_ket_alone_is_found() {
    let last = |n: usize| (1u64 << n) - 1;
    let verdicts = everywhere(
        |n| vec![0, last(n)],
        |ctx, n| vec![operator(ctx, n, &[("X", 1.)])],
    );
    assert_eq!(verdicts[0].as_deref(), Some(REFUSAL));
    // Each extra ket alone: its partner is outside the basis.
    for n in REGISTERS {
        let ctx = Context::new(Some(4), 256 << 20).unwrap();
        for extra in [0, last(n)] {
            let basis = basis(&ctx, n, &[extra]);
            let op = operator(&ctx, n, &[("X", 1.)]);
            assert_eq!(
                verdict(basis.check_invariant(&op)).as_deref(),
                Some(REFUSAL)
            );
        }
    }
}

#[test]
fn terms_that_cancel_outside_the_basis_pass_and_the_limit_is_the_summed_amplitude() {
    let last = |n: usize| (1u64 << n) - 1;
    let verdicts = everywhere(
        |n| vec![last(n)],
        |ctx, n| {
            vec![
                // At the all-ones ket the Z of the second term is -1: the two cancel.
                operator(ctx, n, &[("X", 1.), ("ZX", 1.)]),
                // Left over 5e-12 and 8e-12, below the limit; 1.2e-11 and 2e-11, above it.
                operator(ctx, n, &[("X", 1.), ("ZX", 1. - 5e-12)]),
                operator(ctx, n, &[("X", 1.), ("ZX", 1. - 2e-11)]),
                // Not cancelling: refused.
                operator(ctx, n, &[("X", 1.)]),
                operator(ctx, n, &[("X", 1.), ("ZX", -1.)]),
                operator(ctx, n, &[("X", 1.), ("ZX", 1. - 8e-12)]),
                operator(ctx, n, &[("X", 1.), ("ZX", 1. - 1.2e-11)]),
                // An imaginary amplitude (a `Y`) cannot cancel the real one of the `X`.
                operator(ctx, n, &[("X", 1.), ("ZY", 1.)]),
            ]
        },
    );
    assert_eq!(verdicts[0], None);
    assert_eq!(verdicts[1], None);
    assert_eq!(verdicts[2].as_deref(), Some(REFUSAL));
    assert_eq!(verdicts[3].as_deref(), Some(REFUSAL));
    assert_eq!(verdicts[4].as_deref(), Some(REFUSAL));
    assert_eq!(verdicts[5], None);
    assert_eq!(verdicts[6].as_deref(), Some(REFUSAL));
    assert_eq!(verdicts[7].as_deref(), Some(REFUSAL));
}

#[test]
fn a_battery_of_pseudo_random_operators_has_the_verdict_of_the_definition() {
    let verdicts = everywhere(
        |n| vec![0, (1u64 << n) - 1],
        |ctx, n| {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let letters = ["I", "X", "Y", "Z"];
            (0..40)
                .map(|_| {
                    let terms: Vec<(String, f64)> = (0..1 + next() % 4)
                        .map(|_| {
                            let tail: String =
                                (0..2).map(|_| letters[(next() % 4) as usize]).collect();
                            (tail, [1., -1., 0.5][(next() % 3) as usize])
                        })
                        .collect();
                    let terms: Vec<(&str, f64)> =
                        terms.iter().map(|(t, c)| (t.as_str(), *c)).collect();
                    operator(ctx, n, &terms)
                })
                .collect()
        },
    );
    assert!(verdicts.iter().any(Option::is_none) && verdicts.iter().any(Option::is_some));
}

#[test]
fn a_budget_that_cannot_hold_the_bitset_keeps_the_verdict() {
    // 17 qubits: no lookup table, and a bitset of 16 KiB when the budget allows it.
    let n = 17;
    let roomy = Context::new(Some(4), 256 << 20).unwrap();
    let held = basis(&roomy, n, &[]);
    let tight = Context::new(Some(4), roomy.memory_used() + 8192).unwrap();
    let basis = basis(&tight, n, &[]);
    let keeps = operator(&tight, n, &[("X", 1.)]);
    let leaves = operator(&tight, n, &[("XX", 1.)]);
    basis.check_invariant(&keeps).unwrap();
    assert_eq!(
        verdict(basis.check_invariant(&leaves)).as_deref(),
        Some(REFUSAL)
    );
    // The bitset did not fit: the roomy context's peak holds it, the tight one's does not.
    held.check_invariant(&operator(&roomy, n, &[("X", 1.)]))
        .unwrap();
    assert!(roomy.memory_peak() >= roomy.memory_used() + (1 << n) / 8);
    assert!(tight.memory_peak() <= tight.memory_used() + 8192);
}

/// Operators of one flip with `count` distinct `Z` strings on the seven qubits before the
/// last: they keep the pairs of `basis`, and reserve `count * 128` bytes while checked.
fn wide_operator(ctx: &Context, n: usize, count: u32) -> Operator {
    let tails: Vec<String> = (1..=count)
        .map(|m| {
            (0..7)
                .map(|p| if (m >> (6 - p)) & 1 == 1 { 'Z' } else { 'I' })
                .chain(['X'])
                .collect()
        })
        .collect();
    let terms: Vec<(&str, f64)> = tails.iter().map(|t| (t.as_str(), 0.01)).collect();
    operator(ctx, n, &terms)
}

#[test]
fn a_tight_budget_refuses_no_operator_the_per_operator_loop_accepted() {
    // 17 qubits: the bitset is 16 KiB. The limit holds it and 50 terms' reservation: not the
    // 100 terms of the widest operator, which the old loop (no bitset) did hold.
    let n = 17;
    let maker = Context::new(Some(1), 256 << 20).unwrap();
    let probe = Context::new(Some(1), 256 << 20).unwrap();
    let roomy = basis(&probe, n, &[]);
    let tight = Context::new(Some(4), probe.memory_used() + (1 << n) / 8 + 50 * 128).unwrap();
    let narrow = basis(&tight, n, &[]);
    let small = operator(&maker, n, &[("X", 1.)]);
    let wide = wide_operator(&maker, n, 100);
    let leaving = operator(&maker, n, &[("XX", 1.)]);
    let orders: [&[&Operator]; 5] = [
        &[&small, &wide],
        &[&wide, &small],
        &[&small, &wide, &leaving],
        &[&small, &leaving, &wide],
        &[&wide],
    ];
    for ops in orders {
        let expected = verdict(roomy.check_invariants(ops.iter().copied()));
        let got = verdict(narrow.check_invariants(ops.iter().copied()));
        assert_eq!(got, expected, "{} operators", ops.len());
        assert!(
            got.as_deref().is_none_or(|text| text == REFUSAL),
            "no budget refusal: {got:?}"
        );
    }
    for op in [&small, &wide, &leaving] {
        assert_eq!(
            verdict(narrow.check_invariant(op)),
            verdict(roomy.check_invariant(op))
        );
    }
}

#[test]
fn a_check_inside_a_lane_or_a_parallel_block_has_the_verdicts_of_the_caller_outside() {
    for threads in [2, 4] {
        let ctx = Context::new(Some(threads), 256 << 20).unwrap();
        for n in REGISTERS {
            let basis = basis(&ctx, n, &[(1u64 << n) - 1]);
            let verdicts = |ctx: &Context| -> Vec<Option<String>> {
                [
                    operator(ctx, n, &[("X", 1.)]),
                    operator(ctx, n, &[("X", 1.), ("ZX", 1.)]),
                    operator(ctx, n, &[("XX", 1.)]),
                ]
                .iter()
                .map(|op| verdict(basis.check_invariant(op)))
                .collect()
            };
            let outside = verdicts(&ctx);
            assert_eq!(outside[1], None);
            assert_eq!(outside[0].as_deref(), Some(REFUSAL));
            let lanes = ctx.map_independent(6, |_| Ok(verdicts(&ctx))).unwrap();
            assert!(lanes.iter().all(|lane| *lane == outside), "{n} qubits");
            let block = mandacaru_algebra::parallel::inside(|| verdicts(&ctx));
            assert_eq!(block, outside, "{n} qubits");
        }
    }
}

/// A particle sector of every mapping, 18 modes with (3, 3) electrons: 7,056 kets (seven
/// chunks) and, for the mappings that keep the 18 qubits, no lookup table, so the bitset.
#[test]
fn a_particle_sector_keeps_hopping_and_the_pool_and_refuses_what_changes_the_counts() {
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev", "parity_reduced"] {
        let encoding = Encoding::new(mapping, 18, [3, 3]).unwrap();
        let mut first = None;
        for threads in THREADS {
            let ctx = Context::new(Some(threads), 256 << 20).unwrap();
            let basis = Basis::new(&ctx, &encoding, true).unwrap();
            assert_eq!(basis.len(), 7056);
            let hopping = |a: usize, i: usize| -> Option<Operator> {
                let up = encoding.monomial(&ctx, &[(a, true), (i, false)]).ok()?;
                up.add(&ctx, &up.dagger(&ctx).unwrap(), C64::new(1., 0.))
                    .ok()
            };
            let pool = excitation_pool::<f64>(&ctx, &encoding, true).unwrap();
            assert!(pool.len() > 100);
            // Hopping inside one spin (modes 0..9 are alpha, 9..18 beta) keeps the counts.
            let keeping: Vec<_> = [(3, 0), (5, 2), (14, 9)]
                .iter()
                .map(|&(a, i)| hopping(a, i).expect("a hopping inside one spin maps"))
                .collect();
            // A spin flip keeps the electron count and not the sector's; a creation pair changes
            // it. A tapered parity may refuse to map them (`parity_reduced`).
            let leaving: Vec<_> = [
                hopping(0, 9),
                encoding.monomial(&ctx, &[(0, true), (1, true)]).ok(),
            ]
            .into_iter()
            .flatten()
            .collect();
            assert!(
                leaving.len() == 2 || mapping == "parity_reduced",
                "{mapping}"
            );
            let verdicts: Vec<_> = keeping
                .iter()
                .chain(&leaving)
                .map(|op| {
                    let verdict = verdict(basis.check_invariant(op));
                    assert_eq!(verdict.is_none(), plain(&basis, op), "{mapping}");
                    verdict
                })
                .collect();
            assert!(verdicts[..3].iter().all(Option::is_none), "{mapping}");
            assert!(
                verdicts[3..].iter().all(|v| v.as_deref() == Some(REFUSAL)),
                "{mapping}"
            );
            for generator in &pool {
                assert_eq!(
                    verdict(basis.check_invariant(&generator.operator)),
                    None,
                    "{mapping}: {}",
                    generator.label
                );
            }
            basis
                .check_invariants(pool.iter().map(|g| &g.operator))
                .unwrap();
            match &first {
                None => first = Some(verdicts),
                Some(first) => assert_eq!(&verdicts, first, "{mapping}, {threads} threads"),
            }
        }
    }
}

#[test]
fn a_batch_returns_the_first_refusal_and_a_mismatched_register_is_refused() {
    let ctx = Context::new(Some(4), 256 << 20).unwrap();
    let n = 17;
    let basis = basis(&ctx, n, &[]);
    let keeps = operator(&ctx, n, &[("X", 1.)]);
    let leaves = operator(&ctx, n, &[("XX", 1.)]);
    basis.check_invariants([&keeps, &keeps]).unwrap();
    for ops in [[&keeps, &leaves], [&leaves, &keeps]] {
        let verdict = verdict(basis.check_invariants(ops));
        assert_eq!(verdict.as_deref(), Some(REFUSAL));
    }
    let other = operator(&ctx, n - 1, &[("X", 1.)]);
    let error = basis.check_invariant(&other).unwrap_err().to_string();
    assert!(error.contains("mismatch"), "{error}");
    // The register as a whole holds every operator.
    let register = Basis::register(&ctx, 6).unwrap();
    register
        .check_invariant(&operator(&ctx, 6, &[("XX", 1.)]))
        .unwrap();
    // Nothing the check built outlives it.
    let used = ctx.memory_used();
    basis.check_invariants([&keeps, &leaves]).unwrap_err();
    assert_eq!(ctx.memory_used(), used);
}
