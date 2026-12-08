//! How an operator is merged and what it holds. A sum of Pauli terms keeps in the context only its
//! merged terms (32 bytes each), whatever the merge needed while it ran; a builder that takes the
//! terms one at a time gives the bits of the list it replaces and refuses what the list refuses.
//! (The commutator test of a particle number is in `operator_algebra`.)
use mandacaru_algebra::{Operator, OperatorBuilder, Term};
use mandacaru_math::{Context, Result, C64};

fn context() -> Context {
    Context::new(Some(1), 256 << 20).unwrap()
}

/// A deterministic stream in `[-1, 1)`.
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 52) as f64) - 1.
    }
    fn mask(&mut self, n: usize) -> u64 {
        ((self.next() + 1.) * 0.5 * (1u64 << n) as f64) as u64 % (1u64 << n)
    }
}

/// `count` terms on `n` qubits drawn from few enough strings that many repeat, and a pair of terms
/// that cancels (`+c` then `-c` on one string).
fn repeating_terms(n: usize, count: usize, seed: u64) -> Vec<Term> {
    let mut stream = Stream(seed);
    let mut terms: Vec<Term> = (0..count)
        .map(|_| Term {
            x: stream.mask(n) & 0b111,
            z: stream.mask(n) & 0b1011,
            coefficient: C64::new(stream.next(), stream.next()),
        })
        .collect();
    let c = C64::new(0.75, -0.25);
    terms.push(Term {
        x: 0b100000,
        z: 0b1,
        coefficient: c,
    });
    terms.push(Term {
        x: 0b100000,
        z: 0b1,
        coefficient: -c,
    });
    terms
}

/// Adds `term` to the shard its string belongs to, as a caller feeding the shards in order does.
fn add(builder: &mut OperatorBuilder, term: Term) -> Result<()> {
    builder.shards_mut()[OperatorBuilder::shard_of(&term)].add(term)
}

fn bits(operator: &Operator) -> Vec<(u64, u64, u64, u64)> {
    operator
        .terms
        .iter()
        .map(|t| {
            (
                t.x,
                t.z,
                t.coefficient.re.to_bits(),
                t.coefficient.im.to_bits(),
            )
        })
        .collect()
}

#[test]
fn a_merged_operator_holds_only_its_terms_and_a_builder_gives_the_bits_of_the_list() {
    let n = 8;
    let terms = repeating_terms(n, 200_000, 7);
    let by_list_ctx = context();
    let by_list = Operator::from_terms(&by_list_ctx, n, terms.clone()).unwrap();
    // Merging took 128 bytes per input term; the operator keeps 32 per merged term.
    assert!(by_list.terms.len() < terms.len() / 1000);
    assert!(by_list_ctx.memory_peak() <= 128 * terms.len());
    assert_eq!(by_list_ctx.memory_used(), 32 * by_list.terms.len());
    // The pair that cancels is gone.
    assert!(!by_list.terms.iter().any(|t| t.x == 0b100000 && t.z == 0b1));

    let by_builder_ctx = context();
    let mut builder = OperatorBuilder::new(&by_builder_ctx, n).unwrap();
    for t in &terms {
        add(&mut builder, *t).unwrap();
    }
    let by_builder = builder.finish().unwrap();
    assert_eq!(bits(&by_builder), bits(&by_list));
    assert_eq!(
        by_builder.rotation_frequency.map(f64::to_bits),
        by_list.rotation_frequency.map(f64::to_bits)
    );
    assert_eq!(by_builder_ctx.memory_used(), 32 * by_builder.terms.len());
    // The builder reserved the merge's 128 bytes for each distinct string (the first step of a
    // shard is 8 strings, the next ones a quarter of what the shard holds) and nothing for the
    // repeats: 64 distinct strings out of 200,002 terms.
    let distinct = by_list.terms.len() + 1;
    assert!(
        by_builder_ctx.memory_peak()
            <= 128 * (distinct + distinct / 4 + 8 * OperatorBuilder::SHARDS),
        "peak {} B for {distinct} strings",
        by_builder_ctx.memory_peak()
    );
    assert!(by_builder_ctx.memory_peak() * 40 < by_list_ctx.memory_peak());
}

/// The shards are independent sums: the terms of each, in the order they arrive, fed to its shard
/// from any thread, give the bits of the list (a string is in one shard alone, so its sum has the
/// order of the list), and the shards held in different threads do not change them.
#[test]
fn shards_fed_in_parallel_give_the_bits_of_the_list() {
    let n = 12;
    let terms = repeating_terms(n, 60_000, 21);
    let by_list = Operator::from_terms(&context(), n, terms.clone()).unwrap();
    let mut by_shard: Vec<Vec<Term>> = vec![Vec::new(); OperatorBuilder::SHARDS];
    for t in &terms {
        by_shard[OperatorBuilder::shard_of(t)].push(*t);
    }
    assert!(by_shard.iter().filter(|s| !s.is_empty()).count() > 1);
    let ctx = Context::new(Some(4), 256 << 20).unwrap();
    let mut builder = OperatorBuilder::new(&ctx, n).unwrap();
    let mut lanes: Vec<_> = builder.shards_mut().iter_mut().zip(&by_shard).collect();
    ctx.run_lanes(
        mandacaru_math::Level::Threads,
        &mut lanes,
        |_, (shard, own)| {
            for t in own.iter() {
                shard.add(*t)?;
            }
            Ok(())
        },
    )
    .unwrap();
    drop(lanes);
    // The sixteen shards ran as workers of the pool (whether two overlapped depends on the load).
    assert!(ctx.workers_total() >= OperatorBuilder::SHARDS);
    let by_builder = builder.finish().unwrap();
    assert_eq!(bits(&by_builder), bits(&by_list));
    assert_eq!(
        by_builder.rotation_frequency.map(f64::to_bits),
        by_list.rotation_frequency.map(f64::to_bits)
    );
    assert_eq!(ctx.memory_used(), 32 * by_builder.terms.len());
}

#[test]
fn a_builder_refuses_what_a_list_refuses() {
    let ctx = context();
    let mut builder = OperatorBuilder::new(&ctx, 4).unwrap();
    let term = |x, z, re| Term {
        x,
        z,
        coefficient: C64::new(re, 0.),
    };
    assert!(add(&mut builder, term(0, 1, f64::NAN)).is_err());
    assert!(add(&mut builder, term(1 << 4, 0, 1.)).is_err());
    assert!(add(&mut builder, term(0, 1, f64::MAX)).is_ok());
    assert!(add(&mut builder, term(0, 1, f64::MAX)).is_err());
    assert!(OperatorBuilder::<f64>::new(&ctx, 63).is_err());
}

/// A shard sums the strings of its own place alone: a term handed to another shard is refused
/// before it is stored, and each shard knows its place.
#[test]
fn a_shard_refuses_the_string_of_another_shard() {
    let ctx = context();
    let mut builder = OperatorBuilder::new(&ctx, 8).unwrap();
    let term = Term {
        x: 0b1,
        z: 0b10,
        coefficient: C64::new(1., 0.),
    };
    let home = OperatorBuilder::shard_of(&term);
    for (place, shard) in builder.shards_mut().iter_mut().enumerate() {
        assert_eq!(shard.index(), place);
        assert_eq!(shard.add(term).is_ok(), place == home, "shard {place}");
    }
    assert_eq!(builder.finish().unwrap().terms.len(), 1);
}
