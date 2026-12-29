//! The Cholesky vectors of a molecule across ranks: the pivots and the vectors are those of one
//! process, bit for bit, at 1, 2, 3 and 4 simulated ranks, each rank holds only its block of
//! them, a rank that fails releases the others with its error, and a case the split does not run
//! is refused by name.
use crate::molecular_ranks_support::{bits, chain, chain_on, digest, group};
use mandacaru_communications::{InProcess, Ranks, Transport};
use mandacaru_math::{Context, Error};
use mandacaru_molecular::ScfOptions;

/// The pivots, the residual and every vector of the factorization on one process.
fn reference() -> (Vec<usize>, Option<f64>, Vec<Vec<u64>>) {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let eri = chain(&ctx, 4, 2).eri().unwrap();
    let rank = eri.factor_count().unwrap();
    let report = eri.report();
    let vectors = (0..rank).map(|c| bits(eri.factor(c).as_slice())).collect();
    (
        eri.pivots().unwrap().to_vec(),
        report.cholesky.unwrap().1,
        vectors,
    )
}

#[test]
fn the_pivots_and_vectors_are_the_single_process_bits_at_every_rank_count() {
    let (pivots, residual, vectors) = reference();
    assert!(
        vectors.len() > 40,
        "{} vectors: too few to split",
        vectors.len()
    );
    for ranks in 1..=4 {
        let runs = group(ranks)
            .run(|rank| {
                let integrals = chain(rank.context(), 4, 2);
                let shared = integrals.cholesky_on(Ranks::on(rank))?;
                let own: Vec<(usize, Vec<u64>)> = shared
                    .columns()
                    .map(|c| (c, bits(shared.factor(c).unwrap().as_slice())))
                    .collect();
                Ok((
                    shared.pivots().to_vec(),
                    shared.residual(),
                    shared.rank(),
                    shared.columns(),
                    own,
                    rank.traffic(),
                ))
            })
            .unwrap();
        let mut next = 0;
        for (rank, (p, r, total, columns, own, traffic)) in runs.iter().enumerate() {
            assert_eq!(p, &pivots, "{ranks} ranks: pivots of rank {rank}");
            assert_eq!(
                r.map(f64::to_bits),
                residual.map(f64::to_bits),
                "{ranks} ranks: residual of rank {rank}"
            );
            assert_eq!(*total, vectors.len());
            // The blocks follow each other in rank order and cover every vector once.
            assert_eq!(columns.start, next, "{ranks} ranks: block of rank {rank}");
            next = columns.end;
            for (c, vector) in own {
                assert_eq!(
                    vector, &vectors[*c],
                    "{ranks} ranks: vector {c} on rank {rank}"
                );
            }
            println!(
                "{ranks} ranks, rank {rank}: vectors {columns:?}, {} B sent in {} messages",
                traffic.bytes_sent, traffic.messages_sent
            );
        }
        assert_eq!(next, vectors.len(), "{ranks} ranks leave vectors unowned");
        let all: Vec<f64> = vectors
            .iter()
            .flat_map(|v| v.iter().map(|b| f64::from_bits(*b)))
            .collect();
        println!(
            "{ranks} ranks: {} pivots, {} vectors equal to one process, digest {:016x}",
            pivots.len(),
            vectors.len(),
            digest(&all)
        );
    }
}

/// What one rank held after its share was formed: the bytes beyond the molecule's own arrays, the
/// vectors it kept and the high-water mark of its context.
fn held(ranks: usize) -> Vec<(usize, usize, usize)> {
    group(ranks)
        .run(|rank| {
            let integrals = chain(rank.context(), 4, 2);
            let before = rank.context().memory_used();
            let shared = integrals.cholesky_on(Ranks::on(rank))?;
            let after = rank.context().memory_used();
            Ok((
                after - before,
                shared.factor_bytes(),
                rank.context().memory_peak(),
            ))
        })
        .unwrap()
}

#[test]
fn a_rank_holds_only_its_share_of_the_vectors() {
    let whole = held(1)[0];
    let split = held(4);
    println!(
        "one rank: {} B held for the vectors ({} B of them), peak {} B",
        whole.0, whole.1, whole.2
    );
    for (rank, (kept, vectors, peak)) in split.iter().enumerate() {
        println!("4 ranks, rank {rank}: {kept} B held ({vectors} B of vectors), peak {peak} B");
    }
    let vectors: usize = split.iter().map(|s| s.1).sum();
    assert_eq!(vectors, whole.1, "the shares do not add up to the vectors");
    for (rank, (kept, vectors, peak)) in split.iter().enumerate() {
        assert!(
            *vectors * 3 < whole.1 && *kept * 3 < whole.0,
            "rank {rank} holds {kept} B of the {} B one rank holds",
            whole.0
        );
        assert!(
            *peak < whole.2,
            "rank {rank} peaked at {peak} B against {} B on one rank",
            whole.2
        );
    }
}

/// What one rank did when its share of the vectors was asked for on a budget of `budget` bytes:
/// the bytes of the blocks its peers sent it (when it got its share), the high-water mark of its
/// context, and what its context still held beyond the molecule once the call returned.
struct Run {
    outcome: Result<usize, Error>,
    peak: usize,
    leftover: usize,
}

/// Six hydrogen atoms with six empty shells each, on `ranks` ranks of `budget` bytes: the
/// vectors are large enough that what a rank holds when the blocks travel is its high-water
/// mark.
fn run_at(ranks: usize, budget: usize) -> Vec<Run> {
    // Without the device: its staging buffers are a transient of the products that would raise
    // the high-water mark above what a rank is refused at.
    InProcess::new(ranks, budget)
        .unwrap()
        .with_ranks_per_node(1)
        .unwrap()
        .without_device()
        .run(|rank| {
            // The coarse grid keeps the transform's workspace below the blocks.
            let integrals = chain_on(rank.context(), 6, 6, 0.9);
            let before = rank.context().memory_used();
            let outcome = integrals.cholesky_on(Ranks::on(rank)).map(|shared| {
                let n = shared.m() * (shared.m() + 1) / 2;
                let own = Ranks::on(rank).block(0..n).len();
                8 * (n - own) * shared.columns().len()
            });
            Ok(Run {
                outcome,
                peak: rank.context().memory_peak(),
                leftover: rank.context().memory_used() - before,
            })
        })
        .unwrap()
}

#[test]
fn the_blocks_in_flight_are_reserved_before_they_are_sent_and_refused_alike_on_every_rank() {
    let ample = run_at(2, 1 << 30);
    let incoming: Vec<usize> = ample.iter().map(|r| *r.outcome.as_ref().unwrap()).collect();
    let peaks: Vec<usize> = ample.iter().map(|r| r.peak).collect();
    println!("2 ranks: {incoming:?} B of blocks received, peaks {peaks:?} B");

    // The blocks a rank receives are held until they are copied, so a rank holds its rows, the
    // blocks it will receive, the block it builds and the transport's copy of that message: that
    // is its high-water mark. A budget a quarter of a block under it holds the factorization but
    // not the blocks: every rank is refused that room, by name, and none stays waiting. Of two
    // ranks, each receives its own blocks and sends the other's twice over (the message and its
    // copy).
    let smallest = *incoming.iter().min().unwrap();
    // The factors grow into the room there is, so the high-water mark of a smaller budget is
    // itself smaller: the budget is brought down until the blocks no longer fit under it.
    let mut tight = peaks.iter().min().unwrap() - smallest / 4;
    for _ in 0..16 {
        let runs = run_at(2, tight);
        if runs.iter().any(|r| r.outcome.is_err()) {
            break;
        }
        tight = runs.iter().map(|r| r.peak).min().unwrap() - smallest / 4;
    }
    let asked = |rank: usize| incoming[rank] + 2 * incoming[1 - rank];
    // What each rank held when it was refused, plus the room it asked for: the most it may hold.
    let mut reservation = Vec::new();
    for (rank, run) in run_at(2, tight).iter().enumerate() {
        match &run.outcome {
            Err(Error::Budget {
                requested,
                available,
            }) => {
                assert!(
                    *requested == asked(rank) && available < requested,
                    "rank {rank} was refused {requested} B with {available} B left, not the room \
                     for the {} B of blocks",
                    asked(rank)
                );
                println!("rank {rank}: refused {requested} B of blocks, {available} B left");
                reservation.push(tight - available + requested);
            }
            other => panic!("rank {rank} expected a Budget refusal, got {other:?}"),
        }
        assert_eq!(run.leftover, 0, "rank {rank} kept memory after its refusal");
    }

    // On the budget the run itself reached it fits, and nothing after the reservation takes a
    // rank beyond what it held at the reservation plus the room it reserved.
    let fit = *peaks.iter().max().unwrap();
    for (rank, run) in run_at(2, fit).iter().enumerate() {
        assert!(run.outcome.is_ok(), "rank {rank}: {:?}", run.outcome);
        assert!(
            run.peak <= reservation[rank] && run.leftover == 0,
            "rank {rank} peaked at {} B against {} B reserved",
            run.peak,
            reservation[rank]
        );
    }
}

#[test]
fn a_rank_with_no_memory_left_is_refused_and_every_rank_returns_its_refusal() {
    // Rank 1 holds all it has left but a few kilobytes (the agreement between the ranks takes a
    // few bytes) once its molecule is built; rank 0 has room for everything. Rank 1 is refused
    // at its first allocation of the factorization, before any message, and rank 0, which would
    // run on, returns the same refusal by name rather than waiting for it.
    let runs = group(2)
        .run(|rank| {
            let integrals = chain(rank.context(), 3, 1);
            let context = rank.context();
            let _taken = (rank.rank() == 1)
                .then(|| context.reserve(context.free_budget_bytes().saturating_sub(4096)))
                .transpose()?;
            Ok(integrals.cholesky_on(Ranks::on(rank)).map(|_| ()))
        })
        .unwrap();
    let refusals: Vec<(usize, usize)> = runs
        .iter()
        .enumerate()
        .map(|(rank, run)| match run {
            Err(Error::Budget {
                requested,
                available,
            }) => (*requested, *available),
            other => panic!("rank {rank} expected a Budget refusal, got {other:?}"),
        })
        .collect();
    assert_eq!(refusals[0], refusals[1], "the ranks were refused alike");
    assert!(
        refusals[1].1 <= 4096 && refusals[1].1 < refusals[1].0,
        "the refusal is rank 1's: {:?}",
        refusals[1]
    );
}

#[test]
fn a_rank_that_fails_releases_the_others_with_its_error() {
    // Rank 1 fails before its first exchange of the pivot loop; the others wait for it there and
    // are released instead of hanging, and the error reported is rank 1's.
    let result = group(3).run(|rank| {
        let integrals = chain(rank.context(), 3, 1);
        if rank.rank() == 1 {
            return Err(Error::Invalid(
                "rank 1 could not start the factorization".into(),
            ));
        }
        integrals.cholesky_on(Ranks::on(rank)).map(|_| ())
    });
    match result {
        Err(Error::Invalid(message)) => {
            assert!(message.contains("rank 1"), "{message}");
            println!("the failing rank's error reaches the group: {message}");
        }
        other => panic!("expected the failing rank's error, got {other:?}"),
    }
    // A rank that panics mid-run is named and also releases the others.
    let panicked = group(3).run(|rank| {
        let integrals = chain(rank.context(), 3, 1);
        assert_ne!(rank.rank(), 2, "rank 2 stops");
        integrals.cholesky_on(Ranks::on(rank)).map(|_| ())
    });
    match panicked {
        Err(Error::Kernel(message)) => {
            assert!(message.contains("rank 2"), "{message}");
            println!("a panicking rank is named: {message}");
        }
        other => panic!("expected the panicking rank to be named, got {other:?}"),
    }
}

fn expect_unsupported(result: Result<(), Error>, needle: &str) {
    match result {
        Err(Error::Unsupported(message)) => {
            assert!(message.contains(needle), "{message}");
            println!("refused: {message}");
        }
        other => panic!("expected a refusal naming {needle:?}, got {other:?}"),
    }
}

#[test]
fn what_the_split_does_not_run_is_refused_by_name_on_every_rank() {
    // A fixed pivot plan: a geometry continuation or a force.
    expect_unsupported(
        group(2)
            .run(|rank| {
                let integrals = chain(rank.context(), 3, 1);
                let geometry = integrals.geometry.clone();
                let continued = integrals.at_geometry_with_fixed_pivots(geometry)?;
                continued.cholesky_on(Ranks::on(rank)).map(|_| ())
            })
            .map(|_| ()),
        "fixed pivot plan",
    );
    // More ranks than the one packed pair of a one-orbital molecule.
    expect_unsupported(
        group(2)
            .run(|rank| {
                chain(rank.context(), 1, 0)
                    .cholesky_on(Ranks::on(rank))
                    .map(|_| ())
            })
            .map(|_| ()),
        "more ranks than",
    );
}

#[test]
fn vectors_used_on_another_group_than_they_were_formed_on_are_refused() {
    let result = group(2).run(|rank| {
        let integrals = chain(rank.context(), 3, 1);
        let shared = integrals.cholesky_on(Ranks::on(rank))?;
        // Formed as rank r of 2, used as if the only rank.
        integrals
            .mean_field_on(
                &shared,
                Ranks::whole(),
                "rhf",
                [2, 2],
                &ScfOptions::default(),
            )
            .map(|_| ())
    });
    match result {
        Err(Error::Invalid(message)) => {
            assert!(message.contains("of 2"), "{message}");
            println!("{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}
