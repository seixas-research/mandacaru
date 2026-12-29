//! The Hartree-Fock SCF on the Cholesky vectors of a group of ranks gives the single process's
//! energy, orbitals and iteration history bit for bit at 1, 2, 3 and 4 simulated ranks, for a
//! restricted and an unrestricted determinant and for a PAW-LCAO molecule with its augmentation,
//! and the ranks never build the whole factors.
use crate::molecular_ranks_support::{bits, chain, digest, group, numbers, scf};
use crate::paw_forces_support;
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::{Context, Error};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// The state of one process, and of each group size: every rank's must be the one process's.
fn require_equal_at_every_rank_count(
    what: &str,
    method: &str,
    particles: [usize; 2],
    build: impl Fn(&Context) -> MolecularIntegrals + Sync,
) {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let integrals = build(&ctx);
    integrals.eri().unwrap();
    let with_factors = ctx.memory_used();
    let state = integrals.mean_field(method, particles, &scf()).unwrap();
    // What the state of an SCF holds beside the integrals and their factors.
    let kept = ctx.memory_used() - with_factors;
    let reference = numbers(&state);
    for ranks in 1..=4 {
        let runs = group(ranks)
            .run(|rank| {
                let integrals = build(rank.context());
                let shared = integrals.cholesky_on(Ranks::on(rank))?;
                let held = rank.context().memory_used();
                let state =
                    integrals.mean_field_on(&shared, Ranks::on(rank), method, particles, &scf())?;
                // The vectors this rank holds are its block only: the SCF did not build the
                // whole factors beside them (they would stay cached on the integrals).
                let after = rank.context().memory_used();
                Ok((
                    numbers(&state),
                    held,
                    after,
                    shared.factor_bytes(),
                    rank.traffic(),
                ))
            })
            .unwrap();
        for (rank, (state, held, after, own, traffic)) in runs.iter().enumerate() {
            assert_eq!(
                bits(state),
                bits(&reference),
                "{what}: {ranks} ranks, rank {rank}"
            );
            assert_eq!(
                after - held,
                kept,
                "{what}: rank {rank} holds other bytes after the SCF than the state's own: the \
                 whole factors were built beside its {own} B of vectors"
            );
            println!(
                "{what}: {ranks} ranks, rank {rank}: {} B sent in {} messages",
                traffic.bytes_sent, traffic.messages_sent
            );
        }
        println!(
            "{what}: {ranks} ranks equal to one process, {} numbers, digest {:016x}",
            reference.len(),
            digest(&reference)
        );
    }
}

#[test]
fn the_restricted_determinant_is_the_single_process_one_at_every_rank_count() {
    require_equal_at_every_rank_count("Gaussian H4 RHF", "rhf", [2, 2], |ctx| chain(ctx, 4, 2));
}

#[test]
fn the_unrestricted_determinant_is_the_single_process_one_at_every_rank_count() {
    require_equal_at_every_rank_count("Gaussian H3 UHF", "uhf", [2, 1], |ctx| chain(ctx, 3, 2));
}

#[test]
fn a_paw_molecule_with_its_augmentation_is_the_single_process_one_at_every_rank_count() {
    require_equal_at_every_rank_count("PAW H4 RHF", "rhf", [2, 2], |ctx| {
        let positions: Vec<[f64; 3]> = (0..4)
            .map(|i| [0.25 * (i % 2) as f64, 0., -2.55 + 1.7 * i as f64])
            .collect();
        paw_forces_support::synthetic::integrals(ctx, &positions, "lda")
    });
}

#[test]
fn a_generalized_or_symmetrized_determinant_is_refused_by_name_on_a_group() {
    let result = group(2).run(|rank| {
        let integrals = chain(rank.context(), 3, 1);
        let shared = integrals.cholesky_on(Ranks::on(rank))?;
        let ranks = Ranks::on(rank);
        let ghf = integrals.mean_field_on(&shared, ranks, "ghf", [2, 1], &scf());
        let symmetrized = integrals.mean_field_on(
            &shared,
            ranks,
            "rhf",
            [2, 2],
            &ScfOptions {
                symmetrize: true,
                ..scf()
            },
        );
        Ok((ghf.err(), symmetrized.err()))
    });
    for refusal in result.unwrap().into_iter().flat_map(|(a, b)| [a, b]) {
        match refusal {
            Some(Error::Unsupported(message)) => println!("refused: {message}"),
            other => panic!("expected a refusal by name, got {other:?}"),
        }
    }
}
