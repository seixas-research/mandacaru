//! The self-consistent state of a crystal whose k-points are split across ranks: the energies,
//! the Fermi level, every eigenvalue and occupation, the density, the potential and the moments
//! of a group of 1, 2, 3 and 4 in-process ranks are those of one process, bit for bit (a rank
//! counts for one thread here: the lanes and the ranks are different things). Needs
//! `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{
    derivative_items, differing, digest, group, options, reference, run_on, state_items,
    traffic_line, whole, Item,
};
use mandacaru_math::Context;

/// The cell on one process, solved and differentiated on `threads` threads.
fn on_threads(threads: usize) -> Vec<Item> {
    let ctx = Context::new(Some(threads), 1 << 30).unwrap();
    let crystal = whole(&ctx);
    let state = crystal.solve(&options()).unwrap();
    assert!(state.converged, "the SCF did not converge");
    let mut items = state_items(&state);
    items.extend(derivative_items(&crystal, &state));
    items
}

#[test]
fn the_cell_on_one_process_has_one_digest_on_every_thread_count() {
    let one = on_threads(1);
    let four = on_threads(4);
    let differences = differing("4 threads", &one, &four);
    println!(
        "four k-points, two spins, one process: {} lists, digest {:016x}",
        one.len(),
        digest(&one)
    );
    for (name, values) in &one {
        println!("  {name}: {} numbers", values.len());
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

/// Every rank of a group of `ranks` returns the state of one process.
fn state_of_a_group(ranks: usize) {
    let (expected, _) = reference();
    let runs = group(ranks).run(|rank| run_on(rank, false)).unwrap();
    assert_eq!(runs.len(), ranks);
    for run in &runs {
        let differences = differing(
            &format!("rank {} of {ranks}", run.rank),
            expected,
            &run.state,
        );
        assert!(differences.is_empty(), "{}", differences.join("\n"));
    }
    println!(
        "{ranks} ranks: the state of every rank is the one-process state, digest {:016x}; \
         counted traffic: {}",
        digest(expected),
        traffic_line(&runs)
    );
    // One rank talks to nobody; several ranks exchange the eigenvalues, the density and the
    // energy terms of every iteration.
    let talk: u64 = runs.iter().map(|run| run.traffic.bytes_sent).sum();
    assert_eq!(talk == 0, ranks == 1, "{ranks} ranks sent {talk} bytes");
}

#[test]
fn a_group_of_one_rank_gives_the_state_of_one_process() {
    state_of_a_group(1);
}

#[test]
fn two_ranks_give_the_state_of_one_process() {
    state_of_a_group(2);
}

#[test]
fn three_ranks_with_uneven_shares_give_the_state_of_one_process() {
    state_of_a_group(3);
}

#[test]
fn four_ranks_with_one_point_each_give_the_state_of_one_process() {
    state_of_a_group(4);
}
