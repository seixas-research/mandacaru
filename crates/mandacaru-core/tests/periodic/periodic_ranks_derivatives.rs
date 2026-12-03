//! The force and the stress of a crystal whose k-points are split across ranks: every term of the
//! force and the stress tensor of a group of 2, 3 and 4 in-process ranks are those of one
//! process, bit for bit. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{differing, digest, group, reference, run_on, traffic_line};

/// Every rank of a group of `ranks` returns the state, the force and the stress of one process.
fn derivatives_of_a_group(ranks: usize) {
    let (state, derivatives) = reference();
    let runs = group(ranks).run(|rank| run_on(rank, true)).unwrap();
    for run in &runs {
        let label = format!("rank {} of {ranks}", run.rank);
        let mut differences = differing(&label, state, &run.state);
        differences.extend(differing(&label, derivatives, &run.derivatives));
        assert!(differences.is_empty(), "{}", differences.join("\n"));
    }
    println!(
        "{ranks} ranks: the force ({} terms) and the stress of every rank are the one-process \
         ones, digest {:016x}; counted traffic of the SCF, the force and the stress: {}",
        derivatives.len() - 2,
        digest(derivatives),
        traffic_line(&runs)
    );
}

#[test]
fn two_ranks_give_the_force_and_the_stress_of_one_process() {
    derivatives_of_a_group(2);
}

#[test]
fn three_ranks_with_uneven_shares_give_the_force_and_the_stress_of_one_process() {
    derivatives_of_a_group(3);
}

#[test]
fn four_ranks_with_one_point_each_give_the_force_and_the_stress_of_one_process() {
    derivatives_of_a_group(4);
}

#[test]
fn a_group_of_one_rank_gives_the_force_and_the_stress_of_one_process() {
    derivatives_of_a_group(1);
}
