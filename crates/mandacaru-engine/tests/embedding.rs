//! The embedding option beside the others, and the candidate of an embedded open shell that wins:
//! the lowest final energy, the first of equals.

use mandacaru_engine::embedding::{lowest, SUPPLIED_HAMILTONIAN};

#[test]
fn the_lowest_energy_wins() {
    assert_eq!(lowest(&[-1.0, -1.5, -1.2]), Some(1));
    assert_eq!(lowest(&[-1.0]), Some(0));
}

#[test]
fn the_first_of_equal_energies_wins() {
    assert_eq!(lowest(&[-1.5, -1.5, -1.0]), Some(0));
}

#[test]
fn no_candidate_has_no_winner() {
    assert_eq!(lowest(&[]), None);
}

#[test]
fn the_options_that_supply_a_hamiltonian_are_the_six_the_embedding_replaces() {
    for name in ["active_space", "hamiltonian", "num_particles"] {
        assert!(SUPPLIED_HAMILTONIAN.contains(&name));
    }
    assert_eq!(SUPPLIED_HAMILTONIAN.len(), 6);
}
