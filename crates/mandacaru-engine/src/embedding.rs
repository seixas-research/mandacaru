//! The `embedding` option beside the other options of a calculation, and the choice among the
//! determinants of a near-degenerate embedded open shell: the Hamiltonian of the active subsystem
//! is one, its reference differs, and the lowest final energy wins.

/// The options that supply a Hamiltonian, an active space or particle counts of their own: the
/// embedding builds the Hamiltonian of the active subsystem itself, so any of them beside it is
/// refused.
pub const SUPPLIED_HAMILTONIAN: [&str; 6] = [
    "active_space",
    "hamiltonian",
    "load_hamiltonian",
    "native_model",
    "n_spatial_orbitals",
    "num_particles",
];

/// The position of the lowest energy (the first of equals; a NaN first stays), or `None` for no
/// energy at all.
pub fn lowest(energies: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (index, &energy) in energies.iter().enumerate() {
        if best.is_none_or(|kept| energy < energies[kept]) {
            best = Some(index);
        }
    }
    best
}
