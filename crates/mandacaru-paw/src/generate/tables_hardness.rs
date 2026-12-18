//! Per-dataset changes of the recipe that keep every smooth partial wave soft.
//!
//! The plane-wave total energy of a crystal converges with the cutoff only when no smooth
//! partial wave, occupied or scattering, keeps kinetic energy above the wave vector of the
//! cutoff (the G7 row of [`validate`](crate::validate), `partial_wave_tails`). The second
//! partial wave of a channel and the first of an empty channel are the hard ones: a sphere that
//! is too small for the four matching conditions and the orthogonality to the first wave leaves
//! no room below 900 eV. Every entry is the least change a scan measured
//! (`diagnose::quality::PARTIAL_WAVE_TAIL_TOLERANCE`): the augmentation radii of the channels
//! that were hard, raised 5 % at a time, then the first reference energy of the empty channels
//! (Hartree) and the offset of the second reference above the first, each tried before the
//! next raise; the construction passes every gate at each entry. A dataset with no entry has
//! no hard wave at the recipe's own radii.
//!
//! An entry is laid over the element's and the dataset's own radii, the empty-channel
//! anchor and the second-reference offset of the other tables, for the PAW-LCAO family only.

use super::tables_cutoffs::Radii;

/// The changes of one dataset; `None` keeps the other tables' value.
#[derive(Debug, Clone, Copy)]
pub struct Hardening {
    /// First reference energy of the empty channels (Hartree).
    pub extra_anchor: Option<f64>,
    /// Offset of the second reference above the first (Hartree).
    pub energy_offset: Option<f64>,
    /// Wave-vector cutoff of the residual kinetic energy (Bohr^-1).
    pub q_cut: Option<f64>,
    /// Spherical Bessel functions per smooth partial wave.
    pub n_bessel: Option<usize>,
    /// Augmentation radii laid over the others.
    pub radii: Radii,
    /// Second-reference energies (Hartree, absolute) laid over the others.
    pub second: Radii,
}

/// `(symbol, functional, extra_anchor, energy_offset, q_cut, n_bessel, radii, second)`.
type Entry = (
    &'static str,
    &'static str,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<usize>,
    Radii,
    Radii,
);

const ENTRIES: &[Entry] = &[];

/// The entry of `symbol` in `functional` (`"lda"` or `"pbe"`).
pub fn entry(symbol: &str, functional: &str) -> Option<Hardening> {
    ENTRIES
        .iter()
        .find(|e| e.0 == symbol && e.1 == functional)
        .map(|e| Hardening {
            extra_anchor: e.2,
            energy_offset: e.3,
            q_cut: e.4,
            n_bessel: e.5,
            radii: e.6,
            second: e.7,
        })
}

/// Every entry, for the tests of the table.
pub fn entries() -> impl Iterator<Item = (&'static str, &'static str)> {
    ENTRIES.iter().map(|e| (e.0, e.1))
}
