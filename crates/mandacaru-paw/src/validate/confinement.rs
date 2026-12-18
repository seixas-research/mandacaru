//! G16, the confined-atom energy: what the isolated PAW atom pays for a finite basis and a finite
//! grid. A calculation is a property of a dataset *and* an engine, so the caller computes the
//! atom (spherical, non-spin-polarized, in vacuum, with fractional occupations) three times with
//! the engine, and [`rows`] reports the two penalties:
//!
//! - the **basis** part: the atom in the basis under test against the same atom in the largest
//!   basis ([`LARGE_BASIS`]) on the same grid;
//! - the **grid** part: the atom in the largest basis on the grid under test against the same
//!   atom on a fine grid ([`FINE_SPACING`]).
//!
//! The two are separated because they have different cures. Measured for Zn (LDA, 2026-12-14) the
//! atom at the default basis and 0.2 A sits 2.8 eV above the record's `reference_valence`, 0.8 eV
//! of it from the basis and 2.0 eV from the grid, which falls as the spacing shrinks (0.15: 1.8 eV,
//! 0.12: 0.85 eV, 0.10: 0.60 eV, 0.08: 0.54 eV).
//!
//! The energy against the stored `reference_valence` is reported as a measurement without a
//! threshold: a converged atom does not return it element by element (Zn is within 0.2 eV, Cu is
//! 2.6 eV below), so its absolute value is not a defect.
//!
//! The engine has no option that fixes the occupations, so an open-shell atom settles into the
//! configuration its basis prefers: Cu, Au and Pt record 3d9 4s2, 5d9 6s2 and 5d8 6s2 and come
//! out 3d9 4s2 at DZP but 3d10 4s1, 5d10 6s1 and 5d9 6s1 in the largest basis. For them the
//! basis part contains that change of configuration (1.4, 1.1 and 1.1 eV measured); only the
//! closed-shell atoms (Zn, Cd: 0.8 eV) give the basis alone.
//!
//! Every row is a finding ([`Row::advisory`]), never a refusal. The two levels are reporting
//! levels, not all-electron numbers.
use super::report::Row;
use crate::record::PawDataset;
use mandacaru_math::{units, Error, Result};

/// The gate of these rows.
const GATE: &str = "G16";
/// The basis the penalty is measured against: the largest Mandacaru builds, with a first zeta
/// released to [`LARGE_SHIFT`].
pub const LARGE_BASIS: &str = "QZ2P with energy_shift 0.01 eV";
/// The size name of [`LARGE_BASIS`].
pub const LARGE_SIZE: &str = "QZ2P";
/// The `energy_shift` (eV) of [`LARGE_BASIS`].
pub const LARGE_SHIFT: f64 = 0.01;
/// The grid spacing (Angstrom) the grid part is measured against.
pub const FINE_SPACING: f64 = 0.12;
/// The basis part (eV) above which the row is reported as a finding.
pub const BASIS_TOLERANCE: f64 = 1.0;
/// The grid part (eV) above which the row is reported as a finding.
pub const GRID_TOLERANCE: f64 = 0.5;

/// The three rows of `dataset` for the atom computed in `basis` on a grid of `spacing` Angstrom
/// (`atom_ev`), in the largest basis on the same grid (`large_ev`) and in the largest basis on
/// the fine grid (`fine_ev`), all total energies in eV. A dataset without a stored reference
/// valence energy raises.
pub fn rows(
    dataset: &PawDataset,
    basis: &str,
    spacing: f64,
    atom_ev: f64,
    large_ev: f64,
    fine_ev: f64,
) -> Result<Vec<Row>> {
    let reference = dataset
        .energies
        .get("reference_valence")
        .copied()
        .ok_or_else(|| Error::Invalid("the record stores no reference valence energy".into()))?
        * units::HARTREE_TO_EV;
    let symbol = &dataset.symbol;
    Ok(vec![
        Row::measured(
            GATE,
            format!("{symbol} atom against the record's reference valence energy, {basis}, {spacing} A (eV)"),
            atom_ev - reference,
            format!("atom {atom_ev:.4} eV, reference valence {reference:.4} eV: no threshold, an element-specific offset"),
        ),
        Row::at_most(
            GATE,
            format!("{symbol} confined-atom penalty of the basis, {basis} against {LARGE_BASIS} at {spacing} A (eV)"),
            atom_ev - large_ev,
            BASIS_TOLERANCE,
        )
        .with_detail(format!("{atom_ev:.4} eV against {large_ev:.4} eV"))
        .advisory(),
        Row::at_most(
            GATE,
            format!("{symbol} confined-atom penalty of the grid, {spacing} A against {FINE_SPACING} A in {LARGE_BASIS} (eV)"),
            large_ev - fine_ev,
            GRID_TOLERANCE,
        )
        .with_detail(format!("{large_ev:.4} eV against {fine_ev:.4} eV"))
        .advisory(),
    ])
}
