//! The validation entry of a PAW-LCAO / UPAW-LCAO dataset file: every per-file gate of the
//! regeneration plan (G1-G11, G13 and G14; G12 is a crystal calculation, and G15, the geometry
//! gate, and G16, the confined-atom energy, runs the caller makes) evaluated on one record and
//! returned as a [`GateReport`] with each row's value, threshold and status.
//!
//! The generator calls [`validate`] on the file it has read back, before it moves the file into
//! place ([`crate::generate::build`]), and never releases a file that [`GateReport::passed`]
//! is false for. The same entry runs on a record read from disk (`paw_validate` in the Python
//! extension), so a library on disk can be audited by the code that would have refused it.
//!
//! One owner for each threshold: the diagnostics own G2-G4 and G7 (`paw::diagnose`), the
//! assembler G6 (`paw::generate::assemble`), the record G1 (`paw::record`), the engine's spin-orbit
//! module G13 (`paw::engine_spin_orbit`), and [`record_gates`] and [`atom_gates`] the rest. No
//! consumer states a threshold again.
//!
//! - [`report`]: rows, statuses and the report.
//! - [`record_gates`]: G1, G5-G11, from the record's own tables.
//! - [`atom_gates`]: G2-G4, from the diagnostics against the all-electron atom.
//! - [`spin_orbit`]: G13, through the engine's spin-orbit operator.
//! - [`geometry`]: G15, a bond or a lattice constant of a scan the caller runs with the engine, a
//!   finding and never a refusal.
//! - [`transfer`]: T0, the excitation and ionization energies of the frozen-core PAW atom by radial
//!   self-consistent field against the all-electron atom, on request ([`Options::transfer`]).
//! - [`confinement`]: G16, the energy of the isolated atom in a basis against the record's
//!   reference valence energy, computed by the caller with the engine, a finding and never a
//!   refusal.
pub mod atom_gates;
pub mod confinement;
pub mod geometry;
pub mod nonspherical;
pub mod record_gates;
pub mod report;
pub mod solid;
pub mod spin_orbit;
pub mod transfer;

pub use atom_gates::Measured;
pub use report::{GateReport, Relation, Row, Status, GATES};

use crate::{
    diagnose, diagnose::quality::unrecorded_defects, diagnose::reference::AeLogs, record::Defects,
    record::PawDataset,
};
use mandacaru_math::{Context, Result};

/// What the caller can add to a validation of a record.
#[derive(Default, Clone, Copy)]
pub struct Options<'a> {
    /// The diagnosis the caller already has (the generator's, on the atom its search used). When
    /// `None`, [`validate`] solves the reference atom from the record and diagnoses it.
    pub measured: Option<&'a Measured>,
    /// G1: the largest bound-level shift between the generated record and the file read back
    /// ([`crate::record::reload_shift`]); `None` for a file read alone.
    pub reload_shift: Option<f64>,
    /// G8: the twin record of the same element (the scalar-relativistic set for a fully
    /// relativistic one, or the other functional) whose core/valence partition must be equal.
    pub twin: Option<&'a PawDataset>,
    /// G8: the bond (Bohr) the widest sphere is held against; by default the element's shortest
    /// hydride, homonuclear and oxide bonds (`diagnose::quality::bonds`). A sphere that reaches a
    /// bond refuses the file.
    pub bond: Option<f64>,
    /// The file records its own defects (`ghosts="flag"`): a G2-G4 row that fails on a defect the
    /// record carries is waived, not refused. A defect the record does not carry still refuses.
    pub recorded_defects: bool,
    /// G13: the Fermi-Dirac width (eV) to measure at first (the one the generator's calibration
    /// closed at); the ladder follows when the SCF does not converge there.
    pub spin_orbit_width: Option<f64>,
    /// G13: the engine's isolated-atom SCF (`periodic::atom_scf::levels`). Without it a
    /// spin-orbit dataset's G13 row is unevaluated, which refuses the file.
    pub atom_solver: Option<crate::atom_scf::AtomSolver>,
    /// T0 (G-transfer): excitation and ionization energies of the radial PAW atom against the
    /// all-electron atom ([`transfer`]). It solves the all-electron atom a few times and takes
    /// seconds to a minute, so it is off unless asked for; a refusal here is a transferability
    /// failure of the file, as a gate like the others.
    pub transfer: bool,
}

/// Every per-file gate of `dataset`.
///
/// An error is a failure to run (a malformed record, a budget); a check that cannot be evaluated
/// is a row with [`Status::Unevaluated`], which refuses the file like a failure.
pub fn validate(ctx: &Context, dataset: &PawDataset, options: &Options<'_>) -> Result<GateReport> {
    let mut rows = vec![record_gates::reload(options.reload_shift)];
    let solved;
    let atom: std::result::Result<&Measured, String> = match options.measured {
        Some(measured) => Ok(measured),
        None => {
            let outcome =
                diagnose::diagnose_record_with_unprojected(ctx, dataset, &mut AeLogs::new());
            match outcome {
                Ok((diagnosis, unprojected_missing)) => {
                    solved = Measured {
                        diagnosis,
                        unprojected_missing,
                    };
                    Ok(&solved)
                }
                Err(diagnose::Error::Unevaluated(why)) => Err(why),
                Err(diagnose::Error::Failed(error)) => return Err(error),
            }
        }
    };
    match atom {
        Ok(measured) => {
            let recorded = options.recorded_defects
                && unrecorded_defects(&dataset.defects, &measured.diagnosis.defects())
                    == Defects::default();
            rows.extend(atom_gates::rows(dataset, measured, recorded));
        }
        Err(why) => {
            for (gate, check) in [
                ("G2", "ghosts"),
                ("G3", "scattering phases"),
                ("G4", "bound states"),
            ] {
                rows.push(Row::unevaluated(gate, check, why.clone()));
            }
        }
    }
    rows.extend(record_gates::core(dataset));
    rows.extend(record_gates::conditioning(dataset));
    rows.extend(record_gates::hardness_and_grid(ctx, dataset)?);
    rows.extend(record_gates::sphere_and_partition(
        dataset,
        options.bond,
        options.twin,
    ));
    rows.push(record_gates::smooth_roots(ctx, dataset)?);
    rows.extend(record_gates::smooth_core(dataset));
    rows.push(record_gates::transferability());
    rows.push(record_gates::grid_uniformity(dataset));
    rows.extend(record_gates::ionic_tail(dataset));
    if options.transfer {
        rows.extend(transfer::rows(ctx, dataset)?);
    }
    rows.extend(spin_orbit::rows(
        ctx,
        dataset,
        options.spin_orbit_width,
        options.atom_solver,
    ));
    let order = |gate: &str| {
        GATES
            .iter()
            .position(|(g, _)| *g == gate)
            .unwrap_or(GATES.len())
    };
    rows.sort_by_key(|row| order(row.gate));
    Ok(GateReport {
        symbol: dataset.symbol.clone(),
        xc: dataset.xc.clone(),
        relativity: dataset.relativity.clone(),
        rows,
    })
}
