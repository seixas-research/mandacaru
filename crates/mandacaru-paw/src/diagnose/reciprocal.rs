//! How hard a record is for a plane-wave basis: the wave vector above which each of its
//! projectors and its short-range local potential keeps less than a tolerance of its norm.
//!
//! The projectors are those of the table the engine's matrices are defined on (`raw`, the
//! crystal's default, or `dual`), read from a [`Species`] exactly as the crystal reads them.
//! The short-range local potential is the part of `v_local` that a Gaussian ion of width
//! `sigma = ion_width(spacing)` leaves; it is reported for each grid spacing asked
//! for, with the weight and the form-factor amplitude it keeps above that grid's Nyquist wave
//! vector (the question of how fine a density grid must be).
//!
//! A tolerance below the Parseval defect of a table is reported as unresolved
//! ([`Cutoff::Unresolved`]), never as a number. The report is a measurement of the record, not a
//! gate: nothing here accepts or refuses a dataset.
use crate::{
    data::Species,
    local_split::ion_width,
    reciprocal_tables::{Cutoff, ReciprocalTable, SpeciesTables, TableOptions},
    record::PawDataset,
};
use mandacaru_math::{Context, Result};
use std::f64::consts::PI;

/// The norm fractions the cutoffs are reported at.
pub const TOLERANCES: [f64; 3] = [1e-3, 1e-4, 1e-5];

/// The hardness of one radial function.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// The angular momentum (0 for the local potential).
    pub l: usize,
    /// The index among the radial functions of the channel.
    pub index: usize,
    /// The last radius (Bohr) at which the function is significant.
    pub support: f64,
    /// The Parseval defect of the table; a tolerance below it is unresolved.
    pub floor: f64,
    /// For each tolerance, the wave vector (1/Bohr) above which less than that fraction of the
    /// norm is left.
    pub cutoffs: Vec<Cutoff>,
}

/// The short-range local potential at one grid spacing.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalEntry {
    /// The grid spacing (Bohr).
    pub spacing: f64,
    /// The Gaussian ion width (Bohr), `ion_width(spacing)`.
    pub sigma: f64,
    /// The Nyquist wave vector of the grid, `pi / spacing` (1/Bohr).
    pub nyquist: f64,
    /// The fraction of the norm above the Nyquist wave vector.
    pub weight_above_nyquist: f64,
    /// The largest `|v_sr(q)|` above the Nyquist wave vector over the largest overall.
    pub amplitude_above_nyquist: f64,
    pub entry: Entry,
}

/// The report of a record.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub tolerances: Vec<f64>,
    pub projectors: Vec<Entry>,
    pub spin_orbit: Vec<Entry>,
    pub local: Vec<LocalEntry>,
}

impl Report {
    /// The wave vector (1/Bohr) that satisfies tolerance `k` for every projector (scalar and
    /// spin-orbit) and for the local potential at grid spacing `spacing`: the largest of their
    /// cutoffs, unresolved when any one is.
    pub fn envelope(&self, k: usize, spacing: usize) -> Option<Cutoff> {
        let local = self.local.get(spacing)?;
        let mut worst = 0f64;
        for entry in self
            .projectors
            .iter()
            .chain(&self.spin_orbit)
            .chain(std::iter::once(&local.entry))
        {
            match *entry.cutoffs.get(k)? {
                Cutoff::Resolved(q) => worst = worst.max(q),
                unresolved => return Some(unresolved),
            }
        }
        Some(Cutoff::Resolved(worst))
    }
}

fn entry(l: usize, index: usize, table: &ReciprocalTable, tolerances: &[f64]) -> Result<Entry> {
    Ok(Entry {
        l,
        index,
        support: table.support(),
        floor: table.floor(),
        cutoffs: tolerances
            .iter()
            .map(|&t| table.cutoff(t))
            .collect::<Result<_>>()?,
    })
}

/// The hardness of the projectors of `species` and of its short-range local potential at each
/// grid spacing (Bohr) of `spacings`, at the norm fractions `tolerances`.
pub fn species_report(
    ctx: &Context,
    species: &Species,
    spacings: &[f64],
    tolerances: &[f64],
    options: &TableOptions,
) -> Result<Report> {
    if spacings.is_empty() {
        return Err(crate::invalid("a report needs at least one grid spacing"));
    }
    let mut report = Report {
        tolerances: tolerances.to_vec(),
        projectors: Vec::new(),
        spin_orbit: Vec::new(),
        local: Vec::new(),
    };
    for (i, &spacing) in spacings.iter().enumerate() {
        if !(spacing.is_finite() && spacing > 0.) {
            return Err(crate::invalid("a grid spacing must be positive"));
        }
        let sigma = ion_width(spacing);
        let tables = SpeciesTables::new(ctx, species, sigma, options)?;
        let nyquist = (PI / spacing).min(tables.local.top());
        report.local.push(LocalEntry {
            spacing,
            sigma,
            nyquist,
            weight_above_nyquist: tables.local.weight_above(nyquist)?,
            amplitude_above_nyquist: tables.local.amplitude_above(nyquist)?,
            entry: entry(0, 0, &tables.local, tolerances)?,
        });
        if i == 0 {
            for p in &tables.projectors {
                report
                    .projectors
                    .push(entry(p.l, p.index, &p.table, tolerances)?);
            }
            for p in &tables.spin_orbit {
                report
                    .spin_orbit
                    .push(entry(p.l, p.index, &p.table, tolerances)?);
            }
        }
    }
    Ok(report)
}

/// [`species_report`] of a record, built the way the crystal builds it: `raw` selects the raw
/// projectors (the crystal's `projector_basis="raw"`) and `false` the dual ones; the spin-orbit
/// projectors of a fully relativistic record are included.
pub fn reciprocal_report(
    ctx: &Context,
    record: &PawDataset,
    raw: bool,
    spacings: &[f64],
    tolerances: &[f64],
    options: &TableOptions,
) -> Result<Report> {
    let species = Species::from_dataset(ctx, record, raw, true)?;
    species_report(ctx, &species, spacings, tolerances, options)
}
