//! G15, the geometry gate: a dataset library is released against the bond lengths and lattice
//! constants it gives, not only against the atom it was built on. A calculation is a property of
//! a dataset *and* an engine, so no file holds this gate: the caller scans one bond or one cell
//! with the engine ([`plan`] says where), and [`row`] fits the minimum of the scan and compares it
//! with the all-electron value of [`references`].
//!
//! Every row is a finding ([`Row::advisory`]), never a refusal: a geometry that misses its
//! target is reported with the generation or the release, the file is not refused.
//!
//! The targets are those of the plan (`PAW_GEN4_PLAN.md`, G4-9 item 2), taken at the largest
//! basis Mandacaru builds ([`GATE_BASIS`]) and never at DZP: the basis alone costs up to one
//! percent at DZP, so a DZP gate would test the basis and not the dataset. A scan at another
//! basis is returned as a measurement with no threshold.
//!
//! - molecules: within [`MOLECULE_TOLERANCE`] Angstrom of the all-electron bond;
//! - crystals: within [`CRYSTAL_TOLERANCE`] (relative) of the all-electron lattice constant,
//!   with the basis filter pinned to the coarsest cell of the scan ([`Plan::pin_ev`]), because
//!   a filter that follows the grid moves the semicore minima by 0.07-0.21 Angstrom
//!   (`dev_plan/reports/PAW_GEOMETRY_AUDIT.md`, section 4.1).
use super::report::Row;
use mandacaru_math::{derived, units, Error, Result};

/// The gate of these rows.
const GATE: &str = "G15";
/// The basis the targets are taken at: the largest Mandacaru builds.
pub const GATE_BASIS: &str = "QZ2P";
/// A molecule's bond must lie within this many Angstrom of the all-electron bond.
pub const MOLECULE_TOLERANCE: f64 = 0.010;
/// A crystal's lattice constant must lie within this fraction of the all-electron value.
pub const CRYSTAL_TOLERANCE: f64 = 0.005;
/// Points of a scan and the half-width of its range, as a fraction of the reference length.
pub const SCAN_POINTS: usize = 7;
pub const SCAN_SPAN: f64 = 0.03;

/// What a reference length is the length of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A bond of a gas-phase molecule (Angstrom), scanned by scaling the molecule's geometry about
    /// its first atom.
    Molecule,
    /// The cubic lattice constant of a crystal (Angstrom).
    Crystal,
}

/// One all-electron length and where it comes from.
#[derive(Clone, Copy, Debug)]
pub struct Reference {
    pub system: &'static str,
    pub kind: Kind,
    /// The crystal structure in the builder's words (`"diamond"`, `"fcc"`, ...); empty for a
    /// molecule, which the builder looks up by `system`.
    pub structure: &'static str,
    /// Angstrom.
    pub length: f64,
    pub source: &'static str,
    /// The Gamma-centered k mesh of a crystal's scan (0 for a molecule) and its Fermi-Dirac
    /// width (eV): the protocol of the audit, 6 for Si and C, 8 and 0.1 eV for the metals, 4 for
    /// the ionic crystals.
    pub mesh: usize,
    pub smearing: f64,
}

const GRID: &str = "the reference code on a real-space grid with no basis set (PBE, h = 0.18 A), \
    dev_plan/reports/PAW_GEOMETRY_AUDIT.md section 5";
const DELTA: &str = "all-electron PBE (WIEN2k) of the Delta test, Lejaeghere et al., Science 351, \
    aad3000 (2016), dev_plan/reports/PAW_GEOMETRY_AUDIT.md section 5";
const PLANE_WAVES: &str = "the reference code in plane-wave mode (800 eV, PBE): an in-session \
    converged anchor, not literature, dev_plan/reports/PAW_GEOMETRY_AUDIT.md section 5";

/// The reference lengths, all PBE. Systems of the plan with no recorded value (SiH4, AlH3, GaH3,
/// GeH4, MgH, NaCl's all-electron value, GaAs and Bi2Se3 against all-electron data) are not
/// here: a target with no number tests nothing, so a gate on them waits for a measured value.
pub const REFERENCES: [Reference; 13] = [
    Reference {
        system: "N2",
        kind: Kind::Molecule,
        structure: "",
        length: 1.1014,
        source: GRID,
        mesh: 0,
        smearing: 0.0,
    },
    Reference {
        system: "CO",
        kind: Kind::Molecule,
        structure: "",
        length: 1.1366,
        source: GRID,
        mesh: 0,
        smearing: 0.0,
    },
    Reference {
        system: "O2",
        kind: Kind::Molecule,
        structure: "",
        length: 1.2180,
        source: GRID,
        mesh: 0,
        smearing: 0.0,
    },
    Reference {
        system: "F2",
        kind: Kind::Molecule,
        structure: "",
        length: 1.4102,
        source: GRID,
        mesh: 0,
        smearing: 0.0,
    },
    Reference {
        system: "Cl2",
        kind: Kind::Molecule,
        structure: "",
        length: 2.0069,
        source: GRID,
        mesh: 0,
        smearing: 0.0,
    },
    Reference {
        system: "H2O",
        kind: Kind::Molecule,
        structure: "",
        length: 0.9711,
        source: GRID,
        mesh: 0,
        smearing: 0.0,
    },
    Reference {
        system: "Si",
        kind: Kind::Crystal,
        structure: "diamond",
        length: 5.4695,
        source: DELTA,
        mesh: 6,
        smearing: 0.05,
    },
    Reference {
        system: "Al",
        kind: Kind::Crystal,
        structure: "fcc",
        length: 4.0396,
        source: DELTA,
        mesh: 8,
        smearing: 0.1,
    },
    Reference {
        system: "Cu",
        kind: Kind::Crystal,
        structure: "fcc",
        length: 3.6293,
        source: DELTA,
        mesh: 8,
        smearing: 0.1,
    },
    Reference {
        system: "Na",
        kind: Kind::Crystal,
        structure: "bcc",
        length: 4.2160,
        source: DELTA,
        mesh: 8,
        smearing: 0.1,
    },
    Reference {
        system: "C",
        kind: Kind::Crystal,
        structure: "diamond",
        length: 3.5728,
        source: PLANE_WAVES,
        mesh: 6,
        smearing: 0.05,
    },
    Reference {
        system: "MgO",
        kind: Kind::Crystal,
        structure: "rocksalt",
        length: 4.2549,
        source: PLANE_WAVES,
        mesh: 4,
        smearing: 0.05,
    },
    Reference {
        system: "GaAs",
        kind: Kind::Crystal,
        structure: "zincblende",
        length: 5.7694,
        source: PLANE_WAVES,
        mesh: 4,
        smearing: 0.05,
    },
];

/// The reference of `system`; an unknown system is refused by name (this is the caller's
/// request, not a dataset's property).
pub fn reference(system: &str) -> Result<&'static Reference> {
    REFERENCES
        .iter()
        .find(|r| r.system == system)
        .ok_or_else(|| {
            let known: Vec<&str> = REFERENCES.iter().map(|r| r.system).collect();
            Error::Invalid(format!(
                "no geometry reference for {system}; known: {}",
                known.join(", ")
            ))
        })
}

/// How far a length may sit from its reference (Angstrom).
pub fn tolerance(reference: &Reference) -> f64 {
    match reference.kind {
        Kind::Molecule => MOLECULE_TOLERANCE,
        Kind::Crystal => CRYSTAL_TOLERANCE * reference.length,
    }
}

/// The scan the caller runs: the scale factors on the reference length, and for a crystal the
/// energy (eV) of the basis filter pinned for all of them.
#[derive(Clone, Debug)]
pub struct Plan {
    pub scales: Vec<f64>,
    /// The Nyquist cutoff of the coarsest cell of the scan (`spacing * max scale`, a scan that
    /// keeps its grid count scales the spacing with the cell); `None` for a molecule, whose
    /// grid does not change along the bond.
    pub pin_ev: Option<f64>,
}

/// The scale factors of a scan of `system` on a grid of spacing `spacing` (Angstrom), largest
/// cell first: the first point fixes what a calculator holds for the rest.
pub fn plan(system: &str, spacing: f64) -> Result<Plan> {
    let reference = reference(system)?;
    if !(spacing.is_finite() && spacing > 0.) {
        return Err(Error::Invalid(
            "the grid spacing must be finite and positive".into(),
        ));
    }
    let n = SCAN_POINTS;
    let mut scales: Vec<f64> = (0..n)
        .map(|i| 1. + SCAN_SPAN * (2. * i as f64 / (n - 1) as f64 - 1.))
        .collect();
    scales.reverse();
    let pin_ev = match reference.kind {
        Kind::Molecule => None,
        Kind::Crystal => {
            let coarsest = spacing * scales[0] * units::ANGSTROM_TO_BOHR;
            let k =
                derived::nyquist_wavevector(mandacaru_basis::filter::NYQUIST_FRACTION, coarsest)?;
            Some(derived::free_energy_ev(k)?)
        }
    };
    Ok(Plan { scales, pin_ev })
}

/// The scale at the minimum of the parabola through `points` (`(scale, energy)`, three or more),
/// by least squares. Refused: fewer than three distinct scales, a parabola that does not open
/// upward, a minimum outside the scanned range (the energy has no minimum inside what was
/// measured, so no length is read from it).
pub fn minimum(points: &[(f64, f64)]) -> Result<f64> {
    let n = points.len();
    if n < 3 {
        return Err(Error::Invalid(
            "a minimum needs at least three points".into(),
        ));
    }
    if points.iter().any(|p| !(p.0.is_finite() && p.1.is_finite())) {
        return Err(Error::Invalid("a scan point is not finite".into()));
    }
    let centre = points.iter().map(|p| p.0).sum::<f64>() / n as f64;
    let (mut s2, mut s3, mut s4, mut t0, mut t1, mut t2) = (0., 0., 0., 0., 0., 0.);
    let mut s1 = 0.;
    for &(scale, energy) in points {
        let x = scale - centre;
        s1 += x;
        s2 += x * x;
        s3 += x * x * x;
        s4 += x * x * x * x;
        t0 += energy;
        t1 += x * energy;
        t2 += x * x * energy;
    }
    // Normal equations of e = c + b x + a x^2, by Cramer's rule.
    let nf = n as f64;
    let det = nf * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2);
    if !(det.abs() > 0.) {
        return Err(Error::Invalid(
            "the scan points do not span three distinct scales".into(),
        ));
    }
    let b = (nf * (t1 * s4 - s3 * t2) - t0 * (s1 * s4 - s3 * s2) + s2 * (s1 * t2 - t1 * s2)) / det;
    let a = (nf * (s2 * t2 - t1 * s3) - s1 * (s1 * t2 - t1 * s2) + t0 * (s1 * s3 - s2 * s2)) / det;
    if !(a > 0.) {
        return Err(Error::Invalid(
            "the energy of the scan does not open upward: no minimum".into(),
        ));
    }
    let at = centre - b / (2. * a);
    let (low, high) = points
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), p| {
            (l.min(p.0), h.max(p.0))
        });
    if !(low..=high).contains(&at) {
        return Err(Error::Invalid(format!(
            "the minimum at scale {at:.4} lies outside the scanned range [{low:.4}, {high:.4}]"
        )));
    }
    Ok(at)
}

/// The G15 row of `system` at `basis` from the energies of a scan: `points` are
/// `(scale, energy)` on the reference length. At [`GATE_BASIS`] the row compares the fitted length
/// with the reference (a miss is a finding, [`Row::advisory`]); at any other basis it is a
/// measurement with no threshold, whose detail says why. A scan with no minimum is a finding
/// that says so, never an error.
pub fn row(system: &str, basis: &str, points: &[(f64, f64)]) -> Result<Row> {
    let reference = reference(system)?;
    let check = format!("{system} length from the energy minimum, {basis}");
    let unit = match reference.kind {
        Kind::Molecule => "bond (Angstrom)",
        Kind::Crystal => "lattice constant (Angstrom)",
    };
    let scale = match minimum(points) {
        Ok(scale) => scale,
        Err(e) => {
            return Ok(Row::measured_without_value(
                GATE,
                check,
                format!("no length could be read from the scan: {e}"),
            ))
        }
    };
    let length = scale * reference.length;
    let miss = (length - reference.length).abs();
    let detail = format!(
        "{unit}: {length:.4} against {:.4}, signed {:+.4}; {}",
        reference.length,
        length - reference.length,
        reference.source
    );
    if basis != GATE_BASIS {
        return Ok(Row::measured(
            GATE,
            check,
            length,
            format!("not a gate at {basis}: the basis alone moves a length by up to one percent, so only {GATE_BASIS} is held to the target; {detail}"),
        ));
    }
    Ok(Row::at_most(GATE, check, miss, tolerance(reference))
        .with_detail(detail)
        .advisory())
}
