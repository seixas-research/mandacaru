//! The one detection of a crystal's symmetry operations.
//!
//! A crystal's operations are found once, by [`detect`], from the structure (bohr), the species,
//! the initial moments and whether the run is a spinor one. The setup keeps the result
//! ([`crate::setup::symmetry::Symmetry::detection`]); the run log, `calc.symmetry()`,
//! `calc.irreducible_zone()`, the band-path reduction and the supercell's point-group
//! representations call the same function with the same constants, so the group a report names is
//! the group the calculation used, by construction. [`find`](super::find) is the search primitive
//! underneath: calling it from anywhere but this module (and the tests) reopens the disagreement
//! this module closed (`scripts/check_architecture.py`).
//!
//! # Tolerances
//!
//! The pair is documented here and nowhere else. A position and a moment are different
//! quantities, so each has its own value.
//!
//! | Constant | Value | Reads |
//! |---|---|---|
//! | [`POSITION_TOLERANCE`] | `1e-4` bohr | the Cartesian distance an atom image may miss its atom, and the miss of a translation against a grid node |
//! | [`MOMENT_TOLERANCE`] | `1e-4` Bohr magneton | the length below which a moment is zero, the gap below which two collinear moments are one class, and the difference of an axial moment and its image |
//!
//! # Lattice convention
//!
//! [`Structure`] holds the lattice vectors as the COLUMNS of a matrix, in bohr (the setup's
//! convention); [`Cell`] holds them as rows. [`Structure::cell`] is the one place that transposes.
//! A cubic or fcc lattice matrix is symmetric, so a transposition mistake does not show there; a
//! hexagonal, rhombohedral or monoclinic cell reads as another lattice.
use super::{find, identify, Cell, Identity, Operations};
use crate::invalid;
use mandacaru_math::{Context, Error, Result};
use nalgebra::{Matrix3, Vector3};
use std::borrow::Cow;

/// Bohr: the distance an atom image may miss its atom, and a translation its grid node.
pub const POSITION_TOLERANCE: f64 = 1e-4;
/// Bohr magneton: the tolerance on a magnetic moment (a length, a gap, a difference).
pub const MOMENT_TOLERANCE: f64 = 1e-4;

/// The tolerances of a detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    /// Bohr.
    pub position: f64,
    /// Bohr magneton.
    pub moment: f64,
}

impl Tolerances {
    /// [`POSITION_TOLERANCE`] and [`MOMENT_TOLERANCE`]: the pair every caller but a test uses.
    pub const DEFAULT: Self = Self {
        position: POSITION_TOLERANCE,
        moment: MOMENT_TOLERANCE,
    };

    fn check(&self) -> Result<()> {
        if self.position.is_finite()
            && self.position > 0.
            && self.moment.is_finite()
            && self.moment > 0.
        {
            Ok(())
        } else {
            Err(invalid(
                "the symmetry tolerances (position and moment) must be positive and finite",
            ))
        }
    }
}

impl Default for Tolerances {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A crystal structure in bohr: the lattice (vectors as COLUMNS), fractional positions, species.
#[derive(Clone, Debug)]
pub struct Structure<'a> {
    lattice: Matrix3<f64>,
    fractional: Cow<'a, [[f64; 3]]>,
    species: Cow<'a, [u32]>,
}

impl<'a> Structure<'a> {
    /// A structure whose lattice vectors are the columns of `lattice` (bohr).
    pub fn from_columns(
        lattice: Matrix3<f64>,
        fractional: &'a [[f64; 3]],
        species: &'a [u32],
    ) -> Self {
        Self {
            lattice,
            fractional: Cow::Borrowed(fractional),
            species: Cow::Borrowed(species),
        }
    }

    /// A structure whose lattice vectors are the rows `rows[i]` (bohr), as the geometry stores them.
    pub fn from_rows(rows: [[f64; 3]; 3], fractional: &'a [[f64; 3]], species: &'a [u32]) -> Self {
        Self::from_columns(Matrix3::from_fn(|i, j| rows[j][i]), fractional, species)
    }

    /// The structure of atoms at Cartesian `positions_bohr` in the cell of lattice vectors `rows`.
    pub fn from_positions(
        rows: [[f64; 3]; 3],
        positions_bohr: &[[f64; 3]],
        species: &[u32],
    ) -> Result<Structure<'static>> {
        let lattice = Matrix3::from_fn(|i, j| rows[j][i]);
        let inverse = lattice
            .try_inverse()
            .ok_or_else(|| invalid("the crystal lattice is singular"))?;
        let fractional = positions_bohr
            .iter()
            .map(|p| {
                let f = inverse * Vector3::from(*p);
                [f[0], f[1], f[2]]
            })
            .collect();
        Ok(Structure {
            lattice,
            fractional: Cow::Owned(fractional),
            species: Cow::Owned(species.to_vec()),
        })
    }

    /// The lattice vectors as columns (bohr).
    pub fn lattice(&self) -> &Matrix3<f64> {
        &self.lattice
    }

    pub fn fractional(&self) -> &[[f64; 3]] {
        &self.fractional
    }

    pub fn species(&self) -> &[u32] {
        &self.species
    }

    /// The search's cell: the one transposition between the two lattice conventions.
    fn cell(&self) -> Cell<'_> {
        Cell {
            lattice: self.lattice.transpose(),
            fractional: &self.fractional,
            labels: &self.species,
        }
    }
}

/// What the initial moments ask the operations to preserve.
#[derive(Clone, Debug, PartialEq)]
pub enum Magnetism {
    /// No moment: an operation maps each atom onto an atom of its species.
    None,
    /// Signed moments along `z` (a collinear run, no spin-orbit coupling): an operation maps each
    /// atom onto an atom of its species and moment class. Spin-flip operations are not kept.
    Collinear(Vec<f64>),
    /// The same moments, and also the operations that map each atom onto an atom of its species
    /// with the OPPOSITE moment: such an operation is a symmetry when it is combined with the
    /// exchange of the up and down channels (a spin flip), because a scalar collinear Hamiltonian
    /// has no spin-orbit term to tell the channels apart. An antiferromagnet keeps them.
    CollinearFlipping(Vec<f64>),
    /// Axial moment vectors (a spinor run): an operation is unitary when `(det R) R` maps each
    /// moment onto its image atom's, anti-unitary when `-(det R) R` does.
    Axial(Vec<[f64; 3]>),
}

/// Which of the three the detection read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagnetismKind {
    None,
    Collinear,
    Axial,
}

impl MagnetismKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Collinear => "collinear",
            Self::Axial => "axial",
        }
    }
}

impl Magnetism {
    /// Reads the initial moment `vectors` (one per atom): none when every length is within the
    /// moment tolerance; axial for a spinor run; collinear along `z` otherwise. A run without
    /// spin-orbit coupling whose moment has an `x` or `y` component refuses by name.
    pub fn of(spinor: bool, vectors: &[[f64; 3]], tolerances: &Tolerances) -> Result<Self> {
        let tol = tolerances.moment;
        if vectors.iter().all(|m| Vector3::from(*m).norm() <= tol) {
            return Ok(Self::None);
        }
        if spinor {
            return Ok(Self::Axial(vectors.to_vec()));
        }
        if vectors.iter().any(|m| m[0].abs() > tol || m[1].abs() > tol) {
            return Err(Error::Unsupported(
                "an initial moment off the z axis needs a spinor crystal (a spin-orbit dataset)"
                    .into(),
            ));
        }
        Ok(Self::Collinear(vectors.iter().map(|m| m[2]).collect()))
    }

    pub fn kind(&self) -> MagnetismKind {
        match self {
            Self::None => MagnetismKind::None,
            Self::Collinear(_) | Self::CollinearFlipping(_) => MagnetismKind::Collinear,
            Self::Axial(_) => MagnetismKind::Axial,
        }
    }

    /// Whether `self` keeps the spin-flip operations of a collinear magnet.
    pub fn flips_spin(&self) -> bool {
        matches!(self, Self::CollinearFlipping(_))
    }

    /// A collinear magnetism that also keeps the spin-flip operations; every other kind is
    /// returned as it is (a spinor run keeps its anti-unitary operations instead).
    pub fn with_spin_flips(self) -> Self {
        match self {
            Self::Collinear(moments) => Self::CollinearFlipping(moments),
            other => other,
        }
    }
}

/// The operations of a structure, and which of them the moments keep.
#[derive(Clone, Debug)]
pub struct Detection {
    pub tolerances: Tolerances,
    pub magnetism: MagnetismKind,
    /// Every operation of the space group of the species alone.
    pub operations: Operations,
    /// Per operation of `operations`: `None` when the moments drop it, `Some(false)` when it is
    /// kept as a unitary operation, `Some(true)` as an anti-unitary one (`T g`).
    pub filter: Vec<Option<bool>>,
    /// Per operation of `operations`: whether the kept operation maps each atom onto an atom of
    /// the opposite moment and so acts together with the exchange of the two spin channels. Never
    /// set for a dropped operation, nor unless the detection was asked for the spin flips
    /// ([`Magnetism::CollinearFlipping`]).
    pub flips: Vec<bool>,
}

impl Detection {
    /// The kept operations that exchange the spin channels.
    pub fn flipped_count(&self) -> usize {
        self.kept().filter(|&(s, _)| self.flips[s]).count()
    }

    /// The detection without the operations that exchange the spin channels: what the same
    /// moments keep when the detection is not asked for the flips ([`Magnetism::Collinear`]),
    /// because a flipped operation is dropped whole and every other one is as it was.
    pub fn without_flips(mut self) -> Self {
        for (s, flipped) in self.flips.iter_mut().enumerate() {
            if std::mem::take(flipped) {
                self.filter[s] = None;
            }
        }
        self
    }

    /// The kept operations: `(index into operations, anti_unitary)`, in operation order.
    pub fn kept(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.filter
            .iter()
            .enumerate()
            .filter_map(|(s, f)| f.map(|anti| (s, anti)))
    }

    /// `(unitary, anti-unitary)` counts of the kept operations.
    pub fn counts(&self) -> (usize, usize) {
        let anti = self.kept().filter(|&(_, anti)| anti).count();
        (self.kept().count() - anti, anti)
    }

    /// The distinct rotations of the kept unitary operations (a pure translation adds none).
    pub fn unitary_rotations(&self) -> Vec<Matrix3<i32>> {
        let mut seen = vec![false; self.operations.representative_maps.len()];
        let mut out = vec![];
        for (s, anti) in self.kept() {
            let factor = self.operations.op_factors[s].0;
            if !anti && !std::mem::replace(&mut seen[factor], true) {
                out.push(self.operations.rotations[s]);
            }
        }
        out
    }

    /// The space group of the species alone (the search's own point group and number).
    pub fn identify(&self, structure: &Structure) -> Result<Identity> {
        identify(&self.operations, &structure.cell())
    }
}

/// Detects the operations of `structure`, and keeps those `magnetism` allows.
pub fn detect(
    ctx: &Context,
    structure: &Structure,
    magnetism: &Magnetism,
    tolerances: Tolerances,
) -> Result<Detection> {
    tolerances.check()?;
    let n = structure.fractional.len();
    // A collinear or axial detection reads one moment per atom: an empty list is as wrong as a
    // short one (it would index past the end), so the length is checked before any search.
    let moments = match magnetism {
        Magnetism::None => None,
        Magnetism::Collinear(m) | Magnetism::CollinearFlipping(m) => Some(m.len()),
        Magnetism::Axial(m) => Some(m.len()),
    };
    if let Some(count) = moments.filter(|&count| count != n) {
        return Err(invalid(format!(
            "{count} moments were given for {n} atoms: a {} detection needs one moment per atom",
            magnetism.kind().name()
        )));
    }
    let operations = find(&structure.cell(), tolerances.position)?;
    let bytes = (operations.n_distinct_rotations + operations.n_pure_translations) * n * 4
        + operations.len() * 60;
    let _guard = ctx.reserve(bytes)?;
    let mut image = vec![0; n];
    let mut flips = vec![false; operations.len()];
    let filter = match magnetism {
        Magnetism::None => vec![Some(false); operations.len()],
        Magnetism::Collinear(moments) | Magnetism::CollinearFlipping(moments) => {
            let class = moment_classes(moments, tolerances.moment);
            // The classes of the moments and of their opposites together: an atom's image has the
            // opposite moment when it is in the class of `-m` of that atom (entries `n..` of the
            // list), under the same single linkage as the moments themselves.
            let opposite = magnetism.flips_spin().then(|| {
                let signed: Vec<f64> = moments
                    .iter()
                    .copied()
                    .chain(moments.iter().map(|m| -m))
                    .collect();
                moment_classes(&signed, tolerances.moment)
            });
            (0..operations.len())
                .map(|s| {
                    operations.atom_map(s, &mut image);
                    if image.iter().enumerate().all(|(a, &b)| class[b] == class[a]) {
                        return Some(false);
                    }
                    let flipped = opposite.as_ref().is_some_and(|opposite| {
                        image
                            .iter()
                            .enumerate()
                            .all(|(a, &b)| opposite[b] == opposite[n + a])
                    });
                    flips[s] = flipped;
                    flipped.then_some(false)
                })
                .collect()
        }
        Magnetism::Axial(moments) => {
            let inverse = structure
                .lattice
                .try_inverse()
                .ok_or_else(|| invalid("the crystal lattice is singular"))?;
            (0..operations.len())
                .map(|s| {
                    operations.atom_map(s, &mut image);
                    let r = structure.lattice * operations.rotations[s].map(f64::from) * inverse;
                    classify_axial(&r, &image, &structure.species, moments, tolerances.moment)
                })
                .collect()
        }
    };
    Ok(Detection {
        tolerances,
        magnetism: magnetism.kind(),
        operations,
        filter,
        flips,
    })
}

/// The class of each moment: moments are one class when a chain of them, each within `tolerance`
/// of the next once sorted, joins them (single linkage), so two moments closer than the tolerance
/// are one class whatever rounding boundary lies between them.
fn moment_classes(moments: &[f64], tolerance: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..moments.len()).collect();
    order.sort_by(|&a, &b| moments[a].total_cmp(&moments[b]));
    let mut class = vec![0; moments.len()];
    let mut current = 0;
    for (rank, &atom) in order.iter().enumerate() {
        if rank > 0 && moments[atom] - moments[order[rank - 1]] > tolerance {
            current += 1;
        }
        class[atom] = current;
    }
    class
}

/// Classifies an operation `r = L W L^-1` against the axial moment vectors `moments` (one per atom):
/// `Some(false)` if the unitary `(det R) R` maps `m_a` onto `m[s(a)]`, `Some(true)` if the
/// anti-unitary `-(det R) R` does, `None` if neither preserves `(species, moments)`.
fn classify_axial(
    r: &Matrix3<f64>,
    image: &[usize],
    species: &[u32],
    moments: &[[f64; 3]],
    tolerance: f64,
) -> Option<bool> {
    for (a, &b) in image.iter().enumerate() {
        if species[b] != species[a] {
            return None;
        }
    }
    if moments
        .iter()
        .all(|m| Vector3::from(*m).norm() <= tolerance)
    {
        return None;
    }
    // The axial image of a moment: `(det R) R m`.
    let axial = r * r.determinant();
    let preserves = |sign: f64| {
        image.iter().enumerate().all(|(a, &b)| {
            (Vector3::from(moments[b]) - axial * Vector3::from(moments[a]) * sign).norm()
                <= tolerance
        })
    };
    if preserves(1.) {
        return Some(false);
    }
    preserves(-1.).then_some(true)
}
