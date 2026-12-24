//! The point-group irreps of molecular orbitals: which one-dimensional representation of an
//! Abelian subgroup of the molecule's point group each orbital carries, and how each multiplet
//! (the sets of [`super::symmetry::OrbitalSymmetry`]) decomposes into them.
//!
//! The molecule's point group ([`super::point_group::PointGroup`]) is not Abelian in general, and
//! a degenerate multiplet is not an eigenvector of its non-Abelian elements. The orbitals are
//! therefore labeled in a maximal subgroup of exponent two (`D2h`, `C2v`, `D2`, `C2h`, `Cs`,
//! `Ci`, `C2` or `C1`), whose irreps are all one-dimensional and whose elements are diagonal sign
//! matrices in the subgroup's own axes. Two things are separate, on purpose:
//!
//! * the **decomposition** of a multiplet is computed from the traces of its representation
//!   matrices alone (the number of times each signature occurs), and holds for any frame of the
//!   multiplet's orbitals;
//! * the **signature** of one orbital exists only when that orbital is an eigenvector of every
//!   generator within [`SIGNATURE_TOLERANCE`], that is only in a frame adapted to the subgroup.
//!   An orbital that is not (an arbitrary rotation inside a degenerate multiplet, a molecule
//!   symmetric only to a tolerance) has none, and its label shows the multiplet's dimension and
//!   characters instead.
//!
//! Which maximal subgroup is chosen is one rule, shared with the geometry tests: the one that
//! leaves the fewest orbitals sharing both a multiplet and a signature
//! ([`AbelianSubgroup::resolution_cost`]), then the larger, then the one with the smaller sequence
//! of canonical operation indices. Conjugate subgroups may swap which of two signatures an orbital
//! gets; the multiset of a multiplet's signatures is the same. The full Mulliken names of the
//! non-Abelian irreps are not produced here.
use super::point_group::{best_subgroup, AbelianSubgroup, PointGroup};
use super::real::MolecularReal;
use super::symmetry::{
    ao_representations, ao_representations_of, finalize_orbital_symmetry, OrbitalSymmetry,
    ORBITAL_TOLERANCE,
};
use super::transform::Model;
use super::MolecularIntegrals;
use mandacaru_algebra::{CrystalPointSymmetry, IrrepBlocks, PointGroupKind};
use mandacaru_math::{product, raised_tolerance, Error, Result, C64};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;

/// The largest norm of `U_g c - s c` (for the generator `g` and a sign `s`) at which an orbital
/// `c` is an eigenvector of `g`, and has a signature.
pub const SIGNATURE_TOLERANCE: f64 = 1e-6;

/// The largest difference of two levels (Hartree) of orbitals that are one degenerate multiplet
/// [`OrbitalIrreps::adapted_frames`] turns into each other.
pub const DEGENERATE_LEVELS: f64 = 1e-7;

/// The largest [`OrbitalIrreps::violation`] at which the irreps select the elements of the
/// two-body tensor ([`OrbitalIrreps::blocks`]). The signature tolerance above is looser: an orbital
/// that is an eigenvector to 1e-6 labels a pair a pruned excitation may use, but a tensor that
/// leaves out the elements of unequal irreps must have none of them above the noise.
pub const BLOCK_VIOLATION: f64 = 1e-8;

/// The signs of an orbital under the generators of the subgroup, in order of the generators.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Signature(pub Vec<i8>);

impl Signature {
    /// The signature whose bit `j` set means the generator `j` has the sign `-1`.
    fn from_bits(bits: usize, generators: usize) -> Self {
        Self(
            (0..generators)
                .map(|j| if bits >> j & 1 == 1 { -1 } else { 1 })
                .collect(),
        )
    }

    /// The bits of the signature: bit `j` is set when the generator `j` has the sign `-1`; the
    /// irrep of a product of orbitals is the XOR of their bits.
    pub fn bits(&self) -> usize {
        self.0
            .iter()
            .enumerate()
            .filter(|(_, &s)| s < 0)
            .map(|(j, _)| 1 << j)
            .sum()
    }
}

/// The irreps of the orbitals of a molecule in an Abelian subgroup of its point group. Orbital
/// indices are those of the orbital basis the representations were built on (the source orbitals
/// of the selection, as [`OrbitalSymmetry::sets`]).
#[derive(Clone, Debug)]
pub struct OrbitalIrreps {
    /// The Schoenflies label of the molecule's point group.
    pub group: String,
    /// The type of the chosen subgroup (`"C2v"`, `"D2h"`, ...), empty when unavailable.
    pub subgroup: String,
    /// The names of the generators (`"C2_z"`, `"i"`, ...).
    pub generators: Vec<String>,
    /// The names of every element of the subgroup, in the order of the character table.
    pub elements: Vec<String>,
    /// The order of the subgroup, `2^generators`; zero when unavailable.
    pub order: usize,
    /// The multiplets of [`OrbitalSymmetry::sets`] this decomposes.
    pub sets: Vec<Vec<usize>>,
    /// Per multiplet, the signatures that occur and how often, from the traces alone. Empty for a
    /// multiplet whose multiplicities are not non-negative integers: not adapted.
    pub decomposition: Vec<Vec<(Signature, usize)>>,
    /// Per orbital, its signature when it is an eigenvector of every generator within
    /// [`SIGNATURE_TOLERANCE`].
    pub orbital: Vec<Option<Signature>>,
    /// Per orbital, the name of its irrep, or the dimension and class characters of its
    /// multiplet when it has no signature.
    pub labels: Vec<String>,
    /// The name of the irrep of each of the `2^generators` signatures, by signature bits.
    pub irrep_names: Vec<String>,
    /// The largest of the unitarity defect `|U U^+ - 1|` of a subgroup element and the weight
    /// that an element moves an orbital out of its multiplet. Zero for an exact symmetry.
    pub violation: f64,
    /// The axes of the subgroup (the columns): its elements are diagonal sign matrices in them.
    pub axes: Matrix3<f64>,
    /// The center the operations act about (bohr).
    pub center: Vector3<f64>,
    /// The matrices of the generators.
    pub generator_operations: Vec<Matrix3<f64>>,
    /// Why there are no irreps, for a molecule whose symmetry operations are not a group.
    pub reason: Option<String>,
    /// Per generator, whether its lift to spinors squares to `-1` (a half turn or a mirror: its
    /// characters on a spinor are `+-i`, and the sign of a [`Signature`] is the sign of the
    /// imaginary part). Empty for a spin-free molecule, whose characters are the signs themselves.
    pub double_valued: Vec<bool>,
    /// Whether these are the irreps of spinors: the signatures were found in a spinor frame
    /// (columns over the `2m` spin-blocked Loewdin functions, the reference's own columns turned
    /// inside each exactly degenerate cluster into eigenvectors of the generators), which the
    /// builder returns beside the record in the scalar of the calculation. `false` for a
    /// spin-free molecule.
    pub spinors: bool,
}

/// The kind of a subgroup element, from its diagonal in the subgroup's axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Identity,
    Inversion,
    /// A half turn about the axis (column) of the index.
    Rotation(usize),
    /// A mirror whose normal is the axis (column) of the index.
    Mirror(usize),
}

fn kind_of(r: &Matrix3<f64>, axes: &Matrix3<f64>) -> Kind {
    let d = axes.transpose() * r * axes;
    let positive: Vec<bool> = (0..3).map(|c| d[(c, c)] > 0.).collect();
    match positive.iter().filter(|&&p| p).count() {
        3 => Kind::Identity,
        0 => Kind::Inversion,
        1 => Kind::Rotation(positive.iter().position(|&p| p).unwrap_or(0)),
        _ => Kind::Mirror(positive.iter().position(|&p| !p).unwrap_or(0)),
    }
}

/// A character table of an Abelian subgroup of exponent two: the names of its elements in order
/// and the irreps, each with the character of every element.
struct Table {
    subgroup: &'static str,
    elements: &'static [&'static str],
    irreps: &'static [(&'static str, &'static [i8])],
}

const TABLES: [Table; 8] = [
    Table {
        subgroup: "D2h",
        elements: &[
            "E", "C2_z", "C2_y", "C2_x", "i", "sigma_xy", "sigma_xz", "sigma_yz",
        ],
        irreps: &[
            ("Ag", &[1, 1, 1, 1, 1, 1, 1, 1]),
            ("B1g", &[1, 1, -1, -1, 1, 1, -1, -1]),
            ("B2g", &[1, -1, 1, -1, 1, -1, 1, -1]),
            ("B3g", &[1, -1, -1, 1, 1, -1, -1, 1]),
            ("Au", &[1, 1, 1, 1, -1, -1, -1, -1]),
            ("B1u", &[1, 1, -1, -1, -1, -1, 1, 1]),
            ("B2u", &[1, -1, 1, -1, -1, 1, -1, 1]),
            ("B3u", &[1, -1, -1, 1, -1, 1, 1, -1]),
        ],
    },
    Table {
        subgroup: "C2v",
        elements: &["E", "C2", "sigma_xz", "sigma_yz"],
        irreps: &[
            ("A1", &[1, 1, 1, 1]),
            ("A2", &[1, 1, -1, -1]),
            ("B1", &[1, -1, 1, -1]),
            ("B2", &[1, -1, -1, 1]),
        ],
    },
    Table {
        subgroup: "D2",
        elements: &["E", "C2_z", "C2_y", "C2_x"],
        irreps: &[
            ("A", &[1, 1, 1, 1]),
            ("B1", &[1, 1, -1, -1]),
            ("B2", &[1, -1, 1, -1]),
            ("B3", &[1, -1, -1, 1]),
        ],
    },
    Table {
        subgroup: "C2h",
        elements: &["E", "C2", "i", "sigma_h"],
        irreps: &[
            ("Ag", &[1, 1, 1, 1]),
            ("Bg", &[1, -1, 1, -1]),
            ("Au", &[1, 1, -1, -1]),
            ("Bu", &[1, -1, -1, 1]),
        ],
    },
    Table {
        subgroup: "Cs",
        elements: &["E", "sigma"],
        irreps: &[("A'", &[1, 1]), ("A''", &[1, -1])],
    },
    Table {
        subgroup: "Ci",
        elements: &["E", "i"],
        irreps: &[("Ag", &[1, 1]), ("Au", &[1, -1])],
    },
    Table {
        subgroup: "C2",
        elements: &["E", "C2"],
        irreps: &[("A", &[1, 1]), ("B", &[1, -1])],
    },
    Table {
        subgroup: "C1",
        elements: &["E"],
        irreps: &[("A", &[1])],
    },
];

/// The type of the subgroup with these `kinds` of elements.
fn subgroup_type(kinds: &[Kind]) -> &'static str {
    let rotations = kinds
        .iter()
        .filter(|k| matches!(k, Kind::Rotation(_)))
        .count();
    let mirrors = kinds
        .iter()
        .filter(|k| matches!(k, Kind::Mirror(_)))
        .count();
    let inversion = kinds.contains(&Kind::Inversion);
    match (kinds.len(), inversion, rotations, mirrors) {
        (8, ..) => "D2h",
        (4, true, ..) => "C2h",
        (4, false, 1, 2) => "C2v",
        (4, false, ..) => "D2",
        (2, true, ..) => "Ci",
        (2, false, 1, _) => "C2",
        (2, false, ..) => "Cs",
        _ => "C1",
    }
}

/// The name of an element of a subgroup of the type `subgroup`; `rotation` is the axis (column)
/// of the subgroup's one half turn when it has exactly one (`C2v`, `C2h`, `C2`).
fn element_name(kind: Kind, subgroup: &str, rotation: Option<usize>) -> String {
    const AXIS: [&str; 3] = ["x", "y", "z"];
    const PLANE: [&str; 3] = ["yz", "xz", "xy"];
    match (kind, subgroup) {
        (Kind::Identity, _) => "E".into(),
        (Kind::Inversion, _) => "i".into(),
        (Kind::Rotation(c), "D2h" | "D2") => format!("C2_{}", AXIS[c]),
        (Kind::Mirror(c), "D2h") => format!("sigma_{}", PLANE[c]),
        (Kind::Rotation(_), _) => "C2".into(),
        (Kind::Mirror(_), "C2h") => "sigma_h".into(),
        (Kind::Mirror(c), "C2v") => {
            // The in-plane axes in ascending order are the roles `x` and `y`; a mirror is named
            // for the role it contains: `sigma_xz` has the normal of the second one.
            let axis = rotation.unwrap_or(2);
            let (p, q) = match axis {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            if c == q {
                "sigma_xz".into()
            } else {
                debug_assert_eq!(c, p);
                "sigma_yz".into()
            }
        }
        (Kind::Mirror(_), _) => "sigma".into(),
    }
}

/// The class characters of a multiplet, for the label of an orbital with no signature.
fn multiplet_label(dimension: usize, characters: &[f64], classes: &[Vec<usize>]) -> String {
    let text: Vec<String> = classes
        .iter()
        .map(|class| {
            let x = characters[class[0]];
            if (x - x.round()).abs() < 1e-3 {
                format!("{}", x.round() as i64)
            } else {
                format!("{x:.2}")
            }
        })
        .collect();
    format!("{dimension}-fold ({})", text.join(", "))
}

/// The point group of the molecule of `integrals` at [`ORBITAL_TOLERANCE`], or the reason its
/// symmetry operations are not a group (the one detection [`OrbitalIrreps::of_molecule`] and
/// [`OrbitalIrreps::of_frames`] share); any other failure is an error.
pub(crate) fn detect_group<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<std::result::Result<PointGroup, String>> {
    let max_l = integrals
        .basis
        .orbitals
        .iter()
        .map(|orbital| orbital.l)
        .max()
        .unwrap_or(0);
    match PointGroup::of(
        integrals.geometry.positions(),
        integrals.geometry.numbers(),
        ORBITAL_TOLERANCE,
        max_l,
    ) {
        Ok(group) => Ok(Ok(group)),
        Err(Error::Unsupported(reason)) => Ok(Err(reason)),
        Err(error) => Err(error),
    }
}

impl OrbitalIrreps {
    /// The irreps of the orbitals whose representation matrices are `reps` (one per operation of
    /// `group`, in its order), over the multiplets of `sym`.
    pub fn new<R: MolecularReal>(
        sym: &OrbitalSymmetry,
        group: &PointGroup,
        reps: &[DMatrix<Complex<R>>],
    ) -> Result<Self> {
        let n = group.operations.len();
        let m = reps.first().map_or(0, |u| u.nrows());
        if reps.len() != n
            || reps.iter().any(|u| u.nrows() != m || u.ncols() != m)
            || sym.sets.iter().flatten().any(|&p| p >= m)
        {
            return Err(Error::Invalid(
                "the representation matrices must be square, one per operation of the group, and \
                 cover every orbital of the multiplets"
                    .into(),
            ));
        }
        let characters: Vec<Vec<f64>> = sym
            .sets
            .iter()
            .map(|set| {
                reps.iter()
                    .map(|u| set.iter().map(|&p| u[(p, p)].re).sum::<R>().report())
                    .collect()
            })
            .collect();
        let candidates = group.abelian_subgroups();
        let chosen = best_subgroup(&candidates, &characters)
            .map(|position| &candidates[position])
            .ok_or_else(|| Error::Invalid("a point group has no Abelian subgroup".into()))?;
        Self::in_subgroup(sym, group, reps, chosen, &characters)
    }

    /// [`Self::new`] in the given `subgroup`.
    fn in_subgroup<R: MolecularReal>(
        sym: &OrbitalSymmetry,
        group: &PointGroup,
        reps: &[DMatrix<Complex<R>>],
        subgroup: &AbelianSubgroup,
        characters: &[Vec<f64>],
    ) -> Result<Self> {
        let m = reps[0].nrows();
        let k = subgroup.generators.len();
        let kinds: Vec<Kind> = subgroup
            .elements
            .iter()
            .map(|&e| kind_of(&group.operations[e], &subgroup.axes))
            .collect();
        let type_name = subgroup_type(&kinds);
        let rotation = kinds.iter().find_map(|kind| match kind {
            Kind::Rotation(c)
                if kinds
                    .iter()
                    .filter(|x| matches!(x, Kind::Rotation(_)))
                    .count()
                    == 1 =>
            {
                Some(*c)
            }
            _ => None,
        });
        let names: Vec<String> = kinds
            .iter()
            .map(|&kind| element_name(kind, type_name, rotation))
            .collect();
        let table = TABLES
            .iter()
            .find(|t| t.subgroup == type_name)
            .ok_or_else(|| Error::Invalid(format!("no character table for {type_name}")))?;
        // The name of each signature: the table's irrep whose characters equal the signature's
        // on the named elements.
        let irrep_names: Vec<String> = (0..1usize << k)
            .map(|signature| {
                let character = |name: &str| {
                    names
                        .iter()
                        .position(|n| n == name)
                        .map(|position| subgroup.sign(position, signature))
                };
                table
                    .irreps
                    .iter()
                    .find(|(_, row)| {
                        table
                            .elements
                            .iter()
                            .zip(row.iter())
                            .all(|(name, &x)| character(name) == Some(x))
                    })
                    .map_or("?".to_string(), |(label, _)| (*label).to_string())
            })
            .collect();
        let decomposition: Vec<Vec<(Signature, usize)>> = characters
            .iter()
            .map(|chi| {
                let multiplicities = subgroup.multiplicities(chi);
                if multiplicities.iter().any(|x| {
                    (x - x.round()).abs() > super::point_group::DECOMPOSITION_TOLERANCE
                        || x.round() < 0.
                }) {
                    return Vec::new();
                }
                multiplicities
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| x.round() >= 1.)
                    .map(|(bits, x)| (Signature::from_bits(bits, k), x.round() as usize))
                    .collect()
            })
            .collect();
        let mut orbital = Vec::with_capacity(m);
        for p in 0..m {
            let mut bits = 0usize;
            let mut has = true;
            for (j, &g) in subgroup.generators.iter().enumerate() {
                let u = &reps[g];
                let negative = !(u[(p, p)].re >= R::ZERO);
                let sign = if negative { -R::ONE } else { R::ONE };
                let defect = (0..m)
                    .map(|q| {
                        let expected = if q == p { sign } else { R::ZERO };
                        let gap = u[(q, p)] - Complex::new(expected, R::ZERO);
                        gap.re * gap.re + gap.im * gap.im
                    })
                    .sum::<R>()
                    .root();
                if defect > raised_tolerance::<R>(SIGNATURE_TOLERANCE, 256) {
                    has = false;
                    break;
                }
                if negative {
                    bits |= 1 << j;
                }
            }
            orbital.push(has.then(|| Signature::from_bits(bits, k)));
        }
        let mut set_of = vec![usize::MAX; m];
        for (s, set) in sym.sets.iter().enumerate() {
            for &p in set {
                set_of[p] = s;
            }
        }
        let labels = (0..m)
            .map(|p| match &orbital[p] {
                Some(signature) => irrep_names[signature.bits()].clone(),
                None => match set_of[p] {
                    usize::MAX => "?".to_string(),
                    s => multiplet_label(sym.sets[s].len(), &characters[s], &group.classes),
                },
            })
            .collect();
        let mut violation = 0f64;
        let modulus = |v: &Complex<R>| v.re.hyp(v.im).report();
        for &e in &subgroup.elements {
            let u = &reps[e];
            let defect = (u * u.adjoint() - DMatrix::<Complex<R>>::identity(m, m))
                .iter()
                .map(modulus)
                .fold(0., f64::max);
            violation = violation.max(defect);
            for p in 0..m {
                for q in 0..m {
                    if set_of[p] != set_of[q] {
                        violation = violation.max(modulus(&u[(q, p)]));
                    }
                }
            }
        }
        Ok(Self {
            group: group.label.clone(),
            subgroup: type_name.to_string(),
            generators: subgroup
                .generators
                .iter()
                .map(|g| {
                    let position = subgroup.elements.iter().position(|e| e == g).unwrap_or(0);
                    names[position].clone()
                })
                .collect(),
            elements: table.elements.iter().map(|n| (*n).to_string()).collect(),
            order: subgroup.order(),
            sets: sym.sets.clone(),
            decomposition,
            orbital,
            labels,
            irrep_names,
            violation,
            axes: subgroup.axes,
            center: group.center,
            generator_operations: subgroup
                .generators
                .iter()
                .map(|&g| group.operations[g])
                .collect(),
            reason: None,
            double_valued: Vec::new(),
            spinors: false,
        })
    }

    /// The record of a molecule whose irreps are not available, with the reason.
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            group: String::new(),
            subgroup: String::new(),
            generators: Vec::new(),
            elements: Vec::new(),
            order: 0,
            sets: Vec::new(),
            decomposition: Vec::new(),
            orbital: Vec::new(),
            labels: Vec::new(),
            irrep_names: Vec::new(),
            violation: 0.,
            axes: Matrix3::identity(),
            center: Vector3::zeros(),
            generator_operations: Vec::new(),
            reason: Some(reason.into()),
            double_valued: Vec::new(),
            spinors: false,
        }
    }

    /// The irreps of the orbitals `reference.model_orbitals * rotation` of a molecule, or `None`
    /// for a periodic supercell (its space group is [`super::periodic::symmetry`]'s). A geometry
    /// whose symmetry operations are not a group at [`ORBITAL_TOLERANCE`] gives
    /// [`Self::unavailable`], carrying the reason; any other failure is an error.
    pub fn of_molecule<R: MolecularReal>(
        integrals: &MolecularIntegrals<R>,
        reference: &super::MeanField<R>,
        rotation: &DMatrix<Complex<R>>,
        sym: &OrbitalSymmetry,
    ) -> Result<Option<Self>> {
        if integrals.supercell.is_some() {
            return Ok(None);
        }
        let group = match detect_group(integrals)? {
            Ok(group) => group,
            Err(reason) => return Ok(Some(Self::unavailable(reason))),
        };
        // A second reservation, on purpose: the representations of `sym` were built over the
        // operations found for the orbital symmetry (a sampled list for a linear molecule) and
        // dropped after their characters were taken, so `sym` holds only the claim on the
        // budget, no matrices to reuse; the signatures need those of the exact group
        // (`group.operations`, in the canonical order, the finite subgroup of a linear molecule).
        // Open: `sym` still holds its own claim while this one is made, so the budget sees the
        // representations twice; a tight budget can refuse here a selection that fits without
        // irreps (the error propagates, by decision).
        let m = integrals.m();
        let _memory = integrals
            .context
            .reserve(product(&[group.operations.len(), m, m, 16])?)?;
        let sampler = ao_representations(integrals, reference, rotation)?;
        let center = group.center.map(R::constant);
        let reps: Vec<DMatrix<Complex<R>>> = group
            .operations
            .iter()
            .map(|operation| sampler.representation(&center, &operation.map(R::constant)))
            .collect();
        Ok(Some(Self::new(sym, &group, &reps)?))
    }

    /// The irreps of the orbitals of each of `frames` (orthonormal-frame orbital columns, such as
    /// the canonical orbitals of a response operator), all in one subgroup: the one that serves
    /// every frame's multiplets best ([`best_subgroup`] over all of them), so that a signature of
    /// one frame multiplies with a signature of another. `None` for a periodic supercell; a
    /// geometry whose operations are not a group gives [`Self::unavailable`] for every frame.
    pub(crate) fn of_frames<R: MolecularReal>(
        integrals: &MolecularIntegrals<R>,
        frames: &[&DMatrix<R>],
    ) -> Result<Option<Vec<Self>>> {
        if integrals.supercell.is_some() {
            return Ok(None);
        }
        let group = match detect_group(integrals)? {
            Ok(group) => group,
            Err(reason) => {
                return Ok(Some(
                    frames.iter().map(|_| Self::unavailable(&reason)).collect(),
                ))
            }
        };
        let m = integrals.m();
        let _memory = integrals.context.reserve(product(&[
            frames.len(),
            group.operations.len(),
            m,
            m,
            16,
        ])?)?;
        let lowdin = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
        let center = group.center.map(R::constant);
        let mut multiplets = Vec::with_capacity(frames.len());
        for frame in frames {
            let claim = integrals
                .context
                .reserve(product(&[group.operations.len(), m, m, 16])?)?;
            let sampler = ao_representations_of(
                integrals,
                &lowdin * frame.map(|v| Complex::new(v, R::ZERO)),
            )?;
            let reps: Vec<DMatrix<Complex<R>>> = group
                .operations
                .iter()
                .map(|operation| sampler.representation(&center, &operation.map(R::constant)))
                .collect();
            multiplets.push((finalize_orbital_symmetry(m, &reps, claim), reps));
        }
        let candidates = group.abelian_subgroups();
        let characters: Vec<Vec<f64>> = multiplets
            .iter()
            .flat_map(|(sym, _)| sym.characters.iter().cloned())
            .collect();
        let chosen = best_subgroup(&candidates, &characters)
            .map(|position| &candidates[position])
            .ok_or_else(|| Error::Invalid("a point group has no Abelian subgroup".into()))?;
        multiplets
            .iter()
            .map(|(sym, reps)| Self::in_subgroup(sym, &group, reps, chosen, &sym.characters))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// The orbitals `frames` (orthonormal-frame columns, ascending levels `levels` per frame)
    /// with every degenerate multiplet turned inside itself into the frame adapted to the
    /// subgroup [`Self::of_frames`] would choose for them: each orbital an eigenvector of the
    /// subgroup's generators, so with a signature, which a degenerate pair of a linear molecule
    /// does not have in the arbitrary frame of an eigensolver. A rotation inside levels equal to
    /// `DEGENERATE_LEVELS` changes no energy and no occupied or empty space. `None` when the
    /// molecule has no point group (a periodic supercell, a geometry whose operations are not a
    /// group) or no multiplet needed turning.
    pub(crate) fn adapted_frames<R: MolecularReal>(
        integrals: &MolecularIntegrals<R>,
        frames: &[(&DMatrix<R>, &[R])],
    ) -> Result<Option<Vec<DMatrix<R>>>> {
        if integrals.supercell.is_some() {
            return Ok(None);
        }
        let Ok(group) = detect_group(integrals)? else {
            return Ok(None);
        };
        let m = integrals.m();
        let _memory = integrals.context.reserve(product(&[
            frames.len(),
            group.operations.len(),
            m,
            m,
            16,
        ])?)?;
        let lowdin = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
        let center = group.center.map(R::constant);
        let mut multiplets = Vec::with_capacity(frames.len());
        for (frame, _) in frames {
            let claim = integrals
                .context
                .reserve(product(&[group.operations.len(), m, m, 16])?)?;
            let sampler = ao_representations_of(
                integrals,
                &lowdin * frame.map(|v| Complex::new(v, R::ZERO)),
            )?;
            let reps: Vec<DMatrix<Complex<R>>> = group
                .operations
                .iter()
                .map(|operation| sampler.representation(&center, &operation.map(R::constant)))
                .collect();
            multiplets.push((finalize_orbital_symmetry(m, &reps, claim), reps));
        }
        let candidates = group.abelian_subgroups();
        let characters: Vec<Vec<f64>> = multiplets
            .iter()
            .flat_map(|(sym, _)| sym.characters.iter().cloned())
            .collect();
        let Some(chosen) =
            best_subgroup(&candidates, &characters).map(|position| &candidates[position])
        else {
            return Ok(None);
        };
        let tolerance = raised_tolerance::<R>(DEGENERATE_LEVELS, 256);
        let mut turned = false;
        let mut out = Vec::with_capacity(frames.len());
        for ((frame, levels), (_, reps)) in frames.iter().zip(&multiplets) {
            let mut adapted = (*frame).clone();
            // Every orbital of one level is a candidate: a degenerate pair that an eigensolver
            // leaves a few degrees off the subgroup's axes is coupled by less than the
            // multiplet threshold (0.3) of the sampled representation, yet has no signature.
            let everything: Vec<usize> = (0..frame.ncols()).collect();
            for set in std::iter::once(&everything) {
                // Only orbitals of one level are turned into each other.
                let mut group_of_levels: Vec<Vec<usize>> = Vec::new();
                for &p in set {
                    match group_of_levels
                        .iter_mut()
                        .find(|g| (levels[g[0]] - levels[p]).mag() < tolerance)
                    {
                        Some(g) => g.push(p),
                        None => group_of_levels.push(vec![p]),
                    }
                }
                for members in group_of_levels.iter().filter(|g| g.len() > 1) {
                    let k = members.len();
                    let mut combined = DMatrix::<R>::zeros(k, k);
                    let mut weight = R::ONE;
                    for &g in &chosen.generators {
                        let u = &reps[g];
                        for (a, &p) in members.iter().enumerate() {
                            for (b, &q) in members.iter().enumerate() {
                                let symmetric = R::constant(0.5) * (u[(p, q)].re + u[(q, p)].re);
                                combined[(a, b)] += weight * symmetric;
                            }
                        }
                        weight *= R::constant(3.);
                    }
                    // A real symmetric matrix: real eigenvectors, whatever phase a complex
                    // eigensolver would give them.
                    let (_, vectors) = mandacaru_math::linalg::real_eigen(combined)?;
                    let block = DMatrix::from_fn(frame.nrows(), k, |row, a| {
                        (0..k)
                            .map(|b| frame[(row, members[b])] * vectors[(b, a)])
                            .sum::<R>()
                    });
                    for (a, &p) in members.iter().enumerate() {
                        adapted.set_column(p, &block.column(a));
                    }
                    turned = true;
                }
            }
            out.push(adapted);
        }
        Ok(turned.then_some(out))
    }

    /// The signature bits of the irrep of the product of orbitals `p` and `q` (the irrep of the
    /// excitation from one to the other), or `None` when either has no signature.
    pub(crate) fn product(&self, p: usize, q: usize) -> Option<usize> {
        let (a, b) = (
            self.orbital.get(p)?.as_ref()?,
            self.orbital.get(q)?.as_ref()?,
        );
        Some(a.bits() ^ b.bits())
    }

    /// The rule that selects the two-body tensor of the orbitals `active` (source orbital
    /// indices) by their irreps ([`IrrepBlocks`]: an element is allowed when the four labels
    /// multiply to the totally symmetric irrep), or the reason it cannot. It needs the group's
    /// operations to be unitary on the orbitals, and not to leak between multiplets, to
    /// [`BLOCK_VIOLATION`] ([`Self::violation`]), every active orbital to have a signature (a
    /// partial set never selects), and at least two irreps to occur (with one, every element is
    /// allowed). `violation` does not see an orbital's defect as an eigenvector of a generator
    /// inside a degenerate multiplet, which a signature holds only to [`SIGNATURE_TOLERANCE`]:
    /// whether the integrals really leave out nothing is measured on the tensor itself, by the
    /// build ([`super::two_body::SKIPPED_BOUND`]).
    pub fn blocks(&self, active: &[usize]) -> std::result::Result<IrrepBlocks, String> {
        if let Some(reason) = &self.reason {
            return Err(format!("the orbital irreps are unavailable ({reason})"));
        }
        if self.spinors {
            return Err(
                "the irreps are of spinors; the tensor of a spinor model is not blocked".into(),
            );
        }
        if self.violation > BLOCK_VIOLATION {
            return Err(format!(
                "the point group holds for the orbitals only to {:.1e}, above the {:.0e} an \
                 irrep selection needs",
                self.violation, BLOCK_VIOLATION
            ));
        }
        let mut labels = Vec::with_capacity(active.len());
        let mut unsigned = Vec::new();
        for &p in active {
            match self.orbital.get(p) {
                Some(Some(signature)) => labels.push(signature.bits()),
                _ => unsigned.push(p.to_string()),
            }
        }
        if !unsigned.is_empty() {
            return Err(format!(
                "source orbital(s) {} have no irrep signature: they are no eigenvectors of the \
                 point-group generators",
                unsigned.join(", ")
            ));
        }
        let rule = IrrepBlocks::new(labels, self.generators.len()).map_err(|e| e.to_string())?;
        if rule.occupied_irreps() < 2 {
            return Err("the active orbitals carry one irrep, so every element is allowed".into());
        }
        Ok(rule)
    }

    /// The signs of the generators on the orbitals `active` (source orbital indices) as the point
    /// characters of a quantum problem, or `None` for the causes [`Self::point_characters`]
    /// names. The quantum layer prunes the ADAPT pool with them (`ModelProblem::problem_with`).
    pub fn point_symmetry<R: MolecularReal>(
        &self,
        active: &[usize],
        model: &Model<R>,
    ) -> Result<Option<CrystalPointSymmetry>> {
        Ok(self.point_characters(active, model)?.ok())
    }

    /// The signs of the generators on the orbitals `active` (source orbital indices) as the point
    /// characters of a quantum problem, or the reason there are none: the irreps are
    /// unavailable, the irreps and the model disagree on spinors (or the model is a
    /// double-factorized spinor one), an active orbital has no signature (a partial label never
    /// prunes), no generator separates the orbitals, or the model's integrals do not conserve the
    /// generators that do. A row is the characters of one generator (the signs, or `+-i` for a
    /// spinor under a lifted half turn or mirror); a row that is constant, or the negative of an
    /// earlier one, is left out, and each
    /// kept row passes [`Model::conserves_point_characters`]. This is the one place the cause is
    /// decided; the run log quotes it.
    pub fn point_characters<R: MolecularReal>(
        &self,
        active: &[usize],
        model: &Model<R>,
    ) -> Result<std::result::Result<CrystalPointSymmetry, String>> {
        if let Some(reason) = &self.reason {
            return Ok(Err(format!(
                "the orbital irreps are unavailable ({reason})"
            )));
        }
        if model.spinor != self.spinors {
            return Ok(Err(if model.spinor {
                "the irreps are of a spin-free molecule, and the model is a spinor model".into()
            } else {
                "the irreps are of spinors, and the model is a spin-free one".into()
            }));
        }
        if model.spinor_factorized.is_some() {
            return Ok(Err(
                "a double-factorized spinor model holds no dense two-body tensor to test the \
                 characters on"
                    .into(),
            ));
        }
        let width = if model.spinor { 2 * model.m } else { model.m };
        if active.is_empty() || width != active.len() {
            return Ok(Err(
                "the orbitals the irreps were asked for are not the model's".into(),
            ));
        }
        let mut signatures = Vec::with_capacity(active.len());
        let mut unsigned = Vec::new();
        for &p in active {
            match self.orbital.get(p) {
                Some(Some(signature)) => signatures.push(signature),
                _ => unsigned.push(p.to_string()),
            }
        }
        if !unsigned.is_empty() {
            return Ok(Err(format!(
                "source orbital(s) {} have no irrep signature: they are no eigenvectors of the \
                 point-group generators, and a partial set of labels never prunes",
                unsigned.join(", ")
            )));
        }
        let mut labels: Vec<String> = Vec::new();
        let mut rows: Vec<Vec<C64>> = Vec::new();
        let mut broken: Vec<&str> = Vec::new();
        for (j, name) in self.generators.iter().enumerate() {
            // The character of a lifted half turn or mirror on a spinor is `+-i`; of every other
            // generator, `+-1`. The lift of `g` is fixed up to the central `-1`, which cancels in
            // every excitation (it creates as many spinors as it annihilates).
            let double = self.double_valued.get(j).copied().unwrap_or(false);
            let row: Vec<C64> = signatures
                .iter()
                .map(|s| {
                    let sign = f64::from(s.0[j]);
                    if double {
                        C64::new(0., sign)
                    } else {
                        C64::new(sign, 0.)
                    }
                })
                .collect();
            let constant = row.iter().all(|c| (c - row[0]).norm() < 1e-9);
            let repeats = rows.iter().any(|earlier| {
                earlier.iter().zip(&row).all(|(a, b)| (a - b).norm() < 1e-9)
                    || earlier.iter().zip(&row).all(|(a, b)| (a + b).norm() < 1e-9)
            });
            if constant || repeats {
                continue;
            }
            if !model.conserves_point_characters(&row) {
                broken.push(name);
                continue;
            }
            labels.push(name.clone());
            rows.push(row);
        }
        if rows.is_empty() {
            return Ok(Err(if broken.is_empty() {
                "no point-group generator separates the active orbitals".into()
            } else {
                format!(
                    "the model's integrals do not conserve the generator(s) {} to 1e-8",
                    broken.join(", ")
                )
            }));
        }
        Ok(Ok(
            CrystalPointSymmetry::new(labels, rows)?.with_kind(PointGroupKind::Molecule)
        ))
    }

    /// The text of the `orbital_irreps` key of the active-space block: the irreps of the orbitals
    /// `active`, in the order they first occur, with their counts, and the subgroup.
    pub fn summary(&self, active: &[usize]) -> String {
        if let Some(reason) = &self.reason {
            return format!("unavailable ({reason})");
        }
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for &p in active {
            let label = self.labels.get(p).map_or("?", String::as_str);
            match counts.iter_mut().find(|(l, _)| *l == label) {
                Some((_, count)) => *count += 1,
                None => counts.push((label, 1)),
            }
        }
        let text: Vec<String> = counts
            .iter()
            .map(|(label, count)| {
                if *count > 1 {
                    format!("{count} x {label}")
                } else {
                    (*label).to_string()
                }
            })
            .collect();
        format!(
            "{} (subgroup {}: {})",
            text.join(", "),
            self.subgroup,
            self.elements.join(", ")
        )
    }
}
