//! The exact point group of a molecule: its operations in a canonical order, the multiplication
//! table, the inverses and the conjugacy classes, and the Abelian subgroups of exponent two (the
//! maximal subgroups that are products of independent half turns and mirrors) in which the
//! orbitals of [`super::irreps`] carry their signatures.
//!
//! The operations of a finite molecule are the ones [`mandacaru_math::symmetry::operations`]
//! finds. A linear molecule (and an atom) has a continuous group that no finite list holds, and
//! the rotations that function samples (odd fold, so no half turn about the axis) are not a group;
//! the group built here is instead the exact finite subgroup `C2v` (`D2h` with the inversion) that
//! every orbital's signature needs, written down from the axis alone, independent of the angular
//! momenta of the basis. [`PointGroup::continuous`] says so.
//!
//! A product of two operations that matches none of the group's operations at the matrix
//! tolerance of the geometry is not a group: [`PointGroup::of`] raises, naming the pair, and never
//! returns a partial table.
use super::symmetry::{
    has_inversion, image_atoms, matrix_tolerance, FoundOperations, ATOM_GROUP, ATOM_MATCH_TOLERANCE,
};
use crate::real::MolecularReal;
use mandacaru_math::symmetry::product_table;
use mandacaru_math::{Error, Result};
use mandacaru_periodic::point_group::PointGroup as AtomGroup;
use nalgebra::{Matrix3, Vector3};
use std::collections::BTreeSet;

/// The point group of a geometry, as orthogonal matrices acting on the points about
/// [`Self::center`].
///
/// The group is found once, on the geometry (positions in float64, an outside interface), as a
/// `PointGroup<f64>`; [`Self::narrowed`] gives the same group with its center, operations and
/// margin in the scalar `R` of a calculation, so the sample points of the representations move in
/// the arithmetic they are used in. The table, the inverses and the classes are indices.
#[derive(Clone, Debug)]
pub struct PointGroup<R = f64> {
    /// The center the operations act about (the charge-weighted mean of the atoms, bohr).
    pub center: Vector3<R>,
    /// The operations, the identity first, then in canonical order: proper rotations before
    /// improper ones, the larger trace first, then the sign-fixed axis, then the angle.
    pub operations: Vec<Matrix3<R>>,
    /// `table[a][b]` is the index of `operations[a] * operations[b]`.
    pub table: Vec<Vec<usize>>,
    /// `inverse[a]` is the index of the inverse of operation `a`.
    pub inverse: Vec<usize>,
    /// The conjugacy classes, each as its ascending operation indices, ordered by their first.
    pub classes: Vec<Vec<usize>>,
    /// The Schoenflies label (`"D*h"` and `"C*v"` for a linear molecule, `"K_h"` for an atom).
    pub label: String,
    /// Whether the true group is continuous (a linear molecule or an atom), so that `operations`
    /// is the exact finite subgroup `C2v`, `D2h` with the inversion, in the frame of the axis.
    pub continuous: bool,
    /// The tolerance on the entries of an operation matrix with which products were matched.
    pub margin: R,
}

impl<R: MolecularReal> PointGroup<R> {
    /// This group (found on the geometry in float64) with its center and operations in `R`.
    /// The margin is the one the group was found at, raised to what `R` can resolve
    /// ([`MolecularReal::SYMMETRY_FLOOR`], zero for float64: the group is unchanged there).
    pub fn narrowed(group: &PointGroup<f64>) -> Self {
        Self {
            center: group.center.map(R::narrow),
            operations: group
                .operations
                .iter()
                .map(|operation| operation.map(R::narrow))
                .collect(),
            table: group.table.clone(),
            inverse: group.inverse.clone(),
            classes: group.classes.clone(),
            label: group.label.clone(),
            continuous: group.continuous,
            margin: R::constant(group.margin).larger(R::SYMMETRY_FLOOR),
        }
    }
}

/// An Abelian subgroup of exponent two of a [`PointGroup`]: every element is its own inverse, so
/// every element of a faithful orbital representation has the eigenvalues `+1` and `-1`.
#[derive(Clone, Debug)]
pub struct AbelianSubgroup {
    /// Indices into [`PointGroup::operations`], ascending (the identity first).
    pub elements: Vec<usize>,
    /// Independent generators, chosen greedily in the order of `elements`.
    pub generators: Vec<usize>,
    /// For each element (in the order of `elements`), the bit `j` is set when it contains the
    /// generator `j` once: the element is the product of the generators of the set bits.
    pub masks: Vec<u32>,
    /// Orthonormal, right-handed axes (the columns) in which every element is a diagonal matrix
    /// of signs: the common eigenvectors, as close to the lab axes as the subgroup allows.
    pub axes: Matrix3<f64>,
}

/// Rounds to a millionth: the canonical order is a sort on rounded keys, so that two operations
/// equal to roundoff keep their order.
fn micro(x: f64) -> i64 {
    (x * 1e6).round() as i64
}

/// The sort key of an operation: improper after proper, the larger trace of the rotation part
/// first, then its sign-fixed axis, then its angle.
fn canonical_key(r: &Matrix3<f64>) -> (u8, i64, [i64; 3], i64) {
    let improper = r.determinant() < 0.;
    let proper = if improper { -*r } else { *r };
    let trace = proper.trace();
    let skew = Vector3::new(
        proper[(2, 1)] - proper[(1, 2)],
        proper[(0, 2)] - proper[(2, 0)],
        proper[(1, 0)] - proper[(0, 1)],
    );
    let angle = (0.5 * skew.norm()).atan2(0.5 * (trace - 1.));
    let axis = if angle < 1e-6 {
        Vector3::zeros()
    } else if std::f64::consts::PI - angle < 1e-6 {
        // A half turn: `(P + 1) / 2 = n n^T`; the sign of `n` is not defined, so it is fixed.
        let outer = (proper + Matrix3::identity()) * 0.5;
        let mut column = 0;
        for c in 1..3 {
            if outer.column(c).norm() > outer.column(column).norm() + 1e-9 {
                column = c;
            }
        }
        let n = outer.column(column).normalize();
        match n.iter().find(|v| v.abs() > 1e-6) {
            Some(first) if *first < 0. => -n,
            _ => n,
        }
    } else {
        skew.normalize()
    };
    (
        u8::from(improper),
        -micro(trace),
        [micro(axis[0]), micro(axis[1]), micro(axis[2])],
        micro(angle),
    )
}

/// The exact finite subgroup of a linear arrangement along `axis`: the identity, the half turn
/// about the axis and the two mirrors containing it, with the inversion also the horizontal
/// mirror and the half turns about the two perpendicular directions. The first perpendicular
/// direction is `t = axis x e` with `e` the lab coordinate of least overlap with the axis (the
/// first on a tie), the second `u = axis x t`; the construction of
/// `linear_magnetic_candidates` in [`super::symmetry`].
fn axial_elements(axis: &Vector3<f64>, inversion: bool) -> Vec<Matrix3<f64>> {
    let coordinate = (0..3)
        .min_by(|&a, &b| axis[a].abs().total_cmp(&axis[b].abs()))
        .unwrap_or(0);
    let mut trial = Vector3::zeros();
    trial[coordinate] = 1.;
    let t = axis.cross(&trial).normalize();
    let u = axis.cross(&t);
    let identity = Matrix3::identity();
    let mirror = |n: &Vector3<f64>| identity - 2. * n * n.transpose();
    let half_turn = |n: &Vector3<f64>| 2. * n * n.transpose() - identity;
    let mut elements = vec![identity, half_turn(axis), mirror(&t), mirror(&u)];
    if inversion {
        elements.extend([-identity, mirror(axis), half_turn(&t), half_turn(&u)]);
    }
    elements
}

impl PointGroup {
    /// The group of the atoms at `positions_bohr` (atomic numbers `numbers`), found at
    /// `tolerance` bohr; `max_l` is the largest angular momentum of the basis (the finite search
    /// ignores it, and a linear molecule's exact subgroup does not depend on it).
    ///
    /// Raises [`Error::Unsupported`], naming the pair, when a product of two operations matches
    /// none of them, or when the operations found are tilted off a group by noise and closing them
    /// to one would take an atom off its image (`FoundOperations::resolved`, the label's
    /// `unresolved`): the operations found at this tolerance are not a group.
    pub fn of(
        positions_bohr: &[[f64; 3]],
        numbers: &[u8],
        tolerance: f64,
        max_l: usize,
    ) -> Result<Self> {
        // The one search of the operations, and the one place that says whether the group is
        // continuous. Only the linear and spherical cases differ below: the sampled operations
        // of a continuous group are not a group, so they are replaced by the exact subgroup.
        let found = FoundOperations::search(positions_bohr, numbers, tolerance, max_l)?;
        if !found.resolved {
            return Err(Error::Unsupported(format!(
                "the symmetry operations found at {tolerance} bohr are not a group: they close \
                 to one only by moving an atom of the molecule more than {tolerance} bohr off \
                 the atoms of its element"
            )));
        }
        let center = found.center;
        let extent = found.extent();
        let (label, _) = found.classify();
        let (operations, continuous, label) = if found.is_atom() {
            // An atom: the exact subgroup `D2h` in the lab axes.
            (
                axial_elements(&Vector3::z(), true),
                true,
                ATOM_GROUP.to_string(),
            )
        } else if found.is_linear() {
            let outer = found
                .centered
                .iter()
                .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
                .copied()
                .unwrap_or_else(Vector3::z);
            let inversion = has_inversion(&found.operations, matrix_tolerance(tolerance, extent));
            (axial_elements(&outer.normalize(), inversion), true, label)
        } else {
            (found.operations, false, label)
        };
        Self::from_operations(center, operations, label, continuous, tolerance, extent)
    }

    /// The symmetrizer of per-atom vectors (forces, steps) for the atoms at `positions_bohr`
    /// (atomic numbers `numbers`), the operations of this group with the atom each sends every
    /// atom to: the group of [`mandacaru_periodic::point_group::PointGroup`], the one owner of the
    /// projection `F_A = (1/|G|) sum_R R^T F_{g_R(A)}` (a crystal's forces go through it too).
    /// The atoms are matched at [`ATOM_MATCH_TOLERANCE`].
    ///
    /// Raises [`Error::Unsupported`] when an operation sends an atom onto no atom of its element,
    /// or two atoms onto one (the group does not permute these atoms), and when the group holds
    /// the identity alone (there is no symmetry to keep).
    pub fn projector(&self, positions_bohr: &[[f64; 3]], numbers: &[u8]) -> Result<AtomGroup> {
        let centered: Vec<Vector3<f64>> = positions_bohr
            .iter()
            .map(|p| Vector3::from(*p) - self.center)
            .collect();
        let mut maps = Vec::with_capacity(self.operations.len());
        for (index, r) in self.operations.iter().enumerate() {
            let map = image_atoms(&centered, numbers, r)
                .filter(|map| {
                    let mut seen = vec![false; map.len()];
                    map.iter().all(|&b| !std::mem::replace(&mut seen[b], true))
                })
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "operation {} (of {}) of the point group {} does not permute the atoms: \
                         it sends an atom onto no atom of its element within \
                         {ATOM_MATCH_TOLERANCE:.0e} bohr, or two atoms onto one",
                        index + 1,
                        self.operations.len(),
                        self.label
                    ))
                })?;
            maps.push(map);
        }
        AtomGroup::from_parts(self.operations.clone(), maps).nontrivial()
    }

    /// The group of the `operations` (orthogonal matrices acting about `center`, in any order),
    /// whose products are matched at the matrix tolerance of a geometry found at `tolerance`
    /// bohr that reaches `extent` bohr from its center. [`Self::of`] builds its group through
    /// here, so the refusals below are the ones it raises. The `label` and `continuous` are
    /// trusted from the caller: nothing here checks them against the operations.
    ///
    /// Raises [`Error::Unsupported`] when an operation is not orthogonal, when the list holds no
    /// identity, when a product of two operations matches none of them (naming the pair), or when
    /// an operation has no inverse. The orthogonality is checked first, so the index it names is
    /// the operation's place in the list given.
    pub fn from_operations(
        center: Vector3<f64>,
        mut operations: Vec<Matrix3<f64>>,
        label: String,
        continuous: bool,
        tolerance: f64,
        extent: f64,
    ) -> Result<Self> {
        let margin = matrix_tolerance(tolerance, extent);
        let n = operations.len();
        // Before the sort: the key reads an axis and an angle, which a non-rotation has none of,
        // and the index names the operation as the caller gave it.
        if let Some(index) = operations
            .iter()
            .position(|m| (m * m.transpose() - Matrix3::identity()).amax() > margin)
        {
            return Err(Error::Unsupported(format!(
                "the symmetry operations found at {tolerance} bohr are not a group: operation \
                 {index} (of {n}, in the order given) is not orthogonal within {margin:.3e}"
            )));
        }
        operations.sort_by_key(canonical_key);
        if operations
            .first()
            .is_none_or(|first| (first - Matrix3::identity()).amax() > margin)
        {
            return Err(Error::Unsupported(format!(
                "the symmetry operations found at {tolerance} bohr hold no identity: they are \
                 not a group"
            )));
        }
        let table = product_table(&operations, margin).map_err(|(a, b)| {
            Error::Unsupported(format!(
                "the symmetry operations found at {tolerance} bohr are not a group: the product \
                 of operation {a} and operation {b} (of {n}) matches none of them within \
                 {margin:.3e}"
            ))
        })?;
        let mut inverse = vec![0usize; n];
        for a in 0..n {
            inverse[a] = (0..n).find(|&b| table[a][b] == 0).ok_or_else(|| {
                Error::Unsupported(format!(
                    "the symmetry operations found at {tolerance} bohr are not a group: \
                     operation {a} has no inverse among them"
                ))
            })?;
        }
        let mut classes: Vec<Vec<usize>> = Vec::new();
        let mut seen = vec![false; n];
        for a in 0..n {
            if seen[a] {
                continue;
            }
            let mut class: Vec<usize> = (0..n)
                .map(|g| table[table[g][a]][inverse[g]])
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            class.sort_unstable();
            for &c in &class {
                seen[c] = true;
            }
            classes.push(class);
        }
        Ok(Self {
            center,
            operations,
            table,
            inverse,
            classes,
            label,
            continuous,
            margin,
        })
    }

    /// The maximal Abelian subgroups of exponent two, in a deterministic order: the larger order
    /// first, then the smaller sequence of canonical indices. They are found by adding to a
    /// subgroup the involutions that commute with all of it, and keeping the subgroups no other
    /// contains. A group with no involution has only the identity.
    pub fn abelian_subgroups(&self) -> Vec<AbelianSubgroup> {
        let n = self.operations.len();
        let involutions: Vec<usize> = (1..n).filter(|&a| self.table[a][a] == 0).collect();
        let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
        let mut stack = vec![vec![0usize]];
        while let Some(current) = stack.pop() {
            if !seen.insert(current.clone()) {
                continue;
            }
            for &c in &involutions {
                if current.contains(&c)
                    || current
                        .iter()
                        .any(|&h| self.table[h][c] != self.table[c][h])
                {
                    continue;
                }
                let mut next = current.clone();
                next.extend(current.iter().map(|&h| self.table[h][c]));
                next.sort_unstable();
                next.dedup();
                stack.push(next);
            }
        }
        let all: Vec<Vec<usize>> = seen.into_iter().collect();
        let mut maximal: Vec<Vec<usize>> = all
            .iter()
            .filter(|s| {
                !all.iter()
                    .any(|t| t.len() > s.len() && s.iter().all(|e| t.contains(e)))
            })
            .cloned()
            .collect();
        maximal.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        maximal
            .into_iter()
            .map(|elements| self.subgroup(elements))
            .collect()
    }

    /// The subgroup with the (ascending, identity-first) `elements`.
    fn subgroup(&self, elements: Vec<usize>) -> AbelianSubgroup {
        let mut generators: Vec<usize> = Vec::new();
        let mut span: Vec<(usize, u32)> = vec![(0, 0)];
        for &e in elements.iter().skip(1) {
            if span.iter().any(|&(s, _)| s == e) {
                continue;
            }
            let bit = 1u32 << generators.len();
            generators.push(e);
            let added: Vec<(usize, u32)> = span
                .iter()
                .map(|&(s, mask)| (self.table[s][e], mask | bit))
                .collect();
            span.extend(added);
        }
        let masks = elements
            .iter()
            .map(|e| {
                span.iter()
                    .find(|(s, _)| s == e)
                    .map_or(0, |&(_, mask)| mask)
            })
            .collect();
        let operations: Vec<Matrix3<f64>> = elements
            .iter()
            .skip(1)
            .map(|&e| self.operations[e])
            .collect();
        AbelianSubgroup {
            axes: joint_axes(&operations),
            elements,
            generators,
            masks,
        }
    }
}

/// The common eigenvectors of commuting symmetric involutions, as right-handed axes ordered by
/// the lab axis each is closest to, each with a positive component along it. Inside an eigenspace
/// of dimension two or three (a mirror's plane, the whole space of the identity or the inversion)
/// the vectors are the projections of the lab axes, in order of the largest projection, so a
/// subgroup whose operations are diagonal in the lab frame returns the identity matrix.
fn joint_axes(operations: &[Matrix3<f64>]) -> Matrix3<f64> {
    // Weights that are powers of two: a signed sum of distinct powers of two is an integer of
    // magnitude at least one, so two joint sign patterns (which differ in at least one sign, by
    // twice its weight at least) are two eigenvalues at least two apart. An exponent-two subgroup
    // of O(3) has at most seven elements besides the identity.
    let mut combination = Matrix3::zeros();
    for (k, r) in operations.iter().enumerate() {
        combination += r * f64::from(1u32 << k.min(7));
    }
    let combination = (combination + combination.transpose()) * 0.5;
    let eigen = combination.symmetric_eigen();
    // The Jacobi fallback of the check cannot fail on a 3 x 3 matrix of these integers.
    let (values, vectors) = mandacaru_math::linalg::verify_symmetric(
        nalgebra::DMatrix::from_column_slice(3, 3, combination.as_slice()),
        nalgebra::DVector::from_column_slice(eigen.eigenvalues.as_slice()),
        nalgebra::DMatrix::from_column_slice(3, 3, eigen.eigenvectors.as_slice()),
    )
    .expect("a 3 x 3 symmetric matrix has an accurate eigen decomposition");
    let eigen = nalgebra::SymmetricEigen {
        eigenvalues: Vector3::from_column_slice(values.as_slice()),
        eigenvectors: Matrix3::from_column_slice(vectors.as_slice()),
    };
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
    // Two sign patterns are at least 2 apart (above), far above this gap.
    const SAME_PATTERN: f64 = 0.1;
    let mut spaces: Vec<Vec<Vector3<f64>>> = Vec::new();
    let mut last = f64::NAN;
    for &i in &order {
        let v: Vector3<f64> = eigen.eigenvectors.column(i).into_owned();
        match spaces.last_mut() {
            Some(space) if (eigen.eigenvalues[i] - last).abs() < SAME_PATTERN => space.push(v),
            _ => spaces.push(vec![v]),
        }
        last = eigen.eigenvalues[i];
    }
    let mut vectors: Vec<Vector3<f64>> = Vec::with_capacity(3);
    for space in &spaces {
        let projector = space
            .iter()
            .fold(Matrix3::zeros(), |p, v| p + v * v.transpose());
        let mut chosen: Vec<Vector3<f64>> = Vec::with_capacity(space.len());
        for _ in 0..space.len() {
            let mut best = Vector3::zeros();
            for axis in 0..3 {
                let mut e = Vector3::zeros();
                e[axis] = 1.;
                let mut w = projector * e;
                for c in &chosen {
                    w -= c * c.dot(&w);
                }
                if w.norm() > best.norm() + 1e-9 {
                    best = w;
                }
            }
            chosen.push(best.normalize());
        }
        vectors.extend(chosen);
    }
    let mut columns = [Vector3::zeros(); 3];
    for slot in 0..3 {
        let mut pick = 0;
        for k in 1..vectors.len() {
            if vectors[k][slot].abs() > vectors[pick][slot].abs() + 1e-9 {
                pick = k;
            }
        }
        let mut v = vectors.remove(pick);
        if v[slot] < 0. {
            v = -v;
        }
        columns[slot] = v;
    }
    let mut axes = Matrix3::from_columns(&columns);
    if axes.determinant() < 0. {
        axes.set_column(2, &(-columns[2]));
    }
    axes
}

impl AbelianSubgroup {
    /// The number of elements, `2^generators`.
    pub fn order(&self) -> usize {
        self.elements.len()
    }

    /// The character of element `position` (in `elements`) in the one-dimensional representation
    /// `signature`: bit `j` of `signature` set means the generator `j` has the character `-1`.
    pub fn sign(&self, position: usize, signature: usize) -> i8 {
        if (self.masks[position] as usize & signature).count_ones() % 2 == 0 {
            1
        } else {
            -1
        }
    }

    /// How many times each of the `2^k` one-dimensional representations occurs in a
    /// representation of the whole group whose character is `characters` (one value per group
    /// operation): `(1/|A|) sum_g s(g) chi(g)`, indexed by the signature.
    pub fn multiplicities(&self, characters: &[f64]) -> Vec<f64> {
        (0..1usize << self.generators.len())
            .map(|signature| {
                self.elements
                    .iter()
                    .enumerate()
                    .map(|(position, &e)| f64::from(self.sign(position, signature)) * characters[e])
                    .sum::<f64>()
                    / self.elements.len() as f64
            })
            .collect()
    }

    /// How badly the subgroup resolves the multiplets whose characters are `multiplets` (one
    /// vector per multiplet, one value per group operation): `(not_integer, shared)`, where
    /// `not_integer` counts the multiplets whose multiplicities are not non-negative integers
    /// (within [`DECOMPOSITION_TOLERANCE`]) and `shared` is the number of orbitals that share a
    /// signature with another of the same multiplet: `sum (multiplicity - 1)` over the
    /// signatures that occur more than once. Smaller is better, the first entry first.
    pub fn resolution_cost(&self, multiplets: &[Vec<f64>]) -> (usize, usize) {
        let mut not_integer = 0;
        let mut shared = 0;
        for characters in multiplets {
            let multiplicities = self.multiplicities(characters);
            if multiplicities
                .iter()
                .any(|x| (x - x.round()).abs() > DECOMPOSITION_TOLERANCE || x.round() < 0.)
            {
                not_integer += 1;
                continue;
            }
            shared += multiplicities
                .iter()
                .map(|x| (x.round() as usize).saturating_sub(1))
                .sum::<usize>();
        }
        (not_integer, shared)
    }
}

/// The position in `subgroups` (as [`PointGroup::abelian_subgroups`] returns them) of the one that
/// resolves the `multiplets` (one character vector per multiplet, a value per group operation)
/// best: the fewest multiplets with a multiplicity that is not an integer, then the fewest
/// orbitals sharing a multiplet and a signature ([`AbelianSubgroup::resolution_cost`]), then the
/// larger order, then the earlier position (the smaller sequence of canonical indices). The one
/// rule the orbitals ([`super::irreps`]) and the geometry-level tests choose a subgroup by.
pub fn best_subgroup(subgroups: &[AbelianSubgroup], multiplets: &[Vec<f64>]) -> Option<usize> {
    subgroups
        .iter()
        .enumerate()
        .min_by_key(|(position, subgroup)| {
            let (not_integer, shared) = subgroup.resolution_cost(multiplets);
            (
                not_integer,
                shared,
                std::cmp::Reverse(subgroup.order()),
                *position,
            )
        })
        .map(|(position, _)| position)
}

/// The tolerance within which a multiplicity of a decomposition by traces must be an integer: the
/// traces are sums over orbitals of matrix elements that are exact for a symmetric geometry, and
/// carry the sampling error of the representations for one that is symmetric to a tolerance.
pub const DECOMPOSITION_TOLERANCE: f64 = 1e-3;
