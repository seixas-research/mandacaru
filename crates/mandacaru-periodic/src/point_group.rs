//! The space-group operations a symmetry-reduced k mesh was built with, and the symmetrization
//! of the force and of the stress they require.
//!
//! A mesh reduced by the operations `{(W_s, t_s)}` (`x -> W x + t` in fractional coordinates of the
//! cell) holds one k-point per star, weighted by the star's size. The SCF symmetrizes the density
//! and the channel moments with the same operations, so every FIELD the engines read is already
//! symmetric; what is not is the k-sum of the matrix terms, which visited one point of every
//! star. The full-mesh sum is the group average of the reduced one:
//!
//! `F_A = (1/n) sum_s R_s^T F^red_{s(A)}`,  `g = (1/n) sum_s R_s g^red R_s^T`,
//!
//! with `R_s = L W_s L^{-1}` the Cartesian rotation (`L` the lattice, columns), `s(A)` the atom
//! the operation sends `A` to, and `g_ab = dF/d eps_ab` the strain derivative (a rank-2 tensor).
//! Every term of the engines' breakdowns is a k-sum of covariant contributions or an explicit
//! term of the symmetric fields, so each is averaged on its own and the totals stay sums of terms.
//!
//! The same average is the one projection of a per-atom vector onto the symmetric subspace for a
//! caller that holds a group of its own: a crystal's detected group ([`PointGroup::of_detection`])
//! or a group built from rotations and atom maps ([`PointGroup::from_parts`], which a molecule's
//! point group does). The symmetry-preserving constraint (forces, momenta and steps) is that
//! caller, and [`PointGroup::check_geometry`] says whether a geometry still holds the group.
//!
//! The operations come from the snapshot's `setup` block, written by the setup that reduced the
//! mesh. They are refused unless they reproduce what the snapshot already carries: an integer
//! `W` and an orthogonal `R`, atom maps that are permutations sending every atom onto an atom,
//! and, for every operation, the grid-node permutation the SCF symmetrizes the density with.
use super::invalid;
use crate::node_map::NodeMap;
use crate::space_group::{detect::Detection, Operations};
use mandacaru_math::{product, Context, Error, LengthUnit, Result};
use nalgebra::{Matrix3, Vector3};
use serde_json::Value;

/// Atoms are matched to the images of their positions to this distance (Bohr).
const ATOM_TOLERANCE: f64 = 1e-3;
/// `W N_i / N_j` is an integer matrix to this tolerance, the node shift `t N` to the next one.
const SCALE_TOLERANCE: f64 = 1e-9;
const SHIFT_TOLERANCE: f64 = 1e-6;
const ORTHOGONALITY: f64 = 1e-8;
/// The numbers of one operation held at a time while it is read (a rotation, a translation).
const SCRATCH_NUMBERS: usize = 16;

/// The kept operations of a reduced mesh: the Cartesian rotations and the atom each atom goes to.
#[derive(Clone, Debug, PartialEq)]
pub struct PointGroup {
    rotations: Vec<Matrix3<f64>>,
    atom_maps: Vec<Vec<usize>>,
}

/// The heap a group of `n` operations on `atoms` atoms takes: a `3 x 3` rotation, an atom map and
/// the vector headers of each.
pub fn bytes(n: usize, atoms: usize) -> Result<usize> {
    let per_operation = product(&[atoms, std::mem::size_of::<usize>()])?
        .checked_add(std::mem::size_of::<Matrix3<f64>>() + std::mem::size_of::<Vec<usize>>())
        .ok_or(Error::Overflow)?;
    product(&[n, per_operation])
}

fn count(value: &Value, what: &str) -> Result<usize> {
    value
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid(format!("the symmetry operations: {what} must be an index")))
}

fn numbers(value: &Value, n: usize, what: &str) -> Result<Vec<f64>> {
    let list = value
        .as_array()
        .filter(|a| a.len() == n)
        .ok_or_else(|| invalid(format!("the symmetry operations: {what} needs {n} numbers")))?;
    let mut out = Vec::with_capacity(n);
    for x in list {
        out.push(
            x.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
                invalid(format!("the symmetry operations: {what} must be finite"))
            })?,
        );
    }
    Ok(out)
}

impl PointGroup {
    /// Builds and checks the group of a snapshot.
    ///
    /// `operations` is the `operations` object of the `setup` block (`rotations`: `n x 9` integers,
    /// row-major `W`; `translations`: `n x 3`; `atom_maps`: `n` lists of one atom per atom).
    /// `lattice` holds the cell vectors as columns (Bohr), `centers` the atoms (Bohr),
    /// `permutations` the grid-node map of every operation the snapshot symmetrizes with.
    ///
    /// The group is reserved from `ctx` before anything is allocated (its own bytes, [`bytes`], and
    /// the scratch of the check) and the reservation ends when it returns: a holder of the group
    /// reserves [`bytes`] for as long as it keeps it. Every count is read from the lengths of the
    /// arrays the file holds, and equals the number of node permutations the snapshot carries.
    pub fn parse(
        ctx: &Context,
        operations: &Value,
        lattice: &Matrix3<f64>,
        centers: &[[f64; 3]],
        shape: [usize; 3],
        permutations: &[NodeMap],
    ) -> Result<Self> {
        let rotations = operations["rotations"]
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| invalid("the symmetry operations need their rotations"))?;
        let n = rotations.len();
        let translations = operations["translations"]
            .as_array()
            .filter(|a| a.len() == n)
            .ok_or_else(|| invalid("the symmetry operations need one translation each"))?;
        let maps = operations["atom_maps"]
            .as_array()
            .filter(|a| a.len() == n)
            .ok_or_else(|| invalid("the symmetry operations need one atom map each"))?;
        if permutations.len() != n {
            return Err(invalid(format!(
                "the setup block lists {n} symmetry operations, the snapshot symmetrizes with {}",
                permutations.len()
            )));
        }
        let inverse = lattice
            .try_inverse()
            .ok_or_else(|| invalid("the lattice must be nonsingular"))?;
        // Reserved before the first allocation: the group, then the fractional centers and the
        // visited flags of an atom map (per atom `3 f64` and one byte) and the few numbers an
        // operation is read into.
        let scratch = product(&[centers.len(), 3 * std::mem::size_of::<f64>() + 1])?
            .checked_add(SCRATCH_NUMBERS * std::mem::size_of::<f64>())
            .ok_or(Error::Overflow)?;
        let _memory = ctx.reserve(
            bytes(n, centers.len())?
                .checked_add(scratch)
                .ok_or(Error::Overflow)?,
        )?;
        let mut fractional: Vec<Vector3<f64>> = Vec::with_capacity(centers.len());
        fractional.extend(centers.iter().map(|c| inverse * Vector3::from(*c)));
        let (mut cartesian, mut atom_maps) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for s in 0..n {
            let w = numbers(&rotations[s], 9, "a rotation")?;
            let w = Matrix3::from_row_slice(&w);
            if w.iter().any(|x| (x - x.round()).abs() > SCALE_TOLERANCE) {
                return Err(invalid("a symmetry rotation is not an integer matrix"));
            }
            let t = numbers(&translations[s], 3, "a translation")?;
            let t = Vector3::new(t[0], t[1], t[2]);
            let r = lattice * w * inverse;
            if (r * r.transpose() - Matrix3::identity()).norm() > ORTHOGONALITY {
                return Err(invalid(
                    "a symmetry rotation is not orthogonal in the cell's Cartesian frame",
                ));
            }
            let entries = maps[s]
                .as_array()
                .filter(|a| a.len() == centers.len())
                .ok_or_else(|| invalid("an atom map needs one entry per atom"))?;
            let mut map: Vec<usize> = Vec::with_capacity(centers.len());
            for v in entries {
                map.push(count(v, "an atom map entry")?);
            }
            let mut seen = vec![false; centers.len()];
            for (a, &b) in map.iter().enumerate() {
                if b >= centers.len() || std::mem::replace(&mut seen[b], true) {
                    return Err(invalid("an atom map is not a permutation of the atoms"));
                }
                let image = w * fractional[a] + t - fractional[b];
                let image = image.map(|x| x - x.round());
                if (lattice * image).norm() > ATOM_TOLERANCE {
                    return Err(invalid(format!(
                        "operation {s} does not send atom {a} onto atom {b}"
                    )));
                }
            }
            // The permutation of the grid nodes the SCF averages the density with.
            let mut scale = [[0i64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let value = w[(i, j)] * shape[i] as f64 / shape[j] as f64;
                    if (value - value.round()).abs() > SCALE_TOLERANCE {
                        return Err(invalid(
                            "a symmetry rotation does not map the grid onto itself",
                        ));
                    }
                    scale[i][j] = value.round() as i64;
                }
            }
            let mut shift = [0i64; 3];
            for i in 0..3 {
                let value = t[i] * shape[i] as f64;
                if (value - value.round()).abs() > SHIFT_TOLERANCE {
                    return Err(invalid(
                        "a symmetry translation does not map the grid onto itself",
                    ));
                }
                shift[i] = value.round() as i64;
            }
            if permutations[s] != NodeMap::new(shape, scale, shift)? {
                return Err(invalid(format!(
                    "the node permutation of operation {s} is not the one its \
                     rotation and translation generate"
                )));
            }
            cartesian.push(r);
            atom_maps.push(map);
        }
        Ok(Self {
            rotations: cartesian,
            atom_maps,
        })
    }

    /// The number of operations.
    pub fn len(&self) -> usize {
        self.rotations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rotations.is_empty()
    }

    /// A group from Cartesian rotations and atom maps, unchecked: for the controls of the
    /// symmetrizer (a wrong atom map must be detectable).
    pub fn from_parts(rotations: Vec<Matrix3<f64>>, atom_maps: Vec<Vec<usize>>) -> Self {
        Self {
            rotations,
            atom_maps,
        }
    }

    pub fn rotations(&self) -> &[Matrix3<f64>] {
        &self.rotations
    }

    pub fn atom_maps(&self) -> &[Vec<usize>] {
        &self.atom_maps
    }

    /// The operations the entries of `kept` (indices into `operations`) name, as the Cartesian
    /// rotations `L W L^-1` of the lattice `lattice` (columns, bohr) and the atom each operation
    /// sends every atom to: the one place a detected group becomes a symmetrizer
    /// ([`crate::setup::symmetry::Symmetry::to_point_group`] and [`Self::of_detection`] read it).
    pub fn from_kept(
        lattice: &Matrix3<f64>,
        operations: &Operations,
        kept: impl IntoIterator<Item = usize>,
        n_atoms: usize,
    ) -> Result<Self> {
        let inverse = lattice
            .try_inverse()
            .ok_or_else(|| invalid("singular lattice in symmetry"))?;
        let (mut rotations, mut atom_maps) = (Vec::new(), Vec::new());
        for s in kept {
            rotations.push(lattice * operations.rotations[s].map(f64::from) * inverse);
            let mut map = vec![0; n_atoms];
            operations.atom_map(s, &mut map);
            atom_maps.push(map);
        }
        Ok(Self::from_parts(rotations, atom_maps))
    }

    /// The group of every operation a detection keeps (the magnetic group when the moments drop
    /// some), for the structure whose lattice is `lattice` (columns, bohr) and which holds
    /// `n_atoms` atoms. Refuses a group of the identity alone (see [`Self::nontrivial`]).
    pub fn of_detection(
        detection: &Detection,
        lattice: &Matrix3<f64>,
        n_atoms: usize,
    ) -> Result<Self> {
        Self::from_kept(
            lattice,
            &detection.operations,
            detection.kept().map(|(s, _)| s),
            n_atoms,
        )?
        .nontrivial()
    }

    /// The group itself, or [`Error::Unsupported`] when it holds the identity alone: there is
    /// nothing to project onto, and a caller that asked for a symmetry-preserving run must be
    /// told that the geometry has none rather than get a projection that does nothing.
    pub fn nontrivial(self) -> Result<Self> {
        if self.len() > 1 {
            return Ok(self);
        }
        Err(Error::Unsupported(
            "there is no symmetry to keep: the geometry holds only the identity at the detection \
             tolerance"
                .into(),
        ))
    }

    /// The number of atoms the operations permute.
    pub fn atoms(&self) -> usize {
        self.atom_maps.first().map_or(0, Vec::len)
    }

    /// The dimension of the symmetric displacements, `3 n` of them before the group: the trace
    /// of the projection [`Self::vectors`], `(1/|G|) sum_s (atoms s leaves in place) tr R_s`
    /// (an atom that moves contributes nothing to the trace), rounded to the integer it is.
    pub fn dimension(&self) -> usize {
        let total: f64 = self
            .rotations
            .iter()
            .zip(&self.atom_maps)
            .map(|(r, map)| {
                let fixed = map.iter().enumerate().filter(|&(a, &b)| a == b).count();
                fixed as f64 * r.trace()
            })
            .sum();
        (total / self.len() as f64).round() as usize
    }

    fn check_length(&self, what: &str, len: usize) -> Result<()> {
        if len == self.atoms() {
            return Ok(());
        }
        Err(invalid(format!(
            "{what} has {len} rows, the symmetry operations permute {} atoms",
            self.atoms()
        )))
    }

    /// Refuses a geometry that no longer holds the group: the largest distance, over the
    /// operations and the atoms, between the image of an atom's position relative to atom 0 and
    /// the position of the atom the operation sends it to relative to the image of atom 0, must be
    /// at most `tolerance`. Only relative positions enter, so a rigid shift along a direction the
    /// group leaves alone (the operations' translations move with it) is not a miss. `lattice`
    /// (columns) reduces the miss modulo the lattice for a crystal; `None` for a molecule.
    /// Positions and `tolerance` share one unit (bohr).
    pub fn check_geometry(
        &self,
        positions: &[[f64; 3]],
        lattice: Option<&Matrix3<f64>>,
        tolerance: f64,
    ) -> Result<()> {
        self.check_length("the geometry", positions.len())?;
        let inverse = lattice
            .map(|l| {
                l.try_inverse()
                    .ok_or_else(|| invalid("the lattice must be nonsingular"))
            })
            .transpose()?;
        let at = |a: usize| Vector3::from(positions[a]);
        for (s, (r, map)) in self.rotations.iter().zip(&self.atom_maps).enumerate() {
            for a in 0..positions.len() {
                let mut miss = r * (at(a) - at(0)) - (at(map[a]) - at(map[0]));
                if let (Some(l), Some(inverse)) = (lattice, &inverse) {
                    miss = l * (inverse * miss).map(|v| v - v.round());
                }
                if miss.norm() > tolerance {
                    return Err(Error::Unsupported(format!(
                        "the geometry no longer holds the symmetry the constraint was built \
                         for: operation {s} (of {}) sends atom {a} {:.3e} bohr from atom {} \
                         (tolerance {tolerance:.1e} bohr)",
                        self.len(),
                        miss.norm(),
                        map[a]
                    )));
                }
            }
        }
        Ok(())
    }

    /// `current + P (new - current)`: the step from `current` to `new` projected onto the
    /// displacements that keep the group (`P` is [`Self::vectors`]), written over `new`.
    pub fn step(&self, current: &[[f64; 3]], new: &mut [[f64; 3]]) -> Result<()> {
        self.check_length("the current positions", current.len())?;
        self.check_length("the new positions", new.len())?;
        let mut delta: Vec<[f64; 3]> = new
            .iter()
            .zip(current)
            .map(|(n, c)| [n[0] - c[0], n[1] - c[1], n[2] - c[2]])
            .collect();
        self.vectors(&mut delta);
        for ((n, c), d) in new.iter_mut().zip(current).zip(&delta) {
            *n = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
        }
        Ok(())
    }

    /// `(1/n) sum_s R_s^T f_{s(A)}` for a per-atom vector (a force, or `dE/dtau`).
    pub fn vectors(&self, per_atom: &mut [[f64; 3]]) {
        let source = per_atom.to_vec();
        let weight = 1. / self.len() as f64;
        for (a, out) in per_atom.iter_mut().enumerate() {
            let mut sum = Vector3::zeros();
            for (r, map) in self.rotations.iter().zip(&self.atom_maps) {
                sum += r.transpose() * Vector3::from(source[map[a]]);
            }
            *out = (sum * weight).into();
        }
    }

    /// [`Self::vectors`] of `per_atom`, written over it, and the largest norm over the atoms of
    /// the part the projection discarded (`per_atom` before minus after, in `per_atom`'s unit):
    /// what a symmetry-breaking force leaves out of the step a constrained run takes.
    pub fn project(&self, per_atom: &mut [[f64; 3]]) -> f64 {
        let before = per_atom.to_vec();
        self.vectors(per_atom);
        before
            .iter()
            .zip(per_atom.iter())
            .map(|(b, a)| (Vector3::from(*b) - Vector3::from(*a)).norm())
            .fold(0., f64::max)
    }

    /// Whether `moments` (one vector per atom, `None` for no moments given) holds a moment above
    /// `threshold` in absolute value: the test of a constraint that must refuse the moments of a
    /// molecule and read those of a crystal.
    pub fn moments_given(moments: Option<&[[f64; 3]]>, threshold: f64) -> bool {
        moments.is_some_and(|m| m.iter().flatten().any(|v| v.abs() > threshold))
    }

    /// Refuses a cell that differs from `lattice` (columns, bohr) by more than `tolerance` (bohr)
    /// in any component: `cell` is an ASE cell in Angstrom, row-major (`cell[3 j + i]` is
    /// component `i` of lattice vector `j`), converted to bohr here.
    pub fn check_cell(lattice: &Matrix3<f64>, cell: &[f64], tolerance: f64) -> Result<()> {
        if cell.len() != 9 {
            return Err(invalid("a cell holds 3 x 3 numbers"));
        }
        let miss = (0..9)
            .map(|k| {
                let (i, j) = (k / 3, k % 3);
                (LengthUnit::Angstrom.to_bohr(cell[3 * j + i]) - lattice[(i, j)]).abs()
            })
            .fold(0., f64::max);
        if miss > tolerance {
            return Err(Error::Unsupported(format!(
                "a symmetry constraint keeps the cell it was built for: the new cell differs \
                 by {miss:.3e} bohr (tolerance {tolerance:.1e} bohr)"
            )));
        }
        Ok(())
    }

    /// `(1/n) sum_s R_s g R_s^T` for a rank-2 tensor `g[a][b]` (a strain derivative).
    pub fn tensor(&self, g: &mut [[f64; 3]; 3]) {
        self.tensor_in::<f64>(g)
    }

    /// [`Self::tensor`] of a tensor of the scalar `R`: the rotations (geometry) are rounded once
    /// into `R` and the average is formed in it.
    pub fn tensor_in<R: mandacaru_math::Real>(&self, g: &mut [[R; 3]; 3]) {
        let source = Matrix3::from_fn(|a, b| g[a][b]);
        let mut sum = Matrix3::<R>::zeros();
        for r in &self.rotations {
            let r = r.map(R::constant);
            sum += r * source * r.transpose();
        }
        sum /= R::constant(self.len() as f64);
        for a in 0..3 {
            for b in 0..3 {
                g[a][b] = sum[(a, b)];
            }
        }
    }
}
