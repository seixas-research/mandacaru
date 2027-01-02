//! Molecular orbital symmetry representations and whole-multiplet selection. The crystal half
//! (the supercell's space-group representations) is `periodic::symmetry`.
use super::real::MolecularReal;
use super::{invalid, MeanField, MolecularIntegrals};
use mandacaru_math::gemm::real_product;
use mandacaru_math::storage::Sample;
use mandacaru_math::{product, symmetry, Reservation, Result};
use nalgebra::{ComplexField, DMatrix, Matrix3, Vector3};
use num_complex::Complex;
use rayon::prelude::*;
pub struct OrbitalSymmetry {
    pub sets: Vec<Vec<usize>>,
    pub characters: Vec<Vec<f64>>,
    pub order: usize,
    _memory: Reservation,
}
fn root(parent: &[usize], mut i: usize) -> usize {
    while parent[i] != i {
        i = parent[i];
    }
    i
}
/// The multiplets of `m` orbitals: the sets the operations (their representation matrices in the
/// orbital basis) couple by more than 0.3 in an entry, each ascending.
fn multiplet_sets<R: MolecularReal>(
    m: usize,
    representations: &[DMatrix<Complex<R>>],
) -> Vec<Vec<usize>> {
    let mut parent: Vec<_> = (0..m).collect();
    for representation in representations {
        for p in 0..m {
            for q in p + 1..m {
                let (above, below) = (representation[(p, q)], representation[(q, p)]);
                if above.re.hyp(above.im).larger(below.re.hyp(below.im)) > R::constant(0.3) {
                    let a = root(&parent, p);
                    let b = root(&parent, q);
                    parent[a] = b;
                }
            }
        }
    }
    let mut sets: Vec<Vec<usize>> = vec![];
    for p in 0..m {
        if let Some(set) = sets
            .iter_mut()
            .find(|set| root(&parent, set[0]) == root(&parent, p))
        {
            set.push(p);
        } else {
            sets.push(vec![p]);
        }
    }
    sets
}

/// The character of each operation on each multiplet of `sets`, one vector per multiplet.
fn multiplet_traces<R: MolecularReal>(
    sets: &[Vec<usize>],
    representations: &[DMatrix<Complex<R>>],
) -> Vec<Vec<f64>> {
    sets.iter()
        .map(|set| {
            representations
                .iter()
                .map(|u| {
                    set.iter()
                        .map(|&p| u[(p, p)].re)
                        .reduce(|sum, term| sum + term)
                        .map_or(0., Sample::widen)
                })
                .collect()
        })
        .collect()
}

/// The characters of the multiplets of the orbitals the matrices `representations` (one per
/// operation, in the orbital basis) act on: what [`finalize_orbital_symmetry`] records, without
/// the budget claim, for a caller that only needs to compare subgroups
/// ([`crate::point_group::best_subgroup`]).
pub(crate) fn multiplet_characters<R: MolecularReal>(
    representations: &[DMatrix<Complex<R>>],
) -> Vec<Vec<f64>> {
    let m = representations.first().map_or(0, DMatrix::nrows);
    multiplet_traces(&multiplet_sets(m, representations), representations)
}

pub(crate) fn finalize_orbital_symmetry<R: MolecularReal>(
    m: usize,
    representations: &[DMatrix<Complex<R>>],
    memory: Reservation,
) -> OrbitalSymmetry {
    let sets = multiplet_sets(m, representations);
    let characters = multiplet_traces(&sets, representations);
    OrbitalSymmetry {
        sets,
        characters,
        order: representations.len().max(1),
        _memory: memory,
    }
}
pub fn orbitals<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    rotation: &DMatrix<Complex<R>>,
) -> Result<OrbitalSymmetry> {
    if integrals.supercell.is_some() {
        let c = &reference.model_orbitals * rotation;
        let detection = crate::periodic::symmetry::supercell_detection(integrals)?;
        return Ok(
            crate::periodic::symmetry::periodic_representations(integrals, &detection, &c)?
                .orbital_symmetry,
        );
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let max_l = integrals
        .basis
        .orbitals
        .iter()
        .map(|orbital| orbital.l)
        .max()
        .unwrap_or(0);
    let found = FoundOperations::of_orbitals(
        integrals.geometry.positions(),
        integrals.geometry.numbers(),
        max_l,
    )?;
    let operations = found.orbital_operations();
    let memory = ctx.reserve(product(&[operations.len(), m, m, 16])?)?;
    let sampler = ao_representations(integrals, reference, rotation)?;
    let mut representations = Vec::new();
    for operation in &operations {
        representations.push(
            sampler.representation(&found.center.map(R::constant), &operation.map(R::constant)),
        );
    }
    Ok(finalize_orbital_symmetry(m, &representations, memory))
}

/// The representation matrices of symmetry operations on the molecular orbitals
/// `lowdin * reference.model_orbitals * rotation`, by Gaussian sampling of the basis around the
/// atoms: the one place [`orbitals`] and the point-group irreps ([`super::irreps`]) take them from.
/// Built once per orbital basis, it serves any number of operations.
pub(crate) struct AoRepresentations<'a, R: MolecularReal = f64> {
    integrals: &'a MolecularIntegrals<R>,
    /// The sample points, drawn about the atoms in the calculation's scalar.
    samples: Vec<Vector3<R>>,
    inverse: DMatrix<R>,
    coefficients: DMatrix<Complex<R>>,
    overlap: DMatrix<Complex<R>>,
    _work: Reservation,
}

/// The sampler of the representations in the orbital basis `lowdin * reference.model_orbitals *
/// rotation` (its transient memory is reserved from the context, and held until it is dropped).
pub(crate) fn ao_representations<'a, R: MolecularReal>(
    integrals: &'a MolecularIntegrals<R>,
    reference: &MeanField<R>,
    rotation: &DMatrix<Complex<R>>,
) -> Result<AoRepresentations<'a, R>> {
    let coefficients =
        integrals.lowdin.map(|v| Complex::new(v, R::ZERO)) * &reference.model_orbitals * rotation;
    ao_representations_of(integrals, coefficients)
}

/// The sampler of the representations in the orbitals `coefficients` (columns over the atomic
/// orbitals): [`ao_representations`] is this with the Loewdin frame times the reference orbitals,
/// and the SCF's density projection ([`super::scf`]) is this with the Loewdin frame alone, the
/// orthonormal frame the densities live in (`coefficients = lowdin`, so `U = L S A L`).
pub(crate) fn ao_representations_of<'a, R: MolecularReal>(
    integrals: &'a MolecularIntegrals<R>,
    coefficients: DMatrix<Complex<R>>,
) -> Result<AoRepresentations<'a, R>> {
    let width = std::mem::size_of::<R>();
    let ctx = &integrals.context;
    let m = integrals.m();
    let n_atoms = integrals.geometry.numbers().len();
    let per_atom = if n_atoms > 0 {
        let target = (6 * m).max(4000);
        400usize.min(target.div_ceil(n_atoms)).max(16)
    } else {
        400
    };
    let points = product(&[n_atoms, per_atom])?;
    let work = ctx.reserve(
        product(&[points, m, width, 5])?
            .checked_add(product(&[m, m, 2 * width, 12])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let mut samples = Vec::with_capacity(points);
    let mut seed = 0_u64;
    let mut uniform = || {
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        R::constant(((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64)
    };
    let (two, full_turn, width) = (
        R::constant(2.),
        R::constant(2. * std::f64::consts::PI),
        R::constant(1.5),
    );
    for atom in integrals.geometry.positions() {
        for _ in 0..per_atom {
            let p = Vector3::from(*atom).map(R::narrow)
                + Vector3::from_fn(|_, _| {
                    (-two * ComplexField::ln(uniform())).root()
                        * ComplexField::cos(full_turn * uniform())
                        * width
                });
            samples.push(p);
        }
    }
    let cols: Vec<Vec<R>> = (0..m)
        .into_par_iter()
        .map(|j| {
            let orb = &integrals.basis.orbitals[j];
            samples
                .iter()
                .map(|p| R::narrow(orb.evaluate(p.map(Sample::widen).into())))
                .collect()
        })
        .collect();
    let mut phi = DMatrix::<R>::zeros(points, m);
    for (j, col) in cols.into_iter().enumerate() {
        phi.column_mut(j).copy_from_slice(&col);
    }
    // Tall-skinny parallel QR (`phi = Q R`) followed by `m x m` SVD gives the exact Moore-Penrose
    // pseudoinverse `pinv(phi) = pinv(R) Q^T` with identical conditioning to `phi.svd(true, true)`
    // while running ~100x faster on large molecules (e.g. 14,400 x 396 on coronene).
    let inverse = if points > 2 * m && m > 0 {
        let n_blocks = (points / (2 * m)).clamp(1, 16);
        let base = points / n_blocks;
        let rem = points % n_blocks;
        let ranges: Vec<(usize, usize)> = (0..n_blocks)
            .map(|b| {
                let start = b * base + b.min(rem);
                let len = base + usize::from(b < rem);
                (start, len)
            })
            .collect();
        let block_qr: Vec<(DMatrix<R>, DMatrix<R>)> = ranges
            .par_iter()
            .map(|&(start, len)| {
                let sub = phi.rows(start, len).into_owned();
                let qr = sub.qr();
                (qr.q(), qr.r())
            })
            .collect();
        let mut r_stack = DMatrix::<R>::zeros(n_blocks * m, m);
        for (b, (_, r_b)) in block_qr.iter().enumerate() {
            r_stack.rows_mut(b * m, m).copy_from(r_b);
        }
        let top_qr = r_stack.qr();
        let q_top = top_qr.q();
        let r_final = top_qr.r();
        let svd = r_final.svd(true, true);
        let scale = svd
            .singular_values
            .iter()
            .fold(R::ZERO, |largest, &value| largest.larger(value));
        let pinv_r = svd
            .pseudo_inverse(R::SAMPLING_CUTOFF * scale)
            .map_err(invalid)?;
        let pinv_blocks: Vec<(usize, usize, DMatrix<R>)> = ranges
            .par_iter()
            .enumerate()
            .map(|(b, &(start, len))| {
                let q_top_b = q_top.rows(b * m, m).transpose();
                let left = real_product(&pinv_r, &q_top_b);
                let q_b_t = block_qr[b].0.transpose();
                (start, len, real_product(&left, &q_b_t))
            })
            .collect();
        let mut out = DMatrix::<R>::zeros(m, points);
        for (start, len, block) in pinv_blocks {
            out.columns_mut(start, len).copy_from(&block);
        }
        out
    } else {
        let svd = phi.svd(true, true);
        let scale = svd
            .singular_values
            .iter()
            .fold(R::ZERO, |largest, &value| largest.larger(value));
        svd.pseudo_inverse(R::SAMPLING_CUTOFF * scale)
            .map_err(invalid)?
    };
    let overlap = DMatrix::from_fn(m, m, |i, j| {
        Complex::new(integrals.overlap.as_slice()[i * m + j], R::ZERO)
    });
    Ok(AoRepresentations {
        integrals,
        samples,
        inverse,
        coefficients,
        overlap,
        _work: work,
    })
}

impl<R: MolecularReal> AoRepresentations<'_, R> {
    /// The matrix of `operation` (an orthogonal matrix acting on points about `center`) on the
    /// orbitals: `U = C^+ S A C`, with `A` the atomic-orbital matrix of the moved basis.
    pub(crate) fn representation(
        &self,
        center: &Vector3<R>,
        operation: &Matrix3<R>,
    ) -> DMatrix<Complex<R>> {
        let m = self.integrals.m();
        let points = self.samples.len();
        let op_t = operation.transpose();
        let moved: Vec<_> = self
            .samples
            .iter()
            .map(|p| center + op_t * (p - center))
            .collect();
        let cols: Vec<Vec<R>> = (0..m)
            .into_par_iter()
            .map(|j| {
                let orb = &self.integrals.basis.orbitals[j];
                moved
                    .iter()
                    .map(|p| R::narrow(orb.evaluate(p.map(Sample::widen).into())))
                    .collect()
            })
            .collect();
        let mut transformed = DMatrix::<R>::zeros(points, m);
        for (j, col) in cols.into_iter().enumerate() {
            transformed.column_mut(j).copy_from_slice(&col);
        }
        let ao = real_product(&self.inverse, &transformed);
        let s_real = self.overlap.map(|v| v.re);
        let sa = real_product(&s_real, &ao);
        let c_re = self.coefficients.map(|v| v.re);
        let c_im = self.coefficients.map(|v| v.im);
        let has_im = c_im.iter().any(|&v| v != R::ZERO);
        if !has_im {
            let u_re = real_product(&real_product(&c_re.transpose(), &sa), &c_re);
            u_re.map(|v| Complex::new(v, R::ZERO))
        } else {
            self.coefficients.adjoint()
                * &self.overlap
                * ao.map(|v| Complex::new(v, R::ZERO))
                * &self.coefficients
        }
    }
}
impl OrbitalSymmetry {
    pub fn select<R: MolecularReal>(
        &self,
        occupied: usize,
        doubly: usize,
        frozen: &[usize],
        plain: &[usize],
        occupations: &[R],
        threshold: Option<f64>,
        required_virtuals: &[usize],
    ) -> Result<Vec<usize>> {
        for set in &self.sets {
            if set.iter().any(|&i| i < doubly) && set.iter().any(|&i| i >= occupied) {
                return Err(invalid("the mean-field reference mixes occupied and virtual orbitals in one symmetry multiplet"));
            }
            let cut = set.iter().filter(|i| frozen.contains(i)).count();
            if cut > 0 && cut < set.iter().filter(|&&i| i < occupied).count() {
                return Err(invalid("the frozen core splits a symmetry multiplet"));
            }
        }
        let cap = plain.iter().filter(|&&i| i >= occupied).count();
        let mut active: Vec<_> = plain.iter().copied().filter(|&i| i < occupied).collect();
        let virtuals: Vec<_> = self
            .sets
            .iter()
            .enumerate()
            .filter(|(_, set)| set.iter().all(|&i| i >= occupied))
            .filter(|(_, set)| {
                threshold.is_none_or(|t| set.iter().any(|&i| occupations[i] >= R::constant(t)))
            })
            .collect();
        let reaches = |a: usize| {
            self.sets
                .iter()
                .enumerate()
                .filter(|(_, set)| set.iter().any(|&i| i < occupied && !frozen.contains(&i)))
                .any(|(i, _)| {
                    self.characters[i]
                        .iter()
                        .zip(&self.characters[a])
                        .map(|(x, y)| x * y)
                        .sum::<f64>()
                        / self.order as f64
                        > 0.5
                })
        };
        let mut chosen = Vec::new();
        for (_, set) in &virtuals {
            if set.iter().any(|i| required_virtuals.contains(i)) {
                if chosen.len() + set.len() > cap {
                    return Err(invalid(
                        "the active space virtual count cannot hold every correlating partner's \
                         complete symmetry multiplet; enlarge it or drop 'correlating_pairs' or \
                         'symmetry'",
                    ));
                }
                chosen.extend_from_slice(set);
            }
        }
        if required_virtuals.iter().any(|i| !chosen.contains(i)) {
            return Err(invalid(
                "correlating_pairs requires a virtual orbital outside the symmetry-selected \
                 virtual multiplets",
            ));
        }
        for (index, set) in &virtuals {
            if !set.iter().any(|i| chosen.contains(i)) && chosen.len() + set.len() <= cap {
                chosen.extend_from_slice(set);
                let _ = index;
            }
        }
        if cap > 0
            && !active.is_empty()
            && !virtuals
                .iter()
                .any(|(index, set)| set.iter().all(|i| chosen.contains(i)) && reaches(*index))
        {
            let (_,required)=virtuals.iter().find(|(index,set)|set.len()<=cap && reaches(*index)).ok_or_else(||invalid("no complete virtual symmetry multiplet fits the requested ground-state active space"))?;
            chosen = required.to_vec();
            for (_, set) in &virtuals {
                if !set.iter().any(|i| chosen.contains(i)) && chosen.len() + set.len() <= cap {
                    chosen.extend_from_slice(set);
                }
            }
        }
        active.extend(chosen);
        active.sort_unstable();
        Ok(active)
    }
}

/// Bohr: the distance from the axis below which a molecule is linear, and the matching tolerance
/// of its symmetry operations. One value for the operations and the label. The looser
/// [`ORBITAL_TOLERANCE`] is the other constant of this module: the label reports the group at the
/// precision of the coordinates, that one the group the orbitals are represented with. Both are
/// public so the tests (`tests/molecular/molecular_symmetry.rs`) name the tolerance they mean.
pub const MOLECULE_TOLERANCE: f64 = 1e-4;

/// The tolerance on a magnetic moment (its length, a component across an axis, the difference of
/// two moments), read at the value of [`MOLECULE_TOLERANCE`]: a moment is not a length in bohr, so
/// the name differs, and the value is the same so that a moment and a position are read at the one
/// precision.
const MOMENT_TOLERANCE: f64 = MOLECULE_TOLERANCE;

/// Bohr: how far the image of an atom under a magnetic candidate operation may be from the atom it
/// is matched with. It is ten times [`MOLECULE_TOLERANCE`], the value the check had as a literal
/// (no behavior change); the operations are found at [`MOLECULE_TOLERANCE`] and held as matrices,
/// and the matrix of an operation found on a molecule reaching `extent` is off by about
/// `tolerance / extent` (see `Margins`), so the image of an atom at that reach is off by about the
/// tolerance itself, which this margin exceeds.
///
/// `pub` because two crates above this one read it: the Python binding of the symmetry constraint
/// holds a molecule's current positions to its group within this margin, and the integration
/// tests of `mandacaru-core` do the same through `PointGroup::check_geometry`; an accessor on the
/// group would not remove either reader.
pub const ATOM_MATCH_TOLERANCE: f64 = 1e-3;
const _: () = assert!(ATOM_MATCH_TOLERANCE > MOLECULE_TOLERANCE);

/// Bohr: the tolerance of the operations [`orbitals`] represents the molecular orbitals with.
///
/// Looser than [`MOLECULE_TOLERANCE`] (the label's) on purpose. The label reports the group a geometry has at
/// the precision of its coordinates; the orbitals keep a degenerate multiplet whole in a
/// symmetry-selected active space, and the multiplet of a geometry that is symmetric only to the
/// accuracy of its relaxation (forces of 1e-3 Ha/Bohr move atoms by about 1e-3 Bohr) is still a
/// near-degenerate set. At 1e-4 Bohr such a geometry loses its operations, an `e` pair is no
/// longer mixed by any of them and a selection can split it (see
/// `a_relaxed_geometry_keeps_its_multiplet_group_at_the_orbital_tolerance`). The `[SYMMETRY]`
/// block reports the group found at this tolerance as `orbital_symmetry_group`.
pub const ORBITAL_TOLERANCE: f64 = 0.02;

/// The symmetry operations of a geometry found at one tolerance, with the atoms about their
/// center: the one place every molecular consumer (the orbital representations, the `[SYMMETRY]`
/// lines and the exact point group of [`super::point_group`]) searches them, so that the
/// tolerance that finds the operations is the tolerance that classifies them.
///
/// A linear molecule or an atom has a continuous group: `operations` is then the sampled list of
/// [`mandacaru_math::symmetry::operations`] (not a group), and [`Self::is_atom`] or
/// [`Self::is_linear`] says so; a consumer that needs a finite group writes its own (see
/// [`super::point_group::PointGroup::of`]).
pub(crate) struct FoundOperations {
    /// The charge-weighted center the operations act about (bohr).
    pub center: Vector3<f64>,
    /// The atoms about `center`.
    pub centered: Vec<Vector3<f64>>,
    /// The operations found at `tolerance`.
    pub operations: Vec<symmetry::Operation>,
    /// Bohr: the tolerance the search ran at, and the classification reads the geometry at.
    pub tolerance: f64,
    /// Whether the operations are resolved ([`symmetry::Operations::resolved`]): `false` when they
    /// are tilted off a group by noise that closing them would turn into an atom off its image.
    /// [`Self::classify`] then says [`UNRESOLVED_GROUP`], [`super::point_group::PointGroup::of`]
    /// refuses, and [`orbitals`] represents the orbitals with no operation but the identity (the
    /// operations found are not a group, so no multiplet they would couple is known to be one).
    pub resolved: bool,
}

impl FoundOperations {
    /// The operations of the geometry at `tolerance`, for basis functions up to `max_l`.
    pub(crate) fn search(
        positions_bohr: &[[f64; 3]],
        numbers: &[u8],
        tolerance: f64,
        max_l: usize,
    ) -> Result<Self> {
        let found = symmetry::operations(positions_bohr, numbers, tolerance, max_l)?;
        let centered = positions_bohr
            .iter()
            .map(|p| Vector3::from(*p) - found.center)
            .collect();
        Ok(Self {
            center: found.center,
            centered,
            operations: found.operations,
            tolerance,
            resolved: found.resolved,
        })
    }

    /// The operations at [`ORBITAL_TOLERANCE`]: the ones [`orbitals`] and the
    /// `orbital_symmetry_group` line take.
    pub(crate) fn of_orbitals(
        positions_bohr: &[[f64; 3]],
        numbers: &[u8],
        max_l: usize,
    ) -> Result<Self> {
        Self::search(positions_bohr, numbers, ORBITAL_TOLERANCE, max_l)
    }

    /// The operations the orbital representations are built from: the ones found when they are
    /// resolved, and the identity alone when they are not, the label's `unresolved` read as a
    /// molecule with no point group (every orbital its own multiplet).
    pub(crate) fn orbital_operations(&self) -> Vec<symmetry::Operation> {
        if self.resolved {
            self.operations.clone()
        } else {
            vec![Matrix3::identity()]
        }
    }

    /// The farthest atom from the center (bohr).
    pub(crate) fn extent(&self) -> f64 {
        self.centered.iter().map(|p| p.norm()).fold(0., f64::max)
    }

    /// Whether the atoms are all within the tolerance of the center: an atom, with a continuous
    /// group.
    pub(crate) fn is_atom(&self) -> bool {
        self.extent() <= self.tolerance
    }

    /// Whether the atoms are on one line through the center, away from it: a continuous group,
    /// `D*h` or `C*v`. The one linear test: [`Self::classify`] and the point group of
    /// [`super::point_group`] take it from here.
    pub(crate) fn is_linear(&self) -> bool {
        !self.is_atom() && symmetry::is_linear(&self.centered, self.tolerance)
    }

    /// The Schoenflies symbol and the text of the order, at the tolerance of the search.
    pub(crate) fn classify(&self) -> (String, String) {
        if !self.resolved {
            return (UNRESOLVED_GROUP.into(), self.operations.len().to_string());
        }
        classify_molecular_point_group(
            &self.centered,
            &self.operations,
            self.is_linear(),
            self.tolerance,
        )
    }
}

/// The atom each atom of `centered` (the atoms about the center of the operation) goes to under
/// the orthogonal matrix `r`: the first atom of the same element within [`ATOM_MATCH_TOLERANCE`]
/// of its image, or `None` when some atom has no such image. The one atom matcher of this module
/// (the magnetic group and the force projector of [`super::point_group`] both read it).
pub(crate) fn image_atoms(
    centered: &[Vector3<f64>],
    numbers: &[u8],
    r: &Matrix3<f64>,
) -> Option<Vec<usize>> {
    let mut atom_map = Vec::with_capacity(centered.len());
    for (i, p) in centered.iter().enumerate() {
        let moved = r * p;
        let (j, _) = centered.iter().enumerate().find(|&(j, q)| {
            numbers[j] == numbers[i] && (moved - q).norm() < ATOM_MATCH_TOLERANCE
        })?;
        atom_map.push(j);
    }
    Some(atom_map)
}

/// The Schoenflies label of an atom (the group `K_h`); the run log writes it with
/// [`ATOM_DESCRIPTION`] after it.
pub(crate) const ATOM_GROUP: &str = "K_h";

/// What the run log adds after [`ATOM_GROUP`] for a single atom.
const ATOM_DESCRIPTION: &str = "spherical atom";

/// Whether one of `operations` is the inversion, within `margin` on the entries.
pub(crate) fn has_inversion(operations: &[symmetry::Operation], margin: f64) -> bool {
    operations
        .iter()
        .any(|r| (r + Matrix3::identity()).amax() < margin)
}

/// The label of operations that do not close to a group at the margin they are read with: the
/// atoms are mapped by each of them, but they are not a group, so no Schoenflies symbol names them.
/// [`super::point_group::PointGroup::of`] refuses the same geometry.
pub(crate) const UNRESOLVED_GROUP: &str = "unresolved";

/// The Schoenflies symbol of the molecule's group and the text of its order: the one place a
/// point-group label is decided. `points` are the atoms about the group's center, `ops` the
/// operations found for them at `tolerance`, and `linear` whether the molecule is linear: the
/// answer of [`FoundOperations::is_linear`] for those points at that tolerance, never a test of
/// its own. A single atom is the group `K_h`. Finite operations that do not close to a group at
/// the margins of the tolerance are [`UNRESOLVED_GROUP`], never a symbol read off a non-group.
pub(crate) fn classify_molecular_point_group(
    points: &[Vector3<f64>],
    ops: &[symmetry::Operation],
    linear: bool,
    tolerance: f64,
) -> (String, String) {
    if points.len() == 1 {
        return (
            format!("{ATOM_GROUP} ({ATOM_DESCRIPTION})"),
            "continuous SO(3) x C_i".into(),
        );
    }
    let outer = points
        .iter()
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
        .copied()
        .unwrap_or_else(Vector3::zeros);
    let margins = Margins::new(tolerance, outer.norm());
    if linear {
        let label = if has_inversion(ops, margins.matrix) {
            "D*h"
        } else {
            "C*v"
        };
        return (label.into(), format!("continuous axial ({label})"));
    }
    // Operations that do not close are no group: read as one they print a wrong Schoenflies symbol
    // (a trans-bent chain as `S4`), so the label says so by name. The closure test is the one that
    // `PointGroup::from_operations` raises on, at the same margin.
    if symmetry::product_table(ops, margins.matrix).is_err() {
        return (UNRESOLVED_GROUP.into(), ops.len().to_string());
    }
    (schoenflies(ops, &margins), ops.len().to_string())
}

/// The least tolerance on the matrix entries of an operation when its kind (identity, inversion,
/// mirror) and its axis are read off: exact operations are far inside it.
const GROUP_TOLERANCE: f64 = 1e-3;

/// The finest fold the label tells apart: `C12` (in `D12`) and `S12` (in `D6d`), the finest
/// rotations of the groups `schoenflies` names.
const FINEST_FOLD: f64 = 12.;

/// The most a margin on a matrix entry may widen to, whatever the tolerance and the reach: an
/// operation must never be accepted as another one. Derived from the two smallest gaps the
/// classifier has to separate, each taken at half so that a distorted operation still lands on
/// its own side:
///
/// * the trace margin is `3 m`, and the trace of the finest improper rotation `S12` differs from
///   that of a mirror (1) by `2 (1 - cos(2 pi / 12)) = 0.268`: `3 m <= 0.134`;
/// * two axes are one when `|a . b| > 1 - 5 m^2`, and the nearest distinct half-turn axes of the
///   groups named (`D12`) are `pi / 12 = 15 degrees` apart, `1 - cos = 0.034`: `5 m^2 <= 0.017`.
///
/// The first binds: 0.0447. A geometry that would need a wider margin (a tolerance that is large
/// against its reach) is read at this one and, if its operations are further off, comes out as
/// `order-N`.
fn matrix_ceiling() -> f64 {
    let angle = 2. * std::f64::consts::PI / FINEST_FOLD;
    let trace_gap = 2. * (1. - angle.cos());
    let axis_gap = 1. - (0.5 * angle).cos();
    (trace_gap / 2. / 3.).min((axis_gap / 2. / 5.).sqrt())
}

/// How far from exact an operation may be and still be read as the symmetry it stands for. An
/// operation found at `tolerance` on a molecule reaching `extent` from its center is a rotation
/// of the frame spanned by two atoms, so its matrix is off by about `tolerance / extent`: at the
/// label's 1e-4 bohr the floor `GROUP_TOLERANCE` rules, at the orbital tolerance of 0.02 bohr the
/// margins widen with it (an inversion of a geometry relaxed to 5e-3 bohr is `-1` only to 5e-3).
struct Margins {
    /// Tolerance on the entries of a matrix (the identity, the inversion).
    matrix: f64,
    /// Two unit vectors are the same axis (up to sign) when `|a . b|` exceeds this.
    same_axis: f64,
    /// A unit vector is perpendicular to another below this `|a . b|`.
    perpendicular: f64,
    /// A rotation below this antisymmetric part (twice the sine) is a half turn.
    half_turn: f64,
    /// Tolerance on the trace of a mirror.
    trace: f64,
}

/// The tolerance on the entries of an operation matrix of a geometry found at `tolerance` bohr and
/// reaching `extent` bohr from its center ([`Margins::matrix`]): the one margin by which the
/// products of a point group's operations ([`super::point_group`]) are matched.
pub(crate) fn matrix_tolerance(tolerance: f64, extent: f64) -> f64 {
    Margins::new(tolerance, extent).matrix
}

impl Margins {
    fn new(tolerance: f64, extent: f64) -> Self {
        let matrix = GROUP_TOLERANCE
            .max(2. * tolerance / extent.max(f64::MIN_POSITIVE))
            .min(matrix_ceiling());
        Self {
            matrix,
            same_axis: (1. - 5. * matrix * matrix).min(1. - 1e-5),
            perpendicular: (3. * matrix).max(1e-2),
            half_turn: (4. * matrix).max(1e-2),
            trace: 3. * matrix,
        }
    }
}

/// A rotation axis of the group and the fold of its cyclic group.
struct Axis {
    direction: Vector3<f64>,
    fold: usize,
}

/// The axis of a proper rotation `r`, or of the half turn `r = 2 n n^T - 1`.
fn rotation_axis(r: &Matrix3<f64>, margins: &Margins) -> Vector3<f64> {
    let sine = Vector3::new(
        r[(2, 1)] - r[(1, 2)],
        r[(0, 2)] - r[(2, 0)],
        r[(1, 0)] - r[(0, 1)],
    );
    if sine.norm() > margins.half_turn {
        return sine.normalize();
    }
    // A half turn has no antisymmetric part; `(r + 1) / 2 = n n^T`.
    let outer = (r + Matrix3::identity()) * 0.5;
    let column = (0..3)
        .max_by(|&a, &b| outer.column(a).norm().total_cmp(&outer.column(b).norm()))
        .unwrap_or(0);
    outer.column(column).normalize()
}

/// The normal of a mirror `m = 1 - 2 n n^T`.
fn mirror_normal(m: &Matrix3<f64>) -> Vector3<f64> {
    let outer = (Matrix3::identity() - m) * 0.5;
    let column = (0..3)
        .max_by(|&a, &b| outer.column(a).norm().total_cmp(&outer.column(b).norm()))
        .unwrap_or(0);
    outer.column(column).normalize()
}

/// The Schoenflies symbol of a finite group of orthogonal operations, by the standard decision
/// procedure. More than one axis of fold 3 or more is cubic or icosahedral, told apart by the
/// number of proper operations, the inversion and the improper operations. Otherwise the highest
/// axis is the principal one: with half turns perpendicular to it the group is `Dn`, `Dnh` (a mirror
/// whose normal is the axis), `Dnd` (improper operations but no such mirror); without them `Cn`,
/// `Cnh` (that mirror), `Cnv` (mirrors containing the axis), `S2n` (improper operations only), and
/// with no axis `C1`, `Ci`, `Cs`. A mirror is an improper operation with trace `+1`: the inversion
/// (trace `-3`) is not one. A rotation's fold is the number of rotations about its axis, so a
/// power such as `C5^2` is counted with its axis and is never read as a threefold turn.
fn schoenflies(ops: &[symmetry::Operation], margins: &Margins) -> String {
    let order = ops.len();
    let mut axes: Vec<Axis> = vec![];
    let mut proper = 1;
    let mut inversion = false;
    let mut improper = 0;
    let mut normals: Vec<Vector3<f64>> = vec![];
    for r in ops {
        if r.determinant() > 0. {
            if (r - Matrix3::identity()).amax() < margins.matrix {
                continue;
            }
            proper += 1;
            let direction = rotation_axis(r, margins);
            match axes
                .iter_mut()
                .find(|axis| axis.direction.dot(&direction).abs() > margins.same_axis)
            {
                // The identity and each rotation about the axis: the first rotation makes `fold`
                // 2, and every further one adds one.
                Some(axis) => axis.fold += 1,
                None => axes.push(Axis { direction, fold: 2 }),
            }
        } else {
            improper += 1;
            if (r + Matrix3::identity()).amax() < margins.matrix {
                inversion = true;
            } else if (r.trace() - 1.).abs() < margins.trace {
                normals.push(mirror_normal(r));
            }
        }
    }
    let unknown = || format!("order-{order}");
    if axes.iter().filter(|axis| axis.fold >= 3).count() > 1 {
        let icosahedral = axes.iter().any(|axis| axis.fold == 5);
        return match (icosahedral, proper, order) {
            (true, 60, 60) => "I",
            (true, 60, 120) => "Ih",
            (false, 12, 12) => "T",
            (false, 12, 24) if inversion => "Th",
            (false, 12, 24) => "Td",
            (false, 24, 24) => "O",
            (false, 24, 48) => "Oh",
            _ => return unknown(),
        }
        .into();
    }
    let Some(principal) = axes.iter().max_by_key(|axis| axis.fold) else {
        return match (order, inversion) {
            (1, _) => "C1",
            (2, true) => "Ci",
            (2, false) => "Cs",
            _ => return unknown(),
        }
        .into();
    };
    let (n, axis) = (principal.fold, principal.direction);
    let perpendicular_half_turns = axes
        .iter()
        .filter(|other| other.direction.dot(&axis).abs() < margins.perpendicular)
        .count();
    let horizontal = normals
        .iter()
        .any(|m| m.dot(&axis).abs() > margins.same_axis);
    let vertical = normals
        .iter()
        .any(|m| m.dot(&axis).abs() < margins.perpendicular);
    let label = if perpendicular_half_turns > 0 {
        if horizontal && order == 4 * n {
            format!("D{n}h")
        } else if !horizontal && improper > 0 && order == 4 * n {
            format!("D{n}d")
        } else if improper == 0 && order == 2 * n {
            format!("D{n}")
        } else {
            return unknown();
        }
    } else if horizontal && order == 2 * n {
        format!("C{n}h")
    } else if vertical && order == 2 * n {
        format!("C{n}v")
    } else if improper > 0 && order == 2 * n {
        format!("S{}", 2 * n)
    } else if improper == 0 && order == n {
        format!("C{n}")
    } else {
        return unknown();
    };
    label
}

/// Whether every moment lies along the axis of a linear molecule (`points` about its center), so
/// the magnetic group keeps the molecule's continuous rotations about it; true for an atom, whose
/// moment alone defines the axis. A moment across the axis breaks them, and the group is finite.
fn moments_along_axis(points: &[Vector3<f64>], moments: &[[f64; 3]]) -> bool {
    let outer = points
        .iter()
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
        .copied()
        .unwrap_or_else(Vector3::zeros);
    if outer.norm() <= MOLECULE_TOLERANCE {
        return true;
    }
    let axis = outer.normalize();
    moments
        .iter()
        .all(|m| Vector3::from(*m).cross(&axis).norm() <= MOMENT_TOLERANCE)
}

/// The operations of the continuous group of a linear molecule (`D*h` with `inversion`, else
/// `C*v`) that can keep, or reverse with time reversal, a moment across its axis, written exactly
/// for the direction `t` of each atom's transverse moment, `u = axis x t`: the identity, the half
/// turn about the axis, the vertical mirrors whose normal is `t` and `u`, and with the inversion
/// also the inversion, the horizontal mirror and the half turns about `t` and `u`. A rotation about
/// the axis by another angle turns a transverse moment into another direction, so none else can
/// keep it; the operations kept follow from the atoms and moments, not from a sampling of angles.
/// `points` are the atoms about the molecule's center.
fn linear_magnetic_candidates(
    points: &[Vector3<f64>],
    moments: &[[f64; 3]],
    inversion: bool,
) -> Vec<Matrix3<f64>> {
    let outer = points
        .iter()
        .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
        .copied()
        .unwrap_or_else(Vector3::zeros);
    let axis = outer.normalize();
    let identity = Matrix3::identity();
    let mirror = |n: &Vector3<f64>| identity - 2. * n * n.transpose();
    let half_turn = |n: &Vector3<f64>| 2. * n * n.transpose() - identity;
    let mut found = vec![identity, half_turn(&axis)];
    if inversion {
        found.push(-identity);
        found.push(mirror(&axis));
    }
    for moment in moments {
        let moment = Vector3::from(*moment);
        let across = moment - axis * axis.dot(&moment);
        if across.norm() <= MOMENT_TOLERANCE {
            continue;
        }
        let t = across.normalize();
        let u = axis.cross(&t);
        found.push(mirror(&t));
        found.push(mirror(&u));
        if inversion {
            found.push(half_turn(&t));
            found.push(half_turn(&u));
        }
    }
    let mut unique: Vec<Matrix3<f64>> = Vec::with_capacity(found.len());
    for r in found {
        if !unique.iter().any(|x| (x - r).amax() < 1e-9) {
            unique.push(r);
        }
    }
    unique
}

/// Ordered key-value fields for the `[SYMMETRY]` log block of a finite molecular calculation.
pub fn molecular_symmetry_fields(
    positions_bohr: &[[f64; 3]],
    numbers: &[u8],
    moments: Option<&[[f64; 3]]>,
    magnetic: bool,
    spin_orbit: bool,
) -> Result<Vec<(String, String)>> {
    let n_atoms = positions_bohr.len();
    let found = FoundOperations::search(
        positions_bohr,
        numbers,
        MOLECULE_TOLERANCE,
        mandacaru_models::atom::MAX_L,
    )?;
    let (pg_symbol, order_text) = found.classify();
    let linear = found.is_linear();
    let FoundOperations {
        operations: ops,
        centered,
        ..
    } = found;
    let (orbital_group, _) =
        FoundOperations::of_orbitals(positions_bohr, numbers, mandacaru_models::atom::MAX_L)?
            .classify();
    let unresolved = pg_symbol == UNRESOLVED_GROUP;
    let nonzero_moments =
        moments.is_some_and(|m| m.iter().flatten().any(|v| v.abs() > MOMENT_TOLERANCE));
    let mut fields = vec![
        ("system_kind".into(), "molecule".into()),
        ("point_group".into(), pg_symbol.clone()),
        ("point_group_operations".into(), order_text.clone()),
        (
            "orbital_symmetry_group".into(),
            format!(
                "{orbital_group} (operations within {ORBITAL_TOLERANCE} bohr; keeps degenerate \
                 orbital multiplets whole in a symmetry-selected active space)"
            ),
        ),
    ];
    if unresolved {
        // Nothing below is defined for operations that are not a group: the magnetic and the
        // double-group counts are counts of a group's operations, so they are named, not written.
        let note = "unresolved (the operations found do not close to a group)";
        if magnetic || nonzero_moments {
            fields.push(("magnetic_symmetry".into(), note.into()));
        } else {
            fields.push((
                "time_reversal".into(),
                "preserved (Type II nonmagnetic symmetry)".into(),
            ));
        }
        if spin_orbit {
            fields.push(("spin_orbit_double_group".into(), note.into()));
        }
        return Ok(fields);
    }

    let continuous = n_atoms == 1 || pg_symbol.starts_with("D*") || pg_symbol.starts_with("C*");
    // Whether the magnetic group is continuous too (the moments along the axis of a linear
    // molecule): the operations sampled for it are then not a group order, so none is printed.
    let mut continuous_magnetic = false;
    let mut unitary_group = pg_symbol.clone();
    let mut n_unitary_mag = ops.len();
    let mut n_anti_mag = 0usize;
    if magnetic || nonzero_moments {
        let moment_vecs: Vec<[f64; 3]> = match moments {
            Some(m) if m.iter().flatten().any(|v| v.abs() > MOMENT_TOLERANCE) => m.to_vec(),
            _ => vec![[0., 0., 1.]; n_atoms],
        };
        continuous_magnetic = continuous && moments_along_axis(&centered, &moment_vecs);
        // A linear molecule with a moment across its axis has a finite magnetic group, and the
        // sampled rotations of its continuous group would find it by chance of their angles: the
        // operations that can keep such a moment are written down exactly instead.
        let transverse_linear = continuous && n_atoms > 1 && !continuous_magnetic;
        let candidates = if transverse_linear {
            linear_magnetic_candidates(&centered, &moment_vecs, pg_symbol.starts_with("D*"))
        } else {
            ops.clone()
        };
        let mut unitary_ops = Vec::new();
        let mut anti_count = 0usize;
        for r in &candidates {
            let det = r.determinant();
            let Some(atom_map) = image_atoms(&centered, numbers, r) else {
                continue;
            };
            let check = |sign: f64| -> bool {
                (0..n_atoms).all(|a| {
                    let b = atom_map[a];
                    let turned = (*r * Vector3::from(moment_vecs[a])) * (det * sign);
                    (turned - Vector3::from(moment_vecs[b])).norm() <= MOMENT_TOLERANCE
                })
            };
            if check(1.) {
                unitary_ops.push(*r);
            } else if check(-1.) {
                anti_count += 1;
            }
        }
        n_unitary_mag = unitary_ops.len().max(1);
        n_anti_mag = anti_count;
        // An axial moment along the axis is kept by the rotations about it and by the inversion
        // and the horizontal mirror, and reversed by the vertical mirrors and the perpendicular
        // half turns: the unitary subgroup of `D*h` is `C*h` and that of `C*v` (or of an atom's
        // rotations about its moment, with the inversion of the atom) `C*`.
        let u_pg: String = if continuous_magnetic {
            if n_atoms == 1 || pg_symbol.starts_with("D*") {
                "C*h".into()
            } else {
                "C*".into()
            }
        } else if unitary_ops.is_empty() {
            "C1".into()
        } else if transverse_linear {
            // The linear classifier would answer `D*h` or `C*v` for the geometry: the group is
            // the finite one of the operations kept.
            let extent = centered.iter().map(|p| p.norm()).fold(0., f64::max);
            schoenflies(&unitary_ops, &Margins::new(MOLECULE_TOLERANCE, extent))
        } else {
            classify_molecular_point_group(&centered, &unitary_ops, linear, MOLECULE_TOLERANCE).0
        };
        unitary_group = u_pg.clone();
        // A count of the sampled operations of a continuous group depends on the sampling, so it
        // is written as the group, as `point_group_operations` does.
        let count = |n: usize| {
            if continuous_magnetic {
                "continuous axial".to_string()
            } else {
                n.to_string()
            }
        };
        let (n_unitary_text, n_anti_text) = (
            count(n_unitary_mag),
            if n_anti_mag == 0 {
                "0".to_string()
            } else {
                count(n_anti_mag)
            },
        );
        let (group_type, tr_text) = if n_anti_mag > 0 {
            (
                "Type III black-white magnetic point group (anti-unitary T*g cosets preserved)",
                "preserved via anti-unitary T*g operations",
            )
        } else {
            (
                "Type I unitary magnetic point group (time reversal T broken)",
                "broken",
            )
        };
        fields.push(("magnetic_symmetry".into(), "present".into()));
        fields.push(("magnetic_group_type".into(), group_type.into()));
        fields.push(("magnetic_point_group".into(), u_pg.clone()));
        fields.push((
            "magnetic_operations".into(),
            format!("{n_unitary_text} unitary, {n_anti_text} anti-unitary"),
        ));
        fields.push(("time_reversal".into(), tr_text.into()));
        fields.push((
            "magnetic_symmetry_discussion".into(),
            format!(
                "Spin polarization/magnetization lowers the molecular symmetry from {pg_symbol} to \
                 {group_type} (unitary subgroup {u_pg}, {n_unitary_text} unitary and \
                 {n_anti_text} anti-unitary operations; time reversal is {tr_text})."
            ),
        ));
    } else {
        fields.push((
            "time_reversal".into(),
            "preserved (Type II nonmagnetic symmetry)".into(),
        ));
    }

    if spin_orbit {
        let dg_u = if continuous && !magnetic && !nonzero_moments {
            "continuous SU(2) double cover (bar_E present)".to_string()
        } else if continuous_magnetic {
            format!("continuous axial magnetic double cover (unitary subgroup {unitary_group})")
        } else {
            let a_str = if !magnetic && !nonzero_moments {
                format!("{}", 2 * n_unitary_mag)
            } else {
                format!("{}", 2 * n_anti_mag)
            };
            format!("{} unitary, {} anti-unitary", 2 * n_unitary_mag, a_str)
        };
        fields.push((
            "spin_orbit_double_group".into(),
            format!("present (SU(2) double cover of {pg_symbol} with bar_E = (E, -1))"),
        ));
        fields.push(("double_group_order".into(), dg_u.clone()));
        fields.push((
            "double_group_discussion".into(),
            format!(
                "Spin-orbit coupling lifts molecular point group {pg_symbol} to its SU(2) double \
                 group ({dg_u}), introducing the 2*pi spin-rotation bar_E. Spinor eigenstates \
                 transform in double-valued half-integer irreps (chi(bar_E) = -d), splitting \
                 spin-orbit coupled levels (j = l +- 1/2) and preserving Kramers degeneracy when \
                 time-reversal or anti-unitary T*g holds."
            ),
        ));
    }

    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_margins_follow_the_tolerance_between_a_floor_and_a_ceiling() {
        // The label's 1e-4 bohr on a molecule that reaches 3 bohr: the floor rules.
        assert_eq!(Margins::new(MOLECULE_TOLERANCE, 3.).matrix, GROUP_TOLERANCE);
        // The orbital tolerance widens them with the tolerance over the reach...
        let wide = Margins::new(ORBITAL_TOLERANCE, 2.);
        assert!((wide.matrix - 2. * ORBITAL_TOLERANCE / 2.).abs() < 1e-15);
        // ...but never to where one operation could be read as another: a tolerance that is large
        // against a tiny reach stops at the ceiling.
        for extent in [1e-3, 1e-1, 0.0] {
            let margins = Margins::new(ORBITAL_TOLERANCE, extent);
            assert_eq!(margins.matrix, matrix_ceiling(), "extent {extent}");
        }
    }

    fn rotation(axis: Vector3<f64>, angle: f64) -> Matrix3<f64> {
        nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(axis), angle)
            .into_inner()
    }

    #[test]
    fn the_orbitals_of_unresolved_operations_are_represented_by_the_identity_alone() {
        let turn = rotation(Vector3::z(), std::f64::consts::PI);
        let found = |resolved| FoundOperations {
            center: Vector3::zeros(),
            centered: vec![Vector3::x(), -Vector3::x()],
            operations: vec![Matrix3::identity(), turn],
            tolerance: ORBITAL_TOLERANCE,
            resolved,
        };
        // Resolved operations are represented as found; unresolved ones, which the label calls
        // `unresolved` and the point group refuses, are represented by the identity only.
        assert_eq!(found(true).orbital_operations().len(), 2);
        assert_eq!(found(false).orbital_operations(), vec![Matrix3::identity()]);
        assert_eq!(found(false).classify().0, UNRESOLVED_GROUP);
    }

    /// Every product of the generators.
    fn closure(generators: &[Matrix3<f64>]) -> Vec<Matrix3<f64>> {
        let mut group = vec![Matrix3::identity()];
        loop {
            let size = group.len();
            for a in group.clone() {
                for g in generators {
                    let product = g * a;
                    if !group.iter().any(|x| (x - product).amax() < 1e-9) {
                        group.push(product);
                    }
                }
            }
            if group.len() == size {
                return group;
            }
        }
    }

    #[test]
    fn the_ceiling_still_tells_the_finest_operations_apart() {
        let margins = Margins::new(1., 1.);
        assert_eq!(margins.matrix, matrix_ceiling());
        let fold = FINEST_FOLD;
        let z = Vector3::z();
        let turn = rotation(z, 2. * std::f64::consts::PI / fold);
        let horizontal = Matrix3::identity() - 2. * z * z.transpose();
        let flip = rotation(Vector3::x(), std::f64::consts::PI);
        // `S12` against a mirror: the trace gap the margin must stay inside.
        let s12 = horizontal * turn;
        let mirror_gap = (s12.trace() - 1.).abs();
        assert!((mirror_gap - 0.268).abs() < 1e-3);
        assert!(margins.trace < mirror_gap, "{} {mirror_gap}", margins.trace);
        // The half-turn axes of `D12` are 15 degrees apart: two axes, never one.
        let neighbor = turn * flip;
        let between = rotation_axis(&flip, &margins).dot(&rotation_axis(&neighbor, &margins));
        assert!(
            between.abs() < margins.same_axis,
            "{between} {}",
            margins.same_axis
        );
        // And the classifier, at the ceiling, names the groups that carry them.
        let d6d = closure(&[s12, flip]);
        assert_eq!(
            (d6d.len(), schoenflies(&d6d, &margins).as_str()),
            (24, "D6d")
        );
        let d12 = closure(&[turn, flip]);
        assert_eq!(
            (d12.len(), schoenflies(&d12, &margins).as_str()),
            (24, "D12")
        );
        let d10 = closure(&[rotation(z, 2. * std::f64::consts::PI / 10.), flip]);
        assert_eq!(
            (d10.len(), schoenflies(&d10, &margins).as_str()),
            (20, "D10")
        );
        // The old ceiling of 0.1 read the `S12` as a mirror (trace margin 0.3 above the 0.268
        // gap) and named `D6d` wrongly.
        let loose = Margins {
            matrix: 0.1,
            same_axis: 0.95,
            perpendicular: 0.3,
            half_turn: 0.4,
            trace: 0.3,
        };
        assert_ne!(schoenflies(&d6d, &loose), "D6d");
    }
}
