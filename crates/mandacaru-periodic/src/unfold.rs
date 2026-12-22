//! The tetrahedron density of states from the irreducible zone of the k mesh.
//!
//! The tetrahedron method needs the bands on the whole Gamma-centered mesh, but a crystal whose
//! setup kept space-group operations has the same bands at every point of a star: the Hamiltonian at
//! `W^-T k` is unitarily equivalent to the one at `k` (`x -> W x + t` in fractional coordinates,
//! `k' = W^-T k` in fractional wave vectors, the convention of `star.rs`), and time reversal pairs
//! `k` with `-k` for a scalar crystal. So the crystal is diagonalized once per star, at its
//! representative, and the eigenvalues are copied to the whole mesh; the integration is the
//! unchanged [`TetrahedronMesh::spin_summed`].
//!
//! A projected density follows the same copy, with one rule: it is resolved by `(atom, l)` shell.
//! The weight of a shell is a sum over the `m` of its orbitals, which a rotation leaves unchanged
//! (`sum_m |T^l y|^2 = sum_m |y|^2`), so the weight at the image point is the weight at the
//! representative with its atom replaced by the atom the operation sends it to; time reversal
//! changes nothing. No per-orbital (`m`-resolved) channel is offered, so no `T^l` is needed. The
//! weight of one band inside a degenerate set is not gauge independent, so it is replaced by the
//! mean over the set ([`average_degenerate`]) on every route, the whole mesh included.
//!
//! The group is the one the setup kept: the operations of the crystal's description, filtered to
//! those that map the DOS mesh onto itself (the DOS mesh need not be the SCF mesh). A reduced zone
//! is requested ([`Reduction::of`]) and refused by name, never replaced by the whole mesh, for a
//! hybrid functional (the exchange is formed over the whole mesh), for a spinor crystal (the spin
//! rotation and the magnetic group's time reversal are not unfolded here) and for a crystal that
//! stores no operations. [`Reduction::whole`] is the route that diagonalizes every point.
//!
//! The eigenvalues of the independent diagonalizations along a star agree to the round-off of the
//! engine's basis and grid, not to the machine's: the tetrahedron formula divides by the corner
//! spacings, so the density from the zone differs from the whole mesh by that floor (measured in
//! `tests/periodic/periodic_unfolded_dos.rs`), which is why the reduced route is opt-in.
use super::{
    analysis, invalid,
    real::PeriodicReal,
    setup::{symmetry::MeshIntegers, PeriodicSetup},
    spectrum::{self, Mesh},
    tetrahedron::TetrahedronMesh,
    Crystal, PeriodicResult,
};
use mandacaru_math::{
    derived::energy_axis, product, raised_tolerance, units::HARTREE_TO_EV, Context, Error, Result,
};
use nalgebra::{Matrix3, Vector3};
use std::collections::HashMap;

/// Bands closer than this (Hartree) form one degenerate set, whose projections are averaged.
pub const DEGENERATE: f64 = 1e-8;

/// Why a hybrid crystal has no irreducible zone.
pub const HYBRID: &str = "the irreducible zone is not available for a hybrid functional: its exact exchange is formed over the whole mesh";
/// Why a spinor crystal has no irreducible zone.
pub const SPINOR: &str = "the irreducible zone is not available for a spinor crystal: its spin rotation and magnetic time reversal are not unfolded";
/// Why a crystal with no stored operation has no irreducible zone.
pub const NO_OPERATIONS: &str = "the irreducible zone needs the symmetry operations of the setup, and this crystal kept no symmetry operations (symmetry=False, or a crystal with none)";

/// The operation (an index into the operations of a [`Reduction`], 0 the identity) that carries a
/// representative to a mesh point, and whether time reversal follows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub operation: usize,
    pub reversed: bool,
}

/// The mesh of a density of states and the stars it stands for.
pub struct Reduction {
    pub size: [usize; 3],
    /// `full` is the whole mesh, `points` one representative per star, `mapping` the star of each
    /// mesh point.
    pub mesh: Mesh,
    /// For every mesh point, how its representative reaches it.
    pub images: Vec<Image>,
    /// The atom each atom goes to under operation `o` (`atom_maps[0]` is empty: the identity).
    atom_maps: Vec<Vec<usize>>,
    /// The action `(W^-T, anti_unitary)` of operation `o` on fractional wave vectors (the identity
    /// first, as in [`Image::operation`]): a point of a star is `(-1)^reversed * W^-T * representative`.
    pub actions: Vec<(Matrix3<f64>, bool)>,
    /// The fractional translation of operation `o` (zero for the identity).
    pub translations: Vec<[f64; 3]>,
    /// The distinct rotations (with their anti-unitary flag) that reduced the mesh; 1 for the whole.
    pub operations: usize,
}

/// Why crystal `c` has no irreducible zone, or `None` when its stored operations may reduce a
/// mesh: the one eligibility rule of every reduction by the space group (the density of states,
/// the dielectric function, the screening of a Wannier downfold). A crystal is declined for a
/// hybrid functional, for a spinor, and for a setup that kept no operations, in this order.
pub fn declined<R: PeriodicReal>(c: &Crystal<R>) -> Result<Option<&'static str>> {
    if c.screened_exchange()?.is_some() {
        return Ok(Some(HYBRID));
    }
    if c.spinor {
        return Ok(Some(SPINOR));
    }
    if c.description
        .as_ref()
        .and_then(|d| d.operations.as_ref())
        .is_none()
    {
        return Ok(Some(NO_OPERATIONS));
    }
    Ok(None)
}

/// The integer matrix `C` of an operation's action `A` (`W^-T`, integer) on the integer
/// coordinates of a mesh of `size` points per axis: a cell index `n = size * k` and the supercell
/// frequencies `m = size * Q` both go to `C n` with `C_ab = A_ab size_a / size_b`. For
/// `size = [1, 1, 1]` it is `A` itself, the action on the integer coordinates `m` of reciprocal
/// lattice vectors `G = B m`, exactly. `None` where `C` is not an integer matrix (the operation
/// then does not carry the mesh onto itself in whole steps).
pub fn integer_action(action: &Matrix3<f64>, size: [usize; 3]) -> Option<[[i64; 3]; 3]> {
    let mut out = [[0i64; 3]; 3];
    for (a, row) in out.iter_mut().enumerate() {
        for (b, v) in row.iter_mut().enumerate() {
            let scaled = action[(a, b)] * size[a] as f64 / size[b] as f64;
            if (scaled - scaled.round()).abs() > 1e-9 {
                return None;
            }
            *v = scaled.round() as i64;
        }
    }
    Some(out)
}

impl Reduction {
    /// The mesh of crystal `c` reduced by the operations its setup kept; `Unsupported` by name
    /// where the crystal cannot be reduced (see the module).
    pub fn of<R: PeriodicReal>(c: &Crystal<R>, size: [usize; 3], gamma: bool) -> Result<Self> {
        Self::admitting(c, size, gamma, true, &|_, _, _| true)
    }

    /// [`Reduction::of`] over the operations a caller's own invariance admits: `admits(W^-T,
    /// anti_unitary, translation)` of each distinct operation that keeps the mesh, and
    /// `time_reversal` for the pairing of `k` with `-k` of a scalar crystal (a magnetic group
    /// carries its own).
    pub fn admitting<R: PeriodicReal>(
        c: &Crystal<R>,
        size: [usize; 3],
        gamma: bool,
        time_reversal: bool,
        admits: &dyn Fn(&Matrix3<f64>, bool, [f64; 3]) -> bool,
    ) -> Result<Self> {
        let ctx = &c.context;
        if let Some(why) = declined(c)? {
            return Err(Error::Unsupported(why.into()));
        }
        let Some(stored) = c.description.as_ref().and_then(|d| d.operations.as_ref()) else {
            return Err(Error::Unsupported(NO_OPERATIONS.into()));
        };
        let flags = stored.anti_unitary.as_deref();
        // An operation that exchanges the spin channels maps a band of one channel onto a band of
        // the other, which the copy below does not follow: the star is built from the operations
        // that keep every moment.
        let flips = super::solver::spin_flips(c)?;
        let integers = MeshIntegers::new(size, gamma)?;
        // One entry per distinct (rotation, anti-unitary) that keeps the mesh: its operation.
        let mut distinct: Vec<([i32; 9], bool, usize)> = Vec::new();
        for (index, rotation) in stored.rotations.iter().enumerate() {
            if flips.is_some_and(|f| f[index]) {
                continue;
            }
            let anti = flags.is_some_and(|f| f[index]);
            if distinct.iter().any(|d| d.0 == *rotation && d.1 == anti) {
                continue;
            }
            if integers.preserved_by_signed(&Matrix3::from_row_slice(rotation), anti)
                && admits(&k_action(rotation)?, anti, stored.translations[index])
            {
                distinct.push((*rotation, anti, index));
            }
        }
        let magnetic = flags.is_some();
        let mesh = if magnetic {
            let signed: Vec<_> = distinct.iter().map(|d| (d.0, d.1)).collect();
            spectrum::magnetic_mesh(ctx, size, gamma, &signed)?
        } else {
            let rotations: Vec<_> = distinct.iter().map(|d| d.0).collect();
            spectrum::mesh(ctx, size, gamma, &rotations, time_reversal)?
        };
        // The identity first, so every representative reaches itself without an operation.
        let mut actions = vec![(Matrix3::identity(), false)];
        let mut atom_maps = vec![Vec::new()];
        let mut translations = vec![[0.; 3]];
        for (rotation, anti, index) in &distinct {
            actions.push((k_action(rotation)?, *anti));
            atom_maps.push(stored.atom_maps[*index].clone());
            translations.push(stored.translations[*index]);
        }
        let images = find_images(ctx, &mesh, &actions, magnetic, time_reversal)?;
        Ok(Self {
            size,
            mesh,
            images,
            atom_maps,
            actions,
            translations,
            operations: distinct.len(),
        })
    }

    /// Every mesh point is its own representative.
    pub fn whole(ctx: &Context, size: [usize; 3], gamma: bool) -> Result<Self> {
        let mesh = spectrum::mesh(ctx, size, gamma, &[], false)?;
        let actions = vec![(Matrix3::identity(), false)];
        let images = find_images(ctx, &mesh, &actions, true, false)?;
        Ok(Self {
            size,
            mesh,
            images,
            atom_maps: vec![Vec::new()],
            actions,
            translations: vec![[0.; 3]],
            operations: 1,
        })
    }

    /// For every operation, the index of the shell each shell goes to.
    fn shell_permutations(&self, groups: &[(usize, usize)]) -> Result<Vec<Vec<usize>>> {
        self.atom_maps
            .iter()
            .map(|map| {
                groups
                    .iter()
                    .map(|&(atom, l)| {
                        let image = if map.is_empty() {
                            atom
                        } else {
                            *map.get(atom).ok_or_else(|| {
                                invalid("an atom map does not list every atom of the crystal")
                            })?
                        };
                        groups.binary_search(&(image, l)).map_err(|_| {
                            invalid("an operation sends a shell onto an atom that lacks it")
                        })
                    })
                    .collect()
            })
            .collect()
    }
}

/// The action of the operation with real-space rotation `W` (`x -> W x + t`) on fractional wave
/// vectors: `k' = W^-T k`.
fn k_action(rotation: &[i32; 9]) -> Result<Matrix3<f64>> {
    let w = Matrix3::from_row_slice(&rotation.map(f64::from));
    let inverse = w
        .try_inverse()
        .ok_or_else(|| invalid("a symmetry rotation is singular"))?;
    Ok(inverse.transpose().map(f64::round))
}

/// Carries every representative along `actions` (`(W^-T, anti_unitary)`, the identity first) and
/// records, for each mesh point, the first operation that reaches it. A `magnetic` group applies an
/// operation as it is flagged; otherwise time reversal follows every operation as well when
/// `time_reversal` says the crystal pairs `k` with `-k`.
fn find_images(
    ctx: &Context,
    mesh: &Mesh,
    actions: &[(Matrix3<f64>, bool)],
    magnetic: bool,
    time_reversal: bool,
) -> Result<Vec<Image>> {
    let n = mesh.full.len();
    let _memory = ctx.reserve(product(&[n, 96])?)?;
    let lookup: HashMap<[i64; 3], usize> = mesh
        .full
        .iter()
        .enumerate()
        .map(|(i, p)| (spectrum::key(*p), i))
        .collect();
    let mut images: Vec<Option<Image>> = vec![None; n];
    for (star, point) in mesh.points.iter().enumerate() {
        for (operation, (action, anti)) in actions.iter().enumerate() {
            let reversals: &[bool] = match (magnetic, anti) {
                (true, true) => &[true],
                (true, false) => &[false],
                (false, _) if time_reversal => &[false, true],
                (false, _) => &[false],
            };
            for &reversed in reversals {
                let sign = if reversed { -1. } else { 1. };
                let moved = action * Vector3::from(*point) * sign;
                let j = *lookup.get(&spectrum::key(moved.into())).ok_or_else(|| {
                    invalid("a symmetry operation carries a mesh point off the mesh")
                })?;
                if mesh.mapping[j] != star {
                    return Err(invalid(
                        "a symmetry operation carries a point out of its star",
                    ));
                }
                images[j].get_or_insert(Image {
                    operation,
                    reversed,
                });
            }
        }
    }
    images
        .into_iter()
        .map(|image| image.ok_or_else(|| invalid("a mesh point is reached by no operation")))
        .collect()
}

/// Replaces the weights of every degenerate set of bands by their mean. `weights` is
/// `(bands, groups)` of one `(spin, k)`; `eigenvalues` ascends.
pub fn average_degenerate<R: PeriodicReal>(eigenvalues: &[R], weights: &mut [R], groups: usize) {
    let bands = eigenvalues.len();
    let closest = raised_tolerance::<R>(DEGENERATE, 16);
    let mut start = 0;
    while start < bands {
        let mut end = start + 1;
        while end < bands && eigenvalues[end] - eigenvalues[end - 1] <= closest {
            end += 1;
        }
        if end - start > 1 {
            for g in 0..groups {
                let mean = (start..end).map(|b| weights[b * groups + g]).sum::<R>()
                    / R::constant((end - start) as f64);
                for b in start..end {
                    weights[b * groups + g] = mean;
                }
            }
        }
        start = end;
    }
}

/// The `(atom, l)` shells of the crystal's orbitals, sorted, and the shell of each band row.
struct Shells {
    groups: Vec<(usize, usize)>,
    row_group: Vec<usize>,
}

impl Shells {
    fn of<R: PeriodicReal>(c: &Crystal<R>) -> Result<Self> {
        let description = c.description.as_ref().ok_or_else(|| {
            invalid(
                "a projected density needs the atom-to-orbital labels of the crystal's description",
            )
        })?;
        if description.function_atom.len() != c.m || description.function_table.len() != c.m {
            return Err(invalid("the description does not label every orbital"));
        }
        let mut labels = Vec::with_capacity(c.m);
        for (&atom, &table) in description
            .function_atom
            .iter()
            .zip(&description.function_table)
        {
            let table = description
                .tables
                .get(table)
                .ok_or_else(|| invalid("an orbital names a table the description lacks"))?;
            labels.push((atom, table.l));
        }
        let mut groups = labels.clone();
        groups.sort_unstable();
        groups.dedup();
        let row_group = (0..c.bands())
            .map(|row| {
                groups
                    .binary_search(&labels[row % c.m])
                    .map_err(|_| invalid("an orbital has no shell"))
            })
            .collect::<Result<_>>()?;
        Ok(Self { groups, row_group })
    }
}

/// The energy axis of a density of states.
pub enum Axis<'a> {
    /// These energies (eV).
    Given(&'a [f64]),
    /// `npoints` evenly spaced over the bands widened by `margin_ev` on each side.
    Spanning { npoints: usize, margin_ev: f64 },
}

/// A density of states, summed over spin and times the degeneracy.
pub struct Dos {
    /// The energy axis (eV).
    pub axis: Vec<f64>,
    /// States per eV per cell.
    pub dos: Vec<f64>,
    /// States per cell below each energy.
    pub integrated: Vec<f64>,
    /// `(axis, groups)`, states per eV per cell, with a projected request.
    pub projected: Option<Vec<f64>>,
    /// The `(atom, l)` shell of each projected column.
    pub groups: Vec<(usize, usize)>,
    /// The k-points diagonalized (once per spin) and the points of the whole mesh.
    pub representatives: usize,
    pub points: usize,
    pub operations: usize,
}

/// The tetrahedron density of states of `result` on `reduction`'s mesh: the crystal is
/// diagonalized at the representatives and the bands (and shell projections) are unfolded.
///
/// The levels (the reported bands of [`analysis::bands_at`], each an exact float32 value at that
/// precision), the shell weights and the integration are held and summed in the scalar `R`; the
/// reported density is the float64 [`Dos`].
pub fn tetrahedron_dos<R: PeriodicReal>(
    c: &Crystal<R>,
    setup: &PeriodicSetup,
    result: &PeriodicResult<R>,
    reduction: &Reduction,
    axis: Axis<'_>,
    projected: bool,
) -> Result<Dos>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = &c.context;
    let mesh = &reduction.mesh;
    let rows: [f64; 9] = setup
        .lattice
        .as_slice()
        .try_into()
        .map_err(|_| invalid("the lattice must be 3 x 3"))?;
    let tetrahedra = TetrahedronMesh::from_cell_rows(reduction.size, &rows)?;
    // Before any diagonalization: a mesh that is not Gamma-centered is refused here.
    tetrahedra.indices(&mesh.full)?;
    let shells = if projected {
        Some(Shells::of(c)?)
    } else {
        None
    };
    let (n, stars, bands, spins) = (mesh.full.len(), mesh.points.len(), c.bands(), c.spins);
    // Read from the bands this result kept for the same list, or the crystal's own points when the
    // list is theirs; formed (and kept) otherwise.
    let solved = analysis::bands_at(c, setup, result, &mesh.points)?;
    let axis_ev = match axis {
        Axis::Given(energies) => energies.to_vec(),
        Axis::Spanning { npoints, margin_ev } => {
            energy_axis(&solved.eigenvalues, npoints, margin_ev, 1.)?
        }
    };
    let axis: Vec<R> = axis_ev
        .iter()
        .map(|e| R::constant(e / HARTREE_TO_EV))
        .collect();
    let unfolding = ctx.stage("dos unfolding");
    let mut eigenvalues = ctx.allocate::<R>(product(&[spins, n, bands])?)?;
    for s in 0..spins {
        for (i, &star) in mesh.mapping.iter().enumerate() {
            let from = (s * stars + star) * bands;
            let to = (s * n + i) * bands;
            for (slot, &level) in eigenvalues.as_mut_slice()[to..to + bands]
                .iter_mut()
                .zip(&solved.eigenvalues[from..from + bands])
            {
                *slot = R::constant(level);
            }
        }
    }
    drop(unfolding);
    let shell_weights = ctx.stage("dos shell weights");
    let weights = match &shells {
        Some(shells) => {
            let groups = shells.groups.len();
            let mut star_weights = vec![R::ZERO; product(&[spins, stars, bands, groups])?];
            for task in 0..spins * stars {
                let block = &mut star_weights[task * bands * groups..(task + 1) * bands * groups];
                for (row, &group) in shells.row_group.iter().enumerate() {
                    for band in 0..bands {
                        block[band * groups + group] +=
                            R::constant(solved.projections[(task * bands + row) * bands + band]);
                    }
                }
                let levels: Vec<R> = solved.eigenvalues[task * bands..(task + 1) * bands]
                    .iter()
                    .map(|&level| R::constant(level))
                    .collect();
                average_degenerate(&levels, block, groups);
            }
            let permutations = reduction.shell_permutations(&shells.groups)?;
            let mut unfolded = ctx.allocate::<R>(product(&[spins, n, bands, groups])?)?;
            for s in 0..spins {
                for (i, (&star, image)) in mesh.mapping.iter().zip(&reduction.images).enumerate() {
                    let permutation = &permutations[image.operation];
                    for band in 0..bands {
                        let from = ((s * stars + star) * bands + band) * groups;
                        let to = ((s * n + i) * bands + band) * groups;
                        for (group, &moved) in permutation.iter().enumerate() {
                            unfolded.as_mut_slice()[to + moved] = star_weights[from + group];
                        }
                    }
                }
            }
            Some((unfolded, groups))
        }
        None => None,
    };
    drop(shell_weights);
    let integration = ctx.stage("dos tetrahedron integration");
    let (dos, integrated, projection) = tetrahedra.spin_summed(
        &mesh.full,
        eigenvalues.as_slice(),
        spins,
        bands,
        weights
            .as_ref()
            .map(|(values, groups)| (values.as_slice(), *groups)),
        R::constant(c.degeneracy()),
        &axis,
    )?;
    drop(integration);
    let per_ev = |values: Vec<R>| -> Vec<f64> {
        values
            .into_iter()
            .map(|v| (v / R::constant(HARTREE_TO_EV)).report())
            .collect()
    };
    Ok(Dos {
        axis: axis_ev,
        dos: per_ev(dos),
        integrated: integrated.into_iter().map(|v| v.report()).collect(),
        projected: projection.map(per_ev),
        groups: shells.map(|s| s.groups).unwrap_or_default(),
        representatives: stars,
        points: n,
        operations: reduction.operations,
    })
}
