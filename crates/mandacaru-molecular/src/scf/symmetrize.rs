//! The projection of the SCF density onto the point group (`ScfOptions::symmetrize`).
//!
//! A closed-shell determinant of a symmetric molecule can leave the point group by a real
//! instability: the aligned water at 0.35 Angstrom breaks both mirrors (Fock moved by 0.62)
//! although every one-body operator keeps them to 3e-13, and its symmetric stationary point is a saddle of the
//! unconstrained problem, 16 mHa above the broken state. The projection
//! `P <- (1/|G|) sum_R U_R P U_R^+` removes the component of the density outside the totally
//! symmetric representation at every iteration, so the SCF returns the best state inside the
//! group: a constraint, not a filter of round-off. It serves restricted and unrestricted
//! Hartree-Fock and the collinear Kohn-Sham loop; an unrestricted state projects each spin density
//! by the same operations, so a spin-broken state that also breaks the group is carried to the
//! symmetric one (or reported unconverged when its own orbitals stay asymmetric).
//!
//! `U_R` is the representation of the operation `R` on the Loewdin orbitals, the orthonormal frame
//! the SCF's densities live in: it is sampled from the basis functions around the atoms
//! ([`crate::symmetry::ao_representations_of`] with the Loewdin matrix as coefficients), and the
//! operations are the exact point group of the geometry ([`PointGroup::of`] at
//! [`MOLECULE_TOLERANCE`]; a linear molecule or an atom gets its exact finite subgroup `D2h` or
//! `C2v`, whose elements are exact operations the sampled basis closes under).
//!
//! The Fock matrix of a projected density commutes with the group, so it is block diagonal in the
//! orbitals that are adapted to the irreps of an Abelian subgroup of exponent two of the group:
//! [`IrrepBlocks`] builds that orthonormal basis once (the projector of each one-dimensional
//! irrep of the subgroup, from the same `U_R`) and [`DensityProjector::diagonalize`] solves each
//! irrep's block on its own, merging the levels by energy. The subgroup is the one the orbital
//! irreps of the molecule choose ([`best_subgroup`], over the multiplets of the core operator,
//! which are the irreps the orbitals will have), so a block is an irrep label of
//! [`crate::irreps::OrbitalIrreps`]. The orbitals come out exactly adapted, the work in the
//! diagonalization drops from `n^3` to the sum of the cubes of the block dimensions, and the
//! blocking is the whole eigensolve of a projected run (no option). When the basis cannot be
//! built, or fails its gates, the record says why and the Fock matrix is solved whole; so it is,
//! at every solve whose Fock matrix has a part between the irreps above
//! [`FOCK_COUPLING_TOLERANCE`] (the record then says so, for the run).
//!
//! The projection is valid only when the grid maps onto itself under every operation: the matrices
//! `U_R` are analytic and know nothing of the grid, so a molecule off the grid's axes (or an
//! applied field) has operations the sampled operators do not keep. Each operation is therefore
//! checked before the SCF starts, on its representation (unitary) and on the core operator it must
//! leave invariant, both to [`SYMMETRIZE_TOLERANCE`], and the SCF refuses by name otherwise.
use super::*;
use crate::point_group::{best_subgroup, PointGroup};
use crate::symmetry::{ao_representations_of, multiplet_characters, MOLECULE_TOLERANCE};

/// The largest entry of the part of a Fock matrix between the irreps (relative to the larger of
/// its entries and 1) that the blocked solve drops: the Fock matrix of a symmetric density couples
/// no two irreps to rounding, and above this the solve is whole, with the reason on the record.
const FOCK_COUPLING_TOLERANCE: f64 = 1e-11;

/// The coupling between the irreps of a Fock matrix above which the blocked solve is whole, in the
/// scalar of the calculation: [`FOCK_COUPLING_TOLERANCE`], or the coupling the scalar's rounding
/// resolves ([`MolecularReal::COUPLING_FLOOR`]) when that is larger.
fn coupling_tolerance<R: MolecularReal>() -> R {
    R::constant(FOCK_COUPLING_TOLERANCE).larger(R::COUPLING_FLOOR)
}

/// [`SYMMETRIZE_TOLERANCE`] in the scalar of the calculation, or the tolerance its sampling of the
/// basis resolves ([`MolecularReal::SYMMETRY_FLOOR`]) when that is larger.
fn symmetrize_tolerance<R: MolecularReal>() -> R {
    R::constant(SYMMETRIZE_TOLERANCE).larger(R::SYMMETRY_FLOOR)
}

/// The largest entry of `U U^T - 1` and of `U h U^T - h` (the latter relative to the larger of the
/// entries of `h` and 1) that an operation may have: the sampled grid operators of an aligned
/// molecule keep their operations to about 1e-12, and a molecule off the grid's axes breaks them at
/// the quadrature error, about 1e-5 or more.
pub const SYMMETRIZE_TOLERANCE: f64 = 1e-8;

/// The group a density was projected onto, as the SCF found it at [`MOLECULE_TOLERANCE`]: the one
/// record the run log reads, so that a nearly symmetric geometry that found only a subgroup is
/// reported as that subgroup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionGroup {
    /// The Schoenflies label (`"D*h"` and `"C*v"` for a linear molecule, `"K_h"` for an atom).
    pub label: String,
    /// The number of operations the projection averages over.
    pub order: usize,
    /// Whether the group is continuous (a linear molecule or an atom): `order` then counts its
    /// exact finite subgroup, which is what the projection used.
    pub continuous: bool,
    /// How the Fock matrix is diagonalized under the projection.
    pub blocking: FockBlocking,
}

/// How a projected SCF diagonalizes the Fock matrix: one irrep at a time, or whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FockBlocking {
    /// One block per one-dimensional irrep of an Abelian subgroup of exponent two of the group.
    Blocked {
        /// The order of the subgroup the irreps belong to.
        order: usize,
        /// The number of basis functions of each irrep, indexed by the signature: bit `j` set
        /// means the generator `j` of the subgroup has the character `-1` (the signature bits of
        /// [`crate::irreps::Signature`]). An irrep without a function has dimension zero.
        dimensions: Vec<usize>,
    },
    /// One eigenproblem of the whole matrix, for the reason given.
    Whole { reason: String },
}

impl ProjectionGroup {
    /// The group as the run log writes it: `C2v, order 4`, or for a continuous group
    /// `D*h, order 8 (its exact finite subgroup)`.
    pub fn describe(&self) -> String {
        let text = format!("{}, order {}", self.label, self.order);
        if self.continuous {
            format!("{text} (its exact finite subgroup)")
        } else {
            text
        }
    }
}

/// The characters of the multiplets of the eigenvectors of `core`, a symmetric operator, under the
/// operations `operators`: the irreps every orbital of a projected SCF falls into, which is what
/// [`best_subgroup`] weighs the subgroups by (the orbital irreps weigh the same irreps).
fn core_multiplets<R: MolecularReal>(
    operators: &[Matrix<R>],
    core: &Matrix<R>,
) -> std::result::Result<Vec<Vec<f64>>, String> {
    if operators.is_empty() {
        return Ok(Vec::new());
    }
    let (_, vectors) = real_eigen(core.map(|v| v.re))
        .map_err(|error| format!("the eigenvectors of the core operator failed: {error}"))?;
    let frame = vectors.map(|v| Complex::new(v, R::ZERO));
    let in_frame: Vec<Matrix<R>> = operators
        .iter()
        .map(|u| frame.adjoint() * u * &frame)
        .collect();
    Ok(multiplet_characters(&in_frame))
}

/// The orthonormal basis of the Loewdin orbitals adapted to the irreps of an Abelian subgroup of
/// exponent two of the point group: the space of each irrep is the range of its projector
/// `(1/|A|) sum_h chi(h) U_h`, built from the one set of `U_R` of the [`DensityProjector`].
struct IrrepBlocks<R: MolecularReal = f64> {
    /// The order of the subgroup.
    order: usize,
    /// The functions of each irrep, indexed by the signature bits.
    dimensions: Vec<usize>,
    /// The irreps that have functions, as the `m x n` orthonormal columns of each.
    spaces: Vec<Matrix<R>>,
}

impl<R: MolecularReal> IrrepBlocks<R> {
    /// The blocks of the Abelian subgroup of exponent two of `group` that resolves the multiplets
    /// of `core` best ([`best_subgroup`], the rule the orbital irreps choose by), whose operations
    /// on the orbitals are `operators` (in the order of `group.operations`), or the reason there
    /// are none. Gated by [`SYMMETRIZE_TOLERANCE`]: every irrep projector must have eigenvalues 0
    /// and 1 (the sampled representation is a representation of the subgroup), the blocks must
    /// fill the space, and the core operator `core` (of magnitude `scale`) must have no part
    /// between irreps.
    fn of(
        group: &PointGroup,
        operators: &[Matrix<R>],
        core: &Matrix<R>,
        scale: R,
    ) -> std::result::Result<Self, String> {
        let tolerance = symmetrize_tolerance::<R>();
        let candidates = group.abelian_subgroups();
        let characters = core_multiplets(operators, core)?;
        let subgroup = best_subgroup(&candidates, &characters)
            .map(|position| &candidates[position])
            .filter(|subgroup| subgroup.order() > 1)
            .ok_or_else(|| {
                format!(
                    "the point group {} has no Abelian subgroup of exponent two beyond the \
                     identity (no half turn or mirror), so there are no one-dimensional irreps \
                     to block by",
                    group.label
                )
            })?;
        let m = core.nrows();
        let count = 1usize << subgroup.generators.len();
        let mut dimensions = vec![0; count];
        let mut spaces = Vec::new();
        for signature in 0..count {
            let mut projector = DMatrix::<R>::zeros(m, m);
            for (position, &element) in subgroup.elements.iter().enumerate() {
                let sign = R::constant(f64::from(subgroup.sign(position, signature)));
                projector += operators[element].map(|v| v.re) * sign;
            }
            projector /= R::constant(subgroup.order() as f64);
            let projector = (&projector + projector.transpose()) * R::constant(0.5);
            let (values, vectors) = real_eigen(projector)
                .map_err(|error| format!("the projector of irrep {signature} failed: {error}"))?;
            let mut dimension = 0;
            for &value in &values {
                if value.mag() <= tolerance {
                    continue;
                }
                if (value - R::ONE).mag() > tolerance {
                    return Err(format!(
                        "the projector of irrep {signature} of the order {} subgroup of the \
                         point group {} has an eigenvalue {value:.3e}, not 0 or 1 (tolerance \
                         {tolerance:.0e}): the sampled operations are not a \
                         representation of the subgroup",
                        subgroup.order(),
                        group.label
                    ));
                }
                dimension += 1;
            }
            dimensions[signature] = dimension;
            if dimension > 0 {
                spaces.push(
                    vectors
                        .columns(m - dimension, dimension)
                        .map(|v| Complex::new(v, R::ZERO)),
                );
            }
        }
        if dimensions.iter().sum::<usize>() != m {
            return Err(format!(
                "the irreps of the order {} subgroup of the point group {} hold {} of the {m} \
                 basis functions",
                subgroup.order(),
                group.label,
                dimensions.iter().sum::<usize>()
            ));
        }
        let blocks = Self {
            order: subgroup.order(),
            dimensions,
            spaces,
        };
        let between = blocks.between(core) / scale;
        if between > tolerance {
            return Err(format!(
                "the core operator has a part {between:.3e} (relative) between the irreps of \
                 the order {} subgroup of the point group {} (tolerance \
                 {tolerance:.0e})",
                blocks.order, group.label
            ));
        }
        Ok(blocks)
    }

    /// The largest entry of the part of `matrix` between different irreps.
    fn between(&self, matrix: &Matrix<R>) -> R {
        let mut within = Matrix::<R>::zeros(matrix.nrows(), matrix.ncols());
        for basis in &self.spaces {
            within += basis * (basis.adjoint() * matrix * basis) * basis.adjoint();
        }
        (matrix - within)
            .iter()
            .map(|v| v.re.hyp(v.im))
            .fold(R::ZERO, R::larger)
    }

    /// The record of the blocks the SCF reports.
    fn record(&self) -> FockBlocking {
        FockBlocking::Blocked {
            order: self.order,
            dimensions: self.dimensions.clone(),
        }
    }

    /// The eigenpairs of the part of `f` inside the irreps, ascending: the block of each irrep is
    /// solved on its own and the levels are merged by energy (ties by irrep, then by place), so
    /// an aufbau filling of the first columns reads the same order as the whole solver's.
    fn diagonalize(&self, f: &Matrix<R>) -> Result<(Vec<R>, Matrix<R>)> {
        let mut levels: Vec<(R, usize, usize)> = Vec::with_capacity(f.nrows());
        let mut orbitals = Vec::with_capacity(self.spaces.len());
        for (space, basis) in self.spaces.iter().enumerate() {
            let (values, vectors) = eigen(hermitian(basis.adjoint() * f * basis))?;
            levels.extend(values.iter().enumerate().map(|(j, &e)| (e, space, j)));
            orbitals.push(basis * vectors);
        }
        levels.sort_by(|a, b| a.0.total_order(b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let energies = levels.iter().map(|level| level.0).collect();
        let c = Matrix::<R>::from_fn(f.nrows(), f.nrows(), |i, j| {
            let (_, space, column) = levels[j];
            orbitals[space][(i, column)]
        });
        Ok((energies, c))
    }
}

/// The operations of a point group on the Loewdin orbitals, for the density projection and for the
/// symmetric subspace of the orbital Hessian.
pub(crate) struct DensityProjector<R: MolecularReal = f64> {
    /// `U_R` for each element of the group, real orthogonal.
    operators: Vec<Matrix<R>>,
    /// The group the operators are the elements of.
    pub(crate) group: ProjectionGroup,
    /// The irrep blocks of the Fock matrix, when they could be built (`group.blocking` says).
    blocks: Option<IrrepBlocks<R>>,
    /// The largest part (relative) between the irreps of a matrix that a solve of this run found
    /// above [`FOCK_COUPLING_TOLERANCE`] and so solved whole; `None` while every solve was
    /// blocked.
    coupled: Mutex<Option<R>>,
    _memory: Reservation,
}

impl<R: MolecularReal> DensityProjector<R> {
    /// The eigenpairs (ascending) of the Hermitian matrix `f` of the projected state (a Fock
    /// matrix, or a density whose natural orbitals are wanted): block by block when the
    /// `projector` has irrep blocks and `f` has no part between them above
    /// [`FOCK_COUPLING_TOLERANCE`], the whole matrix otherwise (`None` included, which calls
    /// exactly the eigen solver of the unprojected run; a coupled matrix is remembered for
    /// [`Self::record`]). Every eigensolve of a projected SCF whose orbitals are used goes through
    /// this one function.
    pub(crate) fn diagonalize(
        projector: Option<&Arc<Self>>,
        f: Matrix<R>,
    ) -> Result<(Vec<R>, Matrix<R>)> {
        let Some((projector, blocks)) =
            projector.and_then(|p| p.blocks.as_ref().map(|blocks| (p, blocks)))
        else {
            return solve_fock(f, eigen);
        };
        let scale = f.iter().map(|v| v.re.hyp(v.im)).fold(R::ONE, R::larger);
        let coupling = blocks.between(&f) / scale;
        if coupling > coupling_tolerance::<R>() {
            let mut worst = projector
                .coupled
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *worst = Some(worst.map_or(coupling, |seen| seen.larger(coupling)));
            drop(worst);
            return solve_fock(f, eigen);
        }
        solve_fock(f, |f| blocks.diagonalize(&f))
    }

    /// The group as a state records it at the end of the run: its blocking is whole, with the
    /// reason, when any solve of the run found a matrix coupling the irreps and was solved whole.
    pub(crate) fn record(&self) -> ProjectionGroup {
        let mut group = self.group.clone();
        let worst = *self
            .coupled
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(coupling) = worst {
            group.blocking = FockBlocking::Whole {
                reason: format!(
                    "a Fock matrix of the run had a part {coupling:.3e} (relative) between the \
                     irreps, above {:.0e}: that solve was whole",
                    coupling_tolerance::<R>()
                ),
            };
        }
        group
    }

    /// The spin densities `d` projected, or `d` itself (untouched, so an unprojected run keeps
    /// every bit) without a `projector`. Every SCF loop, Hartree-Fock and Kohn-Sham, projects
    /// through this one function.
    pub(crate) fn project_all(projector: Option<&Arc<Self>>, d: Vec<Matrix<R>>) -> Vec<Matrix<R>> {
        match projector {
            Some(projector) => d.iter().map(|d| projector.project(d)).collect(),
            None => d,
        }
    }

    /// The largest entry by which the projection moved the densities: `raw` against its
    /// `projected` image. Zero when the orbitals' own density is already symmetric.
    pub(crate) fn asymmetry(raw: &[Matrix<R>], projected: &[Matrix<R>]) -> R {
        raw.iter()
            .zip(projected)
            .flat_map(|(a, b)| {
                a.iter().zip(b).map(|(a, b)| {
                    let difference = a - b;
                    difference.re.hyp(difference.im)
                })
            })
            .fold(R::ZERO, R::larger)
    }

    /// `(1/|G|) sum_R U_R d U_R^+`.
    pub(crate) fn project(&self, d: &Matrix<R>) -> Matrix<R> {
        let mut sum = Matrix::<R>::zeros(d.nrows(), d.ncols());
        for u in &self.operators {
            sum += u * d * u.adjoint();
        }
        sum / Complex::new(R::constant(self.operators.len() as f64), R::ZERO)
    }

    /// The totally symmetric part of the occupied-virtual rotation `x` (`(m - n) x n`) of the
    /// orbitals `c` (the `n` occupied columns first): `c_v^+ [(1/|G|) sum_R U_R c_v x c_o^+ U_R^+] c_o`.
    /// An orthogonal projection when the occupied and the empty space are invariant, which is
    /// what the Hessian of a projected state asks of it.
    pub(crate) fn symmetric_rotation(&self, c: &Matrix<R>, n: usize, x: &Matrix<R>) -> Matrix<R> {
        let m = c.ncols();
        let occupied = c.columns(0, n).into_owned();
        let empty = c.columns(n, m - n).into_owned();
        let generator = &empty * x * occupied.adjoint();
        empty.adjoint() * self.project(&generator) * occupied
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The density projector of `options`, or `None` when they do not ask for one. Raises, by
    /// name, when the request is one the projection does not serve: a spinor or generalized
    /// state, a supercell or a PAW molecule, and a group whose operations the grid does not
    /// keep. The collinear densities of both spins are projected by the same operations.
    pub(crate) fn density_projector(
        &self,
        method: SpinRep,
        options: &ScfOptions,
    ) -> Result<Option<Arc<DensityProjector<R>>>> {
        if !options.symmetrize {
            return Ok(None);
        }
        let refuse = |why: &str| {
            Err(mandacaru_math::Error::Unsupported(format!(
                "SCF symmetrization (scf_options symmetrize=True) is refused: {why}"
            )))
        };
        if method == SpinRep::Spinor {
            return refuse(
                "it projects the collinear densities (restricted and unrestricted Hartree-Fock \
                 and Kohn-Sham); a generalized or spinor state mixes the spin channels and is \
                 not projected",
            );
        }
        if self.supercell.is_some() || self.paw_supercell.is_some() {
            return refuse("a periodic supercell has its own space-group representations");
        }
        if self.corrections.is_some() {
            return refuse("a PAW molecule's overlap and density carry augmentation terms the projection does not rotate");
        }
        let max_l = self
            .basis
            .orbitals
            .iter()
            .map(|orbital| orbital.l)
            .max()
            .unwrap_or(0);
        let group = PointGroup::of(
            self.geometry.positions(),
            self.geometry.numbers(),
            MOLECULE_TOLERANCE,
            max_l,
        )?;
        if group.operations.len() == 1 {
            return refuse(&format!(
                "there is no point group to project onto: the geometry has only the identity at \
                 {MOLECULE_TOLERANCE:.0e} bohr ({}); a molecule with no symmetry has nothing to \
                 restore",
                group.label
            ));
        }
        let m = self.m();
        let tolerance = symmetrize_tolerance::<R>();
        let memory = self.context.reserve(product(&[
            group.operations.len() + 2,
            m,
            m,
            2 * std::mem::size_of::<R>(),
        ])?)?;
        let sampler = ao_representations_of(self, self.lowdin.map(|v| Complex::new(v, R::ZERO)))?;
        let core = Matrix::<R>::from_fn(m, m, |i, j| {
            Complex::new(self.one.as_slice()[i * m + j], R::ZERO)
        });
        let scale = core.iter().map(|v| v.re.hyp(v.im)).fold(R::ONE, R::larger);
        let moving = PointGroup::<R>::narrowed(&group);
        let mut operators = Vec::with_capacity(group.operations.len());
        for (index, operation) in moving.operations.iter().enumerate() {
            let u = sampler.representation(&moving.center, operation);
            let name = format!(
                "operation {} of {} of the point group {}",
                index + 1,
                group.operations.len(),
                group.label
            );
            let imaginary = u.iter().map(|v| v.im.mag()).fold(R::ZERO, R::larger);
            let unitary = (&u * u.adjoint() - Matrix::<R>::identity(m, m))
                .iter()
                .map(|v| v.re.hyp(v.im))
                .fold(R::ZERO, R::larger);
            if imaginary > tolerance || unitary > tolerance {
                return refuse(&format!(
                    "the representation of {name} on the basis is not a real orthogonal matrix \
                     (imaginary part {imaginary:.3e}, |U U^T - 1| {unitary:.3e}, tolerance \
                     {tolerance:.0e}): the grid's overlap does not keep the operation \
                     (a molecule off the grid's axes) or the basis is not closed under it"
                ));
            }
            let moved = (&u * &core * u.adjoint() - &core)
                .iter()
                .map(|v| v.re.hyp(v.im))
                .fold(R::ZERO, R::larger)
                / scale;
            if moved > tolerance {
                return refuse(&format!(
                    "the grid does not map onto itself under {name}: the core operator moves by \
                     {moved:.3e} (relative, tolerance {tolerance:.0e}); align the \
                     molecule with the grid axes"
                ));
            }
            operators.push(u.map(|v| Complex::new(v.re, R::ZERO)));
        }
        let (blocks, blocking) = match IrrepBlocks::of(&group, &operators, &core, scale) {
            Ok(blocks) => {
                let blocking = blocks.record();
                (Some(blocks), blocking)
            }
            Err(reason) => (None, FockBlocking::Whole { reason }),
        };
        Ok(Some(Arc::new(DensityProjector {
            operators,
            group: ProjectionGroup {
                label: group.label.clone(),
                order: group.operations.len(),
                continuous: group.continuous,
                blocking,
            },
            blocks,
            coupled: Mutex::new(None),
            _memory: memory,
        })))
    }
}

#[cfg(test)]
mod tests;
