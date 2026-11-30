//! The projection of the SCF density onto the point group (`ScfOptions::symmetrize`, SY-1.2).
//!
//! A closed-shell determinant of a symmetric molecule can leave the point group by a real
//! instability: SD-10's 0.35 Angstrom water breaks both mirrors (Fock moved by 0.62) although every
//! one-body operator keeps them to 3e-13, and its symmetric stationary point is a saddle of the
//! unconstrained problem, 16 mHa above the broken state. The projection
//! `P <- (1/|G|) sum_R U_R P U_R^+` removes the component of the density outside the totally
//! symmetric representation at every iteration, so the SCF returns the best state inside the
//! group: a constraint, not a filter of round-off.
//!
//! `U_R` is the representation of the operation `R` on the Loewdin orbitals, the orthonormal frame
//! the SCF's densities live in: it is sampled from the basis functions around the atoms
//! ([`crate::symmetry::ao_representations_of`] with the Loewdin matrix as coefficients), and the
//! operations are the exact point group of the geometry ([`PointGroup::of`] at
//! [`MOLECULE_TOLERANCE`]; a linear molecule or an atom gets its exact finite subgroup `D2h` or
//! `C2v`, whose elements are exact operations the sampled basis closes under).
//!
//! The projection is valid only when the grid maps onto itself under every operation: the matrices
//! `U_R` are analytic and know nothing of the grid, so a molecule off the grid's axes (or an
//! applied field) has operations the sampled operators do not keep. Each operation is therefore
//! checked before the SCF starts, on its representation (unitary) and on the core operator it must
//! leave invariant, both to [`SYMMETRIZE_TOLERANCE`], and the SCF refuses by name otherwise.
use super::*;
use crate::point_group::PointGroup;
use crate::symmetry::{ao_representations_of, MOLECULE_TOLERANCE};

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

/// The operations of a point group on the Loewdin orbitals, for the density projection and for the
/// symmetric subspace of the orbital Hessian.
pub(crate) struct DensityProjector {
    /// `U_R` for each element of the group, real orthogonal.
    operators: Vec<Matrix>,
    /// The group the operators are the elements of.
    pub(super) group: ProjectionGroup,
    _memory: Reservation,
}

impl DensityProjector {
    /// `(1/|G|) sum_R U_R d U_R^+`.
    pub(crate) fn project(&self, d: &Matrix) -> Matrix {
        let mut sum = Matrix::zeros(d.nrows(), d.ncols());
        for u in &self.operators {
            sum += u * d * u.adjoint();
        }
        sum / C64::new(self.operators.len() as f64, 0.)
    }

    /// The totally symmetric part of the occupied-virtual rotation `x` (`(m - n) x n`) of the
    /// orbitals `c` (the `n` occupied columns first): `c_v^+ [(1/|G|) sum_R U_R c_v x c_o^+ U_R^+] c_o`.
    /// An orthogonal projection when the occupied and the empty space are invariant, which is
    /// what the Hessian of a projected state asks of it.
    pub(crate) fn symmetric_rotation(&self, c: &Matrix, n: usize, x: &Matrix) -> Matrix {
        let m = c.ncols();
        let occupied = c.columns(0, n).into_owned();
        let empty = c.columns(n, m - n).into_owned();
        let generator = &empty * x * occupied.adjoint();
        empty.adjoint() * self.project(&generator) * occupied
    }
}

impl MolecularIntegrals {
    /// The density projector of `options`, or `None` when they do not ask for one. Raises, by
    /// name, when the request is one the projection does not serve: a method other than `rhf`, a
    /// supercell or a PAW molecule, and a group whose operations the grid does not keep.
    pub(super) fn density_projector(
        &self,
        method: SpinRep,
        options: &ScfOptions,
    ) -> Result<Option<Arc<DensityProjector>>> {
        if !options.symmetrize {
            return Ok(None);
        }
        let refuse = |why: &str| {
            Err(mandacaru_math::Error::Unsupported(format!(
                "SCF symmetrization (scf_options symmetrize=True) is refused: {why}"
            )))
        };
        if method != SpinRep::Restricted {
            return refuse(
                "it projects the density of restricted Hartree-Fock (rhf) only; a spin-polarized \
                 or generalized state can break the point group on purpose, and Kohn-Sham is \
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
        let memory = self
            .context
            .reserve(product(&[group.operations.len(), m, m, 16])?)?;
        let sampler = ao_representations_of(self, self.lowdin.map(|v| C64::new(v, 0.)))?;
        let core = Matrix::from_fn(m, m, |i, j| C64::new(self.one.as_slice()[i * m + j], 0.));
        let scale = core.iter().map(|v| v.norm()).fold(1f64, f64::max);
        let mut operators = Vec::with_capacity(group.operations.len());
        for (index, operation) in group.operations.iter().enumerate() {
            let u = sampler.representation(&group.center, operation);
            let name = format!(
                "operation {} of {} of the point group {}",
                index + 1,
                group.operations.len(),
                group.label
            );
            let imaginary = u.iter().map(|v| v.im.abs()).fold(0f64, f64::max);
            let unitary = (&u * u.adjoint() - Matrix::identity(m, m))
                .iter()
                .map(|v| v.norm())
                .fold(0f64, f64::max);
            if imaginary > SYMMETRIZE_TOLERANCE || unitary > SYMMETRIZE_TOLERANCE {
                return refuse(&format!(
                    "the representation of {name} on the basis is not a real orthogonal matrix \
                     (imaginary part {imaginary:.3e}, |U U^T - 1| {unitary:.3e}, tolerance \
                     {SYMMETRIZE_TOLERANCE:.0e}): the grid's overlap does not keep the operation \
                     (a molecule off the grid's axes) or the basis is not closed under it"
                ));
            }
            let moved = (&u * &core * u.adjoint() - &core)
                .iter()
                .map(|v| v.norm())
                .fold(0f64, f64::max)
                / scale;
            if moved > SYMMETRIZE_TOLERANCE {
                return refuse(&format!(
                    "the grid does not map onto itself under {name}: the core operator moves by \
                     {moved:.3e} (relative, tolerance {SYMMETRIZE_TOLERANCE:.0e}); align the \
                     molecule with the grid axes"
                ));
            }
            operators.push(u.map(|v| C64::new(v.re, 0.)));
        }
        Ok(Some(Arc::new(DensityProjector {
            operators,
            group: ProjectionGroup {
                label: group.label.clone(),
                order: group.operations.len(),
                continuous: group.continuous,
            },
            _memory: memory,
        })))
    }
}
