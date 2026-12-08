//! The real scalar a molecular calculation is carried out in.
use crate::integrals::Eri;
use crate::MolecularIntegrals;
use mandacaru_math::{kernels, smearing::Erfc, storage::Precision, storage::Sample};
use mandacaru_math::{Buffer, Context, Result, SpatialGrid};
use mandacaru_models::grid_xc::GridReal;
use std::sync::Arc;

/// The scalar of a molecular calculation: `f64` or `f32`. Everything the calculation computes,
/// stores and returns (the one-body matrices, the orbital stacks, the Coulomb factors, the SCF
/// matrices, the energies) is of this type, so a calculation at one precision never holds the
/// other beside it. It is [`GridReal`] (the exchange-correlation functionals on the grid),
/// [`Erfc`] (the occupations) and [`Sample`] (the stored orbital rows are read as it).
pub trait MolecularReal: GridReal + Erfc + Sample + std::fmt::LowerExp {
    /// The smallest eigenvalue of the overlap matrix of a basis on a grid that still counts the
    /// basis as linearly independent there.
    const OVERLAP_FLOOR: Self;
    /// The relative size below which a mode of the normalized Pulay system is dropped from its
    /// solution: a mode of relative size `t` is known to the rounding unit of the Gram matrix
    /// divided by `t`, so the cutoff is the same fraction of that unit, whatever the scalar.
    const PULAY_TRUNCATION: Self;
    /// Whether the Pulay weights are the minimum-norm solve of the normalized, bordered system
    /// (`Diis::weights`), or the plain LU solve of the bordered Gram system. The float64
    /// driver keeps the LU solve it had, so its iterations are unchanged to the bit; a scalar
    /// that cannot trust an LU solve of a Gram matrix of squared errors takes the minimum-norm one.
    const PULAY_MINIMUM_NORM: bool;
    /// The relative margin on the squared norm of the smallest stored error within which the
    /// extrapolated error of a Pulay solve still counts as minimal (the rounding of the equality
    /// case).
    const PULAY_MARGIN: Self;
    /// The least change of a density, or entry of the orbital gradient, that this scalar's
    /// arithmetic resolves in an SCF step: a convergence threshold below it is met at it (zero
    /// for a scalar whose rounding is far below any threshold asked).
    const SCF_RESIDUAL_FLOOR: Self;
    /// The multiple of the rounding unit times the energy that an energy change cannot be
    /// resolved below: the energy threshold is met at it when asked below (zero for float64).
    const SCF_ENERGY_ULPS: Self;
    /// The relative size of a singular value of the basis sampled around the atoms below which
    /// the pseudo-inverse of the sampling drops its mode (the rounding of the scalar times the
    /// conditioning of the sampling, estimated for float32 until measured).
    const SAMPLING_CUTOFF: Self;
    /// The least tolerance, on the representation of a point-group operation on the basis (its
    /// unitarity, the invariance of the core operator, the eigenvalues of an irrep projector),
    /// that this scalar's sampling resolves: the tolerance asked is met at it (zero for float64).
    const SYMMETRY_FLOOR: Self;
    /// The least coupling between the irreps of a Fock matrix that this scalar's arithmetic
    /// resolves: the blocked solve takes a coupling below it as rounding (zero for float64).
    const COUPLING_FLOOR: Self;
    /// The least difference of two orbital labels (orbital energies, natural occupations) that
    /// this scalar's eigensolver resolves, and the least size of an imaginary part or of a sign
    /// functional it tells from rounding: the thresholds of the deterministic orbital frame are
    /// met at it when asked below (zero for float64; estimated for float32 until measured).
    const FRAME_NOISE: Self;
    /// The whole Coulomb factors of `integrals`, built when first asked for.
    fn whole_eri(integrals: &MolecularIntegrals<Self>) -> Result<Arc<Eri<Self>>>;
    /// The finite-difference Laplacian of a real field on the grid, in this scalar.
    fn finite_difference_laplacian(
        ctx: &Context,
        grid: &SpatialGrid,
        field: &[Self],
    ) -> Result<Buffer<Self>>;
    /// The precision of the stored stacks of this scalar.
    fn precision() -> Precision {
        <Self as Sample>::PRECISION
    }
    /// The larger of two values (`a.max(b)` is ambiguous between the traits a generic scalar
    /// carries); `other` when `self` is not a number.
    fn larger(self, other: Self) -> Self {
        if other > self || self.partial_cmp(&self).is_none() {
            other
        } else {
            self
        }
    }
    /// The smaller of two values; `other` when `self` is not a number.
    fn smaller(self, other: Self) -> Self {
        if other < self || self.partial_cmp(&self).is_none() {
            other
        } else {
            self
        }
    }
    /// A stored sample of type `T` as this scalar: the identity where the stack is stored in the
    /// scalar of the calculation, which is the only case a calculation at one precision has once
    /// its routes are all generic. The one place the two stored types meet an arithmetic of the
    /// other.
    fn from_stored<T: Sample>(value: T) -> Self {
        Self::constant(value.widen())
    }
    /// This scalar rounded into a stack of type `T`.
    fn to_stored<T: Sample>(self) -> T {
        T::narrow(self.widen())
    }
}
impl MolecularReal for f64 {
    const OVERLAP_FLOOR: Self = 1e-10;
    const PULAY_MINIMUM_NORM: bool = false;
    const PULAY_TRUNCATION: Self = 1e-12;
    const PULAY_MARGIN: Self = 1e-6;
    const SCF_RESIDUAL_FLOOR: Self = 0.;
    const SCF_ENERGY_ULPS: Self = 0.;
    const SAMPLING_CUTOFF: Self = 1e-12;
    const SYMMETRY_FLOOR: Self = 0.;
    const COUPLING_FLOOR: Self = 0.;
    const FRAME_NOISE: Self = 0.;
    fn whole_eri(integrals: &MolecularIntegrals<Self>) -> Result<Arc<Eri<Self>>> {
        integrals.eri()
    }
    fn finite_difference_laplacian(
        ctx: &Context,
        grid: &SpatialGrid,
        field: &[Self],
    ) -> Result<Buffer<Self>> {
        kernels::laplacian(ctx, &grid.index, 1, field)
    }
}
impl MolecularReal for f32 {
    const OVERLAP_FLOOR: Self = 1e-6;
    const PULAY_MINIMUM_NORM: bool = true;
    const PULAY_TRUNCATION: Self = 1e-4;
    const PULAY_MARGIN: Self = 1e-4;
    const SCF_RESIDUAL_FLOOR: Self = 3e-5;
    const SCF_ENERGY_ULPS: Self = 16.;
    const SAMPLING_CUTOFF: Self = 1e-5;
    const SYMMETRY_FLOOR: Self = 1e-3;
    const COUPLING_FLOOR: Self = 1e-4;
    const FRAME_NOISE: Self = 1e-5;
    fn whole_eri(integrals: &MolecularIntegrals<Self>) -> Result<Arc<Eri<Self>>> {
        integrals.grid_eri()
    }
    fn finite_difference_laplacian(
        ctx: &Context,
        grid: &SpatialGrid,
        field: &[Self],
    ) -> Result<Buffer<Self>> {
        kernels::laplacian_f32(ctx, &grid.index, 1, field)
    }
}
