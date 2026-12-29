//! The real scalar a molecular calculation is carried out in.
use crate::integrals::Eri;
use crate::MolecularIntegrals;
use mandacaru_math::{kernels, smearing::Erfc, storage::Precision, storage::Sample};
use mandacaru_math::{Buffer, Context, Result, SpatialGrid};
use mandacaru_models::grid_xc::GridReal;
use mandacaru_paw::pair_leaves::PairFactor;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

/// The pair-correction contractions of complex matrices in the scalar of the run.
pub trait ComplexPairs: Sized {
    /// `left^H L right`.
    fn pair_block(
        factor: PairFactor<'_>,
        left: &DMatrix<Complex<Self>>,
        right: &DMatrix<Complex<Self>>,
    ) -> DMatrix<Complex<Self>>;
    /// `j += w tr(d L) L` and `k += w L d L`.
    fn add_pair_jk(
        factor: PairFactor<'_>,
        weight: f64,
        d: &DMatrix<Complex<Self>>,
        j: &mut DMatrix<Complex<Self>>,
        k: &mut DMatrix<Complex<Self>>,
    );
}
macro_rules! complex_pairs {
    ($scalar:ty) => {
        impl ComplexPairs for $scalar {
            fn pair_block(
                factor: PairFactor<'_>,
                left: &DMatrix<Complex<Self>>,
                right: &DMatrix<Complex<Self>>,
            ) -> DMatrix<Complex<Self>> {
                factor.block(left, right)
            }
            fn add_pair_jk(
                factor: PairFactor<'_>,
                weight: f64,
                d: &DMatrix<Complex<Self>>,
                j: &mut DMatrix<Complex<Self>>,
                k: &mut DMatrix<Complex<Self>>,
            ) {
                let weight = <$scalar as mandacaru_math::gemm::Real>::constant(weight);
                let charge = factor.trace_with(d);
                factor.add_scaled(j, charge * weight);
                factor.add_conjugate(d, k, Complex::new(weight, 0.));
            }
        }
    };
}
complex_pairs!(f64);
complex_pairs!(f32);

/// The sum of `values` in order from a negative zero, the way `Iterator::sum` adds floats: the
/// float64 sums keep their bits, and the same expression runs at every scalar.
pub(crate) fn ordered_sum<R: MolecularReal>(values: impl Iterator<Item = R>) -> R {
    values.fold(-R::ZERO, |sum, value| sum + value)
}

/// The scalar of a molecular calculation: `f64` or `f32`. Everything the calculation computes,
/// stores and returns (the one-body matrices, the orbital stacks, the Coulomb factors, the SCF
/// matrices, the energies) is of this type, so a calculation at one precision never holds the
/// other beside it. It is [`GridReal`] (the exchange-correlation functionals on the grid),
/// [`Erfc`] (the occupations) and [`Sample`] (the stored orbital rows are read as it).
pub trait MolecularReal:
    GridReal
    + Erfc
    + Sample
    + std::fmt::LowerExp
    + mandacaru_algebra::Scalar
    + mandacaru_communications::Wire
    + mandacaru_paw::pair_leaves::Element
    + ComplexPairs
    + crate::sphere_terms::SphereScalar
    + mandacaru_periodic::real::PeriodicReal
{
    /// The smallest eigenvalue of the overlap matrix of a basis on a grid that still counts the
    /// basis as linearly independent there.
    const OVERLAP_FLOOR: Self;
    /// The least change of a density, or entry of the orbital gradient, that this scalar's
    /// arithmetic resolves in an SCF step: a convergence threshold below it is met at it (zero
    /// for a scalar whose rounding is far below any threshold asked).
    const SCF_RESIDUAL_FLOOR: Self;
    /// The multiple of the rounding unit times the energy that an energy change cannot be
    /// resolved below: the energy threshold is met at it when asked below (zero for float64).
    const SCF_ENERGY_ULPS: Self;
    /// The multiple of the rounding unit times the energy within which two evaluations of one
    /// state's energy agree (a converged state against the energy its force evaluation
    /// reproduces on the same integrals): the driver's energy at float32 and the force path's
    /// re-evaluation differ by more than the rule of an energy change ([`Self::SCF_ENERGY_ULPS`]);
    /// 28 epsilons were measured on a copper hydride with a `+U` shell (202.6 Ha), the re-evaluation
    /// still running in float64 arithmetic over float32 storage (the bridge): to be re-measured
    /// when the bridge is deleted. Zero for float64.
    const STATE_ENERGY_ULPS: Self;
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
    /// Whether the one-body operator of the generic build is symmetrized after the frame's
    /// congruence: the product is symmetric to this scalar's rounding only, and the float64-typed
    /// eigensolvers that take the widened matrix refuse that (false for float64, whose products
    /// are left as they are).
    const SYMMETRIZE_ONE_BODY: bool;
    /// Whether the Hubbard linear response is solved analytically (the coupled-perturbed response
    /// of the shell shifts, `hubbard_response::analytic`) where it covers the reference, instead
    /// of by the difference of two shifted SCFs. A finite difference divides the rounding of the
    /// shell occupations by the shift and again by the square of the response, which float32
    /// cannot resolve (false for float64, whose finite difference is the reference route).
    const ANALYTIC_HUBBARD_RESPONSE: bool;
    /// The relative gap between a kept and a dropped eigenvalue of a Cholesky leaf,
    /// `|lambda_t - lambda_s| / |lambda_t|`, below which the Frechet map of the truncation is
    /// refused as singular: the rounding of the scalar's eigenproblem times a margin.
    const SINGULAR_GAP: Self;
    /// The relative magnitude gap of a Cholesky leaf, `||lambda_t| - |lambda_s|| / |lambda_t|`
    /// between a kept `t` and a dropped `s` eigenvalue, below which the force of a truncated
    /// model is refused: the two are degenerate to this tolerance, which of them the model keeps
    /// is not defined, and the truncated energy can jump within a displacement as small as the
    /// gap's. At float64 no gap at which the force fails was reached: the force matches the
    /// replay oracle (the energy of the same cut rebuilt at displaced geometries) as far down in
    /// gap as the oracle can tell, and below that its own rounding noise, divided by its step,
    /// hides any force error. The tolerance is therefore the default of the measurement rule,
    /// with no failing gap behind it, and it is wider than the smallest gaps at which the match
    /// was verified. The float32 value is the same rule at the rounding of its eigenvalues.
    const MIN_TRUNCATION_GAP: Self;
    /// The largest difference of a frame coefficient (raw atomic-orbital coefficients of order
    /// one) between the differential a pair-side contraction was prepared for and the one
    /// applied to it: the same orbitals through the same eigenproblems agree to this.
    const PREPARED_FRAME_TOLERANCE: Self;
    /// The same, for the relative gap of a cut leaf.
    const PREPARED_GAP_TOLERANCE: Self;
    /// The eigenpair weight `lambda^2` of a Cholesky leaf (Hartree) at or below which the pair is
    /// roundoff and is dropped whatever the truncation: `truncation = 0` keeps every eigenpair
    /// that carries a number (`|lambda|` of `1e-12` at float64, `1e-6` at float32).
    const FACTOR_WEIGHT_FLOOR: Self;
    /// The largest difference (Hartree) of a leaf rebuilt from its eigenpairs and the leaf the
    /// double-factorized model stored for it: the same orbitals and integrals agree to this.
    const LEAF_MATCH_TOLERANCE: Self;
    /// The size, relative to the largest orbital coefficient, of an imaginary part that still
    /// counts an active orbital as real.
    const IMAGINARY_TOLERANCE: Self;
    /// The fraction of a leaf's largest eigenvalue within which two eigenvalues of a spinor leaf
    /// form one degenerate group, kept or dropped together.
    const DEGENERATE_GROUP: Self;
    /// The relative gap of two eigenvalues of an overlap matrix below which the divided
    /// difference of a function of them is replaced by the derivative of the function: the
    /// quotient of two nearly equal differences carries the rounding unit over the gap.
    const OVERLAP_DEGENERACY: Self;
    /// The whole Coulomb factors of `integrals`, built when first asked for.
    fn whole_eri(integrals: &MolecularIntegrals<Self>) -> Result<Arc<Eri<Self>>>;
    /// `integrals` at the molecule of `geometry`, on the same grid, with the same basis recipe or
    /// PAW setup: each scalar's own rebuild (float64 also continues the periodic supercells).
    fn continue_at(
        integrals: &MolecularIntegrals<Self>,
        geometry: mandacaru_math::Geometry,
    ) -> Result<MolecularIntegrals<Self>>;
    /// The pair-side contraction of a PAW-LCAO supercell, by the supercell's engine in the scalar
    /// of the calculation.
    fn supercell_pair_action(
        integrals: &MolecularIntegrals<Self>,
        source: &crate::integrals::PawSupercellSource<Self>,
        action: &crate::cholesky_force::PairAction<'_, Self>,
    ) -> Result<(Vec<Self>, nalgebra::DMatrix<Self>)>;
    /// The derivative of the energy-weighted density's own terms
    /// (`MolecularIntegrals::weighted_density_gradient`) on a PAW-LCAO supercell.
    fn supercell_weighted_density_gradient(
        integrals: &MolecularIntegrals<Self>,
        weighted: &nalgebra::DMatrix<Self>,
    ) -> Result<Vec<Self>>;
    /// The crystal data of the supercell engine that the fixed-density gradient takes from the
    /// geometry alone (`MolecularIntegrals::prepare_fixed_density`), and the contraction of
    /// fixed raw-AO densities with it (`fixed_density_gradient_prepared`).
    fn prepare_supercell(
        integrals: &MolecularIntegrals<Self>,
    ) -> Result<crate::periodic::paw::PreparedSupercell<Self>>;
    /// See [`Self::prepare_supercell`].
    fn supercell_fixed_density_gradient(
        integrals: &MolecularIntegrals<Self>,
        prepared: &crate::periodic::paw::PreparedSupercell<Self>,
        densities: &crate::variational_gradient::FixedDensities<Self>,
    ) -> Result<crate::forces::Gradient<Self>>;
    /// The strain derivative of fixed raw-AO densities on a PAW-LCAO supercell.
    fn supercell_fixed_density_stress(
        integrals: &MolecularIntegrals<Self>,
        prepared: &crate::periodic::paw::PreparedSupercell<Self>,
        densities: &crate::variational_gradient::FixedDensities<Self>,
    ) -> Result<crate::periodic::paw::SupercellStress<Self>>;
    /// The gradient of a spin-orbit supercell's relaxed densities (`spin_orbit` the complex
    /// raw-AO density operator).
    fn supercell_spinor_gradient(
        integrals: &MolecularIntegrals<Self>,
        densities: &crate::variational_gradient::FixedDensities<Self>,
        spin_orbit: &DMatrix<num_complex::Complex<Self>>,
    ) -> Result<crate::forces::Gradient<Self>>;
    /// The strain derivative of a spin-orbit supercell's relaxed densities.
    fn supercell_spinor_stress(
        integrals: &MolecularIntegrals<Self>,
        densities: &crate::variational_gradient::FixedDensities<Self>,
        spin_orbit: &DMatrix<num_complex::Complex<Self>>,
    ) -> Result<crate::periodic::paw::SupercellStress<Self>>;
    /// The pair-side strain contraction of a PAW-LCAO supercell (checks made by the caller).
    fn supercell_pair_stress(
        integrals: &MolecularIntegrals<Self>,
        action: &crate::cholesky_force::PairAction<'_, Self>,
    ) -> Result<([[Self; 3]; 3], DMatrix<Self>)>;
    /// The gradient of a PAW-LCAO supercell state, contracted by the supercell's engine in the
    /// scalar of the calculation.
    fn routed_gradient(
        integrals: &MolecularIntegrals<Self>,
        state: &crate::MeanField<Self>,
    ) -> Result<crate::forces::Gradient<Self>>;
    /// The analytic crystal stress of a converged determinant on a PAW-LCAO supercell
    /// (`MolecularIntegrals::stress`), in the scalar of the calculation.
    fn supercell_stress(
        integrals: &MolecularIntegrals<Self>,
        state: &crate::MeanField<Self>,
    ) -> Result<crate::periodic::paw::SupercellStress<Self>>;
    /// The collinear Kohn-Sham state of a PAW-LCAO supercell, solved by the crystal engine in the
    /// scalar of the calculation.
    fn supercell_kohn_sham(
        integrals: &MolecularIntegrals<Self>,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &crate::ScfOptions,
        smearing: (&str, f64),
    ) -> Result<crate::MeanField<Self>>;
    /// The Kohn-Sham matrices and electronic energy of orthonormal-frame spin densities of a
    /// PAW-LCAO supercell ([`crate::periodic::paw_fock`]), composed by the crystal engine of the
    /// supercell as its own unit cell, in the scalar of the calculation.
    fn supercell_fock(
        integrals: &MolecularIntegrals<Self>,
        functional: &str,
        d: &[DMatrix<num_complex::Complex<Self>>],
    ) -> Result<(Vec<DMatrix<num_complex::Complex<Self>>>, Self)>;
    /// The constant of the Kohn-Sham model of a PAW-LCAO supercell ([`MolecularIntegrals::
    /// paw_supercell_constant`]).
    fn supercell_constant(integrals: &MolecularIntegrals<Self>, functional: &str) -> Result<Self>;
    /// The one-body operator of a PAW-LCAO supercell's crystal ([`MolecularIntegrals::
    /// paw_supercell_core`]).
    fn supercell_core(
        integrals: &MolecularIntegrals<Self>,
        functional: &str,
    ) -> Result<DMatrix<num_complex::Complex<Self>>>;
    /// The one-center augmentation of the position moments of a PAW-LCAO supercell's pair
    /// densities ([`MolecularIntegrals::paw_supercell_augmentation`]).
    #[allow(clippy::type_complexity)]
    fn supercell_augmentation(
        integrals: &MolecularIntegrals<Self>,
        functional: &str,
        center: [f64; 3],
        grid_overlap: &DMatrix<Self>,
    ) -> Result<([DMatrix<Self>; 3], [[DMatrix<Self>; 3]; 3])>;
    /// The spinor Kohn-Sham state of a PAW-LCAO supercell ([`Self::supercell_kohn_sham`]).
    fn supercell_spinor_kohn_sham(
        integrals: &MolecularIntegrals<Self>,
        functional: &str,
        electrons: usize,
        options: &crate::ScfOptions,
        smearing: (&str, f64),
    ) -> Result<crate::MeanField<Self>>;
    /// The finite-difference Laplacian of a real field on the grid, in this scalar.
    fn finite_difference_laplacian(
        ctx: &Context,
        grid: &SpatialGrid,
        field: &[Self],
    ) -> Result<Buffer<Self>>;
    /// `tr(d L)` of a real density change and a PAW pair factor `L`, at this scalar: the
    /// factor's tables are borrowed at float64 and rounded once at float32 (`PairFactor`).
    fn pair_trace(factor: mandacaru_paw::pair_leaves::PairFactor<'_>, d: &DMatrix<Self>) -> Self;
    /// `out += scale L` of a PAW pair factor `L`, at this scalar (see [`Self::pair_trace`]).
    fn pair_add_scaled(
        factor: mandacaru_paw::pair_leaves::PairFactor<'_>,
        out: &mut DMatrix<num_complex::Complex<Self>>,
        scale: num_complex::Complex<Self>,
    );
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
    /// `values` as the `f64` complex numbers of an interface that is float64 by its type (a
    /// device measurement plan): borrowed as they are at float64, each number widened exactly at
    /// float32. Not an arithmetic route: nothing is computed on the widened numbers here.
    fn reported_complex(
        values: &[num_complex::Complex<Self>],
    ) -> std::borrow::Cow<'_, [num_complex::Complex<f64>]>;
    /// [`Self::reported_complex`] of real numbers.
    fn reported_real(values: &[Self]) -> std::borrow::Cow<'_, [f64]>;
}
/// The hooks of the PAW-LCAO supercell engine, the same arithmetic at either scalar: the engine
/// is generic in the scalar, but its bounds (`Solvable`, the archive scalar of its complex
/// numbers) cannot be carried by every generic caller, so the trait names them once per scalar.
macro_rules! supercell_hooks {
    () => {
        fn supercell_pair_action(
            integrals: &MolecularIntegrals<Self>,
            source: &crate::integrals::PawSupercellSource<Self>,
            action: &crate::cholesky_force::PairAction<'_, Self>,
        ) -> Result<(Vec<Self>, nalgebra::DMatrix<Self>)> {
            integrals.paw_supercell_pair_action_gradient(source, action)
        }
        fn supercell_weighted_density_gradient(
            integrals: &MolecularIntegrals<Self>,
            weighted: &nalgebra::DMatrix<Self>,
        ) -> Result<Vec<Self>> {
            integrals.supercell_weighted_density_gradient(weighted)
        }
        fn prepare_supercell(
            integrals: &MolecularIntegrals<Self>,
        ) -> Result<crate::periodic::paw::PreparedSupercell<Self>> {
            crate::periodic::paw::PreparedSupercell::new(integrals)
        }
        fn supercell_fixed_density_gradient(
            integrals: &MolecularIntegrals<Self>,
            prepared: &crate::periodic::paw::PreparedSupercell<Self>,
            densities: &crate::variational_gradient::FixedDensities<Self>,
        ) -> Result<crate::forces::Gradient<Self>> {
            crate::periodic::paw::fixed_density_gradient_prepared(integrals, prepared, densities)
        }
        fn supercell_fixed_density_stress(
            integrals: &MolecularIntegrals<Self>,
            prepared: &crate::periodic::paw::PreparedSupercell<Self>,
            densities: &crate::variational_gradient::FixedDensities<Self>,
        ) -> Result<crate::periodic::paw::SupercellStress<Self>> {
            crate::periodic::paw::fixed_density_stress_prepared(integrals, prepared, densities)
        }
        fn supercell_spinor_gradient(
            integrals: &MolecularIntegrals<Self>,
            densities: &crate::variational_gradient::FixedDensities<Self>,
            spin_orbit: &DMatrix<num_complex::Complex<Self>>,
        ) -> Result<crate::forces::Gradient<Self>> {
            crate::periodic::paw::spinor_fixed_density_gradient(integrals, densities, spin_orbit)
        }
        fn supercell_spinor_stress(
            integrals: &MolecularIntegrals<Self>,
            densities: &crate::variational_gradient::FixedDensities<Self>,
            spin_orbit: &DMatrix<num_complex::Complex<Self>>,
        ) -> Result<crate::periodic::paw::SupercellStress<Self>> {
            crate::periodic::paw::spinor_fixed_density_stress(integrals, densities, spin_orbit)
        }
        fn supercell_pair_stress(
            integrals: &MolecularIntegrals<Self>,
            action: &crate::cholesky_force::PairAction<'_, Self>,
        ) -> Result<([[Self; 3]; 3], DMatrix<Self>)> {
            integrals.pair_action_stress_core(action)
        }
        fn routed_gradient(
            integrals: &MolecularIntegrals<Self>,
            state: &crate::MeanField<Self>,
        ) -> Result<crate::forces::Gradient<Self>> {
            crate::periodic::paw::mean_field_gradient(integrals, state)
        }
        fn supercell_stress(
            integrals: &MolecularIntegrals<Self>,
            state: &crate::MeanField<Self>,
        ) -> Result<crate::periodic::paw::SupercellStress<Self>> {
            integrals.stress(state)
        }
        fn supercell_kohn_sham(
            integrals: &MolecularIntegrals<Self>,
            functional: &str,
            particles: [usize; 2],
            unrestricted: bool,
            options: &crate::ScfOptions,
            (smearing, width): (&str, f64),
        ) -> Result<crate::MeanField<Self>> {
            crate::periodic::paw::kohn_sham_supercell(
                integrals,
                functional,
                particles,
                unrestricted,
                options,
                smearing,
                width,
            )
        }
        fn supercell_spinor_kohn_sham(
            integrals: &MolecularIntegrals<Self>,
            functional: &str,
            electrons: usize,
            options: &crate::ScfOptions,
            (smearing, width): (&str, f64),
        ) -> Result<crate::MeanField<Self>> {
            crate::periodic::paw::spinor_kohn_sham_supercell(
                integrals, functional, electrons, options, smearing, width,
            )
        }
        fn supercell_constant(
            integrals: &MolecularIntegrals<Self>,
            functional: &str,
        ) -> Result<Self> {
            integrals.paw_supercell_constant(functional)
        }
        fn supercell_core(
            integrals: &MolecularIntegrals<Self>,
            functional: &str,
        ) -> Result<DMatrix<num_complex::Complex<Self>>> {
            integrals.paw_supercell_core(functional)
        }
        fn supercell_augmentation(
            integrals: &MolecularIntegrals<Self>,
            functional: &str,
            center: [f64; 3],
            grid_overlap: &DMatrix<Self>,
        ) -> Result<([DMatrix<Self>; 3], [[DMatrix<Self>; 3]; 3])> {
            integrals.paw_supercell_augmentation(functional, center, grid_overlap)
        }
        fn supercell_fock(
            integrals: &MolecularIntegrals<Self>,
            functional: &str,
            d: &[DMatrix<num_complex::Complex<Self>>],
        ) -> Result<(Vec<DMatrix<num_complex::Complex<Self>>>, Self)> {
            integrals.paw_supercell_fock(functional, d)
        }
    };
}

impl MolecularReal for f64 {
    fn reported_complex(
        values: &[num_complex::Complex<Self>],
    ) -> std::borrow::Cow<'_, [num_complex::Complex<f64>]> {
        std::borrow::Cow::Borrowed(values)
    }
    fn reported_real(values: &[Self]) -> std::borrow::Cow<'_, [f64]> {
        std::borrow::Cow::Borrowed(values)
    }
    const OVERLAP_FLOOR: Self = 1e-10;
    const SCF_RESIDUAL_FLOOR: Self = 0.;
    const SCF_ENERGY_ULPS: Self = 0.;
    const STATE_ENERGY_ULPS: Self = 0.;
    const SAMPLING_CUTOFF: Self = 1e-12;
    const SYMMETRY_FLOOR: Self = 0.;
    const COUPLING_FLOOR: Self = 0.;
    const FRAME_NOISE: Self = 0.;
    const SYMMETRIZE_ONE_BODY: bool = false;
    const ANALYTIC_HUBBARD_RESPONSE: bool = false;
    const SINGULAR_GAP: Self = 1e-12;
    const MIN_TRUNCATION_GAP: Self = 1e-5;
    const PREPARED_FRAME_TOLERANCE: Self = 1e-12;
    const PREPARED_GAP_TOLERANCE: Self = 1e-10;
    const OVERLAP_DEGENERACY: Self = 1e-10;
    const FACTOR_WEIGHT_FLOOR: Self = 1e-24;
    const LEAF_MATCH_TOLERANCE: Self = 1e-8;
    const IMAGINARY_TOLERANCE: Self = 1e-10;
    const DEGENERATE_GROUP: Self = 1e-9;
    fn whole_eri(integrals: &MolecularIntegrals<Self>) -> Result<Arc<Eri<Self>>> {
        integrals.eri()
    }
    fn continue_at(
        integrals: &MolecularIntegrals<Self>,
        geometry: mandacaru_math::Geometry,
    ) -> Result<MolecularIntegrals<Self>> {
        integrals.at_geometry(geometry)
    }
    supercell_hooks!();
    fn pair_trace(factor: mandacaru_paw::pair_leaves::PairFactor<'_>, d: &DMatrix<Self>) -> Self {
        factor.trace_with(d)
    }
    fn pair_add_scaled(
        factor: mandacaru_paw::pair_leaves::PairFactor<'_>,
        out: &mut DMatrix<num_complex::Complex<Self>>,
        scale: num_complex::Complex<Self>,
    ) {
        factor.add_scaled(out, scale);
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
    fn reported_complex(
        values: &[num_complex::Complex<Self>],
    ) -> std::borrow::Cow<'_, [num_complex::Complex<f64>]> {
        std::borrow::Cow::Owned(
            values
                .iter()
                .map(|c| num_complex::Complex::new(f64::from(c.re), f64::from(c.im)))
                .collect(),
        )
    }
    fn reported_real(values: &[Self]) -> std::borrow::Cow<'_, [f64]> {
        std::borrow::Cow::Owned(values.iter().map(|v| f64::from(*v)).collect())
    }
    const OVERLAP_FLOOR: Self = 1e-6;
    const SCF_RESIDUAL_FLOOR: Self = 3e-5;
    const SCF_ENERGY_ULPS: Self = 16.;
    const STATE_ENERGY_ULPS: Self = 64.;
    const SAMPLING_CUTOFF: Self = 1e-5;
    const SYMMETRY_FLOOR: Self = 1e-3;
    const COUPLING_FLOOR: Self = 1e-4;
    const FRAME_NOISE: Self = 1e-5;
    const SYMMETRIZE_ONE_BODY: bool = true;
    const ANALYTIC_HUBBARD_RESPONSE: bool = true;
    const SINGULAR_GAP: Self = 1e-5;
    const MIN_TRUNCATION_GAP: Self = 1e-3;
    const PREPARED_FRAME_TOLERANCE: Self = 1e-5;
    const PREPARED_GAP_TOLERANCE: Self = 1e-4;
    const OVERLAP_DEGENERACY: Self = 3e-4;
    const FACTOR_WEIGHT_FLOOR: Self = 1e-12;
    const LEAF_MATCH_TOLERANCE: Self = 1e-4;
    const IMAGINARY_TOLERANCE: Self = 1e-4;
    const DEGENERATE_GROUP: Self = 1e-4;
    fn whole_eri(integrals: &MolecularIntegrals<Self>) -> Result<Arc<Eri<Self>>> {
        integrals.grid_eri()
    }
    fn continue_at(
        integrals: &MolecularIntegrals<Self>,
        geometry: mandacaru_math::Geometry,
    ) -> Result<MolecularIntegrals<Self>> {
        integrals.at_geometry(geometry)
    }
    supercell_hooks!();
    fn pair_trace(factor: mandacaru_paw::pair_leaves::PairFactor<'_>, d: &DMatrix<Self>) -> Self {
        factor.trace_with(d)
    }
    fn pair_add_scaled(
        factor: mandacaru_paw::pair_leaves::PairFactor<'_>,
        out: &mut DMatrix<num_complex::Complex<Self>>,
        scale: num_complex::Complex<Self>,
    ) {
        factor.add_scaled(out, scale);
    }
    fn finite_difference_laplacian(
        ctx: &Context,
        grid: &SpatialGrid,
        field: &[Self],
    ) -> Result<Buffer<Self>> {
        kernels::laplacian_f32(ctx, &grid.index, 1, field)
    }
}
