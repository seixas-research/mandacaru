//! The seam of the float32 molecule to the PAW-LCAO supercell engine, which is built at float64
//! alone (`mandacaru-periodic`, owned by the GPU work): `MolecularReal::supercell_pair_action`,
//! `MolecularReal::supercell_weighted_density_gradient` and `MolecularReal::routed_gradient` take
//! a float32 calculation across it by rounding once at the boundary. The state data (the
//! orbitals, the densities, the pair action) go in widened exactly, the engine contracts them at
//! its own width, and what comes out is rounded once into the scalar of the calculation.
//!
//! The seam is deleted when the engine is generic in the scalar: the three hooks then contract
//! at `R` directly.
use super::*;
use crate::cholesky_force::PairAction;
use crate::forces::Gradient;
use crate::variational_gradient::forms::Form;
use crate::variational_gradient::FixedDensities;

/// A float32 matrix as float64, exactly.
pub(crate) fn widen_matrix<R: MolecularReal>(matrix: &DMatrix<R>) -> DMatrix<f64> {
    matrix.map(|v| v.widen())
}

/// A float64 matrix rounded once into the scalar `R`.
pub(crate) fn round_matrix<R: MolecularReal>(matrix: &DMatrix<f64>) -> DMatrix<R> {
    matrix.map(R::constant)
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// These integrals as the float64-typed object the supercell engine takes: the same orbital
    /// stacks (shared), the one-body matrices and the frame widened exactly, the supercell and its
    /// source shared. `seed` is the float32 object whose Coulomb factors the new object takes over
    /// ([`MolecularIntegrals::widened`]); the seam passes none and the engine forms its own.
    pub(super) fn widened_with(
        &self,
        seed: Option<Arc<MolecularIntegrals<f32>>>,
    ) -> Result<MolecularIntegrals<f64>> {
        let ctx = &self.context;
        let m = self.m();
        let widen = |values: &Buffer<R>| -> Result<Buffer<f64>> {
            let mut out = ctx.allocate::<f64>(values.as_slice().len())?;
            for (to, from) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
                *to = from.widen();
            }
            Ok(out)
        };
        let pivots = match &self.fixed_pivots {
            Some(pivots) => {
                let mut copy = ctx.allocate::<usize>(pivots.as_slice().len())?;
                copy.as_mut_slice().copy_from_slice(pivots.as_slice());
                Some(copy)
            }
            None => None,
        };
        Ok(MolecularIntegrals {
            context: ctx.clone(),
            geometry: self.geometry.clone(),
            grid: self.grid.clone(),
            basis: Basis::from_orbitals(ctx, self.basis.orbitals.clone())?,
            samples: self.samples.clone(),
            orthonormal_samples: self.orthonormal_samples.clone(),
            overlap: widen(&self.overlap)?,
            kinetic: widen(&self.kinetic)?,
            potential: widen(&self.potential)?,
            lowdin: widen_matrix(&self.lowdin),
            one: widen(&self.one)?,
            eri: Mutex::new(None),
            cholesky_tolerance: self.cholesky_tolerance,
            fixed_pivots: pivots,
            fixed_kept: self.fixed_kept.clone(),
            nuclear: self.nuclear.widen(),
            kinetic_method: self.kinetic_method.clone(),
            overlap_min: self.overlap_min.widen(),
            resolution_ratios: self
                .resolution_ratios
                .iter()
                .map(|ratio| ratio.widen())
                .collect(),
            corrections: self.corrections.clone(),
            paw_setup: self.paw_setup.clone(),
            supercell: self.supercell.clone(),
            madelung: self.madelung,
            paw_supercell: self.paw_supercell.clone(),
            seed: Mutex::new(seed),
            spin_orbit: Default::default(),
            _matrices: ctx.reserve(product(&[m, m, 8, 12])?)?,
        })
    }

    /// The PAW-LCAO supercell Hamiltonian from its assembled parts (`molecular::periodic::paw`):
    /// the raw overlap `S`, the raw bare one-body operator split as `fixed` (kinetic, short-range
    /// local and one-center: stored as `kinetic`) and the field of the Gaussian ions (stored as
    /// `potential`), the Lowdin frame, the smooth samples of the raw and orthonormal functions on
    /// the supercell grid, and the constants. The parts are float64 (the supercell engine's) and
    /// are rounded once into the scalar `R` of the object.
    pub(crate) fn from_paw_supercell(
        ctx: &Context,
        (geometry, grid, basis): (Geometry, SpatialGrid, Basis),
        (samples, orthonormal_samples): (RealSamples, RealSamples),
        (overlap, fixed, field): (&DMatrix<f64>, &DMatrix<f64>, &DMatrix<f64>),
        (lowdin, overlap_min): (DMatrix<f64>, f64),
        (ions, madelung): (f64, f64),
        (cholesky, supercell, source): (
            Option<f64>,
            Arc<crate::periodic::Supercell>,
            PawSupercellSource,
        ),
    ) -> Result<Self> {
        let m = lowdin.nrows();
        if basis.orbitals.len() != m || overlap.shape() != (m, m) || fixed.shape() != (m, m) {
            return Err(invalid("the PAW supercell parts disagree with its basis"));
        }
        let matrices = ctx.reserve(product(&[m, m, 8, 12])?)?;
        let buffer = |matrix: &DMatrix<f64>| -> Result<Buffer<R>> {
            let mut out = ctx.allocate::<R>(m * m)?;
            for a in 0..m {
                for b in 0..m {
                    out.as_mut_slice()[a * m + b] = R::constant(matrix[(a, b)]);
                }
            }
            Ok(out)
        };
        let h = lowdin.transpose() * (fixed + field) * &lowdin;
        let h = (&h + h.transpose()) * 0.5;
        let cholesky_tolerance = cholesky.unwrap_or(DEFAULT_CHOLESKY_TOLERANCE_HA);
        if !cholesky_tolerance.is_finite() || cholesky_tolerance <= 0. {
            return Err(invalid("Cholesky tolerance must be finite and positive"));
        }
        Ok(Self {
            context: ctx.clone(),
            geometry,
            grid,
            basis,
            samples: Arc::new(samples),
            orthonormal_samples: Arc::new(orthonormal_samples),
            overlap: buffer(overlap)?,
            kinetic: buffer(fixed)?,
            potential: buffer(field)?,
            lowdin: round_matrix(&lowdin),
            one: buffer(&h)?,
            eri: Mutex::new(None),
            cholesky_tolerance,
            fixed_pivots: None,
            fixed_kept: None,
            nuclear: R::constant(ions + madelung),
            kinetic_method: "spectral".into(),
            overlap_min: R::constant(overlap_min),
            resolution_ratios: Vec::new(),
            corrections: None,
            paw_setup: None,
            supercell: Some(supercell),
            madelung,
            paw_supercell: Some(Arc::new(source)),
            seed: Mutex::new(None),
            spin_orbit: Default::default(),
            _matrices: matrices,
        })
    }

    /// The float64-typed object of the supercell seam.
    pub(crate) fn engine_view(&self) -> Result<MolecularIntegrals<f64>> {
        self.widened_with(None)
    }
}

/// The pair action of a float32 calculation as the float64 one the supercell engine contracts:
/// widened exactly. The forms of the exact Hartree action are held by the caller (`exact`).
pub(crate) fn widened_pair_action<'a, R: MolecularReal>(
    action: &PairAction<'_, R>,
    exact: &'a [Form<f64>],
) -> PairAction<'a, f64> {
    PairAction {
        plan: Arc::new(crate::integrals::PivotPlan {
            m: action.plan.m,
            pivots: action.plan.pivots.clone(),
            triangle: widen_matrix(&action.plan.triangle),
        }),
        frame: widen_matrix(&action.frame),
        z: widen_matrix(&action.z),
        c: widen_matrix(&action.c),
        exact,
        crossing: None,
    }
}

/// A float64 buffer rounded once into the scalar `R`.
pub(crate) fn round_buffer<R: MolecularReal>(
    ctx: &Context,
    values: &Buffer<f64>,
) -> Result<Buffer<R>> {
    let mut out = ctx.allocate::<R>(values.as_slice().len())?;
    for (to, from) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
        *to = R::constant(*from);
    }
    Ok(out)
}

/// The gradient of the supercell engine rounded once into the scalar `R`.
pub(crate) fn rounded_gradient<R: MolecularReal>(
    ctx: &Context,
    gradient: Gradient<f64>,
) -> Result<Gradient<R>> {
    let option = |buffer: &Option<Buffer<f64>>| -> Result<Option<Buffer<R>>> {
        buffer.as_ref().map(|b| round_buffer(ctx, b)).transpose()
    };
    Ok(Gradient {
        hellmann_feynman: option(&gradient.hellmann_feynman)?,
        pulay: option(&gradient.pulay)?,
        total: round_buffer(ctx, &gradient.total)?,
        scheme: gradient.scheme,
        stationarity: gradient.stationarity,
        terms: gradient
            .terms
            .iter()
            .map(|(name, values)| Ok((*name, round_buffer(ctx, values)?)))
            .collect::<Result<_>>()?,
    })
}

/// The fixed raw-AO densities of a float32 calculation as the float64 ones the supercell engine
/// contracts: widened exactly.
pub(crate) fn widened_densities<R: MolecularReal>(
    densities: &FixedDensities<R>,
) -> FixedDensities<f64> {
    FixedDensities {
        one: widen_matrix(&densities.one),
        weighted: widen_matrix(&densities.weighted),
        frame: widen_matrix(&densities.frame),
        two: widened_forms(&densities.two),
        cluster_frame: densities
            .cluster_frame
            .as_ref()
            .map(|values| values.iter().map(|v| v.widen()).collect()),
    }
}

/// The forms of an exact Hartree action, widened exactly.
pub(crate) fn widened_forms<R: MolecularReal>(forms: &[Form<R>]) -> Vec<Form<f64>> {
    forms
        .iter()
        .map(|form| Form {
            lambda: form.lambda.widen(),
            u: widen_matrix(&form.u),
            v: widen_matrix(&form.v),
        })
        .collect()
}
