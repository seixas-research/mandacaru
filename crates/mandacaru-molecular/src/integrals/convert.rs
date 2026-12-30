//! The integrals of a calculation at the other scalar: every number taken exactly into float64
//! and rounded once into the target (a problem of another precision than its reference runs in the
//! problem's), the stacks re-stored at the target width.
use super::*;

/// The sample stack `samples` stored in the scalar `S`: shared when it is, else rounded once (or
/// widened exactly) in chunks, so no stack of another width is formed.
fn samples_in<S: MolecularReal>(
    ctx: &Context,
    samples: &Arc<RealSamples>,
) -> Result<Arc<RealSamples>> {
    if samples.precision() == S::precision() {
        return Ok(samples.clone());
    }
    let mut out = RealSamples::zeros(ctx, S::precision(), samples.len())?;
    // A heap chunk: an array of this size would sit on a worker thread's stack.
    #[allow(clippy::useless_vec)]
    let mut chunk = vec![S::ZERO; 1 << 16];
    let mut offset = 0;
    while offset < samples.len() {
        let n = chunk.len().min(samples.len() - offset);
        samples.read_range(offset, &mut chunk[..n])?;
        out.fill_range(offset, &chunk[..n])?;
        offset += n;
    }
    Ok(Arc::new(out))
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// These integrals in the scalar `S`: the supercell and the corrections shared, every number
    /// taken exactly into float64 and rounded once into `S`; the Coulomb factors are formed again
    /// in `S` on first use. A calculation handed to a problem of another precision runs in the
    /// problem's. A PAW-LCAO supercell is formed in the scalar of its crystal setup (its blocks,
    /// columns and engine tables are of that scalar), so it is carried to the same scalar only.
    pub fn converted<S: MolecularReal>(&self) -> Result<MolecularIntegrals<S>> {
        let ctx = &self.context;
        let m = self.m();
        let widen = |values: &Buffer<R>| crate::two_body::convert_buffer::<R, S>(ctx, values);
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
            output: self.output.clone(),
            basis: {
                let mut basis = Basis::from_orbitals(ctx, self.basis.orbitals.clone())?;
                basis.atomic_grid = self.basis.atomic_grid;
                basis.oriented_grid = self.basis.oriented_grid;
                basis.zora = self.basis.zora.clone();
                basis.fit = self.basis.fit.clone();
                basis
            },
            samples: samples_in::<S>(ctx, &self.samples)?,
            orthonormal_samples: samples_in::<S>(ctx, &self.orthonormal_samples)?,
            overlap: widen(&self.overlap)?,
            kinetic: widen(&self.kinetic)?,
            potential: widen(&self.potential)?,
            lowdin: self.lowdin.map(|v| S::constant(v.widen())),
            one: widen(&self.one)?,
            eri: Mutex::new(None),
            cholesky_tolerance: self.cholesky_tolerance,
            fixed_pivots: pivots,
            fixed_kept: self.fixed_kept.clone(),
            nuclear: S::constant(self.nuclear.widen()),
            kinetic_method: self.kinetic_method.clone(),
            overlap_min: S::constant(self.overlap_min.widen()),
            resolution_ratios: self
                .resolution_ratios
                .iter()
                .map(|ratio| S::constant(ratio.widen()))
                .collect(),
            corrections: self.corrections.clone(),
            paw_setup: self.paw_setup.clone(),
            supercell: self.supercell.clone(),
            madelung: self.madelung,
            paw_supercell: self.supercell_source_in::<S>()?,
            atomic: self.atomic_in::<S>()?,
            atomic_hubbard: self.atomic_hubbard.clone(),
            spin_orbit: Default::default(),
            electric_field: self.electric_field,
            solvent: self.solvent.clone(),
            reaction: self.reaction.as_ref().map(|r| {
                Arc::new(crate::solvation::ReactionField {
                    solvent: r.solvent.clone(),
                    density: r.density.map(|v| S::constant(v.widen())),
                })
            }),
            _matrices: ctx.reserve(product(&[m, m, 8, 12])?)?,
        })
    }

    /// The supercell source of these integrals in the scalar `S`: shared when `S` is this scalar,
    /// refused by name for the other (a supercell is built at the precision of its setup).
    fn supercell_source_in<S: MolecularReal>(&self) -> Result<Option<Arc<PawSupercellSource<S>>>> {
        let Some(source) = &self.paw_supercell else {
            return Ok(None);
        };
        let shared: Arc<dyn std::any::Any + Send + Sync> = source.clone();
        match shared.downcast::<PawSupercellSource<S>>() {
            Ok(same) => Ok(Some(same)),
            Err(_) => Err(mandacaru_math::Error::Unsupported(format!(
                "a PAW-LCAO supercell is built at the precision of its crystal setup ({}): it \
                 is not carried to {}; build the supercell at that precision",
                R::precision().name(),
                S::precision().name()
            ))),
        }
    }
}
