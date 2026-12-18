//! The one-center Coulomb energy of a dataset's projector pairs and the partial waves it reads: the
//! all-electron pair-pair energy less the smooth-plus-compensation one inside the augmentation
//! sphere (`Delta W[a, b, c, d]`). The crystal's sphere Hartree (`mandacaru-periodic`) and the
//! radial atom ([`crate::validate::transfer`]) both read it here.
use crate::{
    generate::assemble::PROJECTOR_CONDITION_MAXIMUM, invalid,
    validate::record_gates::projector_condition,
};
use crate::{
    multipole_pairs::smooth_waves, multipole_pairs::ChannelWaves, onecenter::one_center_tensor,
    onecenter::Basis, onecenter::Channel, onecenter::Projector, onecenter::Sphere,
    onecenter::Tensor, record::PawDataset,
};
use mandacaru_math::{Context, Real, Result};
use nalgebra::DMatrix;
use std::ops::{AddAssign, Mul};

/// One channel's partial waves on the dataset grid: the all-electron waves, the smooth waves
/// rebuilt from their Bessel expansions (beyond `r_cut` they are the all-electron ones) and the
/// Vanderbilt matrix.
pub struct Partial<R: Real = f64> {
    pub l: usize,
    pub waves: usize,
    pub ae: Vec<R>,
    pub ps: Vec<R>,
    pub vanderbilt: Vec<R>,
    pub overlap: Vec<R>,
    pub r_cut: R,
}

pub fn partials(dataset: &PawDataset) -> Result<Vec<Partial>> {
    partials_in::<f64>(dataset)
}

/// [`partials`] in the scalar `R`: the file's tables are rounded once into `R` and the smooth
/// waves are rebuilt from their Bessel expansions in `R`.
pub fn partials_in<R: Real>(dataset: &PawDataset) -> Result<Vec<Partial<R>>> {
    let table = |values: &[f64]| -> Vec<R> { values.iter().map(|&v| R::constant(v)).collect() };
    let radii = table(dataset.r.as_slice());
    dataset
        .channels
        .iter()
        .map(|(&l, channel)| {
            let waves = channel.ae_waves.len();
            let flat = |tables: &[mandacaru_math::Buffer<f64>]| -> Vec<R> {
                tables
                    .iter()
                    .flat_map(|t| t.as_slice().iter().map(|&v| R::constant(v)))
                    .collect()
            };
            let ae = flat(&channel.ae_waves);
            let coefficients: Vec<R> = channel
                .wave_coefficients
                .iter()
                .flat_map(|a| a.data().iter().map(|&v| R::constant(v)))
                .collect();
            let wavevectors: Vec<R> = channel
                .wavevectors
                .iter()
                .flat_map(|a| a.data().iter().map(|&v| R::constant(v)))
                .collect();
            let ps = smooth_waves(
                &radii,
                &ChannelWaves {
                    l: l as usize,
                    r_cut: R::constant(channel.r_cut),
                    ae: &ae,
                    coefficients: &coefficients,
                    wavevectors: &wavevectors,
                    waves,
                },
            )?;
            Ok(Partial {
                l: l as usize,
                waves,
                ae,
                ps,
                vanderbilt: table(channel.vanderbilt.data()),
                overlap: table(channel.overlap_correction.data()),
                r_cut: R::constant(channel.r_cut),
            })
        })
        .collect()
}

/// `DeltaW[a, b, c, d]` of an atom's projectors under the bare Coulomb kernel: the
/// all-electron pair-pair energy less the smooth-plus-compensation one inside the augmentation
/// sphere. Not symmetrized under the exchange of the two pairs (the radial integral is not
/// exact to that order, about 1e-5 relative).
pub fn onsite_remainder(
    ctx: &Context,
    dataset: &PawDataset,
    basis: Basis,
    projectors: &[Projector],
) -> Result<Tensor> {
    onsite_remainder_in::<f64>(ctx, dataset, basis, projectors)
}

/// [`onsite_remainder`] in the scalar `R`: the partial waves are rounded once from the file into
/// `R` and the radial Coulomb integrals and the angular couplings run in `R`.
pub fn onsite_remainder_in<R: Real>(
    ctx: &Context,
    dataset: &PawDataset,
    basis: Basis,
    projectors: &[Projector],
) -> Result<Tensor<R>> {
    let partial = partials_in::<R>(dataset)?;
    let radii: Vec<R> = dataset
        .r
        .as_slice()
        .iter()
        .map(|&v| R::constant(v))
        .collect();
    let sphere = Sphere {
        r: &radii,
        channels: partial
            .iter()
            .map(|p| Channel {
                l: p.l,
                waves: p.waves,
                ae: &p.ae,
                ps: &p.ps,
                vanderbilt: &p.vanderbilt,
                r_cut: p.r_cut,
            })
            .collect(),
        compensation_radius: R::constant(dataset.compensation_radius),
    };
    one_center_tensor(ctx, &sphere, basis, projectors, 0.)
}

/// `sum_cd W[ab, cd] dX[cd]`: one row `ab` of the pair-pair tensor `W` (row-major, `n^2` entries
/// per row) contracted with the change `dX` of the projected density matrix (`dX[c n + d]`). The
/// Hartree remainder `(1/2) dX . W . dX` and its operator `W . dX` of every route (the crystal's
/// spheres, the radial atom of the transfer gate) are this contraction row by row.
pub fn contract_row<T>(row: &[T], delta: &[T]) -> T
where
    T: Copy + Default + Mul<Output = T> + AddAssign,
{
    let mut sum = T::default();
    for (w, d) in row.iter().zip(delta) {
        sum += *w * *d;
    }
    sum
}

/// `V^{-1}` of the Vanderbilt matrix of angular momentum `l` of `record`, the map from a raw
/// projector basis to the dual one (`X_raw = V^T X_dual V`); `None` for an `l` without a channel
/// (it has no projector either). The one place a route takes the inverse.
pub fn vanderbilt_inverse(record: &PawDataset, l: usize) -> Result<Option<DMatrix<f64>>> {
    let Some(channel) = record.channels.get(&(l as u32)) else {
        return Ok(None);
    };
    let refs = (channel.vanderbilt.data().len() as f64).sqrt().round() as usize;
    DMatrix::from_row_slice(refs, refs, channel.vanderbilt.data())
        .try_inverse()
        .map(Some)
        .ok_or_else(|| invalid("a Vanderbilt matrix of the dataset is singular"))
}

/// The largest condition number of a channel's Vanderbilt matrix of `record` and its angular
/// momentum (`(1, 0)` for a record without channels).
pub fn worst_vanderbilt_condition(record: &PawDataset) -> (f64, usize) {
    let mut worst = (1., 0);
    for (l, channel) in &record.channels {
        let condition = projector_condition(channel);
        if !(condition <= worst.0) {
            worst = (condition, *l as usize);
        }
    }
    worst
}

/// Why the exact sphere terms are not applied to a raw projector basis of `record` (`name` its
/// label in the message): a Vanderbilt matrix whose condition number is above
/// [`PROJECTOR_CONDITION_MAXIMUM`], the dataset generator's own bound. The raw projections reach
/// the partial-wave occupations through the inverse of that matrix, which amplifies their noise
/// by the square of its condition number; the exact terms weigh the direction the projectors
/// barely see heavily. Measured on the shipped libraries: bcc iron (`s` channel, 2678 in
/// `lda-sr`, 3046 in `pbe-sr`) leaves the physical state on the first live plane-wave
/// diagonalization; the species that run well have up to 763 (C), the 3d neighbors of iron 74
/// to 303. Above the bound a route keeps the dataset's linear terms and says so.
pub fn exact_terms_refusal(record: &PawDataset, name: &str) -> Option<String> {
    let (condition, l) = worst_vanderbilt_condition(record);
    (condition > PROJECTOR_CONDITION_MAXIMUM).then(|| {
        format!(
            "the dataset {name} has a Vanderbilt matrix of condition {condition:.0} at l = {l}, \
             above {PROJECTOR_CONDITION_MAXIMUM}: the sphere Hartree and exchange-correlation \
             stay linearized at the reference atom"
        )
    })
}
