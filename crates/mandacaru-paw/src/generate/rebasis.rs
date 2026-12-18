//! A span-preserving re-basis of the references of one channel.
//!
//! The partial waves of a channel are only a basis of the space the dataset describes: any
//! invertible `T` takes the all-electron waves, the smooth waves and the raw projectors to
//! `phi T`, `phi~ T`, `chi T` and the dual projectors to `p~ T^-T`, the one-center matrices
//! (`B`, `q`, `Delta T`, `Delta V`, the coupling) to `T^T X T`, and the Bessel coefficients of
//! the smooth waves to `T^T c`. The duality `<p~_i|phi~_j> = delta_ij`, the overlap operator
//! `1 + sum |p~> q <p~|` (a similarity transformation) and every scattering property are
//! unchanged; only the basis inside the span moves.
//!
//! A third reference whose smooth wave is nearly in the span of the first two leaves a
//! difference of a norm of 1e-3 inside the sphere: the dual projector of that direction is 1e3
//! high and `B` is as ill-conditioned as the difference is small. [`orthonormalize_scattering`]
//! takes the smooth waves of the scattering references orthonormal in the sphere (and
//! orthogonal to the bound references, which stay as they are: they carry the occupations).
use super::assemble::PawChannel;
use crate::{
    diagnose::quality::kinetic_above,
    invalid,
    record::{Array, PawDataset},
};
use mandacaru_math::{product, spline::simpson_weights, Buffer, Context, Result};
use nalgebra::DMatrix;

/// `T` that leaves the first `fixed` waves as they are and replaces each scattering wave by the
/// part of it orthogonal to the waves before it, of norm `scale`, in the Gram matrix `gram` of the
/// smooth waves in the sphere (the Cholesky factor of the Schur complement of the fixed block).
pub fn orthonormalize_scattering(
    gram: &DMatrix<f64>,
    fixed: usize,
    scale: f64,
) -> Result<DMatrix<f64>> {
    let count = gram.nrows();
    if !(scale > 0. && scale.is_finite()) {
        return Err(invalid(
            "re-basis: the norm of the scattering waves must be positive",
        ));
    }
    if gram.ncols() != count || fixed == 0 || fixed > count {
        return Err(invalid(
            "re-basis: the Gram matrix and the bound references disagree",
        ));
    }
    let mut t = DMatrix::<f64>::identity(count, count);
    if fixed == count {
        return Ok(t);
    }
    let rest = count - fixed;
    let a11 = gram.view((0, 0), (fixed, fixed)).into_owned();
    let a12 = gram.view((0, fixed), (fixed, rest)).into_owned();
    let a22 = gram.view((fixed, fixed), (rest, rest)).into_owned();
    let a11_inverse = a11
        .clone()
        .cholesky()
        .ok_or_else(|| invalid("re-basis: the bound references are linearly dependent"))?
        .inverse();
    let schur = &a22 - a12.transpose() * &a11_inverse * &a12;
    let factor = schur.clone().cholesky().ok_or_else(|| {
        invalid("re-basis: a scattering reference lies in the span of the others")
    })?;
    // phi~' = (phi~_rest - phi~_fixed A11^-1 A12) L^-T, with L L^T the Schur complement.
    let l_inverse_t = factor
        .l()
        .try_inverse()
        .ok_or_else(|| invalid("re-basis: singular Cholesky factor"))?
        .transpose();
    let top = -(&a11_inverse * &a12) * &l_inverse_t;
    t.view_mut((0, fixed), (fixed, rest)).copy_from(&top);
    t.view_mut((fixed, fixed), (rest, rest))
        .copy_from(&l_inverse_t);
    // The norm of each scattering wave: the one the sphere gives them, `scale`. Orthonormal
    // (`scale` 1) the third wave of a nearly dependent set is the large amplification of a small
    // difference, and its kinetic energy above the grid's cutoff grows with the square of it.
    for j in fixed..count {
        for a in 0..count {
            t[(a, j)] *= scale;
        }
    }
    Ok(t)
}

/// `out_j = sum_a m[a, j] rows_a` for `rows` of `count x n` flat.
pub fn combine_rows(m: &DMatrix<f64>, rows: &[f64], n: usize) -> Vec<f64> {
    let count = m.nrows();
    let mut out = vec![0.; m.ncols() * n];
    for j in 0..m.ncols() {
        for a in 0..count {
            let weight = m[(a, j)];
            if weight != 0. {
                for p in 0..n {
                    out[j * n + p] += weight * rows[a * n + p];
                }
            }
        }
    }
    out
}

fn congruent(t: &DMatrix<f64>, x: &DMatrix<f64>) -> DMatrix<f64> {
    t.transpose() * x * t
}

fn symmetric(t: &DMatrix<f64>, x: &DMatrix<f64>) -> DMatrix<f64> {
    let y = congruent(t, x);
    (&y + y.transpose()) * 0.5
}

fn table(ctx: &Context, values: &[f64]) -> Result<Buffer<f64>> {
    let mut buffer = ctx.allocate::<f64>(values.len())?;
    buffer.as_mut_slice().copy_from_slice(values);
    Ok(buffer)
}

impl PawChannel {
    /// The channel in the basis `phi T`: see the module. `T` must be invertible.
    pub fn rebased(self, ctx: &Context, t: &DMatrix<f64>) -> Result<PawChannel> {
        let count = self.reference_energies.len();
        let n = self.pseudo_waves.as_slice().len() / count.max(1);
        if t.nrows() != count
            || t.ncols() != count
            || product(&[count, n])? != self.pseudo_waves.as_slice().len()
        {
            return Err(invalid(
                "re-basis: T does not match the references of the channel",
            ));
        }
        let inverse = t
            .clone()
            .try_inverse()
            .ok_or_else(|| invalid("re-basis: T is singular"))?;
        let projectors = combine_rows(&inverse.transpose(), self.projectors.as_slice(), n);
        let pseudo = combine_rows(t, self.pseudo_waves.as_slice(), n);
        let raw = combine_rows(t, self.raw_projectors.as_slice(), n);
        let kinetic_difference = symmetric(t, &self.kinetic_difference);
        let potential_difference = symmetric(t, &self.potential_difference);
        let coupling_screened = symmetric(t, &self.coupling_screened);
        let consistency_error =
            (&coupling_screened - (&kinetic_difference + &potential_difference)).amax();
        Ok(PawChannel {
            coefficients: t.transpose() * &self.coefficients,
            pseudo_waves: table(ctx, &pseudo)?,
            projectors: table(ctx, &projectors)?,
            raw_projectors: table(ctx, &raw)?,
            overlap_correction: symmetric(t, &self.overlap_correction),
            norm_correction: symmetric(t, &self.norm_correction),
            kinetic_difference,
            potential_difference,
            coupling_screened,
            vanderbilt: congruent(t, &self.vanderbilt),
            smooth_gram: symmetric(t, &self.smooth_gram),
            consistency_error,
            ..self
        })
    }
}

/// How [`rebase_dataset`] picks the norm of the scattering waves.
#[derive(Debug, Clone, Copy)]
pub enum Rebase {
    /// The same norm in every channel.
    Scale(f64),
    /// Only the channels whose Vanderbilt matrix has a condition above `above`, each at the norm
    /// (from [`AUTO_SCALES`]) that conditions it best, and only when that lowers the condition.
    Auto { above: f64 },
}

/// The norms [`Rebase::Auto`] tries.
pub const AUTO_SCALES: [f64; 16] = [
    0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1., 1.5, 2., 3., 5.,
];

/// What the re-basis of a stored record did to one channel.
#[derive(Debug, Clone)]
pub struct RebaseNote {
    pub l: usize,
    /// References in the channel, and how many of them (the first ones) stayed as they were.
    pub count: usize,
    pub fixed: usize,
    /// Condition number of the Vanderbilt matrix (singular values) before and after.
    pub before: f64,
    pub after: f64,
    /// The norm of the scattering waves, `None` when the channel was left as it is.
    pub scale: Option<f64>,
}

fn condition(b: &DMatrix<f64>) -> f64 {
    let values = b.clone().svd(false, false).singular_values;
    values.max() / values.min()
}

fn matrix_of(a: &Array, count: usize, what: &str) -> Result<DMatrix<f64>> {
    if a.data().len() != count * count {
        return Err(invalid(format!(
            "re-basis: {what} is not a {count} x {count} matrix"
        )));
    }
    Ok(DMatrix::from_row_slice(count, count, a.data()))
}

fn array_of(ctx: &Context, shape: Vec<usize>, values: &[f64]) -> Result<Array> {
    let mut data = ctx.allocate::<f64>(product(&shape)?)?;
    data.as_mut_slice().copy_from_slice(values);
    Ok(Array { shape, data })
}

fn array_of_matrix(ctx: &Context, m: &DMatrix<f64>) -> Result<Array> {
    let mut values = Vec::with_capacity(m.nrows() * m.ncols());
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            values.push(m[(i, j)]);
        }
    }
    array_of(ctx, vec![m.nrows(), m.ncols()], &values)
}

fn flat(tables: &[Buffer<f64>]) -> Vec<f64> {
    tables
        .iter()
        .flat_map(|t| t.as_slice().iter().copied())
        .collect()
}

fn split(ctx: &Context, values: &[f64], count: usize, n: usize) -> Result<Vec<Buffer<f64>>> {
    (0..count)
        .map(|i| ctx.copy_slice(&values[i * n..(i + 1) * n]))
        .collect()
}

/// The span-preserving re-basis of every channel of a stored record (see the module): the first
/// references of a channel (those holding electrons, at least one) stay, the scattering ones
/// become the part of themselves orthogonal to the earlier waves inside the sphere, of norm
/// the norm `how` gives. The smooth, all-electron and raw-projector tables go by `T`, the dual projectors by
/// `T^-T`, the Bessel coefficients by `T^T`, the one-center matrices by `T^T X T`; the reference
/// energies, occupations, duality and overlap-operator spectrum do not move, and the residual
/// kinetic energies are formed again from the new expansions. A record with a spin-orbit part is
/// refused (its `j` tables are not re-based).
pub fn rebase_dataset(
    ctx: &Context,
    dataset: &mut PawDataset,
    how: Rebase,
) -> Result<Vec<RebaseNote>> {
    if !dataset.spin_orbit.is_empty() {
        return Err(invalid(
            "re-basis: a record with a spin-orbit part is not re-based",
        ));
    }
    let r = dataset.r.as_slice().to_vec();
    let n = r.len();
    let mut notes = Vec::new();
    for (&l, channel) in dataset.channels.iter_mut() {
        let count = channel.reference_energies.data().len();
        if count < 2 || channel.pseudo_waves.len() != count {
            continue;
        }
        let fixed = channel
            .occupations
            .data()
            .iter()
            .filter(|o| **o > 0.)
            .count()
            .clamp(1, count);
        let inner = r.partition_point(|x| *x <= channel.r_cut);
        if inner < 3 {
            return Err(invalid(
                "re-basis: the sphere holds fewer than three radial points",
            ));
        }
        let weights = simpson_weights(&r[..inner])?;
        let mut gram = DMatrix::<f64>::zeros(count, count);
        for a in 0..count {
            for b in 0..count {
                let (ua, ub) = (
                    channel.pseudo_waves[a].as_slice(),
                    channel.pseudo_waves[b].as_slice(),
                );
                gram[(a, b)] = (0..inner).map(|p| weights[p] * ua[p] * ub[p]).sum();
            }
        }
        let before = matrix_of(&channel.vanderbilt, count, "the Vanderbilt matrix")?;
        let scale = match how {
            Rebase::Scale(scale) => Some(scale),
            Rebase::Auto { above } => {
                let current = condition(&before);
                let best = if fixed < count && current > above {
                    AUTO_SCALES
                        .iter()
                        .filter_map(|&s| {
                            let t = orthonormalize_scattering(&gram, fixed, s).ok()?;
                            Some((s, condition(&congruent(&t, &before))))
                        })
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                } else {
                    None
                };
                best.filter(|(_, c)| *c < 0.9 * current).map(|(s, _)| s)
            }
        };
        let Some(scale) = scale else {
            let current = condition(&before);
            notes.push(RebaseNote {
                l: l as usize,
                count,
                fixed,
                before: current,
                after: current,
                scale: None,
            });
            continue;
        };
        let t = orthonormalize_scattering(&gram, fixed, scale)?;
        let inverse = t
            .clone()
            .try_inverse()
            .ok_or_else(|| invalid("re-basis: T is singular"))?;
        let sym = |x: &Array, what: &str| -> Result<Array> {
            array_of_matrix(ctx, &symmetric(&t, &matrix_of(x, count, what)?))
        };
        let kinetic = symmetric(
            &t,
            &matrix_of(&channel.kinetic_difference, count, "kinetic_difference")?,
        );
        let potential = symmetric(
            &t,
            &matrix_of(&channel.potential_difference, count, "potential_difference")?,
        );
        let screened = symmetric(
            &t,
            &matrix_of(&channel.coupling_screened, count, "coupling_screened")?,
        );
        let after = congruent(&t, &before);
        let terms = channel
            .wave_coefficients
            .first()
            .map_or(0, |a| a.data().len());
        let mut c = DMatrix::<f64>::zeros(count, terms);
        for (i, row) in channel.wave_coefficients.iter().enumerate() {
            for k in 0..terms {
                c[(i, k)] = row.data()[k];
            }
        }
        let c = t.transpose() * c;
        channel.wave_coefficients = (0..count)
            .map(|i| {
                let row = (0..terms).map(|k| c[(i, k)]).collect::<Vec<_>>();
                array_of(ctx, vec![terms], &row)
            })
            .collect::<Result<Vec<_>>>()?;
        channel.ae_waves = split(
            ctx,
            &combine_rows(&t, &flat(&channel.ae_waves), n),
            count,
            n,
        )?;
        channel.pseudo_waves = split(
            ctx,
            &combine_rows(&t, &flat(&channel.pseudo_waves), n),
            count,
            n,
        )?;
        channel.raw_projectors = split(
            ctx,
            &combine_rows(&t, &flat(&channel.raw_projectors), n),
            count,
            n,
        )?;
        channel.projectors = split(
            ctx,
            &combine_rows(&inverse.transpose(), &flat(&channel.projectors), n),
            count,
            n,
        )?;
        channel.coupling = sym(&channel.coupling, "coupling")?;
        channel.overlap_correction = sym(&channel.overlap_correction, "overlap_correction")?;
        channel.norm_correction = sym(&channel.norm_correction, "norm_correction")?;
        channel.consistency_error = (&screened - (&kinetic + &potential)).amax();
        channel.kinetic_difference = array_of_matrix(ctx, &kinetic)?;
        channel.potential_difference = array_of_matrix(ctx, &potential)?;
        channel.coupling_screened = array_of_matrix(ctx, &screened)?;
        channel.vanderbilt = array_of_matrix(ctx, &after)?;
        notes.push(RebaseNote {
            l: l as usize,
            count,
            fixed,
            before: condition(&before),
            after: condition(&after),
            scale: Some(scale),
        });
    }
    for note in notes.iter().filter(|n| n.scale.is_some()) {
        let l = note.l as u32;
        let q_cut = dataset.channels[&l].q_cut;
        let residuals = (0..note.count)
            .map(|index| kinetic_above(ctx, dataset, note.l, index, q_cut))
            .collect::<Result<Vec<_>>>()?;
        if let Some(channel) = dataset.channels.get_mut(&l) {
            channel.residual_kinetic = array_of(ctx, vec![note.count], &residuals)?;
        }
    }
    Ok(notes)
}
