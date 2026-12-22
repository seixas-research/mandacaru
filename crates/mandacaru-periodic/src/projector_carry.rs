//! The dual projections of a float32 crystal in a raw projector basis.
//!
//! The raw projections `C_raw = <p_raw | chi>` and the dual ones `C_dual = <p_dual | chi>` of a
//! crystal differ by the Vanderbilt matrix of each angular momentum, `C_raw = C_dual V`, so
//! `C_dual = C_raw G` with `G = V^-1` block diagonal over `(atom, l, m)`. The exact sphere terms of
//! a raw-basis crystal are formed from the dual projections: the dual occupations are of the order
//! of the electrons they hold, while the raw ones are sums of terms `cond(V)` times larger that
//! cancel, and a float32 matrix product of the raw projections leaves `cond^2 * epsilon` of them
//! (measured: `cond` up to 692 for `lda-sr`).
//!
//! Two routes make them, neither a float64 product:
//!
//! * The setup projects the basis functions on the dual radial functions the dataset file stores
//!   ([`dual_projectors`]), the way it projects them on the raw ones; the matrices are rounded once
//!   to the crystal's scalar with the raw ones. The error is that of the raw projections.
//! * A crystal that did not come from a setup (a loaded snapshot, a float64 crystal converted to
//!   float32) forms them from its own float32 raw projections and `G`, inverted from the file's
//!   rounded `V` in float32 ([`dual_map`], [`attach`]): `cond * epsilon`, not `cond^2 * epsilon`.
use crate::{
    description::Description,
    invalid,
    setup::{shells::Radial, spheres::Projector},
    Crystal,
};
use mandacaru_math::{storage::Precision, Context, Real, Result};
use mandacaru_paw::record::PawDataset;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::{collections::HashMap, path::Path, sync::Arc};

/// The projectors of `projectors` with the radial function of the dataset's dual table in place of
/// the raw one: the same atom, `(l, m)`, index, center and cutoff. `datasets` holds one record per
/// species and `atoms_species` the species of each atom.
pub(crate) fn dual_projectors(
    ctx: &Context,
    datasets: &[Arc<PawDataset>],
    atoms_species: &[usize],
    projectors: &[Projector],
) -> Result<Vec<Projector>> {
    let mut radials: HashMap<(usize, usize, usize), Arc<Radial>> = HashMap::new();
    projectors
        .iter()
        .map(|projector| {
            let species = *atoms_species
                .get(projector.atom)
                .ok_or_else(|| invalid("a projector names an atom the setup does not have"))?;
            let key = (species, projector.l, projector.index);
            let radial = match radials.get(&key) {
                Some(radial) => radial.clone(),
                None => {
                    let record = datasets.get(species).ok_or_else(|| {
                        invalid("a projector names a species the setup does not have")
                    })?;
                    let channel = record.channels.get(&(projector.l as u32)).ok_or_else(|| {
                        invalid("a projector has an angular momentum without a channel")
                    })?;
                    let table = channel.projectors.get(projector.index).ok_or_else(|| {
                        invalid("a projector has a radial index its channel lacks")
                    })?;
                    let radial = Arc::new(Radial::new(
                        ctx,
                        record.r.as_slice(),
                        table.as_slice(),
                        None,
                    )?);
                    radials.insert(key, radial.clone());
                    radial
                }
            };
            Ok(Projector {
                radial,
                ..projector.clone()
            })
        })
        .collect()
}

/// `V^-1` of the Vanderbilt matrix of angular momentum `l` of `record`, the file's numbers
/// rounded once to `R` and inverted in `R`; `None` for an `l` without a channel.
pub(crate) fn vanderbilt_pair<R: Real>(
    record: &PawDataset,
    l: usize,
) -> Result<Option<(DMatrix<R>, DMatrix<R>)>> {
    let Some(channel) = record.channels.get(&(l as u32)) else {
        return Ok(None);
    };
    let refs = (channel.vanderbilt.data().len() as f64).sqrt().round() as usize;
    let forward =
        DMatrix::from_row_slice(refs, refs, channel.vanderbilt.data()).map(|x| R::constant(x));
    let inverse = forward
        .clone()
        .try_inverse()
        .ok_or_else(|| invalid("a Vanderbilt matrix of the dataset is singular"))?;
    Ok(Some((forward, inverse)))
}

/// `G` of a crystal's projector columns, `p x p` in `R`: `G[a, x] = V_l^-1[index_a, index_x]` for
/// two columns of one atom and one `(l, m)`, zero elsewhere. `C_dual = C_raw G`.
pub(crate) fn dual_map<R: Real>(
    ctx: &Context,
    description: &Description,
) -> Result<DMatrix<Complex<R>>> {
    let p = description.projectors.len();
    let mut records: HashMap<(String, String), Arc<PawDataset>> = HashMap::new();
    let mut inverses: HashMap<(String, String, usize), DMatrix<R>> = HashMap::new();
    let mut map = DMatrix::<Complex<R>>::zeros(p, p);
    for (a, from) in description.projectors.iter().enumerate() {
        let (file, digest) = description
            .datasets
            .get(from.0)
            .ok_or_else(|| invalid("a projector names an atom the crystal does not have"))?;
        let key = (file.clone(), digest.clone());
        if !records.contains_key(&key) {
            records.insert(
                key.clone(),
                Arc::new(PawDataset::read(ctx, Path::new(file))?),
            );
        }
        let inverse_key = (file.clone(), digest.clone(), from.1);
        if !inverses.contains_key(&inverse_key) {
            let (_, inverse) = vanderbilt_pair::<R>(&records[&key], from.1)?
                .ok_or_else(|| invalid("a projector has an angular momentum without a channel"))?;
            inverses.insert(inverse_key.clone(), inverse);
        }
        let inverse = &inverses[&inverse_key];
        for (x, to) in description.projectors.iter().enumerate() {
            if to.0 == from.0 && to.1 == from.1 && to.2 == from.2 {
                map[(a, x)] = Complex::new(inverse[(from.3, to.3)], R::ZERO);
            }
        }
    }
    Ok(map)
}

/// Gives every point of a float32 crystal in a raw projector basis that lacks them its dual
/// projections, `C_raw G` formed in float32 ([`dual_map`]). A crystal at float64, in the dual
/// basis, without a recorded setup or with the projections already is left as it is. The
/// plane-wave crystals have no projections to carry: their SCF forms the dual projections on the
/// reciprocal tables itself (`plane_waves::Projections::dual`).
pub(crate) fn attach<R: crate::real::PeriodicReal>(crystal: &mut Crystal<R>) -> Result<()> {
    if R::PRECISION != Precision::Float32
        || crystal
            .points
            .iter()
            .all(|point| point.dual_projections.is_some() || point.projections.nrows() == 0)
    {
        return Ok(());
    }
    let map = {
        let Some(description) = crystal.recorded_description() else {
            return Ok(());
        };
        if description.projector_basis != "raw" {
            return Ok(());
        }
        dual_map::<R>(&crystal.context, description)?
    };
    for point in &mut crystal.points {
        if point.dual_projections.is_none() && point.projections.nrows() > 0 {
            point.dual_projections = Some(&point.projections * &map);
        }
    }
    Ok(())
}
