//! The spectral function of a Bloch run along a band path.
//!
//! [`mandacaru_periodic::kpath::select`] names the mesh points on the path; this module resolves
//! `A(k, omega)` there with [`bloch_spectral_on`], once per distinct source point. Without a zone
//! the sources are the path's own mesh points, so every row is an exact Lehmann spectrum of the
//! state. With a [`Zone`] the sources are the irreducible representatives of their stars and a
//! row is that of its star's representative: the state is assumed symmetric under the point
//! group and time reversal. The assumption is audited, not trusted: the representative of the
//! largest star and one other member of it are both resolved, and the relative `L1` difference
//! of their broadened spectral functions is the [`Audit::residual`]. A variational state of a
//! degenerate shell (the restricted reference of a half-filled square lattice, whose X and Y
//! points are degenerate) breaks the symmetry and the residual shows it.
use super::periodic::{bloch_spectral_on, BlochSpectral};
use super::real::MolecularReal;
use super::{transform::Model, MeanField, MolecularIntegrals};
use crate::{spectral::OccupationState, spectral::Spectral};
use mandacaru_algebra::Scalar;
use mandacaru_math::gemm::running_sum;
use mandacaru_math::{Context, Result};
use mandacaru_periodic::invalid;
use mandacaru_periodic::{kpath::PathPoints, kpath::Zone, kpath::AUDIT_TOLERANCE};

/// The symmetry audit of a reduced spectral function.
#[derive(Clone, Debug, PartialEq)]
pub struct Audit {
    pub representative: [f64; 3],
    pub image: [f64; 3],
    /// Members of the audited star.
    pub star_size: usize,
    /// `sum |A(rep) - A(image)| / sum A(rep)` on the energy axis.
    pub residual: f64,
    /// `residual <= AUDIT_TOLERANCE`.
    pub symmetric: bool,
}

/// `A(k, omega)` at the points of a path.
pub struct PathSpectral<T: Scalar = f64> {
    /// One row per path point (`kpoints` are the points of the path).
    pub spectral: BlochSpectral<T>,
    pub axis: Vec<T>,
    pub audit: Option<Audit>,
}

fn same(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| ((a[i] - b[i]) - (a[i] - b[i]).round()).abs() < 1e-8)
}

impl<T: Scalar> BlochSpectral<T> {
    /// The rows `sources[i]` of `self`, one per entry, relabeled with `kpoints`.
    pub fn gather(&self, sources: &[usize], kpoints: Vec<[f64; 3]>) -> Result<BlochSpectral<T>> {
        if sources.len() != kpoints.len() || sources.iter().any(|&s| s >= self.kpoints.len()) {
            return Err(invalid(
                "a gathered spectral function names a missing k-point",
            ));
        }
        let n = self.n_primitive;
        let pick = |rows: &[[crate::spectral::Poles<T>; 2]]| {
            sources
                .iter()
                .flat_map(|&s| rows[s * n..(s + 1) * n].iter().cloned())
                .collect::<Vec<_>>()
        };
        Ok(BlochSpectral {
            kpoints,
            n_primitive: n,
            parts: Spectral {
                ground_energy: self.parts.ground_energy,
                addition: pick(&self.parts.addition),
                removal: pick(&self.parts.removal),
            },
        })
    }
}

/// `A(k, omega)` of `state` at the points of `path`; see the module documentation. `eta` is the
/// Lorentzian half-width of the audit and of the default axis (`axis` is used when given,
/// otherwise `n_axis` points spanning the poles).
/// Spectral broadening and Krylov parameters for Bloch-path spectral functions.
#[derive(Clone, Copy, Debug)]
pub struct PathSpectralOptions<'a, T: Scalar = f64> {
    pub eta: T,
    pub axis: Option<&'a [T]>,
    pub n_axis: usize,
    pub krylov: usize,
}

pub fn bloch_path_spectral<T: MolecularReal>(
    ctx: &Context,
    integrals: &MolecularIntegrals<T>,
    mean_field: &MeanField<T>,
    model: &Model<T>,
    state: &OccupationState<T>,
    (path, zone): (&PathPoints, Option<&Zone>),
    options: PathSpectralOptions<'_, T>,
) -> Result<PathSpectral<T>> {
    let reference = crate::periodic::BlochReference::from_molecular(integrals, mean_field)?;
    bloch_path_spectral_on(ctx, &reference, model, state, (path, zone), options)
}

/// [`bloch_path_spectral`] on the reference of any engine.
pub fn bloch_path_spectral_on<T: MolecularReal>(
    ctx: &Context,
    reference: &crate::periodic::BlochReference<T>,
    model: &Model<T>,
    state: &OccupationState<T>,
    (path, zone): (&PathPoints, Option<&Zone>),
    options: PathSpectralOptions<'_, T>,
) -> Result<PathSpectral<T>> {
    let PathSpectralOptions {
        eta,
        axis,
        n_axis,
        krylov,
    } = options;
    let mut sources: Vec<[f64; 3]> = vec![];
    let mut row = Vec::with_capacity(path.kpoints.len());
    for k in &path.kpoints {
        let source = match zone {
            Some(zone) => zone.mesh.points[zone.star_of(*k)?],
            None => *k,
        };
        let index = match sources.iter().position(|s| same(*s, source)) {
            Some(i) => i,
            None => {
                sources.push(source);
                sources.len() - 1
            }
        };
        row.push(index);
    }
    let computed = bloch_spectral_on(ctx, reference, model, state, &sources, krylov)?;
    let axis = match axis {
        Some(a) => a.to_vec(),
        None => computed.default_axis(eta, n_axis)?,
    };
    let audit = match zone {
        Some(zone) => audit(ctx, reference, model, state, zone, (&axis, eta, krylov))?,
        None => None,
    };
    Ok(PathSpectral {
        spectral: computed.gather(&row, path.kpoints.clone())?,
        axis,
        audit,
    })
}

fn audit<T: MolecularReal>(
    ctx: &Context,
    reference: &crate::periodic::BlochReference<T>,
    model: &Model<T>,
    state: &OccupationState<T>,
    zone: &Zone,
    (axis, eta, krylov): (&[T], T, usize),
) -> Result<Option<Audit>> {
    let mut sizes = vec![0usize; zone.mesh.points.len()];
    for &star in &zone.mesh.mapping {
        sizes[star] += 1;
    }
    let Some((star, &size)) = sizes
        .iter()
        .enumerate()
        .max_by_key(|&(i, &s)| (s, std::cmp::Reverse(i)))
    else {
        return Ok(None);
    };
    if size < 2 {
        return Ok(None);
    }
    let representative = zone.mesh.points[star];
    let image = zone
        .mesh
        .full
        .iter()
        .zip(&zone.mesh.mapping)
        .find(|(k, &s)| s == star && !same(**k, representative))
        .map(|(k, _)| *k)
        .ok_or_else(|| invalid("a star of the mesh has one distinct point"))?;
    let pair = bloch_spectral_on(
        ctx,
        reference,
        model,
        state,
        &[representative, image],
        krylov,
    )?;
    let curves = pair.broadened(axis, eta)?;
    let (first, second) = curves.split_at(axis.len());
    let norm: T = running_sum(first.iter().map(|v| v.mag()));
    let residual = if norm > T::ZERO {
        (running_sum(first.iter().zip(second).map(|(&a, &b)| (a - b).mag())) / norm).report()
    } else {
        0.
    };
    Ok(Some(Audit {
        representative,
        image,
        star_size: size,
        residual,
        symmetric: residual <= AUDIT_TOLERANCE,
    }))
}
