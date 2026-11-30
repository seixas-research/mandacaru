//! The irreducible zone of a k-mesh.
//!
//! The group is the set of rotation parts `W` of the operations a [`Detection`] keeps (the setup's
//! own detection, `space_group::detect`: the species, and the moments when it was given any) that
//! send the mesh onto itself. It is the mesh the setup lists for `symmetry=True`: time reversal
//! (`k -> -k`) is added unless the moments are axial vectors, where the anti-unitary operations
//! carry it. The one difference from the setup is the real-space grid, which is unknown before a
//! run, so no operation is dropped for not carrying it. A translation moves no k-point, so only
//! the distinct rotations reach the reduction. A mesh the lattice symmetry does not fit (a 2 x 1
//! mesh of a square lattice) keeps the subgroup that does, which is the group the supercell itself has.
use crate::{
    invalid,
    setup::symmetry::MeshIntegers,
    space_group::{Detection, MagnetismKind},
    spectrum,
    spectrum::Mesh,
};
use mandacaru_math::{Context, Result};
use std::collections::HashSet;

/// The relative `L1` difference between the spectral functions of two k-points of one star above
/// which the state is not symmetric under the point group.
pub const AUDIT_TOLERANCE: f64 = 1e-6;

/// A mesh and its reduction.
pub struct Zone {
    /// Operations of the space group, before any filter.
    pub space_group_operations: usize,
    /// Distinct rotations among them.
    pub distinct_rotations: usize,
    /// The rotations (row-major `W`, `k' = k W`) that preserve the mesh.
    pub rotations: Vec<[i32; 9]>,
    /// The full mesh, one point per star, the weight of each star and the star of every point.
    pub mesh: Mesh,
    /// What time reversal did in the reduction: [`TIME_REVERSAL_ADDED`] or
    /// [`TIME_REVERSAL_CARRIED`].
    pub time_reversal: &'static str,
}

/// `k` and `-k` were merged on top of the kept operations (no moments, or collinear moments).
pub const TIME_REVERSAL_ADDED: &str = "added (k and -k are one point)";
/// Time reversal was not added: the anti-unitary operations of axial moments carry it.
pub const TIME_REVERSAL_CARRIED: &str = "carried by the anti-unitary operations (not added)";

impl Zone {
    /// The index into `mesh.points` of the star that holds the fractional point `k`
    /// (a mesh point modulo a reciprocal-lattice vector).
    pub fn star_of(&self, k: [f64; 3]) -> Result<usize> {
        let same =
            |a: &[f64; 3]| (0..3).all(|i| ((a[i] - k[i]) - (a[i] - k[i]).round()).abs() < 1e-8);
        let full = self
            .mesh
            .full
            .iter()
            .position(same)
            .ok_or_else(|| invalid(format!("k = {k:?} is not a point of the mesh")))?;
        Ok(self.mesh.mapping[full])
    }
}

/// The reduction of the `size` mesh by the operations `detection` keeps that map it onto itself.
pub fn irreducible_zone(
    ctx: &Context,
    detection: &Detection,
    size: [usize; 3],
    gamma: bool,
) -> Result<Zone> {
    let ops = &detection.operations;
    let points = MeshIntegers::new(size, gamma)?;
    let mut seen = HashSet::new();
    let mut preserving = vec![];
    for (s, anti) in detection.kept() {
        if seen.insert((ops.op_factors[s].0, anti))
            && points.preserved_by_signed(&ops.rotations[s], anti)
        {
            let w = &ops.rotations[s];
            preserving.push((std::array::from_fn(|i| w[(i / 3, i % 3)]), anti));
        }
    }
    let rotations: Vec<[i32; 9]> = preserving.iter().map(|&(w, _)| w).collect();
    let (mesh, time_reversal) = match detection.magnetism {
        MagnetismKind::Axial => (
            spectrum::magnetic_mesh(ctx, size, gamma, &preserving)?,
            TIME_REVERSAL_CARRIED,
        ),
        _ => (
            spectrum::mesh(ctx, size, gamma, &rotations, true)?,
            TIME_REVERSAL_ADDED,
        ),
    };
    Ok(Zone {
        space_group_operations: ops.len(),
        distinct_rotations: ops.n_distinct_rotations,
        rotations,
        mesh,
        time_reversal,
    })
}
