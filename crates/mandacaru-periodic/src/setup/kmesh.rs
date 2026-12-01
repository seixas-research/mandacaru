//! What the setup did with the k mesh it was asked to reduce, as counts: the run log reads the
//! outcome from these numbers and never infers it from the request (`symmetry=True` can keep no
//! operation, and a hybrid on explicit points reduces nothing).
use super::PeriodicSetup;
use crate::spectrum;
use mandacaru_math::{Context, Result};

/// The k points a setup lists against the mesh it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KMeshReport {
    /// The k points the setup lists (what the SCF visits).
    pub listed: usize,
    /// The Monkhorst-Pack mesh the setup reduced, `None` when the request gave explicit points.
    pub mesh: Option<[usize; 3]>,
    /// The points time reversal alone leaves of that mesh (`None` without a mesh).
    pub time_reversal_listed: Option<usize>,
    /// The space-group operations the setup kept (they also symmetrize the density), if any.
    pub kept_operations: Option<usize>,
    /// Whether the setup lets time reversal halve this mesh (`SetupInput::
    /// halves_mesh_by_time_reversal` of its request): false for a magnetic crystal and a spinor
    /// crystal with two spin channels, whose mesh is whole or reduced by the kept operations
    /// alone. The setup's rule, not the run's physical time reversal.
    pub time_reversal: bool,
    /// Why a collinear magnet that has operations exchanging the two spin channels keeps only the
    /// ones that preserve each moment (`PeriodicSetup::spin_flip_declined`), `None` when it keeps
    /// the exchanging ones or has none. How many it keeps is the crystal's
    /// (`Crystal::flipped_operations`), never recorded twice.
    pub spin_flip_declined: Option<&'static str>,
}

impl PeriodicSetup {
    /// The counts of this setup's k mesh, or `None` when the setup holds no record of its request
    /// (a crystal rebuilt from a snapshot): the mesh it came from is then unknown.
    pub fn kmesh_report(&self, ctx: &Context) -> Result<Option<KMeshReport>> {
        let Some(recipe) = &self.recipe else {
            return Ok(None);
        };
        let time_reversal_listed = match recipe.mesh {
            Some((size, gamma)) => Some(spectrum::mesh(ctx, size, gamma, &[], true)?.points.len()),
            None => None,
        };
        Ok(Some(KMeshReport {
            listed: self.kpoints_frac.len(),
            mesh: recipe.mesh.map(|(size, _)| size),
            time_reversal_listed,
            kept_operations: self.symmetry.as_ref().map(|symmetry| symmetry.len()),
            time_reversal: recipe.halves_mesh_by_time_reversal(),
            spin_flip_declined: self.spin_flip_declined,
        }))
    }
}
