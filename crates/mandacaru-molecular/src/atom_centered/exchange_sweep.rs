//! The points an exact-exchange gradient sweeps: the whole grid, or one point of each orbit of the
//! point group (the wedge) with the orbit weights.
//!
//! The exchange energy is the sum over the occupied pairs of Hartree energies of pair densities.
//! When the density matrix of the state is invariant under the group, the sum over the pairs of
//! each point's integrand (the energy density, the orbital-motion field, the per-atom grid
//! terms and the partition-weight derivative terms) is a covariant function of the point, so the
//! integrals over the whole grid are the integrals over the wedge with the orbit weights followed
//! by the average of the per-atom vectors over the group ([`Engine::average_over_group`]).
//!
//! The pair densities themselves are not invariant, so the multipole moments that build each pair
//! potential still sum over the whole grid; only the evaluation of the potential, of its adjoint's
//! values and of the per-atom fields, and the contractions, run on the wedge.
use super::engine::Engine;
use super::groups::Wedge;
use super::hartree;
use super::partition::{pair_distances, weight_derivatives};
use super::screened::Screened;
use mandacaru_math::Result;
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;

/// The sweep of an exchange gradient: `points[q]` is the grid index of sweep point `q`, `weight[q]`
/// its integration weight (the orbit weight on a wedge), and the orbitals with their gradients
/// there.
pub(super) struct Sweep<'a, R: GridReal> {
    pub wedge: Option<&'a Wedge<R>>,
    pub points: Vec<usize>,
    pub weight: Vec<R>,
    pub phi: &'a DMatrix<R>,
    pub dphi: &'a [DMatrix<R>; 3],
}

impl<'a, R: GridReal> Sweep<'a, R> {
    /// The sweep of the wedge when given, of the whole grid otherwise.
    pub fn new(engine: &'a Engine<R>, wedge: Option<&'a Wedge<R>>) -> Self {
        match wedge {
            Some(w) => Self {
                wedge,
                points: w.rep.clone(),
                weight: w.orbit_weight.clone(),
                phi: &w.phi,
                dphi: &w.dphi,
            },
            None => Self {
                wedge,
                points: (0..engine.grid.len()).collect(),
                weight: engine.grid.weight.clone(),
                phi: &engine.phi,
                dphi: &engine.dphi,
            },
        }
    }

    /// The mean of the multipole potential of `rho` (whole grid) and its adjoint at the sweep
    /// points, and the per-atom fields `fields[atom][q]` there.
    #[allow(clippy::type_complexity)]
    pub fn mean_and_fields(
        &self,
        engine: &Engine<R>,
        rho: &[R],
        kernel: Option<&Screened<R>>,
    ) -> Result<(Vec<R>, Vec<Vec<[R; 3]>>)> {
        match self.wedge {
            None => {
                let (_, mean) = engine.hartree_symmetric_with(rho, kernel)?;
                let fields = hartree::atom_gradients_with(&engine.grid, engine.lmax, rho, kernel)?;
                Ok((mean, fields))
            }
            Some(_) => {
                let v = hartree::potentials_subset_with(
                    &engine.grid,
                    engine.lmax,
                    rho,
                    1,
                    &self.points,
                    kernel,
                )?;
                let u = hartree::adjoint_potential_with(&engine.grid, engine.lmax, rho, kernel)?;
                let half = R::constant(0.5);
                let mean = self
                    .points
                    .iter()
                    .zip(&v)
                    .map(|(&p, v)| half * (*v + u[p]))
                    .collect();
                let fields = hartree::atom_gradients_at(
                    &engine.grid,
                    engine.lmax,
                    rho,
                    Some(&self.points),
                    kernel,
                )?;
                Ok((mean, fields))
            }
        }
    }

    /// For each sweep point: the atom whose grid it belongs to, the weight divided by the cell
    /// sum (the factor of the partition-weight derivative), and the derivative of the cell weight
    /// with respect to every center.
    #[allow(clippy::type_complexity)]
    pub fn partition(&self, engine: &Engine<R>) -> (Vec<usize>, Vec<R>, Vec<Vec<[f64; 3]>>) {
        let n = engine.grid.len();
        let distances = pair_distances(&engine.grid.centers);
        let mut owner = vec![0usize; n];
        for (index, atom) in engine.grid.atoms.iter().enumerate() {
            for slot in owner
                .iter_mut()
                .skip(atom.first)
                .take(atom.radial.len() * atom.angular)
            {
                *slot = index;
            }
        }
        let own: Vec<usize> = self.points.iter().map(|&p| owner[p]).collect();
        let w0 = self
            .points
            .iter()
            .zip(self.weight.iter())
            .map(|(&p, &w)| {
                if engine.grid.cell[p] > R::ZERO {
                    w / engine.grid.cell[p]
                } else {
                    R::ZERO
                }
            })
            .collect();
        let slopes = self
            .points
            .iter()
            .zip(own.iter())
            .map(|(&p, &o)| {
                if engine.grid.cell[p] > R::ZERO {
                    weight_derivatives(
                        &engine.grid.centers,
                        &distances,
                        engine.grid.points[p],
                        o,
                        Some(o),
                    )
                } else {
                    vec![]
                }
            })
            .collect();
        (own, w0, slopes)
    }

    /// The per-atom vectors `f` (`3 * atoms`) summed over the sweep, completed to the whole
    /// grid's by the average over the group.
    pub fn complete(&self, engine: &Engine<R>, f: &mut [R]) {
        if let Some(w) = self.wedge {
            engine.average_over_group(w, f);
        }
    }
}
