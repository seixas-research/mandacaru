//! The motion of the potentials of a density fit whose images are summed on the grid: one walk
//! over the images gives the forces and the strain derivative together.
use super::grid::PeriodicGrid;
use crate::real::MolecularReal;
use mandacaru_basis::{Orbital, Radial, RadialMemo};
use nalgebra::DMatrix;
use rayon::prelude::*;

/// The forces and the strain derivative of `sum_{g,P} w_g Re[u_P(g) conj(Phi_P(g))]` at fixed `u`
/// (`u` is `naux x points`, `orbitals[P]` the short-ranged potentials, `Phi_P` their sum over the
/// images, with `e^{iq.T}` off the zone centre where `wave` holds the imaginary part of `u` and
/// `q`) in one walk over the images: a point moves with its owner and an image with its atom.
/// `points` are the points that stand for the sum with their orbit sizes.
pub(super) fn image_motion<R: MolecularReal>(
    grid: &PeriodicGrid<R>,
    orbitals: &[Orbital],
    weight: &[R],
    (u, wave): (&DMatrix<R>, Option<(&DMatrix<R>, [f64; 3])>),
    points: &[(usize, R)],
) -> (Vec<[R; 3]>, [[R; 3]; 3]) {
    let atoms = grid.rules.len();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orbital) in orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let radius: Vec<f64> = orbitals
        .iter()
        .map(|o| match &o.radial {
            Radial::Tabulated(t) => t.knots.as_slice().last().copied().unwrap_or(0.),
            _ => f64::INFINITY,
        })
        .collect();
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
        .collect();
    let parts: Vec<(Vec<[R; 3]>, [[R; 3]; 3])> = points
        .par_chunks(256)
        .map(|chunk| {
            let mut forces = vec![[R::ZERO; 3]; atoms];
            let mut virial = [[R::ZERO; 3]; 3];
            let mut memo = RadialMemo::<R>::default();
            for &(g, orbit) in chunk {
                let owner = grid.owner[g] as usize;
                let p = grid.points[g];
                for (at, orbs) in by_atom.iter().enumerate() {
                    let c = &grid.rules[at].center;
                    let delta: [f64; 3] =
                        std::array::from_fn(|k| grid.rules[owner].center[k] - c[k]);
                    for t in grid
                        .cell
                        .translations_around(delta, grid.rules[owner].reach + largest[at])
                    {
                        let q: [f64; 3] = std::array::from_fn(|k| p[k] - t.vector[k]);
                        let mut sum = [R::ZERO; 3];
                        let turn = wave.map(|(_, q)| {
                            let angle = 2.
                                * std::f64::consts::PI
                                * (0..3).map(|k| q[k] * t.n[k] as f64).sum::<f64>();
                            (R::constant(angle.cos()), R::constant(angle.sin()))
                        });
                        for &o in orbs {
                            let orbital = &orbitals[o];
                            let d: f64 = (0..3).map(|k| (q[k] - orbital.center[k]).powi(2)).sum();
                            if d > radius[o] * radius[o] {
                                continue;
                            }
                            let gr = orbital.gradient_from_in(q, &mut memo);
                            let held = match (wave, turn) {
                                (Some((ui, _)), Some((cos, sin))) => {
                                    u[(o, g)] * cos + ui[(o, g)] * sin
                                }
                                _ => u[(o, g)],
                            };
                            for k in 0..3 {
                                sum[k] += held * gr[k];
                            }
                        }
                        let w = orbit * weight[g];
                        for j in 0..3 {
                            let term = w * sum[j];
                            forces[owner][j] += term;
                            forces[at][j] -= term;
                            for l in 0..3 {
                                let sep = grid.rules[at].center[l] + t.vector[l]
                                    - grid.rules[owner].center[l];
                                virial[j][l] -= term * R::constant(sep);
                            }
                        }
                    }
                }
            }
            (forces, virial)
        })
        .collect();
    let mut forces = vec![[R::ZERO; 3]; atoms];
    let mut virial = [[R::ZERO; 3]; 3];
    for (f, v) in parts {
        for (to, from) in forces.iter_mut().zip(f) {
            for k in 0..3 {
                to[k] += from[k];
            }
        }
        for j in 0..3 {
            for l in 0..3 {
                virial[j][l] += v[j][l];
            }
        }
    }
    (forces, virial)
}
