//! The strain derivative of the images of the auxiliary functions of a density fit. Each image of
//! an auxiliary function moves with its atom, so the force `-w psi_P(g) grad chi_P` on it, times
//! the separation of the image from the owner of the point, is its share of `dE/d eps` (the rule
//! of the basis functions in the gradient sweep).
use super::grid::{PeriodicGrid, Symmetric};
use crate::real::MolecularReal;
use mandacaru_basis::{Orbital, Radial, RadialMemo};
use mandacaru_math::Result;
use rayon::prelude::*;

/// `sum_{P,images,g} -w psi_P(g) d_j chi_P^image(g) sep_l`, with `psi[P][g]` the potential of the
/// fit's residual weight of the function `P` (`orbitals[P]`).
pub(super) fn image_virial<R: MolecularReal>(
    grid: &PeriodicGrid,
    orbitals: &[Orbital],
    weight: &[R],
    psi: &[Vec<R>],
    sweep: Option<&Symmetric>,
) -> Result<[[R; 3]; 3]> {
    image_virial_phased(grid, orbitals, weight, (psi, None), sweep)
}

/// [`image_virial`] of the auxiliary functions with the Bloch phase `e^{i 2 pi f.n}` of the image
/// at lattice translation `n` (`phase = Some((psi_imaginary, f))`, the weight `psi` complex): the
/// force on an image is `-Re[conj(psi_P(g)) e^{i phi} grad chi_P]`.
pub(super) fn image_virial_phased<R: MolecularReal>(
    grid: &PeriodicGrid,
    orbitals: &[Orbital],
    weight: &[R],
    (psi, phase): (&[Vec<R>], Option<(&[Vec<R>], [f64; 3])>),
    sweep: Option<&Symmetric>,
) -> Result<[[R; 3]; 3]> {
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
    // The points of the sweep stand for their orbits (the caller's group average completes the
    // sum); without a sweep every point counts once.
    let n = sweep.map_or(grid.len(), |s| s.irr.len());
    let chunk = 256;
    let parts: Vec<[[R; 3]; 3]> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|block| {
            let mut vir = [[R::ZERO; 3]; 3];
            let mut memo = RadialMemo::<R>::default();
            for pos in block * chunk..(block * chunk + chunk).min(n) {
                let g = sweep.map_or(pos, |s| s.irr[pos] as usize);
                let orbit = sweep.map_or(R::ONE, |s| R::constant(s.mult[pos]));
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
                        for &o in orbs {
                            let orbital = &orbitals[o];
                            let d: f64 = (0..3).map(|k| (q[k] - orbital.center[k]).powi(2)).sum();
                            if d > radius[o] * radius[o] {
                                continue;
                            }
                            let gr = orbital.gradient_with_in(q.map(R::constant), &mut memo);
                            let scale = match phase {
                                None => orbit * weight[g] * psi[o][g],
                                Some((im, fraction)) => {
                                    let angle = 2.
                                        * std::f64::consts::PI
                                        * (0..3).map(|k| fraction[k] * t.n[k] as f64).sum::<f64>();
                                    orbit
                                        * weight[g]
                                        * (psi[o][g] * R::constant(angle.cos())
                                            + im[o][g] * R::constant(angle.sin()))
                                }
                            };
                            for j in 0..3 {
                                let term = -(scale * gr[j]);
                                for l in 0..3 {
                                    let sep = grid.rules[at].center[l] + t.vector[l]
                                        - grid.rules[owner].center[l];
                                    vir[j][l] += term * R::constant(sep);
                                }
                            }
                        }
                    }
                }
            }
            vir
        })
        .collect();
    let mut total = [[R::ZERO; 3]; 3];
    for part in parts {
        for j in 0..3 {
            for l in 0..3 {
                total[j][l] += part[j][l];
            }
        }
    }
    Ok(total)
}
