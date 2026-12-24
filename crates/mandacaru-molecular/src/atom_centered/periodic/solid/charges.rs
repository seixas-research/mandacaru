//! Cell-partition (Becke) charges of a crystal: the electrons on the points each atom owns in
//! Becke's partition (J. Chem. Phys. 88, 2547 (1988)) with its atomic-size adjustment. Each
//! atom's size is the radius at which its free (spherical, local-density) atom's density has fallen
//! to `THRESHOLD`, generated here: a polar bond's boundary then moves toward the smaller atom
//! (the hydrogen of H-F) as the adjustment intends, which an equal-size partition cannot do.
use super::Solid;
use crate::real::MolecularReal;
use mandacaru_math::{Context, Result};
use mandacaru_models::atom::{self, AtomOptions};
use rayon::prelude::*;

/// The density (electrons per cubic Bohr) that bounds an atom's size.
const THRESHOLD: f64 = 0.03;
/// Nearest atom images that take part in a point's partition (the others' cell functions are
/// one at the point to within the step's own tail).
const NEAREST: usize = 10;

/// The size of the free atom of element `z`.
pub(super) fn size_radius(ctx: &Context, z: u8) -> Result<f64> {
    let options = AtomOptions {
        points: 4000,
        r_max: 30.,
        max_iterations: 200,
        tolerance: 1e-6,
        mixing: 0.3,
    };
    let atom = atom::solve(ctx, z, &options, None, None)?;
    let r = atom.r.as_slice();
    let rho = atom.density.as_slice();
    let mut radius = r[0];
    for (i, &d) in rho.iter().enumerate() {
        if d >= THRESHOLD {
            radius = r[i];
        }
    }
    Ok(radius.max(0.1))
}

fn becke_step(mu: f64) -> f64 {
    let f = |x: f64| 1.5 * x - 0.5 * x * x * x;
    0.5 * (1. - f(f(f(mu))))
}

impl<R: MolecularReal> Solid<R> {
    /// The size of each cell atom (see the module doc).
    pub(super) fn size_radii(&self) -> Result<&[f64]> {
        if let Some(v) = self.radii.get() {
            return Ok(v);
        }
        let mut done: Vec<(u8, f64)> = vec![];
        let mut out = vec![];
        for &z in &self.numbers {
            let r = match done.iter().find(|d| d.0 == z) {
                Some(d) => d.1,
                None => {
                    let r = size_radius(&self.ctx, z)?;
                    done.push((z, r));
                    r
                }
            };
            out.push(r);
        }
        let _ = self.radii.set(out);
        Ok(self.radii.get().map_or(&[][..], Vec::as_slice))
    }

    /// The charge of each atom: its nuclear charge minus `sum_g w_g rho_g P_A(r_g)`, with `P_A`
    /// the size-adjusted Becke cell function summed over the atom's lattice images.
    pub(super) fn becke_charges(&self, rho: &[R]) -> Result<Vec<f64>> {
        let radii = self.size_radii()?;
        let grid = &self.grid;
        let images = &grid.images;
        let na = self.charges.len();
        let sorted_by_atom = super::super::gradient::sorted_images_by_atom(grid);
        let sums = (0..grid.len())
            .into_par_iter()
            .fold(
                || (vec![0.; na], Vec::<(f64, usize)>::new()),
                |(mut acc, mut near), g| {
                    let density = (self.weight[g] * rho[g]).report();
                    if density == 0. {
                        return (acc, near);
                    }
                    let p = grid.points[g];
                    let owner = grid.owner[g] as usize;
                    let rr = (0..3)
                        .map(|k| (p[k] - grid.rules[owner].center[k]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let sorted = &sorted_by_atom[owner];
                    // If the `NEAREST`-th closest image to `p` has distance at most `r_cap`, then
                    // any image with `dist(center, img) > rr + r_cap` cannot be among the `NEAREST`
                    // closest to `p`. Use the distance to the `NEAREST`-th image from `center`
                    // plus `rr` as an exact upper bound on `r_cap`.
                    let keep = NEAREST.min(sorted.len());
                    let r_cap = sorted[keep - 1].0 + rr;
                    let cand_end = sorted.partition_point(|&(d, _)| d <= r_cap + rr + 1e-9);
                    near.clear();
                    for &(_, j) in &sorted[..cand_end] {
                        let c = images[j];
                        let d = (0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f64>().sqrt();
                        near.push((d, j));
                    }
                    let keep = NEAREST.min(near.len());
                    near.select_nth_unstable_by(keep - 1, |a, b| a.0.total_cmp(&b.0));
                    near.truncate(keep);
                    let mut cell = [1.; NEAREST];
                    for a in 0..keep {
                        for b in 0..keep {
                            if a == b {
                                continue;
                            }
                            let (ja, jb) = (near[a].1, near[b].1);
                            let d: f64 = (0..3)
                                .map(|k| (images[ja][k] - images[jb][k]).powi(2))
                                .sum::<f64>()
                                .sqrt();
                            let mu = (near[a].0 - near[b].0) / d;
                            let (ra, rb) = (
                                radii[grid.image_of[ja] as usize],
                                radii[grid.image_of[jb] as usize],
                            );
                            let u = (ra / rb - 1.) / (ra / rb + 1.);
                            let adjust = (u / (u * u - 1.)).clamp(-0.5, 0.5);
                            cell[a] *= becke_step(mu + adjust * (1. - mu * mu));
                        }
                    }
                    let total: f64 = cell[..keep].iter().sum();
                    if total > 0. {
                        for a in 0..keep {
                            acc[grid.image_of[near[a].1] as usize] += density * cell[a] / total;
                        }
                    }
                    (acc, near)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(
                || vec![0.; na],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        Ok(self.charges.iter().zip(sums).map(|(z, s)| z - s).collect())
    }
}
