//! The mean of the Hartree map and its adjoint applied to many densities at once with the bits of
//! the one-density route ([`Electrostatics::hartree`] and [`Electrostatics::hartree_adjoint`]):
//! the densities are the innermost index, so every sum of one density runs over the same terms,
//! grouped and ordered as alone, while what depends on the geometry only (the plane-wave factors,
//! the harmonics and the interpolation places of a point's nearby images) is formed once for all.
use super::super::grid::{PeriodicGrid, Symmetric};
use super::{table, Electrostatics, ALPHA};
use crate::atom_centered::{
    angular::{count, harmonics},
    hartree::{place_in, Place},
};
use mandacaru_math::{smearing::Erfc, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::f64::consts::PI;

/// The densities of one pass over the points.
const TOGETHER: usize = 64;
/// The points of one vectorized group of the forward map.
const GROUP: usize = 8;
/// The points of one partial sum of the adjoint, that of the one-density route.
const CHUNK: usize = 1024;

/// The real-space and reciprocal sums of one block of points of the adjoint, the density as the
/// fastest index.
struct Part<R> {
    t: Vec<Vec<R>>,
    re: Vec<R>,
    im: Vec<R>,
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// `(hartree(x) + hartree_adjoint(x)) / 2` of every row `x` of `rho`, bit for bit; at the
    /// irreducible points of `sweep` (in their order) when it is given. `None` where the
    /// one-density route reads the cached tables of the images, whose sums it follows.
    pub(in super::super) fn mean_potential_exact(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> Result<Option<DMatrix<R>>> {
        self.maps_exact(grid, rho, sweep, true)
    }

    /// [`Self::hartree_irreducible`] of every row of `rho`, bit for bit.
    pub(in super::super) fn hartree_irreducible_exact(
        &self,
        grid: &PeriodicGrid<R>,
        sym: &Symmetric,
        rho: &DMatrix<R>,
    ) -> Result<Option<DMatrix<R>>> {
        self.maps_exact(grid, rho, Some(sym), false)
    }

    fn maps_exact(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        sweep: Option<&Symmetric>,
        mean: bool,
    ) -> Result<Option<DMatrix<R>>> {
        if self.images(grid).is_some() {
            return Ok(None);
        }
        let (np, n) = rho.shape();
        let points = sweep.map_or(n, |s| s.irr.len());
        let mut out = DMatrix::<R>::zeros(np, points);
        let half = R::constant(0.5);
        for first in (0..np).step_by(TOGETHER) {
            let nb = TOGETHER.min(np - first);
            let v = self.forward_exact(grid, rho, (first, nb), sweep);
            let u = mean.then(|| self.adjoint_exact(grid, rho, first, nb));
            // The long-range part is its own adjoint: once for the map and for the mean.
            let long = self.long_set(None).map(|set| {
                let rows = rho.rows(first, nb).into_owned();
                self.long_potential(grid, &set, (&rows, None)).0
            });
            for i in 0..points {
                let g = sweep.map_or(i, |s| s.irr[i] as usize);
                for b in 0..nb {
                    out[(first + b, i)] = match &u {
                        Some(u) => (v[i][b] + u[g][b]) * half,
                        None => v[i][b],
                    };
                    if let Some(long) = &long {
                        out[(first + b, i)] -= long[(b, g)];
                    }
                }
            }
        }
        Ok(Some(out))
    }

    /// `(cos, sin)` of `G . r` of every reciprocal vector at point `g`.
    fn waves_at(&self, g: usize) -> impl Iterator<Item = (R, R)> + '_ {
        let f = self.fractional[g];
        let tables: [Vec<(f64, f64)>; 3] = std::array::from_fn(|i| table(f[i], self.reach[i]));
        self.gvectors.iter().map(move |(m, _)| {
            let (c0, s0) = tables[0][(m[0] + self.reach[0]) as usize];
            let (c1, s1) = tables[1][(m[1] + self.reach[1]) as usize];
            let (c2, s2) = tables[2][(m[2] + self.reach[2]) as usize];
            let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
            let (c, s) = (c01 * c2 - s01 * s2, c01 * s2 + s01 * c2);
            (R::constant(c), R::constant(s))
        })
    }

    /// `out[i][b]` = [`Self::hartree`] of row `first + b` at point `i` (the `i`-th irreducible
    /// point of `sweep` when it is given).
    fn forward_exact(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        (first, nb): (usize, usize),
        sweep: Option<&Symmetric>,
    ) -> Vec<Vec<R>> {
        let lmax = self.lmax;
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let ng = self.gvectors.len();
        let l_of = super::batch::orders(nlm);
        let near: &[Vec<(u32, [f64; 3])>] = match sweep {
            Some(_) => &self.near_irr,
            None => self.near_all(grid),
        };
        let packed = self.pack(grid, rho, first, nb);
        // The reciprocal coefficients of the model, `[b * ng + ig]`, and the constants.
        let mut cr = vec![R::ZERO; nb * ng];
        let mut ci = vec![R::ZERO; nb * ng];
        let mut constant = vec![R::ZERO; nb];
        for (b, moments) in packed.moments.iter().enumerate() {
            for ig in 0..ng {
                let mut sum = (R::ZERO, R::ZERO);
                for a in 0..atoms {
                    let (pc, ps) = self.phase[ig * atoms + a];
                    let (mut re, mut im) = (R::ZERO, R::ZERO);
                    for lm in 0..nmodel {
                        let coefficient = self.model[ig * nmodel + lm] * moments[a][lm];
                        match l_of[lm] % 4 {
                            0 => re += coefficient,
                            1 => im -= coefficient,
                            2 => re -= coefficient,
                            _ => im += coefficient,
                        }
                    }
                    sum.0 += re * pc - im * ps;
                    sum.1 += re * ps + im * pc;
                }
                cr[b * ng + ig] = sum.0;
                ci[b * ng + ig] = sum.1;
            }
            constant[b] = self.zero_term(moments);
        }
        // The reciprocal sum of one density at one point is a chain of dependent additions, so
        // the vector lanes run over a group of points.
        let groups: Vec<Vec<Vec<R>>> = (0..near.len().div_ceil(GROUP))
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![R::ZERO; nlm],
                        vec![R::ZERO; nb],
                        vec![[R::ZERO; GROUP]; ng],
                        vec![[R::ZERO; GROUP]; ng],
                    )
                },
                |(y, value, cos, sin), group| {
                    let first_point = group * GROUP;
                    let width = GROUP.min(near.len() - first_point);
                    let mut totals = vec![vec![R::ZERO; nb]; width];
                    for (p, total) in totals.iter_mut().enumerate() {
                        let i = first_point + p;
                        let g = sweep.map_or(i, |s| s.irr[i] as usize);
                        for (ig, (c, s)) in self.waves_at(g).enumerate() {
                            cos[ig][p] = c;
                            sin[ig][p] = s;
                        }
                        for &(a, delta) in &near[i] {
                            let a = a as usize;
                            let rule = &grid.rules[a];
                            let nr = rule.radial.len();
                            let d =
                                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                                    .sqrt();
                            let u = if d > 0. {
                                delta.map(|v| R::constant(v / d))
                            } else {
                                [R::ZERO, R::ZERO, R::ONE]
                            };
                            harmonics(lmax, u, y);
                            let site = place_in(&packed.nodes[a], R::constant(d));
                            for lm in 0..nlm {
                                let l = l_of[lm];
                                let row = &packed.pot[a][lm * nr * nb..(lm + 1) * nr * nb];
                                let y = y[lm];
                                match site {
                                    Place::Inside(ratio) => {
                                        let power = ratio.powi(l);
                                        for (t, r) in total.iter_mut().zip(&row[..nb]) {
                                            *t += y * (*r * power);
                                        }
                                    }
                                    Place::Outside(ratio) => {
                                        let power = ratio.powi(l + 1);
                                        for (t, r) in total.iter_mut().zip(&row[(nr - 1) * nb..]) {
                                            *t += y * (*r * power);
                                        }
                                    }
                                    Place::Between(k0, c) => {
                                        value.iter_mut().for_each(|s| *s = R::ZERO);
                                        for (j, cj) in c.iter().enumerate() {
                                            let at = (k0 + j) * nb;
                                            for (s, r) in value.iter_mut().zip(&row[at..at + nb]) {
                                                *s += *cj * *r;
                                            }
                                        }
                                        for (t, s) in total.iter_mut().zip(value.iter()) {
                                            *t += y * *s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for b in 0..nb {
                        let mut recip = [R::ZERO; GROUP];
                        let (re, im) = (&cr[b * ng..(b + 1) * ng], &ci[b * ng..(b + 1) * ng]);
                        for (((a, bb), c), s) in re.iter().zip(im).zip(cos.iter()).zip(sin.iter()) {
                            for p in 0..GROUP {
                                recip[p] += *a * c[p] - *bb * s[p];
                            }
                        }
                        for (total, r) in totals.iter_mut().zip(recip) {
                            total[b] = total[b] + r - packed.means[b] + constant[b];
                        }
                    }
                    totals
                },
            )
            .collect();
        groups.into_iter().flatten().collect()
    }

    /// `out[g][b]` = [`Self::hartree_adjoint`] of row `first + b` at point `g`.
    fn adjoint_exact(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        first: usize,
        nb: usize,
    ) -> Vec<Vec<R>> {
        let lmax = self.lmax;
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let n = grid.len();
        let ng = self.gvectors.len();
        let l_of = super::batch::orders(nlm);
        let near = self.near_all(grid);
        // `[g * nb + b]`.
        let mut weighted = vec![R::ZERO; nb * n];
        for g in 0..n {
            let w = grid.weight[g];
            for b in 0..nb {
                weighted[g * nb + b] = w * rho[(first + b, g)];
            }
        }
        let ysum: Vec<R> = (0..nb)
            .map(|b| (0..n).map(|g| weighted[g * nb + b]).sum())
            .collect();
        let (nodes, ops, ylm) = self.adjoint_operators(grid);
        let empty = || Part {
            t: grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nlm * r.radial.len() * nb])
                .collect(),
            re: vec![R::ZERO; nb * ng],
            im: vec![R::ZERO; nb * ng],
        };
        let part = |block: usize| -> Part<R> {
            let mut out = empty();
            let mut yl = vec![R::ZERO; nlm];
            let mut scaled = vec![R::ZERO; nb];
            let mut cos = vec![R::ZERO; ng];
            let mut sin = vec![R::ZERO; ng];
            for g in block * CHUNK..((block + 1) * CHUNK).min(n) {
                let weight = &weighted[g * nb..(g + 1) * nb];
                for &(a, delta) in &near[g] {
                    let a = a as usize;
                    let rule = &grid.rules[a];
                    let nr = rule.radial.len();
                    let d =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let u = if d > 0. {
                        delta.map(|v| R::constant(v / d))
                    } else {
                        [R::ZERO, R::ZERO, R::ONE]
                    };
                    harmonics(lmax, u, &mut yl);
                    let t = &mut out.t[a];
                    let site = place_in(&nodes[a], R::constant(d));
                    for lm in 0..nlm {
                        let l = l_of[lm];
                        for (s, w) in scaled.iter_mut().zip(weight) {
                            *s = *w * yl[lm];
                        }
                        let mut add = |k: usize, factor: R| {
                            let at = (lm * nr + k) * nb;
                            for (x, s) in t[at..at + nb].iter_mut().zip(&scaled) {
                                *x += *s * factor;
                            }
                        };
                        match site {
                            Place::Inside(ratio) => add(0, ratio.powi(l)),
                            Place::Outside(ratio) => add(nr - 1, ratio.powi(l + 1)),
                            Place::Between(k0, c) => {
                                for (j, cj) in c.iter().enumerate() {
                                    add(k0 + j, *cj);
                                }
                            }
                        }
                    }
                }
                for (ig, (c, s)) in self.waves_at(g).enumerate() {
                    cos[ig] = c;
                    sin[ig] = s;
                }
                // One density at a time: the vector lanes run over the reciprocal vectors.
                for (b, w) in weight.iter().enumerate() {
                    for (re, c) in out.re[b * ng..(b + 1) * ng].iter_mut().zip(&cos) {
                        *re += *w * *c;
                    }
                    for (im, s) in out.im[b * ng..(b + 1) * ng].iter_mut().zip(&sin) {
                        *im -= *w * *s;
                    }
                }
            }
            out
        };
        // The partial sums are added in the order of the blocks, a few held at a time.
        let mut total = empty();
        let blocks: Vec<usize> = (0..n.div_ceil(CHUNK)).collect();
        for held in blocks.chunks(rayon::current_num_threads().max(1) * 2) {
            let parts: Vec<Part<R>> = held.par_iter().map(|&b| part(b)).collect();
            for p in &parts {
                for (a, b) in total.t.iter_mut().zip(&p.t) {
                    for (x, z) in a.iter_mut().zip(b) {
                        *x += *z;
                    }
                }
                for (x, z) in total.re.iter_mut().zip(&p.re) {
                    *x += *z;
                }
                for (x, z) in total.im.iter_mut().zip(&p.im) {
                    *x += *z;
                }
            }
        }
        // The moments' adjoint from the reciprocal sum, per density.
        let qbar: Vec<Vec<Vec<R>>> = (0..nb)
            .into_par_iter()
            .map(|b| {
                let mut q = vec![vec![R::ZERO; nmodel]; atoms];
                for ig in 0..ng {
                    for a in 0..atoms {
                        let (pc, ps) = self.phase[ig * atoms + a];
                        for lm in 0..nmodel {
                            let (re, im): (f64, f64) = match l_of[lm] % 4 {
                                0 => (1., 0.),
                                1 => (0., -1.),
                                2 => (-1., 0.),
                                _ => (0., 1.),
                            };
                            let (re, im) = (R::constant(re), R::constant(im));
                            let d0 = re * pc - im * ps;
                            let d1 = re * ps + im * pc;
                            q[a][lm] += self.model[ig * nmodel + lm]
                                * (total.re[b * ng + ig] * d0 + total.im[b * ng + ig] * d1);
                        }
                    }
                }
                if let Some(w) = self.omega {
                    let c = self.zero_coefficient(w) * ysum[b] * R::constant((4. * PI).sqrt());
                    for row in q.iter_mut() {
                        row[0] += c;
                    }
                }
                q
            })
            .collect();
        // Per atom: the cell mean, the transposed radial solves and the model subtraction.
        let cbar: Vec<Vec<R>> = (0..atoms)
            .map(|a| {
                let rule = &grid.rules[a];
                let nr = rule.radial.len();
                let t = &mut total.t[a];
                if !self.cell.is_isolated() {
                    for k in 0..nr {
                        for b in 0..nb {
                            t[k * nb + b] -= ysum[b]
                                * (R::constant((4. * PI).sqrt()) * rule.radial.weight[k]
                                    / R::constant(self.cell.volume));
                        }
                    }
                }
                let t = &total.t[a];
                let mut transposed = vec![R::ZERO; nlm * nr * nb];
                transposed
                    .par_chunks_mut(nr * nb)
                    .enumerate()
                    .for_each(|(lm, rows)| {
                        let solve: &DMatrix<R> = &ops[a][l_of[lm] as usize];
                        for k in 0..nr {
                            let sum = &mut rows[k * nb..(k + 1) * nb];
                            for j in 0..nr {
                                let s = solve[(j, k)];
                                let at = (lm * nr + j) * nb;
                                for (x, v) in sum.iter_mut().zip(&t[at..at + nb]) {
                                    *x += s * *v;
                                }
                            }
                        }
                    });
                for lm in 0..nmodel {
                    let l = l_of[lm] as usize;
                    let norm: R = (0..nr)
                        .map(|k| {
                            rule.radial.weight[k]
                                * rule.radial.r[k].powi(2 * l as i32)
                                * (R::constant(-ALPHA) * rule.radial.r[k].powi(2)).exp()
                        })
                        .sum();
                    let shape = |k: usize| -> R {
                        rule.radial.r[k].powi(l as i32)
                            * (R::constant(-ALPHA) * rule.radial.r[k].powi(2)).exp()
                            / norm
                    };
                    for b in 0..nb {
                        let s: R = (0..nr)
                            .map(|k| shape(k) * transposed[(lm * nr + k) * nb + b])
                            .sum();
                        for j in 0..nr {
                            let qw = rule.radial.weight[j] * rule.radial.r[j].powi(l as i32);
                            transposed[(lm * nr + j) * nb + b] += qw * (qbar[b][a][lm] - s);
                        }
                    }
                }
                transposed
            })
            .collect();
        let sphere = &grid.sphere;
        (0..n)
            .into_par_iter()
            .map(|g| {
                let a = grid.owner[g] as usize;
                let nr = grid.rules[a].radial.len();
                let k = grid.node[g] as usize;
                let d = grid.direction[g] as usize;
                let mut sum = vec![R::ZERO; nb];
                for lm in 0..nlm {
                    let at = (lm * nr + k) * nb;
                    let y = ylm[d * nlm + lm];
                    for (x, v) in sum.iter_mut().zip(&cbar[a][at..at + nb]) {
                        *x += y * *v;
                    }
                }
                let scale = grid.share_over_weight(g, sphere.weight[d]);
                sum.iter().map(|v| *v * scale).collect()
            })
            .collect()
    }
}

impl<R: crate::real::MolecularReal> super::super::solid::Solid<R> {
    /// [`Electrostatics::mean_potential_exact`] of the Coulomb kernel on the solid's grid.
    pub fn hartree_mean_rows(&self, rho: &DMatrix<R>) -> Result<Option<DMatrix<R>>> {
        self.es.mean_potential_exact(&self.grid, rho, None)
    }
}
