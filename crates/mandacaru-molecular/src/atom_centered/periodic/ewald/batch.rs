//! The Hartree map of the crystal applied to many densities at once. A density fit of the exact
//! exchange needs the potential (and the adjoint potential) of every auxiliary function at one
//! geometry; the map of one density repeats, per density, everything that depends on the geometry
//! only (the harmonics and the radial interpolation weights of every point and nearby atom, the
//! plane-wave factors of every point and reciprocal vector, the radial Poisson operators). Here
//! those are formed once per batch of densities, the densities are the contiguous index of every
//! inner loop, and the reciprocal sums are matrix products. A density's result is that of
//! [`Electrostatics::hartree`] and [`Electrostatics::hartree_adjoint`] up to rounding.
use super::super::grid::PeriodicGrid;
use super::super::grid::Symmetric;
use super::{table, Electrostatics};
use crate::atom_centered::{
    angular::{count, harmonics},
    hartree::{place, radial_poisson, Place},
};
use mandacaru_math::{gemm::real_product, smearing::Erfc, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::f64::consts::PI;

/// The fewest and the most densities handled at once, and the bytes of one `densities x points`
/// plane a batch may take: the geometry-only work of the map (harmonics, radial interpolation
/// weights, plane-wave factors) is repeated once per batch, so the batch is as large as the grid
/// allows.
const BATCH_MIN: usize = 16;
const BATCH_MAX: usize = 128;
const BATCH_PLANE: usize = 1 << 25;
/// The points of a block of the reciprocal products.
pub(super) const BLOCK: usize = 1024;
/// The harmonics of one task of the adjoint's real-space sums.
pub(super) const SPLIT: usize = 25;

pub(super) fn axpy<R: GridReal>(acc: &mut [R], w: R, row: &[R]) {
    for (a, r) in acc.iter_mut().zip(row) {
        *a += w * *r;
    }
}

/// The scalar product with eight independent partial sums: one running sum is a chain of
/// dependent additions that a strict floating-point order forbids the compiler to vectorize.
pub(super) fn dot<R: GridReal>(a: &[R], b: &[R]) -> R {
    let mut acc = [R::ZERO; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut tail = R::ZERO;
    for (x, y) in ra.iter().zip(rb) {
        tail += *x * *y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + tail
}

/// The radial data of a batch of densities: the potentials of every atom with the density as the
/// fastest index (`pot[a][(lm * nr + k) * nb + b]`), the radial nodes, the model moments
/// `moments[b][a][lm]` and the cell means.
pub(super) struct Packed<R> {
    pub(super) pot: Vec<Vec<R>>,
    pub(super) nodes: Vec<Vec<R>>,
    pub(super) moments: Vec<Vec<Vec<R>>>,
    pub(super) means: Vec<R>,
}

/// `l` of every real harmonic `lm`.
pub(super) fn orders(nlm: usize) -> Vec<i32> {
    (0..nlm)
        .map(|lm| (lm as f64).sqrt().floor() as i32)
        .collect()
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// The densities handled at once on a grid of `n` points.
    pub(super) fn batch_of(&self, n: usize, np: usize) -> usize {
        let cap = (BATCH_PLANE / (n.max(1) * std::mem::size_of::<R>())).clamp(BATCH_MIN, BATCH_MAX);
        // The batches are as equal as the cap allows.
        np.div_ceil(np.div_ceil(cap).max(1)).max(1)
    }

    /// `(cos, sin)` of `G . r` of every reciprocal vector (rows) at the points `first..first +
    /// width` (columns).
    fn phases(&self, first: usize, width: usize) -> (DMatrix<R>, DMatrix<R>) {
        self.phases_of(|i| i, first, width)
    }

    /// [`Self::phases`] at the grid points `point_of(first..first + width)`.
    fn phases_of(
        &self,
        point_of: impl Fn(usize) -> usize + Sync,
        first: usize,
        width: usize,
    ) -> (DMatrix<R>, DMatrix<R>) {
        let ng = self.gvectors.len();
        let mut c = DMatrix::<R>::zeros(ng, width);
        let mut s = DMatrix::<R>::zeros(ng, width);
        c.as_mut_slice()
            .par_chunks_mut(ng)
            .zip(s.as_mut_slice().par_chunks_mut(ng))
            .enumerate()
            .for_each(|(i, (cc, ss))| {
                let f = self.fractional[point_of(first + i)];
                let tables: [Vec<(f64, f64)>; 3] =
                    std::array::from_fn(|k| table(f[k], self.reach[k]));
                for (ig, (m, _)) in self.gvectors.iter().enumerate() {
                    let (c0, s0) = tables[0][(m[0] + self.reach[0]) as usize];
                    let (c1, s1) = tables[1][(m[1] + self.reach[1]) as usize];
                    let (c2, s2) = tables[2][(m[2] + self.reach[2]) as usize];
                    let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
                    cc[ig] = R::constant(c01 * c2 - s01 * s2);
                    ss[ig] = R::constant(c01 * s2 + s01 * c2);
                }
            });
        (c, s)
    }

    /// The Hartree potentials of the rows of `rho` (`densities x points`), each of zero cell
    /// average: row `p` of the result is [`Self::hartree`] of row `p`.
    pub fn hartree_many(&self, grid: &PeriodicGrid, rho: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.hartree_many_at(grid, rho, None)
    }

    /// [`Self::hartree_many`] at the irreducible points of `sweep` only when it is given (the
    /// other columns stay zero): no density needs to be invariant, the map is evaluated at those
    /// points.
    pub fn hartree_many_at(
        &self,
        grid: &PeriodicGrid,
        rho: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> Result<DMatrix<R>> {
        let (np, n) = rho.shape();
        let near: &[Vec<(u32, [f64; 3])>] = match sweep {
            Some(_) => &self.near_irr,
            None => self.near_all(grid),
        };
        let points = near.len();
        let point_of = |i: usize| sweep.map_or(i, |s| s.irr[i] as usize);
        let (lmax, ng) = (self.lmax, self.gvectors.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let l_of = orders(nlm);
        let mut out = DMatrix::<R>::zeros(np, n);
        let batch = self.batch_of(n, np);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let solved: Vec<_> = (0..nb)
                .into_par_iter()
                .map(|b| {
                    let row: Vec<R> = rho.row(p0 + b).iter().copied().collect();
                    self.atom_potentials(grid, &row)
                })
                .collect();
            let nodes = &solved[0].1;
            // The radial potentials with the density as the fastest index.
            let mut pot: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nlm * r.radial.len() * nb])
                .collect();
            for (b, (potential, _, _, _)) in solved.iter().enumerate() {
                for (a, row) in potential.iter().enumerate() {
                    for (k, v) in row.iter().enumerate() {
                        pot[a][k * nb + b] = *v;
                    }
                }
            }
            // The reciprocal coefficients of the model and the constants of every density.
            let mut cr = DMatrix::<R>::zeros(nb, ng);
            let mut ci = DMatrix::<R>::zeros(nb, ng);
            let mut shift = vec![R::ZERO; nb];
            for (b, (_, _, moments, mean)) in solved.iter().enumerate() {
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
                    cr[(b, ig)] = sum.0;
                    ci[(b, ig)] = sum.1;
                }
                shift[b] = self.zero_term(moments) - *mean;
            }
            for first in (0..points).step_by(BLOCK) {
                let width = BLOCK.min(points - first);
                let (ec, es) = self.phases_of(point_of, first, width);
                let recip = real_product(&cr, &ec) - real_product(&ci, &es);
                let values: Vec<Vec<R>> = (0..width)
                    .into_par_iter()
                    .map_init(
                        || vec![R::ZERO; nlm],
                        |y, i| {
                            let mut acc = vec![R::ZERO; nb];
                            for &(a, delta) in &near[first + i] {
                                let a = a as usize;
                                let rule = &grid.rules[a];
                                let nr = rule.radial.len();
                                let d = (delta[0] * delta[0]
                                    + delta[1] * delta[1]
                                    + delta[2] * delta[2])
                                    .sqrt();
                                let u = if d > 0. {
                                    delta.map(|v| R::constant(v / d))
                                } else {
                                    [R::ZERO, R::ZERO, R::ONE]
                                };
                                harmonics(lmax, u, y);
                                let rows = &pot[a];
                                match place(&nodes[a], &rule.radial.r, d) {
                                    Place::Inside(ratio) => {
                                        for lm in 0..nlm {
                                            let base = lm * nr * nb;
                                            axpy(
                                                &mut acc,
                                                y[lm] * ratio.powi(l_of[lm]),
                                                &rows[base..base + nb],
                                            );
                                        }
                                    }
                                    Place::Outside(ratio) => {
                                        for lm in 0..nlm {
                                            let base = (lm * nr + nr - 1) * nb;
                                            axpy(
                                                &mut acc,
                                                y[lm] * ratio.powi(l_of[lm] + 1),
                                                &rows[base..base + nb],
                                            );
                                        }
                                    }
                                    Place::Between(k0, c) => {
                                        for lm in 0..nlm {
                                            let base = (lm * nr + k0) * nb;
                                            for (j, cj) in c.iter().enumerate() {
                                                let at = base + j * nb;
                                                axpy(&mut acc, y[lm] * *cj, &rows[at..at + nb]);
                                            }
                                        }
                                    }
                                }
                            }
                            acc
                        },
                    )
                    .collect();
                for (i, acc) in values.iter().enumerate() {
                    for b in 0..nb {
                        out[(p0 + b, point_of(first + i))] = acc[b] + recip[(b, i)] + shift[b];
                    }
                }
            }
        }
        Ok(out)
    }

    /// What every adjoint map needs of the geometry: the radial nodes of each atom, its transposed
    /// radial Poisson operators (`ops[a][l][(j, k)]` is the response at node `j` to a unit at node
    /// `k`) and the real harmonics of the angular rule.
    #[allow(clippy::type_complexity)]
    pub(super) fn adjoint_operators(
        &self,
        grid: &PeriodicGrid,
    ) -> (Vec<Vec<R>>, Vec<Vec<DMatrix<R>>>, Vec<R>) {
        let lmax = self.lmax;
        let nlm = count(lmax);
        let atoms = grid.rules.len();
        let nodes: Vec<Vec<R>> = grid
            .rules
            .iter()
            .map(|r| r.radial.r.iter().map(|&v| R::constant(v)).collect())
            .collect();
        let ops: Vec<Vec<DMatrix<R>>> = (0..atoms)
            .map(|a| {
                let rule = &grid.rules[a];
                let nr = rule.radial.len();
                (0..=lmax)
                    .map(|l| {
                        let columns: Vec<Vec<R>> = (0..nr)
                            .into_par_iter()
                            .map(|k| {
                                let mut unit = vec![R::ZERO; nr];
                                let mut solved = vec![R::ZERO; nr];
                                unit[k] = R::ONE;
                                radial_poisson(&rule.radial, &nodes[a], l, &unit, &mut solved);
                                if let Some(kernel) = &self.screen {
                                    for (j, s) in solved.iter_mut().enumerate() {
                                        *s -= kernel.matrices[a][l][j * nr + k];
                                    }
                                }
                                solved
                            })
                            .collect();
                        DMatrix::from_fn(nr, nr, |j, k| columns[k][j])
                    })
                    .collect()
            })
            .collect();
        let sphere = &grid.sphere;
        let na = sphere.weight.len();
        let mut ylm = vec![R::ZERO; na * nlm];
        for a in 0..na {
            harmonics(
                lmax,
                sphere.direction[a].map(R::constant),
                &mut ylm[a * nlm..(a + 1) * nlm],
            );
        }
        (nodes, ops, ylm)
    }

    /// The adjoint Hartree potentials of the rows of `rho`: row `p` of the result is
    /// [`Self::hartree_adjoint`] of row `p`.
    pub fn adjoint_many(&self, grid: &PeriodicGrid, rho: &DMatrix<R>) -> Result<DMatrix<R>> {
        let (np, n) = rho.shape();
        let near = self.near_all(grid);
        let (lmax, ng) = (self.lmax, self.gvectors.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let l_of = orders(nlm);
        let (nodes, ops, ylm) = self.adjoint_operators(grid);
        let mut out = DMatrix::<R>::zeros(np, n);
        let batch = self.batch_of(n, np);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let weights =
                DMatrix::<R>::from_fn(nb, n, |b, g| R::constant(grid.weight[g]) * rho[(p0 + b, g)]);
            let ysum: Vec<R> = (0..nb)
                .map(|b| (0..n).map(|g| weights[(b, g)]).sum())
                .collect();
            // The real-space sums `t[a][(lm * nr + k) * nb + b]`: one task per atom and block of
            // harmonics, over the points in order.
            let mut tasks = vec![];
            for a in 0..atoms {
                for lo in (0..nlm).step_by(SPLIT) {
                    tasks.push((a, lo, (lo + SPLIT).min(nlm)));
                }
            }
            let pieces: Vec<Vec<R>> = tasks
                .par_iter()
                .map(|&(a, lo, hi)| {
                    let rule = &grid.rules[a];
                    let nr = rule.radial.len();
                    let mut t = vec![R::ZERO; (hi - lo) * nr * nb];
                    let mut y = vec![R::ZERO; nlm];
                    for g in 0..n {
                        let wt = weights.column(g);
                        let wt = wt.as_slice();
                        for &(atom, delta) in &near[g] {
                            if atom as usize != a {
                                continue;
                            }
                            let d =
                                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                                    .sqrt();
                            let u = if d > 0. {
                                delta.map(|v| R::constant(v / d))
                            } else {
                                [R::ZERO, R::ZERO, R::ONE]
                            };
                            harmonics(lmax, u, &mut y);
                            match place(&nodes[a], &rule.radial.r, d) {
                                Place::Inside(ratio) => {
                                    for lm in lo..hi {
                                        let base = (lm - lo) * nr * nb;
                                        axpy(
                                            &mut t[base..base + nb],
                                            y[lm] * ratio.powi(l_of[lm]),
                                            wt,
                                        );
                                    }
                                }
                                Place::Outside(ratio) => {
                                    for lm in lo..hi {
                                        let base = ((lm - lo) * nr + nr - 1) * nb;
                                        axpy(
                                            &mut t[base..base + nb],
                                            y[lm] * ratio.powi(l_of[lm] + 1),
                                            wt,
                                        );
                                    }
                                }
                                Place::Between(k0, c) => {
                                    for lm in lo..hi {
                                        let base = ((lm - lo) * nr + k0) * nb;
                                        for (j, cj) in c.iter().enumerate() {
                                            let at = base + j * nb;
                                            axpy(&mut t[at..at + nb], y[lm] * *cj, wt);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    t
                })
                .collect();
            let mut t: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nlm * r.radial.len() * nb])
                .collect();
            for (&(a, lo, _), piece) in tasks.iter().zip(&pieces) {
                let nr = grid.rules[a].radial.len();
                t[a][lo * nr * nb..lo * nr * nb + piece.len()].copy_from_slice(piece);
            }
            // The transposed reciprocal sums.
            let mut rc = DMatrix::<R>::zeros(nb, ng);
            let mut ri = DMatrix::<R>::zeros(nb, ng);
            for first in (0..n).step_by(BLOCK) {
                let width = BLOCK.min(n - first);
                let (ec, es) = self.phases(first, width);
                let w = weights.columns(first, width).into_owned();
                rc += real_product(&w, &ec.transpose());
                ri -= real_product(&w, &es.transpose());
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
                                    * (rc[(b, ig)] * d0 + ri[(b, ig)] * d1);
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
            let values = self.adjoint_finish(grid, (&ops, &ylm), t, &qbar, Some(&ysum), nb);
            for (g, v) in values.iter().enumerate() {
                for b in 0..nb {
                    out[(p0 + b, g)] = v[b];
                }
            }
        }
        Ok(out)
    }

    /// The last steps of an adjoint map of `nb` real rows: the cell mean (when `ysum`, the sum of
    /// each row's weighted density, is given), the transposed radial solves and the model
    /// subtraction of every atom from the real-space sums `t[a][(lm * nr + k) * nb + b]` and the
    /// adjoint moments `qbar[b][a][lm]` of the reciprocal sum, then the value at every point
    /// (`values[g][b]`).
    #[allow(clippy::type_complexity)]
    pub(super) fn adjoint_finish(
        &self,
        grid: &PeriodicGrid,
        (ops, ylm): (&[Vec<DMatrix<R>>], &[R]),
        mut t: Vec<Vec<R>>,
        qbar: &[Vec<Vec<R>>],
        ysum: Option<&[R]>,
        nb: usize,
    ) -> Vec<Vec<R>> {
        let n = grid.len();
        let atoms = grid.rules.len();
        let (nlm, nmodel) = (count(self.lmax), count(self.lmodel));
        let l_of = orders(nlm);
        let sphere = &grid.sphere;
        // Per atom: the cell mean, the transposed radial solves and the model subtraction.
        let cbar: Vec<Vec<R>> = (0..atoms)
            .map(|a| {
                let rule = &grid.rules[a];
                let nr = rule.radial.len();
                if let (None, Some(ysum)) = (self.omega, ysum) {
                    for k in 0..nr {
                        for b in 0..nb {
                            t[a][k * nb + b] -= ysum[b]
                                * R::constant(
                                    (4. * PI).sqrt() * rule.radial.weight[k] / self.cell.volume,
                                );
                        }
                    }
                }
                let mut transposed = vec![R::ZERO; nlm * nr * nb];
                for lm in 0..nlm {
                    let slice = &t[a][lm * nr * nb..(lm + 1) * nr * nb];
                    let block = DMatrix::<R>::from_column_slice(nb, nr, slice);
                    let product = real_product(&block, &ops[a][l_of[lm] as usize]);
                    transposed[lm * nr * nb..(lm + 1) * nr * nb]
                        .copy_from_slice(product.as_slice());
                }
                for lm in 0..nmodel {
                    let l = l_of[lm] as usize;
                    let norm: f64 = (0..nr)
                        .map(|k| {
                            rule.radial.weight[k]
                                * rule.radial.r[k].powi(2 * l as i32)
                                * (-super::ALPHA * rule.radial.r[k].powi(2)).exp()
                        })
                        .sum();
                    let shape = |k: usize| -> f64 {
                        rule.radial.r[k].powi(l as i32)
                            * (-super::ALPHA * rule.radial.r[k].powi(2)).exp()
                            / norm
                    };
                    let mut s = vec![R::ZERO; nb];
                    for k in 0..nr {
                        let at = (lm * nr + k) * nb;
                        axpy(&mut s, R::constant(shape(k)), &transposed[at..at + nb]);
                    }
                    for j in 0..nr {
                        let qw =
                            R::constant(rule.radial.weight[j] * rule.radial.r[j].powi(l as i32));
                        let at = (lm * nr + j) * nb;
                        for b in 0..nb {
                            transposed[at + b] += qw * (qbar[b][a][lm] - s[b]);
                        }
                    }
                }
                transposed
            })
            .collect();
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
                    axpy(&mut sum, ylm[d * nlm + lm], &cbar[a][at..at + nb]);
                }
                let scale = R::constant(sphere.weight[d] * grid.share[g] / grid.weight[g]);
                sum.iter().map(|v| *v * scale).collect()
            })
            .collect()
    }

    /// The radial potentials, moments and cell means of the densities `p0..p0 + nb` of `rho`, the
    /// potentials packed with the density as the fastest index.
    pub(super) fn pack(&self, grid: &PeriodicGrid, rho: &DMatrix<R>, p0: usize, nb: usize) -> Packed<R> {
        let nlm = count(self.lmax);
        let solved: Vec<_> = (0..nb)
            .into_par_iter()
            .map(|b| {
                let row: Vec<R> = rho.row(p0 + b).iter().copied().collect();
                self.atom_potentials(grid, &row)
            })
            .collect();
        let mut pot: Vec<Vec<R>> = grid
            .rules
            .iter()
            .map(|r| vec![R::ZERO; nlm * r.radial.len() * nb])
            .collect();
        for (b, (potential, _, _, _)) in solved.iter().enumerate() {
            for (a, row) in potential.iter().enumerate() {
                for (k, v) in row.iter().enumerate() {
                    pot[a][k * nb + b] = *v;
                }
            }
        }
        let nodes = solved[0].1.clone();
        let mut moments = Vec::with_capacity(nb);
        let mut means = Vec::with_capacity(nb);
        for (_, _, q, mean) in solved {
            moments.push(q);
            means.push(mean);
        }
        Packed {
            pot,
            nodes,
            moments,
            means,
        }
    }

    /// `sum_P weights[P, g] F_a[rho_P](g)` for every atom `a` and point `g`, with `F_a` the field
    /// of [`Self::hartree_fields`] (the gradient of the potential of the atom's share of a density,
    /// its images and part of the reciprocal model included). The sum over the densities is taken
    /// before the radial interpolation, so a pair of rows costs as much as the potentials.
    ///
    /// With `sweep` only the irreducible points are evaluated (the other points stay zero): the
    /// state the weights belong to is invariant under the group, and the caller sums the points
    /// weighted by their orbits.
    pub fn fields_contract_many(
        &self,
        grid: &PeriodicGrid,
        rho: &DMatrix<R>,
        weights: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> Vec<Vec<[R; 3]>> {
        self.contract_core(grid, rho, weights, (true, false), sweep)
            .0
    }

    /// The real-space (Hartree remainder) part of the strain derivative of the cross term of two
    /// sets of rows: `sum_P sum_g sum_near 1/2 wx_P(g) F_i[y_P](g) (delta_j - o_j)`, where `wx` is
    /// `weights` (the point weights times the first density).
    fn contract_virial(
        &self,
        grid: &PeriodicGrid,
        rho: &DMatrix<R>,
        weights: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> [[R; 3]; 3] {
        self.contract_core(grid, rho, weights, (false, true), sweep)
            .1
    }

    /// [`Self::fields_contract_many`] and the real-space strain derivative of the same
    /// contraction, as asked for in `want` (field, virial).
    fn contract_core(
        &self,
        grid: &PeriodicGrid,
        rho: &DMatrix<R>,
        weights: &DMatrix<R>,
        want: (bool, bool),
        sweep: Option<&Symmetric>,
    ) -> (Vec<Vec<[R; 3]>>, [[R; 3]; 3]) {
        let half = R::constant(0.5);
        let mut vir = [[R::ZERO; 3]; 3];
        let (np, n) = rho.shape();
        let near: &[Vec<(u32, [f64; 3])>] = match sweep {
            Some(_) => &self.near_irr,
            None => self.near_all(grid),
        };
        let points = near.len();
        let point_of = |i: usize| sweep.map_or(i, |s| s.irr[i] as usize);
        let (lmax, ng) = (self.lmax, self.gvectors.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let l_of = orders(nlm);
        let mut field = vec![vec![[R::ZERO; 3]; n]; if want.0 { atoms } else { 0 }];
        let batch = self.batch_of(n, np);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let packed = self.pack(grid, rho, p0, nb);
            // The model density's Fourier coefficients of each atom, per density.
            let mut par = vec![DMatrix::<R>::zeros(nb, ng); atoms];
            let mut pai = par.clone();
            for b in (0..nb).filter(|_| want.0) {
                for ig in 0..ng {
                    for a in 0..atoms {
                        let (pc, ps) = self.phase[ig * atoms + a];
                        let (mut re, mut im) = (R::ZERO, R::ZERO);
                        for lm in 0..nmodel {
                            let coefficient =
                                self.model[ig * nmodel + lm] * packed.moments[b][a][lm];
                            match l_of[lm] % 4 {
                                0 => re += coefficient,
                                1 => im -= coefficient,
                                2 => re -= coefficient,
                                _ => im += coefficient,
                            }
                        }
                        par[a][(b, ig)] = re * pc - im * ps;
                        pai[a][(b, ig)] = re * ps + im * pc;
                    }
                }
            }
            for first in (0..points).step_by(BLOCK) {
                let width = BLOCK.min(points - first);
                let (ec, es) = if want.0 {
                    self.phases_of(point_of, first, width)
                } else {
                    (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0))
                };
                let bw =
                    DMatrix::<R>::from_fn(nb, width, |b, i| weights[(p0 + b, point_of(first + i))]);
                let bt = bw.transpose();
                // The reciprocal part: `-sum_G gv (cr sin + ci cos)` contracted over the densities.
                let mut recip = vec![vec![[R::ZERO; 3]; width]; atoms];
                for a in (0..atoms).filter(|_| want.0) {
                    let xr = real_product(&bt, &par[a]);
                    let xi = real_product(&bt, &pai[a]);
                    for i in 0..width {
                        for (ig, (_, gv)) in self.gvectors.iter().enumerate() {
                            let amount = -(xr[(i, ig)] * es[(ig, i)] + xi[(i, ig)] * ec[(ig, i)]);
                            for k in 0..3 {
                                recip[a][i][k] += amount * R::constant(gv[k]);
                            }
                        }
                    }
                }
                type Row<R> = (Vec<[R; 3]>, [[R; 3]; 3]);
                let rows: Vec<Row<R>> = (0..width)
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                vec![R::ZERO; nlm],
                                [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]],
                            )
                        },
                        |(y, dy), i| {
                            let pos = first + i;
                            let g = point_of(pos);
                            let orbit = sweep.map_or(R::ONE, |s| R::constant(s.mult[pos]));
                            let column = weights.column(g);
                            let wcol = &column.as_slice()[p0..p0 + nb];
                            let mut total = vec![[R::ZERO; 3]; atoms];
                            let mut acc = [[R::ZERO; 3]; 3];
                            let centre = grid.rules[grid.owner[g] as usize].center;
                            let o: [f64; 3] =
                                std::array::from_fn(|k| grid.points[g][k] - centre[k]);
                            for &(a, delta) in &near[pos] {
                                let a = a as usize;
                                let rule = &grid.rules[a];
                                let nr = rule.radial.len();
                                let d = (delta[0] * delta[0]
                                    + delta[1] * delta[1]
                                    + delta[2] * delta[2])
                                    .sqrt();
                                let u = delta.map(|c| R::constant(c / d.max(1e-30)));
                                crate::atom_centered::angular::harmonics_with_gradient(
                                    lmax, u, y, dy,
                                );
                                let dd = R::constant(d.max(1e-30));
                                let rows = &packed.pot[a];
                                let (mut s_acc, mut v_acc) = (R::ZERO, [R::ZERO; 3]);
                                let site = place(&packed.nodes[a], &rule.radial.r, d);
                                for lm in 0..nlm {
                                    let l = l_of[lm];
                                    let (value, slope) = match site {
                                        Place::Inside(ratio) => {
                                            let at = lm * nr * nb;
                                            let f = dot(wcol, &rows[at..at + nb]) * ratio.powi(l);
                                            (
                                                f,
                                                if l == 0 {
                                                    R::ZERO
                                                } else {
                                                    f * R::constant(l as f64) / dd
                                                },
                                            )
                                        }
                                        Place::Outside(ratio) => {
                                            let at = (lm * nr + nr - 1) * nb;
                                            let f =
                                                dot(wcol, &rows[at..at + nb]) * ratio.powi(l + 1);
                                            (f, -(f * R::constant((l + 1) as f64)) / dd)
                                        }
                                        Place::Between(k0, c) => {
                                            let interval = rule
                                                .radial
                                                .r
                                                .partition_point(|&v| v <= d)
                                                .saturating_sub(1)
                                                .min(nr - 2);
                                            let (_, _, s) = crate::atom_centered::hartree::hermite(
                                                &packed.nodes[a],
                                                interval,
                                                dd,
                                                true,
                                            );
                                            let (mut value, mut slope) = (R::ZERO, R::ZERO);
                                            for j in 0..6 {
                                                let at = (lm * nr + k0 + j) * nb;
                                                let cj = dot(wcol, &rows[at..at + nb]);
                                                value += c[j] * cj;
                                                slope += s[j] * cj;
                                            }
                                            (value, slope)
                                        }
                                    };
                                    s_acc += slope * y[lm];
                                    for k in 0..3 {
                                        v_acc[k] += value * dy[k][lm];
                                    }
                                }
                                let fld: [R; 3] =
                                    std::array::from_fn(|k| s_acc * u[k] + v_acc[k] / dd);
                                for k in 0..3 {
                                    total[a][k] += fld[k];
                                }
                                if want.1 {
                                    for i in 0..3 {
                                        for j in 0..3 {
                                            acc[i][j] += orbit
                                                * half
                                                * fld[i]
                                                * R::constant(delta[j] - o[j]);
                                        }
                                    }
                                }
                            }
                            (total, acc)
                        },
                    )
                    .collect();
                for (i, (row, acc)) in rows.iter().enumerate() {
                    if want.0 {
                        for a in 0..atoms {
                            for k in 0..3 {
                                field[a][point_of(first + i)][k] += row[a][k] + recip[a][i][k];
                            }
                        }
                    }
                    for i in 0..3 {
                        for j in 0..3 {
                            vir[i][j] += acc[i][j];
                        }
                    }
                }
            }
        }
        (field, vir)
    }

    /// The sums over the points of `w rho_P(g)` times `1`, `cos(G.r)`, `sin(G.r)` and the offset
    /// `o_j` from the owner atom, of each reciprocal vector, per density row `p0..p0 + nb` of `rho`:
    /// `[Pc, Ps, Wc_0..2, Ws_0..2]`, each `nb x ng`, and the electron count of every row.
    fn virial_sums(
        &self,
        grid: &PeriodicGrid,
        rho: &DMatrix<R>,
        p0: usize,
        nb: usize,
    ) -> (Vec<DMatrix<R>>, Vec<R>) {
        let (n, ng) = (rho.ncols(), self.gvectors.len());
        let mut sums = vec![DMatrix::<R>::zeros(nb, ng); 8];
        let mut electrons = vec![R::ZERO; nb];
        for first in (0..n).step_by(BLOCK) {
            let width = BLOCK.min(n - first);
            let (ec, es) = self.phases(first, width);
            let (ect, est) = (ec.transpose(), es.transpose());
            let wr = DMatrix::<R>::from_fn(nb, width, |b, i| {
                R::constant(grid.weight[first + i]) * rho[(p0 + b, first + i)]
            });
            for b in 0..nb {
                for i in 0..width {
                    electrons[b] += wr[(b, i)];
                }
            }
            sums[0] += real_product(&wr, &ect);
            sums[1] += real_product(&wr, &est);
            for j in 0..3 {
                let wo = DMatrix::<R>::from_fn(nb, width, |b, i| {
                    let g = first + i;
                    let centre = grid.rules[grid.owner[g] as usize].center;
                    wr[(b, i)] * R::constant(grid.points[g][j] - centre[j])
                });
                sums[2 + j] += real_product(&wo, &ect);
                sums[5 + j] += real_product(&wo, &est);
            }
        }
        (sums, electrons)
    }

    /// The strain derivative of the Hartree energy of `sum_P` of pair-cross terms of two sets of
    /// densities (charges zero): `sum_P [v(x_P + y_P) - v(x_P) - v(y_P)]` with `v` the tensor of
    /// [`Self::virial_at`]. The tensor is a quadratic form, so the cross term is bilinear and is
    /// formed from the real-space contraction of one density's weight with the other's field
    /// ([`Self::contract_virial`]), the reciprocal sums of one against the model derivatives of the
    /// other, and the cell-mean and screening terms of the two.
    pub fn virial_cross_many(
        &self,
        grid: &PeriodicGrid,
        x: &DMatrix<R>,
        y: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> [[R; 3]; 3] {
        let (np, n) = x.shape();
        let (lmax, ng) = (self.lmax, self.gvectors.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let half = R::constant(0.5);
        let l_of = orders(nlm);
        let mut vir = [[R::ZERO; 3]; 3];
        // The real-space part, both orders.
        let weighted = |m: &DMatrix<R>| {
            DMatrix::<R>::from_fn(np, n, |p, g| R::constant(grid.weight[g]) * m[(p, g)])
        };
        for (a, b) in [(&weighted(x), y), (&weighted(y), x)] {
            let t = self.contract_virial(grid, b, a, sweep);
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] += t[i][j];
                }
            }
        }
        // The coefficients of the model density and of its strain derivative per G and `lm`.
        let log_slope = |g: &[f64; 3]| -> [[f64; 3]; 3] {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let (_, dln) = super::screening(self.omega, g2);
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    -(if i == j { 1. } else { 0. })
                        + 2. * g[i] * g[j] / g2
                        + g[i] * g[j] / (2. * super::ALPHA)
                        + 2. * g[i] * g[j] * dln
                })
            })
        };
        let mut bco = vec![R::ZERO; ng * nmodel];
        let mut dco = vec![R::ZERO; ng * nmodel * 9];
        let mut yv = vec![R::ZERO; nlm];
        let mut dyv: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; nlm]);
        for (ig, (_, g)) in self.gvectors.iter().enumerate() {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let norm = g2.sqrt();
            let slope = log_slope(g);
            let unit = g.map(|v| R::constant(v / norm));
            crate::atom_centered::angular::harmonics_with_gradient(lmax, unit, &mut yv, &mut dyv);
            for lm in 0..nmodel {
                let l = l_of[lm];
                let k = 4. * PI * PI.sqrt() / (2f64.powi(l + 1) * super::gamma_half(l as usize))
                    * (-g2 / (4. * super::ALPHA)).exp()
                    * 8.
                    * PI
                    * super::screening(self.omega, g2).0
                    / (self.cell.volume * g2);
                let s = norm.powi(l) * yv[lm].report();
                bco[ig * nmodel + lm] = R::constant(k * s);
                for i in 0..3 {
                    for j in 0..3 {
                        let ds = if l == 0 {
                            0.
                        } else {
                            norm.powi(l - 1)
                                * (l as f64 * g[j] / norm * yv[lm].report() + dyv[j][lm].report())
                        };
                        dco[(ig * nmodel + lm) * 9 + i * 3 + j] =
                            R::constant(k * (s * slope[i][j] - g[i] * ds));
                    }
                }
            }
        }
        // The model density `(B, dB)` of a row from its moments, rotated by the atom phases.
        let model_of = |moments: &[Vec<R>], ig: usize| -> ((R, R), [[(R, R); 3]; 3]) {
            let mut b = (R::ZERO, R::ZERO);
            let mut db = [[(R::ZERO, R::ZERO); 3]; 3];
            for a in 0..atoms {
                let (pc, ps) = self.phase[ig * atoms + a];
                for lm in 0..nmodel {
                    let (cr, ci): (f64, f64) = match l_of[lm] % 4 {
                        0 => (1., 0.),
                        1 => (0., -1.),
                        2 => (-1., 0.),
                        _ => (0., 1.),
                    };
                    let (cr, ci) = (R::constant(cr), R::constant(ci));
                    let q = moments[a][lm];
                    let add = |c: R, out: &mut (R, R)| {
                        let (re, im) = (c * cr, c * ci);
                        out.0 += re * pc - im * ps;
                        out.1 += re * ps + im * pc;
                    };
                    add(bco[ig * nmodel + lm] * q, &mut b);
                    for i in 0..3 {
                        for j in 0..3 {
                            add(dco[(ig * nmodel + lm) * 9 + i * 3 + j] * q, &mut db[i][j]);
                        }
                    }
                }
            }
            (b, db)
        };
        let batch = self.batch_of(n, np);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let (px, py) = (self.pack(grid, x, p0, nb), self.pack(grid, y, p0, nb));
            let (sx, ex) = self.virial_sums(grid, x, p0, nb);
            let (sy, ey) = self.virial_sums(grid, y, p0, nb);
            for (moments, sums) in [(&py.moments, &sx), (&px.moments, &sy)] {
                let rows: Vec<[[R; 3]; 3]> = (0..nb)
                    .into_par_iter()
                    .map(|b| {
                        let mut out = [[R::ZERO; 3]; 3];
                        for (ig, (_, g)) in self.gvectors.iter().enumerate() {
                            let (bm, db) = model_of(&moments[b], ig);
                            let (pc, ps) = (sums[0][(b, ig)], sums[1][(b, ig)]);
                            for i in 0..3 {
                                for j in 0..3 {
                                    let (wc, ws) = (sums[2 + j][(b, ig)], sums[5 + j][(b, ig)]);
                                    let (dre, dim) = db[i][j];
                                    out[i][j] += half
                                        * (dre * pc - dim * ps
                                            + R::constant(g[i]) * (bm.0 * ws + bm.1 * wc));
                                }
                            }
                        }
                        out
                    })
                    .collect();
                for r in &rows {
                    for i in 0..3 {
                        for j in 0..3 {
                            vir[i][j] += r[i][j];
                        }
                    }
                }
            }
            // The terms in 1/V: the cell mean of the potential and the screened `G = 0` term.
            for b in 0..nb {
                let cross = half * (ex[b] * py.means[b] + ey[b] * px.means[b]);
                for i in 0..3 {
                    vir[i][i] += cross;
                }
                if let Some(w) = self.omega {
                    let (qx, qy) = (
                        self.model_charge(&px.moments[b]),
                        self.model_charge(&py.moments[b]),
                    );
                    let term = self.zero_strain(w) * qx * qy;
                    for i in 0..3 {
                        vir[i][i] += term;
                    }
                }
            }
        }
        vir
    }

    /// The mean of the Hartree map and its adjoint (the potential of the exact route) of every
    /// row of `rho`.
    pub fn mean_potential_many(&self, grid: &PeriodicGrid, rho: &DMatrix<R>) -> Result<DMatrix<R>> {
        let v = self.hartree_many(grid, rho)?;
        let u = self.adjoint_many(grid, rho)?;
        let half = R::constant(0.5);
        Ok((v + u) * half)
    }
}
