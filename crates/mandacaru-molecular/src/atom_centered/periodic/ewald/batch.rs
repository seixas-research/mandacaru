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
    hartree::{place_in, radial_poisson_in, Place},
};
use mandacaru_math::{
    gemm::{multiply, real_product, MatrixMut, MatrixRef},
    smearing::Erfc,
    Result,
};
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

/// The columns of one task of [`product`].
const COLUMNS: usize = 64;

/// [`real_product`] with the columns of the result shared out in blocks over the threads. Every
/// element is the same sum over the inner index in the same order; no block is narrower than
/// [`COLUMNS`], so each runs the kernel the whole product runs.
fn product<R: GridReal>(a: &DMatrix<R>, b: &DMatrix<R>) -> DMatrix<R> {
    let (rows, inner, columns) = (a.nrows(), a.ncols(), b.ncols());
    let blocks = columns / COLUMNS;
    if blocks < 2 || rows == 0 {
        return real_product(a, b);
    }
    assert_eq!(inner, b.nrows(), "matrix product dimensions disagree");
    let mut out = DMatrix::zeros(rows, columns);
    let mut parts = Vec::with_capacity(blocks);
    let mut rest = out.as_mut_slice();
    for block in 0..blocks {
        let width = if block + 1 == blocks {
            columns - block * COLUMNS
        } else {
            COLUMNS
        };
        let (head, tail) = rest.split_at_mut(rows * width);
        parts.push((block * COLUMNS, width, head));
        rest = tail;
    }
    parts.into_par_iter().for_each(|(first, width, values)| {
        multiply(
            MatrixRef {
                values: a.as_slice(),
                rows,
                columns: inner,
                leading: rows,
            },
            MatrixRef {
                values: &b.as_slice()[first * inner..(first + width) * inner],
                rows: inner,
                columns: width,
                leading: inner,
            },
            MatrixMut {
                rows,
                columns: width,
                leading: rows,
                values,
            },
            R::ONE,
            R::ZERO,
        )
        .expect("the checked dimensions of a matrix product agree");
    });
    out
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

/// The nearby images of a point, `(atom, place of the distance on its radial nodes)` in the
/// order of the point's list, and their real harmonics, one after the other.
type PointImages<R> = (Vec<(u32, Place<R>)>, Vec<R>);

/// One batch of densities during a pass of [`Electrostatics::maps_many`] over the points: what
/// the forward map reads (empty when it is not asked for) and what the adjoint map accumulates.
struct Batch<R: GridReal> {
    first: usize,
    count: usize,
    /// The radial potentials ([`Packed::pot`]), the reciprocal coefficients of the model and the
    /// constant of every density.
    pot: Vec<Vec<R>>,
    model: (DMatrix<R>, DMatrix<R>),
    shift: Vec<R>,
    /// The point weights times the densities, their sums, the real-space sums per task and the
    /// transposed reciprocal sums.
    weights: DMatrix<R>,
    sums: Vec<R>,
    pieces: Vec<Vec<R>>,
    reciprocal: (DMatrix<R>, DMatrix<R>),
}

/// One nearby image of a point in the field contraction: the atom, the offset, its direction and
/// distance, the place of the distance on the radial nodes, the slope weights of the interval,
/// and the harmonics with their gradients.
struct FieldImage<R> {
    atom: usize,
    delta: [f64; 3],
    direction: [R; 3],
    distance: R,
    site: Place<R>,
    slopes: [R; 6],
    value: Vec<R>,
    gradient: [Vec<R>; 3],
}

/// `l` of every real harmonic `lm`.
pub(super) fn orders(nlm: usize) -> Vec<i32> {
    (0..nlm)
        .map(|lm| (lm as f64).sqrt().floor() as i32)
        .collect()
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// The densities handled at once on a grid of `n` points.
    pub(in super::super) fn batch_of(&self, n: usize, np: usize) -> usize {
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
    pub fn hartree_many(&self, grid: &PeriodicGrid<R>, rho: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.hartree_many_at(grid, rho, None)
    }

    /// [`Self::hartree_many`] at the irreducible points of `sweep` only when it is given (the
    /// other columns stay zero): no density needs to be invariant, the map is evaluated at those
    /// points.
    pub fn hartree_many_at(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> Result<DMatrix<R>> {
        Ok(self
            .maps_many(grid, rho, sweep, (true, false), usize::MAX)?
            .0)
    }

    /// What every adjoint map needs of the geometry: the radial nodes of each atom, its transposed
    /// radial Poisson operators (`ops[a][l][(j, k)]` is the response at node `j` to a unit at node
    /// `k`) and the real harmonics of the angular rule.
    #[allow(clippy::type_complexity)]
    pub(super) fn adjoint_operators(
        &self,
        grid: &PeriodicGrid<R>,
    ) -> (Vec<Vec<R>>, Vec<Vec<DMatrix<R>>>, Vec<R>) {
        let lmax = self.lmax;
        let nlm = count(lmax);
        let atoms = grid.rules.len();
        let nodes: Vec<Vec<R>> = grid.rules.iter().map(|r| r.radial.r.clone()).collect();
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
                                radial_poisson_in(
                                    (rule.radial.step / R::constant(24.), &rule.radial.drdt),
                                    &nodes[a],
                                    l,
                                    &unit,
                                    &mut solved,
                                );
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
            harmonics(lmax, sphere.direction[a], &mut ylm[a * nlm..(a + 1) * nlm]);
        }
        (nodes, ops, ylm)
    }

    /// The adjoint Hartree potentials of the rows of `rho`: row `p` of the result is
    /// [`Self::hartree_adjoint`] of row `p`.
    pub fn adjoint_many(&self, grid: &PeriodicGrid<R>, rho: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(self
            .maps_many(grid, rho, None, (false, true), usize::MAX)?
            .1)
    }

    /// The bytes [`Self::maps_many`] holds for one batch of `nb` densities during a pass.
    pub(in super::super) fn batch_bytes(&self, grid: &PeriodicGrid<R>, nb: usize) -> usize {
        let radial: usize = grid.rules.iter().map(|r| r.radial.len()).sum();
        let held = 2 * count(self.lmax) * radial + 4 * self.gvectors.len() + grid.len();
        nb * held * std::mem::size_of::<R>()
    }

    /// The forward map (at the irreducible points of `sweep` when it is given) and the adjoint
    /// map of the rows of `rho`, whichever are asked for. What depends on the geometry alone (the
    /// plane-wave factors and their transposes, the harmonics and interpolation places of a
    /// point's nearby images) is formed once per block of points and consumed by every batch of
    /// densities and by both maps; `together` batches are held at once. A density's sums run in
    /// the order of the points, whatever is shared.
    pub(in super::super) fn maps_many(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        sweep: Option<&Symmetric>,
        (forward, adjoint): (bool, bool),
        together: usize,
    ) -> Result<(DMatrix<R>, DMatrix<R>)> {
        // The adjoint runs over every point: it shares no block with a swept forward map.
        if forward && adjoint && sweep.is_some() {
            let v = self.maps_many(grid, rho, sweep, (true, false), together)?.0;
            let u = self.maps_many(grid, rho, None, (false, true), together)?.1;
            return Ok((v, u));
        }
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
        let nodes: Vec<Vec<R>> = grid.rules.iter().map(|r| r.radial.r.clone()).collect();
        let operators = adjoint.then(|| self.adjoint_operators(grid));
        // The adjoint's real-space sums: one task per atom and block of harmonics.
        let mut tasks = vec![];
        for a in 0..atoms {
            for lo in (0..nlm).step_by(SPLIT) {
                tasks.push((a, lo, (lo + SPLIT).min(nlm)));
            }
        }
        let shape = |wanted: bool| if wanted { (np, n) } else { (0, 0) };
        let mut v = DMatrix::<R>::zeros(shape(forward).0, shape(forward).1);
        let mut u = DMatrix::<R>::zeros(shape(adjoint).0, shape(adjoint).1);
        let batch = self.batch_of(n, np);
        let starts: Vec<usize> = (0..np).step_by(batch).collect();
        for group in starts.chunks(together.max(1)) {
            let mut batches: Vec<Batch<R>> = group
                .iter()
                .map(|&p0| {
                    let nb = batch.min(np - p0);
                    let mut held = Batch {
                        first: p0,
                        count: nb,
                        pot: vec![],
                        model: (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)),
                        shift: vec![],
                        weights: DMatrix::zeros(0, 0),
                        sums: vec![],
                        pieces: vec![],
                        reciprocal: (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)),
                    };
                    if forward {
                        // The radial potentials with the density as the fastest index, the
                        // reciprocal coefficients of the model and the constants.
                        let packed = self.pack(grid, rho, p0, nb);
                        let mut cr = DMatrix::<R>::zeros(nb, ng);
                        let mut ci = DMatrix::<R>::zeros(nb, ng);
                        let mut shift = vec![R::ZERO; nb];
                        let waves: Vec<Vec<(R, R)>> = packed
                            .moments
                            .par_iter()
                            .map(|moments| {
                                (0..ng)
                                    .map(|ig| {
                                        let mut sum = (R::ZERO, R::ZERO);
                                        for a in 0..atoms {
                                            let (pc, ps) = self.phase[ig * atoms + a];
                                            let (mut re, mut im) = (R::ZERO, R::ZERO);
                                            for lm in 0..nmodel {
                                                let coefficient =
                                                    self.model[ig * nmodel + lm] * moments[a][lm];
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
                                        sum
                                    })
                                    .collect()
                            })
                            .collect();
                        for (b, (moments, mean)) in
                            packed.moments.iter().zip(&packed.means).enumerate()
                        {
                            for (ig, sum) in waves[b].iter().enumerate() {
                                cr[(b, ig)] = sum.0;
                                ci[(b, ig)] = sum.1;
                            }
                            shift[b] = self.zero_term(moments) - *mean;
                        }
                        (held.pot, held.model, held.shift) = (packed.pot, (cr, ci), shift);
                    }
                    if adjoint {
                        held.weights =
                            DMatrix::<R>::from_fn(nb, n, |b, g| grid.weight[g] * rho[(p0 + b, g)]);
                        held.sums = (0..nb)
                            .map(|b| (0..n).map(|g| held.weights[(b, g)]).sum())
                            .collect();
                        held.pieces = tasks
                            .iter()
                            .map(|&(a, lo, hi)| {
                                vec![R::ZERO; (hi - lo) * grid.rules[a].radial.len() * nb]
                            })
                            .collect();
                        held.reciprocal = (DMatrix::zeros(nb, ng), DMatrix::zeros(nb, ng));
                    }
                    held
                })
                .collect();
            for first in (0..points).step_by(BLOCK) {
                let width = BLOCK.min(points - first);
                let (ec, es) = self.phases_of(point_of, first, width);
                let transposed = adjoint.then(|| (ec.transpose(), es.transpose()));
                let geometry: Vec<PointImages<R>> = (0..width)
                    .into_par_iter()
                    .map(|i| {
                        let near = &near[first + i];
                        let mut ys = vec![R::ZERO; near.len() * nlm];
                        let places = near
                            .iter()
                            .zip(ys.chunks_mut(nlm))
                            .map(|(&(a, delta), y)| {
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
                                (a, place_in(&nodes[a as usize], R::constant(d)))
                            })
                            .collect();
                        (places, ys)
                    })
                    .collect();
                for held in &mut batches {
                    let (p0, nb) = (held.first, held.count);
                    if forward {
                        let recip = product(&held.model.0, &ec) - product(&held.model.1, &es);
                        let pot = &held.pot;
                        let values: Vec<Vec<R>> = geometry
                            .par_iter()
                            .map(|(places, ys)| {
                                let mut acc = vec![R::ZERO; nb];
                                for (&(a, at_radius), y) in places.iter().zip(ys.chunks(nlm)) {
                                    let a = a as usize;
                                    let nr = grid.rules[a].radial.len();
                                    let rows = &pot[a];
                                    match at_radius {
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
                            })
                            .collect();
                        for (i, acc) in values.iter().enumerate() {
                            for b in 0..nb {
                                v[(p0 + b, point_of(first + i))] =
                                    acc[b] + recip[(b, i)] + held.shift[b];
                            }
                        }
                    }
                    if let Some((ec_t, es_t)) = &transposed {
                        let weights = &held.weights;
                        held.pieces
                            .par_iter_mut()
                            .zip(&tasks)
                            .for_each(|(t, &(atom, lo, hi))| {
                                let nr = grid.rules[atom].radial.len();
                                for (i, (places, ys)) in geometry.iter().enumerate() {
                                    let wt = weights.column(first + i);
                                    let wt = wt.as_slice();
                                    for (&(a, at_radius), y) in places.iter().zip(ys.chunks(nlm)) {
                                        if a as usize != atom {
                                            continue;
                                        }
                                        match at_radius {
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
                            });
                        let w = weights.columns(first, width).into_owned();
                        held.reciprocal.0 += product(&w, ec_t);
                        held.reciprocal.1 -= product(&w, es_t);
                    }
                }
            }
            let Some((_, ops, ylm)) = &operators else {
                continue;
            };
            for held in batches {
                let (p0, nb) = (held.first, held.count);
                let (rc, ri) = &held.reciprocal;
                let mut t: Vec<Vec<R>> = grid
                    .rules
                    .iter()
                    .map(|r| vec![R::ZERO; nlm * r.radial.len() * nb])
                    .collect();
                for (&(a, lo, _), piece) in tasks.iter().zip(&held.pieces) {
                    let nr = grid.rules[a].radial.len();
                    t[a][lo * nr * nb..lo * nr * nb + piece.len()].copy_from_slice(piece);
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
                            let c = self.zero_coefficient(w)
                                * held.sums[b]
                                * R::constant((4. * PI).sqrt());
                            for row in q.iter_mut() {
                                row[0] += c;
                            }
                        }
                        q
                    })
                    .collect();
                let values = self.adjoint_finish(grid, (ops, ylm), t, &qbar, Some(&held.sums), nb);
                for (g, value) in values.iter().enumerate() {
                    for b in 0..nb {
                        u[(p0 + b, g)] = value[b];
                    }
                }
            }
        }
        if let Some(set) = self.long_set(None) {
            let (long, _) = self.long_potential(grid, &set, (rho, None));
            for b in 0..np {
                if forward {
                    for i in 0..points {
                        let g = point_of(i);
                        v[(b, g)] -= long[(b, g)];
                    }
                }
                if adjoint {
                    for g in 0..n {
                        u[(b, g)] -= long[(b, g)];
                    }
                }
            }
        }
        Ok((v, u))
    }

    /// The last steps of an adjoint map of `nb` real rows: the cell mean (when `ysum`, the sum of
    /// each row's weighted density, is given), the transposed radial solves and the model
    /// subtraction of every atom from the real-space sums `t[a][(lm * nr + k) * nb + b]` and the
    /// adjoint moments `qbar[b][a][lm]` of the reciprocal sum, then the value at every point
    /// (`values[g][b]`).
    #[allow(clippy::type_complexity)]
    pub(super) fn adjoint_finish(
        &self,
        grid: &PeriodicGrid<R>,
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
                if let (false, Some(ysum)) = (self.cell.is_isolated(), ysum) {
                    for k in 0..nr {
                        for b in 0..nb {
                            t[a][k * nb + b] -= ysum[b]
                                * (R::constant((4. * PI).sqrt()) * rule.radial.weight[k]
                                    / R::constant(self.cell.volume));
                        }
                    }
                }
                let mut transposed = vec![R::ZERO; nlm * nr * nb];
                let sums = &t[a];
                // Each harmonic has its own rows: its transposed solve and model subtraction.
                transposed
                    .par_chunks_mut(nr * nb)
                    .enumerate()
                    .for_each(|(lm, rows)| {
                        let slice = &sums[lm * nr * nb..(lm + 1) * nr * nb];
                        let block = DMatrix::<R>::from_column_slice(nb, nr, slice);
                        let solved = real_product(&block, &ops[a][l_of[lm] as usize]);
                        rows.copy_from_slice(solved.as_slice());
                        if lm >= nmodel {
                            return;
                        }
                        let l = l_of[lm] as usize;
                        let norm: R = (0..nr)
                            .map(|k| {
                                rule.radial.weight[k]
                                    * rule.radial.r[k].powi(2 * l as i32)
                                    * (R::constant(-super::ALPHA) * rule.radial.r[k].powi(2)).exp()
                            })
                            .sum();
                        let shape = |k: usize| -> R {
                            rule.radial.r[k].powi(l as i32)
                                * (R::constant(-super::ALPHA) * rule.radial.r[k].powi(2)).exp()
                                / norm
                        };
                        let mut s = vec![R::ZERO; nb];
                        for k in 0..nr {
                            let at = k * nb;
                            axpy(&mut s, shape(k), &rows[at..at + nb]);
                        }
                        for j in 0..nr {
                            let qw = rule.radial.weight[j] * rule.radial.r[j].powi(l as i32);
                            for b in 0..nb {
                                rows[j * nb + b] += qw * (qbar[b][a][lm] - s[b]);
                            }
                        }
                    });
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
                let scale = grid.share_over_weight(g, sphere.weight[d]);
                sum.iter().map(|v| *v * scale).collect()
            })
            .collect()
    }

    /// The radial potentials, moments and cell means of the densities `p0..p0 + nb` of `rho`, the
    /// potentials packed with the density as the fastest index.
    pub(super) fn pack(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        p0: usize,
        nb: usize,
    ) -> Packed<R> {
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
        grid: &PeriodicGrid<R>,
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
        grid: &PeriodicGrid<R>,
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
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        weights: &DMatrix<R>,
        want: (bool, bool),
        sweep: Option<&Symmetric>,
    ) -> (Vec<Vec<[R; 3]>>, [[R; 3]; 3]) {
        self.contract_pairs(grid, &[(rho, weights)], want, sweep, 1)
            .swap_remove(0)
    }

    /// [`Self::fields_contract_many`] of every `(rho, weights)` pair in one pass over the images,
    /// `together` batches of densities held at once.
    pub(in super::super) fn fields_contract_pairs(
        &self,
        grid: &PeriodicGrid<R>,
        pairs: &[(&DMatrix<R>, &DMatrix<R>)],
        sweep: Option<&Symmetric>,
        together: usize,
    ) -> Vec<Vec<Vec<[R; 3]>>> {
        self.contract_pairs(grid, pairs, (true, false), sweep, together)
            .into_iter()
            .map(|(field, _)| field)
            .collect()
    }

    /// The bytes [`Self::fields_contract_pairs`] holds for `items` batches of `nb` densities
    /// each and the shared geometry of one block of points.
    pub(in super::super) fn contract_bytes(
        &self,
        grid: &PeriodicGrid<R>,
        (nb, items): (usize, usize),
    ) -> usize {
        let radial: usize = grid.rules.iter().map(|r| r.radial.len()).sum();
        let held = 2 * count(self.lmax) * radial + 2 * self.gvectors.len() * grid.rules.len();
        let images = self.near_all(grid).iter().map(Vec::len).max().unwrap_or(0);
        let shared = BLOCK * images * 4 * count(self.lmax);
        (items * nb * held + shared) * std::mem::size_of::<R>()
    }

    /// One image `(atom, delta)` of a point for the field contraction: what depends on the
    /// geometry alone, written into `into`.
    fn field_image(
        &self,
        grid: &PeriodicGrid<R>,
        nodes: &[Vec<R>],
        (atom, delta): (u32, [f64; 3]),
        into: &mut FieldImage<R>,
    ) {
        let rule = &grid.rules[atom as usize];
        let nr = rule.radial.len();
        let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        let u = delta.map(|c| R::constant(c / d.max(1e-30)));
        crate::atom_centered::angular::harmonics_with_gradient(
            self.lmax,
            u,
            &mut into.value,
            &mut into.gradient,
        );
        let dd = R::constant(d.max(1e-30));
        let nodes = &nodes[atom as usize];
        let site = place_in(nodes, R::constant(d));
        if let Place::Between(..) = site {
            let interval = rule
                .radial
                .r
                .partition_point(|&v| v <= R::constant(d))
                .saturating_sub(1)
                .min(nr - 2);
            into.slopes = crate::atom_centered::hartree::hermite(nodes, interval, dd, true).2;
        }
        (
            into.atom,
            into.delta,
            into.direction,
            into.distance,
            into.site,
        ) = (atom as usize, delta, u, dd, site);
    }

    /// The field and real-space strain contraction of every `(rho, weights)` pair. What depends
    /// on the geometry alone (the plane-wave factors, and with more than one batch held the
    /// harmonics, gradients and interpolation weights of a point's nearby images) is formed once
    /// per block of points and consumed by every batch. A point's own sums run in the order of
    /// its images, and the points are reduced on one thread in the order of the batches and then
    /// of the points.
    #[allow(clippy::type_complexity)]
    fn contract_pairs(
        &self,
        grid: &PeriodicGrid<R>,
        pairs: &[(&DMatrix<R>, &DMatrix<R>)],
        want: (bool, bool),
        sweep: Option<&Symmetric>,
        together: usize,
    ) -> Vec<(Vec<Vec<[R; 3]>>, [[R; 3]; 3])> {
        let half = R::constant(0.5);
        let (np, n) = pairs[0].0.shape();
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
        let nodes: Vec<Vec<R>> = grid.rules.iter().map(|r| r.radial.r.clone()).collect();
        let scratch = || FieldImage {
            atom: 0,
            delta: [0.; 3],
            direction: [R::ZERO; 3],
            distance: R::ZERO,
            site: Place::Inside(R::ZERO),
            slopes: [R::ZERO; 6],
            value: vec![R::ZERO; nlm],
            gradient: [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]],
        };
        let mut fields =
            vec![vec![vec![[R::ZERO; 3]; n]; if want.0 { atoms } else { 0 }]; pairs.len()];
        // The strain sums of every point, per batch in the order of the reduction.
        let batch = self.batch_of(n, np);
        let starts: Vec<(usize, usize)> = (0..pairs.len())
            .flat_map(|pair| (0..np).step_by(batch).map(move |p0| (pair, p0)))
            .collect();
        let mut strains: Vec<Vec<[[R; 3]; 3]>> = vec![vec![]; starts.len()];
        for (number, group) in starts.chunks(together.max(1)).enumerate() {
            let offset = number * together.max(1);
            let batches: Vec<_> = group
                .iter()
                .map(|&(pair, p0)| {
                    let nb = batch.min(np - p0);
                    let packed = self.pack(grid, pairs[pair].0, p0, nb);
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
                    (pair, p0, nb, packed, par, pai)
                })
                .collect();
            for first in (0..points).step_by(BLOCK) {
                let width = BLOCK.min(points - first);
                let (ec, es) = if want.0 {
                    self.phases_of(point_of, first, width)
                } else {
                    (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0))
                };
                // One consumer reads the images as they are formed.
                let images: Vec<Vec<FieldImage<R>>> = if batches.len() > 1 {
                    (0..width)
                        .into_par_iter()
                        .map(|i| {
                            near[first + i]
                                .iter()
                                .map(|&image| {
                                    let mut held = scratch();
                                    self.field_image(grid, &nodes, image, &mut held);
                                    held
                                })
                                .collect()
                        })
                        .collect()
                } else {
                    vec![]
                };
                for (at, (pair, p0, nb, packed, par, pai)) in batches.iter().enumerate() {
                    let (pair, p0, nb) = (*pair, *p0, *nb);
                    let weights = pairs[pair].1;
                    let bw = DMatrix::<R>::from_fn(nb, width, |b, i| {
                        weights[(p0 + b, point_of(first + i))]
                    });
                    let bt = bw.transpose();
                    // The reciprocal part: `-sum_G gv (cr sin + ci cos)` contracted over the
                    // densities.
                    let mut recip = vec![vec![[R::ZERO; 3]; width]; atoms];
                    for a in (0..atoms).filter(|_| want.0) {
                        let xr = real_product(&bt, &par[a]);
                        let xi = real_product(&bt, &pai[a]);
                        recip[a] = (0..width)
                            .into_par_iter()
                            .map(|i| {
                                let mut sum = [R::ZERO; 3];
                                for (ig, (_, gv)) in self.gvectors.iter().enumerate() {
                                    let amount =
                                        -(xr[(i, ig)] * es[(ig, i)] + xi[(i, ig)] * ec[(ig, i)]);
                                    for k in 0..3 {
                                        sum[k] += amount * R::constant(gv[k]);
                                    }
                                }
                                sum
                            })
                            .collect();
                    }
                    type Row<R> = (Vec<[R; 3]>, [[R; 3]; 3]);
                    let rows: Vec<Row<R>> = (0..width)
                        .into_par_iter()
                        .map_init(&scratch, |held, i| {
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
                            for (which, &image) in near[pos].iter().enumerate() {
                                let FieldImage {
                                    atom: a,
                                    delta,
                                    direction: u,
                                    distance: dd,
                                    site,
                                    slopes: s,
                                    value: y,
                                    gradient: dy,
                                } = match images.get(i) {
                                    Some(point) => &point[which],
                                    None => {
                                        self.field_image(grid, &nodes, image, held);
                                        &*held
                                    }
                                };
                                let (a, dd) = (*a, *dd);
                                let nr = grid.rules[a].radial.len();
                                let rows = &packed.pot[a];
                                let (mut s_acc, mut v_acc) = (R::ZERO, [R::ZERO; 3]);
                                for lm in 0..nlm {
                                    let l = l_of[lm];
                                    let (value, slope) = match *site {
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
                                    // With the field asked for too, the weights are those of the
                                    // field and the virial takes the quadrature weight here.
                                    let measure = if want.0 {
                                        orbit * grid.weight[g]
                                    } else {
                                        orbit
                                    };
                                    for i in 0..3 {
                                        for j in 0..3 {
                                            acc[i][j] += measure
                                                * half
                                                * fld[i]
                                                * R::constant(delta[j] - o[j]);
                                        }
                                    }
                                }
                            }
                            (total, acc)
                        })
                        .collect();
                    for (i, (row, acc)) in rows.iter().enumerate() {
                        if want.0 {
                            for a in 0..atoms {
                                for k in 0..3 {
                                    fields[pair][a][point_of(first + i)][k] +=
                                        row[a][k] + recip[a][i][k];
                                }
                            }
                        }
                        strains[offset + at].push(*acc);
                    }
                }
            }
        }
        if let Some(set) = self.long_set(None).filter(|_| want.0) {
            let at: Vec<usize> = (0..points).map(point_of).collect();
            for (field, (rho, weights)) in fields.iter_mut().zip(pairs) {
                let long = self.long_fields(grid, &set, (rho, None), (weights, None), &at);
                for (field, long) in field.iter_mut().zip(long) {
                    for (&g, l) in at.iter().zip(long) {
                        for k in 0..3 {
                            field[g][k] -= l[k];
                        }
                    }
                }
            }
        }
        fields
            .into_iter()
            .enumerate()
            .map(|(pair, field)| {
                let mut vir = [[R::ZERO; 3]; 3];
                for ((of, _), points) in starts.iter().zip(&strains) {
                    if *of != pair {
                        continue;
                    }
                    for acc in points {
                        for i in 0..3 {
                            for j in 0..3 {
                                vir[i][j] += acc[i][j];
                            }
                        }
                    }
                }
                (field, vir)
            })
            .collect()
    }

    /// The sums over the points of `w rho_P(g)` times `1`, `cos(G.r)`, `sin(G.r)` and the offset
    /// `o_j` from the owner atom, of each reciprocal vector, per density row `p0..p0 + nb` of `rho`:
    /// `[Pc, Ps, Wc_0..2, Ws_0..2]`, each `nb x ng`, and the electron count of every row.
    fn virial_sums(
        &self,
        grid: &PeriodicGrid<R>,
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
                grid.weight[first + i] * rho[(p0 + b, first + i)]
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
        grid: &PeriodicGrid<R>,
        x: &DMatrix<R>,
        y: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> [[R; 3]; 3] {
        self.virial_cross_of(grid, x, y, sweep, None)
    }

    /// The field contraction of `rho` with the weights `y_P = scale_P rho_P` and the
    /// [`Self::virial_cross_many`] of `rho` and `y`, from one pass over the images: with `y`
    /// proportional to `rho` the two orders of the cross term are one.
    pub fn fields_virial_scaled(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
        y: &DMatrix<R>,
        scale: &[R],
    ) -> (Vec<Vec<[R; 3]>>, [[R; 3]; 3]) {
        let (field, real) = self.contract_core(grid, rho, y, (true, true), None);
        let virial = self.virial_cross_of(grid, rho, y, None, Some((scale, real)));
        (field, virial)
    }

    /// [`Self::virial_cross_many`], or with `scaled` (the factors of `y_P = c_P x_P` and the
    /// real-space part of one order) its reciprocal and `1/V` terms from `x` alone.
    fn virial_cross_of(
        &self,
        grid: &PeriodicGrid<R>,
        x: &DMatrix<R>,
        y: &DMatrix<R>,
        sweep: Option<&Symmetric>,
        scaled: Option<(&[R], [[R; 3]; 3])>,
    ) -> [[R; 3]; 3] {
        let (np, n) = x.shape();
        let (lmax, ng) = (self.lmax, self.gvectors.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let half = R::constant(0.5);
        let l_of = orders(nlm);
        let mut vir = [[R::ZERO; 3]; 3];
        // The real-space part, both orders.
        let weighted =
            |m: &DMatrix<R>| DMatrix::<R>::from_fn(np, n, |p, g| grid.weight[g] * m[(p, g)]);
        match scaled {
            Some((_, real)) => {
                for i in 0..3 {
                    for j in 0..3 {
                        vir[i][j] = real[i][j] + real[i][j];
                    }
                }
            }
            None => {
                for (a, b) in [(&weighted(x), y), (&weighted(y), x)] {
                    let t = self.contract_virial(grid, b, a, sweep);
                    for i in 0..3 {
                        for j in 0..3 {
                            vir[i][j] += t[i][j];
                        }
                    }
                }
            }
        }
        // The coefficients of the model density and of its strain derivative per G and `lm`.
        let log_slope = |g: &[f64; 3]| -> [[f64; 3]; 3] {
            if self.cell.is_isolated() {
                return self.cell.truncated_slope(*g, None, super::ALPHA);
            }
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    -(if i == j { 1. } else { 0. })
                        + 2. * g[i] * g[j] / g2
                        + g[i] * g[j] / (2. * super::ALPHA)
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
            let kernel = self.cell.kernel_factor(*g, g2, None);
            for lm in 0..nmodel {
                let l = l_of[lm];
                let k = 4. * PI * PI.sqrt() / (2f64.powi(l + 1) * super::gamma_half(l as usize))
                    * (-g2 / (4. * super::ALPHA)).exp()
                    * 8.
                    * PI
                    * kernel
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
            let px = self.pack(grid, x, p0, nb);
            let (sx, ex) = self.virial_sums(grid, x, p0, nb);
            let other = scaled.is_none().then(|| {
                (
                    self.pack(grid, y, p0, nb),
                    self.virial_sums(grid, y, p0, nb),
                )
            });
            // The orders: each density's moments against the other's sums, or (scaled) the
            // moments and sums of `x` alone, twice the factor of the row.
            let orders: Vec<(&Vec<Vec<Vec<R>>>, &Vec<DMatrix<R>>)> = match &other {
                Some((py, (sy, _))) => vec![(&py.moments, &sx), (&px.moments, sy)],
                None => vec![(&px.moments, &sx)],
            };
            for (moments, sums) in orders {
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
                for (b, r) in rows.iter().enumerate() {
                    let factor = scaled.map_or(R::ONE, |(c, _)| c[p0 + b] + c[p0 + b]);
                    for i in 0..3 {
                        for j in 0..3 {
                            vir[i][j] += factor * r[i][j];
                        }
                    }
                }
            }
            // The terms in 1/V: the cell mean of the potential and the screened `G = 0` term.
            for b in 0..nb {
                let cross = match &other {
                    Some((py, (_, ey))) => half * (ex[b] * py.means[b] + ey[b] * px.means[b]),
                    None => scaled.map_or(R::ZERO, |(c, _)| c[p0 + b]) * ex[b] * px.means[b],
                };
                for i in 0..3 {
                    vir[i][i] += cross;
                }
                if let Some(w) = self.omega {
                    let qx = self.model_charge(&px.moments[b]);
                    let qy = match &other {
                        Some((py, _)) => self.model_charge(&py.moments[b]),
                        None => scaled.map_or(R::ZERO, |(c, _)| c[p0 + b]) * qx,
                    };
                    let term = self.zero_strain(w) * qx * qy;
                    for i in 0..3 {
                        vir[i][i] += term;
                    }
                }
            }
        }
        if let Some(set) = self.long_set(None) {
            let long = self.long_virial(grid, &set, (x, None), (y, None), None);
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] -= long[i][j];
                }
            }
        }
        vir
    }

    /// The mean of the Hartree map and its adjoint (the potential of the exact route) of every
    /// row of `rho`.
    pub fn mean_potential_many(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &DMatrix<R>,
    ) -> Result<DMatrix<R>> {
        // One pass over the points for both maps, a batch at a time.
        let (v, u) = self.maps_many(grid, rho, None, (true, true), 1)?;
        let half = R::constant(0.5);
        Ok((v + u) * half)
    }
}
