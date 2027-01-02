//! The localized density fit (RI-LVL) of the two-electron integrals of an atom-centered
//! all-electron molecule. The pair density `chi_mu chi_nu` of orbitals on the atoms `A` and `B` is
//! fitted by the auxiliary functions on `A` and `B` only, in the Coulomb metric of that set:
//! `C_mu_nu = (mu nu|P)_{P in AB} (V_AB^-1)`, and the integrals are
//! `(mu nu|kappa lambda) ~ sum_PQ C^P_{mu nu} V_PQ C^Q_{kappa lambda}` with the full metric `V` in
//! the middle ([`super::ri`] fits with every auxiliary function instead). The three-center
//! integrals of a pair of atoms are quadratures over the points inside both atoms' orbital
//! walls, so a pair of atoms farther apart than the walls costs nothing, and the others only the
//! points where both orbitals live: this is exact, it drops no point where the pair density is
//! nonzero. The factors `B = C V^{1/2}` stand where the Cholesky vectors stand
//! ([`Eri::Cholesky`], rotated to the orthonormal orbitals), so every exchange consumer reads
//! them as before. The energy path holds no array of the size `naux x points`: one pass over
//! chunks of the grid evaluates each auxiliary function once and accumulates the metric and the
//! three-center integrals of every block at the same time, the metric is factored by Cholesky
//! (the eigenvectors above the floor when it has a near-null direction), and the factors are
//! rotated to the orthonormal orbitals a chunk at a time from the per-block products (peak memory
//! 0.2 to 1.8 GB from ethane to hexane in a minimal basis); the gradient sweeps the grid in
//! chunks the same way.
//!
//! The nuclear gradient of the energy `E = (c/2) sum_ab C^_ab V C^_ab` (`C^` the fit coefficients
//! of the occupied pairs, `c = -fraction * spin_weight`) differentiates the local solve:
//! `dE = c sum_{mu nu} Y_{mu nu} d(mu nu|P) + (c/2) sum_PQ dV_PQ Z_PQ`, with `Y = V_AB^-1 G` on the
//! local set (`G` the AO transform of `V C^`) and `Z = S - Y^T C - C^T Y` (`S = C^^T C^`); the
//! quadrature derivatives are those of [`super::ri_gradient`], whose sweep is reused.
use super::{
    engine::Engine,
    ri::{
        at_points, auxiliary, cholesky_upper, inverse_upper, short_range_auxiliary, symmetrized,
        POINT_CHUNK,
    },
    ri_gradient::{
        atomic_leaves, compensated_residual, eigen_root_derivative, finish, grid_geometry,
        pair_sweep, spinor_images, upper_half_diagonal,
    },
};
use crate::{integrals::Eri, invalid, real::MolecularReal};
use mandacaru_basis::{auxiliary::AuxiliaryBasis, Basis, Orbital, Radial};
use mandacaru_math::{gemm::real_product, linalg::real_eigen, Context, Result};
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::sync::Arc;

/// The fit factors rotated to the orthonormal orbitals at once.
const FACTOR_CHUNK: usize = 16;

/// The radius beyond which an orbital radial function is exactly zero (`INFINITY` for a function
/// that has no wall).
fn support(radial: &Radial) -> f64 {
    match radial {
        Radial::Numerical(table) => table.radius(),
        Radial::Tabulated(table) => table.knots.as_slice().last().copied().unwrap_or(0.),
        _ => f64::INFINITY,
    }
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// The pairs of orbitals of one pair of atoms: the lower triangle for a single atom, every
/// combination for two.
fn pair_list(first: &[usize], second: &[usize], same: bool) -> Vec<(usize, usize)> {
    if same {
        first
            .iter()
            .enumerate()
            .flat_map(|(i, &mu)| first[..=i].iter().map(move |&nu| (mu, nu)))
            .collect()
    } else {
        first
            .iter()
            .flat_map(|&mu| second.iter().map(move |&nu| (mu, nu)))
            .collect()
    }
}

/// The inverse of a symmetric positive matrix on the eigenvectors above the floor of the scalar.
fn pseudo_inverse<R: MolecularReal>(matrix: DMatrix<R>) -> Result<DMatrix<R>> {
    let n = matrix.nrows();
    let (values, vectors) = real_eigen(matrix)?;
    let top = values.last().copied().unwrap_or(R::ZERO);
    if top <= R::ZERO {
        return Err(invalid(
            "the Coulomb metric of a local set of auxiliary functions is not positive",
        ));
    }
    // The two sets of a pair are each orthonormal in their own metric, so the pair metric is
    // `1 +- X` with the cross coupling `X` close to one for atoms near each other: its
    // conditioning is the rounding of the scalar times the sampling cutoff of the scalar.
    let cutoff = if R::SAMPLING_CUTOFF > R::OVERLAP_FLOOR {
        R::SAMPLING_CUTOFF
    } else {
        R::OVERLAP_FLOOR
    };
    let floor = top * cutoff;
    let mut scaled = vectors.clone();
    for k in 0..n {
        let factor = if values[k] > floor {
            R::ONE / values[k]
        } else {
            R::ZERO
        };
        scaled.column_mut(k).scale_mut(factor);
    }
    Ok(real_product(&scaled, &vectors.transpose()))
}

/// The solution `x V_AB = b` of one local set from the pseudo-inverse of its metric, the rows of
/// `b` over the functions `aux`. In float32 the product alone is off by the condition of the set's
/// metric: two corrections by a residual formed with error-free products bring `x` to the solution
/// of the float32 data, as for the whole fit ([`super::ri_gradient`]).
fn local_solve<R: MolecularReal>(
    b: &DMatrix<R>,
    metric: &DMatrix<R>,
    aux: &[usize],
    inverse: &DMatrix<R>,
) -> DMatrix<R> {
    let mut x = real_product(b, inverse);
    if std::mem::size_of::<R>() == 4 {
        let local = DMatrix::from_fn(aux.len(), aux.len(), |i, j| metric[(aux[i], aux[j])]);
        for _ in 0..2 {
            let residual = compensated_residual(b, &x, &local);
            x += real_product(&residual, inverse);
        }
    }
    x
}

/// Key for caching the zero-range `Local<R>` RI-LVL fit on `Engine::factors`.
const LOCAL_FIT_KEY: u64 = u64::MAX - 2;

/// One pair of atoms `A <= B` whose orbitals overlap.
pub(crate) struct Block<R: MolecularReal> {
    /// The pairs `(mu, nu)` of orbital indices.
    pub(crate) pairs: Vec<(usize, usize)>,
    /// The auxiliary functions on `A` and `B`.
    pub(crate) aux: Vec<usize>,
    /// The grid points inside the walls of both atoms, ascending.
    points: Vec<usize>,
    /// `V_AB^-1`.
    inverse: DMatrix<R>,
    /// The fit coefficients `C = (mu nu|P) V_AB^-1`, `pairs x aux`.
    pub(crate) coefficient: DMatrix<R>,
}

/// The local fit of a molecule: the auxiliary functions, the metric, and the blocks. The
/// potentials of the auxiliary functions are never held on the whole grid: one pass over chunks
/// of the grid evaluates each function once and accumulates the metric and the three-center
/// integrals of every block.
pub(crate) struct Local<R: MolecularReal> {
    pub densities: Vec<Orbital>,
    pub potentials: Vec<Orbital>,
    pub metric: DMatrix<R>,
    pub(crate) blocks: Vec<Block<R>>,
    nao: usize,
}

impl<R: MolecularReal> Local<R> {
    /// Build or reuse the cached `omega = 0` RI-LVL local fit on `engine`.
    pub(crate) fn cached(
        ctx: &Context,
        engine: &Engine<R>,
        basis: &Basis,
    ) -> Result<std::sync::Arc<Self>> {
        let held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, any)) = held.iter().find(|(key, _)| *key == LOCAL_FIT_KEY) {
            if let Ok(found) = any.clone().downcast::<Self>() {
                return Ok(found);
            }
        }
        drop(held);
        let built = std::sync::Arc::new(Self::build(ctx, engine, basis, 0.)?);
        let mut held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
        held.push((LOCAL_FIT_KEY, built.clone()));
        Ok(built)
    }

    pub(crate) fn build(
        ctx: &Context,
        engine: &Engine<R>,
        basis: &Basis,
        omega: f64,
    ) -> Result<Self> {
        let aux: Arc<AuxiliaryBasis> = if omega > 0. {
            short_range_auxiliary(engine, ctx, basis, omega)?
        } else {
            auxiliary(engine, ctx, basis)?
        };
        let (densities, potentials) = aux.orbitals(&engine.grid.centers)?;
        let n = engine.grid.len();
        let naux = potentials.len();
        let nao = basis.orbitals.len();
        let centers = &engine.grid.centers;
        let atoms = centers.len();
        let mut orbitals_of = vec![vec![]; atoms];
        let mut radius = vec![0.0f64; atoms];
        for (index, orbital) in basis.orbitals.iter().enumerate() {
            orbitals_of[orbital.atom].push(index);
            radius[orbital.atom] = radius[orbital.atom].max(support(&orbital.radial));
        }
        let mut aux_of = vec![vec![]; atoms];
        for (index, p) in potentials.iter().enumerate() {
            aux_of[p.atom].push(index);
        }
        let atom_pairs: Vec<(usize, usize)> = (0..atoms)
            .flat_map(|a| (a..atoms).map(move |b| (a, b)))
            .filter(|&(a, b)| distance(centers[a], centers[b]) < radius[a] + radius[b])
            .filter(|&(a, b)| !orbitals_of[a].is_empty() && !orbitals_of[b].is_empty())
            .collect();
        let mut blocks: Vec<Block<R>> = atom_pairs
            .par_iter()
            .filter_map(|&(a, b)| {
                let points: Vec<usize> = (0..n)
                    .filter(|&g| {
                        let point = engine.grid.points[g];
                        distance(point, centers[a]) < radius[a]
                            && distance(point, centers[b]) < radius[b]
                    })
                    .collect();
                let mut set = aux_of[a].clone();
                if b != a {
                    set.extend(aux_of[b].iter().copied());
                }
                if points.is_empty() || set.is_empty() {
                    return None;
                }
                let pairs = pair_list(&orbitals_of[a], &orbitals_of[b], a == b);
                Some(Block {
                    coefficient: DMatrix::zeros(pairs.len(), set.len()),
                    pairs,
                    aux: set,
                    points,
                    inverse: DMatrix::zeros(0, 0),
                })
            })
            .collect();
        let stored: usize = blocks.iter().map(|b| b.pairs.len() * b.aux.len()).sum();
        let widest = blocks.iter().map(|b| b.pairs.len()).max().unwrap_or(0);
        let _memory = ctx.reserve(
            (2 * naux * POINT_CHUNK + naux * naux + nao * n + 2 * stored + widest * POINT_CHUNK)
                * std::mem::size_of::<R>(),
        )?;
        // One pass over the grid: `V_PQ = int rho_P v_Q` and, for every block, the three-center
        // integrals `(mu nu|P)` of its pairs and functions over its own points.
        let mut raw = DMatrix::<R>::zeros(naux, naux);
        for first in (0..n).step_by(POINT_CHUNK) {
            let last = (first + POINT_CHUNK).min(n);
            let points = &engine.grid.points[first..last];
            let rho = at_points::<R>(&densities, points);
            let mut v = at_points::<R>(&potentials, points);
            for (g, mut column) in v.column_iter_mut().enumerate() {
                column *= engine.grid.weight[first + g];
            }
            raw += real_product(&rho, &v.transpose());
            blocks.par_iter_mut().for_each(|block| {
                let lo = block.points.partition_point(|&g| g < first);
                let hi = block.points.partition_point(|&g| g < last);
                if lo == hi {
                    return;
                }
                let mut pair_density = DMatrix::<R>::zeros(block.pairs.len(), hi - lo);
                for (column, &g) in block.points[lo..hi].iter().enumerate() {
                    let values = engine.phi().column(g);
                    for (slot, &(mu, nu)) in
                        pair_density.column_mut(column).iter_mut().zip(&block.pairs)
                    {
                        *slot = values[mu] * values[nu];
                    }
                }
                let field = DMatrix::from_fn(hi - lo, block.aux.len(), |c, i| {
                    v[(block.aux[i], block.points[lo + c] - first)]
                });
                block.coefficient += real_product(&pair_density, &field);
            });
        }
        let metric = symmetrized(raw);
        blocks.par_iter_mut().try_for_each(|block| -> Result<()> {
            let local = DMatrix::from_fn(block.aux.len(), block.aux.len(), |i, j| {
                metric[(block.aux[i], block.aux[j])]
            });
            block.inverse = pseudo_inverse(local)?;
            block.coefficient =
                local_solve(&block.coefficient, &metric, &block.aux, &block.inverse);
            Ok(())
        })?;
        Ok(Self {
            densities,
            potentials,
            metric,
            blocks,
            nao,
        })
    }

    pub(crate) fn naux(&self) -> usize {
        self.potentials.len()
    }

    /// The coefficients scattered into `nao^2 x naux` (column `P` the symmetric matrix of the
    /// pair coefficients on the auxiliary function `P`).
    fn dense(&self) -> DMatrix<R> {
        let nao = self.nao;
        let mut out = DMatrix::<R>::zeros(nao * nao, self.naux());
        for block in &self.blocks {
            for (row, &(mu, nu)) in block.pairs.iter().enumerate() {
                for (col, &p) in block.aux.iter().enumerate() {
                    let value = block.coefficient[(row, col)];
                    out[(mu * nao + nu, p)] = value;
                    out[(nu * nao + mu, p)] = value;
                }
            }
        }
        out
    }
}

/// The matrix of column `p` of a `nao^2 x naux` array.
fn unpack<R: MolecularReal>(array: &DMatrix<R>, p: usize, nao: usize) -> DMatrix<R> {
    DMatrix::from_column_slice(nao, nao, array.column(p).as_slice())
}

/// The density-fit factors of the localized fit of the orthonormal orbitals `c^T phi`, as
/// [`Eri::Cholesky`] vectors with the rotated metric roots as columns. `omega > 0` is the
/// short-range interaction.
pub(crate) fn local_eri<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    c: &DMatrix<R>,
    omega: f64,
) -> Result<Eri<R>> {
    let _stage = ctx.stage("exact-exchange factors (localized density fit)");
    let local = Local::<R>::build(ctx, engine, basis, omega)?;
    let nao = local.nao;
    // `V = L L^T` (the Cholesky factor, or the eigenvectors times the square roots of the
    // eigenvalues above the floor when the metric has a near-null direction): the columns `L_k`
    // give `sum_k B_k B_k = C V C`.
    let (root, _) = metric_root(&local.metric)?;
    let rank = root.ncols();
    // The products of each block, `pairs x rank` (a block holds only the pairs of its two atoms,
    // so a pair of atoms beyond the walls holds nothing), instead of a dense `nao^2 x rank` array.
    let products: Vec<DMatrix<R>> = local
        .blocks
        .iter()
        .map(|block| {
            let rows = DMatrix::from_fn(block.aux.len(), rank, |i, k| root[(block.aux[i], k)]);
            real_product(&block.coefficient, &rows)
        })
        .collect();
    let m = c.ncols();
    let npair = m * (m + 1) / 2;
    let stored: usize = local.blocks.iter().map(|b| b.pairs.len()).sum();
    let _memory = ctx.reserve(
        (stored * rank + npair * rank + FACTOR_CHUNK * (2 * nao * nao + m * m))
            * std::mem::size_of::<R>(),
    )?;
    let ct = c.transpose();
    let mut factors = ctx.allocate::<R>(npair * rank)?;
    // The factors are rotated to the orthonormal orbitals a chunk at a time.
    for first in (0..rank).step_by(FACTOR_CHUNK) {
        let last = (first + FACTOR_CHUNK).min(rank);
        let rotated: Vec<DMatrix<R>> = (first..last)
            .into_par_iter()
            .map(|k| {
                let mut x = DMatrix::<R>::zeros(nao, nao);
                for (block, product) in local.blocks.iter().zip(products.iter()) {
                    for (row, (mu, nu)) in block.pairs.iter().copied().enumerate() {
                        let value = product[(row, k)];
                        x[(mu, nu)] = value;
                        x[(nu, mu)] = value;
                    }
                }
                real_product(&real_product(&ct, &x), c)
            })
            .collect();
        for p in 0..m {
            for q in 0..=p {
                let row = p * (p + 1) / 2 + q;
                for (k, y) in (first..last).zip(rotated.iter()) {
                    factors.as_mut_slice()[row * rank + k] = y[(p, q)];
                }
            }
        }
    }
    let pivots = ctx.allocate::<usize>(rank.max(1))?;
    Ok(Eri::Cholesky {
        m,
        rank,
        factors: R::into_samples(factors),
        residual: None,
        pivots,
    })
}

/// `Y = V_AB^-1 G` on the local set of each block, from `g` and into a `nao^2 x naux` array.
fn solve_blocks<R: MolecularReal>(local: &Local<R>, g: &DMatrix<R>) -> DMatrix<R> {
    let nao = local.nao;
    let mut y = DMatrix::<R>::zeros(nao * nao, local.naux());
    for block in &local.blocks {
        let rows = DMatrix::from_fn(block.pairs.len(), block.aux.len(), |r, c| {
            let (mu, nu) = block.pairs[r];
            g[(mu * nao + nu, block.aux[c])]
        });
        let solved = local_solve(&rows, &local.metric, &block.aux, &block.inverse);
        for (r, &(mu, nu)) in block.pairs.iter().enumerate() {
            for (c, &p) in block.aux.iter().enumerate() {
                y[(mu * nao + nu, p)] = solved[(r, c)];
                y[(nu * nao + mu, p)] = solved[(r, c)];
            }
        }
    }
    y
}

/// The rows `i >= j` of a `nao^2 x k` array of symmetric matrices.
fn lower_rows<R: MolecularReal>(full: &DMatrix<R>, nao: usize) -> DMatrix<R> {
    let pairs: Vec<(usize, usize)> = (0..nao)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    DMatrix::from_fn(pairs.len(), full.ncols(), |b, k| {
        full[(pairs[b].0 * nao + pairs[b].1, k)]
    })
}

/// The symmetric matrices `(weight, X)` as the columns of a `nao^2 x k` array.
fn full_rows<R: MolecularReal>(matrices: &[(R, DMatrix<R>)], nao: usize) -> DMatrix<R> {
    DMatrix::from_fn(nao * nao, matrices.len(), |row, k| {
        let (i, j) = (row / nao, row % nao);
        (matrices[k].1[(i, j)] + matrices[k].1[(j, i)]) * R::constant(0.5)
    })
}

fn local_memory<R: MolecularReal>(local: &Local<R>, columns: usize) -> usize {
    let (nao, naux) = (local.nao, local.naux());
    let npair = nao * (nao + 1) / 2;
    (6 * naux * POINT_CHUNK
        + 2 * npair * POINT_CHUNK
        + 5 * nao * nao * naux
        + 3 * columns * (nao * nao + naux)
        + 4 * naux * naux)
        * std::mem::size_of::<R>()
}

/// [`super::ri_gradient::fitted_coulomb_gradient`] of the localized fit: with
/// `h_k = C^T X_k` the fit coefficients of the form `k`, `E = sum_k lambda_k h_k^T V h_k / 2`,
/// differentiated through the local solves as the exchange is.
pub(super) fn local_coulomb_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    forms: &[(R, DMatrix<R>)],
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    let atoms = engine.grid.centers.len();
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    if forms.is_empty() {
        return Ok((pulay, grid_term));
    }
    let local = Local::<R>::build(ctx, engine, basis, omega)?;
    let nao = local.nao;
    let _memory = ctx.reserve(local_memory(&local, forms.len()))?;
    let dense = local.dense();
    let x = full_rows(forms, nao);
    let hat = real_product(&x.transpose(), &dense);
    let weigh = |a: &DMatrix<R>| {
        let mut out = a.clone();
        for (k, mut row) in out.row_iter_mut().enumerate() {
            row *= forms[k].0;
        }
        out
    };
    let image = weigh(&real_product(&hat, &local.metric));
    let y = solve_blocks(&local, &real_product(&x, &image));
    let s_hat = real_product(&hat.transpose(), &weigh(&hat));
    let yc = real_product(&y.transpose(), &dense);
    let s = yc.clone() + yc.transpose() - s_hat;
    pair_sweep(
        engine,
        basis,
        (&local.potentials, &local.densities),
        &grid_geometry(engine),
        &lower_rows(&y, nao),
        &s,
        R::ONE,
        (&mut pulay, &mut grid_term),
    );
    Ok((pulay, grid_term))
}

/// [`super::ri_gradient::fitted_leaf_gradient`] of the localized fit, whose factors are
/// `B = C G` with `G G^T = V` (the Cholesky factor, or the eigenvectors times the roots of their
/// eigenvalues), so both the local solves and the root of the metric are differentiated.
pub(super) fn local_leaf_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    lowdin: &DMatrix<R>,
    leaves: &DMatrix<R>,
) -> Result<(Vec<R>, Vec<R>)> {
    let atoms = engine.grid.centers.len();
    let local = Local::<R>::build(ctx, engine, basis, 0.)?;
    let nao = local.nao;
    let _memory = ctx.reserve(local_memory(&local, leaves.ncols()))?;
    let (root, cholesky) = metric_root(&local.metric)?;
    if leaves.ncols() != root.ncols() || leaves.nrows() != nao * nao {
        return Err(invalid(
            "the leaves must be m^2 x rank over the fit factors",
        ));
    }
    let dense = local.dense();
    let w = full_rows(&atomic_leaves(lowdin, leaves), nao);
    let y = solve_blocks(&local, &real_product(&w, &root.transpose()));
    // `<M, dG>` of the root, `M = C^T W`, as `<q, dV>`.
    let m = real_product(&dense.transpose(), &w);
    let q = if cholesky {
        // `dU = Phi(R^T dV R) U`, `R = U^-1`: `H = Phi(M^T U^T)` and `q = R H R^T`.
        let u = root.transpose();
        let r = inverse_upper(&u);
        let h = upper_half_diagonal(&real_product(&m.transpose(), &u.transpose()));
        real_product(&real_product(&r, &h), &r.transpose())
    } else {
        eigen_root_derivative(&local.metric, &m, R::constant(0.5))?
    };
    let yc = real_product(&y.transpose(), &dense);
    let s = yc.clone() + yc.transpose() - (&q + q.transpose());
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid = vec![R::ZERO; 3 * atoms];
    pair_sweep(
        engine,
        basis,
        (&local.potentials, &local.densities),
        &grid_geometry(engine),
        &lower_rows(&y, nao),
        &s,
        R::ONE,
        (&mut pulay, &mut grid),
    );
    Ok((pulay, grid))
}

/// Occupied-virtual 3-center MO tensor `B[(i * n_virt + a), Q]` (`(n_occ * n_virt) x rank`)
/// constructed directly from sparse two-atom RI-LVL fit coefficients `C_{mu nu}^P` and the
/// metric root `G` (`G G^T = V`), without forming dense `m(m+1)/2` pair factors.
pub(crate) fn local_ov_three_center<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    c_occ_ao: &DMatrix<R>,
    c_virt_ao: &DMatrix<R>,
) -> Result<DMatrix<R>> {
    let _stage = ctx.stage("RI-LVL occupied-virtual 3-center tensor");
    let local = Local::<R>::cached(ctx, engine, basis)?;
    let n_occ = c_occ_ao.ncols();
    let n_virt = c_virt_ao.ncols();
    let nov = n_occ * n_virt;
    let naux = local.metric.nrows();
    if nov == 0 {
        return Ok(DMatrix::zeros(0, 0));
    }
    let (root, _) = metric_root(&local.metric)?;
    // Accumulate `C_ov[(i, a), P] = sum_{blocks (mu, nu)} [c_occ(mu,i) c_virt(nu,a) + (mu!=nu) sym] C_{mu nu}^P`.
    let per_block: Vec<(Vec<usize>, DMatrix<R>)> = local
        .blocks
        .par_iter()
        .map(|block| {
            let np = block.pairs.len();
            let mut ov_pair = DMatrix::<R>::zeros(nov, np);
            for (p_idx, &(mu, nu)) in block.pairs.iter().enumerate() {
                let mut col = ov_pair.column_mut(p_idx);
                if mu == nu {
                    for i in 0..n_occ {
                        let oi = c_occ_ao[(mu, i)];
                        let base = i * n_virt;
                        for a in 0..n_virt {
                            col[base + a] = oi * c_virt_ao[(mu, a)];
                        }
                    }
                } else {
                    for i in 0..n_occ {
                        let o_mu = c_occ_ao[(mu, i)];
                        let o_nu = c_occ_ao[(nu, i)];
                        let base = i * n_virt;
                        for a in 0..n_virt {
                            col[base + a] = o_mu * c_virt_ao[(nu, a)] + o_nu * c_virt_ao[(mu, a)];
                        }
                    }
                }
            }
            (
                block.aux.clone(),
                real_product(&ov_pair, &block.coefficient),
            )
        })
        .collect();
    let mut c_ov = DMatrix::<R>::zeros(nov, naux);
    for (aux_idx, contrib) in per_block {
        for (local_col, &p) in aux_idx.iter().enumerate() {
            let mut dst = c_ov.column_mut(p);
            dst += contrib.column(local_col);
        }
    }
    Ok(real_product(&c_ov, &root))
}

/// The root `G` of the metric (`G G^T = V`) that the factors of the localized fit take, and
/// whether it is the Cholesky factor.
fn metric_root<R: MolecularReal>(metric: &DMatrix<R>) -> Result<(DMatrix<R>, bool)> {
    if let Some(u) = cholesky_upper(metric) {
        return Ok((u.transpose(), true));
    }
    let naux = metric.nrows();
    let (values, vectors) = real_eigen(metric.clone())?;
    let top = values.last().copied().unwrap_or(R::ZERO);
    if top <= R::ZERO {
        return Err(invalid(
            "the Coulomb metric of the auxiliary basis is not positive",
        ));
    }
    let floor = top * R::OVERLAP_FLOOR;
    let keep: Vec<usize> = (0..naux).filter(|&k| values[k] > floor).collect();
    Ok((
        DMatrix::from_fn(naux, keep.len(), |p, k| {
            vectors[(p, keep[k])] * values[keep[k]].root()
        }),
        false,
    ))
}

/// [`super::ri_gradient::fitted_spinor_exchange_gradient`] of the localized fit: the spinor's
/// images of the local fit coefficients, solved on each local set.
pub(super) fn local_spinor_exchange_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    components: &[DMatrix<R>; 4],
    fraction: f64,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    let atoms = engine.grid.centers.len();
    let local = Local::<R>::build(ctx, engine, basis, omega)?;
    let nao = local.nao;
    let spinors = components[0].ncols();
    let _memory = ctx.reserve(local_memory(&local, spinors * spinors))?;
    let dense = local.dense();
    let (g, s_hat) = spinor_images(&dense, &local.metric, components);
    let y = solve_blocks(&local, &g);
    let yc = real_product(&y.transpose(), &dense);
    let s = yc.clone() + yc.transpose() - s_hat;
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    pair_sweep(
        engine,
        basis,
        (&local.potentials, &local.densities),
        &grid_geometry(engine),
        &lower_rows(&y, nao),
        &s,
        -R::constant(fraction),
        (&mut pulay, &mut grid_term),
    );
    Ok((pulay, grid_term))
}

/// The exchange terms of the gradient of the localized fit, `3 * atoms` values each, with the
/// arguments of [`super::ri_gradient::fitted_exchange_gradient`].
pub(crate) fn local_exchange_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    orbitals: &[DMatrix<R>],
    spin_weight: R,
    fraction: f64,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    let n = engine.grid.len();
    let atoms = engine.grid.centers.len();
    let local = Local::<R>::build(ctx, engine, basis, omega)?;
    let (nao, naux) = (local.nao, local.naux());
    let npair = nao * (nao + 1) / 2;
    let _memory = ctx.reserve(
        (6 * naux * POINT_CHUNK
            + 2 * npair * POINT_CHUNK
            + 3 * npair * naux
            + 4 * nao * nao * naux)
            * std::mem::size_of::<R>(),
    )?;
    let geometry = grid_geometry(engine);
    let dense = local.dense();
    let c0 = -R::constant(fraction) * spin_weight;
    let two = R::constant(2.);
    let identity = DMatrix::<R>::identity(nao, nao);
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    for x in orbitals {
        let k = x.ncols();
        if k == 0 {
            continue;
        }
        let xt = x.transpose();
        // The fit coefficients of the occupied pairs, `k^2 x naux`, and their metric image.
        let hat_columns: Vec<DMatrix<R>> = (0..naux)
            .into_par_iter()
            .map(|p| real_product(&real_product(&xt, &unpack(&dense, p, nao)), x))
            .collect();
        let hat = DMatrix::from_fn(k * k, naux, |row, p| hat_columns[p][(row % k, row / k)]);
        let image = real_product(&hat, &local.metric);
        // `G = x (V C^) x^T` back in the orbital pairs, and `Y = V_AB^-1 G` on each local set.
        let g_columns: Vec<DMatrix<R>> = (0..naux)
            .into_par_iter()
            .map(|p| {
                let f = DMatrix::from_fn(k, k, |a, b| image[(a + k * b, p)]);
                real_product(&real_product(x, &f), &xt)
            })
            .collect();
        let mut y = DMatrix::<R>::zeros(nao * nao, naux);
        for block in &local.blocks {
            let m = block.aux.len();
            let rows = DMatrix::from_fn(block.pairs.len(), m, |r, c| {
                let (mu, nu) = block.pairs[r];
                g_columns[block.aux[c]][(mu, nu)]
            });
            let solved = local_solve(&rows, &local.metric, &block.aux, &block.inverse);
            for (r, &(mu, nu)) in block.pairs.iter().enumerate() {
                for (c, &p) in block.aux.iter().enumerate() {
                    y[(mu * nao + nu, p)] = solved[(r, c)];
                    y[(nu * nao + mu, p)] = solved[(r, c)];
                }
            }
        }
        // `Z = S - Y^T C - C^T Y`; the sweep reads `-Z` where the full fit has `S`.
        let s_hat = real_product(&hat.transpose(), &hat);
        let yc = real_product(&y.transpose(), &dense);
        let z = &s_hat - &yc - yc.transpose();
        let s_eff = -z;
        // The pair sweep: the coefficients `Y` against the pair densities at the points, over
        // chunks of the grid (no array of the size `naux x points` is held).
        let chi = engine.phi();
        let pairs: Vec<(usize, usize)> = (0..nao)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .collect();
        let z_pairs = DMatrix::from_fn(npair, naux, |b, p| y[(pairs[b].0 * nao + pairs[b].1, p)]);
        let mut zm = z_pairs.clone();
        for (b, mut row) in zm.row_iter_mut().enumerate() {
            if pairs[b].0 != pairs[b].1 {
                row *= two;
            }
        }
        let zm_t = zm.transpose();
        for first in (0..n).step_by(POINT_CHUNK) {
            let count = POINT_CHUNK.min(n - first);
            let points = &engine.grid.points[first..first + count];
            let potential = at_points::<R>(&local.potentials, points);
            let density = at_points::<R>(&local.densities, points);
            let mut rho = DMatrix::<R>::zeros(npair, count);
            rho.as_mut_slice()
                .par_chunks_mut(npair)
                .enumerate()
                .for_each(|(g, column)| {
                    for (slot, &(i, j)) in column.iter_mut().zip(&pairs) {
                        *slot = chi[(i, first + g)] * chi[(j, first + g)];
                    }
                });
            let tilde = real_product(&zm_t, &rho);
            let field = real_product(&z_pairs, &potential);
            let mut t = DMatrix::<R>::zeros(nao, count);
            for (b, &(i, j)) in pairs.iter().enumerate() {
                for g in 0..count {
                    t[(i, g)] += field[(b, g)] * chi[(j, first + g)];
                    if i != j {
                        t[(j, g)] += field[(b, g)] * chi[(i, first + g)];
                    }
                }
            }
            let dphi_here: Vec<DMatrix<R>> = engine
                .dphi()
                .iter()
                .map(|d| d.columns(first, count).into_owned())
                .collect();
            finish(
                engine,
                basis,
                (local.potentials.as_slice(), local.densities.as_slice()),
                (&potential, &density),
                &geometry,
                (first, count),
                (&identity, dphi_here.as_slice()),
                (&s_eff, tilde, t),
                c0,
                (pulay.as_mut_slice(), grid_term.as_mut_slice()),
            );
        }
    }
    Ok((pulay, grid_term))
}
