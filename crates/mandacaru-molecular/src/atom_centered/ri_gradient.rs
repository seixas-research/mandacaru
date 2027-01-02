//! The nuclear gradient of the exact exchange of the density fit ([`super::ri`]). With the fitted
//! energy `E = (c/2) sum_ij sum_PQ (ij|P) (V^-1)_PQ (Q|ij)` of the occupied orbitals `chi_i`
//! (`c = -fraction * spin_weight`), the coefficients `z^P_ij = sum_Q (V^-1)_PQ (ij|Q)` make the
//! energy stationary in the fit, so only the explicit dependence remains:
//! `dE = c sum_ij sum_P z^P_ij d(ij|P) - (c/2) sum_PQ S_PQ dV_PQ` with `S = sum_ij z_ij z_ij^T`.
//! The integrals are quadratures of analytic functions at the grid's points, so the derivatives
//! are those of the orbitals (their centers move), of the auxiliary functions (their centers
//! move), of the points (they move with their atom) and of the cell weights of the partition,
//! exactly as for the Hartree energy in [`super::gradient`].
use super::{
    engine::Engine,
    partition::{pair_distances, weight_derivatives_with_kind},
    ri::{at_points, auxiliary, fit_root, short_range_auxiliary, streamed_metric},
};
use crate::real::MolecularReal;
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::{gemm::real_product, linalg::real_eigen, projection::Series, Context, Result};
use nalgebra::{ComplexField, DMatrix};
use rayon::prelude::*;

/// The grid points handled at once by the streamed sums of the gradient.
const POINT_CHUNK_GRID: usize = 2048;
/// The grid points per task of the gradient sweep.
const POINT_CHUNK: usize = 512;

/// The exchange terms of the gradient, `3 * atoms` values each (the orbital and auxiliary
/// motion, and the grid), with the arguments of [`super::exchange::exchange_gradient`].
pub(crate) fn fitted_exchange_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    orbitals: &[DMatrix<R>],
    spin_weight: R,
    fraction: f64,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    if basis
        .fit
        .as_ref()
        .is_some_and(|fit| fit.method == mandacaru_basis::auxiliary::FitMethod::Local)
    {
        return super::ri_local::local_exchange_gradient(
            ctx,
            engine,
            basis,
            orbitals,
            spin_weight,
            fraction,
            omega,
        );
    }
    let n = engine.grid.len();
    let atoms = engine.grid.centers.len();
    let aux = if omega > 0. {
        short_range_auxiliary(engine, ctx, basis, omega)?
    } else {
        auxiliary(engine, ctx, basis)?
    };
    let (densities, potentials) = aux.orbitals(&engine.grid.centers)?;
    let naux = potentials.len();
    let weights = &engine.grid.weight;
    let kmax = orbitals.iter().map(|x| x.ncols()).max().unwrap_or(0);
    let pair_max = kmax * (kmax + 1) / 2;
    // No array of the size `naux x points` is held: the pair sums and the fields of the sweep are
    // accumulated and consumed over chunks of the grid.
    let _memory = ctx.reserve(
        (3 * pair_max * naux
            + 6 * naux * POINT_CHUNK_GRID
            + 2 * pair_max * POINT_CHUNK_GRID
            + 4 * kmax * n)
            * std::mem::size_of::<R>(),
    )?;
    let metric = streamed_metric(engine, &densities, &potentials);
    let inverse = {
        let root = fit_root(metric.clone())?;
        &root * root.transpose()
    };
    let geometry = grid_geometry(engine);
    let c0 = -R::constant(fraction) * spin_weight;
    let two = R::constant(2.);
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    let chunks: Vec<(usize, usize)> = (0..n)
        .step_by(POINT_CHUNK_GRID)
        .map(|first| (first, POINT_CHUNK_GRID.min(n - first)))
        .collect();
    for x in orbitals {
        let k = x.ncols();
        if k == 0 {
            continue;
        }
        let xt = x.transpose();
        let chi = real_product(&xt, engine.phi());
        let dchi: Vec<DMatrix<R>> = (0..3)
            .map(|a| real_product(&xt, &engine.dphi()[a]))
            .collect();
        let pairs: Vec<(usize, usize)> =
            (0..k).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
        let npair = pairs.len();
        let pair_density = |first: usize, count: usize| -> DMatrix<R> {
            let mut rho = DMatrix::<R>::zeros(npair, count);
            rho.as_mut_slice()
                .par_chunks_mut(npair)
                .enumerate()
                .for_each(|(g, column)| {
                    for (slot, &(i, j)) in column.iter_mut().zip(&pairs) {
                        *slot = chi[(i, first + g)] * chi[(j, first + g)];
                    }
                });
            rho
        };
        // Pass 1: the three-center integrals of every pair, over chunks of the grid, then the fit
        // coefficients `z` and the metric term `S`.
        let mut three = DMatrix::<R>::zeros(npair, naux);
        for &(first, count) in &chunks {
            let points = &engine.grid.points[first..first + count];
            let mut v = at_points::<R>(&potentials, points);
            for (g, mut column) in v.column_iter_mut().enumerate() {
                column *= weights[first + g];
            }
            three += real_product(&pair_density(first, count), &v.transpose());
        }
        let mut z = real_product(&three, &inverse);
        // The metric of the auxiliary functions has a condition of 1e5: in float32 the solve of
        // `z V = three` alone is off by 1e-2, and the gradient is linear in that error. Two
        // corrections by a residual formed with error-free products bring `z` to the solution
        // of the float32 data.
        if std::mem::size_of::<R>() == 4 {
            for _ in 0..2 {
                let residual = compensated_residual(&three, &z, &metric);
                z += real_product(&residual, &inverse);
            }
        }
        drop(three);
        let mut zm = z.clone();
        for (b, &(i, j)) in pairs.iter().enumerate() {
            if i != j {
                let mut row = zm.row_mut(b);
                row *= two;
            }
        }
        let s = real_product(&z.transpose(), &zm);
        // Pass 2: the fields at the points of each chunk, consumed by the sweep of the chunk.
        for &(first, count) in &chunks {
            let points = &engine.grid.points[first..first + count];
            let potential = at_points::<R>(&potentials, points);
            let density = at_points::<R>(&densities, points);
            let rho = pair_density(first, count);
            let tilde = real_product(&zm.transpose(), &rho);
            let field = real_product(&z, &potential);
            let mut t = DMatrix::<R>::zeros(k, count);
            for (b, &(i, j)) in pairs.iter().enumerate() {
                for g in 0..count {
                    t[(i, g)] += field[(b, g)] * chi[(j, first + g)];
                    if i != j {
                        t[(j, g)] += field[(b, g)] * chi[(i, first + g)];
                    }
                }
            }
            let dchi_here: Vec<DMatrix<R>> = dchi
                .iter()
                .map(|d| d.columns(first, count).into_owned())
                .collect();
            finish(
                engine,
                basis,
                (potentials.as_slice(), densities.as_slice()),
                (&potential, &density),
                &geometry,
                (first, count),
                (x, dchi_here.as_slice()),
                (&s, tilde, t),
                c0,
                (pulay.as_mut_slice(), grid_term.as_mut_slice()),
            );
        }
    }
    Ok((pulay, grid_term))
}

/// What the exact exchange of a spinor determinant takes from the fit coefficients `dense`
/// (`nao^2 x naux`, symmetric per column): `G = dE/dC / c0` (`nao^2 x naux`) and
/// `S_PQ = sum_ab Re(C^P*_ab C^Q_ab)` of the occupied pairs `rho_ab = sum_s conj(x^s_a) x^s_b`,
/// with `E = (c0/2) sum_ab rho_ab* V rho_ab`. `components` holds the occupied spinors over the raw
/// atomic orbitals as `[Re up, Re down, Im up, Im down]`.
pub(super) fn spinor_images<R: MolecularReal>(
    dense: &DMatrix<R>,
    metric: &DMatrix<R>,
    components: &[DMatrix<R>; 4],
) -> (DMatrix<R>, DMatrix<R>) {
    let (naux, nao, n) = (dense.ncols(), components[0].nrows(), components[0].ncols());
    let [au, ad, bu, bd] = components;
    // The real and the imaginary part of the pair coefficients, `n^2 x naux`.
    let pairs: Vec<(DMatrix<R>, DMatrix<R>)> = (0..naux)
        .into_par_iter()
        .map(|p| {
            let d = DMatrix::from_column_slice(nao, nao, dense.column(p).as_slice());
            let images: Vec<DMatrix<R>> = components.iter().map(|x| real_product(&d, x)).collect();
            let mut re = au.transpose() * &images[0];
            for (x, image) in [(ad, &images[1]), (bu, &images[2]), (bd, &images[3])] {
                re += x.transpose() * image;
            }
            let cross = au.transpose() * &images[2] + ad.transpose() * &images[3];
            let im = &cross - cross.transpose();
            (re, im)
        })
        .collect();
    let re = DMatrix::from_fn(n * n, naux, |row, p| pairs[p].0[(row % n, row / n)]);
    let im = DMatrix::from_fn(n * n, naux, |row, p| pairs[p].1[(row % n, row / n)]);
    let s = real_product(&re.transpose(), &re) + real_product(&im.transpose(), &im);
    let (re_image, im_image) = (real_product(&re, metric), real_product(&im, metric));
    let columns: Vec<DMatrix<R>> = (0..naux)
        .into_par_iter()
        .map(|p| {
            let f = DMatrix::from_column_slice(n, n, re_image.column(p).as_slice());
            let h = DMatrix::from_column_slice(n, n, im_image.column(p).as_slice());
            let mut g = DMatrix::<R>::zeros(nao, nao);
            for x in components {
                g += real_product(&real_product(x, &f), &x.transpose());
            }
            for (a, b) in [(au, bu), (ad, bd)] {
                let part = real_product(&real_product(a, &h), &b.transpose());
                g += &part + part.transpose();
            }
            g
        })
        .collect();
    let g = DMatrix::from_fn(nao * nao, naux, |row, p| columns[p][(row / nao, row % nao)]);
    (g, s)
}

/// The exchange terms of the gradient of a spinor determinant of fitted integrals, `3 * atoms`
/// values each: [`fitted_exchange_gradient`] with complex two-component orbitals, `components` as
/// in [`spinor_images`].
pub(crate) fn fitted_spinor_exchange_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    components: &[DMatrix<R>; 4],
    fraction: f64,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    if is_local(basis) {
        return super::ri_local::local_spinor_exchange_gradient(
            ctx, engine, basis, components, fraction, omega,
        );
    }
    let atoms = engine.grid.centers.len();
    let aux = if omega > 0. {
        short_range_auxiliary(engine, ctx, basis, omega)?
    } else {
        auxiliary(engine, ctx, basis)?
    };
    let (densities, potentials) = aux.orbitals(&engine.grid.centers)?;
    let (naux, nao) = (potentials.len(), basis.orbitals.len());
    let (npair, spinors) = (nao * (nao + 1) / 2, components[0].ncols());
    let _memory = ctx.reserve(
        (3 * npair * naux
            + 3 * nao * nao * naux
            + 4 * spinors * spinors * naux
            + 6 * naux * POINT_CHUNK_GRID
            + 2 * npair * POINT_CHUNK_GRID)
            * std::mem::size_of::<R>(),
    )?;
    let metric = streamed_metric(engine, &densities, &potentials);
    let root = fit_root(metric.clone())?;
    let inverse = &root * root.transpose();
    // `x V = b`, corrected in float32 as in [`fitted_coulomb_gradient`].
    let solve = |b: &DMatrix<R>| {
        let mut x = real_product(b, &inverse);
        if std::mem::size_of::<R>() == 4 {
            for _ in 0..2 {
                let residual = compensated_residual(b, &x, &metric);
                x += real_product(&residual, &inverse);
            }
        }
        x
    };
    let fit = solve(&three_center(engine, &potentials, nao));
    let row = |mu: usize, nu: usize| {
        let (i, j) = (mu.max(nu), mu.min(nu));
        i * (i + 1) / 2 + j
    };
    let dense = DMatrix::from_fn(nao * nao, naux, |r, p| fit[(row(r / nao, r % nao), p)]);
    let (g, s_hat) = spinor_images(&dense, &metric, components);
    let mut g_pairs = DMatrix::<R>::zeros(npair, naux);
    for i in 0..nao {
        for j in 0..=i {
            g_pairs.row_mut(row(i, j)).copy_from(&g.row(i * nao + j));
        }
    }
    let y = solve(&g_pairs);
    let weighted = doubled(&fit, nao);
    let yc = real_product(&y.transpose(), &weighted);
    let s = yc.clone() + yc.transpose() - s_hat;
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    pair_sweep(
        engine,
        basis,
        (&potentials, &densities),
        &grid_geometry(engine),
        &y,
        &s,
        -R::constant(fraction),
        (&mut pulay, &mut grid_term),
    );
    Ok((pulay, grid_term))
}

/// The sweep of the whole grid for the coefficients `y` of the derivatives of the three-center
/// integrals over the orbital pairs `i >= j` (`pairs x naux`) and the matrix `s` of the metric
/// term, so that `dE = c0 sum_ij y_ij d(ij|P) - (c0/2) sum_PQ s_PQ dV_PQ` (sums over every
/// ordered pair; [`finish`] per chunk of points, no `naux x points` array).
#[allow(clippy::too_many_arguments)]
pub(super) fn pair_sweep<R: MolecularReal>(
    engine: &Engine<R>,
    basis: &Basis,
    (potentials, densities): (&[mandacaru_basis::Orbital], &[mandacaru_basis::Orbital]),
    geometry: &GridGeometry<R>,
    y: &DMatrix<R>,
    s: &DMatrix<R>,
    c0: R,
    (pulay, grid_term): (&mut [R], &mut [R]),
) {
    let (nao, n) = (basis.orbitals.len(), engine.grid.len());
    let chi = engine.phi();
    let identity = DMatrix::<R>::identity(nao, nao);
    let pairs: Vec<(usize, usize)> = (0..nao)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    let npair = pairs.len();
    let two = R::constant(2.);
    let mut zm = y.clone();
    for (b, mut row) in zm.row_iter_mut().enumerate() {
        if pairs[b].0 != pairs[b].1 {
            row *= two;
        }
    }
    let zm_t = zm.transpose();
    for first in (0..n).step_by(POINT_CHUNK_GRID) {
        let count = POINT_CHUNK_GRID.min(n - first);
        let points = &engine.grid.points[first..first + count];
        let potential = at_points::<R>(potentials, points);
        let density = at_points::<R>(densities, points);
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
        let field = real_product(y, &potential);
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
            (potentials, densities),
            (&potential, &density),
            geometry,
            (first, count),
            (&identity, dphi_here.as_slice()),
            (s, tilde, t),
            c0,
            (&mut *pulay, &mut *grid_term),
        );
    }
}

/// The three-center integrals `(ij|P)` of the atomic orbital pairs `i >= j` (`pairs x naux`), over
/// chunks of the grid.
fn three_center<R: MolecularReal>(
    engine: &Engine<R>,
    potentials: &[mandacaru_basis::Orbital],
    nao: usize,
) -> DMatrix<R> {
    let n = engine.grid.len();
    let pairs: Vec<(usize, usize)> = (0..nao)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    let mut three = DMatrix::<R>::zeros(pairs.len(), potentials.len());
    for first in (0..n).step_by(POINT_CHUNK_GRID) {
        let count = POINT_CHUNK_GRID.min(n - first);
        let mut v = at_points::<R>(potentials, &engine.grid.points[first..first + count]);
        for (g, mut column) in v.column_iter_mut().enumerate() {
            column *= engine.grid.weight[first + g];
        }
        let mut rho = DMatrix::<R>::zeros(pairs.len(), count);
        rho.as_mut_slice()
            .par_chunks_mut(pairs.len())
            .enumerate()
            .for_each(|(g, column)| {
                for (slot, &(i, j)) in column.iter_mut().zip(&pairs) {
                    *slot = engine.phi()[(i, first + g)] * engine.phi()[(j, first + g)];
                }
            });
        three += real_product(&rho, &v.transpose());
    }
    three
}

/// The pairs `i >= j` of symmetric `nao x nao` matrices as the columns of a `pairs x k` array.
pub(super) fn pack_pairs<R: MolecularReal>(matrices: &[(R, DMatrix<R>)], nao: usize) -> DMatrix<R> {
    let pairs: Vec<(usize, usize)> = (0..nao)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    DMatrix::from_fn(pairs.len(), matrices.len(), |b, k| {
        let (i, j) = pairs[b];
        (matrices[k].1[(i, j)] + matrices[k].1[(j, i)]) * R::constant(0.5)
    })
}

/// `packed` ([`pack_pairs`]) with the off-diagonal pairs doubled: its transpose times a
/// `pairs x naux` array is the sum over every ordered pair.
fn doubled<R: MolecularReal>(packed: &DMatrix<R>, nao: usize) -> DMatrix<R> {
    let diagonal: Vec<bool> = (0..nao)
        .flat_map(|i| (0..=i).map(move |j| i == j))
        .collect();
    let mut out = packed.clone();
    for (b, mut row) in out.row_iter_mut().enumerate() {
        if !diagonal[b] {
            row *= R::constant(2.);
        }
    }
    out
}

/// The derivative (`3 * atoms` values each: the orbital and auxiliary motion, and the grid) of the
/// fitted Coulomb forms `E = sum_k lambda_k (X_k|X_k)_fit / 2` of fixed symmetric raw atomic
/// orbital matrices `X_k`, the two-electron energy of a density-fitted model
/// (`(ab|cd) ~ sum_PQ (ab|P) (V^-1)_PQ (Q|cd)`, [`super::ri_local`] for the localized fit).
pub(crate) fn fitted_coulomb_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    forms: &[(R, DMatrix<R>)],
) -> Result<(Vec<R>, Vec<R>)> {
    screened_coulomb_gradient(ctx, engine, basis, forms, 0.)
}

/// [`fitted_coulomb_gradient`] of the fit of the short-range `erfc(omega r) / r` (the Coulomb
/// kernel at `omega = 0`), the integrals a screened exchange's forms are read from.
pub(crate) fn screened_coulomb_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    forms: &[(R, DMatrix<R>)],
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    if is_local(basis) {
        return super::ri_local::local_coulomb_gradient(ctx, engine, basis, forms, omega);
    }
    let atoms = engine.grid.centers.len();
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    if forms.is_empty() {
        return Ok((pulay, grid_term));
    }
    let aux = if omega > 0. {
        short_range_auxiliary(engine, ctx, basis, omega)?
    } else {
        auxiliary(engine, ctx, basis)?
    };
    let (densities, potentials) = aux.orbitals(&engine.grid.centers)?;
    let (naux, nao) = (potentials.len(), basis.orbitals.len());
    let npair = nao * (nao + 1) / 2;
    let _memory = ctx.reserve(
        (3 * npair * naux
            + 4 * forms.len() * (npair + naux)
            + 6 * naux * POINT_CHUNK_GRID
            + 2 * npair * POINT_CHUNK_GRID)
            * std::mem::size_of::<R>(),
    )?;
    let metric = streamed_metric(engine, &densities, &potentials);
    let root = fit_root(metric.clone())?;
    let inverse = &root * root.transpose();
    let three = three_center(engine, &potentials, nao);
    let packed = pack_pairs(forms, nao);
    // `d_k,P = (X_k|P)` and `z_k = V^-1 d_k`, both `forms x naux`.
    let d = real_product(&doubled(&packed, nao).transpose(), &three);
    let mut z = real_product(&d, &inverse);
    // As in the exchange sweep: in float32 the solve alone is off by the metric's condition.
    if std::mem::size_of::<R>() == 4 {
        for _ in 0..2 {
            let residual = compensated_residual(&d, &z, &metric);
            z += real_product(&residual, &inverse);
        }
    }
    let mut weighted = z.clone();
    for (k, mut row) in weighted.row_iter_mut().enumerate() {
        row *= forms[k].0;
    }
    let y = real_product(&packed, &weighted);
    let s = real_product(&z.transpose(), &weighted);
    pair_sweep(
        engine,
        basis,
        (&potentials, &densities),
        &grid_geometry(engine),
        &y,
        &s,
        R::ONE,
        (&mut pulay, &mut grid_term),
    );
    Ok((pulay, grid_term))
}

fn is_local(basis: &Basis) -> bool {
    basis
        .fit
        .as_ref()
        .is_some_and(|fit| fit.method == mandacaru_basis::auxiliary::FitMethod::Local)
}

/// The derivative (`3 * atoms` values each: the orbital and auxiliary motion, and the grid) of
/// `sum_l <D_l, dB_l>` of the fit factors `B_l` of the orthonormal orbitals, at fixed symmetric
/// leaves `D_l` (`m^2 x rank`, column `l` row-major over the Lowdin frame `lowdin`): the
/// correction of a truncated double-factorized model, whose leaves are the fit factors, so that
/// the factors are differentiated, the root of the metric included. The orbitals are held at
/// their raw atomic-orbital coefficients, so there is no overlap term of the frame here.
pub(crate) fn fitted_leaf_gradient<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    lowdin: &DMatrix<R>,
    leaves: &DMatrix<R>,
) -> Result<(Vec<R>, Vec<R>)> {
    if is_local(basis) {
        return super::ri_local::local_leaf_gradient(ctx, engine, basis, lowdin, leaves);
    }
    let atoms = engine.grid.centers.len();
    let aux = auxiliary(engine, ctx, basis)?;
    let (densities, potentials) = aux.orbitals(&engine.grid.centers)?;
    let (naux, nao) = (potentials.len(), basis.orbitals.len());
    let npair = nao * (nao + 1) / 2;
    let _memory = ctx.reserve(
        (4 * npair * naux
            + 4 * naux * naux
            + 3 * leaves.ncols() * nao * nao
            + 6 * naux * POINT_CHUNK_GRID
            + 2 * npair * POINT_CHUNK_GRID)
            * std::mem::size_of::<R>(),
    )?;
    let metric = streamed_metric(engine, &densities, &potentials);
    let root = fit_root(metric.clone())?;
    let rank = root.ncols();
    if leaves.ncols() != rank || leaves.nrows() != nao * nao {
        return Err(crate::invalid(
            "the leaves must be m^2 x rank over the fit factors",
        ));
    }
    let three = three_center(engine, &potentials, nao);
    let atomic = atomic_leaves(lowdin, leaves);
    let packed = pack_pairs(&atomic, nao);
    // The three-center derivative: `y = W R^T`.
    let y = real_product(&packed, &root.transpose());
    // The derivative of the root `R` of `V^-1`: `M = T^T W` (all ordered pairs).
    let m = real_product(&three.transpose(), &doubled(&packed, nao));
    let s = root_derivative(&metric, &root, &m)?;
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid = vec![R::ZERO; 3 * atoms];
    pair_sweep(
        engine,
        basis,
        (&potentials, &densities),
        &grid_geometry(engine),
        &y,
        &s,
        R::ONE,
        (&mut pulay, &mut grid),
    );
    Ok((pulay, grid))
}

/// The leaves `W_l = L D_l L^T` over the raw atomic orbitals.
pub(super) fn atomic_leaves<R: MolecularReal>(
    lowdin: &DMatrix<R>,
    leaves: &DMatrix<R>,
) -> Vec<(R, DMatrix<R>)> {
    let m = lowdin.nrows();
    (0..leaves.ncols())
        .map(|l| {
            let d = DMatrix::from_fn(m, m, |i, j| leaves[(i * m + j, l)]);
            (R::ONE, lowdin * d * lowdin.transpose())
        })
        .collect()
}

/// The matrix `s` with `<M, dR> = -<s, dV> / 2` for the root `R` (`naux x rank`, `R R^T = V^-1`)
/// that [`fit_root`] takes of the metric `V`: `R = U^-1` of the Cholesky factor `V = U^T U`, or
/// the eigenvectors above the floor over the roots of their eigenvalues.
fn root_derivative<R: MolecularReal>(
    metric: &DMatrix<R>,
    root: &DMatrix<R>,
    m: &DMatrix<R>,
) -> Result<DMatrix<R>> {
    let half = R::constant(0.5);
    if super::ri::cholesky_upper(metric).is_some() {
        // `dU = Phi(R^T dV R) U` with `Phi` the upper triangle, its diagonal halved, and
        // `dR = -R dU R`: `<M, dR> = -<R H R^T, dV>`, `H = Phi(R^T M R^T U^T)`.
        let u = super::ri::cholesky_upper(metric)
            .ok_or_else(|| crate::invalid("the metric lost its Cholesky factor"))?;
        let a = real_product(
            &real_product(&real_product(&root.transpose(), m), &root.transpose()),
            &u.transpose(),
        );
        let h = upper_half_diagonal(&a);
        let q = real_product(&real_product(root, &h), &root.transpose());
        return Ok(&q + q.transpose());
    }
    Ok(eigen_root_derivative(metric, m, -half)? * R::constant(-2.))
}

/// The upper triangle of a square matrix, its diagonal halved.
pub(super) fn upper_half_diagonal<R: MolecularReal>(a: &DMatrix<R>) -> DMatrix<R> {
    let half = R::constant(0.5);
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Less => a[(i, j)],
        std::cmp::Ordering::Equal => a[(i, j)] * half,
        std::cmp::Ordering::Greater => R::ZERO,
    })
}

/// `sym(Q)` with `<M, dR> = <Q, dV>` for the eigenvector root `R_k = u_k lambda_k^power`
/// (`power` is `-1/2` for the inverse root, `1/2` for the root) over the eigenvalues
/// [`super::ri::inverse_root`] keeps, in the order it keeps them. Degenerate pairs take the
/// parallel-transport gauge (no rotation between them).
pub(super) fn eigen_root_derivative<R: MolecularReal>(
    metric: &DMatrix<R>,
    m: &DMatrix<R>,
    power: R,
) -> Result<DMatrix<R>> {
    let n = metric.nrows();
    let (values, vectors) = real_eigen(metric.clone())?;
    let top = values.last().copied().unwrap_or(R::ZERO);
    let floor = top * R::OVERLAP_FLOOR;
    let keep: Vec<usize> = (0..n).filter(|&k| values[k] > floor).collect();
    let overlaps = real_product(&vectors.transpose(), m);
    let mut q = DMatrix::<R>::zeros(n, n);
    for (column, &k) in keep.iter().enumerate() {
        let scale = values[k].powf(power);
        for j in 0..n {
            let coefficient = if j == k {
                power * scale / values[k] * overlaps[(k, column)]
            } else if (values[k] - values[j]).mag()
                > R::OVERLAP_DEGENERACY * values[k].mag().larger(values[j].mag())
            {
                overlaps[(j, column)] * scale / (values[k] - values[j])
            } else {
                continue;
            };
            for a in 0..n {
                for b in 0..n {
                    q[(a, b)] += coefficient * vectors[(a, j)] * vectors[(b, k)];
                }
            }
        }
    }
    Ok((&q + q.transpose()) * R::constant(0.5))
}

/// `b - z v` in the scalar `R` with each product's rounding (a fused multiply-add) and each
/// sum's (two-sum) kept apart and added at the end: the residual of a linear solve to the
/// rounding of its data, with no wider arithmetic.
pub(super) fn compensated_residual<R: MolecularReal>(
    b: &DMatrix<R>,
    z: &DMatrix<R>,
    v: &DMatrix<R>,
) -> DMatrix<R> {
    let (rows, inner) = (b.nrows(), v.nrows());
    let mut out = DMatrix::<R>::zeros(rows, v.ncols());
    out.as_mut_slice()
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(q, column)| {
            for (row, value) in column.iter_mut().enumerate() {
                let (mut sum, mut lost) = (b[(row, q)], R::ZERO);
                for p in 0..inner {
                    let product = z[(row, p)] * v[(p, q)];
                    let rounded = ComplexField::mul_add(z[(row, p)], v[(p, q)], -product);
                    let total = sum - product;
                    let back = total - sum;
                    lost += (sum - (total - back)) + (-product - back) - rounded;
                    sum = total;
                }
                *value = sum + lost;
            }
        });
    out
}

/// The partition of the grid as the weight derivatives need it:the atom each point belongs to,
/// the point's weight over its cell weight, and the slopes of the cell weights.
pub(super) struct GridGeometry<R: MolecularReal> {
    pub owner: Vec<usize>,
    pub w0: Vec<R>,
    /// The slopes are the partition's float64 geometry (positions and distances), as the
    /// exchange and Hartree sweeps of the grid keep them.
    pub slopes: Vec<Vec<[f64; 3]>>,
}

pub(super) fn grid_geometry<R: MolecularReal>(engine: &Engine<R>) -> GridGeometry<R> {
    let n = engine.grid.len();
    let weights = &engine.grid.weight;
    let distances = pair_distances(&engine.grid.centers);
    let mut owner = vec![0usize; n];
    for (index, atom) in engine.grid.atoms.iter().enumerate() {
        for slot in owner.iter_mut().skip(atom.first).take(atom.count) {
            *slot = index;
        }
    }
    let w0: Vec<R> = (0..n)
        .map(|p| {
            if engine.grid.cell[p] >= R::TINY {
                weights[p] / engine.grid.cell[p]
            } else {
                R::ZERO
            }
        })
        .collect();
    let slopes: Vec<Vec<[f64; 3]>> = (0..n)
        .map(|p| {
            if engine.grid.cell[p] >= R::TINY {
                weight_derivatives_with_kind(
                    &engine.grid.centers,
                    &distances,
                    &engine.grid.numbers,
                    engine.grid.points[p],
                    owner[p],
                    Some(owner[p]),
                    engine.grid.partition,
                )
            } else {
                vec![]
            }
        })
        .collect();
    GridGeometry { owner, w0, slopes }
}

/// The sweep of one spin channel over the points `first..first + count` of the grid, given the
/// quadrature fields of the fit at those points: `s` is the matrix of the metric term (`S` of the
/// module doc), `tilde` the coefficient-weighted pair densities at the points (`naux x count`),
/// `t` the pair fields times the orbitals (`k x count`), `potential` and `density` the auxiliary
/// functions at the points (`naux x count`) and `dchi` the orbital gradients at the points.
/// Adds the orbital, auxiliary-function, point and cell-weight terms to `pulay` and `grid_term`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish<R: MolecularReal>(
    engine: &Engine<R>,
    basis: &Basis,
    (potentials, densities): (&[mandacaru_basis::Orbital], &[mandacaru_basis::Orbital]),
    (potential, density): (&DMatrix<R>, &DMatrix<R>),
    geometry: &GridGeometry<R>,
    (first, count): (usize, usize),
    (x, dchi): (&DMatrix<R>, &[DMatrix<R>]),
    (s, tilde, t): (&DMatrix<R>, DMatrix<R>, DMatrix<R>),
    c0: R,
    (pulay, grid_term): (&mut [R], &mut [R]),
) {
    let k = x.ncols();
    let weights = &engine.grid.weight;
    let GridGeometry { owner, w0, slopes } = geometry;
    let half = R::constant(0.5);
    let two = R::constant(2.);
    let naux = potentials.len();
    // The coefficients of the two fitted terms at every point: `A` multiplies the potential
    // gradient of each auxiliary function, `B` its density gradient.
    let s_density = real_product(s, density);
    let s_potential = real_product(s, potential);
    let mut a_matrix = tilde;
    a_matrix *= c0;
    a_matrix -= &s_density * (half * c0);
    let b_matrix = &s_potential * (-half * c0);
    let value: Vec<R> = (0..count)
        .map(|g| a_matrix.column(g).dot(&potential.column(g)))
        .collect();
    // The orbitals' own motion: dE = 2 c sum_i int w T_i dchi_i with the centers of the
    // atoms' orbitals moving against the points. The orbitals and auxiliary functions of a
    // point's own atom move with it: their two terms cancel, and in float32 their rounding was
    // the force, so float32 leaves both out. Float64 forms them as before.
    let cancel_own = std::mem::size_of::<R>() == 4;
    let mut moved = vec![[R::ZERO; 3]; count];
    if cancel_own {
        let q = real_product(x, &t);
        for (index, orbital) in basis.orbitals.iter().enumerate() {
            for a in 0..3 {
                let mut sum = Series::<R>::new();
                for (g, at) in moved.iter_mut().enumerate() {
                    if owner[first + g] == orbital.atom {
                        continue;
                    }
                    let term = two * c0 * engine.dphi()[a][(index, first + g)] * q[(index, g)];
                    at[a] += term;
                    sum.add(weights[first + g] * term);
                }
                pulay[3 * orbital.atom + a] -= sum.value();
            }
        }
    } else {
        for g in 0..count {
            for a in 0..3 {
                let mut sum = R::ZERO;
                for i in 0..k {
                    sum += t[(i, g)] * dchi[a][(i, g)];
                }
                moved[g][a] = two * c0 * sum;
            }
        }
        let mut weighted_t_orbitals = t;
        for (g, mut column) in weighted_t_orbitals.column_iter_mut().enumerate() {
            column *= weights[first + g];
        }
        let wt = weighted_t_orbitals.transpose();
        for a in 0..3 {
            let gradient_here = engine.dphi()[a].columns(first, count).into_owned();
            let product = real_product(&gradient_here, &wt);
            for (index, orbital) in basis.orbitals.iter().enumerate() {
                let mut sum = R::ZERO;
                for i in 0..k {
                    sum += x[(index, i)] * product[(index, i)];
                }
                pulay[3 * orbital.atom + a] -= two * c0 * sum;
            }
        }
    }
    // The auxiliary functions: their centers move against the points, the points move with
    // their atom.
    let chunks: Vec<(usize, usize)> = (0..count)
        .step_by(POINT_CHUNK)
        .map(|begin| (begin, POINT_CHUNK.min(count - begin)))
        .collect();
    // Long point sums: compensated in float32 ([`Series`]), the plain running sum in float64.
    let swept: Vec<(Vec<[Series<R>; 3]>, Vec<[Series<R>; 3]>)> = chunks
        .par_iter()
        .map(|&(begin, width)| {
            let mut memo = RadialMemo::<R>::default();
            let mut per_aux = vec![[Series::<R>::new(); 3]; naux];
            let mut per_point = vec![[Series::<R>::new(); 3]; width];
            for g in begin..begin + width {
                let point = engine.grid.points[first + g];
                for p in 0..naux {
                    if cancel_own && potentials[p].atom == owner[first + g] {
                        continue;
                    }
                    let dv = potentials[p].gradient_from_in(point, &mut memo);
                    let dr = densities[p].gradient_from_in(point, &mut memo);
                    for a in 0..3 {
                        let q = weights[first + g]
                            * (a_matrix[(p, g)] * dv[a] + b_matrix[(p, g)] * dr[a]);
                        per_aux[p][a].add(q);
                        per_point[g - begin][a].add(q);
                    }
                }
            }
            (per_aux, per_point)
        })
        .collect();
    // The atom sums take one term per point or function: the same split, with the rounding kept
    // in `lost` in float32 and nothing but `+=` in float64.
    let mut pulay_lost = vec![R::ZERO; pulay.len()];
    let mut grid_lost = vec![R::ZERO; grid_term.len()];
    let add = |sum: &mut R, lost: &mut R, term: R| {
        if !cancel_own {
            *sum += term;
            return;
        }
        let total = *sum + term;
        *lost += if sum.mag() >= term.mag() {
            (*sum - total) + term
        } else {
            (term - total) + *sum
        };
        *sum = total;
    };
    for (chunk, (per_aux, per_point)) in chunks.iter().zip(&swept) {
        for (p, sums) in per_aux.iter().enumerate() {
            for a in 0..3 {
                let at = 3 * potentials[p].atom + a;
                add(&mut pulay[at], &mut pulay_lost[at], -sums[a].value());
            }
        }
        for (offset, sums) in per_point.iter().enumerate() {
            for a in 0..3 {
                let at = 3 * owner[first + chunk.0 + offset] + a;
                add(&mut grid_term[at], &mut grid_lost[at], sums[a].value());
            }
        }
    }
    for g in 0..count {
        for a in 0..3 {
            let at = 3 * owner[first + g] + a;
            add(
                &mut grid_term[at],
                &mut grid_lost[at],
                weights[first + g] * moved[g][a],
            );
        }
        for (b, d) in slopes[first + g].iter().enumerate() {
            for a in 0..3 {
                let at = 3 * b + a;
                add(
                    &mut grid_term[at],
                    &mut grid_lost[at],
                    w0[first + g] * R::constant(d[a]) * value[g],
                );
            }
        }
    }
    if cancel_own {
        for (sum, lost) in pulay.iter_mut().zip(&pulay_lost) {
            *sum += *lost;
        }
        for (sum, lost) in grid_term.iter_mut().zip(&grid_lost) {
            *sum += *lost;
        }
    }
}
