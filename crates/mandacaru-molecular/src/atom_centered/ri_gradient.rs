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
    partition::{pair_distances, weight_derivatives},
    ri::{at_points, auxiliary, fit_root, short_range_auxiliary, streamed_metric},
};
use crate::real::MolecularReal;
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::{gemm::real_product, Context, Result};
use nalgebra::DMatrix;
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
    let inverse = {
        let root = fit_root(streamed_metric(engine, &densities, &potentials))?;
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
        let chi = real_product(&xt, &engine.phi);
        let dchi: Vec<DMatrix<R>> = (0..3).map(|a| real_product(&xt, &engine.dphi[a])).collect();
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
        let z = real_product(&three, &inverse);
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

/// The partition of the grid as the weight derivatives need it: the atom each point belongs to,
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
        for slot in owner
            .iter_mut()
            .skip(atom.first)
            .take(atom.radial.len() * atom.angular)
        {
            *slot = index;
        }
    }
    let w0: Vec<R> = (0..n)
        .map(|p| {
            if engine.grid.cell[p] > R::ZERO {
                weights[p] / engine.grid.cell[p]
            } else {
                R::ZERO
            }
        })
        .collect();
    let slopes: Vec<Vec<[f64; 3]>> = (0..n)
        .map(|p| {
            if engine.grid.cell[p] > R::ZERO {
                weight_derivatives(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[p],
                    owner[p],
                    Some(owner[p]),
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
    // atoms' orbitals moving against the points.
    let mut moved = vec![[R::ZERO; 3]; count];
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
        let gradient_here = engine.dphi[a].columns(first, count).into_owned();
        let product = real_product(&gradient_here, &wt);
        for (index, orbital) in basis.orbitals.iter().enumerate() {
            let mut sum = R::ZERO;
            for i in 0..k {
                sum += x[(index, i)] * product[(index, i)];
            }
            pulay[3 * orbital.atom + a] -= two * c0 * sum;
        }
    }
    // The auxiliary functions: their centers move against the points, the points move with
    // their atom.
    let chunks: Vec<(usize, usize)> = (0..count)
        .step_by(POINT_CHUNK)
        .map(|begin| (begin, POINT_CHUNK.min(count - begin)))
        .collect();
    let swept: Vec<(Vec<[R; 3]>, Vec<[R; 3]>)> = chunks
        .par_iter()
        .map(|&(begin, width)| {
            let mut memo = RadialMemo::<R>::default();
            let mut per_aux = vec![[R::ZERO; 3]; naux];
            let mut per_point = vec![[R::ZERO; 3]; width];
            for g in begin..begin + width {
                let point = engine.grid.points[first + g].map(R::constant);
                for p in 0..naux {
                    let dv = potentials[p].gradient_with_in(point, &mut memo);
                    let dr = densities[p].gradient_with_in(point, &mut memo);
                    for a in 0..3 {
                        let q = weights[first + g]
                            * (a_matrix[(p, g)] * dv[a] + b_matrix[(p, g)] * dr[a]);
                        per_aux[p][a] += q;
                        per_point[g - begin][a] += q;
                    }
                }
            }
            (per_aux, per_point)
        })
        .collect();
    for (chunk, (per_aux, per_point)) in chunks.iter().zip(&swept) {
        for (p, sums) in per_aux.iter().enumerate() {
            for a in 0..3 {
                pulay[3 * potentials[p].atom + a] -= sums[a];
            }
        }
        for (offset, sums) in per_point.iter().enumerate() {
            for a in 0..3 {
                grid_term[3 * owner[first + chunk.0 + offset] + a] += sums[a];
            }
        }
    }
    for g in 0..count {
        for a in 0..3 {
            grid_term[3 * owner[first + g] + a] += weights[first + g] * moved[g][a];
        }
        for (b, d) in slopes[first + g].iter().enumerate() {
            for a in 0..3 {
                grid_term[3 * b + a] += w0[first + g] * R::constant(d[a]) * value[g];
            }
        }
    }
}
