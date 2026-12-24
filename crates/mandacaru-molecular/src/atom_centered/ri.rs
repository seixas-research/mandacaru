//! The Coulomb-metric density fit of the two-electron integrals of an atom-centered all-electron
//! molecule. A pair density `chi_i chi_j` is fitted by the auxiliary functions `P` of
//! [`mandacaru_basis::auxiliary`] with the Coulomb metric `V_PQ = (P|Q)`, so that
//! `(ij|kl) ~ sum_PQ (ij|P) (V^-1)_PQ (Q|kl)`. The three-center integrals `(ij|P) = int chi_i chi_j
//! v_P` are quadratures of the pair density against the tabulated potential `v_P` of the
//! auxiliary function (a one-center radial Poisson solve), and `V_PQ = int rho_P v_Q`, on the
//! grid of the engine. The factors `B^P_ij = sum_Q (ij|Q) (V^-1/2)_QP` stand where the pivoted
//! Cholesky vectors stand: [`Eri::Cholesky`] with the auxiliary functions as columns, so the
//! Coulomb and exchange matrices of every route read them as before. For a range-separated hybrid
//! the interaction is the short-range `erfc(w r) / r` in both the integrals and the metric: the
//! auxiliary potentials are those of that kernel ([`short_range_auxiliary`]).
use super::{engine::Engine, radial::Radial, screened::rectangular};
use crate::{integrals::Eri, invalid, real::MolecularReal};
use mandacaru_basis::{
    auxiliary::{AuxiliaryBasis, AuxiliaryFunction},
    Basis, Orbital, RadialMemo,
};
use mandacaru_math::{gemm::real_product, linalg::real_eigen, spline::Cubic, Context, Result};
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::sync::Arc;

/// The key of the auxiliary basis among the engine's cached factors (the keys of the
/// short-range factors are the bits of a positive `omega`).
const AUXILIARY_KEY: u64 = u64::MAX - 1;
/// The sign bit marks the short-range auxiliary basis of `omega` (a positive number has it clear).
const SHORT_RANGE_BIT: u64 = 1 << 63;

/// The auxiliary basis of the molecule's basis, built once per engine.
pub(crate) fn auxiliary<R: MolecularReal>(
    engine: &Engine<R>,
    ctx: &Context,
    basis: &Basis,
) -> Result<Arc<AuxiliaryBasis>> {
    let fit = basis
        .fit
        .as_ref()
        .ok_or_else(|| invalid("the basis asks for no density fit"))?;
    let held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, any)) = held.iter().find(|(key, _)| *key == AUXILIARY_KEY) {
        if let Ok(aux) = any.clone().downcast::<AuxiliaryBasis>() {
            return Ok(aux);
        }
    }
    drop(held);
    // The valence shell a set must exceed to count as polarized (see `valence_l`). The localized
    // fit, whose pair sees only the functions of its two atoms, wants the richer default for any
    // set that stops at `p` as well.
    let local = fit.method == mandacaru_basis::auxiliary::FitMethod::Local;
    let valence: Vec<usize> = engine
        .numbers
        .iter()
        .map(|&z| {
            let l = mandacaru_basis::auxiliary::valence_l(z);
            if local {
                l.max(1)
            } else {
                l
            }
        })
        .collect();
    let aux = Arc::new(AuxiliaryBasis::new(ctx, basis, &valence, &fit.options)?);
    let mut held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
    held.push((AUXILIARY_KEY, aux.clone()));
    Ok(aux)
}

/// The auxiliary basis whose potentials are those of the short-range kernel `erfc(w r) / r`:
/// the Coulomb potential of each function minus its error-function potential, which a
/// one-center solve with the radial kernel of [`rectangular`] gives on a rule that reaches the
/// range of the kernel. The kernels and the sums run in the scalar of the run; the finished
/// tables are stored in float64 like every basis table (the species convention): each value is
/// widened once with [`Sample::widen`], the exact storage widening of a float32 number (the
/// identity at float64), the one float64 place of the short-range route (setup, never a step of
/// the iteration).
pub(crate) fn short_range_auxiliary<R: MolecularReal>(
    engine: &Engine<R>,
    ctx: &Context,
    basis: &Basis,
    omega: f64,
) -> Result<Arc<AuxiliaryBasis>> {
    let key = omega.to_bits() | SHORT_RANGE_BIT;
    {
        let held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, any)) = held.iter().find(|(k, _)| *k == key) {
            if let Ok(aux) = any.clone().downcast::<AuxiliaryBasis>() {
                return Ok(aux);
            }
        }
    }
    let coulomb = auxiliary(engine, ctx, basis)?;
    let sources = Radial::new(SOURCE_NODES, SOURCE_SCALE)?;
    let targets = Radial::new(TARGET_NODES, TARGET_SCALE)?;
    let top = coulomb
        .species()
        .iter()
        .flat_map(|s| s.functions.iter().map(|f| f.l))
        .max()
        .unwrap_or(0);
    let matrices = rectangular::<R>(&targets.r, &sources, top, omega);
    let tables = coulomb
        .species()
        .iter()
        .map(|species| {
            species
                .functions
                .iter()
                .map(|function| {
                    short_range_table::<R>(
                        ctx,
                        function,
                        (&sources, &targets),
                        &matrices[function.l],
                    )
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let aux = Arc::new(coulomb.with_potentials(tables)?);
    let mut held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
    held.push((key, aux.clone()));
    Ok(aux)
}

/// The nodes and scale of the rule the short-range potentials are tabulated on: the innermost
/// node is a few thousandths of a Bohr and the outermost beyond 60 Bohr, where `erfc` of the
/// range-separated hybrids is below 1e-12.
const TARGET_NODES: usize = 140;
const TARGET_SCALE: f64 = 3.0;
/// The nodes that integrate the densities (inside the walls of the basis): the innermost is a
/// few thousandths of a Bohr.
const SOURCE_NODES: usize = 240;
const SOURCE_SCALE: f64 = 1.0;

fn short_range_table<R: MolecularReal>(
    ctx: &Context,
    function: &AuxiliaryFunction,
    (sources, targets): (&Radial, &Radial),
    matrix: &[R],
) -> Result<Arc<Cubic>> {
    let (ns, nt) = (sources.len(), targets.len());
    let last = *function
        .density
        .knots
        .as_slice()
        .last()
        .ok_or_else(|| invalid("an empty auxiliary table"))?;
    let density: Vec<R> = sources
        .r
        .iter()
        .map(|&r| {
            if r > last {
                R::ZERO
            } else {
                R::constant(function.density.value_slope_regular_in(r, function.l).0)
            }
        })
        .collect();
    let mut knots = ctx.allocate::<f64>(nt)?;
    let mut values = ctx.allocate::<f64>(nt)?;
    for j in 0..nt {
        let coulomb = function
            .potential
            .value_slope_regular_in(targets.r[j], function.l)
            .0;
        let mut erf = R::ZERO;
        for i in 0..ns {
            erf += matrix[j * ns + i] * density[i];
        }
        knots.as_mut_slice()[j] = targets.r[j];
        values.as_mut_slice()[j] = (R::constant(coulomb) - erf).widen();
    }
    Ok(Arc::new(Cubic::new(ctx, knots, values)?))
}

/// The values of `orbitals` at the points: `orbitals x points`.
pub(crate) fn at_points<R: MolecularReal>(orbitals: &[Orbital], points: &[[f64; 3]]) -> DMatrix<R> {
    let count = orbitals.len();
    let columns: Vec<Vec<R>> = points
        .par_iter()
        .map(|p| {
            let point = p.map(R::constant);
            let mut memo = RadialMemo::<R>::default();
            orbitals
                .iter()
                .map(|o| o.evaluate_with_in(point, &mut memo))
                .collect()
        })
        .collect();
    let mut out = DMatrix::<R>::zeros(count, points.len());
    for (g, column) in columns.iter().enumerate() {
        out.column_mut(g).copy_from_slice(column);
    }
    out
}

/// The symmetric part of a matrix.
pub(crate) fn symmetrized<R: MolecularReal>(v: DMatrix<R>) -> DMatrix<R> {
    (&v + v.transpose()) * R::constant(0.5)
}

/// The grid points handled at once by the streamed sums.
pub(crate) const POINT_CHUNK: usize = 2048;

/// The Coulomb metric `V_PQ = int rho_P v_Q` of the auxiliary functions, accumulated over chunks
/// of the grid so that no `naux x points` array is held, symmetrized.
pub(crate) fn streamed_metric<R: MolecularReal>(
    engine: &Engine<R>,
    densities: &[Orbital],
    potentials: &[Orbital],
) -> DMatrix<R> {
    let n = engine.grid.len();
    let naux = potentials.len();
    let mut raw = DMatrix::<R>::zeros(naux, naux);
    for first in (0..n).step_by(POINT_CHUNK) {
        let last = (first + POINT_CHUNK).min(n);
        let points = &engine.grid.points[first..last];
        let rho = at_points::<R>(densities, points);
        let mut v = at_points::<R>(potentials, points);
        for (g, mut column) in v.column_iter_mut().enumerate() {
            column *= engine.grid.weight[first + g];
        }
        raw += real_product(&rho, &v.transpose());
    }
    symmetrized(raw)
}

/// The upper Cholesky factor `U` (`V = U^T U`) of a symmetric positive matrix, or `None` when a
/// pivot falls to the floor of the scalar (a matrix with a near-null direction: the callers then
/// take the eigenvectors above the floor). The Coulomb metric of the auxiliary functions has unit
/// diagonal blocks per atom, so a pivot at the floor is a real linear dependence.
pub(crate) fn cholesky_upper<R: MolecularReal>(v: &DMatrix<R>) -> Option<DMatrix<R>> {
    let n = v.nrows();
    let top = (0..n).fold(R::ZERO, |a, i| a.larger(v[(i, i)]));
    let floor = top * R::OVERLAP_FLOOR;
    let mut u = DMatrix::<R>::zeros(n, n);
    for j in 0..n {
        let mut pivot = v[(j, j)];
        for k in 0..j {
            pivot -= u[(k, j)] * u[(k, j)];
        }
        if !pivot.is_finite_value() || pivot <= floor {
            return None;
        }
        let diagonal = pivot.root();
        u[(j, j)] = diagonal;
        for i in j + 1..n {
            let mut sum = v[(i, j)];
            for k in 0..j {
                sum -= u[(k, i)] * u[(k, j)];
            }
            u[(j, i)] = sum / diagonal;
        }
    }
    Some(u)
}

/// The inverse of an upper triangular matrix.
pub(crate) fn inverse_upper<R: MolecularReal>(u: &DMatrix<R>) -> DMatrix<R> {
    let n = u.nrows();
    let lower = u.transpose();
    let columns: Vec<Vec<R>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut x = vec![R::ZERO; n];
            x[j] = R::ONE / u[(j, j)];
            for i in (0..j).rev() {
                let mut sum = R::ZERO;
                let column = lower.column(i);
                for k in i + 1..=j {
                    sum += column[k] * x[k];
                }
                x[i] = -sum / u[(i, i)];
            }
            x
        })
        .collect();
    DMatrix::from_fn(n, n, |i, j| columns[j][i])
}

/// The matrix `R` with `R R^T = V^{-1}` that carries the three-center integrals to the fit
/// factors (`naux x rank`): `U^{-1}` of the Cholesky factor of the metric when it has one,
/// `V^{-1/2}` on the eigenvectors above the floor otherwise.
pub(crate) fn fit_root<R: MolecularReal>(v: DMatrix<R>) -> Result<DMatrix<R>> {
    match cholesky_upper(&v) {
        Some(u) => Ok(inverse_upper(&u)),
        None => inverse_root(v),
    }
}

/// `V^{-1/2}` on the eigenvectors whose eigenvalue exceeds the floor of the scalar, `naux x
/// rank`: the columns `U_k / sqrt(lambda_k)`.
pub(crate) fn inverse_root<R: MolecularReal>(v: DMatrix<R>) -> Result<DMatrix<R>> {
    inverse_root_above(v, R::OVERLAP_FLOOR)
}

/// [`inverse_root`] with the floor `top * relative` (the largest eigenvalue times `relative`).
pub(crate) fn inverse_root_above<R: MolecularReal>(
    v: DMatrix<R>,
    relative: R,
) -> Result<DMatrix<R>> {
    let n = v.nrows();
    let (values, vectors) = real_eigen(v)?;
    let top = values.last().copied().unwrap_or(R::ZERO);
    if top <= R::ZERO {
        return Err(invalid(
            "the Coulomb metric of the auxiliary basis is not positive",
        ));
    }
    let floor = top * relative;
    let keep: Vec<usize> = (0..n).filter(|&k| values[k] > floor).collect();
    Ok(DMatrix::from_fn(n, keep.len(), |i, j| {
        vectors[(i, keep[j])] / values[keep[j]].root()
    }))
}

/// The density-fit factors `B = (ij|P) V^{-1/2}` of the orthonormal orbitals `c^T phi`, as
/// [`Eri::Cholesky`] vectors (the auxiliary functions are its columns). `omega > 0` is the
/// short-range interaction.
pub(crate) fn fitted_eri<R: MolecularReal>(
    ctx: &Context,
    engine: &Engine<R>,
    basis: &Basis,
    c: &DMatrix<R>,
    omega: f64,
) -> Result<Eri<R>> {
    if basis
        .fit
        .as_ref()
        .is_some_and(|fit| fit.method == mandacaru_basis::auxiliary::FitMethod::Local)
    {
        return super::ri_local::local_eri(ctx, engine, basis, c, omega);
    }
    let _stage = ctx.stage("exact-exchange factors (density fit)");
    let aux = if omega > 0. {
        short_range_auxiliary(engine, ctx, basis, omega)?
    } else {
        auxiliary(engine, ctx, basis)?
    };
    let (densities, potentials) = aux.orbitals(&engine.grid.centers)?;
    let n = engine.grid.len();
    let naux = potentials.len();
    let m = c.ncols();
    let npair = m * (m + 1) / 2;
    // No array of the size `naux x points` is held: the metric and the three-center integrals
    // are accumulated over chunks of the grid.
    let _memory = ctx.reserve(
        (2 * npair * naux + 2 * naux * POINT_CHUNK + npair * POINT_CHUNK + m * n)
            * std::mem::size_of::<R>(),
    )?;
    let root = fit_root(streamed_metric(engine, &densities, &potentials))?;
    let rank = root.ncols();
    let orbitals = real_product(&c.transpose(), &engine.phi);
    let pairs: Vec<(usize, usize)> = (0..m).flat_map(|p| (0..=p).map(move |q| (p, q))).collect();
    // `three[pair, P] = (ij|P)`.
    let mut three = DMatrix::<R>::zeros(npair, naux);
    for first in (0..n).step_by(POINT_CHUNK) {
        let last = (first + POINT_CHUNK).min(n);
        let width = last - first;
        let mut v = at_points::<R>(&potentials, &engine.grid.points[first..last]);
        for (g, mut column) in v.column_iter_mut().enumerate() {
            column *= engine.grid.weight[first + g];
        }
        let mut rho = DMatrix::<R>::zeros(npair, width);
        rho.as_mut_slice()
            .par_chunks_mut(npair)
            .enumerate()
            .for_each(|(g, column)| {
                for (slot, (p, q)) in column.iter_mut().zip(pairs.iter().copied()) {
                    *slot = orbitals[(p, first + g)] * orbitals[(q, first + g)];
                }
            });
        three += real_product(&rho, &v.transpose());
    }
    let block = real_product(&three, &root);
    drop(three);
    let mut factors = ctx.allocate::<R>(npair * rank)?;
    for k in 0..npair {
        for j in 0..rank {
            factors.as_mut_slice()[k * rank + j] = block[(k, j)];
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
