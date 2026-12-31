//! Pederson unitary orbital optimization for Perdew–Zunger SIC (PZ-SIC).
//!
//! Minimizes `E_SIC(U)` over the orthogonal group `O(N_occ)` for a fixed occupied subspace
//! `C_occ` (`m x N_occ`, orthonormal frame):
//!   C_loc(U) = C_occ U
//! using Cayley-transform Riemannian L-BFGS with Armijo backtracking line search until the
//! Pederson localization condition `<phi_i | V_i^{SIC} - V_j^{SIC} | phi_j> = 0` holds.
use super::orbital::{evaluate_spin_sic, pederson_residual, SpinSicEval};
use crate::{atom_centered::Engine, invalid, MolecularIntegrals};
use mandacaru_math::Result;
use nalgebra::{DMatrix, DVector};
use std::collections::VecDeque;

/// Result of optimizing localized orbitals within a single spin channel's occupied subspace.
pub struct PedersonResult {
    pub c_loc: DMatrix<f64>,
    pub eval: SpinSicEval,
    pub residual: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Produce initial localized occupied orbitals from canonical orbitals `c_occ` (`m x n_occ`,
/// orthonormal frame) using Pipek–Mezey (`"pipek-mezey"`) or Foster–Boys (`"boys"`).
pub fn initial_localize(
    integrals: &MolecularIntegrals<f64>,
    engine: &Engine<f64>,
    c_occ: &DMatrix<f64>,
    method: &str,
) -> Result<DMatrix<f64>> {
    let m = c_occ.nrows();
    let n = c_occ.ncols();
    if n <= 1 {
        return Ok(c_occ.clone());
    }
    match method {
        "pipek-mezey" | "pipek_mezey" | "pm" => {
            let n_atoms = integrals.geometry.numbers().len();
            let mut q_atoms: Vec<DMatrix<f64>> = Vec::with_capacity(n_atoms);
            for atom in 0..n_atoms {
                let mut q = DMatrix::<f64>::zeros(n, n);
                for mu in 0..m {
                    if integrals.basis.orbitals[mu].atom != atom {
                        continue;
                    }
                    for i in 0..n {
                        let ci = c_occ[(mu, i)];
                        for j in i..n {
                            let prod = ci * c_occ[(mu, j)];
                            q[(i, j)] += prod;
                            if i != j {
                                q[(j, i)] += prod;
                            }
                        }
                    }
                }
                q_atoms.push(q);
            }
            let pm = mandacaru_math::localization::pipek_mezey(&mut q_atoms, 2, 200, 1e-10)?;
            Ok(c_occ * pm.rotation)
        }
        "boys" | "foster-boys" | "foster_boys" => {
            let n_pts = engine.grid.len();
            let l = &integrals.lowdin;
            let mut centers: Vec<DMatrix<f64>> = Vec::with_capacity(3);
            for axis in 0..3 {
                let coords: Vec<f64> = (0..n_pts).map(|g| engine.grid.points[g][axis]).collect();
                let r_ao = engine.matrix_of(&coords);
                let r_orth = l.transpose() * r_ao * l;
                let r_mo = c_occ.transpose() * r_orth * c_occ;
                let sym = DMatrix::from_fn(n, n, |i, j| 0.5 * (r_mo[(i, j)] + r_mo[(j, i)]));
                centers.push(sym);
            }
            let boys = mandacaru_math::localization::boys(&mut centers, 200, 1e-10)?;
            Ok(c_occ * boys.rotation)
        }
        "none" | "canonical" => Ok(c_occ.clone()),
        other => Err(invalid(format!(
            "unknown SIC localization initializer {other:?}; use 'pipek-mezey', 'boys', or 'none'"
        ))),
    }
}

/// Pack strictly upper-triangular entries `(i < j)` of an `n x n` skew-symmetric matrix into a
/// vector of length `n * (n - 1) / 2`.
fn pack_skew(mat: &DMatrix<f64>) -> DVector<f64> {
    let n = mat.nrows();
    let mut v = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            v.push(mat[(i, j)]);
        }
    }
    DVector::from_vec(v)
}

/// Unpack a vector of length `n * (n - 1) / 2` into an `n x n` skew-symmetric matrix (`A^T = -A`).
fn unpack_skew(n: usize, v: &DVector<f64>) -> DMatrix<f64> {
    let mut mat = DMatrix::<f64>::zeros(n, n);
    let mut idx = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            let val = v[idx];
            mat[(i, j)] = val;
            mat[(j, i)] = -val;
            idx += 1;
        }
    }
    mat
}

/// Exact skew-symmetric Riemannian gradient matrix `G_{ij} = Lambda_{ij} - Lambda_{ji}`
/// (for one spin channel, where `delta E_SIC = 2 * sum_{i<j} G_{ij} kappa_{ij} = <G, kappa>_F`).
pub fn riemannian_gradient(sic_overlap_matrix: &DMatrix<f64>) -> DMatrix<f64> {
    let n = sic_overlap_matrix.nrows();
    DMatrix::from_fn(n, n, |i, j| {
        sic_overlap_matrix[(i, j)] - sic_overlap_matrix[(j, i)]
    })
}

/// Cayley retraction onto `O(n)`: `Q(kappa) = (I - 0.5 * kappa)^{-1} (I + 0.5 * kappa)`.
/// For any skew-symmetric `kappa`, `Q(kappa)` is strictly orthogonal and `Q'(0) = kappa`.
fn cayley_step(kappa: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let n = kappa.nrows();
    let eye = DMatrix::<f64>::identity(n, n);
    let lhs = &eye - kappa * 0.5;
    let rhs = &eye + kappa * 0.5;
    lhs.lu()
        .solve(&rhs)
        .ok_or_else(|| invalid("Cayley transform matrix in PZ-SIC unitary step is singular"))
}

/// Re-orthonormalize columns of `c` via symmetric Löwdin (`C (C^T C)^{-1/2}`) to prevent any
/// floating-point drift after many unitary updates.
pub fn reorthonormalize(c: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let n = c.ncols();
    if n == 0 {
        return Ok(c.clone());
    }
    let s = c.transpose() * c;
    let eig = s.symmetric_eigen();
    let mut inv_sqrt = DMatrix::<f64>::zeros(n, n);
    for k in 0..n {
        let ev = eig.eigenvalues[k];
        if !(ev > 1e-12) {
            return Err(invalid("SIC orbital subspace lost linear independence"));
        }
        inv_sqrt[(k, k)] = 1.0 / ev.sqrt();
    }
    let smhalf = &eig.eigenvectors * inv_sqrt * eig.eigenvectors.transpose();
    Ok(c * smhalf)
}

/// Standard two-loop L-BFGS recursion on the Euclidean representation of skew-symmetric tangent
/// vectors (`dim = n * (n - 1) / 2`).
fn lbfgs_direction(
    g: &DVector<f64>,
    history: &VecDeque<(DVector<f64>, DVector<f64>, f64)>,
) -> DVector<f64> {
    if history.is_empty() {
        return -g;
    }
    let m = history.len();
    let mut q = g.clone();
    let mut alphas = vec![0.0_f64; m];
    for idx in (0..m).rev() {
        let (s, y, rho) = &history[idx];
        let a = rho * s.dot(&q);
        alphas[idx] = a;
        q -= y * a;
    }
    let (s_last, y_last, _) = history.back().expect("non-empty history");
    let yy = y_last.dot(y_last);
    let gamma = if yy > 1e-24 {
        (s_last.dot(y_last) / yy).clamp(1e-4, 1e4)
    } else {
        1.0
    };
    let mut r = q * gamma;
    for idx in 0..m {
        let (s, y, rho) = &history[idx];
        let beta = rho * y.dot(&r);
        r += s * (alphas[idx] - beta);
    }
    -r
}

/// Minimize the single-spin SIC energy `E_SIC` over unitary rotations within the occupied subspace
/// spanned by `c_start` (`m x n_occ`, orthonormal frame).
#[allow(clippy::too_many_arguments)]
pub fn optimize_pederson(
    engine: &Engine<f64>,
    lowdin: &DMatrix<f64>,
    functional: &str,
    c_start: &DMatrix<f64>,
    scale: f64,
    local_weights: Option<&[f64]>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<PedersonResult> {
    let n = c_start.ncols();
    let mut c_cur = c_start.clone();
    let mut eval_cur = evaluate_spin_sic(engine, lowdin, functional, &c_cur, scale, local_weights)?;
    let mut res_cur = pederson_residual(&eval_cur.sic_overlap_matrix);
    if n <= 1 || scale == 0.0 || res_cur <= tolerance || max_iterations == 0 {
        return Ok(PedersonResult {
            c_loc: c_cur,
            eval: eval_cur,
            residual: res_cur,
            iterations: 0,
            converged: res_cur <= tolerance || n <= 1 || scale == 0.0,
        });
    }

    const LBFGS_MEM: usize = 8;
    const ARMIJO_C1: f64 = 1e-4;
    let mut history: VecDeque<(DVector<f64>, DVector<f64>, f64)> =
        VecDeque::with_capacity(LBFGS_MEM);
    // Gradient in the packed strictly-upper-triangular coordinates:
    //   delta E = 2 * sum_{i<j} G_{ij} kappa_{ij} = (2 * pack(G)) . pack(kappa)
    let mut g_vec = pack_skew(&riemannian_gradient(&eval_cur.sic_overlap_matrix)) * 2.0;
    let mut iterations = 0;

    for iter in 1..=max_iterations {
        iterations = iter;
        let mut p_vec = lbfgs_direction(&g_vec, &history);
        let mut slope = g_vec.dot(&p_vec);
        if !(slope < 0.0) {
            history.clear();
            p_vec = -g_vec.clone();
            slope = g_vec.dot(&p_vec);
        }
        // Cap the initial rotation angle magnitude to keep Cayley steps within the local basin.
        let p_max = p_vec.amax();
        let mut step = if history.is_empty() {
            (0.5 / p_max.max(1.0)).min(1.0)
        } else if p_max > 1.5 {
            1.5 / p_max
        } else {
            1.0
        };

        let e0 = eval_cur.total_sic_energy;
        let mut accepted = None;
        for _ in 0..16 {
            let kappa = unpack_skew(n, &(p_vec.clone() * step));
            let u_step = cayley_step(&kappa)?;
            let c_try = &c_cur * u_step;
            let eval_try =
                evaluate_spin_sic(engine, lowdin, functional, &c_try, scale, local_weights)?;
            if eval_try.total_sic_energy <= e0 + ARMIJO_C1 * step * slope
                || eval_try.total_sic_energy < e0 - 1e-13
            {
                accepted = Some((step, c_try, eval_try));
                break;
            }
            step *= 0.5;
        }

        // If L-BFGS line search failed to descend, retry once with steepest descent.
        if accepted.is_none() && !history.is_empty() {
            history.clear();
            p_vec = -g_vec.clone();
            slope = g_vec.dot(&p_vec);
            let p_max = p_vec.amax();
            step = (0.5 / p_max.max(1.0)).min(1.0);
            for _ in 0..16 {
                let kappa = unpack_skew(n, &(p_vec.clone() * step));
                let u_step = cayley_step(&kappa)?;
                let c_try = &c_cur * u_step;
                let eval_try =
                    evaluate_spin_sic(engine, lowdin, functional, &c_try, scale, local_weights)?;
                if eval_try.total_sic_energy <= e0 + ARMIJO_C1 * step * slope
                    || eval_try.total_sic_energy < e0 - 1e-13
                {
                    accepted = Some((step, c_try, eval_try));
                    break;
                }
                step *= 0.5;
            }
        }

        let Some((alpha, mut c_next, eval_next)) = accepted else {
            break;
        };
        if iter % 10 == 0 {
            c_next = reorthonormalize(&c_next)?;
        }
        let g_next = pack_skew(&riemannian_gradient(&eval_next.sic_overlap_matrix)) * 2.0;
        let s_vec = p_vec * alpha;
        let y_vec = &g_next - &g_vec;
        let sy = s_vec.dot(&y_vec);
        if sy > 1e-16 * s_vec.norm() * y_vec.norm() {
            if history.len() == LBFGS_MEM {
                history.pop_front();
            }
            history.push_back((s_vec, y_vec, 1.0 / sy));
        }
        c_cur = c_next;
        eval_cur = eval_next;
        g_vec = g_next;
        res_cur = pederson_residual(&eval_cur.sic_overlap_matrix);
        if res_cur <= tolerance {
            break;
        }
    }

    Ok(PedersonResult {
        c_loc: c_cur,
        eval: eval_cur,
        residual: res_cur,
        iterations,
        converged: res_cur <= tolerance,
    })
}
