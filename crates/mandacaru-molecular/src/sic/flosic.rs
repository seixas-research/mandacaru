//! Fermi–Löwdin Orbital Self-Interaction Correction (FLO-SIC) for all-electron `NAO` DFT.
//!
//! Given an occupied subspace `C_occ` (`m x N`, orthonormal frame) and `N` Fermi Orbital
//! Descriptors (FODs) `{a_m}` in Bohr:
//!   1. Fermi orbitals: `F_m(r) = sum_j R_{jm} psi_j(r)`, where
//!      `R_{jm} = psi_j(a_m) / sqrt(rho(a_m))`.
//!   2. Symmetric Löwdin orthonormalization: `S_FO = R^T R`, `T = R S_FO^{-1/2}`,
//!      yielding unitarily-invariant FLOs `C_FLO = C_occ T`.
//!   3. Exact analytical FOD gradients `dE_SIC / da_{m,alpha}` via the closed-form eigendecomposition
//!      derivative of `S_FO^{-1/2}` (Pederson, J. Chem. Phys. 142, 064112 (2015)).
//!   4. L-BFGS optimization with feasibility-guarded Armijo line search and FIRE fallback.
use super::{
    orbital::{evaluate_spin_sic, pederson_residual, SpinSicEval},
    pederson::{initial_localize, riemannian_gradient},
};
use crate::{atom_centered::Engine, invalid, MolecularIntegrals};
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::{gemm::real_product, linalg::real_eigen, projection::long_sum, Result};
use nalgebra::{DMatrix, DVector};
use std::collections::VecDeque;

const MIN_FOD_DENSITY: f64 = 1e-14;
const MIN_FO_EIGENVALUE: f64 = 1e-6;

/// Intermediate Fermi–Löwdin orbital construction data needed for both energy and exact
/// analytical FOD gradient evaluation.
pub struct FloBuild {
    /// Orthonormal-frame FLOs `C_FLO = C_occ T` (`m x N`).
    pub c_flo: DMatrix<f64>,
    /// Fermi orbital coefficient matrix `R` (`N x N`, unit-norm columns).
    pub r_mat: DMatrix<f64>,
    /// Symmetric Löwdin transformation `T = R S_FO^{-1/2}` (`N x N`, orthogonal).
    pub t_mat: DMatrix<f64>,
    /// Eigenvectors `Q` of `S_FO = R^T R` (`N x N`).
    pub s_vecs: DMatrix<f64>,
    /// Eigenvalues `s_k` of `S_FO = R^T R` (`N`, strictly positive).
    pub s_vals: Vec<f64>,
    /// `S_FO^{-1/2}` (`N x N`).
    pub s_inv_sqrt: DMatrix<f64>,
    /// Spin density `rho(a_m)` at each FOD.
    pub rho_at_fod: Vec<f64>,
    /// Occupied MO spatial gradients `d_alpha psi_j(a_m)` (`[m][alpha][j]`).
    pub dpsi_at_fod: Vec<[[Vec<f64>; 1]; 3]>,
}

/// Result of optimizing FODs within a single spin channel's occupied subspace.
pub struct FloOptResult {
    pub fods: Vec<[f64; 3]>,
    pub c_flo: DMatrix<f64>,
    pub eval: SpinSicEval,
    pub fod_gradients: Vec<[f64; 3]>,
    pub max_fod_grad: f64,
    pub pederson_residual: f64,
    pub min_fo_overlap: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Evaluate AO values and gradients at a single 3D point `point` (Bohr).
fn evaluate_ao_at_point(basis: &Basis, point: [f64; 3]) -> (Vec<f64>, [Vec<f64>; 3]) {
    let m = basis.orbitals.len();
    let mut vals = vec![0.0_f64; m];
    let mut grads = [vec![0.0_f64; m], vec![0.0_f64; m], vec![0.0_f64; m]];
    let mut memo = RadialMemo::<f64>::default();
    for (mu, orb) in basis.orbitals.iter().enumerate() {
        vals[mu] = orb.evaluate_from_in(point, &mut memo);
        let g = orb.gradient_from_in(point, &mut memo);
        grads[0][mu] = g[0];
        grads[1][mu] = g[1];
        grads[2][mu] = g[2];
    }
    (vals, grads)
}

/// Build Fermi–Löwdin orbitals `C_FLO` from orthonormal-frame occupied orbitals `c_occ` (`m x N`)
/// and FOD coordinates `fods` (`N` points in Bohr).
pub fn build_flos(
    basis: &Basis,
    lowdin: &DMatrix<f64>,
    c_occ: &DMatrix<f64>,
    fods: &[[f64; 3]],
) -> Result<FloBuild> {
    let m = c_occ.nrows();
    let n = c_occ.ncols();
    if fods.len() != n {
        return Err(invalid(format!(
            "FLO-SIC requires one FOD per occupied orbital ({n}), got {}",
            fods.len()
        )));
    }
    if n == 0 {
        return Ok(FloBuild {
            c_flo: DMatrix::zeros(m, 0),
            r_mat: DMatrix::zeros(0, 0),
            t_mat: DMatrix::zeros(0, 0),
            s_vecs: DMatrix::zeros(0, 0),
            s_vals: vec![],
            s_inv_sqrt: DMatrix::zeros(0, 0),
            rho_at_fod: vec![],
            dpsi_at_fod: vec![],
        });
    }

    let c_ao = lowdin * c_occ;
    let mut r_mat = DMatrix::<f64>::zeros(n, n);
    let mut rho_at_fod = Vec::with_capacity(n);
    let mut dpsi_at_fod = Vec::with_capacity(n);

    for (fod_idx, &pos) in fods.iter().enumerate() {
        let (chi, dchi) = evaluate_ao_at_point(basis, pos);
        let mut psi = vec![0.0_f64; n];
        let mut rho = 0.0_f64;
        for j in 0..n {
            let mut val = 0.0_f64;
            for mu in 0..m {
                val += c_ao[(mu, j)] * chi[mu];
            }
            psi[j] = val;
            rho += val * val;
        }
        if !(rho > MIN_FOD_DENSITY) {
            return Err(invalid(format!(
                "FOD {fod_idx} moved into a vanishing-density region (rho = {rho:e})"
            )));
        }
        let inv_sqrt_rho = 1.0 / rho.sqrt();
        for j in 0..n {
            r_mat[(j, fod_idx)] = psi[j] * inv_sqrt_rho;
        }
        let mut dp_axes: [[Vec<f64>; 1]; 3] =
            [[vec![0.0_f64; n]], [vec![0.0_f64; n]], [vec![0.0_f64; n]]];
        for axis in 0..3 {
            for j in 0..n {
                let mut gval = 0.0_f64;
                for mu in 0..m {
                    gval += c_ao[(mu, j)] * dchi[axis][mu];
                }
                dp_axes[axis][0][j] = gval;
            }
        }
        rho_at_fod.push(rho);
        dpsi_at_fod.push(dp_axes);
    }

    let s_raw = r_mat.transpose() * &r_mat;
    let s_fo = DMatrix::from_fn(n, n, |i, j| 0.5 * (s_raw[(i, j)] + s_raw[(j, i)]));
    let (s_vals, s_vecs) = real_eigen(s_fo)?;
    if s_vals[0] <= MIN_FO_EIGENVALUE {
        return Err(invalid(format!(
            "Fermi orbital overlap matrix is near-singular (min eigenvalue = {:e})",
            s_vals[0]
        )));
    }
    let mut diag_inv_sqrt = DMatrix::<f64>::zeros(n, n);
    for k in 0..n {
        diag_inv_sqrt[(k, k)] = 1.0 / s_vals[k].sqrt();
    }
    let s_inv_sqrt = &s_vecs * diag_inv_sqrt * s_vecs.transpose();
    let t_mat = &r_mat * &s_inv_sqrt;
    let c_flo = c_occ * &t_mat;

    Ok(FloBuild {
        c_flo,
        r_mat,
        t_mat,
        s_vecs,
        s_vals,
        s_inv_sqrt,
        rho_at_fod,
        dpsi_at_fod,
    })
}

/// Exact analytical FOD gradients `dE_SIC^{spin} / da_{m,alpha}` (in Hartree/Bohr, before any
/// closed-shell spin factor of 2) using the closed-form Löwdin eigendecomposition derivative
/// (Pederson 2015).
pub fn analytical_fod_gradients(flo: &FloBuild, sic_eval: &SpinSicEval) -> Vec<[f64; 3]> {
    let n = flo.r_mat.nrows();
    if n <= 1 {
        return vec![[0.0; 3]; n];
    }
    let g_mat = riemannian_gradient(&sic_eval.sic_overlap_matrix);
    let sqrt_s: Vec<f64> = flo.s_vals.iter().map(|&s| s.sqrt()).collect();
    let mut grads = vec![[0.0_f64; 3]; n];

    for m in 0..n {
        let inv_sqrt_rho = 1.0 / flo.rho_at_fod[m].sqrt();
        // Row `m` of `Q` (`s_vecs`): `q_m[a] = Q[(m, a)]`.
        let q_m: Vec<f64> = (0..n).map(|a| flo.s_vecs[(m, a)]).collect();
        for axis in 0..3 {
            let dpsi = &flo.dpsi_at_fod[m][axis][0];
            // `gamma = (1 / sqrt(rho)) * sum_j R_{jm} d_alpha psi_j(a_m)`
            let mut gamma = 0.0_f64;
            for j in 0..n {
                gamma += flo.r_mat[(j, m)] * dpsi[j];
            }
            gamma *= inv_sqrt_rho;

            // `d_vec[j] = dR_{jm} / da_{m,alpha}` (only column `m` of `dR` is nonzero).
            let mut d_vec = DVector::<f64>::zeros(n);
            for j in 0..n {
                d_vec[j] = dpsi[j] * inv_sqrt_rho - flo.r_mat[(j, m)] * gamma;
            }

            // `u = R^T d_vec` (`dS_FO = e_m u^T + u e_m^T`), `w = Q^T u`.
            let u_vec = flo.r_mat.transpose() * &d_vec;
            let w_vec = flo.s_vecs.transpose() * &u_vec;

            // `X = Q^T (d S_FO^{-1/2}) Q`, `X_{ab} = -(q_m[a] w[b] + w[a] q_m[b]) / (sqrt(s_a) sqrt(s_b) (sqrt(s_a)+sqrt(s_b)))`.
            let mut x_mat = DMatrix::<f64>::zeros(n, n);
            for a in 0..n {
                let sa = sqrt_s[a];
                for b in 0..n {
                    let sb = sqrt_s[b];
                    let d_ab = q_m[a] * w_vec[b] + w_vec[a] * q_m[b];
                    x_mat[(a, b)] = -d_ab / (sa * sb * (sa + sb));
                }
            }
            let ds_inv_sqrt = &flo.s_vecs * x_mat * flo.s_vecs.transpose();

            // `dT = (dR) S_FO^{-1/2} + R (d S_FO^{-1/2})`.
            // Note `(dR S_FO^{-1/2})_{jk} = d_vec[j] * S_FO^{-1/2}[m, k]`.
            let mut dt = &flo.r_mat * ds_inv_sqrt;
            for j in 0..n {
                let dj = d_vec[j];
                for k in 0..n {
                    dt[(j, k)] += dj * flo.s_inv_sqrt[(m, k)];
                }
            }

            // Skew-symmetric generator `Omega = T^T dT`.
            let omega = flo.t_mat.transpose() * dt;
            // `dE_SIC^{spin} / da_{m,alpha} = <G, Omega>_F = sum_{i,j} G_{ij} Omega_{ij}`.
            let mut deriv = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    deriv += g_mat[(i, j)] * omega[(i, j)];
                }
            }
            grads[m][axis] = deriv;
        }
    }
    grads
}

/// Automatically seed initial FODs (in Bohr) from Foster–Boys localized orbital centroids
/// `<phi_i | r | phi_i>`, separating any coincident centroids (e.g. concentric core/valence
/// shells on a single atom) along deterministic spherical directions so `S_FO` starts
/// well-conditioned (`min_eig(S_FO) > 1e-4`).
pub fn seed_fods(
    integrals: &MolecularIntegrals<f64>,
    engine: &Engine<f64>,
    c_occ: &DMatrix<f64>,
) -> Result<Vec<[f64; 3]>> {
    let n = c_occ.ncols();
    if n == 0 {
        return Ok(vec![]);
    }
    // Always seed from Foster–Boys because Boys breaks s/p and sigma/pi symmetry into distinct
    // tetrahedral / bond / lone-pair centroids on Ne, H2O, CH4, etc.
    let c_boys = initial_localize(integrals, engine, c_occ, "boys")?;
    let c_ao = &integrals.lowdin * &c_boys;
    let phi_occ = real_product(&c_ao.transpose(), engine.phi());
    let n_pts = engine.grid.len();

    let mut fods = Vec::with_capacity(n);
    let mut spreads = Vec::with_capacity(n);
    for i in 0..n {
        let mut center = [0.0_f64; 3];
        for axis in 0..3 {
            center[axis] = long_sum((0..n_pts).map(|g| {
                let v = phi_occ[(i, g)];
                v * v * engine.grid.weight[g] * engine.grid.points[g][axis]
            }));
        }
        let r2 = long_sum((0..n_pts).map(|g| {
            let v = phi_occ[(i, g)];
            let p = engine.grid.points[g];
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            let dz = p[2] - center[2];
            v * v * engine.grid.weight[g] * (dx * dx + dy * dy + dz * dz)
        }));
        fods.push(center);
        spreads.push(r2.max(0.0).sqrt());
    }

    // Separate any coincident centroids (within 0.15 Bohr) using deterministic Fibonacci-sphere
    // offsets scaled by orbital spread so `S_FO` is well-conditioned.
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    for i in 1..n {
        let mut collides = false;
        for j in 0..i {
            let d2: f64 = (0..3).map(|a| (fods[i][a] - fods[j][a]).powi(2)).sum();
            if d2 < 0.15 * 0.15 {
                collides = true;
                break;
            }
        }
        if collides {
            let k = i as f64;
            let z = 1.0 - 2.0 * ((k + 0.5) / (n as f64 + 1.0));
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * k;
            let dir = [r_xy * theta.cos(), r_xy * theta.sin(), z];
            let shift = (0.3 * spreads[i]).clamp(0.12, 0.45);
            for a in 0..3 {
                fods[i][a] += shift * dir[a];
            }
        }
    }

    // Final safety check: verify `build_flos` succeeds; if `S_FO` is still poorly conditioned,
    // apply a small deterministic radial perturbation.
    if build_flos(&integrals.basis, &integrals.lowdin, c_occ, &fods).is_err() {
        for i in 0..n {
            let k = (i + 1) as f64;
            let z = 1.0 - 2.0 * ((k - 0.5) / (n as f64));
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * k;
            let shift = (0.25 * spreads[i]).clamp(0.1, 0.4);
            fods[i][0] += shift * r_xy * theta.cos();
            fods[i][1] += shift * r_xy * theta.sin();
            fods[i][2] += shift * z;
        }
    }

    Ok(fods)
}

fn pack_fods(fods: &[[f64; 3]]) -> DVector<f64> {
    let mut v = Vec::with_capacity(3 * fods.len());
    for p in fods {
        v.extend_from_slice(p);
    }
    DVector::from_vec(v)
}

fn unpack_fods(v: &DVector<f64>) -> Vec<[f64; 3]> {
    let n = v.len() / 3;
    (0..n)
        .map(|i| [v[3 * i], v[3 * i + 1], v[3 * i + 2]])
        .collect()
}

fn max_fod_force(grads: &[[f64; 3]]) -> f64 {
    grads
        .iter()
        .map(|g| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
        .fold(0.0_f64, f64::max)
}

fn max_displacement(step_vec: &DVector<f64>) -> f64 {
    let n = step_vec.len() / 3;
    let mut max_d = 0.0_f64;
    for i in 0..n {
        let d =
            (step_vec[3 * i].powi(2) + step_vec[3 * i + 1].powi(2) + step_vec[3 * i + 2].powi(2))
                .sqrt();
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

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

/// Optimize FOD positions for a single spin channel at fixed occupied subspace `c_occ` (`m x N`)
/// using L-BFGS with feasibility-guarded Armijo line search and FIRE fallback.
#[allow(clippy::too_many_arguments)]
pub fn optimize_fods(
    basis: &Basis,
    engine: &Engine<f64>,
    lowdin: &DMatrix<f64>,
    functional: &str,
    c_occ: &DMatrix<f64>,
    fods_start: &[[f64; 3]],
    scale: f64,
    local_weights: Option<&[f64]>,
    fod_tolerance: f64,
    max_iterations: usize,
    use_fire_only: bool,
) -> Result<FloOptResult> {
    let n = c_occ.ncols();
    let mut fods_cur = fods_start.to_vec();
    let mut flo_cur = build_flos(basis, lowdin, c_occ, &fods_cur)?;
    let mut eval_cur = evaluate_spin_sic(
        engine,
        lowdin,
        functional,
        &flo_cur.c_flo,
        scale,
        local_weights,
    )?;
    let mut grads_cur = analytical_fod_gradients(&flo_cur, &eval_cur);
    let mut fmax_cur = max_fod_force(&grads_cur);

    if n <= 1 || scale == 0.0 || fmax_cur <= fod_tolerance || max_iterations == 0 {
        return Ok(FloOptResult {
            fods: fods_cur,
            c_flo: flo_cur.c_flo,
            pederson_residual: pederson_residual(&eval_cur.sic_overlap_matrix),
            eval: eval_cur,
            fod_gradients: grads_cur,
            max_fod_grad: fmax_cur,
            min_fo_overlap: flo_cur.s_vals.first().copied().unwrap_or(1.0),
            iterations: 0,
            converged: fmax_cur <= fod_tolerance || n <= 1 || scale == 0.0,
        });
    }

    const LBFGS_MEM: usize = 10;
    const ARMIJO_C1: f64 = 1e-4;
    const MAX_STEP_BOHR: f64 = 0.35;

    let mut x_vec = pack_fods(&fods_cur);
    let mut g_vec = pack_fods(&grads_cur);
    let mut history: VecDeque<(DVector<f64>, DVector<f64>, f64)> =
        VecDeque::with_capacity(LBFGS_MEM);
    let mut iterations = 0usize;
    let mut lbfgs_stalled = use_fire_only;

    // Phase A: L-BFGS with feasibility-guarded Armijo line search.
    if !use_fire_only {
        for iter in 1..=max_iterations {
            iterations = iter;
            let mut p_vec = lbfgs_direction(&g_vec, &history);
            let mut slope = g_vec.dot(&p_vec);
            if !(slope < 0.0) {
                history.clear();
                p_vec = -g_vec.clone();
                slope = g_vec.dot(&p_vec);
            }
            let p_disp = max_displacement(&p_vec);
            let mut step = if p_disp > MAX_STEP_BOHR {
                MAX_STEP_BOHR / p_disp
            } else {
                1.0
            };

            let e0 = eval_cur.total_sic_energy;
            let mut accepted = None;
            for _ in 0..16 {
                let x_try = &x_vec + &p_vec * step;
                let fods_try = unpack_fods(&x_try);
                if let Ok(flo_try) = build_flos(basis, lowdin, c_occ, &fods_try) {
                    let eval_try = evaluate_spin_sic(
                        engine,
                        lowdin,
                        functional,
                        &flo_try.c_flo,
                        scale,
                        local_weights,
                    )?;
                    if eval_try.total_sic_energy <= e0 + ARMIJO_C1 * step * slope
                        || eval_try.total_sic_energy < e0 - 1e-13
                    {
                        accepted = Some((x_try, fods_try, flo_try, eval_try));
                        break;
                    }
                }
                step *= 0.5;
            }

            // Retry with steepest descent if L-BFGS direction failed.
            if accepted.is_none() && !history.is_empty() {
                history.clear();
                p_vec = -g_vec.clone();
                slope = g_vec.dot(&p_vec);
                let p_disp = max_displacement(&p_vec);
                step = if p_disp > MAX_STEP_BOHR {
                    MAX_STEP_BOHR / p_disp
                } else {
                    1.0
                };
                for _ in 0..16 {
                    let x_try = &x_vec + &p_vec * step;
                    let fods_try = unpack_fods(&x_try);
                    if let Ok(flo_try) = build_flos(basis, lowdin, c_occ, &fods_try) {
                        let eval_try = evaluate_spin_sic(
                            engine,
                            lowdin,
                            functional,
                            &flo_try.c_flo,
                            scale,
                            local_weights,
                        )?;
                        if eval_try.total_sic_energy <= e0 + ARMIJO_C1 * step * slope
                            || eval_try.total_sic_energy < e0 - 1e-13
                        {
                            accepted = Some((x_try, fods_try, flo_try, eval_try));
                            break;
                        }
                    }
                    step *= 0.5;
                }
            }

            let Some((x_next, fods_next, flo_next, eval_next)) = accepted else {
                lbfgs_stalled = true;
                break;
            };
            let grads_next = analytical_fod_gradients(&flo_next, &eval_next);
            let g_next = pack_fods(&grads_next);
            let s_vec = &x_next - &x_vec;
            let y_vec = &g_next - &g_vec;
            let sy = s_vec.dot(&y_vec);
            if sy > 1e-16 * s_vec.norm() * y_vec.norm() {
                if history.len() == LBFGS_MEM {
                    history.pop_front();
                }
                history.push_back((s_vec, y_vec, 1.0 / sy));
            }
            x_vec = x_next;
            fods_cur = fods_next;
            flo_cur = flo_next;
            eval_cur = eval_next;
            grads_cur = grads_next;
            g_vec = g_next;
            fmax_cur = max_fod_force(&grads_cur);
            if fmax_cur <= fod_tolerance {
                break;
            }
        }
    }

    // Phase B: FIRE (Fast Inertial Relaxation Engine) fallback or explicit mode.
    if lbfgs_stalled && fmax_cur > fod_tolerance && iterations < max_iterations {
        let mut vel = DVector::<f64>::zeros(3 * n);
        let mut dt = 0.1_f64;
        let dt_max = 1.0_f64;
        let dt_min = 1e-3_f64;
        let mut alpha = 0.1_f64;
        let alpha_start = 0.1_f64;
        let mut n_pos = 0usize;
        const FIRE_MAX_STEP: f64 = 0.15;

        while iterations < max_iterations && fmax_cur > fod_tolerance {
            iterations += 1;
            let f_vec = -&g_vec;
            let p_power = vel.dot(&f_vec);
            if p_power > 0.0 {
                let f_norm = f_vec.norm();
                let v_norm = vel.norm();
                if f_norm > 1e-24 {
                    vel = &vel * (1.0 - alpha) + &f_vec * (alpha * v_norm / f_norm);
                }
                n_pos += 1;
                if n_pos > 5 {
                    dt = (dt * 1.1).min(dt_max);
                    alpha *= 0.99;
                }
            } else {
                vel.fill(0.0);
                dt = (dt * 0.5).max(dt_min);
                alpha = alpha_start;
                n_pos = 0;
            }
            // Semi-implicit Euler step with per-FOD displacement cap.
            vel += &f_vec * dt;
            let mut dx = &vel * dt;
            let dmax = max_displacement(&dx);
            if dmax > FIRE_MAX_STEP {
                dx *= FIRE_MAX_STEP / dmax;
            }
            let x_try = &x_vec + &dx;
            let fods_try = unpack_fods(&x_try);
            if let Ok(flo_try) = build_flos(basis, lowdin, c_occ, &fods_try) {
                let eval_try = evaluate_spin_sic(
                    engine,
                    lowdin,
                    functional,
                    &flo_try.c_flo,
                    scale,
                    local_weights,
                )?;
                let grads_try = analytical_fod_gradients(&flo_try, &eval_try);
                x_vec = x_try;
                fods_cur = fods_try;
                flo_cur = flo_try;
                eval_cur = eval_try;
                grads_cur = grads_try;
                g_vec = pack_fods(&grads_cur);
                fmax_cur = max_fod_force(&grads_cur);
            } else {
                vel.fill(0.0);
                dt = (dt * 0.5).max(dt_min);
            }
        }
    }

    Ok(FloOptResult {
        fods: fods_cur,
        c_flo: flo_cur.c_flo,
        pederson_residual: pederson_residual(&eval_cur.sic_overlap_matrix),
        eval: eval_cur,
        fod_gradients: grads_cur,
        max_fod_grad: fmax_cur,
        min_fo_overlap: flo_cur.s_vals.first().copied().unwrap_or(1.0),
        iterations,
        converged: fmax_cur <= fod_tolerance,
    })
}
