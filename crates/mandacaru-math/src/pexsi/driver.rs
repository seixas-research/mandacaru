//! PEXSI chemical-potential solver and pole-parallel driver for real-symmetric generalized
//! pencils `H C = S C E` (molecular `NAO` and Gamma-point periodic `NAO` supercells).
//!
//! Supports:
//! - Single-node pole parallelism via [`Context::pool`] (deterministic fixed-order pole sum).
//! - Pluggable distributed Level-1/Level-2 pole reduction via [`PoleReducer`] so higher crates
//!   (`mandacaru-communications`) distribute poles across MPI ranks while preserving exact
//!   bit-identity across rank counts.

use super::factor::{count_eigenvalues_below, factor_complex_symmetric};
use super::poles::{recommended_poles, PoleExpansion};
use super::selinv::{extract_on_pattern, selected_inversion};
use super::symbolic::SymbolicFactor;
use crate::sparse::Csc;
use crate::{invalid, Context, Result};
use num_complex::Complex;
use rayon::prelude::*;

/// Configuration for a PEXSI density-matrix evaluation.
#[derive(Clone, Debug)]
pub struct PexsiOptions {
    /// Electronic temperature / Fermi-Dirac smearing width `k_B T = 1 / beta` (Hartree).
    pub width_ha: f64,
    /// Spin degeneracy factor (`2.0` for RKS closed-shell, `1.0` for UKS per spin channel).
    pub degeneracy: f64,
    /// Number of upper-half-plane poles (`None`: automatically selected from `beta * delta_e`).
    pub num_poles: Option<usize>,
    /// Target electron-count tolerance `|N(mu) - n_electrons|`.
    pub electron_tolerance: f64,
    /// Maximum chemical-potential (`mu`) Newton/secant iterations.
    pub max_mu_iterations: usize,
    /// Optional warm-start chemical potential from the previous SCF iteration.
    pub mu_guess: Option<f64>,
    /// Optional known spectral bounds `(e_min, e_max)` (Hartree); estimated by Gershgorin / inertia
    /// if omitted.
    pub spectral_bounds: Option<(f64, f64)>,
}

impl Default for PexsiOptions {
    fn default() -> Self {
        Self {
            width_ha: 1e-3,
            degeneracy: 2.0,
            num_poles: None,
            electron_tolerance: 1e-9,
            max_mu_iterations: 20,
            mu_guess: None,
            spectral_bounds: None,
        }
    }
}

/// Reusable geometry-level PEXSI plan (union sparsity pattern + fill-reducing symbolic factor).
#[derive(Clone, Debug)]
pub struct PexsiPlan {
    pub pattern: Csc<f64>,
    pub symbolic: SymbolicFactor,
}

impl PexsiPlan {
    /// Builds the reusable symbolic PEXSI plan from the sparsity patterns of `H` and `S` and
    /// optional 3D orbital centers `coords` (for geometric nested dissection).
    pub fn build(h: &Csc<f64>, s: &Csc<f64>, coords: Option<&[[f64; 3]]>) -> Result<Self> {
        let pattern = Csc::union_pattern(h, s)?;
        let symbolic = SymbolicFactor::analyze(&pattern, coords)?;
        Ok(Self { pattern, symbolic })
    }
}

/// Output of one PEXSI solve at fixed `(H, S)`: sparse AO density matrix `gamma`, sparse AO
/// energy-weighted density matrix `W`, Mermin entropy contribution `-T S` (Hartree, negative),
/// chemical potential `mu`, electron count `Tr[S gamma]`, and diagnostic counters.
#[derive(Clone, Debug)]
pub struct PexsiOutput {
    pub density: Csc<f64>,
    pub energy_density: Csc<f64>,
    /// Mermin entropy contribution `-T S = T sum_i [f_i ln f_i + (1 - f_i) ln(1 - f_i)] <= 0`
    /// (including `degeneracy`, so free energy is `E_tot + entropy_term`).
    pub entropy_term: f64,
    pub mu: f64,
    pub n_electrons: f64,
    pub spectral_bounds: (f64, f64),
    pub mu_iterations: usize,
    pub pole_evaluations: usize,
    pub num_poles: usize,
}

/// Per-pole evaluation payload on the union sparsity pattern:
/// `[gamma_vals (nnz), w_shift_vals (nnz), entropy_scalar, n_scalar, dn_dmu_scalar]`.
pub type PolePayload = Vec<f64>;

/// Estimates conservative spectral bounds `(e_min, e_max)` of the generalized pencil `(H, S)`
/// using symmetric Gershgorin bounds combined with an estimate of the smallest diagonal of `S`.
pub fn estimate_spectral_bounds(h: &Csc<f64>, s: &Csc<f64>) -> (f64, f64) {
    let n = h.nrows;
    let mut s_diag_min = f64::INFINITY;
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    for c in 0..n {
        let mut s_diag = 0.0;
        let mut s_off = 0.0;
        for idx in s.col_ptr[c]..s.col_ptr[c + 1] {
            let r = s.row_idx[idx];
            if r == c {
                s_diag = s.values[idx];
            } else {
                s_off += s.values[idx].abs();
            }
        }
        let s_lb = (s_diag - s_off).max(0.05 * s_diag.max(1e-3));
        s_diag_min = s_diag_min.min(s_lb);

        let mut h_diag = 0.0;
        let mut h_off = 0.0;
        for idx in h.col_ptr[c]..h.col_ptr[c + 1] {
            let r = h.row_idx[idx];
            if r == c {
                h_diag = h.values[idx];
            } else {
                h_off += h.values[idx].abs();
            }
        }
        h_min = h_min.min(h_diag - h_off);
        h_max = h_max.max(h_diag + h_off);
    }
    let scale = 1.0 / s_diag_min.clamp(1e-3, 1.0);
    let e_min = (h_min * scale).min(-5.0) - 2.0;
    let e_max = (h_max * scale).max(5.0) + 2.0;
    (e_min, e_max)
}

/// Evaluates a single pole `pole_index` at chemical potential `mu`, returning the flattened
/// `PolePayload` `[gamma (nnz), x_gamma (nnz), entropy, n_elec, dn_dmu]`.
pub fn evaluate_single_pole(
    h: &Csc<f64>,
    s: &Csc<f64>,
    plan: &PexsiPlan,
    expansion: &PoleExpansion,
    mu: f64,
    degeneracy: f64,
    pole_index: usize,
) -> Result<PolePayload> {
    let pole = expansion.poles[pole_index];
    let z = pole.shift + Complex::new(mu, 0.0);
    let shifted = s.combine_complex(h, &plan.pattern, z)?;
    let fac = factor_complex_symmetric(&shifted, &plan.symbolic)?;
    let sel = selected_inversion(&fac, &plan.symbolic);
    let g_vals = extract_on_pattern(&sel, &plan.symbolic, &plan.pattern)?;

    let nnz = plan.pattern.nnz();
    let mut payload = vec![0.0_f64; 2 * nnz + 3];
    let mut n_contrib = 0.0_f64;
    let mut dmu_contrib = 0.0_f64;
    let mut ent_contrib = 0.0_f64;

    // Accumulate sparse `gamma`, `x_gamma = (H - mu S) gamma`, and `Tr[S * ...]` simultaneously.
    for c in 0..plan.pattern.ncols {
        let p_start = plan.pattern.col_ptr[c];
        let p_end = plan.pattern.col_ptr[c + 1];
        let mut s_idx = s.col_ptr[c];
        let s_end = s.col_ptr[c + 1];
        for idx in p_start..p_end {
            let r = plan.pattern.row_idx[idx];
            while s_idx < s_end && s.row_idx[s_idx] < r {
                s_idx += 1;
            }
            let s_rc = if s_idx < s_end && s.row_idx[s_idx] == r {
                s.values[s_idx]
            } else {
                0.0
            };
            let g = g_vals[idx];
            let d_rho = degeneracy * (pole.weight_rho * g).im;
            let d_xrho = degeneracy * (pole.weight_x_rho * g).im;
            payload[idx] = d_rho;
            payload[nnz + idx] = d_xrho;
            if s_rc != 0.0 {
                n_contrib += s_rc * d_rho;
                dmu_contrib += s_rc * (degeneracy * (pole.weight_dmu * g).im);
                ent_contrib += s_rc * (degeneracy * (pole.weight_entropy * g).im);
            }
        }
    }
    payload[2 * nnz] = ent_contrib;
    payload[2 * nnz + 1] = n_contrib;
    payload[2 * nnz + 2] = dmu_contrib;
    Ok(payload)
}

/// Solves `(H, S)` for sparse `(gamma, W, -T S, mu)` at target `n_electrons` using single-node
/// `Context::pool()` parallelism across poles (fixed deterministic pole summation order).
pub fn solve_gamma(
    ctx: &Context,
    h: &Csc<f64>,
    s: &Csc<f64>,
    plan: &PexsiPlan,
    n_electrons: f64,
    options: &PexsiOptions,
) -> Result<PexsiOutput> {
    let nnz = plan.pattern.nnz();
    let payload_len = 2 * nnz + 3;
    solve_gamma_with_reducer(ctx, h, s, plan, n_electrons, options, |num_poles, eval| {
        let partials: Vec<Result<PolePayload>> = match ctx.pool() {
            Some(pool) => pool.install(|| (0..num_poles).into_par_iter().map(eval).collect()),
            None => (0..num_poles).map(eval).collect(),
        };
        let mut sum = vec![0.0_f64; payload_len];
        // Fixed index order `0..num_poles` guarantees bit-identity across thread counts!
        for part in partials {
            let p = part?;
            for (dst, src) in sum.iter_mut().zip(p.iter()) {
                *dst += *src;
            }
        }
        Ok(sum)
    })
}

/// Solves `(H, S)` for sparse `(gamma, W, -T S, mu)` using a caller-supplied `pole_reducer`
/// closure (enabling MPI Level-1 pole distribution via `mandacaru-communications::Transport::sum_units`
/// with exact bit-identity across any rank count!).
pub fn solve_gamma_with_reducer<F>(
    ctx: &Context,
    h: &Csc<f64>,
    s: &Csc<f64>,
    plan: &PexsiPlan,
    n_electrons: f64,
    options: &PexsiOptions,
    mut pole_reducer: F,
) -> Result<PexsiOutput>
where
    F: FnMut(usize, &(dyn Fn(usize) -> Result<PolePayload> + Sync)) -> Result<PolePayload>,
{
    let n = plan.symbolic.n;
    if h.nrows != n || s.nrows != n {
        return Err(invalid("PEXSI solve_gamma dimension mismatch"));
    }
    if !(options.width_ha.is_finite() && options.width_ha > 0.0) {
        return Err(invalid(
            "PEXSI requires positive Fermi-Dirac smearing width_ha",
        ));
    }
    if n_electrons < 0.0 || n_electrons > options.degeneracy * n as f64 + 1e-9 {
        return Err(invalid(format!(
            "PEXSI target electron count {n_electrons} out of [0, {}]",
            options.degeneracy * n as f64
        )));
    }

    let beta = 1.0 / options.width_ha;
    let (e_min, e_max) = options
        .spectral_bounds
        .unwrap_or_else(|| estimate_spectral_bounds(h, s));
    let delta_e = (e_max - e_min).max(1.0);
    let num_poles = options
        .num_poles
        .unwrap_or_else(|| recommended_poles(beta, delta_e, 1e-11));

    // Reserve working memory for one sparse factor + selected inverse + output buffers from `ctx`.
    let nnz = plan.pattern.nnz();
    let nnz_l = plan.symbolic.nnz_l();
    let reserve_bytes = (4 * nnz + 4 * nnz_l + 6 * n) * std::mem::size_of::<Complex<f64>>();
    let _reservation = ctx.reserve(reserve_bytes)?;

    let expansion = PoleExpansion::build(beta, delta_e, num_poles)?;
    let active_poles = expansion.poles.len();

    // Step 1: Bracket chemical potential `mu` via fast sparse real-symmetric inertia counts
    // when no warm-start guess is available (or refine bracket around guess).
    let target_states = n_electrons / options.degeneracy;
    let mut mu_lo = e_min;
    let mut mu_hi = e_max;
    let mut mu = if let Some(g) = options.mu_guess {
        g.clamp(e_min, e_max)
    } else {
        // 6 inertia bisections narrow `[mu_lo, mu_hi]` by 64x at negligible cost (real LDL^T!).
        let mut lo = e_min;
        let mut hi = e_max;
        for _ in 0..8 {
            let mid = 0.5 * (lo + hi);
            match count_eigenvalues_below(h, s, &plan.pattern, &plan.symbolic, mid) {
                Ok(below) => {
                    if (below as f64) < target_states {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                    if hi - lo < 0.25 {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        mu_lo = (lo - 10.0 * options.width_ha).max(e_min);
        mu_hi = (hi + 10.0 * options.width_ha).min(e_max);
        0.5 * (lo + hi)
    };

    // Step 2: Safeguarded Newton-Raphson / secant / bisection iteration on `N(mu) = n_electrons`.
    let mut pole_evaluations = 0usize;
    let mut mu_iterations = 0usize;
    let mut have_lo = false;
    let mut have_hi = false;
    let mut prev: Option<(f64, f64)> = None;
    let mut last_payload = vec![0.0_f64; 2 * nnz + 3];
    let mut last_n = 0.0_f64;

    for iter in 0..options.max_mu_iterations {
        ctx.check_cancelled()?;
        mu_iterations = iter + 1;
        let cur_mu = mu;
        let eval_pole = |p_idx: usize| {
            evaluate_single_pole(h, s, plan, &expansion, cur_mu, options.degeneracy, p_idx)
        };
        let combined = pole_reducer(active_poles, &eval_pole)?;
        pole_evaluations += active_poles;

        let n_val = combined[2 * nnz + 1];
        let dn_dmu = combined[2 * nnz + 2];
        let err = n_val - n_electrons;
        last_payload = combined;
        last_n = n_val;

        if err.abs() <= options.electron_tolerance {
            break;
        }
        if err < 0.0 {
            mu_lo = cur_mu;
            have_lo = true;
        } else {
            mu_hi = cur_mu;
            have_hi = true;
        }
        // Check if bracket is already tight to machine precision.
        if have_lo && have_hi && (mu_hi - mu_lo) <= 1e-13 * (1.0 + cur_mu.abs()) {
            break;
        }

        // Propose Newton step (when analytical derivative `dN/dmu` is healthy), else secant,
        // else bisection; always safeguard inside `(mu_lo, mu_hi)` once bracketed!
        let mut step = if dn_dmu.is_finite() && dn_dmu > 1e-8 {
            -err / dn_dmu
        } else if let Some((p_mu, p_err)) = prev {
            let de = err - p_err;
            if de.abs() > 1e-12 {
                -err * (cur_mu - p_mu) / de
            } else {
                0.0
            }
        } else {
            0.0
        };
        // Limit raw Newton jump to avoid jumping outside the pole expansion window.
        let max_jump = (0.25 * delta_e).max(2.0);
        step = step.clamp(-max_jump, max_jump);

        let mut next_mu = cur_mu + step;
        if have_lo && have_hi {
            if !(next_mu > mu_lo && next_mu < mu_hi) || step == 0.0 {
                next_mu = 0.5 * (mu_lo + mu_hi);
            }
        } else if step == 0.0 {
            // Expand toward the missing bracket side using inertia-guided stride.
            let stride = (0.5 * (mu_hi - mu_lo))
                .max(10.0 * options.width_ha)
                .min(5.0);
            next_mu = if err < 0.0 {
                (cur_mu + stride).min(e_max)
            } else {
                (cur_mu - stride).max(e_min)
            };
        } else {
            next_mu = next_mu.clamp(e_min, e_max);
        }

        prev = Some((cur_mu, err));
        mu = next_mu;
    }

    // Reconstruct sparse AO density `gamma` and AO energy-weighted density `W = x_gamma + mu * gamma`.
    let gamma_vals = last_payload[..nnz].to_vec();
    let w_vals: Vec<f64> = (0..nnz)
        .map(|i| last_payload[nnz + i] + mu * gamma_vals[i])
        .collect();
    let entropy_term = last_payload[2 * nnz];

    let density = Csc {
        nrows: n,
        ncols: n,
        col_ptr: plan.pattern.col_ptr.clone(),
        row_idx: plan.pattern.row_idx.clone(),
        values: gamma_vals,
    };
    let energy_density = Csc {
        nrows: n,
        ncols: n,
        col_ptr: plan.pattern.col_ptr.clone(),
        row_idx: plan.pattern.row_idx.clone(),
        values: w_vals,
    };

    Ok(PexsiOutput {
        density,
        energy_density,
        entropy_term,
        mu,
        n_electrons: last_n,
        spectral_bounds: (e_min, e_max),
        mu_iterations,
        pole_evaluations,
        num_poles: active_poles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smearing::{fermi, Smearing};
    use nalgebra::DMatrix;

    #[test]
    fn pexsi_matches_dense_generalized_eigensolve_for_density_energy_density_and_entropy() {
        // 16-site sparse generalized pencil (2D 4x4 metallic lattice with overlap).
        let side = 4usize;
        let n = side * side;
        let mut h_dense = DMatrix::<f64>::zeros(n, n);
        let mut s_dense = DMatrix::<f64>::identity(n, n);
        let mut coords = Vec::with_capacity(n);
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                coords.push([x as f64, y as f64, 0.0]);
                h_dense[(u, u)] = -1.5 + 0.12 * (x as f64 - 1.5) + 0.08 * (y as f64);
                if x + 1 < side {
                    let v = u + 1;
                    h_dense[(u, v)] = -0.65;
                    h_dense[(v, u)] = -0.65;
                    s_dense[(u, v)] = 0.12;
                    s_dense[(v, u)] = 0.12;
                }
                if y + 1 < side {
                    let v = u + side;
                    h_dense[(u, v)] = -0.55;
                    h_dense[(v, u)] = -0.55;
                    s_dense[(u, v)] = 0.10;
                    s_dense[(v, u)] = 0.10;
                }
            }
        }

        let h_sp = Csc::from_dense(&h_dense, 1e-15, true);
        let s_sp = Csc::from_dense(&s_dense, 1e-15, true);
        let plan = PexsiPlan::build(&h_sp, &s_sp, Some(&coords)).unwrap();

        let width_ha = 0.01; // Metallic smearing ~3150 K
        let n_electrons = 14.0;
        let degeneracy = 2.0;
        let ctx = Context::new(Some(2), 128 * 1024 * 1024).unwrap();
        let out = solve_gamma(
            &ctx,
            &h_sp,
            &s_sp,
            &plan,
            n_electrons,
            &PexsiOptions {
                width_ha,
                degeneracy,
                num_poles: None,
                electron_tolerance: 1e-10,
                max_mu_iterations: 20,
                mu_guess: None,
                spectral_bounds: None,
            },
        )
        .unwrap();

        // Exact dense generalized diagonalization reference.
        let se = nalgebra::SymmetricEigen::new(s_dense.clone());
        let inv_sqrt = DMatrix::from_diagonal(&se.eigenvalues.map(|v| 1.0 / v.sqrt()));
        let x = &se.eigenvectors * inv_sqrt * se.eigenvectors.transpose();
        let he = nalgebra::SymmetricEigen::new(&x * &h_dense * &x);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| he.eigenvalues[a].total_cmp(&he.eigenvalues[b]));
        let evals: Vec<f64> = order.iter().map(|&i| he.eigenvalues[i]).collect();
        let c_ao = &x * DMatrix::from_fn(n, n, |r, col| he.eigenvectors[(r, order[col])]);

        let mu_exact = fermi(
            std::slice::from_ref(&evals),
            &[1.0],
            n_electrons,
            Smearing::FermiDirac,
            width_ha,
            degeneracy,
        )
        .unwrap();
        let mut p_exact = DMatrix::<f64>::zeros(n, n);
        let mut w_exact = DMatrix::<f64>::zeros(n, n);
        let mut ent_exact = 0.0_f64;
        for i in 0..n {
            let arg = (evals[i] - mu_exact) / width_ha;
            let occ = degeneracy * Smearing::FermiDirac.occupation(arg);
            ent_exact -= degeneracy * width_ha * Smearing::FermiDirac.entropy(arg);
            let col = c_ao.column(i);
            p_exact += (col * col.transpose()) * occ;
            w_exact += (col * col.transpose()) * (occ * evals[i]);
        }

        // Verify exact match on the sparsity pattern S(H + S) and on all traces!
        assert!(
            (out.mu - mu_exact).abs() < 1e-9,
            "mu: pexsi={} exact={mu_exact}",
            out.mu
        );
        assert!(
            (out.n_electrons - n_electrons).abs() < 1e-9,
            "N: pexsi={} target={n_electrons}",
            out.n_electrons
        );
        assert!(
            (out.entropy_term - ent_exact).abs() < 1e-9,
            "-TS: pexsi={} exact={ent_exact}",
            out.entropy_term
        );
        let band_pexsi = out.density.frobenius_dot(&h_sp).unwrap();
        let band_exact: f64 = p_exact.iter().zip(h_dense.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (band_pexsi - band_exact).abs() < 1e-9,
            "Tr[P H]: pexsi={band_pexsi} exact={band_exact}"
        );
        for c in 0..n {
            for idx in plan.pattern.col_ptr[c]..plan.pattern.col_ptr[c + 1] {
                let r = plan.pattern.row_idx[idx];
                let dp = (out.density.values[idx] - p_exact[(r, c)]).abs();
                let dw = (out.energy_density.values[idx] - w_exact[(r, c)]).abs();
                assert!(dp < 1e-9, "P({r},{c}) err={dp:.3e}");
                assert!(dw < 1e-9, "W({r},{c}) err={dw:.3e}");
            }
        }
        assert_eq!(ctx.memory_used(), 0);
    }
}
