//! Periodic `MBD@rsSCS` with Ewald $T_{\text{LR}}(\mathbf{k})$, IBZ $\mathbf{k}$-mesh,
//! and analytical nuclear forces & crystal stress tensor (`Bucko2016` Appendix C).

use crate::mbd::{
    gould_remap_energy_and_weight, t_bare_and_grad, t_gg_and_grad, AimParameters, FrequencyGrid,
    MbdKPoint, MbdOptions, MbdResult, DEFAULT_R_SR_CUT_ANGSTROM, FERMI_D,
};
use crate::ts::{fermi_damping, ANGSTROM_TO_BOHR};
use mandacaru_math::{
    linalg::eigen,
    units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV},
    Error, Geometry, Result,
};
use nalgebra::{DMatrix, Vector3};
use num_complex::Complex64 as C64;
use std::f64::consts::PI;

/// Periodic cell geometry with direct, fractional, and reciprocal basis vectors.
struct PeriodicCell {
    a: [Vector3<f64>; 3],
    b_no_2pi: [Vector3<f64>; 3],
    b_recip: [Vector3<f64>; 3],
    volume: f64,
    pbc: [bool; 3],
}

impl PeriodicCell {
    fn from_geometry(geometry: &Geometry) -> Result<Self> {
        let cell = geometry.cell();
        let pbc = geometry.pbc();
        let a = [
            Vector3::new(cell[0][0], cell[0][1], cell[0][2]),
            Vector3::new(cell[1][0], cell[1][1], cell[1][2]),
            Vector3::new(cell[2][0], cell[2][1], cell[2][2]),
        ];
        let volume = a[0].cross(&a[1]).dot(&a[2]).abs();
        if !volume.is_finite() || volume <= 1e-12 {
            return Err(Error::Invalid(
                "periodic cell volume must be positive and finite for MBD@rsSCS".into(),
            ));
        }
        let signed_vol = a[0].cross(&a[1]).dot(&a[2]);
        let b_no_2pi = [
            a[1].cross(&a[2]) / signed_vol,
            a[2].cross(&a[0]) / signed_vol,
            a[0].cross(&a[1]) / signed_vol,
        ];
        let b_recip = [
            b_no_2pi[0] * (2.0 * PI),
            b_no_2pi[1] * (2.0 * PI),
            b_no_2pi[2] * (2.0 * PI),
        ];
        Ok(Self {
            a,
            b_no_2pi,
            b_recip,
            volume,
            pbc,
        })
    }

    fn all_periodic(&self) -> bool {
        self.pbc[0] && self.pbc[1] && self.pbc[2]
    }

    /// Fractional centering shift `n_center` for `d_vec` and bounding box half-widths `n_half`
    /// guaranteed to cover all lattice images with `|d_vec - L| <= r_cut`.
    fn lattice_bounds(&self, d_vec: Vector3<f64>, r_cut: f64) -> ([i32; 3], [i32; 3]) {
        let mut n_center = [0_i32; 3];
        let mut n_half = [0_i32; 3];
        for m in 0..3 {
            if self.pbc[m] {
                let frac = self.b_no_2pi[m].dot(&d_vec);
                n_center[m] = frac.round() as i32;
                n_half[m] = (r_cut * self.b_no_2pi[m].norm() + 0.5).ceil() as i32;
            }
        }
        (n_center, n_half)
    }

    fn lattice_vector(&self, n1: i32, n2: i32, n3: i32) -> Vector3<f64> {
        self.a[0] * (n1 as f64) + self.a[1] * (n2 as f64) + self.a[2] * (n3 as f64)
    }
}

/// Build or validate the $\mathbf{k}$-point mesh for periodic MBD.
fn build_k_points(cell: &PeriodicCell, options: &MbdOptions) -> Result<Vec<MbdKPoint>> {
    if let Some(ref kpts) = options.k_points {
        if kpts.is_empty() {
            return Err(Error::Invalid("mbd k_points must not be empty".into()));
        }
        let mut sum_w = 0.0;
        for kp in kpts {
            if !kp.weight.is_finite()
                || kp.weight <= 0.0
                || kp.k_cart.iter().any(|x| !x.is_finite())
            {
                return Err(Error::Invalid(
                    "mbd k_points must have finite coordinates and positive weights".into(),
                ));
            }
            sum_w += kp.weight;
        }
        if (sum_w - 1.0).abs() > 1e-6 {
            return Err(Error::Invalid(format!(
                "mbd k_points weights must sum to 1.0, got {sum_w:.8}"
            )));
        }
        return Ok(kpts.clone());
    }

    let grid = options.kpts.unwrap_or([1, 1, 1]);
    if grid.contains(&0) {
        return Err(Error::Invalid(format!(
            "mbd kpts dimensions must all be >= 1, got {grid:?}"
        )));
    }
    let total = grid[0] * grid[1] * grid[2];
    let w = 1.0 / (total as f64);
    let mut out = Vec::with_capacity(total);
    for i1 in 0..grid[0] {
        let f1 = (i1 as f64) / (grid[0] as f64);
        for i2 in 0..grid[1] {
            let f2 = (i2 as f64) / (grid[1] as f64);
            for i3 in 0..grid[2] {
                let f3 = (i3 as f64) / (grid[2] as f64);
                let k_vec = cell.b_recip[0] * f1 + cell.b_recip[1] * f2 + cell.b_recip[2] * f3;
                out.push(MbdKPoint {
                    k_cart: [k_vec.x, k_vec.y, k_vec.z],
                    weight: w,
                });
            }
        }
    }
    Ok(out)
}

/// Precomputed active short-range image pair for $T_{\text{SR}}$ (frequency-independent geometry).
struct SrPair {
    i: usize,
    j: usize,
    r_vec: [f64; 3],
    r: f64,
    one_minus_f: f64,
    f_prime: f64,
}

fn collect_sr_pairs(
    positions: &[[f64; 3]],
    cell: &PeriodicCell,
    aim: &AimParameters,
    beta: f64,
    r_sr_cut: f64,
) -> Result<Vec<SrPair>> {
    let n = positions.len();
    let max_r_vdw = aim.r_vdw.iter().copied().fold(0.0_f64, f64::max);
    // fermi_damping returns (1.0, 0.0) identically when d*(r/s_vdw - 1) > 80.0
    let max_active_r = r_sr_cut.min(2.0 * beta * max_r_vdw * (1.0 + 80.0 / FERMI_D) + 1e-6);

    let mut pairs = Vec::new();
    for i in 0..n {
        for j in i..n {
            let d_vec = Vector3::new(
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            );
            let r_vdw_sum = aim.r_vdw[i] + aim.r_vdw[j];
            let pair_cut = max_active_r.min(beta * r_vdw_sum * (1.0 + 80.0 / FERMI_D) + 1e-6);
            let (nc, nh) = cell.lattice_bounds(d_vec, pair_cut);

            for n1 in (nc[0] - nh[0])..=(nc[0] + nh[0]) {
                for n2 in (nc[1] - nh[1])..=(nc[1] + nh[1]) {
                    for n3 in (nc[2] - nh[2])..=(nc[2] + nh[2]) {
                        if i == j && n1 == 0 && n2 == 0 && n3 == 0 {
                            continue;
                        }
                        let l_vec = cell.lattice_vector(n1, n2, n3);
                        let r_v = d_vec - l_vec;
                        let r = r_v.norm();
                        if r < 1e-12 {
                            return Err(Error::Invalid(format!(
                                "atoms {i} and {j} are coincident under PBC (distance {r} Bohr)"
                            )));
                        }
                        if r > pair_cut {
                            continue;
                        }
                        let (f_damp, f_prime) = fermi_damping(r, r_vdw_sum, beta, FERMI_D);
                        let one_minus_f = 1.0 - f_damp;
                        if one_minus_f > 0.0 || f_prime != 0.0 {
                            pairs.push(SrPair {
                                i,
                                j,
                                r_vec: [r_v.x, r_v.y, r_v.z],
                                r,
                                one_minus_f,
                                f_prime,
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(pairs)
}

struct PeriodicScreenedParams {
    alpha_0: Vec<f64>,
    c6: Vec<f64>,
    omega: Vec<f64>,
    r_vdw: Vec<f64>,
    d_alpha_0_pos: Vec<Vec<[f64; 3]>>,
    d_omega_pos: Vec<Vec<[f64; 3]>>,
    d_r_vdw_pos: Vec<Vec<[f64; 3]>>,
    d_alpha_0_strain: Vec<[[f64; 3]; 3]>,
    d_omega_strain: Vec<[[f64; 3]; 3]>,
    d_r_vdw_strain: Vec<[[f64; 3]; 3]>,
}

struct SrFreqResult {
    alpha_iso: Vec<f64>,
    d_pos: Vec<Vec<[f64; 3]>>,
    d_strain: Vec<[[f64; 3]; 3]>,
}

fn solve_periodic_rs_scs_at_freq(
    n: usize,
    pairs: &[SrPair],
    aim: &AimParameters,
    u: f64,
    need_grad: bool,
) -> Result<SrFreqResult> {
    let dim = 3 * n;
    let alpha_iu = aim.alpha_at_iu(u);
    let sigma_coeff = (2.0 / PI).sqrt() / 3.0;
    let sigmas: Vec<f64> = alpha_iu.iter().map(|&a| (sigma_coeff * a).cbrt()).collect();

    let mut b_mat = DMatrix::<f64>::zeros(dim, dim);
    for i in 0..n {
        let inv_a = 1.0 / alpha_iu[i];
        for mu in 0..3 {
            b_mat[(3 * i + mu, 3 * i + mu)] = inv_a;
        }
    }

    let mut dt_pos = if need_grad {
        vec![[[[0.0; 3]; 3]; 3]; n * n]
    } else {
        Vec::new()
    };
    let mut dt_strain = if need_grad {
        vec![[[0.0; 3]; 3]; n * n * 9]
    } else {
        Vec::new()
    };

    for pair in pairs {
        let i = pair.i;
        let j = pair.j;
        let sigma_ij = (sigmas[i] * sigmas[i] + sigmas[j] * sigmas[j]).sqrt();
        let (t_gg, dt_gg) = t_gg_and_grad(pair.r_vec, pair.r, sigma_ij);

        for mu in 0..3 {
            for nu in 0..3 {
                let val = pair.one_minus_f * t_gg[mu][nu];
                b_mat[(3 * i + mu, 3 * j + nu)] += val;
                if i != j {
                    b_mat[(3 * j + nu, 3 * i + mu)] += val;
                }
            }
        }

        if need_grad {
            let inv_r = 1.0 / pair.r;
            let mut d_r = [[[0.0; 3]; 3]; 3];
            for mu in 0..3 {
                for nu in 0..3 {
                    for g in 0..3 {
                        d_r[mu][nu][g] = -pair.f_prime * pair.r_vec[g] * inv_r * t_gg[mu][nu]
                            + pair.one_minus_f * dt_gg[mu][nu][g];
                    }
                }
            }

            if i != j {
                for mu in 0..3 {
                    for nu in 0..3 {
                        for g in 0..3 {
                            let val = d_r[mu][nu][g];
                            dt_pos[i * n + j][mu][nu][g] += val;
                            dt_pos[j * n + i][mu][nu][g] -= val;
                        }
                    }
                }
            }

            for g in 0..3 {
                for d in 0..3 {
                    let rd = pair.r_vec[d];
                    let idx_ij = (i * n + j) * 9 + g * 3 + d;
                    let idx_ji = (j * n + i) * 9 + g * 3 + d;
                    for mu in 0..3 {
                        for nu in 0..3 {
                            let val = d_r[mu][nu][g] * rd;
                            dt_strain[idx_ij][mu][nu] += val;
                            if i != j {
                                dt_strain[idx_ji][nu][mu] += val;
                            }
                        }
                    }
                }
            }
        }
    }

    let a_mat = b_mat.try_inverse().ok_or_else(|| {
        Error::Kernel("periodic short-range screening matrix B(iu) is singular".into())
    })?;

    let mut alpha_iso = vec![0.0; n];
    for p in 0..n {
        let mut sum = 0.0;
        for q in 0..n {
            for alpha in 0..3 {
                sum += a_mat[(3 * p + alpha, 3 * q + alpha)];
            }
        }
        alpha_iso[p] = sum / 3.0;
    }

    if !need_grad {
        return Ok(SrFreqResult {
            alpha_iso,
            d_pos: Vec::new(),
            d_strain: Vec::new(),
        });
    }

    // S_j^{nu, alpha} = sum_q A_{qj}^{alpha, nu}
    let mut s_col = vec![[[0.0; 3]; 3]; n];
    for j in 0..n {
        for q in 0..n {
            for alpha in 0..3 {
                for nu in 0..3 {
                    s_col[j][nu][alpha] += a_mat[(3 * q + alpha, 3 * j + nu)];
                }
            }
        }
    }

    // Position derivative: d(alpha_p^iso)/dR_a^gamma
    let mut d_pos = vec![vec![[0.0; 3]; n]; n];
    for a in 0..n {
        for g in 0..3 {
            let mut u_vec = [[0.0; 3]; 3];
            let mut v_vec = vec![[[0.0; 3]; 3]; n];
            for j in 0..n {
                if j == a {
                    continue;
                }
                let d_aj = &dt_pos[a * n + j];
                for mu in 0..3 {
                    for nu in 0..3 {
                        let d_val = d_aj[mu][nu][g];
                        for alpha in 0..3 {
                            u_vec[mu][alpha] += d_val * s_col[j][nu][alpha];
                            v_vec[j][nu][alpha] += d_val * s_col[a][mu][alpha];
                        }
                    }
                }
            }
            for p in 0..n {
                let mut acc = 0.0;
                for alpha in 0..3 {
                    for mu in 0..3 {
                        acc += a_mat[(3 * p + alpha, 3 * a + mu)] * u_vec[mu][alpha];
                    }
                }
                for j in 0..n {
                    if j == a {
                        continue;
                    }
                    for alpha in 0..3 {
                        for nu in 0..3 {
                            acc += a_mat[(3 * p + alpha, 3 * j + nu)] * v_vec[j][nu][alpha];
                        }
                    }
                }
                d_pos[p][a][g] = -acc / 3.0;
            }
        }
    }

    // Strain derivative: d(alpha_p^iso)/deps_{gamma, delta}
    let mut d_strain = vec![[[0.0; 3]; 3]; n];
    for g in 0..3 {
        for d in 0..3 {
            let mut u_i = vec![[[0.0; 3]; 3]; n];
            for i in 0..n {
                for j in 0..n {
                    let block = &dt_strain[(i * n + j) * 9 + g * 3 + d];
                    for mu in 0..3 {
                        for nu in 0..3 {
                            let val = block[mu][nu];
                            for alpha in 0..3 {
                                u_i[i][mu][alpha] += val * s_col[j][nu][alpha];
                            }
                        }
                    }
                }
            }
            for p in 0..n {
                let mut acc = 0.0;
                for i in 0..n {
                    for alpha in 0..3 {
                        for mu in 0..3 {
                            acc += a_mat[(3 * p + alpha, 3 * i + mu)] * u_i[i][mu][alpha];
                        }
                    }
                }
                d_strain[p][g][d] = -acc / 3.0;
            }
        }
    }

    Ok(SrFreqResult {
        alpha_iso,
        d_pos,
        d_strain,
    })
}

fn compute_periodic_screened_params(
    positions: &[[f64; 3]],
    cell: &PeriodicCell,
    aim: &AimParameters,
    freq_grid: &FrequencyGrid,
    beta: f64,
    r_sr_cut: f64,
    need_grad: bool,
) -> Result<PeriodicScreenedParams> {
    let n = positions.len();
    let pairs = collect_sr_pairs(positions, cell, aim, beta, r_sr_cut)?;

    let res0 = solve_periodic_rs_scs_at_freq(n, &pairs, aim, 0.0, need_grad)?;
    for (p, &a0) in res0.alpha_iso.iter().enumerate() {
        if !a0.is_finite() || a0 <= 0.0 {
            return Err(Error::Kernel(format!(
                "non-positive screened static polarizability for atom {p}: {a0}"
            )));
        }
    }

    let mut c6 = vec![0.0; n];
    let mut d_c6_pos = if need_grad {
        vec![vec![[0.0; 3]; n]; n]
    } else {
        Vec::new()
    };
    let mut d_c6_strain = if need_grad {
        vec![[[0.0; 3]; 3]; n]
    } else {
        Vec::new()
    };

    for (&u_q, &w_q) in freq_grid.u.iter().zip(freq_grid.w_eff.iter()) {
        let res_q = solve_periodic_rs_scs_at_freq(n, &pairs, aim, u_q, need_grad)?;
        let pref = (3.0 / PI) * w_q;
        for p in 0..n {
            c6[p] += pref * res_q.alpha_iso[p] * res_q.alpha_iso[p];
            if need_grad {
                let d_pref = (6.0 / PI) * w_q * res_q.alpha_iso[p];
                for a in 0..n {
                    for g in 0..3 {
                        d_c6_pos[p][a][g] += d_pref * res_q.d_pos[p][a][g];
                    }
                }
                for g in 0..3 {
                    for d in 0..3 {
                        d_c6_strain[p][g][d] += d_pref * res_q.d_strain[p][g][d];
                    }
                }
            }
        }
    }

    let mut omega = vec![0.0; n];
    let mut r_vdw = vec![0.0; n];
    let mut d_omega_pos = if need_grad {
        vec![vec![[0.0; 3]; n]; n]
    } else {
        Vec::new()
    };
    let mut d_r_vdw_pos = if need_grad {
        vec![vec![[0.0; 3]; n]; n]
    } else {
        Vec::new()
    };
    let mut d_omega_strain = if need_grad {
        vec![[[0.0; 3]; 3]; n]
    } else {
        Vec::new()
    };
    let mut d_r_vdw_strain = if need_grad {
        vec![[[0.0; 3]; 3]; n]
    } else {
        Vec::new()
    };

    for p in 0..n {
        let a0 = res0.alpha_iso[p];
        omega[p] = (4.0 / 3.0) * c6[p] / (a0 * a0);
        r_vdw[p] = aim.r_vdw[p] * (a0 / aim.alpha_0[p]).cbrt();
        if need_grad {
            for a in 0..n {
                for g in 0..3 {
                    d_omega_pos[p][a][g] = (4.0 / 3.0) * d_c6_pos[p][a][g] / (a0 * a0)
                        - 2.0 * omega[p] * res0.d_pos[p][a][g] / a0;
                    d_r_vdw_pos[p][a][g] = (r_vdw[p] / (3.0 * a0)) * res0.d_pos[p][a][g];
                }
            }
            for g in 0..3 {
                for d in 0..3 {
                    d_omega_strain[p][g][d] = (4.0 / 3.0) * d_c6_strain[p][g][d] / (a0 * a0)
                        - 2.0 * omega[p] * res0.d_strain[p][g][d] / a0;
                    d_r_vdw_strain[p][g][d] = (r_vdw[p] / (3.0 * a0)) * res0.d_strain[p][g][d];
                }
            }
        }
    }

    Ok(PeriodicScreenedParams {
        alpha_0: res0.alpha_iso,
        c6,
        omega,
        r_vdw,
        d_alpha_0_pos: res0.d_pos,
        d_omega_pos,
        d_r_vdw_pos,
        d_alpha_0_strain: res0.d_strain,
        d_omega_strain,
        d_r_vdw_strain,
    })
}

/// Real-space Ewald bare-dipole kernel $-\partial_\alpha\partial_\beta (\operatorname{erfc}(\gamma r)/r)$
/// and its spatial gradient $\partial T^{\alpha\beta} / \partial r_\lambda$.
#[inline]
fn t_ewald_real_and_grad(
    r_vec: [f64; 3],
    r: f64,
    gamma: f64,
) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let r2 = r * r;
    let inv_r3 = 1.0 / (r2 * r);
    let inv_r5 = inv_r3 / r2;
    let inv_r7 = inv_r5 / r2;

    let zeta = gamma * r;
    let zeta2 = zeta * zeta;
    let erfc_z = libm::erfc(zeta);
    let exp_term = (2.0 * zeta / PI.sqrt()) * (-zeta2).exp();

    let b_coeff = (erfc_z + exp_term) * inv_r3;
    let c_coeff = (3.0 * erfc_z + exp_term * (3.0 + 2.0 * zeta2)) * inv_r5;
    let d_coeff = (15.0 * erfc_z + exp_term * (15.0 + 10.0 * zeta2 + 4.0 * zeta2 * zeta2)) * inv_r7;

    let mut t = [[0.0; 3]; 3];
    let mut dt = [[[0.0; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let delta_ab = if a == b { 1.0 } else { 0.0 };
            t[a][b] = b_coeff * delta_ab - c_coeff * r_vec[a] * r_vec[b];
            for l in 0..3 {
                let d_ab_rl = if a == b { r_vec[l] } else { 0.0 };
                let d_al_rb = if a == l { r_vec[b] } else { 0.0 };
                let d_bl_ra = if b == l { r_vec[a] } else { 0.0 };
                dt[a][b][l] = -c_coeff * (d_ab_rl + d_al_rb + d_bl_ra)
                    + d_coeff * r_vec[a] * r_vec[b] * r_vec[l];
            }
        }
    }
    (t, dt)
}

/// Complex Hermitian long-range dipole tensor $T_{\text{LR}}(\mathbf{k})$ and its derivatives.
struct PeriodicLongRangeTensor {
    t_lr: DMatrix<C64>,
    explicit_pos: Vec<[[[C64; 3]; 3]; 3]>,
    explicit_strain: Vec<[[C64; 3]; 3]>,
    d_s: Vec<[[C64; 3]; 3]>,
}

fn build_periodic_t_lr(
    positions: &[[f64; 3]],
    cell: &PeriodicCell,
    r_vdw_screened: &[f64],
    beta: f64,
    k_cart: [f64; 3],
    ewald_gamma: f64,
    need_grad: bool,
) -> PeriodicLongRangeTensor {
    let n = positions.len();
    let dim = 3 * n;
    let mut t_lr = DMatrix::<C64>::zeros(dim, dim);
    let mut explicit_pos = if need_grad {
        vec![[[[C64::new(0.0, 0.0); 3]; 3]; 3]; n * n]
    } else {
        Vec::new()
    };
    let mut explicit_strain = if need_grad {
        vec![[[C64::new(0.0, 0.0); 3]; 3]; n * n * 9]
    } else {
        Vec::new()
    };
    let mut d_s = if need_grad {
        vec![[[C64::new(0.0, 0.0); 3]; 3]; n * n]
    } else {
        Vec::new()
    };

    let k_vec = Vector3::new(k_cart[0], k_cart[1], k_cart[2]);
    let all_pbc = cell.all_periodic();
    let r_ewald = if all_pbc { 6.5 / ewald_gamma } else { 0.0 };

    let max_r_vdw = r_vdw_screened.iter().copied().fold(0.0_f64, f64::max);
    let max_corr_r = 2.0 * beta * max_r_vdw * (1.0 + 80.0 / FERMI_D) + 1e-6;
    let r_direct_cut = if all_pbc {
        r_ewald.max(max_corr_r)
    } else {
        DEFAULT_R_SR_CUT_ANGSTROM * ANGSTROM_TO_BOHR
    };

    // 1. Real-space Ewald + short-range Fermi damping correction (or direct sum for 1D/2D)
    for i in 0..n {
        for j in i..n {
            let d_vec = Vector3::new(
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            );
            let r_sum = r_vdw_screened[i] + r_vdw_screened[j];
            let s_vdw = beta * r_sum;
            let pair_corr_cut = if all_pbc {
                max_corr_r.min(s_vdw * (1.0 + 80.0 / FERMI_D) + 1e-6)
            } else {
                r_direct_cut
            };
            let pair_cut = r_ewald.max(pair_corr_cut);
            let (nc, nh) = cell.lattice_bounds(d_vec, pair_cut);

            for n1 in (nc[0] - nh[0])..=(nc[0] + nh[0]) {
                for n2 in (nc[1] - nh[1])..=(nc[1] + nh[1]) {
                    for n3 in (nc[2] - nh[2])..=(nc[2] + nh[2]) {
                        if i == j && n1 == 0 && n2 == 0 && n3 == 0 {
                            continue;
                        }
                        let l_vec = cell.lattice_vector(n1, n2, n3);
                        let r_v = d_vec - l_vec;
                        let r = r_v.norm();
                        if r > pair_cut || r < 1e-12 {
                            continue;
                        }

                        let k_dot_l = k_vec.dot(&l_vec);
                        let phase = C64::from_polar(1.0, -k_dot_l);
                        let r_arr = [r_v.x, r_v.y, r_v.z];

                        let mut block = [[0.0; 3]; 3];
                        let mut dblock = [[[0.0; 3]; 3]; 3];

                        if all_pbc && r <= r_ewald {
                            let (t_ew, dt_ew) = t_ewald_real_and_grad(r_arr, r, ewald_gamma);
                            for mu in 0..3 {
                                for nu in 0..3 {
                                    block[mu][nu] += t_ew[mu][nu];
                                    if need_grad {
                                        for l in 0..3 {
                                            dblock[mu][nu][l] += dt_ew[mu][nu][l];
                                        }
                                    }
                                }
                            }
                        }

                        if r <= pair_corr_cut {
                            let (f_damp, f_prime) = fermi_damping(r, r_sum, beta, FERMI_D);
                            let coeff = if all_pbc { f_damp - 1.0 } else { f_damp };
                            if coeff != 0.0 || f_prime != 0.0 {
                                let (t_bare, dt_bare) = t_bare_and_grad(r_arr, r);
                                for mu in 0..3 {
                                    for nu in 0..3 {
                                        block[mu][nu] += coeff * t_bare[mu][nu];
                                    }
                                }
                                if need_grad {
                                    let inv_r = 1.0 / r;
                                    let df_ds = -(r / s_vdw) * f_prime;
                                    for mu in 0..3 {
                                        for nu in 0..3 {
                                            d_s[i * n + j][mu][nu] +=
                                                phase * (df_ds * t_bare[mu][nu]);
                                            if i != j {
                                                d_s[j * n + i][nu][mu] +=
                                                    phase.conj() * (df_ds * t_bare[mu][nu]);
                                            }
                                            for l in 0..3 {
                                                dblock[mu][nu][l] +=
                                                    f_prime * r_arr[l] * inv_r * t_bare[mu][nu]
                                                        + coeff * dt_bare[mu][nu][l];
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        for mu in 0..3 {
                            for nu in 0..3 {
                                let cval = phase * block[mu][nu];
                                t_lr[(3 * i + mu, 3 * j + nu)] += cval;
                                if i != j {
                                    t_lr[(3 * j + nu, 3 * i + mu)] += cval.conj();
                                }
                            }
                        }

                        if need_grad {
                            if i != j {
                                for mu in 0..3 {
                                    for nu in 0..3 {
                                        for l in 0..3 {
                                            let dval = phase * dblock[mu][nu][l];
                                            explicit_pos[i * n + j][mu][nu][l] += dval;
                                            explicit_pos[j * n + i][nu][mu][l] -= dval.conj();
                                        }
                                    }
                                }
                            }
                            for g in 0..3 {
                                for d in 0..3 {
                                    let rd = r_arr[d];
                                    let idx_ij = (i * n + j) * 9 + g * 3 + d;
                                    let idx_ji = (j * n + i) * 9 + g * 3 + d;
                                    for mu in 0..3 {
                                        for nu in 0..3 {
                                            let sval = phase * (dblock[mu][nu][g] * rd);
                                            explicit_strain[idx_ij][mu][nu] += sval;
                                            if i != j {
                                                explicit_strain[idx_ji][nu][mu] += sval.conj();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Ewald self-term and reciprocal-space sum (for 3D periodic cells)
    if all_pbc {
        let self_coeff = -4.0 * ewald_gamma.powi(3) / (3.0 * PI.sqrt());
        for i in 0..n {
            for mu in 0..3 {
                t_lr[(3 * i + mu, 3 * i + mu)] += C64::new(self_coeff, 0.0);
            }
        }

        let g_cut = 12.5 * ewald_gamma;
        let g_cut2 = g_cut * g_cut;
        let inv_4g2 = 1.0 / (4.0 * ewald_gamma * ewald_gamma);
        let pref = 4.0 * PI / cell.volume;

        let m_center = [
            -(cell.a[0].dot(&k_vec) / (2.0 * PI)).round() as i32,
            -(cell.a[1].dot(&k_vec) / (2.0 * PI)).round() as i32,
            -(cell.a[2].dot(&k_vec) / (2.0 * PI)).round() as i32,
        ];
        let m_half = [
            (g_cut * cell.a[0].norm() / (2.0 * PI) + 0.5).ceil() as i32,
            (g_cut * cell.a[1].norm() / (2.0 * PI) + 0.5).ceil() as i32,
            (g_cut * cell.a[2].norm() / (2.0 * PI) + 0.5).ceil() as i32,
        ];

        for m1 in (m_center[0] - m_half[0])..=(m_center[0] + m_half[0]) {
            for m2 in (m_center[1] - m_half[1])..=(m_center[1] + m_half[1]) {
                for m3 in (m_center[2] - m_half[2])..=(m_center[2] + m_half[2]) {
                    let q_vec = cell.b_recip[0] * (m1 as f64)
                        + cell.b_recip[1] * (m2 as f64)
                        + cell.b_recip[2] * (m3 as f64)
                        + k_vec;
                    let q2 = q_vec.norm_squared();
                    if q2 < 1e-20 || q2 > g_cut2 {
                        continue;
                    }
                    let q_arr = [q_vec.x, q_vec.y, q_vec.z];
                    let exp_q = (-q2 * inv_4g2).exp();
                    let w_pref = pref * exp_q / q2;

                    let mut w_mat = [[0.0; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            w_mat[a][b] = w_pref * q_arr[a] * q_arr[b];
                        }
                    }

                    let mut dw_deps = [[[0.0; 3]; 3]; 9];
                    if need_grad {
                        let q_fac = 2.0 * (1.0 / q2 + inv_4g2);
                        for g in 0..3 {
                            for d in 0..3 {
                                let delta_gd = if g == d { 1.0 } else { 0.0 };
                                let scalar_fac = -delta_gd + q_fac * q_arr[g] * q_arr[d];
                                for a in 0..3 {
                                    for b in 0..3 {
                                        let d_ad = if a == d { q_arr[g] * q_arr[b] } else { 0.0 };
                                        let d_bd = if b == d { q_arr[a] * q_arr[g] } else { 0.0 };
                                        dw_deps[g * 3 + d][a][b] =
                                            w_mat[a][b] * scalar_fac - w_pref * (d_ad + d_bd);
                                    }
                                }
                            }
                        }
                    }

                    for i in 0..n {
                        for j in i..n {
                            let d_vec = Vector3::new(
                                positions[i][0] - positions[j][0],
                                positions[i][1] - positions[j][1],
                                positions[i][2] - positions[j][2],
                            );
                            let q_dot_d = q_vec.dot(&d_vec);
                            let phase = C64::from_polar(1.0, -q_dot_d);

                            for mu in 0..3 {
                                for nu in 0..3 {
                                    let cval = phase * w_mat[mu][nu];
                                    t_lr[(3 * i + mu, 3 * j + nu)] += cval;
                                    if i != j {
                                        t_lr[(3 * j + nu, 3 * i + mu)] += cval.conj();
                                    }
                                }
                            }

                            if need_grad {
                                if i != j {
                                    // d/dR_i exp(-i q.(R_i - R_j)) = -i q_l exp(-i q.(R_i - R_j))
                                    let minus_i_phase = C64::new(phase.im, -phase.re);
                                    for mu in 0..3 {
                                        for nu in 0..3 {
                                            for l in 0..3 {
                                                let dval =
                                                    minus_i_phase * (q_arr[l] * w_mat[mu][nu]);
                                                explicit_pos[i * n + j][mu][nu][l] += dval;
                                                explicit_pos[j * n + i][nu][mu][l] -= dval.conj();
                                            }
                                        }
                                    }
                                }
                                for gd in 0..9 {
                                    let idx_ij = (i * n + j) * 9 + gd;
                                    let idx_ji = (j * n + i) * 9 + gd;
                                    for mu in 0..3 {
                                        for nu in 0..3 {
                                            let sval = phase * dw_deps[gd][mu][nu];
                                            explicit_strain[idx_ij][mu][nu] += sval;
                                            if i != j {
                                                explicit_strain[idx_ji][nu][mu] += sval.conj();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Enforce exact Hermiticity: T_LR(k) = 0.5 * (T_LR(k) + T_LR(k)^dagger)
    for r in 0..dim {
        t_lr[(r, r)] = C64::new(t_lr[(r, r)].re, 0.0);
        for c in (r + 1)..dim {
            let avg = 0.5 * (t_lr[(r, c)] + t_lr[(c, r)].conj());
            t_lr[(r, c)] = avg;
            t_lr[(c, r)] = avg.conj();
        }
    }

    PeriodicLongRangeTensor {
        t_lr,
        explicit_pos,
        explicit_strain,
        d_s,
    }
}

/// Accumulate nuclear position and cell strain gradients from
/// $\operatorname{Tr}[P(\mathbf{k}) \, \partial T_{\text{LR}}(\mathbf{k}) / \partial \xi]$.
fn accumulate_periodic_t_lr_grad(
    grad_pos: &mut [[f64; 3]],
    grad_strain: &mut [[f64; 3]; 3],
    weight_mat: &DMatrix<C64>,
    lr: &PeriodicLongRangeTensor,
    screened: &PeriodicScreenedParams,
    beta: f64,
) {
    let n = grad_pos.len();

    // 1. Explicit position derivative
    for a in 0..n {
        for j in 0..n {
            if j == a {
                continue;
            }
            let exp_aj = &lr.explicit_pos[a * n + j];
            for mu in 0..3 {
                for nu in 0..3 {
                    let w = weight_mat[(3 * a + mu, 3 * j + nu)] * 2.0;
                    for g in 0..3 {
                        grad_pos[a][g] += (w * exp_aj[mu][nu][g].conj()).re;
                    }
                }
            }
        }
    }

    // 2. Explicit strain derivative (includes i == j)
    for g in 0..3 {
        for d in 0..3 {
            let mut acc = 0.0;
            for i in 0..n {
                for j in 0..n {
                    let block = &lr.explicit_strain[(i * n + j) * 9 + g * 3 + d];
                    for mu in 0..3 {
                        for nu in 0..3 {
                            acc += (weight_mat[(3 * i + mu, 3 * j + nu)] * block[mu][nu].conj()).re;
                        }
                    }
                }
            }
            grad_strain[g][d] += acc;
        }
    }

    // 3. Implicit S_vdW derivative (includes i == j self-images!)
    for i in 0..n {
        for j in i..n {
            let mult = if i == j { 1.0 } else { 2.0 };
            let mut ds_scalar = 0.0;
            let ds_ij = &lr.d_s[i * n + j];
            for mu in 0..3 {
                for nu in 0..3 {
                    ds_scalar +=
                        mult * (weight_mat[(3 * i + mu, 3 * j + nu)] * ds_ij[mu][nu].conj()).re;
                }
            }
            if ds_scalar == 0.0 {
                continue;
            }
            for a in 0..n {
                for g in 0..3 {
                    let ds_ij_dag =
                        beta * (screened.d_r_vdw_pos[i][a][g] + screened.d_r_vdw_pos[j][a][g]);
                    grad_pos[a][g] += ds_scalar * ds_ij_dag;
                }
            }
            for g in 0..3 {
                for d in 0..3 {
                    let ds_ij_deps = beta
                        * (screened.d_r_vdw_strain[i][g][d] + screened.d_r_vdw_strain[j][g][d]);
                    grad_strain[g][d] += ds_scalar * ds_ij_deps;
                }
            }
        }
    }
}

/// Accumulate position and strain gradients from $\operatorname{Tr}[P_q(\mathbf{k}) \, \partial X(\mathbf{k}, iu_q)/\partial \xi]$.
#[allow(clippy::too_many_arguments)]
fn accumulate_periodic_x_grad(
    grad_pos: &mut [[f64; 3]],
    grad_strain: &mut [[f64; 3]; 3],
    p_mat: &DMatrix<C64>,
    lr: &PeriodicLongRangeTensor,
    screened: &PeriodicScreenedParams,
    u_q: f64,
    prefactor: f64,
    beta: f64,
) {
    let n = grad_pos.len();
    let dim = 3 * n;

    let mut s = vec![0.0; n];
    let mut ds_pos = vec![vec![[0.0; 3]; n]; n];
    let mut ds_strain = vec![[[0.0; 3]; 3]; n];
    for i in 0..n {
        let ratio = u_q / screened.omega[i];
        let denom = 1.0 + ratio * ratio;
        let a_iu = screened.alpha_0[i] / denom;
        s[i] = a_iu.sqrt();
        let w_fac = a_iu * (2.0 * ratio * ratio / denom) / screened.omega[i];
        let inv_2s = 1.0 / (2.0 * s[i]);
        for a in 0..n {
            for g in 0..3 {
                let da_iu =
                    screened.d_alpha_0_pos[i][a][g] / denom + w_fac * screened.d_omega_pos[i][a][g];
                ds_pos[i][a][g] = da_iu * inv_2s;
            }
        }
        for g in 0..3 {
            for d in 0..3 {
                let da_iu = screened.d_alpha_0_strain[i][g][d] / denom
                    + w_fac * screened.d_omega_strain[i][g][d];
                ds_strain[i][g][d] = da_iu * inv_2s;
            }
        }
    }

    let mut pt_row_sum = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            let mut block_sum = 0.0;
            for mu in 0..3 {
                for nu in 0..3 {
                    block_sum += (p_mat[(3 * i + mu, 3 * j + nu)]
                        * lr.t_lr[(3 * i + mu, 3 * j + nu)].conj())
                    .re;
                }
            }
            acc += block_sum * s[j];
        }
        pt_row_sum[i] = acc;
    }

    for a in 0..n {
        for g in 0..3 {
            let mut acc = 0.0;
            for i in 0..n {
                acc += 2.0 * ds_pos[i][a][g] * pt_row_sum[i];
            }
            grad_pos[a][g] += prefactor * acc;
        }
    }
    for g in 0..3 {
        for d in 0..3 {
            let mut acc = 0.0;
            for i in 0..n {
                acc += 2.0 * ds_strain[i][g][d] * pt_row_sum[i];
            }
            grad_strain[g][d] += prefactor * acc;
        }
    }

    let mut weight_mat = DMatrix::<C64>::zeros(dim, dim);
    for i in 0..n {
        for j in 0..n {
            let w_ij = prefactor * s[i] * s[j];
            for mu in 0..3 {
                for nu in 0..3 {
                    weight_mat[(3 * i + mu, 3 * j + nu)] = p_mat[(3 * i + mu, 3 * j + nu)] * w_ij;
                }
            }
        }
    }
    accumulate_periodic_t_lr_grad(grad_pos, grad_strain, &weight_mat, lr, screened, beta);
}

fn build_x_matrix_k(
    n: usize,
    screened: &PeriodicScreenedParams,
    lr: &PeriodicLongRangeTensor,
    u_q: f64,
) -> (Vec<f64>, DMatrix<C64>) {
    let dim = 3 * n;
    let s: Vec<f64> = (0..n)
        .map(|i| {
            let ratio = u_q / screened.omega[i];
            (screened.alpha_0[i] / (1.0 + ratio * ratio)).sqrt()
        })
        .collect();
    let mut x_mat = DMatrix::<C64>::zeros(dim, dim);
    for i in 0..n {
        for j in 0..n {
            let sij = s[i] * s[j];
            for mu in 0..3 {
                for nu in 0..3 {
                    x_mat[(3 * i + mu, 3 * j + nu)] = lr.t_lr[(3 * i + mu, 3 * j + nu)] * sij;
                }
            }
        }
    }
    (s, x_mat)
}

/// Evaluate periodic `MBD@rsSCS` energy, analytical nuclear forces, and crystal stress tensor.
pub(crate) fn mbd_rsscs_periodic(
    geometry: &Geometry,
    beta: f64,
    options: &MbdOptions,
) -> Result<MbdResult> {
    let numbers = geometry.numbers();
    let positions = geometry.positions();
    let n = numbers.len();
    if n == 0 {
        return Ok(MbdResult {
            energy_ha: 0.0,
            energy_ev: 0.0,
            forces_ha_bohr: Vec::new(),
            forces_ev_angstrom: Vec::new(),
            strain_ha: [[0.0; 3]; 3],
            stress_ha_bohr3: Some([[0.0; 3]; 3]),
            min_eigenvalue: 0.0,
            remapped_modes: 0,
            body_energies: Vec::new(),
            screened_alpha_0: Vec::new(),
            screened_c6: Vec::new(),
            beta,
        });
    }

    let r_sr_cut_ang = options
        .r_sr_cut_angstrom
        .unwrap_or(DEFAULT_R_SR_CUT_ANGSTROM);
    if !r_sr_cut_ang.is_finite() || r_sr_cut_ang <= 0.0 {
        return Err(Error::Invalid(format!(
            "mbd r_sr_cut_angstrom must be finite and positive, got {r_sr_cut_ang}"
        )));
    }
    let r_sr_cut = r_sr_cut_ang * ANGSTROM_TO_BOHR;

    let cell = PeriodicCell::from_geometry(geometry)?;
    let k_points = build_k_points(&cell, options)?;
    let ewald_gamma = (PI.sqrt() / cell.volume.cbrt()).clamp(0.05, 1.0);

    let default_vr;
    let volume_ratios: &[f64] = match &options.volume_ratios {
        Some(vr) => vr.as_slice(),
        None => {
            default_vr = vec![1.0; n];
            &default_vr
        }
    };

    let aim = match options.aim_params.clone() {
        Some(aim) => {
            if aim.len() != n {
                return Err(Error::Invalid(format!(
                    "aim_params length ({}) does not match atom count ({n})",
                    aim.len()
                )));
            }
            aim
        }
        None => AimParameters::from_hirshfeld(numbers, volume_ratios)?,
    };
    let freq_grid = FrequencyGrid::new(options.n_freq)?;
    let need_grad = options.gradients;

    let screened = compute_periodic_screened_params(
        positions, &cell, &aim, &freq_grid, beta, r_sr_cut, need_grad,
    )?;

    let lr_list: Vec<PeriodicLongRangeTensor> = k_points
        .iter()
        .map(|kp| {
            build_periodic_t_lr(
                positions,
                &cell,
                &screened.r_vdw,
                beta,
                kp.k_cart,
                ewald_gamma,
                need_grad,
            )
        })
        .collect();

    let dim = 3 * n;
    let mut grad_pos = vec![[0.0; 3]; n];
    let mut grad_strain = [[0.0; 3]; 3];
    let mut energy_ha = 0.0;
    let mut min_eigenvalue = f64::INFINITY;
    let mut remapped_modes = 0usize;
    let mut body_energies = Vec::new();

    if let Some(k_max) = options.expansion {
        body_energies = vec![0.0; k_max - 1];
        for (kp, lr) in k_points.iter().zip(lr_list.iter()) {
            for (&u_q, &w_q) in freq_grid.u.iter().zip(freq_grid.w_eff.iter()) {
                let (_, x_mat) = build_x_matrix_k(n, &screened, lr, u_q);
                let mut x_pow = x_mat.clone();
                let mut p_mat = DMatrix::<C64>::zeros(dim, dim);
                let pref = kp.weight * w_q / (2.0 * PI);

                for k in 2..=k_max {
                    let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
                    if need_grad {
                        p_mat += &x_pow * C64::new(sign, 0.0);
                    }
                    x_pow = &x_pow * &x_mat;
                    let tr = x_pow.trace().re;
                    let e_k = pref * (sign / k as f64) * tr;
                    body_energies[k - 2] += e_k;
                    energy_ha += e_k;
                }

                if need_grad {
                    accumulate_periodic_x_grad(
                        &mut grad_pos,
                        &mut grad_strain,
                        &p_mat,
                        lr,
                        &screened,
                        u_q,
                        pref,
                        beta,
                    );
                }
            }
        }
        min_eigenvalue = 0.0;
    } else {
        let c: Vec<f64> = (0..n)
            .map(|i| screened.omega[i] * screened.alpha_0[i].sqrt())
            .collect();
        let mut qho_results = Vec::with_capacity(k_points.len());

        for (kp, lr) in k_points.iter().zip(lr_list.iter()) {
            let mut m_mat = DMatrix::<C64>::zeros(dim, dim);
            for i in 0..n {
                let w2 = screened.omega[i] * screened.omega[i];
                for mu in 0..3 {
                    m_mat[(3 * i + mu, 3 * i + mu)] = C64::new(w2, 0.0);
                }
                for j in 0..n {
                    let cij = c[i] * c[j];
                    for mu in 0..3 {
                        for nu in 0..3 {
                            m_mat[(3 * i + mu, 3 * j + nu)] +=
                                lr.t_lr[(3 * i + mu, 3 * j + nu)] * cij;
                        }
                    }
                }
            }
            let (evals, evecs) = eigen(m_mat)?;
            if let Some(&m_min) = evals.first() {
                min_eigenvalue = min_eigenvalue.min(m_min);
            }
            qho_results.push((kp.weight, evals, evecs));
        }

        if min_eigenvalue > 0.0 {
            let e_uncoupled: f64 = screened.omega.iter().map(|&w| 1.5 * w).sum();
            for ((wk, evals, evecs), lr) in qho_results.iter().zip(lr_list.iter()) {
                let e_coupled: f64 = evals.iter().map(|&lam| 0.5 * lam.sqrt()).sum();
                energy_ha += wk * (e_coupled - e_uncoupled);

                if need_grad {
                    let mut p_mat = DMatrix::<C64>::zeros(dim, dim);
                    for (p_idx, &lam) in evals.iter().enumerate() {
                        let inv_4sqrt = wk * 0.25 / lam.sqrt();
                        let col = evecs.column(p_idx);
                        for r in 0..dim {
                            let vr = col[r] * inv_4sqrt;
                            for c_idx in r..dim {
                                let val = vr * col[c_idx].conj();
                                p_mat[(r, c_idx)] += val;
                                if r != c_idx {
                                    p_mat[(c_idx, r)] += val.conj();
                                }
                            }
                        }
                    }

                    // 1. Diagonal omega^2 term and -3/2 * wk * d(omega)/dxi
                    for i in 0..n {
                        let p_ii_trace: f64 =
                            (0..3).map(|mu| p_mat[(3 * i + mu, 3 * i + mu)].re).sum();
                        let factor = 2.0 * screened.omega[i] * p_ii_trace - 1.5 * wk;
                        for a in 0..n {
                            for g in 0..3 {
                                grad_pos[a][g] += factor * screened.d_omega_pos[i][a][g];
                            }
                        }
                        for g in 0..3 {
                            for d in 0..3 {
                                grad_strain[g][d] += factor * screened.d_omega_strain[i][g][d];
                            }
                        }
                    }

                    // 2. c_i derivative term: 2 * sum_i (dc_i/dxi) * sum_j c_j Re(Tr(P_ij T_LR,ji))
                    let mut pt_row_sum = vec![0.0; n];
                    for i in 0..n {
                        let mut acc = 0.0;
                        for j in 0..n {
                            let mut block_sum = 0.0;
                            for mu in 0..3 {
                                for nu in 0..3 {
                                    block_sum += (p_mat[(3 * i + mu, 3 * j + nu)]
                                        * lr.t_lr[(3 * i + mu, 3 * j + nu)].conj())
                                    .re;
                                }
                            }
                            acc += block_sum * c[j];
                        }
                        pt_row_sum[i] = acc;
                    }
                    for i in 0..n {
                        let sqrt_a = screened.alpha_0[i].sqrt();
                        let w_over_2sq = screened.omega[i] / (2.0 * sqrt_a);
                        for a in 0..n {
                            for g in 0..3 {
                                let dc_i = screened.d_omega_pos[i][a][g] * sqrt_a
                                    + w_over_2sq * screened.d_alpha_0_pos[i][a][g];
                                grad_pos[a][g] += 2.0 * dc_i * pt_row_sum[i];
                            }
                        }
                        for g in 0..3 {
                            for d in 0..3 {
                                let dc_i = screened.d_omega_strain[i][g][d] * sqrt_a
                                    + w_over_2sq * screened.d_alpha_0_strain[i][g][d];
                                grad_strain[g][d] += 2.0 * dc_i * pt_row_sum[i];
                            }
                        }
                    }

                    // 3. T_LR derivative term weighted by c_i c_j P_ij
                    let mut weight_mat = DMatrix::<C64>::zeros(dim, dim);
                    for i in 0..n {
                        for j in 0..n {
                            let cij = c[i] * c[j];
                            for mu in 0..3 {
                                for nu in 0..3 {
                                    weight_mat[(3 * i + mu, 3 * j + nu)] =
                                        p_mat[(3 * i + mu, 3 * j + nu)] * cij;
                                }
                            }
                        }
                    }
                    accumulate_periodic_t_lr_grad(
                        &mut grad_pos,
                        &mut grad_strain,
                        &weight_mat,
                        lr,
                        &screened,
                        beta,
                    );
                }
            }
        } else if !options.eigenvalue_remapping {
            return Err(Error::Invalid(format!(
                "polarization catastrophe in periodic MBD@rsSCS: minimum QHO eigenvalue is {min_eigenvalue:.6e} <= 0; enable eigenvalue_remapping"
            )));
        } else {
            for (kp, lr) in k_points.iter().zip(lr_list.iter()) {
                for (&u_q, &w_q) in freq_grid.u.iter().zip(freq_grid.w_eff.iter()) {
                    let (_, x_mat) = build_x_matrix_k(n, &screened, lr, u_q);
                    let (x_vals, x_vecs) = eigen(x_mat)?;
                    let pref = kp.weight * w_q / (2.0 * PI);
                    let mut p_mat = DMatrix::<C64>::zeros(dim, dim);

                    for (mode_idx, &x_n) in x_vals.iter().enumerate() {
                        if x_n <= -1.0 {
                            remapped_modes += 1;
                        }
                        let (e_mode, mode_w) = gould_remap_energy_and_weight(x_n);
                        energy_ha += pref * e_mode;
                        if need_grad {
                            let col = x_vecs.column(mode_idx);
                            for r in 0..dim {
                                let vr = col[r] * mode_w;
                                for c_idx in r..dim {
                                    let val = vr * col[c_idx].conj();
                                    p_mat[(r, c_idx)] += val;
                                    if r != c_idx {
                                        p_mat[(c_idx, r)] += val.conj();
                                    }
                                }
                            }
                        }
                    }

                    if need_grad {
                        accumulate_periodic_x_grad(
                            &mut grad_pos,
                            &mut grad_strain,
                            &p_mat,
                            lr,
                            &screened,
                            u_q,
                            pref,
                            beta,
                        );
                    }
                }
            }
        }
    }

    let ha_bohr_to_ev_ang = HARTREE_TO_EV / BOHR_TO_ANGSTROM;
    let mut forces_ha_bohr = vec![[0.0; 3]; n];
    let mut forces_ev_angstrom = vec![[0.0; 3]; n];
    let mut stress = [[0.0; 3]; 3];
    if need_grad {
        for a in 0..n {
            for g in 0..3 {
                let f = -grad_pos[a][g];
                forces_ha_bohr[a][g] = f;
                forces_ev_angstrom[a][g] = f * ha_bohr_to_ev_ang;
            }
        }
        let inv_vol = 1.0 / cell.volume;
        for g in 0..3 {
            for d in 0..3 {
                stress[g][d] = 0.5 * (grad_strain[g][d] + grad_strain[d][g]) * inv_vol;
            }
        }
    }

    Ok(MbdResult {
        energy_ha,
        energy_ev: energy_ha * HARTREE_TO_EV,
        forces_ha_bohr,
        forces_ev_angstrom,
        strain_ha: grad_strain,
        stress_ha_bohr3: Some(stress),
        min_eigenvalue,
        remapped_modes,
        body_energies,
        screened_alpha_0: screened.alpha_0,
        screened_c6: screened.c6,
        beta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_math::LengthUnit;

    #[test]
    fn t_lr_k_is_hermitian_and_ewald_gamma_independent() {
        let geom = Geometry::new(
            vec![18, 6, 8],
            vec![[0.1, 0.2, 0.3], [1.8, 0.9, 1.1], [2.4, 2.1, 0.4]],
            [[4.2, 0.4, 0.1], [0.2, 4.5, 0.3], [-0.3, 0.2, 4.8]],
            [true; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let cell = PeriodicCell::from_geometry(&geom).unwrap();
        let aim = AimParameters::from_hirshfeld(geom.numbers(), &[1.0, 0.9, 0.85]).unwrap();
        let k_cart = [0.21, -0.14, 0.33];

        let lr1 = build_periodic_t_lr(
            geom.positions(),
            &cell,
            &aim.r_vdw,
            0.83,
            k_cart,
            0.28,
            false,
        );
        let lr2 = build_periodic_t_lr(
            geom.positions(),
            &cell,
            &aim.r_vdw,
            0.83,
            k_cart,
            0.49,
            false,
        );

        let dim = 9;
        for r in 0..dim {
            for c in 0..dim {
                let herm_err = (lr1.t_lr[(r, c)] - lr1.t_lr[(c, r)].conj()).norm();
                assert!(herm_err < 1e-13, "Hermiticity err {herm_err:.3e}");
                let gamma_err = (lr1.t_lr[(r, c)] - lr2.t_lr[(r, c)]).norm();
                assert!(
                    gamma_err < 1e-12,
                    "Ewald gamma invariance err {gamma_err:.3e}"
                );
            }
        }
    }
}
