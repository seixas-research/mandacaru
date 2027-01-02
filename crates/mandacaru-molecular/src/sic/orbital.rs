//! Orbital-by-orbital Self-Interaction Correction (SIC) energy and potential evaluation on the
//! `NAO` atom-centered numerical integration grid.
//!
//! For each localized occupied orbital `phi_{i,s}(r)` in spin channel `s`:
//!   rho_{i,s}(r)   = |phi_{i,s}(r)|^2
//!   grad rho_{i,s} = 2 phi_{i,s}(r) grad phi_{i,s}(r)
//!   tau_{i,s}(r)   = 1/2 |grad phi_{i,s}(r)|^2   (exact single-orbital von Weizsaecker density)
//!
//! We evaluate the self-Hartree term `(E_H[rho_i], J[rho_i])` via Mandacaru's symmetric
//! partitioned-multipole Poisson solver and the spin-polarized single-orbital XC term
//! `(E_xc[rho_i, 0], V_xc^alpha[rho_i, 0])` for LDA, GGA, and meta-GGA functionals.
use crate::atom_centered::{
    engine::{column_scaled, Engine},
    gradient::xc_fields,
    hartree,
};
use mandacaru_math::{gemm::real_product, projection::long_sum, Result};
use nalgebra::DMatrix;
use rayon::prelude::*;

/// Evaluated self-interaction quantities for a single spin channel's localized occupied orbitals.
#[derive(Clone, Debug)]
pub struct SpinSicEval {
    /// Per-orbital self-interaction correction energies `-alpha * (E_H[rho_i] + E_xc[rho_i, 0])`
    /// in Hartree (before any closed-shell factor of 2).
    pub orbital_sic_energies: Vec<f64>,
    /// Per-orbital self-Hartree energies `E_H[rho_i]` in Hartree (positive).
    pub orbital_hartree_energies: Vec<f64>,
    /// Per-orbital self-XC energies `E_xc[rho_i, 0]` in Hartree.
    pub orbital_xc_energies: Vec<f64>,
    /// Sum of `orbital_sic_energies` (for this spin channel, before closed-shell factor of 2).
    pub total_sic_energy: f64,
    /// Orthonormal-frame Hermitian SIC potential matrices `V_{i,s}^{SIC}` (`m x m`), one per
    /// localized occupied orbital.
    pub potentials: Vec<DMatrix<f64>>,
    /// Matrix `Lambda_{ij} = <phi_i | V_j^{SIC} | phi_j>` (`n_occ x n_occ`) in the localized
    /// orbital basis. Notice `G_{ij} = w_spin * (Lambda_{ij} - Lambda_{ji})` is the exact
    /// skew-symmetric Riemannian gradient of `E_SIC` with respect to unitary orbital rotations.
    pub sic_overlap_matrix: DMatrix<f64>,
}

/// Compute the Local SIC (LSIC) iso-orbital indicator `z_sigma(r)^power = (tau_W / tau)^power`
/// on the `NAO` integration grid for a spin channel with orthonormal-frame occupied orbitals
/// `c_occ` (`m x n_occ`), together with its density-weighted mean `<z> = int rho z / int rho`.
///
/// Properties:
/// - For any 1-electron spin channel (`n_occ <= 1`), `z_sigma(r) == 1.0` everywhere, preserving
///   exact one-electron self-interaction cancellation (`E_LSIC == E_PZSIC == E_exact`).
/// - In uniform-electron-gas regions (`grad rho = 0, tau > 0`), `z_sigma(r) -> 0.0`, restoring
///   exact uniform-gas scaling where full PZ-SIC over-corrects.
pub fn iso_orbital_indicator(
    engine: &Engine<f64>,
    lowdin: &DMatrix<f64>,
    c_occ: &DMatrix<f64>,
    power: f64,
) -> (Vec<f64>, f64) {
    let n_occ = c_occ.ncols();
    let n_pts = engine.grid.len();
    if n_occ <= 1 {
        return (vec![1.0_f64; n_pts], 1.0);
    }
    let c_ao = lowdin * c_occ;
    let phi_occ = real_product(&c_ao.transpose(), engine.phi());
    let dphi_occ: [DMatrix<f64>; 3] =
        std::array::from_fn(|a| real_product(&c_ao.transpose(), &engine.dphi()[a]));

    let unit_power = (power - 1.0).abs() < 1e-12;
    let mut z_grid = vec![1.0_f64; n_pts];
    let mut num_z = 0.0_f64;
    let mut den_rho = 0.0_f64;

    for g in 0..n_pts {
        let mut rho = 0.0_f64;
        let mut gx = 0.0_f64;
        let mut gy = 0.0_f64;
        let mut gz = 0.0_f64;
        let mut tau = 0.0_f64;
        for i in 0..n_occ {
            let p = phi_occ[(i, g)];
            let dpx = dphi_occ[0][(i, g)];
            let dpy = dphi_occ[1][(i, g)];
            let dpz = dphi_occ[2][(i, g)];
            rho += p * p;
            gx += 2.0 * p * dpx;
            gy += 2.0 * p * dpy;
            gz += 2.0 * p * dpz;
            tau += 0.5 * (dpx * dpx + dpy * dpy + dpz * dpz);
        }
        let z = if rho <= 1e-16 || tau <= 1e-16 {
            1.0
        } else {
            let tau_w = (gx * gx + gy * gy + gz * gz) / (8.0 * rho);
            let ratio = (tau_w / tau).clamp(0.0, 1.0);
            if unit_power {
                ratio
            } else {
                ratio.powf(power)
            }
        };
        z_grid[g] = z;
        let w = engine.grid.weight[g];
        num_z += w * rho * z;
        den_rho += w * rho;
    }
    let mean_z = if den_rho > 1e-12 {
        (num_z / den_rho).clamp(0.0, 1.0)
    } else {
        1.0
    };
    (z_grid, mean_z)
}

/// Evaluate self-interaction energies and orthonormal-frame Hermitian orbital potentials
/// `V_{i,s}^{SIC} = -scale * (J[rho_i] + V_xc^alpha[rho_i, 0])` for all localized occupied
/// orbitals `c_loc` (`m x n_occ`, orthonormal frame) of one spin channel.
///
/// When `local_weights` is `Some(z_s)` (for Local SIC / LSIC), the integrand of both the orbital
/// energy and the orbital potential is multiplied pointwise by `z_s[g] in [0, 1]`.
pub fn evaluate_spin_sic(
    engine: &Engine<f64>,
    lowdin: &DMatrix<f64>,
    functional: &str,
    c_loc: &DMatrix<f64>,
    scale: f64,
    local_weights: Option<&[f64]>,
) -> Result<SpinSicEval> {
    let m = engine.m();
    let n_occ = c_loc.ncols();
    let n_pts = engine.grid.len();
    if n_occ == 0 {
        return Ok(SpinSicEval {
            orbital_sic_energies: vec![],
            orbital_hartree_energies: vec![],
            orbital_xc_energies: vec![],
            total_sic_energy: 0.0,
            potentials: vec![],
            sic_overlap_matrix: DMatrix::zeros(0, 0),
        });
    }
    let kind = mandacaru_models::functional(functional)?.semilocal;
    let gradient = kind.gradient();
    let meta = kind.meta();

    // AO-frame localized orbital coefficients `C_ao = S^{-1/2} C_loc` (`m x n_occ`).
    let c_ao = lowdin * c_loc;
    // Orbital values `Phi = C_ao^T phi` (`n_occ x n_pts`) and spatial gradients if needed.
    let phi_occ = real_product(&c_ao.transpose(), engine.phi());
    let dphi_occ: Option<[DMatrix<f64>; 3]> = if gradient || meta {
        Some(std::array::from_fn(|a| {
            real_product(&c_ao.transpose(), &engine.dphi()[a])
        }))
    } else {
        None
    };

    let zeros_n = vec![0.0_f64; n_pts];
    let zero_grho = [
        vec![0.0_f64; n_pts],
        vec![0.0_f64; n_pts],
        vec![0.0_f64; n_pts],
    ];

    // 1. Batched self-Hartree and adjoint evaluation across all `n_occ` orbitals at once:
    //    shares every `PointMap` lookup, `Nodes::place`, and spherical harmonic across orbitals
    //    instead of calling `hartree_symmetric` (`nb = 1`) `n_occ` times in a nested parallel loop.
    let mut rho_all = vec![0.0_f64; n_occ * n_pts];
    for i in 0..n_occ {
        let dst = &mut rho_all[i * n_pts..(i + 1) * n_pts];
        for g in 0..n_pts {
            let v = phi_occ[(i, g)];
            dst[g] = v * v;
        }
    }
    let mut v_h_all = vec![0.0_f64; n_occ * n_pts];
    hartree::potentials(&engine.grid, engine.lmax, &rho_all, n_occ, &mut v_h_all)?;
    let adj_all = match local_weights {
        None => hartree::adjoint_batch(&engine.grid, engine.lmax, &rho_all, n_occ, None, None)?,
        Some(z_s) => {
            let mut z_rho_all = vec![0.0_f64; n_occ * n_pts];
            for i in 0..n_occ {
                let src = &rho_all[i * n_pts..(i + 1) * n_pts];
                let dst = &mut z_rho_all[i * n_pts..(i + 1) * n_pts];
                for g in 0..n_pts {
                    dst[g] = z_s[g] * src[g];
                }
            }
            hartree::adjoint_batch(&engine.grid, engine.lmax, &z_rho_all, n_occ, None, None)?
        }
    };

    // 2. Evaluate each localized orbital's self-XC and AO SIC potential in parallel.
    let per_orb: Result<Vec<(f64, f64, f64, DMatrix<f64>)>> = (0..n_occ)
        .into_par_iter()
        .map(|i| {
            let rho_slice = &rho_all[i * n_pts..(i + 1) * n_pts];
            let v_h = &v_h_all[i * n_pts..(i + 1) * n_pts];
            let v_adj = &adj_all[i * n_pts..(i + 1) * n_pts];
            let grho_i: Option<[Vec<f64>; 3]> = if gradient {
                let dp = dphi_occ.as_ref().expect("dphi_occ built for GGA/meta");
                Some(std::array::from_fn(|a| {
                    let mut out = vec![0.0_f64; n_pts];
                    for g in 0..n_pts {
                        out[g] = 2.0 * phi_occ[(i, g)] * dp[a][(i, g)];
                    }
                    out
                }))
            } else {
                None
            };
            let tau_i: Option<Vec<f64>> = if meta {
                let dp = dphi_occ.as_ref().expect("dphi_occ built for meta-GGA");
                let mut out = vec![0.0_f64; n_pts];
                for g in 0..n_pts {
                    let gx = dp[0][(i, g)];
                    let gy = dp[1][(i, g)];
                    let gz = dp[2][(i, g)];
                    out[g] = 0.5 * (gx * gx + gy * gy + gz * gz);
                }
                Some(out)
            } else {
                None
            };

            let (e_h, v_h_eff): (f64, Vec<f64>) = match local_weights {
                None => {
                    let e_h = 0.5
                        * long_sum(
                            rho_slice
                                .iter()
                                .zip(v_h)
                                .zip(&engine.grid.weight)
                                .map(|((&r, &v), &w)| r * v * w),
                        );
                    let eff: Vec<f64> = v_h
                        .iter()
                        .zip(v_adj)
                        .map(|(&vh, &va)| 0.5 * (vh + va))
                        .collect();
                    (e_h, eff)
                }
                Some(z_s) => {
                    let e_h = 0.5
                        * long_sum(
                            rho_slice
                                .iter()
                                .zip(z_s)
                                .zip(v_h)
                                .zip(&engine.grid.weight)
                                .map(|(((&r, &z), &v), &w)| z * r * v * w),
                        );
                    let eff: Vec<f64> = z_s
                        .iter()
                        .zip(v_h)
                        .zip(v_adj)
                        .map(|((&z, &vh), &va)| 0.5 * (z * vh + va))
                        .collect();
                    (e_h, eff)
                }
            };

            // Spin-polarized single-orbital XC `(rho_i, 0)`.
            let rho_pair = [rho_slice.to_vec(), zeros_n.clone()];
            let grho_pair: Vec<[Vec<f64>; 3]> = match grho_i {
                Some(g) => vec![g, zero_grho.clone()],
                None => vec![],
            };
            let tau_pair: Vec<Vec<f64>> = match tau_i {
                Some(t) => vec![t, zeros_n.clone()],
                None => vec![],
            };
            let (e_xc_raw, scalar, vector, slope, xc_density) = xc_fields(
                functional,
                &engine.grid.weight,
                &rho_pair,
                &grho_pair,
                &tau_pair,
            )?;
            let e_xc = match local_weights {
                None => e_xc_raw,
                Some(z_s) => long_sum(
                    xc_density
                        .iter()
                        .zip(&engine.grid.weight)
                        .zip(z_s)
                        .map(|((&ed, &w), &z)| z * ed * w),
                ),
            };

            // 3. Assemble orbital SIC potential in AO basis:
            //    V_i^{SIC, AO} = -scale * (J_eff[rho_i] + z * V_xc^alpha[rho_i, 0]).
            let neg_scale = -scale;
            let local_scalar: Vec<f64> = match local_weights {
                None => v_h_eff
                    .iter()
                    .zip(&scalar[0])
                    .map(|(&vh, &vx)| neg_scale * (vh + vx))
                    .collect(),
                Some(z_s) => v_h_eff
                    .iter()
                    .zip(&scalar[0])
                    .zip(z_s)
                    .map(|((&vh, &vx), &z)| neg_scale * (vh + z * vx))
                    .collect(),
            };
            let mut v_ao = engine.matrix_of(&local_scalar);

            let weighted_scaled = |f: &[f64], factor: f64| -> Vec<f64> {
                match local_weights {
                    None => f
                        .iter()
                        .zip(&engine.grid.weight)
                        .map(|(&v, &w)| factor * v * w)
                        .collect(),
                    Some(z_s) => f
                        .iter()
                        .zip(&engine.grid.weight)
                        .zip(z_s)
                        .map(|((&v, &w), &z)| factor * z * v * w)
                        .collect(),
                }
            };

            if gradient {
                for a in 0..3 {
                    let wv = weighted_scaled(&vector[0][a], neg_scale);
                    let part = real_product(
                        &column_scaled(engine.phi(), &wv),
                        &engine.dphi()[a].transpose(),
                    );
                    v_ao += &part + part.transpose();
                }
            }
            if meta {
                let wtau = weighted_scaled(&slope[0], 0.5 * neg_scale);
                for a in 0..3 {
                    v_ao += real_product(
                        &column_scaled(&engine.dphi()[a], &wtau),
                        &engine.dphi()[a].transpose(),
                    );
                }
            }

            // Transform to orthonormal frame and explicitly symmetrize.
            let v_orth_raw = lowdin.transpose() * v_ao * lowdin;
            let v_orth =
                DMatrix::from_fn(m, m, |a, b| 0.5 * (v_orth_raw[(a, b)] + v_orth_raw[(b, a)]));

            let e_sic_i = neg_scale * (e_h + e_xc);
            Ok((e_sic_i, e_h, e_xc, v_orth))
        })
        .collect();

    let per_orb = per_orb?;
    let mut orbital_sic_energies = Vec::with_capacity(n_occ);
    let mut orbital_hartree_energies = Vec::with_capacity(n_occ);
    let mut orbital_xc_energies = Vec::with_capacity(n_occ);
    let mut potentials = Vec::with_capacity(n_occ);
    let mut total_sic_energy = 0.0;
    for (e_sic, e_h, e_xc, v_orth) in per_orb {
        total_sic_energy += e_sic;
        orbital_sic_energies.push(e_sic);
        orbital_hartree_energies.push(e_h);
        orbital_xc_energies.push(e_xc);
        potentials.push(v_orth);
    }

    // Build `Lambda_{ij} = <phi_i | V_j^{SIC} | phi_j>` (`n_occ x n_occ`).
    let mut sic_overlap_matrix = DMatrix::<f64>::zeros(n_occ, n_occ);
    for j in 0..n_occ {
        let v_phi_j = &potentials[j] * c_loc.column(j);
        let col = c_loc.transpose() * v_phi_j;
        for i in 0..n_occ {
            sic_overlap_matrix[(i, j)] = col[i];
        }
    }

    Ok(SpinSicEval {
        orbital_sic_energies,
        orbital_hartree_energies,
        orbital_xc_energies,
        total_sic_energy,
        potentials,
        sic_overlap_matrix,
    })
}

/// Compute the Pederson localization residual `max_{i,j} |<phi_i | V_i^{SIC} - V_j^{SIC} | phi_j>|`
/// from `Lambda_{ij} = <phi_i | V_j^{SIC} | phi_j>`: since `V_i^{SIC}` is symmetric,
/// `<phi_i | V_i^{SIC} | phi_j> = <phi_j | V_i^{SIC} | phi_i> = Lambda_{ji}`, so
/// `<phi_i | V_i^{SIC} - V_j^{SIC} | phi_j> = Lambda_{ji} - Lambda_{ij}`.
pub fn pederson_residual(sic_overlap_matrix: &DMatrix<f64>) -> f64 {
    let n = sic_overlap_matrix.nrows();
    let mut max_res = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (sic_overlap_matrix[(j, i)] - sic_overlap_matrix[(i, j)]).abs();
            if diff > max_res {
                max_res = diff;
            }
        }
    }
    max_res
}
