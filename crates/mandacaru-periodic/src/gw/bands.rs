//! GW quasiparticle band structure (via Fourier interpolation of $\Delta E^{\text{QP}}_{n\mathbf{k}}$)
//! and GW Total DOS / PAW-projected PDOS (reusing `analysis::density_of_states`).

use super::{GwResult, HA_TO_EV};
use crate::{
    analysis::{bands_at, density_of_states_with_eigenvalues},
    bloch_mesh::{MeshIndex, Sampler},
    invalid,
    real::PeriodicReal,
};
use mandacaru_math::{archive::Scalar, Result};
use num_complex::Complex;
use serde_json::json;
use std::f64::consts::PI;

/// GW-corrected band structure along a high-symmetry $\mathbf{k}$-path.
#[derive(Clone, Debug)]
pub struct GwBandStructure {
    pub k_points_frac: Vec<[f64; 3]>,
    pub spins: usize,
    pub bands: usize,
    /// KS eigenvalues `[spin][k_path][band]` in Hartree.
    pub ks_eigenvalues: Vec<Vec<Vec<f64>>>,
    /// GW QP eigenvalues `[spin][k_path][band]` in Hartree.
    pub qp_eigenvalues: Vec<Vec<Vec<f64>>>,
    pub vbm_ha: f64,
    pub cbm_ha: f64,
    pub direct_gap_ha: f64,
    pub indirect_gap_ha: f64,
}

impl GwBandStructure {
    /// Export GW band structure along the path as CSV (energies in eV, shifted so VBM = 0 eV).
    pub fn to_csv(&self) -> String {
        let mut out = String::from("spin,k_index,kx,ky,kz,band,e_ks_ev,e_qp_ev\n");
        for s in 0..self.spins {
            for (ki, kf) in self.k_points_frac.iter().enumerate() {
                for b in 0..self.bands {
                    let eks = (self.ks_eigenvalues[s][ki][b] - self.vbm_ha) * HA_TO_EV;
                    let eqp = (self.qp_eigenvalues[s][ki][b] - self.vbm_ha) * HA_TO_EV;
                    out.push_str(&format!(
                        "{s},{ki},{:.6},{:.6},{:.6},{b},{eks:.6},{eqp:.6}\n",
                        kf[0], kf[1], kf[2]
                    ));
                }
            }
        }
        out
    }

    /// Export GW band structure as JSON.
    pub fn to_json(&self) -> Result<String> {
        let payload = json!({
            "spins": self.spins,
            "bands": self.bands,
            "vbm_ev": self.vbm_ha * HA_TO_EV,
            "cbm_ev": self.cbm_ha * HA_TO_EV,
            "direct_gap_ev": self.direct_gap_ha * HA_TO_EV,
            "indirect_gap_ev": self.indirect_gap_ha * HA_TO_EV,
            "k_points_frac": self.k_points_frac,
            "ks_eigenvalues_ev": self.ks_eigenvalues.iter().map(|ch| {
                ch.iter().map(|row| row.iter().map(|&e| (e - self.vbm_ha) * HA_TO_EV).collect::<Vec<_>>()).collect::<Vec<_>>()
            }).collect::<Vec<_>>(),
            "qp_eigenvalues_ev": self.qp_eigenvalues.iter().map(|ch| {
                ch.iter().map(|row| row.iter().map(|&e| (e - self.vbm_ha) * HA_TO_EV).collect::<Vec<_>>()).collect::<Vec<_>>()
            }).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| invalid(format!("failed to serialize GW band structure JSON: {e}")))
    }

    /// Format summary header for `.txt` output.
    pub fn to_txt(&self) -> String {
        format!(
            "[GW BAND STRUCTURE]\nspins: {}\nbands: {}\nk_points: {}\nvbm_ev: {:.4}\ncbm_ev: {:.4}\ndirect_gap_ev: {:.4}\nindirect_gap_ev: {:.4}\n",
            self.spins,
            self.bands,
            self.k_points_frac.len(),
            self.vbm_ha * HA_TO_EV,
            self.cbm_ha * HA_TO_EV,
            self.direct_gap_ha * HA_TO_EV,
            self.indirect_gap_ha * HA_TO_EV
        )
    }
}

/// Compute GW band structure along `k_points_frac` by Fourier-interpolating $\Delta E^{\text{QP}}$
/// from `mesh` onto the $\mathbf{k}$-path and adding to KS eigenvalues from `bands_at`.
pub fn gw_band_structure<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    gw: &GwResult,
    k_points_frac: &[[f64; 3]],
) -> Result<GwBandStructure>
where
    Complex<R>: Scalar,
{
    if k_points_frac.is_empty() {
        return Err(invalid("GW band structure requires at least one k-point"));
    }
    let crystal = sampler.crystal;
    let state = sampler.state;
    let spins = crystal.spins;
    let nk_mesh = mesh.points();
    // The Kohn-Sham levels of the path come from the band routine of the crystal's own
    // precision (`bands_at` reads in float32 on a float32 crystal); the occupied counts are
    // integers.
    let path_bands = bands_at(crystal, sampler.setup, state, k_points_frac)?;
    let occ_per_spin: Vec<usize> = (0..spins)
        .map(|s| {
            state.occupations[s * nk_mesh]
                .iter()
                .filter(|&&f| f > R::constant(0.5 * crystal.degeneracy()))
                .count()
        })
        .collect();
    {
        let read = sampler;
        band_structure_in(
            read,
            mesh,
            gw,
            k_points_frac,
            &path_bands.eigenvalues,
            &occ_per_spin,
        )
    }
}

/// The interpolation and the gaps, in the scalar of the crystal: the corrections `E_QP - E_KS`
/// (the report of the quasiparticle run, rounded once) are Fourier-interpolated in `R`.
fn band_structure_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    gw: &GwResult,
    k_points_frac: &[[f64; 3]],
    path_levels: &[f64],
    occ_per_spin: &[usize],
) -> Result<GwBandStructure>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let spins = crystal.spins;
    let nb = crystal.bands();
    let nk_mesh = mesh.points();
    let nk_path = k_points_frac.len();
    let all_bands: Vec<usize> = (0..nb).collect();
    let mesh_frames = sampler.frames(mesh, &vec![all_bands; spins], |_, _| Ok(()))?;

    // Build Wigner-Seitz real-space lattice vectors R of the mesh for exact DFT interpolation.
    let mut r_vecs: Vec<([i32; 3], f64)> = Vec::new();
    let half = mesh.size.map(|n| (n / 2) as i32);
    for r0 in -half[0]..=half[0] {
        let w0 = if mesh.size[0] % 2 == 0 && r0.abs() == half[0] {
            0.5
        } else {
            1.0
        };
        for r1 in -half[1]..=half[1] {
            let w1 = if mesh.size[1] % 2 == 0 && r1.abs() == half[1] {
                0.5
            } else {
                1.0
            };
            for r2 in -half[2]..=half[2] {
                let w2 = if mesh.size[2] % 2 == 0 && r2.abs() == half[2] {
                    0.5
                } else {
                    1.0
                };
                r_vecs.push(([r0, r1, r2], w0 * w1 * w2));
            }
        }
    }

    let mesh_fracs: Vec<[f64; 3]> = (0..nk_mesh)
        .map(|k| mesh.fractional(mesh.indices(k)))
        .collect();

    let mut ks_eigenvalues = vec![vec![vec![R::ZERO; nb]; nk_path]; spins];
    let mut qp_eigenvalues = vec![vec![vec![R::ZERO; nb]; nk_path]; spins];
    let rotation = |phase: f64| Complex::new(R::constant(phase.cos()), R::constant(phase.sin()));

    for s in 0..spins {
        // Precompute Fourier coefficients c(s, b, R) of Delta E = E_QP - E_KS on the mesh.
        for b in 0..nb {
            let mut delta_mesh = vec![R::ZERO; nk_mesh];
            for k in 0..nk_mesh {
                let e_ks = mesh_frames[s][k].energies.as_slice()[b];
                let e_qp = R::constant(gw.qp_eigenvalues[s * nk_mesh + k][b]);
                delta_mesh[k] = e_qp - e_ks;
            }
            let mut coeffs = vec![Complex::new(R::ZERO, R::ZERO); r_vecs.len()];
            let inv_nk = 1.0 / nk_mesh as f64;
            for (ri, &(r, w_r)) in r_vecs.iter().enumerate() {
                let mut sum = Complex::new(R::ZERO, R::ZERO);
                for (k, kf) in mesh_fracs.iter().enumerate() {
                    let phase = -2.0
                        * PI
                        * (kf[0] * r[0] as f64 + kf[1] * r[1] as f64 + kf[2] * r[2] as f64);
                    sum += rotation(phase) * delta_mesh[k];
                }
                coeffs[ri] = sum * R::constant(inv_nk * w_r);
            }

            for (kp, kf) in k_points_frac.iter().enumerate() {
                let idx = (s * nk_path + kp) * nb + b;
                let e_ks_p = R::constant(path_levels[idx]);
                let mut delta_p = R::ZERO;
                for (ri, &(r, _)) in r_vecs.iter().enumerate() {
                    let phase = 2.0
                        * PI
                        * (kf[0] * r[0] as f64 + kf[1] * r[1] as f64 + kf[2] * r[2] as f64);
                    delta_p += (coeffs[ri] * rotation(phase)).re;
                }
                ks_eigenvalues[s][kp][b] = e_ks_p;
                qp_eigenvalues[s][kp][b] = e_ks_p + delta_p;
            }
        }
    }

    // Determine VBM, CBM, direct and indirect gaps across the path + mesh.
    let mut vbm_ha = R::constant(f64::NEG_INFINITY);
    let mut cbm_ha = R::constant(f64::INFINITY);
    let mut direct_gap_ha = R::constant(f64::INFINITY);
    for (s, &occ) in occ_per_spin.iter().enumerate() {
        for kp in 0..nk_path {
            if occ > 0 && occ < nb {
                let (valence, conduction) =
                    (qp_eigenvalues[s][kp][occ - 1], qp_eigenvalues[s][kp][occ]);
                if valence > vbm_ha {
                    vbm_ha = valence;
                }
                if conduction < cbm_ha {
                    cbm_ha = conduction;
                }
                if conduction - valence < direct_gap_ha {
                    direct_gap_ha = conduction - valence;
                }
            }
        }
    }
    let indirect_gap_ha = cbm_ha - vbm_ha;
    // The levels leave the scalar here: the band structure is the report.
    let reported = |table: &[Vec<Vec<R>>]| -> Vec<Vec<Vec<f64>>> {
        table
            .iter()
            .map(|ch| {
                ch.iter()
                    .map(|row| row.iter().map(|e| e.report()).collect())
                    .collect()
            })
            .collect()
    };

    Ok(GwBandStructure {
        k_points_frac: k_points_frac.to_vec(),
        spins,
        bands: nb,
        ks_eigenvalues: reported(&ks_eigenvalues),
        qp_eigenvalues: reported(&qp_eigenvalues),
        vbm_ha: vbm_ha.report(),
        cbm_ha: cbm_ha.report(),
        direct_gap_ha: direct_gap_ha.report(),
        indirect_gap_ha: indirect_gap_ha.report(),
    })
}

/// GW Total DOS and atom/orbital-projected PDOS on an energy grid.
#[derive(Clone, Debug)]
pub struct GwDos {
    /// Energy grid in Hartree (relative to VBM if aligned, or absolute).
    pub energies_ha: Vec<f64>,
    pub vbm_ha: f64,
    /// Total DOS `[spin * n_energies]` (states / Hartree).
    pub total_dos: Vec<f64>,
    /// Atom/orbital-projected DOS (`analysis::density_of_states(..., projected=true)`).
    pub pdos: Vec<f64>,
    pub spins: usize,
}

impl GwDos {
    /// Export GW Total DOS as CSV (energy in eV relative to VBM).
    pub fn to_csv(&self) -> String {
        let mut out = String::from("energy_ev,total_dos\n");
        let n = self.energies_ha.len();
        for i in 0..n {
            let e_ev = (self.energies_ha[i] - self.vbm_ha) * HA_TO_EV;
            let tot: f64 = (0..self.spins).map(|s| self.total_dos[s * n + i]).sum();
            out.push_str(&format!("{e_ev:.6},{tot:.8e}\n"));
        }
        out
    }

    /// Export GW Total DOS and PDOS as JSON.
    pub fn to_json(&self) -> Result<String> {
        let energies_ev: Vec<f64> = self
            .energies_ha
            .iter()
            .map(|&e| (e - self.vbm_ha) * HA_TO_EV)
            .collect();
        let payload = json!({
            "vbm_ev": self.vbm_ha * HA_TO_EV,
            "spins": self.spins,
            "energies_ev": energies_ev,
            "total_dos": self.total_dos,
            "pdos": self.pdos,
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| invalid(format!("failed to serialize GW DOS JSON: {e}")))
    }
}

/// Compute GW Total DOS and PAW-projected PDOS using $G_0W_0$ quasiparticle eigenvalues.
pub fn gw_dos<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    gw: &GwResult,
    energies_ha: &[f64],
    width_ha: f64,
) -> Result<GwDos>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let state = sampler.state;
    if energies_ha.is_empty() || !(width_ha.is_finite() && width_ha > 0.0) {
        return Err(invalid(
            "GW DOS needs a nonempty energy grid and positive width",
        ));
    }

    let nk_ibz = crystal.points.len();
    let ibz_qp: Vec<Vec<f64>> = if gw.qp_eigenvalues.len() == crystal.spins * nk_ibz {
        gw.qp_eigenvalues.clone()
    } else {
        let nk_mesh = mesh.points();
        let mut mapped = Vec::with_capacity(crystal.spins * nk_ibz);
        for s in 0..crystal.spins {
            for p in &crystal.points {
                let k = (0..nk_mesh)
                    .find(|&k| {
                        let f = mesh.fractional(mesh.indices(k));
                        (0..3).all(|a| {
                            ((f[a] - p.fractional[a]) - (f[a] - p.fractional[a]).round()).abs()
                                < 1e-6
                        })
                    })
                    .ok_or_else(|| invalid("GW DOS could not map IBZ k-point onto SCF mesh"))?;
                mapped.push(gw.qp_eigenvalues[s * nk_mesh + k].clone());
            }
        }
        mapped
    };

    let mut vbm_ha = f64::NEG_INFINITY;
    for s in 0..crystal.spins {
        let occ = state.occupations[s * nk_ibz]
            .iter()
            .filter(|&&f| f > R::constant(0.5 * crystal.degeneracy()))
            .count();
        if occ > 0 {
            for k in 0..nk_ibz {
                vbm_ha = vbm_ha.max(ibz_qp[s * nk_ibz + k][occ - 1]);
            }
        }
    }

    let total_buf =
        density_of_states_with_eigenvalues(crystal, state, &ibz_qp, energies_ha, width_ha, false)?;
    let pdos_buf =
        density_of_states_with_eigenvalues(crystal, state, &ibz_qp, energies_ha, width_ha, true)?;
    Ok(GwDos {
        energies_ha: energies_ha.to_vec(),
        vbm_ha,
        total_dos: total_buf.as_slice().to_vec(),
        pdos: pdos_buf.as_slice().to_vec(),
        spins: crystal.spins,
    })
}
