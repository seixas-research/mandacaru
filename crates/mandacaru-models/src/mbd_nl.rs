//! Nonlocal Many-Body Dispersion (`MBD-NL`) polarizability model.
//!
//! Computes atom-in-molecule dynamic polarizabilities $\alpha_a^{\text{rVV}}(i u)$,
//! static polarizabilities $\alpha_{0,a}^{\text{NL}}$, and $C_{6,a}^{\text{NL}}$
//! coefficients by partitioning the Vydrov–Van Voorhis (VV) polarizability density
//! with Hirshfeld weights and applying the jellium cutoff $g(I, \chi)$ and free-atom
//! normalization according to:
//! - J. Hermann and A. Tkatchenko, *Phys. Rev. Lett.* **124**, 146401 (2020)

use crate::grid_xc::{self, Stencil};
use crate::mbd::{AimParameters, FrequencyGrid};
use crate::ts;
use mandacaru_math::{
    partial_charges::{PointSet, ProatomicRadial, PROATOMIC_FLOOR},
    units::HARTREE_TO_EV,
    Error, Result, SpatialGrid,
};
use nalgebra::Vector3;
use std::f64::consts::PI;

/// VV10 / MBD-NL local gap parameter $C = 0.0093$ (`Hermann2020`, `Vydrov2010`).
pub const VV_C: f64 = 0.0093;

/// SCAN-like interpolation constant $c = 0.1$ in the `MBD-NL` cutoff (`Hermann2020` Eq. 7).
const CUTOFF_C: f64 = 0.1;

/// Density floor (Bohr$^{-3}$) below which VV polarizability density vanishes.
const DENSITY_FLOOR: f64 = 1e-12;

/// SCAN-inspired smooth step $f(x) = \exp(-\theta(x) c x / (1 - x)) \theta(1 - x)$.
#[inline]
pub fn scan_step(x: f64) -> f64 {
    if x <= 0.0 {
        1.0
    } else if x >= 1.0 {
        0.0
    } else {
        (-CUTOFF_C * x / (1.0 - x)).exp()
    }
}

/// Jellium/metallic density cutoff $g(I, \chi)$ (`Hermann2020` Eq. 7).
///
/// - `i_ha`: local ionization potential $I = |\nabla n|^2 / (8 n^2)$ in Hartree.
/// - `chi`: dimensionless iso-orbital / jellium indicator $\chi \ge 0$.
#[inline]
pub fn jellium_cutoff(i_ha: f64, chi: f64) -> f64 {
    let i_ev = i_ha * HARTREE_TO_EV;
    let x = chi - 3.0 * i_ha.max(0.0).sqrt();
    let num = 1.0 - scan_step(x);
    let arg = (4.0 * (i_ev - 5.0)).clamp(-80.0, 80.0);
    1.0 - num / (1.0 + arg.exp())
}

/// Vydrov–Van Voorhis polarizability density $\alpha^{\text{VV}}[n](\mathbf{r}, i u)$
/// at density `rho`, squared gradient `grad2` $= |\nabla \rho|^2$, and imaginary frequency `u`.
#[inline]
pub fn vv_polarizability_density(rho: f64, grad2: f64, u: f64) -> f64 {
    if rho <= DENSITY_FLOOR {
        return 0.0;
    }
    let ratio = grad2.max(0.0) / (rho * rho);
    let omega0_sq = (4.0 * PI / 3.0) * rho + VV_C * ratio * ratio;
    rho / (omega0_sq + u * u)
}

/// Evaluate free-atom VV polarizability $\alpha_{\text{free}}^{\text{VV}}(i u)$
/// at imaginary frequencies `[0.0, u_1, ..., u_K]` on `proatomic`'s radial grid.
fn free_atom_vv_polarizabilities(pro: &ProatomicRadial, freqs: &[f64]) -> Vec<f64> {
    let n_freq = freqs.len();
    let mut out = vec![0.0; n_freq];
    if pro.r.len() >= 2 && pro.density.len() == pro.r.len() {
        let nr = pro.r.len();
        let mut grad = vec![0.0; nr];
        for i in 0..nr {
            grad[i] = if i == 0 {
                (pro.density[1] - pro.density[0]) / (pro.r[1] - pro.r[0]).max(1e-12)
            } else if i + 1 == nr {
                (pro.density[nr - 1] - pro.density[nr - 2])
                    / (pro.r[nr - 1] - pro.r[nr - 2]).max(1e-12)
            } else {
                (pro.density[i + 1] - pro.density[i - 1]) / (pro.r[i + 1] - pro.r[i - 1]).max(1e-12)
            };
        }
        for i in 0..nr - 1 {
            let dr = pro.r[i + 1] - pro.r[i];
            if dr <= 0.0 {
                continue;
            }
            for (k, (&r, &rho, &g)) in [
                (&pro.r[i], &pro.density[i], &grad[i]),
                (&pro.r[i + 1], &pro.density[i + 1], &grad[i + 1]),
            ]
            .into_iter()
            .enumerate()
            {
                let _ = k;
                let shell = 0.5 * dr * 4.0 * PI * r * r;
                let g2 = g * g;
                for (q, &u) in freqs.iter().enumerate() {
                    out[q] += shell * vv_polarizability_density(rho, g2, u);
                }
            }
        }
    } else {
        // Fallback exponential density rho(r) = Z / (8 pi s^3) exp(-r / s)
        let s = pro.fallback_scale.max(0.2);
        let pre = pro.valence_charge / (8.0 * PI * s * s * s);
        let nr = 400;
        let r_max = 20.0 * s;
        let dr = r_max / nr as f64;
        for i in 0..nr {
            let r = (i as f64 + 0.5) * dr;
            let rho = pre * (-r / s).exp();
            let g2 = (rho / s) * (rho / s);
            let shell = dr * 4.0 * PI * r * r;
            for (q, &u) in freqs.iter().enumerate() {
                out[q] += shell * vv_polarizability_density(rho, g2, u);
            }
        }
    }
    out
}

/// Compute `MBD-NL` [`AimParameters`] ($\alpha_{0,a}^{\text{NL}}$, $C_{6,a}^{\text{NL}}$,
/// $R_{\text{vdW},a}^{\text{NL}}$, $\omega_a^{\text{NL}}$) from the converged smooth electron
/// `density` on `grid` (and optional kinetic-energy density `tau`) using Hirshfeld partitioning
/// of the VV polarizability density with jellium cutoff $g(I, \chi)$ (`Hermann2020`).
pub fn compute_mbd_nl_aim_parameters(
    grid: &SpatialGrid,
    density: &[f64],
    slopes: Option<&[f64]>,
    tau: Option<&[f64]>,
    numbers: &[u8],
    positions: &[[f64; 3]],
    proatomic: &[ProatomicRadial],
    n_freq: usize,
) -> Result<AimParameters> {
    let computed_slopes;
    let slopes = match slopes {
        Some(s) => s,
        None => {
            let n_pts = grid.index.points();
            if density.len() != n_pts {
                return Err(Error::Invalid(format!(
                    "density length ({}) must match grid points ({n_pts})",
                    density.len()
                )));
            }
            let mut buf = vec![0.0; 3 * n_pts];
            grid_xc::field_gradients(&mut Stencil(grid), density, 1, n_pts, &mut buf)?;
            computed_slopes = buf;
            &computed_slopes
        }
    };
    compute_mbd_nl_aim_parameters_on(
        grid, density, slopes, tau, numbers, positions, proatomic, n_freq,
    )
}

/// [`compute_mbd_nl_aim_parameters`] on any point set, with the density gradients given
/// (`[axis][point]`).
#[allow(clippy::too_many_arguments)]
pub fn compute_mbd_nl_aim_parameters_on(
    grid: &dyn PointSet<f64>,
    density: &[f64],
    slopes: &[f64],
    tau: Option<&[f64]>,
    numbers: &[u8],
    positions: &[[f64; 3]],
    proatomic: &[ProatomicRadial],
    n_freq: usize,
) -> Result<AimParameters> {
    let n_pts = grid.points();
    if density.len() != n_pts {
        return Err(Error::Invalid(format!(
            "density length ({}) must match grid points ({n_pts})",
            density.len()
        )));
    }
    if let Some(t) = tau {
        if t.len() != n_pts {
            return Err(Error::Invalid(format!(
                "tau length ({}) must match grid points ({n_pts})",
                t.len()
            )));
        }
    }
    let n_atoms = numbers.len();
    if n_atoms == 0 || positions.len() != n_atoms || proatomic.len() != n_atoms {
        return Err(Error::Invalid(
            "numbers, positions, and proatomic densities must be nonempty and match atom count"
                .into(),
        ));
    }

    if slopes.len() != 3 * n_pts {
        return Err(Error::Invalid(format!(
            "slopes length ({}) must match 3 * grid points ({})",
            slopes.len(),
            3 * n_pts
        )));
    }

    let freq_grid = FrequencyGrid::new(n_freq)?;
    let mut freqs = Vec::with_capacity(1 + freq_grid.u.len());
    freqs.push(0.0);
    freqs.extend_from_slice(&freq_grid.u);
    let nf = freqs.len();

    let kernel = grid.distances()?;
    let centers: Vec<Vector3<f64>> = positions.iter().map(|&p| Vector3::from(p)).collect();
    let mut weights = vec![0.0; n_atoms];
    let mut alpha_vv_aim = vec![vec![0.0; nf]; n_atoms];

    let tf_prefactor = 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);

    for k in 0..n_pts {
        let rho = density[k];
        if !rho.is_finite() || rho <= DENSITY_FLOOR {
            continue;
        }
        let gx = slopes[k];
        let gy = slopes[n_pts + k];
        let gz = slopes[2 * n_pts + k];
        let grad2 = gx * gx + gy * gy + gz * gz;

        let i_ha = grad2 / (8.0 * rho * rho);
        let chi = match tau {
            Some(t) => {
                let tau_w = grad2 / (8.0 * rho);
                let tau_unif = tf_prefactor * rho.powf(5.0 / 3.0);
                ((t[k] - tau_w) / tau_unif.max(1e-30)).max(0.0)
            }
            None => {
                // Reduced-gradient jellium indicator: 1 in uniform electron gas (s=0), -> 0 in tails.
                let kf = (3.0 * PI * PI * rho).powf(1.0 / 3.0);
                let s2 = grad2 / (4.0 * kf * kf * rho * rho);
                1.0 / (1.0 + (5.0 / 3.0) * s2)
            }
        };
        let g_cut = jellium_cutoff(i_ha, chi);
        if g_cut <= 1e-15 {
            continue;
        }

        let p = Vector3::from(grid.position(k));
        let mut total = 0.0;
        for a in 0..n_atoms {
            let d = kernel.distance(p, centers[a]);
            let w = proatomic[a].evaluate(d);
            weights[a] = w;
            total += w;
        }
        if total <= PROATOMIC_FLOOR {
            continue;
        }

        let factor = g_cut * grid.measure(k) / total;
        for (q, &u) in freqs.iter().enumerate() {
            let avv = vv_polarizability_density(rho, grad2, u) * factor;
            for a in 0..n_atoms {
                alpha_vv_aim[a][q] += weights[a] * avv;
            }
        }
    }

    let mut alpha_0_nl = Vec::with_capacity(n_atoms);
    let mut c6_nl = Vec::with_capacity(n_atoms);

    for a in 0..n_atoms {
        let free = ts::free_atom_params(numbers[a])?;
        let w_free = (4.0 / 3.0) * free.c6 / (free.alpha_0 * free.alpha_0);
        let vv_free = free_atom_vv_polarizabilities(&proatomic[a], &freqs);

        let mut alpha_rvv = vec![0.0; nf];
        for (q, &u) in freqs.iter().enumerate() {
            let ratio = u / w_free;
            let ref_free = free.alpha_0 / (1.0 + ratio * ratio);
            alpha_rvv[q] = if vv_free[q] > 1e-18 {
                alpha_vv_aim[a][q] * (ref_free / vv_free[q])
            } else {
                ref_free
            };
        }
        alpha_0_nl.push(alpha_rvv[0]);
        let c6_val: f64 = (3.0 / PI)
            * freq_grid
                .w_eff
                .iter()
                .enumerate()
                .map(|(q, &wq)| {
                    let aq = alpha_rvv[q + 1];
                    wq * aq * aq
                })
                .sum::<f64>();
        c6_nl.push(c6_val);
    }

    AimParameters::from_nl(numbers, &alpha_0_nl, &c6_nl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jellium_cutoff_suppresses_uniform_gas_and_preserves_atomic_regions() {
        // Uniform electron gas: I = 0, chi = 1 -> g ~ 0
        let g_jellium = jellium_cutoff(0.0, 1.0);
        assert!(g_jellium < 1e-6, "g_jellium={g_jellium}");

        // Atomic/covalent region: I = 0.5 Ha (~13.6 eV), chi = 0 -> g ~ 1
        let g_atom = jellium_cutoff(0.5, 0.0);
        assert!((g_atom - 1.0).abs() < 1e-12, "g_atom={g_atom}");
    }

    #[test]
    fn vv_polarizability_is_positive_and_decreases_with_frequency() {
        let a0 = vv_polarizability_density(0.1, 0.01, 0.0);
        let a1 = vv_polarizability_density(0.1, 0.01, 0.5);
        let a2 = vv_polarizability_density(0.1, 0.01, 2.0);
        assert!(a0 > a1 && a1 > a2 && a2 > 0.0);
    }
}
