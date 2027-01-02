//! Periodic PAW-NAO electrostatics in real spherical harmonics for 3D bulk, 2D layers, and 1D
//! chains.
//!
//! All long-range electrostatic interactions use the exact same Coulomb kernel
//! `4 pi m(G) / G^2` (`cell.kernel_factor`) as `Electrostatics`:
//! - Gaussian ion width `SIGMA = 1 / sqrt(2 * ALPHA)` so `exp(-sigma^2 G^2 / 2) = exp(-G^2 / 4 alpha)`
//!   converges to `< 1e-12` on `Electrostatics::gvectors` with no real-space `erfc` singularity.
//! - Smooth-compensation potential `V_H^per[g_L](r)` splits `g_L` into its exact `ALPHA` Gaussian
//!   model (evaluated on `Electrostatics::gvectors` via `model_density` / `model_adjoint`) plus
//!   its closed-form exponentially localized radial remainder `v_l^shape(r) - v_l^Gauss(r)` (minus
//!   its exact 3D cell mean for `l = 0` when `!cell.is_isolated()`).
//! - Dense compensation-compensation `U`, compensation-ion `U_ion`, and Gaussian-ion `E_ion` use
//!   exact closed-form spherical-Bessel form factors `F_l(q)` (infinitely smooth for strain FD),
//!   plus exact real-space `ion_constant` and `linear` (`short_range_ion_comp - onsite_ion_comp`)
//!   summed over periodic translations only.

use crate::atom_centered::{
    angular::{count, harmonics, harmonics_with_gradient},
    periodic::{
        ewald::{self, Electrostatics, ALPHA},
        grid::{self, PeriodicGrid},
        lattice::Cell,
    },
};
use mandacaru_math::{radial::gauss_legendre_in, special::spherical_bessel, Context, Result};
use mandacaru_paw::{
    data::Species,
    local_split::{
        lattice_angular_rule, long_range_potential_in, radial_rule,
        short_range_potential_derivative,
    },
    multipole::{shape_function, shape_norm, shape_potential_parts},
};
use mandacaru_periodic::setup::{
    ions::{LocalPotential, ION_PAIR_REACH, SPHERE_AZIMUTHAL, SPHERE_POLAR, SPHERE_RADIAL},
    shapes::{COMPENSATION_CUTOFF, SHAPE_POINTS},
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Gaussian ion width matching `Electrostatics::ALPHA` (`sigma^2 / 2 = 1 / (4 * ALPHA)`).
pub(crate) const PAW_SIGMA: f64 = 0.912_870_929_175_276_9; // 1.0 / sqrt(2.0 * 0.6)

/// Real-space reach (Bohr) beyond which `|v_l^shape(r) - v_l^Gauss(r)| < 1e-12` for `ALPHA = 0.6`.
pub(crate) const COMP_REACH: f64 = 7.0;

/// One real-harmonic compensation channel `(atom, l, m)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompChannel {
    pub atom: usize,
    pub l: usize,
    pub m: i32,
    /// Index into real-harmonic arrays `l * l + l + m`.
    pub lm: usize,
}

/// Gamma(l + 3/2).
fn gamma_half(l: usize) -> f64 {
    let mut g = PI.sqrt() * 0.5;
    for k in 0..l {
        g *= k as f64 + 1.5;
    }
    g
}

/// Closed-form Coulomb potential `v_l^Gauss(r)` and radial slope `dv_l^Gauss / dr` (without `Y_lm`)
/// of the unit-multipole Gaussian density `rho_l(r) = (2 alpha^(l+3/2) / Gamma(l+3/2)) r^l e^{-alpha r^2}`.
pub(crate) fn gaussian_potential_and_slope(r: f64, l: usize, alpha: f64) -> (f64, f64) {
    let pref = 4.0 * PI / (2 * l + 1) as f64;
    let gam = gamma_half(l);
    let x = alpha * r * r;
    let ex = (-x).exp();
    let alpha_half = alpha.powf(l as f64 + 0.5);
    let outer_coeff = pref * alpha_half * ex / gam;
    let outer = outer_coeff * r.powi(l as i32);
    let d_outer = if l == 0 {
        0.0
    } else {
        outer_coeff * (l as f64) * r.powi(l as i32 - 1)
    };

    if x < 1.0 {
        // Convergent series: P(l+3/2, x) / r^(l+1) = alpha^(l+3/2) r^(l+2) e^-x / Gamma(l+3/2) * S(x)
        let mut sum = 0.0;
        let mut term = 1.0 / (l as f64 + 1.5);
        for n in 0..48 {
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            term *= x / (l as f64 + 2.5 + n as f64);
        }
        let scale = pref * (alpha_half * alpha) * ex / gam * sum;
        let inner = scale * r.powi(l as i32 + 2);
        let inner_over_r = scale * r.powi(l as i32 + 1);
        let dv = -(l as f64 + 1.0) * inner_over_r + d_outer;
        (inner + outer, dv)
    } else {
        let sx = x.sqrt();
        let mut p = libm::erf(sx);
        let mut g = PI.sqrt() * 0.5;
        let mut xpow = sx;
        for k in 0..=l {
            p -= xpow * ex / g;
            if k < l {
                xpow *= x;
                g *= k as f64 + 1.5;
            }
        }
        let inner = pref * p / r.powi(l as i32 + 1);
        let dv = -(l as f64 + 1.0) * inner / r + d_outer;
        (inner + outer, dv)
    }
}

/// Closed-form Coulomb potential `v_l^shape(r)` and radial slope `dv_l^shape / dr` (without `Y_lm`)
/// of the PAW compensation shape `g_l(r) = N_l r^l (1 - r^2/r_g^2)^3`.
pub(crate) fn shape_potential_and_slope(r: f64, r_g: f64, l: usize) -> (f64, f64) {
    let (inner, outer) = shape_potential_parts(r, r_g, l);
    if r >= r_g {
        let dv = -(l as f64 + 1.0) * inner / r.max(1e-300);
        return (inner, dv);
    }
    let inner_over_r = if r > 1e-12 { inner / r } else { 0.0 };
    let d_outer = if l == 0 {
        0.0
    } else if r > 1e-12 {
        (l as f64) * outer / r
    } else if l == 1 {
        let norm = shape_norm(r_g, 1);
        let tail = (1.0 / 2.0 - 3.0 / 4.0 + 3.0 / 6.0 - 1.0 / 8.0) * norm * r_g * r_g;
        (4.0 * PI / 3.0) * tail
    } else {
        0.0
    };
    let dv = -(l as f64 + 1.0) * inner_over_r + d_outer;
    (inner + outer, dv)
}

/// Radial remainder `v_l^shape(r) - v_l^Gauss(r)` and its radial derivative `dv_rem / dr`.
#[inline]
pub(crate) fn remainder_potential_and_slope(r: f64, r_g: f64, l: usize) -> (f64, f64) {
    let (vs, dvs) = shape_potential_and_slope(r, r_g, l);
    let (vg, dvg) = gaussian_potential_and_slope(r, l, ALPHA);
    (vs - vg, dvs - dvg)
}

/// Exact 3D cell mean of `v_rem,0(r) Y_00`: `(2 pi sqrt(4 pi) / Omega) * (1 / (2 alpha) - r_g^2 / 11)`.
#[inline]
pub(crate) fn remainder_cell_mean(r_g: f64, volume: f64) -> f64 {
    2.0 * PI * (4.0 * PI).sqrt() / volume * (0.5 / ALPHA - r_g * r_g / 11.0)
}

/// Closed-form radial Fourier transform `F_l(q) = int_0^{r_g} g_l(r) j_l(q r) r^2 dr`
/// and its derivative `d F_l / dq`, infinitely differentiable everywhere.
pub(crate) fn shape_form_factor_and_slope(q: f64, r_g: f64, l: usize) -> (f64, f64) {
    let c_l = ((2 * l + 3) * (2 * l + 5) * (2 * l + 7) * (2 * l + 9)) as f64;
    let u = q * r_g;
    if u < 0.25 {
        // Series: j_{l+4}(u) / u^4 = u^l * sum_{k>=0} (-u^2 / 2)^k / (k! (2l + 9 + 2k)!!)
        let mut dfact = 1.0_f64;
        for m in 0..=(l + 4) {
            dfact *= (2 * m + 1) as f64;
        }
        let mut f_sum = 0.0;
        let mut df_sum = 0.0;
        let mut coeff = 1.0 / dfact;
        let u2 = u * u;
        let mut q_pow = q.powi(l as i32);
        let mut rg2_pow = 1.0;
        for k in 0..16 {
            let term = coeff * rg2_pow;
            f_sum += term * q_pow;
            let p = l + 2 * k;
            if p > 0 {
                let q_prev = if p == 1 { 1.0 } else { q.powi(p as i32 - 1) };
                df_sum += (p as f64) * term * q_prev;
            }
            if term.abs() * q_pow.abs() <= 1e-18 * f_sum.abs() && k >= 2 {
                break;
            }
            coeff *= -0.5 / ((k + 1) as f64 * (2 * l + 2 * k + 11) as f64);
            q_pow *= q * q;
            rg2_pow *= r_g * r_g;
        }
        let _ = u2;
        return (c_l * f_sum, c_l * df_sum);
    }
    let j4 = spherical_bessel((l + 4) as i32, u);
    let j5 = spherical_bessel((l + 5) as i32, u);
    let u4 = u * u * u * u;
    let inv_rg_l = r_g.powi(-(l as i32));
    let f = c_l * inv_rg_l * j4 / u4;
    let df = c_l * (inv_rg_l * r_g) * ((l as f64) * j4 - u * j5) / (u4 * u);
    (f, df)
}

/// On-site tail integral `8 * int_{cutoff}^inf F_l(q)^2 dq` by Gauss-Legendre in `t = cutoff / q`.
fn shape_onsite_tail(r_g: f64, l: usize, cutoff: f64) -> Result<f64> {
    let rule = gauss_legendre_in::<f64>(64)?;
    let mut sum = 0.0;
    for &(x, w) in &rule {
        let t = 0.5 * (x + 1.0); // in (0, 1)
        let wt = 0.5 * w;
        if t <= 1e-14 {
            continue;
        }
        let q = cutoff / t;
        let (f, _) = shape_form_factor_and_slope(q, r_g, l);
        sum += wt * f * f * (cutoff / (t * t));
    }
    Ok(8.0 * sum)
}

/// Precomputed periodic PAW electrostatics (all real-harmonic, float64).
pub(crate) struct PawElectrostatics {
    pub channels: Vec<CompChannel>,
    /// Per atom: `(start, count)` slice into `channels`.
    pub atom_channels: Vec<(usize, usize)>,
    /// Reference compensation moments `Q_ion[ch] = q_comp / sqrt(4 pi)` for `l=0`, else `0`.
    pub q_ion: Vec<f64>,
    /// Maximum compensation angular momentum across all atoms.
    pub l_comp_max: usize,
    /// Per atom compensation radius `r_g`.
    pub r_comp: Vec<f64>,
    /// Per atom valence charge `Z_a`.
    pub charges: Vec<f64>,
    /// Per atom `LocalPotential`.
    pub potentials: Vec<LocalPotential>,
    /// Long-range Gaussian-ion potential `V_lr^per(r_g)` on `PeriodicGrid`.
    pub v_lr_grid: Vec<f64>,
    /// Compensation-compensation interaction matrix `U[a, b]` (`n_ch x n_ch`, real symmetric).
    pub u: DMatrix<f64>,
    /// Compensation-ion reciprocal interaction vector `U_ion[a]` (`n_ch`, real).
    pub u_ion: Vec<f64>,
    /// Gaussian-ion reciprocal energy `E_ion`.
    pub e_ion: f64,
    /// Real-space point-ion minus Gaussian-ion constant (`ion_constant`, including charged-cell shift).
    pub ion_constant: f64,
    /// `linear[ch] = short_range_ion_comp[ch] - onsite_ion_comp[ch]` (real).
    pub linear: Vec<f64>,
    /// Sum of species one-center constants (including NLCC core correction offset).
    pub species_constant: f64,
    /// Half-space G-vectors used for `U` (`|G| <= dense_cutoff`), pinned for strain derivatives.
    pub dense_g: Vec<[f64; 3]>,
    /// Per-point near list `(atom, r - R_a - T)` within `COMP_REACH` for compensation remainders.
    pub comp_near: Vec<Vec<(u32, [f64; 3])>>,
    /// Net cell charge `Q_net = sum Z - N_e`.
    pub net_charge: f64,
}

impl PawElectrostatics {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        ctx: &Context,
        grid: &PeriodicGrid<f64>,
        es: &Electrostatics<f64>,
        datasets: &[std::sync::Arc<mandacaru_paw::record::PawDataset>],
        species: &[Species],
        atoms_species: &[usize],
        terms: &[mandacaru_paw::atom_terms::AtomTerms<f64>],
        potentials: Vec<LocalPotential>,
        net_charge: f64,
    ) -> Result<Self> {
        let atoms = atoms_species.len();
        let cell = &grid.cell;
        let volume = cell.volume;

        let mut channels = Vec::new();
        let mut atom_channels = Vec::with_capacity(atoms);
        let mut q_ion = Vec::new();
        let mut l_comp_max = 0usize;
        let mut r_comp = Vec::with_capacity(atoms);
        let mut charges = Vec::with_capacity(atoms);
        let mut species_constant = 0.0;
        let inv_sqrt_4pi = 1.0 / (4.0 * PI).sqrt();

        for (a, &s) in atoms_species.iter().enumerate() {
            let sp = &species[s];
            let ds = &datasets[s];
            r_comp.push(sp.compensation_radius);
            charges.push(sp.charge);
            species_constant += sp.dft_constant;
            let start = channels.len();
            for mp in &terms[s].multipoles {
                l_comp_max = l_comp_max.max(mp.l);
                let lm = mp.l * mp.l + (mp.m + mp.l as i32) as usize;
                channels.push(CompChannel {
                    atom: a,
                    l: mp.l,
                    m: mp.m,
                    lm,
                });
                q_ion.push(if mp.l == 0 && mp.m == 0 {
                    ds.compensation_charge * inv_sqrt_4pi
                } else {
                    0.0
                });
            }
            atom_channels.push((start, channels.len() - start));
        }

        // 1. Long-range Gaussian-ion potential V_lr^per(r) on PeriodicGrid (pure reciprocal on es.gvectors).
        let v_lr_coeffs: Vec<(f64, f64)> = es
            .gvectors
            .iter()
            .map(|(_, g)| {
                let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                let (mut re, mut im) = (0.0, 0.0);
                for (a, rule) in grid.rules.iter().enumerate() {
                    let ph =
                        -(g[0] * rule.center[0] + g[1] * rule.center[1] + g[2] * rule.center[2]);
                    re += charges[a] * ph.cos();
                    im += charges[a] * ph.sin();
                }
                let f = 8.0 * PI / (volume * g2)
                    * (-g2 / (4.0 * ALPHA)).exp()
                    * cell.kernel_factor(*g, g2, None);
                (-re * f, -im * f)
            })
            .collect();
        let all_pts: Vec<usize> = (0..grid.len()).collect();
        let v_lr_grid = es.at_points_planned(&v_lr_coeffs, &all_pts, es.plan_for_all());

        // 2. Dense reciprocal couplings U, U_ion, E_ion using exact closed-form F_l(q) and cell.kernel_factor.
        // For 1D/2D auxiliary boxes (larger volume), 12 Bohr^-1 is already converged to < 1e-10 Ha
        // because |F_l(q)|^2 / q^2 ~ q^-12; for 3D bulk we keep the full 15 Bohr^-1 cutoff.
        let dense_cutoff = if cell.is_isolated() {
            12.0_f64
        } else {
            COMPENSATION_CUTOFF
        };
        let dense_g: Vec<[f64; 3]> = cell
            .half_space(dense_cutoff * dense_cutoff)
            .into_iter()
            .map(|(_, g)| g)
            .collect();
        let n_ch = channels.len();
        let nlm = count(l_comp_max);
        let sigma2 = PAW_SIGMA * PAW_SIGMA;

        // Parallel reduction over dense_g chunks.
        let chunk = 512usize;
        let parts: Vec<(Vec<f64>, Vec<f64>, f64)> = dense_g
            .par_chunks(chunk)
            .map(|g_slice| {
                let mut u_loc = vec![0.0_f64; n_ch * n_ch];
                let mut uion_loc = vec![0.0_f64; n_ch];
                let mut eion_loc = 0.0_f64;
                let mut y = vec![0.0_f64; nlm];
                let mut g_re = vec![0.0_f64; n_ch];
                let mut g_im = vec![0.0_f64; n_ch];
                for &g in g_slice {
                    let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                    let q = g2.sqrt();
                    let kernel = 4.0 * PI * cell.kernel_factor(g, g2, None) / g2;
                    harmonics(l_comp_max, [g[0] / q, g[1] / q, g[2] / q], &mut y);
                    // Ion transform (electron sign): sum_a (-Z_a) exp(-sigma^2 G^2 / 2) exp(-i G.R_a)
                    let env = (-0.5 * sigma2 * g2).exp();
                    let (mut ire, mut iim) = (0.0, 0.0);
                    for (a, rule) in grid.rules.iter().enumerate() {
                        let ph = -(g[0] * rule.center[0]
                            + g[1] * rule.center[1]
                            + g[2] * rule.center[2]);
                        let w = -charges[a] * env;
                        ire += w * ph.cos();
                        iim += w * ph.sin();
                    }
                    // Half-space sum: factor 2 / volume for U and U_ion, 1 / volume for E_ion.
                    eion_loc += kernel * (ire * ire + iim * iim);

                    // Real-harmonic shape transforms: 4 pi (-i)^l Y_L(G^) F_l(q) e^{-i G.R_a}
                    for (c, ch) in channels.iter().enumerate() {
                        let (fl, _) = shape_form_factor_and_slope(q, r_comp[ch.atom], ch.l);
                        let amp = 4.0 * PI * y[ch.lm] * fl;
                        let center = grid.rules[ch.atom].center;
                        let ph = -(g[0] * center[0] + g[1] * center[1] + g[2] * center[2]);
                        let (pc, ps) = (ph.cos(), ph.sin());
                        // (-i)^l * (pc + i ps)
                        let (re, im) = match ch.l % 4 {
                            0 => (pc, ps),
                            1 => (ps, -pc),
                            2 => (-pc, -ps),
                            _ => (-ps, pc),
                        };
                        g_re[c] = amp * re;
                        g_im[c] = amp * im;
                    }
                    for a in 0..n_ch {
                        let wa_re = g_re[a] * kernel;
                        let wa_im = g_im[a] * kernel;
                        uion_loc[a] += wa_re * ire + wa_im * iim;
                        let row = a * n_ch;
                        for b in a..n_ch {
                            u_loc[row + b] += wa_re * g_re[b] + wa_im * g_im[b];
                        }
                    }
                }
                (u_loc, uion_loc, eion_loc)
            })
            .collect();

        let mut u = DMatrix::<f64>::zeros(n_ch, n_ch);
        let mut u_ion = vec![0.0_f64; n_ch];
        let mut e_ion = 0.0_f64;
        for (u_loc, uion_loc, eion_loc) in parts {
            e_ion += eion_loc;
            for a in 0..n_ch {
                u_ion[a] += uion_loc[a];
                for b in a..n_ch {
                    u[(a, b)] += u_loc[a * n_ch + b];
                }
            }
        }
        let inv_vol = 1.0 / volume;
        let two_inv_vol = 2.0 / volume;
        e_ion *= inv_vol;
        for a in 0..n_ch {
            u_ion[a] *= two_inv_vol;
            for b in a..n_ch {
                let val = u[(a, b)] * two_inv_vol;
                u[(a, b)] = val;
                u[(b, a)] = val;
            }
            u[(a, a)] += shape_onsite_tail(r_comp[channels[a].atom], channels[a].l, dense_cutoff)?;
        }

        // 3. Point-ion minus Gaussian-ion real-space constant (periodic translations only).
        let ion_constant = compute_ion_constant(cell, &grid.rules, &charges, net_charge);

        // 4. Short-range ion-compensation minus onsite ion-compensation (`linear`).
        let linear = compute_linear(
            ctx,
            cell,
            &grid.rules,
            &channels,
            &r_comp,
            &charges,
            &potentials,
        )?;

        // 5. Near-neighbor list for local compensation remainder evaluation on PeriodicGrid.
        let comp_near: Vec<Vec<(u32, [f64; 3])>> = grid
            .points
            .par_iter()
            .map(|&p| {
                let mut list = Vec::new();
                for (a, rule) in grid.rules.iter().enumerate() {
                    let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                    for t in cell.translations_around(delta, COMP_REACH) {
                        let d: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= COMP_REACH * COMP_REACH {
                            list.push((a as u32, d));
                        }
                    }
                }
                list
            })
            .collect();

        Ok(Self {
            channels,
            atom_channels,
            q_ion,
            l_comp_max,
            r_comp,
            charges,
            potentials,
            v_lr_grid,
            u,
            u_ion,
            e_ion,
            ion_constant,
            linear,
            species_constant,
            dense_g,
            comp_near,
            net_charge,
        })
    }

    /// Pack flat compensation moments `q` into `Electrostatics`'s `[atom][lm]` layout.
    pub(crate) fn pack_moments(&self, q: &[f64], lmodel: usize) -> Vec<Vec<f64>> {
        let nmodel = count(lmodel);
        let atoms = self.atom_channels.len();
        let mut moments = vec![vec![0.0_f64; nmodel]; atoms];
        for (c, ch) in self.channels.iter().enumerate() {
            if ch.l <= lmodel {
                moments[ch.atom][ch.lm] += q[c];
            }
        }
        moments
    }

    /// Evaluate the periodic compensation potential `V_H^per[n^](r_g)` on `PeriodicGrid` for the
    /// real compensation moments `q`.
    pub(crate) fn compensation_potential(
        &self,
        grid: &PeriodicGrid<f64>,
        es: &Electrostatics<f64>,
        q: &[f64],
    ) -> Vec<f64> {
        let n = grid.len();
        let isolated = grid.cell.is_isolated();
        let volume = grid.cell.volume;
        let lmodel = es.lmax.min(ewald::LMODEL);
        let moments = self.pack_moments(q, lmodel);
        let coeffs = es.model_density(&moments);
        let all_pts: Vec<usize> = (0..n).collect();
        let mut v = es.at_points_planned(&coeffs, &all_pts, es.plan_for_all());

        // 3D cell-mean subtraction for l=0 remainder.
        let mut mean_shift = 0.0;
        if !isolated {
            for (c, ch) in self.channels.iter().enumerate() {
                if ch.l == 0 {
                    mean_shift += q[c] * remainder_cell_mean(self.r_comp[ch.atom], volume);
                }
            }
        }

        let nlm = count(self.l_comp_max);
        let l_max_plus1 = self.l_comp_max + 1;
        let chunk = 512usize;
        v.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(bi, v_chunk)| {
                let first = bi * chunk;
                let mut y = vec![0.0_f64; nlm];
                let mut vr_l = vec![0.0_f64; l_max_plus1];
                for (i, dst) in v_chunk.iter_mut().enumerate() {
                    let g = first + i;
                    let mut loc = -mean_shift;
                    for &(atom_u32, delta) in &self.comp_near[g] {
                        let a = atom_u32 as usize;
                        let (start, cnt) = self.atom_channels[a];
                        if cnt == 0 {
                            continue;
                        }
                        let d2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                        let d = d2.sqrt();
                        let u = if d > 1e-30 {
                            [delta[0] / d, delta[1] / d, delta[2] / d]
                        } else {
                            [0.0, 0.0, 1.0]
                        };
                        harmonics(self.l_comp_max, u, &mut y);
                        let rg = self.r_comp[a];
                        let mut atom_lmax = 0usize;
                        for c in start..start + cnt {
                            atom_lmax = atom_lmax.max(self.channels[c].l);
                        }
                        for l in 0..=atom_lmax {
                            vr_l[l] = remainder_potential_and_slope(d, rg, l).0;
                        }
                        for c in start..start + cnt {
                            let qc = q[c];
                            if qc != 0.0 {
                                let ch = &self.channels[c];
                                loc += qc * vr_l[ch.l] * y[ch.lm];
                            }
                        }
                    }
                    *dst += loc;
                }
            });
        v
    }

    /// Exact discrete adjoint `w[c] = sum_g W_g rho_g V_H^per[g_c](r_g)` so that
    /// `sum_g W_g rho_g V_H^per[n^](r_g) == sum_c q[c] w[c]` to machine precision.
    pub(crate) fn smooth_compensation_moments(
        &self,
        grid: &PeriodicGrid<f64>,
        es: &Electrostatics<f64>,
        rho: &[f64],
    ) -> Vec<f64> {
        let n = grid.len();
        let n_ch = self.channels.len();
        let isolated = grid.cell.is_isolated();
        let volume = grid.cell.volume;
        let lmodel = es.lmax.min(ewald::LMODEL);

        // Reciprocal part via exact transpose of `model_density` + `at_points_planned`.
        let recip = es.to_vectors_planned(es.plan_for_all(), |g| grid.weight[g] * rho[g]);
        let qbar = es.model_adjoint(&recip);

        let mut w = vec![0.0_f64; n_ch];
        for (c, ch) in self.channels.iter().enumerate() {
            if ch.l <= lmodel {
                w[c] = qbar[ch.atom][ch.lm];
            }
        }

        // Local remainder part + total smooth electron count for 3D mean shift.
        let nlm = count(self.l_comp_max);
        let l_max_plus1 = self.l_comp_max + 1;
        let chunk = 512usize;
        let parts: Vec<(Vec<f64>, f64)> = (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|bi| {
                let first = bi * chunk;
                let end = (first + chunk).min(n);
                let mut w_loc = vec![0.0_f64; n_ch];
                let mut ne_loc = 0.0_f64;
                let mut y = vec![0.0_f64; nlm];
                let mut vr_l = vec![0.0_f64; l_max_plus1];
                for g in first..end {
                    let wr = grid.weight[g] * rho[g];
                    ne_loc += wr;
                    if wr == 0.0 {
                        continue;
                    }
                    for &(atom_u32, delta) in &self.comp_near[g] {
                        let a = atom_u32 as usize;
                        let (start, cnt) = self.atom_channels[a];
                        if cnt == 0 {
                            continue;
                        }
                        let d2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                        let d = d2.sqrt();
                        let u = if d > 1e-30 {
                            [delta[0] / d, delta[1] / d, delta[2] / d]
                        } else {
                            [0.0, 0.0, 1.0]
                        };
                        harmonics(self.l_comp_max, u, &mut y);
                        let rg = self.r_comp[a];
                        let mut atom_lmax = 0usize;
                        for c in start..start + cnt {
                            atom_lmax = atom_lmax.max(self.channels[c].l);
                        }
                        for l in 0..=atom_lmax {
                            vr_l[l] = remainder_potential_and_slope(d, rg, l).0;
                        }
                        for c in start..start + cnt {
                            let ch = &self.channels[c];
                            w_loc[c] += wr * vr_l[ch.l] * y[ch.lm];
                        }
                    }
                }
                (w_loc, ne_loc)
            })
            .collect();

        let mut ne_smooth = 0.0_f64;
        for (w_loc, ne_loc) in parts {
            ne_smooth += ne_loc;
            for (dst, src) in w.iter_mut().zip(w_loc) {
                *dst += src;
            }
        }
        if !isolated {
            for (c, ch) in self.channels.iter().enumerate() {
                if ch.l == 0 {
                    w[c] -= ne_smooth * remainder_cell_mean(self.r_comp[ch.atom], volume);
                }
            }
        }
        w
    }

    /// Analytic gradient `dE / dR_a` and strain derivative `dE / d eps_ij` of the dense reciprocal
    /// electrostatic energy `1/2 Q^T U Q + Q^T U_ion + E_ion` plus `ion_constant` and `Q^T linear`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn electrostatic_derivatives(
        &self,
        ctx: &Context,
        grid: &PeriodicGrid<f64>,
        q: &[f64],
        stress: bool,
    ) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3])> {
        let atoms = self.atom_channels.len();
        let n_ch = self.channels.len();
        let cell = &grid.cell;
        let volume = cell.volume;
        let sigma2 = PAW_SIGMA * PAW_SIGMA;
        let nlm = count(self.l_comp_max);

        // 1. Reciprocal dense sum: E_rec = (1/vol) sum_{G in half} K(G) |hat_n(G) + hat_ion(G)|^2
        //    Wait: (1/2) Q^T U_rec Q + Q^T U_ion + E_ion = (1/vol) sum_{G in half} K(G) |S_tot(G)|^2
        //    where S_tot(G) = sum_c Q_c hat_g_c(G) + sum_a (-Z_a) exp(-sigma^2 G^2 / 2) e^{-i G.R_a}!
        //    Check the factor!
        //    For U: 1/2 * (2/vol) * Re(S_g^* S_g) = (1/vol) |S_g|^2.
        //    For U_ion: (2/vol) * Re(S_g^* S_ion).
        //    For E_ion: (1/vol) |S_ion|^2.
        //    Sum = (1/vol) |S_g + S_ion|^2!
        //    That collapses the entire dense-sum gradient and strain derivative into O(N_ch) per G!
        let chunk = 512usize;
        let parts: Vec<(Vec<[f64; 3]>, [[f64; 3]; 3])> = self
            .dense_g
            .par_chunks(chunk)
            .map(|g_slice| {
                let mut dedr = vec![[0.0_f64; 3]; atoms];
                let mut vir = [[0.0_f64; 3]; 3];
                let mut y = vec![0.0_f64; nlm];
                let mut dy: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0_f64; nlm]);
                let mut atom_re = vec![0.0_f64; atoms];
                let mut atom_im = vec![0.0_f64; atoms];
                let mut d_s_re = [[0.0_f64; 3]; 3];
                let mut d_s_im = [[0.0_f64; 3]; 3];
                for &g in g_slice {
                    let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                    let qnorm = g2.sqrt();
                    let inv_q = 1.0 / qnorm;
                    let u_dir = [g[0] * inv_q, g[1] * inv_q, g[2] * inv_q];
                    let kernel = 4.0 * PI * cell.kernel_factor(g, g2, None) / g2;
                    if stress {
                        harmonics_with_gradient(self.l_comp_max, u_dir, &mut y, &mut dy);
                    } else {
                        harmonics(self.l_comp_max, u_dir, &mut y);
                    }
                    let env = (-0.5 * sigma2 * g2).exp();

                    atom_re.fill(0.0);
                    atom_im.fill(0.0);
                    if stress {
                        d_s_re = [[0.0; 3]; 3];
                        d_s_im = [[0.0; 3]; 3];
                    }

                    // Ion contribution per atom: (-Z_a) exp(-sigma^2 G^2 / 2) e^{-i G.R_a}
                    for (a, rule) in grid.rules.iter().enumerate() {
                        let ph = -(g[0] * rule.center[0]
                            + g[1] * rule.center[1]
                            + g[2] * rule.center[2]);
                        let (pc, ps) = (ph.cos(), ph.sin());
                        let w = -self.charges[a] * env;
                        let re = w * pc;
                        let im = w * ps;
                        atom_re[a] += re;
                        atom_im[a] += im;
                        if stress {
                            // d/d eps_ij of exp(-sigma^2 G^2 / 2) = +sigma^2 G_i G_j exp(...)
                            // (under G -> (I - eps^T) G, d(G^2)/d eps_ij = -2 G_i G_j)
                            for i in 0..3 {
                                for j in 0..3 {
                                    let f = sigma2 * g[i] * g[j];
                                    d_s_re[i][j] += re * f;
                                    d_s_im[i][j] += im * f;
                                }
                            }
                        }
                    }

                    // Compensation contribution per channel
                    for c in 0..n_ch {
                        let qc = q[c];
                        if qc == 0.0 {
                            continue;
                        }
                        let ch = &self.channels[c];
                        let (fl, dfl) =
                            shape_form_factor_and_slope(qnorm, self.r_comp[ch.atom], ch.l);
                        let center = grid.rules[ch.atom].center;
                        let ph = -(g[0] * center[0] + g[1] * center[1] + g[2] * center[2]);
                        let (pc, ps) = (ph.cos(), ph.sin());
                        let (ere, eim) = match ch.l % 4 {
                            0 => (pc, ps),
                            1 => (ps, -pc),
                            2 => (-pc, -ps),
                            _ => (-ps, pc),
                        };
                        let amp = 4.0 * PI * qc * y[ch.lm] * fl;
                        atom_re[ch.atom] += amp * ere;
                        atom_im[ch.atom] += amp * eim;
                        if stress {
                            // d(fl * Y_L(G^)) / d G_j = dfl * u_j * Y_L + fl * dy_j / qnorm
                            // Under G -> (I - eps^T) G: d G_j / d eps_ik = -G_i delta_{jk}
                            // Wait: check (I - eps^T) G: [(I - eps^T) G]_k = G_k - sum_i eps_{ik} G_i!
                            // So d G_k / d eps_{ij} = -G_i delta_{jk} -> d/d eps_ij = -G_i d/d G_j!
                            let mut grad_g = [0.0_f64; 3];
                            for j in 0..3 {
                                grad_g[j] = 4.0
                                    * PI
                                    * qc
                                    * (dfl * u_dir[j] * y[ch.lm] + fl * dy[j][ch.lm] * inv_q);
                            }
                            for i in 0..3 {
                                for j in 0..3 {
                                    let da = -g[i] * grad_g[j];
                                    d_s_re[i][j] += da * ere;
                                    d_s_im[i][j] += da * eim;
                                }
                            }
                        }
                    }

                    let mut s_re = 0.0;
                    let mut s_im = 0.0;
                    for a in 0..atoms {
                        s_re += atom_re[a];
                        s_im += atom_im[a];
                    }

                    // Position derivative: d/d R_{a, k} of (1/vol) K |S|^2
                    // d S_a / d R_{a, k} = -i G_k S_a = (G_k S_a.im, -G_k S_a.re)
                    // d |S|^2 / d R_{a, k} = 2 Re(S^* (-i G_k S_a)) = 2 G_k (S.re S_a.im - S.im S_a.re)
                    let scale = 2.0 * kernel / volume;
                    for a in 0..atoms {
                        let cross = s_re * atom_im[a] - s_im * atom_re[a];
                        for k in 0..3 {
                            dedr[a][k] += scale * g[k] * cross;
                        }
                    }

                    if stress {
                        let e_g = kernel * (s_re * s_re + s_im * s_im) / volume;
                        let slope = if cell.is_isolated() {
                            cell.truncated_slope(g, None, f64::INFINITY)
                        } else {
                            std::array::from_fn(|i| {
                                std::array::from_fn(|j| {
                                    (if i == j { -1.0 } else { 0.0 }) + 2.0 * g[i] * g[j] / g2
                                })
                            })
                        };
                        for i in 0..3 {
                            for j in 0..3 {
                                let ds_term = 2.0 * kernel / volume
                                    * (s_re * d_s_re[i][j] + s_im * d_s_im[i][j]);
                                vir[i][j] += e_g * slope[i][j] + ds_term;
                            }
                        }
                    }
                }
                (dedr, vir)
            })
            .collect();

        let mut dedr = vec![[0.0_f64; 3]; atoms];
        let mut vir = [[0.0_f64; 3]; 3];
        for (d_loc, v_loc) in parts {
            for a in 0..atoms {
                for k in 0..3 {
                    dedr[a][k] += d_loc[a][k];
                }
            }
            if stress {
                for i in 0..3 {
                    for j in 0..3 {
                        vir[i][j] += v_loc[i][j];
                    }
                }
            }
        }

        // 2. Real-space ion_constant gradient & strain.
        let (d_ic, v_ic) =
            ion_constant_derivatives(cell, &grid.rules, &self.charges, self.net_charge, stress);
        for a in 0..atoms {
            for k in 0..3 {
                dedr[a][k] += d_ic[a][k];
            }
        }
        if stress {
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] += v_ic[i][j];
                }
            }
        }

        // 3. Real-space Q^T linear gradient & strain.
        let (d_lin, v_lin) = linear_derivatives(
            ctx,
            cell,
            &grid.rules,
            &self.channels,
            &self.r_comp,
            &self.potentials,
            q,
            stress,
        )?;
        for a in 0..atoms {
            for k in 0..3 {
                dedr[a][k] += d_lin[a][k];
            }
        }
        if stress {
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] += v_lin[i][j];
                }
            }
        }

        Ok((dedr, vir))
    }

    /// Analytic gradient `dE/dR` (reciprocal + local remainder) and virial `dE/d eps` of
    /// `E_lr + E_smooth-comp = sum_g W_g rho_g (V_lr^per(r_g) + V_H^per[n^](r_g))`,
    /// returning `(dedr_field_sources_and_point_motion, virial)`.
    pub(crate) fn grid_field_derivatives(
        &self,
        grid: &PeriodicGrid<f64>,
        es: &Electrostatics<f64>,
        rho: &[f64],
        q: &[f64],
        stress: bool,
    ) -> (Vec<[f64; 3]>, [[f64; 3]; 3]) {
        let atoms = self.atom_channels.len();
        let n = grid.len();
        let cell = &grid.cell;
        let volume = cell.volume;
        let lmodel = es.lmax.min(ewald::LMODEL);
        let nmodel = count(lmodel);
        let moments = self.pack_moments(q, lmodel);
        let ng = es.gvectors.len();

        // Build per-atom reciprocal coefficients `c[ig * atoms + a]` of `V_lr^per + V_H^model[n^]`
        // (both live on `es.gvectors` with `ALPHA`!).
        let mut atom_coeff = vec![(0.0_f64, 0.0_f64); ng * atoms];
        let mut y_g = vec![0.0_f64; nmodel];
        let mut dy_g: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0_f64; nmodel]);
        let mut total_coeff = vec![(0.0_f64, 0.0_f64); ng];
        let mut d_total_coeff = if stress {
            vec![[[(0.0_f64, 0.0_f64); 3]; 3]; ng]
        } else {
            vec![]
        };

        for (ig, (_, g)) in es.gvectors.iter().enumerate() {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let qnorm = g2.sqrt();
            let inv_q = 1.0 / qnorm;
            let u = [g[0] * inv_q, g[1] * inv_q, g[2] * inv_q];
            let kernel = cell.kernel_factor(*g, g2, None);
            let f_base = 8.0 * PI / (volume * g2) * (-g2 / (4.0 * ALPHA)).exp() * kernel;
            if stress {
                harmonics_with_gradient(lmodel, u, &mut y_g, &mut dy_g);
            } else {
                harmonics(lmodel, u, &mut y_g);
            }
            let slope = if stress {
                if cell.is_isolated() {
                    cell.truncated_slope(*g, None, ALPHA)
                } else {
                    std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            (if i == j { -1.0 } else { 0.0 })
                                + 2.0 * g[i] * g[j] / g2
                                + g[i] * g[j] / (2.0 * ALPHA)
                        })
                    })
                }
            } else {
                [[0.0; 3]; 3]
            };

            let mut tot = (0.0_f64, 0.0_f64);
            let mut dtot = [[(0.0_f64, 0.0_f64); 3]; 3];
            for (a, rule) in grid.rules.iter().enumerate() {
                let ph = -(g[0] * rule.center[0] + g[1] * rule.center[1] + g[2] * rule.center[2]);
                let (pc, ps) = (ph.cos(), ph.sin());

                // 1. V_lr^per contribution of atom a: (-Z_a f_base) e^{-i G.R_a}
                let lr_re = -self.charges[a] * f_base * pc;
                let lr_im = -self.charges[a] * f_base * ps;
                let mut re = lr_re;
                let mut im = lr_im;

                if stress {
                    for i in 0..3 {
                        for j in 0..3 {
                            dtot[i][j].0 += lr_re * slope[i][j];
                            dtot[i][j].1 += lr_im * slope[i][j];
                        }
                    }
                }

                // 2. V_H^model[n^] contribution of atom a:
                //    sum_{lm} [4 pi sqrt(pi) / (2^(l+1) Gamma(l+3/2)) q_{a,lm} G^l Y_lm(G^) (-i)^l] f_base e^{-i G.R_a}
                for lm in 0..nmodel {
                    let qlm = moments[a][lm];
                    if qlm == 0.0 {
                        continue;
                    }
                    let l = lm.isqrt();
                    let pre = 4.0 * PI * PI.sqrt() / (2.0_f64.powi(l as i32 + 1) * gamma_half(l))
                        * qlm
                        * f_base;
                    let gl = qnorm.powi(l as i32);
                    let amp = pre * gl * y_g[lm];
                    let (ere, eim) = match l % 4 {
                        0 => (pc, ps),
                        1 => (ps, -pc),
                        2 => (-pc, -ps),
                        _ => (-ps, pc),
                    };
                    let cre = amp * ere;
                    let cim = amp * eim;
                    re += cre;
                    im += cim;
                    if stress {
                        // d(G^l Y_lm(G^))/d G_j = l G^(l-1) u_j Y_lm + G^(l-1) dy_j
                        let gl_m1 = if l == 0 {
                            0.0
                        } else {
                            qnorm.powi(l as i32 - 1)
                        };
                        let grad_gy = |j: usize| {
                            if l == 0 {
                                0.0
                            } else {
                                gl_m1 * ((l as f64) * u[j] * y_g[lm] + dy_g[j][lm])
                            }
                        };
                        for i in 0..3 {
                            for j in 0..3 {
                                let d_ang = -g[i] * pre * grad_gy(j);
                                dtot[i][j].0 += cre * slope[i][j] + d_ang * ere;
                                dtot[i][j].1 += cim * slope[i][j] + d_ang * eim;
                            }
                        }
                    }
                }
                atom_coeff[ig * atoms + a] = (re, im);
                tot.0 += re;
                tot.1 += im;
            }
            total_coeff[ig] = tot;
            if stress {
                d_total_coeff[ig] = dtot;
            }
        }

        // Reciprocal position derivative:
        // Point motion (owner): + sum_g W_g rho_g grad_r V_rec(r_g)
        let all_pts: Vec<usize> = (0..n).collect();
        let total_grad = es.gradient_at_points_planned(&total_coeff, &all_pts, es.plan_for_all());

        // Source motion (atom a): - sum_g W_g rho_g grad_r V_rec^a(r_g)
        // Transform W_g rho_g onto es.gvectors once:
        // sums[ig] = (sum_g W_g rho_g cos(G.r_g), -sum_g W_g rho_g sin(G.r_g))
        let sums = es.to_vectors_planned(es.plan_for_all(), |g| grid.weight[g] * rho[g]);
        let mut dedr: Vec<[f64; 3]> = (0..atoms)
            .into_par_iter()
            .map(|a| {
                let mut acc = [0.0_f64; 3];
                for (ig, (_, g)) in es.gvectors.iter().enumerate() {
                    let (cr, ci) = atom_coeff[ig * atoms + a];
                    let (re, im) = sums[ig];
                    // Check sign! V_a(r) = cr cos(G.r) - ci sin(G.r).
                    // dV_a / dR_a = -grad_r V_a(r) = +G (cr sin(G.r) + ci cos(G.r)).
                    // Since sums = (sum w cos(G.r), -sum w sin(G.r)),
                    // sum w (cr sin + ci cos) = -cr * im + ci * re = -(cr * im - ci * re)!
                    // Matches ewald/sources.rs:334 (`t -= contracted_fields`, where contracted = cr*im - ci*re)!
                    let amount = -(cr * im - ci * re);
                    for k in 0..3 {
                        acc[k] += amount * g[k];
                    }
                }
                acc
            })
            .collect();

        // Point motion + local remainder derivative + local remainder virial.
        let nlm_comp = count(self.l_comp_max);
        let chunk = 512usize;
        let parts: Vec<(Vec<[f64; 3]>, [[f64; 3]; 3], f64)> = (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|bi| {
                let first = bi * chunk;
                let end = (first + chunk).min(n);
                let mut d_loc = vec![[0.0_f64; 3]; atoms];
                let mut v_loc = [[0.0_f64; 3]; 3];
                let mut ne_loc = 0.0_f64;
                let mut y = vec![0.0_f64; nlm_comp];
                let mut dy: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0_f64; nlm_comp]);
                for g in first..end {
                    let wr = grid.weight[g] * rho[g];
                    ne_loc += wr;
                    if wr == 0.0 {
                        continue;
                    }
                    let owner = grid.owner[g] as usize;
                    // Reciprocal point motion
                    for k in 0..3 {
                        d_loc[owner][k] += wr * total_grad[g][k];
                    }
                    let o: [f64; 3] =
                        std::array::from_fn(|k| grid.points[g][k] - grid.rules[owner].center[k]);
                    // Local remainder gradient for compensation charges
                    for &(atom_u32, delta) in &self.comp_near[g] {
                        let a = atom_u32 as usize;
                        let (start, cnt) = self.atom_channels[a];
                        if cnt == 0 {
                            continue;
                        }
                        let d2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                        let d = d2.sqrt();
                        let rg = self.r_comp[a];
                        let mut field = [0.0_f64; 3];
                        if d > 1e-12 {
                            let inv_d = 1.0 / d;
                            let u = [delta[0] * inv_d, delta[1] * inv_d, delta[2] * inv_d];
                            harmonics_with_gradient(self.l_comp_max, u, &mut y, &mut dy);
                            for c in start..start + cnt {
                                let qc = q[c];
                                if qc == 0.0 {
                                    continue;
                                }
                                let ch = &self.channels[c];
                                let (vr, dvr) = remainder_potential_and_slope(d, rg, ch.l);
                                for k in 0..3 {
                                    field[k] +=
                                        qc * (dvr * y[ch.lm] * u[k] + vr * inv_d * dy[k][ch.lm]);
                                }
                            }
                        } else {
                            // At r = 0, only l = 1 has a nonzero gradient along Cartesian axes!
                            // Y_{1,1} = sqrt(3/4pi) x/r, Y_{1,-1} = sqrt(3/4pi) y/r, Y_{1,0} = sqrt(3/4pi) z/r.
                            let c1 = (3.0 / (4.0 * PI)).sqrt();
                            let (_, dvr1) = remainder_potential_and_slope(0.0, rg, 1);
                            for c in start..start + cnt {
                                let qc = q[c];
                                let ch = &self.channels[c];
                                if ch.l == 1 {
                                    match ch.m {
                                        1 => field[0] += qc * dvr1 * c1,
                                        -1 => field[1] += qc * dvr1 * c1,
                                        0 => field[2] += qc * dvr1 * c1,
                                        _ => {}
                                    }
                                }
                            }
                        }
                        for k in 0..3 {
                            d_loc[owner][k] += wr * field[k];
                            d_loc[a][k] -= wr * field[k];
                        }
                        if stress {
                            // Under strain, delta = (R_owner + o) - (R_a + T) changes by
                            // d(delta_i)/d eps_ij = (R_owner - R_a - T)_j = (delta - o)_j!
                            // Wait: delta_k = (R_owner - R_a - T)_k + o_k -> d(delta_i)/d eps_{ij} = delta_j - o_j!
                            // Check ewald.rs:2858: `acc[i][j] += wr * field[i] * (delta[j] - o[j])`!
                            // Note: field[i] = dV/d(delta_i), so dV/d eps_{ij} = field[i] * (delta[j] - o[j])!
                            for i in 0..3 {
                                for j in 0..3 {
                                    v_loc[i][j] += wr * field[i] * (delta[j] - o[j]);
                                }
                            }
                        }
                    }
                }
                (d_loc, v_loc, ne_loc)
            })
            .collect();

        let mut vir = [[0.0_f64; 3]; 3];
        let mut ne_smooth = 0.0_f64;
        for (d_loc, v_loc, ne_loc) in parts {
            ne_smooth += ne_loc;
            for a in 0..atoms {
                for k in 0..3 {
                    dedr[a][k] += d_loc[a][k];
                }
            }
            if stress {
                for i in 0..3 {
                    for j in 0..3 {
                        vir[i][j] += v_loc[i][j];
                    }
                }
            }
        }

        // Reciprocal virial of V_lr^per + V_H^model[n^] + 3D cell-mean virial.
        if stress {
            let mut offset_sums = Vec::with_capacity(3);
            for j in 0..3 {
                offset_sums.push(es.to_vectors_planned(es.plan_for_all(), |g| {
                    let owner = grid.owner[g] as usize;
                    let oj = grid.points[g][j] - grid.rules[owner].center[j];
                    grid.weight[g] * rho[g] * oj
                }));
            }
            // Note: sums[ig] = (P_c, -P_s) where P_c = sum w cos(G.r), P_s = sum w sin(G.r).
            // So (pc, ps) = (sums[ig].0, -sums[ig].1) — matching ewald.rs:2898!
            for (ig, (_, g)) in es.gvectors.iter().enumerate() {
                let (pc, ps) = (sums[ig].0, -sums[ig].1);
                let (br, bi) = total_coeff[ig];
                for i in 0..3 {
                    for j in 0..3 {
                        let (wc, ws) = (offset_sums[j][ig].0, -offset_sums[j][ig].1);
                        let (dr, di) = d_total_coeff[ig][i][j];
                        // d/d eps_ij of [br cos(G.r) - bi sin(G.r)]:
                        // (dr pc - di ps) + G_i (br ws + bi wc)  (exact match to ewald.rs:2923!)
                        vir[i][j] += dr * pc - di * ps + g[i] * (br * ws + bi * wc);
                    }
                }
            }
            // 3D cell mean shift: E_mean = -ne_smooth * sum_a Q_{a,00} * c_a / volume
            // d(-E_mean_term)/d eps_ii = +ne_smooth * sum_a Q_{a,00} * c_a / volume!
            if !cell.is_isolated() {
                let mut mean_shift = 0.0;
                for (c, ch) in self.channels.iter().enumerate() {
                    if ch.l == 0 {
                        mean_shift += q[c] * remainder_cell_mean(self.r_comp[ch.atom], volume);
                    }
                }
                for i in 0..3 {
                    vir[i][i] += ne_smooth * mean_shift;
                }
            }
        }

        (dedr, vir)
    }
}

/// Real-space point-ion minus Gaussian-ion constant (using periodic translations only).
fn compute_ion_constant(
    cell: &Cell,
    rules: &[grid::Rule<f64>],
    charges: &[f64],
    net_charge: f64,
) -> f64 {
    let sigma = PAW_SIGMA;
    let two_sigma = 2.0 * sigma;
    let reach = ION_PAIR_REACH * sigma;
    let squares: f64 = charges.iter().map(|z| z * z).sum();
    let mut energy = -squares / (2.0 * PI.sqrt() * sigma);
    for (a, ra) in rules.iter().enumerate() {
        for (b, rb) in rules.iter().enumerate() {
            let d0: [f64; 3] = std::array::from_fn(|k| rb.center[k] - ra.center[k]);
            let zb_za = charges[a] * charges[b];
            for t in cell.translations_around(d0, reach) {
                let r: [f64; 3] = std::array::from_fn(|k| d0[k] - t.vector[k]);
                let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                if d >= 1e-10 && d <= reach {
                    energy += 0.5 * zb_za * libm::erfc(d / two_sigma) / d;
                }
            }
        }
    }
    if !cell.is_isolated() && net_charge != 0.0 {
        let total_z: f64 = charges.iter().sum();
        let reference = 2.0 * PI * sigma * sigma * total_z / cell.volume;
        energy -= reference * net_charge;
    }
    energy
}

fn ion_constant_derivatives(
    cell: &Cell,
    rules: &[grid::Rule<f64>],
    charges: &[f64],
    net_charge: f64,
    stress: bool,
) -> (Vec<[f64; 3]>, [[f64; 3]; 3]) {
    let atoms = rules.len();
    let sigma = PAW_SIGMA;
    let two_sigma = 2.0 * sigma;
    let reach = ION_PAIR_REACH * sigma;
    let mut dedr = vec![[0.0_f64; 3]; atoms];
    let mut vir = [[0.0_f64; 3]; 3];
    for (a, ra) in rules.iter().enumerate() {
        for (b, rb) in rules.iter().enumerate() {
            let d0: [f64; 3] = std::array::from_fn(|k| rb.center[k] - ra.center[k]);
            let zz = 0.5 * charges[a] * charges[b];
            for t in cell.translations_around(d0, reach) {
                let r: [f64; 3] = std::array::from_fn(|k| d0[k] - t.vector[k]);
                let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                if d < 1e-10 || d > reach {
                    continue;
                }
                let x = d / two_sigma;
                let slope = -(libm::erfc(x) / (d * d) + (-x * x).exp() / (PI.sqrt() * sigma * d));
                let fac = zz * slope / d;
                if a != b {
                    for k in 0..3 {
                        dedr[a][k] -= fac * r[k];
                        dedr[b][k] += fac * r[k];
                    }
                }
                if stress {
                    for i in 0..3 {
                        for j in 0..3 {
                            vir[i][j] += fac * r[i] * r[j];
                        }
                    }
                }
            }
        }
    }
    if stress && !cell.is_isolated() && net_charge != 0.0 {
        let total_z: f64 = charges.iter().sum();
        let reference = 2.0 * PI * sigma * sigma * total_z / cell.volume;
        for i in 0..3 {
            vir[i][i] += reference * net_charge;
        }
    }
    (dedr, vir)
}

/// Real-harmonic `linear[ch] = short_range_ion_comp[ch] - onsite_ion_comp[ch]`.
fn compute_linear(
    ctx: &Context,
    cell: &Cell,
    rules: &[grid::Rule<f64>],
    channels: &[CompChannel],
    r_comp: &[f64],
    charges: &[f64],
    potentials: &[LocalPotential],
) -> Result<Vec<f64>> {
    let atoms = rules.len();
    let sigma = PAW_SIGMA;
    let lattice = Matrix3::from_columns(&[
        Vector3::from(cell.a[0]),
        Vector3::from(cell.a[1]),
        Vector3::from(cell.a[2]),
    ]);
    let reaches: Vec<f64> = potentials
        .iter()
        .map(|p| p.reach(sigma))
        .collect::<Result<Vec<_>>>()?;
    let (axes, ang_weights) = lattice_angular_rule(ctx, &lattice, SPHERE_POLAR, SPHERE_AZIMUTHAL)?;
    let dirs: Vec<[f64; 3]> = (0..ang_weights.len())
        .map(|j| [axes[0][j], axes[1][j], axes[2][j]])
        .collect();
    let lmax = channels.iter().map(|c| c.l).max().unwrap_or(0);
    let nlm = count(lmax);
    let mut y_dirs = vec![0.0_f64; dirs.len() * nlm];
    for (j, &d) in dirs.iter().enumerate() {
        harmonics(lmax, d, &mut y_dirs[j * nlm..(j + 1) * nlm]);
    }

    let mut out = vec![0.0_f64; channels.len()];
    for owner in 0..atoms {
        let rows: Vec<usize> = (0..channels.len())
            .filter(|&c| channels[c].atom == owner)
            .collect();
        if rows.is_empty() {
            continue;
        }
        let radius = r_comp[owner];
        let (r, rad_weights) = radial_rule(radius, 0.0, SPHERE_RADIAL)?;
        let points = r.len() * dirs.len();
        let center = rules[owner].center;
        let mut pot = vec![0.0_f64; points];
        let mut dist = vec![0.0_f64; points];
        for (other, species_pot) in potentials.iter().enumerate() {
            let reach = reaches[other] + radius;
            let d0: [f64; 3] = std::array::from_fn(|k| center[k] - rules[other].center[k]);
            for t in cell.translations_around(d0, reach) {
                if other == owner && t.n == [0, 0, 0] {
                    continue;
                }
                let origin: [f64; 3] =
                    std::array::from_fn(|k| rules[other].center[k] + t.vector[k]);
                for (p, dst) in dist.iter_mut().enumerate() {
                    let (i, j) = (p / dirs.len(), p % dirs.len());
                    let dx = center[0] + r[i] * dirs[j][0] - origin[0];
                    let dy = center[1] + r[i] * dirs[j][1] - origin[1];
                    let dz = center[2] + r[i] * dirs[j][2] - origin[2];
                    *dst = (dx * dx + dy * dy + dz * dz).sqrt();
                }
                let long = long_range_potential_in::<f64>(species_pot.charge, sigma, &dist);
                for ((tot, &d), l) in pot.iter_mut().zip(&dist).zip(long) {
                    *tot += species_pot.value(d) - l;
                }
            }
        }
        for &row in &rows {
            let ch = &channels[row];
            let shape = shape_function(&r, radius, ch.l)?;
            let mut sum = 0.0;
            for (i, &wr) in rad_weights.iter().enumerate() {
                let sw = wr * shape[i];
                let base = i * dirs.len();
                for j in 0..dirs.len() {
                    sum += sw * ang_weights[j] * y_dirs[j * nlm + ch.lm] * pot[base + j];
                }
            }
            out[row] = sum;
        }
    }

    // Subtract onsite ion-compensation integral for l = 0 channels.
    for (c, ch) in channels.iter().enumerate() {
        if ch.l != 0 {
            continue;
        }
        let rg = r_comp[ch.atom];
        let r: Vec<f64> = (0..SHAPE_POINTS)
            .map(|i| rg * i as f64 / (SHAPE_POINTS - 1) as f64)
            .collect();
        let shape = shape_function(&r, rg, 0)?;
        let long = long_range_potential_in::<f64>(charges[ch.atom], sigma, &r);
        let integrand: Vec<f64> = (0..r.len())
            .map(|i| shape[i] * long[i] * r[i] * r[i])
            .collect();
        let onsite =
            (4.0 * PI).sqrt() * mandacaru_math::radial::integrate_in::<f64>(&r, &integrand)?;
        out[c] -= onsite;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn linear_derivatives(
    ctx: &Context,
    cell: &Cell,
    rules: &[grid::Rule<f64>],
    channels: &[CompChannel],
    r_comp: &[f64],
    potentials: &[LocalPotential],
    q: &[f64],
    stress: bool,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3])> {
    let atoms = rules.len();
    let sigma = PAW_SIGMA;
    let lattice = Matrix3::from_columns(&[
        Vector3::from(cell.a[0]),
        Vector3::from(cell.a[1]),
        Vector3::from(cell.a[2]),
    ]);
    let reaches: Vec<f64> = potentials
        .iter()
        .map(|p| p.reach(sigma))
        .collect::<Result<Vec<_>>>()?;
    let (axes, ang_weights) = lattice_angular_rule(ctx, &lattice, SPHERE_POLAR, SPHERE_AZIMUTHAL)?;
    let dirs: Vec<[f64; 3]> = (0..ang_weights.len())
        .map(|j| [axes[0][j], axes[1][j], axes[2][j]])
        .collect();
    let lmax = channels.iter().map(|c| c.l).max().unwrap_or(0);
    let nlm = count(lmax);
    let mut y_dirs = vec![0.0_f64; dirs.len() * nlm];
    for (j, &d) in dirs.iter().enumerate() {
        harmonics(lmax, d, &mut y_dirs[j * nlm..(j + 1) * nlm]);
    }

    let mut dedr = vec![[0.0_f64; 3]; atoms];
    let mut vir = [[0.0_f64; 3]; 3];

    for owner in 0..atoms {
        let rows: Vec<usize> = (0..channels.len())
            .filter(|&c| channels[c].atom == owner && q[c] != 0.0)
            .collect();
        if rows.is_empty() {
            continue;
        }
        let radius = r_comp[owner];
        let (r, rad_weights) = radial_rule(radius, 0.0, SPHERE_RADIAL)?;
        let points = r.len() * dirs.len();
        let center = rules[owner].center;
        // Precompute weighted compensation density `w_p * sum_c Q_c g_c(s_p)` on the sphere!
        let mut comp_w = vec![0.0_f64; points];
        for &row in &rows {
            let ch = &channels[row];
            let qc = q[row];
            let shape = shape_function(&r, radius, ch.l)?;
            for (i, &wr) in rad_weights.iter().enumerate() {
                let sw = qc * wr * shape[i];
                let base = i * dirs.len();
                for j in 0..dirs.len() {
                    comp_w[base + j] += sw * ang_weights[j] * y_dirs[j * nlm + ch.lm];
                }
            }
        }
        let mut dist = vec![0.0_f64; points];
        let mut sampled = vec![0.0_f64; points];
        for (other, species_pot) in potentials.iter().enumerate() {
            let reach = reaches[other] + radius;
            let d0: [f64; 3] = std::array::from_fn(|k| center[k] - rules[other].center[k]);
            for t in cell.translations_around(d0, reach) {
                if other == owner && t.n == [0, 0, 0] {
                    continue;
                }
                let origin: [f64; 3] =
                    std::array::from_fn(|k| rules[other].center[k] + t.vector[k]);
                let delta: [f64; 3] = std::array::from_fn(|k| origin[k] - center[k]);
                for p in 0..points {
                    let (i, j) = (p / dirs.len(), p % dirs.len());
                    let yx = center[0] + r[i] * dirs[j][0] - origin[0];
                    let yy = center[1] + r[i] * dirs[j][1] - origin[1];
                    let yz = center[2] + r[i] * dirs[j][2] - origin[2];
                    dist[p] = (yx * yx + yy * yy + yz * yz).sqrt();
                    sampled[p] = species_pot.slope(dist[p]);
                }
                let slope =
                    short_range_potential_derivative(&sampled, species_pot.charge, sigma, &dist)?;
                let mut pull = [0.0_f64; 3];
                for p in 0..points {
                    let (i, j) = (p / dirs.len(), p % dirs.len());
                    let y = [
                        center[0] + r[i] * dirs[j][0] - origin[0],
                        center[1] + r[i] * dirs[j][1] - origin[1],
                        center[2] + r[i] * dirs[j][2] - origin[2],
                    ];
                    let fac = comp_w[p] * slope[p] / dist[p].max(1e-300);
                    for a in 0..3 {
                        pull[a] += fac * y[a];
                        if stress {
                            for b in 0..3 {
                                vir[a][b] -= fac * y[a] * delta[b];
                            }
                        }
                    }
                }
                if other != owner {
                    for a in 0..3 {
                        dedr[owner][a] += pull[a];
                        dedr[other][a] -= pull[a];
                    }
                }
            }
        }
    }
    Ok((dedr, vir))
}
