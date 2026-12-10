//! Many-Body Dispersion (`MBD@rsSCS`) model.
//!
//! Evaluates the range-separated self-consistent screening many-body dispersion
//! energy and analytical nuclear forces according to:
//! - A. Ambrosetti et al., *J. Chem. Phys.* **140**, 18A508 (2014)
//! - T. Bučko et al., *J. Phys.: Condens. Matter* **28**, 045201 (2016)
//! - T. Gould et al., *J. Chem. Theory Comput.* **12**, 5920 (2016)
//!
//! All internal calculations are performed in atomic units (Hartree, Bohr).

use crate::capability::{check, Feature, Property, System};
use crate::ts::{self, fermi_damping, DispersionResult, ANGSTROM_TO_BOHR};
use mandacaru_math::{
    linalg::real_eigen,
    radial::gauss_legendre,
    units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV},
    Error, Geometry, Result,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// Default number of Gauss–Legendre imaginary-frequency quadrature points.
pub const DEFAULT_N_FREQ: usize = 15;

/// Algebraic frequency-mapping scale parameter $L = 0.6\;\text{Ha}$ (`Ambrosetti2014`).
pub const FREQ_SCALE_L: f64 = 0.6;

/// Fermi damping steepness parameter $d = 6.0$ for `MBD@rsSCS` (`Ambrosetti2014` Eq. 13).
pub const FERMI_D: f64 = 6.0;

/// Default short-range cutoff $R_{\text{SR,cut}} = 120.0\;\text{\AA}$ for periodic `rsSCS` (`Bucko2016` Sec. II.B).
pub const DEFAULT_R_SR_CUT_ANGSTROM: f64 = 120.0;

/// A $\mathbf{k}$-point in Cartesian reciprocal space ($\text{Bohr}^{-1}$) with normalized weight.
#[derive(Debug, Clone, Copy)]
pub struct MbdKPoint {
    /// Cartesian reciprocal-space wavevector $\mathbf{k}$ in $\text{Bohr}^{-1}$.
    pub k_cart: [f64; 3],
    /// Normalized Brillouin-zone weight $w_{\mathbf{k}} > 0$ ($\sum_{\mathbf{k}} w_{\mathbf{k}} = 1$).
    pub weight: f64,
}

/// Options controlling an `MBD@rsSCS` evaluation.
#[derive(Debug, Clone)]
pub struct MbdOptions {
    /// Range-separation parameter $\beta$. If `None`, looked up from `Functional::mbd_beta`.
    pub beta: Option<f64>,
    /// Optional per-atom Hirshfeld volume ratios $v_i = V_i^{\text{AIM}} / V_i^{\text{free}}$.
    /// Defaults to `1.0` for all atoms when `None`.
    pub volume_ratios: Option<Vec<f64>>,
    /// Whether to compute analytical nuclear forces (and crystal stress if periodic).
    pub gradients: bool,
    /// Optional finite-order many-body expansion $K \in \{2, \dots, 6\}$.
    /// When `None`, solves the full coupled QHO Hamiltonian (or Gould remapped integral).
    pub expansion: Option<usize>,
    /// Enable smooth `Gould2016` eigenvalue remapping when modes hit $1 + x_n \le 0$.
    pub eigenvalue_remapping: bool,
    /// Number of Gauss–Legendre imaginary-frequency quadrature points $N_u$ (default `15`).
    pub n_freq: usize,
    /// Optional $\Gamma$-centered $\mathbf{k}$-mesh dimensions $[n_1, n_2, n_3]$ for periodic cells.
    /// Ignored for molecules; defaults to `[1, 1, 1]` ($\Gamma$-only) when `k_points` is `None`.
    pub kpts: Option<[usize; 3]>,
    /// Optional explicit IBZ $\mathbf{k}$-points (Cartesian $\text{Bohr}^{-1}$ and weights summing to 1).
    /// Takes precedence over `kpts` when provided.
    pub k_points: Option<Vec<MbdKPoint>>,
    /// Optional short-range screening cutoff $R_{\text{SR,cut}}$ in Ångström (default `120.0` Å).
    pub r_sr_cut_angstrom: Option<f64>,
    /// Optional precomputed AIM parameters (e.g., from `MBD-NL` nonlocal polarizability).
    /// When `None`, built from `volume_ratios` via [`AimParameters::from_hirshfeld`].
    pub aim_params: Option<AimParameters>,
}

impl Default for MbdOptions {
    fn default() -> Self {
        Self {
            beta: None,
            volume_ratios: None,
            gradients: true,
            expansion: None,
            eigenvalue_remapping: true,
            n_freq: DEFAULT_N_FREQ,
            kpts: None,
            k_points: None,
            r_sr_cut_angstrom: None,
            aim_params: None,
        }
    }
}

/// Output of an `MBD@rsSCS` calculation.
#[derive(Debug, Clone)]
pub struct MbdResult {
    /// MBD correlation energy in Hartree.
    pub energy_ha: f64,
    /// MBD correlation energy in eV.
    pub energy_ev: f64,
    /// Analytical nuclear forces in Hartree/Bohr (shape $N \times 3$).
    pub forces_ha_bohr: Vec<[f64; 3]>,
    /// Analytical nuclear forces in eV/\AA (shape $N \times 3$).
    pub forces_ev_angstrom: Vec<[f64; 3]>,
    /// Cell strain derivative $\partial E_{\text{MBD}} / \partial \varepsilon_{\alpha\beta}$ in Hartree.
    /// Zero for isolated molecules.
    pub strain_ha: [[f64; 3]; 3],
    /// Symmetric crystal stress tensor $\sigma_{\alpha\beta} = \frac{1}{2\Omega}(\partial E/\partial\varepsilon_{\alpha\beta} + \partial E/\partial\varepsilon_{\beta\alpha})$
    /// in $\text{Ha}/\text{Bohr}^3$ (ASE sign convention); `None` for isolated molecules.
    pub stress_ha_bohr3: Option<[[f64; 3]; 3]>,
    /// Minimum eigenvalue $\lambda_{\min}$ of the QHO coupling matrix $M$ (or $1 + x_{\min}$).
    pub min_eigenvalue: f64,
    /// Number of modes remapped via `Gould2016` across the frequency grid (0 if none).
    pub remapped_modes: usize,
    /// Per-order energy breakdown $[E^{(2)}, \dots, E^{(K)}]$ in Hartree when `expansion` is set.
    pub body_energies: Vec<f64>,
    /// Screened static dipole polarizabilities $\bar{\alpha}_p(0)$ in $\text{Bohr}^3$.
    pub screened_alpha_0: Vec<f64>,
    /// Screened homonuclear $C_{6,p}$ coefficients in $\text{Ha}\cdot\text{Bohr}^6$.
    pub screened_c6: Vec<f64>,
    /// Range-separation parameter $\beta$ used.
    pub beta: f64,
}

impl MbdResult {
    /// Convert to the shared [`DispersionResult`] summary used across dispersion methods.
    pub fn to_dispersion_result(&self) -> DispersionResult {
        DispersionResult {
            energy_ha: self.energy_ha,
            energy_ev: self.energy_ev,
            forces_ha_bohr: self.forces_ha_bohr.clone(),
            forces_ev_angstrom: self.forces_ev_angstrom.clone(),
            strain_ha: self.strain_ha,
            stress_ha_bohr3: self.stress_ha_bohr3,
        }
    }
}

/// Atom-in-molecule (AIM) polarizability and vdW parameters for `MBD@rsSCS`.
///
/// Separated from Steps B–D so future multi-Lorentzian fractional-ionic models
/// (`MBD@rsSCS/FI`, `Gould2016` Eq. 12) can swap the parameter builder and
/// [`AimParameters::alpha_at_iu`] evaluator without touching screening or QHO steps.
#[derive(Debug, Clone)]
pub struct AimParameters {
    /// Static AIM dipole polarizabilities $\alpha_p^{\text{AIM}}(0)$ in $\text{Bohr}^3$.
    pub alpha_0: Vec<f64>,
    /// AIM homonuclear $C_{6,p}^{\text{AIM}}$ in $\text{Ha}\cdot\text{Bohr}^6$.
    pub c6: Vec<f64>,
    /// AIM van der Waals radii $R_{\text{vdW},p}^{\text{AIM}}$ in Bohr.
    pub r_vdw: Vec<f64>,
    /// Characteristic QHO excitation frequencies $\omega_p^{\text{AIM}}$ in Ha.
    pub omega: Vec<f64>,
}

impl AimParameters {
    /// Construct single-Lorentzian AIM parameters from free-atom references and Hirshfeld
    /// volume ratios $v_p = V_p^{\text{AIM}} / V_p^{\text{free}}$.
    pub fn from_hirshfeld(numbers: &[u8], volume_ratios: &[f64]) -> Result<Self> {
        if numbers.len() != volume_ratios.len() {
            return Err(Error::Invalid(format!(
                "volume_ratios length ({}) does not match atom count ({})",
                volume_ratios.len(),
                numbers.len()
            )));
        }
        let n = numbers.len();
        let mut alpha_0 = Vec::with_capacity(n);
        let mut c6 = Vec::with_capacity(n);
        let mut r_vdw = Vec::with_capacity(n);
        let mut omega = Vec::with_capacity(n);

        for (&z, &v) in numbers.iter().zip(volume_ratios.iter()) {
            if !v.is_finite() || v <= 0.0 {
                return Err(Error::Invalid(format!(
                    "Hirshfeld volume ratio must be finite and positive, got {v}"
                )));
            }
            let free = ts::free_atom_params(z)?;
            let a0 = v * free.alpha_0;
            let c6_aim = v * v * free.c6;
            let r_aim = v.cbrt() * free.r0_bohr;
            let w_aim = (4.0 / 3.0) * c6_aim / (a0 * a0);
            alpha_0.push(a0);
            c6.push(c6_aim);
            r_vdw.push(r_aim);
            omega.push(w_aim);
        }

        Ok(Self {
            alpha_0,
            c6,
            r_vdw,
            omega,
        })
    }

    /// Construct single-Lorentzian AIM parameters from nonlocal `MBD-NL` static polarizabilities
    /// $\alpha_{0,p}^{\text{NL}}$ and $C_{6,p}^{\text{NL}}$ (`Hermann2020`).
    pub fn from_nl(numbers: &[u8], alpha_0_nl: &[f64], c6_nl: &[f64]) -> Result<Self> {
        if numbers.len() != alpha_0_nl.len() || numbers.len() != c6_nl.len() {
            return Err(Error::Invalid(format!(
                "MBD-NL parameter lengths ({}, {}) must match atom count ({})",
                alpha_0_nl.len(),
                c6_nl.len(),
                numbers.len()
            )));
        }
        let n = numbers.len();
        let mut alpha_0 = Vec::with_capacity(n);
        let mut c6 = Vec::with_capacity(n);
        let mut r_vdw = Vec::with_capacity(n);
        let mut omega = Vec::with_capacity(n);
        for (&z, (&a0, &c6_val)) in numbers.iter().zip(alpha_0_nl.iter().zip(c6_nl.iter())) {
            let free = ts::free_atom_params(z)?;
            let a0_safe = if a0.is_finite() && a0 > 1e-12 {
                a0
            } else {
                free.alpha_0
            };
            let c6_safe = if c6_val.is_finite() && c6_val > 1e-12 {
                c6_val
            } else {
                free.c6 * (a0_safe / free.alpha_0).powi(2)
            };
            let r_aim = free.r0_bohr * (a0_safe / free.alpha_0).cbrt();
            let w_aim = (4.0 / 3.0) * c6_safe / (a0_safe * a0_safe);
            alpha_0.push(a0_safe);
            c6.push(c6_safe);
            r_vdw.push(r_aim);
            omega.push(w_aim);
        }
        Ok(Self {
            alpha_0,
            c6,
            r_vdw,
            omega,
        })
    }

    /// Number of atoms.
    #[inline]
    pub fn len(&self) -> usize {
        self.alpha_0.len()
    }

    /// Returns `true` if there are no atoms.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.alpha_0.is_empty()
    }

    /// Evaluate dynamic isotropic AIM polarizability $\alpha_p^{\text{AIM}}(i u)$ at
    /// imaginary frequency $u \ge 0$.
    pub fn alpha_at_iu(&self, u: f64) -> Vec<f64> {
        self.alpha_0
            .iter()
            .zip(self.omega.iter())
            .map(|(&a0, &w)| {
                let ratio = u / w;
                a0 / (1.0 + ratio * ratio)
            })
            .collect()
    }
}

/// Look up the default `MBD@rsSCS` range-separation parameter $\beta$ for an XC functional.
pub fn functional_mbd_beta(xc: &str) -> Result<f64> {
    let name = xc.to_ascii_lowercase();
    crate::FUNCTIONALS
        .iter()
        .find(|f| f.name == name)
        .and_then(|f| f.mbd_beta)
        .ok_or_else(|| {
            match check(
                Feature::MbdUnparametrized,
                System::Any,
                Property::Energy,
                xc,
            ) {
                Err(err) => err,
                Ok(()) => Error::Unsupported(format!(
                    "vdw='mbd' is not parametrized for functional {xc:?} without an explicit mbd_beta"
                )),
            }
        })
}

/// Look up the default `MBD-NL` range-separation parameter $\beta$ for an XC functional
/// (`Hermann2020`).
pub fn functional_mbd_nl_beta(xc: &str) -> Result<f64> {
    let name = xc.to_ascii_lowercase();
    crate::FUNCTIONALS
        .iter()
        .find(|f| f.name == name)
        .and_then(|f| f.mbd_nl_beta)
        .ok_or_else(|| {
            match check(
                Feature::MbdUnparametrized,
                System::Any,
                Property::Energy,
                xc,
            ) {
                Err(err) => err,
                Ok(()) => Error::Unsupported(format!(
                    "vdw='mbd-nl' is not parametrized for functional {xc:?} without an explicit mbd_beta"
                )),
            }
        })
}

/// Gauss–Legendre imaginary-frequency quadrature grid mapped via
/// $u_q = L(1 + t_q)/(1 - t_q)$ with $L = 0.6\;\text{Ha}$.
#[derive(Debug, Clone)]
pub struct FrequencyGrid {
    /// Positive imaginary frequencies $u_q > 0$ in Ha.
    pub u: Vec<f64>,
    /// Effective quadrature weights $w_q^{\text{eff}} = w_q^{\text{GL}} \cdot 2L / (1 - t_q)^2$.
    pub w_eff: Vec<f64>,
}

impl FrequencyGrid {
    /// Build an $N_u$-point Gauss–Legendre imaginary-frequency grid.
    pub fn new(n_freq: usize) -> Result<Self> {
        if !(2..=4096).contains(&n_freq) {
            return Err(Error::Invalid(format!(
                "mbd n_freq must be in 2..=4096, got {n_freq}"
            )));
        }
        let nodes = gauss_legendre(n_freq)?;
        let mut u = Vec::with_capacity(n_freq);
        let mut w_eff = Vec::with_capacity(n_freq);
        for (t, w) in nodes {
            let one_minus_t = 1.0 - t;
            u.push(FREQ_SCALE_L * (1.0 + t) / one_minus_t);
            w_eff.push(w * 2.0 * FREQ_SCALE_L / (one_minus_t * one_minus_t));
        }
        Ok(Self { u, w_eff })
    }
}

/// Bare dipole-dipole interaction tensor $T^{\text{bare}}(\mathbf{r})$ and its spatial gradient
/// $\partial T^{\alpha\beta,\text{bare}} / \partial r_\gamma$, where $\mathbf{r} = \mathbf{R}_i - \mathbf{R}_j$.
#[inline]
pub(crate) fn t_bare_and_grad(r_vec: [f64; 3], r: f64) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let r2 = r * r;
    let inv_r5 = 1.0 / (r2 * r2 * r);
    let inv_r7 = inv_r5 / r2;

    let mut t = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { r2 } else { 0.0 };
            t[a][b] = (delta - 3.0 * r_vec[a] * r_vec[b]) * inv_r5;
        }
    }

    let mut dt = [[[0.0; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for g in 0..3 {
                let d_ab = if a == b { r_vec[g] } else { 0.0 };
                let d_ag = if a == g { r_vec[b] } else { 0.0 };
                let d_bg = if b == g { r_vec[a] } else { 0.0 };
                dt[a][b][g] = (15.0 * r_vec[a] * r_vec[b] * r_vec[g]
                    - 3.0 * r2 * (d_ab + d_ag + d_bg))
                    * inv_r7;
            }
        }
    }
    (t, dt)
}

/// Gauss-Gaussian damped dipole tensor $T^{\text{GG}}(\mathbf{r}, \sigma)$ and its spatial
/// gradient $\partial T^{\alpha\beta,\text{GG}} / \partial r_\gamma$ at fixed $\sigma$.
#[inline]
pub(crate) fn t_gg_and_grad(
    r_vec: [f64; 3],
    r: f64,
    sigma: f64,
) -> ([[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let (t_bare, dt_bare) = t_bare_and_grad(r_vec, r);
    let zeta = r / sigma;
    let (g1, g1_p, g2, g2_p) = if zeta > 30.0 {
        (1.0, 0.0, 0.0, 0.0)
    } else {
        let z2 = zeta * zeta;
        let exp_mz2 = (-z2).exp();
        let two_over_sqrt_pi = 2.0 / PI.sqrt();
        let g1 = libm::erf(zeta) - two_over_sqrt_pi * zeta * exp_mz2;
        let g1_p = 2.0 * two_over_sqrt_pi * z2 * exp_mz2;
        let g2 = 2.0 * two_over_sqrt_pi * z2 * zeta * exp_mz2;
        let g2_p = 2.0 * two_over_sqrt_pi * (3.0 * z2 - 2.0 * z2 * z2) * exp_mz2;
        (g1, g1_p, g2, g2_p)
    };

    let r2 = r * r;
    let inv_r5 = 1.0 / (r2 * r2 * r);
    let inv_r7 = inv_r5 / r2;
    let inv_sigma_r = 1.0 / (sigma * r);

    let mut t_gg = [[0.0; 3]; 3];
    let mut dt_gg = [[[0.0; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let rr_r5 = r_vec[a] * r_vec[b] * inv_r5;
            t_gg[a][b] = g1 * t_bare[a][b] + g2 * rr_r5;
            for g in 0..3 {
                let d_zeta_rg = r_vec[g] * inv_sigma_r;
                let d_ag = if a == g { r_vec[b] } else { 0.0 };
                let d_bg = if b == g { r_vec[a] } else { 0.0 };
                let d_rr_r5 = (r2 * (d_ag + d_bg) - 5.0 * r_vec[a] * r_vec[b] * r_vec[g]) * inv_r7;
                dt_gg[a][b][g] = g1_p * d_zeta_rg * t_bare[a][b]
                    + g1 * dt_bare[a][b][g]
                    + g2_p * d_zeta_rg * rr_r5
                    + g2 * d_rr_r5;
            }
        }
    }
    (t_gg, dt_gg)
}

/// Screened per-atom parameters and their nuclear coordinate derivatives
/// $\partial / \partial R_a^\gamma$ (indexed as `[atom_p][atom_a][axis_g]`).
struct ScreenedParams {
    alpha_0: Vec<f64>,
    c6: Vec<f64>,
    omega: Vec<f64>,
    r_vdw: Vec<f64>,
    d_alpha_0: Vec<Vec<[f64; 3]>>,
    d_omega: Vec<Vec<[f64; 3]>>,
    d_r_vdw: Vec<Vec<[f64; 3]>>,
}

/// Solve short-range Dyson equation $\tilde{B}(iu) \tilde{A}(iu) = I$ at a single frequency $u$
/// and return isotropic contracted polarizabilities $\tilde{\alpha}_p^{\text{iso}}(iu)$ and
/// optionally their nuclear derivatives $\partial \tilde{\alpha}_p^{\text{iso}} / \partial R_a^\gamma$.
fn solve_rs_scs_at_freq(
    positions: &[[f64; 3]],
    aim: &AimParameters,
    beta: f64,
    u: f64,
    need_grad: bool,
) -> Result<(Vec<f64>, Vec<Vec<[f64; 3]>>)> {
    let n = positions.len();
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

    // Store pair gradient blocks dT_SR[i, j][mu][nu][gamma] for i != j when gradients are requested.
    let mut dt_sr_pairs = if need_grad {
        vec![[[[0.0; 3]; 3]; 3]; n * n]
    } else {
        Vec::new()
    };

    for i in 0..n {
        for j in (i + 1)..n {
            let r_vec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r = (r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2]).sqrt();
            if r < 1e-12 {
                return Err(Error::Invalid(format!(
                    "atoms {i} and {j} are coincident (distance {r} Bohr)"
                )));
            }
            let sigma_ij = (sigmas[i] * sigmas[i] + sigmas[j] * sigmas[j]).sqrt();
            let r_vdw_sum = aim.r_vdw[i] + aim.r_vdw[j];
            let (f_damp, f_prime) = fermi_damping(r, r_vdw_sum, beta, FERMI_D);
            let one_minus_f = 1.0 - f_damp;

            let (t_gg, dt_gg) = t_gg_and_grad(r_vec, r, sigma_ij);
            for mu in 0..3 {
                for nu in 0..3 {
                    let val = one_minus_f * t_gg[mu][nu];
                    b_mat[(3 * i + mu, 3 * j + nu)] = val;
                    b_mat[(3 * j + nu, 3 * i + mu)] = val;
                }
            }

            if need_grad {
                let inv_r = 1.0 / r;
                let mut block_ij = [[[0.0; 3]; 3]; 3];
                let mut block_ji = [[[0.0; 3]; 3]; 3];
                for mu in 0..3 {
                    for nu in 0..3 {
                        for g in 0..3 {
                            let d_val = -f_prime * r_vec[g] * inv_r * t_gg[mu][nu]
                                + one_minus_f * dt_gg[mu][nu][g];
                            block_ij[mu][nu][g] = d_val;
                            block_ji[mu][nu][g] = -d_val;
                        }
                    }
                }
                dt_sr_pairs[i * n + j] = block_ij;
                dt_sr_pairs[j * n + i] = block_ji;
            }
        }
    }

    let a_mat = b_mat
        .try_inverse()
        .ok_or_else(|| Error::Kernel("short-range screening matrix B(iu) is singular".into()))?;

    // Isotropic contraction: alpha_p^iso = (1/3) sum_{alpha, q} A_{pq}^{alpha, alpha}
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
        return Ok((alpha_iso, Vec::new()));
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

    // d(alpha_p^iso)/dR_a^gamma = -(1/3) sum_{alpha} [ A_{p,a}^{alpha,.} . (sum_{j!=a} D_{aj}^gamma S_j^{.,alpha})
    //                                                + sum_{j!=a} A_{p,j}^{alpha,.} . (D_{aj}^gamma S_a^{.,alpha}) ]
    let mut d_alpha_iso = vec![vec![[0.0; 3]; n]; n];
    for a in 0..n {
        for g in 0..3 {
            // u_vec[mu][alpha] = sum_{j!=a, nu} D_{aj}^{mu, nu, gamma} * S_j^{nu, alpha}
            let mut u_vec = [[0.0; 3]; 3];
            // v_vec[j][nu][alpha] = sum_{mu} D_{aj}^{mu, nu, gamma} * S_a^{mu, alpha}
            let mut v_vec = vec![[[0.0; 3]; 3]; n];
            for j in 0..n {
                if j == a {
                    continue;
                }
                let d_aj = &dt_sr_pairs[a * n + j];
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
                d_alpha_iso[p][a][g] = -acc / 3.0;
            }
        }
    }

    Ok((alpha_iso, d_alpha_iso))
}

/// Run Step C (`rsSCS`) across $u = 0$ and the Gauss–Legendre frequency grid.
fn compute_screened_params(
    positions: &[[f64; 3]],
    aim: &AimParameters,
    freq_grid: &FrequencyGrid,
    beta: f64,
    need_grad: bool,
) -> Result<ScreenedParams> {
    let n = positions.len();
    let (alpha_0, d_alpha_0) = solve_rs_scs_at_freq(positions, aim, beta, 0.0, need_grad)?;
    for (p, &a0) in alpha_0.iter().enumerate() {
        if !a0.is_finite() || a0 <= 0.0 {
            return Err(Error::Kernel(format!(
                "non-positive screened static polarizability for atom {p}: {a0}"
            )));
        }
    }

    let mut c6 = vec![0.0; n];
    let mut d_c6 = if need_grad {
        vec![vec![[0.0; 3]; n]; n]
    } else {
        Vec::new()
    };

    for (&u_q, &w_q) in freq_grid.u.iter().zip(freq_grid.w_eff.iter()) {
        let (alpha_q, d_alpha_q) = solve_rs_scs_at_freq(positions, aim, beta, u_q, need_grad)?;
        let pref = (3.0 / PI) * w_q;
        for p in 0..n {
            c6[p] += pref * alpha_q[p] * alpha_q[p];
            if need_grad {
                let d_pref = (6.0 / PI) * w_q * alpha_q[p];
                for a in 0..n {
                    for g in 0..3 {
                        d_c6[p][a][g] += d_pref * d_alpha_q[p][a][g];
                    }
                }
            }
        }
    }

    let mut omega = vec![0.0; n];
    let mut r_vdw = vec![0.0; n];
    let mut d_omega = if need_grad {
        vec![vec![[0.0; 3]; n]; n]
    } else {
        Vec::new()
    };
    let mut d_r_vdw = if need_grad {
        vec![vec![[0.0; 3]; n]; n]
    } else {
        Vec::new()
    };

    for p in 0..n {
        omega[p] = (4.0 / 3.0) * c6[p] / (alpha_0[p] * alpha_0[p]);
        r_vdw[p] = aim.r_vdw[p] * (alpha_0[p] / aim.alpha_0[p]).cbrt();
        if need_grad {
            for a in 0..n {
                for g in 0..3 {
                    d_omega[p][a][g] = (4.0 / 3.0) * d_c6[p][a][g] / (alpha_0[p] * alpha_0[p])
                        - 2.0 * omega[p] * d_alpha_0[p][a][g] / alpha_0[p];
                    d_r_vdw[p][a][g] = (r_vdw[p] / (3.0 * alpha_0[p])) * d_alpha_0[p][a][g];
                }
            }
        }
    }

    Ok(ScreenedParams {
        alpha_0,
        c6,
        omega,
        r_vdw,
        d_alpha_0,
        d_omega,
        d_r_vdw,
    })
}

/// Long-range dipole tensor $T_{\text{LR}}$ and its pair derivatives:
/// - `explicit[i*n + j][mu][nu][gamma]` = $\partial T_{\text{LR},ij}^{\mu\nu} / \partial r_{ij}^\gamma$ at fixed $\tilde{S}$
/// - `d_s[i*n + j][mu][nu]` = $\partial T_{\text{LR},ij}^{\mu\nu} / \partial \tilde{S}_{\text{vdW},ij}$
struct LongRangeTensor {
    t_lr: DMatrix<f64>,
    explicit: Vec<[[[f64; 3]; 3]; 3]>,
    d_s: Vec<[[f64; 3]; 3]>,
}

fn build_t_lr(
    positions: &[[f64; 3]],
    r_vdw_screened: &[f64],
    beta: f64,
    need_grad: bool,
) -> LongRangeTensor {
    let n = positions.len();
    let dim = 3 * n;
    let mut t_lr = DMatrix::<f64>::zeros(dim, dim);
    let mut explicit = if need_grad {
        vec![[[[0.0; 3]; 3]; 3]; n * n]
    } else {
        Vec::new()
    };
    let mut d_s = if need_grad {
        vec![[[0.0; 3]; 3]; n * n]
    } else {
        Vec::new()
    };

    for i in 0..n {
        for j in (i + 1)..n {
            let r_vec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r = (r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2]).sqrt();
            let r_sum = r_vdw_screened[i] + r_vdw_screened[j];
            let s_vdw = beta * r_sum;
            let (f_damp, f_prime) = fermi_damping(r, r_sum, beta, FERMI_D);
            let (t_bare, dt_bare) = t_bare_and_grad(r_vec, r);

            for mu in 0..3 {
                for nu in 0..3 {
                    let val = f_damp * t_bare[mu][nu];
                    t_lr[(3 * i + mu, 3 * j + nu)] = val;
                    t_lr[(3 * j + nu, 3 * i + mu)] = val;
                }
            }

            if need_grad {
                let inv_r = 1.0 / r;
                let df_ds = -(r / s_vdw) * f_prime;
                let mut block_ij = [[[0.0; 3]; 3]; 3];
                let mut block_ji = [[[0.0; 3]; 3]; 3];
                let mut ds_block = [[0.0; 3]; 3];
                for mu in 0..3 {
                    for nu in 0..3 {
                        ds_block[mu][nu] = df_ds * t_bare[mu][nu];
                        for g in 0..3 {
                            let d_val = f_prime * r_vec[g] * inv_r * t_bare[mu][nu]
                                + f_damp * dt_bare[mu][nu][g];
                            block_ij[mu][nu][g] = d_val;
                            block_ji[mu][nu][g] = -d_val;
                        }
                    }
                }
                explicit[i * n + j] = block_ij;
                explicit[j * n + i] = block_ji;
                d_s[i * n + j] = ds_block;
                d_s[j * n + i] = ds_block;
            }
        }
    }

    LongRangeTensor {
        t_lr,
        explicit,
        d_s,
    }
}

/// `Gould2016` smooth eigenvalue remapping $\tilde{x}_n$ and its derivative $d\tilde{x}_n / dx_n$.
///
/// For $x \ge 0$, returns `(x, 1.0)`.
/// For $x < 0$, $\tilde{x} = -\operatorname{erf}\!\left[\frac{\sqrt{\pi}}{2} |x|^4\right]^{1/4}$,
/// which is $C^1$ (in fact $C^8$) continuous at $x = 0$ and strictly $> -1$ for all finite $x$.
#[inline]
pub fn gould_remap(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        return (x, 1.0);
    }
    let ax = -x;
    if ax < 1e-3 {
        // Taylor expansion: erf((sqrt(pi)/2) ax^4)^(1/4) = ax + O(ax^9)
        return (x, 1.0);
    }
    let ax4 = ax * ax * ax * ax;
    let u = 0.5 * PI.sqrt() * ax4;
    if u > 5.5 {
        let eps = (0.25 * libm::erfc(u)).max(1e-15);
        return (-1.0 + eps, 0.0);
    }
    let erf_u = libm::erf(u);
    let x_tilde = -erf_u.powf(0.25);
    let dx_tilde = (ax * ax * ax) * (-u * u).exp() / erf_u.powf(0.75);
    (x_tilde, dx_tilde)
}

/// Evaluate `(ln(1 + x_tilde) - x_tilde, ((1 / (1 + x_tilde)) - 1) * d(x_tilde)/dx)`
/// for `Gould2016` remapping without `0/0` or `exp(-u^2)` underflow for large negative `x`.
#[inline]
pub(crate) fn gould_remap_energy_and_weight(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        return ((1.0 + x).ln() - x, (1.0 / (1.0 + x)) - 1.0);
    }
    let ax = -x;
    if ax < 1e-3 {
        let e = (1.0 + x).ln() - x;
        let w = (1.0 / (1.0 + x)) - 1.0;
        return (e, w);
    }
    let ax3 = ax * ax * ax;
    let u = 0.5 * PI.sqrt() * ax3 * ax;
    if u <= 3.0 {
        let erf_u = libm::erf(u);
        let x_tilde = -erf_u.powf(0.25);
        let dx_tilde = ax3 * (-u * u).exp() / erf_u.powf(0.75);
        let e = (1.0 + x_tilde).ln() - x_tilde;
        let w = ((1.0 / (1.0 + x_tilde)) - 1.0) * dx_tilde;
        return (e, w);
    }

    // For u > 3.0, compute erfcx(u) = exp(u^2) * erfc(u) so exp(-u^2) cancels analytically.
    let erfcx = if u <= 25.0 {
        libm::erfc(u) * (u * u).exp()
    } else {
        let inv_u2 = 1.0 / (u * u);
        let poly = 1.0 + inv_u2 * (-0.5 + inv_u2 * (0.75 + inv_u2 * (-1.875 + inv_u2 * 6.5625)));
        poly / (PI.sqrt() * u)
    };

    let eps = if u <= 25.0 {
        (-u * u).exp() * erfcx
    } else {
        0.0
    };
    let ratio_1px_over_eps = 0.25 + eps * (3.0 / 32.0 + eps * (7.0 / 128.0));
    let ln_1px = -u * u + (erfcx * ratio_1px_over_eps).ln();
    let x_tilde = -1.0 + eps * ratio_1px_over_eps;
    let e = ln_1px - x_tilde;

    let erf_u = 1.0 - eps;
    let w = -x_tilde * ax3 / (erfcx * ratio_1px_over_eps * erf_u.powf(0.75));
    (e, w)
}

/// Accumulate nuclear gradient $\partial E / \partial R_a^\gamma$ from
/// $\operatorname{Tr}\!\left[P \frac{\partial T_{\text{LR}}}{\partial R_a^\gamma}\right]$
/// where $P$ is a symmetric $3N \times 3N$ weight matrix (e.g. $c_i c_j P_{ij}^{\mu\nu}$ for QHO
/// or $s_i s_j P_{q,ij}^{\mu\nu}$ for frequency-integral modes).
fn accumulate_t_lr_grad(
    grad: &mut [[f64; 3]],
    weight_mat: &DMatrix<f64>,
    lr: &LongRangeTensor,
    d_r_vdw: &[Vec<[f64; 3]>],
    beta: f64,
) {
    let n = grad.len();
    // Explicit position derivative: for each pair (a, j), R_a appears in r_{aj} (+1) and r_{ja} (-1).
    // By symmetry of weight_mat and explicit[a,j] = -explicit[j,a], both (a,j) and (j,a) contribute equally:
    // 2 * sum_{j!=a, mu, nu} weight_mat[(a,mu),(j,nu)] * explicit[a,j][mu][nu][gamma].
    for a in 0..n {
        for j in 0..n {
            if j == a {
                continue;
            }
            let exp_aj = &lr.explicit[a * n + j];
            for mu in 0..3 {
                for nu in 0..3 {
                    let w = 2.0 * weight_mat[(3 * a + mu, 3 * j + nu)];
                    for g in 0..3 {
                        grad[a][g] += w * exp_aj[mu][nu][g];
                    }
                }
            }
        }
    }

    // Implicit S_vdW derivative: sum_{i < j} 2 * sum_{mu, nu} weight_mat[(i,mu),(j,nu)] * d_s[i,j][mu][nu] * dS_{ij}/dR_a^g
    for i in 0..n {
        for j in (i + 1)..n {
            let mut ds_scalar = 0.0;
            let ds_ij = &lr.d_s[i * n + j];
            for mu in 0..3 {
                for nu in 0..3 {
                    ds_scalar += 2.0 * weight_mat[(3 * i + mu, 3 * j + nu)] * ds_ij[mu][nu];
                }
            }
            for a in 0..n {
                for g in 0..3 {
                    let ds_ij_dag = beta * (d_r_vdw[i][a][g] + d_r_vdw[j][a][g]);
                    grad[a][g] += ds_scalar * ds_ij_dag;
                }
            }
        }
    }
}

/// Accumulate nuclear gradient from $\operatorname{Tr}[P_q \, \partial X(iu_q) / \partial R_a^\gamma]$
/// for frequency-integral modes (`Gould2016` remapping and 2–6 body expansion).
fn accumulate_x_grad(
    grad: &mut [[f64; 3]],
    p_mat: &DMatrix<f64>,
    lr: &LongRangeTensor,
    screened: &ScreenedParams,
    u_q: f64,
    prefactor: f64,
    beta: f64,
) {
    let n = grad.len();
    let dim = 3 * n;

    let mut s = vec![0.0; n];
    let mut ds = vec![vec![[0.0; 3]; n]; n];
    for i in 0..n {
        let ratio = u_q / screened.omega[i];
        let denom = 1.0 + ratio * ratio;
        let a_iu = screened.alpha_0[i] / denom;
        s[i] = a_iu.sqrt();
        for a in 0..n {
            for g in 0..3 {
                let da_iu = screened.d_alpha_0[i][a][g] / denom
                    + a_iu
                        * (2.0 * ratio * ratio / denom)
                        * (screened.d_omega[i][a][g] / screened.omega[i]);
                ds[i][a][g] = da_iu / (2.0 * s[i]);
            }
        }
    }

    // 2 * sum_i (ds_i/dR_a^g) * sum_{j, mu, nu} p_mat[(i,mu),(j,nu)] * t_lr[(i,mu),(j,nu)] * s[j]
    let mut pt_row_sum = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            let mut block_sum = 0.0;
            for mu in 0..3 {
                for nu in 0..3 {
                    block_sum +=
                        p_mat[(3 * i + mu, 3 * j + nu)] * lr.t_lr[(3 * i + mu, 3 * j + nu)];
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
                acc += 2.0 * ds[i][a][g] * pt_row_sum[i];
            }
            grad[a][g] += prefactor * acc;
        }
    }

    // T_LR derivative weighted by prefactor * s_i * s_j * p_mat
    let mut weight_mat = DMatrix::<f64>::zeros(dim, dim);
    for i in 0..n {
        for j in 0..n {
            let w_ij = prefactor * s[i] * s[j];
            for mu in 0..3 {
                for nu in 0..3 {
                    weight_mat[(3 * i + mu, 3 * j + nu)] = w_ij * p_mat[(3 * i + mu, 3 * j + nu)];
                }
            }
        }
    }
    accumulate_t_lr_grad(grad, &weight_mat, lr, &screened.d_r_vdw, beta);
}

/// Evaluate `MBD@rsSCS` dispersion energy, analytical nuclear forces, and (for periodic systems)
/// crystal stress tensor.
pub fn mbd_rsscs(geometry: &Geometry, functional: &str, options: &MbdOptions) -> Result<MbdResult> {
    if let Some(k) = options.expansion {
        if !(2..=6).contains(&k) {
            return Err(Error::Invalid(format!(
                "mbd expansion order must be in 2..=6, got {k}"
            )));
        }
    }
    let beta = match options.beta {
        Some(b) => {
            if !b.is_finite() || b <= 0.0 {
                return Err(Error::Invalid(format!(
                    "mbd_beta must be finite and positive, got {b}"
                )));
            }
            b
        }
        None => functional_mbd_beta(functional)?,
    };

    if geometry.pbc().iter().any(|&p| p) {
        return crate::mbd_periodic::mbd_rsscs_periodic(geometry, beta, options);
    }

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
            stress_ha_bohr3: None,
            min_eigenvalue: 0.0,
            remapped_modes: 0,
            body_energies: Vec::new(),
            screened_alpha_0: Vec::new(),
            screened_c6: Vec::new(),
            beta,
        });
    }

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
        None => {
            let default_vr;
            let volume_ratios: &[f64] = match &options.volume_ratios {
                Some(vr) => vr.as_slice(),
                None => {
                    default_vr = vec![1.0; n];
                    &default_vr
                }
            };
            AimParameters::from_hirshfeld(numbers, volume_ratios)?
        }
    };
    let freq_grid = FrequencyGrid::new(options.n_freq)?;
    let need_grad = options.gradients;

    let screened = compute_screened_params(positions, &aim, &freq_grid, beta, need_grad)?;
    let lr = build_t_lr(positions, &screened.r_vdw, beta, need_grad);

    let dim = 3 * n;
    let mut grad = vec![[0.0; 3]; n];
    let mut energy_ha = 0.0;
    let min_eigenvalue;
    let mut remapped_modes = 0usize;
    let mut body_energies = Vec::new();

    if let Some(k_max) = options.expansion {
        body_energies = vec![0.0; k_max - 1];
        for (&u_q, &w_q) in freq_grid.u.iter().zip(freq_grid.w_eff.iter()) {
            let mut x_mat = DMatrix::<f64>::zeros(dim, dim);
            let s: Vec<f64> = (0..n)
                .map(|i| {
                    let ratio = u_q / screened.omega[i];
                    (screened.alpha_0[i] / (1.0 + ratio * ratio)).sqrt()
                })
                .collect();
            for i in 0..n {
                for j in 0..n {
                    let sij = s[i] * s[j];
                    for mu in 0..3 {
                        for nu in 0..3 {
                            x_mat[(3 * i + mu, 3 * j + nu)] =
                                sij * lr.t_lr[(3 * i + mu, 3 * j + nu)];
                        }
                    }
                }
            }

            let mut x_pow = x_mat.clone(); // X^1
            let mut p_mat = DMatrix::<f64>::zeros(dim, dim);
            let pref = w_q / (2.0 * PI);
            for k in 2..=k_max {
                let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
                if need_grad {
                    p_mat += sign * &x_pow;
                }
                x_pow = &x_pow * &x_mat;
                let tr = x_pow.trace();
                let e_k = pref * (sign / k as f64) * tr;
                body_energies[k - 2] += e_k;
                energy_ha += e_k;
            }

            if need_grad {
                accumulate_x_grad(&mut grad, &p_mat, &lr, &screened, u_q, pref, beta);
            }
        }
        min_eigenvalue = 0.0;
    } else {
        // Construct QHO coupling matrix M = diag(omega^2) + c * T_LR * c
        let c: Vec<f64> = (0..n)
            .map(|i| screened.omega[i] * screened.alpha_0[i].sqrt())
            .collect();
        let mut m_mat = DMatrix::<f64>::zeros(dim, dim);
        for i in 0..n {
            let w2 = screened.omega[i] * screened.omega[i];
            for mu in 0..3 {
                m_mat[(3 * i + mu, 3 * i + mu)] = w2;
            }
            for j in 0..n {
                let cij = c[i] * c[j];
                for mu in 0..3 {
                    for nu in 0..3 {
                        m_mat[(3 * i + mu, 3 * j + nu)] += cij * lr.t_lr[(3 * i + mu, 3 * j + nu)];
                    }
                }
            }
        }

        let (evals, evecs) = real_eigen(m_mat)?;
        min_eigenvalue = evals.iter().copied().fold(f64::INFINITY, f64::min);

        if min_eigenvalue > 0.0 {
            let e_coupled: f64 = evals.iter().map(|&lam| 0.5 * lam.sqrt()).sum();
            let e_uncoupled: f64 = screened.omega.iter().map(|&w| 1.5 * w).sum();
            energy_ha = e_coupled - e_uncoupled;

            if need_grad {
                // P = sum_p (1 / (4 sqrt(lambda_p))) u_p u_p^T
                let mut p_mat = DMatrix::<f64>::zeros(dim, dim);
                for (p_idx, &lam) in evals.iter().enumerate() {
                    let inv_4sqrt = 0.25 / lam.sqrt();
                    let col = evecs.column(p_idx);
                    for r in 0..dim {
                        let vr = inv_4sqrt * col[r];
                        for c_idx in r..dim {
                            let val = vr * col[c_idx];
                            p_mat[(r, c_idx)] += val;
                            if r != c_idx {
                                p_mat[(c_idx, r)] += val;
                            }
                        }
                    }
                }

                // 1. Diagonal omega^2 term and -3/2 * d(omega)/dR
                for i in 0..n {
                    let p_ii_trace: f64 = (0..3).map(|mu| p_mat[(3 * i + mu, 3 * i + mu)]).sum();
                    let factor = 2.0 * screened.omega[i] * p_ii_trace - 1.5;
                    for a in 0..n {
                        for g in 0..3 {
                            grad[a][g] += factor * screened.d_omega[i][a][g];
                        }
                    }
                }

                // 2. c_i derivative term: 2 * sum_i (dc_i/dR) * sum_j c_j Tr(P_ij T_LR,ij)
                let mut pt_row_sum = vec![0.0; n];
                for i in 0..n {
                    let mut acc = 0.0;
                    for j in 0..n {
                        let mut block_sum = 0.0;
                        for mu in 0..3 {
                            for nu in 0..3 {
                                block_sum += p_mat[(3 * i + mu, 3 * j + nu)]
                                    * lr.t_lr[(3 * i + mu, 3 * j + nu)];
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
                            let dc_i = screened.d_omega[i][a][g] * sqrt_a
                                + w_over_2sq * screened.d_alpha_0[i][a][g];
                            grad[a][g] += 2.0 * dc_i * pt_row_sum[i];
                        }
                    }
                }

                // 3. T_LR derivative term weighted by c_i c_j P_ij
                let mut weight_mat = DMatrix::<f64>::zeros(dim, dim);
                for i in 0..n {
                    for j in 0..n {
                        let cij = c[i] * c[j];
                        for mu in 0..3 {
                            for nu in 0..3 {
                                weight_mat[(3 * i + mu, 3 * j + nu)] =
                                    cij * p_mat[(3 * i + mu, 3 * j + nu)];
                            }
                        }
                    }
                }
                accumulate_t_lr_grad(&mut grad, &weight_mat, &lr, &screened.d_r_vdw, beta);
            }
        } else if !options.eigenvalue_remapping {
            return Err(Error::Invalid(format!(
                "polarization catastrophe in MBD@rsSCS: minimum QHO eigenvalue is {min_eigenvalue:.6e} <= 0; enable eigenvalue_remapping"
            )));
        } else {
            // Gould 2016 eigenvalue remapping via frequency integration
            for (&u_q, &w_q) in freq_grid.u.iter().zip(freq_grid.w_eff.iter()) {
                let mut x_mat = DMatrix::<f64>::zeros(dim, dim);
                let s: Vec<f64> = (0..n)
                    .map(|i| {
                        let ratio = u_q / screened.omega[i];
                        (screened.alpha_0[i] / (1.0 + ratio * ratio)).sqrt()
                    })
                    .collect();
                for i in 0..n {
                    for j in 0..n {
                        let sij = s[i] * s[j];
                        for mu in 0..3 {
                            for nu in 0..3 {
                                x_mat[(3 * i + mu, 3 * j + nu)] =
                                    sij * lr.t_lr[(3 * i + mu, 3 * j + nu)];
                            }
                        }
                    }
                }

                let (x_vals, x_vecs) = real_eigen(x_mat)?;
                let pref = w_q / (2.0 * PI);
                let mut p_mat = DMatrix::<f64>::zeros(dim, dim);

                for (mode_idx, &x_n) in x_vals.iter().enumerate() {
                    if x_n <= -1.0 {
                        remapped_modes += 1;
                    }
                    let (e_mode, mode_w) = gould_remap_energy_and_weight(x_n);
                    energy_ha += pref * e_mode;
                    if need_grad {
                        let col = x_vecs.column(mode_idx);
                        for r in 0..dim {
                            let vr = mode_w * col[r];
                            for c_idx in r..dim {
                                let val = vr * col[c_idx];
                                p_mat[(r, c_idx)] += val;
                                if r != c_idx {
                                    p_mat[(c_idx, r)] += val;
                                }
                            }
                        }
                    }
                }

                if need_grad {
                    accumulate_x_grad(&mut grad, &p_mat, &lr, &screened, u_q, pref, beta);
                }
            }
        }
    }

    let ha_bohr_to_ev_ang = HARTREE_TO_EV / BOHR_TO_ANGSTROM;
    let mut forces_ha_bohr = vec![[0.0; 3]; n];
    let mut forces_ev_angstrom = vec![[0.0; 3]; n];
    if need_grad {
        for a in 0..n {
            for g in 0..3 {
                let f = -grad[a][g];
                forces_ha_bohr[a][g] = f;
                forces_ev_angstrom[a][g] = f * ha_bohr_to_ev_ang;
            }
        }
    }

    Ok(MbdResult {
        energy_ha,
        energy_ev: energy_ha * HARTREE_TO_EV,
        forces_ha_bohr,
        forces_ev_angstrom,
        strain_ha: [[0.0; 3]; 3],
        stress_ha_bohr3: None,
        min_eigenvalue,
        remapped_modes,
        body_energies,
        screened_alpha_0: screened.alpha_0,
        screened_c6: screened.c6,
        beta,
    })
}

/// Convenience wrapper converting Ångström-based cutoff/options if needed, matching `ts.rs` style.
#[inline]
pub fn angstrom_to_bohr(val: f64) -> f64 {
    val * ANGSTROM_TO_BOHR
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_math::LengthUnit;

    #[test]
    fn gould_remap_is_c1_at_zero_and_bounded_below_minus_one() {
        let eps = 1e-6;
        let (ym, dym) = gould_remap(-eps);
        let (yp, dyp) = gould_remap(eps);
        assert!(ym.abs() < 2e-6);
        assert!(yp.abs() < 2e-6);
        assert!((dym - 1.0).abs() < 1e-12);
        assert!((dyp - 1.0).abs() < 1e-12);

        for &x in &[-0.5, -1.0, -1.5, -3.0, -10.0] {
            let (xt, dxt) = gould_remap(x);
            assert!(xt > -1.0 && xt < 0.0, "x={x}, xt={xt}");
            assert!(dxt >= 0.0 && dxt.is_finite(), "x={x}, dxt={dxt}");
            // Check derivative vs central finite difference
            let h = 1e-6;
            let (xp, _) = gould_remap(x + h);
            let (xm, _) = gould_remap(x - h);
            let num = (xp - xm) / (2.0 * h);
            assert!(
                (dxt - num).abs() < 1e-7,
                "x={x}: analytic {dxt} vs num {num}"
            );
        }
    }

    #[test]
    fn t_sr_and_t_lr_matrices_are_symmetric() {
        let geom = Geometry::new(
            vec![8, 1, 1],
            vec![
                [0.0, 0.0, 0.119262],
                [0.0, 0.763239, -0.477047],
                [0.0, -0.763239, -0.477047],
            ],
            [[0.0; 3]; 3],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let aim = AimParameters::from_hirshfeld(geom.numbers(), &[1.0, 1.0, 1.0]).unwrap();
        let lr = build_t_lr(geom.positions(), &aim.r_vdw, 0.83, false);
        for i in 0..9 {
            for j in 0..9 {
                assert!((lr.t_lr[(i, j)] - lr.t_lr[(j, i)]).abs() < 1e-14);
            }
        }
        // Also check T_GG symmetry
        let (t_gg, _) = t_gg_and_grad([1.2, -0.7, 2.1], (1.2_f64.hypot(0.7)).hypot(2.1), 1.8);
        for a in 0..3 {
            for b in 0..3 {
                assert!((t_gg[a][b] - t_gg[b][a]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn single_atom_gives_zero_energy_and_forces() {
        let geom = Geometry::new(
            vec![18],
            vec![[0.0, 0.0, 0.0]],
            [[0.0; 3]; 3],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let res = mbd_rsscs(&geom, "pbe", &MbdOptions::default()).unwrap();
        assert!(res.energy_ha.abs() < 1e-15);
        assert_eq!(res.forces_ha_bohr, vec![[0.0; 3]]);
    }
}
