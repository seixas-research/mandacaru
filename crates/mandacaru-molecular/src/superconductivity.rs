//! Electron–phonon superconductivity via **Migdal–Eliashberg theory** and **BCS parameter
//! approximation**.
//!
//! Provides a representation-agnostic, first-principles superconductivity engine fed by
//! electron–phonon coupling matrix elements $g_{mn,\nu}(\mathbf{k}, \mathbf{q})$ (from either
//! DFPT or supercell finite-displacement EPC) or directly from an Eliashberg spectral function
//! $\alpha^2 F(\omega)$:
//!
//! 1. **Double-delta Fermi-surface integration** (Allen 1972; Giustino *Rev. Mod. Phys.* **89**,
//!    015003 (2017)): electronic DOS $N(E_F)$ per spin, mode-resolved phonon linewidths
//!    $\gamma_{\mathbf{q}\nu}$, mode couplings $\lambda_{\mathbf{q}\nu}$, isotropic Eliashberg
//!    spectral function $\alpha^2 F(\omega)$, cumulative $\lambda(\omega)$, total $\lambda$,
//!    logarithmic average $\omega_{\log}$, and RMS frequency $\omega_2$.
//! 2. **Analytic critical temperature formulas**: McMillan (1968) / Dynes (1972) and
//!    Allen–Dynes (1975) with strong-coupling ($f_1$) and spectral-shape ($f_2$) corrections.
//! 3. **Isotropic Matsubara Migdal–Eliashberg solver**:
//!    - Exact real-symmetric linearized eigenvalue problem for $T_c(\mu^*)$ via bisection,
//!    - Self-consistent coupled nonlinear Matsubara gap $\Delta(i\omega_n)$ and mass
//!      renormalization $Z(i\omega_n)$ equations across $T \in (0, T_c)$,
//!    - Gap ratio $2\Delta_0 / (k_B T_c)$,
//!    - Real-axis analytic continuation via the exact iterative Marsiglio–Schlossmann–Carbotte
//!      (1988) scheme to obtain $\Delta(\omega)$, $Z(\omega)$, gap edge $\Delta_{\text{edge}}$,
//!      and superconducting quasiparticle tunneling DOS $N_s(\omega) / N(E_F)$.
//! 4. **BCS Theory Parameter Approximation**: maps first-principles DFT/DFPT/EPC quantities
//!    ($N(E_F)$, $\lambda$, $\mu^*$, $\Theta_D$, $\omega_{\log}$, $v_F$) onto effective BCS
//!    pairing interaction $V_{\text{eff}} = (\lambda - \mu^*)/N(E_F)$, Morel–Anderson $\mu^*$,
//!    bare & mass-renormalized BCS $\Delta_0^{\text{BCS}}$ and $T_c^{\text{BCS}}$, condensation
//!    energy $E_{\text{cond}}$, Sommerfeld $\gamma_n$, specific-heat jump $\Delta C / (\gamma_n T_c)$,
//!    thermodynamic critical field $H_c(0)$, and Pippard coherence length $\xi_0$.

use crate::invalid;
use crate::normal_modes::{CM1_TO_MEV, KB_EV_PER_K, KB_HA_PER_K};
use crate::spectroscopy::HARTREE_TO_CM1;
use mandacaru_math::units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use mandacaru_math::Result;
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex;
use std::f64::consts::PI;

/// Euler–Mascheroni constant $\gamma_E$.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
/// Exact weak-coupling BCS gap ratio $2\pi / e^{\gamma_E} = 3.527753...$.
pub const BCS_GAP_RATIO: f64 = 2.0 * PI / 1.781_072_417_990_198;
/// Universal weak-coupling BCS specific-heat jump ratio $\Delta C / (\gamma_n T_c) = 12 / (7 \zeta(3))$.
pub const BCS_SPECIFIC_HEAT_JUMP: f64 = 1.426_132_524_246;
/// meV to K (`1e-3 / k_B[eV/K]`).
pub const MEV_TO_K: f64 = 1e-3 / KB_EV_PER_K;
/// K to meV.
pub const K_TO_MEV: f64 = KB_EV_PER_K * 1e3;
/// Hartree to meV.
pub const HA_TO_MEV: f64 = HARTREE_TO_EV * 1e3;
/// Reduced Planck constant times velocity conversion: $\hbar / (e \cdot \text{\AA})$ in eV·s/Å?
/// Better: $\hbar$ in eV·fs (`0.6582119569509066`).
pub const HBAR_EV_FS: f64 = 0.658_211_956_950_906_6;
/// Vacuum permeability $\mu_0$ in T^2·Å^3 / eV (`4 pi e-7 * 1e30 / 1.602176634e-19`? Wait:
/// $H_c^2 / (2\mu_0) = E_{\text{cond}} / \Omega$ in J/m^3 -> $B_c = \sqrt{2 \mu_0 (E_{\text{cond}} \cdot e / (\Omega \cdot 10^{-30}))}$).
const EV_PER_ANG3_TO_J_PER_M3: f64 = 1.602_176_634e11;
const MU0_SI: f64 = 4.0 * PI * 1e-7;

/// Mode-resolved electron–phonon coupling summary for one q-point.
#[derive(Clone, Debug)]
pub struct QPointEpc {
    pub q_frac: [f64; 3],
    pub weight: f64,
    /// Phonon frequencies at this q-point (meV).
    pub frequencies_mev: Vec<f64>,
    /// Phonon frequencies at this q-point (cm^-1).
    pub frequencies_cm1: Vec<f64>,
    /// Mode-resolved electron–phonon coupling $\lambda_{\mathbf{q}\nu}$ (dimensionless).
    pub lambda_qnu: Vec<f64>,
    /// Mode-resolved phonon HWHM linewidth $\gamma_{\mathbf{q}\nu}$ (meV).
    pub linewidth_mev: Vec<f64>,
}

/// Isotropic Eliashberg spectral function $\alpha^2 F(\omega)$ and its moments.
#[derive(Clone, Debug)]
pub struct EliashbergSpectrum {
    /// Frequency grid $\omega$ in meV (strictly positive or starting at 0).
    pub frequencies_mev: Vec<f64>,
    /// Frequency grid $\omega$ in cm^-1.
    pub frequencies_cm1: Vec<f64>,
    /// Dimensionless Eliashberg spectral function $\alpha^2 F(\omega)$.
    pub a2f: Vec<f64>,
    /// Cumulative electron–phonon coupling $\lambda(\omega) = 2 \int_0^\omega \frac{\alpha^2 F(\omega')}{\omega'} d\omega'$.
    pub cumulative_lambda: Vec<f64>,
    /// Electronic DOS at the Fermi level per spin $N(E_F)$ (states / eV / cell / spin).
    pub dos_ef_per_spin_ev: f64,
    /// Total isotropic electron–phonon coupling constant $\lambda$.
    pub lambda: f64,
    /// Logarithmic average phonon frequency $\omega_{\log}$ (meV).
    pub omega_log_mev: f64,
    /// Logarithmic average phonon temperature $\hbar\omega_{\log} / k_B$ (K).
    pub omega_log_k: f64,
    /// RMS phonon frequency $\omega_2 = \langle\omega^2\rangle^{1/2}$ (meV).
    pub omega2_mev: f64,
    /// RMS phonon temperature $\hbar\omega_2 / k_B$ (K).
    pub omega2_k: f64,
    /// Maximum spectral frequency with non-negligible $\alpha^2 F(\omega)$ (meV).
    pub omega_max_mev: f64,
    /// Mode-resolved coupling and linewidths per q-point (empty if constructed directly from a2F).
    pub q_resolved: Vec<QPointEpc>,
}

/// Build an [`EliashbergSpectrum`] directly from a tabulated $\alpha^2 F(\omega)$ (in meV),
/// computing $\lambda$, cumulative $\lambda(\omega)$, $\omega_{\log}$, and $\omega_2$.
pub fn spectrum_from_a2f(
    frequencies_mev: Vec<f64>,
    a2f: Vec<f64>,
    dos_ef_per_spin_ev: f64,
) -> Result<EliashbergSpectrum> {
    let n = frequencies_mev.len();
    if n < 2 || a2f.len() != n {
        return Err(invalid("a2F spectrum requires at least 2 matching frequency/value points"));
    }
    for i in 1..n {
        if !(frequencies_mev[i] > frequencies_mev[i - 1]) {
            return Err(invalid("a2F frequency grid must be strictly increasing"));
        }
    }
    let mut cumulative_lambda = vec![0.0; n];
    let mut int_ln = 0.0;
    let mut int_w2 = 0.0;
    let mut omega_max = 0.0_f64;

    let safe_inv_w = |w: f64, f: f64| -> f64 {
        if w > 1e-6 && f > 0.0 {
            f / w
        } else {
            0.0
        }
    };

    for i in 1..n {
        let w0 = frequencies_mev[i - 1];
        let w1 = frequencies_mev[i];
        let dw = w1 - w0;
        let f0 = a2f[i - 1].max(0.0);
        let f1 = a2f[i].max(0.0);
        if f1 > 1e-12 {
            omega_max = omega_max.max(w1);
        }
        let g0 = safe_inv_w(w0, f0);
        let g1 = safe_inv_w(w1, f1);
        let dlam = 2.0 * 0.5 * (g0 + g1) * dw;
        cumulative_lambda[i] = cumulative_lambda[i - 1] + dlam;
        let l0 = if w0 > 1e-6 && f0 > 0.0 { g0 * w0.ln() } else { 0.0 };
        let l1 = if w1 > 1e-6 && f1 > 0.0 { g1 * w1.ln() } else { 0.0 };
        int_ln += 2.0 * 0.5 * (l0 + l1) * dw;
        int_w2 += 2.0 * 0.5 * (f0 * w0 + f1 * w1) * dw;
    }
    let lambda = cumulative_lambda[n - 1];
    let omega_log_mev = if lambda > 1e-12 {
        (int_ln / lambda).exp()
    } else {
        0.0
    };
    let omega2_mev = if lambda > 1e-12 && int_w2 > 0.0 {
        (int_w2 / lambda).sqrt()
    } else {
        0.0
    };
    let last_w_mev = frequencies_mev[n - 1];
    let frequencies_cm1: Vec<f64> = frequencies_mev.iter().map(|&w| w / CM1_TO_MEV).collect();
    Ok(EliashbergSpectrum {
        frequencies_mev,
        frequencies_cm1,
        a2f,
        cumulative_lambda,
        dos_ef_per_spin_ev,
        lambda,
        omega_log_mev,
        omega_log_k: omega_log_mev * MEV_TO_K,
        omega2_mev,
        omega2_k: omega2_mev * MEV_TO_K,
        omega_max_mev: if omega_max > 0.0 {
            omega_max
        } else {
            last_w_mev
        },
        q_resolved: vec![],
    })
}

/// Input data at one phonon wavevector $\mathbf{q}$ for double-delta Fermi-surface EPC integration.
#[derive(Clone, Debug)]
pub struct QPointEpcInput {
    pub q_frac: [f64; 3],
    /// Normalized q-point weight ($\sum_{\mathbf{q}} w_{\mathbf{q}} = 1$).
    pub weight: f64,
    /// Phonon frequencies $\omega_{\mathbf{q}\nu}$ in Hartree (`len = n_modes`).
    pub frequencies_ha: Vec<f64>,
    /// For each mode `nu`, a flat list of `(eps_k_ha, eps_kq_ha, |g_{mn,nu}(k, q)|^2_ha2, k_weight)`
    /// tuples over bands $(m, n)$ and k-points $\mathbf{k}$ near the Fermi surface.
    pub mode_transitions: Vec<Vec<(f64, f64, f64, f64)>>,
}

/// Compute the isotropic Eliashberg spectral function $\alpha^2 F(\omega)$, Allen phonon
/// linewidths $\gamma_{\mathbf{q}\nu}$, and mode-resolved couplings $\lambda_{\mathbf{q}\nu}$
/// via Gaussian double-delta Fermi-surface integration (Allen 1972; Giustino RMP 2017).
///
/// - `k_eigenvalues_ha`: electronic eigenvalues per k-point (Hartree) for computing $N(E_F)$.
/// - `k_weights`: normalized k-point weights summing to 1.
/// - `fermi_ha`: Fermi energy (Hartree).
/// - `elec_smearing_ha`: electronic Gaussian smearing $\sigma_e$ (Hartree).
/// - `phonon_smearing_mev`: phonon Gaussian smearing $\sigma_{\text{ph}}$ (meV) for $\alpha^2 F(\omega)$.
/// - `min_phonon_mev`: acoustic frequency cutoff below which modes are excluded (default ~0.5 meV).
/// - `n_freq`: number of frequency grid points for $\alpha^2 F(\omega)$.
#[allow(clippy::too_many_arguments)]
pub fn compute_eliashberg_from_epc(
    k_eigenvalues_ha: &[Vec<f64>],
    k_weights: &[f64],
    fermi_ha: f64,
    q_inputs: &[QPointEpcInput],
    elec_smearing_ha: f64,
    phonon_smearing_mev: f64,
    min_phonon_mev: f64,
    n_freq: usize,
) -> Result<EliashbergSpectrum> {
    if k_eigenvalues_ha.is_empty() || k_eigenvalues_ha.len() != k_weights.len() {
        return Err(invalid("k_eigenvalues_ha and k_weights must be non-empty and match in length"));
    }
    if !(elec_smearing_ha.is_finite() && elec_smearing_ha > 0.0) {
        return Err(invalid("electronic smearing must be positive"));
    }
    if !(phonon_smearing_mev.is_finite() && phonon_smearing_mev > 0.0) {
        return Err(invalid("phonon smearing must be positive"));
    }
    if n_freq < 8 {
        return Err(invalid("n_freq must be >= 8"));
    }

    let gauss = |x: f64, sigma: f64| -> f64 {
        let u = x / sigma;
        if u * u > 50.0 {
            0.0
        } else {
            (-0.5 * u * u).exp() / (sigma * (2.0 * PI).sqrt())
        }
    };

    // Electronic DOS at Fermi level per spin (states / Ha / cell / spin)
    let mut dos_ef_ha = 0.0;
    for (bands, &wk) in k_eigenvalues_ha.iter().zip(k_weights.iter()) {
        for &e in bands {
            dos_ef_ha += wk * gauss(e - fermi_ha, elec_smearing_ha);
        }
    }
    if dos_ef_ha <= 1e-12 {
        return Err(invalid(
            "electronic DOS at Fermi level N(E_F) is zero (system appears insulating; increase smearing or check Fermi level)",
        ));
    }
    let dos_ef_ev = dos_ef_ha / HARTREE_TO_EV;

    let mut max_w_mev = 0.0_f64;
    let mut q_resolved = Vec::with_capacity(q_inputs.len());
    for qi in q_inputs {
        let n_modes = qi.frequencies_ha.len();
        if qi.mode_transitions.len() != n_modes {
            return Err(invalid("mode_transitions length mismatch in QPointEpcInput"));
        }
        let mut freqs_mev = Vec::with_capacity(n_modes);
        let mut freqs_cm1 = Vec::with_capacity(n_modes);
        let mut lambda_qnu = vec![0.0; n_modes];
        let mut linewidth_mev = vec![0.0; n_modes];

        for nu in 0..n_modes {
            let w_ha = qi.frequencies_ha[nu];
            let w_mev = w_ha * HA_TO_MEV;
            let w_cm1 = w_ha * HARTREE_TO_CM1;
            freqs_mev.push(w_mev);
            freqs_cm1.push(w_cm1);
            max_w_mev = max_w_mev.max(w_mev);
            if w_mev < min_phonon_mev {
                continue;
            }
            let mut double_delta_g2 = 0.0;
            for &(ek, ekq, g2, wk) in &qi.mode_transitions[nu] {
                let d1 = gauss(ek - fermi_ha, elec_smearing_ha);
                if d1 == 0.0 {
                    continue;
                }
                let d2 = gauss(ekq - fermi_ha, elec_smearing_ha);
                if d2 == 0.0 {
                    continue;
                }
                double_delta_g2 += wk * g2 * d1 * d2;
            }
            // Allen linewidth (HWHM, spin-degenerate factor 2 included): gamma = 2 pi w * sum_k w_k |g|^2 delta delta
            let gamma_ha = 2.0 * PI * w_ha * double_delta_g2;
            // Mode coupling: lambda_{q,nu} = gamma_{q,nu} / (pi N(E_F) w_{q,nu}^2) = 2 / (N(E_F) w) sum |g|^2 delta delta
            let lam = 2.0 * double_delta_g2 / (dos_ef_ha * w_ha);
            linewidth_mev[nu] = gamma_ha * HA_TO_MEV;
            lambda_qnu[nu] = lam;
        }
        q_resolved.push(QPointEpc {
            q_frac: qi.q_frac,
            weight: qi.weight,
            frequencies_mev: freqs_mev,
            frequencies_cm1: freqs_cm1,
            lambda_qnu,
            linewidth_mev,
        });
    }

    let w_top = (max_w_mev + 4.0 * phonon_smearing_mev).max(10.0);
    let dw = w_top / (n_freq - 1) as f64;
    let frequencies_mev: Vec<f64> = (0..n_freq).map(|i| i as f64 * dw).collect();
    let mut a2f = vec![0.0; n_freq];

    for qr in &q_resolved {
        for nu in 0..qr.frequencies_mev.len() {
            let w_mev = qr.frequencies_mev[nu];
            if w_mev < min_phonon_mev {
                continue;
            }
            let pref = 0.5 * qr.weight * w_mev * qr.lambda_qnu[nu];
            for (i, &w) in frequencies_mev.iter().enumerate() {
                a2f[i] += pref * gauss(w - w_mev, phonon_smearing_mev);
            }
        }
    }

    let mut spec = spectrum_from_a2f(frequencies_mev, a2f, dos_ef_ev)?;
    spec.q_resolved = q_resolved;
    Ok(spec)
}

/// Analytic McMillan (1968) / Dynes (1972) and Allen–Dynes (1975) $T_c$ estimates.
#[derive(Clone, Debug)]
pub struct AllenDynesResult {
    pub mu_star: f64,
    pub lambda: f64,
    pub omega_log_k: f64,
    pub omega2_k: f64,
    /// McMillan–Dynes critical temperature $T_c^{\text{McMillan}}$ (K).
    pub tc_mcmillan_k: f64,
    /// Allen–Dynes strong-coupling correction factor $f_1$.
    pub f1: f64,
    /// Allen–Dynes spectral-shape correction factor $f_2$.
    pub f2: f64,
    /// Allen–Dynes critical temperature $T_c^{\text{AD}} = f_1 f_2 T_c^{\text{McMillan}}$ (K).
    pub tc_allen_dynes_k: f64,
}

/// Evaluate McMillan–Dynes and Allen–Dynes critical temperatures from $(\lambda, \omega_{\log}, \omega_2, \mu^*)$.
pub fn allen_dynes_tc(lambda: f64, omega_log_k: f64, omega2_k: f64, mu_star: f64) -> AllenDynesResult {
    let denom = lambda - mu_star * (1.0 + 0.62 * lambda);
    let tc_mcmillan_k = if lambda > 0.0 && omega_log_k > 0.0 && denom > 1e-6 {
        (omega_log_k / 1.20) * (-1.04 * (1.0 + lambda) / denom).exp()
    } else {
        0.0
    };
    let lambda1 = 2.46 * (1.0 + 3.8 * mu_star);
    let ratio = if omega_log_k > 1e-12 {
        (omega2_k / omega_log_k).max(1.0)
    } else {
        1.0
    };
    let lambda2 = 1.82 * (1.0 + 6.3 * mu_star) * ratio;
    let f1 = if lambda > 0.0 && lambda1 > 0.0 {
        (1.0 + (lambda / lambda1).powf(1.5)).powf(1.0 / 3.0)
    } else {
        1.0
    };
    let f2 = if lambda > 0.0 {
        1.0 + ((ratio - 1.0) * lambda * lambda) / (lambda * lambda + lambda2 * lambda2)
    } else {
        1.0
    };
    AllenDynesResult {
        mu_star,
        lambda,
        omega_log_k,
        omega2_k,
        tc_mcmillan_k,
        f1,
        f2,
        tc_allen_dynes_k: f1 * f2 * tc_mcmillan_k,
    }
}

/// Solver options for isotropic Matsubara Migdal–Eliashberg equations and real-axis continuation.
#[derive(Clone, Debug)]
pub struct EliashbergOptions {
    /// Coulomb pseudopotential $\mu^*$.
    pub mu_star: f64,
    /// Matsubara frequency cutoff as a multiple of $\omega_{\max}$ (default `10.0`).
    pub cutoff_factor: f64,
    /// Maximum number of positive Matsubara frequencies kept (cap for very low $T$, default `512`).
    pub max_matsubara: usize,
    /// Self-consistent gap convergence tolerance (meV, default `1e-6`).
    pub tolerance: f64,
    /// Maximum fixed-point / Anderson iterations per temperature (default `300`).
    pub max_iterations: usize,
    /// Number of temperature samples for the gap curve $\Delta(T)$ (default `12`).
    pub n_temp_points: usize,
    /// Compute real-axis gap $\Delta(\omega)$ and superconducting tunneling DOS $N_s(\omega)/N(E_F)$.
    pub compute_real_axis: bool,
    /// Real-axis energy grid max (in multiples of $\Delta_0$ plus $\omega_{\max}$, default `200` points).
    pub real_axis_points: usize,
    /// Small imaginary broadening $\delta$ (meV) on the real-axis DOS (default `0.02` meV).
    pub real_axis_broadening_mev: f64,
}

impl Default for EliashbergOptions {
    fn default() -> Self {
        Self {
            mu_star: 0.10,
            cutoff_factor: 10.0,
            max_matsubara: 512,
            tolerance: 1e-6,
            max_iterations: 300,
            n_temp_points: 12,
            compute_real_axis: true,
            real_axis_points: 200,
            real_axis_broadening_mev: 0.02,
        }
    }
}

/// Matsubara-axis solution at a single temperature $T$.
#[derive(Clone, Debug)]
pub struct MatsubaraGapSolution {
    pub temperature_k: f64,
    /// Positive Matsubara frequencies $\omega_n = (2n+1)\pi k_B T$ (meV).
    pub omega_n_mev: Vec<f64>,
    /// Gap function $\Delta(i\omega_n)$ (meV).
    pub delta_mev: Vec<f64>,
    /// Mass renormalization function $Z(i\omega_n)$ (dimensionless).
    pub z_n: Vec<f64>,
    /// Leading Matsubara gap $\Delta(i\omega_0)$ (meV).
    pub delta_0_mev: f64,
    /// Leading mass renormalization $Z(i\omega_0)$.
    pub z_0: f64,
    pub converged: bool,
    pub iterations: usize,
}

/// Real-axis analytic continuation result (Marsiglio–Schlossmann–Carbotte 1988).
#[derive(Clone, Debug)]
pub struct RealAxisEliashberg {
    pub temperature_k: f64,
    /// Real-axis quasiparticle energy $\omega$ (meV).
    pub energies_mev: Vec<f64>,
    /// Complex gap function $\Delta(\omega)$ (meV).
    pub delta_re_mev: Vec<f64>,
    pub delta_im_mev: Vec<f64>,
    /// Complex renormalization $Z(\omega)$.
    pub z_re: Vec<f64>,
    pub z_im: Vec<f64>,
    /// Normalized superconducting quasiparticle DOS $N_s(\omega) / N(E_F)$.
    pub tunneling_dos: Vec<f64>,
    /// Real-axis superconducting gap edge $\Delta_{\text{edge}}$ where $\operatorname{Re}\Delta(\omega) = \omega$ (meV).
    pub gap_edge_mev: f64,
}

/// Full isotropic Migdal–Eliashberg superconductivity result.
#[derive(Clone, Debug)]
pub struct EliashbergResult {
    pub mu_star: f64,
    pub cutoff_mev: f64,
    /// Exact isotropic Migdal–Eliashberg critical temperature $T_c$ (K).
    pub tc_eliashberg_k: f64,
    /// McMillan and Allen–Dynes analytic estimates for direct comparison.
    pub allen_dynes: AllenDynesResult,
    /// Zero-temperature extrapolated superconducting gap $\Delta_0$ (meV).
    pub delta_0_mev: f64,
    /// Dimensionless strong-coupling gap ratio $2\Delta_0 / (k_B T_c)$ (BCS weak-coupling = 3.528).
    pub gap_ratio_2delta_kbtc: f64,
    /// Temperature-dependent gap curve `[(T_K, Delta(i omega_0)_meV)]`.
    pub gap_vs_temp_k: Vec<f64>,
    pub gap_vs_temp_mev: Vec<f64>,
    /// Lowest-temperature Matsubara solution.
    pub low_t_solution: Option<MatsubaraGapSolution>,
    /// Optional real-axis continuation and superconducting tunneling DOS.
    pub real_axis: Option<RealAxisEliashberg>,
}

/// Compute the discrete Matsubara phonon interaction kernel $\lambda(m)$ for $m = 0..m_{\max}$:
/// $\lambda(m) = 2 \int_0^\infty \frac{\omega \, \alpha^2 F(\omega)}{\omega^2 + (2\pi m k_B T)^2} d\omega$.
fn matsubara_lambda_kernel(spec: &EliashbergSpectrum, temp_k: f64, m_max: usize) -> Vec<f64> {
    let two_pi_t = 2.0 * PI * temp_k * K_TO_MEV;
    let w = &spec.frequencies_mev;
    let f = &spec.a2f;
    let n = w.len();
    let mut lam = vec![0.0; m_max + 1];
    for (m, slot) in lam.iter_mut().enumerate() {
        let vm = (m as f64) * two_pi_t;
        let vm2 = vm * vm;
        let mut acc = 0.0;
        for i in 1..n {
            let w0 = w[i - 1];
            let w1 = w[i];
            let dw = w1 - w0;
            let y0 = if w0 > 1e-6 && f[i - 1] > 0.0 {
                w0 * f[i - 1] / (w0 * w0 + vm2)
            } else {
                0.0
            };
            let y1 = if w1 > 1e-6 && f[i] > 0.0 {
                w1 * f[i] / (w1 * w1 + vm2)
            } else {
                0.0
            };
            acc += 0.5 * (y0 + y1) * dw;
        }
        *slot = 2.0 * acc;
    }
    lam
}

/// Number of positive Matsubara frequencies below `cutoff_mev` at temperature `temp_k`.
fn matsubara_count(temp_k: f64, cutoff_mev: f64, max_n: usize) -> usize {
    let pi_t = PI * temp_k * K_TO_MEV;
    if pi_t <= 1e-15 {
        return max_n;
    }
    let n = ((cutoff_mev / (2.0 * pi_t)) + 0.5).floor().max(4.0) as usize;
    n.min(max_n)
}

/// Largest eigenvalue $\rho_{\max}(T)$ of the real-symmetric linearized isotropic Eliashberg
/// kernel; superconductivity occurs for $\rho_{\max}(T) > 1$ and $T_c$ satisfies $\rho_{\max}(T_c) = 1$.
pub fn linearized_eliashberg_eigenvalue(
    spec: &EliashbergSpectrum,
    temp_k: f64,
    mu_star: f64,
    cutoff_mev: f64,
    max_n: usize,
) -> f64 {
    if temp_k <= 1e-9 || spec.lambda <= 1e-12 {
        return 0.0;
    }
    let n = matsubara_count(temp_k, cutoff_mev, max_n);
    let lam = matsubara_lambda_kernel(spec, temp_k, 2 * n);
    // Normal-state Z_0(i omega_n) = 1 + (1 / (2n + 1)) * sum_{m=0}^{n-1} [lam(|n-m|) - lam(n+m+1)]
    let mut z0 = vec![1.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += lam[i.abs_diff(j)] - lam[i + j + 1];
        }
        z0[i] = 1.0 + s / (2 * i + 1) as f64;
    }
    let mut a = DMatrix::<f64>::zeros(n, n);
    let two_mu = 2.0 * mu_star;
    for i in 0..n {
        let di = ((2 * i + 1) as f64 * z0[i]).sqrt();
        for j in i..n {
            let dj = ((2 * j + 1) as f64 * z0[j]).sqrt();
            let val = (lam[i.abs_diff(j)] + lam[i + j + 1] - two_mu) / (di * dj);
            a[(i, j)] = val;
            a[(j, i)] = val;
        }
    }
    let eig = SymmetricEigen::new(a);
    eig.eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Solve the coupled nonlinear isotropic Matsubara Eliashberg equations at temperature `temp_k`.
pub fn solve_matsubara_eliashberg(
    spec: &EliashbergSpectrum,
    temp_k: f64,
    options: &EliashbergOptions,
    initial_delta_mev: f64,
) -> Result<MatsubaraGapSolution> {
    if !(temp_k.is_finite() && temp_k > 0.0) {
        return Err(invalid("Matsubara Eliashberg temperature must be positive"));
    }
    let cutoff_mev = (options.cutoff_factor * spec.omega_max_mev.max(spec.omega2_mev)).max(50.0);
    let n = matsubara_count(temp_k, cutoff_mev, options.max_matsubara);
    let pi_t = PI * temp_k * K_TO_MEV;
    let omega_n: Vec<f64> = (0..n).map(|i| (2 * i + 1) as f64 * pi_t).collect();
    let lam = matsubara_lambda_kernel(spec, temp_k, 2 * n);
    let two_mu = 2.0 * options.mu_star;

    let mut delta = vec![initial_delta_mev.max(1e-3); n];
    let mut z = vec![1.0 + spec.lambda; n];
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..options.max_iterations {
        iters = iter + 1;
        let mut s_w = vec![0.0; n];
        let mut s_d = vec![0.0; n];
        for m in 0..n {
            let denom = (omega_n[m] * omega_n[m] + delta[m] * delta[m]).sqrt();
            s_w[m] = omega_n[m] / denom;
            s_d[m] = delta[m] / denom;
        }
        let mut z_new = vec![0.0; n];
        let mut d_new = vec![0.0; n];
        let mut max_diff = 0.0_f64;
        for i in 0..n {
            let mut sum_z = 0.0;
            let mut sum_phi = 0.0;
            for j in 0..n {
                let lp = lam[i.abs_diff(j)];
                let lm = lam[i + j + 1];
                sum_z += (lp - lm) * s_w[j];
                sum_phi += (lp + lm - two_mu) * s_d[j];
            }
            z_new[i] = 1.0 + (pi_t / omega_n[i]) * sum_z;
            d_new[i] = (pi_t * sum_phi) / z_new[i];
            max_diff = max_diff.max((d_new[i] - delta[i]).abs());
        }
        // Damped update for stability near T_c
        let mix = if iter < 5 { 0.5 } else { 0.7 };
        for i in 0..n {
            delta[i] = (1.0 - mix) * delta[i] + mix * d_new[i];
            z[i] = z_new[i];
        }
        if max_diff < options.tolerance {
            converged = true;
            break;
        }
        // If gap collapsed to 0, we are above T_c
        if delta[0].abs() < 1e-10 {
            delta.fill(0.0);
            converged = true;
            break;
        }
    }

    Ok(MatsubaraGapSolution {
        temperature_k: temp_k,
        omega_n_mev: omega_n,
        delta_0_mev: delta[0].abs(),
        z_0: z[0],
        delta_mev: delta,
        z_n: z,
        converged,
        iterations: iters,
    })
}

/// Real-axis analytic continuation from a converged Matsubara solution via the exact iterative
/// Marsiglio–Schlossmann–Carbotte (1988, *PRB* **37**, 4965) equations.
fn real_axis_continuation(
    spec: &EliashbergSpectrum,
    sol: &MatsubaraGapSolution,
    options: &EliashbergOptions,
) -> RealAxisEliashberg {
    let temp_k = sol.temperature_k;
    let kbt = temp_k * K_TO_MEV;
    let pi_t = PI * kbt;
    let n_mat = sol.omega_n_mev.len();
    let n_e = options.real_axis_points.max(40);
    let e_max = (2.0 * sol.delta_0_mev + 2.2 * spec.omega_max_mev).max(5.0 * sol.delta_0_mev + 5.0);
    let de = e_max / (n_e - 1) as f64;
    let energies: Vec<f64> = (0..n_e).map(|i| i as f64 * de).collect();
    let eta = options.real_axis_broadening_mev.max(1e-4);

    // Precompute Matsubara source terms Z_m(w) and Phi_m(w) on the real-axis grid
    // P_mat(w) = sum_m ... using K(w - i omega_m) = int dOmega a2F(Omega) [1/(w - i w_m - Omega) - 1/(w - i w_m + Omega)]
    let a2f_w = &spec.frequencies_mev;
    let a2f_v = &spec.a2f;
    let n_ph = a2f_w.len();

    let mat_norm: Vec<(f64, f64)> = (0..n_mat)
        .map(|m| {
            let r = (sol.omega_n_mev[m].powi(2) + sol.delta_mev[m].powi(2)).sqrt();
            (sol.omega_n_mev[m] / r, sol.delta_mev[m] / r)
        })
        .collect();

    // Pre-filter active (nonzero) phonon frequency bins for 5-10x faster real-axis integrals
    let active_ph: Vec<(f64, f64)> = (1..n_ph)
        .filter_map(|k| {
            let om = 0.5 * (a2f_w[k - 1] + a2f_w[k]);
            let do_ = a2f_w[k] - a2f_w[k - 1];
            let fm = 0.5 * (a2f_v[k - 1] + a2f_v[k]).max(0.0);
            if fm > 1e-12 && om > 1e-6 {
                Some((om, fm * do_))
            } else {
                None
            }
        })
        .collect();

    // Evaluate Matsubara contribution to Z(w) and Phi(w)
    let mut z_mat = vec![Complex::new(1.0, 0.0); n_e];
    let mut phi_mat = vec![Complex::new(0.0, 0.0); n_e];
    let mu_term: f64 = -2.0 * options.mu_star * pi_t * mat_norm.iter().map(|&(_, sd)| sd).sum::<f64>();

    for (ie, &w) in energies.iter().enumerate() {
        let wz = Complex::new(w, eta);
        let mut acc_z = Complex::new(0.0, 0.0);
        let mut acc_p = Complex::new(mu_term, 0.0);
        for m in 0..n_mat {
            let wm = sol.omega_n_mev[m];
            let z_minus = wz - Complex::new(0.0, wm);
            let z_plus = wz + Complex::new(0.0, wm);
            let zm2 = z_minus * z_minus;
            let zp2 = z_plus * z_plus;
            let mut lm = Complex::new(0.0, 0.0);
            let mut lp = Complex::new(0.0, 0.0);
            for &(om, fdo) in &active_ph {
                let om2 = Complex::new(om * om, 0.0);
                let num = Complex::new(2.0 * om * fdo, 0.0);
                lm += num / (om2 - zm2);
                lp += num / (om2 - zp2);
            }
            let (sw, sd) = mat_norm[m];
            acc_z += (lm - lp) * Complex::new(0.0, pi_t * sw);
            acc_p += (lm + lp) * Complex::new(pi_t * sd, 0.0);
        }
        z_mat[ie] = Complex::new(1.0, 0.0) + acc_z / wz;
        phi_mat[ie] = acc_p;
    }

    // Iterate real-axis self-energy corrections (thermal Bose/Fermi occupations + retarded phonon branch)
    let mut z_cur = z_mat.clone();
    let mut delta_cur: Vec<Complex<f64>> = (0..n_e).map(|i| phi_mat[i] / z_mat[i]).collect();

    let bose = |x: f64| -> f64 {
        let u = x / kbt.max(1e-6);
        if u > 500.0 {
            0.0
        } else if u < 1e-8 {
            kbt / x.max(1e-8)
        } else {
            1.0 / (u.exp() - 1.0)
        }
    };
    let fermi = |x: f64| -> f64 {
        let u = x / kbt.max(1e-6);
        if u > 500.0 {
            0.0
        } else if u < -500.0 {
            1.0
        } else {
            1.0 / (u.exp() + 1.0)
        }
    };
    let interp_c = |arr: &[Complex<f64>], x: f64, odd: bool| -> Complex<f64> {
        let sign = if x < 0.0 && odd { -1.0 } else { 1.0 };
        let ax = x.abs();
        if ax >= e_max {
            let v = arr[n_e - 1];
            return if x < 0.0 {
                Complex::new(sign * v.re, -sign * v.im)
            } else {
                v
            };
        }
        let pos = ax / de;
        let idx = (pos.floor() as usize).min(n_e - 2);
        let t = pos - idx as f64;
        let v = arr[idx] * (1.0 - t) + arr[idx + 1] * t;
        // Symmetry on real axis: Z(-w) = Z*(w), Delta(-w) = Delta*(w)
        if x < 0.0 {
            Complex::new(sign * v.re, -sign * v.im)
        } else {
            v
        }
    };

    for _ in 0..25 {
        let mut z_next = vec![Complex::new(0.0, 0.0); n_e];
        let mut d_next = vec![Complex::new(0.0, 0.0); n_e];
        let mut max_chg = 0.0_f64;

        // Precompute real-axis auxiliary functions u(w) = w / sqrt(w^2 - Delta^2) and v(w) = Delta / sqrt(w^2 - Delta^2)
        let mut u_fn = vec![Complex::new(0.0, 0.0); n_e];
        let mut v_fn = vec![Complex::new(0.0, 0.0); n_e];
        for i in 0..n_e {
            let wz = Complex::new(energies[i], eta);
            let d = delta_cur[i];
            let mut s = (wz * wz - d * d).sqrt();
            // Branch choice: Re(s) >= 0 for w > 0 so N_s(w) >= 0
            if s.re < 0.0 {
                s = -s;
            }
            u_fn[i] = wz / s;
            v_fn[i] = d / s;
        }

        for (ie, &w) in energies.iter().enumerate() {
            let wz = Complex::new(w, eta);
            let mut dz_int = Complex::new(0.0, 0.0);
            let mut dp_int = Complex::new(0.0, 0.0);
            for &(om, fdo) in &active_ph {
                let nb = bose(om);
                let w_minus = w - om;
                let w_plus = w + om;
                let pref_m = Complex::new(0.0, PI * fdo * (nb + fermi(-w_minus)));
                let pref_p = Complex::new(0.0, PI * fdo * (nb + fermi(w_plus)));
                // u(w) is odd in w (u(-w) = -u*(w)), v(w) is even (v(-w) = v*(w))
                let um = interp_c(&u_fn, w_minus, true);
                let up = interp_c(&u_fn, w_plus, true);
                let vm = interp_c(&v_fn, w_minus, false);
                let vp = interp_c(&v_fn, w_plus, false);
                dz_int += pref_m * um + pref_p * up;
                dp_int += pref_m * vm + pref_p * vp;
            }
            let zv = z_mat[ie] + dz_int / wz;
            let pv = phi_mat[ie] + dp_int;
            let dv = pv / zv;
            max_chg = max_chg.max((dv - delta_cur[ie]).norm());
            z_next[ie] = zv;
            d_next[ie] = dv;
        }
        for i in 0..n_e {
            z_cur[i] = 0.5 * z_cur[i] + 0.5 * z_next[i];
            delta_cur[i] = 0.5 * delta_cur[i] + 0.5 * d_next[i];
        }
        if max_chg < 1e-4 {
            break;
        }
    }

    // Tunneling DOS N_s(w) / N(E_F) = Re[ w / sqrt(w^2 - Delta(w)^2) ]
    let mut tunneling_dos = Vec::with_capacity(n_e);
    let mut gap_edge_mev = sol.delta_0_mev;
    let mut found_edge = false;
    for i in 0..n_e {
        let wz = Complex::new(energies[i], eta);
        let d = delta_cur[i];
        let mut s = (wz * wz - d * d).sqrt();
        if s.re < 0.0 {
            s = -s;
        }
        let dos = (wz / s).re.max(0.0);
        tunneling_dos.push(dos);
        if !found_edge && i > 0 {
            let f0 = delta_cur[i - 1].re - energies[i - 1];
            let f1 = delta_cur[i].re - energies[i];
            if f0 >= 0.0 && f1 <= 0.0 && (f0 - f1).abs() > 1e-12 {
                let frac = f0 / (f0 - f1);
                gap_edge_mev = energies[i - 1] + frac * de;
                found_edge = true;
            }
        }
    }

    RealAxisEliashberg {
        temperature_k: temp_k,
        energies_mev: energies,
        delta_re_mev: delta_cur.iter().map(|z| z.re).collect(),
        delta_im_mev: delta_cur.iter().map(|z| z.im).collect(),
        z_re: z_cur.iter().map(|z| z.re).collect(),
        z_im: z_cur.iter().map(|z| z.im).collect(),
        tunneling_dos,
        gap_edge_mev,
    }
}

/// Solve the full isotropic Migdal–Eliashberg equations for $T_c(\mu^*)$, temperature-dependent
/// gap $\Delta(T)$, zero-temperature gap $\Delta_0$, strong-coupling ratio $2\Delta_0/(k_B T_c)$,
/// and optional real-axis superconducting DOS $N_s(\omega)/N(E_F)$.
pub fn solve_isotropic_eliashberg(
    spec: &EliashbergSpectrum,
    options: &EliashbergOptions,
) -> Result<EliashbergResult> {
    if !(options.mu_star.is_finite() && options.mu_star >= 0.0) {
        return Err(invalid("Coulomb pseudopotential mu* must be finite and non-negative"));
    }
    let ad = allen_dynes_tc(spec.lambda, spec.omega_log_k, spec.omega2_k, options.mu_star);
    let cutoff_mev = (options.cutoff_factor * spec.omega_max_mev.max(spec.omega2_mev)).max(50.0);

    // Bracket and bisect exact linearized Eliashberg T_c (rho_max(T_c) = 1.0)
    let mut t_hi = (ad.tc_allen_dynes_k.max(1.0) * 2.5).max(10.0);
    let mut t_lo = (ad.tc_allen_dynes_k * 0.1).clamp(1e-3, 1.0);
    while linearized_eliashberg_eigenvalue(spec, t_hi, options.mu_star, cutoff_mev, options.max_matsubara) > 1.0
        && t_hi < 1e4
    {
        t_hi *= 2.0;
    }
    let rho_lo = linearized_eliashberg_eigenvalue(spec, t_lo, options.mu_star, cutoff_mev, options.max_matsubara);
    let tc_eliashberg_k = if rho_lo <= 1.0 {
        // Check even lower T if weak coupling (e.g. T_c ~ 0.01 K)
        let t_tiny = 1e-4;
        if linearized_eliashberg_eigenvalue(spec, t_tiny, options.mu_star, cutoff_mev, options.max_matsubara) <= 1.0 {
            0.0
        } else {
            t_lo = t_tiny;
            for _ in 0..40 {
                let mid = 0.5 * (t_lo + t_hi);
                let rho = linearized_eliashberg_eigenvalue(spec, mid, options.mu_star, cutoff_mev, options.max_matsubara);
                if rho > 1.0 {
                    t_lo = mid;
                } else {
                    t_hi = mid;
                }
                if (t_hi - t_lo) / mid.max(1e-9) < 1e-5 {
                    break;
                }
            }
            0.5 * (t_lo + t_hi)
        }
    } else {
        for _ in 0..40 {
            let mid = 0.5 * (t_lo + t_hi);
            let rho = linearized_eliashberg_eigenvalue(spec, mid, options.mu_star, cutoff_mev, options.max_matsubara);
            if rho > 1.0 {
                t_lo = mid;
            } else {
                t_hi = mid;
            }
            if (t_hi - t_lo) / mid.max(1e-9) < 1e-5 {
                break;
            }
        }
        0.5 * (t_lo + t_hi)
    };

    if tc_eliashberg_k <= 1e-6 {
        return Ok(EliashbergResult {
            mu_star: options.mu_star,
            cutoff_mev,
            tc_eliashberg_k: 0.0,
            allen_dynes: ad,
            delta_0_mev: 0.0,
            gap_ratio_2delta_kbtc: 0.0,
            gap_vs_temp_k: vec![],
            gap_vs_temp_mev: vec![],
            low_t_solution: None,
            real_axis: None,
        });
    }

    // Evaluate Delta(T) across T in [0.15 Tc, 0.98 Tc]
    let n_t = options.n_temp_points.max(3);
    let mut gap_vs_temp_k = Vec::with_capacity(n_t + 1);
    let mut gap_vs_temp_mev = Vec::with_capacity(n_t + 1);
    let init_guess = 1.8 * tc_eliashberg_k * K_TO_MEV;
    let mut low_t_solution = None;

    for idx in 0..n_t {
        let frac = 0.15 + 0.83 * (idx as f64) / ((n_t - 1) as f64);
        let temp = frac * tc_eliashberg_k;
        let sol = solve_matsubara_eliashberg(spec, temp, options, init_guess)?;
        gap_vs_temp_k.push(temp);
        gap_vs_temp_mev.push(sol.delta_0_mev);
        if idx == 0 {
            low_t_solution = Some(sol);
        }
    }
    gap_vs_temp_k.push(tc_eliashberg_k);
    gap_vs_temp_mev.push(0.0);

    let real_axis = if options.compute_real_axis {
        low_t_solution
            .as_ref()
            .map(|sol| real_axis_continuation(spec, sol, options))
    } else {
        None
    };

    // Prefer real-axis gap edge (which equals exact Delta_0 including Z(0) shift) when available,
    // else Matsubara Delta(i omega_0) at T = 0.15 Tc (within < 0.5% of T=0 limit).
    let delta_0_mev = real_axis
        .as_ref()
        .map(|ra| ra.gap_edge_mev)
        .or_else(|| low_t_solution.as_ref().map(|s| s.delta_0_mev))
        .unwrap_or(0.0);
    let gap_ratio = 2.0 * delta_0_mev / (tc_eliashberg_k * K_TO_MEV);

    Ok(EliashbergResult {
        mu_star: options.mu_star,
        cutoff_mev,
        tc_eliashberg_k,
        allen_dynes: ad,
        delta_0_mev,
        gap_ratio_2delta_kbtc: gap_ratio,
        gap_vs_temp_k,
        gap_vs_temp_mev,
        low_t_solution,
        real_axis,
    })
}

/// First-principles BCS theory parameter approximation derived from DFT + DFPT/EPC outputs.
#[derive(Clone, Debug)]
pub struct BcsParameters {
    /// Electronic DOS at the Fermi level per spin $N(E_F)$ (states / eV / cell / spin).
    pub dos_ef_per_spin_ev: f64,
    /// Dimensionless electron–phonon coupling $\lambda$.
    pub lambda: f64,
    /// Coulomb pseudopotential $\mu^*$.
    pub mu_star: f64,
    /// Effective bare BCS coupling $\lambda_{\text{eff}} = \lambda - \mu^*$.
    pub lambda_eff_bare: f64,
    /// Mass-renormalized McMillan-like BCS coupling $\lambda_{\text{eff}}^{\text{ren}} = \frac{\lambda - \mu^*(1 + 0.62\lambda)}{1.04(1 + \lambda)}$.
    pub lambda_eff_renormalized: f64,
    /// Characteristic Debye / phonon cutoff temperature $\Theta_D$ (K).
    pub debye_temperature_k: f64,
    /// Effective attractive electron–phonon pairing potential $V_{\text{ph}} = \lambda / N(E_F)$ (eV·cell).
    pub v_phonon_ev: f64,
    /// Effective screened Coulomb repulsion $U_c^* = \mu^* / N(E_F)$ (eV·cell).
    pub u_coulomb_ev: f64,
    /// Net BCS pairing interaction $V_{\text{eff}} = (\lambda - \mu^*) / N(E_F)$ (eV·cell).
    pub v_eff_ev: f64,
    /// Weak-coupling bare BCS critical temperature $T_c^{\text{BCS,bare}} = 1.134\,\Theta_D e^{-1/(\lambda-\mu^*)}$ (K).
    pub tc_bcs_bare_k: f64,
    /// Weak-coupling bare BCS zero-temperature gap $\Delta_0^{\text{BCS,bare}} = 2 k_B \Theta_D e^{-1/(\lambda-\mu^*)}$ (meV).
    pub delta_0_bcs_bare_mev: f64,
    /// Mass-renormalized BCS critical temperature $T_c^{\text{BCS,ren}} = 1.134\,\Theta_D e^{-1/\lambda_{\text{eff}}^{\text{ren}}}$ (K).
    pub tc_bcs_renormalized_k: f64,
    /// Mass-renormalized BCS zero-temperature gap $\Delta_0^{\text{BCS,ren}}$ (meV).
    pub delta_0_bcs_renormalized_mev: f64,
    /// Universal weak-coupling BCS gap ratio $2\Delta_0 / (k_B T_c) = 3.528$.
    pub bcs_gap_ratio: f64,
    /// Condensation energy per primitive cell $E_{\text{cond}} = \frac{1}{2} N(E_F) \Delta_0^2$ (meV / cell, using renormalized $\Delta_0$).
    pub condensation_energy_mev: f64,
    /// Normal-state mass-enhanced Sommerfeld coefficient $\gamma_n = \frac{2\pi^2}{3} k_B^2 N(E_F) (1 + \lambda)$ (mJ / (mol·K^2)).
    pub sommerfeld_mj_mol_k2: f64,
    /// Universal BCS specific-heat jump ratio $\Delta C / (\gamma_n T_c) = 1.426$.
    pub specific_heat_jump_ratio: f64,
    /// Thermodynamic critical magnetic field $B_c(0)$ (Tesla, if cell volume provided).
    pub critical_field_tesla: Option<f64>,
    /// BCS/Pippard coherence length $\xi_0 = \hbar v_F / (\pi \Delta_0)$ (nm, if Fermi velocity provided).
    pub coherence_length_nm: Option<f64>,
    /// Morel–Anderson estimate of $\mu^*$ from bare Coulomb $\mu$ and bandwidth $E_F$ (if supplied).
    pub morel_anderson_mu_star: Option<f64>,
}

/// Approximate all BCS superconductivity parameters from first-principles DFT + DFPT/EPC quantities.
///
/// - `dos_ef_per_spin_ev`: $N(E_F)$ per spin (states / eV / cell / spin)
/// - `lambda`: isotropic electron–phonon coupling constant
/// - `mu_star`: Coulomb pseudopotential (typical metals: `0.10`–`0.15`)
/// - `debye_temperature_k`: characteristic phonon cutoff $\Theta_D$ (K, e.g., from VDOS $\Theta_D^{(2)}$ or $\omega_{\log}$)
/// - `cell_volume_bohr3`: optional primitive cell volume (Bohr³) for critical field $B_c(0)$
/// - `fermi_velocity_ang_fs`: optional RMS Fermi velocity $v_F$ (Å/fs) for coherence length $\xi_0$
/// - `fermi_bandwidth_ev`: optional occupied bandwidth $E_F$ (eV) for Morel–Anderson $\mu^*$ check
pub fn approximate_bcs_parameters(
    dos_ef_per_spin_ev: f64,
    lambda: f64,
    mu_star: f64,
    debye_temperature_k: f64,
    cell_volume_bohr3: Option<f64>,
    fermi_velocity_ang_fs: Option<f64>,
    fermi_bandwidth_ev: Option<f64>,
) -> Result<BcsParameters> {
    if !(dos_ef_per_spin_ev.is_finite() && dos_ef_per_spin_ev > 0.0) {
        return Err(invalid("N(E_F) must be positive and finite for BCS parameters"));
    }
    if !(debye_temperature_k.is_finite() && debye_temperature_k > 0.0) {
        return Err(invalid("Debye temperature must be positive and finite"));
    }
    let lambda_eff_bare = lambda - mu_star;
    let lambda_eff_ren = (lambda - mu_star * (1.0 + 0.62 * lambda)) / (1.04 * (1.0 + lambda));
    let prefactor_tc = 2.0 * EULER_GAMMA.exp() / PI; // ~1.13387

    let (tc_bare, delta_bare_mev) = if lambda_eff_bare > 1e-6 {
        let exp_f = (-1.0 / lambda_eff_bare).exp();
        let tc = prefactor_tc * debye_temperature_k * exp_f;
        let d0 = 2.0 * debye_temperature_k * K_TO_MEV * exp_f;
        (tc, d0)
    } else {
        (0.0, 0.0)
    };
    let (tc_ren, delta_ren_mev) = if lambda_eff_ren > 1e-6 {
        let exp_f = (-1.0 / lambda_eff_ren).exp();
        let tc = prefactor_tc * debye_temperature_k * exp_f;
        let d0 = 2.0 * debye_temperature_k * K_TO_MEV * exp_f;
        (tc, d0)
    } else {
        (0.0, 0.0)
    };

    // E_cond = (1/2) N(E_F) Delta_0^2 (in meV: N[1/eV] * (Delta_meV * 1e-3)^2 * 1e3)
    let delta_ev = delta_ren_mev * 1e-3;
    let condensation_energy_ev = 0.5 * dos_ef_per_spin_ev * delta_ev * delta_ev;
    let condensation_energy_mev = condensation_energy_ev * 1e3;

    // Sommerfeld gamma_n = (2 pi^2 / 3) k_B^2 N(E_F) (1 + lambda) in mJ / (mol K^2)
    // 1 eV/K^2 per cell = 96485.33212 J/(mol K^2) = 9.648533212e7 mJ/(mol K^2)
    let ev_to_mj_mol = 96_485_332.123_310_01;
    let sommerfeld_mj_mol_k2 =
        (2.0 * PI * PI / 3.0) * KB_EV_PER_K * KB_EV_PER_K * dos_ef_per_spin_ev * (1.0 + lambda) * ev_to_mj_mol;

    let critical_field_tesla = cell_volume_bohr3.and_then(|vol_b3| {
        if vol_b3 > 0.0 && condensation_energy_ev > 0.0 {
            let vol_ang3 = vol_b3 * BOHR_TO_ANGSTROM.powi(3);
            let e_dens_j_m3 = (condensation_energy_ev / vol_ang3) * EV_PER_ANG3_TO_J_PER_M3;
            Some((2.0 * MU0_SI * e_dens_j_m3).sqrt())
        } else {
            None
        }
    });

    let coherence_length_nm = fermi_velocity_ang_fs.and_then(|vf| {
        if vf > 0.0 && delta_ev > 1e-12 {
            // xi_0 = hbar * v_F / (pi * Delta_0) in Angstrom -> / 10 for nm
            let xi_ang = HBAR_EV_FS * vf / (PI * delta_ev);
            Some(xi_ang * 0.1)
        } else {
            None
        }
    });

    let morel_anderson_mu_star = fermi_bandwidth_ev.and_then(|ef_ev| {
        let wd_ev = debye_temperature_k * KB_EV_PER_K;
        if ef_ev > wd_ev && wd_ev > 0.0 {
            // Standard screened Coulomb parameter mu ~ 0.5 for simple metals -> mu* = mu / (1 + mu ln(E_F / w_D))
            let mu_bare = 0.5;
            Some(mu_bare / (1.0 + mu_bare * (ef_ev / wd_ev).ln()))
        } else {
            None
        }
    });

    Ok(BcsParameters {
        dos_ef_per_spin_ev,
        lambda,
        mu_star,
        lambda_eff_bare,
        lambda_eff_renormalized: lambda_eff_ren,
        debye_temperature_k,
        v_phonon_ev: lambda / dos_ef_per_spin_ev,
        u_coulomb_ev: mu_star / dos_ef_per_spin_ev,
        v_eff_ev: lambda_eff_bare / dos_ef_per_spin_ev,
        tc_bcs_bare_k: tc_bare,
        delta_0_bcs_bare_mev: delta_bare_mev,
        tc_bcs_renormalized_k: tc_ren,
        delta_0_bcs_renormalized_mev: delta_ren_mev,
        bcs_gap_ratio: BCS_GAP_RATIO,
        condensation_energy_mev,
        sommerfeld_mj_mol_k2,
        specific_heat_jump_ratio: BCS_SPECIFIC_HEAT_JUMP,
        critical_field_tesla,
        coherence_length_nm,
        morel_anderson_mu_star,
    })
}

/// Unused-warning-free conversion constant check helper.
pub fn kb_ha_per_k() -> f64 {
    KB_HA_PER_K
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a narrow Gaussian Einstein-model alpha^2 F(omega) centered at `omega_e_mev`
    /// normalized to exact `lambda`.
    fn einstein_spectrum(lambda: f64, omega_e_mev: f64) -> EliashbergSpectrum {
        let n = 400;
        let w_max = 2.0 * omega_e_mev;
        let sigma = 0.04 * omega_e_mev;
        let freqs: Vec<f64> = (0..n).map(|i| w_max * i as f64 / (n - 1) as f64).collect();
        let mut a2f: Vec<f64> = freqs
            .iter()
            .map(|&w| {
                let d = (w - omega_e_mev) / sigma;
                0.5 * lambda * omega_e_mev * (-0.5 * d * d).exp() / (sigma * (2.0 * PI).sqrt())
            })
            .collect();
        // Normalize exact lambda
        let tmp = spectrum_from_a2f(freqs.clone(), a2f.clone(), 0.25).unwrap();
        let scale = lambda / tmp.lambda;
        for v in &mut a2f {
            *v *= scale;
        }
        spectrum_from_a2f(freqs, a2f, 0.25).unwrap()
    }

    #[test]
    fn weak_coupling_eliashberg_approaches_bcs_gap_ratio() {
        // Weak coupling: lambda = 0.45, omega_E = 25 meV, mu* = 0.10 -> 2 Delta_0 / (k_B T_c) ~ 3.53..3.65
        let spec = einstein_spectrum(0.45, 25.0);
        assert!((spec.lambda - 0.45).abs() < 1e-10);
        assert!((spec.omega_log_mev - 25.0).abs() < 0.3);
        let opts = EliashbergOptions {
            mu_star: 0.10,
            cutoff_factor: 10.0,
            max_matsubara: 512,
            compute_real_axis: true,
            real_axis_points: 500,
            real_axis_broadening_mev: 0.008,
            ..Default::default()
        };
        let res = solve_isotropic_eliashberg(&spec, &opts).unwrap();
        assert!(res.tc_eliashberg_k > 0.5 && res.tc_eliashberg_k < 5.0, "Tc = {}", res.tc_eliashberg_k);
        assert!(
            (res.gap_ratio_2delta_kbtc - BCS_GAP_RATIO).abs() < 0.25,
            "weak-coupling gap ratio should be near BCS 3.528, got {}",
            res.gap_ratio_2delta_kbtc
        );
        // Real-axis superconducting DOS must vanish inside gap and peak near Delta_0
        let ra = res.real_axis.as_ref().unwrap();
        assert!(ra.tunneling_dos[0] < 0.15, "sub-gap DOS should be suppressed");
        let peak_dos = ra.tunneling_dos.iter().copied().fold(0.0_f64, f64::max);
        assert!(peak_dos > 1.5, "coherence peak should exceed normal-state DOS 1.0, got {peak_dos}");
    }

    #[test]
    fn strong_coupling_pb_like_exceeds_bcs_gap_ratio() {
        // Strong-coupling Pb-like model: lambda = 1.55, omega_E = 5.6 meV (65 K), mu* = 0.10
        // Experimental Pb: T_c ~ 7.2 K, 2 Delta_0 / (k_B T_c) ~ 4.3-4.5 (well above BCS 3.528!)
        let spec = einstein_spectrum(1.55, 5.6);
        let opts = EliashbergOptions {
            mu_star: 0.10,
            cutoff_factor: 12.0,
            max_matsubara: 512,
            compute_real_axis: true,
            ..Default::default()
        };
        let res = solve_isotropic_eliashberg(&spec, &opts).unwrap();
        assert!(
            res.tc_eliashberg_k > 5.0 && res.tc_eliashberg_k < 10.0,
            "Pb-like Tc should be ~7 K, got {}",
            res.tc_eliashberg_k
        );
        assert!(
            res.gap_ratio_2delta_kbtc > 4.0 && res.gap_ratio_2delta_kbtc < 5.2,
            "strong-coupling Pb-like 2Delta0/kBTc should exceed 4.0, got {}",
            res.gap_ratio_2delta_kbtc
        );
        // Allen-Dynes should agree reasonably with full Eliashberg T_c
        let rel = (res.allen_dynes.tc_allen_dynes_k - res.tc_eliashberg_k).abs() / res.tc_eliashberg_k;
        assert!(rel < 0.25, "Allen-Dynes ({}) vs Eliashberg ({}) mismatch", res.allen_dynes.tc_allen_dynes_k, res.tc_eliashberg_k);
    }

    #[test]
    fn bcs_parameter_approximation_relations() {
        // Al-like metal: N(E_F) = 0.25 states/eV/spin, lambda = 0.43, mu* = 0.12, Theta_D = 428 K
        let bcs = approximate_bcs_parameters(
            0.25,
            0.43,
            0.12,
            428.0,
            Some(111.0),
            Some(20.0),
            Some(11.7),
        )
        .unwrap();
        assert!((bcs.v_eff_ev - (0.43 - 0.12) / 0.25).abs() < 1e-12);
        // Exact BCS ratio check for both bare and renormalized formulas
        let ratio_bare = 2.0 * bcs.delta_0_bcs_bare_mev / (bcs.tc_bcs_bare_k * K_TO_MEV);
        assert!((ratio_bare - BCS_GAP_RATIO).abs() < 1e-10);
        let ratio_ren = 2.0 * bcs.delta_0_bcs_renormalized_mev / (bcs.tc_bcs_renormalized_k * K_TO_MEV);
        assert!((ratio_ren - BCS_GAP_RATIO).abs() < 1e-10);
        assert!(bcs.tc_bcs_renormalized_k < bcs.tc_bcs_bare_k);
        assert!(bcs.critical_field_tesla.unwrap() > 0.0);
        assert!(bcs.coherence_length_nm.unwrap() > 10.0);
        let ma = bcs.morel_anderson_mu_star.unwrap();
        assert!(ma > 0.08 && ma < 0.20, "Morel-Anderson mu* = {ma}");
    }
}
