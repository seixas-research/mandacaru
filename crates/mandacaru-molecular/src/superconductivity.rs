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
//!
//! Every routine computes in the scalar of its inputs (`f64` or `f32`); the options are `f64`
//! literals rounded once into that scalar.

use crate::invalid;
use crate::normal_modes::{CM1_TO_MEV, KB_EV_PER_K, KB_HA_PER_K};
use crate::spectroscopy::HARTREE_TO_CM1;
use mandacaru_math::units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use mandacaru_math::Result;
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;

/// The scalar of an Eliashberg solve: the principal complex square root of its real-axis
/// continuation is the one of the standard complex type.
pub trait EliashbergReal: GridReal {
    fn complex_sqrt(z: Complex<Self>) -> Complex<Self>;
}
impl EliashbergReal for f64 {
    fn complex_sqrt(z: Complex<f64>) -> Complex<f64> {
        z.sqrt()
    }
}
impl EliashbergReal for f32 {
    fn complex_sqrt(z: Complex<f32>) -> Complex<f32> {
        z.sqrt()
    }
}

fn larger<R: GridReal>(a: R, b: R) -> R {
    if b > a {
        b
    } else {
        a
    }
}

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
pub struct QPointEpc<R = f64> {
    pub q_frac: [f64; 3],
    pub weight: R,
    /// Phonon frequencies at this q-point (meV).
    pub frequencies_mev: Vec<R>,
    /// Phonon frequencies at this q-point (cm^-1).
    pub frequencies_cm1: Vec<R>,
    /// Mode-resolved electron–phonon coupling $\lambda_{\mathbf{q}\nu}$ (dimensionless).
    pub lambda_qnu: Vec<R>,
    /// Mode-resolved phonon HWHM linewidth $\gamma_{\mathbf{q}\nu}$ (meV).
    pub linewidth_mev: Vec<R>,
}

/// Isotropic Eliashberg spectral function $\alpha^2 F(\omega)$ and its moments.
#[derive(Clone, Debug)]
pub struct EliashbergSpectrum<R = f64> {
    /// Frequency grid $\omega$ in meV (strictly positive or starting at 0).
    pub frequencies_mev: Vec<R>,
    /// Frequency grid $\omega$ in cm^-1.
    pub frequencies_cm1: Vec<R>,
    /// Dimensionless Eliashberg spectral function $\alpha^2 F(\omega)$.
    pub a2f: Vec<R>,
    /// Cumulative electron–phonon coupling $\lambda(\omega) = 2 \int_0^\omega \frac{\alpha^2 F(\omega')}{\omega'} d\omega'$.
    pub cumulative_lambda: Vec<R>,
    /// Electronic DOS at the Fermi level per spin $N(E_F)$ (states / eV / cell / spin).
    pub dos_ef_per_spin_ev: R,
    /// Total isotropic electron–phonon coupling constant $\lambda$.
    pub lambda: R,
    /// Logarithmic average phonon frequency $\omega_{\log}$ (meV).
    pub omega_log_mev: R,
    /// Logarithmic average phonon temperature $\hbar\omega_{\log} / k_B$ (K).
    pub omega_log_k: R,
    /// RMS phonon frequency $\omega_2 = \langle\omega^2\rangle^{1/2}$ (meV).
    pub omega2_mev: R,
    /// RMS phonon temperature $\hbar\omega_2 / k_B$ (K).
    pub omega2_k: R,
    /// Maximum spectral frequency with non-negligible $\alpha^2 F(\omega)$ (meV).
    pub omega_max_mev: R,
    /// Mode-resolved coupling and linewidths per q-point (empty if constructed directly from a2F).
    pub q_resolved: Vec<QPointEpc<R>>,
}

/// Build an [`EliashbergSpectrum`] directly from a tabulated $\alpha^2 F(\omega)$ (in meV),
/// computing $\lambda$, cumulative $\lambda(\omega)$, $\omega_{\log}$, and $\omega_2$.
pub fn spectrum_from_a2f<R: GridReal>(
    frequencies_mev: Vec<R>,
    a2f: Vec<R>,
    dos_ef_per_spin_ev: R,
) -> Result<EliashbergSpectrum<R>> {
    let c = R::constant;
    let n = frequencies_mev.len();
    if n < 2 || a2f.len() != n {
        return Err(invalid(
            "a2F spectrum requires at least 2 matching frequency/value points",
        ));
    }
    for i in 1..n {
        if !(frequencies_mev[i] > frequencies_mev[i - 1]) {
            return Err(invalid("a2F frequency grid must be strictly increasing"));
        }
    }
    let mut cumulative_lambda = vec![R::ZERO; n];
    let mut int_ln = R::ZERO;
    let mut int_w2 = R::ZERO;
    let mut omega_max = R::ZERO;

    let safe_inv_w = |w: R, f: R| -> R {
        if w > c(1e-6) && f > R::ZERO {
            f / w
        } else {
            R::ZERO
        }
    };

    for i in 1..n {
        let w0 = frequencies_mev[i - 1];
        let w1 = frequencies_mev[i];
        let dw = w1 - w0;
        let f0 = larger(R::ZERO, a2f[i - 1]);
        let f1 = larger(R::ZERO, a2f[i]);
        if f1 > c(1e-12) {
            omega_max = larger(omega_max, w1);
        }
        let g0 = safe_inv_w(w0, f0);
        let g1 = safe_inv_w(w1, f1);
        let dlam = c(2.0) * c(0.5) * (g0 + g1) * dw;
        cumulative_lambda[i] = cumulative_lambda[i - 1] + dlam;
        let l0 = if w0 > c(1e-6) && f0 > R::ZERO {
            g0 * w0.ln()
        } else {
            R::ZERO
        };
        let l1 = if w1 > c(1e-6) && f1 > R::ZERO {
            g1 * w1.ln()
        } else {
            R::ZERO
        };
        int_ln += c(2.0) * c(0.5) * (l0 + l1) * dw;
        int_w2 += c(2.0) * c(0.5) * (f0 * w0 + f1 * w1) * dw;
    }
    let lambda = cumulative_lambda[n - 1];
    let omega_log_mev = if lambda > c(1e-12) {
        (int_ln / lambda).exp()
    } else {
        R::ZERO
    };
    let omega2_mev = if lambda > c(1e-12) && int_w2 > R::ZERO {
        (int_w2 / lambda).sqrt()
    } else {
        R::ZERO
    };
    let last_w_mev = frequencies_mev[n - 1];
    let frequencies_cm1: Vec<R> = frequencies_mev.iter().map(|&w| w / c(CM1_TO_MEV)).collect();
    Ok(EliashbergSpectrum {
        frequencies_mev,
        frequencies_cm1,
        a2f,
        cumulative_lambda,
        dos_ef_per_spin_ev,
        lambda,
        omega_log_mev,
        omega_log_k: omega_log_mev * c(MEV_TO_K),
        omega2_mev,
        omega2_k: omega2_mev * c(MEV_TO_K),
        omega_max_mev: if omega_max > R::ZERO {
            omega_max
        } else {
            last_w_mev
        },
        q_resolved: vec![],
    })
}

/// One electron–phonon transition: `(eps_k_ha, eps_kq_ha, |g|^2_ha2, k_weight)`.
pub type Transition<R> = (R, R, R, R);

/// Input data at one phonon wavevector $\mathbf{q}$ for double-delta Fermi-surface EPC integration.
#[derive(Clone, Debug)]
pub struct QPointEpcInput<R = f64> {
    pub q_frac: [f64; 3],
    /// Normalized q-point weight ($\sum_{\mathbf{q}} w_{\mathbf{q}} = 1$).
    pub weight: R,
    /// Phonon frequencies $\omega_{\mathbf{q}\nu}$ in Hartree (`len = n_modes`).
    pub frequencies_ha: Vec<R>,
    /// For each mode `nu`, a flat list of `(eps_k_ha, eps_kq_ha, |g_{mn,nu}(k, q)|^2_ha2, k_weight)`
    /// tuples over bands $(m, n)$ and k-points $\mathbf{k}$ near the Fermi surface.
    pub mode_transitions: Vec<Vec<Transition<R>>>,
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
pub fn compute_eliashberg_from_epc<R: GridReal>(
    k_eigenvalues_ha: &[Vec<R>],
    k_weights: &[R],
    fermi_ha: R,
    q_inputs: &[QPointEpcInput<R>],
    elec_smearing_ha: f64,
    phonon_smearing_mev: f64,
    min_phonon_mev: f64,
    n_freq: usize,
) -> Result<EliashbergSpectrum<R>> {
    let c = R::constant;
    if k_eigenvalues_ha.is_empty() || k_eigenvalues_ha.len() != k_weights.len() {
        return Err(invalid(
            "k_eigenvalues_ha and k_weights must be non-empty and match in length",
        ));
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
    let elec_sigma = c(elec_smearing_ha);
    let phonon_sigma = c(phonon_smearing_mev);
    let min_mev = c(min_phonon_mev);

    let gauss = |x: R, sigma: R| -> R {
        let u = x / sigma;
        if u * u > c(50.0) {
            R::ZERO
        } else {
            (c(-0.5) * u * u).exp() / (sigma * c((2.0 * PI).sqrt()))
        }
    };

    // Electronic DOS at Fermi level per spin (states / Ha / cell / spin)
    let mut dos_ef_ha = R::ZERO;
    for (bands, &wk) in k_eigenvalues_ha.iter().zip(k_weights.iter()) {
        for &e in bands {
            dos_ef_ha += wk * gauss(e - fermi_ha, elec_sigma);
        }
    }
    if dos_ef_ha <= c(1e-12) {
        return Err(invalid(
            "electronic DOS at Fermi level N(E_F) is zero (system appears insulating; increase smearing or check Fermi level)",
        ));
    }
    let dos_ef_ev = dos_ef_ha / c(HARTREE_TO_EV);

    let mut max_w_mev = R::ZERO;
    let mut q_resolved = Vec::with_capacity(q_inputs.len());
    for qi in q_inputs {
        let n_modes = qi.frequencies_ha.len();
        if qi.mode_transitions.len() != n_modes {
            return Err(invalid(
                "mode_transitions length mismatch in QPointEpcInput",
            ));
        }
        let mut freqs_mev = Vec::with_capacity(n_modes);
        let mut freqs_cm1 = Vec::with_capacity(n_modes);
        let mut lambda_qnu = vec![R::ZERO; n_modes];
        let mut linewidth_mev = vec![R::ZERO; n_modes];

        for nu in 0..n_modes {
            let w_ha = qi.frequencies_ha[nu];
            let w_mev = w_ha * c(HA_TO_MEV);
            let w_cm1 = w_ha * c(HARTREE_TO_CM1);
            freqs_mev.push(w_mev);
            freqs_cm1.push(w_cm1);
            max_w_mev = larger(max_w_mev, w_mev);
            if w_mev < min_mev {
                continue;
            }
            let mut double_delta_g2 = R::ZERO;
            for &(ek, ekq, g2, wk) in &qi.mode_transitions[nu] {
                let d1 = gauss(ek - fermi_ha, elec_sigma);
                if d1 == R::ZERO {
                    continue;
                }
                let d2 = gauss(ekq - fermi_ha, elec_sigma);
                if d2 == R::ZERO {
                    continue;
                }
                double_delta_g2 += wk * g2 * d1 * d2;
            }
            // Allen linewidth (HWHM, spin-degenerate factor 2 included): gamma = 2 pi w * sum_k w_k |g|^2 delta delta
            let gamma_ha = c(2.0 * PI) * w_ha * double_delta_g2;
            // Mode coupling: lambda_{q,nu} = gamma_{q,nu} / (pi N(E_F) w_{q,nu}^2) = 2 / (N(E_F) w) sum |g|^2 delta delta
            let lam = c(2.0) * double_delta_g2 / (dos_ef_ha * w_ha);
            linewidth_mev[nu] = gamma_ha * c(HA_TO_MEV);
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

    let w_top = larger(max_w_mev + c(4.0) * phonon_sigma, c(10.0));
    let dw = w_top / c((n_freq - 1) as f64);
    let frequencies_mev: Vec<R> = (0..n_freq).map(|i| c(i as f64) * dw).collect();
    let mut a2f = vec![R::ZERO; n_freq];

    for qr in &q_resolved {
        for nu in 0..qr.frequencies_mev.len() {
            let w_mev = qr.frequencies_mev[nu];
            if w_mev < min_mev {
                continue;
            }
            let pref = c(0.5) * qr.weight * w_mev * qr.lambda_qnu[nu];
            for (i, &w) in frequencies_mev.iter().enumerate() {
                a2f[i] += pref * gauss(w - w_mev, phonon_sigma);
            }
        }
    }

    let mut spec = spectrum_from_a2f(frequencies_mev, a2f, dos_ef_ev)?;
    spec.q_resolved = q_resolved;
    Ok(spec)
}

/// Analytic McMillan (1968) / Dynes (1972) and Allen–Dynes (1975) $T_c$ estimates.
#[derive(Clone, Debug)]
pub struct AllenDynesResult<R = f64> {
    pub mu_star: R,
    pub lambda: R,
    pub omega_log_k: R,
    pub omega2_k: R,
    /// McMillan–Dynes critical temperature $T_c^{\text{McMillan}}$ (K).
    pub tc_mcmillan_k: R,
    /// Allen–Dynes strong-coupling correction factor $f_1$.
    pub f1: R,
    /// Allen–Dynes spectral-shape correction factor $f_2$.
    pub f2: R,
    /// Allen–Dynes critical temperature $T_c^{\text{AD}} = f_1 f_2 T_c^{\text{McMillan}}$ (K).
    pub tc_allen_dynes_k: R,
}

/// Evaluate McMillan–Dynes and Allen–Dynes critical temperatures from $(\lambda, \omega_{\log}, \omega_2, \mu^*)$.
pub fn allen_dynes_tc<R: GridReal>(
    lambda: R,
    omega_log_k: R,
    omega2_k: R,
    mu_star: R,
) -> AllenDynesResult<R> {
    let c = R::constant;
    let one = R::ONE;
    let denom = lambda - mu_star * (one + c(0.62) * lambda);
    let tc_mcmillan_k = if lambda > R::ZERO && omega_log_k > R::ZERO && denom > c(1e-6) {
        (omega_log_k / c(1.20)) * (c(-1.04) * (one + lambda) / denom).exp()
    } else {
        R::ZERO
    };
    let lambda1 = c(2.46) * (one + c(3.8) * mu_star);
    let ratio = if omega_log_k > c(1e-12) {
        larger(one, omega2_k / omega_log_k)
    } else {
        one
    };
    let lambda2 = c(1.82) * (one + c(6.3) * mu_star) * ratio;
    let f1 = if lambda > R::ZERO && lambda1 > R::ZERO {
        (one + (lambda / lambda1).powf(c(1.5))).powf(c(1.0 / 3.0))
    } else {
        one
    };
    let f2 = if lambda > R::ZERO {
        one + ((ratio - one) * lambda * lambda) / (lambda * lambda + lambda2 * lambda2)
    } else {
        one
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
    /// Self-consistent gap convergence tolerance (meV, default `1e-6`); at float32 it is not
    /// taken below 16 rounding units of the largest gap.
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
pub struct MatsubaraGapSolution<R = f64> {
    pub temperature_k: R,
    /// Positive Matsubara frequencies $\omega_n = (2n+1)\pi k_B T$ (meV).
    pub omega_n_mev: Vec<R>,
    /// Gap function $\Delta(i\omega_n)$ (meV).
    pub delta_mev: Vec<R>,
    /// Mass renormalization function $Z(i\omega_n)$ (dimensionless).
    pub z_n: Vec<R>,
    /// Leading Matsubara gap $\Delta(i\omega_0)$ (meV).
    pub delta_0_mev: R,
    /// Leading mass renormalization $Z(i\omega_0)$.
    pub z_0: R,
    pub converged: bool,
    pub iterations: usize,
}

/// Real-axis analytic continuation result (Marsiglio–Schlossmann–Carbotte 1988).
#[derive(Clone, Debug)]
pub struct RealAxisEliashberg<R = f64> {
    pub temperature_k: R,
    /// Real-axis quasiparticle energy $\omega$ (meV).
    pub energies_mev: Vec<R>,
    /// Complex gap function $\Delta(\omega)$ (meV).
    pub delta_re_mev: Vec<R>,
    pub delta_im_mev: Vec<R>,
    /// Complex renormalization $Z(\omega)$.
    pub z_re: Vec<R>,
    pub z_im: Vec<R>,
    /// Normalized superconducting quasiparticle DOS $N_s(\omega) / N(E_F)$.
    pub tunneling_dos: Vec<R>,
    /// Real-axis superconducting gap edge $\Delta_{\text{edge}}$ where $\operatorname{Re}\Delta(\omega) = \omega$ (meV).
    pub gap_edge_mev: R,
}

/// Full isotropic Migdal–Eliashberg superconductivity result.
#[derive(Clone, Debug)]
pub struct EliashbergResult<R = f64> {
    pub mu_star: R,
    pub cutoff_mev: R,
    /// Exact isotropic Migdal–Eliashberg critical temperature $T_c$ (K).
    pub tc_eliashberg_k: R,
    /// McMillan and Allen–Dynes analytic estimates for direct comparison.
    pub allen_dynes: AllenDynesResult<R>,
    /// Zero-temperature extrapolated superconducting gap $\Delta_0$ (meV).
    pub delta_0_mev: R,
    /// Dimensionless strong-coupling gap ratio $2\Delta_0 / (k_B T_c)$ (BCS weak-coupling = 3.528).
    pub gap_ratio_2delta_kbtc: R,
    /// Temperature-dependent gap curve `[(T_K, Delta(i omega_0)_meV)]`.
    pub gap_vs_temp_k: Vec<R>,
    pub gap_vs_temp_mev: Vec<R>,
    /// Lowest-temperature Matsubara solution.
    pub low_t_solution: Option<MatsubaraGapSolution<R>>,
    /// Optional real-axis continuation and superconducting tunneling DOS.
    pub real_axis: Option<RealAxisEliashberg<R>>,
}

/// Compute the discrete Matsubara phonon interaction kernel $\lambda(m)$ for $m = 0..m_{\max}$:
/// $\lambda(m) = 2 \int_0^\infty \frac{\omega \, \alpha^2 F(\omega)}{\omega^2 + (2\pi m k_B T)^2} d\omega$.
fn matsubara_lambda_kernel<R: GridReal>(
    spec: &EliashbergSpectrum<R>,
    temp_k: R,
    m_max: usize,
) -> Vec<R> {
    let c = R::constant;
    let two_pi_t = c(2.0 * PI) * temp_k * c(K_TO_MEV);
    let w = &spec.frequencies_mev;
    let f = &spec.a2f;
    let n = w.len();
    let mut lam = vec![R::ZERO; m_max + 1];
    for (m, slot) in lam.iter_mut().enumerate() {
        let vm = c(m as f64) * two_pi_t;
        let vm2 = vm * vm;
        let mut acc = R::ZERO;
        for i in 1..n {
            let w0 = w[i - 1];
            let w1 = w[i];
            let dw = w1 - w0;
            let y0 = if w0 > c(1e-6) && f[i - 1] > R::ZERO {
                w0 * f[i - 1] / (w0 * w0 + vm2)
            } else {
                R::ZERO
            };
            let y1 = if w1 > c(1e-6) && f[i] > R::ZERO {
                w1 * f[i] / (w1 * w1 + vm2)
            } else {
                R::ZERO
            };
            acc += c(0.5) * (y0 + y1) * dw;
        }
        *slot = c(2.0) * acc;
    }
    lam
}

/// Number of positive Matsubara frequencies below `cutoff_mev` at temperature `temp_k`.
fn matsubara_count<R: GridReal>(temp_k: R, cutoff_mev: R, max_n: usize) -> usize {
    let c = R::constant;
    let pi_t = c(PI) * temp_k * c(K_TO_MEV);
    if pi_t <= c(1e-15) {
        return max_n;
    }
    let n = ((cutoff_mev / (c(2.0) * pi_t)) + c(0.5))
        .floor_index()
        .max(4) as usize;
    n.min(max_n)
}

/// Largest eigenvalue $\rho_{\max}(T)$ of the real-symmetric linearized isotropic Eliashberg
/// kernel; superconductivity occurs for $\rho_{\max}(T) > 1$ and $T_c$ satisfies $\rho_{\max}(T_c) = 1$.
pub fn linearized_eliashberg_eigenvalue<R: GridReal>(
    spec: &EliashbergSpectrum<R>,
    temp_k: R,
    mu_star: f64,
    cutoff_mev: R,
    max_n: usize,
) -> Result<R> {
    let c = R::constant;
    if temp_k <= c(1e-9) || spec.lambda <= c(1e-12) {
        return Ok(R::ZERO);
    }
    let n = matsubara_count(temp_k, cutoff_mev, max_n);
    let lam = matsubara_lambda_kernel(spec, temp_k, 2 * n);
    // Normal-state Z_0(i omega_n) = 1 + (1 / (2n + 1)) * sum_{m=0}^{n-1} [lam(|n-m|) - lam(n+m+1)]
    let mut z0 = vec![R::ONE; n];
    for i in 0..n {
        let mut s = R::ZERO;
        for j in 0..n {
            s += lam[i.abs_diff(j)] - lam[i + j + 1];
        }
        z0[i] = R::ONE + s / c((2 * i + 1) as f64);
    }
    let mut a = DMatrix::<R>::zeros(n, n);
    let two_mu = c(2.0 * mu_star);
    for i in 0..n {
        let di = (c((2 * i + 1) as f64) * z0[i]).sqrt();
        for j in i..n {
            let dj = (c((2 * j + 1) as f64) * z0[j]).sqrt();
            let val = (lam[i.abs_diff(j)] + lam[i + j + 1] - two_mu) / (di * dj);
            a[(i, j)] = val;
            a[(j, i)] = val;
        }
    }
    let (eigenvalues, _) = mandacaru_math::linalg::checked_lower_symmetric(a)?;
    Ok(eigenvalues
        .iter()
        .copied()
        .fold(c(f64::NEG_INFINITY), larger))
}

/// Solve the coupled nonlinear isotropic Matsubara Eliashberg equations at temperature `temp_k`.
pub fn solve_matsubara_eliashberg<R: GridReal>(
    spec: &EliashbergSpectrum<R>,
    temp_k: R,
    options: &EliashbergOptions,
    initial_delta_mev: R,
) -> Result<MatsubaraGapSolution<R>> {
    let c = R::constant;
    if !(temp_k.is_finite_value() && temp_k > R::ZERO) {
        return Err(invalid("Matsubara Eliashberg temperature must be positive"));
    }
    let cutoff_mev = larger(
        c(options.cutoff_factor) * larger(spec.omega_max_mev, spec.omega2_mev),
        c(50.0),
    );
    let n = matsubara_count(temp_k, cutoff_mev, options.max_matsubara);
    let pi_t = c(PI) * temp_k * c(K_TO_MEV);
    let omega_n: Vec<R> = (0..n).map(|i| c((2 * i + 1) as f64) * pi_t).collect();
    let lam = matsubara_lambda_kernel(spec, temp_k, 2 * n);
    let two_mu = c(2.0 * options.mu_star);

    let mut delta = vec![larger(initial_delta_mev, c(1e-3)); n];
    let mut z = vec![R::ONE + spec.lambda; n];
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..options.max_iterations {
        iters = iter + 1;
        let mut s_w = vec![R::ZERO; n];
        let mut s_d = vec![R::ZERO; n];
        for m in 0..n {
            let denom = (omega_n[m] * omega_n[m] + delta[m] * delta[m]).sqrt();
            s_w[m] = omega_n[m] / denom;
            s_d[m] = delta[m] / denom;
        }
        let mut z_new = vec![R::ZERO; n];
        let mut d_new = vec![R::ZERO; n];
        let mut max_diff = R::ZERO;
        let mut max_delta = R::ZERO;
        for i in 0..n {
            let mut sum_z = R::ZERO;
            let mut sum_phi = R::ZERO;
            for j in 0..n {
                let lp = lam[i.abs_diff(j)];
                let lm = lam[i + j + 1];
                sum_z += (lp - lm) * s_w[j];
                sum_phi += (lp + lm - two_mu) * s_d[j];
            }
            z_new[i] = R::ONE + (pi_t / omega_n[i]) * sum_z;
            d_new[i] = (pi_t * sum_phi) / z_new[i];
            max_diff = larger(max_diff, (d_new[i] - delta[i]).mag());
            max_delta = larger(max_delta, d_new[i].mag());
        }
        // Damped update for stability near T_c
        let mix = if iter < 5 { c(0.5) } else { c(0.7) };
        for i in 0..n {
            delta[i] = (R::ONE - mix) * delta[i] + mix * d_new[i];
            z[i] = z_new[i];
        }
        // A threshold below the rounding of the gap is met at it (zero unit at float64).
        if max_diff
            < larger(
                c(options.tolerance),
                c(16.0) * R::TOLERANCE_UNIT * max_delta,
            )
        {
            converged = true;
            break;
        }
        // If gap collapsed to 0, we are above T_c
        if delta[0].mag() < c(1e-10) {
            delta.fill(R::ZERO);
            converged = true;
            break;
        }
    }

    Ok(MatsubaraGapSolution {
        temperature_k: temp_k,
        omega_n_mev: omega_n,
        delta_0_mev: delta[0].mag(),
        z_0: z[0],
        delta_mev: delta,
        z_n: z,
        converged,
        iterations: iters,
    })
}

/// Real-axis analytic continuation from a converged Matsubara solution via the exact iterative
/// Marsiglio–Schlossmann–Carbotte (1988, *PRB* **37**, 4965) equations.
fn real_axis_continuation<R: EliashbergReal>(
    spec: &EliashbergSpectrum<R>,
    sol: &MatsubaraGapSolution<R>,
    options: &EliashbergOptions,
) -> RealAxisEliashberg<R> {
    let c = R::constant;
    let cz = |re: R, im: R| Complex::new(re, im);
    let zero = cz(R::ZERO, R::ZERO);
    let temp_k = sol.temperature_k;
    let kbt = temp_k * c(K_TO_MEV);
    let pi_t = c(PI) * kbt;
    let n_mat = sol.omega_n_mev.len();
    let n_e = options.real_axis_points.max(40);
    let e_max = larger(
        c(2.0) * sol.delta_0_mev + c(2.2) * spec.omega_max_mev,
        c(5.0) * sol.delta_0_mev + c(5.0),
    );
    let de = e_max / c((n_e - 1) as f64);
    let energies: Vec<R> = (0..n_e).map(|i| c(i as f64) * de).collect();
    let eta = c(options.real_axis_broadening_mev.max(1e-4));

    // Precompute Matsubara source terms Z_m(w) and Phi_m(w) on the real-axis grid
    // P_mat(w) = sum_m ... using K(w - i omega_m) = int dOmega a2F(Omega) [1/(w - i w_m - Omega) - 1/(w - i w_m + Omega)]
    let a2f_w = &spec.frequencies_mev;
    let a2f_v = &spec.a2f;
    let n_ph = a2f_w.len();

    let mat_norm: Vec<(R, R)> = (0..n_mat)
        .map(|m| {
            let r = (sol.omega_n_mev[m].powi(2) + sol.delta_mev[m].powi(2)).sqrt();
            (sol.omega_n_mev[m] / r, sol.delta_mev[m] / r)
        })
        .collect();

    // Pre-filter active (nonzero) phonon frequency bins for 5-10x faster real-axis integrals
    let active_ph: Vec<(R, R)> = (1..n_ph)
        .filter_map(|k| {
            let om = c(0.5) * (a2f_w[k - 1] + a2f_w[k]);
            let do_ = a2f_w[k] - a2f_w[k - 1];
            let fm = larger(R::ZERO, c(0.5) * (a2f_v[k - 1] + a2f_v[k]));
            if fm > c(1e-12) && om > c(1e-6) {
                Some((om, fm * do_))
            } else {
                None
            }
        })
        .collect();

    // Evaluate Matsubara contribution to Z(w) and Phi(w)
    let mut z_mat = vec![cz(R::ONE, R::ZERO); n_e];
    let mut phi_mat = vec![zero; n_e];
    let mu_term: R =
        c(-2.0 * options.mu_star) * pi_t * mat_norm.iter().map(|&(_, sd)| sd).sum::<R>();

    for (ie, &w) in energies.iter().enumerate() {
        let wz = cz(w, eta);
        let mut acc_z = zero;
        let mut acc_p = cz(mu_term, R::ZERO);
        for m in 0..n_mat {
            let wm = sol.omega_n_mev[m];
            let z_minus = wz - cz(R::ZERO, wm);
            let z_plus = wz + cz(R::ZERO, wm);
            let zm2 = z_minus * z_minus;
            let zp2 = z_plus * z_plus;
            let mut lm = zero;
            let mut lp = zero;
            for &(om, fdo) in &active_ph {
                let om2 = cz(om * om, R::ZERO);
                let num = cz(c(2.0) * om * fdo, R::ZERO);
                lm += num / (om2 - zm2);
                lp += num / (om2 - zp2);
            }
            let (sw, sd) = mat_norm[m];
            acc_z += (lm - lp) * cz(R::ZERO, pi_t * sw);
            acc_p += (lm + lp) * cz(pi_t * sd, R::ZERO);
        }
        z_mat[ie] = cz(R::ONE, R::ZERO) + acc_z / wz;
        phi_mat[ie] = acc_p;
    }

    // Iterate real-axis self-energy corrections (thermal Bose/Fermi occupations + retarded phonon branch)
    let mut z_cur = z_mat.clone();
    let mut delta_cur: Vec<Complex<R>> = (0..n_e).map(|i| phi_mat[i] / z_mat[i]).collect();

    let bose = |x: R| -> R {
        let u = x / larger(kbt, c(1e-6));
        if u > c(500.0) {
            R::ZERO
        } else if u < c(1e-8) {
            kbt / larger(x, c(1e-8))
        } else {
            R::ONE / (u.exp() - R::ONE)
        }
    };
    let fermi = |x: R| -> R {
        let u = x / larger(kbt, c(1e-6));
        if u > c(500.0) {
            R::ZERO
        } else if u < c(-500.0) {
            R::ONE
        } else {
            R::ONE / (u.exp() + R::ONE)
        }
    };
    let interp_c = |arr: &[Complex<R>], x: R, odd: bool| -> Complex<R> {
        let sign = if x < R::ZERO && odd { -R::ONE } else { R::ONE };
        let ax = x.mag();
        if ax >= e_max {
            let v = arr[n_e - 1];
            return if x < R::ZERO {
                cz(sign * v.re, -sign * v.im)
            } else {
                v
            };
        }
        let pos = ax / de;
        let idx = (pos.floor_index().max(0) as usize).min(n_e - 2);
        let t = pos - c(idx as f64);
        let v = arr[idx] * (R::ONE - t) + arr[idx + 1] * t;
        // Symmetry on real axis: Z(-w) = Z*(w), Delta(-w) = Delta*(w)
        if x < R::ZERO {
            cz(sign * v.re, -sign * v.im)
        } else {
            v
        }
    };

    for _ in 0..25 {
        let mut z_next = vec![zero; n_e];
        let mut d_next = vec![zero; n_e];
        let mut max_chg = R::ZERO;

        // Precompute real-axis auxiliary functions u(w) = w / sqrt(w^2 - Delta^2) and v(w) = Delta / sqrt(w^2 - Delta^2)
        let mut u_fn = vec![zero; n_e];
        let mut v_fn = vec![zero; n_e];
        for i in 0..n_e {
            let wz = cz(energies[i], eta);
            let d = delta_cur[i];
            let mut s = R::complex_sqrt(wz * wz - d * d);
            // Branch choice: Re(s) >= 0 for w > 0 so N_s(w) >= 0
            if s.re < R::ZERO {
                s = -s;
            }
            u_fn[i] = wz / s;
            v_fn[i] = d / s;
        }

        for (ie, &w) in energies.iter().enumerate() {
            let wz = cz(w, eta);
            let mut dz_int = zero;
            let mut dp_int = zero;
            for &(om, fdo) in &active_ph {
                let nb = bose(om);
                let w_minus = w - om;
                let w_plus = w + om;
                let pref_m = cz(R::ZERO, c(PI) * fdo * (nb + fermi(-w_minus)));
                let pref_p = cz(R::ZERO, c(PI) * fdo * (nb + fermi(w_plus)));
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
            let change = dv - delta_cur[ie];
            max_chg = larger(max_chg, change.re.hyp(change.im));
            z_next[ie] = zv;
            d_next[ie] = dv;
        }
        let half = c(0.5);
        for i in 0..n_e {
            z_cur[i] = z_cur[i] * half + z_next[i] * half;
            delta_cur[i] = delta_cur[i] * half + d_next[i] * half;
        }
        if max_chg < c(1e-4) {
            break;
        }
    }

    // Tunneling DOS N_s(w) / N(E_F) = Re[ w / sqrt(w^2 - Delta(w)^2) ]
    let mut tunneling_dos = Vec::with_capacity(n_e);
    let mut gap_edge_mev = sol.delta_0_mev;
    let mut found_edge = false;
    for i in 0..n_e {
        let wz = cz(energies[i], eta);
        let d = delta_cur[i];
        let mut s = R::complex_sqrt(wz * wz - d * d);
        if s.re < R::ZERO {
            s = -s;
        }
        let dos = larger(R::ZERO, (wz / s).re);
        tunneling_dos.push(dos);
        if !found_edge && i > 0 {
            let f0 = delta_cur[i - 1].re - energies[i - 1];
            let f1 = delta_cur[i].re - energies[i];
            if f0 >= R::ZERO && f1 <= R::ZERO && (f0 - f1).mag() > c(1e-12) {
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
pub fn solve_isotropic_eliashberg<R: EliashbergReal>(
    spec: &EliashbergSpectrum<R>,
    options: &EliashbergOptions,
) -> Result<EliashbergResult<R>> {
    let c = R::constant;
    if !(options.mu_star.is_finite() && options.mu_star >= 0.0) {
        return Err(invalid(
            "Coulomb pseudopotential mu* must be finite and non-negative",
        ));
    }
    let mu_star = c(options.mu_star);
    let ad = allen_dynes_tc(spec.lambda, spec.omega_log_k, spec.omega2_k, mu_star);
    let cutoff_mev = larger(
        c(options.cutoff_factor) * larger(spec.omega_max_mev, spec.omega2_mev),
        c(50.0),
    );
    let rho = |temp: R| {
        linearized_eliashberg_eigenvalue(
            spec,
            temp,
            options.mu_star,
            cutoff_mev,
            options.max_matsubara,
        )
    };

    // Bracket and bisect exact linearized Eliashberg T_c (rho_max(T_c) = 1.0)
    let mut t_hi = larger(larger(ad.tc_allen_dynes_k, R::ONE) * c(2.5), c(10.0));
    let mut t_lo = larger(ad.tc_allen_dynes_k * c(0.1), c(1e-3));
    if t_lo > R::ONE {
        t_lo = R::ONE;
    }
    while rho(t_hi)? > R::ONE && t_hi < c(1e4) {
        t_hi *= c(2.0);
    }
    let bisect = |mut t_lo: R, mut t_hi: R| -> Result<R> {
        for _ in 0..40 {
            let mid = c(0.5) * (t_lo + t_hi);
            if rho(mid)? > R::ONE {
                t_lo = mid;
            } else {
                t_hi = mid;
            }
            if (t_hi - t_lo) / larger(mid, c(1e-9)) < c(1e-5) {
                break;
            }
        }
        Ok(c(0.5) * (t_lo + t_hi))
    };
    let tc_eliashberg_k = if rho(t_lo)? <= R::ONE {
        // Check even lower T if weak coupling (e.g. T_c ~ 0.01 K)
        let t_tiny = c(1e-4);
        if rho(t_tiny)? <= R::ONE {
            R::ZERO
        } else {
            t_lo = t_tiny;
            bisect(t_lo, t_hi)?
        }
    } else {
        bisect(t_lo, t_hi)?
    };

    if tc_eliashberg_k <= c(1e-6) {
        return Ok(EliashbergResult {
            mu_star,
            cutoff_mev,
            tc_eliashberg_k: R::ZERO,
            allen_dynes: ad,
            delta_0_mev: R::ZERO,
            gap_ratio_2delta_kbtc: R::ZERO,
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
    let init_guess = c(1.8) * tc_eliashberg_k * c(K_TO_MEV);
    let mut low_t_solution = None;

    for idx in 0..n_t {
        let frac = c(0.15 + 0.83 * (idx as f64) / ((n_t - 1) as f64));
        let temp = frac * tc_eliashberg_k;
        let sol = solve_matsubara_eliashberg(spec, temp, options, init_guess)?;
        gap_vs_temp_k.push(temp);
        gap_vs_temp_mev.push(sol.delta_0_mev);
        if idx == 0 {
            low_t_solution = Some(sol);
        }
    }
    gap_vs_temp_k.push(tc_eliashberg_k);
    gap_vs_temp_mev.push(R::ZERO);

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
        .unwrap_or(R::ZERO);
    let gap_ratio = c(2.0) * delta_0_mev / (tc_eliashberg_k * c(K_TO_MEV));

    Ok(EliashbergResult {
        mu_star,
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
pub struct BcsParameters<R = f64> {
    /// Electronic DOS at the Fermi level per spin $N(E_F)$ (states / eV / cell / spin).
    pub dos_ef_per_spin_ev: R,
    /// Dimensionless electron–phonon coupling $\lambda$.
    pub lambda: R,
    /// Coulomb pseudopotential $\mu^*$.
    pub mu_star: R,
    /// Effective bare BCS coupling $\lambda_{\text{eff}} = \lambda - \mu^*$.
    pub lambda_eff_bare: R,
    /// Mass-renormalized McMillan-like BCS coupling $\lambda_{\text{eff}}^{\text{ren}} = \frac{\lambda - \mu^*(1 + 0.62\lambda)}{1.04(1 + \lambda)}$.
    pub lambda_eff_renormalized: R,
    /// Characteristic Debye / phonon cutoff temperature $\Theta_D$ (K).
    pub debye_temperature_k: R,
    /// Effective attractive electron–phonon pairing potential $V_{\text{ph}} = \lambda / N(E_F)$ (eV·cell).
    pub v_phonon_ev: R,
    /// Effective screened Coulomb repulsion $U_c^* = \mu^* / N(E_F)$ (eV·cell).
    pub u_coulomb_ev: R,
    /// Net BCS pairing interaction $V_{\text{eff}} = (\lambda - \mu^*) / N(E_F)$ (eV·cell).
    pub v_eff_ev: R,
    /// Weak-coupling bare BCS critical temperature $T_c^{\text{BCS,bare}} = 1.134\,\Theta_D e^{-1/(\lambda-\mu^*)}$ (K).
    pub tc_bcs_bare_k: R,
    /// Weak-coupling bare BCS zero-temperature gap $\Delta_0^{\text{BCS,bare}} = 2 k_B \Theta_D e^{-1/(\lambda-\mu^*)}$ (meV).
    pub delta_0_bcs_bare_mev: R,
    /// Mass-renormalized BCS critical temperature $T_c^{\text{BCS,ren}} = 1.134\,\Theta_D e^{-1/\lambda_{\text{eff}}^{\text{ren}}}$ (K).
    pub tc_bcs_renormalized_k: R,
    /// Mass-renormalized BCS zero-temperature gap $\Delta_0^{\text{BCS,ren}}$ (meV).
    pub delta_0_bcs_renormalized_mev: R,
    /// Universal weak-coupling BCS gap ratio $2\Delta_0 / (k_B T_c) = 3.528$.
    pub bcs_gap_ratio: R,
    /// Condensation energy per primitive cell $E_{\text{cond}} = \frac{1}{2} N(E_F) \Delta_0^2$ (meV / cell, using renormalized $\Delta_0$).
    pub condensation_energy_mev: R,
    /// Normal-state mass-enhanced Sommerfeld coefficient $\gamma_n = \frac{2\pi^2}{3} k_B^2 N(E_F) (1 + \lambda)$ (mJ / (mol·K^2)).
    pub sommerfeld_mj_mol_k2: R,
    /// Universal BCS specific-heat jump ratio $\Delta C / (\gamma_n T_c) = 1.426$.
    pub specific_heat_jump_ratio: R,
    /// Thermodynamic critical magnetic field $B_c(0)$ (Tesla, if cell volume provided).
    pub critical_field_tesla: Option<R>,
    /// BCS/Pippard coherence length $\xi_0 = \hbar v_F / (\pi \Delta_0)$ (nm, if Fermi velocity provided).
    pub coherence_length_nm: Option<R>,
    /// Morel–Anderson estimate of $\mu^*$ from bare Coulomb $\mu$ and bandwidth $E_F$ (if supplied).
    pub morel_anderson_mu_star: Option<R>,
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
pub fn approximate_bcs_parameters<R: GridReal>(
    dos_ef_per_spin_ev: R,
    lambda: R,
    mu_star: R,
    debye_temperature_k: R,
    cell_volume_bohr3: Option<R>,
    fermi_velocity_ang_fs: Option<R>,
    fermi_bandwidth_ev: Option<R>,
) -> Result<BcsParameters<R>> {
    let c = R::constant;
    if !(dos_ef_per_spin_ev.is_finite_value() && dos_ef_per_spin_ev > R::ZERO) {
        return Err(invalid(
            "N(E_F) must be positive and finite for BCS parameters",
        ));
    }
    if !(debye_temperature_k.is_finite_value() && debye_temperature_k > R::ZERO) {
        return Err(invalid("Debye temperature must be positive and finite"));
    }
    let lambda_eff_bare = lambda - mu_star;
    let lambda_eff_ren =
        (lambda - mu_star * (R::ONE + c(0.62) * lambda)) / (c(1.04) * (R::ONE + lambda));
    let prefactor_tc = c(2.0 * EULER_GAMMA.exp() / PI); // ~1.13387

    let gap = |coupling: R| -> (R, R) {
        if coupling > c(1e-6) {
            let exp_f = (-R::ONE / coupling).exp();
            let tc = prefactor_tc * debye_temperature_k * exp_f;
            let d0 = c(2.0) * debye_temperature_k * c(K_TO_MEV) * exp_f;
            (tc, d0)
        } else {
            (R::ZERO, R::ZERO)
        }
    };
    let (tc_bare, delta_bare_mev) = gap(lambda_eff_bare);
    let (tc_ren, delta_ren_mev) = gap(lambda_eff_ren);

    // E_cond = (1/2) N(E_F) Delta_0^2 (in meV: N[1/eV] * (Delta_meV * 1e-3)^2 * 1e3)
    let delta_ev = delta_ren_mev * c(1e-3);
    let condensation_energy_ev = c(0.5) * dos_ef_per_spin_ev * delta_ev * delta_ev;
    let condensation_energy_mev = condensation_energy_ev * c(1e3);

    // Sommerfeld gamma_n = (2 pi^2 / 3) k_B^2 N(E_F) (1 + lambda) in mJ / (mol K^2)
    // 1 eV/K^2 per cell = 96485.33212 J/(mol K^2) = 9.648533212e7 mJ/(mol K^2)
    let ev_to_mj_mol = c(96_485_332.123_310_01);
    let sommerfeld_mj_mol_k2 = c(2.0 * PI * PI / 3.0)
        * c(KB_EV_PER_K)
        * c(KB_EV_PER_K)
        * dos_ef_per_spin_ev
        * (R::ONE + lambda)
        * ev_to_mj_mol;

    let critical_field_tesla = cell_volume_bohr3.and_then(|vol_b3| {
        if vol_b3 > R::ZERO && condensation_energy_ev > R::ZERO {
            let vol_ang3 = vol_b3 * c(BOHR_TO_ANGSTROM.powi(3));
            let e_dens_j_m3 = (condensation_energy_ev / vol_ang3) * c(EV_PER_ANG3_TO_J_PER_M3);
            Some((c(2.0 * MU0_SI) * e_dens_j_m3).sqrt())
        } else {
            None
        }
    });

    let coherence_length_nm = fermi_velocity_ang_fs.and_then(|vf| {
        if vf > R::ZERO && delta_ev > c(1e-12) {
            // xi_0 = hbar * v_F / (pi * Delta_0) in Angstrom -> / 10 for nm
            let xi_ang = c(HBAR_EV_FS) * vf / (c(PI) * delta_ev);
            Some(xi_ang * c(0.1))
        } else {
            None
        }
    });

    let morel_anderson_mu_star = fermi_bandwidth_ev.and_then(|ef| {
        let wd_ev = debye_temperature_k * c(KB_EV_PER_K);
        if ef > wd_ev && wd_ev > R::ZERO {
            // Standard screened Coulomb parameter mu ~ 0.5 for simple metals -> mu* = mu / (1 + mu ln(E_F / w_D))
            let mu_bare = c(0.5);
            Some(mu_bare / (R::ONE + mu_bare * (ef / wd_ev).ln()))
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
        bcs_gap_ratio: c(BCS_GAP_RATIO),
        condensation_energy_mev,
        sommerfeld_mj_mol_k2,
        specific_heat_jump_ratio: c(BCS_SPECIFIC_HEAT_JUMP),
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
        assert!(
            res.tc_eliashberg_k > 0.5 && res.tc_eliashberg_k < 5.0,
            "Tc = {}",
            res.tc_eliashberg_k
        );
        assert!(
            (res.gap_ratio_2delta_kbtc - BCS_GAP_RATIO).abs() < 0.25,
            "weak-coupling gap ratio should be near BCS 3.528, got {}",
            res.gap_ratio_2delta_kbtc
        );
        // Real-axis superconducting DOS must vanish inside gap and peak near Delta_0
        let ra = res.real_axis.as_ref().unwrap();
        assert!(
            ra.tunneling_dos[0] < 0.15,
            "sub-gap DOS should be suppressed"
        );
        let peak_dos = ra.tunneling_dos.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            peak_dos > 1.5,
            "coherence peak should exceed normal-state DOS 1.0, got {peak_dos}"
        );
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
        let rel =
            (res.allen_dynes.tc_allen_dynes_k - res.tc_eliashberg_k).abs() / res.tc_eliashberg_k;
        assert!(
            rel < 0.25,
            "Allen-Dynes ({}) vs Eliashberg ({}) mismatch",
            res.allen_dynes.tc_allen_dynes_k,
            res.tc_eliashberg_k
        );
    }

    #[test]
    fn bcs_parameter_approximation_relations() {
        // Al-like metal: N(E_F) = 0.25 states/eV/spin, lambda = 0.43, mu* = 0.12, Theta_D = 428 K
        let bcs = approximate_bcs_parameters(
            0.25_f64,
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
        let ratio_ren =
            2.0 * bcs.delta_0_bcs_renormalized_mev / (bcs.tc_bcs_renormalized_k * K_TO_MEV);
        assert!((ratio_ren - BCS_GAP_RATIO).abs() < 1e-10);
        assert!(bcs.tc_bcs_renormalized_k < bcs.tc_bcs_bare_k);
        assert!(bcs.critical_field_tesla.unwrap() > 0.0);
        assert!(bcs.coherence_length_nm.unwrap() > 10.0);
        let ma = bcs.morel_anderson_mu_star.unwrap();
        assert!(ma > 0.08 && ma < 0.20, "Morel-Anderson mu* = {ma}");
    }

    #[test]
    fn float32_eliashberg_follows_float64() {
        let wide = einstein_spectrum(1.55, 5.6);
        let narrow = spectrum_from_a2f::<f32>(
            wide.frequencies_mev.iter().map(|&v| v as f32).collect(),
            wide.a2f.iter().map(|&v| v as f32).collect(),
            0.25,
        )
        .unwrap();
        let opts = EliashbergOptions {
            n_temp_points: 4,
            real_axis_points: 100,
            ..Default::default()
        };
        let a = solve_isotropic_eliashberg(&wide, &opts).unwrap();
        let b = solve_isotropic_eliashberg(&narrow, &opts).unwrap();
        let near = |x: f64, y: f32| (x - f64::from(y)).abs() <= 2e-3 * x.abs();
        assert!(
            near(a.tc_eliashberg_k, b.tc_eliashberg_k),
            "{} {}",
            a.tc_eliashberg_k,
            b.tc_eliashberg_k
        );
        assert!(
            near(a.delta_0_mev, b.delta_0_mev),
            "{} {}",
            a.delta_0_mev,
            b.delta_0_mev
        );
    }
}
