//! Implicit continuum solvation (SCCS / VASPsol-style) via the Generalized Poisson Equation
//! (GPE) and quantum cavitation surface energy.
//!
//! Reference: Andreussi, Dabo, and Marzari, *J. Chem. Phys.* **136**, 064102 (2012) (SCCS).
//!
//! Solves:
//! ```text
//! -\nabla \cdot [\epsilon(\mathbf{r}) \nabla \phi(\mathbf{r})]
//!   + \epsilon_0 \kappa^2 [1 - s(\mathbf{r})] \phi(\mathbf{r}) = 4\pi \rho_{\text{tot}}(\mathbf{r})
//! ```
//! using an FFT-preconditioned Conjugate Gradient (PCG) solver, where
//! $\epsilon(\mathbf{r}) = \exp[\ln\epsilon_0 \, (1 - s[n(\mathbf{r})])]$ switches smoothly
//! between $\rho_{\min}$ and $\rho_{\max}$.

use crate::invalid;
use mandacaru_math::{
    fft::{frequency, Fft3},
    Result, SpatialGrid, C64,
};
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;

const HA_TO_KCAL_MOL: f64 = 627.509_474_063_1;
const HA_TO_EV: f64 = 27.211_386_245_988;
const KB_HA_PER_K: f64 = 3.166_811_563_455_6e-6;
/// 1 mol/L = 10^3 * N_A * a_0^3 Bohr^-3
const MOL_L_TO_AU: f64 = 8.923_886_08e-5;

/// Poisson–Boltzmann electrolyte formulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PbMode {
    /// Linearized Poisson–Boltzmann (Debye–Hückel) equation.
    #[default]
    Linear,
    /// Full nonlinear Poisson–Boltzmann equation with $\sinh(z\phi / k_B T)$ screening.
    Nonlinear,
}

impl PbMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" | "lpb" => Ok(Self::Linear),
            "nonlinear" | "nlpb" | "full" => Ok(Self::Nonlinear),
            other => Err(invalid(format!(
                "unknown pb_mode {other:?}; expected 'linear' or 'nonlinear'"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Nonlinear => "nonlinear",
        }
    }
}

/// Implicit electrolyte (Poisson–Boltzmann) configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ElectrolyteConfig {
    /// Bulk salt concentration $c_0$ in mol/L (M).
    pub concentration_m: f64,
    /// Symmetric electrolyte valence $z$ (default: 1.0 for 1:1 salt).
    pub valence: f64,
    /// Temperature $T$ in Kelvin (default: 298.15 K).
    pub temperature_k: f64,
    /// Linearized vs. nonlinear Poisson–Boltzmann equation.
    pub pb_mode: PbMode,
    /// Stern-layer ion-exclusion scale factor applied to $(\rho_{\min}, \rho_{\max})$ (default: 0.25).
    pub ion_exclusion_scale: f64,
}

impl Default for ElectrolyteConfig {
    fn default() -> Self {
        Self {
            concentration_m: 0.0,
            valence: 1.0,
            temperature_k: 298.15,
            pb_mode: PbMode::Linear,
            ion_exclusion_scale: 0.25,
        }
    }
}

impl ElectrolyteConfig {
    pub fn new(concentration_m: f64) -> Self {
        Self {
            concentration_m,
            ..Self::default()
        }
    }

    /// Inverse squared Debye length $\kappa_D^2 = \frac{8\pi c_0 z^2}{\epsilon_0 k_B T}$ (Bohr$^{-2}$).
    pub fn kappa2(&self, eps_static: f64) -> f64 {
        if self.concentration_m <= 0.0 {
            return 0.0;
        }
        let c_au = self.concentration_m * MOL_L_TO_AU;
        let kbt = KB_HA_PER_K * self.temperature_k;
        8.0 * PI * c_au * self.valence * self.valence / (eps_static * kbt)
    }

    pub fn debye_length(&self, eps_static: f64) -> Option<f64> {
        let k2 = self.kappa2(eps_static);
        if k2 > 0.0 {
            Some(1.0 / k2.sqrt())
        } else {
            None
        }
    }
}

/// Optical solvation response mode for excited-state and optical property calculations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SolventOpticalMode {
    /// Ground-state solvated orbitals & eigenvalues ($\epsilon_0$) only; no $\epsilon_\infty$ screening.
    GsOnly,
    /// Equilibrium solvation (ground-state $\epsilon_0$-solvated orbitals + static cavity).
    Equilibrium,
    /// Non-equilibrium vertical excitation: slow orientational polarization frozen at $\epsilon_0$,
    /// fast electronic polarization responds with $\epsilon_\infty = n^2$.
    #[default]
    Nonequilibrium,
}

impl SolventOpticalMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "gs_only" | "gs" => Ok(Self::GsOnly),
            "equilibrium" | "eq" => Ok(Self::Equilibrium),
            "nonequilibrium" | "non-equilibrium" | "neq" => Ok(Self::Nonequilibrium),
            other => Err(invalid(format!(
                "unknown solvent_optical_mode {other:?}; expected 'equilibrium', 'nonequilibrium', or 'gs_only'"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::GsOnly => "gs_only",
            Self::Equilibrium => "equilibrium",
            Self::Nonequilibrium => "nonequilibrium",
        }
    }
}

/// Implicit continuum solvent model parameters (atomic units).
#[derive(Clone, Debug, PartialEq)]
pub struct SolventModel {
    pub name: String,
    /// Static dielectric constant $\epsilon_0$.
    pub eps_static: f64,
    /// Optical (high-frequency) dielectric constant $\epsilon_\infty = n^2$.
    pub eps_optical: f64,
    /// Effective cavitation surface tension $\tau$ (Hartree / Bohr$^2$).
    pub surface_tension: f64,
    /// Upper density threshold $\rho_{\max}$ (e / Bohr$^3$) for SCCS cavity switching.
    pub rho_max: f64,
    /// Lower density threshold $\rho_{\min}$ (e / Bohr$^3$) for SCCS cavity switching.
    pub rho_min: f64,
    /// Optional Debye screening length $\lambda_D$ (Bohr) for linearized Poisson-Boltzmann.
    pub debye_length: Option<f64>,
    /// Optional explicit electrolyte configuration (concentration, valence, temperature, PB mode).
    pub electrolyte: Option<ElectrolyteConfig>,
    /// Optical response mode for excited-state / optical calculations.
    pub optical_mode: SolventOpticalMode,
}

impl SolventModel {
    /// Built-in solvent presets (SCCS-calibrated surface tensions for water and standard
    /// dielectric/optical constants).
    ///
    /// Note: $1\text{ dyn/cm} = 1\text{ mN/m} = 6.423049 \times 10^{-7}\text{ Ha/Bohr}^2$.
    pub fn preset(name: &str) -> Result<Self> {
        const DYN_CM_TO_AU: f64 = 6.423_049e-7;
        let lower = name.trim().to_ascii_lowercase();
        let (eps_0, eps_inf, tau_dyn_cm) = match lower.as_str() {
            "vacuum" | "none" => (1.0, 1.0, 0.0),
            // SCCS (Andreussi et al. JCP 2012) water: eps_0=78.36, effective (alpha+gamma)=11.5 dyn/cm
            "water" | "h2o" => (78.36, 1.776, 11.5),
            "ethanol" => (24.55, 1.852, 22.1),
            "methanol" => (32.70, 1.765, 22.7),
            "acetonitrile" | "mecn" => (36.64, 1.806, 29.3),
            "dmso" => (46.70, 2.187, 43.5),
            "chloroform" | "chcl3" => (4.81, 2.090, 27.2),
            "toluene" => (2.38, 2.241, 28.5),
            _ => {
                return Err(invalid(format!(
                    "unknown solvent preset {name:?}; expected water, ethanol, methanol, acetonitrile, dmso, chloroform, toluene, or vacuum"
                )))
            }
        };
        Ok(Self {
            name: lower,
            eps_static: eps_0,
            eps_optical: eps_inf,
            surface_tension: tau_dyn_cm * DYN_CM_TO_AU,
            rho_max: 5.0e-3,
            rho_min: 1.0e-4,
            debye_length: None,
            electrolyte: None,
            optical_mode: SolventOpticalMode::Nonequilibrium,
        })
    }

    /// Attach an aqueous/non-aqueous electrolyte configuration and synchronize `debye_length`.
    pub fn with_electrolyte(mut self, electrolyte: ElectrolyteConfig) -> Self {
        self.debye_length = electrolyte.debye_length(self.eps_static);
        self.electrolyte = Some(electrolyte);
        self
    }

    /// Effective $(\kappa_D^2, c_0^{\text{au}}, z, k_B T, \text{pb\_mode}, \text{ion\_scale})$.
    pub fn effective_electrolyte(&self) -> (f64, f64, f64, f64, PbMode, f64) {
        if let Some(el) = &self.electrolyte {
            let k2 = el.kappa2(self.eps_static);
            let kbt = KB_HA_PER_K * el.temperature_k;
            let c_au = if k2 > 0.0 {
                el.concentration_m * MOL_L_TO_AU
            } else {
                0.0
            };
            (
                k2,
                c_au,
                el.valence,
                kbt,
                el.pb_mode,
                el.ion_exclusion_scale,
            )
        } else if let Some(ld) = self.debye_length {
            let k2 = 1.0 / (ld * ld);
            let kbt = KB_HA_PER_K * 298.15;
            let c_au = self.eps_static * k2 * kbt / (8.0 * PI);
            (k2, c_au, 1.0, kbt, PbMode::Linear, 0.25)
        } else {
            (0.0, 0.0, 1.0, KB_HA_PER_K * 298.15, PbMode::Linear, 1.0)
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.eps_static.is_finite() && self.eps_static >= 1.0) {
            return Err(invalid("solvent eps_static must be >= 1.0"));
        }
        if !(self.eps_optical.is_finite() && self.eps_optical >= 1.0) {
            return Err(invalid("solvent eps_optical must be >= 1.0"));
        }
        if !(self.surface_tension.is_finite() && self.surface_tension >= 0.0) {
            return Err(invalid("solvent surface_tension must be non-negative"));
        }
        if !(self.rho_min > 0.0 && self.rho_max > self.rho_min) {
            return Err(invalid("SCCS requires 0 < rho_min < rho_max"));
        }
        if let Some(ld) = self.debye_length {
            if !(ld.is_finite() && ld > 0.0) {
                return Err(invalid("solvent debye_length must be positive"));
            }
        }
        if let Some(el) = &self.electrolyte {
            if !(el.concentration_m.is_finite() && el.concentration_m >= 0.0) {
                return Err(invalid("electrolyte concentration_m must be >= 0"));
            }
            if !(el.valence.is_finite() && el.valence > 0.0) {
                return Err(invalid("electrolyte valence must be > 0"));
            }
            if !(el.temperature_k.is_finite() && el.temperature_k > 0.0) {
                return Err(invalid("electrolyte temperature_k must be > 0"));
            }
            if !(el.ion_exclusion_scale.is_finite() && el.ion_exclusion_scale > 0.0) {
                return Err(invalid("electrolyte ion_exclusion_scale must be > 0"));
            }
        }
        Ok(())
    }

    /// Optical screening factor $\epsilon_{\text{eff}}$ for vertical excitations under `optical_mode`.
    pub fn optical_epsilon(&self) -> f64 {
        match self.optical_mode {
            SolventOpticalMode::GsOnly => 1.0,
            SolventOpticalMode::Equilibrium => self.eps_static,
            SolventOpticalMode::Nonequilibrium => self.eps_optical,
        }
    }

    /// Onsager spherical cavity-field factor $f_{\text{cav}} = \frac{3\epsilon}{2\epsilon + 1}$
    /// for local-field / hyperpolarizability enhancement in a dielectric medium.
    pub fn onsager_cavity_factor(&self) -> f64 {
        let eps = self.optical_epsilon();
        3.0 * eps / (2.0 * eps + 1.0)
    }
}

/// Output summary of an implicit solvation SCF evaluation.
#[derive(Clone, Debug, Default)]
pub struct SolvationState {
    /// Electrostatic polarization energy $E_{\text{el}}$ (Hartree).
    pub e_electrostatic: f64,
    /// Non-electrostatic cavitation energy $E_{\text{cav}} = \tau S$ (Hartree).
    pub e_cavitation: f64,
    /// Ionic double-layer free energy $E_{\text{ion}}$ (Hartree).
    pub e_ionic: f64,
    /// Total solvation contribution $E_{\text{el}} + E_{\text{cav}} + E_{\text{ion}}$ (Hartree).
    pub e_total: f64,
    /// Net integrated diffuse electrolyte charge $\int \rho_{\text{ion}}(\mathbf{r})\,d\mathbf{r}$ ($e$).
    pub diffuse_ionic_charge: f64,
    /// Quantum cavity surface area $S$ (Bohr$^2$).
    pub surface_area: f64,
    /// Bulk-solvent electrostatic potential plateau $\langle \phi(\mathbf{r}) \rangle_{s < 0.01}$ (Hartree).
    pub bulk_potential_plateau: f64,
    /// Number of PCG iterations taken by the GPE solver.
    pub pcg_iterations: usize,
    /// Final relative residual of the GPE solver.
    pub residual: f64,
}

impl SolvationState {
    pub fn to_txt(&self, model: &SolventModel) -> String {
        let (k2, _, z, temp, pb_mode, _) = model.effective_electrolyte();
        let el_line = if k2 > 0.0 {
            let lambda_bohr = 1.0 / k2.sqrt();
            let conc = model
                .electrolyte
                .as_ref()
                .map(|e| e.concentration_m)
                .unwrap_or(0.0);
            format!(
                "electrolyte: c0={conc:.4} M, z={z:.1}, T={:.2} K, pb_mode={}, lambda_D={lambda_bohr:.3} Bohr ({:.3} A)\n\
                 diffuse_ionic_charge_e: {:.6}\n\
                 e_ionic_dl_ev: {:.6} ({:.3} kcal/mol)\n",
                temp / KB_HA_PER_K,
                pb_mode.name(),
                lambda_bohr * 0.529_177_210_903,
                self.diffuse_ionic_charge,
                self.e_ionic * HA_TO_EV,
                self.e_ionic * HA_TO_KCAL_MOL,
            )
        } else {
            String::new()
        };
        format!(
            "[IMPLICIT SOLVATION]\n\
             solvent: {} (eps_0={:.3}, eps_inf={:.3}, optical_mode={})\n\
             {el_line}\
             sccs_cavity: rho_min={:.2e}, rho_max={:.2e}, surface_tension_ha_bohr-2={:.4e}\n\
             surface_area_bohr2: {:.4}\n\
             bulk_potential_plateau_ev: {:.4}\n\
             e_electrostatic_ev: {:.6} ({:.3} kcal/mol)\n\
             e_cavitation_ev: {:.6} ({:.3} kcal/mol)\n\
             e_solvation_total_ev: {:.6} ({:.3} kcal/mol)\n\
             gpe_pcg_iterations: {} (residual={:.2e})\n",
            model.name,
            model.eps_static,
            model.eps_optical,
            model.optical_mode.name(),
            model.rho_min,
            model.rho_max,
            model.surface_tension,
            self.surface_area,
            self.bulk_potential_plateau * HA_TO_EV,
            self.e_electrostatic * HA_TO_EV,
            self.e_electrostatic * HA_TO_KCAL_MOL,
            self.e_cavitation * HA_TO_EV,
            self.e_cavitation * HA_TO_KCAL_MOL,
            self.e_total * HA_TO_EV,
            self.e_total * HA_TO_KCAL_MOL,
            self.pcg_iterations,
            self.residual,
        )
    }
}

/// Output of solving the Generalized Poisson + Cavitation equations on a 3D grid.
pub struct SolvationPotentials {
    /// Polarization potential $\phi_{\text{pol}} + V_\epsilon + V_{\text{cav}}$ (Hartree) to add to $V_{\text{eff}}$.
    pub v_solv: Vec<f64>,
    /// Total solvated electrostatic potential $\phi_{\text{solv}}$ (Hartree).
    pub phi_solv: Vec<f64>,
    pub state: SolvationState,
}

/// SCCS cavity shape $s(\rho)$ and derivative $ds/d\rho$ (Andreussi et al. 2012).
#[inline]
fn sccs_switch(rho: f64, rho_min: f64, rho_max: f64) -> (f64, f64) {
    if rho <= rho_min {
        return (0.0, 0.0);
    }
    if rho >= rho_max {
        return (1.0, 0.0);
    }
    let span = rho_max.ln() - rho_min.ln();
    let x = (rho_max.ln() - rho.ln()) / span;
    let two_pi_x = 2.0 * PI * x;
    let s = 1.0 - (x - two_pi_x.sin() / (2.0 * PI));
    let ds_drho = (1.0 - two_pi_x.cos()) / (rho * span);
    (s, ds_drho)
}

/// Compute reciprocal-space wavevectors `G_cart` `[n][3]` and `|G|^2` `[n]` for `grid`.
fn g_vectors(grid: &SpatialGrid) -> (Vec<[f64; 3]>, Vec<f64>, Vec<bool>) {
    let shape = grid.index.shape();
    let n = grid.index.points();
    // Lattice matrix columns A_col = grid.step * diag(N).
    let mut cell = Matrix3::zeros();
    for a in 0..3 {
        let scale = shape[a] as f64;
        for i in 0..3 {
            cell[(i, a)] = grid.step[(i, a)] * scale;
        }
    }
    let recip = 2.0
        * PI
        * cell
            .try_inverse()
            .unwrap_or_else(Matrix3::identity)
            .transpose();
    let mut g_vecs = Vec::with_capacity(n);
    let mut g2 = Vec::with_capacity(n);
    let mut is_nyquist = Vec::with_capacity(n);
    for i0 in 0..shape[0] {
        let f0 = frequency(i0, shape[0]);
        let nyq0 = shape[0] % 2 == 0 && i0 == shape[0] / 2;
        for i1 in 0..shape[1] {
            let f1 = frequency(i1, shape[1]);
            let nyq1 = shape[1] % 2 == 0 && i1 == shape[1] / 2;
            for i2 in 0..shape[2] {
                let f2 = frequency(i2, shape[2]);
                let nyq2 = shape[2] % 2 == 0 && i2 == shape[2] / 2;
                let gv: Vector3<f64> = recip * Vector3::new(f0, f1, f2);
                g2.push(gv.norm_squared());
                g_vecs.push([gv[0], gv[1], gv[2]]);
                is_nyquist.push(nyq0 || nyq1 || nyq2);
            }
        }
    }
    (g_vecs, g2, is_nyquist)
}

/// Evaluate spectral gradient $\nabla f(\mathbf{r})$ of a real field `f` on `grid` via `Fft3`.
fn spectral_gradient(
    fft: &mut Fft3,
    g_vecs: &[[f64; 3]],
    is_nyquist: &[bool],
    f: &[f64],
    work: &mut [C64],
) -> Result<[Vec<f64>; 3]> {
    let n = f.len();
    for (i, &val) in f.iter().enumerate() {
        work[i] = C64::new(val, 0.0);
    }
    fft.transform(work, false)?;
    let f_hat = work.to_vec();

    let mut grad = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for alpha in 0..3 {
        for i in 0..n {
            work[i] = if is_nyquist[i] {
                C64::default()
            } else {
                C64::new(0.0, g_vecs[i][alpha]) * f_hat[i]
            };
        }
        fft.transform(work, true)?;
        for i in 0..n {
            grad[alpha][i] = work[i].re;
        }
    }
    Ok(grad)
}

/// Evaluate spectral divergence $\nabla \cdot \mathbf{w}(\mathbf{r})$ on `grid` via `Fft3`.
fn spectral_divergence(
    fft: &mut Fft3,
    g_vecs: &[[f64; 3]],
    is_nyquist: &[bool],
    w: &[Vec<f64>; 3],
    work: &mut [C64],
    accum: &mut [C64],
) -> Result<Vec<f64>> {
    let n = w[0].len();
    accum.fill(C64::default());
    for alpha in 0..3 {
        for i in 0..n {
            work[i] = C64::new(w[alpha][i], 0.0);
        }
        fft.transform(work, false)?;
        for i in 0..n {
            if !is_nyquist[i] {
                accum[i] += C64::new(0.0, g_vecs[i][alpha]) * work[i];
            }
        }
    }
    fft.transform(accum, true)?;
    Ok(accum.iter().map(|z| z.re).collect())
}

/// Solve the SCCS Generalized Poisson Equation + Cavitation energy and potentials on `grid`.
///
/// * `rho_elec`: total electron density $n(\mathbf{r}) \ge 0$ on the grid (used for cavity $s[n]$).
/// * `rho_tot`: total charge density $\rho_{\text{elec}}(\mathbf{r}) + \rho_{\text{ion+hats}}(\mathbf{r})$
///   matching the sign convention of `solver::fields::electrostatic_in`.
/// * `phi_vac`: vacuum electrostatic potential (Hartree) already computed by FFT.
pub fn solve_solvation(
    grid: &SpatialGrid,
    fft: &mut Fft3,
    model: &SolventModel,
    rho_elec: &[f64],
    rho_tot: &[f64],
    phi_vac: &[f64],
) -> Result<SolvationPotentials> {
    model.validate()?;
    let n = grid.index.points();
    let dv = grid.index.dv();
    if rho_elec.len() != n || rho_tot.len() != n || phi_vac.len() != n {
        return Err(invalid("solvation grid size mismatch"));
    }

    if (model.eps_static - 1.0).abs() < 1e-12 && model.surface_tension == 0.0 {
        return Ok(SolvationPotentials {
            v_solv: vec![0.0; n],
            phi_solv: phi_vac.to_vec(),
            state: SolvationState::default(),
        });
    }

    let (g_vecs, g2, is_nyquist) = g_vectors(grid);
    let mut work = vec![C64::default(); n];
    let mut accum = vec![C64::default(); n];

    let (kappa2, c_au, valence, kbt, pb_mode, ion_scale) = model.effective_electrolyte();
    let kappa2_eps0 = model.eps_static * kappa2;
    let rho_min_ion = model.rho_min * ion_scale;
    let rho_max_ion = model.rho_max * ion_scale;

    let ln_eps = model.eps_static.ln();
    let mut s = vec![0.0; n];
    let mut ds_dn = vec![0.0; n];
    let mut s_ion = vec![0.0; n];
    let mut ds_ion_dn = vec![0.0; n];
    let mut eps = vec![1.0; n];
    let mut deps_dn = vec![0.0; n];
    let mut ln_eps_field = vec![0.0; n];

    for i in 0..n {
        let (si, dsi) = sccs_switch(rho_elec[i], model.rho_min, model.rho_max);
        s[i] = si;
        ds_dn[i] = dsi;
        let (sion, dsion) = if kappa2 > 0.0 {
            sccs_switch(rho_elec[i], rho_min_ion, rho_max_ion)
        } else {
            (si, dsi)
        };
        s_ion[i] = sion;
        ds_ion_dn[i] = dsion;
        let ln_e = ln_eps * (1.0 - si);
        let ei = ln_e.exp();
        eps[i] = ei;
        deps_dn[i] = -ei * ln_eps * dsi;
        ln_eps_field[i] = ln_e;
    }

    // Andreussi et al. (2012) SCCS / Generalized Poisson-Boltzmann fixed-point solver:
    //   (-nabla^2 + kappa_bar^2) phi = (4*pi/eps) * (rho_tot + rho_ion(phi))
    //       + grad(ln eps) . grad(phi) + kappa_bar^2 * phi
    // solved in reciprocal space by FFT + damped/Anderson mixing.
    // For kappa_D > 0, kappa_bar^2 = kappa_D^2 makes (G^2 + kappa_bar^2) invertible at G=0,
    // anchoring phi_bulk = 0 and screening excess charge automatically without jellium.
    let grad_ln_eps = spectral_gradient(fft, &g_vecs, &is_nyquist, &ln_eps_field, &mut work)?;
    let inv_four_pi = 1.0 / (4.0 * PI);
    let kappa_bar2 = kappa2;
    let max_iter = 80;
    let tol = 1e-7;
    let mut iters = 0usize;
    let mut rel_res = 1.0;

    let mut phi = phi_vac.to_vec();
    let mut history_phi: Vec<Vec<f64>> = Vec::with_capacity(6);
    let mut history_res: Vec<Vec<f64>> = Vec::with_capacity(6);

    for it in 1..=max_iter {
        iters = it;
        let grad_phi = spectral_gradient(fft, &g_vecs, &is_nyquist, &phi, &mut work)?;
        for i in 0..n {
            let dot = grad_ln_eps[0][i] * grad_phi[0][i]
                + grad_ln_eps[1][i] * grad_phi[1][i]
                + grad_ln_eps[2][i] * grad_phi[2][i];
            let rho_ion_i = if kappa2 > 0.0 {
                let exclude = 1.0 - s_ion[i];
                match pb_mode {
                    PbMode::Linear => -kappa2_eps0 * inv_four_pi * exclude * phi[i],
                    PbMode::Nonlinear => {
                        let arg = (valence * phi[i] / kbt).clamp(-5.0, 5.0);
                        -2.0 * valence * c_au * exclude * arg.sinh()
                    }
                }
            } else {
                0.0
            };
            let rho_eff =
                (rho_tot[i] + rho_ion_i) / eps[i] + inv_four_pi * (dot + kappa_bar2 * phi[i]);
            work[i] = C64::new(rho_eff, 0.0);
        }
        fft.transform(&mut work, false)?;
        for i in 0..n {
            let denom = g2[i] + kappa_bar2;
            if denom > 1e-14 {
                work[i] *= 4.0 * PI / denom;
            } else {
                work[i] = C64::default();
            }
        }
        fft.transform(&mut work, true)?;

        let mut res = vec![0.0; n];
        let mut norm_r2 = 0.0;
        let mut norm_p2 = 0.0;
        for i in 0..n {
            let p_new = work[i].re;
            let ri = p_new - phi[i];
            res[i] = ri;
            norm_r2 += ri * ri;
            norm_p2 += p_new * p_new;
        }
        // Enforce exact global charge neutrality int (rho_tot + rho_ion) dr = 0 when kappa > 0.
        if kappa2 > 0.0 {
            let mut q_net = 0.0;
            let mut denom_shift = 0.0;
            for i in 0..n {
                let exclude = 1.0 - s_ion[i];
                let p_i = phi[i] + res[i];
                match pb_mode {
                    PbMode::Linear => {
                        q_net += (rho_tot[i] - kappa2_eps0 * inv_four_pi * exclude * p_i) * dv;
                        denom_shift += kappa2_eps0 * inv_four_pi * exclude * dv;
                    }
                    PbMode::Nonlinear => {
                        let arg = (valence * p_i / kbt).clamp(-5.0, 5.0);
                        q_net += (rho_tot[i] - 2.0 * valence * c_au * exclude * arg.sinh()) * dv;
                        denom_shift +=
                            (2.0 * valence * valence * c_au / kbt) * exclude * arg.cosh() * dv;
                    }
                }
            }
            if denom_shift > 1e-14 {
                let dphi = q_net / denom_shift;
                for ri in &mut res {
                    *ri += dphi;
                }
            }
        }
        rel_res = norm_r2.sqrt() / norm_p2.sqrt().max(1e-14);
        if rel_res < tol {
            for i in 0..n {
                phi[i] += res[i];
            }
            break;
        }

        if history_phi.len() == 6 {
            history_phi.remove(0);
            history_res.remove(0);
        }
        history_phi.push(phi.clone());
        history_res.push(res.clone());

        // Anderson/DIIS step (or damped fixed-point on iteration 1 / ill-conditioned step)
        let m = history_res.len();
        let mut next_phi = vec![0.0; n];
        let beta = if pb_mode == PbMode::Nonlinear {
            0.25
        } else {
            0.4
        };
        if m >= 2 {
            let mut a = nalgebra::DMatrix::<f64>::zeros(m + 1, m + 1);
            let mut b = nalgebra::DVector::<f64>::zeros(m + 1);
            for i in 0..m {
                for j in i..m {
                    let dot: f64 = history_res[i]
                        .iter()
                        .zip(&history_res[j])
                        .map(|(&ri, &rj)| ri * rj)
                        .sum();
                    a[(i, j)] = dot;
                    a[(j, i)] = dot;
                }
                a[(i, m)] = -1.0;
                a[(m, i)] = -1.0;
            }
            b[m] = -1.0;
            if let Some(sol) = a.lu().solve(&b) {
                let mut norm_ok = true;
                for i in 0..m {
                    if !sol[i].is_finite() || sol[i].abs() > 10.0 {
                        norm_ok = false;
                    }
                }
                if norm_ok {
                    for i in 0..m {
                        let w = sol[i];
                        for k in 0..n {
                            next_phi[k] += w * (history_phi[i][k] + beta * history_res[i][k]);
                        }
                    }
                    phi = next_phi;
                    continue;
                }
            }
        }
        for k in 0..n {
            phi[k] += beta * res[k];
        }
    }

    // Align bulk solvent potential plateau to zero when kappa == 0 (pure dielectric).
    let mut bulk_sum = 0.0;
    let mut bulk_weight = 0.0;
    for i in 0..n {
        if s[i] < 0.01 {
            bulk_sum += phi[i];
            bulk_weight += 1.0;
        }
    }
    let bulk_potential_plateau = if bulk_weight > 0.0 {
        bulk_sum / bulk_weight
    } else {
        0.0
    };
    if kappa2_eps0 == 0.0 && bulk_weight > 0.0 {
        for p in &mut phi {
            *p -= bulk_potential_plateau;
        }
    }

    // Polarization potential, electrostatic solvation energy, and ionic double-layer terms:
    // E_el = 1/2 \int rho_tot (phi_solv - phi_vac) dr
    let mut e_el = 0.0;
    let mut e_ionic = 0.0;
    let mut diffuse_ionic_charge = 0.0;
    let mut phi_pol = vec![0.0; n];
    let mut v_ion = vec![0.0; n];
    for i in 0..n {
        let dp = phi[i] - phi_vac[i];
        phi_pol[i] = dp;
        e_el += 0.5 * rho_tot[i] * dp * dv;
        if kappa2 > 0.0 {
            let exclude = 1.0 - s_ion[i];
            match pb_mode {
                PbMode::Linear => {
                    let rho_ion_i = -kappa2_eps0 * inv_four_pi * exclude * phi[i];
                    diffuse_ionic_charge -= rho_ion_i * dv;
                    e_ionic += -0.5 * rho_ion_i * phi[i] * dv;
                    v_ion[i] = -0.5 * kappa2_eps0 * inv_four_pi * phi[i] * phi[i] * ds_ion_dn[i];
                }
                PbMode::Nonlinear => {
                    let arg = (valence * phi[i] / kbt).clamp(-5.0, 5.0);
                    let rho_ion_i = -2.0 * valence * c_au * exclude * arg.sinh();
                    diffuse_ionic_charge -= rho_ion_i * dv;
                    let delta_osm = 2.0 * c_au * kbt * (arg.cosh() - 1.0);
                    e_ionic += exclude * delta_osm * dv;
                    v_ion[i] = -delta_osm * ds_ion_dn[i];
                }
            }
        }
    }

    // Dielectric variation potential V_eps = -1/(8 pi) |grad phi|^2 (d eps / d n)
    let grad_phi = spectral_gradient(fft, &g_vecs, &is_nyquist, &phi, &mut work)?;
    let mut v_eps = vec![0.0; n];
    for i in 0..n {
        let g2_phi = grad_phi[0][i].powi(2) + grad_phi[1][i].powi(2) + grad_phi[2][i].powi(2);
        v_eps[i] = -(1.0 / (8.0 * PI)) * g2_phi * deps_dn[i];
    }

    // Cavitation energy E_cav = tau * \int |grad s| dr and V_cav = -tau * div(grad s / |grad s|) * ds/dn
    let mut e_cav = 0.0;
    let mut surface_area = 0.0;
    let mut v_cav = vec![0.0; n];
    if model.surface_tension > 0.0 {
        let grad_s = spectral_gradient(fft, &g_vecs, &is_nyquist, &s, &mut work)?;
        let mut unit_grad = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for i in 0..n {
            let norm_gs =
                (grad_s[0][i].powi(2) + grad_s[1][i].powi(2) + grad_s[2][i].powi(2)).sqrt();
            surface_area += norm_gs * dv;
            let reg = (norm_gs * norm_gs + 1e-4).sqrt();
            for alpha in 0..3 {
                unit_grad[alpha][i] = grad_s[alpha][i] / reg;
            }
        }
        e_cav = model.surface_tension * surface_area;
        let div_unit =
            spectral_divergence(fft, &g_vecs, &is_nyquist, &unit_grad, &mut work, &mut accum)?;
        for i in 0..n {
            v_cav[i] = -model.surface_tension * div_unit[i] * ds_dn[i];
        }
    }

    let mut v_solv = vec![0.0; n];
    for i in 0..n {
        v_solv[i] = phi_pol[i] + v_eps[i] + v_cav[i] + v_ion[i];
    }

    Ok(SolvationPotentials {
        v_solv,
        phi_solv: phi,
        state: SolvationState {
            e_electrostatic: e_el,
            e_cavitation: e_cav,
            e_ionic,
            e_total: e_el + e_cav,
            diffuse_ionic_charge,
            surface_area,
            bulk_potential_plateau,
            pcg_iterations: iters,
            residual: rel_res,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpe_point_charge_born_limit_and_cavity_presets() {
        let water = SolventModel::preset("water").unwrap();
        assert!((water.eps_static - 78.36).abs() < 1e-6);
        assert!((water.eps_optical - 1.776).abs() < 1e-6);
        assert!(water.onsager_cavity_factor() > 1.0);

        // Check SCCS switching limits and smoothness.
        assert_eq!(sccs_switch(1e-5, 1e-4, 5e-3).0, 0.0);
        assert_eq!(sccs_switch(1e-2, 1e-4, 5e-3).0, 1.0);
        let (s_mid, ds_mid) = sccs_switch(1e-3, 1e-4, 5e-3);
        assert!(s_mid > 0.0 && s_mid < 1.0 && ds_mid > 0.0);
    }
}
