//! Implicit continuum solvation (the self-consistent continuum solvation model, SCCS) via the
//! Generalized Poisson Equation (GPE) and quantum cavitation surface energy.
//!
//! Reference: Andreussi, Dabo, and Marzari, *J. Chem. Phys.* **136**, 064102 (2012) (SCCS).
//!
//! Solves:
//! ```text
//! -\nabla \cdot [\epsilon(\mathbf{r}) \nabla \phi(\mathbf{r})]
//!   + \epsilon_0 \kappa^2 [1 - s(\mathbf{r})] \phi(\mathbf{r}) = 4\pi \rho_{\text{tot}}(\mathbf{r})
//! ```
//! in this conservative form by preconditioned conjugate gradients (Newton steps for the nonlinear
//! Poisson-Boltzmann electrolyte), where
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
    /// Equilibrium solvation: the whole solvent polarization, orientational included, follows the
    /// excitation, so the optical response is screened by the static $\epsilon_0$ (screened
    /// interaction over $\epsilon_0$, Onsager local field of $\epsilon_0$).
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

    /// Optical screening factor $\epsilon_{\text{eff}}$ of the solvent under `mode`, the request's
    /// mode or, when it names none, [`Self::optical_mode`].
    pub fn optical_epsilon(&self, mode: SolventOpticalMode) -> f64 {
        match mode {
            SolventOpticalMode::GsOnly => 1.0,
            SolventOpticalMode::Equilibrium => self.eps_static,
            SolventOpticalMode::Nonequilibrium => self.eps_optical,
        }
    }

    /// Onsager spherical cavity-field factor $f_{\text{cav}} = \frac{3\epsilon}{2\epsilon + 1}$
    /// for local-field / hyperpolarizability enhancement in a dielectric medium, with
    /// $\epsilon$ the [`Self::optical_epsilon`] of `mode`.
    pub fn onsager_cavity_factor(&self, mode: SolventOpticalMode) -> f64 {
        let eps = self.optical_epsilon(mode);
        3.0 * eps / (2.0 * eps + 1.0)
    }
}

/// Output summary of an implicit solvation SCF evaluation.
#[derive(Clone, Debug, Default)]
pub struct SolvationState {
    /// Electrostatic polarization energy $E_{\text{el}}$ (Hartree).
    pub e_electrostatic: f64,
    /// Non-electrostatic cavitation energy $E_{\text{cav}} = \tau S$ (Hartree), with $S$ the
    /// regularized area $\int (\sqrt{|\nabla s|^2 + 10^{-4}} - 10^{-2})\,d\mathbf{r}$.
    pub e_cavitation: f64,
    /// Osmotic free energy of the diffuse ions $\int (1 - s_{\text{ion}})\,\Delta\Pi\,d\mathbf{r}$
    /// (Hartree), with $\Delta\Pi$ the excess osmotic pressure of the electrolyte at the local
    /// potential. For the linear electrolyte it equals $-\frac12 \int \rho_{\text{ion}} \phi$,
    /// and [`Self::e_electrostatic`] already holds it.
    pub e_ionic: f64,
    /// Total solvation free energy (Hartree): $E_{\text{el}} + E_{\text{cav}}$, plus for the
    /// nonlinear electrolyte the remainder $-\frac12 \int \rho_{\text{ion}} \phi - E_{\text{ion}}$
    /// of the stationary free energy that $E_{\text{el}}$ does not hold (zero for the linear one).
    pub e_total: f64,
    /// Net integrated diffuse electrolyte charge $\int \rho_{\text{ion}}(\mathbf{r})\,d\mathbf{r}$ ($e$).
    pub diffuse_ionic_charge: f64,
    /// Quantum cavity surface area $S$ (Bohr$^2$).
    pub surface_area: f64,
    /// Bulk-solvent electrostatic potential plateau $\langle \phi(\mathbf{r}) \rangle_{s < 0.01}$ (Hartree).
    pub bulk_potential_plateau: f64,
    /// Conjugate-gradient iterations taken by the GPE solver (summed over the Newton steps).
    pub gpe_iterations: usize,
    /// Final relative residual `|4 pi rho_tot - A phi| / |4 pi rho_tot|` of the GPE solver.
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
             gpe_iterations: {} (residual={:.2e})\n",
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
            self.gpe_iterations,
            self.residual,
        )
    }
}

/// Smooth $C^1$ regularized $\sinh(x)$, its derivative $\cosh(x)$, and its exact antiderivative
/// $\cosh(x) - 1$ for nonlinear Poisson-Boltzmann. Beyond $|x| > x_0 = 5.0$, continues linearly
/// with matched value and slope so the Jacobian stays strictly positive-definite and variational
/// consistency ($dF/dx = f(x)$) holds for arbitrarily strong potentials without floating-point
/// overflow.
#[inline]
fn nlpb_sinh_cosh_osm(x: f64) -> (f64, f64, f64) {
    const X0: f64 = 5.0;
    let ax = x.abs();
    if ax <= X0 {
        (x.sinh(), x.cosh(), x.cosh() - 1.0)
    } else {
        let s0 = X0.sinh();
        let c0 = X0.cosh();
        let d = ax - X0;
        let f = (s0 + c0 * d).copysign(x);
        let df = c0;
        let osm = (c0 - 1.0) + s0 * d + 0.5 * c0 * d * d;
        (f, df, osm)
    }
}

/// The relative residual of the reaction field in a self-consistent run.
pub const REACTION_TOLERANCE: f64 = 1e-7;

/// Output of solving the cusp-free reaction-field SCCS-GPE for an all-electron `NAO` density.
#[derive(Clone, Debug)]
pub struct ReactionFieldResult {
    /// The potential of the cavitation energy alone (Hartree).
    pub v_cav: Vec<f64>,
    /// Total solvation potential $\phi_{\text{pol}} + V_\epsilon + V_{\text{cav}} + V_{\text{ion}}$ (Hartree).
    pub v_solv: Vec<f64>,
    /// Smooth polarization potential $\phi_{\text{pol}} = \phi_{\text{solv}} - \phi_{\text{vac}}$ (Hartree).
    pub phi_pol: Vec<f64>,
    /// Spectral gradient $\nabla \phi_{\text{pol}}$ (Hartree/Bohr) for nuclear reaction-field forces.
    pub grad_phi_pol: [Vec<f64>; 3],
    /// Continuum Maxwell + osmotic + cavitation stress virial $\partial E_{\text{solv}}/\partial \varepsilon_{\alpha\beta}$ (Hartree).
    pub continuum_virial: [[f64; 3]; 3],
    pub state: SolvationState,
}

/// Output of solving the Generalized Poisson + Cavitation equations on a 3D grid.
pub struct SolvationPotentials {
    /// Polarization potential $\phi_{\text{pol}} + V_\epsilon + V_{\text{cav}}$ (Hartree) to add to $V_{\text{eff}}$.
    pub v_solv: Vec<f64>,
    /// Total solvated electrostatic potential $\phi_{\text{solv}}$ (Hartree).
    pub phi_solv: Vec<f64>,
    pub state: SolvationState,
}

mod tangent;
pub use tangent::{
    reaction_field_adjoint_tangent, reaction_field_tangent, ReactionFieldChange,
    ReactionFieldTangent,
};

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

/// Relative residual `|4 pi rho_tot - A phi| / |4 pi rho_tot|` the solvent's Poisson equation must reach.
const GPE_TOLERANCE: f64 = 1e-9;
/// Conjugate-gradient iterations allowed in one solve (summed over the Newton steps).
const GPE_MAX_ITERATIONS: usize = 2000;
/// Newton steps allowed for the nonlinear electrolyte.
const NEWTON_MAX_STEPS: usize = 50;

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The conservative generalized Poisson operator `-div(eps grad .) + diag(d)` on the kept modes
/// (symmetric positive definite there), with the preconditioner
/// `eps^-1/2 (G^2 + shift)^-1 eps^-1/2`.
struct Conservative<'a> {
    fft: &'a mut Fft3,
    g_vecs: &'a [[f64; 3]],
    g2: &'a [f64],
    /// Modes the operator acts on: not the Nyquist planes (the spectral gradient drops them), and
    /// not `G = 0` when no electrolyte fixes the mean.
    keep: &'a [bool],
    eps: &'a [f64],
    /// `eps^-1/2`.
    scale: &'a [f64],
    /// `kappa^2`, the bulk value of `d / eps`.
    shift: f64,
    work: &'a mut [C64],
    accum: &'a mut [C64],
    hat: Vec<C64>,
}

impl Conservative<'_> {
    /// Remove the modes the operator does not act on.
    fn project(&mut self, f: &mut [f64]) -> Result<()> {
        for (w, &v) in self.work.iter_mut().zip(f.iter()) {
            *w = C64::new(v, 0.0);
        }
        self.fft.transform(self.work, false)?;
        for (w, &k) in self.work.iter_mut().zip(self.keep) {
            if !k {
                *w = C64::default();
            }
        }
        self.fft.transform(self.work, true)?;
        for (v, w) in f.iter_mut().zip(self.work.iter()) {
            *v = w.re;
        }
        Ok(())
    }

    /// `-div(eps grad phi) + d phi`, projected on the kept modes.
    fn apply(&mut self, d: &[f64], phi: &[f64]) -> Result<Vec<f64>> {
        let n = phi.len();
        for (h, &v) in self.hat.iter_mut().zip(phi) {
            *h = C64::new(v, 0.0);
        }
        self.fft.transform(&mut self.hat, false)?;
        self.accum.fill(C64::default());
        for alpha in 0..3 {
            for i in 0..n {
                self.work[i] = if self.keep[i] {
                    C64::new(0.0, self.g_vecs[i][alpha]) * self.hat[i]
                } else {
                    C64::default()
                };
            }
            self.fft.transform(self.work, true)?;
            for i in 0..n {
                self.work[i] = C64::new(self.eps[i] * self.work[i].re, 0.0);
            }
            self.fft.transform(self.work, false)?;
            // The adjoint of the masked gradient: the divergence takes the same mask.
            for i in 0..n {
                if self.keep[i] {
                    self.accum[i] -= C64::new(0.0, self.g_vecs[i][alpha]) * self.work[i];
                }
            }
        }
        if d.iter().any(|&v| v != 0.0) {
            for i in 0..n {
                self.work[i] = C64::new(d[i] * phi[i], 0.0);
            }
            self.fft.transform(self.work, false)?;
            for i in 0..n {
                self.accum[i] += self.work[i];
            }
        }
        for (a, &k) in self.accum.iter_mut().zip(self.keep) {
            if !k {
                *a = C64::default();
            }
        }
        self.fft.transform(self.accum, true)?;
        Ok(self.accum.iter().map(|z| z.re).collect())
    }

    /// `eps^-1/2 (G^2 + shift)^-1 eps^-1/2 r`, projected on the kept modes.
    fn precondition(&mut self, r: &[f64]) -> Result<Vec<f64>> {
        for i in 0..r.len() {
            self.work[i] = C64::new(self.scale[i] * r[i], 0.0);
        }
        self.fft.transform(self.work, false)?;
        for i in 0..r.len() {
            let denom = self.g2[i] + self.shift;
            self.work[i] = if self.keep[i] && denom > 1e-14 {
                self.work[i] / denom
            } else {
                C64::default()
            };
        }
        self.fft.transform(self.work, true)?;
        let mut z: Vec<f64> = (0..r.len())
            .map(|i| self.scale[i] * self.work[i].re)
            .collect();
        self.project(&mut z)?;
        Ok(z)
    }

    /// Preconditioned conjugate gradients on `(A + d) x = b` from `x`, to `|b - A x| < tol |b|`.
    /// Returns the iterations taken and the final residual norm.
    fn solve(
        &mut self,
        d: &[f64],
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iter: usize,
    ) -> Result<(usize, f64)> {
        let target = tol * norm(b);
        self.solve_to(d, b, x, target, max_iter)
    }

    /// The same, to the absolute residual norm `target`, checked on the true residual
    /// `b - A x` (the recursive one drifts over many iterations): CG restarts from `x` while
    /// the true residual misses the target.
    fn solve_to(
        &mut self,
        d: &[f64],
        b: &[f64],
        x: &mut [f64],
        target: f64,
        max_iter: usize,
    ) -> Result<(usize, f64)> {
        let mut taken = 0;
        loop {
            let (it, _) = self.cg(d, b, x, target, max_iter - taken)?;
            taken += it;
            let ax = self.apply(d, x)?;
            let true_res = norm(&(0..b.len()).map(|i| b[i] - ax[i]).collect::<Vec<f64>>());
            if true_res <= target || taken >= max_iter || it == 0 {
                return Ok((taken, true_res));
            }
        }
    }

    /// One conjugate-gradient run to the recursive residual norm `target`.
    fn cg(
        &mut self,
        d: &[f64],
        b: &[f64],
        x: &mut [f64],
        target: f64,
        max_iter: usize,
    ) -> Result<(usize, f64)> {
        let n = b.len();
        let ax = self.apply(d, x)?;
        let mut r: Vec<f64> = (0..n).map(|i| b[i] - ax[i]).collect();
        let mut res = norm(&r);
        if res <= target {
            return Ok((0, res));
        }
        let mut z = self.precondition(&r)?;
        let mut p = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        for it in 1..=max_iter {
            let ap = self.apply(d, &p)?;
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if !(pap > 0.0) {
                return Ok((it, res));
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            res = norm(&r);
            if res <= target {
                return Ok((it, res));
            }
            z = self.precondition(&r)?;
            let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let beta = rz_new / rz;
            rz = rz_new;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
        }
        Ok((max_iter, res))
    }
}

/// Solve the SCCS Generalized Poisson Equation + Cavitation energy and potentials on `grid`.
///
/// * `rho_elec`: total electron density $n(\mathbf{r}) \ge 0$ on the grid (used for cavity $s[n]$).
/// * `rho_tot`: total charge density $\rho_{\text{elec}}(\mathbf{r}) + \rho_{\text{ion+hats}}(\mathbf{r})$
///   matching the sign convention of `solver::fields::electrostatic_in`.
/// * `phi_vac`: vacuum electrostatic potential (Hartree) already computed by FFT.
/// * `start`: the potential the solve starts from (the last solution), else `phi_vac`.
pub fn solve_solvation(
    grid: &SpatialGrid,
    fft: &mut Fft3,
    model: &SolventModel,
    rho_elec: &[f64],
    rho_tot: &[f64],
    phi_vac: &[f64],
    start: Option<&[f64]>,
) -> Result<SolvationPotentials> {
    model.validate()?;
    let n = grid.index.points();
    let dv = grid.index.dv();
    if rho_elec.len() != n || rho_tot.len() != n || phi_vac.len() != n {
        return Err(invalid("solvation grid size mismatch"));
    }

    let (kappa2, c_au, valence, kbt, pb_mode, ion_scale) = model.effective_electrolyte();
    if (model.eps_static - 1.0).abs() < 1e-12 && model.surface_tension == 0.0 && kappa2 == 0.0 {
        return Ok(SolvationPotentials {
            v_solv: vec![0.0; n],
            phi_solv: phi_vac.to_vec(),
            state: SolvationState::default(),
        });
    }

    let (g_vecs, g2, is_nyquist) = g_vectors(grid);
    let mut work = vec![C64::default(); n];
    let mut accum = vec![C64::default(); n];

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
        let ei = (ln_eps * (1.0 - si)).exp();
        eps[i] = ei;
        deps_dn[i] = -ei * ln_eps * dsi;
    }

    // The conservative form, solved for every solvent:
    //   A phi = -div(eps grad phi) + d phi = 4 pi rho_tot,
    // with `d = eps_0 kappa^2 (1 - s_ion)` for the linear electrolyte, and for the nonlinear one
    // Newton steps on `-div(eps grad phi) + 8 pi z c (1 - s_ion) sinh(z phi / kT) = 4 pi rho_tot`
    // whose Jacobians have the same form. `A` is symmetric positive definite on the kept modes
    // (the gradient is spectral and its adjoint is minus the divergence), so preconditioned
    // conjugate gradients solve it. The divergence has no `G = 0` part, so the cell integral of
    // the equation is `int d phi = 4 pi int rho_tot`: the diffuse ions neutralize the cell exactly,
    // with no correction step. Without an electrolyte the mean of `phi` is free and dropped.
    let inv_four_pi = 1.0 / (4.0 * PI);
    let has_electrolyte = kappa2 > 0.0;
    let keep: Vec<bool> = is_nyquist
        .iter()
        .zip(&g2)
        .map(|(&nyquist, &g)| !nyquist && (has_electrolyte || g > 1e-14))
        .collect();
    let scale: Vec<f64> = eps.iter().map(|&e| 1.0 / e.sqrt()).collect();
    let mut spectral = Conservative {
        fft: &mut *fft,
        g_vecs: &g_vecs,
        g2: &g2,
        keep: &keep,
        eps: &eps,
        scale: &scale,
        shift: kappa2,
        work: &mut work,
        accum: &mut accum,
        hat: vec![C64::default(); n],
    };
    let max_iter = GPE_MAX_ITERATIONS;
    let tol = GPE_TOLERANCE;
    let mut b: Vec<f64> = rho_tot.iter().map(|&r| 4.0 * PI * r).collect();
    spectral.project(&mut b)?;
    let norm_b = norm(&b);
    let linear: Vec<f64> = s_ion
        .iter()
        .map(|&si| {
            if has_electrolyte {
                kappa2_eps0 * (1.0 - si)
            } else {
                0.0
            }
        })
        .collect();
    // Start from the last solution when it is closer to this one than the vacuum potential.
    let mut phi = phi_vac.to_vec();
    spectral.project(&mut phi)?;
    if let Some(start) = start.filter(|s| s.len() == n) {
        let mut warm = start.to_vec();
        spectral.project(&mut warm)?;
        let miss = |spectral: &mut Conservative<'_>, x: &[f64]| -> Result<f64> {
            let ax = spectral.apply(&linear, x)?;
            Ok(norm(&(0..n).map(|i| b[i] - ax[i]).collect::<Vec<f64>>()))
        };
        if miss(&mut spectral, &warm)? < miss(&mut spectral, &phi)? {
            phi = warm;
        }
    }
    let mut iters = 0usize;
    let mut rel_res = 0.0;
    if norm_b > 0.0 {
        let (taken, residual) = spectral.solve(&linear, &b, &mut phi, tol, max_iter)?;
        iters += taken;
        rel_res = residual / norm_b;
        if has_electrolyte && pb_mode == PbMode::Nonlinear && rel_res < tol {
            // Newton from the linear solution (the linearization of `sinh` at `phi = 0`).
            let ions = |phi: &[f64]| -> (Vec<f64>, Vec<f64>) {
                let mut force = vec![0.0; n];
                let mut slope = vec![0.0; n];
                for i in 0..n {
                    let exclude = 1.0 - s_ion[i];
                    let raw = valence * phi[i] / kbt;
                    let (sh, ch, _) = nlpb_sinh_cosh_osm(raw);
                    force[i] = 8.0 * PI * valence * c_au * exclude * sh;
                    slope[i] = 8.0 * PI * valence * valence * c_au / kbt * exclude * ch;
                }
                (force, slope)
            };
            let zero = vec![0.0; n];
            let residual_of = |spectral: &mut Conservative<'_>, phi: &[f64]| -> Result<Vec<f64>> {
                let mut f = ions(phi).0;
                spectral.project(&mut f)?;
                let lap = spectral.apply(&zero, phi)?;
                Ok((0..n).map(|i| lap[i] + f[i] - b[i]).collect())
            };
            let mut f = residual_of(&mut spectral, &phi)?;
            rel_res = norm(&f) / norm_b;
            let mut newton = 0;
            while rel_res >= tol {
                newton += 1;
                if newton > NEWTON_MAX_STEPS || iters > max_iter {
                    break;
                }
                let slope = ions(&phi).1;
                let rhs: Vec<f64> = f.iter().map(|&v| -v).collect();
                let mut step = vec![0.0; n];
                let inner = (1e-3 * norm(&rhs)).max(0.1 * tol * norm_b);
                let (taken, _) = spectral.solve_to(&slope, &rhs, &mut step, inner, max_iter)?;
                iters += taken;
                // Backtracking on the residual norm.
                let start = norm(&f);
                let mut t = 1.0;
                loop {
                    let trial: Vec<f64> = (0..n).map(|i| phi[i] + t * step[i]).collect();
                    let f_trial = residual_of(&mut spectral, &trial)?;
                    if norm(&f_trial) <= (1.0 - 1e-4 * t) * start || t < 1.0 / 64.0 {
                        phi = trial;
                        f = f_trial;
                        break;
                    }
                    t *= 0.5;
                }
                rel_res = norm(&f) / norm_b;
            }
        }
    }

    if !(rel_res < tol) {
        return Err(invalid(format!(
            "the generalized Poisson equation of the solvent did not converge: relative residual \
             {rel_res:.2e} after {iters} conjugate-gradient iterations (tolerance {tol:.0e})"
        )));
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
    // `-1/2 int rho_ion phi`: with `e_ionic`, the part of the free energy that `e_el` does not
    // hold (zero for the linear electrolyte, whose free energy is `1/2 int rho_tot phi` exactly).
    let mut ion_work = 0.0;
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
                    ion_work += -0.5 * rho_ion_i * phi[i] * dv;
                    // `+ eps_0 kappa^2 phi^2 / 8 pi ds/dn`: the density derivative of
                    // `-1/8 pi int eps_0 kappa^2 (1 - s) phi^2` at a stationary `phi`.
                    v_ion[i] = 0.5 * kappa2_eps0 * inv_four_pi * phi[i] * phi[i] * ds_ion_dn[i];
                }
                PbMode::Nonlinear => {
                    let raw = valence * phi[i] / kbt;
                    let (sh, _, osm_dimless) = nlpb_sinh_cosh_osm(raw);
                    let rho_ion_i = -2.0 * valence * c_au * exclude * sh;
                    diffuse_ionic_charge -= rho_ion_i * dv;
                    let delta_osm = 2.0 * c_au * kbt * osm_dimless;
                    e_ionic += exclude * delta_osm * dv;
                    ion_work += -0.5 * rho_ion_i * phi[i] * dv;
                    // `+ osm ds/dn`, the derivative of `-int (1 - s) osm`.
                    v_ion[i] = delta_osm * ds_ion_dn[i];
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

    // Cavitation energy E_cav = tau * \int (sqrt(|grad s|^2 + r) - sqrt(r)) dr and its density
    // derivative V_cav = -tau * div(grad s / sqrt(|grad s|^2 + r)) * ds/dn, with the same
    // regularization `r = 1e-4` in both (the energy took the plain |grad s| until 2026-12-14, and
    // its density derivative was then 3 percent from this potential). The reported surface area
    // stays the plain \int |grad s| dr.
    let mut e_cav = 0.0;
    let mut regularized_area = 0.0;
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
            regularized_area += (reg - 1e-2) * dv;
            for alpha in 0..3 {
                unit_grad[alpha][i] = grad_s[alpha][i] / reg;
            }
        }
        e_cav = model.surface_tension * regularized_area;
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
            e_total: e_el + e_cav + (ion_work - e_ionic),
            diffuse_ionic_charge,
            surface_area,
            bulk_potential_plateau,
            gpe_iterations: iters,
            residual: rel_res,
        },
    })
}

/// Solve the cusp-free **Reaction-Field SCCS-GPE** for an all-electron (`NAO`) system:
///
/// Decomposes $\phi_{\text{solv}} = \phi_{\text{vac}} + \phi_{\text{pol}}$, where $\phi_{\text{vac}}$
/// is the exact all-electron vacuum electrostatic potential ($V_H + V_{\text{nuc}}$) and
/// $\nabla\phi_{\text{vac}}$ is its analytic gradient. Because $n(\mathbf{r}) \gg \rho_{\max}$ near
/// every nucleus, $\epsilon(\mathbf{r}) - 1 \equiv 0$ and $1 - s_{\text{ion}}(\mathbf{r}) \equiv 0$
/// around all nuclear cusps, so the reaction-field equation
/// ```text
/// -\nabla\cdot[\epsilon\nabla\phi_{\text{pol}}] + 4\pi (1 - s_{\text{ion}}) f_{\text{ion}}(\phi_{\text{vac}} + \phi_{\text{pol}})
///     = \nabla\cdot[(\epsilon - 1)\nabla\phi_{\text{vac}}] + 4\pi Q_{\text{tot}} / \Omega
/// ```
/// is completely smooth and solves accurately on a modest Cartesian grid without touching nuclear
/// cusps.
///
/// * `rho_elec`: all-electron density $n(\mathbf{r}) \ge 0$ on `grid`.
/// * `phi_vac`: vacuum potential $V_H + V_{\text{nuc}}$ at grid points (only read where $s_{\text{ion}} < 1$).
/// * `grad_phi_vac`: analytic gradient $\nabla\phi_{\text{vac}}$ at grid points (only read where $\epsilon > 1$).
/// * `net_charge`: $N_e - \sum_A Z_A$ (electron-positive convention, i.e., `-formal_charge`).
/// * `start_phi_pol`: optional warm-start polarization potential from the previous SCF iteration.
/// * `tolerance`: the relative residual the reaction field is solved to (`REACTION_TOLERANCE`
///   in an SCF).
#[allow(clippy::too_many_arguments)]
pub fn solve_solvation_reaction_field(
    grid: &SpatialGrid,
    fft: &mut Fft3,
    model: &SolventModel,
    rho_elec: &[f64],
    phi_vac: &[f64],
    grad_phi_vac: &[Vec<f64>; 3],
    net_charge: f64,
    start_phi_pol: Option<&[f64]>,
    tolerance: f64,
) -> Result<ReactionFieldResult> {
    model.validate()?;
    let n = grid.index.points();
    let dv = grid.index.dv();
    let volume = dv * n as f64;
    if rho_elec.len() != n
        || phi_vac.len() != n
        || grad_phi_vac[0].len() != n
        || grad_phi_vac[1].len() != n
        || grad_phi_vac[2].len() != n
    {
        return Err(invalid("reaction-field solvation grid size mismatch"));
    }

    let (kappa2, c_au, valence, kbt, pb_mode, ion_scale) = model.effective_electrolyte();
    if (model.eps_static - 1.0).abs() < 1e-12 && model.surface_tension == 0.0 && kappa2 == 0.0 {
        return Ok(ReactionFieldResult {
            v_cav: vec![0.0; n],
            v_solv: vec![0.0; n],
            phi_pol: vec![0.0; n],
            grad_phi_pol: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            continuum_virial: [[0.0; 3]; 3],
            state: SolvationState::default(),
        });
    }

    let (g_vecs, g2, is_nyquist) = g_vectors(grid);
    let mut work = vec![C64::default(); n];
    let mut accum = vec![C64::default(); n];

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
        let ei = (ln_eps * (1.0 - si)).exp();
        eps[i] = ei;
        deps_dn[i] = -ei * ln_eps * dsi;
    }

    // Build smooth RHS: div[(eps - 1) grad phi_vac] + 4 pi (net_charge / volume)
    let mut d_vac = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for i in 0..n {
        let em1 = eps[i] - 1.0;
        if em1 > 0.0 {
            for a in 0..3 {
                d_vac[a][i] = em1 * grad_phi_vac[a][i];
            }
        }
    }
    let mut rhs_div =
        spectral_divergence(fft, &g_vecs, &is_nyquist, &d_vac, &mut work, &mut accum)?;
    let has_electrolyte = kappa2 > 0.0;
    let mean_term = if has_electrolyte {
        4.0 * PI * net_charge / volume
    } else {
        0.0
    };
    for i in 0..n {
        rhs_div[i] += mean_term;
    }

    let keep: Vec<bool> = is_nyquist
        .iter()
        .zip(&g2)
        .map(|(&nyquist, &g)| !nyquist && (has_electrolyte || g > 1e-14))
        .collect();
    let scale: Vec<f64> = eps.iter().map(|&e| 1.0 / e.sqrt()).collect();
    let mut spectral = Conservative {
        fft: &mut *fft,
        g_vecs: &g_vecs,
        g2: &g2,
        keep: &keep,
        eps: &eps,
        scale: &scale,
        shift: kappa2,
        work: &mut work,
        accum: &mut accum,
        hat: vec![C64::default(); n],
    };

    // Linearized RHS: b_lin = div[(eps-1) grad phi_vac] + 4 pi Q/V - kappa2_eps0 (1 - s_ion) phi_vac
    let mut b_lin = rhs_div.clone();
    if has_electrolyte {
        for i in 0..n {
            let ex = 1.0 - s_ion[i];
            if ex > 0.0 {
                b_lin[i] -= kappa2_eps0 * ex * phi_vac[i];
            }
        }
    }
    spectral.project(&mut b_lin)?;
    let mut rhs_base = rhs_div;
    spectral.project(&mut rhs_base)?;
    let norm_b = norm(&b_lin).max(norm(&rhs_base));

    let linear: Vec<f64> = s_ion
        .iter()
        .map(|&si| {
            if has_electrolyte {
                kappa2_eps0 * (1.0 - si)
            } else {
                0.0
            }
        })
        .collect();

    let mut phi_pol = vec![0.0; n];
    if let Some(start) = start_phi_pol.filter(|s| s.len() == n) {
        let mut warm = start.to_vec();
        spectral.project(&mut warm)?;
        let ax = spectral.apply(&linear, &warm)?;
        let res_warm = norm(&(0..n).map(|i| b_lin[i] - ax[i]).collect::<Vec<f64>>());
        if res_warm < norm(&b_lin) {
            phi_pol = warm;
        }
    }

    let max_iter = GPE_MAX_ITERATIONS;
    let tol = tolerance;
    let mut iters = 0usize;
    let mut rel_res = 0.0;
    if norm_b > 1e-16 {
        let (taken, residual) = spectral.solve(&linear, &b_lin, &mut phi_pol, tol, max_iter)?;
        iters += taken;
        rel_res = residual / norm_b;
        if has_electrolyte && pb_mode == PbMode::Nonlinear && rel_res < tol {
            let ions = |pp: &[f64]| -> (Vec<f64>, Vec<f64>) {
                let mut force = vec![0.0; n];
                let mut slope = vec![0.0; n];
                for i in 0..n {
                    let exclude = 1.0 - s_ion[i];
                    if exclude > 0.0 {
                        let phi_tot = phi_vac[i] + pp[i];
                        let raw = valence * phi_tot / kbt;
                        let (sh, ch, _) = nlpb_sinh_cosh_osm(raw);
                        force[i] = 8.0 * PI * valence * c_au * exclude * sh;
                        slope[i] = 8.0 * PI * valence * valence * c_au / kbt * exclude * ch;
                    }
                }
                (force, slope)
            };
            let zero = vec![0.0; n];
            let residual_of = |spectral: &mut Conservative<'_>, pp: &[f64]| -> Result<Vec<f64>> {
                let mut f = ions(pp).0;
                spectral.project(&mut f)?;
                let lap = spectral.apply(&zero, pp)?;
                Ok((0..n).map(|i| lap[i] + f[i] - rhs_base[i]).collect())
            };
            let mut f = residual_of(&mut spectral, &phi_pol)?;
            rel_res = norm(&f) / norm_b;
            let mut newton = 0;
            while rel_res >= tol {
                newton += 1;
                if newton > NEWTON_MAX_STEPS || iters > max_iter {
                    break;
                }
                let slope = ions(&phi_pol).1;
                let rhs: Vec<f64> = f.iter().map(|&v| -v).collect();
                let mut step = vec![0.0; n];
                let inner = (1e-3 * norm(&rhs)).max(0.1 * tol * norm_b);
                let (taken, _) = spectral.solve_to(&slope, &rhs, &mut step, inner, max_iter)?;
                iters += taken;
                let start_norm = norm(&f);
                let mut t = 1.0;
                loop {
                    let trial: Vec<f64> = (0..n).map(|i| phi_pol[i] + t * step[i]).collect();
                    let f_trial = residual_of(&mut spectral, &trial)?;
                    if norm(&f_trial) <= (1.0 - 1e-4 * t) * start_norm || t < 1.0 / 64.0 {
                        phi_pol = trial;
                        f = f_trial;
                        break;
                    }
                    t *= 0.5;
                }
                rel_res = norm(&f) / norm_b;
            }
        }
    }

    if !(rel_res < tol) {
        return Err(invalid(format!(
            "the reaction-field generalized Poisson equation did not converge: relative residual \
             {rel_res:.2e} after {iters} iterations (tolerance {tol:.0e})"
        )));
    }

    // Align bulk solvent potential plateau to zero when kappa == 0 (pure dielectric).
    let mut bulk_sum = 0.0;
    let mut bulk_weight = 0.0;
    // The mean over the solvent, weighted by its fraction `1 - s`: a set of bulk points cut at
    // a threshold would change in steps as the atoms move.
    for i in 0..n {
        let weight = 1.0 - s[i];
        bulk_sum += weight * (phi_vac[i] + phi_pol[i]);
        bulk_weight += weight;
    }
    let bulk_potential_plateau = if bulk_weight > 0.0 {
        bulk_sum / bulk_weight
    } else {
        0.0
    };
    if kappa2_eps0 == 0.0 && bulk_weight > 0.0 {
        for p in &mut phi_pol {
            *p -= bulk_potential_plateau;
        }
    }

    // Spectral gradient of phi_pol (smooth everywhere!)
    let grad_phi_pol = spectral_gradient(fft, &g_vecs, &is_nyquist, &phi_pol, &mut work)?;

    // Green's identity gives exact cusp-free electrostatic energy on the Cartesian grid:
    //   E_el = -1/(8 pi) int (eps - 1) grad(phi_vac) . grad(phi_solv) dr - 1/2 int rho_ion phi_vac dr
    // (Note: caller may also evaluate 1/2 int_atom n phi_pol - 1/2 sum Z_A phi_pol(R_A) for exact
    //  atom-centered variational parity; both match to grid precision.)
    let inv_four_pi = 1.0 / (4.0 * PI);
    let mut e_el = 0.0;
    let mut e_ionic = 0.0;
    let mut ion_work = 0.0;
    let mut diffuse_ionic_charge = 0.0;
    let mut v_eps = vec![0.0; n];
    let mut v_ion = vec![0.0; n];
    let mut continuum_virial = [[0.0f64; 3]; 3];

    for i in 0..n {
        let em1 = eps[i] - 1.0;
        let ex = 1.0 - s_ion[i];
        let g_tot = [
            grad_phi_vac[0][i] + grad_phi_pol[0][i],
            grad_phi_vac[1][i] + grad_phi_pol[1][i],
            grad_phi_vac[2][i] + grad_phi_pol[2][i],
        ];
        if em1 > 0.0 || deps_dn[i] != 0.0 {
            let dot_vac_tot = grad_phi_vac[0][i] * g_tot[0]
                + grad_phi_vac[1][i] * g_tot[1]
                + grad_phi_vac[2][i] * g_tot[2];
            let g2_tot = g_tot[0] * g_tot[0] + g_tot[1] * g_tot[1] + g_tot[2] * g_tot[2];
            let g2_vac = grad_phi_vac[0][i].powi(2)
                + grad_phi_vac[1][i].powi(2)
                + grad_phi_vac[2][i].powi(2);
            e_el += -(1.0 / (8.0 * PI)) * em1 * dot_vac_tot * dv;
            v_eps[i] = -(1.0 / (8.0 * PI)) * g2_tot * deps_dn[i];
            // Dielectric Maxwell stress contribution:
            // d/d eps_ab [ -1/(8 pi) int (eps |grad phi_solv|^2 - |grad phi_vac|^2) dr ]
            let isotropic = -(1.0 / (8.0 * PI)) * (eps[i] * g2_tot - g2_vac) * dv;
            for a in 0..3 {
                continuum_virial[a][a] += isotropic;
                for b in 0..3 {
                    continuum_virial[a][b] += (1.0 / (4.0 * PI))
                        * (eps[i] * g_tot[a] * g_tot[b] - grad_phi_vac[a][i] * grad_phi_vac[b][i])
                        * dv;
                }
            }
        }
        if has_electrolyte && ex > 0.0 {
            let phi_tot = phi_vac[i] + phi_pol[i];
            match pb_mode {
                PbMode::Linear => {
                    let rho_ion_i = -kappa2_eps0 * inv_four_pi * ex * phi_tot;
                    diffuse_ionic_charge -= rho_ion_i * dv;
                    let osm = 0.5 * kappa2_eps0 * inv_four_pi * phi_tot * phi_tot;
                    e_ionic += ex * osm * dv;
                    ion_work += -0.5 * rho_ion_i * phi_tot * dv;
                    e_el += 0.5 * rho_ion_i * phi_vac[i] * dv;
                    v_ion[i] = osm * ds_ion_dn[i];
                    for a in 0..3 {
                        continuum_virial[a][a] -= ex * osm * dv;
                    }
                }
                PbMode::Nonlinear => {
                    let raw = valence * phi_tot / kbt;
                    let (sh, _, osm_dimless) = nlpb_sinh_cosh_osm(raw);
                    let rho_ion_i = -2.0 * valence * c_au * ex * sh;
                    diffuse_ionic_charge -= rho_ion_i * dv;
                    let delta_osm = 2.0 * c_au * kbt * osm_dimless;
                    e_ionic += ex * delta_osm * dv;
                    ion_work += -0.5 * rho_ion_i * phi_tot * dv;
                    e_el += 0.5 * rho_ion_i * phi_vac[i] * dv;
                    v_ion[i] = delta_osm * ds_ion_dn[i];
                    for a in 0..3 {
                        continuum_virial[a][a] -= ex * delta_osm * dv;
                    }
                }
            }
        }
    }

    // Cavitation energy E_cav = tau * \int (sqrt(|grad s|^2 + 1e-4) - 1e-2) dr and virial.
    let mut e_cav = 0.0;
    let mut regularized_area = 0.0;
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
            regularized_area += (reg - 1e-2) * dv;
            for alpha in 0..3 {
                unit_grad[alpha][i] = grad_s[alpha][i] / reg;
            }
            // Cavitation stress: d/d eps_ab [ tau int (sqrt(|grad s|^2 + r) - sqrt(r)) dr ]
            let iso = model.surface_tension * (reg - 1e-2) * dv;
            for a in 0..3 {
                continuum_virial[a][a] += iso;
                for b in 0..3 {
                    continuum_virial[a][b] -=
                        model.surface_tension * grad_s[a][i] * grad_s[b][i] / reg * dv;
                }
            }
        }
        e_cav = model.surface_tension * regularized_area;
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

    Ok(ReactionFieldResult {
        v_cav,
        v_solv,
        phi_pol,
        grad_phi_pol,
        continuum_virial,
        state: SolvationState {
            e_electrostatic: e_el,
            e_cavitation: e_cav,
            e_ionic,
            e_total: e_el + e_cav + (ion_work - e_ionic),
            diffuse_ionic_charge,
            surface_area,
            bulk_potential_plateau,
            gpe_iterations: iters,
            residual: rel_res,
        },
    })
}

/// The derivatives of a discrete solvation energy with respect to what the reaction-field solve
/// takes: the electron density and the vacuum potential and its gradient at the box points, and
/// the net charge of the cell.
pub struct ReactionFieldAdjoint {
    pub density: Vec<f64>,
    pub phi_vac: Vec<f64>,
    pub grad_phi_vac: [Vec<f64>; 3],
    pub net_charge: f64,
    /// The derivative with respect to a homogeneous strain of the box, at fixed values at its
    /// points (spectral derivatives, the volume element and the mean charge).
    pub virial: [[f64; 3]; 3],
}

/// The exact derivative of the solvation energy `E(phi_pol) + E_cav + (ion work - ionic energy)`
/// of [`solve_solvation_reaction_field`], whose electrostatic part is any function of the
/// polarization potential with the derivative `dphi` at the box points: the adjoint of the
/// discrete reaction-field equation (one solve of the symmetric operator), of the plateau
/// alignment and of the ion terms. `solved` is the result of the forward solve.
#[allow(clippy::too_many_arguments)]
pub fn reaction_field_adjoint(
    grid: &SpatialGrid,
    fft: &mut Fft3,
    model: &SolventModel,
    rho_elec: &[f64],
    phi_vac: &[f64],
    grad_phi_vac: &[Vec<f64>; 3],
    solved: &ReactionFieldResult,
    net_charge: f64,
    dphi: &[f64],
    tolerance: f64,
) -> Result<ReactionFieldAdjoint> {
    let n = grid.index.points();
    let dv = grid.index.dv();
    let volume = dv * n as f64;
    let zero = || ReactionFieldAdjoint {
        density: vec![0.0; n],
        phi_vac: vec![0.0; n],
        grad_phi_vac: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
        net_charge: 0.0,
        virial: [[0.0; 3]; 3],
    };
    let (kappa2, c_au, valence, kbt, pb_mode, ion_scale) = model.effective_electrolyte();
    let mut out = zero();
    if (model.eps_static - 1.0).abs() < 1e-12 && model.surface_tension == 0.0 && kappa2 == 0.0 {
        return Ok(out);
    }
    let (g_vecs, g2, is_nyquist) = g_vectors(grid);
    let mut work = vec![C64::default(); n];
    let mut accum = vec![C64::default(); n];
    let has_electrolyte = kappa2 > 0.0;
    let kappa2_eps0 = model.eps_static * kappa2;
    let ln_eps = model.eps_static.ln();
    let mut eps = vec![1.0; n];
    let mut deps = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut ds = vec![0.0; n];
    let mut s_ion = vec![0.0; n];
    let mut ds_ion = vec![0.0; n];
    for i in 0..n {
        let (si, dsi) = sccs_switch(rho_elec[i], model.rho_min, model.rho_max);
        s[i] = si;
        ds[i] = dsi;
        let (sion, dsion) = if has_electrolyte {
            sccs_switch(
                rho_elec[i],
                model.rho_min * ion_scale,
                model.rho_max * ion_scale,
            )
        } else {
            (si, dsi)
        };
        s_ion[i] = sion;
        ds_ion[i] = dsion;
        eps[i] = (ln_eps * (1.0 - si)).exp();
        deps[i] = -eps[i] * ln_eps * dsi;
        out.density[i] = solved.v_cav[i] * dv;
    }
    let mut a = dphi.to_vec();
    // The ion work minus the ionic energy (zero for the linear electrolyte) and its slopes.
    let nonlinear = has_electrolyte && pb_mode == PbMode::Nonlinear;
    if nonlinear {
        for i in 0..n {
            let ex = 1.0 - s_ion[i];
            if ex <= 0.0 {
                continue;
            }
            let phi_tot = phi_vac[i] + solved.phi_pol[i];
            let (sh, ch, osm) = nlpb_sinh_cosh_osm(valence * phi_tot / kbt);
            let slope = ex * c_au * valence * (valence * phi_tot * ch / kbt - sh) * dv;
            a[i] += slope;
            out.phi_vac[i] += slope;
            out.density[i] -= ds_ion[i] * c_au * (valence * sh * phi_tot - 2.0 * kbt * osm) * dv;
            // The ion terms carry the volume element.
            let energy = ex * c_au * (valence * sh * phi_tot - 2.0 * kbt * osm) * dv;
            for k in 0..3 {
                out.virial[k][k] += energy;
            }
        }
    }
    // The plateau alignment of a pure dielectric: phi = phi0 - mean_bulk(phi_vac + phi0).
    if kappa2_eps0 == 0.0 {
        let bulk_weight: f64 = s.iter().map(|s| 1.0 - s).sum();
        if bulk_weight > 0.0 {
            let share = a.iter().sum::<f64>() / bulk_weight;
            for i in 0..n {
                let weight = 1.0 - s[i];
                a[i] -= weight * share;
                out.phi_vac[i] -= weight * share;
                // The weight moves with the density (`ds_i` is the slope of `s`).
                out.density[i] += share * ds[i] * (phi_vac[i] + solved.phi_pol[i]);
            }
        }
    }
    let keep: Vec<bool> = is_nyquist
        .iter()
        .zip(&g2)
        .map(|(&nyquist, &g)| !nyquist && (has_electrolyte || g > 1e-14))
        .collect();
    let scale: Vec<f64> = eps.iter().map(|&e| 1.0 / e.sqrt()).collect();
    let d: Vec<f64> = (0..n)
        .map(|i| {
            if !has_electrolyte {
                0.0
            } else if nonlinear {
                let exclude = 1.0 - s_ion[i];
                if exclude > 0.0 {
                    let phi_tot = phi_vac[i] + solved.phi_pol[i];
                    let (_, ch, _) = nlpb_sinh_cosh_osm(valence * phi_tot / kbt);
                    8.0 * PI * valence * valence * c_au / kbt * exclude * ch
                } else {
                    0.0
                }
            } else {
                kappa2_eps0 * (1.0 - s_ion[i])
            }
        })
        .collect();
    let mut spectral = Conservative {
        fft: &mut *fft,
        g_vecs: &g_vecs,
        g2: &g2,
        keep: &keep,
        eps: &eps,
        scale: &scale,
        shift: kappa2,
        work: &mut work,
        accum: &mut accum,
        hat: vec![C64::default(); n],
    };
    spectral.project(&mut a)?;
    let mut lambda = vec![0.0; n];
    let norm_a = norm(&a);
    if norm_a > 1e-16 {
        let (iters, residual) =
            spectral.solve(&d, &a, &mut lambda, tolerance, GPE_MAX_ITERATIONS)?;
        if !(residual <= tolerance * norm_a) {
            return Err(invalid(format!(
                "the adjoint of the reaction field did not converge: relative residual {:.2e} \
                 after {iters} iterations",
                residual / norm_a
            )));
        }
    }
    let grad = spectral_gradient(fft, &g_vecs, &is_nyquist, &lambda, &mut work)?;
    for i in 0..n {
        let mut dot = 0.0;
        for k in 0..3 {
            let total = grad_phi_vac[k][i] + solved.grad_phi_pol[k][i];
            dot += grad[k][i] * total;
            out.grad_phi_vac[k][i] = -(eps[i] - 1.0) * grad[k][i];
        }
        out.density[i] -= deps[i] * dot;
    }
    if has_electrolyte {
        for i in 0..n {
            let exclude = 1.0 - s_ion[i];
            let phi_tot = phi_vac[i] + solved.phi_pol[i];
            if nonlinear {
                if exclude > 0.0 {
                    let (sh, _, _) = nlpb_sinh_cosh_osm(valence * phi_tot / kbt);
                    out.phi_vac[i] -= lambda[i] * d[i];
                    out.density[i] += lambda[i] * ds_ion[i] * 8.0 * PI * valence * c_au * sh;
                }
            } else {
                out.phi_vac[i] -= kappa2_eps0 * exclude.max(0.0) * lambda[i];
                out.density[i] += kappa2_eps0 * ds_ion[i] * phi_tot * lambda[i];
            }
        }
        out.net_charge = 4.0 * PI * lambda.iter().sum::<f64>() / volume;
        for k in 0..3 {
            out.virial[k][k] -= out.net_charge * net_charge;
        }
    }
    // The spectral derivatives of the potential and of the adjoint strain with the box.
    for i in 0..n {
        for a in 0..3 {
            for b in 0..3 {
                out.virial[a][b] += (eps[i] - 1.0) * grad[a][i] * grad_phi_vac[b][i]
                    + eps[i]
                        * (grad[a][i] * solved.grad_phi_pol[b][i]
                            + solved.grad_phi_pol[a][i] * grad[b][i]);
            }
        }
    }
    // The cavitation energy: the volume element and the gradient of the cavity function.
    if model.surface_tension > 0.0 {
        let grad_s = spectral_gradient(fft, &g_vecs, &is_nyquist, &s, &mut work)?;
        for i in 0..n {
            let norm2: f64 = (0..3).map(|k| grad_s[k][i].powi(2)).sum();
            let reg = (norm2 + 1e-4).sqrt();
            let iso = model.surface_tension * (reg - 1e-2) * dv;
            for a in 0..3 {
                out.virial[a][a] += iso;
                for b in 0..3 {
                    out.virial[a][b] -=
                        model.surface_tension * grad_s[a][i] * grad_s[b][i] / reg * dv;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpe_point_charge_born_limit_and_cavity_presets() {
        let water = SolventModel::preset("water").unwrap();
        assert!((water.eps_static - 78.36).abs() < 1e-6);
        assert!((water.eps_optical - 1.776).abs() < 1e-6);
        assert!(water.onsager_cavity_factor(SolventOpticalMode::Nonequilibrium) > 1.0);
        assert_eq!(water.onsager_cavity_factor(SolventOpticalMode::GsOnly), 1.0);
        assert!(
            water.onsager_cavity_factor(SolventOpticalMode::Equilibrium)
                > water.onsager_cavity_factor(SolventOpticalMode::Nonequilibrium)
        );

        // Check SCCS switching limits and smoothness.
        assert_eq!(sccs_switch(1e-5, 1e-4, 5e-3).0, 0.0);
        assert_eq!(sccs_switch(1e-2, 1e-4, 5e-3).0, 1.0);
        let (s_mid, ds_mid) = sccs_switch(1e-3, 1e-4, 5e-3);
        assert!(s_mid > 0.0 && s_mid < 1.0 && ds_mid > 0.0);
    }

    /// A solvent named in the object form is a preset like the string form: a name that is none
    /// raises (it became water until 2026-12-14).
    #[test]
    fn an_unknown_solvent_name_is_refused_in_either_form() {
        use crate::setup::parse::parse_solvent_json;
        for raw in [
            serde_json::json!({"solvent": "wter"}),
            serde_json::json!({"solvent": {"name": "wter", "eps_static": 70.0}}),
        ] {
            let Err(error) = parse_solvent_json(&raw) else {
                panic!("no preset is called wter");
            };
            assert!(
                error.to_string().contains("unknown solvent preset"),
                "{error}"
            );
        }
        let named = parse_solvent_json(&serde_json::json!({"solvent": {"name": "ethanol"}}));
        assert_eq!(named.unwrap().unwrap().name, "ethanol");
    }

    /// A Gaussian electron cloud of 8 electrons in a 12 Bohr cubic cell (24^3 points) inside the
    /// cavity it defines, with a fixed dipole (Gaussians of `+-charge`, 2 Bohr apart along z):
    /// its field reaches the cavity edge, where the energy depends on the density.
    fn cloud(charge: f64) -> (SpatialGrid, Vec<f64>, Vec<f64>) {
        let (m, h) = (24usize, 0.5);
        let grid =
            SpatialGrid::new([m; 3], [0.; 3], [h, 0., 0., 0., h, 0., 0., 0., h], true).unwrap();
        let gauss = |alpha: f64, r2: f64| (alpha / PI).powf(1.5) * (-alpha * r2).exp();
        let (mut n, mut rho) = (vec![0.0; m * m * m], vec![0.0; m * m * m]);
        for i in 0..m {
            for j in 0..m {
                for k in 0..m {
                    let d = |a: usize| a as f64 * h - 6.0;
                    let r2 = d(i).powi(2) + d(j).powi(2) + d(k).powi(2);
                    let at = |z: f64| d(i).powi(2) + d(j).powi(2) + (d(k) - z).powi(2);
                    let idx = (i * m + j) * m + k;
                    n[idx] = 8.0 * gauss(0.5, r2);
                    rho[idx] = charge * (gauss(1.0, at(1.0)) - gauss(1.0, at(-1.0)));
                }
            }
        }
        (grid, n, rho)
    }

    /// The solvation energy and the cavity part `v_solv - phi_pol` of its potential at the
    /// electron density `n`, the fixed charge `rho` and its vacuum potential.
    fn energy_and_cavity_potential(
        grid: &SpatialGrid,
        model: &SolventModel,
        n: &[f64],
        rho: &[f64],
    ) -> (f64, Vec<f64>, Vec<f64>, SolvationState) {
        let ctx = mandacaru_math::Context::new(Some(1), 1 << 28).unwrap();
        let mut fft = Fft3::new(&ctx, grid.index.shape()).unwrap();
        let (_, g2, _) = g_vectors(grid);
        let mut work: Vec<C64> = rho.iter().map(|&v| C64::new(v, 0.0)).collect();
        fft.transform(&mut work, false).unwrap();
        for (w, g) in work.iter_mut().zip(&g2) {
            *w = if *g > 1e-14 {
                *w * (4.0 * PI / g)
            } else {
                C64::default()
            };
        }
        fft.transform(&mut work, true).unwrap();
        let phi_vac: Vec<f64> = work.iter().map(|z| z.re).collect();
        let out = solve_solvation(grid, &mut fft, model, n, rho, &phi_vac, None).unwrap();
        let polarization: Vec<f64> = (0..n.len()).map(|i| out.phi_solv[i] - phi_vac[i]).collect();
        let cavity = (0..n.len())
            .map(|i| out.v_solv[i] - polarization[i])
            .collect();
        (out.state.e_total, cavity, polarization, out.state)
    }

    /// The density derivative of the solvation energy at a fixed charge is the cavity part of the
    /// solvation potential: `dE/dl` of `E[(1 + l) n]` against `int (v_solv - phi_pol) n`, for the
    /// pure dielectric and for the linear and nonlinear electrolytes (whose ionic term was the
    /// negative of this derivative until 2026-12-14).
    #[test]
    fn the_cavity_potential_is_the_density_derivative_of_the_solvation_energy() {
        let dv = cloud(0.0).0.index.dv();
        // A weak dielectric, whose fixed point the solver reaches to the rounding (at eps_0 = 78
        // its slow contraction leaves the potential further from the fixed point than the
        // cavity derivative moves the energy).
        let water = SolventModel {
            surface_tension: 0.0,
            eps_static: 2.0,
            ..SolventModel::preset("water").unwrap()
        };
        let electrolyte = |pb_mode| ElectrolyteConfig {
            pb_mode,
            ..ElectrolyteConfig::new(0.5)
        };
        // At 4e-2 e the potential reaches `z phi / kT` of order one, where the nonlinear free
        // energy leaves `1/2 int rho_tot phi` (without its remainder the charge derivative below
        // missed by 2 percent).
        let linear = water.clone().with_electrolyte(electrolyte(PbMode::Linear));
        let nonlinear = water
            .clone()
            .with_electrolyte(electrolyte(PbMode::Nonlinear));
        // The dielectric and electrolyte terms agree to 1 to 2 percent: the solver writes
        // `-div(eps grad phi)` as `eps (-lap phi - grad ln eps . grad phi)`, which the grid
        // keeps only to its resolution. The cavitation term is exact to the rounding.
        let cases = [
            ("dielectric", 1e-3, 2.5e-2, water.clone()),
            ("linear", 1e-3, 2.5e-2, linear),
            ("nonlinear", 1e-3, 2.5e-2, nonlinear.clone()),
            ("strong nonlinear", 4e-2, 2.5e-2, nonlinear),
            (
                "cavitation",
                1e-3,
                1e-4,
                SolventModel {
                    eps_static: 2.0,
                    ..SolventModel::preset("water").unwrap()
                },
            ),
        ];
        for (name, charge, tolerance, model) in cases {
            let (grid, n, rho) = cloud(charge);
            let (_, v, polarization, state) = energy_and_cavity_potential(&grid, &model, &n, &rho);
            assert!(
                state.residual < 1e-7,
                "{name}: GPE residual {:.2e}",
                state.residual
            );
            let slope: f64 = v.iter().zip(&n).map(|(a, b)| a * b * dv).sum();
            let at = |x: f64| {
                let scaled: Vec<f64> = n.iter().map(|v| v * (1.0 + x)).collect();
                energy_and_cavity_potential(&grid, &model, &scaled, &rho).0
            };
            let central = |l: f64| (at(l) - at(-l)) / (2.0 * l);
            let difference = central(1e-2);
            println!(
                "SOLVATION {name}: analytic {slope:.6e} difference {difference:.6e} (3e-2: {:.6e}, \
                 3e-3: {:.6e})",
                central(3e-2),
                central(3e-3)
            );
            assert!(
                (slope - difference).abs() < tolerance * difference.abs().max(1e-12),
                "{name}: analytic {slope:.6e} against difference {difference:.6e}"
            );
            // The charge derivative at a fixed density is the polarization potential: it holds
            // only for the stationary free energy (for the nonlinear electrolyte, `1/2 int rho
            // phi` plus `-1/2 int rho_ion phi - int (1 - s) osm`).
            let pull: f64 = polarization.iter().zip(&rho).map(|(a, b)| a * b * dv).sum();
            let charged = |x: f64| {
                let scaled: Vec<f64> = rho.iter().map(|v| v * (1.0 + x)).collect();
                energy_and_cavity_potential(&grid, &model, &n, &scaled).0
            };
            let push = (charged(1e-2) - charged(-1e-2)) / 2e-2;
            println!("SOLVATION {name} charge: analytic {pull:.6e} difference {push:.6e}");
            assert!(
                (pull - push).abs() < 2e-3 * push.abs(),
                "{name} charge: analytic {pull:.6e} against difference {push:.6e}"
            );
        }
    }
}
