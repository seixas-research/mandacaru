//! Constant-potential Grand-Canonical DFT (GC-DFT) electrochemical driver.
//!
//! Solves for the self-consistent fractional electron count $N_e$ at fixed electrochemical
//! potential $U$ (vs. SHE or vacuum) coupled to the Poisson–Boltzmann electrolyte in
//! [`crate::solvation`], yielding the Grand Potential $\Omega(U) = E_{\text{tot}}(N_e) - \mu_e (N_e - N_e^0)$,
//! excess surface charge $q(U)$, Potential of Zero Charge ($U_{\text{PZC}}$), and differential
//! capacitance $C_d = \partial q / \partial U$.

use crate::{
    invalid,
    solver::{scalar::Scf, Options, PeriodicResult},
    Crystal,
};
use mandacaru_math::{archive::Scalar, Result};
use num_complex::Complex;

const HA_TO_EV: f64 = 27.211_386_245_988;
const BOHR_TO_CM: f64 = 5.291_772_109_03e-9;
/// Convert charge in $e$ per Bohr$^2$ to $\mu\text{C/cm}^2$.
const E_PER_BOHR2_TO_UC_CM2: f64 = 1.602_176_634e-13 / (BOHR_TO_CM * BOHR_TO_CM);

/// Reference scale for the target electrode potential.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PotentialReference {
    /// Standard Hydrogen Electrode (SHE), using `she_reference` (default 4.44 V vs. vacuum).
    #[default]
    She,
    /// Absolute vacuum / bulk-electrolyte work function $\Phi = \phi_{\text{bulk}} - \varepsilon_F$.
    Vacuum,
}

impl PotentialReference {
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "she" => Ok(Self::She),
            "vacuum" | "vac" | "abs" => Ok(Self::Vacuum),
            other => Err(invalid(format!(
                "unknown potential_ref {other:?}; expected 'SHE' or 'vacuum'"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::She => "SHE",
            Self::Vacuum => "vacuum",
        }
    }
}

/// Configuration for constant-potential Grand-Canonical DFT (GC-DFT).
#[derive(Clone, Debug)]
pub struct ElectrochemistryConfig {
    /// Target electrode potential $U$ (Volts, vs. `potential_ref`).
    pub target_potential: f64,
    /// Reference scale (`SHE` or `vacuum`).
    pub potential_ref: PotentialReference,
    /// Absolute SHE potential vs. vacuum in Volts (default: `4.44` V, Trasatti).
    pub she_reference: f64,
    /// Convergence tolerance on $|\varepsilon_F - \mu_e^{\text{target}}|$ in Volts (default: `1e-3` V).
    pub potential_tol: f64,
    /// Maximum outer GC-DFT electron-number iterations (default: `16`).
    pub max_outer_steps: usize,
    /// Electroactive surface area in Bohr$^2$ (`None`: automatically $2 |a_1 \times a_2|$ for a
    /// two-sided slab in the $xy$ plane).
    pub surface_area_bohr2: Option<f64>,
    /// Optional initial capacitance guess $dN_e / d\mu_e$ ($e / \text{Ha}$).
    pub initial_capacitance_e_per_ha: Option<f64>,
}

impl Default for ElectrochemistryConfig {
    fn default() -> Self {
        Self {
            target_potential: 0.0,
            potential_ref: PotentialReference::She,
            she_reference: 4.44,
            potential_tol: 1e-3,
            max_outer_steps: 16,
            surface_area_bohr2: None,
            initial_capacitance_e_per_ha: None,
        }
    }
}

impl ElectrochemistryConfig {
    pub fn target_work_function_ev(&self) -> f64 {
        match self.potential_ref {
            PotentialReference::She => self.she_reference + self.target_potential,
            PotentialReference::Vacuum => self.target_potential,
        }
    }
}

/// Converged Grand-Canonical DFT result at constant electrode potential.
pub struct ConstantPotentialResult<R: crate::real::PeriodicReal = f64> {
    pub result: PeriodicResult<R>,
    pub neutral_electrons: f64,
    pub converged_electrons: f64,
    /// Excess electronic charge $q = -(N_e - N_e^0)$ (units of $e$).
    pub excess_charge_e: f64,
    /// Surface charge density $\sigma = q / A_{\text{surf}}$ in $\mu\text{C/cm}^2$.
    pub surface_charge_uc_cm2: f64,
    /// Electroactive surface area $A_{\text{surf}}$ used for $\sigma$ (Bohr$^2$).
    pub surface_area_bohr2: f64,
    /// Target electron chemical potential $\mu_e^{\text{target}}$ (Hartree).
    pub target_mu_ha: f64,
    /// Converged Kohn-Sham Fermi level $\varepsilon_F$ (Hartree).
    pub converged_fermi_ha: f64,
    /// Bulk electrolyte/solvent electrostatic potential $\phi_{\text{bulk}}$ (Hartree).
    pub bulk_potential_ha: f64,
    /// Work function $\Phi = \phi_{\text{bulk}} - \varepsilon_F$ (eV).
    pub work_function_ev: f64,
    /// Converged electrode potential vs. SHE (V).
    pub potential_she_v: f64,
    /// Neutral Potential of Zero Charge $U_{\text{PZC}}$ vs. SHE (V), when available.
    pub pzc_she_v: Option<f64>,
    /// Grand potential $\Omega(U) = E_{\text{tot}}(N_e) - \mu_e^{\text{target}} (N_e - N_e^0)$ (Hartree).
    pub grand_potential_ha: f64,
    pub outer_iterations: usize,
    pub converged: bool,
}

impl<R: crate::real::PeriodicReal> ConstantPotentialResult<R> {
    /// Format `[CONSTANT-POTENTIAL ELECTROCHEMISTRY]` report for `.txt` output.
    pub fn to_txt(&self, config: &ElectrochemistryConfig) -> String {
        let pzc_line = match self.pzc_she_v {
            Some(pzc) => format!("pzc_vs_she_v: {pzc:.4}\n"),
            None => String::new(),
        };
        format!(
            "[CONSTANT-POTENTIAL ELECTROCHEMISTRY]\n\
             target_potential: {:.4} V vs. {} (SHE_ref={:.3} V)\n\
             converged_potential_she_v: {:.4} (work_function_ev={:.4})\n\
             {pzc_line}\
             neutral_electrons: {:.6}, converged_electrons: {:.6}\n\
             excess_charge_e: {:.6}, surface_charge_uC_cm2: {:.4} (area={:.2} bohr^2)\n\
             target_mu_ha: {:.6}, converged_fermi_ha: {:.6}, bulk_potential_ha: {:.6}\n\
             grand_potential_ha: {:.8} ({:.6} eV)\n\
             outer_iterations: {}, converged: {}\n",
            config.target_potential,
            config.potential_ref.name(),
            config.she_reference,
            self.potential_she_v,
            self.work_function_ev,
            self.neutral_electrons,
            self.converged_electrons,
            self.excess_charge_e,
            self.surface_charge_uc_cm2,
            self.surface_area_bohr2,
            self.target_mu_ha,
            self.converged_fermi_ha,
            self.bulk_potential_ha,
            self.grand_potential_ha,
            self.grand_potential_ha * HA_TO_EV,
            self.outer_iterations,
            self.converged,
        )
    }
}

/// Default two-sided slab surface area $2 |\mathbf{a}_1 \times \mathbf{a}_2|$ in Bohr$^2$.
pub fn slab_surface_area_bohr2<R: crate::real::PeriodicReal>(crystal: &Crystal<R>) -> f64 {
    let shape = crystal.grid.index.shape();
    let a1 = nalgebra::Vector3::new(
        crystal.grid.step[(0, 0)] * shape[0] as f64,
        crystal.grid.step[(1, 0)] * shape[0] as f64,
        crystal.grid.step[(2, 0)] * shape[0] as f64,
    );
    let a2 = nalgebra::Vector3::new(
        crystal.grid.step[(0, 1)] * shape[1] as f64,
        crystal.grid.step[(1, 1)] * shape[1] as f64,
        crystal.grid.step[(2, 1)] * shape[1] as f64,
    );
    2.0 * a1.cross(&a2).norm()
}

/// Solve a Grand-Canonical DFT calculation at constant potential $U$ by optimizing $N_e$
/// until $|\varepsilon_F(N_e) - \mu_e^{\text{target}}| < \text{potential\_tol}$.
#[allow(private_bounds)]
pub fn solve_constant_potential<R: Scf>(
    crystal: &Crystal<R>,
    options: &Options,
    config: &ElectrochemistryConfig,
    neutral_reference: Option<&PeriodicResult<R>>,
) -> Result<ConstantPotentialResult<R>>
where
    Complex<R>: Scalar,
{
    let model = crystal.solvent.as_ref().ok_or_else(|| {
        invalid("constant-potential GC-DFT requires an implicit solvent/electrolyte on Crystal")
    })?;
    let (k2, _, _, _, _, _) = model.effective_electrolyte();
    if k2 <= 0.0 {
        return Err(invalid(
            "constant-potential GC-DFT requires an electrolyte (concentration_m > 0 or debye_length) to screen excess charge",
        ));
    }

    let neutral_owned;
    let neutral = match neutral_reference {
        Some(r) => r,
        None => {
            let mut opts0 = options.clone();
            opts0.electrons_override = None;
            neutral_owned = crystal.solve(&opts0)?;
            &neutral_owned
        }
    };

    let area = config
        .surface_area_bohr2
        .unwrap_or_else(|| slab_surface_area_bohr2(crystal))
        .max(1.0);
    // Estimate initial dN_e / dmu_e from Helmholtz capacitance (~20 uF/cm^2) -> e/Ha
    // 1 uF/cm^2 = 1e-6 C / (V * cm^2).
    let default_cap_e_per_ha = {
        let cap_uc_per_v_cm2 = 20.0;
        let area_cm2 = area * BOHR_TO_CM * BOHR_TO_CM;
        let q_e_per_v = (cap_uc_per_v_cm2 * area_cm2) / (1.602_176_634e-13);
        (q_e_per_v * HA_TO_EV).max(0.05)
    };
    let mut cap_est = config
        .initial_capacitance_e_per_ha
        .unwrap_or(default_cap_e_per_ha)
        .max(0.02);

    let neutral_electrons = crystal.electrons.report();
    let bulk0 = neutral
        .solvation
        .as_ref()
        .map(|s| s.bulk_potential_plateau)
        .unwrap_or(0.0);
    let neutral_fermi = neutral.fermi.report();
    let phi_vac_0_ev = (bulk0 - neutral_fermi) * HA_TO_EV;
    let pzc_she_v = Some(phi_vac_0_ev - config.she_reference);

    let target_wf_ha = config.target_work_function_ev() / HA_TO_EV;
    let tol_ha = config.potential_tol / HA_TO_EV;

    // Evaluate mu_err(N_e) = fermi(N_e) - (bulk(N_e) - target_wf_ha).
    // Note: increasing N_e raises fermi (dfermi / dN_e > 0).
    let mut ne_curr = neutral_electrons;
    let mut res_curr: Option<PeriodicResult<R>> = None;
    let mut err_curr = neutral_fermi - (bulk0 - target_wf_ha);

    // If neutral already satisfies the target potential within tolerance, return immediately.
    if err_curr.abs() <= tol_ha {
        let bulk = bulk0;
        let target_mu = bulk - target_wf_ha;
        let wf_ev = (bulk - neutral_fermi) * HA_TO_EV;
        let opts_clone = options.clone();
        // Re-solve with electrons_override=None only if we didn't own neutral; reuse via solve when needed.
        let owned = {
            let mut o = opts_clone;
            o.electrons_override = Some(ne_curr);
            crystal.solve(&o)?
        };
        let omega = owned.energy.report() - target_mu * (ne_curr - neutral_electrons);
        return Ok(ConstantPotentialResult {
            result: owned,
            neutral_electrons,
            converged_electrons: ne_curr,
            excess_charge_e: 0.0,
            surface_charge_uc_cm2: 0.0,
            surface_area_bohr2: area,
            target_mu_ha: target_mu,
            converged_fermi_ha: neutral_fermi,
            bulk_potential_ha: bulk,
            work_function_ev: wf_ev,
            potential_she_v: wf_ev - config.she_reference,
            pzc_she_v,
            grand_potential_ha: omega,
            outer_iterations: 0,
            converged: true,
        });
    }

    let mut ne_prev = ne_curr;
    let mut err_prev = err_curr;
    let mut outer_iters = 0usize;
    let mut converged = false;

    // Initial step: Delta N_e = -err_curr * cap_est (clamped to +/- 0.5 e per step)
    let mut delta_ne = (-err_curr * cap_est).clamp(-0.5, 0.5);
    ne_curr = (neutral_electrons + delta_ne).max(0.5);

    for step in 1..=config.max_outer_steps {
        outer_iters = step;
        let mut opts = options.clone();
        opts.electrons_override = Some(ne_curr);
        let solved = crystal.solve(&opts)?;
        let bulk = solved
            .solvation
            .as_ref()
            .map(|s| s.bulk_potential_plateau)
            .unwrap_or(0.0);
        err_curr = solved.fermi.report() - (bulk - target_wf_ha);
        res_curr = Some(solved);

        if err_curr.abs() <= tol_ha {
            converged = true;
            break;
        }

        // Secant update for dN_e / d(fermi - bulk)
        let d_err = err_curr - err_prev;
        let d_ne = ne_curr - ne_prev;
        if d_err.abs() > 1e-8 && d_ne.abs() > 1e-8 {
            let secant_cap = (d_ne / d_err).clamp(0.02, 500.0);
            if secant_cap.is_finite() {
                cap_est = 0.5 * cap_est + 0.5 * secant_cap;
            }
        }

        ne_prev = ne_curr;
        err_prev = err_curr;
        delta_ne = (-err_curr * cap_est).clamp(-0.5, 0.5);
        ne_curr = (ne_curr + delta_ne).max(0.5);
    }

    let final_res = res_curr.ok_or_else(|| invalid("GC-DFT did not run any iteration"))?;
    let bulk = final_res
        .solvation
        .as_ref()
        .map(|s| s.bulk_potential_plateau)
        .unwrap_or(0.0);
    let target_mu = bulk - target_wf_ha;
    let wf_ev = (bulk - final_res.fermi.report()) * HA_TO_EV;
    let excess_charge_e = -(ne_curr - neutral_electrons);
    let surface_charge_uc_cm2 = excess_charge_e * E_PER_BOHR2_TO_UC_CM2 / area;
    // Include the PAW average-potential shift c.reference * (N_e - N_e^0) so dF/dN_e == fermi.
    let f_tot_aligned =
        final_res.free_energy.report() + crystal.reference.report() * (ne_curr - neutral_electrons);
    let grand_potential_ha = f_tot_aligned - target_mu * (ne_curr - neutral_electrons);

    Ok(ConstantPotentialResult {
        converged_fermi_ha: final_res.fermi.report(),
        result: final_res,
        neutral_electrons,
        converged_electrons: ne_curr,
        excess_charge_e,
        surface_charge_uc_cm2,
        surface_area_bohr2: area,
        target_mu_ha: target_mu,
        bulk_potential_ha: bulk,
        work_function_ev: wf_ev,
        potential_she_v: wf_ev - config.she_reference,
        pzc_she_v,
        grand_potential_ha,
        outer_iterations: outer_iters,
        converged,
    })
}

/// Evaluate a potential sweep across `potentials_v`, returning `(ConstantPotentialResult, differential_capacitance_uF_cm2)`
/// where differential capacitance $C_d = -\Delta \sigma / \Delta U$ is computed by central/one-sided finite differences.
#[allow(private_bounds)]
pub fn potential_sweep<R: Scf>(
    crystal: &Crystal<R>,
    options: &Options,
    base_config: &ElectrochemistryConfig,
    potentials_v: &[f64],
) -> Result<(Vec<ConstantPotentialResult<R>>, Vec<f64>)>
where
    Complex<R>: Scalar,
{
    if potentials_v.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut opts0 = options.clone();
    opts0.electrons_override = None;
    let neutral = crystal.solve(&opts0)?;

    let mut results = Vec::with_capacity(potentials_v.len());
    for &u in potentials_v {
        let mut cfg = base_config.clone();
        cfg.target_potential = u;
        results.push(solve_constant_potential(
            crystal,
            options,
            &cfg,
            Some(&neutral),
        )?);
    }

    let n = results.len();
    let mut cd = vec![0.0; n];
    if n >= 2 {
        for i in 0..n {
            let (i0, i1) = if i == 0 {
                (0, 1)
            } else if i + 1 == n {
                (n - 2, n - 1)
            } else {
                (i - 1, i + 1)
            };
            let du = potentials_v[i1] - potentials_v[i0];
            if du.abs() > 1e-12 {
                // sigma(U) decreases as U increases (more positive potential = fewer electrons = positive q)
                // so d q / d U > 0 in uF/cm^2 (= uC / (V * cm^2))
                cd[i] =
                    (results[i1].surface_charge_uc_cm2 - results[i0].surface_charge_uc_cm2) / du;
            }
        }
    }
    Ok((results, cd))
}
