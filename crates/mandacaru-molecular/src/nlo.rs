//! Finite-field molecular nonlinear optical properties: dipole polarizability $\alpha_{ij}$,
//! first hyperpolarizability $\beta_{ijk}$, and diagonal second hyperpolarizability $\gamma_{ijjj}$.
//!
//! Evaluates the electric-dipole perturbation $H_1 \to H_1 + \mathbf{F}\cdot\mathbf{r}$ using
//! [`crate::multipoles::position_integrals`] and solves the SCF equations across RKS, UKS, RHF,
//! UHF, spinor Kohn-Sham, and spinor Hartree-Fock methods (covering LDA, GGA, meta-GGA, hybrids,
//! and SOC).

use crate::real::MolecularReal;
use crate::{invalid, multipoles, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_math::Result;
use nalgebra::DMatrix;
use serde_json::json;

/// 1 a.u. of first hyperpolarizability $\beta$ in $10^{-30}$ esu.
pub const AU_TO_ESU_E30: f64 = 8.639_22e-3;

/// Electronic-structure method for molecular finite-field NLO calculations.
#[derive(Clone, Debug)]
pub enum NloMethod {
    KohnSham {
        functional: String,
        unrestricted: bool,
    },
    HartreeFock {
        unrestricted: bool,
    },
    SpinorKohnSham {
        functional: String,
    },
    SpinorHartreeFock,
}

/// Request parameters for molecular finite-field NLO evaluation.
#[derive(Clone, Debug)]
pub struct MolecularNloRequest {
    /// Finite electric-field step $F$ in atomic units (default: `0.005` a.u.).
    pub field_step: f64,
    /// SCF options (tight tolerance recommended, e.g. `1e-11`).
    pub scf_options: ScfOptions,
    /// Origin for dipole evaluation (Bohr).
    pub origin: [f64; 3],
    /// Also compute diagonal second hyperpolarizability $\gamma_{ijjj}$ (requires $\pm 2F$ points).
    pub compute_gamma: bool,
}

impl Default for MolecularNloRequest {
    fn default() -> Self {
        Self {
            field_step: 0.005,
            scf_options: ScfOptions {
                tolerance: 1e-11,
                max_iterations: 400,
                ..ScfOptions::default()
            },
            origin: [0.0, 0.0, 0.0],
            compute_gamma: false,
        }
    }
}

/// Molecular NLO tensors ($\alpha$, $\beta$, optional $\gamma$) in atomic units and $10^{-30}$ esu.
#[derive(Clone, Debug)]
pub struct MolecularNloResult {
    pub dipole: [f64; 3],
    /// Static dipole polarizability $\alpha_{ij}$ (a.u.).
    pub alpha: [[f64; 3]; 3],
    /// Isotropic polarizability $\bar{\alpha} = \frac{1}{3}\operatorname{Tr}(\alpha)$ (a.u.).
    pub alpha_iso: f64,
    /// First hyperpolarizability $\beta_{ijk}$ (a.u.).
    pub beta: [[[f64; 3]; 3]; 3],
    /// First hyperpolarizability $\beta_{ijk}$ ($10^{-30}$ esu).
    pub beta_esu_e30: [[[f64; 3]; 3]; 3],
    /// Vector component $\beta_i = \frac{1}{3}\sum_j (\beta_{ijj} + \beta_{jij} + \beta_{jji})$ (a.u.).
    pub beta_vec: [f64; 3],
    /// Total magnitude $\beta_{\text{tot}} = |\vec{\beta}|$ (a.u.).
    pub beta_tot: f64,
    /// Total magnitude $\beta_{\text{tot}}$ ($10^{-30}$ esu).
    pub beta_tot_esu_e30: f64,
    /// Projection $\beta_{\parallel} = (\vec{\beta}\cdot\vec{\mu})/|\vec{\mu}|$ (a.u.).
    pub beta_parallel: f64,
    /// Optional diagonal second hyperpolarizability $\gamma_{ijjj}$ (a.u.).
    pub gamma_diagonal: Option<[[f64; 3]; 3]>,
}

impl MolecularNloResult {
    /// Export molecular NLO tensors as JSON.
    pub fn to_json(&self) -> Result<String> {
        let payload = json!({
            "dipole_au": self.dipole,
            "alpha_au": self.alpha,
            "alpha_iso_au": self.alpha_iso,
            "beta_au": self.beta,
            "beta_esu_e30": self.beta_esu_e30,
            "beta_vec_au": self.beta_vec,
            "beta_tot_au": self.beta_tot,
            "beta_tot_esu_e30": self.beta_tot_esu_e30,
            "beta_parallel_au": self.beta_parallel,
            "gamma_diagonal_au": self.gamma_diagonal,
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| invalid(format!("failed to serialize molecular NLO JSON: {e}")))
    }
}

fn solve_method(
    integrals: &MolecularIntegrals<f64>,
    method: &NloMethod,
    particles: [usize; 2],
    options: &ScfOptions,
) -> Result<MeanField<f64>> {
    let state = match method {
        NloMethod::KohnSham {
            functional,
            unrestricted,
        } => integrals.kohn_sham(functional, particles, *unrestricted, options)?,
        NloMethod::HartreeFock { unrestricted } => integrals.mean_field(
            if *unrestricted { "uhf" } else { "rhf" },
            particles,
            options,
        )?,
        NloMethod::SpinorKohnSham { functional } => {
            integrals.spinor_kohn_sham(functional, particles[0] + particles[1], options)?
        }
        NloMethod::SpinorHartreeFock => integrals.mean_field("ghf", particles, options)?,
    };
    if !state.converged {
        return Err(invalid(
            "molecular finite-field NLO SCF did not converge at applied electric field",
        ));
    }
    Ok(state)
}

fn eval_dipole_at_field(
    integrals: &mut MolecularIntegrals<f64>,
    base_one: &[f64],
    pos_mats: &[DMatrix<f64>; 3],
    method: &NloMethod,
    particles: [usize; 2],
    options: &ScfOptions,
    origin: [f64; 3],
    field: [f64; 3],
) -> Result<[f64; 3]> {
    let m = integrals.m();
    let dst = integrals.one.as_mut_slice();
    dst.copy_from_slice(base_one);
    for a in 0..m {
        for b in 0..m {
            let mut shift = 0.0;
            for axis in 0..3 {
                shift += field[axis] * pos_mats[axis][(a, b)];
            }
            dst[a * m + b] += shift;
        }
    }
    let state = solve_method(integrals, method, particles, options)?;
    multipoles::dipole_moment(integrals, &state.densities, origin)
}

/// Applies a static 3D external electric field `field` (Hartree/Bohr) to `integrals`
/// by perturbing `integrals.one` (`H_core += E . (r - origin)`) and `integrals.nuclear`
/// (`E_nuc -= sum_I Z_I E . (R_I - origin)`).
pub fn apply_electric_field<R: MolecularReal>(
    integrals: &mut MolecularIntegrals<R>,
    field: [f64; 3],
    origin: [f64; 3],
) -> Result<()> {
    if field.iter().all(|&v| v.abs() <= 1e-14) {
        return Ok(());
    }
    let pos_mats = multipoles::position_integrals(integrals, origin)?;
    let m = integrals.m();
    let field_in = field.map(R::constant);
    let dst = integrals.one.as_mut_slice();
    for a in 0..m {
        for b in 0..m {
            let mut shift = R::ZERO;
            for axis in 0..3 {
                shift += field_in[axis] * pos_mats[axis][(a, b)];
            }
            dst[a * m + b] += shift;
        }
    }
    let positions = integrals.geometry.positions();
    let numbers = integrals.geometry.numbers();
    let charges: Vec<f64> = if let Some(corr) = &integrals.corrections {
        corr.charges.clone()
    } else {
        numbers.iter().map(|&z| f64::from(z)).collect()
    };
    let mut e_nuc_shift = 0.0;
    for (pos, &z) in positions.iter().zip(&charges) {
        let dot = field[0] * (pos[0] - origin[0])
            + field[1] * (pos[1] - origin[1])
            + field[2] * (pos[2] - origin[2]);
        e_nuc_shift -= z * dot;
    }
    integrals.nuclear += R::constant(e_nuc_shift);
    integrals.electric_field = Some(match integrals.electric_field {
        Some((prev, prev_origin)) => {
            let combined = [prev[0] + field[0], prev[1] + field[1], prev[2] + field[2]];
            (combined, prev_origin)
        }
        None => (field, origin),
    });
    Ok(())
}

/// Compute static molecular $\alpha_{ij}$, $\beta_{ijk}$, and optional diagonal $\gamma_{ijjj}$
/// via finite-field differentiation of the electric dipole moment.
pub fn hyperpolarizability(
    integrals: &mut MolecularIntegrals<f64>,
    method: &NloMethod,
    particles: [usize; 2],
    request: &MolecularNloRequest,
) -> Result<MolecularNloResult> {
    let f = request.field_step;
    if !(f.is_finite() && f > 0.0) {
        return Err(invalid("finite-field step must be finite and positive"));
    }
    let pos_mats = multipoles::position_integrals(integrals, request.origin)?;
    let base_one = integrals.one.as_slice().to_vec();

    let result = (|| -> Result<MolecularNloResult> {
        let mu0 = eval_dipole_at_field(
            integrals,
            &base_one,
            &pos_mats,
            method,
            particles,
            &request.scf_options,
            request.origin,
            [0.0, 0.0, 0.0],
        )?;

        let mut mu_plus = [[0.0f64; 3]; 3];
        let mut mu_minus = [[0.0f64; 3]; 3];
        for j in 0..3 {
            let mut fp = [0.0; 3];
            let mut fm = [0.0; 3];
            fp[j] = f;
            fm[j] = -f;
            mu_plus[j] = eval_dipole_at_field(
                integrals,
                &base_one,
                &pos_mats,
                method,
                particles,
                &request.scf_options,
                request.origin,
                fp,
            )?;
            mu_minus[j] = eval_dipole_at_field(
                integrals,
                &base_one,
                &pos_mats,
                method,
                particles,
                &request.scf_options,
                request.origin,
                fm,
            )?;
        }

        let mut alpha = [[0.0f64; 3]; 3];
        let mut beta = [[[0.0f64; 3]; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                alpha[i][j] = (mu_plus[j][i] - mu_minus[j][i]) / (2.0 * f);
                beta[i][j][j] = (mu_plus[j][i] + mu_minus[j][i] - 2.0 * mu0[i]) / (f * f);
            }
        }

        for j in 0..3 {
            for k in (j + 1)..3 {
                let mut eval_jk = |sj: f64, sk: f64| -> Result<[f64; 3]> {
                    let mut field = [0.0; 3];
                    field[j] = sj * f;
                    field[k] = sk * f;
                    eval_dipole_at_field(
                        integrals,
                        &base_one,
                        &pos_mats,
                        method,
                        particles,
                        &request.scf_options,
                        request.origin,
                        field,
                    )
                };
                let pp = eval_jk(1.0, 1.0)?;
                let pm = eval_jk(1.0, -1.0)?;
                let mp = eval_jk(-1.0, 1.0)?;
                let mm = eval_jk(-1.0, -1.0)?;
                for i in 0..3 {
                    let val = (pp[i] - pm[i] - mp[i] + mm[i]) / (4.0 * f * f);
                    beta[i][j][k] = val;
                    beta[i][k][j] = val;
                }
            }
        }

        let gamma_diagonal = if request.compute_gamma {
            let mut g_diag = [[0.0f64; 3]; 3];
            for j in 0..3 {
                let mut f2p = [0.0; 3];
                let mut f2m = [0.0; 3];
                f2p[j] = 2.0 * f;
                f2m[j] = -2.0 * f;
                let mu_2p = eval_dipole_at_field(
                    integrals,
                    &base_one,
                    &pos_mats,
                    method,
                    particles,
                    &request.scf_options,
                    request.origin,
                    f2p,
                )?;
                let mu_2m = eval_dipole_at_field(
                    integrals,
                    &base_one,
                    &pos_mats,
                    method,
                    particles,
                    &request.scf_options,
                    request.origin,
                    f2m,
                )?;
                for i in 0..3 {
                    g_diag[i][j] = (mu_2p[i] - 2.0 * mu_plus[j][i] + 2.0 * mu_minus[j][i]
                        - mu_2m[i])
                        / (2.0 * f * f * f);
                }
            }
            Some(g_diag)
        } else {
            None
        };

        let alpha_iso = (alpha[0][0] + alpha[1][1] + alpha[2][2]) / 3.0;
        let beta_esu_e30 = beta.map(|a| a.map(|b| b.map(|v| v * AU_TO_ESU_E30)));
        let mut beta_vec = [0.0f64; 3];
        for i in 0..3 {
            let mut sum = 0.0;
            for j in 0..3 {
                sum += beta[i][j][j] + beta[j][i][j] + beta[j][j][i];
            }
            beta_vec[i] = sum / 3.0;
        }
        let beta_tot = beta_vec.iter().map(|x| x * x).sum::<f64>().sqrt();
        let beta_tot_esu_e30 = beta_tot * AU_TO_ESU_E30;
        let mu_norm = mu0.iter().map(|x| x * x).sum::<f64>().sqrt();
        let beta_parallel = if mu_norm > 1e-8 {
            beta_vec.iter().zip(&mu0).map(|(b, m)| b * m).sum::<f64>() / mu_norm
        } else {
            0.0
        };

        Ok(MolecularNloResult {
            dipole: mu0,
            alpha,
            alpha_iso,
            beta,
            beta_esu_e30,
            beta_vec,
            beta_tot,
            beta_tot_esu_e30,
            beta_parallel,
            gamma_diagonal,
        })
    })();

    // Always restore original one-body integrals.
    integrals.one.as_mut_slice().copy_from_slice(&base_one);
    result
}
