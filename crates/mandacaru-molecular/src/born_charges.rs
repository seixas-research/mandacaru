//! Born effective charge tensors $Z^*_{\kappa,\alpha\beta}$ for isolated molecules (`NAO-AE`,
//! `PAW-LCAO`, `HAO`, and Gaussian bases).
//!
//! Conventions (atomic units, elementary charge $e = 1$):
//! - $Z^*_{\kappa,\alpha\beta} = \partial \mu_\alpha / \partial R_{\kappa\beta}
//!   = \partial F_{\kappa\beta} / \partial \mathcal{E}_\alpha$,
//!   where $\alpha$ is the electric-field / dipole Cartesian axis and $\beta$ is the nuclear
//!   displacement Cartesian axis.
//! - Acoustic Sum Rule (ASR): $\sum_\kappa Z^*_{\kappa,\alpha\beta} = 0$ for a neutral molecule
//!   (and $Q \delta_{\alpha\beta}$ for total charge $Q$). Reported as a diagnostic residual and
//!   optionally enforced via uniform per-atom correction.

use crate::nlo::{apply_electric_field, NloMethod};
use crate::real::MolecularReal;
use crate::{invalid, multipoles, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_math::{Geometry, LengthUnit, Result};

/// Acoustic sum rule warning threshold (elementary charges).
pub const ASR_WARNING: f64 = 0.05;

/// Acoustic sum rule diagnostic for Born effective charges $\sum_\kappa Z^*_{\kappa,\alpha\beta}$.
#[derive(Clone, Debug)]
pub struct AcousticSumRule {
    /// Maximum absolute entry of $\sum_\kappa Z^*_{\kappa,\alpha\beta}$ (in units of $e$).
    pub residual: f64,
    /// Per-atom mean $\frac{1}{N}\sum_\kappa Z^*_{\kappa,\alpha\beta}$ subtracted when enforcing ASR.
    pub mean: [[f64; 3]; 3],
    /// Non-`None` warning message when `residual > ASR_WARNING`.
    pub warning: Option<String>,
}

/// Evaluate the acoustic sum rule diagnostic for a list of atomic Born tensors.
pub fn acoustic_sum_rule(charges: &[[[f64; 3]; 3]]) -> AcousticSumRule {
    let mut sum = [[0.0f64; 3]; 3];
    for z in charges {
        for a in 0..3 {
            for b in 0..3 {
                sum[a][b] += z[a][b];
            }
        }
    }
    let residual = sum
        .iter()
        .flat_map(|row| row.iter())
        .map(|v| v.abs())
        .fold(0.0f64, f64::max);
    let n = charges.len().max(1) as f64;
    let mean = std::array::from_fn(|a| std::array::from_fn(|b| sum[a][b] / n));
    let warning = (residual > ASR_WARNING).then(|| {
        format!(
            "Born effective charges acoustic sum rule residual is {residual:.4} e \
             (exceeds {ASR_WARNING:.2} e)"
        )
    });
    AcousticSumRule {
        residual,
        mean,
        warning,
    }
}

/// Return a copy of `charges` with the per-atom mean subtracted so $\sum_\kappa Z^*_{\kappa,\alpha\beta} = 0$.
pub fn impose_asr(charges: &[[[f64; 3]; 3]]) -> Vec<[[f64; 3]; 3]> {
    let asr = acoustic_sum_rule(charges);
    charges
        .iter()
        .map(|z| std::array::from_fn(|a| std::array::from_fn(|b| z[a][b] - asr.mean[a][b])))
        .collect()
}

/// Formulation for molecular Born effective charges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MolecularBornMethod {
    /// Central finite difference of electric dipole moment with respect to nuclear displacements:
    /// $Z^*_{\kappa,\alpha\beta} = (\mu_\alpha(+\delta \hat{e}_\beta) - \mu_\alpha(-\delta \hat{e}_\beta)) / (2\delta)$.
    DipoleDerivative,
    /// Central finite difference of analytical forces with respect to a uniform electric field:
    /// $Z^*_{\kappa,\alpha\beta} = (F_{\kappa\beta}(+\mathcal{E}\hat{e}_\alpha) - F_{\kappa\beta}(-\mathcal{E}\hat{e}_\alpha)) / (2\mathcal{E})$.
    /// Requires only 6 SCF evaluations regardless of atom count.
    FiniteFieldForce,
}

/// Request options for molecular Born effective charges.
#[derive(Clone, Debug)]
pub struct MolecularBornRequest {
    pub method: MolecularBornMethod,
    /// Nuclear displacement step (Bohr) for `DipoleDerivative` (default `0.01`).
    pub displacement: f64,
    /// Uniform electric-field step (Ha/Bohr) for `FiniteFieldForce` (default `0.001`).
    pub field_step: f64,
    /// SCF convergence options (tight tolerance recommended).
    pub scf_options: ScfOptions,
    /// Dipole origin (Bohr).
    pub origin: [f64; 3],
    /// Whether to compute and return ASR-corrected tensors alongside raw tensors.
    pub impose_asr: bool,
}

impl Default for MolecularBornRequest {
    fn default() -> Self {
        Self {
            method: MolecularBornMethod::DipoleDerivative,
            displacement: 0.01,
            field_step: 0.001,
            scf_options: ScfOptions {
                tolerance: 1e-10,
                max_iterations: 300,
                ..ScfOptions::default()
            },
            origin: [0.0, 0.0, 0.0],
            impose_asr: false,
        }
    }
}

/// Result of a molecular Born effective charge calculation.
#[derive(Clone, Debug)]
pub struct MolecularBornResult {
    /// Raw Born effective charge tensors `charges[atom][field_axis][disp_axis]` (units of $e$).
    pub charges: Vec<[[f64; 3]; 3]>,
    /// ASR-corrected tensors when `impose_asr` is requested.
    pub corrected: Option<Vec<[[f64; 3]; 3]>>,
    /// Acoustic sum rule diagnostic on `charges`.
    pub sum_rule: AcousticSumRule,
    /// Formulation used (`"dipole_derivative"` or `"finite_field_force"`).
    pub method: &'static str,
    /// Finite-difference step used (Bohr or Ha/Bohr).
    pub step: f64,
    /// Zero-field equilibrium dipole moment (e*Bohr).
    pub dipole: [f64; 3],
}

fn solve_scf<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    method: &NloMethod,
    particles: [usize; 2],
    options: &ScfOptions,
) -> Result<MeanField<R>> {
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
            "molecular Born effective charge SCF did not converge",
        ));
    }
    Ok(state)
}

fn displaced_geometry(base: &Geometry, atom: usize, axis: usize, delta: f64) -> Result<Geometry> {
    let mut positions = base.positions().to_vec();
    positions[atom][axis] += delta;
    let geom = Geometry::new(
        base.numbers().to_vec(),
        positions,
        *base.cell(),
        base.pbc(),
        LengthUnit::Bohr,
    )?;
    if base.ghosts().iter().any(|&g| g) {
        geom.with_ghosts(base.ghosts().to_vec())
    } else {
        Ok(geom)
    }
}

/// Compute molecular Born effective charge tensors $Z^*_{\kappa,\alpha\beta}$ (in units of $e$).
pub fn born_effective_charges<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    method: &NloMethod,
    particles: [usize; 2],
    request: &MolecularBornRequest,
) -> Result<MolecularBornResult> {
    let natoms = integrals.geometry.numbers().len();
    if natoms == 0 {
        return Err(invalid("molecule has no atoms"));
    }
    let eq_state = solve_scf(integrals, method, particles, &request.scf_options)?;
    let dipole = multipoles::dipole_moment(integrals, &eq_state.densities, request.origin)?;

    let (charges, method_name, step) = match request.method {
        MolecularBornMethod::DipoleDerivative => {
            let h = request.displacement;
            if !(h.is_finite() && h > 0.0 && h <= 0.2) {
                return Err(invalid(
                    "displacement step must be finite and in (0, 0.2] Bohr",
                ));
            }
            let mut z = vec![[[0.0f64; 3]; 3]; natoms];
            for atom in 0..natoms {
                for beta in 0..3 {
                    let gp = displaced_geometry(&integrals.geometry, atom, beta, h)?;
                    let gm = displaced_geometry(&integrals.geometry, atom, beta, -h)?;
                    let ip = R::continue_at(integrals, gp)?;
                    let im = R::continue_at(integrals, gm)?;
                    let sp = solve_scf(&ip, method, particles, &request.scf_options)?;
                    let sm = solve_scf(&im, method, particles, &request.scf_options)?;
                    let mp = multipoles::dipole_moment(&ip, &sp.densities, request.origin)?;
                    let mm = multipoles::dipole_moment(&im, &sm.densities, request.origin)?;
                    for alpha in 0..3 {
                        z[atom][alpha][beta] = (mp[alpha] - mm[alpha]) / (2.0 * h);
                    }
                }
            }
            (z, "dipole_derivative", h)
        }
        MolecularBornMethod::FiniteFieldForce => {
            let ef = request.field_step;
            if !(ef.is_finite() && ef > 0.0 && ef <= 0.05) {
                return Err(invalid(
                    "electric field step must be finite and in (0, 0.05] Ha/Bohr",
                ));
            }
            let mut z = vec![[[0.0f64; 3]; 3]; natoms];
            let base_geom = integrals.geometry.clone();
            for alpha in 0..3 {
                let mut fp = [0.0; 3];
                let mut fm = [0.0; 3];
                fp[alpha] = ef;
                fm[alpha] = -ef;

                let mut ip = R::continue_at(integrals, base_geom.clone())?;
                apply_electric_field(&mut ip, fp, request.origin)?;
                let sp = solve_scf(&ip, method, particles, &request.scf_options)?;
                let gp = ip.gradient(&sp)?;

                let mut im = R::continue_at(integrals, base_geom.clone())?;
                apply_electric_field(&mut im, fm, request.origin)?;
                let sm = solve_scf(&im, method, particles, &request.scf_options)?;
                let gm = im.gradient(&sm)?;

                // Force F = -grad E, so dF_{k,beta}/dE_alpha = -(g(+E) - g(-E)) / (2 E).
                let gp_slice = gp.total.as_slice();
                let gm_slice = gm.total.as_slice();
                for atom in 0..natoms {
                    for beta in 0..3 {
                        let fp_val = -gp_slice[3 * atom + beta].report();
                        let fm_val = -gm_slice[3 * atom + beta].report();
                        z[atom][alpha][beta] = (fp_val - fm_val) / (2.0 * ef);
                    }
                }
            }
            (z, "finite_field_force", ef)
        }
    };

    let sum_rule = acoustic_sum_rule(&charges);
    let corrected = request.impose_asr.then(|| impose_asr(&charges));
    Ok(MolecularBornResult {
        charges,
        corrected,
        sum_rule,
        method: method_name,
        step,
        dipole,
    })
}
