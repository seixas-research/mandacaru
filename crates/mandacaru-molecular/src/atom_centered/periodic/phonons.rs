//! Periodic $\Gamma$-point phonons, Infrared (IR), and Raman spectroscopy for `NAO-AE` crystals
//! with explicit **Non-Analytical Correction (NAC)** support for LO–TO splitting in polar crystals.
//!
//! Pipeline (single-pass displaced states — zero redundant SCF solves!):
//! 1. Solves equilibrium crystal for ground-state Berry-phase polarization $P_0$ and high-frequency
//!    dielectric tensor $\epsilon^\infty_{\alpha\beta}$ via `Solid::response(...).static_tensor()`.
//! 2. For each atomic Cartesian displacement $\pm h$ (skipping the last atom when
//!    `use_translational_invariance = true` and $N \ge 2$ since rigid crystal translation leaves
//!    forces, polarization, and $\epsilon^\infty$ invariant), evaluates from the **same** displaced
//!    converged [`Held`] state:
//!    - analytical forces $F(\pm h)$ -> force-constant matrix $K_{\kappa\alpha,\kappa'\beta}$,
//!    - Berry-phase polarization $P(\pm h)$ -> Born effective charges $Z^*_{\kappa,\alpha\beta}$,
//!    - high-frequency dielectric tensor $\epsilon^\infty(\pm h)$ -> Placzek susceptibility
//!      derivatives $\frac{\Omega}{4\pi}\partial\epsilon^\infty_{\alpha\beta}/\partial u_{\kappa\gamma}$.
//! 3. Applies optional **Non-Analytical Correction (NAC)** along user-specified $\hat{\mathbf{q}}$
//!    so **both IR and Raman** spectra resolve LO and TO frequencies, eigenvectors, and intensities!
//! 4. Exposes [`PeriodicSpectroscopyResult::with_nac`] to re-evaluate LO–TO split phonon/IR/Raman
//!    spectra along any direction $\hat{\mathbf{q}}$ (or toggle NAC on/off) instantaneously.

use super::berry::{folded_delta_polarization, polarization_from_held};
use super::driver::{solve_kept, Held, Problem};
use super::response::{Kernel as ResponseKernel, Request as ResponseRequest};
use crate::born_charges::{acoustic_sum_rule, impose_asr, AcousticSumRule};
use crate::spectroscopy::{
    atomic_mass_amu, broaden_spectrum, ir_intensities, raman_activities, solve_normal_modes,
    Broadening, IrMode, NacParams, RamanMode, VibrationalModes,
};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{Context, Result};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// Request options for periodic `NAO-AE` $\Gamma$-point phonon, IR, and Raman spectroscopy.
#[derive(Clone, Debug)]
pub struct PeriodicSpectroscopyRequest {
    /// Atomic Cartesian displacement step (Bohr, default `0.01`).
    pub displacement: f64,
    /// Berry-phase string mesh for Born effective charges (defaults to `problem.options.mesh`).
    pub berry_mesh: Option<[usize; 3]>,
    /// Linear-response kernel for $\epsilon^\infty$ (`Independent` RPA-IP, `Hartree` RPA, or `Adiabatic`).
    pub dielectric_kernel: ResponseKernel,
    /// Use Tamm-Dancoff approximation (`false` = full Casida) for $\epsilon^\infty$.
    pub dielectric_tda: bool,
    /// Compute Raman tensors and activities from $\partial\epsilon^\infty/\partial u$.
    pub compute_raman: bool,
    /// Apply Non-Analytical Correction (NAC / LO–TO splitting) to phonons, IR, and Raman!
    pub nac: bool,
    /// Direction of $\mathbf{q} \to \mathbf{0}$ (Cartesian) when `nac = true` (default `[0, 0, 1]`).
    pub q_direction: [f64; 3],
    /// Enforce Acoustic Sum Rule on Born effective charges before NAC and IR evaluation.
    pub impose_asr: bool,
    /// Use crystal translational invariance to determine the last atom's responses from the first
    /// $N - 1$ atoms (halves SCF count for 2-atom crystals!).
    pub use_translational_invariance: bool,
    /// Optional custom atomic masses in amu.
    pub masses_amu: Option<Vec<f64>>,
}

impl Default for PeriodicSpectroscopyRequest {
    fn default() -> Self {
        Self {
            displacement: 0.01,
            berry_mesh: None,
            dielectric_kernel: ResponseKernel::Independent,
            dielectric_tda: false,
            compute_raman: true,
            nac: false,
            q_direction: [0.0, 0.0, 1.0],
            impose_asr: true,
            use_translational_invariance: true,
            masses_amu: None,
        }
    }
}

/// Complete periodic `NAO-AE` $\Gamma$-point phonon, IR, and Raman spectroscopy result.
#[derive(Clone, Debug)]
pub struct PeriodicSpectroscopyResult {
    /// Cartesian $\Gamma$-point force-constant matrix $K$ ($3N\times 3N$, Ha/Bohr²).
    pub force_constants: Vec<Vec<f64>>,
    /// Equilibrium cell volume ($\text{Bohr}^3$).
    pub volume_bohr3: f64,
    /// Atomic masses used (amu).
    pub masses_amu: Vec<f64>,
    /// Born effective charges $Z^*_{\kappa,\alpha\beta}$ (units of $e$).
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// Acoustic sum rule diagnostic on raw Born effective charges.
    pub sum_rule: AcousticSumRule,
    /// High-frequency electronic dielectric tensor $\epsilon^\infty_{\alpha\beta}$.
    pub dielectric_inf: [[f64; 3]; 3],
    /// Cartesian cell-polarizability derivatives $\frac{\Omega}{4\pi}\partial\epsilon^\infty/\partial u$ ($\text{Bohr}^2$).
    pub dalpha_dr_au: Option<Vec<[[[f64; 3]; 3]; 3]>>,
    /// Diagonalized $\Gamma$-point modes (with or without NAC according to request).
    pub modes: VibrationalModes,
    /// Mode-resolved IR intensities.
    pub ir: Vec<IrMode>,
    /// Mode-resolved Raman activities and depolarization ratios (with NAC applied when `modes.nac_applied`).
    pub raman: Option<Vec<RamanMode>>,
}

impl PeriodicSpectroscopyResult {
    /// Re-evaluate normal modes, IR intensities, and Raman activities from the cached
    /// $(K, Z^*, \epsilon^\infty, \partial\epsilon^\infty/\partial u)$ with NAC enabled along
    /// `q_direction` (`Some([qx, qy, qz])`) or disabled (`None`), at zero extra SCF cost!
    pub fn with_nac(&self, q_direction: Option<[f64; 3]>) -> Result<Self> {
        let n = self.force_constants.len();
        let fc = DMatrix::from_fn(n, n, |r, c| self.force_constants[r][c]);
        let nac_params = q_direction.map(|q| NacParams {
            q_direction: q,
            volume_bohr3: self.volume_bohr3,
            born_charges: self.born_charges.clone(),
            dielectric_inf: self.dielectric_inf,
        });
        let modes = solve_normal_modes(&fc, &self.masses_amu, None, nac_params.as_ref())?;
        let ir = ir_intensities(&modes, &self.born_charges)?;
        let raman = match &self.dalpha_dr_au {
            Some(da) => Some(raman_activities(&modes, da)?),
            None => None,
        };
        let mut out = self.clone();
        out.modes = modes;
        out.ir = ir;
        out.raman = raman;
        Ok(out)
    }

    /// Broadened IR spectrum on `grid_cm1`.
    pub fn ir_spectrum(
        &self,
        grid_cm1: &[f64],
        width_cm1: f64,
        broadening: Broadening,
    ) -> Result<Vec<f64>> {
        let pos: Vec<f64> = self.ir.iter().map(|m| m.frequency_cm1).collect();
        let int: Vec<f64> = self.ir.iter().map(|m| m.intensity_km_mol).collect();
        broaden_spectrum(&pos, &int, grid_cm1, width_cm1, broadening, 1.0)
    }

    /// Broadened powder-averaged Raman spectrum on `grid_cm1`.
    pub fn raman_spectrum(
        &self,
        grid_cm1: &[f64],
        width_cm1: f64,
        broadening: Broadening,
    ) -> Result<Vec<f64>> {
        let raman = self
            .raman
            .as_ref()
            .ok_or_else(|| invalid("Raman activities were not computed"))?;
        let pos: Vec<f64> = raman.iter().map(|m| m.frequency_cm1).collect();
        let int: Vec<f64> = raman.iter().map(|m| m.activity_ang4_amu).collect();
        broaden_spectrum(&pos, &int, grid_cm1, width_cm1, broadening, 1.0)
    }
}

fn static_dielectric_from_held<R: MolecularReal>(
    problem: &Problem,
    held: &Held<R>,
    kernel: ResponseKernel,
    tda: bool,
) -> Result<[[f64; 3]; 3]> {
    let mesh_points = problem.options.mesh[0] * problem.options.mesh[1] * problem.options.mesh[2];
    let req = ResponseRequest {
        tda,
        kernel,
        triplet: false,
        roots: 0,
        bands: 0,
        mesh_points,
    };
    match held {
        Held::Collinear { solid, state, .. } => {
            let resp = solid.response(state, &problem.options.functional, &req)?;
            Ok(resp.static_tensor())
        }
        _ => Err(mandacaru_math::Error::Unsupported(
            "periodic NAO-AE static dielectric tensor for IR/Raman requires a collinear crystal state"
                .into(),
        )),
    }
}

fn displaced_problem(base: &Problem, atom: usize, axis: usize, delta: f64) -> Problem {
    let mut p = base.clone();
    p.positions[atom][axis] += delta;
    p.options.symmetry = false;
    p.options.save_state = None;
    p.options.load_state = None;
    p
}

/// Compute periodic `NAO-AE` $\Gamma$-point phonons, IR intensities, and Raman activities
/// (with optional Non-Analytical Correction for LO–TO splitting) in a single pass over displaced states.
pub fn periodic_ir_raman<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &PeriodicSpectroscopyRequest,
) -> Result<PeriodicSpectroscopyResult> {
    problem.require_periodic("infrared and Raman spectra")?;
    let h = request.displacement;
    if !(h.is_finite() && h > 0.0 && h <= 0.1) {
        return Err(invalid(
            "displacement step must be finite and in (0, 0.1] Bohr",
        ));
    }
    let natoms = problem.numbers.len();
    if natoms == 0 {
        return Err(invalid("crystal has no atoms"));
    }
    let berry_mesh = request.berry_mesh.unwrap_or(problem.options.mesh);
    if berry_mesh.iter().any(|&n| n < 2) {
        return Err(invalid(format!(
            "periodic IR/Raman Born charges require a k-mesh with at least 2 points per axis; got {berry_mesh:?}"
        )));
    }
    let masses_amu = match &request.masses_amu {
        Some(m) if m.len() == natoms => m.clone(),
        Some(_) => return Err(invalid("custom masses length must match atom count")),
        None => problem
            .numbers
            .iter()
            .map(|&z| atomic_mass_amu(z))
            .collect::<Result<Vec<_>>>()?,
    };

    // 1. Equilibrium solve: Berry-phase polarization P_0 and high-frequency dielectric tensor eps_inf.
    let mut eq_prob = problem.clone();
    eq_prob.options.symmetry = false;
    eq_prob.options.save_state = None;
    eq_prob.options.load_state = None;
    let (eq_out, eq_held) = solve_kept::<R>(ctx, &eq_prob)?;
    if !eq_out.converged {
        return Err(invalid("equilibrium periodic NAO-AE SCF did not converge"));
    }
    let ground_pol = polarization_from_held(ctx, &eq_prob, &eq_held, berry_mesh)?;
    let volume = ground_pol.volume;
    let dielectric_inf = static_dielectric_from_held(
        &eq_prob,
        &eq_held,
        request.dielectric_kernel,
        request.dielectric_tda,
    )?;

    // 2. Single pass over displaced geometries: reuse each Held state for forces, Berry phase, & eps_inf.
    let n = 3 * natoms;
    let mut fc = DMatrix::<f64>::zeros(n, n);
    let mut z_raw = vec![[[0.0f64; 3]; 3]; natoms];
    let mut dalpha_dr = vec![[[[0.0f64; 3]; 3]; 3]; natoms];
    let eps_to_alpha = volume / (4.0 * PI);

    let atoms_to_run = if request.use_translational_invariance && natoms >= 2 {
        natoms - 1
    } else {
        natoms
    };

    for atom in 0..atoms_to_run {
        for beta in 0..3 {
            let pp = displaced_problem(&eq_prob, atom, beta, h);
            let pm = displaced_problem(&eq_prob, atom, beta, -h);

            let (out_p, held_p) = solve_kept::<R>(ctx, &pp)?;
            if !out_p.converged {
                return Err(invalid("displaced periodic SCF (+h) did not converge"));
            }
            let fp = held_p.derivatives(false)?.forces;
            let pol_p = polarization_from_held(ctx, &pp, &held_p, berry_mesh)?;

            let (out_m, held_m) = solve_kept::<R>(ctx, &pm)?;
            if !out_m.converged {
                return Err(invalid("displaced periodic SCF (-h) did not converge"));
            }
            let fm = held_m.derivatives(false)?.forces;
            let pol_m = polarization_from_held(ctx, &pm, &held_m, berry_mesh)?;

            let col = 3 * atom + beta;
            for a2 in 0..natoms {
                for alpha in 0..3 {
                    fc[(3 * a2 + alpha, col)] = -(fp[a2][alpha] - fm[a2][alpha]) / (2.0 * h);
                }
            }

            let delta_p = folded_delta_polarization(&ground_pol, &pol_p, &pol_m)?;
            for alpha in 0..3 {
                z_raw[atom][alpha][beta] = volume * delta_p[alpha] / (2.0 * h);
            }

            if request.compute_raman {
                let ep = static_dielectric_from_held(
                    &pp,
                    &held_p,
                    request.dielectric_kernel,
                    request.dielectric_tda,
                )?;
                let em = static_dielectric_from_held(
                    &pm,
                    &held_m,
                    request.dielectric_kernel,
                    request.dielectric_tda,
                )?;
                for a in 0..3 {
                    for b in 0..3 {
                        dalpha_dr[atom][beta][a][b] =
                            eps_to_alpha * (ep[a][b] - em[a][b]) / (2.0 * h);
                    }
                }
            }
        }
    }

    // Complete last atom by exact translational invariance when enabled.
    if atoms_to_run < natoms {
        let last = natoms - 1;
        for beta in 0..3 {
            let col_last = 3 * last + beta;
            for row in 0..n {
                let mut sum = 0.0;
                for atom in 0..last {
                    sum += fc[(row, 3 * atom + beta)];
                }
                fc[(row, col_last)] = -sum;
            }
            for alpha in 0..3 {
                let mut sum_z = 0.0;
                for atom in 0..last {
                    sum_z += z_raw[atom][alpha][beta];
                }
                z_raw[last][alpha][beta] = -sum_z;
            }
            if request.compute_raman {
                for a in 0..3 {
                    for b in 0..3 {
                        let mut sum_da = 0.0;
                        for atom in 0..last {
                            sum_da += dalpha_dr[atom][beta][a][b];
                        }
                        dalpha_dr[last][beta][a][b] = -sum_da;
                    }
                }
            }
        }
    }

    let sum_rule = acoustic_sum_rule(&z_raw);
    let born_used = if request.impose_asr {
        impose_asr(&z_raw)
    } else {
        z_raw.clone()
    };

    let nac_params = request.nac.then(|| NacParams {
        q_direction: request.q_direction,
        volume_bohr3: volume,
        born_charges: born_used.clone(),
        dielectric_inf,
    });
    let modes = solve_normal_modes(&fc, &masses_amu, None, nac_params.as_ref())?;
    let ir = ir_intensities(&modes, &born_used)?;
    let raman = if request.compute_raman {
        Some(raman_activities(&modes, &dalpha_dr)?)
    } else {
        None
    };

    let force_constants = (0..n)
        .map(|r| (0..n).map(|c| fc[(r, c)]).collect())
        .collect();

    Ok(PeriodicSpectroscopyResult {
        force_constants,
        volume_bohr3: volume,
        masses_amu,
        born_charges: born_used,
        sum_rule,
        dielectric_inf,
        dalpha_dr_au: request.compute_raman.then_some(dalpha_dr),
        modes,
        ir,
        raman,
    })
}
