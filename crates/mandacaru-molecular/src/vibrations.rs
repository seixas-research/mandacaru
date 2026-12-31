//! Molecular vibrational frequencies, Infrared (IR), and Raman spectroscopy for `NAO` (and
//! general molecular bases).
//!
//! Computes:
//! - $3N\times 3N$ Cartesian Hessian $K_{\kappa\alpha,\kappa'\beta} = -\partial F_{\kappa\alpha}/\partial R_{\kappa'\beta}$
//!   via central finite differences of analytical nuclear forces.
//! - Born effective charges $Z^*_{\kappa,\alpha\beta} = \partial\mu_\alpha/\partial R_{\kappa\beta}$
//!   from the same displaced SCF states (zero extra SCF runs!).
//! - Static molecular polarizability $\alpha_{\alpha\beta}$ and its Cartesian derivatives
//!   $\partial\alpha_{\alpha\beta}/\partial R_{\kappa\gamma}$ (via finite electric fields at the
//!   displaced geometries when Raman is requested), yielding Placzek Raman tensors, powder-averaged
//!   activities, and depolarization ratios.

use crate::born_charges::{acoustic_sum_rule, impose_asr, AcousticSumRule};
use crate::nlo::{apply_electric_field, NloMethod};
use crate::real::MolecularReal;
use crate::spectroscopy::{
    atomic_mass_amu, broaden_spectrum, ir_intensities, raman_activities, solve_normal_modes,
    Broadening, IrMode, RamanMode, VibrationalModes,
};
use crate::{invalid, multipoles, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_math::{Geometry, LengthUnit, Result};
use nalgebra::DMatrix;

/// Request options for molecular vibrational, IR, and Raman spectroscopy.
#[derive(Clone, Debug)]
pub struct MolecularSpectroscopyRequest {
    /// Nuclear displacement step (Bohr) for Hessian, $Z^*$, and $\partial\alpha/\partial R$ (default `0.01`).
    pub displacement: f64,
    /// Uniform electric field step (Ha/Bohr) for finite-field polarizability $\alpha$ (default `0.002`).
    pub field_step: f64,
    /// Whether to compute Raman tensors and activities (in addition to vibrations + IR).
    pub compute_raman: bool,
    /// Optional custom atomic masses in amu (defaults to standard IUPAC atomic weights).
    pub masses_amu: Option<Vec<f64>>,
    /// Enforce Acoustic Sum Rule on molecular Born effective charges before IR evaluation.
    pub impose_asr: bool,
    /// SCF convergence options.
    pub scf_options: ScfOptions,
    /// Origin for dipole moment evaluation (Bohr).
    pub origin: [f64; 3],
}

impl Default for MolecularSpectroscopyRequest {
    fn default() -> Self {
        Self {
            displacement: 0.01,
            field_step: 0.002,
            compute_raman: true,
            masses_amu: None,
            impose_asr: true,
            scf_options: ScfOptions {
                tolerance: 1e-10,
                max_iterations: 300,
                ..ScfOptions::default()
            },
            origin: [0.0, 0.0, 0.0],
        }
    }
}

/// Complete molecular vibrational, IR, and optional Raman spectroscopy output.
#[derive(Clone, Debug)]
pub struct MolecularSpectroscopyResult {
    /// Cartesian force-constant matrix $K$ ($3N\times 3N$, Ha/Bohr²).
    pub force_constants: Vec<Vec<f64>>,
    /// Normal modes (frequencies and mass-weighted eigenvectors).
    pub modes: VibrationalModes,
    /// Born effective charges $Z^*_{\kappa,\alpha\beta}$ (units of $e$).
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// Acoustic sum rule diagnostic on raw Born effective charges.
    pub sum_rule: AcousticSumRule,
    /// Mode-resolved IR intensities.
    pub ir: Vec<IrMode>,
    /// Equilibrium static polarizability tensor $\alpha_{\alpha\beta}$ ($\text{Bohr}^3$), if Raman requested.
    pub polarizability_au: Option<[[f64; 3]; 3]>,
    /// Mode-resolved Placzek Raman activities and depolarization ratios, if Raman requested.
    pub raman: Option<Vec<RamanMode>>,
}

impl MolecularSpectroscopyResult {
    /// Broadened IR spectrum (in $\text{km/mol} \cdot \text{cm}$) on `grid_cm1`.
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

    /// Broadened powder-averaged Raman spectrum ($\text{\AA}^4/\text{amu} \cdot \text{cm}$) on `grid_cm1`.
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
        return Err(invalid("molecular spectroscopy SCF did not converge"));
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

/// Static molecular polarizability tensor $\alpha_{ab} = \partial\mu_a / \partial\mathcal{E}_b$ ($\text{Bohr}^3$)
/// by central finite electric fields $\pm \mathcal{E}$.
fn static_polarizability<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    method: &NloMethod,
    particles: [usize; 2],
    scf_options: &ScfOptions,
    origin: [f64; 3],
    field_step: f64,
) -> Result<[[f64; 3]; 3]> {
    let geom = integrals.geometry.clone();
    let mut alpha = [[0.0f64; 3]; 3];
    for b in 0..3 {
        let mut fp = [0.0; 3];
        let mut fm = [0.0; 3];
        fp[b] = field_step;
        fm[b] = -field_step;

        let mut ip = R::continue_at(integrals, geom.clone())?;
        apply_electric_field(&mut ip, fp, origin)?;
        let sp = solve_scf(&ip, method, particles, scf_options)?;
        let mp = multipoles::dipole_moment(&ip, &sp.densities, origin)?;

        let mut im = R::continue_at(integrals, geom.clone())?;
        apply_electric_field(&mut im, fm, origin)?;
        let sm = solve_scf(&im, method, particles, scf_options)?;
        let mm = multipoles::dipole_moment(&im, &sm.densities, origin)?;

        for a in 0..3 {
            alpha[a][b] = (mp[a] - mm[a]) / (2.0 * field_step);
        }
    }
    for a in 0..3 {
        for b in (a + 1)..3 {
            let avg = 0.5 * (alpha[a][b] + alpha[b][a]);
            alpha[a][b] = avg;
            alpha[b][a] = avg;
        }
    }
    Ok(alpha)
}

/// Compute molecular vibrational modes, IR intensities, and optional Raman activities.
pub fn molecular_ir_raman<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    method: &NloMethod,
    particles: [usize; 2],
    request: &MolecularSpectroscopyRequest,
) -> Result<MolecularSpectroscopyResult> {
    let h = request.displacement;
    if !(h.is_finite() && h > 0.0 && h <= 0.2) {
        return Err(invalid(
            "displacement step must be finite and in (0, 0.2] Bohr",
        ));
    }
    let natoms = integrals.geometry.numbers().len();
    if natoms == 0 {
        return Err(invalid("molecule has no atoms"));
    }
    let masses_amu = match &request.masses_amu {
        Some(m) if m.len() == natoms => m.clone(),
        Some(_) => return Err(invalid("custom masses length must match atom count")),
        None => integrals
            .geometry
            .numbers()
            .iter()
            .map(|&z| atomic_mass_amu(z))
            .collect::<Result<Vec<_>>>()?,
    };

    let n = 3 * natoms;
    let mut fc = DMatrix::<f64>::zeros(n, n);
    let mut z_raw = vec![[[0.0f64; 3]; 3]; natoms];
    let mut dalpha_dr = vec![[[[0.0f64; 3]; 3]; 3]; natoms];

    let eq_alpha = if request.compute_raman {
        Some(static_polarizability(
            integrals,
            method,
            particles,
            &request.scf_options,
            request.origin,
            request.field_step,
        )?)
    } else {
        None
    };

    for atom in 0..natoms {
        for beta in 0..3 {
            let gp = displaced_geometry(&integrals.geometry, atom, beta, h)?;
            let gm = displaced_geometry(&integrals.geometry, atom, beta, -h)?;
            let ip = R::continue_at(integrals, gp)?;
            let im = R::continue_at(integrals, gm)?;

            let sp = solve_scf(&ip, method, particles, &request.scf_options)?;
            let sm = solve_scf(&im, method, particles, &request.scf_options)?;

            let grad_p = ip.gradient(&sp)?;
            let grad_m = im.gradient(&sm)?;
            let gp_s = grad_p.total.as_slice();
            let gm_s = grad_m.total.as_slice();
            let col = 3 * atom + beta;
            for row in 0..n {
                // Force F = -grad E, so K = -dF/dR = +d(grad E)/dR.
                fc[(row, col)] = (gp_s[row].report() - gm_s[row].report()) / (2.0 * h);
            }

            let mp = multipoles::dipole_moment(&ip, &sp.densities, request.origin)?;
            let mm = multipoles::dipole_moment(&im, &sm.densities, request.origin)?;
            for alpha in 0..3 {
                z_raw[atom][alpha][beta] = (mp[alpha] - mm[alpha]) / (2.0 * h);
            }

            if request.compute_raman {
                let ap = static_polarizability(
                    &ip,
                    method,
                    particles,
                    &request.scf_options,
                    request.origin,
                    request.field_step,
                )?;
                let am = static_polarizability(
                    &im,
                    method,
                    particles,
                    &request.scf_options,
                    request.origin,
                    request.field_step,
                )?;
                for a in 0..3 {
                    for b in 0..3 {
                        dalpha_dr[atom][beta][a][b] = (ap[a][b] - am[a][b]) / (2.0 * h);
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

    let modes = solve_normal_modes(&fc, &masses_amu, Some(integrals.geometry.positions()), None)?;
    let ir = ir_intensities(&modes, &born_used)?;
    let raman = if request.compute_raman {
        Some(raman_activities(&modes, &dalpha_dr)?)
    } else {
        None
    };
    let force_constants = (0..n)
        .map(|r| (0..n).map(|c| fc[(r, c)]).collect())
        .collect();

    Ok(MolecularSpectroscopyResult {
        force_constants,
        modes,
        born_charges: born_used,
        sum_rule,
        ir,
        polarizability_au: eq_alpha,
        raman,
    })
}
