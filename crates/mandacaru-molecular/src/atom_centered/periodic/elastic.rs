//! Automated crystal elastic constants $C_{ij}$ in Voigt notation for periodic `NAO-AE` DFT.
//!
//! Features:
//! - Automatic space-group & point-group detection via [`mandacaru_periodic::space_group::detect`]
//!   to select the minimal set of symmetry-independent deformations.
//! - Both **Lagrangian** ($\mathbf{F} = (\mathbf{I} + 2\boldsymbol{\eta})^{1/2}$ with second
//!   Piola–Kirchhoff stress) and **Eulerian** ($\mathbf{F} = \mathbf{I} + \boldsymbol{\eta}$)
//!   strain conventions.
//! - Primary **stress–strain** method using Mandacaru's analytical `NAO-AE` stress tensor, with
//!   optional fixed-cell internal atomic coordinate relaxation (`relax_ions = true`) to distinguish
//!   clamped-ion vs. relaxed-ion $C_{ij}$.
//! - Secondary **energy–strain** quadratic curvature method as a fallback / independent cross-check.
//! - Voigt, Reuss, and Hill mechanical moduli ($B, G, E, \nu$, Pugh ratio, universal anisotropy)
//!   and Born mechanical stability criteria.

use super::driver::{solve_with_forces, Problem};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{Context, Result};
use mandacaru_periodic::elastic::{
    analyze_elastic_tensor, apply_deformation, conjugate_voigt_stress, deformation_gradient,
    fit_chosen_energy_strain, fit_chosen_stress_strain, fit_stiffness_energy_strain,
    fit_stiffness_stress_strain, minimal_energy_strains, minimal_stress_strains, stress_to_voigt,
    undetermined_elastic_analysis, BornStability, MechanicalModuli, StrainConvention,
    HARTREE_PER_BOHR3_TO_GPA,
};
use mandacaru_periodic::space_group::{self, CrystalSystem, Magnetism, Structure, Tolerances};
use nalgebra::{Matrix3, Matrix6};

/// Fitting formulation for elastic constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElasticMethod {
    /// Linear least-squares fit of analytical stress vs. applied strain (primary).
    StressStrain,
    /// Quadratic fit of total energy vs. applied strain (fallback / cross-check).
    EnergyStrain,
}

impl ElasticMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StressStrain => "stress_strain",
            Self::EnergyStrain => "energy_strain",
        }
    }
}

/// Request options for periodic `NAO-AE` elastic tensor calculation.
#[derive(Clone, Debug)]
pub struct ElasticRequest {
    pub method: ElasticMethod,
    pub convention: StrainConvention,
    /// Positive strain amplitudes (e.g. `[0.005]` for $\pm 0.005$, or `[0.005, 0.010]`).
    pub strains: Vec<f64>,
    /// Use detected space-group symmetry to minimize independent deformations and symmetrize $C_{ij}$.
    pub use_symmetry: bool,
    /// Relax internal atomic coordinates at fixed strained cell (relaxed-ion vs. clamped-ion $C_{ij}$).
    pub relax_ions: bool,
    /// Force convergence threshold (Ha/Bohr) for internal atomic relaxation when `relax_ions = true`.
    pub force_tolerance: f64,
    /// Maximum internal ionic relaxation steps per strained cell.
    pub max_relax_steps: usize,
    /// The Voigt strain directions to deform along; `None` takes the set that determines the
    /// whole tensor. With chosen directions the entries they do not determine are NaN (as are the
    /// compliance, moduli and stability then), and each deformed cell keeps the space group its
    /// strain preserves (when the problem uses symmetry) instead of none.
    pub directions: Option<Vec<[f64; 6]>>,
}

impl Default for ElasticRequest {
    fn default() -> Self {
        Self {
            method: ElasticMethod::StressStrain,
            convention: StrainConvention::Lagrangian,
            strains: vec![0.005],
            use_symmetry: true,
            relax_ions: false,
            force_tolerance: 1e-4,
            max_relax_steps: 30,
            directions: None,
        }
    }
}

/// Full output of a periodic `NAO-AE` elastic tensor calculation.
#[derive(Clone, Debug)]
pub struct ElasticResult {
    /// Symmetric $6\times 6$ stiffness tensor $C_{ij}$ in atomic units (Hartree / Bohr³).
    pub stiffness_au: [[f64; 6]; 6],
    /// Symmetric $6\times 6$ stiffness tensor $C_{ij}$ in GPa.
    pub stiffness_gpa: [[f64; 6]; 6],
    /// Symmetric $6\times 6$ compliance tensor $S_{ij} = C^{-1}$ in $\text{GPa}^{-1}$.
    pub compliance_inv_gpa: [[f64; 6]; 6],
    /// Derived Voigt, Reuss, and Hill mechanical moduli in GPa (dimensionless for $\nu$, Pugh, $A^U$).
    pub moduli_gpa: MechanicalModuli,
    /// Born mechanical stability check (in GPa).
    pub stability: BornStability,
    /// Equilibrium residual Cauchy stress in Voigt notation (GPa).
    pub equilibrium_stress_gpa: [f64; 6],
    /// Equilibrium cell volume ($\text{Bohr}^3$).
    pub volume_bohr3: f64,
    /// Detected space group number (1..=230).
    pub space_group_number: usize,
    /// Detected international Hermann-Mauguin space-group symbol.
    pub space_group_symbol: String,
    /// Detected crystal system name.
    pub crystal_system: String,
    /// Detected point group symbol.
    pub point_group: String,
    /// Detected Laue class symbol.
    pub laue_class: String,
    /// Minimal independent Voigt strain directions used.
    pub strain_directions: Vec<[f64; 6]>,
    /// Number of strained cell evaluations performed.
    pub deformed_runs: usize,
    /// RMS fit residual (GPa).
    pub fit_residual_gpa: f64,
    /// Method (`"stress_strain"` or `"energy_strain"`).
    pub method: &'static str,
    /// Strain convention (`"lagrangian"` or `"eulerian"`).
    pub convention: &'static str,
    /// Whether internal atomic coordinates were relaxed at each strained cell.
    pub relaxed_ions: bool,
    /// The clamped-ion tensor in GPa of a relaxed-ion run, fitted to the values each relaxation
    /// starts from; `None` when the ions were not relaxed (`stiffness_gpa` is then clamped-ion).
    pub clamped_stiffness_gpa: Option<[[f64; 6]; 6]>,
}

/// A strained cell after its ionic relaxation, and the clamped-ion values it started from.
struct Relaxed {
    energy: f64,
    stress: Option<[[f64; 3]; 3]>,
    clamped_energy: f64,
    clamped_stress: Option<[[f64; 3]; 3]>,
}

fn crystal_system_name(cs: CrystalSystem) -> &'static str {
    match cs {
        CrystalSystem::Triclinic => "triclinic",
        CrystalSystem::Monoclinic => "monoclinic",
        CrystalSystem::Orthorhombic => "orthorhombic",
        CrystalSystem::Tetragonal => "tetragonal",
        CrystalSystem::Trigonal => "trigonal",
        CrystalSystem::Hexagonal => "hexagonal",
        CrystalSystem::Cubic => "cubic",
    }
}

fn max_force_norm(forces: &[[f64; 3]]) -> f64 {
    forces
        .iter()
        .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
        .fold(0.0f64, f64::max)
}

/// Fixed-cell internal atomic coordinate relaxation using damped BFGS / steepest-descent with
/// backtracking line search on analytical `NAO-AE` forces.
fn relax_internal_positions<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    f_tol: f64,
    max_steps: usize,
    need_stress: bool,
) -> Result<Relaxed> {
    let natoms = problem.positions.len();
    let n = 3 * natoms;
    let mut current = problem.clone();
    current.options.save_state = None;
    current.options.load_state = None;

    let (mut out, analytic) = solve_with_forces::<R>(ctx, &current, true, need_stress)?;
    if !out.converged {
        return Err(invalid("SCF did not converge at strained cell"));
    }
    let (mut forces, mut stress) = analytic.ok_or_else(|| invalid("missing analytical forces"))?;
    let (clamped_energy, clamped_stress) = (out.energy, stress);
    if max_force_norm(&forces) <= f_tol || natoms <= 1 || max_steps == 0 {
        return Ok(Relaxed {
            energy: out.energy,
            stress,
            clamped_energy,
            clamped_stress,
        });
    }

    // Standard BFGS inverse Hessian H (3N x 3N), initialized to `alpha0 * I`.
    let mut h_inv = nalgebra::DMatrix::<f64>::identity(n, n) * 1.5;
    let max_step_bohr = 0.15;

    for step in 0..max_steps {
        // No step follows the last one: its trial needs the energy alone.
        let last = step + 1 == max_steps;
        let mut g = nalgebra::DVector::<f64>::zeros(n);
        for a in 0..natoms {
            for k in 0..3 {
                g[3 * a + k] = -forces[a][k];
            }
        }
        // Remove net drift so center of mass remains fixed.
        let mut drift = [0.0f64; 3];
        for a in 0..natoms {
            for k in 0..3 {
                drift[k] += g[3 * a + k];
            }
        }
        for a in 0..natoms {
            for k in 0..3 {
                g[3 * a + k] -= drift[k] / natoms as f64;
            }
        }

        let mut p = -(&h_inv * &g);
        if p.dot(&g) >= 0.0 {
            h_inv = nalgebra::DMatrix::<f64>::identity(n, n) * 1.5;
            p = -(&h_inv * &g);
        }
        // Cap maximum atomic displacement per step.
        let mut max_disp = 0.0f64;
        for a in 0..natoms {
            let d = (p[3 * a].powi(2) + p[3 * a + 1].powi(2) + p[3 * a + 2].powi(2)).sqrt();
            max_disp = max_disp.max(d);
        }
        if max_disp > max_step_bohr {
            p *= max_step_bohr / max_disp;
        }

        // Backtracking line search ensuring energy decrease.
        let mut alpha = 1.0;
        let mut accepted = None;
        for _ls in 0..6 {
            let mut trial = current.clone();
            for a in 0..natoms {
                for k in 0..3 {
                    trial.positions[a][k] += alpha * p[3 * a + k];
                }
            }
            let (t_out, t_an) = solve_with_forces::<R>(ctx, &trial, !last, false)?;
            if t_out.converged && t_out.energy <= out.energy + 1e-9 {
                let t_forces = if last {
                    forces.clone()
                } else {
                    t_an.ok_or_else(|| invalid("missing analytical forces"))?.0
                };
                accepted = Some((trial, t_out, t_forces, alpha));
                break;
            }
            alpha *= 0.4;
        }
        let Some((next_prob, next_out, next_forces, used_alpha)) = accepted else {
            break;
        };

        let s = p * used_alpha;
        let mut g_next = nalgebra::DVector::<f64>::zeros(n);
        for a in 0..natoms {
            for k in 0..3 {
                g_next[3 * a + k] = -next_forces[a][k];
            }
        }
        let y = &g_next - &g;
        let sy = s.dot(&y);
        if sy > 1e-12 {
            let rho = 1.0 / sy;
            let eye = nalgebra::DMatrix::<f64>::identity(n, n);
            let v = &eye - rho * (&s * y.transpose());
            h_inv = &v * &h_inv * v.transpose() + rho * (&s * s.transpose());
        }

        current = next_prob;
        out = next_out;
        forces = next_forces;
        if max_force_norm(&forces) <= f_tol {
            break;
        }
    }

    if need_stress {
        let (final_out, final_an) = solve_with_forces::<R>(ctx, &current, true, true)?;
        if !final_out.converged {
            return Err(invalid("final relaxed strained-cell SCF did not converge"));
        }
        let (_, final_stress) = final_an.ok_or_else(|| invalid("missing analytical stress"))?;
        out = final_out;
        stress = final_stress;
    }
    Ok(Relaxed {
        energy: out.energy,
        stress,
        clamped_energy,
        clamped_stress,
    })
}

/// Compute the symmetric $6\times 6$ elastic stiffness tensor $C_{ij}$, derived Voigt/Reuss/Hill
/// mechanical moduli, and Born stability criteria for a 3D `NAO-AE` crystal.
pub fn elastic_constants<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &ElasticRequest,
) -> Result<ElasticResult> {
    problem.require_periodic("elastic constants")?;
    if request.strains.is_empty()
        || request
            .strains
            .iter()
            .any(|&s| !s.is_finite() || s <= 0.0 || s > 0.05)
    {
        return Err(invalid(
            "elastic strain amplitudes must be non-empty, finite, and in (0, 0.05]",
        ));
    }
    let natoms = problem.numbers.len();
    if natoms == 0 {
        return Err(invalid("crystal has no atoms"));
    }

    let chosen = request.directions.as_deref();
    if chosen.is_some_and(|list| {
        list.is_empty()
            || list
                .iter()
                .any(|d| d.iter().any(|v| !v.is_finite()) || d.iter().all(|v| *v == 0.))
    }) {
        return Err(invalid(
            "chosen strain directions must be non-empty, finite and nonzero",
        ));
    }
    // The deformed cells of the full set are solved without symmetry; those of chosen directions
    // keep what the problem asks for, and the group is detected on each strained cell.
    let deformed_symmetry = chosen.is_some() && problem.options.symmetry;

    // Detect crystal space group & point group via the canonical `space_group::detect`.
    let labels: Vec<u32> = problem.numbers.iter().map(|&z| u32::from(z)).collect();
    let structure = Structure::from_positions(problem.cell, &problem.positions, &labels)?;
    let detection = space_group::detect(ctx, &structure, &Magnetism::None, Tolerances::default())?;
    let crystal_system = detection.operations.point_group.crystal_system;
    let lattice_cols = *structure.lattice();
    let inv_lattice = lattice_cols
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice"))?;
    let volume = lattice_cols.determinant().abs();

    let cart_rotations: Vec<Matrix3<f64>> = if request.use_symmetry {
        detection
            .operations
            .rotations
            .iter()
            .map(|r| lattice_cols * r.map(|v| v as f64) * inv_lattice)
            .collect()
    } else {
        vec![Matrix3::identity()]
    };

    // Equilibrium evaluation (energy and stress).
    let (eq_out, eq_an) = solve_with_forces::<R>(ctx, problem, false, true)?;
    if !eq_out.converged {
        return Err(invalid("equilibrium periodic NAO-AE SCF did not converge"));
    }
    let eq_stress_3x3 = eq_an
        .and_then(|(_, s)| s)
        .ok_or_else(|| invalid("equilibrium analytical stress unavailable"))?;
    let eq_stress_voigt = stress_to_voigt(&eq_stress_3x3);
    let eq_energy = eq_out.energy;

    let mut deformed_runs = 0usize;
    let mut clamped_au: Option<Matrix6<f64>> = None;
    let (strain_directions, c_au, residual_au) = match request.method {
        ElasticMethod::StressStrain => {
            let dirs =
                chosen.map_or_else(|| minimal_stress_strains(&cart_rotations), <[_]>::to_vec);
            let mut samples: Vec<([f64; 6], [f64; 6])> = Vec::new();
            let mut clamped_samples: Vec<([f64; 6], [f64; 6])> = Vec::new();
            for &dir in &dirs {
                for &amp in &request.strains {
                    let sp_vec: [f64; 6] = std::array::from_fn(|i| amp * dir[i]);
                    let sm_vec: [f64; 6] = std::array::from_fn(|i| -amp * dir[i]);
                    let fp = deformation_gradient(&sp_vec, request.convention)?;
                    let fm = deformation_gradient(&sm_vec, request.convention)?;

                    let mut prob_p = problem.clone();
                    (prob_p.cell, prob_p.positions) =
                        apply_deformation(&problem.cell, &problem.positions, &fp);
                    prob_p.options.symmetry = deformed_symmetry;
                    prob_p.options.save_state = None;
                    prob_p.options.load_state = None;

                    let mut prob_m = problem.clone();
                    (prob_m.cell, prob_m.positions) =
                        apply_deformation(&problem.cell, &problem.positions, &fm);
                    prob_m.options.symmetry = deformed_symmetry;
                    prob_m.options.save_state = None;
                    prob_m.options.load_state = None;

                    let (mut clamped_p, mut clamped_m) = (None, None);
                    let sig_p_3x3 = if request.relax_ions {
                        let relaxed = relax_internal_positions::<R>(
                            ctx,
                            &prob_p,
                            request.force_tolerance,
                            request.max_relax_steps,
                            true,
                        )?;
                        clamped_p = relaxed.clamped_stress;
                        relaxed
                            .stress
                            .ok_or_else(|| invalid("missing relaxed stress"))?
                    } else {
                        let (out_p, an_p) = solve_with_forces::<R>(ctx, &prob_p, false, true)?;
                        if !out_p.converged {
                            return Err(invalid("strained-cell SCF (+amp) did not converge"));
                        }
                        an_p.and_then(|(_, s)| s)
                            .ok_or_else(|| invalid("missing strained-cell stress"))?
                    };

                    let sig_m_3x3 = if request.relax_ions {
                        let relaxed = relax_internal_positions::<R>(
                            ctx,
                            &prob_m,
                            request.force_tolerance,
                            request.max_relax_steps,
                            true,
                        )?;
                        clamped_m = relaxed.clamped_stress;
                        relaxed
                            .stress
                            .ok_or_else(|| invalid("missing relaxed stress"))?
                    } else {
                        let (out_m, an_m) = solve_with_forces::<R>(ctx, &prob_m, false, true)?;
                        if !out_m.converged {
                            return Err(invalid("strained-cell SCF (-amp) did not converge"));
                        }
                        an_m.and_then(|(_, s)| s)
                            .ok_or_else(|| invalid("missing strained-cell stress"))?
                    };
                    deformed_runs += 2;

                    let sp_voigt = conjugate_voigt_stress(&sig_p_3x3, &fp, request.convention)?;
                    let sm_voigt = conjugate_voigt_stress(&sig_m_3x3, &fm, request.convention)?;
                    // Central difference cancels residual stress sigma_0 and quadratic O(eps^2) error.
                    let half_diff: [f64; 6] =
                        std::array::from_fn(|i| 0.5 * (sp_voigt[i] - sm_voigt[i]));
                    samples.push((sp_vec, half_diff));
                    if let (Some(plus), Some(minus)) = (clamped_p, clamped_m) {
                        let plus = conjugate_voigt_stress(&plus, &fp, request.convention)?;
                        let minus = conjugate_voigt_stress(&minus, &fm, request.convention)?;
                        clamped_samples
                            .push((sp_vec, std::array::from_fn(|i| 0.5 * (plus[i] - minus[i]))));
                    }
                }
            }
            let fit = if chosen.is_some() {
                fit_chosen_stress_strain
            } else {
                fit_stiffness_stress_strain
            };
            let (c, res) = fit(&samples, &cart_rotations)?;
            if request.relax_ions {
                clamped_au = Some(fit(&clamped_samples, &cart_rotations)?.0);
            }
            (dirs, c, res)
        }
        ElasticMethod::EnergyStrain => {
            let dirs =
                chosen.map_or_else(|| minimal_energy_strains(&cart_rotations), <[_]>::to_vec);
            let mut curvatures: Vec<([f64; 6], f64)> = Vec::new();
            let mut clamped_curvatures: Vec<([f64; 6], f64)> = Vec::new();
            for &dir in &dirs {
                for &amp in &request.strains {
                    let sp_vec: [f64; 6] = std::array::from_fn(|i| amp * dir[i]);
                    let sm_vec: [f64; 6] = std::array::from_fn(|i| -amp * dir[i]);
                    let fp = deformation_gradient(&sp_vec, request.convention)?;
                    let fm = deformation_gradient(&sm_vec, request.convention)?;

                    let mut prob_p = problem.clone();
                    (prob_p.cell, prob_p.positions) =
                        apply_deformation(&problem.cell, &problem.positions, &fp);
                    prob_p.options.symmetry = deformed_symmetry;
                    prob_p.options.save_state = None;
                    prob_p.options.load_state = None;

                    let mut prob_m = problem.clone();
                    (prob_m.cell, prob_m.positions) =
                        apply_deformation(&problem.cell, &problem.positions, &fm);
                    prob_m.options.symmetry = deformed_symmetry;
                    prob_m.options.save_state = None;
                    prob_m.options.load_state = None;

                    let mut clamped_sum = 0.0;
                    let e_p = if request.relax_ions {
                        let relaxed = relax_internal_positions::<R>(
                            ctx,
                            &prob_p,
                            request.force_tolerance,
                            request.max_relax_steps,
                            false,
                        )?;
                        clamped_sum += relaxed.clamped_energy;
                        relaxed.energy
                    } else {
                        let (out_p, _) = solve_with_forces::<R>(ctx, &prob_p, false, false)?;
                        if !out_p.converged {
                            return Err(invalid("strained-cell SCF (+amp) did not converge"));
                        }
                        out_p.energy
                    };
                    let e_m = if request.relax_ions {
                        let relaxed = relax_internal_positions::<R>(
                            ctx,
                            &prob_m,
                            request.force_tolerance,
                            request.max_relax_steps,
                            false,
                        )?;
                        clamped_sum += relaxed.clamped_energy;
                        relaxed.energy
                    } else {
                        let (out_m, _) = solve_with_forces::<R>(ctx, &prob_m, false, false)?;
                        if !out_m.converged {
                            return Err(invalid("strained-cell SCF (-amp) did not converge"));
                        }
                        out_m.energy
                    };
                    deformed_runs += 2;

                    // (E(+h) + E(-h) - 2 E(0)) / (V_0 h^2) = dir^T C dir (linear stress term cancels).
                    let curv = (e_p + e_m - 2.0 * eq_energy) / (volume * amp * amp);
                    curvatures.push((dir, curv));
                    if request.relax_ions {
                        let curv = (clamped_sum - 2.0 * eq_energy) / (volume * amp * amp);
                        clamped_curvatures.push((dir, curv));
                    }
                }
            }
            let fit = if chosen.is_some() {
                fit_chosen_energy_strain
            } else {
                fit_stiffness_energy_strain
            };
            let (c, res) = fit(&curvatures, &cart_rotations)?;
            if request.relax_ions {
                clamped_au = Some(fit(&clamped_curvatures, &cart_rotations)?.0);
            }
            (dirs, c, res)
        }
    };

    let identity = detection.identify(&structure)?;
    let c_gpa: Matrix6<f64> = c_au * HARTREE_PER_BOHR3_TO_GPA;
    let (s_inv_gpa, moduli_gpa, stability) = if c_gpa.iter().all(|v| v.is_finite()) {
        analyze_elastic_tensor(&c_gpa, crystal_system)?
    } else {
        undetermined_elastic_analysis()
    };

    Ok(ElasticResult {
        stiffness_au: std::array::from_fn(|i| std::array::from_fn(|j| c_au[(i, j)])),
        stiffness_gpa: std::array::from_fn(|i| std::array::from_fn(|j| c_gpa[(i, j)])),
        compliance_inv_gpa: std::array::from_fn(|i| std::array::from_fn(|j| s_inv_gpa[(i, j)])),
        moduli_gpa,
        stability,
        equilibrium_stress_gpa: std::array::from_fn(|i| {
            eq_stress_voigt[i] * HARTREE_PER_BOHR3_TO_GPA
        }),
        volume_bohr3: volume,
        space_group_number: identity.number,
        space_group_symbol: identity.symbol.to_string(),
        crystal_system: crystal_system_name(crystal_system).to_string(),
        point_group: detection.operations.point_group.symbol.to_string(),
        laue_class: detection.operations.point_group.laue_class.to_string(),
        strain_directions,
        deformed_runs,
        fit_residual_gpa: residual_au * HARTREE_PER_BOHR3_TO_GPA,
        method: request.method.as_str(),
        convention: request.convention.as_str(),
        relaxed_ions: request.relax_ions,
        clamped_stiffness_gpa: clamped_au.map(|c| {
            std::array::from_fn(|i| std::array::from_fn(|j| c[(i, j)] * HARTREE_PER_BOHR3_TO_GPA))
        }),
    })
}
