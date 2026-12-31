//! Born effective charge tensors $Z^*_{\kappa,\alpha\beta}$ and molecular electric dipole moments
//! from converged variational quantum wavefunctions (VQE, ADAPT-VQE, VASQA, and VALSQA).
//!
//! Two formulations are supported (atomic units, elementary charge $e = 1$):
//! 1. **1-RDM dipole derivative (`DipoleDerivative`)**: computes the active-space 1-RDM of the
//!    converged variational state, folds it with frozen-core orbitals into the molecular dipole
//!    moment $\boldsymbol{\mu}(\mathbf{R})$, and differentiates with respect to nuclear
//!    displacements $\pm\delta$ along each Cartesian axis using gauge-matched orbitals and
//!    warm-started re-optimization of the converged ansatz sequence.
//! 2. **Finite-field force derivative (`FiniteFieldForce`)**: applies uniform external electric
//!    fields $\pm\mathcal{E}\hat{e}_\alpha$ (6 perturbed runs regardless of atom count),
//!    re-optimizes the variational parameters on the converged ansatz, evaluates exact analytic
//!    quantum forces $F_{\kappa\beta}$ via [`crate::response::gradient`], and computes
//!    $Z^*_{\kappa,\alpha\beta} = \partial F_{\kappa\beta} / \partial \mathcal{E}_\alpha$.

use crate::lagrangian::Ansatz;
use crate::model::{ModelProblem, ProblemOptions};
use crate::response;
use crate::{QuantumProblem, SolveOptions};
use mandacaru_math::{Geometry, LengthUnit, Result};
use mandacaru_models::spin::SpinRep;
use mandacaru_molecular::born_charges::{acoustic_sum_rule, impose_asr, AcousticSumRule};
use mandacaru_molecular::nlo::apply_electric_field;
use mandacaru_molecular::observables::ActiveDensity;
use mandacaru_molecular::real::MolecularReal;
use mandacaru_molecular::transform::Model;
use mandacaru_molecular::{invalid, multipoles, MeanField, MolecularIntegrals, ScfOptions};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Variational quantum algorithm family whose converged state produced the ansatz.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantumSolverKind {
    Vqe,
    AdaptVqe,
    Vasqa,
    Valsqa,
}

impl QuantumSolverKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vqe => "vqe",
            Self::AdaptVqe => "adapt-vqe",
            Self::Vasqa => "vasqa",
            Self::Valsqa => "valsqa",
        }
    }
}

/// Formulation for variational quantum Born effective charges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantumBornMethod {
    /// Central finite difference of 1-RDM molecular dipole moment with respect to nuclear
    /// displacements: $Z^*_{\kappa,\alpha\beta} = \partial \mu_\alpha / \partial R_{\kappa\beta}$.
    DipoleDerivative,
    /// Central finite difference of analytical quantum forces with respect to uniform electric
    /// field: $Z^*_{\kappa,\alpha\beta} = \partial F_{\kappa\beta} / \partial \mathcal{E}_\alpha$.
    FiniteFieldForce,
}

/// Request parameters for variational quantum Born effective charges.
#[derive(Clone, Debug)]
pub struct QuantumBornRequest {
    pub solver: QuantumSolverKind,
    pub method: QuantumBornMethod,
    /// Nuclear displacement step (Bohr) for `DipoleDerivative` (default `0.01`).
    pub displacement: f64,
    /// Electric field step (Ha/Bohr) for `FiniteFieldForce` (default `0.001`).
    pub field_step: f64,
    /// Origin for dipole moment evaluation (Bohr).
    pub origin: [f64; 3],
    /// Reference Hartree-Fock SCF options at perturbed geometries/fields.
    pub scf_options: ScfOptions,
    /// Return ASR-symmetrized tensors in `corrected`.
    pub impose_asr: bool,
}

impl Default for QuantumBornRequest {
    fn default() -> Self {
        Self {
            solver: QuantumSolverKind::Vqe,
            method: QuantumBornMethod::DipoleDerivative,
            displacement: 0.01,
            field_step: 0.001,
            origin: [0.0, 0.0, 0.0],
            scf_options: ScfOptions {
                tolerance: 1e-11,
                max_iterations: 300,
                ..ScfOptions::default()
            },
            impose_asr: false,
        }
    }
}

/// Result of a variational quantum Born effective charge calculation.
#[derive(Clone, Debug)]
pub struct QuantumBornResult {
    /// Raw Born effective charge tensors `charges[atom][field_axis][disp_axis]` (units of $e$).
    pub charges: Vec<[[f64; 3]; 3]>,
    /// ASR-corrected tensors when `impose_asr` is requested.
    pub corrected: Option<Vec<[[f64; 3]; 3]>>,
    /// Acoustic sum rule diagnostic on `charges`.
    pub sum_rule: AcousticSumRule,
    /// Variational solver name (`"vqe"`, `"adapt-vqe"`, `"vasqa"`, `"valsqa"`).
    pub solver: &'static str,
    /// Formulation used (`"dipole_derivative"` or `"finite_field_force"`).
    pub method: &'static str,
    /// Finite-difference step used (Bohr or Ha/Bohr).
    pub step: f64,
    /// Equilibrium molecular dipole moment from the converged quantum 1-RDM (e*Bohr).
    pub dipole: [f64; 3],
}

/// Evaluate the molecular electric dipole moment (e*Bohr) from a converged quantum statevector
/// via its active-space 1-RDM folded into the molecular reference.
pub fn quantum_dipole_moment<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    state: &[Complex<R>],
    origin: [f64; 3],
) -> Result<[f64; 3]> {
    let rdms = problem.rdms(state, false)?;
    let active = ActiveDensity {
        gamma: rdms.one.as_slice(),
        active: &model.orbital_indices,
        frozen: &model.frozen_indices,
        rotation: model.orbital_rotation.as_ref().map(|r| &r.matrix),
    };
    multipoles::dipole_moment_with_active(integrals, reference, active, origin)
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

/// Align perturbed reference orbitals to the equilibrium reference orbitals so the active-space
/// Hamiltonian and variational ansatz remain smooth and gauge-continuous across finite steps.
fn align_orbitals<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    eq_ref: &MeanField<R>,
    new_ref: &MeanField<R>,
) -> Result<DMatrix<Complex<R>>> {
    let old_orb = &eq_ref.model_orbitals;
    let new_orb = &new_ref.model_orbitals;
    let (perm, phases) = response::match_orbitals(
        &integrals.context,
        old_orb,
        new_orb,
        eq_ref.particles,
        R::constant(0.5),
    )?;
    let nrows = new_orb.nrows();
    let ncols = new_orb.ncols();
    let mut aligned = DMatrix::<Complex<R>>::zeros(nrows, ncols);
    for (i, (&j, &phase)) in perm.iter().zip(&phases).enumerate() {
        for r in 0..nrows {
            aligned[(r, i)] = new_orb[(r, j)] * phase;
        }
    }
    Ok(aligned)
}

/// Build the displaced/perturbed active-space `Model<R>` matching the equilibrium `model`
/// (same frozen/active indices, orbital rotation, and gauge-matched reference orbitals).
fn perturbed_model<R: MolecularReal>(
    new_integrals: &MolecularIntegrals<R>,
    eq_ref: &MeanField<R>,
    new_ref: &MeanField<R>,
    eq_model: &Model<R>,
) -> Result<Model<R>> {
    let aligned = align_orbitals(new_integrals, eq_ref, new_ref)?;
    let rotated = if let Some(rot) = &eq_model.orbital_rotation {
        let r_orb = aligned * &rot.matrix;
        new_ref.model_in_orbitals(new_integrals, &r_orb)?
    } else {
        new_ref.model_in_orbitals(new_integrals, &aligned)?
    };
    let m_total = new_integrals.m();
    if eq_model.frozen_indices.is_empty() && eq_model.orbital_indices.len() == m_total {
        let mut out = rotated;
        out.orbital_indices = eq_model.orbital_indices.clone();
        out.frozen_indices = eq_model.frozen_indices.clone();
        out.orbital_rotation = eq_model.orbital_rotation.clone();
        out.orbital_irreps = eq_model.orbital_irreps.clone();
        Ok(out)
    } else {
        let mut reduced = rotated.reduce(
            &new_integrals.context,
            &eq_model.frozen_indices,
            &eq_model.orbital_indices,
        )?;
        reduced.orbital_rotation = eq_model.orbital_rotation.clone();
        reduced.orbital_irreps = eq_model.orbital_irreps.clone();
        Ok(reduced)
    }
}

fn solve_reference<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    eq_ref: &MeanField<R>,
    options: &ScfOptions,
) -> Result<MeanField<R>> {
    let method = match eq_ref.method {
        SpinRep::Restricted => "rhf",
        SpinRep::Unrestricted => "uhf",
        SpinRep::Spinor => "ghf",
    };
    let mf = integrals.mean_field(method, eq_ref.particles, options)?;
    if !mf.converged {
        return Err(invalid(
            "reference Hartree-Fock SCF did not converge at perturbed configuration",
        ));
    }
    Ok(mf)
}

/// Re-optimize a fixed variational ansatz sequence `(indices, warm_parameters)` on a perturbed
/// `QuantumProblem<R>` (smooth fixed-architecture response for VQE, ADAPT-VQE, VASQA, and VALSQA).
fn reoptimize_sequence<R: MolecularReal>(
    problem: &QuantumProblem<R>,
    solver: QuantumSolverKind,
    base_options: &SolveOptions<R>,
    indices: &[usize],
    warm_parameters: &[R],
) -> Result<(Vec<R>, Vec<Complex<R>>)> {
    if indices.is_empty() {
        let state = problem.prepare_state(&[], &[], base_options.trotter)?;
        return Ok((Vec::new(), state.as_slice().to_vec()));
    }
    let init: Vec<R> = if warm_parameters.len() == indices.len() {
        warm_parameters.to_vec()
    } else {
        vec![R::ZERO; indices.len()]
    };
    let is_full_vqe = solver == QuantumSolverKind::Vqe
        && indices.len() == problem.pool.len()
        && indices.iter().enumerate().all(|(i, &idx)| i == idx);
    if is_full_vqe {
        let mut opts = base_options.clone();
        opts.adapt = false;
        opts.prune = false;
        opts.tetris = false;
        opts.checkpoint = None;
        opts.hessian = None;
        let res = problem.solve(&opts, Some(&init))?;
        return Ok((res.parameters, res.state.as_slice().to_vec()));
    }
    let mut opts = base_options.clone();
    // Replay the exact converged operator sequence and relax its parameters without growing:
    // setting `max_growth = indices.len()` and a huge gradient tolerance guarantees seed
    // relaxation of the fixed architecture without adding new operators.
    opts.adapt = true;
    opts.prune = false;
    opts.tetris = false;
    opts.checkpoint = None;
    opts.hessian = None;
    opts.continuation = false;
    opts.max_growth = indices.len();
    opts.gradient_tolerance = Some(1e30);
    let res = problem.solve_sequence(&opts, Some(&init), Some(indices))?;
    Ok((res.parameters, res.state.as_slice().to_vec()))
}

/// Compute Born effective charge tensors $Z^*_{\kappa,\alpha\beta}$ (in units of $e$) from a
/// converged variational quantum state (VQE, ADAPT-VQE, VASQA, or VALSQA).
#[allow(clippy::too_many_arguments)]
pub fn born_effective_charges<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    converged_indices: &[usize],
    converged_parameters: &[R],
    converged_state: &[Complex<R>],
    problem_options: &ProblemOptions,
    solve_options: &SolveOptions<R>,
    request: &QuantumBornRequest,
) -> Result<QuantumBornResult> {
    let natoms = integrals.geometry.numbers().len();
    if natoms == 0 {
        return Err(invalid("molecule has no atoms"));
    }
    if reference.method == SpinRep::Spinor {
        return Err(mandacaru_math::Error::Unsupported(
            "variational quantum Born effective charges currently require collinear (RHF/UHF) references"
                .into(),
        ));
    }

    let eq_dipole = quantum_dipole_moment(
        integrals,
        reference,
        model,
        problem,
        converged_state,
        request.origin,
    )?;

    let pert_problem_opts = problem_options.clone();

    let (charges, method_name, step) = match request.method {
        QuantumBornMethod::DipoleDerivative => {
            let h = request.displacement;
            if !(h.is_finite() && h > 0.0 && h <= 0.2) {
                return Err(invalid(
                    "displacement step must be finite and in (0, 0.2] Bohr",
                ));
            }
            let mut z = vec![[[0.0f64; 3]; 3]; natoms];
            for atom in 0..natoms {
                for beta in 0..3 {
                    let eval = |delta: f64| -> Result<[f64; 3]> {
                        let g = displaced_geometry(&integrals.geometry, atom, beta, delta)?;
                        let ints = R::continue_at(integrals, g)?;
                        let mf = solve_reference(&ints, reference, &request.scf_options)?;
                        let p_model = perturbed_model(&ints, reference, &mf, model)?;
                        let p_prob =
                            p_model.problem_with_as::<R>(&ints.context, &pert_problem_opts)?;
                        let (_, p_state) = reoptimize_sequence(
                            &p_prob,
                            request.solver,
                            solve_options,
                            converged_indices,
                            converged_parameters,
                        )?;
                        quantum_dipole_moment(
                            &ints,
                            &mf,
                            &p_model,
                            &p_prob,
                            &p_state,
                            request.origin,
                        )
                    };
                    let mp = eval(h)?;
                    let mm = eval(-h)?;
                    for alpha in 0..3 {
                        z[atom][alpha][beta] = (mp[alpha] - mm[alpha]) / (2.0 * h);
                    }
                }
            }
            (z, "dipole_derivative", h)
        }
        QuantumBornMethod::FiniteFieldForce => {
            let ef = request.field_step;
            if !(ef.is_finite() && ef > 0.0 && ef <= 0.05) {
                return Err(invalid(
                    "electric field step must be finite and in (0, 0.05] Ha/Bohr",
                ));
            }
            let mut z = vec![[[0.0f64; 3]; 3]; natoms];
            let base_geom = integrals.geometry.clone();
            for alpha in 0..3 {
                let eval_force = |field_val: f64| -> Result<Vec<f64>> {
                    let mut field = [0.0; 3];
                    field[alpha] = field_val;
                    let mut ints = R::continue_at(integrals, base_geom.clone())?;
                    apply_electric_field(&mut ints, field, request.origin)?;
                    let mf = solve_reference(&ints, reference, &request.scf_options)?;
                    let p_model = perturbed_model(&ints, reference, &mf, model)?;
                    let p_prob = p_model.problem_with_as::<R>(&ints.context, &pert_problem_opts)?;
                    let (p_params, p_state) = reoptimize_sequence(
                        &p_prob,
                        request.solver,
                        solve_options,
                        converged_indices,
                        converged_parameters,
                    )?;
                    let resp_opts = response::Options {
                        ansatz: Some(Ansatz {
                            indices: converged_indices,
                            parameters: &p_params,
                            product_form: solve_options.trotter,
                        }),
                        ..response::Options::default()
                    };
                    let grad =
                        response::gradient(&ints, &mf, &p_model, &p_prob, &p_state, &resp_opts)?;
                    Ok(grad
                        .gradient
                        .as_slice()
                        .iter()
                        .map(|g| -g.report())
                        .collect())
                };
                let fp = eval_force(ef)?;
                let fm = eval_force(-ef)?;
                for atom in 0..natoms {
                    for beta in 0..3 {
                        z[atom][alpha][beta] =
                            (fp[3 * atom + beta] - fm[3 * atom + beta]) / (2.0 * ef);
                    }
                }
            }
            (z, "finite_field_force", ef)
        }
    };

    let sum_rule = acoustic_sum_rule(&charges);
    let corrected = request.impose_asr.then(|| impose_asr(&charges));
    Ok(QuantumBornResult {
        charges,
        corrected,
        sum_rule,
        solver: request.solver.as_str(),
        method: method_name,
        step,
        dipole: eq_dipole,
    })
}
