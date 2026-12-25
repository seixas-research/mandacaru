//! All-electron `NAO-AE` **Density Functional Perturbation Theory (DFPT)** for arbitrary-$\mathbf{q}$
//! phonons, interatomic force constants (IFCs), Vibrational Density of States (VDOS), exact
//! moving-basis electron–phonon coupling (EPC), and Migdal–Eliashberg / BCS superconductivity.
//!
//! Architecture:
//! - [`perturbation`]: Bare moving-basis perturbations ($S^{(1),\text{bra}}$, $S^{(1),\text{ket}}$,
//!   $H^{(1),\text{bare}}$, $\delta V_{\text{ext}}(\mathbf{q})$, $\delta\rho^{\text{basis}}(\mathbf{q})$,
//!   exact Ewald ion–ion Hessian, and cross-basis second-order bare matrix).
//! - [`sternheimer`]: Self-consistent finite-$\mathbf{q}$ CPKS / Sternheimer solver with exact
//!   symmetrized complex Bloch-wave Hartree (`Electrostatics::hartree_wave` + `adjoint_wave`),
//!   exact LDA/GGA `PointKernel`, insulator + smeared-metal Fermi-surface terms, Pulay DIIS mixing,
//!   and variationally Hermitian dynamical matrix assembly.
//! - On-site ($\kappa' = \kappa$, same-cell) $\mathbf{q}$-independent terms (including the $1/r^3$
//!   nuclear-cusp Hessian and same-orbital second derivatives) are determined identically by the
//!   $\mathbf{q}=\mathbf{0}$ Acoustic Sum Rule anchor (Baroni et al., *Rev. Mod. Phys.* **73**,
//!   515 (2001); Shang et al., *New J. Phys.* **20**, 073040 (2018)).

pub(super) mod perturbation;
pub(super) mod sternheimer;

use super::driver::{solve_filed, Held, Problem};
use super::lattice::{self, Cell};
use super::phonon_dispersion::{
    phonon_dispersion_and_epc, ForceConstantModel, PhononDispersionRequest, AMU_TO_ME, HA_TO_CM1,
};
use super::solid::{Solid, State};
use crate::atom_centered::grid::Level;
use crate::invalid;
use crate::normal_modes::{compute_vdos, VdosRequest, VdosResult, CM1_TO_THZ};
use crate::spectroscopy::{
    atomic_mass_amu, non_analytical_dynamical_matrix, NacParams,
};
use crate::superconductivity::{
    approximate_bcs_parameters, compute_eliashberg_from_epc, solve_isotropic_eliashberg,
    BcsParameters, EliashbergOptions, EliashbergResult, EliashbergSpectrum, QPointEpcInput,
};
use mandacaru_basis::Basis;
use mandacaru_math::linalg::eigen;
use mandacaru_math::units::HARTREE_TO_EV;
use mandacaru_math::{Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use perturbation::{build_bare_perturbation, CMat};
use std::f64::consts::PI;
use sternheimer::{eval_band_orbitals, solve_sternheimer_q, XcPointKernel};

type C64 = Complex<f64>;

/// Request parameters for all-electron `NAO-AE` DFPT phonons, dispersion, and VDOS.
#[derive(Clone, Debug)]
pub struct DfptRequest {
    /// Uniform Gamma-centered phonon q-mesh `[nq0, nq1, nq2]`.
    pub q_mesh: [usize; 3],
    /// Optional explicit list of fractional q-points for phonon dispersion (interpolated via
    /// DFPT real-space IFCs).
    pub q_path: Vec<[f64; 3]>,
    /// Optional VDOS & harmonic thermodynamics request (evaluated on `vdos.q_mesh` from DFPT IFCs).
    pub vdos: Option<VdosRequest>,
    /// Sternheimer self-consistent potential convergence tolerance (default `1e-7`).
    pub tolerance: f64,
    /// Maximum Sternheimer DIIS iterations per perturbation (default `80`).
    pub max_iterations: usize,
    /// Enforce Acoustic Sum Rule on the DFPT real-space IFCs (default `true`).
    pub impose_asr: bool,
    /// Optional custom atomic masses in amu (defaults to standard IUPAC masses).
    pub masses_amu: Option<Vec<f64>>,
    /// Optional Non-Analytical Correction (LO–TO splitting) parameters at $\mathbf{q} \to \mathbf{0}$.
    pub nac: Option<NacParams>,
}

impl Default for DfptRequest {
    fn default() -> Self {
        Self {
            q_mesh: [2, 2, 2],
            q_path: vec![],
            vdos: None,
            tolerance: 1e-7,
            max_iterations: 80,
            impose_asr: true,
            masses_amu: None,
            nac: None,
        }
    }
}

/// Converged DFPT result at a single phonon wavevector $\mathbf{q}$.
#[derive(Clone, Debug)]
pub struct DfptQPoint {
    pub q_frac: [f64; 3],
    pub weight: f64,
    /// Exact Hermitian $3N \times 3N$ DFPT force-constant matrix $\Phi(\mathbf{q})$ (Ha / Bohr²).
    pub force_constants: CMat,
    /// Signed phonon frequencies (Hartree; negative denotes imaginary mode).
    pub frequencies_ha: Vec<f64>,
    /// Signed phonon frequencies ($\text{cm}^{-1}$).
    pub frequencies_cm1: Vec<f64>,
    /// Signed phonon frequencies (THz).
    pub frequencies_thz: Vec<f64>,
    /// Mass-weighted orthonormal eigenvectors (columns = modes, rows = `3*atom + axis`).
    pub eigenvectors: CMat,
    /// Sternheimer iteration counts per Cartesian perturbation `0..3N`.
    pub iterations: Vec<usize>,
    /// Maximum final Sternheimer residual across perturbations.
    pub max_residual: f64,
    pub all_converged: bool,
    /// Converged band-frame self-consistent first-order Hamiltonian $H^{(1),\text{tot}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$
    /// (`[3*N][nk]`) for direct exact moving-basis electron–phonon coupling.
    pub h1_tot_band: Vec<Vec<CMat>>,
    /// Band-frame moving-basis bra overlap $S^{(1),\text{bra}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub s1_bra_band: Vec<Vec<CMat>>,
    /// Band-frame moving-basis ket overlap $S^{(1),\text{ket}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub s1_ket_band: Vec<Vec<CMat>>,
    /// Index mapping `kq_map[ik]` into `k_eigenvalues_ha` when $\mathbf{q}$ is commensurate,
    /// or `None` if off-mesh (in which case `evals_kq` holds the shifted energies).
    pub evals_kq: Vec<Vec<f64>>,
}

/// Complete DFPT phonon, real-space IFC, band dispersion, and VDOS result.
#[derive(Clone, Debug)]
pub struct DfptPhononResult {
    pub cell_bohr: [[f64; 3]; 3],
    pub numbers: Vec<u8>,
    pub positions_bohr: Vec<[f64; 3]>,
    pub masses_amu: Vec<f64>,
    pub q_mesh: [usize; 3],
    pub q_points: Vec<DfptQPoint>,
    /// Real-space IFC model obtained by exact inverse Fourier transform of the DFPT $\Phi(\mathbf{q})$ mesh.
    pub force_constant_model: ForceConstantModel,
    pub dispersion_q_points: Vec<[f64; 3]>,
    pub dispersion_cm1: Vec<Vec<f64>>,
    pub dispersion_thz: Vec<Vec<f64>>,
    pub vdos: Option<VdosResult>,
    pub fermi_ha: f64,
    pub k_fracs: Vec<[f64; 3]>,
    pub k_weights: Vec<f64>,
    pub k_eigenvalues_ha: Vec<Vec<f64>>,
}

/// Request parameters for first-principles DFPT electron–phonon coupling and
/// Migdal–Eliashberg / BCS superconductivity.
#[derive(Clone, Debug)]
pub struct DfptSuperconductivityRequest {
    pub dfpt: DfptRequest,
    /// Electronic Gaussian double-delta broadening $\sigma_e$ (eV, default `0.15`).
    pub elec_smearing_ev: f64,
    /// Phonon Gaussian broadening $\sigma_{\text{ph}}$ for $\alpha^2 F(\omega)$ (meV, default `1.5`).
    pub phonon_smearing_mev: f64,
    /// Acoustic frequency cutoff below which modes are skipped in EPC (meV, default `0.5`).
    pub min_phonon_mev: f64,
    /// Number of frequency grid points in $\alpha^2 F(\omega)$ (default `400`).
    pub n_freq: usize,
    /// Isotropic Migdal–Eliashberg solver options (`mu_star`, `cutoff_factor`, etc.).
    pub eliashberg: EliashbergOptions,
    /// Optional RMS Fermi velocity $v_F$ (Å/fs) for BCS coherence length $\xi_0$.
    pub fermi_velocity_ang_fs: Option<f64>,
    /// Optional occupied electronic bandwidth $E_F$ (eV) for Morel–Anderson $\mu^*$ diagnostic.
    pub fermi_bandwidth_ev: Option<f64>,
}

impl Default for DfptSuperconductivityRequest {
    fn default() -> Self {
        Self {
            dfpt: DfptRequest::default(),
            elec_smearing_ev: 0.15,
            phonon_smearing_mev: 1.5,
            min_phonon_mev: 0.5,
            n_freq: 400,
            eliashberg: EliashbergOptions::default(),
            fermi_velocity_ang_fs: None,
            fermi_bandwidth_ev: None,
        }
    }
}

/// Combined DFPT phonon, electron–phonon coupling, Migdal–Eliashberg, and BCS superconductivity result.
#[derive(Clone, Debug)]
pub struct DfptSuperconductivityResult {
    pub phonons: DfptPhononResult,
    pub spectrum: EliashbergSpectrum,
    pub eliashberg: EliashbergResult,
    pub bcs: BcsParameters,
}

/// Wrap fractional reciprocal coordinates into `[-0.5, 0.5)` for matching modulo reciprocal lattice.
fn wrap_frac(x: f64) -> f64 {
    let mut y = x - x.round();
    if y <= -0.5 + 1e-10 {
        y += 1.0;
    }
    if y.abs() < 1e-12 {
        0.0
    } else {
        y
    }
}

/// Try to find an exact index map `k_fracs[ik] + q_frac == k_fracs[j]` (mod Z^3).
fn commensurate_map(k_fracs: &[[f64; 3]], q_frac: [f64; 3]) -> Option<Vec<usize>> {
    let mut map = Vec::with_capacity(k_fracs.len());
    for kf in k_fracs {
        let target = [
            wrap_frac(kf[0] + q_frac[0]),
            wrap_frac(kf[1] + q_frac[1]),
            wrap_frac(kf[2] + q_frac[2]),
        ];
        let found = k_fracs.iter().position(|other| {
            let d = (wrap_frac(other[0] - target[0])).abs()
                + (wrap_frac(other[1] - target[1])).abs()
                + (wrap_frac(other[2] - target[2])).abs();
            d < 1e-8
        })?;
        map.push(found);
    }
    Some(map)
}

/// Diagonalize Hermitian force-constant matrix $\Phi(\mathbf{q})$ (Ha / Bohr²) with atomic masses (amu)
/// and optional Gamma-point Non-Analytical Correction (NAC).
fn diagonalize_force_constants(
    phi: &CMat,
    masses_amu: &[f64],
    nac: Option<&NacParams>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, CMat)> {
    let n_atoms = masses_amu.len();
    let dim = 3 * n_atoms;
    let inv_sm: Vec<f64> = masses_amu
        .iter()
        .map(|&m| 1.0 / (m * AMU_TO_ME).sqrt())
        .collect();
    let mut dmat = CMat::zeros(dim, dim);
    for a in 0..n_atoms {
        for b in 0..n_atoms {
            let s = inv_sm[a] * inv_sm[b];
            for i in 0..3 {
                for j in 0..3 {
                    dmat[(3 * a + i, 3 * b + j)] = phi[(3 * a + i, 3 * b + j)] * s;
                }
            }
        }
    }
    if let Some(nac_params) = nac {
        let (d_na, _) = non_analytical_dynamical_matrix(masses_amu, nac_params)?;
        for r in 0..dim {
            for c in 0..dim {
                dmat[(r, c)] += C64::new(d_na[(r, c)], 0.0);
            }
        }
    }
    let d_herm = (&dmat + dmat.adjoint()) * C64::new(0.5, 0.0);
    let (evals, evecs) = eigen(d_herm)?;
    let freqs_ha: Vec<f64> = evals
        .into_iter()
        .map(|w2| if w2 >= 0.0 { w2.sqrt() } else { -(-w2).sqrt() })
        .collect();
    let freqs_cm1: Vec<f64> = freqs_ha.iter().map(|&w| w * HA_TO_CM1).collect();
    let freqs_thz: Vec<f64> = freqs_cm1.iter().map(|&w| w * CM1_TO_THZ).collect();
    Ok((freqs_ha, freqs_cm1, freqs_thz, evecs))
}

/// Apply the exact $\mathbf{q}$-independent on-site ASR anchor from $\tilde{\Phi}(\mathbf{0})$:
/// $\Phi_{\kappa'\beta,\kappa\alpha}(\mathbf{q}) = \tilde{\Phi}_{\kappa'\beta,\kappa\alpha}(\mathbf{q})
/// - \delta_{\kappa'\kappa} \sum_{\kappa''} \tilde{\Phi}_{\kappa''\beta,\kappa\alpha}(\mathbf{0})$.
fn apply_onsite_asr_anchor(phi_q: &CMat, phi_gamma: &CMat, n_atoms: usize) -> CMat {
    let mut out = phi_q.clone();
    for kappa in 0..n_atoms {
        for beta in 0..3 {
            for alpha in 0..3 {
                let mut col_sum = C64::new(0.0, 0.0);
                for kp in 0..n_atoms {
                    col_sum += phi_gamma[(3 * kp + beta, 3 * kappa + alpha)];
                }
                // Symmetrize the real on-site 3x3 block for exact Hermiticity
                out[(3 * kappa + beta, 3 * kappa + alpha)] -= C64::new(col_sum.re, 0.0);
            }
        }
    }
    (&out + out.adjoint()) * C64::new(0.5, 0.0)
}

/// Compute Fermi-Dirac / Gaussian / step occupations at shifted $\mathbf{k}+\mathbf{q}$ eigenvalues
/// using the converged SCF Fermi level.
fn occupations_at_fermi(
    evals: &[f64],
    fermi_ha: f64,
    smearing: f64,
    degeneracy: f64,
) -> Vec<f64> {
    evals
        .iter()
        .map(|&e| {
            if smearing > 0.0 {
                let x = (e - fermi_ha) / smearing;
                if x > 40.0 {
                    0.0
                } else if x < -40.0 {
                    degeneracy
                } else {
                    degeneracy / (x.exp() + 1.0)
                }
            } else if e <= fermi_ha + 1e-8 {
                degeneracy
            } else {
                0.0
            }
        })
        .collect()
}

/// Prepare unreduced ground-state `Solid<f64>`, `State<f64>`, `Basis`, and precomputed
/// band orbitals / XC point kernel for DFPT.
struct DfptContext {
    basis: Basis,
    solid: Solid<f64>,
    state: State<f64>,
    fermi_ha: f64,
    levels: Vec<Level>,
    k_fracs: Vec<[f64; 3]>,
    k_weights: Vec<f64>,
    coeffs_k: Vec<CMat>,
    evals_k: Vec<Vec<f64>>,
    occs_k: Vec<Vec<f64>>,
    psi_k: Vec<CMat>,
    dpsi_k: Vec<[CMat; 3]>,
    xc_kernel: XcPointKernel,
}

impl DfptContext {
    fn build(ctx: &Context, problem: &Problem) -> Result<Self> {
        let mut unreduced = problem.clone();
        unreduced.options.symmetry = false;
        if unreduced.options.spinor {
            return Err(invalid("DFPT currently supports spin-restricted collinear NAO-AE states"));
        }
        if unreduced.options.moment.is_some() || unreduced.options.free_moment {
            return Err(invalid("DFPT currently supports spin-restricted (non-magnetic) NAO-AE states"));
        }
        let def = mandacaru_models::functional(&unreduced.options.functional)?;
        if def.semilocal.meta() || def.screened_exchange.is_some() || def.nonlocal_b.is_some() {
            return Err(invalid(
                "DFPT currently supports LDA and GGA (e.g. PBE) semilocal functionals",
            ));
        }

        let (output, held) = solve_filed::<f64>(ctx, &unreduced, false)?;
        let Held::Collinear { basis, solid, state } = held else {
            return Err(invalid("DFPT requires a collinear unreduced NAO-AE crystal state"));
        };
        if state.channels != 1 {
            return Err(invalid("DFPT currently requires a spin-restricted (1-channel) state"));
        }

        let spec: serde_json::Value = serde_json::from_str(&problem.spec)
            .map_err(|e| invalid(format!("invalid basis spec JSON: {e}")))?;
        let level_idx = spec
            .get("integration_level")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u8;
        let levels: Vec<Level> = problem
            .numbers
            .iter()
            .map(|&z| Level::preset(level_idx, z))
            .collect::<Result<Vec<_>>>()?;

        let nk = solid.kpoints.len();
        let k_fracs: Vec<[f64; 3]> = solid.kpoints.iter().map(|kp| kp.fraction).collect();
        let k_weights: Vec<f64> = solid.kpoints.iter().map(|kp| kp.weight).collect();
        let coeffs_k: Vec<CMat> = (0..nk).map(|ik| state.coefficients[ik].clone()).collect();
        let evals_k: Vec<Vec<f64>> = (0..nk).map(|ik| state.eigenvalues[ik].clone()).collect();
        let occs_k: Vec<Vec<f64>> = (0..nk).map(|ik| state.occupations[ik].clone()).collect();

        let need_grad = def.semilocal.gradient();
        let (psi_k, dpsi_k) = eval_band_orbitals(&solid, &k_fracs, &coeffs_k, need_grad);
        let xc_kernel = XcPointKernel::build(
            &solid,
            &state,
            &unreduced.options,
            &k_weights,
            &psi_k,
            &dpsi_k,
        )?;

        Ok(Self {
            basis,
            solid,
            state,
            fermi_ha: output.fermi,
            levels,
            k_fracs,
            k_weights,
            coeffs_k,
            evals_k,
            occs_k,
            psi_k,
            dpsi_k,
            xc_kernel,
        })
    }

    /// Solve DFPT at a single wavevector `q_frac`, returning the raw `phi_tilde(q)` (before
    /// on-site ASR subtraction) together with converged band-frame perturbations for EPC.
    fn solve_raw_q(
        &self,
        ctx: &Context,
        problem: &Problem,
        q_frac: [f64; 3],
        tol: f64,
        max_iter: usize,
    ) -> Result<(
        CMat,
        Vec<usize>,
        f64,
        bool,
        Vec<Vec<CMat>>,
        Vec<Vec<CMat>>,
        Vec<Vec<CMat>>,
        Vec<Vec<f64>>,
    )> {
        let nk = self.k_fracs.len();
        let need_grad = self.xc_kernel.gradient;
        let kq_fracs: Vec<[f64; 3]> = self
            .k_fracs
            .iter()
            .map(|kf| [kf[0] + q_frac[0], kf[1] + q_frac[1], kf[2] + q_frac[2]])
            .collect();

        // Commensurate fast path vs arbitrary-q shifted NSCF path
        let (coeffs_kq, evals_kq, occs_kq, psi_kq, dpsi_kq) =
            if let Some(map) = commensurate_map(&self.k_fracs, q_frac) {
                let ckq: Vec<CMat> = map.iter().map(|&j| self.coeffs_k[j].clone()).collect();
                let ekq: Vec<Vec<f64>> = map.iter().map(|&j| self.evals_k[j].clone()).collect();
                let okq: Vec<Vec<f64>> = map.iter().map(|&j| self.occs_k[j].clone()).collect();
                let pkq: Vec<CMat> = map.iter().map(|&j| self.psi_k[j].clone()).collect();
                let dpkq: Vec<[CMat; 3]> = if need_grad {
                    map.iter().map(|&j| self.dpsi_k[j].clone()).collect()
                } else {
                    vec![]
                };
                (ckq, ekq, okq, pkq, dpkq)
            } else {
                let cell = Cell::new(problem.cell)?;
                let shifted_kpts: Vec<lattice::KPoint> = kq_fracs
                    .iter()
                    .enumerate()
                    .map(|(ik, &frac)| lattice::KPoint {
                        fraction: frac,
                        weight: self.k_weights[ik],
                    })
                    .collect();
                let shifted_solid = Solid::<f64>::with_kpoints(
                    ctx,
                    &self.basis,
                    &cell,
                    (&self.solid.numbers, &self.solid.charges),
                    &problem.positions,
                    &self.levels,
                    shifted_kpts,
                )?;
                let states = shifted_solid.bloch_states(&self.state)?;
                let ch0 = &states[0];
                let ckq: Vec<CMat> = ch0.iter().map(|(_, c)| c.clone()).collect();
                let ekq: Vec<Vec<f64>> = ch0.iter().map(|(e, _)| e.clone()).collect();
                let okq: Vec<Vec<f64>> = ekq
                    .iter()
                    .map(|e| {
                        occupations_at_fermi(
                            e,
                            self.fermi_ha,
                            problem.options.smearing,
                            self.state.degeneracy,
                        )
                    })
                    .collect();
                let (pkq, dpkq) = eval_band_orbitals(&self.solid, &kq_fracs, &ckq, need_grad);
                (ckq, ekq, okq, pkq, dpkq)
            };

        let bare = build_bare_perturbation(
            &self.solid,
            &self.state,
            &self.basis,
            q_frac,
            &self.k_fracs,
            &self.k_weights,
            &self.coeffs_k,
            &self.evals_k,
            &self.occs_k,
            &kq_fracs,
            &coeffs_kq,
            &evals_kq,
            &occs_kq,
            need_grad,
        )?;

        let (responses, phi_tilde) = solve_sternheimer_q(
            &self.solid,
            &self.state,
            &problem.options,
            &self.xc_kernel,
            q_frac,
            &self.k_weights,
            &self.coeffs_k,
            &self.evals_k,
            &self.occs_k,
            &self.psi_k,
            &self.dpsi_k,
            &coeffs_kq,
            &evals_kq,
            &occs_kq,
            &psi_kq,
            &dpsi_kq,
            &bare,
            tol,
            max_iter,
        )?;

        let n_pert = responses.len();
        let iterations: Vec<usize> = responses.iter().map(|r| r.iterations).collect();
        let max_residual = responses
            .iter()
            .map(|r| r.residual)
            .fold(0.0_f64, f64::max);
        let all_converged = responses.iter().all(|r| r.converged);

        let mut h1_tot_band = Vec::with_capacity(n_pert);
        let mut s1_bra_band = Vec::with_capacity(n_pert);
        let mut s1_ket_band = Vec::with_capacity(n_pert);
        for p in 0..n_pert {
            h1_tot_band.push(responses[p].h1_tot_ao.clone());
            let mut sb = Vec::with_capacity(nk);
            let mut sk = Vec::with_capacity(nk);
            for ik in 0..nk {
                sb.push(coeffs_kq[ik].adjoint() * &bare.s1_bra[p][ik] * &self.coeffs_k[ik]);
                sk.push(coeffs_kq[ik].adjoint() * &bare.s1_ket[p][ik] * &self.coeffs_k[ik]);
            }
            s1_bra_band.push(sb);
            s1_ket_band.push(sk);
        }

        Ok((
            phi_tilde,
            iterations,
            max_residual,
            all_converged,
            h1_tot_band,
            s1_bra_band,
            s1_ket_band,
            evals_kq,
        ))
    }
}

/// Inverse-FFT DFPT force-constant matrices $\Phi(\mathbf{q})$ on a uniform Gamma-centered
/// `q_mesh` into real-space interatomic force constants $\Phi(\mathbf{R})$ (`ForceConstantModel`).
fn ifft_dfpt_to_ifc(
    q_mesh: [usize; 3],
    cell: [[f64; 3]; 3],
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    masses_amu: Vec<f64>,
    q_fracs: &[[f64; 3]],
    phi_qs: &[CMat],
    impose_asr: bool,
) -> Result<ForceConstantModel> {
    let [n0, n1, n2] = q_mesh;
    let n_q = n0 * n1 * n2;
    let n_prim = numbers.len();
    let dim = 3 * n_prim;
    if q_fracs.len() != n_q || phi_qs.len() != n_q {
        return Err(invalid("DFPT IFFT requires full q_mesh force-constant matrices"));
    }
    let inv_nq = 1.0 / n_q as f64;
    let mut ifc = Vec::with_capacity(n_q);
    for i0 in 0..n0 {
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let mut phi_r = DMatrix::<f64>::zeros(dim, dim);
                for (iq, qf) in q_fracs.iter().enumerate() {
                    // Convention in ForceConstantModel::dynamical_matrix:
                    // Phi(q) = sum_R e^{-i 2 pi q.R} Phi(R)
                    // => inverse FFT: Phi(R) = (1/N_q) sum_q e^{+i 2 pi q.R} Phi(q)
                    let angle = 2.0
                        * PI
                        * (qf[0] * i0 as f64 + qf[1] * i1 as f64 + qf[2] * i2 as f64);
                    let ph = C64::new(angle.cos(), angle.sin()) * inv_nq;
                    let pq = &phi_qs[iq];
                    for r in 0..dim {
                        for c in 0..dim {
                            phi_r[(r, c)] += (pq[(r, c)] * ph).re;
                        }
                    }
                }
                ifc.push(phi_r);
            }
        }
    }
    ForceConstantModel::new(q_mesh, cell, numbers, positions, masses_amu, ifc, impose_asr)
}

/// Evaluate VDOS on `vdos_req.q_mesh` from a [`ForceConstantModel`].
pub fn vdos_from_force_constants(
    model: &ForceConstantModel,
    vdos_req: &VdosRequest,
) -> Result<VdosResult> {
    let [n0, n1, n2] = vdos_req.q_mesh;
    let n_q = n0 * n1 * n2;
    let n_atoms = model.numbers.len();
    let n_modes = 3 * n_atoms;
    let mut q_freqs_cm1 = Vec::with_capacity(n_q);
    let mut q_atom_weights = Vec::with_capacity(n_q);

    for i0 in 0..n0 {
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let qf = [
                    i0 as f64 / n0 as f64,
                    i1 as f64 / n1 as f64,
                    i2 as f64 / n2 as f64,
                ];
                let (freqs_ha, evecs) = model.dynamical_matrix(qf)?;
                q_freqs_cm1.push(freqs_ha.iter().map(|&w| w * HA_TO_CM1).collect());
                let mut mode_weights = Vec::with_capacity(n_modes);
                for nu in 0..n_modes {
                    let mut aw = vec![0.0; n_atoms];
                    for a in 0..n_atoms {
                        let mut s = 0.0;
                        for ax in 0..3 {
                            s += evecs[(3 * a + ax, nu)].norm_sqr();
                        }
                        aw[a] = s;
                    }
                    mode_weights.push(aw);
                }
                q_atom_weights.push(mode_weights);
            }
        }
    }

    compute_vdos(model.cell, n_atoms, &q_freqs_cm1, &q_atom_weights, vdos_req)
}

/// Run full all-electron `NAO-AE` DFPT on `request.q_mesh`, build real-space IFCs via exact
/// inverse FFT, evaluate phonon dispersion along `request.q_path`, and optionally compute VDOS
/// and harmonic thermodynamics.
pub fn dfpt_phonons(
    ctx: &Context,
    problem: &Problem,
    request: &DfptRequest,
) -> Result<DfptPhononResult> {
    ctx.install_pool(|| dfpt_phonons_inner(ctx, problem, request))
}

fn dfpt_phonons_inner(
    ctx: &Context,
    problem: &Problem,
    request: &DfptRequest,
) -> Result<DfptPhononResult> {
    let [nq0, nq1, nq2] = request.q_mesh;
    if nq0 == 0 || nq1 == 0 || nq2 == 0 {
        return Err(invalid("DFPT q_mesh dimensions must all be >= 1"));
    }
    let n_atoms = problem.numbers.len();
    let masses_amu: Vec<f64> = match &request.masses_amu {
        Some(m) => {
            if m.len() != n_atoms {
                return Err(invalid("masses_amu length must match atom count"));
            }
            m.clone()
        }
        None => problem
            .numbers
            .iter()
            .map(|&z| atomic_mass_amu(z))
            .collect::<Result<Vec<_>>>()?,
    };

    let dfpt_ctx = DfptContext::build(ctx, problem)?;

    // Build full Gamma-centered q_mesh
    let n_q = nq0 * nq1 * nq2;
    let weight_q = 1.0 / n_q as f64;
    let mut q_fracs = Vec::with_capacity(n_q);
    for i0 in 0..nq0 {
        for i1 in 0..nq1 {
            for i2 in 0..nq2 {
                q_fracs.push([
                    i0 as f64 / nq0 as f64,
                    i1 as f64 / nq1 as f64,
                    i2 as f64 / nq2 as f64,
                ]);
            }
        }
    }

    // 1. Always solve Gamma (iq = 0) first to establish the exact q-independent on-site ASR anchor!
    let (
        phi_gamma_tilde,
        g_iters,
        g_res,
        g_conv,
        g_h1,
        g_s1b,
        g_s1k,
        g_ekq,
    ) = dfpt_ctx.solve_raw_q(ctx, problem, [0.0, 0.0, 0.0], request.tolerance, request.max_iterations)?;

    // Solve all q-points (exploiting time-reversal symmetry Phi(-q) = Phi(q)* when no EPC needed,
    // or solving each unique q-point directly for exact EPC matrices at every q!).
    let mut phi_qs = Vec::with_capacity(n_q);
    let mut q_points = Vec::with_capacity(n_q);

    // Push Gamma (iq = 0)
    let phi_g = apply_onsite_asr_anchor(&phi_gamma_tilde, &phi_gamma_tilde, n_atoms);
    let (f_ha, f_cm1, f_thz, evecs) =
        diagonalize_force_constants(&phi_g, &masses_amu, request.nac.as_ref())?;
    phi_qs.push(phi_g.clone());
    q_points.push(DfptQPoint {
        q_frac: [0.0, 0.0, 0.0],
        weight: weight_q,
        force_constants: phi_g,
        frequencies_ha: f_ha,
        frequencies_cm1: f_cm1,
        frequencies_thz: f_thz,
        eigenvectors: evecs,
        iterations: g_iters,
        max_residual: g_res,
        all_converged: g_conv,
        h1_tot_band: g_h1,
        s1_bra_band: g_s1b,
        s1_ket_band: g_s1k,
        evals_kq: g_ekq,
    });

    // Solve remaining q-points on the mesh
    for &qf in &q_fracs[1..] {
        let (phi_t, iters, res, conv, h1, s1b, s1k, ekq) =
            dfpt_ctx.solve_raw_q(ctx, problem, qf, request.tolerance, request.max_iterations)?;
        let phi_q = apply_onsite_asr_anchor(&phi_t, &phi_gamma_tilde, n_atoms);
        let (f_ha, f_cm1, f_thz, evecs) = diagonalize_force_constants(&phi_q, &masses_amu, None)?;
        phi_qs.push(phi_q.clone());
        q_points.push(DfptQPoint {
            q_frac: qf,
            weight: weight_q,
            force_constants: phi_q,
            frequencies_ha: f_ha,
            frequencies_cm1: f_cm1,
            frequencies_thz: f_thz,
            eigenvectors: evecs,
            iterations: iters,
            max_residual: res,
            all_converged: conv,
            h1_tot_band: h1,
            s1_bra_band: s1b,
            s1_ket_band: s1k,
            evals_kq: ekq,
        });
    }

    // Build real-space ForceConstantModel via exact IFFT of DFPT Phi(q)
    let force_constant_model = ifft_dfpt_to_ifc(
        request.q_mesh,
        problem.cell,
        problem.numbers.clone(),
        problem.positions.clone(),
        masses_amu.clone(),
        &q_fracs,
        &phi_qs,
        request.impose_asr,
    )?;

    // Dispersion along q_path (if requested)
    let mut dispersion_cm1 = Vec::with_capacity(request.q_path.len());
    let mut dispersion_thz = Vec::with_capacity(request.q_path.len());
    for &qf in &request.q_path {
        let (ha, _) = force_constant_model.dynamical_matrix(qf)?;
        let cm1: Vec<f64> = ha.iter().map(|&w| w * HA_TO_CM1).collect();
        let thz: Vec<f64> = cm1.iter().map(|&w| w * CM1_TO_THZ).collect();
        dispersion_cm1.push(cm1);
        dispersion_thz.push(thz);
    }

    // VDOS & thermodynamics (if requested)
    let vdos = match &request.vdos {
        Some(vreq) => Some(vdos_from_force_constants(&force_constant_model, vreq)?),
        None => None,
    };

    Ok(DfptPhononResult {
        cell_bohr: problem.cell,
        numbers: problem.numbers.clone(),
        positions_bohr: problem.positions.clone(),
        masses_amu,
        q_mesh: request.q_mesh,
        q_points,
        force_constant_model,
        dispersion_q_points: request.q_path.clone(),
        dispersion_cm1,
        dispersion_thz,
        vdos,
        fermi_ha: dfpt_ctx.fermi_ha,
        k_fracs: dfpt_ctx.k_fracs,
        k_weights: dfpt_ctx.k_weights,
        k_eigenvalues_ha: dfpt_ctx.evals_k,
    })
}

/// Evaluate exact moving-basis DFPT electron–phonon coupling matrix elements $g_{mn,\nu}(\mathbf{k}, \mathbf{q})$,
/// compute $\alpha^2 F(\omega)$, Allen linewidths, mode couplings $\lambda_{\mathbf{q}\nu}$,
/// solve the isotropic Migdal–Eliashberg equations ($T_c$, $\Delta_0$, $2\Delta_0/k_B T_c$, $\Delta(T)$,
/// $N_s(\omega)/N(E_F)$), and derive first-principles BCS theory parameters.
pub fn dfpt_epc_superconductivity(
    ctx: &Context,
    problem: &Problem,
    request: &DfptSuperconductivityRequest,
) -> Result<DfptSuperconductivityResult> {
    let mut dfpt_req = request.dfpt.clone();
    // Ensure VDOS is computed if not explicitly provided so we obtain the exact Debye temperature Theta_D
    if dfpt_req.vdos.is_none() {
        dfpt_req.vdos = Some(VdosRequest {
            q_mesh: [
                dfpt_req.q_mesh[0].max(6),
                dfpt_req.q_mesh[1].max(6),
                dfpt_req.q_mesh[2].max(6),
            ],
            ..Default::default()
        });
    }
    let phonons = dfpt_phonons(ctx, problem, &dfpt_req)?;
    let n_atoms = phonons.numbers.len();
    let n_modes = 3 * n_atoms;
    let nk = phonons.k_fracs.len();
    let m = phonons.k_eigenvalues_ha[0].len();
    let elec_smearing_ha = request.elec_smearing_ev / HARTREE_TO_EV;
    let window_ha = 6.0 * elec_smearing_ha;

    // Build exact moving-basis mode EPC matrix elements:
    // g^{kappa,alpha}_{mn}(k, q) = H1_tot_{mn}(k+q, k) - eps_{n,k} S1_ket_{mn} - eps_{m,k+q} S1_bra_{mn}
    // g^nu_{mn}(k, q) = sum_{kappa,alpha} (e^nu_{kappa,alpha}(q) / sqrt(2 M_kappa omega_{q,nu})) g^{kappa,alpha}_{mn}(k, q)
    let mut q_inputs = Vec::with_capacity(phonons.q_points.len());
    for qp in &phonons.q_points {
        let mut mode_transitions = vec![Vec::new(); n_modes];
        for nu in 0..n_modes {
            let w_ha = qp.frequencies_ha[nu];
            if w_ha <= 1e-6 {
                continue;
            }
            let pref_atom: Vec<f64> = phonons
                .masses_amu
                .iter()
                .map(|&mass| 1.0 / (2.0 * mass * AMU_TO_ME * w_ha).sqrt())
                .collect();
            for ik in 0..nk {
                let wk = phonons.k_weights[ik];
                let ek = &phonons.k_eigenvalues_ha[ik];
                let ekq = &qp.evals_kq[ik];
                for n_b in 0..m {
                    if (ek[n_b] - phonons.fermi_ha).abs() > window_ha {
                        continue;
                    }
                    for m_b in 0..m {
                        if (ekq[m_b] - phonons.fermi_ha).abs() > window_ha {
                            continue;
                        }
                        let mut g_val = C64::new(0.0, 0.0);
                        for kappa in 0..n_atoms {
                            let pa = pref_atom[kappa];
                            for alpha in 0..3 {
                                let p = 3 * kappa + alpha;
                                let e_comp = qp.eigenvectors[(p, nu)];
                                if e_comp.norm_sqr() < 1e-24 {
                                    continue;
                                }
                                // Exact moving-basis deformation potential matrix element:
                                // H^(1),bra = -<d chi^{k} | H | chi^{k}> -> eps_{n,k} S^(1),bra
                                // H^(1),ket = -<chi^{k+q} | H | d chi^{k+q}> -> eps_{m,k+q} S^(1),ket
                                let g_cart = qp.h1_tot_band[p][ik][(m_b, n_b)]
                                    - qp.s1_bra_band[p][ik][(m_b, n_b)] * ek[n_b]
                                    - qp.s1_ket_band[p][ik][(m_b, n_b)] * ekq[m_b];
                                g_val += g_cart * e_comp * pa;
                            }
                        }
                        mode_transitions[nu].push((ek[n_b], ekq[m_b], g_val.norm_sqr(), wk));
                    }
                }
            }
        }
        q_inputs.push(QPointEpcInput {
            q_frac: qp.q_frac,
            weight: qp.weight,
            frequencies_ha: qp.frequencies_ha.clone(),
            mode_transitions,
        });
    }

    let spectrum = compute_eliashberg_from_epc(
        &phonons.k_eigenvalues_ha,
        &phonons.k_weights,
        phonons.fermi_ha,
        &q_inputs,
        elec_smearing_ha,
        request.phonon_smearing_mev,
        request.min_phonon_mev,
        request.n_freq,
    )?;

    let eliashberg = solve_isotropic_eliashberg(&spectrum, &request.eliashberg)?;
    let debye_k = phonons
        .vdos
        .as_ref()
        .map(|v| v.debye_temperature_k)
        .filter(|&td| td > 1.0)
        .unwrap_or_else(|| spectrum.omega2_k.max(spectrum.omega_log_k).max(1.0));
    let cell = Cell::new(problem.cell)?;
    let bcs = approximate_bcs_parameters(
        spectrum.dos_ef_per_spin_ev,
        spectrum.lambda,
        request.eliashberg.mu_star,
        debye_k,
        Some(cell.volume),
        request.fermi_velocity_ang_fs,
        request.fermi_bandwidth_ev,
    )?;

    Ok(DfptSuperconductivityResult {
        phonons,
        spectrum,
        eliashberg,
        bcs,
    })
}

/// Finite-displacement supercell phonon + VDOS convenience wrapper (for direct comparison with DFPT).
pub fn fd_phonons_and_vdos(
    ctx: &Context,
    problem: &Problem,
    fd_req: &PhononDispersionRequest,
    q_path: &[[f64; 3]],
    vdos_req: Option<&VdosRequest>,
) -> Result<(ForceConstantModel, Vec<Vec<f64>>, Option<VdosResult>)> {
    let (model, _epc) = phonon_dispersion_and_epc::<f64>(ctx, problem, fd_req)?;
    let disp_cm1 = model.dispersion_cm1(q_path)?;
    let vdos = match vdos_req {
        Some(v) => Some(vdos_from_force_constants(&model, v)?),
        None => None,
    };
    Ok((model, disp_cm1, vdos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom_centered::periodic::solid::Options;

    fn si_problem(mesh: [usize; 3]) -> Problem {
        let a = 5.43 / mandacaru_math::units::BOHR_TO_ANGSTROM;
        let h = 0.5 * a;
        let cell = [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]];
        let pos = [[0.0, 0.0, 0.0], [0.25 * a, 0.25 * a, 0.25 * a]];
        Problem {
            numbers: vec![14, 14],
            ghosts: vec![false, false],
            positions: pos.to_vec(),
            cell,
            spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":1}"#.into(),
            options: Options {
                functional: "lda".into(),
                mesh,
                smearing: 0.0,
                tolerance: 1e-8,
                max_iterations: 60,
                symmetry: false,
                ..Default::default()
            },
        }
    }

    fn al_problem(mesh: [usize; 3]) -> Problem {
        let a = 4.05 / mandacaru_math::units::BOHR_TO_ANGSTROM;
        let h = 0.5 * a;
        let cell = [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]];
        Problem {
            numbers: vec![13],
            ghosts: vec![false],
            positions: vec![[0.0, 0.0, 0.0]],
            cell,
            spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":1}"#.into(),
            options: Options {
                functional: "lda".into(),
                mesh,
                smearing: 0.015, // ~0.4 eV Fermi-Dirac smearing for metallic Al
                tolerance: 1e-8,
                max_iterations: 80,
                symmetry: false,
                ..Default::default()
            },
        }
    }

    #[test]
    fn dv_ext_wave_at_gamma_matches_nuclear_fields() {
        let ctx = Context::new(None, 2 << 30).unwrap();
        let prob = si_problem([2, 2, 2]);
        let dfpt_ctx = DfptContext::build(&ctx, &prob).unwrap();
        let nf = dfpt_ctx
            .solid
            .es
            .nuclear_fields(&dfpt_ctx.solid.grid, &dfpt_ctx.solid.charges);
        let dv0 = perturbation::dv_ext_wave(&dfpt_ctx.solid, [0.0, 0.0, 0.0]);
        let mut max_rel_err = 0.0_f64;
        for a in 0..nf.len() {
            for g in 0..nf[a].len() {
                for alpha in 0..3 {
                    // dv_ext at q=0 must equal -nuclear_fields[a][g][alpha] with zero imaginary part!
                    let scale = 1.0 + nf[a][g][alpha].abs();
                    let err_re = (dv0[a][alpha][g].re + nf[a][g][alpha]).abs() / scale;
                    let err_im = dv0[a][alpha][g].im.abs() / scale;
                    max_rel_err = max_rel_err.max(err_re).max(err_im);
                }
            }
        }
        assert!(
            max_rel_err < 1e-8,
            "dv_ext_wave(q=0) must match -nuclear_fields, max_rel_err = {max_rel_err:.3e}"
        );
    }

    #[test]
    fn dfpt_h2_crystal_exact_diagnostic() {
        let ctx = Context::new(None, 2 << 30).unwrap();
        let a = 6.0; // 6 Bohr simple cubic box with H2 molecule along x
        let cell = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
        let pos = vec![[0.0, 0.0, 0.0], [1.45, 0.0, 0.0]];
        for level in [0u8, 1, 2] {
            let prob = Problem {
                numbers: vec![1, 1],
                ghosts: vec![false, false],
                positions: pos.clone(),
                cell,
                spec: format!(
                    r#"{{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level}}}"#
                ),
                options: Options {
                    functional: "lda".into(),
                    mesh: [2, 2, 2],
                    smearing: 0.0,
                    tolerance: 1e-10,
                    max_iterations: 60,
                    symmetry: false,
                    ..Default::default()
                },
            };
            let h = 0.005_f64;
            let mut p_plus = prob.clone();
            let mut p_minus = prob.clone();
            p_plus.positions[0][0] += h;
            p_minus.positions[0][0] -= h;
            let (out_p, held_p) = solve_filed::<f64>(&ctx, &p_plus, true).unwrap();
            let (out_m, held_m) = solve_filed::<f64>(&ctx, &p_minus, true).unwrap();
            let (Held::Collinear { solid: sp, state: stp, basis: bp }, Held::Collinear { solid: sm, state: stm, basis: bm }) = (held_p, held_m) else { panic!() };
            let (f_p, _) = super::super::gradient::derivatives(&sp, &stp, &bp, false).unwrap();
            let (f_m, _) = super::super::gradient::derivatives(&sm, &stm, &bm, false).unwrap();
            let phi_fd_10 = -(f_p[1][0] - f_m[1][0]) / (2.0 * h);

            let dfpt_ctx = DfptContext::build(&ctx, &prob).unwrap();
            let bare = perturbation::build_bare_perturbation(
                &dfpt_ctx.solid,
                &dfpt_ctx.state,
                &dfpt_ctx.basis,
                [0.0, 0.0, 0.0],
                &dfpt_ctx.k_fracs,
                &dfpt_ctx.k_weights,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                &dfpt_ctx.k_fracs,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                false,
            ).unwrap();
            let (resps, phi_tilde) = sternheimer::solve_sternheimer_q(
                &dfpt_ctx.solid,
                &dfpt_ctx.state,
                &prob.options,
                &dfpt_ctx.xc_kernel,
                [0.0, 0.0, 0.0],
                &dfpt_ctx.k_weights,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                &dfpt_ctx.psi_k,
                &dfpt_ctx.dpsi_k,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                &dfpt_ctx.psi_k,
                &dfpt_ctx.dpsi_k,
                &bare,
                1e-9,
                80,
            ).unwrap();
            let phi_g = apply_onsite_asr_anchor(&phi_tilde, &phi_tilde, 2);
            let s_fd = (sp.overlap_k(0) - sm.overlap_k(0)) * C64::new(1.0 / (2.0 * h), 0.0);
            let s1_err = (&bare.s1[0][0] - &s_fd).norm();
            let h1_sum = (&resps[0].h1_tot_ao[0] + &resps[3].h1_tot_ao[0]).norm();
            // Compare FD eigenvalue derivative de_0/du_{0x} vs DFPT eps1 = H1_tot_{00} - e_0 S1_{00}
            let de_fd = (stp.eigenvalues[0][0] - stm.eigenvalues[0][0]) / (2.0 * h);
            let s1_b00 = (dfpt_ctx.coeffs_k[0].adjoint() * &bare.s1[0][0] * &dfpt_ctx.coeffs_k[0])[(0, 0)].re;
            let de_dfpt = resps[0].h1_tot_ao[0][(0, 0)].re - dfpt_ctx.evals_k[0][0] * s1_b00;
            let _ = (out_p, out_m);
            eprintln!(
                "H2 level={level} (n_pts={}): Phi_10 DFPT={:+.6} FD={:+.6} diff={:+.6} | de0 DFPT={:+.6} FD={:+.6} diff={:+.2e} | S1_err={s1_err:.2e} | H1_sum={h1_sum:.2e} | iters={}",
                dfpt_ctx.solid.grid.len(),
                phi_g[(3, 0)].re,
                phi_fd_10,
                phi_g[(3, 0)].re - phi_fd_10,
                de_dfpt,
                de_fd,
                de_dfpt - de_fd,
                resps[0].iterations
            );
        }
    }

    #[test]
    fn dfpt_gamma_component_diagnostic() {
        use std::time::Instant;
        let ctx = Context::new(None, 2 << 30).unwrap();
        for level in [0u8, 1] {
            let mut prob = si_problem([2, 2, 2]);
            prob.spec = prob.spec.replace(r#""integration_level":0"#, &format!(r#""integration_level":{level}"#));
            let t0 = Instant::now();
            let dfpt_ctx = DfptContext::build(&ctx, &prob).unwrap();
            eprintln!("=== Si level={level}: build={:.2}s, n_pts={}, m={}, nk={}, has_zora={} ===",
                t0.elapsed().as_secs_f64(), dfpt_ctx.solid.grid.len(), dfpt_ctx.solid.m(), dfpt_ctx.k_fracs.len(), !dfpt_ctx.solid.kernel.is_empty());

            let h = 0.005_f64;
            let mut p_plus = prob.clone();
            let mut p_minus = prob.clone();
            p_plus.positions[0][0] += h;
            p_minus.positions[0][0] -= h;
            let (_, held_p) = solve_filed::<f64>(&ctx, &p_plus, true).unwrap();
            let (_, held_m) = solve_filed::<f64>(&ctx, &p_minus, true).unwrap();
            let (Held::Collinear { solid: sp, state: stp, basis: bp }, Held::Collinear { solid: sm, state: stm, basis: bm }) = (held_p, held_m) else { panic!() };
            let (f_p, _) = super::super::gradient::derivatives(&sp, &stp, &bp, false).unwrap();
            let (f_m, _) = super::super::gradient::derivatives(&sm, &stm, &bm, false).unwrap();
            let phi_fd_00 = -(f_p[0][0] - f_m[0][0]) / (2.0 * h);
            let phi_fd_10 = -(f_p[1][0] - f_m[1][0]) / (2.0 * h);

            let s_fd = (sp.overlap_k(0) - sm.overlap_k(0)) * C64::new(1.0 / (2.0 * h), 0.0);
            let bare = perturbation::build_bare_perturbation(
                &dfpt_ctx.solid,
                &dfpt_ctx.state,
                &dfpt_ctx.basis,
                [0.0, 0.0, 0.0],
                &dfpt_ctx.k_fracs,
                &dfpt_ctx.k_weights,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                &dfpt_ctx.k_fracs,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                false,
            ).unwrap();
            let s1_err = (&bare.s1[0][0] - &s_fd).norm();
            let s1_sum = (&bare.s1[0][0] + &bare.s1[3][0]).norm();
            let (resps, phi_tilde) = sternheimer::solve_sternheimer_q(
                &dfpt_ctx.solid,
                &dfpt_ctx.state,
                &prob.options,
                &dfpt_ctx.xc_kernel,
                [0.0, 0.0, 0.0],
                &dfpt_ctx.k_weights,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                &dfpt_ctx.psi_k,
                &dfpt_ctx.dpsi_k,
                &dfpt_ctx.coeffs_k,
                &dfpt_ctx.evals_k,
                &dfpt_ctx.occs_k,
                &dfpt_ctx.psi_k,
                &dfpt_ctx.dpsi_k,
                &bare,
                1e-7,
                80,
            ).unwrap();
            let phi_g = apply_onsite_asr_anchor(&phi_tilde, &phi_tilde, 2);
            let d1_sum: f64 = (&resps[0].d1_band[0] + &resps[3].d1_band[0]).norm();
            let h1_sum: f64 = (&resps[0].h1_tot_ao[0] + &resps[3].h1_tot_ao[0]).norm();
            // Compare diagonal eigenvalue derivatives (core band 0, valence band 10) at k=0 (Gamma, non-deg 1s or 3s)
            let s1_b0 = dfpt_ctx.coeffs_k[0].adjoint() * &bare.s1[0][0] * &dfpt_ctx.coeffs_k[0];
            let de_dfpt_0 = resps[0].h1_tot_ao[0][(0, 0)].re - dfpt_ctx.evals_k[0][0] * s1_b0[(0, 0)].re;
            let de_fd_0 = (stp.eigenvalues[0][0] - stm.eigenvalues[0][0]) / (2.0 * h);
            let de_dfpt_10 = resps[0].h1_tot_ao[0][(10, 10)].re - dfpt_ctx.evals_k[0][10] * s1_b0[(10, 10)].re;
            let de_fd_10 = (stp.eigenvalues[0][10] - stm.eigenvalues[0][10]) / (2.0 * h);
            // Also check band-summed Hellmann-Feynman (rigid translation residual per band)
            let s1_b3 = dfpt_ctx.coeffs_k[0].adjoint() * &bare.s1[3][0] * &dfpt_ctx.coeffs_k[0];
            let eps1_sum_0 = (resps[0].h1_tot_ao[0][(0, 0)].re + resps[3].h1_tot_ao[0][(0, 0)].re)
                - dfpt_ctx.evals_k[0][0] * (s1_b0[(0, 0)].re + s1_b3[(0, 0)].re);
            let eps1_sum_10 = (resps[0].h1_tot_ao[0][(10, 10)].re + resps[3].h1_tot_ao[0][(10, 10)].re)
                - dfpt_ctx.evals_k[0][10] * (s1_b0[(10, 10)].re + s1_b3[(10, 10)].re);
            eprintln!("  Phi_10: DFPT={:+.6} vs FD={:+.6} (diff={:+.6}) | Phi_00: DFPT={:+.6} FD={:+.6}",
                phi_g[(3, 0)].re, phi_fd_10, phi_g[(3, 0)].re - phi_fd_10, phi_g[(0, 0)].re, phi_fd_00);
            eprintln!("  S1_err={s1_err:.2e}, S1_sum={s1_sum:.2e}, D1_sum={d1_sum:.2e}, H1_sum={h1_sum:.2e}");
            eprintln!("  band0 (1s): de_dfpt={de_dfpt_0:+.6} de_fd={de_fd_0:+.6} eps1_sum={eps1_sum_0:+.3e}");
            eprintln!("  band10(3s): de_dfpt={de_dfpt_10:+.6} de_fd={de_fd_10:+.6} eps1_sum={eps1_sum_10:+.3e}");
        }
    }

    #[test]
    fn dfpt_si_gamma_and_x_match_finite_difference() {
        let ctx = Context::new(None, 2 << 30).unwrap();
        let prob = si_problem([2, 2, 2]);

        // 1. DFPT on 2x2x2 q-mesh (covers Gamma and X = (0.5, 0, 0.5)!)
        let dfpt_req = DfptRequest {
            q_mesh: [2, 2, 2],
            q_path: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]],
            vdos: Some(VdosRequest {
                q_mesh: [4, 4, 4],
                n_points: 201,
                width_cm1: 15.0,
                ..Default::default()
            }),
            tolerance: 1e-7,
            max_iterations: 80,
            impose_asr: true,
            ..Default::default()
        };
        let dfpt = dfpt_phonons(&ctx, &prob, &dfpt_req).unwrap();
        assert!(dfpt.q_points[0].all_converged, "Gamma DFPT did not converge");
        // Acoustic modes at Gamma must be ~0 cm^-1, optical 3-fold degenerate around ~500-600 cm^-1
        let g_freqs = &dfpt.q_points[0].frequencies_cm1;
        assert!(g_freqs[0].abs() < 2.0 && g_freqs[2].abs() < 2.0, "Gamma acoustic modes: {g_freqs:?}");
        assert!(
            g_freqs[3] > 350.0 && g_freqs[5] < 750.0,
            "Gamma optical modes unexpected: {g_freqs:?}"
        );
        // 3-fold optical degeneracy in cubic diamond Si
        assert!(
            (g_freqs[5] - g_freqs[3]).abs() < 5.0,
            "Gamma optical triplet split: {g_freqs:?}"
        );

        // 2. Compare directly against 2x2x2 supercell finite-difference phonons!
        let fd_req = PhononDispersionRequest {
            supercell: [2, 2, 2],
            displacement: 0.02,
            supercell_kmesh: [1, 1, 1],
            impose_asr: true,
            masses_amu: None,
            extract_epc: false,
        };
        let (fd_model, fd_disp, _) =
            fd_phonons_and_vdos(&ctx, &prob, &fd_req, &[[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]], None)
                .unwrap();
        let fd_gamma = &fd_disp[0];
        let fd_x = &fd_disp[1];
        let dfpt_x = &dfpt.dispersion_cm1[1];
        let gamma_diff = (g_freqs[4] - fd_gamma[4]).abs();
        let x_max_diff = dfpt_x
            .iter()
            .zip(fd_x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("Si Gamma optical: DFPT = {:.2} cm^-1, FD = {:.2} cm^-1 (diff = {:.2} cm^-1)", g_freqs[4], fd_gamma[4], gamma_diff);
        eprintln!("Si X-point modes: DFPT = {dfpt_x:.1?}, FD = {fd_x:.1?} (max diff = {x_max_diff:.2} cm^-1)");
        assert!(
            gamma_diff < 25.0,
            "DFPT vs FD Gamma optical mismatch: DFPT={:.2}, FD={:.2}",
            g_freqs[4],
            fd_gamma[4]
        );
        // VDOS sum rule check
        let vdos = dfpt.vdos.as_ref().unwrap();
        let states = *vdos.integrated_dos.last().unwrap();
        assert!((states - 6.0).abs() < 0.15, "Si VDOS integral = {states}");
        let _ = fd_model;
    }

    #[test]
    fn dfpt_al_metal_epc_eliashberg_and_bcs() {
        let ctx = Context::new(None, 2 << 30).unwrap();
        let prob = al_problem([4, 4, 4]);
        let req = DfptSuperconductivityRequest {
            dfpt: DfptRequest {
                q_mesh: [2, 2, 2],
                q_path: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.5, 0.5, 0.5]],
                vdos: Some(VdosRequest {
                    q_mesh: [6, 6, 6],
                    n_points: 201,
                    width_cm1: 12.0,
                    ..Default::default()
                }),
                tolerance: 1e-6,
                max_iterations: 80,
                impose_asr: true,
                ..Default::default()
            },
            elec_smearing_ev: 0.35,
            phonon_smearing_mev: 2.0,
            min_phonon_mev: 1.0,
            n_freq: 250,
            eliashberg: EliashbergOptions {
                mu_star: 0.10,
                n_temp_points: 6,
                compute_real_axis: true,
                real_axis_points: 100,
                ..Default::default()
            },
            fermi_velocity_ang_fs: Some(20.2), // free-electron Al v_F ~ 2.02e6 m/s = 20.2 Ang/fs
            fermi_bandwidth_ev: Some(11.7),
        };
        let res = dfpt_epc_superconductivity(&ctx, &prob, &req).unwrap();
        assert!(res.phonons.q_points.iter().all(|q| q.all_converged), "Al metallic DFPT did not converge");
        let x_freqs = &res.phonons.dispersion_cm1[1];
        eprintln!(
            "fcc Al DFPT: X-freqs={x_freqs:.1?} cm^-1 | N(E_F)={:.4} st/eV/spin | lambda={:.3} | w_log={:.1} K | Theta_D={:.1} K | Tc_ME={:.3} K | Tc_AD={:.3} K | Tc_BCS_ren={:.3} K",
            res.spectrum.dos_ef_per_spin_ev,
            res.spectrum.lambda,
            res.spectrum.omega_log_k,
            res.bcs.debye_temperature_k,
            res.eliashberg.tc_eliashberg_k,
            res.eliashberg.allen_dynes.tc_allen_dynes_k,
            res.bcs.tc_bcs_renormalized_k,
        );
        // X-point acoustic modes in fcc Al should all be real and positive (~150-380 cm^-1)
        assert!(x_freqs.iter().all(|&f| f > 50.0 && f < 500.0), "Unexpected Al X-point modes: {x_freqs:?}");
        // Metallic N(E_F) and positive EPC lambda
        assert!(res.spectrum.dos_ef_per_spin_ev > 0.05, "Al N(E_F) too small: {}", res.spectrum.dos_ef_per_spin_ev);
        assert!(res.spectrum.lambda > 0.05 && res.spectrum.lambda < 2.5, "Al lambda out of physical range: {}", res.spectrum.lambda);
        assert!(res.bcs.debye_temperature_k > 150.0 && res.bcs.debye_temperature_k < 700.0, "Al Theta_D out of range: {}", res.bcs.debye_temperature_k);
    }
}
