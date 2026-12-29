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
use crate::real::MolecularReal;
use crate::spectroscopy::{atomic_mass_amu, non_analytical_dynamical_matrix, NacParams};
use crate::superconductivity::{
    approximate_bcs_parameters, compute_eliashberg_from_epc, solve_isotropic_eliashberg,
    BcsParameters, EliashbergOptions, EliashbergReal, EliashbergResult, EliashbergSpectrum,
    QPointEpcInput,
};
use mandacaru_basis::Basis;
use mandacaru_math::linalg::eigen;
use mandacaru_math::units::HARTREE_TO_EV;
use mandacaru_math::{Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use perturbation::{
    add_carrying, build_bare_perturbation, czero, rounded, BarePerturbation, CMat, Carried,
};
use std::f64::consts::PI;
use sternheimer::{eval_band_orbitals, solve_sternheimer_q, PerturbationResponse, XcPointKernel};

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

/// Converged DFPT result at a single phonon wavevector $\mathbf{q}$. Wavevectors and weights
/// of the request are `f64`; every computed field is in the scalar `R` of the run.
#[derive(Clone, Debug)]
pub struct DfptQPoint<R: MolecularReal = f64> {
    pub q_frac: [f64; 3],
    pub weight: f64,
    /// Exact Hermitian $3N \times 3N$ DFPT force-constant matrix $\Phi(\mathbf{q})$ (Ha / Bohr²).
    pub force_constants: CMat<R>,
    /// Signed phonon frequencies (Hartree; negative denotes imaginary mode).
    pub frequencies_ha: Vec<R>,
    /// Signed phonon frequencies ($\text{cm}^{-1}$).
    pub frequencies_cm1: Vec<R>,
    /// Signed phonon frequencies (THz).
    pub frequencies_thz: Vec<R>,
    /// Mass-weighted orthonormal eigenvectors (columns = modes, rows = `3*atom + axis`).
    pub eigenvectors: CMat<R>,
    /// Sternheimer iteration counts per Cartesian perturbation `0..3N`.
    pub iterations: Vec<usize>,
    /// Maximum final Sternheimer residual across perturbations.
    pub max_residual: R,
    pub all_converged: bool,
    /// Converged band-frame self-consistent first-order Hamiltonian $H^{(1),\text{tot}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$
    /// (`[3*N][nk]`) for direct exact moving-basis electron–phonon coupling.
    pub h1_tot_band: Vec<Vec<CMat<R>>>,
    /// Band-frame moving-basis bra overlap $S^{(1),\text{bra}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub s1_bra_band: Vec<Vec<CMat<R>>>,
    /// Band-frame moving-basis ket overlap $S^{(1),\text{ket}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub s1_ket_band: Vec<Vec<CMat<R>>>,
    /// Index mapping `kq_map[ik]` into `k_eigenvalues_ha` when $\mathbf{q}$ is commensurate,
    /// or `None` if off-mesh (in which case `evals_kq` holds the shifted energies).
    pub evals_kq: Vec<Vec<R>>,
}

/// Complete DFPT phonon, real-space IFC, band dispersion, and VDOS result.
#[derive(Clone, Debug)]
pub struct DfptPhononResult<R: MolecularReal = f64> {
    pub cell_bohr: [[f64; 3]; 3],
    pub numbers: Vec<u8>,
    pub positions_bohr: Vec<[f64; 3]>,
    pub masses_amu: Vec<R>,
    pub q_mesh: [usize; 3],
    pub q_points: Vec<DfptQPoint<R>>,
    /// Real-space IFC model obtained by exact inverse Fourier transform of the DFPT $\Phi(\mathbf{q})$ mesh.
    pub force_constant_model: ForceConstantModel<R>,
    pub dispersion_q_points: Vec<[f64; 3]>,
    pub dispersion_cm1: Vec<Vec<R>>,
    pub dispersion_thz: Vec<Vec<R>>,
    pub vdos: Option<VdosResult<R>>,
    pub fermi_ha: R,
    pub k_fracs: Vec<[f64; 3]>,
    pub k_weights: Vec<R>,
    pub k_eigenvalues_ha: Vec<Vec<R>>,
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
pub struct DfptSuperconductivityResult<R: MolecularReal = f64> {
    pub phonons: DfptPhononResult<R>,
    pub spectrum: EliashbergSpectrum<R>,
    pub eliashberg: EliashbergResult<R>,
    pub bcs: BcsParameters<R>,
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
#[allow(clippy::type_complexity)]
fn diagonalize_force_constants<R: MolecularReal>(
    phi: &CMat<R>,
    masses_amu: &[R],
    nac: Option<&NacParams>,
) -> Result<(Vec<R>, Vec<R>, Vec<R>, CMat<R>)> {
    let n_atoms = masses_amu.len();
    let dim = 3 * n_atoms;
    let inv_sm: Vec<R> = masses_amu
        .iter()
        .map(|&m| R::ONE / (m * R::constant(AMU_TO_ME)).sqrt())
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
                dmat[(r, c)] += Complex::new(d_na[(r, c)], R::ZERO);
            }
        }
    }
    let d_herm = (&dmat + dmat.adjoint()) * rounded::<R>(0.5, 0.0);
    let (evals, evecs) = eigen(d_herm)?;
    let freqs_ha: Vec<R> = evals
        .into_iter()
        .map(|w2| {
            if w2 >= R::ZERO {
                w2.sqrt()
            } else {
                -(-w2).sqrt()
            }
        })
        .collect();
    let freqs_cm1: Vec<R> = freqs_ha
        .iter()
        .map(|&w| w * R::constant(HA_TO_CM1))
        .collect();
    let freqs_thz: Vec<R> = freqs_cm1
        .iter()
        .map(|&w| w * R::constant(CM1_TO_THZ))
        .collect();
    Ok((freqs_ha, freqs_cm1, freqs_thz, evecs))
}

/// Apply the exact $\mathbf{q}$-independent on-site ASR anchor from $\tilde{\Phi}(\mathbf{0})$:
/// $\Phi_{\kappa'\beta,\kappa\alpha}(\mathbf{q}) = \tilde{\Phi}_{\kappa'\beta,\kappa\alpha}(\mathbf{q})
/// - \delta_{\kappa'\kappa} \sum_{\kappa''} \tilde{\Phi}_{\kappa''\beta,\kappa\alpha}(\mathbf{0})$.
fn apply_onsite_asr_anchor<R: MolecularReal>(
    phi_q: &Carried<R>,
    phi_gamma: &Carried<R>,
    n_atoms: usize,
) -> CMat<R> {
    let mut out = phi_q.clone();
    for kappa in 0..n_atoms {
        for beta in 0..3 {
            for alpha in 0..3 {
                let mut col_sum = czero::<R>();
                let mut col_low = czero::<R>();
                for kp in 0..n_atoms {
                    let at = (3 * kp + beta, 3 * kappa + alpha);
                    add_carrying(&mut col_sum, &mut col_low, phi_gamma.high[at]);
                    col_low += phi_gamma.low[at];
                }
                // Symmetrize the real on-site 3x3 block for exact Hermiticity
                let at = (3 * kappa + beta, 3 * kappa + alpha);
                out.add(at, -Complex::new(col_sum.re, R::ZERO));
                out.low[at].re -= col_low.re;
            }
        }
    }
    out.hermitian().value()
}

/// The converged mesh has `k` and `-k` as one point of doubled weight (time reversal), while a
/// phonon at `q` needs both: `k + q` and `-k + q` are different states. Restore every merged `-k`
/// right after its `k`, with half the weight each, the conjugated coefficients and the same
/// eigenvalues and occupations. A point with `2k` a reciprocal vector is its own mate.
fn restore_time_reversed<R: MolecularReal>(
    kpoints: &[lattice::KPoint],
    state: &mut State<R>,
) -> Vec<lattice::KPoint> {
    let coefficients = std::mem::take(&mut state.coefficients);
    let eigenvalues = std::mem::take(&mut state.eigenvalues);
    let occupations = std::mem::take(&mut state.occupations);
    let mut full = Vec::with_capacity(2 * kpoints.len());
    for (((kp, c), e), f) in kpoints
        .iter()
        .zip(coefficients)
        .zip(eigenvalues)
        .zip(occupations)
    {
        let merged = kp.fraction.iter().any(|&x| {
            let twice = 2.0 * x;
            (twice - twice.round()).abs() > 1e-8
        });
        let weight = if merged { 0.5 * kp.weight } else { kp.weight };
        full.push(lattice::KPoint {
            fraction: kp.fraction,
            weight,
        });
        if merged {
            full.push(lattice::KPoint {
                fraction: kp.fraction.map(|x| wrap_frac(-x)),
                weight,
            });
            state.coefficients.push(c.clone());
            state.coefficients.push(c.conjugate());
            state.eigenvalues.push(e.clone());
            state.eigenvalues.push(e);
            state.occupations.push(f.clone());
            state.occupations.push(f);
        } else {
            state.coefficients.push(c);
            state.eigenvalues.push(e);
            state.occupations.push(f);
        }
    }
    full
}

/// The number of filled bands of an insulator: every occupation of the mesh is zero or
/// `degeneracy`, and every k-point fills the same number of bands. `None` for a metal.
fn filled_bands<R: MolecularReal>(occupations: &[Vec<R>], degeneracy: f64) -> Option<usize> {
    let tolerance = R::constant(1e-6);
    let full = R::constant(degeneracy);
    let mut filled = None;
    for f in occupations {
        let count = f.iter().filter(|&&x| (x - full).mag() <= tolerance).count();
        let empty = f.iter().filter(|&&x| x.mag() <= tolerance).count();
        if count + empty != f.len() || filled.is_some_and(|n| n != count) {
            return None;
        }
        filled = Some(count);
    }
    filled
}

/// Occupations of the shifted `k+q` states of an incommensurate `q`. An insulator fills its
/// lowest `N_occ` bands (the SCF Fermi level may sit anywhere in the gap, and outside the gap of
/// the shifted bands); a metal fills against the converged Fermi level.
fn occupations_shifted<R: MolecularReal>(
    evals_kq: &[Vec<R>],
    occupations: &[Vec<R>],
    fermi_ha: R,
    smearing: f64,
    degeneracy: f64,
) -> Vec<Vec<R>> {
    match filled_bands(occupations, degeneracy) {
        // The bands come sorted by energy.
        Some(n) => evals_kq
            .iter()
            .map(|e| {
                (0..e.len())
                    .map(|i| R::constant(if i < n { degeneracy } else { 0.0 }))
                    .collect()
            })
            .collect(),
        None => evals_kq
            .iter()
            .map(|e| occupations_at_fermi(e, fermi_ha, smearing, degeneracy))
            .collect(),
    }
}

/// Fermi-Dirac or step occupations of a metal at the shifted $\mathbf{k}+\mathbf{q}$ eigenvalues
/// against the converged SCF Fermi level.
fn occupations_at_fermi<R: MolecularReal>(
    evals: &[R],
    fermi_ha: R,
    smearing: f64,
    degeneracy: f64,
) -> Vec<R> {
    let degeneracy = R::constant(degeneracy);
    evals
        .iter()
        .map(|&e| {
            if smearing > 0.0 {
                let x = (e - fermi_ha) / R::constant(smearing);
                if x > R::constant(40.0) {
                    R::ZERO
                } else if x < R::constant(-40.0) {
                    degeneracy
                } else {
                    degeneracy / (x.exp() + R::ONE)
                }
            } else if e <= fermi_ha + R::constant(1e-8) {
                degeneracy
            } else {
                R::ZERO
            }
        })
        .collect()
}

/// Band energies and weights of the converged `R` run, which reports them through `f64`.
fn narrowed<R: MolecularReal>(values: &[f64]) -> Vec<R> {
    values.iter().map(|&v| R::constant(v)).collect()
}

/// Prepare unreduced ground-state `Solid<R>`, `State<R>`, `Basis`, and precomputed
/// band orbitals / XC point kernel for DFPT.
struct DfptContext<R: MolecularReal> {
    basis: Basis,
    solid: Solid<R>,
    state: State<R>,
    fermi_ha: R,
    levels: Vec<Level>,
    /// The whole mesh, `k` and `-k` both (`solid.kpoints` has them merged).
    kpoints: Vec<lattice::KPoint>,
    k_fracs: Vec<[f64; 3]>,
    k_weights: Vec<R>,
    coeffs_k: Vec<CMat<R>>,
    evals_k: Vec<Vec<R>>,
    occs_k: Vec<Vec<R>>,
    psi_k: Vec<CMat<R>>,
    dpsi_k: Vec<[CMat<R>; 3]>,
    xc_kernel: XcPointKernel<R>,
}

/// The Bloch states of one k sampling on the grid: the mesh, or the mesh shifted by `q`.
struct Sampling<'a, R: MolecularReal> {
    fracs: &'a [[f64; 3]],
    coeffs: &'a [CMat<R>],
    evals: &'a [Vec<R>],
    occs: &'a [Vec<R>],
    psi: &'a [CMat<R>],
    dpsi: &'a [[CMat<R>; 3]],
}

/// The states at `k + q`, owned.
struct Shifted<R: MolecularReal> {
    fracs: Vec<[f64; 3]>,
    coeffs: Vec<CMat<R>>,
    evals: Vec<Vec<R>>,
    occs: Vec<Vec<R>>,
    psi: Vec<CMat<R>>,
    dpsi: Vec<[CMat<R>; 3]>,
    /// `q` is not commensurate with the k mesh.
    off_mesh: bool,
}

impl<R: MolecularReal> Shifted<R> {
    fn sampling(&self) -> Sampling<'_, R> {
        Sampling {
            fracs: &self.fracs,
            coeffs: &self.coeffs,
            evals: &self.evals,
            occs: &self.occs,
            psi: &self.psi,
            dpsi: &self.dpsi,
        }
    }
}

/// One wavevector before the on-site sum rule.
struct RawQ<R: MolecularReal> {
    phi_tilde: Carried<R>,
    /// The raw Gamma matrix of the shifted sampling, for a `q` off the mesh.
    shifted_gamma: Option<Carried<R>>,
    iterations: Vec<usize>,
    max_residual: R,
    all_converged: bool,
    h1_tot_band: Vec<Vec<CMat<R>>>,
    s1_bra_band: Vec<Vec<CMat<R>>>,
    s1_ket_band: Vec<Vec<CMat<R>>>,
    evals_kq: Vec<Vec<R>>,
}

impl<R: MolecularReal> DfptContext<R> {
    fn build(ctx: &Context, problem: &Problem) -> Result<Self> {
        let mut unreduced = problem.clone();
        unreduced.options.symmetry = false;
        if unreduced.options.spinor {
            return Err(invalid(
                "DFPT currently supports spin-restricted collinear NAO-AE states",
            ));
        }
        if unreduced.options.moment.is_some() || unreduced.options.free_moment {
            return Err(invalid(
                "DFPT currently supports spin-restricted (non-magnetic) NAO-AE states",
            ));
        }
        let def = mandacaru_models::functional(&unreduced.options.functional)?;
        if def.semilocal.meta() || def.screened_exchange.is_some() || def.nonlocal_b.is_some() {
            return Err(invalid(
                "DFPT currently supports LDA and GGA (e.g. PBE) semilocal functionals",
            ));
        }

        let (output, held) = solve_filed::<R>(ctx, &unreduced, false)?;
        let Held::Collinear {
            basis,
            solid,
            mut state,
        } = held
        else {
            return Err(invalid(
                "DFPT requires a collinear unreduced NAO-AE crystal state",
            ));
        };
        if state.channels != 1 {
            return Err(invalid(
                "DFPT currently requires a spin-restricted (1-channel) state",
            ));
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

        let kpoints = restore_time_reversed(&solid.kpoints, &mut state);
        let k_fracs: Vec<[f64; 3]> = kpoints.iter().map(|kp| kp.fraction).collect();
        let k_weights: Vec<R> = kpoints.iter().map(|kp| R::constant(kp.weight)).collect();
        let coeffs_k: Vec<CMat<R>> = state.coefficients.clone();
        let evals_k: Vec<Vec<R>> = state.eigenvalues.clone();
        let occs_k: Vec<Vec<R>> = state.occupations.clone();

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
            fermi_ha: R::constant(output.fermi),
            levels,
            kpoints,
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

    /// The ground-state Bloch states of the mesh.
    fn mesh(&self) -> Sampling<'_, R> {
        Sampling {
            fracs: &self.k_fracs,
            coeffs: &self.coeffs_k,
            evals: &self.evals_k,
            occs: &self.occs_k,
            psi: &self.psi_k,
            dpsi: &self.dpsi_k,
        }
    }

    /// The Bloch states at `k + q` for every `k` of the mesh: those of the mesh when `q` is
    /// commensurate with it, else a non-self-consistent solution in the converged potential.
    fn shifted(&self, ctx: &Context, problem: &Problem, q_frac: [f64; 3]) -> Result<Shifted<R>> {
        let need_grad = self.xc_kernel.gradient;
        let fracs: Vec<[f64; 3]> = self
            .k_fracs
            .iter()
            .map(|kf| [kf[0] + q_frac[0], kf[1] + q_frac[1], kf[2] + q_frac[2]])
            .collect();
        if let Some(map) = commensurate_map(&self.k_fracs, q_frac) {
            return Ok(Shifted {
                fracs,
                coeffs: map.iter().map(|&j| self.coeffs_k[j].clone()).collect(),
                evals: map.iter().map(|&j| self.evals_k[j].clone()).collect(),
                occs: map.iter().map(|&j| self.occs_k[j].clone()).collect(),
                psi: map.iter().map(|&j| self.psi_k[j].clone()).collect(),
                dpsi: if need_grad {
                    map.iter().map(|&j| self.dpsi_k[j].clone()).collect()
                } else {
                    vec![]
                },
                off_mesh: false,
            });
        }
        let cell = Cell::new(problem.cell)?;
        let kpoints: Vec<lattice::KPoint> = fracs
            .iter()
            .zip(&self.kpoints)
            .map(|(&fraction, k)| lattice::KPoint {
                fraction,
                weight: k.weight,
            })
            .collect();
        let solid = Solid::<R>::with_kpoints(
            ctx,
            &self.basis,
            &cell,
            (&self.solid.numbers, &self.solid.charges),
            &problem.positions,
            &self.levels,
            kpoints,
        )?;
        let states = solid.bloch_states(&self.state)?;
        let coeffs: Vec<CMat<R>> = states[0].iter().map(|(_, c)| c.clone()).collect();
        let evals: Vec<Vec<R>> = states[0].iter().map(|(e, _)| narrowed(e)).collect();
        let occs = occupations_shifted(
            &evals,
            &self.occs_k,
            self.fermi_ha,
            problem.options.smearing,
            self.state.degeneracy,
        );
        let (psi, dpsi) = eval_band_orbitals(&self.solid, &fracs, &coeffs, need_grad);
        Ok(Shifted {
            fracs,
            coeffs,
            evals,
            occs,
            psi,
            dpsi,
            off_mesh: true,
        })
    }

    /// The perturbations and their self-consistent response between the states `k` and `kq`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn linear_response(
        &self,
        problem: &Problem,
        k: Sampling<'_, R>,
        kq: Sampling<'_, R>,
        q_frac: [f64; 3],
        tol: f64,
        max_iter: usize,
    ) -> Result<(
        BarePerturbation<R>,
        Vec<PerturbationResponse<R>>,
        Carried<R>,
    )> {
        let bare = build_bare_perturbation(
            &self.solid,
            &self.state,
            &self.basis,
            q_frac,
            k.fracs,
            &self.k_weights,
            k.coeffs,
            k.evals,
            k.occs,
            kq.fracs,
            kq.coeffs,
            kq.evals,
            kq.occs,
            self.xc_kernel.gradient,
        )?;
        let (responses, phi_tilde) = solve_sternheimer_q(
            &self.solid,
            &self.state,
            &problem.options,
            &self.xc_kernel,
            q_frac,
            &self.k_weights,
            k.coeffs,
            k.evals,
            k.occs,
            k.psi,
            k.dpsi,
            kq.coeffs,
            kq.evals,
            kq.occs,
            kq.psi,
            kq.dpsi,
            &bare,
            tol,
            max_iter,
        )?;
        Ok((bare, responses, phi_tilde))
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
    ) -> Result<RawQ<R>> {
        let nk = self.k_fracs.len();
        let shifted = self.shifted(ctx, problem, q_frac)?;
        let (bare, responses, phi_tilde) = self.linear_response(
            problem,
            self.mesh(),
            shifted.sampling(),
            q_frac,
            tol,
            max_iter,
        )?;

        let n_pert = responses.len();
        let iterations: Vec<usize> = responses.iter().map(|r| r.iterations).collect();
        let mut max_residual =
            responses
                .iter()
                .map(|r| r.residual)
                .fold(R::ZERO, |a, b| if b > a { b } else { a });
        let mut all_converged = responses.iter().all(|r| r.converged);

        // Off the mesh, half of `phi_tilde(q)` carries the ground state of the shifted sampling,
        // whose charge and density differ from the mesh's: its on-site terms (large, the core
        // and nuclear ones) cancel only against the Gamma response of both samplings.
        let shifted_gamma = if shifted.off_mesh {
            let (_, responses, phi) = self.linear_response(
                problem,
                shifted.sampling(),
                shifted.sampling(),
                [0.0; 3],
                tol,
                max_iter,
            )?;
            for r in &responses {
                if r.residual > max_residual {
                    max_residual = r.residual;
                }
                all_converged &= r.converged;
            }
            Some(phi)
        } else {
            None
        };
        let (coeffs_kq, evals_kq) = (shifted.coeffs, shifted.evals);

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

        Ok(RawQ {
            phi_tilde,
            shifted_gamma,
            iterations,
            max_residual,
            all_converged,
            h1_tot_band,
            s1_bra_band,
            s1_ket_band,
            evals_kq,
        })
    }
}

/// Inverse-FFT DFPT force-constant matrices $\Phi(\mathbf{q})$ on a uniform Gamma-centered
/// `q_mesh` into real-space interatomic force constants $\Phi(\mathbf{R})$ (`ForceConstantModel`).
fn ifft_dfpt_to_ifc<R: MolecularReal>(
    q_mesh: [usize; 3],
    cell: [[f64; 3]; 3],
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    masses_amu: Vec<R>,
    q_fracs: &[[f64; 3]],
    phi_qs: &[CMat<R>],
    impose_asr: bool,
) -> Result<ForceConstantModel<R>> {
    let [n0, n1, n2] = q_mesh;
    let n_q = n0 * n1 * n2;
    let n_prim = numbers.len();
    let dim = 3 * n_prim;
    if q_fracs.len() != n_q || phi_qs.len() != n_q {
        return Err(invalid(
            "DFPT IFFT requires full q_mesh force-constant matrices",
        ));
    }
    let inv_nq = 1.0 / n_q as f64;
    let mut ifc = Vec::with_capacity(n_q);
    for i0 in 0..n0 {
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let mut phi_r = DMatrix::<R>::zeros(dim, dim);
                for (iq, qf) in q_fracs.iter().enumerate() {
                    // Convention in ForceConstantModel::dynamical_matrix:
                    // Phi(q) = sum_R e^{-i 2 pi q.R} Phi(R)
                    // => inverse FFT: Phi(R) = (1/N_q) sum_q e^{+i 2 pi q.R} Phi(q)
                    let angle =
                        2.0 * PI * (qf[0] * i0 as f64 + qf[1] * i1 as f64 + qf[2] * i2 as f64);
                    let ph = rounded::<R>(angle.cos(), angle.sin()) * R::constant(inv_nq);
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
    ForceConstantModel::new(
        q_mesh, cell, numbers, positions, masses_amu, ifc, impose_asr,
    )
}

/// Evaluate VDOS on `vdos_req.q_mesh` from a [`ForceConstantModel`].
pub fn vdos_from_force_constants<R: MolecularReal>(
    model: &ForceConstantModel<R>,
    vdos_req: &VdosRequest,
) -> Result<VdosResult<R>> {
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
                q_freqs_cm1.push(
                    freqs_ha
                        .iter()
                        .map(|&w| w * R::constant(HA_TO_CM1))
                        .collect::<Vec<R>>(),
                );
                let mut mode_weights = Vec::with_capacity(n_modes);
                for nu in 0..n_modes {
                    let mut aw = vec![R::ZERO; n_atoms];
                    for a in 0..n_atoms {
                        let mut s = R::ZERO;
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
pub fn dfpt_phonons<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &DfptRequest,
) -> Result<DfptPhononResult<R>> {
    problem.require_periodic("phonons")?;
    ctx.install_pool(|| dfpt_phonons_inner(ctx, problem, request))
}

fn dfpt_phonons_inner<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &DfptRequest,
) -> Result<DfptPhononResult<R>> {
    let [nq0, nq1, nq2] = request.q_mesh;
    if nq0 == 0 || nq1 == 0 || nq2 == 0 {
        return Err(invalid("DFPT q_mesh dimensions must all be >= 1"));
    }
    let n_atoms = problem.numbers.len();
    let masses_amu: Vec<R> = match &request.masses_amu {
        Some(m) => {
            if m.len() != n_atoms {
                return Err(invalid("masses_amu length must match atom count"));
            }
            narrowed(m)
        }
        None => problem
            .numbers
            .iter()
            .map(|&z| atomic_mass_amu(z).map(R::constant))
            .collect::<Result<Vec<R>>>()?,
    };

    let dfpt_ctx = DfptContext::<R>::build(ctx, problem)?;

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
    let gamma = dfpt_ctx.solve_raw_q(
        ctx,
        problem,
        [0.0, 0.0, 0.0],
        request.tolerance,
        request.max_iterations,
    )?;
    let phi_gamma_tilde = gamma.phi_tilde;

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
        iterations: gamma.iterations,
        max_residual: gamma.max_residual,
        all_converged: gamma.all_converged,
        h1_tot_band: gamma.h1_tot_band,
        s1_bra_band: gamma.s1_bra_band,
        s1_ket_band: gamma.s1_ket_band,
        evals_kq: gamma.evals_kq,
    });

    // Solve remaining q-points on the mesh
    for &qf in &q_fracs[1..] {
        let raw =
            dfpt_ctx.solve_raw_q(ctx, problem, qf, request.tolerance, request.max_iterations)?;
        let phi_q = match &raw.shifted_gamma {
            Some(shifted) => {
                let anchor = phi_gamma_tilde.mean(shifted);
                apply_onsite_asr_anchor(&raw.phi_tilde, &anchor, n_atoms)
            }
            None => apply_onsite_asr_anchor(&raw.phi_tilde, &phi_gamma_tilde, n_atoms),
        };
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
            iterations: raw.iterations,
            max_residual: raw.max_residual,
            all_converged: raw.all_converged,
            h1_tot_band: raw.h1_tot_band,
            s1_bra_band: raw.s1_bra_band,
            s1_ket_band: raw.s1_ket_band,
            evals_kq: raw.evals_kq,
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
        let cm1: Vec<R> = ha.iter().map(|&w| w * R::constant(HA_TO_CM1)).collect();
        let thz: Vec<R> = cm1.iter().map(|&w| w * R::constant(CM1_TO_THZ)).collect();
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
pub fn dfpt_epc_superconductivity<R: MolecularReal + EliashbergReal>(
    ctx: &Context,
    problem: &Problem,
    request: &DfptSuperconductivityRequest,
) -> Result<DfptSuperconductivityResult<R>> {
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
    let phonons = dfpt_phonons::<R>(ctx, problem, &dfpt_req)?;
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
            if w_ha <= R::constant(1e-6) {
                continue;
            }
            let pref_atom: Vec<R> = phonons
                .masses_amu
                .iter()
                .map(|&mass| {
                    R::ONE / (R::constant(2.0) * mass * R::constant(AMU_TO_ME) * w_ha).sqrt()
                })
                .collect();
            for ik in 0..nk {
                let wk = phonons.k_weights[ik];
                let ek = &phonons.k_eigenvalues_ha[ik];
                let ekq = &qp.evals_kq[ik];
                for n_b in 0..m {
                    if (ek[n_b] - phonons.fermi_ha).mag() > R::constant(window_ha) {
                        continue;
                    }
                    for m_b in 0..m {
                        if (ekq[m_b] - phonons.fermi_ha).mag() > R::constant(window_ha) {
                            continue;
                        }
                        let mut g_val = czero::<R>();
                        for kappa in 0..n_atoms {
                            let pa = pref_atom[kappa];
                            for alpha in 0..3 {
                                let p = 3 * kappa + alpha;
                                let e_comp = qp.eigenvectors[(p, nu)];
                                if e_comp.norm_sqr() < R::constant(1e-24) {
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
            weight: R::constant(qp.weight),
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
        .filter(|&td| td > R::ONE)
        .unwrap_or_else(|| {
            [spectrum.omega_log_k, R::ONE]
                .into_iter()
                .fold(spectrum.omega2_k, |a, b| if b > a { b } else { a })
        });
    let cell = Cell::new(problem.cell)?;
    let bcs = approximate_bcs_parameters(
        spectrum.dos_ef_per_spin_ev,
        spectrum.lambda,
        R::constant(request.eliashberg.mu_star),
        debye_k,
        Some(R::constant(cell.volume)),
        request.fermi_velocity_ang_fs.map(R::constant),
        request.fermi_bandwidth_ev.map(R::constant),
    )?;

    Ok(DfptSuperconductivityResult {
        phonons,
        spectrum,
        eliashberg,
        bcs,
    })
}

/// Finite-displacement supercell phonon + VDOS convenience wrapper (for direct comparison with DFPT).
#[allow(clippy::type_complexity)]
pub fn fd_phonons_and_vdos<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    fd_req: &PhononDispersionRequest,
    q_path: &[[f64; 3]],
    vdos_req: Option<&VdosRequest>,
) -> Result<(ForceConstantModel<R>, Vec<Vec<R>>, Option<VdosResult<R>>)> {
    let (model, _epc) = phonon_dispersion_and_epc::<R>(ctx, problem, fd_req)?;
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

    type C64 = Complex<f64>;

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
        let mut prob = si_problem([1, 1, 1]);
        prob.spec = prob
            .spec
            .replace(r#""integration_level":1"#, r#""integration_level":0"#);
        let dfpt_ctx = DfptContext::<f64>::build(&ctx, &prob).unwrap();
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
    fn shifted_insulator_keeps_the_electron_count() {
        // Two bands filled on the mesh; the Fermi level left near the top of the gap lies above
        // the lowest empty band of the shifted k-point (H2, float32).
        let mesh = vec![vec![2.0_f32, 2.0, 0.0, 0.0]; 2];
        let shifted = vec![vec![-0.9_f32, -0.5, -0.2, 0.3]; 2];
        let occ = occupations_shifted(&shifted, &mesh, -0.036, 0.0, 2.0);
        assert!(occ.iter().all(|f| f.iter().sum::<f32>() == 4.0), "{occ:?}");
        // A metal (fractional occupations) keeps the Fermi rule.
        let metal = vec![vec![2.0_f32, 1.3, 0.0, 0.0]; 2];
        let occ = occupations_shifted(&shifted, &metal, -0.036, 0.0, 2.0);
        assert!(occ.iter().all(|f| f.iter().sum::<f32>() == 6.0), "{occ:?}");
    }

    #[test]
    fn dfpt_h2_crystal_exact_diagnostic() {
        let ctx = Context::new(None, 2 << 30).unwrap();
        let a = 6.0; // 6 Bohr simple cubic box with H2 molecule along x
        let cell = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
        let pos = vec![[0.0, 0.0, 0.0], [1.45, 0.0, 0.0]];
        let level = 0u8;
        {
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
                    mesh: [1, 1, 1],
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
            let (
                Held::Collinear {
                    solid: sp,
                    state: stp,
                    basis: bp,
                },
                Held::Collinear {
                    solid: sm,
                    state: stm,
                    basis: bm,
                },
            ) = (held_p, held_m)
            else {
                panic!()
            };
            let (f_p, _) = super::super::gradient::derivatives(&sp, &stp, &bp, false).unwrap();
            let (f_m, _) = super::super::gradient::derivatives(&sm, &stm, &bm, false).unwrap();
            let phi_fd_10 = -(f_p[1][0] - f_m[1][0]) / (2.0 * h);

            let dfpt_ctx = DfptContext::<f64>::build(&ctx, &prob).unwrap();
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
            )
            .unwrap();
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
            )
            .unwrap();
            let phi_g = apply_onsite_asr_anchor(&phi_tilde, &phi_tilde, 2);
            let s_fd = (sp.overlap_k(0) - sm.overlap_k(0)) * C64::new(1.0 / (2.0 * h), 0.0);
            let s1_err = (&bare.s1[0][0] - &s_fd).norm();
            let h1_sum = (&resps[0].h1_tot_ao[0] + &resps[3].h1_tot_ao[0]).norm();
            // Compare FD eigenvalue derivative de_0/du_{0x} vs DFPT eps1 = H1_tot_{00} - e_0 S1_{00}
            let de_fd = (stp.eigenvalues[0][0] - stm.eigenvalues[0][0]) / (2.0 * h);
            let s1_b00 = (dfpt_ctx.coeffs_k[0].adjoint() * &bare.s1[0][0] * &dfpt_ctx.coeffs_k[0])
                [(0, 0)]
                .re;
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
        let level = 0u8;
        {
            let mut prob = si_problem([1, 1, 1]);
            prob.spec = prob.spec.replace(
                r#""integration_level":1"#,
                &format!(r#""integration_level":{level}"#),
            );
            let t0 = Instant::now();
            let dfpt_ctx = DfptContext::<f64>::build(&ctx, &prob).unwrap();
            eprintln!(
                "=== Si level={level}: build={:.2}s, n_pts={}, m={}, nk={}, has_zora={} ===",
                t0.elapsed().as_secs_f64(),
                dfpt_ctx.solid.grid.len(),
                dfpt_ctx.solid.m(),
                dfpt_ctx.k_fracs.len(),
                !dfpt_ctx.solid.kernel.is_empty()
            );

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
            )
            .unwrap();
            let s1_sum = (&bare.s1[0][0] + &bare.s1[3][0]).norm();
            let (resps, _) = sternheimer::solve_sternheimer_q(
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
                1e-4,
                80,
            )
            .unwrap();
            // A rigid translation (both atoms along x) leaves the overlap, the Hamiltonian and
            // every level unchanged, up to the grid's egg box.
            let h1_sum: f64 = (&resps[0].h1_tot_ao[0] + &resps[3].h1_tot_ao[0]).norm();
            let s1_b0 = dfpt_ctx.coeffs_k[0].adjoint() * &bare.s1[0][0] * &dfpt_ctx.coeffs_k[0];
            let s1_b3 = dfpt_ctx.coeffs_k[0].adjoint() * &bare.s1[3][0] * &dfpt_ctx.coeffs_k[0];
            eprintln!("  S1_sum={s1_sum:.2e}, H1_sum={h1_sum:.2e}");
            assert!(s1_sum < 2e-2, "S1 translation residual {s1_sum}");
            assert!(h1_sum < 5e-2, "H1 translation residual {h1_sum}");
            // Core band 0 (1s) and band 10 (3s), both non-degenerate at Gamma.
            for n in [0, 10] {
                let eps1 = (resps[0].h1_tot_ao[0][(n, n)].re + resps[3].h1_tot_ao[0][(n, n)].re)
                    - dfpt_ctx.evals_k[0][n] * (s1_b0[(n, n)].re + s1_b3[(n, n)].re);
                assert!(
                    eps1.abs() < 1e-8,
                    "level {n} moves under translation: {eps1}"
                );
            }
        }
    }

    #[test]
    fn dfpt_si_gamma_optical_triplet_and_vdos() {
        let ctx = Context::new(None, 2 << 30).unwrap();
        // Gamma-only Si keeps the cubic symmetry and its gap.
        let mut prob = si_problem([1, 1, 1]);
        prob.spec = prob
            .spec
            .replace(r#""integration_level":1"#, r#""integration_level":0"#);

        // DFPT at Gamma
        let dfpt_req = DfptRequest {
            q_mesh: [1, 1, 1],
            q_path: vec![[0.0, 0.0, 0.0]],
            vdos: Some(VdosRequest {
                q_mesh: [4, 4, 4],
                n_points: 201,
                width_cm1: 15.0,
                ..Default::default()
            }),
            tolerance: 1e-4,
            max_iterations: 80,
            impose_asr: true,
            ..Default::default()
        };
        let dfpt = dfpt_phonons::<f64>(&ctx, &prob, &dfpt_req).unwrap();
        assert!(
            dfpt.q_points[0].all_converged,
            "Gamma DFPT did not converge"
        );
        // Gamma-only sampling does not fix the optical frequency of Si, so only what symmetry
        // demands is checked: the acoustic sum rule, three zero modes, and a stable optical
        // triplet.
        let phi = &dfpt.q_points[0].force_constants;
        for row in 0..6 {
            for alpha in 0..3 {
                let sum = phi[(row, alpha)] + phi[(row, 3 + alpha)];
                assert!(sum.norm() < 1e-6, "sum rule ({row}, {alpha}): {sum}");
            }
        }
        let g_freqs = &dfpt.q_points[0].frequencies_cm1;
        assert!(
            g_freqs[0].abs() < 2.0 && g_freqs[2].abs() < 2.0,
            "Gamma acoustic modes: {g_freqs:?}"
        );
        assert!(g_freqs[3] > 100.0, "unstable optical mode: {g_freqs:?}");
        assert!(
            (g_freqs[5] - g_freqs[3]).abs() < 1e-3 * g_freqs[5],
            "Gamma optical triplet split: {g_freqs:?}"
        );

        // VDOS sum rule check
        let vdos = dfpt.vdos.as_ref().unwrap();
        let states = *vdos.integrated_dos.last().unwrap();
        assert!((states - 6.0).abs() < 0.15, "Si VDOS integral = {states}");
    }

    #[test]
    fn dfpt_float32_follows_float64_through_the_on_site_cancellation() {
        // A lithium chain at the zone boundary: the on-site terms are thousands of Ha/Bohr^2 and
        // what remains of them is a few thousandths.
        let mut prob = al_problem([2, 1, 1]);
        let bohr = mandacaru_math::units::BOHR_TO_ANGSTROM;
        prob.numbers = vec![3];
        prob.cell = [
            [3.0 / bohr, 0.0, 0.0],
            [0.0, 5.0 / bohr, 0.0],
            [0.0, 0.0, 5.0 / bohr],
        ];
        prob.spec = prob
            .spec
            .replace(r#""integration_level":1"#, r#""integration_level":0"#);
        let req = DfptRequest {
            q_mesh: [2, 1, 1],
            tolerance: 1e-6,
            max_iterations: 80,
            impose_asr: true,
            ..Default::default()
        };
        let ctx = Context::new(None, 2 << 30).unwrap();
        let wide = dfpt_phonons::<f64>(&ctx, &prob, &req).unwrap();
        let narrow = dfpt_phonons::<f32>(&ctx, &prob, &req).unwrap();
        let pairs = wide.q_points[1]
            .frequencies_cm1
            .iter()
            .zip(&narrow.q_points[1].frequencies_cm1);
        for (&w, &n) in pairs {
            assert!(
                (w - f64::from(n)).abs() < 3.0,
                "float64 {w} cm^-1, float32 {n}"
            );
        }
    }

    #[test]
    fn dfpt_metallic_chain_epc_eliashberg_and_bcs() {
        let ctx = Context::new(None, 2 << 30).unwrap();
        // A one-atom lithium chain: one valence electron leaves the 2s band half filled.
        let mut prob = al_problem([4, 1, 1]);
        let bohr = mandacaru_math::units::BOHR_TO_ANGSTROM;
        prob.numbers = vec![3];
        prob.cell = [
            [3.0 / bohr, 0.0, 0.0],
            [0.0, 5.0 / bohr, 0.0],
            [0.0, 0.0, 5.0 / bohr],
        ];
        prob.spec = prob
            .spec
            .replace(r#""integration_level":1"#, r#""integration_level":0"#);
        let req = DfptSuperconductivityRequest {
            dfpt: DfptRequest {
                q_mesh: [2, 1, 1],
                q_path: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
                vdos: Some(VdosRequest {
                    q_mesh: [8, 1, 1],
                    n_points: 201,
                    width_cm1: 12.0,
                    ..Default::default()
                }),
                tolerance: 1e-6,
                max_iterations: 80,
                impose_asr: true,
                ..Default::default()
            },
            elec_smearing_ev: 0.5,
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
            fermi_velocity_ang_fs: Some(12.9),
            fermi_bandwidth_ev: Some(4.7),
        };
        let res = dfpt_epc_superconductivity::<f64>(&ctx, &prob, &req).unwrap();
        assert!(res.phonons.q_points.iter().all(|q| q.all_converged));
        // The longitudinal mode at the zone boundary is real; the free chain's transverse ones are not.
        let top = res.phonons.dispersion_cm1[1]
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        assert!(top > 50.0 && top < 500.0, "longitudinal mode {top}");
        assert!(res.spectrum.dos_ef_per_spin_ev > 0.05);
        assert!(res.spectrum.a2f.iter().all(|&v| v >= 0.0));
        assert!(res.spectrum.a2f.iter().any(|&v| v > 0.0));
        assert!(res.spectrum.lambda > 0.05 && res.spectrum.lambda < 10.0);
        let (ren, bare) = (res.bcs.tc_bcs_renormalized_k, res.bcs.tc_bcs_bare_k);
        assert!(ren > 0.0 && ren < bare && bare.is_finite(), "{ren} {bare}");
        let tc = res.eliashberg.tc_eliashberg_k;
        assert!(tc > 0.0 && tc.is_finite(), "Tc {tc}");

        // float32 Eliashberg and BCS of the same alpha^2 F follow float64.
        let narrow = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let single = crate::superconductivity::spectrum_from_a2f::<f32>(
            narrow(&res.spectrum.frequencies_mev),
            narrow(&res.spectrum.a2f),
            res.spectrum.dos_ef_per_spin_ev as f32,
        )
        .unwrap();
        let eliashberg = solve_isotropic_eliashberg(&single, &req.eliashberg).unwrap();
        let bcs = approximate_bcs_parameters(
            single.dos_ef_per_spin_ev,
            single.lambda,
            req.eliashberg.mu_star as f32,
            res.bcs.debye_temperature_k as f32,
            None,
            Some(12.9f32),
            Some(4.7f32),
        )
        .unwrap();
        let near = |x: f64, y: f32| (x - f64::from(y)).abs() <= 3e-3 * x.abs();
        assert!(
            near(res.spectrum.lambda, single.lambda),
            "{}",
            single.lambda
        );
        assert!(
            near(tc, eliashberg.tc_eliashberg_k),
            "{}",
            eliashberg.tc_eliashberg_k
        );
        assert!(
            near(ren, bcs.tc_bcs_renormalized_k),
            "{}",
            bcs.tc_bcs_renormalized_k
        );
        assert!(near(bare, bcs.tc_bcs_bare_k), "{}", bcs.tc_bcs_bare_k);
        assert!(near(
            res.bcs.coherence_length_nm.unwrap(),
            bcs.coherence_length_nm.unwrap()
        ));
    }
}
