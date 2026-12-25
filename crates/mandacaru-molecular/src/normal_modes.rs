//! Vibrational Density of States (VDOS), harmonic lattice thermodynamics, and normal-mode
//! visualization (animation trajectories and fixed-geometry velocity/displacement arrow export)
//! for both molecules and periodic crystals.
//!
//! All supercell tiling, harmonic phase propagation, mass-unweighting, normalization, VDOS
//! integration (Gaussian, Lorentzian, or Blöchl linear tetrahedron method), and harmonic
//! thermodynamics live here in Rust so the Python/ASE layer only handles thin file I/O.

use crate::invalid;
use crate::spectroscopy::{
    atomic_mass_amu, Broadening, HARTREE_TO_CM1, HARTREE_TO_THZ,
};
use mandacaru_math::units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use mandacaru_math::Result;
use mandacaru_periodic::tetrahedron::TetrahedronMesh;
use num_complex::Complex;
use std::f64::consts::PI;

/// Boltzmann constant in Hartree / K.
pub const KB_HA_PER_K: f64 = 3.166_811_563_455_6e-6;
/// Boltzmann constant in eV / K.
pub const KB_EV_PER_K: f64 = 8.617_333_262_145e-5;
/// Boltzmann constant in cm^-1 / K (`k_B / (h c)`).
pub const KB_CM1_PER_K: f64 = 0.695_034_800_486;
/// cm^-1 to meV (`100 h c / e * 1000`).
pub const CM1_TO_MEV: f64 = HARTREE_TO_EV * 1000.0 / HARTREE_TO_CM1;
/// cm^-1 to THz.
pub const CM1_TO_THZ: f64 = HARTREE_TO_THZ / HARTREE_TO_CM1;
/// cm^-1 to angular frequency in rad / fs (`2 * pi * c [cm/s] * 1e-15`).
pub const CM1_TO_RAD_PER_FS: f64 = 2.0 * PI * 2.997_924_58e-5;
/// ASE velocity unit conversion: `1 Angstrom / fs` in ASE internal velocity units (`sqrt(eV / amu)`).
/// In ASE: `1 fs = 0.09822694788464063 ASE time units`, so `1 Ang/fs = 10.18050571... Ang / ASE_t`.
pub const ANG_PER_FS_TO_ASE_VEL: f64 = 10.180_505_712_779_455;

/// Broadening / integration method for Vibrational Density of States (VDOS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VdosMethod {
    Gaussian,
    Lorentzian,
    Tetrahedron,
}

impl VdosMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Lorentzian => "lorentzian",
            Self::Tetrahedron => "tetrahedron",
        }
    }
}

/// Request parameters for VDOS and harmonic thermodynamic properties on a uniform q-mesh.
#[derive(Clone, Debug)]
pub struct VdosRequest {
    /// Uniform Gamma-centered q-mesh `[n0, n1, n2]`.
    pub q_mesh: [usize; 3],
    /// Minimum frequency on output axis (cm^-1).
    pub f_min_cm1: f64,
    /// Maximum frequency on output axis (cm^-1; if <= f_min, auto-extended past max mode).
    pub f_max_cm1: f64,
    /// Number of frequency points on the VDOS grid.
    pub n_points: usize,
    /// Broadening width (cm^-1; sigma for Gaussian, gamma HWHM for Lorentzian; ignored for Tetrahedron).
    pub width_cm1: f64,
    /// Integration method (`Gaussian`, `Lorentzian`, or `Tetrahedron`).
    pub method: VdosMethod,
    /// Temperatures (K) at which to evaluate harmonic vibrational thermodynamics.
    pub temperatures_k: Vec<f64>,
}

impl Default for VdosRequest {
    fn default() -> Self {
        Self {
            q_mesh: [8, 8, 8],
            f_min_cm1: 0.0,
            f_max_cm1: 0.0,
            n_points: 500,
            width_cm1: 10.0,
            method: VdosMethod::Gaussian,
            temperatures_k: vec![100.0, 300.0],
        }
    }
}

/// Harmonic vibrational thermodynamics at one temperature.
#[derive(Clone, Debug)]
pub struct VibrationalThermodynamics {
    pub temperature_k: f64,
    /// Zero-point vibrational energy per primitive cell (eV).
    pub zero_point_energy_ev: f64,
    /// Vibrational Helmholtz free energy F_vib(T) per primitive cell (eV).
    pub free_energy_ev: f64,
    /// Vibrational internal energy U_vib(T) per primitive cell (eV).
    pub internal_energy_ev: f64,
    /// Vibrational entropy S_vib(T) per primitive cell (eV / K).
    pub entropy_ev_per_k: f64,
    /// Constant-volume heat capacity C_v(T) per primitive cell (eV / K).
    pub heat_capacity_ev_per_k: f64,
}

/// Vibrational Density of States (VDOS), atom-projected VDOS, Debye temperatures, and
/// harmonic vibrational thermodynamics.
#[derive(Clone, Debug)]
pub struct VdosResult {
    pub method: VdosMethod,
    pub q_mesh: [usize; 3],
    pub frequencies_cm1: Vec<f64>,
    pub frequencies_thz: Vec<f64>,
    pub frequencies_mev: Vec<f64>,
    /// Total VDOS `F(omega)` in states / cm^-1 / primitive cell (`integral F(w) dw = 3 N_atoms`).
    pub total_dos: Vec<f64>,
    /// Cumulative integrated VDOS `N(omega) = integral_0^omega F(w') dw'`.
    pub integrated_dos: Vec<f64>,
    /// Atom-projected VDOS `projected_dos[atom][freq_idx]` (`sum_atom projected_dos = total_dos`).
    pub projected_dos: Vec<Vec<f64>>,
    /// Second-moment Debye temperature `Theta_D^(2) = (hbar / k_B) * sqrt(5/3 * <omega^2>)` (K).
    pub debye_temperature_k: f64,
    /// Maximum phonon frequency on the q-mesh (cm^-1).
    pub max_frequency_cm1: f64,
    /// RMS phonon frequency `sqrt(<omega^2>)` (cm^-1).
    pub omega2_cm1: f64,
    /// Logarithmic average frequency `exp(<ln omega>)` over positive modes (cm^-1).
    pub omega_log_cm1: f64,
    /// Number of imaginary modes (`omega < -1 cm^-1`) encountered across the q-mesh.
    pub imaginary_modes: usize,
    /// Harmonic thermodynamics at each requested temperature.
    pub thermodynamics: Vec<VibrationalThermodynamics>,
}

/// Compute VDOS, atom-projected VDOS, Debye temperature moments, and harmonic thermodynamics
/// from phonon frequencies (`q_freqs_cm1[iq][nu]`) and complex eigenvectors
/// (`q_evecs[iq]` column-major `(3*n_atoms) x (3*n_atoms)` or row/col indexed `e[nu][3*a + alpha]`).
///
/// `q_evecs_atom_weights[iq][nu][atom]` is the precomputed atomic weight
/// $\sum_{\alpha=0}^{2} |e_{\mathbf{q}\nu, \kappa\alpha}|^2$ (summing to 1 over `atom`).
pub fn compute_vdos(
    cell_bohr: [[f64; 3]; 3],
    n_atoms: usize,
    q_freqs_cm1: &[Vec<f64>],
    q_atom_weights: &[Vec<Vec<f64>>],
    request: &VdosRequest,
) -> Result<VdosResult> {
    let n_q = q_freqs_cm1.len();
    let n_modes = 3 * n_atoms;
    if n_q == 0 || n_atoms == 0 {
        return Err(invalid("VDOS requires at least one atom and one q-point"));
    }
    if q_atom_weights.len() != n_q {
        return Err(invalid("VDOS atom weights length does not match q-point count"));
    }
    if request.n_points < 2 {
        return Err(invalid("VDOS requires n_points >= 2"));
    }
    let mut f_min_data = f64::INFINITY;
    let mut f_max_data = f64::NEG_INFINITY;
    let mut imaginary_modes = 0usize;
    let mut sum_w2 = 0.0;
    let mut sum_ln_w = 0.0;
    let mut n_pos = 0usize;
    for freqs in q_freqs_cm1 {
        if freqs.len() != n_modes {
            return Err(invalid("phonon mode count mismatch in VDOS"));
        }
        for &w in freqs {
            f_min_data = f_min_data.min(w);
            f_max_data = f_max_data.max(w);
            if w < -1.0 {
                imaginary_modes += 1;
            }
            if w > 1.0 {
                sum_w2 += w * w;
                sum_ln_w += w.ln();
                n_pos += 1;
            }
        }
    }
    let f_min = if request.f_min_cm1.is_finite() {
        request.f_min_cm1
    } else {
        f_min_data.min(0.0)
    };
    let pad = (4.0 * request.width_cm1.max(5.0)).max(0.08 * f_max_data.abs());
    let f_max = if request.f_max_cm1 > f_min {
        request.f_max_cm1
    } else {
        (f_max_data + pad).max(f_min + 100.0)
    };
    let n_pts = request.n_points;
    let df = (f_max - f_min) / (n_pts - 1) as f64;
    let frequencies_cm1: Vec<f64> = (0..n_pts).map(|i| f_min + i as f64 * df).collect();
    let frequencies_thz: Vec<f64> = frequencies_cm1.iter().map(|&w| w * CM1_TO_THZ).collect();
    let frequencies_mev: Vec<f64> = frequencies_cm1.iter().map(|&w| w * CM1_TO_MEV).collect();

    let mut total_dos = vec![0.0f64; n_pts];
    let mut integrated_dos = vec![0.0f64; n_pts];
    let mut projected_dos = vec![vec![0.0f64; n_pts]; n_atoms];

    match request.method {
        VdosMethod::Tetrahedron => {
            let expected = request.q_mesh[0] * request.q_mesh[1] * request.q_mesh[2];
            if expected != n_q {
                return Err(invalid(format!(
                    "tetrahedron VDOS requires q_freqs count ({n_q}) == q_mesh product ({expected})"
                )));
            }
            let cell_rows = [
                cell_bohr[0][0], cell_bohr[0][1], cell_bohr[0][2],
                cell_bohr[1][0], cell_bohr[1][1], cell_bohr[1][2],
                cell_bohr[2][0], cell_bohr[2][1], cell_bohr[2][2],
            ];
            let mesh = TetrahedronMesh::from_cell_rows(request.q_mesh, &cell_rows)?;
            let mut flat_eigs = Vec::with_capacity(n_q * n_modes);
            for freqs in q_freqs_cm1 {
                flat_eigs.extend_from_slice(freqs);
            }
            let (dos, idos) = mesh.dos(&flat_eigs, n_modes, &frequencies_cm1)?;
            total_dos = dos;
            integrated_dos = idos;
            let mut flat_proj = Vec::with_capacity(n_q * n_modes * n_atoms);
            for iq in 0..n_q {
                for nu in 0..n_modes {
                    for a in 0..n_atoms {
                        flat_proj.push(q_atom_weights[iq][nu][a]);
                    }
                }
            }
            let pdos_flat =
                mesh.projected_dos(&flat_eigs, n_modes, &flat_proj, n_atoms, &frequencies_cm1)?;
            // `projected_dos` returns `(n_atoms, n_pts)` or `(n_pts, n_atoms)` — check layout:
            // mandacaru-periodic returns `[orbitals * n_axis]` with orbital slowest (`a * n_pts + i`).
            if pdos_flat.len() == n_atoms * n_pts {
                for a in 0..n_atoms {
                    projected_dos[a].copy_from_slice(&pdos_flat[a * n_pts..(a + 1) * n_pts]);
                }
            }
        }
        VdosMethod::Gaussian | VdosMethod::Lorentzian => {
            if !(request.width_cm1.is_finite() && request.width_cm1 > 0.0) {
                return Err(invalid("VDOS broadening width must be positive"));
            }
            let inv_nq = 1.0 / n_q as f64;
            let shape = match request.method {
                VdosMethod::Gaussian => Broadening::Gaussian,
                VdosMethod::Lorentzian => Broadening::Lorentzian,
                VdosMethod::Tetrahedron => unreachable!(),
            };
            let w = request.width_cm1;
            let gauss_pref = 1.0 / (w * (2.0 * PI).sqrt());
            let inv_2w2 = 1.0 / (2.0 * w * w);
            let lor_pref = w / PI;
            let w2 = w * w;
            for iq in 0..n_q {
                for nu in 0..n_modes {
                    let center = q_freqs_cm1[iq][nu];
                    let weights = &q_atom_weights[iq][nu];
                    for (i, &x) in frequencies_cm1.iter().enumerate() {
                        let d = x - center;
                        let k = match shape {
                            Broadening::Gaussian => gauss_pref * (-d * d * inv_2w2).exp(),
                            Broadening::Lorentzian => lor_pref / (d * d + w2),
                        } * inv_nq;
                        total_dos[i] += k;
                        for a in 0..n_atoms {
                            projected_dos[a][i] += k * weights[a];
                        }
                    }
                }
            }
            // Trapezoidal cumulative integral
            let mut acc = 0.0;
            for i in 1..n_pts {
                acc += 0.5 * (total_dos[i - 1] + total_dos[i]) * df;
                integrated_dos[i] = acc;
            }
        }
    }

    let omega2_cm1 = if n_pos > 0 {
        (sum_w2 / n_pos as f64).sqrt()
    } else {
        0.0
    };
    let omega_log_cm1 = if n_pos > 0 {
        (sum_ln_w / n_pos as f64).exp()
    } else {
        0.0
    };
    // Debye second-moment temperature: Theta_D^(2) = (hbar / k_B) * sqrt(5/3 * <omega^2>)
    let debye_temperature_k = ((5.0 / 3.0_f64).sqrt() * omega2_cm1) / KB_CM1_PER_K;

    // Harmonic vibrational thermodynamics on the q-mesh
    let cm1_to_ev = CM1_TO_MEV * 1e-3;
    let inv_nq = 1.0 / n_q as f64;
    let mut zpe_ev = 0.0;
    for freqs in q_freqs_cm1 {
        for &w in freqs {
            if w > 1e-3 {
                zpe_ev += 0.5 * w * cm1_to_ev * inv_nq;
            }
        }
    }
    let mut thermodynamics = Vec::with_capacity(request.temperatures_k.len());
    for &temp in &request.temperatures_k {
        if !(temp.is_finite() && temp >= 0.0) {
            return Err(invalid("VDOS thermodynamics temperature must be non-negative"));
        }
        if temp < 1e-9 {
            thermodynamics.push(VibrationalThermodynamics {
                temperature_k: temp,
                zero_point_energy_ev: zpe_ev,
                free_energy_ev: zpe_ev,
                internal_energy_ev: zpe_ev,
                entropy_ev_per_k: 0.0,
                heat_capacity_ev_per_k: 0.0,
            });
            continue;
        }
        let kbt = KB_EV_PER_K * temp;
        let mut f_vib = zpe_ev;
        let mut u_vib = zpe_ev;
        let mut s_vib = 0.0;
        let mut cv = 0.0;
        for freqs in q_freqs_cm1 {
            for &w in freqs {
                if w <= 1e-3 {
                    continue;
                }
                let hw = w * cm1_to_ev;
                let x = hw / kbt;
                if x > 700.0 {
                    continue;
                }
                let ex = (-x).exp();
                let denom = 1.0 - ex;
                let nb = ex / denom;
                f_vib += kbt * denom.ln() * inv_nq;
                u_vib += hw * nb * inv_nq;
                s_vib += KB_EV_PER_K * (x * nb - denom.ln()) * inv_nq;
                let emx = ex;
                cv += KB_EV_PER_K * (x * x * emx / (denom * denom)) * inv_nq;
            }
        }
        thermodynamics.push(VibrationalThermodynamics {
            temperature_k: temp,
            zero_point_energy_ev: zpe_ev,
            free_energy_ev: f_vib,
            internal_energy_ev: u_vib,
            entropy_ev_per_k: s_vib,
            heat_capacity_ev_per_k: cv,
        });
    }

    Ok(VdosResult {
        method: request.method,
        q_mesh: request.q_mesh,
        frequencies_cm1,
        frequencies_thz,
        frequencies_mev,
        total_dos,
        integrated_dos,
        projected_dos,
        debye_temperature_k,
        max_frequency_cm1: f_max_data.max(0.0),
        omega2_cm1,
        omega_log_cm1,
        imaginary_modes,
        thermodynamics,
    })
}

/// Velocity/vector unit convention for fixed-geometry normal-mode export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorScale {
    /// Store displacement vectors directly in Angstrom (max atomic arrow length = `amplitude_angstrom`).
    DisplacementAngstrom,
    /// Store physical harmonic peak velocity `omega * u` in Angstrom / fs.
    VelocityAngPerFs,
    /// Store physical harmonic peak velocity `omega * u` in ASE internal velocity units (`sqrt(eV/amu)`).
    VelocityAse,
}

/// Complete oscillating animation trajectory for one vibrational/phonon normal mode.
#[derive(Clone, Debug)]
pub struct NormalModeTrajectory {
    pub periodic: bool,
    pub supercell: [usize; 3],
    pub q_frac: [f64; 3],
    pub mode_index: usize,
    pub frequency_cm1: f64,
    pub period_fs: f64,
    pub amplitude_angstrom: f64,
    /// Supercell lattice vectors in Angstrom (zero for non-periodic molecules).
    pub cell_angstrom: [[f64; 3]; 3],
    /// Atomic numbers for all atoms in the (possibly tiled) cell.
    pub numbers: Vec<u8>,
    /// Oscillation phase angles (rad) of each frame.
    pub phases_rad: Vec<f64>,
    /// Atomic positions `frames_positions_ang[frame][atom][axis]` in Angstrom.
    pub frames_positions_ang: Vec<Vec<[f64; 3]>>,
    /// Instantaneous velocities `frames_velocities_ang_fs[frame][atom][axis]` in Angstrom / fs.
    pub frames_velocities_ang_fs: Vec<Vec<[f64; 3]>>,
    /// Instantaneous velocities in ASE units (`sqrt(eV/amu)`).
    pub frames_velocities_ase: Vec<Vec<[f64; 3]>>,
}

/// Fixed equilibrium geometry with normal-mode displacement/velocity vectors for static visualization.
#[derive(Clone, Debug)]
pub struct NormalModeStaticVectors {
    pub periodic: bool,
    pub supercell: [usize; 3],
    pub q_frac: [f64; 3],
    pub mode_index: usize,
    pub frequency_cm1: f64,
    pub amplitude_angstrom: f64,
    pub phase_rad: f64,
    pub scale: VectorScale,
    pub cell_angstrom: [[f64; 3]; 3],
    pub numbers: Vec<u8>,
    /// Equilibrium positions in Angstrom.
    pub positions_ang: Vec<[f64; 3]>,
    /// Displacement/velocity arrow vectors attached to each atom (units governed by `scale`).
    pub vectors: Vec<[f64; 3]>,
    /// Complex Cartesian mode amplitudes (Angstrom) before taking real part at `phase_rad`.
    pub complex_displacements_ang: Vec<[Complex<f64>; 3]>,
}

/// Internal helper: expand primitive cell into supercell and build mass-unweighted complex
/// Cartesian displacement amplitudes normalized so `max_atom ||u_atom|| == amplitude_angstrom`.
#[allow(clippy::too_many_arguments)]
fn expand_mode_supercell(
    periodic: bool,
    cell_bohr: [[f64; 3]; 3],
    numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    masses_amu: Option<&[f64]>,
    q_frac: [f64; 3],
    eigenvector: &[Complex<f64>],
    amplitude_angstrom: f64,
    supercell: [usize; 3],
) -> Result<(
    [[f64; 3]; 3],
    Vec<u8>,
    Vec<[f64; 3]>,
    Vec<[Complex<f64>; 3]>,
)> {
    let n_prim = numbers.len();
    if n_prim == 0 || positions_bohr.len() != n_prim || eigenvector.len() != 3 * n_prim {
        return Err(invalid("normal-mode visualization input dimensions mismatch"));
    }
    if !(amplitude_angstrom.is_finite() && amplitude_angstrom > 0.0) {
        return Err(invalid("normal-mode amplitude_angstrom must be positive and finite"));
    }
    let sc = if periodic {
        if supercell.contains(&0) {
            return Err(invalid("supercell repeat dimensions must all be >= 1"));
        }
        supercell
    } else {
        [1, 1, 1]
    };
    let masses: Vec<f64> = match masses_amu {
        Some(m) => {
            if m.len() != n_prim || m.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(invalid("invalid custom atomic masses for normal-mode visualization"));
            }
            m.to_vec()
        }
        None => numbers
            .iter()
            .map(|&z| atomic_mass_amu(z))
            .collect::<Result<Vec<_>>>()?,
    };

    // Unweighted primitive Cartesian mode vectors u_prim[k][a] = e[3*k + a] / sqrt(M_k)
    let mut u_prim = vec![[Complex::new(0.0, 0.0); 3]; n_prim];
    let mut max_norm = 0.0_f64;
    for k in 0..n_prim {
        let inv_sm = 1.0 / masses[k].sqrt();
        let mut n2 = 0.0;
        for a in 0..3 {
            let v = eigenvector[3 * k + a] * inv_sm;
            u_prim[k][a] = v;
            n2 += v.norm_sqr();
        }
        max_norm = max_norm.max(n2.sqrt());
    }
    if max_norm <= 1e-15 {
        return Err(invalid("normal-mode eigenvector has zero norm"));
    }
    let norm_scale = amplitude_angstrom / max_norm;

    let cell_ang = [
        [
            cell_bohr[0][0] * BOHR_TO_ANGSTROM * sc[0] as f64,
            cell_bohr[0][1] * BOHR_TO_ANGSTROM * sc[0] as f64,
            cell_bohr[0][2] * BOHR_TO_ANGSTROM * sc[0] as f64,
        ],
        [
            cell_bohr[1][0] * BOHR_TO_ANGSTROM * sc[1] as f64,
            cell_bohr[1][1] * BOHR_TO_ANGSTROM * sc[1] as f64,
            cell_bohr[1][2] * BOHR_TO_ANGSTROM * sc[1] as f64,
        ],
        [
            cell_bohr[2][0] * BOHR_TO_ANGSTROM * sc[2] as f64,
            cell_bohr[2][1] * BOHR_TO_ANGSTROM * sc[2] as f64,
            cell_bohr[2][2] * BOHR_TO_ANGSTROM * sc[2] as f64,
        ],
    ];

    let n_cells = sc[0] * sc[1] * sc[2];
    let mut sc_numbers = Vec::with_capacity(n_cells * n_prim);
    let mut sc_positions = Vec::with_capacity(n_cells * n_prim);
    let mut sc_disp = Vec::with_capacity(n_cells * n_prim);

    for i0 in 0..sc[0] {
        for i1 in 0..sc[1] {
            for i2 in 0..sc[2] {
                let shift_ang: [f64; 3] = std::array::from_fn(|a| {
                    (i0 as f64 * cell_bohr[0][a]
                        + i1 as f64 * cell_bohr[1][a]
                        + i2 as f64 * cell_bohr[2][a])
                        * BOHR_TO_ANGSTROM
                });
                let angle = 2.0
                    * PI
                    * (q_frac[0] * i0 as f64 + q_frac[1] * i1 as f64 + q_frac[2] * i2 as f64);
                let phase = Complex::new(angle.cos(), angle.sin()) * norm_scale;
                for k in 0..n_prim {
                    sc_numbers.push(numbers[k]);
                    sc_positions.push(std::array::from_fn(|a| {
                        positions_bohr[k][a] * BOHR_TO_ANGSTROM + shift_ang[a]
                    }));
                    sc_disp.push(std::array::from_fn(|a| u_prim[k][a] * phase));
                }
            }
        }
    }

    Ok((cell_ang, sc_numbers, sc_positions, sc_disp))
}

/// Generate a multi-frame harmonic oscillation trajectory for animating a chosen normal mode.
#[allow(clippy::too_many_arguments)]
pub fn build_normal_mode_trajectory(
    periodic: bool,
    cell_bohr: [[f64; 3]; 3],
    numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    masses_amu: Option<&[f64]>,
    q_frac: [f64; 3],
    mode_index: usize,
    frequency_cm1: f64,
    eigenvector: &[Complex<f64>],
    amplitude_angstrom: f64,
    n_frames: usize,
    supercell: [usize; 3],
    initial_phase_rad: f64,
) -> Result<NormalModeTrajectory> {
    if n_frames == 0 {
        return Err(invalid("n_frames must be >= 1 for normal-mode trajectory"));
    }
    let (cell_ang, sc_numbers, sc_pos, sc_disp) = expand_mode_supercell(
        periodic,
        cell_bohr,
        numbers,
        positions_bohr,
        masses_amu,
        q_frac,
        eigenvector,
        amplitude_angstrom,
        supercell,
    )?;
    let omega_rad_fs = frequency_cm1.abs() * CM1_TO_RAD_PER_FS;
    let period_fs = if omega_rad_fs > 1e-12 {
        2.0 * PI / omega_rad_fs
    } else {
        0.0
    };
    let n_atoms_sc = sc_numbers.len();
    let mut phases_rad = Vec::with_capacity(n_frames);
    let mut frames_positions_ang = Vec::with_capacity(n_frames);
    let mut frames_velocities_ang_fs = Vec::with_capacity(n_frames);
    let mut frames_velocities_ase = Vec::with_capacity(n_frames);

    for t in 0..n_frames {
        let phi = initial_phase_rad + 2.0 * PI * (t as f64) / (n_frames as f64);
        phases_rad.push(phi);
        let rot = Complex::new(phi.cos(), -phi.sin()); // e^{-i phi}
        let mut pos = Vec::with_capacity(n_atoms_sc);
        let mut vel_fs = Vec::with_capacity(n_atoms_sc);
        let mut vel_ase = Vec::with_capacity(n_atoms_sc);
        for i in 0..n_atoms_sc {
            let mut p = [0.0; 3];
            let mut vf = [0.0; 3];
            let mut va = [0.0; 3];
            for a in 0..3 {
                let z = sc_disp[i][a] * rot;
                // R(t) = R_0 + Re[u e^{-i phi}], v(t) = dR/dt = omega * Im[u e^{-i phi}]
                p[a] = sc_pos[i][a] + z.re;
                vf[a] = omega_rad_fs * z.im;
                va[a] = vf[a] * ANG_PER_FS_TO_ASE_VEL;
            }
            pos.push(p);
            vel_fs.push(vf);
            vel_ase.push(va);
        }
        frames_positions_ang.push(pos);
        frames_velocities_ang_fs.push(vel_fs);
        frames_velocities_ase.push(vel_ase);
    }

    Ok(NormalModeTrajectory {
        periodic,
        supercell: if periodic { supercell } else { [1, 1, 1] },
        q_frac,
        mode_index,
        frequency_cm1,
        period_fs,
        amplitude_angstrom,
        cell_angstrom: cell_ang,
        numbers: sc_numbers,
        phases_rad,
        frames_positions_ang,
        frames_velocities_ang_fs,
        frames_velocities_ase,
    })
}

/// Generate a fixed equilibrium geometry with normal-mode displacement/velocity vectors attached
/// for static vector-arrow visualization (e.g. ASE velocities, OVITO, VESTA, XCrySDen `.xsf`).
#[allow(clippy::too_many_arguments)]
pub fn build_normal_mode_static_vectors(
    periodic: bool,
    cell_bohr: [[f64; 3]; 3],
    numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    masses_amu: Option<&[f64]>,
    q_frac: [f64; 3],
    mode_index: usize,
    frequency_cm1: f64,
    eigenvector: &[Complex<f64>],
    amplitude_angstrom: f64,
    supercell: [usize; 3],
    phase_rad: f64,
    scale: VectorScale,
) -> Result<NormalModeStaticVectors> {
    let (cell_ang, sc_numbers, sc_pos, sc_disp) = expand_mode_supercell(
        periodic,
        cell_bohr,
        numbers,
        positions_bohr,
        masses_amu,
        q_frac,
        eigenvector,
        amplitude_angstrom,
        supercell,
    )?;
    let rot = Complex::new(phase_rad.cos(), -phase_rad.sin());
    let omega_rad_fs = frequency_cm1.abs() * CM1_TO_RAD_PER_FS;
    let factor = match scale {
        VectorScale::DisplacementAngstrom => 1.0,
        VectorScale::VelocityAngPerFs => omega_rad_fs,
        VectorScale::VelocityAse => omega_rad_fs * ANG_PER_FS_TO_ASE_VEL,
    };
    let vectors: Vec<[f64; 3]> = sc_disp
        .iter()
        .map(|u| std::array::from_fn(|a| (u[a] * rot).re * factor))
        .collect();

    Ok(NormalModeStaticVectors {
        periodic,
        supercell: if periodic { supercell } else { [1, 1, 1] },
        q_frac,
        mode_index,
        frequency_cm1,
        amplitude_angstrom,
        phase_rad,
        scale,
        cell_angstrom: cell_ang,
        numbers: sc_numbers,
        positions_ang: sc_pos,
        vectors,
        complex_displacements_ang: sc_disp,
    })
}

/// Format a [`NormalModeStaticVectors`] structure as an XCrySDen `.xsf` file with force/vector
/// arrows (supported directly by XCrySDen, VESTA, OVITO, Jmol, and VMD).
pub fn format_normal_mode_xsf(mode: &NormalModeStaticVectors) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Mandacaru normal mode {} | freq = {:.2} cm^-1 | q = ({:.4}, {:.4}, {:.4})\n",
        mode.mode_index, mode.frequency_cm1, mode.q_frac[0], mode.q_frac[1], mode.q_frac[2]
    ));
    if mode.periodic {
        out.push_str("CRYSTAL\nPRIMVEC\n");
        for row in &mode.cell_angstrom {
            out.push_str(&format!("  {:14.8} {:14.8} {:14.8}\n", row[0], row[1], row[2]));
        }
        out.push_str(&format!("PRIMCOORD\n{} 1\n", mode.numbers.len()));
    } else {
        out.push_str("ATOMS\n");
    }
    for i in 0..mode.numbers.len() {
        let p = mode.positions_ang[i];
        let v = mode.vectors[i];
        out.push_str(&format!(
            "{:3} {:14.8} {:14.8} {:14.8} {:14.8} {:14.8} {:14.8}\n",
            mode.numbers[i], p[0], p[1], p[2], v[0], v[1], v[2]
        ));
    }
    out
}

/// Format a [`NormalModeTrajectory`] as an XCrySDen animated `.axsf` file.
pub fn format_normal_mode_axsf(traj: &NormalModeTrajectory) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Mandacaru animated normal mode {} | freq = {:.2} cm^-1 | q = ({:.4}, {:.4}, {:.4})\n",
        traj.mode_index, traj.frequency_cm1, traj.q_frac[0], traj.q_frac[1], traj.q_frac[2]
    ));
    out.push_str(&format!("ANIMSTEPS {}\n", traj.frames_positions_ang.len()));
    if traj.periodic {
        out.push_str("CRYSTAL\nPRIMVEC\n");
        for row in &traj.cell_angstrom {
            out.push_str(&format!("  {:14.8} {:14.8} {:14.8}\n", row[0], row[1], row[2]));
        }
    }
    for (step, (pos, vel)) in traj
        .frames_positions_ang
        .iter()
        .zip(traj.frames_velocities_ang_fs.iter())
        .enumerate()
    {
        if traj.periodic {
            out.push_str(&format!("PRIMCOORD {}\n{} 1\n", step + 1, traj.numbers.len()));
        } else {
            out.push_str(&format!("ATOMS {}\n", step + 1));
        }
        for i in 0..traj.numbers.len() {
            let p = pos[i];
            let v = vel[i];
            out.push_str(&format!(
                "{:3} {:14.8} {:14.8} {:14.8} {:14.8} {:14.8} {:14.8}\n",
                traj.numbers[i], p[0], p[1], p[2], v[0], v[1], v[2]
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vdos_sum_rule_and_debye_temperature() {
        // 2-atom crystal on a 4x4x4 q-mesh with constant Einstein modes at 200 cm^-1
        let n_atoms = 2;
        let n_q = 64;
        let cell = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]];
        let q_freqs = vec![vec![200.0; 6]; n_q];
        let q_weights = vec![vec![vec![0.5, 0.5]; 6]; n_q];
        let req = VdosRequest {
            q_mesh: [4, 4, 4],
            f_min_cm1: 0.0,
            f_max_cm1: 400.0,
            n_points: 801,
            width_cm1: 10.0,
            method: VdosMethod::Gaussian,
            temperatures_k: vec![0.0, 300.0, 1000.0],
        };
        let res = compute_vdos(cell, n_atoms, &q_freqs, &q_weights, &req).unwrap();
        let total_states = *res.integrated_dos.last().unwrap();
        assert!(
            (total_states - 6.0).abs() < 1e-3,
            "VDOS integral should equal 3*N = 6.0, got {total_states}"
        );
        // Projected DOS sums identically to total DOS
        for i in 0..res.total_dos.len() {
            let psum = res.projected_dos[0][i] + res.projected_dos[1][i];
            assert!((psum - res.total_dos[i]).abs() < 1e-12);
        }
        // High-T Dulong-Petit limit: C_v -> 3 N k_B
        let cv_high = res.thermodynamics[2].heat_capacity_ev_per_k;
        let dp = 6.0 * KB_EV_PER_K;
        assert!(
            (cv_high / dp - 1.0).abs() < 0.02,
            "high-T heat capacity should approach Dulong-Petit 6 k_B, ratio = {}",
            cv_high / dp
        );
        // Debye temperature from sqrt(5/3)*200 cm^-1
        let expected_td = ((5.0 / 3.0_f64).sqrt() * 200.0) / KB_CM1_PER_K;
        assert!((res.debye_temperature_k - expected_td).abs() < 1e-6);
    }

    #[test]
    fn normal_mode_trajectory_and_static_vectors_zone_boundary() {
        // Zone-boundary q = (0.5, 0, 0) mode tiled on 2x1x1 supercell: adjacent cells oscillate out of phase
        let cell = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]];
        let numbers = [14u8];
        let pos = [[0.0, 0.0, 0.0]];
        let evec = [
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
        ];
        let traj = build_normal_mode_trajectory(
            true,
            cell,
            &numbers,
            &pos,
            None,
            [0.5, 0.0, 0.0],
            0,
            500.0,
            &evec,
            0.25,
            8,
            [2, 1, 1],
            0.0,
        )
        .unwrap();
        assert_eq!(traj.numbers.len(), 2);
        assert_eq!(traj.frames_positions_ang.len(), 8);
        // At frame 0 (phi = 0), atom 0 shifts +0.25 A and atom 1 (cell R=(1,0,0), e^{i pi} = -1) shifts -0.25 A
        let d0 = traj.frames_positions_ang[0][0][0] - 0.0;
        let d1 = traj.frames_positions_ang[0][1][0] - 5.0 * BOHR_TO_ANGSTROM;
        assert!((d0 - 0.25).abs() < 1e-12);
        assert!((d1 + 0.25).abs() < 1e-12);
        // At frame 2 (phi = pi/2), displacement is 0 and velocity is extremal
        assert!(traj.frames_positions_ang[2][0][0].abs() < 1e-12);
        assert!(traj.frames_velocities_ang_fs[2][0][0].abs() > 0.01);

        let stat = build_normal_mode_static_vectors(
            true,
            cell,
            &numbers,
            &pos,
            None,
            [0.5, 0.0, 0.0],
            0,
            500.0,
            &evec,
            0.25,
            [2, 1, 1],
            0.0,
            VectorScale::DisplacementAngstrom,
        )
        .unwrap();
        assert!((stat.vectors[0][0] - 0.25).abs() < 1e-12);
        assert!((stat.vectors[1][0] + 0.25).abs() < 1e-12);
        let xsf = format_normal_mode_xsf(&stat);
        assert!(xsf.contains("CRYSTAL") && xsf.contains("PRIMCOORD"));
    }
}
