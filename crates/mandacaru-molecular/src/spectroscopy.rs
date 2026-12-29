//! Vibrational normal modes, Non-Analytical Correction (NAC / LO–TO splitting),
//! Infrared (IR) intensities, Placzek Raman activity tensors & depolarization ratios,
//! and Lorentzian / Gaussian spectral broadening.
//!
//! Native units are atomic units (Hartree, Bohr, electron mass $m_e$, elementary charge $e$).
//! Reported spectroscopic units use exact CODATA 2018 conversions ($\text{cm}^{-1}$, THz,
//! $\text{km/mol}$, $(\text{D/\AA})^2/\text{amu}$, $\text{\AA}^4/\text{amu}$).

use crate::invalid;
use mandacaru_math::units::{
    BOHR_TO_ANGSTROM, ELEMENTARY_CHARGE_COULOMB, HARTREE_TO_EV, PLANCK_JOULE_SECOND,
    SPEED_OF_LIGHT_METER_PER_SECOND,
};
use mandacaru_math::Result;
use mandacaru_models::grid_xc::GridReal;
use nalgebra::{DMatrix, SymmetricEigen};
use std::f64::consts::PI;

/// Electron masses per unified atomic mass unit (CODATA 2018).
pub const AMU_TO_ME: f64 = 1_822.888_486_209;
/// Hartree to spectroscopic wavenumber $\text{cm}^{-1}$ ($E_h / (100 h c)$).
pub const HARTREE_TO_CM1: f64 = HARTREE_TO_EV * ELEMENTARY_CHARGE_COULOMB
    / (PLANCK_JOULE_SECOND * SPEED_OF_LIGHT_METER_PER_SECOND * 100.0);
/// Hartree to THz ($E_h / h \times 10^{-12}$).
pub const HARTREE_TO_THZ: f64 =
    HARTREE_TO_EV * ELEMENTARY_CHARGE_COULOMB / PLANCK_JOULE_SECOND * 1e-12;
/// 1 $e \cdot \text{Bohr}$ in Debye.
pub const AU_DIPOLE_TO_DEBYE: f64 = 2.541_746_473_194;
/// Conversion from $e^2 / \text{amu}$ to $(\text{D/\AA})^2 / \text{amu}$.
pub const IR_E2_AMU_TO_DEBYE2_ANG2_AMU: f64 =
    (AU_DIPOLE_TO_DEBYE / BOHR_TO_ANGSTROM) * (AU_DIPOLE_TO_DEBYE / BOHR_TO_ANGSTROM);
/// Conversion from $(\text{D/\AA})^2 / \text{amu}$ to $\text{km/mol}$.
pub const IR_DEBYE2_ANG2_AMU_TO_KM_MOL: f64 = 42.256_1;
/// Conversion from $e^2 / \text{amu}$ to $\text{km/mol}$ (~974.88).
pub const IR_E2_AMU_TO_KM_MOL: f64 = IR_E2_AMU_TO_DEBYE2_ANG2_AMU * IR_DEBYE2_ANG2_AMU_TO_KM_MOL;
/// Conversion from $\text{Bohr}^4 / \text{amu}$ to $\text{\AA}^4 / \text{amu}$.
pub const BOHR4_TO_ANG4: f64 =
    BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;

/// Standard IUPAC atomic weights (amu) for Z = 1..=118.
pub fn atomic_mass_amu(z: u8) -> Result<f64> {
    const MASSES: [f64; 118] = [
        1.00794,
        4.002602,
        6.941,
        9.012182,
        10.811,
        12.0107,
        14.0067,
        15.9994,
        18.9984032,
        20.1797,
        22.98976928,
        24.305,
        26.9815386,
        28.0855,
        30.973762,
        32.065,
        35.453,
        39.948,
        39.0983,
        40.078,
        44.955912,
        47.867,
        50.9415,
        51.9961,
        54.938045,
        55.845,
        58.933195,
        58.6934,
        63.546,
        65.38,
        69.723,
        72.64,
        74.9216,
        78.96,
        79.904,
        83.798,
        85.4678,
        87.62,
        88.90585,
        91.224,
        92.90638,
        95.96,
        98.0,
        101.07,
        102.9055,
        106.42,
        107.8682,
        112.411,
        114.818,
        118.71,
        121.76,
        127.6,
        126.90447,
        131.293,
        132.9054519,
        137.327,
        138.90547,
        140.116,
        140.90765,
        144.242,
        145.0,
        150.36,
        151.964,
        157.25,
        158.92535,
        162.5,
        164.93032,
        167.259,
        168.93421,
        173.054,
        174.9668,
        178.49,
        180.94788,
        183.84,
        186.207,
        190.23,
        192.217,
        195.084,
        196.966569,
        200.59,
        204.3833,
        207.2,
        208.9804,
        209.0,
        210.0,
        222.0,
        223.0,
        226.0,
        227.0,
        232.03806,
        231.03588,
        238.02891,
        237.0,
        244.0,
        243.0,
        247.0,
        247.0,
        251.0,
        252.0,
        257.0,
        258.0,
        259.0,
        262.0,
        267.0,
        268.0,
        269.0,
        270.0,
        269.0,
        278.0,
        281.0,
        281.0,
        285.0,
        286.0,
        289.0,
        288.0,
        293.0,
        294.0,
        294.0,
    ];
    if z == 0 || usize::from(z) > MASSES.len() {
        return Err(invalid(format!("unsupported atomic number Z={z}")));
    }
    Ok(MASSES[usize::from(z) - 1])
}

/// Spectral line-shape broadening profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broadening {
    /// Normalized Lorentzian with HWHM $\gamma$: $\frac{\gamma/\pi}{(\omega - \omega_0)^2 + \gamma^2}$.
    Lorentzian,
    /// Normalized Gaussian with standard deviation $\sigma$: $\frac{1}{\sigma\sqrt{2\pi}} e^{-(\omega-\omega_0)^2/(2\sigma^2)}$.
    Gaussian,
}

impl Broadening {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lorentzian => "lorentzian",
            Self::Gaussian => "gaussian",
        }
    }
}

/// Parameters for the Non-Analytical Correction (NAC) to the $\Gamma$-point dynamical matrix
/// as $\mathbf{q} \to \mathbf{0}$ along unit direction `q_direction`.
#[derive(Clone, Debug)]
pub struct NacParams {
    /// Direction of $\mathbf{q} \to \mathbf{0}$ in Cartesian coordinates (will be normalized).
    pub q_direction: [f64; 3],
    /// Unit cell volume $\Omega$ in $\text{Bohr}^3$.
    pub volume_bohr3: f64,
    /// Born effective charge tensors `born_charges[atom][field_axis][disp_axis]` (units of $e$).
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// High-frequency electronic dielectric tensor $\epsilon^\infty_{\alpha\beta}$ (dimensionless).
    pub dielectric_inf: [[f64; 3]; 3],
}

/// Diagonalized normal modes / $\Gamma$-point phonons.
#[derive(Clone, Debug)]
pub struct VibrationalModes {
    /// Signed mode frequencies in Hartree (negative denotes imaginary mode $\omega = -\sqrt{|\lambda|}$).
    pub frequencies_ha: Vec<f64>,
    /// Signed mode frequencies in $\text{cm}^{-1}$.
    pub frequencies_cm1: Vec<f64>,
    /// Signed mode frequencies in THz.
    pub frequencies_thz: Vec<f64>,
    /// Mass-weighted orthonormal eigenvectors `eigenvectors[mode][3*atom + axis]`.
    pub eigenvectors: Vec<Vec<f64>>,
    /// Atomic masses used (amu).
    pub masses_amu: Vec<f64>,
    /// Whether Non-Analytical Correction (LO–TO splitting) was applied.
    pub nac_applied: bool,
    /// Normalized $\hat{\mathbf{q}}$ direction if NAC was applied.
    pub q_direction: Option<[f64; 3]>,
}

/// Mode-resolved Infrared (IR) spectrum result.
#[derive(Clone, Debug)]
pub struct IrMode {
    pub mode: usize,
    pub frequency_cm1: f64,
    pub frequency_thz: f64,
    /// Mode effective dipole vector $\tilde{Z}_{\nu,\alpha} = \sum_{\kappa\beta} Z^*_{\kappa,\alpha\beta} e_{\nu,\kappa\beta} / \sqrt{M_\kappa(\text{amu})}$ ($e/\sqrt{\text{amu}}$).
    pub mode_dipole: [f64; 3],
    /// IR intensity in $e^2/\text{amu}$.
    pub intensity_e2_amu: f64,
    /// IR intensity in $(\text{D/\AA})^2/\text{amu}$.
    pub intensity_debye2_ang2_amu: f64,
    /// IR intensity in $\text{km/mol}$.
    pub intensity_km_mol: f64,
}

/// Mode-resolved Raman spectroscopy result (Placzek approximation).
#[derive(Clone, Debug)]
pub struct RamanMode {
    pub mode: usize,
    pub frequency_cm1: f64,
    pub frequency_thz: f64,
    /// Mode Raman tensor $R^\nu_{\alpha\beta} = \partial \alpha_{\alpha\beta} / \partial Q_\nu$ in $\text{Bohr}^2 / \sqrt{\text{amu}}$.
    pub tensor_au: [[f64; 3]; 3],
    /// Mean polarizability derivative $\bar{\alpha}'_\nu = \frac{1}{3}\operatorname{Tr}(R^\nu)$ ($\text{Bohr}^2 / \sqrt{\text{amu}}$).
    pub alpha_iso_au: f64,
    /// Anisotropy squared $(\gamma'_\nu)^2$ ($\text{Bohr}^4 / \text{amu}$).
    pub gamma_sq_au: f64,
    /// Powder-averaged Raman activity $S_\nu = 45(\bar{\alpha}')^2 + 7(\gamma')^2$ in $\text{Bohr}^4/\text{amu}$.
    pub activity_au: f64,
    /// Powder-averaged Raman activity in $\text{\AA}^4/\text{amu}$.
    pub activity_ang4_amu: f64,
    /// Parallel-polarized intensity $I_\parallel = 45(\bar{\alpha}')^2 + 4(\gamma')^2$ ($\text{\AA}^4/\text{amu}$).
    pub intensity_parallel_ang4_amu: f64,
    /// Perpendicular-polarized intensity $I_\perp = 3(\gamma')^2$ ($\text{\AA}^4/\text{amu}$).
    pub intensity_perpendicular_ang4_amu: f64,
    /// Depolarization ratio for linearly polarized incident light $\rho_p = I_\perp / I_\parallel \in [0, 3/4]$.
    pub depolarization_polarized: f64,
    /// Depolarization ratio for natural (unpolarized) incident light $\rho_n = 6\gamma'^2 / (45\bar{\alpha}'^2 + 7\gamma'^2) \in [0, 6/7]$.
    pub depolarization_natural: f64,
}

/// Symmetrize a $3N \times 3N$ Cartesian force-constant matrix $K$ and project out translational
/// acoustic drift so $\sum_{\kappa'} K_{\kappa\alpha,\kappa'\beta} = 0$ symmetrically.
pub fn enforce_force_constant_asr(fc: &DMatrix<f64>, natoms: usize) -> Result<DMatrix<f64>> {
    let n = 3 * natoms;
    if fc.nrows() != n || fc.ncols() != n {
        return Err(invalid("force-constant matrix must be 3N x 3N"));
    }
    let mut k = 0.5 * (fc + fc.transpose());
    if natoms <= 1 {
        return Ok(DMatrix::zeros(n, n));
    }
    // Construct orthogonal projector P = I - T T^T onto the complement of rigid translations.
    let mut t = DMatrix::<f64>::zeros(n, 3);
    let inv_sqrt_n = 1.0 / (natoms as f64).sqrt();
    for a in 0..natoms {
        for axis in 0..3 {
            t[(3 * a + axis, axis)] = inv_sqrt_n;
        }
    }
    let p = DMatrix::<f64>::identity(n, n) - &t * t.transpose();
    k = &p * &k * &p;
    Ok(0.5 * (&k + k.transpose()))
}

/// Construct the mass-weighted dynamical matrix $D_{\kappa\alpha,\kappa'\beta} = K_{\kappa\alpha,\kappa'\beta} / \sqrt{M_\kappa M_{\kappa'}}$
/// in atomic units ($\text{Ha} / (\text{Bohr}^2 m_e)$), where `fc` is in $\text{Ha}/\text{Bohr}^2$
/// and `masses_amu` are in amu.
pub fn dynamical_matrix(fc: &DMatrix<f64>, masses_amu: &[f64]) -> Result<DMatrix<f64>> {
    let natoms = masses_amu.len();
    let n = 3 * natoms;
    if fc.nrows() != n || fc.ncols() != n {
        return Err(invalid(
            "force-constant matrix dimensions do not match atoms",
        ));
    }
    if masses_amu.iter().any(|&m| !m.is_finite() || m <= 0.0) {
        return Err(invalid("atomic masses must be positive and finite"));
    }
    let inv_sqrt_m: Vec<f64> = masses_amu
        .iter()
        .map(|&m| 1.0 / (m * AMU_TO_ME).sqrt())
        .collect();
    let mut d = DMatrix::<f64>::zeros(n, n);
    for a in 0..natoms {
        for b in 0..natoms {
            let scale = inv_sqrt_m[a] * inv_sqrt_m[b];
            for i in 0..3 {
                for j in 0..3 {
                    d[(3 * a + i, 3 * b + j)] = fc[(3 * a + i, 3 * b + j)] * scale;
                }
            }
        }
    }
    Ok(0.5 * (&d + d.transpose()))
}

/// Build the Non-Analytical Correction (NAC) contribution $D^{\text{NA}}(\hat{\mathbf{q}})$
/// to the $\Gamma$-point mass-weighted dynamical matrix (atomic units: $\text{Ha} / (\text{Bohr}^2 m_e)$):
/// $$D^{\text{NA}}_{\kappa\alpha,\kappa'\beta}(\hat{\mathbf{q}}) =
///   \frac{4\pi}{\Omega \sqrt{M_\kappa M_{\kappa'}}}
///   \frac{(\sum_\gamma \hat{q}_\gamma Z^*_{\kappa,\gamma\alpha})(\sum_\delta \hat{q}_\delta Z^*_{\kappa',\delta\beta})}
///        {\sum_{\gamma\delta} \hat{q}_\gamma \epsilon^\infty_{\gamma\delta} \hat{q}_\delta}.$$
pub fn non_analytical_dynamical_matrix<R: GridReal>(
    masses_amu: &[R],
    nac: &NacParams,
) -> Result<(DMatrix<R>, [R; 3])> {
    let natoms = masses_amu.len();
    if nac.born_charges.len() != natoms {
        return Err(invalid(
            "Born effective charges count must match atom count",
        ));
    }
    if !(nac.volume_bohr3.is_finite() && nac.volume_bohr3 > 0.0) {
        return Err(invalid("cell volume must be positive and finite"));
    }
    let q = nac.q_direction.map(R::constant);
    let qn = (q[0].powi(2) + q[1].powi(2) + q[2].powi(2)).sqrt();
    if !(qn.is_finite_value() && qn > R::constant(1e-12)) {
        return Err(invalid("NAC q_direction must be a nonzero finite vector"));
    }
    let q_hat = [q[0] / qn, q[1] / qn, q[2] / qn];
    let mut q_eps_q = R::ZERO;
    for a in 0..3 {
        for b in 0..3 {
            q_eps_q += q_hat[a] * R::constant(nac.dielectric_inf[a][b]) * q_hat[b];
        }
    }
    if !(q_eps_q.is_finite_value() && q_eps_q > R::constant(1e-12)) {
        return Err(invalid(format!(
            "q^T eps_inf q must be positive for NAC; got {}",
            q_eps_q.report()
        )));
    }
    let pref = R::constant(4.0 * PI) / (R::constant(nac.volume_bohr3) * q_eps_q);
    // Vector v_{kappa, alpha} = (1 / sqrt(M_kappa)) * sum_gamma q_hat_gamma Z*_{kappa, gamma, alpha}
    let n = 3 * natoms;
    let mut v = vec![R::ZERO; n];
    for a in 0..natoms {
        let inv_sqrt_m = R::ONE / (masses_amu[a] * R::constant(AMU_TO_ME)).sqrt();
        for alpha in 0..3 {
            let mut dot = R::ZERO;
            for gamma in 0..3 {
                dot += q_hat[gamma] * R::constant(nac.born_charges[a][gamma][alpha]);
            }
            v[3 * a + alpha] = dot * inv_sqrt_m;
        }
    }
    let d_na = DMatrix::from_fn(n, n, |i, j| pref * v[i] * v[j]);
    Ok((d_na, q_hat))
}

/// Build an orthonormal basis for the rigid-body (translation + optional molecular rotation)
/// subspace in mass-weighted coordinates, then project `dyn_mat` onto the internal complement.
fn project_rigid_modes(
    dyn_mat: &DMatrix<f64>,
    masses_amu: &[f64],
    positions_bohr: Option<&[[f64; 3]]>,
) -> DMatrix<f64> {
    let natoms = masses_amu.len();
    let n = 3 * natoms;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(6);

    // 3 mass-weighted translations
    for axis in 0..3 {
        let mut v = vec![0.0f64; n];
        for a in 0..natoms {
            v[3 * a + axis] = masses_amu[a].sqrt();
        }
        basis.push(v);
    }

    // 3 mass-weighted rotations about center of mass (for isolated molecules)
    if let Some(pos) = positions_bohr {
        let total_m: f64 = masses_amu.iter().sum();
        let mut com = [0.0f64; 3];
        for (p, &m) in pos.iter().zip(masses_amu) {
            for k in 0..3 {
                com[k] += m * p[k] / total_m;
            }
        }
        for axis in 0..3 {
            let mut e = [0.0f64; 3];
            e[axis] = 1.0;
            let mut v = vec![0.0f64; n];
            for (a, (p, &m)) in pos.iter().zip(masses_amu).enumerate() {
                let r = [p[0] - com[0], p[1] - com[1], p[2] - com[2]];
                // e x r
                let cross = [
                    e[1] * r[2] - e[2] * r[1],
                    e[2] * r[0] - e[0] * r[2],
                    e[0] * r[1] - e[1] * r[0],
                ];
                let sm = m.sqrt();
                for k in 0..3 {
                    v[3 * a + k] = sm * cross[k];
                }
            }
            basis.push(v);
        }
    }

    // Modified Gram-Schmidt to obtain orthonormal rigid vectors (automatically handles linear
    // molecules where one rotation vector has zero norm).
    let mut ortho: Vec<Vec<f64>> = Vec::new();
    for mut v in basis {
        for u in &ortho {
            let dot: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
            for (vi, &ui) in v.iter_mut().zip(u) {
                *vi -= dot * ui;
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for vi in &mut v {
                *vi /= norm;
            }
            ortho.push(v);
        }
    }

    let mut p = DMatrix::<f64>::identity(n, n);
    for u in &ortho {
        let col = nalgebra::DVector::from_column_slice(u);
        p -= &col * col.transpose();
    }
    let proj = &p * dyn_mat * &p;
    0.5 * (&proj + proj.transpose())
}

/// Diagonalize a Cartesian force-constant matrix (Ha/Bohr²) into vibrational normal modes,
/// optionally applying Eckart molecular rotation projection (pass `positions_bohr = Some(...)`
/// for molecules, `None` for crystals) and/or Non-Analytical Correction (`nac`).
pub fn solve_normal_modes(
    fc: &DMatrix<f64>,
    masses_amu: &[f64],
    positions_bohr: Option<&[[f64; 3]]>,
    nac: Option<&NacParams>,
) -> Result<VibrationalModes> {
    let natoms = masses_amu.len();
    let fc_asr = enforce_force_constant_asr(fc, natoms)?;
    let mut dyn_mat = dynamical_matrix(&fc_asr, masses_amu)?;

    let (nac_applied, q_direction) = if let Some(nac_params) = nac {
        let (d_na, q_hat) = non_analytical_dynamical_matrix(masses_amu, nac_params)?;
        dyn_mat += d_na;
        (true, Some(q_hat))
    } else {
        (false, None)
    };

    dyn_mat = project_rigid_modes(&dyn_mat, masses_amu, positions_bohr);

    let (eigenvalues, eigenvectors) = mandacaru_math::linalg::checked_lower_symmetric(dyn_mat)?;
    let eig = SymmetricEigen {
        eigenvalues,
        eigenvectors,
    };
    let n = 3 * natoms;
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|i| {
            let lam = eig.eigenvalues[i];
            let freq_ha = if lam.abs() < 1e-18 {
                0.0
            } else if lam > 0.0 {
                lam.sqrt()
            } else {
                -(-lam).sqrt()
            };
            let vec: Vec<f64> = (0..n).map(|r| eig.eigenvectors[(r, i)]).collect();
            (freq_ha, vec)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let frequencies_ha: Vec<f64> = pairs.iter().map(|(f, _)| *f).collect();
    let frequencies_cm1: Vec<f64> = frequencies_ha.iter().map(|f| f * HARTREE_TO_CM1).collect();
    let frequencies_thz: Vec<f64> = frequencies_ha.iter().map(|f| f * HARTREE_TO_THZ).collect();
    let eigenvectors: Vec<Vec<f64>> = pairs.into_iter().map(|(_, v)| v).collect();

    Ok(VibrationalModes {
        frequencies_ha,
        frequencies_cm1,
        frequencies_thz,
        eigenvectors,
        masses_amu: masses_amu.to_vec(),
        nac_applied,
        q_direction,
    })
}

/// Compute mode-resolved IR intensities from normal modes and Born effective charge tensors
/// `born_charges[atom][field_axis][disp_axis]` ($Z^*_{\kappa,\alpha\beta}$ in units of $e$).
pub fn ir_intensities(
    modes: &VibrationalModes,
    born_charges: &[[[f64; 3]; 3]],
) -> Result<Vec<IrMode>> {
    let natoms = modes.masses_amu.len();
    if born_charges.len() != natoms {
        return Err(invalid(
            "Born effective charges count must match atom count",
        ));
    }
    let mut out = Vec::with_capacity(modes.frequencies_cm1.len());
    for (nu, e_vec) in modes.eigenvectors.iter().enumerate() {
        let mut mode_dipole = [0.0f64; 3];
        for (a, z_a) in born_charges.iter().enumerate() {
            let inv_sqrt_m = 1.0 / modes.masses_amu[a].sqrt();
            for alpha in 0..3 {
                let mut sum = 0.0;
                for beta in 0..3 {
                    sum += z_a[alpha][beta] * e_vec[3 * a + beta];
                }
                mode_dipole[alpha] += sum * inv_sqrt_m;
            }
        }
        let intensity_e2_amu: f64 = mode_dipole.iter().map(|x| x * x).sum();
        out.push(IrMode {
            mode: nu,
            frequency_cm1: modes.frequencies_cm1[nu],
            frequency_thz: modes.frequencies_thz[nu],
            mode_dipole,
            intensity_e2_amu,
            intensity_debye2_ang2_amu: intensity_e2_amu * IR_E2_AMU_TO_DEBYE2_ANG2_AMU,
            intensity_km_mol: intensity_e2_amu * IR_E2_AMU_TO_KM_MOL,
        });
    }
    Ok(out)
}

/// Compute mode-resolved Placzek Raman activity tensors, powder-averaged activities, and
/// depolarization ratios from normal modes (analytical or NAC-corrected LO/TO modes!) and
/// Cartesian polarizability derivatives `dalpha_dR[atom][disp_axis][a][b]` in $\text{Bohr}^2$.
///
/// Note: For periodic crystals, pass $\frac{\Omega}{4\pi} \partial \epsilon^\infty_{\alpha\beta} / \partial R_{\kappa\gamma}$
/// (since cell susceptibility $\alpha_{\text{cell}} = \frac{\Omega}{4\pi} (\epsilon^\infty - I)$).
pub fn raman_activities(
    modes: &VibrationalModes,
    dalpha_dr: &[[[[f64; 3]; 3]; 3]],
) -> Result<Vec<RamanMode>> {
    let natoms = modes.masses_amu.len();
    if dalpha_dr.len() != natoms {
        return Err(invalid(
            "Cartesian polarizability derivative count must match atom count",
        ));
    }
    let mut out = Vec::with_capacity(modes.frequencies_cm1.len());
    for (nu, e_vec) in modes.eigenvectors.iter().enumerate() {
        let mut r = [[0.0f64; 3]; 3];
        for (atom, da) in dalpha_dr.iter().enumerate() {
            let inv_sqrt_m = 1.0 / modes.masses_amu[atom].sqrt();
            for gamma in 0..3 {
                let w = e_vec[3 * atom + gamma] * inv_sqrt_m;
                for a in 0..3 {
                    for b in 0..3 {
                        r[a][b] += w * da[gamma][a][b];
                    }
                }
            }
        }
        // Symmetrize the Placzek Raman tensor.
        for a in 0..3 {
            for b in (a + 1)..3 {
                let avg = 0.5 * (r[a][b] + r[b][a]);
                r[a][b] = avg;
                r[b][a] = avg;
            }
        }
        let alpha_iso = (r[0][0] + r[1][1] + r[2][2]) / 3.0;
        let gamma_sq = 0.5
            * ((r[0][0] - r[1][1]).powi(2)
                + (r[1][1] - r[2][2]).powi(2)
                + (r[2][2] - r[0][0]).powi(2)
                + 6.0 * (r[0][1].powi(2) + r[0][2].powi(2) + r[1][2].powi(2)));
        let activity_au = 45.0 * alpha_iso * alpha_iso + 7.0 * gamma_sq;
        let i_par_au = 45.0 * alpha_iso * alpha_iso + 4.0 * gamma_sq;
        let i_perp_au = 3.0 * gamma_sq;
        let depol_pol = if i_par_au > 1e-24 {
            i_perp_au / i_par_au
        } else {
            0.0
        };
        let depol_nat = if activity_au > 1e-24 {
            (6.0 * gamma_sq) / activity_au
        } else {
            0.0
        };
        out.push(RamanMode {
            mode: nu,
            frequency_cm1: modes.frequencies_cm1[nu],
            frequency_thz: modes.frequencies_thz[nu],
            tensor_au: r,
            alpha_iso_au: alpha_iso,
            gamma_sq_au: gamma_sq,
            activity_au,
            activity_ang4_amu: activity_au * BOHR4_TO_ANG4,
            intensity_parallel_ang4_amu: i_par_au * BOHR4_TO_ANG4,
            intensity_perpendicular_ang4_amu: i_perp_au * BOHR4_TO_ANG4,
            depolarization_polarized: depol_pol,
            depolarization_natural: depol_nat,
        });
    }
    Ok(out)
}

/// Broaden discrete vibrational line positions `positions_cm1` and intensities `intensities`
/// onto `grid_cm1` using a normalized Lorentzian (HWHM = `width_cm1`) or Gaussian
/// ($\sigma$ = `width_cm1`) line shape. Skips modes with `freq <= min_freq_cm1` (e.g. acoustic
/// or rigid-body zero modes).
pub fn broaden_spectrum(
    positions_cm1: &[f64],
    intensities: &[f64],
    grid_cm1: &[f64],
    width_cm1: f64,
    broadening: Broadening,
    min_freq_cm1: f64,
) -> Result<Vec<f64>> {
    if positions_cm1.len() != intensities.len() {
        return Err(invalid(
            "mode positions and intensities must have equal length",
        ));
    }
    if !(width_cm1.is_finite() && width_cm1 > 0.0) {
        return Err(invalid("broadening width must be positive and finite"));
    }
    let mut out = vec![0.0f64; grid_cm1.len()];
    match broadening {
        Broadening::Lorentzian => {
            let g2 = width_cm1 * width_cm1;
            let norm = width_cm1 / PI;
            for (&w0, &amp) in positions_cm1.iter().zip(intensities) {
                if w0 <= min_freq_cm1 || amp == 0.0 {
                    continue;
                }
                for (dst, &w) in out.iter_mut().zip(grid_cm1) {
                    let dw = w - w0;
                    *dst += amp * norm / (dw * dw + g2);
                }
            }
        }
        Broadening::Gaussian => {
            let inv_2s2 = 0.5 / (width_cm1 * width_cm1);
            let norm = 1.0 / (width_cm1 * (2.0 * PI).sqrt());
            for (&w0, &amp) in positions_cm1.iter().zip(intensities) {
                if w0 <= min_freq_cm1 || amp == 0.0 {
                    continue;
                }
                for (dst, &w) in out.iter_mut().zip(grid_cm1) {
                    let dw = w - w0;
                    *dst += amp * norm * (-dw * dw * inv_2s2).exp();
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nac_splits_mgo_lo_to_modes_and_preserves_ir_raman_invariants() {
        // Rocksalt MgO model force-constant matrix with omega_TO ~ 400 cm^-1.
        let masses = [24.305, 15.9994];
        let mu_me = (masses[0] * masses[1] / (masses[0] + masses[1])) * AMU_TO_ME;
        let omega_to_ha = 400.0 / HARTREE_TO_CM1;
        let k_spring = mu_me * omega_to_ha * omega_to_ha;
        let mut fc = DMatrix::<f64>::zeros(6, 6);
        for axis in 0..3 {
            fc[(axis, axis)] = k_spring;
            fc[(3 + axis, 3 + axis)] = k_spring;
            fc[(axis, 3 + axis)] = -k_spring;
            fc[(3 + axis, axis)] = -k_spring;
        }
        let z_mg = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
        let z_o = [[-2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -2.0]];
        let eps_inf = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
        let volume = 126.0;

        // Without NAC: 3 acoustic (0 cm^-1) + 3 degenerate TO (400 cm^-1).
        let modes_no_nac = solve_normal_modes(&fc, &masses, None, None).unwrap();
        assert!(!modes_no_nac.nac_applied);
        for i in 0..3 {
            assert!(modes_no_nac.frequencies_cm1[i].abs() < 1e-6);
        }
        for i in 3..6 {
            assert!((modes_no_nac.frequencies_cm1[i] - 400.0).abs() < 1e-5);
        }

        // With NAC along [0, 0, 1]: 2 TO at 400 cm^-1 + 1 LO upshifted to ~725 cm^-1!
        let nac = NacParams {
            q_direction: [0.0, 0.0, 1.0],
            volume_bohr3: volume,
            born_charges: vec![z_mg, z_o],
            dielectric_inf: eps_inf,
        };
        let modes_nac = solve_normal_modes(&fc, &masses, None, Some(&nac)).unwrap();
        assert!(modes_nac.nac_applied);
        assert!((modes_nac.frequencies_cm1[3] - 400.0).abs() < 1e-5);
        assert!((modes_nac.frequencies_cm1[4] - 400.0).abs() < 1e-5);
        assert!(
            modes_nac.frequencies_cm1[5] > 700.0 && modes_nac.frequencies_cm1[5] < 760.0,
            "LO frequency should be ~725 cm^-1, got {}",
            modes_nac.frequencies_cm1[5]
        );

        // IR intensities: acoustic modes zero, 3 optical modes nonzero & equal.
        let ir = ir_intensities(&modes_nac, &[z_mg, z_o]).unwrap();
        for i in 0..3 {
            assert!(ir[i].intensity_km_mol < 1e-10);
        }
        for i in 3..6 {
            assert!(ir[i].intensity_km_mol > 100.0);
        }

        // Raman depolarization ratio bounds: isotropic tensor -> rho = 0; traceless -> rho_p = 3/4.
        let mut da = [[[[0.0f64; 3]; 3]; 3]; 2];
        // Pure isotropic derivative along z for atom 0
        for a in 0..3 {
            da[0][2][a][a] = 1.0;
            da[1][2][a][a] = -1.0;
        }
        // Pure traceless off-diagonal derivative along x
        da[0][0][1][2] = 1.0;
        da[0][0][2][1] = 1.0;
        da[1][0][1][2] = -1.0;
        da[1][0][2][1] = -1.0;
        let raman = raman_activities(&modes_nac, &da).unwrap();
        // LO mode along z has isotropic Raman tensor -> depolarization == 0!
        assert!(raman[5].activity_ang4_amu > 0.0);
        assert!(raman[5].depolarization_polarized < 1e-10);
        // TO mode along x has purely anisotropic Raman tensor -> rho_p = 0.75, rho_n = 6/7!
        let aniso = raman[3..5].iter().find(|m| m.activity_au > 1e-6).unwrap();
        assert!((aniso.depolarization_polarized - 0.75).abs() < 1e-10);
        assert!((aniso.depolarization_natural - 6.0 / 7.0).abs() < 1e-10);
    }
}
