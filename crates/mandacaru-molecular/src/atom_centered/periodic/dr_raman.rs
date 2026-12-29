//! Double-Resonance (DR) Raman Spectroscopy for periodic `NAO-AE` crystals (graphene D, G, D',
//! 2D/G', 2D', D+D'' bands and laser-energy dispersion!).
//!
//! Implements the exact 4th-order Kramer–Heisenberg–Dirac (KHD) perturbation theory
//! (Venezuela, Lazzeri & Mauri, *Phys. Rev. B* **84**, 035433 (2011)):
//! - **NAO real-space tight-binding Fourier interpolator** (`NaoTightBindingInterpolator`):
//!   extracts $(F(\mathbf{k}), S(\mathbf{k}), P_\alpha(\mathbf{k}))$ on a coarse NSCF mesh,
//!   inverse-FFTs to real space, and evaluates exact Bloch states $(\varepsilon_{n\mathbf{k}},
//!   C_{n\mathbf{k}}, P_\alpha(\mathbf{k}))$ on an arbitrarily dense `k_mesh`.
//! - **Exact moving-basis Electron–Phonon Coupling (`EpcEvaluator`)**: combines supercell
//!   $\delta F^{\kappa\alpha}(\mathbf{k}, \mathbf{q})$ with the exact gauge-covariant asymmetric
//!   Pulay term using $D_\alpha(\mathbf{k}) = i P_\alpha(\mathbf{k})$, satisfying exact Hermitian
//!   reciprocity $g^{\kappa\alpha}_{mn}(\mathbf{k}, \mathbf{q}) = [g^{\kappa\alpha}_{nm}(\mathbf{k}+\mathbf{q}, -\mathbf{q})]^*$
//!   and the Acoustic Sum Rule.
//! - **All 8 resonant Stokes diagrams** (`ee`, `hh`, `eh`, `he` × 2 time orderings, exact minus
//!   sign on `eh`/`he`, coherent $\mathbf{k}$-sum inside $|\cdot|^2$, incoherent $(\mathbf{q}, \nu, \mu)$
//!   outside) for:
//!   - **Two-phonon DR Raman** (2D/G', 2D', D+D''),
//!   - **One-phonon defect-assisted DR Raman** (D, D' with gauge-covariant Löwdin `OnSite` or
//!     `ScreenedCoulomb` elastic defect scattering), and
//!   - **First-order resonant Raman** (3rd-order KHD at $\mathbf{q} = 0$, e.g. graphene G band)!
//! - Supports **multi-laser energy sweeps** (`laser_energies_ev`) at zero extra DFT/phonon cost!
use super::driver::{solve_filed, Held, Problem};
use super::lattice::{self, Cell};
use super::phonon_dispersion::{
    phonon_dispersion_and_epc_in, ForceConstantModel, PhononDispersionRequest, RealSpaceEpc,
    AMU_TO_ME, HA_TO_CM1,
};
use super::solid::Solid;
use crate::atom_centered::grid::Level;
use crate::invalid;
use crate::real::{ordered_sum, MolecularReal};
use mandacaru_math::{linalg::eigen, Context, Geometry, LengthUnit, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

const HA_TO_EV: f64 = 27.211_386_245_988;
const KB_HA_PER_K: f64 = 3.166_811_563_455_6e-6;

/// Gauge-covariant elastic defect scattering model for one-phonon defect-assisted DR Raman (D, D').
#[derive(Clone, Debug)]
pub enum DefectModel {
    /// Disable defect-assisted one-phonon DR Raman.
    None,
    /// Short-range on-site impurity potential $V_0 \sum_{\mu \in \text{atom}} |\tilde{\phi}_\mu\rangle\langle\tilde{\phi}_\mu|$
    /// in the Löwdin orthonormal frame (activates intervalley D and intravalley D' peaks).
    OnSite { strength_ha: f64, atom: usize },
    /// Screened Coulomb impurity $V_0 / (|\mathbf{q}| + q_{\text{TF}})$ in the Löwdin frame.
    ScreenedCoulomb {
        strength_ha: f64,
        q_tf_bohr_inv: f64,
    },
}

/// Request parameters for Double-Resonance Raman spectroscopy.
#[derive(Clone, Debug)]
pub struct DoubleResonanceRequest {
    /// Supercell dimensions for IFC + real-space EPC (e.g., `[3, 3, 1]` for graphene).
    pub supercell: [usize; 3],
    /// Cartesian atomic displacement step (Bohr, default `0.02`).
    pub displacement: f64,
    /// Supercell SCF k-mesh (default `[1, 1, 1]`).
    pub supercell_kmesh: [usize; 3],
    /// Coarse primitive-cell mesh for building the real-space NAO tight-binding interpolator
    /// (default `[6, 6, 1]`).
    pub coarse_kmesh: [usize; 3],
    /// Dense Brillouin-zone k-mesh for the coherent KHD $\mathbf{k}$-sum (default `[24, 24, 1]`).
    pub dense_kmesh: [usize; 3],
    /// Phonon momentum q-mesh (must divide `dense_kmesh`, default `[12, 12, 1]`).
    pub q_mesh: [usize; 3],
    /// Incident laser photon energies (eV) — all evaluated in one pass!
    pub laser_energies_ev: Vec<f64>,
    /// Electronic lifetime broadening $\gamma_e$ (eV, default `0.08`).
    pub electronic_broadening_ev: f64,
    /// Raman shift spectral broadening FWHM (cm^-1, default `25.0`).
    pub raman_fwhm_cm1: f64,
    /// Raman shift grid range `(min_cm1, max_cm1, n_points)` (default `(800.0, 3200.0, 600)`).
    pub raman_grid: (f64, f64, usize),
    /// Temperature (K) for Bose–Einstein phonon occupation factors (default `300.0`).
    pub temperature_k: f64,
    /// Incident and scattered light polarization vectors (Cartesian, default `[1, 0, 0]`, `[1, 0, 0]`).
    pub pol_in: [f64; 3],
    pub pol_out: [f64; 3],
    /// Include first-order resonant Raman at $\mathbf{q} = 0$ (e.g., graphene G band).
    pub include_first_order: bool,
    /// Include two-phonon DR Raman (e.g., graphene 2D/G', 2D', D+D'').
    pub include_two_phonon: bool,
    /// Elastic defect model for one-phonon defect-assisted DR Raman (D, D' bands).
    pub defect: DefectModel,
    /// Energy window around $E_F$ (eV) for selecting active valence & conduction bands
    /// (default `4.5` eV).
    pub band_window_ev: f64,
    /// Minimum phonon frequency (cm^-1) included in DR scattering (filters acoustic $\omega \to 0$, default `100.0`).
    pub min_phonon_cm1: f64,
    /// The Cartesian directions (0, 1, 2) of the phonon displacements; `None` is all three.
    pub displacement_directions: Option<Vec<usize>>,
}

impl Default for DoubleResonanceRequest {
    fn default() -> Self {
        Self {
            supercell: [3, 3, 1],
            displacement: 0.02,
            supercell_kmesh: [1, 1, 1],
            coarse_kmesh: [6, 6, 1],
            dense_kmesh: [24, 24, 1],
            q_mesh: [12, 12, 1],
            laser_energies_ev: vec![2.33],
            electronic_broadening_ev: 0.08,
            raman_fwhm_cm1: 25.0,
            raman_grid: (800.0, 3200.0, 600),
            temperature_k: 300.0,
            pol_in: [1.0, 0.0, 0.0],
            pol_out: [1.0, 0.0, 0.0],
            include_first_order: true,
            include_two_phonon: true,
            defect: DefectModel::OnSite {
                strength_ha: 0.05,
                atom: 0,
            },
            band_window_ev: 4.5,
            min_phonon_cm1: 100.0,
            displacement_directions: None,
        }
    }
}

/// Spectrum for a single laser excitation energy $E_L$.
#[derive(Clone, Debug)]
pub struct DoubleResonanceSpectrum<R: MolecularReal = f64> {
    pub laser_energy_ev: f64,
    pub raman_shift_cm1: Vec<R>,
    pub intensity_first_order: Vec<R>,
    pub intensity_defect: Vec<R>,
    pub intensity_two_phonon: Vec<R>,
    pub intensity_total: Vec<R>,
}

/// Complete Double-Resonance Raman result across one or more laser energies.
#[derive(Clone, Debug)]
pub struct DoubleResonanceResult<R: MolecularReal = f64> {
    pub fermi_ev: R,
    pub dense_kmesh: [usize; 3],
    pub q_mesh: [usize; 3],
    pub supercell: [usize; 3],
    pub gamma_phonons_cm1: Vec<R>,
    pub spectra: Vec<DoubleResonanceSpectrum<R>>,
    /// Phonon dispersion model retained for optional follow-up queries.
    pub phonon_model: ForceConstantModel<R>,
}

impl<R: MolecularReal> DoubleResonanceResult<R> {
    pub fn to_txt(&self) -> String {
        let mut out = String::from("[DOUBLE-RESONANCE RAMAN]\n");
        out.push_str(&format!(
            "supercell: {}x{}x{}\ndense_kmesh: {}x{}x{}\nq_mesh: {}x{}x{}\nfermi_ev: {:.4}\n",
            self.supercell[0],
            self.supercell[1],
            self.supercell[2],
            self.dense_kmesh[0],
            self.dense_kmesh[1],
            self.dense_kmesh[2],
            self.q_mesh[0],
            self.q_mesh[1],
            self.q_mesh[2],
            self.fermi_ev.report(),
        ));
        let gam: Vec<String> = self
            .gamma_phonons_cm1
            .iter()
            .map(|w| format!("{:.1}", w.report()))
            .collect();
        out.push_str(&format!("gamma_phonons_cm1: [{}]\n", gam.join(", ")));
        for sp in &self.spectra {
            // The text block prints numbers; nothing is computed from them.
            let peak_of = |vals: &[R]| -> (f64, f64) {
                vals.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map_or((0.0, 0.0), |(i, &v)| {
                        (sp.raman_shift_cm1[i].report(), v.report())
                    })
            };
            let (p1, i1) = peak_of(&sp.intensity_first_order);
            let (pd, id) = peak_of(&sp.intensity_defect);
            let (p2, i2) = peak_of(&sp.intensity_two_phonon);
            out.push_str(&format!(
                "laser_{:.3}eV: 1st_order_peak={p1:.1} cm-1 ({i1:.3e}), defect_peak={pd:.1} cm-1 ({id:.3e}), 2ph_peak={p2:.1} cm-1 ({i2:.3e})\n",
                sp.laser_energy_ev
            ));
        }
        out
    }
}

/// Real-space NAO tight-binding Fourier interpolator for `(F(k), S(k), P_alpha(k))`.
#[derive(Clone, Debug)]
pub struct NaoTightBindingInterpolator<R: MolecularReal = f64> {
    pub m: usize,
    pub r_vectors: Vec<[i32; 3]>,
    pub f_r: Vec<DMatrix<Complex<R>>>,
    pub s_r: Vec<DMatrix<Complex<R>>>,
    pub p_r: Vec<[DMatrix<Complex<R>>; 3]>,
}

/// Diagonalized Bloch state at one dense k-point.
#[derive(Clone, Debug)]
pub struct BlochKData<R: MolecularReal = f64> {
    pub k_frac: [f64; 3],
    pub energies: Vec<R>,
    /// AO-frame eigenvectors `C(k)` (`C^+ S C = I`).
    pub coeffs: DMatrix<Complex<R>>,
    /// Löwdin-frame eigenvectors `U(k) = S^{1/2}(k) C(k)` (`U^+ U = I`, for defect matrix elements).
    pub lowdin_coeffs: DMatrix<Complex<R>>,
    /// Raw Hermitian AO momentum matrices `P_alpha(k)`.
    pub p_ao: [DMatrix<Complex<R>>; 3],
    /// Band-frame momentum matrix elements `<psi_{m,k}| p_alpha |psi_{n,k}>`.
    pub p_band: [DMatrix<Complex<R>>; 3],
}

impl<R: MolecularReal> NaoTightBindingInterpolator<R> {
    /// Build real-space `(F(R), S(R), P(R))` by exact inverse Fourier transform from an unreduced
    /// coarse mesh `mesh = [n0, n1, n2]`.
    pub fn from_coarse_mesh(
        mesh: [usize; 3],
        cell: [[f64; 3]; 3],
        k_fracs: &[[f64; 3]],
        data: &[(
            DMatrix<Complex<R>>,
            DMatrix<Complex<R>>,
            [DMatrix<Complex<R>>; 3],
        )],
    ) -> Result<Self> {
        let [n0, n1, n2] = mesh;
        let nk = k_fracs.len();
        if nk != n0 * n1 * n2 || data.len() != nk {
            return Err(invalid(
                "coarse mesh k-point count mismatch in NAO interpolator",
            ));
        }
        let m = data[0].0.nrows();
        // Build minimum-image R vectors of the coarse Born-von Karman supercell
        let mut r_vectors = Vec::with_capacity(nk);
        for i in 0..n0 {
            for j in 0..n1 {
                for k in 0..n2 {
                    let mut best = [i as i32, j as i32, k as i32];
                    let mut best_d2 = R::constant(f64::INFINITY);
                    for s0 in -1i32..=1 {
                        for s1 in -1i32..=1 {
                            for s2 in -1i32..=1 {
                                let cand = [
                                    i as i32 + s0 * n0 as i32,
                                    j as i32 + s1 * n1 as i32,
                                    k as i32 + s2 * n2 as i32,
                                ];
                                let d2: R = ordered_sum((0..3).map(|x| {
                                    let n = cand.map(|n| R::constant(f64::from(n)));
                                    let v = n[0] * R::constant(cell[0][x])
                                        + n[1] * R::constant(cell[1][x])
                                        + n[2] * R::constant(cell[2][x]);
                                    v * v
                                }));
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best = cand;
                                }
                            }
                        }
                    }
                    r_vectors.push(best);
                }
            }
        }
        let inv_nk = R::ONE / R::constant(nk as f64);
        let mut f_r = vec![DMatrix::<Complex<R>>::zeros(m, m); nk];
        let mut s_r = vec![DMatrix::<Complex<R>>::zeros(m, m); nk];
        let mut p_r: Vec<[DMatrix<Complex<R>>; 3]> = (0..nk)
            .map(|_| std::array::from_fn(|_| DMatrix::<Complex<R>>::zeros(m, m)))
            .collect();

        for (ir, &rv) in r_vectors.iter().enumerate() {
            for (ik, &kf) in k_fracs.iter().enumerate() {
                let angle = R::constant(-2.0 * PI) * turns(kf, rv);
                let ph = Complex::new(angle.cos(), angle.sin()) * inv_nk;
                f_r[ir] += &data[ik].0 * ph;
                s_r[ir] += &data[ik].1 * ph;
                for ax in 0..3 {
                    p_r[ir][ax] += &data[ik].2[ax] * ph;
                }
            }
        }
        Ok(Self {
            m,
            r_vectors,
            f_r,
            s_r,
            p_r,
        })
    }

    /// Evaluate and diagonalize the interpolated Bloch problem at fractional wavevector `k_frac`.
    pub fn evaluate_k(&self, k_frac: [f64; 3]) -> Result<BlochKData<R>> {
        let m = self.m;
        let mut fk = DMatrix::<Complex<R>>::zeros(m, m);
        let mut sk = DMatrix::<Complex<R>>::zeros(m, m);
        let mut pk: [DMatrix<Complex<R>>; 3] = std::array::from_fn(|_| DMatrix::zeros(m, m));
        for (ir, &rv) in self.r_vectors.iter().enumerate() {
            let angle = R::constant(2.0 * PI) * turns(k_frac, rv);
            let ph = Complex::new(angle.cos(), angle.sin());
            fk += &self.f_r[ir] * ph;
            sk += &self.s_r[ir] * ph;
            for ax in 0..3 {
                pk[ax] += &self.p_r[ir][ax] * ph;
            }
        }
        let fk = (&fk + fk.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
        let sk = (&sk + sk.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
        for p in &mut pk {
            *p = (&*p + p.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
        }
        let (s_vals, s_vecs) = eigen(sk)?;
        // Below this an overlap eigenvalue is rounding (the second bound is zero in float64).
        let floor = R::constant(1e-10).larger(R::TOLERANCE_UNIT);
        let inv_root = DMatrix::from_fn(m, m, |i, j| {
            if i == j {
                Complex::new(R::ONE / s_vals[i].larger(floor).sqrt(), R::ZERO)
            } else {
                Complex::default()
            }
        });
        let root = DMatrix::from_fn(m, m, |i, j| {
            if i == j {
                Complex::new(s_vals[i].larger(floor).sqrt(), R::ZERO)
            } else {
                Complex::default()
            }
        });
        let x = &s_vecs * inv_root * s_vecs.adjoint();
        let sh = &s_vecs * root * s_vecs.adjoint();
        let f_ortho = &x.adjoint() * &fk * &x;
        let f_ortho = (&f_ortho + f_ortho.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
        let (energies, vecs) = eigen(f_ortho)?;
        let coeffs = &x * &vecs;
        let lowdin_coeffs = &sh * &coeffs;
        let p_band: [DMatrix<Complex<R>>; 3] =
            std::array::from_fn(|ax| coeffs.adjoint() * &pk[ax] * &coeffs);
        Ok(BlochKData {
            k_frac,
            energies,
            coeffs,
            lowdin_coeffs,
            p_ao: pk,
            p_band,
        })
    }
}

/// Evaluate exact gauge-covariant Cartesian electron–phonon coupling matrix
/// $g^{\kappa\alpha}_{mn}(\mathbf{k}, \mathbf{q})$ over the active band slice `bands`
/// (with exact moving-orbital asymmetric Pulay correction!).
pub fn cartesian_epc_matrix<R: MolecularReal>(
    epc: &RealSpaceEpc<R>,
    k_data: &BlochKData<R>,
    kq_data: &BlochKData<R>,
    q_frac: [f64; 3],
    kappa: usize,
    alpha: usize,
    bands: &[usize],
) -> DMatrix<Complex<R>> {
    let nb = bands.len();
    let m = epc.m_prim;
    let df_bloch = epc.bloch_dfock(kappa, alpha, k_data.k_frac, q_frac);
    let c_k = DMatrix::from_fn(m, nb, |mu, j| k_data.coeffs[(mu, bands[j])]);
    let c_kq = DMatrix::from_fn(m, nb, |mu, j| kq_data.coeffs[(mu, bands[j])]);

    // 1. Direct Fock derivative term: C(k+q)^+ dF(k, q) C(k)
    let mut g = c_kq.adjoint() * df_bloch * &c_k;

    // 2. Exact moving-basis asymmetric Pulay correction:
    //    - eps_{n, k} * sum_{mu in kappa, nu} C_{mu m}(k+q)^* (i P_alpha(k)_{mu, nu}) C_{nu n}(k)
    //    - eps_{m, k+q} * sum_{mu, nu in kappa} C_{mu m}(k+q)^* (-i P_alpha(k+q)_{mu, nu}) C_{nu n}(k)
    let i_pos = Complex::new(R::ZERO, R::ONE);
    let i_neg = Complex::new(R::ZERO, -R::ONE);
    let p_k_ck = &k_data.p_ao[alpha] * &c_k;
    let c_kq_p_kq = c_kq.adjoint() * &kq_data.p_ao[alpha];

    for mi in 0..nb {
        let em = kq_data.energies[bands[mi]];
        for ni in 0..nb {
            let en = k_data.energies[bands[ni]];
            let mut t1 = Complex::default();
            let mut t2 = Complex::default();
            for mu in 0..m {
                if epc.function_atom[mu] == kappa {
                    t1 += c_kq[(mu, mi)].conj() * p_k_ck[(mu, ni)];
                    t2 += c_kq_p_kq[(mi, mu)] * c_k[(mu, ni)];
                }
            }
            g[(mi, ni)] -=
                Complex::new(en, R::ZERO) * i_pos * t1 + Complex::new(em, R::ZERO) * i_neg * t2;
        }
    }
    g
}

/// Evaluate mode-resolved electron–phonon coupling matrix $g^\nu_{mn}(\mathbf{k}, \mathbf{q})$
/// (Hartree) from Cartesian $g^{\kappa\alpha}$ and phonon eigenvector $e^\nu_{\kappa\alpha}(\mathbf{q})$.
pub fn mode_epc_matrix<R: MolecularReal>(
    cart_epc: &[DMatrix<Complex<R>>],
    masses_amu: &[R],
    omega_ha: R,
    eigvec: &nalgebra::DVectorView<'_, Complex<R>>,
) -> DMatrix<Complex<R>> {
    let nb = cart_epc[0].nrows();
    let mut g = DMatrix::<Complex<R>>::zeros(nb, nb);
    if omega_ha <= R::constant(1e-10) {
        return g;
    }
    let n_prim = masses_amu.len();
    for kappa in 0..n_prim {
        let pref = R::ONE
            / (R::constant(2.0) * masses_amu[kappa] * R::constant(AMU_TO_ME) * omega_ha).sqrt();
        for alpha in 0..3 {
            let coeff = eigvec[3 * kappa + alpha] * pref;
            if coeff.norm_sqr() > R::constant(1e-30) {
                g += &cart_epc[3 * kappa + alpha] * coeff;
            }
        }
    }
    g
}

/// Evaluate elastic defect scattering matrix element $V^{\text{def}}_{mn}(\mathbf{k}, \mathbf{q})$
/// over the active band slice `bands` in the gauge-covariant Löwdin frame.
pub fn defect_matrix<R: MolecularReal>(
    defect: &DefectModel,
    function_atom: &[usize],
    k_data: &BlochKData<R>,
    kq_data: &BlochKData<R>,
    q_cart_norm: R,
    bands: &[usize],
) -> DMatrix<Complex<R>> {
    let nb = bands.len();
    let m = function_atom.len();
    match *defect {
        DefectModel::None => DMatrix::zeros(nb, nb),
        DefectModel::OnSite { strength_ha, atom } => {
            let mut mat = DMatrix::<Complex<R>>::zeros(nb, nb);
            let strength = R::constant(strength_ha);
            for mi in 0..nb {
                for ni in 0..nb {
                    let mut sum = Complex::default();
                    for mu in 0..m {
                        if function_atom[mu] == atom {
                            sum += kq_data.lowdin_coeffs[(mu, bands[mi])].conj()
                                * k_data.lowdin_coeffs[(mu, bands[ni])];
                        }
                    }
                    mat[(mi, ni)] = sum * strength;
                }
            }
            mat
        }
        DefectModel::ScreenedCoulomb {
            strength_ha,
            q_tf_bohr_inv,
        } => {
            let scale = R::constant(strength_ha)
                / (q_cart_norm + R::constant(q_tf_bohr_inv).larger(R::constant(1e-6)));
            let u_k = DMatrix::from_fn(m, nb, |mu, j| k_data.lowdin_coeffs[(mu, bands[j])]);
            let u_kq = DMatrix::from_fn(m, nb, |mu, j| kq_data.lowdin_coeffs[(mu, bands[j])]);
            (u_kq.adjoint() * u_k) * Complex::new(scale, R::ZERO)
        }
    }
}

/// Bose–Einstein phonon emission factor $n_B(\omega) + 1 = 1 / (1 - e^{-\omega / k_B T})$.
#[inline]
fn bose_stokes<R: MolecularReal>(omega_ha: R, temp_k: R) -> R {
    if temp_k <= R::constant(1e-6) || omega_ha <= R::ZERO {
        return R::ONE;
    }
    let x = omega_ha / (R::constant(KB_HA_PER_K) * temp_k);
    if x > R::constant(50.0) {
        R::ONE
    } else if x < R::constant(1e-6) {
        R::ONE / x
    } else {
        R::ONE / (R::ONE - (-x).exp())
    }
}

/// Evaluate the coherent 4th-order KHD amplitude (all 8 resonant Stokes diagrams: `ee`, `hh`,
/// `eh`, `he` × 2 time orderings) for scattering pair `(1: +q, omega_1)` and `(2: -q, omega_2)`
/// at a single laser energy `e_l_ha`, summed coherently over `k`!
///
/// * `v_idx`, `c_idx`: local indices within `0..nb` of active valence & conduction bands.
/// * `e_k`: energies `[n_k][nb]` on the dense k-mesh.
/// * `d_in`, `d_out`: polarized optical dipole matrices `e . P_band(k)` (`[n_k]` of `nb x nb`).
/// * `k_plus_q`, `k_minus_q`: index maps on the dense k-mesh for `k + q` and `k - q`.
/// * `g1_k`: vertex 1 matrix `M1(k, +q)` (`[n_k]` of `nb x nb`, scattering `k -> k+q`).
/// * `g2_kq`: vertex 2 matrix `M2(k+q, -q)` (`[n_k]` of `nb x nb`, scattering `k+q -> k`).
/// * `g2_k`: vertex 2 matrix `M2(k, -q)` (`[n_k]` of `nb x nb`, scattering `k -> k-q`).
/// * `g1_kmq`: vertex 1 matrix `M1(k-q, +q)` (`[n_k]` of `nb x nb`, scattering `k-q -> k`).
#[allow(clippy::too_many_arguments)]
pub fn khd_fourth_order_amplitude<R: MolecularReal>(
    e_l_ha: R,
    gamma_ha: R,
    omega1_ha: R,
    omega2_ha: R,
    v_idx: &[usize],
    c_idx: &[usize],
    e_k: &[Vec<R>],
    d_in: &[DMatrix<Complex<R>>],
    d_out: &[DMatrix<Complex<R>>],
    k_plus_q: &[usize],
    k_minus_q: &[usize],
    g1_k: &[DMatrix<Complex<R>>],
    g2_kq: &[DMatrix<Complex<R>>],
    g2_k: &[DMatrix<Complex<R>>],
    g1_kmq: &[DMatrix<Complex<R>>],
) -> Complex<R> {
    let nk = e_k.len();
    let inv_nk = R::ONE / R::constant(nk as f64);
    let ig = Complex::new(R::ZERO, gamma_ha);
    let e1 = Complex::new(e_l_ha, R::ZERO);
    let e2_a = Complex::new(e_l_ha - omega1_ha, R::ZERO); // ordering A: 1 first, then 2
    let e2_b = Complex::new(e_l_ha - omega2_ha, R::ZERO); // ordering B: 2 first, then 1
    let e3 = Complex::new(e_l_ha - omega1_ha - omega2_ha, R::ZERO);

    // Helper for one time ordering (vertex A at +q with e2, vertex B at -q)
    let one_ordering = |ik: usize,
                        ikp: usize,
                        ikm: usize,
                        e2: Complex<R>,
                        ga_k: &DMatrix<Complex<R>>,
                        gb_kp: &DMatrix<Complex<R>>,
                        gb_k: &DMatrix<Complex<R>>,
                        ga_km: &DMatrix<Complex<R>>|
     -> Complex<R> {
        let ek = &e_k[ik];
        let ekp = &e_k[ikp];
        let ekm = &e_k[ikm];
        let din_k = &d_in[ik];
        let dout_k = &d_out[ik];
        let dout_kp = &d_out[ikp];
        let dout_km = &d_out[ikm];
        let mut amp = Complex::default();

        // 1. ee diagram (+): v(k) -> c1(k) -A-> c2(k+q) -B-> c3(k) -> v(k)
        for &v in v_idx {
            let ev = ek[v];
            for &c1 in c_idx {
                let d1 = e1 - Complex::new(ek[c1] - ev, R::ZERO) - ig;
                let term1 = din_k[(c1, v)] / d1;
                for &c2 in c_idx {
                    let d2 = e2 - Complex::new(ekp[c2] - ev, R::ZERO) - ig;
                    let term12 = term1 * ga_k[(c2, c1)] / d2;
                    for &c3 in c_idx {
                        let d3 = e3 - Complex::new(ek[c3] - ev, R::ZERO) - ig;
                        amp += dout_k[(v, c3)] * gb_kp[(c3, c2)] * term12 / d3;
                    }
                }
            }
        }

        // 2. hh diagram (+): v1(k) -> c(k), hole v1(k) -A-> v2(k-q) -B-> v3(k) -> c(k)
        for &c in c_idx {
            let ec = ek[c];
            for &v1 in v_idx {
                let d1 = e1 - Complex::new(ec - ek[v1], R::ZERO) - ig;
                let term1 = din_k[(c, v1)] / d1;
                for &v2 in v_idx {
                    let d2 = e2 - Complex::new(ec - ekm[v2], R::ZERO) - ig;
                    let term12 = term1 * ga_km[(v1, v2)] / d2;
                    for &v3 in v_idx {
                        let d3 = e3 - Complex::new(ec - ek[v3], R::ZERO) - ig;
                        amp += dout_k[(v3, c)] * gb_k[(v2, v3)] * term12 / d3;
                    }
                }
            }
        }

        // 3. eh diagram (-): e scatters A(k->k+q), then h scatters B(k+q->k), recombine at k+q
        for &v1 in v_idx {
            for &c1 in c_idx {
                let d1 = e1 - Complex::new(ek[c1] - ek[v1], R::ZERO) - ig;
                let term1 = din_k[(c1, v1)] / d1;
                for &c2 in c_idx {
                    let d2 = e2 - Complex::new(ekp[c2] - ek[v1], R::ZERO) - ig;
                    let term12 = term1 * ga_k[(c2, c1)] / d2;
                    for &v2 in v_idx {
                        let d3 = e3 - Complex::new(ekp[c2] - ekp[v2], R::ZERO) - ig;
                        amp -= dout_kp[(v2, c2)] * gb_kp[(v1, v2)] * term12 / d3;
                    }
                }
            }
        }

        // 4. he diagram (-): h scatters A(k-q->k), then e scatters B(k->k-q), recombine at k-q
        for &v1 in v_idx {
            for &c1 in c_idx {
                let d1 = e1 - Complex::new(ek[c1] - ek[v1], R::ZERO) - ig;
                let term1 = din_k[(c1, v1)] / d1;
                for &v2 in v_idx {
                    let d2 = e2 - Complex::new(ek[c1] - ekm[v2], R::ZERO) - ig;
                    let term12 = term1 * ga_km[(v1, v2)] / d2;
                    for &c2 in c_idx {
                        let d3 = e3 - Complex::new(ekm[c2] - ekm[v2], R::ZERO) - ig;
                        amp -= dout_km[(v2, c2)] * gb_k[(c2, c1)] * term12 / d3;
                    }
                }
            }
        }
        amp
    };

    let mut sum = Complex::default();
    for ik in 0..nk {
        let ikp = k_plus_q[ik];
        let ikm = k_minus_q[ik];
        // Time ordering A: (1 at +q) then (2 at -q)
        sum += one_ordering(
            ik,
            ikp,
            ikm,
            e2_a,
            &g1_k[ik],
            &g2_kq[ik],
            &g2_k[ik],
            &g1_kmq[ik],
        );
        // Time ordering B: (2 at -q) then (1 at +q)
        sum += one_ordering(
            ik,
            ikm,
            ikp,
            e2_b,
            &g2_k[ik],
            &g1_kmq[ik],
            &g1_k[ik],
            &g2_kq[ik],
        );
    }
    sum * inv_nk
}

/// First-order resonant Raman 3rd-order KHD amplitude at $\mathbf{q} = 0$ (e.g., graphene G band).
#[allow(clippy::too_many_arguments)]
fn khd_first_order_amplitude<R: MolecularReal>(
    e_l_ha: R,
    gamma_ha: R,
    omega_ha: R,
    v_idx: &[usize],
    c_idx: &[usize],
    e_k: &[Vec<R>],
    d_in: &[DMatrix<Complex<R>>],
    d_out: &[DMatrix<Complex<R>>],
    g_k: &[DMatrix<Complex<R>>],
) -> Complex<R> {
    let nk = e_k.len();
    let inv_nk = R::ONE / R::constant(nk as f64);
    let ig = Complex::new(R::ZERO, gamma_ha);
    let e1 = Complex::new(e_l_ha, R::ZERO);
    let e2 = Complex::new(e_l_ha - omega_ha, R::ZERO);
    let mut sum = Complex::default();
    for ik in 0..nk {
        let ek = &e_k[ik];
        let din = &d_in[ik];
        let dout = &d_out[ik];
        let gk = &g_k[ik];
        // Electron scattering (+)
        for &v in v_idx {
            for &c1 in c_idx {
                let d1 = e1 - Complex::new(ek[c1] - ek[v], R::ZERO) - ig;
                let t1 = din[(c1, v)] / d1;
                for &c2 in c_idx {
                    let d2 = e2 - Complex::new(ek[c2] - ek[v], R::ZERO) - ig;
                    sum += dout[(v, c2)] * gk[(c2, c1)] * t1 / d2;
                }
            }
        }
        // Hole scattering (-)
        for &c in c_idx {
            for &v1 in v_idx {
                let d1 = e1 - Complex::new(ek[c] - ek[v1], R::ZERO) - ig;
                let t1 = din[(c, v1)] / d1;
                for &v2 in v_idx {
                    let d2 = e2 - Complex::new(ek[c] - ek[v2], R::ZERO) - ig;
                    sum -= dout[(v2, c)] * gk[(v1, v2)] * t1 / d2;
                }
            }
        }
    }
    sum * inv_nk
}

/// Lorentzian broadening profile (normalized to unit area in cm^-1).
#[inline]
fn lorentzian<R: MolecularReal>(dx: R, fwhm: R) -> R {
    let g = R::constant(0.5) * fwhm;
    (g / R::constant(PI)) / (dx * dx + g * g)
}

/// `k . r` in turns for a fractional wavevector and a lattice vector.
fn turns<R: MolecularReal>(k: [f64; 3], r: [i32; 3]) -> R {
    let k = k.map(R::constant);
    let r = r.map(|n| R::constant(f64::from(n)));
    k[0] * r[0] + k[1] * r[1] + k[2] * r[2]
}

/// End-to-end Double-Resonance Raman calculation for a periodic `NAO-AE` crystal!
pub fn double_resonance_raman<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &DoubleResonanceRequest,
) -> Result<DoubleResonanceResult<R>> {
    problem.require_periodic("double-resonance Raman")?;
    if request.laser_energies_ev.is_empty() {
        return Err(invalid("laser_energies_ev must be non-empty"));
    }
    for d in 0..3 {
        if request.dense_kmesh[d] == 0 || request.q_mesh[d] == 0 {
            return Err(invalid("dense_kmesh and q_mesh entries must be positive"));
        }
        if request.dense_kmesh[d] % request.q_mesh[d] != 0 {
            return Err(invalid(format!(
                "q_mesh[{}]={} must evenly divide dense_kmesh[{}]={}",
                d, request.q_mesh[d], d, request.dense_kmesh[d]
            )));
        }
    }

    // 1. Solve primitive-cell ground state (for Fermi level and point fields)
    let mut prim_prob = problem.clone();
    prim_prob.options.symmetry = false;
    let (prim_out, prim_held) = solve_filed::<R>(ctx, &prim_prob, false)?;
    if !prim_out.converged {
        return Err(invalid(
            "primitive-cell SCF for double-resonance Raman did not converge",
        ));
    }
    let fermi_ha = R::constant(prim_out.fermi);

    // 2. Build NAO real-space tight-binding interpolator on `coarse_kmesh`
    let (coarse_basis, coarse_solid, prim_state) = match prim_held {
        Held::Collinear {
            basis,
            solid: _,
            state,
        } => {
            let cell = Cell::new(problem.cell)?;
            let geometry = Geometry::new(
                problem.numbers.clone(),
                problem.positions.clone(),
                problem.cell,
                [false; 3],
                LengthUnit::Bohr,
            )?;
            let level = basis
                .atomic_grid
                .ok_or_else(|| invalid("double-resonance Raman requires NAO-AE basis"))?;
            let levels = problem
                .numbers
                .iter()
                .map(|&z| Level::preset(level, z))
                .collect::<Result<Vec<_>>>()?;
            let kpts = lattice::mesh_unreduced(request.coarse_kmesh, [false; 3])?;
            let solid = Solid::<R>::with_kpoints(
                ctx,
                &basis,
                &cell,
                (&problem.numbers, &geometry.charges()),
                &problem.positions,
                &levels,
                kpts,
            )?;
            (basis, solid, state)
        }
        _ => {
            return Err(mandacaru_math::Error::Unsupported(
                "double-resonance Raman requires a collinear semilocal NAO-AE DFT state".into(),
            ))
        }
    };
    let coarse_raw = coarse_solid.ao_fock_overlap_momentum(&prim_state)?;
    let coarse_kfracs: Vec<[f64; 3]> = coarse_solid.kpoints.iter().map(|kp| kp.fraction).collect();
    let interp = NaoTightBindingInterpolator::from_coarse_mesh(
        request.coarse_kmesh,
        problem.cell,
        &coarse_kfracs,
        &coarse_raw,
    )?;
    drop(coarse_basis);
    drop(coarse_solid);
    drop(prim_state);

    // 3. Single-pass supercell finite-displacement phonons + real-space AO-EPC!
    let ph_req = PhononDispersionRequest {
        supercell: request.supercell,
        displacement: request.displacement,
        supercell_kmesh: request.supercell_kmesh,
        impose_asr: true,
        masses_amu: None,
        extract_epc: true,
        directions: request.displacement_directions.clone(),
    };
    let (phonon_model, epc_opt) = phonon_dispersion_and_epc_in::<R, R>(ctx, problem, &ph_req)?;
    let epc = epc_opt.expect("extract_epc = true");

    // 4. Interpolate electronic states on the dense Brillouin-zone k-mesh
    let [nk0, nk1, nk2] = request.dense_kmesh;
    let n_k = nk0 * nk1 * nk2;
    let k_list: Vec<[f64; 3]> = (0..nk0)
        .flat_map(|i| {
            (0..nk1).flat_map(move |j| {
                (0..nk2).map(move |k| {
                    [
                        i as f64 / nk0 as f64,
                        j as f64 / nk1 as f64,
                        k as f64 / nk2 as f64,
                    ]
                })
            })
        })
        .collect();
    let bloch_k: Vec<BlochKData<R>> = k_list
        .par_iter()
        .map(|&kf| interp.evaluate_k(kf))
        .collect::<Result<Vec<_>>>()?;

    // Select active bands within `band_window_ev` of Fermi level (always including at least
    // highest occupied and lowest unoccupied band, e.g., pi and pi* in graphene!).
    let m_prim = interp.m;
    let electrons: R = ordered_sum(problem.numbers.iter().map(|&z| R::constant(f64::from(z))));
    let n_occ_half = ((electrons - R::constant(problem.options.charge)) * R::constant(0.5))
        .round()
        .report() as usize;
    let win_ha = R::constant(request.band_window_ev) / R::constant(HA_TO_EV);
    let mut active_bands: Vec<usize> = (0..m_prim)
        .filter(|&b| {
            let min_dist = bloch_k
                .iter()
                .map(|bk| (bk.energies[b] - fermi_ha).abs())
                .fold(R::constant(f64::INFINITY), |a, b| if b < a { b } else { a });
            min_dist <= win_ha
        })
        .collect();
    if n_occ_half > 0 && !active_bands.contains(&(n_occ_half - 1)) {
        active_bands.push(n_occ_half - 1);
    }
    if n_occ_half < m_prim && !active_bands.contains(&n_occ_half) {
        active_bands.push(n_occ_half);
    }
    active_bands.sort_unstable();
    let nb = active_bands.len();
    let v_idx: Vec<usize> = (0..nb).filter(|&i| active_bands[i] < n_occ_half).collect();
    let c_idx: Vec<usize> = (0..nb).filter(|&i| active_bands[i] >= n_occ_half).collect();
    if v_idx.is_empty() || c_idx.is_empty() {
        return Err(invalid(
            "active band window contains no valence or no conduction bands",
        ));
    }

    // Normalize light polarizations and precompute polarized band-frame dipole matrices
    let norm_vec = |v: [f64; 3]| -> [R; 3] {
        let v = v.map(R::constant);
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            .sqrt()
            .larger(R::constant(1e-12));
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let pin = norm_vec(request.pol_in);
    let pout = norm_vec(request.pol_out);
    let e_k: Vec<Vec<R>> = bloch_k
        .iter()
        .map(|bk| active_bands.iter().map(|&b| bk.energies[b]).collect())
        .collect();
    let d_in: Vec<DMatrix<Complex<R>>> = bloch_k
        .iter()
        .map(|bk| {
            DMatrix::from_fn(nb, nb, |i, j| {
                let (bi, bj) = (active_bands[i], active_bands[j]);
                bk.p_band[0][(bi, bj)] * pin[0]
                    + bk.p_band[1][(bi, bj)] * pin[1]
                    + bk.p_band[2][(bi, bj)] * pin[2]
            })
        })
        .collect();
    let d_out: Vec<DMatrix<Complex<R>>> = bloch_k
        .iter()
        .map(|bk| {
            DMatrix::from_fn(nb, nb, |i, j| {
                let (bi, bj) = (active_bands[i], active_bands[j]);
                bk.p_band[0][(bi, bj)] * pout[0]
                    + bk.p_band[1][(bi, bj)] * pout[1]
                    + bk.p_band[2][(bi, bj)] * pout[2]
            })
        })
        .collect();

    // Prepare Raman shift grid and output spectra per laser energy
    let (r_min, r_max, r_n) = request.raman_grid;
    let (r_min, r_max) = (R::constant(r_min), R::constant(r_max));
    let raman_shift_cm1: Vec<R> = if r_n <= 1 {
        vec![r_min]
    } else {
        (0..r_n)
            .map(|i| {
                r_min + (r_max - r_min) * R::constant(i as f64) / R::constant((r_n - 1) as f64)
            })
            .collect()
    };
    let n_lasers = request.laser_energies_ev.len();
    let laser_ha: Vec<R> = request
        .laser_energies_ev
        .iter()
        .map(|&e| R::constant(e) / R::constant(HA_TO_EV))
        .collect();
    let gamma_ha = R::constant(request.electronic_broadening_ev) / R::constant(HA_TO_EV);
    let fwhm = R::constant(request.raman_fwhm_cm1);
    let min_w_ha = R::constant(request.min_phonon_cm1) / R::constant(HA_TO_CM1);
    let temperature = R::constant(request.temperature_k);
    let ha_to_cm1 = R::constant(HA_TO_CM1);
    // The window of shifts a mode can broaden into.
    let margin = R::constant(5.0) * fwhm;
    let n_modes = 3 * epc.n_prim;
    let cell_obj = Cell::new(problem.cell)?;

    let mut int_1st = vec![vec![R::ZERO; r_n]; n_lasers];
    let mut int_def = vec![vec![R::ZERO; r_n]; n_lasers];
    let mut int_2ph = vec![vec![R::ZERO; r_n]; n_lasers];

    // 5. First-order resonant Raman at q = 0 (3rd-order KHD -> graphene G band!)
    let (gamma_ha_freqs, gamma_vecs) = phonon_model.dynamical_matrix([0.0, 0.0, 0.0])?;
    let gamma_phonons_cm1: Vec<R> = gamma_ha_freqs.iter().map(|&w| w * ha_to_cm1).collect();
    if request.include_first_order {
        let cart_gamma: Vec<Vec<DMatrix<Complex<R>>>> = (0..n_k)
            .into_par_iter()
            .map(|ik| {
                let mut per_ka = Vec::with_capacity(n_modes);
                for kappa in 0..epc.n_prim {
                    for alpha in 0..3 {
                        per_ka.push(cartesian_epc_matrix(
                            &epc,
                            &bloch_k[ik],
                            &bloch_k[ik],
                            [0.0, 0.0, 0.0],
                            kappa,
                            alpha,
                            &active_bands,
                        ));
                    }
                }
                per_ka
            })
            .collect();
        for nu in 0..n_modes {
            let w_ha = gamma_ha_freqs[nu];
            if w_ha < min_w_ha {
                continue;
            }
            let w_cm1 = w_ha * ha_to_cm1;
            let bose = bose_stokes(w_ha, temperature);
            let eig = gamma_vecs.column(nu);
            let g_k: Vec<DMatrix<Complex<R>>> = (0..n_k)
                .map(|ik| mode_epc_matrix(&cart_gamma[ik], &phonon_model.masses_amu, w_ha, &eig))
                .collect();
            for il in 0..n_lasers {
                let amp = khd_first_order_amplitude(
                    laser_ha[il],
                    gamma_ha,
                    w_ha,
                    &v_idx,
                    &c_idx,
                    &e_k,
                    &d_in,
                    &d_out,
                    &g_k,
                );
                let strength = bose * amp.norm_sqr();
                for (ir, &rs) in raman_shift_cm1.iter().enumerate() {
                    int_1st[il][ir] += strength * lorentzian(rs - w_cm1, fwhm);
                }
            }
        }
    }

    // 6. Double-Resonance Raman over the phonon momentum mesh q_mesh!
    let [nq0, nq1, nq2] = request.q_mesh;
    let n_q = nq0 * nq1 * nq2;
    let step0 = nk0 / nq0;
    let step1 = nk1 / nq1;
    let step2 = nk2 / nq2;
    let inv_nq = R::ONE / R::constant(n_q as f64);
    let q_indices: Vec<[usize; 3]> = (0..nq0)
        .flat_map(|i| (0..nq1).flat_map(move |j| (0..nq2).map(move |k| [i, j, k])))
        .collect();

    let has_defect = !matches!(request.defect, DefectModel::None);
    if request.include_two_phonon || has_defect {
        #[allow(clippy::type_complexity)]
        let per_q_results: Result<Vec<(Vec<Vec<R>>, Vec<Vec<R>>)>> = q_indices
            .par_iter()
            .map(|&[iq0, iq1, iq2]| {
                ctx.check_cancelled()?;
                let q_frac = [
                    iq0 as f64 / nq0 as f64,
                    iq1 as f64 / nq1 as f64,
                    iq2 as f64 / nq2 as f64,
                ];
                let mq_frac = [-q_frac[0], -q_frac[1], -q_frac[2]];
                let (w_q, v_q) = phonon_model.dynamical_matrix(q_frac)?;
                let (w_mq, v_mq) = phonon_model.dynamical_matrix(mq_frac)?;

                // Precompute k -> k+q and k -> k-q index maps on the dense k-mesh
                let s0 = iq0 * step0;
                let s1 = iq1 * step1;
                let s2 = iq2 * step2;
                let mut k_plus = vec![0usize; n_k];
                let mut k_minus = vec![0usize; n_k];
                for i0 in 0..nk0 {
                    for i1 in 0..nk1 {
                        for i2 in 0..nk2 {
                            let ik = (i0 * nk1 + i1) * nk2 + i2;
                            let p0 = (i0 + s0) % nk0;
                            let p1 = (i1 + s1) % nk1;
                            let p2 = (i2 + s2) % nk2;
                            k_plus[ik] = (p0 * nk1 + p1) * nk2 + p2;
                            let m0 = (i0 + nk0 - s0) % nk0;
                            let m1 = (i1 + nk1 - s1) % nk1;
                            let m2 = (i2 + nk2 - s2) % nk2;
                            k_minus[ik] = (m0 * nk1 + m1) * nk2 + m2;
                        }
                    }
                }

                // Precompute Cartesian EPC matrices g^{kappa,alpha}(k, +q) and g^{kappa,alpha}(k, -q)
                // once for this q-point!
                let mut cart_pq: Vec<Vec<DMatrix<Complex<R>>>> = Vec::with_capacity(n_k);
                let mut cart_mq: Vec<Vec<DMatrix<Complex<R>>>> = Vec::with_capacity(n_k);
                for ik in 0..n_k {
                    let mut pq_k = Vec::with_capacity(n_modes);
                    let mut mq_k = Vec::with_capacity(n_modes);
                    for kappa in 0..epc.n_prim {
                        for alpha in 0..3 {
                            pq_k.push(cartesian_epc_matrix(
                                &epc,
                                &bloch_k[ik],
                                &bloch_k[k_plus[ik]],
                                q_frac,
                                kappa,
                                alpha,
                                &active_bands,
                            ));
                            mq_k.push(cartesian_epc_matrix(
                                &epc,
                                &bloch_k[ik],
                                &bloch_k[k_minus[ik]],
                                mq_frac,
                                kappa,
                                alpha,
                                &active_bands,
                            ));
                        }
                    }
                    cart_pq.push(pq_k);
                    cart_mq.push(mq_k);
                }

                // Mode-resolved EPC matrices g^nu(k, +q) and g^mu(k, -q)
                let mut g_pq: Vec<Vec<DMatrix<Complex<R>>>> = Vec::with_capacity(n_modes);
                let mut g_mq: Vec<Vec<DMatrix<Complex<R>>>> = Vec::with_capacity(n_modes);
                for nu in 0..n_modes {
                    let eq = v_q.column(nu);
                    let emq = v_mq.column(nu);
                    g_pq.push(
                        (0..n_k)
                            .map(|ik| {
                                mode_epc_matrix(
                                    &cart_pq[ik],
                                    &phonon_model.masses_amu,
                                    w_q[nu],
                                    &eq,
                                )
                            })
                            .collect(),
                    );
                    g_mq.push(
                        (0..n_k)
                            .map(|ik| {
                                mode_epc_matrix(
                                    &cart_mq[ik],
                                    &phonon_model.masses_amu,
                                    w_mq[nu],
                                    &emq,
                                )
                            })
                            .collect(),
                    );
                }

                let mut local_def = vec![vec![R::ZERO; r_n]; n_lasers];
                let mut local_2ph = vec![vec![R::ZERO; r_n]; n_lasers];

                // A. Two-phonon DR Raman: pairs (nu at +q, mu at -q)
                if request.include_two_phonon {
                    for nu in 0..n_modes {
                        let w1 = w_q[nu];
                        if w1 < min_w_ha {
                            continue;
                        }
                        let b1 = bose_stokes(w1, temperature);
                        let g1_kmq: Vec<DMatrix<Complex<R>>> =
                            (0..n_k).map(|ik| g_pq[nu][k_minus[ik]].clone()).collect();
                        for mu in 0..n_modes {
                            let w2 = w_mq[mu];
                            if w2 < min_w_ha {
                                continue;
                            }
                            let b2 = bose_stokes(w2, temperature);
                            let shift_cm1 = (w1 + w2) * ha_to_cm1;
                            if shift_cm1 < r_min - margin || shift_cm1 > r_max + margin {
                                continue;
                            }
                            let g2_kq: Vec<DMatrix<Complex<R>>> =
                                (0..n_k).map(|ik| g_mq[mu][k_plus[ik]].clone()).collect();
                            for il in 0..n_lasers {
                                let amp = khd_fourth_order_amplitude(
                                    laser_ha[il],
                                    gamma_ha,
                                    w1,
                                    w2,
                                    &v_idx,
                                    &c_idx,
                                    &e_k,
                                    &d_in,
                                    &d_out,
                                    &k_plus,
                                    &k_minus,
                                    &g_pq[nu],
                                    &g2_kq,
                                    &g_mq[mu],
                                    &g1_kmq,
                                );
                                // Factor 0.5 accounts for symmetric (+q, -q) double counting
                                let weight = R::constant(0.5) * inv_nq * b1 * b2 * amp.norm_sqr();
                                for (ir, &rs) in raman_shift_cm1.iter().enumerate() {
                                    local_2ph[il][ir] += weight * lorentzian(rs - shift_cm1, fwhm);
                                }
                            }
                        }
                    }
                }

                // B. One-phonon defect-assisted DR Raman (phonon nu at +q, elastic defect at -q)
                if has_defect {
                    let q_cart: [R; 3] = std::array::from_fn(|x| {
                        let qf = q_frac.map(|v| {
                            let v = R::constant(v);
                            if v > R::constant(0.5) {
                                v - R::ONE
                            } else {
                                v
                            }
                        });
                        qf[0] * R::constant(cell_obj.b[0][x])
                            + qf[1] * R::constant(cell_obj.b[1][x])
                            + qf[2] * R::constant(cell_obj.b[2][x])
                    });
                    let q_norm =
                        (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2])
                            .sqrt();
                    let v_def_k: Vec<DMatrix<Complex<R>>> = (0..n_k)
                        .map(|ik| {
                            defect_matrix(
                                &request.defect,
                                &epc.function_atom,
                                &bloch_k[ik],
                                &bloch_k[k_minus[ik]],
                                q_norm,
                                &active_bands,
                            )
                        })
                        .collect();
                    let v_def_kq: Vec<DMatrix<Complex<R>>> =
                        (0..n_k).map(|ik| v_def_k[k_plus[ik]].clone()).collect();
                    for nu in 0..n_modes {
                        let w1 = w_q[nu];
                        if w1 < min_w_ha {
                            continue;
                        }
                        let shift_cm1 = w1 * ha_to_cm1;
                        if shift_cm1 < r_min - margin || shift_cm1 > r_max + margin {
                            continue;
                        }
                        let b1 = bose_stokes(w1, temperature);
                        let g1_kmq: Vec<DMatrix<Complex<R>>> =
                            (0..n_k).map(|ik| g_pq[nu][k_minus[ik]].clone()).collect();
                        for il in 0..n_lasers {
                            let amp = khd_fourth_order_amplitude(
                                laser_ha[il],
                                gamma_ha,
                                w1,
                                R::ZERO,
                                &v_idx,
                                &c_idx,
                                &e_k,
                                &d_in,
                                &d_out,
                                &k_plus,
                                &k_minus,
                                &g_pq[nu],
                                &v_def_kq,
                                &v_def_k,
                                &g1_kmq,
                            );
                            let weight = inv_nq * b1 * amp.norm_sqr();
                            for (ir, &rs) in raman_shift_cm1.iter().enumerate() {
                                local_def[il][ir] += weight * lorentzian(rs - shift_cm1, fwhm);
                            }
                        }
                    }
                }

                Ok((local_def, local_2ph))
            })
            .collect();

        for (ld, l2) in per_q_results? {
            for il in 0..n_lasers {
                for ir in 0..r_n {
                    int_def[il][ir] += ld[il][ir];
                    int_2ph[il][ir] += l2[il][ir];
                }
            }
        }
    }

    let spectra: Vec<DoubleResonanceSpectrum<R>> = (0..n_lasers)
        .map(|il| {
            let total: Vec<R> = (0..r_n)
                .map(|ir| int_1st[il][ir] + int_def[il][ir] + int_2ph[il][ir])
                .collect();
            DoubleResonanceSpectrum {
                laser_energy_ev: request.laser_energies_ev[il],
                raman_shift_cm1: raman_shift_cm1.clone(),
                intensity_first_order: int_1st[il].clone(),
                intensity_defect: int_def[il].clone(),
                intensity_two_phonon: int_2ph[il].clone(),
                intensity_total: total,
            }
        })
        .collect();

    Ok(DoubleResonanceResult {
        fermi_ev: fermi_ha * R::constant(HA_TO_EV),
        dense_kmesh: request.dense_kmesh,
        q_mesh: request.q_mesh,
        supercell: request.supercell,
        gamma_phonons_cm1,
        spectra,
        phonon_model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact algebraic verification: arbitrary random Bloch phase gauges
    /// `C_n(k) -> e^{i theta_n(k)} C_n(k)` MUST leave the 4th-order KHD Raman intensity `|K|^2`
    /// invariant to machine precision (`< 1e-13`)!
    #[test]
    fn khd_fourth_order_amplitude_is_strictly_bloch_gauge_invariant() {
        let nk = 4;
        let nb = 2; // 1 valence (0), 1 conduction (1)
        let e_k: Vec<Vec<f64>> = (0..nk)
            .map(|i| vec![-0.05 - 0.01 * i as f64, 0.05 + 0.012 * i as f64])
            .collect();
        let k_plus: Vec<usize> = (0..nk).map(|i| (i + 1) % nk).collect();
        let k_minus: Vec<usize> = (0..nk).map(|i| (i + nk - 1) % nk).collect();

        let mk = |seed: f64| -> DMatrix<Complex<f64>> {
            DMatrix::from_fn(nb, nb, |r, c| {
                Complex::new(
                    (seed + 1.3 * r as f64 + 0.7 * c as f64).sin(),
                    (seed * 0.5 + 0.9 * r as f64 - 1.1 * c as f64).cos(),
                )
            })
        };
        let d_in: Vec<_> = (0..nk).map(|i| mk(1.0 + i as f64)).collect();
        let d_out: Vec<_> = (0..nk).map(|i| mk(2.5 + i as f64)).collect();
        let g1_k: Vec<_> = (0..nk).map(|i| mk(4.0 + i as f64)).collect();
        let g2_k: Vec<_> = (0..nk).map(|i| mk(7.0 + i as f64)).collect();
        let g2_kq: Vec<_> = (0..nk).map(|i| g2_k[k_plus[i]].clone()).collect();
        let g1_kmq: Vec<_> = (0..nk).map(|i| g1_k[k_minus[i]].clone()).collect();

        let amp_raw = khd_fourth_order_amplitude(
            0.09,
            0.005,
            0.006,
            0.007,
            &[0],
            &[1],
            &e_k,
            &d_in,
            &d_out,
            &k_plus,
            &k_minus,
            &g1_k,
            &g2_kq,
            &g2_k,
            &g1_kmq,
        );

        // Apply arbitrary band- and k-dependent gauge phases U(k) = diag(e^{i theta_{n,k}})
        let phases: Vec<Vec<Complex<f64>>> = (0..nk)
            .map(|i| {
                (0..nb)
                    .map(|b| {
                        let th = 0.73 * (i as f64 + 1.0) + 1.91 * (b as f64 + 1.0);
                        Complex::new(th.cos(), th.sin())
                    })
                    .collect()
            })
            .collect();
        let rot = |mat: &DMatrix<Complex<f64>>, k_left: usize, k_right: usize| {
            DMatrix::from_fn(nb, nb, |r, c| {
                phases[k_left][r].conj() * mat[(r, c)] * phases[k_right][c]
            })
        };
        let d_in_g: Vec<_> = (0..nk).map(|i| rot(&d_in[i], i, i)).collect();
        let d_out_g: Vec<_> = (0..nk).map(|i| rot(&d_out[i], i, i)).collect();
        let g1_k_g: Vec<_> = (0..nk).map(|i| rot(&g1_k[i], k_plus[i], i)).collect();
        let g2_k_g: Vec<_> = (0..nk).map(|i| rot(&g2_k[i], k_minus[i], i)).collect();
        let g2_kq_g: Vec<_> = (0..nk).map(|i| g2_k_g[k_plus[i]].clone()).collect();
        let g1_kmq_g: Vec<_> = (0..nk).map(|i| g1_k_g[k_minus[i]].clone()).collect();

        let amp_gauged = khd_fourth_order_amplitude(
            0.09,
            0.005,
            0.006,
            0.007,
            &[0],
            &[1],
            &e_k,
            &d_in_g,
            &d_out_g,
            &k_plus,
            &k_minus,
            &g1_k_g,
            &g2_kq_g,
            &g2_k_g,
            &g1_kmq_g,
        );
        assert!(
            (amp_raw - amp_gauged).norm() < 1e-13 * amp_raw.norm().max(1.0),
            "4th-order KHD amplitude violated Bloch gauge invariance: raw={amp_raw:?}, gauged={amp_gauged:?}"
        );
    }
}
