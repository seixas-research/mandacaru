//! PAW X-ray Absorption Spectroscopy (XAS / XANES) using core-hole and half-core-hole setups.
//!
//! Within the PAW formalism, the core state $\phi_c^a(\mathbf{r})$ is strictly localized inside
//! the augmentation sphere of the absorbing atom $a$. The dipole transition matrix element to an
//! unoccupied Kohn-Sham state $\psi_{n\mathbf{k}\sigma}$ reduces to a one-center projector sum:
//!
//! ```text
//! <psi_{nk,sigma} | r_alpha | phi_c^a> = sum_i <psi~_{nk,sigma} | p~_i^a> <phi_i^a | r_alpha | phi_c^a>
//! ```
//!
//! where $\langle \phi_i^a | r_\alpha | \phi_c^a \rangle$ separates into the radial dipole integral
//! $\int u_i^a(r)\, r\, u_c^a(r)\, dr$ over the augmentation sphere (beyond it the partial-wave
//! expansion is not the wavefunction, and some stored waves grow without bound) and the angular
//! factor of the projector's harmonic.

use crate::{
    bloch_mesh::{MeshIndex, Sampler},
    invalid,
    real::PeriodicReal,
    setup::remainder::projector_columns,
};
use mandacaru_math::{archive::Scalar, storage::Precision, Real, Result, C64};
use mandacaru_paw::{
    generate::core_hole::CoreHole,
    multipole::{gaunt_grid, harmonic},
    record::PawDataset,
};
use num_complex::Complex;
use serde_json::json;
use std::f64::consts::PI;

const HA_TO_EV: f64 = 27.211_386_245_988;

/// Spectral broadening scheme for XAS / XANES cross-sections.
#[derive(Clone, Debug)]
pub enum Broadening {
    /// Constant-width Gaussian broadening (FWHM in Hartree).
    Gaussian { fwhm: f64 },
    /// Constant-width Lorentzian broadening (FWHM in Hartree).
    Lorentzian { fwhm: f64 },
    /// Energy-dependent Lorentzian broadening: constant `fwhm_0` up to `e_onset`,
    /// linearly ramped to `fwhm_max` at `e_ramp_end`, and constant `fwhm_max` above. Both bounds
    /// are photon energies; one left `None` is placed by the spectrum itself
    /// ([`Broadening::resolved`]): `e_onset` at the first dipole-allowed transition (after the
    /// onset shift), `e_ramp_end` [`DEFAULT_RAMP_HA`] above `e_onset`.
    LorentzianRamp {
        fwhm_0: f64,
        fwhm_max: f64,
        e_onset: Option<f64>,
        e_ramp_end: Option<f64>,
    },
}

/// The width in energy of a ramp whose end is not given: 20 eV.
pub const DEFAULT_RAMP_HA: f64 = 20.0 / HA_TO_EV;

impl Broadening {
    /// This broadening with the ramp bounds left `None` placed at `onset`, the photon energy of
    /// the first dipole-allowed transition: the bounds of the ramp are absolute photon energies
    /// (hundreds of eV at a K edge), so fixed defaults would put the whole spectrum past the
    /// ramp.
    pub fn resolved(&self, onset: f64) -> Self {
        match *self {
            Self::LorentzianRamp {
                fwhm_0,
                fwhm_max,
                e_onset,
                e_ramp_end,
            } => {
                let start = e_onset.unwrap_or(onset);
                Self::LorentzianRamp {
                    fwhm_0,
                    fwhm_max,
                    e_onset: Some(start),
                    e_ramp_end: Some(e_ramp_end.unwrap_or(start + DEFAULT_RAMP_HA)),
                }
            }
            ref other => other.clone(),
        }
    }

    /// Evaluate normalized broadening profile at detuning `de = omega - e_trans` and transition
    /// energy `e_trans`, in the scalar `R` of the spectrum (the widths are float64 inputs, rounded
    /// once).
    pub fn profile<R: Real>(&self, de: R, e_trans: R) -> R {
        let (half, pi) = (R::constant(0.5), R::constant(PI));
        match *self {
            Self::Gaussian { fwhm } => {
                let sigma =
                    R::constant(fwhm) / R::constant(2.0 * (2.0 * std::f64::consts::LN_2).sqrt());
                let t = de / sigma;
                (-half * (t * t)).exp() / (sigma * R::constant((2.0 * PI).sqrt()))
            }
            Self::Lorentzian { fwhm } => {
                let gamma = half * R::constant(fwhm);
                (gamma / pi) / (de * de + gamma * gamma)
            }
            Self::LorentzianRamp {
                fwhm_0,
                fwhm_max,
                e_onset,
                e_ramp_end,
            } => {
                let (e_onset, e_ramp_end) = (
                    R::constant(e_onset.unwrap_or(f64::NEG_INFINITY)),
                    R::constant(e_ramp_end.unwrap_or(f64::NEG_INFINITY)),
                );
                let (fwhm_0, fwhm_max) = (R::constant(fwhm_0), R::constant(fwhm_max));
                let fwhm = if e_trans <= e_onset || e_ramp_end <= e_onset {
                    fwhm_0
                } else if e_trans >= e_ramp_end {
                    fwhm_max
                } else {
                    let t = (e_trans - e_onset) / (e_ramp_end - e_onset);
                    fwhm_0 + t * (fwhm_max - fwhm_0)
                };
                let gamma = half * fwhm;
                (gamma / pi) / (de * de + gamma * gamma)
            }
        }
    }
}

/// Request parameters for PAW XAS / XANES calculation.
#[derive(Clone, Debug)]
pub struct XasRequest {
    /// Index of the absorbing atom in `setup.centers`.
    pub absorbing_atom: usize,
    /// Core-hole specification (`hch1s`, `fch1s`, `xch1s`, `hch2p`, ...).
    pub core_hole: CoreHole,
    /// Photon energy grid (Hartree) on which to broaden the spectrum.
    pub energies_ha: Vec<f64>,
    /// Spectral broadening scheme.
    pub broadening: Broadening,
    /// Optional $\Delta\text{SCF}$ onset energy $E_{\text{XCH/FCH}} - E_{\text{GS}}$ (Hartree).
    /// When provided, the first dipole-allowed unoccupied transition is shifted to `dscf_onset_ha`.
    pub dscf_onset_ha: Option<f64>,
    /// Optional unit polarization vector `[ex, ey, ez]` for projected cross-section $\sigma_{\mathbf{e}}$.
    pub polarization: Option<[f64; 3]>,
}

/// One raw dipole transition `(spin, k, band)` contributing to the XAS stick spectrum.
#[derive(Clone, Debug)]
pub struct XasTransition {
    pub spin: usize,
    pub k_index: usize,
    pub band: usize,
    pub energy_ha: f64,
    pub unoccupied_weight: f64,
    pub osc_x: f64,
    pub osc_y: f64,
    pub osc_z: f64,
    pub osc_iso: f64,
    /// The strength along the request's polarization `e`, `sum_mc |e . <f|r|c, m_c>|^2` (zero
    /// without one): the cross terms of the amplitudes make it differ from `sum_a e_a^2 osc_a`
    /// wherever the dipole tensor of the transition is not diagonal in the lab frame.
    pub osc_pol: f64,
}

/// Output of a PAW XAS / XANES calculation.
#[derive(Clone, Debug)]
pub struct XasResult {
    pub absorbing_atom: usize,
    pub element: String,
    pub core_hole: CoreHole,
    pub core_energy_ha: f64,
    pub lumo_ha: f64,
    pub dscf_onset_ha: Option<f64>,
    pub energy_shift_ha: f64,
    pub energies_ha: Vec<f64>,
    pub sigma_x: Vec<f64>,
    pub sigma_y: Vec<f64>,
    pub sigma_z: Vec<f64>,
    pub sigma_iso: Vec<f64>,
    pub sigma_pol: Option<Vec<f64>>,
    pub transitions: Vec<XasTransition>,
    /// What the calculation ran with that the request did not name: a core hole the dataset was
    /// not generated with (the spectrum is that of the dataset's own hole).
    pub warnings: Vec<String>,
    /// The scalar the run was computed in: float32 for a float32 crystal (the values above are
    /// this type's, carried to `f64`, the one place they leave it), else float64.
    pub precision: Precision,
}

impl XasResult {
    /// Format `[XAS / XANES]` text report (energies in eV).
    pub fn to_txt(&self) -> String {
        let mut out = String::from("[XAS / XANES]\n");
        out.push_str(&format!(
            "absorbing_atom: {} ({})\ncore_hole: {} (n={}, l={}, hole={:.2}, xch={})\n",
            self.absorbing_atom,
            self.element,
            self.core_hole.label,
            self.core_hole.n_core(),
            self.core_hole.l_core(),
            self.core_hole.hole,
            self.core_hole.xch,
        ));
        out.push_str(&format!(
            "core_eigenvalue_ev: {:.4}\nlumo_ev: {:.4}\n",
            self.core_energy_ha * HA_TO_EV,
            self.lumo_ha * HA_TO_EV,
        ));
        if let Some(dscf) = self.dscf_onset_ha {
            out.push_str(&format!("dscf_onset_ev: {:.4}\n", dscf * HA_TO_EV));
        }
        out.push_str(&format!(
            "energy_shift_ev: {:.4}\ntransitions: {}\n",
            self.energy_shift_ha * HA_TO_EV,
            self.transitions.len()
        ));
        for warning in &self.warnings {
            out.push_str(&format!("warning: {warning}\n"));
        }
        out.push_str("spin  k   band    Energy(eV)    osc_x      osc_y      osc_z    osc_iso\n");
        let mut top: Vec<&XasTransition> = self.transitions.iter().collect();
        top.sort_by(|a, b| a.energy_ha.total_cmp(&b.energy_ha));
        for tr in top.into_iter().take(20) {
            out.push_str(&format!(
                "{:>4} {:>3} {:>5} {:>13.4} {:>10.5} {:>10.5} {:>10.5} {:>10.5}\n",
                tr.spin,
                tr.k_index,
                tr.band,
                tr.energy_ha * HA_TO_EV,
                tr.osc_x,
                tr.osc_y,
                tr.osc_z,
                tr.osc_iso,
            ));
        }
        out
    }

    /// Export broadened XAS spectrum as CSV (energy in eV).
    pub fn to_csv(&self) -> String {
        let mut out = String::from("energy_ev,sigma_x,sigma_y,sigma_z,sigma_iso\n");
        for i in 0..self.energies_ha.len() {
            out.push_str(&format!(
                "{:.6},{:.8e},{:.8e},{:.8e},{:.8e}\n",
                self.energies_ha[i] * HA_TO_EV,
                self.sigma_x[i],
                self.sigma_y[i],
                self.sigma_z[i],
                self.sigma_iso[i],
            ));
        }
        out
    }

    /// Export raw stick spectrum as CSV (energy in eV).
    pub fn sticks_csv(&self) -> String {
        let mut out =
            String::from("spin,k_index,band,energy_ev,unocc_weight,osc_x,osc_y,osc_z,osc_iso\n");
        for tr in &self.transitions {
            out.push_str(&format!(
                "{},{},{},{:.6},{:.6},{:.8e},{:.8e},{:.8e},{:.8e}\n",
                tr.spin,
                tr.k_index,
                tr.band,
                tr.energy_ha * HA_TO_EV,
                tr.unoccupied_weight,
                tr.osc_x,
                tr.osc_y,
                tr.osc_z,
                tr.osc_iso,
            ));
        }
        out
    }

    /// Export broadened and stick XAS spectra as JSON.
    pub fn to_json(&self) -> Result<String> {
        let payload = json!({
            "absorbing_atom": self.absorbing_atom,
            "element": self.element,
            "core_hole": self.core_hole.label,
            "core_energy_ev": self.core_energy_ha * HA_TO_EV,
            "dscf_onset_ev": self.dscf_onset_ha.map(|v| v * HA_TO_EV),
            "energies_ev": self.energies_ha.iter().map(|e| e * HA_TO_EV).collect::<Vec<_>>(),
            "sigma_x": self.sigma_x,
            "sigma_y": self.sigma_y,
            "sigma_z": self.sigma_z,
            "sigma_iso": self.sigma_iso,
            "sigma_pol": self.sigma_pol,
            "sticks": self.transitions.iter().map(|t| json!({
                "spin": t.spin,
                "k_index": t.k_index,
                "band": t.band,
                "energy_ev": t.energy_ha * HA_TO_EV,
                "osc_x": t.osc_x,
                "osc_y": t.osc_y,
                "osc_z": t.osc_z,
                "osc_iso": t.osc_iso,
            })).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| invalid(format!("failed to serialize XAS JSON: {e}")))
    }
}

/// Trapezoidal radial integral $\int u_1(r) r u_2(r) dr$ on the PAW radial grid, over the
/// augmentation sphere of radius `r_cut` only.
///
/// The one-center term of the transition element belongs inside the sphere: beyond `r_cut` the
/// partial-wave expansion is not the wavefunction. The stored all-electron partial waves are
/// normalized only there, and some (the scattering references at negative energy) grow without
/// bound past it, so the integral stops two nodes past `r_cut`, as every other one-center
/// consumer does ([`mandacaru_paw::momentum::one_center_gradient`]).
pub fn radial_dipole_integral(r: &[f64], u_1: &[f64], u_2: &[f64], r_cut: f64) -> f64 {
    let inside = r.partition_point(|&x| x <= r_cut) + 2;
    let n = r.len().min(u_1.len()).min(u_2.len()).min(inside);
    if n < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..(n - 1) {
        let dr = r[i + 1] - r[i];
        let f0 = u_1[i] * r[i] * u_2[i];
        let f1 = u_1[i + 1] * r[i + 1] * u_2[i + 1];
        sum += 0.5 * (f0 + f1) * dr;
    }
    sum
}

/// Precompute $\langle \phi_i^a | r_\alpha | \phi_c^a \rangle$ for every projector `i` on `absorbing_atom`
/// and every `(m_c, alpha)` pair (`alpha in 0..3` for `x, y, z`).
///
/// The projectors of a periodic setup carry complex Condon-Shortley harmonics `Y_l^m`
/// ([`crate::setup::spheres::Projector`]); the dipole operator and the core state are taken in
/// real harmonics `S_lm`, so the angular factor is `int conj(Y_{l_i m_i}) S_{1 a} S_{l_c m_c}`.
/// (Until 2026-12-14 it was the real Gaunt coefficient, which reads the projector's order `m` as
/// a real harmonic: the x and y strengths were then those of `m = +1` and `m = -1`, and every
/// polarization off the z axis was wrong, while the isotropic and z strengths were not.)
///
/// Returns `[m_c_idx][proj_local_idx][alpha]`.
fn core_dipole_table(
    dataset: &PawDataset,
    atom_projectors: &[(usize, usize, i32, usize)], // (global_col, l, m, radial_index)
    requested: &CoreHole,
) -> Result<(f64, Vec<Vec<[C64; 3]>>, Option<String>)> {
    let (n_core, l_core, hole) = (requested.n_core(), requested.l_core(), requested.hole);
    let core_states = dataset.core_states.as_ref().ok_or_else(|| {
        invalid("PAW dataset carries no core_states; use a format-3 dataset or generate_core_hole")
    })?;
    let core = core_states
        .iter()
        .find(|s| s.n == n_core && s.l == l_core)
        .ok_or_else(|| {
            invalid(format!(
                "PAW dataset for {} has no core state (n={n_core}, l={l_core})",
                dataset.symbol
            ))
        })?;
    // The dataset records the electrons left in the subshell: a core-hole dataset of the requested
    // hole has `2 (2 l + 1) - hole` of them, a ground-state one the full shell. A request for a
    // hole the dataset was not generated with runs as the dataset's own calculation (the
    // transition-potential spectrum it was built for), and the result says so.
    let full = 2.0 * (2.0 * f64::from(l_core) + 1.0);
    let expected = full - hole;
    // A format 4 record names the hole it was generated with, so the kinds the occupation cannot
    // tell apart (the full and the excited-electron hole, fch and xch) are told apart; a format
    // 3 record is read by the occupation of the subshell, as before.
    let mismatch = match dataset.core_hole.as_deref() {
        Some(recorded) => (recorded != requested.label).then(|| {
            format!(
                "the PAW dataset for {} was generated with the core hole {recorded:?}, not the \
                 requested {:?} (generate_core_hole_paw), so the spectrum is that of the \
                 dataset's own hole",
                dataset.symbol, requested.label
            )
        }),
        None => ((core.occupation - expected).abs() > 1e-6).then(|| {
            format!(
                "the PAW dataset for {} holds {} electrons in its n={n_core}, l={l_core} core \
                 state, and a core hole of {hole} on a shell of {full} leaves {expected}: it was \
                 not generated with this core hole (generate_core_hole_paw), so the spectrum is \
                 that of the dataset's own hole (the full and the excited-electron holes, fch and \
                 xch, leave the same occupation and are not told apart in a format 3 record)",
                dataset.symbol, core.occupation
            )
        }),
    };
    let r = dataset.r.as_slice();
    let u_c = core.orbital.as_slice();
    let grid = gaunt_grid()?;
    let norm_r = (4.0 * PI / 3.0).sqrt();
    let angular = |m_dir: i32, l_i: usize, m_i: i32, m_c: i32| -> C64 {
        grid.0
            .iter()
            .zip(&grid.1)
            .map(|(&direction, &w)| {
                harmonic(l_i, m_i, direction, false).conj()
                    * harmonic(1, m_dir, direction, true)
                    * harmonic(l_core as usize, m_c, direction, true)
                    * w
            })
            .sum()
    };
    // Real p-harmonic mapping in `mandacaru_math::angular::cartesian(1, m, dir)`:
    // m = +1 -> x, m = -1 -> y, m = 0 -> z.
    let dir_m = [1i32, -1i32, 0i32];

    let l_c_i = l_core as i32;
    let mut table = Vec::with_capacity((2 * l_core + 1) as usize);
    for m_c in -l_c_i..=l_c_i {
        let mut per_proj = Vec::with_capacity(atom_projectors.len());
        for &(_, l_i, m_i, rad_idx) in atom_projectors {
            let mut xyz = [C64::default(); 3];
            if (l_i as i32 - l_c_i).abs() == 1 {
                if let Some(ch) = dataset.channels.get(&(l_i as u32)) {
                    if let Some(u_i) = ch.ae_waves.get(rad_idx) {
                        let rad = radial_dipole_integral(r, u_i.as_slice(), u_c, ch.r_cut);
                        for (alpha, &m_dir) in dir_m.iter().enumerate() {
                            xyz[alpha] = angular(m_dir, l_i, m_i, m_c) * (rad * norm_r);
                        }
                    }
                }
            }
            per_proj.push(xyz);
        }
        table.push(per_proj);
    }
    Ok((core.energy, table, mismatch))
}

/// Evaluate PAW XAS / XANES cross-section on a converged periodic/box DFT state, in the scalar
/// of the crystal's precision: a float32 crystal runs the amplitudes, the oscillator strengths
/// and the broadened sums in float32, and only the spectrum (the report) is `f64`.
pub fn xas<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &XasRequest,
) -> Result<XasResult>
where
    Complex<R>: Scalar,
{
    if request.energies_ha.is_empty() {
        return Err(invalid("XAS calculation requires a nonempty energy grid"));
    }
    {
        let read = sampler;
        xas_in(read, mesh, request)
    }
}

fn xas_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &XasRequest,
) -> Result<XasResult>
where
    Complex<R>: Scalar,
{
    let setup = sampler.setup;
    let crystal = sampler.crystal;
    let fermi = sampler.state.fermi;
    let n_atoms = setup.centers.len();
    if request.absorbing_atom >= n_atoms {
        return Err(invalid(format!(
            "absorbing_atom={} out of range (crystal has {n_atoms} atoms)",
            request.absorbing_atom
        )));
    }
    if crystal.spinor {
        return Err(invalid(
            "PAW XAS currently supports spin-unpolarized and collinear spin-polarized states",
        ));
    }

    let species_idx = setup.atoms_species[request.absorbing_atom];
    let dataset = &setup.datasets[species_idx];
    let owners: Vec<usize> = setup.projectors.iter().map(|p| p.atom).collect();
    let cols = projector_columns(&owners, request.absorbing_atom);
    let atom_projectors: Vec<(usize, usize, i32, usize)> = cols
        .iter()
        .map(|&col| {
            let p = &setup.projectors[col];
            (col, p.l, p.m, p.index)
        })
        .collect();

    let (core_energy_ha, dipole_table, mismatch) =
        core_dipole_table(dataset, &atom_projectors, &request.core_hole)?;
    // The dipole table is a one-center property of the dataset (float64 geometry): rounded once.
    let dipole_table: Vec<Vec<[Complex<R>; 3]>> = dipole_table
        .iter()
        .map(|per_proj| {
            per_proj
                .iter()
                .map(|xyz| xyz.map(|d| Complex::new(R::constant(d.re), R::constant(d.im))))
                .collect()
        })
        .collect();
    let core_energy: R = R::constant(core_energy_ha);

    let spins = crystal.spins;
    let degeneracy = crystal.degeneracy();
    let total_bands = crystal.bands();
    let all_bands: Vec<usize> = (0..total_bands).collect();
    let frames = sampler.frames(mesh, &vec![all_bands; spins], |_, _| Ok(()))?;
    let nk = mesh.points();
    let weight_k = R::constant(1.0 / nk as f64);
    let width = R::constant(1e-4);
    let degeneracy = R::constant(degeneracy);
    let polarization = request.polarization.map(|pol| {
        let norm = (pol[0] * pol[0] + pol[1] * pol[1] + pol[2] * pol[2])
            .sqrt()
            .max(1e-12);
        [pol[0] / norm, pol[1] / norm, pol[2] / norm].map(R::constant)
    });
    // The occupation fraction below which a band is no final state, and the strength below which
    // a transition is not dipole-allowed: the float64 values held above the rounding of the type.
    let unocc_floor: R = mandacaru_math::raised_tolerance(1e-6, 8);
    let allowed_floor: R = mandacaru_math::raised_tolerance(1e-10, 8);
    let clamp = R::constant(60.0);

    // Locate LUMO and collect raw stick transitions.
    let mut lumo: Option<R> = None;
    let mut sticks: Vec<Stick<R>> = Vec::new();
    let mut first_allowed: Option<R> = None;

    for (s, channel) in frames.iter().enumerate() {
        for (k_idx, frame) in channel.iter().enumerate() {
            let evals = frame.energies.as_slice();
            let proj = &frame.projections;

            for b in 0..total_bands {
                let e_b = evals[b];
                // Unoccupied fraction per spin orbital from converged Fermi level.
                let mut arg = (fermi - e_b) / width;
                if arg < -clamp {
                    arg = -clamp;
                } else if arg > clamp {
                    arg = clamp;
                }
                let unocc = R::ONE / (R::ONE + arg.exp());
                if unocc <= unocc_floor {
                    continue;
                }
                if lumo.is_none_or(|l| e_b < l) {
                    lumo = Some(e_b);
                }

                // Sum |<psi_{nk,s}| r_alpha | phi_{c, m_c}>|^2 over the core magnetic sublevels
                // m_c: every one of them is filled, so each is an initial state of the absorption.
                let mut osc = [R::ZERO; 3];
                let mut osc_pol = R::ZERO;
                for mc_table in &dipole_table {
                    let mut amp = [Complex::new(R::ZERO, R::ZERO); 3];
                    for (local_i, &(col, _, _, _)) in atom_projectors.iter().enumerate() {
                        let c_proj = proj[(b, col)];
                        let d_xyz = mc_table[local_i];
                        for alpha in 0..3 {
                            amp[alpha] += c_proj * d_xyz[alpha];
                        }
                    }
                    for alpha in 0..3 {
                        osc[alpha] += amp[alpha].norm_sqr();
                    }
                    if let Some(e) = polarization {
                        osc_pol += (amp[0] * e[0] + amp[1] * e[1] + amp[2] * e[2]).norm_sqr();
                    }
                }
                let energy = e_b - core_energy;
                let osc_iso = (osc[0] + osc[1] + osc[2]) / R::constant(3.0);
                let prefactor = degeneracy * weight_k * unocc;
                let strength = [prefactor * osc[0], prefactor * osc[1], prefactor * osc[2]];
                let oi = prefactor * osc_iso;
                if oi > allowed_floor && first_allowed.is_none_or(|f| energy < f) {
                    first_allowed = Some(energy);
                }
                sticks.push(Stick {
                    spin: s,
                    k_index: k_idx,
                    band: b,
                    energy,
                    unoccupied_weight: unocc,
                    strength,
                    iso: oi,
                    pol: prefactor * osc_pol,
                });
            }
        }
    }

    let energy_shift = match (request.dscf_onset_ha, first_allowed) {
        (Some(onset), Some(first)) => R::constant(onset) - first,
        _ => R::ZERO,
    };
    for tr in &mut sticks {
        tr.energy += energy_shift;
    }
    let onset = first_allowed.map_or(R::ZERO, |first| first + energy_shift);
    let broadening = request.broadening.resolved(onset.report());

    let n_e = request.energies_ha.len();
    let omegas: Vec<R> = request
        .energies_ha
        .iter()
        .map(|w| R::constant(*w))
        .collect();
    let mut sigma = vec![[R::ZERO; 5]; n_e];
    let radiation = R::constant(4.0 * PI * PI / 137.035_999_084);

    for tr in &sticks {
        let positive = if tr.energy > R::ZERO {
            tr.energy
        } else {
            R::ZERO
        };
        let pre = radiation * positive;
        for (acc, &omega) in sigma.iter_mut().zip(&omegas) {
            let prof = broadening.profile(omega - tr.energy, tr.energy);
            let factor = pre * prof;
            acc[0] += factor * tr.strength[0];
            acc[1] += factor * tr.strength[1];
            acc[2] += factor * tr.strength[2];
            acc[3] += factor * tr.iso;
            acc[4] += factor * tr.pol;
        }
    }

    // The sums leave the scalar here: the spectrum is the report.
    let column = |i: usize| -> Vec<f64> { sigma.iter().map(|row| row[i].report()).collect() };
    let sigma_pol = polarization.map(|_| column(4));
    let transitions = sticks
        .iter()
        .map(|t| XasTransition {
            spin: t.spin,
            k_index: t.k_index,
            band: t.band,
            energy_ha: t.energy.report(),
            unoccupied_weight: t.unoccupied_weight.report(),
            osc_x: t.strength[0].report(),
            osc_y: t.strength[1].report(),
            osc_z: t.strength[2].report(),
            osc_iso: t.iso.report(),
            osc_pol: t.pol.report(),
        })
        .collect();

    Ok(XasResult {
        absorbing_atom: request.absorbing_atom,
        element: dataset.symbol.clone(),
        core_hole: request.core_hole.clone(),
        core_energy_ha,
        lumo_ha: lumo.map_or(f64::INFINITY, Real::report),
        dscf_onset_ha: request.dscf_onset_ha,
        energy_shift_ha: energy_shift.report(),
        energies_ha: request.energies_ha.clone(),
        sigma_x: column(0),
        sigma_y: column(1),
        sigma_z: column(2),
        sigma_iso: column(3),
        sigma_pol,
        transitions,
        warnings: mismatch.into_iter().collect(),
        precision: R::PRECISION,
    })
}

/// Apply the optional $\Delta\text{SCF}$ onset shift and broaden raw XAS stick transitions into
/// a full [`XasResult`]. Shared between PAW, molecular `NAO`, and periodic `NAO` XAS so
/// every backend produces identical spectra, units, and `[XAS / XANES]` log output.
#[allow(clippy::too_many_arguments)]
pub fn assemble_xas_result(
    request: &XasRequest,
    element: String,
    core_energy_ha: f64,
    lumo_ha: f64,
    mut transitions: Vec<XasTransition>,
    warnings: Vec<String>,
    precision: Precision,
) -> XasResult {
    let allowed_floor = 1e-8;
    let first_allowed = transitions
        .iter()
        .filter(|t| t.osc_iso > allowed_floor)
        .map(|t| t.energy_ha)
        .reduce(f64::min);
    let energy_shift = match (request.dscf_onset_ha, first_allowed) {
        (Some(onset), Some(first)) => onset - first,
        _ => 0.0,
    };
    for tr in &mut transitions {
        tr.energy_ha += energy_shift;
    }
    let onset = first_allowed.map_or(0.0, |first| first + energy_shift);
    let broadening = request.broadening.resolved(onset);

    let n_e = request.energies_ha.len();
    let mut sigma_x = vec![0.0; n_e];
    let mut sigma_y = vec![0.0; n_e];
    let mut sigma_z = vec![0.0; n_e];
    let mut sigma_iso = vec![0.0; n_e];
    let mut sigma_pol_vec = request.polarization.map(|_| vec![0.0; n_e]);
    let radiation = 4.0 * PI * PI / 137.035_999_084;

    for tr in &transitions {
        let positive = tr.energy_ha.max(0.0);
        let pre = radiation * positive;
        for (i, &omega) in request.energies_ha.iter().enumerate() {
            let prof = broadening.profile(omega - tr.energy_ha, tr.energy_ha);
            let factor = pre * prof;
            sigma_x[i] += factor * tr.osc_x;
            sigma_y[i] += factor * tr.osc_y;
            sigma_z[i] += factor * tr.osc_z;
            sigma_iso[i] += factor * tr.osc_iso;
            if let Some(sp) = sigma_pol_vec.as_mut() {
                sp[i] += factor * tr.osc_pol;
            }
        }
    }

    XasResult {
        absorbing_atom: request.absorbing_atom,
        element,
        core_hole: request.core_hole.clone(),
        core_energy_ha,
        lumo_ha,
        dscf_onset_ha: request.dscf_onset_ha,
        energy_shift_ha: energy_shift,
        energies_ha: request.energies_ha.clone(),
        sigma_x,
        sigma_y,
        sigma_z,
        sigma_iso,
        sigma_pol: sigma_pol_vec,
        transitions,
        warnings,
        precision,
    }
}

/// One dipole transition of the run, in the scalar of the crystal (reported as an
/// [`XasTransition`]).
struct Stick<R> {
    spin: usize,
    k_index: usize,
    band: usize,
    energy: R,
    unoccupied_weight: R,
    strength: [R; 3],
    iso: R,
    pol: R,
}
