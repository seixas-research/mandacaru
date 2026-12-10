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
//! $\int u_i^a(r)\, r\, u_c^a(r)\, dr$ and the real spherical-harmonic Gaunt coefficient.

use crate::{
    bloch_mesh::{MeshIndex, Sampler},
    invalid,
    setup::remainder::projector_columns,
};
use mandacaru_math::{Result, C64};
use mandacaru_paw::{
    generate::core_hole::CoreHole,
    multipole::{gaunt, gaunt_grid},
    record::PawDataset,
};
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
    /// GPAW-style energy-dependent Lorentzian broadening: constant `fwhm_0` up to `e_onset`,
    /// linearly ramped to `fwhm_max` at `e_ramp_end`, and constant `fwhm_max` above.
    GpawRamp {
        fwhm_0: f64,
        fwhm_max: f64,
        e_onset: f64,
        e_ramp_end: f64,
    },
}

impl Broadening {
    /// Evaluate normalized broadening profile at detuning `de = omega - e_trans` and transition energy `e_trans`.
    fn profile(&self, de: f64, e_trans: f64) -> f64 {
        match *self {
            Self::Gaussian { fwhm } => {
                let sigma = fwhm / (2.0 * (2.0 * std::f64::consts::LN_2).sqrt());
                (-0.5 * (de / sigma).powi(2)).exp() / (sigma * (2.0 * PI).sqrt())
            }
            Self::Lorentzian { fwhm } => {
                let gamma = 0.5 * fwhm;
                (gamma / PI) / (de * de + gamma * gamma)
            }
            Self::GpawRamp {
                fwhm_0,
                fwhm_max,
                e_onset,
                e_ramp_end,
            } => {
                let fwhm = if e_trans <= e_onset || e_ramp_end <= e_onset {
                    fwhm_0
                } else if e_trans >= e_ramp_end {
                    fwhm_max
                } else {
                    let t = (e_trans - e_onset) / (e_ramp_end - e_onset);
                    fwhm_0 + t * (fwhm_max - fwhm_0)
                };
                let gamma = 0.5 * fwhm;
                (gamma / PI) / (de * de + gamma * gamma)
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

/// Trapezoidal radial integral $\int u_1(r) r u_2(r) dr$ on the PAW radial grid.
fn radial_dipole_integral(r: &[f64], u_1: &[f64], u_2: &[f64]) -> f64 {
    let n = r.len().min(u_1.len()).min(u_2.len());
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
/// Returns `[m_c_idx][proj_local_idx][alpha]`.
fn core_dipole_table(
    dataset: &PawDataset,
    atom_projectors: &[(usize, usize, i32, usize)], // (global_col, l, m, radial_index)
    n_core: u32,
    l_core: u32,
) -> Result<(f64, Vec<Vec<[f64; 3]>>)> {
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
    let r = dataset.r.as_slice();
    let u_c = core.orbital.as_slice();
    let grid = gaunt_grid()?;
    let norm_r = (4.0 * PI / 3.0).sqrt();
    // Real p-harmonic mapping in `mandacaru_math::angular::cartesian(1, m, dir)`:
    // m = +1 -> x, m = -1 -> y, m = 0 -> z.
    let dir_m = [1i32, -1i32, 0i32];

    let l_c_i = l_core as i32;
    let mut table = Vec::with_capacity((2 * l_core + 1) as usize);
    for m_c in -l_c_i..=l_c_i {
        let mut per_proj = Vec::with_capacity(atom_projectors.len());
        for &(_, l_i, m_i, rad_idx) in atom_projectors {
            let mut xyz = [0.0f64; 3];
            if (l_i as i32 - l_c_i).abs() == 1 {
                if let Some(ch) = dataset.channels.get(&(l_i as u32)) {
                    if let Some(u_i) = ch.ae_waves.get(rad_idx) {
                        let rad = radial_dipole_integral(r, u_i.as_slice(), u_c);
                        for (alpha, &m_dir) in dir_m.iter().enumerate() {
                            let ang =
                                gaunt([1, l_i, l_core as usize], [m_dir, m_i, m_c], true, &grid).re
                                    * norm_r;
                            xyz[alpha] = rad * ang;
                        }
                    }
                }
            }
            per_proj.push(xyz);
        }
        table.push(per_proj);
    }
    Ok((core.energy, table))
}

/// Evaluate PAW XAS / XANES cross-section on a converged periodic/box DFT state.
pub fn xas(sampler: &Sampler<'_>, mesh: &MeshIndex, request: &XasRequest) -> Result<XasResult> {
    if request.energies_ha.is_empty() {
        return Err(invalid("XAS calculation requires a nonempty energy grid"));
    }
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

    let (core_energy_ha, dipole_table) = core_dipole_table(
        dataset,
        &atom_projectors,
        request.core_hole.n_core(),
        request.core_hole.l_core(),
    )?;

    let spins = crystal.spins;
    let degeneracy = crystal.degeneracy();
    let total_bands = crystal.bands();
    let all_bands: Vec<usize> = (0..total_bands).collect();
    let frames = sampler.frames(mesh, &vec![all_bands; spins], |_, _| Ok(()))?;
    let nk = mesh.points();
    let weight_k = 1.0 / nk as f64;
    let width = 1e-4f64;

    // Locate LUMO and collect raw stick transitions.
    let mut lumo_ha = f64::INFINITY;
    let mut raw_transitions = Vec::new();
    let mut first_allowed_ha = f64::INFINITY;

    for (s, channel) in frames.iter().enumerate() {
        for (k_idx, frame) in channel.iter().enumerate() {
            let evals = frame.energies.as_slice();
            let proj = &frame.projections;

            for b in 0..total_bands {
                let e_b = evals[b];
                // Unoccupied fraction per spin orbital from converged Fermi level.
                let arg = ((fermi - e_b) / width).clamp(-60.0, 60.0);
                let unocc = 1.0 / (1.0 + arg.exp());
                if unocc <= 1e-6 {
                    continue;
                }
                if e_b < lumo_ha {
                    lumo_ha = e_b;
                }

                // Sum |<psi_{nk,s}| r_alpha | phi_{c, m_c}>|^2 over core magnetic sublevels m_c
                // (divided by number of core m_c sublevels for initial-state averaging).
                let n_mc = dipole_table.len() as f64;
                let mut osc = [0.0f64; 3];
                for mc_table in &dipole_table {
                    let mut amp = [C64::default(); 3];
                    for (local_i, &(col, _, _, _)) in atom_projectors.iter().enumerate() {
                        let c_proj = proj[(b, col)];
                        let d_xyz = mc_table[local_i];
                        for alpha in 0..3 {
                            amp[alpha] += c_proj * d_xyz[alpha];
                        }
                    }
                    for alpha in 0..3 {
                        osc[alpha] += amp[alpha].norm_sqr() / n_mc;
                    }
                }
                let e_trans = e_b - core_energy_ha;
                let osc_iso = (osc[0] + osc[1] + osc[2]) / 3.0;
                let prefactor = degeneracy * weight_k * unocc;
                let (ox, oy, oz, oi) = (
                    prefactor * osc[0],
                    prefactor * osc[1],
                    prefactor * osc[2],
                    prefactor * osc_iso,
                );
                if oi > 1e-10 && e_trans < first_allowed_ha {
                    first_allowed_ha = e_trans;
                }
                raw_transitions.push(XasTransition {
                    spin: s,
                    k_index: k_idx,
                    band: b,
                    energy_ha: e_trans,
                    unoccupied_weight: unocc,
                    osc_x: ox,
                    osc_y: oy,
                    osc_z: oz,
                    osc_iso: oi,
                });
            }
        }
    }

    let energy_shift_ha = match request.dscf_onset_ha {
        Some(onset) if first_allowed_ha.is_finite() => onset - first_allowed_ha,
        _ => 0.0,
    };
    for tr in &mut raw_transitions {
        tr.energy_ha += energy_shift_ha;
    }

    let n_e = request.energies_ha.len();
    let mut sigma_x = vec![0.0f64; n_e];
    let mut sigma_y = vec![0.0f64; n_e];
    let mut sigma_z = vec![0.0f64; n_e];
    let mut sigma_iso = vec![0.0f64; n_e];

    for tr in &raw_transitions {
        let pre = 4.0 * PI * PI / 137.035_999_084 * tr.energy_ha.max(0.0);
        for (ei, &omega) in request.energies_ha.iter().enumerate() {
            let prof = request
                .broadening
                .profile(omega - tr.energy_ha, tr.energy_ha);
            let factor = pre * prof;
            sigma_x[ei] += factor * tr.osc_x;
            sigma_y[ei] += factor * tr.osc_y;
            sigma_z[ei] += factor * tr.osc_z;
            sigma_iso[ei] += factor * tr.osc_iso;
        }
    }

    let sigma_pol = request.polarization.map(|pol| {
        let norm = (pol[0] * pol[0] + pol[1] * pol[1] + pol[2] * pol[2])
            .sqrt()
            .max(1e-12);
        let e = [pol[0] / norm, pol[1] / norm, pol[2] / norm];
        (0..n_e)
            .map(|i| e[0] * e[0] * sigma_x[i] + e[1] * e[1] * sigma_y[i] + e[2] * e[2] * sigma_z[i])
            .collect()
    });

    Ok(XasResult {
        absorbing_atom: request.absorbing_atom,
        element: dataset.symbol.clone(),
        core_hole: request.core_hole.clone(),
        core_energy_ha,
        lumo_ha,
        dscf_onset_ha: request.dscf_onset_ha,
        energy_shift_ha,
        energies_ha: request.energies_ha.clone(),
        sigma_x,
        sigma_y,
        sigma_z,
        sigma_iso,
        sigma_pol,
        transitions: raw_transitions,
    })
}
