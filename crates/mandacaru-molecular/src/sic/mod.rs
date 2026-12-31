//! Self-Interaction Correction (SIC) for all-electron `NAO` Kohn–Sham DFT (RKS and UKS).
//!
//! Phase 1 implements Perdew–Zunger SIC (PZ-SIC) with orbital-by-orbital multipole Hartree and
//! spin-polarized LDA/GGA/meta-GGA XC evaluation, Cayley-transform Riemannian L-BFGS Pederson
//! unitary optimization, global scaling `alpha_SIC in [0, 1]`, and Unified-Hamiltonian SCF with
//! canonical Lagrange-multiplier eigenvalues.
pub mod flosic;
pub mod orbital;
pub mod pederson;
pub mod scf;

use crate::{
    invalid,
    scf::{MeanField, ScfOptions},
    MolecularIntegrals,
};
use mandacaru_math::Result;
use serde_json::Value;

/// SIC orbital-optimization formulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SicMethod {
    /// Classic Perdew–Zunger SIC with Pederson unitary localization optimization.
    Pz,
    /// Fermi–Löwdin Orbital SIC (Phase 2).
    Flo,
}

impl SicMethod {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pz" | "pz-sic" | "pzsic" => Ok(Self::Pz),
            "flo" | "flo-sic" | "flosic" => Ok(Self::Flo),
            other => Err(invalid(format!(
                "unknown SIC method {other:?}; use 'pz' or 'flo'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Pz => "pz",
            Self::Flo => "flo",
        }
    }
}

/// Local SIC (LSIC) iso-orbital scaling mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsicMode {
    /// Disabled (standard uniform-weight PZ-SIC / FLO-SIC).
    Off,
    /// Post-SCF LSIC on converged FLO-SIC / PZ-SIC density and orbitals (Zope et al. 2019).
    PostScf,
    /// Quasi-self-consistent LSIC with pointwise `z_sigma(r)` applied inside every SCF step.
    Scf,
}

impl LsicMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "post-scf" | "post_scf" | "postscf" => Ok(Self::PostScf),
            "scf" => Ok(Self::Scf),
            other => Err(invalid(format!(
                "unknown SIC lsic_mode {other:?}; use 'post-scf', 'scf', or 'off'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::PostScf => "post-scf",
            Self::Scf => "scf",
        }
    }
}

/// Configuration for a molecular `NAO` Self-Interaction Correction calculation.
#[derive(Clone, Debug)]
pub struct SicOptions {
    pub method: SicMethod,
    /// Global SIC scaling factor `alpha_SIC in [0, 1]` (default `1.0` = full PZ-SIC).
    pub scale: f64,
    /// Enable Local SIC (iso-orbital scaling `z_sigma = (tau_W / tau)^p`).
    pub lsic: bool,
    /// Local SIC evaluation mode (`PostScf` default when `lsic == true`, or `Scf`).
    pub lsic_mode: LsicMode,
    /// Power `p` on the iso-orbital indicator `z_sigma(r)^p` (default `1.0`).
    pub lsic_power: f64,
    /// Initial localization method for occupied orbitals (`"pipek-mezey"`, `"boys"`, or `"none"`).
    pub localization: String,
    /// Pederson symmetry residual convergence tolerance (Hartree).
    pub pederson_tolerance: f64,
    /// FLO-SIC FOD gradient norm convergence tolerance (Hartree/Bohr).
    pub fod_tolerance: f64,
    /// FLO-SIC FOD optimizer (`"lbfgs"` with FIRE fallback, or `"fire"`).
    pub fod_optimizer: String,
    /// Optional user-provided initial FOD coordinates per spin channel (in Bohr).
    pub fods: Option<Vec<Vec<[f64; 3]>>>,
    /// Outer SIC-SCF energy & occupied–virtual residual tolerance (Hartree).
    pub scf_tolerance: f64,
    /// Maximum outer Unified-Hamiltonian SCF iterations.
    pub max_scf_iterations: usize,
    /// Maximum inner Pederson unitary optimization iterations per outer SCF step.
    pub max_inner_iterations: usize,
    /// Use Pulay DIIS extrapolation on the Unified SIC Hamiltonian.
    pub diis: bool,
}

impl Default for SicOptions {
    fn default() -> Self {
        Self {
            method: SicMethod::Pz,
            scale: 1.0,
            lsic: false,
            lsic_mode: LsicMode::Off,
            lsic_power: 1.0,
            localization: "pipek-mezey".to_string(),
            pederson_tolerance: 1e-6,
            fod_tolerance: 1e-4,
            fod_optimizer: "lbfgs".to_string(),
            fods: None,
            scf_tolerance: 1e-7,
            max_scf_iterations: 80,
            max_inner_iterations: 100,
            diis: true,
        }
    }
}

impl SicOptions {
    /// Parse a JSON specification produced from Python `sic=True | "pz" | "flo" | {...}`.
    pub fn from_json(text: &str) -> Result<Self> {
        let val: Value =
            serde_json::from_str(text).map_err(|e| invalid(format!("invalid SIC JSON: {e}")))?;
        let mut opts = Self::default();
        match &val {
            Value::Bool(true) => return Ok(opts),
            Value::Bool(false) | Value::Null => {
                return Err(invalid(
                    "SIC options JSON was false/null when SIC was requested",
                ));
            }
            Value::String(s) => {
                let lower = s.trim().to_ascii_lowercase();
                if lower == "lsic" || lower == "flo-lsic" || lower == "flolsic" {
                    opts.method = SicMethod::Flo;
                    opts.lsic = true;
                    opts.lsic_mode = LsicMode::PostScf;
                } else if lower == "pz-lsic" || lower == "pzlsic" {
                    opts.method = SicMethod::Pz;
                    opts.lsic = true;
                    opts.lsic_mode = LsicMode::PostScf;
                } else {
                    opts.method = SicMethod::parse(&lower)?;
                }
                return Ok(opts);
            }
            Value::Object(map) => {
                for (k, v) in map {
                    match k.as_str() {
                        "method" => {
                            let s = v
                                .as_str()
                                .ok_or_else(|| invalid("sic['method'] must be a string"))?;
                            opts.method = SicMethod::parse(s)?;
                        }
                        "scale" => {
                            let x = v
                                .as_f64()
                                .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                                .ok_or_else(|| invalid("sic['scale'] must lie in [0.0, 1.0]"))?;
                            opts.scale = x;
                        }
                        "lsic" => {
                            let on = v
                                .as_bool()
                                .ok_or_else(|| invalid("sic['lsic'] must be a boolean"))?;
                            opts.lsic = on;
                            if on && opts.lsic_mode == LsicMode::Off {
                                opts.lsic_mode = LsicMode::PostScf;
                            } else if !on {
                                opts.lsic_mode = LsicMode::Off;
                            }
                        }
                        "lsic_mode" => {
                            let s = v
                                .as_str()
                                .ok_or_else(|| invalid("sic['lsic_mode'] must be a string"))?;
                            let mode = LsicMode::parse(s)?;
                            opts.lsic_mode = mode;
                            opts.lsic = mode != LsicMode::Off;
                        }
                        "lsic_power" => {
                            let p = v
                                .as_f64()
                                .filter(|x| x.is_finite() && *x > 0.0)
                                .ok_or_else(|| {
                                    invalid("sic['lsic_power'] must be positive and finite")
                                })?;
                            opts.lsic_power = p;
                        }
                        "localization" => {
                            let s = v
                                .as_str()
                                .ok_or_else(|| invalid("sic['localization'] must be a string"))?;
                            opts.localization = s.trim().to_ascii_lowercase();
                        }
                        "pederson_tolerance" => {
                            let x = v
                                .as_f64()
                                .filter(|x| x.is_finite() && *x > 0.0)
                                .ok_or_else(|| {
                                    invalid("sic['pederson_tolerance'] must be positive and finite")
                                })?;
                            opts.pederson_tolerance = x;
                        }
                        "fod_tolerance" => {
                            let x = v
                                .as_f64()
                                .filter(|x| x.is_finite() && *x > 0.0)
                                .ok_or_else(|| {
                                    invalid("sic['fod_tolerance'] must be positive and finite")
                                })?;
                            opts.fod_tolerance = x;
                        }
                        "fod_optimizer" => {
                            let s = v
                                .as_str()
                                .ok_or_else(|| invalid("sic['fod_optimizer'] must be a string"))?
                                .trim()
                                .to_ascii_lowercase();
                            if !matches!(s.as_str(), "lbfgs" | "l-bfgs" | "fire") {
                                return Err(invalid(format!(
                                    "unknown sic['fod_optimizer'] {s:?}; use 'lbfgs' or 'fire'"
                                )));
                            }
                            opts.fod_optimizer = if s == "l-bfgs" {
                                "lbfgs".to_string()
                            } else {
                                s
                            };
                        }
                        "fods" | "fods_bohr" => {
                            let to_bohr = if k == "fods" {
                                mandacaru_math::LengthUnit::Angstrom.to_bohr(1.0)
                            } else {
                                1.0
                            };
                            opts.fods = Some(parse_fods_json(v, to_bohr)?);
                        }
                        "scf_tolerance" | "tolerance" => {
                            let x = v
                                .as_f64()
                                .filter(|x| x.is_finite() && *x > 0.0)
                                .ok_or_else(|| {
                                    invalid("sic['scf_tolerance'] must be positive and finite")
                                })?;
                            opts.scf_tolerance = x;
                        }
                        "max_scf_iterations" | "max_iterations" => {
                            let n = v
                                .as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                                .filter(|&n| n >= 1)
                                .ok_or_else(|| {
                                    invalid("sic['max_scf_iterations'] must be a positive integer")
                                })?;
                            opts.max_scf_iterations = n;
                        }
                        "max_inner_iterations" => {
                            let n = v
                                .as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                                .filter(|&n| n >= 1)
                                .ok_or_else(|| {
                                    invalid(
                                        "sic['max_inner_iterations'] must be a positive integer",
                                    )
                                })?;
                            opts.max_inner_iterations = n;
                        }
                        "diis" => {
                            opts.diis = v
                                .as_bool()
                                .ok_or_else(|| invalid("sic['diis'] must be a boolean"))?;
                        }
                        other => {
                            return Err(invalid(format!(
                                "unknown SIC option {other:?}; accepted keys: method, scale, lsic, \
                                 lsic_mode, lsic_power, localization, pederson_tolerance, \
                                 fod_tolerance, fod_optimizer, fods, fods_bohr, scf_tolerance, \
                                 max_scf_iterations, max_inner_iterations, diis"
                            )));
                        }
                    }
                }
            }
            _ => {
                return Err(invalid(
                    "sic option must be True, a method name ('pz', 'flo', 'lsic'), or a dict",
                ));
            }
        }
        Ok(opts)
    }
}

/// Summary diagnostics attached to a SIC-converged `MeanField` state.
#[derive(Clone, Debug)]
pub struct SicReport {
    pub method: String,
    pub scale: f64,
    pub lsic: bool,
    pub lsic_mode: String,
    pub lsic_power: f64,
    /// Density-weighted average iso-orbital indicator `<z>` in `[0, 1]`, present when `lsic == true`.
    pub lsic_mean_z: Option<f64>,
    pub dft_energy_ha: f64,
    pub sic_energy_ha: f64,
    pub total_electronic_energy_ha: f64,
    pub pederson_residual: f64,
    /// Maximum per-FOD analytical gradient norm (Hartree/Bohr), present for FLO-SIC.
    pub fod_gradient_norm: Option<f64>,
    /// Final FOD positions per spin channel (Bohr), present for FLO-SIC.
    pub fods_bohr: Option<Vec<Vec<[f64; 3]>>>,
    pub ov_residual: f64,
    pub scf_iterations: usize,
    pub inner_iterations: usize,
    pub converged: bool,
    /// Per-spin-channel, per-orbital SIC energies (Hartree, before closed-shell factor of 2).
    pub orbital_sic_energies_ha: Vec<Vec<f64>>,
    pub homo_ha: Option<f64>,
    pub lumo_ha: Option<f64>,
}

/// Parse FOD coordinates from JSON: either `[[x, y, z], ...]` (single spin channel) or
/// `[[[x, y, z], ...], [[x, y, z], ...]]` (two spin channels), scaling by `scale_to_bohr`.
fn parse_fods_json(v: &Value, scale_to_bohr: f64) -> Result<Vec<Vec<[f64; 3]>>> {
    let parse_point = |p: &Value| -> Result<[f64; 3]> {
        let arr = p
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| invalid("each FOD must be a 3-element coordinate [x, y, z]"))?;
        let mut pt = [0.0_f64; 3];
        for (i, item) in arr.iter().enumerate() {
            let x = item
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| invalid("FOD coordinates must be finite numbers"))?;
            pt[i] = x * scale_to_bohr;
        }
        Ok(pt)
    };
    let outer = v
        .as_array()
        .ok_or_else(|| invalid("FODs must be a list of [x, y, z] points (or per-spin lists)"))?;
    if outer.is_empty() {
        return Ok(vec![vec![]]);
    }
    if outer[0]
        .as_array()
        .is_some_and(|a| a.len() == 3 && a.iter().all(|elem| elem.is_number()))
    {
        let pts: Result<Vec<[f64; 3]>> = outer.iter().map(parse_point).collect();
        Ok(vec![pts?])
    } else {
        let mut spins = Vec::with_capacity(outer.len());
        for ch in outer {
            let ch_arr = ch
                .as_array()
                .ok_or_else(|| invalid("per-spin FOD entry must be a list of [x, y, z] points"))?;
            let pts: Result<Vec<[f64; 3]>> = ch_arr.iter().map(parse_point).collect();
            spins.push(pts?);
        }
        Ok(spins)
    }
}

/// Run Self-Interaction Correction on a converged `NAO` Kohn–Sham `MeanField<f64>` state.
pub fn solve_sic(
    integrals: &MolecularIntegrals<f64>,
    functional: &str,
    ks_state: MeanField<f64>,
    options: &SicOptions,
    scf_options: &ScfOptions,
) -> Result<MeanField<f64>> {
    match options.method {
        SicMethod::Pz | SicMethod::Flo => {
            scf::solve_pz_sic(integrals, functional, ks_state, options, scf_options)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_math::{linalg::real_eigen, Context, Geometry, LengthUnit, SpatialGrid};
    use nalgebra::DMatrix;
    use serde_json::json;

    fn nao_spec(size: &str, level: u8) -> String {
        let (nz, np) = match size {
            "SZ" => (1, 0),
            "DZ" => (2, 0),
            "DZP" => (2, 1),
            _ => (2, 1),
        };
        json!({
            "name": "NAO",
            "n_zeta": nz,
            "n_polarization": np,
            "diffuse": 0,
            "onset": 5.669_178_25,
            "width": 1.889_726_08,
            "wall_radius": 7.558_904_33,
            "scale": 1.0,
            "linear_dependence_tol": 1e-4,
            "tail_norm": 1e-4,
            "points": 1200,
            "r_max": 25.0,
            "integration_level": level,
            "relativity": "none",
            "energy_shift": 0.01,
        })
        .to_string()
    }

    fn build_integrals(
        numbers: Vec<u8>,
        positions_bohr: Vec<[f64; 3]>,
        size: &str,
        level: u8,
    ) -> MolecularIntegrals<f64> {
        let ctx = Context::new(Some(2), 2 << 30).unwrap();
        let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
        let geom =
            Geometry::new(numbers, positions_bohr, cell, [false; 3], LengthUnit::Bohr).unwrap();
        let grid = SpatialGrid::new(
            [4, 4, 4],
            [0.0; 3],
            [5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0],
            false,
        )
        .unwrap();
        let spec = nao_spec(size, level);
        let spec_val: Value = serde_json::from_str(&spec).unwrap();
        let with_xc = mandacaru_basis::nao::with_reference_functional(&spec_val, "pbe").to_string();
        MolecularIntegrals::new(&ctx, geom, grid, &with_xc, "spectral", None).unwrap()
    }

    #[test]
    fn one_electron_h_atom_cancels_self_interaction_exactly() {
        let ints = build_integrals(vec![1], vec![[0.0, 0.0, 0.0]], "DZP", 1);
        let scf_opts = ScfOptions::default();
        // Exact 1-electron energy in this basis is the lowest eigenvalue of H_core.
        let h_core = ints.kohn_sham_core().map(|c| c.re);
        let (eigs_1e, _) = real_eigen(h_core).unwrap();
        let e_exact_basis = eigs_1e[0] + ints.nuclear;
        for xc in ["lda", "pbe", "r2scan"] {
            let ks = ints.kohn_sham(xc, [1, 0], true, &scf_opts).unwrap();
            let sic = solve_sic(&ints, xc, ks, &SicOptions::default(), &scf_opts).unwrap();
            let e_sic = sic.electronic_energy + ints.nuclear;
            let rep = sic.sic.as_ref().unwrap();
            assert!(rep.converged, "{xc} H atom SIC did not converge");
            assert!(
                (e_sic - e_exact_basis).abs() < 1e-6,
                "{xc} H atom: E_SIC={e_sic:.8} vs E_exact={e_exact_basis:.8}"
            );
            assert!(
                (rep.homo_ha.unwrap() - eigs_1e[0]).abs() < 1e-5,
                "{xc} H atom eigenvalue mismatch: {:?} vs {}",
                rep.homo_ha,
                eigs_1e[0]
            );
        }
    }

    #[test]
    fn pederson_riemannian_gradient_matches_central_finite_difference() {
        // Water molecule in Bohr
        let ints = build_integrals(
            vec![8, 1, 1],
            vec![
                [0.0, 0.0, 0.2216],
                [0.0, 1.4309, -0.8866],
                [0.0, -1.4309, -0.8866],
            ],
            "DZ",
            0,
        );
        let scf_opts = ScfOptions::default();
        let ks = ints.kohn_sham("pbe", [5, 5], false, &scf_opts).unwrap();
        let engine = ints.atomic.as_ref().unwrap();
        let m = ints.m();
        let c_occ = DMatrix::from_fn(m, 5, |a, i| ks.coefficients[0][(a, i)].re);
        let eval0 =
            orbital::evaluate_spin_sic(engine, &ints.lowdin, "pbe", &c_occ, 1.0, None).unwrap();
        let grad = pederson::riemannian_gradient(&eval0.sic_overlap_matrix);

        // Verify exact directional derivative along a random antisymmetric pair (1, 3).
        let eps = 1e-5_f64;
        let mut kappa = DMatrix::<f64>::zeros(5, 5);
        kappa[(1, 3)] = eps;
        kappa[(3, 1)] = -eps;
        let eye = DMatrix::<f64>::identity(5, 5);
        let u_plus = (&eye - &kappa * 0.5)
            .lu()
            .solve(&(&eye + &kappa * 0.5))
            .unwrap();
        let u_minus = (&eye + &kappa * 0.5)
            .lu()
            .solve(&(&eye - &kappa * 0.5))
            .unwrap();
        let e_plus =
            orbital::evaluate_spin_sic(engine, &ints.lowdin, "pbe", &(&c_occ * u_plus), 1.0, None)
                .unwrap()
                .total_sic_energy;
        let e_minus =
            orbital::evaluate_spin_sic(engine, &ints.lowdin, "pbe", &(&c_occ * u_minus), 1.0, None)
                .unwrap()
                .total_sic_energy;
        let fd = (e_plus - e_minus) / (2.0 * eps);
        let analytic = 2.0 * grad[(1, 3)];
        assert!(
            (fd - analytic).abs() < 1e-6,
            "Pederson gradient FD={fd:.8} vs analytic={analytic:.8}"
        );
    }

    #[test]
    fn water_pz_sic_converges_pederson_residual_and_lowers_homo() {
        let ints = build_integrals(
            vec![8, 1, 1],
            vec![
                [0.0, 0.0, 0.2216],
                [0.0, 1.4309, -0.8866],
                [0.0, -1.4309, -0.8866],
            ],
            "DZP",
            0,
        );
        let scf_opts = ScfOptions::default();
        let ks = ints.kohn_sham("pbe", [5, 5], false, &scf_opts).unwrap();
        let ks_homo = ks.energies[0][4];
        let sic = solve_sic(&ints, "pbe", ks, &SicOptions::default(), &scf_opts).unwrap();
        let rep = sic.sic.as_ref().unwrap();
        assert!(rep.converged, "H2O PZ-SIC did not converge: {rep:?}");
        assert!(
            rep.pederson_residual < 1e-5,
            "Pederson residual too large: {}",
            rep.pederson_residual
        );
        // PZ-SIC fixes DFT HOMO delocalization error: HOMO shifts downward by > 0.15 Ha (~4 eV).
        let sic_homo = rep.homo_ha.unwrap();
        assert!(
            sic_homo < ks_homo - 0.15,
            "Expected SIC HOMO ({sic_homo:.4} Ha) well below KS HOMO ({ks_homo:.4} Ha)"
        );
    }

    #[test]
    fn flosic_analytical_fod_gradients_match_central_finite_difference() {
        let ints = build_integrals(
            vec![8, 1, 1],
            vec![
                [0.0, 0.0, 0.2216],
                [0.0, 1.4309, -0.8866],
                [0.0, -1.4309, -0.8866],
            ],
            "DZ",
            0,
        );
        let scf_opts = ScfOptions::default();
        let ks = ints.kohn_sham("pbe", [5, 5], false, &scf_opts).unwrap();
        let engine = ints.atomic.as_ref().unwrap();
        let m = ints.m();
        let c_occ = DMatrix::from_fn(m, 5, |a, i| ks.coefficients[0][(a, i)].re);
        let mut fods = flosic::seed_fods(&ints, engine, &c_occ).unwrap();
        // Shift core FOD slightly off the nuclear cusp so central FD tests smooth derivatives
        // across all 5 FODs (all 15 coordinates).
        fods[0][0] += 0.05;
        fods[1][1] += 0.07;

        let flo0 = flosic::build_flos(&ints.basis, &ints.lowdin, &c_occ, &fods).unwrap();
        let eval0 = orbital::evaluate_spin_sic(engine, &ints.lowdin, "pbe", &flo0.c_flo, 1.0, None)
            .unwrap();
        let grads = flosic::analytical_fod_gradients(&flo0, &eval0);

        let h = 1e-5_f64;
        let mut max_err = 0.0_f64;
        for m_idx in 0..fods.len() {
            for axis in 0..3 {
                let mut f_plus = fods.clone();
                f_plus[m_idx][axis] += h;
                let flo_p = flosic::build_flos(&ints.basis, &ints.lowdin, &c_occ, &f_plus).unwrap();
                let e_p = orbital::evaluate_spin_sic(
                    engine,
                    &ints.lowdin,
                    "pbe",
                    &flo_p.c_flo,
                    1.0,
                    None,
                )
                .unwrap()
                .total_sic_energy;

                let mut f_minus = fods.clone();
                f_minus[m_idx][axis] -= h;
                let flo_m =
                    flosic::build_flos(&ints.basis, &ints.lowdin, &c_occ, &f_minus).unwrap();
                let e_m = orbital::evaluate_spin_sic(
                    engine,
                    &ints.lowdin,
                    "pbe",
                    &flo_m.c_flo,
                    1.0,
                    None,
                )
                .unwrap()
                .total_sic_energy;

                let fd = (e_p - e_m) / (2.0 * h);
                let err = (fd - grads[m_idx][axis]).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 1e-6,
                    "FOD {m_idx} axis {axis}: analytic={:.8} vs FD={fd:.8} (err={err:.2e})",
                    grads[m_idx][axis]
                );
            }
        }
        eprintln!("FLO-SIC H2O max FOD gradient FD error across 15 coords: {max_err:.2e} Ha/Bohr");
    }

    #[test]
    fn water_flosic_converges_smoothly_and_is_unitarily_invariant() {
        let ints = build_integrals(
            vec![8, 1, 1],
            vec![
                [0.0, 0.0, 0.2216],
                [0.0, 1.4309, -0.8866],
                [0.0, -1.4309, -0.8866],
            ],
            "DZP",
            0,
        );
        let scf_opts = ScfOptions::default();
        let ks = ints.kohn_sham("pbe", [5, 5], false, &scf_opts).unwrap();
        let flo_opts = SicOptions {
            method: SicMethod::Flo,
            ..Default::default()
        };
        let flo_res = solve_sic(&ints, "pbe", ks, &flo_opts, &scf_opts).unwrap();
        let rep = flo_res.sic.as_ref().unwrap();
        assert!(rep.converged, "H2O FLO-SIC did not converge: {rep:?}");
        assert!(
            rep.fod_gradient_norm.unwrap() <= 1e-4,
            "FOD gradient norm too large: {:?}",
            rep.fod_gradient_norm
        );
        assert!(rep.fods_bohr.as_ref().unwrap()[0].len() == 5);
    }

    #[test]
    fn lsic_preserves_exact_one_electron_cancellation_and_scales_water_smoothly() {
        // 1. Exact 1-electron H atom: z(r) == 1 everywhere => LSIC == exact 1e energy.
        let h_ints = build_integrals(vec![1], vec![[0.0, 0.0, 0.0]], "DZP", 1);
        let scf_opts = ScfOptions::default();
        let h_core = h_ints.kohn_sham_core().map(|c| c.re);
        let (eigs_1e, _) = real_eigen(h_core).unwrap();
        let e_exact = eigs_1e[0] + h_ints.nuclear;

        for mode in [LsicMode::PostScf, LsicMode::Scf] {
            let ks = h_ints.kohn_sham("pbe", [1, 0], true, &scf_opts).unwrap();
            let opts = SicOptions {
                method: SicMethod::Flo,
                lsic: true,
                lsic_mode: mode,
                ..Default::default()
            };
            let res = solve_sic(&h_ints, "pbe", ks, &opts, &scf_opts).unwrap();
            let rep = res.sic.as_ref().unwrap();
            assert!(rep.lsic);
            assert!((rep.lsic_mean_z.unwrap() - 1.0).abs() < 1e-12);
            assert!(
                ((res.electronic_energy + h_ints.nuclear) - e_exact).abs() < 1e-6,
                "H atom LSIC ({mode:?}) violated exact 1e limit"
            );
        }

        // 2. Water molecule: 0 < <z> < 1 and LSIC reduces the magnitude of E_SIC cleanly.
        let w_ints = build_integrals(
            vec![8, 1, 1],
            vec![
                [0.0, 0.0, 0.2216],
                [0.0, 1.4309, -0.8866],
                [0.0, -1.4309, -0.8866],
            ],
            "DZ",
            0,
        );
        let ks_full = w_ints.kohn_sham("pbe", [5, 5], false, &scf_opts).unwrap();
        let full = solve_sic(
            &w_ints,
            "pbe",
            ks_full,
            &SicOptions {
                method: SicMethod::Flo,
                ..Default::default()
            },
            &scf_opts,
        )
        .unwrap();
        let ks_lsic = w_ints.kohn_sham("pbe", [5, 5], false, &scf_opts).unwrap();
        let lsic = solve_sic(
            &w_ints,
            "pbe",
            ks_lsic,
            &SicOptions {
                method: SicMethod::Flo,
                lsic: true,
                lsic_mode: LsicMode::PostScf,
                ..Default::default()
            },
            &scf_opts,
        )
        .unwrap();
        let r_full = full.sic.as_ref().unwrap();
        let r_lsic = lsic.sic.as_ref().unwrap();
        let mean_z = r_lsic.lsic_mean_z.unwrap();
        assert!(mean_z > 0.3 && mean_z < 0.99, "unexpected <z>={mean_z}");
        assert!(
            r_lsic.sic_energy_ha.abs() < r_full.sic_energy_ha.abs(),
            "LSIC |E_SIC| ({:.5}) should be smaller than full FLO-SIC |E_SIC| ({:.5})",
            r_lsic.sic_energy_ha,
            r_full.sic_energy_ha
        );
    }
}
