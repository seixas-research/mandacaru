//! One-shot $G_0W_0$ quasiparticle energies for periodic crystals using PAW-augmented RPA
//! screening ($W(\mathbf{q}, 0)$ and $W(\mathbf{q}, i\omega_p)$) and the Godby–Needs plasmon-pole
//! model (PPM) for $\Sigma_c(\omega)$.
//!
//! Supports spin-unpolarized, collinear spin-polarized, and two-component spinor SOC crystals
//! across LDA, GGA, meta-GGA, and hybrid functionals, as well as 2D slab and 0D spherical
//! Coulomb truncation.
//!
//! **The exchange self-energy** $\Sigma_x = -\sum_{m,\mathbf{q},\mathbf{G}} |\tilde M_{nm}(\mathbf{q}+\mathbf{G})|^2
//! v(\mathbf{q}+\mathbf{G}) / (N_k \Omega) + \Sigma_x^1$ runs over its own vectors, by default every
//! vector the density grid resolves ([`GwRequest::exchange_cutoff`]), the resolution of the
//! $V_{xc}$ it is set against; the response cutoff of $W$ (about 2 Bohr^-1) would drop the
//! short-range exchange that $V_{xc}$ keeps. Its Coulomb weights are those of $W$'s bare
//! interaction: the mean over the mini-zone cell of each $\mathbf{q}+\mathbf{G}$ in 3D, the point
//! value under a truncation. $\tilde M$ is the pseudo plus compensation pair density; inside the
//! spheres both $\Sigma_x$ and $V_{xc}$ take their one-center terms in projector space
//! (`onecenter`): the valence exchange through each atom's $\Delta W$ and the frozen core's
//! exchange with the valence in $\Sigma_x^1$, the dataset's one-center exchange-correlation (held
//! in the fixed Hamiltonian, which the $\varepsilon - \langle H_{\text{no-xc}} \rangle$ difference
//! otherwise leaves out) in $V_{xc}$. $W$ and $\Sigma_c$ keep the plane-wave pair densities with
//! the augmentation remainders.
//!
//! **The $\mathbf{q} = 0$ head.** In 3D it is the mini-zone mean of $4\pi / (q\,\varepsilon_M\,q)$
//! ([`interaction::head_average`]); under the slab truncation it is the in-plane mini-zone mean of
//! the slab kernel screened by the sheet's linear $\varepsilon_{2D}(q)$
//! ([`interaction::slab_head_average`]), bare in $\Sigma_x$; the spherical truncation's kernel is
//! finite at $q = 0$ and its head is the screened point value.

use crate::{
    berry::{Bands, Metal},
    bloch_mesh::{MeshIndex, Sampler},
    invalid,
    optics::bse::{pair_density, values},
    optics::dielectric::{columns, Kernel as OptKernel, Request as Optical},
    real::PeriodicReal,
    response::setup::Setup,
    screening::{
        bloch::Bloch,
        interaction::{self, Block, CoulombTruncation},
        medium::{Medium, Paw},
        transitions::{Augmentation, Engine, Remainders},
    },
    solver::{self, fields::electrostatic_in},
    spectrum::Smearing,
    spinor::lowdin_block,
    terms::{self, Potentials},
    wannier::sampling::Frame,
};
use mandacaru_math::{archive::Scalar, raised_tolerance, storage::Precision, Real, Result, C64};

pub mod bands;
mod onecenter;

/// `value` held to `[low, high]` (the limits float64 values, rounded once to the scalar).
fn clamped<R: Real>(value: R, low: f64, high: f64) -> R {
    let (low, high) = (R::constant(low), R::constant(high));
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;
use serde_json::json;

const HA_TO_EV: f64 = 27.211_386_245_988;
const HEAD_ORDER: usize = 8;
/// Gauss-Legendre points per direction of each triangle of the slab head's polar map.
const SLAB_HEAD_ORDER: usize = 24;

/// Configuration for a $G_0W_0$ quasiparticle calculation.
#[derive(Clone, Debug)]
pub struct GwRequest {
    /// Response plane-wave cutoff $|\mathbf{q}+\mathbf{G}|_{\max}$ in $\text{Bohr}^{-1}$.
    pub cutoff: f64,
    /// Plane-wave cutoff of $\Sigma_x$ in $\text{Bohr}^{-1}$ (`None`: the largest sphere of vectors
    /// the density grid resolves at every mesh vector, [`exchange_limit`]). A larger value is
    /// refused.
    pub exchange_cutoff: Option<f64>,
    /// Optional `(valence, conduction)` band window around the gap (`None`: all bands).
    pub bands: Option<(usize, usize)>,
    /// Godby–Needs imaginary plasmon frequency $\omega_p$ in Hartree (default: `1.0`).
    pub omega_p: f64,
    /// Broadening $\eta$ in Hartree for $\Sigma_c(\omega)$ (default: `0.005`).
    pub damping: f64,
    /// Solve $\omega = \varepsilon^{\text{KS}} + \Sigma(\omega) - V_{xc}$ iteratively (default: `false`, linearized $G_0W_0$).
    pub self_consistent_omega: bool,
    /// Coulomb kernel truncation geometry.
    pub truncation: CoulombTruncation,
    /// Use crystal point-group + time-reversal symmetry to reduce $\mathbf{k}$- and $\mathbf{q}$-points.
    pub symmetry: bool,
    /// Optional override for implicit-solvent optical response (`gs_only`, `equilibrium`, `nonequilibrium`).
    pub solvent_optical_mode: Option<crate::solvation::SolventOpticalMode>,
}

impl Default for GwRequest {
    fn default() -> Self {
        Self {
            cutoff: 2.0,
            exchange_cutoff: None,
            bands: None,
            omega_p: 1.0,
            damping: 0.005,
            self_consistent_omega: false,
            truncation: CoulombTruncation::None,
            symmetry: true,
            solvent_optical_mode: None,
        }
    }
}

/// Quasiparticle correction for a single `(spin, k, band)` state (all energies in Hartree).
#[derive(Clone, Debug)]
pub struct QpState {
    pub spin: usize,
    pub k_index: usize,
    pub band: usize,
    pub k_frac: [f64; 3],
    pub e_ks: f64,
    pub sigma_x: f64,
    pub sigma_c: f64,
    pub v_xc: f64,
    pub z: f64,
    pub e_qp: f64,
}

/// Output of a $G_0W_0$ calculation.
#[derive(Clone, Debug)]
pub struct GwResult {
    pub states: Vec<QpState>,
    /// Full `[s * nk + k][band]` eigenvalue table (with QP corrections applied in the requested
    /// window and scissor-shifted outside), ready to pass into BSE.
    pub qp_eigenvalues: Vec<Vec<f64>>,
    pub ks_direct_gap: f64,
    pub ks_indirect_gap: f64,
    pub qp_direct_gap: f64,
    pub qp_indirect_gap: f64,
    pub cutoff: f64,
    /// The cutoff $\Sigma_x$ ran with (Bohr^-1).
    pub exchange_cutoff: f64,
    pub omega_p: f64,
    pub damping: f64,
    pub symmetry: bool,
    pub ibz_kpoints: usize,
    pub ibz_qpoints: usize,
    pub full_kpoints: usize,
    pub wall_time_s: f64,
    /// The scalar the run was computed in: float32 for a float32 crystal (the values above are
    /// this type's, carried to `f64`, the one place they leave it), else float64.
    pub precision: Precision,
}

impl GwResult {
    /// Format `[G0W0 QUASIPARTICLE ENERGIES]` text summary table (energies in eV).
    pub fn to_txt(&self) -> String {
        let mut out = String::from("[G0W0 QUASIPARTICLE ENERGIES]\n");
        out.push_str(&format!(
            "cutoff_bohr-1: {:.4}\nexchange_cutoff_bohr-1: {:.4}\nomega_p_ha: {:.4}\ndamping_ha: {:.4}\nsymmetry: {} (ibz_k={}/{}, ibz_q={}/{})\nwall_time_s: {:.3}\n",
            self.cutoff,
            self.exchange_cutoff,
            self.omega_p,
            self.damping,
            self.symmetry,
            self.ibz_kpoints,
            self.full_kpoints,
            self.ibz_qpoints,
            self.full_kpoints,
            self.wall_time_s
        ));
        out.push_str(&format!(
            "ks_direct_gap_ev: {:.4}\nks_indirect_gap_ev: {:.4}\nqp_direct_gap_ev: {:.4}\nqp_indirect_gap_ev: {:.4}\n",
            self.ks_direct_gap * HA_TO_EV,
            self.ks_indirect_gap * HA_TO_EV,
            self.qp_direct_gap * HA_TO_EV,
            self.qp_indirect_gap * HA_TO_EV
        ));
        out.push_str(
            "spin  k   band     E_KS(eV)   Sigma_x(eV)  Sigma_c(eV)   V_xc(eV)       Z      E_QP(eV)\n",
        );
        for st in &self.states {
            out.push_str(&format!(
                "{:>4} {:>3} {:>5} {:>12.4} {:>12.4} {:>12.4} {:>10.4} {:>7.3} {:>12.4}\n",
                st.spin,
                st.k_index,
                st.band,
                st.e_ks * HA_TO_EV,
                st.sigma_x * HA_TO_EV,
                st.sigma_c * HA_TO_EV,
                st.v_xc * HA_TO_EV,
                st.z,
                st.e_qp * HA_TO_EV,
            ));
        }
        out
    }

    /// Export $G_0W_0$ results as JSON.
    pub fn to_json(&self) -> Result<String> {
        let states: Vec<serde_json::Value> = self
            .states
            .iter()
            .map(|st| {
                json!({
                    "spin": st.spin,
                    "k_index": st.k_index,
                    "band": st.band,
                    "k_frac": st.k_frac,
                    "e_ks_ha": st.e_ks,
                    "sigma_x_ha": st.sigma_x,
                    "sigma_c_ha": st.sigma_c,
                    "v_xc_ha": st.v_xc,
                    "z": st.z,
                    "e_qp_ha": st.e_qp,
                    "e_ks_ev": st.e_ks * HA_TO_EV,
                    "e_qp_ev": st.e_qp * HA_TO_EV,
                })
            })
            .collect();
        let payload = json!({
            "cutoff_bohr_inv": self.cutoff,
            "exchange_cutoff_bohr_inv": self.exchange_cutoff,
            "omega_p_ha": self.omega_p,
            "damping_ha": self.damping,
            "ks_direct_gap_ev": self.ks_direct_gap * HA_TO_EV,
            "ks_indirect_gap_ev": self.ks_indirect_gap * HA_TO_EV,
            "qp_direct_gap_ev": self.qp_direct_gap * HA_TO_EV,
            "qp_indirect_gap_ev": self.qp_indirect_gap * HA_TO_EV,
            "states": states,
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| invalid(format!("failed to serialize G0W0 JSON: {e}")))
    }
}

/// Evaluate $\langle \psi_{n\mathbf{k}} | V_{xc} | \psi_{n\mathbf{k}} \rangle = \varepsilon^{\text{KS}}_{n\mathbf{k}} - \langle \psi_{n\mathbf{k}} | H_{\text{no-xc}} | \psi_{n\mathbf{k}} \rangle$.
fn vxc_expectation_at<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    frames: &[Vec<Frame<R>>],
    k_indices: &[usize],
) -> Result<Vec<Vec<Vec<R>>>>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let state = sampler.state;
    let ctx = &crystal.context;
    let n = crystal.grid.index.points();
    let mut fft = mandacaru_math::fft::Fft3::<R>::new(ctx, crystal.grid.index.shape())?;

    let mut total_rho = ctx.allocate::<R>(n)?;
    if crystal.spinor {
        total_rho
            .as_mut_slice()
            .copy_from_slice(&state.density.as_slice()[..n]);
    } else {
        for r in 0..n {
            total_rho.as_mut_slice()[r] = (0..crystal.spins)
                .map(|s| state.density.as_slice()[s * n + r])
                .sum::<R>();
        }
    }
    let electro = electrostatic_in(
        crystal,
        &mut fft,
        total_rho.as_slice(),
        state.moments.as_slice(),
    )?;

    let mut out = Vec::with_capacity(frames.len());
    for (s, channel) in frames.iter().enumerate() {
        let mut per_k = Vec::with_capacity(k_indices.len());
        for &k_idx in k_indices {
            let frame = &channel[k_idx];
            // Find matching mesh point or build KPoint from crystal.points.
            let point = crystal
                .points
                .iter()
                .find(|p| {
                    (0..3).all(|a| {
                        let d = p.fractional[a] - frame.fractional[a];
                        (d - d.round()).abs() < 1e-8
                    })
                })
                .ok_or_else(|| {
                    invalid("G0W0 requires mesh points matching the converged SCF k-mesh")
                })?;

            let mut ws =
                mandacaru_math::projection::ComplexProjectorWorkspace::new(ctx, crystal.m, n)?;
            let h_no_xc = if crystal.spinor {
                terms::spinor_hamiltonian(
                    crystal,
                    point,
                    &Potentials {
                        local: electro.potential.as_slice(),
                        moments: electro.moments.as_slice(),
                        kinetic: None,
                        hubbard: None,
                        sphere: None,
                        exchange: None,
                    },
                )?
            } else {
                terms::hamiltonian(
                    crystal,
                    point,
                    &Potentials {
                        local: electro.potential.as_slice(),
                        moments: electro.moments.as_slice(),
                        kinetic: None,
                        hubbard: None,
                        sphere: None,
                        exchange: None,
                    },
                    Some(&mut ws),
                )?
            };
            let lowdin = lowdin_block(point, crystal.m, crystal.spinor);
            let h_ortho = lowdin.adjoint() * h_no_xc * &lowdin;
            let _ = k_idx;
            // Re-diagonalize full KS Hamiltonian at this point to get orthonormal eigenvectors
            // aligned with frame.energies.
            let potential = state.potential.as_slice();
            let ex_op = if crystal.screened_exchange()?.is_some() {
                Some(crystal.hybrid_exchange_at_k(
                    &state.matrices,
                    point,
                    s,
                    state.options.exxdiv_treatment,
                )?)
            } else {
                None
            };
            let hub_op = match (
                crystal.hubbard.as_ref().filter(|h| h.is_active()),
                state.hubbard.as_ref(),
            ) {
                (Some(spec), Some(rep)) => Some(spec.operator_at_matrices(
                    crystal,
                    &rep.occupations,
                    if crystal.spinor { 0 } else { s },
                    &point.projections,
                    &point.lowdin,
                )?),
                _ => None,
            };
            let hub_op = state.with_sphere(hub_op, s, crystal.spinor);
            let (ks_levels, _, y) = if crystal.spinor {
                crate::spinor::diagonalize_with_solver(
                    crystal,
                    point,
                    potential,
                    state.moment_potential.as_slice(),
                    state.kinetic_potential.as_ref().map(|v| v.as_slice()),
                    hub_op.as_ref(),
                    ex_op.as_ref(),
                    solver::Eigensolver::Direct,
                    1e-2,
                    0.0,
                    None,
                )?
            } else {
                solver::diagonalize_with_exchange(
                    crystal,
                    point,
                    &potential[s * n..(s + 1) * n],
                    state.moment_potential.as_slice(),
                    state
                        .kinetic_potential
                        .as_ref()
                        .map(|v| &v.as_slice()[s * n..(s + 1) * n]),
                    hub_op.as_ref(),
                    ex_op.as_ref(),
                )?
            };
            let nb = frame.energies.as_slice().len();
            let mut vxc_bands = Vec::with_capacity(nb);
            for band in 0..nb {
                let col = y.column(band);
                let h_no_xc_exp = col.dotc(&(&h_ortho * col)).re;
                vxc_bands.push(ks_levels[band] - h_no_xc_exp);
            }
            per_k.push(vxc_bands);
        }
        out.push(per_k);
    }
    Ok(out)
}

/// Compute Godby–Needs plasmon-pole parameters `(omega_pole, residue)` for one `q`-block
/// from `W(q, 0)` and `W(q, i * omega_p)`.
struct PpmBlock<R: PeriodicReal> {
    /// Plasmon pole frequencies `Omega_{GG'}` (Hartree).
    omega: DMatrix<R>,
    /// Effective weights `A_{GG'} / (2 Omega_{GG'})` (Hartree Bohr^3).
    weight: DMatrix<Complex<R>>,
}

/// The pole parameters of every block. The bare interaction is diagonal in the plane-wave basis
/// (`bare_diag`); the gates that drop a pole of a vanishing screening are float64 values held
/// above the rounding of the type.
fn build_ppm_blocks<R: PeriodicReal>(
    w0: &[Block<R>],
    wp: &[Block<R>],
    bare_diag: &[Vec<R>],
    omega_p: f64,
) -> Vec<PpmBlock<R>> {
    let wp2 = R::constant(omega_p * omega_p);
    let screening_floor: R = raised_tolerance(1e-12, 64);
    let ratio_floor: R = raised_tolerance(1e-8, 64);
    let two = R::constant(2.0);
    w0.iter()
        .zip(wp)
        .enumerate()
        .map(|(qi, (b0, bp))| {
            let ng = b0.g.len();
            let mut omega = DMatrix::<R>::zeros(ng, ng);
            let mut weight = DMatrix::<Complex<R>>::zeros(ng, ng);
            for i in 0..ng {
                for j in 0..ng {
                    let v_bare = if i == j { bare_diag[qi][i] } else { R::ZERO };
                    let dw0 = b0.screened[(i, j)] - Complex::new(v_bare, R::ZERO);
                    let dwp = bp.screened[(i, j)] - Complex::new(v_bare, R::ZERO);
                    let denom = dw0.re - dwp.re;
                    if denom.mag() > screening_floor && dw0.re < -screening_floor {
                        let ratio = dwp.re / denom;
                        if ratio > ratio_floor {
                            let om2 = wp2 * ratio;
                            let om = om2.root();
                            let a = -dw0 * om2;
                            omega[(i, j)] = om;
                            weight[(i, j)] = a / (two * om);
                        }
                    }
                }
            }
            PpmBlock { omega, weight }
        })
        .collect()
}

pub(crate) struct QStarMap {
    pub(crate) rep: usize,
    pub(crate) time_reversed: bool,
    pub(crate) g_shift: [i64; 3],
    pub(crate) rot_rec: nalgebra::Matrix3<i64>,
    pub(crate) translation: [f64; 3],
}

pub(crate) fn detect_q_and_k_symmetry<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    enable: bool,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<QStarMap>) {
    let nk = mesh.points();
    let identity = nalgebra::Matrix3::identity();
    let default_q_maps = || {
        (0..nk)
            .map(|t| QStarMap {
                rep: t,
                time_reversed: false,
                g_shift: [0; 3],
                rot_rec: identity,
                translation: [0.0; 3],
            })
            .collect::<Vec<_>>()
    };
    if !enable {
        return (
            (0..nk).collect(),
            (0..nk).collect(),
            (0..nk).collect(),
            default_q_maps(),
        );
    }

    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let lattice = sampler.setup.lattice;
    let Some(inverse) = lattice.try_inverse() else {
        return (
            (0..nk).collect(),
            (0..nk).collect(),
            (0..nk).collect(),
            default_q_maps(),
        );
    };
    let fractional: Vec<[f64; 3]> = sampler
        .setup
        .centers
        .iter()
        .map(|c| {
            let v = inverse * nalgebra::Vector3::from(*c);
            [v[0], v[1], v[2]]
        })
        .collect();
    let species_u32: Vec<u32> = sampler
        .setup
        .atoms_species
        .iter()
        .map(|&s| s as u32)
        .collect();
    if crystal.spinor && !crystal.time_reversal {
        return (
            (0..nk).collect(),
            (0..nk).collect(),
            (0..nk).collect(),
            default_q_maps(),
        );
    }
    let structure = crate::space_group::Structure::from_columns(lattice, &fractional, &species_u32);
    let Ok(detection) = crate::space_group::detect::detect(
        ctx,
        &structure,
        &crate::space_group::Magnetism::None,
        crate::space_group::Tolerances::default(),
    ) else {
        return (
            (0..nk).collect(),
            (0..nk).collect(),
            (0..nk).collect(),
            default_q_maps(),
        );
    };

    let allow_tr = crystal.time_reversal;
    let ops = &detection.operations;
    let mut k_reps = Vec::new();
    let mut k_mapping = vec![usize::MAX; nk];
    for k in 0..nk {
        if k_mapping[k] != usize::MAX {
            continue;
        }
        let rep_idx = k_reps.len();
        k_reps.push(k);
        k_mapping[k] = rep_idx;
        let kr = nalgebra::Vector3::from(mesh.fractional(mesh.indices(k)));
        for w in &ops.rotations {
            let w_t = w.transpose().map(|x| x as f64);
            for tr in if allow_tr {
                [false, true]
            } else {
                [false, false]
            } {
                let sign = if tr { -1.0 } else { 1.0 };
                let mapped = w_t * sign * kr;
                for u in (k + 1)..nk {
                    if k_mapping[u] != usize::MAX {
                        continue;
                    }
                    let ku = nalgebra::Vector3::from(mesh.fractional(mesh.indices(u)));
                    let diff = mapped - ku;
                    let rounded = diff.map(|x| x.round());
                    if (diff - rounded).abs().max() < 1e-7 {
                        k_mapping[u] = rep_idx;
                    }
                }
            }
        }
    }
    if crystal.points.len() < nk {
        for (rep_idx, rep_k) in k_reps.iter_mut().enumerate() {
            if let Some(found) = (0..nk).find(|&u| {
                k_mapping[u] == rep_idx
                    && crystal.points.iter().any(|p| {
                        let fu = mesh.fractional(mesh.indices(u));
                        (0..3).all(|a| {
                            let d = p.fractional[a] - fu[a];
                            (d - d.round()).abs() < 1e-7
                        })
                    })
            }) {
                *rep_k = found;
            }
        }
    }
    let q_fracs: Vec<[f64; 3]> = (0..nk)
        .map(|t| {
            let st = interaction::folded(mesh, t);
            std::array::from_fn(|a| st[a] as f64 / mesh.size[a] as f64)
        })
        .collect();

    let mut q_reps = Vec::new();
    let mut q_maps: Vec<Option<QStarMap>> = (0..nk).map(|_| None).collect();
    for t in 0..nk {
        if q_maps[t].is_some() {
            continue;
        }
        let rep_idx = q_reps.len();
        q_reps.push(t);
        q_maps[t] = Some(QStarMap {
            rep: rep_idx,
            time_reversed: false,
            g_shift: [0; 3],
            rot_rec: identity,
            translation: [0.0; 3],
        });
        let qr = nalgebra::Vector3::from(q_fracs[t]);
        for (op_idx, w) in ops.rotations.iter().enumerate() {
            let w_t = w.transpose();
            let rot_rec_base = w_t.map(|x| x as i64);
            let trans = ops.translations[op_idx];
            for tr in if allow_tr {
                [false, true]
            } else {
                [false, false]
            } {
                let sign = if tr { -1.0 } else { 1.0 };
                let rot_f = w_t.map(|x| x as f64) * sign;
                let mapped = rot_f * qr;
                for u in (t + 1)..nk {
                    if q_maps[u].is_some() {
                        continue;
                    }
                    let qu = nalgebra::Vector3::from(q_fracs[u]);
                    let diff = mapped - qu;
                    let rounded = diff.map(|x| x.round());
                    if (diff - rounded).abs().max() < 1e-7 {
                        q_maps[u] = Some(QStarMap {
                            rep: rep_idx,
                            time_reversed: tr,
                            g_shift: [rounded[0] as i64, rounded[1] as i64, rounded[2] as i64],
                            rot_rec: rot_rec_base * if tr { -1 } else { 1 },
                            translation: trans,
                        });
                    }
                }
            }
        }
    }
    let resolved: Vec<QStarMap> = q_maps.into_iter().map(|m| m.unwrap()).collect();
    (k_reps, k_mapping, q_reps, resolved)
}

/// Cartesian point-group rotation matrices $R_c = A W A^{-1}$ for tensor symmetrization.
/// Falls back to `[I]` for magnetic spinor crystals without time-reversal symmetry.
pub(crate) fn cartesian_point_group<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
) -> Vec<Matrix3<f64>> {
    let crystal = sampler.crystal;
    if crystal.spinor && !crystal.time_reversal {
        return vec![Matrix3::identity()];
    }
    let lattice = sampler.setup.lattice;
    let Some(inverse) = lattice.try_inverse() else {
        return vec![Matrix3::identity()];
    };
    let fractional: Vec<[f64; 3]> = sampler
        .setup
        .centers
        .iter()
        .map(|c| {
            let v = inverse * nalgebra::Vector3::from(*c);
            [v[0], v[1], v[2]]
        })
        .collect();
    let species_u32: Vec<u32> = sampler
        .setup
        .atoms_species
        .iter()
        .map(|&s| s as u32)
        .collect();
    let structure = crate::space_group::Structure::from_columns(lattice, &fractional, &species_u32);
    let Ok(detection) = crate::space_group::detect::detect(
        &crystal.context,
        &structure,
        &crate::space_group::Magnetism::None,
        crate::space_group::Tolerances::default(),
    ) else {
        return vec![Matrix3::identity()];
    };
    detection
        .operations
        .rotations
        .iter()
        .map(|w| lattice * w.map(|x| x as f64) * inverse)
        .collect()
}

pub(crate) fn unfold_w_blocks<R: PeriodicReal>(
    ibz_blocks: &[Block<R>],
    q_maps: &[QStarMap],
    mesh: &MeshIndex,
    lattice: &Matrix3<f64>,
    reciprocal: &Matrix3<f64>,
    cutoff: f64,
    truncation: CoulombTruncation,
) -> Result<Vec<Block<R>>> {
    use std::collections::HashMap;
    let mut full = Vec::with_capacity(q_maps.len());
    let (lattice_r, reciprocal_r, cutoff_r) = (
        lattice.map(R::constant),
        reciprocal.map(R::constant),
        R::constant(cutoff),
    );
    for (t, map) in q_maps.iter().enumerate() {
        let rep = &ibz_blocks[map.rep];
        if !map.time_reversed
            && map.rot_rec == nalgebra::Matrix3::identity()
            && map.g_shift == [0; 3]
        {
            full.push(Block {
                steps: rep.steps,
                q: rep.q,
                g: rep.g.clone(),
                vectors: rep.vectors.clone(),
                screened: rep.screened.clone(),
            });
            continue;
        }
        let steps = interaction::folded(mesh, t);
        let q = interaction::vector(&reciprocal_r, mesh, steps);
        let g = crate::screening::medium::within(&lattice_r, q, cutoff_r);
        let vectors: Vec<[R; 3]> = g
            .iter()
            .map(|gv| {
                let g_cart = reciprocal_r
                    * nalgebra::Vector3::new(
                        R::constant(gv[0] as f64),
                        R::constant(gv[1] as f64),
                        R::constant(gv[2] as f64),
                    );
                [q[0] + g_cart[0], q[1] + g_cart[1], q[2] + g_cart[2]]
            })
            .collect();
        let rep_lookup: HashMap<[i64; 3], usize> =
            rep.g.iter().enumerate().map(|(i, &gv)| (gv, i)).collect();
        let inv_rot = map
            .rot_rec
            .map(|x| x as f64)
            .try_inverse()
            .ok_or_else(|| invalid("singular symmetry rotation in GW q-unfolding"))?;
        let ng = g.len();
        let mut g_idx = vec![0usize; ng];
        let mut phases = vec![Complex::new(R::ONE, R::ZERO); ng];
        let mut misses = 0usize;
        for (i, &gv) in g.iter().enumerate() {
            let v = nalgebra::Vector3::new(
                (gv[0] - map.g_shift[0]) as f64,
                (gv[1] - map.g_shift[1]) as f64,
                (gv[2] - map.g_shift[2]) as f64,
            );
            let mapped = inv_rot * v;
            let g_rep = [
                mapped[0].round() as i64,
                mapped[1].round() as i64,
                mapped[2].round() as i64,
            ];
            let Some(&ri) = rep_lookup.get(&g_rep) else {
                g_idx[i] = usize::MAX;
                misses += 1;
                continue;
            };
            g_idx[i] = ri;
            let phase_arg = 2.0
                * std::f64::consts::PI
                * (g_rep[0] as f64 * map.translation[0]
                    + g_rep[1] as f64 * map.translation[1]
                    + g_rep[2] as f64 * map.translation[2]);
            let phase = C64::from_polar(1.0, phase_arg);
            phases[i] = Complex::new(R::constant(phase.re), R::constant(phase.im));
        }
        let mut screened = DMatrix::<Complex<R>>::zeros(ng, ng);
        for i in 0..ng {
            let ri = g_idx[i];
            if ri == usize::MAX {
                screened[(i, i)] =
                    Complex::new(interaction::coulomb_kernel(vectors[i], truncation), R::ZERO);
                continue;
            }
            for j in 0..ng {
                let rj = g_idx[j];
                if rj == usize::MAX {
                    continue;
                }
                let mut val = rep.screened[(ri, rj)];
                if map.time_reversed {
                    val = val.conj();
                }
                screened[(i, j)] = phases[i] * val * phases[j].conj();
            }
        }
        if misses > 0 {
            eprintln!(
                "unfold_w_blocks t={t} rep={}: misses={misses}/{ng}",
                map.rep
            );
        }
        full.push(Block {
            steps,
            q,
            g,
            vectors,
            screened,
        });
    }
    Ok(full)
}

/// Run one-shot $G_0W_0$ quasiparticle calculation on `mesh`.
/// The largest `|q + G|` sphere the density grid resolves at every vector `q` of `mesh`: the
/// planes of the grid's highest resolved index `n_a = (N_a - 1) / 2` lie `2 pi n_a / |a_a|` from
/// the origin, less the longest mesh vector (and the shell-closing slack of
/// [`crate::screening::medium::within`]).
pub fn exchange_limit<R: PeriodicReal>(sampler: &Sampler<'_, R>, mesh: &MeshIndex) -> f64 {
    let shape = sampler.crystal.grid.index.shape();
    let planes = (0..3)
        .map(|a| {
            let n = ((shape[a] - 1) / 2) as f64;
            2.0 * std::f64::consts::PI * n / sampler.lattice.column(a).norm()
        })
        .fold(f64::INFINITY, f64::min);
    let longest = (0..mesh.points())
        .map(|t| {
            let q = interaction::vector(&sampler.reciprocal, mesh, interaction::folded(mesh, t));
            q.iter().map(|x| x * x).sum::<f64>().sqrt()
        })
        .fold(0.0, f64::max);
    (planes - longest) / (1.0 + 5.0 * crate::screening::medium::SHELL_TOLERANCE)
}

/// `(screened, bare)` heads of the `q = 0` term (`None` for the spherical truncation, whose
/// kernel is finite at `q = 0`: its head is the Dyson solve's own).
pub(crate) fn q0_head<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    truncation: CoulombTruncation,
    eps: &Matrix3<f64>,
) -> Result<Option<(R, R)>> {
    let (reciprocal, eps) = (sampler.reciprocal_in(), eps.map(R::constant));
    Ok(match truncation {
        CoulombTruncation::None => Some((
            interaction::head_average(&reciprocal, mesh, &eps, HEAD_ORDER)?,
            interaction::head_average(&reciprocal, mesh, &Matrix3::identity(), HEAD_ORDER)?,
        )),
        CoulombTruncation::Slab2D { axis, thickness } => Some(interaction::slab_head_average(
            &reciprocal,
            mesh,
            axis,
            R::constant(thickness),
            &eps,
            SLAB_HEAD_ORDER,
        )?),
        CoulombTruncation::Spherical0D { .. } => None,
    })
}

pub fn g0w0<R: PeriodicReal>(sampler: &Sampler<'_, R>, mesh: &MeshIndex, request: &GwRequest) -> Result<GwResult>
where
    Complex<R>: Scalar,
{
    let started = std::time::Instant::now();
    let mut result = {
        let read = sampler;
        g0w0_in(read, mesh, request)
    }?;
    result.wall_time_s = started.elapsed().as_secs_f64();
    Ok(result)
}

/// The $G_0W_0$ run in the scalar of the crystal's precision: the screening, the pair densities,
/// the plasmon-pole sums and the quasiparticle solve are `R`; the geometry tables (vectors,
/// mini-zone means) are float64 and rounded once, and the result (the report) is `f64`.
fn g0w0_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &GwRequest,
) -> Result<GwResult>
where
    Complex<R>: Scalar,
{
    if !(request.cutoff.is_finite() && request.cutoff > 0.0) {
        return Err(invalid("G0W0 cutoff must be finite and positive"));
    }
    if !(request.omega_p.is_finite() && request.omega_p > 0.0) {
        return Err(invalid("G0W0 omega_p must be finite and positive"));
    }
    if !(request.damping.is_finite() && request.damping > 0.0) {
        return Err(invalid("G0W0 damping must be finite and positive"));
    }
    if mesh.origin.iter().any(|x| *x != 0.0) {
        return Err(invalid("G0W0 requires a Gamma-anchored k-mesh"));
    }
    let limit = exchange_limit(sampler, mesh);
    let (lattice_r, reciprocal_r) = (sampler.lattice_in(), sampler.reciprocal_in());
    let exchange_cutoff = match request.exchange_cutoff {
        None => limit,
        Some(c) if !(c.is_finite() && c > 0.0) => {
            return Err(invalid("G0W0 exchange_cutoff must be finite and positive"))
        }
        Some(c) if c > limit => {
            return Err(invalid(format!(
                "G0W0 exchange_cutoff {c:.4} Bohr^-1 reaches past the density grid: its largest \
                 resolved sphere is {limit:.4} Bohr^-1 (refine the grid or lower the cutoff)"
            )))
        }
        Some(c) => c,
    };

    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let total_bands = crystal.bands();
    let all_bands: Vec<usize> = (0..total_bands).collect();
    let frames = sampler.frames(mesh, &vec![all_bands; sampler.channels()], |_, _| Ok(()))?;
    let occupied: Vec<usize> = sampler
        .manifold(Bands::Occupied, Metal::Undefined)?
        .ranges
        .iter()
        .map(|r| r.1)
        .collect();

    let setup = Setup::new(crystal)?;
    let remainders = Remainders::new(ctx, &setup)?;
    let volume = crystal.grid.index.dv() * crystal.grid.index.points() as f64;
    let nk = mesh.points();
    let (k_reps, k_mapping, q_reps, q_maps) =
        detect_q_and_k_symmetry(sampler, mesh, request.symmetry);

    // Macroscopic dielectric head at q = 0: the mini-zone means of the screened and bare kernels.
    let mut optical = Optical::new(vec![0.0], 0.0, OptKernel::Hartree);
    optical.cutoff = request.cutoff;
    let macroscopic = columns(sampler, mesh, &optical, Some(&frames))?;
    let static_tensor = macroscopic
        .tensor(Complex::new(R::ZERO, R::ZERO))?
        .map(|row| row.map(|v| v.re.report()));
    let eps = Matrix3::from_fn(|a, b| static_tensor[a][b]);
    let head = q0_head(sampler, mesh, request.truncation, &eps)?;
    let head_bare = head.map_or(R::ZERO, |h| h.1);

    // Midgap Fermi level for RPA screening.
    let mut homo = R::constant(f64::NEG_INFINITY);
    let mut lumo = R::constant(f64::INFINITY);
    for (s, channel) in frames.iter().enumerate() {
        let occ = occupied[s];
        for f in channel {
            let e = f.energies.as_slice();
            if occ > 0 && e[occ - 1] > homo {
                homo = e[occ - 1];
            }
            if occ < e.len() && e[occ] < lumo {
                lumo = e[occ];
            }
        }
    }
    let fermi = R::constant(0.5) * (homo + lumo);
    let width = clamped((lumo - homo) * R::constant(0.05), 1e-4, 1e-2);

    let medium = Medium {
        ctx,
        grid: &crystal.grid,
        volume,
        fermi: fermi.report(),
        width: width.report(),
        degeneracy: sampler.degeneracy(),
        smearing: Smearing::FermiDirac,
        constrained: false,
        paw: Some(Paw {
            crystal,
            setup: &setup,
            remainders: &remainders,
        }),
        workers: None,
    };
    let points = crystal.grid.index.points();
    let states: Vec<Vec<Bloch<'_, R>>> = frames
        .iter()
        .map(|channel| {
            channel
                .iter()
                .map(|frame| Bloch {
                    fractional: frame.fractional,
                    energies: frame.energies.as_slice(),
                    target: vec![R::ZERO; frame.energies.as_slice().len()],
                    samples: &frame.samples,
                    projections: Some(&frame.projections),
                    points,
                    components: frame.components,
                })
                .collect()
        })
        .collect();

    let mut w0_ibz = Vec::with_capacity(q_reps.len());
    let mut wp_ibz = Vec::with_capacity(q_reps.len());
    for &t in &q_reps {
        let steps = interaction::folded(mesh, t);
        let q = interaction::vector(&reciprocal_r, mesh, steps);
        let g = crate::screening::medium::within(&lattice_r, q, R::constant(request.cutoff));
        let mut pairs: Vec<(&Bloch<'_, R>, &Bloch<'_, R>)> = Vec::with_capacity(states.len() * nk);
        for channel in &states {
            for k in 0..nk {
                pairs.push((&channel[k], &channel[mesh.shift(k, steps)]));
            }
        }
        for (omega_imag, dst) in [(0.0, &mut w0_ibz), (request.omega_p, &mut wp_ibz)] {
            let held = medium.polarizability_held_at(q, g.clone(), &pairs, nk, omega_imag)?;
            let root: Vec<R> = held
                .vectors
                .iter()
                .map(|&v| interaction::coulomb_root(v, request.truncation))
                .collect();
            let solved = crate::screening::dyson_with_kernel(ctx, &held.chi, &held.vectors, &root)?;
            let inverse = solved.inverse_dielectric;
            let screened =
                DMatrix::from_fn(g.len(), g.len(), |i, j| inverse[(i, j)] * root[i] * root[j]);
            dst.push(Block {
                steps,
                q,
                g: held.g,
                vectors: held.vectors,
                screened,
            });
        }
    }
    let mut w0 = unfold_w_blocks(
        &w0_ibz,
        &q_maps,
        mesh,
        &sampler.lattice,
        &sampler.reciprocal,
        request.cutoff,
        request.truncation,
    )?;
    let mut wp = unfold_w_blocks(
        &wp_ibz,
        &q_maps,
        mesh,
        &sampler.lattice,
        &sampler.reciprocal,
        request.cutoff,
        request.truncation,
    )?;
    if request.solvent_optical_mode.is_some() && sampler.crystal.solvent.is_none() {
        return Err(invalid(
            "solvent_optical_mode requires an active solvent=... calculation",
        ));
    }
    if let Some(model) = &sampler.crystal.solvent {
        let mode = request.solvent_optical_mode.unwrap_or(model.optical_mode);
        if mode != crate::solvation::SolventOpticalMode::GsOnly {
            let inv_eps = R::constant(1.0 / model.optical_epsilon(mode).max(1.0));
            for b in &mut w0 {
                b.screened *= Complex::new(inv_eps, R::ZERO);
            }
            for b in &mut wp {
                b.screened *= Complex::new(inv_eps, R::ZERO);
            }
        }
    }

    // Build bare Coulomb tables (with mini-zone averages for 3D untruncated case) and attach q=0 head.
    let mut bare_diag: Vec<Vec<R>> = Vec::with_capacity(w0.len());
    for (qi, b0) in w0.iter_mut().enumerate() {
        let ng = b0.g.len();
        let mut diag = vec![R::ZERO; ng];
        for i in 0..ng {
            let centre: [i32; 3] =
                std::array::from_fn(|a| b0.steps[a] + mesh.size[a] as i32 * b0.g[i][a] as i32);
            if request.truncation == CoulombTruncation::None {
                diag[i] = if centre == [0; 3] {
                    head_bare
                } else {
                    let avg = interaction::cell_average(
                        &reciprocal_r,
                        mesh,
                        centre,
                        &Matrix3::identity(),
                        HEAD_ORDER,
                    )?;
                    let v_pt = interaction::coulomb_kernel(b0.vectors[i], request.truncation);
                    if v_pt > R::constant(1e-14) {
                        let ratio = avg / v_pt;
                        b0.screened[(i, i)] *= ratio;
                        wp[qi].screened[(i, i)] *= ratio;
                    }
                    avg
                };
            } else if centre == [0; 3] && head.is_some() {
                diag[i] = head_bare;
            } else {
                diag[i] = interaction::coulomb_kernel(b0.vectors[i], request.truncation);
            }
        }
        bare_diag.push(diag);
    }

    if let Some((head_w, head_bare)) = head {
        if let Some(origin) = w0[0].g.iter().position(|g| *g == [0, 0, 0]) {
            w0[0].screened[(origin, origin)] = Complex::new(head_w, R::ZERO);
            // At imaginary frequency omega_p, use static-screened head scaled by 1/(1 + omega_p^2).
            let omega_squared = R::constant(request.omega_p) * R::constant(request.omega_p);
            let head_wp = head_w + (head_bare - head_w) * omega_squared / (R::ONE + omega_squared);
            wp[0].screened[(origin, origin)] = Complex::new(head_wp, R::ZERO);
        }
    }

    let ppm = build_ppm_blocks(&w0, &wp, &bare_diag, request.omega_p);
    let mut v_xc_reps: Vec<Vec<Vec<R>>> = if !request.symmetry && crystal.points.len() < nk {
        let (vxc_reps_k, vxc_map, _, _) = detect_q_and_k_symmetry(sampler, mesh, true);
        let vxc_ibz = vxc_expectation_at(sampler, &frames, &vxc_reps_k)?;
        vxc_ibz
            .into_iter()
            .map(|ch| k_reps.iter().map(|&k| ch[vxc_map[k]].clone()).collect())
            .collect()
    } else {
        vxc_expectation_at(sampler, &frames, &k_reps)?
    };

    let scale = R::constant(1.0 / (nk as f64 * volume));
    let window = |occ: usize| match request.bands {
        Some((nv, nc)) => (occ.saturating_sub(nv), (occ + nc).min(total_bands)),
        None => (0, total_bands),
    };
    // Sigma_x on its own vectors, one mesh vector at a time (their augmentation tables are the
    // largest objects of the run): -sum_{m occupied, G} |M_nm(q + G)|^2 v(q + G) / (N_k Omega).
    let mut sigma_x = vec![vec![vec![R::ZERO; total_bands]; nk]; frames.len()];
    let smooth = Remainders::absent();
    for b0 in &w0 {
        let g = crate::screening::medium::within(&lattice_r, b0.q, R::constant(exchange_cutoff));
        let engine = Engine::<R>::new(ctx, &crystal.grid, b0.q, &g)?;
        let mut weights = Vec::with_capacity(g.len());
        for (gv, &vector) in g.iter().zip(&engine.vectors) {
            let centre: [i32; 3] =
                std::array::from_fn(|a| b0.steps[a] + mesh.size[a] as i32 * gv[a] as i32);
            weights.push(if centre == [0; 3] && head.is_some() {
                head_bare
            } else if request.truncation == CoulombTruncation::None {
                interaction::cell_average(
                    &reciprocal_r,
                    mesh,
                    centre,
                    &Matrix3::identity(),
                    HEAD_ORDER,
                )?
            } else {
                interaction::coulomb_kernel(vector, request.truncation)
            });
        }
        let augmentation = Augmentation::new(crystal, &setup, &smooth, &engine.vectors)?;
        let mut scratch = engine.scratch(ctx)?;
        let mut row = vec![Complex::new(R::ZERO, R::ZERO); g.len()];
        for (s, channel) in frames.iter().enumerate() {
            let occ = occupied[s];
            let (b_start, b_end) = window(occ);
            for &k in &k_reps {
                let (left, right) = (&channel[k], &channel[mesh.shift(k, b0.steps)]);
                let (l_vals, r_vals) = (values(left)?, values(right)?);
                for n_band in b_start..b_end {
                    for m in 0..occ {
                        pair_density(
                            &engine,
                            &augmentation,
                            &mut scratch,
                            ((left, &l_vals[..]), (right, &r_vals[..])),
                            (n_band, m),
                            &mut row,
                        )?;
                        let term: R = row
                            .iter()
                            .zip(&weights)
                            .map(|(r_g, &v_g)| r_g.norm_sqr() * v_g)
                            .sum();
                        sigma_x[s][k][n_band] -= term * scale;
                    }
                }
            }
        }
    }
    // The sphere terms, set against each other in projector space (`onecenter`).
    let spheres = onecenter::Spheres::<R>::new(ctx, &setup)?;
    for (s, channel) in frames.iter().enumerate() {
        let (b_start, b_end) = window(occupied[s]);
        let exchange = spheres.exchange(channel, occupied[s]);
        for (rep_i, &k) in k_reps.iter().enumerate() {
            for n_band in b_start..b_end {
                let (sx, vxc) = spheres.state(&exchange, &channel[k], n_band);
                sigma_x[s][k][n_band] += sx;
                v_xc_reps[s][rep_i][n_band] += vxc;
            }
        }
    }
    let mut qp_states = Vec::new();
    let mut qp_eigenvalues = vec![vec![R::ZERO; total_bands]; frames.len() * nk];
    let eta = R::constant(request.damping);
    let eta2 = eta * eta;
    let step_floor: R = raised_tolerance(1e-6, 64);
    let (tenth, one) = (R::constant(0.1), R::ONE);

    for (s, channel) in frames.iter().enumerate() {
        let occ = occupied[s];
        let (b_start, b_end) = window(occ);
        let sigma_c_at = |omega: R,
                          k_target: usize,
                          n_band: usize,
                          m_dens: &[(DMatrix<Complex<R>>, &[R])]|
         -> (R, R) {
            let mut re_sc = R::ZERO;
            let mut d_sc = R::ZERO;
            for (qi, block_ppm) in ppm.iter().enumerate() {
                let (ref mat, e_kq) = m_dens[qi];
                let ng = block_ppm.omega.nrows();
                for m in 0..total_bands {
                    let is_occ = m < occ;
                    let denom_base = omega - e_kq[m];
                    for g1 in 0..ng {
                        let m1 = mat[(g1, m)].conj();
                        for g2 in 0..ng {
                            let om = block_ppm.omega[(g1, g2)];
                            if om <= R::ZERO {
                                continue;
                            }
                            let w_eff = block_ppm.weight[(g1, g2)];
                            let coeff = (m1 * mat[(g2, m)] * w_eff).re * scale;
                            let shift = if is_occ {
                                denom_base + om
                            } else {
                                denom_base - om
                            };
                            let d2 = shift * shift + eta2;
                            re_sc += coeff * shift / d2;
                            d_sc += coeff * (eta2 - shift * shift) / (d2 * d2);
                        }
                    }
                }
            }
            let _ = (k_target, n_band);
            (re_sc, d_sc)
        };

        // Precompute pair densities per (q, k) for IBZ representative k-points and bands in [b_start, b_end).
        let mut rep_qp_bands: Vec<Vec<(R, R, R, R, R, R)>> =
            vec![Vec::with_capacity(b_end - b_start); k_reps.len()];
        for (rep_i, &k) in k_reps.iter().enumerate() {
            let e_ks_k = channel[k].energies.as_slice();
            let left = &channel[k];
            let l_vals = values(left)?;

            let mut per_n_dens: Vec<Vec<(DMatrix<Complex<R>>, &[R])>> =
                vec![Vec::with_capacity(w0.len()); b_end - b_start];
            for b0 in &w0 {
                let kp = mesh.shift(k, b0.steps);
                let right = &channel[kp];
                let r_vals = values(right)?;
                let e_kq = right.energies.as_slice();
                let engine = Engine::<R>::new(ctx, &crystal.grid, b0.q, &b0.g)?;
                let augmentation =
                    Augmentation::new(crystal, &setup, &remainders, &engine.vectors)?;
                let mut scratch = engine.scratch(ctx)?;
                let mut row = vec![Complex::new(R::ZERO, R::ZERO); b0.g.len()];
                for (ni, n_band) in (b_start..b_end).enumerate() {
                    let mut mat = DMatrix::<Complex<R>>::zeros(b0.g.len(), total_bands);
                    for m in 0..total_bands {
                        pair_density(
                            &engine,
                            &augmentation,
                            &mut scratch,
                            ((left, &l_vals[..]), (right, &r_vals[..])),
                            (n_band, m),
                            &mut row,
                        )?;
                        mat.column_mut(m).copy_from_slice(&row);
                    }
                    per_n_dens[ni].push((mat, e_kq));
                }
            }

            for (ni, n_band) in (b_start..b_end).enumerate() {
                let e_ks = e_ks_k[n_band];
                let sx = sigma_x[s][k][n_band];
                let vxc = v_xc_reps[s][rep_i][n_band];
                let (mut sc, dsc_dw) = sigma_c_at(e_ks, k, n_band, &per_n_dens[ni]);
                let z = clamped(one / (one - dsc_dw), 0.1, 1.0);
                let mut e_qp = e_ks + z * (sx + sc - vxc);
                if request.self_consistent_omega {
                    for _ in 0..5 {
                        let (sc_new, d_new) = sigma_c_at(e_qp, k, n_band, &per_n_dens[ni]);
                        let f_val = e_qp - e_ks - (sx + sc_new - vxc);
                        let f_der = one - d_new;
                        let step = if f_der.mag() > tenth {
                            f_val / f_der
                        } else {
                            R::ZERO
                        };
                        e_qp -= step;
                        sc = sc_new;
                        if step.mag() < step_floor {
                            break;
                        }
                    }
                }
                rep_qp_bands[rep_i].push((e_ks, sx, sc, vxc, z, e_qp));
            }
        }

        // Unfold QP corrections from IBZ representatives to all k-points on the full mesh.
        for k in 0..nk {
            let e_ks_k = channel[k].energies.as_slice();
            qp_eigenvalues[s * nk + k].copy_from_slice(e_ks_k);
            let rep_i = k_mapping[k];
            let mut shift_v = R::ZERO;
            let mut shift_c = R::ZERO;
            for (ni, n_band) in (b_start..b_end).enumerate() {
                let (e_ks, sx, sc, vxc, z, e_qp) = rep_qp_bands[rep_i][ni];
                qp_eigenvalues[s * nk + k][n_band] = e_qp;
                if n_band + 1 == occ {
                    shift_v = e_qp - e_ks;
                } else if n_band == occ {
                    shift_c = e_qp - e_ks;
                }
                qp_states.push(QpState {
                    spin: s,
                    k_index: k,
                    band: n_band,
                    k_frac: channel[k].fractional,
                    e_ks: e_ks.report(),
                    sigma_x: sx.report(),
                    sigma_c: sc.report(),
                    v_xc: vxc.report(),
                    z: z.report(),
                    e_qp: e_qp.report(),
                });
            }
            for b in 0..b_start {
                qp_eigenvalues[s * nk + k][b] += shift_v;
            }
            for b in b_end..total_bands {
                qp_eigenvalues[s * nk + k][b] += shift_c;
            }
        }
    }

    // Compute direct and indirect KS and QP band gaps.
    let gap_stats = |evals: &[Vec<R>]| -> (f64, f64) {
        let mut vbm = R::constant(f64::NEG_INFINITY);
        let mut cbm = R::constant(f64::INFINITY);
        let mut direct = R::constant(f64::INFINITY);
        for (s, &occ) in occupied.iter().enumerate() {
            for k in 0..nk {
                let row = &evals[s * nk + k];
                if occ > 0 && occ < row.len() {
                    if row[occ - 1] > vbm {
                        vbm = row[occ - 1];
                    }
                    if row[occ] < cbm {
                        cbm = row[occ];
                    }
                    if row[occ] - row[occ - 1] < direct {
                        direct = row[occ] - row[occ - 1];
                    }
                }
            }
        }
        (direct.report(), (cbm - vbm).report())
    };
    let ks_evals: Vec<Vec<R>> = frames
        .iter()
        .flat_map(|ch| ch.iter().map(|f| f.energies.as_slice().to_vec()))
        .collect();
    let (ks_direct_gap, ks_indirect_gap) = gap_stats(&ks_evals);
    let (qp_direct_gap, qp_indirect_gap) = gap_stats(&qp_eigenvalues);

    let qp_eigenvalues: Vec<Vec<f64>> = qp_eigenvalues
        .iter()
        .map(|row| row.iter().map(|e| e.report()).collect())
        .collect();
    Ok(GwResult {
        states: qp_states,
        qp_eigenvalues,
        ks_direct_gap,
        ks_indirect_gap,
        qp_direct_gap,
        qp_indirect_gap,
        cutoff: request.cutoff,
        exchange_cutoff,
        omega_p: request.omega_p,
        damping: request.damping,
        symmetry: request.symmetry,
        ibz_kpoints: k_reps.len(),
        ibz_qpoints: q_reps.len(),
        full_kpoints: nk,
        wall_time_s: 0.0,
        precision: R::PRECISION,
    })
}
