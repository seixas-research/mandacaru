//! Self-consistent finite-$\mathbf{q}$ Sternheimer / Coupled-Perturbed Kohn–Sham (CPKS)
//! linear-response solver for all-electron `NAO-AE` crystals.
//!
//! Solves for the self-consistent first-order density $\delta\rho_{\kappa\alpha}(\mathbf{r};\mathbf{q})$
//! and screening potential $\delta V_{\text{Hxc},\kappa\alpha}(\mathbf{r};\mathbf{q})$ using:
//! - Exact symmetrized complex Bloch-wave Hartree (`Electrostatics::hartree_wave` + `adjoint_wave`
//!   for $\mathbf{q}\neq\mathbf{0}$, and `hartree` + `hartree_adjoint` at $\mathbf{q}=\mathbf{0}$),
//! - Exact LDA / GGA exchange-correlation `PointKernel` (applied to $\operatorname{Re}$ and
//!   $\operatorname{Im}$ parts of $\delta\rho_{\mathbf{q}}$ and $\nabla\delta\rho_{\mathbf{q}}$),
//! - Divergence-free insulator + smeared-metal Sternheimer density-matrix response $\tilde{D}^{(1)}$
//!   and energy-weighted density-matrix response $\tilde{W}^{(1)}$ (including the Fermi-surface
//!   $-\partial f/\partial\varepsilon$ term and the $\mathbf{q}=\mathbf{0}$ chemical-potential shift $\delta\mu$),
//! - Pulay / Anderson DIIS mixing on the complex screening potential for rapid convergence.

use super::perturbation::{BarePerturbation, CMat};
use crate::atom_centered::periodic::bloch::Bloch;
use crate::atom_centered::periodic::ewald::Wave;
use crate::atom_centered::periodic::solid::{Options, Solid, State};
use mandacaru_math::Result;
use mandacaru_models::grid_xc::GridReal;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use rayon::prelude::*;

type C64 = Complex<f64>;

/// Packed upper triangle of the symmetric 5x5 semilocal Hessian (`up, down, uu, ud, dd`).
const PACKED5: usize = 15;
#[inline]
fn packed5(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 5 - a * (a + 1) / 2 + b
}

/// Precomputed ground-state semilocal XC second-derivative point kernel on `solid.grid`.
pub(super) struct XcPointKernel {
    pub gradient: bool,
    pub n_pts: usize,
    /// Packed 5x5 symmetric Hessian at every grid point.
    second: Vec<f64>,
    /// First partials `(dE/dsigma_uu, dE/dsigma_ud, dE/dsigma_dd)` at every grid point (GGA only).
    first: Vec<f64>,
    /// Ground-state per-spin density gradient `grad_rho_spin[axis][g] = 0.5 * grad_rho_tot` (GGA only).
    grad_spin: [Vec<f64>; 3],
}

impl XcPointKernel {
    pub(super) fn build(
        solid: &Solid<f64>,
        state: &State<f64>,
        options: &Options,
        k_weights: &[f64],
        psi_k: &[CMat],
        dpsi_k: &[[CMat; 3]],
    ) -> Result<Self> {
        let def = mandacaru_models::functional(&options.functional)?;
        let kind = def.semilocal;
        let gradient = kind.gradient();
        let n_pts = solid.grid.len();
        let nk = k_weights.len();

        // Compute ground-state total density and gradient at every grid point
        let mut rho = vec![0.0f64; n_pts];
        let mut grho: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0f64; n_pts]);
        for ik in 0..nk {
            let wk = k_weights[ik];
            let psi = &psi_k[ik];
            let occs = &state.occupations[ik];
            for (p, &f) in occs.iter().enumerate() {
                if f <= 1e-14 {
                    continue;
                }
                let wf = wk * f;
                for g in 0..n_pts {
                    let v = psi[(g, p)];
                    rho[g] += wf * v.norm_sqr();
                }
                if gradient {
                    let wf2 = 2.0 * wf;
                    for a in 0..3 {
                        let dp = &dpsi_k[ik][a];
                        for g in 0..n_pts {
                            let v = psi[(g, p)];
                            let d = dp[(g, p)];
                            grho[a][g] += wf2 * (v.re * d.re + v.im * d.im);
                        }
                    }
                }
            }
        }

        let mut second = vec![0.0f64; n_pts * PACKED5];
        let mut first = vec![0.0f64; if gradient { 3 * n_pts } else { 0 }];
        let grad_spin: [Vec<f64>; 3] = if gradient {
            std::array::from_fn(|a| grho[a].iter().map(|&v| 0.5 * v).collect())
        } else {
            std::array::from_fn(|_| vec![])
        };

        for g in 0..n_pts {
            let up = 0.5 * rho[g];
            if rho[g] <= f64::WEIGHT_CUTOFF {
                continue;
            }
            let sig = if gradient {
                let s = grad_spin[0][g].powi(2) + grad_spin[1][g].powi(2) + grad_spin[2][g].powi(2);
                [s, s, s]
            } else {
                [0.0; 3]
            };
            let (_, fp, hess) = f64::point_hessian(kind, [up, up, sig[0], sig[1], sig[2]], false)?;
            let row = &mut second[g * PACKED5..(g + 1) * PACKED5];
            for i in 0..5 {
                for j in i..5 {
                    if (i < 2 && j < 2) || gradient {
                        row[packed5(i, j)] = hess[i][j];
                    }
                }
            }
            if gradient {
                first[3 * g] = fp[2];
                first[3 * g + 1] = fp[3];
                first[3 * g + 2] = fp[4];
            }
        }

        Ok(Self {
            gradient,
            n_pts,
            second,
            first,
            grad_spin,
        })
    }

    /// Apply the real local XC kernel to a real density perturbation `drho` (and optional `dgrad`),
    /// returning `(dv_xc_scalar, dv_xc_vector)` for the spin-restricted channel.
    fn apply_real(&self, drho: &[f64], dgrad: Option<&[Vec<f64>; 3]>) -> (Vec<f64>, [Vec<f64>; 3]) {
        let n = self.n_pts;
        let mut v_s = vec![0.0f64; n];
        let mut v_v: [Vec<f64>; 3] = if self.gradient {
            std::array::from_fn(|_| vec![0.0f64; n])
        } else {
            std::array::from_fn(|_| vec![])
        };
        for g in 0..n {
            let h = &self.second[g * PACKED5..(g + 1) * PACKED5];
            let dn = 0.5 * drho[g];
            let mut dx = [dn, dn, 0.0, 0.0, 0.0];
            if let (true, Some(dg)) = (self.gradient, dgrad) {
                for a in 0..3 {
                    let u = self.grad_spin[a][g];
                    let du = 0.5 * dg[a][g];
                    let term = 2.0 * u * du;
                    dx[2] += term;
                    dx[3] += term;
                    dx[4] += term;
                }
            }
            let mut resp = [0.0f64; 5];
            for i in 0..5 {
                let mut s = 0.0;
                for j in 0..5 {
                    s += h[packed5(i, j)] * dx[j];
                }
                resp[i] = s;
            }
            v_s[g] = resp[0];
            if let (true, Some(dg)) = (self.gradient, dgrad) {
                let f = &self.first[3 * g..3 * g + 3];
                for a in 0..3 {
                    let u = self.grad_spin[a][g];
                    let du = 0.5 * dg[a][g];
                    v_v[a][g] = 2.0 * resp[2] * u + 2.0 * f[0] * du + resp[3] * u + f[1] * du;
                }
            }
        }
        (v_s, v_v)
    }

    /// Apply the local XC kernel to a complex Bloch-modulated perturbation `(drho, dgrad)`.
    pub(super) fn apply_complex(
        &self,
        drho: &[C64],
        dgrad: Option<&[Vec<C64>; 3]>,
    ) -> (Vec<C64>, Option<[Vec<C64>; 3]>) {
        let dr_re: Vec<f64> = drho.iter().map(|z| z.re).collect();
        let dr_im: Vec<f64> = drho.iter().map(|z| z.im).collect();
        let (dg_re, dg_im) = match dgrad {
            Some(dg) => (
                Some(std::array::from_fn(|a| dg[a].iter().map(|z| z.re).collect::<Vec<f64>>())),
                Some(std::array::from_fn(|a| dg[a].iter().map(|z| z.im).collect::<Vec<f64>>())),
            ),
            None => (None, None),
        };
        let (vs_re, vv_re) = self.apply_real(&dr_re, dg_re.as_ref());
        let (vs_im, vv_im) = self.apply_real(&dr_im, dg_im.as_ref());
        let vs: Vec<C64> = vs_re
            .into_iter()
            .zip(vs_im)
            .map(|(r, i)| C64::new(r, i))
            .collect();
        let vv = if self.gradient {
            Some(std::array::from_fn(|a| {
                vv_re[a]
                    .iter()
                    .zip(vv_im[a].iter())
                    .map(|(&r, &i)| C64::new(r, i))
                    .collect()
            }))
        } else {
            None
        };
        (vs, vv)
    }
}

/// Evaluate band orbitals `psi_k[ik]` (`n_pts x m`) and optionally their gradients `dpsi_k[ik][3]`
/// at arbitrary fractional k-points `k_fracs` using `solid.bloch`.
pub(super) fn eval_band_orbitals(
    solid: &Solid<f64>,
    k_fracs: &[[f64; 3]],
    coeffs: &[CMat],
    need_grad: bool,
) -> (Vec<CMat>, Vec<[CMat; 3]>) {
    let n_pts = solid.grid.len();
    let nk = k_fracs.len();
    let m = solid.m();
    let mut psi: Vec<CMat> = (0..nk).map(|_| CMat::zeros(n_pts, m)).collect();
    let mut dpsi: Vec<[CMat; 3]> = if need_grad {
        (0..nk)
            .map(|_| std::array::from_fn(|_| CMat::zeros(n_pts, m)))
            .collect()
    } else {
        vec![]
    };

    // Stream chunks using Solid's BlochTable real-space evaluator, then project to arbitrary k_fracs
    let chunk_size = 256usize;
    let n_chunks = n_pts.div_ceil(chunk_size);
    let parts: Vec<_> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let first = ci * chunk_size;
            let end = (first + chunk_size).min(n_pts);
            let pts: Vec<usize> = (first..end).collect();
            let real = solid.bloch.eval_real(&solid.grid, &pts, need_grad);
            let mut loc_psi = Vec::with_capacity(nk);
            let mut loc_dpsi = Vec::with_capacity(if need_grad { nk } else { 0 });
            let mut buf = Bloch::zeros([0.0; 3], 0, 0, true, need_grad);
            for ik in 0..nk {
                // Check if k_fracs[ik] matches solid.kpoints[ik]; if so use project_k, else project_frac
                project_arbitrary_k(&solid.bloch, &real, k_fracs[ik], &mut buf);
                let (re, im) = buf.value.bands(&coeffs[ik]);
                let p_c = CMat::from_fn(pts.len(), m, |r, c| C64::new(re[(r, c)], im[(r, c)]));
                loc_psi.push(p_c);
                if need_grad {
                    let dp_c: [CMat; 3] = std::array::from_fn(|a| {
                        let (gre, gim) = buf.gradient[a].bands(&coeffs[ik]);
                        CMat::from_fn(pts.len(), m, |r, c| C64::new(gre[(r, c)], gim[(r, c)]))
                    });
                    loc_dpsi.push(dp_c);
                }
            }
            (first, pts.len(), loc_psi, loc_dpsi)
        })
        .collect();

    for (first, len, loc_psi, loc_dpsi) in parts {
        for ik in 0..nk {
            psi[ik].rows_mut(first, len).copy_from(&loc_psi[ik]);
            if need_grad {
                for a in 0..3 {
                    dpsi[ik][a].rows_mut(first, len).copy_from(&loc_dpsi[ik][a]);
                }
            }
        }
    }
    (psi, dpsi)
}

/// Project a `RealChunk<f64>` onto an arbitrary fractional k-point (whether on `solid.kpoints` or shifted `k+q`).
fn project_arbitrary_k(
    bloch: &crate::atom_centered::periodic::bloch::BlochTable<f64>,
    chunk: &crate::atom_centered::periodic::bloch::RealChunk<f64>,
    k_frac: [f64; 3],
    buf: &mut Bloch<f64>,
) {
    // Check if k_frac matches an existing solid.kpoints entry (fast path)
    for (ik, kp) in bloch.kpoints_slice().iter().enumerate() {
        let diff = (kp.fraction[0] - k_frac[0]).abs()
            + (kp.fraction[1] - k_frac[1]).abs()
            + (kp.fraction[2] - k_frac[2]).abs();
        if diff < 1e-12 {
            bloch.project_k(chunk, ik, buf);
            return;
        }
    }
    bloch.project_fraction(chunk, k_frac, buf);
}

/// Apply the symmetrized complex Hartree operator to a batch of complex Bloch-modulated densities
/// `drhos[batch][g]`, reusing `wave_phases` and spherical harmonics across all perturbations!
fn hartree_complex_batch(
    solid: &Solid<f64>,
    wave: Option<&Wave<f64>>,
    drhos: &[Vec<C64>],
) -> Result<Vec<Vec<C64>>> {
    let np = drhos.len();
    if np == 0 {
        return Ok(vec![]);
    }
    let n = drhos[0].len();
    match wave {
        None => {
            // Gamma point (q = 0): real Hartree acts independently on Re and Im parts
            drhos
                .iter()
                .map(|drho| {
                    let re: Vec<f64> = drho.iter().map(|z| z.re).collect();
                    let im: Vec<f64> = drho.iter().map(|z| z.im).collect();
                    let hr = solid.es.hartree(&solid.grid, &re)?;
                    let ar = solid.es.hartree_adjoint(&solid.grid, &re)?;
                    let im_norm: f64 = im.iter().map(|x| x * x).sum();
                    let (hi, ai) = if im_norm > 1e-28 {
                        (
                            solid.es.hartree(&solid.grid, &im)?,
                            solid.es.hartree_adjoint(&solid.grid, &im)?,
                        )
                    } else {
                        (vec![0.0; n], vec![0.0; n])
                    };
                    Ok((0..n)
                        .map(|g| C64::new(0.5 * (hr[g] + ar[g]), 0.5 * (hi[g] + ai[g])))
                        .collect())
                })
                .collect()
        }
        Some(w) => {
            let mut re_mat = DMatrix::<f64>::zeros(np, n);
            let mut im_mat = DMatrix::<f64>::zeros(np, n);
            for (b, row) in drhos.iter().enumerate() {
                for g in 0..n {
                    re_mat[(b, g)] = row[g].re;
                    im_mat[(b, g)] = row[g].im;
                }
            }
            let (hr, hi) = solid.es.hartree_wave(&solid.grid, w, (&re_mat, &im_mat))?;
            let (ar, ai) = solid.es.adjoint_wave(&solid.grid, w, (&re_mat, &im_mat))?;
            Ok((0..np)
                .map(|b| {
                    (0..n)
                        .map(|g| {
                            C64::new(
                                0.5 * (hr[(b, g)] + ar[(b, g)]),
                                0.5 * (hi[(b, g)] + ai[(b, g)]),
                            )
                        })
                        .collect()
                })
                .collect())
        }
    }
}

/// Band-basis divergence-free response factor $\chi_{mn} = \frac{f_n - f_m}{\varepsilon_n - \varepsilon_m}$
/// and Fermi-surface derivative $g_n = -\partial f/\partial \varepsilon$ for Fermi-Dirac / Gaussian smearing.
fn band_response_factor(
    e_n: f64,
    f_n: f64,
    e_m: f64,
    f_m: f64,
    smearing: f64,
    degeneracy: f64,
) -> (f64, f64, f64) {
    let g_of = |f: f64| -> f64 {
        if smearing > 0.0 {
            (f * (degeneracy - f) / (degeneracy * smearing)).max(0.0)
        } else {
            0.0
        }
    };
    let gn = g_of(f_n);
    let gm = g_of(f_m);
    let near = if smearing > 0.0 { 1e-3 * smearing } else { 1e-9 };
    let de = e_n - e_m;
    let chi = if de.abs() > near {
        (f_n - f_m) / de
    } else if smearing > 0.0 {
        -0.5 * (gn + gm)
    } else {
        0.0
    };
    (chi, gn, gm)
}

/// Converged self-consistent DFPT linear-response state for one Cartesian perturbation `p = 3*kappa + alpha`.
pub(super) struct PerturbationResponse {
    /// Band-basis first-order density matrix $\tilde{D}^{(1)}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub d1_band: Vec<CMat>,
    /// Band-basis energy-weighted first-order density matrix $\tilde{W}^{(1)}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub w1_band: Vec<CMat>,
    /// Total self-consistent AO first-order Hamiltonian $H^{(1),\text{tot}}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub h1_tot_ao: Vec<CMat>,
    /// Converged screening potential $\delta V_{\text{Hxc}}^{\text{scalar}}(\mathbf{r}; \mathbf{q})$.
    pub dv_hxc_scalar: Vec<C64>,
    /// Converged GGA screening flux $\delta \mathbf{v}_{\text{xc}}(\mathbf{r}; \mathbf{q})$ (None for LDA).
    pub dv_hxc_vector: Option<[Vec<C64>; 3]>,
    /// Converged coefficient density response $\delta\rho^{\text{coeff}}(\mathbf{r}; \mathbf{q})$.
    #[allow(dead_code)]
    pub drho_coeff: Vec<C64>,
    pub iterations: usize,
    pub residual: f64,
    pub converged: bool,
}

/// Pulay / Anderson DIIS mixer on a real packed state vector (packing real & imag parts of screening fields).
struct DiisMixer {
    max_hist: usize,
    beta: f64,
    xs: Vec<Vec<f64>>,
    rs: Vec<Vec<f64>>,
}

impl DiisMixer {
    fn new(max_hist: usize, beta: f64) -> Self {
        Self {
            max_hist,
            beta,
            xs: Vec::new(),
            rs: Vec::new(),
        }
    }

    fn mix(&mut self, x_in: Vec<f64>, f_out: &[f64]) -> Vec<f64> {
        let n = x_in.len();
        let r: Vec<f64> = (0..n).map(|i| f_out[i] - x_in[i]).collect();
        self.xs.push(x_in);
        self.rs.push(r);
        if self.xs.len() > self.max_hist {
            self.xs.remove(0);
            self.rs.remove(0);
        }
        let k = self.xs.len();
        if k == 1 {
            return (0..n)
                .map(|i| self.xs[0][i] + self.beta * self.rs[0][i])
                .collect();
        }
        let mut b = DMatrix::<f64>::zeros(k + 1, k + 1);
        for i in 0..k {
            for j in i..k {
                let dot: f64 = self.rs[i].iter().zip(&self.rs[j]).map(|(a, b)| a * b).sum();
                b[(i, j)] = dot;
                b[(j, i)] = dot;
            }
            b[(i, k)] = -1.0;
            b[(k, i)] = -1.0;
        }
        // Small Tikhonov regularization for numerical robustness
        let scale = (0..k).map(|i| b[(i, i)]).fold(0.0_f64, f64::max).max(1e-30);
        for i in 0..k {
            b[(i, i)] += 1e-12 * scale;
        }
        let mut rhs = DVector::<f64>::zeros(k + 1);
        rhs[k] = -1.0;
        let coeffs = match b.lu().solve(&rhs) {
            Some(sol) if sol.iter().all(|v| v.is_finite()) => sol,
            _ => {
                // Fallback to simple linear mixing of latest step
                let last = k - 1;
                return (0..n)
                    .map(|i| self.xs[last][i] + self.beta * self.rs[last][i])
                    .collect();
            }
        };
        let mut out = vec![0.0f64; n];
        for j in 0..k {
            let cj = coeffs[j];
            for i in 0..n {
                out[i] += cj * (self.xs[j][i] + self.beta * self.rs[j][i]);
            }
        }
        out
    }
}

/// Pack `(dv_scalar, dv_vector)` into a real vector for DIIS mixing.
fn pack_fields(vs: &[C64], vv: Option<&[Vec<C64>; 3]>) -> Vec<f64> {
    let extra = if vv.is_some() { 3 * vs.len() * 2 } else { 0 };
    let mut out = Vec::with_capacity(vs.len() * 2 + extra);
    for z in vs {
        out.push(z.re);
        out.push(z.im);
    }
    if let Some(v) = vv {
        for a in 0..3 {
            for z in &v[a] {
                out.push(z.re);
                out.push(z.im);
            }
        }
    }
    out
}

/// Unpack real vector back into `(dv_scalar, dv_vector)`.
fn unpack_fields(buf: &[f64], n_pts: usize, has_vec: bool) -> (Vec<C64>, Option<[Vec<C64>; 3]>) {
    let vs: Vec<C64> = (0..n_pts)
        .map(|g| C64::new(buf[2 * g], buf[2 * g + 1]))
        .collect();
    let vv = if has_vec {
        let base = 2 * n_pts;
        Some(std::array::from_fn(|a| {
            let off = base + a * 2 * n_pts;
            (0..n_pts)
                .map(|g| C64::new(buf[off + 2 * g], buf[off + 2 * g + 1]))
                .collect()
        }))
    } else {
        None
    };
    (vs, vv)
}

/// Solve the self-consistent Sternheimer / CPKS equations for all `3 * N_atoms` Cartesian
/// perturbations at wavevector `q_frac`, and assemble the variationally Hermitian
/// $\mathbf{q}$-dependent dynamical matrix $\tilde{\Phi}(\mathbf{q})$ (before $\mathbf{q}=\mathbf{0}$
/// on-site ASR subtraction).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_sternheimer_q(
    solid: &Solid<f64>,
    state: &State<f64>,
    options: &Options,
    xc_kernel: &XcPointKernel,
    q_frac: [f64; 3],
    k_weights: &[f64],
    coeffs_k: &[CMat],
    evals_k: &[Vec<f64>],
    occs_k: &[Vec<f64>],
    psi_k: &[CMat],
    dpsi_k: &[[CMat; 3]],
    coeffs_kq: &[CMat],
    evals_kq: &[Vec<f64>],
    occs_kq: &[Vec<f64>],
    psi_kq: &[CMat],
    dpsi_kq: &[[CMat; 3]],
    bare: &BarePerturbation,
    dfpt_tol: f64,
    dfpt_max_iter: usize,
) -> Result<(Vec<PerturbationResponse>, CMat)> {
    let n_pts = solid.grid.len();
    let n_pert = 3 * bare.n_atoms;
    let nk = bare.nk;
    let m = bare.m;
    let is_gamma = q_frac.iter().all(|&x| (x - x.round()).abs() < 1e-10);
    let wave = if is_gamma {
        None
    } else {
        Some(solid.es.wave(&solid.grid, q_frac))
    };
    let smearing = options.smearing;
    let degeneracy = state.degeneracy;

    // Precompute bare band-basis H1_bare and S1 for every perturbation & k-point
    let mut h1_bare_band = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut s1_band = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    for p in 0..n_pert {
        for ik in 0..nk {
            h1_bare_band[p][ik] = coeffs_kq[ik].adjoint() * &bare.h1_bare[p][ik] * &coeffs_k[ik];
            s1_band[p][ik] = coeffs_kq[ik].adjoint() * &bare.s1[p][ik] * &coeffs_k[ik];
        }
    }

    // Total Fermi-surface DOS weight for q=0 chemical potential shift
    let mut total_g_dos = 0.0;
    if is_gamma && smearing > 0.0 {
        for ik in 0..nk {
            for &f in &occs_k[ik] {
                total_g_dos += k_weights[ik] * (f * (degeneracy - f) / (degeneracy * smearing)).max(0.0);
            }
        }
    }

    // Solve all `n_pert` perturbations in lockstep so `hartree_wave` + `adjoint_wave` share
    // one trigonometric/harmonic pass across all perturbations (~3N_atoms speedup at q != 0!).
    let vh0_all = hartree_complex_batch(solid, wave.as_ref(), &bare.drho_basis)?;
    let mut dv_s_all: Vec<Vec<C64>> = Vec::with_capacity(n_pert);
    let mut dv_v_all: Vec<Option<[Vec<C64>; 3]>> = Vec::with_capacity(n_pert);
    for (p, vh0) in vh0_all.into_iter().enumerate() {
        let dgrad_b = xc_kernel.gradient.then(|| &bare.dgrad_basis[p]);
        let (vxc0_s, vxc0_v) = xc_kernel.apply_complex(&bare.drho_basis[p], dgrad_b);
        dv_s_all.push(vh0.into_iter().zip(vxc0_s).map(|(a, b)| a + b).collect());
        dv_v_all.push(vxc0_v);
    }

    let mut mixers: Vec<DiisMixer> = (0..n_pert).map(|_| DiisMixer::new(8, 0.5)).collect();
    let mut d1_all = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut w1_all = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut h1_tot_all = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut drho_coeff_all = vec![vec![C64::new(0.0, 0.0); n_pts]; n_pert];
    let mut iters_all = vec![0usize; n_pert];
    let mut res_all = vec![f64::INFINITY; n_pert];
    let mut conv_all = vec![false; n_pert];

    for iter in 0..dfpt_max_iter {
        solid.ctx.check_cancelled()?;
        let active: Vec<usize> = (0..n_pert).filter(|&p| !conv_all[p]).collect();
        if active.is_empty() {
            break;
        }

        // Steps 1-2: Band projection + Sternheimer density response for each active perturbation
        let mut drho_tot_batch = Vec::with_capacity(active.len());
        let mut dgrad_tot_batch: Vec<Option<[Vec<C64>; 3]>> = Vec::with_capacity(active.len());

        for &p in &active {
            iters_all[p] = iter + 1;
            let dv_s = &dv_s_all[p];
            let dv_v = &dv_v_all[p];
            let mut sum_diag_mu = C64::new(0.0, 0.0);
            for ik in 0..nk {
                let pkq = &psi_kq[ik];
                let pk = &psi_k[ik];
                let mut wpk = CMat::zeros(n_pts, m);
                for n_col in 0..m {
                    for g in 0..n_pts {
                        wpk[(g, n_col)] = pk[(g, n_col)] * (dv_s[g] * solid.weight[g]);
                    }
                }
                let mut dv_band = pkq.adjoint() * wpk;
                if let Some(vv) = dv_v {
                    for a in 0..3 {
                        let dpkq = &dpsi_kq[ik][a];
                        let dpk = &dpsi_k[ik][a];
                        let mut w1 = CMat::zeros(n_pts, m);
                        let mut w2 = CMat::zeros(n_pts, m);
                        for n_col in 0..m {
                            for g in 0..n_pts {
                                let wf = vv[a][g] * solid.weight[g];
                                w1[(g, n_col)] = dpk[(g, n_col)] * wf;
                                w2[(g, n_col)] = pk[(g, n_col)] * wf;
                            }
                        }
                        dv_band += pkq.adjoint() * w1 + dpkq.adjoint() * w2;
                    }
                }
                h1_tot_all[p][ik] = &h1_bare_band[p][ik] + dv_band;

                if is_gamma && total_g_dos > 1e-12 {
                    for n_b in 0..m {
                        let f = occs_k[ik][n_b];
                        let gn = (f * (degeneracy - f) / (degeneracy * smearing)).max(0.0);
                        if gn > 0.0 {
                            let eps_1 = h1_tot_all[p][ik][(n_b, n_b)]
                                - s1_band[p][ik][(n_b, n_b)] * evals_k[ik][n_b];
                            sum_diag_mu += eps_1 * (k_weights[ik] * gn);
                        }
                    }
                }
            }
            let dmu = if is_gamma && total_g_dos > 1e-12 {
                sum_diag_mu / total_g_dos
            } else {
                C64::new(0.0, 0.0)
            };

            drho_coeff_all[p].fill(C64::new(0.0, 0.0));
            let mut dgrad_coeff: Option<[Vec<C64>; 3]> = if xc_kernel.gradient {
                Some(std::array::from_fn(|_| vec![C64::new(0.0, 0.0); n_pts]))
            } else {
                None
            };

            for ik in 0..nk {
                let wk = k_weights[ik];
                let mut d1 = CMat::zeros(m, m);
                let mut w1 = CMat::zeros(m, m);
                let h1 = &h1_tot_all[p][ik];
                let s1 = &s1_band[p][ik];
                for m_b in 0..m {
                    let em = evals_kq[ik][m_b];
                    let fm = occs_kq[ik][m_b];
                    for n_b in 0..m {
                        let en = evals_k[ik][n_b];
                        let fn_ = occs_k[ik][n_b];
                        let (chi, gn, _) =
                            band_response_factor(en, fn_, em, fm, smearing, degeneracy);
                        let hmn = h1[(m_b, n_b)];
                        let smn = s1[(m_b, n_b)];
                        let e_avg = 0.5 * (en + em);
                        let f_avg = 0.5 * (fn_ + fm);
                        let mut d_val = (hmn - smn * e_avg) * chi - smn * f_avg;
                        let mut w_val = hmn * (f_avg + e_avg * chi)
                            - smn * (f_avg * (en + em) + 0.5 * (en * en + em * em) * chi);
                        if is_gamma && m_b == n_b && gn > 0.0 {
                            d_val += dmu * gn;
                            w_val += dmu * (gn * en);
                        }
                        d1[(m_b, n_b)] = d_val;
                        w1[(m_b, n_b)] = w_val;
                    }
                }
                let t_mat = &psi_kq[ik] * &d1;
                let pk = &psi_k[ik];
                for n_b in 0..m {
                    for g in 0..n_pts {
                        drho_coeff_all[p][g] += pk[(g, n_b)].conj() * t_mat[(g, n_b)] * wk;
                    }
                }
                if let Some(dgc) = &mut dgrad_coeff {
                    for a in 0..3 {
                        let dt_mat = &dpsi_kq[ik][a] * &d1;
                        let dpk = &dpsi_k[ik][a];
                        for n_b in 0..m {
                            for g in 0..n_pts {
                                dgc[a][g] += (dpk[(g, n_b)].conj() * t_mat[(g, n_b)]
                                    + pk[(g, n_b)].conj() * dt_mat[(g, n_b)])
                                    * wk;
                            }
                        }
                    }
                }
                d1_all[p][ik] = d1;
                w1_all[p][ik] = w1;
            }

            let drho_tot: Vec<C64> = (0..n_pts)
                .map(|g| drho_coeff_all[p][g] + bare.drho_basis[p][g])
                .collect();
            let dgrad_tot: Option<[Vec<C64>; 3]> = dgrad_coeff.map(|dgc| {
                std::array::from_fn(|a| {
                    (0..n_pts)
                        .map(|g| dgc[a][g] + bare.dgrad_basis[p][a][g])
                        .collect()
                })
            });
            drho_tot_batch.push(drho_tot);
            dgrad_tot_batch.push(dgrad_tot);
        }

        // Step 3: Batched complex Hartree + XC across ALL active perturbations in one pass!
        let vh_out_batch = hartree_complex_batch(solid, wave.as_ref(), &drho_tot_batch)?;
        for (idx, &p) in active.iter().enumerate() {
            let (vxc_s_out, vxc_v_out) =
                xc_kernel.apply_complex(&drho_tot_batch[idx], dgrad_tot_batch[idx].as_ref());
            let dv_s_out: Vec<C64> = vh_out_batch[idx]
                .iter()
                .zip(vxc_s_out)
                .map(|(&a, b)| a + b)
                .collect();
            let mut diff2 = 0.0;
            let mut norm2 = 0.0;
            for g in 0..n_pts {
                let wg = solid.weight[g];
                diff2 += wg * (dv_s_out[g] - dv_s_all[p][g]).norm_sqr();
                norm2 += wg * dv_s_out[g].norm_sqr();
            }
            let residual = (diff2 / norm2.max(1e-20)).sqrt();
            res_all[p] = residual;
            if residual < dfpt_tol {
                dv_s_all[p] = dv_s_out;
                dv_v_all[p] = vxc_v_out;
                conv_all[p] = true;
            } else {
                let x_in = pack_fields(&dv_s_all[p], dv_v_all[p].as_ref());
                let f_out = pack_fields(&dv_s_out, vxc_v_out.as_ref());
                let x_next = mixers[p].mix(x_in, &f_out);
                let (ns, nv) = unpack_fields(&x_next, n_pts, xc_kernel.gradient);
                dv_s_all[p] = ns;
                dv_v_all[p] = nv;
            }
        }
    }

    let mut responses = Vec::with_capacity(n_pert);
    for p in 0..n_pert {
        responses.push(PerturbationResponse {
            d1_band: std::mem::take(&mut d1_all[p]),
            w1_band: std::mem::take(&mut w1_all[p]),
            h1_tot_ao: std::mem::take(&mut h1_tot_all[p]),
            dv_hxc_scalar: std::mem::take(&mut dv_s_all[p]),
            dv_hxc_vector: dv_v_all[p].take(),
            drho_coeff: std::mem::take(&mut drho_coeff_all[p]),
            iterations: iters_all[p],
            residual: res_all[p],
            converged: conv_all[p],
        });
    }

    // Assemble the variationally Hermitian q-dependent force-constant matrix Phi_tilde(q):
    // Phi_tilde_{p_row, p_col}(q) =
    //   Phi^{ion,pair}_{p_row, p_col}(q)
    // + Phi^{cross-basis}_{p_row, p_col}(q)
    // + Phi^{basis-ext}_{p_row, p_col}(q)
    // + sum_k w_k sum_{m,n} [ D1_{p_col, mn} conj(H1_bare_{p_row, mn}) - W1_{p_col, mn} conj(S1_{p_row, mn}) ]
    // + int w_g [ conj(drho_basis[p_row]) * dv_hxc_scalar[p_col]
    //           + sum_a conj(dgrad_basis[p_row][a]) * dv_hxc_vector[p_col][a] ]
    let mut phi_tilde = &bare.phi_ion_pair + &bare.phi_cross_basis + &bare.phi_basis_ext;
    for pr in 0..n_pert {
        for pc in 0..n_pert {
            let mut resp_term = C64::new(0.0, 0.0);
            for ik in 0..nk {
                let wk = k_weights[ik];
                let d1 = &responses[pc].d1_band[ik];
                let w1 = &responses[pc].w1_band[ik];
                let hb = &h1_bare_band[pr][ik];
                let sb = &s1_band[pr][ik];
                let mut tr = C64::new(0.0, 0.0);
                for mb in 0..m {
                    for nb in 0..m {
                        tr += d1[(mb, nb)] * hb[(mb, nb)].conj()
                            - w1[(mb, nb)] * sb[(mb, nb)].conj();
                    }
                }
                resp_term += tr * wk;
            }
            // Basis-density x screening potential term
            let mut hxc_basis = C64::new(0.0, 0.0);
            let dr_b = &bare.drho_basis[pr];
            let dvs = &responses[pc].dv_hxc_scalar;
            for g in 0..n_pts {
                hxc_basis += dr_b[g].conj() * dvs[g] * solid.weight[g];
            }
            if let Some(dvv) = &responses[pc].dv_hxc_vector {
                for a in 0..3 {
                    let dgb = &bare.dgrad_basis[pr][a];
                    for g in 0..n_pts {
                        hxc_basis += dgb[g].conj() * dvv[a][g] * solid.weight[g];
                    }
                }
            }
            phi_tilde[(pr, pc)] += resp_term + hxc_basis;
        }
    }

    // Symmetrize Hermitian part (removes tiny ~1e-9 iterative residual asymmetry)
    let phi_herm = (&phi_tilde + phi_tilde.adjoint()) * C64::new(0.5, 0.0);
    Ok((responses, phi_herm))
}
