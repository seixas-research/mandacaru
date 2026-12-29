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

use super::perturbation::{add_carrying, czero, BarePerturbation, CMat, Carried};
use crate::atom_centered::periodic::bloch::Bloch;
use crate::atom_centered::periodic::ewald::Wave;
use crate::atom_centered::periodic::solid::{Options, Solid, State};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use rayon::prelude::*;

/// Packed upper triangle of the symmetric 5x5 semilocal Hessian (`up, down, uu, ud, dd`).
const PACKED5: usize = 15;
#[inline]
fn packed5(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 5 - a * (a + 1) / 2 + b
}

/// Precomputed ground-state semilocal XC second-derivative point kernel on `solid.grid`.
pub(super) struct XcPointKernel<R: MolecularReal> {
    pub gradient: bool,
    pub n_pts: usize,
    /// Packed 5x5 symmetric Hessian at every grid point.
    second: Vec<R>,
    /// First partials `(dE/dsigma_uu, dE/dsigma_ud, dE/dsigma_dd)` at every grid point (GGA only).
    first: Vec<R>,
    /// Ground-state per-spin density gradient `grad_rho_spin[axis][g] = 0.5 * grad_rho_tot` (GGA only).
    grad_spin: [Vec<R>; 3],
}

impl<R: MolecularReal> XcPointKernel<R> {
    pub(super) fn build(
        solid: &Solid<R>,
        state: &State<R>,
        options: &Options,
        k_weights: &[R],
        psi_k: &[CMat<R>],
        dpsi_k: &[[CMat<R>; 3]],
    ) -> Result<Self> {
        let half = R::constant(0.5);
        let two = R::constant(2.0);
        let empty = R::constant(1e-14);
        let def = mandacaru_models::functional(&options.functional)?;
        let kind = def.semilocal;
        let gradient = kind.gradient();
        let n_pts = solid.grid.len();
        let nk = k_weights.len();

        // Compute ground-state total density and gradient at every grid point
        let mut rho = vec![R::ZERO; n_pts];
        let mut grho: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n_pts]);
        for ik in 0..nk {
            let wk = k_weights[ik];
            let psi = &psi_k[ik];
            let occs = &state.occupations[ik];
            for (p, &f) in occs.iter().enumerate() {
                if f <= empty {
                    continue;
                }
                let wf = wk * f;
                for g in 0..n_pts {
                    let v = psi[(g, p)];
                    rho[g] += wf * v.norm_sqr();
                }
                if gradient {
                    let wf2 = two * wf;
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

        let mut second = vec![R::ZERO; n_pts * PACKED5];
        let mut first = vec![R::ZERO; if gradient { 3 * n_pts } else { 0 }];
        let grad_spin: [Vec<R>; 3] = if gradient {
            std::array::from_fn(|a| grho[a].iter().map(|&v| half * v).collect())
        } else {
            std::array::from_fn(|_| vec![])
        };

        for g in 0..n_pts {
            let up = half * rho[g];
            if rho[g] <= R::WEIGHT_CUTOFF {
                continue;
            }
            let sig = if gradient {
                let s = grad_spin[0][g].powi(2) + grad_spin[1][g].powi(2) + grad_spin[2][g].powi(2);
                [s, s, s]
            } else {
                [R::ZERO; 3]
            };
            let (_, fp, hess) = R::point_hessian(kind, [up, up, sig[0], sig[1], sig[2]], false)?;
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
    fn apply_real(&self, drho: &[R], dgrad: Option<&[Vec<R>; 3]>) -> (Vec<R>, [Vec<R>; 3]) {
        let n = self.n_pts;
        let half = R::constant(0.5);
        let two = R::constant(2.0);
        let mut v_s = vec![R::ZERO; n];
        let mut v_v: [Vec<R>; 3] = if self.gradient {
            std::array::from_fn(|_| vec![R::ZERO; n])
        } else {
            std::array::from_fn(|_| vec![])
        };
        for g in 0..n {
            let h = &self.second[g * PACKED5..(g + 1) * PACKED5];
            let dn = half * drho[g];
            let mut dx = [dn, dn, R::ZERO, R::ZERO, R::ZERO];
            if let (true, Some(dg)) = (self.gradient, dgrad) {
                for a in 0..3 {
                    let u = self.grad_spin[a][g];
                    let du = half * dg[a][g];
                    let term = two * u * du;
                    dx[2] += term;
                    dx[3] += term;
                    dx[4] += term;
                }
            }
            let mut resp = [R::ZERO; 5];
            for i in 0..5 {
                let mut s = R::ZERO;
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
                    let du = half * dg[a][g];
                    v_v[a][g] = two * resp[2] * u + two * f[0] * du + resp[3] * u + f[1] * du;
                }
            }
        }
        (v_s, v_v)
    }

    /// Apply the local XC kernel to a complex Bloch-modulated perturbation `(drho, dgrad)`.
    pub(super) fn apply_complex(
        &self,
        drho: &[Complex<R>],
        dgrad: Option<&[Vec<Complex<R>>; 3]>,
    ) -> (Vec<Complex<R>>, Option<[Vec<Complex<R>>; 3]>) {
        let dr_re: Vec<R> = drho.iter().map(|z| z.re).collect();
        let dr_im: Vec<R> = drho.iter().map(|z| z.im).collect();
        let (dg_re, dg_im) = match dgrad {
            Some(dg) => (
                Some(std::array::from_fn(|a| {
                    dg[a].iter().map(|z| z.re).collect::<Vec<R>>()
                })),
                Some(std::array::from_fn(|a| {
                    dg[a].iter().map(|z| z.im).collect::<Vec<R>>()
                })),
            ),
            None => (None, None),
        };
        let (vs_re, vv_re) = self.apply_real(&dr_re, dg_re.as_ref());
        let (vs_im, vv_im) = self.apply_real(&dr_im, dg_im.as_ref());
        let vs: Vec<Complex<R>> = vs_re
            .into_iter()
            .zip(vs_im)
            .map(|(r, i)| Complex::new(r, i))
            .collect();
        let vv = if self.gradient {
            Some(std::array::from_fn(|a| {
                vv_re[a]
                    .iter()
                    .zip(vv_im[a].iter())
                    .map(|(&r, &i)| Complex::new(r, i))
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
pub(super) fn eval_band_orbitals<R: MolecularReal>(
    solid: &Solid<R>,
    k_fracs: &[[f64; 3]],
    coeffs: &[CMat<R>],
    need_grad: bool,
) -> (Vec<CMat<R>>, Vec<[CMat<R>; 3]>) {
    let n_pts = solid.grid.len();
    let nk = k_fracs.len();
    let m = solid.m();
    let mut psi: Vec<CMat<R>> = (0..nk).map(|_| CMat::zeros(n_pts, m)).collect();
    let mut dpsi: Vec<[CMat<R>; 3]> = if need_grad {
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
                let p_c = CMat::from_fn(pts.len(), m, |r, c| Complex::new(re[(r, c)], im[(r, c)]));
                loc_psi.push(p_c);
                if need_grad {
                    let dp_c: [CMat<R>; 3] = std::array::from_fn(|a| {
                        let (gre, gim) = buf.gradient[a].bands(&coeffs[ik]);
                        CMat::from_fn(pts.len(), m, |r, c| Complex::new(gre[(r, c)], gim[(r, c)]))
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

/// Project a real-space chunk onto an arbitrary fractional k-point (on `solid.kpoints` or shifted `k+q`).
fn project_arbitrary_k<R: MolecularReal>(
    bloch: &crate::atom_centered::periodic::bloch::BlochTable<R>,
    chunk: &crate::atom_centered::periodic::bloch::RealChunk<R>,
    k_frac: [f64; 3],
    buf: &mut Bloch<R>,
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
fn hartree_complex_batch<R: MolecularReal>(
    solid: &Solid<R>,
    wave: Option<&Wave<R>>,
    drhos: &[Vec<Complex<R>>],
) -> Result<Vec<Vec<Complex<R>>>> {
    let half = R::constant(0.5);
    let np = drhos.len();
    if np == 0 {
        return Ok(vec![]);
    }
    let n = drhos[0].len();
    match wave {
        None => {
            // Gamma point (q = 0): real Hartree acts independently on Re and Im parts, all of
            // them through one pass of the lattice map (the bits of one density at a time).
            let imaginary: Vec<bool> = drhos
                .iter()
                .map(|d| d.iter().map(|z| z.im * z.im).sum::<R>() > R::constant(1e-28))
                .collect();
            let mut rows: Vec<(usize, bool)> = vec![];
            for (b, &complex) in imaginary.iter().enumerate() {
                rows.push((b, false));
                if complex {
                    rows.push((b, true));
                }
            }
            let densities = DMatrix::<R>::from_fn(rows.len(), n, |r, g| {
                let (b, im) = rows[r];
                if im {
                    drhos[b][g].im
                } else {
                    drhos[b][g].re
                }
            });
            let many = solid
                .es
                .mean_potential_exact(&solid.grid, &densities, None)?;
            let potential = |r: usize| -> Result<Vec<R>> {
                match &many {
                    Some(v) => Ok((0..n).map(|g| v[(r, g)]).collect()),
                    // The cached tables of the images: one density at a time.
                    None => {
                        let x: Vec<R> = densities.row(r).iter().copied().collect();
                        let h = solid.es.hartree(&solid.grid, &x)?;
                        let adjoint = solid.es.hartree_adjoint(&solid.grid, &x)?;
                        Ok(h.iter()
                            .zip(&adjoint)
                            .map(|(&h, &a)| half * (h + a))
                            .collect())
                    }
                }
            };
            let mut next = 0;
            imaginary
                .iter()
                .map(|&complex| {
                    let vr = potential(next)?;
                    let vi = if complex {
                        potential(next + 1)?
                    } else {
                        vec![R::ZERO; n]
                    };
                    next += 1 + usize::from(complex);
                    Ok((0..n).map(|g| Complex::new(vr[g], vi[g])).collect())
                })
                .collect()
        }
        Some(w) => {
            let mut re_mat = DMatrix::<R>::zeros(np, n);
            let mut im_mat = DMatrix::<R>::zeros(np, n);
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
                            Complex::new(
                                half * (hr[(b, g)] + ar[(b, g)]),
                                half * (hi[(b, g)] + ai[(b, g)]),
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
fn band_response_factor<R: MolecularReal>(
    e_n: R,
    f_n: R,
    e_m: R,
    f_m: R,
    smearing: R,
    degeneracy: R,
) -> (R, R, R) {
    let g_of = |f: R| -> R { fermi_slope(f, smearing, degeneracy) };
    let gn = g_of(f_n);
    let gm = g_of(f_m);
    let near = if smearing > R::ZERO {
        R::constant(1e-3) * smearing
    } else {
        R::constant(1e-9)
    };
    let de = e_n - e_m;
    let chi = if de.mag() > near {
        (f_n - f_m) / de
    } else if smearing > R::ZERO {
        R::constant(-0.5) * (gn + gm)
    } else {
        R::ZERO
    };
    (chi, gn, gm)
}

/// `-df/de` from the occupation itself (zero without smearing, never negative).
fn fermi_slope<R: MolecularReal>(f: R, smearing: R, degeneracy: R) -> R {
    if smearing <= R::ZERO {
        return R::ZERO;
    }
    let g = f * (degeneracy - f) / (degeneracy * smearing);
    if g > R::ZERO {
        g
    } else {
        R::ZERO
    }
}

/// Converged self-consistent DFPT linear-response state for one Cartesian perturbation `p = 3*kappa + alpha`.
pub(super) struct PerturbationResponse<R: MolecularReal> {
    /// Band-basis first-order density matrix $\tilde{D}^{(1)}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub d1_band: Vec<CMat<R>>,
    /// Band-basis energy-weighted first-order density matrix $\tilde{W}^{(1)}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub w1_band: Vec<CMat<R>>,
    /// Total self-consistent AO first-order Hamiltonian $H^{(1),\text{tot}}(\mathbf{k}+\mathbf{q}, \mathbf{k})$.
    pub h1_tot_ao: Vec<CMat<R>>,
    /// Converged screening potential $\delta V_{\text{Hxc}}^{\text{scalar}}(\mathbf{r}; \mathbf{q})$.
    pub dv_hxc_scalar: Vec<Complex<R>>,
    /// Converged GGA screening flux $\delta \mathbf{v}_{\text{xc}}(\mathbf{r}; \mathbf{q})$ (None for LDA).
    pub dv_hxc_vector: Option<[Vec<Complex<R>>; 3]>,
    /// Converged coefficient density response $\delta\rho^{\text{coeff}}(\mathbf{r}; \mathbf{q})$.
    #[allow(dead_code)]
    pub drho_coeff: Vec<Complex<R>>,
    pub iterations: usize,
    pub residual: R,
    pub converged: bool,
}

/// Pulay / Anderson DIIS mixer on a real packed state vector (packing real & imag parts of screening fields).
struct DiisMixer<R> {
    max_hist: usize,
    beta: R,
    xs: Vec<Vec<R>>,
    rs: Vec<Vec<R>>,
}

impl<R: MolecularReal> DiisMixer<R> {
    fn new(max_hist: usize, beta: R) -> Self {
        Self {
            max_hist,
            beta,
            xs: Vec::new(),
            rs: Vec::new(),
        }
    }

    fn mix(&mut self, x_in: Vec<R>, f_out: &[R]) -> Vec<R> {
        let n = x_in.len();
        let r: Vec<R> = (0..n).map(|i| f_out[i] - x_in[i]).collect();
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
        let mut b = DMatrix::<R>::zeros(k + 1, k + 1);
        for i in 0..k {
            for j in i..k {
                let dot: R = self.rs[i]
                    .iter()
                    .zip(&self.rs[j])
                    .map(|(&a, &b)| a * b)
                    .sum();
                b[(i, j)] = dot;
                b[(j, i)] = dot;
            }
            b[(i, k)] = -R::ONE;
            b[(k, i)] = -R::ONE;
        }
        // Small Tikhonov regularization for numerical robustness; below ten rounding units
        // it would not change the diagonal (the unit is zero at float64).
        let mut scale = R::constant(1e-30);
        for i in 0..k {
            if b[(i, i)] > scale {
                scale = b[(i, i)];
            }
        }
        let mut ridge = R::constant(1e-12);
        let floor = R::constant(10.0) * R::TOLERANCE_UNIT;
        if floor > ridge {
            ridge = floor;
        }
        for i in 0..k {
            b[(i, i)] += ridge * scale;
        }
        let mut rhs = DVector::<R>::zeros(k + 1);
        rhs[k] = -R::ONE;
        let coeffs = match b.lu().solve(&rhs) {
            Some(sol) if sol.iter().all(|v| v.is_finite_value()) => sol,
            _ => {
                // Fallback to simple linear mixing of latest step
                let last = k - 1;
                return (0..n)
                    .map(|i| self.xs[last][i] + self.beta * self.rs[last][i])
                    .collect();
            }
        };
        let mut out = vec![R::ZERO; n];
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
fn pack_fields<R: MolecularReal>(vs: &[Complex<R>], vv: Option<&[Vec<Complex<R>>; 3]>) -> Vec<R> {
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
#[allow(clippy::type_complexity)]
fn unpack_fields<R: MolecularReal>(
    buf: &[R],
    n_pts: usize,
    has_vec: bool,
) -> (Vec<Complex<R>>, Option<[Vec<Complex<R>>; 3]>) {
    let vs: Vec<Complex<R>> = (0..n_pts)
        .map(|g| Complex::new(buf[2 * g], buf[2 * g + 1]))
        .collect();
    let vv = if has_vec {
        let base = 2 * n_pts;
        Some(std::array::from_fn(|a| {
            let off = base + a * 2 * n_pts;
            (0..n_pts)
                .map(|g| Complex::new(buf[off + 2 * g], buf[off + 2 * g + 1]))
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
pub(super) fn solve_sternheimer_q<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    options: &Options,
    xc_kernel: &XcPointKernel<R>,
    q_frac: [f64; 3],
    k_weights: &[R],
    coeffs_k: &[CMat<R>],
    evals_k: &[Vec<R>],
    occs_k: &[Vec<R>],
    psi_k: &[CMat<R>],
    dpsi_k: &[[CMat<R>; 3]],
    coeffs_kq: &[CMat<R>],
    evals_kq: &[Vec<R>],
    occs_kq: &[Vec<R>],
    psi_kq: &[CMat<R>],
    dpsi_kq: &[[CMat<R>; 3]],
    bare: &BarePerturbation<R>,
    dfpt_tol: f64,
    dfpt_max_iter: usize,
) -> Result<(Vec<PerturbationResponse<R>>, Carried<R>)> {
    // A relative residual below 200 rounding units is not resolved (zero unit at float64).
    let mut tolerance = R::constant(dfpt_tol);
    let floor = R::constant(200.0) * R::TOLERANCE_UNIT;
    if floor > tolerance {
        tolerance = floor;
    }
    let half = R::constant(0.5);
    let slope_floor = R::constant(1e-12);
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
    let smearing = R::constant(options.smearing);
    let degeneracy = R::constant(state.degeneracy);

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
    let mut total_g_dos = R::ZERO;
    if is_gamma && smearing > R::ZERO {
        for ik in 0..nk {
            for &f in &occs_k[ik] {
                total_g_dos += k_weights[ik] * fermi_slope(f, smearing, degeneracy);
            }
        }
    }

    // Solve all `n_pert` perturbations in lockstep so `hartree_wave` + `adjoint_wave` share
    // one trigonometric/harmonic pass across all perturbations (~3N_atoms speedup at q != 0!).
    let vh0_all = hartree_complex_batch(solid, wave.as_ref(), &bare.drho_basis)?;
    let mut dv_s_all: Vec<Vec<Complex<R>>> = Vec::with_capacity(n_pert);
    let mut dv_v_all: Vec<Option<[Vec<Complex<R>>; 3]>> = Vec::with_capacity(n_pert);
    for (p, vh0) in vh0_all.into_iter().enumerate() {
        let dgrad_b = xc_kernel.gradient.then(|| &bare.dgrad_basis[p]);
        let (vxc0_s, vxc0_v) = xc_kernel.apply_complex(&bare.drho_basis[p], dgrad_b);
        dv_s_all.push(vh0.into_iter().zip(vxc0_s).map(|(a, b)| a + b).collect());
        dv_v_all.push(vxc0_v);
    }

    let mut mixers: Vec<DiisMixer<R>> = (0..n_pert).map(|_| DiisMixer::new(8, half)).collect();
    let mut d1_all = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut w1_all = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut h1_tot_all = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut drho_coeff_all = vec![vec![czero::<R>(); n_pts]; n_pert];
    let mut iters_all = vec![0usize; n_pert];
    let mut res_all = vec![R::constant(f64::INFINITY); n_pert];
    let mut conv_all = vec![false; n_pert];

    for iter in 0..dfpt_max_iter {
        solid.ctx.check_cancelled()?;
        let active: Vec<usize> = (0..n_pert).filter(|&p| !conv_all[p]).collect();
        if active.is_empty() {
            break;
        }

        // Steps 1-2: Band projection + Sternheimer density response for each active perturbation
        let mut drho_tot_batch = Vec::with_capacity(active.len());
        let mut dgrad_tot_batch: Vec<Option<[Vec<Complex<R>>; 3]>> =
            Vec::with_capacity(active.len());

        for &p in &active {
            iters_all[p] = iter + 1;
            let dv_s = &dv_s_all[p];
            let dv_v = &dv_v_all[p];
            let mut sum_diag_mu = czero::<R>();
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

                if is_gamma && total_g_dos > slope_floor {
                    for n_b in 0..m {
                        let gn = fermi_slope(occs_k[ik][n_b], smearing, degeneracy);
                        if gn > R::ZERO {
                            let eps_1 = h1_tot_all[p][ik][(n_b, n_b)]
                                - s1_band[p][ik][(n_b, n_b)] * evals_k[ik][n_b];
                            sum_diag_mu += eps_1 * (k_weights[ik] * gn);
                        }
                    }
                }
            }
            let dmu = if is_gamma && total_g_dos > slope_floor {
                sum_diag_mu / total_g_dos
            } else {
                czero::<R>()
            };

            drho_coeff_all[p].fill(czero());
            let mut dgrad_coeff: Option<[Vec<Complex<R>>; 3]> = if xc_kernel.gradient {
                Some(std::array::from_fn(|_| vec![czero(); n_pts]))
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
                        let e_avg = half * (en + em);
                        let f_avg = half * (fn_ + fm);
                        let mut d_val = (hmn - smn * e_avg) * chi - smn * f_avg;
                        let mut w_val = hmn * (f_avg + e_avg * chi)
                            - smn * (f_avg * (en + em) + half * (en * en + em * em) * chi);
                        if is_gamma && m_b == n_b && gn > R::ZERO {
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

            let drho_tot: Vec<Complex<R>> = (0..n_pts)
                .map(|g| drho_coeff_all[p][g] + bare.drho_basis[p][g])
                .collect();
            let dgrad_tot: Option<[Vec<Complex<R>>; 3]> = dgrad_coeff.map(|dgc| {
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
            let dv_s_out: Vec<Complex<R>> = vh_out_batch[idx]
                .iter()
                .zip(vxc_s_out)
                .map(|(&a, b)| a + b)
                .collect();
            let mut diff2 = R::ZERO;
            let mut norm2 = R::ZERO;
            for g in 0..n_pts {
                let wg = solid.weight[g];
                diff2 += wg * (dv_s_out[g] - dv_s_all[p][g]).norm_sqr();
                norm2 += wg * dv_s_out[g].norm_sqr();
            }
            let smallest = R::constant(1e-20);
            let residual = (diff2 / if norm2 > smallest { norm2 } else { smallest }).sqrt();
            res_all[p] = residual;
            if residual < tolerance {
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
    let mut phi_tilde = Carried::zeros(n_pert);
    phi_tilde.high.copy_from(&bare.phi_ion_pair);
    phi_tilde.merge(&bare.phi_cross_basis);
    phi_tilde.merge(&bare.phi_basis_ext);
    for pr in 0..n_pert {
        for pc in 0..n_pert {
            let mut resp_term = czero::<R>();
            for ik in 0..nk {
                let wk = k_weights[ik];
                let d1 = &responses[pc].d1_band[ik];
                let w1 = &responses[pc].w1_band[ik];
                let hb = &h1_bare_band[pr][ik];
                let sb = &s1_band[pr][ik];
                let mut tr = czero::<R>();
                for mb in 0..m {
                    for nb in 0..m {
                        tr +=
                            d1[(mb, nb)] * hb[(mb, nb)].conj() - w1[(mb, nb)] * sb[(mb, nb)].conj();
                    }
                }
                resp_term += tr * wk;
            }
            // Basis-density x screening potential term
            let mut hxc_basis = czero::<R>();
            let mut hxc_low = czero::<R>();
            let dr_b = &bare.drho_basis[pr];
            let dvs = &responses[pc].dv_hxc_scalar;
            for g in 0..n_pts {
                let term = dr_b[g].conj() * dvs[g] * solid.weight[g];
                add_carrying(&mut hxc_basis, &mut hxc_low, term);
            }
            if let Some(dvv) = &responses[pc].dv_hxc_vector {
                for a in 0..3 {
                    let dgb = &bare.dgrad_basis[pr][a];
                    for g in 0..n_pts {
                        let term = dgb[g].conj() * dvv[a][g] * solid.weight[g];
                        add_carrying(&mut hxc_basis, &mut hxc_low, term);
                    }
                }
            }
            phi_tilde.add((pr, pc), resp_term + hxc_basis);
            phi_tilde.low[(pr, pc)] += hxc_low;
        }
    }

    // Symmetrize Hermitian part (removes tiny ~1e-9 iterative residual asymmetry)
    Ok((responses, phi_tilde.hermitian()))
}
