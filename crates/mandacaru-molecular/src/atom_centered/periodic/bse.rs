//! High-efficiency Bethe–Salpeter Equation (BSE) for periodic all-electron `NAO` crystals
//! using RI-V auxiliary-basis static RPA screening $W(\mathbf{q}, 0)$ from [`super::gw`].
//!
//! Computes bound excitons (optical absorption enhancement & exciton binding energies) and the
//! macroscopic excitonic dielectric tensor $\varepsilon_{\alpha\beta}(\omega)$ in both the
//! Tamm–Dancoff approximation (TDA) and the full resonant/antiresonant Casida form:
//!
//! ```text
//! H_{t t'} = D_t delta_{t t'} + K^x_{t t'} - K^d_{t t'},
//! K^x_{t t'} = (g / N_k) sum_P B^P_{vc}(k, 0)^* B^P_{v'c'}(k', 0)           (singlets),
//! K^d_{t t'} = (1 / N_k) sum_{PQ} B^P_{vv'}(k, q)^* eps^{-1}_{PQ}(q, 0) B^Q_{cc'}(k, q)
//!            + delta_{k k'} delta_{v v'} delta_{c c'} W_head(0),
//! ```
//!
//! Supports spin-restricted (singlet & triplet), collinear spin-polarized, and spinor SOC
//! crystals, explicit `qp_eigenvalues` from `G0W0` or a scissor shift, dense diagonalization,
//! and real-embedded Davidson + Haydock Lanczos for large transition spaces.

use super::{
    driver::Held,
    gw::{compute_screening, pair_densities_block, with_full_mesh, RiScreening},
    response::{Response, Root},
};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{
    davidson::{self, Symmetric},
    gemm::real_product,
    lanczos,
    linalg::eigen,
    Context, Error, Result,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::Arc;

type Matrix<R> = DMatrix<Complex<R>>;

/// Maximum transition space solved via full dense diagonalization before switching to Davidson + Haydock.
const DENSE_LIMIT: usize = 2000;
/// Maximum transition space for the dense `2N x 2N` full Casida coupling problem.
const COUPLING_LIMIT: usize = 1000;
/// Default Krylov subspace dimension for Haydock Lanczos optical spectra.
const DEFAULT_KRYLOV: usize = 300;

/// Configuration for a periodic `NAO` BSE calculation.
#[derive(Clone, Debug)]
pub struct BseRequest {
    /// Tamm–Dancoff approximation (`true`) or full resonant/antiresonant Casida (`false`).
    pub tda: bool,
    /// Spin-restricted triplet (`K^x = 0`); refused on spin-polarized or spinor crystals.
    pub triplet: bool,
    /// Number of lowest excitonic roots to report (0: all for dense, 10 for Davidson).
    pub roots: usize,
    /// Optional `(valence, conduction)` band window around the gap (`None`: all bands).
    pub window: Option<(usize, usize)>,
    /// Scissor shift (Hartree) applied to conduction bands when `qp_eigenvalues` is `None`.
    pub scissor: f64,
    /// Optional full-mesh QP eigenvalues `[ch * nk + k][band]` (Hartree) from `gw::g0w0`.
    pub qp_eigenvalues: Option<Vec<Vec<f64>>>,
    /// Krylov iterations for Haydock Lanczos when using iterative mode.
    pub krylov: usize,
}

impl Default for BseRequest {
    fn default() -> Self {
        Self {
            tda: true,
            triplet: false,
            roots: 10,
            window: None,
            scissor: 0.0,
            qp_eigenvalues: None,
            krylov: DEFAULT_KRYLOV,
        }
    }
}

/// Complete periodic `NAO` BSE output (exciton roots + optional Haydock spectrum hooks).
pub struct BseSolution {
    pub response: Response,
    ctx: Context,
    /// Exact macroscopic dielectric tensor at requested frequencies when solved iteratively
    /// via Haydock Lanczos (`None` when all dense roots are present in `response.roots`).
    haydock_hamiltonian: Option<DMatrix<Complex<f64>>>,
    haydock_dipoles: Vec<[Complex<f64>; 3]>,
    haydock_prefactor: f64,
    krylov: usize,
}

impl BseSolution {
    /// Evaluate the excitonic macroscopic dielectric tensor `eps_{ab}(omega + i eta)` on a
    /// frequency grid `energies_ha` (Hartree) with Lorentzian broadening `damping_ha` (Hartree).
    pub fn dielectric_tensor(
        &self,
        energies_ha: &[f64],
        damping_ha: f64,
    ) -> Result<Vec<[[Complex<f64>; 3]; 3]>> {
        if !(damping_ha.is_finite() && damping_ha > 0.0) {
            return Err(invalid("dielectric damping must be positive and finite"));
        }
        if let Some(h) = &self.haydock_hamiltonian {
            return haydock_dielectric(
                &self.ctx,
                h,
                &self.haydock_dipoles,
                self.haydock_prefactor,
                energies_ha,
                damping_ha,
                self.krylov,
            );
        }
        // Sum-over-exciton-states formula from `response.roots` (exact for dense TDA & Casida).
        let scale = 4.0 * PI / self.response.volume;
        let mut out = Vec::with_capacity(energies_ha.len());
        for &w in energies_ha {
            let z = Complex::new(w, damping_ha);
            let mut eps = [[Complex::new(0.0, 0.0); 3]; 3];
            for a in 0..3 {
                eps[a][a] = Complex::new(1.0, 0.0);
            }
            for root in &self.response.roots {
                let e = root.energy;
                if e <= 1e-9 {
                    continue;
                }
                let inv_e2 = 1.0 / (e * e);
                let res = Complex::new(1.0, 0.0) / (z - Complex::new(e, 0.0));
                let anti = Complex::new(1.0, 0.0) / (z + Complex::new(e, 0.0));
                for a in 0..3 {
                    for b in 0..3 {
                        let p_ab = root.moment[a] * root.moment[b].conj() * inv_e2;
                        let p_ba = root.moment[a].conj() * root.moment[b] * inv_e2;
                        eps[a][b] -= scale * (p_ab * res - p_ba * anti);
                    }
                }
            }
            out.push(eps);
        }
        Ok(out)
    }
}

#[derive(Clone, Copy)]
struct Transition {
    ch: usize,
    k: usize,
    v: usize,
    c: usize,
}

/// Real-embedded Hermitian operator for `mandacaru_math::davidson`:
/// `[[Re H, -Im H], [Im H, Re H]]` with `Re H` and `Im H` pre-split once instead of per matvec.
struct EmbeddedHermitian {
    h_re: DMatrix<f64>,
    h_im: DMatrix<f64>,
    diag: Vec<f64>,
}

impl EmbeddedHermitian {
    fn new(h: &DMatrix<Complex<f64>>, diag: Vec<f64>) -> Self {
        let n = h.nrows();
        let h_re = DMatrix::from_fn(n, n, |i, j| h[(i, j)].re);
        let h_im = DMatrix::from_fn(n, n, |i, j| h[(i, j)].im);
        Self { h_re, h_im, diag }
    }
}

impl Symmetric<f64> for EmbeddedHermitian {
    fn dimension(&self) -> usize {
        2 * self.h_re.nrows()
    }

    fn diagonal(&self) -> Vec<f64> {
        self.diag.clone()
    }

    fn apply(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let n = self.h_re.nrows();
        let cols = block.ncols();
        let x_re = block.rows(0, n).into_owned();
        let x_im = block.rows(n, n).into_owned();
        let y_re = real_product(&self.h_re, &x_re) - real_product(&self.h_im, &x_im);
        let y_im = real_product(&self.h_re, &x_im) + real_product(&self.h_im, &x_re);
        Ok(DMatrix::from_fn(2 * n, cols, |i, j| {
            if i < n {
                y_re[(i, j)]
            } else {
                y_im[(i - n, j)]
            }
        }))
    }
}

/// Solve the periodic `NAO` Bethe–Salpeter Equation on a converged [`Held`] crystal state.
pub fn bse<R: MolecularReal>(held: &Held<R>, request: &BseRequest) -> Result<BseSolution> {
    Ok(bse_cached(held, request, None)?.0)
}

/// Solve periodic `NAO` BSE, reusing a cached [`RiScreening`] (e.g., from [`super::gw::g0w0_cached`])
/// when provided so chaining `G0W0 -> BSE (singlet/triplet/dielectric)` computes the RI-V screening once.
pub fn bse_cached<R: MolecularReal>(
    held: &Held<R>,
    request: &BseRequest,
    cached: Option<&Arc<RiScreening<R>>>,
) -> Result<(BseSolution, Arc<RiScreening<R>>)> {
    with_full_mesh(held, |basis, data| {
        if request.triplet && (data.channels > 1 || data.spinor) {
            return Err(Error::Unsupported(
            "spin='triplet' is only defined for spin-restricted crystals; spin-polarized and spinor BSE already include all spin excitations"
                .into(),
        ));
        }
        if !request.scissor.is_finite() {
            return Err(invalid("BSE scissor shift must be finite"));
        }

        let nk = data.nk();
        let screening: Arc<RiScreening<R>> = match cached {
            Some(s) => s.clone(),
            None => Arc::new(compute_screening(basis, data, 1.0, false)?),
        };

        // Build effective quasiparticle eigenvalues `[ch][k][band]`.
        let qp_evals: Vec<Vec<Vec<f64>>> = if let Some(ref qp) = request.qp_eigenvalues {
            if qp.len() != data.channels * nk {
                return Err(invalid(format!(
                    "qp_eigenvalues has {} blocks, expected {} (channels * nk)",
                    qp.len(),
                    data.channels * nk
                )));
            }
            (0..data.channels)
                .map(|ch| {
                    (0..nk)
                        .map(|k| {
                            let row = &qp[ch * nk + k];
                            if row.len() != data.n_bands {
                                return Err(invalid(
                                    "qp_eigenvalues band count does not match crystal",
                                ));
                            }
                            Ok(row.clone())
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..data.channels)
                .map(|ch| {
                    let nv = data.occ_count[ch];
                    (0..nk)
                        .map(|k| {
                            data.eigenvalues[ch][k]
                                .iter()
                                .enumerate()
                                .map(|(b, &e)| if b >= nv { e + request.scissor } else { e })
                                .collect()
                        })
                        .collect()
                })
                .collect()
        };

        // Build transition index table and per-channel windows.
        let mut windows: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(data.channels);
        let mut transitions: Vec<Transition> = Vec::new();
        let mut band_counts: Vec<(usize, usize)> = Vec::with_capacity(data.channels);

        for ch in 0..data.channels {
            let nv = data.occ_count[ch];
            let nc = data.n_bands - nv;
            let (v_win, c_win) = match request.window {
                Some((vw, cw)) => (vw.min(nv).max(1), cw.min(nc).max(1)),
                None => (nv, nc),
            };
            let v_start = nv - v_win;
            let c_start = nv;
            windows.push((v_start, v_win, c_start, c_win));
            band_counts.push((v_win, c_win));
            for k in 0..nk {
                for vl in 0..v_win {
                    for cl in 0..c_win {
                        transitions.push(Transition {
                            ch,
                            k,
                            v: v_start + vl,
                            c: c_start + cl,
                        });
                    }
                }
            }
        }

        let n_trans = transitions.len();
        if n_trans == 0 {
            return Err(invalid("BSE transition space is empty"));
        }
        if !request.tda && n_trans > COUPLING_LIMIT {
            return Err(Error::Unsupported(format!(
            "full Casida BSE supports up to {COUPLING_LIMIT} transitions (got {n_trans}); use approximation='tda' or narrow the band window"
        )));
        }

        // Diagonal energies D_t and velocity-rescaled momentum matrix elements p_t = <v|p|c>.
        let mut diag_e = vec![0.0f64; n_trans];
        let mut p_vc: Vec<[Complex<f64>; 3]> = vec![[Complex::new(0.0, 0.0); 3]; n_trans];
        let mut onset = f64::INFINITY;

        let band_p: Vec<Vec<[Matrix<R>; 3]>> = (0..data.channels)
            .map(|ch| (0..nk).map(|k| data.band_momenta(ch, k)).collect())
            .collect();

        for (ti, t) in transitions.iter().enumerate() {
            let de_qp = qp_evals[t.ch][t.k][t.c] - qp_evals[t.ch][t.k][t.v];
            let de_ks = data.eigenvalues[t.ch][t.k][t.c] - data.eigenvalues[t.ch][t.k][t.v];
            if de_qp <= 1e-8 {
                return Err(invalid("BSE requires a positive quasiparticle band gap"));
            }
            diag_e[ti] = de_qp;
            onset = onset.min(de_qp);
            let rescale = if de_ks.abs() > 1e-8 {
                de_qp / de_ks
            } else {
                1.0
            };
            for a in 0..3 {
                let p = band_p[t.ch][t.k][a][(t.v, t.c)];
                p_vc[ti][a] = Complex::new(p.re.report() * rescale, p.im.report() * rescale);
            }
        }

        // Precompute real-space orbitals for every (ch, k).
        let all_planes: Vec<Vec<Vec<(DMatrix<R>, DMatrix<R>)>>> = (0..data.channels)
            .map(|ch| (0..nk).map(|k| data.band_planes(ch, k)).collect())
            .collect();

        // Assemble resonant BSE Hamiltonian H = D + K^x - K^d (stored in f64 for high-accuracy eigen).
        let mut h_mat = DMatrix::<Complex<f64>>::zeros(n_trans, n_trans);
        for t in 0..n_trans {
            h_mat[(t, t)] = Complex::new(diag_e[t], 0.0);
        }

        // 1. Exchange kernel K^x (at q = 0): O(rank_0) GEMM!
        let mut b_q0_vc: Option<(DMatrix<R>, DMatrix<R>)> = None;
        let mut b_q0_cv: Option<(DMatrix<R>, DMatrix<R>)> = None;
        if !request.triplet {
            let proj0 = &screening.q_blocks[0].projector;
            let rank0 = proj0.rank;
            if rank0 > 0 {
                let mut b_re_all = DMatrix::<R>::zeros(rank0, n_trans);
                let mut b_im_all = DMatrix::<R>::zeros(rank0, n_trans);
                let mut offset = 0usize;
                for ch in 0..data.channels {
                    let (v_start, v_win, c_start, c_win) = windows[ch];
                    let block_len = v_win * c_win;
                    let mut pairs = Vec::with_capacity(block_len);
                    for vl in 0..v_win {
                        for cl in 0..c_win {
                            pairs.push((v_start + vl, c_start + cl));
                        }
                    }
                    for k in 0..nk {
                        let (rho_re, rho_im) =
                            pair_densities_block(&all_planes[ch][k], &all_planes[ch][k], &pairs);
                        let (bre, bim) = proj0.project(&rho_re, &rho_im);
                        for col in 0..block_len {
                            for r in 0..rank0 {
                                b_re_all[(r, offset + col)] = bre[(r, col)];
                                b_im_all[(r, offset + col)] = bim[(r, col)];
                            }
                        }
                        offset += block_len;
                    }
                }
                let kx_re = real_product(&b_re_all.transpose(), &b_re_all)
                    + real_product(&b_im_all.transpose(), &b_im_all);
                let kx_im = real_product(&b_re_all.transpose(), &b_im_all)
                    - real_product(&b_im_all.transpose(), &b_re_all);
                let x_scale = data.degeneracy / nk as f64;
                for i in 0..n_trans {
                    for j in 0..n_trans {
                        h_mat[(i, j)] += Complex::new(
                            x_scale * kx_re[(i, j)].report(),
                            x_scale * kx_im[(i, j)].report(),
                        );
                    }
                }
                if !request.tda {
                    // For full Casida coupling B^x, also need B_{cv}(k, 0) = B_{vc}(k, 0)^* when real-space
                    // phi_0 is real! Let's project (c, v) directly for exactness.
                    let mut cv_re_all = DMatrix::<R>::zeros(rank0, n_trans);
                    let mut cv_im_all = DMatrix::<R>::zeros(rank0, n_trans);
                    let mut offset = 0usize;
                    for ch in 0..data.channels {
                        let (v_start, v_win, c_start, c_win) = windows[ch];
                        let block_len = v_win * c_win;
                        let mut pairs_cv = Vec::with_capacity(block_len);
                        for vl in 0..v_win {
                            for cl in 0..c_win {
                                pairs_cv.push((c_start + cl, v_start + vl));
                            }
                        }
                        for k in 0..nk {
                            let (rho_re, rho_im) = pair_densities_block(
                                &all_planes[ch][k],
                                &all_planes[ch][k],
                                &pairs_cv,
                            );
                            let (bre, bim) = proj0.project(&rho_re, &rho_im);
                            for col in 0..block_len {
                                for r in 0..rank0 {
                                    cv_re_all[(r, offset + col)] = bre[(r, col)];
                                    cv_im_all[(r, offset + col)] = bim[(r, col)];
                                }
                            }
                            offset += block_len;
                        }
                    }
                    b_q0_vc = Some((b_re_all, b_im_all));
                    b_q0_cv = Some((cv_re_all, cv_im_all));
                }
            }
        }

        // 2. Screened direct attraction K^d across all (ch, k, k'), parallelized over (k, k') pairs!
        let inv_nk = 1.0 / nk as f64;
        let mut ch_offset = 0usize;
        for ch in 0..data.channels {
            let (v_start, v_win, c_start, c_win) = windows[ch];
            let block_len = v_win * c_win;
            let vv_pairs: Vec<(usize, usize)> = (0..v_win)
                .flat_map(|v| (0..v_win).map(move |vp| (v_start + v, v_start + vp)))
                .collect();
            let cc_pairs: Vec<(usize, usize)> = (0..c_win)
                .flat_map(|c| (0..c_win).map(move |cp| (c_start + c, c_start + cp)))
                .collect();

            // Exploit Hermiticity: K^d[(k', v', c'), (k, v, c)] = conj(K^d[(k, v, c), (k', v', c')]),
            // so only evaluate the upper triangle `k <= kp` (nearly 2x speedup!).
            let kk_list: Vec<(usize, usize)> = (0..nk)
                .flat_map(|k| (k..nk).map(move |kp| (k, kp)))
                .collect();

            let kd_blocks: Vec<(usize, usize, DMatrix<Complex<f64>>)> = kk_list
                .into_par_iter()
                .map(|(k, kp)| -> Result<(usize, usize, DMatrix<Complex<f64>>)> {
                    data.solid.ctx.check_cancelled()?;
                    let q = data.k_minus_k(kp, k);
                    let qblk = &screening.q_blocks[q];
                    let rank = qblk.projector.rank;
                    let mut block = DMatrix::<Complex<f64>>::zeros(block_len, block_len);
                    if rank > 0 {
                        let (vv_re, vv_im) = pair_densities_block(
                            &all_planes[ch][k],
                            &all_planes[ch][kp],
                            &vv_pairs,
                        );
                        let (bvv_re, bvv_im) = qblk.projector.project(&vv_re, &vv_im);

                        let (cc_re, cc_im) = pair_densities_block(
                            &all_planes[ch][k],
                            &all_planes[ch][kp],
                            &cc_pairs,
                        );
                        let (bcc_re, bcc_im) = qblk.projector.project(&cc_re, &cc_im);

                        // W_cc = eps_inv_0(q) * B_cc  (`rank x nc_win^2`)
                        let w_re = DMatrix::from_fn(rank, rank, |i, j| qblk.eps_inv_0[(i, j)].re);
                        let w_im = DMatrix::from_fn(rank, rank, |i, j| qblk.eps_inv_0[(i, j)].im);
                        let wcc_re = real_product(&w_re, &bcc_re) - real_product(&w_im, &bcc_im);
                        let wcc_im = real_product(&w_re, &bcc_im) + real_product(&w_im, &bcc_re);

                        // M[(v,v'), (c,c')] = (B_vv^dagger * W_cc)[vv_idx, cc_idx]
                        let bvv_re_t = bvv_re.transpose();
                        let bvv_im_t = bvv_im.transpose();
                        let m_re =
                            real_product(&bvv_re_t, &wcc_re) + real_product(&bvv_im_t, &wcc_im);
                        let m_im =
                            real_product(&bvv_re_t, &wcc_im) - real_product(&bvv_im_t, &wcc_re);

                        for v in 0..v_win {
                            for c in 0..c_win {
                                let row = v * c_win + c;
                                for vp in 0..v_win {
                                    let vv_idx = v * v_win + vp;
                                    for cp in 0..c_win {
                                        let col = vp * c_win + cp;
                                        let cc_idx = c * c_win + cp;
                                        block[(row, col)] = Complex::new(
                                            inv_nk * m_re[(vv_idx, cc_idx)].report(),
                                            inv_nk * m_im[(vv_idx, cc_idx)].report(),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    // Screened macroscopic q=0 head: +W_head(0) * delta_{k k'} delta_{v v'} delta_{c c'}.
                    if k == kp {
                        for row in 0..block_len {
                            block[(row, row)] += Complex::new(screening.w_head_0, 0.0);
                        }
                    }
                    Ok((k, kp, block))
                })
                .collect::<Result<Vec<_>>>()?;

            for (k, kp, block) in kd_blocks {
                let r0 = ch_offset + k * block_len;
                let c0 = ch_offset + kp * block_len;
                for r in 0..block_len {
                    for c in 0..block_len {
                        let val = block[(r, c)];
                        h_mat[(r0 + r, c0 + c)] -= val;
                        if k != kp {
                            h_mat[(c0 + c, r0 + r)] -= val.conj();
                        }
                    }
                }
            }
            ch_offset += nk * block_len;
        }

        // Symmetrize H and measure anti-Hermitian residual.
        let mut max_elem = 0.0f64;
        let mut max_asym = 0.0f64;
        for i in 0..n_trans {
            h_mat[(i, i)] = Complex::new(h_mat[(i, i)].re, 0.0);
            max_elem = max_elem.max(h_mat[(i, i)].re.abs());
            for j in (i + 1)..n_trans {
                let a = h_mat[(i, j)];
                let b = h_mat[(j, i)].conj();
                max_elem = max_elem.max(a.norm()).max(b.norm());
                max_asym = max_asym.max((a - b).norm());
                let avg = (a + b) * 0.5;
                h_mat[(i, j)] = avg;
                h_mat[(j, i)] = avg.conj();
            }
        }
        let hermiticity = if max_elem > 0.0 {
            max_asym / max_elem
        } else {
            0.0
        };

        let spin_moment_scale = (data.degeneracy / nk as f64).sqrt();
        let electrons: f64 = data
            .occ_count
            .iter()
            .map(|&nv| nv as f64 * data.degeneracy)
            .sum();

        // Solve TDA (dense or Davidson + Haydock) or Full Casida!
        if !request.tda {
            // Build coupling block B = B^x - B^d.
            let mut b_mat = DMatrix::<Complex<f64>>::zeros(n_trans, n_trans);
            if let (Some((vc_re, vc_im)), Some((cv_re, cv_im))) = (&b_q0_vc, &b_q0_cv) {
                let bx_re = real_product(&vc_re.transpose(), cv_re)
                    + real_product(&vc_im.transpose(), cv_im);
                let bx_im = real_product(&vc_re.transpose(), cv_im)
                    - real_product(&vc_im.transpose(), cv_re);
                let x_scale = data.degeneracy / nk as f64;
                for i in 0..n_trans {
                    for j in 0..n_trans {
                        b_mat[(i, j)] += Complex::new(
                            x_scale * bx_re[(i, j)].report(),
                            x_scale * bx_im[(i, j)].report(),
                        );
                    }
                }
            }
            // B^d_{(k,v,c),(k',v',c')} = (1/Nk) sum_{PQ} B^P_{v c'}(k, q)^* eps^{-1}_{PQ}(q, 0) B^Q_{c v'}(k, q)
            let mut ch_off = 0usize;
            for ch in 0..data.channels {
                let (v_start, v_win, c_start, c_win) = windows[ch];
                let block_len = v_win * c_win;
                let vc_pairs: Vec<(usize, usize)> = (0..v_win)
                    .flat_map(|v| (0..c_win).map(move |cp| (v_start + v, c_start + cp)))
                    .collect();
                let cv_pairs: Vec<(usize, usize)> = (0..c_win)
                    .flat_map(|c| (0..v_win).map(move |vp| (c_start + c, v_start + vp)))
                    .collect();
                let kk_list: Vec<(usize, usize)> = (0..nk)
                    .flat_map(|k| (0..nk).map(move |kp| (k, kp)))
                    .collect();
                let bd_blocks: Vec<(usize, usize, DMatrix<Complex<f64>>)> = kk_list
                    .into_par_iter()
                    .map(|(k, kp)| -> Result<(usize, usize, DMatrix<Complex<f64>>)> {
                        let q = data.k_minus_k(kp, k);
                        let qblk = &screening.q_blocks[q];
                        let rank = qblk.projector.rank;
                        let mut block = DMatrix::<Complex<f64>>::zeros(block_len, block_len);
                        if rank > 0 {
                            let (vcp_re, vcp_im) = pair_densities_block(
                                &all_planes[ch][k],
                                &all_planes[ch][kp],
                                &vc_pairs,
                            );
                            let (bvcp_re, bvcp_im) = qblk.projector.project(&vcp_re, &vcp_im);
                            let (cvp_re, cvp_im) = pair_densities_block(
                                &all_planes[ch][k],
                                &all_planes[ch][kp],
                                &cv_pairs,
                            );
                            let (bcvp_re, bcvp_im) = qblk.projector.project(&cvp_re, &cvp_im);

                            let w_re =
                                DMatrix::from_fn(rank, rank, |i, j| qblk.eps_inv_0[(i, j)].re);
                            let w_im =
                                DMatrix::from_fn(rank, rank, |i, j| qblk.eps_inv_0[(i, j)].im);
                            let wcv_re =
                                real_product(&w_re, &bcvp_re) - real_product(&w_im, &bcvp_im);
                            let wcv_im =
                                real_product(&w_re, &bcvp_im) + real_product(&w_im, &bcvp_re);

                            let bvcp_re_t = bvcp_re.transpose();
                            let bvcp_im_t = bvcp_im.transpose();
                            let m_re = real_product(&bvcp_re_t, &wcv_re)
                                + real_product(&bvcp_im_t, &wcv_im);
                            let m_im = real_product(&bvcp_re_t, &wcv_im)
                                - real_product(&bvcp_im_t, &wcv_re);

                            for v in 0..v_win {
                                for c in 0..c_win {
                                    let row = v * c_win + c;
                                    for vp in 0..v_win {
                                        let cv_idx = c * v_win + vp;
                                        for cp in 0..c_win {
                                            let col = vp * c_win + cp;
                                            let vc_idx = v * c_win + cp;
                                            block[(row, col)] = Complex::new(
                                                inv_nk * m_re[(vc_idx, cv_idx)].report(),
                                                inv_nk * m_im[(vc_idx, cv_idx)].report(),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Ok((k, kp, block))
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (k, kp, block) in bd_blocks {
                    let r0 = ch_off + k * block_len;
                    let c0 = ch_off + kp * block_len;
                    for r in 0..block_len {
                        for c in 0..block_len {
                            b_mat[(r0 + r, c0 + c)] -= block[(r, c)];
                        }
                    }
                }
                ch_off += nk * block_len;
            }
            // Symmetrize B = (B + B^T) / 2.
            for i in 0..n_trans {
                for j in (i + 1)..n_trans {
                    let avg = (b_mat[(i, j)] + b_mat[(j, i)]) * 0.5;
                    b_mat[(i, j)] = avg;
                    b_mat[(j, i)] = avg;
                }
            }
            // Full Casida Hermitian matrix M = [[A, B], [B^dagger, A*]].
            let m_full = DMatrix::from_fn(2 * n_trans, 2 * n_trans, |i, j| {
                match (i < n_trans, j < n_trans) {
                    (true, true) => h_mat[(i, j)],
                    (true, false) => b_mat[(i, j - n_trans)],
                    (false, true) => b_mat[(j, i - n_trans)].conj(),
                    (false, false) => h_mat[(i - n_trans, j - n_trans)].conj(),
                }
            });
            let (m_vals, m_vecs) = eigen(m_full)?;
            if m_vals.iter().any(|&v| v <= 1e-10) {
                return Err(invalid(
                "full Casida BSE stability matrix is not positive definite (excitonic instability); use approximation='tda'",
            ));
            }
            // L = V diag(sqrt(d)), S = L^dagger Sigma L.
            let l_mat = DMatrix::from_fn(2 * n_trans, 2 * n_trans, |i, j| {
                m_vecs[(i, j)] * m_vals[j].sqrt()
            });
            let sigma_l = DMatrix::from_fn(2 * n_trans, 2 * n_trans, |i, j| {
                if i < n_trans {
                    l_mat[(i, j)]
                } else {
                    -l_mat[(i, j)]
                }
            });
            let s_mat = l_mat.adjoint() * &sigma_l;
            let (e_vals, u_vecs) = eigen(s_mat)?;
            let z_mat = &sigma_l * &u_vecs;

            let mut roots = Vec::with_capacity(n_trans);
            for col in 0..(2 * n_trans) {
                let e = e_vals[col];
                if e <= 1e-8 {
                    continue;
                }
                let norm_f = e.sqrt();
                let mut x = vec![Complex::new(0.0, 0.0); n_trans];
                let mut y = vec![Complex::new(0.0, 0.0); n_trans];
                for t in 0..n_trans {
                    x[t] = z_mat[(t, col)] / norm_f;
                    y[t] = z_mat[(n_trans + t, col)] / norm_f;
                }
                roots.push(build_root(
                    e,
                    &x,
                    Some(&y),
                    &transitions,
                    &p_vc,
                    spin_moment_scale,
                    request.triplet,
                    nk,
                ));
            }
            roots.sort_by(|a, b| a.energy.total_cmp(&b.energy));
            return Ok((
                BseSolution {
                    response: Response {
                        roots,
                        onset,
                        transitions: n_trans,
                        bands: band_counts,
                        volume: data.solid.grid.cell.volume,
                        electrons,
                        hermiticity,
                        kpoints: nk,
                        blocks: nk,
                    },
                    ctx: data.solid.ctx.clone(),
                    haydock_hamiltonian: None,
                    haydock_dipoles: vec![],
                    haydock_prefactor: 0.0,
                    krylov: request.krylov,
                },
                screening,
            ));
        }

        // TDA branch: dense if small, Davidson + Haydock if large.
        if n_trans <= DENSE_LIMIT {
            let (evals, evecs) = eigen(h_mat)?;
            let mut roots = Vec::with_capacity(n_trans);
            for col in 0..n_trans {
                let e = evals[col];
                let x: Vec<Complex<f64>> = (0..n_trans).map(|t| evecs[(t, col)]).collect();
                roots.push(build_root(
                    e,
                    &x,
                    None,
                    &transitions,
                    &p_vc,
                    spin_moment_scale,
                    request.triplet,
                    nk,
                ));
            }
            return Ok((
                BseSolution {
                    response: Response {
                        roots,
                        onset,
                        transitions: n_trans,
                        bands: band_counts,
                        volume: data.solid.grid.cell.volume,
                        electrons,
                        hermiticity,
                        kpoints: nk,
                        blocks: nk,
                    },
                    ctx: data.solid.ctx.clone(),
                    haydock_hamiltonian: None,
                    haydock_dipoles: vec![],
                    haydock_prefactor: 0.0,
                    krylov: request.krylov,
                },
                screening,
            ));
        }

        // Large TDA transition space: Davidson for lowest excitons + Haydock for broadband spectrum.
        let want = request.roots.max(1).min(n_trans);
        let mut diag2 = Vec::with_capacity(2 * n_trans);
        for t in 0..n_trans {
            diag2.push(h_mat[(t, t)].re);
        }
        for t in 0..n_trans {
            diag2.push(h_mat[(t, t)].re);
        }
        let op = EmbeddedHermitian::new(&h_mat, diag2);
        let dav_opts = davidson::Options {
            roots: (2 * want).min(2 * n_trans),
            tolerance: 1e-6,
            max_iterations: 200,
            max_subspace: (8 * want + 32).min(2 * n_trans),
        };
        let sol = davidson::lowest(&op, &dav_opts)?;
        // Complex Rayleigh-Ritz on the converged complex subspace.
        let mut basis_c: Vec<Vec<Complex<f64>>> = Vec::new();
        for col_idx in 0..sol.vectors.ncols() {
            let mut z: Vec<Complex<f64>> = (0..n_trans)
                .map(|i| {
                    Complex::new(
                        sol.vectors[(i, col_idx)],
                        sol.vectors[(n_trans + i, col_idx)],
                    )
                })
                .collect();
            // Modified Gram-Schmidt against existing basis.
            for prev in &basis_c {
                let dot: Complex<f64> = prev.iter().zip(&z).map(|(a, b)| a.conj() * b).sum();
                for (zi, pi) in z.iter_mut().zip(prev) {
                    *zi -= dot * pi;
                }
            }
            let norm = z.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            if norm > 1e-8 {
                for zi in &mut z {
                    *zi /= norm;
                }
                basis_c.push(z);
            }
        }
        let sub_n = basis_c.len();
        let mut h_sub = DMatrix::<Complex<f64>>::zeros(sub_n, sub_n);
        for j in 0..sub_n {
            let col_j = nalgebra::DVector::from_vec(basis_c[j].clone());
            let h_col = &h_mat * &col_j;
            for i in 0..sub_n {
                let dot: Complex<f64> = basis_c[i]
                    .iter()
                    .zip(h_col.iter())
                    .map(|(a, b)| a.conj() * b)
                    .sum();
                h_sub[(i, j)] = dot;
            }
        }
        let (sub_vals, sub_vecs) = eigen(h_sub)?;
        let mut roots = Vec::with_capacity(want.min(sub_n));
        for col in 0..want.min(sub_n) {
            let mut x = vec![Complex::new(0.0, 0.0); n_trans];
            for b in 0..sub_n {
                let w = sub_vecs[(b, col)];
                for t in 0..n_trans {
                    x[t] += w * basis_c[b][t];
                }
            }
            roots.push(build_root(
                sub_vals[col],
                &x,
                None,
                &transitions,
                &p_vc,
                spin_moment_scale,
                request.triplet,
                nk,
            ));
        }

        // Prepare Haydock dipoles h^a_t = p^a_t / D_t for broadband spectrum.
        let haydock_dipoles: Vec<[Complex<f64>; 3]> = (0..n_trans)
            .map(|t| {
                if request.triplet {
                    [Complex::new(0.0, 0.0); 3]
                } else {
                    std::array::from_fn(|a| p_vc[t][a] / diag_e[t])
                }
            })
            .collect();
        let haydock_prefactor =
            4.0 * PI * data.degeneracy / (nk as f64 * data.solid.grid.cell.volume);

        Ok((
            BseSolution {
                response: Response {
                    roots,
                    onset,
                    transitions: n_trans,
                    bands: band_counts,
                    volume: data.solid.grid.cell.volume,
                    electrons,
                    hermiticity,
                    kpoints: nk,
                    blocks: nk,
                },
                ctx: data.solid.ctx.clone(),
                haydock_hamiltonian: Some(h_mat),
                haydock_dipoles,
                haydock_prefactor,
                krylov: request.krylov.max(16),
            },
            screening,
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn build_root(
    energy: f64,
    x: &[Complex<f64>],
    y: Option<&[Complex<f64>]>,
    transitions: &[Transition],
    p_vc: &[[Complex<f64>; 3]],
    moment_scale: f64,
    triplet: bool,
    nk: usize,
) -> Root {
    let mut moment = [Complex::new(0.0, 0.0); 3];
    let mut k_weights = vec![0.0f64; nk];
    let mut total_w = 0.0f64;
    let mut sum_w2 = 0.0f64;
    let mut dominant = (0usize, 0usize, 0usize, 0.0f64);
    let mut dom_ch = 0usize;

    for (t, tr) in transitions.iter().enumerate() {
        let w = if let Some(yv) = y {
            (x[t].norm_sqr() - yv[t].norm_sqr()).abs()
        } else {
            x[t].norm_sqr()
        };
        k_weights[tr.k] += w;
        total_w += w;
        sum_w2 += w * w;
        if w > dominant.3 {
            dominant = (tr.k, tr.v, tr.c, w);
            dom_ch = tr.ch;
        }
        if !triplet {
            for a in 0..3 {
                // <0 | p_a | n> = sum_t (p_{vc} X_t + p_{cv} Y_t) = sum_t (p_{vc} X_t + p_{vc}^* Y_t)
                moment[a] += p_vc[t][a] * x[t];
                if let Some(yv) = y {
                    moment[a] += p_vc[t][a].conj() * yv[t];
                }
            }
        }
    }
    for m in &mut moment {
        *m *= moment_scale;
    }
    let participation = if sum_w2 > 0.0 {
        (total_w * total_w) / sum_w2
    } else {
        1.0
    };
    Root {
        energy,
        moment,
        participation,
        dominant,
        channel: dom_ch,
        k_weights,
    }
}

/// Haydock Lanczos recursion for the excitonic dielectric tensor on a complex frequency grid.
fn haydock_dielectric(
    ctx: &Context,
    h: &DMatrix<Complex<f64>>,
    dipoles: &[[Complex<f64>; 3]],
    prefactor: f64,
    energies_ha: &[f64],
    damping_ha: f64,
    krylov: usize,
) -> Result<Vec<[[Complex<f64>; 3]; 3]>> {
    let n = h.nrows();
    let apply_h = |v: &[Complex<f64>], out: &mut [Complex<f64>]| -> Result<()> {
        for i in 0..n {
            let mut s = Complex::new(0.0, 0.0);
            for j in 0..n {
                s += h[(i, j)] * v[j];
            }
            out[i] = s;
        }
        Ok(())
    };

    // Build diagonal (a == b) and polarized sum/diff vectors for symmetric off-diagonal elements.
    let eval_chain = |seed: &[Complex<f64>]| -> Result<Vec<Complex<f64>>> {
        let norm2: f64 = seed.iter().map(|c| c.norm_sqr()).sum();
        if norm2 < 1e-24 {
            return Ok(vec![Complex::new(0.0, 0.0); energies_ha.len()]);
        }
        let ritz = lanczos::poles(ctx, seed, krylov.min(n), apply_h)?;
        Ok(energies_ha
            .iter()
            .map(|&w| {
                let z = Complex::new(w, damping_ha);
                let g_res = ritz.resolvent(z);
                let g_anti = ritz.resolvent(-z);
                // `ritz.weights` already carries `norm2 = <seed|seed>`.
                g_res + g_anti
            })
            .collect())
    };

    let mut diag_res = Vec::with_capacity(3);
    for a in 0..3 {
        let v: Vec<Complex<f64>> = dipoles.iter().map(|d| d[a]).collect();
        diag_res.push(eval_chain(&v)?);
    }

    let mut out = vec![[[Complex::new(0.0, 0.0); 3]; 3]; energies_ha.len()];
    for fi in 0..energies_ha.len() {
        for a in 0..3 {
            out[fi][a][a] = Complex::new(1.0, 0.0) - prefactor * diag_res[a][fi];
        }
    }
    for a in 0..3 {
        for b in (a + 1)..3 {
            let vp: Vec<Complex<f64>> = dipoles.iter().map(|d| d[a] + d[b]).collect();
            let vm: Vec<Complex<f64>> = dipoles.iter().map(|d| d[a] - d[b]).collect();
            let rp = eval_chain(&vp)?;
            let rm = eval_chain(&vm)?;
            for fi in 0..energies_ha.len() {
                let off = -prefactor * 0.25 * (rp[fi] - rm[fi]);
                out[fi][a][b] = off;
                out[fi][b][a] = off;
            }
        }
    }
    Ok(out)
}
