//! Shared hardened Pulay/DIIS, linear, and adaptive-damped SCF Fock mixer for molecules,
//! collinear NAO crystals, spinor NAO crystals, PAW-NAO crystals, and V-cycle inner solves.
//!
//! Backed by [`mandacaru_math::pulay::pulay_weights`] with k-point weighting, strict weight
//! bounding (`|w_i| <= 1e3`), residual-minimization check, minimum-norm spectral fallback,
//! residual-growth history restart, charge/spin decoupled mixing, and synchronized `rho_in`
//! extrapolation for preconditioned SCF.
use crate::real::MolecularReal;
use crate::scf::linalg::{hermitize, CxMat};
use mandacaru_models::scf_policy::ScfAlgorithm;
use nalgebra::DMatrix;
use num_complex::Complex;

/// Flattens a complex matrix column-major into interleaved `[re, im, ...]`.
#[inline]
pub(crate) fn flatten_cx<R: MolecularReal>(mat: &CxMat<R>) -> Vec<R> {
    let mut out = Vec::with_capacity(2 * mat.len());
    for z in mat.iter() {
        out.push(z.re);
        out.push(z.im);
    }
    out
}

/// Hardened k-point-weighted Pulay/DIIS weights over `(state, residual)` history pairs.
pub(crate) fn pulay_weighted_coefficients<R: MolecularReal>(
    history: &[(Vec<R>, Vec<R>)],
    block_len: usize,
    block_weights: &[R],
) -> Option<Vec<R>> {
    let count = history.len();
    if count <= 1 {
        return None;
    }
    let mut gram = DMatrix::<R>::zeros(count, count);
    let weighted = block_len > 0
        && !block_weights.is_empty()
        && history[0].1.len() == block_len * block_weights.len();
    for i in 0..count {
        for j in i..count {
            let dot = if weighted {
                let mut total = R::ZERO;
                for (b, &wb) in block_weights.iter().enumerate() {
                    let start = b * block_len;
                    let end = start + block_len;
                    let part: R = history[i].1[start..end]
                        .iter()
                        .zip(&history[j].1[start..end])
                        .map(|(a, c)| *a * *c)
                        .sum();
                    total += wb * part;
                }
                total
            } else {
                history[i]
                    .1
                    .iter()
                    .zip(&history[j].1)
                    .map(|(a, c)| *a * *c)
                    .sum()
            };
            gram[(i, j)] = dot;
            gram[(j, i)] = dot;
        }
    }
    let smallest = (0..count)
        .map(|i| gram[(i, i)])
        .fold(R::constant(f64::INFINITY), |a, b| if b < a { b } else { a });
    let bound = R::constant(1e3);
    let accept = |w: &[R]| -> bool {
        if !w.iter().all(|v| v.is_finite_value() && v.mag() <= bound) {
            return false;
        }
        let mut combined = R::ZERO;
        for i in 0..count {
            for j in 0..count {
                combined += w[i] * gram[(i, j)] * w[j];
            }
        }
        combined <= smallest * R::constant(1.0 + 1e-5)
    };
    let trunc = if std::mem::size_of::<R>() == 4 {
        R::constant(1e-4)
    } else {
        R::constant(1e-10)
    };
    mandacaru_math::pulay::pulay_weights(&gram, false, trunc, accept)
        .or_else(|| mandacaru_math::pulay::pulay_weights(&gram, true, trunc, accept))
}

/// Unified Pulay/DIIS + Linear + Adaptive-Damped mixer over `blocks = channels * nk` Hermitian
/// Fock matrices with optional synchronized `rho_in` extrapolation.
pub(crate) struct FockBlockMixer<R: MolecularReal> {
    pub algorithm: ScfAlgorithm,
    pub max_history: usize,
    pub base_beta_charge: f64,
    pub base_beta_spin: f64,
    pub adaptive_damp: f64,
    pub best_res_norm: f64,
    pub prev_res_norm: Option<f64>,
    block_weights: Vec<R>,
    m: usize,
    nk: usize,
    channels: usize,
    history: Vec<(Vec<R>, Vec<R>)>,
    rho_history: Vec<Vec<R>>,
}

impl<R: MolecularReal> FockBlockMixer<R> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        algorithm: ScfAlgorithm,
        max_history: usize,
        base_beta_charge: f64,
        base_beta_spin: f64,
        block_weights: Vec<R>,
        m: usize,
        nk: usize,
        channels: usize,
    ) -> Self {
        Self {
            algorithm,
            max_history: max_history.clamp(1, 32),
            base_beta_charge,
            base_beta_spin,
            adaptive_damp: 1.0,
            best_res_norm: f64::INFINITY,
            prev_res_norm: None,
            block_weights,
            m,
            nk,
            channels,
            history: Vec::new(),
            rho_history: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.history.clear();
        self.rho_history.clear();
    }

    /// Updates residual tracking, triggers residual-growth history restart when `res_now > 4 * best`,
    /// and adjusts adaptive damping for [`ScfAlgorithm::Damped`].
    pub fn observe_residual(&mut self, res_now: f64) {
        if res_now > 4.0 * self.best_res_norm && self.history.len() > 2 {
            self.clear();
        }
        self.best_res_norm = self.best_res_norm.min(res_now);
        if self.algorithm == ScfAlgorithm::Damped {
            if let Some(prev_r) = self.prev_res_norm {
                if res_now > prev_r * 1.05 {
                    self.adaptive_damp = (self.adaptive_damp * 0.5).max(0.15);
                } else if res_now < prev_r * 0.95 {
                    self.adaptive_damp = (self.adaptive_damp * 1.15).min(1.0);
                }
            }
        }
        self.prev_res_norm = Some(res_now);
    }

    /// Computes linear/spin-decoupled step `mixed_step` and (when DIIS is active and `diis_ready`)
    /// extrapolates both Fock blocks and optional paired `rho_step` with the same Pulay weights.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        f_in: &[CxMat<R>],
        target_next: Vec<CxMat<R>>,
        err_vec: Vec<R>,
        both_channels_active: bool,
        has_explicit_beta: bool,
        diis_ready_gate: bool,
        rho_in: Option<&[R]>,
        rho_out: Option<&[R]>,
    ) -> (Vec<CxMat<R>>, Option<Vec<R>>) {
        let blocks = self.channels * self.nk;
        let m = self.m;
        let nk = self.nk;
        let half = R::constant(0.5);
        let beta_charge = self.base_beta_charge * self.adaptive_damp;
        let beta_spin = self.base_beta_spin * self.adaptive_damp;

        let mixed_step: Vec<CxMat<R>> = if has_explicit_beta {
            if self.channels == 2 && both_channels_active && (beta_spin - beta_charge).abs() > 1e-12
            {
                let bc = Complex::new(R::constant(beta_charge), R::ZERO);
                let bs = Complex::new(R::constant(beta_spin), R::ZERO);
                let mut out_f = vec![CxMat::<R>::zeros(m, m); blocks];
                for k in 0..nk {
                    let c_in = (&f_in[k] + &f_in[nk + k]).map(|z| z * Complex::new(half, R::ZERO));
                    let m_in = (&f_in[k] - &f_in[nk + k]).map(|z| z * Complex::new(half, R::ZERO));
                    let c_out = (&target_next[k] + &target_next[nk + k])
                        .map(|z| z * Complex::new(half, R::ZERO));
                    let m_out = (&target_next[k] - &target_next[nk + k])
                        .map(|z| z * Complex::new(half, R::ZERO));
                    let c_new = &c_in + (&c_out - &c_in) * bc;
                    let m_new = &m_in + (&m_out - &m_in) * bs;
                    out_f[k] = hermitize(&(&c_new + &m_new));
                    out_f[nk + k] = hermitize(&(&c_new - &m_new));
                }
                out_f
            } else {
                let b_c = Complex::new(R::constant(beta_charge), R::ZERO);
                (0..blocks)
                    .map(|b| hermitize(&(&f_in[b] + (&target_next[b] - &f_in[b]) * b_c)))
                    .collect()
            }
        } else {
            target_next
        };

        let rho_step: Option<Vec<R>> = rho_out.map(|ro| {
            let b_r = R::constant(beta_charge);
            match rho_in {
                Some(ri) => ri
                    .iter()
                    .zip(ro)
                    .map(|(&a, &b)| a + (b - a) * b_r)
                    .collect(),
                None => ro.to_vec(),
            }
        });

        let use_diis = self.algorithm == ScfAlgorithm::Diis && self.max_history > 1;
        if !use_diis {
            return (mixed_step, rho_step);
        }

        self.history
            .push((mixed_step.iter().flat_map(flatten_cx).collect(), err_vec));
        if let Some(ref rs) = rho_step {
            self.rho_history.push(rs.clone());
        }
        if self.history.len() > self.max_history {
            self.history.remove(0);
            if !self.rho_history.is_empty() {
                self.rho_history.remove(0);
            }
        }

        let weights_diis = if diis_ready_gate && self.history.len() > 1 {
            pulay_weighted_coefficients(&self.history, 2 * m * m, &self.block_weights)
        } else {
            None
        };

        match weights_diis {
            Some(ref w) => {
                let next_rho = if !self.rho_history.is_empty() && self.rho_history.len() == w.len()
                {
                    let n_pts = self.rho_history[0].len();
                    let mut r_mix = vec![R::ZERO; n_pts];
                    for (wi, rh) in w.iter().zip(&self.rho_history) {
                        for (dst, src) in r_mix.iter_mut().zip(rh) {
                            *dst += *wi * *src;
                        }
                    }
                    Some(r_mix)
                } else {
                    rho_step
                };
                let mut mixed = vec![R::ZERO; self.history[0].0.len()];
                for (wi, (f, _)) in w.iter().zip(&self.history) {
                    for (a, b) in mixed.iter_mut().zip(f) {
                        *a += *wi * *b;
                    }
                }
                let mut it = mixed.chunks(2 * m * m);
                let out_f: Vec<CxMat<R>> = (0..blocks)
                    .map(|_| {
                        let chunk = it.next().unwrap_or(&[]);
                        hermitize(&CxMat::<R>::from_fn(m, m, |i, j| {
                            let p = 2 * (j * m + i);
                            Complex::new(chunk[p], chunk[p + 1])
                        }))
                    })
                    .collect();
                (out_f, next_rho)
            }
            None => (mixed_step, rho_step),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulay_mixer_restarts_on_blowup_and_adapts_damping() {
        let mut mixer =
            FockBlockMixer::<f64>::new(ScfAlgorithm::Damped, 4, 0.5, 0.5, vec![1.0], 2, 1, 1);
        mixer.observe_residual(1.0);
        assert!((mixer.adaptive_damp - 1.0).abs() < 1e-12);
        mixer.observe_residual(1.5);
        assert!((mixer.adaptive_damp - 0.5).abs() < 1e-12);
        mixer.observe_residual(1.0);
        assert!((mixer.adaptive_damp - 0.575).abs() < 1e-12);

        let mut diis =
            FockBlockMixer::<f64>::new(ScfAlgorithm::Diis, 4, 0.5, 0.5, vec![1.0], 1, 1, 1);
        for k in 0..3 {
            let f = vec![CxMat::from_element(1, 1, Complex::new(k as f64, 0.0))];
            diis.observe_residual(0.1);
            let _ = diis.update(&f, f.clone(), vec![0.1, 0.0], false, true, true, None, None);
        }
        assert_eq!(diis.history.len(), 3);
        diis.observe_residual(1.0); // > 4 * 0.1 with len > 2 => restart
        assert_eq!(diis.history.len(), 0);
    }
}
