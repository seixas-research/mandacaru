//! X-1..X-6: the strain terms of the grid exchange-correlation energy
//! `E_xc = dv sum_i f(n_up, n_dn, sigma_uu, sigma_ud, sigma_dd)`, `n_s = rho_s + rho_core/2`
//! (the clamp at zero is the one non-smooth point), at the frozen output density.
//!
//! * X-1: the `dv` of the integral, `+ delta_ab E_xc` (node values fixed).
//! * X-2: the xc potential through `rho_i` is inside the local-potential matrix (S-3), not here.
//! * X-3: the spectral gradient of a GGA. `d (partial_c n_s) / d eps_ab = -delta_cb partial_a n_s`
//!   (the wave vectors of the derivative move as `(1 - eps^T)`, the index-space shift and the
//!   zeroed Nyquist planes are pinned), so `dE = -dv sum_i sum_s flux^s_b(i) (partial_a n_s)(i)`
//!   with `flux^s_c = d f / d (partial_c n_s)` the arrays the divergence of the potential is
//!   built from. Both rotated spin channels are summed even for a restricted run
//!   (`n_up = n_dn = rho/2 + core/2`). A spinor meta-GGA's frame gradients are the projections
//!   `(grad n +- u . grad m) / 2` of the Pauli channels' (`models::noncollinear::rotate_gradients`):
//!   the strain moves each Pauli gradient as `-delta_cb partial_a` and the rotation is linear at
//!   the fixed frame, so the same contraction holds for the frame's arrays.
//! * X-4: the partial core, `dE = dv sum_i vbar_i d rho_core,i`, `vbar = (v_up + v_dn)/2` the
//!   spin-averaged xc potential (the core is spin-unpolarized: it sees the average, never `v_up`
//!   alone; a spinor meta-GGA's is the frame's before the unrotation, `fields::CoreSources`, not
//!   the Pauli charge channel, which also carries the frame's turn), `d rho_core / d eps_ab = sum rho_c'(|d|) d_a d_b / |d|` from the analytic slope of
//!   the cubic the placement samples.
//! * X-5: a meta-GGA's partial-core kinetic density (the von Weizsaecker `tau` of the same smooth
//!   core), `dE = dv sum_i vbar_tau,i d tau_core,i` with the spin-averaged `v_tau`, placed and
//!   differentiated like X-4. The kinetic density of the bands is in the matrix term S-6.
//! * X-6: the rVV10 kernel's wave numbers. `E_nl` depends on the cell through the integration
//!   volume (inside X-1), the gradient of the density (inside X-3, the flux carries `dE_nl /
//!   d sigma`), the density (inside S-3 and X-4) and the kernel `Phi_ab(|G|)` of the FFT
//!   frequencies, `d |G| / d eps_ab = -G_a G_b / |G|`: this term, `nonlocal::strain`, zero without
//!   rVV10.
use super::Tensor;
use crate::{gradient::ordered_sum, invalid};
use mandacaru_math::{Real, Result};

/// X-1, X-3, X-4, X-5, X-6, `dE/d eps_ab`.
pub struct Terms<R: Real = f64> {
    pub jacobian: Tensor<R>,
    pub gradient: Tensor<R>,
    pub core: Tensor<R>,
    /// X-5, zero for a functional without `tau`.
    pub core_kinetic: Tensor<R>,
    /// X-6, zero for a functional without rVV10.
    pub nonlocal: Tensor<R>,
}

/// X-1: `delta_ab E_xc`.
pub fn jacobian<R: Real>(energy: R) -> Tensor<R> {
    let mut out = [[R::ZERO; 3]; 3];
    for (a, row) in out.iter_mut().enumerate() {
        row[a] = energy;
    }
    out
}

/// X-3: `-dv sum_i sum_s flux^s_b (partial_a n_s)` over the channels `s` the functional
/// differentiates: `gradients` and `flux` are `(3 channels, n)` with row `3 s + c` (the two spin
/// channels of a collinear functional, the four Pauli channels and the rVV10 total density of a
/// spinor), `None` for the local functional (no gradient, no term).
pub fn gradient<R: Real>(
    dv: R,
    n: usize,
    gradients: Option<&[R]>,
    flux: Option<&[R]>,
) -> Result<Tensor<R>> {
    let mut out = [[R::ZERO; 3]; 3];
    match (gradients, flux) {
        (None, None) => {}
        (Some(g), Some(f)) if n > 0 && g.len() == f.len() && g.len() % (3 * n) == 0 => {
            let channels = g.len() / (3 * n);
            for a in 0..3 {
                for b in 0..3 {
                    let mut sum = R::ZERO;
                    for s in 0..channels {
                        let grad = &g[(3 * s + a) * n..(3 * s + a + 1) * n];
                        let flow = &f[(3 * s + b) * n..(3 * s + b + 1) * n];
                        sum += ordered_sum(grad.iter().zip(flow).map(|(x, y)| *x * *y));
                    }
                    out[a][b] = -dv * sum;
                }
            }
        }
        _ => {
            return Err(invalid(
                "the GGA strain term needs the gradients and the flux of the same channels, \
                 three node arrays a channel, or neither",
            ))
        }
    }
    Ok(out)
}
