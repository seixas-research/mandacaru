//! The Pauli components of a spinor matrix, shared by the crystal and molecular spinor engines.
//!
//! A spinor state has four density channels in the Pauli basis: the charge `n` and the
//! magnetization `m = (m_x, m_y, m_z)`. [`component`] gives the component `D_a` of a `2m x 2m`
//! spinor density matrix, whose densities are the four channels, and [`assemble_into`] the
//! `2m x 2m` operator of four channel matrices, its adjoint. The exchange-correlation of the four
//! channels takes no spin frame: the gradient reduction of LDA, PBE, their rVV10 forms and HSE06
//! ([`super::noncollinear_xc`]), and its four-branch extension for
//! the meta-GGA ([`super::noncollinear_meta`]), exact for a collinear state and smooth at
//! every node of `m`.
use crate::frame_clamp::{Clamp, DENSITY_NOISE};
use mandacaru_math::Real;
use nalgebra::DMatrix;
use num_complex::Complex;

/// The Pauli component `D_a` (`m x m`) of a `2m x 2m` spinor matrix (alpha block first):
/// `D_0 = D_aa + D_bb`, `D_x = D_ab + D_ba`, `D_y = i (D_ab - D_ba)`, `D_z = D_aa - D_bb`.
pub fn component<T: mandacaru_math::Real>(
    d: &DMatrix<Complex<T>>,
    m: usize,
    a: usize,
) -> DMatrix<Complex<T>> {
    DMatrix::from_fn(m, m, |i, j| match a {
        0 => d[(i, j)] + d[(m + i, m + j)],
        1 => d[(i, m + j)] + d[(m + i, j)],
        2 => Complex::<T>::i() * (d[(i, m + j)] - d[(m + i, j)]),
        _ => d[(i, j)] - d[(m + i, m + j)],
    })
}

/// Adds `sum_a sigma_a x V_a` to the `2m x 2m` operator `h` for the channel matrices `channels`
/// (`m x m`; one channel is the charge alone, four are `0, x, y, z`), the adjoint of
/// [`component`]: `tr(D h) = sum_a tr(D_a V_a)`.
pub fn assemble_into<T: mandacaru_math::Real>(
    h: &mut DMatrix<Complex<T>>,
    channels: &[DMatrix<Complex<T>>],
    m: usize,
) {
    for (a, v) in channels.iter().enumerate() {
        for i in 0..m {
            for j in 0..m {
                let value = v[(i, j)];
                match a {
                    0 => {
                        h[(i, j)] += value;
                        h[(m + i, m + j)] += value;
                    }
                    1 => {
                        h[(i, m + j)] += value;
                        h[(m + i, j)] += value;
                    }
                    2 => {
                        h[(i, m + j)] -= Complex::<T>::i() * value;
                        h[(m + i, j)] += Complex::<T>::i() * value;
                    }
                    _ => {
                        h[(i, j)] += value;
                        h[(m + i, m + j)] -= value;
                    }
                }
            }
        }
    }
}

/// Whether the minority frame density `(n - |m|) / 2` of a state with charge `n > 0` is zero for
/// the exchange-correlation: within the band of round-off of zero or below it, the decision of
/// [`Clamp::of_density`]. The shift of the kinetic density divides by `n - |m|`, so it takes the
/// majority channel alone exactly where the clamp has set the minority density to zero (or cut it
/// off), and the two never disagree on what the minority channel is.
///
/// The decision is taken in float64 from the values (`Real::report`): a comparison, whose answer
/// is a branch, not a number.
fn fully_polarized<T: Real>(n: T, diff: T) -> bool {
    Clamp::of_density(0.5 * diff.report(), noise_of::<T>() * n.report()) != Clamp::Open
}

/// The relative band of [`fully_polarized`]: [`DENSITY_NOISE`] at float64, the float32 clamp
/// band of the exchange-correlation reduction at float32 (`n - |m|` of float32 fields is a
/// rounding of about `1e-7 n` at a fully polarized point, far outside the float64 band, and its
/// division would carry a relative error of order one).
fn noise_of<T: Real>() -> f64 {
    if T::TOLERANCE_UNIT > T::ZERO {
        f64::from(<f32 as crate::grid_xc::GridReal>::DENSITY_NOISE)
    } else {
        DENSITY_NOISE
    }
}

/// `x / (2 (n - |m|) (n + |m|))`, the general branch's division: at float32 by the two factors in
/// turn, since their product leaves the float32 range at tail densities (`n^2` below `1e-38` where
/// `n` is about `1e-20`, which made the response's current weights `inf * 0`); at float64 by the
/// product, as before.
fn over_frame<T: Real>(x: T, diff: T, sum: T) -> T {
    if T::TOLERANCE_UNIT > T::ZERO {
        x / sum / (T::constant(2.) * diff)
    } else {
        x / (T::constant(2.) * diff * sum)
    }
}

/// Noncollinear gauge-invariant kinetic-density shift `[Delta tau_0, Delta T_x, Delta T_y, Delta T_z]`
/// at one grid point from the Pauli density `n_pauli = [n, m_x, m_y, m_z]` and shifted currents
/// `u = [u_0, u_x, u_y, u_z]` (`u_0 = j_0^kin - n A = j_0^para - n_core A`,
/// `u_a = j_a^kin - m_a A = j_a^para` for `a = 1..=3`).
///
/// Uses the SO(3)-invariant anticommutator `1/4 {N^{-1}, J . J}`, which is smooth at `|m| = 0`,
/// reproduces `|u_s|^2 / (2 n_s)` on any collinear state, and falls back to the majority-channel
/// pseudoinverse where the minority frame density `(n - |m|) / 2` is within the round-off band of
/// the exchange-correlation clamp (`DENSITY_NOISE * n`) of zero or below it (full spin
/// polarization). The division by `n - |m|` of the general branch carries a relative round-off of
/// about `1e-16 n / (n - |m|)`, which the band keeps below `1e-6`.
pub fn current_tau_shift<T: Real>(n_pauli: [T; 4], u: [[T; 3]; 4]) -> [T; 4] {
    let c = T::constant;
    let n = n_pauli[0];
    if n <= T::ZERO {
        return [T::ZERO; 4];
    }
    let m = [n_pauli[1], n_pauli[2], n_pauli[3]];
    let mu = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    let diff = n - mu;
    if fully_polarized(n, diff) {
        if mu <= T::ZERO {
            return [T::ZERO; 4];
        }
        let n_plus = c(0.5) * (n + mu);
        let m_hat = [m[0] / mu, m[1] / mu, m[2] / mu];
        let mut u_plus_sq = T::ZERO;
        for axis in 0..3 {
            let u_plus = c(0.5)
                * (u[0][axis]
                    + m_hat[0] * u[1][axis]
                    + m_hat[1] * u[2][axis]
                    + m_hat[2] * u[3][axis]);
            u_plus_sq += u_plus * u_plus;
        }
        let shift_plus = c(0.5) * u_plus_sq / n_plus;
        return [
            shift_plus,
            m_hat[0] * shift_plus,
            m_hat[1] * shift_plus,
            m_hat[2] * shift_plus,
        ];
    }
    let over = |x: T| over_frame(x, diff, n + mu);
    let mut s = T::ZERO;
    for c in 0..4 {
        for axis in 0..3 {
            s += u[c][axis] * u[c][axis];
        }
    }
    let mut c_dot = [T::ZERO; 3];
    for a in 0..3 {
        c_dot[a] = u[0][0] * u[a + 1][0] + u[0][1] * u[a + 1][1] + u[0][2] * u[a + 1][2];
    }
    let p = m[0] * c_dot[0] + m[1] * c_dot[1] + m[2] * c_dot[2];
    [
        over(n * s - c(2.) * p),
        over(c(2.) * n * c_dot[0] - m[0] * s),
        over(c(2.) * n * c_dot[1] - m[1] * s),
        over(c(2.) * n * c_dot[2] - m[2] * s),
    ]
}

/// Exact variational derivatives of `-v_tau0 Delta tau_0 - sum_a v_{T,a} Delta T_a` at one grid
/// point with respect to the Pauli densities `n_pauli` (local potential correction `delta_v[0..4]`)
/// and the paramagnetic Pauli currents `j_a^para` (weights `w[a][axis] = -dE_xc / dj_a^para`).
///
/// The exchange-correlation current density in a uniform vector potential `A` is
/// `n_core * (w[0][axis] + v_tau[0] * A[axis])`.
pub fn current_tau_derivatives<T: Real>(
    n_pauli: [T; 4],
    u: [[T; 3]; 4],
    v_tau: [T; 4],
) -> ([T; 4], [[T; 3]; 4]) {
    let c = T::constant;
    let n = n_pauli[0];
    if n <= T::ZERO {
        return ([T::ZERO; 4], [[T::ZERO; 3]; 4]);
    }
    let m = [n_pauli[1], n_pauli[2], n_pauli[3]];
    let mu = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    let diff = n - mu;
    if fully_polarized(n, diff) {
        if mu <= T::ZERO {
            return ([T::ZERO; 4], [[T::ZERO; 3]; 4]);
        }
        let n_plus = c(0.5) * (n + mu);
        let m_hat = [m[0] / mu, m[1] / mu, m[2] / mu];
        let v_plus = v_tau[0] + m_hat[0] * v_tau[1] + m_hat[1] * v_tau[2] + m_hat[2] * v_tau[3];
        let mut u_plus = [T::ZERO; 3];
        let mut u_plus_sq = T::ZERO;
        for axis in 0..3 {
            u_plus[axis] = c(0.5)
                * (u[0][axis]
                    + m_hat[0] * u[1][axis]
                    + m_hat[1] * u[2][axis]
                    + m_hat[2] * u[3][axis]);
            u_plus_sq += u_plus[axis] * u_plus[axis];
        }
        // At float32 `n_+^2` leaves the range at tail densities: divided by `n_+` twice.
        let dv_plus = if T::TOLERANCE_UNIT > T::ZERO {
            c(0.25) * v_plus * (u_plus_sq / n_plus) / n_plus
        } else {
            c(0.25) * v_plus * u_plus_sq / (n_plus * n_plus)
        };
        let delta_v = [
            dv_plus,
            m_hat[0] * dv_plus,
            m_hat[1] * dv_plus,
            m_hat[2] * dv_plus,
        ];
        let factor = c(0.5) * v_plus / n_plus;
        let mut w = [[T::ZERO; 3]; 4];
        for axis in 0..3 {
            w[0][axis] = factor * u_plus[axis];
            for a in 0..3 {
                w[a + 1][axis] = m_hat[a] * factor * u_plus[axis];
            }
        }
        return (delta_v, w);
    }
    let over = |x: T| over_frame(x, diff, n + mu);
    let mut s = T::ZERO;
    for c in 0..4 {
        for axis in 0..3 {
            s += u[c][axis] * u[c][axis];
        }
    }
    let mut c_dot = [T::ZERO; 3];
    for a in 0..3 {
        c_dot[a] = u[0][0] * u[a + 1][0] + u[0][1] * u[a + 1][1] + u[0][2] * u[a + 1][2];
    }
    let m_dot_vt = m[0] * v_tau[1] + m[1] * v_tau[2] + m[2] * v_tau[3];
    let alpha = over(n * v_tau[0] - m_dot_vt);
    let beta = [
        over(n * v_tau[1] - v_tau[0] * m[0]),
        over(n * v_tau[2] - v_tau[0] * m[1]),
        over(n * v_tau[3] - v_tau[0] * m[2]),
    ];
    let g = alpha * s + c(2.) * (beta[0] * c_dot[0] + beta[1] * c_dot[1] + beta[2] * c_dot[2]);
    let vt_dot_c = v_tau[1] * c_dot[0] + v_tau[2] * c_dot[1] + v_tau[3] * c_dot[2];
    let delta_v = [
        over(c(4.) * n * g - (v_tau[0] * s + c(2.) * vt_dot_c)),
        over(c(-4.) * m[0] * g + (v_tau[1] * s + c(2.) * v_tau[0] * c_dot[0])),
        over(c(-4.) * m[1] * g + (v_tau[2] * s + c(2.) * v_tau[0] * c_dot[1])),
        over(c(-4.) * m[2] * g + (v_tau[3] * s + c(2.) * v_tau[0] * c_dot[2])),
    ];
    let mut w = [[T::ZERO; 3]; 4];
    for axis in 0..3 {
        w[0][axis] = c(2.)
            * (alpha * u[0][axis]
                + beta[0] * u[1][axis]
                + beta[1] * u[2][axis]
                + beta[2] * u[3][axis]);
        for a in 0..3 {
            w[a + 1][axis] = c(2.) * (alpha * u[a + 1][axis] + beta[a] * u[0][axis]);
        }
    }
    (delta_v, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_tau_derivatives_match_finite_differences_and_collinear_limit() {
        let n_pauli = [1.3, 0.2, -0.35, 0.4];
        let u = [
            [0.12, -0.07, 0.05],
            [-0.03, 0.08, -0.02],
            [0.04, 0.01, -0.06],
            [-0.05, 0.02, 0.09],
        ];
        let v_tau = [0.7, -0.15, 0.22, -0.31];
        let energy = |np: [f64; 4], uu: [[f64; 3]; 4]| -> f64 {
            let sh = current_tau_shift(np, uu);
            -(0..4).map(|a| v_tau[a] * sh[a]).sum::<f64>()
        };
        let (dv, w) = current_tau_derivatives(n_pauli, u, v_tau);
        let h = 1e-6;
        for a in 0..4 {
            let mut plus = n_pauli;
            let mut minus = n_pauli;
            plus[a] += h;
            minus[a] -= h;
            let fd = (energy(plus, u) - energy(minus, u)) / (2. * h);
            assert!(
                (dv[a] - fd).abs() < 1e-10,
                "dv[{a}]: analytic {} vs fd {}",
                dv[a],
                fd
            );
            for axis in 0..3 {
                let mut u_plus = u;
                let mut u_minus = u;
                u_plus[a][axis] += h;
                u_minus[a][axis] -= h;
                // w = -dE / du
                let fd_u = -(energy(n_pauli, u_plus) - energy(n_pauli, u_minus)) / (2. * h);
                assert!(
                    (w[a][axis] - fd_u).abs() < 1e-10,
                    "w[{a}][{axis}]: analytic {} vs fd {}",
                    w[a][axis],
                    fd_u
                );
            }
        }
        // Collinear limit along z: matches per-spin |j_s|^2 / (2 n_s).
        let (n_up, n_dn) = (0.9, 0.4);
        let j_up = [0.15, -0.04, 0.08];
        let j_dn = [-0.03, 0.06, -0.02];
        let np = [n_up + n_dn, 0., 0., n_up - n_dn];
        let uu = [
            std::array::from_fn(|k| j_up[k] + j_dn[k]),
            [0.; 3],
            [0.; 3],
            std::array::from_fn(|k| j_up[k] - j_dn[k]),
        ];
        let sh = current_tau_shift(np, uu);
        let sh_up = 0.5 * (sh[0] + sh[3]);
        let sh_dn = 0.5 * (sh[0] - sh[3]);
        let ref_up = 0.5 * j_up.iter().map(|x| x * x).sum::<f64>() / n_up;
        let ref_dn = 0.5 * j_dn.iter().map(|x| x * x).sum::<f64>() / n_dn;
        assert!((sh_up - ref_up).abs() < 1e-14);
        assert!((sh_dn - ref_dn).abs() < 1e-14);
        assert!(sh[1].abs() < 1e-15 && sh[2].abs() < 1e-15);
    }

    /// A minority frame density within the clamp's band of zero is zero for the shift too: the
    /// majority channel alone, whatever current the minority channel is handed (the general branch
    /// would divide it by the `n - |m|` of the band). Above the band the minority channel counts.
    #[test]
    fn the_shift_takes_the_majority_channel_alone_where_the_clamp_zeroes_the_minority() {
        let n = 1.3_f64;
        let u: [[f64; 3]; 4] = [[0.12, -0.07, 0.05], [0.; 3], [0.; 3], [-0.05, 0.02, 0.09]];
        // `m` along z: `m_hat = z`, `u_plus = (u_0 + u_z) / 2`, `shift = |u_plus|^2 / (2 n_plus)`.
        let majority = |mu: f64| {
            let n_plus = 0.5 * (n + mu);
            let sq: f64 = (0..3).map(|a| (0.5 * (u[0][a] + u[3][a])).powi(2)).sum();
            0.5 * sq / n_plus
        };
        // `n - |m|` is `1e-11 n` and `1e-12 n` (below the clamp's band of `2e-10 n`): majority only.
        for relative in [1e-11, 1e-12, 1e-14] {
            let mu = n * (1. - relative);
            let shift = current_tau_shift([n, 0., 0., mu], u);
            let want = majority(mu);
            assert!(
                (shift[0] - want).abs() < 1e-12 * want && (shift[3] - want).abs() < 1e-12 * want,
                "{relative}: {shift:?} against {want}"
            );
            let (_, w) = current_tau_derivatives([n, 0., 0., mu], u, [0.7, 0., 0., -0.2]);
            assert!(w.iter().flatten().all(|x| x.is_finite()));
        }
        // `n - |m| = 1e-8 n` is above the band: the minority current is divided by its density.
        let mu = n * (1. - 1e-8);
        let shift = current_tau_shift([n, 0., 0., mu], u);
        assert!(
            (shift[0] - majority(mu)).abs() > 1e-3 * majority(mu),
            "{shift:?}"
        );
    }
}
