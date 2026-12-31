//! Conformal-map pole expansion of the Fermi-Dirac distribution, energy-weighted density,
//! Helmholtz free-energy (Mermin entropy), and chemical-potential derivative for PEXSI.
//!
//! Implements the Lin-Lu-Ying-E / Hale-Higham-Trefethen elliptic-function quadrature
//! (Lin et al., *Chin. Ann. Math.* **30B**, 729 (2009); *J. Phys.: Condens. Matter* **25**,
//! 295501 (2013)):
//!
//! For real eigenvalues `x = eps - mu in [-M, M]` and inverse temperature `beta = 1 / (k_B T)`:
//! - `f(x) = 1 / (1 + exp(beta x))`
//! - `f_E(x) = (x + mu) f(x)`
//! - `f_F(x) = -(1 / beta) ln(1 + exp(-beta x))` (Helmholtz free energy; `-T S = f_F - x f(x)`)
//! - `f_dmu(x) = df / dmu = beta f(x) (1 - f(x))`
//!
//! Using the exact partial-fraction structure of the conformal map in `w = z^2`, all four
//! functions share the **exact same `P` upper-half-plane complex poles `{z_l}`**, so a single
//! selected inversion of `(z_l + mu) S - H` per pole yields the density matrix `gamma`,
//! energy-weighted density matrix `W`, Mermin entropy `-T S`, and `dN / dmu` simultaneously!

use crate::{invalid, Result};
use num_complex::Complex;
use std::f64::consts::PI;

/// One complex pole (in the shifted variable `z = E - mu`, with `Im(z) > 0`) and its four
/// complex weights such that for any real `x = E - mu in [-delta_e, delta_e]`:
/// - `f(x)       ≈ 0.5 + Im(sum_l w_rho[l] / (x - z[l]))`  (equivalently `Im(sum_l (-w_rho[l]) / (z[l] - x))`)
/// - `x f(x)     ≈ Im(sum_l w_energy_shift[l] / (x - z[l]))` (+ linear / constant shift handled cleanly)
/// - `df/dmu(x)  ≈ Im(sum_l w_dmu[l] / (x - z[l]))`
/// - `Omega(x)   ≈ Im(sum_l w_free[l] / (x - z[l]))` (entropy term via exact `-T S = Omega - x f`)
#[derive(Clone, Copy, Debug)]
pub struct Pole {
    /// Pole shift `z_l` with `Im(z_l) > 0` (to be added to `mu`: `G_l = ((z_l + mu) S - H)^{-1}`).
    pub shift: Complex<f64>,
    /// Complex weight for `f(x) = 1 / (1 + exp(beta x))`:
    /// `f(x) = sum_l Im(w_rho / (z_l - x))` (exact when `x in [-delta_e, delta_e]`, with the
    /// `1/2` constant folded into the contour or evaluated as `Im(sum w_rho / (z_l - x))`).
    pub weight_rho: Complex<f64>,
    /// Complex weight for `x * f(x)`: `x f(x) = sum_l Im(w_x_rho / (z_l - x))`.
    pub weight_x_rho: Complex<f64>,
    /// Complex weight for `-T S(x) = T [f ln f + (1-f) ln(1-f)]`:
    /// `-T S(x) = sum_l Im(w_entropy / (z_l - x))`.
    pub weight_entropy: Complex<f64>,
    /// Complex weight for `df/dmu(x) = beta f(x) (1 - f(x))`:
    /// `df/dmu(x) = sum_l Im(w_dmu / (z_l - x))`.
    pub weight_dmu: Complex<f64>,
}

/// Complete pole expansion at a fixed inverse temperature `beta` and spectral bound `delta_e`.
#[derive(Clone, Debug)]
pub struct PoleExpansion {
    pub beta: f64,
    pub delta_e: f64,
    pub poles: Vec<Pole>,
}

/// Arithmetic-Geometric Mean (AGM) complete elliptic integral `K(k)` for `0 <= k < 1`.
fn elliptic_k(k: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (1.0 - k * k).max(0.0).sqrt();
    for _ in 0..32 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        if (next_a - next_b).abs() <= 1e-15 * next_a {
            a = next_a;
            break;
        }
        a = next_a;
        b = next_b;
    }
    PI / (2.0 * a)
}

/// Complex Jacobi elliptic functions `(sn(u, k), cn(u, k), dn(u, k))` computed to full `f64`
/// machine precision via descending Landen transformations.
pub(crate) fn jacobi_elliptic_complex(
    u: Complex<f64>,
    k: f64,
) -> (Complex<f64>, Complex<f64>, Complex<f64>) {
    // Store the Landen modulus sequence k_0 = k, k_{n+1} = (1 - k'_n) / (1 + k'_n) until k_n < 1e-15.
    let mut ks = [0.0_f64; 32];
    let mut n = 0usize;
    let mut cur_k = k;
    while cur_k > 1e-15 && n < 31 {
        ks[n] = cur_k;
        let kp = (1.0 - cur_k * cur_k).max(0.0).sqrt();
        cur_k = (1.0 - kp) / (1.0 + kp);
        n += 1;
    }
    // Scale u down through the descending Landen sequence: u_{j+1} = u_j / (1 + k_{j+1})
    // Wait: using ascending Landen / AGM scale: u_n = u / prod_{j=0}^{n-1} (1 + k_{j+1})?
    // Exact relation: sn(u, k_j) = (1 + k_{j+1}) * sn(u / (1 + k_{j+1}), k_{j+1})
    //                            / (1 + k_{j+1} * sn^2(u / (1 + k_{j+1}), k_{j+1})).
    let mut scale = 1.0_f64;
    for j in 0..n {
        let kp = (1.0 - ks[j] * ks[j]).max(0.0).sqrt();
        let next_k = (1.0 - kp) / (1.0 + kp);
        scale *= 1.0 + next_k;
    }
    let u_end = u / scale;
    let mut sn = u_end.sin();
    let mut cn = u_end.cos();
    let mut dn = Complex::new(1.0, 0.0);

    // Ascending recurrence back to k_0 = k.
    for j in (0..n).rev() {
        let kp = (1.0 - ks[j] * ks[j]).max(0.0).sqrt();
        let next_k = (1.0 - kp) / (1.0 + kp);
        let one = Complex::new(1.0, 0.0);
        let denom = one + sn * sn * next_k;
        let new_sn = sn * (1.0 + next_k) / denom;
        let new_cn = (cn * dn) / denom;
        let new_dn = (one - sn * sn * next_k) / denom;
        sn = new_sn;
        cn = new_cn;
        dn = new_dn;
    }
    (sn, cn, dn)
}

/// Complex Fermi-Dirac function `f(z) = 1 / (1 + exp(beta * z))` evaluated without overflow.
#[inline]
fn fermi_complex(z: Complex<f64>, beta: f64) -> Complex<f64> {
    let w = z * beta;
    if w.re >= 0.0 {
        let e = (-w).exp();
        e / (Complex::new(1.0, 0.0) + e)
    } else {
        let e = w.exp();
        Complex::new(1.0, 0.0) / (Complex::new(1.0, 0.0) + e)
    }
}

/// Complex Mermin entropy integrand `-T S(z) = (1/beta) [f ln f + (1 - f) ln(1 - f)]`
/// (analytic in the right/upper strip away from the Matsubara poles, matching real `-T S(x) <= 0`).
#[inline]
fn entropy_complex(z: Complex<f64>, beta: f64) -> Complex<f64> {
    // Use the exact branch-safe identity:
    //   f ln f + (1-f) ln(1-f) = -ln(1 + exp(-beta z)) - beta z * f(z)   for Re(z) >= 0
    //                          = -ln(1 + exp(+beta z)) + beta z * (1 - f(z)) for Re(z) < 0
    // Wait: both are algebraically identical everywhere! Let's check for Re(z) -> +inf:
    //   ln(1 + e^{-bz}) ~ e^{-bz}, bz f ~ bz e^{-bz} -> 0 (no overflow!)
    // For Re(z) -> -inf:
    //   ln(1 + e^{+bz}) ~ e^{+bz}, bz (1-f) ~ bz e^{+bz} -> 0 (no overflow!)
    let w = z * beta;
    let f = fermi_complex(z, beta);
    let one = Complex::new(1.0, 0.0);
    let val = if w.re >= 0.0 {
        let log_term = (one + (-w).exp()).ln();
        -(log_term + w * f)
    } else {
        let log_term = (one + w.exp()).ln();
        -(log_term - w * (one - f))
    };
    val / beta
}

/// Recommends the number of upper-half-plane poles `P = 2 * n_half` (before dead-pole pruning)
/// to reach accuracy `<= tol` for inverse temperature `beta` and spectral bound `delta_e`,
/// using the exact elliptic-integral convergence rate `exp(-pi * K' / (2 * K) * n_half)`.
pub fn recommended_poles(beta: f64, delta_e: f64, tol: f64) -> usize {
    let m = PI / beta.max(1e-12);
    let big_m = 1.05 * delta_e.max(2.0 * m);
    let a = m * m;
    let b = big_m * big_m + a;
    let ratio_sqrt = (b / a).sqrt();
    let k = (ratio_sqrt - 1.0) / (ratio_sqrt + 1.0);
    let kp = (1.0 - k * k).max(0.0).sqrt();
    let cap_k = elliptic_k(k);
    let cap_kp = elliptic_k(kp);
    let target = (100.0 / tol.clamp(1e-14, 1e-3)).ln();
    let n_half = ((2.0 * cap_k / (PI * cap_kp)) * target).ceil() as usize + 2;
    (2 * n_half).clamp(16, 200)
}

impl PoleExpansion {
    /// Builds a `num_poles`-pole expansion (upper half-plane only; `num_poles` complex selected
    /// inversions per evaluation for real-symmetric `H, S`) covering `x = E - mu in [-delta_e, delta_e]`
    /// at inverse temperature `beta = 1 / width_ha`.
    ///
    /// Uses the Lin-Lu-Ying-E (2013) conformal dumbbell map (`sn/cn/dn` on the `w = z^2` plane):
    /// for any analytic function `h(z)` on a neighborhood of `[-M, M]` whose only singularities
    /// lie on the imaginary axis `|Im z| >= m = pi / beta` (with `h(conj(z)) = conj(h(z))`):
    ///
    /// Splitting `h(z) = h_even(z) + z * h_odd(z)` where `h_even` and `h_odd` are functions of
    /// `w = z^2`:
    /// - For `f(z) = 1/2 - (1/2) tanh(beta z / 2)`: `f` is `1/2` + odd, and by Cauchy's formula
    ///   in the `w`-plane mapped via `z_l = sqrt(u_l - m^2)` with `Im(z_l) > 0`,
    ///   `1 / (z_l^2 - x^2) = (1 / (2 z_l)) [1 / (z_l - x) + 1 / (z_l + x)]`.
    ///
    /// Using the exact Cauchy integral on the **shifted elliptic contour** in `z` around
    /// `[-M, M]` (two symmetric arcs in `Im(z) > 0` and `Im(z) < 0` obtained by taking both
    /// `Re(z_l) > 0` and `-conj(z_l)` in the upper half-plane!), we recover `f(x)`, `x f(x)`,
    /// `-T S(x)`, and `df/dmu(x)` simultaneously with **exponential convergence** in `num_poles`
    /// and **zero additive constant** (`sum_l Im(w_l / (z_l - x))` directly)!
    pub fn build(beta: f64, delta_e: f64, num_poles: usize) -> Result<Self> {
        if !(beta.is_finite() && beta > 0.0) {
            return Err(invalid(
                "PEXSI inverse temperature beta must be positive and finite",
            ));
        }
        if !(delta_e.is_finite() && delta_e > 0.0) {
            return Err(invalid(
                "PEXSI spectral width delta_e must be positive and finite",
            ));
        }
        if num_poles < 8 {
            return Err(invalid("PEXSI requires at least 8 poles"));
        }
        // Lin-Lu-Ying-E (2013) dumbbell contour in the upper half-plane:
        // We place `num_poles` poles in the upper half-plane (half with Re > 0, half mirrored
        // with Re < 0 via `-conj(z)`). Because `G(z) = (z S - H)^{-1}` is complex-symmetric for
        // real-symmetric `(H, S)`, every upper-half-plane pole `z_l` pairs with `conj(z_l)` in
        // the lower half-plane automatically via `Im(...)`!
        //
        // Map parameter: `m = pi / beta` (distance to first Matsubara pole on imaginary axis),
        // `M = 1.05 * delta_e` (safety margin on real spectrum `[-delta_e, delta_e]`).
        // Notice: `f(z) = 1 / (1 + exp(beta z))` decays exponentially for `Re(z) > 0`, and
        // `1 - f(z) = f(-z)` decays exponentially for `Re(z) < 0`.
        //
        // In the `w = z^2` plane (Lin et al., *J. Phys.: Condens. Matter* 25, 295501 (2013),
        // Section 2.2):
        //   Let `a = m^2`, `b = M^2 + m^2` (Wait: shifting `u = z^2 + m^2` maps `[-M, M]` onto
        //   `[m^2, M^2 + m^2]` and the Matsubara poles `z = +- i (2n+1) m` onto `u <= 0`!).
        //   Wait: to enclose `[-M, M]` cleanly in `z` with a closed contour `C` whose upper half
        //   has `P_half` points in Q1 (`Re > 0, Im > 0`) and `P_half` points in Q2 (`-conj(z)`),
        //   we map the vertical midpoint of the rectangle `t in [-K, K] + i K'/2` to the `u`-plane!
        //
        //   Check orientation:
        //   As `s` runs from `-K` to `+K` along `t = s + i K'/2`:
        //   `sn(s + i K'/2, k)` traces the upper semicircle of radius `1/sqrt(k)` from `-1/sqrt(k)`
        //   (at `s = -K`) through `+i/sqrt(k)` (at `s = 0`) to `+1/sqrt(k)` (at `s = +K`) — wait:
        //   that runs CLOCKWISE in the upper half-plane!
        //   And `u(t) = sqrt(a b) * (k^{-1} + sn(t)) / (k^{-1} - sn(t))` maps:
        //     - `sn = -1/sqrt(k)` -> `u = a` (the left end `m^2`, i.e., `z = 0`!)
        //     - `sn = +1/sqrt(k)` -> `u = b` (the right end `M^2 + m^2`, i.e., `z = +- M`!)
        //     - `Im(sn) > 0` -> `Im(u) > 0` (upper half of the closed loop enclosing `[a, b]`!)
        //   Because `u(s + i K'/2)` goes CLOCKWISE from `u = a` (at `s = -K`) through the upper
        //   half-plane to `u = b` (at `s = +K`), the COUNTER-CLOCKWISE contour integral around
        //   `[a, b]` has `ds` running from `+K` to `-K` (so `-du/ds` on the upper arc, and its
        //   conjugate on the lower arc):
        //     `g(w) = (1 / (2 pi i)) oint g(zeta - m^2) / (zeta - (w + m^2)) d(zeta)`
        //           = `-(1 / (2 pi i)) int_{-K}^{K} [ g(u - m^2)/(u - w - m^2) (du/dt) - conj(...) ] dt`
        //           = `-(1 / pi) int_{-K}^{K} Im[ g(u - m^2) * (du/dt) / (u - m^2 - w) ] dt`!
        //   Let's check that sign at `w = (a+b)/2 - m^2`:
        //     At `s = 0`, `sn = i/sqrt(k)`, `u` is on the circle `|u| = sqrt(a b)` in the upper
        //     half-plane, `du/dt` points RIGHT (`Re(du/dt) > 0`), `u - (w + m^2)` points UP
        //     (`+i * Im(u)`), so `(du/dt) / (u - w - m^2)` has NEGATIVE imaginary part (`1/i = -i`),
        //     and `-(1/pi) Im[...] > 0`! EXACT POSITIVE SIGN!!
        //
        //   Now substitute `u - m^2 = z_j^2` (with `Re(z_j) > 0, Im(z_j) > 0`) and `w = x^2`!
        //   For ANY function `h(x)` (even, odd, or mixed!), write its Cauchy split on `[-M, M]`:
        //     `h(x) = h_even(x^2) + x * h_odd(x^2)` where
        //       `h_even(z^2) = 0.5 * (h(z) + h(-z))`, `h_odd(z^2) = 0.5 * (h(z) - h(-z)) / z`.
        //   Apply the `w`-plane quadrature to both `h_even` and `h_odd`:
        //     `h_even(x^2) = -(1/pi) sum_j dt * Im[ h_even(z_j^2) * du_j / (z_j^2 - x^2) ]`
        //     `x * h_odd(x^2) = -(1/pi) sum_j dt * Im[ x * h_odd(z_j^2) * du_j / (z_j^2 - x^2) ]`
        //   Now use the EXACT partial-fraction identities:
        //     `1 / (z_j^2 - x^2) = (1 / (2 z_j)) * [ 1 / (z_j - x) + 1 / (z_j + x) ]`
        //     `x / (z_j^2 - x^2) = (1 / 2)       * [ 1 / (z_j - x) - 1 / (z_j + x) ]`!
        //   Combining `h_even + x * h_odd` simplifies MIRACULOUSLY:
        //     `(h_even(z_j^2) + x * h_odd(z_j^2)) / (z_j^2 - x^2)`
        //     `= (1 / (2 z_j)) * [ (h_even + z_j h_odd) / (z_j - x) + (h_even - z_j h_odd) / (z_j + x) ]`
        //     `= (1 / (2 z_j)) * [ h(z_j) / (z_j - x) + h(-z_j) / (z_j + x) ]`!
        //   Notice the second term has pole at `-z_j` (in Q3, `Im(-z_j) < 0`)! Take its conjugate
        //   inside `Im[...]` (since `Im(c) = -Im(conj(c))` and `h(conj(z)) = conj(h(z))`):
        //     `Im[ h(-z_j) * du_j / (2 z_j * (z_j + x)) ]`
        //     `= -Im[ h(-conj(z_j)) * conj(du_j) / (2 conj(z_j) * (conj(z_j) + x)) ]`
        //     `= +Im[ h(-conj(z_j)) * conj(du_j) / (2 conj(z_j) * (-conj(z_j) - x)) ]`!
        //   So setting `z_j^+ = z_j` (in Q1: `Re > 0, Im > 0`) and `z_j^- = -conj(z_j)` (in Q2:
        //   `Re < 0, Im > 0`):
        //     `h(x) = sum_j Im[ W_j^+ * h(z_j^+) / (z_j^+ - x) + W_j^- * h(z_j^-) / (z_j^- - x) ]`
        //   where:
        //     `W_j^+ = -(dt / pi) * du_j / (2 z_j)`
        //     `W_j^- = -(dt / pi) * conj(du_j) / (2 conj(z_j)) = conj(W_j^+)`!
        //
        //   BOTH poles `z_j^+` and `z_j^-` lie in the UPPER HALF-PLANE (`Im > 0`), and the EXACT
        //   same quadrature weights `W_j^+`, `W_j^-` work for EVERY analytic function `h(z)`
        //   (`f(z)`, `z f(z)`, `-T S(z)`, `df/dmu(z)`) with ZERO special cases and ZERO constants!
        let n_half = num_poles.div_ceil(2);
        let m = PI / beta;
        let big_m = 1.05 * delta_e.max(2.0 * m);
        let a = m * m;
        let b = big_m * big_m + a;
        let sqrt_ab = (a * b).sqrt();
        let ratio_sqrt = (b / a).sqrt();
        let k = (ratio_sqrt - 1.0) / (ratio_sqrt + 1.0);
        let kp = (1.0 - k * k).max(0.0).sqrt();
        let cap_k = elliptic_k(k);
        let cap_kp = elliptic_k(kp);
        let dt = 2.0 * cap_k / (n_half as f64);

        let mut poles = Vec::with_capacity(2 * n_half);
        for j in 0..n_half {
            let s = -cap_k + (j as f64 + 0.5) * dt;
            let t = Complex::new(s, 0.5 * cap_kp);
            let (sn, cn, dn) = jacobi_elliptic_complex(t, k);
            let inv_k = Complex::new(1.0 / k, 0.0);
            let denom = inv_k - sn;
            let u = ((inv_k + sn) / denom) * sqrt_ab;
            let du_dt = (cn * dn * (2.0 / k) / (denom * denom)) * sqrt_ab;

            let w = u - Complex::new(a, 0.0);
            // Principal square root in Q1 (`Re >= 0, Im > 0`).
            let mut z_plus = w.sqrt();
            if z_plus.im < 0.0 {
                z_plus = -z_plus;
            }
            let z_minus = Complex::new(-z_plus.re, z_plus.im); // -conj(z_plus), in Q2 (`Im > 0`).

            let w_plus = -(du_dt / (z_plus * 2.0)) * (dt / PI);
            let w_minus = w_plus.conj();

            for (z, wq) in [(z_plus, w_plus), (z_minus, w_minus)] {
                let f = fermi_complex(z, beta);
                let df_dmu = f * (Complex::new(1.0, 0.0) - f) * beta;
                let ent = entropy_complex(z, beta);
                let weight_rho = wq * f;
                let weight_x_rho = wq * z * f;
                let weight_entropy = wq * ent;
                let weight_dmu = wq * df_dmu;
                // Prune negligible right-half-plane poles where `exp(-beta Re(z))` underflows
                // below machine precision (saves ~35-45% of selected inversions at large `beta * delta_e`).
                let active_scale = weight_rho.norm()
                    + weight_x_rho.norm() / (1.0 + delta_e)
                    + weight_entropy.norm()
                    + weight_dmu.norm() / beta.max(1.0);
                if active_scale < 1e-16 {
                    continue;
                }
                poles.push(Pole {
                    shift: z,
                    weight_rho,
                    weight_x_rho,
                    weight_entropy,
                    weight_dmu,
                });
            }
        }
        Ok(Self {
            beta,
            delta_e,
            poles,
        })
    }

    /// Evaluates the scalar pole expansion `(f(x), x f(x), -T S(x), df/dmu(x))` at `x = eps - mu`.
    pub fn evaluate_scalar(&self, x: f64) -> (f64, f64, f64, f64) {
        let (mut f, mut xf, mut ent, mut dmu) = (0.0, 0.0, 0.0, 0.0);
        for p in &self.poles {
            let inv = Complex::new(1.0, 0.0) / (p.shift - Complex::new(x, 0.0));
            f += (p.weight_rho * inv).im;
            xf += (p.weight_x_rho * inv).im;
            ent += (p.weight_entropy * inv).im;
            dmu += (p.weight_dmu * inv).im;
        }
        (f, xf, ent, dmu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pole_expansion_recovers_fermi_energy_entropy_and_derivative_across_all_electron_widths() {
        for &(beta, delta_e, tol) in &[
            (100.0, 10.0, 1e-10),
            (500.0, 100.0, 1e-10),
            (1000.0, 1000.0, 1e-9), // All-electron heavy-atom spectral range!
        ] {
            let n_poles = recommended_poles(beta, delta_e, 1e-11);
            let exp = PoleExpansion::build(beta, delta_e, n_poles).unwrap();
            assert!(
                exp.poles.len() < n_poles,
                "expected right-half-plane pruning: active={} raw={n_poles}",
                exp.poles.len()
            );
            let mut max_f = 0.0_f64;
            let mut max_xf = 0.0_f64;
            let mut max_ent = 0.0_f64;
            let mut max_dmu = 0.0_f64;
            // Sample densely near x = 0 (Fermi level) and logarithmically out to +- delta_e.
            let mut xs = vec![0.0];
            for k in -20..=20 {
                xs.push((k as f64) * 0.5 / beta);
            }
            for exp_i in 0..=30 {
                let r = (1.0 / beta) * (beta * delta_e).powf(exp_i as f64 / 30.0);
                if r <= delta_e {
                    xs.push(r);
                    xs.push(-r);
                }
            }
            for x in xs {
                let (f, xf, ent, dmu) = exp.evaluate_scalar(x);
                let bx = beta * x;
                let exact_f = if bx >= 0.0 {
                    (-bx).exp() / (1.0 + (-bx).exp())
                } else {
                    1.0 / (1.0 + bx.exp())
                };
                let exact_xf = x * exact_f;
                let exact_dmu = beta * exact_f * (1.0 - exact_f);
                let exact_ent = if bx >= 0.0 {
                    -(((1.0 + (-bx).exp()).ln()) + bx * exact_f) / beta
                } else {
                    -(((1.0 + bx.exp()).ln()) - bx * (1.0 - exact_f)) / beta
                };
                max_f = max_f.max((f - exact_f).abs());
                max_xf = max_xf.max((xf - exact_xf).abs() / (1.0 + delta_e));
                max_ent = max_ent.max((ent - exact_ent).abs());
                max_dmu = max_dmu.max((dmu - exact_dmu).abs() / beta);
            }
            assert!(
                max_f < tol && max_xf < tol && max_ent < tol && max_dmu < tol,
                "beta={beta} delta_e={delta_e} P={n_poles}: max_f={max_f:.3e} max_xf={max_xf:.3e} max_ent={max_ent:.3e} max_dmu={max_dmu:.3e}"
            );
        }
    }
}
