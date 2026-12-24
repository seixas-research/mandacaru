//! The long-range (error-function) interaction `erf(w r) / r` on the radial nodes of an atom, the
//! kernel the range-separated hybrids split the Coulomb interaction with. With
//! `erf(w R) / R = 2 / sqrt(pi) int_0^w exp(-t^2 R^2) dt` and the expansion of the Gaussian in
//! modified spherical Bessel functions `i_l`, the radial kernel of the multipole `(l, m)` is
//! `g_l(r, r') = 8 sqrt(pi) int_0^w exp(-t^2 (r^2 + r'^2)) i_l(2 t^2 r r') dt`, in place of
//! `4 pi / (2 l + 1) r_<^l / r_>^{l+1}`. The short-range part is the Coulomb potential minus this.
use super::radial::Radial;
use mandacaru_math::Real;
use std::f64::consts::PI;

/// The error-function kernels of every atom: for atom `a` and degree `l`, the `nr x nr` matrix
/// (row `j` the point, column `i` the source) with the radial weights of the sources folded in, so
/// `v_lm(r_j) = sum_i matrix[j][i] rho_lm(r_i)`.
pub struct Screened<R: Real> {
    pub omega: f64,
    pub matrices: Vec<Vec<Vec<R>>>,
}

/// `exp(-x) i_l(x)` for `l = 0..out.len()`.
pub(crate) fn scaled_bessel<R: Real>(x: R, out: &mut [R]) {
    let lmax = out.len() - 1;
    let one = R::ONE;
    if x < one {
        let mut leading = one; // x^l / (2l+1)!!
        for (l, o) in out.iter_mut().enumerate() {
            if l > 0 {
                leading = leading * x / R::constant((2 * l + 1) as f64);
            }
            let mut term = one;
            let mut sum = one;
            for k in 1..24 {
                term = term * (x * x * R::constant(0.5))
                    / (R::constant(k as f64) * R::constant((2 * l + 2 * k + 1) as f64));
                sum += term;
            }
            *o = leading * sum * (-x).exp();
        }
        return;
    }
    // Downward recurrence from above, normalized to exp(-x) i_0 = (1 - exp(-2x)) / (2x).
    let start = lmax + 30 + x.report() as usize;
    let (mut above, mut here) = (R::ZERO, R::constant(1e-30));
    for l in (0..=start).rev() {
        // here = f_l, above = f_{l+1}
        if l <= lmax {
            out[l] = here;
        }
        let below = above + R::constant((2 * l + 1) as f64) / x * here;
        above = here;
        here = below;
        if here > R::constant(1e20) {
            let s = R::constant(1e-20);
            here *= s;
            above *= s;
            for o in out.iter_mut() {
                *o *= s;
            }
        }
    }
    // `here` is now f_{-1}; f_0 was stored as out[0].
    let exact = (one - (-(x + x)).exp()) / (x + x);
    let scale = exact / out[0];
    for o in out.iter_mut() {
        *o *= scale;
    }
}

/// The Gauss-Legendre nodes and weights of `[0, omega]` the kernels integrate over `t` with: 8
/// points on each of 7 geometric panels.
fn nodes<R: Real>(omega: f64) -> Vec<(R, R)> {
    // Gauss-Legendre of 8 points on geometric panels of `[0, omega]`.
    const X: [f64; 4] = [
        0.1834346424956498,
        0.5255324099163290,
        0.7966664774136267,
        0.9602898564975363,
    ];
    const W: [f64; 4] = [
        0.3626837833783620,
        0.3137066458778873,
        0.2223810344533745,
        0.1012285362903763,
    ];
    let mut nodes: Vec<(R, R)> = vec![];
    let panels = 7;
    for p in 0..panels {
        let hi = omega / f64::powi(2., p);
        let lo = if p + 1 == panels { 0. } else { hi / 2. };
        let (mid, half) = (0.5 * (hi + lo), 0.5 * (hi - lo));
        for k in 0..4 {
            for sign in [-1., 1.] {
                nodes.push((
                    R::constant(mid + sign * half * X[k]),
                    R::constant(half * W[k]),
                ));
            }
        }
    }
    nodes
}

/// The error-function kernel of every degree between the target radii `targets` and the nodes of
/// `sources` (their weights folded in): entry `[l][j * sources.len() + i]`, so that the degree-`l`
/// component of the potential at `targets[j]` is `sum_i entry rho_l(sources[i])`. The rows run in
/// parallel. The kernels are formed in the scalar `R` of the run (the radii and weights of the
/// rules enter `R` rounded once, as in [`Screened::new`]).
pub(crate) fn rectangular<R: Real>(
    targets: &[f64],
    sources: &Radial,
    lmax: usize,
    omega: f64,
) -> Vec<Vec<R>> {
    use rayon::prelude::*;
    let nodes = nodes::<R>(omega);
    let prefactor = R::constant(8. * PI.sqrt());
    let ns = sources.len();
    let radii: Vec<R> = sources.r.iter().map(|&v| R::constant(v)).collect();
    let weights: Vec<R> = sources.weight.iter().map(|&v| R::constant(v)).collect();
    let rows: Vec<Vec<Vec<R>>> = targets
        .par_iter()
        .map(|&rj| {
            let rj = R::constant(rj);
            let mut bessel = vec![R::ZERO; lmax + 1];
            let mut row: Vec<Vec<R>> = (0..=lmax).map(|_| vec![R::ZERO; ns]).collect();
            for i in 0..ns {
                let gap = rj - radii[i];
                let product = rj * radii[i];
                let mut sum = vec![R::ZERO; lmax + 1];
                for &(t, w) in &nodes {
                    let t2 = t * t;
                    let envelope = (-(t2 * gap * gap)).exp();
                    scaled_bessel(R::constant(2.) * t2 * product, &mut bessel);
                    for l in 0..=lmax {
                        sum[l] += w * envelope * bessel[l];
                    }
                }
                for l in 0..=lmax {
                    row[l][i] = prefactor * sum[l] * weights[i];
                }
            }
            row
        })
        .collect();
    (0..=lmax)
        .map(|l| {
            let mut out = vec![R::ZERO; targets.len() * ns];
            for (j, row) in rows.iter().enumerate() {
                out[j * ns..(j + 1) * ns].copy_from_slice(&row[l]);
            }
            out
        })
        .collect()
}

impl<R: Real> Screened<R> {
    /// The kernels of the atoms' radial rules, for degrees `0..=lmax`.
    pub fn new(radials: &[&Radial], lmax: usize, omega: f64) -> Self {
        let nodes = nodes::<R>(omega);
        let prefactor = R::constant(8. * PI.sqrt());
        let matrices = radials
            .iter()
            .map(|radial| {
                let nr = radial.len();
                let r: Vec<R> = radial.r.iter().map(|&v| R::constant(v)).collect();
                let weight: Vec<R> = radial.weight.iter().map(|&v| R::constant(v)).collect();
                let mut out: Vec<Vec<R>> = (0..=lmax).map(|_| vec![R::ZERO; nr * nr]).collect();
                let mut bessel = vec![R::ZERO; lmax + 1];
                for j in 0..nr {
                    for i in 0..nr {
                        let gap = r[j] - r[i];
                        let product = r[j] * r[i];
                        let mut sum = vec![R::ZERO; lmax + 1];
                        for &(t, w) in &nodes {
                            let t2 = t * t;
                            let envelope = (-(t2 * gap * gap)).exp();
                            scaled_bessel(R::constant(2.) * t2 * product, &mut bessel);
                            for l in 0..=lmax {
                                sum[l] += w * envelope * bessel[l];
                            }
                        }
                        for l in 0..=lmax {
                            out[l][j * nr + i] = prefactor * sum[l] * weight[i];
                        }
                    }
                }
                out
            })
            .collect();
        Self { omega, matrices }
    }
}
