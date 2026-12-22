//! rVV10 nonlocal correlation on the atom-centered points: the same energy as the uniform-grid
//! evaluation in `mandacaru_models::nonlocal` (without its interpolation of the kernel in `q`),
//! summed over every pair of points,
//!
//! `E = beta int n - 3/4 sum_ij w_i w_j T_i T_j K(R_ij; h_i, h_j)`,
//!
//! `T = n kappa^(-3/2)`, `K = 1 / [(h_i R^2 + 1)(h_j R^2 + 1)((h_i + h_j) R^2 + 2)]` and `h` the
//! saturated `q = omega / kappa`. The kernel is smooth (its width is at least `1 / sqrt(q_cut)`
//! bohr) but the density is not, so the double sum runs over all points: its cost is quadratic in
//! the number of points. The potentials are the exact derivatives of this discrete energy.
use mandacaru_math::Real;
use mandacaru_models::nonlocal::{beta, Options};
use rayon::prelude::*;
use std::f64::consts::PI;

pub(crate) const SOURCE_FLOOR: f64 = 1e-14;

/// `h(q)` and `dh/dq`: the smooth saturation of `q` at `cut`.
fn saturation<R: Real>(q: R, cut: f64) -> (R, R) {
    let cut_s = R::constant(cut);
    if q >= R::constant(2. * cut) {
        return (cut_s, R::ZERO);
    }
    let x = q / cut_s;
    let (mut sum, mut slope, mut power) = (R::ZERO, R::ZERO, R::ONE);
    for m in 1..=12 {
        slope += power;
        power *= x;
        sum += power / R::constant(m as f64);
    }
    let damping = (-sum).exp();
    (-cut_s * (-sum).exp_m1(), damping * slope)
}

/// The nonlocal energy and its partial derivatives per unit weight: with respect to the total
/// density `n` and to `sigma = |grad n|^2`, at every point (zero where `n` is below `cutoff`).
pub struct Nonlocal<R> {
    pub energy: R,
    /// `dE/dw` at every point: the energy per unit weight of the point (its share of the pair sum
    /// counted once as a target and once as a source).
    pub weight_derivative: Vec<R>,
    pub density: Vec<R>,
    pub sigma: Vec<R>,
}

pub(crate) struct Local<R> {
    pub(crate) t: R,
    pub(crate) h: R,
    pub(crate) dh_dn: R,
    pub(crate) dh_ds: R,
    pub(crate) dt_dn: R,
}

pub(crate) fn locals<R: Real>(n: &[R], sigma: &[R], b: f64, cutoff: R) -> Vec<Option<Local<R>>> {
    let options = Options {
        b,
        ..Default::default()
    };
    let count = n.len();
    let kappa_scale = R::constant(b * 1.5 * PI * (9. * PI).powf(-1. / 6.));
    (0..count)
        .map(|g| {
            if n[g] <= cutoff {
                return None;
            }
            let density = n[g];
            let kappa = kappa_scale * density.powf(R::constant(1. / 6.));
            let ratio = sigma[g] / (density * density);
            let gap2 = R::constant(options.c) * ratio * ratio;
            let omega = (gap2 + R::constant(4. * PI) * density / R::constant(3.)).sqrt();
            let q = omega / kappa;
            let dq_dn = (R::constant(-4.) * gap2 / density + R::constant(4. * PI / 3.))
                / (R::constant(2.) * omega * kappa)
                - q / (R::constant(6.) * density);
            let dq_ds = if R::TOLERANCE_UNIT > R::ZERO {
                R::constant(options.c) * (ratio / (omega * kappa)) / (density * density)
            } else {
                R::constant(options.c) * sigma[g] / (density.powi(4) * omega * kappa)
            };
            let (h, dh) = saturation(q, options.q_cut);
            let t = density * kappa.powf(R::constant(-1.5));
            Some(Local {
                t,
                h,
                dh_dn: dh * dq_dn,
                dh_ds: dh * dq_ds,
                dt_dn: R::constant(0.75) * t / density,
            })
        })
        .collect()
}

pub fn evaluate<R: Real>(
    points: &[[f64; 3]],
    weight: &[R],
    n: &[R],
    sigma: &[R],
    b: f64,
    cutoff: R,
) -> Nonlocal<R> {
    let count = points.len();
    let locals = locals(n, sigma, b, cutoff);
    let coordinates: Vec<[R; 3]> = points.iter().map(|p| p.map(R::constant)).collect();
    // The source of every point: `w T` and `h`, and its position.
    let active: Vec<usize> = (0..count).filter(|&g| locals[g].is_some()).collect();
    let source: Vec<(R, R, [R; 3])> = active
        .iter()
        .map(|&g| {
            let l = locals[g].as_ref().unwrap();
            (weight[g] * l.t, l.h, coordinates[g])
        })
        .collect();
    // A source weighing less than `SOURCE_FLOOR` moves any `F` by less than half of it (the kernel
    // is at most 1/2): the tail of the radial rule, where `n` is negligible, is not summed over.
    let kept: Vec<(R, R, [R; 3])> = source
        .iter()
        .copied()
        .filter(|s| s.0 > R::constant(SOURCE_FLOOR))
        .collect();
    let two = R::constant(2.);
    // For each target point `i`: `F_i = sum_j w_j T_j K_ij` and `G_i = sum_j w_j T_j dK_ij/dh_i`.
    let sums: Vec<(R, R)> = source
        .par_iter()
        .map(|&(_, hi, pi)| {
            let (mut f, mut gsum) = (R::ZERO, R::ZERO);
            for &(wt, hj, pj) in &kept {
                let dx = pi[0] - pj[0];
                let dy = pi[1] - pj[1];
                let dz = pi[2] - pj[2];
                let x = dx * dx + dy * dy + dz * dz;
                let d1 = hi * x + R::ONE;
                let d2 = hj * x + R::ONE;
                let d3 = (hi + hj) * x + two;
                // One division: `1/d1 = d2 d3 / (d1 d2 d3)` and `1/d3 = d1 d2 / (d1 d2 d3)`.
                let inverse = R::ONE / (d1 * d2 * d3);
                f += wt * inverse;
                gsum -= wt * inverse * x * inverse * (d2 * d3 + d1 * d2);
            }
            (f, gsum)
        })
        .collect();
    let correction = R::constant(beta(b));
    let mut out = Nonlocal {
        energy: R::ZERO,
        weight_derivative: vec![R::ZERO; count],
        density: vec![R::ZERO; count],
        sigma: vec![R::ZERO; count],
    };
    let three_halves = R::constant(1.5);
    for g in 0..count {
        if locals[g].is_some() {
            out.energy += correction * weight[g] * n[g];
            out.density[g] = correction;
            out.weight_derivative[g] = correction * n[g];
        }
    }
    for (k, &g) in active.iter().enumerate() {
        let l = locals[g].as_ref().unwrap();
        let (f, gsum) = sums[k];
        out.energy -= R::constant(0.75) * source[k].0 * f;
        out.weight_derivative[g] -= three_halves * l.t * f;
        out.density[g] -= three_halves * (f * l.dt_dn + l.t * gsum * l.dh_dn);
        out.sigma[g] -= three_halves * l.t * gsum * l.dh_ds;
    }
    out
}

/// The force of the pair term on every atom (`3 * atoms` values, Hartree per Bohr): the points of
/// an atom move with it (`owner[i]` is the atom of point `i`), so only the kernel's dependence on
/// the distance between two points is left, `dE/dR_A = -3 sum_(i of A) w_i T_i sum_j w_j T_j
/// dK_ij/d(R^2) (r_i - r_j)`. The sums run over the sources `evaluate` keeps.
pub fn pair_forces<R: Real>(
    points: &[[f64; 3]],
    weight: &[R],
    (n, sigma): (&[R], &[R]),
    (b, cutoff): (f64, R),
    (owner, atoms): (&[usize], usize),
) -> Vec<R> {
    let count = points.len();
    let locals = locals(n, sigma, b, cutoff);
    let coordinates: Vec<[R; 3]> = points.iter().map(|p| p.map(R::constant)).collect();
    let active: Vec<usize> = (0..count).filter(|&g| locals[g].is_some()).collect();
    let source: Vec<(R, R, [R; 3])> = active
        .iter()
        .map(|&g| {
            let l = locals[g].as_ref().unwrap();
            (weight[g] * l.t, l.h, coordinates[g])
        })
        .collect();
    let kept: Vec<(R, R, [R; 3])> = source
        .iter()
        .copied()
        .filter(|s| s.0 > R::constant(SOURCE_FLOOR))
        .collect();
    let two = R::constant(2.);
    let forces: Vec<[R; 3]> = source
        .par_iter()
        .map(|&(wti, hi, pi)| {
            let mut sum = [R::ZERO; 3];
            for &(wt, hj, pj) in &kept {
                let d = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
                let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let d1 = hi * x + R::ONE;
                let d2 = hj * x + R::ONE;
                let d3 = (hi + hj) * x + two;
                let inverse = R::ONE / (d1 * d2 * d3);
                // dK/dx = -K (h_i / d1 + h_j / d2 + (h_i + h_j) / d3)
                let slope =
                    -inverse * inverse * (hi * d2 * d3 + hj * d1 * d3 + (hi + hj) * d1 * d2);
                for k in 0..3 {
                    sum[k] += wt * slope * d[k];
                }
            }
            sum.map(|v| R::constant(-3.) * wti * v)
        })
        .collect();
    let mut out = vec![R::ZERO; 3 * atoms];
    for (k, &g) in active.iter().enumerate() {
        for a in 0..3 {
            out[3 * owner[g] + a] += forces[k][a];
        }
    }
    out
}
