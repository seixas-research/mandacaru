//! Partition of unity among atoms for atom-centered numerical integration grids:
//! - [`PartitionKind::SsfRadii`] (default): Stratmann–Scuseria–Frisch (`a = 0.64`) with Becke
//!   heteronuclear Bragg–Slater radius adjustment `nu_ij = mu_ij + a_ij (1 - mu_ij^2)`.
//! - [`PartitionKind::Ssf`]: unweighted Stratmann–Scuseria–Frisch (Chem. Phys. Lett. 257, 213
//!   (1996)).
//! - [`PartitionKind::DelleyR2`]: Delley / FHI-aims `rho_free(r) / r^2` density-based partition
//!   (exact `w_I(R_I) = 1, w_J(R_I) = 0`, `O(N_nbr)` analytical derivatives).
//! - [`PartitionKind::Delley`]: classic Delley `rho_free(r)` density-based partition.
use mandacaru_basis::{bragg_slater_bohr, PartitionKind};
use mandacaru_math::Context;
use mandacaru_models::{
    atom::{self, AtomModel, AtomOptions},
    configuration::JShares,
    relativity::Treatment,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

pub(super) const SMOOTH: f64 = 0.64;
/// Default unweighted Stratmann reach `(1 + SMOOTH) / (1 - SMOOTH)` with rounding margin.
pub(super) const REACH: f64 = (1. + SMOOTH) / (1. - SMOOTH) * (1. + 1e-9);
/// Default smooth radial cutoff (Bohr) for periodic Delley / Delley-r2 partitions.
pub(super) const DELLEY_PERIODIC_CUTOFF: f64 = 7.0;

/// The SSF switching function of `mu` in `[-1, 1]`: one for `mu <= -a`, zero for `mu >= a`.
#[inline]
pub(super) fn step(mu: f64) -> f64 {
    if mu <= -SMOOTH {
        1.
    } else if mu >= SMOOTH {
        0.
    } else {
        let x = mu / SMOOTH;
        let g = (35. * x - 35. * x.powi(3) + 21. * x.powi(5) - 5. * x.powi(7)) / 16.;
        0.5 * (1. - g)
    }
}

/// `d step / d mu`.
#[inline]
pub(super) fn step_slope(mu: f64) -> f64 {
    if mu <= -SMOOTH || mu >= SMOOTH {
        return 0.;
    }
    let x = mu / SMOOTH;
    let slope = (35. - 105. * x * x + 105. * x.powi(4) - 35. * x.powi(6)) / 16.;
    -0.5 * slope / SMOOTH
}

/// Becke heteronuclear shift parameter `a_ij` for a pair of atomic numbers `(za, zc)`.
/// Antisymmetric (`a(za, zc) = -a(zc, za)`) and zero when `za == zc` or `kind == PartitionKind::Ssf`.
#[inline]
pub(super) fn becke_shift(za: u8, zc: u8, kind: PartitionKind) -> f64 {
    if kind != PartitionKind::SsfRadii || za == zc {
        return 0.0;
    }
    let ra = bragg_slater_bohr(za);
    let rc = bragg_slater_bohr(zc);
    let chi = ra / rc;
    let u = (chi - 1.0) / (chi + 1.0);
    let denom = u * u - 1.0;
    if denom.abs() <= 1e-15 {
        0.0
    } else {
        (u / denom).clamp(-0.5, 0.5)
    }
}

/// Shifted SSF step `s(mu + a_ij (1 - mu^2))` and its derivative `ds/dmu`.
#[inline]
pub(super) fn shifted_step(mu: f64, a_ij: f64) -> f64 {
    if a_ij == 0.0 {
        step(mu)
    } else {
        step(mu + a_ij * (1.0 - mu * mu))
    }
}

/// `(step(nu), d step(nu) / d mu)` where `nu = mu + a_ij (1 - mu^2)`.
#[inline]
pub(super) fn shifted_step_and_slope(mu: f64, a_ij: f64) -> (f64, f64) {
    if a_ij == 0.0 {
        (step(mu), step_slope(mu))
    } else {
        let nu = mu + a_ij * (1.0 - mu * mu);
        let s = step(nu);
        let ds = step_slope(nu) * (1.0 - 2.0 * a_ij * mu);
        (s, ds)
    }
}

/// Exact lossless Stratmann screening reach `(1 - mu_min) / (1 + mu_min)` for the species present
/// in `numbers`. Equals [`REACH`] (`4.556`) for unweighted SSF and for all homonuclear systems.
pub(super) fn effective_ssf_reach(numbers: &[u8], kind: PartitionKind) -> f64 {
    if kind != PartitionKind::SsfRadii || numbers.len() <= 1 {
        return REACH;
    }
    let mut a_max = 0.0_f64;
    for &za in numbers {
        for &zc in numbers {
            a_max = a_max.max(becke_shift(za, zc, kind).abs());
        }
    }
    if a_max <= 1e-12 {
        return REACH;
    }
    // Smallest mu in (-1, 0) where mu + a_max * (1 - mu^2) = -SMOOTH:
    // a_max * mu^2 - mu - (a_max + SMOOTH) = 0 => mu_min = (1 - sqrt(1 + 4 a_max (a_max + SMOOTH))) / (2 a_max).
    let disc = 1.0 + 4.0 * a_max * (a_max + SMOOTH);
    let mu_min = (1.0 - disc.sqrt()) / (2.0 * a_max);
    ((1.0 - mu_min) / (1.0 + mu_min)) * (1.0 + 1e-9)
}

// --- Cached Free-Atom Radial Densities for Delley / Delley-r2 ---

/// Smooth $C^2$ radial table of a free atom's spherical electron density `rho(r)` on a uniform grid,
/// with exact Kato-cusp exponential extrapolation near `r = 0` and exponential decay at large `r`.
pub(super) struct FreeAtomDensity {
    r0: f64,
    h: f64,
    /// Tabulated `ln(rho(r_i))` at `r_i = r0 + i * h` (`i = 0..n`).
    log_rho: Vec<f64>,
    /// Natural cubic spline second derivatives of `log_rho` (divided by 6 for fast evaluation).
    c2: Vec<f64>,
    /// Inner cusp `rho(r) = a0 * exp(-beta0 * r)` for `r < r0`.
    a0: f64,
    beta0: f64,
    /// Outer exponential tail `rho(r) = rho_tail * exp(-beta_tail * (r - r_tail))`.
    r_tail: f64,
    rho_tail: f64,
    beta_tail: f64,
}

impl FreeAtomDensity {
    fn build(z: u8) -> Self {
        let ctx = Context::new(Some(1), 256 * 1024 * 1024).expect("free-atom context");
        let r_max = 16.0_f64;
        // Dense enough to resolve core and valence smoothly without slowing first call.
        let points = (1200usize)
            .max((f64::from(z) * r_max / 0.12).ceil() as usize)
            .min(12000);
        let rel = if z >= 37 {
            Treatment::Scalar
        } else {
            Treatment::None
        };
        let options = AtomOptions {
            points,
            r_max,
            max_iterations: 200,
            tolerance: 1e-7,
            mixing: 0.3,
        };
        let solved = if rel == Treatment::None {
            atom::solve_converged(&ctx, z, &options, "lda", None, None)
        } else {
            let model = AtomModel {
                functional: "lda".into(),
                relativity: rel,
                j_shares: JShares::LowerFirst,
            };
            atom::solve_model_converged(&ctx, z, &options, &model, None, None)
        }
        .expect("free-atom LDA density for Delley partition");
        let r = solved.r.as_slice();
        let rho = solved.density.as_slice();
        // Truncate where density falls below 1e-22 so log(rho) stays smooth and strictly monotone in tail.
        let mut end = r.len();
        while end > 32 && rho[end - 1] < 1e-22 {
            end -= 1;
        }
        let r = &r[..end];
        let rho = &rho[..end];
        let n = r.len();
        let r0 = r[0];
        let h = r[1] - r[0];
        let log_rho: Vec<f64> = rho.iter().map(|&v| v.max(1e-300).ln()).collect();
        // Natural cubic spline tridiagonal solve on uniform spacing h:
        // m[i-1] + 4 m[i] + m[i+1] = (6/h^2) (y[i+1] - 2 y[i] + y[i-1])
        let mut m = vec![0.0_f64; n];
        if n > 2 {
            let mut rhs = vec![0.0_f64; n - 2];
            let scale = 6.0 / (h * h);
            for i in 1..n - 1 {
                rhs[i - 1] = scale * (log_rho[i + 1] - 2.0 * log_rho[i] + log_rho[i - 1]);
            }
            // Thomas algorithm for symmetric tridiagonal diag=4, off=1
            let k = n - 2;
            let mut d = vec![4.0_f64; k];
            for i in 1..k {
                let w = 1.0 / d[i - 1];
                d[i] -= w;
                rhs[i] -= w * rhs[i - 1];
            }
            m[k] = rhs[k - 1] / d[k - 1];
            for i in (0..k - 1).rev() {
                m[i + 1] = (rhs[i] - m[i + 2]) / d[i];
            }
        }
        let c2: Vec<f64> = m.into_iter().map(|v| v / 6.0).collect();
        // Match exact spline slope at r0 for C^1-continuous cusp extrapolation
        let slope0 = (log_rho[1] - log_rho[0]) / h - h * (2.0 * c2[0] + c2[1]);
        let beta0 = (-slope0).max(0.0);
        let a0 = rho[0] * (beta0 * r0).exp();
        // Match exact spline slope at r_tail for C^1-continuous tail extrapolation
        let slope_end = (log_rho[n - 1] - log_rho[n - 2]) / h + h * (c2[n - 2] + 2.0 * c2[n - 1]);
        let beta_tail = (-slope_end).max(0.5);
        Self {
            r0,
            h,
            log_rho,
            c2,
            a0,
            beta0,
            r_tail: r[n - 1],
            rho_tail: rho[n - 1],
            beta_tail,
        }
    }

    /// Evaluate `(rho(r), d ln(rho) / dr)` smoothly for `r >= 0`.
    #[inline]
    pub(super) fn eval_rho_and_log_slope(&self, r: f64) -> (f64, f64) {
        if r <= self.r0 {
            let rho = self.a0 * (-self.beta0 * r).exp();
            return (rho, -self.beta0);
        }
        if r >= self.r_tail {
            let rho = self.rho_tail * (-self.beta_tail * (r - self.r_tail)).exp();
            return (rho, -self.beta_tail);
        }
        let pos = (r - self.r0) / self.h;
        let i = (pos as usize).min(self.log_rho.len() - 2);
        let dx = r - (self.r0 + i as f64 * self.h);
        let b = self.h - dx;
        let c0 = self.c2[i];
        let c1 = self.c2[i + 1];
        let y0 = self.log_rho[i];
        let y1 = self.log_rho[i + 1];
        let inv_h = 1.0 / self.h;
        let h2 = self.h * self.h;
        let lr = (c0 * b * b * b + c1 * dx * dx * dx) * inv_h
            + (y0 * inv_h - c0 * self.h) * b
            + (y1 * inv_h - c1 * self.h) * dx;
        let dlr = (-3.0 * c0 * b * b + 3.0 * c1 * dx * dx) * inv_h
            + (y1 - y0) * inv_h
            + (c0 - c1) * self.h;
        let _ = h2;
        (lr.exp(), dlr)
    }

    /// Evaluate Delley atomic weight function `(g(r), dg/dr)` where:
    /// `g(r) = rho(r) * fade(r) / r^power` (`power = 2` for `DelleyR2`, `0` for `Delley`).
    /// When `r_cut` is `Some(rc)`, multiplies by a $C^2$ quintic fade on `[0.6 * rc, rc]`.
    #[inline]
    pub(super) fn weight_and_slope(&self, r: f64, power: i32, r_cut: Option<f64>) -> (f64, f64) {
        if let Some(rc) = r_cut {
            if r >= rc {
                return (0.0, 0.0);
            }
        }
        let rs = r.max(1e-12);
        let (rho, dlr) = self.eval_rho_and_log_slope(rs);
        let (fade, dfade_over_fade) = match r_cut {
            Some(rc) => {
                let r_start = 0.6 * rc;
                if rs <= r_start {
                    (1.0, 0.0)
                } else {
                    let w = rc - r_start;
                    let y = (rc - rs) / w;
                    let f = y * y * y * (10.0 - 15.0 * y + 6.0 * y * y);
                    let df = (-30.0 / w) * y * y * (1.0 - y) * (1.0 - y);
                    if f <= 1e-300 {
                        return (0.0, 0.0);
                    }
                    (f, df / f)
                }
            }
            None => (1.0, 0.0),
        };
        let inv_rp = match power {
            0 => 1.0,
            2 => 1.0 / (rs * rs),
            p => rs.powi(-p),
        };
        let g = rho * fade * inv_rp;
        let dg = g * (dlr + dfade_over_fade - f64::from(power) / rs);
        (g, dg)
    }
}

static FREE_DENSITY_CACHE: OnceLock<Mutex<HashMap<u8, Arc<FreeAtomDensity>>>> = OnceLock::new();

pub(super) fn free_atom_density(z: u8) -> Arc<FreeAtomDensity> {
    let cache = FREE_DENSITY_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(entry) = cache.lock().unwrap().get(&z) {
        return entry.clone();
    }
    let built = Arc::new(FreeAtomDensity::build(z));
    cache.lock().unwrap().insert(z, built.clone());
    built
}

/// The atoms that can matter at a point of distances `r` from the centers, in index order: those
/// within `reach^2` of the nearest, and the limit within which a cell is nonzero.
fn near(r: impl Iterator<Item = f64> + Clone, reach: f64) -> (Vec<(usize, f64)>, f64) {
    let nearest = r.clone().fold(f64::INFINITY, f64::min);
    let own = reach * nearest;
    let others = reach * own;
    (r.enumerate().filter(|&(_, r)| r <= others).collect(), own)
}

/// The derivative of the normalized weight of atom `owner` at `point` with respect to every
/// center `b` (three components each), the point being fixed in space (`moves == None`) or
/// carried by center `moves` (a grid point of that atom).
#[cfg(test)]
pub(super) fn weight_derivatives(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    point: [f64; 3],
    owner: usize,
    moves: Option<usize>,
) -> Vec<[f64; 3]> {
    let zeros = vec![1u8; centers.len()];
    weight_derivatives_with_kind(
        centers,
        distances,
        &zeros,
        point,
        owner,
        moves,
        PartitionKind::Ssf,
    )
}

/// [`weight_derivatives`] for an arbitrary [`PartitionKind`].
pub(super) fn weight_derivatives_with_kind(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    numbers: &[u8],
    point: [f64; 3],
    owner: usize,
    moves: Option<usize>,
    kind: PartitionKind,
) -> Vec<[f64; 3]> {
    let mut scratch = WeightScratch::with_kind(distances, numbers, kind);
    if weight_derivatives_into(centers, distances, point, owner, moves, &mut scratch) {
        scratch.values().to_vec()
    } else {
        vec![[0.; 3]; centers.len()]
    }
}

/// Reusable per-thread scratch for [`weight_derivatives_into`], eliminating per-point heap
/// allocations and redundant `O(N_a)` nearest-neighbor scans in molecular force sweeps.
pub struct WeightScratch {
    kind: PartitionKind,
    reach: f64,
    numbers: Vec<u8>,
    densities: Vec<Arc<FreeAtomDensity>>,
    d_min: Vec<f64>,
    rad: Vec<([f64; 3], f64)>,
    close: Vec<(usize, f64)>,
    dtotal: Vec<[f64; 3]>,
    own_grad: Vec<[f64; 3]>,
    slope: Vec<[f64; 3]>,
    marked: Vec<bool>,
    touched: Vec<usize>,
    factors: Vec<(usize, f64, f64, f64)>,
    out: Vec<[f64; 3]>,
}

impl WeightScratch {
    pub fn new(distances: &[Vec<f64>]) -> Self {
        let dummy = vec![1u8; distances.len()];
        Self::with_kind(distances, &dummy, PartitionKind::Ssf)
    }

    pub fn with_kind(distances: &[Vec<f64>], numbers: &[u8], kind: PartitionKind) -> Self {
        let n = distances.len();
        let d_min: Vec<f64> = (0..n)
            .map(|i| {
                distances[i]
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, &d)| d)
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let reach = effective_ssf_reach(numbers, kind);
        let densities = match kind {
            PartitionKind::Delley | PartitionKind::DelleyR2 => {
                numbers.iter().map(|&z| free_atom_density(z)).collect()
            }
            PartitionKind::Ssf | PartitionKind::SsfRadii => Vec::new(),
        };
        Self {
            kind,
            reach,
            numbers: numbers.to_vec(),
            densities,
            d_min,
            rad: Vec::with_capacity(n),
            close: Vec::with_capacity(n),
            dtotal: vec![[0.; 3]; n],
            own_grad: vec![[0.; 3]; n],
            slope: vec![[0.; 3]; n],
            marked: vec![false; n],
            touched: Vec::with_capacity(n),
            factors: Vec::with_capacity(n),
            out: vec![[0.; 3]; n],
        }
    }

    #[inline]
    pub fn values(&self) -> &[[f64; 3]] {
        &self.out
    }
}

/// Zero-allocation version of [`weight_derivatives`] reusing `scratch`; returns `false` when every
/// nuclear derivative is identically zero (e.g. inside the exact SSF core ball).
pub fn weight_derivatives_into(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    point: [f64; 3],
    owner: usize,
    moves: Option<usize>,
    scratch: &mut WeightScratch,
) -> bool {
    let n = centers.len();
    if n <= 1 {
        return false;
    }
    match scratch.kind {
        PartitionKind::Delley | PartitionKind::DelleyR2 => {
            let power = if scratch.kind == PartitionKind::DelleyR2 {
                2
            } else {
                0
            };
            scratch.rad.clear();
            let mut total = 0.0_f64;
            let mut own0 = 0.0_f64;
            scratch.dtotal.fill([0.0; 3]);
            scratch.own_grad.fill([0.0; 3]);
            let mut sum_dp_move = [0.0_f64; 3];
            let mut own_dp_move = [0.0_f64; 3];
            for (b, c) in centers.iter().enumerate() {
                let d: [f64; 3] = std::array::from_fn(|k| point[k] - c[k]);
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if power > 0 && r < 1e-8 {
                    // Exact nucleus hit for rho/r^2: w_b = 1, w_other = 0, grad w = 0.
                    return false;
                }
                let inv_r = 1.0 / r.max(1e-300);
                let u = [d[0] * inv_r, d[1] * inv_r, d[2] * inv_r];
                let (g, dg) = scratch.densities[b].weight_and_slope(r, power, None);
                total += g;
                // d(p_b) / d(R_b) = -dg * u (at fixed point); d(p_b) / d(point) = +dg * u.
                let dp_rb = [-dg * u[0], -dg * u[1], -dg * u[2]];
                if b == owner {
                    own0 = g;
                    scratch.own_grad[b] = dp_rb;
                    own_dp_move = [dg * u[0], dg * u[1], dg * u[2]];
                }
                scratch.dtotal[b] = dp_rb;
                for k in 0..3 {
                    sum_dp_move[k] += dg * u[k];
                }
            }
            if let Some(m) = moves {
                for k in 0..3 {
                    scratch.dtotal[m][k] += sum_dp_move[k];
                    scratch.own_grad[m][k] += own_dp_move[k];
                }
            }
            if total <= 0.0 {
                return false;
            }
            let inv_t = 1.0 / total;
            let inv_t2 = own0 / (total * total);
            for b in 0..n {
                scratch.out[b] = std::array::from_fn(|k| {
                    scratch.own_grad[b][k] * inv_t - scratch.dtotal[b][k] * inv_t2
                });
            }
            return true;
        }
        PartitionKind::Ssf | PartitionKind::SsfRadii => {}
    }

    let reach = scratch.reach;
    let rr = (0..3)
        .map(|k| (point[k] - centers[owner][k]).powi(2))
        .sum::<f64>()
        .sqrt();
    if scratch.d_min[owner] >= (1. + reach) * rr {
        return false;
    }
    let unit = |from: [f64; 3], to: [f64; 3]| -> ([f64; 3], f64) {
        let d: [f64; 3] = std::array::from_fn(|k| to[k] - from[k]);
        let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        (std::array::from_fn(|k| d[k] / r.max(1e-300)), r)
    };
    scratch.rad.clear();
    let mut nearest = f64::INFINITY;
    for c in centers {
        let ur = unit(*c, point);
        if ur.1 < nearest {
            nearest = ur.1;
        }
        scratch.rad.push(ur);
    }
    let limit = reach * nearest;
    let outer = reach * limit;
    scratch.close.clear();
    for (i, &(_, r)) in scratch.rad.iter().enumerate() {
        if r <= outer {
            scratch.close.push((i, r));
        }
    }
    scratch.dtotal.fill([0.; 3]);
    scratch.own_grad.fill([0.; 3]);
    let mut total = 0.;
    let mut own0 = 0.;
    let kind = scratch.kind;
    for idx_a in 0..scratch.close.len() {
        let (a, ra) = scratch.close[idx_a];
        if ra > limit {
            continue;
        }
        let za = scratch.numbers[a];
        scratch.factors.clear();
        for &(c, rc) in &scratch.close {
            if c == a || rc > reach * ra {
                continue;
            }
            let d = distances[a][c];
            if d <= 1e-300 {
                continue;
            }
            let u = (ra - rc) / d;
            let a_ac = becke_shift(za, scratch.numbers[c], kind);
            let (s, ds) = shifted_step_and_slope(u, a_ac);
            scratch.factors.push((c, u, s, ds));
        }
        let value: f64 = scratch.factors.iter().map(|&(_, _, s, _)| s).product();
        for index in 0..scratch.factors.len() {
            let (c, u, _, slope_u) = scratch.factors[index];
            if slope_u == 0. {
                continue;
            }
            let others: f64 = scratch
                .factors
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != index)
                .map(|(_, &(_, _, s, _))| s)
                .product();
            let ds = slope_u * others;
            if ds == 0. {
                continue;
            }
            let (e, _) = unit(centers[c], centers[a]);
            let d_ac = distances[a][c];
            for b in [Some(a), Some(c), moves.filter(|&m| m != a && m != c)]
                .into_iter()
                .flatten()
            {
                if !scratch.marked[b] {
                    scratch.marked[b] = true;
                    scratch.touched.push(b);
                }
                for k in 0..3 {
                    let mut dra = 0.;
                    let mut drc = 0.;
                    if moves == Some(b) {
                        dra += scratch.rad[a].0[k];
                        drc += scratch.rad[c].0[k];
                    }
                    if a == b {
                        dra -= scratch.rad[a].0[k];
                    }
                    if c == b {
                        drc -= scratch.rad[c].0[k];
                    }
                    let mut dist = 0.;
                    if a == b {
                        dist += e[k];
                    }
                    if c == b {
                        dist -= e[k];
                    }
                    let du = (dra - drc) / d_ac - u * dist / d_ac;
                    scratch.slope[b][k] += ds * du;
                }
            }
        }
        total += value;
        if a == owner {
            own0 = value;
        }
        for &b in &scratch.touched {
            for k in 0..3 {
                scratch.dtotal[b][k] += scratch.slope[b][k];
            }
            if a == owner {
                scratch.own_grad[b] = scratch.slope[b];
            }
            scratch.slope[b] = [0.; 3];
            scratch.marked[b] = false;
        }
        scratch.touched.clear();
    }
    if total == 0. {
        return false;
    }
    let inv_t = 1. / total;
    let inv_t2 = own0 / (total * total);
    for b in 0..n {
        scratch.out[b] =
            std::array::from_fn(|k| scratch.own_grad[b][k] * inv_t - scratch.dtotal[b][k] * inv_t2);
    }
    true
}

/// The normalized unweighted SSF weight of each atom at `point`, written to `out`.
pub fn weights(centers: &[[f64; 3]], distances: &[Vec<f64>], point: [f64; 3], out: &mut [f64]) {
    let dummy = vec![1u8; centers.len()];
    weights_with_kind(centers, distances, &dummy, point, PartitionKind::Ssf, out);
}

/// The normalized weight of each atom at `point` for any [`PartitionKind`], written to `out`.
pub fn weights_with_kind(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    numbers: &[u8],
    point: [f64; 3],
    kind: PartitionKind,
    out: &mut [f64],
) {
    let r: Vec<f64> = centers
        .iter()
        .map(|c| {
            (0..3)
                .map(|k| (point[k] - c[k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    match kind {
        PartitionKind::Delley | PartitionKind::DelleyR2 => {
            let power = if kind == PartitionKind::DelleyR2 {
                2
            } else {
                0
            };
            out.fill(0.0);
            if power > 0 {
                if let Some((hit, _)) = r.iter().enumerate().find(|&(_, &ri)| ri < 1e-10) {
                    out[hit] = 1.0;
                    return;
                }
            }
            let mut total = 0.0;
            for (a, (&ra, &za)) in r.iter().zip(numbers).enumerate() {
                let (g, _) = free_atom_density(za).weight_and_slope(ra, power, None);
                out[a] = g;
                total += g;
            }
            if total > 0.0 {
                for v in out.iter_mut() {
                    *v /= total;
                }
            }
            return;
        }
        PartitionKind::Ssf | PartitionKind::SsfRadii => {}
    }

    let reach = effective_ssf_reach(numbers, kind);
    let (close, limit) = near(r.iter().copied(), reach);
    out.fill(0.);
    let mut total = 0.;
    for &(a, ra) in &close {
        if ra > limit {
            continue;
        }
        let za = numbers[a];
        let mut cell = 1.;
        for &(b, rb) in &close {
            if a != b && rb <= reach * ra {
                let d = distances[a][b];
                if d <= 1e-300 {
                    continue;
                }
                let a_ab = becke_shift(za, numbers[b], kind);
                cell *= shifted_step((ra - rb) / d, a_ab);
                if cell == 0. {
                    break;
                }
            }
        }
        out[a] = cell;
        total += cell;
    }
    if total > 0. {
        for value in out.iter_mut() {
            *value /= total;
        }
    }
}

/// Pre-sorts all atom indices by distance from each center `a`, enabling exact core-ball
/// shortcuts and `O(log N)` triangle-inequality screening in [`owner_weight_screened`].
pub(super) fn sorted_centers(distances: &[Vec<f64>]) -> Vec<Vec<(f64, usize)>> {
    (0..distances.len())
        .map(|a| {
            let mut list: Vec<(f64, usize)> = distances[a]
                .iter()
                .enumerate()
                .map(|(j, &d)| (d, j))
                .collect();
            list.sort_by(|x, y| x.0.total_cmp(&y.0));
            list
        })
        .collect()
}

/// Exact normalized partition weight of `owner` at `point` (distance `rr` from `centers[owner]`)
/// for any [`PartitionKind`], using `sorted_own` for exact core-ball and triangle-inequality
/// screening.
#[allow(clippy::too_many_arguments)]
pub(super) fn owner_weight_screened(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    numbers: &[u8],
    densities: &[Arc<FreeAtomDensity>],
    sorted_own: &[(f64, usize)],
    point: [f64; 3],
    owner: usize,
    rr: f64,
    kind: PartitionKind,
    reach: f64,
) -> f64 {
    match kind {
        PartitionKind::Delley | PartitionKind::DelleyR2 => {
            let power = if kind == PartitionKind::DelleyR2 {
                2
            } else {
                0
            };
            if power > 0 && rr < 1e-10 {
                return 1.0;
            }
            let (own, _) = densities[owner].weight_and_slope(rr, power, None);
            if own <= 0.0 {
                return 0.0;
            }
            let mut total = own;
            for (j, c) in centers.iter().enumerate() {
                if j == owner {
                    continue;
                }
                let rj = ((point[0] - c[0]).powi(2)
                    + (point[1] - c[1]).powi(2)
                    + (point[2] - c[2]).powi(2))
                .sqrt();
                if power > 0 && rj < 1e-10 {
                    return 0.0;
                }
                let (gj, _) = densities[j].weight_and_slope(rj, power, None);
                total += gj;
            }
            return if total > 0.0 { own / total } else { 0.0 };
        }
        PartitionKind::Ssf | PartitionKind::SsfRadii => {}
    }

    let d_nearest = sorted_own
        .iter()
        .find(|&&(_, j)| j != owner)
        .map_or(f64::INFINITY, |&(d, _)| d);
    if d_nearest >= (1. + reach) * rr {
        return 1.0;
    }
    let own_end = sorted_own.partition_point(|&(d, _)| d <= (1. + reach) * rr);
    let own_cands = &sorted_own[..own_end];
    let dist_pt = |j: usize| -> f64 {
        if j == owner {
            rr
        } else {
            let c = centers[j];
            ((point[0] - c[0]).powi(2) + (point[1] - c[1]).powi(2) + (point[2] - c[2]).powi(2))
                .sqrt()
        }
    };
    let mut r_own = Vec::with_capacity(own_cands.len());
    let mut rmin = f64::INFINITY;
    for &(_, j) in own_cands {
        let d = dist_pt(j);
        r_own.push(d);
        rmin = rmin.min(d);
    }
    let z_own = numbers[owner];
    let mut own = 1.0;
    for (idx, &(_, c)) in own_cands.iter().enumerate() {
        if c == owner || r_own[idx] > reach * rr {
            continue;
        }
        let d = distances[owner][c];
        if d <= 1e-300 {
            continue;
        }
        let a_oc = becke_shift(z_own, numbers[c], kind);
        own *= shifted_step((rr - r_own[idx]) / d, a_oc);
        if own == 0.0 {
            return 0.0;
        }
    }
    let limit = reach * rmin;
    let mut active = Vec::new();
    let mut rfar = rr;
    for (idx, &(_, j)) in own_cands.iter().enumerate() {
        if r_own[idx] <= limit {
            active.push((j, r_own[idx]));
            rfar = rfar.max(r_own[idx]);
        }
    }
    if active.len() == 1 && active[0].0 == owner {
        return 1.0;
    }
    let comp_end = sorted_own.partition_point(|&(d, _)| d <= rr + reach * rfar);
    let mut r_extra = Vec::with_capacity(comp_end.saturating_sub(own_end));
    for &(_, c) in &sorted_own[own_end..comp_end] {
        r_extra.push(dist_pt(c));
    }
    let mut total = own;
    for &(j, rj) in &active {
        if j == owner {
            continue;
        }
        let zj = numbers[j];
        let mut cell = 1.0;
        let j_limit = reach * rj;
        for (idx, &(_, c)) in own_cands.iter().enumerate() {
            if c == j || r_own[idx] > j_limit {
                continue;
            }
            let d = distances[j][c];
            if d <= 1e-300 {
                continue;
            }
            let a_jc = becke_shift(zj, numbers[c], kind);
            cell *= shifted_step((rj - r_own[idx]) / d, a_jc);
            if cell == 0.0 {
                break;
            }
        }
        if cell != 0.0 {
            for (idx, &(_, c)) in sorted_own[own_end..comp_end].iter().enumerate() {
                if r_extra[idx] > j_limit {
                    continue;
                }
                let d = distances[j][c];
                if d <= 1e-300 {
                    continue;
                }
                let a_jc = becke_shift(zj, numbers[c], kind);
                cell *= shifted_step((rj - r_extra[idx]) / d, a_jc);
                if cell == 0.0 {
                    break;
                }
            }
        }
        total += cell;
    }
    if total > 0.0 {
        own / total
    } else {
        0.0
    }
}

/// The distances between the centers.
pub fn pair_distances(centers: &[[f64; 3]]) -> Vec<Vec<f64>> {
    centers
        .iter()
        .map(|a| {
            centers
                .iter()
                .map(|b| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt())
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_is_c3_smooth_and_slope_matches_fd() {
        assert_eq!(step(-SMOOTH), 1.0);
        assert_eq!(step(SMOOTH), 0.0);
        assert_eq!(step(0.0), 0.5);
        assert_eq!(step_slope(-SMOOTH), 0.0);
        assert_eq!(step_slope(SMOOTH), 0.0);
        let h = 1e-6;
        for &mu in &[-0.63, -0.4, -0.1, 0.0, 0.25, 0.55, 0.639] {
            let fd = (step(mu + h) - step(mu - h)) / (2.0 * h);
            assert!(
                (step_slope(mu) - fd).abs() < 1e-9,
                "mu={mu}: analytic={} fd={fd}",
                step_slope(mu)
            );
        }
        for &mu in &[0.05, 0.3, 0.6] {
            assert!((step(-mu) + step(mu) - 1.0).abs() < 1e-15);
            assert!((step_slope(-mu) - step_slope(mu)).abs() < 1e-15);
        }
    }

    #[test]
    fn all_partition_kinds_obey_pou_and_match_fd_derivatives() {
        let centers = vec![
            [0.0, 0.0, 0.0],
            [1.9, 0.4, -0.3],
            [-0.8, 2.0, 0.5],
            [0.7, -1.2, 1.8],
        ];
        // Heteronuclear species (O, H, C, H) to exercise Becke radii & distinct Delley densities.
        let numbers = [8u8, 1, 6, 1];
        let dist = pair_distances(&centers);
        let point = [0.65, 0.45, 0.25];
        let owner = 1;
        let h = 1e-6;

        for kind in [
            PartitionKind::Ssf,
            PartitionKind::SsfRadii,
            PartitionKind::DelleyR2,
            PartitionKind::Delley,
        ] {
            let mut w = vec![0.0; centers.len()];
            weights_with_kind(&centers, &dist, &numbers, point, kind, &mut w);
            let sum: f64 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "{kind:?}: PoU sum={sum}");
            assert!(w.iter().all(|&v| (0.0..=1.0 + 1e-15).contains(&v)));

            for moves in [None, Some(owner)] {
                let analytic = weight_derivatives_with_kind(
                    &centers, &dist, &numbers, point, owner, moves, kind,
                );
                if moves.is_some() {
                    let mut s = [0.0; 3];
                    for d in &analytic {
                        for k in 0..3 {
                            s[k] += d[k];
                        }
                    }
                    for k in 0..3 {
                        assert!(
                            s[k].abs() < 1e-12,
                            "{kind:?} moves={moves:?} k={k} sum={}",
                            s[k]
                        );
                    }
                }
                let mut w_plus = vec![0.0; centers.len()];
                let mut w_minus = vec![0.0; centers.len()];
                for b in 0..centers.len() {
                    for k in 0..3 {
                        let mut cp = centers.clone();
                        let mut cm = centers.clone();
                        cp[b][k] += h;
                        cm[b][k] -= h;
                        let mut pp = point;
                        let mut pm = point;
                        if moves == Some(b) {
                            pp[k] += h;
                            pm[k] -= h;
                        }
                        weights_with_kind(
                            &cp,
                            &pair_distances(&cp),
                            &numbers,
                            pp,
                            kind,
                            &mut w_plus,
                        );
                        weights_with_kind(
                            &cm,
                            &pair_distances(&cm),
                            &numbers,
                            pm,
                            kind,
                            &mut w_minus,
                        );
                        let fd = (w_plus[owner] - w_minus[owner]) / (2.0 * h);
                        assert!(
                            (analytic[b][k] - fd).abs() < 1e-7,
                            "{kind:?} moves={moves:?} b={b} k={k}: analytic={} fd={fd}",
                            analytic[b][k]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn coincident_centers_remain_finite() {
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let dist = pair_distances(&centers);
        let mut w = vec![0.0; 3];
        weights(&centers, &dist, [0.5, 0.3, 0.1], &mut w);
        assert!(w.iter().all(|v| v.is_finite()));
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        let dw = weight_derivatives(&centers, &dist, [0.5, 0.3, 0.1], 0, Some(0));
        assert!(dw.iter().flatten().all(|v| v.is_finite()));
    }
}
