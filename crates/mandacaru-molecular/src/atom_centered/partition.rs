//! The partition of space among the atoms: the cell functions of Stratmann, Scuseria and Frisch
//! (Chem. Phys. Lett. 257, 213 (1996)), exactly one near a nucleus and compactly supported.
//!
//! The compact support screens the atoms exactly: a factor of the cell of atom `a` is exactly one
//! when the other atom is farther from the point than [`REACH`] times `a`, and the cell of `a` is
//! exactly zero when `a` is farther than [`REACH`] times the nearest atom. Only those atoms are
//! visited, with the bits of the products and sums over all of them.
const SMOOTH: f64 = 0.64;
/// `(1 + SMOOTH) / (1 - SMOOTH)`, with a margin for the rounding of the distances.
const REACH: f64 = (1. + SMOOTH) / (1. - SMOOTH) * (1. + 1e-9);

/// The step function of `mu` in `[-1, 1]`: one for `mu <= -a`, zero for `mu >= a`.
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
pub(super) fn step_slope(mu: f64) -> f64 {
    if mu <= -SMOOTH || mu >= SMOOTH {
        return 0.;
    }
    let x = mu / SMOOTH;
    let slope = (35. - 105. * x * x + 105. * x.powi(4) - 35. * x.powi(6)) / 16.;
    -0.5 * slope / SMOOTH
}

/// The atoms that can matter at a point of distances `r` from the centers, in index order: those
/// within `REACH^2` of the nearest, and the limit within which a cell is nonzero.
fn near(r: impl Iterator<Item = f64> + Clone) -> (Vec<(usize, f64)>, f64) {
    let nearest = r.clone().fold(f64::INFINITY, f64::min);
    let own = REACH * nearest;
    let others = REACH * own;
    (r.enumerate().filter(|&(_, r)| r <= others).collect(), own)
}

/// The derivative of the normalized weight of atom `owner` at `point` with respect to every
/// center `b` (three components each), the point being fixed in space (`moves == None`) or
/// carried by center `moves` (a grid point of that atom).
pub(super) fn weight_derivatives(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    point: [f64; 3],
    owner: usize,
    moves: Option<usize>,
) -> Vec<[f64; 3]> {
    let n = centers.len();
    // Exact core-ball shortcut: if the point lies inside `r_owner <= (1 - a) / 2 * R_min`,
    // `w_owner == 1` identically in a neighborhood and all nuclear derivatives vanish.
    if n > 1 {
        let rr = (0..3)
            .map(|k| (point[k] - centers[owner][k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let d_min = distances[owner]
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != owner)
            .map(|(_, &d)| d)
            .fold(f64::INFINITY, f64::min);
        if d_min >= (1. + REACH) * rr {
            return vec![[0.; 3]; n];
        }
    }
    let unit = |from: [f64; 3], to: [f64; 3]| -> ([f64; 3], f64) {
        let d: [f64; 3] = std::array::from_fn(|k| to[k] - from[k]);
        let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        (std::array::from_fn(|k| d[k] / r.max(1e-300)), r)
    };
    // r_a, its unit vector from center a to the point.
    let rad: Vec<([f64; 3], f64)> = centers.iter().map(|c| unit(*c, point)).collect();
    let (close, limit) = near(rad.iter().map(|r| r.1));
    let mut total = 0.;
    let mut dtotal = vec![[0.; 3]; n];
    let mut own = (0., vec![[0.; 3]; n]);
    // The derivative of one cell, nonzero only at the centers listed in `touched`.
    let mut slope = vec![[0.; 3]; n];
    let mut marked = vec![false; n];
    let mut touched: Vec<usize> = vec![];
    let mut factors: Vec<(usize, f64, f64)> = vec![];
    for &(a, ra) in &close {
        // A cell beyond the limit is exactly zero, and so is its derivative.
        if ra > limit {
            continue;
        }
        factors.clear();
        for &(c, rc) in &close {
            if c == a || rc > REACH * ra {
                continue;
            }
            let d = distances[a][c];
            if d <= 1e-300 {
                continue;
            }
            let u = (ra - rc) / d;
            factors.push((c, u, step(u)));
        }
        let value: f64 = factors.iter().map(|&(_, _, s)| s).product();
        for (index, &(c, u, _)) in factors.iter().enumerate() {
            let slope_u = step_slope(u);
            if slope_u == 0. {
                continue;
            }
            let others: f64 = factors
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != index)
                .map(|(_, &(_, _, s))| s)
                .product();
            let ds = slope_u * others;
            if ds == 0. {
                continue;
            }
            let (e, _) = unit(centers[c], centers[a]);
            for b in [Some(a), Some(c), moves.filter(|&m| m != a && m != c)]
                .into_iter()
                .flatten()
            {
                if !marked[b] {
                    marked[b] = true;
                    touched.push(b);
                }
                for k in 0..3 {
                    let mut dra = 0.;
                    let mut drc = 0.;
                    if moves == Some(b) {
                        dra += rad[a].0[k];
                        drc += rad[c].0[k];
                    }
                    if a == b {
                        dra -= rad[a].0[k];
                    }
                    if c == b {
                        drc -= rad[c].0[k];
                    }
                    let mut dist = 0.;
                    if a == b {
                        dist += e[k];
                    }
                    if c == b {
                        dist -= e[k];
                    }
                    let du = (dra - drc) / distances[a][c] - u * dist / distances[a][c];
                    slope[b][k] += ds * du;
                }
            }
        }
        total += value;
        if a == owner {
            own.0 = value;
        }
        for &b in &touched {
            for k in 0..3 {
                dtotal[b][k] += slope[b][k];
            }
            if a == owner {
                own.1[b] = slope[b];
            }
            slope[b] = [0.; 3];
            marked[b] = false;
        }
        touched.clear();
    }
    if total == 0. {
        return vec![[0.; 3]; n];
    }
    (0..n)
        .map(|b| {
            std::array::from_fn(|k| own.1[b][k] / total - own.0 * dtotal[b][k] / (total * total))
        })
        .collect()
}

/// Reusable per-thread scratch for [`weight_derivatives_into`], eliminating per-point heap
/// allocations and redundant `O(N_a)` nearest-neighbor scans in molecular force sweeps.
pub struct WeightScratch {
    d_min: Vec<f64>,
    rad: Vec<([f64; 3], f64)>,
    close: Vec<(usize, f64)>,
    dtotal: Vec<[f64; 3]>,
    own_grad: Vec<[f64; 3]>,
    slope: Vec<[f64; 3]>,
    marked: Vec<bool>,
    touched: Vec<usize>,
    factors: Vec<(usize, f64, f64)>,
    out: Vec<[f64; 3]>,
}

impl WeightScratch {
    pub fn new(distances: &[Vec<f64>]) -> Self {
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
        Self {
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

/// Zero-allocation version of [`weight_derivatives`] reusing `scratch`; returns `false` when the
/// point lies inside the exact core ball (where every nuclear derivative is identically zero).
pub fn weight_derivatives_into(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    point: [f64; 3],
    owner: usize,
    moves: Option<usize>,
    scratch: &mut WeightScratch,
) -> bool {
    let n = centers.len();
    if n > 1 {
        let rr = (0..3)
            .map(|k| (point[k] - centers[owner][k]).powi(2))
            .sum::<f64>()
            .sqrt();
        if scratch.d_min[owner] >= (1. + REACH) * rr {
            return false;
        }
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
    let limit = REACH * nearest;
    let outer = REACH * limit;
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
    for idx_a in 0..scratch.close.len() {
        let (a, ra) = scratch.close[idx_a];
        if ra > limit {
            continue;
        }
        scratch.factors.clear();
        for &(c, rc) in &scratch.close {
            if c == a || rc > REACH * ra {
                continue;
            }
            let d = distances[a][c];
            if d <= 1e-300 {
                continue;
            }
            let u = (ra - rc) / d;
            scratch.factors.push((c, u, step(u)));
        }
        let value: f64 = scratch.factors.iter().map(|&(_, _, s)| s).product();
        for index in 0..scratch.factors.len() {
            let (c, u, _) = scratch.factors[index];
            let slope_u = step_slope(u);
            if slope_u == 0. {
                continue;
            }
            let others: f64 = scratch
                .factors
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != index)
                .map(|(_, &(_, _, s))| s)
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

/// The normalized weight of each atom at `point`, written to `out` (one entry per center).
pub fn weights(centers: &[[f64; 3]], distances: &[Vec<f64>], point: [f64; 3], out: &mut [f64]) {
    let r: Vec<f64> = centers
        .iter()
        .map(|c| {
            (0..3)
                .map(|k| (point[k] - c[k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let (close, limit) = near(r.iter().copied());
    out.fill(0.);
    let mut total = 0.;
    for &(a, ra) in &close {
        if ra > limit {
            continue;
        }
        let mut cell = 1.;
        for &(b, rb) in &close {
            if a != b && rb <= REACH * ra {
                let d = distances[a][b];
                if d <= 1e-300 {
                    continue;
                }
                cell *= step((ra - rb) / d);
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
/// shortcuts (`r <= 0.18 R_min => w_a == 1, grad w_a == 0`) and `O(log N)` triangle-inequality
/// screening in [`owner_weight_screened`].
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

/// Exact normalized Stratmann weight of `owner` at `point` (at distance `rr` from `centers[owner]`),
/// using `sorted_own` for core-ball short-circuiting and `O(log N)` triangle-inequality pruning.
pub(super) fn owner_weight_screened(
    centers: &[[f64; 3]],
    distances: &[Vec<f64>],
    sorted_own: &[(f64, usize)],
    point: [f64; 3],
    owner: usize,
    rr: f64,
) -> f64 {
    let d_nearest = sorted_own
        .iter()
        .find(|&&(_, j)| j != owner)
        .map_or(f64::INFINITY, |&(d, _)| d);
    if d_nearest >= (1. + REACH) * rr {
        return 1.0;
    }
    let own_end = sorted_own.partition_point(|&(d, _)| d <= (1. + REACH) * rr);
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
    // Cell function of `owner`.
    let mut own = 1.0;
    for (idx, &(_, c)) in own_cands.iter().enumerate() {
        if c == owner || r_own[idx] > REACH * rr {
            continue;
        }
        let d = distances[owner][c];
        if d <= 1e-300 {
            continue;
        }
        own *= step((rr - r_own[idx]) / d);
        if own == 0.0 {
            return 0.0;
        }
    }
    let limit = REACH * rmin;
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
    let comp_end = sorted_own.partition_point(|&(d, _)| d <= rr + REACH * rfar);
    let mut r_extra = Vec::with_capacity(comp_end.saturating_sub(own_end));
    for &(_, c) in &sorted_own[own_end..comp_end] {
        r_extra.push(dist_pt(c));
    }
    let mut total = own;
    for &(j, rj) in &active {
        if j == owner {
            continue;
        }
        let mut cell = 1.0;
        let j_limit = REACH * rj;
        for (idx, &(_, c)) in own_cands.iter().enumerate() {
            if c == j || r_own[idx] > j_limit {
                continue;
            }
            let d = distances[j][c];
            if d <= 1e-300 {
                continue;
            }
            cell *= step((rj - r_own[idx]) / d);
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
                cell *= step((rj - r_extra[idx]) / d);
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
        // Symmetry: s(-mu) = 1 - s(mu) and s'(-mu) = s'(mu).
        for &mu in &[0.05, 0.3, 0.6] {
            assert!((step(-mu) + step(mu) - 1.0).abs() < 1e-15);
            assert!((step_slope(-mu) - step_slope(mu)).abs() < 1e-15);
        }
    }

    #[test]
    fn partition_of_unity_and_core_ball_exactness() {
        let centers = [
            [0.0, 0.0, 0.0],
            [2.1, 0.3, -0.2],
            [-1.4, 2.3, 0.7],
            [0.5, -1.8, 2.4],
            [3.2, 2.1, 1.9],
        ];
        let dist = pair_distances(&centers);
        let mut w = vec![0.0; centers.len()];
        // Arbitrary points spanning core, bonding, and far-field regions.
        let pts = [
            [0.01, -0.02, 0.015],
            [1.05, 0.15, -0.1],
            [0.4, 0.8, 0.9],
            [-0.7, 1.1, 0.35],
            [10.0, -7.5, 4.2],
            [0.0, 0.0, 0.0],
        ];
        for p in pts {
            weights(&centers, &dist, p, &mut w);
            let sum: f64 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "p={p:?}: sum={sum}");
            assert!(w.iter().all(|&v| (0.0..=1.0 + 1e-15).contains(&v)));
        }
        // Inside the core ball r_0 < 0.5 * (1 - a) * R_min, w_0 == 1 and grad w_0 == 0 exactly.
        let r_min = (1..centers.len())
            .map(|j| dist[0][j])
            .fold(f64::INFINITY, f64::min);
        let r_core = 0.45 * (1.0 - SMOOTH) * r_min;
        let p_core = [r_core, 0.0, 0.0];
        weights(&centers, &dist, p_core, &mut w);
        assert_eq!(w[0], 1.0);
        for &wj in &w[1..] {
            assert_eq!(wj, 0.0);
        }
        let dw = weight_derivatives(&centers, &dist, p_core, 0, Some(0));
        for d in dw {
            assert_eq!(d, [0.0; 3]);
        }
    }

    #[test]
    fn weight_derivatives_match_finite_differences_and_sum_to_zero() {
        let centers = vec![
            [0.0, 0.0, 0.0],
            [1.9, 0.4, -0.3],
            [-0.8, 2.0, 0.5],
            [0.7, -1.2, 1.8],
        ];
        let dist = pair_distances(&centers);
        let point = [0.65, 0.45, 0.25];
        let owner = 1;
        let h = 1e-6;
        for moves in [None, Some(owner)] {
            let analytic = weight_derivatives(&centers, &dist, point, owner, moves);
            // Translational sum rule holds when the point moves rigidly with an atom (`moves.is_some()`):
            // sum_b d w_owner / d R_b == 0. For a fixed lab point (`moves == None`), sum_b = -grad_p w_owner.
            if moves.is_some() {
                let mut sum = [0.0; 3];
                for d in &analytic {
                    for k in 0..3 {
                        sum[k] += d[k];
                    }
                }
                for k in 0..3 {
                    assert!(sum[k].abs() < 1e-13, "moves={moves:?} k={k} sum={}", sum[k]);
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
                    weights(&cp, &pair_distances(&cp), pp, &mut w_plus);
                    weights(&cm, &pair_distances(&cm), pm, &mut w_minus);
                    let fd = (w_plus[owner] - w_minus[owner]) / (2.0 * h);
                    assert!(
                        (analytic[b][k] - fd).abs() < 1e-8,
                        "moves={moves:?} b={b} k={k}: analytic={} fd={fd}",
                        analytic[b][k]
                    );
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
