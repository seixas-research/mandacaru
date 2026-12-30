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
            let u = (ra - rc) / distances[a][c];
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
    (0..n)
        .map(|b| {
            std::array::from_fn(|k| own.1[b][k] / total - own.0 * dtotal[b][k] / (total * total))
        })
        .collect()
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
                cell *= step((ra - rb) / distances[a][b]);
                if cell == 0. {
                    break;
                }
            }
        }
        out[a] = cell;
        total += cell;
    }
    for value in out.iter_mut() {
        *value /= total;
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
