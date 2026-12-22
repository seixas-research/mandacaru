//! The partition of space among the atoms: the cell functions of Stratmann, Scuseria and Frisch
//! (Chem. Phys. Lett. 257, 213 (1996)), exactly one near a nucleus and compactly supported.
const SMOOTH: f64 = 0.64;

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
    // The unnormalized cell P_a and its derivative with respect to center b.
    let cell = |a: usize| -> (f64, Vec<[f64; 3]>) {
        let mut factors = vec![];
        for c in 0..n {
            if c == a {
                continue;
            }
            let u = (rad[a].1 - rad[c].1) / distances[a][c];
            factors.push((c, u));
        }
        let value: f64 = factors.iter().map(|&(_, u)| step(u)).product();
        let mut slope = vec![[0.; 3]; n];
        for (index, &(c, u)) in factors.iter().enumerate() {
            let others: f64 = factors
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != index)
                .map(|(_, &(_, v))| step(v))
                .product();
            let ds = step_slope(u) * others;
            if ds == 0. {
                continue;
            }
            let (e, _) = unit(centers[c], centers[a]);
            for b in 0..n {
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
        (value, slope)
    };
    let mut total = 0.;
    let mut dtotal = vec![[0.; 3]; n];
    let mut own = (0., vec![[0.; 3]; n]);
    for a in 0..n {
        let (v, d) = cell(a);
        total += v;
        for b in 0..n {
            for k in 0..3 {
                dtotal[b][k] += d[b][k];
            }
        }
        if a == owner {
            own = (v, d);
        }
    }
    (0..n)
        .map(|b| {
            std::array::from_fn(|k| own.1[b][k] / total - own.0 * dtotal[b][k] / (total * total))
        })
        .collect()
}

/// The normalized weight of each atom at `point`, written to `out` (one entry per center).
pub fn weights(centers: &[[f64; 3]], distances: &[Vec<f64>], point: [f64; 3], out: &mut [f64]) {
    let n = centers.len();
    let r: Vec<f64> = centers
        .iter()
        .map(|c| {
            (0..3)
                .map(|k| (point[k] - c[k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mut total = 0.;
    for a in 0..n {
        let mut cell = 1.;
        for b in 0..n {
            if a != b {
                cell *= step((r[a] - r[b]) / distances[a][b]);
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
