//! The space group of a crystal on the atom-centered grid. An operation `{S|t}` maps every atom
//! onto an atom of its label (the image lands next to the partner, a lattice vector `L` away).
//! The group the integration grid is made invariant under is the set of lattice operations that
//! keep the k list, the atom labels and the angular rule: the density, the Hartree potential and
//! the forces then need only the points of one orbit (see `grid` and `ewald`). `wigner` is the
//! real-harmonic rotation used to unfold quantities that live on the atoms' radial tables.
use super::lattice::{Cell, KPoint};
use crate::atom_centered::angular::harmonics;

/// One operation: the Cartesian rotation (`x' = S x`), the translation `t`, the partner of each
/// atom and the lattice vector (Cartesian) from the partner to the image `S x + t`.
#[derive(Clone, Debug)]
pub struct Operation {
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
    pub partner: Vec<usize>,
    pub offset: Vec<[f64; 3]>,
}

impl Operation {
    /// Whether two entries are the same operation (the rotation and the translation).
    pub(super) fn same_as(&self, other: &Self) -> bool {
        (0..3).all(|i| {
            (self.translation[i] - other.translation[i]).abs() < 1e-6
                && (0..3).all(|j| (self.rotation[i][j] - other.rotation[i][j]).abs() < 1e-6)
        })
    }
}

/// The operations of a crystal that the grid, the k list and the atom labels share, with the
/// positions made exactly symmetric.
#[derive(Clone, Debug)]
pub struct SpaceGroup {
    /// The identity first.
    pub ops: Vec<Operation>,
    /// The positions with every atom of an orbit the exact image of its representative.
    pub positions: Vec<[f64; 3]>,
    /// The lowest atom of the orbit of each atom.
    pub rep: Vec<usize>,
    /// For each atom, the index of an operation taking its representative to it.
    pub source: Vec<usize>,
    /// The lattice operations lost to the tolerance, the k list or the angular rule.
    pub dropped: usize,
}

fn rotate(s: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| s[i][j] * v[j]).sum())
}

/// The nearest orthogonal matrix (the polar factor), so rotated directions agree to round-off.
fn orthogonalize(s: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let m = nalgebra::Matrix3::from_fn(|i, j| s[i][j]);
    let svd = m.svd(true, true);
    let (Some(u), Some(vt)) = (svd.u, svd.v_t) else {
        return s;
    };
    let q = u * vt;
    std::array::from_fn(|i| std::array::from_fn(|j| q[(i, j)]))
}

impl SpaceGroup {
    /// The identity alone.
    pub fn trivial(positions: &[[f64; 3]]) -> Self {
        let n = positions.len();
        Self {
            ops: vec![Operation {
                rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                translation: [0.; 3],
                partner: (0..n).collect(),
                offset: vec![[0.; 3]; n],
            }],
            positions: positions.to_vec(),
            rep: (0..n).collect(),
            source: vec![0; n],
            dropped: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// The group of the crystal: the lattice operations that map atoms onto atoms of the same
    /// label within `tolerance` (Bohr), keep the k list invariant (an operation maps `k` to a
    /// point of the list or to minus one, with its weight) and pass `keep` (the angular rule).
    pub fn detect(
        cell: &Cell,
        positions: &[[f64; 3]],
        same: &dyn Fn(usize, usize) -> bool,
        kpoints: &[KPoint],
        tolerance: f64,
        keep: &dyn Fn(&Operation) -> bool,
    ) -> Self {
        let all = lattice_operations(cell, positions, same, tolerance);
        let total = all.len();
        let mut ops: Vec<Operation> = all
            .into_iter()
            .filter(|o| keep(o) && k_invariant(cell, o, kpoints))
            .collect();
        let n = positions.len();
        let mut pos = positions.to_vec();
        let rep_of = |ops: &[Operation]| -> Vec<usize> {
            (0..n)
                .map(|i| ops.iter().map(|o| o.partner[i]).min().unwrap_or(i))
                .collect()
        };
        // The positions are made exactly invariant: each atom is the average of the preimages the
        // operations give it (the translations are refit to the averaged positions each round, so
        // the deviation, at most the tolerance, contracts to round-off).
        let refit = |ops: &mut Vec<Operation>, pos: &[[f64; 3]]| {
            for o in ops.iter_mut() {
                let moved = rotate(&o.rotation, pos[0]);
                o.translation =
                    std::array::from_fn(|k| pos[o.partner[0]][k] + o.offset[0][k] - moved[k]);
            }
        };
        for _ in 0..8 {
            refit(&mut ops, &pos);
            let inverse = 1. / ops.len() as f64;
            let next: Vec<[f64; 3]> = (0..n)
                .map(|c| {
                    let mut sum = [0.; 3];
                    for o in &ops {
                        let q = pos[o.partner[c]];
                        // pos[c] = S^T (pos[partner] - t + offset)
                        let d: [f64; 3] =
                            std::array::from_fn(|k| q[k] - o.translation[k] + o.offset[c][k]);
                        for (i, s) in sum.iter_mut().enumerate() {
                            *s += (0..3).map(|j| o.rotation[j][i] * d[j]).sum::<f64>();
                        }
                    }
                    sum.map(|v| v * inverse)
                })
                .collect();
            pos = next;
        }
        refit(&mut ops, &pos);
        ops.retain(|o| {
            (0..n).all(|a| {
                let moved = rotate(&o.rotation, pos[a]);
                (0..3).all(|k| {
                    (moved[k] + o.translation[k] - o.offset[a][k] - pos[o.partner[a]][k]).abs()
                        < 1e-10
                })
            })
        });
        if ops.is_empty() {
            return Self::trivial(positions);
        }
        let rep = rep_of(&ops);
        let source: Vec<usize> = (0..n)
            .map(|c| ops.iter().position(|o| o.partner[rep[c]] == c).unwrap_or(0))
            .collect();
        let dropped = total - ops.len();
        Self {
            ops,
            positions: pos,
            rep,
            source,
            dropped,
        }
    }
}

/// Whether the operation maps the k list onto itself (each point to a point or minus a point,
/// weights kept).
fn k_invariant(cell: &Cell, op: &Operation, kpoints: &[KPoint]) -> bool {
    let tau = 2. * std::f64::consts::PI;
    let cart = |f: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|k| (0..3).map(|i| f[i] * cell.b[i][k]).sum())
    };
    let fraction = |c: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|k| c[k] * cell.a[i][k]).sum::<f64>() / tau)
    };
    let same = |p: [f64; 3], q: [f64; 3]| {
        (0..3).all(|i| ((p[i] - q[i]) - (p[i] - q[i]).round()).abs() < 1e-8)
    };
    let mut used = vec![false; kpoints.len()];
    for k in kpoints {
        let f = fraction(rotate(&op.rotation, cart(k.fraction)));
        let minus = f.map(|v| -v);
        let found = (0..kpoints.len()).find(|&j| {
            !used[j]
                && (kpoints[j].weight - k.weight).abs() < 1e-12
                && (same(kpoints[j].fraction, f) || same(kpoints[j].fraction, minus))
        });
        match found {
            Some(j) => used[j] = true,
            None => return false,
        }
    }
    true
}

/// The irreducible k list of a group: one point of every star (the orbit of a point of the list
/// under the rotations and time reversal) with the summed weight of the star.
#[derive(Clone, Debug)]
pub struct Stars {
    /// The first point of each star, with the weight of the whole star.
    pub points: Vec<KPoint>,
    /// For each point of the full list, the index into `points` of its star.
    pub of: Vec<usize>,
}

fn find_root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

impl Stars {
    /// Every point its own star.
    pub fn identity(kpoints: &[KPoint]) -> Self {
        Self {
            points: kpoints.to_vec(),
            of: (0..kpoints.len()).collect(),
        }
    }

    /// The stars of `kpoints` under `rotations` (Cartesian) and, when `time_reversal` holds, time
    /// reversal (`k ~ -k`, a symmetry of every state without a magnetization). A list that the
    /// operations do not map onto itself keeps every point its own star. An operation flagged in
    /// `reversal` is combined with time reversal (antiunitary) and maps `k` onto `-S k`.
    pub fn of_group(
        cell: &Cell,
        rotations: &[[[f64; 3]; 3]],
        reversal: &[bool],
        time_reversal: bool,
        kpoints: &[KPoint],
    ) -> Self {
        let tau = 2. * std::f64::consts::PI;
        let n = kpoints.len();
        let cart = |f: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|k| (0..3).map(|i| f[i] * cell.b[i][k]).sum())
        };
        let fraction = |c: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|i| (0..3).map(|k| c[k] * cell.a[i][k]).sum::<f64>() / tau)
        };
        let same = |p: [f64; 3], q: [f64; 3]| {
            (0..3).all(|i| ((p[i] - q[i]) - (p[i] - q[i]).round()).abs() < 1e-8)
        };
        let mut parent: Vec<usize> = (0..n).collect();
        for j in 0..n {
            for (s, &anti) in rotations.iter().zip(reversal) {
                let f = fraction(rotate(s, cart(kpoints[j].fraction)));
                let minus = f.map(|v| -v);
                let target = if anti { minus } else { f };
                let Some(i) = (0..n).find(|&i| {
                    same(kpoints[i].fraction, target)
                        || (time_reversal && same(kpoints[i].fraction, minus))
                }) else {
                    return Self::identity(kpoints);
                };
                let (a, b) = (find_root(&mut parent, i), find_root(&mut parent, j));
                // The lowest index is the representative.
                if a < b {
                    parent[b] = a;
                } else {
                    parent[a] = b;
                }
            }
        }
        let mut points: Vec<KPoint> = vec![];
        let mut index = vec![usize::MAX; n];
        let mut of = vec![0; n];
        for j in 0..n {
            let r = find_root(&mut parent, j);
            if index[r] == usize::MAX {
                index[r] = points.len();
                points.push(KPoint {
                    fraction: kpoints[r].fraction,
                    weight: 0.,
                });
            }
            points[index[r]].weight += kpoints[j].weight;
            of[j] = index[r];
        }
        Self { points, of }
    }
}

/// How an operation acts on the start moments of a collinear state: `Some(false)` when it keeps
/// the moment of every atom (a unitary operation), `Some(true)` when it reverses every one (a
/// spin-flip operation), `None` when it does neither (it breaks the state). Without a start for
/// every atom the operation is unitary. `tolerance` is the absolute moment match.
pub(super) fn spin_class(op: &Operation, starts: &[f64], tolerance: f64) -> Option<bool> {
    if starts.len() != op.partner.len() {
        return Some(false);
    }
    let same = op
        .partner
        .iter()
        .enumerate()
        .all(|(i, &p)| (starts[p] - starts[i]).abs() <= tolerance);
    if same {
        return Some(false);
    }
    let opposite = op
        .partner
        .iter()
        .enumerate()
        .all(|(i, &p)| (starts[p] + starts[i]).abs() <= tolerance);
    opposite.then_some(true)
}

/// The lattice operations that map atoms onto atoms with the same label (the identity first).
/// `tolerance` is in Bohr.
fn lattice_operations(
    cell: &Cell,
    positions: &[[f64; 3]],
    same: &dyn Fn(usize, usize) -> bool,
    tolerance: f64,
) -> Vec<Operation> {
    let tau = 2. * std::f64::consts::PI;
    let (a, b) = (cell.a, cell.b.map(|r| r.map(|v| v / tau)));
    let n = positions.len();
    let frac_tol: [f64; 3] = std::array::from_fn(|i| {
        tolerance / (a[i][0] * a[i][0] + a[i][1] * a[i][1] + a[i][2] * a[i][2]).sqrt()
    });
    let mut out = vec![];
    for code in 0..19683usize {
        let mut c = code;
        let mut nm = [[0i32; 3]; 3];
        for row in nm.iter_mut() {
            for v in row.iter_mut() {
                *v = (c % 3) as i32 - 1;
                c /= 3;
            }
        }
        // S^T = A^-1 N A, with the columns of A^-1 the rows of B / 2 pi.
        let st: [[f64; 3]; 3] = std::array::from_fn(|p| {
            std::array::from_fn(|q| {
                (0..3)
                    .map(|i| {
                        (0..3)
                            .map(|j| b[i][p] * f64::from(nm[i][j]) * a[j][q])
                            .sum::<f64>()
                    })
                    .sum()
            })
        });
        let s: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| st[j][i]));
        let orthogonal = (0..3).all(|i| {
            (0..3).all(|j| {
                let d: f64 = (0..3).map(|k| s[i][k] * s[j][k]).sum();
                (d - if i == j { 1. } else { 0. }).abs() < 1e-8
            })
        });
        if !orthogonal {
            continue;
        }
        let s = orthogonalize(s);
        let image: Vec<[f64; 3]> = positions.iter().map(|&x| rotate(&s, x)).collect();
        for c0 in (0..n).filter(|&c| same(0, c)) {
            let t: [f64; 3] = std::array::from_fn(|k| positions[c0][k] - image[0][k]);
            let mut partner = vec![];
            let mut offset = vec![];
            for at in 0..n {
                let moved: [f64; 3] = std::array::from_fn(|k| image[at][k] + t[k]);
                let found = (0..n).filter(|&q| same(at, q)).find_map(|q| {
                    let d: [f64; 3] = std::array::from_fn(|k| moved[k] - positions[q][k]);
                    let f: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| d[k] * b[i][k]).sum());
                    f.iter()
                        .zip(&frac_tol)
                        .all(|(v, t)| (v - v.round()).abs() < *t)
                        .then(|| {
                            (
                                q,
                                std::array::from_fn(|k| {
                                    (0..3).map(|i| f[i].round() * a[i][k]).sum()
                                }),
                            )
                        })
                });
                match found {
                    Some((q, l)) => {
                        partner.push(q);
                        offset.push(l);
                    }
                    None => break,
                }
            }
            if partner.len() == n {
                out.push(Operation {
                    rotation: s,
                    translation: t,
                    partner,
                    offset,
                });
            }
        }
    }
    // The identity first.
    out.sort_by_key(|o| {
        let id = (0..3).all(|i| {
            (0..3).all(|j| (o.rotation[i][j] - if i == j { 1. } else { 0. }).abs() < 1e-8)
        });
        let fixed = o.partner.iter().enumerate().all(|(i, &p)| i == p);
        !(id && fixed)
    });
    out
}

/// The real-harmonic rotation `D^l`: `Y_lm(S^-1 v) = sum_m' D[m'][m] Y_lm'(v)`, fitted on points of
/// the sphere (exact to round-off).
pub(super) fn wigner(s: &[[f64; 3]; 3], l: usize) -> Vec<Vec<f64>> {
    let d = 2 * l + 1;
    let count = 4 * d + 8;
    let (mut y, mut r) = (
        nalgebra::DMatrix::<f64>::zeros(count, d),
        nalgebra::DMatrix::<f64>::zeros(count, d),
    );
    let mut row = vec![0.; (l + 1) * (l + 1)];
    for p in 0..count {
        // A Fibonacci spiral: deterministic and well spread.
        let z = 1. - 2. * (p as f64 + 0.5) / count as f64;
        let phi = p as f64 * 2.399963229728653;
        let rho = (1. - z * z).sqrt();
        let v = [rho * phi.cos(), rho * phi.sin(), z];
        let back: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| s[j][i] * v[j]).sum());
        harmonics::<f64>(l, v, &mut row);
        for m in 0..d {
            y[(p, m)] = row[l * l + m];
        }
        harmonics::<f64>(l, back, &mut row);
        for m in 0..d {
            r[(p, m)] = row[l * l + m];
        }
    }
    let solved = (y.transpose() * &y)
        .lu()
        .solve(&(y.transpose() * r))
        .expect("the harmonics are independent");
    (0..d)
        .map(|i| (0..d).map(|j| solved[(i, j)]).collect())
        .collect()
}
