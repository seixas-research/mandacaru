//! The lattice of a periodic all-electron crystal: the cell, its reciprocal vectors, the lattice
//! translations inside a sphere, and the Brillouin-zone mesh. Geometry only (float64).
use crate::invalid;
use mandacaru_math::Result;
use std::f64::consts::PI;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A lattice translation: its integer coordinates and its Cartesian vector (Bohr).
#[derive(Clone, Copy, Debug)]
pub struct Translation {
    pub n: [i32; 3],
    pub vector: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct Cell {
    /// The lattice vectors, one per row (Bohr).
    pub a: [[f64; 3]; 3],
    pub volume: f64,
    /// The reciprocal vectors `2 pi (a_j x a_k) / V`, one per row.
    pub b: [[f64; 3]; 3],
    /// The distance between the lattice planes of each axis.
    spacing: [f64; 3],
}

impl Cell {
    pub fn new(a: [[f64; 3]; 3]) -> Result<Self> {
        let signed = dot(a[0], cross(a[1], a[2]));
        if !signed.is_finite() || signed.abs() < 1e-8 {
            return Err(invalid("a periodic cell needs three independent vectors"));
        }
        let volume = signed.abs();
        let mut b = [[0.; 3]; 3];
        let mut spacing = [0.; 3];
        for i in 0..3 {
            let c = cross(a[(i + 1) % 3], a[(i + 2) % 3]);
            for k in 0..3 {
                b[i][k] = 2. * PI * c[k] / signed;
            }
            let norm = dot(c, c).sqrt();
            spacing[i] = volume / norm;
        }
        Ok(Self {
            a,
            volume,
            b,
            spacing,
        })
    }
    /// The Cartesian vector of integer coordinates `n`.
    pub fn vector(&self, n: [i32; 3]) -> [f64; 3] {
        std::array::from_fn(|k| (0..3).map(|i| n[i] as f64 * self.a[i][k]).sum())
    }
    /// The fractional coordinates of a Cartesian point.
    pub fn fractional(&self, p: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| dot(p, self.b[i]) / (2. * PI))
    }
    /// Every translation `T` with `|T - center| <= radius`.
    pub fn translations_around(&self, center: [f64; 3], radius: f64) -> Vec<Translation> {
        let f = self.fractional(center);
        let range: [(i32, i32); 3] = std::array::from_fn(|i| {
            let reach = radius / self.spacing[i];
            ((f[i] - reach).floor() as i32, (f[i] + reach).ceil() as i32)
        });
        let mut out = vec![];
        for n0 in range[0].0..=range[0].1 {
            for n1 in range[1].0..=range[1].1 {
                for n2 in range[2].0..=range[2].1 {
                    let n = [n0, n1, n2];
                    let vector = self.vector(n);
                    let d: f64 = (0..3).map(|k| (vector[k] - center[k]).powi(2)).sum();
                    if d <= radius * radius {
                        out.push(Translation { n, vector });
                    }
                }
            }
        }
        out
    }
    /// The longest lattice vector.
    pub fn longest(&self) -> f64 {
        self.a.iter().map(|v| dot(*v, *v).sqrt()).fold(0., f64::max)
    }
    /// The reciprocal vectors with `|G|^2 <= cutoff` and `G != 0`, one of each `+-G` pair.
    pub fn half_space(&self, cutoff: f64) -> Vec<([i32; 3], [f64; 3])> {
        let g = cutoff.sqrt();
        let reach: [i32; 3] = std::array::from_fn(|i| {
            (g * self.spacing_of_reciprocal(i) / (2. * PI)).ceil() as i32 + 1
        });
        let mut out = vec![];
        for n0 in -reach[0]..=reach[0] {
            for n1 in -reach[1]..=reach[1] {
                for n2 in -reach[2]..=reach[2] {
                    let positive = n0 > 0 || (n0 == 0 && (n1 > 0 || (n1 == 0 && n2 > 0)));
                    if !positive {
                        continue;
                    }
                    let v: [f64; 3] = std::array::from_fn(|k| {
                        n0 as f64 * self.b[0][k]
                            + n1 as f64 * self.b[1][k]
                            + n2 as f64 * self.b[2][k]
                    });
                    if dot(v, v) <= cutoff {
                        out.push(([n0, n1, n2], v));
                    }
                }
            }
        }
        out
    }
    /// The extent of the cell along axis `i` (used to bound the reciprocal search).
    fn spacing_of_reciprocal(&self, i: usize) -> f64 {
        dot(self.a[i], self.a[i]).sqrt()
    }
}

/// One point of the Brillouin-zone mesh.
#[derive(Clone, Debug)]
pub struct KPoint {
    /// Fractional coordinates (of the reciprocal vectors).
    pub fraction: [f64; 3],
    pub weight: f64,
}

/// The Gamma-centered `n1 x n2 x n3` mesh, `k` and `-k` merged by time reversal, weights summing
/// to one.
pub fn mesh(n: [usize; 3]) -> Result<Vec<KPoint>> {
    mesh_with(n, [false; 3])
}

/// The `n1 x n2 x n3` mesh with the axes of `shifted` moved by half a spacing (the even
/// Monkhorst-Pack meshes), `k` and `-k` merged by time reversal, weights summing to one.
pub fn mesh_with(n: [usize; 3], shifted: [bool; 3]) -> Result<Vec<KPoint>> {
    mesh_merged(n, shifted, true)
}

/// The same mesh with every point kept, equal weights: for a state time reversal does not hold
/// for (a noncollinear magnetization with spin-orbit coupling), where `k` and `-k` differ.
pub fn mesh_unreduced(n: [usize; 3], shifted: [bool; 3]) -> Result<Vec<KPoint>> {
    mesh_merged(n, shifted, false)
}

fn mesh_merged(n: [usize; 3], shifted: [bool; 3], merge: bool) -> Result<Vec<KPoint>> {
    if n.contains(&0) {
        return Err(invalid("a k-point mesh needs at least one point per axis"));
    }
    let total = (n[0] * n[1] * n[2]) as f64;
    let mate = |i: usize, axis: usize| {
        if shifted[axis] {
            n[axis] - 1 - i
        } else {
            (n[axis] - i) % n[axis]
        }
    };
    let fraction =
        |i: usize, axis: usize| (i as f64 + if shifted[axis] { 0.5 } else { 0. }) / n[axis] as f64;
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let mate = if merge {
                    [mate(i, 0), mate(j, 1), mate(k, 2)]
                } else {
                    [i, j, k]
                };
                if seen.contains(&[i, j, k]) {
                    continue;
                }
                let weight = if mate == [i, j, k] { 1. } else { 2. };
                seen.insert([i, j, k]);
                seen.insert(mate);
                out.push(KPoint {
                    fraction: [fraction(i, 0), fraction(j, 1), fraction(k, 2)],
                    weight: weight / total,
                });
            }
        }
    }
    Ok(out)
}
