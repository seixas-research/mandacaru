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
    /// The axes along which the crystal is not periodic (a chain, a layer): no images, one
    /// k-point, a truncated Coulomb kernel.
    pub(super) isolated: [bool; 3],
    /// The truncation radius of the non-periodic directions (Bohr); zero until resolved, when `a`
    /// is the auxiliary box.
    pub(super) range: f64,
    /// The vectors and volume of the cell as given (the frame of output grids and of the stress).
    given: [[f64; 3]; 3],
    given_volume: f64,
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
            isolated: [false; 3],
            range: 0.,
            given: a,
            given_volume: volume,
        })
    }
    /// The same cell with the axes of `isolated` not periodic.
    pub fn with_isolated(mut self, isolated: [bool; 3]) -> Result<Self> {
        if isolated.iter().all(|&i| i) {
            return Err(invalid("a crystal needs at least one periodic direction"));
        }
        self.isolated = isolated;
        self.range = 0.;
        Ok(self)
    }
    /// Whether some direction is not periodic.
    pub fn is_isolated(&self) -> bool {
        self.isolated.iter().any(|&i| i)
    }
    /// Whether axis `i` is periodic.
    pub fn is_periodic_axis(&self, i: usize) -> bool {
        !self.isolated[i]
    }
    /// The cell vectors as given (the auxiliary box replaces the non-periodic ones in `a`).
    pub fn given_vectors(&self) -> [[f64; 3]; 3] {
        self.given
    }
    /// The volume of the cell as given, the one the stress is normalized by.
    pub fn given_volume(&self) -> f64 {
        self.given_volume
    }
    /// The projector onto the span of the periodic lattice vectors (the identity for a crystal
    /// periodic along all three).
    pub fn periodic_projector(&self) -> [[f64; 3]; 3] {
        if !self.is_isolated() {
            return [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        }
        let mut frame: Vec<[f64; 3]> = vec![];
        for i in 0..3 {
            if self.isolated[i] {
                continue;
            }
            let mut v = self.given[i];
            for u in &frame {
                let along = dot(v, *u);
                for k in 0..3 {
                    v[k] -= along * u[k];
                }
            }
            let norm = dot(v, v).sqrt();
            frame.push(v.map(|x| x / norm));
        }
        std::array::from_fn(|i| std::array::from_fn(|j| frame.iter().map(|u| u[i] * u[j]).sum()))
    }
    /// `x` where the cell is periodic in all directions (the compensating background terms of the
    /// `G = 0` convention), zero for a truncated one.
    pub(super) fn background(&self, x: f64) -> f64 {
        if self.is_isolated() {
            0.
        } else {
            x
        }
    }
    /// The strain derivative `t` restricted to the periodic directions (`P t P`): a chain or a
    /// layer has no stress across its vacuum.
    pub(super) fn periodic_strain(&self, t: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        if !self.is_isolated() {
            return t;
        }
        let p = self.periodic_projector();
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..3)
                    .flat_map(|k| (0..3).map(move |l| (k, l)))
                    .map(|(k, l)| p[i][k] * t[k][l] * p[l][j])
                    .sum()
            })
        })
    }
    /// The supercell of `n` copies along each axis (`n = 1` along the non-periodic ones).
    pub(super) fn scaled(&self, n: [usize; 3]) -> Result<Self> {
        let a: [[f64; 3]; 3] = std::array::from_fn(|i| self.a[i].map(|v| v * n[i] as f64));
        let mut cell = Self::new(a)?;
        cell.isolated = self.isolated;
        cell.range = self.range;
        Ok(cell)
    }
    /// The cell with its non-periodic vectors replaced by the auxiliary box of the truncation:
    /// orthogonal to the periodic ones and twice the truncation radius long, which covers the
    /// atoms at `positions` and the basis radius `reach`. A fully periodic or already resolved
    /// cell is returned as it is.
    pub fn resolved(&self, positions: &[[f64; 3]], reach: f64) -> Result<Self> {
        if !self.is_isolated() || self.range > 0. {
            return Ok(self.clone());
        }
        let radius = self.truncation_radius(positions, reach);
        let periodic: Vec<usize> = (0..3).filter(|&i| !self.isolated[i]).collect();
        let free: Vec<usize> = (0..3).filter(|&i| self.isolated[i]).collect();
        let unit = |v: [f64; 3]| {
            let n = dot(v, v).sqrt();
            v.map(|x| x / n)
        };
        let normals: Vec<[f64; 3]> = if periodic.len() == 2 {
            vec![unit(cross(self.a[periodic[0]], self.a[periodic[1]]))]
        } else {
            let u = unit(self.a[periodic[0]]);
            let seed = if u[0].abs() <= 0.6 {
                [1., 0., 0.]
            } else {
                [0., 1., 0.]
            };
            let along = dot(seed, u);
            let first = unit(std::array::from_fn(|k| seed[k] - along * u[k]));
            vec![first, cross(u, first)]
        };
        let mut a = self.a;
        for (&axis, n) in free.iter().zip(&normals) {
            a[axis] = n.map(|x| 2. * radius * x);
        }
        let mut cell = Self::new(a)?;
        cell.isolated = self.isolated;
        cell.range = radius;
        cell.given = self.given;
        cell.given_volume = self.given_volume;
        Ok(cell)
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
            if self.isolated[i] {
                return (0, 0);
            }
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
