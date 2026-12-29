//! The geometry the finite-size corrections read, in the scalar of the run. The cell vectors (and
//! the atom positions and basis reach of a truncation radius) are converted once by the caller;
//! the reciprocal rows, volume, lattice translations, wave vectors, periodic projector and
//! truncation box are formed from them here, in `R`.
use super::lit;
use crate::invalid;
use mandacaru_math::{smearing::Erfc, Result};
use nalgebra::ComplexField;
use std::f64::consts::PI;

/// Three vectors, one per row.
pub type Rows<R> = [[R; 3]; 3];

/// The float64 cell vectors of the outside interface, converted once.
pub fn rows<R: Erfc>(a: [[f64; 3]; 3]) -> Rows<R> {
    a.map(|row| row.map(lit))
}

pub(crate) fn dot3<R: Erfc>(a: [R; 3], b: [R; 3]) -> R {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn cross3<R: Erfc>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn unit3<R: Erfc>(a: [R; 3]) -> [R; 3] {
    let norm = ComplexField::sqrt(dot3(a, a));
    a.map(|x| x / norm)
}

/// A lattice and its reciprocal.
#[derive(Clone, Copy, Debug)]
pub struct Lattice<R> {
    /// The lattice vectors (Bohr).
    pub a: Rows<R>,
    /// The reciprocal vectors `2 pi (a_j x a_k) / V`.
    pub b: Rows<R>,
    pub volume: R,
    /// The distance between the lattice planes of each axis.
    spacing: [R; 3],
    /// The axes along which nothing repeats.
    pub isolated: [bool; 3],
}

impl<R: Erfc> Lattice<R> {
    pub fn new(a: Rows<R>, isolated: [bool; 3]) -> Result<Self> {
        let signed = dot3(a[0], cross3(a[1], a[2]));
        if !ComplexField::is_finite(&signed) || ComplexField::abs(signed) < lit(1e-8) {
            return Err(invalid("a periodic cell needs three independent vectors"));
        }
        let volume = ComplexField::abs(signed);
        let mut b = [[R::ZERO; 3]; 3];
        let mut spacing = [R::ZERO; 3];
        for i in 0..3 {
            let c = cross3(a[(i + 1) % 3], a[(i + 2) % 3]);
            for k in 0..3 {
                b[i][k] = lit::<R>(2. * PI) * c[k] / signed;
            }
            spacing[i] = volume / ComplexField::sqrt(dot3(c, c));
        }
        Ok(Self {
            a,
            b,
            volume,
            spacing,
            isolated,
        })
    }

    /// Every translation vector `T` with `|T| <= radius`.
    pub fn translations(&self, radius: R) -> Vec<[R; 3]> {
        let range: [(i64, i64); 3] = std::array::from_fn(|i| {
            if self.isolated[i] {
                return (0, 0);
            }
            let reach = radius / self.spacing[i];
            (
                ComplexField::floor(-reach).integer(),
                ComplexField::ceil(reach).integer(),
            )
        });
        let mut out = vec![];
        for n0 in range[0].0..=range[0].1 {
            for n1 in range[1].0..=range[1].1 {
                for n2 in range[2].0..=range[2].1 {
                    let n = [n0, n1, n2];
                    let vector: [R; 3] = std::array::from_fn(|k| {
                        (0..3)
                            .map(|i| lit::<R>(n[i] as f64) * self.a[i][k])
                            .fold(R::ZERO, |s, x| s + x)
                    });
                    if dot3(vector, vector) <= radius * radius {
                        out.push(vector);
                    }
                }
            }
        }
        out
    }

    /// The reciprocal vectors with `|G|^2 <= cutoff` and `G != 0`, one of each `+-G` pair.
    pub fn half_space(&self, cutoff: R) -> Vec<[R; 3]> {
        let g = ComplexField::sqrt(cutoff);
        let reach: [i64; 3] = std::array::from_fn(|i| {
            let length = ComplexField::sqrt(dot3(self.a[i], self.a[i]));
            ComplexField::ceil(g * length / lit(2. * PI)).integer() + 1
        });
        let mut out = vec![];
        for n0 in -reach[0]..=reach[0] {
            for n1 in -reach[1]..=reach[1] {
                for n2 in -reach[2]..=reach[2] {
                    let positive = n0 > 0 || (n0 == 0 && (n1 > 0 || (n1 == 0 && n2 > 0)));
                    if !positive {
                        continue;
                    }
                    let v: [R; 3] = std::array::from_fn(|k| {
                        lit::<R>(n0 as f64) * self.b[0][k]
                            + lit::<R>(n1 as f64) * self.b[1][k]
                            + lit::<R>(n2 as f64) * self.b[2][k]
                    });
                    if dot3(v, v) <= cutoff {
                        out.push(v);
                    }
                }
            }
        }
        out
    }
}

/// The projector onto the span of the periodic vectors of `given` (the identity for a crystal
/// periodic along all three).
pub fn periodic_projector<R: Erfc>(given: &Rows<R>, isolated: [bool; 3]) -> Rows<R> {
    if isolated == [false; 3] {
        return std::array::from_fn(|i| {
            std::array::from_fn(|j| if i == j { R::ONE } else { R::ZERO })
        });
    }
    let mut frame: Vec<[R; 3]> = vec![];
    for i in 0..3 {
        if isolated[i] {
            continue;
        }
        let mut v = given[i];
        for u in &frame {
            let along = dot3(v, *u);
            for k in 0..3 {
                v[k] -= along * u[k];
            }
        }
        frame.push(unit3(v));
    }
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            frame
                .iter()
                .map(|u| u[i] * u[j])
                .fold(R::ZERO, |s, x| s + x)
        })
    })
}

/// The truncation radius of a chain or a layer: beyond every separation between a point within
/// `reach` of an atom and a source within `source` of another, across the periodic directions,
/// rounded up to an even number of Bohr.
pub fn truncation_radius<R: Erfc>(
    projector: &Rows<R>,
    positions: &[[R; 3]],
    reach: R,
    source: R,
) -> R {
    let mut span = R::ZERO;
    for a in positions {
        for b in positions {
            let d: [R; 3] = std::array::from_fn(|k| a[k] - b[k]);
            let along: [R; 3] = std::array::from_fn(|i| dot3(projector[i], d));
            let across: [R; 3] = std::array::from_fn(|k| d[k] - along[k]);
            let length = ComplexField::sqrt(dot3(across, across));
            if length > span {
                span = length;
            }
        }
    }
    let two: R = lit(2.);
    two * ComplexField::ceil((span + reach + source) / two)
}

/// The cell of the truncated Coulomb operator: the periodic vectors of `given` and, along the
/// other axes, orthogonal vectors twice the truncation `radius` long.
pub fn truncation_box<R: Erfc>(given: &Rows<R>, isolated: [bool; 3], radius: R) -> Rows<R> {
    let mut a = *given;
    if isolated == [false; 3] {
        return a;
    }
    let periodic: Vec<usize> = (0..3).filter(|&i| !isolated[i]).collect();
    let free: Vec<usize> = (0..3).filter(|&i| isolated[i]).collect();
    let normals: Vec<[R; 3]> = if periodic.len() == 2 {
        vec![unit3(cross3(given[periodic[0]], given[periodic[1]]))]
    } else {
        let u = unit3(given[periodic[0]]);
        let seed: [R; 3] = if ComplexField::abs(u[0]) <= lit(0.6) {
            [R::ONE, R::ZERO, R::ZERO]
        } else {
            [R::ZERO, R::ONE, R::ZERO]
        };
        let along = dot3(seed, u);
        let first = unit3(std::array::from_fn(|k| seed[k] - along * u[k]));
        vec![first, cross3(u, first)]
    };
    for (&axis, n) in free.iter().zip(&normals) {
        a[axis] = n.map(|x| lit::<R>(2.) * radius * x);
    }
    a
}
