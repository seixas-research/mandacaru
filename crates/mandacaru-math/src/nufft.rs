//! Non-uniform fast Fourier transforms of a periodic box (float64): the sum of plane waves
//! `sum_G a_G cos(G.r) - b_G sin(G.r)` at many points, and its transpose, the sums
//! `sum_p w_p e^{-i G.r_p}` of weighted points for many vectors. A vector is its integer indices
//! and a point its fractional coordinates, so `G.r = 2 pi n.f`.
//!
//! The points are spread on (or read from) a mesh oversampled twice with the kernel
//! `exp(beta (sqrt(1 - x^2) - 1))` of width [`WIDTH`], whose Fourier transform is divided out on the
//! mesh side. The relative error is about 1e-12, and the cost `WIDTH^3` per point plus one
//! transform of the mesh, instead of points times vectors. The two sums are exact transposes of
//! one another. Every sum runs in an order fixed by the data, so the result does not depend on
//! the number of threads.
use num_complex::Complex;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use std::{f64::consts::PI, sync::Arc};

/// The mesh points of the kernel along an axis.
pub const WIDTH: usize = 12;

/// The planes (first axis) whose points are spread into one private buffer.
const SLAB: usize = 2 * WIDTH;

/// The points read in one task.
const BLOCK: usize = 256;

/// The stencil of one point: the first mesh row and the kernel values of every axis.
struct Stencil {
    first: [usize; 3],
    value: [[f64; WIDTH]; 3],
}

/// Precomputed NUFFT spreading/interpolation stencils and slab bucketing for a fixed point set,
/// avoiding redundant `3 * WIDTH` `exp+sqrt` kernel evaluations and slab rebuilds across SCF,
/// preconditioner, and response iterations.
pub struct NufftPlan {
    stencils: Vec<Stencil>,
    members: Vec<Vec<usize>>,
}

impl NufftPlan {
    #[must_use]
    pub fn len(&self) -> usize {
        self.stencils.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stencils.is_empty()
    }
}

/// The transforms of one list of vectors.
pub struct Nufft {
    mesh: [usize; 3],
    /// The mesh entry and the deconvolution factor of every vector.
    modes: Vec<(usize, f64)>,
    forward: [Arc<dyn Fft<f64>>; 3],
    backward: [Arc<dyn Fft<f64>>; 3],
}

fn kernel(x: f64) -> f64 {
    let z = x / (WIDTH as f64 / 2.);
    if z.abs() >= 1. {
        0.
    } else {
        (2.30 * WIDTH as f64 * ((1. - z * z).sqrt() - 1.)).exp()
    }
}

/// The Fourier transform of the kernel at the mesh frequency `k` of `n`, by the midpoint rule.
fn kernel_transform(k: i32, n: usize) -> f64 {
    const STEPS: usize = 4000;
    let h = WIDTH as f64 / STEPS as f64;
    (0..STEPS)
        .map(|q| {
            let x = -(WIDTH as f64) / 2. + (q as f64 + 0.5) * h;
            kernel(x) * (2. * PI * f64::from(k) * x / n as f64).cos()
        })
        .sum::<f64>()
        * h
}

/// The smallest length from `n` up whose prime factors are 2, 3 and 5.
fn smooth(mut n: usize) -> usize {
    loop {
        let mut rest = n;
        for p in [2, 3, 5] {
            while rest % p == 0 {
                rest /= p;
            }
        }
        if rest == 1 {
            return n;
        }
        n += 1;
    }
}

impl Nufft {
    /// The transforms of the vectors `indices`.
    #[must_use]
    pub fn new(indices: &[[i32; 3]]) -> Self {
        let mut reach = [0i32; 3];
        for n in indices {
            for i in 0..3 {
                reach[i] = reach[i].max(n[i].abs());
            }
        }
        let mesh: [usize; 3] =
            std::array::from_fn(|i| smooth((2 * (2 * reach[i] as usize + 1)).max(2 * WIDTH)));
        let inverse: [Vec<f64>; 3] = std::array::from_fn(|i| {
            (0..=reach[i])
                .map(|k| 1. / kernel_transform(k, mesh[i]))
                .collect()
        });
        let modes = indices
            .iter()
            .map(|n| {
                let k: [usize; 3] =
                    std::array::from_fn(|i| n[i].rem_euclid(mesh[i] as i32) as usize);
                let factor = (0..3)
                    .map(|i| inverse[i][n[i].unsigned_abs() as usize])
                    .product();
                ((k[0] * mesh[1] + k[1]) * mesh[2] + k[2], factor)
            })
            .collect();
        let mut planner = FftPlanner::new();
        Self {
            forward: std::array::from_fn(|i| planner.plan_fft_forward(mesh[i])),
            backward: std::array::from_fn(|i| planner.plan_fft_inverse(mesh[i])),
            mesh,
            modes,
        }
    }

    /// The unnormalized transform of the mesh, axis by axis.
    fn transform(&self, values: &mut [Complex<f64>], plans: &[Arc<dyn Fft<f64>>; 3]) {
        let [n0, n1, n2] = self.mesh;
        values
            .par_chunks_mut(n2)
            .for_each(|line| plans[2].process(line));
        values.par_chunks_mut(n1 * n2).for_each(|plane| {
            let mut line = vec![Complex::default(); n1];
            for k in 0..n2 {
                for j in 0..n1 {
                    line[j] = plane[j * n2 + k];
                }
                plans[1].process(&mut line);
                for j in 0..n1 {
                    plane[j * n2 + k] = line[j];
                }
            }
        });
        // The first axis: the lines gathered beside one another, transformed and put back.
        let rows = n1 * n2;
        let mut across = vec![Complex::default(); values.len()];
        across
            .par_chunks_mut(n0)
            .enumerate()
            .for_each(|(row, line)| {
                for (i, to) in line.iter_mut().enumerate() {
                    *to = values[i * rows + row];
                }
                plans[0].process(line);
            });
        values
            .par_chunks_mut(rows)
            .enumerate()
            .for_each(|(i, plane)| {
                for (row, to) in plane.iter_mut().enumerate() {
                    *to = across[row * n0 + i];
                }
            });
    }

    fn stencil(&self, fraction: [f64; 3]) -> Stencil {
        let mut out = Stencil {
            first: [0; 3],
            value: [[0.; WIDTH]; 3],
        };
        for i in 0..3 {
            let n = self.mesh[i];
            let t = (fraction[i] - fraction[i].floor()) * n as f64;
            let first = (t - WIDTH as f64 / 2.).ceil();
            for (j, v) in out.value[i].iter_mut().enumerate() {
                *v = kernel(t - (first + j as f64));
            }
            out.first[i] = (first as i64).rem_euclid(n as i64) as usize;
        }
        out
    }

    /// Precomputes spreading/interpolation stencils and slab bucketing once for a fixed set of
    /// `count` fractional coordinates `point(0..count)`.
    #[must_use]
    pub fn plan(&self, count: usize, point: impl Fn(usize) -> [f64; 3] + Sync) -> NufftPlan {
        let n0 = self.mesh[0];
        let slabs = n0.div_ceil(SLAB);
        let stencils: Vec<Stencil> = (0..count)
            .into_par_iter()
            .map(|p| self.stencil(point(p)))
            .collect();
        let mut members: Vec<Vec<usize>> = vec![vec![]; slabs];
        for (p, s) in stencils.iter().enumerate() {
            members[s.first[0] / SLAB].push(p);
        }
        NufftPlan { stencils, members }
    }

    /// [`Self::evaluate`] using precomputed stencils from [`Self::plan`].
    ///
    /// # Panics
    ///
    /// When the coefficients are not one per vector.
    #[must_use]
    pub fn evaluate_planned(&self, coefficients: &[(f64, f64)], plan: &NufftPlan) -> Vec<f64> {
        assert_eq!(coefficients.len(), self.modes.len());
        let [n0, n1, n2] = self.mesh;
        let mut values = vec![Complex::default(); n0 * n1 * n2];
        for (&(at, factor), &(a, b)) in self.modes.iter().zip(coefficients) {
            values[at] += Complex::new(a * factor, b * factor);
        }
        self.transform(&mut values, &self.backward);
        let real: Vec<f64> = values.into_par_iter().map(|v| v.re).collect();
        let mut out = vec![0.; plan.stencils.len()];
        out.par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(block, out)| {
                let base = block * BLOCK;
                for (i, out) in out.iter_mut().enumerate() {
                    let s = &plan.stencils[base + i];
                    let mut total = 0.;
                    for x in 0..WIDTH {
                        let plane = (s.first[0] + x) % n0;
                        let mut in_plane = 0.;
                        for y in 0..WIDTH {
                            let row = (plane * n1 + (s.first[1] + y) % n1) * n2;
                            let line = &real[row..row + n2];
                            let mut sum = 0.;
                            let mut at = s.first[2];
                            for v in s.value[2] {
                                sum += v * line[at];
                                at = if at + 1 == n2 { 0 } else { at + 1 };
                            }
                            in_plane += s.value[1][y] * sum;
                        }
                        total += s.value[0][x] * in_plane;
                    }
                    *out = total;
                }
            });
        out
    }

    /// [`Self::project`] using precomputed stencils and slab buckets from [`Self::plan`].
    #[must_use]
    pub fn project_planned(
        &self,
        plan: &NufftPlan,
        weight: impl Fn(usize) -> f64 + Sync,
    ) -> Vec<(f64, f64)> {
        let [n0, n1, n2] = self.mesh;
        let plane = n1 * n2;
        let mut values = vec![Complex::default(); n0 * plane];
        const TOGETHER: usize = 8;
        for (batch, group) in plan.members.chunks(TOGETHER).enumerate() {
            let parts: Vec<Vec<f64>> = group
                .par_iter()
                .map(|points| {
                    let mut own = vec![0.; (SLAB + WIDTH) * plane];
                    for &p in points {
                        let w = weight(p);
                        if w == 0. {
                            continue;
                        }
                        let s = &plan.stencils[p];
                        let start = s.first[0] % SLAB;
                        for x in 0..WIDTH {
                            let a = w * s.value[0][x];
                            for y in 0..WIDTH {
                                let row = ((start + x) * n1 + (s.first[1] + y) % n1) * n2;
                                let line = &mut own[row..row + n2];
                                let b = a * s.value[1][y];
                                let mut at = s.first[2];
                                for v in s.value[2] {
                                    line[at] += b * v;
                                    at = if at + 1 == n2 { 0 } else { at + 1 };
                                }
                            }
                        }
                    }
                    own
                })
                .collect();
            for (k, own) in parts.iter().enumerate() {
                let start = (batch * TOGETHER + k) * SLAB;
                for (i, from) in own.chunks(plane).enumerate() {
                    let at = (start + i) % n0 * plane;
                    for (to, &v) in values[at..at + plane].iter_mut().zip(from) {
                        to.re += v;
                    }
                }
            }
        }
        self.transform(&mut values, &self.forward);
        self.modes
            .iter()
            .map(|&(at, factor)| (values[at].re * factor, values[at].im * factor))
            .collect()
    }

    /// `sum_G a_G cos(G.r) - b_G sin(G.r)` at the points of fractional coordinates
    /// `point(0..count)`, `coefficients[G] = (a_G, b_G)`.
    ///
    /// # Panics
    ///
    /// When the coefficients are not one per vector.
    #[must_use]
    pub fn evaluate(
        &self,
        coefficients: &[(f64, f64)],
        count: usize,
        point: impl Fn(usize) -> [f64; 3] + Sync,
    ) -> Vec<f64> {
        assert_eq!(coefficients.len(), self.modes.len());
        let [n0, n1, n2] = self.mesh;
        let mut values = vec![Complex::default(); n0 * n1 * n2];
        for (&(at, factor), &(a, b)) in self.modes.iter().zip(coefficients) {
            values[at] += Complex::new(a * factor, b * factor);
        }
        self.transform(&mut values, &self.backward);
        let real: Vec<f64> = values.into_par_iter().map(|v| v.re).collect();
        let mut out = vec![0.; count];
        out.par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(block, out)| {
                for (i, out) in out.iter_mut().enumerate() {
                    let s = self.stencil(point(block * BLOCK + i));
                    let mut total = 0.;
                    for x in 0..WIDTH {
                        let plane = (s.first[0] + x) % n0;
                        let mut in_plane = 0.;
                        for y in 0..WIDTH {
                            let row = (plane * n1 + (s.first[1] + y) % n1) * n2;
                            let line = &real[row..row + n2];
                            let mut sum = 0.;
                            let mut at = s.first[2];
                            for v in s.value[2] {
                                sum += v * line[at];
                                at = if at + 1 == n2 { 0 } else { at + 1 };
                            }
                            in_plane += s.value[1][y] * sum;
                        }
                        total += s.value[0][x] * in_plane;
                    }
                    *out = total;
                }
            });
        out
    }

    /// The transpose of [`Nufft::evaluate`]: `(sum_p w_p cos(G.r_p), -sum_p w_p sin(G.r_p))` of
    /// every vector over the points `point(0..count)`, `w_p = weight(p)`.
    #[must_use]
    pub fn project(
        &self,
        count: usize,
        point: impl Fn(usize) -> [f64; 3] + Sync,
        weight: impl Fn(usize) -> f64 + Sync,
    ) -> Vec<(f64, f64)> {
        let [n0, n1, n2] = self.mesh;
        let plane = n1 * n2;
        // The points by the slab of their first plane, in their own order (computing only
        // `first[0]` here instead of a redundant full 36-element stencil).
        let slabs = n0.div_ceil(SLAB);
        let slab_of: Vec<u32> = (0..count)
            .into_par_iter()
            .map(|p| {
                let f0 = point(p)[0];
                let t = (f0 - f0.floor()) * n0 as f64;
                let first0 = ((t - WIDTH as f64 / 2.).ceil() as i64).rem_euclid(n0 as i64) as usize;
                (first0 / SLAB) as u32
            })
            .collect();
        let mut members: Vec<Vec<usize>> = vec![vec![]; slabs];
        for (p, &s) in slab_of.iter().enumerate() {
            members[s as usize].push(p);
        }
        let mut values = vec![Complex::default(); n0 * plane];
        // A few slabs at a time: their private buffers are added in the order of the slabs.
        const TOGETHER: usize = 8;
        for (batch, group) in members.chunks(TOGETHER).enumerate() {
            let parts: Vec<Vec<f64>> = group
                .par_iter()
                .map(|points| {
                    let mut own = vec![0.; (SLAB + WIDTH) * plane];
                    for &p in points {
                        let s = self.stencil(point(p));
                        let w = weight(p);
                        let start = s.first[0] % SLAB;
                        for x in 0..WIDTH {
                            let a = w * s.value[0][x];
                            for y in 0..WIDTH {
                                let row = ((start + x) * n1 + (s.first[1] + y) % n1) * n2;
                                let line = &mut own[row..row + n2];
                                let b = a * s.value[1][y];
                                let mut at = s.first[2];
                                for v in s.value[2] {
                                    line[at] += b * v;
                                    at = if at + 1 == n2 { 0 } else { at + 1 };
                                }
                            }
                        }
                    }
                    own
                })
                .collect();
            for (k, own) in parts.iter().enumerate() {
                let start = (batch * TOGETHER + k) * SLAB;
                for (i, from) in own.chunks(plane).enumerate() {
                    let at = (start + i) % n0 * plane;
                    for (to, &v) in values[at..at + plane].iter_mut().zip(from) {
                        to.re += v;
                    }
                }
            }
        }
        self.transform(&mut values, &self.forward);
        self.modes
            .iter()
            .map(|&(at, factor)| (values[at].re * factor, values[at].im * factor))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both sums agree with the direct ones.
    #[test]
    fn transforms_agree_with_the_direct_sums() {
        let mut indices = vec![];
        for n0 in -9..=9 {
            for n1 in -3..=2 {
                indices.extend((-4..=4).map(|n2| [n0, n1, n2]));
            }
        }
        let plan = Nufft::new(&indices);
        let coefficients: Vec<(f64, f64)> = (0..indices.len())
            .map(|i| ((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()))
            .collect();
        let points: Vec<[f64; 3]> = (0..700)
            .map(|p| {
                [
                    0.0137 * p as f64 - 3.,
                    0.0071 * p as f64,
                    -0.0093 * p as f64,
                ]
            })
            .collect();
        let weights: Vec<f64> = (0..points.len()).map(|p| (p as f64 * 0.11).cos()).collect();
        let values = plan.evaluate(&coefficients, points.len(), |p| points[p]);
        let sums = plan.project(points.len(), |p| points[p], |p| weights[p]);
        let phase = |n: [i32; 3], f: [f64; 3]| {
            2. * PI * (0..3).map(|i| f64::from(n[i]) * f[i]).sum::<f64>()
        };
        for p in [0, 1, 350, 699] {
            let direct: f64 = indices
                .iter()
                .zip(&coefficients)
                .map(|(&n, &(a, b))| {
                    let x = phase(n, points[p]);
                    a * x.cos() - b * x.sin()
                })
                .sum();
            assert!((values[p] - direct).abs() < 1e-8, "{} {direct}", values[p]);
        }
        for g in [0, 17, 500, indices.len() - 1] {
            let (mut re, mut im) = (0., 0.);
            for (&f, &w) in points.iter().zip(&weights) {
                let x = phase(indices[g], f);
                re += w * x.cos();
                im -= w * x.sin();
            }
            assert!((sums[g].0 - re).abs() < 1e-8 && (sums[g].1 - im).abs() < 1e-8);
        }
        let cached = plan.plan(points.len(), |p| points[p]);
        let planned_vals = plan.evaluate_planned(&coefficients, &cached);
        let planned_sums = plan.project_planned(&cached, |p| weights[p]);
        for (a, b) in values.iter().zip(&planned_vals) {
            assert!((a - b).abs() < 1e-15);
        }
        for (a, b) in sums.iter().zip(&planned_sums) {
            assert!((a.0 - b.0).abs() < 1e-15 && (a.1 - b.1).abs() < 1e-15);
        }
    }
}
