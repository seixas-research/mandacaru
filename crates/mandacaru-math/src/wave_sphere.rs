//! The plane-wave basis of one k-point: the reciprocal-lattice vectors `G` with
//! `|k + G|^2 / 2 <= E_cut`, their places in an FFT box, and the transfer of blocks of
//! coefficients between the sphere and the box.
//!
//! The set is shell-closed: vectors whose lengths agree to [`SHELL_TOLERANCE`] of the cutoff
//! radius (chained) are one shell, and a shell whose shortest vector lies inside the cutoff is
//! taken whole. A cutoff that falls on a shell therefore never keeps part of a star, which no
//! symmetry operation of the lattice maps onto itself, whatever the rounding of the lengths. The
//! vectors are ordered by shell, then by their integer coordinates, so the layout of a
//! coefficient block depends only on the cell, the k-point and the cutoff.
//!
//! The geometry (cell, `k`, the length of each vector) is decided in `f64`, once, and the set of
//! integer vectors is the same whatever scalar the calculation runs in; the arrays handed out
//! for a calculation ([`WaveSphere::norm_squared`], [`WaveSphere::cartesian`]) are rounded once
//! to its scalar.
//!
//! Box convention (the layout of [`crate::fft::Fft3`]: `x` slowest, `z` fastest). The vector
//! `g` sits at the box index `g mod shape` per axis, which is the frequency convention of
//! [`crate::fft::frequency`]. The box holds `c_g` and the backward transform of the FFT, which
//! carries the factor `1 / N` with `N` the number of box points, turns it into
//! `u(r_j) / N` with `u(r_j) = sum_g c_g exp(i G . r_j)` and `r_j = A (j / shape)`; the forward
//! transform is the unnormalized `N c_g`.
use super::invalid;
use crate::{Buffer, Context, Real, Result};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;
use std::f64::consts::PI;

/// Vectors whose lengths agree to this share of the cutoff radius are one shell: the vectors of
/// a star of the space group have one `|k + G|` to rounding, and to the distortion of the lattice
/// when the cell is symmetric only to the tolerance of the detection (about 1e-5 of a cell edge).
pub const SHELL_TOLERANCE: f64 = 1e-5;

/// Which lines of the FFT box a sphere's coefficients occupy: the lines a pruned transform
/// ([`crate::fft::Fft3::transform_sphere`]) has to run, since a line of the box that holds no
/// coefficient is zero before the transform of an expansion and is not read after the transform
/// of a projection.
#[derive(Debug)]
pub struct Support {
    /// Whether any coefficient sits in the plane `x` of the box.
    planes: Vec<bool>,
    /// The runs of consecutive rows `y` (start, length) of the plane `x` that hold a coefficient.
    runs: Vec<Vec<(usize, usize)>>,
}

impl Support {
    /// The support of the box positions `positions` (`(x ny + y) nz + z`) in a box of `shape`.
    fn new(shape: [usize; 3], positions: &[usize]) -> Self {
        let [nx, ny, nz] = shape;
        let mut rows = vec![false; nx * ny];
        for &place in positions {
            rows[place / nz] = true;
        }
        let mut planes = vec![false; nx];
        let mut runs = vec![Vec::new(); nx];
        for x in 0..nx {
            let mut y = 0;
            while y < ny {
                if rows[x * ny + y] {
                    let start = y;
                    while y < ny && rows[x * ny + y] {
                        y += 1;
                    }
                    runs[x].push((start, y - start));
                    planes[x] = true;
                } else {
                    y += 1;
                }
            }
        }
        Self { planes, runs }
    }
    /// The number of planes `x` of the box the support is of.
    pub fn planes(&self) -> usize {
        self.planes.len()
    }
    /// Whether any coefficient sits in the plane `x`.
    pub fn plane(&self, x: usize) -> bool {
        self.planes[x]
    }
    /// The runs (start row, rows) of the plane `x` that hold a coefficient.
    pub fn runs(&self, x: usize) -> &[(usize, usize)] {
        &self.runs[x]
    }
    /// The number of planes `x` that hold a coefficient.
    pub fn plane_count(&self) -> usize {
        self.planes.iter().filter(|&&p| p).count()
    }
}

/// The plane waves of one k-point.
#[derive(Debug)]
pub struct WaveSphere {
    cell: Matrix3<f64>,
    reciprocal: Matrix3<f64>,
    k: Vector3<f64>,
    cutoff: f64,
    shape: [usize; 3],
    vectors: Buffer<[i32; 3]>,
    positions: Buffer<usize>,
    support: Support,
}

/// The largest index `|g| <= (n - 1) / 2` an axis of `n` points represents without aliasing.
fn reach_of(n: usize) -> i64 {
    ((n - 1) / 2) as i64
}

impl WaveSphere {
    /// The sphere of the cell with lattice vectors `cell` (columns, Bohr) at the Cartesian wave
    /// vector `k` (1/Bohr) up to the kinetic energy `cutoff` (Hartree), placed in an FFT box of
    /// `shape` points. A vector at or beyond the Nyquist index of the box is an error.
    pub fn new(
        ctx: &Context,
        cell: &Matrix3<f64>,
        k: [f64; 3],
        cutoff: f64,
        shape: [usize; 3],
    ) -> Result<Self> {
        if !(cutoff.is_finite() && cutoff > 0.) {
            return Err(invalid("the plane-wave cutoff energy must be positive"));
        }
        if shape.contains(&0) {
            return Err(invalid("an FFT box needs at least one point per axis"));
        }
        if k.iter().any(|x| !x.is_finite()) || cell.iter().any(|x| !x.is_finite()) {
            return Err(invalid("the cell and the wave vector must be finite"));
        }
        let inverse = cell
            .try_inverse()
            .filter(|_| cell.determinant().abs() > 1e-12)
            .ok_or_else(|| invalid("the cell of a plane-wave basis must be nonsingular"))?;
        let reciprocal = 2. * PI * inverse.transpose();
        let k = Vector3::from(k);
        let radius = (2. * cutoff).sqrt();
        let slack = SHELL_TOLERANCE * radius;
        // A shell reaches past the cutoff by its own spread, a few times the tolerance at most.
        let limit = radius + 4. * slack;
        // `g_a = (k + G) . a_a / 2 pi - k . a_a / 2 pi`: the integer range of each axis.
        let mut ranges = [(0i64, 0i64); 3];
        for (a, range) in ranges.iter_mut().enumerate() {
            let column = cell.column(a);
            let center = k.dot(&column) / (2. * PI);
            let extent = limit * column.norm() / (2. * PI);
            let (low, high) = (-extent - center, extent - center);
            if !(low.is_finite() && high.is_finite()) || high - low > 4e6 {
                return Err(crate::Error::Overflow);
            }
            *range = (low.floor() as i64 - 1, high.ceil() as i64 + 1);
        }
        let candidate_count = crate::product(&[
            (ranges[0].1 - ranges[0].0 + 1) as usize,
            (ranges[1].1 - ranges[1].0 + 1) as usize,
            (ranges[2].1 - ranges[2].0 + 1) as usize,
        ])?;
        // The candidates inside the limit are a ball of the box: the transient list is reserved
        // for the whole box at its worst, 32 bytes each, a ball being a half of it.
        let transient = ctx.reserve(crate::product(&[candidate_count * 3 / 5 + 16, 32])?)?;
        let mut candidates: Vec<([i32; 3], f64)> = Vec::new();
        for x in ranges[0].0..=ranges[0].1 {
            for y in ranges[1].0..=ranges[1].1 {
                for z in ranges[2].0..=ranges[2].1 {
                    let norm = (k + reciprocal * Vector3::new(x as f64, y as f64, z as f64)).norm();
                    if norm <= limit {
                        let g = [x, y, z].map(i32::try_from);
                        let [Ok(gx), Ok(gy), Ok(gz)] = g else {
                            return Err(crate::Error::Overflow);
                        };
                        candidates.push(([gx, gy, gz], norm));
                    }
                }
            }
        }
        // Shells: sorted by length, chained within the slack, kept whole when the shortest is in.
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let mut kept: Vec<[i32; 3]> = Vec::with_capacity(candidates.len());
        let mut start = 0;
        while start < candidates.len() {
            let mut end = start + 1;
            while end < candidates.len() && candidates[end].1 - candidates[end - 1].1 <= slack {
                end += 1;
            }
            if candidates[start].1 <= radius {
                let mut shell: Vec<[i32; 3]> = candidates[start..end].iter().map(|c| c.0).collect();
                shell.sort_unstable();
                kept.extend(shell);
            }
            start = end;
        }
        drop(candidates);
        drop(transient);
        let mut vectors = ctx.allocate::<[i32; 3]>(kept.len())?;
        vectors.as_mut_slice().copy_from_slice(&kept);
        drop(kept);
        let reach = shape.map(reach_of);
        let mut positions = ctx.allocate::<usize>(vectors.as_slice().len())?;
        for (slot, g) in positions.as_mut_slice().iter_mut().zip(vectors.as_slice()) {
            if (0..3).any(|a| i64::from(g[a]).abs() > reach[a]) {
                return Err(invalid(format!(
                    "the FFT box {shape:?} is too small for the plane wave {g:?} of a cutoff of \
                     {cutoff} Hartree: each axis holds indices up to (n - 1) / 2 only"
                )));
            }
            let axis = |a: usize| i64::from(g[a]).rem_euclid(shape[a] as i64) as usize;
            *slot = (axis(0) * shape[1] + axis(1)) * shape[2] + axis(2);
        }
        let support = Support::new(shape, positions.as_slice());
        Ok(Self {
            cell: *cell,
            reciprocal,
            k,
            cutoff,
            shape,
            vectors,
            positions,
            support,
        })
    }

    /// The number of plane waves.
    pub fn len(&self) -> usize {
        self.vectors.as_slice().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The integer coordinates `g` of the reciprocal vectors `G = B g`, in the order of the
    /// coefficient blocks.
    pub fn vectors(&self) -> &[[i32; 3]] {
        self.vectors.as_slice()
    }
    /// The position of each vector in the FFT box.
    pub fn box_index(&self) -> &[usize] {
        self.positions.as_slice()
    }
    /// The lines of the FFT box the sphere occupies.
    pub fn support(&self) -> &Support {
        &self.support
    }
    /// The shape of the FFT box the sphere is placed in.
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }
    /// The number of points of the box.
    pub fn box_len(&self) -> usize {
        self.shape.iter().product()
    }
    /// The cutoff energy (Hartree).
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }
    /// The cell's lattice vectors (columns, Bohr).
    pub fn cell(&self) -> &Matrix3<f64> {
        &self.cell
    }
    /// The wave vector of the k-point (1/Bohr).
    pub fn k(&self) -> [f64; 3] {
        self.k.into()
    }

    /// `k + G` of the vector `g` (Cartesian, 1/Bohr).
    fn wave(&self, g: &[i32; 3]) -> Vector3<f64> {
        self.k + self.reciprocal * Vector3::new(f64::from(g[0]), f64::from(g[1]), f64::from(g[2]))
    }

    /// `|k + G|^2` of every vector (1/Bohr^2), rounded once to `T`.
    pub fn norm_squared<T: Real>(&self, ctx: &Context) -> Result<Buffer<T>> {
        let mut out = ctx.allocate::<T>(self.len())?;
        for (slot, g) in out.as_mut_slice().iter_mut().zip(self.vectors()) {
            *slot = T::constant(self.wave(g).norm_squared());
        }
        Ok(out)
    }
    /// `k + G` of every vector, three consecutive numbers (Cartesian, 1/Bohr) per vector, each
    /// rounded once to `T`.
    pub fn cartesian<T: Real>(&self, ctx: &Context) -> Result<Buffer<T>> {
        let mut out = ctx.allocate::<T>(3 * self.len())?;
        for (slots, g) in out.as_mut_slice().chunks_exact_mut(3).zip(self.vectors()) {
            let w = self.wave(g);
            for (slot, value) in slots.iter_mut().zip(w.iter()) {
                *slot = T::constant(*value);
            }
        }
        Ok(out)
    }

    fn check_blocks(&self, bands: usize, coefficients: usize, boxes: usize) -> Result<()> {
        if coefficients != bands * self.len() || boxes != bands * self.box_len() {
            return Err(invalid(format!(
                "{bands} bands of {} coefficients and a box of {} points do not match blocks of \
                 {coefficients} coefficients and {boxes} box values",
                self.len(),
                self.box_len()
            )));
        }
        Ok(())
    }

    /// Place `bands` blocks of coefficients (band after band, `len()` each) into `bands` boxes
    /// (`box_len()` each); everything outside the sphere is set to zero.
    pub fn scatter<T: Real>(
        &self,
        bands: usize,
        coefficients: &[Complex<T>],
        boxes: &mut [Complex<T>],
    ) -> Result<()> {
        self.check_blocks(bands, coefficients.len(), boxes.len())?;
        let zero = Complex::new(T::ZERO, T::ZERO);
        let (n, volume) = (self.len(), self.box_len());
        for (source, target) in coefficients
            .chunks_exact(n)
            .zip(boxes.chunks_exact_mut(volume))
        {
            target.fill(zero);
            for (&place, &c) in self.box_index().iter().zip(source) {
                target[place] = c;
            }
        }
        Ok(())
    }
    /// Read the coefficients of the sphere out of `bands` boxes; what lies outside the sphere is
    /// dropped (the projection onto the basis).
    pub fn gather<T: Real>(
        &self,
        bands: usize,
        boxes: &[Complex<T>],
        coefficients: &mut [Complex<T>],
    ) -> Result<()> {
        self.check_blocks(bands, coefficients.len(), boxes.len())?;
        let (n, volume) = (self.len(), self.box_len());
        for (source, target) in boxes
            .chunks_exact(volume)
            .zip(coefficients.chunks_exact_mut(n))
        {
            for (&place, slot) in self.box_index().iter().zip(target) {
                *slot = source[place];
            }
        }
        Ok(())
    }
}
