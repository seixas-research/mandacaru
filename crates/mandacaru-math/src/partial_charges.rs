//! Real-space partial charge partitioning: Bader (Yu-Trinkle near-grid zero-flux),
//! Hirshfeld (stockholder proatomic partitioning), and Voronoi (nearest-atom geometric cells).
//!
//! All methods operate on real-space electron densities sampled on [`SpatialGrid`] (both
//! isolated molecular boxes and arbitrary periodic unit cells) and include any PAW on-site
//! augmentation charge centered on each atom so total electron populations and net charges
//! are conserved identically across DFT, Hartree-Fock, GHF, and variational quantum solvers.
//!
//! The density is the state: it is held, traced, upsampled and summed in the scalar `R` of the
//! calculation (float64 and float32 are the two scalars), and the populations leave as the
//! float64 numbers a report holds. The geometry (the atoms' positions, the distances to them,
//! the proatomic tables, the grid's steps and weights) is a table of the setup, built in float64
//! and rounded once into `R` where it meets the density. Float64 is the default scalar of
//! every caller that holds a float64 density, and its arithmetic is the order it always had.
use super::{invalid, lattice::selling_reduce, SpatialGrid};
use crate::{finite, product, raised_tolerance, Context, Real, Result};
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;
use std::iter::Sum;

/// The points a density is partitioned on: those of a uniform grid ([`SpatialGrid`]) or the
/// weighted points of an atom-centered quadrature ([`Weighted`]).
pub trait PointSet<R: Real> {
    fn points(&self) -> usize;
    fn position(&self, k: usize) -> [f64; 3];
    fn measure(&self, k: usize) -> R;
    fn distances(&self) -> Result<DistanceKernel>;
}

impl<R: Real> PointSet<R> for SpatialGrid {
    fn points(&self) -> usize {
        self.index.points()
    }
    fn position(&self, k: usize) -> [f64; 3] {
        self.point(k)
    }
    fn measure(&self, _k: usize) -> R {
        R::constant(self.index.dv())
    }
    fn distances(&self) -> Result<DistanceKernel> {
        DistanceKernel::new(self)
    }
}

/// An isolated molecule's quadrature: the integral of `f` is `sum_k weights[k] f(points[k])`.
pub struct Weighted<'a, R: Real> {
    pub points: &'a [[f64; 3]],
    pub weights: &'a [R],
}

impl<R: Real> PointSet<R> for Weighted<'_, R> {
    fn points(&self) -> usize {
        self.points.len()
    }
    fn position(&self, k: usize) -> [f64; 3] {
        self.points[k]
    }
    fn measure(&self, k: usize) -> R {
        self.weights[k]
    }
    fn distances(&self) -> Result<DistanceKernel> {
        Ok(DistanceKernel::open())
    }
}

/// The multiples of the rounding unit of the scalar the tie tolerances of the tracing are never
/// under (float64: the tolerances as entered).
const TIE_UNITS: u32 = 64;

/// Spherically symmetric neutral proatomic radial density table $\rho^0_A(r)$ for Hirshfeld partitioning.
#[derive(Clone, Debug)]
pub struct ProatomicRadial {
    pub r: Vec<f64>,
    pub density: Vec<f64>,
    pub valence_charge: f64,
    pub fallback_scale: f64,
}

impl ProatomicRadial {
    /// Evaluate $\rho^0_A(d)$ at radial distance $d \ge 0$ (Bohr).
    pub fn evaluate(&self, d: f64) -> f64 {
        let d = d.max(0.);
        if self.r.is_empty() || self.density.is_empty() {
            let s = self.fallback_scale.max(0.2);
            return (self.valence_charge / (8. * PI * s * s * s)) * (-d / s).exp();
        }
        let n = self.r.len();
        if d <= self.r[0] {
            return self.density[0].max(0.);
        }
        let last = n - 1;
        if d >= self.r[last] {
            return 0.;
        }
        let idx = self.r.partition_point(|&rk| rk <= d);
        let i0 = idx.saturating_sub(1).min(last - 1);
        let i1 = i0 + 1;
        let span = self.r[i1] - self.r[i0];
        let t = if span > 0. {
            (d - self.r[i0]) / span
        } else {
            0.
        };
        ((1. - t) * self.density[i0] + t * self.density[i1]).max(0.)
    }

    /// Free-atom radial volume $V_i^{\text{free}} = 4\pi \int_0^\infty r^5 \rho_i^0(r)\,dr$
    /// (i.e. $\int |\mathbf{r}|^3 \rho_i^0(|\mathbf{r}|)\,d^3r$).
    pub fn free_volume(&self) -> f64 {
        if self.r.is_empty() || self.density.is_empty() {
            let s = self.fallback_scale.max(0.2);
            return 60.0 * self.valence_charge * s * s * s;
        }
        let mut integral = 0.0;
        if self.r[0] > 0.0 {
            let d0 = self.density[0].max(0.0);
            integral += d0 * self.r[0].powi(6) / 6.0;
        }
        for i in 0..self.r.len().saturating_sub(1) {
            let r0 = self.r[i].max(0.0);
            let r1 = self.r[i + 1].max(0.0);
            let dr = r1 - r0;
            if dr <= 0.0 {
                continue;
            }
            let f0 = r0.powi(5) * self.density[i].max(0.0);
            let f1 = r1.powi(5) * self.density[i + 1].max(0.0);
            integral += 0.5 * (f0 + f1) * dr;
        }
        4.0 * PI * integral
    }
}

/// Atomic partial charges and electron populations from real-space density partitioning.
#[derive(Clone, Debug)]
pub struct PartialCharges {
    pub method: String,
    /// Net partial charge $Z_{\text{val}, A} - N_A$ per atom (in elementary charges $e$).
    pub charges: Vec<f64>,
    /// Total electronic population $N_A = N_A^{\text{smooth}} + \Delta Q_A$ per atom.
    pub populations: Vec<f64>,
    /// Sum of atomic electron populations $\sum_A N_A$.
    pub total_electrons: f64,
    /// Total net charge $\sum_A q_A$.
    pub net_charge: f64,
    /// Integrated grid smooth density $\int \tilde{\rho}(\mathbf{r})\,d^3r$.
    pub grid_electrons: f64,
    /// Per-atom PAW on-site augmentation charge $\Delta Q_A$ included in `populations`.
    pub augmentation: Vec<f64>,
    /// Whether the charge density was upsampled by 3D cubic spline interpolation prior to partitioning.
    pub interpolated: bool,
    /// Per-atom spin magnetic moments $m_a = N_a^\uparrow - N_a^\downarrow$ ($\mu_B$), when spin-polarized.
    pub magnetic_moments: Option<Vec<f64>>,
}

const DIST_TIE_TOL: f64 = 1e-12;
const DENSITY_TIE_TOL: f64 = 1e-12;
pub const PROATOMIC_FLOOR: f64 = 1e-30;

/// The larger of two values of the scalar (`a.max(b)` is ambiguous between the traits a generic
/// scalar carries).
fn at_least<R: Real>(a: R, b: R) -> R {
    if b > a {
        b
    } else {
        a
    }
}

/// Whether every value of the density is a number, as [`finite`] for a float64 list.
fn finite_values<R: Real>(values: &[R], name: &str) -> Result<()> {
    if values.iter().all(|v| v.is_finite_value()) {
        Ok(())
    } else {
        Err(crate::Error::Invalid(format!(
            "{name} must contain only finite values"
        )))
    }
}

/// Periodic lattice vectors (as columns) and integer image shifts covering Wigner-Seitz Voronoi cells.
pub struct DistanceKernel {
    periodic: bool,
    inv_cell: Matrix3<f64>,
    cell: Matrix3<f64>,
    shifts: Vec<Vector3<f64>>,
}

impl DistanceKernel {
    pub fn new(grid: &SpatialGrid) -> Result<Self> {
        if !grid.periodic {
            return Ok(Self::open());
        }
        let [nx, ny, nz] = grid.index.shape();
        let cell = Matrix3::from_columns(&[
            grid.step.column(0) * nx as f64,
            grid.step.column(1) * ny as f64,
            grid.step.column(2) * nz as f64,
        ]);
        let inv_cell = cell
            .try_inverse()
            .ok_or_else(|| invalid("periodic grid lattice matrix must be nonsingular"))?;
        let (reduced, _) = selling_reduce(&cell)?;
        let reduced_shifts = (-2..=2)
            .flat_map(|i| (-2..=2).flat_map(move |j| (-2..=2).map(move |k| (i, j, k))))
            .map(|(i, j, k)| reduced * Vector3::new(i as f64, j as f64, k as f64))
            .collect::<Vec<_>>();
        Ok(Self {
            periodic: true,
            inv_cell,
            cell,
            shifts: reduced_shifts,
        })
    }

    /// The plain Euclidean distances of an isolated system.
    pub fn open() -> Self {
        Self {
            periodic: false,
            inv_cell: Matrix3::identity(),
            cell: Matrix3::identity(),
            shifts: vec![Vector3::zeros()],
        }
    }

    /// Shortest Cartesian distance from `point` to `center` modulo periodic boundary conditions.
    pub fn distance(&self, point: Vector3<f64>, center: Vector3<f64>) -> f64 {
        let mut diff = point - center;
        if !self.periodic {
            return diff.norm();
        }
        let f = self.inv_cell * diff;
        let wrapped = Vector3::new(
            f[0] - f[0].round(),
            f[1] - f[1].round(),
            f[2] - f[2].round(),
        );
        diff = self.cell * wrapped;
        self.shifts
            .iter()
            .map(|s| (diff + s).norm_squared())
            .fold(f64::INFINITY, f64::min)
            .sqrt()
    }
}

fn nearest_weights(
    kernel: &DistanceKernel,
    point: Vector3<f64>,
    centers: &[Vector3<f64>],
    out: &mut [(usize, f64)],
) -> usize {
    let mut best = f64::INFINITY;
    let mut count = 0usize;
    for (a, &center) in centers.iter().enumerate() {
        let d = kernel.distance(point, center);
        if d + DIST_TIE_TOL < best {
            best = d;
            out[0] = (a, d);
            count = 1;
        } else if (d - best).abs() <= DIST_TIE_TOL {
            out[count] = (a, d);
            count += 1;
        }
    }
    count
}

fn accumulate_voronoi<R: Real>(
    grid: &SpatialGrid,
    kernel: &DistanceKernel,
    density: &[R],
    centers: &[Vector3<f64>],
) -> Vec<R> {
    let n_atoms = centers.len();
    let dv = R::constant(grid.index.dv());
    let mut pops = vec![R::ZERO; n_atoms];
    let mut scratch = vec![(0usize, 0.); n_atoms];
    for (k, &rho) in density.iter().enumerate() {
        let p = Vector3::from(grid.point(k));
        let ties = nearest_weights(kernel, p, centers, &mut scratch);
        let share = rho * dv / R::constant(ties as f64);
        for &(atom, _) in &scratch[..ties] {
            pops[atom] += share;
        }
    }
    pops
}

fn accumulate_hirshfeld<R: Real>(
    grid: &dyn PointSet<R>,
    kernel: &DistanceKernel,
    density: &[R],
    centers: &[Vector3<f64>],
    proatomic: &[ProatomicRadial],
) -> Vec<R> {
    let n_atoms = centers.len();
    let mut pops = vec![R::ZERO; n_atoms];
    let mut weights = vec![0.; n_atoms];
    let mut scratch = vec![(0usize, 0.); n_atoms];
    for (k, &rho) in density.iter().enumerate() {
        let p = Vector3::from(grid.position(k));
        let dv = grid.measure(k);
        let mut total = 0.;
        for a in 0..n_atoms {
            let d = kernel.distance(p, centers[a]);
            let w = proatomic[a].evaluate(d);
            weights[a] = w;
            total += w;
        }
        if total > PROATOMIC_FLOOR {
            let scale = rho * dv / R::constant(total);
            for a in 0..n_atoms {
                pops[a] += R::constant(weights[a]) * scale;
            }
        } else {
            let ties = nearest_weights(kernel, p, centers, &mut scratch);
            let share = rho * dv / R::constant(ties as f64);
            for &(atom, _) in &scratch[..ties] {
                pops[atom] += share;
            }
        }
    }
    pops
}

/// Convert linear index into `(ix, iy, iz)` coordinates.
#[inline]
fn to_coords(idx: usize, shape: [usize; 3]) -> [isize; 3] {
    let ny = shape[1];
    let nz = shape[2];
    let ix = idx / (ny * nz);
    let rem = idx % (ny * nz);
    let iy = rem / nz;
    let iz = rem % nz;
    [ix as isize, iy as isize, iz as isize]
}

/// Wrap or clamp 3D grid index according to periodicity.
#[inline]
fn resolve_neighbor(
    coords: [isize; 3],
    delta: [isize; 3],
    shape: [usize; 3],
    periodic: bool,
) -> Option<usize> {
    let mut out = [0usize; 3];
    for axis in 0..3 {
        let mut v = coords[axis] + delta[axis];
        let limit = shape[axis] as isize;
        if periodic {
            v = v.rem_euclid(limit);
        } else if v < 0 || v >= limit {
            return None;
        }
        out[axis] = v as usize;
    }
    Some((out[0] * shape[1] + out[1]) * shape[2] + out[2])
}

/// Build tracing density $\rho_{\text{trace}} = \max(\rho, 0) + \sum_A n^{\text{core}}_A$ so
/// PAW smooth densities with hollowed core regions (where valence bond charge exceeds the
/// pseudo-density at the nucleus) still recover nuclear attractors cleanly.
fn bader_tracing_density<R: Real>(
    grid: &SpatialGrid,
    kernel: &DistanceKernel,
    density: &[R],
    centers: &[Vector3<f64>],
) -> Vec<R> {
    let n_atoms = centers.len();
    let max_step = (0..3)
        .map(|a| grid.step.column(a).norm())
        .fold(0.0f64, f64::max);
    let mut min_nn = f64::INFINITY;
    for i in 0..n_atoms {
        for j in (i + 1)..n_atoms {
            min_nn = min_nn.min(kernel.distance(centers[i], centers[j]));
        }
    }
    if !min_nn.is_finite() {
        min_nn = 6.0;
    }
    let core_probe = (1.15 * max_step).min(0.42 * min_nn).max(0.25);
    let ring_probe = (0.48 * min_nn).max(core_probe);
    let mut center_max = vec![R::ZERO; n_atoms];
    let mut ring_max = vec![R::ZERO; n_atoms];
    let mut global_max = R::ZERO;
    for (k, &v) in density.iter().enumerate() {
        let rho = at_least(v, R::ZERO);
        if rho > global_max {
            global_max = rho;
        }
        let p = Vector3::from(grid.point(k));
        // A point probes the core of the atom it is nearest to only: the ring of an atom with a
        // close neighbor reaches into the neighbor's valence density, which an atom with a smooth
        // core would read as its own hollow (a diffuse neighbor made the hydrogen of HBr hollow).
        let mut nearest = (f64::INFINITY, 0usize);
        for a in 0..n_atoms {
            let d = kernel.distance(p, centers[a]);
            if d < nearest.0 {
                nearest = (d, a);
            }
        }
        let (d, a) = nearest;
        if n_atoms > 0 {
            if d <= core_probe && rho > center_max[a] {
                center_max[a] = rho;
            }
            if d <= ring_probe && rho > ring_max[a] {
                ring_max[a] = rho;
            }
        }
    }

    let sigma = (0.35 * max_step.max(0.4)).min(0.22 * min_nn).max(0.18);
    let gauss_cutoff = 5.0 * sigma;
    let r_exp = (0.15 * min_nn).clamp(0.32, 0.65);
    let exp_cutoff = (0.65 * min_nn).max(3.0 * r_exp);
    // A hollow core is a dip of the density at the nucleus all around it. The ring of an atom with
    // a smooth core also holds the bond direction, where the density rises toward the neighbor
    // (the hydrogen of HBr): that is a cone, not a hollow. The ring must exceed the center in at
    // least half of its shell for the atom to be hollow.
    let mut shell = vec![0usize; n_atoms];
    let mut above = vec![0usize; n_atoms];
    for (k, &v) in density.iter().enumerate() {
        let p = Vector3::from(grid.point(k));
        let mut nearest = (f64::INFINITY, 0usize);
        for a in 0..n_atoms {
            let d = kernel.distance(p, centers[a]);
            if d < nearest.0 {
                nearest = (d, a);
            }
        }
        let (d, a) = nearest;
        if n_atoms > 0 && d > core_probe && d <= ring_probe {
            shell[a] += 1;
            if at_least(v, R::ZERO) * R::constant(0.9) > center_max[a] {
                above[a] += 1;
            }
        }
    }
    let hollow: Vec<bool> = (0..n_atoms)
        .map(|a| center_max[a] < R::constant(0.9) * ring_max[a] && 2 * above[a] >= shell[a])
        .collect();

    let mut trace = density
        .iter()
        .map(|&v| at_least(v, R::ZERO))
        .collect::<Vec<_>>();
    for (k, t) in trace.iter_mut().enumerate() {
        let p = Vector3::from(grid.point(k));
        for a in 0..n_atoms {
            let d = kernel.distance(p, centers[a]);
            if hollow[a] {
                if d < exp_cutoff {
                    *t += (R::constant(20.0) * at_least(global_max, R::constant(0.05)))
                        * R::constant((-d / r_exp).exp());
                }
            } else if d < gauss_cutoff {
                // A smooth-core atom (a hydrogen) has no maximum of its own on the pseudo-density:
                // its attractor must climb above the bond slope of a neighbor, whatever its
                // augmentation charge, or its basin is empty (HBr gave the hydrogen +0.98).
                let amp = R::constant(0.5) * at_least(global_max, R::constant(0.1));
                *t += amp * R::constant((-0.5 * (d / sigma).powi(2)).exp());
            }
        }
    }
    trace
}

enum BaderStep {
    Unique(usize),
    Tied(Vec<usize>),
    Maximum,
}

/// Choose next neighbor(s) by metric-weighted steepest ascent (`(trace[n] - trace[curr]) / |step|`),
/// keeping all symmetry-tied maxima so zero-flux planes split deterministically and order-independently.
fn bader_step<R: Real>(
    idx: usize,
    shape: [usize; 3],
    periodic: bool,
    step_lengths: &[R; 27],
    trace: &[R],
) -> BaderStep {
    let coords = to_coords(idx, shape);
    let center_val = trace[idx];
    let tie_eps = raised_tolerance::<R>(DENSITY_TIE_TOL, TIE_UNITS)
        * at_least(center_val.mag(), R::constant(1e-12));
    let mut slopes: Vec<(R, usize)> = Vec::with_capacity(26);
    let mut best_slope = R::ZERO;
    for dx in -1isize..=1 {
        for dy in -1isize..=1 {
            for dz in -1isize..=1 {
                if (dx, dy, dz) == (0, 0, 0) {
                    continue;
                }
                let Some(next_idx) = resolve_neighbor(coords, [dx, dy, dz], shape, periodic) else {
                    continue;
                };
                let dv = trace[next_idx] - center_val;
                if dv > tie_eps {
                    let s_id = ((dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)) as usize;
                    let slope = dv / step_lengths[s_id];
                    if slope > best_slope {
                        best_slope = slope;
                    }
                    slopes.push((slope, next_idx));
                }
            }
        }
    }
    if slopes.is_empty() {
        return BaderStep::Maximum;
    }
    let cutoff = best_slope * (R::ONE - raised_tolerance::<R>(1e-8, TIE_UNITS));
    let tied: Vec<usize> = slopes
        .into_iter()
        .filter(|&(slope, _)| slope >= cutoff)
        .map(|(_, next_idx)| next_idx)
        .collect();
    if tied.len() == 1 {
        BaderStep::Unique(tied[0])
    } else {
        BaderStep::Tied(tied)
    }
}

fn add_voxel_weights<R: Real>(
    idx: usize,
    weight: R,
    basin: &[usize],
    tied: &[Option<Vec<usize>>],
    grid: &SpatialGrid,
    kernel: &DistanceKernel,
    centers: &[Vector3<f64>],
    scratch: &mut [(usize, f64)],
    pops: &mut [R],
    visited: &mut Vec<usize>,
) {
    let target = basin[idx];
    if target == usize::MAX - 1 {
        if visited.contains(&idx) {
            let max_point = Vector3::from(grid.point(idx));
            let ties = nearest_weights(kernel, max_point, centers, scratch);
            let share = weight / R::constant(ties as f64);
            for &(atom, _) in &scratch[..ties] {
                pops[atom] += share;
            }
            return;
        }
        visited.push(idx);
        if let Some(branches) = &tied[idx] {
            let sub_w = weight / R::constant(branches.len() as f64);
            for &b in branches {
                add_voxel_weights(
                    b, sub_w, basin, tied, grid, kernel, centers, scratch, pops, visited,
                );
            }
        }
        visited.pop();
        return;
    }
    let max_point = Vector3::from(grid.point(target));
    let ties = nearest_weights(kernel, max_point, centers, scratch);
    let share = weight / R::constant(ties as f64);
    for &(atom, _) in &scratch[..ties] {
        pops[atom] += share;
    }
}

/// The steepest-ascent labelling of every voxel: the maximum it climbs to (`usize::MAX - 1`
/// marks a symmetry-tied split) and the branches of the tied voxels.
fn bader_labels<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    kernel: &DistanceKernel,
    density: &[R],
    centers: &[Vector3<f64>],
) -> Result<(Vec<usize>, Vec<Option<Vec<usize>>>)> {
    const TIED_MARKER: usize = usize::MAX - 1;
    let shape = grid.index.shape();
    let n_pts = density.len();
    let _work = ctx.reserve(product(&[n_pts, 32])?)?;
    let trace = bader_tracing_density(grid, kernel, density, centers);
    let mut step_lengths = [R::ONE; 27];
    for dx in -1isize..=1 {
        for dy in -1isize..=1 {
            for dz in -1isize..=1 {
                if (dx, dy, dz) != (0, 0, 0) {
                    let v = grid.step * Vector3::new(dx as f64, dy as f64, dz as f64);
                    let id = ((dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)) as usize;
                    step_lengths[id] = R::constant(v.norm().max(1e-12));
                }
            }
        }
    }
    // `basin[idx]` holds resolved maximum voxel index (`usize::MAX` = unassigned, `TIED_MARKER` = tied split).
    let mut basin = vec![usize::MAX; n_pts];
    let mut tied: Vec<Option<Vec<usize>>> = vec![None; n_pts];
    let mut path = Vec::with_capacity(64);
    for start in 0..n_pts {
        if basin[start] != usize::MAX {
            continue;
        }
        path.clear();
        let mut curr = start;
        let root = loop {
            if basin[curr] != usize::MAX {
                break basin[curr];
            }
            path.push(curr);
            match bader_step(curr, shape, grid.periodic, &step_lengths, &trace) {
                BaderStep::Unique(next) if !path.contains(&next) => curr = next,
                BaderStep::Tied(branches) => {
                    tied[curr] = Some(branches);
                    basin[curr] = TIED_MARKER;
                    break TIED_MARKER;
                }
                _ => break curr,
            }
        };
        for &node in &path {
            if basin[node] == usize::MAX {
                basin[node] = root;
                if root == TIED_MARKER && tied[node].is_none() {
                    // Forward to `curr` (already resolved to `TIED_MARKER`).
                    if node != curr {
                        tied[node] = Some(vec![curr]);
                    }
                }
            }
        }
    }
    Ok((basin, tied))
}

fn accumulate_bader<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    kernel: &DistanceKernel,
    density: &[R],
    centers: &[Vector3<f64>],
) -> Result<Vec<R>> {
    let n_atoms = centers.len();
    let (basin, tied) = bader_labels(ctx, grid, kernel, density, centers)?;
    // Map each resolved basin (or symmetrically split saddle branch) to atom populations.
    let dv = R::constant(grid.index.dv());
    let mut pops = vec![R::ZERO; n_atoms];
    let mut scratch = vec![(0usize, 0.); n_atoms];
    let mut visited = Vec::with_capacity(16);
    for (k, &rho) in density.iter().enumerate() {
        visited.clear();
        add_voxel_weights(
            k,
            rho * dv,
            &basin,
            &tied,
            grid,
            kernel,
            centers,
            &mut scratch,
            &mut pops,
            &mut visited,
        );
    }
    Ok(pops)
}

/// The Bader basins of a density on a grid: the share of every atom in each voxel, for a caller
/// that integrates the density on another set of points (an atom-centered grid) and needs the
/// basin of each point.
pub struct BaderBasins {
    shares: Vec<Vec<(usize, f64)>>,
    inverse: Matrix3<f64>,
    origin: Vector3<f64>,
    shape: [usize; 3],
    periodic: bool,
}

impl BaderBasins {
    /// The shares (`atom`, fraction) of the voxel nearest to `point`.
    pub fn at(&self, point: [f64; 3]) -> &[(usize, f64)] {
        let f = self.inverse * (Vector3::from(point) - self.origin);
        let mut index = [0usize; 3];
        for axis in 0..3 {
            let limit = self.shape[axis] as isize;
            let mut v = f[axis].round() as isize;
            if self.periodic {
                v = v.rem_euclid(limit);
            } else {
                v = v.clamp(0, limit - 1);
            }
            index[axis] = v as usize;
        }
        &self.shares[(index[0] * self.shape[1] + index[1]) * self.shape[2] + index[2]]
    }
}

/// The basins of `density` (the steepest-ascent labelling of the populations) on `grid`.
pub fn bader_basins<R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    density: &[R],
    positions: &[[f64; 3]],
) -> Result<BaderBasins> {
    let kernel = DistanceKernel::new(grid)?;
    let centers: Vec<Vector3<f64>> = positions.iter().map(|&p| Vector3::from(p)).collect();
    let (basin, tied) = bader_labels(ctx, grid, &kernel, density, &centers)?;
    let n_atoms = centers.len();
    let mut scratch = vec![(0usize, 0.); n_atoms];
    let mut visited = Vec::with_capacity(16);
    let mut shares = Vec::with_capacity(density.len());
    let mut pops = vec![0.0f64; n_atoms];
    for k in 0..density.len() {
        visited.clear();
        pops.iter_mut().for_each(|p| *p = 0.);
        add_voxel_weights(
            k,
            1.0f64,
            &basin,
            &tied,
            grid,
            &kernel,
            &centers,
            &mut scratch,
            &mut pops,
            &mut visited,
        );
        shares.push(
            pops.iter()
                .enumerate()
                .filter(|(_, &w)| w > 0.)
                .map(|(a, &w)| (a, w))
                .collect(),
        );
    }
    let step = grid.step;
    let inverse = step
        .try_inverse()
        .ok_or_else(|| invalid("the grid step matrix is singular"))?;
    Ok(BaderBasins {
        shares,
        inverse,
        origin: Vector3::from(grid.point(0)),
        shape: grid.index.shape(),
        periodic: grid.periodic,
    })
}

struct SplineScratch<R> {
    rhs: Vec<R>,
    upper: Vec<R>,
    z: Vec<R>,
    q: Vec<R>,
    second: Vec<R>,
}

impl<R: Real> SplineScratch<R> {
    fn ensure(&mut self, n: usize) {
        if self.rhs.len() < n {
            self.rhs.resize(n, R::ZERO);
            self.upper.resize(n, R::ZERO);
            self.z.resize(n, R::ZERO);
            self.q.resize(n, R::ZERO);
            self.second.resize(n, R::ZERO);
        }
    }
}

/// Natural ($M_0 = M_{n-1} = 0$) cubic spline second derivatives on unit-spaced knots.
fn natural_cubic_second_derivatives<R: Real>(y: &[R], s: &mut SplineScratch<R>) {
    let n = y.len();
    s.ensure(n);
    s.second[0] = R::ZERO;
    s.second[n - 1] = R::ZERO;
    if n < 4 {
        for i in 1..n - 1 {
            s.second[i] = R::ZERO;
        }
        return;
    }
    // Interior system m_{i-1} + 4 m_i + m_{i+1} = 6 (y_{i-1} - 2 y_i + y_{i+1}) for i = 1..n-1.
    for i in 1..n - 1 {
        s.rhs[i] = R::constant(6.) * (y[i - 1] - R::constant(2.) * y[i] + y[i + 1]);
    }
    s.upper[1] = R::constant(0.25);
    s.z[1] = R::constant(0.25) * s.rhs[1];
    for i in 2..n - 1 {
        let inv = R::ONE / (R::constant(4.) - s.upper[i - 1]);
        s.upper[i] = inv;
        s.z[i] = (s.rhs[i] - s.z[i - 1]) * inv;
    }
    s.second[n - 2] = s.z[n - 2];
    for i in (1..n - 2).rev() {
        s.second[i] = s.z[i] - s.upper[i] * s.second[i + 1];
    }
}

/// Cyclic tridiagonal cubic spline second derivatives on unit-spaced periodic knots ($n \ge 3$).
fn periodic_cubic_second_derivatives<R: Real>(y: &[R], s: &mut SplineScratch<R>) {
    let n = y.len();
    s.ensure(n);
    for i in 0..n {
        let prev = if i == 0 { n - 1 } else { i - 1 };
        let next = if i + 1 == n { 0 } else { i + 1 };
        s.rhs[i] = R::constant(6.) * (y[prev] - R::constant(2.) * y[i] + y[next]);
    }
    // Solve A m = rhs where A = B + u v^T with gamma = -2:
    // u = [-2, 0, ..., 0, 1]^T, v = [1, 0, ..., 0, -0.5]^T => B_diag = [6, 4, ..., 4, 4.5].
    let four = R::constant(4.);
    let gamma = R::constant(-2.0);
    s.upper[0] = R::ONE / (four - gamma);
    s.z[0] = s.rhs[0] / (four - gamma);
    s.q[0] = gamma / (four - gamma);
    for i in 1..n - 1 {
        let inv = R::ONE / (four - s.upper[i - 1]);
        s.upper[i] = inv;
        s.z[i] = (s.rhs[i] - s.z[i - 1]) * inv;
        let u_i = R::ZERO;
        s.q[i] = (u_i - s.q[i - 1]) * inv;
    }
    let last_diag = four - R::ONE / gamma;
    let inv_last = R::ONE / (last_diag - s.upper[n - 2]);
    s.z[n - 1] = (s.rhs[n - 1] - s.z[n - 2]) * inv_last;
    s.q[n - 1] = (R::ONE - s.q[n - 2]) * inv_last;
    for i in (0..n - 1).rev() {
        let (z_next, q_next) = (s.z[i + 1], s.q[i + 1]);
        s.z[i] -= s.upper[i] * z_next;
        s.q[i] -= s.upper[i] * q_next;
    }
    let factor = (s.z[0] + s.z[n - 1] / gamma) / (R::ONE + s.q[0] + s.q[n - 1] / gamma);
    for i in 0..n {
        s.second[i] = s.z[i] - factor * s.q[i];
    }
}

fn upsample_line_and_scatter<R: Real>(
    line: &[R],
    periodic: bool,
    scratch: &mut SplineScratch<R>,
    out_stride: usize,
    out_offset: usize,
    out: &mut [R],
) {
    let n = line.len();
    if n <= 1 {
        out[out_offset] = line[0];
        return;
    }
    let use_cubic = if periodic { n >= 3 } else { n >= 4 };
    if use_cubic {
        if periodic {
            periodic_cubic_second_derivatives(line, scratch);
        } else {
            natural_cubic_second_derivatives(line, scratch);
        }
    }
    let intervals = if periodic { n } else { n - 1 };
    for k in 0..intervals {
        let next = if k + 1 == n { 0 } else { k + 1 };
        out[out_offset + (2 * k) * out_stride] = line[k];
        let mid = R::constant(0.5) * (line[k] + line[next])
            - if use_cubic {
                (scratch.second[k] + scratch.second[next]) / R::constant(16.)
            } else {
                R::ZERO
            };
        out[out_offset + (2 * k + 1) * out_stride] = mid;
    }
    if !periodic {
        out[out_offset + (2 * (n - 1)) * out_stride] = line[n - 1];
    }
}

fn upsample_last_axis_and_rotate<R: Real>(
    src: &[R],
    shape: [usize; 3],
    periodic: bool,
    scratch: &mut SplineScratch<R>,
) -> (Vec<R>, [usize; 3]) {
    let [d0, d1, d2] = shape;
    let f2 = if d2 <= 1 {
        d2
    } else if periodic {
        2 * d2
    } else {
        2 * d2 - 1
    };
    let mut dst = vec![R::ZERO; d0 * d1 * f2];
    // Upsample contiguous lines along axis 2, scattering directly to rotated shape [f2, d0, d1].
    let stride_rotated = d0 * d1;
    for i0 in 0..d0 {
        for i1 in 0..d1 {
            let src_start = (i0 * d1 + i1) * d2;
            let dst_offset = i0 * d1 + i1;
            upsample_line_and_scatter(
                &src[src_start..src_start + d2],
                periodic,
                scratch,
                stride_rotated,
                dst_offset,
                &mut dst,
            );
        }
    }
    (dst, [f2, d0, d1])
}

/// Upsample a 3D electron density by factor 2 along each grid axis using separable C^2 cubic splines.
fn refine_density_cubic_spline<R: Real + Sum>(
    ctx: &Context,
    grid: &SpatialGrid,
    density: &[R],
) -> Result<(SpatialGrid, Vec<R>)> {
    let orig_shape = grid.index.shape();
    let fine_shape = orig_shape.map(|n| {
        if n <= 1 {
            n
        } else if grid.periodic {
            2 * n
        } else {
            2 * n - 1
        }
    });
    let fine_pts = product(&fine_shape)?;
    let _budget = ctx.reserve(
        fine_pts
            .checked_mul(std::mem::size_of::<R>())
            .ok_or(crate::Error::Overflow)?,
    )?;
    let mut scratch = SplineScratch {
        rhs: Vec::new(),
        upper: Vec::new(),
        z: Vec::new(),
        q: Vec::new(),
        second: Vec::new(),
    };
    let (p1, s1) = upsample_last_axis_and_rotate(density, orig_shape, grid.periodic, &mut scratch);
    let (p2, s2) = upsample_last_axis_and_rotate(&p1, s1, grid.periodic, &mut scratch);
    drop(p1);
    let (mut fine_rho, final_shape) =
        upsample_last_axis_and_rotate(&p2, s2, grid.periodic, &mut scratch);
    drop(p2);
    debug_assert_eq!(final_shape, fine_shape);

    let mut step_arr = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            let factor = if orig_shape[c] > 1 { 0.5 } else { 1.0 };
            step_arr[3 * r + c] = factor * grid.step[(r, c)];
        }
    }
    let fine_grid = SpatialGrid::new(final_shape, grid.origin, step_arr, grid.periodic)?;

    // Preserve exact grid-integrated smooth electron count after finite-domain spline interpolation.
    if !grid.periodic {
        let q_coarse: R = density.iter().copied().sum::<R>() * R::constant(grid.index.dv());
        let q_fine: R = fine_rho.iter().copied().sum::<R>() * R::constant(fine_grid.index.dv());
        if q_fine.mag() > raised_tolerance::<R>(1e-12, TIE_UNITS)
            && (q_fine - q_coarse).mag() > raised_tolerance::<R>(1e-14, TIE_UNITS)
        {
            let scale = q_coarse / q_fine;
            for v in &mut fine_rho {
                *v *= scale;
            }
        }
    }
    Ok((fine_grid, fine_rho))
}

/// Partition real-space electron density `density` on `grid` among atoms at `positions`
/// using `"bader"`, `"hirshfeld"`, or `"voronoi"`, adding per-atom PAW `augmentation`.
/// When `interpolate` is `true`, refines the grid density via separable 3D cubic splines first.
/// Atomic positions, valence charges, PAW augmentation charges, and optional proatomic profiles.
#[derive(Clone, Copy)]
pub struct AtomicChargeInputs<'a> {
    pub positions: &'a [[f64; 3]],
    pub valence_charges: &'a [f64],
    pub augmentation: &'a [f64],
    pub proatomic: Option<&'a [ProatomicRadial]>,
}

pub fn compute_partial_charges<R: Real + Sum>(
    ctx: &Context,
    method: &str,
    grid: &SpatialGrid,
    density: &[R],
    atoms: AtomicChargeInputs<'_>,
    interpolate: bool,
) -> Result<PartialCharges> {
    let AtomicChargeInputs {
        positions,
        valence_charges,
        augmentation,
        proatomic,
    } = atoms;
    let method_lc = method.to_ascii_lowercase();
    if !matches!(method_lc.as_str(), "bader" | "hirshfeld" | "voronoi") {
        return Err(invalid(format!(
            "partial charge method must be 'bader', 'hirshfeld', or 'voronoi', got {method:?}"
        )));
    }
    let n_pts = grid.index.points();
    if density.len() != n_pts {
        return Err(invalid(format!(
            "density length ({}) must match grid points ({n_pts})",
            density.len()
        )));
    }
    let n_atoms = positions.len();
    if n_atoms == 0 || valence_charges.len() != n_atoms || augmentation.len() != n_atoms {
        return Err(invalid(
            "positions, valence_charges, and augmentation must be nonempty and match atom count",
        ));
    }
    finite_values(density, "electron density")?;
    finite(valence_charges, "valence charges")?;
    finite(augmentation, "PAW augmentation charges")?;
    for p in positions {
        finite(p, "atom position")?;
    }
    if let Some(pro) = proatomic {
        if pro.len() != n_atoms {
            return Err(invalid("proatomic densities must match atom count"));
        }
    }
    let refined = if interpolate {
        Some(refine_density_cubic_spline(ctx, grid, density)?)
    } else {
        None
    };
    let (work_grid, work_density): (&SpatialGrid, &[R]) = match &refined {
        Some((fg, fd)) => (fg, fd.as_slice()),
        None => (grid, density),
    };
    let centers: Vec<Vector3<f64>> = positions.iter().map(|&p| Vector3::from(p)).collect();
    let kernel = DistanceKernel::new(work_grid)?;
    let default_pro;
    let smooth_pops = match method_lc.as_str() {
        "voronoi" => accumulate_voronoi(work_grid, &kernel, work_density, &centers),
        "hirshfeld" => {
            let pro = match proatomic {
                Some(p) => p,
                None => {
                    default_pro = valence_charges
                        .iter()
                        .map(|&q| ProatomicRadial {
                            r: Vec::new(),
                            density: Vec::new(),
                            valence_charge: q,
                            fallback_scale: 0.75,
                        })
                        .collect::<Vec<_>>();
                    &default_pro
                }
            };
            accumulate_hirshfeld(work_grid, &kernel, work_density, &centers, pro)
        }
        _ => accumulate_bader(ctx, work_grid, &kernel, work_density, &centers)?,
    };
    let populations: Vec<f64> = smooth_pops
        .into_iter()
        .zip(augmentation)
        .map(|(s, &aug)| s.report() + aug)
        .collect();
    let charges: Vec<f64> = valence_charges
        .iter()
        .zip(&populations)
        .map(|(&z, &pop)| z - pop)
        .collect();
    let grid_electrons =
        (work_density.iter().copied().sum::<R>() * R::constant(work_grid.index.dv())).report();
    let total_electrons = populations.iter().sum();
    let net_charge = charges.iter().sum();
    Ok(PartialCharges {
        method: method_lc,
        charges,
        populations,
        total_electrons,
        net_charge,
        grid_electrons,
        augmentation: augmentation.to_vec(),
        interpolated: interpolate,
        magnetic_moments: None,
    })
}

/// Partition spin-density components (`[m_z]` for collinear or `[m_x, m_y, m_z]` for spinor)
/// into per-atom scalar magnetic moments using Hirshfeld proatomic weights plus PAW on-site
/// spin augmentation moments.
pub fn compute_magnetic_moments<R: Real + Sum>(
    grid: &dyn PointSet<R>,
    spin_densities: &[&[R]],
    positions: &[[f64; 3]],
    augmentation: &[Vec<f64>],
    proatomic: &[ProatomicRadial],
) -> Result<Vec<f64>> {
    let n_atoms = positions.len();
    if n_atoms == 0 {
        return Err(invalid("positions must be nonempty"));
    }
    if spin_densities.is_empty() {
        return Ok(vec![0.0; n_atoms]);
    }
    if proatomic.len() != n_atoms || augmentation.len() != spin_densities.len() {
        return Err(invalid(
            "proatomic densities and augmentation must match atom and spin-component counts",
        ));
    }
    let n_pts = grid.points();
    for &s in spin_densities {
        if s.len() != n_pts {
            return Err(invalid("spin density length must match grid points"));
        }
        finite_values(s, "spin density")?;
    }
    for p in positions {
        finite(p, "atom position")?;
    }
    let centers: Vec<Vector3<f64>> = positions.iter().map(|&p| Vector3::from(p)).collect();
    let kernel = grid.distances()?;
    let mut comp_moments: Vec<Vec<R>> = Vec::with_capacity(spin_densities.len());
    for (s, aug) in spin_densities.iter().zip(augmentation) {
        if aug.len() != n_atoms {
            return Err(invalid(
                "PAW spin augmentation length must match atom count",
            ));
        }
        finite(aug, "PAW spin augmentation")?;
        let mut pops = accumulate_hirshfeld(grid, &kernel, s, &centers, proatomic);
        for (p, &a) in pops.iter_mut().zip(aug) {
            *p += R::constant(a);
        }
        comp_moments.push(pops);
    }
    if comp_moments.len() == 1 {
        return Ok(comp_moments
            .remove(0)
            .into_iter()
            .map(|p| p.report())
            .collect());
    }
    if comp_moments.len() != 3 {
        return Err(invalid(
            "spinor magnetic moments require 3 Pauli components",
        ));
    }
    Ok(project_moments(&comp_moments))
}

/// One signed moment per atom from the Cartesian spin components `comp_moments[c][atom]` of a
/// noncollinear state: the projection on the total moment (on the largest atomic one when the
/// total vanishes), zeros when every atom's vanishes.
pub fn project_moments<R: Real + Sum>(comp_moments: &[Vec<R>]) -> Vec<f64> {
    let n_atoms = comp_moments[0].len();
    let negligible = raised_tolerance::<R>(1e-10, TIE_UNITS);
    let total = [
        comp_moments[0].iter().copied().sum::<R>(),
        comp_moments[1].iter().copied().sum::<R>(),
        comp_moments[2].iter().copied().sum::<R>(),
    ];
    let total_norm = (total[0] * total[0] + total[1] * total[1] + total[2] * total[2]).root();
    let axis = if total_norm > negligible {
        [
            total[0] / total_norm,
            total[1] / total_norm,
            total[2] / total_norm,
        ]
    } else {
        let mut best_norm = R::ZERO;
        let mut best_vec = [R::ZERO; 3];
        for a in 0..n_atoms {
            let v = [comp_moments[0][a], comp_moments[1][a], comp_moments[2][a]];
            let nrm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).root();
            if nrm > best_norm {
                best_norm = nrm;
                best_vec = v;
            }
        }
        if best_norm <= negligible {
            return vec![0.0; n_atoms];
        }
        [
            best_vec[0] / best_norm,
            best_vec[1] / best_norm,
            best_vec[2] / best_norm,
        ]
    };
    (0..n_atoms)
        .map(|a| {
            (comp_moments[0][a] * axis[0]
                + comp_moments[1][a] * axis[1]
                + comp_moments[2][a] * axis[2])
                .report()
        })
        .collect()
}

/// Compute Hirshfeld effective-to-free atomic volume ratios
/// $v_i = V_i^{\text{AIM}} / V_i^{\text{free}}$ on `grid` from smooth electron `density`:
/// $$V_i^{\text{AIM}} = \int r_i^3 w_i(\mathbf{r}) \rho(\mathbf{r})\,d^3r, \qquad
///   w_i(\mathbf{r}) = \frac{\rho_i^0(r_i)}{\sum_j \rho_j^0(r_j)}.$$
pub fn compute_hirshfeld_volume_ratios<R: Real>(
    grid: &dyn PointSet<R>,
    density: &[R],
    positions: &[[f64; 3]],
    proatomic: &[ProatomicRadial],
) -> Result<Vec<f64>> {
    let n_pts = grid.points();
    if density.len() != n_pts {
        return Err(invalid(format!(
            "density length ({}) must match grid points ({n_pts})",
            density.len()
        )));
    }
    let n_atoms = positions.len();
    if n_atoms == 0 || proatomic.len() != n_atoms {
        return Err(invalid(
            "positions and proatomic densities must be nonempty and match atom count",
        ));
    }
    finite_values(density, "electron density")?;
    for p in positions {
        finite(p, "atom position")?;
    }
    let centers: Vec<Vector3<f64>> = positions.iter().map(|&p| Vector3::from(p)).collect();
    let kernel = grid.distances()?;
    let mut aim_volumes = vec![R::ZERO; n_atoms];
    let mut dists = vec![0.0f64; n_atoms];
    let mut weights = vec![0.0f64; n_atoms];
    let mut scratch = vec![(0usize, 0.0f64); n_atoms];

    for (k, &rho) in density.iter().enumerate() {
        let p = Vector3::from(grid.position(k));
        let dv = grid.measure(k);
        let mut total = 0.0;
        for a in 0..n_atoms {
            let d = kernel.distance(p, centers[a]);
            dists[a] = d;
            let w = proatomic[a].evaluate(d);
            weights[a] = w;
            total += w;
        }
        if total > PROATOMIC_FLOOR {
            let scale = rho * dv / R::constant(total);
            for a in 0..n_atoms {
                let d = dists[a];
                aim_volumes[a] += R::constant(d * d * d * weights[a]) * scale;
            }
        } else {
            let ties = nearest_weights(&kernel, p, &centers, &mut scratch);
            let share = rho * dv / R::constant(ties as f64);
            for &(atom, d) in &scratch[..ties] {
                aim_volumes[atom] += R::constant(d * d * d) * share;
            }
        }
    }

    let mut ratios = Vec::with_capacity(n_atoms);
    for (a, pro) in proatomic.iter().enumerate() {
        let v_free = pro.free_volume();
        if !v_free.is_finite() || v_free <= 0.0 {
            return Err(invalid(format!(
                "free-atom Hirshfeld volume must be finite and positive for atom {a}, got {v_free}"
            )));
        }
        ratios.push((aim_volumes[a] / R::constant(v_free)).report());
    }
    Ok(ratios)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_and_natural_cubic_splines_reproduce_polynomials_and_conserve_periodic_integral() {
        let y_periodic: Vec<f64> = (0..16)
            .map(|k| {
                let x = 2.0 * PI * (k as f64) / 16.0;
                2.5 + 1.2 * x.cos() - 0.6 * (2.0 * x).sin()
            })
            .collect();
        let mut s = SplineScratch {
            rhs: Vec::new(),
            upper: Vec::new(),
            z: Vec::new(),
            q: Vec::new(),
            second: Vec::new(),
        };
        periodic_cubic_second_derivatives(&y_periodic, &mut s);
        for i in 0..16 {
            let prev = if i == 0 { 15 } else { i - 1 };
            let next = (i + 1) % 16;
            let residual = s.second[prev] + 4.0 * s.second[i] + s.second[next] - s.rhs[i];
            assert!(residual.abs() < 1e-13, "i={i}: residual={residual}");
        }
        let mut out = vec![0.0; 32];
        upsample_line_and_scatter(&y_periodic, true, &mut s, 1, 0, &mut out);
        assert!((out.iter().sum::<f64>() * 0.5 - y_periodic.iter().sum::<f64>()).abs() < 1e-12);

        // Linear ramp x -> natural cubic spline reproduces all midpoints identically.
        let y_lin: Vec<f64> = (0..10).map(|k| 1.5 + 0.7 * (k as f64)).collect();
        let mut out_lin = vec![0.0; 19];
        upsample_line_and_scatter(&y_lin, false, &mut s, 1, 0, &mut out_lin);
        for k in 0..19 {
            let expected = 1.5 + 0.7 * (0.5 * k as f64);
            assert!((out_lin[k] - expected).abs() < 1e-13);
        }
    }

    #[test]
    fn hirshfeld_volume_ratios_recover_free_atom_and_compressive_trends() {
        // Isolated atom on a molecular box: promolecule density reproduces v_i -> 1.0.
        let n = 37usize;
        let h = 0.45;
        let origin = [-0.5 * (n - 1) as f64 * h; 3];
        let step = [h, 0.0, 0.0, 0.0, h, 0.0, 0.0, 0.0, h];
        let grid = SpatialGrid::new([n, n, n], origin, step, false).unwrap();
        let pro = ProatomicRadial {
            r: Vec::new(),
            density: Vec::new(),
            valence_charge: 4.0,
            fallback_scale: 0.5,
        };
        let centers = [[0.0, 0.0, 0.0]];
        let density: Vec<f64> = (0..grid.index.points())
            .map(|k| {
                let p = grid.point(k);
                let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                pro.evaluate(d)
            })
            .collect();
        let ratios =
            compute_hirshfeld_volume_ratios(&grid, &density, &centers, std::slice::from_ref(&pro))
                .unwrap();
        assert_eq!(ratios.len(), 1);
        assert!(ratios[0] > 0.0);
        assert!(
            (ratios[0] - 1.0).abs() < 5e-3,
            "isolated free atom ratio = {} (expected ~1.0)",
            ratios[0]
        );

        // Heteronuclear dimer: charge transfer from atom 0 (cationic) to atom 1 (anionic)
        // contracts v_0 < 1 and expands v_1 > 1.
        let pos = [[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]];
        let pros = [pro.clone(), pro.clone()];
        let polar_density: Vec<f64> = (0..grid.index.points())
            .map(|k| {
                let p = grid.point(k);
                let d0 = ((p[0] - pos[0][0]).powi(2) + p[1] * p[1] + p[2] * p[2]).sqrt();
                let d1 = ((p[0] - pos[1][0]).powi(2) + p[1] * p[1] + p[2] * p[2]).sqrt();
                0.8 * pro.evaluate(d0) + 1.2 * pro.evaluate(d1)
            })
            .collect();
        let dimer_ratios =
            compute_hirshfeld_volume_ratios(&grid, &polar_density, &pos, &pros).unwrap();
        assert!(dimer_ratios[0] < 1.0, "cationic site: {}", dimer_ratios[0]);
        assert!(dimer_ratios[1] > 1.0, "anionic site: {}", dimer_ratios[1]);

        // Periodic crystal: compressed cell yields smaller v_i than expanded cell.
        let make_crystal = |a: f64| {
            let np = 16usize;
            let dh = a / np as f64;
            let cgrid = SpatialGrid::new(
                [np, np, np],
                [0.0, 0.0, 0.0],
                [dh, 0.0, 0.0, 0.0, dh, 0.0, 0.0, 0.0, dh],
                true,
            )
            .unwrap();
            let k = DistanceKernel::new(&cgrid).unwrap();
            let c = Vector3::new(0.5 * a, 0.5 * a, 0.5 * a);
            let rho: Vec<f64> = (0..cgrid.index.points())
                .map(|idx| pro.evaluate(k.distance(Vector3::from(cgrid.point(idx)), c)))
                .collect();
            let r = compute_hirshfeld_volume_ratios(
                &cgrid,
                &rho,
                &[[0.5 * a, 0.5 * a, 0.5 * a]],
                std::slice::from_ref(&pro),
            )
            .unwrap();
            r[0]
        };
        let v_compressed = make_crystal(4.0);
        let v_expanded = make_crystal(10.0);
        assert!(v_compressed > 0.0 && v_expanded > 0.0);
        assert!(
            v_compressed < v_expanded,
            "compressed={v_compressed} should be < expanded={v_expanded}"
        );
    }
}
