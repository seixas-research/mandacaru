//! The quadrature of a local functional of the density that has a jump or a kink at given
//! densities (the finite-size exchange-correlation of KZK): every radial ray of every atom is cut
//! where the density crosses one of them and each piece gets its own Gauss rule, so that the
//! integrand is smooth on every piece. A ray that crosses nothing keeps the nodes of the crystal
//! grid. The angular rule is turned into the frame of the cell, so that a rigidly rotated
//! crystal carries the quadrature with it.
//!
//! The geometry of the nodes is that of the crystal grid; the densities and weights are in `R`.
use super::super::{
    bloch::BlochTable,
    grid::{rule_blocks, PeriodicGrid},
    lattice::Cell,
};
use crate::atom_centered::{angular::Sphere, grid::Level, radial::Radial};
use crate::real::MolecularReal;
use mandacaru_math::{radial::gauss_legendre, Context, Result};
use mandacaru_periodic::finite_size::{lit, two_body, FiniteReal};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Points at which the basis is evaluated at once.
const CHUNK: usize = 8192;
/// Halvings of a bracket of the radial angle that holds a crossing.
const HALVINGS: usize = 30;

pub struct DensityQuadrature<R: MolecularReal> {
    pub(super) table: BlochTable<R>,
    /// The orbitals in the basis, `functions x orbitals`.
    pub(super) coefficients: DMatrix<Complex<R>>,
    pub(super) cell: Cell,
    /// The atoms of the cell, then their periodic images.
    pub(super) images: Vec<[f64; 3]>,
    pub(super) levels: Vec<Level>,
    pub(super) sphere: Sphere,
}

/// A crossing of the density `threshold` between the radial angles `low` and `high` of the ray
/// along `direction`; `above` says whether the density at `low` exceeds it.
struct Bracket<R> {
    direction: usize,
    low: f64,
    high: f64,
    threshold: R,
    above: bool,
}

impl<R: MolecularReal + FiniteReal> DensityQuadrature<R> {
    /// The density of the one-body matrix `one` over the orbitals at `points`.
    fn density_at(&self, ctx: &Context, one: &[R], points: &[[f64; 3]]) -> Result<Vec<R>> {
        let m = self.coefficients.ncols();
        let mut density = Vec::with_capacity(points.len());
        for chunk in points.chunks(CHUNK) {
            let grid = PeriodicGrid {
                cell: self.cell.clone(),
                rules: vec![],
                sphere: Sphere::single(vec![], vec![]),
                images: vec![],
                image_of: vec![],
                image_numbers: vec![],
                partition: mandacaru_basis::PartitionKind::Ssf,
                delley_cutoff: 7.0,
                points: chunk.to_vec(),
                weight: vec![],
                share: vec![],
                owner: vec![],
                node: vec![],
                direction: vec![],
            };
            let bloch = self.table.values_at(ctx, &grid, 0)?;
            let (re, im) = bloch.value.bands(&self.coefficients);
            let n = chunk.len();
            let mut orbitals = Vec::with_capacity(m * n);
            for p in 0..m {
                orbitals.extend((0..n).map(|g| Complex::new(re[(g, p)], im[(g, p)])));
            }
            density.extend(two_body::orbital_density(&orbitals, n, one, m));
        }
        Ok(density)
    }

    /// `(densities, weights)` of the nodes of the integral over the supercell of a function of
    /// the density of `one` that is smooth between the densities `thresholds`.
    pub fn split(&self, ctx: &Context, one: &[R], thresholds: &[R]) -> Result<(Vec<R>, Vec<R>)> {
        let (mut points, mut weights) = (vec![], vec![]);
        let directions = self.sphere.weight.len();
        for (a, level) in self.levels.iter().enumerate() {
            let center = self.images[a];
            let radial = Radial::new(level.radial, level.scale)?;
            let n = radial.len();
            let at = |direction: usize, r: f64| -> [f64; 3] {
                let u = self.sphere.direction[direction];
                std::array::from_fn(|k| center[k] + r * u[k])
            };
            let samples: Vec<[f64; 3]> = radial
                .r
                .iter()
                .flat_map(|&r| (0..directions).map(move |d| at(d, r)))
                .collect();
            let values = self.density_at(ctx, one, &samples)?;
            let mut brackets = vec![];
            for d in 0..directions {
                for k in 0..n - 1 {
                    let (low, high) =
                        (values[k * directions + d], values[(k + 1) * directions + d]);
                    for &threshold in thresholds {
                        if (low > threshold) != (high > threshold) {
                            brackets.push(Bracket {
                                direction: d,
                                low: (k + 1) as f64 * radial.step,
                                high: (k + 2) as f64 * radial.step,
                                threshold,
                                above: low > threshold,
                            });
                        }
                    }
                }
            }
            for _ in 0..HALVINGS {
                let middle: Vec<[f64; 3]> = brackets
                    .iter()
                    .map(|b| {
                        at(
                            b.direction,
                            Radial::map(0.5 * (b.low + b.high), level.scale).0,
                        )
                    })
                    .collect();
                let values = self.density_at(ctx, one, &middle)?;
                for (b, value) in brackets.iter_mut().zip(values) {
                    let t = 0.5 * (b.low + b.high);
                    if (value > b.threshold) == b.above {
                        b.low = t;
                    } else {
                        b.high = t;
                    }
                }
            }
            let mut cuts: Vec<Vec<f64>> = vec![vec![]; directions];
            for b in &brackets {
                cuts[b.direction].push(0.5 * (b.low + b.high));
            }
            // The rays nothing crosses keep the nodes of the grid.
            let table = rule_blocks(center, &radial, &self.sphere, &self.images, a);
            for (k, block) in table.iter().enumerate() {
                for &(d, share, _) in block {
                    if cuts[d].is_empty() {
                        points.push(at(d, radial.r[k]));
                        weights.push(lit::<R>(radial.weight[k] * self.sphere.weight[d] * share));
                    }
                }
            }
            let gauss = gauss_legendre(n)?;
            let end = n as f64 * radial.step;
            for (d, cuts) in cuts.iter_mut().enumerate() {
                if cuts.is_empty() {
                    continue;
                }
                cuts.sort_by(f64::total_cmp);
                let mut ray = Radial {
                    r: vec![],
                    drdt: vec![],
                    step: radial.step,
                    weight: vec![],
                };
                let mut low = 0.;
                for &high in cuts.iter().chain([&end]) {
                    let (middle, half) = (0.5 * (low + high), 0.5 * (high - low));
                    for &(x, w) in &gauss {
                        let (r, slope) = Radial::map_with_rule(
                            level.radial_grid,
                            middle + half * x,
                            level.scale,
                        );
                        ray.r.push(r);
                        ray.drdt.push(slope);
                        ray.weight.push(half * w * r * r * slope);
                    }
                    low = high;
                }
                let one_direction =
                    Sphere::single(vec![self.sphere.direction[d]], vec![self.sphere.weight[d]]);
                let table = rule_blocks(center, &ray, &one_direction, &self.images, a);
                for (k, block) in table.iter().enumerate() {
                    if let Some(&(_, share, _)) = block.first() {
                        points.push(at(d, ray.r[k]));
                        weights.push(lit::<R>(ray.weight[k] * self.sphere.weight[d] * share));
                    }
                }
            }
        }
        let density = self.density_at(ctx, one, &points)?;
        Ok((density, weights))
    }
}
