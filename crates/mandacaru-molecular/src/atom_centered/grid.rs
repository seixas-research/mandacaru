//! The molecular integration grid: for every atom a radial rule times a (possibly multi-zone
//! pruned) angular rule, weighted by the atom's partition of unity. Exact zero-weight points are
//! dropped so large molecules pay zero cost for screened far-field shells. The points are geometry
//! (float64); the weights are rounded once into the scalar of the calculation.
use super::{
    angular::{shell_degree, Sphere},
    partition,
    radial::Radial,
};
use crate::invalid;
use mandacaru_basis::{AngularPruningKind, GridOptions, PartitionKind, RadialGridKind};
use mandacaru_math::{Context, Real, Reservation, Result};

/// The size and algorithmic policy of an atom's numerical integration rule: radial nodes, maximum
/// angular degree, multipole cutoff, radial mapping, angular pruning, and partition of unity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub radial: usize,
    pub degree: usize,
    pub lmax: usize,
    /// The scale of the radial map (Bohr).
    pub scale: f64,
    pub radial_grid: RadialGridKind,
    pub angular_pruning: AngularPruningKind,
    pub partition: PartitionKind,
    /// Whether `degree` was explicitly overridden by the user via `angular_degree`.
    pub explicit_degree: bool,
}

impl Level {
    /// Preset `k` (0 coarse/fast, 1 default/standard, 2 fine/accurate) for an atom of atomic
    /// number `z` using Mandacaru's default grid options (`mura-knowles`, `auto` pruning,
    /// `ssf-radii` partition).
    pub fn preset(k: u8, z: u8) -> Result<Self> {
        Self::from_options(k, z, &GridOptions::default())
    }

    /// Preset `k` (0, 1 or 2) for atomic number `z` customized by `options`.
    pub fn from_options(k: u8, z: u8, options: &GridOptions) -> Result<Self> {
        let period: usize = match z {
            1..=2 => 1,
            3..=10 => 2,
            11..=18 => 3,
            19..=36 => 4,
            37..=54 => 5,
            55..=86 => 6,
            87..=118 => 7,
            _ => return Err(invalid("atomic number out of range")),
        };
        if k > 2 {
            return Err(invalid("the integration level is 0, 1 or 2"));
        }
        let radial_grid = options.radial_grid;
        let angular_pruning = options.angular_pruning;
        let partition = options.partition;

        let default_radial = match radial_grid {
            RadialGridKind::TreutlerAhlrichs => {
                let (base, per, extra) = match k {
                    0 => (30, 8, 0),
                    1 => (45, 12, 40 * period.saturating_sub(2)),
                    _ => (70, 18, 45 * period.saturating_sub(2)),
                };
                base + per * period + extra
            }
            // Mura–Knowles Log-3 (and Euler–Maclaurin / Delley Log-2): cubic core packing needs
            // fewer radial shells than TA-M4 while achieving 1.65–1.8x higher radial Poisson accuracy;
            // generous heavy-element core shells cost almost nothing under core angular pruning.
            RadialGridKind::MuraKnowles
            | RadialGridKind::EulerMaclaurin
            | RadialGridKind::DelleyLog2 => match (k, period) {
                (0, 1) => 40,
                (0, 2) => 50,
                (0, 3 | 4) => 70,
                (0, _) => 100,
                (1, 1) => 55,
                (1, 2) => 70,
                (1, 3 | 4) => 105,
                (1, _) => 150,
                (_, 1) => 80,
                (_, 2) => 100,
                (_, 3 | 4) => 145,
                (_, _) => 200,
            },
        };
        let radial = options.radial_points_for(z).unwrap_or(default_radial);
        let default_degree = match k {
            0 => 23,
            1 => 29,
            _ => match angular_pruning {
                AngularPruningKind::None => 47,
                _ => 41,
            },
        };
        let (degree, explicit_degree) = match options.angular_degree {
            Some(d) => (d, true),
            None => (default_degree, false),
        };
        let lmax = match k {
            0 => 8,
            1 => 10,
            _ => {
                if period <= 2 {
                    14
                } else {
                    16
                }
            }
        };
        let scale = Radial::default_scale(radial_grid, z);
        Ok(Self {
            radial,
            degree,
            lmax,
            scale,
            radial_grid,
            angular_pruning,
            partition,
            explicit_degree,
        })
    }
}

/// The multipole cutoff of a system: the largest of its atoms.
pub(crate) fn multipole_cutoff(levels: &[Level]) -> usize {
    levels.iter().map(|l| l.lmax).max().unwrap_or(0)
}

/// One atom's slice of the molecular grid.
pub struct AtomGrid {
    pub center: [f64; 3],
    pub z: u8,
    pub radial: Radial,
    pub level: Level,
    /// The index of the atom's first surviving point in `Grid::points`.
    pub first: usize,
    /// Total number of surviving points belonging to this atom.
    pub count: usize,
    /// Maximum angular block width (retained for diagnostics; use `count` or `shells` for indexing).
    pub angular: usize,
    /// For each radial node `k`, the contiguous range `start..end` of surviving points in
    /// `Grid::points` belonging to shell `k`.
    pub shells: Vec<std::ops::Range<usize>>,
}

pub struct Grid<R: Real> {
    pub atoms: Vec<AtomGrid>,
    pub sphere: Sphere,
    pub points: Vec<[f64; 3]>,
    /// The quadrature weight of each point: radial, angular and cell function.
    pub weight: Vec<R>,
    /// The cell function of the owning atom at each point.
    pub cell: Vec<R>,
    /// Index into `sphere.direction` / `sphere.weight` for each surviving point.
    pub direction: Vec<u32>,
    pub centers: Vec<[f64; 3]>,
    pub numbers: Vec<u8>,
    pub partition: PartitionKind,
    /// Context for automatic temporary-disk spill of large geometry caches (`PointMap`).
    pub(super) ctx: Context,
    /// Precomputed radial Hermite node tables per atom (reused across all Hartree/adjoint solves).
    pub(super) nodes: Vec<super::hartree::Nodes<R>>,
    /// Cached real spherical harmonics on `sphere.direction` (`(lmax, [a * nlm + lm])`).
    pub(super) sphere_ylm: std::sync::OnceLock<(usize, Vec<R>)>,
    /// The unit responses of every atom's radial Poisson solves (the transposed solves of the
    /// adjoint Hartree map), built on the first adjoint potential and kept for the next ones:
    /// the highest multipole they were built for, and `[atom][(l * nodes + k) * nodes + j]`.
    pub(super) responses: std::sync::OnceLock<(usize, Vec<Vec<R>>)>,
    /// The density-independent placements and harmonics of the multipole maps
    /// ([`super::hartree`]), built on the first Hartree map and kept for the next ones.
    pub(super) point_map: std::sync::OnceLock<(usize, super::hartree::PointMap<R>)>,
    /// Wedge-scoped [`super::hartree::PointMap`] indexed by `(lmax, points.len())`, so symmetric
    /// molecules (e.g. `CH4` on its `Td` wedge) cache placements only for the irreducible points.
    pub(super) wedge_point_map: std::sync::OnceLock<(usize, usize, super::hartree::PointMap<R>)>,
    _memory: Reservation,
}

impl<R: Real> Grid<R> {
    /// The grid of atoms `numbers` at `centers` according to `levels`.
    pub fn new(
        ctx: &Context,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
    ) -> Result<Self> {
        Self::new_in_frame(ctx, numbers, centers, levels, None)
    }

    /// [`Self::new`] with every angular rule turned by `frame` (the columns of the rotation are
    /// the axes of the rule in the lab frame): the rules are invariant under the cubic group of
    /// those axes, which keeps the point group of a molecule whose operations are signed
    /// permutations in that frame (see `frame::symmetric_frame`). `None` is the lab axes.
    pub fn new_in_frame(
        ctx: &Context,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
        frame: Option<&nalgebra::Matrix3<f64>>,
    ) -> Result<Self> {
        if numbers.len() != centers.len() || numbers.len() != levels.len() || numbers.is_empty() {
            return Err(invalid("a grid needs one level per atom"));
        }
        let part_kind = levels[0].partition;
        let mut radials = Vec::with_capacity(levels.len());
        let mut needed_degrees = Vec::new();
        for (&z, level) in numbers.iter().zip(levels) {
            let radial = Radial::with_rule(level.radial_grid, level.radial, level.scale)?;
            for &r in &radial.r {
                needed_degrees.push(shell_degree(
                    level.angular_pruning,
                    level.degree,
                    level.explicit_degree,
                    r,
                    z,
                    false,
                    part_kind,
                ));
            }
            radials.push(radial);
        }
        let mut sphere = Sphere::from_degrees(&needed_degrees)?;
        if let Some(q) = frame {
            for d in sphere.direction.iter_mut() {
                let v = q * nalgebra::Vector3::from(*d);
                *d = [v[0], v[1], v[2]];
            }
        }
        let max_angular = sphere.weight.len();
        let distances = partition::pair_distances(centers);
        let sorted = partition::sorted_centers(&distances);
        let reach = partition::effective_ssf_reach(numbers, part_kind);
        let densities: Vec<std::sync::Arc<partition::FreeAtomDensity>> = match part_kind {
            PartitionKind::Delley | PartitionKind::DelleyR2 => numbers
                .iter()
                .map(|&z| partition::free_atom_density(z))
                .collect(),
            PartitionKind::Ssf | PartitionKind::SsfRadii => Vec::new(),
        };

        type AtomBuild<R> = (
            Vec<[f64; 3]>,
            Vec<R>,
            Vec<R>,
            Vec<u32>,
            Vec<std::ops::Range<usize>>,
        );
        let build_atom = |(a, (level, radial)): (usize, (&Level, &Radial))| -> AtomBuild<R> {
            let nr = radial.len();
            let mut pts = Vec::new();
            let mut wts = Vec::new();
            let mut cells = Vec::new();
            let mut dirs = Vec::new();
            let mut shells = Vec::with_capacity(nr);
            let d_nearest = sorted[a]
                .iter()
                .find(|&&(_, j)| j != a)
                .map_or(f64::INFINITY, |&(d, _)| d);
            let is_ssf = matches!(part_kind, PartitionKind::Ssf | PartitionKind::SsfRadii);
            let z = numbers[a];
            for k in 0..nr {
                let r = radial.r[k];
                let rw = radial.weight[k];
                let deg = shell_degree(
                    level.angular_pruning,
                    level.degree,
                    level.explicit_degree,
                    r,
                    z,
                    false,
                    part_kind,
                );
                let block = sphere.block_for_degree(deg);
                let in_core_ball = is_ssf && d_nearest >= (1.0 + reach) * r;
                let shell_start = pts.len();
                for d in block {
                    let direction = sphere.direction[d];
                    let aw = sphere.weight[d];
                    let point = [
                        centers[a][0] + r * direction[0],
                        centers[a][1] + r * direction[1],
                        centers[a][2] + r * direction[2],
                    ];
                    let share = if in_core_ball {
                        1.0
                    } else {
                        partition::owner_weight_screened(
                            centers, &distances, numbers, &densities, &sorted[a], point, a, r,
                            part_kind, reach,
                        )
                    };
                    // Drop exact zero-weight points (exact for compactly supported SSF/SSF-radii).
                    if share <= 0.0 {
                        continue;
                    }
                    pts.push(point);
                    cells.push(R::constant(share));
                    wts.push(R::constant(rw * aw * share));
                    dirs.push(d as u32);
                }
                shells.push(shell_start..pts.len());
            }
            (pts, wts, cells, dirs, shells)
        };
        let work: Vec<(usize, (&Level, &Radial))> =
            levels.iter().zip(&radials).enumerate().collect();
        let parts: Vec<AtomBuild<R>> = {
            use rayon::prelude::*;
            match ctx.pool() {
                Some(pool) => pool.install(|| work.into_par_iter().map(build_atom).collect()),
                None => work.into_iter().map(build_atom).collect(),
            }
        };
        let total_pts: usize = parts.iter().map(|p| p.0.len()).sum();
        let _memory = ctx.reserve(total_pts * (3 * 8 + 2 * std::mem::size_of::<R>() + 4))?;
        let mut atoms = Vec::with_capacity(levels.len());
        let mut points = Vec::with_capacity(total_pts);
        let mut weight = Vec::with_capacity(total_pts);
        let mut cell = Vec::with_capacity(total_pts);
        let mut direction = Vec::with_capacity(total_pts);
        let mut first = 0usize;
        for (a, ((p, w, c, d, mut sh), radial)) in parts.into_iter().zip(radials).enumerate() {
            let count = p.len();
            for range in &mut sh {
                range.start += first;
                range.end += first;
            }
            atoms.push(AtomGrid {
                center: centers[a],
                z: numbers[a],
                radial,
                level: levels[a],
                first,
                count,
                angular: max_angular,
                shells: sh,
            });
            points.extend(p);
            weight.extend(w);
            cell.extend(c);
            direction.extend(d);
            first += count;
        }
        let nodes = atoms
            .iter()
            .map(|a| super::hartree::Nodes::<R>::new(&a.radial))
            .collect();
        Ok(Self {
            atoms,
            sphere,
            points,
            weight,
            cell,
            direction,
            centers: centers.to_vec(),
            numbers: numbers.to_vec(),
            partition: part_kind,
            ctx: ctx.clone(),
            nodes,
            sphere_ylm: std::sync::OnceLock::new(),
            responses: std::sync::OnceLock::new(),
            point_map: std::sync::OnceLock::new(),
            wedge_point_map: std::sync::OnceLock::new(),
            _memory,
        })
    }

    /// Cached real spherical harmonics `Y_lm` on `self.sphere.direction` (`[a * nlm + lm]`).
    pub(super) fn sphere_ylm(&self, lmax: usize) -> Option<&[R]> {
        let (held, table) = self.sphere_ylm.get_or_init(|| {
            let nlm = super::angular::count(lmax);
            let na = self.sphere.weight.len();
            let mut ylm = vec![R::ZERO; na * nlm];
            for a in 0..na {
                let u = self.sphere.direction[a].map(R::constant);
                super::angular::harmonics(lmax, u, &mut ylm[a * nlm..(a + 1) * nlm]);
            }
            (lmax, ylm)
        });
        (*held == lmax).then_some(table.as_slice())
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The pre-partition quadrature weight `w / cell` at `point`, guarded against subnormal
    /// float32 underflow of `cell` (falling back to zero when the cell weight is negligible).
    pub fn weight_over_cell(&self, point: usize) -> R {
        let cell = self.cell[point];
        if cell >= R::TINY {
            self.weight[point] / cell
        } else {
            R::ZERO
        }
    }
}
