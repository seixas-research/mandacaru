//! The integration grid of a crystal: the atoms of one cell carry radial times angular rules, and
//! the cell function of each atom is taken among the atoms of every lattice image, so the cell
//! functions of all images sum to one at every point. A periodic function `f` then integrates over
//! one cell as `sum_A int f p_A` over all space, each atom's rule reaching as far as its cell
//! function does. Only points of nonzero weight are kept.
//!
//! With a space group ([`PeriodicGrid::symmetric`]) the rule of the lowest atom of every orbit is
//! computed once, made invariant under the site symmetry, and the rules of the other atoms of the
//! orbit are its images, so the point set is exactly invariant under the group.
use super::lattice::Cell;
use super::symmetry::{Operation, SpaceGroup};
use crate::atom_centered::{
    angular::{shell_degree, Sphere},
    grid::Level,
    partition::{
        becke_shift, effective_ssf_reach, free_atom_density, shifted_step, FreeAtomDensity,
        DELLEY_PERIODIC_CUTOFF,
    },
    radial::Radial,
};
use crate::invalid;
use mandacaru_basis::PartitionKind;
use mandacaru_math::{Real, Result};
use rayon::prelude::*;
use std::sync::Arc;

/// The distance ratio beyond which an atom cannot lower another's cell function: for `r_c >=
/// 4.56 r_j` the argument of the step is below its smoothing limit.
const SKIP: f64 = 4.56;

pub struct Rule<R = f64> {
    pub center: [f64; 3],
    pub z: u8,
    pub radial: Radial<R>,
    pub level: Level,
    /// The largest distance of a point of nonzero weight from the center.
    pub reach: f64,
}

/// The weights, cell functions and radial and angular rules are held in the scalar `R` of the
/// calculation: they are built in float64 from the geometry and rounded once here. The geometry
/// (the cell, the atom centers and reaches, the image positions) and the points are float64.
pub struct PeriodicGrid<R = f64> {
    pub cell: Cell,
    pub rules: Vec<Rule<R>>,
    pub sphere: Sphere<R>,
    /// Every atom of every image within reach: the cell function's competitors.
    pub images: Vec<[f64; 3]>,
    /// The cell atom each image is a copy of.
    pub image_of: Vec<u32>,
    /// Atomic number of each image in `images`.
    pub image_numbers: Vec<u8>,
    /// Partition-of-unity scheme used to construct this grid.
    pub partition: PartitionKind,
    /// Smooth radial cutoff (Bohr) for periodic Delley / Delley-r2 partitions.
    pub delley_cutoff: f64,
    pub points: Vec<[f64; 3]>,
    /// Radial weight times angular weight times cell function.
    pub weight: Vec<R>,
    /// The cell function of the owner at the point.
    pub share: Vec<R>,
    pub owner: Vec<u32>,
    pub node: Vec<u32>,
    pub direction: Vec<u32>,
}

/// The data of an invariant grid: the operations (rotation, translation, atom partner), the image
/// of every point under every operation and the orbits of points. Built with the grid.
#[derive(Clone, Debug)]
pub struct Symmetric {
    pub rotations: Vec<[[f64; 3]; 3]>,
    pub translations: Vec<[f64; 3]>,
    /// Whether each operation is combined with time reversal (antiunitary: it maps a state of
    /// moments `m` onto one of `-m` and a k-point `k` onto `-S k`). Scalar fields do not see it.
    pub reversal: Vec<bool>,
    /// The partner of each atom under each operation.
    pub atom: Vec<Vec<u32>>,
    /// `perm[g][p]`: the point `g p` is the image of point `p` under operation `g`.
    pub perm: Vec<Vec<u32>>,
    /// One point of each orbit.
    pub irr: Vec<u32>,
    /// The size of the orbit of each irreducible point.
    pub mult: Vec<f64>,
    /// The irreducible index (into `irr`) of the orbit of every point.
    pub of: Vec<u32>,
}

impl Symmetric {
    pub fn len(&self) -> usize {
        self.rotations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rotations.is_empty()
    }

    fn orbits(&mut self) {
        let n = self.perm[0].len();
        let mut label = vec![u32::MAX; n];
        self.irr.clear();
        self.mult.clear();
        for p in 0..n {
            if label[p] != u32::MAX {
                continue;
            }
            let index = self.irr.len() as u32;
            let mut count = 0.;
            for g in 0..self.perm.len() {
                let q = self.perm[g][p] as usize;
                if label[q] == u32::MAX {
                    label[q] = index;
                    count += 1.;
                }
            }
            self.irr.push(p as u32);
            self.mult.push(count);
        }
        self.of = label;
    }

    /// The subgroup of the operations at `keep` (indices into this group; the set must be closed
    /// under products).
    pub fn restrict(&self, keep: &[usize]) -> Self {
        let mut sub = Self {
            rotations: keep.iter().map(|&g| self.rotations[g]).collect(),
            translations: keep.iter().map(|&g| self.translations[g]).collect(),
            reversal: keep.iter().map(|&g| self.reversal[g]).collect(),
            atom: keep.iter().map(|&g| self.atom[g].clone()).collect(),
            perm: keep.iter().map(|&g| self.perm[g].clone()).collect(),
            irr: vec![],
            mult: vec![],
            of: vec![],
        };
        sub.orbits();
        sub
    }
}

/// The index of the angular direction each direction of `sphere` goes to under `s`, within the
/// direction's own radial block (None if the rotation does not map every block onto itself).
pub fn direction_map(sphere: &Sphere, s: &[[f64; 3]; 3]) -> Option<Vec<u32>> {
    let mut out = Vec::with_capacity(sphere.direction.len());
    let mut start = 0;
    for &(_, end) in &sphere.blocks {
        let block = &sphere.direction[start..end];
        for u in block {
            let v: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| s[i][j] * u[j]).sum());
            let found = block.iter().position(|w| {
                (w[0] - v[0]).abs() < 1e-9
                    && (w[1] - v[1]).abs() < 1e-9
                    && (w[2] - v[2]).abs() < 1e-9
            })?;
            out.push((start + found) as u32);
        }
        start = end;
    }
    Some(out)
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = dot3(v, v).sqrt();
    (n > 1e-10).then(|| [v[0] / n, v[1] / n, v[2] / n])
}

/// If `ops` is a uniaxial trigonal or hexagonal point group (has a 3-fold or 6-fold rotation axis
/// left invariant by every operation), returns an orthonormal frame `[e1, e2, e3]` with `e3` along
/// that principal axis and `e1` aligned with a vertical mirror plane or in-plane two-fold axis
/// (if any).
fn hexagonal_frame(ops: &[Operation]) -> Option<[[f64; 3]; 3]> {
    let det = |s: &[[f64; 3]; 3]| {
        s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1])
            - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0])
            + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0])
    };
    let rotate = |s: &[[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| s[i][j] * v[j]).sum())
    };
    let mut axis = None;
    for op in ops {
        let r = &op.rotation;
        let tr = r[0][0] + r[1][1] + r[2][2];
        // Proper C_3 (trace 0) or C_6 (trace 2).
        if det(r) > 0.5 && (tr.abs() < 1e-4 || (tr - 2.).abs() < 1e-4) {
            let v = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
            if let Some(mut u) = normalize3(v) {
                if u[2] < -1e-6
                    || (u[2].abs() <= 1e-6 && (u[1] < -1e-6 || (u[1].abs() <= 1e-6 && u[0] < 0.)))
                {
                    u = [-u[0], -u[1], -u[2]];
                }
                axis = Some(u);
                break;
            }
        }
    }
    let e3 = axis?;
    // Every operation must preserve the principal axis line.
    if !ops
        .iter()
        .all(|op| dot3(rotate(&op.rotation, e3), e3).abs() > 1. - 1e-5)
    {
        return None;
    }
    // Seed unit vector orthogonal to e3.
    let seed_axis = if e3[0].abs() <= e3[1].abs() && e3[0].abs() <= e3[2].abs() {
        [1., 0., 0.]
    } else if e3[1].abs() <= e3[2].abs() {
        [0., 1., 0.]
    } else {
        [0., 0., 1.]
    };
    let proj_perp = |v: [f64; 3]| -> [f64; 3] {
        let d = dot3(v, e3);
        [v[0] - d * e3[0], v[1] - d * e3[1], v[2] - d * e3[2]]
    };
    let seed = normalize3(proj_perp(seed_axis))?;
    // Align e1 with an in-plane mirror plane (det < 0, R e3 = +e3) or C_2' axis (det > 0, R e3 = -e3).
    let mut e1 = seed;
    for op in ops {
        let r = &op.rotation;
        let d = det(r);
        let z = dot3(rotate(r, e3), e3);
        let is_vertical_mirror = d < -0.5 && z > 1. - 1e-5;
        let is_inplane_c2 = d > 0.5 && z < -1. + 1e-5;
        if is_vertical_mirror || is_inplane_c2 {
            let rw = rotate(r, seed);
            let sum = proj_perp([seed[0] + rw[0], seed[1] + rw[1], seed[2] + rw[2]]);
            e1 = normalize3(sum).unwrap_or_else(|| cross3(e3, seed));
            break;
        }
    }
    let e2 = normalize3(cross3(e3, e1))?;
    Some([e1, e2, e3])
}

/// The lattice translations around `[0; 3]` that supply the competing images of `PeriodicGrid::build`:
/// every image of every atom of the cell within `r_max + SKIP min(h, r_max)` of each atom.
/// `r_max` is the reach of an atom's rule and `h` bounds the distance of a point to the nearest
/// atom image ([`covering_radius`]; `r_max` when a direction is not periodic: there a point off
/// the structure has no image nearer than its own atom). `span` is the largest distance between
/// two atoms of the cell. Shorter lists make the shares of the partition differ between
/// symmetry-equivalent directions and between a cell and its supercell; at this reach they agree
/// with a far longer list to roundoff (cubes of 2.8 to 16 Bohr). An elongated cell with a vacuum
/// keeps a smaller ellipsoid: the points it cuts short are far out in the vacuum, and the sphere
/// would list thousands of images of a slab.
fn image_translations(
    cell: &Cell,
    centers: &[[f64; 3]],
    span: f64,
    r_max: f64,
    reach: f64,
) -> Vec<super::lattice::Translation> {
    let h = if cell.is_isolated() {
        r_max
    } else {
        covering_radius(cell, centers)
    };
    let iso_reach = r_max + reach * h.min(r_max) + span;
    let lengths: [f64; 3] = std::array::from_fn(|i| dot3(cell.a[i], cell.a[i]).sqrt());
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| lengths[i].total_cmp(&lengths[j]));
    let shortest = lengths[order[0]];
    let longest = lengths[order[2]];
    if cell.is_isolated() || longest <= 1.5 * shortest || h <= 0.5 * r_max {
        return cell.translations_around([0.; 3], iso_reach);
    }
    let pad = span;
    // Identify the unique axis `u` (slab normal for 2D, chain axis for 1D) and the radii parallel
    // and perpendicular to `u`.
    let (u, r_par, r_perp) = if lengths[order[2]] > 1.5 * lengths[order[1]] {
        // 2D slab (or general elongated cell): plane spanned by the two shorter lattice vectors.
        let Some(normal) = normalize3(cross3(cell.a[order[0]], cell.a[order[1]])) else {
            return cell.translations_around([0.; 3], iso_reach);
        };
        let h_normal = dot3(cell.a[order[2]], normal).abs();
        let r_plane = (3. * lengths[order[1]] + pad)
            .max(1.5 * r_max)
            .min(iso_reach);
        let r_normal = (2. * h_normal + pad).max(2.5 * r_max).min(iso_reach);
        (normal, r_normal, r_plane)
    } else {
        // 1D chain: one short lattice vector and two long vacuum vectors.
        let Some(axis) = normalize3(cell.a[order[0]]) else {
            return cell.translations_around([0.; 3], iso_reach);
        };
        let r_axis = (3. * lengths[order[0]] + pad)
            .max(1.5 * r_max)
            .min(iso_reach);
        let r_vacuum = (2. * longest + pad).max(2.5 * r_max).min(iso_reach);
        (axis, r_axis, r_vacuum)
    };
    // Exact integer box for the ellipsoid `(T.u)^2 / r_par^2 + |T_perp|^2 / r_perp^2 <= 1`:
    // max |b_i . T / (2 pi)| = sqrt(b_i^T Q^{-1} b_i) / (2 pi).
    let tau = 2. * std::f64::consts::PI;
    let inv_par2 = 1. / (r_par * r_par);
    let inv_perp2 = 1. / (r_perp * r_perp);
    let limits: [i32; 3] = std::array::from_fn(|i| {
        let b = cell.b[i];
        let bu = dot3(b, u);
        let b_perp2 = (dot3(b, b) - bu * bu).max(0.);
        let max_n = (r_par * r_par * bu * bu + r_perp * r_perp * b_perp2).sqrt() / tau;
        max_n.ceil() as i32
    });
    let mut out = vec![];
    for n0 in -limits[0]..=limits[0] {
        for n1 in -limits[1]..=limits[1] {
            for n2 in -limits[2]..=limits[2] {
                let n = [n0, n1, n2];
                let vector = cell.vector(n);
                let par = dot3(vector, u);
                let perp2 = (dot3(vector, vector) - par * par).max(0.);
                if par * par * inv_par2 + perp2 * inv_perp2 <= 1. + 1e-12 {
                    out.push(super::lattice::Translation { n, vector });
                }
            }
        }
    }
    out
}

/// The atoms at `centers` and every translated copy of them within reach of the cell's atoms (the
/// competitors of the cell functions), with the cell atom of each, for radial rules reaching as
/// far as `radials`. Geometry, float64.
pub(super) fn image_positions_with_reach(
    cell: &Cell,
    centers: &[[f64; 3]],
    radials: &[Radial],
    reach: f64,
) -> (Vec<[f64; 3]>, Vec<u32>) {
    let r_max = radials
        .iter()
        .filter_map(|r| r.r.last().copied())
        .fold(0., f64::max);
    let mut span: f64 = 0.;
    for a in centers {
        for b in centers {
            span = span.max(distance(*a, *b));
        }
    }
    let translations = image_translations(cell, centers, span, r_max, reach);
    let mut images: Vec<[f64; 3]> = centers.to_vec();
    let mut image_of: Vec<u32> = (0..centers.len() as u32).collect();
    // images[a] for a < centers.len() are the atoms of the cell itself; the translated copies
    // of every atom follow (a copy of atom b is not tagged: only positions matter).
    for (a, c) in centers.iter().enumerate() {
        for t in &translations {
            if t.n == [0, 0, 0] {
                continue;
            }
            images.push([c[0] + t.vector[0], c[1] + t.vector[1], c[2] + t.vector[2]]);
            image_of.push(a as u32);
        }
    }
    (images, image_of)
}

#[allow(dead_code)]
pub(super) fn image_positions(
    cell: &Cell,
    centers: &[[f64; 3]],
    radials: &[Radial],
) -> (Vec<[f64; 3]>, Vec<u32>) {
    image_positions_with_reach(cell, centers, radials, SKIP)
}

/// An upper bound of the largest distance of a point of the crystal to its nearest atom: the
/// largest over a sampling of the cell, plus the distance of any point to its nearest sample.
/// Only the atom images of the neighboring cells are looked at, which can only raise the bound.
fn covering_radius(cell: &Cell, centers: &[[f64; 3]]) -> f64 {
    const SAMPLES: i32 = 8;
    let at = |f: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|k| f[0] * cell.a[0][k] + f[1] * cell.a[1][k] + f[2] * cell.a[2][k])
    };
    let images: Vec<[f64; 3]> = centers
        .iter()
        .flat_map(|c| {
            (0..125).map(move |i| {
                let t = at([i / 25 - 2, i / 5 % 5 - 2, i % 5 - 2].map(f64::from));
                [c[0] + t[0], c[1] + t[1], c[2] + t[2]]
            })
        })
        .collect();
    let mut widest: f64 = 0.;
    for i in 0..SAMPLES * SAMPLES * SAMPLES {
        let f = [i / (SAMPLES * SAMPLES), i / SAMPLES % SAMPLES, i % SAMPLES];
        let p = at(f.map(|n| f64::from(n) / f64::from(SAMPLES)));
        let nearest = images
            .iter()
            .map(|c| distance(p, *c))
            .fold(f64::INFINITY, f64::min);
        widest = widest.max(nearest);
    }
    // Half the longest body diagonal of one sampling step of the cell.
    let slack = [[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]]
        .map(|[s, t]| {
            (0..3)
                .map(|k| (cell.a[0][k] + s * cell.a[1][k] + t * cell.a[2][k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .into_iter()
        .fold(0., f64::max)
        / f64::from(2 * SAMPLES);
    widest + slack
}

/// For each radial node, the `(direction, share, cell function)` of the directions of atom `a`
/// that carry weight. Uses the exact triangle inequality `dist(center, c) >= (1 + SKIP) * r` per
/// shell so inner core shells and distant lattice images are skipped without approximation.
pub(super) fn rule_blocks(
    center: [f64; 3],
    radial: &Radial,
    sphere: &Sphere,
    images: &[[f64; 3]],
    a: usize,
) -> Vec<Vec<(usize, f64, f64)>> {
    let dummy_z = vec![1u8; images.len()];
    rule_blocks_with_kind(
        center,
        radial,
        sphere,
        images,
        &dummy_z,
        &[],
        a,
        None,
        None,
        PartitionKind::Ssf,
        SKIP,
        DELLEY_PERIODIC_CUTOFF,
    )
}

/// [`rule_blocks`] generalized to any [`PartitionKind`], multi-zone pruned [`Sphere`], and
/// optional site-symmetry canonical-direction mask.
#[allow(clippy::too_many_arguments)]
fn rule_blocks_with_kind(
    center: [f64; 3],
    radial: &Radial,
    sphere: &Sphere,
    images: &[[f64; 3]],
    image_numbers: &[u8],
    densities_by_z: &[Option<Arc<FreeAtomDensity>>],
    a: usize,
    level_and_z: Option<(&Level, u8)>,
    mask: Option<&[bool]>,
    part_kind: PartitionKind,
    reach: f64,
    delley_cutoff: f64,
) -> Vec<Vec<(usize, f64, f64)>> {
    let mut sorted: Vec<(f64, usize)> = images
        .iter()
        .enumerate()
        .map(|(j, img)| (distance(center, *img), j))
        .collect();
    sorted.sort_by(|x, y| x.0.total_cmp(&y.0));
    let d_nearest = sorted
        .iter()
        .find(|&&(_, j)| j != a)
        .map_or(f64::INFINITY, |&(d, _)| d);
    let shell_range = |rr: f64| -> std::ops::Range<usize> {
        match level_and_z {
            Some((lvl, z)) => {
                let deg = shell_degree(
                    lvl.angular_pruning,
                    lvl.degree,
                    lvl.explicit_degree,
                    rr,
                    z,
                    true,
                    part_kind,
                );
                sphere.block_for_degree(deg)
            }
            None => sphere.shell(rr),
        }
    };

    if matches!(part_kind, PartitionKind::Delley | PartitionKind::DelleyR2) {
        let power = if part_kind == PartitionKind::DelleyR2 {
            2
        } else {
            0
        };
        let z_own = image_numbers[a];
        let own_dens = densities_by_z[usize::from(z_own)]
            .as_ref()
            .expect("Delley free-atom density");
        return (0..radial.len())
            .into_par_iter()
            .map(|k| {
                let rr = radial.r[k];
                if rr >= delley_cutoff {
                    return Vec::new();
                }
                let (own_g, _) = own_dens.weight_and_slope(rr, power, Some(delley_cutoff));
                if own_g <= 0.0 {
                    return Vec::new();
                }
                let end = sorted.partition_point(|&(dist, _)| dist < rr + delley_cutoff);
                let cands = &sorted[..end];
                let mut out = Vec::new();
                for d in shell_range(rr) {
                    if let Some(m) = mask {
                        if !m[d] {
                            continue;
                        }
                    }
                    let u = &sphere.direction[d];
                    let p = [
                        center[0] + rr * u[0],
                        center[1] + rr * u[1],
                        center[2] + rr * u[2],
                    ];
                    let mut total = own_g;
                    let mut hit_other = false;
                    for &(_, idx) in cands {
                        if idx == a {
                            continue;
                        }
                        let rj = distance(p, images[idx]);
                        if rj >= delley_cutoff {
                            continue;
                        }
                        if power > 0 && rj < 1e-10 {
                            hit_other = true;
                            break;
                        }
                        let zj = image_numbers[idx];
                        let dens = densities_by_z[usize::from(zj)]
                            .as_ref()
                            .expect("Delley free-atom density");
                        let (gj, _) = dens.weight_and_slope(rj, power, Some(delley_cutoff));
                        total += gj;
                    }
                    if !hit_other && total > 0.0 {
                        let share = own_g / total;
                        if share > 1e-15 {
                            out.push((d, share, own_g));
                        }
                    }
                }
                out
            })
            .collect();
    }

    let z_own = image_numbers[a];
    (0..radial.len())
        .into_par_iter()
        .map(|k| {
            let rr = radial.r[k];
            // Core shells well inside the nearest neighbor have cell function 1 everywhere.
            if d_nearest >= (1. + reach) * rr {
                return shell_range(rr)
                    .filter(|&d| mask.is_none_or(|m| m[d]))
                    .map(|d| (d, 1., 1.))
                    .collect();
            }
            let own_end = sorted.partition_point(|&(dist, _)| dist < (1. + reach) * rr);
            let own_cands = &sorted[..own_end];
            let mut out = vec![];
            let mut r_own = vec![0.; own_cands.len()];
            let mut r_extra = vec![];
            let mut active = vec![];
            for d in shell_range(rr) {
                if let Some(m) = mask {
                    if !m[d] {
                        continue;
                    }
                }
                let direction = &sphere.direction[d];
                let p = [
                    center[0] + rr * direction[0],
                    center[1] + rr * direction[1],
                    center[2] + rr * direction[2],
                ];
                // Early-exit `own` check BEFORE computing distances to all `own_cands` (which can
                // number thousands on outer dead shells): check the nearest candidates first and
                // drop the point immediately as soon as any neighbor drives `own == 0.0`.
                let mut own = 1.;
                let mut rmin = rr;
                let mut killed = false;
                for (idx, &(dij, c)) in own_cands.iter().enumerate() {
                    let dist = if c == a { rr } else { distance(p, images[c]) };
                    r_own[idx] = dist;
                    if dist < rmin {
                        rmin = dist;
                    }
                    if c == a || dist >= reach * rr || dij <= 1e-300 {
                        continue;
                    }
                    let a_oc = becke_shift(z_own, image_numbers[c], part_kind);
                    own *= shifted_step((rr - dist) / dij, a_oc);
                    if own == 0. {
                        killed = true;
                        break;
                    }
                }
                if killed {
                    continue;
                }
                active.clear();
                let mut rfar = rr;
                for (idx, &(_, j)) in own_cands.iter().enumerate() {
                    if r_own[idx] < reach * rmin {
                        active.push((j, r_own[idx]));
                        rfar = rfar.max(r_own[idx]);
                    }
                }
                if active.len() == 1 && active[0].0 == a {
                    out.push((d, 1., own));
                    continue;
                }
                let comp_end = sorted.partition_point(|&(dist, _)| dist < rr + reach * rfar);
                r_extra.clear();
                if comp_end > own_end {
                    r_extra.reserve(comp_end - own_end);
                    for &(_, c) in &sorted[own_end..comp_end] {
                        r_extra.push(distance(p, images[c]));
                    }
                }
                let mut total = own;
                for &(j, rj) in &active {
                    if j == a {
                        continue;
                    }
                    let zj = image_numbers[j];
                    let mut val = 1.;
                    let limit = reach * rj;
                    for (idx, &(_, c)) in own_cands.iter().enumerate() {
                        if c == j || r_own[idx] >= limit {
                            continue;
                        }
                        let dij = distance(images[j], images[c]);
                        if dij <= 1e-300 {
                            continue;
                        }
                        let a_jc = becke_shift(zj, image_numbers[c], part_kind);
                        val *= shifted_step((rj - r_own[idx]) / dij, a_jc);
                        if val == 0. {
                            break;
                        }
                    }
                    if val != 0. {
                        for (idx, &(_, c)) in sorted[own_end..comp_end].iter().enumerate() {
                            if r_extra[idx] >= limit {
                                continue;
                            }
                            let dij = distance(images[j], images[c]);
                            if dij <= 1e-300 {
                                continue;
                            }
                            let a_jc = becke_shift(zj, image_numbers[c], part_kind);
                            val *= shifted_step((rj - r_extra[idx]) / dij, a_jc);
                            if val == 0. {
                                break;
                            }
                        }
                    }
                    total += val;
                }
                if total > 0. {
                    out.push((d, own / total, own));
                }
            }
            out
        })
        .collect()
}

type Maps<'a> = Option<(&'a SpaceGroup, &'a [Vec<u32>])>;

fn collect_periodic_degrees(numbers: &[u8], levels: &[Level]) -> Result<Vec<usize>> {
    let part_kind = levels
        .first()
        .map_or(PartitionKind::SsfRadii, |l| l.partition);
    let mut degrees = Vec::new();
    for (&z, level) in numbers.iter().zip(levels) {
        let radial = Radial::with_rule(level.radial_grid, level.radial, level.scale)?;
        for &r in &radial.r {
            degrees.push(shell_degree(
                level.angular_pruning,
                level.degree,
                level.explicit_degree,
                r,
                z,
                true,
                part_kind,
            ));
        }
    }
    Ok(degrees)
}

impl<R: Real> PeriodicGrid<R> {
    pub fn new(
        cell: &Cell,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
    ) -> Result<Self> {
        let degrees = collect_periodic_degrees(numbers, levels)?;
        let sphere = Sphere::from_degrees(&degrees)?;
        Self::build(cell, numbers, centers, levels, sphere, None)
    }

    /// The grid invariant under the space group of the crystal with the group's tables, or the
    /// legacy grid and no tables when the group is the identity alone. `same(i, j)` says whether
    /// two atoms are equivalent (species, charge, basis, grid level, spin start); the group keeps
    /// the k list invariant and maps the angular rule onto itself. For trigonal and hexagonal
    /// crystals whose 3-fold or 6-fold operations are rejected by the Lebedev rules, a
    /// `D_6h`-invariant Gauss-Legendre times azimuthal rule is chosen instead.
    pub fn symmetric(
        cell: &Cell,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
        same: &dyn Fn(usize, usize) -> bool,
        admit: &dyn Fn(&Operation) -> bool,
        kpoints: &[super::lattice::KPoint],
        tolerance: f64,
    ) -> Result<(Self, Option<(Symmetric, SpaceGroup)>)> {
        let degrees = collect_periodic_degrees(numbers, levels)?;
        let lebedev = Sphere::from_degrees(&degrees)?;
        // Detect the full crystal group first to decide whether a hexagonal angular rule is needed.
        let full = SpaceGroup::detect(cell, centers, same, kpoints, tolerance, admit);
        let leb_count = full
            .ops
            .iter()
            .filter(|o| direction_map(&lebedev, &o.rotation).is_some())
            .count();
        let sphere = if leb_count < full.len() {
            let frame = hexagonal_frame(&full.ops).or_else(|| {
                let crystal = SpaceGroup::detect(cell, centers, same, &[], tolerance, admit);
                hexagonal_frame(&crystal.ops)
            });
            if let Some(frame) = frame {
                let hex = Sphere::hexagonal_from_degrees(&degrees, frame);
                let hex_count = full
                    .ops
                    .iter()
                    .filter(|o| direction_map(&hex, &o.rotation).is_some())
                    .count();
                if hex_count > leb_count {
                    hex
                } else {
                    lebedev
                }
            } else {
                lebedev
            }
        } else {
            lebedev
        };
        let mut banned: Vec<[[f64; 3]; 3]> = vec![];
        loop {
            let near = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| {
                (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() < 1e-8))
            };
            let keep = |o: &Operation| {
                !banned.iter().any(|b| near(b, &o.rotation))
                    && admit(o)
                    && direction_map(&sphere, &o.rotation).is_some()
            };
            let group = SpaceGroup::detect(cell, centers, same, kpoints, tolerance, &keep);
            if group.len() == 1 {
                return Ok((Self::new(cell, numbers, centers, levels)?, None));
            }
            let maps: Vec<Vec<u32>> = group
                .ops
                .iter()
                .map(|o| direction_map(&sphere, &o.rotation).unwrap_or_default())
                .collect();
            let grid = Self::build(
                cell,
                numbers,
                &group.positions,
                levels,
                Sphere {
                    direction: sphere.direction.clone(),
                    weight: sphere.weight.clone(),
                    blocks: sphere.blocks.clone(),
                    block_degrees: sphere.block_degrees.clone(),
                },
                Some((&group, &maps)),
            )?;
            match grid.close(&group, &maps) {
                Ok(sym) => return Ok((grid, Some((sym, group)))),
                Err(lost) => banned.extend(lost.into_iter().map(|g| group.ops[g].rotation)),
            }
        }
    }

    /// The image of every point under every operation; the operations that leave a point without
    /// an image are returned.
    fn close(
        &self,
        group: &SpaceGroup,
        maps: &[Vec<u32>],
    ) -> std::result::Result<Symmetric, Vec<usize>> {
        let na = self.sphere.weight.len();
        let n = self.len();
        let mut index: Vec<Vec<i64>> = self
            .rules
            .iter()
            .map(|r| vec![-1; r.radial.len() * na])
            .collect();
        for p in 0..n {
            let (a, k, d) = (
                self.owner[p] as usize,
                self.node[p] as usize,
                self.direction[p] as usize,
            );
            index[a][k * na + d] = p as i64;
        }
        let mut perm = vec![];
        let mut lost = vec![];
        for (g, op) in group.ops.iter().enumerate() {
            let image: Option<Vec<u32>> = (0..n)
                .map(|p| {
                    let (a, k, d) = (
                        self.owner[p] as usize,
                        self.node[p] as usize,
                        self.direction[p] as usize,
                    );
                    let q = index[op.partner[a]][k * na + maps[g][d] as usize];
                    (q >= 0).then_some(q as u32)
                })
                .collect();
            match image {
                Some(v) => perm.push(v),
                None => lost.push(g),
            }
        }
        if !lost.is_empty() {
            return Err(lost);
        }
        let mut sym = Symmetric {
            rotations: group.ops.iter().map(|o| o.rotation).collect(),
            translations: group.ops.iter().map(|o| o.translation).collect(),
            reversal: vec![false; group.ops.len()],
            atom: group
                .ops
                .iter()
                .map(|o| o.partner.iter().map(|&p| p as u32).collect())
                .collect(),
            perm,
            irr: vec![],
            mult: vec![],
            of: vec![],
        };
        sym.orbits();
        Ok(sym)
    }

    fn build(
        cell: &Cell,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
        sphere: Sphere,
        group: Maps,
    ) -> Result<Self> {
        if numbers.len() != centers.len() || numbers.len() != levels.len() || numbers.is_empty() {
            return Err(invalid("a grid needs one level per atom"));
        }
        let part_kind = levels[0].partition;
        let reach = effective_ssf_reach(numbers, part_kind);
        let na = sphere.weight.len();
        let radials: Vec<Radial> = levels
            .iter()
            .map(|level| Radial::with_rule(level.radial_grid, level.radial, level.scale))
            .collect::<Result<_>>()?;
        let delley_cutoff = if cell.is_isolated() {
            DELLEY_PERIODIC_CUTOFF.max(
                radials
                    .iter()
                    .filter_map(|r| r.r.last().copied())
                    .fold(0.0, f64::max)
                    + 1.0,
            )
        } else {
            DELLEY_PERIODIC_CUTOFF.max(1.35 * covering_radius(cell, centers))
        };
        let (images, image_of) = image_positions_with_reach(cell, centers, &radials, reach);
        let image_numbers: Vec<u8> = image_of.iter().map(|&a| numbers[a as usize]).collect();
        let mut densities_by_z: Vec<Option<Arc<FreeAtomDensity>>> = vec![None; 128];
        if matches!(part_kind, PartitionKind::Delley | PartitionKind::DelleyR2) {
            for &z in numbers {
                if densities_by_z[usize::from(z)].is_none() {
                    densities_by_z[usize::from(z)] = Some(free_atom_density(z));
                }
            }
        }
        let mut rules = vec![];
        let mut points = vec![];
        let mut weight = vec![];
        let mut share = vec![];
        let (mut owner, mut node, mut direction) = (vec![], vec![], vec![]);
        // (node, direction, share) of each atom's rule, kept for the images of its orbit.
        let mut tables: Vec<Vec<(usize, usize, f64)>> = vec![vec![]; levels.len()];
        for (a, (level, radial)) in levels.iter().zip(radials).enumerate() {
            let center = centers[a];
            let table: Vec<(usize, usize, f64)> = match group {
                Some((g, maps)) if g.rep[a] != a => {
                    let map = &maps[g.source[a]];
                    tables[g.rep[a]]
                        .iter()
                        .map(|&(k, d, p)| (k, map[d] as usize, p))
                        .collect()
                }
                _ => {
                    let stabilizer: Vec<&Vec<u32>> = match group {
                        Some((g, maps)) => g
                            .ops
                            .iter()
                            .zip(maps)
                            .filter(|(o, _)| o.partner[a] == a)
                            .map(|(_, m)| m)
                            .collect(),
                        None => vec![],
                    };
                    if stabilizer.len() > 1 {
                        let canonical_of: Vec<usize> = (0..na)
                            .map(|d| stabilizer.iter().map(|m| m[d] as usize).min().unwrap_or(d))
                            .collect();
                        let keep_dir: Vec<bool> = (0..na).map(|d| canonical_of[d] == d).collect();
                        let blocks = rule_blocks_with_kind(
                            center,
                            &radial,
                            &sphere,
                            &images,
                            &image_numbers,
                            &densities_by_z,
                            a,
                            Some((level, numbers[a])),
                            Some(&keep_dir),
                            part_kind,
                            reach,
                            delley_cutoff,
                        );
                        let mut value = vec![f64::NAN; radial.len() * na];
                        for (k, b) in blocks.iter().enumerate() {
                            for &(d, p, _) in b {
                                value[k * na + d] = p;
                            }
                        }
                        (0..radial.len())
                            .flat_map(|k| (0..na).map(move |d| (k, d)))
                            .filter_map(|(k, d)| {
                                let p = value[k * na + canonical_of[d]];
                                (!p.is_nan()).then_some((k, d, p))
                            })
                            .collect()
                    } else {
                        let blocks = rule_blocks_with_kind(
                            center,
                            &radial,
                            &sphere,
                            &images,
                            &image_numbers,
                            &densities_by_z,
                            a,
                            Some((level, numbers[a])),
                            None,
                            part_kind,
                            reach,
                            delley_cutoff,
                        );
                        blocks
                            .iter()
                            .enumerate()
                            .flat_map(|(k, b)| b.iter().map(move |&(d, p, _)| (k, d, p)))
                            .collect()
                    }
                }
            };
            let mut reach_a: f64 = 0.;
            for &(k, d, p) in &table {
                let rr = radial.r[k];
                let u = sphere.direction[d];
                points.push([
                    center[0] + rr * u[0],
                    center[1] + rr * u[1],
                    center[2] + rr * u[2],
                ]);
                weight.push(R::constant(radial.weight[k] * sphere.weight[d] * p));
                share.push(R::constant(p));
                owner.push(a as u32);
                node.push(k as u32);
                direction.push(d as u32);
                reach_a = reach_a.max(rr);
            }
            tables[a] = table;
            rules.push(Rule {
                center,
                z: numbers[a],
                radial: radial.cast(),
                level: *level,
                reach: reach_a,
            });
        }
        Ok(Self {
            cell: cell.clone(),
            rules,
            sphere: sphere.cast(),
            images,
            image_of,
            image_numbers,
            partition: part_kind,
            delley_cutoff,
            points,
            weight,
            share,
            owner,
            node,
            direction,
        })
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

impl<R: Real> PeriodicGrid<R> {
    /// `angular * share / weight` at point `g`. Where the cell function underflows the scalar
    /// (a weight below the smallest normal number, float32 only in practice) the quotient is
    /// taken from the rule, `1 / radial weight`, instead of dividing two roundings of zero.
    pub(super) fn share_over_weight(&self, g: usize, angular: R) -> R {
        if self.weight[g] >= R::TINY {
            angular * self.share[g] / self.weight[g]
        } else {
            R::ONE / self.radial_weight(g)
        }
    }

    /// `scale * weight / share` at point `g`: the weight without the cell function, taken from
    /// the rule where the cell function underflows the scalar.
    pub(super) fn weight_over_share(&self, g: usize, scale: R) -> R {
        if self.share[g] >= R::TINY {
            scale * self.weight[g] / self.share[g]
        } else {
            scale * self.radial_weight(g) * self.sphere.weight[self.direction[g] as usize]
        }
    }

    fn radial_weight(&self, g: usize) -> R {
        self.rules[self.owner[g] as usize].radial.weight[self.node[g] as usize]
    }
}
