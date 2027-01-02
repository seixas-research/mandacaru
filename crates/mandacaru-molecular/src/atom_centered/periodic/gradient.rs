//! The analytic forces of a crystal on the atom-centered grid: the lattice version of the
//! molecular gradient. At the converged orbitals the derivative of the total energy with respect
//! to an atom is the derivative of the energy functional at fixed orbital coefficients with the
//! orthonormality constraint (the energy-weighted overlap term). Every term is a sum over the grid
//! points: the basis images moving (value, gradient and Hessian of each Bloch image, with its
//! phase), the points moving with their owner, the nuclear and Hartree fields of the atoms, the
//! partition weights among the lattice images, and the Ewald repulsion of the nuclei.
use super::{
    ewald::{ALPHA, NUCLEAR_REACH},
    grid::PeriodicGrid,
    solid::{Solid, State},
};
use crate::{
    atom_centered::partition::{
        becke_shift, effective_ssf_reach, free_atom_density, shifted_step, shifted_step_and_slope,
        FreeAtomDensity, DELLEY_PERIODIC_CUTOFF,
    },
    real::MolecularReal,
};
use mandacaru_basis::{Basis, PartitionKind};
use mandacaru_math::Result;
use num_complex::Complex;
use rayon::prelude::*;
use std::{f64::consts::PI, sync::Arc};

const SKIP: f64 = 4.56;

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Pre-sorts `grid.images` by distance from each cell atom center, enabling exact triangle-
/// inequality filtering in [`weight_derivatives`].
pub(super) fn sorted_images_by_atom<R: MolecularReal>(
    grid: &PeriodicGrid<R>,
) -> Vec<Vec<(f64, usize)>> {
    grid.rules
        .iter()
        .map(|rule| {
            let mut list: Vec<(f64, usize)> = grid
                .images
                .iter()
                .enumerate()
                .map(|(j, img)| (distance(rule.center, *img), j))
                .collect();
            list.sort_by(|a, b| a.0.total_cmp(&b.0));
            list
        })
        .collect()
}

/// The images nearest to a point that are tried first for a vanishing factor.
const NEAREST: usize = 12;

/// Products run side by side in [`others_of`].
const LANES: usize = 16;

/// One vector per image touched, in a dense slot table (cleared through the touched list).
struct Sparse {
    slot: Vec<u32>,
    entries: Vec<(usize, [f64; 3])>,
}

impl Sparse {
    fn new(images: usize) -> Self {
        Self {
            slot: vec![u32::MAX; images],
            entries: Vec::new(),
        }
    }

    fn entry(&mut self, image: usize) -> &mut [f64; 3] {
        if self.slot[image] == u32::MAX {
            self.slot[image] = self.entries.len() as u32;
            self.entries.push((image, [0.; 3]));
        }
        &mut self.entries[self.slot[image] as usize].1
    }

    fn get(&self, image: usize) -> [f64; 3] {
        match self.slot[image] {
            u32::MAX => [0.; 3],
            at => self.entries[at as usize].1,
        }
    }

    fn clear(&mut self) {
        for (image, _) in self.entries.drain(..) {
            self.slot[image] = u32::MAX;
        }
    }
}

/// A factor of a cell function: the other image, its distance from the point, the confocal
/// coordinate, the separation of the pair, the step and its slope.
struct Factor {
    image: usize,
    distance: f64,
    u: f64,
    separation: f64,
    step: f64,
    slope: f64,
}

/// For every factor, the product of the steps of all the others, each multiplied left to right
/// as a plain product is (so the bits are those of one product per factor). A lane starts from
/// the product of the steps before its own, and the lanes of a block run side by side.
fn others_of(factors: &[Factor], steps: &mut Vec<f64>, others: &mut Vec<f64>) {
    steps.clear();
    steps.extend(factors.iter().map(|f| f.step));
    others.clear();
    let mut prefix = 1.;
    for &s in steps.iter() {
        others.push(prefix);
        prefix *= s;
    }
    let mut blocks = others.chunks_exact_mut(LANES);
    let mut first = 0;
    for block in &mut blocks {
        let mut lanes: [f64; LANES] = std::array::from_fn(|l| block[l]);
        // Inside the block a lane takes the steps after its own.
        for i in 1..LANES {
            let s = steps[first + i];
            for lane in &mut lanes[..i] {
                *lane *= s;
            }
        }
        for &s in &steps[first + LANES..] {
            for lane in &mut lanes {
                *lane *= s;
            }
        }
        block.copy_from_slice(&lanes);
        first += LANES;
    }
    for (l, value) in blocks.into_remainder().iter_mut().enumerate() {
        for &s in &steps[first + l + 1..] {
            *value *= s;
        }
    }
}

/// Per-thread scratch space reused across grid points in [`weight_derivatives_into`],
/// avoiding repeated `O(images.len())` slot-table allocations per point.
pub(super) struct WeightScratch {
    partition: PartitionKind,
    reach: f64,
    delley_cutoff: f64,
    image_numbers: Vec<u8>,
    densities_by_z: Vec<Option<Arc<FreeAtomDensity>>>,
    dtotal: Sparse,
    slope: Sparse,
    local: Sparse,
    r_own: Vec<f64>,
    active: Vec<(usize, f64)>,
    cand_r: Vec<(usize, f64)>,
    nearest: Vec<(usize, f64)>,
    factors: Vec<Factor>,
    steps: Vec<f64>,
    products: Vec<f64>,
    keys: Vec<usize>,
    out: Vec<(usize, [f64; 3])>,
}

impl WeightScratch {
    pub(super) fn for_grid<R: MolecularReal>(grid: &PeriodicGrid<R>) -> Self {
        let cell_numbers: Vec<u8> = grid.rules.iter().map(|r| r.z).collect();
        let reach = effective_ssf_reach(&cell_numbers, grid.partition);
        let mut densities_by_z: Vec<Option<Arc<FreeAtomDensity>>> = vec![None; 128];
        if matches!(
            grid.partition,
            PartitionKind::Delley | PartitionKind::DelleyR2
        ) {
            for &z in &cell_numbers {
                if densities_by_z[usize::from(z)].is_none() {
                    densities_by_z[usize::from(z)] = Some(free_atom_density(z));
                }
            }
        }
        Self {
            partition: grid.partition,
            reach,
            delley_cutoff: grid.delley_cutoff,
            image_numbers: grid.image_numbers.clone(),
            densities_by_z,
            dtotal: Sparse::new(grid.images.len()),
            slope: Sparse::new(grid.images.len()),
            local: Sparse::new(grid.images.len()),
            r_own: Vec::new(),
            active: Vec::new(),
            cand_r: Vec::new(),
            nearest: Vec::new(),
            factors: Vec::new(),
            steps: Vec::new(),
            products: Vec::new(),
            keys: Vec::new(),
            out: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub(super) fn new(images: usize) -> Self {
        Self {
            partition: PartitionKind::Ssf,
            reach: SKIP,
            delley_cutoff: DELLEY_PERIODIC_CUTOFF,
            image_numbers: vec![1u8; images],
            densities_by_z: vec![None; 128],
            dtotal: Sparse::new(images),
            slope: Sparse::new(images),
            local: Sparse::new(images),
            r_own: Vec::new(),
            active: Vec::new(),
            cand_r: Vec::new(),
            nearest: Vec::new(),
            factors: Vec::new(),
            steps: Vec::new(),
            products: Vec::new(),
            keys: Vec::new(),
            out: Vec::new(),
        }
    }
}

/// The derivative of the normalized weight of the owner (a cell atom, image `own`) at `point`
/// carried by that atom, with respect to every image it depends on: `(image, d/dx)`, written into
/// `scratch.out` using reusable per-thread scratch tables.
pub(super) fn weight_derivatives_into<'a>(
    images: &[[f64; 3]],
    sorted_own: &[(f64, usize)],
    point: [f64; 3],
    own: usize,
    scratch: &'a mut WeightScratch,
) -> &'a [(usize, [f64; 3])] {
    scratch.out.clear();
    let rr = distance(point, images[own]);

    if matches!(
        scratch.partition,
        PartitionKind::Delley | PartitionKind::DelleyR2
    ) {
        let power = if scratch.partition == PartitionKind::DelleyR2 {
            2
        } else {
            0
        };
        let r_cut = scratch.delley_cutoff;
        if rr >= r_cut || (power > 0 && rr < 1e-8) {
            return &scratch.out;
        }
        let end = sorted_own.partition_point(|&(dist, _)| dist < rr + r_cut);
        let cands = &sorted_own[..end];
        let mut total = 0.0_f64;
        let mut own_g = 0.0_f64;
        let mut own_dp_move = [0.0_f64; 3];
        let mut sum_dp_move = [0.0_f64; 3];
        scratch.dtotal.clear();
        scratch.slope.clear();
        for &(_, j) in cands {
            let d: [f64; 3] = std::array::from_fn(|k| point[k] - images[j][k]);
            let rj = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if rj >= r_cut {
                continue;
            }
            if power > 0 && rj < 1e-8 {
                return &scratch.out;
            }
            let zj = scratch.image_numbers[j];
            let dens = scratch.densities_by_z[usize::from(zj)]
                .as_ref()
                .expect("Delley density");
            let (g, dg) = dens.weight_and_slope(rj, power, Some(r_cut));
            if g <= 0.0 && dg == 0.0 {
                continue;
            }
            let inv_r = 1.0 / rj.max(1e-300);
            let u = [d[0] * inv_r, d[1] * inv_r, d[2] * inv_r];
            let dp_rj = [-dg * u[0], -dg * u[1], -dg * u[2]];
            total += g;
            let dt = scratch.dtotal.entry(j);
            for k in 0..3 {
                dt[k] += dp_rj[k];
                sum_dp_move[k] += dg * u[k];
            }
            if j == own {
                own_g = g;
                let s = scratch.slope.entry(j);
                for k in 0..3 {
                    s[k] += dp_rj[k];
                    own_dp_move[k] = dg * u[k];
                }
            }
        }
        if total <= 0.0 {
            return &scratch.out;
        }
        // Point moves with `own`: add d/d(point) terms to `own`.
        let dt_own = scratch.dtotal.entry(own);
        let s_own = scratch.slope.entry(own);
        for k in 0..3 {
            dt_own[k] += sum_dp_move[k];
            s_own[k] += own_dp_move[k];
        }
        let inv_t = 1.0 / total;
        let inv_t2 = own_g / (total * total);
        for &(j, dt) in &scratch.dtotal.entries {
            let sp = scratch.slope.get(j);
            let grad: [f64; 3] = std::array::from_fn(|k| sp[k] * inv_t - dt[k] * inv_t2);
            if grad[0] != 0.0 || grad[1] != 0.0 || grad[2] != 0.0 {
                scratch.out.push((j, grad));
            }
        }
        return &scratch.out;
    }

    let reach = scratch.reach;
    let kind = scratch.partition;
    let d_nearest = sorted_own
        .iter()
        .find(|&&(_, j)| j != own)
        .map_or(f64::INFINITY, |&(d, _)| d);
    if d_nearest >= (1. + reach) * rr {
        return &scratch.out;
    }
    let own_end = sorted_own.partition_point(|&(dist, _)| dist < (1. + reach) * rr);
    let own_cands = &sorted_own[..own_end];
    scratch.r_own.clear();
    scratch.r_own.reserve(own_cands.len());
    let mut rmin = f64::INFINITY;
    for &(_, j) in own_cands {
        let d = if j == own {
            rr
        } else {
            distance(point, images[j])
        };
        scratch.r_own.push(d);
        rmin = rmin.min(d);
    }
    scratch.active.clear();
    let mut rfar = 0.0_f64;
    for (idx, &(_, j)) in own_cands.iter().enumerate() {
        if scratch.r_own[idx] < reach * rmin {
            scratch.active.push((j, scratch.r_own[idx]));
            rfar = rfar.max(scratch.r_own[idx]);
        }
    }
    let comp_end = sorted_own.partition_point(|&(dist, _)| dist < rr + reach * rfar);
    scratch.cand_r.clear();
    scratch.cand_r.reserve(comp_end);
    for (idx, &(_, j)) in own_cands.iter().enumerate() {
        if scratch.r_own[idx] < reach * rfar {
            scratch.cand_r.push((j, scratch.r_own[idx]));
        }
    }
    for &(_, j) in &sorted_own[own_end..comp_end] {
        let d = distance(point, images[j]);
        if d < reach * rfar {
            scratch.cand_r.push((j, d));
        }
    }
    let unit = |j: usize, rj: f64| -> [f64; 3] {
        std::array::from_fn(|k| (point[k] - images[j][k]) / rj.max(1e-300))
    };
    scratch.nearest.clear();
    scratch.nearest.extend_from_slice(&scratch.cand_r);
    if scratch.nearest.len() > NEAREST {
        scratch
            .nearest
            .select_nth_unstable_by(NEAREST, |a, b| a.1.total_cmp(&b.1));
        scratch.nearest.truncate(NEAREST);
    }
    scratch.nearest.sort_by(|a, b| a.1.total_cmp(&b.1));
    scratch.dtotal.clear();
    scratch.slope.clear();
    let mut total = 0.;
    let mut own_value = 0.;
    let active_len = scratch.active.len();
    for idx in 0..active_len {
        let (j, rj) = scratch.active[idx];
        let zj = scratch.image_numbers[j];
        scratch.local.clear();
        scratch.factors.clear();
        let mut zeroed = false;
        for &(c, rc) in &scratch.nearest {
            if c == j || rc >= reach * rj {
                continue;
            }
            let d = distance(images[j], images[c]);
            if d <= 1e-300 {
                continue;
            }
            let a_jc = becke_shift(zj, scratch.image_numbers[c], kind);
            if shifted_step((rj - rc) / d, a_jc) == 0. {
                zeroed = true;
                break;
            }
        }
        let v = if zeroed {
            0.
        } else {
            let mut factor_zero = false;
            for &(c, rc) in &scratch.cand_r {
                if c == j || rc >= reach * rj {
                    continue;
                }
                let d = distance(images[j], images[c]);
                if d <= 1e-300 {
                    continue;
                }
                let u = (rj - rc) / d;
                let a_jc = becke_shift(zj, scratch.image_numbers[c], kind);
                let (value, slope) = shifted_step_and_slope(u, a_jc);
                if value == 0. {
                    factor_zero = true;
                    break;
                }
                if value != 1. || slope != 0. {
                    scratch.factors.push(Factor {
                        image: c,
                        distance: rc,
                        u,
                        separation: d,
                        step: value,
                        slope,
                    });
                }
            }
            if factor_zero {
                0.
            } else {
                let value: f64 = scratch.factors.iter().map(|f| f.step).product();
                if value == 0. {
                    0.
                } else {
                    others_of(&scratch.factors, &mut scratch.steps, &mut scratch.products);
                    for (factor, &others) in scratch.factors.iter().zip(scratch.products.iter()) {
                        if factor.slope == 0. {
                            continue;
                        }
                        let ds = factor.slope * others;
                        if ds == 0. {
                            continue;
                        }
                        let (c, rc, u, d) =
                            (factor.image, factor.distance, factor.u, factor.separation);
                        let e: [f64; 3] =
                            std::array::from_fn(|k| (images[j][k] - images[c][k]) / d.max(1e-300));
                        let (uj, uc) = (unit(j, rj), unit(c, rc));
                        let targets = [
                            Some(own),
                            (j != own).then_some(j),
                            (c != own && c != j).then_some(c),
                        ];
                        for b in targets.into_iter().flatten() {
                            let mut du = [0.; 3];
                            for k in 0..3 {
                                let (mut dra, mut drc, mut dist) = (0., 0., 0.);
                                if b == own {
                                    dra += uj[k];
                                    drc += uc[k];
                                }
                                if b == j {
                                    dra -= uj[k];
                                    dist += e[k];
                                }
                                if b == c {
                                    drc -= uc[k];
                                    dist -= e[k];
                                }
                                du[k] = (dra - drc) / d - u * dist / d;
                            }
                            let entry = scratch.local.entry(b);
                            for k in 0..3 {
                                entry[k] += ds * du[k];
                            }
                        }
                    }
                    value
                }
            }
        };
        total += v;
        for &(b, d) in &scratch.local.entries {
            let e = scratch.dtotal.entry(b);
            for k in 0..3 {
                e[k] += d[k];
            }
        }
        if j == own {
            own_value = v;
            std::mem::swap(&mut scratch.slope, &mut scratch.local);
        }
    }
    if total == 0. {
        return &scratch.out;
    }
    scratch.keys.clear();
    scratch
        .keys
        .extend(scratch.dtotal.entries.iter().map(|e| e.0));
    scratch
        .keys
        .extend(scratch.slope.entries.iter().map(|e| e.0));
    scratch.keys.sort_unstable();
    scratch.keys.dedup();
    let inv_total = 1. / total;
    let inv_total2 = own_value / (total * total);
    for &b in &scratch.keys {
        let s = scratch.slope.get(b);
        let t = scratch.dtotal.get(b);
        scratch.out.push((
            b,
            std::array::from_fn(|k| s[k] * inv_total - inv_total2 * t[k]),
        ));
    }
    &scratch.out
}

/// The force on each nucleus from the Ewald repulsion `E_nn` (Hartree/Bohr, minus its gradient).
pub(super) fn nuclear_repulsion_forces<R: MolecularReal>(
    solid: &Solid<R>,
    grid: &PeriodicGrid<R>,
) -> Vec<[f64; 3]> {
    let z: Vec<f64> = solid.charges.clone();
    let sa = ALPHA.sqrt();
    let mut force = vec![[0.; 3]; z.len()];
    for (a, rule) in grid.rules.iter().enumerate() {
        for (b, other) in grid.rules.iter().enumerate() {
            let delta: [f64; 3] = std::array::from_fn(|k| rule.center[k] - other.center[k]);
            for t in grid.cell.translations_around(delta, NUCLEAR_REACH) {
                let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                if d < 1e-9 || d >= NUCLEAR_REACH {
                    continue;
                }
                let f = z[a]
                    * z[b]
                    * (libm::erfc(sa * d) / (d * d)
                        + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
                for k in 0..3 {
                    force[a][k] += f * r[k] / d;
                }
            }
        }
    }
    let volume = grid.cell.volume;
    for (_, g) in &solid.es.gvectors {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let (mut re, mut im) = (0., 0.);
        let phases: Vec<f64> = grid
            .rules
            .iter()
            .map(|r| g[0] * r.center[0] + g[1] * r.center[1] + g[2] * r.center[2])
            .collect();
        for (a, ph) in phases.iter().enumerate() {
            re += z[a] * ph.cos();
            im += z[a] * ph.sin();
        }
        let prefactor = 4. * PI / volume * (-g2 / (4. * ALPHA)).exp() / g2
            * grid.cell.kernel_factor(*g, g2, None);
        for (a, ph) in phases.iter().enumerate() {
            // -dE/dR_a = -prefactor 2 Re[conj(S) i G z_a e^{i ph}] = 2 prefactor z_a G Im[conj(S) e^{i ph}]
            let imag = re * ph.sin() - im * ph.cos();
            for k in 0..3 {
                force[a][k] += 2. * prefactor * z[a] * g[k] * imag;
            }
        }
    }
    force
}

type Cx<R> = Complex<R>;

/// The derivative `dE_nn/d eps` of the Ewald repulsion with respect to a homogeneous strain.
pub(super) fn nuclear_repulsion_virial<R: MolecularReal>(
    solid: &Solid<R>,
    grid: &PeriodicGrid<R>,
) -> [[f64; 3]; 3] {
    let z: Vec<f64> = solid.charges.clone();
    let sa = ALPHA.sqrt();
    let mut vir = [[0.; 3]; 3];
    for (a, rule) in grid.rules.iter().enumerate() {
        for (b, other) in grid.rules.iter().enumerate() {
            let delta: [f64; 3] = std::array::from_fn(|k| rule.center[k] - other.center[k]);
            for t in grid.cell.translations_around(delta, NUCLEAR_REACH) {
                let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                if d < 1e-9 || d >= NUCLEAR_REACH {
                    continue;
                }
                let f = z[a]
                    * z[b]
                    * (libm::erfc(sa * d) / (d * d)
                        + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
                for i in 0..3 {
                    for k in 0..3 {
                        vir[i][k] -= 0.5 * f * r[i] * r[k] / d;
                    }
                }
            }
        }
    }
    let volume = grid.cell.volume;
    for (_, g) in &solid.es.gvectors {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let (mut re, mut im) = (0., 0.);
        for (a, rule) in grid.rules.iter().enumerate() {
            let ph = g[0] * rule.center[0] + g[1] * rule.center[1] + g[2] * rule.center[2];
            re += z[a] * ph.cos();
            im += z[a] * ph.sin();
        }
        let e = 4. * PI / volume * (-g2 / (4. * ALPHA)).exp() / g2
            * (re * re + im * im)
            * grid.cell.kernel_factor(*g, g2, None);
        let truncated = grid
            .cell
            .is_isolated()
            .then(|| grid.cell.truncated_slope(*g, None, ALPHA));
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1. } else { 0. };
                vir[i][k] += e * truncated.map_or(
                    -delta + 2. * g[i] * g[k] / g2 + g[i] * g[k] / (2. * ALPHA),
                    |slope| slope[i][k],
                );
            }
        }
    }
    let total: f64 = z.iter().sum();
    for (i, row) in vir.iter_mut().enumerate() {
        row[i] += grid
            .cell
            .background(PI * total * total / (2. * ALPHA * volume));
    }
    vir
}

/// Whether the occupations of any block fill a degenerate level only in part: the density matrix
/// then picks one combination of the multiplet and is not invariant under the space group, so its
/// sums over the irreducible points are not those of the whole grid.
fn splits_a_multiplet<R: MolecularReal>(state: &State<R>) -> bool {
    state
        .occupations
        .iter()
        .zip(&state.eigenvalues)
        .any(|(f, e)| {
            f.windows(2).zip(e.windows(2)).any(|(f, e)| {
                (f[0] - f[1]).report().abs() > 1e-8 && (e[1] - e[0]).report().abs() < 1e-5
            })
        })
}

/// One point sweep of the derivative: the points it visits (the irreducible points of `sym`, or
/// every point), the blocks whose bands it differentiates, and whether it carries the terms of the
/// whole density (explicit fields, energy density).
pub(super) struct SweepSet<'a> {
    pub(super) sym: Option<&'a super::grid::Symmetric>,
    pub(super) blocks: Vec<usize>,
    pub(super) global: bool,
}

/// The sweeps of a derivative on a k mesh of the space group `sym` (`active[k]`: the little group
/// of k-point `k` when the state keeps it): the blocks whose little group is the whole group
/// join the sweep of the whole density, blocks with equal little groups share a sweep (the
/// basis-function derivatives at a point are computed once for all of them), and the blocks
/// without an active little group sweep every point.
pub(super) fn k_mesh_sets<'a, R: MolecularReal>(
    sym: &'a super::grid::Symmetric,
    active: &[Option<&'a super::solid::KGroup<R>>],
    channels: usize,
) -> Vec<SweepSet<'a>> {
    let nk = active.len();
    let blocks_of = |k: usize| (0..channels).map(move |c| c * nk + k);
    let mut sets = vec![SweepSet {
        sym: Some(sym),
        blocks: vec![],
        global: true,
    }];
    let mut plain = SweepSet {
        sym: None,
        blocks: vec![],
        global: false,
    };
    let mut groups: Vec<(&'a super::solid::KGroup<R>, Vec<usize>)> = vec![];
    for (k, entry) in active.iter().enumerate() {
        match entry {
            None => plain.blocks.extend(blocks_of(k)),
            Some(kg) if kg.ops.len() == sym.len() && kg.sub.irr == sym.irr => {
                sets[0].blocks.extend(blocks_of(k));
            }
            Some(kg) => match groups.iter_mut().find(|(g, _)| g.ops == kg.ops) {
                Some((_, blocks)) => blocks.extend(blocks_of(k)),
                None => groups.push((kg, blocks_of(k).collect())),
            },
        }
    }
    if !plain.blocks.is_empty() {
        sets.push(plain);
    }
    for (kg, blocks) in groups {
        sets.push(SweepSet {
            sym: Some(&kg.sub),
            blocks,
            global: false,
        });
    }
    sets
}

/// The analytic forces (Hartree/Bohr) of the converged `state`.
pub fn forces<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    basis: &Basis,
) -> Result<Vec<[f64; 3]>> {
    Ok(derivatives(solid, state, basis, false)?.0)
}

/// Which terms of the energy functional [`derivatives_of`] differentiates at fixed orbital
/// coefficients: the whole functional of a converged state, or one piece of the energy of a
/// generalized (variational) density, each pass fed by a pseudo-state whose bands are the
/// eigenvectors of one symmetric matrix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    /// Every term, the Ewald repulsion of the nuclei included.
    All,
    /// The kinetic energy (with its scalar-relativistic kernel) and the nuclear attraction.
    OneBody,
    /// The overlap term alone: the bands carry minus the energy-weighted density.
    Overlap,
    /// The Hartree energy of the state's density (potential `hartree`, density `adjoint_density`).
    Hartree,
    /// A grid functional `sum_g w_g F(rho_g)` at fixed density matrix: the state's `scalar` is
    /// `dF/drho` (it multiplies the density of the state's bands) and its `energy_density` the
    /// integrand `F` the partition weights are differentiated against. No kinetic, nuclear or
    /// Hartree term.
    Field,
    /// The spin-orbit energy of the density of the state's bands (a spinor pass): no kinetic,
    /// nuclear or Hartree term.
    SpinOrbit,
}

impl Part {
    pub(super) fn kernel(self) -> bool {
        matches!(self, Part::All | Part::OneBody)
    }
    pub(super) fn nuclear(self) -> bool {
        matches!(self, Part::All | Part::OneBody)
    }
    pub(super) fn hartree(self) -> bool {
        matches!(self, Part::All | Part::Hartree)
    }
    pub(super) fn spin_orbit(self) -> bool {
        matches!(self, Part::All | Part::OneBody | Part::SpinOrbit)
    }
}

/// The analytic forces (Hartree/Bohr) and, when asked, the stress `(1/V) dE/d eps` (Hartree/Bohr^3)
/// of the converged `state`.
pub fn derivatives<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    basis: &Basis,
    stress: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    derivatives_of(solid, state, basis, stress, Part::All)
}

/// [`derivatives`] of one [`Part`] of the energy functional (a part other than `All` has no
/// stress and leaves the Ewald repulsion out).
pub fn derivatives_of<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    basis: &Basis,
    stress: bool,
    part: Part,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    let (forces, sigma) = derivatives_core(solid, &[(state, part)], basis, stress, None)?;
    Ok((forces, sigma))
}

/// The forces (and, for a single pass of the whole functional, the stress) of one or several
/// passes in one sweep of the grid. Each pass is a state and the [`Part`] of the energy it
/// differentiates; the image loop (the Hessian of every basis function in reach, the dominant cost)
/// is linear in the per-point vectors of the passes, so it runs once on their sum, and the
/// partition-weight derivative runs once on the sum of their integrands.
///
/// The stress of one pass of the whole functional is complete. The stress of several passes (a
/// variational state) is the sum of the sweeps; the caller supplies in `explicit_virial` the strain
/// derivative (Hartree) of everything the sweep does not see (the Ewald structure terms of its
/// Coulomb forms, the nuclear repulsion, the Madelung constant), which replaces the whole-functional
/// explicit terms, and the tensor returned is that of the sum.
pub(super) fn derivatives_core<R: MolecularReal>(
    solid: &Solid<R>,
    passes: &[(&State<R>, Part)],
    basis: &Basis,
    stress: bool,
    explicit_virial: Option<[[f64; 3]; 3]>,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    derivatives_sweep(solid, passes, basis, stress, explicit_virial, true)
}

/// [`derivatives_core`] with the choice of the space-group shortcuts: `symmetric = false` sweeps
/// every point and k-point and applies no group average, as a pass whose density matrix is not
/// invariant under the group (a transition density) needs.
pub(super) fn derivatives_sweep<R: MolecularReal>(
    solid: &Solid<R>,
    passes: &[(&State<R>, Part)],
    basis: &Basis,
    stress: bool,
    explicit_virial: Option<[[f64; 3]; 3]>,
    symmetric: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    derivatives_sweep_given(
        solid,
        passes,
        basis,
        stress,
        explicit_virial,
        symmetric,
        vec![],
    )
}

/// [`derivatives_sweep`] with the exchange-like terms of passes given by the caller (by pass;
/// `None` or a short list: those of the pass's state): the fitted Coulomb forms of a variational
/// state, swept on every point.
pub(super) fn derivatives_sweep_given<R: MolecularReal>(
    solid: &Solid<R>,
    passes: &[(&State<R>, Part)],
    basis: &Basis,
    stress: bool,
    explicit_virial: Option<[[f64; 3]; 3]>,
    symmetric: bool,
    given: Vec<Option<super::exchange::Terms<R>>>,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    let mut given = given.into_iter();
    let whole = explicit_virial.is_none();
    if stress && whole && (passes.len() != 1 || passes[0].1 != Part::All) {
        return Err(crate::invalid(
            "the stress of a part of the energy is not built",
        ));
    }
    let grid = &solid.grid;
    let atoms = grid.rules.len();
    let m = basis.orbitals.len();
    let nk = solid.kpoints.len();
    // The points the sweep visits. On the grid of a space group whose k-points are all their own
    // stars (Gamma, or points the group maps onto themselves) the density matrices are invariant,
    // so the irreducible points, each weighted by its orbit, give a tensor that the average over
    // the group completes; any other state sweeps every point (with the irreducible k-points) and
    // the average completes the star sum of the k-points.
    let sweep: Option<&super::grid::Symmetric> = solid.symmetry_table().filter(|_| {
        symmetric
            && solid.kpoints.len() == solid.full_kpoints.len()
            // The pairs of the exact exchange on a k mesh are reduced by the little groups:
            // their terms are not invariant point by point.
            && !((solid.exact_on_mesh() || solid.fit_on_mesh())
                && passes.iter().any(|(s, _)| s.exchange_fraction != 0.))
            && passes.iter().all(|(state, _)| !splits_a_multiplet(state))
    });
    // A k mesh of the group (the k-points are the irreducible ones, so the whole-grid density
    // sums are not invariant block by block): the blocks whose little group the state keeps
    // sweep the points irreducible under it, with their own orbit weights, and the terms of the
    // whole density (the explicit fields, the energy density) sweep the irreducible points of the
    // space group on the density of the bands; the group average below completes every sum.
    let split: Option<Vec<Option<&super::solid::KGroup<R>>>> = (sweep.is_none()
        && symmetric
        && passes.len() == 1
        && passes[0].1 == Part::All
        && solid.symmetry_table().is_some()
        && passes[0].0.exchange_fraction == 0.
        && !solid.has_hubbard()
        && solid.flip.is_none())
    .then(|| {
        let state = passes[0].0;
        solid.active_k_groups_collinear(&state.coefficients, &state.occupations, state.channels)
    })
    .filter(|active| active.iter().any(|g| g.is_some()));
    let bands_rho: Option<Vec<R>> = split
        .as_ref()
        .map(|active| solid.bands_density(passes[0].0, active));
    let gsym: Option<&super::grid::Symmetric> = if split.is_some() {
        solid.symmetry_table()
    } else {
        sweep
    };
    let n = gsym.map_or(grid.len(), |s| s.irr.len());
    let blocks_total = passes
        .iter()
        .map(|(s, _)| s.channels * nk)
        .max()
        .unwrap_or(0);
    let sets: Vec<SweepSet<'_>> = match &split {
        None => vec![SweepSet {
            sym: sweep,
            blocks: (0..blocks_total).collect(),
            global: true,
        }],
        Some(active) => k_mesh_sets(
            solid.symmetry_table().expect("a split sweep has a group"),
            active,
            passes[0].0.channels,
        ),
    };
    // A point moves with its owner atom, so the terms of the owner's own functions, kernel and
    // fields cancel exactly between the two derivative accumulators. float32 drops them: each is
    // huge near a heavy nucleus and their rounding would be the force. float64 keeps both sums.
    let cancel_own = std::mem::size_of::<R>() == 4;
    let two = R::constant(2.);
    let half = R::constant(0.5);
    let ctx_radius: Vec<f64> = basis
        .orbitals
        .iter()
        .map(|o| match &o.radial {
            mandacaru_basis::Radial::Numerical(t) => t.radius(),
            mandacaru_basis::Radial::Tabulated(t) => {
                t.knots.as_slice().last().copied().unwrap_or(0.)
            }
            _ => f64::INFINITY,
        })
        .collect();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orbital) in basis.orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| ctx_radius[o]).fold(0., f64::max))
        .collect();
    // The reach of an atom's functions and (scalar-relativistic) of its potential.
    let largest: Vec<f64> = largest
        .iter()
        .enumerate()
        .map(|(a, &r)| match basis.zora.get(a) {
            Some(Some(v)) => r.max(v.radius()),
            _ => r,
        })
        .collect();
    let any_kernel = passes.iter().any(|(_, part)| part.kernel());
    // What each pass needs before the sweep: the fields, the exact-exchange terms, the bands in
    // use of each block with their weights and coefficient matrices.
    struct Prep<R: MolecularReal> {
        nuclear_fields: Vec<Vec<[R; 3]>>,
        hartree_fields: Vec<Vec<[R; 3]>>,
        /// The nuclear and Hartree fields contracted with the density (float64); the dense
        /// fields above are then empty.
        sources: Option<super::ewald::ForceSources<R>>,
        exact: Option<super::exchange::Terms<R>>,
        used: Vec<Vec<usize>>,
        wf: Vec<Vec<R>>,
        cmat: Vec<nalgebra::DMatrix<Cx<R>>>,
        blocks: usize,
        /// The overlap response of the `+U` energy per block (`dE_U = sum tr[Z dS]`): it joins
        /// the energy-weighted density with the opposite sign.
        hubbard: Option<Vec<nalgebra::DMatrix<Cx<R>>>>,
    }
    let preps: Vec<Prep<R>> = passes
        .iter()
        .map(|&(state, part)| {
            let blocks = state.channels * nk;
            let sources = solid.es.force_sources(
                grid,
                part.nuclear().then_some(&solid.charges[..]),
                part.hartree().then_some(&state.adjoint_density[..]),
                gsym,
            );
            let nuclear_fields = if sources.is_some() {
                vec![]
            } else if part.nuclear() {
                solid.es.nuclear_fields_at(grid, &solid.charges, gsym)
            } else {
                vec![vec![[R::ZERO; 3]; n]; atoms]
            };
            let hartree_fields = if sources.is_some() {
                vec![]
            } else if part.hartree() {
                solid
                    .es
                    .hartree_fields_at(grid, &state.adjoint_density, gsym)
            } else {
                vec![vec![[R::ZERO; 3]; n]; atoms]
            };
            // A pseudo-state of a quadratic form may carry a negative fraction.
            let exact = match given.next().flatten() {
                Some(terms) => Some(terms),
                None if state.exchange_fraction != 0. => {
                    Some(solid.exchange_terms(state, gsym, stress)?)
                }
                None => None,
            };
            let used: Vec<Vec<usize>> = (0..blocks)
                .map(|b| {
                    (0..m)
                        .filter(|&i| state.occupations[b][i].mag() > R::constant(1e-14))
                        .collect()
                })
                .collect();
            let wf: Vec<Vec<R>> = (0..blocks)
                .map(|b| {
                    let k = b % nk;
                    used[b]
                        .iter()
                        .map(|&i| R::constant(solid.kpoints[k].weight) * state.occupations[b][i])
                        .collect()
                })
                .collect();
            let cmat: Vec<nalgebra::DMatrix<Cx<R>>> = (0..blocks)
                .map(|b| {
                    nalgebra::DMatrix::from_fn(m, used[b].len(), |a, i| {
                        state.coefficients[b][(a, used[b][i])]
                    })
                })
                .collect();
            Ok(Prep {
                nuclear_fields,
                hartree_fields,
                sources,
                exact,
                used,
                wf,
                cmat,
                blocks,
                hubbard: if part == Part::All {
                    solid.hubbard_response(state)?
                } else {
                    None
                },
            })
        })
        .collect::<Result<_>>()?;
    let sorted_images = sorted_images_by_atom(grid);
    // Precompute per-atom lattice translations and k-point Bloch phases once for all grid points
    // (reusing `bloch.atom_translations` whenever ZORA does not extend past the orbital reach),
    // eliminating per-point `translations_around` allocations and `cos`/`sin` recomputation.
    let atom_search_r: Vec<f64> = (0..atoms)
        .map(|at| {
            let zora_r = if any_kernel {
                basis
                    .zora
                    .get(at)
                    .and_then(|opt| opt.as_ref())
                    .map_or(0.0, |pot| pot.radius())
            } else {
                0.0
            };
            largest[at].max(zora_r)
        })
        .collect();
    let atom_ts: Vec<Vec<super::lattice::Translation>> = (0..atoms)
        .map(|at| {
            if atom_search_r[at] <= largest[at] && !solid.bloch.atom_translations[at].is_empty() {
                solid.bloch.atom_translations[at].clone()
            } else {
                let c = grid.rules[at].center;
                let mut r_cell = 0.0_f64;
                for p in &grid.points {
                    let d = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2))
                        .sqrt();
                    if d > r_cell {
                        r_cell = d;
                    }
                }
                grid.cell
                    .translations_around([0.0; 3], atom_search_r[at] + r_cell)
            }
        })
        .collect();
    let atom_phases: Vec<Vec<Vec<Cx<R>>>> = atom_ts
        .iter()
        .map(|ts| {
            ts.iter()
                .map(|t| {
                    solid
                        .kpoints
                        .iter()
                        .map(|k| {
                            let angle = 2.
                                * PI
                                * (0..3).map(|i| k.fraction[i] * t.n[i] as f64).sum::<f64>();
                            Cx::new(R::constant(angle.cos()), R::constant(angle.sin()))
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let blocks_max = preps.iter().map(|p| p.blocks).max().unwrap_or(0);
    let chunk = 256;
    // A chunk's gradient and tensor, and per pass the weighted density at its points (empty
    // where the fields are dense).
    type Out<R> = (Vec<[R; 3]>, [[R; 3]; 3], Vec<Vec<R>>);
    // The chunks of every sweep set, in the order of the sets.
    let tasks: Vec<(usize, usize)> = sets
        .iter()
        .enumerate()
        .flat_map(|(s, set)| {
            let points = set.sym.map_or(grid.len(), |y| y.irr.len());
            (0..points.div_ceil(chunk)).map(move |c| (s, c))
        })
        .collect();
    let parts: Vec<Result<Out<R>>> = tasks
        .into_par_iter()
        .map_init(
            || WeightScratch::for_grid(grid),
            |weight_scratch, (set_index, block_index)| {
            solid.ctx.check_cancelled()?;
            let set = &sets[set_index];
            let sweep = set.sym;
            let n = sweep.map_or(grid.len(), |s| s.irr.len());
            let mut in_set = vec![false; blocks_max];
            set.blocks.iter().for_each(|&b| in_set[b] = true);
            let first = block_index * chunk;
            let count = chunk.min(n - first);
            let mut dedr = vec![[R::ZERO; 3]; atoms];
            let mut dedr_other = vec![[R::ZERO; 3]; atoms];
            let mut vir = [[R::ZERO; 3]; 3];
            // Band values at the chunk, per pass and block, evaluated from real-space orbitals
            // once per chunk across all k-points.
            let chunk_pts: Vec<usize> = match sweep {
                Some(s) => s.irr[first..first + count]
                    .iter()
                    .map(|&p| p as usize)
                    .collect(),
                None => (first..first + count).collect(),
            };
            let real = solid.bloch.eval_real(grid, &chunk_pts, true);
            let mut k_chunk: Vec<Option<super::bloch::Bloch<R>>> =
                (0..nk).map(|_| None).collect();
            for b in 0..blocks_max {
                let k = b % nk;
                let need_hubbard = preps.iter().any(|p| b < p.blocks && p.hubbard.is_some());
                if (in_set[b] || need_hubbard) && k_chunk[k].is_none() {
                    let mut buf = super::bloch::Bloch::zeros([0.; 3], 0, 0, false, false);
                    solid.bloch.project_k(&real, k, &mut buf);
                    k_chunk[k] = Some(buf);
                }
            }
            type Bands<R> = (nalgebra::DMatrix<R>, nalgebra::DMatrix<R>);
            let mut psi: Vec<Vec<Bands<R>>> = vec![];
            let mut dpsi: Vec<Vec<[Bands<R>; 3]>> = vec![];
            for prep in &preps {
                let mut p_psi = vec![];
                let mut p_dpsi = vec![];
                for b in 0..prep.blocks {
                    if !in_set[b] {
                        p_psi.push((
                            nalgebra::DMatrix::zeros(0, 0),
                            nalgebra::DMatrix::zeros(0, 0),
                        ));
                        p_dpsi.push(std::array::from_fn(|_| {
                            (
                                nalgebra::DMatrix::zeros(0, 0),
                                nalgebra::DMatrix::zeros(0, 0),
                            )
                        }));
                        continue;
                    }
                    let bl = k_chunk[b % nk].as_ref().expect("k chunk built");
                    p_psi.push(bl.value.bands(&prep.cmat[b]));
                    p_dpsi.push(std::array::from_fn(|i| {
                        bl.gradient[i].bands(&prep.cmat[b])
                    }));
                }
                psi.push(p_psi);
                dpsi.push(p_dpsi);
            }
            // The `+U` overlap response at the chunk: the Bloch sums of every function and
            // `Z conj(phi)` per block.
            type Pair<R> = (nalgebra::DMatrix<Cx<R>>, nalgebra::DMatrix<Cx<R>>);
            let hubbard_sums: Vec<Vec<Option<Pair<R>>>> = preps
                .iter()
                .map(|prep| {
                    (0..prep.blocks)
                        .map(|b| {
                            prep.hubbard.as_ref().map(|z| {
                                let value = &k_chunk[b % nk].as_ref().expect("k chunk built").value;
                                let phi = nalgebra::DMatrix::from_fn(m, count, |i, g| {
                                    Cx::new(
                                        value.re[(i, g)],
                                        value.im.as_ref().map_or(R::ZERO, |im| im[(i, g)]),
                                    )
                                });
                                let conjugate = phi.map(|v| v.conj());
                                let zphi = &z[b] * conjugate;
                                (phi, zphi)
                            })
                        })
                        .collect()
                })
                .collect();
            // The reciprocal part of the total field of the atoms at the chunk's points.
            let totals: Vec<Option<&[[R; 3]]>> = preps
                .iter()
                .map(|p| {
                    let source = p.sources.as_ref().filter(|_| set.global);
                    source.map(|s| s.total_fields(first, count))
                })
                .collect();
            let mut weighted: Vec<Vec<R>> = vec![vec![]; preps.len()];
            let mut near = super::ewald::NearScratch::new(solid.es.lmax, atoms);
            for g in 0..count {
                // The position in the sweep (the index of the fields) and the grid point.
                let pos = first + g;
                let point = sweep.map_or(pos, |s| s.irr[pos] as usize);
                let owner = grid.owner[point] as usize;
                let p = grid.points[point];
                // An irreducible point stands for its whole orbit.
                let w = match sweep {
                    Some(s) => grid.weight[point] * R::constant(s.mult[pos]),
                    None => grid.weight[point],
                };
                let kernel_g = if !any_kernel {
                    R::ZERO
                } else if solid.kernel.is_empty() {
                    R::ONE
                } else {
                    solid.kernel[point]
                };
                // The per-block vectors of every pass, summed into one set: the image loop is
                // linear in them.
                let mut xs: Vec<Vec<Cx<R>>> =
                    vec![vec![Cx::new(R::ZERO, R::ZERO); m]; blocks_max];
                let mut ys: Vec<[Vec<Cx<R>>; 3]> = (0..blocks_max)
                    .map(|_| std::array::from_fn(|_| vec![Cx::new(R::ZERO, R::ZERO); m]))
                    .collect();
                let mut per_pass: Vec<(R, R, R, R)> = Vec::with_capacity(passes.len());
                for (ip, &(state, part)) in passes.iter().enumerate() {
                    let prep = &preps[ip];
                    let pass_kernel = if part.kernel() { kernel_g } else { R::ZERO };
                    let nuclear_g = if part.nuclear() {
                        solid.es.nuclear[point]
                    } else {
                        R::ZERO
                    };
                    let mut rho_g = R::ZERO;
                    let mut kin = R::ZERO;
                    let mut ovl = R::ZERO;
                    for b in 0..prep.blocks {
                        if !in_set[b] {
                            continue;
                        }
                        let ch = b / nk;
                        let s = state.scalar[ch][point] + state.hartree[point] + nuclear_g;
                        let u: [R; 3] = if state.vector.get(ch).is_none_or(|v| v[0].is_empty()) {
                            [R::ZERO; 3]
                        } else {
                            std::array::from_fn(|i| state.vector[ch][i][point])
                        };
                        let tau = if state.tau_slope.is_empty() {
                            R::ZERO
                        } else {
                            state.tau_slope[ch][point]
                        };
                        let mut a0 = vec![Cx::new(R::ZERO, R::ZERO); m];
                        let mut a1: [Vec<Cx<R>>; 3] =
                            std::array::from_fn(|_| vec![Cx::new(R::ZERO, R::ZERO); m]);
                        let mut b0 = vec![Cx::new(R::ZERO, R::ZERO); m];
                        let mut ax = vec![Cx::new(R::ZERO, R::ZERO); m];
                        for (i, &band) in prep.used[b].iter().enumerate() {
                            let f = prep.wf[b][i];
                            let fe = f * state.eigenvalues[b][band];
                            let v = Cx::new(psi[ip][b].0[(g, i)], psi[ip][b].1[(g, i)]);
                            rho_g += f * v.norm_sqr();
                            ovl += fe * v.norm_sqr();
                            let dv: [Cx<R>; 3] = std::array::from_fn(|c| {
                                Cx::new(dpsi[ip][b][c].0[(g, i)], dpsi[ip][b][c].1[(g, i)])
                            });
                            for c in 0..3 {
                                kin += half * f * dv[c].norm_sqr();
                            }
                            if let Some(ex) = &prep.exact {
                                // The exchange operator acting on the band, conjugated like `s psi`.
                                let action =
                                    Cx::new(ex.action[b].0[(point, i)], ex.action[b].1[(point, i)]);
                                for mu in 0..m {
                                    ax[mu] +=
                                        prep.cmat[b][(mu, i)] * action.conj() * Cx::new(f, R::ZERO);
                                }
                            }
                            for mu in 0..m {
                                let coefficient = prep.cmat[b][(mu, i)];
                                a0[mu] += coefficient * v.conj() * Cx::new(f, R::ZERO);
                                b0[mu] += coefficient * v.conj() * Cx::new(fe, R::ZERO);
                                for c in 0..3 {
                                    a1[c][mu] += coefficient * dv[c].conj() * Cx::new(f, R::ZERO);
                                }
                            }
                        }
                        if let Some(x) = prep.exact.as_ref().and_then(|ex| ex.ao.as_ref()) {
                            // A localized fit's action on the basis functions.
                            let im = prep.exact.as_ref().and_then(|ex| ex.ao_im.as_ref());
                            for mu in 0..m {
                                let y = im.map_or(R::ZERO, |v| v[b][(point, mu)]);
                                ax[mu] += Cx::new(x[b][(point, mu)], y);
                            }
                        }
                        if let Some((phi, zphi)) = &hubbard_sums[ip][b] {
                            for mu in 0..m {
                                b0[mu] -= zphi[(mu, g)];
                                ovl -= (phi[(mu, g)] * zphi[(mu, g)]).re;
                            }
                        }
                        for mu in 0..m {
                            let mut t = a0[mu] * Cx::new(s, R::ZERO) - b0[mu] + ax[mu];
                            for c in 0..3 {
                                t += a1[c][mu] * Cx::new(u[c], R::ZERO);
                                ys[b][c][mu] += a0[mu] * Cx::new(two * u[c], R::ZERO)
                                    + a1[c][mu] * Cx::new(pass_kernel + tau, R::ZERO);
                            }
                            xs[b][mu] += t;
                        }
                    }
                    per_pass.push((rho_g, kin, ovl, nuclear_g));
                }
                let kin_kernel: R = passes
                    .iter()
                    .zip(&per_pass)
                    .filter(|((_, part), _)| part.kernel())
                    .map(|(_, v)| v.1)
                    .sum();
                // The images: phase, gradient and Hessian of every function in reach (a sweep
                // without blocks carries only the terms of the whole density).
                for at in 0..(if set.blocks.is_empty() { 0 } else { atoms }) {
                    let c = &grid.rules[at].center;
                    let search_r2 = atom_search_r[at] * atom_search_r[at];
                    let largest_r2 = largest[at] * largest[at];
                    for (ti, t) in atom_ts[at].iter().enumerate() {
                        let q: [f64; 3] = std::array::from_fn(|k| p[k] - t.vector[k]);
                        let dist2_atom: f64 = (0..3).map(|k| (q[k] - c[k]).powi(2)).sum();
                        if dist2_atom > search_r2 {
                            continue;
                        }
                        if let (true, Some(Some(potential))) = (any_kernel, basis.zora.get(at)) {
                            let zora_r = potential.radius();
                            if dist2_atom <= zora_r * zora_r {
                                // The kernel follows the atom image: dk/dR = -k^2/(2c^2) grad V.
                                let image: [f64; 3] =
                                    std::array::from_fn(|k| grid.rules[at].center[k] + t.vector[k]);
                                let (_, dv) = mandacaru_basis::zora_source(potential, p, image);
                                let slope = mandacaru_basis::zora_kernel_slope(kernel_g.report());
                                for j in 0..3 {
                                    let term = w * kin_kernel * R::constant(-slope * dv[j]);
                                    if !(cancel_own && at == owner) {
                                        dedr[at][j] += term;
                                        dedr_other[owner][j] -= term;
                                    }
                                    if stress {
                                        for l in 0..3 {
                                            let sep = image[l] - grid.rules[owner].center[l];
                                            vir[j][l] += term * R::constant(sep);
                                        }
                                    }
                                }
                            }
                        }
                        if dist2_atom > largest_r2 {
                            continue;
                        }
                        let phases = &atom_phases[at][ti];
                        for &o in &by_atom[at] {
                            let orbital = &basis.orbitals[o];
                            let d2: f64 = (0..3).map(|k| (q[k] - orbital.center[k]).powi(2)).sum();
                            if d2 > ctx_radius[o] * ctx_radius[o] {
                                continue;
                            }
                            let qr = q.map(R::constant);
                            let Some((gr, hs)) = orbital.derivatives_in(qr) else {
                                return Err(crate::invalid(
                                    "the second derivatives of this basis function are not available",
                                ));
                            };
                            for &b in &set.blocks {
                                let e = phases[b % nk];
                                let xe = xs[b][o] * e;
                                let ye: [Cx<R>; 3] = std::array::from_fn(|i| ys[b][i][o] * e);
                                for j in 0..3 {
                                    let mut term = -two * (xe.re * gr[j]);
                                    for i in 0..3 {
                                        term -= ye[i].re * hs[i][j];
                                    }
                                    if !(cancel_own && orbital.atom == owner) {
                                        dedr[orbital.atom][j] += w * term;
                                        dedr_other[owner][j] -= w * term;
                                    }
                                    if stress {
                                        for l in 0..3 {
                                            let sep = grid.rules[at].center[l] + t.vector[l]
                                                - grid.rules[owner].center[l];
                                            vir[j][l] += w * term * R::constant(sep);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Explicit fields (nuclei, Hartree, exact exchange) and the integrand of the
                // partition weights, pass by pass.
                let mut f_g = R::ZERO;
                for (ip, &(state, part)) in passes.iter().enumerate() {
                    let prep = &preps[ip];
                    let (rho_g, kin, ovl, nuclear_g) = per_pass[ip];
                    let pass_kernel = if part.kernel() { kernel_g } else { R::ZERO };
                    if !set.global {
                        // A block sweep of a k mesh: its own bands' terms only.
                        f_g += pass_kernel * kin - ovl;
                        continue;
                    }
                    // The whole-density sweep of a k mesh takes the density of the bands.
                    let rho_g = bands_rho.as_ref().map_or(rho_g, |r| r[point]);
                    let wr = w * rho_g;
                    if let (Some(source), Some(total)) = (&prep.sources, &totals[ip]) {
                        let at = (pos, point);
                        solid
                            .es
                            .near_fields(grid, source, at, sweep.is_some(), &mut near);
                        weighted[ip].push(wr);
                        let mut field = total[g];
                        for &(a, fa) in near.entries() {
                            for j in 0..3 {
                                field[j] += fa[j];
                                dedr[a][j] -= wr * fa[j];
                            }
                        }
                        for j in 0..3 {
                            dedr_other[owner][j] += wr * field[j];
                        }
                    } else {
                        for j in 0..3 {
                            let (mut nuc_total, mut hart_total) = (R::ZERO, R::ZERO);
                            for a in (0..atoms).filter(|&a| !(cancel_own && a == owner)) {
                                nuc_total += prep.nuclear_fields[a][pos][j];
                                hart_total += prep.hartree_fields[a][pos][j];
                                dedr[a][j] -= wr * prep.nuclear_fields[a][pos][j]
                                    + half * wr * prep.hartree_fields[a][pos][j];
                            }
                            dedr_other[owner][j] += wr * nuc_total + half * wr * hart_total;
                        }
                    }
                    if let Some(solv) = &state.solvation {
                        for j in 0..3 {
                            dedr_other[owner][j] += wr * R::constant(solv.grad_v_solv_atom[point][j]);
                        }
                    }
                    if let Some(ex) = &prep.exact {
                        for j in 0..3 {
                            let mut total = R::ZERO;
                            for a in (0..atoms).filter(|&a| !(cancel_own && a == owner)) {
                                total += ex.field[a][point][j];
                                dedr[a][j] -= half * w * ex.field[a][point][j];
                            }
                            dedr_other[owner][j] += half * w * total;
                        }
                    }
                    let v_solv_g = state
                        .solvation
                        .as_ref()
                        .map_or(R::ZERO, |s| R::constant(s.v_solv_atom[point]));
                    f_g += state.energy_density[point]
                        + pass_kernel * kin
                        + (nuclear_g + state.hartree[point] + v_solv_g) * rho_g
                        + prep.exact.as_ref().map_or(R::ZERO, |ex| ex.density[point])
                        - ovl;
                }
                // The partition weights: the integrand against the derivative of the weight.
                let factor = grid
                    .weight_over_share(point, R::constant(sweep.map_or(1., |s| s.mult[pos])))
                    * f_g;
                for &(j, d) in weight_derivatives_into(
                    &grid.images,
                    &sorted_images[owner],
                    p,
                    owner,
                    weight_scratch,
                ) {
                    let a = grid.image_of[j] as usize;
                    for k in 0..3 {
                        dedr[a][k] += factor * R::constant(d[k]);
                        if stress {
                            for l in 0..3 {
                                let sep = grid.images[j][l] - grid.rules[owner].center[l];
                                vir[k][l] += factor * R::constant(d[k] * sep);
                            }
                        }
                    }
                }
            }
            for a in 0..atoms {
                for k in 0..3 {
                    dedr[a][k] += dedr_other[a][k];
                }
            }
            Ok((dedr, vir, weighted))
        },
        )
        .collect();
    let mut total = vec![[R::ZERO; 3]; atoms];
    let mut vir = [[R::ZERO; 3]; 3];
    let mut weighted: Vec<Vec<R>> = vec![vec![]; preps.len()];
    for part in parts {
        let (d, v, own) = part?;
        for (all, chunk) in weighted.iter_mut().zip(own) {
            all.extend(chunk);
        }
        for a in 0..atoms {
            for k in 0..3 {
                total[a][k] += d[a][k];
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                vir[i][j] += v[i][j];
            }
        }
    }
    // Every atom's share of the reciprocal fields, against the density of the whole sweep
    // (the global set, whose chunks come in the order of its points).
    for (prep, weights) in preps.iter().zip(&weighted) {
        if let Some(source) = prep.sources.as_ref().filter(|_| !weights.is_empty()) {
            let sym = sets.iter().find(|s| s.global).and_then(|s| s.sym);
            let fields = solid.es.contracted_fields(grid, source, sym, weights);
            for (t, f) in total.iter_mut().zip(fields) {
                for k in 0..3 {
                    t[k] -= f[k];
                }
            }
        }
    }
    // The terms of a density fit that the point sweep does not see.
    for ex in preps.iter().filter_map(|p| p.exact.as_ref()) {
        for (t, d) in total.iter_mut().zip(&ex.direct) {
            for k in 0..3 {
                t[k] += d[k];
            }
        }
    }
    let mut enn = vec![[0.; 3]; atoms];
    for &(state, part) in passes {
        if let Some(b) = state.nonlocal_b {
            let sigma: Vec<R> = (0..grid.len())
                .map(|g| {
                    (0..3)
                        .map(|a| state.total_gradient[a][g] * state.total_gradient[a][g])
                        .sum()
                })
                .collect();
            let owner: Vec<usize> = grid.owner.iter().map(|&o| o as usize).collect();
            let centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();
            let (pair, pair_virial) = super::nonlocal::pair_derivatives(
                &grid.points,
                &solid.weight,
                (&state.adjoint_density, &sigma),
                (b, R::WEIGHT_CUTOFF),
                (&grid.cell, state.nonlocal_reach),
                (&owner, &centers),
            );
            for a in 0..atoms {
                for k in 0..3 {
                    total[a][k] += pair[3 * a + k];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] += pair_virial[i][j];
                }
            }
        }
        if part == Part::All {
            for (e, v) in enn.iter_mut().zip(nuclear_repulsion_forces(solid, grid)) {
                for k in 0..3 {
                    e[k] += v[k];
                }
            }
            if let Some(solv) = &state.solvation {
                let resolved;
                let solv_ref = if solv.forces_ready {
                    solv
                } else if let Some(ws) = solid.solvation.get() {
                    let nk = solid.kpoints.len();
                    let m = solid.m();
                    let mut density_k: Vec<super::solid::Matrix<R>> = (0..nk)
                        .map(|_| super::solid::Matrix::<R>::zeros(m, m))
                        .collect();
                    for (b, (c, occ)) in state
                        .coefficients
                        .iter()
                        .zip(&state.occupations)
                        .enumerate()
                    {
                        let k = b % nk;
                        for (i, &f) in occ.iter().enumerate() {
                            if f.mag() > R::constant(1e-14) {
                                let col = c.column(i);
                                density_k[k] += (col * col.adjoint()) * Complex::new(f, R::ZERO);
                            }
                        }
                    }
                    resolved = ws.evaluate(
                        &solid.ctx,
                        solid,
                        &state.adjoint_density,
                        &density_k,
                        mandacaru_periodic::solvation::REACTION_TOLERANCE,
                    )?;
                    &resolved
                } else {
                    solv
                };
                for (e, nf) in enn.iter_mut().zip(&solv_ref.nuclear_forces) {
                    for k in 0..3 {
                        e[k] += nf[k];
                    }
                }
            }
        }
    }
    // The sums over the irreducible points or k-points are completed by the group average: the
    // force on atom `g a` is the rotated force on atom `a`, the tensor is rotated both ways.
    let group = solid.symmetry_table().filter(|_| symmetric);
    if let Some(sym) = group {
        let inverse = R::constant(1. / sym.len() as f64);
        let mut mean = vec![[R::ZERO; 3]; atoms];
        for (s, partner) in sym.rotations.iter().zip(&sym.atom) {
            for a in 0..atoms {
                let b = partner[a] as usize;
                for i in 0..3 {
                    for j in 0..3 {
                        mean[b][i] += R::constant(s[i][j]) * total[a][j];
                    }
                }
            }
        }
        for (t, m) in total.iter_mut().zip(&mean) {
            for k in 0..3 {
                t[k] = m[k] * inverse;
            }
        }
    }
    let forces = (0..atoms)
        .map(|a| std::array::from_fn(|k| -total[a][k].report() + enn[a][k]))
        .collect();
    if !stress {
        return Ok((forces, None));
    }
    let state = passes[0].0;
    let mut explicit = if whole {
        solid
            .es
            .virial_at(grid, &state.adjoint_density, &solid.charges, gsym)
    } else {
        [[R::ZERO; 3]; 3]
    };
    // Every pass's exact exchange (the whole energy has one pass).
    for ex in preps.iter().filter_map(|p| p.exact.as_ref()) {
        for i in 0..3 {
            for j in 0..3 {
                explicit[i][j] += ex.virial[i][j] + ex.direct_virial[i][j];
            }
        }
    }
    let mut partial: [[R; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| vir[i][j] + explicit[i][j]));
    if let Some(sym) = group {
        let inverse = R::constant(1. / sym.len() as f64);
        let mut mean = [[R::ZERO; 3]; 3];
        for s in &sym.rotations {
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        for l in 0..3 {
                            mean[i][j] += R::constant(s[i][k] * s[j][l]) * partial[k][l];
                        }
                    }
                }
            }
        }
        partial = mean.map(|row| row.map(|v| v * inverse));
    }
    let enn = match explicit_virial {
        None => nuclear_repulsion_virial(solid, grid),
        Some(v) => v,
    };
    // The stress of a chain or a layer is that of its periodic directions, per the volume of the
    // cell as given.
    let volume = grid.cell.given_volume();
    let solv_virial: [[f64; 3]; 3] = if whole {
        match &state.solvation {
            Some(s) if s.forces_ready => s.continuum_virial,
            Some(_) => solid
                .solvation
                .get()
                .and_then(|ws| ws.last_eval())
                .filter(|e| e.forces_ready)
                .map_or([[0.0; 3]; 3], |e| e.continuum_virial),
            None => [[0.0; 3]; 3],
        }
    } else {
        [[0.0; 3]; 3]
    };
    let raw: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (partial[i][j]).report() + enn[i][j] + solv_virial[i][j])
    });
    let raw = grid.cell.periodic_strain(raw);
    let sigma =
        std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (raw[i][j] + raw[j][i]) / volume));
    Ok((forces, Some(sigma)))
}
