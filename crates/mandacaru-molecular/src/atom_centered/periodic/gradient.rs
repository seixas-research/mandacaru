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
    atom_centered::{
        partition::{
            becke_shift, effective_ssf_reach, free_atom_density, shifted_step,
            shifted_step_and_slope, FreeAtomDensity, DELLEY_PERIODIC_CUTOFF,
        },
        quadrature::{
            chunk_bounding_sphere, contiguous_runs, gather_slice_runs_sym_into,
            gather_submatrix_into, min_dist2_to_point, octant_chunks, parallel_range_try_reduce,
            STREAM_BLOCK_SIZE,
        },
    },
    real::MolecularReal,
    scf::linalg::cx_density_matrix,
};
use mandacaru_basis::{shell::group_by_atom, Basis, PartitionKind, RadialMemo};
use mandacaru_math::{
    gemm::{multiply_local, MatrixMut, MatrixRef},
    Result,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::{f64::consts::PI, sync::Arc};

/// Real/imaginary split of an `m x m` Hermitian AO matrix (`im == None` when purely real,
/// enabling the zero-overhead real Gamma `dgemm` fast path).
struct SplitMat<R: MolecularReal> {
    re: DMatrix<R>,
    im: Option<DMatrix<R>>,
    nonzero: bool,
}

impl<R: MolecularReal> SplitMat<R> {
    fn from_complex(mat: &DMatrix<Complex<R>>) -> Self {
        let (rows, cols) = mat.shape();
        let mut any_nz = false;
        let mut any_im = false;
        for z in mat.iter() {
            if z.re != R::ZERO {
                any_nz = true;
            }
            if z.im != R::ZERO {
                any_nz = true;
                any_im = true;
            }
        }
        let re = DMatrix::from_fn(rows, cols, |i, j| mat[(i, j)].re);
        let im = any_im.then(|| DMatrix::from_fn(rows, cols, |i, j| mat[(i, j)].im));
        Self {
            re,
            im,
            nonzero: any_nz,
        }
    }
}

/// Computes `out = M * conj(X)` for `M = m_re + i m_im` (`ma x ma`) and `X = x_re + i x_im`
/// (`ma x cols`, taking the first `cols` columns of `x_re`/`x_im`) via threaded BLAS `multiply`.
/// Returns `true` if `out_im` was populated (`false` when both operands are purely real).
#[allow(clippy::too_many_arguments)]
fn mul_split_conj_into<R: MolecularReal>(
    m_re: &DMatrix<R>,
    m_im: Option<&DMatrix<R>>,
    x_re: &DMatrix<R>,
    x_im: Option<&DMatrix<R>>,
    cols: usize,
    out_re: &mut DMatrix<R>,
    out_im: &mut DMatrix<R>,
) -> bool {
    let ma = m_re.nrows();
    if out_re.nrows() != ma || out_re.ncols() != cols {
        *out_re = DMatrix::zeros(ma, cols);
    }
    let mr = MatrixRef::from_slice(m_re.as_slice(), ma, ma);
    let xr = MatrixRef::from_slice(&x_re.as_slice()[..ma * cols], ma, cols);
    // out_re = m_re * x_re (+ m_im * x_im)
    let _ = multiply_local(
        false,
        mr,
        xr,
        MatrixMut::from_slice(out_re.as_mut_slice(), ma, cols),
        R::ONE,
        R::ZERO,
    );
    match (m_im, x_im) {
        (None, None) => false,
        (Some(mi_m), None) => {
            if out_im.nrows() != ma || out_im.ncols() != cols {
                *out_im = DMatrix::zeros(ma, cols);
            }
            let mi = MatrixRef::from_slice(mi_m.as_slice(), ma, ma);
            let _ = multiply_local(
                false,
                mi,
                xr,
                MatrixMut::from_slice(out_im.as_mut_slice(), ma, cols),
                R::ONE,
                R::ZERO,
            );
            true
        }
        (None, Some(xi_m)) => {
            if out_im.nrows() != ma || out_im.ncols() != cols {
                *out_im = DMatrix::zeros(ma, cols);
            }
            let xi = MatrixRef::from_slice(&xi_m.as_slice()[..ma * cols], ma, cols);
            let _ = multiply_local(
                false,
                mr,
                xi,
                MatrixMut::from_slice(out_im.as_mut_slice(), ma, cols),
                -R::ONE,
                R::ZERO,
            );
            true
        }
        (Some(mi_m), Some(xi_m)) => {
            if out_im.nrows() != ma || out_im.ncols() != cols {
                *out_im = DMatrix::zeros(ma, cols);
            }
            let mi = MatrixRef::from_slice(mi_m.as_slice(), ma, ma);
            let xi = MatrixRef::from_slice(&xi_m.as_slice()[..ma * cols], ma, cols);
            let _ = multiply_local(
                false,
                mi,
                xi,
                MatrixMut::from_slice(out_re.as_mut_slice(), ma, cols),
                R::ONE,
                R::ONE,
            );
            let _ = multiply_local(
                false,
                mi,
                xr,
                MatrixMut::from_slice(out_im.as_mut_slice(), ma, cols),
                R::ONE,
                R::ZERO,
            );
            let _ = multiply_local(
                false,
                mr,
                xi,
                MatrixMut::from_slice(out_im.as_mut_slice(), ma, cols),
                -R::ONE,
                R::ONE,
            );
            true
        }
    }
}

/// Adds the exact-exchange pair-route action `sum_i f_i C_{mu,i} action_{point,i}^*` for active
/// orbitals `active_orbs` (`ma`) across `chunk_pts` (`count`) into `(xs_re, xs_im)` via BLAS.
#[allow(clippy::too_many_arguments)]
fn add_exact_action_into<R: MolecularReal>(
    cmat: &DMatrix<Complex<R>>,
    wf: &[R],
    act_pair: &(DMatrix<R>, DMatrix<R>),
    active_orbs: &[usize],
    chunk_pts: &[usize],
    xs_re: &mut [R],
    xs_im: Option<&mut [R]>,
) {
    let ma = active_orbs.len();
    let n_used = wf.len();
    let count = chunk_pts.len();
    if ma == 0 || n_used == 0 || count == 0 {
        return;
    }
    let mut c_re = DMatrix::<R>::zeros(ma, n_used);
    let mut c_im = DMatrix::<R>::zeros(ma, n_used);
    let mut any_c_im = false;
    for i in 0..n_used {
        for (loc, &mu) in active_orbs.iter().enumerate() {
            let z = cmat[(mu, i)];
            c_re[(loc, i)] = z.re;
            if z.im != R::ZERO {
                any_c_im = true;
                c_im[(loc, i)] = z.im;
            }
        }
    }
    let mut a_re = DMatrix::<R>::zeros(n_used, count);
    let mut a_im = DMatrix::<R>::zeros(n_used, count);
    let mut any_a_im = false;
    for (g, &pt) in chunk_pts.iter().enumerate() {
        for (i, &f) in wf.iter().enumerate() {
            a_re[(i, g)] = f * act_pair.0[(pt, i)];
            let imv = -f * act_pair.1[(pt, i)];
            if imv != R::ZERO {
                any_a_im = true;
                a_im[(i, g)] = imv;
            }
        }
    }
    let mut out_re = DMatrix::<R>::zeros(ma, count);
    let cr = MatrixRef::from_slice(c_re.as_slice(), ma, n_used);
    let ar = MatrixRef::from_slice(a_re.as_slice(), n_used, count);
    let _ = multiply_local(
        false,
        cr,
        ar,
        MatrixMut::from_slice(out_re.as_mut_slice(), ma, count),
        R::ONE,
        R::ZERO,
    );
    if any_c_im && any_a_im {
        let ci = MatrixRef::from_slice(c_im.as_slice(), ma, n_used);
        let ai = MatrixRef::from_slice(a_im.as_slice(), n_used, count);
        let _ = multiply_local(
            false,
            ci,
            ai,
            MatrixMut::from_slice(out_re.as_mut_slice(), ma, count),
            -R::ONE,
            R::ONE,
        );
    }
    for (dst, &src) in xs_re.iter_mut().zip(out_re.as_slice()) {
        *dst += src;
    }
    if let Some(xim) = xs_im {
        if any_c_im || any_a_im {
            let mut out_im = DMatrix::<R>::zeros(ma, count);
            let mut wrote = false;
            if any_a_im {
                let ai = MatrixRef::from_slice(a_im.as_slice(), n_used, count);
                let _ = multiply_local(
                    false,
                    cr,
                    ai,
                    MatrixMut::from_slice(out_im.as_mut_slice(), ma, count),
                    R::ONE,
                    R::ZERO,
                );
                wrote = true;
            }
            if any_c_im {
                let ci = MatrixRef::from_slice(c_im.as_slice(), ma, n_used);
                let _ = multiply_local(
                    false,
                    ci,
                    ar,
                    MatrixMut::from_slice(out_im.as_mut_slice(), ma, count),
                    R::ONE,
                    if wrote { R::ONE } else { R::ZERO },
                );
            }
            for (dst, &src) in xim.iter_mut().zip(out_im.as_slice()) {
                *dst += src;
            }
        }
    }
}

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
    // `own_cands` (`dist < (1 + reach) * rr`) is guaranteed to contain all `NEAREST` closest
    // images to `point` (since `rmin <= rr`). Build `nearest` from `own_cands` first and
    // pre-filter `active` BEFORE computing `r_surv_max` and `comp_end`, shrinking `comp_end`
    // from `~2,000-6,000` images to `~150-350` images (12-20x cubic reduction!).
    scratch.nearest.clear();
    scratch.active.clear();
    for (idx, &(_, j)) in own_cands.iter().enumerate() {
        let d = scratch.r_own[idx];
        scratch.nearest.push((j, d));
        if d < reach * rmin {
            scratch.active.push((j, d));
        }
    }
    if scratch.nearest.len() > NEAREST {
        scratch
            .nearest
            .select_nth_unstable_by(NEAREST, |a, b| a.1.total_cmp(&b.1));
        scratch.nearest.truncate(NEAREST);
    }
    scratch.nearest.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut r_surv_max = 0.0_f64;
    let mut keep = 0usize;
    for idx in 0..scratch.active.len() {
        let (j, rj) = scratch.active[idx];
        let zj = scratch.image_numbers[j];
        let mut zeroed = false;
        for &(c, rc) in &scratch.nearest {
            if c == j {
                continue;
            }
            if rc >= reach * rj {
                break;
            }
            let d2 = (images[j][0] - images[c][0]).powi(2)
                + (images[j][1] - images[c][1]).powi(2)
                + (images[j][2] - images[c][2]).powi(2);
            if d2 <= 0.0 {
                continue;
            }
            let a_jc = becke_shift(zj, scratch.image_numbers[c], kind);
            if a_jc == 0.0 {
                let diff = rj - rc;
                if diff * diff >= 0.4096 * d2 {
                    if diff > 0.0 {
                        zeroed = true;
                        break;
                    }
                    continue;
                }
            }
            let d = d2.sqrt();
            if shifted_step((rj - rc) / d, a_jc) == 0. {
                zeroed = true;
                break;
            }
        }
        if !zeroed {
            scratch.active[keep] = (j, rj);
            keep += 1;
            r_surv_max = r_surv_max.max(rj);
        }
    }
    scratch.active.truncate(keep);
    if scratch.active.is_empty() {
        return &scratch.out;
    }
    let r_lim = reach * r_surv_max;
    let r_lim2 = r_lim * r_lim;
    let comp_end = sorted_own.partition_point(|&(dist, _)| dist < rr + r_lim);
    scratch.cand_r.clear();
    scratch.cand_r.reserve(comp_end);
    for (idx, &(_, j)) in own_cands[..own_end.min(comp_end)].iter().enumerate() {
        if scratch.r_own[idx] < r_lim {
            scratch.cand_r.push((j, scratch.r_own[idx]));
        }
    }
    if comp_end > own_end {
        for &(_, j) in &sorted_own[own_end..comp_end] {
            let d2 = (point[0] - images[j][0]).powi(2)
                + (point[1] - images[j][1]).powi(2)
                + (point[2] - images[j][2]).powi(2);
            if d2 < r_lim2 {
                scratch.cand_r.push((j, d2.sqrt()));
            }
        }
    }
    scratch.cand_r.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let unit = |j: usize, rj: f64| -> [f64; 3] {
        std::array::from_fn(|k| (point[k] - images[j][k]) / rj.max(1e-300))
    };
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
        let rc_lim = reach * rj;
        let v = {
            let mut factor_zero = false;
            for &(c, rc) in &scratch.cand_r {
                if rc >= rc_lim {
                    break;
                }
                if c == j {
                    continue;
                }
                let d2 = (images[j][0] - images[c][0]).powi(2)
                    + (images[j][1] - images[c][1]).powi(2)
                    + (images[j][2] - images[c][2]).powi(2);
                if d2 <= 0.0 {
                    continue;
                }
                let a_jc = becke_shift(zj, scratch.image_numbers[c], kind);
                // Fast exact squared-distance screen for SSF (`a_ssf = 0.64`, `0.64^2 = 0.4096`):
                // skips `sqrt` and `shifted_step_and_slope` on >80% of homonuclear pairs!
                if a_jc == 0.0 {
                    let diff = rj - rc;
                    if diff * diff >= 0.4096 * d2 {
                        if diff > 0.0 {
                            factor_zero = true;
                            break;
                        }
                        continue;
                    }
                }
                let d = d2.sqrt();
                let u = (rj - rc) / d;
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
                    let uj = unit(j, rj);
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
                        let uc = unit(c, rc);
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
            mandacaru_basis::Radial::Numerical(t) => t.support_radius(),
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
    // What each pass needs before the sweep: the fields, the exact-exchange terms, and the
    // precomputed AO density `D_b = C_b diag(wf_b) C_b^+` and energy-weighted density
    // `W_b = C_b diag(wf_b * eps_b) C_b^+ - Z_Hubbard,b` matrices (eliminating O(N_grid * N_occ * M)).
    struct Prep<R: MolecularReal> {
        nuclear_fields: Vec<Vec<[R; 3]>>,
        hartree_fields: Vec<Vec<[R; 3]>>,
        /// The nuclear and Hartree fields contracted with the density (float64); the dense
        /// fields above are then empty.
        sources: Option<super::ewald::ForceSources<R>>,
        exact: Option<super::exchange::Terms<R>>,
        wf: Vec<Vec<R>>,
        cmat: Vec<DMatrix<Cx<R>>>,
        d_mat: Vec<SplitMat<R>>,
        w_mat: Vec<SplitMat<R>>,
        blocks: usize,
    }
    let preps: Vec<Prep<R>> = {
        let _s = solid.ctx.stage("crystal forces: prep & sources");
        passes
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
                let hubbard = if part == Part::All {
                    solid.hubbard_response(state)?
                } else {
                    None
                };
                let need_cmat = exact.as_ref().is_some_and(|ex| !ex.action.is_empty());
                let mut wf = Vec::with_capacity(if need_cmat { blocks } else { 0 });
                let mut cmat = Vec::with_capacity(if need_cmat { blocks } else { 0 });
                let mut d_mat = Vec::with_capacity(blocks);
                let mut w_mat = Vec::with_capacity(blocks);
                let eps_occ = R::constant(1e-14);
                for b in 0..blocks {
                    let k = b % nk;
                    let wk = R::constant(solid.kpoints[k].weight);
                    let occ = &state.occupations[b];
                    let evals = &state.eigenvalues[b];
                    let wf_full: Vec<R> = occ
                        .iter()
                        .map(|&f| if f.mag() > eps_occ { wk * f } else { R::ZERO })
                        .collect();
                    let wfe_full: Vec<R> = occ
                        .iter()
                        .zip(evals)
                        .map(|(&f, &e)| {
                            if f.mag() > eps_occ {
                                wk * f * e
                            } else {
                                R::ZERO
                            }
                        })
                        .collect();
                    let d_b = cx_density_matrix(&state.coefficients[b], &wf_full);
                    let mut w_b = cx_density_matrix(&state.coefficients[b], &wfe_full);
                    if let Some(ref z_list) = hubbard {
                        w_b -= &z_list[b];
                    }
                    d_mat.push(SplitMat::from_complex(&d_b));
                    w_mat.push(SplitMat::from_complex(&w_b));
                    if need_cmat {
                        let used_b: Vec<usize> =
                            (0..m).filter(|&i| occ[i].mag() > eps_occ).collect();
                        wf.push(used_b.iter().map(|&i| wk * occ[i]).collect());
                        cmat.push(DMatrix::from_fn(m, used_b.len(), |a, i| {
                            state.coefficients[b][(a, used_b[i])]
                        }));
                    }
                }
                Ok(Prep {
                    nuclear_fields,
                    hartree_fields,
                    sources,
                    exact,
                    wf,
                    cmat,
                    d_mat,
                    w_mat,
                    blocks,
                })
            })
            .collect::<Result<_>>()?
    };
    let sorted_images = sorted_images_by_atom(grid);
    let atom_centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();
    let atom_shells = group_by_atom(&basis.orbitals, atoms, &atom_centers);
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
    let atom_phases_ri: Vec<Vec<Vec<(R, R)>>> = atom_ts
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
                            (R::constant(angle.cos()), R::constant(angle.sin()))
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let k_complex: Vec<bool> = (0..nk)
        .map(|k| solid.kpoints[k].fraction.iter().any(|&f| f.abs() > 1e-12))
        .collect();

    // Per-set unique k-point slots and whether each slot needs imaginary accumulators.
    struct SetSlots {
        active_ks: Vec<usize>,
        k_to_slot: Vec<usize>,
        slot_complex: Vec<bool>,
    }
    let set_slots: Vec<SetSlots> = sets
        .iter()
        .map(|set| {
            let mut active_ks = Vec::new();
            let mut k_to_slot = vec![usize::MAX; nk];
            for &b in &set.blocks {
                let k = b % nk;
                if k_to_slot[k] == usize::MAX {
                    k_to_slot[k] = active_ks.len();
                    active_ks.push(k);
                }
            }
            let slot_complex: Vec<bool> = active_ks
                .iter()
                .map(|&k| {
                    k_complex[k]
                        || preps.iter().any(|prep| {
                            set.blocks.iter().any(|&b| {
                                b < prep.blocks
                                    && b % nk == k
                                    && (prep.d_mat[b].im.is_some()
                                        || prep.w_mat[b].im.is_some()
                                        || prep.exact.is_some())
                            })
                        })
                })
                .collect();
            SetSlots {
                active_ks,
                k_to_slot,
                slot_complex,
            }
        })
        .collect();

    // Build spatially tight sub-octant chunks per sweep set (`GRAD_BLOCK_SIZE = 128` halves
    // `D`/`W` submatrix gathers while keeping `4 * 128 = 512` BLAS columns in MKL's sweet spot).
    const GRAD_BLOCK_SIZE: usize = 128;
    let mut tasks: Vec<(usize, Vec<usize>)> = Vec::new();
    for (s, set) in sets.iter().enumerate() {
        let n_set = set.sym.map_or(grid.len(), |y| y.irr.len());
        let set_chunks = octant_chunks(
            atoms,
            n_set,
            |pos| set.sym.map_or(pos, |y| y.irr[pos] as usize),
            |g| grid.owner[g] as usize,
            |g| grid.node[g] as usize,
            &grid.points,
            &atom_centers,
            GRAD_BLOCK_SIZE,
        );
        for chunk_pos in set_chunks {
            tasks.push((s, chunk_pos));
        }
    }

    struct GradAcc<R: MolecularReal> {
        dedr: Vec<[R; 3]>,
        vir: [[R; 3]; 3],
        weighted: Vec<Vec<(u32, R)>>,
    }

    struct GradWork<R: MolecularReal> {
        weight_scratch: WeightScratch,
        near: super::ewald::NearScratch<R>,
        dedr_other: Vec<[R; 3]>,
        chunk_pts: Vec<usize>,
        seen: Vec<bool>,
        orb_to_loc: Vec<usize>,
        active_orbs: Vec<usize>,
        sh_buf: Vec<usize>,
        orb_buf: Vec<usize>,
        shell_arena: Vec<usize>,
        active_orb_imgs: Vec<(usize, usize, usize, usize)>,
        active_zora_imgs: Vec<(usize, usize)>,
        chi_re: Vec<DMatrix<R>>,
        chi_im: Vec<Option<DMatrix<R>>>,
        d_re: DMatrix<R>,
        d_im: DMatrix<R>,
        w_re: DMatrix<R>,
        w_im: DMatrix<R>,
        a_re: DMatrix<R>,
        a_im: DMatrix<R>,
        b_re: DMatrix<R>,
        b_im: DMatrix<R>,
        xs_re: Vec<Vec<R>>,
        xs_im: Vec<Option<Vec<R>>>,
        ys_re: Vec<[Vec<R>; 3]>,
        ys_im: Vec<Option<[Vec<R>; 3]>>,
        per_pass: Vec<Vec<(R, R, R, R)>>,
    }

    // Memory-bounded parallel reduction (eliminates 24-thread unbounded RAM spikes).
    let est_ma = m.min(512);
    let worker_bytes = (6 * est_ma * est_ma + 16 * est_ma * STREAM_BLOCK_SIZE)
        * std::mem::size_of::<R>()
        + atoms * 64;
    let reduced = {
        let _s = solid.ctx.stage("crystal forces: grid sweep");
        parallel_range_try_reduce(
            tasks.len(),
            worker_bytes,
            solid.ctx.memory_limit(),
            || {
                (
                    GradAcc {
                        dedr: vec![[R::ZERO; 3]; atoms],
                        vir: [[R::ZERO; 3]; 3],
                        weighted: vec![vec![]; preps.len()],
                    },
                    GradWork {
                        weight_scratch: WeightScratch::for_grid(grid),
                        near: super::ewald::NearScratch::new(solid.es.lmax, atoms),
                        dedr_other: vec![[R::ZERO; 3]; atoms],
                        chunk_pts: Vec::with_capacity(STREAM_BLOCK_SIZE),
                        seen: vec![false; m],
                        orb_to_loc: vec![0usize; m],
                        active_orbs: Vec::with_capacity(est_ma),
                        sh_buf: Vec::with_capacity(32),
                        orb_buf: Vec::with_capacity(64),
                        shell_arena: Vec::with_capacity(256),
                        active_orb_imgs: Vec::with_capacity(64),
                        active_zora_imgs: Vec::with_capacity(32),
                        chi_re: Vec::new(),
                        chi_im: Vec::new(),
                        d_re: DMatrix::zeros(0, 0),
                        d_im: DMatrix::zeros(0, 0),
                        w_re: DMatrix::zeros(0, 0),
                        w_im: DMatrix::zeros(0, 0),
                        a_re: DMatrix::zeros(0, 0),
                        a_im: DMatrix::zeros(0, 0),
                        b_re: DMatrix::zeros(0, 0),
                        b_im: DMatrix::zeros(0, 0),
                        xs_re: Vec::new(),
                        xs_im: Vec::new(),
                        ys_re: Vec::new(),
                        ys_im: Vec::new(),
                        per_pass: vec![Vec::with_capacity(STREAM_BLOCK_SIZE); preps.len()],
                    },
                )
            },
            |acc, work, task_idx| -> Result<()> {
                solid.ctx.check_cancelled()?;
                let (set_index, ref chunk_pos) = tasks[task_idx];
                let set = &sets[set_index];
                let slots = &set_slots[set_index];
                let sweep = set.sym;
                let count = chunk_pos.len();
                if count == 0 {
                    return Ok(());
                }
                work.dedr_other.fill([R::ZERO; 3]);
                work.chunk_pts.clear();
                for &pos in chunk_pos {
                    work.chunk_pts
                        .push(sweep.map_or(pos, |s| s.irr[pos] as usize));
                }
                for (ip, &(_, part)) in passes.iter().enumerate() {
                    work.per_pass[ip].clear();
                    for &point in &work.chunk_pts {
                        let nuclear_g = if part.nuclear() {
                            solid.es.nuclear[point]
                        } else {
                            R::ZERO
                        };
                        work.per_pass[ip].push((R::ZERO, R::ZERO, R::ZERO, nuclear_g));
                    }
                }

                let n_slots = slots.active_ks.len();
                if !set.blocks.is_empty() {
                    // 1. Discover chunk-active orbital images & ZORA images via tight bounding sphere.
                    let (center_c, radius_c) = chunk_bounding_sphere(&grid.points, &work.chunk_pts);
                    work.active_orbs.clear();
                    work.shell_arena.clear();
                    work.active_orb_imgs.clear();
                    work.active_zora_imgs.clear();
                    for at in 0..atoms {
                        let shells = &atom_shells[at];
                        let zora_r = if any_kernel {
                            basis
                                .zora
                                .get(at)
                                .and_then(|opt| opt.as_ref())
                                .map_or(0.0, |pot| pot.radius())
                        } else {
                            0.0
                        };
                        let search_r = atom_search_r[at];
                        let orb_r2 = shells.max_radius * shells.max_radius;
                        let zora_r2 = zora_r * zora_r;
                        let search_r2 = search_r * search_r;
                        let ac = grid.rules[at].center;
                        for (ti, t) in atom_ts[at].iter().enumerate() {
                            let shifted = [
                                ac[0] + t.vector[0],
                                ac[1] + t.vector[1],
                                ac[2] + t.vector[2],
                            ];
                            let dc2 = (center_c[0] - shifted[0]).powi(2)
                                + (center_c[1] - shifted[1]).powi(2)
                                + (center_c[2] - shifted[2]).powi(2);
                            let bound = radius_c + search_r;
                            if dc2 > bound * bound {
                                continue;
                            }
                            let min_d2 = min_dist2_to_point(&grid.points, &work.chunk_pts, shifted);
                            if min_d2 > search_r2 {
                                continue;
                            }
                            if zora_r > 0.0 && min_d2 <= zora_r2 {
                                work.active_zora_imgs.push((at, ti));
                            }
                            if min_d2 <= orb_r2 {
                                let same_c = (shells.center[0] - ac[0]).abs() < 1e-12
                                    && (shells.center[1] - ac[1]).abs() < 1e-12
                                    && (shells.center[2] - ac[2]).abs() < 1e-12;
                                let sh_d2 = if same_c {
                                    min_d2
                                } else {
                                    let sh_center = [
                                        shells.center[0] + t.vector[0],
                                        shells.center[1] + t.vector[1],
                                        shells.center[2] + t.vector[2],
                                    ];
                                    min_dist2_to_point(&grid.points, &work.chunk_pts, sh_center)
                                };
                                if sh_d2 <= orb_r2 {
                                    work.orb_buf.clear();
                                    shells.collect_active_shells(
                                        sh_d2,
                                        &mut work.sh_buf,
                                        &mut work.orb_buf,
                                    );
                                    if !work.sh_buf.is_empty() {
                                        let sh_start = work.shell_arena.len();
                                        work.shell_arena.extend_from_slice(&work.sh_buf);
                                        let sh_end = work.shell_arena.len();
                                        work.active_orb_imgs.push((at, ti, sh_start, sh_end));
                                        for &o in &work.orb_buf {
                                            if !work.seen[o] {
                                                work.seen[o] = true;
                                                work.active_orbs.push(o);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    work.active_orbs.sort_unstable();
                    let ma = work.active_orbs.len();
                    for (loc, &o) in work.active_orbs.iter().enumerate() {
                        work.orb_to_loc[o] = loc;
                    }

                    // 2. Evaluate active Bloch basis `(phi, dphi_x, dphi_y, dphi_z)` stacked as
                    //    `ma x (4 * count)` per active k-slot (one shell pass for all k-points).
                    let cols4 = 4 * count;
                    if work.chi_re.len() < n_slots {
                        work.chi_re.resize_with(n_slots, || DMatrix::zeros(0, 0));
                        work.chi_im.resize_with(n_slots, || None);
                        work.xs_re.resize_with(n_slots, Vec::new);
                        work.xs_im.resize_with(n_slots, || None);
                        work.ys_re
                            .resize_with(n_slots, || std::array::from_fn(|_| Vec::new()));
                        work.ys_im.resize_with(n_slots, || None);
                    }
                    for slot in 0..n_slots {
                        if work.chi_re[slot].nrows() != ma || work.chi_re[slot].ncols() != cols4 {
                            work.chi_re[slot] = DMatrix::zeros(ma, cols4);
                        } else {
                            work.chi_re[slot].fill(R::ZERO);
                        }
                        if k_complex[slots.active_ks[slot]] {
                            let im_mat =
                                work.chi_im[slot].get_or_insert_with(|| DMatrix::zeros(0, 0));
                            if im_mat.nrows() != ma || im_mat.ncols() != cols4 {
                                *im_mat = DMatrix::zeros(ma, cols4);
                            } else {
                                im_mat.fill(R::ZERO);
                            }
                        } else {
                            work.chi_im[slot] = None;
                        }
                        work.xs_re[slot].clear();
                        work.xs_re[slot].resize(ma * count, R::ZERO);
                        if slots.slot_complex[slot] {
                            let v = work.xs_im[slot].get_or_insert_with(Vec::new);
                            v.clear();
                            v.resize(ma * count, R::ZERO);
                        } else {
                            work.xs_im[slot] = None;
                        }
                        for c in 0..3 {
                            work.ys_re[slot][c].clear();
                            work.ys_re[slot][c].resize(ma * count, R::ZERO);
                        }
                        if slots.slot_complex[slot] {
                            let arr = work.ys_im[slot]
                                .get_or_insert_with(|| std::array::from_fn(|_| Vec::new()));
                            for c in 0..3 {
                                arr[c].clear();
                                arr[c].resize(ma * count, R::ZERO);
                            }
                        } else {
                            work.ys_im[slot] = None;
                        }
                    }

                    if ma > 0 {
                        let orb_to_loc = &work.orb_to_loc;
                        let active_ks = &slots.active_ks;
                        for &(at, ti, sh_start, sh_end) in &work.active_orb_imgs {
                            let shells = &atom_shells[at];
                            let t_vec = atom_ts[at][ti].vector;
                            let phases = &atom_phases_ri[at][ti];
                            let sh_slice = &work.shell_arena[sh_start..sh_end];
                            let max_r2 = shells.max_radius * shells.max_radius;
                            for (g, &point) in work.chunk_pts.iter().enumerate() {
                                let p = grid.points[point];
                                let q = [p[0] - t_vec[0], p[1] - t_vec[1], p[2] - t_vec[2]];
                                let d2 = (q[0] - shells.center[0]).powi(2)
                                    + (q[1] - shells.center[1]).powi(2)
                                    + (q[2] - shells.center[2]).powi(2);
                                if d2 > max_r2 {
                                    continue;
                                }
                                let mut memo = RadialMemo::default();
                                shells.evaluate_shells_into(
                                    &basis.orbitals,
                                    sh_slice,
                                    q,
                                    d2,
                                    true,
                                    &mut memo,
                                    |o, val| {
                                        let loc = orb_to_loc[o];
                                        for (slot, &k) in active_ks.iter().enumerate() {
                                            let (pr, pi) = phases[k];
                                            let re_s = work.chi_re[slot].as_mut_slice();
                                            re_s[g * ma + loc] += pr * val[0];
                                            re_s[(count + g) * ma + loc] += pr * val[1];
                                            re_s[(2 * count + g) * ma + loc] += pr * val[2];
                                            re_s[(3 * count + g) * ma + loc] += pr * val[3];
                                            if let Some(im_mat) = work.chi_im[slot].as_mut() {
                                                let im_s = im_mat.as_mut_slice();
                                                im_s[g * ma + loc] += pi * val[0];
                                                im_s[(count + g) * ma + loc] += pi * val[1];
                                                im_s[(2 * count + g) * ma + loc] += pi * val[2];
                                                im_s[(3 * count + g) * ma + loc] += pi * val[3];
                                            }
                                        }
                                    },
                                );
                            }
                        }

                        // 3. Local active-orbital BLAS GEMMs: `a = D_loc * chi^*`, `b = W_loc * phi^*`.
                        let runs = contiguous_runs(&work.active_orbs);
                        for (ip, &(state, part)) in passes.iter().enumerate() {
                            let prep = &preps[ip];
                            let pass_has_kernel = part.kernel();
                            for &b in &set.blocks {
                                if b >= prep.blocks {
                                    continue;
                                }
                                let k = b % nk;
                                let slot = slots.k_to_slot[k];
                                let ch = b / nk;
                                let x_re = &work.chi_re[slot];
                                let x_im = work.chi_im[slot].as_ref();
                                let has_a = prep.d_mat[b].nonzero;
                                let mut a_has_im = false;
                                if has_a {
                                    gather_slice_runs_sym_into(
                                        prep.d_mat[b].re.as_slice(),
                                        m,
                                        &runs,
                                        ma,
                                        &mut work.d_re,
                                    );
                                    let d_im_opt = prep.d_mat[b].im.as_ref().map(|m_im| {
                                        gather_submatrix_into(
                                            m_im,
                                            &work.active_orbs,
                                            &mut work.d_im,
                                        );
                                        &work.d_im
                                    });
                                    a_has_im = mul_split_conj_into(
                                        &work.d_re,
                                        d_im_opt,
                                        x_re,
                                        x_im,
                                        cols4,
                                        &mut work.a_re,
                                        &mut work.a_im,
                                    );
                                }
                                let has_b = prep.w_mat[b].nonzero;
                                let mut b_has_im = false;
                                if has_b {
                                    gather_slice_runs_sym_into(
                                        prep.w_mat[b].re.as_slice(),
                                        m,
                                        &runs,
                                        ma,
                                        &mut work.w_re,
                                    );
                                    let w_im_opt = prep.w_mat[b].im.as_ref().map(|m_im| {
                                        gather_submatrix_into(
                                            m_im,
                                            &work.active_orbs,
                                            &mut work.w_im,
                                        );
                                        &work.w_im
                                    });
                                    b_has_im = mul_split_conj_into(
                                        &work.w_re,
                                        w_im_opt,
                                        x_re,
                                        x_im,
                                        count,
                                        &mut work.b_re,
                                        &mut work.b_im,
                                    );
                                }

                                let xr_s = x_re.as_slice();
                                let xi_s = x_im.map(|m| m.as_slice());
                                let ar_s = work.a_re.as_slice();
                                let ai_s = a_has_im.then(|| work.a_im.as_slice());
                                let br_s = work.b_re.as_slice();
                                let bi_s = b_has_im.then(|| work.b_im.as_slice());
                                let has_vec = !state.vector.get(ch).is_none_or(|v| v[0].is_empty());
                                let has_tau = !state.tau_slope.is_empty();

                                for (g, &point) in work.chunk_pts.iter().enumerate() {
                                    let nuclear_g = work.per_pass[ip][g].3;
                                    let s =
                                        state.scalar[ch][point] + state.hartree[point] + nuclear_g;
                                    let u: [R; 3] = if has_vec {
                                        std::array::from_fn(|c| state.vector[ch][c][point])
                                    } else {
                                        [R::ZERO; 3]
                                    };
                                    let tau = if has_tau {
                                        state.tau_slope[ch][point]
                                    } else {
                                        R::ZERO
                                    };
                                    let pass_kernel = if !pass_has_kernel {
                                        R::ZERO
                                    } else if solid.kernel.is_empty() {
                                        R::ONE
                                    } else {
                                        solid.kernel[point]
                                    };
                                    let kt = pass_kernel + tau;
                                    let base0 = g * ma;
                                    let base1 = (count + g) * ma;
                                    let base2 = (2 * count + g) * ma;
                                    let base3 = (3 * count + g) * ma;

                                    if has_a {
                                        let mut rho_b = R::ZERO;
                                        let mut kin_b = R::ZERO;
                                        for loc in 0..ma {
                                            rho_b += xr_s[base0 + loc] * ar_s[base0 + loc];
                                            kin_b += xr_s[base1 + loc] * ar_s[base1 + loc]
                                                + xr_s[base2 + loc] * ar_s[base2 + loc]
                                                + xr_s[base3 + loc] * ar_s[base3 + loc];
                                        }
                                        if let (Some(xis), Some(ais)) = (xi_s, ai_s) {
                                            for loc in 0..ma {
                                                rho_b -= xis[base0 + loc] * ais[base0 + loc];
                                                kin_b -= xis[base1 + loc] * ais[base1 + loc]
                                                    + xis[base2 + loc] * ais[base2 + loc]
                                                    + xis[base3 + loc] * ais[base3 + loc];
                                            }
                                        }
                                        work.per_pass[ip][g].0 += rho_b;
                                        work.per_pass[ip][g].1 += half * kin_b;

                                        let xs_r = &mut work.xs_re[slot][base0..base0 + ma];
                                        let [ys0, ys1, ys2] = &mut work.ys_re[slot];
                                        let y0_r = &mut ys0[base0..base0 + ma];
                                        let y1_r = &mut ys1[base0..base0 + ma];
                                        let y2_r = &mut ys2[base0..base0 + ma];
                                        let (u0, u1, u2) = (u[0], u[1], u[2]);
                                        let (tu0, tu1, tu2) = (two * u0, two * u1, two * u2);
                                        for loc in 0..ma {
                                            let a0 = ar_s[base0 + loc];
                                            let a1x = ar_s[base1 + loc];
                                            let a1y = ar_s[base2 + loc];
                                            let a1z = ar_s[base3 + loc];
                                            xs_r[loc] += s * a0 + u0 * a1x + u1 * a1y + u2 * a1z;
                                            y0_r[loc] += tu0 * a0 + kt * a1x;
                                            y1_r[loc] += tu1 * a0 + kt * a1y;
                                            y2_r[loc] += tu2 * a0 + kt * a1z;
                                        }
                                        if let (Some(ais), Some(xs_i_all), Some(ys_i_all)) = (
                                            ai_s,
                                            work.xs_im[slot].as_mut(),
                                            work.ys_im[slot].as_mut(),
                                        ) {
                                            let xs_i = &mut xs_i_all[base0..base0 + ma];
                                            let [yi0, yi1, yi2] = ys_i_all;
                                            let y0_i = &mut yi0[base0..base0 + ma];
                                            let y1_i = &mut yi1[base0..base0 + ma];
                                            let y2_i = &mut yi2[base0..base0 + ma];
                                            for loc in 0..ma {
                                                let a0 = ais[base0 + loc];
                                                let a1x = ais[base1 + loc];
                                                let a1y = ais[base2 + loc];
                                                let a1z = ais[base3 + loc];
                                                xs_i[loc] +=
                                                    s * a0 + u0 * a1x + u1 * a1y + u2 * a1z;
                                                y0_i[loc] += tu0 * a0 + kt * a1x;
                                                y1_i[loc] += tu1 * a0 + kt * a1y;
                                                y2_i[loc] += tu2 * a0 + kt * a1z;
                                            }
                                        }
                                    }
                                    if has_b {
                                        let mut ovl_b = R::ZERO;
                                        for loc in 0..ma {
                                            ovl_b += xr_s[base0 + loc] * br_s[base0 + loc];
                                        }
                                        if let (Some(xis), Some(bis)) = (xi_s, bi_s) {
                                            for loc in 0..ma {
                                                ovl_b -= xis[base0 + loc] * bis[base0 + loc];
                                            }
                                        }
                                        work.per_pass[ip][g].2 += ovl_b;
                                        let xs_r = &mut work.xs_re[slot][base0..base0 + ma];
                                        for loc in 0..ma {
                                            xs_r[loc] -= br_s[base0 + loc];
                                        }
                                        if let (Some(bis), Some(xs_i_all)) =
                                            (bi_s, work.xs_im[slot].as_mut())
                                        {
                                            let xs_i = &mut xs_i_all[base0..base0 + ma];
                                            for loc in 0..ma {
                                                xs_i[loc] -= bis[base0 + loc];
                                            }
                                        }
                                    }
                                }

                                if let Some(ex) = &prep.exact {
                                    if !ex.action.is_empty() {
                                        add_exact_action_into(
                                            &prep.cmat[b],
                                            &prep.wf[b],
                                            &ex.action[b],
                                            &work.active_orbs,
                                            &work.chunk_pts,
                                            &mut work.xs_re[slot],
                                            work.xs_im[slot].as_deref_mut(),
                                        );
                                    }
                                    if let Some(ao) = ex.ao.as_ref() {
                                        let ao_im = ex.ao_im.as_ref();
                                        let xs_r = &mut work.xs_re[slot];
                                        let mut xs_i = work.xs_im[slot].as_deref_mut();
                                        for (g, &point) in work.chunk_pts.iter().enumerate() {
                                            let base0 = g * ma;
                                            for (loc, &mu) in work.active_orbs.iter().enumerate() {
                                                xs_r[base0 + loc] += ao[b][(point, mu)];
                                                if let (Some(im_arr), Some(xi_dst)) =
                                                    (ao_im, xs_i.as_deref_mut())
                                                {
                                                    xi_dst[base0 + loc] += im_arr[b][(point, mu)];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 4. Chunk-screened ZORA kernel gradient & orbital Hessian/Pulay contraction.
                        for (g, &point) in work.chunk_pts.iter().enumerate() {
                            let pos = chunk_pos[g];
                            let owner = grid.owner[point] as usize;
                            let p = grid.points[point];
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
                            if !work.active_zora_imgs.is_empty() {
                                let kin_kernel: R = passes
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, (_, part))| part.kernel())
                                    .map(|(ip, _)| work.per_pass[ip][g].1)
                                    .sum();
                                let slope = mandacaru_basis::zora_kernel_slope(kernel_g.report());
                                for &(at, ti) in &work.active_zora_imgs {
                                    let Some(Some(potential)) = basis.zora.get(at) else {
                                        continue;
                                    };
                                    let t_vec = atom_ts[at][ti].vector;
                                    let c = &grid.rules[at].center;
                                    let q = [p[0] - t_vec[0], p[1] - t_vec[1], p[2] - t_vec[2]];
                                    let dist2 = (q[0] - c[0]).powi(2)
                                        + (q[1] - c[1]).powi(2)
                                        + (q[2] - c[2]).powi(2);
                                    let zora_r = potential.radius();
                                    if dist2 > zora_r * zora_r {
                                        continue;
                                    }
                                    let image = [c[0] + t_vec[0], c[1] + t_vec[1], c[2] + t_vec[2]];
                                    let (_, dv) = mandacaru_basis::zora_source(potential, p, image);
                                    for j in 0..3 {
                                        let term = w * kin_kernel * R::constant(-slope * dv[j]);
                                        if !(cancel_own && at == owner) {
                                            acc.dedr[at][j] += term;
                                            work.dedr_other[owner][j] -= term;
                                        }
                                        if stress {
                                            for l in 0..3 {
                                                let sep = image[l] - grid.rules[owner].center[l];
                                                acc.vir[j][l] += term * R::constant(sep);
                                            }
                                        }
                                    }
                                }
                            }
                            let base0 = g * ma;
                            for &(at, ti, sh_start, sh_end) in &work.active_orb_imgs {
                                let shells = &atom_shells[at];
                                let t_vec = atom_ts[at][ti].vector;
                                let c = shells.center;
                                let q = [p[0] - t_vec[0], p[1] - t_vec[1], p[2] - t_vec[2]];
                                let dist2 = (q[0] - c[0]).powi(2)
                                    + (q[1] - c[1]).powi(2)
                                    + (q[2] - c[2]).powi(2);
                                if dist2 > shells.max_radius * shells.max_radius {
                                    continue;
                                }
                                let phases = &atom_phases_ri[at][ti];
                                let sep = if stress {
                                    [
                                        grid.rules[at].center[0] + t_vec[0]
                                            - grid.rules[owner].center[0],
                                        grid.rules[at].center[1] + t_vec[1]
                                            - grid.rules[owner].center[1],
                                        grid.rules[at].center[2] + t_vec[2]
                                            - grid.rules[owner].center[2],
                                    ]
                                } else {
                                    [0.0; 3]
                                };
                                let sh_slice = &work.shell_arena[sh_start..sh_end];
                                shells.evaluate_shells_hessian_into(
                                    &basis.orbitals,
                                    sh_slice,
                                    q,
                                    dist2,
                                    |o, gr, hs| {
                                        let orb_atom = basis.orbitals[o].atom;
                                        let loc = work.orb_to_loc[o];
                                        // Contract k-point phases once before the 3x3 Hessian/virial loops.
                                        let mut x_sum = R::ZERO;
                                        let mut y_sum = [R::ZERO; 3];
                                        for (slot, &k) in slots.active_ks.iter().enumerate() {
                                            let (er, ei) = phases[k];
                                            let xr = work.xs_re[slot][base0 + loc];
                                            let xi = work.xs_im[slot]
                                                .as_ref()
                                                .map_or(R::ZERO, |im| im[base0 + loc]);
                                            x_sum += xr * er - xi * ei;
                                            for i in 0..3 {
                                                let yr = work.ys_re[slot][i][base0 + loc];
                                                let yi = work.ys_im[slot]
                                                    .as_ref()
                                                    .map_or(R::ZERO, |im| im[i][base0 + loc]);
                                                y_sum[i] += yr * er - yi * ei;
                                            }
                                        }
                                        for j in 0..3 {
                                            let mut term = -two * (x_sum * gr[j]);
                                            for i in 0..3 {
                                                term -= y_sum[i] * hs[i][j];
                                            }
                                            if !(cancel_own && orb_atom == owner) {
                                                acc.dedr[orb_atom][j] += w * term;
                                                work.dedr_other[owner][j] -= w * term;
                                            }
                                            if stress {
                                                for l in 0..3 {
                                                    acc.vir[j][l] += w * term * R::constant(sep[l]);
                                                }
                                            }
                                        }
                                    },
                                );
                            }
                        }
                    }
                    for &o in &work.active_orbs {
                        work.seen[o] = false;
                    }
                }

                // 5. Explicit fields (nuclei, Hartree, exact exchange) and partition-weight derivative.
                for (g, &point) in work.chunk_pts.iter().enumerate() {
                    let pos = chunk_pos[g];
                    let owner = grid.owner[point] as usize;
                    let p = grid.points[point];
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
                    let mut f_g = R::ZERO;
                    for (ip, &(state, part)) in passes.iter().enumerate() {
                        let prep = &preps[ip];
                        let (rho_g, kin, ovl, nuclear_g) = work.per_pass[ip][g];
                        let pass_kernel = if part.kernel() { kernel_g } else { R::ZERO };
                        if !set.global {
                            f_g += pass_kernel * kin - ovl;
                            continue;
                        }
                        let rho_g = bands_rho.as_ref().map_or(rho_g, |r| r[point]);
                        let wr = w * rho_g;
                        if let Some(source) = &prep.sources {
                            let at = (pos, point);
                            solid
                                .es
                                .near_fields(grid, source, at, sweep.is_some(), &mut work.near);
                            acc.weighted[ip].push((pos as u32, wr));
                            let mut field = source.total_fields(pos, 1)[0];
                            for &(a, fa) in work.near.entries() {
                                for j in 0..3 {
                                    field[j] += fa[j];
                                    acc.dedr[a][j] -= wr * fa[j];
                                }
                            }
                            for j in 0..3 {
                                work.dedr_other[owner][j] += wr * field[j];
                            }
                        } else {
                            for j in 0..3 {
                                let (mut nuc_total, mut hart_total) = (R::ZERO, R::ZERO);
                                for a in (0..atoms).filter(|&a| !(cancel_own && a == owner)) {
                                    nuc_total += prep.nuclear_fields[a][pos][j];
                                    hart_total += prep.hartree_fields[a][pos][j];
                                    acc.dedr[a][j] -= wr * prep.nuclear_fields[a][pos][j]
                                        + half * wr * prep.hartree_fields[a][pos][j];
                                }
                                work.dedr_other[owner][j] +=
                                    wr * nuc_total + half * wr * hart_total;
                            }
                        }
                        if let Some(solv) = &state.solvation {
                            for j in 0..3 {
                                work.dedr_other[owner][j] +=
                                    wr * R::constant(solv.grad_v_solv_atom[point][j]);
                            }
                        }
                        if let Some(ex) = &prep.exact {
                            for j in 0..3 {
                                let mut total = R::ZERO;
                                for a in (0..atoms).filter(|&a| !(cancel_own && a == owner)) {
                                    total += ex.field[a][point][j];
                                    acc.dedr[a][j] -= half * w * ex.field[a][point][j];
                                }
                                work.dedr_other[owner][j] += half * w * total;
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
                    let factor = grid
                        .weight_over_share(point, R::constant(sweep.map_or(1., |s| s.mult[pos])))
                        * f_g;
                    for &(j, d) in weight_derivatives_into(
                        &grid.images,
                        &sorted_images[owner],
                        p,
                        owner,
                        &mut work.weight_scratch,
                    ) {
                        let a = grid.image_of[j] as usize;
                        for k in 0..3 {
                            acc.dedr[a][k] += factor * R::constant(d[k]);
                            if stress {
                                for l in 0..3 {
                                    let sep = grid.images[j][l] - grid.rules[owner].center[l];
                                    acc.vir[k][l] += factor * R::constant(d[k] * sep);
                                }
                            }
                        }
                    }
                }
                for a in 0..atoms {
                    for k in 0..3 {
                        acc.dedr[a][k] += work.dedr_other[a][k];
                    }
                }
                Ok(())
            },
            |a, b| {
                for at in 0..atoms {
                    for k in 0..3 {
                        a.dedr[at][k] += b.dedr[at][k];
                    }
                }
                for i in 0..3 {
                    for j in 0..3 {
                        a.vir[i][j] += b.vir[i][j];
                    }
                }
                for (wa, wb) in a.weighted.iter_mut().zip(b.weighted) {
                    wa.extend(wb);
                }
            },
        )?
    };
    let mut total = reduced.dedr;
    let mut vir = reduced.vir;
    let n_global = sets
        .iter()
        .find(|s| s.global)
        .map_or(grid.len(), |s| s.sym.map_or(grid.len(), |y| y.irr.len()));
    // Scatter octant-chunk `(pos, wr)` pairs back into sequential `0..n_global` order for
    // `contracted_fields`.
    {
        let _s = solid.ctx.stage("crystal forces: contracted fields");
        for (prep, pairs) in preps.iter().zip(&reduced.weighted) {
            if let Some(source) = prep.sources.as_ref().filter(|_| !pairs.is_empty()) {
                let mut weights = vec![R::ZERO; n_global];
                for &(pos, wr) in pairs {
                    weights[pos as usize] = wr;
                }
                let sym = sets.iter().find(|s| s.global).and_then(|s| s.sym);
                let fields = solid.es.contracted_fields(grid, source, sym, &weights);
                for (t, f) in total.iter_mut().zip(fields) {
                    for k in 0..3 {
                        t[k] -= f[k];
                    }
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
                        density_k[b % nk] += cx_density_matrix(c, occ);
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
