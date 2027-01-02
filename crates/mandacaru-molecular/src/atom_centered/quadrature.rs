//! Unified active-shell chunked real-space quadrature primitives shared by both molecular
//! (`atom_centered::engine`) and periodic (`atom_centered::periodic::realspace` / `solid`)
//! atom-centered NAO DFT.
//!
//! Having ONE single implementation of spatial octant chunking, bounding-sphere screening,
//! memory-bounded parallel worker reduction (never Rayon `.fold()`), and fused BLAS density/Fock
//! chunk kernels ensures every accuracy, memory, and performance fix applies identically to
//! molecules and crystals without code duplication.
use mandacaru_math::{
    gemm::{
        quadrature_product, real_product_local_into, real_product_nt_local, real_syrk_lower_local,
    },
    Real, Result,
};
use nalgebra::DMatrix;
use rayon::prelude::*;

/// Maximum RAM budget (bytes) for keeping pre-evaluated basis chunks resident in memory;
/// larger systems automatically stream active shells on the fly into per-worker scratch buffers
/// with zero disk spill and zero fallback to unscreened dense loops.
pub(crate) const CACHE_RAM_CAP: usize = 512 << 20;

/// Target number of spatially tight grid points per BLAS chunk in octant-sorted order.
pub(crate) const STREAM_BLOCK_SIZE: usize = 64;

/// Reusable per-worker scratch matrices for chunked active-orbital BLAS evaluation.
pub(crate) struct BasisChunkScratch<R: Real> {
    pub phi: DMatrix<R>,
    pub dphi: [DMatrix<R>; 3],
    pub buf: DMatrix<R>,
    pub h_t: DMatrix<R>,
    pub c_mat: DMatrix<R>,
    pub d_local: DMatrix<R>,
}

impl<R: Real> Default for BasisChunkScratch<R> {
    fn default() -> Self {
        Self {
            phi: DMatrix::zeros(0, 0),
            dphi: std::array::from_fn(|_| DMatrix::zeros(0, 0)),
            buf: DMatrix::zeros(0, 0),
            h_t: DMatrix::zeros(0, 0),
            c_mat: DMatrix::zeros(0, 0),
            d_local: DMatrix::zeros(0, 0),
        }
    }
}

impl<R: Real> BasisChunkScratch<R> {
    /// Ensures `phi` (and `dphi[0..3]` when `need_grad`) have shape `(k_rows, b_len)` and
    /// zero-initializes them for accumulation.
    #[inline]
    pub fn reset_basis(&mut self, k_rows: usize, b_len: usize, need_grad: bool) {
        if self.phi.nrows() != k_rows || self.phi.ncols() != b_len {
            self.phi = DMatrix::zeros(k_rows, b_len);
        } else {
            self.phi.fill(R::ZERO);
        }
        if need_grad {
            for ax in 0..3 {
                if self.dphi[ax].nrows() != k_rows || self.dphi[ax].ncols() != b_len {
                    self.dphi[ax] = DMatrix::zeros(k_rows, b_len);
                } else {
                    self.dphi[ax].fill(R::ZERO);
                }
            }
        }
    }
}

/// Groups `0..n_points` by `(owner_atom, sub-octant cone)` (32 directional cones per atom)
/// relative to each atom center, sorts monotonically by radial node within each cone, and slices
/// into spatially tight chunks of at most `block_size` points (shrinking chunk bounding-sphere
/// radius ~2x and active-orbital GEMM FLOPs ~2.5x on dense solids).
#[allow(clippy::too_many_arguments)]
pub(crate) fn octant_chunks(
    n_atoms: usize,
    n_points: usize,
    grid_of: impl Fn(usize) -> usize,
    owner_of: impl Fn(usize) -> usize,
    node_of: impl Fn(usize) -> usize,
    points: &[[f64; 3]],
    atom_centers: &[[f64; 3]],
    block_size: usize,
) -> Vec<Vec<usize>> {
    let mut by_cone: Vec<Vec<(usize, usize)>> = vec![vec![]; n_atoms * 32];
    for ip in 0..n_points {
        let g = grid_of(ip);
        let owner = owner_of(g);
        let p = points[g];
        let c = atom_centers[owner];
        let dx = p[0] - c[0];
        let dy = p[1] - c[1];
        let dz = p[2] - c[2];
        let oct =
            usize::from(dx >= 0.0) | (usize::from(dy >= 0.0) << 1) | (usize::from(dz >= 0.0) << 2);
        let ax = dx.abs();
        let ay = dy.abs();
        let az = dz.abs();
        let sub = usize::from(ax >= ay) | (usize::from(az >= ax.max(ay)) << 1);
        by_cone[owner * 32 + (oct << 2) + sub].push((node_of(g), ip));
    }
    let bs = block_size.max(1);
    let mut out = Vec::with_capacity(n_points.div_ceil(bs) + 32);
    for mut bucket in by_cone {
        if bucket.is_empty() {
            continue;
        }
        bucket.sort_unstable();
        for chunk in bucket.chunks(bs) {
            out.push(chunk.iter().map(|&(_, ip)| ip).collect());
        }
    }
    out
}

/// Tight bounding sphere `(center, radius)` enclosing `grid_pts` inside `points`.
#[inline]
pub(crate) fn chunk_bounding_sphere(points: &[[f64; 3]], grid_pts: &[usize]) -> ([f64; 3], f64) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &g in grid_pts {
        let p = points[g];
        for k in 0..3 {
            if p[k] < lo[k] {
                lo[k] = p[k];
            }
            if p[k] > hi[k] {
                hi[k] = p[k];
            }
        }
    }
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let mut r2_max = 0.0_f64;
    for &g in grid_pts {
        let p = points[g];
        let d2 =
            (p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2) + (p[2] - center[2]).powi(2);
        if d2 > r2_max {
            r2_max = d2;
        }
    }
    (center, r2_max.sqrt())
}

/// Exact minimum squared distance from `target` to any point in `grid_pts`.
#[inline]
pub(crate) fn min_dist2_to_point(points: &[[f64; 3]], grid_pts: &[usize], target: [f64; 3]) -> f64 {
    let mut min_d2 = f64::INFINITY;
    for &g in grid_pts {
        let p = points[g];
        let dx = p[0] - target[0];
        let dy = p[1] - target[1];
        let dz = p[2] - target[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < min_d2 {
            min_d2 = d2;
        }
    }
    min_d2
}

/// Exact number of parallel worker accumulators to allocate for `n_items`, strictly bounded by
/// Rayon thread count and `memory_limit / 3` so matrix accumulators never trigger OOM or swap.
#[inline]
pub(crate) fn worker_count(n_items: usize, acc_bytes: usize, memory_limit: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let max_by_items = n_items.max(1);
    let max_by_mem = if acc_bytes == 0 || memory_limit == 0 {
        threads
    } else {
        (memory_limit / 3 / acc_bytes).max(1)
    };
    // For heavy matrix accumulators (>= 1 MiB per worker), cap at physical cores to halve RAM
    // footprint and prevent SMT cache/AVX2-unit thrashing inside per-thread BLAS dgemm.
    let smt_cap = if acc_bytes >= (1 << 20) && threads >= 8 {
        let logical = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(threads);
        if threads > logical / 2 {
            (logical / 2).max(4)
        } else {
            threads
        }
    } else {
        threads
    };
    threads
        .min(smt_cap)
        .min(max_by_items)
        .min(max_by_mem)
        .max(1)
}

/// Deterministic, memory-bounded parallel reduction over `0..n_items`.
///
/// Allocates AT MOST `worker_count(n_items, acc_bytes, memory_limit)` accumulators (unlike
/// Rayon's `.fold()`, which can spawn unbounded work-stealing accumulators and exhaust RAM on
/// large matrices).
pub(crate) fn parallel_range_reduce<Acc, Work, Init, Step, Merge>(
    n_items: usize,
    acc_bytes: usize,
    memory_limit: usize,
    init: Init,
    step: Step,
    merge: Merge,
) -> Acc
where
    Acc: Send,
    Init: Fn() -> (Acc, Work) + Sync,
    Step: Fn(&mut Acc, &mut Work, usize) + Sync,
    Merge: Fn(&mut Acc, Acc),
{
    if n_items == 0 {
        return init().0;
    }
    let n_workers = worker_count(n_items, acc_bytes, memory_limit);
    let slice_len = n_items.div_ceil(n_workers).max(1);
    let actual_workers = n_items.div_ceil(slice_len);
    let partials: Vec<Acc> = (0..actual_workers)
        .into_par_iter()
        .map(|w| {
            let start = w * slice_len;
            let end = (start + slice_len).min(n_items);
            let (mut acc, mut work) = init();
            for i in start..end {
                step(&mut acc, &mut work, i);
            }
            acc
        })
        .collect();
    let mut iter = partials.into_iter();
    let mut total = iter.next().expect("actual_workers >= 1");
    for part in iter {
        merge(&mut total, part);
    }
    total
}

/// Fallible / cancellable variant of [`parallel_range_reduce`].
pub(crate) fn parallel_range_try_reduce<Acc, Work, Init, Step, Merge>(
    n_items: usize,
    acc_bytes: usize,
    memory_limit: usize,
    init: Init,
    step: Step,
    merge: Merge,
) -> Result<Acc>
where
    Acc: Send,
    Init: Fn() -> (Acc, Work) + Sync,
    Step: Fn(&mut Acc, &mut Work, usize) -> Result<()> + Sync,
    Merge: Fn(&mut Acc, Acc),
{
    if n_items == 0 {
        return Ok(init().0);
    }
    let n_workers = worker_count(n_items, acc_bytes, memory_limit);
    let slice_len = n_items.div_ceil(n_workers).max(1);
    let actual_workers = n_items.div_ceil(slice_len);
    let partials: Result<Vec<Acc>> = (0..actual_workers)
        .into_par_iter()
        .map(|w| {
            let start = w * slice_len;
            let end = (start + slice_len).min(n_items);
            let (mut acc, mut work) = init();
            for i in start..end {
                step(&mut acc, &mut work, i)?;
            }
            Ok(acc)
        })
        .collect();
    let mut iter = partials?.into_iter();
    let mut total = iter.next().expect("actual_workers >= 1");
    for part in iter {
        merge(&mut total, part);
    }
    Ok(total)
}

/// Compresses a strictly increasing slice of global orbital indices into contiguous runs
/// `(local_start, global_start, len)`, turning scalar indexed gathers/scatters into AVX2
/// unit-stride slice loops.
pub(crate) fn contiguous_runs(active: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let n = active.len();
    let mut i = 0;
    while i < n {
        let g0 = active[i];
        let mut len = 1;
        while i + len < n && active[i + len] == g0 + len {
            len += 1;
        }
        runs.push((i, g0, len));
        i += len;
    }
    runs
}

/// Mirrors the lower triangle (`i > j`) of a square column-major `n x n` matrix into the upper
/// triangle (`mat[(j, i)] = mat[(i, j)]`).
#[inline]
pub(crate) fn mirror_lower_to_upper<R: Real>(mat: &mut DMatrix<R>) {
    let n = mat.nrows();
    debug_assert_eq!(n, mat.ncols());
    let s = mat.as_mut_slice();
    for j in 0..n {
        let col_j = j * n;
        for i in (j + 1)..n {
            s[i * n + j] = s[col_j + i];
        }
    }
}

/// Gathers a symmetric `ma x ma` submatrix from column-major `m x m` slice `src` using contiguous
/// index runs (`runs`), reading ONLY the lower triangle (`gj <= gi`) via unit-stride
/// `copy_from_slice` and mirroring into the upper triangle (halves L3/RAM read traffic).
#[inline]
pub(crate) fn gather_slice_runs_sym_into<R: Real>(
    src: &[R],
    m: usize,
    runs: &[(usize, usize, usize)],
    ma: usize,
    dst: &mut DMatrix<R>,
) {
    if dst.nrows() != ma || dst.ncols() != ma {
        *dst = DMatrix::zeros(ma, ma);
    }
    let dst_s = dst.as_mut_slice();
    for (rj_idx, &(lj0, gj0, len_j)) in runs.iter().enumerate() {
        for dj in 0..len_j {
            let lj = lj0 + dj;
            let gj = gj0 + dj;
            let s_col = &src[gj * m..(gj + 1) * m];
            let d_col = &mut dst_s[lj * ma..(lj + 1) * ma];
            // Diagonal run: copy `dj..len_j` (lower triangle `i >= j`).
            let rem = len_j - dj;
            d_col[lj..lj + rem].copy_from_slice(&s_col[gj..gj + rem]);
            // Strictly lower runs (`ri_idx > rj_idx`).
            for &(li0, gi0, len_i) in &runs[rj_idx + 1..] {
                d_col[li0..li0 + len_i].copy_from_slice(&s_col[gi0..gi0 + len_i]);
            }
        }
    }
    mirror_lower_to_upper(dst);
}

/// Scatters `sub` (`ma x ma`) into column-major `m x m` matrix `dst` using contiguous index runs
/// (`runs`) with unit-stride vectorizable slice updates. When `lower_only` is true, only updates
/// the lower triangle (`gi >= gj`, halving memory bandwidth for symmetric matrices; caller calls
/// [`mirror_lower_to_upper`] once after worker merge).
#[inline]
pub(crate) fn scatter_runs_into<R: Real>(
    dst: &mut DMatrix<R>,
    sub: &DMatrix<R>,
    runs: &[(usize, usize, usize)],
    lower_only: bool,
) {
    let ma = sub.nrows();
    let m = dst.nrows();
    let sub_s = sub.as_slice();
    let dst_s = dst.as_mut_slice();
    if lower_only {
        for (rj_idx, &(lj0, gj0, len_j)) in runs.iter().enumerate() {
            for dj in 0..len_j {
                let lj = lj0 + dj;
                let gj = gj0 + dj;
                let s_col = &sub_s[lj * ma..(lj + 1) * ma];
                let d_col = &mut dst_s[gj * m..(gj + 1) * m];
                let rem = len_j - dj;
                let d_diag = &mut d_col[gj..gj + rem];
                let s_diag = &s_col[lj..lj + rem];
                for k in 0..rem {
                    d_diag[k] += s_diag[k];
                }
                for &(li0, gi0, len_i) in &runs[rj_idx + 1..] {
                    let d_blk = &mut d_col[gi0..gi0 + len_i];
                    let s_blk = &s_col[li0..li0 + len_i];
                    for k in 0..len_i {
                        d_blk[k] += s_blk[k];
                    }
                }
            }
        }
    } else {
        for &(lj0, gj0, len_j) in runs {
            for dj in 0..len_j {
                let lj = lj0 + dj;
                let gj = gj0 + dj;
                let s_col = &sub_s[lj * ma..(lj + 1) * ma];
                let d_col = &mut dst_s[gj * m..(gj + 1) * m];
                for &(li0, gi0, len_i) in runs {
                    let d_blk = &mut d_col[gi0..gi0 + len_i];
                    let s_blk = &s_col[li0..li0 + len_i];
                    for k in 0..len_i {
                        d_blk[k] += s_blk[k];
                    }
                }
            }
        }
    }
}

/// Gathers `dst[(i, j)] = src[active[j] * m + active[i]]` from a column-major `m x m` slice
/// into a reused `ma x ma` matrix.
#[inline]
pub(crate) fn gather_slice_submatrix_into<R: Real>(
    src: &[R],
    m: usize,
    active: &[usize],
    dst: &mut DMatrix<R>,
) {
    let ma = active.len();
    if dst.nrows() != ma || dst.ncols() != ma {
        *dst = DMatrix::zeros(ma, ma);
    }
    let dst_s = dst.as_mut_slice();
    for (j, &gj) in active.iter().enumerate() {
        let s_col = &src[gj * m..(gj + 1) * m];
        let d_col = &mut dst_s[j * ma..(j + 1) * ma];
        for (i, &gi) in active.iter().enumerate() {
            d_col[i] = s_col[gi];
        }
    }
}

/// Gathers `dst[(i, j)] = src[(active[i], active[j])]` into a reused `ma x ma` matrix.
#[inline]
pub(crate) fn gather_submatrix_into<R: Real>(
    src: &DMatrix<R>,
    active: &[usize],
    dst: &mut DMatrix<R>,
) {
    gather_slice_submatrix_into(src.as_slice(), src.nrows(), active, dst);
}

/// Scatters `sub` (`ma x ma`) into full `m x m` matrix `dst`.
/// When `symmetrize` is true, adds `sub + sub^T` (used with [`chunk_gga_fused_op_into`]).
#[inline]
pub(crate) fn scatter_submatrix_into<R: Real>(
    dst: &mut DMatrix<R>,
    sub: &DMatrix<R>,
    active: &[usize],
    symmetrize: bool,
) {
    let ma = active.len();
    let m = dst.nrows();
    let sub_s = sub.as_slice();
    let dst_s = dst.as_mut_slice();
    if symmetrize {
        for (j, &gj) in active.iter().enumerate() {
            let s_col = &sub_s[j * ma..(j + 1) * ma];
            let d_col = &mut dst_s[gj * m..(gj + 1) * m];
            for (i, &gi) in active.iter().enumerate() {
                d_col[gi] += s_col[i];
            }
        }
        for (j, &gj) in active.iter().enumerate() {
            let s_col = &sub_s[j * ma..(j + 1) * ma];
            for (i, &gi) in active.iter().enumerate() {
                dst_s[gi * m + gj] += s_col[i];
            }
        }
    } else {
        for (j, &gj) in active.iter().enumerate() {
            let s_col = &sub_s[j * ma..(j + 1) * ma];
            let d_col = &mut dst_s[gj * m..(gj + 1) * m];
            for (i, &gi) in active.iter().enumerate() {
                d_col[gi] += s_col[i];
            }
        }
    }
}

/// Evaluates `(rho, grad_rho, tau)` on one active chunk from its local symmetric density matrix
/// `d_local` (`k_rows x k_rows`) and orbital tables `(phi, dphi)` (`k_rows x b_len`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_density_into<R: Real>(
    phi: &DMatrix<R>,
    dphi: Option<&[DMatrix<R>; 3]>,
    d_local: &DMatrix<R>,
    c_mat: &mut DMatrix<R>,
    need_grad: bool,
    need_tau: bool,
    rho_out: &mut [R],
    grho_out: &mut [Vec<R>; 3],
    tau_out: &mut [R],
) {
    let k_rows = phi.nrows();
    let b_len = phi.ncols();
    if k_rows == 0 || b_len == 0 {
        return;
    }
    if c_mat.nrows() != k_rows || c_mat.ncols() != b_len {
        *c_mat = DMatrix::zeros(k_rows, b_len);
    }
    real_product_local_into(d_local, phi, c_mat);
    for col in 0..b_len {
        rho_out[col] = phi.column(col).dot(&c_mat.column(col));
    }
    if let Some(dphi) = dphi {
        if need_grad {
            let two = R::constant(2.);
            for ax in 0..3 {
                for col in 0..b_len {
                    grho_out[ax][col] = two * dphi[ax].column(col).dot(&c_mat.column(col));
                }
            }
        }
        if need_tau {
            let half = R::constant(0.5);
            for ax in 0..3 {
                real_product_local_into(d_local, &dphi[ax], c_mat);
                for col in 0..b_len {
                    tau_out[col] += half * dphi[ax].column(col).dot(&c_mat.column(col));
                }
            }
        }
    }
}

/// Computes (or accumulates into) the lower triangle of `out (+)= basis * diag(w) * basis^T`
/// using sign-split native `dsyrk_`/`ssyrk_` (`k_rows^2 * b_len` FLOPs — half of `dgemm` — and
/// zero strided `h_t` transpose). Skips exact-zero weights (`w == 0`).
#[inline]
pub(crate) fn chunk_scalar_op_lower_into<R: Real>(
    basis: &DMatrix<R>,
    w: &[R],
    a_work: &mut DMatrix<R>,
    out: &mut DMatrix<R>,
    accum: bool,
) {
    let k_rows = basis.nrows();
    let b_len = basis.ncols();
    if k_rows == 0 || b_len == 0 {
        return;
    }
    if out.nrows() != k_rows || out.ncols() != k_rows {
        *out = DMatrix::zeros(k_rows, k_rows);
    }
    if R::COMPENSATED_SERIES {
        // Float32 keeps compensated quadrature tiles on exact `basis * h_t`.
        if a_work.nrows() != b_len || a_work.ncols() != k_rows {
            *a_work = DMatrix::zeros(b_len, k_rows);
        }
        let b_s = basis.as_slice();
        let ht_s = a_work.as_mut_slice();
        for (col, &wc) in w.iter().enumerate().take(b_len) {
            let src_col = col * k_rows;
            for row in 0..k_rows {
                ht_s[row * b_len + col] = wc * b_s[src_col + row];
            }
        }
        if accum {
            *out += quadrature_product(basis, a_work);
        } else {
            *out = quadrature_product(basis, a_work);
        }
        return;
    }
    if a_work.nrows() != k_rows || a_work.ncols() != b_len {
        *a_work = DMatrix::zeros(k_rows, b_len);
    }
    let b_s = basis.as_slice();
    let mut k_pos = 0usize;
    let mut any_neg = false;
    {
        let a_s = a_work.as_mut_slice();
        for (col, &wc) in w.iter().enumerate().take(b_len) {
            if wc > R::ZERO {
                let sw = wc.root();
                let src = &b_s[col * k_rows..(col + 1) * k_rows];
                let dst = &mut a_s[k_pos * k_rows..(k_pos + 1) * k_rows];
                for r in 0..k_rows {
                    dst[r] = sw * src[r];
                }
                k_pos += 1;
            } else if wc < R::ZERO {
                any_neg = true;
            }
        }
    }
    let mut beta = if accum { R::ONE } else { R::ZERO };
    if k_pos > 0 {
        real_syrk_lower_local(a_work, k_pos, out, R::ONE, beta);
        beta = R::ONE;
    }
    if any_neg {
        let mut k_neg = 0usize;
        {
            let a_s = a_work.as_mut_slice();
            for (col, &wc) in w.iter().enumerate().take(b_len) {
                if wc < R::ZERO {
                    let sw = (-wc).root();
                    let src = &b_s[col * k_rows..(col + 1) * k_rows];
                    let dst = &mut a_s[k_neg * k_rows..(k_neg + 1) * k_rows];
                    for r in 0..k_rows {
                        dst[r] = sw * src[r];
                    }
                    k_neg += 1;
                }
            }
        }
        if k_neg > 0 {
            real_syrk_lower_local(a_work, k_neg, out, -R::ONE, beta);
            beta = R::ONE;
        }
    }
    if beta == R::ZERO {
        // Every weight in this chunk was exact zero and `!accum`: zero the lower triangle.
        let s = out.as_mut_slice();
        for j in 0..k_rows {
            s[j * k_rows + j..(j + 1) * k_rows].fill(R::ZERO);
        }
    }
}

/// Computes full symmetric `buf = basis * diag(w) * basis^T` (`k_rows x k_rows`) into reused
/// `(h_t, buf)` via sign-split `dsyrk_` + mirror (preserves full matrix contract for callers).
#[inline]
pub(crate) fn chunk_scalar_op_into<R: Real>(
    basis: &DMatrix<R>,
    w: &[R],
    h_t: &mut DMatrix<R>,
    buf: &mut DMatrix<R>,
) {
    chunk_scalar_op_lower_into(basis, w, h_t, buf, false);
    if !R::COMPENSATED_SERIES && buf.nrows() > 0 {
        mirror_lower_to_upper(buf);
    }
}

/// Accumulates lower triangle of `acc += basis * diag(w) * basis^T` directly (`beta = 1`, zero
/// `buf` & scatter). Caller calls [`mirror_lower_to_upper`] once after worker merge.
#[inline]
pub(crate) fn chunk_scalar_op_accum<R: Real>(
    basis: &DMatrix<R>,
    w: &[R],
    h_t: &mut DMatrix<R>,
    acc: &mut DMatrix<R>,
) {
    chunk_scalar_op_lower_into(basis, w, h_t, acc, true);
}

/// Computes the algebraically fused single-DGEMM GGA half-matrix
/// `buf = Phi * (0.5 * Phi * diag(v_eff) + sum_ax dPhi[ax] * diag(u[ax]))^T`
/// using unit-stride column-major `H` (`k_rows x b_len`) and `dgemm('N', 'T')` (zero transpose).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn chunk_gga_fused_op_into<R: Real>(
    phi: &DMatrix<R>,
    dphi: &[DMatrix<R>; 3],
    v_eff: &[R],
    u_vec: [&[R]; 3],
    h_t: &mut DMatrix<R>,
    buf: &mut DMatrix<R>,
) {
    let k_rows = phi.nrows();
    let b_len = phi.ncols();
    if k_rows == 0 || b_len == 0 {
        return;
    }
    if buf.nrows() != k_rows || buf.ncols() != k_rows {
        *buf = DMatrix::zeros(k_rows, k_rows);
    }
    let half = R::constant(0.5);
    let phi_s = phi.as_slice();
    let dx_s = dphi[0].as_slice();
    let dy_s = dphi[1].as_slice();
    let dz_s = dphi[2].as_slice();
    if R::COMPENSATED_SERIES {
        if h_t.nrows() != b_len || h_t.ncols() != k_rows {
            *h_t = DMatrix::zeros(b_len, k_rows);
        }
        let ht_s = h_t.as_mut_slice();
        for col in 0..b_len {
            let vh = half * v_eff[col];
            let u0 = u_vec[0][col];
            let u1 = u_vec[1][col];
            let u2 = u_vec[2][col];
            let src_col = col * k_rows;
            for row in 0..k_rows {
                let idx = src_col + row;
                ht_s[row * b_len + col] =
                    vh * phi_s[idx] + u0 * dx_s[idx] + u1 * dy_s[idx] + u2 * dz_s[idx];
            }
        }
        *buf = quadrature_product(phi, h_t);
        return;
    }
    if h_t.nrows() != k_rows || h_t.ncols() != b_len {
        *h_t = DMatrix::zeros(k_rows, b_len);
    }
    let h_s = h_t.as_mut_slice();
    for col in 0..b_len {
        let vh = half * v_eff[col];
        let u0 = u_vec[0][col];
        let u1 = u_vec[1][col];
        let u2 = u_vec[2][col];
        let base = col * k_rows;
        let end = base + k_rows;
        let p_c = &phi_s[base..end];
        let x_c = &dx_s[base..end];
        let y_c = &dy_s[base..end];
        let z_c = &dz_s[base..end];
        let h_c = &mut h_s[base..end];
        for r in 0..k_rows {
            h_c[r] = vh * p_c[r] + u0 * x_c[r] + u1 * y_c[r] + u2 * z_c[r];
        }
    }
    real_product_nt_local(phi, h_t, buf, R::ONE, R::ZERO);
}

/// Accumulates `acc += Phi * (0.5 * Phi * diag(v_eff) + sum_ax dPhi[ax] * diag(u[ax]))^T`
/// directly (`beta = 1`, unit-stride column-major `H`, `dgemm('N', 'T')`, zero `buf` & scatter).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn chunk_gga_fused_op_accum<R: Real>(
    phi: &DMatrix<R>,
    dphi: &[DMatrix<R>; 3],
    v_eff: &[R],
    u_vec: [&[R]; 3],
    h_t: &mut DMatrix<R>,
    acc: &mut DMatrix<R>,
) {
    let k_rows = phi.nrows();
    let b_len = phi.ncols();
    if k_rows == 0 || b_len == 0 {
        return;
    }
    let half = R::constant(0.5);
    let phi_s = phi.as_slice();
    let dx_s = dphi[0].as_slice();
    let dy_s = dphi[1].as_slice();
    let dz_s = dphi[2].as_slice();
    if R::COMPENSATED_SERIES {
        if h_t.nrows() != b_len || h_t.ncols() != k_rows {
            *h_t = DMatrix::zeros(b_len, k_rows);
        }
        let ht_s = h_t.as_mut_slice();
        for col in 0..b_len {
            let vh = half * v_eff[col];
            let u0 = u_vec[0][col];
            let u1 = u_vec[1][col];
            let u2 = u_vec[2][col];
            let src_col = col * k_rows;
            for row in 0..k_rows {
                let idx = src_col + row;
                ht_s[row * b_len + col] =
                    vh * phi_s[idx] + u0 * dx_s[idx] + u1 * dy_s[idx] + u2 * dz_s[idx];
            }
        }
        *acc += quadrature_product(phi, h_t);
        return;
    }
    if h_t.nrows() != k_rows || h_t.ncols() != b_len {
        *h_t = DMatrix::zeros(k_rows, b_len);
    }
    let h_s = h_t.as_mut_slice();
    for col in 0..b_len {
        let vh = half * v_eff[col];
        let u0 = u_vec[0][col];
        let u1 = u_vec[1][col];
        let u2 = u_vec[2][col];
        let base = col * k_rows;
        let end = base + k_rows;
        let p_c = &phi_s[base..end];
        let x_c = &dx_s[base..end];
        let y_c = &dy_s[base..end];
        let z_c = &dz_s[base..end];
        let h_c = &mut h_s[base..end];
        for r in 0..k_rows {
            h_c[r] = vh * p_c[r] + u0 * x_c[r] + u1 * y_c[r] + u2 * z_c[r];
        }
    }
    real_product_nt_local(phi, h_t, acc, R::ONE, R::ONE);
}
