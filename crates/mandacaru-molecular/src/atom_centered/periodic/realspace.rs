//! Real-space periodic density, one-body, kinetic, and Fock assembly built on the shared
//! [`crate::atom_centered::quadrature`] active-shell engine.
//!
//! Instead of streaming `nk` complex Bloch matrices across the unit-cell grid on every SCF
//! iteration, this module:
//! 1. Groups grid points (either `sym.irr` or the full P1 grid) into spatially compact octant
//!    chunks via `quadrature::octant_chunks` and screens every periodic atom image at **per-shell
//!    granularity** (using bounding-sphere rejection + `AtomShells::collect_active_shells`).
//! 2. Keeps chunk basis tables resident in RAM when within `CACHE_RAM_CAP`, or seamlessly streams
//!    active shells on the fly into per-worker scratch buffers for large supercells (zero disk
//!    spill, zero OOM, zero fallback to dense complex loops).
//! 3. Uses a direct Gamma-plain real `m x m` representation (identical to molecular `Engine`) when
//!    `order == 1 && nk == 1 && k == 0` — folding periodic images of each orbital into one row —
//!    and compact space-group-symmetrized `(a, b, R)` pair blocks for general multi-k / symmetric
//!    crystals (`O(1)` grid work with respect to `nk`).
use super::{
    bloch::BlochTable,
    grid::{PeriodicGrid, Symmetric},
    lattice::KPoint,
    solid::{hermitian, Matrix},
    symmetry::{wigner, Operation},
};
use crate::atom_centered::quadrature::{
    chunk_bounding_sphere, chunk_density_into, chunk_gga_fused_op_accum, chunk_gga_fused_op_into,
    chunk_scalar_op_accum, chunk_scalar_op_into, chunk_scalar_op_lower_into, contiguous_runs,
    gather_slice_runs_sym_into, min_dist2_to_point, mirror_lower_to_upper, octant_chunks,
    parallel_range_reduce, scatter_runs_into, scatter_submatrix_into, BasisChunkScratch,
    CACHE_RAM_CAP, STREAM_BLOCK_SIZE,
};
use crate::real::MolecularReal;
use mandacaru_basis::{shell::AtomShells, Orbital, RadialMemo};
use mandacaru_math::Context;
use nalgebra::{DMatrix, DMatrixView};
use num_complex::Complex;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Target points per octant-cone chunk for `RealSpaceWedge`: 192 points gives ~3x fewer
/// gather/scatter passes than 64 while keeping chunks spatially tight inside each 1/32 cone.
const REALSPACE_BLOCK_SIZE: usize = 192;

struct ActiveImage {
    atom: usize,
    t_idx: usize,
    t_n: [i32; 3],
    /// Row offset inside the chunk's `(k_rows x b_len)` basis matrix (pair-block mode).
    offset: usize,
    /// Indices into `atom_shells[atom].shells` active on this chunk.
    shells: Vec<usize>,
    /// Local orbital indices `0..atom_orbs[atom].len()` of the active shells (pair-block mode).
    local_orbs: Vec<u16>,
}

struct WedgeChunkMeta {
    irr_idx: Vec<usize>,
    grid_pts: Vec<usize>,
    images: Vec<ActiveImage>,
    /// Precomputed block index into `pairs` for `(im1.atom, im2.atom, im2.t_n - im1.t_n)`
    /// (empty in `gamma_plain` mode).
    pair_block: Vec<u32>,
    /// Deduplicated global orbital indices for each row `0..k_rows` in `gamma_plain` mode
    /// (empty in pair-block mode or when `dense_full` is true).
    glob_orbs: Vec<usize>,
    /// Contiguous `(local_start, global_start, len)` runs of `glob_orbs` for AVX2 gather/scatter.
    runs: Vec<(usize, usize, usize)>,
    k_rows: usize,
    /// True in `gamma_plain` mode when almost all orbitals (`>= 95%`) are active on this chunk,
    /// enabling direct `m x m` BLAS (`beta = 1`) with zero gather/scatter overhead.
    dense_full: bool,
}

struct ResidentChunk<R: MolecularReal> {
    phi: DMatrix<R>,
    dphi: [DMatrix<R>; 3],
}

/// Lightweight metadata for on-the-fly active-shell streaming when the full basis table exceeds
/// [`CACHE_RAM_CAP`].
struct StreamedBasis {
    orbitals: Vec<Orbital>,
    atom_shells: Vec<AtomShells>,
    /// Translation vectors `atom_translations[at][ti]`.
    atom_t_vecs: Vec<Vec<[f64; 3]>>,
    grid_points: Vec<[f64; 3]>,
    local_pos: Vec<usize>,
    max_atom_orbs: usize,
}

enum ChunkStore<R: MolecularReal> {
    Resident(Vec<ResidentChunk<R>>),
    Streamed(Box<StreamedBasis>),
}

#[derive(Clone, Copy)]
struct PairKey {
    a: usize,
    b: usize,
    r: [i32; 3],
}

struct ShellRotBlock<R: MolecularReal> {
    src_start: usize,
    dst_start: usize,
    len: usize,
    /// Row-major `len x len` Wigner rotation `W[mp * len + mm]`.
    w: Vec<R>,
    /// True when `len == 1` and `w[0] == 1` (s-shell identity).
    identity: bool,
}

enum AtomRot<R: MolecularReal> {
    Blocks(Vec<ShellRotBlock<R>>),
    Dense {
        d_rot: DMatrix<R>,
        d_rot_t: DMatrix<R>,
    },
}

struct RealSymOp<R: MolecularReal> {
    partner: Vec<usize>,
    rot: Vec<AtomRot<R>>,
    block_target: Vec<u32>,
}

/// Cached or on-the-fly streamed real-space active-shell quadrature engine for periodic systems.
pub(in crate::atom_centered::periodic) struct RealSpaceWedge<R: MolecularReal> {
    m: usize,
    n_irr: usize,
    order: usize,
    /// True when `order == 1 && nk == 1 && k == [0, 0, 0]`: periodic images fold directly into a
    /// single real `m x m` matrix representation identical to molecular `Engine`.
    gamma_plain: bool,
    memory_limit: usize,
    atom_orbs: Vec<Vec<usize>>,
    /// `weight[sym.irr[ip]] * mult[ip] / |G|`.
    share: Vec<R>,
    /// `mult[ip] / |G|` (for one-body weights that already include `weight[g]`).
    mult_over_order: Vec<R>,
    chunks: Vec<WedgeChunkMeta>,
    store: ChunkStore<R>,
    pairs: Vec<PairKey>,
    /// Start offset of each pair block inside a flat `Vec<R>` of length `total_block_len`.
    block_offset: Vec<usize>,
    total_block_len: usize,
    /// Block index of the transposed pair `(b, a, -R)` for each block `(a, b, R)`.
    pair_transpose: Vec<usize>,
    /// Unique `r` index for each pair in `pairs`.
    pair_r_idx: Vec<usize>,
    /// `[ik][ir] = exp(+i 2 pi k_ik . R_ir)` for unique `r` vectors.
    k_phases: Vec<Vec<Complex<R>>>,
    sym_ops: Vec<RealSymOp<R>>,
    pub(in crate::atom_centered::periodic) bytes: usize,
}

fn round_integer_vec(v: [f64; 3]) -> Option<[i32; 3]> {
    let mut out = [0i32; 3];
    for i in 0..3 {
        let r = v[i].round();
        if (v[i] - r).abs() > 1e-5 {
            return None;
        }
        out[i] = r as i32;
    }
    Some(out)
}

fn mat_mul_i32(s: &[[i32; 3]; 3], v: [i32; 3]) -> [i32; 3] {
    [
        s[0][0] * v[0] + s[0][1] * v[1] + s[0][2] * v[2],
        s[1][0] * v[0] + s[1][1] * v[1] + s[1][2] * v[2],
        s[2][0] * v[0] + s[2][1] * v[1] + s[2][2] * v[2],
    ]
}

/// Evaluates active shells of one chunk into `(phi, dphi)` (either folding periodic images into
/// deduplicated global rows when `gamma_plain`, or placing each active image at `im.offset`).
#[allow(clippy::too_many_arguments)]
fn eval_chunk_basis<R: MolecularReal>(
    chunk: &WedgeChunkMeta,
    gamma_plain: bool,
    orbitals: &[Orbital],
    atom_shells: &[AtomShells],
    atom_t_vecs: &[Vec<[f64; 3]>],
    grid_points: &[[f64; 3]],
    local_pos: &[usize],
    need_grad: bool,
    row_lookup: &mut [usize],
    phi: &mut DMatrix<R>,
    dphi: &mut [DMatrix<R>; 3],
) {
    let b_len = chunk.grid_pts.len();
    let k_rows = chunk.k_rows;
    if k_rows == 0 || b_len == 0 {
        return;
    }
    let mut memo = RadialMemo::<R>::default();
    let phi_s = phi.as_mut_slice();
    let [dx, dy, dz] = dphi;
    let (dx_s, dy_s, dz_s) = if need_grad {
        (dx.as_mut_slice(), dy.as_mut_slice(), dz.as_mut_slice())
    } else {
        (&mut [][..], &mut [][..], &mut [][..])
    };
    if gamma_plain {
        if chunk.dense_full {
            for (col, &g) in chunk.grid_pts.iter().enumerate() {
                let p = grid_points[g];
                let col_base = col * k_rows;
                for im in &chunk.images {
                    let shells = &atom_shells[im.atom];
                    let tv = atom_t_vecs[im.atom][im.t_idx];
                    let q = [p[0] - tv[0], p[1] - tv[1], p[2] - tv[2]];
                    let center = shells.center;
                    let d2 = (q[0] - center[0]).powi(2)
                        + (q[1] - center[1]).powi(2)
                        + (q[2] - center[2]).powi(2);
                    if d2 > shells.max_radius * shells.max_radius {
                        continue;
                    }
                    if need_grad {
                        shells.evaluate_shells_into(
                            orbitals,
                            &im.shells,
                            q,
                            d2,
                            true,
                            &mut memo,
                            |o, val| {
                                let idx = col_base + o;
                                phi_s[idx] += val[0];
                                dx_s[idx] += val[1];
                                dy_s[idx] += val[2];
                                dz_s[idx] += val[3];
                            },
                        );
                    } else {
                        shells.evaluate_shells_into(
                            orbitals,
                            &im.shells,
                            q,
                            d2,
                            false,
                            &mut memo,
                            |o, val| {
                                phi_s[col_base + o] += val[0];
                            },
                        );
                    }
                }
            }
        } else {
            for (row, &glob_o) in chunk.glob_orbs.iter().enumerate() {
                row_lookup[glob_o] = row;
            }
            for (col, &g) in chunk.grid_pts.iter().enumerate() {
                let p = grid_points[g];
                let col_base = col * k_rows;
                for im in &chunk.images {
                    let shells = &atom_shells[im.atom];
                    let tv = atom_t_vecs[im.atom][im.t_idx];
                    let q = [p[0] - tv[0], p[1] - tv[1], p[2] - tv[2]];
                    let center = shells.center;
                    let d2 = (q[0] - center[0]).powi(2)
                        + (q[1] - center[1]).powi(2)
                        + (q[2] - center[2]).powi(2);
                    if d2 > shells.max_radius * shells.max_radius {
                        continue;
                    }
                    if need_grad {
                        shells.evaluate_shells_into(
                            orbitals,
                            &im.shells,
                            q,
                            d2,
                            true,
                            &mut memo,
                            |o, val| {
                                let idx = col_base + row_lookup[o];
                                phi_s[idx] += val[0];
                                dx_s[idx] += val[1];
                                dy_s[idx] += val[2];
                                dz_s[idx] += val[3];
                            },
                        );
                    } else {
                        shells.evaluate_shells_into(
                            orbitals,
                            &im.shells,
                            q,
                            d2,
                            false,
                            &mut memo,
                            |o, val| {
                                phi_s[col_base + row_lookup[o]] += val[0];
                            },
                        );
                    }
                }
            }
        }
    } else {
        for (col, &g) in chunk.grid_pts.iter().enumerate() {
            let p = grid_points[g];
            let col_base = col * k_rows;
            for im in &chunk.images {
                let shells = &atom_shells[im.atom];
                let tv = atom_t_vecs[im.atom][im.t_idx];
                let q = [p[0] - tv[0], p[1] - tv[1], p[2] - tv[2]];
                let center = shells.center;
                let d2 = (q[0] - center[0]).powi(2)
                    + (q[1] - center[1]).powi(2)
                    + (q[2] - center[2]).powi(2);
                if d2 > shells.max_radius * shells.max_radius {
                    continue;
                }
                for (r, &loc) in im.local_orbs.iter().enumerate() {
                    row_lookup[loc as usize] = r;
                }
                let row_off = col_base + im.offset;
                if need_grad {
                    shells.evaluate_shells_into(
                        orbitals,
                        &im.shells,
                        q,
                        d2,
                        true,
                        &mut memo,
                        |o, val| {
                            let idx = row_off + row_lookup[local_pos[o]];
                            phi_s[idx] = val[0];
                            dx_s[idx] = val[1];
                            dy_s[idx] = val[2];
                            dz_s[idx] = val[3];
                        },
                    );
                } else {
                    shells.evaluate_shells_into(
                        orbitals,
                        &im.shells,
                        q,
                        d2,
                        false,
                        &mut memo,
                        |o, val| {
                            phi_s[row_off + row_lookup[local_pos[o]]] = val[0];
                        },
                    );
                }
            }
        }
    }
}

impl<R: MolecularReal> RealSpaceWedge<R> {
    /// True when this engine covers all grid points with trivial P1 symmetry (`order == 1`).
    pub fn is_plain(&self) -> bool {
        self.order == 1
    }

    fn load_chunk<'a>(
        &'a self,
        idx: usize,
        need_grad: bool,
        scratch: &'a mut BasisChunkScratch<R>,
        row_lookup: &mut Vec<usize>,
    ) -> (&'a DMatrix<R>, &'a [DMatrix<R>; 3]) {
        match &self.store {
            ChunkStore::Resident(list) => (&list[idx].phi, &list[idx].dphi),
            ChunkStore::Streamed(sb) => {
                let chunk = &self.chunks[idx];
                let need_len = if self.gamma_plain {
                    self.m
                } else {
                    sb.max_atom_orbs
                };
                if row_lookup.len() < need_len {
                    row_lookup.resize(need_len, 0);
                }
                scratch.reset_basis(chunk.k_rows, chunk.grid_pts.len(), need_grad);
                eval_chunk_basis(
                    chunk,
                    self.gamma_plain,
                    &sb.orbitals,
                    &sb.atom_shells,
                    &sb.atom_t_vecs,
                    &sb.grid_points,
                    &sb.local_pos,
                    need_grad,
                    row_lookup,
                    &mut scratch.phi,
                    &mut scratch.dphi,
                );
                (&scratch.phi, &scratch.dphi)
            }
        }
    }

    /// Builds the real-space wedge engine for a crystal with unitary space group `sym` and shell
    /// layout `lift_shells`, automatically streaming active shells on the fly when larger than
    /// [`CACHE_RAM_CAP`].
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ctx: &Context,
        bloch: &BlochTable<R>,
        grid: &PeriodicGrid<R>,
        weight: &[R],
        sym: &Symmetric,
        operations: &[Operation],
        lift_shells: &[Vec<Vec<usize>>],
        kpoints: &[KPoint],
    ) -> Option<Self> {
        let order = sym.len();
        if order < 2 || operations.len() != order || sym.reversal.iter().any(|&r| r) {
            return None;
        }
        Self::build_inner(
            ctx,
            bloch,
            grid,
            weight,
            Some((sym, operations, lift_shells)),
            kpoints,
        )
    }

    /// Builds a plain P1 (`order == 1`) real-space active-shell engine over all grid points.
    /// When `kpoints` is Gamma-only, activates the molecular-equivalent real `m x m` folded-image
    /// representation (`gamma_plain`).
    pub fn build_plain(
        ctx: &Context,
        bloch: &BlochTable<R>,
        grid: &PeriodicGrid<R>,
        weight: &[R],
        kpoints: &[KPoint],
    ) -> Option<Self> {
        Self::build_inner(ctx, bloch, grid, weight, None, kpoints)
    }

    fn build_inner(
        ctx: &Context,
        bloch: &BlochTable<R>,
        grid: &PeriodicGrid<R>,
        weight: &[R],
        symmetry: Option<(&Symmetric, &[Operation], &[Vec<Vec<usize>>])>,
        kpoints: &[KPoint],
    ) -> Option<Self> {
        let order = symmetry.map_or(1, |(sym, _, _)| sym.len());
        let m = bloch.m();
        let n_atoms = grid.rules.len();
        let n_irr = symmetry.map_or_else(|| grid.len(), |(sym, _, _)| sym.irr.len());
        if m == 0 || n_atoms == 0 || n_irr == 0 {
            return None;
        }
        if bloch.atom_shells.iter().any(|s| !s.max_radius.is_finite()) {
            return None;
        }
        let gamma_plain =
            kpoints.len() == 1 && kpoints[0].fraction.iter().all(|f| f.abs() <= 1e-12);

        // Per-atom orbital lists and global -> local lookup.
        let mut atom_orbs: Vec<Vec<usize>> = vec![vec![]; n_atoms];
        let mut local_pos = vec![0usize; m];
        for (o, orb) in bloch.orbitals.iter().enumerate() {
            let pos = atom_orbs[orb.atom].len();
            local_pos[o] = pos;
            atom_orbs[orb.atom].push(o);
        }
        let max_atom_orbs = atom_orbs.iter().map(Vec::len).max().unwrap_or(0);

        // Precompute integer lattice rotations `S_int` and atom offsets `n_a` for every op.
        let cell = &grid.cell;
        let mut s_ints: Vec<[[i32; 3]; 3]> = Vec::new();
        let mut offset_ns: Vec<Vec<[i32; 3]>> = Vec::new();
        if let Some((_, operations, _)) = symmetry {
            s_ints.reserve(order);
            offset_ns.reserve(order);
            for op in operations {
                let mut s_int = [[0i32; 3]; 3];
                for j in 0..3 {
                    let sa: [f64; 3] = std::array::from_fn(|i| {
                        (0..3).map(|k| op.rotation[i][k] * cell.a[j][k]).sum()
                    });
                    let col = round_integer_vec(cell.fractional(sa))?;
                    for i in 0..3 {
                        s_int[i][j] = col[i];
                    }
                }
                let mut offs = Vec::with_capacity(n_atoms);
                for a in 0..n_atoms {
                    offs.push(round_integer_vec(cell.fractional(op.offset[a]))?);
                }
                s_ints.push(s_int);
                offset_ns.push(offs);
            }
        }

        let grid_of = |ip: usize| -> usize {
            match symmetry {
                Some((sym, _, _)) => sym.irr[ip] as usize,
                None => ip,
            }
        };
        let atom_centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();
        let raw_slices = octant_chunks(
            n_atoms,
            n_irr,
            grid_of,
            |g| grid.owner[g] as usize,
            |g| grid.node[g] as usize,
            &grid.points,
            &atom_centers,
            REALSPACE_BLOCK_SIZE,
        );

        // Discover per-shell active `(atom, t_idx)` images per chunk in parallel using O(1)
        // bounding-sphere rejection + exact per-shell radius screening.
        let mut chunks: Vec<WedgeChunkMeta> = raw_slices
            .into_par_iter()
            .map(|slice| {
                let grid_pts: Vec<usize> = slice.iter().map(|&ip| grid_of(ip)).collect();
                let (chunk_center, chunk_r) = chunk_bounding_sphere(&grid.points, &grid_pts);
                let mut images: Vec<ActiveImage> = Vec::new();
                let mut sh_buf = Vec::new();
                let mut orb_buf = Vec::new();
                let mut glob_orbs: Vec<usize> = Vec::new();
                let mut seen = if gamma_plain { vec![false; m] } else { vec![] };
                let mut k_rows = 0usize;

                for (at, shells) in bloch.atom_shells.iter().enumerate() {
                    if atom_orbs[at].is_empty() {
                        continue;
                    }
                    let center = shells.center;
                    let max_r = shells.max_radius;
                    let max_r2 = max_r * max_r;
                    let sphere_lim2 = (chunk_r + max_r) * (chunk_r + max_r);
                    for (ti, t) in bloch.atom_translations[at].iter().enumerate() {
                        let img_c = [
                            center[0] + t.vector[0],
                            center[1] + t.vector[1],
                            center[2] + t.vector[2],
                        ];
                        let cdx = chunk_center[0] - img_c[0];
                        let cdy = chunk_center[1] - img_c[1];
                        let cdz = chunk_center[2] - img_c[2];
                        if cdx * cdx + cdy * cdy + cdz * cdz > sphere_lim2 {
                            continue;
                        }
                        let min_d2 = min_dist2_to_point(&grid.points, &grid_pts, img_c);
                        if min_d2 > max_r2 {
                            continue;
                        }
                        orb_buf.clear();
                        shells.collect_active_shells(min_d2, &mut sh_buf, &mut orb_buf);
                        if sh_buf.is_empty() {
                            continue;
                        }
                        if gamma_plain {
                            for &o in &orb_buf {
                                if !seen[o] {
                                    seen[o] = true;
                                    glob_orbs.push(o);
                                }
                            }
                            images.push(ActiveImage {
                                atom: at,
                                t_idx: ti,
                                t_n: t.n,
                                offset: 0,
                                shells: sh_buf.clone(),
                                local_orbs: Vec::new(),
                            });
                        } else {
                            let local_orbs: Vec<u16> =
                                orb_buf.iter().map(|&o| local_pos[o] as u16).collect();
                            let count = local_orbs.len();
                            images.push(ActiveImage {
                                atom: at,
                                t_idx: ti,
                                t_n: t.n,
                                offset: k_rows,
                                shells: sh_buf.clone(),
                                local_orbs,
                            });
                            k_rows += count;
                        }
                    }
                }
                let dense_full = gamma_plain && glob_orbs.len() * 20 >= m * 19;
                let runs = if dense_full {
                    glob_orbs.clear();
                    k_rows = m;
                    Vec::new()
                } else if gamma_plain {
                    glob_orbs.sort_unstable();
                    k_rows = glob_orbs.len();
                    contiguous_runs(&glob_orbs)
                } else {
                    Vec::new()
                };
                WedgeChunkMeta {
                    irr_idx: slice,
                    grid_pts,
                    images,
                    pair_block: Vec::new(),
                    glob_orbs,
                    runs,
                    k_rows,
                    dense_full,
                }
            })
            .collect();

        // Merge consecutive `dense_full` Gamma chunks up to 256 points so BLAS `dgemm_` runs at
        // optimal inner dimension (`k = 256`) with 4x fewer calls and zero gather/scatter.
        if gamma_plain {
            const DENSE_BLOCK_SIZE: usize = 256;
            let mut merged: Vec<WedgeChunkMeta> = Vec::with_capacity(chunks.len());
            for c in chunks {
                let can_merge = merged.last().is_some_and(|prev| {
                    prev.dense_full
                        && c.dense_full
                        && prev.grid_pts.len() + c.grid_pts.len() <= DENSE_BLOCK_SIZE
                });
                if can_merge {
                    let prev = merged.last_mut().expect("checked");
                    prev.irr_idx.extend_from_slice(&c.irr_idx);
                    prev.grid_pts.extend_from_slice(&c.grid_pts);
                    for im in c.images {
                        if let Some(existing) = prev
                            .images
                            .iter_mut()
                            .find(|e| e.atom == im.atom && e.t_idx == im.t_idx)
                        {
                            existing.shells.extend_from_slice(&im.shells);
                            existing.shells.sort_unstable();
                            existing.shells.dedup();
                        } else {
                            prev.images.push(im);
                        }
                    }
                } else {
                    merged.push(c);
                }
            }
            chunks = merged;
        }

        let total_floats: usize = chunks.iter().fold(0usize, |acc, c| {
            acc.saturating_add(4 * c.k_rows * c.irr_idx.len())
        });
        let bytes = total_floats.saturating_mul(std::mem::size_of::<R>());
        let ram_cap = CACHE_RAM_CAP.min(ctx.memory_limit() / 4);
        let resident = bytes <= ram_cap;

        // Build pair-block + Fourier tables only when `!gamma_plain` (multi-k or non-Gamma).
        let mut pairs: Vec<PairKey> = Vec::new();
        let mut block_offset: Vec<usize> = Vec::new();
        let mut total_block_len = if gamma_plain { m * m } else { 0 };
        let mut pair_transpose: Vec<usize> = Vec::new();
        let mut pair_r_idx: Vec<usize> = Vec::new();
        let mut k_phases: Vec<Vec<Complex<R>>> = Vec::new();
        let mut sym_ops: Vec<RealSymOp<R>> = Vec::new();
        let mut pair_map: HashMap<(usize, usize, [i32; 3]), usize> = HashMap::new();

        if !gamma_plain {
            let mut seed_pairs: Vec<(usize, usize, [i32; 3])> = Vec::new();
            for chunk in &chunks {
                for im1 in &chunk.images {
                    for im2 in &chunk.images {
                        let diff = [
                            im2.t_n[0] - im1.t_n[0],
                            im2.t_n[1] - im1.t_n[1],
                            im2.t_n[2] - im1.t_n[2],
                        ];
                        let key = (im1.atom, im2.atom, diff);
                        if let std::collections::hash_map::Entry::Vacant(e) = pair_map.entry(key) {
                            let id = pairs.len();
                            e.insert(id);
                            pairs.push(PairKey {
                                a: im1.atom,
                                b: im2.atom,
                                r: diff,
                            });
                            seed_pairs.push(key);
                        }
                    }
                }
            }
            if let Some((_, operations, _)) = symmetry {
                for &(a, b, r) in &seed_pairs {
                    for g in 0..order {
                        let pa = operations[g].partner[a];
                        let pb = operations[g].partner[b];
                        let na = offset_ns[g][a];
                        let nb = offset_ns[g][b];
                        let sr = mat_mul_i32(&s_ints[g], r);
                        let rp = [
                            sr[0] + nb[0] - na[0],
                            sr[1] + nb[1] - na[1],
                            sr[2] + nb[2] - na[2],
                        ];
                        for &(ka, kb, kr) in &[(pa, pb, rp), (pb, pa, [-rp[0], -rp[1], -rp[2]])] {
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                pair_map.entry((ka, kb, kr))
                            {
                                let id = pairs.len();
                                e.insert(id);
                                pairs.push(PairKey {
                                    a: ka,
                                    b: kb,
                                    r: kr,
                                });
                            }
                        }
                    }
                }
            } else {
                for &(a, b, r) in &seed_pairs {
                    let tr = (b, a, [-r[0], -r[1], -r[2]]);
                    if let std::collections::hash_map::Entry::Vacant(e) = pair_map.entry(tr) {
                        let id = pairs.len();
                        e.insert(id);
                        pairs.push(PairKey {
                            a: b,
                            b: a,
                            r: [-r[0], -r[1], -r[2]],
                        });
                    }
                }
            }

            block_offset.reserve(pairs.len());
            pair_transpose.reserve(pairs.len());
            pair_r_idx.reserve(pairs.len());
            let mut r_map: HashMap<[i32; 3], usize> = HashMap::new();
            let mut r_list: Vec<[i32; 3]> = Vec::new();
            for pk in &pairs {
                block_offset.push(total_block_len);
                total_block_len += atom_orbs[pk.a].len() * atom_orbs[pk.b].len();
                let tr = *pair_map.get(&(pk.b, pk.a, [-pk.r[0], -pk.r[1], -pk.r[2]]))?;
                pair_transpose.push(tr);
                let ir = *r_map.entry(pk.r).or_insert_with(|| {
                    let id = r_list.len();
                    r_list.push(pk.r);
                    id
                });
                pair_r_idx.push(ir);
            }

            for chunk in &mut chunks {
                let n_img = chunk.images.len();
                let mut pb = vec![0u32; n_img * n_img];
                for i1 in 0..n_img {
                    let a1 = chunk.images[i1].atom;
                    let n1 = chunk.images[i1].t_n;
                    for i2 in 0..n_img {
                        let a2 = chunk.images[i2].atom;
                        let n2 = chunk.images[i2].t_n;
                        let diff = [n2[0] - n1[0], n2[1] - n1[1], n2[2] - n1[2]];
                        pb[i1 * n_img + i2] = pair_map[&(a1, a2, diff)] as u32;
                    }
                }
                chunk.pair_block = pb;
            }

            k_phases = kpoints
                .iter()
                .map(|kp| {
                    let f = kp.fraction;
                    r_list
                        .iter()
                        .map(|r| {
                            let angle = 2.
                                * PI
                                * (f[0] * r[0] as f64 + f[1] * r[1] as f64 + f[2] * r[2] as f64);
                            Complex::new(R::constant(angle.cos()), R::constant(angle.sin()))
                        })
                        .collect()
                })
                .collect();
        }

        if let Some((_, operations, lift_shells)) = symmetry {
            sym_ops.reserve(order);
            for (g, op) in operations.iter().enumerate() {
                let mut rot = Vec::with_capacity(n_atoms);
                for a in 0..n_atoms {
                    let pa = op.partner[a];
                    let ma = atom_orbs[a].len();
                    if atom_orbs[pa].len() != ma {
                        return None;
                    }
                    let mut blocks = Vec::with_capacity(lift_shells[a].len());
                    let mut contiguous = true;
                    for (from_shell, to_shell) in lift_shells[a].iter().zip(&lift_shells[pa]) {
                        let len = from_shell.len();
                        if len == 0 || to_shell.len() != len {
                            contiguous = false;
                            break;
                        }
                        let src_start = local_pos[from_shell[0]];
                        let dst_start = local_pos[to_shell[0]];
                        let ok = from_shell
                            .iter()
                            .enumerate()
                            .all(|(i, &o)| local_pos[o] == src_start + i)
                            && to_shell
                                .iter()
                                .enumerate()
                                .all(|(i, &o)| local_pos[o] == dst_start + i);
                        if !ok {
                            contiguous = false;
                            break;
                        }
                        let ell = (len - 1) / 2;
                        let w = wigner(&op.rotation, ell);
                        let mut flat = Vec::with_capacity(len * len);
                        for row in &w {
                            for &val in row {
                                flat.push(R::constant(val));
                            }
                        }
                        let identity = len == 1 && (w[0][0] - 1.0).abs() < 1e-14;
                        blocks.push(ShellRotBlock {
                            src_start,
                            dst_start,
                            len,
                            w: flat,
                            identity,
                        });
                    }
                    if contiguous {
                        rot.push(AtomRot::Blocks(blocks));
                    } else {
                        let mut mat = DMatrix::<R>::zeros(ma, ma);
                        for (from_shell, to_shell) in lift_shells[a].iter().zip(&lift_shells[pa]) {
                            let ell = (from_shell.len() - 1) / 2;
                            let w = wigner(&op.rotation, ell);
                            for (mp, &to_orb) in to_shell.iter().enumerate() {
                                for (mm, &from_orb) in from_shell.iter().enumerate() {
                                    mat[(local_pos[to_orb], local_pos[from_orb])] =
                                        R::constant(w[mp][mm]);
                                }
                            }
                        }
                        let d_rot_t = mat.transpose();
                        rot.push(AtomRot::Dense {
                            d_rot: mat,
                            d_rot_t,
                        });
                    }
                }
                let block_target = if gamma_plain {
                    Vec::new()
                } else {
                    let mut bt = Vec::with_capacity(pairs.len());
                    for pk in &pairs {
                        let pa = op.partner[pk.a];
                        let pb = op.partner[pk.b];
                        let na = offset_ns[g][pk.a];
                        let nb = offset_ns[g][pk.b];
                        let sr = mat_mul_i32(&s_ints[g], pk.r);
                        let rp = [
                            sr[0] + nb[0] - na[0],
                            sr[1] + nb[1] - na[1],
                            sr[2] + nb[2] - na[2],
                        ];
                        let target = *pair_map.get(&(pa, pb, rp))?;
                        bt.push(target as u32);
                    }
                    bt
                };
                sym_ops.push(RealSymOp {
                    partner: op.partner.clone(),
                    rot,
                    block_target,
                });
            }
        }

        let atom_t_vecs: Vec<Vec<[f64; 3]>> = bloch
            .atom_translations
            .iter()
            .map(|list| list.iter().map(|t| t.vector).collect())
            .collect();

        let (store, reported_bytes) = if resident {
            let lookup_len = if gamma_plain { m } else { max_atom_orbs };
            let res: Vec<ResidentChunk<R>> = chunks
                .par_iter()
                .map_init(
                    || vec![0usize; lookup_len],
                    |row_lookup, chunk| {
                        let b_len = chunk.grid_pts.len();
                        let k_rows = chunk.k_rows;
                        let mut phi = DMatrix::<R>::zeros(k_rows, b_len);
                        let mut dphi = [
                            DMatrix::<R>::zeros(k_rows, b_len),
                            DMatrix::<R>::zeros(k_rows, b_len),
                            DMatrix::<R>::zeros(k_rows, b_len),
                        ];
                        eval_chunk_basis(
                            chunk,
                            gamma_plain,
                            &bloch.orbitals,
                            &bloch.atom_shells,
                            &atom_t_vecs,
                            &grid.points,
                            &local_pos,
                            true,
                            row_lookup,
                            &mut phi,
                            &mut dphi,
                        );
                        ResidentChunk { phi, dphi }
                    },
                )
                .collect();
            (ChunkStore::Resident(res), bytes)
        } else {
            let sb = StreamedBasis {
                orbitals: bloch.orbitals.clone(),
                atom_shells: bloch.atom_shells.clone(),
                atom_t_vecs,
                grid_points: grid.points.clone(),
                local_pos,
                max_atom_orbs,
            };
            (ChunkStore::Streamed(Box::new(sb)), 0)
        };

        let (mult_over_order, share) = match symmetry {
            Some((sym, _, _)) => {
                let inv_order = 1.0 / order as f64;
                let moo: Vec<R> = (0..n_irr)
                    .map(|ip| R::constant(sym.mult[ip] * inv_order))
                    .collect();
                let sh: Vec<R> = (0..n_irr)
                    .map(|ip| weight[sym.irr[ip] as usize] * moo[ip])
                    .collect();
                (moo, sh)
            }
            None => (vec![R::ONE; n_irr], weight.to_vec()),
        };

        Some(Self {
            m,
            n_irr,
            order,
            gamma_plain,
            memory_limit: ctx.memory_limit(),
            atom_orbs,
            share,
            mult_over_order,
            chunks,
            store,
            pairs,
            block_offset,
            total_block_len,
            pair_transpose,
            pair_r_idx,
            k_phases,
            sym_ops,
            bytes: reported_bytes,
        })
    }

    /// Applies `scale * sum_{g in G} U_g[m_in]` to a flat real-space block table `m_in`.
    pub fn symmetrize(&self, m_in: &[R], scale: R) -> Vec<R> {
        if self.order == 1 {
            if scale == R::ONE {
                return m_in.to_vec();
            }
            return m_in.iter().map(|&v| v * scale).collect();
        }
        let nonzero: Vec<usize> = (0..self.pairs.len())
            .filter(|&idx| {
                let pk = self.pairs[idx];
                let len = self.atom_orbs[pk.a].len() * self.atom_orbs[pk.b].len();
                let off = self.block_offset[idx];
                m_in[off..off + len].iter().any(|&v| v != R::ZERO)
            })
            .collect();
        let max_ma = self.atom_orbs.iter().map(Vec::len).max().unwrap_or(0);
        let acc_bytes = self.total_block_len * std::mem::size_of::<R>();
        let mut out = parallel_range_reduce(
            self.sym_ops.len(),
            acc_bytes,
            self.memory_limit,
            || {
                (
                    vec![R::ZERO; self.total_block_len],
                    (
                        vec![R::ZERO; max_ma * max_ma],
                        DMatrix::<R>::zeros(max_ma, max_ma),
                        DMatrix::<R>::zeros(max_ma, max_ma),
                    ),
                )
            },
            |acc, (tmp_buf, tmp_mat, rot_mat), oi| {
                let op = &self.sym_ops[oi];
                for &idx in &nonzero {
                    let pk = self.pairs[idx];
                    let ma = self.atom_orbs[pk.a].len();
                    let mb = self.atom_orbs[pk.b].len();
                    let off = self.block_offset[idx];
                    let dst_off = self.block_offset[op.block_target[idx] as usize];
                    let src = &m_in[off..off + ma * mb];
                    let dst = &mut acc[dst_off..dst_off + ma * mb];
                    match (&op.rot[pk.a], &op.rot[pk.b]) {
                        (AtomRot::Blocks(left), AtomRot::Blocks(right)) => {
                            let tmp = &mut tmp_buf[..ma * mb];
                            for blk in left {
                                if blk.identity {
                                    for col in 0..mb {
                                        tmp[col * ma + blk.dst_start] =
                                            src[col * ma + blk.src_start];
                                    }
                                } else {
                                    let len = blk.len;
                                    for col in 0..mb {
                                        let s_base = col * ma + blk.src_start;
                                        let t_base = col * ma + blk.dst_start;
                                        for mp in 0..len {
                                            let w_row = &blk.w[mp * len..(mp + 1) * len];
                                            let mut sum = R::ZERO;
                                            for mm in 0..len {
                                                sum += w_row[mm] * src[s_base + mm];
                                            }
                                            tmp[t_base + mp] = sum;
                                        }
                                    }
                                }
                            }
                            for blk in right {
                                if blk.identity {
                                    let t_col = &tmp[blk.src_start * ma..(blk.src_start + 1) * ma];
                                    let d_col =
                                        &mut dst[blk.dst_start * ma..(blk.dst_start + 1) * ma];
                                    for row in 0..ma {
                                        d_col[row] += t_col[row];
                                    }
                                } else {
                                    let len = blk.len;
                                    for mp in 0..len {
                                        let w_row = &blk.w[mp * len..(mp + 1) * len];
                                        let d_col = &mut dst[(blk.dst_start + mp) * ma
                                            ..(blk.dst_start + mp + 1) * ma];
                                        for mm in 0..len {
                                            let coeff = w_row[mm];
                                            let t_col = &tmp[(blk.src_start + mm) * ma
                                                ..(blk.src_start + mm + 1) * ma];
                                            for row in 0..ma {
                                                d_col[row] += coeff * t_col[row];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {
                            let src_v = DMatrixView::from_slice(src, ma, mb);
                            tmp_mat.resize_mut(ma, mb, R::ZERO);
                            rot_mat.resize_mut(ma, mb, R::ZERO);
                            let d_a = match &op.rot[pk.a] {
                                AtomRot::Dense { d_rot, .. } => d_rot.clone(),
                                AtomRot::Blocks(blks) => {
                                    let mut m_dense = DMatrix::<R>::zeros(ma, ma);
                                    for b in blks {
                                        for mp in 0..b.len {
                                            for mm in 0..b.len {
                                                m_dense[(b.dst_start + mp, b.src_start + mm)] =
                                                    b.w[mp * b.len + mm];
                                            }
                                        }
                                    }
                                    m_dense
                                }
                            };
                            let d_bt = match &op.rot[pk.b] {
                                AtomRot::Dense { d_rot_t, .. } => d_rot_t.clone(),
                                AtomRot::Blocks(blks) => {
                                    let mut m_dense = DMatrix::<R>::zeros(mb, mb);
                                    for b in blks {
                                        for mp in 0..b.len {
                                            for mm in 0..b.len {
                                                m_dense[(b.src_start + mm, b.dst_start + mp)] =
                                                    b.w[mp * b.len + mm];
                                            }
                                        }
                                    }
                                    m_dense
                                }
                            };
                            d_a.mul_to(&src_v, tmp_mat);
                            tmp_mat.mul_to(&d_bt, rot_mat);
                            for (d, &s) in dst.iter_mut().zip(rot_mat.as_slice()) {
                                *d += s;
                            }
                        }
                    }
                }
            },
            |dst, src| {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d += s;
                }
            },
        );
        if scale != R::ONE {
            for v in &mut out {
                *v *= scale;
            }
        }
        out
    }

    /// Builds the space-group-symmetrized real-space density representation of one spin channel
    /// from its IBZ Bloch orbitals `coefficients[0..nk]` and `occupations[0..nk]`.
    pub fn density_from_k(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        kpoints: &[KPoint],
    ) -> Vec<R> {
        let m = self.m;
        if self.gamma_plain {
            let c = &coefficients[0];
            let occ = &occupations[0];
            let wk = R::constant(kpoints[0].weight);
            let mut d_mat = DMatrix::<R>::zeros(m, m);
            let used: Vec<usize> = occ
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| (f.mag() > R::constant(1e-14)).then_some(i))
                .collect();
            if !used.is_empty() {
                let mut c_re = DMatrix::<R>::zeros(m, used.len());
                let mut c_im = DMatrix::<R>::zeros(m, used.len());
                let mut w_re = DMatrix::<R>::zeros(used.len(), m);
                let mut w_im = DMatrix::<R>::zeros(used.len(), m);
                let mut any_im = false;
                for (u, &i) in used.iter().enumerate() {
                    let f = wk * occ[i];
                    for a in 0..m {
                        let z = c[(a, i)];
                        c_re[(a, u)] = z.re;
                        w_re[(u, a)] = f * z.re;
                        if z.im != R::ZERO {
                            any_im = true;
                            c_im[(a, u)] = z.im;
                            w_im[(u, a)] = f * z.im;
                        }
                    }
                }
                mandacaru_math::gemm::real_product_into(&c_re, &w_re, &mut d_mat);
                if any_im {
                    let mut tmp = DMatrix::<R>::zeros(m, m);
                    mandacaru_math::gemm::real_product_into(&c_im, &w_im, &mut tmp);
                    d_mat += tmp;
                }
            }
            let sym_d = self.symmetrize_gamma_mat(&d_mat, R::constant(1.0 / self.order as f64));
            return sym_d.data.into();
        }
        let mut p_ks: Vec<Option<Matrix<R>>> = Vec::with_capacity(kpoints.len());
        for (k, kp) in kpoints.iter().enumerate() {
            let c = &coefficients[k];
            let occ = &occupations[k];
            let wk = R::constant(kp.weight);
            let mut p_k = Matrix::<R>::zeros(m, m);
            let mut any = false;
            for (i, &f) in occ.iter().enumerate() {
                if f.mag() > R::constant(1e-14) {
                    any = true;
                    let col = c.column(i);
                    p_k += (col * col.adjoint()) * Complex::new(wk * f, R::ZERO);
                }
            }
            p_ks.push(any.then_some(p_k));
        }
        let mut d_ibz = vec![R::ZERO; self.total_block_len];
        for (idx, pk) in self.pairs.iter().enumerate() {
            let oa = &self.atom_orbs[pk.a];
            let ob = &self.atom_orbs[pk.b];
            let ma = oa.len();
            let off = self.block_offset[idx];
            let ir = self.pair_r_idx[idx];
            let dst = &mut d_ibz[off..off + ma * ob.len()];
            for (k, p_opt) in p_ks.iter().enumerate() {
                let Some(p_k) = p_opt else { continue };
                let ph = self.k_phases[k][ir];
                for (lb, &gb) in ob.iter().enumerate() {
                    let col_off = lb * ma;
                    for (la, &ga) in oa.iter().enumerate() {
                        let z = p_k[(ga, gb)];
                        dst[col_off + la] += z.re * ph.re + z.im * ph.im;
                    }
                }
            }
        }
        self.symmetrize(&d_ibz, R::constant(1.0 / self.order as f64))
    }

    /// Builds the real-space density representation from a Gamma-point real AO density matrix `p`
    /// (used by PEXSI, which works directly on AO density matrices without eigenvectors).
    pub fn density_from_real_gamma(&self, p: &DMatrix<R>) -> Vec<R> {
        if self.gamma_plain {
            let sym_p = self.symmetrize_gamma_mat(p, R::constant(1.0 / self.order as f64));
            return sym_p.data.into();
        }
        let mut d_ibz = vec![R::ZERO; self.total_block_len];
        for (idx, pk) in self.pairs.iter().enumerate() {
            let oa = &self.atom_orbs[pk.a];
            let ob = &self.atom_orbs[pk.b];
            let ma = oa.len();
            let off = self.block_offset[idx];
            let dst = &mut d_ibz[off..off + ma * ob.len()];
            for (lb, &gb) in ob.iter().enumerate() {
                let col_off = lb * ma;
                for (la, &ga) in oa.iter().enumerate() {
                    dst[col_off + la] = p[(ga, gb)];
                }
            }
        }
        self.symmetrize(&d_ibz, R::constant(1.0 / self.order as f64))
    }

    fn gather_pair_d_local(&self, chunk: &WedgeChunkMeta, d_sym: &[R], d_local: &mut DMatrix<R>) {
        let k_rows = chunk.k_rows;
        if d_local.nrows() != k_rows || d_local.ncols() != k_rows {
            *d_local = DMatrix::zeros(k_rows, k_rows);
        }
        let n_img = chunk.images.len();
        let d_slice = d_local.as_mut_slice();
        for i2 in 0..n_img {
            let im2 = &chunk.images[i2];
            for i1 in 0..n_img {
                let im1 = &chunk.images[i1];
                let ma_full = self.atom_orbs[im1.atom].len();
                let blk = chunk.pair_block[i1 * n_img + i2] as usize;
                let src = &d_sym[self.block_offset[blk]..];
                for (r2, &l2) in im2.local_orbs.iter().enumerate() {
                    let s_col = &src[l2 as usize * ma_full..];
                    let d_col = &mut d_slice[(im2.offset + r2) * k_rows + im1.offset..];
                    for (r1, &l1) in im1.local_orbs.iter().enumerate() {
                        d_col[r1] = s_col[l1 as usize];
                    }
                }
            }
        }
    }

    /// Evaluates `(rho, grad_rho, tau)` on the irreducible wedge (or full P1 grid) using the
    /// shared [`chunk_density_into`] BLAS kernel.
    pub fn eval_density_wedge(
        &self,
        d_sym: &[R],
        gradient: bool,
        meta: bool,
    ) -> (Vec<R>, [Vec<R>; 3], Vec<R>) {
        let need_grad = gradient || meta;
        let d_full = self
            .gamma_plain
            .then(|| DMatrix::from_column_slice(self.m, self.m, d_sym));
        let worker_bytes = (4 * self.m * 256 + self.m * self.m) * std::mem::size_of::<R>();
        let parts = parallel_range_reduce(
            self.chunks.len(),
            worker_bytes.max(1 << 20),
            self.memory_limit,
            || {
                (
                    Vec::<(&[usize], Vec<R>, [Vec<R>; 3], Vec<R>)>::new(),
                    (BasisChunkScratch::<R>::default(), Vec::<usize>::new()),
                )
            },
            |acc, (scratch, row_lookup), ci| {
                let chunk = &self.chunks[ci];
                let b_len = chunk.irr_idx.len();
                let mut rho = vec![R::ZERO; b_len];
                let mut grho: [Vec<R>; 3] = if gradient {
                    std::array::from_fn(|_| vec![R::ZERO; b_len])
                } else {
                    std::array::from_fn(|_| vec![])
                };
                let mut tau = if meta { vec![R::ZERO; b_len] } else { vec![] };
                if chunk.k_rows == 0 || b_len == 0 {
                    acc.push((chunk.irr_idx.as_slice(), rho, grho, tau));
                    return;
                }
                if self.gamma_plain && chunk.dense_full {
                    let d_ref = d_full.as_ref().expect("gamma_plain sets d_full");
                    let mut c_mat = std::mem::replace(&mut scratch.c_mat, DMatrix::zeros(0, 0));
                    {
                        let (phi, dphi) = self.load_chunk(ci, need_grad, scratch, row_lookup);
                        chunk_density_into(
                            phi,
                            need_grad.then_some(dphi),
                            d_ref,
                            &mut c_mat,
                            gradient,
                            meta,
                            &mut rho,
                            &mut grho,
                            &mut tau,
                        );
                    }
                    scratch.c_mat = c_mat;
                } else {
                    if self.gamma_plain {
                        gather_slice_runs_sym_into(
                            d_sym,
                            self.m,
                            &chunk.runs,
                            chunk.k_rows,
                            &mut scratch.d_local,
                        );
                    } else {
                        self.gather_pair_d_local(chunk, d_sym, &mut scratch.d_local);
                    }
                    let d_local = std::mem::replace(&mut scratch.d_local, DMatrix::zeros(0, 0));
                    let mut c_mat = std::mem::replace(&mut scratch.c_mat, DMatrix::zeros(0, 0));
                    {
                        let (phi, dphi) = self.load_chunk(ci, need_grad, scratch, row_lookup);
                        chunk_density_into(
                            phi,
                            need_grad.then_some(dphi),
                            &d_local,
                            &mut c_mat,
                            gradient,
                            meta,
                            &mut rho,
                            &mut grho,
                            &mut tau,
                        );
                    }
                    scratch.d_local = d_local;
                    scratch.c_mat = c_mat;
                }
                acc.push((chunk.irr_idx.as_slice(), rho, grho, tau));
            },
            |a, b| a.extend(b),
        );

        let mut rho = vec![R::ZERO; self.n_irr];
        let mut grho: [Vec<R>; 3] = if gradient {
            std::array::from_fn(|_| vec![R::ZERO; self.n_irr])
        } else {
            std::array::from_fn(|_| vec![])
        };
        let mut tau = if meta {
            vec![R::ZERO; self.n_irr]
        } else {
            vec![]
        };
        for (irr_idx, r, g, t) in parts {
            for (loc, &ip) in irr_idx.iter().enumerate() {
                rho[ip] = r[loc];
                if gradient {
                    for ax in 0..3 {
                        grho[ax][ip] = g[ax][loc];
                    }
                }
                if meta {
                    tau[ip] = t[loc];
                }
            }
        }
        (rho, grho, tau)
    }

    fn scatter_pair_local(&self, chunk: &WedgeChunkMeta, local: &DMatrix<R>, out: &mut [R]) {
        let n_img = chunk.images.len();
        let k_rows = local.nrows();
        let src = local.as_slice();
        for i2 in 0..n_img {
            let im2 = &chunk.images[i2];
            for i1 in 0..n_img {
                let im1 = &chunk.images[i1];
                let ma_full = self.atom_orbs[im1.atom].len();
                let blk = chunk.pair_block[i1 * n_img + i2] as usize;
                let dst = &mut out[self.block_offset[blk]..];
                for (r2, &l2) in im2.local_orbs.iter().enumerate() {
                    let d_col = &mut dst[l2 as usize * ma_full..];
                    let s_col = &src[(im2.offset + r2) * k_rows + im1.offset..];
                    for (r1, &l1) in im1.local_orbs.iter().enumerate() {
                        d_col[l1 as usize] += s_col[r1];
                    }
                }
            }
        }
    }

    fn add_transpose(&self, m_in: &[R]) -> Vec<R> {
        let mut out = m_in.to_vec();
        for (idx, pk) in self.pairs.iter().enumerate() {
            let ma = self.atom_orbs[pk.a].len();
            let mb = self.atom_orbs[pk.b].len();
            let dst_off = self.block_offset[idx];
            let tr_off = self.block_offset[self.pair_transpose[idx]];
            let tr_slice = &m_in[tr_off..tr_off + mb * ma];
            let dst_slice = &mut out[dst_off..dst_off + ma * mb];
            for l2 in 0..mb {
                let col_off = l2 * ma;
                for l1 in 0..ma {
                    dst_slice[col_off + l1] += tr_slice[l1 * mb + l2];
                }
            }
        }
        out
    }

    /// Applies `scale * sum_{g in G} U_g * mat * U_g^T` directly on a real `m x m` Gamma matrix
    /// using block-diagonal per-shell Wigner rotations (`O(order * m^2 * avg_shell_len)`).
    fn symmetrize_gamma_mat(&self, mat: &DMatrix<R>, scale: R) -> DMatrix<R> {
        let m = self.m;
        if self.order == 1 {
            if scale == R::ONE {
                return mat.clone();
            }
            return mat.map(|v| v * scale);
        }
        let n_atoms = self.atom_orbs.len();
        let src_s = mat.as_slice();
        let acc_bytes = 2 * m * m * std::mem::size_of::<R>();
        let mut out = parallel_range_reduce(
            self.sym_ops.len(),
            acc_bytes,
            self.memory_limit,
            || (DMatrix::<R>::zeros(m, m), vec![R::ZERO; m * m]),
            |acc, tmp_s, oi| {
                let op = &self.sym_ops[oi];
                // Step 1: `tmp = U_g * mat` (column-by-column left shell rotations).
                for col in 0..m {
                    let s_col = &src_s[col * m..(col + 1) * m];
                    let t_col = &mut tmp_s[col * m..(col + 1) * m];
                    for a in 0..n_atoms {
                        let pa = op.partner[a];
                        let oa = &self.atom_orbs[a];
                        let opa = &self.atom_orbs[pa];
                        match &op.rot[a] {
                            AtomRot::Blocks(blks) => {
                                for blk in blks {
                                    if blk.identity {
                                        t_col[opa[blk.dst_start]] = s_col[oa[blk.src_start]];
                                    } else {
                                        let len = blk.len;
                                        for mp in 0..len {
                                            let w_row = &blk.w[mp * len..(mp + 1) * len];
                                            let mut sum = R::ZERO;
                                            for mm in 0..len {
                                                sum += w_row[mm] * s_col[oa[blk.src_start + mm]];
                                            }
                                            t_col[opa[blk.dst_start + mp]] = sum;
                                        }
                                    }
                                }
                            }
                            AtomRot::Dense { d_rot, .. } => {
                                let ma = oa.len();
                                for mp in 0..ma {
                                    let mut sum = R::ZERO;
                                    for mm in 0..ma {
                                        sum += d_rot[(mp, mm)] * s_col[oa[mm]];
                                    }
                                    t_col[opa[mp]] = sum;
                                }
                            }
                        }
                    }
                }
                // Step 2: `acc += tmp * U_g^T` (contiguous column-major AXPY right rotations).
                let acc_s = acc.as_mut_slice();
                for b in 0..n_atoms {
                    let pb = op.partner[b];
                    let ob = &self.atom_orbs[b];
                    let opb = &self.atom_orbs[pb];
                    match &op.rot[b] {
                        AtomRot::Blocks(blks) => {
                            for blk in blks {
                                if blk.identity {
                                    let t_col =
                                        &tmp_s[ob[blk.src_start] * m..(ob[blk.src_start] + 1) * m];
                                    let d_col = &mut acc_s
                                        [opb[blk.dst_start] * m..(opb[blk.dst_start] + 1) * m];
                                    for row in 0..m {
                                        d_col[row] += t_col[row];
                                    }
                                } else {
                                    let len = blk.len;
                                    for mp in 0..len {
                                        let w_row = &blk.w[mp * len..(mp + 1) * len];
                                        let d_idx = opb[blk.dst_start + mp];
                                        let d_col = &mut acc_s[d_idx * m..(d_idx + 1) * m];
                                        for mm in 0..len {
                                            let coeff = w_row[mm];
                                            let s_idx = ob[blk.src_start + mm];
                                            let t_col = &tmp_s[s_idx * m..(s_idx + 1) * m];
                                            for row in 0..m {
                                                d_col[row] += coeff * t_col[row];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        AtomRot::Dense { d_rot, .. } => {
                            let mb = ob.len();
                            for mp in 0..mb {
                                let d_idx = opb[mp];
                                let d_col = &mut acc_s[d_idx * m..(d_idx + 1) * m];
                                for mm in 0..mb {
                                    let coeff = d_rot[(mp, mm)];
                                    let s_idx = ob[mm];
                                    let t_col = &tmp_s[s_idx * m..(s_idx + 1) * m];
                                    for row in 0..m {
                                        d_col[row] += coeff * t_col[row];
                                    }
                                }
                            }
                        }
                    }
                }
            },
            |a, b| *a += b,
        );
        if scale != R::ONE {
            for v in out.as_mut_slice() {
                *v *= scale;
            }
        }
        out
    }

    fn real_to_gamma_k(&self, mat: &DMatrix<R>) -> Vec<Matrix<R>> {
        let sym = self.symmetrize_gamma_mat(mat, R::ONE);
        let m = self.m;
        let fk = Matrix::<R>::from_fn(m, m, |i, j| Complex::new(sym[(i, j)], R::ZERO));
        vec![hermitian(&fk)]
    }

    fn fourier_to_k(&self, real_blocks: &[R]) -> Vec<Matrix<R>> {
        let m = self.m;
        if self.gamma_plain {
            let fk =
                Matrix::<R>::from_fn(m, m, |i, j| Complex::new(real_blocks[j * m + i], R::ZERO));
            return vec![hermitian(&fk)];
        }
        let nk = self.k_phases.len();
        (0..nk)
            .map(|ik| {
                let mut fk = Matrix::<R>::zeros(m, m);
                let phases = &self.k_phases[ik];
                for (idx, pk) in self.pairs.iter().enumerate() {
                    let ph = phases[self.pair_r_idx[idx]];
                    let oa = &self.atom_orbs[pk.a];
                    let ob = &self.atom_orbs[pk.b];
                    let ma = oa.len();
                    let off = self.block_offset[idx];
                    let mat = &real_blocks[off..off + ma * ob.len()];
                    for (lb, &gb) in ob.iter().enumerate() {
                        let col_off = lb * ma;
                        for (la, &ga) in oa.iter().enumerate() {
                            let v = mat[col_off + la];
                            let dst = &mut fk[(ga, gb)];
                            dst.re += ph.re * v;
                            dst.im += ph.im * v;
                        }
                    }
                }
                hermitian(&fk)
            })
            .collect()
    }

    /// Integrates one spin channel's semilocal Fock matrices AND an optional scalar shift matrix
    /// (such as Kerker/Resta/Thomas-Fermi/Herbst-Levitt `dv_damp * share`) in **ONE** chunk pass,
    /// evaluating/loading `phi` once per chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn fock_matrices_and_shift_from_wedge(
        &self,
        v_eff_irr: &[R],
        u_irr: Option<&[Vec<R>; 3]>,
        tau_w_irr: Option<&[R]>,
        shift_irr: Option<&[R]>,
    ) -> (Vec<Matrix<R>>, Option<Vec<Matrix<R>>>) {
        let half = R::constant(0.5);
        let need_grad = u_irr.is_some() || tau_w_irr.is_some();
        let has_shift = shift_irr.is_some();
        let n_accs = 1 + usize::from(has_shift);
        let acc_bytes = n_accs * self.total_block_len * std::mem::size_of::<R>();

        if self.gamma_plain {
            let m = self.m;
            let (f_mat, s_mat) = parallel_range_reduce(
                self.chunks.len(),
                acc_bytes,
                self.memory_limit,
                || {
                    (
                        (
                            DMatrix::<R>::zeros(m, m),
                            has_shift.then(|| DMatrix::<R>::zeros(m, m)),
                        ),
                        (
                            BasisChunkScratch::<R>::default(),
                            Vec::<usize>::new(),
                            Vec::<R>::with_capacity(STREAM_BLOCK_SIZE),
                            std::array::from_fn::<Vec<R>, 3, _>(|_| {
                                Vec::with_capacity(STREAM_BLOCK_SIZE)
                            }),
                        ),
                    )
                },
                |(f_acc, s_acc), (scratch, row_lookup, w_buf, u_buf), ci| {
                    let chunk = &self.chunks[ci];
                    if chunk.k_rows == 0 || chunk.irr_idx.is_empty() {
                        return;
                    }
                    let b_len = chunk.irr_idx.len();
                    let mut h_t = std::mem::replace(&mut scratch.h_t, DMatrix::zeros(0, 0));
                    let mut buf = std::mem::replace(&mut scratch.buf, DMatrix::zeros(0, 0));
                    {
                        let (phi, dphi) = self.load_chunk(ci, need_grad, scratch, row_lookup);
                        w_buf.resize(b_len, R::ZERO);
                        for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                            w_buf[col] = v_eff_irr[ip];
                        }
                        if let Some(u) = u_irr {
                            for ax in 0..3 {
                                u_buf[ax].resize(b_len, R::ZERO);
                                for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                                    u_buf[ax][col] = u[ax][ip];
                                }
                            }
                            let u_refs = [
                                u_buf[0].as_slice(),
                                u_buf[1].as_slice(),
                                u_buf[2].as_slice(),
                            ];
                            if chunk.dense_full && tau_w_irr.is_none() {
                                chunk_gga_fused_op_accum(phi, dphi, w_buf, u_refs, &mut h_t, f_acc);
                            } else {
                                chunk_gga_fused_op_into(
                                    phi, dphi, w_buf, u_refs, &mut h_t, &mut buf,
                                );
                                if chunk.dense_full {
                                    let f_s = f_acc.as_mut_slice();
                                    let b_s = buf.as_slice();
                                    for j in 0..m {
                                        for i in 0..m {
                                            f_s[j * m + i] += b_s[j * m + i] + b_s[i * m + j];
                                        }
                                    }
                                } else if tau_w_irr.is_some() {
                                    scatter_submatrix_into(f_acc, &buf, &chunk.glob_orbs, true);
                                } else {
                                    // Defer symmetrization (`F + F^T`) to a single O(m^2) pass
                                    // after worker merge, using contiguous-run AVX2 scatter.
                                    scatter_runs_into(f_acc, &buf, &chunk.runs, false);
                                }
                            }
                        } else if chunk.dense_full {
                            chunk_scalar_op_accum(phi, w_buf, &mut h_t, f_acc);
                        } else {
                            chunk_scalar_op_lower_into(phi, w_buf, &mut h_t, &mut buf, false);
                            scatter_runs_into(f_acc, &buf, &chunk.runs, true);
                        }
                        if let Some(tw) = tau_w_irr {
                            for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                                w_buf[col] = tw[ip];
                            }
                            if chunk.dense_full {
                                for ax in 0..3 {
                                    chunk_scalar_op_accum(&dphi[ax], w_buf, &mut h_t, f_acc);
                                }
                            } else {
                                for ax in 0..3 {
                                    chunk_scalar_op_lower_into(
                                        &dphi[ax],
                                        w_buf,
                                        &mut h_t,
                                        &mut buf,
                                        ax > 0,
                                    );
                                }
                                if u_irr.is_some() {
                                    mirror_lower_to_upper(&mut buf);
                                    scatter_runs_into(f_acc, &buf, &chunk.runs, false);
                                } else {
                                    scatter_runs_into(f_acc, &buf, &chunk.runs, true);
                                }
                            }
                        }
                        if let (Some(sh_w), Some(sh_acc)) = (shift_irr, s_acc.as_mut()) {
                            for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                                w_buf[col] = sh_w[ip];
                            }
                            if chunk.dense_full {
                                chunk_scalar_op_accum(phi, w_buf, &mut h_t, sh_acc);
                            } else {
                                chunk_scalar_op_lower_into(phi, w_buf, &mut h_t, &mut buf, false);
                                scatter_runs_into(sh_acc, &buf, &chunk.runs, true);
                            }
                        }
                    }
                    scratch.h_t = h_t;
                    scratch.buf = buf;
                },
                |(fa, sa), (fb, sb)| {
                    *fa += fb;
                    if let (Some(a), Some(b)) = (sa.as_mut(), sb) {
                        *a += b;
                    }
                },
            );
            let f_mat = if u_irr.is_some() && tau_w_irr.is_none() {
                let mut sym = DMatrix::<R>::zeros(m, m);
                for j in 0..m {
                    for i in 0..m {
                        sym[(i, j)] = f_mat[(i, j)] + f_mat[(j, i)];
                    }
                }
                sym
            } else if u_irr.is_none() {
                let mut sym = f_mat;
                mirror_lower_to_upper(&mut sym);
                sym
            } else {
                f_mat
            };
            let s_mat = s_mat.map(|mut sm| {
                mirror_lower_to_upper(&mut sm);
                sm
            });
            return (
                self.real_to_gamma_k(&f_mat),
                s_mat.map(|sm| self.real_to_gamma_k(&sm)),
            );
        }

        let (f_wedge, s_wedge) = parallel_range_reduce(
            self.chunks.len(),
            acc_bytes,
            self.memory_limit,
            || {
                (
                    (
                        vec![R::ZERO; self.total_block_len],
                        has_shift.then(|| vec![R::ZERO; self.total_block_len]),
                    ),
                    (
                        BasisChunkScratch::<R>::default(),
                        Vec::<usize>::new(),
                        Vec::<R>::with_capacity(STREAM_BLOCK_SIZE),
                        std::array::from_fn::<Vec<R>, 3, _>(|_| {
                            Vec::with_capacity(STREAM_BLOCK_SIZE)
                        }),
                    ),
                )
            },
            |(f_acc, s_acc), (scratch, row_lookup, w_buf, u_buf), ci| {
                let chunk = &self.chunks[ci];
                if chunk.k_rows == 0 || chunk.irr_idx.is_empty() {
                    return;
                }
                let b_len = chunk.irr_idx.len();
                let mut h_t = std::mem::replace(&mut scratch.h_t, DMatrix::zeros(0, 0));
                let mut buf = std::mem::replace(&mut scratch.buf, DMatrix::zeros(0, 0));
                {
                    let (phi, dphi) = self.load_chunk(ci, need_grad, scratch, row_lookup);
                    w_buf.resize(b_len, R::ZERO);
                    for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                        w_buf[col] = v_eff_irr[ip];
                    }
                    if let Some(u) = u_irr {
                        for ax in 0..3 {
                            u_buf[ax].resize(b_len, R::ZERO);
                            for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                                u_buf[ax][col] = u[ax][ip];
                            }
                        }
                        let u_refs = [
                            u_buf[0].as_slice(),
                            u_buf[1].as_slice(),
                            u_buf[2].as_slice(),
                        ];
                        chunk_gga_fused_op_into(phi, dphi, w_buf, u_refs, &mut h_t, &mut buf);
                    } else {
                        chunk_scalar_op_into(phi, w_buf, &mut h_t, &mut buf);
                    }
                    self.scatter_pair_local(chunk, &buf, f_acc);

                    if let Some(tw) = tau_w_irr {
                        let scale = if u_irr.is_some() { half } else { R::ONE };
                        for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                            w_buf[col] = tw[ip] * scale;
                        }
                        for ax in 0..3 {
                            chunk_scalar_op_into(&dphi[ax], w_buf, &mut h_t, &mut buf);
                            self.scatter_pair_local(chunk, &buf, f_acc);
                        }
                    }
                    if let (Some(sh_w), Some(sh_acc)) = (shift_irr, s_acc.as_mut()) {
                        for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                            w_buf[col] = sh_w[ip];
                        }
                        chunk_scalar_op_into(phi, w_buf, &mut h_t, &mut buf);
                        self.scatter_pair_local(chunk, &buf, sh_acc);
                    }
                }
                scratch.h_t = h_t;
                scratch.buf = buf;
            },
            |(fa, sa), (fb, sb)| {
                for (d, s) in fa.iter_mut().zip(fb) {
                    *d += s;
                }
                if let (Some(a), Some(b)) = (sa.as_mut(), sb) {
                    for (d, s) in a.iter_mut().zip(b) {
                        *d += s;
                    }
                }
            },
        );
        let f_completed = if u_irr.is_some() {
            self.add_transpose(&f_wedge)
        } else {
            f_wedge
        };
        let f_k = self.fourier_to_k(&self.symmetrize(&f_completed, R::ONE));
        let s_k = s_wedge.map(|sw| self.fourier_to_k(&self.symmetrize(&sw, R::ONE)));
        (f_k, s_k)
    }

    /// Integrates one spin channel's semilocal Fock matrices for all irreducible k-points.
    pub fn fock_matrices_from_wedge(
        &self,
        v_eff_irr: &[R],
        u_irr: Option<&[Vec<R>; 3]>,
        tau_w_irr: Option<&[R]>,
    ) -> Vec<Matrix<R>> {
        self.fock_matrices_and_shift_from_wedge(v_eff_irr, u_irr, tau_w_irr, None)
            .0
    }

    /// Projects a full-grid potential `v_grid` onto all irreducible k-points
    /// `<phi_k | v_grid | phi_k>`.
    pub fn potential_matrices(&self, v_grid: &[R], sym: Option<&Symmetric>) -> Vec<Matrix<R>> {
        let v_irr: Vec<R> = match sym {
            Some(s) => (0..self.n_irr)
                .map(|ip| v_grid[s.irr[ip] as usize] * self.share[ip])
                .collect(),
            None => (0..self.n_irr)
                .map(|ip| v_grid[ip] * self.share[ip])
                .collect(),
        };
        self.fock_matrices_from_wedge(&v_irr, None, None)
    }

    /// Computes a gradient-gradient operator `1/2 int w_kin_grid(r) grad phi* . grad phi` for all
    /// irreducible k-points (`w_kin_grid` already includes `grid.weight`, e.g. for scaled ZORA).
    pub fn kinetic_operator(&self, w_kin_grid: &[R]) -> Vec<Matrix<R>> {
        let acc_bytes = self.total_block_len * std::mem::size_of::<R>();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        if self.gamma_plain {
            let m = self.m;
            let k_mat = parallel_range_reduce(
                self.chunks.len(),
                acc_bytes,
                self.memory_limit,
                || {
                    (
                        DMatrix::<R>::zeros(m, m),
                        (
                            BasisChunkScratch::<R>::default(),
                            Vec::<usize>::new(),
                            Vec::<R>::with_capacity(STREAM_BLOCK_SIZE),
                        ),
                    )
                },
                |k_acc, (scratch, row_lookup, w_buf), ci| {
                    let chunk = &self.chunks[ci];
                    if chunk.k_rows == 0 || chunk.irr_idx.is_empty() {
                        return;
                    }
                    let b_len = chunk.irr_idx.len();
                    let mut h_t = std::mem::replace(&mut scratch.h_t, DMatrix::zeros(0, 0));
                    let mut buf = std::mem::replace(&mut scratch.buf, DMatrix::zeros(0, 0));
                    {
                        let (_, dphi) = self.load_chunk(ci, true, scratch, row_lookup);
                        w_buf.resize(b_len, R::ZERO);
                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            w_buf[col] = w_kin_grid[g] * self.mult_over_order[ip];
                        }
                        if chunk.dense_full {
                            for ax in 0..3 {
                                chunk_scalar_op_accum(&dphi[ax], w_buf, &mut h_t, k_acc);
                            }
                        } else {
                            for ax in 0..3 {
                                chunk_scalar_op_lower_into(
                                    &dphi[ax],
                                    w_buf,
                                    &mut h_t,
                                    &mut buf,
                                    ax > 0,
                                );
                            }
                            scatter_runs_into(k_acc, &buf, &chunk.runs, true);
                        }
                    }
                    scratch.h_t = h_t;
                    scratch.buf = buf;
                },
                |a, b| *a += b,
            );
            let mut k_mat = k_mat;
            mirror_lower_to_upper(&mut k_mat);
            let mut ks = self.real_to_gamma_k(&k_mat);
            for mat in &mut ks {
                *mat = hermitian(&mat.map(|z| z * half));
            }
            return ks;
        }
        let k_wedge = parallel_range_reduce(
            self.chunks.len(),
            acc_bytes,
            self.memory_limit,
            || {
                (
                    vec![R::ZERO; self.total_block_len],
                    (
                        BasisChunkScratch::<R>::default(),
                        Vec::<usize>::new(),
                        Vec::<R>::with_capacity(STREAM_BLOCK_SIZE),
                    ),
                )
            },
            |k_acc, (scratch, row_lookup, w_buf), ci| {
                let chunk = &self.chunks[ci];
                if chunk.k_rows == 0 || chunk.irr_idx.is_empty() {
                    return;
                }
                let b_len = chunk.irr_idx.len();
                let mut h_t = std::mem::replace(&mut scratch.h_t, DMatrix::zeros(0, 0));
                let mut buf = std::mem::replace(&mut scratch.buf, DMatrix::zeros(0, 0));
                {
                    let (_, dphi) = self.load_chunk(ci, true, scratch, row_lookup);
                    w_buf.resize(b_len, R::ZERO);
                    for (col, (&ip, &g)) in chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate() {
                        w_buf[col] = w_kin_grid[g] * self.mult_over_order[ip];
                    }
                    for ax in 0..3 {
                        chunk_scalar_op_into(&dphi[ax], w_buf, &mut h_t, &mut buf);
                        self.scatter_pair_local(chunk, &buf, k_acc);
                    }
                }
                scratch.h_t = h_t;
                scratch.buf = buf;
            },
            |a, b| {
                for (d, s) in a.iter_mut().zip(b) {
                    *d += s;
                }
            },
        );
        let mut ks = self.fourier_to_k(&self.symmetrize(&k_wedge, R::ONE));
        for mat in &mut ks {
            *mat = hermitian(&mat.map(|z| z * half));
        }
        ks
    }

    /// Builds the one-body matrices `(overlap, kinetic_raw, nuclear, zora_diff_raw)` for all
    /// irreducible k-points (`w_one`, `w_kin`, `w_nuc`, and optional `w_zora_diff` already include
    /// `grid.weight`). When `w_zora_diff` is `Some`, accumulates the core-localized ZORA scaling
    /// difference `int w_zora_diff |grad phi|^2` in the same basis sweep (skipping all outer chunks
    /// where `w_zora_diff == 0`).
    pub fn one_body_matrices(
        &self,
        w_one: &[R],
        w_kin: &[R],
        w_nuc: &[R],
        w_zora_diff: Option<&[R]>,
    ) -> (
        Vec<Matrix<R>>,
        Vec<Matrix<R>>,
        Vec<Matrix<R>>,
        Vec<Matrix<R>>,
    ) {
        let has_zora = w_zora_diff.is_some();
        let acc_bytes =
            (3 + usize::from(has_zora)) * self.total_block_len * std::mem::size_of::<R>();
        if self.gamma_plain {
            let m = self.m;
            let (mut o_mat, mut k_mat, mut n_mat, z_mat) = parallel_range_reduce(
                self.chunks.len(),
                acc_bytes,
                self.memory_limit,
                || {
                    (
                        (
                            DMatrix::<R>::zeros(m, m),
                            DMatrix::<R>::zeros(m, m),
                            DMatrix::<R>::zeros(m, m),
                            has_zora.then(|| DMatrix::<R>::zeros(m, m)),
                        ),
                        (
                            BasisChunkScratch::<R>::default(),
                            Vec::<usize>::new(),
                            Vec::<R>::with_capacity(REALSPACE_BLOCK_SIZE),
                        ),
                    )
                },
                |(o_acc, k_acc, n_acc, z_acc), (scratch, row_lookup, w_buf), ci| {
                    let chunk = &self.chunks[ci];
                    if chunk.k_rows == 0 || chunk.irr_idx.is_empty() {
                        return;
                    }
                    let b_len = chunk.irr_idx.len();
                    let mut h_t = std::mem::replace(&mut scratch.h_t, DMatrix::zeros(0, 0));
                    let mut buf = std::mem::replace(&mut scratch.buf, DMatrix::zeros(0, 0));
                    {
                        let (phi, dphi) = self.load_chunk(ci, true, scratch, row_lookup);
                        w_buf.resize(b_len, R::ZERO);
                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            w_buf[col] = w_one[g] * self.mult_over_order[ip];
                        }
                        if chunk.dense_full {
                            chunk_scalar_op_accum(phi, w_buf, &mut h_t, o_acc);
                        } else {
                            chunk_scalar_op_lower_into(phi, w_buf, &mut h_t, &mut buf, false);
                            scatter_runs_into(o_acc, &buf, &chunk.runs, true);
                        }

                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            w_buf[col] = w_nuc[g] * self.mult_over_order[ip];
                        }
                        if chunk.dense_full {
                            chunk_scalar_op_accum(phi, w_buf, &mut h_t, n_acc);
                        } else {
                            chunk_scalar_op_lower_into(phi, w_buf, &mut h_t, &mut buf, false);
                            scatter_runs_into(n_acc, &buf, &chunk.runs, true);
                        }

                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            w_buf[col] = w_kin[g] * self.mult_over_order[ip];
                        }
                        if chunk.dense_full {
                            for ax in 0..3 {
                                chunk_scalar_op_accum(&dphi[ax], w_buf, &mut h_t, k_acc);
                            }
                        } else {
                            for ax in 0..3 {
                                chunk_scalar_op_lower_into(
                                    &dphi[ax],
                                    w_buf,
                                    &mut h_t,
                                    &mut buf,
                                    ax > 0,
                                );
                            }
                            scatter_runs_into(k_acc, &buf, &chunk.runs, true);
                        }

                        if let (Some(wz), Some(za)) = (w_zora_diff, z_acc.as_mut()) {
                            let mut any_nz = false;
                            for (col, (&ip, &g)) in
                                chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                            {
                                let v = wz[g] * self.mult_over_order[ip];
                                w_buf[col] = v;
                                if v != R::ZERO {
                                    any_nz = true;
                                }
                            }
                            if any_nz {
                                if chunk.dense_full {
                                    for ax in 0..3 {
                                        chunk_scalar_op_accum(&dphi[ax], w_buf, &mut h_t, za);
                                    }
                                } else {
                                    for ax in 0..3 {
                                        chunk_scalar_op_lower_into(
                                            &dphi[ax],
                                            w_buf,
                                            &mut h_t,
                                            &mut buf,
                                            ax > 0,
                                        );
                                    }
                                    scatter_runs_into(za, &buf, &chunk.runs, true);
                                }
                            }
                        }
                    }
                    scratch.h_t = h_t;
                    scratch.buf = buf;
                },
                |(oa, ka, na, za), (ob, kb, nb, zb)| {
                    *oa += ob;
                    *ka += kb;
                    *na += nb;
                    if let (Some(a), Some(b)) = (za.as_mut(), zb) {
                        *a += b;
                    }
                },
            );
            mirror_lower_to_upper(&mut o_mat);
            mirror_lower_to_upper(&mut k_mat);
            mirror_lower_to_upper(&mut n_mat);
            let z_mats = match z_mat {
                Some(mut zm) => {
                    mirror_lower_to_upper(&mut zm);
                    self.real_to_gamma_k(&zm)
                }
                None => vec![],
            };
            return (
                self.real_to_gamma_k(&o_mat),
                self.real_to_gamma_k(&k_mat),
                self.real_to_gamma_k(&n_mat),
                z_mats,
            );
        }

        let (ovl_w, kin_w, nuc_w, zora_w) = parallel_range_reduce(
            self.chunks.len(),
            acc_bytes,
            self.memory_limit,
            || {
                (
                    (
                        vec![R::ZERO; self.total_block_len],
                        vec![R::ZERO; self.total_block_len],
                        vec![R::ZERO; self.total_block_len],
                        has_zora.then(|| vec![R::ZERO; self.total_block_len]),
                    ),
                    (
                        BasisChunkScratch::<R>::default(),
                        Vec::<usize>::new(),
                        Vec::<R>::with_capacity(REALSPACE_BLOCK_SIZE),
                    ),
                )
            },
            |(o_acc, k_acc, n_acc, z_acc), (scratch, row_lookup, w_buf), ci| {
                let chunk = &self.chunks[ci];
                if chunk.k_rows == 0 || chunk.irr_idx.is_empty() {
                    return;
                }
                let b_len = chunk.irr_idx.len();
                let mut h_t = std::mem::replace(&mut scratch.h_t, DMatrix::zeros(0, 0));
                let mut buf = std::mem::replace(&mut scratch.buf, DMatrix::zeros(0, 0));
                {
                    let (phi, dphi) = self.load_chunk(ci, true, scratch, row_lookup);
                    w_buf.resize(b_len, R::ZERO);
                    for (col, (&ip, &g)) in chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate() {
                        w_buf[col] = w_one[g] * self.mult_over_order[ip];
                    }
                    chunk_scalar_op_into(phi, w_buf, &mut h_t, &mut buf);
                    self.scatter_pair_local(chunk, &buf, o_acc);

                    for (col, (&ip, &g)) in chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate() {
                        w_buf[col] = w_nuc[g] * self.mult_over_order[ip];
                    }
                    chunk_scalar_op_into(phi, w_buf, &mut h_t, &mut buf);
                    self.scatter_pair_local(chunk, &buf, n_acc);

                    for (col, (&ip, &g)) in chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate() {
                        w_buf[col] = w_kin[g] * self.mult_over_order[ip];
                    }
                    for ax in 0..3 {
                        chunk_scalar_op_lower_into(&dphi[ax], w_buf, &mut h_t, &mut buf, ax > 0);
                    }
                    mirror_lower_to_upper(&mut buf);
                    self.scatter_pair_local(chunk, &buf, k_acc);

                    if let (Some(wz), Some(za)) = (w_zora_diff, z_acc.as_mut()) {
                        let mut any_nz = false;
                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            let v = wz[g] * self.mult_over_order[ip];
                            w_buf[col] = v;
                            if v != R::ZERO {
                                any_nz = true;
                            }
                        }
                        if any_nz {
                            for ax in 0..3 {
                                chunk_scalar_op_lower_into(
                                    &dphi[ax],
                                    w_buf,
                                    &mut h_t,
                                    &mut buf,
                                    ax > 0,
                                );
                            }
                            mirror_lower_to_upper(&mut buf);
                            self.scatter_pair_local(chunk, &buf, za);
                        }
                    }
                }
                scratch.h_t = h_t;
                scratch.buf = buf;
            },
            |(oa, ka, na, za), (ob, kb, nb, zb)| {
                for (d, s) in oa.iter_mut().zip(ob) {
                    *d += s;
                }
                for (d, s) in ka.iter_mut().zip(kb) {
                    *d += s;
                }
                for (d, s) in na.iter_mut().zip(nb) {
                    *d += s;
                }
                if let (Some(a), Some(b)) = (za.as_mut(), zb) {
                    for (d, s) in a.iter_mut().zip(b) {
                        *d += s;
                    }
                }
            },
        );
        let ovl = self.fourier_to_k(&self.symmetrize(&ovl_w, R::ONE));
        let kin = self.fourier_to_k(&self.symmetrize(&kin_w, R::ONE));
        let nuc = self.fourier_to_k(&self.symmetrize(&nuc_w, R::ONE));
        let zora = match zora_w {
            Some(zw) => self.fourier_to_k(&self.symmetrize(&zw, R::ONE)),
            None => vec![],
        };
        (ovl, kin, nuc, zora)
    }
}
