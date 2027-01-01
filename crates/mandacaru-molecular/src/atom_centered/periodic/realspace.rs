//! Real-space periodic density and Fock assembly on the space-group irreducible wedge.
//!
//! Instead of streaming `nk` complex Bloch matrices across the entire unit-cell grid on every SCF
//! iteration, this module transforms the IBZ density matrices `P(k)` into a real, space-group
//! symmetrized real-space density matrix `D_sym(a, b, R)` over the finite closed set of
//! overlapping `(atom_a, atom_b, lattice_offset R)` pairs, evaluates `rho`, `grad rho`, `tau`,
//! and the real-space Fock blocks `F_wedge(a, b, R)` exclusively on the space-group irreducible
//! grid points `sym.irr` (cached in compact spatially grouped BLAS-ready blocks), completes
//! `F = sum_{g in G} U_g[F_wedge]`, and Fourier-transforms `F(k) = sum_R exp(i k . R) F(R)` for
//! every irreducible k-point in `O(1)` grid work with respect to `nk`.
use super::{
    bloch::BlochTable,
    grid::{PeriodicGrid, Symmetric},
    lattice::KPoint,
    solid::{hermitian, Matrix},
    symmetry::{wigner, Operation},
};
use crate::real::MolecularReal;
use mandacaru_basis::RadialMemo;
use mandacaru_math::{
    gemm::{quadrature_product, real_product_into},
    Context, SpillBuffer,
};
use nalgebra::{DMatrix, DMatrixView};
use num_complex::Complex;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Maximum RAM budget (bytes) for keeping real-space basis values and gradients resident in RAM;
/// larger tables up to [`WEDGE_DISK_CAP`] automatically spill to an RAII temporary scratch file.
const WEDGE_RAM_CAP: usize = 128 << 20;

/// Maximum temporary scratch disk budget (bytes) for spilling real-space basis chunks.
const WEDGE_DISK_CAP: usize = 4usize << 30;

/// Target number of spatially tight irreducible grid points per BLAS chunk.
const BLOCK_SIZE: usize = 64;

struct Image {
    atom: usize,
    offset: usize,
    t_n: [i32; 3],
}

struct WedgeChunkMeta {
    irr_idx: Vec<usize>,
    grid_pts: Vec<usize>,
    images: Vec<Image>,
    /// Precomputed block index into `pairs` for `(im1.atom, im2.atom, im2.t_n - im1.t_n)`.
    pair_block: Vec<u32>,
    k_rows: usize,
    /// Element offset of this chunk's `[phi, dx, dy, dz]` inside `ChunkStore::Archived`.
    spill_offset: usize,
}

struct ResidentChunk<R: MolecularReal> {
    phi: DMatrix<R>,
    dphi: [DMatrix<R>; 3],
}

enum ChunkStore<R: MolecularReal> {
    Resident(Vec<ResidentChunk<R>>),
    Archived(SpillBuffer<R>),
}

struct ChunkScratch<R: MolecularReal> {
    phi: DMatrix<R>,
    dphi: [DMatrix<R>; 3],
}

impl<R: MolecularReal> Default for ChunkScratch<R> {
    fn default() -> Self {
        Self {
            phi: DMatrix::zeros(0, 0),
            dphi: std::array::from_fn(|_| DMatrix::zeros(0, 0)),
        }
    }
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
    /// Per-atom real orthogonal Wigner rotation mapping local orbitals of atom `a` to local
    /// orbitals of `partner[a]`, stored in block-diagonal shell form when contiguous.
    rot: Vec<AtomRot<R>>,
    /// Target block index in `pairs` for every `idx in 0..pairs.len()`.
    block_target: Vec<u32>,
}

/// Cached real-space basis and symmetry machinery on the space-group irreducible wedge `sym.irr`.
pub(in crate::atom_centered::periodic) struct RealSpaceWedge<R: MolecularReal> {
    m: usize,
    n_irr: usize,
    order: usize,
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

impl<R: MolecularReal> RealSpaceWedge<R> {
    /// True when this cache covers all grid points with trivial P1 symmetry (`order == 1`).
    pub fn is_plain(&self) -> bool {
        self.order == 1
    }

    fn load_chunk<'a>(
        &'a self,
        idx: usize,
        need_grad: bool,
        scratch: &'a mut ChunkScratch<R>,
    ) -> (&'a DMatrix<R>, &'a [DMatrix<R>; 3]) {
        match &self.store {
            ChunkStore::Resident(list) => (&list[idx].phi, &list[idx].dphi),
            ChunkStore::Archived(buf) => {
                let meta = &self.chunks[idx];
                let k_rows = meta.k_rows;
                let b_len = meta.irr_idx.len();
                let plane = k_rows * b_len;
                if scratch.phi.nrows() != k_rows || scratch.phi.ncols() != b_len {
                    scratch.phi = DMatrix::zeros(k_rows, b_len);
                }
                let _ = buf.read_range_into(meta.spill_offset, scratch.phi.as_mut_slice());
                if need_grad {
                    for ax in 0..3 {
                        if scratch.dphi[ax].nrows() != k_rows || scratch.dphi[ax].ncols() != b_len {
                            scratch.dphi[ax] = DMatrix::zeros(k_rows, b_len);
                        }
                        let _ = buf.read_range_into(
                            meta.spill_offset + (ax + 1) * plane,
                            scratch.dphi[ax].as_mut_slice(),
                        );
                    }
                }
                (&scratch.phi, &scratch.dphi)
            }
        }
    }

    /// Builds the real-space wedge cache for a crystal with unitary space group `sym` and shell
    /// layout `lift_shells`, automatically spilling to an RAII temporary scratch file when larger
    /// than [`WEDGE_RAM_CAP`] (up to [`WEDGE_DISK_CAP`]).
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

    /// Builds a plain P1 (`order == 1`) spillable real-space basis cache over all grid points,
    /// avoiding repeated basis evaluation across SCF iterations on large low-symmetry supercells.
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

        // Per-atom orbital lists and global -> local lookup.
        let mut atom_orbs: Vec<Vec<usize>> = vec![vec![]; n_atoms];
        let mut local_pos = vec![0usize; m];
        for (o, orb) in bloch.orbitals.iter().enumerate() {
            let pos = atom_orbs[orb.atom].len();
            local_pos[o] = pos;
            atom_orbs[orb.atom].push(o);
        }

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

        // Group irreducible points by `(owner_atom, octant)` and sort monotonically by radial
        // node within each octant, never merging across `(owner_atom, octant)` boundaries.
        let mut by_octant: Vec<Vec<(usize, usize)>> = vec![vec![]; n_atoms * 8];
        for ip in 0..n_irr {
            let g = grid_of(ip);
            let owner = grid.owner[g] as usize;
            let p = grid.points[g];
            let c = grid.rules[owner].center;
            let oct = usize::from(p[0] >= c[0])
                | (usize::from(p[1] >= c[1]) << 1)
                | (usize::from(p[2] >= c[2]) << 2);
            by_octant[owner * 8 + oct].push((grid.node[g] as usize, ip));
        }
        let mut raw_slices: Vec<Vec<usize>> = Vec::with_capacity(n_irr.div_ceil(BLOCK_SIZE) + 16);
        for mut bucket in by_octant {
            if bucket.is_empty() {
                continue;
            }
            bucket.sort_unstable();
            for chunk in bucket.chunks(BLOCK_SIZE) {
                raw_slices.push(chunk.iter().map(|&(_, ip)| ip).collect());
            }
        }

        // Discover active `(atom, t_idx)` images per chunk and estimate total cache memory first.
        struct ChunkPlan {
            irr_idx: Vec<usize>,
            grid_pts: Vec<usize>,
            active: Vec<(usize, usize)>,
            k_rows: usize,
            spill_offset: usize,
        }
        let mut plans: Vec<ChunkPlan> = Vec::with_capacity(raw_slices.len());
        let mut total_floats = 0usize;
        for slice in raw_slices {
            let grid_pts: Vec<usize> = slice.iter().map(|&ip| grid_of(ip)).collect();
            let mut active: Vec<(usize, usize)> = Vec::new();
            let mut k_rows = 0usize;
            for (at, shells) in bloch.atom_shells.iter().enumerate() {
                if atom_orbs[at].is_empty() {
                    continue;
                }
                let center = shells.center;
                let max_r2 = shells.max_radius * shells.max_radius;
                for (ti, t) in bloch.atom_translations[at].iter().enumerate() {
                    let hit = grid_pts.iter().any(|&g| {
                        let p = grid.points[g];
                        let dx = p[0] - t.vector[0] - center[0];
                        let dy = p[1] - t.vector[1] - center[1];
                        let dz = p[2] - t.vector[2] - center[2];
                        dx * dx + dy * dy + dz * dz <= max_r2
                    });
                    if hit {
                        active.push((at, ti));
                        k_rows += atom_orbs[at].len();
                    }
                }
            }
            let spill_offset = total_floats;
            total_floats = total_floats.saturating_add(4 * k_rows * slice.len());
            plans.push(ChunkPlan {
                irr_idx: slice,
                grid_pts,
                active,
                k_rows,
                spill_offset,
            });
        }
        let bytes = total_floats.saturating_mul(std::mem::size_of::<R>());
        if bytes > WEDGE_DISK_CAP {
            return None;
        }
        let ram_cap = WEDGE_RAM_CAP.min(ctx.memory_limit() / 4);
        let spill = bytes > ram_cap;

        // Collect all overlapping `(a, b, R)` pairs from chunks and close in ONE pass over `G`.
        let mut pair_map: HashMap<(usize, usize, [i32; 3]), usize> = HashMap::new();
        let mut pairs: Vec<PairKey> = Vec::new();
        let mut seed_pairs: Vec<(usize, usize, [i32; 3])> = Vec::new();
        for plan in &plans {
            for &(a1, t1) in &plan.active {
                let n1 = bloch.atom_translations[a1][t1].n;
                for &(a2, t2) in &plan.active {
                    let n2 = bloch.atom_translations[a2][t2].n;
                    let diff = [n2[0] - n1[0], n2[1] - n1[1], n2[2] - n1[2]];
                    let key = (a1, a2, diff);
                    if let std::collections::hash_map::Entry::Vacant(e) = pair_map.entry(key) {
                        let id = pairs.len();
                        e.insert(id);
                        pairs.push(PairKey {
                            a: a1,
                            b: a2,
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

        // Compute flat block offsets, transpose map, and deduplicated lattice-vector table.
        let mut block_offset = Vec::with_capacity(pairs.len());
        let mut total_block_len = 0usize;
        let mut pair_transpose = Vec::with_capacity(pairs.len());
        let mut r_map: HashMap<[i32; 3], usize> = HashMap::new();
        let mut r_list: Vec<[i32; 3]> = Vec::new();
        let mut pair_r_idx = Vec::with_capacity(pairs.len());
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

        // Build per-operation real-space symmetry tables over `pairs`.
        let mut sym_ops = Vec::new();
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
                let mut block_target = Vec::with_capacity(pairs.len());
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
                    block_target.push(target as u32);
                }
                sym_ops.push(RealSymOp { rot, block_target });
            }
        }

        // Precompute k-point Fourier phases `exp(+i 2 pi k . R)`.
        let k_phases: Vec<Vec<Complex<R>>> = kpoints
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

        // Build per-chunk metadata once.
        let eval_chunk = |plan: &ChunkPlan| -> (WedgeChunkMeta, ResidentChunk<R>) {
            let b_len = plan.grid_pts.len();
            let k_rows = plan.k_rows;
            let mut images = Vec::with_capacity(plan.active.len());
            let mut offset = 0usize;
            for &(at, ti) in &plan.active {
                let count = atom_orbs[at].len();
                images.push(Image {
                    atom: at,
                    offset,
                    t_n: bloch.atom_translations[at][ti].n,
                });
                offset += count;
            }
            let n_img = images.len();
            let mut pair_block = vec![0u32; n_img * n_img];
            for i1 in 0..n_img {
                let a1 = images[i1].atom;
                let n1 = images[i1].t_n;
                for i2 in 0..n_img {
                    let a2 = images[i2].atom;
                    let n2 = images[i2].t_n;
                    let diff = [n2[0] - n1[0], n2[1] - n1[1], n2[2] - n1[2]];
                    pair_block[i1 * n_img + i2] = pair_map[&(a1, a2, diff)] as u32;
                }
            }
            let mut phi = DMatrix::<R>::zeros(k_rows, b_len);
            let mut dphi = [
                DMatrix::<R>::zeros(k_rows, b_len),
                DMatrix::<R>::zeros(k_rows, b_len),
                DMatrix::<R>::zeros(k_rows, b_len),
            ];
            let mut memo = RadialMemo::<R>::default();
            let phi_s = phi.as_mut_slice();
            let [dx, dy, dz] = &mut dphi;
            let (dx_s, dy_s, dz_s) = (dx.as_mut_slice(), dy.as_mut_slice(), dz.as_mut_slice());
            for (col, &g) in plan.grid_pts.iter().enumerate() {
                let p = grid.points[g];
                let col_base = col * k_rows;
                for (im_idx, &(at, ti)) in plan.active.iter().enumerate() {
                    let shells = &bloch.atom_shells[at];
                    let t = &bloch.atom_translations[at][ti];
                    let q = [p[0] - t.vector[0], p[1] - t.vector[1], p[2] - t.vector[2]];
                    let center = shells.center;
                    let d2 = (q[0] - center[0]).powi(2)
                        + (q[1] - center[1]).powi(2)
                        + (q[2] - center[2]).powi(2);
                    if d2 > shells.max_radius * shells.max_radius {
                        continue;
                    }
                    let row_off = col_base + images[im_idx].offset;
                    shells.evaluate_into(&bloch.orbitals, q, d2, true, &mut memo, |o, val| {
                        let idx = row_off + local_pos[o];
                        phi_s[idx] = val[0];
                        dx_s[idx] = val[1];
                        dy_s[idx] = val[2];
                        dz_s[idx] = val[3];
                    });
                }
            }
            (
                WedgeChunkMeta {
                    irr_idx: plan.irr_idx.clone(),
                    grid_pts: plan.grid_pts.clone(),
                    images,
                    pair_block,
                    k_rows,
                    spill_offset: plan.spill_offset,
                },
                ResidentChunk { phi, dphi },
            )
        };

        let (chunks, store, reported_bytes) = if !spill {
            let built: Vec<(WedgeChunkMeta, ResidentChunk<R>)> =
                plans.par_iter().map(eval_chunk).collect();
            let mut metas = Vec::with_capacity(built.len());
            let mut res = Vec::with_capacity(built.len());
            for (meta, data) in built {
                metas.push(meta);
                res.push(data);
            }
            (metas, ChunkStore::Resident(res), bytes)
        } else {
            // Stream chunks in bounded batches directly into a preallocated RAII scratch file so
            // peak RAM stays tiny even for multi-gigabyte supercell tables.
            let mut writer =
                SpillBuffer::<R>::create_empty_with_ram_cap(ctx, total_floats, ram_cap).ok()?;
            let mut metas = Vec::with_capacity(plans.len());
            const STREAM_BATCH: usize = 64;
            for batch in plans.chunks(STREAM_BATCH) {
                let built: Vec<(WedgeChunkMeta, ResidentChunk<R>)> =
                    batch.par_iter().map(eval_chunk).collect();
                for (meta, data) in built {
                    let plane = meta.k_rows * meta.irr_idx.len();
                    if plane > 0 {
                        writer
                            .write_range(meta.spill_offset, data.phi.as_slice())
                            .ok()?;
                        for ax in 0..3 {
                            writer
                                .write_range(
                                    meta.spill_offset + (ax + 1) * plane,
                                    data.dphi[ax].as_slice(),
                                )
                                .ok()?;
                        }
                    }
                    metas.push(meta);
                }
            }
            let buf = writer.finish().ok()?;
            (metas, ChunkStore::Archived(buf), 0)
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

    /// Applies `scale * sum_{g in G} U_g[m_in]` to a flat real-space block table `m_in` (length
    /// `total_block_len`), using block-diagonal shell Wigner rotations and zero inner-loop heap
    /// allocations.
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
        let n_threads = rayon::current_num_threads().max(1);
        let group_size = self.sym_ops.len().div_ceil(n_threads).max(1);
        let partials: Vec<Vec<R>> = self
            .sym_ops
            .par_chunks(group_size)
            .map(|ops| {
                let mut acc = vec![R::ZERO; self.total_block_len];
                let mut tmp_buf = vec![R::ZERO; max_ma * max_ma];
                let mut tmp_mat = DMatrix::<R>::zeros(max_ma, max_ma);
                let mut rot_mat = DMatrix::<R>::zeros(max_ma, max_ma);
                for op in ops {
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
                                        let t_col =
                                            &tmp[blk.src_start * ma..(blk.src_start + 1) * ma];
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
                                d_a.mul_to(&src_v, &mut tmp_mat);
                                tmp_mat.mul_to(&d_bt, &mut rot_mat);
                                for (d, &s) in dst.iter_mut().zip(rot_mat.as_slice()) {
                                    *d += s;
                                }
                            }
                        }
                    }
                }
                acc
            })
            .collect();
        let mut out = vec![R::ZERO; self.total_block_len];
        for part in partials {
            for (d, s) in out.iter_mut().zip(part) {
                *d += s;
            }
        }
        if scale != R::ONE {
            for v in &mut out {
                *v *= scale;
            }
        }
        out
    }

    /// Builds the space-group-symmetrized flat real-space density blocks `D_sym(a, b, R)` of one
    /// spin channel from its IBZ Bloch orbitals `coefficients[0..nk]` and `occupations[0..nk]`.
    pub fn density_from_k(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        kpoints: &[KPoint],
    ) -> Vec<R> {
        let m = self.m;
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

    /// Evaluates `(rho, grad_rho, tau)` on the irreducible wedge `sym.irr` from flat real-space
    /// density blocks `d_sym` in `O(1)` work with respect to `nk`.
    pub fn eval_density_wedge(
        &self,
        d_sym: &[R],
        gradient: bool,
        meta: bool,
    ) -> (Vec<R>, [Vec<R>; 3], Vec<R>) {
        let need_grad = gradient || meta;
        let parts: Vec<(&[usize], Vec<R>, [Vec<R>; 3], Vec<R>)> = (0..self.chunks.len())
            .into_par_iter()
            .map_init(
                || {
                    (
                        DMatrix::<R>::zeros(0, 0),
                        DMatrix::<R>::zeros(0, 0),
                        ChunkScratch::<R>::default(),
                    )
                },
                |(d_local, c_mat, scratch), ci| {
                    let chunk = &self.chunks[ci];
                    let (phi, dphi) = self.load_chunk(ci, need_grad, scratch);
                    let b_len = chunk.irr_idx.len();
                    let k_rows = chunk.k_rows;
                    let n_img = chunk.images.len();
                    if d_local.nrows() != k_rows || d_local.ncols() != k_rows {
                        *d_local = DMatrix::<R>::zeros(k_rows, k_rows);
                    }
                    let d_slice = d_local.as_mut_slice();
                    for i2 in 0..n_img {
                        let im2 = &chunk.images[i2];
                        let mb = self.atom_orbs[im2.atom].len();
                        for i1 in 0..n_img {
                            let im1 = &chunk.images[i1];
                            let ma = self.atom_orbs[im1.atom].len();
                            let blk = chunk.pair_block[i1 * n_img + i2] as usize;
                            let src =
                                &d_sym[self.block_offset[blk]..self.block_offset[blk] + ma * mb];
                            for l2 in 0..mb {
                                let dst_start = (im2.offset + l2) * k_rows + im1.offset;
                                let src_start = l2 * ma;
                                d_slice[dst_start..dst_start + ma]
                                    .copy_from_slice(&src[src_start..src_start + ma]);
                            }
                        }
                    }
                    if c_mat.nrows() != k_rows || c_mat.ncols() != b_len {
                        *c_mat = DMatrix::<R>::zeros(k_rows, b_len);
                    }
                    real_product_into(d_local, phi, c_mat);
                    let mut rho = vec![R::ZERO; b_len];
                    for loc in 0..b_len {
                        rho[loc] = phi.column(loc).dot(&c_mat.column(loc));
                    }
                    let mut grho: [Vec<R>; 3] = if gradient {
                        std::array::from_fn(|_| vec![R::ZERO; b_len])
                    } else {
                        std::array::from_fn(|_| vec![])
                    };
                    if gradient {
                        let two = R::constant(2.);
                        for ax in 0..3 {
                            for loc in 0..b_len {
                                grho[ax][loc] = two * dphi[ax].column(loc).dot(&c_mat.column(loc));
                            }
                        }
                    }
                    let mut tau = if meta { vec![R::ZERO; b_len] } else { vec![] };
                    if meta {
                        let half = R::constant(0.5);
                        for ax in 0..3 {
                            real_product_into(d_local, &dphi[ax], c_mat);
                            for loc in 0..b_len {
                                tau[loc] += half * dphi[ax].column(loc).dot(&c_mat.column(loc));
                            }
                        }
                    }
                    (chunk.irr_idx.as_slice(), rho, grho, tau)
                },
            )
            .collect();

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

    /// Pure contiguous column-major slice scatter of `local` (`k_rows x k_rows`) into flat `out`.
    fn scatter_local(&self, chunk: &WedgeChunkMeta, local: &DMatrix<R>, out: &mut [R]) {
        let n_img = chunk.images.len();
        let k_rows = local.nrows();
        let src = local.as_slice();
        for i2 in 0..n_img {
            let im2 = &chunk.images[i2];
            let mb = self.atom_orbs[im2.atom].len();
            for i1 in 0..n_img {
                let im1 = &chunk.images[i1];
                let ma = self.atom_orbs[im1.atom].len();
                let blk = chunk.pair_block[i1 * n_img + i2] as usize;
                let dst = &mut out[self.block_offset[blk]..self.block_offset[blk] + ma * mb];
                for l2 in 0..mb {
                    let src_start = (im2.offset + l2) * k_rows + im1.offset;
                    let dst_start = l2 * ma;
                    let d_col = &mut dst[dst_start..dst_start + ma];
                    let s_col = &src[src_start..src_start + ma];
                    for l1 in 0..ma {
                        d_col[l1] += s_col[l1];
                    }
                }
            }
        }
    }

    /// Adds `m[(b, a, -R)]^T` to `m[(a, b, R)]` on the compact flat block table, completing
    /// `M + M^T` without any strided transpose reads inside the chunk scatter loop.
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

    fn fourier_to_k(&self, real_blocks: &[R]) -> Vec<Matrix<R>> {
        let m = self.m;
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

    /// Integrates one spin channel's semilocal Fock matrices for all irreducible k-points from
    /// wedge-indexed weighted potentials `v_eff_irr` (`(v_h + v_xc) * share`), `u_irr`
    /// (`vector * share`), and `tau_w_irr` (`0.5 * tau_slope * share`).
    ///
    /// Uses the algebraic fusion `Phi diag(v) Phi^T + Phi G^T + G Phi^T = M + M^T` with
    /// `M = Phi (0.5 Phi diag(v) + G)^T` so LDA + Hartree + GGA take a single `K x K` DGEMM
    /// into one reused per-thread workspace buffer, with contiguous column-major scatter and
    /// `M + M^T` completed on the compact block table.
    pub fn fock_matrices_from_wedge(
        &self,
        v_eff_irr: &[R],
        u_irr: Option<&[Vec<R>; 3]>,
        tau_w_irr: Option<&[R]>,
    ) -> Vec<Matrix<R>> {
        let half = R::constant(0.5);
        let need_grad = u_irr.is_some() || tau_w_irr.is_some();
        let n_threads = rayon::current_num_threads().max(1);
        let slice_len = self.chunks.len().div_ceil(n_threads).max(1);
        let n_groups = self.chunks.len().div_ceil(slice_len);
        let partials: Vec<Vec<R>> = (0..n_groups)
            .into_par_iter()
            .map(|gi| {
                let start = gi * slice_len;
                let end = (start + slice_len).min(self.chunks.len());
                let mut acc = vec![R::ZERO; self.total_block_len];
                let mut buf = DMatrix::<R>::zeros(0, 0);
                let mut h_t = DMatrix::<R>::zeros(0, 0);
                let mut scratch = ChunkScratch::<R>::default();
                for ci in start..end {
                    let chunk = &self.chunks[ci];
                    let (phi, dphi) = self.load_chunk(ci, need_grad, &mut scratch);
                    let k_rows = phi.nrows();
                    let b_len = phi.ncols();
                    if buf.nrows() != k_rows || buf.ncols() != k_rows {
                        buf = DMatrix::<R>::zeros(k_rows, k_rows);
                    }
                    if h_t.nrows() != b_len || h_t.ncols() != k_rows {
                        h_t = DMatrix::<R>::zeros(b_len, k_rows);
                    }
                    let phi_s = phi.as_slice();
                    if let Some(u) = u_irr {
                        let dx_s = dphi[0].as_slice();
                        let dy_s = dphi[1].as_slice();
                        let dz_s = dphi[2].as_slice();
                        let ht_s = h_t.as_mut_slice();
                        for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                            let vh = half * v_eff_irr[ip];
                            let u0 = u[0][ip];
                            let u1 = u[1][ip];
                            let u2 = u[2][ip];
                            let src_col = col * k_rows;
                            for row in 0..k_rows {
                                let idx = src_col + row;
                                ht_s[row * b_len + col] = vh * phi_s[idx]
                                    + u0 * dx_s[idx]
                                    + u1 * dy_s[idx]
                                    + u2 * dz_s[idx];
                            }
                        }
                        if R::COMPENSATED_SERIES {
                            buf = quadrature_product(phi, &h_t);
                        } else {
                            real_product_into(phi, &h_t, &mut buf);
                        }
                        self.scatter_local(chunk, &buf, &mut acc);
                    } else {
                        let ht_s = h_t.as_mut_slice();
                        for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                            let vc = v_eff_irr[ip];
                            let src_col = col * k_rows;
                            for row in 0..k_rows {
                                ht_s[row * b_len + col] = vc * phi_s[src_col + row];
                            }
                        }
                        if R::COMPENSATED_SERIES {
                            buf = quadrature_product(phi, &h_t);
                        } else {
                            real_product_into(phi, &h_t, &mut buf);
                        }
                        self.scatter_local(chunk, &buf, &mut acc);
                    }
                    if let Some(tw) = tau_w_irr {
                        let scale = if u_irr.is_some() { half } else { R::ONE };
                        for ax in 0..3 {
                            let d_s = dphi[ax].as_slice();
                            let ht_s = h_t.as_mut_slice();
                            for (col, &ip) in chunk.irr_idx.iter().enumerate() {
                                let ws = tw[ip] * scale;
                                let src_col = col * k_rows;
                                for row in 0..k_rows {
                                    ht_s[row * b_len + col] = ws * d_s[src_col + row];
                                }
                            }
                            if R::COMPENSATED_SERIES {
                                buf = quadrature_product(&dphi[ax], &h_t);
                            } else {
                                real_product_into(&dphi[ax], &h_t, &mut buf);
                            }
                            self.scatter_local(chunk, &buf, &mut acc);
                        }
                    }
                }
                acc
            })
            .collect();
        let mut f_wedge = vec![R::ZERO; self.total_block_len];
        for part in partials {
            for (d, s) in f_wedge.iter_mut().zip(part) {
                *d += s;
            }
        }
        let f_completed = if u_irr.is_some() {
            self.add_transpose(&f_wedge)
        } else {
            f_wedge
        };
        let f_sym = self.symmetrize(&f_completed, R::ONE);
        self.fourier_to_k(&f_sym)
    }

    /// Projects a full-grid potential `v_grid` onto all irreducible k-points
    /// `<phi_k | v_grid | phi_k>` (using the space-group wedge when `sym` is `Some`, or all
    /// points when `self.is_plain()`).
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

    /// Builds the one-body matrices `(overlap, kinetic_raw, nuclear)` for all irreducible k-points
    /// on the wedge (`w_one`, `w_kin`, `w_nuc` already include `grid.weight`).
    pub fn one_body_matrices(
        &self,
        w_one: &[R],
        w_kin: &[R],
        w_nuc: &[R],
    ) -> (Vec<Matrix<R>>, Vec<Matrix<R>>, Vec<Matrix<R>>) {
        let n_threads = rayon::current_num_threads().max(1);
        let slice_len = self.chunks.len().div_ceil(n_threads).max(1);
        let n_groups = self.chunks.len().div_ceil(slice_len);
        let partials: Vec<(Vec<R>, Vec<R>, Vec<R>)> = (0..n_groups)
            .into_par_iter()
            .map(|gi| {
                let start = gi * slice_len;
                let end = (start + slice_len).min(self.chunks.len());
                let mut o_acc = vec![R::ZERO; self.total_block_len];
                let mut k_acc = vec![R::ZERO; self.total_block_len];
                let mut n_acc = vec![R::ZERO; self.total_block_len];
                let mut buf = DMatrix::<R>::zeros(0, 0);
                let mut h_t = DMatrix::<R>::zeros(0, 0);
                let mut scratch = ChunkScratch::<R>::default();
                for ci in start..end {
                    let chunk = &self.chunks[ci];
                    let (phi, dphi) = self.load_chunk(ci, true, &mut scratch);
                    let k_rows = phi.nrows();
                    let b_len = phi.ncols();
                    if buf.nrows() != k_rows || buf.ncols() != k_rows {
                        buf = DMatrix::<R>::zeros(k_rows, k_rows);
                    }
                    if h_t.nrows() != b_len || h_t.ncols() != k_rows {
                        h_t = DMatrix::<R>::zeros(b_len, k_rows);
                    }
                    let phi_s = phi.as_slice();
                    {
                        let ht_s = h_t.as_mut_slice();
                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            let w = w_one[g] * self.mult_over_order[ip];
                            let src_col = col * k_rows;
                            for row in 0..k_rows {
                                ht_s[row * b_len + col] = w * phi_s[src_col + row];
                            }
                        }
                        if R::COMPENSATED_SERIES {
                            buf = quadrature_product(phi, &h_t);
                        } else {
                            real_product_into(phi, &h_t, &mut buf);
                        }
                        self.scatter_local(chunk, &buf, &mut o_acc);
                    }
                    {
                        let ht_s = h_t.as_mut_slice();
                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            let w = w_nuc[g] * self.mult_over_order[ip];
                            let src_col = col * k_rows;
                            for row in 0..k_rows {
                                ht_s[row * b_len + col] = w * phi_s[src_col + row];
                            }
                        }
                        if R::COMPENSATED_SERIES {
                            buf = quadrature_product(phi, &h_t);
                        } else {
                            real_product_into(phi, &h_t, &mut buf);
                        }
                        self.scatter_local(chunk, &buf, &mut n_acc);
                    }
                    for ax in 0..3 {
                        let d_s = dphi[ax].as_slice();
                        let ht_s = h_t.as_mut_slice();
                        for (col, (&ip, &g)) in
                            chunk.irr_idx.iter().zip(&chunk.grid_pts).enumerate()
                        {
                            let w = w_kin[g] * self.mult_over_order[ip];
                            let src_col = col * k_rows;
                            for row in 0..k_rows {
                                ht_s[row * b_len + col] = w * d_s[src_col + row];
                            }
                        }
                        if R::COMPENSATED_SERIES {
                            buf = quadrature_product(&dphi[ax], &h_t);
                        } else {
                            real_product_into(&dphi[ax], &h_t, &mut buf);
                        }
                        self.scatter_local(chunk, &buf, &mut k_acc);
                    }
                }
                (o_acc, k_acc, n_acc)
            })
            .collect();
        let mut ovl_w = vec![R::ZERO; self.total_block_len];
        let mut kin_w = vec![R::ZERO; self.total_block_len];
        let mut nuc_w = vec![R::ZERO; self.total_block_len];
        for (o, k, n) in partials {
            for (d, s) in ovl_w.iter_mut().zip(o) {
                *d += s;
            }
            for (d, s) in kin_w.iter_mut().zip(k) {
                *d += s;
            }
            for (d, s) in nuc_w.iter_mut().zip(n) {
                *d += s;
            }
        }
        let ovl = self.fourier_to_k(&self.symmetrize(&ovl_w, R::ONE));
        let kin = self.fourier_to_k(&self.symmetrize(&kin_w, R::ONE));
        let nuc = self.fourier_to_k(&self.symmetrize(&nuc_w, R::ONE));
        (ovl, kin, nuc)
    }
}
