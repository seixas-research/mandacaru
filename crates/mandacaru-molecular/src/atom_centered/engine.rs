//! The atom-centered engine of an all-electron numerical-orbital basis: the basis on the molecular
//! grid, the one-body matrices by quadrature (the nuclear attraction against the exact `-Z/r`),
//! the Hartree and exchange-correlation matrices of a density matrix, and the two-electron pair
//! matrix. Matrices are in the basis of the atomic orbitals unless a method says otherwise.
use super::{
    grid::{Grid, Level},
    hartree,
    quadrature::{
        chunk_bounding_sphere, chunk_density_into, chunk_gga_fused_op_into, chunk_scalar_op_into,
        gather_submatrix_into, min_dist2_to_point, parallel_range_reduce, scatter_submatrix_into,
        BasisChunkScratch,
    },
    screened::Screened,
};
use mandacaru_basis::{
    shell::{group_by_atom, AtomShells},
    zora_kernel, zora_source, AtomPotential, Basis, Orbital, RadialMemo,
};
use mandacaru_math::{
    gemm::{quadrature_product_in, real_product},
    projection::{long_sum, Series},
    Buffer, Context, Real, Reservation, Result,
};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Maximum dense `phi + dphi[0..3]` cache bytes pre-materialized on [`Engine`]. Above this
/// threshold (e.g. benzene, coronene), basis values are streamed in cache-resident chunks with
/// atom-shell radius screening instead of holding four dense `m x n` matrices in RAM.
pub(crate) const FULL_CACHE_BUDGET: usize = 16 << 20;

/// Point chunk size for cache-resident streaming evaluations on [`Engine`]. Paired with
/// octant-sorted spherical shells and fixed-worker partitioning, 256 points balance tight
/// active-orbital bounding spheres against BLAS `dgemm` throughput and low allocator churn.
pub(crate) const STREAM_CHUNK: usize = 256;

/// Cached full-grid basis values and gradients (materialized eagerly only for small molecules
/// within [`FULL_CACHE_BUDGET`], or lazily on demand for secondary routes).
pub struct DenseBasis<R: GridReal> {
    pub phi: DMatrix<R>,
    pub dphi: [DMatrix<R>; 3],
    _memory: Option<Reservation>,
}

/// Screened orbital values (and optional gradients) on one small grid chunk.
pub(crate) struct ActiveChunk<R: GridReal> {
    pub active: Vec<usize>,
    pub phi: DMatrix<R>,
    pub dphi: Option<[DMatrix<R>; 3]>,
}

/// Smooth PAW core fields superposed on the atom-centered grid (`rho`, `grho`, `tau`).
pub struct PawCoreFields<R> {
    pub rho: Vec<R>,
    pub grho: [Vec<R>; 3],
    pub tau: Vec<R>,
    pub relativistic_exchange: bool,
}

pub struct Engine<R: GridReal> {
    pub grid: Grid<R>,
    /// Number of atomic orbitals (`m`).
    m_orbitals: usize,
    /// Basis orbitals (`Arc`-backed radial tables) for on-the-fly chunk evaluation.
    orbitals: Vec<Orbital>,
    /// Atom-grouped radial shells with support radii for active-atom chunk screening.
    atom_shells: Vec<AtomShells>,
    /// Global orbital indices owned by each atom in `atom_shells`.
    atom_orbitals: Vec<Vec<usize>>,
    /// Full-grid dense cache (`m x points`), populated eagerly only when `<= FULL_CACHE_BUDGET`.
    dense: OnceLock<DenseBasis<R>>,
    pub lmax: usize,
    pub numbers: Vec<u8>,
    /// The nuclear charge of each atom: the atomic number, zero for a ghost atom.
    pub charges: Vec<f64>,
    /// The atoms' free-atom potentials of the atomic ZORA kinetic operator (empty: nonrelativistic).
    pub zora: Vec<Option<std::sync::Arc<AtomPotential>>>,
    /// Unconditional free-atom effective potentials per non-ghost atom (for SAP initial guesses).
    pub atomic_potential: Vec<Option<std::sync::Arc<AtomPotential>>>,
    /// Whether molecular SCF should seed its initial orbitals from SAP (`T + V_SAP`) instead of `H_core`.
    pub(crate) sap_guess: std::sync::atomic::AtomicBool,
    /// Cached AO-basis SAP Fock matrix `T + V_SAP` populated during fused one-body assembly.
    sap_fock_cache: OnceLock<Option<DMatrix<R>>>,
    /// The ZORA kernel `1 / (1 - V / 2c^2)` at the points (empty: nonrelativistic).
    pub kernel: Vec<R>,
    /// Optional smooth PAW core fields (`n~_c`, `grad n~_c`, `tau~_c`) for `PAW-NAO`.
    pub(crate) paw_core: Option<std::sync::Arc<PawCoreFields<R>>>,
    /// The error-function kernels asked for so far, by the bits of their range-separation parameter.
    kernels: std::sync::Mutex<Vec<(u64, std::sync::Arc<Screened<R>>)>>,
    /// The short-range two-electron factors built from them (held by the caller's scalar type).
    pub factors: std::sync::Mutex<Vec<(u64, std::sync::Arc<dyn std::any::Any + Send + Sync>)>>,
    /// The `(atom, l, m)` of each orbital: what the point-group representation on the basis reads.
    pub(super) layout: Vec<(usize, usize, i32)>,
    /// The point group of the molecule on this grid, built once on request
    /// ([`Self::enable_group`]); `None` inside when the grid keeps no operation but the identity.
    pub(super) group: std::sync::OnceLock<Option<super::groups::Wedge<R>>>,
    /// Whether the density, the Hartree and the exchange-correlation matrices are swept over the
    /// wedge of the group (off by default: every number of an ungrouped run is unchanged).
    pub(super) group_on: std::sync::atomic::AtomicBool,
    /// Whether a sweep has run on the wedge since the group was last turned on or off: what the
    /// run log states of an SCF (a density that is not invariant is swept whole).
    pub(super) group_swept: std::sync::atomic::AtomicBool,
    /// The calculation's context: its device takes the matrix products over the grid points.
    context: Context,
}

/// The superposed free-atom potential at `p`.
pub(crate) fn zora_potential(
    potentials: &[Option<std::sync::Arc<AtomPotential>>],
    centers: &[[f64; 3]],
    p: [f64; 3],
) -> f64 {
    potentials
        .iter()
        .zip(centers)
        .filter_map(|(v, c)| v.as_ref().map(|v| zora_source(v, p, *c).0))
        .sum()
}

pub(crate) fn column_scaled<R: Real>(phi: &DMatrix<R>, factor: &[R]) -> DMatrix<R> {
    let mut out = phi.clone();
    for (mut column, f) in out.column_iter_mut().zip(factor) {
        column *= *f;
    }
    out
}

impl<R: GridReal> Engine<R> {
    /// The engine of `basis` on the grid of `levels` (one per atom).
    pub fn new(
        ctx: &Context,
        basis: &Basis,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
    ) -> Result<Self> {
        Self::new_oriented(ctx, basis, numbers, centers, levels, false)
    }

    /// [`Self::new`] with the angular rules turned into the frame of the molecule's point group
    /// when `oriented` holds (`frame::symmetric_frame`): a molecule off the Cartesian axes then
    /// keeps its whole group on the grid, and every quantity stays in the lab axes. A molecule
    /// whose group is already aligned, or that has none, gets the grid of [`Self::new`].
    pub fn new_oriented(
        ctx: &Context,
        basis: &Basis,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
        oriented: bool,
    ) -> Result<Self> {
        let frame = if oriented {
            crate::point_group::PointGroup::of(centers, numbers, super::groups::GROUP_TOLERANCE, 0)
                .ok()
                .and_then(|group| super::frame::symmetric_frame(&group.operations))
        } else {
            None
        };
        let grid = Grid::<R>::new_in_frame(ctx, numbers, centers, levels, frame.as_ref())?;
        let lmax = super::grid::multipole_cutoff(levels);
        let (m, n) = (basis.orbitals.len(), grid.len());
        let orbitals = basis.orbitals.clone();
        let atom_shells = group_by_atom(&orbitals, centers.len(), centers);
        let mut atom_orbitals = vec![Vec::new(); centers.len()];
        for (o, orb) in orbitals.iter().enumerate() {
            if orb.atom < atom_orbitals.len() {
                atom_orbitals[orb.atom].push(o);
            }
        }
        let dense = OnceLock::new();
        let dense_bytes = 4usize
            .saturating_mul(m)
            .saturating_mul(n)
            .saturating_mul(std::mem::size_of::<R>());
        if dense_bytes <= FULL_CACHE_BUDGET {
            let _stage = ctx.stage("atom-centered basis values");
            let built = Self::build_dense(ctx, &grid, &orbitals, &atom_shells, m, true)?;
            let _ = dense.set(built);
        }
        let zora = basis.zora.clone();
        let kernel = if zora.is_empty() {
            vec![]
        } else {
            grid.points
                .par_iter()
                .map(|p| R::constant(zora_kernel(zora_potential(&zora, &grid.centers, *p))))
                .collect()
        };
        Ok(Self {
            grid,
            m_orbitals: m,
            orbitals,
            atom_shells,
            atom_orbitals,
            dense,
            lmax,
            numbers: numbers.to_vec(),
            charges: numbers.iter().map(|&z| f64::from(z)).collect(),
            zora,
            atomic_potential: basis.atomic_potential.clone(),
            sap_guess: std::sync::atomic::AtomicBool::new(false),
            sap_fock_cache: OnceLock::new(),
            kernel,
            paw_core: None,
            kernels: Default::default(),
            factors: Default::default(),
            layout: basis.orbitals.iter().map(|o| (o.atom, o.l, o.m)).collect(),
            group: std::sync::OnceLock::new(),
            group_on: std::sync::atomic::AtomicBool::new(false),
            group_swept: std::sync::atomic::AtomicBool::new(false),
            context: ctx.clone(),
        })
    }

    fn build_dense(
        ctx: &Context,
        grid: &Grid<R>,
        orbitals: &[Orbital],
        atom_shells: &[AtomShells],
        m: usize,
        strict_budget: bool,
    ) -> Result<DenseBasis<R>> {
        let n = grid.len();
        let bytes = 4usize
            .saturating_mul(m)
            .saturating_mul(n)
            .saturating_mul(std::mem::size_of::<R>());
        let reservation = if strict_budget {
            Some(ctx.reserve(bytes)?)
        } else {
            ctx.reserve(bytes).ok()
        };
        let mut phi = DMatrix::<R>::zeros(m, n);
        let mut dphi = [
            DMatrix::<R>::zeros(m, n),
            DMatrix::<R>::zeros(m, n),
            DMatrix::<R>::zeros(m, n),
        ];
        if m > 0 && n > 0 {
            let [dx, dy, dz] = &mut dphi;
            phi.as_mut_slice()
                .par_chunks_mut(m)
                .zip(dx.as_mut_slice().par_chunks_mut(m))
                .zip(dy.as_mut_slice().par_chunks_mut(m))
                .zip(dz.as_mut_slice().par_chunks_mut(m))
                .enumerate()
                .for_each(|(g, (((value, gx), gy), gz))| {
                    let point = grid.points[g];
                    let mut memo = RadialMemo::<R>::default();
                    for shells in atom_shells {
                        let d2: f64 = (0..3).map(|i| (point[i] - shells.center[i]).powi(2)).sum();
                        if d2 > shells.max_radius * shells.max_radius {
                            continue;
                        }
                        shells.evaluate_into(orbitals, point, d2, true, &mut memo, |k, v| {
                            value[k] = v[0];
                            gx[k] = v[1];
                            gy[k] = v[2];
                            gz[k] = v[3];
                        });
                    }
                });
        }
        Ok(DenseBasis {
            phi,
            dphi,
            _memory: reservation,
        })
    }

    /// Full-grid dense `(phi, dphi)` tables, materialized lazily only for legacy routes that
    /// still request full-grid matrices directly (hot molecular DFT/forces paths stream instead).
    pub fn dense_basis(&self) -> &DenseBasis<R> {
        self.dense.get_or_init(|| {
            Self::build_dense(
                &self.context,
                &self.grid,
                &self.orbitals,
                &self.atom_shells,
                self.m_orbitals,
                false,
            )
            .expect("lazy dense basis build")
        })
    }

    /// Full-grid orbital values (`m x points`), lazily materialized if above [`FULL_CACHE_BUDGET`].
    pub fn phi(&self) -> &DMatrix<R> {
        &self.dense_basis().phi
    }

    /// Full-grid orbital gradients (`[m x points; 3]`), lazily materialized if above [`FULL_CACHE_BUDGET`].
    pub fn dphi(&self) -> &[DMatrix<R>; 3] {
        &self.dense_basis().dphi
    }

    /// Evaluate all orbitals at a single grid point `g` (zero dense-cache allocation).
    pub(crate) fn eval_point_column(&self, g: usize) -> DVector<R> {
        if let Some(dense) = self.dense.get() {
            return dense.phi.column(g).into_owned();
        }
        let mut col = DVector::<R>::zeros(self.m_orbitals);
        let point = self.grid.points[g];
        let mut memo = RadialMemo::<R>::default();
        for shells in &self.atom_shells {
            let d2: f64 = (0..3).map(|i| (point[i] - shells.center[i]).powi(2)).sum();
            if d2 > shells.max_radius * shells.max_radius {
                continue;
            }
            shells.evaluate_into(&self.orbitals, point, d2, false, &mut memo, |k, v| {
                col[k] = v[0];
            });
        }
        col
    }

    /// Evaluate active orbitals (and optionally gradients) on a small point chunk `indices`.
    /// Uses bounding-sphere screening against each atom's shell cutoff radius to skip exact zeros.
    pub(crate) fn eval_active_chunk(&self, indices: &[usize], need_grad: bool) -> ActiveChunk<R> {
        let count = indices.len();
        let m = self.m_orbitals;
        if count == 0 || m == 0 {
            return ActiveChunk {
                active: vec![],
                phi: DMatrix::zeros(0, count),
                dphi: need_grad.then(|| std::array::from_fn(|_| DMatrix::zeros(0, count))),
            };
        }
        if let Some(dense) = self.dense.get() {
            let mut phi = DMatrix::<R>::zeros(m, count);
            for (c, &g) in indices.iter().enumerate() {
                phi.column_mut(c).copy_from(&dense.phi.column(g));
            }
            let dphi = need_grad.then(|| {
                std::array::from_fn(|a| {
                    let mut out = DMatrix::<R>::zeros(m, count);
                    for (c, &g) in indices.iter().enumerate() {
                        out.column_mut(c).copy_from(&dense.dphi[a].column(g));
                    }
                    out
                })
            });
            return ActiveChunk {
                active: (0..m).collect(),
                phi,
                dphi,
            };
        }
        let (center, chunk_r) = chunk_bounding_sphere(&self.grid.points, indices);

        let mut active_atoms: Vec<(usize, Vec<usize>)> = Vec::with_capacity(self.atom_shells.len());
        let mut active = Vec::new();
        let mut sh_buf = Vec::new();
        for (ia, shells) in self.atom_shells.iter().enumerate() {
            if self.atom_orbitals[ia].is_empty() {
                continue;
            }
            if shells.max_radius.is_finite() {
                let d2: f64 = (0..3).map(|k| (center[k] - shells.center[k]).powi(2)).sum();
                let limit = chunk_r + shells.max_radius;
                if d2 > limit * limit {
                    continue;
                }
            }
            let min_d2 = min_dist2_to_point(&self.grid.points, indices, shells.center);
            shells.collect_active_shells(min_d2, &mut sh_buf, &mut active);
            if !sh_buf.is_empty() {
                active_atoms.push((ia, sh_buf.clone()));
            }
        }
        let ma = active.len();
        if ma == 0 {
            return ActiveChunk {
                active,
                phi: DMatrix::zeros(0, count),
                dphi: need_grad.then(|| std::array::from_fn(|_| DMatrix::zeros(0, count))),
            };
        }
        let mut local_of = vec![0usize; m];
        for (loc, &glob) in active.iter().enumerate() {
            local_of[glob] = loc;
        }
        let mut phi = DMatrix::<R>::zeros(ma, count);
        let mut dphi = need_grad.then(|| std::array::from_fn(|_| DMatrix::<R>::zeros(ma, count)));
        let mut memo = RadialMemo::<R>::default();
        for (c, &g) in indices.iter().enumerate() {
            let point = self.grid.points[g];
            let col_off = c * ma;
            for (ia, active_sh) in &active_atoms {
                let shells = &self.atom_shells[*ia];
                let d2: f64 = (0..3).map(|k| (point[k] - shells.center[k]).powi(2)).sum();
                if d2 > shells.max_radius * shells.max_radius {
                    continue;
                }
                if let Some(dphi_arr) = dphi.as_mut() {
                    let [dx, dy, dz] = dphi_arr;
                    shells.evaluate_shells_into(
                        &self.orbitals,
                        active_sh,
                        point,
                        d2,
                        true,
                        &mut memo,
                        |k, v| {
                            let idx = col_off + local_of[k];
                            phi.as_mut_slice()[idx] = v[0];
                            dx.as_mut_slice()[idx] = v[1];
                            dy.as_mut_slice()[idx] = v[2];
                            dz.as_mut_slice()[idx] = v[3];
                        },
                    );
                } else {
                    shells.evaluate_shells_into(
                        &self.orbitals,
                        active_sh,
                        point,
                        d2,
                        false,
                        &mut memo,
                        |k, v| {
                            phi.as_mut_slice()[col_off + local_of[k]] = v[0];
                        },
                    );
                }
            }
        }
        ActiveChunk { active, phi, dphi }
    }

    /// Evaluate all `m` orbitals (and optionally gradients) on a small point chunk `indices`.
    pub(crate) fn eval_dense_chunk(
        &self,
        indices: &[usize],
        need_grad: bool,
    ) -> (DMatrix<R>, Option<[DMatrix<R>; 3]>) {
        let count = indices.len();
        let m = self.m_orbitals;
        let chunk = self.eval_active_chunk(indices, need_grad);
        let ma = chunk.active.len();
        if ma == m {
            return (chunk.phi, chunk.dphi);
        }
        let mut phi = DMatrix::<R>::zeros(m, count);
        for c in 0..count {
            let src = &chunk.phi.as_slice()[c * ma..(c + 1) * ma];
            let dst = &mut phi.as_mut_slice()[c * m..(c + 1) * m];
            for (loc, &glob) in chunk.active.iter().enumerate() {
                dst[glob] = src[loc];
            }
        }
        let dphi = chunk.dphi.map(|arr| {
            std::array::from_fn(|a| {
                let mut out = DMatrix::<R>::zeros(m, count);
                for c in 0..count {
                    let src = &arr[a].as_slice()[c * ma..(c + 1) * ma];
                    let dst = &mut out.as_mut_slice()[c * m..(c + 1) * m];
                    for (loc, &glob) in chunk.active.iter().enumerate() {
                        dst[glob] = src[loc];
                    }
                }
                out
            })
        });
        (phi, dphi)
    }

    /// Stream density, density gradient, kinetic density, and paramagnetic current on either the
    /// full grid (`indices = None`) or a point subset (`indices = Some(rep)`), never allocating
    /// full `m x n` basis matrices.
    #[allow(clippy::type_complexity)]
    pub(crate) fn eval_density_fields(
        &self,
        indices: Option<&[usize]>,
        spins: &[DMatrix<R>],
        need_grad: bool,
        need_tau: bool,
        imaginary: &[DMatrix<R>],
    ) -> (Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>, Vec<[Vec<R>; 3]>) {
        let np = indices.map_or(self.grid.len(), <[usize]>::len);
        let ns = spins.len();
        let ni = imaginary.len();
        let need_dphi = need_grad || need_tau || ni > 0;
        let n_chunks = np.div_ceil(STREAM_CHUNK);

        let chunk_outputs: Vec<_> = (0..n_chunks)
            .into_par_iter()
            .map_init(BasisChunkScratch::<R>::default, |scratch, ci| {
                let first = ci * STREAM_CHUNK;
                let end = (first + STREAM_CHUNK).min(np);
                let count = end - first;
                let pts: Vec<usize> = match indices {
                    Some(rep) => rep[first..end].to_vec(),
                    None => (first..end).collect(),
                };
                let chunk = self.eval_active_chunk(&pts, need_dphi);
                let ma = chunk.active.len();
                let mut rho_c = vec![vec![R::ZERO; count]; ns];
                let mut grho_c: Vec<[Vec<R>; 3]> = if need_grad {
                    (0..ns)
                        .map(|_| std::array::from_fn(|_| vec![R::ZERO; count]))
                        .collect()
                } else {
                    vec![]
                };
                let mut tau_c = if need_tau {
                    vec![vec![R::ZERO; count]; ns]
                } else {
                    vec![]
                };
                let mut cur_c: Vec<[Vec<R>; 3]> = if ni > 0 {
                    (0..ni)
                        .map(|_| std::array::from_fn(|_| vec![R::ZERO; count]))
                        .collect()
                } else {
                    vec![]
                };
                if ma == 0 {
                    return (first, count, rho_c, grho_c, tau_c, cur_c);
                }
                for (s, d) in spins.iter().enumerate() {
                    gather_submatrix_into(d, &chunk.active, &mut scratch.d_local);
                    let mut dummy_grho: [Vec<R>; 3] = std::array::from_fn(|_| Vec::new());
                    let grho_target = if need_grad {
                        &mut grho_c[s]
                    } else {
                        &mut dummy_grho
                    };
                    let mut dummy_tau = Vec::new();
                    let tau_target = if need_tau {
                        &mut tau_c[s]
                    } else {
                        &mut dummy_tau
                    };
                    chunk_density_into(
                        &chunk.phi,
                        chunk.dphi.as_ref(),
                        &scratch.d_local,
                        &mut scratch.c_mat,
                        need_grad,
                        need_tau,
                        &mut rho_c[s],
                        grho_target,
                        tau_target,
                    );
                }
                if ni > 0 {
                    let dphi = chunk.dphi.as_ref().expect("dphi required for current");
                    for (s, im) in imaginary.iter().enumerate() {
                        gather_submatrix_into(im, &chunk.active, &mut scratch.d_local);
                        let u_sub = real_product(&scratch.d_local, &chunk.phi);
                        for a in 0..3 {
                            for j in 0..count {
                                cur_c[s][a][j] = u_sub.column(j).dot(&dphi[a].column(j));
                            }
                        }
                    }
                }
                (first, count, rho_c, grho_c, tau_c, cur_c)
            })
            .collect();

        let mut rho = vec![vec![R::ZERO; np]; ns];
        let mut grho: Vec<[Vec<R>; 3]> = if need_grad {
            (0..ns)
                .map(|_| std::array::from_fn(|_| vec![R::ZERO; np]))
                .collect()
        } else {
            vec![]
        };
        let mut tau = if need_tau {
            vec![vec![R::ZERO; np]; ns]
        } else {
            vec![]
        };
        let mut cur: Vec<[Vec<R>; 3]> = if ni > 0 {
            (0..ni)
                .map(|_| std::array::from_fn(|_| vec![R::ZERO; np]))
                .collect()
        } else {
            vec![]
        };
        for (first, count, rc, gc, tc, jc) in chunk_outputs {
            let end = first + count;
            for s in 0..ns {
                rho[s][first..end].copy_from_slice(&rc[s]);
                if need_grad {
                    for a in 0..3 {
                        grho[s][a][first..end].copy_from_slice(&gc[s][a]);
                    }
                }
                if need_tau {
                    tau[s][first..end].copy_from_slice(&tc[s]);
                }
            }
            for s in 0..ni {
                for a in 0..3 {
                    cur[s][a][first..end].copy_from_slice(&jc[s][a]);
                }
            }
        }
        (rho, grho, tau, cur)
    }

    /// Stream potential-matrix projections (`scalar * phi phi^T`, `vector . (phi dphi^T + dphi phi^T)`,
    /// `0.5 * kinetic * dphi . dphi^T`, and antisymmetric `current`) in cache-resident chunks,
    /// accumulating into thread-local `m x m` matrices with zero full `m x n` temporaries.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(crate) fn accumulate_weighted_matrices(
        &self,
        indices: Option<&[usize]>,
        weights: &[R],
        scalar: &[Option<&[R]>],
        vector: &[Option<[&[R]; 3]>],
        kinetic: &[Option<&[R]>],
        current: &[Option<[&[R]; 3]>],
    ) -> (Vec<DMatrix<R>>, Vec<DMatrix<R>>) {
        let m = self.m_orbitals;
        let np = weights.len();
        let n_mat = scalar.len().max(vector.len()).max(kinetic.len());
        let n_cur = current.len();
        let need_grad = vector.iter().any(Option::is_some)
            || kinetic.iter().any(Option::is_some)
            || current.iter().any(Option::is_some);
        if m == 0 || np == 0 {
            return (
                (0..n_mat).map(|_| DMatrix::zeros(m, m)).collect(),
                (0..n_cur).map(|_| DMatrix::zeros(m, m)).collect(),
            );
        }
        let n_chunks = np.div_ceil(STREAM_CHUNK);
        let half = R::constant(0.5);

        let scatter_add_anti = |dst: &mut DMatrix<R>, sub: &DMatrix<R>, active: &[usize]| {
            let ma = active.len();
            for j in 0..ma {
                let gj = active[j];
                for i in 0..ma {
                    let gi = active[i];
                    let v = sub[(i, j)];
                    dst[(gi, gj)] += v;
                    dst[(gj, gi)] -= v;
                }
            }
        };

        let acc_bytes = (n_mat + n_cur)
            .saturating_mul(m)
            .saturating_mul(m)
            .saturating_mul(std::mem::size_of::<R>());

        struct MolOpWork<T: Real> {
            scratch: BasisChunkScratch<T>,
            w_buf: Vec<T>,
            u_buf: [Vec<T>; 3],
            scaled: DMatrix<T>,
        }

        parallel_range_reduce(
            n_chunks,
            acc_bytes,
            self.context.memory_limit(),
            || {
                (
                    (
                        (0..n_mat)
                            .map(|_| DMatrix::<R>::zeros(m, m))
                            .collect::<Vec<_>>(),
                        (0..n_cur)
                            .map(|_| DMatrix::<R>::zeros(m, m))
                            .collect::<Vec<_>>(),
                    ),
                    MolOpWork {
                        scratch: BasisChunkScratch::<R>::default(),
                        w_buf: Vec::with_capacity(STREAM_CHUNK),
                        u_buf: std::array::from_fn(|_| Vec::with_capacity(STREAM_CHUNK)),
                        scaled: DMatrix::zeros(0, 0),
                    },
                )
            },
            |(acc_real, acc_cur), work, ci| {
                let first = ci * STREAM_CHUNK;
                let end = (first + STREAM_CHUNK).min(np);
                let count = end - first;
                let pts: Vec<usize> = match indices {
                    Some(rep) => rep[first..end].to_vec(),
                    None => (first..end).collect(),
                };
                let chunk = self.eval_active_chunk(&pts, need_grad);
                let ma = chunk.active.len();
                if ma == 0 {
                    return;
                }
                work.w_buf.resize(count, R::ZERO);
                for s in 0..n_mat {
                    let sc_opt = scalar.get(s).and_then(|x| *x);
                    let vec_opt = vector.get(s).and_then(|x| *x);
                    match (sc_opt, vec_opt) {
                        (sc, Some(vec_s)) => {
                            let dphi = chunk.dphi.as_ref().expect("dphi required");
                            if let Some(sc_s) = sc {
                                for j in 0..count {
                                    work.w_buf[j] = weights[first + j] * sc_s[first + j];
                                }
                            } else {
                                work.w_buf.fill(R::ZERO);
                            }
                            for a in 0..3 {
                                work.u_buf[a].resize(count, R::ZERO);
                                for j in 0..count {
                                    work.u_buf[a][j] = weights[first + j] * vec_s[a][first + j];
                                }
                            }
                            let u_refs = [
                                work.u_buf[0].as_slice(),
                                work.u_buf[1].as_slice(),
                                work.u_buf[2].as_slice(),
                            ];
                            chunk_gga_fused_op_into(
                                &chunk.phi,
                                dphi,
                                &work.w_buf,
                                u_refs,
                                &mut work.scratch.h_t,
                                &mut work.scratch.buf,
                            );
                            scatter_submatrix_into(
                                &mut acc_real[s],
                                &work.scratch.buf,
                                &chunk.active,
                                true,
                            );
                        }
                        (Some(sc_s), None) => {
                            for j in 0..count {
                                work.w_buf[j] = weights[first + j] * sc_s[first + j];
                            }
                            chunk_scalar_op_into(
                                &chunk.phi,
                                &work.w_buf,
                                &mut work.scratch.h_t,
                                &mut work.scratch.buf,
                            );
                            scatter_submatrix_into(
                                &mut acc_real[s],
                                &work.scratch.buf,
                                &chunk.active,
                                false,
                            );
                        }
                        (None, None) => {}
                    }
                    if let Some(kin_s) = kinetic.get(s).and_then(|x| *x) {
                        let dphi = chunk.dphi.as_ref().expect("dphi required");
                        for j in 0..count {
                            work.w_buf[j] = half * weights[first + j] * kin_s[first + j];
                        }
                        for a in 0..3 {
                            chunk_scalar_op_into(
                                &dphi[a],
                                &work.w_buf,
                                &mut work.scratch.h_t,
                                &mut work.scratch.buf,
                            );
                            scatter_submatrix_into(
                                &mut acc_real[s],
                                &work.scratch.buf,
                                &chunk.active,
                                false,
                            );
                        }
                    }
                }
                if n_cur > 0 {
                    let dphi = chunk.dphi.as_ref().expect("dphi required");
                    let dphi_t: [DMatrix<R>; 3] = std::array::from_fn(|a| dphi[a].transpose());
                    for s in 0..n_cur {
                        if let Some(cur_s) = current[s] {
                            if work.scaled.nrows() != ma || work.scaled.ncols() != count {
                                work.scaled = DMatrix::zeros(ma, count);
                            }
                            for a in 0..3 {
                                for j in 0..count {
                                    let wj = weights[first + j] * cur_s[a][first + j];
                                    let col_off = j * ma;
                                    let s_col = &chunk.phi.as_slice()[col_off..col_off + ma];
                                    let d_col =
                                        &mut work.scaled.as_mut_slice()[col_off..col_off + ma];
                                    for r in 0..ma {
                                        d_col[r] = s_col[r] * wj;
                                    }
                                }
                                let part = real_product(&work.scaled, &dphi_t[a]);
                                scatter_add_anti(&mut acc_cur[s], &part, &chunk.active);
                            }
                        }
                    }
                }
            },
            |(a_real, a_cur), (b_real, b_cur)| {
                for (a, b) in a_real.iter_mut().zip(b_real) {
                    *a += b;
                }
                for (a, b) in a_cur.iter_mut().zip(b_cur) {
                    *a += b;
                }
            },
        )
    }
    /// The engine with other nuclear charges (a ghost atom has none).
    pub fn with_charges(mut self, charges: Vec<f64>) -> Self {
        debug_assert_eq!(charges.len(), self.numbers.len());
        self.charges = charges;
        self
    }

    /// Attach smooth PAW core density/gradient/kinetic fields for `PAW-NAO`.
    pub(crate) fn with_paw_core(mut self, core: std::sync::Arc<PawCoreFields<R>>) -> Self {
        self.paw_core = Some(core);
        self
    }

    pub(crate) fn group_enabled(&self) -> bool {
        self.group_on.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn set_group_enabled(&self, on: bool) {
        self.group_on
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Enable or disable the Superposition of Atomic Potentials (`T + V_SAP`) initial SCF guess.
    pub fn set_sap_guess(&self, on: bool) {
        self.sap_guess
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn sap_guess_enabled(&self) -> bool {
        self.sap_guess.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// AO-basis Superposition of Atomic Potentials Fock matrix `T + V_SAP` (`None` if no
    /// free-atom potentials are stored on this engine). Reuses the cached matrix built during
    /// [`Self::one_body_matrices`] when available.
    pub fn sap_fock(&self) -> Option<DMatrix<R>> {
        if self.atomic_potential.is_empty() {
            return None;
        }
        self.sap_fock_cache
            .get_or_init(|| {
                let v_sap: Vec<R> = self
                    .grid
                    .points
                    .par_iter()
                    .map(|p| {
                        R::constant(zora_potential(
                            &self.atomic_potential,
                            &self.grid.centers,
                            *p,
                        ))
                    })
                    .collect();
                Some(self.kinetic() + self.matrix_of(&v_sap))
            })
            .clone()
    }

    /// Fused single-pass streaming evaluation of `(overlap, kinetic, kinetic_plain, nuclear)`
    /// (and populates [`Self::sap_fock`] in the same pass), evaluating `phi` and `dphi` ONCE
    /// across the grid instead of 4-5 separate full-grid sweeps.
    pub fn one_body_matrices(&self) -> (DMatrix<R>, DMatrix<R>, DMatrix<R>, DMatrix<R>) {
        let n = self.grid.len();
        let m = self.m_orbitals;
        if m == 0 || n == 0 {
            let z = DMatrix::zeros(m, m);
            return (z.clone(), z.clone(), z.clone(), z);
        }
        let ones = vec![R::ONE; n];
        let v_nuc = self.nuclear_potential();
        let has_zora = !self.kernel.is_empty();
        let has_sap = !self.atomic_potential.is_empty();
        let v_sap: Vec<R> = if has_sap {
            self.grid
                .points
                .par_iter()
                .map(|p| {
                    R::constant(zora_potential(
                        &self.atomic_potential,
                        &self.grid.centers,
                        *p,
                    ))
                })
                .collect()
        } else {
            vec![]
        };
        let mut scalar: Vec<Option<&[R]>> = vec![Some(ones.as_slice()), Some(v_nuc.as_slice())];
        let mut kinetic: Vec<Option<&[R]>> = vec![None, None];
        let idx_t = scalar.len();
        scalar.push(None);
        kinetic.push(Some(if has_zora {
            self.kernel.as_slice()
        } else {
            ones.as_slice()
        }));
        let idx_t_plain = if has_zora {
            let idx = scalar.len();
            scalar.push(None);
            kinetic.push(Some(ones.as_slice()));
            Some(idx)
        } else {
            None
        };
        let idx_sap = if has_sap {
            let idx = scalar.len();
            scalar.push(Some(v_sap.as_slice()));
            kinetic.push(None);
            Some(idx)
        } else {
            None
        };
        let (mats, _) =
            self.accumulate_weighted_matrices(None, &self.grid.weight, &scalar, &[], &kinetic, &[]);
        let s = mats[0].clone();
        let v = mats[1].clone();
        let t = mats[idx_t].clone();
        let t_plain = match idx_t_plain {
            Some(idx) => mats[idx].clone(),
            None => t.clone(),
        };
        if let Some(idx) = idx_sap {
            let _ = self.sap_fock_cache.set(Some(&t + &mats[idx]));
        }
        (s, t, t_plain, v)
    }
    /// What the calculation's memory budget still holds.
    pub(super) fn free_bytes(&self) -> usize {
        self.context.free_budget_bytes()
    }
    /// A reservation against the calculation's memory budget.
    pub(super) fn reserve(&self, bytes: usize) -> Result<Reservation> {
        self.context.reserve(bytes)
    }
    pub fn m(&self) -> usize {
        self.m_orbitals
    }
    /// `a b` on the context's device when its shape rule sends it there, else on the host.
    fn product(&self, a: &DMatrix<R>, b: &DMatrix<R>) -> DMatrix<R> {
        quadrature_product_in(&self.context, a, b)
    }
    /// `int f phi_a phi_b` for a function `f` at the points (streamed in chunks).
    pub fn matrix_of(&self, f: &[R]) -> DMatrix<R> {
        self.accumulate_weighted_matrices(None, &self.grid.weight, &[Some(f)], &[], &[], &[])
            .0
            .into_iter()
            .next()
            .unwrap_or_else(|| DMatrix::zeros(self.m(), self.m()))
    }
    pub fn overlap(&self) -> DMatrix<R> {
        self.matrix_of(&vec![R::ONE; self.grid.len()])
    }
    /// `1/2 int grad phi_a . grad phi_b` (the plain kinetic operator, whatever the relativity).
    pub fn kinetic_plain(&self) -> DMatrix<R> {
        self.kinetic_with(None)
    }
    /// The kinetic matrix: `1/2 int k grad phi_a . grad phi_b` with the atomic ZORA kernel `k` of
    /// a scalar-relativistic basis, the plain `1/2 int grad phi_a . grad phi_b` otherwise.
    pub fn kinetic(&self) -> DMatrix<R> {
        self.kinetic_with((!self.kernel.is_empty()).then_some(self.kernel.as_slice()))
    }
    fn kinetic_with(&self, kernel: Option<&[R]>) -> DMatrix<R> {
        let ones;
        let k_slice = match kernel {
            Some(k) => k,
            None => {
                ones = vec![R::ONE; self.grid.len()];
                &ones
            }
        };
        self.accumulate_weighted_matrices(None, &self.grid.weight, &[], &[], &[Some(k_slice)], &[])
            .0
            .into_iter()
            .next()
            .unwrap_or_else(|| DMatrix::zeros(self.m(), self.m()))
    }
    /// `int k^2 / (4 c^2) grad phi_a . grad phi_b`, the operator of the scaled-ZORA correction
    /// (`None` for a nonrelativistic basis).
    pub fn zora_scaling(&self) -> Option<DMatrix<R>> {
        if self.kernel.is_empty() {
            return None;
        }
        let kernel: Vec<R> = self
            .kernel
            .iter()
            .map(|k| *k * *k * R::constant(1. / mandacaru_basis::TWO_C2))
            .collect();
        Some(self.kinetic_with(Some(&kernel)))
    }
    /// The gradient `grad_x V_b` of each atom's free-atom potential at point `g` (empty when the
    /// basis is nonrelativistic).
    pub fn zora_gradients(&self, g: usize) -> Vec<[f64; 3]> {
        if self.kernel.is_empty() {
            return vec![];
        }
        let p = self.grid.points[g];
        self.zora
            .iter()
            .zip(&self.grid.centers)
            .map(|(v, c)| v.as_ref().map_or([0.; 3], |v| zora_source(v, p, *c).1))
            .collect()
    }
    /// The potential of the bare nuclei at the points.
    pub fn nuclear_potential(&self) -> Vec<R> {
        self.grid
            .points
            .par_iter()
            .map(|p| {
                let v: f64 = self
                    .grid
                    .centers
                    .iter()
                    .zip(&self.charges)
                    .map(|(c, &z)| {
                        let d = ((0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f64>()).sqrt();
                        -z / d
                    })
                    .sum();
                R::constant(v)
            })
            .collect()
    }
    pub fn nuclear_attraction(&self) -> DMatrix<R> {
        self.matrix_of(&self.nuclear_potential())
    }
    /// The density `sum_ab D_ab phi_a phi_b` at the points (streamed in chunks).
    pub fn density(&self, d: &DMatrix<R>) -> Vec<R> {
        if let Some(wedge) = self.symmetric_wedge(std::slice::from_ref(d)) {
            return self.density_in(wedge, d);
        }
        self.eval_density_fields(None, std::slice::from_ref(d), false, false, &[])
            .0
            .into_iter()
            .next()
            .unwrap_or_default()
    }
    /// The Hartree potential of `rho` at the points.
    pub fn hartree_potential(&self, rho: &[R]) -> Result<Vec<R>> {
        let mut out = vec![R::ZERO; rho.len()];
        hartree::potentials(&self.grid, self.lmax, rho, 1, &mut out)?;
        Ok(out)
    }
    /// The Hartree potential whose matrix is the derivative of the discrete Hartree energy: the
    /// mean of the potential of the multipole map and of its adjoint.
    pub fn hartree_symmetric(&self, rho: &[R]) -> Result<(Vec<R>, Vec<R>)> {
        self.hartree_symmetric_with(rho, None)
    }
    /// [`Self::hartree_symmetric`] of the short-range interaction `erfc(w r) / r` when
    /// `screened` is given.
    pub fn hartree_symmetric_with(
        &self,
        rho: &[R],
        screened: Option<&Screened<R>>,
    ) -> Result<(Vec<R>, Vec<R>)> {
        let mut v = vec![R::ZERO; rho.len()];
        hartree::potentials_with(&self.grid, self.lmax, rho, 1, &mut v, screened)?;
        let u = hartree::adjoint_potential_with(&self.grid, self.lmax, rho, screened)?;
        let half = R::constant(0.5);
        let mean = v.iter().zip(&u).map(|(v, u)| half * (*v + *u)).collect();
        Ok((v, mean))
    }
    /// `(E_H, J)` of the total density matrix `d`: `E_H = 1/2 int rho v_H`.
    pub fn coulomb(&self, d: &DMatrix<R>) -> Result<(R, DMatrix<R>)> {
        let wedge = self.symmetric_wedge(std::slice::from_ref(d));
        if let Some(wedge) = wedge {
            // The potential is needed at one point of each orbit only (its matrix and its energy
            // are sums over the wedge with the orbit weights); the adjoint field is the whole
            // grid's, taken at those points.
            let rho = self.density_in(wedge, d);
            let v = hartree::potentials_at(&self.grid, self.lmax, &rho, &wedge.rep)?;
            let u = self.adjoint_in(wedge, &rho)?;
            let half = R::constant(0.5);
            let mut mean = vec![R::ZERO; rho.len()];
            let mut energy = Series::<R>::new();
            for (q, &p) in wedge.rep.iter().enumerate() {
                mean[p] = half * (v[q] + u[p]);
                energy.add(rho[p] * v[q] * wedge.orbit_weight[q]);
            }
            return Ok((energy.value() * half, self.matrix_in(wedge, &mean)));
        }
        let rho = match wedge {
            Some(wedge) => self.density_in(wedge, d),
            None => self.density(d),
        };
        let (v, mean) = self.hartree_symmetric(&rho)?;
        let energy = long_sum(
            rho.iter()
                .zip(&v)
                .zip(&self.grid.weight)
                .map(|((r, v), w)| *r * *v * *w),
        ) * R::constant(0.5);
        let matrix = match wedge {
            Some(wedge) => self.matrix_in(wedge, &mean),
            None => self.matrix_of(&mean),
        };
        Ok((energy, matrix))
    }
    /// The pair matrix `(ab|cd)` of the orbitals `C^T phi` (the columns of `c` are the
    /// orbitals in this basis, normally the orthonormal frame), packed as `Eri::Packed` reads it:
    /// entry `pair(pair(a, c), pair(b, d))` is `(a c | b d)`. Each pair density's Hartree
    /// potential is formed once and contracted with every pair density.
    pub fn pair_matrix(&self, ctx: &Context, c: &DMatrix<R>) -> Result<Buffer<R>> {
        self.pair_matrix_with(ctx, c, None)
    }
    /// The error-function kernel of range-separation parameter `omega`, built once.
    pub fn kernel(&self, omega: f64) -> std::sync::Arc<Screened<R>> {
        let mut held = self.kernels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, kernel)) = held.iter().find(|(bits, _)| *bits == omega.to_bits()) {
            return kernel.clone();
        }
        let cast: Vec<super::radial::Radial<R>> =
            self.grid.atoms.iter().map(|a| a.radial.cast()).collect();
        let radials: Vec<_> = cast.iter().collect();
        let kernel = std::sync::Arc::new(Screened::new(&radials, self.lmax, omega));
        held.push((omega.to_bits(), kernel.clone()));
        kernel
    }
    /// [`Self::pair_matrix`] of the short-range interaction `erfc(w r) / r` when `screened` is given.
    pub fn pair_matrix_with(
        &self,
        ctx: &Context,
        c: &DMatrix<R>,
        screened: Option<&Screened<R>>,
    ) -> Result<Buffer<R>> {
        if let Some(values) = self.pair_matrix_wedge(ctx, c, screened)? {
            return Ok(values);
        }
        let m = c.ncols();
        let n = self.grid.len();
        let orbitals = self.product(&c.transpose(), self.phi());
        let pairs: Vec<(usize, usize)> =
            (0..m).flat_map(|p| (0..=p).map(move |q| (p, q))).collect();
        let npair = pairs.len();
        let block = 16usize.min(npair);
        let _work = ctx.reserve(4 * block * n * std::mem::size_of::<R>())?;
        let density_of = |first: usize, count: usize| -> Vec<R> {
            let mut rho = vec![R::ZERO; count * n];
            for (k, &(p, q)) in pairs[first..first + count].iter().enumerate() {
                for g in 0..n {
                    rho[k * n + g] = orbitals[(p, g)] * orbitals[(q, g)];
                }
            }
            rho
        };
        let mut full = DMatrix::<R>::zeros(npair, npair);
        let mut potential = vec![R::ZERO; block * n];
        for first in (0..npair).step_by(block) {
            let count = block.min(npair - first);
            let rho = density_of(first, count);
            hartree::potentials_with(
                &self.grid,
                self.lmax,
                &rho,
                count,
                &mut potential[..count * n],
                screened,
            )?;
            let mut weighted = DMatrix::<R>::zeros(n, count);
            for k in 0..count {
                for g in 0..n {
                    weighted[(g, k)] = potential[k * n + g] * self.grid.weight[g];
                }
            }
            for second in (0..npair).step_by(block) {
                let other = block.min(npair - second);
                let rho2 = DMatrix::from_column_slice(n, other, &density_of(second, other));
                let part = self.product(&rho2.transpose(), &weighted);
                for i in 0..other {
                    for j in 0..count {
                        full[(second + i, first + j)] = part[(i, j)];
                    }
                }
            }
        }
        let half = R::constant(0.5);
        let mut values = ctx.allocate::<R>(npair * (npair + 1) / 2)?;
        for a in 0..npair {
            for b in 0..=a {
                values.as_mut_slice()[a * (a + 1) / 2 + b] = half * (full[(a, b)] + full[(b, a)]);
            }
        }
        Ok(values)
    }
}
