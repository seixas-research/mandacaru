//! The Coulomb-metric density fit of the exact exchange on a k mesh, without folding the mesh into
//! a supercell. The pair density of a Bloch function at `k'` and a function at `k`,
//! `conj(psi_k') phi_k`, has the Bloch phase `q = k - k'`, so it is fitted by auxiliary functions
//! summed over the lattice images with that phase (`chi^q_P = sum_T e^{i q.T} chi_P(r - T)`), in
//! the metric `V^q_PQ = (chi^q_P | K_q chi^q_Q)` of the kernel for that wave vector
//! (`ewald::Wave`). One set of tables per `q` of
//! the mesh differences: the potentials of the auxiliary functions, their metric and its inverse
//! root. The pairs at `q = 0` are those of the Gamma fit ([`super::ri`]). The G = 0 term of the
//! Coulomb kernel exists at `q = 0` only; the isolated-hole constant is that of the Born-von
//! Karman supercell of the mesh, so the mesh sampled this way and the one folded into its
//! supercell are the same sum.
use super::{ewald::GCUT, exchange::madelung, ri::METRIC_FLOOR, solid::Solid};
use crate::atom_centered::{engine::column_scaled, ri::inverse_root_above};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{gemm::real_product, Context, Result, SpillBuffer};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

type Matrix<R> = DMatrix<Complex<R>>;

/// The real and imaginary parts of values at the points.
type Planes<R> = (DMatrix<R>, DMatrix<R>);

/// Maximum total resident RAM (bytes) kept across all cached `WaveTables` `phi_w` planes before
/// newly built `q`-point tables automatically spill to RAII temporary scratch files on disk.
const WAVE_PHI_TOTAL_RAM_CAP: usize = 128 << 20;

/// Complex `(re, im)` `naux x n` matrix pair stored in RAM when total wave-table footprint is
/// within [`WAVE_PHI_TOTAL_RAM_CAP`], or spilled to RAII temporary scratch files on disk (deleted
/// automatically on `Drop`) for dense k-meshes.
pub(super) enum SpillPlanes<R: MolecularReal> {
    Resident(DMatrix<R>, DMatrix<R>),
    Archived {
        naux: usize,
        n: usize,
        re: SpillBuffer<R>,
        im: SpillBuffer<R>,
    },
}

impl<R: MolecularReal> SpillPlanes<R> {
    pub(super) fn resident(re: DMatrix<R>, im: DMatrix<R>) -> Self {
        Self::Resident(re, im)
    }

    pub(super) fn new(
        ctx: &Context,
        re: DMatrix<R>,
        im: DMatrix<R>,
        spill_to_disk: bool,
    ) -> Result<Self> {
        if !spill_to_disk {
            return Ok(Self::Resident(re, im));
        }
        let (naux, n) = re.shape();
        let re_vec: Vec<R> = re.data.into();
        let im_vec: Vec<R> = im.data.into();
        let re_buf = SpillBuffer::from_vec_with_ram_cap(ctx, re_vec, 0)?;
        let im_buf = SpillBuffer::from_vec_with_ram_cap(ctx, im_vec, 0)?;
        Ok(Self::Archived {
            naux,
            n,
            re: re_buf,
            im: im_buf,
        })
    }

    pub(super) fn nrows(&self) -> usize {
        match self {
            Self::Resident(re, _) => re.nrows(),
            Self::Archived { naux, .. } => *naux,
        }
    }

    /// Borrows `(re, im)` directly when resident, or loads temporarily from scratch disk when
    /// archived (dropping the temporary RAM copy immediately after `f` returns).
    pub(super) fn with_planes<T>(&self, f: impl FnOnce(&DMatrix<R>, &DMatrix<R>) -> T) -> T {
        match self {
            Self::Resident(re, im) => f(re, im),
            Self::Archived { naux, n, re, im } => {
                let mut re_v = vec![R::ZERO; naux * n];
                let mut im_v = vec![R::ZERO; naux * n];
                let _ = re.read_range_into(0, &mut re_v);
                let _ = im.read_range_into(0, &mut im_v);
                let m_re = DMatrix::from_vec(*naux, *n, re_v);
                let m_im = DMatrix::from_vec(*naux, *n, im_v);
                f(&m_re, &m_im)
            }
        }
    }

    /// Loads only columns `first..first + width` (for chunked local-RI contractions without
    /// materializing the full `naux x n` matrix when spilled to disk).
    pub(super) fn columns(&self, first: usize, width: usize) -> (DMatrix<R>, DMatrix<R>) {
        match self {
            Self::Resident(re, im) => (
                re.columns(first, width).into_owned(),
                im.columns(first, width).into_owned(),
            ),
            Self::Archived { naux, re, im, .. } => {
                let start = first * naux;
                let len = width * naux;
                let mut re_v = vec![R::ZERO; len];
                let mut im_v = vec![R::ZERO; len];
                let _ = re.read_range_into(start, &mut re_v);
                let _ = im.read_range_into(start, &mut im_v);
                (
                    DMatrix::from_vec(*naux, width, re_v),
                    DMatrix::from_vec(*naux, width, im_v),
                )
            }
        }
    }
}

/// The auxiliary functions at one wave vector, at the grid points, and what the exchange needs.
pub(super) struct WaveTables<R: MolecularReal> {
    /// `w_g Phi_P(g)` (`Phi_P = K_q chi^q_P`; `naux x points`, real and imaginary parts,
    /// automatically spilled to RAII scratch disk for large k-meshes).
    pub phi_w: SpillPlanes<R>,
    /// `R` with `R R^dagger = V^-1` (`naux x rank`).
    pub root: (DMatrix<R>, DMatrix<R>),
    /// The Hermitian metric `V` (empty for the Gamma tables, whose metric is in [`super::ri`]).
    pub metric: (DMatrix<R>, DMatrix<R>),
    /// The local blocks of a localized fit (see [`super::ri_local_k`]; empty for the whole-set
    /// fit, whose `root` is empty for the localized one).
    pub local: Vec<Option<super::ri_local_k::LocalBlockC<R>>>,
}

/// The tables of the pair densities at one wave vector: the Gamma ones (real), or a wave's.
pub(super) enum PairTables<'a, R: MolecularReal> {
    Gamma {
        phi_w: &'a DMatrix<R>,
        root: &'a DMatrix<R>,
    },
    Wave(&'a WaveTables<R>),
}

/// A wave vector reduced to `[0, 1)` per axis, and whether it is a reciprocal lattice vector.
pub(super) fn reduced(q: [f64; 3]) -> ([f64; 3], bool) {
    let r: [f64; 3] = q.map(|f| {
        let v = f - f.floor();
        if (v - 1.).abs() < 1e-9 || v.abs() < 1e-9 {
            0.
        } else {
            v
        }
    });
    (r, r.iter().all(|v| *v == 0.))
}

impl<R: MolecularReal> Solid<R> {
    /// Whether the fit takes the k mesh of this solid itself: a mesh of more than one point
    /// (the bra points may be its irreducible ones, see [`super::ri_mesh`]).
    pub(super) fn fit_on_mesh(&self) -> bool {
        self.fit.is_some() && self.full_kpoints.len() > 1
    }

    /// The mesh `[n1, n2, n3]` of the k-points of this solid (`k` and `-k` both counted when time
    /// reversal merged them).
    pub(super) fn mesh_of(&self) -> [usize; 3] {
        std::array::from_fn(|axis| {
            let mut values: Vec<i64> = self
                .full_kpoints
                .iter()
                .flat_map(|k| {
                    let f = k.fraction[axis];
                    [Some(f), self.time_reversal.then_some(-f)]
                })
                .flatten()
                .map(|f| (f.rem_euclid(1.) * 1e9).round() as i64 % 1_000_000_000)
                .collect();
            values.sort_unstable();
            values.dedup();
            values.len()
        })
    }

    /// The isolated-hole constant of the Coulomb kernel: the Madelung potential of the supercell
    /// of the mesh (`v_M = -2.8373 / L` for a cube of edge `L`).
    pub(super) fn mesh_madelung(&self) -> f64 {
        self.mesh_hole().0
    }

    /// [`Self::mesh_madelung`] and its strain derivative (per electron), cached once per solid.
    pub(super) fn mesh_hole(&self) -> (f64, [[f64; 3]; 3]) {
        *self.mesh_hole_cache.get_or_init(|| {
            let n = self.mesh_of();
            let cell = self
                .grid
                .cell
                .scaled(n)
                .expect("the supercell of a cell is a cell");
            let gvectors = cell.half_space(GCUT);
            madelung(&cell, &gvectors)
        })
    }

    /// The tables of the wave vector `fraction` (reduced to the first zone), built once per
    /// kernel.
    pub(super) fn fit_wave_tables(
        &self,
        omega: f64,
        fraction: [f64; 3],
    ) -> Result<Arc<WaveTables<R>>> {
        let fit = self
            .fit
            .as_ref()
            .ok_or_else(|| invalid("the basis asks for no density fit"))?;
        let (q, _) = reduced(fraction);
        let key = (omega.to_bits(), q.map(|f| (f * 1e9).round() as i64));
        {
            let held = fit.waves.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, t)) = held.iter().find(|(k, _)| *k == key) {
                return Ok(t.clone());
            }
        }
        let _stage = self
            .ctx
            .stage("exact-exchange factors (periodic density fit, k mesh)");
        let es = self.exchange_es(omega);
        let (n, naux) = (self.grid.len(), fit.orbitals.len());
        let plane_bytes = 2usize
            .saturating_mul(naux)
            .saturating_mul(n)
            .saturating_mul(std::mem::size_of::<R>());
        let existing_waves = fit.waves.lock().map_or(0, |h| h.len());
        let ram_cap = WAVE_PHI_TOTAL_RAM_CAP.min(self.ctx.memory_limit() / 4);
        let spill = existing_waves.saturating_add(1).saturating_mul(plane_bytes) > ram_cap;
        let _memory = self.ctx.reserve(if spill {
            plane_bytes
        } else {
            2usize.saturating_mul(plane_bytes)
        })?;
        let (phi, (a, b)) = self.wave_potentials(es, q)?;
        let phi_w = SpillPlanes::new(
            &self.ctx,
            column_scaled(&phi.0, &self.weight),
            column_scaled(&phi.1, &self.weight),
            spill,
        )?;
        if fit.local {
            let local =
                super::ri_local_k::local_blocks_complex(&a, &b, &fit.atom, self.grid.rules.len())?;
            let empty = || DMatrix::<R>::zeros(0, 0);
            let tables = Arc::new(WaveTables {
                phi_w,
                root: (empty(), empty()),
                metric: (a, b),
                local,
            });
            let mut held = fit.waves.lock().unwrap_or_else(|e| e.into_inner());
            held.push((key, tables.clone()));
            return Ok(tables);
        }
        // The real symmetric matrix `[[A, -B], [B, A]]` has the spectrum of `A + iB` twice, and
        // its inverse root is the embedding of the complex one.
        let embedded = DMatrix::from_fn(2 * naux, 2 * naux, |i, j| match (i < naux, j < naux) {
            (true, true) | (false, false) => a[(i % naux, j % naux)],
            (true, false) => -b[(i % naux, j % naux)],
            (false, true) => b[(i % naux, j % naux)],
        });
        let e = inverse_root_above(embedded, R::constant(METRIC_FLOOR))?;
        let scale = R::constant(std::f64::consts::FRAC_1_SQRT_2);
        let rank = e.ncols();
        let root = (
            DMatrix::from_fn(naux, rank, |i, j| e[(i, j)] * scale),
            DMatrix::from_fn(naux, rank, |i, j| e[(naux + i, j)] * scale),
        );
        let tables = Arc::new(WaveTables {
            phi_w,
            root,
            metric: (a, b),
            local: vec![],
        });
        let mut held = fit.waves.lock().unwrap_or_else(|e| e.into_inner());
        held.push((key, tables.clone()));
        Ok(tables)
    }

    /// The exchange operator of the bands `bra` (all the bands of one k-point, `points x bands`)
    /// from the occupied bands `ket` of another, added to `op` (in the band basis of `bra`):
    /// `-f sum_j n_j w_k' sum_P conj(B^P_ja) B^P_jb` with `B = R^dagger T`, `T^P_ja = (Phi_P|
    /// conj(psi_j) phi_a)`.
    pub(super) fn fit_exchange_pair(
        &self,
        tables: &PairTables<R>,
        bra: &[Planes<R>],
        ket: &[Planes<R>],
        weights: &[R],
        op: &mut Matrix<R>,
    ) {
        let (m, n) = (bra[0].0.ncols(), bra[0].0.nrows());
        for (j, &weight) in weights.iter().enumerate() {
            // rho_ja = sum_s conj(psi_js) phi_as at the points (`points x bands`; the sum is over
            // the spin components of a spinor, one part for a collinear state).
            let mut re = DMatrix::<R>::zeros(n, m);
            let mut im = DMatrix::<R>::zeros(n, m);
            for ((bra_re, bra_im), (ket_re, ket_im)) in bra.iter().zip(ket) {
                for a in 0..m {
                    for g in 0..n {
                        let (xr, xi) = (ket_re[(g, j)], ket_im[(g, j)]);
                        re[(g, a)] += xr * bra_re[(g, a)] + xi * bra_im[(g, a)];
                        im[(g, a)] += xr * bra_im[(g, a)] - xi * bra_re[(g, a)];
                    }
                }
            }
            let (bre, bim) = match tables {
                PairTables::Gamma { phi_w, root } => {
                    let rt = root.transpose();
                    (
                        real_product(&rt, &real_product(phi_w, &re)),
                        real_product(&rt, &real_product(phi_w, &im)),
                    )
                }
                PairTables::Wave(t) => {
                    // T = Phi_w^dagger rho and B = R^dagger T.
                    let (tre, tim) = t.phi_w.with_planes(|pr, pi| {
                        (
                            real_product(pr, &re) + real_product(pi, &im),
                            real_product(pr, &im) - real_product(pi, &re),
                        )
                    });
                    let (rr, ri) = (t.root.0.transpose(), t.root.1.transpose());
                    (
                        real_product(&rr, &tre) + real_product(&ri, &tim),
                        real_product(&rr, &tim) - real_product(&ri, &tre),
                    )
                }
            };
            let bre_t = bre.transpose();
            let bim_t = bim.transpose();
            let gre = real_product(&bre_t, &bre) + real_product(&bim_t, &bim);
            let gim = real_product(&bre_t, &bim) - real_product(&bim_t, &bre);
            for a in 0..m {
                for b in 0..m {
                    op[(a, b)] += Complex::new(-weight * gre[(a, b)], -weight * gim[(a, b)]);
                }
            }
        }
    }

    /// The exchange matrices of every block (on the basis) and the exchange energy of the density
    /// fit on the whole k mesh.
    pub(super) fn fit_exchange_mesh(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let nk = self.kpoints.len();
        let all: Vec<Vec<Planes<R>>> = (0..coefficients.len())
            .map(|b| vec![self.bloch_k(b % nk).value.bands(&coefficients[b])])
            .collect();
        self.fit_exchange_mesh_of(
            &all,
            coefficients,
            occupations,
            (fraction, omega),
            degeneracy,
        )
    }

    /// [`Self::fit_exchange_mesh`] of the bands `all` of every block at the grid points (one part
    /// per spin component: one for a collinear state, two for a spinor, whose operator is
    /// `2m x 2m`).
    pub(super) fn fit_exchange_mesh_of(
        &self,
        all: &[Vec<Planes<R>>],
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        if self.fit.as_ref().is_some_and(|f| f.local) {
            return self.fit_local_exchange_mesh(
                coefficients,
                occupations,
                (fraction, omega),
                degeneracy,
            );
        }
        let nk = self.kpoints.len();
        let m = coefficients[0].ncols();
        let channels = coefficients.len() / nk;
        let vm = if omega > 0. { 0. } else { self.mesh_madelung() };
        let frac = R::constant(fraction);
        let deg = R::constant(degeneracy);
        let gamma = self.fit_tables(omega)?;
        // The ket points: the bra points themselves, or the whole mesh when those are its
        // irreducible points (the orbitals carried there by the group).
        let pairs = self.mesh_pairs()?;
        let carried = if pairs.reduced {
            Some(self.reduced_kets(&pairs, coefficients, occupations)?)
        } else {
            None
        };
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for channel in 0..channels {
            let block = |k: usize| channel * nk + k;
            // The occupied bands of every k-point.
            let used: Vec<Vec<usize>> = (0..nk)
                .map(|k| self.used_bands(&occupations[block(k)]))
                .collect();
            // The occupied bands of every ket point and their occupations.
            let kets: Vec<(Vec<Planes<R>>, Vec<R>)> = match &carried {
                None => (0..nk)
                    .map(|k| {
                        (
                            all[block(k)]
                                .iter()
                                .map(|(re, im)| {
                                    (re.select_columns(&used[k]), im.select_columns(&used[k]))
                                })
                                .collect(),
                            used[k].iter().map(|&j| occupations[block(k)][j]).collect(),
                        )
                    })
                    .collect(),
                Some(carried) => {
                    let nj = pairs.fraction.len();
                    (0..nj)
                        .map(|j| {
                            let (c, occ) = &carried[channel * nj + j];
                            let values = if occ.is_empty() {
                                vec![]
                            } else {
                                self.ket_values(&pairs, j, c)?
                            };
                            Ok((values, occ.clone()))
                        })
                        .collect::<Result<_>>()?
                }
            };
            for k in 0..nk {
                let b = block(k);
                let mut op = Matrix::<R>::zeros(m, m);
                for &(j, weight) in &pairs.pairs[k] {
                    let (values, occupation) = &kets[j];
                    if occupation.is_empty() {
                        continue;
                    }
                    let q: [f64; 3] =
                        std::array::from_fn(|i| self.kpoints[k].fraction[i] - pairs.fraction[j][i]);
                    let weights: Vec<R> = occupation
                        .iter()
                        .map(|&f| frac * R::constant(weight) * f / deg)
                        .collect();
                    let (qr, at_gamma) = reduced(q);
                    if at_gamma {
                        self.fit_exchange_pair(
                            &PairTables::Gamma {
                                phi_w: &gamma.phi_w,
                                root: &gamma.root,
                            },
                            &all[b],
                            values,
                            &weights,
                            &mut op,
                        );
                    } else {
                        let tables = self.fit_wave_tables(omega, qr)?;
                        self.fit_exchange_pair(
                            &PairTables::Wave(&tables),
                            &all[b],
                            values,
                            &weights,
                            &mut op,
                        );
                    }
                }
                // The potential of an isolated hole of the supercell: a constant per unit
                // overlap of the occupied band.
                for &a in &used[k] {
                    op[(a, a)] +=
                        Complex::new(frac * R::constant(vm) * occupations[b][a] / deg, R::ZERO);
                }
                let hermitian =
                    (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
                let wk = R::constant(self.kpoints[k].weight);
                if !pairs.reduced {
                    for &i in &used[k] {
                        energy += wk * R::constant(0.5) * occupations[b][i] * hermitian[(i, i)].re;
                    }
                }
                let c = &coefficients[b];
                let one = self.one_body(k).0;
                // A spinor's overlap is the one-body overlap on both components.
                let s = if c.nrows() == one.nrows() {
                    one.clone()
                } else {
                    super::spinor_exchange::doubled(one)
                };
                let operator = &s * c * &hermitian * c.adjoint() * &s;
                // On a reduced mesh the ket points are one of each orbit of the little group:
                // the average completes the operator, and the energy is read from it.
                let operator = self.mesh_average(&pairs, k, operator)?;
                if pairs.reduced {
                    for &i in &used[k] {
                        let ci = c.column(i);
                        energy += wk
                            * R::constant(0.5)
                            * occupations[b][i]
                            * (ci.adjoint() * &operator * ci)[(0, 0)].re;
                    }
                }
                matrices.push(operator);
            }
        }
        Ok((matrices, energy))
    }
}
