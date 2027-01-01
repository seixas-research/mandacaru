//! The long-range (`erf(omega r) / r`) part of a screened kernel. The short-range interaction is
//! the Coulomb one minus this: a reciprocal sum of the density on the points, so the real-space
//! part of the map is the compact Coulomb one and nothing is cut at an atom's reach. In a crystal
//! of three periodic directions the few vectors `K = G + q` with `exp(-K^2 / 4 omega^2)` above
//! round-off suffice; the truncated kernel of a chain or a layer has a sharp edge and decays only
//! algebraically, so there every vector of the maps is summed. The part is symmetric (its own
//! weighted adjoint), and `K = 0` is left out: the screened `G = 0` value is the zero term.
use super::super::grid::PeriodicGrid;
use super::{batch::BLOCK, Electrostatics, GCUT};
use mandacaru_math::{
    gemm::{real_product, real_product_into},
    smearing::Erfc,
    SpillBuffer,
};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

/// `K^2 / 4 omega^2` beyond which a vector is left out (`exp(-40)` is 4e-18).
const CUT: f64 = 40.;

/// RAM cap for caching long-range `(cos, sin)` phase matrices before spilling to temporary disk.
const LONG_PHASE_RAM_CAP: usize = 64 << 20;

/// Disk cap for spilling long-range `(cos, sin)` phase matrices to RAII temporary scratch files.
const LONG_PHASE_DISK_CAP: usize = 1usize << 30;

/// The vectors of one wave vector and `v(K) / V` of each (twice it on a half space).
pub(super) struct Set<R: GridReal> {
    k: Vec<[f64; 3]>,
    /// The integers of `K = n . b + q`, the largest `|n_i|`, the reciprocal vectors `b` and the
    /// wave vector `q`: a phase is the product of one factor per reciprocal axis.
    n: Vec<[i32; 3]>,
    span: [i32; 3],
    b: [[f64; 3]; 3],
    q: [f64; 3],
    weight: Vec<R>,
    /// Cached `(cos, sin)` phase tables (`ng x n_grid`, column-major) spilled to RAII temporary
    /// disk when exceeding [`LONG_PHASE_RAM_CAP`], eliminating repeated `sin_cos` computation.
    phases_cache: OnceLock<Option<(SpillBuffer<R>, SpillBuffer<R>)>>,
}

impl<R: GridReal> Set<R> {
    /// `put(vector, cos, sin)` of `K . p` for every vector. The factors of one axis are formed
    /// once per point (`table` is their workspace), so a vector costs a complex product.
    fn phases(&self, p: [f64; 3], table: &mut Vec<(f64, f64)>, mut put: impl FnMut(usize, R, R)) {
        let dot = |v: [f64; 3]| v[0] * p[0] + v[1] * p[1] + v[2] * p[2];
        let times = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        table.clear();
        let mut zero = [0; 3];
        for (axis, origin) in zero.iter_mut().enumerate() {
            let angle = dot(self.b[axis]);
            let span = self.span[axis];
            *origin = table.len() + span as usize;
            table.extend((-span..=span).map(|m| {
                let (s, c) = (f64::from(m) * angle).sin_cos();
                (c, s)
            }));
        }
        let at = |axis: usize, m: i32| table[(zero[axis] as isize + m as isize) as usize];
        let (s, c) = dot(self.q).sin_cos();
        // The product of the first two axes is shared by the vectors that run along the third.
        let mut last = None;
        let mut first = (c, s);
        for (ig, n) in self.n.iter().enumerate() {
            if last != Some((n[0], n[1])) {
                last = Some((n[0], n[1]));
                first = times(times((c, s), at(0, n[0])), at(1, n[1]));
            }
            let (c, s) = times(first, at(2, n[2]));
            put(ig, R::constant(c), R::constant(s));
        }
    }
}

/// The strain derivative of a bilinear form of the long-range part: `[i][j]`.
type Tensor<R> = [[R; 3]; 3];

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// The vectors of the real densities (`fraction` absent: the half space) or of the densities
    /// of the wave vector `fraction` (in the basis of the reciprocal lattice), cached per
    /// `(omega, fraction)`. `None` without a long-range part to remove.
    pub(super) fn long_set(&self, fraction: Option<[f64; 3]>) -> Option<Arc<Set<R>>> {
        let omega = self.omega?;
        let key = fraction.map(|f| f.map(|v| (v * 1e9).round() as i64));
        if let Ok(held) = self.long_sets.lock() {
            if let Some((_, existing)) = held.iter().find(|(k, _)| *k == key) {
                return Some(existing.clone());
            }
        }
        let cell = &self.cell;
        let cut = if cell.is_isolated() {
            GCUT
        } else {
            4. * omega * omega * CUT
        };
        let q: [f64; 3] = std::array::from_fn(|k| {
            (0..3)
                .map(|i| fraction.map_or(0., |f| f[i]) * cell.b[i][k])
                .sum()
        });
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let bound = cut.sqrt() + qn;
        let half = cell.half_space(bound * bound);
        let all: Vec<([i32; 3], [f64; 3])> = match fraction {
            None => half,
            Some(_) => std::iter::once(([0; 3], [0.; 3]))
                .chain(
                    half.iter()
                        .flat_map(|&(n, g)| [(n, g), (n.map(|v| -v), g.map(|v| -v))]),
                )
                .map(|(n, g)| (n, std::array::from_fn(|i| g[i] + q[i])))
                .collect(),
        };
        let both = if fraction.is_none() { 2. } else { 1. };
        let (mut k, mut n, mut weight) = (vec![], vec![], vec![]);
        let mut span = [0; 3];
        for (m, v) in all {
            let k2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if k2 > 1e-12 && k2 <= cut {
                // The factor of the bare kernel minus that of the screened one.
                let factor = if cell.is_isolated() {
                    cell.kernel_factor(v, k2, None) - cell.kernel_factor(v, k2, Some(omega))
                } else {
                    (-k2 / (4. * omega * omega)).exp()
                };
                k.push(v);
                n.push(m);
                for i in 0..3 {
                    span[i] = span[i].max(m[i].abs());
                }
                weight.push(R::constant(both * 4. * PI * factor / (k2 * cell.volume)));
            }
        }
        let built = Arc::new(Set {
            k,
            n,
            span,
            b: cell.b,
            q,
            weight,
            phases_cache: OnceLock::new(),
        });
        if let Ok(mut held) = self.long_sets.lock() {
            if let Some((_, existing)) = held.iter().find(|(k, _)| *k == key) {
                return Some(existing.clone());
            }
            held.push((key, built.clone()));
        }
        Some(built)
    }

    /// Lazily caches `(cos, sin)` of `K . r` across all grid points in `set.phases_cache`
    /// (RAM up to 64 MiB, RAII temporary scratch disk up to 1 GiB when `self.ctx` is attached).
    fn cached_long_phases<'a>(
        &self,
        grid: &PeriodicGrid<R>,
        set: &'a Set<R>,
    ) -> Option<&'a (SpillBuffer<R>, SpillBuffer<R>)> {
        let ng = set.k.len();
        let n = grid.len();
        let total = ng.checked_mul(n)?;
        let total_bytes = total.checked_mul(2 * std::mem::size_of::<R>())?;
        if total == 0 || total_bytes > LONG_PHASE_DISK_CAP {
            return None;
        }
        let ctx = self.ctx.get()?;
        set.phases_cache
            .get_or_init(|| {
                let ram_cap = LONG_PHASE_RAM_CAP / 2;
                let mut wc =
                    SpillBuffer::<R>::create_empty_with_ram_cap(ctx, total, ram_cap).ok()?;
                let mut ws =
                    SpillBuffer::<R>::create_empty_with_ram_cap(ctx, total, ram_cap).ok()?;
                for first in (0..n).step_by(BLOCK) {
                    let width = BLOCK.min(n - first);
                    let mut bc = vec![R::ZERO; ng * width];
                    let mut bs = vec![R::ZERO; ng * width];
                    bc.par_chunks_mut(ng)
                        .zip(bs.par_chunks_mut(ng))
                        .enumerate()
                        .for_each_init(Vec::new, |table, (i, (cc, ss))| {
                            set.phases(grid.points[first + i], table, |ig, c, s| {
                                cc[ig] = c;
                                ss[ig] = s;
                            });
                        });
                    wc.write_range(first * ng, &bc).ok()?;
                    ws.write_range(first * ng, &bs).ok()?;
                }
                Some((wc.finish().ok()?, ws.finish().ok()?))
            })
            .as_ref()
    }

    /// A matrix of zeros in one of the tables given back by an earlier use, when there is one.
    /// A pair density maps tables of a hundred megabytes and more: allocated anew each time, the
    /// kernel's page mapping costs as much as the sums.
    fn table_of(&self, rows: usize, columns: usize) -> DMatrix<R> {
        let kept = self.long_buffers.lock().ok().and_then(|mut b| b.pop());
        let mut values = kept.unwrap_or_default();
        values.clear();
        values.resize(rows * columns, R::ZERO);
        DMatrix::from_vec(rows, columns, values)
    }

    fn give_back(&self, matrix: DMatrix<R>) {
        if let Ok(mut buffers) = self.long_buffers.lock() {
            buffers.push(matrix.data.into());
        }
    }

    /// `(cos, sin)` of `K . r` (vectors x points) at the points `first..first + width`,
    /// reading from the cached/spilled phase table when available.
    fn long_phases(
        &self,
        grid: &PeriodicGrid<R>,
        set: &Set<R>,
        first: usize,
        width: usize,
    ) -> (DMatrix<R>, DMatrix<R>) {
        let ng = set.k.len();
        let mut c = self.table_of(ng, width);
        let mut s = self.table_of(ng, width);
        if let Some((buf_c, buf_s)) = self.cached_long_phases(grid, set) {
            let start = first * ng;
            if buf_c.read_range_into(start, c.as_mut_slice()).is_ok()
                && buf_s.read_range_into(start, s.as_mut_slice()).is_ok()
            {
                return (c, s);
            }
        }
        c.as_mut_slice()
            .par_chunks_mut(ng)
            .zip(s.as_mut_slice().par_chunks_mut(ng))
            .enumerate()
            .for_each_init(Vec::new, |table, (i, (cc, ss))| {
                set.phases(grid.points[first + i], table, |ig, c, s| {
                    cc[ig] = c;
                    ss[ig] = s;
                });
            });
        (c, s)
    }

    /// The sums `sum_h w_h f_h m(row, h) (cos, sin)(K . r_h)` (rows x vectors) of the rows `m`
    /// over the points, each with its factor `f_h = factor(h)`.
    fn long_sums(
        &self,
        grid: &PeriodicGrid<R>,
        set: &Set<R>,
        m: &DMatrix<R>,
        factor: impl Fn(usize) -> R + Sync,
    ) -> (DMatrix<R>, DMatrix<R>) {
        let (rows, n) = m.shape();
        let ng = set.k.len();
        // Summed as vectors x rows: the phases are then taken as they are stored.
        let mut c = DMatrix::<R>::zeros(ng, rows);
        let mut s = DMatrix::<R>::zeros(ng, rows);
        for first in (0..n).step_by(BLOCK) {
            let width = BLOCK.min(n - first);
            let (ec, es) = self.long_phases(grid, set, first, width);
            let w = DMatrix::<R>::from_fn(width, rows, |i, b| {
                let h = first + i;
                grid.weight[h] * m[(b, h)] * factor(h)
            });
            c += real_product(&ec, &w);
            s += real_product(&es, &w);
            self.give_back(ec);
            self.give_back(es);
        }
        (c.transpose(), s.transpose())
    }

    /// `(Re, Im)` of `sum_h w_h x_h e^{-iK.r_h}` (rows x vectors) of the complex rows `x`.
    fn long_coefficients(
        &self,
        grid: &PeriodicGrid<R>,
        set: &Set<R>,
        (re, im): (&DMatrix<R>, Option<&DMatrix<R>>),
        factor: impl Fn(usize) -> R + Sync,
    ) -> (DMatrix<R>, DMatrix<R>) {
        let (mut cr, mut ci) = self.long_sums(grid, set, re, &factor);
        ci *= R::ZERO - R::ONE;
        if let Some(im) = im {
            let (c, s) = self.long_sums(grid, set, im, &factor);
            cr += s;
            ci += c;
        }
        (cr, ci)
    }

    /// The long-range potentials of the densities (rows) at every point: `(Re, Im)`, the
    /// imaginary part empty for real densities (`set` of the half space).
    pub(super) fn long_potential(
        &self,
        grid: &PeriodicGrid<R>,
        set: &Set<R>,
        rho: (&DMatrix<R>, Option<&DMatrix<R>>),
    ) -> (DMatrix<R>, DMatrix<R>) {
        let (rows, n) = rho.0.shape();
        let complex = rho.1.is_some();
        let mut re = DMatrix::<R>::zeros(rows, n);
        let mut im =
            DMatrix::<R>::zeros(if complex { rows } else { 0 }, if complex { n } else { 0 });
        if set.k.is_empty() {
            return (re, im);
        }
        let (mut cr, mut ci) = self.long_coefficients(grid, set, rho, |_| R::ONE);
        for (ig, w) in set.weight.iter().enumerate() {
            for b in 0..rows {
                cr[(b, ig)] *= *w;
                ci[(b, ig)] *= *w;
            }
        }
        for first in (0..n).step_by(BLOCK) {
            let width = BLOCK.min(n - first);
            let (ec, es) = self.long_phases(grid, set, first, width);
            // `Re[c e^{iK.r}]` and `Im[c e^{iK.r}]`.
            let part = real_product(&cr, &ec) - real_product(&ci, &es);
            re.columns_mut(first, width).copy_from(&part);
            if complex {
                let part = real_product(&cr, &es) + real_product(&ci, &ec);
                im.columns_mut(first, width).copy_from(&part);
            }
            self.give_back(ec);
            self.give_back(es);
        }
        (re, im)
    }

    /// The long-range potential of one real density, when there is one to remove.
    pub(super) fn long_of(&self, grid: &PeriodicGrid<R>, rho: &[R]) -> Option<Vec<R>> {
        let set = self.long_set(None)?;
        let row = DMatrix::<R>::from_row_slice(1, rho.len(), rho);
        let (v, _) = self.long_potential(grid, &set, (&row, None));
        Some(v.as_slice().to_vec())
    }

    /// `sum_P Re[conj(w_P(g)) grad V[rho_P restricted to the points of atom a](g)]` of the
    /// long-range map at the points `points`, per atom: `out[a][i]`.
    #[allow(clippy::type_complexity)]
    pub(super) fn long_fields(
        &self,
        grid: &PeriodicGrid<R>,
        set: &Set<R>,
        rho: (&DMatrix<R>, Option<&DMatrix<R>>),
        weights: (&DMatrix<R>, Option<&DMatrix<R>>),
        points: &[usize],
    ) -> Vec<Vec<[R; 3]>> {
        let atoms = grid.rules.len();
        let mut out = vec![vec![[R::ZERO; 3]; points.len()]; atoms];
        if set.k.is_empty() {
            return out;
        }
        let rows = rho.0.nrows();
        for (a, field) in out.iter_mut().enumerate() {
            let (cr, ci) = self.long_coefficients(grid, set, rho, |h| {
                if grid.owner[h] as usize == a {
                    R::ONE
                } else {
                    R::ZERO
                }
            });
            for (block, chunk) in points.chunks(BLOCK).enumerate() {
                let width = chunk.len();
                let wr = DMatrix::<R>::from_fn(width, rows, |i, b| weights.0[(b, chunk[i])]);
                let ng = set.k.len();
                let into = |a: &DMatrix<R>, b: &DMatrix<R>| {
                    let mut out = self.table_of(width, ng);
                    real_product_into(a, b, &mut out);
                    out
                };
                let mut yr = into(&wr, &cr);
                let mut yi = into(&wr, &ci);
                if let Some(wim) = weights.1 {
                    let wi = DMatrix::<R>::from_fn(width, rows, |i, b| wim[(b, chunk[i])]);
                    let part = into(&wi, &ci);
                    yr += &part;
                    self.give_back(part);
                    let part = into(&wi, &cr);
                    yi -= &part;
                    self.give_back(part);
                }
                let values: Vec<[R; 3]> = (0..width)
                    .into_par_iter()
                    .map_init(Vec::new, |table, i| {
                        let mut sum = [R::ZERO; 3];
                        set.phases(grid.points[chunk[i]], table, |ig, c, s| {
                            let k = set.k[ig];
                            let amount = -(set.weight[ig] * (yr[(i, ig)] * s + yi[(i, ig)] * c));
                            for d in 0..3 {
                                sum[d] += amount * R::constant(k[d]);
                            }
                        });
                        sum
                    })
                    .collect();
                field[block * BLOCK..block * BLOCK + width].copy_from_slice(&values);
                self.give_back(yr);
                self.give_back(yi);
            }
        }
        out
    }

    /// The strain derivative of the weight `v(K) / V` of one vector at fixed fractional
    /// coordinates (`both` as in the weight).
    fn long_strain(&self, k: [f64; 3], k2: f64, omega: f64, both: f64) -> [[f64; 3]; 3] {
        let cell = &self.cell;
        let scale = both * 4. * PI / (k2 * cell.volume);
        if cell.is_isolated() {
            let bare = scale * cell.kernel_factor(k, k2, None);
            let short = scale * cell.kernel_factor(k, k2, Some(omega));
            let s_bare = cell.truncated_slope(k, None, f64::INFINITY);
            let s_short = cell.truncated_slope(k, Some(omega), f64::INFINITY);
            std::array::from_fn(|i| {
                std::array::from_fn(|j| bare * s_bare[i][j] - short * s_short[i][j])
            })
        } else {
            let weight = scale * (-k2 / (4. * omega * omega)).exp();
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    weight
                        * (-(if i == j { 1. } else { 0. })
                            + 2. * k[i] * k[j] / k2
                            + k[i] * k[j] / (2. * omega * omega))
                })
            })
        }
    }

    /// The strain derivative of `sum_P Re(x_P | L y_P)` of the long-range map `L`, at fixed
    /// density values, weights and offsets from the owner atom. `second` restricts the points (and
    /// weights them) of the `y` sums, for a density invariant under a group.
    pub(super) fn long_virial(
        &self,
        grid: &PeriodicGrid<R>,
        set: &Set<R>,
        x: (&DMatrix<R>, Option<&DMatrix<R>>),
        y: (&DMatrix<R>, Option<&DMatrix<R>>),
        second: Option<&[R]>,
    ) -> Tensor<R> {
        let mut out = [[R::ZERO; 3]; 3];
        let Some(omega) = self.omega else {
            return out;
        };
        let both = if x.1.is_none() { 2. } else { 1. };
        if set.k.is_empty() {
            return out;
        }
        let of_y = |h: usize| second.map_or(R::ONE, |w| w[h]);
        let offset = |h: usize, j: usize| {
            let centre = grid.rules[grid.owner[h] as usize].center;
            R::constant(grid.points[h][j] - centre[j])
        };
        let px = self.long_coefficients(grid, set, x, |_| R::ONE);
        let py = self.long_coefficients(grid, set, y, |_| R::ONE);
        // The `y` sums the derivative terms take, weighted as asked.
        let qy = self.long_coefficients(grid, set, y, of_y);
        let xo: Vec<_> = (0..3)
            .map(|j| self.long_coefficients(grid, set, x, |h| offset(h, j) * of_y(h)))
            .collect();
        let yo: Vec<_> = (0..3)
            .map(|j| self.long_coefficients(grid, set, y, |h| offset(h, j) * of_y(h)))
            .collect();
        let rows = x.0.nrows();
        for (ig, k) in set.k.iter().enumerate() {
            let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            let change = self.long_strain(*k, k2, omega, both);
            for b in 0..rows {
                let at = (b, ig);
                let product = px.0[at] * qy.0[at] + px.1[at] * qy.1[at];
                for i in 0..3 {
                    for j in 0..3 {
                        // Im(conj Px Py^o) + Im(conj Py Px^o).
                        let cross = px.0[at] * yo[j].1[at] - px.1[at] * yo[j].0[at]
                            + py.0[at] * xo[j].1[at]
                            - py.1[at] * xo[j].0[at];
                        out[i][j] += R::constant(change[i][j]) * product
                            - set.weight[ig] * R::constant(k[i]) * cross;
                    }
                }
            }
        }
        out
    }
}
