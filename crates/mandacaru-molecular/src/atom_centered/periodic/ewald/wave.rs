//! The Hartree map of the crystal for densities with a Bloch phase. A pair density of two Bloch
//! functions at different k-points, `conj(psi_k') psi_k = e^{i q.r} u(r)` with `q = k - k'` and `u`
//! periodic, is the density the lattice map of [`super::batch`] cannot take: its image atoms carry
//! the phase `e^{i q.T}` and its reciprocal sum runs over `K = G + q`. Both change only the
//! last steps of the map: the moments and radial solves of the atom-centered expansion are those
//! of the real and imaginary parts, the images of the local remainder are summed with their
//! phase, and the Gaussian model is summed over `K` (all of them: the density is complex, so
//! there is no half space, and `K = 0` never occurs for a wave vector off the reciprocal
//! lattice, so no mean is removed). The map is complex-linear, and its adjoint (weighted by the
//! points) is the conjugate transpose of each step.
use super::super::grid::PeriodicGrid;
use super::{
    batch::{axpy, orders, BLOCK, SPLIT},
    gamma_half, table, Electrostatics, ALPHA, GCUT,
};
use crate::atom_centered::{
    angular::{count, harmonics},
    hartree::{place_in, Place},
};
use mandacaru_math::{gemm::real_product, smearing::Erfc, Result, SpillBuffer};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::f64::consts::PI;

const WAVE_GEO_RAM_CAP: usize = 64 << 20;
const WAVE_GEO_DISK_CAP: usize = 2usize << 30;

enum WaveYlmStore<R: GridReal> {
    Ram(Vec<R>),
    Spill(SpillBuffer<R>),
}

impl<R: GridReal> WaveYlmStore<R> {
    fn read_entry<'a>(&'a self, idx: usize, nlm: usize, scratch: &'a mut [R]) -> &'a [R] {
        let start = idx * nlm;
        match self {
            Self::Ram(v) => &v[start..start + nlm],
            Self::Spill(buf) => {
                if let Some(s) = buf.resident() {
                    &s[start..start + nlm]
                } else {
                    let _ = buf.read_range_into(start, scratch);
                    scratch
                }
            }
        }
    }
}

/// Geometry-only near-image `(atom, Place, Y_lm)` cache shared by `hartree_wave` and
/// `adjoint_wave` across all wave vectors `q`, batches, and SCF/response iterations.
pub(super) struct WaveNearGeo<R: GridReal> {
    nlm: usize,
    offsets: Vec<usize>,
    atoms: Vec<u32>,
    places: Vec<Place<R>>,
    /// Per-atom list of `(grid_point, near_pos_in_point, flat_entry_idx)` for fast `adjoint_wave`.
    atom_entries: Vec<Vec<(u32, u32, u32)>>,
    ylm: WaveYlmStore<R>,
}

/// The reciprocal vectors `K = G + q`, the model coefficients and the phases of one wave vector.
pub struct Wave<R> {
    /// `q` in the basis of the reciprocal lattice.
    pub fraction: [f64; 3],
    /// `(G, K)` of every kept vector.
    pub(super) kvec: Vec<([i32; 3], [f64; 3])>,
    reach: [i32; 3],
    /// Per `K` and model `lm`: the Gaussian-model coefficient times the real harmonic of `K`.
    pub(super) model: Vec<R>,
    /// Per `K` and atom: `(cos, sin)` of `-K.center`.
    pub(super) phase: Vec<(R, R)>,
    /// Per point and nearby atom (the order of the lists of the map): `(cos, sin)` of `q.T`.
    pub(super) near_phase: Vec<Vec<(R, R)>>,
    /// `(cos, sin)` of `q.r` at every point.
    point_phase: Vec<(R, R)>,
    /// `q` and `-q` differ by a reciprocal vector and `kvec` holds one of each pair `K`, `-K`:
    /// the map is then real (the real and the imaginary part of a density never mix), and its
    /// reciprocal sums are `2 Re` over the kept vectors, one real density at a time.
    pub(super) paired: bool,
}

impl<R: GridReal + Erfc> Wave<R> {
    /// The number of reciprocal vectors.
    pub fn len(&self) -> usize {
        self.kvec.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kvec.is_empty()
    }
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// Lazily builds or returns the geometry-only near-image cache for `hartree_wave` /
    /// `adjoint_wave` (stays in RAM up to 64 MiB, spills to RAII scratch disk up to 2 GiB when a
    /// `Context` is attached).
    fn wave_near_geo(&self, grid: &PeriodicGrid<R>) -> Option<&WaveNearGeo<R>> {
        self.wave_near
            .get_or_init(|| {
                let near = self.near_all(grid);
                let n = near.len();
                let nlm = count(self.lmax);
                let atoms_n = grid.rules.len();
                let mut offsets = Vec::with_capacity(n + 1);
                let mut total = 0usize;
                for row in near {
                    offsets.push(total);
                    total = total.saturating_add(row.len());
                }
                offsets.push(total);
                let ylm_len = total.saturating_mul(nlm);
                let ylm_bytes = ylm_len.saturating_mul(std::mem::size_of::<R>());
                let limit = if self.ctx.get().is_some() {
                    WAVE_GEO_DISK_CAP
                } else {
                    WAVE_GEO_RAM_CAP
                };
                if ylm_bytes > limit {
                    return None;
                }
                let mut atoms = Vec::with_capacity(total);
                let mut places = Vec::with_capacity(total);
                let mut atom_entries: Vec<Vec<(u32, u32, u32)>> = vec![vec![]; atoms_n];
                for (g, row) in near.iter().enumerate() {
                    let base = offsets[g];
                    for (e, &(a, delta)) in row.iter().enumerate() {
                        let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                            .sqrt();
                        atoms.push(a);
                        places.push(place_in(&grid.rules[a as usize].radial.r, R::constant(d)));
                        atom_entries[a as usize].push((g as u32, e as u32, (base + e) as u32));
                    }
                }
                let lmax = self.lmax;
                let ylm = if let Some(ctx) = self.ctx.get() {
                    let mut writer =
                        SpillBuffer::<R>::create_empty_with_ram_cap(ctx, ylm_len, WAVE_GEO_RAM_CAP)
                            .ok()?;
                    const PT_BATCH: usize = 512;
                    for start_g in (0..n).step_by(PT_BATCH) {
                        let end_g = (start_g + PT_BATCH).min(n);
                        let batch_start = offsets[start_g];
                        let batch_entries = offsets[end_g] - batch_start;
                        if batch_entries == 0 {
                            continue;
                        }
                        let mut buf = vec![R::ZERO; batch_entries * nlm];
                        buf.par_chunks_mut(nlm)
                            .enumerate()
                            .for_each(|(loc, y_dst)| {
                                // Map local entry index back to `(g, e)` via binary search in `offsets`.
                                let entry = batch_start + loc;
                                let g = match offsets[start_g..=end_g].binary_search(&entry) {
                                    Ok(mut idx) => {
                                        while start_g + idx + 1 < end_g
                                            && offsets[start_g + idx + 1] == entry
                                        {
                                            idx += 1;
                                        }
                                        start_g + idx
                                    }
                                    Err(idx) => start_g + idx - 1,
                                };
                                let e = entry - offsets[g];
                                let delta = near[g][e].1;
                                let d = (delta[0] * delta[0]
                                    + delta[1] * delta[1]
                                    + delta[2] * delta[2])
                                    .sqrt();
                                let u = if d > 0. {
                                    delta.map(|v| R::constant(v / d))
                                } else {
                                    [R::ZERO, R::ZERO, R::ONE]
                                };
                                harmonics(lmax, u, y_dst);
                            });
                        writer.write_range(batch_start * nlm, &buf).ok()?;
                    }
                    WaveYlmStore::Spill(writer.finish().ok()?)
                } else {
                    let mut all = vec![R::ZERO; ylm_len];
                    all.par_chunks_mut(nlm)
                        .enumerate()
                        .for_each(|(entry, y_dst)| {
                            let g = match offsets.binary_search(&entry) {
                                Ok(mut idx) => {
                                    while idx + 1 < n && offsets[idx + 1] == entry {
                                        idx += 1;
                                    }
                                    idx
                                }
                                Err(idx) => idx - 1,
                            };
                            let e = entry - offsets[g];
                            let delta = near[g][e].1;
                            let d =
                                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                                    .sqrt();
                            let u = if d > 0. {
                                delta.map(|v| R::constant(v / d))
                            } else {
                                [R::ZERO, R::ZERO, R::ONE]
                            };
                            harmonics(lmax, u, y_dst);
                        });
                    WaveYlmStore::Ram(all)
                };
                Some(WaveNearGeo {
                    nlm,
                    offsets,
                    atoms,
                    places,
                    atom_entries,
                    ylm,
                })
            })
            .as_ref()
    }

    /// The data of the map for the wave vector `fraction` (in the basis of the reciprocal lattice).
    pub fn wave(&self, grid: &PeriodicGrid<R>, fraction: [f64; 3]) -> Wave<R> {
        self.wave_of(grid, fraction, false)
    }

    /// [`Self::wave`] over half of the reciprocal vectors when `2q` is a reciprocal vector.
    pub(in crate::atom_centered::periodic) fn wave_paired(
        &self,
        grid: &PeriodicGrid<R>,
        fraction: [f64; 3],
    ) -> Wave<R> {
        self.wave_of(grid, fraction, true)
    }

    fn wave_of(&self, grid: &PeriodicGrid<R>, fraction: [f64; 3], pair: bool) -> Wave<R> {
        let cell = &self.cell;
        let paired = pair
            && fraction
                .iter()
                .all(|f| (2. * f - (2. * f).round()).abs() < 1e-9);
        // `-(G + q) = G' + q` with `G' = -G - 2q`: of each pair the larger index is kept.
        let twice: [i32; 3] = std::array::from_fn(|i| (2. * fraction[i]).round() as i32);
        let q: [f64; 3] = std::array::from_fn(|k| (0..3).map(|i| fraction[i] * cell.b[i][k]).sum());
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let bound = GCUT.sqrt() + qn;
        let half = cell.half_space(bound * bound);
        let mut reach = [0i32; 3];
        for (n, _) in &half {
            for i in 0..3 {
                reach[i] = reach[i].max(n[i].abs());
            }
        }
        let (lmax, nmodel) = (self.lmax, count(self.lmodel));
        let nlm = count(lmax);
        let atoms = grid.rules.len();
        let mut list: Vec<([i32; 3], [f64; 3])> = vec![];
        let mut push = |n: [i32; 3]| {
            let g: [f64; 3] =
                std::array::from_fn(|k| (0..3).map(|i| n[i] as f64 * cell.b[i][k]).sum());
            let k: [f64; 3] = std::array::from_fn(|i| g[i] + q[i]);
            let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            let partner: [i32; 3] = std::array::from_fn(|i| -n[i] - twice[i]);
            if k2 > 1e-12 && k2 <= GCUT && !(paired && partner > n) {
                list.push((n, k));
            }
        };
        push([0, 0, 0]);
        for (n, _) in &half {
            push(*n);
            push([-n[0], -n[1], -n[2]]);
        }
        let mut y = vec![0.; nlm];
        let mut model = Vec::with_capacity(list.len() * nmodel);
        let mut phase = Vec::with_capacity(list.len() * atoms);
        for (_, k) in &list {
            let norm = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
            harmonics(lmax, k.map(|v| v / norm), &mut y);
            // One value for every `lm`: the truncated kernel of a chain or a layer is a
            // quadrature.
            let kernel = cell.kernel_factor(*k, norm * norm, None);
            for lm in 0..nmodel {
                let l = (lm as f64).sqrt().floor() as usize;
                model.push(R::constant(
                    4. * PI * PI.sqrt() / (2f64.powi(l as i32 + 1) * gamma_half(l))
                        * y[lm]
                        * norm.powi(l as i32)
                        * (-norm * norm / (4. * ALPHA)).exp()
                        * 4.
                        * PI
                        * kernel
                        / (cell.volume * norm * norm),
                ));
            }
            for rule in &grid.rules {
                let c = rule.center;
                let angle = -(k[0] * c[0] + k[1] * c[1] + k[2] * c[2]);
                phase.push((R::constant(angle.cos()), R::constant(angle.sin())));
            }
        }
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let near_phase: Vec<Vec<(R, R)>> = grid
            .points
            .par_iter()
            .map(|p| {
                let mut out = vec![];
                for rule in grid.rules.iter() {
                    let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                    for t in cell.translations_around(delta, rule.reach) {
                        let angle = dot(q, t.vector);
                        out.push((R::constant(angle.cos()), R::constant(angle.sin())));
                    }
                }
                out
            })
            .collect();
        let point_phase = grid
            .points
            .iter()
            .map(|p| {
                let angle = dot(q, *p);
                (R::constant(angle.cos()), R::constant(angle.sin()))
            })
            .collect();
        Wave {
            fraction,
            kvec: list,
            reach,
            model,
            phase,
            near_phase,
            point_phase,
            paired,
        }
    }

    /// `(cos, sin)` of `K . r` of every reciprocal vector (rows) at the points `first..first +
    /// width` (columns).
    pub(super) fn wave_phases(
        &self,
        wave: &Wave<R>,
        first: usize,
        width: usize,
    ) -> (DMatrix<R>, DMatrix<R>) {
        let ng = wave.kvec.len();
        let mut c = DMatrix::<R>::zeros(ng, width);
        let mut s = DMatrix::<R>::zeros(ng, width);
        c.as_mut_slice()
            .par_chunks_mut(ng)
            .zip(s.as_mut_slice().par_chunks_mut(ng))
            .enumerate()
            .for_each(|(i, (cc, ss))| {
                let f = self.fractional[first + i];
                let tables: [Vec<(f64, f64)>; 3] =
                    std::array::from_fn(|k| table(f[k], wave.reach[k]));
                let (cq, sq) = wave.point_phase[first + i];
                for (ig, (m, _)) in wave.kvec.iter().enumerate() {
                    let (c0, s0) = tables[0][(m[0] + wave.reach[0]) as usize];
                    let (c1, s1) = tables[1][(m[1] + wave.reach[1]) as usize];
                    let (c2, s2) = tables[2][(m[2] + wave.reach[2]) as usize];
                    let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
                    let (cg, sg) = (
                        R::constant(c01 * c2 - s01 * s2),
                        R::constant(c01 * s2 + s01 * c2),
                    );
                    cc[ig] = cg * cq - sg * sq;
                    ss[ig] = cg * sq + sg * cq;
                }
            });
        (c, s)
    }

    /// The Hartree potentials of the complex densities `rho = (re, im)` (rows of `densities x
    /// points`) with the Bloch phase of `wave`: `(re, im)` of the potentials.
    pub fn hartree_wave(
        &self,
        grid: &PeriodicGrid<R>,
        wave: &Wave<R>,
        rho: (&DMatrix<R>, &DMatrix<R>),
    ) -> Result<(DMatrix<R>, DMatrix<R>)> {
        let (re, im) = rho;
        let (np, n) = re.shape();
        let near = self.near_all(grid);
        let wave_geo = self.wave_near_geo(grid);
        let (lmax, ng) = (self.lmax, wave.kvec.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let l_of = orders(nlm);
        let mut out = (DMatrix::<R>::zeros(np, n), DMatrix::<R>::zeros(np, n));
        let batch = self.batch_of(n, 2 * np).div_ceil(2).max(1);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let nb2 = 2 * nb;
            let solved: Vec<_> = (0..nb2)
                .into_par_iter()
                .map(|b| {
                    let row: Vec<R> = if b < nb {
                        re.row(p0 + b).iter().copied().collect()
                    } else {
                        im.row(p0 + b - nb).iter().copied().collect()
                    };
                    self.atom_potentials(grid, &row)
                })
                .collect();
            let nodes = &solved[0].1;
            // The radial potentials of the real parts (rows `0..nb`) then the imaginary parts.
            let mut pot: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nlm * r.radial.len() * nb2])
                .collect();
            for (b, (potential, _, _, _)) in solved.iter().enumerate() {
                for (a, row) in potential.iter().enumerate() {
                    for (k, v) in row.iter().enumerate() {
                        pot[a][k * nb2 + b] = *v;
                    }
                }
            }
            // The reciprocal coefficients of the model of every density: of the complex
            // densities, or (paired) of their real and imaginary rows one by one.
            let sets = if wave.paired { nb2 } else { nb };
            let mut cr = DMatrix::<R>::zeros(sets, ng);
            let mut ci = DMatrix::<R>::zeros(sets, ng);
            for b in 0..sets {
                let mre = &solved[b].2;
                let mim = (!wave.paired).then(|| &solved[nb + b].2);
                for ig in 0..ng {
                    let mut sum = (R::ZERO, R::ZERO);
                    for a in 0..atoms {
                        let (pc, ps) = wave.phase[ig * atoms + a];
                        let (mut xr, mut xi) = (R::ZERO, R::ZERO);
                        for lm in 0..nmodel {
                            let m = wave.model[ig * nmodel + lm];
                            let (qr, qi) = (mre[a][lm], mim.map_or(R::ZERO, |v| v[a][lm]));
                            // (-i)^l times the moment.
                            let (zr, zi) = match l_of[lm] % 4 {
                                0 => (qr, qi),
                                1 => (qi, -qr),
                                2 => (-qr, -qi),
                                _ => (-qi, qr),
                            };
                            xr += m * zr;
                            xi += m * zi;
                        }
                        sum.0 += xr * pc - xi * ps;
                        sum.1 += xr * ps + xi * pc;
                    }
                    cr[(b, ig)] = sum.0;
                    ci[(b, ig)] = sum.1;
                }
            }
            for first in (0..n).step_by(BLOCK) {
                let width = BLOCK.min(n - first);
                let (ec, es) = self.wave_phases(wave, first, width);
                let mut rr = real_product(&cr, &ec) - real_product(&ci, &es);
                let ri = if wave.paired {
                    rr *= R::constant(2.);
                    rr.rows(nb, nb).into_owned()
                } else {
                    real_product(&cr, &es) + real_product(&ci, &ec)
                };
                let values: Vec<Vec<R>> = (0..width)
                    .into_par_iter()
                    .map_init(
                        || (vec![R::ZERO; nlm], vec![R::ZERO; nb2]),
                        |(y_buf, tmp), i| {
                            let g = first + i;
                            let mut acc = vec![R::ZERO; nb2];
                            if let Some(geo) = wave_geo {
                                let start = geo.offsets[g];
                                let end = geo.offsets[g + 1];
                                for entry in start..end {
                                    let e = entry - start;
                                    let (pc, ps) = wave.near_phase[g][e];
                                    let a = geo.atoms[entry] as usize;
                                    let nr = grid.rules[a].radial.len();
                                    let y = geo.ylm.read_entry(entry, geo.nlm, y_buf);
                                    let rows = &pot[a];
                                    tmp.fill(R::ZERO);
                                    match &geo.places[entry] {
                                        Place::Inside(ratio) => {
                                            for lm in 0..nlm {
                                                let base = lm * nr * nb2;
                                                axpy(
                                                    tmp,
                                                    y[lm] * ratio.powi(l_of[lm]),
                                                    &rows[base..base + nb2],
                                                );
                                            }
                                        }
                                        Place::Outside(ratio) => {
                                            for lm in 0..nlm {
                                                let base = (lm * nr + nr - 1) * nb2;
                                                axpy(
                                                    tmp,
                                                    y[lm] * ratio.powi(l_of[lm] + 1),
                                                    &rows[base..base + nb2],
                                                );
                                            }
                                        }
                                        Place::Between(k0, c) => {
                                            for lm in 0..nlm {
                                                let base = (lm * nr + *k0) * nb2;
                                                for (j, cj) in c.iter().enumerate() {
                                                    let at = base + j * nb2;
                                                    axpy(tmp, y[lm] * *cj, &rows[at..at + nb2]);
                                                }
                                            }
                                        }
                                    }
                                    for b in 0..nb {
                                        let (x, z) = (tmp[b], tmp[nb + b]);
                                        acc[b] += pc * x - ps * z;
                                        acc[nb + b] += ps * x + pc * z;
                                    }
                                }
                            } else {
                                for (e, &(a, delta)) in near[g].iter().enumerate() {
                                    let (pc, ps) = wave.near_phase[g][e];
                                    let a = a as usize;
                                    let rule = &grid.rules[a];
                                    let nr = rule.radial.len();
                                    let d = (delta[0] * delta[0]
                                        + delta[1] * delta[1]
                                        + delta[2] * delta[2])
                                        .sqrt();
                                    let u = if d > 0. {
                                        delta.map(|v| R::constant(v / d))
                                    } else {
                                        [R::ZERO, R::ZERO, R::ONE]
                                    };
                                    harmonics(lmax, u, y_buf);
                                    let rows = &pot[a];
                                    tmp.fill(R::ZERO);
                                    match place_in(&nodes[a], R::constant(d)) {
                                        Place::Inside(ratio) => {
                                            for lm in 0..nlm {
                                                let base = lm * nr * nb2;
                                                axpy(
                                                    tmp,
                                                    y_buf[lm] * ratio.powi(l_of[lm]),
                                                    &rows[base..base + nb2],
                                                );
                                            }
                                        }
                                        Place::Outside(ratio) => {
                                            for lm in 0..nlm {
                                                let base = (lm * nr + nr - 1) * nb2;
                                                axpy(
                                                    tmp,
                                                    y_buf[lm] * ratio.powi(l_of[lm] + 1),
                                                    &rows[base..base + nb2],
                                                );
                                            }
                                        }
                                        Place::Between(k0, c) => {
                                            for lm in 0..nlm {
                                                let base = (lm * nr + k0) * nb2;
                                                for (j, cj) in c.iter().enumerate() {
                                                    let at = base + j * nb2;
                                                    axpy(tmp, y_buf[lm] * *cj, &rows[at..at + nb2]);
                                                }
                                            }
                                        }
                                    }
                                    for b in 0..nb {
                                        let (x, z) = (tmp[b], tmp[nb + b]);
                                        acc[b] += pc * x - ps * z;
                                        acc[nb + b] += ps * x + pc * z;
                                    }
                                }
                            }
                            acc
                        },
                    )
                    .collect();
                for (i, acc) in values.iter().enumerate() {
                    for b in 0..nb {
                        out.0[(p0 + b, first + i)] = acc[b] + rr[(b, i)];
                        out.1[(p0 + b, first + i)] = acc[nb + b] + ri[(b, i)];
                    }
                }
            }
        }
        self.remove_long(grid, wave, rho, &mut out);
        Ok(out)
    }

    /// The adjoint (weighted by the points) of [`Self::hartree_wave`] of the complex densities
    /// `rho = (re, im)`: the conjugate transpose of every step.
    pub fn adjoint_wave(
        &self,
        grid: &PeriodicGrid<R>,
        wave: &Wave<R>,
        rho: (&DMatrix<R>, &DMatrix<R>),
    ) -> Result<(DMatrix<R>, DMatrix<R>)> {
        let (re, im) = rho;
        let (np, n) = re.shape();
        let near = self.near_all(grid);
        let wave_geo = self.wave_near_geo(grid);
        let (lmax, ng) = (self.lmax, wave.kvec.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let l_of = orders(nlm);
        let (nodes, ops, ylm) = self.adjoint_operators(grid);
        let mut out = (DMatrix::<R>::zeros(np, n), DMatrix::<R>::zeros(np, n));
        let batch = self.batch_of(n, 2 * np).div_ceil(2).max(1);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let nb2 = 2 * nb;
            let wr = DMatrix::<R>::from_fn(nb, n, |b, g| grid.weight[g] * re[(p0 + b, g)]);
            let wi = DMatrix::<R>::from_fn(nb, n, |b, g| grid.weight[g] * im[(p0 + b, g)]);
            // The real-space sums over the images, with the conjugate phase: one task per atom
            // and block of harmonics, over the points in order.
            let mut tasks = vec![];
            for a in 0..atoms {
                for lo in (0..nlm).step_by(SPLIT) {
                    tasks.push((a, lo, (lo + SPLIT).min(nlm)));
                }
            }
            let pieces: Vec<Vec<R>> = tasks
                .par_iter()
                .map(|&(a, lo, hi)| {
                    let rule = &grid.rules[a];
                    let nr = rule.radial.len();
                    let mut t = vec![R::ZERO; (hi - lo) * nr * nb2];
                    let mut y_buf = vec![R::ZERO; nlm];
                    let mut wt = vec![R::ZERO; nb2];
                    if let Some(geo) = wave_geo {
                        for &(g_u, e_u, entry_u) in &geo.atom_entries[a] {
                            let (g, e, entry) = (g_u as usize, e_u as usize, entry_u as usize);
                            let (vr, vi) = (wr.column(g), wi.column(g));
                            let (pc, ps) = wave.near_phase[g][e];
                            for b in 0..nb {
                                wt[b] = pc * vr[b] + ps * vi[b];
                                wt[nb + b] = pc * vi[b] - ps * vr[b];
                            }
                            let y = geo.ylm.read_entry(entry, geo.nlm, &mut y_buf);
                            match &geo.places[entry] {
                                Place::Inside(ratio) => {
                                    for lm in lo..hi {
                                        let base = (lm - lo) * nr * nb2;
                                        axpy(
                                            &mut t[base..base + nb2],
                                            y[lm] * ratio.powi(l_of[lm]),
                                            &wt,
                                        );
                                    }
                                }
                                Place::Outside(ratio) => {
                                    for lm in lo..hi {
                                        let base = ((lm - lo) * nr + nr - 1) * nb2;
                                        axpy(
                                            &mut t[base..base + nb2],
                                            y[lm] * ratio.powi(l_of[lm] + 1),
                                            &wt,
                                        );
                                    }
                                }
                                Place::Between(k0, c) => {
                                    for lm in lo..hi {
                                        let base = ((lm - lo) * nr + *k0) * nb2;
                                        for (j, cj) in c.iter().enumerate() {
                                            let at = base + j * nb2;
                                            axpy(&mut t[at..at + nb2], y[lm] * *cj, &wt);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for g in 0..n {
                            let (vr, vi) = (wr.column(g), wi.column(g));
                            for (e, &(atom, delta)) in near[g].iter().enumerate() {
                                if atom as usize != a {
                                    continue;
                                }
                                let (pc, ps) = wave.near_phase[g][e];
                                for b in 0..nb {
                                    wt[b] = pc * vr[b] + ps * vi[b];
                                    wt[nb + b] = pc * vi[b] - ps * vr[b];
                                }
                                let d = (delta[0] * delta[0]
                                    + delta[1] * delta[1]
                                    + delta[2] * delta[2])
                                    .sqrt();
                                let u = if d > 0. {
                                    delta.map(|v| R::constant(v / d))
                                } else {
                                    [R::ZERO, R::ZERO, R::ONE]
                                };
                                harmonics(lmax, u, &mut y_buf);
                                match place_in(&nodes[a], R::constant(d)) {
                                    Place::Inside(ratio) => {
                                        for lm in lo..hi {
                                            let base = (lm - lo) * nr * nb2;
                                            axpy(
                                                &mut t[base..base + nb2],
                                                y_buf[lm] * ratio.powi(l_of[lm]),
                                                &wt,
                                            );
                                        }
                                    }
                                    Place::Outside(ratio) => {
                                        for lm in lo..hi {
                                            let base = ((lm - lo) * nr + nr - 1) * nb2;
                                            axpy(
                                                &mut t[base..base + nb2],
                                                y_buf[lm] * ratio.powi(l_of[lm] + 1),
                                                &wt,
                                            );
                                        }
                                    }
                                    Place::Between(k0, c) => {
                                        for lm in lo..hi {
                                            let base = ((lm - lo) * nr + k0) * nb2;
                                            for (j, cj) in c.iter().enumerate() {
                                                let at = base + j * nb2;
                                                axpy(&mut t[at..at + nb2], y_buf[lm] * *cj, &wt);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    t
                })
                .collect();
            let mut t: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nlm * r.radial.len() * nb2])
                .collect();
            for (&(a, lo, _), piece) in tasks.iter().zip(&pieces) {
                let nr = grid.rules[a].radial.len();
                t[a][lo * nr * nb2..lo * nr * nb2 + piece.len()].copy_from_slice(piece);
            }
            // The transposed reciprocal sums `sum_g w e^{-iK.r} v`.
            let sets = if wave.paired { nb2 } else { nb };
            let mut rcr = DMatrix::<R>::zeros(sets, ng);
            let mut rci = DMatrix::<R>::zeros(sets, ng);
            for first in (0..n).step_by(BLOCK) {
                let width = BLOCK.min(n - first);
                let (ec, es) = self.wave_phases(wave, first, width);
                let (ect, est) = (ec.transpose(), es.transpose());
                let vr = wr.columns(first, width).into_owned();
                let vi = wi.columns(first, width).into_owned();
                if wave.paired {
                    // The real rows then the imaginary rows, each a real density.
                    let v = DMatrix::<R>::from_fn(nb2, width, |b, i| {
                        if b < nb {
                            vr[(b, i)]
                        } else {
                            vi[(b - nb, i)]
                        }
                    });
                    rcr += real_product(&v, &ect);
                    rci -= real_product(&v, &est);
                } else {
                    rcr += real_product(&vr, &ect) + real_product(&vi, &est);
                    rci += real_product(&vi, &ect) - real_product(&vr, &est);
                }
            }
            // The moments' adjoint from the reciprocal sum, per density (real rows, then
            // imaginary rows).
            let qbar: Vec<Vec<Vec<R>>> = (0..nb2)
                .into_par_iter()
                .map(|bb| {
                    let (b, imaginary) = if wave.paired || bb < nb {
                        (bb, false)
                    } else {
                        (bb - nb, true)
                    };
                    let both = R::constant(if wave.paired { 2. } else { 1. });
                    let mut q = vec![vec![R::ZERO; nmodel]; atoms];
                    for ig in 0..ng {
                        for a in 0..atoms {
                            let (pc, ps) = wave.phase[ig * atoms + a];
                            for lm in 0..nmodel {
                                let (zr, zi): (f64, f64) = match l_of[lm] % 4 {
                                    0 => (1., 0.),
                                    1 => (0., -1.),
                                    2 => (-1., 0.),
                                    _ => (0., 1.),
                                };
                                let (zr, zi) = (R::constant(zr), R::constant(zi));
                                // z times the atom phase, conjugated.
                                let zpr = zr * pc - zi * ps;
                                let zpi = zr * ps + zi * pc;
                                let m = both * wave.model[ig * nmodel + lm];
                                let (xr, xi) = (rcr[(b, ig)], rci[(b, ig)]);
                                q[a][lm] += m * if imaginary {
                                    zpr * xi - zpi * xr
                                } else {
                                    zpr * xr + zpi * xi
                                };
                            }
                        }
                    }
                    q
                })
                .collect();
            let values = self.adjoint_finish(grid, (ops, &ylm), t, &qbar, None, nb2);
            for (g, v) in values.iter().enumerate() {
                for b in 0..nb {
                    out.0[(p0 + b, g)] = v[b];
                    out.1[(p0 + b, g)] = v[nb + b];
                }
            }
        }
        self.remove_long(grid, wave, rho, &mut out);
        Ok(out)
    }

    /// Subtracts the long-range potentials of the complex densities `rho` from `out` (the map and
    /// its adjoint alike: it is its own).
    fn remove_long(
        &self,
        grid: &PeriodicGrid<R>,
        wave: &Wave<R>,
        (re, im): (&DMatrix<R>, &DMatrix<R>),
        out: &mut (DMatrix<R>, DMatrix<R>),
    ) {
        if let Some(set) = self.long_set(Some(wave.fraction)) {
            let (vr, vi) = self.long_potential(grid, &set, (re, Some(im)));
            out.0 -= vr;
            out.1 -= vi;
        }
    }

    /// The mean of the map and its adjoint (the potential of the exact route) of the complex
    /// densities `rho`.
    pub fn mean_wave(
        &self,
        grid: &PeriodicGrid<R>,
        wave: &Wave<R>,
        rho: (&DMatrix<R>, &DMatrix<R>),
    ) -> Result<(DMatrix<R>, DMatrix<R>)> {
        let (vr, vi) = self.hartree_wave(grid, wave, rho)?;
        let (ur, ui) = self.adjoint_wave(grid, wave, rho)?;
        let half = R::constant(0.5);
        Ok(((vr + ur) * half, (vi + ui) * half))
    }
}
