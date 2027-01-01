//! The geometry-only part of the Hartree map, kept for a run that applies the map many times at
//! one geometry (the real-time propagation of a crystal: two Fock builds per step, every build a
//! map and its adjoint of a density that changes).
//!
//! In the map of one density, each grid point sums over the lattice images of every atom within
//! reach: the real harmonics of the direction, the radial interpolation weights of the distance
//! and the powers of the distance ratio outside the radial range. None of that depends on the
//! density. Here it is formed once. The images inside the first radial node and beyond the last
//! one, which are most of them, collapse to one number per `(point, atom, lm)` (their
//! `sum y_lm ratio^l` and `sum y_lm ratio^(l+1)`); an image between nodes keeps its harmonics and
//! its six interpolation weights; the plane-wave tables of every point are kept too. The map and
//! its adjoint then read these tables instead of recomputing them. A density's result is that of
//! [`Electrostatics::hartree`] and [`Electrostatics::hartree_adjoint`] up to the rounding of the
//! changed summation order; the self-consistent field never turns the cache on, so its arithmetic
//! is untouched. A grid whose tables would not fit [`BUDGET`] keeps the uncached map.
use super::super::grid::PeriodicGrid;
use super::{table, Electrostatics};
use crate::atom_centered::{
    angular::{count, harmonics},
    hartree::{place_in, Place},
};
use mandacaru_math::{smearing::Erfc, SpillBuffer};
use mandacaru_models::grid_xc::GridReal;
use rayon::prelude::*;
use std::sync::atomic::Ordering;

/// Fallback RAM cap when no [`mandacaru_math::Context`] is attached to spill large tables to disk.
const BUDGET: usize = 768 << 20;
/// Fallback RAM cap for the irreducible-wedge cache when no `Context` is attached.
const IRR_BUDGET: usize = 128 << 20;
/// Maximum total disk-spillable `harmonic` size per `Images` table (4 GiB) to prevent runaway
/// scratch usage on gigantic supercells.
const MAX_SPILL_BYTES: usize = 4 << 30;
/// Distance (Bohr) within which irreducible-wedge `Between` entries are cached in `Images::harmonic`
/// when no `Context` is attached; with `Context` attached, `SpillBuffer` spills cleanly to disk.
const IRR_CACHE_RADIUS: f64 = 9.5;

/// An image between two radial nodes: its atom, the first of the six nodes of its interpolation
/// and their weights. Its harmonics are in [`Images::harmonic`].
pub(super) struct Between<R> {
    atom: u32,
    first: u32,
    weights: [R; 6],
}

pub(super) struct Images<R: GridReal> {
    nlm: usize,
    atoms: usize,
    /// `[(point * atoms + atom) * nlm + lm]`: `sum y_lm (d / r_0)^l` over the images of the atom
    /// inside the first node, and `sum y_lm (r_n / d)^(l+1)` over those beyond the last.
    inside: Vec<R>,
    outside: Vec<R>,
    /// The cached images between nodes of point `i` are `between[start[i]..start[i + 1]]`, with
    /// their harmonics in `harmonic[e * nlm..]`.
    start: Vec<usize>,
    between: Vec<Between<R>>,
    /// Real spherical harmonics for every `between` entry (`between.len() * nlm`), kept in RAM
    /// when small or automatically spilled to a temporary RAII scratch file via [`SpillBuffer`].
    harmonic: HarmonicStore<R>,
    /// Uncached far images (`d > cache_radius`) for point `i`: `far[far_start[i]..far_start[i + 1]]`.
    far_start: Vec<usize>,
    far: Vec<(u32, [f64; 3])>,
    /// The plane-wave tables of every point (`stride` pairs each, the three coordinates after one
    /// another), as the reciprocal sums of the float32 route read them; float64 transforms and
    /// keeps none (`stride` is zero).
    stride: usize,
    waves: Vec<(R, R)>,
}

enum HarmonicStore<R: GridReal> {
    Plain(Vec<R>),
    Spill(SpillBuffer<R>),
}

impl<R: GridReal> HarmonicStore<R> {
    #[inline]
    fn resident(&self) -> Option<&[R]> {
        match self {
            Self::Plain(v) => Some(v),
            Self::Spill(s) => s.resident(),
        }
    }

    #[inline]
    fn read_range_into(&self, start: usize, out: &mut [R]) {
        match self {
            Self::Plain(v) => out.copy_from_slice(&v[start..start + out.len()]),
            Self::Spill(s) => {
                let _ = s.read_range_into(start, out);
            }
        }
    }
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// Keep the geometry-only tables of the map from the next application on (a run that applies
    /// the map many times at one geometry asks for it; the tables are built at first use, spilling
    /// large harmonic tables to temporary disk when a [`mandacaru_math::Context`] is attached).
    pub fn cache_images(&self) {
        self.cached.store(true, Ordering::Relaxed);
    }

    /// The full-grid tables, built when requested or when a [`mandacaru_math::Context`] is
    /// attached (so large P1/slab/MD crystals spill `harmonic` cleanly to temporary disk).
    pub(super) fn images(&self, grid: &PeriodicGrid<R>) -> Option<&Images<R>> {
        if !self.cached.load(Ordering::Relaxed) && self.ctx.get().is_none() {
            return None;
        }
        self.images
            .get_or_init(|| {
                self.build_images_from(grid, self.near_all(grid), None, BUDGET, f64::INFINITY)
            })
            .as_ref()
    }

    /// The irreducible-wedge image cache, built lazily once on the first symmetric Hartree or
    /// Hartree-adjoint evaluation and reused across all SCF iterations.
    pub(super) fn images_irr(&self, grid: &PeriodicGrid<R>, points: &[u32]) -> Option<&Images<R>> {
        self.images_irr
            .get_or_init(|| {
                // With `Context` attached, `SpillBuffer` offloads large harmonic tables to disk
                // so even vacuum slabs like graphene cache all `near_irr` entries with zero `far`.
                let cache_r = if self.ctx.get().is_some() {
                    f64::INFINITY
                } else {
                    IRR_CACHE_RADIUS
                };
                self.build_images_from(grid, &self.near_irr, Some(points), IRR_BUDGET, cache_r)
            })
            .as_ref()
    }

    fn build_images_from(
        &self,
        grid: &PeriodicGrid<R>,
        near: &[Vec<(u32, [f64; 3])>],
        points: Option<&[u32]>,
        budget: usize,
        cache_radius: f64,
    ) -> Option<Images<R>> {
        let (n, atoms, nlm) = (near.len(), grid.rules.len(), count(self.lmax));
        let size = std::mem::size_of::<R>();
        let stride: usize = match size {
            4 => self.reach.iter().map(|r| 2 * (*r as usize) + 1).sum(),
            _ => 0,
        };
        let nodes: Vec<Vec<R>> = grid.rules.iter().map(|r| r.radial.r.clone()).collect();
        let vector = |delta: [f64; 3]| delta.map(R::constant);
        let distance = |delta: [R; 3]| {
            (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).root()
        };
        let (between_count, far_count): (usize, usize) = near
            .par_iter()
            .map(|list| {
                let (mut b, mut f) = (0usize, 0usize);
                for &(a, delta) in list {
                    let radii = &nodes[a as usize];
                    let d_f64 =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let d = distance(vector(delta));
                    if d >= radii[0] && d <= radii[radii.len() - 1] {
                        if d_f64 <= cache_radius {
                            b += 1;
                        } else {
                            f += 1;
                        }
                    }
                }
                (b, f)
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let harmonic_elems = between_count.checked_mul(nlm)?;
        let harmonic_bytes = harmonic_elems.checked_mul(size)?;
        let meta_bytes = 2 * n * atoms * nlm * size
            + between_count * std::mem::size_of::<Between<R>>()
            + far_count * std::mem::size_of::<(u32, [f64; 3])>()
            + n * stride * std::mem::size_of::<(R, R)>()
            + 2 * (n + 1) * std::mem::size_of::<usize>();
        let ctx_opt = self.ctx.get();
        if let Some(ctx) = ctx_opt {
            if harmonic_bytes > MAX_SPILL_BYTES || meta_bytes > ctx.memory_limit() / 4 {
                return None;
            }
        } else if meta_bytes.saturating_add(harmonic_bytes) > budget {
            return None;
        }

        // Stream point blocks directly into `SpillWriter` when offloading to disk so peak RAM
        // stays small even for multi-hundred-MiB harmonic tables.
        let mut inside = Vec::with_capacity(n * atoms * nlm);
        let mut outside = Vec::with_capacity(n * atoms * nlm);
        let mut start = Vec::with_capacity(n + 1);
        let mut between = Vec::with_capacity(between_count);
        let mut far_start = Vec::with_capacity(n + 1);
        let mut far = Vec::with_capacity(far_count);
        start.push(0);
        far_start.push(0);

        let mut writer = match ctx_opt {
            Some(ctx) => Some(
                SpillBuffer::<R>::create_empty_with_ram_cap(ctx, harmonic_elems, IRR_BUDGET)
                    .ok()?,
            ),
            None => None,
        };
        let mut plain_harm = if writer.is_none() {
            Vec::with_capacity(harmonic_elems)
        } else {
            vec![]
        };
        let mut written = 0usize;

        type Point<R> = (
            Vec<R>,
            Vec<R>,
            Vec<Between<R>>,
            Vec<R>,
            Vec<(u32, [f64; 3])>,
        );
        const BUILD_BLOCK: usize = 512;
        for blk_start in (0..n).step_by(BUILD_BLOCK) {
            let blk_end = (blk_start + BUILD_BLOCK).min(n);
            let per: Vec<Point<R>> = near[blk_start..blk_end]
                .par_iter()
                .map(|list| {
                    let mut p_in = vec![R::ZERO; atoms * nlm];
                    let mut p_out = vec![R::ZERO; atoms * nlm];
                    let mut p_bet = vec![];
                    let mut p_kept = vec![];
                    let mut p_far = vec![];
                    let mut y = vec![R::ZERO; nlm];
                    for &(a, delta_f64) in list {
                        let a_idx = a as usize;
                        let d_f64 = (delta_f64[0] * delta_f64[0]
                            + delta_f64[1] * delta_f64[1]
                            + delta_f64[2] * delta_f64[2])
                            .sqrt();
                        let delta = vector(delta_f64);
                        let d = distance(delta);
                        let radii = &nodes[a_idx];
                        if d >= radii[0] && d <= radii[radii.len() - 1] && d_f64 > cache_radius {
                            p_far.push((a, delta_f64));
                            continue;
                        }
                        let u = if d > R::ZERO {
                            delta.map(|v| v / d)
                        } else {
                            [R::ZERO, R::ZERO, R::ONE]
                        };
                        harmonics(self.lmax, u, &mut y);
                        match place_in(radii, d) {
                            Place::Inside(ratio) => {
                                for lm in 0..nlm {
                                    let l = lm.isqrt() as i32;
                                    p_in[a_idx * nlm + lm] += y[lm] * ratio.powi(l);
                                }
                            }
                            Place::Outside(ratio) => {
                                for lm in 0..nlm {
                                    let l = lm.isqrt() as i32;
                                    p_out[a_idx * nlm + lm] += y[lm] * ratio.powi(l + 1);
                                }
                            }
                            Place::Between(first, weights) => {
                                p_bet.push(Between {
                                    atom: a,
                                    first: first as u32,
                                    weights,
                                });
                                p_kept.extend_from_slice(&y);
                            }
                        }
                    }
                    (p_in, p_out, p_bet, p_kept, p_far)
                })
                .collect();
            for (p_in, p_out, p_bet, p_kept, p_far) in per {
                inside.extend(p_in);
                outside.extend(p_out);
                between.extend(p_bet);
                if let Some(ref mut w) = writer {
                    if !p_kept.is_empty() {
                        w.write_range(written, &p_kept).ok()?;
                        written += p_kept.len();
                    }
                } else {
                    plain_harm.extend(p_kept);
                }
                start.push(between.len());
                far.extend(p_far);
                far_start.push(far.len());
            }
        }
        let harmonic = match writer {
            Some(w) => HarmonicStore::Spill(w.finish().ok()?),
            None => HarmonicStore::Plain(plain_harm),
        };
        let mut waves = Vec::with_capacity(n * stride);
        let tabled = if stride == 0 { 0 } else { n };
        let built_waves: Vec<Vec<(R, R)>> = (0..tabled)
            .into_par_iter()
            .map(|i| {
                let g = points.map_or(i, |p| p[i] as usize);
                let f = self.fractional[g];
                (0..3)
                    .flat_map(|ax| table(f[ax], self.reach[ax]))
                    .map(|(c, s)| (R::constant(c), R::constant(s)))
                    .collect::<Vec<_>>()
            })
            .collect();
        waves.extend(built_waves.into_iter().flatten());
        Some(Images {
            nlm,
            atoms,
            inside,
            outside,
            start,
            between,
            harmonic,
            far_start,
            far,
            stride,
            waves,
        })
    }

    /// `sum_G c_G cos(G.r) + s_G sin(G.r)` from the tables `waves` of a point.
    fn reciprocal_cached(&self, waves: &[(R, R)], coefficients: &[(R, R)]) -> R {
        let offset = [
            0,
            2 * self.reach[0] as usize + 1,
            2 * (self.reach[0] + self.reach[1]) as usize + 2,
        ];
        let at = |i: usize, n: i32| waves[offset[i] + (n + self.reach[i]) as usize];
        let mut total = R::ZERO;
        for (ig, (n, _)) in self.gvectors.iter().enumerate() {
            let (c0, s0) = at(0, n[0]);
            let (c1, s1) = at(1, n[1]);
            let (c2, s2) = at(2, n[2]);
            let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
            let (c, s) = (c01 * c2 - s01 * s2, c01 * s2 + s01 * c2);
            total += coefficients[ig].0 * c - coefficients[ig].1 * s;
        }
        total
    }

    /// The potential at every point of `images` from the radial potentials of the atoms, the
    /// reciprocal coefficients of the model, the cell mean and the constant: the point sums of the
    /// map. `max_node` and `r_tail` screen out radial remainder tails below `1e-15`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn potential_cached(
        &self,
        grid: &PeriodicGrid<R>,
        images: &Images<R>,
        potential: &[Vec<R>],
        nodes: &[Vec<R>],
        max_node: &[usize],
        r_tail: &[f64],
        rho_g: &[(R, R)],
        (mean, constant): (R, R),
        points: Option<&[u32]>,
    ) -> Vec<R> {
        let (nlm, atoms) = (images.nlm, images.atoms);
        let n = images.start.len() - 1;
        let radial: Vec<usize> = grid.rules.iter().map(|r| r.radial.len()).collect();
        let transformed = (images.stride == 0).then(|| {
            let selected: Vec<usize> = (0..n)
                .map(|i| points.map_or(i, |p| p[i] as usize))
                .collect();
            let plan = match points {
                Some(pts) => self.plan_for_irr_slice(pts),
                None => self.plan_for_all(),
            };
            self.at_points_planned(rho_g, &selected, plan)
        });
        let resident_harm = images.harmonic.resident();
        (0..n)
            .into_par_iter()
            .with_min_len(64)
            .map_init(
                || (vec![R::ZERO; nlm], vec![R::ZERO; nlm]),
                |(y_buf, h_scratch), i| {
                    let mut total = R::ZERO;
                    for a in 0..atoms {
                        let nr = radial[a];
                        let row = &potential[a];
                        let at = (i * atoms + a) * nlm;
                        for lm in 0..nlm {
                            total += images.inside[at + lm] * row[lm * nr]
                                + images.outside[at + lm] * row[lm * nr + nr - 1];
                        }
                    }
                    let e_start = images.start[i];
                    let e_end = images.start[i + 1];
                    if let Some(harm) = resident_harm {
                        for e in e_start..e_end {
                            let b = &images.between[e];
                            let a = b.atom as usize;
                            if (b.first as usize) > max_node[a] {
                                continue;
                            }
                            let (nr, first) = (radial[a], b.first as usize);
                            let y = &harm[e * nlm..(e + 1) * nlm];
                            for lm in 0..nlm {
                                let row = &potential[a][lm * nr + first..lm * nr + first + 6];
                                let mut s = R::ZERO;
                                for j in 0..6 {
                                    s += b.weights[j] * row[j];
                                }
                                total += y[lm] * s;
                            }
                        }
                    } else if e_end > e_start {
                        // Batch-read only active between entries for point `i` from scratch disk.
                        let any_active = (e_start..e_end).any(|e| {
                            (images.between[e].first as usize)
                                <= max_node[images.between[e].atom as usize]
                        });
                        if any_active {
                            let need = (e_end - e_start) * nlm;
                            if h_scratch.len() < need {
                                h_scratch.resize(need, R::ZERO);
                            }
                            images
                                .harmonic
                                .read_range_into(e_start * nlm, &mut h_scratch[..need]);
                            for (loc, e) in (e_start..e_end).enumerate() {
                                let b = &images.between[e];
                                let a = b.atom as usize;
                                if (b.first as usize) > max_node[a] {
                                    continue;
                                }
                                let (nr, first) = (radial[a], b.first as usize);
                                let y = &h_scratch[loc * nlm..(loc + 1) * nlm];
                                for lm in 0..nlm {
                                    let row = &potential[a][lm * nr + first..lm * nr + first + 6];
                                    let mut s = R::ZERO;
                                    for j in 0..6 {
                                        s += b.weights[j] * row[j];
                                    }
                                    total += y[lm] * s;
                                }
                            }
                        }
                    }
                    for &(a, delta) in &images.far[images.far_start[i]..images.far_start[i + 1]] {
                        let a = a as usize;
                        let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                            .sqrt();
                        if d > r_tail[a] {
                            continue;
                        }
                        let nr = radial[a];
                        let u = delta.map(|v| R::constant(v / d));
                        harmonics(self.lmax, u, y_buf);
                        if let Place::Between(first, c) = place_in(&nodes[a], R::constant(d)) {
                            for lm in 0..nlm {
                                let row = &potential[a][lm * nr + first..lm * nr + first + 6];
                                let mut s = R::ZERO;
                                for j in 0..6 {
                                    s += c[j] * row[j];
                                }
                                total += y_buf[lm] * s;
                            }
                        }
                    }
                    total += match &transformed {
                        Some(values) => values[i],
                        None => self.reciprocal_cached(
                            &images.waves[i * images.stride..(i + 1) * images.stride],
                            rho_g,
                        ),
                    };
                    total - mean + constant
                },
            )
            .collect()
    }

    /// The point sums of the adjoint: per balanced block of points, the radial tables `t` and the
    /// reciprocal sums of `y` (the density times the point weights; float32 only, empty
    /// otherwise), in the order of the blocks.
    #[allow(clippy::type_complexity)]
    pub(super) fn adjoint_parts_cached(
        &self,
        grid: &PeriodicGrid<R>,
        images: &Images<R>,
        y: &[R],
        points: Option<&[u32]>,
        orbit: Option<&[f64]>,
    ) -> Vec<(Vec<Vec<R>>, Vec<(R, R)>)> {
        let (nlm, atoms) = (images.nlm, images.atoms);
        let n = images.start.len() - 1;
        let ng = if images.stride == 0 {
            0
        } else {
            self.gvectors.len()
        };
        let n_threads = rayon::current_num_threads().max(1);
        let chunk = (n / (4 * n_threads)).clamp(64, 512);
        let offset = [
            0,
            2 * self.reach[0] as usize + 1,
            2 * (self.reach[0] + self.reach[1]) as usize + 2,
        ];
        let nodes: Vec<Vec<R>> = if images.far.is_empty() {
            vec![]
        } else {
            grid.rules.iter().map(|r| r.radial.r.clone()).collect()
        };
        let resident_harm = images.harmonic.resident();
        (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let mut t: Vec<Vec<R>> = grid
                    .rules
                    .iter()
                    .map(|r| vec![R::ZERO; nlm * r.radial.len()])
                    .collect();
                let mut recip = vec![(R::ZERO, R::ZERO); ng];
                let mut y_buf = vec![R::ZERO; nlm];
                let mut h_scratch: Vec<R> = vec![];
                for i in block * chunk..((block + 1) * chunk).min(n) {
                    let g = points.map_or(i, |p| p[i] as usize);
                    let weight = match orbit {
                        Some(m) => y[g] * R::constant(m[i]),
                        None => y[g],
                    };
                    if weight == R::ZERO {
                        continue;
                    }
                    for a in 0..atoms {
                        let nr = grid.rules[a].radial.len();
                        let at = (i * atoms + a) * nlm;
                        for lm in 0..nlm {
                            t[a][lm * nr] += weight * images.inside[at + lm];
                            t[a][lm * nr + nr - 1] += weight * images.outside[at + lm];
                        }
                    }
                    let e_start = images.start[i];
                    let e_end = images.start[i + 1];
                    if let Some(harm) = resident_harm {
                        for e in e_start..e_end {
                            let b = &images.between[e];
                            let a = b.atom as usize;
                            let (nr, first) = (grid.rules[a].radial.len(), b.first as usize);
                            let harmonic = &harm[e * nlm..(e + 1) * nlm];
                            for lm in 0..nlm {
                                let wy = weight * harmonic[lm];
                                for j in 0..6 {
                                    t[a][lm * nr + first + j] += wy * b.weights[j];
                                }
                            }
                        }
                    } else if e_end > e_start {
                        let need = (e_end - e_start) * nlm;
                        if h_scratch.len() < need {
                            h_scratch.resize(need, R::ZERO);
                        }
                        images
                            .harmonic
                            .read_range_into(e_start * nlm, &mut h_scratch[..need]);
                        for (loc, e) in (e_start..e_end).enumerate() {
                            let b = &images.between[e];
                            let a = b.atom as usize;
                            let (nr, first) = (grid.rules[a].radial.len(), b.first as usize);
                            let harmonic = &h_scratch[loc * nlm..(loc + 1) * nlm];
                            for lm in 0..nlm {
                                let wy = weight * harmonic[lm];
                                for j in 0..6 {
                                    t[a][lm * nr + first + j] += wy * b.weights[j];
                                }
                            }
                        }
                    }
                    for &(a, delta) in &images.far[images.far_start[i]..images.far_start[i + 1]] {
                        let a = a as usize;
                        let nr = grid.rules[a].radial.len();
                        let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                            .sqrt();
                        let u = delta.map(|v| R::constant(v / d));
                        harmonics(self.lmax, u, &mut y_buf);
                        if let Place::Between(first, c) = place_in(&nodes[a], R::constant(d)) {
                            for lm in 0..nlm {
                                let wy = weight * y_buf[lm];
                                for j in 0..6 {
                                    t[a][lm * nr + first + j] += wy * c[j];
                                }
                            }
                        }
                    }
                    if ng > 0 {
                        let waves = &images.waves[i * images.stride..(i + 1) * images.stride];
                        let at = |k: usize, m: i32| waves[offset[k] + (m + self.reach[k]) as usize];
                        for (ig, (m, _)) in self.gvectors.iter().take(ng).enumerate() {
                            let (c0, s0) = at(0, m[0]);
                            let (c1, s1) = at(1, m[1]);
                            let (c2, s2) = at(2, m[2]);
                            let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
                            let (c, s) = (c01 * c2 - s01 * s2, c01 * s2 + s01 * c2);
                            recip[ig].0 += weight * c;
                            recip[ig].1 -= weight * s;
                        }
                    }
                }
                (t, recip)
            })
            .collect()
    }
}
