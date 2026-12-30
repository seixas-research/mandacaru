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
use mandacaru_math::smearing::Erfc;
use mandacaru_models::grid_xc::GridReal;
use rayon::prelude::*;
use std::sync::atomic::Ordering;

/// The most bytes the tables of the images may take.
const BUDGET: usize = 768 << 20;

/// An image between two radial nodes: its atom, the first of the six nodes of its interpolation
/// and their weights. Its harmonics are in [`Images::harmonic`].
pub(super) struct Between<R> {
    atom: u32,
    first: u32,
    weights: [R; 6],
}

pub(super) struct Images<R> {
    nlm: usize,
    atoms: usize,
    /// `[(point * atoms + atom) * nlm + lm]`: `sum y_lm (d / r_0)^l` over the images of the atom
    /// inside the first node, and `sum y_lm (r_n / d)^(l+1)` over those beyond the last.
    inside: Vec<R>,
    outside: Vec<R>,
    /// The images between nodes of point `i` are `between[start[i]..start[i + 1]]`, with their
    /// harmonics in `harmonic[e * nlm..]`.
    start: Vec<usize>,
    between: Vec<Between<R>>,
    harmonic: Vec<R>,
    /// The plane-wave tables of every point (`stride` pairs each, the three coordinates after one
    /// another), as the reciprocal sums of the float32 route read them; float64 transforms and
    /// keeps none (`stride` is zero).
    stride: usize,
    waves: Vec<(R, R)>,
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// Keep the geometry-only tables of the map from the next application on (a run that applies
    /// the map many times at one geometry asks for it; the tables are built at first use, and not
    /// at all where they would exceed the budget).
    pub fn cache_images(&self) {
        self.cached.store(true, Ordering::Relaxed);
    }

    /// The tables, when the cache was asked for and fits.
    pub(super) fn images(&self, grid: &PeriodicGrid<R>) -> Option<&Images<R>> {
        if !self.cached.load(Ordering::Relaxed) {
            return None;
        }
        self.images.get_or_init(|| self.build_images(grid)).as_ref()
    }

    fn build_images(&self, grid: &PeriodicGrid<R>) -> Option<Images<R>> {
        let near = self.near_all(grid);
        let (n, atoms, nlm) = (near.len(), grid.rules.len(), count(self.lmax));
        let size = std::mem::size_of::<R>();
        let stride: usize = match size {
            4 => self.reach.iter().map(|r| 2 * (*r as usize) + 1).sum(),
            _ => 0,
        };
        let nodes: Vec<Vec<R>> = grid.rules.iter().map(|r| r.radial.r.clone()).collect();
        // The image geometry is formed in `R`: each image vector is narrowed once, and its
        // length and direction are `R` arithmetic.
        let vector = |delta: [f64; 3]| delta.map(R::constant);
        let distance = |delta: [R; 3]| {
            (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).root()
        };
        let between_count: usize = near
            .par_iter()
            .map(|list| {
                list.iter()
                    .filter(|(a, delta)| {
                        let radii = &nodes[*a as usize];
                        let d = distance(vector(*delta));
                        d >= radii[0] && d <= radii[radii.len() - 1]
                    })
                    .count()
            })
            .sum();
        let bytes = 2 * n * atoms * nlm * size
            + between_count * (nlm * size + std::mem::size_of::<Between<R>>())
            + n * stride * std::mem::size_of::<(R, R)>()
            + (n + 1) * std::mem::size_of::<usize>();
        if bytes > BUDGET {
            return None;
        }
        type Point<R> = (Vec<R>, Vec<R>, Vec<Between<R>>, Vec<R>);
        let per: Vec<Point<R>> = near
            .par_iter()
            .map(|list| {
                let mut inside = vec![R::ZERO; atoms * nlm];
                let mut outside = vec![R::ZERO; atoms * nlm];
                let mut between = vec![];
                let mut kept = vec![];
                let mut y = vec![R::ZERO; nlm];
                for &(a, delta) in list {
                    let a = a as usize;
                    let delta = vector(delta);
                    let d = distance(delta);
                    let u = if d > R::ZERO {
                        delta.map(|v| v / d)
                    } else {
                        [R::ZERO, R::ZERO, R::ONE]
                    };
                    harmonics(self.lmax, u, &mut y);
                    match place_in(&nodes[a], d) {
                        Place::Inside(ratio) => {
                            for lm in 0..nlm {
                                let l = (lm as f64).sqrt().floor() as i32;
                                inside[a * nlm + lm] += y[lm] * ratio.powi(l);
                            }
                        }
                        Place::Outside(ratio) => {
                            for lm in 0..nlm {
                                let l = (lm as f64).sqrt().floor() as i32;
                                outside[a * nlm + lm] += y[lm] * ratio.powi(l + 1);
                            }
                        }
                        Place::Between(first, weights) => {
                            between.push(Between {
                                atom: a as u32,
                                first: first as u32,
                                weights,
                            });
                            kept.extend_from_slice(&y);
                        }
                    }
                }
                (inside, outside, between, kept)
            })
            .collect();
        let mut images = Images {
            nlm,
            atoms,
            inside: Vec::with_capacity(n * atoms * nlm),
            outside: Vec::with_capacity(n * atoms * nlm),
            start: Vec::with_capacity(n + 1),
            between: Vec::with_capacity(between_count),
            harmonic: Vec::with_capacity(between_count * nlm),
            stride,
            waves: Vec::with_capacity(n * stride),
        };
        images.start.push(0);
        for (inside, outside, between, kept) in per {
            images.inside.extend(inside);
            images.outside.extend(outside);
            images.between.extend(between);
            images.harmonic.extend(kept);
            images.start.push(images.between.len());
        }
        let tabled = if stride == 0 { 0 } else { n };
        let waves: Vec<Vec<(R, R)>> = self.fractional[..tabled]
            .par_iter()
            .map(|f| {
                (0..3)
                    .flat_map(|i| table(f[i], self.reach[i]))
                    .map(|(c, s)| (R::constant(c), R::constant(s)))
                    .collect::<Vec<_>>()
            })
            .collect();
        images.waves.extend(waves.into_iter().flatten());
        Some(images)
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

    /// The potential at every grid point from the radial potentials of the atoms, the reciprocal
    /// coefficients of the model, the cell mean and the constant: the point sums of the map.
    pub(super) fn potential_cached(
        &self,
        grid: &PeriodicGrid<R>,
        images: &Images<R>,
        potential: &[Vec<R>],
        rho_g: &[(R, R)],
        (mean, constant): (R, R),
    ) -> Vec<R> {
        let (nlm, atoms) = (images.nlm, images.atoms);
        let n = images.start.len() - 1;
        let radial: Vec<usize> = grid.rules.iter().map(|r| r.radial.len()).collect();
        let transformed =
            (images.stride == 0).then(|| self.at_points(rho_g, &(0..n).collect::<Vec<_>>()));
        (0..n)
            .into_par_iter()
            .with_min_len(64)
            .map(|i| {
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
                for e in images.start[i]..images.start[i + 1] {
                    let b = &images.between[e];
                    let a = b.atom as usize;
                    let (nr, first) = (radial[a], b.first as usize);
                    let y = &images.harmonic[e * nlm..(e + 1) * nlm];
                    for lm in 0..nlm {
                        let row = &potential[a][lm * nr + first..lm * nr + first + 6];
                        let mut s = R::ZERO;
                        for j in 0..6 {
                            s += b.weights[j] * row[j];
                        }
                        total += y[lm] * s;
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
            })
            .collect()
    }

    /// The point sums of the adjoint: per block of 1024 points, the radial tables `t` and the
    /// reciprocal sums of `y` (the density times the point weights; float32 only, empty
    /// otherwise), in the order of the blocks.
    #[allow(clippy::type_complexity)]
    pub(super) fn adjoint_parts_cached(
        &self,
        grid: &PeriodicGrid<R>,
        images: &Images<R>,
        y: &[R],
    ) -> Vec<(Vec<Vec<R>>, Vec<(R, R)>)> {
        let (nlm, atoms) = (images.nlm, images.atoms);
        let n = images.start.len() - 1;
        let ng = if images.stride == 0 {
            0
        } else {
            self.gvectors.len()
        };
        let chunk = 1024;
        let offset = [
            0,
            2 * self.reach[0] as usize + 1,
            2 * (self.reach[0] + self.reach[1]) as usize + 2,
        ];
        (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let mut t: Vec<Vec<R>> = grid
                    .rules
                    .iter()
                    .map(|r| vec![R::ZERO; nlm * r.radial.len()])
                    .collect();
                let mut recip = vec![(R::ZERO, R::ZERO); ng];
                for i in block * chunk..((block + 1) * chunk).min(n) {
                    let weight = y[i];
                    for a in 0..atoms {
                        let nr = grid.rules[a].radial.len();
                        let at = (i * atoms + a) * nlm;
                        for lm in 0..nlm {
                            t[a][lm * nr] += weight * images.inside[at + lm];
                            t[a][lm * nr + nr - 1] += weight * images.outside[at + lm];
                        }
                    }
                    for e in images.start[i]..images.start[i + 1] {
                        let b = &images.between[e];
                        let a = b.atom as usize;
                        let (nr, first) = (grid.rules[a].radial.len(), b.first as usize);
                        let harmonic = &images.harmonic[e * nlm..(e + 1) * nlm];
                        for lm in 0..nlm {
                            let wy = weight * harmonic[lm];
                            for j in 0..6 {
                                t[a][lm * nr + first + j] += wy * b.weights[j];
                            }
                        }
                    }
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
                (t, recip)
            })
            .collect()
    }
}
