//! The lattice potentials of the auxiliary functions of a density fit and their strain. A
//! function `f Y_LM` at `R_A` is its Gaussian-compensated part (short ranged, summed over the
//! images by the caller) plus the Gaussian of the same multipole, whose lattice potential is a sum
//! over the reciprocal vectors. A short-range kernel also removes the long-range potential of the
//! whole density there.
//!
//! Sums over data are in `R`; the factors that follow from the geometry alone (kernels, phases,
//! the Gaussian of a wave number) are formed in 64 bits and rounded once, as for the density maps.
use super::{gamma_half, table, Electrostatics, GCUT};
use crate::atom_centered::{
    angular::{count, harmonics, harmonics_with_gradient},
    periodic::grid::PeriodicGrid,
};
use mandacaru_basis::auxiliary::{AuxiliaryBasis, AuxiliaryFunction, Compensation};
use mandacaru_math::{gemm::real_product, smearing::Erfc, special::spherical_bessel};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// The exponent (Bohr^-2) of the Gaussians that carry the multipoles of the auxiliary potentials
/// in a cell of volume `V` (Bohr^3): `2.5 V^(-1/3)` within `[0.1, 0.5]`. The energies do not
/// depend on it (the split is exact); it balances the images the short-ranged part reaches, as
/// `alpha^(-3/2)`, against the vectors of the reciprocal part, as `V alpha^(3/2)`.
fn exponent(volume: f64) -> f64 {
    (2.5 / volume.cbrt()).clamp(0.1, 0.5)
}

/// The radial nodes a transform skips: every fourth one, a step of 0.016 in `ln r`, resolves
/// `j_L(g r)` for the vectors of the Ewald sum out to the wall.
const SKIP: usize = 4;

/// The points whose plane waves are held at once.
const POINTS: usize = 256;

/// The kernel `v(G) / (4 pi V)` of the bare interaction and of the part a short-range kernel takes
/// out of it, with their `d / d eps_ij`.
pub(super) struct KernelStrain {
    pub(super) bare: f64,
    pub(super) dbare: [[f64; 3]; 3],
    pub(super) long: f64,
    pub(super) dlong: [[f64; 3]; 3],
}

/// The reciprocal vectors `K = G + q` of a fit and what the sums over them need: half of them at
/// the zone centre, where `K` and `-K` carry conjugate terms (`both = 2`), all of them off it.
pub(super) struct Vectors {
    /// `(n, K)` with `K = sum_i (n_i + q_i) b_i`.
    pub(super) list: Vec<([i32; 3], [f64; 3])>,
    /// `q` in the basis of the reciprocal lattice (zero at the zone centre).
    fraction: [f64; 3],
    reach: [i32; 3],
    pub(super) both: f64,
}

/// The coefficients of the potentials' reciprocal part, `Phi_P(r) = sum_K c_PK e^{iK.r}` (its real
/// part at the zone centre; `naux x vectors`).
struct Coefficients<R> {
    re: DMatrix<R>,
    im: DMatrix<R>,
    vectors: Vectors,
}

/// The forces `dE / dR` and the strain derivative `dE / d eps` of one part of a fit.
pub(in super::super) type Motion<R> = (Vec<[R; 3]>, [[R; 3]; 3]);

/// `4 pi int f(r) j_L(k r) r^2 dr` of the density and its derivative in `k`, on every
/// [`SKIP`]-th radial node.
fn transform_slope<R: GridReal>(f: &AuxiliaryFunction, k: f64) -> (R, R) {
    let knots = f.density.knots.as_slice();
    let step = SKIP as f64 * (knots[1] / knots[0]).ln();
    let l = f.l as i32;
    let order = R::constant(f.l as f64);
    let (mut value, mut slope) = (R::ZERO, R::ZERO);
    for (&r, &v) in knots.iter().zip(f.density.values.as_slice()).step_by(SKIP) {
        let x = R::constant(k * r);
        let j = spherical_bessel(l, x);
        let dj = order / x * j - spherical_bessel(l + 1, x);
        let held = R::constant(step * r * r * r) * R::constant(v);
        value += held * j;
        slope += held * R::constant(r) * dj;
    }
    let y = R::constant(4. * PI);
    (y * value, y * slope)
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// The exponent of the Gaussians of the auxiliary potentials in this cell.
    pub(in super::super) fn fit_alpha(&self) -> f64 {
        exponent(self.cell.volume)
    }

    /// The kernel strain at the vector `g` of squared length `k2`.
    pub(super) fn fit_kernel_strain(&self, g: [f64; 3], k2: f64) -> KernelStrain {
        let cell = &self.cell;
        let scale = 1. / (cell.volume * k2);
        let zero = [[0.; 3]; 3];
        let delta = |i: usize, j: usize| if i == j { 1. } else { 0. };
        if cell.is_isolated() {
            let bare = scale * cell.kernel_factor(g, k2, None);
            let slope = cell.truncated_slope(g, None, f64::INFINITY);
            let dbare: [[f64; 3]; 3] =
                std::array::from_fn(|i| std::array::from_fn(|j| bare * slope[i][j]));
            let Some(w) = self.omega else {
                return KernelStrain {
                    bare,
                    dbare,
                    long: 0.,
                    dlong: zero,
                };
            };
            let short = scale * cell.kernel_factor(g, k2, Some(w));
            let s = cell.truncated_slope(g, Some(w), f64::INFINITY);
            KernelStrain {
                bare,
                dbare,
                long: bare - short,
                dlong: std::array::from_fn(|i| {
                    std::array::from_fn(|j| dbare[i][j] - short * s[i][j])
                }),
            }
        } else {
            let own: [[f64; 3]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|j| 2. * g[i] * g[j] / k2 - delta(i, j))
            });
            let dbare = std::array::from_fn(|i| std::array::from_fn(|j| scale * own[i][j]));
            let Some(w) = self.omega else {
                return KernelStrain {
                    bare: scale,
                    dbare,
                    long: 0.,
                    dlong: zero,
                };
            };
            let long = scale * (-k2 / (4. * w * w)).exp();
            KernelStrain {
                bare: scale,
                dbare,
                long,
                dlong: std::array::from_fn(|i| {
                    std::array::from_fn(|j| long * (own[i][j] + g[i] * g[j] / (2. * w * w)))
                }),
            }
        }
    }

    /// What an `L = 0` function adds everywhere: the mean of its lattice-summed short-ranged part
    /// removed and, for a short-range kernel, its `G = 0` value.
    pub(in super::super) fn fit_constant(&self, held: &Compensation) -> R {
        let y = (4. * PI).sqrt();
        // A truncated cell keeps the local sum as it is: its long-range sum over the vectors is
        // already the free-space potential there. In a periodic cell the `G = 0` value of the
        // local sum is removed (for a short-range kernel it is the one of the long-range part).
        let mut out = if self.cell.is_isolated() {
            R::ZERO
        } else {
            R::constant(-y * held.integral / self.cell.volume)
        };
        if let Some(w) = self.omega {
            out += self.zero_coefficient(w) * R::constant(y * held.moment);
        }
        out
    }

    /// The vectors of a fit at the wave vector `q` (`None`: the zone centre) with
    /// `|G + q|^2 <= cut` (at most the vectors of the maps).
    pub(super) fn fit_vectors_within(&self, q: Option<[f64; 3]>, cut: f64) -> Vectors {
        let cell = &self.cell;
        let norm = |k: [f64; 3]| k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        let (list, fraction, both) = match q {
            None => (
                self.gvectors
                    .iter()
                    .copied()
                    .filter(|&(_, g)| norm(g) <= cut)
                    .collect::<Vec<_>>(),
                [0.; 3],
                2.,
            ),
            Some(q) => {
                let shift: [f64; 3] =
                    std::array::from_fn(|k| (0..3).map(|i| q[i] * cell.b[i][k]).sum());
                let cut = cut.min(GCUT);
                let bound = cut.sqrt() + norm(shift).sqrt();
                let mut list = vec![];
                let mut push = |n: [i32; 3]| {
                    let k: [f64; 3] = std::array::from_fn(|k| {
                        (0..3).map(|i| n[i] as f64 * cell.b[i][k]).sum::<f64>() + shift[k]
                    });
                    if norm(k) > 1e-12 && norm(k) <= cut {
                        list.push((n, k));
                    }
                };
                push([0, 0, 0]);
                for (n, _) in cell.half_space(bound * bound) {
                    push(n);
                    push([-n[0], -n[1], -n[2]]);
                }
                (list, q, 1.)
            }
        };
        let mut reach = [0i32; 3];
        for (n, _) in &list {
            for i in 0..3 {
                reach[i] = reach[i].max(n[i].abs());
            }
        }
        Vectors {
            list,
            fraction,
            reach,
            both,
        }
    }

    /// The vectors of the potentials: `exp(-K^2 / 4 alpha)` above 1e-12. The long-range kernel of
    /// a truncated cell has a sharp edge and decays only algebraically, so a short-range run
    /// there takes every vector of the maps, whatever the Gaussian.
    fn fit_vectors(&self, q: Option<[f64; 3]>) -> Vectors {
        let cut = if self.omega.is_some() && self.cell.is_isolated() {
            f64::INFINITY
        } else {
            4. * self.fit_alpha() * 27.6
        };
        self.fit_vectors_within(q, cut)
    }

    /// The coefficients of the reciprocal part of the potential of every auxiliary function
    /// (atom, function, `m = -L..=L`).
    fn fit_coefficients(
        &self,
        aux: &AuxiliaryBasis,
        numbers: &[Vec<Compensation>],
        centers: &[[f64; 3]],
        q: Option<[f64; 3]>,
    ) -> Coefficients<R> {
        let vectors = self.fit_vectors(q);
        let ng = vectors.list.len();
        let naux = aux.len();
        let top = aux
            .species()
            .iter()
            .flat_map(|s| s.functions.iter().map(|f| f.l))
            .max()
            .unwrap_or(0);
        let norms: Vec<f64> = vectors
            .list
            .iter()
            .map(|&(_, g)| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
            .collect();
        // The Gaussian is carried with the Coulomb kernel, and the long-range potential of the
        // whole density is taken out again: the factors are the Coulomb one and the Coulomb one
        // less that of the run (zero for a Coulomb run).
        let kernel: Vec<(f64, f64)> = vectors
            .list
            .iter()
            .zip(&norms)
            .map(|((_, g), &norm)| {
                let coulomb = self.cell.kernel_factor(*g, norm * norm, None);
                let long = self.omega.map_or(0., |_| {
                    coulomb - self.cell.kernel_factor(*g, norm * norm, self.omega)
                });
                (coulomb, long)
            })
            .collect();
        // The distinct lengths of the vectors: the transforms depend on the length only.
        let mut lengths: Vec<f64> = norms.clone();
        lengths.sort_by(f64::total_cmp);
        lengths.dedup_by(|a, b| (*a - *b).abs() < 1e-10);
        let index: Vec<usize> = norms
            .iter()
            .map(|&g| {
                lengths
                    .partition_point(|&v| v < g - 1e-10)
                    .min(lengths.len() - 1)
            })
            .collect();
        // One radial factor per species, function and vector.
        let radial: Vec<Vec<Vec<R>>> = aux
            .species()
            .iter()
            .zip(numbers)
            .map(|(s, held)| {
                s.functions
                    .iter()
                    .zip(held)
                    .map(|(f, held)| {
                        let l = f.l;
                        let c = 4. * PI * PI.sqrt() / (2f64.powi(l as i32 + 1) * gamma_half(l));
                        let full: Option<Vec<R>> = self.omega.map(|_| {
                            lengths
                                .iter()
                                .map(|&k| transform_slope::<R>(f, k).0)
                                .collect()
                        });
                        (0..ng)
                            .map(|i| {
                                let g = norms[i];
                                let gauss = held.moment
                                    * c
                                    * g.powi(l as i32)
                                    * (-g * g / (4. * self.fit_alpha())).exp();
                                let factor = 4. * PI * vectors.both / (self.cell.volume * g * g);
                                let mut h = R::constant(factor * kernel[i].0 * gauss);
                                if let Some(full) = &full {
                                    h -= R::constant(factor * kernel[i].1) * full[index[i]];
                                }
                                h
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let mut re = DMatrix::<R>::zeros(naux, ng);
        let mut im = DMatrix::<R>::zeros(naux, ng);
        let mut y = vec![R::ZERO; count(top)];
        for (ig, (_, g)) in vectors.list.iter().enumerate() {
            harmonics(top, g.map(|v| R::constant(v / norms[ig])), &mut y);
            let mut row = 0;
            for (atom, c) in centers.iter().enumerate() {
                let angle = -(g[0] * c[0] + g[1] * c[1] + g[2] * c[2]);
                let (pc, ps) = (R::constant(angle.cos()), R::constant(angle.sin()));
                let species = aux.species_index(atom);
                for (f, h) in aux.species_of(atom).functions.iter().zip(&radial[species]) {
                    let l = f.l;
                    for lm in l * l..(l + 1) * (l + 1) {
                        let c = h[ig] * y[lm];
                        // (-i)^l times the phase of the atom.
                        let (a, b) = match l % 4 {
                            0 => (c, R::ZERO),
                            1 => (R::ZERO, R::ZERO - c),
                            2 => (R::ZERO - c, R::ZERO),
                            _ => (R::ZERO, c),
                        };
                        re[(row, ig)] = a * pc - b * ps;
                        im[(row, ig)] = a * ps + b * pc;
                        row += 1;
                    }
                }
            }
        }
        Coefficients { re, im, vectors }
    }

    /// `cos(K.r)` and `sin(K.r)` of the point `p` for the vectors, into column `j`: the product of
    /// one factor per reciprocal axis.
    fn fit_phases(
        &self,
        vectors: &Vectors,
        p: usize,
        j: usize,
        (cos, sin): (&mut DMatrix<R>, &mut DMatrix<R>),
    ) {
        let f = self.fractional[p];
        let reach = vectors.reach;
        let tables: [Vec<(f64, f64)>; 3] = std::array::from_fn(|i| table(f[i], reach[i]));
        let angle = 2. * PI * (0..3).map(|i| vectors.fraction[i] * f[i]).sum::<f64>();
        let (cq, sq) = (angle.cos(), angle.sin());
        for (ig, (m, _)) in vectors.list.iter().enumerate() {
            let at = |i: usize| tables[i][(m[i] + reach[i]) as usize];
            let ((c0, s0), (c1, s1), (c2, s2)) = (at(0), at(1), at(2));
            let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
            let (cg, sg) = (c01 * c2 - s01 * s2, c01 * s2 + s01 * c2);
            cos[(ig, j)] = R::constant(cg * cq - sg * sq);
            sin[(ig, j)] = R::constant(cg * sq + sg * cq);
        }
    }

    /// The reciprocal part of the potential of every auxiliary function at the points: real and,
    /// off the zone centre, imaginary parts.
    pub(in super::super) fn fit_reciprocal(
        &self,
        aux: &AuxiliaryBasis,
        numbers: &[Vec<Compensation>],
        centers: &[[f64; 3]],
        q: Option<[f64; 3]>,
    ) -> (DMatrix<R>, Option<DMatrix<R>>) {
        let Coefficients { re, im, vectors } = self.fit_coefficients(aux, numbers, centers, q);
        let (naux, ng) = (re.nrows(), vectors.list.len());
        let n = self.fractional.len();
        let mut out = DMatrix::<R>::zeros(naux, n);
        let mut imaginary = q.map(|_| DMatrix::<R>::zeros(naux, n));
        let mut cos = DMatrix::<R>::zeros(ng, POINTS);
        let mut sin = DMatrix::<R>::zeros(ng, POINTS);
        for first in (0..n).step_by(POINTS) {
            let width = POINTS.min(n - first);
            if width < cos.ncols() {
                cos = DMatrix::zeros(ng, width);
                sin = DMatrix::zeros(ng, width);
            }
            for j in 0..width {
                self.fit_phases(&vectors, first + j, j, (&mut cos, &mut sin));
            }
            let block = real_product(&re, &cos) - real_product(&im, &sin);
            out.columns_mut(first, width).copy_from(&block);
            if let Some(to) = &mut imaginary {
                let block = real_product(&re, &sin) + real_product(&im, &cos);
                to.columns_mut(first, width).copy_from(&block);
            }
        }
        (out, imaginary)
    }

    /// The forces and the strain derivative of `sum_{g,P} w_g Re[u_P(g) conj(Phi_P(g))]` at fixed
    /// `u` (`(u, ui, q)`: its real part, and off the zone centre its imaginary part and the wave
    /// vector)
    /// through the reciprocal part and the constants of the potentials: a point moves with its
    /// owner, a function with its atom, and under strain the offsets from the owners are fixed.
    /// `points` are the points that stand for the sum with their orbit sizes; without `stress`
    /// the strain derivative is left at zero.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn fit_potential_motion(
        &self,
        grid: &PeriodicGrid<R>,
        aux: &AuxiliaryBasis,
        numbers: &[Vec<Compensation>],
        (u, wave): (&DMatrix<R>, Option<(&DMatrix<R>, [f64; 3])>),
        points: &[(usize, R)],
        weight: &[R],
        stress: bool,
    ) -> Motion<R> {
        let atoms = grid.rules.len();
        let naux = aux.len();
        let y00 = (4. * PI).sqrt();
        let centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();
        let coefficients = self.fit_coefficients(aux, numbers, &centers, wave.map(|w| w.1));
        let vectors = &coefficients.vectors;
        let ng = vectors.list.len();
        let top = aux
            .species()
            .iter()
            .flat_map(|s| s.functions.iter().map(|f| f.l))
            .max()
            .unwrap_or(0);
        let atom_of: Vec<usize> = (0..atoms)
            .flat_map(|atom| {
                let count: usize = aux
                    .species_of(atom)
                    .functions
                    .iter()
                    .map(|f| 2 * f.l + 1)
                    .sum();
                std::iter::repeat_n(atom, count)
            })
            .collect();
        // `sum a (u cos(K.r) + ui sin(K.r))` and `sum a (u sin(K.r) - ui cos(K.r))`, and the
        // same with each offset component; the plain ones owner by owner for the forces.
        let zeros = || [DMatrix::<R>::zeros(naux, ng), DMatrix::<R>::zeros(naux, ng)];
        let mut plain = zeros();
        let mut offs: [[DMatrix<R>; 2]; 3] = std::array::from_fn(|_| zeros());
        let mut total = vec![R::ZERO; naux];
        let mut forces = vec![[R::ZERO; 3]; atoms];
        for (owner, rule) in grid.rules.iter().enumerate() {
            let own: Vec<(usize, R)> = points
                .iter()
                .copied()
                .filter(|&(g, _)| grid.owner[g] as usize == owner)
                .collect();
            let mut held = zeros();
            for chunk in own.chunks(POINTS) {
                let width = chunk.len();
                let mut cos = DMatrix::<R>::zeros(ng, width);
                let mut sin = DMatrix::<R>::zeros(ng, width);
                for (j, &(p, _)) in chunk.iter().enumerate() {
                    self.fit_phases(vectors, p, j, (&mut cos, &mut sin));
                }
                let weighted = |u: &DMatrix<R>| {
                    DMatrix::from_fn(naux, width, |p, j| {
                        let (g, orbit) = chunk[j];
                        orbit * weight[g] * u[(p, g)]
                    })
                };
                let a = weighted(u);
                let b = wave.map(|(ui, _)| weighted(ui));
                for (p, t) in total.iter_mut().enumerate() {
                    *t += a.row(p).iter().copied().sum::<R>();
                }
                let (ct, st) = (cos.transpose(), sin.transpose());
                held[0] += real_product(&a, &ct);
                held[1] += real_product(&a, &st);
                if let Some(b) = &b {
                    held[0] += real_product(b, &st);
                    held[1] -= real_product(b, &ct);
                }
                for (d, to) in offs.iter_mut().enumerate().filter(|_| stress) {
                    let shifted = |a: &DMatrix<R>| {
                        DMatrix::from_fn(naux, width, |p, j| {
                            a[(p, j)] * R::constant(grid.points[chunk[j].0][d] - rule.center[d])
                        })
                    };
                    let off = shifted(&a);
                    to[0] += real_product(&off, &ct);
                    to[1] += real_product(&off, &st);
                    if let Some(b) = &b {
                        let off = shifted(b);
                        to[0] += real_product(&off, &st);
                        to[1] -= real_product(&off, &ct);
                    }
                }
            }
            for (ig, (_, k)) in vectors.list.iter().enumerate() {
                let g = k.map(R::constant);
                for p in 0..naux {
                    let at = (p, ig);
                    let v = coefficients.re[at] * held[1][at] + coefficients.im[at] * held[0][at];
                    for k in 0..3 {
                        forces[owner][k] -= g[k] * v;
                        forces[atom_of[p]][k] += g[k] * v;
                    }
                }
            }
            plain[0] += &held[0];
            plain[1] += &held[1];
        }
        let mut out = [[R::ZERO; 3]; 3];
        let mut y = vec![R::ZERO; count(top)];
        let mut dy: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; count(top)]);
        if !stress {
            return (forces, out);
        }
        let scale = 4. * PI * vectors.both;
        for (ig, &(_, g)) in vectors.list.iter().enumerate() {
            let k2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let k = k2.sqrt();
            harmonics_with_gradient(top, g.map(|v| R::constant(v / k)), &mut y, &mut dy);
            let kernel = self.fit_kernel_strain(g, k2);
            let mut row = 0;
            for (atom, c) in centers.iter().enumerate() {
                let angle = -(g[0] * c[0] + g[1] * c[1] + g[2] * c[2]);
                let (pc, ps) = (R::constant(angle.cos()), R::constant(angle.sin()));
                let species = aux.species_index(atom);
                for (f, held) in aux.species_of(atom).functions.iter().zip(&numbers[species]) {
                    let l = f.l;
                    let gauss = 4.
                        * PI
                        * PI.sqrt()
                        * held.moment
                        * k.powi(l as i32)
                        * (-k2 / (4. * self.fit_alpha())).exp()
                        / (2f64.powi(l as i32 + 1) * gamma_half(l));
                    let dgauss = gauss * (l as f64 / k - k / (2. * self.fit_alpha()));
                    let (full_f, dfull) = if self.omega.is_some() {
                        transform_slope::<R>(f, k)
                    } else {
                        (R::ZERO, R::ZERO)
                    };
                    let h = R::constant(scale * kernel.bare * gauss)
                        - R::constant(scale * kernel.long) * full_f;
                    for lm in l * l..(l + 1) * (l + 1) {
                        // (-i)^l e^{-iG.R}
                        let (cr, ci) = match l % 4 {
                            0 => (pc, ps),
                            1 => (ps, -pc),
                            2 => (-pc, -ps),
                            _ => (-ps, pc),
                        };
                        let at = (row, ig);
                        let value = cr * plain[0][at] - ci * plain[1][at];
                        let turned: [R; 3] =
                            std::array::from_fn(|j| cr * offs[j][1][at] + ci * offs[j][0][at]);
                        for i in 0..3 {
                            for j in 0..3 {
                                let dk = -g[i] * g[j] / k;
                                let dh = R::constant(
                                    scale
                                        * (kernel.dbare[i][j] * gauss + kernel.bare * dgauss * dk),
                                ) - R::constant(scale * kernel.dlong[i][j]) * full_f
                                    - R::constant(scale * kernel.long * dk) * dfull;
                                out[i][j] += (dh * y[lm] - h * dy[j][lm] * R::constant(g[i] / k))
                                    * value
                                    + h * y[lm] * R::constant(g[i]) * turned[j];
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        let mut row = 0;
        for atom in 0..atoms {
            let species = aux.species_index(atom);
            for (f, held) in aux.species_of(atom).functions.iter().zip(&numbers[species]) {
                // Off the zone centre the potentials carry no constant.
                if f.l == 0 && wave.is_none() {
                    let mut slope = R::ZERO;
                    if !self.cell.is_isolated() {
                        slope += R::constant(y00 * held.integral / self.cell.volume);
                    }
                    if let Some(w) = self.omega {
                        slope += self.zero_strain(w) * R::constant(y00 * held.moment);
                    }
                    for (i, line) in out.iter_mut().enumerate() {
                        line[i] += slope * total[row];
                    }
                }
                row += 2 * f.l + 1;
            }
        }
        (forces, out)
    }
}
