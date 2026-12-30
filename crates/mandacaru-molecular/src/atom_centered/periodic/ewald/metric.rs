//! The metric `(P|Q)` of a crystal's density fit with no integration grid, and its derivatives.
//! A grid sum of `chi_P V_Q` carries the quadrature error of the tight auxiliary functions, which
//! the pseudo-inverse of the fit amplifies; here every term is a radial integral or a reciprocal
//! sum. With `f = f0 + q g` (`g` the Gaussian of the same multipole, `f0` of zero multipole):
//!
//! - `(f0|f0)` is short ranged: the two-center integrals over the overlapping images,
//!   `2 / pi sum i^(L_P - L_Q + l) G_PQl Y_l(D) int F0_P F0_Q j_l(k D) dk` (`G` the Gaunt
//!   coefficients of the real harmonics), and the radial integral on one centre;
//! - everything that involves a Gaussian is a reciprocal sum;
//! - a short-range kernel removes the long-range part of the whole densities there, and adds its
//!   `G = 0` value.
use super::{gamma_half, Electrostatics};
use crate::atom_centered::{
    angular::{count, harmonics, harmonics_with_gradient},
    periodic::grid::PeriodicGrid,
};
use mandacaru_basis::auxiliary::{AuxiliaryBasis, AuxiliaryFunction, Compensation};
use mandacaru_math::{
    gemm::real_product, radial::gauss_legendre_in, smearing::Erfc, special::spherical_bessel,
    Context, Result,
};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::f64::consts::PI;

/// The exponent (Bohr^-2) of the Gaussians of the metric: compact enough that they reach no
/// further than the functions, soft enough for a short list of vectors.
const ALPHA: f64 = 0.6;
/// The mesh of wave numbers of the two-center integrals: the integrand is a product of transforms
/// of functions that end at their walls, so the trapezoid rule converges exponentially once the
/// step resolves the largest separation (changing the end by half moves the metric by 1e-8).
const DK: f64 = 0.12;
const KMAX: f64 = 300.;
/// The reciprocal vectors held at once.
const VECTORS: usize = 1024;
/// The mesh of the transforms the reciprocal sum interpolates.
const STEP: f64 = 0.005;

/// What the metric needs of the radial functions, the same for every kernel and geometry of a
/// species set.
pub(in super::super) struct Radials<R> {
    /// Per species and angular momentum: `F0_f(k_i)` of its functions (rows) on the mesh of wave
    /// numbers.
    f0: Vec<Vec<Shell<R>>>,
    /// Per species and function: `F_f` on the fine mesh.
    fine: Vec<Vec<Vec<R>>>,
    /// The potentials of the compensated densities and their multipoles.
    local: AuxiliaryBasis,
    numbers: Vec<Vec<Compensation>>,
    /// The Gaunt coefficients of the real harmonics, `(a, b, c)`.
    gaunt: Vec<R>,
    top: usize,
}

/// The functions of one angular momentum of a species (they are adjacent in its list).
struct Shell<R> {
    l: usize,
    /// The row of the first `m` of the first of them in the species' block.
    row: usize,
    f0: DMatrix<R>,
}

/// The metric and, for a set of weights `Gamma`, the derivatives of `-1/2 Re sum Gamma M`.
pub(in super::super) struct Metric<R> {
    pub metric: DMatrix<R>,
    /// The imaginary part off the zone centre (`M` is Hermitian there).
    pub imaginary: Option<DMatrix<R>>,
    pub forces: Vec<[R; 3]>,
    pub virial: [[R; 3]; 3],
}

/// `4 pi int f(r) j_L(k r) r^2 dr` of every function (rows) at the wave numbers `i step`, the
/// Bessel values formed once for the functions that share a momentum and a radial mesh.
fn transforms<R: GridReal>(functions: &[AuxiliaryFunction], step: f64, count: usize) -> DMatrix<R> {
    let columns: Vec<Vec<R>> = (0..count)
        .into_par_iter()
        .map(|i| {
            let k = i as f64 * step;
            let mut held: Vec<R> = vec![];
            let mut of: Option<(usize, usize, f64)> = None;
            functions
                .iter()
                .map(|f| {
                    let knots = f.density.knots.as_slice();
                    let key = (f.l, knots.len(), knots[0]);
                    if of != Some(key) {
                        of = Some(key);
                        let l = f.l as i32;
                        let ratio = (knots[1] / knots[0]).ln();
                        held = knots
                            .iter()
                            .map(|&r| {
                                R::constant(ratio * r * r * r)
                                    * spherical_bessel(l, R::constant(k * r))
                            })
                            .collect();
                    }
                    let sum: R = held
                        .iter()
                        .zip(f.density.values.as_slice())
                        .map(|(&w, &v)| w * R::constant(v))
                        .sum();
                    R::constant(4. * PI) * sum
                })
                .collect()
        })
        .collect();
    DMatrix::from_fn(functions.len(), count, |p, i| columns[i][p])
}

/// The transform of the Gaussian of multipole `q` and angular momentum `l`.
fn gaussian(l: usize, q: f64, k: f64) -> f64 {
    q * 4. * PI * PI.sqrt() * k.powi(l as i32) * (-k * k / (4. * ALPHA)).exp()
        / (2f64.powi(l as i32 + 1) * gamma_half(l))
}

/// The four-point interpolation of a table on the fine mesh and its derivative.
fn interpolate<R: GridReal>(table: &[R], k: f64) -> (R, R) {
    let i = ((k / STEP) as usize).max(1);
    let t = k / STEP - i as f64;
    let value = [
        -t * (t - 1.) * (t - 2.) / 6.,
        (t + 1.) * (t - 1.) * (t - 2.) / 2.,
        -(t + 1.) * t * (t - 2.) / 2.,
        (t + 1.) * t * (t - 1.) / 6.,
    ];
    let slope = [
        -(3. * t * t - 6. * t + 2.) / 6.,
        (3. * t * t - 4. * t - 1.) / 2.,
        -(3. * t * t - 2. * t - 2.) / 2.,
        (3. * t * t - 1.) / 6.,
    ];
    let at = |w: [f64; 4]| {
        (0..4)
            .map(|j| R::constant(w[j]) * table[i - 1 + j])
            .sum::<R>()
    };
    (at(value), at(slope) * R::constant(1. / STEP))
}

impl<R: GridReal + Erfc> Radials<R> {
    pub(in super::super) fn new(ctx: &Context, aux: &AuxiliaryBasis) -> Result<Self> {
        let (local, numbers) = aux.compensated(ctx, ALPHA)?;
        let top = aux
            .species()
            .iter()
            .flat_map(|s| s.functions.iter().map(|f| f.l))
            .max()
            .unwrap_or(0);
        let nk = (KMAX / DK) as usize + 1;
        let f0 = aux
            .species()
            .iter()
            .zip(&numbers)
            .map(|(s, num)| {
                let all = transforms::<R>(&s.functions, DK, nk);
                let (mut shells, mut first, mut row) = (vec![], 0, 0);
                while first < s.functions.len() {
                    let l = s.functions[first].l;
                    let width = s.functions[first..].iter().take_while(|f| f.l == l).count();
                    let f0 = DMatrix::from_fn(width, nk, |p, i| {
                        let q = num[first + p].moment;
                        all[(first + p, i)] - R::constant(gaussian(l, q, i as f64 * DK))
                    });
                    shells.push(Shell { l, row, f0 });
                    first += width;
                    row += width * (2 * l + 1);
                }
                shells
            })
            .collect();
        let largest = (4. * ALPHA * 27.6).sqrt();
        let count_g = (largest / STEP) as usize + 4;
        let fine = aux
            .species()
            .iter()
            .map(|s| {
                let all = transforms::<R>(&s.functions, STEP, count_g);
                (0..s.functions.len())
                    .map(|p| all.row(p).iter().copied().collect())
                    .collect()
            })
            .collect();
        // Gaunt coefficients by an exact angular quadrature.
        let nlm = count(top);
        let ntop = count(2 * top);
        let mut gaunt = vec![R::ZERO; nlm * nlm * ntop];
        let nodes = gauss_legendre_in::<R>(2 * top + 4)?;
        let nphi = 4 * top + 8;
        let mut ylm = vec![R::ZERO; ntop];
        for &(x, w) in &nodes {
            let s = nalgebra::ComplexField::sqrt(R::ONE - x * x);
            for j in 0..nphi {
                let phi = 2. * PI * j as f64 / nphi as f64;
                let (sin, cos) = (R::constant(phi.sin()), R::constant(phi.cos()));
                harmonics(2 * top, [s * cos, s * sin, x], &mut ylm);
                let w = w * R::constant(2. * PI / nphi as f64);
                for a in 0..nlm {
                    for b in 0..nlm {
                        for c in 0..ntop {
                            gaunt[(a * nlm + b) * ntop + c] += w * ylm[a] * ylm[b] * ylm[c];
                        }
                    }
                }
            }
        }
        Ok(Self {
            f0,
            fine,
            local,
            numbers,
            gaunt,
            top,
        })
    }
}

/// The weights `Gamma` of a metric: real and, off the zone centre, imaginary parts.
pub(in super::super) type Weights<'a, R> = (&'a DMatrix<R>, Option<&'a DMatrix<R>>);

/// The two-center block of one image and, with weights, the gradient of `sum Gamma C` with
/// respect to the separation.
struct Image<R> {
    block: DMatrix<R>,
    slope: [R; 3],
    separation: [f64; 3],
    /// `(cos, sin)` of `q.T`.
    phase: (R, R),
}

/// The vectors of the reciprocal terms: the factors `(F_f, q g)` times their angular parts and
/// atom phases, real and imaginary.
struct Waves<R> {
    fr: DMatrix<R>,
    fi: DMatrix<R>,
    gr: DMatrix<R>,
    gi: DMatrix<R>,
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// `int f0_P v0_Q r^2 dr` for equal `(L, M)` of two functions on one atom.
    fn one_center(&self, radials: &Radials<R>, aux: &AuxiliaryBasis, species: usize) -> DMatrix<R> {
        let functions = &aux.species()[species].functions;
        let total: usize = functions.iter().map(|f| 2 * f.l + 1).sum();
        let mut block = DMatrix::<R>::zeros(total, total);
        let mut r0 = 0;
        for (p, fp) in functions.iter().enumerate() {
            let mut c0 = 0;
            for (q, fq) in functions.iter().enumerate() {
                if fp.l == fq.l {
                    let l = fp.l;
                    let knots = fp.density.knots.as_slice();
                    let last = knots.last().copied().unwrap_or(0.);
                    let step = (knots[1] / knots[0]).ln();
                    let norm = gamma_half(l) / (2. * ALPHA.powf(l as f64 + 1.5));
                    let amplitude = radials.numbers[species][p].moment / norm;
                    let v = &radials.local.species()[species].functions[q].potential;
                    let value: R = v
                        .knots
                        .as_slice()
                        .iter()
                        .zip(v.values.as_slice())
                        .map(|(&r, &v)| {
                            let f = if r <= last {
                                fp.density.value_slope(r).0
                            } else {
                                0.
                            };
                            let g = amplitude * r.powi(l as i32) * (-ALPHA * r * r).exp();
                            (R::constant(f) - R::constant(g))
                                * R::constant(v)
                                * R::constant(step * r * r * r)
                        })
                        .sum();
                    for m in 0..2 * l + 1 {
                        block[(r0 + m, c0 + m)] = value;
                    }
                }
                c0 += 2 * fq.l + 1;
            }
            r0 += 2 * fp.l + 1;
        }
        // Symmetric to rounding by construction; made so.
        (&block + block.transpose()) * R::constant(0.5)
    }

    /// The two-center block of the atoms `(a, b)` at the separation `d` (`R_a - R_b - T`).
    #[allow(clippy::too_many_arguments)]
    fn two_center(
        radials: &Radials<R>,
        aux: &AuxiliaryBasis,
        (sa, sb): (usize, usize),
        (first_a, first_b): (usize, usize),
        (d, phase): ([f64; 3], (R, R)),
        gamma: Option<Weights<R>>,
    ) -> Image<R> {
        let (fa, fb) = (&aux.species()[sa].functions, &aux.species()[sb].functions);
        let rows: usize = fa.iter().map(|f| 2 * f.l + 1).sum();
        let columns: usize = fb.iter().map(|f| 2 * f.l + 1).sum();
        let mut block = DMatrix::<R>::zeros(rows, columns);
        let mut slope = [R::ZERO; 3];
        let top = radials.top;
        let (nlm, ntop) = (count(top), count(2 * top));
        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let unit: [R; 3] = d.map(|v| R::constant(v / dist));
        let mut ylm = vec![R::ZERO; ntop];
        let mut dylm: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; ntop]);
        harmonics(2 * top, unit, &mut ylm);
        if gamma.is_some() {
            let mut value = vec![R::ZERO; ntop];
            harmonics_with_gradient(2 * top, unit, &mut value, &mut dylm);
        }
        let nk = (KMAX / DK) as usize + 1;
        let weight = |i: usize| if i == 0 { 0.5 * DK } else { DK };
        // `j_lambda(k D)` for every order, formed once: the derivative takes the next one.
        let bessel: Vec<Vec<R>> = (0..=2 * top + 1)
            .map(|order| {
                (0..nk)
                    .map(|i| spherical_bessel(order as i32, R::constant(i as f64 * DK * dist)))
                    .collect()
            })
            .collect();
        for lam in 0..=2 * top {
            let value: Vec<R> = (0..nk)
                .map(|i| bessel[lam][i] * R::constant(weight(i)))
                .collect();
            // The factor of `int F F k j_lambda'(k D) dk`.
            let change: Option<Vec<R>> = gamma.map(|_| {
                (0..nk)
                    .map(|i| {
                        if i == 0 {
                            return R::ZERO;
                        }
                        let k = i as f64 * DK;
                        (R::constant(lam as f64) / R::constant(k * dist) * bessel[lam][i]
                            - bessel[lam + 1][i])
                            * R::constant(k * weight(i))
                    })
                    .collect()
            });
            for a in &radials.f0[sa] {
                for b in &radials.f0[sb] {
                    let (lp, lq) = (a.l, b.l);
                    let allowed = lam <= lp + lq
                        && lam + lq >= lp
                        && lam + lp >= lq
                        && (lp + lq + lam) % 2 == 0;
                    if !allowed {
                        continue;
                    }
                    let sign = if ((lp + lam) as i64 - lq as i64).rem_euclid(4) == 0 {
                        1.
                    } else {
                        -1.
                    };
                    let factor = R::constant(2. / PI * sign);
                    // `int F0_P F0_Q w(k) dk` for a radial factor `w`.
                    let integrals = |w: &[R]| {
                        let mut left = a.f0.clone();
                        for (i, &w) in w.iter().enumerate() {
                            left.column_mut(i).iter_mut().for_each(|v| *v *= w);
                        }
                        real_product(&left, &b.f0.transpose())
                    };
                    let radial = integrals(&value);
                    let derivative = change.as_deref().map(integrals);
                    let terms = lam * lam..(lam + 1) * (lam + 1);
                    for m in 0..2 * lp + 1 {
                        for n in 0..2 * lq + 1 {
                            let at = ((lp * lp + m) * nlm + lq * lq + n) * ntop;
                            let angular: R =
                                terms.clone().map(|c| radials.gaunt[at + c] * ylm[c]).sum();
                            let turn: [R; 3] = if gamma.is_some() {
                                std::array::from_fn(|k| {
                                    terms
                                        .clone()
                                        .map(|c| radials.gaunt[at + c] * dylm[k][c])
                                        .sum()
                                })
                            } else {
                                [R::ZERO; 3]
                            };
                            for p in 0..a.f0.nrows() {
                                let r = a.row + p * (2 * lp + 1) + m;
                                for q in 0..b.f0.nrows() {
                                    let c = b.row + q * (2 * lq + 1) + n;
                                    block[(r, c)] += factor * radial[(p, q)] * angular;
                                    if let (Some(gamma), Some(dr)) = (gamma, &derivative) {
                                        // `Re[Gamma e^{iq.T}]`.
                                        let at = (first_a + r, first_b + c);
                                        let held = gamma.0[at] * phase.0
                                            - gamma.1.map_or(R::ZERO, |m| m[at] * phase.1);
                                        let w = held * factor;
                                        for k in 0..3 {
                                            slope[k] += w
                                                * (dr[(p, q)] * angular * unit[k]
                                                    + radial[(p, q)]
                                                        * turn[k]
                                                        * R::constant(1. / dist));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Image {
            block,
            slope,
            separation: d,
            phase,
        }
    }

    /// The metric of the auxiliary functions of the atoms at `centers` under the kernel of these
    /// electrostatics at the wave vector `q` (`None`: the zone centre; the functions are summed
    /// over the images with `e^{iq.T}`); with `gamma`, the forces `dE / dR` and `dE / d eps` of
    /// `E = -1/2 Re sum Gamma M` too. `held` are the compensation numbers of the potentials (their
    /// convention of the `G = 0` value).
    pub(in super::super) fn fit_metric(
        &self,
        grid: &PeriodicGrid<R>,
        radials: &Radials<R>,
        aux: &AuxiliaryBasis,
        held: &[Vec<Compensation>],
        centers: &[[f64; 3]],
        q: Option<[f64; 3]>,
        gamma: Option<Weights<R>>,
    ) -> Metric<R> {
        let atoms = grid.rules.len();
        let naux = aux.len();
        let cell = &self.cell;
        let top = radials.top;
        let nlm = count(top);
        let half = R::constant(0.5);
        let mut out = DMatrix::<R>::zeros(naux, naux);
        let mut imaginary = q.map(|_| DMatrix::<R>::zeros(naux, naux));
        let mut forces = vec![[R::ZERO; 3]; atoms];
        let mut virial = [[R::ZERO; 3]; 3];
        // The first row of every function of every atom.
        let mut first = vec![];
        let mut row = 0;
        for atom in 0..atoms {
            first.push(row);
            row += aux
                .species_of(atom)
                .functions
                .iter()
                .map(|f| 2 * f.l + 1)
                .sum::<usize>();
        }
        // A function and its Gaussian end here.
        let extent = |atom: usize| {
            aux.species_of(atom)
                .functions
                .iter()
                .map(|f| f.density.knots.as_slice().last().copied().unwrap_or(0.))
                .fold((28. / ALPHA).sqrt(), f64::max)
        };
        for a in 0..atoms {
            for b in a..atoms {
                let cut = extent(a) + extent(b);
                let reach: [i64; 3] = std::array::from_fn(|i| {
                    if cell.isolated[i] {
                        0
                    } else {
                        let g = cell.b[i];
                        let length = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                        let apart = (0..3)
                            .map(|c| (centers[a][c] - centers[b][c]).powi(2))
                            .sum::<f64>()
                            .sqrt();
                        1 + ((cut + apart) * length / (2. * PI)).ceil() as i64
                    }
                });
                let mut shifts = vec![];
                for i in -reach[0]..=reach[0] {
                    for j in -reach[1]..=reach[1] {
                        for k in -reach[2]..=reach[2] {
                            // The images `T` and `-T` of one atom have transposed blocks and
                            // the same strain: one of each pair is evaluated.
                            if a == b && (i, j, k) < (0, 0, 0) {
                                continue;
                            }
                            let d: [f64; 3] = std::array::from_fn(|c| {
                                centers[a][c]
                                    - centers[b][c]
                                    - (i as f64 * cell.a[0][c]
                                        + j as f64 * cell.a[1][c]
                                        + k as f64 * cell.a[2][c])
                            });
                            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < cut * cut {
                                let turn = q.map_or(0., |q| {
                                    2. * PI * (q[0] * i as f64 + q[1] * j as f64 + q[2] * k as f64)
                                });
                                let phase = (R::constant(turn.cos()), R::constant(turn.sin()));
                                shifts.push((d, phase));
                            }
                        }
                    }
                }
                let species = (aux.species_index(a), aux.species_index(b));
                let images: Vec<Image<R>> = shifts
                    .par_iter()
                    .map(|&(d, phase)| {
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-16 {
                            Image {
                                block: self.one_center(radials, aux, species.0),
                                slope: [R::ZERO; 3],
                                separation: d,
                                phase,
                            }
                        } else {
                            Self::two_center(
                                radials,
                                aux,
                                species,
                                (first[a], first[b]),
                                (d, phase),
                                gamma,
                            )
                        }
                    })
                    .collect();
                for image in images {
                    let apart = image.separation.iter().any(|&v| v != 0.);
                    let (cos, sin) = image.phase;
                    for i in 0..image.block.nrows() {
                        for j in 0..image.block.ncols() {
                            let v = image.block[(i, j)];
                            let (p, s) = (first[a] + i, first[b] + j);
                            out[(p, s)] += cos * v;
                            // The block of (b, a) of two atoms, and the image `-T` of one, are
                            // the conjugate transposes.
                            if a != b || apart {
                                out[(s, p)] += cos * v;
                            }
                            if let Some(im) = &mut imaginary {
                                im[(p, s)] += sin * v;
                                if a != b || apart {
                                    im[(s, p)] -= sin * v;
                                }
                            }
                        }
                    }
                    // The block of (b, a) doubles a pair of atoms, and the image `-T` that of one
                    // atom; the images of one atom do not move against each other, but their
                    // separations strain.
                    for k in 0..3 {
                        if a != b {
                            forces[a][k] -= image.slope[k];
                            forces[b][k] += image.slope[k];
                        }
                        for j in 0..3 {
                            virial[k][j] -= image.slope[k] * R::constant(image.separation[j]);
                        }
                    }
                }
            }
        }
        // The charges of the `L = 0` functions.
        let mut charge = vec![R::ZERO; naux];
        let y00 = (4. * PI).sqrt();
        let mut row = 0;
        for atom in 0..atoms {
            let species = aux.species_index(atom);
            for (f, n) in aux.species_of(atom).functions.iter().zip(&held[species]) {
                if f.l == 0 {
                    charge[row] = R::constant(y00 * n.moment);
                }
                row += 2 * f.l + 1;
            }
        }
        // The `G = 0` value of a short-range kernel, as in the potentials. (The potentials of a
        // truncated Coulomb kernel carry none, and those of a periodic cell have zero average.)
        let zero = match (q, self.omega) {
            (None, Some(w)) => self.zero_coefficient(w),
            _ => R::ZERO,
        };
        for p in 0..naux {
            for q in 0..naux {
                out[(p, q)] += zero * charge[p] * charge[q];
            }
        }
        // The reciprocal terms.
        let vectors = self.fit_vectors_within(q, 4. * ALPHA * 27.6);
        let both = 4. * PI * vectors.both;
        // `(-i)^l e^{-iG.R}`.
        let phase = |g: [f64; 3], atom: usize, l: usize| {
            let angle =
                -(g[0] * centers[atom][0] + g[1] * centers[atom][1] + g[2] * centers[atom][2]);
            let (s, c) = angle.sin_cos();
            let (re, im) = match l % 4 {
                0 => (c, s),
                1 => (s, -c),
                2 => (-c, -s),
                _ => (-s, c),
            };
            (R::constant(re), R::constant(im))
        };
        // A block of vectors at a time, so that the waves held do not grow with the cell.
        for block in vectors.list.chunks(VECTORS) {
            let ng = block.len();
            let norms: Vec<f64> = block
                .iter()
                .map(|(_, g)| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
                .collect();
            let mut waves = Waves {
                fr: DMatrix::<R>::zeros(naux, ng),
                fi: DMatrix::<R>::zeros(naux, ng),
                gr: DMatrix::<R>::zeros(naux, ng),
                gi: DMatrix::<R>::zeros(naux, ng),
            };
            let mut ylm = vec![R::ZERO; nlm];
            for (ig, (_, g)) in block.iter().enumerate() {
                harmonics(top, g.map(|v| R::constant(v / norms[ig])), &mut ylm);
                let mut row = 0;
                for atom in 0..atoms {
                    let species = aux.species_index(atom);
                    for ((f, n), table) in aux
                        .species_of(atom)
                        .functions
                        .iter()
                        .zip(&radials.numbers[species])
                        .zip(&radials.fine[species])
                    {
                        let l = f.l;
                        let (re, im) = phase(*g, atom, l);
                        let full = interpolate(table, norms[ig]).0;
                        let gauss = R::constant(gaussian(l, n.moment, norms[ig]));
                        for lm in l * l..(l + 1) * (l + 1) {
                            waves.fr[(row, ig)] = re * full * ylm[lm];
                            waves.fi[(row, ig)] = im * full * ylm[lm];
                            waves.gr[(row, ig)] = re * gauss * ylm[lm];
                            waves.gi[(row, ig)] = im * gauss * ylm[lm];
                            row += 1;
                        }
                    }
                }
            }
            let kernels: Vec<_> = block
                .iter()
                .zip(&norms)
                .map(|((_, g), &k)| self.fit_kernel_strain(*g, k * k))
                .collect();
            let coulomb: Vec<R> = kernels.iter().map(|k| R::constant(both * k.bare)).collect();
            let long: Vec<R> = kernels.iter().map(|k| R::constant(both * k.long)).collect();
            let scaled = |m: &DMatrix<R>, w: &[R]| {
                let mut out = m.clone();
                for (ig, &w) in w.iter().enumerate() {
                    out.column_mut(ig).iter_mut().for_each(|v| *v *= w);
                }
                out
            };
            let Waves { fr, fi, gr, gi } = &waves;
            let (gwr, gwi) = (scaled(gr, &coulomb), scaled(gi, &coulomb));
            // `sum_K w conj(a_P) b_Q`: the real and the imaginary part.
            let real = |a: (&DMatrix<R>, &DMatrix<R>), b: (&DMatrix<R>, &DMatrix<R>)| {
                real_product(a.0, &b.0.transpose()) + real_product(a.1, &b.1.transpose())
            };
            let turned = |a: (&DMatrix<R>, &DMatrix<R>), b: (&DMatrix<R>, &DMatrix<R>)| {
                real_product(a.0, &b.1.transpose()) - real_product(a.1, &b.0.transpose())
            };
            let cross = real((fr, fi), (&gwr, &gwi));
            out += &cross + cross.transpose();
            out -= real((gr, gi), (&gwr, &gwi));
            let screened = self.omega.map(|_| (scaled(fr, &long), scaled(fi, &long)));
            if let Some((lr, li)) = &screened {
                out -= real((fr, fi), (lr, li));
            }
            if let Some(im) = &mut imaginary {
                let cross = turned((fr, fi), (&gwr, &gwi));
                *im += &cross - cross.transpose();
                *im -= turned((gr, gi), (&gwr, &gwi));
                if let Some((lr, li)) = &screened {
                    *im -= turned((fr, fi), (lr, li));
                }
            }
            if let Some(gamma) = gamma {
                // Under strain the vectors, their kernels and the transforms move; the phases of the
                // atoms do not. Under a displacement only the phases move.
                // `y = Gamma F`.
                let apply = |a: &DMatrix<R>, b: &DMatrix<R>| {
                    let (mut re, mut im) = (real_product(gamma.0, a), real_product(gamma.0, b));
                    if let Some(turn) = gamma.1 {
                        re -= real_product(turn, b);
                        im += real_product(turn, a);
                    }
                    (re, im)
                };
                let (yfr, yfi) = apply(fr, fi);
                let (ygr, ygi) = apply(gr, gi);
                let mut y = vec![R::ZERO; nlm];
                let mut dy: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; nlm]);
                for (ig, (_, g)) in block.iter().enumerate() {
                    let k = norms[ig];
                    harmonics_with_gradient(top, g.map(|v| R::constant(v / k)), &mut y, &mut dy);
                    let kernel = &kernels[ig];
                    let mut row = 0;
                    for atom in 0..atoms {
                        let species = aux.species_index(atom);
                        for ((f, n), table) in aux
                            .species_of(atom)
                            .functions
                            .iter()
                            .zip(&radials.numbers[species])
                            .zip(&radials.fine[species])
                        {
                            let l = f.l;
                            let (ff, dff) = interpolate(table, k);
                            let gauss = gaussian(l, n.moment, k);
                            let dgauss = gauss * (l as f64 / k - k / (2. * ALPHA));
                            let (pr, pi) = phase(*g, atom, l);
                            for lm in l * l..(l + 1) * (l + 1) {
                                let at = (row, ig);
                                let cross = fr[at] * ygr[at]
                                    + fi[at] * ygi[at]
                                    + gr[at] * yfr[at]
                                    + gi[at] * yfi[at]
                                    - gr[at] * ygr[at]
                                    - gi[at] * ygi[at];
                                let screened = fr[at] * yfr[at] + fi[at] * yfi[at];
                                // `d M_PQ / d R_P`: `conj(-iG x) y` has the real part
                                // `-G (x_r y_i - x_i y_r)`.
                                let turned = (fr[at] * ygi[at] - fi[at] * ygr[at])
                                    + (gr[at] * yfi[at] - gi[at] * yfr[at])
                                    - (gr[at] * ygi[at] - gi[at] * ygr[at]);
                                let turned_screened = fr[at] * yfi[at] - fi[at] * yfr[at];
                                let value = -(coulomb[ig] * turned - long[ig] * turned_screened);
                                for d in 0..3 {
                                    forces[atom][d] -= value * R::constant(g[d]);
                                }
                                // `Re[conj(phase) y]` of the partners.
                                let vg = pr * ygr[at] + pi * ygi[at];
                                let vf = pr * yfr[at] + pi * yfi[at];
                                for i in 0..3 {
                                    for j in 0..3 {
                                        let dk = R::constant(-g[i] * g[j] / k);
                                        let turn = R::constant(-g[i] / k) * dy[j][lm];
                                        let dfp = dff * dk * y[lm] + ff * turn;
                                        let dgp = R::constant(dgauss) * dk * y[lm]
                                            + R::constant(gauss) * turn;
                                        let value = R::constant(both * kernel.dbare[i][j]) * cross
                                            - R::constant(both * kernel.dlong[i][j]) * screened
                                            + R::constant(2.)
                                                * (coulomb[ig] * (dfp * vg + dgp * vf - dgp * vg)
                                                    - long[ig] * dfp * vf);
                                        virial[i][j] -= half * value;
                                    }
                                }
                                row += 1;
                            }
                        }
                    }
                }
            }
        }
        if let (Some(gamma), None) = (gamma, q) {
            if let Some(w) = self.omega {
                let mut sum = R::ZERO;
                for p in 0..naux {
                    for q in 0..naux {
                        sum += gamma.0[(p, q)] * charge[p] * charge[q];
                    }
                }
                let strain = self.zero_strain(w);
                for (i, line) in virial.iter_mut().enumerate() {
                    line[i] -= half * strain * sum;
                }
            }
        }
        Metric {
            metric: out,
            imaginary,
            forces,
            virial,
        }
    }
}
