//! What the compensation charges leave of the augmentation density of one atom's projector
//! pairs: the reciprocal-space transforms of the remainder `rho^1_ab - rho~^1_ab - n^_ab`
//! ([`Remainder`]) and the Coulomb energy inside the sphere that the smooth pair densities with
//! their compensation charges do not carry (`mandacaru_paw::onecenter_dataset::onsite_remainder`).
//!
//! The transform of a pair is `sum_LM 4 pi (-i)^L Y_LM(g^) E^(L)_ab(|g|) <Y_LM|ab> exp(-i g.R)`,
//! `E^(L)` the Fourier-Bessel transform of the all-electron minus smooth pair density less the
//! compensation shape that carries its multipole moment. `E^(L)` is tabulated once on a uniform
//! grid in `|g|` and read by linear interpolation: the table step is part of the number, a
//! discretization of the Python era that this port reproduces (two-by-ten-to-the-minus-four of
//! the largest entry against a table four times finer).
use super::shapes::Shapes;
use crate::invalid;
use mandacaru_math::{product, Context, Real, Result};
use mandacaru_paw::{
    multipole::gaunt,
    multipole::gaunt_grid_in,
    multipole::multipole_range,
    multipole_pairs::pair_cut,
    multipole_pairs::radial_moments,
    multipole_pairs::radial_remainder,
    multipole_pairs::Pair,
    onecenter::Basis,
    onecenter::Projector,
    onecenter_dataset::{partials_in, Partial},
    record::PawDataset,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::{collections::BTreeSet, f64::consts::PI, mem::size_of};

/// Step and end (Bohr^-1) of the table of `E^(L)(q)`. The table holds `E^(L)` up to its last point
/// (`REMAINDER_TABLE_MAX` plus two steps, 12.025) and a vector past it raises. The Python era read
/// the last entry there; that is a wrong number, not a convention (extending the table to 13
/// moved the transform of the one frozen vector at 12.717 by 8.5e-3 of the largest entry), and the
/// beyond-multipole remainder has no production caller to depend on it.
pub const REMAINDER_TABLE_STEP: f64 = 0.025;
pub const REMAINDER_TABLE_MAX: f64 = 12.;
/// Inside the table the last cell is read at its upper end at most: a shift of `1e-6` of a step,
/// the number the Python era produced.
const CLAMP: f64 = 1.000001;

/// The columns of the projections `C[:, p]` that hold `atom`'s projectors, given the atom each
/// projector belongs to.
pub fn projector_columns(owners: &[usize], atom: usize) -> Vec<usize> {
    owners
        .iter()
        .enumerate()
        .filter(|(_, &owner)| owner == atom)
        .map(|(p, _)| p)
        .collect()
}

/// One multipole level: the table of `E^(L)_ab(q)` (`points x n x n`) and the angular couplings
/// of each `M` that couples any pair.
struct Level<R: Real> {
    l: usize,
    table: Vec<R>,
    couplings: Vec<(i32, Vec<Complex<R>>)>,
}

/// The transforms of one atom's augmentation remainders, built once.
///
/// The tables are built from the dataset's radial integrals once (in `f64`, the arithmetic of
/// the dataset's own tables) and held in the scalar `R` of the calculation; the transform at a
/// wave vector (the interpolation, the phase, the harmonics, the sum over the levels) runs in `R`.
pub struct Remainder<R: Real = f64> {
    n: usize,
    points: usize,
    center: [R; 3],
    levels: Vec<Level<R>>,
}

impl<R: Real> Remainder<R> {
    /// The tables of `projectors` (this atom's, in the order the pair indices follow) of
    /// `dataset` in the projector `basis`, centered at `center`. The compensation shapes' tables
    /// come from `shapes`, which must hold every `L` the pairs carry for the dataset's radius.
    pub fn new(
        ctx: &Context,
        dataset: &PawDataset,
        shapes: &Shapes,
        basis: Basis,
        projectors: &[Projector],
        center: [f64; 3],
    ) -> Result<Self> {
        if projectors.is_empty() || center.iter().any(|x| !x.is_finite()) {
            return Err(invalid("a remainder needs projectors and a finite center"));
        }
        let n = projectors.len();
        let points = (REMAINDER_TABLE_MAX / REMAINDER_TABLE_STEP) as usize + 2;
        let step = R::constant(REMAINDER_TABLE_STEP);
        let q: Vec<R> = (0..points).map(|i| R::constant(i as f64) * step).collect();
        let partial = partials_in::<R>(dataset)?;
        let radii: Vec<R> = dataset
            .r
            .as_slice()
            .iter()
            .map(|&v| R::constant(v))
            .collect();
        let channel = |l: usize| {
            partial
                .iter()
                .find(|p| p.l == l)
                .ok_or_else(|| invalid(format!("the dataset has no channel l = {l}")))
        };
        let distinct: BTreeSet<usize> = projectors.iter().map(|p| p.l).collect();
        let levels_needed: BTreeSet<usize> = projectors
            .iter()
            .flat_map(|a| projectors.iter().flat_map(|b| multipole_range(a.l, b.l)))
            .collect();
        let _held = ctx.reserve(product(&[
            levels_needed.len(),
            points,
            n * n,
            size_of::<R>(),
        ])?)?;
        let grid = gaunt_grid_in::<R>()?;
        let mut levels = Vec::new();
        for &big in &levels_needed {
            // The compensation shape's transform is a table of the setup (`Shapes`, float64),
            // read at the wave vectors and rounded once.
            let shape = shapes.table(dataset.compensation_radius, big)?;
            let g: Vec<R> = q
                .iter()
                .map(|x| R::constant(shape.at(x.report())))
                .collect();
            // E^(L)(q) for every (l1, l2) that can carry L, in the basis of the projectors.
            let mut radial = std::collections::BTreeMap::new();
            for &l1 in &distinct {
                for &l2 in &distinct {
                    if !multipole_range(l1, l2).contains(&big) {
                        continue;
                    }
                    let (c1, c2) = (channel(l1)?, channel(l2)?);
                    let pair = Pair {
                        r: &radii,
                        r_cut: pair_cut(c1.r_cut, c2.r_cut),
                        ae: [&c1.ae, &c2.ae],
                        smooth: [&c1.ps, &c2.ps],
                        waves: [c1.waves, c2.waves],
                    };
                    // The monopole between a channel and itself is the stored overlap
                    // correction; the rebuilt one agrees only to 1e-8, which the raw basis
                    // amplifies.
                    let delta = if l1 == l2 && big == 0 {
                        c1.overlap.clone()
                    } else {
                        radial_moments(&pair, big)?
                    };
                    let mut e = radial_remainder(ctx, &pair, big, &q, &delta, &g)?;
                    if basis == Basis::Raw {
                        let inverse = |c: &Partial<R>| -> Result<DMatrix<R>> {
                            DMatrix::from_row_slice(c.waves, c.waves, &c.vanderbilt)
                                .try_inverse()
                                .ok_or_else(|| invalid("a singular Vanderbilt matrix"))
                        };
                        let (b1, b2) = (inverse(c1)?, inverse(c2)?);
                        for block in e.chunks_mut(c1.waves * c2.waves) {
                            let m = DMatrix::from_row_slice(c1.waves, c2.waves, block);
                            let t = &b1 * m * b2.transpose();
                            for a in 0..c1.waves {
                                for b in 0..c2.waves {
                                    block[a * c2.waves + b] = t[(a, b)];
                                }
                            }
                        }
                    }
                    radial.insert((l1, l2), (e, c2.waves));
                }
            }
            let mut table = vec![R::ZERO; points * n * n];
            for (a, pa) in projectors.iter().enumerate() {
                for (b, pb) in projectors.iter().enumerate() {
                    if let Some((e, width)) = radial.get(&(pa.l, pb.l)) {
                        let waves1 = channel(pa.l)?.waves;
                        for i in 0..points {
                            table[(i * n + a) * n + b] =
                                e[(i * waves1 + pa.index) * width + pb.index];
                        }
                    }
                }
            }
            let mut couplings = Vec::new();
            for m in -(big as i32)..=big as i32 {
                let mut angular = vec![Complex::new(R::ZERO, R::ZERO); n * n];
                for (a, pa) in projectors.iter().enumerate() {
                    for (b, pb) in projectors.iter().enumerate() {
                        if multipole_range(pa.l, pb.l).contains(&big) {
                            angular[a * n + b] =
                                gaunt([big, pa.l, pb.l], [m, pa.m, pb.m], pa.real, &grid);
                        }
                    }
                }
                if angular.iter().any(|x| x.re.hyp(x.im) != R::ZERO) {
                    couplings.push((m, angular));
                }
            }
            levels.push(Level {
                l: big,
                table,
                couplings,
            });
        }
        Ok(Self {
            n,
            points,
            center: center.map(R::constant),
            levels,
        })
    }

    /// Number of projectors.
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The transforms at `vectors` (Bohr^-1): `out[(a * n + b) * vectors.len() + v]`, `E_ab(g)`
    /// of the unit-coefficient pair density `phi_a^* phi_b`.
    pub fn transforms(&self, vectors: &[[R; 3]], out: &mut [Complex<R>]) -> Result<()> {
        let (n, count) = (self.n, vectors.len());
        if out.len() != n * n * count {
            return Err(invalid("the output holds n * n * vectors entries"));
        }
        let (zero, one) = (R::ZERO, R::ONE);
        let step = R::constant(REMAINDER_TABLE_STEP);
        let reach = R::constant((self.points - 1) as f64) * step;
        let ceiling = R::constant(self.points as f64 - CLAMP);
        let four_pi = R::constant(4.) * R::constant(PI);
        let units = [
            Complex::new(one, zero),
            Complex::new(zero, -one),
            Complex::new(-one, zero),
            Complex::new(zero, one),
        ];
        out.fill(Complex::new(zero, zero));
        for (v, g) in vectors.iter().enumerate() {
            let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).root();
            if norm > reach {
                return Err(invalid(format!(
                    "the remainder table ends at |g| = {:.3} Bohr^-1 and a vector of {:.3} \
                     was asked for: extend REMAINDER_TABLE_MAX",
                    reach.report(),
                    norm.report()
                )));
            }
            let position = norm / step;
            let scale = if position < ceiling {
                position
            } else {
                ceiling
            };
            let low = scale.floor();
            let frac = scale - low;
            let low = low.report() as usize;
            // The zero vector reads as +x; every L > 0 table vanishes there.
            let direction = if norm > zero {
                [g[0] / norm, g[1] / norm, g[2] / norm]
            } else {
                [one, zero, zero]
            };
            let angle = -(g[0] * self.center[0] + g[1] * self.center[1] + g[2] * self.center[2]);
            let phase = Complex::new(angle.cos(), angle.sin());
            for level in &self.levels {
                let unit = units[level.l % 4];
                for (m, angular) in &level.couplings {
                    let harmonic = unit
                        * phase
                        * mandacaru_math::angular::complex(level.l, *m, direction)
                        * four_pi;
                    for ab in 0..n * n {
                        let radial = level.table[low * n * n + ab] * (one - frac)
                            + level.table[(low + 1) * n * n + ab] * frac;
                        out[ab * count + v] += angular[ab] * radial * harmonic;
                    }
                }
            }
        }
        Ok(())
    }
}
