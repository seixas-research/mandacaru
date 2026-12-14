//! The one-center screened terms of the periodic hybrid: what the PAW spheres add to the exact
//! exchange of the grid pair densities and their compensation charges.
//!
//! In a sphere the screened exchange of the grid is replaced by three things, all of them built
//! per species by [`mandacaru_paw::screened_atom::screened`] (the code the molecular hybrid uses):
//!
//! ```text
//! E = -(a/2) sum_s tr(Q_s K[Q_s]) - a V . (Q_up + Q_dn) - a P(Q_up, Q_dn) - a (X0 - V . D0)
//! K[Q] = sum_k lambda_k F_k Q F_k
//! ```
//!
//! For a spinor the spin sum runs over the four blocks `Q_st` (`-(a/2) sum_st tr(Q_ts K[Q_st])`)
//! and `P` is the non-collinear remainder of the vector magnetization of the sphere
//! (`paw::screened_polarization::vector`): `O^a = dP/dQ^a` lifts to the `2p x 2p` operator as
//! `O_uu = O^0 + O^3`, `O_dd = O^0 - O^3`, `O_ud = O^1 - i O^2`, `O_du = O^1 + i O^2`.
//!
//! `Q_s = <p_i| rho_s |p_j>` is the projected density of one spin on the atom's projectors,
//! `Delta W^SR = sum_k lambda_k F_k (x) F_k` the screened one-center tensor, `V` the frozen
//! short-range semilocal exchange potential of the reference atom, `P` the spin-scaling remainder
//! (zero for equal spin densities, so absent from a restricted or a time-reversal-symmetric
//! crystal) and the last term a constant counted once per atom, never per k-point.
//!
//! The species code works in real spherical harmonics; a crystal's projectors carry complex ones
//! (`math::angular::complex`). `Y_lm = sum_m' S[m, m'] R_lm'` rotates the factors once,
//! `F^c = S^* F S^T`, and `V` and `P` (both diagonal in `m`, equal for every `m`) are invariant.
use super::screened_augmentation::{narrow, OneCenter, OneCenterTerms};
use crate::{invalid, real::PeriodicReal};
use mandacaru_math::{raised_tolerance, Context, Real, Result, C64};
use mandacaru_models::noncollinear::component;
use mandacaru_paw::{pair_tables::Projector, screened_atom::ScreenedAtom};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix = DMatrix<C64>;

/// `S[m, m']` of the degree `l`: `Y_lm = sum_m' S[m, m'] R_lm'`, with `R` the real harmonics
/// `math::angular::cartesian` and `Y` the complex ones with the Condon-Shortley phase of
/// `math::angular::complex`. Rows and columns run `m = -l..=l`.
pub fn harmonic_rotation(l: usize) -> Matrix {
    let n = 2 * l + 1;
    let at = |m: i32| (m + l as i32) as usize;
    let mut s = Matrix::zeros(n, n);
    s[(at(0), at(0))] = C64::new(1., 0.);
    let root = std::f64::consts::FRAC_1_SQRT_2;
    for order in 1..=l as i32 {
        let sign = if order % 2 == 0 { 1. } else { -1. };
        s[(at(order), at(order))] = C64::new(sign * root, 0.);
        s[(at(order), at(-order))] = C64::new(0., sign * root);
        s[(at(-order), at(order))] = C64::new(root, 0.);
        s[(at(-order), at(-order))] = C64::new(0., -root);
    }
    s
}

/// One species: the screened terms in the complex-harmonic layout of its projectors.
pub struct Species {
    /// `F^c_k` and their weights.
    factors: Vec<Matrix>,
    weights: Vec<f64>,
    v: Matrix,
    constant: f64,
    atom: ScreenedAtom,
}

impl Species {
    /// `layout` is the projector layout `atom` was built for (real harmonics).
    pub fn new(atom: ScreenedAtom, layout: &[Projector]) -> Self {
        let n = layout.len();
        let mut s = Matrix::zeros(n, n);
        for (i, a) in layout.iter().enumerate() {
            for (j, b) in layout.iter().enumerate() {
                if a.channel == b.channel && a.radial == b.radial {
                    let l = a.l;
                    s[(i, j)] = harmonic_rotation(l)
                        [((a.m + l as i32) as usize, (b.m + l as i32) as usize)];
                }
            }
        }
        let (conjugate, transpose) = (s.conjugate(), s.transpose());
        let factors = atom
            .factors
            .iter()
            .map(|f| &conjugate * f.map(|x| C64::new(x, 0.)) * &transpose)
            .collect();
        Self {
            factors,
            weights: atom.weights.clone(),
            v: atom.v.map(|x| C64::new(x, 0.)),
            constant: atom.constant,
            atom,
        }
    }
    pub fn projectors(&self) -> usize {
        self.v.nrows()
    }
    /// `K[Q] = sum_k lambda_k F_k Q F_k`, in the scalar `R` of `q` (the factors are float64
    /// tables, rounded once).
    fn exchange<R: Real>(&self, q: &DMatrix<Complex<R>>) -> DMatrix<Complex<R>> {
        let mut out = DMatrix::<Complex<R>>::zeros(q.nrows(), q.ncols());
        for (f, w) in self.factors.iter().zip(&self.weights) {
            let f = f.map(narrow::<R>);
            out += (&f * q * &f) * Complex::new(R::constant(*w), R::ZERO);
        }
        out
    }

    /// The frozen short-range potential `V` as the scalar `R`.
    fn potential<R: Real>(&self) -> DMatrix<Complex<R>> {
        self.v.map(narrow::<R>)
    }
}

/// Where one atom's projectors sit in the crystal's `p` and which species it is.
#[derive(Clone, Copy)]
pub struct Sphere {
    pub offset: usize,
    pub species: usize,
}

/// The largest spherical-average magnetization, relative to the charge, a sphere of a
/// time-reversal-symmetric crystal may carry before the crystal is refused. At float32 the
/// limit is raised to 512 roundings (6.1e-5): the ratio integrates the norm `|m|` of the
/// sphere's moment, so the rounding of the four Pauli components never cancels in it (Si on the
/// spin-orbit PBE set measured 4.3e-6 at Gamma and 7.3e-6 on a 2x2x2 mesh at float32, a
/// non-magnetic crystal); float64 keeps `1e-6` as entered.
pub const TIME_REVERSAL_MOMENT: f64 = 1e-6;

/// The one-center model of a crystal, every sphere of it.
pub struct SphereModel {
    species: Vec<Species>,
    spheres: Vec<Sphere>,
    p: usize,
    fraction: f64,
    time_reversal: bool,
}

fn block<R: Real>(
    m: &DMatrix<Complex<R>>,
    row: usize,
    col: usize,
    n: usize,
) -> DMatrix<Complex<R>> {
    m.view((row, col), (n, n)).into_owned()
}
fn real<R: Real>(m: &DMatrix<Complex<R>>) -> DMatrix<R> {
    m.map(|z| z.re)
}

impl SphereModel {
    /// The spheres must tile `p` projectors in order, atom after atom.
    pub fn new(
        species: Vec<Species>,
        spheres: Vec<Sphere>,
        p: usize,
        fraction: f64,
    ) -> Result<Self> {
        let mut next = 0;
        for s in &spheres {
            let n = species
                .get(s.species)
                .ok_or_else(|| invalid("a sphere names an unknown species"))?
                .projectors();
            if s.offset != next {
                return Err(invalid("the spheres' projectors must follow each other"));
            }
            next += n;
        }
        if next != p || !fraction.is_finite() {
            return Err(invalid(format!(
                "the datasets give {next} projectors, the crystal has {p}"
            )));
        }
        Ok(Self {
            species,
            spheres,
            p,
            fraction,
            time_reversal: false,
        })
    }
    /// Declares the spinor densities time-reversal symmetric: no sphere has a magnetization,
    /// so the non-collinear remainder is zero by symmetry and is not evaluated. A sphere that
    /// has grown a spherical-average moment above [`TIME_REVERSAL_MOMENT`] raises instead of
    /// silently dropping the remainder. Without this call the remainder is always evaluated.
    pub fn with_time_reversal(mut self, time_reversal: bool) -> Self {
        self.time_reversal = time_reversal;
        self
    }
    fn size(&self, sphere: &Sphere) -> usize {
        self.species[sphere.species].projectors()
    }
}

impl<R: PeriodicReal> OneCenter<R> for SphereModel {
    fn collinear(
        &self,
        ctx: &Context,
        projected: &[DMatrix<Complex<R>>],
    ) -> Result<OneCenterTerms<R>> {
        let restricted = match projected.len() {
            1 => true,
            2 => false,
            _ => return Err(invalid("one or two spin densities are needed")),
        };
        if projected.iter().any(|m| m.shape() != (self.p, self.p)) {
            return Err(invalid("a projected density must be p x p"));
        }
        let a = R::constant(self.fraction);
        let zero = R::ZERO;
        // The projected matrix of a restricted crystal holds both spins.
        let (share, copies) = if restricted { (0.5, 2.) } else { (1., 1.) };
        let (share, copies) = (R::constant(share), R::constant(copies));
        let mut operators = vec![DMatrix::<Complex<R>>::zeros(self.p, self.p); projected.len()];
        let mut energy = zero;
        for sphere in &self.spheres {
            let (species, n) = (&self.species[sphere.species], self.size(sphere));
            let at = sphere.offset;
            let v = species.potential::<R>();
            let q: Vec<DMatrix<Complex<R>>> = projected
                .iter()
                .map(|m| block(m, at, at, n) * Complex::new(share, zero))
                .collect();
            for (s, q) in q.iter().enumerate() {
                let k = species.exchange(q);
                energy -=
                    copies * a * (R::constant(0.5) * (q * &k).trace().re + (&v * q).trace().re);
                let mut view = operators[s].view_mut((at, at), (n, n));
                view += k + &v;
            }
            energy -= a * R::constant(species.constant);
            if !restricted {
                let terms =
                    R::polarization(&species.atom.polarization, ctx, &real(&q[0]), &real(&q[1]))?;
                energy -= a * terms.energy;
                for (s, d) in [terms.up, terms.down].into_iter().enumerate() {
                    let mut view = operators[s].view_mut((at, at), (n, n));
                    view += d.map(|x| Complex::new(x, zero));
                }
            }
        }
        Ok(OneCenterTerms { energy, operators })
    }

    fn spinor(&self, ctx: &Context, projected: &DMatrix<Complex<R>>) -> Result<OneCenterTerms<R>> {
        let p = self.p;
        if projected.shape() != (2 * p, 2 * p) {
            return Err(invalid("a projected spinor density must be 2p x 2p"));
        }
        let a = R::constant(self.fraction);
        let zero = R::ZERO;
        let mut operator = DMatrix::<Complex<R>>::zeros(2 * p, 2 * p);
        let mut energy = zero;
        for sphere in &self.spheres {
            let (species, n) = (&self.species[sphere.species], self.size(sphere));
            let at = sphere.offset;
            let v = species.potential::<R>();
            let q = |s: usize, t: usize| block(projected, s * p + at, t * p + at, n);
            for s in 0..2 {
                for t in 0..2 {
                    let k = species.exchange(&q(s, t));
                    energy -= R::constant(0.5) * a * (q(t, s) * &k).trace().re;
                    let mut view = operator.view_mut((s * p + at, t * p + at), (n, n));
                    view += k;
                    if s == t {
                        energy -= a * (&v * q(s, s)).trace().re;
                        view += &v;
                    }
                }
            }
            energy -= a * R::constant(species.constant);
            // The Pauli components of this sphere's projected density.
            let whole = DMatrix::<Complex<R>>::from_fn(2 * n, 2 * n, |i, j| {
                q(i / n, j / n)[(i % n, j % n)]
            });
            let pauli: [DMatrix<R>; 4] = std::array::from_fn(|c| real(&component(&whole, n, c)));
            let polarization = &species.atom.polarization;
            if self.time_reversal {
                let ratio = R::magnetization_ratio(polarization, &pauli)?;
                let limit = raised_tolerance::<R>(TIME_REVERSAL_MOMENT, 512).report();
                if ratio > limit {
                    return Err(invalid(format!(
                        "a time-reversal-symmetric spinor crystal has a sphere with a magnetization \
                         {ratio:.2e} of its charge (limit {limit:.0e}); the crystal must not be \
                         flagged time-reversal symmetric"
                    )));
                }
                continue;
            }
            let terms = R::polarization_vector(polarization, ctx, &pauli)?;
            energy -= a * terms.energy;
            let [o0, o1, o2, o3] = terms.operators.map(|o| o.map(|x| Complex::new(x, zero)));
            let i = Complex::new(zero, R::ONE);
            for (s, t, o) in [
                (0, 0, &o0 + &o3),
                (1, 1, &o0 - &o3),
                (0, 1, &o1 - &o2 * i),
                (1, 0, &o1 + &o2 * i),
            ] {
                let mut view = operator.view_mut((s * p + at, t * p + at), (n, n));
                view += o;
            }
        }
        Ok(OneCenterTerms {
            energy,
            operators: vec![operator],
        })
    }
}
