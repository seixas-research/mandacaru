//! Finite-size correction through a size-dependent LDA (Kwee, Zhang and Krakauer, PRL 100,
//! 126404 (2008)): `dE = int n [eps_xc^inf(n) - eps_xc^FS(n, L)] dr`, both on the SAME density.
//!
//! Table I (a1..a3, g1..g4) and Eqs. (3) and (6) agree with arXiv:0711.0921v1. `a3` makes the
//! exchange POTENTIAL continuous at `gamma = r_s(N = 2)` (to the rounding of the table), so
//! the exchange energy per electron jumps there, from `-2.83 / L` to `-1.05 / L` Ry: that is
//! the published functional, not an error. Above `gamma` a region holds less than one electron
//! of each spin and the branch is the self-interaction of a fractional electron; where it
//! carries much of the correction ([`Kzk::reliable`]) the density is not that of an extended
//! system and the number is a diagnostic.
//!
//! The parametrization is in Rydberg; every public energy is Hartree except the functions
//! suffixed `_rydberg`. The infinite-size correlation is the continuity-fixed Perdew-Zunger
//! form of `models::xc::lda_terms` (not the literature constants below `r_s = 1`).
//! `kzk` streams over the density: it allocates nothing, so there is nothing to reserve.
use super::{lit, FiniteReal, Scope};
use crate::invalid;
use mandacaru_math::{Real, Result};
use mandacaru_models::xc::lda_terms_in;
use nalgebra::ComplexField;
use std::f64::consts::PI;

/// Hartree per Rydberg.
pub const HARTREE_PER_RYDBERG: f64 = 0.5;
/// Densities at or below this are vacuum and contribute nothing (as in the old code).
pub const DENSITY_FLOOR: f64 = 1e-12;
/// `a_1..a_3` of Eq. (3), Table I, Rydberg.
pub const A1: f64 = -2.2037;
pub const A2: f64 = 0.4710;
pub const A3: f64 = -0.0150;
/// `g_1..g_4` of Eq. (6), Table I, Rydberg.
pub const G1: f64 = 0.1182;
pub const G2: f64 = 1.1656;
pub const G3: f64 = -5.2884;
pub const G4: f64 = -1.1233;

fn sq<R: FiniteReal>(x: R) -> R {
    ComplexField::powi(x, 2)
}
fn cube<R: FiniteReal>(x: R) -> R {
    ComplexField::powi(x, 3)
}
fn pow<R: FiniteReal>(x: R, p: f64) -> R {
    ComplexField::powf(x, lit::<R>(p))
}

/// `a_0` of Eq. (3), Rydberg: the Slater constant, computed (-0.9163305866), not rounded.
pub fn a0() -> f64 {
    -0.75 * (9.0 / (4.0 * PI * PI)).powf(1.0 / 3.0) / HARTREE_PER_RYDBERG
}

/// Side of the cube with the volume of the supercell (the paper's prescription), Bohr.
pub fn effective_length<R: FiniteReal>(volume: R) -> R {
    nalgebra::ComplexField::cbrt(volume)
}

pub fn rs_at<R: FiniteReal>(electrons: R, length: R) -> R {
    length * pow(lit::<R>(3.0) / (lit::<R>(4.0 * PI) * electrons), 1.0 / 3.0)
}
/// The densities at which the functional changes branch in a supercell of `volume`:
/// `n = N / Omega` for `N = 12, 2, 1/2` (`r_s = gamma_h`, `gamma`, `gamma_l`).
pub fn branch_densities<R: FiniteReal>(volume: R) -> [R; 3] {
    [12.0, 2.0, 0.5].map(|electrons| lit::<R>(electrons) / volume)
}

fn rs_of_density<R: FiniteReal>(density: R) -> R {
    pow(lit::<R>(3.0) / (lit::<R>(4.0 * PI) * density), 1.0 / 3.0)
}

/// `(e_c, de_c/dr_s)` of the native Perdew-Zunger correlation, Rydberg. The derivative is the
/// exact relation `v_c = e_c - (r_s/3) de_c/dr_s`, not a finite difference.
pub fn pz_correlation_rydberg<R: FiniteReal>(rs: R) -> (R, R) {
    let (_, _, ec, vc) = lda_terms_in(lit::<R>(3.0) / (lit::<R>(4.0 * PI) * cube(rs)));
    let hartree: R = lit(HARTREE_PER_RYDBERG);
    (ec / hartree, lit::<R>(3.0) * (ec - vc) / rs / hartree)
}

/// `g(r_s)` of Eq. (6), Rydberg.
pub fn g_function<R: FiniteReal>(rs: R) -> R {
    lit::<R>(G1) * rs * ComplexField::ln(rs)
        + lit::<R>(G2) * rs
        + lit::<R>(G3) * pow(rs, 1.5)
        + lit::<R>(G4) * rs * rs
}
/// `dg/dr_s`, Rydberg.
pub fn g_derivative<R: FiniteReal>(rs: R) -> R {
    lit::<R>(G1) * (ComplexField::ln(rs) + R::ONE)
        + lit::<R>(G2)
        + lit::<R>(1.5 * G3) * rs.root()
        + lit::<R>(2.0 * G4) * rs
}

/// Infinite-size `e_xc` (Slater exchange plus Perdew-Zunger correlation), Hartree.
pub fn infinite_exchange_correlation<R: FiniteReal>(rs: R) -> R {
    (lit::<R>(a0()) / rs + pz_correlation_rydberg(rs).0) * lit::<R>(HARTREE_PER_RYDBERG)
}

/// Residual of the `a_1/L^2` cancellation in `e_xc`, as a fraction of the term itself, maximum
/// over `rs`. At round-off wherever `r_s <= min(gamma, gamma_h)` (the caller picks the points).
pub fn leading_term_cancellation<R: FiniteReal>(rs: &[R], length: R) -> Result<R> {
    if rs.is_empty() {
        return Err(invalid("leading_term_cancellation needs at least one r_s"));
    }
    let fit = Fit::new(length)?;
    let l3 = cube(length);
    let hartree: R = lit(HARTREE_PER_RYDBERG);
    Ok(rs.iter().fold(R::ZERO, |worst, &r| {
        let term = (lit::<R>(A1) / sq(length)).mag() * r * hartree;
        let without = (lit::<R>(a0()) / r
            + pz_correlation_rydberg(r).0
            + (lit::<R>(A2) / l3) * r * r
            + g_function(r) / l3)
            * hartree;
        let residual = (fit.exchange_correlation(r) - without).mag();
        let floor: R = lit(1e-300);
        let value = residual / if term > floor { term } else { floor };
        if value > worst {
            value
        } else {
            worst
        }
    }))
}

/// The size-dependent functional of one cubic supercell of side `length`: its three density
/// boundaries and the parameter-free intermediate cubic of the correlation.
#[derive(Clone, Copy, Debug)]
pub struct Fit<R = f64> {
    pub length: R,
    /// `r_s(N = 2)`, `r_s(N = 12)`, `r_s(N = 1/2)`.
    pub gamma: R,
    pub gamma_h: R,
    pub gamma_l: R,
    /// `f(r) = (r - gamma_l)^2 [alpha + beta (r - gamma_l)]` on `[gamma_h, gamma_l]`.
    pub alpha: R,
    pub beta: R,
}

impl<R: FiniteReal> Fit<R> {
    pub fn new(length: R) -> Result<Self> {
        if !length.is_finite_value() || length <= R::ZERO {
            return Err(invalid(format!(
                "the supercell length must be finite and positive, got {}",
                length.report()
            )));
        }
        let (gamma, gamma_h, gamma_l) = (
            rs_at(lit(2.0), length),
            rs_at(lit(12.0), length),
            rs_at(lit(0.5), length),
        );
        let mut fit = Self {
            length,
            gamma,
            gamma_h,
            gamma_l,
            alpha: R::ZERO,
            beta: R::ZERO,
        };
        let (value, slope) = fit.high_correlation_rydberg(gamma_h);
        let u = gamma_h - gamma_l; // negative
        fit.beta = (slope - lit::<R>(2.0) * value / u) / (u * u);
        fit.alpha = value / (u * u) - fit.beta * u;
        Ok(fit)
    }

    /// The `r_s <= gamma_h` correlation branch `(value, slope)`, Rydberg.
    pub fn high_correlation_rydberg(&self, rs: R) -> (R, R) {
        let (l2, l3) = (sq(self.length), cube(self.length));
        let (ec, dec) = pz_correlation_rydberg(rs);
        (
            ec - (lit::<R>(A1) / l2) * rs + g_function(rs) / l3,
            dec - lit::<R>(A1) / l2 + g_derivative(rs) / l3,
        )
    }

    /// The intermediate cubic `(value, slope)`, Rydberg.
    pub fn cubic_rydberg(&self, rs: R) -> (R, R) {
        let s = rs - self.gamma_l;
        (
            s * s * (self.alpha + self.beta * s),
            s * (lit::<R>(2.0) * self.alpha + lit::<R>(3.0) * self.beta * s),
        )
    }

    /// Finite-size exchange per electron, Eq. (3), Hartree.
    pub fn exchange(&self, rs: R) -> R {
        let l = self.length;
        let value = if rs <= self.gamma {
            lit::<R>(a0()) / rs + (lit::<R>(A1) / sq(l)) * rs + (lit::<R>(A2) / cube(l)) * sq(rs)
        } else {
            lit::<R>(A3) * ComplexField::powi(l, 5) / ComplexField::powi(rs, 6)
        };
        value * lit::<R>(HARTREE_PER_RYDBERG)
    }

    /// Finite-size correlation per electron, Eq. (6), Hartree. `ec_rydberg` is the infinite-size
    /// correlation at `rs`; it is read only on the `r_s <= gamma_h` branch.
    fn correlation_with(&self, rs: R, ec_rydberg: R) -> R {
        let value = if rs <= self.gamma_h {
            let (l2, l3) = (sq(self.length), cube(self.length));
            ec_rydberg - (lit::<R>(A1) / l2) * rs + g_function(rs) / l3
        } else if rs <= self.gamma_l {
            self.cubic_rydberg(rs).0
        } else {
            R::ZERO
        };
        value * lit::<R>(HARTREE_PER_RYDBERG)
    }
    pub fn correlation(&self, rs: R) -> R {
        let ec = if rs <= self.gamma_h {
            pz_correlation_rydberg(rs).0
        } else {
            R::ZERO
        };
        self.correlation_with(rs, ec)
    }
    pub fn exchange_correlation(&self, rs: R) -> R {
        self.exchange(rs) + self.correlation(rs)
    }
}

/// How the density is screened: nodes at or below `floor` are vacuum and skipped, and the run
/// refuses when the electron fraction in vacuum (`r_s > gamma_l`, or at or below `floor`)
/// exceeds `max_fraction` (FS-D4: the bound is the caller's, with no default).
#[derive(Clone, Copy, Debug)]
pub struct Vacuum<R = f64> {
    pub floor: R,
    pub max_fraction: R,
}

/// The largest share of the low-density branch (`r_s > gamma`) in a reliable correction,
/// relative to the rest of it. A dense crystal has none; a molecule in a box, or a chain in
/// vacuum, has its correction decided by that branch.
pub const TAIL_SHARE: f64 = 0.1;

/// The correction and the bookkeeping that qualifies it. Energies in Hartree per supercell.
#[derive(Clone, Debug)]
pub struct Kzk<R = f64> {
    /// `xc_infinite - xc_finite`: add to the supercell energy.
    pub correction: R,
    pub xc_infinite: R,
    pub xc_finite: R,
    /// The effective cubic `L`, Bohr.
    pub length: R,
    pub scope: Scope<R>,
    /// `int n` over the whole grid; equals the integrated part plus `electrons_below_floor`.
    pub n_electrons: R,
    pub electrons_below_floor: R,
    pub electrons_beyond_gamma_l: R,
    /// Electrons where the local density holds fewer than two electrons per supercell
    /// (`r_s > gamma`), the branch of Eq. (3) of a fractional electron, and their share of
    /// `correction`.
    pub electrons_beyond_gamma: R,
    pub correction_beyond_gamma: R,
    /// Whether that share is at most [`TAIL_SHARE`] of the rest.
    pub reliable: bool,
    /// `max |l_i - L| / L` over the lattice-vector lengths.
    pub cubic_deviation: R,
    /// Smallest and largest `r_s` that contributed, Bohr.
    pub rs_range: (R, R),
}

impl<R: Real> Kzk<R> {
    pub fn correction_per_cell(&self) -> R {
        self.scope.per_cell(self.correction)
    }
    pub fn corrected_energy_per_cell(&self, energy_per_cell: R) -> R {
        energy_per_cell + self.correction_per_cell()
    }
    pub fn vacuum_fraction(&self) -> R {
        self.electrons_beyond_gamma_l / self.n_electrons
    }
}

/// Neumaier compensated sum.
struct Sum<R> {
    s: R,
    c: R,
}
impl<R: Real> Sum<R> {
    fn new() -> Self {
        Self {
            s: R::ZERO,
            c: R::ZERO,
        }
    }
    fn add(&mut self, v: R) {
        let t = self.s + v;
        self.c += if self.s.mag() >= v.mag() {
            (self.s - t) + v
        } else {
            (v - t) + self.s
        };
        self.s = t;
    }
    fn value(&self) -> R {
        self.s + self.c
    }
}

fn determinant<R: FiniteReal>(c: &[[R; 3]; 3]) -> R {
    c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1])
        - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
        + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0])
}

/// The nodes of the integral: a uniform grid (one node volume) or quadrature weights.
#[derive(Clone, Copy)]
enum Nodes<'a, R> {
    Uniform(R),
    Weighted(&'a [R]),
}

/// The screening of one integration.
struct Screen<R> {
    floor: R,
    check_covered: bool,
    max_vacuum_fraction: Option<R>,
}

fn integrate<R: FiniteReal>(
    density: &[R],
    nodes: Nodes<'_, R>,
    cell: &[[R; 3]; 3],
    n_cells: usize,
    screen: Screen<R>,
) -> Result<Kzk<R>> {
    let Screen {
        floor,
        check_covered,
        max_vacuum_fraction,
    } = screen;
    // Below 1e-30 `lda_terms` floors the density, so a smaller floor would change the number.
    if !floor.is_finite_value() || floor < lit::<R>(1e-30) {
        return Err(invalid(format!(
            "the vacuum floor must be finite and at least 1e-30, got {}",
            floor.report()
        )));
    }
    if let Some(frac) = max_vacuum_fraction {
        if !(frac >= R::ZERO && frac <= R::ONE) {
            return Err(invalid(format!(
                "the vacuum fraction bound must lie in [0, 1], got {}",
                frac.report()
            )));
        }
    }
    let bad_nodes = match nodes {
        Nodes::Uniform(dv) => !dv.is_finite_value() || dv <= R::ZERO,
        Nodes::Weighted(w) => w.len() != density.len(),
    };
    if bad_nodes || density.is_empty() {
        return Err(invalid(format!(
            "the node volume must be finite and positive and the density non-empty ({} nodes)",
            density.len()
        )));
    }
    let norms = cell.map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).root());
    let volume = determinant(cell).mag();
    if !volume.is_finite_value() || volume <= lit::<R>(1e-12) * norms[0] * norms[1] * norms[2] {
        return Err(invalid(
            "the supercell lattice vectors must be finite and linearly independent",
        ));
    }
    let scope = Scope::new(n_cells, volume)?;
    if let (true, Nodes::Uniform(dv)) = (check_covered, nodes) {
        let covered = lit::<R>(density.len() as f64) * dv;
        // The rounding of the scalar sets how closely the nodes can be seen to tile the cell.
        let tolerance = if std::mem::size_of::<R>() == 4 {
            1e-4
        } else {
            1e-8
        };
        if (covered - volume).mag() > lit::<R>(tolerance) * volume {
            return Err(invalid(format!(
                "the {} grid nodes of volume {:e} cover {:e} Bohr^3, not the supercell volume {:e}",
                density.len(),
                dv.report(),
                covered.report(),
                volume.report()
            )));
        }
    }
    let length = effective_length(volume);
    let cubic_deviation = norms.iter().fold(R::ZERO, |m, &l| {
        let deviation = (l - length).mag() / length;
        if deviation > m {
            deviation
        } else {
            m
        }
    });
    let fit = Fit::new(length)?;

    let (mut total, mut below, mut beyond) = (Sum::<R>::new(), Sum::<R>::new(), Sum::<R>::new());
    let (mut low, mut tail) = (Sum::<R>::new(), Sum::<R>::new());
    let (mut infinite, mut finite) = (Sum::<R>::new(), Sum::<R>::new());
    let (mut rs_min, mut rs_max, mut kept) = (R::ZERO, R::ZERO, 0usize);
    let hartree: R = lit(HARTREE_PER_RYDBERG);
    for (node, &n) in density.iter().enumerate() {
        if !n.is_finite_value() {
            return Err(invalid(format!(
                "density node {node} is not finite ({}); no correction is computed from it",
                n.report()
            )));
        }
        if n < R::ZERO {
            return Err(invalid(format!(
                "density node {node} is negative ({:e}); no correction is computed from it",
                n.report()
            )));
        }
        // The share of the node: the density itself on a uniform grid (the volume multiplies the
        // sums), density times weight on a quadrature.
        let share = match nodes {
            Nodes::Uniform(_) => n,
            Nodes::Weighted(w) => n * w[node],
        };
        total.add(share);
        if n <= floor {
            below.add(share);
            beyond.add(share);
            continue;
        }
        let rs = rs_of_density(n);
        let (ec, _) = pz_correlation_rydberg(rs);
        let (bulk_xc, sized_xc) = (
            share * (lit::<R>(a0()) / rs + ec) * hartree,
            share * (fit.exchange(rs) + fit.correlation_with(rs, ec)),
        );
        infinite.add(bulk_xc);
        finite.add(sized_xc);
        if rs > fit.gamma {
            low.add(share);
            tail.add(bulk_xc - sized_xc);
        }
        if rs > fit.gamma_l {
            beyond.add(share);
        }
        if kept == 0 {
            (rs_min, rs_max) = (rs, rs);
        }
        if rs < rs_min {
            rs_min = rs;
        }
        if rs > rs_max {
            rs_max = rs;
        }
        kept += 1;
    }
    if kept == 0 {
        return Err(invalid(
            "the density is everywhere at or below the vacuum floor, so there is nothing to integrate; \
             check that the state and grid are the ones the run produced",
        ));
    }
    let dv = match nodes {
        Nodes::Uniform(dv) => dv,
        Nodes::Weighted(_) => R::ONE,
    };
    let n_electrons = total.value() * dv;
    let electrons_beyond_gamma_l = beyond.value() * dv;
    if let Some(max_frac) = max_vacuum_fraction {
        if electrons_beyond_gamma_l > max_frac * n_electrons {
            return Err(invalid(format!(
                "{:.4} of the {:.4} electrons sit in vacuum (r_s above gamma_l = {:.3} Bohr); \
                 the KZK fit leaves its range there and the bound is {}",
                (electrons_beyond_gamma_l / n_electrons).report(),
                n_electrons.report(),
                fit.gamma_l.report(),
                max_frac.report()
            )));
        }
    }
    let (xc_infinite, xc_finite) = (infinite.value() * dv, finite.value() * dv);
    let (correction, tail) = (xc_infinite - xc_finite, tail.value() * dv);
    let reliable = tail.mag() <= lit::<R>(TAIL_SHARE) * (correction - tail).mag();
    Ok(Kzk {
        correction,
        xc_infinite,
        xc_finite,
        length: fit.length,
        scope,
        n_electrons,
        electrons_below_floor: below.value() * dv,
        electrons_beyond_gamma_l,
        electrons_beyond_gamma: low.value() * dv,
        correction_beyond_gamma: tail,
        reliable,
        cubic_deviation,
        rs_range: (rs_min, rs_max),
    })
}

/// Integrate `n (eps_xc^inf - eps_xc^FS)` over a supercell grid with customizable validation.
pub fn kzk_flexible<R: FiniteReal>(
    density: &[R],
    dv: R,
    cell: &[[R; 3]; 3],
    n_cells: usize,
    floor: R,
    check_covered: bool,
    max_vacuum_fraction: Option<R>,
) -> Result<Kzk<R>> {
    let screen = Screen {
        floor,
        check_covered,
        max_vacuum_fraction,
    };
    integrate(density, Nodes::Uniform(dv), cell, n_cells, screen)
}

/// [`kzk_flexible`] on a quadrature (an atom-centered grid): `weights` (Bohr^3) per node, no
/// coverage check.
pub fn kzk_weighted<R: FiniteReal>(
    density: &[R],
    weights: &[R],
    cell: &[[R; 3]; 3],
    n_cells: usize,
    floor: R,
) -> Result<Kzk<R>> {
    let screen = Screen {
        floor,
        check_covered: false,
        max_vacuum_fraction: None,
    };
    integrate(density, Nodes::Weighted(weights), cell, n_cells, screen)
}

/// Integrate `n (eps_xc^inf - eps_xc^FS)` over a supercell grid.
///
/// `density` is the electron density at the grid nodes (Bohr^-3) with node volume `dv`
/// (Bohr^3); the nodes must tile `cell` (rows are lattice vectors, Bohr). A negative, NaN or
/// infinite density, an all-vacuum density, a grid that does not tile the cell, or a vacuum
/// fraction above `vacuum.max_fraction` is an error: nothing is dropped silently.
pub fn kzk<R: FiniteReal>(
    density: &[R],
    dv: R,
    cell: &[[R; 3]; 3],
    n_cells: usize,
    vacuum: Vacuum<R>,
) -> Result<Kzk<R>> {
    kzk_flexible(
        density,
        dv,
        cell,
        n_cells,
        vacuum.floor,
        true,
        Some(vacuum.max_fraction),
    )
}
