//! The radial grid a spherical atom is solved on.
//!
//! A nonrelativistic atom lives on the uniform grid of its recipe, `r_i = i h`. A
//! scalar-relativistic or Dirac atom does not: its mass factor `M = 1 + (eps - V)/(2 c^2)` is
//! singular on the scale `r_c = Z / (2 c^2)` of the nucleus (`M'/M -> -1/r` for `r << r_c`, so
//! `3 M'^2 / (4 M^2) -> 3 / (4 r^2)` and the radial wave goes as `r^(gamma + 1/2)`), and the
//! first node of a uniform grid of `1500 Z` points to 30 Bohr is at 0.9 `r_c` (copper) to 7 `r_c`
//! (neon). Measured on the uniform grid, scalar-relativistic, LDA, point nucleus: the total
//! energy is off by 0.36 Ha (Ne), 6.4 Ha (Cu) and 37.5 Ha (Au) at that point count, the valence
//! eigenvalues by 1 to 2 mHa, and nothing converges faster than `h^1.3`.
//!
//! The cure is a grid that resolves `r_c`, at the same point count, and a nucleus of finite size:
//!
//! ```text
//! r(t) = r0 (exp(beta t) - 1),  t_k = k / (N + 1),  k = 1 ... N,  beta = 8,
//! ```
//!
//! whose last node is the last node of the uniform recipe grid (so every recipe node lies inside
//! it) and whose first node is `0.08 / (N + 1)` Bohr (5.3e-6 for neon at 15000 points, 1.8e-6
//! for copper at 43500, 6.8e-7 for gold at 118500). Measured at `beta` 6 and 8 (copper, 3d
//! level at 7250 / 14500 points): 3.6e-4 / 3.2e-5 and 1.2e-5 / 1.8e-6 Ha from the converged
//! value, so 8; the nodes are denser by `beta / N` of the radius, which at the far end of the
//! grid is 8 recipe spacings (`beta r / r_max`): the functional is evaluated on the recipe grid
//! for that reason (see [`super::atom`]). The orbital is carried as `phi = sqrt(r')
//! P` (`r' = dr/dt`, `P = r R`), the symmetric transform in which `int P^2 dr = sum phi^2 dt`
//! and `-W''` is the tridiagonal matrix of [`RadialGrid::stencil`]. The atom is solved there and
//! then handed back on the uniform recipe grid by four-point Lagrange interpolation
//! ([`RadialGrid::to_recipe`]).
use super::{invalid, mixing::density_change, relativity::PotentialTerms, relativity::Treatment};
use mandacaru_math::{radial::gradient, Result};
use std::f64::consts::PI;

/// The stretch `beta` of the map: the spacing at the radius `r` is `beta r / N`, a fixed
/// fraction of it.
pub const STRETCH: f64 = 8.;

/// One Fermi (1e-15 m) in Bohr (CODATA 2022 Bohr radius, 5.29177210544e-11 m).
const FERMI: f64 = 1.0 / 52917.7210544;

/// The radius (Bohr) of the uniform sphere that has the root-mean-square charge radius of the
/// most stable nucleus of atomic number `z`: `<r^2>^(1/2) = (0.836 A^(1/3) + 0.57) fm`, `R =
/// sqrt(5/3) <r^2>^(1/2)`, with the mass number `A` of the valley of stability (`Z = A / (1.98 +
/// 0.0155 A^(2/3))`). The nuclear size moves a valence eigenvalue by 1e-6 Ha (copper) to 2e-4 Ha
/// (gold); a mass number off by a few percent changes that by a few percent of itself.
pub fn nuclear_radius(z: f64) -> f64 {
    let mut a = 2. * z;
    for _ in 0..40 {
        a = z * (1.98 + 0.0155 * a.powf(2. / 3.));
    }
    (5. / 3.0f64).sqrt() * (0.836 * a.cbrt() + 0.57) * FERMI
}

/// The grid, the nucleus and the map between them and the uniform grid of the recipe.
pub struct RadialGrid {
    r: Vec<f64>,
    /// `dr/dt` at the nodes: 1 on the uniform grid, where `t` is the radius.
    jac: Vec<f64>,
    /// `dt`: the step of the uniform grid, or of the variable `t`.
    step: f64,
    stencil: Option<(Vec<f64>, Vec<f64>)>,
    /// The uniform recipe grid `r_i = i h` the atom is reported on.
    recipe: Vec<f64>,
    z: f64,
    /// The radius of the nuclear sphere (`None`: a point nucleus).
    nucleus: Option<f64>,
}

impl RadialGrid {
    /// The grid of `treatment`: uniform for a nonrelativistic atom, mapped, with a finite
    /// nucleus, for a scalar-relativistic or Dirac one. `points` and `r_max` are the recipe's.
    pub fn for_treatment(treatment: Treatment, points: usize, r_max: f64, z: u8) -> Result<Self> {
        if points < 4 {
            return Err(invalid("a radial grid needs at least 4 points"));
        }
        let n = points;
        let h = r_max / (n as f64 + 1.);
        let recipe = (1..=n).map(|i| i as f64 * h).collect::<Vec<_>>();
        let z = z as f64;
        if treatment == Treatment::None {
            return Ok(Self {
                r: recipe.clone(),
                jac: vec![1.; n],
                step: h,
                stencil: None,
                recipe,
                z,
                nucleus: None,
            });
        }
        Ok(Self::mapped(recipe, z, Some(nuclear_radius(z))))
    }

    /// The mapped grid of a nonrelativistic atom with a point nucleus: the exponential map of a
    /// relativistic atom resolves the `1s` cusp, which the uniform grid does not (neon, 4000
    /// points: the total energy is 0.1 Ha high and converges as `h^2`). The atom is reported on
    /// the uniform grid of its recipe, as a relativistic one is.
    pub fn mapped_point_nucleus(points: usize, r_max: f64, z: u8) -> Result<Self> {
        if points < 4 {
            return Err(invalid("a radial grid needs at least 4 points"));
        }
        let h = r_max / (points as f64 + 1.);
        let recipe = (1..=points).map(|i| i as f64 * h).collect::<Vec<_>>();
        Ok(Self::mapped(recipe, z as f64, None))
    }

    fn mapped(recipe: Vec<f64>, z: f64, nucleus: Option<f64>) -> Self {
        let n = recipe.len();
        let dt = 1. / (n as f64 + 1.);
        let beta = STRETCH;
        let r0 = recipe[n - 1] / (beta * n as f64 * dt).exp_m1();
        let r = (1..=n)
            .map(|k| r0 * (beta * k as f64 * dt).exp_m1())
            .collect::<Vec<_>>();
        let jac = (1..=n)
            .map(|k| r0 * beta * (beta * k as f64 * dt).exp())
            .collect::<Vec<_>>();
        let half = (0..=n)
            .map(|k| r0 * beta * (beta * (k as f64 + 0.5) * dt).exp())
            .collect::<Vec<_>>();
        // `-W''` of `phi = sqrt(r') W` in the variable t: the flux form `-(1/r') d/dt (1/r') d/dt`
        // between the half nodes, symmetrized by `sqrt(r')`.
        let dt2 = dt * dt;
        let diagonal = (0..n)
            .map(|i| (1. / half[i] + 1. / half[i + 1]) / (jac[i] * dt2))
            .collect();
        let off = (0..n - 1)
            .map(|i| -1. / ((jac[i] * jac[i + 1]).sqrt() * half[i + 1] * dt2))
            .collect();
        Self {
            r,
            jac,
            step: dt,
            stencil: Some((diagonal, off)),
            recipe,
            z,
            nucleus,
        }
    }

    pub fn r(&self) -> &[f64] {
        &self.r
    }
    /// `dr/dt` at the nodes.
    pub fn jac(&self) -> &[f64] {
        &self.jac
    }
    /// The integration step of the grid's variable.
    pub fn step(&self) -> f64 {
        self.step
    }
    /// The uniform recipe grid the atom is reported on.
    pub fn recipe(&self) -> &[f64] {
        &self.recipe
    }
    pub fn is_mapped(&self) -> bool {
        self.stencil.is_some()
    }
    /// The `(diagonal, off-diagonal)` of `-d^2/dr^2` on `phi`; `None` on the uniform grid.
    pub fn stencil(&self) -> Option<(&[f64], &[f64])> {
        self.stencil
            .as_ref()
            .map(|(d, o)| (d.as_slice(), o.as_slice()))
    }
    /// The spacing between node `b` and node `b + 1` (Bohr).
    pub fn gap(&self, b: usize) -> f64 {
        if self.is_mapped() {
            self.r[b + 1] - self.r[b]
        } else {
            self.step
        }
    }
    /// The uniform grid of the recipe this grid reports on, as a grid of its own (the grid
    /// itself when it is uniform): the one the exchange-correlation functional is evaluated on.
    pub fn uniform(&self) -> Result<RadialGrid> {
        let n = self.recipe.len();
        let h = self.recipe[0];
        RadialGrid::for_treatment(Treatment::None, n, h * (n as f64 + 1.), self.z as u8)
    }

    /// `4 pi r^2 dr/dt`: the volume of a shell per unit of the grid's variable, so that
    /// `n(r) = sum f phi^2 / shell` and `int n d^3r = sum n shell step`.
    pub fn shell(&self) -> Vec<f64> {
        self.r
            .iter()
            .zip(&self.jac)
            .map(|(r, j)| 4. * PI * r * r * j)
            .collect()
    }

    /// The nuclear potential at the nodes: `-Z/r`, or inside a finite nucleus
    /// `-Z (3 - (r/R)^2) / (2 R)`.
    pub fn nuclear_potential(&self) -> Vec<f64> {
        self.r
            .iter()
            .map(|&r| match self.nucleus {
                Some(radius) if r < radius => -self.z * (3. - (r / radius).powi(2)) / (2. * radius),
                _ => -self.z / r,
            })
            .collect()
    }

    /// The derivatives of the whole potential `smooth + nuclear` for the relativistic terms, by
    /// differences on the grid (`PotentialTerms` with no separate `-Z/r` part): the point nucleus
    /// cancels the scalar-relativistic Darwin term `V''/2 + V'/r` to the accuracy of the
    /// differences (a relative `(r'/r dt)^2`, 1e-8 at the first node), and the second
    /// derivative of a uniform sphere, which jumps at its edge, is smoothed over the two nodes
    /// around it as the differences smooth it (a closed-form jump made the energy scatter by
    /// 4 mHa between 15000, 30000 and 60000 points for neon, whose nucleus spans 2 to 3 nodes).
    pub fn potential_terms(&self, smooth: &[f64]) -> Result<PotentialTerms> {
        let total = smooth
            .iter()
            .zip(self.nuclear_potential())
            .map(|(a, b)| a + b)
            .collect::<Vec<_>>();
        let first = gradient(&self.r, &total)?;
        let second = gradient(&self.r, &first)?;
        Ok(PotentialTerms {
            z: 0.,
            dv: first.clone(),
            d_smooth: first,
            d2_smooth: second,
        })
    }

    /// Scale an eigenvector of the Euclidean norm 1 to `sum phi^2 step = 1` and fix its sign:
    /// positive at the first node that carries any weight (the first node itself for an s
    /// state; a high-`l` wave is `1e-12` of its peak there and the sign of round-off).
    pub fn normalize(&self, vector: &mut [f64]) {
        let scale = self.step.sqrt();
        let peak = vector.iter().fold(0., |m: f64, v| m.max(v.abs()));
        let flip = vector
            .iter()
            .find(|v| v.abs() > 1e-6 * peak)
            .is_some_and(|v| *v < 0.);
        for v in vector.iter_mut() {
            *v /= scale;
            if flip {
                *v = -*v;
            }
        }
    }

    /// `P = phi / sqrt(r')`: the orbital as `r R` at the nodes.
    pub fn radial_function(&self, phi: &[f64]) -> Vec<f64> {
        phi.iter()
            .zip(&self.jac)
            .map(|(p, j)| p / j.sqrt())
            .collect()
    }

    /// A function of the nodes at the nodes of the recipe grid (four-point Lagrange); the
    /// values themselves on the uniform grid.
    pub fn to_recipe(&self, values: &[f64]) -> Vec<f64> {
        if !self.is_mapped() {
            return values.to_vec();
        }
        let n = self.r.len();
        self.recipe
            .iter()
            .map(|&at| {
                let above = self.r.partition_point(|v| *v <= at);
                let start = above.saturating_sub(2).min(n - 4);
                lagrange(&self.r[start..start + 4], &values[start..start + 4], at)
            })
            .collect()
    }

    /// The density of this grid on the recipe grid holding `electrons`: interpolated, and scaled
    /// so that the recipe grid's own quadrature (`sum 4 pi r^2 n h`, half weight at the end nodes)
    /// counts the electrons, as the uniform grid always did (the interpolated density misses the
    /// charge inside the first recipe node: 1e-4 electrons for copper at 16000 points). The
    /// density of the uniform grid is returned as it is.
    pub fn recipe_density(&self, density: &[f64], electrons: f64) -> Vec<f64> {
        if !self.is_mapped() {
            return density.to_vec();
        }
        let mut on = self.to_recipe(density);
        let h = self.recipe[0];
        let last = self.recipe.len() - 1;
        let charge = self
            .recipe
            .iter()
            .zip(&on)
            .enumerate()
            .map(|(i, (r, n))| 4. * PI * r * r * n * if i == 0 || i == last { 0.5 } else { 1. })
            .sum::<f64>()
            * h;
        for n in on.iter_mut() {
            *n *= electrons / charge;
        }
        on
    }

    /// A function of the recipe grid at the nodes of this grid (four-point Lagrange; the first
    /// value below the first recipe node); the values themselves on the uniform grid.
    pub fn from_recipe(&self, values: &[f64]) -> Vec<f64> {
        if !self.is_mapped() {
            return values.to_vec();
        }
        let n = self.recipe.len();
        let h = self.recipe[0];
        self.r
            .iter()
            .map(|&at| {
                if at <= self.recipe[0] {
                    return values[0];
                }
                let start = ((at / h) as usize).saturating_sub(2).min(n - 4);
                let (x, y) = (&self.recipe[start..start + 4], &values[start..start + 4]);
                lagrange(x, y, at)
            })
            .collect()
    }

    /// How far two densities on this grid are apart, as the SCF loop measures it:
    /// [`mixing::density_change`] on the uniform grid. On the mapped grid the unweighted
    /// `|dn|` is not used: at the innermost nodes (`r ~ 1e-5`, where `phi / max(phi)` is
    /// `1e-6`) the density is `phi^2` of eigenvector entries whose absolute round-off is
    /// 1e-16, a noise of 1e-5 in `n` where `n` is 1e5, which no mixing step can remove; the
    /// radial density `4 pi r^2 n` there is 1e-14.
    pub fn density_change(&self, previous: &[f64], current: &[f64]) -> f64 {
        if !self.is_mapped() {
            return density_change(previous, current, &self.r);
        }
        previous
            .iter()
            .zip(current)
            .zip(&self.r)
            .map(|((p, c), r)| (4. * PI * r * r * (c - p)).abs())
            .fold(0., f64::max)
    }

    /// The `-Z/r` of the recipe grid: the point nucleus the reported atom is described with.
    pub fn recipe_nuclear_potential(&self) -> Vec<f64> {
        self.recipe.iter().map(|r| -self.z / r).collect()
    }
}

/// The cubic through four nodes `x` with values `y`, at `at`.
fn lagrange(x: &[f64], y: &[f64], at: f64) -> f64 {
    (0..4)
        .map(|a| {
            let mut weight = y[a];
            for b in 0..4 {
                if b != a {
                    weight *= (at - x[b]) / (x[a] - x[b]);
                }
            }
            weight
        })
        .sum()
}
