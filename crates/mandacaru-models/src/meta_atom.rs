//! A generalized Kohn-Sham spherical atom for a meta-GGA (r2SCAN): the orbitals are the
//! eigenfunctions of a radial equation that carries the derivative of the energy in the
//! orbital kinetic-energy density,
//!
//! ```text
//! tau(r)   = 1/2 sum_i f_i |grad phi_i|^2                (spin summed)
//! H phi_i  = [ -1/2 div (1 + e_tau) grad + v ] phi_i = eps_i phi_i,   e_tau = de/dtau_sigma
//! ```
//!
//! on the radial grid of [`super::radial_grid`] (the uniform grid of the recipe for a
//! nonrelativistic atom, the mapped grid with a finite nucleus for a scalar-relativistic one),
//! with `u = r R`. The kinetic-energy density
//! is built from the orbitals on the grid, on the half-nodes `r_j +- h/2` (`tau_j = f/(8 pi)
//! [p_j sum_b ((R_{b+1} - R_b)/(r_{b+1} - r_b))^2 + l(l+1) R_j^2 / r_j^2]`, `p_j = 1/2` inside
//! the grid and `1` at its two ends), so the term it makes in the orbital equation is *exactly* the
//! derivative of the discrete energy `sum_j W_j e(rho_j, sigma_j, tau_j)` in `u`: a symmetric
//! tridiagonal matrix, the same shape as the kinetic matrix, added to the Hamiltonian of
//! `solve_radial_with`. The energy is therefore stationary in the orbitals of the discrete model
//! (the tests measure it), and the matrix of a state of angular momentum `l` carries
//! `l(l+1) e_tau / (2 r^2)` and no derivative of `e_tau`.
//!
//! Scalar-relativistic: the term is added to the Hamiltonian of the large component `P` that
//! the Koelling-Harmon equation reduces to (the matrix of `P` has the eigenvalue `2 eps`, so
//! the term enters twice), unweighted by the mass `M`. This is an approximation of order
//! `e_tau / c^2` beyond the relativistic terms of the local atom, stated here once: the
//! scalar-relativistic atom of a meta-GGA is the Koelling-Harmon atom of its local potential
//! plus the nonrelativistic kinetic-density operator on `P`. A Dirac treatment is refused.
//!
//! The iterated vector is `[rho; v_xc; mu]`: the Hartree source and the two potentials of the
//! functional. The functional is only ever evaluated at a pair `(rho, tau)` the orbitals made,
//! never at a mixture of two: `tau - tau_W[rho]` is a thousandth of `tau` in a valence tail and
//! `tau_W` is convex in `rho`, so a mixed pair carries a spurious iso-orbital indicator of order
//! one there. The pair is also passed through a diffusion filter fixed in Bohr
//! (`SMOOTHING_WIDTH`), because the orbitals' own `tau` is rough from node to node (forward and
//! backward differences) where `tau_W` is not; `v_xc` and `mu` are the exact transpose of the
//! filter, so the energy stays variational. Measured against the unfiltered fixed point (Cu and
//! Au): the energy moves by less than 1e-6 Ha and the valence eigenvalues by at most 3e-7 Ha.
use super::{
    atom::{Atom, AtomModel, AtomOptions, MAX_L},
    invalid,
    mixing::{PulayMixer, HISTORY},
    radial_grid::RadialGrid,
    relativity::{self, Treatment},
    selection, spherical, xc,
};
use mandacaru_math::{product, Context, Result};
use std::{collections::HashMap, f64::consts::PI};

/// A step whose change exceeds the best one by this factor (and [`RESTART_FLOOR`]) restarts the
/// mixer from the best input.
const RESTART_FACTOR: f64 = 30.;
/// Width (Bohr, standard deviation) of the filter on `(rho, tau)` before the functional sees them.
const SMOOTHING_WIDTH: f64 = 2e-3;
/// The radii (Bohr) between which that filtering is switched on.
const SMOOTHING_FROM: f64 = 3.;
const SMOOTHING_TO: f64 = 5.;
const RESTART_FLOOR: f64 = 1e-1;

/// The smallest step a restart halves the mixing to.
const MIN_MIXING: f64 = 0.02;

/// The kinetic matrix `K = (diagonal, off-diagonal)` of angular momentum `l` on the unit-norm
/// vector `v = phi sqrt(dt)` of a grid (`phi = sqrt(r') P`, `P = r R`): `v^T K v` is
/// `sum_j c_j T_j`, `c_j = W_j e_j / (8 pi)`, `T_j` the stencil of [`orbital_kinetic_density`]
/// in `R_b = v_b / (r_b sqrt(dt r'_b))`.
pub struct KineticWeight {
    c: Vec<f64>,
    /// `1 / (r_j^2 dt r'_j)`: the square of `R_j / v_j` (empty on the uniform grid, whose
    /// stencil is written with the one step `h`, as it always was).
    scale: Vec<f64>,
    h: f64,
}

impl KineticWeight {
    /// `weights` are the quadrature weights `W_j` of `spherical::exchange_correlation` and
    /// `derivative` is `de/dtau` per spin channel at the nodes.
    pub fn new(grid: &RadialGrid, weights: &[f64], derivative: &[f64]) -> Self {
        let h = grid.r()[1] - grid.r()[0];
        if !grid.is_mapped() {
            return Self {
                c: weights
                    .iter()
                    .zip(derivative)
                    .map(|(w, e)| w * e / (8. * PI * h))
                    .collect(),
                scale: Vec::new(),
                h,
            };
        }
        Self {
            c: weights
                .iter()
                .zip(derivative)
                .map(|(w, e)| w * e / (8. * PI))
                .collect(),
            scale: grid
                .r()
                .iter()
                .zip(grid.jac())
                .map(|(r, j)| 1. / (r * r * grid.step() * j))
                .collect(),
            h,
        }
    }

    fn share(&self, j: usize, n: usize) -> f64 {
        if j == 0 || j == n - 1 {
            1.
        } else {
            0.5
        }
    }

    /// The matrix of `l`: `(diagonal, off-diagonal)`.
    pub fn operator(&self, grid: &RadialGrid, l: usize) -> (Vec<f64>, Vec<f64>) {
        let r = grid.r();
        let n = r.len();
        let ll = (l * (l + 1)) as f64;
        let mut diagonal = vec![0.; n];
        let mut off = vec![0.; n - 1];
        if self.scale.is_empty() {
            let h2 = self.h * self.h;
            for b in 0..n - 1 {
                let gamma = self.c[b] * self.share(b, n) + self.c[b + 1] * self.share(b + 1, n);
                diagonal[b] += gamma / (h2 * r[b] * r[b]);
                diagonal[b + 1] += gamma / (h2 * r[b + 1] * r[b + 1]);
                off[b] = -gamma / (h2 * r[b] * r[b + 1]);
            }
            for j in 0..n {
                diagonal[j] += self.c[j] * ll / r[j].powi(4);
            }
            return (diagonal, off);
        }
        for b in 0..n - 1 {
            let gamma = self.c[b] * self.share(b, n) + self.c[b + 1] * self.share(b + 1, n);
            let flux = gamma / (grid.gap(b) * grid.gap(b));
            diagonal[b] += flux * self.scale[b];
            diagonal[b + 1] += flux * self.scale[b + 1];
            off[b] = -flux * (self.scale[b] * self.scale[b + 1]).sqrt();
        }
        for j in 0..n {
            diagonal[j] += self.c[j] * ll * self.scale[j] / (r[j] * r[j]);
        }
        (diagonal, off)
    }
}

/// `tau_j` of one orbital `u = r R` holding `electrons`: `f / (8 pi) T_j` of the module's stencil.
pub fn orbital_kinetic_density(
    r: &[f64],
    u: &[f64],
    l: usize,
    electrons: f64,
    mapped: bool,
) -> Vec<f64> {
    let n = r.len();
    let h = r[1] - r[0];
    let gap = |a: usize, b: usize| if mapped { r[b] - r[a] } else { h };
    let ll = (l * (l + 1)) as f64;
    let radial = (0..n).map(|j| u[j] / r[j]).collect::<Vec<_>>();
    (0..n)
        .map(|j| {
            let forward = if j + 1 < n {
                ((radial[j + 1] - radial[j]) / gap(j, j + 1)).powi(2)
            } else {
                0.
            };
            let backward = if j > 0 {
                ((radial[j] - radial[j - 1]) / gap(j - 1, j)).powi(2)
            } else {
                0.
            };
            let share = if j == 0 || j == n - 1 { 1. } else { 0.5 };
            electrons / (8. * PI)
                * (share * (forward + backward) + ll * radial[j] * radial[j] / (r[j] * r[j]))
        })
        .collect()
}

fn integrate(values: impl Iterator<Item = f64>, n: usize, h: f64) -> f64 {
    values
        .enumerate()
        .map(|(i, v)| v * if i == 0 || i == n - 1 { 0.5 } else { 1. })
        .sum::<f64>()
        * h
}

/// The quadrature weights of `spherical::exchange_correlation`.
pub fn node_weights(r: &[f64]) -> Vec<f64> {
    let n = r.len();
    (0..n)
        .map(|i| {
            let width = if i == 0 {
                0.5 * (r[1] - r[0])
            } else if i == n - 1 {
                0.5 * (r[n - 1] - r[n - 2])
            } else {
                0.5 * (r[i + 1] - r[i - 1])
            };
            4. * PI * r[i] * r[i] * width
        })
        .collect()
}

struct Fields {
    hartree: Vec<f64>,
    vxc: Vec<f64>,
    /// `de/dtau` per spin channel at every node (the weight of the kinetic operator).
    derivative: Vec<f64>,
    /// The exchange-correlation energy.
    exc: f64,
}

/// One sweep of a position-dependent diffusion, `out_i = v_i + a_i (v_{i-1} - 2 v_i + v_{i+1})` with
/// `0 <= a_i <= 1/4` (`a = 1/4` is the `[1 2 1] / 4` filter); the two end nodes are unchanged.
fn sweep(values: &[f64], strength: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut out = values.to_vec();
    for i in 1..n - 1 {
        out[i] = values[i] + strength[i] * (values[i - 1] - 2. * values[i] + values[i + 1]);
    }
    out
}

/// The transpose of [`sweep`].
fn sweep_transpose(values: &[f64], strength: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut out = values.to_vec();
    for i in 1..n - 1 {
        let spread = strength[i] * values[i];
        out[i - 1] += spread;
        out[i] -= 2. * spread;
        out[i + 1] += spread;
    }
    out
}

/// The sweeps that give the filter its width in Bohr, and the strength of each at every node of
/// the uniform grid `uniform` the functional is evaluated on: `2 (sigma / h)^2` sweeps of the
/// `[1 2 1] / 4` filter smooth over `sigma` where the node spacing is `h`, none on a grid
/// already coarser than that. The strength is the plain smoothstep, `a_i = s(r_i) / 4`, `s`
/// going from 0 at `SMOOTHING_FROM` to 1 at `SMOOTHING_TO`: the core and the bonding region are
/// evaluated as they are, the tail through the filter (blending the filtered with the raw value
/// instead would leave a share of the raw roughness in the transition).
///
/// On a mapped `grid` the pair reaches `uniform` interpolated from nodes that are farther apart
/// than `SMOOTHING_WIDTH` in the tail (`beta r / N`: 5e-3 Bohr at 9 Bohr for copper at 14500
/// points), and the roughness of the orbitals' `tau` then has the period of those nodes, not of
/// `uniform`: a filter of `SMOOTHING_WIDTH` leaves it, and the iso-orbital indicator flips in
/// the tail of copper without ever converging (a width of the local node spacing converges in 58
/// iterations at every size, and so does a grid with a finer tail). So the width at a node is
/// the larger of `SMOOTHING_WIDTH` and the spacing of the mapped nodes there.
fn smoothing(grid: &RadialGrid, uniform: &RadialGrid) -> (usize, Vec<f64>) {
    let r = uniform.r();
    let h = uniform.step();
    let ramp = |x: f64| ((x - SMOOTHING_FROM) / (SMOOTHING_TO - SMOOTHING_FROM)).clamp(0., 1.);
    if !grid.is_mapped() {
        let passes = (2. * (SMOOTHING_WIDTH / h).powi(2)).round() as usize;
        let strength = r
            .iter()
            .map(|&x| {
                let t = ramp(x);
                0.25 * t * t * (3. - 2. * t)
            })
            .collect();
        return (passes, strength);
    }
    let spacing = grid.to_recipe(
        &grid
            .jac()
            .iter()
            .map(|j| j * grid.step())
            .collect::<Vec<_>>(),
    );
    // Where the mapped nodes are farther apart than `uniform`'s the interpolant has kinks
    // (a four-point Lagrange polynomial is continuous, not smooth, at its nodes) that the
    // gradient of the functional reads as structure: the filter switches on there if that is
    // before `SMOOTHING_FROM`.
    let from = r
        .iter()
        .zip(&spacing)
        .find(|(_, g)| **g > h)
        .map_or(SMOOTHING_FROM, |(x, _)| x.min(SMOOTHING_FROM));
    let ramp = |x: f64| ((x - from) / (SMOOTHING_TO - SMOOTHING_FROM)).clamp(0., 1.);
    let width = spacing
        .iter()
        .map(|g| g.max(SMOOTHING_WIDTH))
        .collect::<Vec<_>>();
    let widest = r
        .iter()
        .zip(&width)
        .filter(|(x, _)| ramp(**x) > 0.)
        .fold(SMOOTHING_WIDTH, |m, (_, w)| m.max(*w));
    let passes = (2. * (widest / h).powi(2)).round() as usize;
    let strength = r
        .iter()
        .zip(&width)
        .map(|(&x, w)| {
            let t = ramp(x);
            0.25 * t * t * (3. - 2. * t) * (w / widest).powi(2)
        })
        .collect();
    (passes, strength)
}

/// The potentials of one `(density, tau)` pair. The functional is evaluated on the uniform grid
/// of the recipe (see `atom::potentials`): the pair is interpolated onto it, and `v_xc` and
/// `de/dtau` back; the Hartree potential is that of the grid itself.
fn fields(
    ctx: &Context,
    grid: &RadialGrid,
    density: &[f64],
    tau: &[f64],
    functional: &str,
    (relativistic, origin): (bool, bool),
) -> Result<Fields> {
    let hartree = spherical::hartree(ctx, grid.r(), density)?
        .as_slice()
        .to_vec();
    if origin {
        // The point-nucleus atom evaluates the functional on the nodes of its mapped grid, as the
        // local density functional does (see `atom::potentials`): the first node is at
        // `1e-5` bohr, so no shell is missing below it, and the nodes resolve the `1s` cusp that
        // the uniform recipe does not (`Z h = 0.19` for zinc at 4000 points: 78 mHa).
        let physical = density.iter().map(|d| d.max(0.)).collect::<Vec<_>>();
        let kinetic = tau.iter().map(|t| t.max(0.)).collect::<Vec<_>>();
        let meta = spherical::exchange_correlation_meta(
            ctx,
            grid.r(),
            &physical,
            &kinetic,
            functional,
            relativistic,
        )?;
        return Ok(Fields {
            hartree,
            vxc: meta.xc.potential.as_slice().to_vec(),
            derivative: meta.tau_derivative.as_slice().to_vec(),
            exc: meta.xc.energy,
        });
    }
    let physical = grid.to_recipe(&density.iter().map(|d| d.max(0.)).collect::<Vec<_>>());
    let kinetic = grid.to_recipe(&tau.iter().map(|t| t.max(0.)).collect::<Vec<_>>());
    let (vxc, derivative, exc) =
        meta_on_recipe(ctx, grid, &physical, &kinetic, functional, relativistic)?;
    Ok(Fields {
        hartree,
        vxc: grid.from_recipe(&vxc),
        derivative: grid.from_recipe(&derivative),
        exc,
    })
}

/// The meta-GGA of the pair `(rho, tau)` given on the recipe grid of `grid`: the potential, the
/// derivative with respect to `tau` (both on the recipe grid) and the energy.
fn meta_on_recipe(
    ctx: &Context,
    grid: &RadialGrid,
    density: &[f64],
    tau: &[f64],
    functional: &str,
    relativistic: bool,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let physical = density.iter().map(|d| d.max(0.)).collect::<Vec<_>>();
    let kinetic = tau.iter().map(|t| t.max(0.)).collect::<Vec<_>>();
    let uniform = grid.uniform()?;
    let r = uniform.r();
    // The functional sees the orbitals' pair through a diffusion filter of width `SMOOTHING_WIDTH`
    // (`E[F rho, F tau]`; the potentials are the exact transpose, so the orbital equation is the
    // variational one of the energy that is reported). `tau` takes forward and backward
    // differences of the orbital, `tau_W` the centered gradient of the density, and `tau - tau_W`
    // is a thousandth of `tau` in a valence tail: the iso-orbital indicator, and through its
    // gradient term `v_xc` (a second difference, `1 / h^2`), answer to a node-to-node roughness
    // of the orbitals, which the potentials make in turn. The filter removes the modes shorter
    // than a few `SMOOTHING_WIDTH`; the functional of a smooth pair changes by `O(sigma^2)`
    // relative (a shift of 1e-7 Ha in the Cu and Au valence eigenvalues).
    let (passes, strength) = smoothing(grid, &uniform);
    let weights = node_weights(r);
    let smooth = |values: &[f64]| -> Vec<f64> {
        let mut filtered = values.to_vec();
        for _ in 0..passes {
            filtered = sweep(&filtered, &strength);
        }
        filtered
    };
    let rho_in = smooth(&physical);
    let kinetic = smooth(&kinetic);
    let meta =
        spherical::exchange_correlation_meta(ctx, r, &rho_in, &kinetic, functional, relativistic)?;
    // The transpose of `smooth`, in the metric of the quadrature weights.
    let transposed = |values: &[f64]| -> Vec<f64> {
        let mut spread = values
            .iter()
            .zip(&weights)
            .map(|(v, w)| v * w)
            .collect::<Vec<_>>();
        for _ in 0..passes {
            spread = sweep_transpose(&spread, &strength);
        }
        spread.iter().zip(&weights).map(|(x, w)| x / w).collect()
    };
    Ok((
        transposed(meta.xc.potential.as_slice()),
        transposed(meta.tau_derivative.as_slice()),
        meta.xc.energy,
    ))
}

/// The generalized Kohn-Sham atom of a meta-GGA, nonrelativistic or scalar-relativistic.
pub fn solve(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    model: &AtomModel,
    configuration_spec: Option<&[(usize, usize, f64)]>,
    point_mapped: bool,
) -> Result<Atom> {
    if !xc::semilocal_atomic(&model.functional)?.meta() {
        return Err(invalid("the generalized Kohn-Sham atom is for a meta-GGA"));
    }
    let treatment = model.relativity;
    if treatment == Treatment::Dirac {
        return Err(invalid(
            "the Dirac treatment of a meta-GGA atom is not available: use none or scalar",
        ));
    }
    let functional = model.functional.as_str();
    let relativistic = treatment.relativistic_exchange();
    let n = options.points;
    if z == 0
        || z > 118
        || n < 4
        || !options.r_max.is_finite()
        || options.r_max <= 0.
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.
        || !(options.mixing > 0. && options.mixing <= 1.)
        || options.max_iterations == 0
    {
        return Err(invalid("invalid spherical atom or SCF options"));
    }
    let occupations = match configuration_spec {
        Some(v) => v.to_vec(),
        None => {
            selection::relaxed_configuration(ctx, z, functional, treatment, options.r_max, None)?
        }
    };
    if occupations.is_empty()
        || occupations.iter().any(|(nn, l, q)| {
            *nn == 0
                || *l >= *nn
                || *l > MAX_L
                || nn - l > n
                || !q.is_finite()
                || *q <= 0.
                || *q > 2. * (2 * l + 1) as f64
        })
    {
        return Err(invalid("invalid atomic configuration"));
    }
    for (i, state) in occupations.iter().enumerate() {
        if occupations[..i]
            .iter()
            .any(|s| (s.0, s.1) == (state.0, state.1))
        {
            return Err(invalid("duplicate atomic subshell"));
        }
    }
    let memory = ctx.reserve(product(&[occupations.len(), 128])?)?;
    let _workspace = ctx.reserve(product(&[n, 12, 64])?)?;
    let electrons = occupations.iter().map(|s| s.2).sum::<f64>();
    let z_f = z as f64;
    let origin = point_mapped && treatment == Treatment::None;
    let grid = if origin {
        RadialGrid::mapped_point_nucleus(n, options.r_max, z)?
    } else {
        RadialGrid::for_treatment(treatment, n, options.r_max, z)?
    };
    let r = grid.r().to_vec();
    let h = grid.step();
    let shell = grid.shell();
    let nuclear = grid.nuclear_potential();
    let weights = node_weights(&r);

    // Start from the local-density-like screened exponential, and from the orbitals it makes:
    // the first tau is the von Weizsaecker form of that density (a valid nonnegative start).
    let scale = z_f.cbrt().max(1.);
    let mut density = r
        .iter()
        .map(|r| z_f * scale.powi(3) / PI * (-2. * scale * r).exp())
        .collect::<Vec<_>>();
    let charge = integrate((0..n).map(|i| shell[i] * density[i]), n, h);
    for d in density.iter_mut() {
        *d *= z_f / charge.max(1e-30);
    }
    // The first tau: the von Weizsaecker form of the density, a valid nonnegative start.
    let first_tau = {
        let n = r.len();
        (0..n)
            .map(|j| {
                let (a, b) = (j.saturating_sub(1), (j + 1).min(n - 1));
                let g = (density[b] - density[a]) / (r[b] - r[a]);
                if density[j] > 1e-300 {
                    g * g / (8. * density[j])
                } else {
                    0.
                }
            })
            .collect::<Vec<f64>>()
    };

    let mut guesses: HashMap<(usize, usize), f64> = HashMap::new();
    let mut orbitals: Vec<Vec<f64>> = vec![Vec::new(); occupations.len()];
    let mut eigenvalues = vec![0.; occupations.len()];

    // The iterated vector is `[rho; v_xc; mu]`, the Hartree source and the two potentials of the
    // functional: the functional is only ever evaluated at a pair `(rho, tau)` the orbitals made,
    // never at a mixture of two. `tau - tau_W[rho]` is a thousandth of `tau` in a valence tail and
    // `tau_W` is convex in `rho`, so a mixed pair carries a spurious iso-orbital indicator of order
    // one there (and `mu = de/dtau` flips between 0.5 and 0); an orbital-consistent pair does not.
    let start = fields(
        ctx,
        &grid,
        &density,
        &first_tau,
        functional,
        (relativistic, origin),
    )?;
    let mut x = density.clone();
    x.extend_from_slice(&start.vxc);
    x.extend_from_slice(&start.derivative);

    let mut best = (f64::INFINITY, Vec::new(), Vec::new());
    let mut beta = options.mixing;
    let mut mixer = PulayMixer::new(vec![0.; 3 * n], beta, electrons, HISTORY);
    let mut converged = false;
    let mut iterations = 0;
    let mut last = None;
    for iteration in 1..=options.max_iterations {
        // The orbitals of the potentials of `x`.
        let hartree = spherical::hartree(ctx, &r, &x[..n])?.as_slice().to_vec();
        let effective = (0..n)
            .map(|i| nuclear[i] + hartree[i] + x[n + i])
            .collect::<Vec<_>>();
        let terms = if !grid.is_mapped() {
            None
        } else {
            let smooth = (0..n).map(|i| hartree[i] + x[n + i]).collect::<Vec<_>>();
            Some(grid.potential_terms(&smooth)?)
        };
        let kinetic = KineticWeight::new(&grid, &weights, &x[2 * n..]);
        let mut next = vec![0.; n];
        let mut next_tau = vec![0.; n];
        for (index, &(nn, l, q)) in occupations.iter().enumerate() {
            let (diag, off) = kinetic.operator(&grid, l);
            let guess = guesses.get(&(nn, l)).copied();
            let (u, eps) = match terms.as_ref() {
                Some(terms) => relativity::solve_radial_mapped(
                    ctx,
                    &grid,
                    &effective,
                    l,
                    nn - l - 1,
                    (treatment, None),
                    (guess, terms),
                    Some((&diag, &off)),
                )?,
                None => relativity::solve_radial_with(
                    ctx,
                    &r,
                    &effective,
                    l,
                    nn - l - 1,
                    (treatment, None),
                    z_f,
                    (guess, None),
                    Some((&diag, &off)),
                )?,
            };
            guesses.insert((nn, l), eps);
            for i in 0..n {
                next[i] += q * u[i] * u[i] / shell[i];
            }
            for (t, v) in next_tau.iter_mut().zip(orbital_kinetic_density(
                &r,
                &grid.radial_function(&u),
                l,
                q,
                grid.is_mapped(),
            )) {
                *t += v;
            }
            orbitals[index] = u;
            eigenvalues[index] = eps;
        }
        // The functional at the orbitals' own pair.
        let f = fields(
            ctx,
            &grid,
            &next,
            &next_tau,
            functional,
            (relativistic, origin),
        )?;
        let mut output = next.clone();
        output.extend_from_slice(&f.vxc);
        output.extend_from_slice(&f.derivative);
        // The densities and potentials span many orders of magnitude, so the residuals are the
        // charge, the energy `int rho |d v_xc| d^3r` and the energy `int tau |d mu| d^3r` they move
        // (electrons and Hartree): each below the tolerance, and their sum steers the restarts.
        let mut totals = [0.; 3];
        for i in 0..n {
            totals[0] += weights[i] * (output[i] - x[i]).abs();
            totals[1] += weights[i] * next[i] * (output[n + i] - x[n + i]).abs();
            totals[2] += weights[i] * next_tau[i] * (output[2 * n + i] - x[2 * n + i]).abs();
        }
        let total: f64 = totals.iter().sum();
        iterations = iteration;
        last = Some((next, next_tau, f));
        if totals.iter().all(|t| *t < options.tolerance) {
            converged = true;
            break;
        }
        // A step that moves far more than the best one so far has left the basin (the Pulay
        // extrapolation of a stiff core): go back to the best input, forget the history, and take
        // linear steps again, each with half the step of the one before.
        if total < best.0 {
            best = (total, x.clone(), output.clone());
        }
        x = if total > RESTART_FACTOR * best.0 && total > RESTART_FLOOR {
            beta = (0.5 * beta).max(MIN_MIXING);
            mixer = PulayMixer::new(vec![0.; 3 * n], beta, electrons, HISTORY);
            let restarted = best
                .1
                .iter()
                .zip(&best.2)
                .map(|(i, o)| i + beta * (o - i))
                .collect();
            best = (f64::INFINITY, Vec::new(), Vec::new());
            restarted
        } else {
            // The metric of the Pulay residuals: charge, `rho` times the potential, `tau` times mu.
            let (next, next_tau, _) = last.as_ref().expect("an iteration has run");
            let metric = (0..n)
                .map(|i| weights[i])
                .chain((0..n).map(|i| weights[i] * next[i]))
                .chain((0..n).map(|i| weights[i] * next_tau[i]))
                .collect::<Vec<_>>();
            mixer.set_weight(metric);
            mixer.mix(&x, &output)
        };
    }
    // The returned fields are those of the last orbital-consistent pair; the orbitals are the
    // eigenstates of the potentials of the input that made it (the same, to the tolerance).
    let (density, tau, f) = last.expect("at least one iteration");
    let band = occupations
        .iter()
        .zip(&eigenvalues)
        .map(|(s, e)| s.2 * e)
        .sum::<f64>();
    let correction = integrate(
        (0..n).map(|i| (0.5 * f.hartree[i] + f.vxc[i]) * density[i] * shell[i]),
        n,
        h,
    ) + (0..n)
        .map(|i| weights[i] * f.derivative[i] * tau[i])
        .sum::<f64>();
    let energy = band - correction + f.exc;
    // The atom is reported on the uniform grid of the recipe (see `atom::solve_model`): the
    // mapped solve is interpolated onto it, and the kinetic operator is rebuilt there from the
    // interpolated `de/dtau`.
    let on_recipe = |phi: &[f64]| -> Vec<f64> {
        if !grid.is_mapped() {
            return phi.to_vec();
        }
        let mut u = grid.to_recipe(&grid.radial_function(phi));
        relativity::normalize(&mut u, grid.recipe());
        u
    };
    let screening = if grid.is_mapped() {
        f.hartree.iter().zip(&f.vxc).map(|(a, b)| a + b).collect()
    } else {
        Vec::new()
    };
    let density = grid.recipe_density(&density, electrons);
    let hartree = if grid.is_mapped() {
        spherical::hartree(ctx, grid.recipe(), &density)?
            .as_slice()
            .to_vec()
    } else {
        f.hartree.clone()
    };
    // The reported potential and `de/dtau` are those of the reported pair `(rho, tau)`, as they
    // are on the uniform grid (a mapped solve resamples the fields it iterated with).
    let (vxc, tau, derivative) = if grid.is_mapped() {
        let tau = grid
            .to_recipe(&tau)
            .into_iter()
            .map(|t| t.max(0.))
            .collect::<Vec<_>>();
        let (vxc, derivative, _) =
            meta_on_recipe(ctx, &grid, &density, &tau, functional, relativistic)?;
        (vxc, tau, derivative)
    } else {
        (f.vxc.clone(), tau, f.derivative.clone())
    };
    let reported = RadialGrid::for_treatment(Treatment::None, n, options.r_max, z)?;
    let nuclear = reported.nuclear_potential();
    let effective = (0..n)
        .map(|i| nuclear[i] + hartree[i] + vxc[i])
        .collect::<Vec<_>>();
    let kinetic = KineticWeight::new(&reported, &node_weights(reported.r()), &derivative);
    Ok(Atom {
        r: ctx.copy_slice(reported.r())?,
        density: ctx.copy_slice(&density)?,
        hartree: ctx.copy_slice(&hartree)?,
        xc: ctx.copy_slice(&vxc)?,
        effective: ctx.copy_slice(&effective)?,
        screening: ctx.copy_slice(&screening)?,
        orbitals: orbitals
            .iter()
            .map(|u| ctx.copy_slice(&on_recipe(u)))
            .collect::<Result<Vec<_>>>()?,
        eigenvalues,
        occupations,
        j_states: Vec::new(),
        relativity: treatment,
        functional: model.functional.clone(),
        energy,
        converged,
        iterations,
        tau: ctx.copy_slice(&tau)?,
        tau_derivative: ctx.copy_slice(&derivative)?,
        kinetic: Some(kinetic),
        _memory: memory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_math::spline::Cubic;

    fn options(points: usize, r_max: f64) -> AtomOptions {
        AtomOptions {
            points,
            r_max,
            max_iterations: 500,
            tolerance: 1e-9,
            mixing: 0.3,
        }
    }

    fn solve_atom(
        z: u8,
        configuration: &[(usize, usize, f64)],
        treatment: Treatment,
        points: usize,
        r_max: f64,
    ) -> Atom {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let model = AtomModel {
            functional: "r2scan".into(),
            relativity: treatment,
            j_shares: crate::configuration::JShares::LowerFirst,
        };
        solve(
            &ctx,
            z,
            &options(points, r_max),
            &model,
            Some(configuration),
            false,
        )
        .unwrap()
    }

    /// The pieces of the energy of the orbitals alone: kinetic (the plain matrix), nuclear,
    /// Hartree and the meta-GGA of the orbitals' own `(rho, tau)`.
    struct Parts {
        kinetic: f64,
        nuclear: f64,
        hartree: f64,
        xc: f64,
        density: Vec<f64>,
        tau: Vec<f64>,
    }

    impl Parts {
        fn total(&self) -> f64 {
            self.kinetic + self.nuclear + self.hartree + self.xc
        }
    }

    fn parts(z: f64, r: &[f64], orbitals: &[(Vec<f64>, usize, f64)]) -> Parts {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let n = r.len();
        let h = r[1] - r[0];
        let mut kinetic = 0.;
        let mut nuclear = 0.;
        let mut density = vec![0.; n];
        let mut tau = vec![0.; n];
        for (u, l, f) in orbitals {
            let ll = (l * (l + 1)) as f64;
            let norm = u.iter().map(|v| v * v).sum::<f64>() * h;
            let u = u.iter().map(|v| v / norm.sqrt()).collect::<Vec<_>>();
            let mut t = 0.;
            for i in 0..n {
                t += (1. / (h * h) + ll / (2. * r[i] * r[i])) * u[i] * u[i];
                if i + 1 < n {
                    t += -1. / (h * h) * u[i] * u[i + 1];
                }
                nuclear += f * (-z / r[i]) * u[i] * u[i] * h;
                density[i] += f * u[i] * u[i] / (4. * PI * r[i] * r[i]);
            }
            kinetic += f * t * h;
            for (a, b) in tau
                .iter_mut()
                .zip(orbital_kinetic_density(r, &u, *l, *f, false))
            {
                *a += b;
            }
        }
        let w = node_weights(r);
        let hartree = spherical::hartree(&ctx, r, &density).unwrap();
        let hartree = 0.5
            * (0..n)
                .map(|i| w[i] * density[i] * hartree.as_slice()[i])
                .sum::<f64>();
        let xc = spherical::exchange_correlation_meta(&ctx, r, &density, &tau, "r2scan", false)
            .unwrap()
            .xc
            .energy;
        Parts {
            kinetic,
            nuclear,
            hartree,
            xc,
            density,
            tau,
        }
    }

    fn orbital_list(atom: &Atom) -> Vec<(Vec<f64>, usize, f64)> {
        atom.occupations
            .iter()
            .zip(&atom.orbitals)
            .map(|(s, u)| (u.as_slice().to_vec(), s.1, s.2))
            .collect()
    }

    /// `d E_xc[lambda^3 rho(lambda r), lambda^5 tau(lambda r)] / d lambda` at 1.
    fn scaling_derivative(r: &[f64], density: &[f64], tau: &[f64]) -> f64 {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let rho = Cubic::new(
            &ctx,
            ctx.copy_slice(r).unwrap(),
            ctx.copy_slice(density).unwrap(),
        )
        .unwrap();
        let kin = Cubic::new(
            &ctx,
            ctx.copy_slice(r).unwrap(),
            ctx.copy_slice(tau).unwrap(),
        )
        .unwrap();
        let last = r[r.len() - 1];
        let at = |spline: &Cubic, x: f64| -> f64 {
            let x = x.max(r[0]);
            if x >= last {
                0.
            } else {
                spline.value_slope_regular(x, 0).0.max(0.)
            }
        };
        let energy = |lambda: f64| -> f64 {
            let d = r
                .iter()
                .map(|x| lambda.powi(3) * at(&rho, lambda * x))
                .collect::<Vec<_>>();
            let t = r
                .iter()
                .map(|x| lambda.powi(5) * at(&kin, lambda * x))
                .collect::<Vec<_>>();
            spherical::exchange_correlation_meta(&ctx, r, &d, &t, "r2scan", false)
                .unwrap()
                .xc
                .energy
        };
        let delta = 2e-3;
        let f = |s: f64| (energy(1. + s) - energy(1. - s)) / (2. * s);
        (4. * f(delta / 2.) - f(delta)) / 3.
    }

    #[test]
    fn hydrogen_has_no_iso_orbital_deviation() {
        let atom = solve_atom(1, &[(1, 0, 1.)], Treatment::None, 6000, 30.);
        assert!(atom.converged, "iterations {}", atom.iterations);
        let r = atom.r.as_slice();
        let rho = atom.density.as_slice();
        let tau = atom.tau.as_slice();
        let n = r.len();
        let direct = parts(1., r, &orbital_list(&atom));
        eprintln!(
            "H: E={:.8} direct={:.8} eps={:.8} iterations={}",
            atom.energy,
            direct.total(),
            atom.eigenvalues[0],
            atom.iterations
        );
        for (lo, hi) in [(1e-3, 1.), (1e-6, 1e-3), (1e-9, 1e-6)] {
            let mut worst: f64 = 0.;
            let mut at = 0.;
            for j in 1..n - 1 {
                if rho[j] < lo || rho[j] >= hi {
                    continue;
                }
                let g = (rho[j + 1] - rho[j - 1]) / (r[j + 1] - r[j - 1]);
                let tw = g * g / (8. * rho[j]);
                let kf2 = (3. * PI * PI * rho[j]).powf(2. / 3.);
                let alpha = (tau[j] - tw) / (0.3 * kf2 * rho[j] + 0.001 * tw);
                if alpha.abs() > worst {
                    worst = alpha.abs();
                    at = r[j];
                }
            }
            eprintln!("alpha rho in [{lo:e},{hi:e}): max {worst:.3e} at r={at:.3}");
            // The tail only carries the regularization of alpha and the staggered differences.
            let bound = if lo >= 1e-3 { 1e-2 } else { 5e-2 };
            assert!(worst < bound, "alpha {worst} for rho in [{lo:e},{hi:e})");
        }
        // The orbital energy sum and the energy of the orbitals agree to the quadrature offset.
        assert!((atom.energy - direct.total()).abs() < 1e-3);
        assert!((atom.energy + 0.4529).abs() < 1e-3, "{}", atom.energy);
    }

    #[test]
    fn neon_virial_and_stationarity() {
        let mut residuals = Vec::new();
        for points in [3000usize, 6000] {
            let config = [(1, 0, 2.), (2, 0, 2.), (2, 1, 6.)];
            eprintln!("--- Ne points {points}");
            let atom = solve_atom(10, &config, Treatment::None, points, 30.);
            let r = atom.r.as_slice();
            let orbitals = orbital_list(&atom);
            let p = parts(10., r, &orbitals);
            eprintln!(
            "Ne: converged {} iterations {} E={:.8} direct={:.8} (T {:.6} Ene {:.6} EH {:.6} Exc {:.6})",
            atom.converged, atom.iterations, atom.energy, p.total(), p.kinetic, p.nuclear, p.hartree, p.xc
        );
            let dxc = scaling_derivative(r, &p.density, &p.tau);
            let residual = 2. * p.kinetic + p.nuclear + p.hartree + dxc;
            residuals.push(residual);
            eprintln!(
                "virial: 2T+Ene+EH+dExc/dl = {residual:.3e} (2T = {:.4}, dExc/dl = {dxc:.6})",
                2. * p.kinetic
            );
            // stationarity: move the 2p orbital along a smooth function.
            let bump = r
                .iter()
                .map(|x| x.powi(2) * (-1.2 * x).exp())
                .collect::<Vec<_>>();
            let h = r[1] - r[0];
            let energy_at = |lambda: f64| -> f64 {
                let mut moved = orbitals.clone();
                let u = &moved[2].0;
                let norm = u.iter().map(|v| v * v).sum::<f64>() * h;
                let bn = bump.iter().map(|v| v * v).sum::<f64>() * h;
                let mixed = (0..u.len())
                    .map(|i| u[i] / norm.sqrt() + lambda * bump[i] / bn.sqrt())
                    .collect::<Vec<_>>();
                moved[2].0 = mixed;
                parts(10., r, &moved).total()
            };
            let lambda = 1e-2;
            let (plus, minus, zero) = (energy_at(lambda), energy_at(-lambda), energy_at(0.));
            let slope = (plus - minus) / (2. * lambda);
            let curvature = (plus + minus - 2. * zero) / (lambda * lambda);
            eprintln!("stationarity: slope {slope:.3e}, curvature {curvature:.3e}");
            // Quadratic around the converged orbitals; the first-order term is the discretization.
            assert!(curvature > 5., "{curvature}");
            assert!(
                slope.abs() < 0.03 * curvature,
                "{slope} against {curvature}"
            );
        }
        // The virial theorem holds in the continuum: the residual of the radial grid is O(h^2).
        assert!(residuals[1].abs() < 0.15, "{residuals:?}");
        let ratio = residuals[0] / residuals[1];
        assert!((3. ..5.).contains(&ratio), "{residuals:?}");
    }

    /// The one-electron limit r2SCAN is built to reproduce: the spin-polarized hydrogen density
    /// at its exact `tau` (the von Weizsaecker one, alpha = 0) has the exact exchange energy
    /// `-5/16` Ha and no correlation.
    #[test]
    fn hydrogen_exchange_correlation_is_exact_for_one_electron() {
        let n = 20000;
        let h = 40. / (n as f64 + 1.);
        let r = (1..=n).map(|i| i as f64 * h).collect::<Vec<_>>();
        let kind = xc::semilocal_atomic("r2scan").unwrap();
        let mut energy = 0.;
        let w = node_weights(&r);
        for i in 0..n {
            let rho = (-2. * r[i]).exp() / PI;
            let g2 = 4. * rho * rho;
            let tw = g2 / (8. * rho);
            let (f, _) = xc::point_partials(kind, [rho, 0., g2, 0., 0., tw, 0.], false).unwrap();
            energy += w[i] * f;
        }
        eprintln!("H spin-polarized exact density: E_xc = {energy:.8} (exact exchange -0.3125)");
        assert!((energy + 0.3125).abs() < 2e-3);
    }

    #[test]
    fn neon_scalar_relativistic_shift_matches_the_local_atom() {
        let config = [(1, 0, 2.), (2, 0, 2.), (2, 1, 6.)];
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let opts = AtomOptions {
            points: 6000,
            r_max: 30.,
            max_iterations: 400,
            tolerance: 1e-8,
            mixing: 0.3,
        };
        let mut shifts = Vec::new();
        for functional in ["pbe", "r2scan"] {
            let mut totals = Vec::new();
            for treatment in [Treatment::None, Treatment::Scalar] {
                let model = AtomModel {
                    functional: functional.into(),
                    relativity: treatment,
                    j_shares: crate::configuration::JShares::LowerFirst,
                };
                let atom =
                    crate::atom::solve_model(&ctx, 10, &opts, &model, Some(&config), None).unwrap();
                totals.push((
                    atom.energy,
                    atom.eigenvalues.clone(),
                    atom.converged,
                    atom.iterations,
                ));
            }
            eprintln!(
                "{functional}: NR {:.6} SR {:.6} shift {:.6} | 2p NR {:.6} SR {:.6} | converged {} {} iterations {} {}",
                totals[0].0, totals[1].0, totals[1].0 - totals[0].0, totals[0].1[2], totals[1].1[2],
                totals[0].2, totals[1].2, totals[0].3, totals[1].3
            );
            assert!(totals[0].2 && totals[1].2, "{functional} did not converge");
            shifts.push(totals[1].0 - totals[0].0);
        }
        // The scalar-relativistic shift is a property of the core, not of the functional. Measured
        // at 6000 points: -0.1546 (PBE) and -0.1532 (r2SCAN); the nonrelativistic atom is on the
        // uniform grid, whose cusp error (about 15 mHa for neon at 15000 points) is part of the
        // shift, so the bound is the order of the relativistic correction of neon (about -0.13 Ha)
        // and not a digit of it. The uniform grid read -0.46 (no mapped grid: the defect fixed by
        // `radial_grid`).
        assert!(
            shifts.iter().all(|s| (-0.2..-0.1).contains(s))
                && (shifts[0] - shifts[1]).abs() < 0.02 * shifts[0].abs(),
            "{shifts:?}"
        );
    }

    /// The von Weizsaecker `tau` of the radial atom before this module (`exchange_correlation` of
    /// a meta-GGA): its `tau` is four times the true one for a single orbital.
    #[test]
    fn the_weizsaecker_branch_of_the_radial_functional_is_four_times_too_large() {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let n = 20000;
        let h = 40. / (n as f64 + 1.);
        let r = (1..=n).map(|i| i as f64 * h).collect::<Vec<_>>();
        let rho = r.iter().map(|r| (-2. * r).exp() / PI).collect::<Vec<_>>();
        let tw = r
            .iter()
            .map(|r| 0.5 * (-2. * r).exp() / PI)
            .collect::<Vec<_>>();
        // |grad rho|^2 / (8 rho) = 4 rho / 8 = rho / 2 for rho = exp(-2r)/pi.
        let right = spherical::exchange_correlation_meta(&ctx, &r, &rho, &tw, "r2scan", false)
            .unwrap()
            .xc
            .energy;
        let old = spherical::exchange_correlation(&ctx, &r, &rho, "r2scan", false)
            .unwrap()
            .energy;
        eprintln!("unpolarized H density: E_xc with the true tau_W {right:.8}, with the vW branch {old:.8}");
        // E_xc with the true tau_W of the exact one-electron density, and the vW branch's miss.
        assert!((right + 0.26286).abs() < 2e-3, "{right}");
        assert!((old - right).abs() > 0.03, "{old} against {right}");
    }

    /// `E_xc[r2SCAN] - E_xc[PBE]` on the density of a PBE atom, with the orbitals' own `tau`
    /// (the meta-GGA energy at a given density): small, of either sign, nothing like the
    /// ten-percent shifts of the von Weizsaecker branch.
    #[test]
    fn r2scan_minus_pbe_at_the_pbe_density() {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let rows: [(u8, &[(usize, usize, f64)]); 3] = [
            (6, &[(1, 0, 2.), (2, 0, 2.), (2, 1, 2.)]),
            (7, &[(1, 0, 2.), (2, 0, 2.), (2, 1, 3.)]),
            (8, &[(1, 0, 2.), (2, 0, 2.), (2, 1, 4.)]),
        ];
        for (z, configuration) in rows {
            let atom = crate::atom::solve_model(
                &ctx,
                z,
                &options(6000, 30.),
                &AtomModel::nonrelativistic("pbe"),
                Some(configuration),
                None,
            )
            .unwrap();
            let r = atom.r.as_slice();
            let p = parts(z as f64, r, &orbital_list(&atom));
            let pbe = spherical::exchange_correlation(&ctx, r, &p.density, "pbe", false)
                .unwrap()
                .energy;
            let difference = p.xc - pbe;
            eprintln!(
                "Z={z}: E_xc(r2SCAN, tau of the PBE orbitals) - E_xc(PBE) = {difference:+.6} Ha"
            );
            assert!(difference.abs() < 0.1, "Z={z}: {difference}");
        }
    }

    /// Copper 3d9 4s2, scalar-relativistic, with the grid spacing (9.4e-4 Bohr) of the 32000 points
    /// on 30 Bohr where the iteration on a mixed `(rho, tau)` pair stalled: the iso-orbital
    /// indicator of the valence tail, a thousandth of `tau`, flipped `mu` between 0 and 0.5 from one
    /// iteration to the next with the residual stuck at 1e-3 to 1e-4 (24000 points converged, 32000
    /// and 43500 did not). Here it converges to 1e-5 (the strict 1e-7 of the light atoms takes 79
    /// iterations at 43500 points, too long for a unit test), with the electrons counted.
    #[test]
    fn copper_with_a_valence_tail_converges() {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let model = AtomModel {
            functional: "r2scan".into(),
            relativity: Treatment::Scalar,
            j_shares: crate::configuration::JShares::LowerFirst,
        };
        let configuration = [
            (1, 0, 2.),
            (2, 0, 2.),
            (2, 1, 6.),
            (3, 0, 2.),
            (3, 1, 6.),
            (3, 2, 9.),
            (4, 0, 2.),
        ];
        let options = AtomOptions {
            points: 16000,
            r_max: 15.,
            max_iterations: 100,
            tolerance: 1e-5,
            mixing: 0.25,
        };
        let atom = solve(&ctx, 29, &options, &model, Some(&configuration), false).unwrap();
        assert!(
            atom.converged,
            "not converged in {} iterations",
            atom.iterations
        );
        let r = atom.r.as_slice();
        let electrons = integrate(
            (0..r.len()).map(|i| 4. * PI * r[i] * r[i] * atom.density.as_slice()[i]),
            r.len(),
            r[1] - r[0],
        );
        assert!((electrons - 29.).abs() < 1e-5, "{electrons} electrons");
        assert!(atom.energy < -1600., "E = {}", atom.energy);
        assert!(atom.tau_derivative.as_slice().iter().all(|m| m.is_finite()));
        // 3d lies below 4s in the ground-state-like d9 s2 ordering of a neutral Cu atom.
        let level = |n, l| {
            let at = atom
                .occupations
                .iter()
                .position(|s| (s.0, s.1) == (n, l))
                .unwrap();
            atom.eigenvalues[at]
        };
        assert!(level(3, 2) < level(4, 0));
    }
}
