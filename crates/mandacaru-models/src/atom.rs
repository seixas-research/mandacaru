//! Spherical all-electron reference atoms: LDA/PBE, nonrelativistic, scalar-relativistic or
//! Dirac, with density-metric DIIS.
//!
//! The Kohn-Sham problem collapses to one radial equation per subshell for `u = r R`. A
//! uniform grid keeps the nonrelativistic eigenproblem a symmetric tridiagonal matrix whose
//! `k`-th eigenpair is found directly. A relativistic atom solves `models::relativity`'s
//! operator instead (each `j` separately for Dirac), on the mapped grid and finite nucleus of
//! [`RadialGrid`] that resolve the scale `Z / (2 c^2)` the uniform grid does not, and is handed
//! back on the uniform grid of the recipe.
use super::{
    configuration, invalid,
    mixing::{PulayMixer, HISTORY},
    radial_grid::RadialGrid,
    relativity::{self, PotentialTerms, Treatment},
    selection, spherical, xc,
};
use mandacaru_math::{product, Buffer, Context, Reservation, Result};
use std::{collections::HashMap, f64::consts::PI};

/// The largest angular momentum a radial state or a basis function may have: the one owner of
/// this bound, imported from here by every user (no crate re-exports it). The atom's occupied
/// shells, the confined and NAO-AE radial states, `Basis::from_orbitals`, the Gaussian recipes,
/// the PAW dataset's channels and shells refuse more, and the symmetry of a linear molecule
/// samples enough axial rotations to resolve every shell up to it. Not the radial filter's own cap
/// (`filter::MAX_L`, 6), the Hubbard shells' (`hubbard::MAX_L`, 3) or the PAW record parser's
/// (`record::json::MAX_L`, 15, a file-format bound), which are different bounds.
pub const MAX_L: usize = 8;

pub struct AtomOptions {
    pub points: usize,
    pub r_max: f64,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub mixing: f64,
}

/// What is solved: the functional and the radial equation.
pub struct AtomModel {
    pub functional: String,
    pub relativity: Treatment,
    /// How an open subshell is divided between its two `j` (a Dirac atom).
    pub j_shares: configuration::JShares,
}

impl AtomModel {
    pub fn nonrelativistic(functional: &str) -> Self {
        Self {
            functional: functional.to_string(),
            relativity: Treatment::None,
            j_shares: configuration::JShares::LowerFirst,
        }
    }
}

/// One `(n, l, kappa)` level of a Dirac atom.
pub struct JState {
    pub n: usize,
    pub l: usize,
    pub kappa: i32,
    pub occupation: f64,
    pub eigenvalue: f64,
    pub orbital: Buffer<f64>,
}

pub struct Atom {
    pub r: Buffer<f64>,
    pub density: Buffer<f64>,
    pub hartree: Buffer<f64>,
    pub xc: Buffer<f64>,
    pub effective: Buffer<f64>,
    /// The Hartree and exchange-correlation potentials the atom's equation was solved with, at
    /// the nodes of the mapped grid ([`super::radial_grid`]): empty for a nonrelativistic atom
    /// (its grid is the uniform one) and for an atom made of external tables. The all-electron
    /// solves of the generator ([`super::numerov`]) take it, so a reference wave is a state of
    /// the atom's own operator, whose core the uniform grid does not resolve.
    pub screening: Buffer<f64>,
    /// `u = r R` of each `(n, l)` entry of `occupations`; for a Dirac atom the
    /// `(2j+1)`-weighted average of its two `j` levels.
    pub orbitals: Vec<Buffer<f64>>,
    pub eigenvalues: Vec<f64>,
    pub occupations: Vec<(usize, usize, f64)>,
    /// Filled only by `Treatment::Dirac`.
    pub j_states: Vec<JState>,
    pub relativity: Treatment,
    pub functional: String,
    pub energy: f64,
    pub converged: bool,
    pub iterations: usize,
    /// The spin-summed orbital kinetic-energy density `1/2 sum f |grad phi|^2` and the
    /// derivative of the energy in it per spin channel (`de/dtau`): filled only by a meta-GGA
    /// atom (`meta_atom`), empty otherwise.
    pub tau: Buffer<f64>,
    pub tau_derivative: Buffer<f64>,
    /// The orbital-equation operator `tau_derivative` makes (a meta-GGA atom only).
    pub kinetic: Option<super::meta_atom::KineticWeight>,
    pub(crate) _memory: Reservation,
}

fn integrate(values: impl Iterator<Item = f64>, n: usize, h: f64) -> f64 {
    values
        .enumerate()
        .map(|(i, v)| v * if i == 0 || i == n - 1 { 0.5 } else { 1. })
        .sum::<f64>()
        * h
}

/// Hartree and exchange-correlation potentials of `density`, and the XC energy. The density the
/// mixer hands over can dip below zero in the far tail by round-off; the exchange-correlation
/// functional sees it clamped at zero, as it is a density.
fn potentials(
    ctx: &Context,
    grid: &RadialGrid,
    density: &[f64],
    functional: &str,
    (relativistic, origin): (bool, bool),
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let r = grid.r();
    let n = r.len();
    let hartree = spherical::hartree(ctx, r, density)?.as_slice().to_vec();
    let physical = density.iter().map(|d| d.max(0.)).collect::<Vec<_>>();
    // The functional is evaluated on the uniform grid of the recipe whatever the treatment: the
    // mapped grid resolves the nucleus for the radial equation, and a transposed gradient window
    // on its geometric mesh puts a potential of -3.6e6 Ha on the first node of carbon. The
    // density is interpolated onto the recipe grid and the potential back (the nodes below the
    // first recipe node take its value).
    if origin {
        // The converged atom evaluates the functional on the nodes of the mapped grid itself: the
        // cubic interpolation to the recipe grid (a `(Z h)^4` error, 7 mHa for krypton at 4500
        // points, 59 mHa for a zinc PBE energy at 4000) and the missing shell below the first
        // node are both gone. The finite nucleus of a relativistic atom makes a gradient
        // potential ripple at the innermost nodes: see `smooth_gradient_potential`.
        let field = spherical::exchange_correlation(ctx, r, &physical, functional, relativistic)?;
        let shell = grid.shell();
        let exc = integrate(
            (0..n).map(|i| field.per_particle.as_slice()[i] * physical[i] * shell[i]),
            n,
            grid.step(),
        );
        return Ok((hartree, field.potential.as_slice().to_vec(), exc));
    }
    let recipe = grid.recipe();
    let on_recipe = grid
        .to_recipe(&physical)
        .into_iter()
        .map(|d| d.max(0.))
        .collect::<Vec<_>>();
    let field = spherical::exchange_correlation(ctx, recipe, &on_recipe, functional, relativistic)?;
    let h = recipe[0];
    let energy_density = |i: usize| {
        field.per_particle.as_slice()[i] * on_recipe[i] * 4. * PI * recipe[i] * recipe[i]
    };
    let exc = integrate((0..n).map(energy_density), n, h);
    let vxc = grid.from_recipe(field.potential.as_slice());
    Ok((hartree, vxc, exc))
}

/// Nonrelativistic LDA atom.
pub fn solve(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    configuration_spec: Option<&[(usize, usize, f64)]>,
    confinement: Option<&[f64]>,
) -> Result<Atom> {
    solve_functional(ctx, z, options, configuration_spec, confinement, "lda")
}

/// Nonrelativistic atom with the named functional.
pub fn solve_functional(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    configuration_spec: Option<&[(usize, usize, f64)]>,
    confinement: Option<&[f64]>,
    functional: &str,
) -> Result<Atom> {
    solve_model(
        ctx,
        z,
        options,
        &AtomModel::nonrelativistic(functional),
        configuration_spec,
        confinement,
    )
}

/// One orbital: its radial function and eigenvalue, for any treatment.
struct Solver<'a> {
    ctx: &'a Context,
    grid: &'a RadialGrid,
    z: f64,
    treatment: Treatment,
    guesses: HashMap<(usize, usize, i32), f64>,
}

impl Solver<'_> {
    fn state(
        &mut self,
        n: usize,
        l: usize,
        kappa: Option<i32>,
        potential: &[f64],
        terms: Option<&PotentialTerms>,
    ) -> Result<(Vec<f64>, f64)> {
        let key = (n, l, kappa.unwrap_or(0));
        let guess = self.guesses.get(&key).copied();
        let (u, eps) = if self.grid.is_mapped() {
            let terms = terms.ok_or_else(|| invalid("a mapped grid needs the potential terms"))?;
            relativity::solve_radial_mapped(
                self.ctx,
                self.grid,
                potential,
                l,
                n - l - 1,
                (self.treatment, kappa),
                (guess, terms),
                None,
            )?
        } else {
            relativity::solve_radial(
                self.ctx,
                self.grid.r(),
                potential,
                l,
                n - l - 1,
                self.treatment,
                kappa,
                self.z,
                guess,
                terms,
            )?
        };
        self.guesses.insert(key, eps);
        Ok((u, eps))
    }
}

/// Solve the spherical atom of `model` with the variational radial exchange-correlation scheme
/// (the potential differentiates the discrete energy quadrature of
/// `spherical::exchange_correlation`).
pub fn solve_model(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    model: &AtomModel,
    configuration_spec: Option<&[(usize, usize, f64)]>,
    confinement: Option<&[f64]>,
) -> Result<Atom> {
    solve_on(
        ctx,
        z,
        options,
        model,
        configuration_spec,
        confinement,
        false,
    )
}

/// A nonrelativistic atom solved on the mapped grid with a point nucleus
/// ([`RadialGrid::mapped_point_nucleus`]): its total energy converges (below 1 mHa at the
/// default grid) where the uniform grid of [`solve_model`] is 0.1 Ha high for neon. The atom is
/// reported on the uniform grid of the recipe.
pub fn solve_converged(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    functional: &str,
    configuration_spec: Option<&[(usize, usize, f64)]>,
    confinement: Option<&[f64]>,
) -> Result<Atom> {
    solve_model_converged(
        ctx,
        z,
        options,
        &AtomModel::nonrelativistic(functional),
        configuration_spec,
        confinement,
    )
}

/// [`solve_converged`] for the atom of any `model`: a scalar-relativistic or Dirac atom keeps its
/// finite nucleus and mapped grid, and its local-density functional is evaluated on the mapped
/// nodes, and so is a gradient functional (its potential smoothed over a few nodes, see
/// `smooth_gradient_potential`; a meta functional has its own atom). The
/// 1s level of carbon was 1.4 mHa above the converged nonrelativistic one with the relativistic
/// shift of the wrong sign when this was `solve_model`.
pub fn solve_model_converged(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    model: &AtomModel,
    configuration_spec: Option<&[(usize, usize, f64)]>,
    confinement: Option<&[f64]>,
) -> Result<Atom> {
    solve_on(
        ctx,
        z,
        options,
        model,
        configuration_spec,
        confinement,
        true,
    )
}

/// Binomial passes of [`smooth_gradient_potential`].
const GRADIENT_RIPPLE_PASSES: usize = 16;

/// The gradient-corrected potential of a relativistic atom on the mapped grid, smoothed over a
/// few nodes. With the finite nucleus the density of the innermost nodes (`r` of 1e-6 to 1e-4
/// Bohr, where the eigenvector entries carry an absolute round-off of 1e-16 on a density of 1e5)
/// is noisy; the transposed gradient turns that into a ripple of the potential, which the
/// scalar-relativistic terms (first and second differences of the potential on a stretched
/// mesh) amplify: the self-consistent loop of carbon did not converge (the density change stalled
/// near 1e-3, the lowest level drifted 0.25 Ha). The local-density potential has no gradient to
/// transpose and is not touched, nor is a nonrelativistic atom (point nucleus) or an atom on the
/// uniform grid. Sixteen passes of the `[1, 2, 1] / 4` kernel (a width of about three nodes)
/// make carbon, copper and gold converge in 15 to 20 iterations; the total energy moves by
/// 0.06 mHa (carbon) and 2.5 mHa (copper, 1650 Ha) between 8 and 60 passes, and the kernel
/// shrinks with the mesh spacing.
fn smooth_gradient_potential(
    mut potential: Vec<f64>,
    functional: &str,
    treatment: Treatment,
    point_mapped: bool,
) -> Result<Vec<f64>> {
    if !point_mapped
        || treatment == Treatment::None
        || !xc::semilocal_atomic(functional)?.gradient()
    {
        return Ok(potential);
    }
    let n = potential.len();
    for _ in 0..GRADIENT_RIPPLE_PASSES {
        let previous = potential.clone();
        for i in 1..n - 1 {
            potential[i] = 0.25 * (previous[i - 1] + 2. * previous[i] + previous[i + 1]);
        }
    }
    Ok(potential)
}

fn solve_on(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    model: &AtomModel,
    configuration_spec: Option<&[(usize, usize, f64)]>,
    confinement: Option<&[f64]>,
    point_mapped: bool,
) -> Result<Atom> {
    if xc::semilocal_atomic(&model.functional)?.meta() {
        if confinement.is_some() {
            return Err(invalid("a meta-GGA atom has no confinement"));
        }
        return super::meta_atom::solve(ctx, z, options, model, configuration_spec, point_mapped);
    }
    let functional = model.functional.as_str();
    let treatment = model.relativity;
    let relativistic = treatment.relativistic_exchange();
    let dirac = treatment == Treatment::Dirac;
    let n = options.points;
    if z == 0
        || z > 118
        || n < 4
        || n > i32::MAX as usize
        || !options.r_max.is_finite()
        || options.r_max <= 0.
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.
        || !options.mixing.is_finite()
        || options.mixing <= 0.
        || options.mixing > 1.
        || options.max_iterations == 0
    {
        return Err(invalid("invalid spherical atom or SCF options"));
    }
    if confinement.is_some_and(|v| v.len() != n || v.iter().any(|v| !v.is_finite())) {
        return Err(invalid(
            "confinement must be a finite array on the radial grid",
        ));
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
    let _workspace = ctx.reserve(product(&[n, 8, 64])?)?;
    let electrons = occupations.iter().map(|s| s.2).sum::<f64>();
    let z_f = z as f64;
    let grid = if point_mapped && treatment == Treatment::None {
        RadialGrid::mapped_point_nucleus(n, options.r_max, z)?
    } else {
        RadialGrid::for_treatment(treatment, n, options.r_max, z)?
    };
    let r = grid.r().to_vec();
    let h = grid.step();
    let shell = grid.shell();
    let nuclear = grid.nuclear_potential();
    let wall = confinement.map_or_else(|| vec![0.; n], |v| grid.from_recipe(v));

    // Thomas-Fermi-like start: a screened exponential holding Z electrons.
    let scale = z_f.cbrt().max(1.);
    let mut density = r
        .iter()
        .map(|r| z_f * scale.powi(3) / PI * (-2. * scale * r).exp())
        .collect::<Vec<_>>();
    let charge = integrate((0..n).map(|i| shell[i] * density[i]), n, h);
    for d in density.iter_mut() {
        *d *= z_f / charge.max(1e-30);
    }

    let occupations_j = if dirac {
        configuration::split_configuration(&occupations, model.j_shares)
    } else {
        Vec::new()
    };
    // A PAW reference atom (`JShares::Proportional`) has the density of its scalar partial waves,
    // the (2j+1)-weighted average amplitude of the two `j` of each subshell squared, so the
    // potential it hands the dataset is that of the density the dataset reproduces.
    let scalar_density = dirac && model.j_shares == configuration::JShares::Proportional;
    let mut solver = Solver {
        ctx,
        grid: &grid,
        z: z_f,
        treatment,
        guesses: HashMap::new(),
    };
    let mut orbitals: Vec<Vec<f64>> = vec![Vec::new(); occupations.len()];
    let mut eigenvalues = vec![0.; occupations.len()];
    let mut orbitals_j: Vec<Vec<f64>> = vec![Vec::new(); occupations_j.len()];
    let mut eigenvalues_j = vec![0.; occupations_j.len()];
    let weight = shell.iter().map(|s| s * h).collect::<Vec<_>>();
    let mut mixer = PulayMixer::new(weight.clone(), options.mixing, electrons, HISTORY);
    let mut converged = false;
    let mut iterations = 0;
    for iteration in 1..=options.max_iterations {
        let (hartree, vxc, _) = potentials(
            ctx,
            &grid,
            &density,
            functional,
            (relativistic, point_mapped),
        )?;
        let vxc = smooth_gradient_potential(vxc, functional, treatment, point_mapped)?;
        let effective = (0..n)
            .map(|i| nuclear[i] + hartree[i] + vxc[i])
            .collect::<Vec<_>>();
        let walled = (0..n).map(|i| effective[i] + wall[i]).collect::<Vec<_>>();
        let terms = if treatment == Treatment::None && !grid.is_mapped() {
            None
        } else {
            let smooth = (0..n)
                .map(|i| hartree[i] + vxc[i] + wall[i])
                .collect::<Vec<_>>();
            Some(grid.potential_terms(&smooth)?)
        };
        let mut next = vec![0.; n];
        if dirac {
            // Each j is its own radial equation; the (n, l) entries are the (2j+1) average.
            for (index, &(nn, l, kappa, share)) in occupations_j.iter().enumerate() {
                let (u, eps) = solver.state(nn, l, Some(kappa), &walled, terms.as_ref())?;
                if share > 0. && !scalar_density {
                    for i in 0..n {
                        next[i] += share * u[i] * u[i] / shell[i];
                    }
                }
                orbitals_j[index] = u;
                eigenvalues_j[index] = eps;
            }
            if scalar_density {
                next = averaged_density(&orbitals_j, &occupations_j, &occupations, &shell, h);
            }
        } else {
            for (index, &(nn, l, q)) in occupations.iter().enumerate() {
                let (u, eps) = solver.state(nn, l, None, &walled, terms.as_ref())?;
                for i in 0..n {
                    next[i] += q * u[i] * u[i] / shell[i];
                }
                orbitals[index] = u;
                eigenvalues[index] = eps;
            }
        }
        let change = grid.density_change(&density, &next);
        density = mixer.mix(&density, &next);
        iterations = iteration;
        if change < options.tolerance {
            converged = true;
            break;
        }
    }

    if dirac {
        for (index, &(nn, l, _)) in occupations.iter().enumerate() {
            let mut j_indices = Vec::new();
            for k in relativity::kappa_values(l) {
                let pos = occupations_j
                    .iter()
                    .position(|s| (s.0, s.1, s.2) == (nn, l, k))
                    .ok_or_else(|| {
                        mandacaru_math::Error::Invalid("missing Dirac spin-orbit channel".into())
                    })?;
                j_indices.push((k, pos));
            }
            let find = |kappa: i32| {
                j_indices
                    .iter()
                    .find(|&&(k, _)| k == kappa)
                    .map(|&(_, pos)| pos)
                    .unwrap_or(0)
            };
            eigenvalues[index] = relativity::j_average(l, |k| eigenvalues_j[find(k)]);
            let total = relativity::kappa_values(l)
                .iter()
                .map(|&k| relativity::degeneracy(k) as f64)
                .sum::<f64>();
            let mut averaged = vec![0.; n];
            for k in relativity::kappa_values(l) {
                let w = relativity::degeneracy(k) as f64;
                for i in 0..n {
                    averaged[i] += w * orbitals_j[find(k)][i];
                }
            }
            for v in averaged.iter_mut() {
                *v /= total;
            }
            let norm = integrate((0..n).map(|i| averaged[i] * averaged[i]), n, h).sqrt();
            for v in averaged.iter_mut() {
                *v /= norm;
            }
            orbitals[index] = averaged;
        }
    }

    // Final potentials consistent with the converged density.
    let (hartree, vxc, exc) = potentials(
        ctx,
        &grid,
        &density,
        functional,
        (relativistic, point_mapped),
    )?;
    let vxc = smooth_gradient_potential(vxc, functional, treatment, point_mapped)?;
    let band = if dirac {
        occupations_j
            .iter()
            .zip(&eigenvalues_j)
            .filter(|(s, _)| s.3 > 0.)
            .map(|(s, e)| s.3 * e)
            .sum::<f64>()
    } else {
        occupations
            .iter()
            .zip(&eigenvalues)
            .map(|(s, e)| s.2 * e)
            .sum::<f64>()
    };
    let correction = integrate(
        (0..n).map(|i| (0.5 * hartree[i] + vxc[i]) * density[i] * shell[i]),
        n,
        h,
    );
    // The atom is reported on the uniform grid of the recipe: a mapped solve is interpolated
    // onto it (`u = phi / sqrt(r')`, renormalized there), the potential is `-Z/r` of that grid
    // plus the interpolated Hartree and exchange-correlation potentials.
    let on_recipe = |phi: &[f64]| -> Vec<f64> {
        if !grid.is_mapped() {
            return phi.to_vec();
        }
        let mut u = grid.to_recipe(&grid.radial_function(phi));
        relativity::normalize(&mut u, grid.recipe());
        u
    };
    let screening = if grid.is_mapped() {
        hartree.iter().zip(&vxc).map(|(a, b)| a + b).collect()
    } else {
        Vec::new()
    };
    let density = grid.recipe_density(&density, electrons);
    let hartree = if grid.is_mapped() {
        spherical::hartree(ctx, grid.recipe(), &density)?
            .as_slice()
            .to_vec()
    } else {
        hartree
    };
    // The reported potential is the functional of the reported density, as it is on the uniform
    // grid (a mapped solve resamples the potential it iterated with, a cubic interpolation away
    // from it).
    let vxc = if grid.is_mapped() {
        let rho = density.iter().map(|d| d.max(0.)).collect::<Vec<_>>();
        spherical::exchange_correlation(ctx, grid.recipe(), &rho, functional, relativistic)?
            .potential
            .as_slice()
            .to_vec()
    } else {
        vxc
    };
    let reported = grid.recipe_nuclear_potential();
    let effective = (0..n)
        .map(|i| reported[i] + hartree[i] + vxc[i])
        .collect::<Vec<_>>();
    let j_states = occupations_j
        .iter()
        .enumerate()
        .map(|(i, &(nn, l, kappa, occupation))| {
            Ok(JState {
                n: nn,
                l,
                kappa,
                occupation,
                eigenvalue: eigenvalues_j[i],
                orbital: ctx.copy_slice(&on_recipe(&orbitals_j[i]))?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Atom {
        r: ctx.copy_slice(grid.recipe())?,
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
        j_states,
        relativity: treatment,
        functional: model.functional.clone(),
        energy: band - correction + exc,
        converged,
        iterations,
        tau: ctx.allocate::<f64>(0)?,
        tau_derivative: ctx.allocate::<f64>(0)?,
        kinetic: None,
        _memory: memory,
    })
}

const ATOM_CACHE_MAGIC: &[u8; 8] = b"MCATOM2\0";

impl Atom {
    /// The potential the atom's equation was solved with at the nodes of its mapped grid, for
    /// the all-electron solves of [`super::numerov`]; `None` when the atom has none.
    pub fn mapped_screening(&self) -> Option<&[f64]> {
        Some(self.screening.as_slice()).filter(|s| !s.is_empty())
    }

    /// Construct an [`Atom`] from externally provided radial tables and orbital channels.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        ctx: &Context,
        r: &[f64],
        density: &[f64],
        hartree: &[f64],
        xc: &[f64],
        effective: &[f64],
        orbitals: &[Vec<f64>],
        eigenvalues: Vec<f64>,
        occupations: Vec<(usize, usize, f64)>,
        j_states_raw: Vec<(usize, usize, i32, f64, f64, Vec<f64>)>,
        relativity: Treatment,
        functional: String,
        energy: f64,
        converged: bool,
        iterations: usize,
    ) -> Result<Self> {
        let n = r.len();
        if n < 16 {
            return Err(invalid("atom radial grid must have at least 16 points"));
        }
        if [density, hartree, xc, effective]
            .iter()
            .any(|s| s.len() != n)
        {
            return Err(invalid("atom radial potential/density length mismatch"));
        }
        if orbitals.len() != eigenvalues.len() || orbitals.len() != occupations.len() {
            return Err(invalid(
                "atom orbitals, eigenvalues and occupations length mismatch",
            ));
        }
        if orbitals.iter().any(|u| u.len() != n)
            || j_states_raw.iter().any(|(_, _, _, _, _, u)| u.len() != n)
        {
            return Err(invalid("atom orbital length does not match radial grid"));
        }
        let memory = ctx.reserve(product(&[n, orbitals.len() + j_states_raw.len() + 6, 8])?)?;
        let orbital_bufs = orbitals
            .iter()
            .map(|u| ctx.copy_slice(u))
            .collect::<Result<Vec<_>>>()?;
        let mut j_states = Vec::with_capacity(j_states_raw.len());
        for (nn, l, kappa, occupation, eigenvalue, u) in j_states_raw {
            j_states.push(JState {
                n: nn,
                l,
                kappa,
                occupation,
                eigenvalue,
                orbital: ctx.copy_slice(&u)?,
            });
        }
        Ok(Self {
            r: ctx.copy_slice(r)?,
            density: ctx.copy_slice(density)?,
            hartree: ctx.copy_slice(hartree)?,
            xc: ctx.copy_slice(xc)?,
            effective: ctx.copy_slice(effective)?,
            screening: ctx.allocate::<f64>(0)?,
            orbitals: orbital_bufs,
            eigenvalues,
            occupations,
            j_states,
            relativity,
            functional,
            energy,
            converged,
            iterations,
            tau: ctx.allocate::<f64>(0)?,
            tau_derivative: ctx.allocate::<f64>(0)?,
            kinetic: None,
            _memory: memory,
        })
    }

    /// Encode this solved atom into a deterministic, bit-exact binary payload for optional disk
    /// caching.
    pub fn to_cache_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let push_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let push_f64 =
            |buf: &mut Vec<u8>, v: f64| buf.extend_from_slice(&v.to_bits().to_le_bytes());
        let push_slice = |buf: &mut Vec<u8>, s: &[f64]| {
            for &v in s {
                push_f64(buf, v);
            }
        };

        out.extend_from_slice(ATOM_CACHE_MAGIC);
        let n = self.r.as_slice().len();
        push_u64(&mut out, n as u64);
        out.push(match self.relativity {
            Treatment::None => 0,
            Treatment::Scalar => 1,
            Treatment::Dirac => 2,
        });
        out.push(u8::from(self.converged));
        push_u64(&mut out, self.iterations as u64);
        push_f64(&mut out, self.energy);

        let func_bytes = self.functional.as_bytes();
        push_u64(&mut out, func_bytes.len() as u64);
        out.extend_from_slice(func_bytes);

        push_slice(&mut out, self.r.as_slice());
        push_slice(&mut out, self.density.as_slice());
        push_slice(&mut out, self.hartree.as_slice());
        push_slice(&mut out, self.xc.as_slice());
        push_slice(&mut out, self.effective.as_slice());
        push_u64(&mut out, self.screening.as_slice().len() as u64);
        push_slice(&mut out, self.screening.as_slice());

        push_u64(&mut out, self.orbitals.len() as u64);
        for orb in &self.orbitals {
            push_slice(&mut out, orb.as_slice());
        }
        push_u64(&mut out, self.eigenvalues.len() as u64);
        push_slice(&mut out, &self.eigenvalues);
        push_u64(&mut out, self.occupations.len() as u64);
        for &(nn, l, q) in &self.occupations {
            push_u64(&mut out, nn as u64);
            push_u64(&mut out, l as u64);
            push_f64(&mut out, q);
        }
        push_u64(&mut out, self.j_states.len() as u64);
        for js in &self.j_states {
            push_u64(&mut out, js.n as u64);
            push_u64(&mut out, js.l as u64);
            out.extend_from_slice(&(js.kappa as i64).to_le_bytes());
            push_f64(&mut out, js.occupation);
            push_f64(&mut out, js.eigenvalue);
            push_slice(&mut out, js.orbital.as_slice());
        }
        out
    }

    /// Decode an [`Atom`] from bytes produced by [`Self::to_cache_bytes`], preserving memory
    /// accounting on `ctx` and exact IEEE-754 bit patterns.
    pub fn from_cache_bytes(ctx: &Context, bytes: &[u8]) -> Result<Self> {
        let mut pos = 0usize;
        let take = |pos: &mut usize, len: usize| -> Result<&[u8]> {
            let end = pos
                .checked_add(len)
                .ok_or_else(|| invalid("atom cache payload overflow"))?;
            bytes
                .get(*pos..end)
                .ok_or_else(|| invalid("truncated atom cache payload"))
                .inspect(|_| {
                    *pos = end;
                })
        };
        let take_u8 = |pos: &mut usize| -> Result<u8> { Ok(take(pos, 1)?[0]) };
        let take_u64 = |pos: &mut usize| -> Result<u64> {
            let s = take(pos, 8)?;
            let mut arr = [0u8; 8];
            arr.copy_from_slice(s);
            Ok(u64::from_le_bytes(arr))
        };
        let take_usize = |pos: &mut usize| -> Result<usize> {
            usize::try_from(take_u64(pos)?).map_err(|_| invalid("atom cache size out of range"))
        };
        let take_f64 = |pos: &mut usize| -> Result<f64> { Ok(f64::from_bits(take_u64(pos)?)) };
        let take_vec = |pos: &mut usize, count: usize| -> Result<Vec<f64>> {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(take_f64(pos)?);
            }
            Ok(v)
        };

        if take(&mut pos, 8)? != ATOM_CACHE_MAGIC {
            return Err(invalid("invalid atom cache magic"));
        }
        let n = take_usize(&mut pos)?;
        let relativity = match take_u8(&mut pos)? {
            0 => Treatment::None,
            1 => Treatment::Scalar,
            2 => Treatment::Dirac,
            _ => return Err(invalid("invalid relativity tag in atom cache")),
        };
        let converged = take_u8(&mut pos)? != 0;
        let iterations = take_usize(&mut pos)?;
        let energy = take_f64(&mut pos)?;
        let func_len = take_usize(&mut pos)?;
        let functional = std::str::from_utf8(take(&mut pos, func_len)?)
            .map_err(|_| invalid("invalid functional utf8 in atom cache"))?
            .to_string();

        let r_vec = take_vec(&mut pos, n)?;
        let density_vec = take_vec(&mut pos, n)?;
        let hartree_vec = take_vec(&mut pos, n)?;
        let xc_vec = take_vec(&mut pos, n)?;
        let effective_vec = take_vec(&mut pos, n)?;
        let screening_len = take_usize(&mut pos)?;
        if screening_len != 0 && screening_len != n {
            return Err(invalid("invalid screening length in atom cache"));
        }
        let screening_vec = take_vec(&mut pos, screening_len)?;

        let n_orbitals = take_usize(&mut pos)?;
        let mut orb_vecs = Vec::with_capacity(n_orbitals);
        for _ in 0..n_orbitals {
            orb_vecs.push(take_vec(&mut pos, n)?);
        }
        let n_eigs = take_usize(&mut pos)?;
        let eigenvalues = take_vec(&mut pos, n_eigs)?;
        let n_occ = take_usize(&mut pos)?;
        let mut occupations = Vec::with_capacity(n_occ);
        for _ in 0..n_occ {
            let nn = take_usize(&mut pos)?;
            let l = take_usize(&mut pos)?;
            let q = take_f64(&mut pos)?;
            occupations.push((nn, l, q));
        }
        let n_j = take_usize(&mut pos)?;
        let mut j_vecs = Vec::with_capacity(n_j);
        for _ in 0..n_j {
            let nn = take_usize(&mut pos)?;
            let l = take_usize(&mut pos)?;
            let kappa_raw = take_u64(&mut pos)? as i64;
            let kappa =
                i32::try_from(kappa_raw).map_err(|_| invalid("invalid kappa in atom cache"))?;
            let occupation = take_f64(&mut pos)?;
            let eigenvalue = take_f64(&mut pos)?;
            let orbital = take_vec(&mut pos, n)?;
            j_vecs.push((nn, l, kappa, occupation, eigenvalue, orbital));
        }
        if pos != bytes.len() {
            return Err(invalid("trailing bytes in atom cache payload"));
        }

        let memory = ctx.reserve(product(&[n, n_orbitals + n_j + 7, 8])?)?;
        let orbitals = orb_vecs
            .iter()
            .map(|u| ctx.copy_slice(u))
            .collect::<Result<Vec<_>>>()?;
        let mut j_states = Vec::with_capacity(j_vecs.len());
        for (nn, l, kappa, occupation, eigenvalue, orbital) in j_vecs {
            j_states.push(JState {
                n: nn,
                l,
                kappa,
                occupation,
                eigenvalue,
                orbital: ctx.copy_slice(&orbital)?,
            });
        }
        Ok(Self {
            r: ctx.copy_slice(&r_vec)?,
            density: ctx.copy_slice(&density_vec)?,
            hartree: ctx.copy_slice(&hartree_vec)?,
            xc: ctx.copy_slice(&xc_vec)?,
            effective: ctx.copy_slice(&effective_vec)?,
            screening: ctx.copy_slice(&screening_vec)?,
            orbitals,
            eigenvalues,
            occupations,
            j_states,
            relativity,
            functional,
            energy,
            converged,
            iterations,
            tau: ctx.allocate::<f64>(0)?,
            tau_derivative: ctx.allocate::<f64>(0)?,
            kinetic: None,
            _memory: memory,
        })
    }
}

/// The density of a Dirac atom's scalar reference: for each subshell `(n, l)` of occupation `q`,
/// `q` times the square of the `(2j+1)`-weighted average of the amplitudes of its `j` states,
/// normalized to one electron (`shell` is the radial volume element, `h` the grid step).
fn averaged_density(
    orbitals_j: &[Vec<f64>],
    occupations_j: &[(usize, usize, i32, f64)],
    occupations: &[(usize, usize, f64)],
    shell: &[f64],
    h: f64,
) -> Vec<f64> {
    let n = shell.len();
    let mut density = vec![0.; n];
    for &(nn, l, q) in occupations {
        if q <= 0. {
            continue;
        }
        let mut averaged = vec![0.; n];
        let mut total = 0.;
        for (index, s) in occupations_j.iter().enumerate() {
            if (s.0, s.1) != (nn, l) {
                continue;
            }
            let w = relativity::degeneracy(s.2) as f64;
            total += w;
            for i in 0..n {
                averaged[i] += w * orbitals_j[index][i];
            }
        }
        let norm = integrate(
            (0..n).map(|i| averaged[i] * averaged[i] / (total * total)),
            n,
            h,
        )
        .sqrt();
        for i in 0..n {
            let amplitude = averaged[i] / (total * norm.max(1e-300));
            density[i] += q * amplitude * amplitude / shell[i];
        }
    }
    density
}
