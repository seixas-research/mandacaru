//! All-electron numerical species: confined LDA reference, zeta and polarization shells and
//! three-pass channel Gram–Schmidt. No precomputed atomic orbital tables.
use super::{
    invalid,
    nao_recipes::{ElementRecipe, NaoTier},
    radial::Table,
    AtomPotential,
};
use mandacaru_math::{kernels, roots, units::HARTREE_TO_EV, Buffer, Context, Result};
use mandacaru_models::{
    atom,
    atom::{AtomModel, AtomOptions, MAX_L},
    configuration::JShares,
    radial_grid::{nuclear_radius, RadialGrid},
    relativity::{self, Treatment},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, OnceLock},
};
/// The largest `Z h` (`h` the radial step) at which the uniform radial grid is taken to resolve
/// the 1s core. At 0.1 the energy of the free atom in the basis moved by 5 mHa (zinc) when the
/// table doubled, because the table and the radial integration rule errors cancelled by chance;
/// at 0.05 the table is converged and the rule alone limits it (see `Level::preset`).
const RESOLUTION: f64 = 0.05;
/// The highest wall (Hartree) of the scalar-relativistic reference atom.
const WALL_CAP: f64 = 1e3;
/// Default smooth-wall amplitude (Hartree) and inner onset fraction (`r_on = alpha * r_c`) for
/// `energy_shift` confinement. At `scale = 3.0` Ha the Frobenius exponent at `r_c` is 3, so
/// `u = u' = u'' = 0` naturally at the cutoff radius.
const DEFAULT_SHIFT_SCALE: f64 = 3.0;
const DEFAULT_SHIFT_ALPHA: f64 = 0.6;
pub const DEFAULT_ENERGY_SHIFT_EV: f64 = 0.01;
/// Minimum atomic number at which `relativity = "auto"` activates scalar-relativistic
/// atomic ZORA (fifth row of the periodic table and heavier: Rb and above).
pub const AUTO_RELATIVITY_MIN_Z: u8 = 37;

/// Single-source-of-truth human-readable basis size label for `(n_zeta, n_polarization)`
/// (e.g. `(1, 0) -> "SZ"`, `(2, 1) -> "DZP"`, `(3, 2) -> "TZ2P"`).
pub fn zeta_size_label(n_zeta: usize, n_polarization: usize) -> String {
    let zeta = match n_zeta {
        1 => "SZ",
        2 => "DZ",
        3 => "TZ",
        _ => "QZ",
    };
    match n_polarization {
        0 => zeta.to_string(),
        1 => format!("{zeta}P"),
        n => format!("{zeta}{n}P"),
    }
}
const MIN_ENERGY_SHIFT_EV: f64 = 1e-3;
const SHIFT_RADIUS_TOL_BOHR: f64 = 1e-4;
struct Function {
    l: usize,
    u: Buffer<f64>,
    energy: f64,
    minimal: bool,
    /// The outermost occupied shell of its angular momentum in the reference atom.
    valence: bool,
    /// The wall of the function (Bohr): `(end, width)`. Diffuse functions have their own.
    wall: Option<(f64, f64)>,
}
fn trap(values: impl Iterator<Item = f64>, n: usize, h: f64) -> f64 {
    values
        .enumerate()
        .map(|(i, v)| v * if i == 0 || i == n - 1 { 0.5 } else { 1. })
        .sum::<f64>()
        * h
}
/// One up to `start`, zero from `end`, a quintic smooth step between (value, slope and curvature
/// continuous at both ends, and the cube of the distance to the wall near it).
fn fade(r: f64, start: f64, end: f64) -> f64 {
    if r <= start {
        return 1.;
    }
    if r >= end {
        return 0.;
    }
    let y = (end - r) / (end - start);
    y * y * y * (10. - 15. * y + 6. * y * y)
}

fn wall(r: f64, onset: f64, width: f64, scale: f64) -> f64 {
    if r <= onset {
        0.
    } else if r >= onset + width {
        1e5
    } else {
        (scale * (-width / (r - onset)).exp() / (onset + width - r).powi(2)).min(1e5)
    }
}

/// Smooth `C^infty` proportional-onset confinement wall with soft hyperbolic-tangent saturation at
/// `cap` (avoiding slope/curvature kinks in the scalar-relativistic Darwin term): strictly
/// decreasing in `r_c` everywhere on `(alpha * r_c, r_c)` so `d eps / d r_c < 0`.
fn smooth_wall(r: f64, r_c: f64, alpha: f64, scale: f64, cap: f64) -> f64 {
    let r_on = alpha * r_c;
    if r <= r_on {
        0.
    } else if r >= r_c {
        cap
    } else {
        let w = r_c - r_on;
        let raw = scale * (-w / (r - r_on)).exp() / (r_c - r).powi(2);
        if raw >= 40. * cap {
            cap
        } else {
            cap * (raw / cap).tanh()
        }
    }
}

/// Radius beyond which a single free-atom radial shell `u(r)` holds less than `fraction` of its
/// norm (plus its peak radius).
fn shell_radii(r: &[f64], u: &[f64], fraction: f64) -> (f64, f64) {
    let mut peak = 0.0_f64;
    let mut r_peak = r[0];
    let mut total = 0.0_f64;
    for (&ri, &ui) in r.iter().zip(u) {
        let a = ui.abs();
        if a > peak {
            peak = a;
            r_peak = ri;
        }
        total += ui * ui;
    }
    let mut inner = 0.0_f64;
    let mut r_tail = *r.last().unwrap_or(&r_peak);
    for (&ri, &ui) in r.iter().zip(u) {
        inner += ui * ui;
        if total > 0.0 && 1. - inner / total < fraction {
            r_tail = ri;
            break;
        }
    }
    (r_peak, r_tail)
}

/// Four-point Lagrange interpolation through `(x[0..4], y[0..4])` at `at`.
fn lagrange4(x: &[f64], y: &[f64], at: f64) -> f64 {
    let mut sum = 0.0;
    for i in 0..4 {
        let mut basis = 1.0;
        for j in 0..4 {
            if i != j {
                basis *= (at - x[j]) / (x[i] - x[j]);
            }
        }
        sum += y[i] * basis;
    }
    sum
}

/// Interpolate a function tabulated on a uniform grid `x[i] = (i + 1) * h` onto arbitrary sorted
/// nodes `target` (clamping smoothly to `y[0]` inside `x[0]`).
fn interp_uniform(x: &[f64], y: &[f64], target: &[f64]) -> Vec<f64> {
    let n = x.len();
    let h = x[0];
    target
        .iter()
        .map(|&at| {
            if at <= x[0] {
                return y[0];
            }
            let start = ((at / h) as usize).saturating_sub(2).min(n - 4);
            lagrange4(&x[start..start + 4], &y[start..start + 4], at)
        })
        .collect()
}

/// Interpolate a function tabulated on strictly increasing nodes `x` onto `target`.
fn interp_monotone(x: &[f64], y: &[f64], target: &[f64]) -> Vec<f64> {
    let n = x.len();
    target
        .iter()
        .map(|&at| {
            let above = x.partition_point(|v| *v <= at);
            let start = above.saturating_sub(2).min(n - 4);
            lagrange4(&x[start..start + 4], &y[start..start + 4], at)
        })
        .collect()
}

/// Find the confinement cutoff radius `r_c` (Bohr) such that confining shell `(n, l)` inside the
/// frozen free-atom effective potential raises its eigenvalue by `delta_e_ha` Hartree.
#[allow(clippy::too_many_arguments)]
fn solve_energy_shift_shell(
    ctx: &Context,
    z: u8,
    grid: &RadialGrid,
    r_recipe: &[f64],
    relativity: Treatment,
    v_free_mapped: &[f64],
    v_smooth_free: &[f64],
    free_terms: &relativity::PotentialTerms,
    (n_shell, l, eps_free): (usize, usize, f64),
    (r_peak, r_tail): (f64, f64),
    delta_e_ha: f64,
    (alpha, scale): (f64, f64),
    r_max: f64,
) -> Result<(f64, Vec<f64>, f64)> {
    let n_pts = grid.r().len();
    let r_m = grid.r();
    // Baseline eigenvalue on the exact same mapped grid with zero confinement, guaranteeing
    // `eps(r_c -> inf) - eps_base == 0` to machine precision.
    let (_, eps_base) = relativity::solve_radial_mapped(
        ctx,
        grid,
        v_free_mapped,
        l,
        n_shell - l - 1,
        (relativity, None),
        (Some(eps_free), free_terms),
        None,
    )?;
    let target = eps_base + delta_e_ha;
    let eval = |r_c: f64| -> Result<(Vec<f64>, f64)> {
        let mut walled = Vec::with_capacity(n_pts);
        for i in 0..n_pts {
            let vc = smooth_wall(r_m[i], r_c, alpha, scale, WALL_CAP);
            walled.push(v_free_mapped[i] + vc);
        }
        let owned_terms;
        let terms = if relativity == Treatment::None {
            free_terms
        } else {
            let smooth: Vec<f64> = (0..n_pts)
                .map(|i| v_smooth_free[i] + smooth_wall(r_m[i], r_c, alpha, scale, WALL_CAP))
                .collect();
            owned_terms = grid.potential_terms(&smooth)?;
            &owned_terms
        };
        relativity::solve_radial_mapped(
            ctx,
            grid,
            &walled,
            l,
            n_shell - l - 1,
            (relativity, None),
            (Some(target), terms),
            None,
        )
    };
    let r_min = (1.15 * r_peak)
        .max(10. * nuclear_radius(f64::from(z)))
        .max(0.05);
    let r_upper = 0.95 * r_max;
    if r_min >= r_upper {
        return Err(invalid(format!(
            "NAO energy_shift bracket collapsed for element {z} shell ({n_shell}, {l})"
        )));
    }
    let mut r_try = r_tail.clamp(r_min + 1e-3, r_upper - 1e-3);
    let f0 = eval(r_try)?.1 - target;
    let (r_lo, r_hi) = if f0.abs() < 1e-10 {
        (r_try, r_try)
    } else if f0 > 0.0 {
        // Confined level is above target: expand outward until f(r_hi) <= 0.
        let mut lo = r_try;
        let mut hi = (r_try * 1.25).min(r_upper);
        let mut found = false;
        for _ in 0..40 {
            let fh = eval(hi)?.1 - target;
            if fh <= 0.0 {
                found = true;
                break;
            }
            if (hi - r_upper).abs() < 1e-9 {
                break;
            }
            lo = hi;
            hi = (hi * 1.25).min(r_upper);
        }
        if !found {
            return Err(invalid(format!(
                "NAO energy_shift={:.4} eV requires a confinement radius beyond r_max={r_max:.2} Bohr for element {z} shell ({n_shell}, {l}); increase r_max or energy_shift",
                delta_e_ha * HARTREE_TO_EV
            )));
        }
        (lo, hi)
    } else {
        // Confined level is below target: shrink inward until f(r_lo) >= 0.
        let mut hi = r_try;
        let mut lo = (r_try * 0.75).max(r_min);
        let mut found = false;
        for _ in 0..40 {
            let fl = eval(lo)?.1 - target;
            if fl >= 0.0 {
                found = true;
                break;
            }
            if (lo - r_min).abs() < 1e-9 {
                break;
            }
            hi = lo;
            lo = (lo * 0.75).max(r_min);
        }
        if !found {
            r_try = r_min;
            (r_try, r_try)
        } else {
            (lo, hi)
        }
    };
    let r_c = if (r_hi - r_lo).abs() <= SHIFT_RADIUS_TOL_BOHR {
        0.5 * (r_lo + r_hi)
    } else {
        roots::brent(
            |rc| Ok(eval(rc)?.1 - target),
            r_lo,
            r_hi,
            SHIFT_RADIUS_TOL_BOHR,
            4.0 * f64::EPSILON,
            64,
        )?
    };
    let (phi, eps) = eval(r_c)?;
    let u_mapped = grid.radial_function(&phi);
    let u_recipe = interp_monotone(grid.r(), &u_mapped, r_recipe);
    Ok((r_c, u_recipe, eps))
}
fn radial_state(
    ctx: &Context,
    r: &[f64],
    potential: &[f64],
    l: usize,
    n: usize,
    radius: f64,
) -> Result<(Buffer<f64>, f64)> {
    let keep = r.partition_point(|&v| v < radius);
    let h = r[1] - r[0];
    if keep < 3 || n <= l || n - l > keep || l > MAX_L {
        return Err(invalid("radial state is not resolved inside the NAO wall"));
    }
    let mut diag = ctx.allocate::<f64>(keep)?;
    let mut off = ctx.allocate::<f64>(keep - 1)?;
    off.as_mut_slice().fill(-0.5 / (h * h));
    for i in 0..keep {
        diag.as_mut_slice()[i] =
            1. / (h * h) + potential[i] + (l * (l + 1)) as f64 / (2. * r[i] * r[i]);
    }
    let (energy, u) = kernels::eigenpair(ctx, diag.as_slice(), off.as_slice(), n - l - 1)?;
    let norm = trap(u.as_slice().iter().map(|v| v * v), keep, h)
        .sqrt()
        .copysign(u.as_slice()[0]);
    let mut full = ctx.allocate::<f64>(r.len())?;
    for i in 0..keep {
        full.as_mut_slice()[i] = u.as_slice()[i] / norm;
    }
    Ok((full, energy))
}
/// Partial-pivoting LU factorization (`DGTTRF`/`DGTTRS`-style) of a symmetric tridiagonal matrix
/// with diagonal `diag_in` and uniform off-diagonal `off`.
struct TridiagonalLU {
    pivoted: Vec<bool>,
    mult: Vec<f64>,
    u0: Vec<f64>,
    u1: Vec<f64>,
    u2: Vec<f64>,
}

impl TridiagonalLU {
    fn factorize(diag_in: &[f64], off: f64) -> Result<Self> {
        let n = diag_in.len();
        let mut diag = diag_in.to_vec();
        let mut sup = vec![off; n];
        if n > 0 {
            sup[n - 1] = 0.0;
        }
        let mut pivoted = vec![false; n.saturating_sub(1)];
        let mut mult = vec![0.0; n.saturating_sub(1)];
        let mut u0 = vec![0.0; n];
        let mut u1 = vec![0.0; n.saturating_sub(1)];
        let mut u2 = vec![0.0; n.saturating_sub(2)];
        for i in 0..n.saturating_sub(1) {
            if off.abs() > diag[i].abs() {
                pivoted[i] = true;
                let r0_0 = off;
                let r0_1 = diag[i + 1];
                let r0_2 = if i + 2 < n { sup[i + 1] } else { 0.0 };
                let m = diag[i] / r0_0;
                u0[i] = r0_0;
                u1[i] = r0_1;
                if i + 2 < n {
                    u2[i] = r0_2;
                }
                mult[i] = m;
                diag[i + 1] = sup[i] - m * r0_1;
                if i + 2 < n {
                    sup[i + 1] = -m * r0_2;
                }
            } else {
                let pivot = diag[i];
                if pivot.abs() <= 1e-14 {
                    return Err(invalid("perturbative polarization matrix is singular"));
                }
                let m = off / pivot;
                u0[i] = pivot;
                u1[i] = sup[i];
                mult[i] = m;
                diag[i + 1] -= m * sup[i];
            }
        }
        if n > 0 {
            if diag[n - 1].abs() <= 1e-14 {
                return Err(invalid("perturbative polarization matrix is singular"));
            }
            u0[n - 1] = diag[n - 1];
        }
        Ok(Self {
            pivoted,
            mult,
            u0,
            u1,
            u2,
        })
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = rhs.len();
        let mut x = rhs.to_vec();
        for i in 0..n.saturating_sub(1) {
            if self.pivoted[i] {
                x.swap(i, i + 1);
            }
            x[i + 1] -= self.mult[i] * x[i];
        }
        if n == 0 {
            return x;
        }
        x[n - 1] /= self.u0[n - 1];
        if n >= 2 {
            x[n - 2] = (x[n - 2] - self.u1[n - 2] * x[n - 1]) / self.u0[n - 2];
        }
        for i in (0..n.saturating_sub(2)).rev() {
            x[i] = (x[i] - self.u1[i] * x[i + 1] - self.u2[i] * x[i + 2]) / self.u0[i];
        }
        x
    }
}

/// Solve the inhomogeneous dipole-response radial equation
/// `Q (-1/2 d^2/dr^2 + l'(l'+1)/(2r^2) + V(r) - eps) Q u_pol = Q (r * u_parent)`
/// on `r[0..keep]` (`r < r_c`), yielding a smooth polarization orbital with exact parent cutoff
/// radius `r_c`. When `n_occ_pol > 0` (e.g. `4s -> 4p` above occupied `2p`/`3p` core states on
/// transition metals and lanthanides), `Q` projects out the `n_occ_pol` lowest eigenstates of
/// `H_{l_pol}` so the response lives strictly in the virtual subspace.
#[allow(clippy::too_many_arguments)]
fn perturbative_polarization(
    ctx: &Context,
    r: &[f64],
    effective: &[f64],
    parent_u: &[f64],
    parent_energy: f64,
    l_pol: usize,
    n_occ_pol: usize,
    (r_c, w_c, scale, use_smooth): (f64, f64, f64, bool),
) -> Result<Function> {
    let keep = r.partition_point(|&v| v < r_c);
    let h = r[1] - r[0];
    if keep < 4 || l_pol > MAX_L {
        return Err(invalid(
            "perturbative polarization shell is not resolved inside the NAO wall",
        ));
    }
    let onset = (r_c - w_c).max(0.0);
    let alpha = if r_c > 0.0 {
        (onset / r_c).clamp(0.1, 0.95)
    } else {
        DEFAULT_SHIFT_ALPHA
    };
    let inv_h2 = 1.0 / (h * h);
    let off = -0.5 * inv_h2;
    let ll = 0.5 * (l_pol * (l_pol + 1)) as f64;
    let rhs: Vec<f64> = (0..keep).map(|i| r[i] * parent_u[i]).collect();
    let base_diag: Vec<f64> = (0..keep)
        .map(|i| {
            let vc = if use_smooth {
                smooth_wall(r[i], r_c, alpha, scale, WALL_CAP)
            } else {
                wall(r[i], onset, w_c, scale)
            };
            inv_h2 + effective[i] + vc + ll / (r[i] * r[i])
        })
        .collect();
    let mut shift = parent_energy;
    let mut sol = vec![0.0_f64; keep];
    let mut solved = false;
    if n_occ_pol > 0 {
        let off_vec = vec![off; keep - 1];
        let mut core_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_occ_pol);
        let mut core_eigs: Vec<f64> = Vec::with_capacity(n_occ_pol);
        for m in 0..n_occ_pol.min(keep - 1) {
            let (e_m, v_m) = kernels::eigenpair(ctx, &base_diag, &off_vec, m)?;
            let mut v = v_m.as_slice().to_vec();
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
            core_eigs.push(e_m);
            core_vecs.push(v);
        }
        // Keep `shift` safely below the lowest virtual eigenvalue of `H_{l_pol}` so that
        // `Q (H_{l_pol} - shift) Q` is strictly positive definite on the virtual subspace,
        // and well separated from all projected core eigenvalues.
        if n_occ_pol < keep {
            let (eps_virt, _) = kernels::eigenpair(ctx, &base_diag, &off_vec, n_occ_pol)?;
            if shift >= eps_virt - 0.05 {
                shift = eps_virt - 0.05;
            }
        }
        while core_eigs.iter().any(|&e| (shift - e).abs() < 0.02) {
            shift -= 0.04;
        }
        let project = |vec: &mut [f64]| {
            for c in &core_vecs {
                let dot: f64 = c.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
                for (dst, &ci) in vec.iter_mut().zip(c.iter()) {
                    *dst -= dot * ci;
                }
            }
        };
        let mut rhs_q = rhs;
        project(&mut rhs_q);
        let shifted_diag: Vec<f64> = base_diag.iter().map(|&d| d - shift).collect();
        let lu = TridiagonalLU::factorize(&shifted_diag, off)?;
        sol = lu.solve(&rhs_q);
        project(&mut sol);
        // Two steps of projected iterative refinement drive the Sternheimer residual to < 1e-12
        // even when deep core eigenvalues sit hundreds of Hartree below the valence shift.
        for _ in 0..2 {
            let mut res = vec![0.0; keep];
            for i in 0..keep {
                let mut ax = shifted_diag[i] * sol[i];
                if i > 0 {
                    ax += off * sol[i - 1];
                }
                if i + 1 < keep {
                    ax += off * sol[i + 1];
                }
                res[i] = rhs_q[i] - ax;
            }
            project(&mut res);
            let mut delta = lu.solve(&res);
            project(&mut delta);
            for (s, d) in sol.iter_mut().zip(&delta) {
                *s += *d;
            }
        }
        solved = true;
    } else {
        // Shift `eps` downward if `H_{l_pol} - eps` is not strictly SPD (rarely needed when an
        // empty `l_pol` shell has a bound state near `parent_energy`).
        let mut c_prime = vec![0.0_f64; keep];
        let mut d_prime = vec![0.0_f64; keep];
        for _ in 0..12 {
            let mut spd = true;
            let mut denom = base_diag[0] - shift;
            if denom <= 1e-6 {
                spd = false;
            } else {
                c_prime[0] = off / denom;
                d_prime[0] = rhs[0] / denom;
                for i in 1..keep {
                    denom = (base_diag[i] - shift) - off * c_prime[i - 1];
                    if denom <= 1e-6 {
                        spd = false;
                        break;
                    }
                    c_prime[i] = if i + 1 < keep { off / denom } else { 0.0 };
                    d_prime[i] = (rhs[i] - off * d_prime[i - 1]) / denom;
                }
            }
            if spd {
                sol[keep - 1] = d_prime[keep - 1];
                for i in (0..keep - 1).rev() {
                    sol[i] = d_prime[i] - c_prime[i] * sol[i + 1];
                }
                solved = true;
                break;
            }
            shift -= 0.5;
        }
    }
    if !solved {
        return Err(invalid(
            "perturbative polarization tridiagonal solve failed to find an SPD shift",
        ));
    }
    let norm = trap(sol.iter().map(|v| v * v), keep, h).sqrt();
    if !(norm > 1e-12) {
        return Err(invalid("perturbative polarization orbital has zero norm"));
    }
    let mut full = ctx.allocate::<f64>(r.len())?;
    for i in 0..keep {
        full.as_mut_slice()[i] = sol[i] / norm;
    }
    Ok(Function {
        l: l_pol,
        u: full,
        energy: shift,
        minimal: false,
        valence: false,
        wall: Some((r_c, w_c)),
    })
}

fn hydrogenic(
    ctx: &Context,
    r: &[f64],
    (n, l, z): (usize, usize, f64),
    (onset, width, scale): (f64, f64, f64),
    tail: Option<f64>,
) -> Result<Function> {
    if !z.is_finite() || z <= 0. {
        return Err(invalid(
            "NAO extra effective charges must be positive and finite",
        ));
    }
    let h = r[1] - r[0];
    let mut potential = ctx.allocate::<f64>(r.len())?;
    let mut solve = |r0: f64, w: f64| {
        for (i, &radius) in r.iter().enumerate() {
            potential.as_mut_slice()[i] = -z / radius + wall(radius, r0, w, scale);
        }
        radial_state(ctx, r, potential.as_slice(), l, n, r0 + w)
    };
    let (mut u, mut energy) = solve(onset, width)?;
    let mut eff_end = onset + width;
    let mut eff_width = width;
    if let Some(tail) = tail.filter(|t| *t > 0.) {
        let norm = trap(u.as_slice().iter().map(|v| v * v), r.len(), h);
        let mut inner = 0.;
        let mut tail_radius = *r.last().ok_or_else(|| invalid("empty radial grid"))?;
        for (i, &radius) in r.iter().enumerate() {
            if i > 0 {
                inner += 0.5 * (u.as_slice()[i - 1].powi(2) + u.as_slice()[i].powi(2)) * h;
            }
            if 1. - inner / norm < tail {
                tail_radius = radius;
                break;
            }
        }
        if tail_radius < onset {
            // Cap the tightened wall width at 1.0 Angstrom (1.8897 Bohr) so compact polarization
            // and contracted extra-zeta shells do not carry oversized outer-shell wall widths.
            let w_compact = width.min(1.889_726_08);
            if tail_radius + w_compact < onset + width {
                (u, energy) = solve(tail_radius, w_compact)?;
                eff_end = tail_radius + w_compact;
                eff_width = w_compact;
            } else {
                (u, energy) = solve(tail_radius, width)?;
                eff_end = tail_radius + width;
            }
        }
    }
    Ok(Function {
        l,
        u,
        energy,
        minimal: false,
        valence: false,
        wall: Some((eff_end, eff_width)),
    })
}
/// `(onset, width, wall radius)` in Bohr of a confining wall given by `onset` and `width` in
/// Angstrom: the wall ends where its width does, `onset + width`.
pub fn wall_radii(onset_angstrom: f64, width_angstrom: f64) -> (f64, f64, f64) {
    let onset = mandacaru_math::LengthUnit::Angstrom.to_bohr(onset_angstrom);
    let width = mandacaru_math::LengthUnit::Angstrom.to_bohr(width_angstrom);
    (onset, width, onset + width)
}
/// The radius beyond which every outermost-principal-shell orbital of a free atom holds less
/// than `fraction` of its charge (the largest over those orbitals).
fn valence_radius_slices(
    r: &[f64],
    occupations: &[(usize, usize, f64)],
    orbitals: &[Vec<f64>],
    fraction: f64,
) -> f64 {
    let outer = occupations.iter().map(|s| s.0).max().unwrap_or(0);
    let mut radius = 0f64;
    for (i, &(n, _, _)) in occupations.iter().enumerate() {
        if n != outer {
            continue;
        }
        let density: Vec<f64> = orbitals[i].iter().map(|v| v * v).collect();
        let total: f64 = density.iter().sum();
        let mut inner = 0.;
        for (j, d) in density.iter().enumerate() {
            inner += d;
            if 1. - inner / total < fraction {
                radius = radius.max(r[j]);
                break;
            }
        }
    }
    radius
}
fn real(spec: &Value, name: &str) -> Result<f64> {
    spec[name]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid(format!("NAO {name} must be finite")))
}
/// `spec` with `reference_functional` filled in from the functional `xc` of the calculation wherever
/// it is unset (a per-element spec is filled element by element; a spec of another basis is
/// returned as is).
///
/// A gradient-corrected calculation in a basis of local-density orbitals sits 3-6 mHa per atom
/// above the radial atom of its own functional (neon 2.9, zinc 6.0 mHa); with the orbitals of the
/// matching atom it is 0.4 and 0.8 mHa. A meta functional or a hybrid takes the gradient-corrected
/// atom (a meta-GGA atom has no confinement), scalar-relativistic or not.
pub fn with_reference_functional(spec: &Value, xc: &str) -> Value {
    if spec.get("name").and_then(Value::as_str) == Some("per_element") {
        let mut out = spec.clone();
        if let Some(elements) = out.get_mut("elements").and_then(Value::as_object_mut) {
            for each in elements.values_mut() {
                *each = with_reference_functional(each, xc);
            }
        }
        return out;
    }
    if spec.get("name").and_then(Value::as_str) != Some("NAO")
        || spec
            .get("reference_functional")
            .is_some_and(|v| !v.is_null())
    {
        return spec.clone();
    }
    let gradient = [
        "pbe", "rpbe", "pbesol", "reg-pbe", "r2scan", "pbe0", "hse06", "pbe0-dh",
    ]
    .contains(&xc.to_lowercase().as_str());
    let mut out = spec.clone();
    out["reference_functional"] = Value::from(if gradient { "pbe" } else { "lda" });
    out
}

/// Whether a molecular `NAO` Kohn-Sham run (`method == "dft"`) sweeps the wedge of the grid's
/// point group: the explicit `symmetrize` of the SCF options, else the `symmetry` switch of the
/// calculation (default on). Any other method or basis never does.
pub fn wedge_requested(
    method: &str,
    spec: &Value,
    symmetrize: Option<bool>,
    symmetry: bool,
) -> bool {
    method == "dft"
        && spec.get("name").and_then(Value::as_str) == Some("NAO")
        && symmetrize.unwrap_or(symmetry)
}

/// The recipe of a molecular `NAO` run: `spec` with the `hubbard` text (the validated option)
/// attached and, when the wedge of the point group is swept, `oriented_grid` set (the angular
/// rules of the grid are turned into the frame of the molecule's point group; nothing moves when
/// the group is already on the axes).
pub fn molecular_spec(spec: &Value, hubbard: Option<&str>, wedge: bool) -> Value {
    let mut out = spec.clone();
    if let (Some(text), Some(map)) = (hubbard, out.as_object_mut()) {
        map.insert("hubbard".into(), Value::from(text));
    }
    if wedge {
        out["oriented_grid"] = Value::Bool(true);
    }
    out
}

/// The level of the atom-centered integration grid a specification asks for (0, 1 or 2; default 1).
pub fn integration_level(spec: &Value) -> Result<u8> {
    match spec.get("integration_level") {
        None => Ok(1),
        Some(v) if v.is_null() => Ok(1),
        Some(v) => v
            .as_u64()
            .filter(|v| *v <= 2)
            .map(|v| v as u8)
            .ok_or_else(|| invalid("NAO integration_level must be 0, 1 or 2")),
    }
}

/// Radial quadrature mapping for atom-centered NAO integration grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RadialGridKind {
    /// Mura–Knowles Log-3 (`r = -alpha * ln(1 - x^3)`): default for all-electron NAO.
    #[default]
    MuraKnowles,
    /// Treutler–Ahlrichs M4 + Gauss–Chebyshev of the second kind.
    TreutlerAhlrichs,
    /// Euler–Maclaurin + Murray–Handy–Laming (`r = R * (q / (1 - q))^2`).
    EulerMaclaurin,
    /// Delley / FHI-aims Log-2 (`r = -r_out * ln(1 - s^2)`).
    DelleyLog2,
}

/// Angular grid pruning policy for atom-centered NAO integration grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AngularPruningKind {
    /// Unified 5-zone Bragg–Slater pruning (core + molecular vacuum tail, crystal-aware outer band).
    #[default]
    Auto,
    /// Classic 5-zone Bragg–Slater core + outer-tail pruning (Murray–Handy–Laming).
    MurrayHandyLaming,
    /// Treutler–Ahlrichs 3-zone core pruning (no outer-tail pruning).
    TreutlerAhlrichs,
    /// Gill–Johnson–Pople SG-1 fixed 5-zone rule (`6/38/86/194/86`).
    Sg1,
    /// Unpruned single-order (molecular) or 2-zone (crystal) Lebedev spheres.
    None,
}

/// Partition-of-unity weight algorithm for atom-centered NAO integration grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PartitionKind {
    /// Stratmann–Scuseria–Frisch (`a = 0.64`) with Becke Bragg–Slater heteronuclear radii shift.
    #[default]
    SsfRadii,
    /// Unweighted Stratmann–Scuseria–Frisch (`a = 0.64`).
    Ssf,
    /// Delley / FHI-aims `rho_free(r) / r^2` atomic density partitioning (smooth cutoff in crystals).
    DelleyR2,
    /// Classic Delley `rho_free(r)` atomic density partitioning.
    Delley,
}

impl RadialGridKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MuraKnowles => "mura-knowles",
            Self::TreutlerAhlrichs => "treutler-ahlrichs",
            Self::EulerMaclaurin => "euler-maclaurin",
            Self::DelleyLog2 => "delley-log2",
        }
    }
}

impl AngularPruningKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::MurrayHandyLaming => "murray-handy-laming",
            Self::TreutlerAhlrichs => "treutler-ahlrichs",
            Self::Sg1 => "sg1",
            Self::None => "none",
        }
    }
}

impl PartitionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SsfRadii => "ssf-radii",
            Self::Ssf => "ssf",
            Self::DelleyR2 => "delley-r2",
            Self::Delley => "delley",
        }
    }
}

/// Resolved numerical integration grid options for an `NAO` calculation.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct GridOptions {
    pub radial_grid: RadialGridKind,
    /// Global explicit radial shell count override (`None` uses the `integration_level` preset).
    pub radial_points: Option<usize>,
    /// Per-element explicit radial shell count overrides keyed by atomic number `Z`.
    pub radial_points_by_z: BTreeMap<u8, usize>,
    pub angular_pruning: AngularPruningKind,
    /// Optional explicit maximum Lebedev degree override (`None` uses the `integration_level` preset).
    pub angular_degree: Option<usize>,
    pub partition: PartitionKind,
}

impl GridOptions {
    /// Radial shell count override for atomic number `z`, if explicitly configured.
    pub fn radial_points_for(&self, z: u8) -> Option<usize> {
        self.radial_points_by_z
            .get(&z)
            .copied()
            .or(self.radial_points)
    }

    /// Parse grid options from a JSON `NAO` basis specification.
    pub fn parse(spec: &Value) -> Result<Self> {
        let mut opts = Self::default();
        if let Some(v) = spec.get("radial_grid").filter(|v| !v.is_null()) {
            let s = v
                .as_str()
                .ok_or_else(|| invalid("NAO radial_grid must be a string"))?
                .trim()
                .to_ascii_lowercase();
            opts.radial_grid = match s.as_str() {
                "auto" | "mura-knowles" | "mura_knowles" | "mk" => RadialGridKind::MuraKnowles,
                "treutler-ahlrichs" | "treutler_ahlrichs" | "ta" | "m4" => {
                    RadialGridKind::TreutlerAhlrichs
                }
                "euler-maclaurin" | "euler_maclaurin" | "mhl" | "murray-handy-laming" => {
                    RadialGridKind::EulerMaclaurin
                }
                "delley-log2" | "delley_log2" | "log2" => RadialGridKind::DelleyLog2,
                _ => {
                    return Err(invalid(format!(
                        "unknown NAO radial_grid {s:?}; expected 'mura-knowles', 'treutler-ahlrichs', 'euler-maclaurin' or 'delley-log2'"
                    )))
                }
            };
        }
        if let Some(v) = spec.get("radial_points").filter(|v| !v.is_null()) {
            if let Some(n) = v.as_u64() {
                let n = usize::try_from(n).unwrap_or(0);
                if n < 8 {
                    return Err(invalid("NAO radial_points must be an integer >= 8"));
                }
                opts.radial_points = Some(n);
            } else if let Some(map) = v.as_object() {
                for (k, val) in map {
                    let n = val
                        .as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .filter(|&u| u >= 8)
                        .ok_or_else(|| {
                            invalid(format!("NAO radial_points[{k:?}] must be an integer >= 8"))
                        })?;
                    if k == "*" {
                        opts.radial_points = Some(n);
                    } else if let Some(z) = parse_element_key(k) {
                        opts.radial_points_by_z.insert(z, n);
                    } else {
                        return Err(invalid(format!(
                            "unknown element key {k:?} in NAO radial_points"
                        )));
                    }
                }
            } else {
                return Err(invalid(
                    "NAO radial_points must be null, an integer >= 8, or a per-element dict",
                ));
            }
        }
        if let Some(v) = spec.get("angular_pruning").filter(|v| !v.is_null()) {
            let s = v
                .as_str()
                .ok_or_else(|| invalid("NAO angular_pruning must be a string"))?
                .trim()
                .to_ascii_lowercase();
            opts.angular_pruning = match s.as_str() {
                "auto" | "unified" => AngularPruningKind::Auto,
                "murray-handy-laming" | "murray_handy_laming" | "mhl" => {
                    AngularPruningKind::MurrayHandyLaming
                }
                "treutler-ahlrichs" | "treutler_ahlrichs" | "ta" => {
                    AngularPruningKind::TreutlerAhlrichs
                }
                "sg1" | "sg-1" => AngularPruningKind::Sg1,
                "none" | "unpruned" | "off" => AngularPruningKind::None,
                _ => {
                    return Err(invalid(format!(
                        "unknown NAO angular_pruning {s:?}; expected 'auto', 'murray-handy-laming', 'treutler-ahlrichs', 'sg1' or 'none'"
                    )))
                }
            };
        }
        if let Some(v) = spec.get("angular_degree").filter(|v| !v.is_null()) {
            let d = v
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .filter(|&u| (3..=95).contains(&u))
                .ok_or_else(|| invalid("NAO angular_degree must be an integer between 3 and 95"))?;
            opts.angular_degree = Some(d);
        }
        if let Some(v) = spec.get("partition").filter(|v| !v.is_null()) {
            let s = v
                .as_str()
                .ok_or_else(|| invalid("NAO partition must be a string"))?
                .trim()
                .to_ascii_lowercase();
            opts.partition = match s.as_str() {
                "auto" | "ssf-radii" | "ssf_radii" => PartitionKind::SsfRadii,
                "ssf" | "stratmann" => PartitionKind::Ssf,
                "delley-r2" | "delley_r2" | "rho-r2" | "rho_r2" => PartitionKind::DelleyR2,
                "delley" => PartitionKind::Delley,
                _ => {
                    return Err(invalid(format!(
                        "unknown NAO partition {s:?}; expected 'ssf-radii', 'ssf', 'delley-r2' or 'delley'"
                    )))
                }
            };
        }
        Ok(opts)
    }
}

fn parse_element_key(key: &str) -> Option<u8> {
    let trimmed = key.trim();
    if let Ok(z) = trimmed.parse::<u8>() {
        return (1..=118).contains(&z).then_some(z);
    }
    const SYMBOLS: [&str; 118] = [
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
        "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga",
        "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
        "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm",
        "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
        "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa",
        "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg",
        "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    ];
    SYMBOLS
        .iter()
        .position(|s| s.eq_ignore_ascii_case(trimmed))
        .map(|i| (i + 1) as u8)
}

/// Bragg–Slater empirical atomic radii in Bohr (Slater 1964 / Treutler–Ahlrichs 1995 / Becke 1988).
/// Used for heteronuclear SSF radius adjustments, Euler–Maclaurin radial scaling, and Bragg–Slater
/// angular pruning zones across the periodic table (`Z = 1..=118`).
pub fn bragg_slater_bohr(z: u8) -> f64 {
    // Values in Angstrom (Slater 1964; noble gases & transactinides follow covalent/extrapolated
    // radii per Becke 1988 / Treutler-Ahlrichs 1995), converted to Bohr.
    const ANG: [f64; 118] = [
        // 1-10: H..Ne
        0.35, 0.35, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 0.45, // 11-18: Na..Ar
        1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 0.95, // 19-36: K..Kr
        2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35, 1.30, 1.25, 1.15,
        1.15, 1.15, 1.10, // 37-54: Rb..Xe
        2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35, 1.30, 1.35, 1.40, 1.60, 1.55, 1.55, 1.45, 1.45,
        1.40, 1.40, 1.30, // 55-86: Cs..Rn
        2.60, 2.15, 1.95, 1.85, 1.85, 1.85, 1.85, 1.85, 1.85, 1.80, 1.75, 1.75, 1.75, 1.75, 1.75,
        1.75, 1.75, 1.55, 1.45, 1.35, 1.35, 1.30, 1.35, 1.35, 1.35, 1.50, 1.90, 1.80, 1.60, 1.90,
        1.45, 1.45, // 87-118: Fr..Og
        2.60, 2.15, 1.95, 1.80, 1.80, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75,
        1.75, 1.75, 1.55, 1.45, 1.35, 1.35, 1.30, 1.35, 1.35, 1.35, 1.50, 1.90, 1.80, 1.60, 1.90,
        1.45, 1.45,
    ];
    let ang = ANG
        .get(usize::from(z).saturating_sub(1))
        .copied()
        .unwrap_or(1.50);
    ang * 1.889_726_124_625_770_2
}
pub fn build(ctx: &Context, z: u8, spec: &Value) -> Result<Vec<(usize, Arc<Table>)>> {
    Ok(build_species(ctx, z, spec)?.0)
}
/// Pure thread-safe snapshot of a converged free reference atom (`Send + Sync`, independent of
/// per-calculation `Buffer` reservations), cached across species builds of the same
/// `(z, functional, relativity, points, r_max)`.
pub(crate) struct CachedFreeAtom {
    pub r: Vec<f64>,
    pub effective: Vec<f64>,
    pub occupations: Vec<(usize, usize, f64)>,
    pub eigenvalues: Vec<f64>,
    pub orbitals: Vec<Vec<f64>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FreeAtomKey {
    z: u8,
    functional: String,
    scalar: bool,
    points: usize,
    r_max_bits: u64,
}

static FREE_ATOM_CACHE: OnceLock<Mutex<HashMap<FreeAtomKey, Arc<CachedFreeAtom>>>> =
    OnceLock::new();

fn cached_free_atom(
    ctx: &Context,
    z: u8,
    options: &AtomOptions,
    functional: &str,
    relativity: Treatment,
) -> Result<Arc<CachedFreeAtom>> {
    let key = FreeAtomKey {
        z,
        functional: functional.to_string(),
        scalar: relativity != Treatment::None,
        points: options.points,
        r_max_bits: options.r_max.to_bits(),
    };
    let cache = FREE_ATOM_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
    {
        return Ok(hit);
    }
    let free = if relativity == Treatment::None {
        atom::solve_converged(ctx, z, options, functional, None, None)?
    } else {
        let model = AtomModel {
            functional: functional.to_string(),
            relativity,
            j_shares: JShares::LowerFirst,
        };
        atom::solve_model_converged(ctx, z, options, &model, None, None)?
    };
    if !free.converged {
        return Err(invalid(format!(
            "the native free reference atom for element {z} ({functional}) did not converge"
        )));
    }
    let snap = Arc::new(CachedFreeAtom {
        r: free.r.as_slice().to_vec(),
        effective: free.effective.as_slice().to_vec(),
        occupations: free.occupations.clone(),
        eigenvalues: free.eigenvalues.clone(),
        orbitals: free
            .orbitals
            .iter()
            .map(|b| b.as_slice().to_vec())
            .collect(),
    });
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, snap.clone());
    Ok(snap)
}

/// Summary of an element's valence shells and baseline confinement cutoffs (used by the
/// automated `nao_optimize` table generator).
#[derive(Clone, Debug)]
pub struct ReferenceShellInfo {
    /// Valence shells `l -> (n, mean_radius_bohr)`.
    pub valence: BTreeMap<usize, (usize, f64)>,
    pub l_max: usize,
    pub l_outer: usize,
    /// Baseline `energy_shift` valence cutoffs `l -> r_c_bohr`.
    pub baseline_cutoffs: BTreeMap<usize, f64>,
}

/// Inspect an element's valence shell structure and baseline `energy_shift` confinement cutoffs.
pub fn reference_shell_info(
    ctx: &Context,
    z: u8,
    functional: &str,
    relativity: Treatment,
    shift_ev: f64,
) -> Result<ReferenceShellInfo> {
    let r_max = 25.0;
    let points = 4000usize.max((f64::from(z) * r_max / RESOLUTION).ceil() as usize);
    let h = r_max / (points as f64 + 1.0);
    let options = AtomOptions {
        points,
        r_max,
        max_iterations: 200,
        tolerance: 1e-6,
        mixing: 0.3,
    };
    let free = cached_free_atom(ctx, z, &options, functional, relativity)?;
    let r = free.r.as_slice();
    let outer = free
        .occupations
        .iter()
        .map(|s| s.0)
        .max()
        .ok_or_else(|| invalid("empty atomic occupations"))?;
    let mut valence = BTreeMap::new();
    for (i, &(n, l, _)) in free.occupations.iter().enumerate() {
        if n == outer || (l == 2 && n + 1 == outer) || (l == 3 && n + 2 == outer) {
            let u = free.orbitals[i].as_slice();
            let radius = trap(u.iter().zip(r).map(|(u, r)| u * u * r), points, h)
                / trap(u.iter().map(|u| u * u), points, h);
            valence.insert(l, (n, radius));
        }
    }
    let l_max = *valence
        .keys()
        .last()
        .ok_or_else(|| invalid("empty valence shells"))?;
    let l_outer = free
        .occupations
        .iter()
        .filter(|s| s.0 == outer)
        .map(|s| s.1)
        .max()
        .unwrap_or(l_max);

    let mapped_points = points.min(1200);
    let grid = if relativity == Treatment::None {
        RadialGrid::mapped_point_nucleus(mapped_points, r_max, z)?
    } else {
        RadialGrid::for_treatment(relativity, mapped_points, r_max, z)?
    };
    let nuclear_mapped = grid.nuclear_potential();
    let nuclear_recipe: Vec<f64> = if relativity == Treatment::None {
        r.iter().map(|&rv| -f64::from(z) / rv).collect()
    } else {
        let r_nuc = nuclear_radius(f64::from(z));
        r.iter()
            .map(|&rv| {
                if rv >= r_nuc {
                    -f64::from(z) / rv
                } else {
                    -f64::from(z) * (3. - (rv / r_nuc).powi(2)) / (2. * r_nuc)
                }
            })
            .collect()
    };
    let v_smooth_recipe: Vec<f64> = free
        .effective
        .iter()
        .zip(&nuclear_recipe)
        .map(|(v, vn)| v - vn)
        .collect();
    let v_smooth_free = interp_uniform(r, &v_smooth_recipe, grid.r());
    let v_free_mapped: Vec<f64> = nuclear_mapped
        .iter()
        .zip(&v_smooth_free)
        .map(|(vn, vs)| vn + vs)
        .collect();
    let free_terms = grid.potential_terms(&v_smooth_free)?;
    let delta_e_ha = shift_ev / HARTREE_TO_EV;
    let mut baseline_cutoffs = BTreeMap::new();
    for (i, &(n, l, _)) in free.occupations.iter().enumerate() {
        let is_val = n == outer || (l == 2 && n + 1 == outer) || (l == 3 && n + 2 == outer);
        if !is_val {
            continue;
        }
        let eps_free = free.eigenvalues[i];
        let (r_peak, r_tail) = shell_radii(r, &free.orbitals[i], 0.01);
        let rc = if eps_free <= -1e-3 {
            solve_energy_shift_shell(
                ctx,
                z,
                &grid,
                r,
                relativity,
                &v_free_mapped,
                &v_smooth_free,
                &free_terms,
                (n, l, eps_free),
                (r_peak, r_tail),
                delta_e_ha,
                (DEFAULT_SHIFT_ALPHA, DEFAULT_SHIFT_SCALE),
                r_max,
            )?
            .0
        } else {
            (r_tail * 1.4).clamp(4.0, 12.0)
        };
        baseline_cutoffs.insert(l, rc);
    }
    Ok(ReferenceShellInfo {
        valence,
        l_max,
        l_outer,
        baseline_cutoffs,
    })
}

/// Solve a single radial orbital confined by the smooth wall at fixed cutoff `r_c`.
#[allow(clippy::too_many_arguments)]
fn solve_fixed_cutoff_shell(
    ctx: &Context,
    grid: &RadialGrid,
    r_recipe: &[f64],
    relativity: Treatment,
    v_free_mapped: &[f64],
    v_smooth_free: &[f64],
    free_terms: &relativity::PotentialTerms,
    (n, l, eps_free): (usize, usize, f64),
    r_c: f64,
    (alpha, scale): (f64, f64),
) -> Result<(Vec<f64>, f64)> {
    let nodes = n - l - 1;
    let r_m = grid.r();
    let v_tot: Vec<f64> = (0..r_m.len())
        .map(|k| v_free_mapped[k] + smooth_wall(r_m[k], r_c, alpha, scale, WALL_CAP))
        .collect();
    let terms = if relativity == Treatment::None {
        None
    } else {
        let v_sm: Vec<f64> = (0..r_m.len())
            .map(|k| v_smooth_free[k] + smooth_wall(r_m[k], r_c, alpha, scale, WALL_CAP))
            .collect();
        Some(grid.potential_terms(&v_sm)?)
    };
    let use_terms = terms.as_ref().unwrap_or(free_terms);
    let (phi, eps) = relativity::solve_radial_mapped(
        ctx,
        grid,
        &v_tot,
        l,
        nodes,
        (relativity, None),
        (Some(eps_free), use_terms),
        None,
    )?;
    let u_mapped = grid.radial_function(&phi);
    let u_recipe = interp_monotone(grid.r(), &u_mapped, r_recipe);
    Ok((u_recipe, eps))
}

/// [`build`] with the free-atom potential of the atomic ZORA kinetic operator (when
/// `relativity` is `"scalar"`) and the unconditional free-atom effective potential for SAP
/// initial guesses.
#[allow(clippy::type_complexity)]
pub fn build_species(
    ctx: &Context,
    z: u8,
    spec: &Value,
) -> Result<(
    Vec<(usize, Arc<Table>)>,
    Option<AtomPotential>,
    AtomPotential,
)> {
    let points = spec["points"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("NAO points must be an integer"))?;
    let r_max = real(spec, "r_max")?;
    let onset = real(spec, "onset")?;
    let width = real(spec, "width")?;
    let scale = real(spec, "scale")?;
    let end = real(spec, "wall_radius")?;
    let tolerance = real(spec, "linear_dependence_tol")?;
    // The basis size: `n_zeta` radial functions per valence channel (1 to 4) and `n_polarization`
    // polarization shells (0 to 2); `diffuse` shells of diffuse s, p and `l_max` functions, each
    // with its own wall far enough out not to cut the tail of an anion (absent: none).
    let n_zeta = spec["n_zeta"]
        .as_u64()
        .filter(|v| (1..=4).contains(v))
        .ok_or_else(|| invalid("NAO n_zeta must be 1, 2, 3 or 4"))?;
    let n_polarization = spec["n_polarization"]
        .as_u64()
        .filter(|v| *v <= 2)
        .ok_or_else(|| invalid("NAO n_polarization must be 0, 1 or 2"))?;
    let diffuse = match spec.get("diffuse").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v
            .as_u64()
            .filter(|v| *v <= 2)
            .ok_or_else(|| invalid("NAO diffuse must be 0, 1 or 2"))? as usize,
    };
    let tail = if spec["tail_norm"].is_null() {
        None
    } else {
        Some(real(spec, "tail_norm")?)
    };
    if points < 4
        || points > i32::MAX as usize
        || r_max <= 0.
        || onset < 0.
        || width <= 0.
        || scale < 0.
        || onset + width > r_max
        || end <= 0.
        || end > r_max
        || tolerance <= 0.
        || tail.is_some_and(|v| !(0. ..1.).contains(&v))
    {
        return Err(invalid("invalid NAO radial grid, wall or norm options"));
    }
    // The radial grid is uniform: it resolves the 1s core (width 1/Z) only while `Z h` is small,
    // so a heavy element gets as many points as that takes (nothing changes up to Z = 16:
    // at 0.2 the total energy of the free zinc atom was 0.16 Ha high, at 0.1 it is 1 mHa).
    let points = points.max((z as f64 * r_max / RESOLUTION).ceil() as usize);
    let relativity = match spec.get("relativity").and_then(Value::as_str) {
        None | Some("none") => Treatment::None,
        Some("scalar") => Treatment::Scalar,
        Some("auto") => {
            if z >= AUTO_RELATIVITY_MIN_Z {
                Treatment::Scalar
            } else {
                Treatment::None
            }
        }
        Some(_) => {
            return Err(invalid(
                "NAO relativity must be \"none\", \"auto\" or \"scalar\"",
            ))
        }
    };
    // The functional of the reference atom (absent: `"lda"`). A gradient-corrected calculation
    // gets its basis from the atom of its own functional, whose orbitals differ in shape from
    // the local-density ones.
    let reference = match spec.get("reference_functional").filter(|v| !v.is_null()) {
        None => "lda",
        Some(v) => v
            .as_str()
            .ok_or_else(|| invalid("NAO reference_functional must be a functional name"))?,
    };
    let h = r_max / (points as f64 + 1.);
    let options = AtomOptions {
        points,
        r_max,
        max_iterations: 200,
        tolerance: 1e-6,
        mixing: 0.3,
    };
    let energy_shift_ev = match spec.get("energy_shift").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::Bool(false)) => None,
        Some(Value::String(s)) if s == "auto" => Some(DEFAULT_ENERGY_SHIFT_EV),
        Some(v) => {
            let ev = v
                .as_f64()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| {
                    invalid("NAO energy_shift must be a non-negative finite number in eV")
                })?;
            if ev == 0.0 {
                None
            } else if ev < MIN_ENERGY_SHIFT_EV {
                return Err(invalid(format!(
                    "NAO energy_shift must be at least {MIN_ENERGY_SHIFT_EV} eV, got {ev}"
                )));
            } else {
                Some(ev)
            }
        }
    };
    let (shift_scale, shift_alpha) =
        match spec.get("confinement_potential").filter(|v| !v.is_null()) {
            None => (DEFAULT_SHIFT_SCALE, DEFAULT_SHIFT_ALPHA),
            Some(v) => {
                let arr = v.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                    invalid("NAO confinement_potential must be [scale_Ha, inner_fraction]")
                })?;
                let s = arr[0]
                    .as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .ok_or_else(|| invalid("NAO confinement_potential scale must be positive"))?;
                let a = arr[1]
                    .as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0 && *x < 1.0)
                    .ok_or_else(|| {
                        invalid("NAO confinement_potential inner_fraction must lie in (0, 1)")
                    })?;
                (s, a)
            }
        };
    let zeta_mode = match spec.get("zeta_mode").and_then(Value::as_str) {
        None | Some("hydrogenic") => "hydrogenic",
        Some("split_valence") | Some("split-valence") => "split_valence",
        Some(other) => {
            return Err(invalid(format!(
                "unknown NAO zeta_mode {other:?}; use 'hydrogenic' or 'split_valence'"
            )))
        }
    };
    let polarization_mode = match spec.get("polarization_mode").and_then(Value::as_str) {
        None | Some("hydrogenic") => "hydrogenic",
        Some("perturbative") => "perturbative",
        Some(other) => {
            return Err(invalid(format!(
                "unknown NAO polarization_mode {other:?}; use 'hydrogenic' or 'perturbative'"
            )))
        }
    };
    let explicit_tier = match spec.get("tier").and_then(Value::as_str) {
        None | Some("auto") => None,
        Some(s) => Some(NaoTier::parse(s).ok_or_else(|| {
            invalid(format!(
                "unknown NAO tier {s:?}; use 'auto', 'fast', 'standard', 'accurate', or 'off'"
            ))
        })?),
    };
    let active_recipe: Option<(ElementRecipe, NaoTier)> =
        if let Some(ov) = spec.get("recipe_override").filter(|v| !v.is_null()) {
            let rec = ElementRecipe::from_value(ov)
                .map_err(|e| invalid(format!("invalid NAO recipe_override: {e}")))?;
            Some((rec, explicit_tier.unwrap_or(NaoTier::Standard)))
        } else if explicit_tier == Some(NaoTier::Off) {
            None
        } else if let Some(t) = explicit_tier {
            super::nao_recipes::lookup(z).cloned().map(|r| (r, t))
        } else if spec.get("tier").and_then(Value::as_str) == Some("auto")
            && energy_shift_ev.is_some_and(|ev| (ev - 0.01).abs() < 1e-9)
            && zeta_mode == "hydrogenic"
            && polarization_mode == "hydrogenic"
            && matches!((n_zeta, n_polarization), (2, 1) | (3, 2))
        {
            let t = if n_zeta == 3 {
                NaoTier::Accurate
            } else {
                NaoTier::Standard
            };
            super::nao_recipes::lookup(z).cloned().map(|r| (r, t))
        } else {
            None
        };
    let (n_d, n_f) = match z {
        57..=71 => (Some(5), Some(4)),
        89..=103 => (Some(6), Some(5)),
        _ => (None, None),
    };
    let use_per_shell = active_recipe.is_some() || energy_shift_ev.is_some();
    let (
        r_vec,
        effective_vec,
        occupations_vec,
        orbitals_vec,
        onset,
        width,
        end,
        scale,
        mut functions,
        channel_walls,
    ): (
        Vec<f64>,
        Vec<f64>,
        Vec<(usize, usize, f64)>,
        Vec<Vec<f64>>,
        f64,
        f64,
        f64,
        f64,
        Vec<Function>,
        BTreeMap<usize, (f64, f64)>,
    ) = if use_per_shell {
        let free = cached_free_atom(ctx, z, &options, reference, relativity)?;
        // The exponentially mapped grid resolves the 1s cusp down to ~1e-5/Z Bohr in 1200 nodes
        // (25x faster than using the dense uniform core-resolution node count on heavy elements).
        let mapped_points = points.min(1200);
        let grid = if relativity == Treatment::None {
            RadialGrid::mapped_point_nucleus(mapped_points, r_max, z)?
        } else {
            RadialGrid::for_treatment(relativity, mapped_points, r_max, z)?
        };
        let r_recipe = free.r.as_slice();
        let nuclear_mapped = grid.nuclear_potential();
        let nuclear_recipe: Vec<f64> = if relativity == Treatment::None {
            r_recipe.iter().map(|&rv| -f64::from(z) / rv).collect()
        } else {
            let r_nuc = nuclear_radius(f64::from(z));
            r_recipe
                .iter()
                .map(|&rv| {
                    if rv >= r_nuc {
                        -f64::from(z) / rv
                    } else {
                        -f64::from(z) * (3. - (rv / r_nuc).powi(2)) / (2. * r_nuc)
                    }
                })
                .collect()
        };
        let v_smooth_recipe: Vec<f64> = free
            .effective
            .iter()
            .zip(&nuclear_recipe)
            .map(|(v, vn)| v - vn)
            .collect();
        let v_smooth_free = interp_uniform(r_recipe, &v_smooth_recipe, grid.r());
        let v_free_mapped: Vec<f64> = nuclear_mapped
            .iter()
            .zip(&v_smooth_free)
            .map(|(vn, vs)| vn + vs)
            .collect();
        let free_terms = grid.potential_terms(&v_smooth_free)?;
        let virtual_shells: Vec<(usize, usize)> = [(n_d, 2), (n_f, 3)]
            .into_iter()
            .filter_map(|(n, l)| n.map(|n| (n, l)))
            .filter(|&(n, l)| !free.occupations.iter().any(|s| s.0 == n && s.1 == l))
            .collect();
        let outer_n = free.occupations.iter().map(|s| s.0).max().unwrap_or(0);
        let mut occ_results: Vec<Option<(f64, Vec<f64>, f64)>> =
            Vec::with_capacity(free.occupations.len());
        let mut max_val_rc = 0.0_f64;
        if let Some((ref recipe, tier)) = active_recipe {
            // Fast pre-optimized recipe path: solve each shell directly at its calibrated cutoff
            // radius with zero Brent root-finding iterations.
            let fast_scale = if tier == NaoTier::Fast { 0.85 } else { 1.0 };
            let recipe_max_rc = recipe
                .shell_cutoffs_bohr
                .values()
                .copied()
                .fold(6.0_f64, f64::max)
                * fast_scale;
            for (i, &(n, l, _)) in free.occupations.iter().enumerate() {
                let is_val =
                    n == outer_n || (l == 2 && n + 1 == outer_n) || (l == 3 && n + 2 == outer_n);
                let eps_free = free.eigenvalues[i];
                let r_c = if is_val {
                    recipe
                        .shell_cutoffs_bohr
                        .get(&l)
                        .copied()
                        .unwrap_or(recipe_max_rc)
                        * fast_scale
                } else {
                    let (r_peak, r_tail) = shell_radii(r_recipe, &free.orbitals[i], 1e-6);
                    (r_tail / shift_alpha)
                        .max(r_peak + 2.0)
                        .clamp(3.0, recipe_max_rc.max(3.5))
                }
                .min(r_max - 0.5);
                let (u_vec, eps) = solve_fixed_cutoff_shell(
                    ctx,
                    &grid,
                    r_recipe,
                    relativity,
                    &v_free_mapped,
                    &v_smooth_free,
                    &free_terms,
                    (n, l, eps_free),
                    r_c,
                    (shift_alpha, shift_scale),
                )?;
                if is_val {
                    max_val_rc = max_val_rc.max(r_c);
                }
                occ_results.push(Some((r_c, u_vec, eps)));
            }
        } else {
            let shift_ev = energy_shift_ev.expect("per-shell branch requires shift or recipe");
            let delta_e_ha = shift_ev / HARTREE_TO_EV;
            let core_delta_e_ha = shift_ev.min(1e-4) / HARTREE_TO_EV;
            let solved_occ: Vec<Result<Option<(f64, Vec<f64>, f64)>>> = free
                .occupations
                .iter()
                .enumerate()
                .map(|(i, &(n, l, _))| {
                    let eps_free = free.eigenvalues[i];
                    if eps_free > -1e-3 {
                        return Ok(None);
                    }
                    let is_val = n == outer_n
                        || (l == 2 && n + 1 == outer_n)
                        || (l == 3 && n + 2 == outer_n);
                    let shell_de = if is_val { delta_e_ha } else { core_delta_e_ha };
                    let (r_peak, r_tail) = shell_radii(r_recipe, &free.orbitals[i], 0.01);
                    solve_energy_shift_shell(
                        ctx,
                        z,
                        &grid,
                        r_recipe,
                        relativity,
                        &v_free_mapped,
                        &v_smooth_free,
                        &free_terms,
                        (n, l, eps_free),
                        (r_peak, r_tail),
                        shell_de,
                        (shift_alpha, shift_scale),
                        r_max,
                    )
                    .map(Some)
                })
                .collect();
            for item in solved_occ {
                let entry = item?;
                if let Some((rc, _, _)) = &entry {
                    max_val_rc = max_val_rc.max(*rc);
                }
                occ_results.push(entry);
            }
        }
        let fallback_rc = if max_val_rc > 0.0 {
            max_val_rc
        } else {
            valence_radius_slices(r_recipe, &free.occupations, &free.orbitals, 0.01)
                .clamp(2.0, 0.9 * r_max)
        };
        let mut funcs = Vec::with_capacity(free.occupations.len() + virtual_shells.len());
        let mut ch_walls: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
        for (i, &(n, l, q)) in free.occupations.iter().enumerate() {
            let valence = q > 0.
                && !virtual_shells.iter().any(|s| s.1 == l)
                && !free
                    .occupations
                    .iter()
                    .any(|s| s.1 == l && s.0 > n && s.2 > 0.);
            let (r_c, u_vec, energy) = match occ_results[i].take() {
                Some(res) => res,
                None => {
                    // Weakly bound/unbound shell falls back to the largest valence cutoff.
                    let (u_fb, eps) = solve_fixed_cutoff_shell(
                        ctx,
                        &grid,
                        r_recipe,
                        relativity,
                        &v_free_mapped,
                        &v_smooth_free,
                        &free_terms,
                        (n, l, free.eigenvalues[i]),
                        fallback_rc,
                        (shift_alpha, shift_scale),
                    )?;
                    (fallback_rc, u_fb, eps)
                }
            };
            let w_shell = (1. - shift_alpha) * r_c;
            if valence {
                ch_walls.insert(l, (r_c, w_shell));
            }
            let mut u = ctx.allocate::<f64>(points)?;
            for (dst, (&src, &ri)) in u.as_mut_slice().iter_mut().zip(u_vec.iter().zip(r_recipe)) {
                *dst = if ri < r_c { src } else { 0.0 };
            }
            let norm = trap(u.as_slice().iter().map(|v| v * v), points, h).sqrt();
            if !(norm > 1e-6) {
                return Err(invalid(format!(
                    "NAO energy_shift shell ({n}, {l}) of element {z} has vanishing norm"
                )));
            }
            for v in u.as_mut_slice() {
                *v /= norm;
            }
            funcs.push(Function {
                l,
                u,
                energy,
                minimal: true,
                valence,
                wall: Some((r_c, w_shell)),
            });
        }
        // Virtual lanthanide/actinide shells inherit the outermost valence cutoff radius.
        if !virtual_shells.is_empty() {
            let mut v_virt = ctx.allocate::<f64>(points)?;
            for (i, &ri) in r_recipe.iter().enumerate() {
                v_virt.as_mut_slice()[i] = free.effective[i]
                    + smooth_wall(ri, fallback_rc, shift_alpha, shift_scale, WALL_CAP);
            }
            let w_fb = (1. - shift_alpha) * fallback_rc;
            for &(n, l) in &virtual_shells {
                let (u, energy) =
                    radial_state(ctx, r_recipe, v_virt.as_slice(), l, n, fallback_rc)?;
                ch_walls.insert(l, (fallback_rc, w_fb));
                funcs.push(Function {
                    l,
                    u,
                    energy,
                    minimal: true,
                    valence: true,
                    wall: Some((fallback_rc, w_fb)),
                });
            }
        }
        let end_outer = fallback_rc;
        let width_outer = (1. - shift_alpha) * end_outer;
        let onset_outer = shift_alpha * end_outer;
        (
            free.r.clone(),
            free.effective.clone(),
            free.occupations.clone(),
            free.orbitals.clone(),
            onset_outer,
            width_outer,
            end_outer,
            shift_scale,
            funcs,
            ch_walls,
        )
    } else {
        // Legacy global onset/width wall (with optional valence_tail outward shift).
        let (onset, end) = match spec.get("valence_tail").filter(|v| !v.is_null()) {
            None => (onset, end),
            Some(v) => {
                let fraction = v
                    .as_f64()
                    .filter(|t| (0. ..1.).contains(t))
                    .ok_or_else(|| invalid("NAO valence_tail must be in [0, 1)"))?;
                if fraction == 0. {
                    (onset, end)
                } else {
                    let free = cached_free_atom(ctx, z, &options, reference, relativity)?;
                    let floor = valence_radius_slices(
                        free.r.as_slice(),
                        &free.occupations,
                        &free.orbitals,
                        fraction,
                    );
                    if floor > onset {
                        if floor + width > r_max {
                            return Err(invalid("NAO valence_tail needs a wall beyond r_max"));
                        }
                        (floor, floor + width)
                    } else {
                        (onset, end)
                    }
                }
            }
        };
        let mut confinement = ctx.allocate::<f64>(points)?;
        for i in 0..points {
            confinement.as_mut_slice()[i] = wall((i + 1) as f64 * h, onset, width, scale);
        }
        let capped: Vec<f64> = confinement
            .as_slice()
            .iter()
            .map(|v| v.min(WALL_CAP))
            .collect();
        let atom = if relativity == Treatment::None {
            atom::solve_converged(
                ctx,
                z,
                &options,
                reference,
                None,
                Some(confinement.as_slice()),
            )?
        } else {
            let model = AtomModel {
                functional: reference.to_string(),
                relativity,
                j_shares: JShares::LowerFirst,
            };
            atom::solve_model_converged(ctx, z, &options, &model, None, Some(&capped))?
        };
        if !atom.converged {
            return Err(invalid(
                "the native confined LDA reference atom did not converge",
            ));
        }
        let r = atom.r.as_slice();
        let mut potential = ctx.allocate::<f64>(points)?;
        for i in 0..points {
            potential.as_mut_slice()[i] = atom.effective.as_slice()[i] + confinement.as_slice()[i];
        }
        let virtual_shells: Vec<(usize, usize)> = [(n_d, 2), (n_f, 3)]
            .into_iter()
            .filter_map(|(n, l)| n.map(|n| (n, l)))
            .filter(|&(n, l)| !atom.occupations.iter().any(|s| s.0 == n && s.1 == l))
            .collect();
        let mut functions = vec![];
        for (i, &(n, l, q)) in atom.occupations.iter().enumerate() {
            let valence = q > 0.
                && !virtual_shells.iter().any(|s| s.1 == l)
                && !atom
                    .occupations
                    .iter()
                    .any(|s| s.1 == l && s.0 > n && s.2 > 0.);
            let (u, energy) = if relativity == Treatment::None {
                radial_state(ctx, r, potential.as_slice(), l, n, onset + width)?
            } else {
                let mut u = ctx.allocate::<f64>(points)?;
                u.as_mut_slice()
                    .copy_from_slice(atom.orbitals[i].as_slice());
                (u, atom.eigenvalues[i])
            };
            functions.push(Function {
                l,
                u,
                energy,
                minimal: true,
                valence,
                wall: None,
            });
        }
        let alpha2 = 1. / (137.035999084_f64 * 137.035999084);
        for (i, &(n, l, _)) in atom.occupations.iter().enumerate() {
            let f = &functions[i];
            let u = f.u.as_slice();
            let norm2 = trap(u.iter().map(|v| v * v), points, h);
            let peak = u.iter().fold(0f64, |a, v| a.max(v.abs()));
            let mut nodes = 0;
            let mut sign = 0.;
            for (v, &radius) in u.iter().zip(r) {
                if radius < end && v.abs() > 1e-6 * peak {
                    if sign * v < 0. {
                        nodes += 1;
                    }
                    sign = v.signum();
                }
            }
            let mass = (0..points)
                .map(|k| 1. + (f.energy - atom.effective.as_slice()[k] - capped[k]) * alpha2 / 2.)
                .fold(f64::INFINITY, f64::min);
            if !(norm2 > 1e-6)
                || nodes != n - l - 1
                || (relativity != Treatment::None && mass <= 0.)
            {
                return Err(invalid(format!(
                    "the NAO reference shell {n}{} of element {z} is spurious (energy {:e} Ha, norm^2 {:e}, {nodes} nodes, smallest mass factor {mass:e}): the wall or the element is outside what the reference atom supports",
                    ["s", "p", "d", "f", "g"].get(l).copied().unwrap_or("?"),
                    f.energy,
                    norm2
                )));
            }
        }
        for &(n, l) in &virtual_shells {
            let (u, energy) = radial_state(ctx, r, potential.as_slice(), l, n, onset + width)?;
            functions.push(Function {
                l,
                u,
                energy,
                minimal: true,
                valence: true,
                wall: None,
            });
        }
        (
            atom.r.as_slice().to_vec(),
            atom.effective.as_slice().to_vec(),
            atom.occupations.clone(),
            atom.orbitals
                .iter()
                .map(|b| b.as_slice().to_vec())
                .collect(),
            onset,
            width,
            end,
            scale,
            functions,
            BTreeMap::new(),
        )
    };
    let r = r_vec.as_slice();
    let outer = occupations_vec
        .iter()
        .map(|s| s.0)
        .max()
        .ok_or_else(|| invalid("empty atomic occupations"))?;
    let mut valence = BTreeMap::new();
    for (i, &(n, l, _)) in occupations_vec.iter().enumerate() {
        if n == outer || (l == 2 && n + 1 == outer) || (l == 3 && n + 2 == outer) {
            let u = orbitals_vec[i].as_slice();
            let radius = trap(u.iter().zip(r).map(|(u, r)| u * u * r), points, h)
                / trap(u.iter().map(|u| u * u), points, h);
            valence.insert(l, (n, radius));
        }
    }
    let l_max = *valence
        .keys()
        .last()
        .ok_or_else(|| invalid("empty valence shells"))?;
    let outer_radius = valence.values().map(|s| s.1).fold(0f64, f64::max);
    let split_norm = match spec.get("split_norm").filter(|v| !v.is_null()) {
        None => 0.25,
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite() && *x > 0.0 && *x < 1.0)
            .ok_or_else(|| invalid("NAO split_norm must lie in (0, 1)"))?,
    };
    let mut extras: Vec<(usize, usize, f64, usize)> = vec![];
    let outer_polarization = spec
        .get("outer_polarization")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let l_outer = occupations_vec
        .iter()
        .filter(|s| s.0 == outer)
        .map(|s| s.1)
        .max()
        .unwrap_or(l_max);
    if let Some((ref recipe, tier)) = active_recipe {
        // Pre-optimized recipe extra functions (Tier 1, plus Tier 2 when `tier == Accurate`).
        let fast_scale = if tier == NaoTier::Fast { 0.85 } else { 1.0 };
        let iter_extras = recipe.tier1.iter().chain(if tier == NaoTier::Accurate {
            recipe.tier2.iter()
        } else {
            [].iter()
        });
        for ex in iter_extras {
            if ex.l > MAX_L {
                continue;
            }
            let parent_rc = channel_walls.get(&ex.parent_l).map_or(end, |&(rc, _)| rc);
            let target_rc = (ex.r_c * fast_scale).min(parent_rc).min(r_max - 0.5);
            let target_w = (1.0 - shift_alpha) * target_rc;
            let target_onset = (target_rc - target_w).max(0.5);
            if ex.kind == "perturbative" {
                let n_occ_pol = functions
                    .iter()
                    .filter(|f| f.minimal && f.l == ex.l)
                    .count();
                if let Some(parent) = functions
                    .iter()
                    .rev()
                    .find(|f| f.minimal && f.valence && f.l == ex.parent_l)
                {
                    let p_u = parent.u.as_slice().to_vec();
                    let p_e = parent.energy;
                    functions.push(perturbative_polarization(
                        ctx,
                        r,
                        &effective_vec,
                        &p_u,
                        p_e,
                        ex.l,
                        n_occ_pol,
                        (target_rc, target_w, shift_scale, true),
                    )?);
                }
            } else {
                let mut f = hydrogenic(
                    ctx,
                    r,
                    (ex.n, ex.l, ex.param),
                    (target_onset, target_w, shift_scale),
                    tail,
                )?;
                f.wall = match f.wall {
                    Some((eff_end, eff_w)) if eff_end < target_rc => {
                        Some((eff_end, eff_w.min(target_w)))
                    }
                    _ => Some((target_rc, target_w)),
                };
                functions.push(f);
            }
        }
    } else if n_polarization >= 1 {
        if polarization_mode == "perturbative" {
            let count_occ = |target_l: usize, funcs: &[Function]| {
                funcs
                    .iter()
                    .filter(|f| f.minimal && f.l == target_l)
                    .count()
            };
            let make_pol = |parent_l: usize,
                            target_l: usize,
                            parent_u: &[f64],
                            parent_e: f64,
                            n_occ_pol: usize| {
                let (rc, wc) = channel_walls
                    .get(&parent_l)
                    .copied()
                    .unwrap_or((end, width));
                perturbative_polarization(
                    ctx,
                    r,
                    &effective_vec,
                    parent_u,
                    parent_e,
                    target_l,
                    n_occ_pol,
                    (rc, wc, scale, energy_shift_ev.is_some()),
                )
            };
            if let Some(p_max) = functions
                .iter()
                .rev()
                .find(|f| f.minimal && f.valence && f.l == l_max)
            {
                let p_u = p_max.u.as_slice().to_vec();
                let p_e = p_max.energy;
                let pol1 = make_pol(
                    l_max,
                    l_max + 1,
                    &p_u,
                    p_e,
                    count_occ(l_max + 1, &functions),
                )?;
                if n_polarization >= 2 {
                    let pol1_u = pol1.u.as_slice().to_vec();
                    let pol2 = make_pol(
                        l_max,
                        l_max + 2,
                        &pol1_u,
                        p_e,
                        count_occ(l_max + 2, &functions),
                    )?;
                    functions.push(pol2);
                }
                functions.push(pol1);
            }
            if l_outer < l_max && outer_polarization {
                if let Some(p_out) = functions
                    .iter()
                    .rev()
                    .find(|f| f.minimal && f.valence && f.l == l_outer)
                {
                    let p_u = p_out.u.as_slice().to_vec();
                    let p_e = p_out.energy;
                    functions.push(make_pol(
                        l_outer,
                        l_outer + 1,
                        &p_u,
                        p_e,
                        count_occ(l_outer + 1, &functions),
                    )?);
                }
            }
        } else {
            // Place each polarization shell at the mean radius and confinement wall of its own
            // parent shell (`l_max` for `l_max+1`/`l_max+2`, e.g. 3d->4f or 4f->5g; `l_outer` for
            // `l_outer+1`, e.g. 4s->4p) so 4f/5g shells do not inherit the diffuse 4s/6s wall.
            let r_lmax = valence.get(&l_max).map_or(outer_radius, |s| s.1);
            let r_outer = valence.get(&l_outer).map_or(outer_radius, |s| s.1);
            extras.push((l_max + 2, l_max + 1, r_lmax, l_max));
            if l_outer < l_max && outer_polarization {
                extras.push((l_outer + 2, l_outer + 1, r_outer, l_outer));
            }
            if n_polarization >= 2 {
                extras.push((l_max + 3, l_max + 2, r_lmax, l_max));
            }
        }
    }
    if active_recipe.is_none() && n_zeta >= 2 {
        if zeta_mode == "split_valence" {
            // Split-valence extra zetas with strictly compact support radii `r_m < r_c`:
            // each extra zeta vanishes smoothly at its matching radius, increasing sparsity.
            let val_channels: Vec<(usize, Vec<f64>, f64, f64)> = valence
                .keys()
                .filter_map(|&l| {
                    functions
                        .iter()
                        .rev()
                        .find(|f| f.minimal && f.valence && f.l == l)
                        .map(|f| {
                            let rc = f.wall.map_or(end, |w| w.0);
                            (l, f.u.as_slice().to_vec(), f.energy, rc)
                        })
                })
                .collect();
            for (l, u_val, eps_val, rc) in val_channels {
                let keep = r.partition_point(|&rv| rv < rc);
                if keep < 8 {
                    continue;
                }
                let r_sub = &r[..keep];
                let first_rad: Vec<f64> = (0..keep).map(|i| u_val[i] / r_sub[i]).collect();
                let split = super::radial::zeta_values(
                    ctx,
                    r_sub,
                    &first_rad,
                    l,
                    n_zeta as usize,
                    split_norm,
                    None,
                )?;
                for z_buf in split.into_iter().skip(1) {
                    let zs = z_buf.as_slice();
                    let last_nz = zs.iter().rposition(|v| v.abs() > 1e-12).unwrap_or(0);
                    if last_nz < 4 {
                        continue;
                    }
                    let r_m = r_sub[(last_nz + 1).min(keep - 1)];
                    let mut full = ctx.allocate::<f64>(points)?;
                    for i in 0..=last_nz {
                        full.as_mut_slice()[i] = zs[i] * r_sub[i];
                    }
                    let norm = trap(full.as_slice().iter().map(|v| v * v), points, h).sqrt();
                    if norm > 1e-6 {
                        for v in full.as_mut_slice() {
                            *v /= norm;
                        }
                        functions.push(Function {
                            l,
                            u: full,
                            energy: eps_val,
                            minimal: false,
                            valence: false,
                            wall: Some((r_m, 0.25 * r_m)),
                        });
                    }
                }
            }
        } else {
            for (&l, &(n, radius)) in &valence {
                extras.push((n + 1, l, 2. * radius, l));
            }
            if n_zeta >= 3 {
                for (&l, &(n, radius)) in &valence {
                    extras.push((n, l, 0.6 * radius, l));
                }
            }
            if n_zeta >= 4 {
                for (&l, &(n, radius)) in &valence {
                    extras.push((n, l, 1.4 * radius, l));
                }
            }
        }
    }
    for (n, l, radius, parent_l) in extras {
        let charge = (3. * (n * n) as f64 - (l * (l + 1)) as f64) / (2. * radius);
        let (f_onset, f_width, f_wall) = match channel_walls.get(&parent_l) {
            Some(&(rc, wc)) => (rc - wc, wc, Some((rc, wc))),
            None if energy_shift_ev.is_some() => (onset, width, Some((end, width))),
            None => (onset, width, None),
        };
        let mut f = hydrogenic(ctx, r, (n, l, charge), (f_onset, f_width, scale), tail)?;
        f.wall = match (f_wall, f.wall) {
            (Some((rc, wc)), Some((eff_end, eff_w))) if eff_end < rc => {
                Some((eff_end, eff_w.min(wc)))
            }
            (other, _) => other,
        };
        functions.push(f);
    }
    // Diffuse shells for anions: nodeless hydrogenic s, p and `l_max` functions at growing
    // multiples of the outermost valence radius, each in a wall of its own that starts at five
    // times its radius (as far out as the radial grid allows) so that the tail is not cut.
    // At most two shells: the energy of F-, Cl- and H- is converged with the second (below 1 mHa
    // from the first to the second), and a third only describes free-electron states of an anion
    // the local and gradient approximations leave unbound, whose SCF does not converge.
    for k in 1..=diffuse {
        let radius = outer_radius * 3. * 1.8f64.powi(k as i32 - 1);
        let wall_onset = (5. * radius).min(r_max - width - 0.5).max(onset);
        let mut ls = vec![0, 1];
        if l_max > 1 {
            ls.push(l_max);
        }
        for l in ls {
            let n = l + 1;
            let charge = (3. * (n * n) as f64 - (l * (l + 1)) as f64) / (2. * radius);
            let mut f = hydrogenic(ctx, r, (n, l, charge), (wall_onset, width, scale), tail)?;
            f.wall = Some((wall_onset + width, width));
            functions.push(f);
        }
    }
    if let Some(extra) = spec.get("extra").filter(|v| !v.is_null()) {
        for item in extra
            .as_array()
            .ok_or_else(|| invalid("NAO extra must be triples"))?
        {
            let values = item
                .as_array()
                .filter(|v| v.len() == 3)
                .ok_or_else(|| invalid("NAO extra must be triples"))?;
            let n = values[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid("invalid extra principal number"))?;
            let l = values[1]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid("invalid extra angular number"))?;
            let charge = values[2]
                .as_f64()
                .ok_or_else(|| invalid("invalid extra charge"))?;
            let mut f = hydrogenic(ctx, r, (n, l, charge), (onset, width, scale), tail)?;
            if energy_shift_ev.is_none() {
                f.wall = None;
            }
            functions.push(f);
        }
    }
    // The confined solution reaches the wall as a power of the distance to it, so its tabulated
    // tail would end with a kink (a jump in the slope): it is multiplied by
    // a quintic smooth step before the functions are orthonormalized, so that every
    // matrix element is a smooth function of the atoms' positions as a grid point crosses the wall.
    let window_start = end - 0.5 * width.min(end);
    for f in functions.iter_mut() {
        let (f_end, f_width) = f.wall.unwrap_or((end, width));
        let f_start = f_end - 0.5 * f_width.min(f_end);
        for (u, r) in f.u.as_mut_slice().iter_mut().zip(r) {
            *u *= fade(*r, f_start, f_end);
        }
    }
    functions.sort_by_key(|f| {
        let f_end = f.wall.map_or(end, |w| w.0);
        // For split-valence zetas, order by ascending cutoff radius FIRST so compact extra zetas
        // (`r_m < r_c`) are orthonormalized before the wider `zeta_1`, keeping both exact on-site
        // orthonormality and compact support radii `r_m` without tail inflation.
        let primary = if zeta_mode == "split_valence" {
            (0u8, f_end.to_bits(), !f.minimal)
        } else {
            (u8::from(!f.minimal), f_end.to_bits(), !f.minimal)
        };
        (
            primary,
            if f.minimal {
                0
            } else {
                f.u.as_slice()
                    .iter()
                    .rposition(|v| v.abs() > 1e-6)
                    .map_or(0, |i| i + 1)
            },
        )
    });
    let mut accepted: Vec<Function> = vec![];
    for mut f in functions {
        let mut dropped = false;
        for pass in 0..3 {
            for g in accepted.iter().filter(|g| g.l == f.l) {
                let overlap = trap(
                    g.u.as_slice()
                        .iter()
                        .zip(f.u.as_slice())
                        .map(|(a, b)| a * b),
                    points,
                    h,
                );
                if overlap.abs() > 1e-14 {
                    // Never clip a tail injected by Gram-Schmidt orthogonalization against a
                    // wider function of the same angular momentum channel.
                    let g_end = g.wall.map_or(end, |w| w.0);
                    let f_end = f.wall.map_or(end, |w| w.0);
                    if g_end > f_end {
                        let g_w = g.wall.map_or(width, |w| w.1);
                        f.wall = Some((g_end, g_w));
                    }
                }
                for (u, g) in f.u.as_mut_slice().iter_mut().zip(g.u.as_slice()) {
                    *u -= overlap * g;
                }
            }
            let norm2 = trap(f.u.as_slice().iter().map(|v| v * v), points, h);
            if pass == 0 && norm2 < tolerance {
                if f.minimal {
                    return Err(invalid("minimal NAO function is linearly dependent"));
                }
                dropped = true;
                break;
            }
            if !norm2.is_finite() || norm2 <= 0. {
                return Err(invalid("invalid NAO residual norm"));
            }
            for value in f.u.as_mut_slice() {
                *value /= norm2.sqrt();
            }
        }
        if !dropped {
            if let Some((pivot, _)) =
                f.u.as_slice()
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            {
                if f.u.as_slice()[pivot] < 0. {
                    for value in f.u.as_mut_slice() {
                        *value = -*value;
                    }
                }
            }
            accepted.push(f);
        }
    }
    let keep = r.partition_point(|&r| r < end);
    if keep < 2 {
        return Err(invalid("NAO wall has too few grid points"));
    }
    let mut tables = vec![];
    for f in accepted {
        let f_end = f.wall.map_or(end, |w| w.0);
        let keep = r.partition_point(|&r| r < f_end);
        let mut values = ctx.allocate::<f64>(keep + 2)?;
        for (i, r) in r.iter().enumerate().take(keep) {
            values.as_mut_slice()[i + 1] = f.u.as_slice()[i] / r;
        }
        if f.l == 0 {
            // The value at the nucleus: the cubic through the first four nodes. A core `s`
            // function is `exp(-Z r)`-shaped, so the straight line through two nodes is off by
            // `(Z h)^2 / 2` there and the spline of the whole function inherits it.
            let v = values.as_slice();
            let at_nucleus = 4. * v[1] - 6. * v[2] + 4. * v[3] - v[4];
            values.as_mut_slice()[0] = at_nucleus;
        }
        let table = Table::with_radius(ctx, h, values, f.energy, f.l, f_end)?;
        let table = if f.valence {
            table.into_valence()
        } else {
            table
        };
        tables.push((f.l, Arc::new(table)));
    }
    let sap_values: Vec<f64> = (0..keep)
        .map(|i| {
            let radius = (i + 1) as f64 * h;
            radius * effective_vec[i] * fade(radius, window_start, end)
        })
        .collect();
    let sap = AtomPotential::new(h, z as f64, &sap_values, end);
    // Keep the atomic ZORA potential localized inside a smooth muffin-tin sphere around its own
    // nucleus so neighboring atoms' free-atom tails cannot shift `V(R_A)` on heavy core orbitals
    // (where unscaled ZORA `T_core / (2 c^2) * Delta V` causes large spurious gauge attraction
    // upon bond/lattice compression). Inside `0.6 * zora_end` (covering the entire relativistic
    // region where `|V| / 2c^2` is non-negligible), `V_zora` is identical to the free-atom
    // potential; outside `zora_end`, `k(V) = 1` smoothly with exact C^2 derivatives.
    let zora = (relativity != Treatment::None).then(|| {
        let zora_end = end.min((0.85 * bragg_slater_bohr(z)).clamp(1.2, 2.2));
        let zora_start = 0.6 * zora_end;
        let zora_keep = r.partition_point(|&rv| rv < zora_end).max(2);
        let zora_values: Vec<f64> = (0..zora_keep)
            .map(|i| {
                let radius = (i + 1) as f64 * h;
                radius * effective_vec[i] * fade(radius, zora_start, zora_end)
            })
            .collect();
        AtomPotential::new(h, z as f64, &zora_values, zora_end)
    });
    Ok((tables, zora, sap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reference_functional_follows_the_functional_of_the_calculation() {
        let spec = json!({"name": "NAO", "relativity": "none"});
        let of =
            |s: &Value, xc: &str| with_reference_functional(s, xc)["reference_functional"].clone();
        assert_eq!(of(&spec, "PBE"), "pbe");
        assert_eq!(of(&spec, "lda"), "lda");
        assert_eq!(
            of(&json!({"name": "NAO", "relativity": "scalar"}), "pbe"),
            "pbe"
        );
        let set = json!({"name": "NAO", "reference_functional": "lda"});
        assert_eq!(of(&set, "pbe"), "lda");
        let each = json!({"name": "per_element", "elements": {"H": spec}});
        assert_eq!(
            with_reference_functional(&each, "pbe")["elements"]["H"]["reference_functional"],
            "pbe"
        );
        let other = json!({"name": "gaussian"});
        assert_eq!(with_reference_functional(&other, "pbe"), other);
    }

    #[test]
    fn energy_shift_confines_each_shell_monotonically_and_matches_target_shift() {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let make = |shift_ev: f64, rel: &str| {
            json!({
                "name": "NAO",
                "n_zeta": 2,
                "n_polarization": 1,
                "diffuse": 0,
                "onset": 5.669_178_25,
                "width": 1.889_726_08,
                "wall_radius": 7.558_904_33,
                "scale": 1.0,
                "linear_dependence_tol": 1e-4,
                "tail_norm": 1e-4,
                "points": 2000,
                "r_max": 25.0,
                "relativity": rel,
                "reference_functional": "pbe",
                "energy_shift": shift_ev,
            })
        };
        let (t_tight, _, _) = build_species(&ctx, 8, &make(0.20, "none")).unwrap();
        let (t_mid, _, _) = build_species(&ctx, 8, &make(0.05, "none")).unwrap();
        let (t_loose, _, _) = build_species(&ctx, 8, &make(0.01, "none")).unwrap();
        let r_max_of =
            |ts: &[(usize, Arc<Table>)]| ts.iter().map(|(_, t)| t.radius()).fold(0.0_f64, f64::max);
        assert!(r_max_of(&t_loose) > r_max_of(&t_mid));
        assert!(r_max_of(&t_mid) > r_max_of(&t_tight));
        // Core 1s shell is strictly tighter than valence 2s/2p shells.
        let r_min_mid = t_mid
            .iter()
            .map(|(_, t)| t.radius())
            .fold(f64::INFINITY, f64::min);
        assert!(r_min_mid < 0.75 * r_max_of(&t_mid));
        // Split-valence + perturbative polarization with energy_shift preserves strictly compact
        // split radii `r_m < r_c(zeta_1)` even after on-site Gram-Schmidt orthonormalization.
        let mut sv_spec = make(0.02, "none");
        sv_spec["zeta_mode"] = json!("split_valence");
        sv_spec["polarization_mode"] = json!("perturbative");
        let (t_sv, _, _) = build_species(&ctx, 8, &sv_spec).unwrap();
        let p_radii: Vec<f64> = t_sv
            .iter()
            .filter(|(l, _)| *l == 1)
            .map(|(_, t)| t.radius())
            .collect();
        assert_eq!(p_radii.len(), 2);
        assert!(p_radii[0] < 0.75 * p_radii[1]);
        // Scalar-relativistic transition metal (Fe, Z=26) builds cleanly with compact 3d & diffuse 4s.
        let (t_fe, zora, _) = build_species(&ctx, 26, &make(0.05, "scalar")).unwrap();
        assert!(zora.is_some());
        assert!(t_fe
            .iter()
            .all(|(_, t)| t.radius().is_finite() && t.radius() > 0.0));
        // 4f polarization on Fe inherits the compact 3d parent cutoff wall (and tightens further
        // via its radial tail cutoff) rather than the diffuse 4s wall.
        let r_4s = t_fe
            .iter()
            .filter(|(l, _)| *l == 0)
            .map(|(_, t)| t.radius())
            .fold(0.0_f64, f64::max);
        let r_3d = t_fe
            .iter()
            .filter(|(l, _)| *l == 2)
            .map(|(_, t)| t.radius())
            .fold(0.0_f64, f64::max);
        let r_4f = t_fe
            .iter()
            .filter(|(l, _)| *l == 3)
            .map(|(_, t)| t.radius())
            .fold(0.0_f64, f64::max);
        assert!(r_4f > 0.0 && r_4f <= r_3d + 1e-6 && r_4f < 0.65 * r_4s);
        // Core-projected perturbative polarization succeeds cleanly on transition metals and
        // lanthanides where the target p channel has deep occupied core states.
        let mut fe_pert = make(0.05, "scalar");
        fe_pert["polarization_mode"] = json!("perturbative");
        let (t_fe_pert, _, _) = build_species(&ctx, 26, &fe_pert).unwrap();
        assert_eq!(t_fe_pert.iter().filter(|(l, _)| *l == 1).count(), 3);
        assert_eq!(t_fe_pert.iter().filter(|(l, _)| *l == 3).count(), 1);
        let mut ce_pert = make(0.05, "auto");
        ce_pert["polarization_mode"] = json!("perturbative");
        let (t_ce_pert, ce_zora, _) = build_species(&ctx, 58, &ce_pert).unwrap();
        assert!(ce_zora.is_some());
        assert_eq!(t_ce_pert.iter().filter(|(l, _)| *l == 4).count(), 1);
        // `relativity = "auto"` enables scalar ZORA at Z >= 37 (Rb) and stays off for Z <= 36 (Kr).
        let (_, kr_zora, _) = build_species(&ctx, 36, &make(0.05, "auto")).unwrap();
        let (_, rb_zora, _) = build_species(&ctx, 37, &make(0.05, "auto")).unwrap();
        assert!(kr_zora.is_none());
        assert!(rb_zora.is_some());
    }

    #[test]
    fn wedge_is_a_kohn_sham_nao_switch() {
        let spec = json!({"name": "NAO"});
        assert!(wedge_requested("dft", &spec, None, true));
        assert!(!wedge_requested("dft", &spec, None, false));
        assert!(wedge_requested("dft", &spec, Some(true), false));
        assert!(!wedge_requested("rhf", &spec, None, true));
        assert!(!wedge_requested(
            "dft",
            &json!({"name": "gaussian"}),
            None,
            true
        ));
        let out = molecular_spec(&spec, Some("{}"), true);
        assert_eq!(out["oriented_grid"], true);
        assert_eq!(out["hubbard"], "{}");
    }
}
