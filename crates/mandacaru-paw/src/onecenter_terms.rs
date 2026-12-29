//! The one-body pieces of the one-center terms, per channel: the reference atom's
//! frozen short-range semilocal exchange (screened hybrids) and the frozen
//! exchange-correlation, core exchange and reference density matrix that turn a
//! dataset's Kohn-Sham one-center terms into Hartree-Fock ones.
//!
//! The exchange-correlation potentials here are the variational radial scheme of
//! `models::spherical` (the scheme the reference atom is solved with and the datasets
//! are unscreened with).
use super::{
    checks::interpolate_linear,
    invalid,
    onecenter::{Basis, Channel},
    onecenter_radial::{gradient_first_edge, radial_coulomb, three_j_squared, trapezoid},
};
use mandacaru_math::{raised_tolerance, Context, Real, Result};
use mandacaru_models::{
    spherical,
    xc::{exchange_hole_batch, hybrid_batch_as, point_batch_as, Scalar},
    Semilocal,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// A channel with the electrons of the reference atom in each partial wave and
/// the radius beyond which its smooth waves are the all-electron ones.
#[derive(Clone, Copy)]
pub struct Occupied<'a, R: Real = f64> {
    pub channel: Channel<'a, R>,
    pub occupations: &'a [R],
    pub projector_radius: f64,
}

/// `V^{-1}` of the Vanderbilt matrix of angular momentum `l` of `record` formed in the scalar `R`:
/// the matrix is rounded once from the file and inverted in `R`, so a float32 calculation takes
/// its projector-basis transform from a float32 inverse (the O coupling is limited by it: the
/// condition number of its `s` matrix is 692). The map from a raw projector basis to the dual one
/// (`X_raw = V^T X_dual V`); `None` for an `l` without a channel (it has no projector either).
pub fn vanderbilt_inverse_in<R: Real>(
    record: &crate::record::PawDataset,
    l: usize,
) -> Result<Option<DMatrix<R>>> {
    let Some(channel) = record.channels.get(&(l as u32)) else {
        return Ok(None);
    };
    let refs = (channel.vanderbilt.data().len() as f64).sqrt().round() as usize;
    let values: Vec<R> = channel
        .vanderbilt
        .data()
        .iter()
        .map(|&v| R::constant(v))
        .collect();
    DMatrix::from_row_slice(refs, refs, &values)
        .try_inverse()
        .map(Some)
        .ok_or_else(|| invalid("a Vanderbilt matrix of the dataset is singular"))
}

/// One block per channel, in the projector basis (the same block for every `m`).
pub struct Block<R: Real = f64> {
    pub l: usize,
    pub matrix: DMatrix<R>,
}

fn sorted<'a, R: Real>(channels: &[Occupied<'a, R>], grid: usize) -> Result<Vec<Occupied<'a, R>>> {
    let mut out = channels.to_vec();
    out.sort_by_key(|c| c.channel.l);
    for c in &out {
        c.channel.check(grid)?;
    }
    Ok(out)
}

fn symmetrize<R: Real>(m: &DMatrix<R>) -> DMatrix<R> {
    (m + m.transpose()) * R::constant(0.5)
}

/// `searchsorted(r, radius) + 1`, capped at the grid: the nodes of a sphere.
pub(crate) fn nodes_inside(r: &[f64], radius: f64) -> usize {
    (r.partition_point(|x| *x < radius) + 1).min(r.len())
}

/// The radial semilocal exchange functional a sphere's frozen term is built from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SphereExchange {
    /// The hole model's short-range exchange at screening `omega`: the part exact exchange takes.
    ShortRange(f64),
    /// `hole(0) - PBE_x`: what a screened hybrid's grid puts in place of PBE's exchange,
    /// taken at weight one (the grid carries it on the smooth density only).
    Replacement,
}

/// A float64 table value or constant rounded once into the scalar `R` (a function of its own: the
/// scalars that also carry the functionals' `Scalar` have two `constant`s).
pub(crate) fn lit<R: Real>(value: f64) -> R {
    <R as Real>::constant(value)
}

/// The functional's energy per volume and its two potential pieces for one unpolarized
/// radial density `(energy, d/dn, 2 d/dsigma . n')`, node by node, in the scalar `R` of the
/// density.
fn exchange_curves<R: Real + Scalar>(
    ctx: &Context,
    density: &[R],
    slope: &[R],
    exchange: SphereExchange,
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    let grid = density.len();
    // Only the nodes above the floor are evaluated: the rows are independent and the others are
    // zero. The floor is `HOLE_FLOOR` and never below `16` roundings of `R`: a float32 tail node
    // at `1e-12` has a squared slope that underflows (`1e-45`) and the functional's derivative
    // with respect to it is not finite, while the energy density there (`n^(4/3)`, `1e-16`) is
    // far below the rounding of the sphere's integral.
    let floor = raised_tolerance::<R>(HOLE_FLOOR, 16);
    let kept: Vec<usize> = (0..grid).filter(|&i| density[i] > floor).collect();
    // The squared slope enters the functional through products with itself and powers of the
    // density: a float32 value below `1e-19` (a node of a flat tail, `1e-30`) underflows there and
    // the derivative with respect to it is not finite. It is raised to `1e-19`, a reduced gradient
    // below `1e-3` at the lowest kept density; `float64` takes the squared slope as it is.
    let sigma = |s: R| {
        let s2 = s * s;
        if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
            s2
        } else {
            nalgebra::RealField::max(s2, lit::<R>(1e-19))
        }
    };
    let mut curves = (
        vec![R::ZERO; grid],
        vec![R::ZERO; grid],
        vec![R::ZERO; grid],
    );
    match exchange {
        SphereExchange::ShortRange(omega) => {
            let values = kept
                .iter()
                .flat_map(|&i| [density[i], sigma(slope[i])])
                .collect::<Vec<_>>();
            let hole = exchange_hole_batch(ctx, &values, omega)?;
            let hole = hole.as_slice();
            for (row, &i) in kept.iter().enumerate() {
                curves.0[i] = hole[3 * row];
                curves.1[i] = hole[3 * row + 1];
                curves.2[i] = lit::<R>(2.) * hole[3 * row + 2] * slope[i];
            }
        }
        SphereExchange::Replacement => {
            // The hybrid's point function with no exact exchange is PBE with its exchange replaced
            // by the hole model: less PBE's own, what remains is `hole(0) - PBE_x` (the
            // correlation cancels). The grid applies it above its density floor only.
            let mut values = Vec::with_capacity(7 * kept.len());
            for &i in &kept {
                let (n, s) = (density[i], slope[i]);
                let (half, quarter) = (
                    lit::<R>(0.5) * nalgebra::RealField::max(n, R::ZERO),
                    if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
                        lit::<R>(0.25) * s * s
                    } else {
                        lit::<R>(0.25) * sigma(s)
                    },
                );
                values.extend_from_slice(&[
                    half,
                    half,
                    quarter,
                    quarter,
                    quarter,
                    R::ZERO,
                    R::ZERO,
                ]);
            }
            let hybrid = hybrid_batch_as(ctx, &values, 0., 0.)?;
            let pbe = point_batch_as(ctx, Semilocal::Pbe, &values, false)?;
            let (hybrid, pbe) = (hybrid.as_slice(), pbe.as_slice());
            for (row, &i) in kept.iter().enumerate() {
                let d = |k: usize| hybrid[8 * row + k] - pbe[8 * row + k];
                curves.0[i] = d(0);
                curves.1[i] = lit::<R>(0.5) * (d(1) + d(2));
                curves.2[i] = lit::<R>(2. * 0.25) * (d(3) + d(4) + d(5)) * slope[i];
            }
        }
    }
    Ok(curves)
}

/// The density below which the hole model is zero (`exchange_hole_batch`).
const HOLE_FLOOR: f64 = 1e-12;

/// Radial semilocal exchange energy, integrated over the first `upto` nodes, and potentials
/// `(energy, local, gradient)` on all of them.
fn radial_exchange<R: Real + Scalar>(
    ctx: &Context,
    r: &[f64],
    shell: &[R],
    density: &[R],
    exchange: SphereExchange,
    upto: usize,
) -> Result<(R, Vec<R>, Vec<R>)> {
    let slope = gradient_first_edge(r, density)?;
    let (energy, local, gradient) = exchange_curves(ctx, density, &slope, exchange)?;
    let integrand = (0..upto).map(|i| energy[i] * shell[i]).collect::<Vec<_>>();
    Ok((trapezoid(&r[..upto], &integrand), local, gradient))
}

/// `(X0 - V.D0, {l: V_l})`: the reference atom's one-center short-range semilocal
/// exchange, linearized, in the hole model with screening `omega`
/// (unpolarized densities). `X0 = (E[n1 + n_c] - E[n_c]) - E[n1~ + n~_c]`, `V_ij` the matrix
/// elements of the exchange potentials of the all-electron density (valence plus frozen core when
/// present) and of the smooth valence density plus `smooth_core`.
///
/// The grid evaluates the short-range functional on the smooth valence density plus the smooth
/// core of the nonlinear core correction, while core-valence exact exchange is added in
/// [`super::screened_atom::screened`]. Subtracting the constant `E[n_c]` keeps the frozen core's
/// self-exchange out of the total energy, matching the Kohn-Sham one-center convention.
pub fn frozen_exchange_terms(
    ctx: &Context,
    r: &[f64],
    core_density: Option<&[f64]>,
    smooth_core: &[f64],
    channels: &[Occupied<'_>],
    omega: f64,
    basis: Basis,
) -> Result<(f64, Vec<Block>)> {
    frozen_terms(
        ctx,
        r,
        core_density,
        smooth_core,
        channels,
        SphereExchange::ShortRange(omega),
        basis,
    )
}

/// [`frozen_exchange_terms`] for any [`SphereExchange`] functional: `(X0 - V.D0, {l: V_l})` with
/// `X0 = (E[n1 + n_c] - E[n_c]) - E[n1~ + n~_c]`.
pub fn frozen_terms(
    ctx: &Context,
    r: &[f64],
    core_density: Option<&[f64]>,
    smooth_core: &[f64],
    channels: &[Occupied<'_>],
    exchange: SphereExchange,
    basis: Basis,
) -> Result<(f64, Vec<Block>)> {
    frozen_terms_in(ctx, r, core_density, smooth_core, channels, exchange, basis)
}

/// [`frozen_terms`] in the scalar `R` of the partial waves and occupations: the radial grid and
/// the core densities are the dataset's float64 tables (the grid is geometry, the densities enter
/// `R` rounded once); the densities, the functional, its potentials, the quadratures and the
/// matrix elements are `R`'s (at `f64` the same operations).
pub fn frozen_terms_in<R: Real + Scalar>(
    ctx: &Context,
    r: &[f64],
    core_density: Option<&[f64]>,
    smooth_core: &[f64],
    channels: &[Occupied<'_, R>],
    exchange: SphereExchange,
    basis: Basis,
) -> Result<(R, Vec<Block<R>>)> {
    let grid = r.len();
    if smooth_core.len() != grid || core_density.is_some_and(|c| c.len() != grid) {
        return Err(invalid("the core density does not match the radial grid"));
    }
    let channels = sorted(channels, grid)?;
    let shell = r
        .iter()
        .map(|r| lit::<R>(4. * PI * r * r))
        .collect::<Vec<_>>();
    let mut energy = [R::ZERO; 2];
    let mut potentials = Vec::new();
    let inside = nodes_inside(
        r,
        channels
            .iter()
            .map(|c| c.projector_radius)
            .fold(f64::NEG_INFINITY, f64::max),
    );
    let mut densities = Vec::new();
    for side in 0..2 {
        let mut n = vec![R::ZERO; grid];
        for c in &channels {
            for (i, occupation) in c.occupations.iter().enumerate().take(c.channel.waves) {
                let wave = if side == 0 {
                    c.channel.ae_wave(i, grid)
                } else {
                    c.channel.ps_wave(i, grid)
                };
                for (n, w) in n.iter_mut().zip(wave) {
                    *n += *occupation * *w * *w / lit::<R>(4. * PI);
                }
            }
        }
        let added = if side == 0 {
            core_density
        } else {
            Some(smooth_core)
        };
        if let Some(core) = added {
            for (n, core) in n.iter_mut().zip(core) {
                *n += lit::<R>(*core);
            }
        }
        let (side_energy, local, gradient) = radial_exchange(ctx, r, &shell, &n, exchange, grid)?;
        energy[side] = side_energy;
        potentials.push((local, gradient));
        densities.push(n);
    }
    // Past the sphere the two sides carry the same density and their energies cancel. A reference
    // wave that diverges in the tail (Cu, the raw projector basis, an occupation at the rounding
    // of zero) makes each side's replacement integral 6e14 Ha there, and their difference is
    // lost: float32 gets 0 and float64 -0.016 where the sphere holds -0.024 Ha. When float32
    // cannot resolve the sides to `RESOLUTION` Ha it stops both at the sphere, as the matrix
    // elements below do; otherwise, and always at float64, the whole grid stands.
    const RESOLUTION: f64 = 1e-4;
    if exchange == SphereExchange::Replacement
        && R::PRECISION != mandacaru_math::storage::Precision::Float64
        && energy
            .iter()
            .any(|e| e.mag() * R::EPS > lit::<R>(RESOLUTION))
    {
        for (side, density) in densities.iter().enumerate() {
            energy[side] = radial_exchange(ctx, r, &shell, density, exchange, inside)?.0;
        }
    }
    let core_energy = match core_density {
        Some(core) => {
            let core: Vec<R> = core.iter().map(|v| lit::<R>(*v)).collect();
            radial_exchange(ctx, r, &shell, &core, exchange, grid)?.0
        }
        None => R::ZERO,
    };
    let mut blocks = Vec::new();
    let mut linear = R::ZERO;
    for c in &channels {
        let size = c.channel.waves;
        let mut v = DMatrix::<R>::zeros(size, size);
        for (side, sign) in [(0, R::ONE), (1, -R::ONE)] {
            let (local, gradient) = &potentials[side];
            for i in 0..size {
                for j in 0..size {
                    let (wi, wj) = if side == 0 {
                        (c.channel.ae_wave(i, grid), c.channel.ae_wave(j, grid))
                    } else {
                        (c.channel.ps_wave(i, grid), c.channel.ps_wave(j, grid))
                    };
                    let product = (0..grid).map(|p| wi[p] * wj[p]).collect::<Vec<_>>();
                    let slope = gradient_first_edge(r, &product)?;
                    let integrand = (0..inside)
                        .map(|p| {
                            (local[p] * product[p] + gradient[p] * slope[p])
                                * lit::<R>(r[p])
                                * lit::<R>(r[p])
                        })
                        .collect::<Vec<_>>();
                    v[(i, j)] += sign * trapezoid(&r[..inside], &integrand);
                }
            }
        }
        let v = symmetrize(&v);
        linear += c
            .occupations
            .iter()
            .enumerate()
            .take(size)
            .map(|(i, o)| *o * v[(i, i)])
            .fold(-R::ZERO, |sum, term| sum + term);
        let matrix = match c.channel.transform(basis)? {
            None => v,
            Some(t) => &t * v * t.transpose(),
        };
        blocks.push(Block {
            l: c.channel.l,
            matrix,
        });
    }
    Ok(((energy[0] - core_energy) - energy[1] - linear, blocks))
}

/// A frozen-core subshell: its angular momentum, electrons and radial function `R(r)`.
#[derive(Clone)]
pub struct CoreOrbital {
    pub l: usize,
    pub occupation: f64,
    pub radial: Vec<f64>,
}

/// The core orbitals' radial functions `u/r` on `r` (`u` on `atom_grid`, interpolated
/// unless that grid is `r` or `None`), and the electrons by which their density differs from `stored`.
pub fn core_orbital_tables(
    r: &[f64],
    atom_grid: Option<&[f64]>,
    subshells: &[(usize, f64, Vec<f64>)],
    stored: &[f64],
) -> Result<(Vec<Vec<f64>>, f64)> {
    let mut density = vec![0.; r.len()];
    let mut out = Vec::new();
    for (l, occupation, u) in subshells {
        let u = match atom_grid {
            // The atom's own grid is the dataset's when `np.allclose` says so.
            Some(grid)
                if grid.len() == r.len()
                    && grid
                        .iter()
                        .zip(r)
                        .all(|(a, b)| (a - b).abs() <= 1e-8 + 1e-5 * b.abs()) =>
            {
                u.clone()
            }
            Some(grid) => interpolate_linear(r, grid, u)?,
            None => u.clone(),
        };
        if u.len() != r.len() || stored.len() != r.len() {
            return Err(invalid("core orbital arrays do not match the radial grid"));
        }
        let mut radial = r
            .iter()
            .zip(&u)
            .map(|(r, u)| if *r > 0. { u / r } else { 0. })
            .collect::<Vec<_>>();
        if r[0] <= 0. && r.len() > 1 {
            radial[0] = if *l == 0 { radial[1] } else { 0. };
        }
        for (d, x) in density.iter_mut().zip(&radial) {
            *d += occupation * x * x / (4. * PI);
        }
        out.push(radial);
    }
    let error = if out.is_empty() {
        0.
    } else {
        let integrand = (0..r.len())
            .map(|i| (density[i] - stored[i]).abs() * 4. * PI * r[i] * r[i])
            .collect::<Vec<_>>();
        trapezoid(r, &integrand)
    };
    Ok((out, error))
}

/// Grid points that hold every core orbital to `tail` of its norm.
pub fn core_extent(r: &[f64], orbitals: &[CoreOrbital], tail: f64) -> usize {
    if orbitals.is_empty() {
        return 0;
    }
    let mut last = 0;
    for orbital in orbitals {
        let weight = (0..r.len())
            .map(|i| orbital.radial[i] * orbital.radial[i] * r[i] * r[i])
            .collect::<Vec<_>>();
        let mut cumulative = vec![0.; r.len()];
        for i in 1..r.len() {
            cumulative[i] =
                cumulative[i - 1] + 0.5 * (r[i] - r[i - 1]) * (weight[i - 1] + weight[i]);
        }
        let total = cumulative[r.len() - 1];
        let reached = cumulative
            .iter()
            .position(|c| *c >= (1. - tail) * total)
            .unwrap_or(r.len() - 1);
        last = last.max(reached);
    }
    r.len().min(last + 2)
}

/// `(l, V, K, D0)` of one channel.
pub type ChannelTerms = (usize, DMatrix<f64>, DMatrix<f64>, DMatrix<f64>);

/// What the reference atom's one-center terms are built from.
pub struct ReferenceAtom<'a> {
    pub r: &'a [f64],
    pub channels: Vec<Occupied<'a>>,
    pub core_density: &'a [f64],
    pub valence_density: &'a [f64],
    /// The smooth core of the nonlinear core correction (zeros without one).
    pub smooth_core: &'a [f64],
    pub functional: &'a str,
    pub relativistic: bool,
    pub core: &'a [CoreOrbital],
}

/// Per channel `(V, K, D0)`: the dataset's one-center exchange-correlation linearized
/// at the reference atom, the frozen core's exchange (one spin) and the reference
/// atom's projected density matrix per `m`, in the projector `basis`.
pub fn exact_one_center_terms(
    ctx: &Context,
    atom: &ReferenceAtom<'_>,
    basis: Basis,
) -> Result<Vec<ChannelTerms>> {
    let r = atom.r;
    let grid = r.len();
    let channels = sorted(&atom.channels, grid)?;
    if atom.core_density.len() != grid
        || atom.valence_density.len() != grid
        || atom.smooth_core.len() != grid
        || atom.core.iter().any(|c| c.radial.len() != grid)
    {
        return Err(invalid("density arrays do not match the radial grid"));
    }
    let mut all_electron = atom.core_density.to_vec();
    for c in &channels {
        for (i, occupation) in c.occupations.iter().enumerate().take(c.channel.waves) {
            for (n, w) in all_electron.iter_mut().zip(c.channel.ae_wave(i, grid)) {
                *n += occupation * w * w / (4. * PI);
            }
        }
    }
    let smooth = (0..grid)
        .map(|i| atom.valence_density[i] + atom.smooth_core[i])
        .collect::<Vec<_>>();
    // A density is not negative: round-off in a tail is clamped, as the atom solver does.
    let physical = |density: &[f64]| density.iter().map(|d| d.max(0.)).collect::<Vec<_>>();
    let potential = |density: &[f64]| -> Result<Vec<f64>> {
        Ok(spherical::exchange_correlation(
            ctx,
            r,
            &physical(density),
            atom.functional,
            atom.relativistic,
        )?
        .potential
        .as_slice()
        .to_vec())
    };
    let v_ae = potential(&all_electron)?;
    let v_ps = potential(&smooth)?;
    let extent = core_extent(r, atom.core, 1e-14);
    let sphere = channels
        .iter()
        .map(|c| c.projector_radius)
        .fold(f64::NEG_INFINITY, f64::max);
    // The difference is the sphere's: outside it the smooth waves are the all-electron
    // ones, and a scattering reference below zero grows there.
    let inside = nodes_inside(r, sphere);
    let mut out = Vec::new();
    for c in &channels {
        let (size, l) = (c.channel.waves, c.channel.l);
        let mut v = DMatrix::<f64>::zeros(size, size);
        let mut k = DMatrix::<f64>::zeros(size, size);
        for i in 0..size {
            for j in 0..size {
                let (ae_i, ae_j) = (c.channel.ae_wave(i, grid), c.channel.ae_wave(j, grid));
                let (ps_i, ps_j) = (c.channel.ps_wave(i, grid), c.channel.ps_wave(j, grid));
                let integrand = (0..inside)
                    .map(|p| {
                        (v_ae[p] * ae_i[p] * ae_j[p] - v_ps[p] * ps_i[p] * ps_j[p]) * r[p] * r[p]
                    })
                    .collect::<Vec<_>>();
                v[(i, j)] = trapezoid(&r[..inside], &integrand);
                let mut total = 0.;
                for orbital in atom.core {
                    let lc = orbital.l;
                    let per_spin = orbital.occupation / (2. * (2 * lc + 1) as f64);
                    for big_l in l.abs_diff(lc)..=l + lc {
                        let weight = three_j_squared(lc, big_l, l)?;
                        if weight == 0. {
                            continue;
                        }
                        let rc = &orbital.radial[..extent];
                        let left = (0..extent).map(|p| ae_i[p] * rc[p]).collect::<Vec<_>>();
                        let right = (0..extent).map(|p| rc[p] * ae_j[p]).collect::<Vec<_>>();
                        total += per_spin
                            * (2 * lc + 1) as f64
                            * weight
                            * radial_coulomb(&r[..extent], &left, &right, big_l)?;
                    }
                }
                k[(i, j)] = -total;
            }
        }
        let mut d0 = DMatrix::<f64>::zeros(size, size);
        for (i, occupation) in c.occupations.iter().enumerate().take(size) {
            d0[(i, i)] = occupation / (2 * l + 1) as f64;
        }
        let (mut v, mut k) = (symmetrize(&v), symmetrize(&k));
        if let Some(t) = c.channel.transform(basis)? {
            let inverse = t
                .clone()
                .try_inverse()
                .ok_or_else(|| invalid("the projector basis transform is singular"))?;
            v = &t * v * t.transpose();
            k = &t * k * t.transpose();
            d0 = inverse.transpose() * d0 * &inverse;
        }
        out.push((l, v, k, d0));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onecenter::tests::{Synthetic, R_CUT};

    fn context() -> Context {
        Context::new(Some(1), 256 << 20).unwrap()
    }

    /// An `s` channel of two waves under a non-trivial Vanderbilt matrix, the reference
    /// electrons in the first, and a `p` channel of one.
    fn oxygen_like() -> Synthetic {
        Synthetic::new(&[(0, &[3., 1.5], &[1., 0.3, 0.1, 0.8]), (1, &[3.5], &[1.2])])
    }

    const OCCUPATIONS: [&[f64]; 2] = [&[2., 0.], &[4.]];

    fn occupied(synthetic: &Synthetic) -> Vec<Occupied<'_>> {
        (0..2)
            .map(|i| Occupied {
                channel: synthetic.channel(i),
                occupations: OCCUPATIONS[i],
                projector_radius: R_CUT,
            })
            .collect()
    }

    /// The frozen semilocal terms do not depend on the projector basis: the raw blocks are the
    /// dual ones transformed, `B^-1 V B^-T`, and the constant is the same; and the
    /// all-electron valence exchange is the deeper one (`X0 < 0`).
    #[test]
    fn the_frozen_semilocal_terms_do_not_depend_on_the_basis() {
        let ctx = context();
        let synthetic = oxygen_like();
        let channels = occupied(&synthetic);
        let zeros = vec![0.; synthetic.r.len()];
        let terms = |basis| {
            frozen_exchange_terms(&ctx, &synthetic.r, None, &zeros, &channels, 0.11, basis).unwrap()
        };
        let ((raw_constant, raw), (dual_constant, dual)) = (terms(Basis::Raw), terms(Basis::Dual));
        assert!((raw_constant - dual_constant).abs() < 1e-14);
        let mut linear = 0.;
        for ((r, d), c) in raw.iter().zip(&dual).zip(&channels) {
            assert_eq!(r.l, d.l);
            let n = c.channel.waves;
            let b = DMatrix::from_row_slice(n, n, c.channel.vanderbilt);
            let inverse = b.try_inverse().unwrap();
            let transformed = &inverse * &d.matrix * inverse.transpose();
            assert!((&r.matrix - transformed).abs().max() < 1e-12, "l = {}", r.l);
            linear += (0..n)
                .map(|i| c.occupations[i] * d.matrix[(i, i)])
                .sum::<f64>();
        }
        assert!(
            dual_constant + linear < 0.,
            "X0 = {}",
            dual_constant + linear
        );
    }

    /// The exact one-center pieces of a reference atom with a 1s core: `V` and `K` are
    /// symmetric, the core exchange is attractive on the bound wave, and `D0` holds the
    /// reference occupations per `m` (2 in the s wave, 4/3 per p orbital).
    #[test]
    fn the_core_exchange_is_attractive_and_d0_holds_the_reference_occupations() {
        let ctx = context();
        let synthetic = oxygen_like();
        let r = &synthetic.r;
        let zeta: f64 = 7.5;
        let core = [CoreOrbital {
            l: 0,
            occupation: 2.,
            radial: r
                .iter()
                .map(|x| 2. * zeta.powf(1.5) * (-zeta * x).exp())
                .collect(),
        }];
        let core_density = core[0]
            .radial
            .iter()
            .map(|v| 2. * v * v / (4. * PI))
            .collect::<Vec<_>>();
        let mut valence = vec![0.; r.len()];
        for (i, c) in synthetic.channels.iter().enumerate() {
            for (w, occupation) in OCCUPATIONS[i].iter().enumerate() {
                let wave = &c.ps[w * r.len()..(w + 1) * r.len()];
                for (n, p) in valence.iter_mut().zip(wave) {
                    *n += occupation * p * p / (4. * PI);
                }
            }
        }
        let zeros = vec![0.; r.len()];
        let atom = ReferenceAtom {
            r,
            channels: occupied(&synthetic),
            core_density: &core_density,
            valence_density: &valence,
            smooth_core: &zeros,
            functional: "lda",
            relativistic: false,
            core: &core,
        };
        let terms = exact_one_center_terms(&ctx, &atom, Basis::Dual).unwrap();
        assert_eq!(terms.iter().map(|t| t.0).collect::<Vec<_>>(), vec![0, 1]);
        for (l, v, k, d0) in &terms {
            assert!((v - v.transpose()).abs().max() < 1e-14, "l = {l}");
            assert!((k - k.transpose()).abs().max() < 1e-14, "l = {l}");
            assert!(k[(0, 0)] < 0., "l = {l}: {}", k[(0, 0)]);
            let expected = if *l == 0 { 2. } else { 4. / 3. };
            assert!((d0[(0, 0)] - expected).abs() < 1e-14, "l = {l}");
        }
    }
}
