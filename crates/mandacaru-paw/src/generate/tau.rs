//! The kinetic-energy densities a meta-GGA reads inside a PAW sphere (G4-4): the all-electron
//! and smooth valence `tau` from the partial waves and their occupations, and the frozen core's
//! `tau` from its orbitals. Spherically averaged, spin summed, atomic units:
//!
//! ```text
//! tau(r) = sum_i f_i / (8 pi) [ R_i'(r)^2 + l_i (l_i + 1) R_i(r)^2 / r^2 ]
//! ```
//!
//! with `R_i` the radial part of orbital `i` and `f_i` its electrons. The integral
//! `4 pi int tau r^2 dr` is the kinetic energy of the orbitals.
//!
//! The record (format 4) stores one of these, the smooth core's ([`smooth_core_tau`]): the core
//! is the one place a meta-GGA engine has no partial wave to read `tau` from. The valence `tau`
//! of the all-electron and the smooth side the engine forms from the stored partial waves and
//! their density matrix, the same facts [`kinetic_density`] reads here, so the record does not
//! store them a second time.
use crate::invalid;
use mandacaru_math::{radial::gradient_in, spline::Cubic, Context, Real, Result};
use std::f64::consts::PI;

/// One radial orbital: its angular momentum, its electrons, and `R(r)` on the mesh.
pub struct Orbital<'a, R = f64> {
    pub l: usize,
    pub electrons: f64,
    pub radial: &'a [R],
}

/// The kinetic-energy density of `orbitals` on `r`.
pub fn kinetic_density(r: &[f64], orbitals: &[Orbital<'_>]) -> Result<Vec<f64>> {
    kinetic_density_in::<f64>(r, orbitals)
}

/// [`kinetic_density`] in the scalar `R` (the electron counts are rounded once); at `f64` it is
/// that function.
pub fn kinetic_density_in<R: Real>(r: &[R], orbitals: &[Orbital<'_, R>]) -> Result<Vec<R>> {
    let mut tau = vec![R::ZERO; r.len()];
    for orbital in orbitals {
        if orbital.radial.len() != r.len() || !orbital.electrons.is_finite() {
            return Err(invalid("an orbital does not match the radial mesh"));
        }
        let slope = gradient_in(r, orbital.radial)?;
        let centrifugal = R::constant((orbital.l * (orbital.l + 1)) as f64);
        let weight = R::constant(orbital.electrons) / (R::constant(8.) * R::constant(PI));
        for (i, t) in tau.iter_mut().enumerate() {
            let wave = orbital.radial[i];
            *t += weight * (slope[i] * slope[i] + centrifugal * wave * wave / (r[i] * r[i]));
        }
    }
    Ok(tau)
}

/// The kinetic energy `4 pi int tau r^2 dr` (Hartree) of a density `tau` on `r`, by the
/// trapezoid rule.
pub fn kinetic_energy(r: &[f64], tau: &[f64]) -> f64 {
    r.windows(2)
        .zip(tau.windows(2))
        .map(|(x, t)| 0.5 * (x[1] - x[0]) * 4. * PI * (t[0] * x[0] * x[0] + t[1] * x[1] * x[1]))
        .sum()
}

/// The kinetic-energy density of the model core the exchange-correlation sees, for the record: the
/// all-electron core's own `tau` (`core`, orbitals `R = u / r` of the stored core states) from the
/// radius `radius` out, where the smooth core equals the core, and inside it the von Weizsaecker
/// density of `smooth_core` (the form a record without this table gets,
/// [`crate::fields::core_kinetic`]) plus the jump `d` between the two at `radius`, taken to zero
/// toward the origin as `(r / radius)^2`: continuous, never below the von Weizsaecker bound.
pub fn smooth_core_tau(
    ctx: &Context,
    r: &[f64],
    core: &[Orbital<'_>],
    smooth_core: &[f64],
    radius: f64,
) -> Result<Vec<f64>> {
    if smooth_core.len() != r.len() || !(radius.is_finite() && radius > 0.) {
        return Err(invalid("the smooth core does not match the radial mesh"));
    }
    let all_electron = kinetic_density(r, core)?;
    let density = Cubic::new(ctx, ctx.copy_slice(r)?, ctx.copy_slice(smooth_core)?)?;
    let weizsaecker = crate::fields::core_kinetic(ctx, &density)?;
    let weizsaecker = weizsaecker.values.as_slice();
    let at = |table: &[f64]| -> f64 {
        let i = r.partition_point(|x| *x < radius).clamp(1, r.len() - 1);
        let w = ((radius - r[i - 1]) / (r[i] - r[i - 1])).clamp(0., 1.);
        table[i - 1] + w * (table[i] - table[i - 1])
    };
    let jump = at(&all_electron) - at(weizsaecker);
    Ok((0..r.len())
        .map(|i| {
            if r[i] >= radius {
                all_electron[i]
            } else {
                weizsaecker[i] + jump * (r[i] / radius).powi(2)
            }
        })
        .collect())
}
