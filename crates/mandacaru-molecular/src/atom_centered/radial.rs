//! The radial quadrature of one atom on a uniform parameter grid `t_k = k * step`, so the
//! cumulative integrals of the radial Poisson equation (`hartree::radial_poisson_in`) run on a
//! uniform grid of `t` for every supported radial mapping:
//! - [`RadialGridKind::MuraKnowles`] (default): `r(x) = -alpha * ln(1 - x^3)` (Mura & Knowles,
//!   J. Chem. Phys. 104, 9848 (1996));
//! - [`RadialGridKind::TreutlerAhlrichs`]: Gauss–Chebyshev 2nd kind with the M4 map (Treutler &
//!   Ahlrichs, J. Chem. Phys. 102, 346 (1995));
//! - [`RadialGridKind::EulerMaclaurin`]: Euler–Maclaurin with Murray–Handy–Laming mapping
//!   `r(q) = R * (q / (1 - q))^2` (Murray, Handy & Laming, Mol. Phys. 78, 997 (1993));
//! - [`RadialGridKind::DelleyLog2`]: Delley / FHI-aims Log-2 map `r(s) = -r_out * ln(1 - s^2)`.
use crate::invalid;
use mandacaru_basis::{bragg_slater_bohr, RadialGridKind};
use mandacaru_math::{Real, Result};
use std::f64::consts::{LN_2, PI};

/// Default Mura–Knowles Log-3 scale parameter `alpha` (Bohr).
pub const MURA_KNOWLES_ALPHA: f64 = 5.0;
/// Default Delley Log-2 outer scale parameter `r_out` (Bohr).
pub const DELLEY_LOG2_ROUT: f64 = 2.5;

/// The nodes of an atom's radial rule, in increasing radius. The rule is built in float64 from the
/// map ([`Radial::new`] / [`Radial::with_rule`]) and held in the scalar of the calculation where
/// one is ([`Radial::cast`]).
pub struct Radial<R = f64> {
    pub r: Vec<R>,
    /// `dr/dt` at each node.
    pub drdt: Vec<R>,
    /// The uniform step of the parameter `t`.
    pub step: R,
    /// `step r^2 dr/dt`: the integral of `f r^2 dr` is the sum of `weight f`.
    pub weight: Vec<R>,
}

impl Radial {
    /// `points` nodes of the Treutler–Ahlrichs M4 map
    /// `r = (scale / ln 2) (1 + x)^0.6 ln(2 / (1 - x))`.
    pub fn new(points: usize, scale: f64) -> Result<Self> {
        Self::with_rule(RadialGridKind::TreutlerAhlrichs, points, scale)
    }

    /// Default radial scale parameter (Bohr) for `kind` and atomic number `z`.
    pub fn default_scale(kind: RadialGridKind, z: u8) -> f64 {
        match kind {
            RadialGridKind::MuraKnowles => MURA_KNOWLES_ALPHA,
            RadialGridKind::TreutlerAhlrichs => 1.0,
            // SG-1 / Murray–Handy–Laming convention: R_scale = R_BS / 2.
            RadialGridKind::EulerMaclaurin => 0.5 * bragg_slater_bohr(z),
            RadialGridKind::DelleyLog2 => DELLEY_LOG2_ROUT,
        }
    }

    /// Build `points` radial nodes using the requested mapping `kind` and positive `scale` (Bohr).
    pub fn with_rule(kind: RadialGridKind, points: usize, scale: f64) -> Result<Self> {
        if points < 8 || !scale.is_finite() || scale <= 0. {
            return Err(invalid("a radial rule needs 8 points and a positive scale"));
        }
        let step = match kind {
            RadialGridKind::TreutlerAhlrichs => PI / (points as f64 + 1.),
            RadialGridKind::MuraKnowles
            | RadialGridKind::EulerMaclaurin
            | RadialGridKind::DelleyLog2 => 1.0 / (points as f64 + 1.),
        };
        let mut r = Vec::with_capacity(points);
        let mut drdt = Vec::with_capacity(points);
        let mut weight = Vec::with_capacity(points);
        for k in 1..=points {
            let t = k as f64 * step;
            let (radius, slope) = match kind {
                RadialGridKind::MuraKnowles => Self::map_mura_knowles(t, scale),
                RadialGridKind::TreutlerAhlrichs => Self::map(t, scale),
                RadialGridKind::EulerMaclaurin => Self::map_euler_maclaurin(t, scale),
                RadialGridKind::DelleyLog2 => Self::map_delley_log2(t, scale),
            };
            r.push(radius);
            drdt.push(slope);
            weight.push(step * radius * radius * slope);
        }
        Ok(Self {
            r,
            drdt,
            step,
            weight,
        })
    }

    /// Evaluate `(r, dr/dt)` for any supported radial mapping at uniform parameter `t`.
    pub(crate) fn map_with_rule(kind: RadialGridKind, t: f64, scale: f64) -> (f64, f64) {
        match kind {
            RadialGridKind::MuraKnowles => Self::map_mura_knowles(t, scale),
            RadialGridKind::TreutlerAhlrichs => Self::map(t, scale),
            RadialGridKind::EulerMaclaurin => Self::map_euler_maclaurin(t, scale),
            RadialGridKind::DelleyLog2 => Self::map_delley_log2(t, scale),
        }
    }

    /// Treutler–Ahlrichs M4 map at `t` (`x = -cos t`).
    pub(crate) fn map(t: f64, scale: f64) -> (f64, f64) {
        let c = scale / LN_2;
        // 1 + x = 2 sin^2(t/2), 1 - x = 2 cos^2(t/2), without cancellation.
        let a = 2. * (0.5 * t).sin().powi(2);
        let b = 2. * (0.5 * t).cos().powi(2);
        let log = (2. / b).ln();
        let radius = c * a.powf(0.6) * log;
        let drdx = c * (0.6 * a.powf(-0.4) * log + a.powf(0.6) / b);
        (radius, drdx * t.sin())
    }

    /// Mura–Knowles Log-3 map `r(x) = -alpha * ln(1 - x^3)` for `x in (0, 1)`.
    fn map_mura_knowles(x: f64, alpha: f64) -> (f64, f64) {
        let x2 = x * x;
        let x3 = x2 * x;
        let omx3 = 1.0 - x3;
        let radius = -alpha * (-x3).ln_1p();
        let drdx = alpha * 3.0 * x2 / omx3;
        (radius, drdx)
    }

    /// Euler–Maclaurin + Murray–Handy–Laming (`m = 2`) map `r(q) = R * (q / (1 - q))^2`.
    fn map_euler_maclaurin(q: f64, r_scale: f64) -> (f64, f64) {
        let omq = 1.0 - q;
        let ratio = q / omq;
        let radius = r_scale * ratio * ratio;
        let drdq = 2.0 * r_scale * q / (omq * omq * omq);
        (radius, drdq)
    }

    /// Delley / FHI-aims Log-2 map `r(s) = -r_out * ln(1 - s^2)` for `s in (0, 1)`.
    fn map_delley_log2(s: f64, r_out: f64) -> (f64, f64) {
        let s2 = s * s;
        let oms2 = 1.0 - s2;
        let radius = -r_out * (-s2).ln_1p();
        let drds = r_out * 2.0 * s / oms2;
        (radius, drds)
    }
}

impl<R: Real> Radial<R> {
    pub fn len(&self) -> usize {
        self.r.len()
    }
    pub fn is_empty(&self) -> bool {
        self.r.is_empty()
    }
}

impl Radial {
    /// The same rule with every number rounded once into `R`.
    pub fn cast<R: Real>(&self) -> Radial<R> {
        let round = |v: &[f64]| v.iter().map(|&x| R::constant(x)).collect();
        Radial {
            r: round(&self.r),
            drdt: round(&self.drdt),
            step: R::constant(self.step),
            weight: round(&self.weight),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_radial_rules_integrate_hydrogen_1s_density() {
        // Exact integral of 4 pi r^2 * (1/pi) exp(-2r) dr = 1, and int 4 pi r * (1/pi) exp(-2r) dr = 1.
        for kind in [
            RadialGridKind::MuraKnowles,
            RadialGridKind::TreutlerAhlrichs,
            RadialGridKind::EulerMaclaurin,
            RadialGridKind::DelleyLog2,
        ] {
            let scale = Radial::default_scale(kind, 1);
            let rad = Radial::with_rule(kind, 80, scale).unwrap();
            assert_eq!(rad.len(), 80);
            assert!(rad.r.windows(2).all(|w| w[1] > w[0]));
            let ne: f64 = rad
                .r
                .iter()
                .zip(&rad.weight)
                .map(|(&r, &w)| 4.0 * w * (-2.0 * r).exp())
                .sum();
            let inv_r: f64 = rad
                .r
                .iter()
                .zip(&rad.weight)
                .map(|(&r, &w)| 4.0 * w * (-2.0 * r).exp() / r)
                .sum();
            assert!(
                (ne - 1.0).abs() < 1e-6,
                "{kind:?}: ne={ne:.12} (err={:e})",
                ne - 1.0
            );
            assert!(
                (inv_r - 1.0).abs() < 1e-4,
                "{kind:?}: <1/r>={inv_r:.12} (err={:e})",
                inv_r - 1.0
            );
        }
    }
}
