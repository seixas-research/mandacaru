//! The radial quadrature of one atom: Gauss-Chebyshev points of the second kind in a mapped
//! radius (the `M4` map of Treutler and Ahlrichs, J. Chem. Phys. 102, 346 (1995)). The points are
//! uniform in the angle `t`, `x = -cos t`, so the cumulative integrals of the radial Poisson
//! equation run on a uniform grid of `t`.
use crate::invalid;
use mandacaru_math::{Real, Result};
use std::f64::consts::{LN_2, PI};

/// The nodes of an atom's radial rule, in increasing radius. The rule is built in float64 from the
/// map ([`Radial::new`]) and held in the scalar of the calculation where one is ([`Radial::cast`]).
pub struct Radial<R = f64> {
    pub r: Vec<R>,
    /// `dr/dt` at each node.
    pub drdt: Vec<R>,
    /// The step of `t`, `pi / (n + 1)`.
    pub step: R,
    /// `step r^2 dr/dt`: the integral of `f r^2 dr` is the sum of `weight f`.
    pub weight: Vec<R>,
}

impl Radial {
    /// `points` nodes of the map `r = (scale / ln 2) (1 + x)^0.6 ln(2 / (1 - x))`.
    pub fn new(points: usize, scale: f64) -> Result<Self> {
        if points < 8 || !scale.is_finite() || scale <= 0. {
            return Err(invalid("a radial rule needs 8 points and a positive scale"));
        }
        let step = PI / (points as f64 + 1.);
        let (mut r, mut drdt, mut weight) = (vec![], vec![], vec![]);
        for k in 1..=points {
            let t = k as f64 * step;
            let (radius, slope) = Self::map(t, scale);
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
    /// The radius and `dr/dt` of the map at the angle `t` of `x = -cos t`.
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
