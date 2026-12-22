//! Electronic smearing distributions and chemical-potential root finding.

use crate::gemm::Real;
use crate::{Error, Result};
use std::f64::consts::PI;
use std::iter::Sum;

/// The complementary error function of a [`Real`], in its own precision.
pub trait Erfc: Real {
    fn erfc(self) -> Self;
    /// The error function, in the precision of the scalar (not `1 - erfc`, which loses the
    /// small arguments at float32).
    fn erf(self) -> Self;
}
impl Erfc for f64 {
    fn erfc(self) -> Self {
        libm::erfc(self)
    }
    fn erf(self) -> Self {
        libm::erf(self)
    }
}
impl Erfc for f32 {
    fn erfc(self) -> Self {
        libm::erfcf(self)
    }
    fn erf(self) -> Self {
        libm::erff(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Smearing {
    FermiDirac,
    Gaussian,
    MethfesselPaxton,
    Tetrahedron,
}

impl Smearing {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "fermi-dirac" | "fd" | "fermi" => Ok(Self::FermiDirac),
            "gaussian" => Ok(Self::Gaussian),
            "methfessel-paxton" | "mp" => Ok(Self::MethfesselPaxton),
            "tetrahedron" => Ok(Self::Tetrahedron),
            _ => Err(Error::Invalid("unknown smearing method".into())),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::FermiDirac => "fermi-dirac",
            Self::Gaussian => "gaussian",
            Self::MethfesselPaxton => "methfessel-paxton",
            Self::Tetrahedron => "tetrahedron",
        }
    }

    pub fn occupation<T: Erfc>(self, x: T) -> T {
        let half = T::constant(0.5);
        match self {
            Self::FermiDirac => half * (T::ONE - (half * x).tanh()),
            Self::Gaussian => half * x.erfc(),
            Self::MethfesselPaxton => {
                half * x.erfc() - x * (-x * x).exp() / T::constant(2. * PI.sqrt())
            }
            Self::Tetrahedron => {
                if x < T::ZERO {
                    T::ONE
                } else if x > T::ZERO {
                    T::ZERO
                } else {
                    half
                }
            }
        }
    }

    /// Derivative with respect to the dimensionless energy argument.
    pub fn slope<T: Erfc>(self, x: T) -> T {
        let forty = T::constant(40.);
        match self {
            Self::FermiDirac => {
                T::constant(0.25) * ((T::constant(0.5) * x).tanh().powi(2) - T::ONE)
            }
            Self::Gaussian if x.mag() <= forty => -(-x * x).exp() / T::constant(PI.sqrt()),
            Self::MethfesselPaxton if x.mag() <= forty => {
                (x * x - T::constant(1.5)) * (-x * x).exp() / T::constant(PI.sqrt())
            }
            _ => T::ZERO,
        }
    }

    pub fn entropy<T: Erfc>(self, x: T) -> T {
        match self {
            Self::FermiDirac => {
                let f = self.occupation(x);
                let term = |v: T| if v > T::ZERO { v * v.ln() } else { T::ZERO };
                -term(f) - term(T::ONE - f)
            }
            Self::Gaussian => (-x * x).exp() / T::constant(2. * PI.sqrt()),
            Self::MethfesselPaxton => {
                -(T::constant(2.) * x * x - T::ONE) * (-x * x).exp() / T::constant(4. * PI.sqrt())
            }
            Self::Tetrahedron => T::ZERO,
        }
    }
}

// Pairwise eight-lane reduction avoids moving a saturated insulating Fermi
// bracket merely by changing the nesting of k-point and band summations.
fn occupation_sum<T: Real + Sum>(mut values: impl Iterator<Item = T>, length: usize) -> T {
    if length < 8 {
        return values.sum();
    }
    let mut lanes = std::array::from_fn::<_, 8, _>(|_| values.next().unwrap_or(T::ZERO));
    for _ in 0..(length / 8 - 1) {
        for lane in &mut lanes {
            *lane += values.next().unwrap_or(T::ZERO);
        }
    }
    let sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    values.fold(sum, |a, b| a + b)
}

pub fn fermi<T: Erfc + Sum>(
    eps: &[Vec<T>],
    weights: &[T],
    electrons: T,
    method: Smearing,
    width: T,
    degeneracy: T,
) -> Result<T> {
    if eps.is_empty()
        || eps.len() != weights.len()
        || eps
            .iter()
            .any(|v| v.is_empty() || v.iter().any(|x| !x.is_finite_value()))
        || weights.iter().any(|w| !w.is_finite_value() || *w < T::ZERO)
        || !width.is_finite_value()
        || width <= T::ZERO
        || !electrons.is_finite_value()
        || electrons < T::ZERO
        || !degeneracy.is_finite_value()
        || degeneracy <= T::ZERO
    {
        return Err(Error::Invalid(
            "invalid Fermi-level dimensions, energies, electron count or smearing width".into(),
        ));
    }
    let capacity = degeneracy
        * eps
            .iter()
            .zip(weights)
            .map(|(e, w)| T::constant(e.len() as f64) * *w)
            .sum::<T>();
    // The rounding of the capacity sum is allowed for at the scalar that has any (zero slack at
    // float64: the absolute allowance alone, as it always was).
    let allowed = if T::CAPACITY_SLACK > T::ZERO {
        capacity + T::constant(1e-9) + T::CAPACITY_SLACK * capacity
    } else {
        capacity + T::constant(1e-9)
    };
    if electrons > allowed || capacity <= T::ZERO {
        return Err(Error::Invalid(
            "electron count exceeds the band capacity".into(),
        ));
    }
    let pick = |keep_first: fn(&T, &T) -> bool, start: f64| {
        let mut best = T::constant(start);
        for value in eps.iter().flatten().copied() {
            if !keep_first(&best, &value) {
                best = value;
            }
        }
        best
    };
    let margin = T::constant(60.) * width;
    let mut lo = pick(|a, b| a <= b, f64::INFINITY) - margin;
    let mut hi = pick(|a, b| a >= b, f64::NEG_INFINITY) + margin;
    let half = T::constant(0.5);
    let length = eps.iter().map(Vec::len).sum();
    let count_at = |mid: T| {
        degeneracy
            * occupation_sum(
                eps.iter().zip(weights).flat_map(|(e, w)| {
                    e.iter()
                        .map(move |e| *w * method.occupation((*e - mid) / width))
                }),
                length,
            )
    };
    // The count is a sum of rounded terms and reads a few units off the electrons at float32:
    // across a gap it is flat at them, and a search on the electrons alone lands where `tanh`
    // saturates, a dozen widths above the top of the filled states, so a state of another mesh
    // that lies higher keeps a real hole there (measured: 2.5e-5 at 10.6 widths, which a head at
    // q -> 0 multiplies by 4 pi / q^2). Float32's level is the middle of the stretch where the
    // count is within the rounding it carries of the electrons, as the tetrahedron's is; the
    // margin is zero at float64, whose search is the one below, unchanged.
    let slack = if T::PRECISION == crate::storage::Precision::Float64 {
        T::ZERO
    } else {
        T::constant(16.) * T::TOLERANCE_UNIT * capacity
    };
    let upper = hi;
    for _ in 0..200 {
        let mid = half * (lo + hi);
        let count = count_at(mid);
        if count < electrons - slack {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < T::BISECTION_STOP {
            break;
        }
    }
    let level = half * (lo + hi);
    if T::PRECISION == crate::storage::Precision::Float64 {
        return Ok(level);
    }
    let (mut below, mut above) = (level, upper);
    for _ in 0..200 {
        let mid = half * (below + above);
        if count_at(mid) <= electrons + slack {
            below = mid;
        } else {
            above = mid;
        }
        if above - below < T::BISECTION_STOP {
            break;
        }
    }
    Ok(half * (level + half * (below + above)))
}
