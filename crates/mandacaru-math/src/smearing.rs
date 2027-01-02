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
    /// The Bessel function `J0`, in the precision of the scalar.
    fn bessel_j0(self) -> Self;
    /// The Bessel function `J1`, in the precision of the scalar.
    fn bessel_j1(self) -> Self;
    /// A whole value (of `floor` or `ceil`) as an integer, without a wider float.
    fn integer(self) -> i64;
}
impl Erfc for f64 {
    fn integer(self) -> i64 {
        self as i64
    }
    fn erfc(self) -> Self {
        libm::erfc(self)
    }
    fn erf(self) -> Self {
        libm::erf(self)
    }
    fn bessel_j0(self) -> Self {
        libm::j0(self)
    }
    fn bessel_j1(self) -> Self {
        libm::j1(self)
    }
}
impl Erfc for f32 {
    fn integer(self) -> i64 {
        self as i64
    }
    fn erfc(self) -> Self {
        libm::erfcf(self)
    }
    fn erf(self) -> Self {
        libm::erff(self)
    }
    fn bessel_j0(self) -> Self {
        libm::j0f(self)
    }
    fn bessel_j1(self) -> Self {
        libm::j1f(self)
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

/// The Fermi level of a fill that keeps whole bands exactly: when the electrons fill the states
/// below a gap at least sixteen widths wide, the level is the middle of that gap (every
/// occupation is then 1 or 0 to below rounding, whatever the occupation function). Otherwise
/// the search of [`fermi`]. The Methfessel-Paxton occupation overshoots 1 below the level, so
/// the bisection of [`fermi`] stops on a spurious root a width above the filled states with a
/// free-energy error proportional to the width; this routine avoids it for a gapped cell.
pub fn fermi_gapped<T: Erfc + Sum>(
    eps: &[Vec<T>],
    weights: &[T],
    electrons: T,
    method: Smearing,
    width: T,
    degeneracy: T,
) -> Result<T> {
    let level = fermi(eps, weights, electrons, method, width, degeneracy)?;
    if method != Smearing::MethfesselPaxton {
        return Ok(level);
    }
    let mut states: Vec<(T, T)> = eps
        .iter()
        .zip(weights)
        .flat_map(|(e, w)| e.iter().map(move |e| (*e, *w * degeneracy)))
        .collect();
    let capacity = states.iter().map(|s| s.1).sum::<T>();
    let tolerance = T::constant(1e-9) + T::CAPACITY_SLACK * capacity;
    states.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Every state filled (no state above the electrons): the level sits sixteen widths above the top.
    if (capacity - electrons).mag() <= tolerance {
        if let Some(top) = states.last() {
            return Ok(top.0 + T::constant(16.) * width);
        }
    }
    let mut filled = T::ZERO;
    for pair in states.windows(2) {
        filled += pair[0].1;
        let gap = pair[1].0 - pair[0].0;
        if (filled - electrons).mag() > tolerance {
            continue;
        }
        if gap >= T::constant(16.) * width {
            return Ok(T::constant(0.5) * (pair[0].0 + pair[1].0));
        }
        // A gap of three to sixteen widths keeps tails of both sides, and the count of electrons
        // has several roots in it (the Methfessel-Paxton occupation is not monotone): the one
        // nearest the middle of the gap is the level of the filled states.
        if gap >= T::constant(3.) * width {
            if let Some(root) =
                root_near_middle(&states, electrons, method, width, pair[0].0, pair[1].0)
            {
                return Ok(root);
            }
        }
    }
    Ok(level)
}

/// The root of `count(mu) = electrons` between the levels `lower` and `upper` that lies nearest
/// their middle, found by a scan for sign changes and a bisection of each (`None`: no sign change).
fn root_near_middle<T: Erfc + Sum>(
    states: &[(T, T)],
    electrons: T,
    method: Smearing,
    width: T,
    lower: T,
    upper: T,
) -> Option<T> {
    let count = |mu: T| {
        states
            .iter()
            .map(|s| s.0)
            .zip(states.iter().map(|s| s.1))
            .map(|(e, w)| w * method.occupation((e - mu) / width))
            .sum::<T>()
            - electrons
    };
    let half = T::constant(0.5);
    let middle = half * (lower + upper);
    let steps = 64;
    let mut best: Option<T> = None;
    let mut previous = (lower, count(lower));
    for i in 1..=steps {
        let mu = lower + (upper - lower) * T::constant(f64::from(i) / f64::from(steps));
        let value = count(mu);
        if previous.1 * value <= T::ZERO {
            let (mut a, mut b, mut fa) = (previous.0, mu, previous.1);
            for _ in 0..48 {
                let c = half * (a + b);
                let fc = count(c);
                if fa * fc <= T::ZERO {
                    b = c;
                } else {
                    a = c;
                    fa = fc;
                }
            }
            let root = half * (a + b);
            if best.is_none_or(|x| (root - middle).mag() < (x - middle).mag()) {
                best = Some(root);
            }
        }
        previous = (mu, value);
    }
    best
}

/// Spin-filling mode for [`fill_bands`].
#[derive(Clone, Copy, Debug)]
pub enum SpinFilling {
    /// Single spin channel (`degeneracy = 2`, total electrons `n_elec`).
    Restricted(f64),
    /// Two spin channels with fixed per-channel electron counts (`degeneracy = 1`).
    FixedMoment([f64; 2]),
    /// Two spin channels sharing one common Fermi level (`degeneracy = 1`, total `n_elec`).
    FreeMoment(f64),
    /// Single noncollinear spinor channel (`degeneracy = 1`, total `n_elec`).
    Spinor(f64),
}

/// Result of [`fill_bands`]: band occupations, per-channel Fermi levels, and canonical `-T * S`
/// entropy energy (so `F = E + entropy_energy` uniformly everywhere).
#[derive(Clone, Debug)]
pub struct FilledBands<T> {
    pub occupations: Vec<Vec<T>>,
    pub fermi_levels: Vec<T>,
    /// Canonical entropic free-energy contribution `-T * S` (non-positive for Fermi-Dirac/Gaussian).
    pub entropy_energy: T,
}

/// Unified smeared band filling and canonical `-T * S` entropy calculation across molecules,
/// collinear crystals, spinor crystals, and PAW-NAO crystals, using [`fermi_gapped`] so gapped
/// Methfessel-Paxton spectra never hit spurious roots.
pub fn fill_bands<T: Erfc + Sum>(
    eigenvalues: &[Vec<T>],
    k_weights: &[T],
    nk: usize,
    filling: SpinFilling,
    scheme: Smearing,
    width: T,
) -> Result<FilledBands<T>> {
    let degeneracy = match filling {
        SpinFilling::Restricted(_) => T::constant(2.0),
        SpinFilling::FixedMoment(_) | SpinFilling::FreeMoment(_) | SpinFilling::Spinor(_) => T::ONE,
    };
    let (channels, populations, shared_mu): (usize, Vec<f64>, bool) = match filling {
        SpinFilling::Restricted(n) => (1, vec![n], false),
        SpinFilling::FixedMoment(p) => (2, vec![p[0], p[1]], false),
        SpinFilling::FreeMoment(n) => (2, vec![n], true),
        SpinFilling::Spinor(n) => (1, vec![n], false),
    };
    let blocks = channels * nk;
    let mut occupations: Vec<Vec<T>> = Vec::with_capacity(blocks);
    let mut fermi_levels: Vec<T> = vec![T::ZERO; channels];
    let mut entropy_energy = T::ZERO;

    if shared_mu {
        let full_weights: Vec<T> = (0..blocks).map(|b| k_weights[b % nk]).collect();
        let mu = fermi_gapped(
            eigenvalues,
            &full_weights,
            T::constant(populations[0]),
            scheme,
            width,
            degeneracy,
        )?;
        fermi_levels.fill(mu);
        for (b, vals) in eigenvalues.iter().enumerate() {
            let occ: Vec<T> = vals
                .iter()
                .map(|e| degeneracy * scheme.occupation((*e - mu) / width))
                .collect();
            let ent: T = vals.iter().map(|e| scheme.entropy((*e - mu) / width)).sum();
            entropy_energy -= width * degeneracy * k_weights[b % nk] * ent;
            occupations.push(occ);
        }
    } else {
        for (c, &pop) in populations.iter().enumerate() {
            let slice = &eigenvalues[c * nk..(c + 1) * nk];
            let mu = fermi_gapped(
                slice,
                k_weights,
                T::constant(pop),
                scheme,
                width,
                degeneracy,
            )?;
            fermi_levels[c] = mu;
            for (k, vals) in slice.iter().enumerate() {
                let occ: Vec<T> = vals
                    .iter()
                    .map(|e| degeneracy * scheme.occupation((*e - mu) / width))
                    .collect();
                let ent: T = vals.iter().map(|e| scheme.entropy((*e - mu) / width)).sum();
                entropy_energy -= width * degeneracy * k_weights[k] * ent;
                occupations.push(occ);
            }
        }
    }
    Ok(FilledBands {
        occupations,
        fermi_levels,
        entropy_energy,
    })
}
