//! Orbital occupations of a molecular Kohn-Sham channel.
//!
//! Fermi-Dirac occupations with one Fermi level per spin channel (a fermionic ensemble, one mu per spin). A
//! gapped molecule is unaffected: at the default width a gap above about 80 widths leaves every
//! occupation exactly 0 or 1, so the density keeps the determinant's arithmetic. A degenerate shell at the Fermi level is shared equally by its members
//! (spin-restricted O2's pi*, the OH radical's beta pi on the axis), the zero-temperature
//! limit of the ensemble. A shell split by a geometry (OH with its hydrogen off the axis) takes
//! the fractions at which its levels meet: the integer state there has no aufbau solution, its
//! doubly occupied member rising above the empty one.
//!
//! The state minimizes the Mermin free energy `F = E - width S`; the analytic forces are `-dF/dR`
//! at fixed occupations. For discrete levels the Kohn-Sham energy `E` of the fractional state
//! is the zero-temperature estimate (its error is second order in the width, as `E` is
//! stationary in the occupations at the zero-width point), while `F` is first order.
use mandacaru_math::Result;
use mandacaru_math::{smearing::fermi_gapped, smearing::Erfc, smearing::Smearing};
use nalgebra::{Complex, DMatrix};
use std::iter::Sum;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// Default Fermi-Dirac width of a molecular Kohn-Sham SCF, in Hartree (2.7 meV): a molecule whose
/// gap exceeds about 80 widths (0.008 Ha) has occupations exactly 0 or 1.
pub const DEFAULT_WIDTH: f64 = 1e-4;

/// Hartree within which neighboring levels form one degenerate shell and share one occupation:
/// a symmetry degeneracy split only by rounding, the tolerance of the aufbau test.
pub const DEGENERACY_WINDOW: f64 = super::scf::AUFBAU_TOLERANCE;

/// The window in use for a spectrum whose lowest level is `deepest`. float32 knows a level only
/// to the rounding of the deepest one, so the pi pair of a linear radical comes out split by
/// noise and its hole swaps between the two members from step to step; there the window is never
/// below 16 rounding units of that level (fluorine 2.5e-5 Ha, bromine 5e-4 Ha). float64 keeps
/// [`DEGENERACY_WINDOW`].
pub(crate) fn degeneracy_window<R: Erfc>(deepest: R) -> R {
    let window = R::constant(DEGENERACY_WINDOW);
    if std::mem::size_of::<R>() != 4 {
        return window;
    }
    let magnitude = if deepest < R::ZERO { -deepest } else { deepest };
    let resolved = R::constant(16.) * R::EPS * magnitude;
    if resolved > window {
        resolved
    } else {
        window
    }
}

/// The width (Hartree) at which an annealed SCF starts, about 3 mHa (0.08 eV): wide enough that
/// DIIS converges a degenerate frontier shell from the core guess (restricted O2, OH).
pub const ANNEALING_START: f64 = 3e-3;

/// Orbital occupations and generalized entropy `sum_i S((e_i - mu) / width)` of `levels`
/// (any order) holding `n` electrons of one spin under `method` at `width` Hartree.
pub fn occupations_and_entropy<R: Erfc + Sum>(
    levels: &[R],
    n: usize,
    method: Smearing,
    width: R,
) -> Result<(Vec<R>, R)> {
    let (f, entropy, _) = occupations_entropy_shells(levels, n, method, width)?;
    Ok((f, entropy))
}

/// [`occupations_and_entropy`] with the largest change that sharing one occupation in a
/// degenerate shell ([`degeneracy_window`]) made to a member: what the scalar does not tell
/// apart, so an SCF cannot ask its density to agree more closely than that.
pub(crate) fn occupations_entropy_shells<R: Erfc + Sum>(
    levels: &[R],
    n: usize,
    method: Smearing,
    width: R,
) -> Result<(Vec<R>, R, R)> {
    let (zero, one, half) = (R::ZERO, R::ONE, R::constant(0.5));
    let count = R::constant(n as f64);
    let size = levels.len();
    if n > size || !width.is_finite_value() || width <= zero {
        return Err(super::invalid("invalid occupation count or smearing width"));
    }
    if n == 0 || n == size {
        return Ok((vec![if n == 0 { zero } else { one }; size], zero, zero));
    }
    let fill = |mu: R| -> Vec<R> {
        levels
            .iter()
            .map(|e| method.occupation((*e - mu) / width))
            .collect()
    };
    // A gapped spectrum: the Fermi level of the exact solution is the middle of the gap (equal
    // tails), where a gap above ~80 widths saturates every occupation to exactly 0 or 1. The
    // bisection alone stops where the count first reaches `n` in floating point, a few widths
    // from the highest occupied level.
    let mut sorted = levels.to_vec();
    sorted.sort_by(|a, b| a.total_order(*b));
    let mut mu = half * (sorted[n - 1] + sorted[n]);
    let mut f = fill(mu);
    let (floor, rounding) = (R::constant(1e-12), R::EPS * count);
    let tolerance = if rounding > floor { rounding } else { floor };
    if (f.iter().copied().sum::<R>() - count).mag() > tolerance {
        mu = fermi_gapped(&[levels.to_vec()], &[one], count, method, width, one)?;
        f = fill(mu);
    }
    let deficit = count - f.iter().copied().sum::<R>();
    let softness: Vec<R> = levels
        .iter()
        .map(|e| {
            let s = -method.slope((*e - mu) / width);
            if s > zero {
                s
            } else {
                zero
            }
        })
        .collect();
    let total: R = softness.iter().copied().sum();
    if deficit != zero && total > zero {
        for (f, s) in f.iter_mut().zip(&softness) {
            *f += deficit * *s / total;
            if method != Smearing::MethfesselPaxton {
                *f = if *f < zero {
                    zero
                } else if *f > one {
                    one
                } else {
                    *f
                };
            }
        }
    }
    // Levels within DEGENERACY_WINDOW of their neighbor are one degenerate shell, to which
    // smearing gives one occupation; averaging it removes the rounding-level splitting that
    // the SCF would otherwise amplify by about U / (4 width) per iteration and that breaks the
    // symmetry of the shell (restricted O2's pi*, OH's beta pi on the axis).
    let mut order: Vec<usize> = (0..size).collect();
    order.sort_by(|&a, &b| levels[a].total_order(levels[b]));
    let window = degeneracy_window(levels[order[0]]);
    let mut spread = zero;
    let mut first = 0;
    while first < size {
        let mut last = first;
        while last + 1 < size && levels[order[last + 1]] - levels[order[last]] < window {
            last += 1;
        }
        if last > first {
            let shell = &order[first..=last];
            let mean = shell.iter().map(|&j| f[j]).sum::<R>() / R::constant(shell.len() as f64);
            for &j in shell {
                let moved = (f[j] - mean).mag();
                if moved > spread {
                    spread = moved;
                }
                f[j] = mean;
            }
        }
        first = last + 1;
    }
    let entropy_sum: R = levels
        .iter()
        .map(|e| method.entropy((*e - mu) / width))
        .sum();
    Ok((f, entropy_sum, spread))
}

/// Fermi-Dirac occupations (0 to 1) of `levels` (any order) holding `n` electrons of one spin,
/// at `width` Hartree, with the electron count exact: the bisection's last 1e-13 Ha of the
/// Fermi level is distributed over the fractional levels in proportion to `f (1 - f)`.
pub fn fermi_dirac<R: Erfc + Sum>(levels: &[R], n: usize, width: R) -> Result<Vec<R>> {
    Ok(occupations_and_entropy(levels, n, Smearing::FermiDirac, width)?.0)
}

/// The Fermi-Dirac entropy `sum_i -f_i ln f_i - (1 - f_i) ln(1 - f_i)` of one spin channel.
pub fn entropy<R: Erfc + Sum>(occupations: &[R]) -> R {
    let term = |x: R| if x > R::ZERO { x * x.ln() } else { R::ZERO };
    occupations
        .iter()
        .map(|&f| -term(f) - term(R::ONE - f))
        .sum()
}

/// Aufbau occupations of `size` orbitals holding `n` electrons of one spin.
pub fn aufbau<R: Erfc>(size: usize, n: usize) -> Vec<R> {
    (0..size)
        .map(|j| if j < n { R::ONE } else { R::ZERO })
        .collect()
}

/// Whether every occupation is 0 or 1 (a determinant, not an ensemble).
pub fn is_integer<R: Erfc>(occupations: &[R]) -> bool {
    occupations.iter().all(|&f| f == R::ZERO || f == R::ONE)
}

/// `sum_j f_j c_j c_j^+`: the density of orbitals `c` (columns) with occupations `f`.
pub fn weighted_density<R: Erfc>(c: &Matrix<R>, occupations: &[R]) -> Matrix<R> {
    let mut out = Matrix::<R>::zeros(c.nrows(), c.nrows());
    for (j, &f) in occupations.iter().enumerate() {
        if f != R::ZERO {
            let column = c.column(j);
            out += column * column.adjoint() * Complex::new(f, R::ZERO);
        }
    }
    out
}

/// The density of orbitals `c` with `occupations`: an aufbau prefix keeps the determinant's
/// arithmetic `C_occ C_occ^+`, an ensemble sums its weighted columns.
pub fn density<R: Erfc>(c: &Matrix<R>, occupations: &[R]) -> Matrix<R> {
    let n = occupations.iter().take_while(|&&f| f == R::ONE).count();
    if occupations[n..].iter().all(|&f| f == R::ZERO) {
        let occupied = c.columns(0, n);
        occupied * occupied.adjoint()
    } else {
        weighted_density(c, occupations)
    }
}

/// The (more occupied, less occupied) pair of an occupation that is not aufbau: a level that
/// holds more than another (by more than 1e-9 of an electron) while lying above it by more
/// than `tolerance` Hartree, the pair with the largest such inversion. Fermi-Dirac occupations
/// decrease with the level and never form one; an integer state held by a level shift can.
pub fn non_aufbau<R: Erfc>(
    levels: &[R],
    occupations: &[R],
    tolerance: R,
) -> Option<(usize, usize)> {
    let mut worst: Option<(usize, usize, R)> = None;
    let slack = R::constant(1e-9);
    for i in 0..levels.len() {
        for a in 0..levels.len() {
            let inversion = levels[i] - levels[a];
            if occupations[i] > occupations[a] + slack
                && inversion > tolerance
                && worst.is_none_or(|w| inversion > w.2)
            {
                worst = Some((i, a, inversion));
            }
        }
    }
    worst.map(|(i, a, _)| (i, a))
}
