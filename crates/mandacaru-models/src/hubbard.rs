//! Hubbard correction on an angular shell: the simplified rotationally invariant
//! form with the fully-localized-limit double counting.
//!
//! The model sees only the occupation matrix `n^sigma` of one shell (`p x p`,
//! `p = 2l + 1`, row-major, Hermitian, one matrix per spin channel) and the
//! effective interaction `U_eff = U - J`. It does not know how `n` is built from
//! a density (that is the subspace map of the solver), so it depends on no
//! other model.
//!
//! ```text
//! E_U = (U_eff / 2) sum_sigma Tr[ n^sigma (1 - n^sigma) ]
//! V^sigma = dE_U / dn^sigma = U_eff (1/2 - n^sigma)
//! ```
//!
//! `E_U` splits as `E_Hub - E_dc` (see [`interaction`] and [`double_counting`]).
//! `dE_U / dU = g = E_U / U_eff` is the Hellmann-Feynman building block, and
//! `V / U_eff = 1/2 - n` is the building block of the eigenvalue shifts.
//!
//! Units are the caller's: `U`, `J`, `E_U` and `V` share one energy unit.
use super::invalid;
use mandacaru_math::{raised_tolerance, Buffer, Context, Real, Result};
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::{Complex, Complex64 as C64};
use std::mem::size_of;

/// Largest supported angular momentum (`f` shells, `p = 7`).
pub const MAX_L: usize = 3;
/// Anti-Hermitian part tolerated in `n`, relative to `max(1, max |n_ij|)`.
pub const HERMITIAN_TOLERANCE: f64 = 1e-10;

/// Variant of the functional: simplified fully-localized-limit (`"dudarev"`),
/// rotationally invariant Liechtenstein with FLL double counting (`"liechtenstein"`),
/// or rotationally invariant with Around Mean Field double counting (`"amf"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Dudarev,
    Liechtenstein,
    Amf,
}

impl Form {
    /// Every form the engine implements, in the order messages list them.
    pub const ALL: [Form; 3] = [Form::Dudarev, Form::Liechtenstein, Form::Amf];
    /// The name the option and the crystal snapshot write.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dudarev => "dudarev",
            Self::Liechtenstein => "liechtenstein",
            Self::Amf => "amf",
        }
    }
    /// True when the form uses the full 4-index Slater-Condon interaction tensor.
    pub fn uses_slater_tensor(self) -> bool {
        matches!(self, Self::Liechtenstein | Self::Amf)
    }
    /// The form named `name`; raises, listing the implemented ones, for any other.
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|form| form.name() == name)
            .ok_or_else(|| {
                let known: Vec<String> = Self::ALL
                    .iter()
                    .map(|f| format!("'{}'", f.name()))
                    .collect();
                invalid(format!(
                    "unknown Hubbard form '{name}'; the implemented forms are {}",
                    known.join(", ")
                ))
            })
    }
}

/// Subspace projector normalization for DFT+U:
/// - `"raw"` (`Projector::Raw`, default): sphere-truncated PAW partial-wave projectors (`n = W^T R W`,
///   `n < 1` for a filled shell).
/// - `"orthonormal"` (`Projector::Orthonormal`): Löwdin $S^{-1/2}$-orthonormalized shell projectors
///   (`q_ortho = q_raw (q_raw^\dagger S^{-1} q_raw)^{-1/2}`), so `q_ortho^\dagger S^{-1} q_ortho = I`,
///   `0 <= n <= 1`, and a filled shell reaches `n -> 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Projector {
    #[default]
    Raw,
    Orthonormal,
}

impl Projector {
    /// Every projector mode the engine implements, in the order messages list them.
    pub const ALL: [Projector; 2] = [Projector::Raw, Projector::Orthonormal];
    /// The name the option and the crystal snapshot write.
    pub fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Orthonormal => "orthonormal",
        }
    }
    /// The projector mode named `name`; raises, listing the implemented ones, for any other.
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|mode| mode.name() == name)
            .ok_or_else(|| {
                let known: Vec<String> = Self::ALL
                    .iter()
                    .map(|p| format!("'{}'", p.name()))
                    .collect();
                invalid(format!(
                    "unknown Hubbard projector '{name}'; the implemented projectors are {}",
                    known.join(", ")
                ))
            })
    }
}

/// The letter of a correlated shell (`s`, `p`, `d`, or `f`) and its angular momentum.
pub const SHELLS: [(char, usize); 4] = [('s', 0), ('p', 1), ('d', 2), ('f', 3)];

/// The letter of the shell with angular momentum `l`; `None` for an `l` that takes no `U`.
pub fn shell_letter(l: usize) -> Option<char> {
    SHELLS.iter().find(|s| s.1 == l).map(|s| s.0)
}

/// The angular momentum of the shell `letter`; `None` for a letter that takes no `U`.
pub fn shell_l(letter: &str) -> Option<usize> {
    SHELLS
        .iter()
        .find(|s| letter.chars().eq([s.0]))
        .map(|s| s.1)
}

/// Spin layout of the channels handed to [`evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// One matrix, standing for both (identical) channels: `E_U` counts it twice
    /// and the returned potential serves both spins. The caller passes the
    /// per-spin occupation `n^sigma` (for a spin-summed projection `W^T R W` that
    /// is already multiplied by 1/2); the model never halves it.
    Restricted,
    /// Two matrices, spin up then spin down.
    Unrestricted,
}

impl Spin {
    pub fn channels(self) -> usize {
        match self {
            Self::Restricted => 1,
            Self::Unrestricted => 2,
        }
    }
    fn multiplicity(self) -> f64 {
        match self {
            Self::Restricted => 2.,
            Self::Unrestricted => 1.,
        }
    }
}

/// Validated interaction parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hubbard {
    pub u: f64,
    pub j: f64,
    pub form: Form,
}

impl Hubbard {
    /// `U >= 0`, `J >= 0`, all finite; for `Form::Dudarev`, also `J <= U` (so `U_eff >= 0`).
    /// For `Form::Liechtenstein` and `Form::Amf`, `J > U >= 0` is admitted.
    pub fn with_form(u: f64, j: f64, form: Form) -> Result<Self> {
        if !u.is_finite() || !j.is_finite() {
            return Err(invalid("Hubbard U and J must be finite"));
        }
        if u < 0. || j < 0. {
            return Err(invalid(format!(
                "Hubbard U and J must not be negative (U = {u}, J = {j})"
            )));
        }
        if form == Form::Dudarev && j > u {
            return Err(invalid(format!(
                "Hubbard J = {j} exceeds U = {u}: U_eff = U - J would be negative"
            )));
        }
        Ok(Self { u, j, form })
    }

    /// `U >= 0`, `J >= 0`, `J <= U` (so `U_eff >= 0`), all finite. Defaults to `Form::Dudarev`.
    pub fn new(u: f64, j: f64) -> Result<Self> {
        Self::with_form(u, j, Form::Dudarev)
    }

    /// Dudarev's single parameter.
    pub fn u_eff(&self) -> f64 {
        self.u - self.j
    }

    /// True when the correction is exactly the identity (no energy, no operator).
    pub fn is_inert(&self) -> bool {
        match self.form {
            Form::Dudarev => self.u_eff() == 0.,
            Form::Liechtenstein | Form::Amf => self.u == 0. && self.j == 0.,
        }
    }
}

/// `E_U`, its split and the operators for one shell, in the scalar `R` the occupations are
/// held in (float64 unless named): the parameters `U` and `J` are the caller's float64 numbers,
/// rounded once.
pub struct Evaluation<R: Real = f64> {
    /// `E_U` over all spins (restricted counts both).
    pub energy: R,
    /// `g = E_U / U_eff = (1/2) sum_sigma Tr[n(1-n)]`, i.e. `dE/dU` at fixed `n`
    /// and `J` (and `-dE/dJ` for Dudarev). Defined for `U_eff = 0` too.
    pub per_u_eff: R,
    /// `dE/dJ` at fixed `n` and `U`. For Dudarev this is `-per_u_eff`.
    pub per_j: R,
    /// `E_Hub` of the simplified form (see [`interaction`]).
    pub interaction: R,
    /// `E_dc` of the fully localized limit (see [`double_counting`]).
    pub double_counting: R,
    /// `V^sigma` row-major `p x p`, one buffer per channel handed in.
    pub potentials: Vec<Buffer<Complex<R>>>,
}

impl<R: Real> Evaluation<R> {
    /// `dE/dU` at fixed `n` and `J`.
    pub fn d_energy_d_u(&self) -> R {
        self.per_u_eff
    }
    /// `dE/dJ` at fixed `n` and `U`.
    pub fn d_energy_d_j(&self) -> R {
        self.per_j
    }
}

/// Width `p = 2l + 1` of a shell, raising for `l > MAX_L`.
pub fn shell_size(l: usize) -> Result<usize> {
    if l > MAX_L {
        return Err(invalid(format!(
            "Hubbard shell l = {l} is not supported (l <= {MAX_L})"
        )));
    }
    Ok(2 * l + 1)
}

/// Checks size, finiteness and Hermiticity of `n`; returns `p`.
pub fn validate<R: Real>(l: usize, n: &[Complex<R>]) -> Result<usize> {
    let p = shell_size(l)?;
    if n.len() != p * p {
        return Err(invalid(format!(
            "occupation matrix has {} entries, a shell with l = {l} needs {}",
            n.len(),
            p * p
        )));
    }
    if n.iter()
        .any(|x| !x.re.is_finite_value() || !x.im.is_finite_value())
    {
        return Err(invalid("occupation matrix has a non-finite entry"));
    }
    let scale = n.iter().fold(R::ONE, |m, x| {
        let v = nalgebra::ComplexField::modulus(*x);
        if v > m {
            v
        } else {
            m
        }
    });
    let tolerance = hermitian_tolerance::<R>() * scale;
    for a in 0..p {
        for b in a..p {
            if nalgebra::ComplexField::modulus(n[a * p + b] - n[b * p + a].conj()) > tolerance {
                return Err(invalid(format!(
                    "occupation matrix is not Hermitian at ({a}, {b})"
                )));
            }
        }
    }
    Ok(p)
}

/// [`HERMITIAN_TOLERANCE`] in the scalar `R`: as entered at float64, and never below sixteen
/// roundings of the matrix at float32 (an occupation summed over a mesh of k-points holds the
/// rounding of every term).
pub fn hermitian_tolerance<R: Real>() -> R {
    raised_tolerance::<R>(HERMITIAN_TOLERANCE, 16)
}

/// `(Re Tr n, Re Tr n^2)` of the Hermitian part of `n`.
fn traces<R: Real>(p: usize, n: &[Complex<R>]) -> (R, R) {
    let half = R::constant(0.5);
    let mut trace = R::ZERO;
    let mut square = R::ZERO;
    for a in 0..p {
        trace += n[a * p + a].re;
        for b in 0..p {
            // Tr n^2 = sum_ab n_ab n_ba, taken with the Hermitian part so that
            // E and V are consistent for the n that was handed in.
            let s = n[a * p + b] + n[b * p + a].conj();
            let h = Complex::new(half * s.re, half * s.im);
            square += h.norm_sqr();
        }
    }
    (trace, square)
}

/// Total occupation `Tr n` of a channel.
pub fn trace<R: Real>(l: usize, n: &[Complex<R>]) -> Result<R> {
    let p = validate(l, n)?;
    Ok(traces(p, n).0)
}

/// `E_dc` of the fully localized limit for the total occupations of the two spin
/// channels: `U/2 N(N-1) - J/2 sum_sigma N_sigma (N_sigma - 1)`, `N = N_up + N_dn`.
pub fn double_counting<R: Real>(h: &Hubbard, n_up: R, n_down: R) -> R {
    let (half, one) = (R::constant(0.5), R::ONE);
    let (u, j) = (R::constant(h.u), R::constant(h.j));
    let n = n_up + n_down;
    half * u * n * (n - one) - half * j * (n_up * (n_up - one) + n_down * (n_down - one))
}

/// `E_Hub` of the simplified form, `U/2 N^2 - J/2 sum_sigma N_sigma^2
/// - U_eff/2 sum_sigma Tr n_sigma^2`, so that `E_Hub - E_dc = E_U` exactly.
pub fn interaction<R: Real>(h: &Hubbard, n_up: R, n_down: R, square_up: R, square_down: R) -> R {
    let half = R::constant(0.5);
    let (u, j, u_eff) = (R::constant(h.u), R::constant(h.j), R::constant(h.u_eff()));
    let n = n_up + n_down;
    half * u * n * n
        - half * j * (n_up * n_up + n_down * n_down)
        - half * u_eff * (square_up + square_down)
}

/// Evaluates the correction for one shell. `channels` holds one Hermitian `p x p`
/// matrix per channel of `spin`. The output buffers are reserved from `ctx` before
/// anything is written; on error nothing is kept.
pub fn evaluate<R: Real>(
    ctx: &Context,
    h: &Hubbard,
    l: usize,
    spin: Spin,
    channels: &[&[Complex<R>]],
) -> Result<Evaluation<R>> {
    match h.form {
        Form::Dudarev => evaluate_dudarev(ctx, h, l, spin, channels),
        Form::Liechtenstein | Form::Amf => {
            super::hubbard_liechtenstein::evaluate(ctx, h, l, spin, channels)
        }
    }
}

fn evaluate_dudarev<R: Real>(
    ctx: &Context,
    h: &Hubbard,
    l: usize,
    spin: Spin,
    channels: &[&[Complex<R>]],
) -> Result<Evaluation<R>> {
    if channels.len() != spin.channels() {
        return Err(invalid(format!(
            "{spin:?} Hubbard evaluation needs {} occupation matrices, got {}",
            spin.channels(),
            channels.len()
        )));
    }
    let mut p = 0;
    for n in channels {
        p = validate(l, n)?;
    }
    // Reserve every output before computing any of it.
    let mut potentials = Vec::with_capacity(channels.len());
    for _ in channels {
        potentials.push(ctx.allocate::<Complex<R>>(p * p)?);
    }
    let (zero, scalar_half) = (R::ZERO, R::constant(0.5));
    let mut g = zero;
    let mut totals = [zero; 2];
    let mut squares = [zero; 2];
    let half = Complex::new(scalar_half, zero);
    let u_eff = R::constant(h.u_eff());
    for (c, n) in channels.iter().enumerate() {
        let (trace, square) = traces(p, n);
        g += scalar_half * (trace - square);
        totals[c] = trace;
        squares[c] = square;
        let out = potentials[c].as_mut_slice();
        if !h.is_inert() {
            for a in 0..p {
                for b in 0..p {
                    let s = n[a * p + b] + n[b * p + a].conj();
                    let hermitian = Complex::new(scalar_half * s.re, scalar_half * s.im);
                    let identity = if a == b {
                        half
                    } else {
                        Complex::new(zero, zero)
                    };
                    out[a * p + b] = (identity - hermitian) * u_eff;
                }
            }
        }
    }
    g *= R::constant(spin.multiplicity());
    if spin == Spin::Restricted {
        totals[1] = totals[0];
        squares[1] = squares[0];
    }
    Ok(Evaluation {
        energy: u_eff * g,
        per_u_eff: g,
        per_j: -g,
        interaction: interaction(h, totals[0], totals[1], squares[0], squares[1]),
        double_counting: double_counting(h, totals[0], totals[1]),
        potentials,
    })
}

/// Smallest and largest eigenvalue of the Hermitian `n`. Eigenvalues of an
/// occupation matrix lie in `[0, 1]` for orthonormal projectors; the PAW partial-wave
/// projection only approximates that, so callers gate on a measured range.
pub fn eigenvalue_range(ctx: &Context, l: usize, n: &[C64]) -> Result<(f64, f64)> {
    let p = validate(l, n)?;
    let bytes = 2 * p * 2 * p * size_of::<f64>() * 4;
    let _work = ctx.reserve(bytes)?;
    // [[Re, -Im], [Im, Re]] is real symmetric with the spectrum of n, doubled.
    let embedded = DMatrix::from_fn(2 * p, 2 * p, |i, j| {
        let (a, b) = (i % p, j % p);
        let h = 0.5 * (n[a * p + b] + n[b * p + a].conj());
        match (i / p, j / p) {
            (0, 0) | (1, 1) => h.re,
            (0, 1) => -h.im,
            _ => h.im,
        }
    });
    let eig = SymmetricEigen::try_new(embedded.clone(), 1e-15, 10_000)
        .ok_or_else(|| invalid("occupation matrix eigenproblem did not converge"))?;
    let (eigenvalues, _) =
        mandacaru_math::linalg::verify_symmetric(embedded, eig.eigenvalues, eig.eigenvectors)?;
    let lo = eigenvalues.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = eigenvalues
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    Ok((lo, hi))
}
