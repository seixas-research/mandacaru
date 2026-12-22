//! Linear-response kernel of the Hubbard correction: the numbers that turn a pair of
//! shifted calculations into a response matrix and an interaction matrix.
//!
//! The model sees an engine only through [`Probe`]: given a shift `alpha` on the
//! correlated shells (and spin channels), it returns the shell occupations. The
//! occupation index is `shell * channels + channel`, in the probe's energy unit; the
//! interaction comes back in the same unit.
//!
//! ```text
//! chi0_IJ = dN_I / dalpha_J   Probe::frozen  (potential held at the ground state)
//! chi_IJ  = dN_I / dalpha_J   Probe::scf     (potential re-converged)
//! U       = chi0^-1 - chi^-1  the full matrix over every (shell, channel) pair
//! ```
//!
//! `U` is the shell-projected screened kernel, a definition: it equals a Hubbard-model
//! interaction only when the feedback depends on a shell through its occupation alone
//! (exact in the toy models of `tests/hubbard_response.rs`). Whether a probe holds the
//! Hubbard operator itself frozen in both passes (the engine's definition; its
//! literature comparison is still to be verified) or lets it respond is the probe's choice, not the
//! kernel's. A probe must also keep the electron number fixed in both passes, which means
//! re-finding the chemical potential: a fixed-potential probe passes every finite
//! difference here and breaks the sum rule.
//!
//! Each column is measured at symmetric shifts `+-alpha`, so the constant and every even
//! term cancel in the odd part `(N(+a) - N(-a)) / 2`. The quotient `D(a)` of that part by
//! `a` carries only `a^2, a^4, ...`: [`Fit::Central`] takes the smallest alpha (error
//! `O(a^2)`), [`Fit::Richardson`] eliminates the `a^2` term from the two smallest (error
//! `O(a^4)`). Several alphas give a linearity diagnostic; one alpha is reported as having
//! none.
//!
//! The matrices are inverted whole. Scalar, single-site and sub-block shortcuts are not
//! offered: they are wrong when the shells couple (`tests/hubbard_response.rs` measures by
//! how much).
mod kernel;
mod states;

use super::invalid;
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::{product, Context, Real, Result};
use nalgebra::DMatrix;
use std::mem::size_of;

pub use kernel::{Group, Kernel};
pub use states::{sum_over_states, StateBlock, StateSum, DEGENERATE, NO_SLOPE};

/// Largest condition number of `chi0` or `chi` that is inverted.
pub const CONDITION_LIMIT: f64 = 1e8;
/// Largest drift of the difference quotient across the alphas, relative to the smallest.
pub const NONLINEARITY_LIMIT: f64 = 1e-2;
/// Largest `max|A - A^T| / max|A|` of `chi0` or `chi`.
pub const ASYMMETRY_LIMIT: f64 = 1e-3;

/// Occupations of the correlated shells under a shift. The kernel reads only the difference of
/// the `+alpha` and `-alpha` occupations, so a probe whose occupations are exactly linear in
/// the shift may leave out the constant that does not depend on it.
///
/// The occupations and the shifts are numbers of the scalar `R` of the calculation behind the
/// probe (a shift is the `f64` the caller chose, rounded once): the finite differences, the fits,
/// the inversions and the diagnostics of the kernel are formed in `R`.
pub trait Probe<R: Real = f64> {
    fn shells(&self) -> usize;
    /// Spin channels per shell: 1 (spin-summed or spinor trace) or 2 (collinear).
    fn channels(&self) -> usize;
    /// Occupations with the potential frozen at the ground state, electron number fixed.
    fn frozen(&mut self, shifts: &[R]) -> Result<Vec<R>>;
    /// Occupations after the self-consistent cycle is restarted with the shift, electron
    /// number fixed. A cycle that does not converge is an error, never a number.
    fn scf(&mut self, shifts: &[R]) -> Result<Vec<R>>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Central,
    Richardson,
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Positive shifts, strictly increasing.
    pub alphas: Vec<f64>,
    pub fit: Fit,
    pub condition_limit: f64,
    pub nonlinearity_limit: f64,
    pub asymmetry_limit: f64,
    /// When the correlated shells hold every electron, each column of `chi0` and `chi`
    /// sums to zero. `Some(limit)` refuses a larger column-sum residual. Leave `None`
    /// when other sites hold electrons: the residual is then only reported.
    pub sum_rule_limit: Option<f64>,
}

impl Options {
    /// The fit is a required choice; the limits take their defaults.
    pub fn new(alphas: &[f64], fit: Fit) -> Result<Self> {
        let mut alphas = alphas.to_vec();
        alphas.sort_by(f64::total_cmp);
        let options = Self {
            alphas,
            fit,
            condition_limit: CONDITION_LIMIT,
            nonlinearity_limit: NONLINEARITY_LIMIT,
            asymmetry_limit: ASYMMETRY_LIMIT,
            sum_rule_limit: None,
        };
        options.validate()?;
        Ok(options)
    }
    fn validate(&self) -> Result<()> {
        let a = &self.alphas;
        if a.is_empty() || a.iter().any(|x| !x.is_finite() || *x <= 0.) {
            return Err(invalid("response shifts alpha must be positive and finite"));
        }
        if a.windows(2).any(|w| w[1] <= w[0]) {
            return Err(invalid(
                "response shifts alpha must be distinct and increasing",
            ));
        }
        if self.fit == Fit::Richardson && a.len() < 2 {
            return Err(invalid("a Richardson fit needs at least two shifts alpha"));
        }
        let limits = [
            self.condition_limit,
            self.nonlinearity_limit,
            self.asymmetry_limit,
        ];
        if limits.iter().any(|l| l.is_nan() || *l <= 0.)
            || self.sum_rule_limit.is_some_and(|l| l.is_nan() || l <= 0.)
        {
            return Err(invalid("response limits must be positive"));
        }
        Ok(())
    }
}

/// The measured matrices, over the `shells * channels` pairs in probe order.
#[derive(Clone, Debug)]
pub struct Response<R: Real = f64> {
    pub shells: usize,
    pub channels: usize,
    /// Symmetrized frozen response.
    pub chi0: DMatrix<R>,
    /// Symmetrized self-consistent response.
    pub chi: DMatrix<R>,
    /// `chi0^-1 - chi^-1`.
    pub u: DMatrix<R>,
    /// Relative drift of the difference quotient across the alphas (larger of the two
    /// passes); `None` for a single alpha, which has no linearity control.
    pub nonlinearity: Option<R>,
    /// `max|A - A^T| / max|A|` before symmetrizing (larger of the two).
    pub asymmetry: R,
    /// Largest column-sum residual relative to `max|A|` (larger of the two).
    pub sum_rule: R,
    pub condition_chi0: R,
    pub condition_chi: R,
    /// Number of probe calls.
    pub evaluations: usize,
    limit: f64,
}

impl<R: Real> Response<R> {
    /// The response as the `f64` numbers an outside report holds (Python floats, the Hubbard
    /// parameters of a specification): each entry is an exact number of `R`, widened here and
    /// nowhere inside the measurement.
    pub fn reported(&self) -> Response<f64> {
        let wide = |m: &DMatrix<R>| m.map(|x| x.report());
        Response {
            shells: self.shells,
            channels: self.channels,
            chi0: wide(&self.chi0),
            chi: wide(&self.chi),
            u: wide(&self.u),
            nonlinearity: self.nonlinearity.map(|x| x.report()),
            asymmetry: self.asymmetry.report(),
            sum_rule: self.sum_rule.report(),
            condition_chi0: self.condition_chi0.report(),
            condition_chi: self.condition_chi.report(),
            evaluations: self.evaluations,
            limit: self.limit,
        }
    }
}

/// How a shell column `j` in the linear-response matrix is obtained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColumnSource {
    /// Perturb shell `j` directly (`+-alpha` probes per spin channel).
    Direct,
    /// Map shell `j` from representative shell `rep` already measured via `Direct`.
    /// For each shell index `i`, `rows[i] = (src_shell, flip_spin)` specifies where row `i`
    /// of the new column comes from in the `rep` column(s).
    Mapped {
        rep: usize,
        rows: Vec<(usize, bool)>,
    },
}

#[derive(Clone, Copy)]
enum Pass {
    Frozen,
    Scf,
}

/// The larger of two numbers (`f64::max` for `R`: a NaN loses to a number).
fn larger<R: Real>(a: R, b: R) -> R {
    if b > a || a.partial_cmp(&a).is_none() {
        b
    } else {
        a
    }
}

fn peak<R: Real>(m: &DMatrix<R>) -> R {
    m.iter().fold(R::ZERO, |a, v| larger(a, v.mag()))
}

fn relative<R: Real>(numerator: R, scale: R) -> R {
    if scale > R::ZERO {
        numerator / scale
    } else if numerator > R::ZERO {
        R::constant(f64::INFINITY)
    } else {
        R::ZERO
    }
}

/// `D(a)` for every alpha using symmetry-reduced columns where provided.
fn quotients<R: Real>(
    probe: &mut dyn Probe<R>,
    pass: Pass,
    alphas: &[f64],
    shells: usize,
    channels: usize,
    sources: &[ColumnSource],
    calls: &mut usize,
) -> Result<Vec<DMatrix<R>>> {
    let n = shells * channels;
    let mut out = Vec::with_capacity(alphas.len());
    for &alpha in alphas {
        // The shift is the caller's number, rounded once; the quotient divides by twice it.
        let alpha = R::constant(alpha);
        let mut d = DMatrix::<R>::zeros(n, n);
        let mut computed = vec![false; shells];
        for (shell_j, source) in sources.iter().enumerate() {
            let ColumnSource::Direct = source else {
                continue;
            };
            for ch in 0..channels {
                let j = shell_j * channels + ch;
                let mut shifts = vec![R::ZERO; n];
                let mut columns = Vec::with_capacity(2);
                for sign in [R::ONE, -R::ONE] {
                    shifts[j] = sign * alpha;
                    let occupations = match pass {
                        Pass::Frozen => probe.frozen(&shifts)?,
                        Pass::Scf => probe.scf(&shifts)?,
                    };
                    *calls += 1;
                    if occupations.len() != n {
                        return Err(invalid(format!(
                            "the probe returned {} occupations for {n} shell-channel pairs",
                            occupations.len()
                        )));
                    }
                    if occupations.iter().any(|x| !x.is_finite_value()) {
                        return Err(invalid("the probe returned a non-finite occupation"));
                    }
                    columns.push(occupations);
                }
                for i in 0..n {
                    d[(i, j)] = (columns[0][i] - columns[1][i]) / (R::constant(2.) * alpha);
                }
            }
            computed[shell_j] = true;
        }
        for (shell_j, source) in sources.iter().enumerate() {
            let ColumnSource::Mapped { rep, rows } = source else {
                continue;
            };
            if *rep >= shells || !computed[*rep] || rows.len() != shells {
                return Err(invalid(
                    "symmetry-reduced response column references an uncomputed or invalid representative",
                ));
            }
            let self_flip = rows[shell_j].1;
            for ch in 0..channels {
                let dst_col = shell_j * channels + ch;
                let src_ch = if self_flip && channels == 2 {
                    1 - ch
                } else {
                    ch
                };
                let src_col = rep * channels + src_ch;
                for (dst_row_shell, &(src_row_shell, flip_row)) in rows.iter().enumerate() {
                    for row_ch in 0..channels {
                        let dst_row = dst_row_shell * channels + row_ch;
                        let src_row_ch = if flip_row && channels == 2 {
                            1 - row_ch
                        } else {
                            row_ch
                        };
                        d[(dst_row, dst_col)] = d[(src_row_shell * channels + src_row_ch, src_col)];
                    }
                }
            }
        }
        out.push(d);
    }
    Ok(out)
}

fn estimate<R: Real>(fit: Fit, alphas: &[f64], q: &[DMatrix<R>]) -> DMatrix<R> {
    match fit {
        Fit::Central => q[0].clone(),
        Fit::Richardson => {
            // The ratio of the two shifts is the caller's geometry: formed once, rounded once.
            let r2 = R::constant((alphas[1] / alphas[0]).powi(2));
            (&q[0] * r2 - &q[1]) / (r2 - R::ONE)
        }
    }
}

fn drift<R: Real>(q: &[DMatrix<R>]) -> Option<R> {
    let (first, last) = (q.first()?, q.last()?);
    (q.len() > 1).then(|| relative(peak(&(last - first)), peak(first)))
}

fn asymmetry<R: Real>(a: &DMatrix<R>) -> R {
    relative(peak(&(a - a.transpose())), peak(a))
}

fn column_sums<R: Real>(a: &DMatrix<R>) -> R {
    let worst = (0..a.ncols())
        .map(|j| a.column(j).iter().fold(R::ZERO, |s, v| s + *v).mag())
        .fold(R::ZERO, larger);
    relative(worst, peak(a))
}

/// An inverse that knows when it should not exist.
pub struct Inverse<R: Real = f64> {
    pub matrix: DMatrix<R>,
    pub condition: R,
    /// Largest eigenvalue (negative for a negative definite matrix).
    pub largest: R,
}

/// Inverse of a symmetric matrix through its eigendecomposition. Refuses a zero or an
/// ill-conditioned spectrum (`max|l| / min|l|` above `limit`), naming the condition
/// number; `hint` is appended to that message.
pub fn checked_inverse<R: Real>(
    matrix: &DMatrix<R>,
    limit: f64,
    name: &str,
    hint: &str,
) -> Result<Inverse<R>> {
    let (values, vectors) = real_eigen(matrix.clone())?;
    let high = values.iter().fold(R::ZERO, |m, v| larger(m, v.mag()));
    let low = values.iter().fold(R::constant(f64::INFINITY), |m, v| {
        if v.mag() < m {
            v.mag()
        } else {
            m
        }
    });
    let condition = if low > R::ZERO {
        high / low
    } else {
        R::constant(f64::INFINITY)
    };
    if low == R::ZERO || high == R::ZERO || !(condition <= R::constant(limit)) {
        return Err(invalid(format!(
            "{name} is singular or ill conditioned: condition number {:.3e} exceeds {limit:e}{hint}",
            condition.report()
        )));
    }
    let diagonal = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
        values.len(),
        values.iter().map(|v| R::ONE / *v),
    ));
    Ok(Inverse {
        matrix: &vectors * diagonal * vectors.transpose(),
        condition,
        largest: values[values.len() - 1],
    })
}

/// Measures `chi0`, `chi` and `U` with `probe`. The matrices are reserved from `ctx`
/// before the first probe call.
pub fn measure<R: Real>(
    ctx: &Context,
    probe: &mut dyn Probe<R>,
    options: &Options,
) -> Result<Response<R>> {
    let sources = vec![ColumnSource::Direct; probe.shells()];
    measure_with_symmetry(ctx, probe, options, &sources)
}

/// Measures `chi0`, `chi` and `U` with symmetry-reduced perturbation columns (`sources`).
pub fn measure_with_symmetry<R: Real>(
    ctx: &Context,
    probe: &mut dyn Probe<R>,
    options: &Options,
    sources: &[ColumnSource],
) -> Result<Response<R>> {
    options.validate()?;
    let (shells, channels) = (probe.shells(), probe.channels());
    if shells == 0 || !(1..=2).contains(&channels) {
        return Err(invalid(format!(
            "a response needs at least one shell and one or two spin channels, got {shells} and {channels}"
        )));
    }
    if sources.len() != shells {
        return Err(invalid(format!(
            "symmetry column map length {} does not match {shells} shells",
            sources.len()
        )));
    }
    let n = shells * channels;
    let copies = 2 * options.alphas.len() + 14;
    let _reservation = ctx.reserve(product(&[n, n, size_of::<R>(), copies])?)?;
    let mut calls = 0;
    let q0 = quotients(
        probe,
        Pass::Frozen,
        &options.alphas,
        shells,
        channels,
        sources,
        &mut calls,
    )?;
    let q = quotients(
        probe,
        Pass::Scf,
        &options.alphas,
        shells,
        channels,
        sources,
        &mut calls,
    )?;
    let nonlinearity = match (drift(&q0), drift(&q)) {
        (Some(a), Some(b)) => Some(a.max(b)),
        _ => None,
    };
    if let Some(x) = nonlinearity.filter(|x| !(*x <= R::constant(options.nonlinearity_limit))) {
        return Err(invalid(format!(
            "the response is not linear in the shifts: nonlinearity {:.3e} exceeds {:e}; use smaller alphas",
            x.report(),
            options.nonlinearity_limit
        )));
    }
    let (raw0, raw) = (
        estimate(options.fit, &options.alphas, &q0),
        estimate(options.fit, &options.alphas, &q),
    );
    let skew = larger(asymmetry(&raw0), asymmetry(&raw));
    if !(skew <= R::constant(options.asymmetry_limit)) {
        return Err(invalid(format!(
            "the response is asymmetric: max|A - A^T| / max|A| = {:.3e} exceeds {:e}",
            skew.report(),
            options.asymmetry_limit
        )));
    }
    let half = R::constant(0.5);
    let symmetrize = |a: &DMatrix<R>| (a + a.transpose()) * half;
    let (chi0, chi) = (symmetrize(&raw0), symmetrize(&raw));
    let sum_rule = larger(column_sums(&chi0), column_sums(&chi));
    if let Some(limit) = options
        .sum_rule_limit
        .filter(|l| !(sum_rule <= R::constant(*l)))
    {
        return Err(invalid(format!(
            "the fixed-N sum rule fails: column sums are {:.3e} of the largest entry, more than {limit:e}; the probe does not conserve the electron number",
            sum_rule.report()
        )));
    }
    let hint = if sum_rule < R::constant(1e-6) {
        "; the columns sum to zero (fixed-N sum rule): every electron-holding site is correlated, so U is undefined"
    } else {
        ""
    };
    let inverse0 = checked_inverse(&chi0, options.condition_limit, "chi0", hint)?;
    if inverse0.largest >= R::ZERO {
        return Err(invalid(format!(
            "chi0 is not negative definite (largest eigenvalue {:.3e}): occupations must fall as the shift rises",
            inverse0.largest.report()
        )));
    }
    let inverse = checked_inverse(&chi, options.condition_limit, "chi", hint)?;
    let u = &inverse0.matrix - &inverse.matrix;
    Ok(Response {
        shells,
        channels,
        u: symmetrize(&u),
        chi0,
        chi,
        nonlinearity,
        asymmetry: skew,
        sum_rule,
        condition_chi0: inverse0.condition,
        condition_chi: inverse.condition,
        evaluations: calls,
        limit: options.condition_limit,
    })
}
