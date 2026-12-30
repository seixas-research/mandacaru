//! Unitary propagation of orbitals under a state-dependent Hermitian matrix.
//!
//! The equation is `i dC/dt = F(t, D) C` per channel, with `D = C f C^dagger` the channel's
//! density matrix in an orthonormal frame and `F` Hermitian. Nothing here knows what `F` is: a
//! [`FockMap`] returns it, with the energy, for the densities of every channel at a time. Every
//! half-step is the exact exponential `exp(-i tau F) = Y exp(-i tau e) Y^dagger` of the Hermitized
//! matrix ([`evolve`]), so the orbitals stay orthonormal to round-off at any step, and a constant
//! `F` is propagated exactly at any step. That is **not** unconditional stability: `F` depends on
//! the propagated state, and the self-consistent map can amplify the error. The step must be
//! chosen against the basis width `W = e_max - e_min` of `F`, which every step reports.
//!
//! Three schemes, with `F_n = F(t_n, D_n)` and `tau = dt / 2`:
//!
//! - [`Scheme::Midpoint`]: `C_{n+1} = exp(-i dt (3 F_n - F_{n-1}) / 2) C_n`; one build.
//! - [`Scheme::Aetrs`]: `C_{n+1} = exp(-i tau (2 F_n - F_{n-1})) exp(-i tau F_n) C_n`; one build.
//! - [`Scheme::Etrs`]: `C_{n+1} = exp(-i tau F_{n+1}) exp(-i tau F_n) C_n` with `F_{n+1}` built at
//!   the corrected state until the density changes by less than the corrector tolerance; a build
//!   per corrector iteration. Converged, the step is time-reversal symmetric.
//!
//! (Enforced time-reversal symmetry and its approximation: Castro, Marques and Rubio,
//! J. Chem. Phys. 121, 3425 (2004).) The step that has no `F_{n-1}` (the first one, and the first
//! one after [`Propagator::reverse`]) is an ETRS step with one corrector iteration, so every
//! scheme is second order from the first step.
//!
//! Every build happens at the end of a step, at the new state: `F_{n+1}` is never extrapolated
//! into the history. The steps follow one another in a fixed order; inside a step the exponentials
//! of the channels run on lanes (one serial computation per channel, the results read in channel
//! order) and the step's first matrix is diagonalized once for all of its exponentials, so the
//! trajectory depends only on the map's values, never on the processor count.
//!
//! The orbitals, the matrices and the occupations are `R` (`f64` or `f32`); the controls of
//! [`Options`] and the reports of [`Step`] and [`Trace`] are `f64`, as entered and as read. A
//! tolerance of the run is the one entered, never below a few units of the rounding of `R`
//! ([`raised_tolerance`]): the value as entered at float64.
use super::{invalid, linalg::eigen};
use crate::{raised_tolerance, Context, Real, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The units of the rounding of `R` below which the largest `abs(C^dagger C - 1)` is never set:
/// `NORM_UNITS` for the orbitals the run starts from, and `NORM_UNITS_PER_STEP` more for every step
/// taken, because each unitary step adds its rounding to the orthonormality of the orbitals.
/// Measured at float32 (H2, 10 steps): 66 units, 6.6 per step; the allowance is 2.4 times that.
const NORM_UNITS: u32 = 64;
const NORM_UNITS_PER_STEP: u32 = 16;

/// The bound on `abs(C^dagger C - 1)` after `steps` steps: the one entered, never below the
/// rounding the steps leave (the value as entered at float64, whose rounding unit is zero).
fn norm_bound<R: Real>(entered: f64, steps: usize) -> R {
    let steps = u32::try_from(steps).unwrap_or(u32::MAX);
    raised_tolerance::<R>(
        entered,
        NORM_UNITS.saturating_add(NORM_UNITS_PER_STEP.saturating_mul(steps)),
    )
}
/// The same for the density change that ends the ETRS corrector.
const CORRECTOR_UNITS: u32 = 16;
/// The same for the anti-Hermitian part of a matrix the map returns.
const HERMITIAN_UNITS: u32 = 64;

/// The stepping rule of a [`Propagator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Exponential midpoint with the linearly extrapolated midpoint matrix.
    Midpoint,
    /// Approximate enforced time-reversal symmetry: ETRS with an extrapolated `F_{n+1}`.
    Aetrs,
    /// Enforced time-reversal symmetry with a self-consistent `F_{n+1}`.
    Etrs,
}
impl Scheme {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "midpoint" => Ok(Self::Midpoint),
            "aetrs" => Ok(Self::Aetrs),
            "etrs" => Ok(Self::Etrs),
            _ => Err(invalid(format!(
                "unknown propagator {name:?}; expected 'aetrs', 'etrs' or 'midpoint'"
            ))),
        }
    }
    /// The largest `dt W` (`W = e_max - e_min` of the matrix) a run of this scheme takes: 4 for
    /// ETRS, 1 for AETRS and the midpoint. Measured on an interacting many-level model and on
    /// water: past 1 the extrapolated schemes lose 4e-2 kick energies on water and diverge from
    /// 2 to 8; ETRS stays within 1e-1 to 4.
    pub fn step_width_bound(self) -> f64 {
        match self {
            Self::Etrs => 4.,
            Self::Aetrs | Self::Midpoint => 1.,
        }
    }
    /// Why a step of `time_step` (atomic units) is too long for a matrix of width `width`
    /// (Hartree): `None` within [`Self::step_width_bound`]. A molecule refuses such a step with
    /// this text; a crystal, which always ran it, warns with it.
    pub fn step_warning(self, time_step: f64, width: f64) -> Option<String> {
        let limit = self.step_width_bound();
        (time_step * width > limit).then(|| {
            format!(
                "time_step = {} atomic units gives dt W = {:.3} with the basis width W = {width:.3} Hartree, \
                 above the stability bound {limit} of propagator='{}'; lower time_step",
                time_step,
                time_step * width,
                self.name()
            )
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Midpoint => "midpoint",
            Self::Aetrs => "aetrs",
            Self::Etrs => "etrs",
        }
    }
}

/// What a [`FockMap`] returns: one Hermitian matrix per channel, in the orthonormal frame of the
/// orbitals, and the energy of the state.
#[derive(Clone, Debug)]
pub struct Evaluation<R: Real = f64> {
    pub matrices: Vec<Matrix<R>>,
    pub energy: R,
}

/// The state-dependent Hermitian matrix of the equation of motion.
pub trait FockMap<R: Real = f64> {
    /// The matrices and the energy at `time` for the channel densities `D = C f C^dagger`.
    fn evaluate(&mut self, time: f64, densities: &[Matrix<R>]) -> Result<Evaluation<R>>;
}

/// The controls of a [`Propagator`].
#[derive(Clone, Debug)]
pub struct Options {
    pub scheme: Scheme,
    /// The time step; negative runs backward.
    pub time_step: f64,
    /// The largest change of any density element that ends the ETRS corrector.
    pub corrector_tolerance: f64,
    /// The largest number of ETRS corrector iterations in a step.
    pub max_corrector_iterations: usize,
    /// The largest `abs(C^dagger C - 1)` a step may leave.
    pub max_norm_error: f64,
    /// The largest anti-Hermitian part of a returned matrix, relative to its largest element
    /// (at least 1); it is removed before the exponential.
    pub hermitian_tolerance: f64,
}
impl Options {
    pub fn new(scheme: Scheme, time_step: f64) -> Self {
        Self {
            scheme,
            time_step,
            corrector_tolerance: 1e-10,
            max_corrector_iterations: 8,
            max_norm_error: 1e-8,
            hermitian_tolerance: 1e-10,
        }
    }
    fn validate(&self) -> Result<()> {
        if !self.time_step.is_finite() || self.time_step == 0. {
            return Err(invalid("the time step must be finite and nonzero"));
        }
        if !(self.corrector_tolerance.is_finite() && self.corrector_tolerance > 0.)
            || self.max_corrector_iterations == 0
            || !(self.max_norm_error.is_finite() && self.max_norm_error > 0.)
            || !(self.hermitian_tolerance.is_finite() && self.hermitian_tolerance >= 0.)
        {
            return Err(invalid(
                "the corrector tolerance, norm bound and Hermitian tolerance must be positive \
                 and finite, with at least one corrector iteration",
            ));
        }
        Ok(())
    }
}

/// The orbitals of one channel: `m x n` columns, orthonormal, with their occupations.
#[derive(Clone, Debug)]
pub struct Channel<R: Real = f64> {
    pub orbitals: Matrix<R>,
    pub occupations: Vec<R>,
}
impl<R: Real> Channel<R> {
    /// `D = C f C^dagger`.
    pub fn density(&self) -> Matrix<R> {
        let mut weighted = self.orbitals.clone();
        for (j, &f) in self.occupations.iter().enumerate() {
            weighted.column_mut(j).scale_mut(f);
        }
        &weighted * self.orbitals.adjoint()
    }
    /// `max abs(C^dagger C - 1)`.
    pub fn norm_error(&self) -> R {
        let overlap = self.orbitals.adjoint() * &self.orbitals;
        let n = overlap.nrows();
        let mut worst = R::ZERO;
        for j in 0..n {
            for i in 0..n {
                let target = if i == j { R::ONE } else { R::ZERO };
                let d = overlap[(i, j)] - target;
                let value = d.re.hyp(d.im);
                if value > worst {
                    worst = value;
                }
            }
        }
        worst
    }
}

/// The record of one step.
#[derive(Clone, Debug)]
pub struct Step {
    /// The time at the end of the step.
    pub time: f64,
    /// The energy the map returned at the new state.
    pub energy: f64,
    /// `max abs(C^dagger C - 1)` over the channels after the step.
    pub norm_error: f64,
    /// The largest basis width `e_max - e_min` of the matrices exponentiated in the step.
    pub width: f64,
    /// The map evaluations of the step.
    pub builds: usize,
    /// The ETRS corrector iterations (0 for a one-build step).
    pub corrector_iterations: usize,
    /// The last density change of the corrector (0 for a one-build step).
    pub corrector_change: f64,
    /// Whether the corrector reached its tolerance (true for a one-build step).
    pub converged: bool,
}

/// The Hermitian part `(H + H^dagger) / 2`, refused when the anti-Hermitian part exceeds
/// `tolerance` times the largest element (at least 1).
pub fn hermitian_part<R: Real>(matrix: &Matrix<R>, tolerance: f64) -> Result<Matrix<R>> {
    let n = matrix.nrows();
    if matrix.ncols() != n {
        return Err(invalid("a Hermitian matrix must be square"));
    }
    let mut scale = R::ONE;
    let mut defect = R::ZERO;
    for j in 0..n {
        for i in 0..n {
            let value = matrix[(i, j)];
            if !value.re.is_finite_value() || !value.im.is_finite_value() {
                return Err(invalid("nonfinite matrix in the equation of motion"));
            }
            let size = value.re.hyp(value.im);
            if size > scale {
                scale = size;
            }
            let gap = value - matrix[(j, i)].conj();
            let gap = gap.re.hyp(gap.im);
            if gap > defect {
                defect = gap;
            }
        }
    }
    if defect.report() > tolerance * scale.report() {
        return Err(invalid(format!(
            "the matrix of the equation of motion is not Hermitian: anti-Hermitian part {:.3e} \
             against a largest element {:.3e}",
            defect.report(),
            scale.report()
        )));
    }
    let mut out = (matrix + matrix.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
    for i in 0..n {
        out[(i, i)].im = R::ZERO;
    }
    Ok(out)
}

/// The eigendecomposition of a Hermitian matrix (already Hermitized): what every exponential of
/// it needs, taken once for as many durations and blocks as a step asks.
struct Spectrum<R: Real> {
    values: Vec<R>,
    vectors: Matrix<R>,
}

impl<R: Real> Spectrum<R> {
    fn of(hamiltonian: &Matrix<R>) -> Result<Self> {
        let (values, vectors) = eigen(hamiltonian.clone())?;
        Ok(Self { values, vectors })
    }

    /// The width `e_max - e_min` of the matrix.
    fn width(&self) -> R {
        match (self.values.first(), self.values.last()) {
            (Some(low), Some(high)) => *high - *low,
            _ => R::ZERO,
        }
    }

    /// `exp(-i duration H) block`; exact for any `duration`.
    fn evolve(&self, duration: f64, block: &Matrix<R>) -> Result<Matrix<R>> {
        if block.nrows() != self.vectors.nrows() {
            return Err(invalid(
                "the orbitals and the matrix have different dimensions",
            ));
        }
        let duration = R::constant(duration);
        let mut projected = self.vectors.adjoint() * block;
        for (i, &e) in self.values.iter().enumerate() {
            let (sin, cos) = (-duration * e).sin_cos();
            let phase = Complex::new(cos, sin);
            for j in 0..projected.ncols() {
                projected[(i, j)] *= phase;
            }
        }
        Ok(&self.vectors * projected)
    }
}

/// `exp(-i duration H) block` for a Hermitian `H` (already Hermitized), and the width
/// `e_max - e_min` of `H`. One eigendecomposition; exact for any `duration`.
pub fn evolve<R: Real>(
    hamiltonian: &Matrix<R>,
    duration: f64,
    block: &Matrix<R>,
) -> Result<(Matrix<R>, f64)> {
    if block.nrows() != hamiltonian.nrows() {
        return Err(invalid(
            "the orbitals and the matrix have different dimensions",
        ));
    }
    let spectrum = Spectrum::of(hamiltonian)?;
    Ok((spectrum.evolve(duration, block)?, spectrum.width().report()))
}

/// Propagates the channels of a state under a [`FockMap`].
pub struct Propagator<M: FockMap<R>, R: Real = f64> {
    map: M,
    options: Options,
    channels: Vec<Channel<R>>,
    time: f64,
    steps: usize,
    builds: usize,
    energy: R,
    current: Vec<Matrix<R>>,
    previous: Option<Vec<Matrix<R>>>,
    _workspace: Reservation,
    context: Context,
}

impl<M: FockMap<R>, R: Real> Propagator<M, R> {
    /// Starts at `time` from `channels` (orthonormal columns, one occupation per column) and builds
    /// the matrices of the initial state.
    pub fn new(
        ctx: &Context,
        mut map: M,
        channels: Vec<Channel<R>>,
        time: f64,
        options: Options,
    ) -> Result<Self> {
        options.validate()?;
        if channels.is_empty() || !time.is_finite() {
            return Err(invalid(
                "a propagation needs at least one channel and a finite start",
            ));
        }
        let norm_limit = norm_bound::<R>(options.max_norm_error, 0);
        let mut bytes = 0usize;
        for channel in &channels {
            let (m, n) = channel.orbitals.shape();
            // An empty channel (the minority spin of a one-electron state) has no columns.
            if m == 0 || n > m || channel.occupations.len() != n {
                return Err(invalid(
                    "each channel needs m x n orbitals with n <= m and one occupation per column",
                ));
            }
            if channel
                .occupations
                .iter()
                .any(|f| !f.is_finite_value() || *f < R::ZERO)
            {
                return Err(invalid("occupations must be finite and nonnegative"));
            }
            if channel
                .orbitals
                .iter()
                .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
            {
                return Err(invalid("nonfinite orbitals"));
            }
            let norm = channel.norm_error();
            if norm > norm_limit {
                return Err(invalid(format!(
                    "the initial orbitals are not orthonormal: max |C^dagger C - 1| = {:.3e}",
                    norm.report()
                )));
            }
            // The two stored matrices, the density, three exponential workspaces (the matrix and
            // its eigenvectors, and the eigenvectors of the step's first matrix, which the step
            // keeps for its corrector) and two copies of the orbitals (the step and the corrector).
            let per = crate::product(&[m, m, 6])?
                .checked_add(crate::product(&[m, n, 2])?)
                .ok_or(crate::Error::Overflow)?;
            bytes = bytes
                .checked_add(crate::product(&[per, std::mem::size_of::<Complex<R>>()])?)
                .ok_or(crate::Error::Overflow)?;
        }
        let workspace = ctx.reserve(bytes)?;
        let densities: Vec<_> = channels.iter().map(Channel::density).collect();
        let evaluation = map.evaluate(time, &densities)?;
        let current = Self::checked(
            &channels,
            evaluation.matrices,
            Self::hermitian_limit(&options),
        )?;
        if !evaluation.energy.is_finite_value() {
            return Err(invalid("the map returned a nonfinite energy"));
        }
        Ok(Self {
            map,
            options,
            channels,
            time,
            steps: 0,
            builds: 1,
            energy: evaluation.energy,
            current,
            previous: None,
            _workspace: workspace,
            context: ctx.clone(),
        })
    }

    /// The anti-Hermitian part a returned matrix may carry, relative to its largest element: the
    /// one entered, never below a few units of the rounding of `R`.
    fn hermitian_limit(options: &Options) -> f64 {
        raised_tolerance::<R>(options.hermitian_tolerance, HERMITIAN_UNITS).report()
    }

    fn checked(
        channels: &[Channel<R>],
        matrices: Vec<Matrix<R>>,
        tolerance: f64,
    ) -> Result<Vec<Matrix<R>>> {
        if matrices.len() != channels.len() {
            return Err(invalid(
                "the map returned a matrix count unlike the channel count",
            ));
        }
        matrices
            .iter()
            .zip(channels)
            .map(|(matrix, channel)| {
                if matrix.nrows() != channel.orbitals.nrows() {
                    return Err(invalid("the map returned a matrix of the wrong dimension"));
                }
                hermitian_part(matrix, tolerance)
            })
            .collect()
    }

    fn build(&mut self, time: f64, channels: &[Channel<R>]) -> Result<(Vec<Matrix<R>>, R)> {
        let densities: Vec<_> = channels.iter().map(Channel::density).collect();
        let evaluation = self.map.evaluate(time, &densities)?;
        self.builds += 1;
        if !evaluation.energy.is_finite_value() {
            return Err(invalid("the map returned a nonfinite energy"));
        }
        let matrices = Self::checked(
            channels,
            evaluation.matrices,
            Self::hermitian_limit(&self.options),
        )?;
        Ok((matrices, evaluation.energy))
    }

    /// The spectrum of every channel's matrix, for the exponentials of a step that take the same
    /// matrix more than once (the ETRS corrector does, with its first matrix). The channels are
    /// independent, so each is one serial eigendecomposition on a lane
    /// ([`Context::map_independent`]), whose workspace [`Propagator::new`] holds.
    fn spectra(&self, matrices: &[Matrix<R>]) -> Result<Vec<Spectrum<R>>> {
        let _stage = self.context.stage("real-time propagator");
        self.context
            .map_independent(matrices.len(), |s| Spectrum::of(&matrices[s]))
    }

    /// Each channel advanced by `exp(-i tau second) exp(-i tau first)` (or one exponential when
    /// `second` is `None`, with `tau` the whole duration), `first` given by its spectra. The
    /// channels are independent, so each is one serial computation on a lane: the orbitals and
    /// the widths do not depend on the lane count or on the lane that ran a channel, and the
    /// workspace of every channel is already held ([`Propagator::new`]), so no lane takes memory
    /// the propagator did not reserve.
    fn apply(
        &self,
        first: &[Spectrum<R>],
        second: Option<&[Matrix<R>]>,
        tau: f64,
        width: &mut f64,
    ) -> Result<Vec<Channel<R>>> {
        let _stage = self.context.stage("real-time propagator");
        let channels = &self.channels;
        let evolved = self.context.map_independent(channels.len(), |s| {
            let channel = &channels[s];
            let mut orbitals = first[s].evolve(tau, &channel.orbitals)?;
            let mut widest = first[s].width().report();
            if let Some(second) = second {
                let spectrum = Spectrum::of(&second[s])?;
                orbitals = spectrum.evolve(tau, &orbitals)?;
                widest = widest.max(spectrum.width().report());
            }
            Ok((
                Channel {
                    orbitals,
                    occupations: channel.occupations.clone(),
                },
                widest,
            ))
        })?;
        let mut out = Vec::with_capacity(evolved.len());
        for (channel, widest) in evolved {
            *width = width.max(widest);
            out.push(channel);
        }
        Ok(out)
    }

    fn combine(a: &[Matrix<R>], wa: f64, b: &[Matrix<R>], wb: f64) -> Vec<Matrix<R>> {
        let (wa, wb) = (
            Complex::new(R::constant(wa), R::ZERO),
            Complex::new(R::constant(wb), R::ZERO),
        );
        a.iter().zip(b).map(|(a, b)| a * wa + b * wb).collect()
    }

    fn density_change(a: &[Channel<R>], b: &[Channel<R>]) -> R {
        let mut worst = R::ZERO;
        for (a, b) in a.iter().zip(b) {
            for v in (a.density() - b.density()).iter() {
                let value = v.re.hyp(v.im);
                if value > worst {
                    worst = value;
                }
            }
        }
        worst
    }

    /// One step, recorded; a corrector that misses its tolerance is reported in
    /// [`Step::converged`] and its last iterate is kept. [`Propagator::step`] refuses it instead.
    pub fn advance(&mut self) -> Result<Step> {
        // The step's own work: the matrix combinations, the densities and their changes, the
        // orthonormality check; the exponentials and the map's builds are stages inside it.
        let _stage = self.context.stage("real-time state");
        let dt = self.options.time_step;
        let tau = 0.5 * dt;
        let next_time = self.time + dt;
        let builds_before = self.builds;
        let corrector_limit =
            raised_tolerance::<R>(self.options.corrector_tolerance, CORRECTOR_UNITS);
        let norm_limit = norm_bound::<R>(self.options.max_norm_error, self.steps + 1);
        let mut width = 0f64;
        let current = self.current.clone();
        let previous = self.previous.clone();
        let (corrected, matrices, energy, iterations, change, converged) =
            match (self.options.scheme, previous.as_ref()) {
                (Scheme::Midpoint, Some(previous)) => {
                    let middle = Self::combine(&current, 1.5, previous, -0.5);
                    let channels = self.apply(&self.spectra(&middle)?, None, dt, &mut width)?;
                    let (matrices, energy) = self.build(next_time, &channels)?;
                    (channels, matrices, energy, 0, R::ZERO, true)
                }
                (Scheme::Aetrs, Some(previous)) => {
                    let predicted = Self::combine(&current, 2., previous, -1.);
                    let first = self.spectra(&current)?;
                    let channels = self.apply(&first, Some(&predicted), tau, &mut width)?;
                    let (matrices, energy) = self.build(next_time, &channels)?;
                    (channels, matrices, energy, 0, R::ZERO, true)
                }
                (scheme, previous) => {
                    // ETRS, or the start of any scheme: predict with the extrapolated (or the
                    // current) matrix, then correct.
                    let predicted = match previous {
                        Some(previous) => Self::combine(&current, 2., previous, -1.),
                        None => current.clone(),
                    };
                    // The step's first matrix is exponentiated in the predictor and again in every
                    // corrector iteration: it is diagonalized once.
                    let first = self.spectra(&current)?;
                    let mut channels = self.apply(&first, Some(&predicted), tau, &mut width)?;
                    let (mut matrices, mut energy) = self.build(next_time, &channels)?;
                    let limit = if scheme == Scheme::Etrs {
                        self.options.max_corrector_iterations
                    } else {
                        1
                    };
                    let mut iterations = 0;
                    let mut change = R::constant(f64::INFINITY);
                    while iterations < limit {
                        let next = match scheme {
                            Scheme::Midpoint if previous.is_none() => {
                                let middle = Self::combine(&current, 0.5, &matrices, 0.5);
                                self.apply(&self.spectra(&middle)?, None, dt, &mut width)?
                            }
                            _ => self.apply(&first, Some(&matrices), tau, &mut width)?,
                        };
                        iterations += 1;
                        change = Self::density_change(&next, &channels);
                        channels = next;
                        (matrices, energy) = self.build(next_time, &channels)?;
                        if change < corrector_limit {
                            break;
                        }
                    }
                    let converged = scheme != Scheme::Etrs || change < corrector_limit;
                    (channels, matrices, energy, iterations, change, converged)
                }
            };
        let norm_error = corrected
            .iter()
            .map(Channel::norm_error)
            .fold(R::ZERO, |worst, e| if e > worst { e } else { worst });
        if norm_error > norm_limit {
            return Err(crate::Error::Kernel(format!(
                "the orbitals lost orthonormality: max |C^dagger C - 1| = {:.3e} after \
                 step {} (bound {:.1e})",
                norm_error.report(),
                self.steps + 1,
                norm_limit.report()
            )));
        }
        self.channels = corrected;
        self.previous = Some(std::mem::replace(&mut self.current, matrices));
        self.time = next_time;
        self.steps += 1;
        self.energy = energy;
        Ok(Step {
            time: next_time,
            energy: energy.report(),
            norm_error: norm_error.report(),
            width,
            builds: self.builds - builds_before,
            corrector_iterations: iterations,
            corrector_change: if iterations == 0 { 0. } else { change.report() },
            converged,
        })
    }

    /// One step; an ETRS corrector that misses its tolerance raises, naming the option.
    pub fn step(&mut self) -> Result<Step> {
        let step = self.advance()?;
        if !step.converged {
            return Err(crate::Error::Kernel(format!(
                "the ETRS corrector did not reach corrector_tolerance = {:.1e} in {} iterations at \
                 t = {} (last density change {:.3e}); lower time_step or raise the tolerance",
                raised_tolerance::<R>(self.options.corrector_tolerance, CORRECTOR_UNITS).report(),
                step.corrector_iterations,
                step.time,
                step.corrector_change
            )));
        }
        Ok(step)
    }

    /// Runs backward from here: the step changes sign and the history restarts.
    pub fn reverse(&mut self) {
        self.options.time_step = -self.options.time_step;
        self.previous = None;
    }

    pub fn channels(&self) -> &[Channel<R>] {
        &self.channels
    }
    pub fn densities(&self) -> Vec<Matrix<R>> {
        self.channels.iter().map(Channel::density).collect()
    }
    /// The matrices at the current state.
    pub fn matrices(&self) -> &[Matrix<R>] {
        &self.current
    }
    pub fn time(&self) -> f64 {
        self.time
    }
    /// The energy at the current state, as an `f64` report.
    pub fn energy(&self) -> f64 {
        self.energy.report()
    }
    pub fn steps(&self) -> usize {
        self.steps
    }
    /// Map evaluations so far, the initial one included.
    pub fn builds(&self) -> usize {
        self.builds
    }
    pub fn options(&self) -> &Options {
        &self.options
    }
    pub fn map(&self) -> &M {
        &self.map
    }
}

/// The trace of a propagation run by [`drive`]: one entry per time, the first at the start.
pub struct Trace<O> {
    pub times: Vec<f64>,
    /// The caller's observable at each time (a dipole, a current).
    pub observed: Vec<O>,
    pub energy: Vec<f64>,
    pub norm_error: Vec<f64>,
    /// The energy after the kick less the ground state's.
    pub kick_energy: f64,
    /// The largest `abs(E(t) - E(0)) / kick_energy` seen (0 when unchecked).
    pub energy_drift: f64,
    pub largest_width: f64,
    pub worst_norm_error: f64,
    pub corrector_iterations: usize,
}

/// The energy (Hartree) a run of `precision` resolves at the total energy `energy`: 16 units of
/// the rounding of its arithmetic per unit of `|energy|` at float32, none at float64. A drift of
/// the energy below it is rounding, not a defect of the propagation.
pub fn energy_resolution(precision: crate::storage::Precision, energy: f64) -> f64 {
    match precision {
        crate::storage::Precision::Float64 => 0.,
        crate::storage::Precision::Float32 => 16. * f64::from(f32::EPSILON) * energy.abs(),
    }
}

/// The real-time driver both engines run: `steps` steps of `propagator` from the
/// kicked state, `observe` read at the start and after every step at the state of the last build;
/// with `check_drift` the run raises once the energy moves from its value after the kick by more
/// than `max_energy_drift` kick energies (`kick_energy = E(0) - ground_energy`), the part of the
/// move below `energy_resolution` ([`energy_resolution`], plus half of it more per step
/// taken) not counted.
#[allow(clippy::too_many_arguments)]
pub fn drive<M: FockMap<R>, R: Real, O>(
    propagator: &mut Propagator<M, R>,
    steps: usize,
    ground_energy: f64,
    energy_resolution: f64,
    check_drift: bool,
    max_energy_drift: Option<f64>,
    mut observe: impl FnMut(&Propagator<M, R>, f64) -> O,
) -> Result<Trace<O>> {
    let initial = propagator.energy();
    let kick_energy = initial - ground_energy;
    let mut trace = Trace {
        times: vec![0.],
        observed: vec![observe(propagator, 0.)],
        energy: vec![initial],
        norm_error: vec![propagator
            .channels()
            .iter()
            .map(|c| c.norm_error().report())
            .fold(0., f64::max)],
        kick_energy,
        energy_drift: 0.,
        largest_width: 0.,
        worst_norm_error: 0.,
        corrector_iterations: 0,
    };
    for taken in 1..=steps {
        let step = propagator.step()?;
        // The rounding of the energy accumulates with the steps: the allowance grows by half its
        // base per step (measured at float32, H2, 10 steps: 47 units of the rounding against a
        // base of 16, which this gives 96 at the tenth step). Zero at float64.
        let resolution = energy_resolution * (1. + 0.5 * taken as f64);
        trace.largest_width = trace.largest_width.max(step.width);
        trace.corrector_iterations = trace.corrector_iterations.max(step.corrector_iterations);
        trace.times.push(step.time);
        trace.observed.push(observe(propagator, step.time));
        trace.energy.push(step.energy);
        trace.norm_error.push(step.norm_error);
        if check_drift && kick_energy > 0. {
            trace.energy_drift = trace
                .energy_drift
                .max(((step.energy - initial).abs() - resolution).max(0.) / kick_energy);
            if let Some(limit) = max_energy_drift {
                if trace.energy_drift > limit {
                    return Err(crate::Error::Kernel(format!(
                        "the energy drifted by {:.3e} kick energies by t = {} (above \
                         max_energy_drift = {limit}); lower time_step",
                        trace.energy_drift, step.time
                    )));
                }
            }
        }
    }
    trace.worst_norm_error = trace.norm_error.iter().fold(0f64, |t, e| t.max(*e));
    Ok(trace)
}
