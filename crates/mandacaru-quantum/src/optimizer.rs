//! Native optimizers for unconstrained variational parameters, generic over the real type `T` of
//! the objective: the parameters, the energies, the gradients, the curvature estimate and every
//! test are of that one type.
mod conjugate;
mod derivative_free;
mod sequential;
mod stochastic;
use mandacaru_algebra::Scalar;
use mandacaru_math::{product, Context, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Bfgs,
    Lbfgs,
    Slsqp,
    Cg,
    Cobyla,
    NelderMead,
    Spsa,
}
impl Method {
    pub const NAMES: [&'static str; 7] = [
        "SLSQP",
        "BFGS",
        "L-BFGS",
        "CG",
        "COBYLA",
        "Nelder-Mead",
        "SPSA",
    ];
    /// The method's name as `NAMES` and [`Self::parse`] spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Slsqp => "SLSQP",
            Self::Bfgs => "BFGS",
            Self::Lbfgs => "L-BFGS",
            Self::Cg => "CG",
            Self::Cobyla => "COBYLA",
            Self::NelderMead => "Nelder-Mead",
            Self::Spsa => "SPSA",
        }
    }
    /// Whether the method keeps a dense curvature estimate that [`minimize_from`] can start
    /// from and [`Outcome::hessian`] returns: SLSQP (a Hessian approximation) and BFGS (an
    /// inverse Hessian approximation). L-BFGS keeps ten correction pairs that cover a growing
    /// ansatz poorly (measured: no gain), so it starts cold.
    pub fn carries_curvature(self) -> bool {
        matches!(self, Self::Slsqp | Self::Bfgs)
    }
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "BFGS" => Ok(Self::Bfgs),
            "L-BFGS" => Ok(Self::Lbfgs),
            "SLSQP" => Ok(Self::Slsqp),
            "CG" => Ok(Self::Cg),
            "COBYLA" => Ok(Self::Cobyla),
            "Nelder-Mead" => Ok(Self::NelderMead),
            "SPSA" => Ok(Self::Spsa),
            _ => Err(Error::Invalid(format!("unknown optimizer {name:?}"))),
        }
    }
}

/// What the caller asks of an optimizer. The settings are numbers the caller wrote (a Python
/// float): each enters a run of the real type `T` once, through `Real::constant`, and a tolerance
/// the type cannot resolve is raised to its floor ([`mandacaru_algebra::amplitude::floors`]).
#[derive(Clone, Debug)]
pub struct Options {
    pub method: Method,
    pub max_iterations: usize,
    pub max_evaluations: usize,
    /// `None` means the method default (`Scalar::OPTIMIZER_TOLERANCE`); for SPSA it
    /// disables the five-calm-steps test so the run uses its whole iteration
    /// budget.
    pub tolerance: Option<f64>,
    pub seed: u64,
    /// SPSA only. `true` (default) evaluates the objective at every updated
    /// point (three evaluations per iteration); `false` is the strict
    /// two-evaluation form used on hardware. Other methods ignore it.
    pub track_best: bool,
    pub patience: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::Bfgs,
            max_iterations: 300,
            max_evaluations: 5000,
            tolerance: Some(1e-9),
            seed: 0,
            track_best: true,
            patience: 5,
        }
    }
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        if self.max_evaluations == 0 || self.tolerance.is_some_and(|t| !t.is_finite() || t <= 0.) {
            return Err(Error::Invalid(
                "optimizer needs positive finite tolerance and evaluation budget".into(),
            ));
        }
        Ok(())
    }
    /// The tolerance a method that always tests convergence uses, in the type of the run: the
    /// default of the type, or the setting rounded once and raised to the type's floor.
    fn tolerance_or_default<T: Scalar>(&self) -> T {
        match self.tolerance {
            None => T::OPTIMIZER_TOLERANCE,
            Some(tolerance) => larger(
                T::constant(tolerance),
                mandacaru_algebra::amplitude::floors::<T>().energy,
            ),
        }
    }
    /// The tolerance of SPSA's calm-step test, `None` when the test is off.
    fn calm_tolerance<T: Scalar>(&self) -> Option<T> {
        self.tolerance.map(|t| {
            larger(
                T::constant(t),
                mandacaru_algebra::amplitude::floors::<T>().energy,
            )
        })
    }
    /// Most objective evaluations the method can request, or `None` when an
    /// objective call is not one energy evaluation (gradient methods).
    ///
    /// SPSA is bounded by its iteration count; the derivative-free simplex
    /// methods only by `max_evaluations`, because a Nelder-Mead shrink or a
    /// COBYLA geometry refresh spends several evaluations in one iteration.
    pub fn evaluation_bound(&self) -> Option<usize> {
        match self.method {
            Method::Spsa => Some(stochastic::evaluation_bound(self)),
            Method::Cobyla | Method::NelderMead => Some(self.max_evaluations),
            Method::Bfgs | Method::Lbfgs | Method::Slsqp | Method::Cg => None,
        }
    }
}
pub struct Outcome<T: Scalar = f64> {
    pub parameters: Vec<T>,
    pub energy: T,
    pub history: Vec<T>,
    pub steps: usize,
    pub success: bool,
    pub message: String,
    /// Set by [`minimize_interruptible`] when the objective ended the run;
    /// `parameters`, `energy` and `history` are then the best point reached.
    pub interrupted: Option<String>,
    /// The final curvature estimate of the ansatz parameters, row-major `n x n`, for the two
    /// quasi-Newton methods that keep a dense one: SLSQP its Hessian approximation, BFGS its
    /// INVERSE Hessian approximation (the two are not interchangeable, see
    /// [`Method::carries_curvature`]); `None` for every other method and for an interrupted
    /// run. A caller that re-optimizes the same parameters after growing them hands it back
    /// through [`minimize_from`] instead of starting from the identity.
    pub hessian: Option<Vec<T>>,
}
/// `sum a b`, from the initial value `-0` the standard library's sum of reals starts at.
fn dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    a.iter()
        .zip(b)
        .map(|(a, b)| *a * *b)
        .fold(-T::ZERO, |sum, term| sum + term)
}
/// The larger of two numbers that are not NaN.
pub(crate) fn larger<T: Scalar>(a: T, b: T) -> T {
    if b > a {
        b
    } else {
        a
    }
}
/// The largest magnitude of `values`, at least zero.
pub(crate) fn max_magnitude<T: Scalar>(values: &[T]) -> T {
    values.iter().fold(T::ZERO, |a, g| larger(a, g.mag()))
}
fn validate<T: Scalar>(energy: T, gradient: &[T], n: usize) -> Result<()> {
    if !energy.is_finite_value()
        || gradient.len() != n
        || gradient.iter().any(|g| !g.is_finite_value())
    {
        Err(Error::Kernel(
            "objective returned nonfinite or inconsistent energy/gradient".into(),
        ))
    } else {
        Ok(())
    }
}

/// One evaluation of the objective: its energy, and its gradient when the optimizer asks for it.
///
/// An optimizer's line search tests a trial point on its energy, and reads the gradient only at a
/// point it accepts (SLSQP) or keeps testing (conjugate gradients, the Wolfe tests of BFGS and
/// L-BFGS); a derivative-free method never reads it. A deferred gradient is computed from the
/// state the energy left behind, by the very code an eager evaluation runs, and a rejected
/// point's is never computed. The `history` of an [`Outcome`] still holds one energy per
/// evaluation: an entry no longer implies that a gradient was computed.
/// The live `[OPTIMIZER EVALUATIONS]` rows of a fixed-ansatz minimization: each objective
/// evaluation with the lowest energy so far, reported through [`Context::report`].
#[derive(Debug)]
pub(crate) struct EvaluationRows {
    evaluated: usize,
    lowest: f64,
}

impl EvaluationRows {
    pub(crate) fn new() -> Self {
        Self {
            evaluated: 0,
            lowest: f64::INFINITY,
        }
    }

    /// Reports one evaluation of energy `energy` (Hartree).
    pub(crate) fn record<T: Scalar>(&mut self, ctx: &Context, energy: T) {
        let energy = energy.report();
        self.evaluated += 1;
        self.lowest = self.lowest.min(energy);
        ctx.report(|| {
            mandacaru_math::progress::Progress::new("evaluation")
                .count("evaluation", self.evaluated)
                .energy("energy", energy)
                .energy("best", self.lowest)
        });
    }
}

pub struct Probe<'p, T: Scalar = f64> {
    pub energy: T,
    gradient: Gradient<'p, T>,
}
enum Gradient<'p, T: Scalar> {
    Ready(Vec<T>),
    Deferred(Box<dyn FnOnce() -> Result<Vec<T>> + 'p>),
}
impl<'p, T: Scalar> Probe<'p, T> {
    /// An evaluation whose gradient is already known.
    pub fn ready(energy: T, gradient: Vec<T>) -> Self {
        Self {
            energy,
            gradient: Gradient::Ready(gradient),
        }
    }
    /// An evaluation whose gradient `gradient` computes on demand (at most once).
    pub fn deferred(energy: T, gradient: impl FnOnce() -> Result<Vec<T>> + 'p) -> Self {
        Self {
            energy,
            gradient: Gradient::Deferred(Box::new(gradient)),
        }
    }
    /// The same evaluation with `map` applied to its gradient (a block of the parameters).
    pub fn map_gradient(self, map: impl FnOnce(Vec<T>) -> Vec<T> + 'p) -> Self {
        let energy = self.energy;
        Self {
            energy,
            gradient: match self.gradient {
                Gradient::Ready(g) => Gradient::Ready(map(g)),
                Gradient::Deferred(compute) => {
                    Gradient::Deferred(Box::new(move || compute().map(map)))
                }
            },
        }
    }
    /// The gradient, computed now if it was deferred.
    pub fn into_gradient(self) -> Result<Vec<T>> {
        match self.gradient {
            Gradient::Ready(g) => Ok(g),
            Gradient::Deferred(compute) => compute(),
        }
    }
    /// The energy, which must be finite.
    fn checked_energy(&self) -> Result<T> {
        validate(self.energy, &[], 0)?;
        Ok(self.energy)
    }
    /// The gradient of `n` parameters, which must be finite.
    fn checked_gradient(self, n: usize) -> Result<Vec<T>> {
        let gradient = self.into_gradient()?;
        validate(T::ZERO, &gradient, n)?;
        Ok(gradient)
    }
}
/// A closure that returns the energy and the gradient together, as a [`Probe`] whose gradient is
/// ready. It is checked at every call, whether or not the method reads the gradient, as it
/// always was.
fn eager<'p, T: Scalar>(
    mut objective: impl FnMut(&[T]) -> Result<(T, Vec<T>)>,
) -> impl FnMut(&[T]) -> Result<Probe<'p, T>> {
    move |x| {
        let (energy, gradient) = objective(x)?;
        validate(energy, &gradient, x.len())?;
        Ok(Probe::ready(energy, gradient))
    }
}
/// A trial point's [`Probe`] whose gradient a line search reads at most when a test needs it, and
/// then once: the first read computes it, later reads and the final hand-over reuse it.
struct Pending<'p, T: Scalar> {
    probe: Option<Probe<'p, T>>,
    gradient: Option<Vec<T>>,
    n: usize,
}
impl<'p, T: Scalar> Pending<'p, T> {
    fn new(probe: Probe<'p, T>, n: usize) -> Self {
        Self {
            probe: Some(probe),
            gradient: None,
            n,
        }
    }
    fn gradient(&mut self) -> Result<&[T]> {
        if self.gradient.is_none() {
            let probe = self.probe.take().ok_or_else(|| {
                Error::Invalid("optimizer probe has already been consumed".into())
            })?;
            self.gradient = Some(probe.checked_gradient(self.n)?);
        }
        self.gradient
            .as_deref()
            .ok_or_else(|| Error::Invalid("optimizer gradient was not computed".into()))
    }
    fn into_gradient(mut self) -> Result<Vec<T>> {
        self.gradient()?;
        self.gradient
            .take()
            .ok_or_else(|| Error::Invalid("optimizer gradient was not computed".into()))
    }
}
/// Like [`minimize`], but an objective that fails with
/// [`Error::Interrupted`] ends the run cleanly: the lowest energy among the
/// completed evaluations is returned with `success == false`, `interrupted`
/// set and `steps == 0` (the loop was cut short). When no evaluation
/// completed there is no best point and the error propagates.
pub fn minimize_interruptible<T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    objective: impl FnMut(&[T]) -> Result<(T, Vec<T>)>,
) -> Result<Outcome<T>> {
    minimize_interruptible_from(ctx, initial, options, None, objective)
}
/// [`minimize_interruptible`] starting from a Hessian approximation (see [`minimize_from`]).
pub fn minimize_interruptible_from<T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    hessian: Option<&[T]>,
    objective: impl FnMut(&[T]) -> Result<(T, Vec<T>)>,
) -> Result<Outcome<T>> {
    minimize_interruptible_deferred_from(ctx, initial, options, hessian, eager(objective))
}
/// [`minimize_interruptible_from`] for an objective that defers its gradient ([`Probe`]).
pub fn minimize_interruptible_deferred_from<'p, T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    hessian: Option<&[T]>,
    mut objective: impl FnMut(&[T]) -> Result<Probe<'p, T>>,
) -> Result<Outcome<T>> {
    let mut best: Option<(Vec<T>, T)> = None;
    let mut history = Vec::new();
    let result = minimize_deferred_from(ctx, initial, options, hessian, |x| {
        let probe = objective(x)?;
        if probe.energy.is_finite_value() {
            history.push(probe.energy);
            if best.as_ref().is_none_or(|(_, e)| probe.energy < *e) {
                best = Some((x.to_vec(), probe.energy));
            }
        }
        Ok(probe)
    });
    match (result, best) {
        (Err(Error::Interrupted(message)), Some((parameters, energy))) => Ok(Outcome {
            parameters,
            energy,
            history,
            steps: 0,
            success: false,
            message: format!("run budget exhausted: {message}"),
            hessian: None,
            interrupted: Some(message),
        }),
        (result, _) => result,
    }
}
pub fn minimize<T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    objective: impl FnMut(&[T]) -> Result<(T, Vec<T>)>,
) -> Result<Outcome<T>> {
    minimize_from(ctx, initial, options, None, objective)
}
/// [`minimize`] from a given curvature estimate, row-major `n x n` with `n = initial.len()` (an
/// [`Outcome::hessian`] of the same method, extended by the caller for any parameter it
/// appended). Only SLSQP (Hessian) and BFGS (inverse Hessian) keep one: another method given
/// one raises rather than ignoring it.
pub fn minimize_from<T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    hessian: Option<&[T]>,
    objective: impl FnMut(&[T]) -> Result<(T, Vec<T>)>,
) -> Result<Outcome<T>> {
    minimize_deferred_from(ctx, initial, options, hessian, eager(objective))
}
/// [`minimize_from`] for an objective that defers its gradient ([`Probe`]): the one body every
/// closure form runs. The gradient of a point is computed only where the method reads it.
pub fn minimize_deferred_from<'p, T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    hessian: Option<&[T]>,
    mut objective: impl FnMut(&[T]) -> Result<Probe<'p, T>>,
) -> Result<Outcome<T>> {
    options.validate()?;
    if initial.iter().any(|t| !t.is_finite_value()) {
        return Err(Error::Invalid("initial parameters must be finite".into()));
    }
    if hessian.is_some() && !options.method.carries_curvature() {
        return Err(Error::Invalid(
            "only SLSQP and BFGS carry a curvature estimate between optimizations".into(),
        ));
    }
    match options.method {
        Method::Slsqp => return sequential::minimize(ctx, initial, options, hessian, objective),
        Method::Cg => return conjugate::minimize(ctx, initial, options, objective),
        Method::NelderMead | Method::Cobyla => {
            return derivative_free::minimize(ctx, initial, options, objective);
        }
        Method::Spsa => return stochastic::minimize(ctx, initial, options, objective),
        Method::Bfgs | Method::Lbfgs => {}
    }
    let limited_memory = options.method == Method::Lbfgs;
    let n = initial.len();
    let scalar = std::mem::size_of::<T>();
    let _workspace = ctx.reserve(product(&[n, scalar, 12])?)?;
    let _history = ctx.reserve(product(&[options.max_evaluations, scalar])?)?;
    let _corrections = ctx.reserve(if limited_memory {
        product(&[n, 20, scalar])?
    } else {
        0
    })?;
    let mut corrections: Vec<(Vec<T>, Vec<T>, T)> = Vec::new();
    let mut inverse = ctx.allocate::<T>(if limited_memory { 0 } else { product(&[n, n])? })?;
    match hessian {
        Some(values) => {
            if values.len() != n * n || values.iter().any(|v| !v.is_finite_value()) {
                return Err(Error::Invalid(
                    "the carried inverse Hessian must be finite and n x n for the n parameters"
                        .into(),
                ));
            }
            inverse.as_mut_slice().copy_from_slice(values);
        }
        None => {
            for k in 0..if limited_memory { 0 } else { n } {
                inverse.as_mut_slice()[k * n + k] = T::ONE;
            }
        }
    }
    let mut x = initial.to_vec();
    let first = objective(&x)?;
    let mut energy = first.checked_energy()?;
    let mut gradient = first.checked_gradient(n)?;
    let mut history = vec![energy];
    let mut steps = 0;
    let mut reset_after_failure = false;
    let mut message = "iteration budget exhausted".to_owned();
    loop {
        let max_gradient = max_magnitude(&gradient);
        if max_gradient <= options.tolerance_or_default() {
            return Ok(Outcome {
                parameters: x,
                energy,
                history,
                steps,
                success: true,
                message: "gradient converged".into(),
                hessian: (!limited_memory).then(|| inverse.as_slice().to_vec()),
                interrupted: None,
            });
        }
        if steps >= options.max_iterations {
            break;
        }
        if history.len() >= options.max_evaluations {
            message = "evaluation budget exhausted".into();
            break;
        }
        let mut direction: Vec<_> = if limited_memory {
            let mut q = gradient.clone();
            let mut alphas = Vec::new();
            for (s, y, sy) in corrections.iter().rev() {
                let alpha = dot(s, &q) / *sy;
                alphas.push(alpha);
                for (q, y) in q.iter_mut().zip(y) {
                    *q -= alpha * *y;
                }
            }
            if let Some((_, y, sy)) = corrections.last() {
                let scale = *sy / dot(y, y);
                for q in &mut q {
                    *q *= scale;
                }
            }
            for ((s, y, sy), alpha) in corrections.iter().zip(alphas.into_iter().rev()) {
                let beta = dot(y, &q) / *sy;
                for (q, s) in q.iter_mut().zip(s) {
                    *q += *s * (alpha - beta);
                }
            }
            q.into_iter().map(|q| -q).collect()
        } else {
            (0..n)
                .map(|i| -dot(&inverse.as_slice()[i * n..(i + 1) * n], &gradient))
                .collect()
        };
        if dot(&direction, &gradient) >= -T::constant(1e-14) * dot(&gradient, &gradient) {
            direction = gradient.iter().map(|g| -*g).collect();
            inverse.as_mut_slice().fill(T::ZERO);
            corrections.clear();
            for k in 0..if limited_memory { 0 } else { n } {
                inverse.as_mut_slice()[k * n + k] = T::ONE;
            }
        }
        let slope = dot(&direction, &gradient);
        // The parameters are rotation angles: a trial moves no angle by more than one period.
        // Near convergence a curvature pair made of roundoff can ask for a step thousands of
        // periods long, which the exponential action refuses; a step within a period is unchanged.
        let reach = max_magnitude(&direction);
        let period = T::constant(std::f64::consts::TAU);
        let cap = |alpha: T| {
            if alpha * reach > period {
                period / reach
            } else {
                alpha
            }
        };
        let mut alpha = cap(T::ONE);
        let mut accepted = None;
        let mut lower = T::ZERO;
        let mut upper = None;
        let mut lower_value = energy;
        for _ in 0..60 {
            if history.len() >= options.max_evaluations {
                break;
            }
            let trial: Vec<_> = x
                .iter()
                .zip(&direction)
                .map(|(x, p)| *x + alpha * *p)
                .collect();
            let probe = objective(&trial)?;
            let value = probe.checked_energy()?;
            history.push(value);
            let noise = T::constant(4.) * T::EPS * larger(energy.mag(), T::ONE);
            // The gradient is computed where a test first reads it, and not for a trial that the
            // energy alone sends to `upper`.
            let mut pending = Pending::new(probe, n);
            // Approximate Wolfe (Hager–Zhang, 2006, eqs. 23/27): near
            // stationarity, energy subtraction loses digits before the
            // analytic directional derivatives do. This accepts a step,
            // never a convergence certificate; the requested gradient
            // tolerance remains the sole successful stopping test.
            if value <= energy + T::constant(1e-12) * larger(energy.mag(), T::ONE) {
                let derivative = dot(pending.gradient()?, &direction);
                if derivative >= T::constant(0.9) * slope
                    && derivative <= (T::constant(2e-4) - T::ONE) * slope
                {
                    accepted = Some((trial, value, pending.into_gradient()?));
                    break;
                }
            }
            if value > energy + T::constant(1e-4) * alpha * slope + noise
                || (lower > T::ZERO && value >= lower_value + noise)
            {
                upper = Some(alpha);
            } else {
                let derivative = dot(pending.gradient()?, &direction);
                if derivative.mag() <= -T::constant(0.9) * slope {
                    accepted = Some((trial, value, pending.into_gradient()?));
                    break;
                }
                if derivative >= T::ZERO {
                    upper = Some(alpha);
                } else {
                    lower = alpha;
                    lower_value = value;
                }
            }
            let next_alpha = upper.map_or_else(
                || cap(alpha * T::constant(2.)),
                |high| T::constant(0.5) * (lower + high),
            );
            if next_alpha == alpha || !next_alpha.is_finite_value() {
                break;
            }
            alpha = next_alpha;
        }
        let Some((next, value, g)) = accepted else {
            if !reset_after_failure && history.len() < options.max_evaluations {
                inverse.as_mut_slice().fill(T::ZERO);
                for k in 0..if limited_memory { 0 } else { n } {
                    inverse.as_mut_slice()[k * n + k] = T::ONE;
                }
                corrections.clear();
                reset_after_failure = true;
                continue;
            }
            message = if history.len() >= options.max_evaluations {
                "evaluation budget exhausted".into()
            } else {
                format!(
                    "line search failed (max gradient {:.3e})",
                    max_magnitude(&gradient).report()
                )
            };
            break;
        };
        let s: Vec<_> = next.iter().zip(&x).map(|(a, b)| *a - *b).collect();
        let y: Vec<_> = g.iter().zip(&gradient).map(|(a, b)| *a - *b).collect();
        let sy = dot(&s, &y);
        if sy > T::constant(1e-12) * dot(&s, &s).root() * dot(&y, &y).root() {
            if limited_memory {
                if corrections.len() == 10 {
                    corrections.remove(0);
                }
                corrections.push((s, y, sy));
            } else {
                let hy: Vec<_> = (0..n)
                    .map(|i| dot(&inverse.as_slice()[i * n..(i + 1) * n], &y))
                    .collect();
                let factor = (T::ONE + dot(&y, &hy) / sy) / sy;
                for i in 0..n {
                    for j in 0..n {
                        inverse.as_mut_slice()[i * n + j] +=
                            factor * s[i] * s[j] - (hy[i] * s[j] + s[i] * hy[j]) / sy;
                    }
                }
            }
        }
        x = next;
        energy = value;
        gradient = g;
        steps += 1;
        reset_after_failure = false;
    }
    Ok(Outcome {
        parameters: x,
        energy,
        history,
        steps,
        success: false,
        message,
        hessian: (!limited_memory).then(|| inverse.as_slice().to_vec()),
        interrupted: None,
    })
}
