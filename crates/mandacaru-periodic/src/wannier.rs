//! Wannier gauge localization from periodic-part overlaps on a k-point mesh.
//! Atomic units. Neighbor links include the boundary sewing phases and PAW
//! metric before entering this solver; no position-operator proxy is used.
use super::{
    berry::{link_tolerance, links},
    bloch_mesh::MeshIndex,
    invalid,
    real::PeriodicReal,
};
use mandacaru_math::{
    archive::Scalar, linalg::eigen, product, raised_tolerance, running_sum, storage::MatrixSource,
    storage::StoredMatrix, Buffer, Context, Real, Reservation, Result,
};
use nalgebra::{ComplexField, DMatrix, DVector};
use num_complex::Complex;
use std::f64::consts::PI;
type Matrix<R = f64> = DMatrix<Complex<R>>;
pub mod disentangle;
pub mod downfold;
pub mod interpolation;
pub mod model;
pub mod populations;
pub mod sampling;
pub mod setup;

/// The neighbor mesh of a Wannier calculation: the `b` vectors and weights (geometry, float64) and
/// the links `M(k, b)` in the scalar `R` of the calculation.
pub struct Mesh<R: PeriodicReal = f64>
where
    Complex<R>: Scalar,
{
    pub points: usize,
    pub bands: usize,
    pub vectors: Buffer<[f64; 3]>,
    pub weights: Buffer<f64>,
    pub neighbors: Buffer<usize>,
    pub links: Vec<StoredMatrix<R>>,
}
impl<R: PeriodicReal> Mesh<R>
where
    Complex<R>: Scalar,
{
    pub fn validate(&self, ctx: &Context) -> Result<()> {
        let count = self.vectors.as_slice().len();
        if self.points == 0
            || self.bands == 0
            || count == 0
            || self.weights.as_slice().len() != count
            || self.neighbors.as_slice().len() != product(&[self.points, count])?
            || self.links.len() != product(&[self.points, count])?
            || self.neighbors.as_slice().iter().any(|k| *k >= self.points)
            || self
                .vectors
                .as_slice()
                .iter()
                .flatten()
                .chain(self.weights.as_slice())
                .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "invalid Wannier neighbor mesh dimensions or values",
            ));
        }
        for a in 0..3 {
            for b in 0..3 {
                let moment = self
                    .weights
                    .as_slice()
                    .iter()
                    .zip(self.vectors.as_slice())
                    .map(|(w, v)| w * v[a] * v[b])
                    .sum::<f64>();
                if (moment - if a == b { 1. } else { 0. }).abs() > 1e-8 {
                    return Err(invalid(
                        "Wannier neighbor weights do not satisfy Cartesian completeness",
                    ));
                }
            }
        }
        for link in &self.links {
            let link = link.matrix(ctx)?;
            if link.shape() != (self.bands, self.bands)
                || link
                    .iter()
                    .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
            {
                return Err(invalid("Wannier links must match the Bloch band space"));
            }
        }
        Ok(())
    }
    fn rotated(&self, ctx: &Context, gauge: &[Matrix<R>], k: usize, b: usize) -> Result<Matrix<R>> {
        let index = k * self.vectors.as_slice().len() + b;
        let link = self.links[index].matrix(ctx)?;
        Ok(gauge[k].adjoint() * &*link * &gauge[self.neighbors.as_slice()[index]])
    }
}

/// The spread of a gauge: the centers and second moments of its functions and the three terms of
/// `Omega`, in the scalar `R` of the calculation.
pub struct Spread<R: Real = f64> {
    pub centers: Buffer<[R; 3]>,
    pub second_moments: Buffer<R>,
    pub invariant: R,
    pub off_diagonal: R,
    pub diagonal: R,
}
impl<R: Real> Spread<R> {
    /// Each function's spread `<r^2> - <r>^2`.
    pub fn spreads(&self) -> Vec<R> {
        self.second_moments
            .as_slice()
            .iter()
            .zip(self.centers.as_slice())
            .map(|(second, r)| *second - running_sum(r.iter().map(|v| *v * *v)))
            .collect()
    }
    pub fn total(&self) -> R {
        self.invariant + self.off_diagonal + self.diagonal
    }
}
/// The phase of a link diagonal, on the branch that puts `angle + b.center` within half a turn
/// of zero when a reference center is given.
fn phase<R: Real>(value: Complex<R>, vector: [f64; 3], reference: Option<[R; 3]>) -> R {
    let angle = value.argument();
    let turn = R::constant(2. * PI);
    match reference {
        Some(center) => {
            angle
                - turn
                    * ((angle + running_sum((0..3).map(|a| R::constant(vector[a]) * center[a])))
                        / turn)
                        .round()
        }
        None => angle,
    }
}
/// The tolerance of the orthonormality of a gauge: `1e-8` at float64, raised at another precision.
fn gauge_tolerance<R: Real>() -> R {
    raised_tolerance::<R>(1e-8, 64)
}
fn validate_gauge<R: PeriodicReal>(mesh: &Mesh<R>, gauge: &[Matrix<R>]) -> Result<usize>
where
    Complex<R>: Scalar,
{
    let functions = gauge.first().map_or(0, |g| g.ncols());
    if gauge.len() != mesh.points
        || functions == 0
        || functions > mesh.bands
        || gauge.iter().any(|g| {
            g.shape() != (mesh.bands, functions)
                || g.iter()
                    .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
        })
    {
        return Err(invalid("invalid Wannier gauge dimensions or values"));
    }
    for g in gauge {
        let gram = g.adjoint() * g;
        if (gram - Matrix::<R>::identity(functions, functions)).norm() > gauge_tolerance::<R>() {
            return Err(invalid(
                "Wannier gauge columns must be orthonormal in band space",
            ));
        }
    }
    Ok(functions)
}
pub fn spread<R: PeriodicReal>(
    ctx: &Context,
    mesh: &Mesh<R>,
    gauge: &[Matrix<R>],
    reference: Option<&[[R; 3]]>,
) -> Result<Spread<R>>
where
    Complex<R>: Scalar,
{
    let functions = validate_gauge(mesh, gauge)?;
    if reference
        .is_some_and(|r| r.len() != functions || r.iter().flatten().any(|v| !v.is_finite_value()))
    {
        return Err(invalid(
            "Wannier phase references must match the requested centers",
        ));
    }
    let count = mesh.vectors.as_slice().len();
    let _work = ctx.reserve(
        product(&[mesh.bands, mesh.bands, 16, 4])?
            .checked_add(product(&[mesh.points, count, functions, 8])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let mut centers = ctx.allocate::<[R; 3]>(functions)?;
    let mut second = ctx.allocate::<R>(functions)?;
    let mut invariant = R::ZERO;
    let mut off = R::ZERO;
    let points = R::constant(mesh.points as f64);
    // One pass over the links: the branch-chosen phases of the diagonal are kept for the
    // center-dependent term, so every stored link is read once per evaluation.
    let mut angles = Vec::with_capacity(product(&[mesh.points, count, functions])?);
    for k in 0..mesh.points {
        for b in 0..count {
            let m = mesh.rotated(ctx, gauge, k, b)?;
            let weight = R::constant(mesh.weights.as_slice()[b]) / points;
            invariant += weight * (R::constant(functions as f64) - m.norm_squared());
            for i in 0..functions {
                let angle = phase(
                    m[(i, i)],
                    mesh.vectors.as_slice()[b],
                    reference.map(|r| r[i]),
                );
                angles.push(angle);
                for a in 0..3 {
                    centers.as_mut_slice()[i][a] -=
                        weight * R::constant(mesh.vectors.as_slice()[b][a]) * angle;
                }
                second.as_mut_slice()[i] +=
                    weight * (R::ONE - m[(i, i)].norm_sqr() + angle * angle);
                for j in 0..functions {
                    if i != j {
                        off += weight * m[(i, j)].norm_sqr();
                    }
                }
            }
        }
    }
    // The center-dependent term differentiates to zero at these centers.
    let mut diagonal = R::ZERO;
    for k in 0..mesh.points {
        for b in 0..count {
            for i in 0..functions {
                let angle = angles[(k * count + b) * functions + i];
                let q = angle
                    + running_sum((0..3).map(|a| {
                        R::constant(mesh.vectors.as_slice()[b][a]) * centers.as_slice()[i][a]
                    }));
                diagonal += R::constant(mesh.weights.as_slice()[b]) * q * q / points;
            }
        }
    }
    Ok(Spread {
        centers,
        second_moments: second,
        invariant,
        off_diagonal: off,
        diagonal,
    })
}

/// Riemannian derivative for U(k) -> U(k) exp(W(k)), W anti-Hermitian.
/// Both endpoints of every directed link participate, so no implicit pairing
/// or symmetry of the supplied neighbor list is required.
pub fn gradient<R: PeriodicReal>(
    ctx: &Context,
    mesh: &Mesh<R>,
    gauge: &[Matrix<R>],
    centers: &[[R; 3]],
) -> Result<GaugeGradient<R>>
where
    Complex<R>: Scalar,
{
    let functions = validate_gauge(mesh, gauge)?;
    if centers.len() != functions || centers.iter().flatten().any(|v| !v.is_finite_value()) {
        return Err(invalid("Wannier gradient needs matching centers"));
    }
    let memory = ctx.reserve(product(&[mesh.points, functions, functions, 16])?)?;
    let _work = ctx.reserve(product(&[mesh.bands, mesh.bands, 16, 8])?)?;
    let mut result = vec![Matrix::<R>::zeros(functions, functions); mesh.points];
    // A link diagonal of exactly vanishing modulus has no phase derivative (`1e-14`, representable
    // at float32).
    let floor = R::constant(1e-28);
    for k in 0..mesh.points {
        for b in 0..mesh.vectors.as_slice().len() {
            let neighbor = mesh.neighbors.as_slice()[k * mesh.vectors.as_slice().len() + b];
            let m = mesh.rotated(ctx, gauge, k, b)?;
            let weight =
                R::constant(2. * mesh.weights.as_slice()[b]) / R::constant(mesh.points as f64);
            let mut derivative = Matrix::<R>::zeros(functions, functions);
            for i in 0..functions {
                let value = m[(i, i)];
                if value.norm_sqr() < floor {
                    return Err(invalid(
                        "zero Wannier link diagonal has an undefined phase derivative",
                    ));
                }
                let q = phase(value, mesh.vectors.as_slice()[b], Some(centers[i]))
                    + running_sum(
                        (0..3).map(|a| R::constant(mesh.vectors.as_slice()[b][a]) * centers[i][a]),
                    );
                derivative[(i, i)] =
                    -value + Complex::new(R::ZERO, R::ONE).scale(q) / value.conjugate();
            }
            result[k] -= &derivative * m.adjoint() * Complex::new(weight, R::ZERO);
            result[neighbor] += m.adjoint() * derivative * Complex::new(weight, R::ZERO);
        }
    }
    for matrix in &mut result {
        *matrix = (&*matrix - matrix.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
    }
    Ok(GaugeGradient {
        values: result,
        _memory: memory,
    })
}
pub struct GaugeGradient<R: PeriodicReal = f64> {
    pub values: Vec<Matrix<R>>,
    _memory: Reservation,
}
pub fn unitary_step<R: PeriodicReal>(generator: &Matrix<R>) -> Result<Matrix<R>> {
    if generator.nrows() != generator.ncols()
        || (generator + generator.adjoint()).norm() > raised_tolerance::<R>(1e-9, 64)
    {
        return Err(invalid("Wannier gauge step must be anti-Hermitian"));
    }
    let (values, vectors) = eigen(generator * Complex::new(R::ZERO, R::ONE))?;
    Ok(&vectors
        * Matrix::<R>::from_diagonal(&DVector::from_iterator(
            values.len(),
            values
                .into_iter()
                .map(|v| Complex::new((-v).cos(), (-v).sin())),
        ))
        * vectors.adjoint())
}
/// Objective minimized during periodic Wannier orbital localization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Localization {
    /// Marzari-Vanderbilt quadratic spread `Omega = Omega_I + Omega_OD + Omega_D`.
    #[default]
    Spread,
    /// Pipek-Mezey atomic-population localization maximizing `sum_n sum_{A,R} (q^{A,R}_{nn})^p`.
    Populations {
        scheme: populations::PopulationScheme,
        exponent: usize,
    },
}

/// The localization options. The minimization is converged, and stops, when the gradient norm
/// [`gradient_norm`] is below `gradient_tolerance` (Bohr^2) AND the last step changed the spread by
/// less than `tolerance` (Bohr^2), at a point that a small rotation and a new descent do not
/// lower (a saddle check, [`localize`]); it also stops, unconverged unless the first two hold,
/// after `max_iterations` steps in all or when no step lowers the spread. `step` scales the first
/// trial step `step N / (4 sum_b |w_b|)` of every line search. The tolerances are entered at
/// float64; at another precision they are raised to what its arithmetic reaches
/// ([`Tolerances`]).
#[derive(Clone, Copy)]
pub struct Options {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub step: f64,
    pub gradient_tolerance: f64,
    pub localization: Localization,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            max_iterations: 2000,
            tolerance: 1e-10,
            step: 0.5,
            gradient_tolerance: 1e-6,
            localization: Localization::Spread,
        }
    }
}

/// The convergence tolerances of a localization in the scalar `R`, from [`Options`]: the entered
/// value, never below [`NOISE_UNITS`] rounding units of the quantity it bounds (the objective, of
/// the size of the spread, and the gradient norm, of the size of the objective's relative noise).
struct Tolerances<R: Real> {
    /// The change of the objective a step may leave and still be converged.
    change: R,
    /// The gradient norm below which the point is stationary.
    gradient: R,
    /// The relative objective change below which a line-search point is not lower than its start
    /// (`1e-12` of the objective, or of one Hartree-scale unit when it is smaller).
    noise: R,
}
/// Rounding units above which a float32 objective or gradient is not told from its noise.
const NOISE_UNITS: u32 = 64;
impl<R: Real> Tolerances<R> {
    fn new(options: &Options, scale: R) -> Self {
        let unit = R::constant(f64::from(NOISE_UNITS)) * R::TOLERANCE_UNIT;
        let scale = if scale > R::ONE { scale } else { R::ONE };
        let raised = |entered: f64, by: R| {
            let entered = R::constant(entered);
            if entered < by {
                by
            } else {
                entered
            }
        };
        Self {
            change: raised(options.tolerance, unit * scale),
            gradient: raised(options.gradient_tolerance, unit * scale.root()),
            noise: raised(1e-12, unit),
        }
    }
}

/// `sqrt(N sum_k ||G_k||^2)`: the size of the gauge gradient, independent of the mesh size `N`
/// (every `G_k` carries the `1/N` of the mesh average).
pub fn gradient_norm<R: Real>(gradient: &[Matrix<R>]) -> R {
    (R::constant(gradient.len() as f64) * running_sum(gradient.iter().map(|g| g.norm_squared())))
        .root()
}

fn inner<R: Real>(a: &[Matrix<R>], b: &[Matrix<R>]) -> R {
    running_sum(a.iter().zip(b).map(|(x, y)| (x.adjoint() * y).trace().re))
}
pub struct Localized<R: PeriodicReal = f64> {
    pub gauge: Vec<Matrix<R>>,
    pub spread: Spread<R>,
    pub history: Vec<[R; 3]>,
    pub converged: bool,
    pub objective: R,
    _memory: Reservation,
}

impl<R: PeriodicReal> Spread<R> {
    /// This spread as the float64 values a stored result reports.
    pub fn reported(&self, ctx: &Context) -> Result<Spread<f64>> {
        Ok(Spread {
            centers: ctx.copy_slice(
                &self
                    .centers
                    .as_slice()
                    .iter()
                    .map(|c| c.map(|v| v.report()))
                    .collect::<Vec<_>>(),
            )?,
            second_moments: ctx.copy_slice(
                &self
                    .second_moments
                    .as_slice()
                    .iter()
                    .map(|v| v.report())
                    .collect::<Vec<_>>(),
            )?,
            invariant: self.invariant.report(),
            off_diagonal: self.off_diagonal.report(),
            diagonal: self.diagonal.report(),
        })
    }
}
impl<R: PeriodicReal> Localized<R> {
    /// This localization as the float64 values a stored Wannier channel reports; every value is
    /// widened exactly.
    pub fn reported(self, ctx: &Context) -> Result<Localized<f64>> {
        Ok(Localized {
            gauge: self
                .gauge
                .iter()
                .map(|g| {
                    DMatrix::<Complex<f64>>::from_fn(g.nrows(), g.ncols(), |i, j| {
                        Complex::new(g[(i, j)].re.report(), g[(i, j)].im.report())
                    })
                })
                .collect(),
            spread: self.spread.reported(ctx)?,
            history: self.history.iter().map(|h| h.map(|v| v.report())).collect(),
            converged: self.converged,
            objective: self.objective.report(),
            _memory: self._memory,
        })
    }
}

struct ObjectiveSample<R: PeriodicReal> {
    value: R,
    record: [R; 3],
    gradient: Vec<Matrix<R>>,
    spread: Option<Spread<R>>,
}

trait GaugeObjective<R: PeriodicReal> {
    fn sample(
        &self,
        ctx: &Context,
        gauge: &[Matrix<R>],
        reference: Option<&[[R; 3]]>,
    ) -> Result<ObjectiveSample<R>>;
}

struct SpreadObjective<'a, R: PeriodicReal>(&'a Mesh<R>)
where
    Complex<R>: Scalar;
impl<R: PeriodicReal> GaugeObjective<R> for SpreadObjective<'_, R>
where
    Complex<R>: Scalar,
{
    fn sample(
        &self,
        ctx: &Context,
        gauge: &[Matrix<R>],
        reference: Option<&[[R; 3]]>,
    ) -> Result<ObjectiveSample<R>> {
        let s = spread(ctx, self.0, gauge, reference)?;
        let g = gradient(ctx, self.0, gauge, s.centers.as_slice())?.values;
        Ok(ObjectiveSample {
            value: s.total(),
            record: [s.invariant, s.off_diagonal, s.diagonal],
            gradient: g,
            spread: Some(s),
        })
    }
}

struct PopulationObjective<'a, R: PeriodicReal>(&'a populations::PopulationMesh<R>);
impl<R: PeriodicReal> GaugeObjective<R> for PopulationObjective<'_, R>
where
    Complex<R>: Scalar,
{
    fn sample(
        &self,
        ctx: &Context,
        gauge: &[Matrix<R>],
        _reference: Option<&[[R; 3]]>,
    ) -> Result<ObjectiveSample<R>> {
        let (neg_pop, g) = self.0.evaluate(ctx, gauge)?;
        Ok(ObjectiveSample {
            value: neg_pop,
            record: [-neg_pop, R::ZERO, R::ZERO],
            gradient: g,
            spread: None,
        })
    }
}

pub fn localize<R: PeriodicReal>(
    ctx: &Context,
    mesh: &Mesh<R>,
    initial: &[Matrix<R>],
    reference: Option<&[[R; 3]]>,
    options: &Options,
) -> Result<Localized<R>>
where
    Complex<R>: Scalar,
{
    localize_with_populations(ctx, mesh, None, initial, reference, options)
}

/// General localization driver shared across spread (`populations = None`) and Pipek-Mezey
/// atomic-population (`populations = Some(...)`) objectives.
pub fn localize_with_populations<R: PeriodicReal>(
    ctx: &Context,
    mesh: &Mesh<R>,
    populations: Option<&populations::PopulationMesh<R>>,
    initial: &[Matrix<R>],
    reference: Option<&[[R; 3]]>,
    options: &Options,
) -> Result<Localized<R>>
where
    Complex<R>: Scalar,
{
    mesh.validate(ctx)?;
    let functions = validate_gauge(mesh, initial)?;
    if options.max_iterations == 0
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.
        || !options.step.is_finite()
        || options.step <= 0.
        || !options.gradient_tolerance.is_finite()
        || options.gradient_tolerance <= 0.
    {
        return Err(invalid("invalid Wannier localization options"));
    }
    let retained = product(&[mesh.points, mesh.bands, functions, 16])?
        .checked_add(product(&[
            options
                .max_iterations
                .checked_add(1)
                .ok_or(mandacaru_math::Error::Overflow)?,
            24,
        ])?)
        .ok_or(mandacaru_math::Error::Overflow)?;
    let mut memory = ctx.reserve(retained)?;
    let _work = ctx.reserve(
        product(&[mesh.points, mesh.bands, functions, 16, 3])?
            .checked_add(product(&[mesh.bands, mesh.bands, 16, 12])?)
            .and_then(|v| v.checked_add(product(&[mesh.points, functions, functions, 16, 4]).ok()?))
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    ctx.run(|| {
        let scale = running_sum(mesh.weights.as_slice().iter().map(|w| w.abs()));
        let spread_obj = SpreadObjective(mesh);
        let pop_obj = populations.map(PopulationObjective);
        let (objective, first_step): (&dyn GaugeObjective<R>, R) = match &options.localization {
            Localization::Spread => (
                &spread_obj,
                R::constant(options.step * mesh.points as f64 / (4. * scale)),
            ),
            Localization::Populations { .. } => {
                let p = pop_obj.as_ref().ok_or_else(|| {
                    invalid("population localization requires a prepared PopulationMesh")
                })?;
                (p, R::constant(options.step * 0.5))
            }
        };
        let start = objective.sample(ctx, initial, reference)?;
        let tolerances = Tolerances::<R>::new(options, start.value.mag());
        let mut history = vec![start.record];
        let mut steps = 0;
        let (mut gauge, mut current, mut converged) = descend(
            ctx,
            objective,
            (initial.to_vec(), start),
            options,
            &tolerances,
            first_step,
            &mut steps,
            &mut history,
        )?;
        if converged {
            for attempt in 0..SADDLE_CHECKS {
                if steps >= options.max_iterations {
                    converged = false;
                    break;
                }
                let kicked = rotated_gauge(&gauge, attempt as u64, R::constant(SADDLE_KICK))?;
                let kick_ref = current.spread.as_ref().map(|s| s.centers.as_slice());
                let kicked_value = objective.sample(ctx, &kicked, kick_ref)?;
                let mut trial_history = vec![];
                let (trial_gauge, trial_value, trial_converged) = descend(
                    ctx,
                    objective,
                    (kicked, kicked_value),
                    options,
                    &tolerances,
                    first_step,
                    &mut steps,
                    &mut trial_history,
                )?;
                let gain = current.value - trial_value.value;
                let floor = tolerances.change;
                let relative = R::constant(1e-9) * current.value.mag();
                if gain <= if floor > relative { floor } else { relative } {
                    converged = trial_converged;
                    break;
                }
                let floor = current.value;
                history.extend(trial_history.into_iter().filter(|h| {
                    let val = match options.localization {
                        Localization::Spread => running_sum(h.iter().copied()),
                        Localization::Populations { .. } => -h[0],
                    };
                    val < floor
                }));
                gauge = trial_gauge;
                current = trial_value;
                converged = trial_converged;
                if !converged {
                    break;
                }
            }
        }
        let final_spread = match current.spread {
            Some(s) => s,
            None => spread(ctx, mesh, &gauge, reference)?,
        };
        memory.shrink_to(
            product(&[mesh.points, mesh.bands, functions, 16])?
                .checked_add(product(&[history.len(), 24])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        Ok(Localized {
            gauge,
            spread: final_spread,
            history,
            converged,
            objective: match options.localization {
                Localization::Spread => current.value,
                Localization::Populations { .. } => -current.value,
            },
            _memory: memory,
        })
    })
}

/// Saddle checks after convergence ([`localize`]): successive escapes, not independent probes.
/// Each starts from the point the previous one reached; the last point of an escape that used
/// them all is reported as that escape's descent left it.
const SADDLE_CHECKS: usize = 3;
/// The size `|W_k|` of the rotation that tests a converged point for a saddle. It bounds what a
/// check can see: a direction of negative curvature weaker than about 6e-3 Bohr^2/rad^2 lowers
/// the spread by less than the default `tolerance` over a rotation of this size, and goes
/// undetected.
const SADDLE_KICK: f64 = 1e-2;

/// `U_k e^{W_k}` with `W_k` anti-Hermitian of Frobenius norm `size`, from a fixed generator seeded
/// by `seed` and `k` (the same on every processor count and layout).
fn rotated_gauge<R: PeriodicReal>(
    gauge: &[Matrix<R>],
    seed: u64,
    size: R,
) -> Result<Vec<Matrix<R>>> {
    gauge
        .iter()
        .enumerate()
        .map(|(k, u)| {
            let n = u.ncols();
            let mut state = 0x9e37_79b9_7f4a_7c15u64
                ^ (seed.wrapping_mul(0x2545_f491_4f6c_dd1d))
                ^ ((k as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                R::constant((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
            };
            let a = Matrix::<R>::from_fn(n, n, |_, _| {
                let re = next();
                Complex::new(re, next())
            });
            let w = (&a - a.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
            let norm = w.norm();
            if norm == R::ZERO {
                return Ok(u.clone());
            }
            Ok(u * unitary_step(&(w * Complex::new(size / norm, R::ZERO)))?)
        })
        .collect()
}

/// One conjugate-gradient descent from `gauge`, counting its steps in `steps` against
/// `options.max_iterations` and recording each in `history`.
fn descend<R: PeriodicReal>(
    ctx: &Context,
    objective: &dyn GaugeObjective<R>,
    (mut gauge, mut current): (Vec<Matrix<R>>, ObjectiveSample<R>),
    options: &Options,
    tolerances: &Tolerances<R>,
    first_step: R,
    steps: &mut usize,
    history: &mut Vec<[R; 3]>,
) -> Result<(Vec<Matrix<R>>, ObjectiveSample<R>, bool)>
where
    Complex<R>: Scalar,
{
    let mut g = std::mem::take(&mut current.gradient);
    let mut change = R::ZERO;
    let restart = 10;
    let mut previous: Option<(Vec<Matrix<R>>, Vec<Matrix<R>>)> = None;
    let mut since_restart = 0;
    loop {
        let stationary = gradient_norm(&g) < tolerances.gradient;
        if stationary && change < tolerances.change {
            current.gradient = g;
            return Ok((gauge, current, true));
        }
        if *steps >= options.max_iterations {
            current.gradient = g;
            return Ok((gauge, current, false));
        }
        let steepest: Vec<Matrix<R>> = g.iter().map(|x| -x).collect();
        let mut direction = match &previous {
            Some((old_gradient, old_direction)) if since_restart < restart => {
                let beta =
                    (inner(&g, &g) - inner(&g, old_gradient)) / inner(old_gradient, old_gradient);
                if beta > R::ZERO {
                    steepest
                        .iter()
                        .zip(old_direction)
                        .map(|(s, d)| s + d * Complex::new(beta, R::ZERO))
                        .collect()
                } else {
                    since_restart = 0;
                    steepest.clone()
                }
            }
            _ => {
                since_restart = 0;
                steepest.clone()
            }
        };
        if inner(&g, &direction) >= R::ZERO {
            since_restart = 0;
            direction = steepest.clone();
        }
        let mut accepted = None;
        for attempt in 0..2 {
            accepted = line_search(
                ctx, objective, &gauge, &current, &g, &direction, first_step, tolerances,
            )?;
            if accepted.is_some() || attempt == 1 {
                break;
            }
            since_restart = 0;
            direction = steepest.clone();
        }
        let Some(mut point) = accepted else {
            current.gradient = g;
            return Ok((gauge, current, stationary));
        };
        change = (point.sample.value - current.value).mag();
        let next_g = std::mem::take(&mut point.sample.gradient);
        gauge = point.gauge;
        current = point.sample;
        previous = Some((std::mem::replace(&mut g, next_g), direction));
        history.push(current.record);
        since_restart += 1;
        *steps += 1;
    }
}

/// A gauge along a search line, with its sampled objective and gradient.
struct LinePoint<R: PeriodicReal> {
    gauge: Vec<Matrix<R>>,
    sample: ObjectiveSample<R>,
    /// `phi'(a) = <G(U e^{aD}), D>`.
    slope: R,
}

#[allow(clippy::too_many_arguments)]
fn line_search<R: PeriodicReal>(
    ctx: &Context,
    objective: &dyn GaugeObjective<R>,
    gauge: &[Matrix<R>],
    current: &ObjectiveSample<R>,
    g: &[Matrix<R>],
    direction: &[Matrix<R>],
    first: R,
    tolerances: &Tolerances<R>,
) -> Result<Option<LinePoint<R>>> {
    let start = inner(g, direction);
    if start >= R::ZERO {
        return Ok(None);
    }
    let noise = tolerances.noise
        * if current.value.mag() > R::ONE {
            current.value.mag()
        } else {
            R::ONE
        };
    let ref_centers = current.spread.as_ref().map(|s| s.centers.as_slice());
    let at = |step: R| -> Result<LinePoint<R>> {
        let moved = gauge
            .iter()
            .zip(direction)
            .map(|(u, d)| unitary_step(&(d * Complex::new(step, R::ZERO))).map(|e| u * e))
            .collect::<Result<Vec<_>>>()?;
        let sample = objective.sample(ctx, &moved, ref_centers)?;
        let slope = inner(&sample.gradient, direction);
        Ok(LinePoint {
            gauge: moved,
            sample,
            slope,
        })
    };
    let downhill = |p: &LinePoint<R>| p.sample.value <= current.value + noise;
    let positive = |x: R| if x > R::ZERO { x } else { R::ZERO };
    let (mut lo, mut lo_slope, mut best): (R, R, Option<(R, LinePoint<R>)>) =
        (R::ZERO, start, None);
    let mut hi: Option<(R, R, bool)> = None;
    let mut step = first;
    for _ in 0..12 {
        let point = at(step)?;
        if !downhill(&point) {
            hi = Some((step, positive(point.slope), true));
            break;
        }
        if point.slope >= R::ZERO {
            hi = Some((step, point.slope, false));
            best = Some((step, point));
            break;
        }
        lo = step;
        lo_slope = point.slope;
        best = Some((step, point));
        step = step * R::constant(2.);
    }
    if let Some((mut high, mut high_slope, mut uphill)) = hi {
        for _ in 0..30 {
            if best
                .as_ref()
                .is_some_and(|(_, p)| p.slope.mag() <= R::constant(0.1) * start.mag())
            {
                break;
            }
            let span = high - lo;
            if span <= R::constant(1e-12) * first {
                break;
            }
            let trial = if uphill {
                lo + R::constant(0.25) * span
            } else {
                let secant = lo - lo_slope * span / (high_slope - lo_slope);
                let (low, up) = (lo + R::constant(0.1) * span, high - R::constant(0.1) * span);
                if secant < low {
                    low
                } else if secant > up {
                    up
                } else {
                    secant
                }
            };
            let point = at(trial)?;
            if !downhill(&point) {
                high = trial;
                high_slope = positive(point.slope);
                uphill = true;
            } else if point.slope >= R::ZERO {
                high = trial;
                high_slope = point.slope;
                uphill = false;
                if best
                    .as_ref()
                    .is_none_or(|(_, b)| point.slope.mag() < b.slope.mag())
                {
                    best = Some((trial, point));
                }
            } else {
                lo = trial;
                lo_slope = point.slope;
                best = Some((trial, point));
            }
        }
    }
    Ok(best.map(|(_, point)| point))
}

/// Refuses a band subspace that carries a Chern number: a subspace with `C != 0` on some lattice
/// plane has no exponentially localized Wannier functions (Thouless 1984; Brouder et al. 2007),
/// so its spread grows without bound as the mesh is refined. `along[k][j]` is the subspace link
/// from mesh point `k` to the next point along `G_j` (`None` for a direction of one point). The
/// Chern number of every plane with at least two points along both of its directions is taken on
/// every layer by the Berry plaquettes (`berry::links::lattice_field`).
pub fn chern_guard<R: PeriodicReal>(
    mesh: &MeshIndex,
    along: &[[Option<Matrix<R>>; 3]],
) -> Result<()> {
    if along.len() != mesh.points() {
        return Err(invalid("the Chern guard needs links at every mesh point"));
    }
    for normal in 0..3 {
        let [a, b] = [(normal + 1) % 3, (normal + 2) % 3];
        let (na, nb) = (mesh.size[a], mesh.size[b]);
        if na < 2 || nb < 2 {
            continue;
        }
        for layer in 0..mesh.size[normal] {
            let mut along_a = Vec::with_capacity(na * nb);
            let mut along_b = Vec::with_capacity(na * nb);
            for i in 0..na {
                for j in 0..nb {
                    let mut at = [0; 3];
                    at[a] = i;
                    at[b] = j;
                    at[normal] = layer;
                    let k = mesh.index(at);
                    for (direction, out) in [(a, &mut along_a), (b, &mut along_b)] {
                        let link = along[k][direction]
                            .as_ref()
                            .ok_or_else(|| invalid("the Chern guard is missing a link"))?;
                        out.push(links::link_phase(link, link_tolerance::<R>())?.0);
                    }
                }
            }
            let field = links::lattice_field(&along_a, &along_b, [na, nb])?;
            if field.chern != 0 {
                return Err(invalid(format!(
                    "the Wannier subspace has Chern number {} on the k plane normal to G_{normal} \
                     (layer {layer} of {}): it has no exponentially localized Wannier functions; \
                     use get_chern_number or the Wannier charge-center flow instead",
                    field.chern, mesh.size[normal]
                )));
            }
        }
    }
    Ok(())
}
