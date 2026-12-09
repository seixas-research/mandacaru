//! Simultaneous-perturbation stochastic approximation with seeded gains.
//!
//! Two forms, chosen by `Options::track_best`:
//!
//! * `true` (default, the state-vector form): one initial evaluation, then
//!   three per iteration, the two perturbed points and the updated point. The
//!   returned point is the lowest energy among the initial and the updated
//!   points. At most `3 * max_iterations + 1` evaluations.
//! * `false` (the strict two-evaluation form for hardware): one initial
//!   evaluation, then the two perturbed points only; the updated point is
//!   never evaluated. The returned point is the lowest energy among the
//!   points actually evaluated, the initial point and the perturbed trial
//!   points. At most `2 * max_iterations + 1` evaluations.
//!
//! Both are further capped by `Options::max_evaluations`. With
//! `Options::tolerance == None` the five-calm-steps convergence test is off,
//! so a run always uses its whole iteration budget.
use super::*;
/// Most evaluations one run can request. Lives beside the loop so the two
/// cannot drift apart.
pub(super) fn evaluation_bound(options: &Options) -> usize {
    let per_iteration = if options.track_best { 3 } else { 2 };
    options
        .max_iterations
        .saturating_mul(per_iteration)
        .saturating_add(1)
        .min(options.max_evaluations)
}
fn random<T: Scalar>(state: &mut u64) -> T {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    if (z ^ (z >> 31)) >> 63 == 0 {
        T::ONE
    } else {
        -T::ONE
    }
}
pub(super) fn minimize<'p, T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    mut objective: impl FnMut(&[T]) -> Result<Probe<'p, T>>,
) -> Result<Outcome<T>> {
    let n = initial.len();
    let scalar = std::mem::size_of::<T>();
    let _work = ctx.reserve(product(&[n, scalar, 12])?)?;
    let _history = ctx.reserve(product(&[options.max_evaluations, scalar])?)?;
    let mut x = initial.to_vec();
    let mut best_energy = objective(&x)?.checked_energy()?;
    let mut best = x.clone();
    let mut history = vec![best_energy];
    let mut seed = options.seed;
    let mut calm = 0;
    let mut steps = 0;
    let mut success = n == 0;
    let mut message = if success {
        "empty parameter vector"
    } else {
        "iteration budget exhausted"
    }
    .to_owned();
    for k in 0..if n == 0 { 0 } else { options.max_iterations } {
        let per_iteration = if options.track_best { 3 } else { 2 };
        if history.len().saturating_add(per_iteration) > options.max_evaluations {
            message = "evaluation budget exhausted".into();
            break;
        }
        let ak = T::constant(0.2)
            / (T::constant(k as f64)
                + T::ONE
                + T::constant(0.1) * T::constant(options.max_iterations as f64))
            .powf(T::constant(0.602));
        let ck = T::constant(0.1) / (T::constant(k as f64) + T::ONE).powf(T::constant(0.101));
        let delta: Vec<T> = (0..n).map(|_| random::<T>(&mut seed)).collect();
        let mut values = [T::ZERO; 2];
        for (sign, out) in [T::ONE, -T::ONE].into_iter().zip(&mut values) {
            let trial: Vec<_> = x
                .iter()
                .zip(&delta)
                .map(|(x, d)| *x + sign * ck * *d)
                .collect();
            let value = objective(&trial)?.checked_energy()?;
            history.push(value);
            *out = value;
            if !options.track_best && value < best_energy {
                best_energy = value;
                best = trial;
            }
        }
        let estimate = (values[0] - values[1]) / (T::constant(2.) * ck);
        let step = ak * estimate;
        for (x, d) in x.iter_mut().zip(delta) {
            *x -= step * d;
        }
        steps += 1;
        if options.track_best {
            let value = objective(&x)?.checked_energy()?;
            history.push(value);
            if value < best_energy {
                best_energy = value;
                best.clone_from(&x);
            }
        }
        calm = if options
            .calm_tolerance::<T>()
            .is_some_and(|t| step.mag() * T::constant(n as f64).root() < t)
        {
            calm + 1
        } else {
            0
        };
        if calm >= options.patience {
            success = true;
            message = "consecutive SPSA updates converged".into();
            break;
        }
    }
    Ok(Outcome {
        parameters: best,
        energy: best_energy,
        history,
        steps,
        success,
        message,
        hessian: None,
        interrupted: None,
    })
}
