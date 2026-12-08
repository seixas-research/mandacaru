//! Polak–Ribiere+ nonlinear conjugate gradients with strong-Wolfe search.
use super::*;
pub(super) fn minimize<'p, T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    mut objective: impl FnMut(&[T]) -> Result<Probe<'p, T>>,
) -> Result<Outcome<T>> {
    let n = initial.len();
    let scalar = std::mem::size_of::<T>();
    let _work = ctx.reserve(product(&[n, scalar, 16])?)?;
    let _history = ctx.reserve(product(&[options.max_evaluations, scalar])?)?;
    let mut x = initial.to_vec();
    let first = objective(&x)?;
    let mut energy = first.checked_energy()?;
    let mut gradient = first.checked_gradient(n)?;
    let mut direction: Vec<_> = gradient.iter().map(|g| -*g).collect();
    let mut history = vec![energy];
    let mut steps = 0;
    let mut success = false;
    let mut message = "iteration budget exhausted".to_owned();
    loop {
        if max_magnitude(&gradient) <= options.tolerance_or_default() {
            success = true;
            message = "gradient converged".into();
            break;
        }
        if steps >= options.max_iterations {
            break;
        }
        if history.len() >= options.max_evaluations {
            message = "evaluation budget exhausted".into();
            break;
        }
        if dot(&direction, &gradient) >= -T::constant(1e-12) * dot(&gradient, &gradient) {
            direction = gradient.iter().map(|g| -*g).collect();
        }
        let slope = dot(&direction, &gradient);
        let mut alpha = T::ONE;
        let mut lower = T::ZERO;
        let mut upper = None;
        let mut low_value = energy;
        let mut accepted = None;
        for _ in 0..80 {
            if history.len() >= options.max_evaluations {
                break;
            }
            let next: Vec<_> = x
                .iter()
                .zip(&direction)
                .map(|(x, p)| *x + alpha * *p)
                .collect();
            let probe = objective(&next)?;
            let value = probe.checked_energy()?;
            history.push(value);
            let noise = T::constant(4.) * T::EPS * larger(energy.mag(), T::ONE);
            if value > energy + T::constant(1e-4) * alpha * slope + noise
                || (lower > T::ZERO && value > low_value + noise)
            {
                upper = Some(alpha);
            } else {
                // The strong-Wolfe curvature test is the first reader of the gradient: a trial the
                // energy sends to `upper` never computes it.
                let mut pending = Pending::new(probe, n);
                let derivative = dot(pending.gradient()?, &direction);
                if derivative.mag() <= -T::constant(0.1) * slope {
                    accepted = Some((next, value, pending.into_gradient()?));
                    break;
                }
                if derivative >= T::ZERO {
                    upper = Some(alpha);
                } else {
                    lower = alpha;
                    low_value = value;
                }
            }
            let next = upper.map_or(alpha * T::constant(2.), |hi| {
                T::constant(0.5) * (lower + hi)
            });
            if next == alpha || !next.is_finite_value() {
                break;
            }
            alpha = next;
        }
        let Some((next, value, g)) = accepted else {
            message = if history.len() >= options.max_evaluations {
                "evaluation budget exhausted"
            } else {
                "line search failed"
            }
            .into();
            break;
        };
        let beta = larger(
            g.iter()
                .zip(&gradient)
                .map(|(a, b)| *a * (*a - *b))
                .fold(-T::ZERO, |sum, term| sum + term)
                / dot(&gradient, &gradient),
            T::ZERO,
        );
        direction = g
            .iter()
            .zip(&direction)
            .map(|(g, p)| -*g + beta * *p)
            .collect();
        x = next;
        energy = value;
        gradient = g;
        steps += 1;
    }
    Ok(Outcome {
        parameters: x,
        energy,
        history,
        steps,
        success,
        message,
        hessian: None,
        interrupted: None,
    })
}
