//! Zero-constraint SLSQP: least-squares quadratic steps and damped BFGS Hessians.
use super::*;
use nalgebra::{DMatrix, DVector};

pub(super) fn minimize<'p, T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    start: Option<&[T]>,
    mut objective: impl FnMut(&[T]) -> Result<Probe<'p, T>>,
) -> Result<Outcome<T>> {
    let n = initial.len();
    let scalar = std::mem::size_of::<T>();
    let _work = ctx.reserve(
        product(&[n, n, scalar, 5])?
            .checked_add(product(&[n, scalar, 16])?)
            .ok_or(Error::Overflow)?,
    )?;
    let _history = ctx.reserve(product(&[options.max_evaluations, scalar])?)?;
    let mut x = initial.to_vec();
    let first = objective(&x)?;
    let mut energy = first.checked_energy()?;
    let mut gradient = first.checked_gradient(n)?;
    let mut history = vec![energy];
    let mut hessian = match start {
        None => DMatrix::<T>::identity(n, n),
        Some(values) => {
            if values.len() != n * n || values.iter().any(|v| !v.is_finite_value()) {
                return Err(Error::Invalid(
                    "the carried Hessian must be finite and n x n for the n parameters".into(),
                ));
            }
            DMatrix::from_row_slice(n, n, values)
        }
    };
    let mut steps = 0;
    let mut success = false;
    let mut message = "iteration budget exhausted".to_owned();
    loop {
        if max_magnitude(&gradient) <= options.tolerance_or_default() {
            success = true;
            message = "stationarity converged".into();
            break;
        }
        if steps >= options.max_iterations {
            break;
        }
        if history.len() >= options.max_evaluations {
            message = "evaluation budget exhausted".into();
            break;
        }
        let factor = match hessian.clone().cholesky() {
            Some(f) => f,
            None => {
                hessian = DMatrix::identity(n, n);
                hessian
                    .clone()
                    .cholesky()
                    .ok_or_else(|| Error::Kernel("identity Cholesky failed".into()))?
            }
        };
        let direction = factor.solve(&DVector::from_iterator(n, gradient.iter().map(|v| -*v)));
        let slope = dot(direction.as_slice(), &gradient);
        let mut alpha = T::ONE;
        let mut accepted = None;
        for _ in 0..60 {
            if history.len() >= options.max_evaluations {
                break;
            }
            let next: Vec<_> = x
                .iter()
                .zip(direction.iter())
                .map(|(x, p)| *x + alpha * *p)
                .collect();
            let probe = objective(&next)?;
            let value = probe.checked_energy()?;
            history.push(value);
            let roundoff = T::constant(4.) * T::EPS * larger(energy.mag(), T::ONE);
            // The test reads the energy alone: only an accepted point's gradient is computed, and
            // a rejected trial's state is dropped here, before the next one is prepared.
            if value <= energy + T::constant(0.1) * alpha * slope + roundoff {
                accepted = Some((next, value, probe.checked_gradient(n)?));
                break;
            }
            alpha *= T::constant(0.5);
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
        let s = DVector::from_iterator(n, next.iter().zip(&x).map(|(a, b)| *a - *b));
        let y = DVector::from_iterator(n, g.iter().zip(&gradient).map(|(a, b)| *a - *b));
        let bs = &hessian * &s;
        let sbs = s.dot(&bs);
        let sy = s.dot(&y);
        if sbs > T::TINY {
            let theta = if sy >= T::constant(0.2) * sbs {
                T::ONE
            } else {
                T::constant(0.8) * sbs / (sbs - sy)
            };
            let r = y * theta + &bs * (T::ONE - theta);
            let sr = s.dot(&r);
            if sr > T::TINY {
                hessian += (&r * r.transpose()) / sr - (&bs * bs.transpose()) / sbs;
            }
        }
        steps += 1;
        let step_size = s.iter().fold(T::ZERO, |a, v| larger(a, v.mag()));
        let tolerance = options.tolerance_or_default::<T>();
        let small = (value - energy).mag() <= tolerance && step_size <= tolerance.root();
        x = next;
        energy = value;
        gradient = g;
        if small {
            success = true;
            message = "function and step converged".into();
            break;
        }
    }
    Ok(Outcome {
        parameters: x,
        energy,
        history,
        steps,
        success,
        message,
        hessian: Some(
            (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|index| hessian[index])
                .collect(),
        ),
        interrupted: None,
    })
}
