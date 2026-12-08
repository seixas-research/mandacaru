//! Simplex search and unconstrained COBYLA linear-model trust regions.
use super::*;
use nalgebra::{DMatrix, DVector};

struct Sample<T: Scalar> {
    x: Vec<T>,
    value: T,
}
fn evaluate<'p, T: Scalar>(
    x: Vec<T>,
    options: &Options,
    history: &mut Vec<T>,
    objective: &mut impl FnMut(&[T]) -> Result<Probe<'p, T>>,
) -> Result<Option<Sample<T>>> {
    if history.len() >= options.max_evaluations {
        return Ok(None);
    }
    let value = objective(&x)?.checked_energy()?;
    history.push(value);
    Ok(Some(Sample { x, value }))
}
pub(super) fn minimize<'p, T: Scalar>(
    ctx: &Context,
    initial: &[T],
    options: &Options,
    mut objective: impl FnMut(&[T]) -> Result<Probe<'p, T>>,
) -> Result<Outcome<T>> {
    let n = initial.len();
    let scalar = std::mem::size_of::<T>();
    let _work = ctx.reserve(product(&[
        n.checked_add(1).ok_or(Error::Overflow)?,
        n.max(1),
        scalar,
        12,
    ])?)?;
    let _history = ctx.reserve(product(&[options.max_evaluations, scalar])?)?;
    let mut history = Vec::new();
    let first =
        evaluate(initial.to_vec(), options, &mut history, &mut objective)?.ok_or_else(|| {
            Error::Invalid("evaluation budget exhausted before initial sample".into())
        })?;
    if n == 0 || options.max_iterations == 0 {
        return Ok(Outcome {
            parameters: first.x,
            energy: first.value,
            history,
            steps: 0,
            success: n == 0,
            message: if n == 0 {
                "empty parameter vector"
            } else {
                "iteration budget exhausted"
            }
            .into(),
            hessian: None,
            interrupted: None,
        });
    }
    let cobyla = options.method == Method::Cobyla;
    let mut radius = T::constant(0.5);
    let mut simplex = vec![first];
    for i in 0..n {
        let mut x = initial.to_vec();
        let step = if cobyla {
            radius
        } else if x[i] == T::ZERO {
            T::constant(0.00025)
        } else {
            T::constant(0.05) * x[i].mag()
        };
        x[i] += step;
        if let Some(point) = evaluate(x, options, &mut history, &mut objective)? {
            simplex.push(point);
        } else {
            break;
        }
    }
    let mut steps = 0;
    let mut success = false;
    let mut failures = 0;
    let mut message = "iteration budget exhausted".to_owned();
    while simplex.len() == n + 1 && steps < options.max_iterations {
        simplex.sort_by(|a, b| a.value.total_order(b.value));
        if history.len() >= options.max_evaluations {
            message = "evaluation budget exhausted".into();
            break;
        }
        if cobyla {
            if radius <= options.tolerance_or_default() {
                success = true;
                message = "linear-model trust region converged".into();
                break;
            }
            let mut distances: Vec<_> = simplex[1..]
                .iter()
                .map(|s| {
                    s.x.iter()
                        .zip(&simplex[0].x)
                        .map(|(a, b)| (*a - *b).powi(2))
                        .fold(-T::ZERO, |sum, term| sum + term)
                        .root()
                })
                .collect();
            let mut matrix = DMatrix::from_fn(n, n, |i, j| simplex[i + 1].x[j] - simplex[0].x[j]);
            let mut delta =
                DVector::from_iterator(n, simplex[1..].iter().map(|s| s.value - simplex[0].value));
            let mut model = matrix.clone().lu().solve(&delta);
            if model.is_none()
                || distances
                    .iter()
                    .any(|d| *d < T::constant(0.1) * radius || *d > T::constant(4.) * radius)
            {
                let center = simplex[0].x.clone();
                for i in 0..n {
                    let mut x = center.clone();
                    x[i] += radius;
                    if let Some(point) = evaluate(x, options, &mut history, &mut objective)? {
                        simplex[i + 1] = point;
                    } else {
                        break;
                    }
                }
                if history.len() >= options.max_evaluations {
                    message = "evaluation budget exhausted".into();
                    break;
                }
                matrix = DMatrix::from_fn(n, n, |i, j| simplex[i + 1].x[j] - simplex[0].x[j]);
                delta = DVector::from_iterator(
                    n,
                    simplex[1..].iter().map(|s| s.value - simplex[0].value),
                );
                model = matrix.clone().lu().solve(&delta);
                distances.clear();
            }
            let Some(model) = model else {
                radius *= T::constant(0.5);
                continue;
            };
            let norm = model.norm();
            if !norm.is_finite_value() {
                return Err(Error::Kernel("nonfinite COBYLA linear model".into()));
            }
            if norm <= T::TINY {
                radius *= T::constant(0.5);
                continue;
            }
            let step = -model * (radius / norm);
            let x: Vec<_> = simplex[0]
                .x
                .iter()
                .zip(step.iter())
                .map(|(x, d)| *x + *d)
                .collect();
            let Some(trial) = evaluate(x, options, &mut history, &mut objective)? else {
                message = "evaluation budget exhausted".into();
                break;
            };
            let improvement = simplex[0].value - trial.value;
            let coefficients = matrix.transpose().lu().solve(&step);
            let replace = if improvement > T::ZERO {
                n
            } else if let Some(c) = coefficients {
                (0..n).fold(
                    0,
                    |best, i| {
                        if c[i].mag() > c[best].mag() {
                            i
                        } else {
                            best
                        }
                    },
                ) + 1
            } else {
                n
            };
            simplex[replace] = trial;
            steps += 1;
            if improvement > T::ZERO {
                failures = 0;
            } else {
                failures += 1;
            }
            if failures > n {
                radius *= T::constant(0.5);
                failures = 0;
            }
        } else {
            let spread = simplex[1..]
                .iter()
                .flat_map(|s| s.x.iter().zip(&simplex[0].x).map(|(a, b)| (*a - *b).mag()))
                .fold(T::ZERO, larger);
            if spread <= options.tolerance_or_default()
                && (simplex[n].value - simplex[0].value).mag() <= options.tolerance_or_default()
            {
                success = true;
                message = "simplex converged".into();
                break;
            }
            let center: Vec<_> = (0..n)
                .map(|j| {
                    simplex[..n]
                        .iter()
                        .map(|s| s.x[j])
                        .fold(-T::ZERO, |sum, term| sum + term)
                        / T::constant(n as f64)
                })
                .collect();
            let trial = |factor: T| {
                center
                    .iter()
                    .zip(&simplex[n].x)
                    .map(|(a, b)| *a + factor * (*a - *b))
                    .collect::<Vec<_>>()
            };
            let Some(reflected) = evaluate(
                trial(T::ONE),
                options,
                &mut history,
                &mut objective,
            )?
            else {
                message = "evaluation budget exhausted".into();
                break;
            };
            if reflected.value < simplex[0].value {
                let expanded = evaluate(
                    trial(T::constant(2.)),
                    options,
                    &mut history,
                    &mut objective,
                )?;
                simplex[n] = expanded
                    .filter(|s| s.value < reflected.value)
                    .unwrap_or(reflected);
            } else if reflected.value < simplex[n - 1].value {
                simplex[n] = reflected;
            } else {
                let outside = reflected.value < simplex[n].value;
                let contracted = evaluate(
                    trial(T::constant(if outside { 0.5 } else { -0.5 })),
                    options,
                    &mut history,
                    &mut objective,
                )?;
                if let Some(c) = contracted.filter(|c| {
                    c.value
                        < if outside {
                            reflected.value
                        } else {
                            simplex[n].value
                        }
                }) {
                    simplex[n] = c;
                } else {
                    let best = simplex[0].x.clone();
                    for point in simplex.iter_mut().skip(1) {
                        let x = point
                            .x
                            .iter()
                            .zip(&best)
                            .map(|(x, b)| T::constant(0.5) * (*x + *b))
                            .collect();
                        if let Some(new) = evaluate(x, options, &mut history, &mut objective)? {
                            *point = new;
                        } else {
                            break;
                        }
                    }
                }
            }
            steps += 1;
        }
    }
    simplex.sort_by(|a, b| a.value.total_order(b.value));
    if !success && history.len() >= options.max_evaluations {
        message = "evaluation budget exhausted".into();
    }
    let best = simplex.remove(0);
    Ok(Outcome {
        parameters: best.x,
        energy: best.value,
        history,
        steps,
        success,
        message,
        hessian: None,
        interrupted: None,
    })
}
