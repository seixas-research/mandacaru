//! Model-free Jacobi orbital localization kernels (`Foster-Boys` and `Pipek-Mezey`).
//!
//! Operates purely on symmetric real matrices in orbital space (`DMatrix<T>`, `T` the scalar of
//! the calculation), leaving all AO/PAW/grid physics in the caller crates (`molecular`,
//! `periodic`). The thresholds of the angle search are literals rounded once to `T`.
use super::invalid;
use crate::{Real, Result};
use nalgebra::{ComplexField, DMatrix};
use std::f64::consts::FRAC_PI_4;

/// Output of an orbital Jacobi localization sweep.
#[derive(Clone, Debug)]
pub struct JacobiResult<T = f64> {
    pub rotation: DMatrix<T>,
    pub objective: T,
    pub sweeps: usize,
    pub converged: bool,
}

/// The larger of two numbers (`max`, which is ambiguous between the traits a generic scalar
/// carries).
fn larger<T: Real>(a: T, b: T) -> T {
    if a > b {
        a
    } else {
        b
    }
}

fn apply_jacobi_pair<T: Real>(
    matrices: &mut [DMatrix<T>],
    rotation: &mut DMatrix<T>,
    i: usize,
    j: usize,
    angle: T,
) {
    let n = rotation.nrows();
    let (s, q) = (ComplexField::sin(angle), ComplexField::cos(angle));
    for m in matrices {
        for k in 0..n {
            let (a, b) = (m[(i, k)], m[(j, k)]);
            m[(i, k)] = q * a + s * b;
            m[(j, k)] = -s * a + q * b;
        }
        for k in 0..n {
            let (a, b) = (m[(k, i)], m[(k, j)]);
            m[(k, i)] = q * a + s * b;
            m[(k, j)] = -s * a + q * b;
        }
    }
    for k in 0..n {
        let (a, b) = (rotation[(k, i)], rotation[(k, j)]);
        rotation[(k, i)] = q * a + s * b;
        rotation[(k, j)] = -s * a + q * b;
    }
}

fn validate_square_set<T: Real>(matrices: &[DMatrix<T>], what: &str) -> Result<usize> {
    let Some(first) = matrices.first() else {
        return Err(invalid(format!(
            "{what} needs at least one operator matrix"
        )));
    };
    let n = first.nrows();
    if matrices
        .iter()
        .any(|m| m.nrows() != n || m.ncols() != n || m.iter().any(|v| !v.is_finite_value()))
    {
        return Err(invalid(format!(
            "{what} matrices must be square, finite, and matching size"
        )));
    }
    Ok(n)
}

/// Optimal 2x2 angle maximizing `sum_A [(M^A_{ii})^4 + (M^A_{jj})^4]`.
fn quartic_pair_angle<T: Real>(matrices: &[DMatrix<T>], i: usize, j: usize) -> T {
    let (zero, half) = (T::ZERO, T::constant(0.5));
    let (two, four, twelve) = (T::constant(2.), T::constant(4.), T::constant(12.));
    let eval_d1_d2 = |gamma: T| -> (T, T, T) {
        let (s2, c2) = (
            ComplexField::sin(two * gamma),
            ComplexField::cos(two * gamma),
        );
        let mut f = zero;
        let mut df = zero;
        let mut d2f = zero;
        for m in matrices {
            let avg = half * (m[(i, i)] + m[(j, j)]);
            let diff = half * (m[(i, i)] - m[(j, j)]);
            let off = half * (m[(i, j)] + m[(j, i)]);
            let d = diff * c2 + off * s2;
            let d1 = -two * diff * s2 + two * off * c2;
            let d2 = -four * d;
            let qp = avg + d;
            let qm = avg - d;
            f += ComplexField::powi(qp, 4) + ComplexField::powi(qm, 4);
            df += four * (ComplexField::powi(qp, 3) - ComplexField::powi(qm, 3)) * d1;
            d2f += twelve * (qp * qp + qm * qm) * d1 * d1
                + four * (ComplexField::powi(qp, 3) - ComplexField::powi(qm, 3)) * d2;
        }
        (f, df, d2f)
    };
    let (base_f, _, _) = eval_d1_d2(zero);
    // Sample 8 points in (-pi/4, pi/4] to capture any multi-peaked quartic landscape cleanly.
    let mut best_g = zero;
    let mut best_f = base_f;
    for k in -3..=4 {
        let g = T::constant((k as f64 / 4.) * FRAC_PI_4);
        let (f, _, _) = eval_d1_d2(g);
        if f > best_f {
            best_f = f;
            best_g = g;
        }
    }
    let (derivative_stop, curvature_stop) = (T::constant(1e-13), T::constant(-1e-12));
    let (reach, step_size) = (T::constant(0.2), T::constant(1e-3));
    let mut g = best_g;
    for _ in 0..16 {
        let (_, df, d2f) = eval_d1_d2(g);
        if df.mag() < derivative_stop {
            break;
        }
        if d2f < curvature_stop {
            let raw = -df / d2f;
            let step = if raw < -reach {
                -reach
            } else if raw > reach {
                reach
            } else {
                raw
            };
            let trial = g + step;
            let (f_trial, _, _) = eval_d1_d2(trial);
            let (f_curr, _, _) = eval_d1_d2(g);
            if f_trial >= f_curr {
                g = trial;
                continue;
            }
        }
        let g_step = step_size * df.sgn();
        let (f_try, _, _) = eval_d1_d2(g + g_step);
        let (f_curr, _, _) = eval_d1_d2(g);
        if f_try > f_curr {
            g += g_step;
        } else {
            break;
        }
    }
    let (f_final, _, _) = eval_d1_d2(g);
    if f_final <= base_f + T::constant(1e-15) {
        zero
    } else {
        g
    }
}

fn quadratic_pair_angle<T: Real>(matrices: &[DMatrix<T>], i: usize, j: usize) -> T {
    let (half, quarter) = (T::constant(0.5), T::constant(0.25));
    let mut aa = T::ZERO;
    let mut bb = T::ZERO;
    for m in matrices {
        let a = half * (m[(i, j)] + m[(j, i)]);
        let b = m[(i, i)] - m[(j, j)];
        aa += a * a - quarter * b * b;
        bb += a * b;
    }
    let stop = T::constant(1e-14);
    if aa.mag() < stop && bb.mag() < stop {
        T::ZERO
    } else {
        quarter * nalgebra::RealField::atan2(bb, -aa)
    }
}

fn jacobi_maximize<T: Real>(
    matrices: &mut [DMatrix<T>],
    exponent: usize,
    max_iterations: usize,
    tolerance: T,
    what: &str,
) -> Result<JacobiResult<T>> {
    let n = validate_square_set(matrices, what)?;
    if ![2, 4].contains(&exponent) {
        return Err(invalid(format!(
            "{what} exponent must be 2 or 4; got {exponent}"
        )));
    }
    if max_iterations == 0 || !tolerance.is_finite_value() || tolerance <= T::ZERO {
        return Err(invalid(format!("invalid {what} options")));
    }
    let mut rotation = DMatrix::identity(n, n);
    let mut converged = false;
    let mut sweeps = 0;
    for sweep in 0..max_iterations {
        sweeps = sweep + 1;
        let mut largest = T::ZERO;
        for i in 0..n {
            for j in i + 1..n {
                let angle = if exponent == 2 {
                    quadratic_pair_angle(matrices, i, j)
                } else {
                    quartic_pair_angle(matrices, i, j)
                };
                largest = larger(largest, angle.mag());
                if angle.mag() < tolerance {
                    continue;
                }
                apply_jacobi_pair(matrices, &mut rotation, i, j, angle);
            }
        }
        if largest < tolerance {
            converged = true;
            break;
        }
    }
    let p = exponent as i32;
    // The sums start from negative zero, as `Iterator::sum` does, so a float64 objective keeps
    // its bits.
    let mut objective = -T::ZERO;
    for i in 0..n {
        let mut inner = -T::ZERO;
        for m in matrices.iter() {
            inner += ComplexField::powi(m[(i, i)], p);
        }
        objective += inner;
    }
    Ok(JacobiResult {
        rotation,
        objective,
        sweeps,
        converged,
    })
}

/// Second-order ascent of `sum_A sum_i (M^A_{ii})^2` from the frame `matrices` are in. Pair
/// rotations converge linearly, so a maximum with a soft mode (near-equivalent orbitals about a
/// molecular axis) outlasts any sweep limit; here each step solves the full Hessian, along every
/// mode with the size of its curvature (so uphill at a saddle, and not at all along an exactly
/// flat direction, whose gradient is zero). Converged when the gradient is below `tolerance`
/// times the operators' spread (their size about their mean diagonal, which no origin shifts).
fn newton_maximize<T: Real>(
    matrices: &mut [DMatrix<T>],
    result: &mut JacobiResult<T>,
    tolerance: T,
) -> Result<()> {
    let n = result.rotation.nrows();
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
        .collect();
    let np = pairs.len();
    let half = T::constant(0.5);
    let two = T::constant(2.);
    let value = |set: &[DMatrix<T>]| {
        set.iter().fold(T::ZERO, |sum, m| {
            (0..n).fold(sum, |s, i| s + m[(i, i)] * m[(i, i)])
        })
    };
    let spread = matrices.iter().fold(T::ONE, |sum, m| {
        let mean = (0..n).fold(T::ZERO, |s, i| s + m[(i, i)]) / T::constant(n as f64);
        (0..n * n).fold(sum, |s, k| {
            let (i, j) = (k / n, k % n);
            let v = if i == j { m[(i, i)] - mean } else { m[(i, j)] };
            s + v * v
        })
    });
    for _ in 0..50 {
        let symmetric: Vec<DMatrix<T>> = matrices
            .iter()
            .map(|m| DMatrix::from_fn(n, n, |i, j| half * (m[(i, j)] + m[(j, i)])))
            .collect();
        let mut gradient = vec![T::ZERO; np];
        let mut hessian = DMatrix::<T>::zeros(np, np);
        for m in &symmetric {
            for (r, &(p, q)) in pairs.iter().enumerate() {
                gradient[r] += two * two * m[(p, q)] * (m[(q, q)] - m[(p, p)]);
            }
            // `[M, E_r]`, `E_r` the generator of pair `r`; its diagonal is `(-2, 2) M_pq`.
            let commutator = |(p, q): (usize, usize), a: usize, b: usize| {
                let mut v = T::ZERO;
                if b == q {
                    v += m[(a, p)];
                }
                if b == p {
                    v -= m[(a, q)];
                }
                if a == p {
                    v -= m[(q, b)];
                }
                if a == q {
                    v += m[(p, b)];
                }
                v
            };
            let diagonal = |(p, q): (usize, usize), i: usize| {
                if i == p {
                    -two * m[(p, q)]
                } else if i == q {
                    two * m[(p, q)]
                } else {
                    T::ZERO
                }
            };
            for (r, &first) in pairs.iter().enumerate() {
                for (s, &second) in pairs.iter().enumerate().skip(r) {
                    let squares = (0..n).fold(T::ZERO, |sum, i| {
                        sum + diagonal(first, i) * diagonal(second, i)
                    });
                    let curvature = |x: (usize, usize), y: (usize, usize)| {
                        two * (m[(y.1, y.1)] - m[(y.0, y.0)]) * commutator(x, y.0, y.1)
                    };
                    let entry = two * squares + curvature(first, second) + curvature(second, first);
                    hessian[(r, s)] += entry;
                    if r != s {
                        hessian[(s, r)] += entry;
                    }
                }
            }
        }
        let largest = gradient.iter().fold(T::ZERO, |a, g| larger(a, g.mag()));
        if largest <= tolerance * spread {
            result.converged = true;
            break;
        }
        let (curvatures, modes) = crate::linalg::real_eigen(hessian)?;
        let stiffest = curvatures.iter().fold(T::ONE, |a, c| larger(a, c.mag()));
        let floor = stiffest * <T as Real>::EPS * T::constant(np as f64);
        let mut step = vec![T::ZERO; np];
        for (k, curvature) in curvatures.iter().enumerate() {
            let along = (0..np).fold(T::ZERO, |s, r| s + modes[(r, k)] * gradient[r]);
            let size = along / larger(curvature.mag(), floor);
            for r in 0..np {
                step[r] += modes[(r, k)] * size;
            }
        }
        let reach = T::constant(0.3);
        let longest = step.iter().fold(T::ZERO, |a, v| larger(a, v.mag()));
        let mut scale = if longest > reach {
            reach / longest
        } else {
            T::ONE
        };
        let before = value(matrices);
        let slack = before.mag() * <T as Real>::EPS * T::constant(16.);
        let mut accepted = false;
        for _ in 0..30 {
            // The Cayley transform of the generator: exactly orthogonal, `exp(K)` to second
            // order.
            let mut k = DMatrix::<T>::zeros(n, n);
            for (r, &(p, q)) in pairs.iter().enumerate() {
                k[(p, q)] = half * scale * step[r];
                k[(q, p)] = -k[(p, q)];
            }
            let identity = DMatrix::<T>::identity(n, n);
            let Some(inverse) = (&identity - &k).try_inverse() else {
                return Err(invalid("the localization rotation is singular"));
            };
            let turn = inverse * (&identity + &k);
            let trial: Vec<DMatrix<T>> = matrices
                .iter()
                .map(|m| turn.transpose() * m * &turn)
                .collect();
            if value(&trial) >= before - slack {
                matrices.clone_from_slice(&trial);
                result.rotation = &result.rotation * turn;
                accepted = true;
                break;
            }
            scale *= half;
        }
        result.sweeps += 1;
        if !accepted {
            break;
        }
    }
    result.objective = value(matrices);
    Ok(())
}

/// Jacobi Foster-Boys localization maximizing `sum_i sum_a (r^a_{ii})^2` over orthonormal pairs,
/// finished by second-order steps (`newton_maximize`) when the sweeps run out.
/// Mutates `coords` into the rotated frame; returns the orthogonal rotation `U` (`C' = C U`).
pub fn boys<T: Real>(
    coords: &mut [DMatrix<T>],
    max_iterations: usize,
    tolerance: T,
) -> Result<JacobiResult<T>> {
    let mut result = jacobi_maximize(
        coords,
        2,
        max_iterations,
        tolerance,
        "Foster-Boys localization",
    )?;
    if !result.converged {
        newton_maximize(coords, &mut result, tolerance)?;
    }
    Ok(result)
}

/// Jacobi Pipek-Mezey localization maximizing `sum_i sum_A (q^A_{ii})^p` (`exponent` 2 or 4)
/// over symmetric atomic population matrices `populations[A]`.
pub fn pipek_mezey<T: Real>(
    populations: &mut [DMatrix<T>],
    exponent: usize,
    max_iterations: usize,
    tolerance: T,
) -> Result<JacobiResult<T>> {
    jacobi_maximize(
        populations,
        exponent,
        max_iterations,
        tolerance,
        "Pipek-Mezey localization",
    )
}
