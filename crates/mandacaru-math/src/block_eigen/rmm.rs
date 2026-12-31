//! The residual-minimization method with direct inversion in the iterative subspace (RMM-DIIS)
//! for the lowest roots of a [`HermitianPair`]: the band solver of a plane-wave calculation that
//! starts from nearly converged vectors (the previous self-consistent iteration's).
//!
//! One sweep rotates the block to its Ritz vectors (the subspace problem of the block alone),
//! then corrects every open root on its own. A root takes a trial step `x + l K r` along the
//! preconditioned residual with the step `l` that minimizes the residual norm along it, and then
//! `DIIS_STEPS - 1` steps of the inverse-subspace extrapolation: the coefficients `a_i`,
//! `sum a_i = 1`, that minimize `|sum a_i r_i|` over the stored trial vectors `x_i` and their
//! residuals `r_i = (H - e_i S) x_i`, the next vector being `sum a_i x_i + l K sum a_i r_i`. The
//! operator is applied to all open roots at once, so a sweep costs `DIIS_STEPS` applications of
//! `H` and of `S` to the open block. The method keeps no search basis; it does not resolve a
//! root the start block lacks, which is why [`super::lowest`] first brings the vectors near.

use super::{hermitized, invalid, subspace, HermitianPair, Options, Solution, Stop, FLOOR_UNITS};
use crate::{gemm::complex_matmul, Context, Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Steps of one sweep: the trial step and the extrapolations after it.
const DIIS_STEPS: usize = 3;
/// Maximum absolute DIIS extrapolation coefficient accepted before falling back to the latest step.
const MAX_DIIS_WEIGHT: f64 = 1e4;
/// Maximum absolute trial step magnitude `|lambda|` along the preconditioned residual.
const MAX_TRIAL_STEP: f64 = 10.0;

/// The Rayleigh quotient `Re <x|H x> / Re <x|S x>` of column `j` of the block.
fn quotient<T: Real>(
    x: &DMatrix<Complex<T>>,
    hx: &DMatrix<Complex<T>>,
    sx: &DMatrix<Complex<T>>,
    j: usize,
) -> T {
    let top = x
        .column(j)
        .iter()
        .zip(hx.column(j).iter())
        .fold(T::ZERO, |a, (x, h)| a + (x.conj() * *h).re);
    let bottom = x
        .column(j)
        .iter()
        .zip(sx.column(j).iter())
        .fold(T::ZERO, |a, (x, s)| a + (x.conj() * *s).re);
    top / bottom
}

/// `Re <a|b>` of two columns.
fn dot<T: Real>(a: &[Complex<T>], b: &[Complex<T>]) -> T {
    a.iter()
        .zip(b)
        .fold(T::ZERO, |sum, (x, y)| sum + (x.conj() * *y).re)
}

/// The coefficients of the inverse-subspace extrapolation of the residuals `residuals`:
/// `sum a = 1`, `|sum a r|` least; `None` when the system is singular, unbounded, or fails to
/// reduce the residual norm relative to the smallest stored residual.
fn extrapolation<T: Real>(residuals: &[Vec<Complex<T>>]) -> Option<Vec<T>> {
    let k = residuals.len();
    let size = k + 1;
    let mut system = DMatrix::<Complex<T>>::zeros(size, size);
    let mut min_diag = T::constant(f64::INFINITY);
    for i in 0..k {
        for j in 0..k {
            let d = dot(&residuals[i], &residuals[j]);
            system[(i, j)] = Complex::new(d, T::ZERO);
            if i == j && d < min_diag {
                min_diag = d;
            }
        }
        system[(i, k)] = Complex::new(T::ONE, T::ZERO);
        system[(k, i)] = Complex::new(T::ONE, T::ZERO);
    }
    let mut rhs = DMatrix::<Complex<T>>::zeros(size, 1);
    rhs[(k, 0)] = Complex::new(T::ONE, T::ZERO);
    let solution = system.clone().lu().solve(&rhs)?;
    let coefficients: Vec<T> = (0..k).map(|i| solution[(i, 0)].re).collect();
    let bound = T::constant(MAX_DIIS_WEIGHT);
    if !coefficients
        .iter()
        .all(|a| a.is_finite_value() && a.mag() <= bound)
    {
        return None;
    }
    let sum = coefficients.iter().fold(T::ZERO, |acc, &a| acc + a);
    if (sum - T::ONE).mag() > T::constant(1e-4) {
        return None;
    }
    // Verify the extrapolated residual norm does not exceed the best stored residual (within margin).
    let mut combined_sq = T::ZERO;
    for i in 0..k {
        for j in 0..k {
            combined_sq += coefficients[i] * coefficients[j] * system[(i, j)].re;
        }
    }
    if !(combined_sq.is_finite_value() && combined_sq <= min_diag * T::constant(1.0 + 1e-4)) {
        return None;
    }
    Some(coefficients)
}

/// The lowest `start.ncols()` roots of `H x = e S x` by RMM-DIIS from the vectors `start`, which
/// should be near the roots. Reserves working memory from `ctx` up front. The solution has the
/// layout of [`super::lowest`]'s: `Stop::Converged` or `Stop::Floor` when every residual is under
/// the tolerance or the floor of the arithmetic, `Stop::Stagnated` if the block loses rank during
/// micro-iterations, or `Stop::Iterations` after `options.max_iterations` sweeps.
pub fn rmm_diis<T: Real, Op: HermitianPair<T>>(
    ctx: &Context,
    op: &mut Op,
    start: &DMatrix<Complex<T>>,
    options: &Options<T>,
) -> Result<Solution<T>> {
    let n = op.dimension();
    let bands = start.ncols();
    if bands == 0 || start.nrows() != n || bands > n {
        return Err(invalid(
            "the start block of RMM-DIIS has the wrong shape for the pair",
        ));
    }
    if start
        .iter()
        .any(|z| !z.re.is_finite_value() || !z.im.is_finite_value())
    {
        return Err(invalid(
            "the start block of RMM-DIIS holds a nonfinite entry",
        ));
    }
    if !(options.tolerance.is_finite_value() && options.tolerance > T::ZERO)
        || options.max_iterations == 0
    {
        return Err(invalid(
            "the tolerance must be positive and the iteration limit at least one",
        ));
    }
    // Working blocks (`x`, `hx`, `sx`, `residuals`, `x0`, `hx0`, `sx0`, `direction`, `hd`, `sd`,
    // `trial`, `h_trial`, `s_trial`) plus `DIIS_STEPS` history pairs `(x, r)` per band.
    let elements = n.saturating_mul(bands.saturating_mul(13 + 2 * DIIS_STEPS));
    let _memory = ctx.reserve(crate::product(&[
        elements,
        std::mem::size_of::<Complex<T>>(),
    ])?)?;

    let zero = Complex::new(T::ZERO, T::ZERO);
    let (mut h_applications, mut s_applications) = (bands, bands);
    let mut x = start.clone();
    let mut hx = start.clone();
    let mut sx = start.clone();
    op.apply_h(&x, &mut hx)?;
    op.apply_s(&x, &mut sx)?;
    let eps = T::EPS;
    let mut iterations = 0;
    let mut last_valid: Option<(Vec<T>, DMatrix<Complex<T>>, Vec<T>, T)> = None;
    loop {
        iterations += 1;
        // The Ritz vectors of the block.
        let hs = hermitized(complex_matmul(true, &x, 0..bands, &hx, 0..bands)?);
        let ss = hermitized(complex_matmul(true, &x, 0..bands, &sx, 0..bands)?);
        let (theta, c) = match subspace(hs, ss) {
            Ok(pair) => pair,
            Err(err) => {
                if let Some((values, vectors, residuals, floor)) = last_valid {
                    return Ok(Solution {
                        values,
                        vectors,
                        residuals,
                        stop: Stop::Stagnated,
                        iterations,
                        h_applications,
                        s_applications,
                        floor,
                    });
                }
                return Err(err);
            }
        };
        x = complex_matmul(false, &x, 0..bands, &c, 0..bands)?;
        hx = complex_matmul(false, &hx, 0..bands, &c, 0..bands)?;
        sx = complex_matmul(false, &sx, 0..bands, &c, 0..bands)?;
        let mut residuals = hx.clone();
        let (mut norms, mut floors) = (Vec::with_capacity(bands), Vec::with_capacity(bands));
        for j in 0..bands {
            let value = Complex::new(theta[j], T::ZERO);
            for (r, s) in residuals.column_mut(j).iter_mut().zip(sx.column(j).iter()) {
                *r -= value * *s;
            }
            norms.push(residuals.column(j).norm());
            floors.push(
                T::constant(FLOOR_UNITS)
                    * eps
                    * (hx.column(j).norm() + theta[j].mag() * sx.column(j).norm()),
            );
        }
        let floor = floors
            .iter()
            .fold(T::ZERO, |a, &f| if f > a { f } else { a });
        let open: Vec<usize> = (0..bands)
            .filter(|&j| norms[j] > options.tolerance_of(j, bands) && norms[j] > floors[j])
            .collect();
        let finish = |stop: Stop| Solution {
            values: theta.clone(),
            vectors: x.clone(),
            residuals: norms.clone(),
            stop,
            iterations,
            h_applications,
            s_applications,
            floor,
        };
        if open.is_empty() {
            let stop = if (0..bands).all(|j| norms[j] <= options.tolerance_of(j, bands)) {
                Stop::Converged
            } else {
                Stop::Floor
            };
            return Ok(finish(stop));
        }
        if iterations >= options.max_iterations {
            return Ok(finish(Stop::Iterations));
        }
        last_valid = Some((theta.clone(), x.clone(), norms.clone(), floor));

        // The open roots, as blocks of their own.
        let count = open.len();
        let pick =
            |m: &DMatrix<Complex<T>>| DMatrix::from_fn(n, count, |i, slot| m[(i, open[slot])]);
        let (x0, hx0, sx0) = (pick(&x), pick(&hx), pick(&sx));
        let r0 = pick(&residuals);
        // The trial step along `K r` with the step that minimizes the residual.
        let mut direction = DMatrix::from_element(n, count, zero);
        let mut buffer = vec![zero; n];
        for (slot, &j) in open.iter().enumerate() {
            op.precondition(r0.column(slot).as_slice(), theta[j], &mut buffer);
            direction.column_mut(slot).copy_from_slice(&buffer);
        }
        let mut hd = direction.clone();
        let mut sd = direction.clone();
        op.apply_h(&direction, &mut hd)?;
        op.apply_s(&direction, &mut sd)?;
        h_applications += count;
        s_applications += count;
        let mut steps = vec![T::ZERO; count];
        // Stored trial vectors and residuals of every open root: `history[slot]`.
        let mut trial = x0.clone();
        let mut h_trial = hx0.clone();
        let mut s_trial = sx0.clone();
        let mut history: Vec<(Vec<Vec<Complex<T>>>, Vec<Vec<Complex<T>>>)> = Vec::new();
        for (slot, &j) in open.iter().enumerate() {
            let value = Complex::new(theta[j], T::ZERO);
            let g: Vec<Complex<T>> = hd
                .column(slot)
                .iter()
                .zip(sd.column(slot).iter())
                .map(|(h, s)| *h - value * *s)
                .collect();
            let numerator = dot(r0.column(slot).as_slice(), &g);
            let denominator = dot(&g, &g);
            let raw_step = if denominator > T::ZERO && numerator.is_finite_value() {
                -numerator / denominator
            } else {
                -T::constant(0.5)
            };
            let max_step = T::constant(MAX_TRIAL_STEP);
            let step = if !raw_step.is_finite_value() || raw_step.mag() == T::ZERO {
                -T::constant(0.5)
            } else if raw_step > max_step {
                max_step
            } else if raw_step < -max_step {
                -max_step
            } else {
                raw_step
            };
            steps[slot] = step;
            let lambda = Complex::new(step, T::ZERO);
            for i in 0..n {
                trial[(i, slot)] = x0[(i, slot)] + lambda * direction[(i, slot)];
                h_trial[(i, slot)] = hx0[(i, slot)] + lambda * hd[(i, slot)];
                s_trial[(i, slot)] = sx0[(i, slot)] + lambda * sd[(i, slot)];
            }
            history.push((
                vec![x0.column(slot).iter().copied().collect()],
                vec![r0.column(slot).iter().copied().collect()],
            ));
        }
        for step_index in 1..DIIS_STEPS {
            // The residuals of the trial vectors, with their own Rayleigh quotients.
            let mut next = DMatrix::from_element(n, count, zero);
            let last = step_index + 1 == DIIS_STEPS;
            for slot in 0..count {
                let e = quotient(&trial, &h_trial, &s_trial, slot);
                let value = Complex::new(e, T::ZERO);
                let r: Vec<Complex<T>> = h_trial
                    .column(slot)
                    .iter()
                    .zip(s_trial.column(slot).iter())
                    .map(|(h, s)| *h - value * *s)
                    .collect();
                let (xs, rs) = &mut history[slot];
                xs.push(trial.column(slot).iter().copied().collect());
                rs.push(r);
                let coefficients = extrapolation(rs).unwrap_or_else(|| {
                    let mut only = vec![T::ZERO; rs.len()];
                    if let Some(a) = only.last_mut() {
                        *a = T::ONE;
                    }
                    only
                });
                let mut vector = vec![zero; n];
                let mut combined = vec![zero; n];
                for (a, (xv, rv)) in coefficients.iter().zip(xs.iter().zip(rs.iter())) {
                    let a = Complex::new(*a, T::ZERO);
                    for i in 0..n {
                        vector[i] += a * xv[i];
                        combined[i] += a * rv[i];
                    }
                }
                let mut correction = vec![zero; n];
                op.precondition(&combined, e, &mut correction);
                let lambda = Complex::new(steps[slot], T::ZERO);
                for i in 0..n {
                    next[(i, slot)] = vector[i] + lambda * correction[i];
                }
            }
            trial = next;
            let mut ht = trial.clone();
            let mut st = trial.clone();
            op.apply_h(&trial, &mut ht)?;
            op.apply_s(&trial, &mut st)?;
            h_applications += count;
            s_applications += count;
            h_trial = ht;
            s_trial = st;
            let _ = last;
        }
        // The open roots take their last vectors; the others stay.
        for (slot, &j) in open.iter().enumerate() {
            x.column_mut(j).copy_from(&trial.column(slot));
            hx.column_mut(j).copy_from(&h_trial.column(slot));
            sx.column_mut(j).copy_from(&s_trial.column(slot));
        }
    }
}
