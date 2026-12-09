//! The pairwise ranker of VALSQA's learned proposals: a Bradley-Terry model on the
//! standardized insertion descriptors, `P(mu gains more than nu) = sigma(w . (x_mu - x_nu))`, fitted
//! on every pair of insertions measured at one state.
//!
//! A candidate's score is `w . x`: within a state it ranks the candidates, which is the proposal's
//! decision. The objective is the summed logistic loss of the pairs plus `ridge / 2 |w|^2`, with
//! `ridge = 2 l2 pairs` (the mean loss plus `l2 |w|^2`). It is strictly convex, so damped Newton
//! steps with a backtracking line search reach its unique minimizer.
use mandacaru_math::{raised_tolerance, running_sum, Error, Real, Result};
use nalgebra::{SMatrix, SVector};

/// The rounding of the pair sums of the ranker's gradient, in [`Real::TOLERANCE_UNIT`]s (a sum of
/// some thousands of terms of order one): the least its stopping tolerance is raised to.
const GRADIENT_STOP_UNITS: u32 = 256;

/// The number of insertion descriptors (`graph::Candidates::descriptors` columns).
pub const DESCRIPTORS: usize = 9;

/// The smallest spread a feature must have to be standardized, relative to its scale
/// `max(1, |mean|)` (the descriptors are dimensionless and of order one by construction). A
/// feature that varies less than this in the training data carries no signal, only noise: dividing
/// by its spread would turn an out-of-sample value of order one into a standardized value of
/// order `1 / spread` (a short chain's gradient feature, spread of order 1e-9, gave scores of
/// order 1e7), so such a feature is left unscaled (`std = 1`) and its weight stays near zero.
pub const MINIMUM_SPREAD: f64 = 1e-3;

/// The largest magnitude a standardized feature takes when a model is applied. The spread floor
/// bounds a feature's amplification by `1 / MINIMUM_SPREAD` (1e3) only for values of order one; a
/// value far outside the training range (a descriptor of a state the model never saw) is clipped
/// here so that it cannot dominate a score.
pub const MAXIMUM_STANDARDIZED: f64 = 10.;

/// The spread feature statistics are divided by: the measured spread of a column with mean `mean`
/// when it exceeds [`MINIMUM_SPREAD`] relative to `max(1, |mean|)`, else `1` (left unscaled). The
/// one rule of every standardization of the insertion descriptors (this ranker and the graph
/// network's descriptor inputs). It assumes order-one columns: the curvature column is built from
/// a quantity in Ha, not a dimensionless one, so the same absolute `1e-3` floor is not
/// scale-aware for it.
pub fn floored_spread<T: Real>(spread: T, mean: T) -> T {
    let scale = if mean.mag() > T::ONE {
        mean.mag()
    } else {
        T::ONE
    };
    if spread > T::constant(MINIMUM_SPREAD) * scale {
        spread
    } else {
        T::ONE
    }
}

/// `(value - mean) / std` with no clip: what a fit sees. The clip is a guard of applying a model,
/// never part of what is fitted, so the ranker's fit and the graph network's training forward pass
/// both standardize with this.
pub fn standardized_unclipped<T: Real>(value: T, mean: T, std: T) -> T {
    (value - mean) / std
}

/// [`standardized_unclipped`] clipped to `|z| <= MAXIMUM_STANDARDIZED`: the one way a model
/// applied to a descriptor standardizes it (`PairwiseRanker::score`, the graph network's scores).
pub fn standardized<T: Real>(value: T, mean: T, std: T) -> T {
    let (low, high) = (
        -T::constant(MAXIMUM_STANDARDIZED),
        T::constant(MAXIMUM_STANDARDIZED),
    );
    let z = standardized_unclipped(value, mean, std);
    if z < low {
        low
    } else if z > high {
        high
    } else {
        z
    }
}

/// A fitted pairwise ranker: weights on `F` features standardized by `mean` and `std`, held in
/// the precision `T` it was fitted in (a model file holds them as the `f64` that widens them
/// exactly).
#[derive(Clone, Debug, PartialEq)]
pub struct PairwiseRanker<const F: usize, T: Real = f64> {
    pub weights: [T; F],
    pub mean: [T; F],
    pub std: [T; F],
    /// The number of ordered pairs it was fitted on.
    pub pairs: usize,
}

/// Fitted ranker over the `9` base insertion descriptors.
pub type Ranker<T = f64> = PairwiseRanker<DESCRIPTORS, T>;

/// One state's candidates: their `F`-column feature rows and targets (the compressed energy
/// change; lower is a larger decrease).
pub struct PairwiseSample<'a, const F: usize, T: Real = f64> {
    pub descriptors: &'a [[T; F]],
    pub targets: &'a [T],
}

/// One state's candidates over the `9` base insertion descriptors.
pub type Sample<'a, T = f64> = PairwiseSample<'a, DESCRIPTORS, T>;

fn softplus<T: Real>(x: T) -> T {
    if x > T::ZERO {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid<T: Real>(x: T) -> T {
    if x >= T::ZERO {
        T::ONE / (T::ONE + (-x).exp())
    } else {
        let e = x.exp();
        e / (T::ONE + e)
    }
}

impl<const F: usize, T: Real> PairwiseRanker<F, T> {
    /// Higher means a larger predicted energy decrease.
    /// The score is formed in the precision `U` of the `descriptors`; the fitted numbers are
    /// rounded once to it (the identity when `U` is `T`).
    pub fn score<U: Real>(&self, descriptors: &[U; F]) -> U {
        running_sum((0..F).map(|c| {
            standardized(
                descriptors[c],
                U::constant(self.mean[c].report()),
                U::constant(self.std[c].report()),
            ) * U::constant(self.weights[c].report())
        }))
    }

    /// The ranker of `samples`, or `None` when no state has two candidates with different targets.
    pub fn fit(samples: &[PairwiseSample<'_, F, T>], l2: T) -> Result<Option<Self>> {
        if !l2.is_finite_value() || l2 <= T::ZERO {
            return Err(Error::Invalid(
                "the ranker's l2 must be positive and finite".into(),
            ));
        }
        let mut count = T::ZERO;
        let mut mean = [T::ZERO; F];
        for sample in samples {
            if sample.descriptors.len() != sample.targets.len()
                || sample
                    .targets
                    .iter()
                    .chain(sample.descriptors.iter().flatten())
                    .any(|v| !v.is_finite_value())
            {
                return Err(Error::Invalid(
                    "a ranker sample needs finite descriptors, one row per target".into(),
                ));
            }
            for row in sample.descriptors {
                count += T::ONE;
                for c in 0..F {
                    mean[c] += row[c];
                }
            }
        }
        if count == T::ZERO {
            return Ok(None);
        }
        mean.iter_mut().for_each(|m| *m /= count);
        let mut std = [T::ZERO; F];
        for row in samples.iter().flat_map(|s| s.descriptors) {
            for c in 0..F {
                std[c] += (row[c] - mean[c]).powi(2) / count;
            }
        }
        for c in 0..F {
            std[c] = floored_spread(std[c].root(), mean[c]);
        }
        let standard = |row: &[T; F]| {
            SVector::<T, F>::from_fn(|c, _| standardized_unclipped(row[c], mean[c], std[c]))
        };
        let mut differences = Vec::new();
        for sample in samples {
            for a in 0..sample.targets.len() {
                for b in a + 1..sample.targets.len() {
                    let (ta, tb) = (sample.targets[a], sample.targets[b]);
                    if ta == tb {
                        continue;
                    }
                    let (better, worse) = if ta < tb { (a, b) } else { (b, a) };
                    differences.push(
                        standard(&sample.descriptors[better])
                            - standard(&sample.descriptors[worse]),
                    );
                }
            }
        }
        if differences.is_empty() {
            return Ok(None);
        }
        let ridge = T::constant(2.) * l2 * T::constant(differences.len() as f64);
        let objective = |w: &SVector<T, F>| -> T {
            running_sum(differences.iter().map(|d| softplus(-d.dot(w))))
                + T::constant(0.5) * ridge * w.norm_squared()
        };
        // The gradient's stop: 1e-13 of the scale of the problem, raised to the rounding of the
        // pair sums that form it (nothing at `f64`).
        let stop = raised_tolerance::<T>(1e-13, GRADIENT_STOP_UNITS) * (T::ONE + ridge);
        let mut w = SVector::<T, F>::zeros();
        for _ in 0..100 {
            let mut gradient = w * ridge;
            let mut hessian = SMatrix::<T, F, F>::identity() * ridge;
            for d in &differences {
                let margin = d.dot(&w);
                gradient -= d * sigmoid(-margin);
                let p = sigmoid(margin);
                hessian += d * d.transpose() * (p * (T::ONE - p));
            }
            if gradient.amax() <= stop {
                break;
            }
            let step = hessian
                .cholesky()
                .ok_or_else(|| {
                    Error::Invalid("the ranker's curvature is not positive definite".into())
                })?
                .solve(&-gradient);
            let (start, mut t) = (objective(&w), T::ONE);
            while objective(&(w + step * t)) > start + T::constant(1e-4) * t * gradient.dot(&step)
                && t > T::constant(1e-12)
            {
                t *= T::constant(0.5);
            }
            w += step * t;
        }
        Ok(Some(Self {
            weights: w.into(),
            mean,
            std,
            pairs: differences.len(),
        }))
    }
}
