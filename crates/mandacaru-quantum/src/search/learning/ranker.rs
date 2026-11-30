//! The pairwise ranker of VALSQA's decision A (2026-10-01): a Bradley-Terry model on the
//! standardized insertion descriptors, `P(mu gains more than nu) = sigma(w . (x_mu - x_nu))`, fitted
//! on every pair of insertions measured at one state.
//!
//! A candidate's score is `w . x`: within a state it ranks the candidates, which is the proposal's
//! decision. The objective is the summed logistic loss of the pairs plus `ridge / 2 |w|^2`, with
//! `ridge = 2 l2 pairs` (the mean loss plus `l2 |w|^2`). It is strictly convex, so damped Newton
//! steps with a backtracking line search reach its unique minimizer.
use mandacaru_math::{Error, Result};
use nalgebra::{SMatrix, SVector};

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
pub fn floored_spread(spread: f64, mean: f64) -> f64 {
    if spread > MINIMUM_SPREAD * mean.abs().max(1.) {
        spread
    } else {
        1.
    }
}

/// `(value - mean) / std` with no clip: what a fit sees. The clip is a guard of applying a model,
/// never part of what is fitted, so the ranker's fit and the graph network's training forward pass
/// both standardize with this.
pub fn standardized_unclipped(value: f64, mean: f64, std: f64) -> f64 {
    (value - mean) / std
}

/// [`standardized_unclipped`] clipped to `|z| <= MAXIMUM_STANDARDIZED`: the one way a model
/// applied to a descriptor standardizes it (`PairwiseRanker::score`, the graph network's scores).
pub fn standardized(value: f64, mean: f64, std: f64) -> f64 {
    standardized_unclipped(value, mean, std).clamp(-MAXIMUM_STANDARDIZED, MAXIMUM_STANDARDIZED)
}

/// A fitted pairwise ranker: weights on `F` features standardized by `mean` and `std`.
#[derive(Clone, Debug, PartialEq)]
pub struct PairwiseRanker<const F: usize> {
    pub weights: [f64; F],
    pub mean: [f64; F],
    pub std: [f64; F],
    /// The number of ordered pairs it was fitted on.
    pub pairs: usize,
}

/// Fitted ranker over the `9` base insertion descriptors.
pub type Ranker = PairwiseRanker<DESCRIPTORS>;

/// One state's candidates: their `F`-column feature rows and targets (the compressed energy
/// change; lower is a larger decrease).
pub struct PairwiseSample<'a, const F: usize> {
    pub descriptors: &'a [[f64; F]],
    pub targets: &'a [f64],
}

/// One state's candidates over the `9` base insertion descriptors.
pub type Sample<'a> = PairwiseSample<'a, DESCRIPTORS>;

fn softplus(x: f64) -> f64 {
    if x > 0. {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}

impl<const F: usize> PairwiseRanker<F> {
    /// Higher means a larger predicted energy decrease.
    pub fn score(&self, descriptors: &[f64; F]) -> f64 {
        (0..F)
            .map(|c| standardized(descriptors[c], self.mean[c], self.std[c]) * self.weights[c])
            .sum()
    }

    /// The ranker of `samples`, or `None` when no state has two candidates with different targets.
    pub fn fit(samples: &[PairwiseSample<'_, F>], l2: f64) -> Result<Option<Self>> {
        if !l2.is_finite() || l2 <= 0. {
            return Err(Error::Invalid(
                "the ranker's l2 must be positive and finite".into(),
            ));
        }
        let mut count = 0.;
        let mut mean = [0.; F];
        for sample in samples {
            if sample.descriptors.len() != sample.targets.len()
                || sample
                    .targets
                    .iter()
                    .chain(sample.descriptors.iter().flatten())
                    .any(|v| !v.is_finite())
            {
                return Err(Error::Invalid(
                    "a ranker sample needs finite descriptors, one row per target".into(),
                ));
            }
            for row in sample.descriptors {
                count += 1.;
                for c in 0..F {
                    mean[c] += row[c];
                }
            }
        }
        if count == 0. {
            return Ok(None);
        }
        mean.iter_mut().for_each(|m| *m /= count);
        let mut std = [0.; F];
        for row in samples.iter().flat_map(|s| s.descriptors) {
            for c in 0..F {
                std[c] += (row[c] - mean[c]).powi(2) / count;
            }
        }
        for c in 0..F {
            std[c] = floored_spread(std[c].sqrt(), mean[c]);
        }
        let standard = |row: &[f64; F]| {
            SVector::<f64, F>::from_fn(|c, _| standardized_unclipped(row[c], mean[c], std[c]))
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
        let ridge = 2. * l2 * differences.len() as f64;
        let objective = |w: &SVector<f64, F>| -> f64 {
            differences.iter().map(|d| softplus(-d.dot(w))).sum::<f64>()
                + 0.5 * ridge * w.norm_squared()
        };
        let mut w = SVector::<f64, F>::zeros();
        for _ in 0..100 {
            let mut gradient = ridge * w;
            let mut hessian = SMatrix::<f64, F, F>::identity() * ridge;
            for d in &differences {
                let margin = d.dot(&w);
                gradient -= d * sigmoid(-margin);
                let p = sigmoid(margin);
                hessian += d * d.transpose() * (p * (1. - p));
            }
            if gradient.amax() <= 1e-13 * (1. + ridge) {
                break;
            }
            let step = hessian
                .cholesky()
                .ok_or_else(|| {
                    Error::Invalid("the ranker's curvature is not positive definite".into())
                })?
                .solve(&-gradient);
            let (start, mut t) = (objective(&w), 1.);
            while objective(&(w + step * t)) > start + 1e-4 * t * gradient.dot(&step) && t > 1e-12 {
                t *= 0.5;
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
