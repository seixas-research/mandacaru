//! State-wise first-choice likelihood, native Adam, and held-out ranking of the two proposal
//! kinds of VALSQA's learned proposals: the pairwise ranker ([`super::ranker`]) and the graph network.
//!
//! Readiness is judged within states: a kind's pooled within-state Spearman correlation must exceed
//! the gradient's by 0.05, and it must beat the gradient in most held-out groups. Among the kinds
//! that pass, the highest correlation is chosen; a tie goes to the simpler kind (the ranker). With
//! none passing, the model keeps the last kind requested and is not ready.
//!
//! Training runs in the precision `T` of its [`Options`]: the recorded numbers are rounded once
//! into it as they are read ([`Dataset`]), and the network, its adjoint, the Adam moments, the
//! ranker's Newton steps and the correlations are formed in it. A model file holds the numbers
//! as the `f64` that widens `T` exactly, so a model trained at `f32` is stored as `f32` values and
//! loads back, at either precision, to the same weights.
use super::{
    data::{Dataset, EditDataset, EditKind, EditState, State},
    graph::{BipartiteGraph, Candidates},
    network::{self, Parameters},
    ranker::{floored_spread, PairwiseRanker, PairwiseSample, Ranker, Sample, DESCRIPTORS},
};
use mandacaru_math::{
    autodiff::Tape, product, random::Rng, running_sum, Context, Error, Real, Result,
};
use nalgebra::DMatrix;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}

/// A proposal predictor, the simpler first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Ranker,
    Graph,
}
impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Ranker => "ranker",
            Kind::Graph => "graph",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "ranker" => Ok(Kind::Ranker),
            "graph" => Ok(Kind::Graph),
            _ => Err(invalid("proposal kinds are \"ranker\" and \"graph\"")),
        }
    }
}

/// The settings of a training run, in the precision `T` it runs in (the numbers a caller enters
/// as `f64` are rounded once into it).
#[derive(Clone, Debug)]
pub struct Options<T: Real = f64> {
    pub seed: u64,
    pub epochs: usize,
    pub min_steps: usize,
    pub batch: usize,
    pub learning_rate: T,
    pub weight_decay: T,
    pub label_temperature: T,
    pub fractions: Vec<T>,
    pub folds: Option<usize>,
    /// The initial weight of the gradient softmax in the graph model's training targets.
    pub mixing: T,
    /// The share of the training steps over which that weight falls linearly to zero; the rest of
    /// the training, and every draw of a trained model, uses the model alone.
    pub mixing_fraction: T,
    pub temperature: T,
    /// The predictors to assess and train (at least one, no repeat).
    pub kinds: Vec<Kind>,
    /// The ranker's ridge: the mean pairwise loss plus `l2 |w|^2`.
    pub l2: T,
}
impl<T: Real> Default for Options<T> {
    fn default() -> Self {
        Self {
            seed: 0,
            epochs: 100,
            min_steps: 1000,
            batch: 16,
            learning_rate: T::constant(3e-3),
            weight_decay: T::constant(1e-4),
            label_temperature: T::constant(0.3),
            fractions: vec![T::constant(0.25), T::constant(0.5), T::ONE],
            folds: None,
            mixing: T::constant(0.3),
            mixing_fraction: T::constant(0.2),
            temperature: T::ONE,
            kinds: vec![Kind::Graph],
            l2: T::constant(1e-2),
        }
    }
}
impl<T: Real> Options<T> {
    pub fn validate(&self) -> Result<()> {
        let positive = |v: T| v.is_finite_value() && v > T::ZERO;
        if self.batch == 0
            || self.epochs == 0
            || self.folds.is_some_and(|n| n < 2)
            || !positive(self.learning_rate)
            || !self.weight_decay.is_finite_value()
            || self.weight_decay < T::ZERO
            || !positive(self.label_temperature)
            || !positive(self.temperature)
            || !positive(self.mixing)
            || self.mixing > T::ONE
            || self.fractions.is_empty()
            || self.fractions.iter().any(|v| !positive(*v) || *v > T::ONE)
            || self.fractions.last() != Some(&T::ONE)
            || self.kinds.is_empty()
            || (1..self.kinds.len()).any(|i| self.kinds[..i].contains(&self.kinds[i]))
            || !positive(self.l2)
            || !(self.mixing_fraction > T::ZERO && self.mixing_fraction <= T::ONE)
        {
            return Err(invalid("training needs positive epochs, batch and temperatures, at least two folds, fractions in (0,1] ending at one, mixing in (0,1], at least one proposal kind without repeats, and a positive ranker l2"));
        }
        Ok(())
    }
}
/// The numbers of a model file (`f64`), each rounded once into `T`.
fn parse_fixed_array<const F: usize, T: Real>(from: &Value, name: &str) -> Result<[T; F]> {
    let mut out = [T::ZERO; F];
    let entries = from[name]
        .as_array()
        .filter(|a| a.len() == F)
        .ok_or_else(|| invalid("proposal feature vector length mismatch"))?;
    for (target, value) in out.iter_mut().zip(entries) {
        *target = value
            .as_f64()
            .map(T::constant)
            .filter(|x| x.is_finite_value())
            .ok_or_else(|| invalid("proposal feature values must be finite"))?;
    }
    Ok(out)
}

/// The numbers a model file holds for values of `T` (the widening is exact).
fn stored<T: Real>(values: &[T]) -> Vec<f64> {
    values.iter().map(|v| v.report()).collect()
}

fn parse_ranker_json<const F: usize, T: Real>(value: &Value) -> Result<PairwiseRanker<F, T>> {
    let ranker = PairwiseRanker {
        weights: parse_fixed_array(value, "weights")?,
        mean: parse_fixed_array(value, "mean")?,
        std: parse_fixed_array(value, "std")?,
        pairs: value["pairs"]
            .as_u64()
            .ok_or_else(|| invalid("a ranker needs its pair count"))? as usize,
    };
    if ranker.std.iter().any(|s| *s <= T::ZERO) {
        return Err(invalid("a ranker's scales must be positive"));
    }
    Ok(ranker)
}

fn ranker_json<const F: usize, T: Real>(ranker: &PairwiseRanker<F, T>) -> Value {
    json!({"weights": stored(&ranker.weights), "mean": stored(&ranker.mean),
        "std": stored(&ranker.std), "pairs": ranker.pairs})
}

/// A trained proposal model, its numbers held in the precision `T` it was trained in.
pub struct Model<T: Real = f64> {
    /// The kind the proposal draws from.
    pub kind: Kind,
    /// The graph network, when trained.
    pub parameters: Option<Parameters<T>>,
    /// The pairwise ranker, when trained (`None` also when no state holds a pair).
    pub ranker: Option<Ranker<T>>,
    /// Optional multi-move pairwise edit ranker (`insert`, `delete`, `replace`) with sequence
    /// overlap (`BG3`), curvature (`BG4`), and edit position (`BG1`) features.
    pub edit: Option<EditModel<T>>,
    pub mean: [T; 9],
    pub std: [T; 9],
    pub ready: bool,
    pub report: Value,
    pub mixing: T,
    pub temperature: T,
}
impl<T: Real> Model<T> {
    /// Wraps a standalone trained [`EditModel`] as a ready `VALSQA` proposal [`Model`].
    pub fn from_edit(edit: EditModel<T>, temperature: T) -> Result<Self> {
        if !temperature.is_finite_value() || temperature <= T::ZERO {
            return Err(invalid(
                "proposal model temperature must be positive and finite",
            ));
        }
        Ok(Self {
            kind: Kind::Ranker,
            parameters: None,
            ranker: None,
            edit: Some(edit),
            mean: [T::ZERO; 9],
            std: [T::ONE; 9],
            ready: true,
            report: json!({"ready": true, "kind": "edit", "reason": "multi-move edit model"}),
            mixing: T::constant(0.3),
            temperature,
        })
    }

    /// Attaches a multi-move [`EditModel`] (`BG1`/`BG3`/`BG4`) to this proposal [`Model`].
    pub fn with_edit(mut self, edit: EditModel<T>) -> Self {
        self.edit = Some(edit);
        self
    }

    /// True if an attached [`EditModel`] or GNN curvature weights are active.
    pub fn uses_curvatures(&self) -> bool {
        let edit_curv = self.edit.as_ref().is_some_and(|edit| {
            [&edit.insert, &edit.delete, &edit.replace]
                .into_iter()
                .flatten()
                .any(|head| head.weights[10] != T::ZERO)
        });
        let gnn_curv = self.parameters.as_ref().is_some_and(|p| {
            p.values["w1"]
                .row(network::GRAPH_WIDTH + 10)
                .iter()
                .any(|&v| v != T::ZERO)
                || p.values["w_desc"][(10, 0)] != T::ZERO
                || p.values["w_delete_desc"][(10, 0)] != T::ZERO
        });
        edit_curv || gnn_curv
    }

    /// True if this model scores deletions via either GNN delete heads or `EditModel::delete`.
    pub fn uses_delete(&self) -> bool {
        let gnn_delete = self.kind == Kind::Graph
            && self.parameters.as_ref().is_some_and(|p| {
                p.values["w_delete_head"].iter().any(|&v| v != T::ZERO)
                    || p.values["w_delete_desc"].iter().any(|&v| v != T::ZERO)
            });
        gnn_delete || self.edit.as_ref().is_some_and(|e| e.delete.is_some())
    }

    /// The model's descriptor statistics in the precision `U` of a scoring (each rounded once;
    /// the identity when `U` is `T`).
    fn statistics<U: Real>(&self) -> ([U; 9], [U; 9]) {
        let enter = |values: &[T; 9]| values.map(|v| U::constant(v.report()));
        (enter(&self.mean), enter(&self.std))
    }

    pub fn scores<U: Real>(
        &self,
        context: &Context,
        graph: &BipartiteGraph<U>,
        rows: &Candidates<U>,
    ) -> Result<Vec<U>> {
        self.scores_with_curvatures(context, graph, rows, None)
    }

    /// Scores candidate operators for `EditKind::Insert` with exact pool curvatures (`BG4`).
    pub fn scores_with_curvatures<U: Real>(
        &self,
        context: &Context,
        graph: &BipartiteGraph<U>,
        rows: &Candidates<U>,
        curvatures: Option<&[U]>,
    ) -> Result<Vec<U>> {
        self.score_move(context, graph, rows, curvatures, None, EditKind::Insert)
    }

    /// Scores candidate operators for `move_kind` (`Insert` or `Replace`) with optional `curvatures`/`positions`.
    pub fn score_move<U: Real>(
        &self,
        context: &Context,
        graph: &BipartiteGraph<U>,
        rows: &Candidates<U>,
        curvatures: Option<&[U]>,
        positions: Option<&[usize]>,
        move_kind: EditKind,
    ) -> Result<Vec<U>> {
        let n_rows = rows.operators.len();
        let mut values = if self.kind == Kind::Ranker {
            match &self.ranker {
                Some(ranker) => descriptor_rows(rows)
                    .iter()
                    .map(|row| ranker.score(row))
                    .collect(),
                None if self.edit.is_some() => vec![U::ZERO; n_rows],
                None => return Err(invalid("a ranker model holds no ranker")),
            }
        } else if let Some(parameters) = &self.parameters {
            let mut tape = Tape::<U>::new(context);
            let variables = parameters.variables(&mut tape)?;
            let (mean, std) = self.statistics::<U>();
            let scores = network::scores(
                &mut tape,
                &variables,
                graph,
                rows,
                network::ScoreFeatures {
                    mean: &mean,
                    std: &std,
                    curvatures,
                    positions,
                    move_kind,
                },
            )?;
            tape.value(scores).as_slice().to_vec()
        } else if self.edit.is_some() {
            vec![U::ZERO; n_rows]
        } else {
            return Err(invalid("a graph model holds no network"));
        };
        if let Some(head) = self.edit.as_ref().and_then(|e| e.for_kind(move_kind)) {
            for (slot, edit_row) in values
                .iter_mut()
                .zip(rows.edit_features(curvatures, positions))
            {
                *slot += head.score(&edit_row);
            }
        }
        if values.iter().any(|v| !v.is_finite_value()) {
            return Err(invalid("learned scores overflow"));
        }
        Ok(values)
    }

    /// Scores each occupied position `0..sequence.len()` for removal (`EditKind::Delete`),
    /// returning `Ok(None)` when neither GNN delete weights nor `EditModel::delete` is trained.
    pub fn removal_scores<U: Real>(
        &self,
        context: &Context,
        graph: &BipartiteGraph<U>,
        sequence: &[usize],
        gradients: &[U],
        curvatures: Option<&[U]>,
        energy_above_reference: U,
    ) -> Result<Option<Vec<U>>> {
        if sequence.is_empty() || !self.uses_delete() {
            return Ok(None);
        }
        let rows = Candidates::new(
            context,
            graph,
            sequence,
            sequence,
            gradients,
            energy_above_reference,
        )?;
        let positions: Vec<usize> = (0..sequence.len()).collect();
        let scores = if self.kind == Kind::Graph && self.parameters.is_some() {
            self.score_move(
                context,
                graph,
                &rows,
                curvatures,
                Some(&positions),
                EditKind::Delete,
            )?
        } else {
            let delete_head = self
                .edit
                .as_ref()
                .and_then(|e| e.delete.as_ref())
                .ok_or_else(|| invalid("delete head was not initialized"))?;
            rows.edit_features(curvatures, Some(&positions))
                .iter()
                .map(|row| delete_head.score(row))
                .collect()
        };
        if scores.iter().any(|v| !v.is_finite_value()) {
            return Err(invalid("learned removal scores overflow"));
        }
        Ok(Some(scores))
    }

    /// Learned state-dependent move weights `[insert, delete, replace]`, modulated by `base`.
    /// Returns `base` unchanged when the model is not ready, not a graph model, or has zero
    /// move-head weights.
    pub fn move_weights(
        &self,
        context: &Context,
        graph: &BipartiteGraph<T>,
        sequence: &[usize],
        base: [f64; 3],
    ) -> Result<[T; 3]> {
        let fallback = base.map(T::constant);
        if !self.ready || self.kind != Kind::Graph {
            return Ok(fallback);
        }
        let Some(parameters) = &self.parameters else {
            return Ok(fallback);
        };
        let live = parameters
            .values
            .get("w_move_head")
            .is_some_and(|w| w.iter().any(|&v| v != T::ZERO))
            || parameters
                .values
                .get("b_move_head")
                .is_some_and(|w| w.iter().any(|&v| v != T::ZERO));
        if !live {
            return Ok(fallback);
        }
        let mut tape = Tape::<T>::new(context);
        let variables = parameters.variables::<T>(&mut tape)?;
        let embeddings = network::embed(&mut tape, &variables, graph)?;
        let logits_id = network::move_logits(
            &mut tape,
            &variables,
            embeddings,
            sequence,
            graph.descriptors.nrows(),
        )?;
        let raw = tape.value(logits_id);
        let mut l = [raw[(0, 0)], raw[(0, 1)], raw[(0, 2)]];
        let max_l = l
            .iter()
            .copied()
            .fold(l[0], |a, b| if b > a { b } else { a });
        let mut exps = [T::ZERO; 3];
        let mut sum = T::ZERO;
        for i in 0..3 {
            l[i] = (l[i] - max_l).exp();
            exps[i] = l[i];
            sum += l[i];
        }
        let mut out = [T::ZERO; 3];
        for i in 0..3 {
            let p = exps[i] / sum;
            let scaled = p * T::constant(base[i]);
            // Keep insert and delete strictly positive whenever base[i] > 0 for MH reversibility.
            out[i] = if i < 2 && base[i] > 0.0 {
                let floor = T::constant(1e-4 * base[i]);
                if scaled < floor {
                    floor
                } else {
                    scaled
                }
            } else {
                scaled
            };
        }
        Ok(out)
    }

    /// The model file's content: every number the `f64` that widens its `T` exactly.
    pub fn as_json(&self) -> Value {
        let mut out = json!({"format":"mandacaru-proposal-model","version":1,"kind":self.kind.name(),
            "mean":stored(&self.mean),"std":stored(&self.std),
            "ready":self.ready,"report":self.report,"mixing":self.mixing.report(),"temperature":self.temperature.report()});
        if let Some(parameters) = &self.parameters {
            out["weights"] = parameters.as_json();
        }
        if let Some(r) = &self.ranker {
            out["ranker"] = ranker_json(r);
        }
        if let Some(edit) = &self.edit {
            out["edit"] = edit.as_json();
        }
        out
    }
    /// A model file read into the precision `T` (each number rounded once into it).
    pub fn from_json(context: &Context, source: &str) -> Result<Self> {
        let _parse = context.reserve(product(&[source.len(), 32])?)?;
        let v: Value = serde_json::from_str(source).map_err(|e| invalid(&e.to_string()))?;
        if v["format"] != "mandacaru-proposal-model" || v["version"] != 1 {
            return Err(invalid("unsupported native proposal model schema"));
        }
        let kind = Kind::parse(v["kind"].as_str().unwrap_or(""))?;
        let mean: [T; 9] = parse_fixed_array(&v, "mean")?;
        let std: [T; 9] = parse_fixed_array(&v, "std")?;
        let ranker = match v.get("ranker") {
            Some(r) => Some(parse_ranker_json(r)?),
            None => None,
        };
        let parameters = match v.get("weights") {
            Some(w) => Some(Parameters::from_json(context, w)?),
            None => None,
        };
        let edit = match v.get("edit") {
            Some(e) if !e.is_null() => Some(EditModel::from_json(e)?),
            _ => None,
        };
        if (kind == Kind::Graph && parameters.is_none() && edit.is_none())
            || (kind == Kind::Ranker && ranker.is_none() && edit.is_none())
        {
            return Err(invalid(
                "a proposal model must hold the predictor of its kind",
            ));
        }
        let entered = |name: &str| T::constant(v[name].as_f64().unwrap_or(f64::NAN));
        let (mixing, temperature) = (entered("mixing"), entered("temperature"));
        if std.iter().any(|s| *s <= T::ZERO)
            || !mixing.is_finite_value()
            || mixing <= T::ZERO
            || mixing > T::ONE
            || !temperature.is_finite_value()
            || temperature <= T::ZERO
        {
            return Err(invalid(
                "proposal model has invalid scales, mixing or temperature",
            ));
        }
        Ok(Self {
            kind,
            parameters,
            ranker,
            edit,
            mean,
            std,
            ready: v["ready"]
                .as_bool()
                .ok_or_else(|| invalid("proposal readiness must be a boolean"))?,
            report: v["report"].clone(),
            mixing,
            temperature,
        })
    }
}
pub fn softmax<T: Real>(values: &[T]) -> Vec<T> {
    let top = values
        .iter()
        .copied()
        .fold(T::constant(f64::NEG_INFINITY), |most, v| {
            if v > most {
                v
            } else {
                most
            }
        });
    let mut out: Vec<_> = values.iter().map(|&v| (v - top).exp()).collect();
    let sum = running_sum(out.iter().copied());
    for v in &mut out {
        *v /= sum;
    }
    out
}
/// Returns the exact score adjoint of the state-wise cross entropy.
/// The gradient's weight in the training targets at `step` of `steps`: `mixing`, falling linearly
/// to zero at `fraction` of the steps.
pub fn teacher_weight<T: Real>(mixing: T, fraction: T, step: usize, steps: usize) -> T {
    let end = fraction * T::constant(steps as f64);
    let remaining = T::ONE - T::constant(step as f64) / end;
    mixing
        * if remaining > T::ZERO {
            remaining
        } else {
            T::ZERO
        }
}

/// `log sum exp` of `scores`, formed about their largest.
fn log_sum_exp<T: Real>(scores: &[T]) -> T {
    let top = scores
        .iter()
        .copied()
        .fold(T::constant(f64::NEG_INFINITY), |most, v| {
            if v > most {
                v
            } else {
                most
            }
        });
    top + running_sum(scores.iter().map(|&v| (v - top).exp())).ln()
}

/// [`first_choice`] against the observed distribution blended with a teacher's: `(1 - w) q + w t`.
pub fn taught_choice<T: Real>(
    scores: &[T],
    targets: &[T],
    scale: T,
    teacher: &[T],
    weight: T,
) -> Result<(T, Vec<T>)> {
    if weight == T::ZERO {
        return first_choice(scores, targets, scale);
    }
    if teacher.len() != scores.len() || !(T::ZERO..=T::ONE).contains(&weight) {
        return Err(invalid(
            "a teacher needs one probability per candidate and a weight in [0, 1]",
        ));
    }
    let (_, adjoint) = first_choice(scores, targets, scale)?;
    let p = softmax(scores);
    // q = p - adjoint; the blended target and its cross-entropy gradient.
    let q: Vec<T> = p
        .iter()
        .zip(&adjoint)
        .zip(teacher)
        .map(|((&p, &a), &t)| (T::ONE - weight) * (p - a) + weight * t)
        .collect();
    let log_sum = log_sum_exp(scores);
    Ok((
        running_sum(q.iter().zip(scores).map(|(&q, &s)| q * (log_sum - s))),
        p.iter().zip(&q).map(|(&p, &q)| p - q).collect(),
    ))
}

pub fn first_choice<T: Real>(scores: &[T], targets: &[T], scale: T) -> Result<(T, Vec<T>)> {
    if scores.len() != targets.len()
        || scores.is_empty()
        || !scale.is_finite_value()
        || scale <= T::ZERO
        || scores.iter().chain(targets).any(|v| !v.is_finite_value())
    {
        return Err(invalid(
            "choice likelihood needs equally sized finite observations and a positive label scale",
        ));
    }
    let p = softmax(scores);
    let labels: Vec<_> = targets.iter().map(|&v| -v / scale).collect();
    if labels.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("choice labels overflow"));
    }
    let q = softmax(&labels);
    let log_sum = log_sum_exp(scores);
    Ok((
        running_sum(q.iter().zip(scores).map(|(&q, &s)| q * (log_sum - s))),
        p.iter().zip(q).map(|(&p, q)| p - q).collect(),
    ))
}
fn normalized<T: Real>(states: &[&State<T>]) -> ([T; 9], [T; 9], T) {
    let count = T::constant(states.iter().map(|s| s.targets.len()).sum::<usize>() as f64);
    if count == T::ZERO {
        return ([T::ZERO; 9], [T::ONE; 9], T::ONE);
    }
    let mut mean = [T::ZERO; 9];
    for state in states {
        for r in 0..state.targets.len() {
            for (c, v) in mean.iter_mut().enumerate() {
                *v += state.rows.descriptors[(r, c)] / count;
            }
        }
    }
    let target_mean = running_sum(states.iter().flat_map(|s| s.targets.iter().copied())) / count;
    let mut std = [T::ZERO; 9];
    let mut variance = T::ZERO;
    for state in states {
        for r in 0..state.targets.len() {
            variance += (state.targets[r] - target_mean).powi(2) / count;
            for (c, v) in std.iter_mut().enumerate() {
                *v += (state.rows.descriptors[(r, c)] - mean[c]).powi(2) / count;
            }
        }
    }
    for (v, m) in std.iter_mut().zip(&mean) {
        *v = floored_spread(v.root(), *m);
    }
    (
        mean,
        std,
        if variance > T::ZERO {
            variance.root()
        } else {
            T::ONE
        },
    )
}
fn decay(name: &str) -> bool {
    name == "w1"
        || name == "w2"
        || name == "qubit_in"
        || name == "w_delete_head"
        || name == "w_replace_head"
        || name == "term_in"
        || [
            "to_term.",
            "to_qubit.",
            "term_update.",
            "qubit_update.",
            "readout.",
        ]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}
fn shuffle<T>(values: &mut [T], random: &mut Rng) {
    for i in (1..values.len()).rev() {
        let j = random.index(i + 1);
        values.swap(i, j);
    }
}
fn adam_update_map<T: Real>(
    weights_map: &mut BTreeMap<String, DMatrix<T>>,
    first_map: &mut BTreeMap<String, DMatrix<T>>,
    second_map: &mut BTreeMap<String, DMatrix<T>>,
    grad_map: &BTreeMap<String, DMatrix<T>>,
    step: usize,
    options: &Options<T>,
    filter: impl Fn(&str) -> bool,
) -> Result<()> {
    let (beta1, beta2) = (T::constant(0.9), T::constant(0.999));
    let (rest1, rest2) = (T::constant(0.1), T::constant(0.001));
    let epsilon = T::constant(1e-8);
    let steps = T::constant(step as f64);
    let b1 = T::ONE - beta1.powf(steps);
    let b2 = T::ONE - beta2.powf(steps);
    for (name, weights) in weights_map {
        if !filter(name) {
            continue;
        }
        let (Some(first), Some(second)) = (first_map.get_mut(name), second_map.get_mut(name))
        else {
            return Err(Error::Invalid(format!(
                "missing Adam moment state for parameter {name}"
            )));
        };
        let gradient = &grad_map[name];
        for i in 0..weights.len() {
            let g = gradient[i]
                + if decay(name) {
                    T::constant(2.) * options.weight_decay * weights[i]
                } else {
                    T::ZERO
                };
            first[i] = beta1 * first[i] + rest1 * g;
            second[i] = beta2 * second[i] + rest2 * g * g;
            weights[i] -=
                options.learning_rate * (first[i] / b1) / ((second[i] / b2).root() + epsilon);
            if !weights[i].is_finite_value() {
                return Err(invalid("proposal training produced nonfinite weights"));
            }
        }
    }
    Ok(())
}
/// Trains the graph network on `states` in the precision `T` of its data and options.
pub fn train<T: Real>(
    context: &Context,
    states: &[&State<T>],
    options: &Options<T>,
) -> Result<Model<T>> {
    options.validate()?;
    let mut parameters = Parameters::<T>::new(context, options.seed)?;
    let (mean, std, target_scale) = normalized(states);
    if !states.is_empty() {
        let cells = parameters.values.values().map(|m| m.len()).sum::<usize>();
        let _adam_memory = context.reserve(product(&[cells, 3 * std::mem::size_of::<T>()])?)?;
        let zeros = || {
            parameters
                .values
                .iter()
                .map(|(k, v)| (k.clone(), DMatrix::<T>::zeros(v.nrows(), v.ncols())))
                .collect::<BTreeMap<_, _>>()
        };
        let (mut first, mut second, mut gradient) = (zeros(), zeros(), zeros());
        let mut random = Rng(options.seed);
        let mut order: Vec<_> = (0..states.len()).collect();
        let steps = options
            .min_steps
            .max(product(&[options.epochs, states.len()])?.div_ceil(options.batch));
        for step in 1..=steps {
            shuffle(&mut order, &mut random);
            let selected = &order[..options.batch.min(order.len())];
            let mut tape = Tape::<T>::new(context);
            let variables = parameters.variables(&mut tape)?;
            let mut embeddings = BTreeMap::new();
            let mut outputs = Vec::new();
            for &index in selected {
                let state = states[index];
                let identity = std::sync::Arc::as_ptr(&state.graph) as usize;
                let (zh, za) = if let Some(pair) = embeddings.get(&identity) {
                    *pair
                } else {
                    let pair = network::embed(&mut tape, &variables, &state.graph)?;
                    embeddings.insert(identity, pair);
                    pair
                };
                let output = network::training_head(
                    &mut tape,
                    &variables,
                    (zh, za),
                    &state.rows,
                    network::ScoreFeatures {
                        mean: &mean,
                        std: &std,
                        curvatures: None,
                        positions: None,
                        move_kind: EditKind::Insert,
                    },
                )?;
                let weight =
                    teacher_weight(options.mixing, options.mixing_fraction, step - 1, steps);
                let teacher = crate::search::kernel::softmax(&state.gradients, T::ONE)?;
                let (_, adjoint) = taught_choice(
                    tape.value(output).as_slice(),
                    &state.targets,
                    target_scale * options.label_temperature,
                    &teacher,
                    weight,
                )?;
                outputs.push((
                    output,
                    DMatrix::from_column_slice(adjoint.len(), 1, &adjoint)
                        / T::constant(selected.len() as f64),
                ));
            }
            tape.backward_many(&outputs)?;
            for (name, sum) in &mut gradient {
                sum.copy_from(tape.gradient(variables[name]));
            }
            drop(tape);
            adam_update_map(
                &mut parameters.values,
                &mut first,
                &mut second,
                &gradient,
                step,
                options,
                |k| {
                    !matches!(
                        k,
                        "w_delete_head" | "w_delete_desc" | "w_replace_head" | "w_replace_desc"
                    )
                },
            )?;
        }
    }
    Ok(Model {
        kind: Kind::Graph,
        parameters: Some(parameters),
        ranker: None,
        edit: None,
        mean,
        std,
        ready: false,
        report: Value::Null,
        mixing: options.mixing,
        temperature: options.temperature,
    })
}
fn ranks<T: Real>(values: &[T]) -> Vec<T> {
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_order(values[b]));
    let mut ranks = vec![T::ZERO; values.len()];
    let mut first = 0;
    while first < order.len() {
        let mut last = first + 1;
        while last < order.len() && values[order[last]] == values[order[first]] {
            last += 1;
        }
        let average = T::constant((first + last - 1) as f64) / T::constant(2.);
        for &index in &order[first..last] {
            ranks[index] = average;
        }
        first = last;
    }
    ranks
}
pub fn spearman<T: Real>(a: &[T], b: &[T]) -> Option<T> {
    if a.len() != b.len() || a.len() < 3 || a.iter().chain(b).any(|v| !v.is_finite_value()) {
        return None;
    }
    let a = ranks(a);
    let b = ranks(b);
    let mean = T::constant((a.len() - 1) as f64) / T::constant(2.);
    let covariance = running_sum(a.iter().zip(&b).map(|(&a, &b)| (a - mean) * (b - mean)));
    let variance = running_sum(a.iter().map(|&v| (v - mean).powi(2)))
        * running_sum(b.iter().map(|&v| (v - mean).powi(2)));
    if variance > T::ZERO {
        Some(covariance / variance.root())
    } else {
        None
    }
}
fn average<T: Real>(values: &[T]) -> Option<T> {
    if values.is_empty() {
        None
    } else {
        Some(running_sum(values.iter().copied()) / T::constant(values.len() as f64))
    }
}
/// The descriptor rows of a state's candidates.
fn descriptor_rows<T: Real>(rows: &Candidates<T>) -> Vec<[T; DESCRIPTORS]> {
    let d = &rows.descriptors;
    (0..d.nrows())
        .map(|r| std::array::from_fn(|c| d[(r, c)]))
        .collect()
}

/// The pairwise ranker of `states` (their descriptor rows and targets).
pub fn ranker<T: Real>(states: &[&State<T>], l2: T) -> Result<Option<Ranker<T>>> {
    let rows: Vec<Vec<[T; DESCRIPTORS]>> =
        states.iter().map(|s| descriptor_rows(&s.rows)).collect();
    let samples: Vec<Sample<T>> = states
        .iter()
        .zip(&rows)
        .map(|(s, d)| Sample {
            descriptors: d,
            targets: &s.targets,
        })
        .collect();
    Ranker::fit(&samples, l2)
}

/// Every kind of `options.kinds` trained on `states`, the proposal kind being the last one.
fn trained<T: Real>(
    context: &Context,
    states: &[&State<T>],
    options: &Options<T>,
) -> Result<Model<T>> {
    let mut model = if options.kinds.contains(&Kind::Graph) {
        train(context, states, options)?
    } else {
        let (mean, std, _) = normalized(states);
        Model {
            kind: Kind::Ranker,
            parameters: None,
            ranker: None,
            edit: None,
            mean,
            std,
            ready: false,
            report: Value::Null,
            mixing: options.mixing,
            temperature: options.temperature,
        }
    };
    if options.kinds.contains(&Kind::Ranker) {
        model.ranker = ranker(states, options.l2)?;
    }
    model.kind = *options
        .kinds
        .last()
        .ok_or_else(|| invalid("at least one proposal model kind is required"))?;
    Ok(model)
}

/// A correlation for the run log (`f64`, the widening exact); `null` when it is undefined.
fn logged<T: Real>(value: Option<T>) -> Option<f64> {
    value.map(|v| v.report())
}

/// Trains every kind of `options.kinds` on `dataset`, holding groups out to judge each against the
/// gradient, in the precision `T` of the data and options.
pub fn fit<T: Real>(
    context: &Context,
    dataset: &Dataset<T>,
    options: &Options<T>,
) -> Result<Model<T>> {
    options.validate()?;
    let mut random = Rng(options.seed);
    let mut groups = dataset.groups.clone();
    shuffle(&mut groups, &mut random);
    let nfolds = options.folds.unwrap_or(groups.len()).min(groups.len());
    let mut curve = Vec::new();
    // Of the full-data point: the pooled within-state correlations per kind and of the gradient,
    // and per held-out group the averages that decide the wins.
    let mut pooled = BTreeMap::<Kind, Vec<T>>::new();
    let mut full_gradient = Vec::new();
    let mut per_group: Vec<(BTreeMap<Kind, Option<T>>, T)> = Vec::new();
    if groups.len() >= 3 {
        for &fraction in &options.fractions {
            let mut folds = Vec::new();
            pooled.clear();
            full_gradient.clear();
            per_group.clear();
            for fold in 0..nfolds {
                let held_out: Vec<_> = groups
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % nfolds == fold)
                    .map(|(_, g)| g.as_str())
                    .collect();
                let mut training: Vec<_> = dataset
                    .states
                    .iter()
                    .filter(|s| !held_out.contains(&s.group.as_str()))
                    .collect();
                shuffle(&mut training, &mut random);
                let kept = (T::constant(training.len() as f64) * fraction).ceil();
                training.truncate((kept.report() as usize).max(1));
                let mut model = trained(context, &training, options)?;
                let mut by_group = BTreeMap::<String, (BTreeMap<Kind, Vec<T>>, Vec<T>)>::new();
                for state in dataset
                    .states
                    .iter()
                    .filter(|s| held_out.contains(&s.group.as_str()) && s.targets.len() >= 3)
                {
                    let observed: Vec<T> = state.changes.iter().map(|&v| -v).collect();
                    let entry = by_group.entry(state.group.clone()).or_default();
                    for &kind in &options.kinds {
                        if kind == Kind::Ranker && model.ranker.is_none() {
                            continue;
                        }
                        model.kind = kind;
                        let scores = model.scores(context, &state.graph, &state.rows)?;
                        if let Some(value) = spearman(&scores, &observed) {
                            entry.0.entry(kind).or_default().push(value);
                            pooled.entry(kind).or_default().push(value);
                        }
                    }
                    if let Some(value) = spearman(&state.gradients, &observed) {
                        entry.1.push(value);
                        full_gradient.push(value);
                    }
                }
                let mut metrics = Vec::new();
                for (group, (learned, gradient)) in by_group {
                    let learned: BTreeMap<Kind, Option<T>> = options
                        .kinds
                        .iter()
                        .map(|&k| (k, learned.get(&k).and_then(|v| average(v))))
                        .collect();
                    let gradient = average(&gradient);
                    let mut entry = json!({"group":group,"gradient":logged(gradient)});
                    for (kind, value) in &learned {
                        entry[kind.name()] = json!(logged(*value));
                    }
                    metrics.push(entry);
                    if let Some(baseline) = gradient {
                        per_group.push((learned, baseline));
                    }
                }
                folds.push(
                    json!({"held_out":held_out,"train_states":training.len(),"groups":metrics}),
                );
            }
            let mut within = json!({"gradient":{"spearman":logged(average(&full_gradient))}});
            for kind in &options.kinds {
                within[kind.name()] =
                    json!({"spearman": logged(pooled.get(kind).and_then(|v| average(v)))});
            }
            curve.push(json!({"fraction":fraction.report(),"folds":folds,"within_state":within}));
        }
    }
    let gradient = average(&full_gradient);
    let valid_groups = per_group.len();
    let metric = |value: Option<T>| {
        value.map_or_else(|| "undefined".into(), |v| format!("{:.3}", v.report()))
    };
    let mut passed: Vec<(T, Kind, usize)> = Vec::new();
    let mut verdicts = Vec::new();
    for &kind in &options.kinds {
        let value = pooled.get(&kind).and_then(|v| average(v));
        let wins = per_group
            .iter()
            .filter(|(learned, baseline)| {
                learned
                    .get(&kind)
                    .copied()
                    .flatten()
                    .is_some_and(|v| v > *baseline)
            })
            .count();
        if let Some((v, b)) = value.zip(gradient) {
            if valid_groups >= 3 && wins * 2 > valid_groups && v >= b + T::constant(0.05) {
                passed.push((v, kind, wins));
            }
        }
        verdicts.push(format!(
            "{} {} ({wins} of {valid_groups} groups)",
            kind.name(),
            metric(value)
        ));
    }
    // The highest correlation; a tie goes to the simpler kind (the ranker).
    let chosen = passed
        .iter()
        .copied()
        .max_by(|a, b| a.0.total_order(b.0).then(b.1.cmp(&a.1)));
    let reason = if groups.len() < 3 {
        format!(
            "{} groups; at least three are needed to hold one out and train on two",
            groups.len()
        )
    } else if valid_groups < 3 {
        format!("only {valid_groups} held-out groups have nonconstant states with three or more insertions; record chains with screen_insertions")
    } else if let Some((value, kind, wins)) = chosen {
        format!("{}: within-state Spearman {:.3} against the gradient's {}, better in {wins} of {valid_groups} groups", kind.name(), value.report(), metric(gradient))
    } else {
        format!("within-state Spearman: gradient {}, {}; a model needs the gradient's plus 0.05 and most groups", metric(gradient), verdicts.join(", "))
    };
    let states: Vec<_> = dataset.states.iter().collect();
    let mut model = trained(context, &states, options)?;
    let ready = chosen.is_some();
    if let Some((_, kind, _)) = chosen {
        model.kind = kind;
    }
    if model.kind == Kind::Ranker && model.ranker.is_none() {
        // No state holds a pair: the ranker cannot draw, and the model is not ready.
        model.kind = *options
            .kinds
            .iter()
            .find(|&&k| k == Kind::Graph)
            .unwrap_or(&Kind::Ranker);
    }
    model.ready = ready && (model.kind != Kind::Ranker || model.ranker.is_some());
    let kinds: Vec<_> = options.kinds.iter().map(|k| k.name()).collect();
    model.report = json!({"ready":model.ready,"kind":model.kind.name(),"reason":reason,"groups":groups.len(),"states":states.len(),
        "insertions":dataset.observations,"curve":curve,"kinds":kinds,"held_out_groups":valid_groups,
        "wins":chosen.map_or(0, |c| c.2)});
    Ok(model)
}

fn train_edit_gnn<T: Real>(
    context: &Context,
    parameters: &mut Parameters<T>,
    mean: &[T; 9],
    std: &[T; 9],
    edit_data: &EditDataset<T>,
    options: &Options<T>,
) -> Result<()> {
    let subset: Vec<&EditState<T>> = edit_data
        .states
        .iter()
        .filter(|s| matches!(s.kind, EditKind::Delete | EditKind::Replace) && s.targets.len() >= 2)
        .collect();
    if subset.is_empty() {
        return Ok(());
    }
    let zeros = || {
        parameters
            .values
            .iter()
            .map(|(k, v)| (k.clone(), DMatrix::<T>::zeros(v.nrows(), v.ncols())))
            .collect::<BTreeMap<_, _>>()
    };
    let (mut first, mut second, mut grad) = (zeros(), zeros(), zeros());
    let mut random = Rng(options.seed ^ 0x9e37_79b9);
    let mut order: Vec<usize> = (0..subset.len()).collect();
    let steps = options
        .min_steps
        .min(200)
        .max(options.epochs.min(40))
        .max(10);
    for step in 1..=steps {
        shuffle(&mut order, &mut random);
        let selected = &order[..options.batch.min(order.len())];
        let mut tape = Tape::<T>::new(context);
        let variables = parameters.variables(&mut tape)?;
        let mut embeddings = BTreeMap::new();
        let mut outputs = Vec::new();
        for &idx in selected {
            let state = subset[idx];
            let id_ptr = std::sync::Arc::as_ptr(&state.graph) as usize;
            let (zh, za) = if let Some(pair) = embeddings.get(&id_ptr) {
                *pair
            } else {
                let pair = network::embed(&mut tape, &variables, &state.graph)?;
                embeddings.insert(id_ptr, pair);
                pair
            };
            let output = network::training_head(
                &mut tape,
                &variables,
                (zh, za),
                &state.rows,
                network::ScoreFeatures {
                    mean,
                    std,
                    curvatures: state.curvatures.as_deref(),
                    positions: Some(&state.positions),
                    move_kind: state.kind,
                },
            )?;
            let floor = T::constant(1e-3);
            let scale = if options.label_temperature > floor {
                options.label_temperature
            } else {
                floor
            };
            let (_, adjoint) = first_choice(tape.value(output).as_slice(), &state.targets, scale)?;
            outputs.push((
                output,
                DMatrix::from_column_slice(adjoint.len(), 1, &adjoint)
                    / T::constant(selected.len() as f64),
            ));
            if state.targets.iter().any(|&t| t > T::ZERO) {
                let move_out = network::move_logits_from_occ(
                    &mut tape,
                    &variables,
                    (zh, za),
                    &state.rows.occupancy,
                )?;
                let raw = tape.value(move_out);
                let l = [raw[(0, 0)], raw[(0, 1)], raw[(0, 2)]];
                let max_l = l
                    .iter()
                    .copied()
                    .fold(l[0], |a, b| if b > a { b } else { a });
                let exps = [
                    (l[0] - max_l).exp(),
                    (l[1] - max_l).exp(),
                    (l[2] - max_l).exp(),
                ];
                let sum = exps[0] + exps[1] + exps[2];
                let target_idx = match state.kind {
                    EditKind::Insert => 0,
                    EditKind::Delete => 1,
                    EditKind::Replace => 2,
                };
                let inv_n = T::constant(1.0 / selected.len() as f64);
                let move_adj = DMatrix::from_fn(1, 3, |_, j| {
                    let p = exps[j] / sum;
                    (if j == target_idx { p - T::ONE } else { p }) * inv_n
                });
                outputs.push((move_out, move_adj));
            }
        }
        tape.backward_many(&outputs)?;
        for (name, sum) in &mut grad {
            sum.copy_from(tape.gradient(variables[name]));
        }
        drop(tape);
        adam_update_map(
            &mut parameters.values,
            &mut first,
            &mut second,
            &grad,
            step,
            options,
            |k| {
                matches!(
                    k,
                    "w_delete_head"
                        | "w_delete_desc"
                        | "w_replace_head"
                        | "w_replace_desc"
                        | "w_move_head"
                        | "b_move_head"
                )
            },
        )?;
    }
    Ok(())
}

/// The model file of a training run on the recorded observations `data`, in the precision `T` of
/// `options`: the data are read into it, the networks trained in it, and the file holds `T`'s
/// numbers.
pub fn fit_json<T: Real>(
    context: &Context,
    data: &str,
    group_by: &str,
    options: &Options<T>,
) -> Result<String> {
    context.run(|| {
        let dataset = Dataset::<T>::from_json(context, data, group_by)?;
        let mut model = fit(context, &dataset, options)?;
        if let Ok(edit_data) = EditDataset::<T>::from_json(
            context,
            data,
            group_by,
            &[EditKind::Insert, EditKind::Delete, EditKind::Replace],
        ) {
            let has_edit_or_curvature = edit_data.counts[1] > 0
                || edit_data.counts[2] > 0
                || edit_data.states.iter().any(|s| s.curvatures.is_some());
            if has_edit_or_curvature {
                if let Some(params) = model.parameters.as_mut() {
                    train_edit_gnn(
                        context,
                        params,
                        &model.mean,
                        &model.std,
                        &edit_data,
                        options,
                    )?;
                }
                let edit = fit_edit_model(&edit_data, options.l2)?;
                if edit.insert.is_some() || edit.delete.is_some() || edit.replace.is_some() {
                    model = model.with_edit(edit);
                }
            }
        }
        serde_json::to_string(&model.as_json()).map_err(|e| invalid(&e.to_string()))
    })
}

/// Feature width for multi-move edit ranking: 9 base descriptors (`DESCRIPTORS`), sequence
/// commutator overlap (`BG3`), compressed diagonal curvature (`BG4`), and normalized edit
/// position (`BG1`).
pub const EDIT_FEATURES: usize = DESCRIPTORS + 3;

/// Builds `EDIT_FEATURES`-column feature rows for one multi-move [`EditState`].
pub fn edit_feature_rows<T: Real>(state: &EditState<T>) -> Vec<[T; EDIT_FEATURES]> {
    state
        .rows
        .edit_features(state.curvatures.as_deref(), Some(&state.positions))
}

/// Multi-move pairwise proposal heads trained over [`EditDataset`] (`BG1` + `BG3` + `BG4`), held
/// in the precision `T` they were fitted in.
#[derive(Clone, Debug, PartialEq)]
pub struct EditModel<T: Real = f64> {
    pub insert: Option<PairwiseRanker<EDIT_FEATURES, T>>,
    pub delete: Option<PairwiseRanker<EDIT_FEATURES, T>>,
    pub replace: Option<PairwiseRanker<EDIT_FEATURES, T>>,
    pub l2: T,
}

impl<T: Real> EditModel<T> {
    /// Returns the fitted ranker for `kind`, if one had distinguishing training pairs.
    pub fn for_kind(&self, kind: EditKind) -> Option<&PairwiseRanker<EDIT_FEATURES, T>> {
        match kind {
            EditKind::Insert => self.insert.as_ref(),
            EditKind::Delete => self.delete.as_ref(),
            EditKind::Replace => self.replace.as_ref(),
        }
    }

    /// Scores every candidate move in `state` (higher means larger predicted energy decrease).
    pub fn score(&self, state: &EditState<T>) -> Result<Vec<T>> {
        let ranker = self.for_kind(state.kind).ok_or_else(|| {
            invalid(&format!(
                "edit model has no trained head for `{}` moves",
                state.kind.name()
            ))
        })?;
        Ok(edit_feature_rows(state)
            .iter()
            .map(|row| ranker.score(row))
            .collect())
    }
}

fn fit_edit_head<T: Real>(
    states: &[EditState<T>],
    kind: EditKind,
    l2: T,
) -> Result<Option<PairwiseRanker<EDIT_FEATURES, T>>> {
    let subset: Vec<(&EditState<T>, Vec<[T; EDIT_FEATURES]>)> = states
        .iter()
        .filter(|s| s.kind == kind)
        .map(|s| (s, edit_feature_rows(s)))
        .collect();
    let samples: Vec<PairwiseSample<'_, EDIT_FEATURES, T>> = subset
        .iter()
        .map(|(s, rows)| PairwiseSample {
            descriptors: rows,
            targets: &s.targets,
        })
        .collect();
    PairwiseRanker::fit(&samples, l2)
}

/// Fits independent per-move-kind `PairwiseRanker<EDIT_FEATURES>` heads over an [`EditDataset`].
pub fn fit_edit_model<T: Real>(dataset: &EditDataset<T>, l2: T) -> Result<EditModel<T>> {
    Ok(EditModel {
        insert: fit_edit_head(&dataset.states, EditKind::Insert, l2)?,
        delete: fit_edit_head(&dataset.states, EditKind::Delete, l2)?,
        replace: fit_edit_head(&dataset.states, EditKind::Replace, l2)?,
        l2,
    })
}

fn edit_head_json<T: Real>(ranker: Option<&PairwiseRanker<EDIT_FEATURES, T>>) -> Value {
    ranker.map_or(Value::Null, ranker_json)
}

impl<T: Real> EditModel<T> {
    /// Parses a schema-v1 serialized [`EditModel`] from JSON (each number rounded once into `T`).
    pub fn from_json(v: &Value) -> Result<Self> {
        if v["format"] != "mandacaru-edit-proposal-model"
            || v["version"] != 1
            || v["features"].as_u64() != Some(EDIT_FEATURES as u64)
        {
            return Err(invalid("unsupported edit proposal model schema"));
        }
        let l2 = v["l2"]
            .as_f64()
            .map(T::constant)
            .filter(|x| x.is_finite_value() && *x > T::ZERO)
            .ok_or_else(|| invalid("edit proposal model needs positive finite l2"))?;
        let head = |key: &str| -> Result<Option<PairwiseRanker<EDIT_FEATURES, T>>> {
            match v.get(key) {
                Some(h) if !h.is_null() => Ok(Some(parse_ranker_json(h)?)),
                _ => Ok(None),
            }
        };
        Ok(Self {
            insert: head("insert")?,
            delete: head("delete")?,
            replace: head("replace")?,
            l2,
        })
    }

    /// Serializes this multi-move edit ranker to schema-v1 JSON.
    pub fn as_json(&self) -> Value {
        json!({
            "format": "mandacaru-edit-proposal-model",
            "version": 1,
            "features": EDIT_FEATURES,
            "l2": self.l2.report(),
            "insert": edit_head_json(self.insert.as_ref()),
            "delete": edit_head_json(self.delete.as_ref()),
            "replace": edit_head_json(self.replace.as_ref()),
        })
    }
}

/// Parses a multi-move [`EditDataset`] from JSON and fits an [`EditModel`], returning JSON with
/// trained per-move heads alongside dataset group and move counts.
pub fn fit_edit_json<T: Real>(
    context: &Context,
    data: &str,
    group_by: &str,
    l2: T,
    moves: &[EditKind],
) -> Result<String> {
    context.run(|| {
        let dataset = EditDataset::<T>::from_json(context, data, group_by, moves)?;
        let model = fit_edit_model(&dataset, l2)?;
        let payload = json!({
            "format": "mandacaru-edit-proposal-model",
            "version": 1,
            "features": EDIT_FEATURES,
            "l2": model.l2.report(),
            "groups": dataset.groups,
            "counts": {
                "insert": dataset.counts[0],
                "delete": dataset.counts[1],
                "replace": dataset.counts[2],
            },
            "states": dataset.states.len(),
            "insert": edit_head_json(model.insert.as_ref()),
            "delete": edit_head_json(model.delete.as_ref()),
            "replace": edit_head_json(model.replace.as_ref()),
        });
        serde_json::to_string(&payload).map_err(|e| invalid(&e.to_string()))
    })
}
