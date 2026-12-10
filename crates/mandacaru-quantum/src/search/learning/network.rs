//! Two term/qubit message-passing layers and a first-choice scoring head.
use super::{
    data::EditKind,
    graph::{BipartiteGraph, Candidates, Matrix},
    ranker::{standardized, standardized_unclipped},
};
use mandacaru_math::{
    autodiff::Id, autodiff::Tape, product, random::Rng, running_sum, Context, Error, Real,
    Reservation, Result,
};
use nalgebra::DMatrix;
use serde_json::{json, Value};
use std::collections::BTreeMap;
pub const HIDDEN: usize = 32;
pub const LAYERS: usize = 2;
pub const HEAD: usize = 64;
pub const EMBEDDING: usize = 4 * HIDDEN + 3;
pub const GRAPH_WIDTH: usize = EMBEDDING + 3 * HIDDEN;
fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
/// The weights of the graph network, held in the precision `T` they were trained in.
#[derive(Debug)]
pub struct Parameters<T: Real = f64> {
    pub values: BTreeMap<String, DMatrix<T>>,
    _memory: Reservation,
}
fn layout() -> Vec<(String, usize, usize, bool)> {
    let mut result = vec![
        ("qubit_in".into(), 8, HIDDEN, false),
        ("qubit_bias".into(), 1, HIDDEN, true),
        ("term_in".into(), 6, HIDDEN, false),
        ("term_bias".into(), 1, HIDDEN, true),
        ("w1".into(), GRAPH_WIDTH + 12, HEAD, false),
        ("b1".into(), 1, HEAD, true),
        ("w2".into(), HEAD, 1, false),
        ("w_desc".into(), 12, 1, true),
        ("w_delete_head".into(), HEAD, 1, true),
        ("w_delete_desc".into(), 12, 1, true),
        ("w_replace_head".into(), HEAD, 1, true),
        ("w_replace_desc".into(), 12, 1, true),
        ("w_move_head".into(), EMBEDDING + HIDDEN, 3, true),
        ("b_move_head".into(), 1, 3, true),
    ];
    for layer in 0..LAYERS {
        for letter in 0..3 {
            for name in ["to_term", "to_qubit"] {
                result.push((format!("{name}.{layer}.{letter}"), HIDDEN, HIDDEN, false));
            }
        }
        for name in ["term_update", "qubit_update"] {
            result.push((format!("{name}.{layer}"), 2 * HIDDEN, HIDDEN, false));
            result.push((format!("{name}_bias.{layer}"), 1, HIDDEN, true));
        }
    }
    for letter in 0..3 {
        result.push((format!("readout.{letter}"), HIDDEN, HIDDEN, false));
    }
    result
}
impl<T: Real> Parameters<T> {
    pub fn new(context: &Context, seed: u64) -> Result<Self> {
        let shapes = layout();
        let cells = shapes.iter().try_fold(0usize, |n, (_, r, c, _)| {
            n.checked_add(product(&[*r, *c])?).ok_or(Error::Overflow)
        })?;
        let memory = context.reserve(
            product(&[cells, std::mem::size_of::<T>()])?
                .checked_add(shapes.len() * 256)
                .ok_or(Error::Overflow)?,
        )?;
        let mut random = Rng(seed);
        let mut values = BTreeMap::new();
        for (name, rows, columns, zero) in shapes {
            let value = if zero {
                DMatrix::zeros(rows, columns)
            } else {
                // The draw (an integer generator's `f64`) is rounded once; the scale is formed in `T`.
                let scale = T::constant(rows as f64).root();
                DMatrix::from_fn(rows, columns, |_, _| T::constant(random.normal()) / scale)
            };
            values.insert(name, value);
        }
        Ok(Self {
            values,
            _memory: memory,
        })
    }
    pub fn from_json(context: &Context, value: &Value) -> Result<Self> {
        let mut result = Self::new(context, 0)?;
        let entries = value
            .as_object()
            .ok_or_else(|| invalid("network weights must be an object"))?;
        for key in entries.keys() {
            if !result.values.contains_key(key) {
                return Err(invalid(
                    "network weight layout differs from this model schema",
                ));
            }
        }
        for (name, matrix) in &mut result.values {
            let Some(row) = entries.get(name) else {
                if name == "w_move_head" || name == "b_move_head" {
                    continue;
                }
                return Err(invalid(
                    "network weight layout differs from this model schema",
                ));
            };
            if row["rows"].as_u64() != Some(matrix.nrows() as u64)
                || row["columns"].as_u64() != Some(matrix.ncols() as u64)
            {
                return Err(invalid("network weight dimensions disagree"));
            }
            let data = row["values"]
                .as_array()
                .filter(|a| a.len() == matrix.len())
                .ok_or_else(|| invalid("network weight storage dimensions disagree"))?;
            for (target, value) in matrix.iter_mut().zip(data) {
                // A model file holds numbers as `f64`; each is rounded once into `T`.
                *target = value
                    .as_f64()
                    .map(T::constant)
                    .filter(|v| v.is_finite_value())
                    .ok_or_else(|| invalid("network weights must be finite"))?;
            }
        }
        Ok(result)
    }
    /// The weights as the `f64` a model file holds (the widening of `T` is exact).
    pub fn as_json(&self) -> Value {
        Value::Object(
            self.values
                .iter()
                .map(|(name, value)| {
                    let values = value.iter().map(|v| v.report()).collect::<Vec<f64>>();
                    (
                        name.clone(),
                        json!({"rows": value.nrows(), "columns": value.ncols(), "values": values}),
                    )
                })
                .collect(),
        )
    }
    /// The weights as leaves of `tape`, rounded once to its precision `U` (the identity when it
    /// is the precision they are held in).
    pub fn variables<U: Real>(&self, tape: &mut Tape<U>) -> Result<BTreeMap<String, Id>> {
        self.values
            .iter()
            .map(|(name, value)| {
                let leaf = value.map(|v| U::constant(v.report()));
                Ok((name.clone(), tape.leaf(&leaf)?))
            })
            .collect()
    }
}
/// A setup matrix of the graph (`f64`, built from the problem's metadata) rounded once to the
/// precision of the tape; the identity at `f64`.
fn narrow<T: Real>(matrix: &Matrix) -> DMatrix<T> {
    matrix.map(T::constant)
}
fn narrow_all<T: Real>(values: &[f64]) -> Vec<T> {
    values.iter().map(|&v| T::constant(v)).collect()
}
pub fn embed<T: Real>(
    tape: &mut Tape<T>,
    p: &BTreeMap<String, Id>,
    graph: &BipartiteGraph,
) -> Result<(Id, Id)> {
    let q = tape.constant(&narrow(&graph.qubit))?;
    let h = tape.constant(&narrow(&graph.term))?;
    let mut hq = tape.matmul(q, p["qubit_in"])?;
    hq = tape.add(hq, p["qubit_bias"])?;
    hq = tape.tanh(hq)?;
    let mut hp = tape.matmul(h, p["term_in"])?;
    hp = tape.add(hp, p["term_bias"])?;
    hp = tape.tanh(hp)?;
    let incidence = graph
        .incidence
        .iter()
        .map(|m| tape.constant(&narrow(m)))
        .collect::<Result<Vec<_>>>()?;
    let weighted = graph
        .weighted
        .iter()
        .map(|m| tape.constant(&narrow(&m.transpose())))
        .collect::<Result<Vec<_>>>()?;
    for layer in 0..LAYERS {
        let mut message = None;
        for (letter, &edge) in incidence.iter().enumerate() {
            let transformed = tape.matmul(hq, p[&format!("to_term.{layer}.{letter}")])?;
            let part = tape.matmul(edge, transformed)?;
            message = Some(if let Some(prior) = message {
                tape.add(prior, part)?
            } else {
                part
            });
        }
        let message = message.ok_or_else(|| {
            mandacaru_math::Error::Invalid("no Pauli-to-term incidence edges".into())
        })?;
        let message = tape.scale_rows(message, &narrow_all(&graph.support))?;
        let combined = tape.concat(&[hp, message])?;
        let update = tape.matmul(combined, p[&format!("term_update.{layer}")])?;
        let update = tape.add(update, p[&format!("term_update_bias.{layer}")])?;
        let update = tape.tanh(update)?;
        hp = tape.add(hp, update)?;
        let mut message = None;
        for (letter, &edge) in weighted.iter().enumerate() {
            let transformed = tape.matmul(hp, p[&format!("to_qubit.{layer}.{letter}")])?;
            let part = tape.matmul(edge, transformed)?;
            message = Some(if let Some(prior) = message {
                tape.add(prior, part)?
            } else {
                part
            });
        }
        let message = message.ok_or_else(|| {
            mandacaru_math::Error::Invalid("no Pauli-to-qubit weighted edges".into())
        })?;
        let message = tape.scale_rows(message, &narrow_all(&graph.reach))?;
        let combined = tape.concat(&[hq, message])?;
        let update = tape.matmul(combined, p[&format!("qubit_update.{layer}")])?;
        let update = tape.add(update, p[&format!("qubit_update_bias.{layer}")])?;
        let update = tape.tanh(update)?;
        hq = tape.add(hq, update)?;
    }
    let mut za = None;
    for letter in 0..3 {
        let transformed = tape.matmul(hq, p[&format!("readout.{letter}")])?;
        let edge = tape.constant(&narrow(&graph.pool[letter]))?;
        let part = tape.matmul(edge, transformed)?;
        za = Some(if let Some(prior) = za {
            tape.add(prior, part)?
        } else {
            part
        });
    }
    let za = za.ok_or_else(|| mandacaru_math::Error::Invalid("no pool readout edges".into()))?;
    let nq = tape.value(hq).nrows();
    let average = tape.constant(&DMatrix::<T>::from_element(
        1,
        nq,
        T::ONE / T::constant(nq as f64),
    ))?;
    let ones = tape.constant(&DMatrix::<T>::from_element(1, nq, T::ONE))?;
    let mean_q = tape.matmul(average, hq)?;
    let sum_q = tape.matmul(ones, hq)?;
    let term_weights = narrow_all::<T>(&graph.term_weights);
    let total = running_sum(term_weights.iter().copied()) + T::constant(1e-12);
    let weights = tape.constant(&DMatrix::<T>::from_row_slice(
        1,
        term_weights.len(),
        &term_weights,
    ))?;
    let weights_normalized =
        tape.constant(&DMatrix::<T>::from_fn(1, term_weights.len(), |_, c| {
            term_weights[c] / total
        }))?;
    let mean_p = tape.matmul(weights_normalized, hp)?;
    let sum_p = tape.matmul(weights, hp)?;
    let global = tape.constant(&narrow(&graph.global))?;
    Ok((tape.concat(&[mean_q, sum_q, mean_p, sum_p, global])?, za))
}
/// Evaluates canonical 12-feature GNN candidate scores (`[base(9), overlap, curvature, pos]`)
/// for `move_kind` (`Insert`, `Delete`, `Replace`).
/// Normalization and edit-context features for scoring candidate moves.
#[derive(Clone, Copy)]
pub struct ScoreFeatures<'a, T: Real = f64> {
    /// The descriptor statistics of the model, in the precision of the tape.
    pub mean: &'a [T; 9],
    pub std: &'a [T; 9],
    pub curvatures: Option<&'a [T]>,
    pub positions: Option<&'a [usize]>,
    pub move_kind: EditKind,
}

pub fn scores<T: Real>(
    tape: &mut Tape<T>,
    p: &BTreeMap<String, Id>,
    graph: &BipartiteGraph,
    rows: &Candidates<T>,
    features: ScoreFeatures<'_, T>,
) -> Result<Id> {
    let (zh, za) = embed(tape, p, graph)?;
    head(tape, p, (zh, za), rows, features)
}

/// The scoring head of an applied model: the descriptors are standardized with the apply-time
/// clip ([`standardized`]).
pub fn head<T: Real>(
    tape: &mut Tape<T>,
    p: &BTreeMap<String, Id>,
    embeddings: (Id, Id),
    rows: &Candidates<T>,
    features: ScoreFeatures<'_, T>,
) -> Result<Id> {
    head_with(tape, p, embeddings, rows, features, standardized)
}

/// The scoring head of a training forward pass: the same network, with the descriptors
/// standardized unclipped ([`standardized_unclipped`]), as the ranker's fit does. The clip guards
/// an applied model against a state it never saw; it is not part of what is trained.
pub fn training_head<T: Real>(
    tape: &mut Tape<T>,
    p: &BTreeMap<String, Id>,
    embeddings: (Id, Id),
    rows: &Candidates<T>,
    features: ScoreFeatures<'_, T>,
) -> Result<Id> {
    head_with(tape, p, embeddings, rows, features, standardized_unclipped)
}

fn head_with<T: Real>(
    tape: &mut Tape<T>,
    p: &BTreeMap<String, Id>,
    (zh, za): (Id, Id),
    rows: &Candidates<T>,
    features: ScoreFeatures<'_, T>,
    standardize: fn(T, T, T) -> T,
) -> Result<Id> {
    let ScoreFeatures {
        mean,
        std,
        curvatures,
        positions,
        move_kind,
    } = features;
    if std.iter().any(|v| !v.is_finite_value() || *v <= T::ZERO)
        || mean.iter().any(|v| !v.is_finite_value())
    {
        return Err(invalid(
            "descriptor normalization requires finite means and positive scales",
        ));
    }
    let count = rows.operators.len();
    let zh = tape.repeat(zh, count)?;
    let occupancy = tape.constant(&rows.occupancy)?;
    let positional = tape.constant(&rows.positional)?;
    let mean_c = tape.matmul(occupancy, za)?;
    let mean_pos = tape.matmul(positional, za)?;
    let mean_c = tape.repeat(mean_c, count)?;
    let mean_pos = tape.repeat(mean_pos, count)?;
    let candidate = tape.gather(za, &rows.operators)?;
    let features = tape.concat(&[zh, mean_c, mean_pos, candidate])?;
    let normalized = tape.normalize_rows(features, T::constant(1e-6))?;
    let edit_rows = rows.edit_features(curvatures, positions);
    let descriptors = tape.constant(&DMatrix::<T>::from_fn(count, 12, |r, c| {
        if c < 9 {
            standardize(edit_rows[r][c], mean[c], std[c])
        } else {
            edit_rows[r][c]
        }
    }))?;
    let input = tape.concat(&[normalized, descriptors])?;
    let hidden = tape.matmul(input, p["w1"])?;
    let hidden = tape.add(hidden, p["b1"])?;
    let hidden = tape.tanh(hidden)?;
    let (head_key, desc_key) = match move_kind {
        EditKind::Insert => ("w2", "w_desc"),
        EditKind::Delete => ("w_delete_head", "w_delete_desc"),
        EditKind::Replace => ("w_replace_head", "w_replace_desc"),
    };
    let nonlinear = tape.matmul(hidden, p[head_key])?;
    let linear = tape.matmul(descriptors, p[desc_key])?;
    tape.add(linear, nonlinear)
}

/// Evaluates the 3-logit move-type head `[insert, delete, replace]` for `(graph, occupancy)`.
pub fn move_logits_from_occ<T: Real>(
    tape: &mut Tape<T>,
    p: &BTreeMap<String, Id>,
    (zh, za): (Id, Id),
    occ: &DMatrix<T>,
) -> Result<Id> {
    let occ_id = tape.constant(occ)?;
    let mean_c = tape.matmul(occ_id, za)?;
    let state = tape.concat(&[zh, mean_c])?;
    let logits = tape.matmul(state, p["w_move_head"])?;
    tape.add(logits, p["b_move_head"])
}

/// Evaluates the 3-logit move-type head `[insert, delete, replace]` for `(graph, sequence)`.
pub fn move_logits<T: Real>(
    tape: &mut Tape<T>,
    p: &BTreeMap<String, Id>,
    (zh, za): (Id, Id),
    sequence: &[usize],
    pool_size: usize,
) -> Result<Id> {
    let mut occ = DMatrix::<T>::zeros(1, pool_size);
    if !sequence.is_empty() {
        let inv = T::constant(1.0 / sequence.len() as f64);
        for &op in sequence {
            if op < pool_size {
                occ[(0, op)] += inv;
            }
        }
    }
    move_logits_from_occ(tape, p, (zh, za), &occ)
}
