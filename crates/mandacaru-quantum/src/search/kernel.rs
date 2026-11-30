//! Reversible bounded architecture edits, including duplicate action masses.
//!
//! Three moves: insert, delete and replace (no swap). An insertion or a replacement draws its
//! operator from the proposal softmax. Every move draws its POSITION by positional importance: the
//! operator at position `i` of a sequence of length `L` has importance `(L - i + 1) / L`, so the
//! first operator is the most important and the last the least, and a less important position is
//! more likely to be removed, replaced or inserted at ([`position_weights`]). A deletion or a
//! replacement reads the removal weights of the source sequence, an insertion its insertion-slot
//! weights; both are taken explicitly, so a learned proposal can supply them. The weights of the
//! positional prior depend on the length alone, so the reverse move's probability is exact and the
//! Metropolis-Hastings test stays exact.
use mandacaru_math::{product, random::Rng, Context, Error, Reservation, Result};
fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Insert,
    Delete,
    Replace,
}
impl Move {
    pub fn name(self) -> &'static str {
        match self {
            Self::Insert => "insert",
            Self::Delete => "delete",
            Self::Replace => "replace",
        }
    }
    fn index(self) -> usize {
        match self {
            Self::Insert => 0,
            Self::Delete => 1,
            Self::Replace => 2,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    pub kind: Move,
    pub position: usize,
    pub operator: usize,
}
impl Action {
    pub fn apply(self, source: &[usize]) -> Vec<usize> {
        let mut result = source.to_vec();
        match self.kind {
            Move::Insert => result.insert(self.position, self.operator),
            Move::Delete => {
                result.remove(self.position);
            }
            Move::Replace => result[self.position] = self.operator,
        }
        result
    }
    pub fn transfer(self, parameters: &[f64], inherit: bool) -> Vec<f64> {
        let mut result = parameters.to_vec();
        match self.kind {
            Move::Insert => result.insert(self.position, 0.),
            Move::Delete => {
                result.remove(self.position);
            }
            Move::Replace => {
                if !inherit {
                    result[self.position] = 0.;
                }
            }
        }
        result
    }
    fn matches(self, source: &[usize], target: &[usize]) -> bool {
        match self.kind {
            Move::Insert => {
                target.len() == source.len() + 1
                    && target[self.position] == self.operator
                    && source[..self.position] == target[..self.position]
                    && source[self.position..] == target[self.position + 1..]
            }
            Move::Delete => {
                source.len() == target.len() + 1
                    && source[..self.position] == target[..self.position]
                    && source[self.position + 1..] == target[self.position..]
            }
            Move::Replace => {
                source.len() == target.len()
                    && target[self.position] == self.operator
                    && source
                        .iter()
                        .zip(target)
                        .enumerate()
                        .all(|(i, (a, b))| i == self.position || a == b)
            }
        }
    }
}
pub struct Actions {
    pub items: Vec<(Action, f64)>,
    _memory: Reservation,
}
/// Bounded reversible Metropolis–Hastings proposal kernel over operator sequences $C \in \mathcal{P}^L$
/// with $0 \le L \le L_{\max}$.
///
/// Proposal probability $q(C' \mid C)$ sums over all edit actions (`Insert`, `Delete`, `Replace`)
/// that map `source` $C$ to `target` $C'$, preserving exact detailed balance when paired with
/// [`log_acceptance`].
///
/// # Examples
///
/// ```
/// use mandacaru_math::Context;
/// use mandacaru_quantum::search::kernel::{self, Kernel};
///
/// let ctx = Context::new(Some(1), 16 << 20).unwrap();
/// let kernel = Kernel::new(3, 4, [1.0, 1.0, 1.0]).unwrap();
/// let probs = kernel::softmax(&[1.0, 0.2, 0.1], 0.1).unwrap();
/// let slots = kernel::position_weights(3, 0.5).unwrap();
/// let rem = kernel::position_weights(2, 0.5).unwrap();
/// let log_q = kernel
///     .log_q(&ctx, &[0, 1, 2], &[0, 2], &probs, &slots, &rem)
///     .unwrap();
/// assert!(log_q.is_finite());
/// ```
pub struct Kernel {
    pub pool: usize,
    pub max_length: usize,
    pub weights: [f64; 3],
}
impl Kernel {
    pub fn new(pool: usize, max_length: usize, weights: [f64; 3]) -> Result<Self> {
        if pool == 0
            || max_length == 0
            || weights.iter().any(|w| !w.is_finite() || *w < 0.)
            || !weights.iter().sum::<f64>().is_finite()
            || weights[0] <= 0.
            || weights[1] <= 0.
        {
            return Err(invalid("architecture search needs a nonempty pool, positive length bound, and reversible insertion/deletion weights"));
        }
        Ok(Self {
            pool,
            max_length,
            weights,
        })
    }
    /// The probability mass of each move kind at a sequence of `length` operators: its weight over
    /// the weights of the kinds that are possible there (insertion needs room, deletion a
    /// nonempty sequence, replacement a nonempty sequence and a second operator).
    fn masses(&self, length: usize) -> [f64; 3] {
        let valid = [
            length < self.max_length,
            length > 0,
            length > 0 && self.pool > 1,
        ];
        let normalization = self
            .weights
            .iter()
            .zip(valid)
            .filter(|(_, v)| *v)
            .map(|(w, _)| w)
            .sum::<f64>();
        let mass = |kind: Move| {
            if valid[kind.index()] {
                self.weights[kind.index()] / normalization
            } else {
                0.
            }
        };
        [mass(Move::Insert), mass(Move::Delete), mass(Move::Replace)]
    }
    fn check_removal(&self, length: usize, removal: &[f64]) -> Result<()> {
        if removal.len() != length
            || removal.iter().any(|p| !p.is_finite() || *p <= 0.)
            || (length > 0 && (removal.iter().sum::<f64>() - 1.).abs() > 1e-9)
        {
            return Err(invalid(
                "removal weights must be positive, normalized and one per operator",
            ));
        }
        Ok(())
    }
    fn check_insertion(&self, length: usize, insertion: &[f64]) -> Result<()> {
        if insertion.len() != length + 1
            || insertion.iter().any(|p| !p.is_finite() || *p <= 0.)
            || (insertion.iter().sum::<f64>() - 1.).abs() > 1e-9
        {
            return Err(invalid(
                "insertion weights must be positive, normalized and one per slot",
            ));
        }
        Ok(())
    }
    fn check_sequence(&self, source: &[usize]) -> Result<()> {
        if source.len() > self.max_length || source.iter().any(|i| *i >= self.pool) {
            return Err(invalid(
                "architecture indices and positive normalized proposal weights must match the pool",
            ));
        }
        Ok(())
    }
    fn check_probabilities(&self, probabilities: &[f64]) -> Result<()> {
        if probabilities.len() != self.pool
            || probabilities.iter().any(|p| !p.is_finite() || *p <= 0.)
            || (probabilities.iter().sum::<f64>() - 1.).abs() > 1e-9
        {
            return Err(invalid(
                "architecture indices and positive normalized proposal weights must match the pool",
            ));
        }
        Ok(())
    }
    pub fn actions(
        &self,
        context: &Context,
        source: &[usize],
        probabilities: &[f64],
        insertion: &[f64],
        removal: &[f64],
    ) -> Result<Actions> {
        let length = source.len();
        self.check_insertion(length, insertion)?;
        self.check_removal(length, removal)?;
        self.check_sequence(source)?;
        self.check_probabilities(probabilities)?;
        let masses = self.masses(length);
        let mass = |kind: Move| masses[kind.index()];
        let capacity = product(&[length.checked_add(1).ok_or(Error::Overflow)?, self.pool, 2])?
            .checked_add(length)
            .ok_or(Error::Overflow)?;
        let memory = context.reserve(product(&[capacity, 64])?)?;
        let mut items = Vec::with_capacity(capacity);
        if mass(Move::Insert) > 0. {
            for position in 0..=length {
                for (operator, &p) in probabilities.iter().enumerate() {
                    items.push((
                        Action {
                            kind: Move::Insert,
                            position,
                            operator,
                        },
                        mass(Move::Insert) * p * insertion[position],
                    ));
                }
            }
        }
        if mass(Move::Delete) > 0. {
            for position in 0..length {
                items.push((
                    Action {
                        kind: Move::Delete,
                        position,
                        operator: 0,
                    },
                    mass(Move::Delete) * removal[position],
                ));
            }
        }
        if mass(Move::Replace) > 0. {
            for (position, &current) in source.iter().enumerate() {
                let remaining = probabilities
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != current)
                    .map(|(_, p)| p)
                    .sum::<f64>();
                for (operator, &p) in probabilities
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != current)
                {
                    items.push((
                        Action {
                            kind: Move::Replace,
                            position,
                            operator,
                        },
                        mass(Move::Replace) * removal[position] * p / remaining,
                    ));
                }
            }
        }
        Ok(Actions {
            items,
            _memory: memory,
        })
    }
    pub fn draw(
        &self,
        context: &Context,
        source: &[usize],
        probabilities: &[f64],
        insertion: &[f64],
        removal: &[f64],
        random: &mut Rng,
    ) -> Result<Action> {
        let actions = self.actions(context, source, probabilities, insertion, removal)?;
        let mut draw = random.uniform();
        for (action, p) in &actions.items {
            draw -= p;
            if draw < 0. {
                return Ok(*action);
            }
        }
        actions
            .items
            .last()
            .map(|(a, _)| *a)
            .ok_or_else(|| invalid("no reversible architecture edit is available"))
    }
    pub fn log_q(
        &self,
        context: &Context,
        target: &[usize],
        source: &[usize],
        probabilities: &[f64],
        insertion: &[f64],
        removal: &[f64],
    ) -> Result<f64> {
        Ok(self
            .actions(context, source, probabilities, insertion, removal)?
            .items
            .iter()
            .filter(|(a, _)| a.matches(source, target))
            .map(|(_, p)| p)
            .sum::<f64>()
            .ln())
    }
    /// [`Self::log_q`] for the one move kind that connects `source` to `target`, reading only the
    /// weights of that kind: an insertion reads the operator `probabilities` and the `insertion`
    /// slot weights, a deletion the `removal` weights, a replacement the `probabilities` and the
    /// `removal` weights. A weight the kind does not read may be `None`, so a caller need not
    /// compute it. The result is bit-equal to [`Self::log_q`]: the same mass, the same per-action
    /// expression and the same ascending-position sum over the actions that match. Sequences that
    /// no single edit connects have probability zero.
    pub fn log_q_matched(
        &self,
        target: &[usize],
        source: &[usize],
        probabilities: Option<&[f64]>,
        insertion: Option<&[f64]>,
        removal: Option<&[f64]>,
    ) -> Result<f64> {
        let length = source.len();
        self.check_sequence(source)?;
        let missing = |what: &str| {
            invalid(&format!(
                "the {what} weights of the source state were not computed"
            ))
        };
        let masses = self.masses(length);
        let mut terms = Vec::new();
        if target.len() == length + 1 {
            let probabilities = probabilities.ok_or_else(|| missing("operator"))?;
            let insertion = insertion.ok_or_else(|| missing("insertion"))?;
            self.check_probabilities(probabilities)?;
            self.check_insertion(length, insertion)?;
            for position in 0..=length {
                if let Some(&operator) = target.get(position) {
                    let action = Action {
                        kind: Move::Insert,
                        position,
                        operator,
                    };
                    if masses[0] > 0. && operator < self.pool && action.matches(source, target) {
                        terms.push(masses[0] * probabilities[operator] * insertion[position]);
                    }
                }
            }
        } else if length == target.len() + 1 {
            let removal = removal.ok_or_else(|| missing("removal"))?;
            self.check_removal(length, removal)?;
            for position in 0..length {
                let action = Action {
                    kind: Move::Delete,
                    position,
                    operator: 0,
                };
                if masses[1] > 0. && action.matches(source, target) {
                    terms.push(masses[1] * removal[position]);
                }
            }
        } else if length == target.len() {
            let probabilities = probabilities.ok_or_else(|| missing("operator"))?;
            let removal = removal.ok_or_else(|| missing("removal"))?;
            self.check_removal(length, removal)?;
            self.check_probabilities(probabilities)?;
            for (position, &current) in source.iter().enumerate() {
                let operator = target[position];
                let action = Action {
                    kind: Move::Replace,
                    position,
                    operator,
                };
                if masses[2] > 0.
                    && operator != current
                    && operator < self.pool
                    && action.matches(source, target)
                {
                    let remaining = probabilities
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != current)
                        .map(|(_, p)| p)
                        .sum::<f64>();
                    terms.push(masses[2] * removal[position] * probabilities[operator] / remaining);
                }
            }
        }
        Ok(terms.iter().sum::<f64>().ln())
    }
}
/// The positional weights of a sequence of `length` operators. Position $i = 1, \dots, L$ has
/// importance $I_i = (L - i + 1) / L$ (the first operator the most important, the last the least),
/// and
/// $r_i(L) = \exp(-I_i / \tau_p) \big/ \sum_j \exp(-I_j / \tau_p)$,
/// so a less important position is more likely to be removed or replaced. The insertion slots
/// $s = 1, \dots, L + 1$ of a sequence of length $L$ weigh $a_s(L) = r_s(L + 1)$, which is
/// `position_weights(L + 1, tau_p)`: one function gives both weight sets. The weights are
/// computed as $\exp(-(I_i - I_L) / \tau_p)$ over their sum, the same ratios without the
/// underflow of a small $\tau_p$. An empty sequence has no weights; a weight that underflows to
/// zero is an error, since the reverse move would lose its support.
pub fn position_weights(length: usize, position_temperature: f64) -> Result<Vec<f64>> {
    if !position_temperature.is_finite() || position_temperature <= 0. {
        return Err(invalid(
            "position weights need a positive finite position temperature",
        ));
    }
    let length_f = length as f64;
    let mut weights: Vec<f64> = (1..=length)
        .map(|i| (-((length - i) as f64 / length_f) / position_temperature).exp())
        .collect();
    if weights.contains(&0.) {
        return Err(invalid(
            "position temperature loses representable reverse support",
        ));
    }
    let total = weights.iter().sum::<f64>();
    for w in &mut weights {
        *w /= total;
    }
    Ok(weights)
}
/// Operator insertion proposal distribution:
/// $p_\mu \propto \exp\!\big((|g_\mu| / \max_\nu |g_\nu| - 1) / \tau\big)$ (uniform when every
/// pool gradient is zero).
pub fn softmax(gradients: &[f64], temperature: f64) -> Result<Vec<f64>> {
    if !temperature.is_finite() || temperature <= 0. || gradients.iter().any(|g| !g.is_finite()) {
        return Err(invalid(
            "gradient softmax needs finite gradients and positive temperature",
        ));
    }
    if gradients.is_empty() {
        return Ok(vec![]);
    }
    let scale = gradients.iter().map(|g| g.abs()).fold(0., f64::max);
    if scale == 0. {
        return Ok(vec![1. / gradients.len() as f64; gradients.len()]);
    }
    let mut weights: Vec<_> = gradients
        .iter()
        .map(|g| ((g.abs() / scale - 1.) / temperature).exp())
        .collect();
    if weights.contains(&0.) {
        return Err(invalid(
            "proposal temperature loses representable reverse support",
        ));
    }
    let total = weights.iter().sum::<f64>();
    for w in &mut weights {
        *w /= total;
    }
    Ok(weights)
}
/// Log Metropolis–Hastings acceptance ratio:
/// $\ln \alpha(C \to C') = -(F(C') - F(C)) / T + \ln q(C \mid C') - \ln q(C' \mid C)$.
/// Returns $-\infty$ when `proposed` is non-finite or `reverse` has zero support, and handles
/// the zero-temperature greedy limit ($T = 0$).
pub fn log_acceptance(
    temperature: f64,
    current: f64,
    proposed: f64,
    forward: f64,
    reverse: f64,
) -> f64 {
    if !proposed.is_finite() || reverse == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if temperature == 0. {
        return if proposed < current {
            f64::INFINITY
        } else if proposed > current {
            f64::NEG_INFINITY
        } else {
            reverse - forward
        };
    }
    -(proposed - current) / temperature + reverse - forward
}
