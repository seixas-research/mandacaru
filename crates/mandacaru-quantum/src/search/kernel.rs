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
use mandacaru_math::{
    product, random::Rng, running_sum, Context, Error, Real, Reservation, Result,
};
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
    pub fn transfer<T: Real>(self, parameters: &[T], inherit: bool) -> Vec<T> {
        let mut result = parameters.to_vec();
        match self.kind {
            Move::Insert => result.insert(self.position, T::ZERO),
            Move::Delete => {
                result.remove(self.position);
            }
            Move::Replace => {
                if !inherit {
                    result[self.position] = T::ZERO;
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
pub struct Actions<T: Real = f64> {
    pub items: Vec<(Action, T)>,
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
pub struct Kernel<T: Real = f64> {
    pub pool: usize,
    pub max_length: usize,
    pub weights: [T; 3],
}
impl<T: Real> Kernel<T> {
    pub fn new(pool: usize, max_length: usize, weights: [T; 3]) -> Result<Self> {
        if pool == 0
            || max_length == 0
            || weights.iter().any(|w| !w.is_finite_value() || *w < T::ZERO)
            || !running_sum(weights.iter().copied()).is_finite_value()
            || weights[0] <= T::ZERO
            || weights[1] <= T::ZERO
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
    pub fn masses_with(&self, length: usize, weights: [T; 3]) -> [T; 3] {
        let valid = [
            length < self.max_length,
            length > 0,
            length > 0 && self.pool > 1,
        ];
        let normalization = running_sum(
            weights
                .iter()
                .zip(valid)
                .filter(|(_, v)| *v)
                .map(|(w, _)| *w),
        );
        let mass = |kind: Move| {
            if valid[kind.index()] {
                weights[kind.index()] / normalization
            } else {
                T::ZERO
            }
        };
        [mass(Move::Insert), mass(Move::Delete), mass(Move::Replace)]
    }
    fn check_move_weights(&self, weights: [T; 3]) -> Result<()> {
        if weights.iter().any(|w| !w.is_finite_value() || *w < T::ZERO)
            || !running_sum(weights.iter().copied()).is_finite_value()
            || weights[0] <= T::ZERO
            || weights[1] <= T::ZERO
        {
            return Err(invalid(
                "state move weights must be finite with positive insertion and deletion weights",
            ));
        }
        Ok(())
    }
    fn check_removal(&self, length: usize, removal: &[T]) -> Result<()> {
        if removal.len() != length
            || removal
                .iter()
                .any(|p| !p.is_finite_value() || *p <= T::ZERO)
            || (length > 0
                && (running_sum(removal.iter().copied()) - T::ONE).mag()
                    > T::NORMALIZATION_TOLERANCE)
        {
            return Err(invalid(
                "removal weights must be positive, normalized and one per operator",
            ));
        }
        Ok(())
    }
    fn check_insertion(&self, length: usize, insertion: &[T]) -> Result<()> {
        if insertion.len() != length + 1
            || insertion
                .iter()
                .any(|p| !p.is_finite_value() || *p <= T::ZERO)
            || (running_sum(insertion.iter().copied()) - T::ONE).mag() > T::NORMALIZATION_TOLERANCE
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
    fn check_probabilities(&self, probabilities: &[T]) -> Result<()> {
        if probabilities.len() != self.pool
            || probabilities
                .iter()
                .any(|p| !p.is_finite_value() || *p <= T::ZERO)
            || (running_sum(probabilities.iter().copied()) - T::ONE).mag()
                > T::NORMALIZATION_TOLERANCE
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
        probabilities: &[T],
        insertion: &[T],
        removal: &[T],
    ) -> Result<Actions<T>> {
        self.actions_with(
            context,
            source,
            probabilities,
            insertion,
            removal,
            self.weights,
        )
    }
    pub fn actions_with(
        &self,
        context: &Context,
        source: &[usize],
        probabilities: &[T],
        insertion: &[T],
        removal: &[T],
        move_weights: [T; 3],
    ) -> Result<Actions<T>> {
        let length = source.len();
        self.check_insertion(length, insertion)?;
        self.check_removal(length, removal)?;
        self.check_sequence(source)?;
        self.check_probabilities(probabilities)?;
        self.check_move_weights(move_weights)?;
        let masses = self.masses_with(length, move_weights);
        let mass = |kind: Move| masses[kind.index()];
        let capacity = product(&[length.checked_add(1).ok_or(Error::Overflow)?, self.pool, 2])?
            .checked_add(length)
            .ok_or(Error::Overflow)?;
        let memory = context.reserve(product(&[capacity, 64])?)?;
        let mut items = Vec::with_capacity(capacity);
        if mass(Move::Insert) > T::ZERO {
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
        if mass(Move::Delete) > T::ZERO {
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
        if mass(Move::Replace) > T::ZERO {
            for (position, &current) in source.iter().enumerate() {
                let remaining = running_sum(
                    probabilities
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != current)
                        .map(|(_, p)| *p),
                );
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
        probabilities: &[T],
        insertion: &[T],
        removal: &[T],
        random: &mut Rng,
    ) -> Result<Action> {
        self.draw_with(
            context,
            source,
            probabilities,
            insertion,
            removal,
            self.weights,
            random,
        )
    }
    pub fn draw_with(
        &self,
        context: &Context,
        source: &[usize],
        probabilities: &[T],
        insertion: &[T],
        removal: &[T],
        move_weights: [T; 3],
        random: &mut Rng,
    ) -> Result<Action> {
        let actions = self.actions_with(
            context,
            source,
            probabilities,
            insertion,
            removal,
            move_weights,
        )?;
        let mut draw = T::constant(random.uniform());
        for (action, p) in &actions.items {
            draw -= *p;
            if draw < T::ZERO {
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
        probabilities: &[T],
        insertion: &[T],
        removal: &[T],
    ) -> Result<T> {
        self.log_q_with(
            context,
            target,
            source,
            probabilities,
            insertion,
            removal,
            self.weights,
        )
    }
    pub fn log_q_with(
        &self,
        context: &Context,
        target: &[usize],
        source: &[usize],
        probabilities: &[T],
        insertion: &[T],
        removal: &[T],
        move_weights: [T; 3],
    ) -> Result<T> {
        Ok(running_sum(
            self.actions_with(
                context,
                source,
                probabilities,
                insertion,
                removal,
                move_weights,
            )?
            .items
            .iter()
            .filter(|(a, _)| a.matches(source, target))
            .map(|(_, p)| *p),
        )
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
        probabilities: Option<&[T]>,
        insertion: Option<&[T]>,
        removal: Option<&[T]>,
    ) -> Result<T> {
        self.log_q_matched_with(
            target,
            source,
            probabilities,
            insertion,
            removal,
            self.weights,
        )
    }
    pub fn log_q_matched_with(
        &self,
        target: &[usize],
        source: &[usize],
        probabilities: Option<&[T]>,
        insertion: Option<&[T]>,
        removal: Option<&[T]>,
        move_weights: [T; 3],
    ) -> Result<T> {
        let length = source.len();
        self.check_sequence(source)?;
        self.check_move_weights(move_weights)?;
        let missing = |what: &str| {
            invalid(&format!(
                "the {what} weights of the source state were not computed"
            ))
        };
        let masses = self.masses_with(length, move_weights);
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
                    if masses[0] > T::ZERO && operator < self.pool && action.matches(source, target)
                    {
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
                if masses[1] > T::ZERO && action.matches(source, target) {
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
                if masses[2] > T::ZERO
                    && operator != current
                    && operator < self.pool
                    && action.matches(source, target)
                {
                    let remaining = running_sum(
                        probabilities
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != current)
                            .map(|(_, p)| *p),
                    );
                    terms.push(masses[2] * removal[position] * probabilities[operator] / remaining);
                }
            }
        }
        Ok(running_sum(terms.iter().copied()).ln())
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
pub fn position_weights<T: Real>(length: usize, position_temperature: T) -> Result<Vec<T>> {
    if !position_temperature.is_finite_value() || position_temperature <= T::ZERO {
        return Err(invalid(
            "position weights need a positive finite position temperature",
        ));
    }
    let length_f = T::constant(length as f64);
    let mut weights: Vec<T> = (1..=length)
        .map(|i| (-(T::constant((length - i) as f64) / length_f) / position_temperature).exp())
        .collect();
    if weights.contains(&T::ZERO) {
        return Err(invalid(
            "position temperature loses representable reverse support",
        ));
    }
    let total = running_sum(weights.iter().copied());
    for w in &mut weights {
        *w /= total;
    }
    Ok(weights)
}
/// Operator insertion proposal distribution:
/// $p_\mu \propto \exp\!\big((|g_\mu| / \max_\nu |g_\nu| - 1) / \tau\big)$ (uniform when every
/// pool gradient is zero).
pub fn softmax<T: Real>(gradients: &[T], temperature: T) -> Result<Vec<T>> {
    if !temperature.is_finite_value()
        || temperature <= T::ZERO
        || gradients.iter().any(|g| !g.is_finite_value())
    {
        return Err(invalid(
            "gradient softmax needs finite gradients and positive temperature",
        ));
    }
    if gradients.is_empty() {
        return Ok(vec![]);
    }
    let scale = gradients
        .iter()
        .map(|g| g.mag())
        .fold(T::ZERO, |most, g| if g > most { g } else { most });
    if scale == T::ZERO {
        return Ok(vec![
            T::ONE / T::constant(gradients.len() as f64);
            gradients.len()
        ]);
    }
    let mut weights: Vec<_> = gradients
        .iter()
        .map(|g| ((g.mag() / scale - T::ONE) / temperature).exp())
        .collect();
    if weights.contains(&T::ZERO) {
        return Err(invalid(
            "proposal temperature loses representable reverse support",
        ));
    }
    let total = running_sum(weights.iter().copied());
    for w in &mut weights {
        *w /= total;
    }
    Ok(weights)
}
/// Log Metropolis–Hastings acceptance ratio:
/// $\ln \alpha(C \to C') = -(F(C') - F(C)) / T + \ln q(C \mid C') - \ln q(C' \mid C)$.
/// Returns $-\infty$ when `proposed` is non-finite or `reverse` has zero support, and handles
/// the zero-temperature greedy limit ($T = 0$).
pub fn log_acceptance<T: Real>(
    temperature: T,
    current: T,
    proposed: T,
    forward: T,
    reverse: T,
) -> T {
    let infinity = T::constant(f64::INFINITY);
    if !proposed.is_finite_value() || reverse == -infinity {
        return -infinity;
    }
    if temperature == T::ZERO {
        return if proposed < current {
            infinity
        } else if proposed > current {
            -infinity
        } else {
            reverse - forward
        };
    }
    -(proposed - current) / temperature + reverse - forward
}
