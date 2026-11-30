use super::invalid;
use crate::{optimizer, search::kernel::Kernel};
use mandacaru_math::Result;

/// How the temperature of an annealed chain falls from its initial value $T_0$ to its final value
/// $T_1$ over the chain's $N$ steps ($k = 0, \dots, N-1$).
///
/// With $N \le 1$ or $T_0 = T_1$ both schedules are the constant $T_0$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    /// $T_k = T_0 (T_1 / T_0)^{k/(N-1)}$ (Kirkpatrick, Gelatt and Vecchi 1983).
    #[default]
    Geometric,
    /// $T_k = T_0 / (1 + a \ln(1 + k))$ with $a = (T_0/T_1 - 1)/\ln N$: it hits both endpoints and
    /// is the inverse-logarithmic form $c / \ln(k_0 (1 + k))$ of Geman and Geman 1984 and Hajek
    /// 1988, with $c = T_0 / a$ and $k_0 = e^{1/a}$.
    Logarithmic,
}
impl Schedule {
    pub const NAMES: [&'static str; 2] = ["geometric", "logarithmic"];
    /// The schedule named `name`; any other spelling is refused, with no alias.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "geometric" => Ok(Self::Geometric),
            "logarithmic" => Ok(Self::Logarithmic),
            _ => Err(invalid(&format!(
                "the temperature schedule is one of {:?}, not {name:?}",
                Self::NAMES
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Geometric => Self::NAMES[0],
            Self::Logarithmic => Self::NAMES[1],
        }
    }
}

/// One cooling curve: the temperatures $T_0$ and $T_1$ (Hartree) it runs between and the
/// [`Schedule`] that joins them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Annealing {
    pub temperatures: [f64; 2],
    pub schedule: Schedule,
}

/// Configuration for a VASQA [`crate::QuantumProblem::search`] run.
///
/// # Examples
///
/// ```
/// use mandacaru_algebra::{Encoding, Operator};
/// use mandacaru_math::{Context, C64};
/// use mandacaru_quantum::{search::vasqa::SearchOptions, QuantumProblem};
///
/// let ctx = Context::new(Some(1), 64 << 20).unwrap();
/// let h = Operator::new(
///     &ctx,
///     4,
///     &[
///         ("ZIII".into(), C64::new(0.3, 0.)),
///         ("XXII".into(), C64::new(0.2, 0.)),
///         ("YYII".into(), C64::new(0.2, 0.)),
///     ],
/// )
/// .unwrap();
/// let problem = QuantumProblem::new(
///     &ctx,
///     Encoding::new("jordan_wigner", 4, [1, 0]).unwrap(),
///     h,
///     true,
///     false,
///     true,
/// )
/// .unwrap();
/// let options = SearchOptions {
///     max_steps: 20,
///     max_length: 3,
///     seed: 7,
///     ..Default::default()
/// };
/// let result = problem.search(&options, &[], &[]).unwrap();
/// assert!((result.solution.energy + 0.5).abs() < 1e-8);
/// ```
#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub max_steps: usize,
    /// The chain length of a kept transferred or seeded start (`None` runs `max_steps`). With
    /// zero the carried ansatz only re-relaxes its angles and no operator is proposed, the frozen
    /// architecture of a molecular dynamics run. A start that is refused, or not kept (strict
    /// improvement of the cost), runs the full `max_steps` chain from the empty sequence, so keep
    /// `max_steps` modest where a refusal can happen.
    pub transfer_steps: Option<usize>,
    pub max_length: usize,
    pub move_weights: [f64; 3],
    pub temperatures: [f64; 2],
    /// The curve that takes `temperatures` from their initial to their final value; replica `r`
    /// runs at `replica_spacing^r` times it.
    pub schedule: Schedule,
    pub length_penalty: f64,
    /// The softness of the operator softmax; it never touches a position.
    pub proposal_temperature: f64,
    /// $\tau_p$, the dimensionless temperature of the positional importance
    /// ([`crate::search::kernel::position_weights`]): the smaller it is, the more the edits
    /// concentrate on the end of the sequence. Positive and finite.
    pub position_temperature: f64,
    pub uniform: bool,
    pub warm_start: bool,
    pub replace_inherit: bool,
    pub screen_insertions: usize,
    pub record: bool,
    pub seed: u64,
    pub optimizer: optimizer::Options,
    /// Chains run side by side (parallel tempering, Hukushima and Nemoto 1996). Replica `r` runs at
    /// `replica_spacing^r` times the schedule's temperature, so replica 0 is the chain of
    /// `replicas = 1` at the same seed; after every step one adjacent pair, drawn uniformly, swaps
    /// its states with probability `min(1, exp((1/T_r - 1/T_{r+1}) (F_r - F_{r+1})))`. The product
    /// of the replicas' targets is invariant under the swap, so with `warm_start = false` and a
    /// fixed temperature every replica keeps its own target; otherwise the exchange is a heuristic
    /// of the optimizer, like the annealed chain itself. The returned state is the lowest cost any
    /// replica evaluated; `final` is replica 0's.
    pub replicas: usize,
    /// The ratio of adjacent replica temperatures (at least 1).
    pub replica_spacing: f64,
    /// Carry the SLSQP Hessian or BFGS inverse-Hessian approximation across warm-started
    /// architecture proposals (`Insert` inserts a unit diagonal row/col, `Delete` drops or
    /// Schur-complements the removed coordinate, `Replace` resets the replaced coordinate unless
    /// `replace_inherit` is set). Default `false` preserves uncoupled identity starts.
    pub carry_hessian: bool,
    /// Memoize repeated `(sequence, initial_parameter_bits)` relaxations in warm-start chains
    /// (without curvature carry), skipping redundant optimizer invocations when a proposal
    /// revisits the exact same sequence and starting angles. Default `true`.
    pub memoize_warm: bool,
    /// Enable zero-`D`-allocation sparse energy evaluation and sparse tangent-vector adjoint
    /// gradients on large registers (`true`, new default). Set `false` for dense buffers.
    pub sparse_kernels: bool,
    /// Two-stage delayed-rejection screening using the exact upper bound `B = -dF/T - ln q_fwd`
    /// (`false`, default, so recorded steps always include exact `log_q_reverse`). Set `true` to
    /// skip reverse `weigh`/`screen` computation on proposals already rejected against `B`,
    /// preserving exact detailed balance while cutting proposal overhead on high-rejection chains.
    pub early_reject: bool,
    /// Drop near-zero operators (`|theta| <= 1e-14`) from the returned best/final circuits after
    /// search completes (`false`, default). Preserves state and energy up to roundoff while
    /// removing redundant zero-angle identity gates from stochastic search sequences.
    pub strip_zero_operators: bool,
    /// Optional colder cooling curve (temperatures in Hartree and its own schedule) used when a
    /// transferred or seeded starting ansatz is kept (default `None` runs the curve of
    /// [`Self::temperatures`] and [`Self::schedule`]). Prevents reheating an already relaxed seed
    /// while exploring local edits; it has no effect when the seed is refused or not kept, or when
    /// `transfer_steps` is zero (the chain then runs no step).
    pub seeded: Option<Annealing>,
    /// Optional cap on the number of largest-magnitude Hamiltonian Pauli terms used to screen
    /// candidate pool gradients for operator proposals (`None`, default, uses the exact
    /// Hamiltonian). Exact energies are always used during relaxation and Metropolis acceptance.
    pub screen_hamiltonian_terms: Option<usize>,
    /// Record exact diagonal pool curvatures $\langle\psi|[[H,G_\mu],G_\mu]|\psi\rangle$ as
    /// `"source_curvatures"` on each recorded edit step for `BG4` training (`false`, default).
    pub record_curvatures: bool,
}
impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            max_steps: 200,
            transfer_steps: None,
            max_length: 20,
            move_weights: [1.; 3],
            temperatures: [0.1 / 27.211386245988, 0.001 / 27.211386245988],
            schedule: Schedule::Geometric,
            length_penalty: 0.,
            proposal_temperature: 0.1,
            position_temperature: 0.5,
            uniform: false,
            warm_start: true,
            replace_inherit: false,
            screen_insertions: 0,
            record: false,
            seed: 0,
            optimizer: optimizer::Options::default(),
            replicas: 1,
            replica_spacing: 2.,
            carry_hessian: false,
            memoize_warm: true,
            sparse_kernels: true,
            early_reject: false,
            strip_zero_operators: false,
            seeded: None,
            screen_hamiltonian_terms: None,
            record_curvatures: false,
        }
    }
}
impl SearchOptions {
    fn validate_endpoints(&self, temperatures: [f64; 2]) -> Result<()> {
        if temperatures.iter().any(|v| !v.is_finite() || *v < 0.)
            || (temperatures[0] != temperatures[1] && temperatures.contains(&0.))
        {
            return Err(invalid("search needs finite nonnegative temperatures and length penalty, positive proposal temperature, and recording for screened insertions"));
        }
        if self.replicas > 1
            && (temperatures.contains(&0.)
                || temperatures.iter().any(|t| {
                    !(t * self.replica_spacing.powi(self.replicas as i32 - 1)).is_finite()
                }))
        {
            return Err(invalid("replica exchange needs at least one replica, a finite temperature spacing of at least 1, positive temperatures and no screened insertions"));
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        self.optimizer.validate()?;
        Kernel::new(2, self.max_length, self.move_weights)?;
        if !self.position_temperature.is_finite() || self.position_temperature <= 0. {
            return Err(invalid(&format!(
                "position_temperature must be a positive finite number, not {}",
                self.position_temperature
            )));
        }
        // The weight of the first position of the longest sequence, relative to the last, is
        // exp(-(1 - 1/L) / tau_p): below the smallest normal number the reverse move of an edit
        // would lose its support (or its precision), so such a temperature is refused here.
        let longest = self.max_length as f64;
        if (-(1. - 1. / longest) / self.position_temperature).exp() < f64::MIN_POSITIVE {
            return Err(invalid(&format!(
                "position_temperature {} is too small for max_length {}: the weights of the first positions underflow",
                self.position_temperature, self.max_length
            )));
        }
        if !self.length_penalty.is_finite()
            || self.length_penalty < 0.
            || !self.proposal_temperature.is_finite()
            || self.proposal_temperature <= 0.
            || (self.screen_insertions > 0 && !self.record)
        {
            return Err(invalid("search needs finite nonnegative temperatures and length penalty, positive proposal temperature, and recording for screened insertions"));
        }
        if self.replicas == 0
            || !self.replica_spacing.is_finite()
            || self.replica_spacing < 1.
            || (self.replicas > 1 && self.screen_insertions > 0)
        {
            return Err(invalid("replica exchange needs at least one replica, a finite temperature spacing of at least 1, positive temperatures and no screened insertions"));
        }
        self.validate_endpoints(self.temperatures)?;
        if let Some(seeded) = self.seeded {
            self.validate_endpoints(seeded.temperatures)?;
        }
        if self.screen_hamiltonian_terms == Some(0) {
            return Err(invalid(
                "screen_hamiltonian_terms must be positive when set",
            ));
        }
        Ok(())
    }
    /// The curve a chain runs on: the seeded one when the seed was kept and one is set, the main
    /// one otherwise.
    pub(super) fn active(&self, seeded_kept: bool) -> Annealing {
        self.seeded.filter(|_| seeded_kept).unwrap_or(Annealing {
            temperatures: self.temperatures,
            schedule: self.schedule,
        })
    }
    /// The temperature of `replica` at `step` of a chain of `steps`, along `curve`: the one place
    /// a schedule is evaluated.
    pub(super) fn replica_temperature_on(
        &self,
        curve: Annealing,
        step: usize,
        steps: usize,
        replica: usize,
    ) -> f64 {
        let [hot, cold] = curve.temperatures;
        let base = if steps <= 1 || hot == cold {
            hot
        } else {
            match curve.schedule {
                Schedule::Geometric => hot * (cold / hot).powf(step as f64 / (steps - 1) as f64),
                Schedule::Logarithmic => {
                    let rate = (hot / cold - 1.) / (steps as f64).ln();
                    hot / (1. + rate * ((step + 1) as f64).ln())
                }
            }
        };
        if replica == 0 {
            base
        } else {
            base * self.replica_spacing.powi(replica as i32)
        }
    }
}
