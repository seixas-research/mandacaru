//! Circuit execution with native Pauli algebra and exact parameter-shift derivatives.
use super::{
    algebra::Term,
    evolution,
    pool_measurement::{self, PauliSet},
    solver::{register_free_refusal, Execution},
    verification::Verifier,
    Basis, Operator, QuantumProblem, Scalar, C64,
};
use mandacaru_math::{Buffer, Error, Result};
use num_complex::Complex;
use std::any::Any;

// The circuit device is an outside interface of 64 bits: the angles, the Pauli strings and the
// values it reads are `f64`, as is the plan of a factorized measurement. A problem of any other
// precision `T` meets it at this module only: the angles are widened exactly on the way out, each
// value the device answers is rounded once into `T` on the way in, and everything formed from
// those values is `T`: the energies, their parameter and pool gradients, the sampled error plan
// and the device Hessian behind the forces (`DeviceHessian`).

/// One circuit of a batch: the Pauli rotations that prepare the state to measure, and the Pauli
/// strings the executor reads off it.
pub struct Request {
    pub labels: Vec<String>,
    pub angles: Vec<f64>,
    pub observables: Vec<String>,
    /// How many leading `observables` a measurement budget counts: the rest are covariance
    /// product strings, read on the same shots of the same basis at no cost.
    pub priced: usize,
}
/// The executor's answer to a batch of [`Request`]s, one entry per request in the batch's order.
pub enum Response {
    /// The state vector each circuit prepares (an exact simulator).
    States(Vec<Buffer<C64>>),
    /// The same states as float32, from an executor serving a float32 problem.
    States32(Vec<Buffer<Complex<f32>>>),
    /// The expectation of each request's `observables`, in their order (a device).
    Expectations(Vec<Vec<f64>>),
    /// The executor refuses further circuits (its run budget is exhausted).
    Stop(String),
}
/// The executor: one call per measurement, however many circuits the measurement needs, so the
/// energy of a factorized Hamiltonian (one circuit per basis) is one submission.
pub type CircuitCall<'a> = dyn FnMut(&[Request]) -> Result<Response> + 'a;
pub struct CircuitExecution<'a> {
    call: &'a mut CircuitCall<'a>,
    stopped: Option<String>,
    batch_bytes: Option<usize>,
    /// Shots per basis of a sampled device: a register-free energy is then measured basis by
    /// basis with its standard error ([`super::energy_error`]).
    shots: Option<u64>,
    error_plan: Option<ErrorPlan>,
    /// The standard error of every energy measured, keyed by the energy's bits.
    errors: std::collections::HashMap<u64, f64>,
    /// The verifier the device reads its bit strings through, when the run post-selects on the
    /// symmetries: it knows how many shots each basis kept ([`Verifier::settle`]).
    verifier: Option<std::sync::Arc<Verifier>>,
    /// Measure the pool gradients by the shift rule of the energy (two energies per Pauli
    /// rotation of each generator) instead of the commutators `[H, A_k]`: the energy is measured
    /// by the problem's own plan, so a fit-leaf Hamiltonian never forms its Pauli expansion.
    shifted_pool: bool,
}
/// The sampled energy's measurement plan in the scalar of the problem it was built for, with the
/// position of each basis's strings and products among its observables.
struct ErrorPlan {
    plan: Box<dyn Any + Send + Sync>,
    positions: Vec<(Vec<String>, Vec<usize>, Vec<usize>)>,
    unavailable: Option<String>,
}
impl ErrorPlan {
    fn of<T: Scalar>(&self) -> Result<&super::energy_error::Plan<T>> {
        self.plan
            .downcast_ref()
            .ok_or_else(|| invalid("the sampled energy plan was built at another precision"))
    }
}
/// The answers to a batch, with the register they live on when they are state vectors.
struct Readings {
    readings: Vec<Reading>,
    basis: Option<Basis>,
    /// With a verifier, the shots it counted for each request (`None` for a request it has no
    /// count of: fewer than the device took when it discarded some); without one, `None`.
    shots: Option<Vec<Option<f64>>>,
}
enum Reading {
    State(Buffer<C64>),
    State32(Buffer<Complex<f32>>),
    /// Expectations, in the order of the request's observables.
    Values(Vec<f64>),
}
struct Circuit {
    labels: Vec<String>,
    angles: Vec<f64>,
    links: Vec<(usize, f64)>,
}
fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
/// What an energy is measured of: the Hamiltonian of the problem (its precision), or an
/// observable of the factorized plan (the problem's precision).
enum Observed<'a, T: Scalar> {
    Hamiltonian(&'a Operator<T>),
    Factorized(&'a Operator<T>),
}
impl<T: Scalar> Observed<'_, T> {
    fn width(&self) -> usize {
        match self {
            Self::Hamiltonian(o) => o.n,
            Self::Factorized(o) => o.n,
        }
    }
    fn insert_into(&self, ctx: &mandacaru_math::Context, set: &mut PauliSet) -> Result<()> {
        match self {
            Self::Hamiltonian(o) => set.insert(ctx, [*o]),
            Self::Factorized(o) => set.insert(ctx, [*o]),
        }
    }
    fn read(
        &self,
        readings: &Readings,
        problem: &QuantumProblem<T>,
        request: usize,
        set: &PauliSet,
    ) -> Result<T> {
        match self {
            Self::Hamiltonian(o) => readings.read(problem, request, o, &|t| set.position(t)),
            Self::Factorized(o) => readings.read(problem, request, o, &|t| set.position(t)),
        }
    }
}
/// The state a device read back, as a state over `U`: the very buffer when `U` is `f64`, the
/// state rounded once into `U` otherwise.
enum Narrowed<'a, U: Scalar> {
    Same(&'a [Complex<U>]),
    Rounded(Buffer<Complex<U>>),
}
impl<U: Scalar> Narrowed<'_, U> {
    fn as_slice(&self) -> &[Complex<U>] {
        match self {
            Self::Same(s) => s,
            Self::Rounded(b) => b.as_slice(),
        }
    }
}
fn narrowed_state<'a, S: Scalar, U: Scalar>(
    ctx: &mandacaru_math::Context,
    state: &'a Buffer<Complex<S>>,
) -> Result<Narrowed<'a, U>> {
    let any: &dyn Any = state;
    if let Some(same) = any.downcast_ref::<Buffer<Complex<U>>>() {
        return Ok(Narrowed::Same(same.as_slice()));
    }
    let mut out = ctx.allocate::<Complex<U>>(state.as_slice().len())?;
    for (o, v) in out.as_mut_slice().iter_mut().zip(state.as_slice()) {
        *o = Complex::new(U::constant(v.re.report()), U::constant(v.im.report()));
    }
    Ok(Narrowed::Rounded(out))
}
/// Whether each of `states` has `len` finite amplitudes and unit norm to `tolerance`.
fn valid_states<S: Scalar>(states: &[Buffer<Complex<S>>], len: usize, tolerance: f64) -> bool {
    states.iter().all(|state| {
        let state = state.as_slice();
        state.len() == len
            && state.iter().all(|c| c.re.is_finite() && c.im.is_finite())
            && (evolution::inner(state, state).re.report() - 1.).abs() <= tolerance
    })
}
/// `<state|operator|state>`, the state rounded into the operator's precision.
fn state_expectation<S: Scalar, U: Scalar>(
    ctx: &mandacaru_math::Context,
    basis: &Basis,
    state: &Buffer<Complex<S>>,
    operator: &Operator<U>,
) -> Result<U> {
    let narrowed = narrowed_state::<S, U>(ctx, state)?;
    let state = narrowed.as_slice();
    let action = operator.apply(ctx, basis, state)?;
    Ok(evolution::inner(state, action.as_slice()).re)
}
impl Circuit {
    /// The request that measures `observables` after this circuit and then `tail`, a basis
    /// rotation.
    fn request(&self, tail: &[(String, f64)], observables: Vec<String>) -> Request {
        let mut labels = self.labels.clone();
        let mut angles = self.angles.clone();
        for (label, angle) in tail {
            labels.push(label.clone());
            angles.push(*angle);
        }
        let priced = observables.len();
        Request {
            labels,
            angles,
            observables,
            priced,
        }
    }
}
impl<'a> CircuitExecution<'a> {
    pub fn new(call: &'a mut CircuitCall<'a>) -> Self {
        Self {
            call,
            stopped: None,
            batch_bytes: None,
            shots: None,
            error_plan: None,
            errors: std::collections::HashMap::new(),
            verifier: None,
            shifted_pool: false,
        }
    }
    /// Measure the pool gradients by the parameter-shift rule of the energy: `<[H, A_k]>` is the
    /// derivative of the energy at the end of the circuit with respect to the angle of `A_k`, the
    /// sum over its commuting Pauli rotations of `s_a (E(+pi/4) - E(-pi/4))`. Memory stays that of
    /// the energy plan, whatever the register; the price is `2 R_k` energies for a generator of
    /// `R_k` rotations, on the run budget of the device.
    pub fn with_shifted_pool_gradients(mut self, shifted: bool) -> Self {
        self.shifted_pool = shifted;
        self
    }
    /// A sampled device taking `shots` per basis: register-free energies report their error.
    pub fn with_shots(mut self, shots: u64) -> Self {
        self.shots = (shots > 0).then_some(shots);
        self
    }
    /// A sampled device that reads its bit strings through `verifier` (the same object the
    /// device's reader holds): each basis's energy variance is divided by the shots that basis
    /// kept, not by the shots the device took.
    pub fn with_verifier(mut self, verifier: std::sync::Arc<Verifier>) -> Self {
        self.verifier = Some(verifier);
        self
    }
    /// The standard error of the measured energy `energy` (Hartree), when this execution
    /// measured it on a sampled device.
    pub fn energy_error<T: Scalar>(&self, energy: T) -> Option<f64> {
        self.errors.get(&energy.report().to_bits()).copied()
    }
    /// Why the sampled energies carry no standard error, when they do not.
    pub fn energy_error_reason(&self) -> Option<&str> {
        self.error_plan
            .as_ref()
            .and_then(|plan| plan.unavailable.as_deref())
    }
    /// Form the pool commutators of a gradient measurement in batches of about `bytes` accounted
    /// bytes, instead of the context's default ([`pool_measurement::batch_bytes`]).
    pub fn with_batch_bytes(mut self, bytes: usize) -> Self {
        self.batch_bytes = Some(bytes);
        self
    }
}
/// The Pauli rotations (labels, angles) of the circuit that prepares the ansatz state of
/// `problem` at `indices` and `parameters`, in circuit order, as the executor receives them.
pub fn circuit_rotations<T: Scalar>(
    problem: &QuantumProblem<T>,
    indices: &[usize],
    parameters: &[T],
) -> Result<(Vec<String>, Vec<f64>)> {
    let circuit = CircuitExecution::circuit(problem, indices, parameters)?;
    Ok((circuit.labels, circuit.angles))
}
impl CircuitExecution<'_> {
    fn circuit<T: Scalar>(
        problem: &QuantumProblem<T>,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<Circuit> {
        if problem.hva.as_ref().is_some_and(|h| !h.trotter) {
            return Err(invalid(
                "exact Hamiltonian-group evolution cannot be serialized as Pauli rotations",
            ));
        }
        let expanded = problem.sequence(indices, parameters)?;
        let mut circuit = Circuit {
            labels: vec![],
            angles: vec![],
            links: vec![],
        };
        for ((operator, theta), (index, scale)) in expanded
            .operators
            .iter()
            .zip(expanded.parameters)
            .zip(expanded.links)
        {
            if !operator.is_antihermitian() {
                return Err(invalid("circuit generators must be anti-Hermitian"));
            }
            for first in &operator.terms {
                for second in &operator.terms {
                    if ((first.x & second.z).count_ones() + (first.z & second.x).count_ones()) % 2
                        != 0
                    {
                        return Err(invalid("a circuit generator has noncommuting terms; supply an explicit product formula"));
                    }
                }
            }
            for (label, coefficient) in operator.labels() {
                if label.chars().all(|c| c == 'I') {
                    continue;
                }
                circuit.labels.push(label);
                let sine = coefficient.im.report();
                circuit.angles.push(theta.report() * sine);
                circuit.links.push((index, scale.report() * sine));
            }
        }
        Ok(circuit)
    }
    fn circuit_from_row<T: Scalar>(
        problem: &QuantumProblem<T>,
        ref_row: usize,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<Circuit> {
        let n = problem.n_qubits();
        let basis = problem.register("a subspace circuit calculation")?;
        let reference = problem.register_reference();
        let diff = basis.indices.as_slice()[ref_row] ^ reference;
        let mut circuit = Circuit {
            labels: vec![],
            angles: vec![],
            links: vec![],
        };
        for q in 0..n {
            if diff & (1u64 << (n - 1 - q)) != 0 {
                let mut label = vec![b'I'; n];
                label[q] = b'X';
                circuit
                    .labels
                    .push(String::from_utf8(label).expect("ASCII Pauli label"));
                circuit.angles.push(std::f64::consts::FRAC_PI_2);
                circuit.links.push((0, 0.0));
            }
        }
        let ansatz = Self::circuit(problem, indices, parameters)?;
        circuit.labels.extend(ansatz.labels);
        circuit.angles.extend(ansatz.angles);
        circuit.links.extend(ansatz.links);
        Ok(circuit)
    }
    /// Send `requests` to the executor in one call and check its answer. After a stop the
    /// executor is never called again.
    fn call<T: Scalar>(
        &mut self,
        problem: &QuantumProblem<T>,
        requests: Vec<Request>,
    ) -> Result<Readings> {
        if let Some(message) = &self.stopped {
            return Err(Error::Interrupted(message.clone()));
        }
        if let Some(verifier) = &self.verifier {
            verifier.begin_batch()?;
        }
        match (self.call)(&requests)? {
            Response::Stop(message) => {
                self.stopped = Some(message.clone());
                Err(Error::Interrupted(message))
            }
            Response::States(states) => {
                if problem.is_register_free() {
                    return Err(register_free_refusal("a state-vector response"));
                }
                let basis = Basis::register(&problem.context, problem.hamiltonian.n)?;
                if states.len() != requests.len() || !valid_states(&states, basis.len(), 1e-7) {
                    return Err(invalid("circuit executor returned an invalid state vector"));
                }
                Ok(Readings {
                    readings: states.into_iter().map(Reading::State).collect(),
                    basis: Some(basis),
                    shots: None,
                })
            }
            Response::States32(states) => {
                if problem.is_register_free() {
                    return Err(register_free_refusal("a state-vector response"));
                }
                let basis = Basis::register(&problem.context, problem.hamiltonian.n)?;
                // A float32 norm resolves a few 1e-4 at the largest registers simulated.
                if states.len() != requests.len() || !valid_states(&states, basis.len(), 1e-3) {
                    return Err(invalid("circuit executor returned an invalid state vector"));
                }
                Ok(Readings {
                    readings: states.into_iter().map(Reading::State32).collect(),
                    basis: Some(basis),
                    shots: None,
                })
            }
            Response::Expectations(values) => {
                if values.len() != requests.len()
                    || values.iter().zip(&requests).any(|(values, request)| {
                        values.len() != request.observables.len()
                            || values.iter().any(|v| !v.is_finite())
                    })
                {
                    return Err(invalid(
                        "circuit executor returned invalid Pauli expectations",
                    ));
                }
                let shots = match &self.verifier {
                    Some(verifier) => {
                        let circuits: Vec<_> = requests
                            .iter()
                            .map(|r| (r.labels.as_slice(), r.angles.as_slice()))
                            .collect();
                        Some(verifier.settle(&circuits)?)
                    }
                    None => None,
                };
                Ok(Readings {
                    readings: values.into_iter().map(Reading::Values).collect(),
                    basis: None,
                    shots,
                })
            }
        }
    }
}
impl Readings {
    /// The shots each request's expectations come from. Without a verifier, the `nominal` shots
    /// the device took. With one, what it counted for the request; a request it has no count of
    /// is refused by name, never priced at the `nominal` shots (the device took more than it
    /// kept, so that would report a smaller error than the data supports).
    fn counted(&self, nominal: u64) -> Result<Vec<f64>> {
        match &self.shots {
            None => Ok(vec![nominal as f64; self.readings.len()]),
            Some(counted) => counted
                .iter()
                .enumerate()
                .map(|(request, shots)| {
                    shots.ok_or_else(|| {
                        invalid(&format!(
                            "symmetry verification has no count of the shots kept by request \
                             {request} of {} in this batch: its circuit was not read through the \
                             verifier in the rotated Z frame of an energy basis, or was answered \
                             from a measurement older than the previous call; its error is not \
                             priced at the {nominal} shots the device took",
                            counted.len()
                        ))
                    })
                })
                .collect(),
        }
    }
    /// `<operator>` in the state the `request`-th circuit prepared. A state is applied; Pauli
    /// expectations are summed with the operator's coefficients, `position` finding a term's
    /// string among the request's observables.
    fn read<T: Scalar, U: Scalar>(
        &self,
        problem: &QuantumProblem<T>,
        request: usize,
        operator: &Operator<U>,
        position: &dyn Fn(&Term<U>) -> Option<usize>,
    ) -> Result<U> {
        match (&self.readings[request], &self.basis) {
            (Reading::State(state), Some(basis)) => {
                state_expectation(&problem.context, basis, state, operator)
            }
            (Reading::State32(state), Some(basis)) => {
                state_expectation(&problem.context, basis, state, operator)
            }
            (Reading::Values(values), _) => {
                if !operator.is_hermitian() {
                    return Err(invalid("measured observables must be Hermitian"));
                }
                // From -0, as `Sum` of floats starts.
                operator.terms.iter().try_fold(-U::ZERO, |sum, t| {
                    if (t.x, t.z) == (0, 0) {
                        return Ok(sum + t.coefficient.re);
                    }
                    let k = position(t).ok_or_else(|| {
                        invalid("an observable was not among the requested strings")
                    })?;
                    Ok(sum + t.coefficient.re * U::constant(values[k]))
                })
            }
            (Reading::State(_) | Reading::State32(_), None) => {
                Err(invalid("a state reading has no register"))
            }
        }
    }
}
impl CircuitExecution<'_> {
    /// `<H>` of the state `circuit` prepares: the Hamiltonian's Pauli expectations, or, when the
    /// problem carries a factorized measurement plan, the sum of its constant and one diagonal
    /// observable per basis, each measured after that basis's Givens network. The objective and
    /// every parameter-shift evaluation go through here, so energy and gradient always use the
    /// same measurement.
    fn energy<T: Scalar>(&mut self, problem: &QuantumProblem<T>, circuit: &Circuit) -> Result<T> {
        if let (true, Some(shots)) = (problem.is_register_free(), self.shots) {
            return self.energy_with_error(problem, circuit, shots);
        }
        let no_rotation: Vec<(String, f64)> = Vec::new();
        let bases: Vec<(Vec<(String, f64)>, Observed<'_, T>)> = match &problem.factorized {
            None => vec![(no_rotation, Observed::Hamiltonian(&problem.hamiltonian))],
            Some(plan) => plan
                .bases
                .iter()
                .map(|basis| {
                    (
                        basis.reported_rotation(),
                        Observed::Factorized(&basis.observable),
                    )
                })
                .collect(),
        };
        let mut sets = Vec::with_capacity(bases.len());
        let mut requests = Vec::with_capacity(bases.len());
        for (rotation, observable) in &bases {
            let mut set = PauliSet::new(&problem.context, observable.width())?;
            observable.insert_into(&problem.context, &mut set)?;
            requests.push(circuit.request(rotation, set.labels()));
            sets.push(set);
        }
        let readings = self.call(problem, requests)?;
        let values = bases
            .iter()
            .zip(&sets)
            .enumerate()
            .map(|(k, ((_, observable), set))| observable.read(&readings, problem, k, set))
            .collect::<Result<Vec<_>>>()?;
        match &problem.factorized {
            None => Ok(values[0]),
            Some(plan) => plan.energy(&values),
        }
    }
}
impl CircuitExecution<'_> {
    /// `<H>` on a sampled device, one rotated basis per request with the product strings its
    /// covariance needs, and its standard error recorded (see [`super::energy_error`]).
    fn energy_with_error<T: Scalar>(
        &mut self,
        problem: &QuantumProblem<T>,
        circuit: &Circuit,
        shots: u64,
    ) -> Result<T> {
        self.prepare_error_plan(problem)?;
        let requests = {
            let sampled = self
                .error_plan
                .as_ref()
                .ok_or_else(|| invalid("missing sampled energy measurement plan"))?;
            sampled
                .of::<T>()?
                .bases
                .iter()
                .zip(&sampled.positions)
                .map(|(basis, (labels, strings, _))| {
                    let mut request = circuit.request(&basis.tail, labels.clone());
                    // The basis's strings come first; its products follow and are not priced.
                    request.priced = strings.len();
                    request
                })
                .collect()
        };
        let readings = self.call(problem, requests)?;
        let values = readings
            .readings
            .iter()
            .map(|r| match r {
                Reading::Values(v) => Ok(v.clone()),
                Reading::State(_) | Reading::State32(_) => {
                    Err(invalid("a sampled energy needs Pauli expectations"))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let sampled = self
            .error_plan
            .as_ref()
            .ok_or_else(|| invalid("missing sampled energy measurement plan"))?;
        let (energy, error) =
            sampled
                .of::<T>()?
                .energy(&sampled.positions, &values, &readings.counted(shots)?)?;
        if let Some(error) = error {
            // Keyed by the energy the caller reads.
            self.errors
                .insert(energy.report().to_bits(), error.report());
        }
        Ok(energy)
    }
}
impl CircuitExecution<'_> {
    /// Build the sampled energy's measurement plan once per execution.
    fn prepare_error_plan<T: Scalar>(&mut self, problem: &QuantumProblem<T>) -> Result<()> {
        if self
            .error_plan
            .as_ref()
            .is_none_or(|sampled| sampled.of::<T>().is_err())
        {
            let plan = error_plan(problem)?;
            self.error_plan = Some(ErrorPlan {
                positions: plan.observables(),
                unavailable: plan.unavailable.clone(),
                plan: Box::new(plan),
            });
        }
        Ok(())
    }
}
/// The measurement of a sampled energy with its error: the Hamiltonian's commuting bases, or the
/// factorized plan's.
fn error_plan<T: Scalar>(problem: &QuantumProblem<T>) -> Result<super::energy_error::Plan<T>> {
    match &problem.factorized {
        None => super::energy_error::Plan::commuting(&problem.context, &problem.hamiltonian),
        Some(plan) => super::energy_error::Plan::factorized(&problem.context, plan),
    }
}
impl<T: Scalar> Execution<T> for CircuitExecution<'_> {
    fn standard_error(&self, energy: T) -> Option<f64> {
        self.energy_error(energy)
    }
    fn evaluate(
        &mut self,
        problem: &QuantumProblem<T>,
        indices: &[usize],
        parameters: &[T],
        gradients: bool,
    ) -> Result<evolution::Evaluation<T>> {
        let circuit = Self::circuit(problem, indices, parameters)?;
        self.evaluate_circuit(problem, circuit, indices, parameters, gradients)
    }
    /// `<[H, A_k]>` for every pool generator, measured on the circuit in one call. The
    /// commutators are formed in bounded batches, twice: first for their distinct Pauli strings
    /// (what the device is asked), then again to sum each one's coefficients against the
    /// answers, so the pool's commutators are never all alive at once.
    fn pool_gradients(
        &mut self,
        problem: &QuantumProblem<T>,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<Vec<T>> {
        let circuit = Self::circuit(problem, indices, parameters)?;
        self.pool_gradients_circuit(problem, &circuit)
    }
    fn evaluate_row(
        &mut self,
        problem: &QuantumProblem<T>,
        ref_row: usize,
        indices: &[usize],
        parameters: &[T],
        gradients: bool,
    ) -> Result<evolution::Evaluation<T>> {
        let circuit = Self::circuit_from_row(problem, ref_row, indices, parameters)?;
        self.evaluate_circuit(problem, circuit, indices, parameters, gradients)
    }
    fn pool_gradients_row(
        &mut self,
        problem: &QuantumProblem<T>,
        ref_row: usize,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<Vec<T>> {
        let circuit = Self::circuit_from_row(problem, ref_row, indices, parameters)?;
        self.pool_gradients_circuit(problem, &circuit)
    }
}
impl CircuitExecution<'_> {
    fn evaluate_circuit<T: Scalar>(
        &mut self,
        problem: &QuantumProblem<T>,
        mut circuit: Circuit,
        indices: &[usize],
        parameters: &[T],
        gradients: bool,
    ) -> Result<evolution::Evaluation<T>> {
        let energy = self.energy(problem, &circuit)?;
        let mut gradient = vec![T::ZERO; parameters.len()];
        if gradients {
            for k in 0..circuit.angles.len() {
                let (index, scale) = circuit.links[k];
                if scale == 0.0 {
                    continue;
                }
                let original = circuit.angles[k];
                circuit.angles[k] = original + std::f64::consts::FRAC_PI_4;
                let plus = self.energy(problem, &circuit)?;
                circuit.angles[k] = original - std::f64::consts::FRAC_PI_4;
                let minus = self.energy(problem, &circuit)?;
                circuit.angles[k] = original;
                gradient[index] += T::constant(scale) * (plus - minus);
            }
        }
        Ok(evolution::Evaluation {
            energy,
            gradient,
            state: problem.result_state(indices, parameters, true)?,
        })
    }
    fn pool_gradients_circuit<T: Scalar>(
        &mut self,
        problem: &QuantumProblem<T>,
        circuit: &Circuit,
    ) -> Result<Vec<T>> {
        if self.shifted_pool {
            return self.pool_gradients_shifted(problem, circuit);
        }
        let bound = self
            .batch_bytes
            .unwrap_or_else(|| pool_measurement::batch_bytes(&problem.context));
        let paulis = problem.pool_paulis(bound)?;
        let readings = {
            let _request = problem.context.reserve(paulis.set.request_bytes())?;
            self.call(problem, vec![circuit.request(&[], paulis.set.labels())])?
        };
        let mut gradients = Vec::with_capacity(problem.pool.len());
        problem.for_each_pool_commutator_batch(bound, |batch| {
            for operator in batch {
                gradients.push(readings.read(problem, 0, operator, &|t| paulis.set.position(t))?);
            }
            Ok(())
        })?;
        Ok(gradients)
    }
}

impl CircuitExecution<'_> {
    /// `dE/d theta_k` of every pool generator appended to `circuit` at angle zero, by the shift
    /// rule of each Pauli rotation of the generator (the same rule, and the same energy
    /// measurement, as the parameter gradient of [`CircuitExecution::evaluate`]).
    fn pool_gradients_shifted<T: Scalar>(
        &mut self,
        problem: &QuantumProblem<T>,
        circuit: &Circuit,
    ) -> Result<Vec<T>> {
        let mut extended = Circuit {
            labels: circuit.labels.clone(),
            angles: circuit.angles.clone(),
            links: circuit.links.clone(),
        };
        let base = extended.labels.len();
        let mut gradients = Vec::with_capacity(problem.pool.len());
        for generator in &problem.pool {
            let operator = &generator.operator;
            if !operator.is_antihermitian() {
                return Err(invalid("circuit generators must be anti-Hermitian"));
            }
            for first in &operator.terms {
                for second in &operator.terms {
                    if ((first.x & second.z).count_ones() + (first.z & second.x).count_ones()) % 2
                        != 0
                    {
                        return Err(invalid(
                            "a pool generator has noncommuting terms: its gradient has no shift rule",
                        ));
                    }
                }
            }
            let mut gradient = T::ZERO;
            for (label, coefficient) in operator.labels() {
                if label.chars().all(|c| c == 'I') {
                    continue;
                }
                let sine = coefficient.im;
                extended.labels.truncate(base);
                extended.angles.truncate(base);
                extended.links.truncate(base);
                extended.labels.push(label);
                extended.angles.push(std::f64::consts::FRAC_PI_4);
                extended.links.push((0, 0.0));
                let plus = self.energy(problem, &extended)?;
                extended.angles[base] = -std::f64::consts::FRAC_PI_4;
                let minus = self.energy(problem, &extended)?;
                gradient += sine * (plus - minus);
            }
            gradients.push(gradient);
        }
        Ok(gradients)
    }
}

/// The parameter gradient and Hessian of an ansatz measured on the device by the shift rule of
/// its Pauli rotations (see [`CircuitExecution::gradient_and_hessian`]).
pub struct DeviceHessian<T = f64> {
    pub energy: T,
    pub gradient: Vec<T>,
    pub hessian: nalgebra::DMatrix<T>,
    /// The Pauli rotations of the circuit (`R`).
    pub rotations: usize,
    /// Energy evaluations spent: `1 + 2 R^2`.
    pub energy_evaluations: usize,
    /// Circuits submitted: the evaluations times the energy's measurement bases.
    pub circuits: usize,
    /// How each of the `1 + 2 R^2` energies enters `gradient` and `hessian`, with its standard
    /// error (zero on an exact device), for [`super::lagrangian::measured_z`].
    pub energies: Vec<super::lagrangian::MeasuredEnergy<T>>,
    /// On a sampled device whose energies carry no error (`energy_error::Plan::unavailable`), the
    /// reason; `energies` then hold zero errors, which `measured_z` takes as no error at all (no
    /// curvature check, no covariance), and the device force reports no error.
    pub error_unavailable: Option<String>,
}

/// The cost of [`CircuitExecution::gradient_and_hessian`] before any job: the rotations `R`, the
/// energy evaluations `1 + 2 R^2` and the circuits (evaluations times the energy's bases: on a
/// `sampled` device the bases of the energy measured with its error, [`super::energy_error`]).
pub fn device_hessian_plan<T: Scalar>(
    problem: &QuantumProblem<T>,
    indices: &[usize],
    parameters: &[T],
    sampled: bool,
) -> Result<(usize, usize, usize)> {
    let circuit = CircuitExecution::circuit(problem, indices, parameters)?;
    let r = circuit.angles.len();
    let evaluations = r
        .checked_mul(r)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_add(1))
        .ok_or(Error::Overflow)?;
    let bases = if sampled {
        error_plan(problem)?.bases.len()
    } else {
        problem
            .factorized
            .as_ref()
            .map_or(1, |plan| plan.bases.len())
    };
    Ok((
        r,
        evaluations,
        evaluations.checked_mul(bases).ok_or(Error::Overflow)?,
    ))
}

/// The `2 R` shifted circuits whose energies give `z . g = sum_a z_k c_a E(a)` at any geometry,
/// rotation `a` of parameter `k` (angle `s_a theta_k`) shifted by `+-pi/4` with the coefficient
/// `c_a = +-s_a`: `(labels, angles, k, c_a)`. The shift rule is exact for every Hamiltonian, so
/// the RDMs of these circuits turn `z . g(R)` into a density; the weight of a circuit is
/// `z_k c_a`, and `k` lets the force carry the error of `z` (`response::device_gradient`).
pub fn shifted_circuits<T: Scalar>(
    problem: &QuantumProblem<T>,
    indices: &[usize],
    parameters: &[T],
    z: &[T],
) -> Result<Vec<(Vec<String>, Vec<f64>, usize, T)>> {
    if z.len() != parameters.len() || z.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the Z vector must be finite with one entry per parameter",
        ));
    }
    let circuit = CircuitExecution::circuit(problem, indices, parameters)?;
    let mut out = Vec::with_capacity(2 * circuit.angles.len());
    for (a, &(index, scale)) in circuit.links.iter().enumerate() {
        for (sign, shift) in [
            (1., std::f64::consts::FRAC_PI_4),
            (-1., -std::f64::consts::FRAC_PI_4),
        ] {
            let mut angles = circuit.angles.clone();
            angles[a] += shift;
            out.push((
                circuit.labels.clone(),
                angles,
                index,
                T::constant(sign * scale),
            ));
        }
    }
    Ok(out)
}

impl CircuitExecution<'_> {
    /// The energy, parameter gradient and Hessian of the ansatz at `parameters`, measured in one
    /// batch. Each Pauli rotation `exp(i phi_a P_a)` (angle `phi_a = s_a theta_k`) makes the
    /// energy `c0 + c1 cos 2 phi_a + c2 sin 2 phi_a` in `phi_a`, so with shifts of `pi/4`:
    /// `dE/dphi_a = E(+a) - E(-a)`, `d2E/dphi_a^2 = 2 [E(+a) + E(-a)] - 4 E`, and
    /// `d2E/dphi_a dphi_b = E(++) - E(+-) - E(-+) + E(--)` for `a != b`, all exact; the parameter
    /// Hessian is `sum_{a in k, b in l} s_a s_b d2E/dphi_a dphi_b`. `1 + 2 R^2` energies.
    pub fn gradient_and_hessian<T: Scalar>(
        &mut self,
        problem: &QuantumProblem<T>,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<DeviceHessian<T>> {
        use std::f64::consts::FRAC_PI_4;
        let circuit = Self::circuit(problem, indices, parameters)?;
        let r = circuit.angles.len();
        let sampled = self.shots.is_some();
        let (_, evaluations, circuits) =
            device_hessian_plan(problem, indices, parameters, sampled)?;
        // The shifted angle sets, in the order the energies are read back.
        let mut variants: Vec<Vec<f64>> = Vec::with_capacity(evaluations);
        variants.push(circuit.angles.clone());
        for a in 0..r {
            for shift in [FRAC_PI_4, -FRAC_PI_4] {
                let mut angles = circuit.angles.clone();
                angles[a] += shift;
                variants.push(angles);
            }
        }
        for a in 0..r {
            for b in a + 1..r {
                for (sa, sb) in [(1., 1.), (1., -1.), (-1., 1.), (-1., -1.)] {
                    let mut angles = circuit.angles.clone();
                    angles[a] += sa * FRAC_PI_4;
                    angles[b] += sb * FRAC_PI_4;
                    variants.push(angles);
                }
            }
        }
        debug_assert_eq!(variants.len(), evaluations);
        let shifted = |angles: &Vec<f64>| Circuit {
            labels: circuit.labels.clone(),
            angles: angles.clone(),
            links: vec![],
        };
        // `(E, sigma_E)` of every variant, all in one call.
        let mut error_unavailable = None;
        let measured: Vec<(T, T)> = if let Some(shots) = self.shots {
            // A sampled device: each energy basis by basis with the product strings of its
            // covariance (`energy_error`), so every energy carries its standard error.
            self.prepare_error_plan(problem)?;
            let requests = {
                let sampled = self
                    .error_plan
                    .as_ref()
                    .ok_or_else(|| invalid("missing sampled energy measurement plan"))?;
                let plan = sampled.of::<T>()?;
                let mut requests = Vec::with_capacity(circuits);
                for angles in &variants {
                    let variant = shifted(angles);
                    for (basis, (labels, strings, _)) in plan.bases.iter().zip(&sampled.positions) {
                        let mut request = variant.request(&basis.tail, labels.clone());
                        // The basis's strings come first; its products follow and are not priced.
                        request.priced = strings.len();
                        requests.push(request);
                    }
                }
                requests
            };
            let readings = self.call(problem, requests)?;
            let sampled = self
                .error_plan
                .as_ref()
                .ok_or_else(|| invalid("missing sampled energy measurement plan"))?;
            let plan = sampled.of::<T>()?;
            let nb = plan.bases.len();
            let values = readings
                .readings
                .iter()
                .map(|r| match r {
                    Reading::Values(v) => Ok(v.clone()),
                    Reading::State(_) | Reading::State32(_) => {
                        Err(invalid("a sampled energy needs Pauli expectations"))
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            // A basis with too many covariance products leaves the energies without an error
            // (the budget exempts those products): the force is still measured and its error is
            // not reported, with this reason.
            error_unavailable = plan.unavailable.clone();
            let counted = readings.counted(shots)?;
            (0..evaluations)
                .map(|v| {
                    let (from, to) = (v * nb, (v + 1) * nb);
                    plan.energy(&sampled.positions, &values[from..to], &counted[from..to])
                        .map(|(energy, error)| (energy, error.unwrap_or(T::ZERO)))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let no_rotation: Vec<(String, f64)> = Vec::new();
            let bases: Vec<(Vec<(String, f64)>, Observed<'_, T>)> = match &problem.factorized {
                None => vec![(no_rotation, Observed::Hamiltonian(&problem.hamiltonian))],
                Some(plan) => plan
                    .bases
                    .iter()
                    .map(|basis| {
                        (
                            basis.reported_rotation(),
                            Observed::Factorized(&basis.observable),
                        )
                    })
                    .collect(),
            };
            let mut sets = Vec::with_capacity(bases.len());
            for (_, observable) in &bases {
                let mut set = PauliSet::new(&problem.context, observable.width())?;
                observable.insert_into(&problem.context, &mut set)?;
                sets.push(set);
            }
            let mut requests = Vec::with_capacity(circuits);
            for angles in &variants {
                let variant = shifted(angles);
                for ((rotation, _), set) in bases.iter().zip(&sets) {
                    requests.push(variant.request(rotation, set.labels()));
                }
            }
            let readings = self.call(problem, requests)?;
            let nb = bases.len();
            let mut energies = Vec::with_capacity(evaluations);
            for v in 0..evaluations {
                let values = bases
                    .iter()
                    .zip(&sets)
                    .enumerate()
                    .map(|(k, ((_, observable), set))| {
                        observable.read(&readings, problem, v * nb + k, set)
                    })
                    .collect::<Result<Vec<_>>>()?;
                energies.push((
                    match &problem.factorized {
                        None => values[0],
                        Some(plan) => plan.energy(&values)?,
                    },
                    T::ZERO,
                ));
            }
            energies
        };
        let energies: Vec<T> = measured.iter().map(|&(e, _)| e).collect();
        let links: Vec<(usize, T)> = circuit
            .links
            .iter()
            .map(|&(i, s)| (i, T::constant(s)))
            .collect();
        let dependences = energy_dependences(&links, &measured);
        let base = energies[0];
        let plus = |a: usize| energies[1 + 2 * a];
        let minus = |a: usize| energies[2 + 2 * a];
        let mut angle_hessian = nalgebra::DMatrix::<T>::zeros(r, r);
        let mut cursor = 1 + 2 * r;
        for a in 0..r {
            angle_hessian[(a, a)] = T::constant(2.) * (plus(a) + minus(a)) - T::constant(4.) * base;
            for b in a + 1..r {
                let e = &energies[cursor..cursor + 4];
                let value = e[0] - e[1] - e[2] + e[3];
                angle_hessian[(a, b)] = value;
                angle_hessian[(b, a)] = value;
                cursor += 4;
            }
        }
        let n = parameters.len();
        let mut gradient = vec![T::ZERO; n];
        let mut hessian = nalgebra::DMatrix::<T>::zeros(n, n);
        for (a, &(i, si)) in links.iter().enumerate() {
            gradient[i] += si * (plus(a) - minus(a));
            for (b, &(j, sj)) in links.iter().enumerate() {
                hessian[(i, j)] += si * sj * angle_hessian[(a, b)];
            }
        }
        if gradient
            .iter()
            .chain(hessian.iter())
            .any(|v| !v.is_finite_value())
        {
            return Err(Error::Kernel("nonfinite measured parameter Hessian".into()));
        }
        Ok(DeviceHessian {
            energy: base,
            gradient,
            hessian,
            rotations: r,
            energy_evaluations: evaluations,
            circuits,
            energies: dependences,
            error_unavailable,
        })
    }
}

/// How each energy of [`CircuitExecution::gradient_and_hessian`] (in its batch order) enters the
/// parameter gradient and Hessian, with its error: the base `-4 s_a^2` on every diagonal; `E(+-a)`
/// `+-s_a` in the gradient and `2 s_a^2` on the diagonal; the four energies of a pair
/// `(+-1) s_a s_b` on `(k_a, k_b)` and `(k_b, k_a)`.
fn energy_dependences<T: Scalar>(
    links: &[(usize, T)],
    measured: &[(T, T)],
) -> Vec<super::lagrangian::MeasuredEnergy<T>> {
    use super::lagrangian::MeasuredEnergy;
    let r = links.len();
    let mut out = Vec::with_capacity(measured.len());
    out.push(MeasuredEnergy {
        error: measured[0].1,
        gradient: vec![],
        hessian: links
            .iter()
            .map(|&(i, s)| (i, i, T::constant(-4.) * s * s))
            .collect(),
    });
    for &(i, s) in links {
        for sign in [1., -1.] {
            out.push(MeasuredEnergy {
                error: measured[out.len()].1,
                gradient: vec![(i, T::constant(sign) * s)],
                hessian: vec![(i, i, T::constant(2.) * s * s)],
            });
        }
    }
    for a in 0..r {
        for b in a + 1..r {
            let ((i, si), (j, sj)) = (links[a], links[b]);
            for sign in [1., -1., -1., 1.] {
                let c = T::constant(sign) * si * sj;
                out.push(MeasuredEnergy {
                    error: measured[out.len()].1,
                    gradient: vec![],
                    hessian: vec![(i, j, c), (j, i, c)],
                });
            }
        }
    }
    debug_assert_eq!(out.len(), measured.len());
    out
}
