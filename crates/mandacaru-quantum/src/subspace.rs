//! Weighted shared-unitary VQE/ADAPT; bare expectations, sorted with their states.
use super::amplitude::{inner, stack, State};
use super::{evolution, optimizer, pools, QuantumProblem, Scalar, SolveOptions};
use mandacaru_math::{product, Buffer, Error, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::time::Instant;

/// Captured multi-state evaluation from `subspace_probe_capturing` for reuse in screening/final steps.
pub(super) struct CapturedSubspacePoint<T: Scalar> {
    pub parameters: Vec<T>,
    pub gradient: Vec<T>,
    pub energies: Vec<T>,
    pub states: Vec<State<T>>,
    pub hpsis: Vec<Option<Buffer<Complex<T>>>>,
}

/// Output of preparing `k` subspace ansatz states and Rayleigh-Ritz diagonalizing `H`.
pub(super) struct SubspaceDiagonalization<T: Scalar> {
    pub ensemble_energies: Vec<T>,
    pub energies: Vec<T>,
    pub ground_state: State<T>,
    pub states: State<T>,
}

pub(super) type CapturedSubspace<T = f64> =
    std::rc::Rc<std::cell::RefCell<Option<CapturedSubspacePoint<T>>>>;

pub struct SubspaceResult<T: Scalar = f64> {
    pub energies: Vec<T>,
    pub parameters: Vec<T>,
    pub states: State<T>,
    pub reference: T,
    pub indices: Vec<usize>,
    pub reference_indices: Vec<usize>,
    pub history: Vec<T>,
    pub optimizer_failures: Vec<(usize, String)>,
    pub success: bool,
    pub message: String,
    pub final_gradient: T,
    pub elapsed_seconds: f64,
    /// The Hessian approximation (row-major, `n x n`) of the final ansatz of `n` parameters,
    /// for SLSQP growth (see `SolveResult::hessian`); `None` otherwise.
    pub hessian: Option<Vec<T>>,
    /// What the caller should know about how the run started (see `SolveResult::notes`).
    pub notes: Vec<String>,
    _memory: Reservation,
}
/// The smaller of two numbers that are not NaN.
fn smaller<T: Scalar>(a: T, b: T) -> T {
    if b < a {
        b
    } else {
        a
    }
}
pub(super) fn validate_subspace_weights(weights: &[f64]) -> Result<()> {
    if weights.is_empty()
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.)
        || weights.windows(2).any(|w| w[1] >= w[0])
    {
        return Err(Error::Invalid(
            "subspace weights must be finite, positive and strictly decreasing".into(),
        ));
    }
    Ok(())
}

impl<T: Scalar> QuantumProblem<T> {
    pub fn subspace_ref_rows(&self, count: usize) -> Result<Vec<usize>> {
        // A pool the table does not know cannot be shown to reach the levels: refused too.
        if !pools::reaches_excited_levels(&self.pool_name).unwrap_or(false) {
            return Err(Error::Unsupported(format!(
                "a subspace calculation cannot use pool={:?}: its references are determinants of \
                 every spin pattern, and its generators keep the spin of the state they act on, \
                 so the levels would be those of a mixed-spin ansatz; use pool='fermionic'",
                self.pool_name
            )));
        }
        if self.total_number && self.pool_name != "spin-orbit-generalized" {
            return Err(Error::Unsupported(format!(
                "a subspace calculation on a spinor model needs pool='spin-orbit-generalized' \
                 (the default of subspace-adapt-vqe): one ansatz grows over several references, \
                 and the {} pool of the first reference's excitations stops 2.7e-3 Ha above the \
                 exact excited levels (HBr, 10 qubits)",
                self.pool_name
            )));
        }
        let states = self.sector_determinants()?;
        if count == 0 || count > states.len() {
            return Err(Error::Invalid(
                "number of subspace states exceeds the particle sector or is zero".into(),
            ));
        }
        if !self.total_number {
            return Ok(states
                .into_iter()
                .take(count)
                .map(|(_, _, row)| row)
                .collect());
        }
        // A spinor model: each determinant is followed by its time-reversed partner (the slots of
        // a Kramers pair, `k` and `m + k`, swapped), so the references hold both members of a
        // degenerate pair of levels; taken in the rank order alone, the shared ansatz skipped one
        // member of the excited Kramers pair of HBr and returned the level above it.
        let m = self.encoding.modes / 2;
        let low = (1u64 << m) - 1;
        let partner = |occupation: u64| ((occupation & low) << m) | ((occupation >> m) & low);
        let rows: std::collections::HashMap<u64, usize> = states
            .iter()
            .map(|&(_, std::cmp::Reverse(occupation), row)| (occupation, row))
            .collect();
        let mut taken = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(count);
        for &(_, std::cmp::Reverse(occupation), row) in &states {
            for (occupation, row) in [(occupation, Some(row)), (partner(occupation), None)] {
                let row = row.or_else(|| rows.get(&occupation).copied());
                if let Some(row) = row {
                    if out.len() < count && taken.insert(row) {
                        out.push(row);
                    }
                }
            }
            if out.len() == count {
                break;
            }
        }
        Ok(out)
    }
    pub(super) fn subspace_evaluate(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        ref_row: usize,
        sparse_kernels: bool,
    ) -> Result<evolution::Evaluation<T>> {
        let ops: Vec<_> = indices.iter().map(|&i| &self.pool[i].operator).collect();
        evolution::evaluate_from_row::<T>(
            &self.context,
            self.register("a subspace calculation")?,
            evolution::HamiltonianRef {
                h: &self.hamiltonian,
                dense: self.dense.as_ref().map(|x| x.as_slice()),
                sparse: self.sparse.as_ref(),
            },
            (&ops, parameters),
            evolution::EvalConfig {
                trotter,
                initial: None,
                start_row: ref_row,
                sparse_kernels,
            },
        )
    }
    /// The weighted energy of the shared ansatz over the reference rows, with its gradient
    /// deferred (and the states captured for reuse when `capture` is given).
    pub(super) fn subspace_probe_capturing<'p>(
        &'p self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        weights: &[T],
        ref_rows: &[usize],
        capture: Option<CapturedSubspace<T>>,
        sparse_kernels: bool,
    ) -> Result<optimizer::Probe<'p, T>> {
        let basis = self.register("a subspace calculation")?;
        let ops: Vec<_> = indices.iter().map(|&i| &self.pool[i].operator).collect();
        let theta = parameters.to_vec();
        let mut forwards = Vec::with_capacity(weights.len());
        let mut weighted_energy = T::ZERO;
        for (w, &ref_row) in weights.iter().zip(ref_rows) {
            let forward = evolution::forward_from_row::<T>(
                &self.context,
                basis,
                evolution::HamiltonianRef {
                    h: &self.hamiltonian,
                    dense: self.dense.as_ref().map(|x| x.as_slice()),
                    sparse: self.sparse.as_ref(),
                },
                (&ops, &theta),
                evolution::EvalConfig {
                    trotter,
                    initial: None,
                    start_row: ref_row,
                    sparse_kernels,
                },
            )?;
            weighted_energy += *w * forward.energy();
            forwards.push((*w, forward));
        }
        let ctx = &self.context;
        Ok(optimizer::Probe::deferred(weighted_energy, move || {
            let mut gradient = vec![T::ZERO; theta.len()];
            let capturing = capture.is_some();
            let mut energies = Vec::with_capacity(if capturing { forwards.len() } else { 0 });
            let mut states = Vec::with_capacity(if capturing { forwards.len() } else { 0 });
            let mut hpsis = Vec::with_capacity(if capturing { forwards.len() } else { 0 });
            for (w, forward) in forwards {
                let (eval, hpsi) = if capturing {
                    forward.finish_with_hpsi(ctx, basis, &ops, &theta, trotter)?
                } else {
                    (forward.finish(ctx, basis, &ops, &theta, trotter)?, None)
                };
                for (g, x) in gradient.iter_mut().zip(eval.gradient) {
                    *g += w * x;
                }
                if capturing {
                    energies.push(eval.energy);
                    states.push(eval.state);
                    hpsis.push(hpsi);
                }
            }
            if let Some(slot) = capture {
                *slot.borrow_mut() = Some(CapturedSubspacePoint {
                    parameters: theta,
                    gradient: gradient.clone(),
                    energies,
                    states,
                    hpsis,
                });
            }
            Ok(gradient)
        }))
    }
    /// Prepare a single computational basis `ref_row` under the circuit parameters.
    pub(super) fn subspace_prepare_state(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        ref_row: usize,
        sparse_kernels: bool,
    ) -> Result<State<T>> {
        Ok(self
            .subspace_evaluate(indices, parameters, trotter, ref_row, sparse_kernels)?
            .state)
    }
    /// Prepare each reference state under the shared circuit, compute bare ensemble expectations,
    /// and Rayleigh-Ritz diagonalize `H` inside their span.
    pub(super) fn subspace_prepare_and_diagonalize(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        ref_rows: &[usize],
        sparse_kernels: bool,
    ) -> Result<SubspaceDiagonalization<T>> {
        let basis = self.register("a subspace diagonalization")?;
        let d = basis.len();
        let mut ensemble_energies = Vec::with_capacity(ref_rows.len());
        let mut bare_states = Vec::with_capacity(ref_rows.len());
        for &ref_row in ref_rows {
            let eval =
                self.subspace_evaluate(indices, parameters, trotter, ref_row, sparse_kernels)?;
            ensemble_energies.push(eval.energy);
            bare_states.push(eval.state);
        }
        let (energies, states) = self.diagonalize_subspace(&bare_states)?;
        let mut single = stack::<T>(&self.context, 1, d)?;
        single
            .as_mut_slice()
            .copy_from_slice(&states.as_slice()[..d]);
        let ground_state = State::new(single);
        Ok(SubspaceDiagonalization {
            ensemble_energies,
            energies,
            ground_state,
            states,
        })
    }
    /// Rayleigh-Ritz diagonalization of `<psi_a | H | psi_b>` inside `span(states)`, returning
    /// sorted variational eigenvalues and rotated orthogonal eigenvectors (`k x d` stacked [`State`]).
    pub(super) fn diagonalize_subspace(&self, states: &[State<T>]) -> Result<(Vec<T>, State<T>)> {
        let basis = self.register("a subspace diagonalization")?;
        let d = basis.len();
        let k = states.len();
        let ctx = &self.context;
        let mut h_mat = DMatrix::<Complex<T>>::zeros(k, k);
        let mut action = ctx.allocate::<Complex<T>>(d)?;
        for b in 0..k {
            self.hamiltonian
                .apply_into(basis, states[b].as_slice(), action.as_mut_slice());
            for a in 0..=b {
                let val = inner(states[a].as_slice(), action.as_slice());
                h_mat[(a, b)] = val;
                if a != b {
                    h_mat[(b, a)] = val.conj();
                } else {
                    h_mat[(a, a)] = Complex::new(val.re, T::ZERO);
                }
            }
        }
        let (eigenvalues, eigenvectors) = mandacaru_math::linalg::checked_hermitian(h_mat)?;
        let eigen = nalgebra::SymmetricEigen {
            eigenvalues,
            eigenvectors,
        };
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_order(eigen.eigenvalues[b]));
        let energies = order.iter().map(|&i| eigen.eigenvalues[i]).collect();

        let mut out = stack::<T>(ctx, k, d)?;
        let dst = out.as_mut_slice();
        for (out_idx, &eig_idx) in order.iter().enumerate() {
            let row_dst = &mut dst[out_idx * d..(out_idx + 1) * d];
            for (src_idx, state) in states.iter().enumerate() {
                let coeff = eigen.eigenvectors[(src_idx, eig_idx)];
                for (acc, &amp) in row_dst.iter_mut().zip(state.as_slice()) {
                    *acc += coeff * amp;
                }
            }
        }
        Ok((energies, State::new(out)))
    }
    pub fn solve_subspace(
        &self,
        options: &SolveOptions<T>,
        weights: &[f64],
        initial: Option<&[T]>,
    ) -> Result<SubspaceResult<T>> {
        self.solve_subspace_with_executor(options, weights, initial, None, None)
    }
    /// As [`Self::solve_subspace`], an ADAPT run continuing from `sequence` (a resumed
    /// checkpoint): the stored ansatz is relaxed first, its growth steps count toward
    /// `max_growth`, and growth continues from it.
    pub fn solve_subspace_sequence(
        &self,
        options: &SolveOptions<T>,
        weights: &[f64],
        initial: Option<&[T]>,
        sequence: Option<&[usize]>,
    ) -> Result<SubspaceResult<T>> {
        self.solve_subspace_with_executor(options, weights, initial, sequence, None)
    }
    /// As [`Self::solve_subspace_sequence`], routing energy, parameter-gradient, and pool-gradient
    /// evaluations through an external circuit `executor` when provided.
    pub fn solve_subspace_with_executor(
        &self,
        options: &SolveOptions<T>,
        weights: &[f64],
        initial: Option<&[T]>,
        sequence: Option<&[usize]>,
        executor: Option<&mut dyn super::solver::Execution<T>>,
    ) -> Result<SubspaceResult<T>> {
        self.context.run(|| {
            options.validate()?;
            validate_subspace_weights(weights)?;
            // The weights are the caller's numbers: they enter the run in its type once.
            let carried: Option<Vec<T>> = options
                .hessian
                .as_ref()
                .map(|h| h.iter().map(|&x| T::constant(x)).collect());
            let weights: Vec<T> = weights.iter().map(|&w| T::constant(w)).collect();
            let weights = weights.as_slice();
            let energy_threshold = options.energy_threshold();
            let gradient_threshold = options.gradient_threshold();
            let start = Instant::now();
            let ctx = &self.context;
            let k = weights.len();
            let d = self.register("a subspace calculation")?.len();
            let ref_rows = self.subspace_ref_rows(k)?;
            let max_parameters = if options.adapt {
                product(&[
                    options.max_growth,
                    self.growth_members
                        .iter()
                        .map(Vec::len)
                        .max()
                        .unwrap_or(1)
                        .max(1),
                ])?
            } else {
                self.pool.len()
            };
            let _workspace = ctx.reserve(product(&[
                max_parameters.checked_add(k).ok_or(Error::Overflow)?,
                64,
            ])?)?;
            let runs = if options.adapt { options.max_growth } else { 1 };
            let memory = ctx.reserve(
                product(&[runs, options.optimizer.max_evaluations, 8])?
                    .checked_add(product(&[runs, 128])?)
                    .ok_or(Error::Overflow)?,
            )?;
            if options.continuation && options.hessian.is_none() {
                return Err(Error::Invalid(
                    "a continued growth needs the Hessian it stopped with".into(),
                ));
            }
            if let Some(hessian) = &options.hessian {
                let n = sequence.map_or(0, <[usize]>::len);
                if !options.optimizer.method.carries_curvature()
                    || !options.adapt
                    || sequence.is_none()
                    || hessian.len() != n * n
                {
                    return Err(Error::Invalid(
                        "a carried Hessian needs a carried SLSQP or BFGS ADAPT sequence of as many \
                         parameters"
                            .into(),
                    ));
                }
            }
            if sequence.is_some_and(|s| {
                !options.adapt
                    || self.growth_steps(s).is_err()
                    || self.growth_steps(s).is_ok_and(|n| n > options.max_growth)
                    || initial.is_none_or(|p| p.len() != s.len())
            }) {
                return Err(Error::Invalid(
                    "a resumed subspace ADAPT sequence must fit the pool, its parameters and the \
                     growth budget"
                        .into(),
                ));
            }
            let mut indices: Vec<usize> = if let Some(sequence) = sequence {
                sequence.to_vec()
            } else if options.adapt {
                vec![]
            } else {
                (0..self.pool.len())
                    .filter(|&i| self.pool_screenable[i])
                    .collect()
            };
            let mut parameters = initial
                .map(|x| x.to_vec())
                .unwrap_or_else(|| vec![T::ZERO; indices.len()]);
            if parameters.len() != indices.len() {
                return Err(Error::Invalid(
                    "subspace initial parameter count differs from the ansatz".into(),
                ));
            }
            let executor_cell = std::cell::RefCell::new(executor);
            let mut reused: Option<CapturedSubspacePoint<T>> = None;
            let objective = |indices: &[usize],
                             theta: &[T],
                             capture: Option<CapturedSubspace<T>>|
             -> Result<optimizer::Probe<'_, T>> {
                if let Some(ref mut exec) = *executor_cell.borrow_mut() {
                    let mut weighted_energy = T::ZERO;
                    let mut gradient = vec![T::ZERO; theta.len()];
                    for (w, &ref_row) in weights.iter().zip(&ref_rows) {
                        let eval = exec.evaluate_row(self, ref_row, indices, theta, true)?;
                        weighted_energy += *w * eval.energy;
                        for (g, x) in gradient.iter_mut().zip(eval.gradient) {
                            *g += *w * x;
                        }
                    }
                    return Ok(optimizer::Probe::ready(weighted_energy, gradient));
                }
                self.subspace_probe_capturing(
                    indices,
                    theta,
                    if options.adapt { true } else { options.trotter },
                    weights,
                    &ref_rows,
                    capture,
                    options.sparse_kernels,
                )
            };
            let reference = if let Some(ref mut exec) = *executor_cell.borrow_mut() {
                exec.evaluate_row(self, ref_rows[0], &[], &[], false)?
                    .energy
            } else {
                self.subspace_evaluate(&[], &[], true, ref_rows[0], options.sparse_kernels)?
                    .energy
            };
            let mut history = Vec::new();
            let mut optimizer_failures = Vec::new();
            let mut success = false;
            let mut message = "growth budget exhausted".to_owned();
            let mut delta = None;
            let mut final_gradient = T::ZERO;
            let mut screened_final = false;
            // The SLSQP Hessian or BFGS inverse Hessian approximation travels from one growth
            // step to the next, extended by the identity for the appended parameters (as in
            // `solve`).
            let carries_curvature = options.carry_hessian
                && options.adapt
                && options.optimizer.method.carries_curvature();
            let mut curvature: Option<Vec<T>> = None;
            if !options.adapt {
                let capture: Option<CapturedSubspace<T>> = options
                    .reuse_evaluations
                    .then(|| std::rc::Rc::new(std::cell::RefCell::new(None)));
                let mut rows = optimizer::EvaluationRows::new();
                let out = optimizer::minimize_deferred_from(
                    ctx,
                    &parameters,
                    &options.optimizer,
                    None,
                    |t| {
                        ctx.check_cancelled()?;
                        let probe = objective(&indices, t, capture.as_ref().cloned())?;
                        rows.record(ctx, probe.energy);
                        Ok(probe)
                    },
                )?;
                parameters = out.parameters;
                history = out.history;
                success = out.success;
                message = out.message;
                reused = capture
                    .as_ref()
                    .and_then(|c| c.borrow_mut().take())
                    .filter(|p| p.parameters == parameters);
                if let Some(ref p) = reused {
                    final_gradient = optimizer::max_magnitude(&p.gradient);
                } else {
                    let post_capture: Option<CapturedSubspace<T>> = options
                        .reuse_evaluations
                        .then(|| std::rc::Rc::new(std::cell::RefCell::new(None)));
                    final_gradient = optimizer::max_magnitude(
                        &objective(&indices, &parameters, post_capture.as_ref().cloned())?
                            .into_gradient()?,
                    );
                    reused = post_capture
                        .as_ref()
                        .and_then(|c| c.borrow_mut().take())
                        .filter(|p| p.parameters == parameters);
                }
            } else {
                if options.continuation {
                    // The stored end of an earlier growth step of this very problem: growth
                    // continues from it without a relaxation, as the uninterrupted run did.
                    curvature = carried.clone().filter(|_| carries_curvature);
                } else if !indices.is_empty() {
                    // A resumed ansatz is relaxed before it grows.
                    let seed_capture: Option<CapturedSubspace<T>> = options
                        .reuse_evaluations
                        .then(|| std::rc::Rc::new(std::cell::RefCell::new(None)));
                    let mut out = optimizer::minimize_deferred_from(
                        ctx,
                        &parameters,
                        &options.optimizer,
                        carried.as_deref(),
                        |t| objective(&indices, t, seed_capture.as_ref().cloned()),
                    )?;
                    parameters = std::mem::take(&mut out.parameters);
                    history.append(&mut out.history);
                    curvature = out.hessian.take().filter(|_| carries_curvature);
                    reused = seed_capture
                        .as_ref()
                        .and_then(|c| c.borrow_mut().take())
                        .filter(|p| p.parameters == parameters);
                    if !out.success {
                        optimizer_failures.push((0, out.message));
                    }
                }
                for growth in self.growth_steps(&indices)?..=options.max_growth {
                    let mut gradients = ctx.allocate::<T>(self.pool.len())?;
                    let mut lowest = T::constant(f64::INFINITY);
                    let mut step_energies = Vec::new();
                    let mut step_states = Vec::new();
                    let mut step_hpsis = Vec::new();
                    let mut has_step_capture = false;
                    if let Some(ref mut exec) = *executor_cell.borrow_mut() {
                        for (&ref_row, &w) in ref_rows.iter().zip(weights) {
                            let e = exec
                                .evaluate_row(self, ref_row, &indices, &parameters, false)?
                                .energy;
                            lowest = smaller(lowest, e);
                            let g_vec =
                                exec.pool_gradients_row(self, ref_row, &indices, &parameters)?;
                            for (slot, g) in gradients.as_mut_slice().iter_mut().zip(g_vec) {
                                *slot += w * g;
                            }
                        }
                    } else {
                        has_step_capture = true;
                        (step_energies, step_states, step_hpsis) = match reused.take() {
                            Some(point) => (point.energies, point.states, point.hpsis),
                            None => {
                                let mut es = Vec::with_capacity(k);
                                let mut ss = Vec::with_capacity(k);
                                let mut hs = Vec::with_capacity(k);
                                for &ref_row in &ref_rows {
                                    let evaluation = self.subspace_evaluate(
                                        &indices,
                                        &parameters,
                                        true,
                                        ref_row,
                                        options.sparse_kernels,
                                    )?;
                                    es.push(evaluation.energy);
                                    ss.push(evaluation.state);
                                    hs.push(None);
                                }
                                (es, ss, hs)
                            }
                        };
                        for ((&e, state), (hpsi_opt, &w)) in step_energies
                            .iter()
                            .zip(&step_states)
                            .zip(step_hpsis.iter().zip(weights))
                        {
                            lowest = smaller(lowest, e);
                            let g_vec = match hpsi_opt.as_ref() {
                                Some(hpsi) if options.reuse_evaluations => {
                                    self.pool_gradients_with_centered_hpsi(state, hpsi.as_slice())?
                                }
                                _ => self.pool_gradients(state, false)?,
                            };
                            for (slot, g) in gradients.as_mut_slice().iter_mut().zip(g_vec) {
                                *slot += w * g;
                            }
                        }
                    }
                    let selected = gradients
                        .as_slice()
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| self.pool_screenable[*i])
                        .max_by(|(i, a), (j, b)| {
                            a.mag().total_order(b.mag()).then_with(|| j.cmp(i))
                        })
                        .map(|(i, _)| i);
                    final_gradient = selected
                        .map(|i| gradients.as_slice()[i].mag())
                        .unwrap_or(T::ZERO);
                    if gradients.as_slice().iter().any(|g| !g.is_finite_value()) {
                        return Err(Error::Kernel("nonfinite weighted pool gradient".into()));
                    }
                    let gradient_ok = gradient_threshold.is_none_or(|t| final_gradient < t);
                    let energy_ok = energy_threshold
                        .is_none_or(|t| delta.is_some_and(|change: T| change.mag() < t));
                    if final_gradient < T::constant(1e-12) || (gradient_ok && energy_ok) {
                        screened_final = true;
                        if options.reuse_evaluations && has_step_capture {
                            reused = Some(CapturedSubspacePoint {
                                parameters: parameters.clone(),
                                gradient: gradients.as_slice().to_vec(),
                                energies: step_energies,
                                states: step_states,
                                hpsis: step_hpsis,
                            });
                        }
                        success = true;
                        message = "weighted pool gradients converged".into();
                        break;
                    }
                    if growth == options.max_growth {
                        screened_final = true;
                        if options.reuse_evaluations && has_step_capture {
                            reused = Some(CapturedSubspacePoint {
                                parameters: parameters.clone(),
                                gradient: gradients.as_slice().to_vec(),
                                energies: step_energies,
                                states: step_states,
                                hpsis: step_hpsis,
                            });
                        }
                        break;
                    }
                    let Some(selected) = selected else {
                        return Err(Error::Invalid(
                            "subspace selection missed a screenable pool operator".into(),
                        ));
                    };
                    let members: Vec<_> = self.growth_members[selected]
                        .iter()
                        .copied()
                        .filter(|&i| gradients.as_slice()[i].mag() > T::constant(1e-12))
                        .collect();
                    let grown = if members.len() >= 2 {
                        members
                    } else {
                        vec![selected]
                    };
                    let accepted = indices.len();
                    for index in grown {
                        indices.push(index);
                        parameters.push(T::ZERO);
                    }
                    let start_curvature = curvature
                        .as_deref()
                        .filter(|h| carries_curvature && h.len() == accepted * accepted)
                        .map(|h| super::solver::extend_hessian(h, accepted, parameters.len()));
                    let step_capture: Option<CapturedSubspace<T>> = options
                        .reuse_evaluations
                        .then(|| std::rc::Rc::new(std::cell::RefCell::new(None)));
                    let mut out = optimizer::minimize_deferred_from(
                        ctx,
                        &parameters,
                        &options.optimizer,
                        start_curvature.as_deref(),
                        |t| objective(&indices, t, step_capture.as_ref().cloned()),
                    )?;
                    parameters = std::mem::take(&mut out.parameters);
                    history.append(&mut out.history);
                    curvature = out.hessian.take().filter(|_| carries_curvature);
                    reused = step_capture
                        .as_ref()
                        .and_then(|c| c.borrow_mut().take())
                        .filter(|p| p.parameters == parameters);
                    let mut next_lowest = T::constant(f64::INFINITY);
                    if let Some(ref mut exec) = *executor_cell.borrow_mut() {
                        for &ref_row in &ref_rows {
                            next_lowest = smaller(
                                next_lowest,
                                exec.evaluate_row(self, ref_row, &indices, &parameters, false)?
                                    .energy,
                            );
                        }
                    } else if let Some(point) = reused.as_ref() {
                        for &e in &point.energies {
                            next_lowest = smaller(next_lowest, e);
                        }
                    } else {
                        for &ref_row in &ref_rows {
                            next_lowest = smaller(
                                next_lowest,
                                self.subspace_evaluate(
                                    &indices,
                                    &parameters,
                                    true,
                                    ref_row,
                                    options.sparse_kernels,
                                )?
                                .energy,
                            );
                        }
                    }
                    ctx.report(|| {
                        mandacaru_math::progress::Progress::new("growth")
                            .count("iteration", growth + 1)
                            .energy("energy", next_lowest.report())
                            .energy("reference", lowest.report())
                            .number("gradient_ha", final_gradient.report())
                            .count("optimizer_steps", out.steps)
                            .count("pool_index", selected)
                            .text("operator", self.pool[selected].label.clone())
                    });
                    delta = Some(next_lowest - lowest);
                    if !out.success {
                        optimizer_failures.push((growth + 1, out.message));
                    }
                }
            }
            let (energies, final_states, final_hpsis) = match reused.take() {
                Some(point) => (point.energies, point.states, point.hpsis),
                None => {
                    let mut es = Vec::with_capacity(k);
                    let mut ss = Vec::with_capacity(k);
                    let mut hs = Vec::with_capacity(k);
                    let trotter = if options.adapt { true } else { options.trotter };
                    for &ref_row in &ref_rows {
                        let result = self.subspace_evaluate(
                            &indices,
                            &parameters,
                            trotter,
                            ref_row,
                            options.sparse_kernels,
                        )?;
                        let energy = if let Some(ref mut exec) = *executor_cell.borrow_mut() {
                            exec.evaluate_row(self, ref_row, &indices, &parameters, false)?
                                .energy
                        } else {
                            result.energy
                        };
                        es.push(energy);
                        ss.push(result.state);
                        hs.push(None);
                    }
                    (es, ss, hs)
                }
            };
            let mut states = stack::<T>(ctx, k, d)?;
            for (j, st) in final_states.iter().enumerate() {
                states.as_mut_slice()[j * d..(j + 1) * d].copy_from_slice(st.as_slice());
            }
            if options.adapt && (!options.reuse_evaluations || !screened_final) {
                let mut gradients = ctx.allocate::<T>(self.pool.len())?;
                if let Some(ref mut exec) = *executor_cell.borrow_mut() {
                    for (&ref_row, &w) in ref_rows.iter().zip(weights) {
                        let g_vec =
                            exec.pool_gradients_row(self, ref_row, &indices, &parameters)?;
                        for (slot, g) in gradients.as_mut_slice().iter_mut().zip(g_vec) {
                            *slot += w * g;
                        }
                    }
                } else {
                    for ((state, hpsi_opt), &w) in
                        final_states.iter().zip(&final_hpsis).zip(weights)
                    {
                        let g_vec = match hpsi_opt.as_ref() {
                            Some(hpsi) if options.reuse_evaluations => {
                                self.pool_gradients_with_centered_hpsi(state, hpsi.as_slice())?
                            }
                            _ => self.pool_gradients(state, false)?,
                        };
                        for (slot, g) in gradients.as_mut_slice().iter_mut().zip(g_vec) {
                            *slot += w * g;
                        }
                    }
                }
                if gradients.as_slice().iter().any(|g| !g.is_finite_value()) {
                    return Err(Error::Kernel("nonfinite weighted pool gradient".into()));
                }
                final_gradient = gradients
                    .as_slice()
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.pool_screenable[*i])
                    .fold(T::ZERO, |a, (_, g)| optimizer::larger(a, g.mag()));
            }
            let mut order: Vec<_> = (0..k).collect();
            order.sort_by(|&a, &b| energies[a].total_order(energies[b]));
            let mut sorted = stack::<T>(ctx, k, d)?;
            for (j, &source) in order.iter().enumerate() {
                sorted.as_mut_slice()[j * d..(j + 1) * d]
                    .copy_from_slice(&states.as_slice()[source * d..(source + 1) * d]);
            }
            let sorted_energies = order.iter().map(|&i| energies[i]).collect();
            let indices_len = indices.len();
            Ok(SubspaceResult {
                energies: sorted_energies,
                parameters,
                states: State::new(sorted),
                reference,
                indices,
                reference_indices: order,
                history,
                optimizer_failures,
                success,
                message,
                final_gradient,
                elapsed_seconds: start.elapsed().as_secs_f64(),
                hessian: curvature.filter(|h| h.len() == indices_len * indices_len),
                notes: Vec::new(),
                _memory: memory,
            })
        })
    }
}
