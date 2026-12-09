//! Sequential variational deflation with analytic overlap-penalty gradients.
use super::amplitude::{inner, stack, State};
use super::{evolution, optimizer, pools, QuantumProblem, Scalar, SolveOptions};
use mandacaru_math::{Buffer, Error, Reservation, Result};
use num_complex::Complex;
use std::time::Instant;
pub struct Levels<T: Scalar = f64> {
    pub energies: Vec<T>,
    pub states: State<T>,
    pub parameters: Vec<Vec<T>>,
    pub success: Vec<bool>,
    pub messages: Vec<String>,
    pub evaluations: usize,
    pub reference: T,
    pub elapsed_seconds: f64,
    _memory: Reservation,
}
impl<T: Scalar> QuantumProblem<T> {
    pub fn energy_levels(
        &self,
        options: &SolveOptions<T>,
        count: usize,
        restarts: usize,
        beta: Option<f64>,
        seed: u64,
    ) -> Result<Levels<T>> {
        // A pool the table does not know cannot be shown to reach the levels: refused too.
        if !pools::reaches_excited_levels(&self.pool_name).unwrap_or(false) {
            return Err(Error::Unsupported(format!(
                "deflation cannot use pool={:?}: every state of its ansatz has the spin of the \
                 reference, so a level of another spin between them would be skipped and the next \
                 one reported in its place; use pool='fermionic'",
                self.pool_name
            )));
        }
        options.validate()?;
        if options.adapt && self.hva.is_some() {
            return Err(Error::Invalid(
                "ADAPT deflation cannot use an HVA ansatz".into(),
            ));
        }
        let basis = self.register("sequential deflation")?;
        if count == 0 || count > basis.len() || restarts == 0 {
            return Err(Error::Invalid(
                "deflation needs a positive state/restart count fitting the simulation basis"
                    .into(),
            ));
        }
        let two = T::constant(2.);
        let beta = match beta {
            Some(beta) => T::constant(beta),
            None => two * self.hamiltonian.norm_bound(),
        };
        if !beta.is_finite_value() || beta <= T::ZERO {
            return Err(Error::Invalid(
                "deflation penalty must be positive and finite".into(),
            ));
        }
        let energy_threshold = options.energy_threshold();
        let gradient_threshold = options.gradient_threshold();
        self.context.run(|| {
            let start = Instant::now();
            let ctx = &self.context;
            let d = basis.len();
            let indices: Vec<_> = (0..self.pool.len())
                .filter(|&i| self.pool_screenable[i])
                .collect();
            let n = indices.len();
            let memory = ctx.reserve(
                mandacaru_math::product(&[count, n.max(1), 16])?
                    .checked_add(mandacaru_math::product(&[count, 128])?)
                    .ok_or(Error::Overflow)?,
            )?;
            let mut states = stack::<T>(ctx, count, d)?;
            let mut energies = Vec::new();
            let mut parameters = Vec::new();
            let mut success = Vec::new();
            let mut messages = Vec::new();
            let mut evaluations = 0;
            let reference = self.evaluate(&[], &[], true)?.energy;
            let mut random = seed;
            for level in 0..count {
                let mut best: Option<(optimizer::Outcome<T>, Buffer<Complex<T>>)> = None;
                let previous_states = &states.as_slice()[..level * d];
                let optimize_ansatz = |indices: &[usize], initial: &[T], trotter: bool| {
                    optimizer::minimize_deferred_from(
                        ctx,
                        initial,
                        &options.optimizer,
                        None,
                        |theta| {
                            let sequence = self.sequence(indices, theta)?;
                            let data = evolution::state_from::<T>(
                                ctx,
                                basis,
                                &sequence.operators,
                                &sequence.parameters,
                                trotter || self.hva.is_some(),
                                true,
                                None,
                            )?;
                            let psi = &data.as_slice()[..d];
                            let mut action = ctx.allocate::<Complex<T>>(d)?;
                            self.hamiltonian
                                .apply_into(basis, psi, action.as_mut_slice());
                            for previous in previous_states.chunks_exact(d) {
                                let overlap = inner(previous, psi);
                                for (h, s) in action.as_mut_slice().iter_mut().zip(previous) {
                                    *h += overlap * beta * *s;
                                }
                            }
                            let energy = inner(psi, action.as_slice()).re;
                            let links: Vec<(usize, T)> = sequence.links;
                            let n_params = initial.len();
                            Ok(optimizer::Probe::deferred(energy, move || {
                                let mut gradient = vec![T::ZERO; n_params];
                                for (i, (logical, weight)) in links.iter().enumerate() {
                                    gradient[*logical] += *weight
                                        * two
                                        * inner(
                                            &data.as_slice()[(i + 1) * d..(i + 2) * d],
                                            action.as_slice(),
                                        )
                                        .re;
                                }
                                Ok(gradient)
                            }))
                        },
                    )
                };
                for restart in 0..restarts {
                    // A random angle in `[-pi, pi)` from the integer generator: the 53 high bits
                    // make a number of `[0, 1)` that every precision rounds once.
                    let next_rand = |rng: &mut u64| -> T {
                        *rng = rng.wrapping_add(0x9e3779b97f4a7c15);
                        let mut z = *rng;
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                        z ^= z >> 31;
                        let unit = T::constant((z >> 11) as f64 / (1u64 << 53) as f64);
                        T::constant(2. * std::f64::consts::PI) * (unit - T::constant(0.5))
                    };
                    let (out, state) = if options.adapt {
                        let mut adapt_indices = Vec::new();
                        let mut adapt_params = Vec::new();
                        let mut eval_history = Vec::new();
                        let mut total_steps = 0usize;
                        if restart > 0 && n > 0 {
                            // The pool position is an integer: the angle's fraction of a half
                            // turn picks it (`report` reads that fraction as the index it is).
                            let pick = ((next_rand(&mut random).mag()
                                / T::constant(std::f64::consts::PI))
                                * T::constant(n as f64))
                            .report() as usize
                                % n;
                            adapt_indices.push(indices[pick]);
                            adapt_params.push(T::constant(0.1) * next_rand(&mut random));
                        }
                        let mut prev_energy: Option<T> = None;
                        let mut converged = false;
                        let mut msg = "growth budget exhausted".to_owned();
                        let mut final_energy;
                        let mut final_state;
                        loop {
                            let psi = self.prepare_buffer(&adapt_indices, &adapt_params, true)?;
                            let mut action = ctx.allocate::<Complex<T>>(d)?;
                            self.hamiltonian.apply_into(
                                basis,
                                psi.as_slice(),
                                action.as_mut_slice(),
                            );
                            for previous in previous_states.chunks_exact(d) {
                                let overlap = inner(previous, psi.as_slice());
                                for (h, s) in action.as_mut_slice().iter_mut().zip(previous) {
                                    *h += overlap * beta * *s;
                                }
                            }
                            final_energy = inner(psi.as_slice(), action.as_slice()).re;
                            final_state = psi;
                            if let Some(pe) = prev_energy {
                                if energy_threshold
                                    .is_some_and(|tol| (pe - final_energy).mag() < tol)
                                {
                                    converged = true;
                                    msg = "energy tolerance reached".to_owned();
                                    break;
                                }
                            }
                            let grads = self.pool_gradients_with_slice(
                                basis,
                                final_state.as_slice(),
                                action.as_slice(),
                            )?;
                            let best_op = indices
                                .iter()
                                .copied()
                                .max_by(|&a, &b| grads[a].mag().total_order(grads[b].mag()));
                            let max_grad = best_op.map_or(T::ZERO, |op| grads[op].mag());
                            if gradient_threshold.is_some_and(|tol| max_grad < tol)
                                || best_op.is_none()
                            {
                                converged = true;
                                msg = "gradient tolerance reached".to_owned();
                                break;
                            }
                            if adapt_indices.len() >= options.max_growth {
                                break;
                            }
                            if let Some(op) = best_op {
                                adapt_indices.push(op);
                                adapt_params.push(T::ZERO);
                            }
                            prev_energy = Some(final_energy);
                            let outcome = optimize_ansatz(&adapt_indices, &adapt_params, true)?;
                            eval_history.extend(outcome.history);
                            total_steps += outcome.steps;
                            adapt_params = outcome.parameters;
                        }
                        let out = optimizer::Outcome {
                            parameters: adapt_params,
                            energy: final_energy,
                            steps: total_steps,
                            history: eval_history,
                            hessian: None,
                            success: converged,
                            message: msg,
                            interrupted: None,
                        };
                        (out, final_state)
                    } else {
                        let initial: Vec<_> = (0..n)
                            .map(|_| {
                                if level == 0 && restart == 0 {
                                    T::ZERO
                                } else {
                                    next_rand(&mut random)
                                }
                            })
                            .collect();
                        let out = optimize_ansatz(&indices, &initial, options.trotter)?;
                        let state =
                            self.prepare_buffer(&indices, &out.parameters, options.trotter)?;
                        (out, state)
                    };
                    evaluations += out.history.len();
                    if best.as_ref().is_none_or(|(b, _)| out.energy < b.energy) {
                        best = Some((out, state));
                    }
                }
                let (out, state) = best.ok_or_else(|| {
                    Error::Invalid("deflation requires at least one restart".into())
                })?;
                let mut action = ctx.allocate::<Complex<T>>(d)?;
                self.hamiltonian
                    .apply_into(basis, state.as_slice(), action.as_mut_slice());
                energies.push(inner(state.as_slice(), action.as_slice()).re);
                parameters.push(out.parameters);
                success.push(out.success);
                messages.push(out.message);
                states.as_mut_slice()[level * d..(level + 1) * d].copy_from_slice(state.as_slice());
            }
            let mut order: Vec<_> = (0..count).collect();
            order.sort_by(|&i, &j| energies[i].total_order(energies[j]));
            let mut sorted = stack::<T>(ctx, count, d)?;
            for (i, &j) in order.iter().enumerate() {
                sorted.as_mut_slice()[i * d..(i + 1) * d]
                    .copy_from_slice(&states.as_slice()[j * d..(j + 1) * d]);
            }
            Ok(Levels {
                energies: order.iter().map(|&j| energies[j]).collect(),
                parameters: order.iter().map(|&j| parameters[j].clone()).collect(),
                success: order.iter().map(|&j| success[j]).collect(),
                messages: order.iter().map(|&j| messages[j].clone()).collect(),
                states: State::new(sorted),
                evaluations,
                reference,
                elapsed_seconds: start.elapsed().as_secs_f64(),
                _memory: memory,
            })
        })
    }
}
