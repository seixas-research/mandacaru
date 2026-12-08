use super::{
    invalid, CapturedPoint, CapturedScreen, Operator, QuantumProblem, Scalar, State,
    RESTRICTED_SUPPORT,
};
use crate::{evolution, optimizer, parallel};
use mandacaru_algebra::{amplitude, Basis};
use mandacaru_math::{Buffer, Result};
use num_complex::Complex;

impl<T: Scalar> QuantumProblem<T> {
    pub fn evaluate(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
    ) -> Result<evolution::Evaluation<T>> {
        self.evaluate_with_mode(indices, parameters, trotter, true)
    }
    /// Like [`Self::evaluate`], letting the caller enable or disable sparse forward/tangent kernels.
    pub fn evaluate_with_mode(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        sparse_kernels: bool,
    ) -> Result<evolution::Evaluation<T>> {
        self.evaluate_seeded(indices, parameters, trotter, None, sparse_kernels)
    }
    /// Evaluates energy and parameter gradients starting from an arbitrary state `initial`.
    pub fn evaluate_from_state(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        initial: &[Complex<T>],
    ) -> Result<evolution::Evaluation<T>> {
        self.evaluate_seeded(indices, parameters, trotter, Some(initial), true)
    }
    fn evaluate_seeded(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        initial: Option<&[Complex<T>]>,
        sparse_kernels: bool,
    ) -> Result<evolution::Evaluation<T>> {
        let basis = self.register("a state-vector energy evaluation")?;
        if let Some(hva) = &self.hva {
            let expanded = hva.expand(&self.pool, indices, parameters)?;
            let mut out = evolution::evaluate_from_with_mode::<T>(
                &self.context,
                basis,
                &self.hamiltonian,
                self.dense.as_ref().map(|d| d.as_slice()),
                self.sparse.as_ref(),
                &expanded.operators,
                &expanded.parameters,
                true,
                initial,
                sparse_kernels,
            )?;
            let mut gradient = vec![T::ZERO; parameters.len()];
            for (g, (i, w)) in out.gradient.iter().zip(expanded.links) {
                gradient[i] += w * *g;
            }
            out.gradient = gradient;
            return Ok(out);
        }
        let ops = self.product_operators(indices)?;
        evolution::evaluate_from_with_mode::<T>(
            &self.context,
            basis,
            &self.hamiltonian,
            self.dense.as_ref().map(|d| d.as_slice()),
            self.sparse.as_ref(),
            &ops,
            parameters,
            trotter,
            initial,
            sparse_kernels,
        )
    }
    /// The energy at `parameters` with the gradient deferred: what an optimizer's line search
    /// needs to test a trial point. The gradient is computed from the state this call prepared,
    /// by the code [`QuantumProblem::evaluate`] runs, so the energy and the gradient are its bits;
    /// a point whose gradient is never read costs the forward half only. A summed (non-product)
    /// ansatz keeps its derivative rows in the forward pass, so it defers only the final
    /// contractions; an HVA ansatz, whose gradient is folded onto its shared angles, is evaluated
    /// in full.
    pub fn probe<'p>(
        &'p self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
    ) -> Result<optimizer::Probe<'p, T>> {
        self.probe_with_mode(indices, parameters, trotter, true)
    }
    /// Like [`Self::probe`], letting the caller enable or disable sparse forward/tangent kernels.
    pub fn probe_with_mode<'p>(
        &'p self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        sparse_kernels: bool,
    ) -> Result<optimizer::Probe<'p, T>> {
        self.probe_with(indices, parameters, trotter, None, sparse_kernels)
    }
    /// Like [`Self::probe_with_mode`], capturing `(parameters, energy, gradient, state,
    /// centered_hpsi)` whenever the optimizer accepts a point and evaluates its gradient.
    pub(crate) fn probe_capturing<'p>(
        &'p self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        capture: CapturedScreen<T>,
        sparse_kernels: bool,
    ) -> Result<optimizer::Probe<'p, T>> {
        self.probe_with(indices, parameters, trotter, Some(capture), sparse_kernels)
    }
    fn probe_with<'p>(
        &'p self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
        capture: Option<CapturedScreen<T>>,
        sparse_kernels: bool,
    ) -> Result<optimizer::Probe<'p, T>> {
        if self.hva.is_some() {
            let full = self.evaluate_seeded(indices, parameters, trotter, None, sparse_kernels)?;
            if let Some(slot) = capture {
                let gradient = full.gradient.clone();
                *slot.borrow_mut() = Some(CapturedPoint {
                    parameters: parameters.to_vec(),
                    energy: full.energy,
                    gradient: gradient.clone(),
                    state: full.state,
                    centered_hpsi: None,
                });
                return Ok(optimizer::Probe::ready(full.energy, gradient));
            }
            return Ok(optimizer::Probe::ready(full.energy, full.gradient));
        }
        let basis = self.register("a state-vector energy evaluation")?;
        let ops = self.product_operators(indices)?;
        let theta = parameters.to_vec();
        let context = &self.context;
        let forward = evolution::forward_from_with_mode::<T>(
            context,
            basis,
            &self.hamiltonian,
            self.dense.as_ref().map(|d| d.as_slice()),
            self.sparse.as_ref(),
            &ops,
            &theta,
            trotter,
            None,
            sparse_kernels,
        )?;
        let energy = forward.energy();
        Ok(optimizer::Probe::deferred(energy, move || {
            if let Some(slot) = capture {
                let (eval, hpsi) =
                    forward.finish_with_hpsi(context, basis, &ops, &theta, trotter)?;
                let gradient = eval.gradient.clone();
                *slot.borrow_mut() = Some(CapturedPoint {
                    parameters: theta,
                    energy: eval.energy,
                    gradient: gradient.clone(),
                    state: eval.state,
                    centered_hpsi: hpsi,
                });
                return Ok(gradient);
            }
            Ok(forward
                .finish(context, basis, &ops, &theta, trotter)?
                .gradient)
        }))
    }
    /// The pool generators of `indices`, in order.
    pub(crate) fn product_operators(&self, indices: &[usize]) -> Result<Vec<&Operator<T>>> {
        indices
            .iter()
            .map(|&i| {
                self.pool
                    .get(i)
                    .map(|g| &g.operator)
                    .ok_or_else(|| invalid("generator index exceeds pool"))
            })
            .collect()
    }
    pub fn prepare_state(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
    ) -> Result<State<T>> {
        Ok(State::new(
            self.prepare_buffer(indices, parameters, trotter)?,
        ))
    }
    pub(crate) fn prepare_buffer(
        &self,
        indices: &[usize],
        parameters: &[T],
        trotter: bool,
    ) -> Result<Buffer<Complex<T>>> {
        let basis = self.register("prepare_state")?;
        let expanded = self.sequence(indices, parameters)?;
        evolution::state_from::<T>(
            &self.context,
            basis,
            &expanded.operators,
            &expanded.parameters,
            trotter || self.hva.is_some(),
            false,
            None,
        )
    }
    /// `2 Re <H psi | G_i psi>` for every pool generator (the Hamiltonian
    /// without its identity term when `centered`). Every row and sum is in the precision of the
    /// problem.
    pub fn pool_gradients(&self, state: &State<T>, centered: bool) -> Result<Vec<T>> {
        self.pool_gradients_for(state, centered, &self.hamiltonian)
    }
    /// Like [`Self::pool_gradients`], evaluated against an explicit Pauli `hamiltonian` (for
    /// example, a top-term surrogate operator used during proposal screening).
    pub fn pool_gradients_for(
        &self,
        state: &State<T>,
        centered: bool,
        hamiltonian: &Operator<T>,
    ) -> Result<Vec<T>> {
        self.pool_gradients_of(hamiltonian, state.as_slice(), centered)
    }
    /// Exact diagonal second-order curvature `<psi | [[H, G_i], G_i] | psi>` (= `d^2 E / d theta_i^2 |_{0}`)
    /// for every generator `G_i` in the pool on `state`.
    pub fn pool_curvatures(&self, state: &State<T>) -> Result<Vec<T>> {
        self.pool_curvatures_of(state.as_slice())
    }
    /// Like [`Self::pool_gradients`] with `centered = true`, reusing a precomputed `(H - I) psi`
    /// buffer (such as the one retained from [`evolution::Forward::finish_with_hpsi`]).
    pub(crate) fn pool_gradients_with_centered_hpsi(
        &self,
        state: &State<T>,
        hpsi: &[Complex<T>],
    ) -> Result<Vec<T>> {
        let basis = self.register("pool gradients on a local state")?;
        self.pool_gradients_with_slice(basis, state.as_slice(), hpsi)
    }
    pub fn pool_curvatures_of(&self, state: &[Complex<T>]) -> Result<Vec<T>> {
        let ctx = &self.context;
        let basis = self.register("pool curvatures on a local state")?;
        let d = basis.len();
        if state.len() != d || !amplitude::finite(state) {
            return Err(invalid("state must be finite and match the operator basis"));
        }
        let one = Complex::new(T::ONE, T::ZERO);
        let mut hpsi = ctx.allocate::<Complex<T>>(d)?;
        self.hamiltonian
            .add_centered_into(basis, state, one, hpsi.as_mut_slice());
        let hpsi_slice = hpsi.as_slice();
        let work = self
            .pool
            .len()
            .saturating_mul(d)
            .saturating_mul(self.hamiltonian.terms.len().max(1));
        let threads = parallel::threads_for(ctx, work, self.pool.len());
        let mut lanes = (0..threads)
            .map(|_| {
                Ok((
                    ctx.allocate::<Complex<T>>(d)?,
                    ctx.allocate::<Complex<T>>(d)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut out = vec![T::ZERO; self.pool.len()];
        parallel::parallel_tasks(ctx, &mut out, &mut lanes, |first, values, (g_buf, work)| {
            let g_slice = g_buf.as_mut_slice();
            let w_slice = work.as_mut_slice();
            for (k, value) in values.iter_mut().enumerate() {
                let op = &self.pool[first + k].operator;
                op.apply_into(basis, state, g_slice);
                w_slice.fill(Complex::default());
                self.hamiltonian
                    .add_centered_into(basis, g_slice, one, w_slice);
                let ghg = amplitude::inner(g_slice, w_slice).re;
                op.apply_into(basis, g_slice, w_slice);
                let hgg = amplitude::inner(hpsi_slice, w_slice).re;
                *value = T::constant(2.) * (ghg + hgg);
            }
        });
        Ok(out)
    }
    fn pool_gradients_of(
        &self,
        hamiltonian: &Operator<T>,
        state: &[Complex<T>],
        centered: bool,
    ) -> Result<Vec<T>> {
        let ctx = &self.context;
        let basis = self.register("pool gradients on a local state")?;
        let d = basis.len();
        let one = Complex::new(T::ONE, T::ZERO);
        let mut buf = ctx.allocate::<Complex<T>>(d)?;
        if centered {
            hamiltonian.add_centered_into(basis, state, one, buf.as_mut_slice())
        } else {
            hamiltonian.add_into(basis, state, one, buf.as_mut_slice())
        }
        self.pool_gradients_with_slice(basis, state, buf.as_slice())
    }
    pub(crate) fn pool_gradients_with_slice(
        &self,
        basis: &Basis,
        state: &[Complex<T>],
        hpsi: &[Complex<T>],
    ) -> Result<Vec<T>> {
        let ctx = &self.context;
        let d = basis.len();
        if state.len() != d || hpsi.len() != d || !amplitude::finite(state) {
            return Err(invalid("state must be finite and match the operator basis"));
        }
        // A sparse state restricts each generator's work to the rows it can write. The route is
        // chosen once from the data (the support of the state and the finiteness of `H psi`),
        // never from the thread count, and gives the dense bits: see `Operator::apply_support_into`
        // and `amplitude::inner_rows`. A non-finite `H psi` would turn a skipped `0 * inf`
        // into a NaN the dense dot has, so it takes the dense route.
        let zero = Complex::<T>::default();
        let nonzero = state.iter().filter(|a| **a != zero).count();
        let restricted = nonzero.saturating_mul(RESTRICTED_SUPPORT) < d && amplitude::finite(hpsi);
        let _support_bytes = ctx.reserve(if restricted {
            nonzero.saturating_mul(size_of::<usize>())
        } else {
            0
        })?;
        let support = restricted.then(|| {
            state
                .iter()
                .enumerate()
                .filter(|(_, a)| **a != zero)
                .map(|(row, _)| row)
                .collect::<Vec<_>>()
        });
        let support = support.as_deref();
        // Every generator is independent: the pool splits across threads, each with its own row
        // (clean, `+0` throughout, between generators on the restricted route) and its own list
        // of the rows a generator wrote.
        let work = match support {
            Some(support) => self
                .pool
                .len()
                .saturating_mul(support.len())
                .saturating_mul(16),
            None => self.pool.len().saturating_mul(d),
        };
        let threads = parallel::threads_for(ctx, work, self.pool.len());
        // The rows written are fewer than an eighth of the basis (`apply_support_into` refuses
        // otherwise), each an eight-byte index, and a growing list may hold twice that.
        let _written_bytes = ctx.reserve(match support {
            Some(_) => threads.saturating_mul(d).saturating_mul(2),
            None => 0,
        })?;
        let mut lanes = (0..threads)
            .map(|_| Ok((ctx.allocate::<Complex<T>>(d)?, Vec::<usize>::new())))
            .collect::<Result<Vec<_>>>()?;
        let mut out = vec![T::ZERO; self.pool.len()];
        let two = T::constant(2.);
        parallel::parallel_tasks(
            ctx,
            &mut out,
            &mut lanes,
            |first, values, (action, written)| {
                let action = action.as_mut_slice();
                for (k, value) in values.iter_mut().enumerate() {
                    let operator = &self.pool[first + k].operator;
                    let restricted = support.is_some_and(|support| {
                        operator.apply_support_into(basis, state, support, action, written)
                    });
                    if restricted {
                        *value = two * amplitude::inner_rows(hpsi, action, written).re;
                        for &row in written.iter() {
                            action[row] = zero;
                        }
                    } else {
                        operator.apply_into(basis, state, action);
                        *value = two * amplitude::inner(hpsi, action).re;
                        if support.is_some() {
                            action.fill(zero);
                        }
                    }
                }
            },
        );
        Ok(out)
    }
    pub fn sequence<'a>(
        &'a self,
        indices: &[usize],
        parameters: &[T],
    ) -> Result<crate::hva::Expanded<'a, T>> {
        if let Some(hva) = &self.hva {
            return hva.expand(&self.pool, indices, parameters);
        }
        if indices.len() != parameters.len() {
            return Err(invalid("generator indices must match parameters"));
        }
        let operators = indices
            .iter()
            .map(|&i| {
                self.pool
                    .get(i)
                    .map(|g| &g.operator)
                    .ok_or_else(|| invalid("generator index exceeds pool"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(crate::hva::Expanded {
            operators,
            parameters: parameters.to_vec(),
            links: (0..parameters.len()).map(|i| (i, T::ONE)).collect(),
        })
    }
}
