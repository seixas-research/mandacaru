//! The simulator's state vector split across the ranks of a group.
//!
//! A problem on a `2^n` register is calculated by `p` ranks, each holding one contiguous slice of
//! `2^n / p` amplitudes ([`SharedState`], a type that is not a whole state: it has no length of
//! `2^n`, no conversion to one, and a rank cannot read an amplitude another rank holds). The rank
//! counts are the powers of two up to `2^n`, so the top bits of a row name its rank and the
//! partner of row `r` under a flip mask `x`, row `r ^ x`, lives on the one rank `rank ^ (x >> k)`
//! (`k` the bits below the rank bits), or on the same rank when `x` has no rank bits.
//!
//! # What is communicated
//!
//! - A rotation by an excitation generator `G` (one flip mask `x`) needs the old amplitudes at the
//!   partners: nothing when `x` has no rank bits, else one exchange of whole slices with one rank,
//!   `16 * 2^n / p` bytes each way. Rotations are the bulk of a state preparation and of an adjoint
//!   sweep, and a mask confined to the low qubits costs nothing.
//! - The action of the Hamiltonian or of a pool generator is the algebra's
//!   [`mandacaru_algebra::Operator::apply_slice`]: a gather exchanges once per flip mask, a
//!   scatter of one mask once, a scatter of several masks hands each slice to every rank in turn.
//! - Every sum over rows (norm, energy, overlap, pool gradient) is an ordered fold: the
//!   accumulator passes from rank to rank, `p` hops of a few numbers. A pool screening carries all
//!   the generators of a batch in one pass.
//!
//! # What is the same as one process
//!
//! The kernels are the single-process ones over a slice and call the same row formulas, the
//! gates between a gather and a scatter, and between a plain and a block-wise overlap, are read
//! from the whole register's rows and nonzero count, and the sums are the ordered folds above, so
//! the state, the energy, the gradient and the pool screening of a rank are bit for bit those of
//! one process at any rank count (the `shared_state_bits` tests prove it for solves and
//! evaluations at 1 to 32 ranks, the `shared_state_actions` tests for each route of an operator's
//! action, the gather included: an ansatz state stays in its particle sector, a share of the
//! register that falls with its width, so a molecule's solve seldom takes the gather and only a
//! direct drive proves it).
//!
//! The one-process route has a second family of kernels, the sparse forward and the sparse
//! tangent gradient, from 1024 rows on (`SolveOptions::sparse_kernels`). They add in another
//! order, so they are not what a slice computes: the slices run the dense kernels, equal to a
//! one-process run with `sparse_kernels` off, and a solve of 1024 rows or more with the option
//! on is refused by name.
//!
//! # What is not distributed
//!
//! Shots, devices, subspace search and deflation have no entry here: this type is the state-vector
//! simulator's alone. What reaches it and is not distributed raises, before the first collective
//! and from data every rank holds alike: a sector or symmetry basis (a partner row could be on
//! any rank and would need the whole table of determinants), a dense or sparse
//! Hamiltonian matrix, a generator that is not a single-mask excitation, HVA, and the solver's
//! non-product ansatz, TETRIS, pruning, checkpoints, a seeded Hessian, a continued growth, the
//! sequential sweep and the sparse kernels at 1024 rows or more. A rank count that is not a power
//! of two, or exceeds the rows, raises.
//!
//! # Memory
//!
//! A rank holds the state slice, `(H - I) psi`, one partner buffer, and during a gradient the two
//! adjoint rows and a second partner buffer: a few multiples of `16 * 2^n / p` bytes, no object of
//! `2^n`. Build the problem register-free ([`crate::solver::Space::Pauli`]) so that no whole
//! basis table is held beside the slices: a problem that holds the register's basis carries
//! `8 * 2^n` bytes of kets on every rank that nothing here reads.
mod peers;
mod solve;

pub use peers::RankPeers;
pub use solve::SharedSolve;

use crate::{evolution, optimizer, solver::QuantumProblem};
use mandacaru_algebra::{
    slices::{fetch_partners, Slice},
    Operator, Scalar,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{Buffer, Context, Error, Result};
use num_complex::Complex;
use std::ops::Range;

/// The most pool generators one pass of the accumulator screens.
const SCREEN_BATCH: usize = 16;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// One rank's slice of a state: the amplitudes of its rows, and nothing of the others'.
#[derive(Debug)]
pub struct SharedState<T: Scalar = f64> {
    slice: Slice,
    amplitudes: Buffer<Complex<T>>,
}

impl<T: Scalar> SharedState<T> {
    /// The slice of the register this state holds.
    pub fn slice(&self) -> Slice {
        self.slice
    }
    /// The rows of the whole register this rank holds.
    pub fn rows(&self) -> Range<usize> {
        self.slice.range()
    }
    /// The amplitudes of those rows, in row order.
    pub fn amplitudes(&self) -> &[Complex<T>] {
        self.amplitudes.as_slice()
    }
}

/// The prepared state and `(H - I) psi` of a point, with the energy: the forward half of an
/// evaluation ([`SharedProblem::forward`]).
pub struct SharedForward<T: Scalar = f64> {
    state: SharedState<T>,
    hpsi: Buffer<Complex<T>>,
    normalization: T,
    energy: Complex<T>,
    identity: Complex<T>,
}

impl<T: Scalar> SharedForward<T> {
    /// The energy, with the Hamiltonian's identity term.
    pub fn energy(&self) -> T {
        self.energy.re + self.identity.re
    }
    /// The state slice.
    pub fn state(&self) -> &SharedState<T> {
        &self.state
    }
    /// This rank's rows of `(H - I) psi`.
    pub fn centered_hpsi(&self) -> &[Complex<T>] {
        self.hpsi.as_slice()
    }
}

/// The energy, the gradient and the state of a point, as [`SharedProblem::evaluate`] returns them.
pub struct SharedEvaluation<T: Scalar = f64> {
    pub energy: T,
    pub gradient: Vec<T>,
    pub state: SharedState<T>,
    /// This rank's rows of `(H - I) psi`.
    pub centered_hpsi: Buffer<Complex<T>>,
}

/// A problem calculated by the ranks of a group, each on its slice of the register.
///
/// Every method is a collective: every rank of the group calls it, in the same order, with the
/// same indices and parameters. Each rank builds the problem itself, on its own context.
pub struct SharedProblem<'p, 'r, T: Scalar = f64> {
    problem: &'p QuantumProblem<T>,
    ranks: Ranks<'r>,
    slice: Slice,
}

impl<'p, 'r, T: Scalar> SharedProblem<'p, 'r, T> {
    /// The problem on the slices of `ranks`, or the refusal that names what a state split across
    /// ranks does not hold. One process (`Ranks::whole()`) is a group of one slice that is the
    /// whole register.
    pub fn new(problem: &'p QuantumProblem<T>, ranks: Ranks<'r>) -> Result<Self> {
        if problem.basis.as_ref().is_some_and(|b| !b.is_register())
            || problem.symmetry_sector.is_some()
        {
            return Err(invalid(
                "a state split across ranks is a slice of the whole 2^n register: a particle or \
                 symmetry sector is not distributed (the partner of a determinant of a sector can \
                 be on any rank and would need the whole table of determinants); build the \
                 problem on the whole register",
            ));
        }
        if problem.dense.is_some() || problem.sparse.is_some() {
            return Err(invalid(
                "a dense or sparse Hamiltonian matrix is a whole-register object: it is not \
                 distributed",
            ));
        }
        if problem.hva.is_some() {
            return Err(invalid(
                "the Hamiltonian variational ansatz is not distributed: its angles fold onto \
                 shared parameters through a whole-state evaluation",
            ));
        }
        let slice = Slice::new(problem.n_qubits(), ranks.size(), ranks.rank())?;
        Ok(Self {
            problem,
            ranks,
            slice,
        })
    }

    /// The slice this rank holds.
    pub fn slice(&self) -> Slice {
        self.slice
    }

    /// The context this rank's slices and scratch are charged to: the rank's own.
    fn ctx(&self) -> &Context {
        self.ranks.context().unwrap_or(&self.problem.context)
    }

    /// The generators of `indices` and, for each, the rotation of `theta` (its flip mask and the
    /// two coefficients of `1 + linear G + quadratic G^2`), after the checks every route runs.
    /// The refusals here depend on the problem and the arguments alone.
    fn rotations(
        &self,
        indices: &[usize],
        theta: &[T],
    ) -> Result<(Vec<&'p Operator<T>>, Vec<(u64, T, T)>)> {
        let ops = self.problem.product_operators(indices)?;
        if ops.len() != theta.len()
            || theta.iter().any(|t| !t.is_finite_value())
            || ops
                .iter()
                .any(|g| g.n != self.slice.qubits() || !g.is_antihermitian())
        {
            return Err(invalid(
                "finite parameters must match anti-Hermitian generators",
            ));
        }
        let rotations = indices
            .iter()
            .zip(&ops)
            .zip(theta)
            .map(|((&i, g), &t)| {
                evolution::pair_rotation(g, t)?.ok_or_else(|| {
                    invalid(format!(
                        "generator {} is not a single-mask excitation with a certified rotation \
                         frequency: a state split across ranks rotates by those only",
                        self.problem.pool[i].label
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((ops, rotations))
    }

    /// The state of the product ansatz `exp(theta_k G_k) ... exp(theta_0 G_0)` on the reference
    /// determinant: every rank holds its slice, bit for bit the rows of the one-process
    /// `prepare_state` of the same ansatz.
    pub fn prepare(&self, indices: &[usize], theta: &[T]) -> Result<SharedState<T>> {
        let (ops, rotations) = self.rotations(indices, theta)?;
        let ctx = self.ctx();
        let slice = self.slice;
        let mut amplitudes = ctx.allocate::<Complex<T>>(slice.len())?;
        let reference = self.problem.register_reference() as usize;
        if slice.range().contains(&reference) {
            amplitudes.as_mut_slice()[reference - slice.first()] = Complex::new(T::ONE, T::ZERO);
        }
        let mut partner = ctx.allocate::<Complex<T>>(slice.len())?;
        let mut peers = RankPeers::new(&self.ranks);
        for (g, &(x, linear, quadratic)) in ops.iter().zip(&rotations) {
            fetch_partners(
                slice,
                x,
                amplitudes.as_slice(),
                partner.as_mut_slice(),
                &mut peers,
            )?;
            g.rotate_slice(
                slice,
                x,
                (linear, quadratic),
                amplitudes.as_mut_slice(),
                partner.as_slice(),
            );
        }
        let norm = peers::norm(&self.ranks, amplitudes.as_slice())?;
        if (norm - T::ONE).mag() > T::norm_tolerance(ops.len()) {
            return Err(Error::Kernel(
                "exponential action lost state normalization".into(),
            ));
        }
        Ok(SharedState { slice, amplitudes })
    }

    /// The forward half of an evaluation: the state, `(H - I) psi` and the energy.
    pub fn forward(&self, indices: &[usize], theta: &[T]) -> Result<SharedForward<T>> {
        let state = self.prepare(indices, theta)?;
        let h = &self.problem.hamiltonian;
        let identity = h.identity();
        let ctx = self.ctx();
        let psi = state.amplitudes();
        let normalization = peers::inner(&self.ranks, psi, psi)?.re;
        let mut hpsi = ctx.allocate::<Complex<T>>(self.slice.len())?;
        let mut scratch = ctx.allocate::<Complex<T>>(self.slice.len())?;
        h.apply_slice(
            true,
            self.slice,
            psi,
            scratch.as_mut_slice(),
            &mut RankPeers::new(&self.ranks),
            hpsi.as_mut_slice(),
        )?;
        let expect = peers::inner(&self.ranks, psi, hpsi.as_slice())?;
        let energy = expect / normalization;
        if !energy.re.is_finite_value() || (energy.im + identity.im).mag() > T::HERMITIAN_TOLERANCE
        {
            return Err(Error::Kernel("invalid Hermitian expectation value".into()));
        }
        Ok(SharedForward {
            state,
            hpsi,
            normalization,
            energy,
            identity,
        })
    }

    /// The gradient of the forward half's point `(indices, theta)`: the adjoint sweep over the
    /// slices, which unwinds the state and the energy adjoint one generator at a time.
    pub fn finish(
        &self,
        forward: SharedForward<T>,
        indices: &[usize],
        theta: &[T],
    ) -> Result<SharedEvaluation<T>> {
        let (ops, _) = self.rotations(indices, theta)?;
        let slice = self.slice;
        let ctx = self.ctx();
        let SharedForward {
            state,
            hpsi,
            normalization,
            energy,
            identity,
        } = forward;
        let m = slice.len();
        let mut psi = ctx.allocate::<Complex<T>>(m)?;
        psi.as_mut_slice().copy_from_slice(state.amplitudes());
        let mut lambda = ctx.allocate::<Complex<T>>(m)?;
        // Removing E |psi> leaves the real gradient unchanged and avoids the cancellation of a
        // large constant shift in the Hamiltonian.
        for ((out, &h), &p) in lambda
            .as_mut_slice()
            .iter_mut()
            .zip(hpsi.as_slice())
            .zip(psi.as_slice())
        {
            *out = h - p * energy.re;
        }
        let mut psi_partner = ctx.allocate::<Complex<T>>(m)?;
        let mut lambda_partner = ctx.allocate::<Complex<T>>(m)?;
        let mut gradient = vec![T::ZERO; theta.len()];
        let mut peers = RankPeers::new(&self.ranks);
        for k in (0..theta.len()).rev() {
            let (x, linear, quadratic) = evolution::pair_rotation(ops[k], -theta[k])?
                .ok_or_else(|| invalid("a generator lost its rotation"))?;
            fetch_partners(
                slice,
                x,
                psi.as_slice(),
                psi_partner.as_mut_slice(),
                &mut peers,
            )?;
            let blocked = ops[k].blocked_overlap(slice.rows());
            let overlap = peers::overlap(&self.ranks, blocked, |add| {
                ops[k].overlap_slice(
                    slice,
                    x,
                    lambda.as_slice(),
                    psi_partner.as_slice(),
                    &mut *add,
                )
            })?;
            gradient[k] = T::constant(2.) * overlap.re / normalization;
            if k > 0 {
                fetch_partners(
                    slice,
                    x,
                    lambda.as_slice(),
                    lambda_partner.as_mut_slice(),
                    &mut peers,
                )?;
                ops[k].rotate_slice(
                    slice,
                    x,
                    (linear, quadratic),
                    psi.as_mut_slice(),
                    psi_partner.as_slice(),
                );
                ops[k].rotate_slice(
                    slice,
                    x,
                    (linear, quadratic),
                    lambda.as_mut_slice(),
                    lambda_partner.as_slice(),
                );
            }
        }
        if gradient.iter().any(|g| !g.is_finite_value()) {
            return Err(Error::Kernel("nonfinite energy derivative".into()));
        }
        Ok(SharedEvaluation {
            energy: energy.re + identity.re,
            gradient,
            state,
            centered_hpsi: hpsi,
        })
    }

    /// The energy, the gradient and the state of the point `(indices, theta)`.
    pub fn evaluate(&self, indices: &[usize], theta: &[T]) -> Result<SharedEvaluation<T>> {
        self.finish(self.forward(indices, theta)?, indices, theta)
    }

    /// The energy of a point with its gradient deferred, for an optimizer's line search: the
    /// gradient is computed, once and collectively, only if the optimizer reads it.
    pub fn probe(&self, indices: &[usize], theta: &[T]) -> Result<optimizer::Probe<'_, T>> {
        let forward = self.forward(indices, theta)?;
        let energy = forward.energy();
        let (indices, theta) = (indices.to_vec(), theta.to_vec());
        Ok(optimizer::Probe::deferred(energy, move || {
            Ok(self.finish(forward, &indices, &theta)?.gradient)
        }))
    }

    /// `2 Re <(H - I) psi | G_i psi>` for every pool generator `G_i`, on every rank: the pool
    /// gradients the growth of an ADAPT run screens by, equal to the one-process
    /// `pool_gradients(state, centered = true)` bit for bit. `hpsi` is this rank's rows of
    /// `(H - I) psi` ([`SharedForward::centered_hpsi`]).
    ///
    /// The generators are taken in batches (as many as a quarter of the rank's free budget holds
    /// slices of actions, at most 16, agreed by the ranks), each batch's actions formed on the
    /// slices and their `p` dot products carried in one pass of the ordered accumulator.
    pub fn pool_gradients(&self, state: &SharedState<T>, hpsi: &[Complex<T>]) -> Result<Vec<T>> {
        let slice = self.slice;
        if state.slice != slice || hpsi.len() != slice.len() {
            return Err(invalid(
                "the state and its (H - I) psi must be this rank's slices of this register",
            ));
        }
        let pool = &self.problem.pool;
        let ctx = self.ctx();
        let free = ctx.memory_limit().saturating_sub(ctx.memory_used());
        let per_action = slice
            .len()
            .saturating_mul(std::mem::size_of::<Complex<T>>())
            .max(1);
        let room = (free / 4 / per_action).clamp(1, SCREEN_BATCH);
        let batch = self.ranks.smallest(room.min(pool.len().max(1)))?;
        let mut actions = (0..batch)
            .map(|_| ctx.allocate::<Complex<T>>(slice.len()))
            .collect::<Result<Vec<_>>>()?;
        let mut scratch = ctx.allocate::<Complex<T>>(slice.len())?;
        let mut peers = RankPeers::new(&self.ranks);
        let mut gradients = Vec::with_capacity(pool.len());
        for chunk in pool.chunks(batch) {
            for (generator, action) in chunk.iter().zip(actions.iter_mut()) {
                generator.operator.apply_slice(
                    false,
                    slice,
                    state.amplitudes(),
                    scratch.as_mut_slice(),
                    &mut peers,
                    action.as_mut_slice(),
                )?;
            }
            let dots = peers::dots(&self.ranks, hpsi, &actions[..chunk.len()])?;
            gradients.extend(dots.iter().map(|d| T::constant(2.) * d.re));
        }
        Ok(gradients)
    }
}
