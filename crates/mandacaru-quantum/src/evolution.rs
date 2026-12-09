//! Matrix-free exponential actions and analytic derivatives. Product ansatz
//! energies use an adjoint sweep; the summed UCC exponential uses a
//! differentiated Taylor recurrence (Frechet action).
//!
//! Every kernel is generic over the real type `T` of the stored amplitudes (`Complex<T>`): a
//! complex128 or a complex64 state, and every number formed from it (generator sums, norms,
//! energies, gradients) is of that same type. There is no wide accumulator and no narrowing.
use super::amplitude::{finite, inner_rows, norm_squared, stack, Scalar, State};
use super::{parallel, Basis, Operator};
use mandacaru_math::{Buffer, Context, Error, Result};
use num_complex::Complex;
use rayon::prelude::*;

pub use super::amplitude::inner;

/// The complex number one.
fn one<T: Scalar>() -> Complex<T> {
    Complex::new(T::ONE, T::ZERO)
}

/// The larger of `value` and one, as `f64::max(value, 1.)` gives it (a NaN gives one).
fn at_least_one<T: Scalar>(value: T) -> T {
    if value > T::ONE {
        value
    } else {
        T::ONE
    }
}

/// Borrowed Hamiltonian representation (Pauli operator plus optional dense/sparse cache).
pub(crate) struct HamiltonianRef<'h, 'a, T: Scalar = f64> {
    pub h: &'h Operator<T>,
    pub dense: Option<&'a [Complex<T>]>,
    pub sparse: Option<&'a crate::sparse::SparseMatrix<T>>,
}
impl<T: Scalar> Clone for HamiltonianRef<'_, '_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Scalar> Copy for HamiltonianRef<'_, '_, T> {}

/// Borrowed ansatz evaluation configuration for state preparation and sweeps.
pub(crate) struct EvalConfig<'a, T: Scalar = f64> {
    pub trotter: bool,
    pub initial: Option<&'a [Complex<T>]>,
    pub start_row: usize,
    pub sparse_kernels: bool,
}
impl<T: Scalar> Clone for EvalConfig<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Scalar> Copy for EvalConfig<'_, T> {}

struct ProductScratch<'a, T: Scalar> {
    data: &'a mut Buffer<Complex<T>>,
    gathered: &'a mut Option<Buffer<Complex<T>>>,
    support: &'a mut Option<Vec<usize>>,
}

fn norm<T: Scalar>(a: &[Complex<T>]) -> T {
    norm_squared(a).root()
}
/// `out = G input`: the many-term sum accumulates in `out`.
fn apply_stored<T: Scalar>(
    generator: &Operator<T>,
    basis: &Basis,
    input: &[Complex<T>],
    out: &mut [Complex<T>],
) {
    out.fill(Complex::default());
    generator.add_into(basis, input, one(), out)
}

/// The closed-form rotation of a one-generator exponential, `exp(theta G) = 1 + linear G +
/// quadratic G^2`, as `(linear, quadratic)`, for a generator whose strings have the eigenvalue
/// spacing `frequency`.
fn rotation<T: Scalar>(frequency: T, theta: T) -> Result<(T, T)> {
    let angle = theta * frequency;
    if !angle.is_finite_value() {
        return Err(Error::Invalid("excitation rotation angle overflow".into()));
    }
    Ok((
        angle.sin() / frequency,
        T::constant(2.) * (T::constant(0.5) * angle).sin().powi(2) / frequency.powi(2),
    ))
}
/// The flip mask and rotation of a generator the closed form rotates in one pass over row pairs
/// (an excitation: one flip mask and several strings), or `None`.
pub(crate) fn pair_rotation<T: Scalar>(
    generator: &Operator<T>,
    theta: T,
) -> Result<Option<(u64, T, T)>> {
    let (Some(frequency), Some(x)) = (generator.rotation_frequency, generator.single_mask()) else {
        return Ok(None);
    };
    if generator.terms.len() <= 1 {
        return Ok(None);
    }
    let (linear, quadratic) = rotation(frequency, theta)?;
    Ok(Some((x, linear, quadratic)))
}

pub(super) fn exponential<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    (ops, theta): (&[&Operator<T>], &[T]),
    data: &mut [Complex<T>],
    rows: usize,
    directions: &[Option<usize>],
) -> Result<()> {
    let d = basis.len();
    if let [generator] = ops {
        if generator.terms.len() > 1 {
            if let Some(frequency) = generator.rotation_frequency {
                let (linear, quadratic) = rotation(frequency, theta[0])?;
                let mut first = ctx.allocate::<Complex<T>>(d)?;
                if let Some(x) = generator.single_mask() {
                    // An excitation: one pass over the pairs it connects.
                    for row in data.chunks_exact_mut(d).take(rows) {
                        generator.rotate_pairs(
                            basis,
                            x,
                            linear,
                            quadratic,
                            row,
                            first.as_mut_slice(),
                        );
                    }
                } else {
                    let mut second = ctx.allocate::<Complex<T>>(d)?;
                    for row in data.chunks_exact_mut(d).take(rows) {
                        apply_stored(generator, basis, row, first.as_mut_slice());
                        generator.apply_into(basis, first.as_slice(), second.as_mut_slice());
                        for ((value, &a), &b) in
                            row.iter_mut().zip(first.as_slice()).zip(second.as_slice())
                        {
                            *value += a * linear + b * quadratic;
                        }
                    }
                }
                if directions.iter().any(Option::is_some) {
                    apply_stored(generator, basis, &data[..d], first.as_mut_slice());
                    for (j, direction) in directions.iter().enumerate() {
                        if direction == &Some(0) {
                            for (value, &derivative) in data[(j + 1) * d..(j + 2) * d]
                                .iter_mut()
                                .zip(first.as_slice())
                            {
                                *value += derivative;
                            }
                        }
                    }
                }
                return Ok(());
            }
        }
    }
    if ops.len() == 1
        && ops[0].terms.len() == 1
        && ops[0].terms[0].coefficient.re == T::ZERO
        && ops[0].terms[0].coefficient.im != T::ZERO
    {
        let coefficient = ops[0].terms[0].coefficient.im;
        let angle = theta[0] * coefficient;
        if !angle.is_finite_value() {
            return Err(Error::Invalid("Pauli rotation angle overflow".into()));
        }
        let mut action = ctx.allocate::<Complex<T>>(d)?;
        let (sin, cos) = angle.sin_cos();
        for row in data.chunks_exact_mut(d).take(rows) {
            apply_stored(ops[0], basis, row, action.as_mut_slice());
            for (out, &applied) in row.iter_mut().zip(action.as_slice()) {
                *out = *out * cos + applied * (sin / coefficient);
            }
        }
        if directions.iter().any(Option::is_some) {
            apply_stored(ops[0], basis, &data[..d], action.as_mut_slice());
            for (j, direction) in directions.iter().enumerate() {
                if direction == &Some(0) {
                    for (out, &applied) in data[(j + 1) * d..(j + 2) * d]
                        .iter_mut()
                        .zip(action.as_slice())
                    {
                        *out += applied;
                    }
                }
            }
        }
        return Ok(());
    }
    let bound: T = ops
        .iter()
        .zip(theta)
        .map(|(g, t)| g.norm_bound() * t.mag())
        .fold(-T::ZERO, |sum, term| sum + term);
    if !bound.is_finite_value() || bound > T::constant(2048.) {
        return Err(Error::Invalid(
            "exponential action exceeds the scaling budget".into(),
        ));
    }
    // The least number of half-unit steps that covers `bound`, at least one.
    let half = T::constant(0.5);
    let mut steps = 1usize;
    let mut covered = half;
    while covered < bound {
        steps += 1;
        covered += half;
    }
    let scale = T::ONE / T::constant(steps as f64);
    let mut term = stack::<T>(ctx, rows, d)?;
    let mut next = stack::<T>(ctx, rows, d)?;
    // The rounding error of the running sum, kept where the precision asks for it.
    let mut lost = stack::<T>(ctx, if T::COMPENSATED_SERIES { rows } else { 0 }, d)?;
    for _ in 0..steps {
        term.as_mut_slice().copy_from_slice(data);
        let mut converged = false;
        for order in 1..=80 {
            for row in 0..rows {
                let source = &term.as_slice()[row * d..(row + 1) * d];
                let wide = &mut next.as_mut_slice()[row * d..(row + 1) * d];
                wide.fill(Complex::default());
                for (g, t) in ops.iter().zip(theta) {
                    g.add_into(basis, source, Complex::new(*t, T::ZERO), wide);
                }
                if row > 0 {
                    if let Some(g) = directions[row - 1] {
                        ops[g].add_into(basis, &term.as_slice()[..d], one(), wide);
                    }
                }
            }
            let factor = scale / T::constant(order as f64);
            if T::COMPENSATED_SERIES {
                for ((v, delta), lost) in data
                    .iter_mut()
                    .zip(next.as_mut_slice())
                    .zip(lost.as_mut_slice())
                {
                    *delta *= factor;
                    add_compensated(v, lost, *delta);
                }
            } else {
                for (v, delta) in data.iter_mut().zip(next.as_mut_slice()) {
                    *delta *= factor;
                    *v += *delta;
                }
            }
            if norm(next.as_slice()) < T::TAYLOR_STOP * at_least_one(norm(data)) {
                converged = true;
                break;
            }
            std::mem::swap(&mut term, &mut next);
        }
        if T::COMPENSATED_SERIES {
            for (v, lost) in data.iter_mut().zip(lost.as_mut_slice()) {
                *v += *lost;
                *lost = Complex::default();
            }
        }
        if !converged || !finite(data) {
            return Err(Error::Kernel(
                "matrix-free exponential failed to converge".into(),
            ));
        }
    }
    Ok(())
}
/// `sum += value`, the rounding error of the addition added to `lost` (Neumaier): the sum and
/// its error are read together as `sum + lost`.
fn add_compensated<T: Scalar>(sum: &mut Complex<T>, lost: &mut Complex<T>, value: Complex<T>) {
    fn part<T: Scalar>(sum: &mut T, lost: &mut T, value: T) {
        let total = *sum + value;
        *lost += if sum.mag() >= value.mag() {
            (*sum - total) + value
        } else {
            (value - total) + *sum
        };
        *sum = total;
    }
    part(&mut sum.re, &mut lost.re, value.re);
    part(&mut sum.im, &mut lost.im, value.im);
}

/// The ordered product `exp(theta_k G_k) ... exp(theta_0 G_0)` applied to `data` (`rows` rows: the
/// state and any derivative rows) one generator at a time. `offset` is the position of `ops[0]` in
/// the full ansatz (the derivative row `j` follows generator `j`). A large one-row product ansatz
/// rotates by gathering into a second row and swapping the two, one parallel region per operator
/// and no copy back; the same bits as the in-place pair update the other path runs. When `rows == 1`
/// and `support` is tracked, sparse single-mask excitation steps touch only reachable pairs `(r, c)`.
fn rotate_product_support<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    (ops, theta): (&[&Operator<T>], &[T]),
    (offset, rows): (usize, usize),
    scratch: ProductScratch<'_, T>,
) -> Result<()> {
    let ProductScratch {
        data,
        gathered,
        support,
    } = scratch;
    let d = basis.len();
    for (k, (g, t)) in ops.iter().zip(theta).enumerate() {
        if rows == 1 {
            if let Some(sup) = support.as_mut() {
                if sup.len().saturating_mul(8) < d {
                    if let Some((x, linear, quadratic)) = pair_rotation(g, *t)? {
                        *sup = g.rotate_pairs_support(
                            basis,
                            x,
                            linear,
                            quadratic,
                            data.as_mut_slice(),
                            sup,
                        );
                        continue;
                    }
                }
                *support = None;
            }
            if g.lockstep(basis) {
                if let Some((x, linear, quadratic)) = pair_rotation(g, *t)? {
                    let other = match gathered.as_mut() {
                        Some(other) => other,
                        None => gathered.insert(ctx.allocate::<Complex<T>>(d)?),
                    };
                    g.rotate_gather(
                        basis,
                        x,
                        linear,
                        quadratic,
                        data.as_slice(),
                        other.as_mut_slice(),
                    );
                    std::mem::swap(data, other);
                    continue;
                }
            }
        } else {
            *support = None;
        }
        let directions: Vec<_> = (0..rows - 1)
            .map(|j| if j == offset + k { Some(0) } else { None })
            .collect();
        exponential(
            ctx,
            basis,
            (&[*g], &[*t]),
            data.as_mut_slice(),
            rows,
            &directions,
        )?;
    }
    Ok(())
}

pub struct Evaluation<T: Scalar = f64> {
    pub energy: T,
    pub gradient: Vec<T>,
    pub state: State<T>,
}
pub fn state<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    ops: &[&Operator<T>],
    theta: &[T],
    trotter: bool,
    derivatives: bool,
) -> Result<Buffer<Complex<T>>> {
    state_from(ctx, basis, ops, theta, trotter, derivatives, None)
}
pub fn state_from<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    ops: &[&Operator<T>],
    theta: &[T],
    trotter: bool,
    derivatives: bool,
    initial: Option<&[Complex<T>]>,
) -> Result<Buffer<Complex<T>>> {
    Ok(state_from_with_support(
        ctx,
        basis,
        (ops, theta),
        derivatives,
        EvalConfig {
            trotter,
            initial,
            start_row: basis.reference,
            sparse_kernels: true,
        },
    )?
    .0)
}

fn state_from_with_support<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    (ops, theta): (&[&Operator<T>], &[T]),
    derivatives: bool,
    config: EvalConfig<'_, T>,
) -> Result<(Buffer<Complex<T>>, Option<Vec<usize>>)> {
    let EvalConfig {
        trotter,
        initial,
        start_row,
        sparse_kernels,
    } = config;
    if ops.len() != theta.len()
        || theta.iter().any(|t| !t.is_finite_value())
        || ops.iter().any(|g| g.n != basis.n || !g.is_antihermitian())
    {
        return Err(Error::Invalid(
            "finite parameters must match anti-Hermitian generators".into(),
        ));
    }
    let rows = if derivatives {
        theta.len().checked_add(1).ok_or(Error::Overflow)?
    } else {
        1
    };
    let d = basis.len();
    if start_row >= d {
        return Err(Error::Invalid(
            "initial computational basis index exceeds basis dimension".into(),
        ));
    }
    let mut data = stack::<T>(ctx, rows, d)?;
    let mut support = if let Some(initial) = initial {
        super::dynamics::check_state(initial, d, true)?;
        data.as_mut_slice()[..d].copy_from_slice(initial);
        None
    } else {
        data.as_mut_slice()[start_row] = one();
        (sparse_kernels && rows == 1 && d >= 1024).then(|| vec![start_row])
    };
    if trotter {
        let mut gathered: Option<Buffer<Complex<T>>> = None;
        rotate_product_support(
            ctx,
            basis,
            (ops, theta),
            (0, rows),
            ProductScratch {
                data: &mut data,
                gathered: &mut gathered,
                support: &mut support,
            },
        )?;
    } else {
        support = None;
        let directions: Vec<_> = (0..rows - 1).map(Some).collect();
        exponential(
            ctx,
            basis,
            (ops, theta),
            data.as_mut_slice(),
            rows,
            &directions,
        )?;
    }
    let state_norm = match support.as_deref() {
        Some(sup) => super::amplitude::norm_squared_rows(data.as_slice(), sup).root(),
        None => norm(&data.as_slice()[..d]),
    };
    if (state_norm - T::ONE).mag() > T::norm_tolerance(ops.len()) {
        return Err(Error::Kernel(
            "exponential action lost state normalization".into(),
        ));
    }
    Ok((data, support))
}
#[allow(clippy::too_many_arguments)]
pub fn evaluate<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    h: &Operator<T>,
    dense: Option<&[Complex<T>]>,
    sparse: Option<&super::sparse::SparseMatrix<T>>,
    ops: &[&Operator<T>],
    theta: &[T],
    trotter: bool,
) -> Result<Evaluation<T>> {
    evaluate_from(ctx, basis, h, dense, sparse, ops, theta, trotter, None)
}
#[allow(clippy::too_many_arguments)]
pub fn evaluate_from<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    h: &Operator<T>,
    dense: Option<&[Complex<T>]>,
    sparse: Option<&super::sparse::SparseMatrix<T>>,
    ops: &[&Operator<T>],
    theta: &[T],
    trotter: bool,
    initial: Option<&[Complex<T>]>,
) -> Result<Evaluation<T>> {
    evaluate_from_with_mode(
        ctx, basis, h, dense, sparse, ops, theta, trotter, initial, true,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn evaluate_from_with_mode<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    h: &Operator<T>,
    dense: Option<&[Complex<T>]>,
    sparse: Option<&super::sparse::SparseMatrix<T>>,
    ops: &[&Operator<T>],
    theta: &[T],
    trotter: bool,
    initial: Option<&[Complex<T>]>,
    sparse_kernels: bool,
) -> Result<Evaluation<T>> {
    evaluate_from_row(
        ctx,
        basis,
        HamiltonianRef { h, dense, sparse },
        (ops, theta),
        EvalConfig {
            trotter,
            initial,
            start_row: basis.reference,
            sparse_kernels,
        },
    )
}
/// Like [`evaluate_from_with_mode`], preparing from basis index `start_row` when `initial` is `None`.
pub(super) fn evaluate_from_row<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    hamiltonian: HamiltonianRef<'_, '_, T>,
    (ops, theta): (&[&Operator<T>], &[T]),
    config: EvalConfig<'_, T>,
) -> Result<Evaluation<T>> {
    forward_from_row(ctx, basis, hamiltonian, (ops, theta), config)?.finish(
        ctx,
        basis,
        ops,
        theta,
        config.trotter,
    )
}

/// `(H - identity) psi` into `wide` and the energy `<psi|(H - identity)|psi> / <psi|psi>` of the
/// state, as `(norm squared, energy)`. `identity` is the Hamiltonian's identity term, which the
/// Hermiticity check adds back.
fn centered_expectation<T: Scalar>(
    basis: &Basis,
    hamiltonian: HamiltonianRef<'_, '_, T>,
    identity: Complex<T>,
    psi: &[Complex<T>],
    support: Option<&[usize]>,
    wide: &mut [Complex<T>],
) -> Result<(T, Complex<T>)> {
    let HamiltonianRef { h, dense, sparse } = hamiltonian;
    let d = basis.len();
    let normalization = match support {
        Some(sup) => super::amplitude::norm_squared_rows(psi, sup),
        None => inner(psi, psi).re,
    };
    if let Some(matrix) = dense {
        for (row, out) in wide.iter_mut().enumerate() {
            *out = matrix[row * d..(row + 1) * d]
                .iter()
                .zip(psi)
                .enumerate()
                .filter(|(column, _)| *column != row)
                .map(|(_, (a, b))| *a * *b)
                .fold(Complex::<T>::default(), |sum, term| sum + term)
                + h.centered_diagonal(basis.indices.as_slice()[row]) * psi[row];
        }
    } else if let Some(sparse) = sparse {
        sparse.apply_centered_into(psi, wide);
    } else if let Some(sup) = support {
        h.apply_centered_support_into(basis, psi, sup, wide);
    } else {
        h.apply_centered_into(basis, psi, wide);
    }
    let expect = match support {
        Some(sup)
            if h.norm_bound() < T::HUGE_BOUND
                && normalization.is_finite_value()
                && normalization <= T::HUGE_BOUND =>
        {
            inner_rows(psi, wide, sup)
        }
        _ => inner(psi, wide),
    };
    let energy = expect / normalization;
    if !energy.re.is_finite_value() || (energy.im + identity.im).mag() > T::HERMITIAN_TOLERANCE {
        return Err(Error::Kernel("invalid Hermitian expectation value".into()));
    }
    Ok((normalization, energy))
}

/// Whether every operator in `ops` is a single-mask excitation with a certified rotation frequency,
/// eligible for the sparse tangent-vector gradient formulation.
fn can_tangent<T: Scalar>(ops: &[&Operator<T>]) -> bool {
    ops.iter()
        .all(|g| g.single_mask().is_some() && g.terms.len() > 1 && g.rotation_frequency.is_some())
}

/// Threshold condition under which [`Forward::finish`] switches from dense
/// `O(L D)` adjoint unwinding to the sparse `O(L^2 nnz)` tangent-vector formulation.
fn use_sparse_tangent<T: Scalar>(
    d: usize,
    ops: &[&Operator<T>],
    support: Option<&[usize]>,
) -> bool {
    d >= 1024
        && support.is_some_and(|s| s.len().saturating_mul(ops.len().max(1)).saturating_mul(4) < d)
        && can_tangent(ops)
}

/// Sorted 3-way sparse inner product `<tk | (hpsi - energy * psi)>` in `O(|tk| + |hpsi| + |psi|)`.
/// Computes `(hpsi_r - energy * psi_r)` elementwise before accumulating to avoid cancellation
/// when `energy` is large and to match the dense `(wide[r] - energy * psi[r])` residual order.
fn sparse_residual_inner<T: Scalar>(
    tk: &[(usize, Complex<T>)],
    hpsi: &[(usize, Complex<T>)],
    psi: &[(usize, Complex<T>)],
    energy: T,
) -> Complex<T> {
    let (mut j, mut m) = (0usize, 0usize);
    let mut sum = Complex::<T>::default();
    for &(r, amp) in tk {
        while j < hpsi.len() && hpsi[j].0 < r {
            j += 1;
        }
        while m < psi.len() && psi[m].0 < r {
            m += 1;
        }
        let h_val = if j < hpsi.len() && hpsi[j].0 == r {
            hpsi[j].1
        } else {
            Complex::default()
        };
        let p_val = if m < psi.len() && psi[m].0 == r {
            psi[m].1
        } else {
            Complex::default()
        };
        sum += amp.conj() * (h_val - p_val * energy);
    }
    sum
}

/// The rotation of one generator of a sparse forward sweep: its flip mask and the two
/// coefficients of its closed form.
type PairRotation<T> = (u64, T, T);

/// Propagate `ops` with `theta` using sparse pair rotations from `|start_row>`, returning
/// `(rotations, states)` where `states[k] = U_k ... U_0 |start_row>`.
#[allow(clippy::type_complexity)]
fn sparse_forward_states<T: Scalar>(
    basis: &Basis,
    ops: &[&Operator<T>],
    theta: &[T],
    start_row: usize,
) -> Result<(Vec<PairRotation<T>>, Vec<Vec<(usize, Complex<T>)>>)> {
    let length = ops.len();
    let mut rotations = Vec::with_capacity(length);
    for (g, &t) in ops.iter().zip(theta) {
        let (x, linear, quadratic) = pair_rotation(g, t)?
            .ok_or_else(|| Error::Invalid("operator lacks single-mask pair rotation".into()))?;
        rotations.push((x, linear, quadratic));
    }
    let mut states = Vec::with_capacity(length);
    let mut cur = vec![(start_row, one::<T>())];
    let mut next = Vec::new();
    for (k, g) in ops.iter().enumerate() {
        let (x, linear, quadratic) = rotations[k];
        g.rotate_sparse_state_into(basis, x, linear, quadratic, &cur, &mut next);
        std::mem::swap(&mut cur, &mut next);
        if k + 1 < length {
            states.push(cur.clone());
        } else {
            states.push(cur);
            break;
        }
    }
    Ok((rotations, states))
}

/// Evaluate `|d_k psi>` for each `k` via sparse tangent propagation and dot with a residual closure.
fn tangent_gradient_with<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    ops: &[&Operator<T>],
    rotations: &[PairRotation<T>],
    states: &[Vec<(usize, Complex<T>)>],
    normalization: T,
    overlap_with: impl Fn(&[(usize, Complex<T>)]) -> Complex<T> + Sync,
) -> Vec<T> {
    let length = ops.len();
    let work: usize = states
        .iter()
        .map(Vec::len)
        .sum::<usize>()
        .saturating_mul(length);
    let compute_k = |k: usize| -> T {
        let mut tk = Vec::new();
        let mut next = Vec::new();
        ops[k].apply_sparse_state_into(basis, &states[k], &mut tk);
        for j in k + 1..length {
            let (x, linear, quadratic) = rotations[j];
            ops[j].rotate_sparse_state_into(basis, x, linear, quadratic, &tk, &mut next);
            std::mem::swap(&mut tk, &mut next);
        }
        T::constant(2.) * overlap_with(&tk).re / normalization
    };
    let threads = parallel::threads_for(ctx, work.saturating_mul(64), length);
    if threads > 1 {
        if let Some(pool) = ctx.pool() {
            return pool.install(|| {
                (0..length)
                    .into_par_iter()
                    .map(|k| parallel::inside(|| compute_k(k)))
                    .collect()
            });
        }
    }
    (0..length).map(compute_k).collect()
}

/// Analytic gradient `dE/dtheta_k = 2 Re <d_k psi | (H - E) | psi>` of a product ansatz via
/// sparse tangent-vector propagation:
/// `|d_k psi> = U_{L-1} ... U_{k+1} G_k (U_k ... U_0 |ref>)`.
///
/// Each tangent vector stays sparse (`O(nnz)` nonzeros), avoiding `O(L D)` dense adjoint
/// unwinding of `(H - E) |psi>` when `nnz << D`.
#[allow(clippy::too_many_arguments)]
pub fn tangent_gradient<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    ops: &[&Operator<T>],
    theta: &[T],
    psi: &[Complex<T>],
    wide: &[Complex<T>],
    energy: T,
    normalization: T,
) -> Result<Vec<T>> {
    tangent_gradient_row(
        ctx,
        basis,
        (ops, theta),
        psi,
        wide,
        (energy, normalization),
        basis.reference,
    )
}

fn tangent_gradient_row<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    (ops, theta): (&[&Operator<T>], &[T]),
    psi: &[Complex<T>],
    wide: &[Complex<T>],
    (energy, normalization): (T, T),
    start_row: usize,
) -> Result<Vec<T>> {
    if ops.len() != theta.len() || !can_tangent(ops) {
        return Err(Error::Invalid(
            "tangent gradient requires matching single-mask excitation operators".into(),
        ));
    }
    if ops.is_empty() {
        return Ok(vec![]);
    }
    let (rotations, states) = sparse_forward_states(basis, ops, theta, start_row)?;
    Ok(tangent_gradient_with(
        ctx,
        basis,
        ops,
        &rotations,
        &states,
        normalization,
        |tk| {
            super::amplitude::sum_complex_listed(
                psi.len(),
                tk.len(),
                |k| tk[k].0,
                |k| {
                    let (r, amp) = tk[k];
                    amp.conj() * (wide[r] - psi[r] * energy)
                },
            )
        },
    ))
}

/// Zero-`D` sparse tangent gradient from sparse `psi` and sparse `(H - I) psi`.
fn tangent_gradient_sparse<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    (ops, theta): (&[&Operator<T>], &[T]),
    psi_sparse: &[(usize, Complex<T>)],
    hpsi_sparse: &[(usize, Complex<T>)],
    (energy, normalization): (T, T),
    start_row: usize,
) -> Result<Vec<T>> {
    if ops.is_empty() {
        return Ok(vec![]);
    }
    let (rotations, states) = sparse_forward_states(basis, ops, theta, start_row)?;
    Ok(tangent_gradient_with(
        ctx,
        basis,
        ops,
        &rotations,
        &states,
        normalization,
        |tk| sparse_residual_inner(tk, hpsi_sparse, psi_sparse, energy),
    ))
}

enum ForwardInner<'h, T: Scalar> {
    Dense {
        data: Buffer<Complex<T>>,
        wide: Buffer<Complex<T>>,
        support: Option<Vec<usize>>,
    },
    Sparse {
        entries: Vec<(usize, Complex<T>)>,
        kets: Vec<u64>,
        h: &'h Operator<T>,
    },
}

/// The forward half of an evaluation: the prepared state (and its derivative rows when the
/// ansatz is not a product), `(H - identity) psi` and the energy. The gradient is the other half
/// ([`Forward::finish`]): an optimizer's rejected trial point needs only [`Forward::energy`], so
/// the half it does not use is never spent. When the circuit stays sparse on large registers, even
/// the state and `(H - identity) psi` stay sparse until [`Forward::finish`] materializes them.
pub struct Forward<'h, T: Scalar = f64> {
    inner: ForwardInner<'h, T>,
    start_row: usize,
    normalization: T,
    energy: Complex<T>,
    identity: Complex<T>,
}
impl<'h, T: Scalar> Forward<'h, T> {
    /// The energy, with the Hamiltonian's identity term.
    pub fn energy(&self) -> T {
        self.energy.re + self.identity.re
    }
    /// The energy, the gradient and the state. `ops`, `theta` and `trotter` are the ones this
    /// forward half was prepared with.
    pub fn finish(
        self,
        ctx: &Context,
        basis: &Basis,
        ops: &[&Operator<T>],
        theta: &[T],
        trotter: bool,
    ) -> Result<Evaluation<T>> {
        Ok(self.finish_inner(ctx, basis, ops, theta, trotter, false)?.0)
    }
    /// Like [`Self::finish`], also returning the intact `(H - identity) psi` buffer when the
    /// gradient pass left `wide` unmodified (for reuse in subsequent pool screening).
    #[allow(clippy::type_complexity)]
    pub fn finish_with_hpsi(
        self,
        ctx: &Context,
        basis: &Basis,
        ops: &[&Operator<T>],
        theta: &[T],
        trotter: bool,
    ) -> Result<(Evaluation<T>, Option<Buffer<Complex<T>>>)> {
        self.finish_inner(ctx, basis, ops, theta, trotter, true)
    }
    #[allow(clippy::type_complexity)]
    fn finish_inner(
        self,
        ctx: &Context,
        basis: &Basis,
        ops: &[&Operator<T>],
        theta: &[T],
        trotter: bool,
        need_hpsi: bool,
    ) -> Result<(Evaluation<T>, Option<Buffer<Complex<T>>>)> {
        let Self {
            inner,
            start_row,
            normalization,
            energy,
            identity,
        } = self;
        let d = basis.len();
        let (data, mut wide, support) = match inner {
            ForwardInner::Dense {
                data,
                wide,
                support,
            } => (data, wide, support),
            ForwardInner::Sparse { entries, kets, h } => {
                if !need_hpsi && entries.len().saturating_mul(ops.len()).saturating_mul(4) < d {
                    let hpsi_sparse = h.centered_action_sparse_on_kets(basis, &entries, &kets);
                    let gradient = tangent_gradient_sparse(
                        ctx,
                        basis,
                        (ops, theta),
                        &entries,
                        &hpsi_sparse,
                        (energy.re, normalization),
                        start_row,
                    )?;
                    if gradient.iter().any(|g| !g.is_finite_value()) {
                        return Err(Error::Kernel("nonfinite energy derivative".into()));
                    }
                    let mut state = stack::<T>(ctx, 1, d)?;
                    {
                        let slice = state.as_mut_slice();
                        for (r, amp) in entries {
                            slice[r] = amp;
                        }
                    }
                    return Ok((
                        Evaluation {
                            energy: energy.re + identity.re,
                            gradient,
                            state: State::new(state),
                        },
                        None,
                    ));
                }
                let mut data = stack::<T>(ctx, 1, d)?;
                let mut support = Vec::with_capacity(entries.len());
                {
                    let slice = data.as_mut_slice();
                    for (r, amp) in entries {
                        slice[r] = amp;
                        support.push(r);
                    }
                }
                let mut wide = ctx.allocate::<Complex<T>>(d)?;
                h.apply_centered_support_into(
                    basis,
                    data.as_slice(),
                    &support,
                    wide.as_mut_slice(),
                );
                (data, wide, Some(support))
            }
        };
        let rows = data.as_slice().len() / d;
        let psi = &data.as_slice()[..d];
        let preserves_wide = trotter && (can_tangent(ops) || ops.len() <= 1);
        let gradient: Vec<T> = if trotter {
            if use_sparse_tangent(d, ops, support.as_deref()) {
                tangent_gradient_row(
                    ctx,
                    basis,
                    (ops, theta),
                    psi,
                    wide.as_slice(),
                    (energy.re, normalization),
                    start_row,
                )?
            } else {
                adjoint_sweep(
                    ctx,
                    basis,
                    (ops, theta),
                    0,
                    psi,
                    &mut wide,
                    (energy.re, normalization),
                )?
            }
        } else {
            // The residual (H - E) psi replaces H psi in place.
            for (out, &p) in wide.as_mut_slice().iter_mut().zip(psi) {
                *out -= p * energy.re;
            }
            (0..theta.len())
                .map(|k| {
                    T::constant(2.)
                        * super::amplitude::inner(
                            &data.as_slice()[(k + 1) * d..(k + 2) * d],
                            wide.as_slice(),
                        )
                        .re
                        / normalization
                })
                .collect()
        };
        if gradient.iter().any(|g| !g.is_finite_value()) {
            return Err(Error::Kernel("nonfinite energy derivative".into()));
        }
        let hpsi = if preserves_wide { Some(wide) } else { None };
        let state = if rows == 1 {
            data
        } else {
            let mut state = ctx.allocate::<Complex<T>>(d)?;
            state.as_mut_slice().copy_from_slice(&data.as_slice()[..d]);
            state
        };
        Ok((
            Evaluation {
                energy: energy.re + identity.re,
                gradient,
                state: State::new(state),
            },
            hpsi,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn forward_from<'h, T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    h: &'h Operator<T>,
    dense: Option<&[Complex<T>]>,
    sparse: Option<&super::sparse::SparseMatrix<T>>,
    ops: &[&Operator<T>],
    theta: &[T],
    trotter: bool,
    initial: Option<&[Complex<T>]>,
) -> Result<Forward<'h, T>> {
    forward_from_with_mode(
        ctx, basis, h, dense, sparse, ops, theta, trotter, initial, true,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn forward_from_with_mode<'h, T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    h: &'h Operator<T>,
    dense: Option<&[Complex<T>]>,
    sparse: Option<&super::sparse::SparseMatrix<T>>,
    ops: &[&Operator<T>],
    theta: &[T],
    trotter: bool,
    initial: Option<&[Complex<T>]>,
    sparse_kernels: bool,
) -> Result<Forward<'h, T>> {
    forward_from_row(
        ctx,
        basis,
        HamiltonianRef { h, dense, sparse },
        (ops, theta),
        EvalConfig {
            trotter,
            initial,
            start_row: basis.reference,
            sparse_kernels,
        },
    )
}

pub(super) fn forward_from_row<'h, T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    hamiltonian: HamiltonianRef<'h, '_, T>,
    (ops, theta): (&[&Operator<T>], &[T]),
    config: EvalConfig<'_, T>,
) -> Result<Forward<'h, T>> {
    let HamiltonianRef { h, dense, sparse } = hamiltonian;
    let EvalConfig {
        trotter,
        initial,
        start_row,
        sparse_kernels,
    } = config;
    if h.n != basis.n
        || dense.is_some_and(|matrix| basis.len().checked_mul(basis.len()) != Some(matrix.len()))
    {
        return Err(Error::Invalid(
            "Hamiltonian representation must match the basis".into(),
        ));
    }
    let d = basis.len();
    if start_row >= d {
        return Err(Error::Invalid(
            "initial computational basis index exceeds basis dimension".into(),
        ));
    }
    let identity = h.identity();
    if sparse_kernels
        && trotter
        && initial.is_none()
        && dense.is_none()
        && d >= 1024
        && can_tangent(ops)
    {
        if ops.len() != theta.len()
            || theta.iter().any(|t| !t.is_finite_value())
            || ops.iter().any(|g| g.n != basis.n || !g.is_antihermitian())
        {
            return Err(Error::Invalid(
                "finite parameters must match anti-Hermitian generators".into(),
            ));
        }
        let sparse_limit = d / 8;
        let mut entries = vec![(start_row, one::<T>())];
        let mut next = Vec::new();
        let mut fell_back = None;
        for (k, (&g, &t)) in ops.iter().zip(theta).enumerate() {
            let (x, linear, quadratic) = pair_rotation(g, t)?
                .ok_or_else(|| Error::Invalid("operator lacks single-mask pair rotation".into()))?;
            g.rotate_sparse_state_into(basis, x, linear, quadratic, &entries, &mut next);
            std::mem::swap(&mut entries, &mut next);
            if entries.len() >= sparse_limit {
                fell_back = Some(k + 1);
                break;
            }
        }
        if let Some(next_k) = fell_back {
            let mut data = stack::<T>(ctx, 1, d)?;
            for (r, amp) in entries {
                data.as_mut_slice()[r] = amp;
            }
            let mut gathered = None;
            let mut support = None;
            rotate_product_support(
                ctx,
                basis,
                (&ops[next_k..], &theta[next_k..]),
                (0, 1),
                ProductScratch {
                    data: &mut data,
                    gathered: &mut gathered,
                    support: &mut support,
                },
            )?;
            let state_norm = norm(&data.as_slice()[..d]);
            if (state_norm - T::ONE).mag() > T::norm_tolerance(ops.len()) {
                return Err(Error::Kernel(
                    "exponential action lost state normalization".into(),
                ));
            }
            let mut wide = ctx.allocate::<Complex<T>>(d)?;
            let (normalization, energy) = centered_expectation(
                basis,
                HamiltonianRef { h, dense, sparse },
                identity,
                &data.as_slice()[..d],
                None,
                wide.as_mut_slice(),
            )?;
            return Ok(Forward {
                inner: ForwardInner::Dense {
                    data,
                    wide,
                    support: None,
                },
                start_row,
                normalization,
                energy,
                identity,
            });
        }
        let normalization: T = super::amplitude::sum_listed(
            basis.len(),
            entries.len(),
            |k| entries[k].0,
            |k| entries[k].1.norm_sqr(),
        );
        if (normalization.root() - T::ONE).mag() > T::norm_tolerance(ops.len()) {
            return Err(Error::Kernel(
                "exponential action lost state normalization".into(),
            ));
        }
        let kets: Vec<u64> = entries
            .iter()
            .map(|&(r, _)| Operator::<T>::ket(basis, r))
            .collect();
        let expect = h.centered_expectation_sparse(&entries, &kets);
        let energy = expect / normalization;
        if !energy.re.is_finite_value() || (energy.im + identity.im).mag() > T::HERMITIAN_TOLERANCE
        {
            return Err(Error::Kernel("invalid Hermitian expectation value".into()));
        }
        return Ok(Forward {
            inner: ForwardInner::Sparse { entries, kets, h },
            start_row,
            normalization,
            energy,
            identity,
        });
    }
    // A non-product ansatz keeps its derivative rows in the stack its Taylor series stops on, so
    // they are part of the energy's bits and are never dropped here.
    let (data, support) = state_from_with_support(
        ctx,
        basis,
        (ops, theta),
        !trotter,
        EvalConfig {
            trotter,
            initial,
            start_row,
            sparse_kernels,
        },
    )?;
    let mut wide = ctx.allocate::<Complex<T>>(d)?;
    let (normalization, energy) = centered_expectation(
        basis,
        HamiltonianRef { h, dense, sparse },
        identity,
        &data.as_slice()[..d],
        support.as_deref(),
        wide.as_mut_slice(),
    )?;
    Ok(Forward {
        inner: ForwardInner::Dense {
            data,
            wide,
            support,
        },
        start_row,
        normalization,
        energy,
        identity,
    })
}

/// The adjoint sweep of a product ansatz: `dE/dtheta_k` for `k` from the last generator down to
/// `lowest` (the entries below it stay zero). `psi` is the final state and `wide` holds
/// `(H - identity) psi` and is overwritten. At step `k` the two rows are psi_k and its energy
/// adjoint lambda_k; unitary inversion recovers both preceding rows without retaining every
/// intermediate state or propagating all parameter derivatives. The step at `lowest` reads its
/// overlap and stops: nothing below it is wanted, so the rows are not unwound past it (with
/// `lowest = 0` this is the full gradient, whose last step never unwound either).
fn adjoint_sweep<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    (ops, theta): (&[&Operator<T>], &[T]),
    lowest: usize,
    psi: &[Complex<T>],
    wide: &mut Buffer<Complex<T>>,
    (energy, normalization): (T, T),
) -> Result<Vec<T>> {
    let d = basis.len();
    let mut work = stack::<T>(ctx, 2, d)?;
    work.as_mut_slice()[..d].copy_from_slice(psi);
    for ((out, &h), &p) in work.as_mut_slice()[d..]
        .iter_mut()
        .zip(wide.as_slice())
        .zip(psi)
    {
        // Removing E|psi> leaves the real gradient unchanged and avoids
        // cancellation from large constant shifts in the Hamiltonian.
        *out = h - p * energy;
    }
    let mut gradient = vec![T::ZERO; theta.len()];
    // The adjoint step of a large excitation is one fused pass into a second pair of rows
    // (the two swap), not an overlap and two rotations; the same bits as they give.
    let mut gathered: Option<Buffer<Complex<T>>> = None;
    for k in (lowest..theta.len()).rev() {
        if k > lowest && ops[k].lockstep(basis) {
            if let Some((x, linear, quadratic)) = pair_rotation(ops[k], -theta[k])? {
                let other = match gathered.as_mut() {
                    Some(other) => other,
                    None => gathered.insert(stack::<T>(ctx, 2, d)?),
                };
                let (psi_out, lambda_out) = other.as_mut_slice().split_at_mut(d);
                let (psi_now, lambda_now) = work.as_slice().split_at(d);
                let overlap = ops[k].adjoint_step(
                    basis,
                    x,
                    (linear, quadratic),
                    (psi_now, lambda_now),
                    (psi_out, lambda_out),
                );
                std::mem::swap(&mut work, other);
                gradient[k] = T::constant(2.) * overlap.re / normalization;
                continue;
            }
        }
        let overlap = match ops[k].single_mask() {
            Some(x) => {
                ops[k].overlap_single(basis, x, &work.as_slice()[d..], &work.as_slice()[..d])
            }
            None => {
                ops[k].apply_into(basis, &work.as_slice()[..d], wide.as_mut_slice());
                inner(&work.as_slice()[d..], wide.as_slice())
            }
        };
        gradient[k] = T::constant(2.) * overlap.re / normalization;
        if k > lowest {
            exponential(
                ctx,
                basis,
                (&[ops[k]], &[-theta[k]]),
                work.as_mut_slice(),
                2,
                &[None],
            )?;
        }
    }
    Ok(gradient)
}
