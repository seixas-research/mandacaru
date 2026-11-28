use super::*;

/// The work an [`importances`] call did, in whole-state actions: generator rotations of one row,
/// adjoint steps (the overlap, and for all but the last of a sweep the unwinding of two rows), and
/// energy expectations (`H psi`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub rotations: usize,
    pub adjoint_steps: usize,
    pub expectations: usize,
}
impl Work {
    /// What `positions` separate evaluations of a product ansatz of that many generators cost,
    /// each a full forward pass and a full sweep: the work [`importances`] replaces.
    pub fn separate_evaluations(length: usize) -> Self {
        Self {
            rotations: length * length,
            adjoint_steps: length * length,
            expectations: length,
        }
    }
}
impl std::ops::AddAssign for Work {
    fn add_assign(&mut self, other: Self) {
        self.rotations += other.rotations;
        self.adjoint_steps += other.adjoint_steps;
        self.expectations += other.expectations;
    }
}

pub struct Importances {
    /// `|dE/dtheta_i|` with `theta_i` set to zero, for every position `i`.
    pub values: Vec<f64>,
    pub work: Work,
}

struct ImportanceScratch<A: Amplitude> {
    data: Buffer<A>,
    acc: Buffer<C64>,
    wide: Buffer<C64>,
    gathered: Option<Buffer<A>>,
    dirty_support: Option<Vec<usize>>,
}

impl<A: Amplitude> ImportanceScratch<A> {
    fn new(ctx: &Context, d: usize) -> Result<Self> {
        Ok(Self {
            data: stack::<A>(ctx, 1, d)?,
            acc: ctx.allocate::<C64>(A::accumulator_len(d))?,
            wide: ctx.allocate::<C64>(d)?,
            gathered: None,
            dirty_support: Some(Vec::new()),
        })
    }

    fn load_prefix(&mut self, prefix: &[A], prefix_support: Option<&[usize]>) {
        let dst = self.data.as_mut_slice();
        match (self.dirty_support.take(), prefix_support) {
            (Some(dirty), Some(sup)) => {
                for r in dirty {
                    dst[r] = A::default();
                }
                for &r in sup {
                    dst[r] = prefix[r];
                }
            }
            _ => dst.copy_from_slice(prefix),
        }
    }
}

/// Evaluate `|dE/dtheta_i|` at `theta_i = 0` for a single position `i`, given `prefix` =
/// `U_{i-1} ... U_0 |ref>` and its optional nonzero support `prefix_support`.
fn importance_at<A: Amplitude>(
    ctx: &Context,
    basis: &Basis,
    hamiltonian: HamiltonianRef<'_, '_>,
    identity: C64,
    (ops, theta, i): (&[&Operator], &[f64], usize),
    (prefix, prefix_support): (&[A], Option<&[usize]>),
    scratch: &mut ImportanceScratch<A>,
) -> Result<(f64, Work)> {
    let length = ops.len();
    let d = basis.len();
    scratch.load_prefix(prefix, prefix_support);
    let mut cur_support = prefix_support.map(|s| s.to_vec());
    rotate_product_support(
        ctx,
        basis,
        (&ops[i + 1..], &theta[i + 1..]),
        (i + 1, 1),
        ProductScratch {
            data: &mut scratch.data,
            acc: scratch.acc.as_mut_slice(),
            gathered: &mut scratch.gathered,
            support: &mut cur_support,
        },
    )?;
    let state_norm = match cur_support.as_deref() {
        Some(sup) => sup
            .iter()
            .map(|&r| scratch.data.as_slice()[r].widen().norm_sqr())
            .sum::<f64>()
            .sqrt(),
        None => norm(scratch.data.as_slice()),
    };
    if (state_norm - 1.).abs() > A::norm_tolerance(length) {
        return Err(Error::Kernel(
            "exponential action lost state normalization".into(),
        ));
    }
    let (normalization, energy) = centered_expectation(
        basis,
        hamiltonian,
        identity,
        scratch.data.as_slice(),
        cur_support.as_deref(),
        scratch.wide.as_mut_slice(),
    )?;
    let importance = if use_sparse_tangent::<A>(d, ops, cur_support.as_deref()) {
        if let Some(p_sup) = prefix_support {
            let p_sparse: Vec<(usize, C64)> =
                p_sup.iter().map(|&r| (r, prefix[r].widen())).collect();
            let mut ti = Vec::new();
            let mut next = Vec::new();
            ops[i].apply_sparse_state_into(basis, &p_sparse, &mut ti);
            for j in i + 1..length {
                let (x, linear, quadratic) = pair_rotation(ops[j], theta[j])?.ok_or_else(|| {
                    Error::Invalid("operator lacks single-mask pair rotation".into())
                })?;
                ops[j].rotate_sparse_state_into(basis, x, linear, quadratic, &ti, &mut next);
                std::mem::swap(&mut ti, &mut next);
            }
            let psi = scratch.data.as_slice();
            let wide = scratch.wide.as_slice();
            let overlap: C64 = ti
                .iter()
                .map(|&(r, amp)| amp.conj() * (wide[r] - energy.re * psi[r].widen()))
                .sum();
            let g_i = 2. * overlap.re / normalization;
            if !g_i.is_finite() {
                return Err(Error::Kernel("nonfinite energy derivative".into()));
            }
            g_i.abs()
        } else {
            let gradient = adjoint_sweep::<A>(
                ctx,
                basis,
                (ops, theta),
                i,
                scratch.data.as_slice(),
                &mut scratch.wide,
                (energy.re, normalization),
            )?;
            if gradient[i..].iter().any(|g| !g.is_finite()) {
                return Err(Error::Kernel("nonfinite energy derivative".into()));
            }
            gradient[i].abs()
        }
    } else {
        let gradient = adjoint_sweep::<A>(
            ctx,
            basis,
            (ops, theta),
            i,
            scratch.data.as_slice(),
            &mut scratch.wide,
            (energy.re, normalization),
        )?;
        if gradient[i..].iter().any(|g| !g.is_finite()) {
            return Err(Error::Kernel("nonfinite energy derivative".into()));
        }
        gradient[i].abs()
    };
    scratch.dirty_support = cur_support;
    Ok((
        importance,
        Work {
            rotations: length - i - 1,
            adjoint_steps: length - i,
            expectations: 1,
        },
    ))
}

/// The importance of every generator of a product ansatz: `|dE/dtheta_i|` evaluated with `theta_i`
/// set to zero and the other angles as given, which is what [`evaluate`] returns at that point.
///
/// Position `i` is the same product with generator `i` removed, so what the positions share is
/// computed once. Every evaluation starts with the same prefix `exp(theta_{i-1} G_{i-1}) ...
/// exp(theta_0 G_0)|reference>` (the code path of a rotation does not depend on what follows it),
/// so one running prefix state is advanced a generator at a time and each position copies it and
/// applies only the generators after `i`. Position `i` reads one gradient entry, so its sweep
/// stops at `i` ([`adjoint_sweep`]). The sweep runs from the final state of that position and
/// unwinds by inversion, so it shares nothing with the other positions: it is not shared.
///
/// When multiple worker threads are available on [`Context::pool`] and the memory budget allows
/// storing the `L` prefix states, positions `0..L` are evaluated in parallel using interleaved
/// load balancing, producing bit-identical results across thread counts.
pub fn importances<A: Amplitude>(
    ctx: &Context,
    basis: &Basis,
    h: &Operator,
    dense: Option<&[C64]>,
    sparse: Option<&crate::sparse::SparseMatrix>,
    ops: &[&Operator],
    theta: &[f64],
) -> Result<Importances> {
    importances_with_mode::<A>(ctx, basis, h, dense, sparse, ops, theta, true)
}

/// Zero-`D` sparse importance sweep: keeps prefix, suffix, `(H - I) psi`, and tangent states as
/// sorted sparse `(usize, C64)` vectors when all `L` evaluated circuits stay sparse, parallelized
/// cleanly via Rayon across positions and bit-identical across thread counts. Returns `Ok(None)` if
/// any state crosses the sparse crossover so [`importances_with_mode`] falls back to dense cleanly.
fn importances_sparse(
    ctx: &Context,
    basis: &Basis,
    h: &Operator,
    identity: C64,
    ops: &[&Operator],
    theta: &[f64],
    start_row: usize,
) -> Result<Option<Importances>> {
    let length = ops.len();
    let d = basis.len();
    let sparse_limit = d / 8;
    let is_sparse =
        |nnz: usize| nnz < sparse_limit && nnz.saturating_mul(length).saturating_mul(4) < d;

    let mut rotations = Vec::with_capacity(length);
    for (g, &t) in ops.iter().zip(theta) {
        let Some(rot) = pair_rotation(g, t)? else {
            return Ok(None);
        };
        rotations.push(rot);
    }
    let mut prefixes = Vec::with_capacity(length);
    let mut cur = vec![(start_row, C64::new(1., 0.))];
    let mut next_prefix = Vec::new();
    for i in 0..length {
        if !is_sparse(cur.len()) {
            return Ok(None);
        }
        if i + 1 < length {
            prefixes.push(cur.clone());
            let (x, linear, quadratic) = rotations[i];
            ops[i].rotate_sparse_state_into(basis, x, linear, quadratic, &cur, &mut next_prefix);
            std::mem::swap(&mut cur, &mut next_prefix);
        } else {
            prefixes.push(cur);
            break;
        }
    }

    let eval_position = |i: usize| -> Result<Option<(f64, Work)>> {
        let mut psi = prefixes[i].clone();
        let mut next = Vec::new();
        for j in i + 1..length {
            let (x, linear, quadratic) = rotations[j];
            ops[j].rotate_sparse_state_into(basis, x, linear, quadratic, &psi, &mut next);
            std::mem::swap(&mut psi, &mut next);
            if !is_sparse(psi.len()) {
                return Ok(None);
            }
        }
        let norm_sqr: f64 = psi.iter().map(|&(_, a)| a.norm_sqr()).sum();
        if (norm_sqr.sqrt() - 1.).abs() > C64::norm_tolerance(length) {
            return Err(Error::Kernel(
                "exponential action lost state normalization".into(),
            ));
        }
        let kets: Vec<u64> = psi.iter().map(|&(r, _)| Operator::ket(basis, r)).collect();
        let expect = h.centered_expectation_sparse(&psi, &kets);
        let energy = expect / norm_sqr;
        if !energy.re.is_finite() || (energy.im + identity.im).abs() > C64::HERMITIAN_TOLERANCE {
            return Err(Error::Kernel("invalid Hermitian expectation value".into()));
        }
        let hpsi = h.centered_action_sparse_on_kets(basis, &psi, &kets);
        let mut ti = Vec::new();
        ops[i].apply_sparse_state_into(basis, &prefixes[i], &mut ti);
        for j in i + 1..length {
            let (x, linear, quadratic) = rotations[j];
            ops[j].rotate_sparse_state_into(basis, x, linear, quadratic, &ti, &mut next);
            std::mem::swap(&mut ti, &mut next);
        }
        let overlap = sparse_residual_inner(&ti, &hpsi, &psi, energy.re);
        let g_i = 2. * overlap.re / norm_sqr;
        if !g_i.is_finite() {
            return Err(Error::Kernel("nonfinite energy derivative".into()));
        }
        Ok(Some((
            g_i.abs(),
            Work {
                rotations: length - i - 1,
                adjoint_steps: length - i,
                expectations: 1,
            },
        )))
    };

    let logical_work: usize = prefixes
        .iter()
        .map(Vec::len)
        .sum::<usize>()
        .saturating_mul(length)
        .saturating_mul(64);
    let lanes = parallel::threads_for(ctx, logical_work, length);
    let outcomes: Vec<Result<Option<(f64, Work)>>> = if lanes > 1 {
        if let Some(pool) = ctx.pool() {
            pool.install(|| {
                (0..length)
                    .into_par_iter()
                    .map(|i| parallel::inside(|| eval_position(i)))
                    .collect()
            })
        } else {
            (0..length).map(eval_position).collect()
        }
    } else {
        (0..length).map(eval_position).collect()
    };

    let mut values = Vec::with_capacity(length);
    let mut work = Work {
        rotations: length - 1,
        ..Work::default()
    };
    for item in outcomes {
        let Some((val, item_work)) = item? else {
            return Ok(None);
        };
        values.push(val);
        work += item_work;
    }
    Ok(Some(Importances { values, work }))
}

#[allow(clippy::too_many_arguments)]
pub fn importances_with_mode<A: Amplitude>(
    ctx: &Context,
    basis: &Basis,
    h: &Operator,
    dense: Option<&[C64]>,
    sparse: Option<&crate::sparse::SparseMatrix>,
    ops: &[&Operator],
    theta: &[f64],
    sparse_kernels: bool,
) -> Result<Importances> {
    importances_from_row::<A>(
        ctx,
        basis,
        HamiltonianRef { h, dense, sparse },
        (ops, theta),
        (basis.reference, sparse_kernels),
    )
}

pub(crate) fn importances_from_row<A: Amplitude>(
    ctx: &Context,
    basis: &Basis,
    hamiltonian: HamiltonianRef<'_, '_>,
    (ops, theta): (&[&Operator], &[f64]),
    (start_row, sparse_kernels): (usize, bool),
) -> Result<Importances> {
    let HamiltonianRef { h, dense, sparse } = hamiltonian;
    if h.n != basis.n
        || dense.is_some_and(|matrix| basis.len().checked_mul(basis.len()) != Some(matrix.len()))
    {
        return Err(Error::Invalid(
            "Hamiltonian representation must match the basis".into(),
        ));
    }
    if ops.len() != theta.len()
        || theta.iter().any(|t| !t.is_finite())
        || ops.iter().any(|g| g.n != basis.n || !g.is_antihermitian())
    {
        return Err(Error::Invalid(
            "finite parameters must match anti-Hermitian generators".into(),
        ));
    }
    let length = ops.len();
    if length == 0 {
        return Ok(Importances {
            values: vec![],
            work: Work::default(),
        });
    }
    let d = basis.len();
    if start_row >= d {
        return Err(Error::Invalid(
            "initial computational basis index exceeds basis dimension".into(),
        ));
    }
    let identity = h.identity();
    if sparse_kernels
        && dense.is_none()
        && A::PRECISION == Precision::Float64
        && d >= 1024
        && can_tangent(ops)
    {
        if let Some(sparse_result) =
            importances_sparse(ctx, basis, h, identity, ops, theta, start_row)?
        {
            return Ok(sparse_result);
        }
    }
    let logical_work = length
        .saturating_mul(length + 1)
        .saturating_div(2)
        .saturating_mul(d);
    let lanes = parallel::threads_for(ctx, logical_work, length);
    let prefix_bytes = length
        .saturating_mul(d)
        .saturating_mul(std::mem::size_of::<A>());
    let lane_bytes = lanes.saturating_mul(
        d.saturating_mul(std::mem::size_of::<A>() * 3 + std::mem::size_of::<C64>()),
    );
    let available = ctx.memory_limit().saturating_sub(ctx.memory_used());
    if lanes > 1 && prefix_bytes.saturating_add(lane_bytes) <= available / 2 {
        if let Some(pool) = ctx.pool() {
            let mut prefix = stack::<A>(ctx, 1, d)?;
            prefix.as_mut_slice()[start_row] = A::narrow(C64::new(1., 0.));
            let mut prefix_support: Option<Vec<usize>> =
                (sparse_kernels && d >= 1024).then(|| vec![start_row]);
            let mut acc = ctx.allocate::<C64>(A::accumulator_len(d))?;
            let mut gathered: Option<Buffer<A>> = None;
            let mut prefixes: Vec<(Buffer<A>, Option<Vec<usize>>)> = Vec::with_capacity(length);
            for i in 0..length {
                let mut snap = stack::<A>(ctx, 1, d)?;
                match prefix_support.as_deref() {
                    Some(sup) => {
                        for &r in sup {
                            snap.as_mut_slice()[r] = prefix.as_slice()[r];
                        }
                    }
                    None => snap.as_mut_slice().copy_from_slice(prefix.as_slice()),
                }
                prefixes.push((snap, prefix_support.clone()));
                if i + 1 < length {
                    rotate_product_support(
                        ctx,
                        basis,
                        (&ops[i..=i], &theta[i..=i]),
                        (i, 1),
                        ProductScratch {
                            data: &mut prefix,
                            acc: acc.as_mut_slice(),
                            gathered: &mut gathered,
                            support: &mut prefix_support,
                        },
                    )?;
                }
            }
            drop(prefix);
            drop(acc);
            drop(gathered);
            let mut scratches: Vec<ImportanceScratch<A>> = (0..lanes)
                .map(|_| ImportanceScratch::new(ctx, d))
                .collect::<Result<Vec<_>>>()?;
            let results: Vec<Result<Vec<(usize, f64, Work)>>> = pool.install(|| {
                scratches
                    .par_iter_mut()
                    .enumerate()
                    .map(|(w, scratch)| {
                        parallel::inside(|| {
                            let mut local = Vec::new();
                            for i in (w..length).step_by(lanes) {
                                let (ref p_buf, ref p_sup) = prefixes[i];
                                let (val, item_work) = importance_at(
                                    ctx,
                                    basis,
                                    HamiltonianRef { h, dense, sparse },
                                    identity,
                                    (ops, theta, i),
                                    (p_buf.as_slice(), p_sup.as_deref()),
                                    scratch,
                                )?;
                                local.push((i, val, item_work));
                            }
                            Ok(local)
                        })
                    })
                    .collect()
            });
            let mut values = vec![0.; length];
            let mut item_works = vec![Work::default(); length];
            for bucket in results {
                for (i, val, item_work) in bucket? {
                    values[i] = val;
                    item_works[i] = item_work;
                }
            }
            let mut work = Work {
                rotations: length - 1,
                ..Work::default()
            };
            for item_work in item_works {
                work += item_work;
            }
            return Ok(Importances { values, work });
        }
    }
    let mut prefix = stack::<A>(ctx, 1, d)?;
    prefix.as_mut_slice()[start_row] = A::narrow(C64::new(1., 0.));
    let mut prefix_support: Option<Vec<usize>> =
        (sparse_kernels && d >= 1024).then(|| vec![start_row]);
    let mut prefix_acc = ctx.allocate::<C64>(A::accumulator_len(d))?;
    let mut prefix_gathered: Option<Buffer<A>> = None;
    let mut scratch = ImportanceScratch::new(ctx, d)?;
    let mut values = Vec::with_capacity(length);
    let mut work = Work::default();
    for i in 0..length {
        let (val, item_work) = importance_at(
            ctx,
            basis,
            HamiltonianRef { h, dense, sparse },
            identity,
            (ops, theta, i),
            (prefix.as_slice(), prefix_support.as_deref()),
            &mut scratch,
        )?;
        values.push(val);
        work += item_work;
        if i + 1 < length {
            rotate_product_support(
                ctx,
                basis,
                (&ops[i..=i], &theta[i..=i]),
                (i, 1),
                ProductScratch {
                    data: &mut prefix,
                    acc: prefix_acc.as_mut_slice(),
                    gathered: &mut prefix_gathered,
                    support: &mut prefix_support,
                },
            )?;
            work.rotations += 1;
        }
    }
    Ok(Importances { values, work })
}
