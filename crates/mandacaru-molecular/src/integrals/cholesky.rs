use super::*;

/// The pivoted Cholesky of the pair matrix of `columns`: the largest residual diagonal is taken
/// until it falls to `tolerance` (or exactly `fixed_pivots`, in that order, with no scan of the
/// unused diagonal); each column is read once, when it is chosen.
pub fn cholesky_from_columns(
    ctx: &Context,
    columns: &dyn PairColumns,
    tolerance: f64,
    fixed_pivots: Option<&[usize]>,
) -> Result<Eri> {
    let ones = fixed_pivots.map(|p| vec![1; p.len()]);
    let fixed = fixed_pivots.zip(ones.as_deref());
    let orbits = factor_orbits(
        ctx,
        columns,
        &Translations::identity(columns.m()),
        tolerance,
        fixed,
    )?;
    let mut pivots = ctx.allocate::<usize>(orbits.stored.max(1))?;
    pivots.as_mut_slice()[..orbits.stored].copy_from_slice(&orbits.pivots);
    Ok(Eri::Cholesky {
        m: columns.m(),
        rank: orbits.stored,
        factors: RealSamples::Float64(orbits.factors),
        residual: orbits.residual,
        pivots,
    })
}

/// The pivoted Cholesky of the pair matrix of `columns` when `translations` leave it invariant
/// (a supercell's frame), stored once per translation orbit ([`Eri::Translated`]): at the
/// largest residual diagonal the whole orbit of its pair is taken as one block, from the one
/// column of the pair (a translate's column is the column carried by the translation). The
/// block `A` of the orbit's residual is symmetric under the translations, so the vectors
/// `C A^-1/2` of its columns `C` are translates of one another and the residual stays invariant;
/// the eigenvalues of `A` at or below `tolerance` are dropped (they leave at most that on the
/// orbit's diagonal). The memory and the columns read fall by the number of cells. `fixed`
/// replays the representative pivots and kept eigenvalue counts of an earlier factorization
/// ([`Eri::pivots`], [`Eri::kept`]) without a scan of the unused diagonal.
pub fn cholesky_by_translation_orbits(
    ctx: &Context,
    columns: &dyn PairColumns,
    translations: &Arc<Translations>,
    tolerance: f64,
    fixed: Option<(&[usize], &[usize])>,
) -> Result<Eri> {
    let orbits = factor_orbits(ctx, columns, translations, tolerance, fixed)?;
    let mut pivots = ctx.allocate::<usize>(orbits.stored.max(1))?;
    pivots.as_mut_slice()[..orbits.stored].copy_from_slice(&orbits.pivots);
    Ok(Eri::Translated {
        m: columns.m(),
        stored: orbits.stored,
        factors: orbits.factors,
        translations: translations.clone(),
        columns: orbits.columns,
        residual: orbits.residual,
        pivots,
        kept: orbits.kept,
    })
}

/// What [`factor_orbits`] gives: the stored vectors (pair-major `n x stored`), the
/// representative pivot and kept eigenvalue count of each orbit, every factor as (stored vector,
/// translation) and the largest unused diagonal (`None` for fixed pivots).
struct Orbits {
    stored: usize,
    factors: Buffer<f64>,
    pivots: Vec<usize>,
    kept: Vec<usize>,
    columns: Vec<(usize, usize)>,
    residual: Option<f64>,
}

fn factor_orbits(
    ctx: &Context,
    columns: &dyn PairColumns,
    translations: &Translations,
    tolerance: f64,
    fixed: Option<(&[usize], &[usize])>,
) -> Result<Orbits> {
    if !tolerance.is_finite() || tolerance <= 0. {
        return Err(invalid("Cholesky tolerance must be finite and positive"));
    }
    let m = columns.m();
    let n = packed_len(m)?;
    if translations.orbital.first().is_none_or(|t| t.len() != m) {
        return Err(invalid("the translations do not permute these orbitals"));
    }
    let diagonal = columns.diagonal()?;
    if diagonal.len() != n {
        return Err(invalid("the pair diagonal does not match the orbitals"));
    }
    let mut residual = ctx.allocate::<f64>(n)?;
    residual.as_mut_slice().copy_from_slice(&diagonal);
    if let Some((pivots, kept)) = fixed {
        let mut seen = vec![false; n];
        for &pivot in pivots {
            if pivot >= n || std::mem::replace(&mut seen[pivot], true) {
                return Err(invalid(
                    "fixed Coulomb pivots must be distinct orbital pairs",
                ));
            }
        }
        if kept.len() != pivots.len() {
            return Err(invalid("fixed Coulomb pivots need one kept count each"));
        }
    }
    // The translations on the packed pairs: `forward[t][a]` is pair `a` carried by `t`,
    // `back[t][a]` by its inverse.
    let cells = translations.orbital.len();
    let on_pairs = |maps: &[Vec<usize>]| -> Vec<Vec<usize>> {
        maps.iter()
            .map(|map| {
                (0..m)
                    .flat_map(|p| (0..=p).map(move |r| (p, r)))
                    .map(|(p, r)| pair(map[p], map[r]))
                    .collect()
            })
            .collect()
    };
    let (forward, back) = if cells > 1 {
        (
            on_pairs(&translations.orbital),
            on_pairs(&translations.inverse),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut factors = GrowingRows::new(ctx, n, n)?;
    let mut used = vec![false; n];
    // Each stored vector's share of the `cells` translates the update sums over (orbit size
    // over cells: a pair its stabilizer fixes is counted once).
    let mut shares = Vec::new();
    let (mut pivots, mut kept, mut factor_columns) = (Vec::new(), Vec::new(), Vec::new());
    let mut previous = ctx.allocate::<f64>(n)?;
    let mut value = ctx.allocate::<f64>(n)?;
    let mut work = ctx.allocate::<f64>(if cells > 1 { n } else { 0 })?;
    loop {
        let index = factors.count();
        let pivot = match fixed {
            Some((fixed, _)) if index == fixed.len() => break,
            Some((fixed, _)) => fixed[index],
            None if used.iter().all(|&u| u) => break,
            None => {
                let Some(pivot) = (0..n)
                    .max_by(|&a, &b| residual.as_slice()[a].total_cmp(&residual.as_slice()[b]))
                else {
                    break;
                };
                pivot
            }
        };
        let top = residual.as_slice()[pivot];
        if fixed.is_none() && (top <= tolerance || used[pivot]) {
            break;
        }
        if top <= 0. {
            return Err(invalid(
                "a Coulomb pivot has no positive residual diagonal: the pair matrix is not \
                 positive definite there",
            ));
        }
        // The orbit: the distinct translates of the pivot, the identity first.
        let mut members = vec![(0, pivot)];
        for t in 1..cells {
            let q = forward[t][pivot];
            if members.iter().all(|&(_, x)| x != q) {
                members.push((t, q));
            }
        }
        if members.iter().any(|&(_, q)| used[q]) {
            return Err(invalid(
                "fixed Coulomb pivots must lie in distinct translation orbits",
            ));
        }
        let column = columns.column(pivot)?;
        if column.len() != n {
            return Err(invalid("a pair column does not match the orbitals"));
        }
        // `previous[a] = sum_P L^P_a L^P_pivot` over every factor so far.
        if cells == 1 {
            let pivot_row = factors.row(pivot).to_vec();
            factors.apply(&pivot_row, previous.as_mut_slice());
        } else {
            previous.as_mut_slice().fill(0.);
            for map in &back {
                let weighted: Vec<f64> = factors
                    .row(map[pivot])
                    .iter()
                    .zip(&shares)
                    .map(|(v, c)| v * c)
                    .collect();
                factors.apply(&weighted, work.as_mut_slice());
                for (slot, &a) in previous.as_mut_slice().iter_mut().zip(map) {
                    *slot += work.as_slice()[a];
                }
            }
        }
        let s = members.len();
        let count = if s == 1 {
            let scale = 1. / top.sqrt();
            for a in 0..n {
                value.as_mut_slice()[a] = (column[a] - previous.as_slice()[a]) * scale;
            }
            1
        } else {
            // The residual column of the pivot, then the orbit's block from it:
            // `R[p_i, t_j p] = R[t_j^-1 p_i, p]`.
            for (slot, c) in previous.as_mut_slice().iter_mut().zip(&column) {
                *slot = c - *slot;
            }
            let r = previous.as_slice();
            let block = DMatrix::from_fn(s, s, |i, j| {
                0.5 * (r[back[members[j].0][members[i].1]] + r[back[members[i].0][members[j].1]])
            });
            let (values, vectors) = real_eigen(block)?;
            let count = match fixed {
                Some((_, kept)) => kept[index],
                None => values.iter().filter(|&&v| v > tolerance).count(),
            };
            if count == 0 || count > s || values[s - count] <= 0. {
                return Err(invalid(
                    "a translation orbit of Coulomb pivots has no positive block there",
                ));
            }
            // Column 0 of `U_k L_k^-1/2 U_k^T`, the representative's weights on the members.
            let weights: Vec<f64> = (0..s)
                .map(|j| {
                    (s - count..s)
                        .map(|l| vectors[(j, l)] * vectors[(0, l)] / values[l].sqrt())
                        .sum()
                })
                .collect();
            for a in 0..n {
                value.as_mut_slice()[a] = members
                    .iter()
                    .zip(&weights)
                    .map(|(&(t, _), w)| w * r[back[t][a]])
                    .sum();
            }
            count
        };
        let v = value.as_slice();
        for (a, slot) in residual.as_mut_slice().iter_mut().enumerate() {
            *slot -= if cells == 1 {
                v[a] * v[a]
            } else {
                members
                    .iter()
                    .map(|&(t, _)| v[back[t][a]] * v[back[t][a]])
                    .sum::<f64>()
            };
        }
        factors.push(v)?;
        shares.push(s as f64 / cells as f64);
        pivots.push(pivot);
        kept.push(count);
        for &(t, q) in &members {
            factor_columns.push((index, t));
            used[q] = true;
        }
    }
    if residual.as_slice().iter().any(|d| *d < -1e-9) {
        return Err(invalid(
            "Coulomb pair matrix is not positive semidefinite at the requested accuracy",
        ));
    }
    let stored = factors.count();
    drop((previous, value, work));
    let packed = if stored == 0 {
        ctx.allocate::<f64>(n)?
    } else {
        factors.into_row_major()?
    };
    let error = residual.as_slice().iter().copied().fold(0f64, f64::max);
    Ok(Orbits {
        stored,
        factors: packed,
        pivots,
        kept,
        columns: factor_columns,
        residual: fixed.is_none().then_some(error),
    })
}
