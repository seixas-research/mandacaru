use super::*;

/// What a PAW-LCAO supercell Hamiltonian keeps of its build (`molecular::periodic::paw`): the
/// recipe its geometry continuation rebuilds from, its valence electron count, and the column
/// source of the two-body integrals of its Lowdin frame, which [`MolecularIntegrals::eri`] factors.
pub struct PawSupercellSource {
    pub setup: Arc<mandacaru_periodic::setup::PeriodicSetup>,
    pub mesh: [usize; 3],
    pub electrons: usize,
    pub columns: Box<dyn PairColumns>,
    /// The grid tables and the PAW setup the columns are built on (the same objects, shared, not
    /// copies): the analytic force's pair engine of this supercell reads them instead of building
    /// its own.
    pub engine: mandacaru_periodic::wannier::downfold::SupercellEngine,
    /// The part of the pair integrals the columns leave out (the one-center remainder, not
    /// positive semidefinite), added to their Cholesky factors as an augmentation.
    pub correction: Arc<PairCorrection>,
    /// The largest departure of `<phi_p|S|phi_q>` (grid and projectors) from the identity.
    pub metric_error: f64,
    /// The supercell's lattice translations on its functions, which leave the pair matrix
    /// invariant: its factors are stored per translation orbit.
    pub translations: Arc<Translations>,
    /// The spin-orbit term of a spin-orbit dataset in the orthonormal frame, `2m x 2m`,
    /// `(I_2 x L)^T h^SO (I_2 x L)` ([`super::spinor_dft::spin_orbit_term`]); `None` otherwise.
    pub spin_orbit: Option<Arc<DMatrix<mandacaru_math::C64>>>,
}
/// The lattice-summed electrostatics of a periodic cell, built by `molecular::periodic`.
pub(crate) struct PeriodicElectrostatics {
    /// Zero-mean Ewald potential of the ion lattice on the grid (what an electron feels).
    pub external: Buffer<f64>,
    /// Ion-ion Ewald energy of the cell.
    pub ions: f64,
    /// `1/2 N_e v_M` for the neutral cell.
    pub madelung: f64,
    pub supercell: Arc<crate::periodic::Supercell>,
}
pub fn pair_integrals<T: Sample>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[T],
    m: usize,
) -> Result<Eri> {
    pair_integrals_with_solver(ctx, grid, samples, m, &mut Poisson::isolated(ctx, grid)?)
}
/// Pivoted Cholesky using individual Coulomb columns. Neither the pair matrix
/// nor a four-index tensor is allocated, including during factorization.
pub(crate) fn cholesky_from_grid<T: Sample>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[T],
    m: usize,
    tolerance: f64,
    solver: &mut Poisson,
    fixed_pivots: Option<&[usize]>,
) -> Result<Eri> {
    if m == 0
        || samples.len() != product(&[m, grid.index.points()])?
        || !tolerance.is_finite()
        || tolerance <= 0.
    {
        return Err(invalid("invalid grid Cholesky dimensions or tolerance"));
    }
    let n = packed_len(m)?;
    if let Some(pivots) = fixed_pivots {
        let _validation_memory = ctx.reserve(n)?;
        let mut seen = vec![false; n];
        for &pivot in pivots {
            if pivot >= n || seen[pivot] {
                return Err(invalid(
                    "fixed Coulomb pivots must be distinct orbital pairs",
                ));
            }
            seen[pivot] = true;
        }
    }
    let _stage = ctx.stage("Cholesky pivots");
    let g = grid.index.points();
    let mut diagonal = ctx.allocate::<f64>(n)?;
    let mut rho = ctx.allocate::<C64>(g)?;
    let mut potential = ctx.allocate::<C64>(g)?;
    let _index_memory = ctx.reserve(product(&[n, 32])?)?;
    let mut projector = if m >= 16 {
        Some(mandacaru_math::projection::RealProjector::new(
            ctx, samples, m, g,
        )?)
    } else {
        None
    };
    let mut field = if projector.is_some() {
        Some(ctx.allocate::<f64>(g)?)
    } else {
        None
    };
    let indices: Vec<_> = (0..m).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
    if fixed_pivots.is_none() {
        for (i, &(a, b)) in indices.iter().enumerate() {
            for k in 0..g {
                rho.as_mut_slice()[k] =
                    C64::new(samples[a * g + k].widen() * samples[b * g + k].widen(), 0.);
            }
            diagonal.as_mut_slice()[i] = solver.quadratic_form(rho.as_slice())?;
        }
    }
    // The columns grow as the rows of one allocation (`GrowingRows`), so the pair-major factors
    // are made in place at the end and never exist beside a second copy of themselves.
    let mut factors = GrowingRows::new(ctx, n)?;
    let mut pivots = ctx.allocate::<usize>(fixed_pivots.map_or(n, |p| p.len()))?;
    loop {
        if factors.count() == fixed_pivots.map_or(n, |p| p.len()) {
            break;
        }
        let pivot = match fixed_pivots {
            Some(p) => p[factors.count()],
            None => {
                let Some(pivot) = (0..n)
                    .max_by(|&a, &b| diagonal.as_slice()[a].total_cmp(&diagonal.as_slice()[b]))
                else {
                    break;
                };
                pivot
            }
        };
        let mut maximum = diagonal.as_slice()[pivot];
        if fixed_pivots.is_none() && maximum <= tolerance {
            break;
        }
        pivots.as_mut_slice()[factors.count()] = pivot;
        let (a, b) = indices[pivot];
        for k in 0..g {
            rho.as_mut_slice()[k] =
                C64::new(samples[a * g + k].widen() * samples[b * g + k].widen(), 0.);
        }
        solver.solve_into(rho.as_slice(), potential.as_mut_slice())?;
        if fixed_pivots.is_some() {
            maximum = rho
                .as_slice()
                .iter()
                .zip(potential.as_slice())
                .map(|(r, v)| r.re * v.re)
                .sum::<f64>()
                * grid.index.dv()
                - factors.row(pivot).iter().map(|c| c.powi(2)).sum::<f64>();
        }
        if !maximum.is_finite() || maximum <= 0. {
            return Err(invalid(
                "a retained Coulomb pivot lost positive rank at the displaced geometry",
            ));
        }
        let mut column = match ctx.allocate::<f64>(n) {
            Err(mandacaru_math::Error::Budget { .. })
                if projector
                    .as_mut()
                    .is_some_and(|p| p.release_extra_workspaces()) =>
            {
                ctx.allocate::<f64>(n)?
            }
            allocation => allocation?,
        };
        let projected = if let (Some(projector), Some(field)) = (projector.as_mut(), field.as_mut())
        {
            for (value, potential) in field.as_mut_slice().iter_mut().zip(potential.as_slice()) {
                *value = potential.re;
            }
            Some(projector.project(field.as_slice())?)
        } else {
            None
        };
        for (i, &(p, q)) in indices.iter().enumerate() {
            let integral = projected.map_or_else(
                || {
                    (0..g)
                        .map(|k| {
                            samples[p * g + k].widen()
                                * samples[q * g + k].widen()
                                * potential.as_slice()[k].re
                        })
                        .sum::<f64>()
                },
                |matrix| matrix[p + q * m],
            ) * grid.index.dv();
            let previous = factors
                .row(i)
                .iter()
                .zip(factors.row(pivot))
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let value = (integral - previous) / maximum.sqrt();
            column.as_mut_slice()[i] = value;
            if fixed_pivots.is_none() {
                diagonal.as_mut_slice()[i] -= value * value;
            }
        }
        match factors.push(column.as_slice()) {
            Err(mandacaru_math::Error::Budget { .. })
                if projector
                    .as_mut()
                    .is_some_and(|p| p.release_extra_workspaces()) =>
            {
                factors.push(column.as_slice())?
            }
            pushed => pushed?,
        }
    }
    if diagonal
        .as_slice()
        .iter()
        .any(|v| !v.is_finite() || *v < -1e-9)
    {
        return Err(invalid(
            "Coulomb operator is not positive semidefinite at this grid accuracy",
        ));
    }
    let residual = fixed_pivots
        .is_none()
        .then(|| diagonal.as_slice().iter().copied().fold(0f64, f64::max));
    let rank = factors.count();
    // Projection scratch is no longer needed while the factors are packed pair-major.
    drop(projector);
    drop(field);
    drop(rho);
    drop(potential);
    let factors = if rank == 0 {
        ctx.allocate::<f64>(0)?
    } else {
        factors.into_row_major()?
    };
    Ok(Eri::Cholesky {
        m,
        rank,
        factors,
        residual,
        pivots,
    })
}
pub(crate) fn pair_integrals_with_solver<T: Sample>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[T],
    m: usize,
    poisson: &mut Poisson,
) -> Result<Eri> {
    let g = grid.index.points();
    if samples.len() != product(&[m, g])? || m == 0 {
        return Err(invalid("orbital samples must match the molecular grid"));
    }
    let n = packed_len(m)?;
    let mut values = ctx.allocate(packed_len(n)?)?;
    let mut density = ctx.allocate::<C64>(g)?;
    let mut potential = ctx.allocate::<C64>(g)?;
    for b in 0..m {
        for d in 0..=b {
            let bd = pair(b, d);
            for k in 0..g {
                density.as_mut_slice()[k] =
                    C64::new(samples[b * g + k].widen() * samples[d * g + k].widen(), 0.);
            }
            poisson.solve_into(density.as_slice(), potential.as_mut_slice())?;
            for a in 0..m {
                for c in 0..=a {
                    let ac = pair(a, c);
                    if ac > bd {
                        continue;
                    }
                    let integral: f64 = (0..g)
                        .map(|k| {
                            samples[a * g + k].widen()
                                * samples[c * g + k].widen()
                                * potential.as_slice()[k].re
                        })
                        .sum();
                    values.as_mut_slice()[pair(ac, bd)] = integral * grid.index.dv();
                }
            }
        }
    }
    Ok(Eri::Packed { m, values })
}
pub(crate) fn laplacian_of(
    ctx: &Context,
    grid: &SpatialGrid,
    kinetic: &str,
    field: &[f64],
) -> Result<Buffer<f64>> {
    if kinetic == "spectral" {
        spectral_laplacian(ctx, grid, field)
    } else {
        mandacaru_math::kernels::laplacian(ctx, &grid.index, 1, field)
    }
}
/// Kinetic matrix `t[a * m + b] = -1/2 <psi_a, laplacian psi_b>` of exact
/// float64 orbitals for a float32 stack, whose stored rows would put a
/// rounding error of 1e-7 relative on each side. Laplacian rows are resident
/// one third of the orbitals at a time (about 2.7 stack-lengths of float64 per
/// third), and the other side is re-evaluated in point blocks. Pairs with the
/// row group at or below the Laplacian group are computed once and mirrored.
pub(super) fn exact_kinetic(
    ctx: &Context,
    basis: &Basis,
    grid: &SpatialGrid,
    kinetic: &str,
    t: &mut [f64],
) -> Result<()> {
    let m = basis.orbitals.len();
    let g = grid.index.points();
    let group = m.div_ceil(3).max(1);
    let stride = g.min(SampleBlocks::BLOCK);
    let mut laplacians = ctx.allocate::<f64>(product(&[group, g])?)?;
    let mut row = ctx.allocate::<f64>(g)?;
    let mut block = ctx.allocate::<f64>(product(&[group, stride])?)?;
    let mut raw = vec![0.; group];
    for b0 in (0..m).step_by(group) {
        let nb = group.min(m - b0);
        for j in 0..nb {
            for (k, value) in row.as_mut_slice().iter_mut().enumerate() {
                *value = basis.orbitals[b0 + j].evaluate(grid.point(k));
            }
            let lap = laplacian_of(ctx, grid, kinetic, row.as_slice())?;
            laplacians.as_mut_slice()[j * g..(j + 1) * g].copy_from_slice(lap.as_slice());
        }
        for a0 in (0..=b0).step_by(group) {
            let na = group.min(m - a0);
            for start in (0..g).step_by(stride) {
                let count = stride.min(g - start);
                for i in 0..count {
                    basis.evaluate_at(a0, grid.point(start + i), &mut raw[..na]);
                    for (a, value) in raw[..na].iter().enumerate() {
                        block.as_mut_slice()[a * stride + i] = *value;
                    }
                }
                for a in 0..na {
                    let left = &block.as_slice()[a * stride..a * stride + count];
                    for j in 0..nb {
                        let right = &laplacians.as_slice()[j * g + start..j * g + start + count];
                        let mut sum = t[(a0 + a) * m + b0 + j];
                        for i in 0..count {
                            sum += left[i] * right[i];
                        }
                        t[(a0 + a) * m + b0 + j] = sum;
                    }
                }
            }
        }
    }
    let scale = -0.5 * grid.index.dv();
    for (a, b) in (0..m).flat_map(|a| (0..m).map(move |b| (a, b))) {
        if a / group <= b / group {
            t[a * m + b] *= scale;
        }
    }
    // Mirror the pairs that were evaluated with the left orbital in an
    // earlier group than the Laplacian row.
    for a in 0..m {
        for b in 0..m {
            if a / group < b / group {
                t[b * m + a] = t[a * m + b];
            }
        }
    }
    Ok(())
}
/// The exact float64 values of all orbitals on a block of grid points. A
/// float64 stack IS the exact value, so its block is widened from storage; a
/// float32 stack has already been rounded, so the block is re-evaluated from
/// the orbitals. Everything that must not inherit rounding noise (overlap,
/// potential, the orthonormal rows) reads this, never the stored float32 rows.
pub(super) struct ExactBlocks<'a> {
    basis: &'a Basis,
    grid: &'a SpatialGrid,
    pub(super) stride: usize,
    points: usize,
    raw: Vec<f64>,
    source: ExactSource<'a>,
}
pub(super) enum ExactSource<'a> {
    Stored(SampleBlocks<'a>),
    Evaluated(Buffer<f64>),
}
impl<'a> ExactBlocks<'a> {
    pub(super) fn new(
        ctx: &Context,
        basis: &'a Basis,
        grid: &'a SpatialGrid,
        samples: &'a RealSamples,
    ) -> Result<Self> {
        let (m, points) = (basis.orbitals.len(), grid.index.points());
        let stride = points.min(SampleBlocks::BLOCK);
        let source = match samples.precision() {
            Precision::Float64 => ExactSource::Stored(SampleBlocks::new(ctx, samples, m, points)?),
            Precision::Float32 => ExactSource::Evaluated(ctx.allocate(product(&[m, stride])?)?),
        };
        Ok(Self {
            basis,
            grid,
            stride,
            points,
            raw: vec![0.; m],
            source,
        })
    }
    /// Orbital `a` of the loaded block is at `a * stride`; returns the point
    /// count and all values.
    pub(super) fn load(&mut self, start: usize) -> Result<(usize, &[f64])> {
        let count = self.stride.min(self.points - start);
        match &mut self.source {
            ExactSource::Stored(blocks) => {
                blocks.load(start)?;
                Ok((count, blocks.values()))
            }
            ExactSource::Evaluated(block) => {
                for i in 0..count {
                    self.basis
                        .evaluate_at(0, self.grid.point(start + i), &mut self.raw);
                    for (a, value) in self.raw.iter().enumerate() {
                        block.as_mut_slice()[a * self.stride + i] = *value;
                    }
                }
                Ok((count, block.as_slice()))
            }
        }
    }
}
