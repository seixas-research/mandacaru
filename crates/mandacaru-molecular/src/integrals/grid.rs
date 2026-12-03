use super::*;
use mandacaru_math::projection::{real_projector_bytes, RealProjector};
use mandacaru_math::Level;
use std::collections::BTreeMap;

/// What a PAW-LCAO supercell Hamiltonian keeps of its build (`molecular::periodic::paw`): the
/// recipe its geometry continuation rebuilds from, its valence electron count, and the column
/// source of the two-body integrals of its Lowdin frame, which [`MolecularIntegrals::eri`] factors.
pub struct PawSupercellSource {
    pub setup: Arc<mandacaru_periodic::setup::PeriodicSetup>,
    pub mesh: [usize; 3],
    pub electrons: usize,
    pub columns: Box<dyn PairColumns>,
    /// The concrete PAW-LCAO supercell Coulomb source backing `columns`, used by the analytic
    /// pair-action gradient to contract Lowdin-frame derivatives with the PAW compensation charges.
    pub coulomb: Arc<mandacaru_periodic::wannier::downfold::basis::BasisCoulomb>,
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

/// The padded transform of a Poisson solve below which the factorization stays on one lane (the
/// size from which the transform itself splits).
const LANE_POINTS: usize = mandacaru_math::fft::PARALLEL_POINTS;

/// What every lane of [`cholesky_from_grid`] reads.
struct Source<'a, T> {
    ctx: &'a Context,
    samples: &'a [T],
    /// The orbital pair of every packed index.
    indices: &'a [(usize, usize)],
    m: usize,
    points: usize,
    dv: f64,
    /// Whether the columns carry the Coulomb energy of their pair density (the fixed pivots read
    /// it as the diagonal they replay).
    exchange: bool,
}

/// The Coulomb integrals of one pair density with every pair, which depend on that pair alone
/// (not on the pivots taken before it).
struct RawColumn {
    /// `integral[i] = (pair i | pivot) dv`.
    integral: Buffer<f64>,
    /// `(pivot | pivot) dv`, when the source asks for it.
    exchange: f64,
}

/// The Poisson solver used by [`cholesky_from_grid_with_solver`].
pub(super) enum GridPoisson {
    Float64(Poisson),
    Float32(PoissonF32),
}

impl GridPoisson {
    fn padded(&self) -> [usize; 3] {
        match self {
            Self::Float64(p) => p.padded,
            Self::Float32(p) => p.padded,
        }
    }
    fn fork(&self, ctx: &Context) -> Result<Self> {
        Ok(match self {
            Self::Float64(p) => Self::Float64(p.fork(ctx)?),
            Self::Float32(p) => Self::Float32(p.fork(ctx)?),
        })
    }
    fn fork_bytes(&self) -> usize {
        match self {
            Self::Float64(p) => p.fork_bytes(),
            Self::Float32(p) => p.fork_bytes(),
        }
    }
}

/// The solver a lane transforms with: the caller's, or a fork that shares its kernel.
enum Transform<'a> {
    Parent(&'a mut GridPoisson),
    Own(Box<GridPoisson>),
}

impl Transform<'_> {
    fn solver(&mut self) -> &mut GridPoisson {
        match self {
            Self::Parent(solver) => solver,
            Self::Own(solver) => solver,
        }
    }
}

/// One lane of the factorization: its own solver workspace, its own projection workspace and its
/// own pair-density buffers, so that lanes solve side by side. Built on first use.
struct Lane<'a, T: Sample> {
    transform: Transform<'a>,
    /// The pair density of a diagonal entry (dropped after the diagonal).
    density: Option<Buffer<C64>>,
    density_f32: Option<Buffer<f32>>,
    /// The pair density of a pivot, which its Hartree potential replaces.
    field: Option<Buffer<f64>>,
    projector: Option<RealProjector<'a, T>>,
    /// The pivot the next region computes, and what it gave.
    job: usize,
    column: Option<Result<RawColumn>>,
}

impl<'a, T: Sample> Lane<'a, T> {
    fn new(transform: Transform<'a>) -> Self {
        Self {
            transform,
            density: None,
            density_f32: None,
            field: None,
            projector: None,
            job: 0,
            column: None,
        }
    }

    /// `(pair | pair)` of the pair `i` with itself: one entry of the diagonal.
    fn diagonal_entry(&mut self, source: &Source<'a, T>, i: usize) -> Result<f64> {
        let g = source.points;
        let (a, b) = source.indices[i];
        match self.transform.solver() {
            GridPoisson::Float64(solver) => {
                if self.density.is_none() {
                    self.density = Some(source.ctx.allocate::<C64>(g)?);
                }
                let density = self.density.as_mut().expect("allocated").as_mut_slice();
                for k in 0..g {
                    density[k] = C64::new(
                        source.samples[a * g + k].widen() * source.samples[b * g + k].widen(),
                        0.,
                    );
                }
                solver.quadratic_form(density)
            }
            GridPoisson::Float32(solver) => {
                let density = match self.density_f32.as_mut() {
                    Some(d) => d,
                    None => self.density_f32.insert(source.ctx.allocate::<f32>(g)?),
                }
                .as_mut_slice();
                for k in 0..g {
                    density[k] = (source.samples[a * g + k].widen()
                        * source.samples[b * g + k].widen())
                        as f32;
                }
                solver.quadratic_form_real(density)
            }
        }
    }

    /// The column of the pivot `self.job`.
    fn raw_column(&mut self, source: &Source<'a, T>) -> Result<RawColumn> {
        let (ctx, g, m) = (source.ctx, source.points, source.m);
        if self.field.is_none() {
            self.field = Some(ctx.allocate::<f64>(g)?);
        }
        if self.projector.is_none() && m >= 16 {
            self.projector = Some(RealProjector::new(ctx, source.samples, m, g)?);
        }
        let Self {
            transform,
            field,
            projector,
            job,
            ..
        } = self;
        let field = field.as_mut().expect("allocated").as_mut_slice();
        let (a, b) = source.indices[*job];
        let density =
            |k: usize| source.samples[a * g + k].widen() * source.samples[b * g + k].widen();
        for (k, value) in field.iter_mut().enumerate() {
            *value = density(k);
        }
        match transform.solver() {
            GridPoisson::Float64(solver) => solver.solve_real_in_place(field)?,
            GridPoisson::Float32(solver) => solver.solve_real_in_place_f64(field)?,
        }
        let exchange = if source.exchange {
            (0..g).map(|k| density(k) * field[k]).sum::<f64>() * source.dv
        } else {
            0.
        };
        let mut integral = ctx.allocate::<f64>(packed_len(m)?)?;
        match projector {
            Some(projector) => {
                let matrix = projector.project(field)?;
                for (i, &(p, q)) in source.indices.iter().enumerate() {
                    integral.as_mut_slice()[i] = matrix[p + q * m] * source.dv;
                }
            }
            None => {
                for (i, &(p, q)) in source.indices.iter().enumerate() {
                    integral.as_mut_slice()[i] = (0..g)
                        .map(|k| {
                            source.samples[p * g + k].widen()
                                * source.samples[q * g + k].widen()
                                * field[k]
                        })
                        .sum::<f64>()
                        * source.dv;
                }
            }
        }
        Ok(RawColumn { integral, exchange })
    }
}

/// The columns of the pivot just chosen and of the pivots that follow it, one per lane, when the
/// pivots are known in advance (`following`; a free factorization has no pivot to look ahead
/// to, and one lane). A column depends on its pivot alone, so it has the same bits whichever
/// lane computes it and whenever it is used; an error of a column is kept until its pivot is
/// taken.
fn compute_columns<'a, T: Sample>(
    source: &Source<'a, T>,
    lanes: &mut [Lane<'a, T>],
    cache: &mut BTreeMap<usize, Result<RawColumn>>,
    following: &[usize],
    pivot: usize,
) -> Result<()> {
    let mut jobs = vec![pivot];
    jobs.extend(following);
    jobs.truncate(lanes.len());
    for (lane, &job) in lanes.iter_mut().zip(&jobs) {
        lane.job = job;
        lane.column = None;
    }
    source
        .ctx
        .run_lanes(Level::Threads, &mut lanes[..jobs.len()], |_, lane| {
            lane.column = Some(lane.raw_column(source));
            Ok(())
        })?;
    for lane in lanes.iter_mut().take(jobs.len()) {
        let column = lane.column.take().expect("every lane computed its column");
        cache.insert(lane.job, column);
    }
    Ok(())
}

/// What one lane of [`cholesky_from_grid`] holds: a solver fork and the density buffer of the
/// diagonal, and for fixed pivots (`replay`), which every lane computes columns of, a field, a
/// projector and the columns it computes ahead.
fn lane_bytes(solver: &GridPoisson, m: usize, points: usize, replay: bool) -> usize {
    let n = m * (m + 1) / 2;
    let density_bytes = match solver {
        GridPoisson::Float64(_) => 16,
        GridPoisson::Float32(_) => 4,
    };
    solver
        .fork_bytes()
        .saturating_add(points.saturating_mul(density_bytes))
        .saturating_add(if replay {
            points
                .saturating_mul(8)
                .saturating_add(if m >= 16 {
                    real_projector_bytes(m, points)
                } else {
                    0
                })
                .saturating_add(n.saturating_mul(16))
        } else {
            0
        })
}

/// What the lanes give back when the factors need the memory: every lane but the first, the
/// columns they computed ahead and the extra workers of the first lane's projector. Whether
/// there was anything to give.
fn release<T: Sample>(
    lanes: &mut Vec<Lane<'_, T>>,
    cache: &mut BTreeMap<usize, Result<RawColumn>>,
) -> bool {
    let mut released = lanes.len() > 1 || !cache.is_empty();
    lanes.truncate(1);
    cache.clear();
    if let Some(projector) = lanes[0].projector.as_mut() {
        released |= projector.release_extra_workspaces();
    }
    released
}

/// Pivoted Cholesky using individual Coulomb columns. Neither the pair matrix
/// nor a four-index tensor is allocated, including during factorization.
///
/// The diagonal (one Hartree energy per pair) and the Coulomb column of each pivot are the work,
/// and each depends on its pair density alone. The diagonal runs on the lanes of the context,
/// each with its own solver workspace; the columns of fixed pivots, known in advance, run a
/// lane each. A free pivot is chosen from the diagonal that the columns taken so far leave, so
/// those columns follow one another, each solve and projection on every worker. The
/// factorization is the same for any number of lanes.
#[allow(dead_code)]
pub(crate) fn cholesky_from_grid<T: Sample>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[T],
    m: usize,
    tolerance: f64,
    solver: &mut Poisson,
    fixed_pivots: Option<&[usize]>,
) -> Result<Eri> {
    let mut wrapped = GridPoisson::Float64(solver.fork(ctx)?);
    cholesky_from_grid_with_solver(ctx, grid, samples, m, tolerance, &mut wrapped, fixed_pivots)
}

pub(super) fn cholesky_from_grid_with_solver<T: Sample>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[T],
    m: usize,
    tolerance: f64,
    solver: &mut GridPoisson,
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
    let total = fixed_pivots.map_or(n, |p| p.len());
    let mut diagonal = ctx.allocate::<f64>(n)?;
    let _index_memory = ctx.reserve(product(&[n, 32])?)?;
    let indices: Vec<_> = (0..m).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
    let source = Source {
        ctx,
        samples,
        indices: &indices,
        m,
        points: g,
        dv: grid.index.dv(),
        exchange: fixed_pivots.is_some(),
    };
    // The lanes: as many as the context's width (one without a pool, and for a transform too
    // small to split) that the free memory holds twice over, so that the factors still have room
    // to grow, never refusing a layout: fewer lanes run when fewer fit. Each lane's workspace is
    // `per_lane`: a solver fork and the density buffer of the diagonal, and for fixed pivots,
    // which every lane computes columns of, a field, a projector and the columns it computes
    // ahead.
    let lane_count = if product(&solver.padded())? < LANE_POINTS {
        1
    } else {
        ctx.lanes(Level::Threads, total.max(1))
    };
    let per_lane = lane_bytes(solver, m, g, fixed_pivots.is_some());
    let lane_count = lane_count
        .min(ctx.free_budget_bytes() / 2 / per_lane.max(1))
        .max(1);
    // The factors' rows grow in one allocation whose room is read from the free budget now,
    // before the lanes take theirs: the lanes are given back when the factors need the memory,
    // and the room they held must not have been cut from the factors.
    let mut factors = GrowingRows::<'_, T>::new(ctx, n)?;
    let forks = (1..lane_count)
        .map(|_| solver.fork(ctx))
        .collect::<Result<Vec<_>>>()?;
    let mut lanes = vec![Lane::new(Transform::Parent(solver))];
    lanes.extend(
        forks
            .into_iter()
            .map(|fork| Lane::new(Transform::Own(Box::new(fork)))),
    );
    let mut max_initial_diag = 0f64;
    if fixed_pivots.is_none() {
        let values = ctx.map_tasks(Level::Threads, &mut lanes, n, |lane, i| {
            lane.diagonal_entry(&source, i)
        })?;
        diagonal.as_mut_slice().copy_from_slice(&values);
        max_initial_diag = diagonal.as_slice().iter().copied().fold(0f64, f64::max);
        // The pivot of a free factorization follows from the column before it: one pivot at a
        // time, on the driving thread with every worker in each solve and projection, and the
        // memory of the other lanes goes back.
        lanes.truncate(1);
        lanes[0].density = None;
        lanes[0].density_f32 = None;
    }
    let (effective_tol, psd_slack) = match T::PRECISION {
        Precision::Float64 => (tolerance, -1e-9),
        Precision::Float32 => (tolerance.max(1e-7), -(1e-5 * max_initial_diag.max(1.0))),
    };
    // The columns grow as the rows of one allocation (`GrowingRows`), so the pair-major factors
    // are made in place at the end and never exist beside a second copy of themselves.
    let mut pivots = ctx.allocate::<usize>(total)?;
    let mut cache = BTreeMap::new();
    loop {
        if factors.count() == total {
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
        if fixed_pivots.is_none() && maximum <= effective_tol {
            break;
        }
        pivots.as_mut_slice()[factors.count()] = pivot;
        let raw = loop {
            if !cache.contains_key(&pivot) {
                let following = fixed_pivots.map_or(&[][..], |p| &p[factors.count() + 1..]);
                compute_columns(&source, &mut lanes, &mut cache, following, pivot)?;
            }
            match cache.remove(&pivot).expect("the column was computed") {
                // A lane that ran out of memory is not final: the other lanes give theirs back
                // and the pivot is computed again on the one that stays.
                Err(mandacaru_math::Error::Budget { .. }) if release(&mut lanes, &mut cache) => {}
                column => break column?,
            }
        };
        if fixed_pivots.is_some() {
            maximum = raw.exchange
                - factors
                    .row(pivot)
                    .iter()
                    .map(|c| c.widen().powi(2))
                    .sum::<f64>();
        }
        if !maximum.is_finite() || maximum <= 0. {
            return Err(invalid(
                "a retained Coulomb pivot lost positive rank at the displaced geometry",
            ));
        }
        let mut column = match ctx.allocate::<T>(n) {
            Err(mandacaru_math::Error::Budget { .. }) if release(&mut lanes, &mut cache) => {
                ctx.allocate::<T>(n)?
            }
            allocation => allocation?,
        };
        for i in 0..n {
            let previous = factors
                .row(i)
                .iter()
                .zip(factors.row(pivot))
                .map(|(a, b)| a.widen() * b.widen())
                .sum::<f64>();
            let rounded = T::narrow((raw.integral.as_slice()[i] - previous) / maximum.sqrt());
            column.as_mut_slice()[i] = rounded;
            if fixed_pivots.is_none() {
                let value = rounded.widen();
                diagonal.as_mut_slice()[i] -= value * value;
            }
        }
        drop(raw);
        match factors.push(column.as_slice()) {
            Err(mandacaru_math::Error::Budget { .. }) if release(&mut lanes, &mut cache) => {
                factors.push(column.as_slice())?
            }
            pushed => pushed?,
        }
    }
    if diagonal
        .as_slice()
        .iter()
        .any(|v| !v.is_finite() || *v < psd_slack)
    {
        return Err(invalid(
            "Coulomb operator is not positive semidefinite at this grid accuracy",
        ));
    }
    let residual = fixed_pivots
        .is_none()
        .then(|| diagonal.as_slice().iter().copied().fold(0f64, f64::max));
    let rank = factors.count();
    // The lanes' workspaces are no longer needed while the factors are packed pair-major.
    drop(lanes);
    drop(cache);
    let factors = if rank == 0 {
        T::into_samples(ctx.allocate::<T>(0)?)
    } else {
        T::into_samples(factors.into_row_major()?)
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

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_math::SpatialGrid;

    const M: usize = 50;
    const POINTS: usize = 16;

    /// `M` functions of white noise on a cube of `POINTS` points a side: every pair product is its
    /// own direction, so the pair matrix has full rank and the factors fill their rows.
    fn noise() -> Vec<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..M * POINTS.pow(3))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    fn grid() -> SpatialGrid {
        SpatialGrid::new(
            [POINTS; 3],
            [0.; 3],
            [0.4, 0., 0., 0., 0.4, 0., 0., 0., 0.4],
            false,
        )
        .unwrap()
    }

    /// The factors, the pivots and the context's reservation peak of the pivoted Cholesky of the
    /// noise on a context of `threads` workers and `limit` bytes, free or replaying `fixed`.
    fn factor(
        threads: usize,
        limit: usize,
        fixed: Option<&[usize]>,
    ) -> (Vec<f64>, Vec<usize>, usize, usize) {
        let ctx = Context::new(Some(threads), limit).unwrap();
        let (grid, samples) = (grid(), noise());
        let mut solver = GridPoisson::Float64(Poisson::isolated(&ctx, &grid).unwrap());
        assert!(product(&solver.padded()).unwrap() >= LANE_POINTS);
        let before = ctx.free_budget_bytes();
        let lane = lane_bytes(&solver, M, POINTS.pow(3), fixed.is_some());
        let Eri::Cholesky {
            rank,
            factors,
            pivots,
            ..
        } = cholesky_from_grid_with_solver(&ctx, &grid, &samples, M, 1e-8, &mut solver, fixed)
            .unwrap()
        else {
            panic!("a Cholesky factorization");
        };
        let rank_pivots = pivots.as_slice()[..rank].to_vec();
        let values = factors.rows().float64().unwrap().to_vec();
        // The lanes the free memory held when the factorization chose them.
        let lanes = (before.saturating_sub(40 * packed_len(M).unwrap()) / 2 / lane).max(1);
        (values, rank_pivots, ctx.memory_peak(), lanes)
    }

    #[test]
    fn lanes_that_the_factors_need_the_memory_of_are_given_back_and_the_factors_do_not_change() {
        let (free, pivots, ..) = factor(1, 1 << 30, None);
        assert_eq!(pivots.len(), packed_len(M).unwrap());
        let (one_lane, one_pivots, p_one, _) = factor(1, 1 << 30, Some(&pivots));
        let (two_lanes, _, p_two, lanes) = factor(2, 1 << 30, Some(&pivots));
        assert_eq!(one_lane, two_lanes, "the factors depend on the lane count");
        assert_eq!(one_pivots, pivots);
        assert!(
            lanes >= 2 && p_two > p_one,
            "two lanes held no more than one"
        );
        // A budget that holds the factors and one lane, with room for half of a second one: both
        // lanes are built (the cut counts what is free before the factors grow), the factors
        // outgrow what the lanes left, and the run finishes only by giving the second lane back
        // and computing its column again on the first.
        let limit = p_one + (p_two - p_one) / 2;
        let (tight, tight_pivots, peak, lanes) = factor(2, limit, Some(&pivots));
        assert!(
            lanes >= 2,
            "the budget cut the lanes to one before the factors grew"
        );
        assert!(peak <= limit && limit < p_two);
        assert_eq!(tight_pivots, pivots);
        assert_eq!(
            tight.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            one_lane.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "a run that gave its lanes back differs from one that did not"
        );
        assert_eq!(free.len(), one_lane.len());
    }
}
