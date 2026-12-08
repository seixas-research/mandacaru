use super::*;
use mandacaru_math::projection::{real_projector_bytes, RealProjector};
use mandacaru_math::Level;
use mandacaru_models::grid_xc::chunked_sum;
use mandacaru_transport::Ranks;
use std::collections::BTreeMap;
use std::ops::Range;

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
struct Source<'a, R> {
    ctx: &'a Context,
    samples: &'a [R],
    /// The orbital pair of every packed index.
    indices: &'a [(usize, usize)],
    m: usize,
    points: usize,
    dv: R,
    /// Whether the columns carry the Coulomb energy of their pair density (the fixed pivots read
    /// it as the diagonal they replay).
    exchange: bool,
}

/// The Coulomb integrals of one pair density with every pair, which depend on that pair alone
/// (not on the pivots taken before it).
struct RawColumn<R: MolecularReal> {
    /// `integral[i] = (pair i | pivot) dv`.
    integral: Buffer<R>,
    /// `(pivot | pivot) dv`, when the source asks for it.
    exchange: R,
}

/// The Poisson solver of a molecular grid: the one [`cholesky_from_grid_with_solver`] solves its
/// pivots with and the Kohn-Sham Hartree term solves the density with.
pub(crate) enum GridPoisson {
    Float64(Poisson<f64>),
    Float32(Poisson<f32>),
}

impl GridPoisson {
    /// The isolated-molecule solver of `precision`: the float32 one transforms and convolves in
    /// float32 (`Poisson<f32>`).
    pub(crate) fn isolated(
        ctx: &Context,
        grid: &SpatialGrid,
        precision: Precision,
    ) -> Result<Self> {
        Ok(match precision {
            Precision::Float64 => Self::Float64(Poisson::isolated(ctx, grid)?),
            Precision::Float32 => Self::Float32(Poisson::<f32>::isolated(ctx, grid)?),
        })
    }

    /// The potential `out` of the density `rho` (both complex float64 on the grid). The float32
    /// solver narrows the density once, solves in float32 and widens the potential once.
    pub(crate) fn solve_into(&mut self, ctx: &Context, rho: &[C64], out: &mut [C64]) -> Result<()> {
        match self {
            Self::Float64(solver) => solver.solve_into(rho, out),
            Self::Float32(solver) => {
                if out.len() != rho.len() {
                    return Err(invalid("Poisson output must match its density"));
                }
                let mut density = ctx.allocate::<num_complex::Complex32>(rho.len())?;
                let mut potential = ctx.allocate::<num_complex::Complex32>(rho.len())?;
                for (narrow, wide) in density.as_mut_slice().iter_mut().zip(rho) {
                    *narrow = num_complex::Complex32::new(wide.re as f32, wide.im as f32);
                }
                solver.solve_into(density.as_slice(), potential.as_mut_slice())?;
                for (wide, narrow) in out.iter_mut().zip(potential.as_slice()) {
                    *wide = C64::new(f64::from(narrow.re), f64::from(narrow.im));
                }
                Ok(())
            }
        }
    }
}

/// The solver a lane transforms with: the caller's, or a fork that shares its kernel.
enum Transform<'a, R: MolecularReal> {
    Parent(&'a mut Poisson<R>),
    Own(Box<Poisson<R>>),
}

impl<R: MolecularReal> Transform<'_, R> {
    fn solver(&mut self) -> &mut Poisson<R> {
        match self {
            Self::Parent(solver) => solver,
            Self::Own(solver) => solver,
        }
    }
}

/// One lane of the factorization: its own solver workspace, its own projection workspace and its
/// own pair-density buffers, so that lanes solve side by side. Built on first use.
struct Lane<'a, R: MolecularReal> {
    transform: Transform<'a, R>,
    /// The pair density of a diagonal entry (dropped after the diagonal).
    density: Option<Buffer<R>>,
    /// The pair density of a pivot, which its Hartree potential replaces.
    field: Option<Buffer<R>>,
    projector: Option<RealProjector<'a, R>>,
    /// The pivot the next region computes, and what it gave.
    job: usize,
    column: Option<Result<RawColumn<R>>>,
}

impl<'a, R: MolecularReal> Lane<'a, R> {
    fn new(transform: Transform<'a, R>) -> Self {
        Self {
            transform,
            density: None,
            field: None,
            projector: None,
            job: 0,
            column: None,
        }
    }

    /// `(pair | pair)` of the pair `i` with itself: one entry of the diagonal.
    fn diagonal_entry(&mut self, source: &Source<'a, R>, i: usize) -> Result<R> {
        let g = source.points;
        let (a, b) = source.indices[i];
        if self.density.is_none() {
            self.density = Some(source.ctx.allocate::<R>(g)?);
        }
        let density = self.density.as_mut().expect("allocated").as_mut_slice();
        for k in 0..g {
            density[k] = source.samples[a * g + k] * source.samples[b * g + k];
        }
        // TEMPORARY (px87c measurement): the float32 reciprocal-space sum of `quadratic_form_real`
        // is off by up to 1.1e-3 relative on benzene (measured against float64: 2e-4 to 1.1e-3,
        // while a solve and a real-space sum are 1e-7), which makes the diagonal disagree with the
        // columns; to be removed when the Poisson quadratic form sums in runs.
        if R::SUM_CHUNK == 1 {
            return self.transform.solver().quadratic_form_real(density);
        }
        if self.field.is_none() {
            self.field = Some(source.ctx.allocate::<R>(g)?);
        }
        let field = self.field.as_mut().expect("allocated").as_mut_slice();
        field.copy_from_slice(density);
        self.transform.solver().solve_real_in_place(field)?;
        Ok(chunked_sum((0..g).map(|k| density[k] * field[k])) * source.dv)
    }

    /// The column of the pivot `self.job`.
    fn raw_column(&mut self, source: &Source<'a, R>) -> Result<RawColumn<R>> {
        let (ctx, g, m) = (source.ctx, source.points, source.m);
        if self.field.is_none() {
            self.field = Some(ctx.allocate::<R>(g)?);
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
        let density = |k: usize| source.samples[a * g + k] * source.samples[b * g + k];
        for (k, value) in field.iter_mut().enumerate() {
            *value = density(k);
        }
        transform.solver().solve_real_in_place(field)?;
        let exchange = if source.exchange {
            chunked_sum((0..g).map(|k| density(k) * field[k])) * source.dv
        } else {
            R::ZERO
        };
        let mut integral = ctx.allocate::<R>(packed_len(m)?)?;
        match projector {
            Some(projector) => {
                let matrix = projector.project(field)?;
                for (i, &(p, q)) in source.indices.iter().enumerate() {
                    integral.as_mut_slice()[i] = matrix[p + q * m] * source.dv;
                }
            }
            None => {
                for (i, &(p, q)) in source.indices.iter().enumerate() {
                    let (left, right) = (&source.samples[p * g..], &source.samples[q * g..]);
                    integral.as_mut_slice()[i] =
                        chunked_sum((0..g).map(|k| left[k] * right[k] * field[k])) * source.dv;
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
fn compute_columns<'a, R: MolecularReal>(
    source: &Source<'a, R>,
    lanes: &mut [Lane<'a, R>],
    cache: &mut BTreeMap<usize, Result<RawColumn<R>>>,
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
fn lane_bytes<R: MolecularReal>(
    solver: &Poisson<R>,
    m: usize,
    points: usize,
    replay: bool,
) -> usize {
    let n = m * (m + 1) / 2;
    let width = std::mem::size_of::<R>();
    solver
        .fork_bytes()
        .saturating_add(points.saturating_mul(width))
        .saturating_add(if replay {
            points
                .saturating_mul(width)
                .saturating_add(if m >= 16 {
                    real_projector_bytes::<R>(m, points)
                } else {
                    0
                })
                .saturating_add(n.saturating_mul(2 * width))
        } else {
            0
        })
}

/// What the lanes give back when the factors need the memory: every lane but the first, the
/// columns they computed ahead and the extra workers of the first lane's projector. Whether
/// there was anything to give.
fn release<R: MolecularReal>(
    lanes: &mut Vec<Lane<'_, R>>,
    cache: &mut BTreeMap<usize, Result<RawColumn<R>>>,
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
pub(crate) fn cholesky_from_grid<R: MolecularReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[R],
    m: usize,
    tolerance: f64,
    solver: &mut Poisson<R>,
    fixed_pivots: Option<&[usize]>,
) -> Result<Eri<R>> {
    let mut forked = solver.fork(ctx)?;
    cholesky_from_grid_with_solver(ctx, grid, samples, m, tolerance, &mut forked, fixed_pivots)
}

pub(super) fn cholesky_from_grid_with_solver<R: MolecularReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[R],
    m: usize,
    tolerance: f64,
    solver: &mut Poisson<R>,
    fixed_pivots: Option<&[usize]>,
) -> Result<Eri<R>> {
    let Factorization {
        rank,
        factors,
        residual,
        pivots,
        ..
    } = factorize(
        ctx,
        grid,
        samples,
        m,
        tolerance,
        solver,
        fixed_pivots,
        Ranks::whole(),
    )?;
    let factors = if rank == 0 {
        R::into_samples(ctx.allocate::<R>(0)?)
    } else {
        R::into_samples(factors.into_row_major()?)
    };
    Ok(Eri::Cholesky {
        m,
        rank,
        factors,
        residual,
        pivots,
    })
}

/// What a pivoted Cholesky leaves one rank: the pivots (every rank has the same ones), and the
/// rows of the factors it computed, the pair rows `rows` of the `n` packed pairs, each with
/// `rank` entries.
pub(crate) struct Factorization<'a, R: MolecularReal> {
    pub(crate) rank: usize,
    /// The packed pairs whose rows this rank holds.
    pub(crate) rows: Range<usize>,
    pub(crate) factors: GrowingRows<'a, R>,
    /// The largest unused diagonal of a free factorization (`None` for fixed pivots).
    pub(crate) residual: Option<R>,
    pub(crate) pivots: Buffer<usize>,
}

/// The pivoted Cholesky of the pair matrix of `samples`, the packed pairs split across `ranks`:
/// rank `r` of `p` owns the contiguous block `ranks.block(0..n)` of the `n` packed pairs, computes
/// their diagonal and holds their rows of the factors, so the memory of the factors and the work
/// of the diagonal and of the row updates fall with the share.
///
/// The pivots are the single process's, in its order. The Coulomb column of a pivot is formed by
/// every rank (one solve and one projection, which do not split) and each rank reads only its
/// rows of it; the one sum a pivot adds up, the sequential dot product of a row with the pivot's
/// row, is done by the rank that owns the row with the whole pivot row (broadcast by its owner),
/// so no sum is regrouped and every number is the one a single process forms. Per pivot the
/// ranks exchange one candidate each (the largest residual diagonal of their rows, in the
/// serial order of ties) and the pivot's row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factorize<'a, R: MolecularReal>(
    ctx: &'a Context,
    grid: &SpatialGrid,
    samples: &[R],
    m: usize,
    tolerance: f64,
    solver: &mut Poisson<R>,
    fixed_pivots: Option<&[usize]>,
    ranks: Ranks<'_>,
) -> Result<Factorization<'a, R>> {
    if m == 0
        || samples.len() != product(&[m, grid.index.points()])?
        || !tolerance.is_finite()
        || tolerance <= 0.
    {
        return Err(invalid("invalid grid Cholesky dimensions or tolerance"));
    }
    let n = packed_len(m)?;
    if !ranks.is_whole() {
        // Refused alike by every rank, before the first message, from what every rank is given.
        if fixed_pivots.is_some() {
            return Err(mandacaru_math::Error::Unsupported(
                "fixed Coulomb pivots (a geometry continuation or a force) are not run on a group \
                 of ranks"
                    .into(),
            ));
        }
        if ranks.size() > n {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "a group of {} ranks has more ranks than the {n} packed orbital pairs it splits",
                ranks.size()
            )));
        }
    }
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
    // The packed pairs this rank holds (all of them on one process).
    let rows = ranks.block(0..n);
    let own = rows.len();
    // What the factorization takes before its first message: the diagonal, the index table, the
    // factors' rows and the solver forks of the lanes. The ranks agree on it, so one that cannot
    // take it refuses on every rank with the same error instead of leaving the others waiting at
    // the first message.
    let setup = || -> Result<_> {
        let diagonal = ctx.allocate::<R>(own)?;
        let index_memory = ctx.reserve(product(&[n, 32])?)?;
        // The lanes: as many as the context's width (one without a pool, and for a transform too
        // small to split) that the free memory holds twice over, so that the factors still have
        // room to grow, never refusing a layout: fewer lanes run when fewer fit. Each lane's
        // workspace is `per_lane`: a solver fork and the density buffer of the diagonal, and for
        // fixed pivots, which every lane computes columns of, a field, a projector and the
        // columns it computes ahead.
        let lane_count = if product(&solver.padded())? < LANE_POINTS {
            1
        } else {
            ctx.lanes(Level::Threads, fixed_pivots.map_or(own, |p| p.len()).max(1))
        };
        let per_lane = lane_bytes(solver, m, g, fixed_pivots.is_some());
        let lane_count = lane_count
            .min(ctx.free_budget_bytes() / 2 / per_lane.max(1))
            .max(1);
        // The factors' rows grow in one allocation whose room is read from the free budget now,
        // before the lanes take theirs: the lanes are given back when the factors need the
        // memory, and the room they held must not have been cut from the factors.
        let factors = GrowingRows::<'_, R>::new(ctx, own, n)?;
        let forks = (1..lane_count)
            .map(|_| solver.fork(ctx))
            .collect::<Result<Vec<_>>>()?;
        Ok((diagonal, index_memory, factors, forks))
    };
    let (mut diagonal, _index_memory, mut factors, forks) = ranks.together(setup())?;
    let indices: Vec<_> = (0..m).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
    let source = Source {
        ctx,
        samples,
        indices: &indices,
        m,
        points: g,
        dv: R::constant(grid.index.dv()),
        exchange: fixed_pivots.is_some(),
    };
    let mut lanes = vec![Lane::new(Transform::Parent(solver))];
    lanes.extend(
        forks
            .into_iter()
            .map(|fork| Lane::new(Transform::Own(Box::new(fork)))),
    );
    let mut max_initial_diag = R::ZERO;
    if fixed_pivots.is_none() {
        let formed = ctx.map_tasks(Level::Threads, &mut lanes, own, |lane, i| {
            lane.diagonal_entry(&source, rows.start + i)
        });
        // The diagonal needs the workspace of its lanes, a few of which a rank may lack.
        let values = ranks.together(formed)?;
        diagonal.as_mut_slice().copy_from_slice(&values);
        // The ranks exchange float64 numbers: the messages are the one place the transport's
        // type shows.
        let largest = diagonal.as_slice().iter().copied().fold(R::ZERO, R::larger);
        max_initial_diag = R::narrow(ranks.largest(largest.widen())?);
        // The pivot of a free factorization follows from the column before it: one pivot at a
        // time, on the driving thread with every worker in each solve and projection, and the
        // memory of the other lanes goes back.
        lanes.truncate(1);
        lanes[0].density = None;
    }
    let effective_tol = R::constant(tolerance).larger(R::CHOLESKY_FLOOR);
    let psd_slack = -R::PSD_SLACK_ABSOLUTE.larger(R::PSD_SLACK_RELATIVE * max_initial_diag);
    // The columns grow as the rows of one allocation (`GrowingRows`), so the pair-major factors
    // are made in place at the end and never exist beside a second copy of themselves.
    // What the pivot loop allocates every time round, in one step the ranks agree on, before the
    // first of the exchanges it makes: the pivots; and, on a group only, the row of the pivot a
    // rank does not hold as the owner sends it and the column of residuals it forms for its rows.
    // One process allocates its column for each pivot, and gives the lanes back if that fails.
    let staged = || -> Result<_> {
        let pivots = ctx.allocate::<usize>(total)?;
        let group = !ranks.is_whole();
        let sent = if group {
            Some((ctx.allocate::<f64>(n)?, ctx.allocate::<R>(n)?))
        } else {
            None
        };
        let column = if group {
            Some(ctx.allocate::<R>(own)?)
        } else {
            None
        };
        Ok((pivots, sent, column))
    };
    let (mut pivots, mut sent, mut held_column) = ranks.together(staged())?;
    let mut cache = BTreeMap::new();
    loop {
        if factors.count() == total {
            break;
        }
        // The pivot, the largest residual diagonal (the last of the equal ones, as `max_by`
        // returns it) over the pairs of all ranks, and the rank that holds its row.
        let (pivot, mut maximum, owner) = match fixed_pivots {
            Some(p) => (
                p[factors.count()],
                diagonal.as_slice()[p[factors.count()]],
                0,
            ),
            None => {
                let local = (0..own)
                    .max_by(|&a, &b| diagonal.as_slice()[a].total_order(diagonal.as_slice()[b]))
                    .ok_or_else(|| invalid("a rank holds no packed pair"))?;
                let (value, pivot, owner) = ranks
                    .largest_candidate(diagonal.as_slice()[local].widen(), rows.start + local)?;
                (pivot, R::narrow(value), owner)
            }
        };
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
            maximum = raw.exchange - chunked_sum(factors.row(pivot).iter().map(|c| *c * *c));
        }
        if !maximum.is_finite_value() || maximum <= R::ZERO {
            return Err(invalid(
                "a retained Coulomb pivot lost positive rank at the displaced geometry",
            ));
        }
        let mut per_pivot;
        let column = match held_column.as_mut() {
            Some(held) => held,
            None => {
                per_pivot = match ctx.allocate::<R>(own) {
                    Err(mandacaru_math::Error::Budget { .. })
                        if release(&mut lanes, &mut cache) =>
                    {
                        ctx.allocate::<R>(own)?
                    }
                    allocation => allocation?,
                };
                &mut per_pivot
            }
        };
        // The pivot's row of the factors: this rank's own, or the owner's, which it broadcasts.
        let pivot_row: &[R] = match sent.as_mut() {
            None => factors.row(pivot),
            Some((numbers, row)) => {
                let count = factors.count();
                if owner == ranks.rank() {
                    for (number, value) in numbers
                        .as_mut_slice()
                        .iter_mut()
                        .zip(factors.row(pivot - rows.start))
                    {
                        *number = value.widen();
                    }
                }
                ranks.broadcast(owner, &mut numbers.as_mut_slice()[..count])?;
                for (value, number) in row
                    .as_mut_slice()
                    .iter_mut()
                    .zip(&numbers.as_slice()[..count])
                {
                    *value = R::narrow(*number);
                }
                &row.as_slice()[..count]
            }
        };
        for li in 0..own {
            let previous = chunked_sum(factors.row(li).iter().zip(pivot_row).map(|(a, b)| *a * *b));
            let rounded = (raw.integral.as_slice()[rows.start + li] - previous) / maximum.root();
            column.as_mut_slice()[li] = rounded;
            if fixed_pivots.is_none() {
                diagonal.as_mut_slice()[li] -= rounded * rounded;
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
    let unbounded = diagonal
        .as_slice()
        .iter()
        .any(|v| !v.is_finite_value() || *v < psd_slack);
    if !ranks.all_of(!unbounded)? {
        let lowest = diagonal
            .as_slice()
            .iter()
            .copied()
            .fold(R::ZERO, R::smaller);
        return Err(invalid(format!(
            "Coulomb operator is not positive semidefinite at this grid accuracy (smallest \
             residual diagonal {:e} against the allowed {:e}, largest initial {:e}, rank {})",
            lowest,
            psd_slack,
            max_initial_diag,
            factors.count()
        )));
    }
    let residual = match fixed_pivots {
        None => {
            let largest = diagonal.as_slice().iter().copied().fold(R::ZERO, R::larger);
            Some(R::narrow(ranks.largest(largest.widen())?))
        }
        Some(_) => None,
    };
    let rank = factors.count();
    // The lanes' workspaces are no longer needed once the factors are complete.
    drop(lanes);
    drop(cache);
    Ok(Factorization {
        rank,
        rows,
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
pub(crate) fn laplacian_of<R: MolecularReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    kinetic: &str,
    field: &[R],
) -> Result<Buffer<R>> {
    if kinetic == "spectral" {
        spectral_laplacian(ctx, grid, field)
    } else {
        R::finite_difference_laplacian(ctx, grid, field)
    }
}
/// Kinetic matrix `t[a * m + b] = -1/2 <psi_a, laplacian psi_b>` of a float64 stack, one
/// column `b` (the Laplacian of one orbital and its contraction with every orbital) per task on
/// the context's lanes. Each element is the sum over the grid points in point order, started from
/// zero, whichever lane runs the column and however many lanes there are, so the matrix is the
/// serial loop's bit for bit. The contraction runs four orbitals `a` at once: four independent
/// sums share one pass over the Laplacian, each still added in point order (the sum of one
/// element is a chain of dependent additions, so one at a time it waits on the adder).
///
/// A lane holds its orbital row and the Laplacian's scratch; the lanes are cut to half the free
/// memory, one lane at least, and the columns wait in a reserved `m x m` list.
pub(super) fn stored_kinetic<R: MolecularReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    kinetic: &str,
    stored: &[R],
    m: usize,
    t: &mut [R],
) -> Result<()> {
    let g = grid.index.points();
    let dv = R::constant(grid.index.dv());
    let half = R::constant(-0.5);
    let width = std::mem::size_of::<R>();
    // The row, the complex field and the real Laplacian of the spectral operator (`5 g` scalars),
    // and the transform's plans.
    let per_lane = product(&[g, 5 * width])?.saturating_add(1 << 20);
    let lanes = ctx
        .lanes(Level::Threads, m)
        .min(ctx.free_budget_bytes() / 2 / per_lane)
        .max(1);
    let _columns = ctx.reserve(product(&[m, m, width])?)?;
    let mut rows = (0..lanes)
        .map(|_| ctx.allocate::<R>(g))
        .collect::<Result<Vec<_>>>()?;
    let columns = ctx.map_tasks(Level::Threads, &mut rows, m, |row, b| {
        row.as_mut_slice()
            .copy_from_slice(&stored[b * g..(b + 1) * g]);
        let lap = laplacian_of(ctx, grid, kinetic, row.as_slice())?;
        let lap = &lap.as_slice()[..g];
        let mut column = vec![R::ZERO; m];
        let row_of = |a: usize| &stored[a * g..(a + 1) * g];
        let mut a = 0;
        while a + 4 <= m {
            let (r0, r1, r2, r3) = (row_of(a), row_of(a + 1), row_of(a + 2), row_of(a + 3));
            let mut sums = [R::ZERO; 4];
            for start in (0..g).step_by(R::SUM_CHUNK) {
                let end = (start + R::SUM_CHUNK).min(g);
                let mut run = [R::ZERO; 4];
                for k in start..end {
                    let l = lap[k];
                    run[0] += r0[k] * l;
                    run[1] += r1[k] * l;
                    run[2] += r2[k] * l;
                    run[3] += r3[k] * l;
                }
                for (sum, run) in sums.iter_mut().zip(run) {
                    *sum += run;
                }
            }
            for (i, sum) in sums.into_iter().enumerate() {
                column[a + i] = half * sum * dv;
            }
            a += 4;
        }
        for a in a..m {
            let mut sum = R::ZERO;
            let psi = row_of(a);
            for start in (0..g).step_by(R::SUM_CHUNK) {
                let end = (start + R::SUM_CHUNK).min(g);
                let mut run = R::ZERO;
                for k in start..end {
                    run += psi[k] * lap[k];
                }
                sum += run;
            }
            column[a] = half * sum * dv;
        }
        Ok(column)
    })?;
    for (b, column) in columns.iter().enumerate() {
        for (a, &value) in column.iter().enumerate() {
            t[a * m + b] = value;
        }
    }
    Ok(())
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
    use mandacaru_math::{Reservation, SpatialGrid};
    use mandacaru_transport::{Channel, InProcess, InProcessRank, Traffic, Transport};
    use std::cell::{Cell, RefCell};

    const M: usize = 50;
    const POINTS: usize = 16;

    /// `M` functions of white noise on a cube of `POINTS` points a side: every pair product is its
    /// own direction, so the pair matrix has full rank and the factors fill their rows.
    fn noise() -> Vec<f64> {
        noise_of(M, POINTS)
    }

    /// `m` functions of the same noise on a cube of `side` points a side.
    fn noise_of(m: usize, side: usize) -> Vec<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..m * side.pow(3))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    fn grid() -> SpatialGrid {
        grid_of(POINTS)
    }

    fn grid_of(side: usize) -> SpatialGrid {
        SpatialGrid::new(
            [side; 3],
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
        let mut solver = Poisson::<f64>::isolated(&ctx, &grid).unwrap();
        assert!(product(&solver.padded).unwrap() >= LANE_POINTS);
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

    /// The orbitals of the group tests, their packed pairs, and the side of their small grid: a
    /// lane's density of the diagonal is 8 KiB, under the 9 KB the pivot buffers take.
    const GROUP_M: usize = 30;
    const GROUP_PAIRS: usize = GROUP_M * (GROUP_M + 1) / 2;
    const GROUP_SIDE: usize = 8;

    /// A rank that takes all but `leave` bytes of its free memory when its `at`-th all-gather
    /// begins (the agreements and the largest-diagonal gather of the factorization are all-gathers,
    /// in a fixed order), or at once when `at` is `None`.
    struct Squeezed<'a> {
        inner: &'a InProcessRank,
        leave: Option<usize>,
        at: Option<usize>,
        gathers: Cell<usize>,
        held: RefCell<Option<Reservation>>,
    }

    impl Squeezed<'_> {
        fn squeeze(&self) -> Result<()> {
            if let Some(leave) = self.leave {
                let mut held = self.held.borrow_mut();
                if held.is_none() {
                    let ctx = self.inner.context();
                    *held = Some(ctx.reserve(ctx.free_budget_bytes().saturating_sub(leave))?);
                }
            }
            Ok(())
        }
    }

    impl Transport for Squeezed<'_> {
        fn rank(&self) -> usize {
            self.inner.rank()
        }
        fn size(&self) -> usize {
            self.inner.size()
        }
        fn context(&self) -> &Context {
            self.inner.context()
        }
        fn traffic(&self) -> Traffic {
            self.inner.traffic()
        }
        fn broadcast(&self, root: usize, data: &mut [f64]) -> Result<()> {
            self.inner.broadcast(root, data)
        }
        fn all_gather(&self, local: &[f64]) -> Result<Vec<Vec<f64>>> {
            let gather = self.gathers.replace(self.gathers.get() + 1);
            if self.at == Some(gather) {
                self.squeeze()?;
            }
            self.inner.all_gather(local)
        }
        fn send_on(&self, to: usize, channel: Channel, data: &[f64]) -> Result<()> {
            self.inner.send_on(to, channel, data)
        }
        fn receive_on(&self, from: usize, channel: Channel) -> Result<Vec<f64>> {
            self.inner.receive_on(from, channel)
        }
        fn sendrecv_on(
            &self,
            to: usize,
            from: usize,
            channel: Channel,
            data: &[f64],
        ) -> Result<Vec<f64>> {
            self.inner.sendrecv_on(to, from, channel, data)
        }
    }

    /// Two ranks factor `GROUP_M` noise orbitals up to a tolerance no pivot reaches, so each
    /// rank stops at the first candidate, after everything it allocates before its first pivot.
    /// Rank 1 keeps only `leave` bytes of its free memory, from the start (`at` is `None`) or
    /// from its `at`-th all-gather on. Each rank's outcome.
    fn two_ranks(leave: Option<usize>, at: Option<usize>) -> Vec<Result<()>> {
        let (grid, samples) = (grid_of(GROUP_SIDE), noise_of(GROUP_M, GROUP_SIDE));
        InProcess::new(2, 2 << 30)
            .unwrap()
            .with_ranks_per_node(1)
            .unwrap()
            .run(|rank| {
                let ctx = rank.context();
                let mut solver = Poisson::<f64>::isolated(ctx, &grid).unwrap();
                let squeezed = Squeezed {
                    inner: rank,
                    leave: leave.filter(|_| rank.rank() == 1),
                    at,
                    gathers: Cell::new(0),
                    held: RefCell::new(None),
                };
                if at.is_none() {
                    squeezed.squeeze()?;
                }
                Ok(factorize(
                    ctx,
                    &grid,
                    &samples,
                    GROUP_M,
                    1e30,
                    &mut solver,
                    None,
                    Ranks::on(&squeezed),
                )
                .map(|_| ()))
            })
            .unwrap()
    }

    /// The room both ranks were refused, which must be the same on both: the error of the rank
    /// that ran out by name, not the release of a rank whose peer ended.
    fn refused_alike(runs: &[Result<()>]) -> (usize, usize) {
        match (&runs[0], &runs[1]) {
            (
                Err(mandacaru_math::Error::Budget {
                    requested: r0,
                    available: a0,
                }),
                Err(mandacaru_math::Error::Budget {
                    requested: r1,
                    available: a1,
                }),
            ) => {
                assert_eq!((r0, a0), (r1, a1), "the ranks were refused different rooms");
                (*r1, *a1)
            }
            other => panic!("expected the same Budget refusal on both ranks, got {other:?}"),
        }
    }

    // Rank 1 is left a few kilobytes (the agreement between the ranks takes a few bytes), at the
    // point of the factorization each test names; rank 0 has the room for everything. Rank 1 is
    // refused at the first allocation after that point, and rank 0 returns the same refusal.

    #[test]
    fn two_ranks_with_room_factor_up_to_the_first_pivot() {
        assert!(two_ranks(None, None).iter().all(|run| run.is_ok()));
    }

    #[test]
    fn a_rank_short_of_memory_for_its_setup_refuses_on_every_rank_alike() {
        // Its diagonal fits, the index table of 32 bytes a pair does not.
        let (requested, available) = refused_alike(&two_ranks(Some(4096), None));
        assert_eq!(requested, 32 * GROUP_PAIRS);
        assert!(available < requested);
    }

    #[test]
    fn a_rank_short_of_memory_for_its_diagonal_refuses_on_every_rank_alike() {
        // After the setup, at the first agreement: the density of a lane does not fit.
        let (requested, available) = refused_alike(&two_ranks(Some(4096), Some(0)));
        assert_eq!(requested, 16 * GROUP_SIDE.pow(3));
        assert!(available < requested);
    }

    #[test]
    fn a_rank_short_of_memory_for_its_pivot_buffers_refuses_on_every_rank_alike() {
        // After the diagonal and the largest of it, as the lane gives its density back (8 KiB):
        // the pivots and the first buffer of the pivot row fit, the second does not.
        let (requested, available) = refused_alike(&two_ranks(Some(1024), Some(2)));
        assert_eq!(requested, 8 * GROUP_PAIRS);
        assert!(available < requested);
    }
}
