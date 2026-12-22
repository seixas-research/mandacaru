//! Bounded reusable FFT workspaces; no process-global plans or thread pools.
use super::{invalid, SpatialGrid};
use crate::plane::Plane;
use crate::wave_sphere::Support;
use crate::{product, Buffer, Context, Real, Reservation, Result};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::{f64::consts::PI, sync::Arc};

/// The number of points of a transform from which its lines are split over the workers; a
/// smaller one runs on one worker, where the split costs more than it saves.
pub const PARALLEL_POINTS: usize = 32768;

/// The most lines of an axis that a worker gathers into its scratch and transforms in one call
/// (it holds `BATCH_LINES x n` complex numbers, `n` the longest axis); a context that cannot
/// spare it uses fewer, down to one line. A line's numbers do not depend on the batch it is in.
const BATCH_LINES: usize = 32;

/// The float32 instance of [`Fft3`].
pub type Fft3f32 = Fft3<f32>;

/// The three-dimensional complex transform at the real precision `F` (float64 unless named):
/// plans, line batches and sums are all of that type.
pub struct Fft3<F: Real = f64> {
    context: Context,
    shape: [usize; 3],
    forward: Vec<Arc<dyn Fft<F>>>,
    backward: Vec<Arc<dyn Fft<F>>>,
    workers: Vec<FftWorker<F>>,
    /// The lines the x pass gathers at once; every worker's `line` holds this many of the
    /// longest axis.
    batch: usize,
    _plans: Reservation,
    _metadata: Reservation,
}
struct FftWorker<F: Real> {
    line: Buffer<Complex<F>>,
    scratch: Buffer<Complex<F>>,
}
impl<F: Real> Fft3<F> {
    pub fn new(ctx: &Context, shape: [usize; 3]) -> Result<Self> {
        if shape.contains(&0) {
            return Err(invalid("FFT dimensions must be positive"));
        }
        let n = shape[0].max(shape[1]).max(shape[2]);
        product(&shape)?;
        let elem = std::mem::size_of::<Complex<F>>();
        // Covers rustfft's factorization, twiddle arrays and planner metadata.
        let plans = ctx.reserve(product(&[n, elem * 256])?)?;
        let mut planner = FftPlanner::<F>::new();
        let forward: Vec<_> = shape.iter().map(|&n| planner.plan_fft_forward(n)).collect();
        let backward: Vec<_> = shape.iter().map(|&n| planner.plan_fft_inverse(n)).collect();
        let work = forward
            .iter()
            .chain(&backward)
            .map(|p| p.get_inplace_scratch_len())
            .max()
            .unwrap_or(0);
        let workers = ctx.width().min(shape[0].max(shape[1] * shape[2]));
        // At most 1/64 of what is free goes to the batch; one line is the floor.
        let per_line = product(&[workers, n, elem])?.max(1);
        let batch = (ctx.free_budget_bytes() / 64 / per_line).clamp(1, BATCH_LINES);
        Ok(Self {
            context: ctx.clone(),
            shape,
            forward,
            backward,
            workers: (0..workers)
                .map(|_| {
                    Ok(FftWorker {
                        line: ctx.allocate(n * batch)?,
                        scratch: ctx.allocate(work)?,
                    })
                })
                .collect::<Result<_>>()?,
            batch,
            _plans: plans,
            _metadata: ctx.reserve(product(&[workers, n, elem * 4])?)?,
        })
    }
    /// A transform of the same shape that shares this one's plans and owns one worker: the
    /// transform of one lane of a parallel region, which runs on the lane's own thread.
    fn fork(&self, ctx: &Context) -> Result<Self> {
        let n = self.shape[0].max(self.shape[1]).max(self.shape[2]);
        let elem = std::mem::size_of::<Complex<F>>();
        let plans = ctx.reserve(product(&[n, elem * 256])?)?;
        let metadata = ctx.reserve(product(&[n, elem * 4])?)?;
        Ok(Self {
            context: ctx.clone(),
            shape: self.shape,
            forward: self.forward.clone(),
            backward: self.backward.clone(),
            workers: vec![FftWorker {
                line: ctx.allocate(n * self.batch)?,
                scratch: ctx.allocate(self.scratch_len())?,
            }],
            batch: self.batch,
            _plans: plans,
            _metadata: metadata,
        })
    }
    /// The bytes [`Fft3::fork`] reserves.
    fn fork_bytes(&self) -> usize {
        let n = self.shape[0].max(self.shape[1]).max(self.shape[2]);
        let elem = std::mem::size_of::<Complex<F>>();
        n.saturating_mul(elem * (256 + 4 + self.batch))
            .saturating_add(self.scratch_len().saturating_mul(elem))
    }
    fn scratch_len(&self) -> usize {
        self.workers
            .first()
            .map_or(0, |worker| worker.scratch.as_slice().len())
    }
    /// The shape of the grid the transform runs on.
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }
    pub fn transform(&mut self, values: &mut [Complex<F>], inverse: bool) -> Result<()> {
        self.transform_filled(values, inverse, self.shape)
    }
    /// The transform of data that is zero outside the corner `filled` of the box (a density on a
    /// grid padded to hold its isolated potential), which skips the lines that carry nothing:
    /// forward, the lines of the planes and rows outside the corner are all zero, and are left
    /// zero; inverse, only the corner of the result is wanted, so only the lines it needs are
    /// transformed, and the rest of `values` holds partial results that mean nothing. Every
    /// number the call defines is the one [`Fft3::transform`] gives (the lines it skips are
    /// zeros that stay zeros, and no wanted number reads them). With `filled` the whole box it
    /// is that transform.
    fn transform_filled(
        &mut self,
        values: &mut [Complex<F>],
        inverse: bool,
        filled: [usize; 3],
    ) -> Result<()> {
        if filled
            .iter()
            .zip(&self.shape)
            .any(|(&corner, &n)| corner == 0 || corner > n)
        {
            return Err(invalid("the filled corner of an FFT must lie in its box"));
        }
        let context = self.context.clone();
        // A float32 transform of enough points runs on the device, as one whole transform: every
        // number the call defines is the one that transform gives.
        if F::transform_on_device(&context, self.shape, values, inverse)? {
            return Ok(());
        }
        context.run(|| self.transform_inner(values, inverse, filled))
    }
    /// The transform of a box whose coefficients are those of a plane-wave sphere (`support`: the
    /// lines of the box it occupies). Inverse (`G` to `r`), the box is zero outside the support
    /// and the whole transform is the result; forward (`r` to `G`), only the coefficients inside
    /// the support are defined on return (the rest of `values` holds partial results that mean
    /// nothing). The lines of the box outside the support carry nothing, so they are not
    /// transformed: about 1.7 of the 3 passes of a whole box for a sphere of a quarter of the box
    /// (the box a density needs, twice the sphere's reach on every axis). Every line it transforms
    /// is the line [`Fft3::transform`] transforms, in the order z, y, x going in and x, y, z coming
    /// out.
    pub fn transform_sphere(
        &mut self,
        values: &mut [Complex<F>],
        inverse: bool,
        support: &Support,
    ) -> Result<()> {
        let context = self.context.clone();
        if F::transform_on_device(&context, self.shape, values, inverse)? {
            return Ok(());
        }
        context.run(|| self.transform_pruned(values, inverse, support))
    }
    fn transform_pruned(
        &mut self,
        values: &mut [Complex<F>],
        inverse: bool,
        support: &Support,
    ) -> Result<()> {
        if values.len() != product(&self.shape)? {
            return Err(invalid("FFT input does not match its shape"));
        }
        let [nx, ny, nz] = self.shape;
        if support.planes() != nx {
            return Err(invalid(
                "the support of a sphere does not match the FFT box",
            ));
        }
        let worker_count = if values.len() >= PARALLEL_POINTS {
            self.workers.len()
        } else {
            1
        };
        let scale = inverse.then(|| F::constant(1. / values.len() as f64));
        let order = if inverse { [2, 1, 0] } else { [0, 1, 2] };
        for axis in order {
            let plan = if inverse {
                self.backward[axis].clone()
            } else {
                self.forward[axis].clone()
            };
            let plane_len = ny * nz;
            match axis {
                2 => {
                    // The lines along z of the occupied rows, a run of rows being a batch of
                    // complete lines.
                    let mut items: Vec<&mut [Complex<F>]> = Vec::new();
                    for (x, plane) in values.chunks_mut(plane_len).enumerate() {
                        let mut rest = plane;
                        let mut consumed = 0;
                        for &(start, length) in support.runs(x) {
                            let (_, tail) = rest.split_at_mut(start * nz - consumed);
                            let (item, tail) = tail.split_at_mut(length * nz);
                            items.push(item);
                            rest = tail;
                            consumed = (start + length) * nz;
                        }
                    }
                    let groups = balanced(items, worker_count);
                    mandacaru_kernels::runtime::region(|scope| {
                        for (group, worker) in groups.into_iter().zip(&mut self.workers) {
                            let plan = &plan;
                            scope.spawn(move || {
                                for item in group {
                                    plan.process_with_scratch(item, worker.scratch.as_mut_slice());
                                }
                            });
                        }
                    });
                }
                1 => {
                    // The lines along y of the occupied planes.
                    let items: Vec<&mut [Complex<F>]> = values
                        .chunks_mut(plane_len)
                        .enumerate()
                        .filter(|(x, _)| support.plane(*x))
                        .map(|(_, plane)| plane)
                        .collect();
                    let groups = balanced(items, worker_count);
                    mandacaru_kernels::runtime::region(|scope| {
                        for (group, worker) in groups.into_iter().zip(&mut self.workers) {
                            let plan = &plan;
                            scope.spawn(move || {
                                let line = &mut worker.line.as_mut_slice()[..ny];
                                for plane in group {
                                    for z in 0..nz {
                                        for y in 0..ny {
                                            line[y] = plane[y * nz + z];
                                        }
                                        plan.process_with_scratch(
                                            line,
                                            worker.scratch.as_mut_slice(),
                                        );
                                        for y in 0..ny {
                                            plane[y * nz + z] = line[y];
                                        }
                                    }
                                }
                            });
                        }
                    });
                }
                _ => self.x_pass(values, &plan, scale, (ny, nz), worker_count),
            }
        }
        Ok(())
    }
    fn transform_inner(
        &mut self,
        values: &mut [Complex<F>],
        inverse: bool,
        filled: [usize; 3],
    ) -> Result<()> {
        if values.len() != product(&self.shape)? {
            return Err(invalid("FFT input does not match its shape"));
        }
        let [nx, ny, nz] = self.shape;
        let [fx, fy, fz] = filled;
        let worker_count = if values.len() >= PARALLEL_POINTS {
            self.workers.len()
        } else {
            1
        };
        // The scale of an inverse transform is applied where its last axis writes back.
        let scale = inverse.then(|| F::constant(1. / values.len() as f64));
        for axis in (0..3).rev() {
            let plan = if inverse {
                &self.backward[axis]
            } else {
                &self.forward[axis]
            };
            let plane_len = ny * nz;
            if axis == 2 {
                // The lines along z of the first `rows` rows of the first `planes` planes.
                let (planes, rows) = if inverse { (nx, ny) } else { (fx, fy) };
                let per = planes.div_ceil(worker_count);
                let mut planes: Vec<&mut [Complex<F>]> =
                    values.chunks_mut(plane_len).take(planes).collect();
                mandacaru_kernels::runtime::region(|scope| {
                    for (group, worker) in planes.chunks_mut(per).zip(&mut self.workers) {
                        let task = move || {
                            for plane in group {
                                // RustFFT accepts a contiguous batch of complete lines.
                                plan.process_with_scratch(
                                    &mut plane[..rows * nz],
                                    worker.scratch.as_mut_slice(),
                                );
                            }
                        };
                        scope.spawn(task);
                    }
                });
            } else if axis == 1 {
                // The lines along y of the first `depth` points along z of the first `planes`
                // planes.
                let (planes, depth) = if inverse { (nx, fz) } else { (fx, nz) };
                let per = planes.div_ceil(worker_count);
                let mut planes: Vec<&mut [Complex<F>]> =
                    values.chunks_mut(plane_len).take(planes).collect();
                mandacaru_kernels::runtime::region(|scope| {
                    for (group, worker) in planes.chunks_mut(per).zip(&mut self.workers) {
                        let task = move || {
                            let line = &mut worker.line.as_mut_slice()[..ny];
                            for plane in group {
                                for z in 0..depth {
                                    for y in 0..ny {
                                        line[y] = plane[y * nz + z];
                                    }
                                    plan.process_with_scratch(line, worker.scratch.as_mut_slice());
                                    for y in 0..ny {
                                        plane[y * nz + z] = line[y];
                                    }
                                }
                            }
                        };
                        scope.spawn(task);
                    }
                });
            } else {
                // The lines along x of the first `cols` points along z of the first `rows` rows
                // (the corner alone after an inverse transform of a corner).
                let (rows, cols) = if inverse { (fy, fz) } else { (ny, nz) };
                let plan = plan.clone();
                self.x_pass(values, &plan, scale, (rows, cols), worker_count);
            }
        }
        Ok(())
    }

    /// The lines along x of the first `cols` points along z of the first `rows` rows of the box.
    /// The rows are what the workers share, so a corner is split as evenly as a whole box; a
    /// worker gathers up to `batch` neighboring lines of a row (contiguous in memory at every x)
    /// into its scratch, transforms them in one call and writes them back (times `scale`).
    fn x_pass(
        &mut self,
        values: &mut [Complex<F>],
        plan: &Arc<dyn Fft<F>>,
        scale: Option<F>,
        (rows, cols): (usize, usize),
        worker_count: usize,
    ) {
        let [nx, ny, nz] = self.shape;
        let plane_len = ny * nz;
        let batch = self.batch;
        let per = rows.div_ceil(worker_count);
        let mut stripes: Vec<Vec<&mut [Complex<F>]>> = (0..rows.div_ceil(per))
            .map(|_| Vec::with_capacity(nx))
            .collect();
        for plane in values.chunks_mut(plane_len) {
            for (stripe, slice) in stripes
                .iter_mut()
                .zip(plane[..rows * nz].chunks_mut(per * nz))
            {
                stripe.push(slice);
            }
        }
        mandacaru_kernels::runtime::region(|scope| {
            for (mut stripe, worker) in stripes.into_iter().zip(&mut self.workers) {
                let task = move || {
                    let lines = worker.line.as_mut_slice();
                    for row in 0..stripe[0].len() / nz {
                        let mut z = 0;
                        while z < cols {
                            let count = batch.min(cols - z);
                            let at = row * nz + z;
                            for x in 0..nx {
                                for (l, value) in stripe[x][at..at + count].iter().enumerate() {
                                    lines[l * nx + x] = *value;
                                }
                            }
                            plan.process_with_scratch(
                                &mut lines[..count * nx],
                                worker.scratch.as_mut_slice(),
                            );
                            for x in 0..nx {
                                let out = &mut stripe[x][at..at + count];
                                match scale {
                                    Some(scale) => {
                                        for (l, value) in out.iter_mut().enumerate() {
                                            *value = lines[l * nx + x] * scale;
                                        }
                                    }
                                    None => {
                                        for (l, value) in out.iter_mut().enumerate() {
                                            *value = lines[l * nx + x];
                                        }
                                    }
                                }
                            }
                            z += count;
                        }
                    }
                };
                scope.spawn(task);
            }
        });
    }
}
/// The `items` dealt to `groups` groups so that the groups hold about equal numbers of elements
/// (the largest item to the lightest group); the groups are as many as asked, possibly empty.
fn balanced<T>(items: Vec<&mut [T]>, groups: usize) -> Vec<Vec<&mut [T]>> {
    let groups = groups.max(1);
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(items[i].len()));
    let mut load = vec![0usize; groups];
    let mut owner = vec![0usize; items.len()];
    for i in order {
        let lightest = (0..groups).min_by_key(|&g| load[g]).unwrap_or(0);
        load[lightest] += items[i].len();
        owner[i] = lightest;
    }
    let mut out: Vec<Vec<&mut [T]>> = (0..groups).map(|_| Vec::new()).collect();
    for (item, group) in items.into_iter().zip(owner) {
        out[group].push(item);
    }
    out
}
pub fn frequency(index: usize, n: usize) -> f64 {
    if index < n.div_ceil(2) {
        index as f64
    } else {
        index as f64 - n as f64
    }
}
pub fn wave_squared(
    shape: [usize; 3],
    step: &Matrix3<f64>,
    index: [usize; 3],
    nyquist_average: bool,
) -> f64 {
    let cell = step * Matrix3::from_diagonal(&Vector3::from_fn(|i, _| shape[i] as f64));
    let Some(inverse) = cell.try_inverse() else {
        return 0.;
    };
    let reciprocal = inverse.transpose() * (2. * PI);
    let q = reciprocal.transpose() * reciprocal;
    let m: Vec<_> = (0..3).map(|i| frequency(index[i], shape[i])).collect();
    let mut value = 0.;
    for a in 0..3 {
        for b in 0..3 {
            if a != b
                && nyquist_average
                && ((shape[a] % 2 == 0 && index[a] == shape[a] / 2)
                    || (shape[b] % 2 == 0 && index[b] == shape[b] / 2))
            {
                continue;
            }
            value += q[(a, b)] * m[a] * m[b];
        }
    }
    value.max(0.)
}
pub fn fast_len(mut n: usize) -> Result<usize> {
    loop {
        // scipy.next_fast_len's complex transforms permit radices 2,3,5,7,11.
        let mut rest = n;
        for p in [2, 3, 5, 7, 11] {
            while rest % p == 0 {
                rest /= p;
            }
        }
        if rest == 1 {
            return Ok(n);
        }
        n = n.checked_add(1).ok_or(crate::Error::Overflow)?;
    }
}
/// The terms of the longest run summed one after the other in the float32 Parseval sum.
const PARSEVAL_RUN: usize = 64;

/// `sum |rho|^2 kernel` by halves: runs of at most [`PARSEVAL_RUN`] terms are added in order and
/// their sums are added in a balanced tree, so the rounding error grows with the logarithm of
/// the term count, not with the count. The split depends on the length alone.
fn pairwise_parseval<T: Real>(density: &[Complex<T>], kernel: &[Complex<T>]) -> T {
    if density.len() <= PARSEVAL_RUN {
        return density
            .iter()
            .zip(kernel)
            .map(|(rho, kernel)| rho.norm_sqr() * kernel.re)
            .fold(-T::ZERO, |sum, term| sum + term);
    }
    let middle = density.len() / 2;
    pairwise_parseval(&density[..middle], &kernel[..middle])
        + pairwise_parseval(&density[middle..], &kernel[middle..])
}

/// The Coulomb solver at the real precision `T` (float64 unless named): the kernel, the
/// workspace, the transforms and every sum are `T`; only the construction of the kernel from the
/// grid's geometry is evaluated in float64 and rounded once into `T`.
pub struct Poisson<T: Real = f64> {
    pub shape: [usize; 3],
    pub padded: [usize; 3],
    /// Shared with the forks of this solver ([`Poisson::fork`]); it changes only while the
    /// solver is built.
    kernel: Arc<Plane<T>>,
    fft: Fft3<T>,
    workspace: Plane<T>,
    dv: T,
}
impl<T: Real> Poisson<T> {
    /// Isolated erfc(omega R)/R. Subtract the smooth long-range kernel from
    /// the isolated Coulomb discretization on the same non-wrapping box.
    pub fn screened(ctx: &Context, grid: &SpatialGrid, omega: f64) -> Result<Self> {
        if grid.periodic {
            return Err(invalid(
                "screened molecular Coulomb requires an isolated grid and nonnegative screening",
            ));
        }
        Self::screened_open(ctx, grid, omega)
    }
    /// [`Poisson::screened`] of the box of any grid: the density in the corner of a padded box,
    /// every pair inside the box with its full interaction and no image (a cluster in the cell of
    /// a plane-wave crystal).
    pub fn screened_open(ctx: &Context, grid: &SpatialGrid, omega: f64) -> Result<Self> {
        if !omega.is_finite() || omega < 0. {
            return Err(invalid(
                "screened molecular Coulomb requires an isolated grid and nonnegative screening",
            ));
        }
        let mut solver = Self::isolated(ctx, grid)?;
        if omega == 0. {
            return Ok(solver);
        }
        let shape = solver.shape;
        let padded = solver.padded;
        let mut long = ctx.allocate::<Complex<T>>(product(&padded)?)?;
        for i in 0..padded[0] {
            for j in 0..padded[1] {
                for k in 0..padded[2] {
                    let index = [i, j, k];
                    let delta = Vector3::from_fn(|a, _| {
                        if index[a] < shape[a] {
                            index[a] as f64
                        } else {
                            index[a] as f64 - padded[a] as f64
                        }
                    });
                    let r = (grid.step * delta).norm();
                    long.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] = Complex::new(
                        T::constant(if r > 0. {
                            libm::erf(omega * r) / r
                        } else {
                            2. * omega / PI.sqrt()
                        }),
                        T::ZERO,
                    );
                }
            }
        }
        solver.fft.transform(long.as_mut_slice(), false)?;
        for (kernel, long) in solver.kernel_mut()?.iter_mut().zip(long.as_slice()) {
            *kernel -= long;
        }
        Ok(solver)
    }
    pub fn slab(ctx: &Context, grid: &SpatialGrid, axis: usize) -> Result<Self> {
        if axis > 2 {
            return Err(invalid("slab axis must be 0, 1 or 2"));
        }
        let shape = grid.index.shape();
        let cell = grid.step * Matrix3::from_diagonal(&Vector3::from_fn(|i, _| shape[i] as f64));
        let axial = cell.column(axis);
        let length = axial.norm();
        for j in 0..3 {
            if j != axis
                && axial.dot(&cell.column(j)).abs() > 1e-10 * length * cell.column(j).norm()
            {
                return Err(invalid(
                    "slab vacuum axis must be perpendicular to the periodic plane",
                ));
            }
        }
        let reciprocal = cell
            .try_inverse()
            .ok_or_else(|| invalid("singular slab cell"))?
            .transpose()
            * (2. * PI);
        let q = reciprocal.transpose() * reciprocal;
        let mut solver = Self::periodic(ctx, grid)?;
        let kernel = solver.kernel_mut()?;
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let index = [i, j, k];
                    let modes: Vec<_> = (0..3).map(|a| frequency(index[a], shape[a])).collect();
                    let gz2 = q[(axis, axis)] * modes[axis] * modes[axis];
                    let mut gp2 = 0.;
                    for a in 0..3 {
                        for b in 0..3 {
                            if a == axis || b == axis {
                                continue;
                            }
                            if a != b
                                && ((shape[a] % 2 == 0 && index[a] == shape[a] / 2)
                                    || (shape[b] % 2 == 0 && index[b] == shape[b] / 2))
                            {
                                continue;
                            }
                            gp2 += q[(a, b)] * modes[a] * modes[b];
                        }
                    }
                    let gp = gp2.max(0.).sqrt();
                    let gz = gz2.max(0.).sqrt();
                    let phase = gz * length * 0.5;
                    let value = if gp > 0. {
                        4. * PI
                            * (1.
                                + (-gp * length * 0.5).exp()
                                    * (gz / gp * phase.sin() - phase.cos()))
                            / (gp2 + gz2)
                    } else if gz2 > 0. {
                        2. * PI * (2. - 2. * phase.cos() - gz * length * phase.sin()) / gz2
                    } else {
                        0.
                    };
                    kernel[(i * shape[1] + j) * shape[2] + k] =
                        Complex::new(T::constant(value / grid.index.dv()), T::ZERO);
                }
            }
        }
        Ok(solver)
    }
    pub fn isolated(ctx: &Context, grid: &SpatialGrid) -> Result<Self> {
        let shape = grid.index.shape();
        let dv = grid.index.dv();
        let heights: Vec<_> = (0..3)
            .map(|i| {
                dv / grid
                    .step
                    .column((i + 1) % 3)
                    .cross(&grid.step.column((i + 2) % 3))
                    .norm()
            })
            .collect();
        let split = PI / heights.iter().copied().fold(0f64, f64::max) / (4. * 1e10f64.ln()).sqrt();
        let mut padded = [0; 3];
        for i in 0..3 {
            let reach = (4.572 / (split * heights[i])).ceil() as usize;
            padded[i] = fast_len(
                (2 * shape[i] - 1).max(shape[i].checked_add(reach).ok_or(crate::Error::Overflow)?),
            )?;
        }
        let mut kernel = Plane::<T>::allocate(ctx, padded)?;
        for i in 0..padded[0] {
            for j in 0..padded[1] {
                for k in 0..padded[2] {
                    let xyz = [i, j, k];
                    let offsets = Vector3::from_fn(|a, _| {
                        if xyz[a] < shape[a] {
                            xyz[a] as f64
                        } else {
                            xyz[a] as f64 - padded[a] as f64
                        }
                    });
                    let r = (grid.step * offsets).norm();
                    kernel.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] = Complex::new(
                        T::constant(if r > 0. {
                            libm::erf(split * r) / r
                        } else {
                            2. * split / PI.sqrt()
                        }),
                        T::ZERO,
                    );
                }
            }
        }
        let mut fft = Fft3::<T>::new(ctx, padded)?;
        fft.transform(kernel.as_mut_slice(), false)?;
        for i in 0..padded[0] {
            for j in 0..padded[1] {
                for k in 0..padded[2] {
                    let g = wave_squared(padded, &grid.step, [i, j, k], false);
                    let short = if g > 0. {
                        -4. * PI * (-g / (4. * split * split)).exp_m1() / g
                    } else {
                        PI / (split * split)
                    };
                    kernel.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] +=
                        T::constant(short / dv);
                }
            }
        }
        Ok(Self {
            shape,
            padded,
            kernel: Arc::new(kernel),
            fft,
            workspace: Plane::allocate(ctx, padded)?,
            dv: T::constant(dv),
        })
    }
    pub fn periodic(ctx: &Context, grid: &SpatialGrid) -> Result<Self> {
        let shape = grid.index.shape();
        let dv = grid.index.dv();
        let mut kernel = Plane::<T>::allocate(ctx, shape)?;
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let g = wave_squared(shape, &grid.step, [i, j, k], true);
                    kernel.as_mut_slice()[(i * shape[1] + j) * shape[2] + k] = Complex::new(
                        T::constant(if g > 0. { 4. * PI / g / dv } else { 0. }),
                        T::ZERO,
                    );
                }
            }
        }
        Ok(Self {
            shape,
            padded: shape,
            kernel: Arc::new(kernel),
            fft: Fft3::<T>::new(ctx, shape)?,
            workspace: Plane::allocate(ctx, shape)?,
            dv: T::constant(dv),
        })
    }
    /// The kernel while the solver is being built; refused once a fork shares it.
    fn kernel_mut(&mut self) -> Result<&mut [Complex<T>]> {
        Arc::get_mut(&mut self.kernel)
            .map(|kernel| kernel.as_mut_slice())
            .ok_or_else(|| invalid("the kernel of a solver that has forks cannot change"))
    }
    /// A solver for one lane of a parallel region: it shares this solver's kernel and transform
    /// plans and owns its workspace and a one-worker transform, so the lanes solve side by side
    /// with the bits one solver gives. [`Poisson::fork_bytes`] is what it reserves.
    pub fn fork(&self, ctx: &Context) -> Result<Self> {
        Ok(Self {
            shape: self.shape,
            padded: self.padded,
            kernel: self.kernel.clone(),
            fft: self.fft.fork(ctx)?,
            workspace: Plane::allocate(ctx, self.padded)?,
            dv: self.dv,
        })
    }
    /// The extents of the box the solver transforms (the grid, or the grid padded to hold its
    /// isolated potential).
    pub fn padded(&self) -> [usize; 3] {
        self.padded
    }
    /// The bytes [`Poisson::fork`] reserves.
    pub fn fork_bytes(&self) -> usize {
        Plane::<T>::bytes(&self.fft.context, self.padded).saturating_add(self.fft.fork_bytes())
    }
    fn check_density(&self, rho: &[Complex<T>]) -> Result<()> {
        if rho.len() != product(&self.shape)?
            || rho
                .iter()
                .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
        {
            return Err(invalid("Poisson density must be finite and match the grid"));
        }
        Ok(())
    }
    fn prepare_density(&mut self, rho: &[Complex<T>]) -> Result<()> {
        self.check_density(rho)?;
        self.load_density(|at| rho[at])
    }
    /// The padded workspace holding the transform of the density `rho(at)` (`at` the flat grid
    /// index), zero outside the grid.
    fn load_density(&mut self, rho: impl Fn(usize) -> Complex<T>) -> Result<()> {
        self.fill_density(rho);
        // The density fills the corner of the padded box: the rest is zero.
        self.fft
            .transform_filled(self.workspace.as_mut_slice(), false, self.shape)
    }
    /// The workspace holding the potential of the density `rho(at)`: on the device, one fused
    /// transform, product and inverse transform when the shape rule sends it there (the volume
    /// element scales its result), else the host's transform, product and inverse transform.
    fn solve_density(&mut self, rho: impl Fn(usize) -> Complex<T>) -> Result<()> {
        self.fill_density(rho);
        let context = self.fft.context.clone();
        let padded = self.padded;
        if T::solve_on_device(&context, padded, &mut self.workspace, &self.kernel)? {
            let dv = self.dv;
            for value in self.workspace.as_mut_slice() {
                *value *= dv;
            }
            return self.check_convolved();
        }
        self.fft
            .transform_filled(self.workspace.as_mut_slice(), false, self.shape)?;
        self.convolve()
    }
    /// Zeroes the workspace and places the density `rho(at)` in the corner of the padded box.
    fn fill_density(&mut self, rho: impl Fn(usize) -> Complex<T>) {
        let [nx, ny, nz] = self.shape;
        let [_, ly, lz] = self.padded;
        self.workspace.as_mut_slice().fill(Complex::default());
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    self.workspace.as_mut_slice()[(i * ly + j) * lz + k] =
                        rho((i * ny + j) * nz + k);
                }
            }
        }
    }
    /// `Re integral rho* V[rho]`, using Parseval on the same discrete kernel.
    /// A Coulomb diagonal needs no inverse transform or potential grid.
    pub fn quadratic_form(&mut self, rho: &[Complex<T>]) -> Result<T> {
        self.prepare_density(rho)?;
        self.parseval_quadratic_form()
    }
    /// [`Self::quadratic_form`] of a real density.
    pub fn quadratic_form_real(&mut self, rho: &[T]) -> Result<T> {
        if rho.len() != product(&self.shape)? || rho.iter().any(|v| !v.is_finite_value()) {
            return Err(invalid("Poisson density must be finite and match the grid"));
        }
        self.load_density(|at| Complex::new(rho[at], T::ZERO))?;
        self.parseval_quadratic_form()
    }
    /// The sum over the transformed density in the solver's own precision.
    fn parseval_quadratic_form(&self) -> Result<T> {
        let (density, kernel) = (self.workspace.as_slice(), self.kernel.as_slice());
        let sum = if T::PRECISION == crate::storage::Precision::Float64 {
            // The float64 sum is the one running sum it always was.
            density
                .iter()
                .zip(kernel)
                .map(|(rho, kernel)| rho.norm_sqr() * kernel.re)
                .fold(-T::ZERO, |sum, term| sum + term)
        } else {
            // A float32 running sum of hundreds of thousands of terms loses the low digits of
            // every term added late: halves are summed separately down to short runs.
            pairwise_parseval(density, kernel)
        };
        let value = sum * self.dv * self.dv / T::constant(self.workspace.as_slice().len() as f64);
        if !value.is_finite_value() {
            return Err(crate::Error::Kernel(
                "Poisson quadratic form overflowed".into(),
            ));
        }
        Ok(value)
    }
    pub fn solve_into(&mut self, rho: &[Complex<T>], out: &mut [Complex<T>]) -> Result<()> {
        if out.len() != rho.len() {
            return Err(invalid("Poisson output must match its density"));
        }
        self.check_density(rho)?;
        self.solve_density(|at| rho[at])?;
        self.store(|at, value| out[at] = value);
        Ok(())
    }
    /// The Hartree potential of a real density, in place: `field` holds the density on entry and
    /// its potential on return (the real part of what [`Self::solve_into`] returns for the same
    /// density). No complex copy of the grid exists on either side.
    pub fn solve_real_in_place(&mut self, field: &mut [T]) -> Result<()> {
        if field.len() != product(&self.shape)? || field.iter().any(|v| !v.is_finite_value()) {
            return Err(invalid("Poisson density must be finite and match the grid"));
        }
        self.solve_density(|at| Complex::new(field[at], T::ZERO))?;
        self.store(|at, value| field[at] = value.re);
        Ok(())
    }
    /// The workspace times the kernel, transformed back.
    fn convolve(&mut self) -> Result<()> {
        for (value, kernel) in self
            .workspace
            .as_mut_slice()
            .iter_mut()
            .zip(self.kernel.as_slice())
        {
            *value *= kernel * self.dv;
        }
        // Only the grid's corner of the padded box is wanted, and only it is defined.
        self.fft
            .transform_filled(self.workspace.as_mut_slice(), true, self.shape)?;
        self.check_convolved()
    }
    /// An error unless every grid point of the convolved workspace is finite.
    fn check_convolved(&self) -> Result<()> {
        let [nx, ny, nz] = self.shape;
        let [_, ly, lz] = self.padded;
        let finite = (0..nx).all(|i| {
            (0..ny).all(|j| {
                let start = (i * ly + j) * lz;
                self.workspace.as_slice()[start..start + nz]
                    .iter()
                    .all(|v| v.re.is_finite_value() && v.im.is_finite_value())
            })
        });
        if !finite {
            return Err(crate::Error::Kernel(
                "Poisson convolution overflowed".into(),
            ));
        }
        Ok(())
    }
    /// Hands every grid point of the convolved workspace to `out(at, value)`.
    fn store(&self, mut out: impl FnMut(usize, Complex<T>)) {
        let [nx, ny, nz] = self.shape;
        let [_, ly, lz] = self.padded;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    out(
                        (i * ny + j) * nz + k,
                        self.workspace.as_slice()[(i * ly + j) * lz + k],
                    );
                }
            }
        }
    }
}

/// The float32 instance of [`Poisson`].
pub type PoissonF32 = Poisson<f32>;
/// The spectral Laplacian of a real field of the grid, in the precision `T` of the field.
pub fn spectral_laplacian<T: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[T],
) -> Result<Buffer<T>> {
    if samples.len() != grid.index.points() {
        return Err(invalid("Laplacian input does not match the grid"));
    }
    let mut values = ctx.allocate::<Complex<T>>(samples.len())?;
    for (v, s) in values.as_mut_slice().iter_mut().zip(samples) {
        *v = Complex::new(*s, T::ZERO);
    }
    let mut fft = Fft3::<T>::new(ctx, grid.index.shape())?;
    fft.transform(values.as_mut_slice(), false)?;
    let shape = grid.index.shape();
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                values.as_mut_slice()[(i * shape[1] + j) * shape[2] + k] *=
                    T::constant(-wave_squared(shape, &grid.step, [i, j, k], true));
            }
        }
    }
    fft.transform(values.as_mut_slice(), true)?;
    let mut out = ctx.allocate(samples.len())?;
    for (v, s) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
        *v = s.re;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::{Complex32 as C32, Complex64 as C64};

    /// Reproducible numbers in [-1, 1).
    fn numbers(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.
        }
    }

    #[test]
    fn a_transform_of_a_corner_gives_the_numbers_of_the_whole_transform() {
        // 35360 points, uneven in every direction: the transform runs on every worker.
        let shape = [40, 34, 26];
        let points = shape[0] * shape[1] * shape[2];
        let at = |i: usize, j: usize, k: usize| (i * shape[1] + j) * shape[2] + k;
        for threads in [1, 4] {
            let ctx = Context::new(Some(threads), 1 << 28).unwrap();
            let mut fft = Fft3::new(&ctx, shape).unwrap();
            for filled in [[17, 13, 11], [1, 34, 7], shape] {
                let mut next = numbers(7);
                let mut density = vec![C64::default(); points];
                for i in 0..filled[0] {
                    for j in 0..filled[1] {
                        for k in 0..filled[2] {
                            density[at(i, j, k)] = C64::new(next(), next());
                        }
                    }
                }
                let mut whole = density.clone();
                fft.transform(&mut whole, false).unwrap();
                let mut corner = density;
                fft.transform_filled(&mut corner, false, filled).unwrap();
                for (index, (a, b)) in whole.iter().zip(&corner).enumerate() {
                    assert!(
                        a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits(),
                        "forward at {index}, {threads} threads, {filled:?}"
                    );
                }
                // The inverse transform of a whole spectrum: only the corner is defined.
                let spectrum: Vec<C64> = (0..points).map(|_| C64::new(next(), next())).collect();
                let mut whole = spectrum.clone();
                fft.transform(&mut whole, true).unwrap();
                let mut corner = spectrum;
                fft.transform_filled(&mut corner, true, filled).unwrap();
                for i in 0..filled[0] {
                    for j in 0..filled[1] {
                        for k in 0..filled[2] {
                            let (a, b) = (whole[at(i, j, k)], corner[at(i, j, k)]);
                            assert!(
                                a.re.to_bits() == b.re.to_bits()
                                    && a.im.to_bits() == b.im.to_bits(),
                                "inverse at {i} {j} {k}, {threads} threads, {filled:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// What the transform of a box is, written line by line: every line of z, then of y, then
    /// of x, each gathered alone into a vector and transformed by its own plan, the 1/N scale
    /// applied where the x lines are written back.
    fn transform_line_by_line<F: Real>(
        values: &mut [Complex<F>],
        shape: [usize; 3],
        inverse: bool,
    ) {
        let [nx, ny, nz] = shape;
        let mut planner = FftPlanner::<F>::new();
        let mut planned = |n: usize| {
            if inverse {
                planner.plan_fft_inverse(n)
            } else {
                planner.plan_fft_forward(n)
            }
        };
        let (px, py, pz) = (planned(nx), planned(ny), planned(nz));
        let scale = F::constant(1. / values.len() as f64);
        for (axis, stride, n, plan) in [(2, 1, nz, &pz), (1, nz, ny, &py), (0, ny * nz, nx, &px)] {
            for start in 0..values.len() {
                let (i, j, k) = (start / (ny * nz), start / nz % ny, start % nz);
                let first = match axis {
                    2 => k == 0,
                    1 => j == 0,
                    _ => i == 0,
                };
                if !first {
                    continue;
                }
                let mut line: Vec<Complex<F>> =
                    (0..n).map(|index| values[start + index * stride]).collect();
                plan.process(&mut line);
                for (index, value) in line.into_iter().enumerate() {
                    values[start + index * stride] = if axis == 0 && inverse {
                        value * scale
                    } else {
                        value
                    };
                }
            }
        }
    }

    /// The transform of a box in batches of 1, 3 (which leaves a remainder in every row) and
    /// 8 lines, and on 1 and 4 workers, whole or of a corner, gives for every line the numbers
    /// of that line transformed alone.
    fn a_line_is_the_same_alone_or_in_a_batch<F: Real + Into<f64>>(shape: [usize; 3]) {
        let points = shape[0] * shape[1] * shape[2];
        assert!(
            points >= PARALLEL_POINTS,
            "the box must run on every worker"
        );
        let at = |i: usize, j: usize, k: usize| (i * shape[1] + j) * shape[2] + k;
        let same = |a: Complex<F>, b: Complex<F>| {
            Into::<f64>::into(a.re).to_bits() == Into::<f64>::into(b.re).to_bits()
                && Into::<f64>::into(a.im).to_bits() == Into::<f64>::into(b.im).to_bits()
        };
        let mut next = numbers(11);
        let mut random = |count: usize| -> Vec<Complex<F>> {
            (0..count)
                .map(|_| Complex::new(F::constant(next()), F::constant(next())))
                .collect()
        };
        let spectrum = random(points);
        let corner = [shape[0] / 2 + 1, shape[1] / 3 + 1, shape[2] / 2];
        let mut density = random(points);
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    if i >= corner[0] || j >= corner[1] || k >= corner[2] {
                        density[at(i, j, k)] = Complex::default();
                    }
                }
            }
        }
        let mut whole_forward = density.clone();
        transform_line_by_line(&mut whole_forward, shape, false);
        let mut whole_inverse = spectrum.clone();
        transform_line_by_line(&mut whole_inverse, shape, true);
        for threads in [1, 4] {
            let ctx = Context::new(Some(threads), 1 << 28).unwrap();
            let mut fft = Fft3::<F>::new(&ctx, shape).unwrap();
            assert_eq!(fft.batch, BATCH_LINES, "a roomy context batches fully");
            for batch in [1, 3, BATCH_LINES] {
                fft.batch = batch;
                let context = format!("{threads} workers, batch {batch}, shape {shape:?}");
                let mut got = density.clone();
                fft.transform(&mut got, false).unwrap();
                assert!(
                    got.iter().zip(&whole_forward).all(|(a, b)| same(*a, *b)),
                    "forward, {context}"
                );
                let mut got = density.clone();
                fft.transform_filled(&mut got, false, corner).unwrap();
                assert!(
                    got.iter().zip(&whole_forward).all(|(a, b)| same(*a, *b)),
                    "forward of a corner, {context}"
                );
                let mut got = spectrum.clone();
                fft.transform(&mut got, true).unwrap();
                assert!(
                    got.iter().zip(&whole_inverse).all(|(a, b)| same(*a, *b)),
                    "inverse, {context}"
                );
                // After an inverse transform of a corner only the corner is defined.
                let mut got = spectrum.clone();
                fft.transform_filled(&mut got, true, corner).unwrap();
                for i in 0..corner[0] {
                    for j in 0..corner[1] {
                        for k in 0..corner[2] {
                            assert!(
                                same(got[at(i, j, k)], whole_inverse[at(i, j, k)]),
                                "inverse of a corner at {i} {j} {k}, {context}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_line_is_the_same_alone_or_in_a_batch_in_double_precision() {
        // Smooth, prime and mixed lengths, so that rustfft plans butterflies, mixed radix and
        // Bluestein; none a multiple of the batch.
        for shape in [[40, 34, 26], [37, 29, 41], [3, 131, 97], [64, 9, 61]] {
            a_line_is_the_same_alone_or_in_a_batch::<f64>(shape);
        }
    }

    #[test]
    fn a_line_is_the_same_alone_or_in_a_batch_in_single_precision() {
        for shape in [[40, 34, 26], [37, 29, 41]] {
            a_line_is_the_same_alone_or_in_a_batch::<f32>(shape);
        }
    }

    #[test]
    fn a_context_with_no_room_for_a_batch_transforms_one_line_at_a_time() {
        let shape = [40, 34, 26];
        // After the plans, 1/64 of what is free is less than two lines.
        let ctx = Context::new(Some(2), 300_000).unwrap();
        let mut fft = Fft3::new(&ctx, shape).unwrap();
        assert_eq!(fft.batch, 1);
        let roomy = Context::new(Some(2), 1 << 28).unwrap();
        let mut batched = Fft3::new(&roomy, shape).unwrap();
        assert_eq!(batched.batch, BATCH_LINES);
        let mut next = numbers(3);
        let density: Vec<C64> = (0..40 * 34 * 26)
            .map(|_| C64::new(next(), next()))
            .collect();
        let (mut a, mut b) = (density.clone(), density);
        fft.transform(&mut a, false).unwrap();
        batched.transform(&mut b, false).unwrap();
        assert!(a
            .iter()
            .zip(&b)
            .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()));
    }

    #[test]
    fn poisson_f32_matches_f64_and_uses_half_buffer_memory() {
        let shape = [24, 24, 24];
        let h = 0.25;
        let center = Vector3::new(3.0, 3.0, 3.0);
        let alpha = 0.8;
        let norm = (alpha / PI).powf(1.5);
        for periodic in [false, true] {
            let grid =
                SpatialGrid::new(shape, [0.; 3], [h, 0., 0., 0., h, 0., 0., 0., h], periodic)
                    .unwrap();
            let points = grid.index.points();
            let rho64: Vec<C64> = (0..points)
                .map(|idx| {
                    let r2 = (Vector3::from(grid.point(idx)) - center).norm_squared();
                    C64::new(norm * (-alpha * r2).exp(), 0.)
                })
                .collect();
            let rho32_real: Vec<f32> = rho64.iter().map(|v| v.re as f32).collect();
            let rho32_c: Vec<C32> = rho64.iter().map(|v| C32::new(v.re as f32, 0.)).collect();

            let ctx64 = Context::new(Some(1), 512 << 20).unwrap();
            let mut p64 = if periodic {
                Poisson::periodic(&ctx64, &grid).unwrap()
            } else {
                Poisson::isolated(&ctx64, &grid).unwrap()
            };
            let eh64 = 0.5 * p64.quadratic_form(&rho64).unwrap();
            let mut pot64 = vec![C64::default(); points];
            p64.solve_into(&rho64, &mut pot64).unwrap();
            let peak64 = ctx64.memory_peak();
            let fork64 = p64.fork_bytes();

            let ctx32 = Context::new(Some(1), 512 << 20).unwrap();
            let mut p32 = if periodic {
                PoissonF32::periodic(&ctx32, &grid).unwrap()
            } else {
                PoissonF32::isolated(&ctx32, &grid).unwrap()
            };
            let eh32_real = 0.5 * p32.quadratic_form_real(&rho32_real).unwrap();
            let eh32_c = 0.5 * p32.quadratic_form(&rho32_c).unwrap();
            let mut pot32 = vec![C32::default(); points];
            p32.solve_into(&rho32_c, &mut pot32).unwrap();
            let mut field32 = rho32_real.clone();
            p32.solve_real_in_place(&mut field32).unwrap();
            let peak32 = ctx32.memory_peak();
            let fork32 = p32.fork_bytes();

            let eh32_widened = f64::from(eh32_real);
            assert!(
                (eh32_widened - eh64).abs() < 1e-5,
                "periodic={periodic}: |dE_H| = {:e}",
                (eh32_widened - eh64).abs()
            );
            assert!((eh32_c - eh32_real).abs() < 1e-12);
            let max_pot_diff = pot64
                .iter()
                .zip(&pot32)
                .map(|(a, b)| (a.re - b.re as f64).abs())
                .fold(0f64, f64::max);
            assert!(max_pot_diff < 1e-5, "max_pot_diff = {max_pot_diff:e}");
            assert!(
                (peak32 as f64) <= 0.55 * (peak64 as f64),
                "periodic={periodic}: peak32={peak32}, peak64={peak64}, ratio={:.3}",
                peak32 as f64 / peak64 as f64
            );
            assert!(
                (fork32 as f64) <= 0.55 * (fork64 as f64),
                "fork32={fork32}, fork64={fork64}"
            );
        }

        // Also check screened and slab modes.
        let grid_iso =
            SpatialGrid::new(shape, [0.; 3], [h, 0., 0., 0., h, 0., 0., 0., h], false).unwrap();
        let grid_per =
            SpatialGrid::new(shape, [0.; 3], [h, 0., 0., 0., h, 0., 0., 0., h], true).unwrap();
        let points = grid_iso.index.points();
        let rho64: Vec<C64> = (0..points)
            .map(|idx| {
                let r2 = (Vector3::from(grid_iso.point(idx)) - center).norm_squared();
                C64::new(norm * (-alpha * r2).exp(), 0.)
            })
            .collect();
        let rho32: Vec<f32> = rho64.iter().map(|v| v.re as f32).collect();

        let ctx64 = Context::new(Some(1), 512 << 20).unwrap();
        let ctx32 = Context::new(Some(1), 512 << 20).unwrap();
        let mut s64 = Poisson::screened(&ctx64, &grid_iso, 0.3).unwrap();
        let mut s32 = PoissonF32::screened(&ctx32, &grid_iso, 0.3).unwrap();
        let diff_scr = 0.5
            * (s64.quadratic_form(&rho64).unwrap()
                - f64::from(s32.quadratic_form_real(&rho32).unwrap()))
            .abs();
        assert!(diff_scr < 1e-5, "screened |dE_H| = {diff_scr:e}");

        let mut b64 = Poisson::slab(&ctx64, &grid_per, 2).unwrap();
        let mut b32 = PoissonF32::slab(&ctx32, &grid_per, 2).unwrap();
        let diff_slab = 0.5
            * (b64.quadratic_form(&rho64).unwrap()
                - f64::from(b32.quadratic_form_real(&rho32).unwrap()))
            .abs();
        assert!(diff_slab < 1e-5, "slab |dE_H| = {diff_slab:e}");
    }
}
