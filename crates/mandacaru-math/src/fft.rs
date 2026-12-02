//! Bounded reusable FFT workspaces; no process-global plans or thread pools.
use super::{invalid, SpatialGrid};
use crate::{product, Buffer, Context, Reservation, Result};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex64 as C64;
use rustfft::{Fft, FftPlanner};
use std::{f64::consts::PI, sync::Arc};

/// The number of points of a transform from which its lines are split over the workers; a
/// smaller one runs on one worker, where the split costs more than it saves.
pub const PARALLEL_POINTS: usize = 32768;

pub struct Fft3 {
    context: Context,
    shape: [usize; 3],
    forward: Vec<Arc<dyn Fft<f64>>>,
    backward: Vec<Arc<dyn Fft<f64>>>,
    workers: Vec<FftWorker>,
    _plans: Reservation,
    _metadata: Reservation,
}
struct FftWorker {
    line: Buffer<C64>,
    scratch: Buffer<C64>,
}
impl Fft3 {
    pub fn new(ctx: &Context, shape: [usize; 3]) -> Result<Self> {
        if shape.contains(&0) {
            return Err(invalid("FFT dimensions must be positive"));
        }
        let n = shape[0].max(shape[1]).max(shape[2]);
        product(&shape)?;
        // Covers rustfft's factorization, twiddle arrays and planner metadata.
        let plans = ctx.reserve(product(&[n, 4096])?)?;
        let mut planner = FftPlanner::new();
        let forward: Vec<_> = shape.iter().map(|&n| planner.plan_fft_forward(n)).collect();
        let backward: Vec<_> = shape.iter().map(|&n| planner.plan_fft_inverse(n)).collect();
        let work = forward
            .iter()
            .chain(&backward)
            .map(|p| p.get_inplace_scratch_len())
            .max()
            .unwrap_or(0);
        let workers = ctx.width().min(shape[0].max(shape[1] * shape[2]));
        Ok(Self {
            context: ctx.clone(),
            shape,
            forward,
            backward,
            workers: (0..workers)
                .map(|_| {
                    Ok(FftWorker {
                        line: ctx.allocate(n)?,
                        scratch: ctx.allocate(work)?,
                    })
                })
                .collect::<Result<_>>()?,
            _plans: plans,
            _metadata: ctx.reserve(product(&[workers, n, 64])?)?,
        })
    }
    /// A transform of the same shape that shares this one's plans and owns one worker: the
    /// transform of one lane of a parallel region, which runs on the lane's own thread.
    fn fork(&self, ctx: &Context) -> Result<Self> {
        let n = self.shape[0].max(self.shape[1]).max(self.shape[2]);
        let plans = ctx.reserve(product(&[n, 4096])?)?;
        let metadata = ctx.reserve(product(&[n, 64])?)?;
        Ok(Self {
            context: ctx.clone(),
            shape: self.shape,
            forward: self.forward.clone(),
            backward: self.backward.clone(),
            workers: vec![FftWorker {
                line: ctx.allocate(n)?,
                scratch: ctx.allocate(self.scratch_len())?,
            }],
            _plans: plans,
            _metadata: metadata,
        })
    }
    /// The bytes [`Fft3::fork`] reserves.
    fn fork_bytes(&self) -> usize {
        let n = self.shape[0].max(self.shape[1]).max(self.shape[2]);
        n.saturating_mul(4096 + 64 + 16)
            .saturating_add(self.scratch_len().saturating_mul(16))
    }
    fn scratch_len(&self) -> usize {
        self.workers
            .first()
            .map_or(0, |worker| worker.scratch.as_slice().len())
    }
    pub fn transform(&mut self, values: &mut [C64], inverse: bool) -> Result<()> {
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
        values: &mut [C64],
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
        context.run(|| self.transform_inner(values, inverse, filled))
    }
    fn transform_inner(
        &mut self,
        values: &mut [C64],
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
        let scale = inverse.then(|| 1. / values.len() as f64);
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
                let mut planes: Vec<&mut [C64]> =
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
                let mut planes: Vec<&mut [C64]> =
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
                let chunk = plane_len.div_ceil(worker_count);
                let actual = plane_len.div_ceil(chunk);
                let mut stripes: Vec<Vec<&mut [C64]>> =
                    (0..actual).map(|_| Vec::with_capacity(nx)).collect();
                for plane in values.chunks_mut(plane_len) {
                    for (stripe, slice) in stripes.iter_mut().zip(plane.chunks_mut(chunk)) {
                        stripe.push(slice);
                    }
                }
                mandacaru_kernels::runtime::region(|scope| {
                    for (index, (mut stripe, worker)) in
                        stripes.into_iter().zip(&mut self.workers).enumerate()
                    {
                        let task = move || {
                            let line = &mut worker.line.as_mut_slice()[..nx];
                            for column in 0..stripe[0].len() {
                                // The columns of the wanted corner only, after an inverse
                                // transform of a corner.
                                let at = index * chunk + column;
                                if inverse && (at / nz >= fy || at % nz >= fz) {
                                    continue;
                                }
                                for x in 0..nx {
                                    line[x] = stripe[x][column];
                                }
                                plan.process_with_scratch(line, worker.scratch.as_mut_slice());
                                match scale {
                                    Some(scale) => {
                                        for x in 0..nx {
                                            stripe[x][column] = line[x] * scale;
                                        }
                                    }
                                    None => {
                                        for x in 0..nx {
                                            stripe[x][column] = line[x];
                                        }
                                    }
                                }
                            }
                        };
                        scope.spawn(task);
                    }
                });
            }
        }
        Ok(())
    }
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
pub struct Poisson {
    pub shape: [usize; 3],
    pub padded: [usize; 3],
    /// Shared with the forks of this solver ([`Poisson::fork`]); it changes only while the
    /// solver is built.
    kernel: Arc<Buffer<C64>>,
    fft: Fft3,
    workspace: Buffer<C64>,
    dv: f64,
}
impl Poisson {
    /// Isolated erfc(omega R)/R. Subtract the smooth long-range kernel from
    /// the isolated Coulomb discretization on the same non-wrapping box.
    pub fn screened(ctx: &Context, grid: &SpatialGrid, omega: f64) -> Result<Self> {
        if !omega.is_finite() || omega < 0. || grid.periodic {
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
        let mut long = ctx.allocate::<C64>(product(&padded)?)?;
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
                    long.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] = C64::new(
                        if r > 0. {
                            libm::erf(omega * r) / r
                        } else {
                            2. * omega / PI.sqrt()
                        },
                        0.,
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
                        C64::new(value / grid.index.dv(), 0.);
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
        let size = product(&padded)?;
        let mut kernel = ctx.allocate::<C64>(size)?;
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
                    kernel.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] = C64::new(
                        if r > 0. {
                            libm::erf(split * r) / r
                        } else {
                            2. * split / PI.sqrt()
                        },
                        0.,
                    );
                }
            }
        }
        let mut fft = Fft3::new(ctx, padded)?;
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
                    kernel.as_mut_slice()[(i * padded[1] + j) * padded[2] + k] += short / dv;
                }
            }
        }
        Ok(Self {
            shape,
            padded,
            kernel: Arc::new(kernel),
            fft,
            workspace: ctx.allocate(size)?,
            dv,
        })
    }
    pub fn periodic(ctx: &Context, grid: &SpatialGrid) -> Result<Self> {
        let shape = grid.index.shape();
        let size = grid.index.points();
        let dv = grid.index.dv();
        let mut kernel = ctx.allocate::<C64>(size)?;
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    let g = wave_squared(shape, &grid.step, [i, j, k], true);
                    kernel.as_mut_slice()[(i * shape[1] + j) * shape[2] + k] =
                        C64::new(if g > 0. { 4. * PI / g / dv } else { 0. }, 0.);
                }
            }
        }
        Ok(Self {
            shape,
            padded: shape,
            kernel: Arc::new(kernel),
            fft: Fft3::new(ctx, shape)?,
            workspace: ctx.allocate(size)?,
            dv,
        })
    }
    /// The kernel while the solver is being built; refused once a fork shares it.
    fn kernel_mut(&mut self) -> Result<&mut [C64]> {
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
            workspace: ctx.allocate(product(&self.padded)?)?,
            dv: self.dv,
        })
    }
    /// The bytes [`Poisson::fork`] reserves.
    pub fn fork_bytes(&self) -> usize {
        product(&self.padded)
            .unwrap_or(usize::MAX)
            .saturating_mul(std::mem::size_of::<C64>())
            .saturating_add(self.fft.fork_bytes())
    }
    fn prepare_density(&mut self, rho: &[C64]) -> Result<()> {
        if rho.len() != product(&self.shape)?
            || rho.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(invalid("Poisson density must be finite and match the grid"));
        }
        self.load_density(|at| rho[at])
    }
    /// The padded workspace holding the transform of the density `rho(at)` (`at` the flat grid
    /// index), zero outside the grid.
    fn load_density(&mut self, rho: impl Fn(usize) -> C64) -> Result<()> {
        let [nx, ny, nz] = self.shape;
        let [_, ly, lz] = self.padded;
        self.workspace.as_mut_slice().fill(C64::default());
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    self.workspace.as_mut_slice()[(i * ly + j) * lz + k] =
                        rho((i * ny + j) * nz + k);
                }
            }
        }
        // The density fills the corner of the padded box: the rest is zero.
        self.fft
            .transform_filled(self.workspace.as_mut_slice(), false, self.shape)?;
        Ok(())
    }
    /// `Re integral rho* V[rho]`, using Parseval on the same discrete kernel.
    /// A Coulomb diagonal needs no inverse transform or potential grid.
    pub fn quadratic_form(&mut self, rho: &[C64]) -> Result<f64> {
        self.prepare_density(rho)?;
        let value = self
            .workspace
            .as_slice()
            .iter()
            .zip(self.kernel.as_slice())
            .map(|(rho, kernel)| rho.norm_sqr() * kernel.re)
            .sum::<f64>()
            * self.dv
            * self.dv
            / self.workspace.as_slice().len() as f64;
        if !value.is_finite() {
            return Err(crate::Error::Kernel(
                "Poisson quadratic form overflowed".into(),
            ));
        }
        Ok(value)
    }
    pub fn solve_into(&mut self, rho: &[C64], out: &mut [C64]) -> Result<()> {
        if out.len() != rho.len() {
            return Err(invalid("Poisson output must match its density"));
        }
        self.prepare_density(rho)?;
        self.convolve()?;
        self.store(|at, value| out[at] = value);
        Ok(())
    }
    /// The Hartree potential of a real density, in place: `field` holds the density on entry and
    /// its potential on return (the real part of what [`Self::solve_into`] returns for the same
    /// density). No complex copy of the grid exists on either side.
    pub fn solve_real_in_place(&mut self, field: &mut [f64]) -> Result<()> {
        if field.len() != product(&self.shape)? || field.iter().any(|v| !v.is_finite()) {
            return Err(invalid("Poisson density must be finite and match the grid"));
        }
        self.load_density(|at| C64::new(field[at], 0.))?;
        self.convolve()?;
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
        let [nx, ny, nz] = self.shape;
        let [_, ly, lz] = self.padded;
        let finite = (0..nx).all(|i| {
            (0..ny).all(|j| {
                let start = (i * ly + j) * lz;
                self.workspace.as_slice()[start..start + nz]
                    .iter()
                    .all(|v| v.re.is_finite() && v.im.is_finite())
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
    fn store(&self, mut out: impl FnMut(usize, C64)) {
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
pub fn spectral_laplacian(
    ctx: &Context,
    grid: &SpatialGrid,
    samples: &[f64],
) -> Result<Buffer<f64>> {
    if samples.len() != grid.index.points() {
        return Err(invalid("Laplacian input does not match the grid"));
    }
    let mut values = ctx.allocate::<C64>(samples.len())?;
    for (v, s) in values.as_mut_slice().iter_mut().zip(samples) {
        *v = C64::new(*s, 0.);
    }
    let mut fft = Fft3::new(ctx, grid.index.shape())?;
    fft.transform(values.as_mut_slice(), false)?;
    let shape = grid.index.shape();
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                values.as_mut_slice()[(i * shape[1] + j) * shape[2] + k] *=
                    -wave_squared(shape, &grid.step, [i, j, k], true);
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
}
