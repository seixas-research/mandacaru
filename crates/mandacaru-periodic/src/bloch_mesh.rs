//! Bloch states of a converged crystal on a uniform k mesh: the one owner of the mesh indexing,
//! of the frames re-diagonalized at the mesh points, of the PAW one-center geometry of their
//! overlaps, and of the checks every consumer needs (a converged SCF, isolated band groups). The
//! Berry quantities (`periodic::berry`) and the Wannier functions (`periodic::wannier`) are built
//! on it. Atomic units.
//!
//! A mesh is `k = origin + sum_j (i_j / n_j) G_j` in C order (`i_2` fastest). A displacement that
//! leaves the zone reuses the frame of the wrapped point with the true `b`: the periodic gauge
//! `u_{k+G} = e^{-iG.r} u_k` closes every loop with no extra phase.
use super::{
    invalid,
    setup::PeriodicSetup,
    wannier::sampling::{self, Augmentation, Frame},
    Crystal, PeriodicResult,
};
use crate::real::PeriodicReal;
use mandacaru_math::{product, raised_tolerance, Context, Error, Real, Reservation, Result};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;
use std::f64::consts::PI;

/// The matrices of the points a pass visits, kept for a second pass over the same list of points
/// (the window pass and the transitions pass of the dielectric function), so that each point's
/// matrices are formed once.
///
/// What the second pass reads is what it would have formed itself: a point's matrices depend on
/// the chunk of points it was formed in (the setup cuts its sphere sums by the number of points a
/// call takes), so a chunk is kept whole, under the exact list of its points, and the chunks
/// themselves are fixed by the problem alone ([`Sampler::visit_listed_keeping`]). Which chunks are
/// kept is the only thing the budget decides: a chunk that does not fit is formed again by the
/// second pass, the same bits. What is kept is reserved before it is formed: the matrices of a
/// chunk from the context, its Bloch samples by their own buffers. The kept chunks together stay
/// within a quarter of the memory that is free when the store is made; [`Kept::release`] gives
/// them all back, for a pass that needs the memory.
#[derive(Default)]
pub struct Kept<R: PeriodicReal = f64> {
    cap: usize,
    bytes: usize,
    chunks: Vec<KeptChunk<R>>,
}

struct KeptChunk<R: PeriodicReal> {
    fractional: Vec<[f64; 3]>,
    points: Vec<super::KPoint<R>>,
    /// What the chunk's matrices hold of the context's budget.
    hold: Reservation,
    /// The chunk's share of the cap: its samples and its matrices.
    bytes: usize,
}

impl<R: PeriodicReal> Kept<R> {
    /// Keeps nothing: a pass that is handed it forms every chunk and reads none.
    pub fn none() -> Self {
        Self::default()
    }

    /// Keeps up to a quarter of the memory `ctx` has free now (the rule of the setup's other
    /// tables that size themselves by the free memory).
    pub fn within(ctx: &Context) -> Self {
        Self {
            cap: ctx.free_budget_bytes() / 4,
            ..Self::default()
        }
    }

    /// Whether any chunk is held.
    pub fn holds(&self) -> bool {
        !self.chunks.is_empty()
    }

    /// Whether the store may still keep a chunk, one of which is not held until its points have
    /// been visited, though its matrices are reserved before they are formed.
    pub fn keeping(&self) -> bool {
        self.cap > 0
    }

    /// Gives back every chunk and keeps no more: for the pass that needs the memory.
    pub fn release(&mut self) {
        self.chunks.clear();
        self.bytes = 0;
        self.cap = 0;
    }

    /// The reservation of the matrices of `points` points to be formed, when their chunk (`per_point`
    /// bytes each with its samples) fits what the store may still hold; `None` otherwise.
    fn admit(
        &self,
        ctx: &Context,
        points: usize,
        per_point: usize,
        matrices: usize,
    ) -> Result<Option<Reservation>> {
        let bytes = product(&[points, per_point])?;
        if self
            .bytes
            .checked_add(bytes)
            .is_none_or(|all| all > self.cap)
        {
            return Ok(None);
        }
        Ok(ctx.reserve(product(&[points, matrices])?).ok())
    }

    fn push(&mut self, chunk: KeptChunk<R>) {
        self.bytes += chunk.bytes;
        self.chunks.push(chunk);
    }

    /// The chunk formed at exactly these points, taken out of the store.
    fn take(&mut self, fractional: &[[f64; 3]]) -> Option<KeptChunk<R>> {
        let at = self
            .chunks
            .iter()
            .position(|c| c.fractional == fractional)?;
        let chunk = self.chunks.remove(at);
        self.bytes -= chunk.bytes;
        Some(chunk)
    }
}

/// What a pass of [`Sampler::visit_at`] does with the matrices of its chunks.
enum Reuse<'k, R: PeriodicReal> {
    /// Forms them and drops them after the chunk.
    No,
    /// Keeps the chunks the store admits.
    Keep(&'k mut Kept<R>),
    /// Reads the chunks the store holds, forms the others.
    Read(&'k mut Kept<R>),
}

/// The smallest gap (Hartree) that separates a band group from its neighbors.
pub const SEPARATION: f64 = 1e-6;

/// Rounding units of a level below which two levels of a k-point are not told apart at a
/// precision whose rounding exceeds [`SEPARATION`]: eigenvalues of a float32 Hamiltonian carry
/// a few units of noise, which would split a degenerate set of the exact one.
const SEPARATION_UNITS: u32 = 64;

/// [`SEPARATION`] in the scalar `R`, raised to [`SEPARATION_UNITS`] of its rounding where that is
/// larger (float64 keeps `1e-6`).
pub fn separation<R: Real>() -> R {
    raised_tolerance::<R>(SEPARATION, SEPARATION_UNITS)
}

/// The degenerate sets of a k-point's `levels` (ascending): the runs of consecutive bands, each
/// within [`SEPARATION`] of the next. The states of a set are mixed by whatever gauge the
/// diagonalization picked, so only quantities summed over a whole set are gauge independent.
pub fn degenerate_sets<R: Real>(levels: &[R]) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    let gap = separation::<R>();
    for b in 1..=levels.len() {
        if b == levels.len() || (levels[b] - levels[b - 1]).mag() > gap {
            out.push(start..b);
            start = b;
        }
    }
    out
}

/// The indexing of a uniform mesh `origin + i / size` (fractional, C order).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshIndex {
    pub size: [usize; 3],
    pub origin: [f64; 3],
}

impl MeshIndex {
    pub fn new(size: [usize; 3], origin: [f64; 3]) -> Result<Self> {
        if size.contains(&0) || size.iter().any(|n| *n > i32::MAX as usize) {
            return Err(invalid("a k mesh needs a positive size in every direction"));
        }
        product(&size)?;
        if origin.iter().any(|v| !v.is_finite()) {
            return Err(invalid("a k mesh origin must be finite"));
        }
        Ok(Self { size, origin })
    }
    pub fn points(&self) -> usize {
        self.size.iter().product()
    }
    /// The mesh indices `(i_0, i_1, i_2)` of point `index`.
    pub fn indices(&self, index: usize) -> [usize; 3] {
        let [_, n1, n2] = self.size;
        [index / (n1 * n2), (index / n2) % n1, index % n2]
    }
    pub fn index(&self, at: [usize; 3]) -> usize {
        let [_, n1, n2] = self.size;
        (at[0] * n1 + at[1]) * n2 + at[2]
    }
    /// The index `steps` points further along `direction`, wrapping at the zone edge.
    pub fn advance(&self, index: usize, direction: usize, steps: usize) -> usize {
        let mut at = self.indices(index);
        at[direction] = (at[direction] + steps) % self.size[direction];
        self.index(at)
    }
    /// The index displaced by the integer mesh step `step`, wrapping at the zone edge.
    pub fn shift(&self, index: usize, step: [i32; 3]) -> usize {
        let origin = self.indices(index);
        let at: [usize; 3] = std::array::from_fn(|a| {
            (origin[a] as i64 + step[a] as i64).rem_euclid(self.size[a] as i64) as usize
        });
        self.index(at)
    }
    /// The fractional k-point of mesh indices `at`.
    pub fn fractional(&self, at: [usize; 3]) -> [f64; 3] {
        std::array::from_fn(|a| self.origin[a] + at[a] as f64 / self.size[a] as f64)
    }
    /// The fractional k-point of point `index`.
    pub fn point(&self, index: usize) -> [f64; 3] {
        self.fractional(self.indices(index))
    }
}

/// A converged crystal with the setup that makes its states at any k-point and the PAW
/// one-center geometry of their overlaps.
pub struct Sampler<'a, R: PeriodicReal = f64> {
    pub crystal: &'a Crystal<R>,
    pub state: &'a PeriodicResult<R>,
    pub setup: &'a PeriodicSetup,
    /// Lattice vectors as columns (Bohr).
    pub lattice: Matrix3<f64>,
    /// Reciprocal lattice vectors `G_j` as columns (1/Bohr), `G_i . a_j = 2 pi delta_ij`.
    pub reciprocal: Matrix3<f64>,
    augmentation: Augmentation<'a, R>,
}

impl<'a, R: PeriodicReal> Sampler<'a, R> {
    /// The cell's lattice vectors (columns) in the scalar `R` of the run: the geometry is rounded
    /// once, and the mesh vectors and the plane-wave sets are formed from it in `R`.
    pub fn lattice_in(&self) -> Matrix3<R> {
        self.lattice.map(R::constant)
    }
    /// The reciprocal vectors (columns) in the scalar `R` of the run.
    pub fn reciprocal_in(&self) -> Matrix3<R> {
        self.reciprocal.map(R::constant)
    }
}

impl<'a, R: PeriodicReal> Sampler<'a, R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// Refuses an unconverged SCF (its states would belong to an unconverged Hamiltonian) and a
    /// setup that describes another cell.
    pub fn new(
        crystal: &'a Crystal<R>,
        state: &'a PeriodicResult<R>,
        setup: &'a PeriodicSetup,
    ) -> Result<Self> {
        if !state.converged {
            return Err(invalid(
                "the crystal's self-consistent field did not converge: its Bloch states would \
                 belong to an unconverged Hamiltonian",
            ));
        }
        let lattice = setup.lattice;
        let grid = sampling::lattice(&crystal.grid);
        if (lattice - grid).norm() > 1e-8 * lattice.norm() {
            return Err(invalid(
                "the setup lattice and the crystal grid describe different cells",
            ));
        }
        let reciprocal = 2.
            * PI
            * lattice
                .try_inverse()
                .ok_or_else(|| invalid("singular crystal lattice"))?
                .transpose();
        let augmentation = Augmentation::from_setup(setup, crystal)?;
        Ok(Self {
            crystal,
            state,
            setup,
            lattice,
            reciprocal,
            augmentation,
        })
    }

    /// Spin channels: two for a collinear spin-polarized crystal, one otherwise (a spinor
    /// crystal's frames carry both components).
    // The spin channels are the crystal's `spins`; no field of this name is meant.
    #[allow(clippy::misnamed_getters)]
    pub fn channels(&self) -> usize {
        self.crystal.spins
    }

    /// Electrons one band of a channel holds: 2 unpolarized, 1 per spin channel or spinor.
    pub fn degeneracy(&self) -> f64 {
        self.crystal.degeneracy()
    }

    /// `G_j` (1/Bohr).
    pub fn reciprocal_vector(&self, j: usize) -> [f64; 3] {
        self.reciprocal.column(j).into()
    }

    /// The PAW one-center geometry of the overlaps.
    pub fn augmentation(&self) -> &Augmentation<'a, R> {
        &self.augmentation
    }

    /// The frames of every point of `mesh`, per channel, for the bands `bands[channel]` (an empty
    /// list makes no frames for that channel). Each frame is handed to `inspect(channel, frame)`
    /// as it is made, so a check can refuse a point before the whole mesh is built.
    pub fn frames(
        &self,
        mesh: &MeshIndex,
        bands: &[Vec<usize>],
        mut inspect: impl FnMut(usize, &Frame<R>) -> Result<()>,
    ) -> Result<Vec<Vec<Frame<R>>>> {
        let mut out: Vec<Vec<Frame<R>>> = (0..self.channels()).map(|_| vec![]).collect();
        self.visit(mesh, bands, |s, frame| {
            inspect(s, &frame)?;
            out[s].push(frame);
            Ok(())
        })?;
        Ok(out)
    }

    /// [`Self::frames`] without keeping them: each frame is handed to `visit(channel, frame)` in
    /// mesh order (point, then channel) and dropped after it, so a mesh-wide sum holds one chunk
    /// of points at a time whatever the mesh size.
    pub fn visit(
        &self,
        mesh: &MeshIndex,
        bands: &[Vec<usize>],
        mut visit: impl FnMut(usize, Frame<R>) -> Result<()>,
    ) -> Result<()> {
        self.visit_points(mesh, bands, |s, frame, _| visit(s, frame))
    }

    /// Like [`Self::visit`], also passing the [`super::KPoint`] at each mesh point.
    pub fn visit_points(
        &self,
        mesh: &MeshIndex,
        bands: &[Vec<usize>],
        visit: impl FnMut(usize, Frame<R>, &super::KPoint<R>) -> Result<()>,
    ) -> Result<()> {
        self.visit_at(mesh.points(), |i| mesh.point(i), bands, Reuse::No, visit)
    }

    /// [`Self::visit`] at the listed fractional `points` instead of a whole mesh: the zone of a
    /// sum that stands for the rest of the mesh by symmetry ([`super::optics::zone`]).
    pub fn visit_listed(
        &self,
        points: &[[f64; 3]],
        bands: &[Vec<usize>],
        mut visit: impl FnMut(usize, Frame<R>) -> Result<()>,
    ) -> Result<()> {
        self.visit_at(
            points.len(),
            |i| points[i],
            bands,
            Reuse::No,
            |s, frame, _| visit(s, frame),
        )
    }

    /// [`Self::visit_listed`] that keeps the matrices of the chunks `kept` admits, for
    /// [`Self::visit_listed_kept`] over the same `points`. The frames are the same, whatever is
    /// kept.
    pub fn visit_listed_keeping(
        &self,
        points: &[[f64; 3]],
        bands: &[Vec<usize>],
        kept: &mut Kept<R>,
        mut visit: impl FnMut(usize, Frame<R>) -> Result<()>,
    ) -> Result<()> {
        self.visit_at(
            points.len(),
            |i| points[i],
            bands,
            Reuse::Keep(kept),
            |s, frame, _| visit(s, frame),
        )
    }

    /// [`Self::visit_listed`] that reads the matrices of the chunks `kept` holds from a pass of
    /// [`Self::visit_listed_keeping`] over the same `points` (each is dropped when its chunk has
    /// been visited) and forms the others: the frames are the bits of [`Self::visit_listed`]'s,
    /// whatever `kept` holds.
    pub fn visit_listed_kept(
        &self,
        points: &[[f64; 3]],
        bands: &[Vec<usize>],
        kept: &mut Kept<R>,
        mut visit: impl FnMut(usize, Frame<R>) -> Result<()>,
    ) -> Result<()> {
        self.visit_at(
            points.len(),
            |i| points[i],
            bands,
            Reuse::Read(kept),
            |s, frame, _| visit(s, frame),
        )
    }

    /// [`Self::visit_listed`] for a caller that has already formed the matrices of the listed
    /// `points` as one call of the setup, `formed` (the crystal of a propagation, built on the
    /// points it visits): the frames are the bits of [`Self::visit_listed`]'s, and nothing is
    /// formed twice. A point's matrices depend on the number of points of the call that formed
    /// it (the setup cuts its sphere sums by it), so `formed` is read only when `visit_listed`
    /// itself would form the list in one call, at exactly these points; otherwise the points are
    /// formed as before.
    pub fn visit_listed_formed(
        &self,
        points: &[[f64; 3]],
        formed: &[super::KPoint<R>],
        bands: &[Vec<usize>],
        mut visit: impl FnMut(usize, Frame<R>) -> Result<()>,
    ) -> Result<()> {
        let one_call = self.chunk_of(points.len())? >= points.len();
        let same = formed.len() == points.len()
            && formed
                .iter()
                .zip(points)
                .all(|(point, fractional)| point.fractional == *fractional);
        if !(one_call && same) {
            return self.visit_listed(points, bands, visit);
        }
        if bands.len() != self.channels() {
            return Err(invalid("a k mesh needs a band list for every spin channel"));
        }
        self.crystal.context.run(|| {
            for point in formed {
                for (s, selection) in bands.iter().enumerate() {
                    if selection.is_empty() {
                        continue;
                    }
                    visit(
                        s,
                        Frame::from_point(self.crystal, self.state, point, s, selection)?,
                    )?;
                }
            }
            Ok(())
        })
    }

    /// The points one call of the setup takes at once in a pass over `count` points: a function
    /// of the problem, not of the memory ([`Self::visit_at`]).
    fn chunk_of(&self, count: usize) -> Result<usize> {
        let per_point = self.point_bytes()?;
        Ok((crate::BLOCK_BYTES / per_point.max(1)).clamp(1, count.max(1)))
    }

    /// What one point of a pass holds: its AO samples and its matrices.
    fn point_bytes(&self) -> Result<usize> {
        let c = self.crystal;
        product(&[c.m, c.grid.index.points(), 16])?
            .checked_add(product(&[c.m, c.m + c.p, 16, 4])?)
            .ok_or(Error::Overflow)
    }

    /// The one loop of [`Self::visit_points`] and [`Self::visit_listed`]: `count` points, point
    /// `i` at the fractional wave vector `at(i)`.
    fn visit_at(
        &self,
        count: usize,
        at: impl Fn(usize) -> [f64; 3],
        bands: &[Vec<usize>],
        mut reuse: Reuse<'_, R>,
        mut visit: impl FnMut(usize, Frame<R>, &super::KPoint<R>) -> Result<()>,
    ) -> Result<()> {
        if bands.len() != self.channels() {
            return Err(invalid("a k mesh needs a band list for every spin channel"));
        }
        let ctx = &self.crystal.context;
        // The states come from the setup in chunks of points: one call per point repeats the
        // setup's per-call work (the sphere tables, the projector sums) for every point, and the
        // whole mesh at once can exceed the budget. A chunk takes [`crate::BLOCK_BYTES`] (each point
        // holds the AO samples and its matrices). The size is a function of the problem: the
        // number of points a call takes at once sizes the setup's sphere chunks
        // (`setup::spheres::chunk_size`), so it sets where the sums of each point are cut. A
        // budget that cannot hold a chunk raises `Budget` and never takes a smaller one.
        let c = self.crystal;
        let per_point = self.point_bytes()?;
        let chunk = self.chunk_of(count)?;
        // The matrices of a point the pass may keep: the overlap, the fixed and Löwdin matrices
        // and the projections, and the spin-orbit block of a spinor crystal.
        let matrices = product(&[c.m, 3 * c.m + c.p + if c.spinor { 4 * c.m } else { 0 }, 16])?;
        ctx.run(|| {
            for first in (0..count).step_by(chunk) {
                let last = (first + chunk).min(count);
                let fractional: Vec<[f64; 3]> = (first..last).map(&at).collect();
                let served = match &mut reuse {
                    Reuse::Read(kept) => kept.take(&fractional),
                    _ => None,
                };
                let (points, hold) = match served {
                    Some(chunk) => (chunk.points, Some(chunk.hold)),
                    None => {
                        // Reserved before the points are formed; refused, the chunk is formed
                        // and dropped, and a pass that wants it again forms it again.
                        let hold = match &mut reuse {
                            Reuse::Keep(kept) => {
                                kept.admit(ctx, fractional.len(), per_point, matrices)?
                            }
                            _ => None,
                        };
                        let weights = vec![1. / fractional.len() as f64; fractional.len()];
                        let points = self
                            .setup
                            .matrices_at(ctx, &fractional, &weights)?
                            .into_iter()
                            .map(|point| point.in_scalar::<R>())
                            .collect::<Vec<_>>();
                        if points.len() != fractional.len() {
                            return Err(invalid(
                                "the setup made the wrong number of mesh k-points",
                            ));
                        }
                        (points, hold)
                    }
                };
                let mut each = |point: &super::KPoint<R>| -> Result<()> {
                    for (s, selection) in bands.iter().enumerate() {
                        if selection.is_empty() {
                            continue;
                        }
                        visit(
                            s,
                            Frame::from_point(self.crystal, self.state, point, s, selection)?,
                            point,
                        )?;
                    }
                    Ok(())
                };
                match (&mut reuse, hold) {
                    (Reuse::Keep(kept), Some(hold)) => {
                        for point in &points {
                            each(point)?;
                        }
                        let bytes = product(&[fractional.len(), per_point])?;
                        kept.push(KeptChunk {
                            fractional,
                            points,
                            hold,
                            bytes,
                        });
                    }
                    // Each point is dropped once it has been visited, as before the store.
                    _ => {
                        for point in points {
                            each(&point)?;
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// The overlap `M_mn = <psi_m(left)| e^{-ib.r} |psi_n(right)>` with the true displacement `b`
    /// (1/Bohr), smooth part and exact one-center part ([`sampling::link`]).
    pub fn overlap(
        &self,
        left: &Frame<R>,
        right: &Frame<R>,
        b: [f64; 3],
    ) -> Result<DMatrix<Complex<R>>> {
        sampling::link(self.crystal, left, right, b, &self.augmentation)
    }
}

/// The band group `bands` (ascending indices into the frame's levels) of `channel` is separated
/// from every band outside it by more than [`SEPARATION`] at this frame's k-point. `context`
/// names the consumer in the error.
pub fn check_isolated<R: PeriodicReal>(
    frame: &Frame<R>,
    channel: usize,
    bands: &[usize],
    context: &str,
) -> Result<()> {
    let levels = frame.levels.as_slice();
    let inside = |b: usize| bands.contains(&b);
    for &band in bands {
        if band >= levels.len() {
            return Err(invalid("a band index is beyond the levels of its k-point"));
        }
        for neighbor in [band.checked_sub(1), Some(band + 1)].into_iter().flatten() {
            if neighbor < levels.len()
                && !inside(neighbor)
                && (levels[band] - levels[neighbor]).mag() <= separation::<R>()
            {
                return Err(Error::Invalid(format!(
                    "band {band} of channel {channel} touches band {neighbor} at k = {:?}: the \
                     group is not isolated, {context}",
                    frame.fractional
                )));
            }
        }
    }
    Ok(())
}

/// Whether a crystal of this precision is read in float32 (its states are narrowed once to `f32`
/// for the Bloch-state quantities), else in float64.
pub fn reads_in_float32(crystal: &Crystal) -> bool {
    crystal.precision == mandacaru_math::storage::Precision::Float32
}

/// Runs `$body` with `$sampler` the [`Sampler`] of the crystal in the scalar of its precision: a
/// float32 crystal and its result are narrowed once (exactly: they hold float32 values) and read
/// in float32, any other in float64. `$body` is compiled for both scalars, so it names no
/// precision; it may use `?` (the macro is used inside a function returning
/// `mandacaru_math::Result`).
#[macro_export]
macro_rules! with_sampler {
    ($crystal:expr, $state:expr, $setup:expr, |$sampler:ident| $body:expr) => {{
        let (crystal, state, setup) = ($crystal, $state, $setup);
        if $crate::bloch_mesh::reads_in_float32(crystal) {
            let narrow = crystal.converted::<f32>()?;
            let narrow_state = state.converted::<f32>(&crystal.context)?;
            let $sampler = $crate::bloch_mesh::Sampler::new(&narrow, &narrow_state, setup)?;
            $body
        } else {
            let $sampler = $crate::bloch_mesh::Sampler::new(crystal, state, setup)?;
            $body
        }
    }};
}
