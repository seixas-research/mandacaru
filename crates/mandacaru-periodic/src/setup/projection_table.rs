//! The image-resolved projections of the Bloch sums on a projector list: everything the crystal
//! force and the crystal stress read of `C_k = <chi_k | p>` and of its derivatives, for EVERY
//! k-point, from one set of quadrature sweeps.
//!
//! A projection of a Bloch sum unfolds to a sum over the lattice images `T` of the function,
//!
//! ```text
//! C_{mu p}(k) = sum_T e^{-i k.T} B_{mu T p},    B_{mu T p} = sum_x w_x conj(phi_mu(x - c_mu - T)) p_p(x)
//! ```
//!
//! and the blocks `B` (and the same blocks with the Cartesian derivative `d_a phi` in place of `phi`)
//! do not depend on `k`: the k-point only enters through the phase of the image. The table holds the
//! blocks of the value and of the three derivatives, once, and forms from them
//!
//! * `C_k` ([`ProjectionTable::value`]),
//! * the row-center derivative `G_a(k) = -sum_T e^{-ik.T} B^a_T` ([`ProjectionTable::gradient`]),
//! * the strain derivative with the spheres rigid about their atoms
//!   ([`ProjectionTable::strain`]). A function evaluated at `x_p = R_A + s_p` moves, under
//!   `x -> (1 + eps) x` of the cell, by `d chi_mu(x_p)/d eps_ab = sum_T e^{ik.T} (d_a phi)(y) (y_b - s_b)`
//!   with `y - s = -Delta`, `Delta = c_mu + T - R_A`, a constant of the image: the nine tangents
//!   of every k-point are the three derivative blocks weighted by `-Delta_b`, so no strain sweep of
//!   the sphere is made at all.
//!
//! The quadrature work therefore does not grow with the number of k-points, and a force and a
//! stress that share the table share it entirely.
use super::{
    basis_gradient::ShortRange,
    images::{Images, Region},
    shells::Shells,
    sphere_table::{SphereCache, SphereTable},
    spheres::{evaluate, Projector, Sphere, CHUNK_POINTS},
};
use crate::invalid;
use crate::real::PeriodicReal;
use mandacaru_communications::Ranks;
use mandacaru_math::{kernels, kernels::ShellImages, product, Buffer, Context, Error, Result};
use nalgebra::Matrix3;
use num_complex::Complex;
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex, OnceLock,
    },
};

/// The most chunks of a sphere's rule a rank forms in one window of a group's formation.
const WINDOW_CHUNKS: usize = 8;

/// A strain direction: `E_ab` multiplies `d / d eps_ab`.
pub type Direction = [[f64; 3]; 3];

/// The blocks of one shell of functions that reaches a sphere: `blocks[d]` is
/// `(image, component, member)` row-major for `d = 0` (the value) and `d = 1, 2, 3` (the
/// derivative along `x`, `y`, `z`).
struct ShellBlocks<R> {
    center: [f64; 3],
    /// The position of each component among the functions that reach the sphere.
    local_rows: Vec<usize>,
    images: Vec<[f64; 3]>,
    components: usize,
    blocks: [Option<Buffer<Complex<R>>>; 4],
}

struct Group<R> {
    center: [f64; 3],
    /// Global function index of each reached row, global projector index of each member.
    rows: Vec<usize>,
    members: Vec<usize>,
    shells: Vec<ShellBlocks<R>>,
}

/// The image-resolved projection blocks of a projector list, for every k-point, in the scalar
/// `R` of the kernels that formed them (float64 unless said otherwise).
pub struct ProjectionTable<R = f64> {
    functions: usize,
    count: usize,
    groups: Vec<Group<R>>,
}

impl<R: PeriodicReal> ProjectionTable<R> {
    /// Marks every block as kept only for reuse (`on`) or in use again; the bytes whose mark
    /// changed ([`Buffer::set_reclaimable`]).
    fn set_reclaimable(&mut self, on: bool) -> usize {
        self.groups
            .iter_mut()
            .flat_map(|group| group.shells.iter_mut())
            .flat_map(|shell| shell.blocks.iter_mut().flatten())
            .map(|block| block.set_reclaimable(on))
            .sum()
    }

    /// Forms the blocks of the value (`derivatives` contains `None`) and of the derivative along
    /// each listed axis. Projectors of one atom with the same cutoff share one sphere.
    pub fn new(
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        projectors: &[Projector],
        derivatives: &[Option<usize>],
    ) -> Result<Self> {
        Self::new_on(
            Ranks::whole(),
            ctx,
            shells,
            lattice,
            projectors,
            derivatives,
        )
    }

    /// The table, formed by the ranks of a group together: the chunks of each sphere's rule are
    /// the units, a rank forms a contiguous block of every window of them and receives the
    /// others' blocks, and every rank adds all of them in chunk order, as one process does, so
    /// the table is the one-process table by bits. Every rank holds it whole (every k-point reads
    /// all of it). Collective on a group.
    pub(crate) fn new_on(
        ranks: Ranks<'_>,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        projectors: &[Projector],
        derivatives: &[Option<usize>],
    ) -> Result<Self> {
        let (functions, count) = (shells.functions(), projectors.len());
        let mut spheres: BTreeMap<(usize, i64), Vec<usize>> = BTreeMap::new();
        for (p, projector) in projectors.iter().enumerate() {
            if !(projector.r_cut.is_finite() && projector.r_cut > 0.) {
                return Err(Error::Invalid(
                    "a projector needs a positive cutoff radius".into(),
                ));
            }
            spheres
                .entry((projector.atom, (projector.r_cut * 1e12).round() as i64))
                .or_default()
                .push(p);
        }
        let mut groups = Vec::new();
        for members in spheres.values() {
            let first = &projectors[members[0]];
            let region = Region {
                center: first.center,
                radius: first.r_cut,
            };
            let reached = shells.reaching(ctx, lattice, &region)?;
            if reached.rows.is_empty() {
                continue;
            }
            let sphere = Sphere::projector(ctx, lattice, first.center, first.r_cut)?;
            let mut group = Group {
                center: first.center,
                rows: reached.rows.clone(),
                members: members.clone(),
                shells: Vec::new(),
            };
            let mut near_shells = Vec::new();
            for shell in reached.shells.shells() {
                let images =
                    Images::around(ctx, lattice, &region, shell.center, shell.radial.support())?;
                if images.is_empty() {
                    continue;
                }
                let size = product(&[images.len(), shell.ms.len(), members.len()])?;
                let mut blocks: [Option<Buffer<Complex<R>>>; 4] = [None, None, None, None];
                for derivative in derivatives {
                    let slot = derivative.map_or(0, |a| a + 1);
                    if slot > 3 {
                        return Err(invalid("a projection derivative axis is 0, 1 or 2"));
                    }
                    blocks[slot] = Some(ctx.allocate::<Complex<R>>(size)?);
                }
                group.shells.push(ShellBlocks {
                    center: shell.center,
                    local_rows: shell.rows.clone(),
                    images: images.vectors().to_vec(),
                    components: shell.ms.len(),
                    blocks,
                });
                near_shells.push(shell);
            }
            let mut columns =
                ctx.allocate::<Complex<R>>(product(&[members.len(), CHUNK_POINTS])?)?;
            // The images as the kernel reads them, in `R`.
            let images: Vec<Vec<[R; 3]>> = group
                .shells
                .iter()
                .map(|t| t.images.iter().map(|v| v.map(R::constant)).collect())
                .collect();
            // One chunk of the rule: its projector columns, then the block of every
            // `(shell, derivative)` in that order, each handed to `sink` with the shell's position
            // and the slot of the derivative. A chunk's blocks are the sum over its points alone.
            let sweep = |range: Range<usize>,
                         columns: &mut Buffer<Complex<R>>,
                         sink: &mut dyn FnMut(usize, usize, &[Complex<R>]) -> Result<()>|
             -> Result<()> {
                // The rule's points and weights are rounded once into `R` (at float64 they are
                // the rule's own tables).
                let rule_points = sphere.points(range.clone()).map(kernels::rounded::<R>);
                let points = [&*rule_points[0], &*rule_points[1], &*rule_points[2]];
                let weights = kernels::rounded::<R>(sphere.weights(range.clone()));
                let n = weights.len();
                let slice = &mut columns.as_mut_slice()[..members.len() * n];
                for (row, &p) in slice.chunks_mut(n).zip(members) {
                    evaluate(ctx, &projectors[p], points, row)?;
                    for (value, w) in row.iter_mut().zip(weights.iter()) {
                        *value = value.scale(*w);
                    }
                }
                for (s, (shell, images)) in near_shells.iter().zip(&images).enumerate() {
                    let tables = shell.radial.tables::<R>();
                    let spline = tables.spline(shell.l)?;
                    let unit = vec![Complex::new(R::ONE, R::ZERO); images.len()];
                    for derivative in derivatives {
                        let slot = derivative.map_or(0, |a| a + 1);
                        let block = kernels::bloch_project(
                            ctx,
                            &ShellImages {
                                xyz: points,
                                center: shell.center.map(R::constant),
                                images,
                                phases: &unit,
                                support: tables.support(),
                                spline: &spline,
                                ms: &shell.ms,
                                derivative: derivative.map_or(-1, |a| a as i32),
                            },
                            slice,
                        )?;
                        sink(s, slot, block.as_slice())?;
                    }
                }
                Ok(())
            };
            let ranges: Vec<Range<usize>> = sphere.chunks(CHUNK_POINTS).collect();
            if ranks.is_whole() {
                for range in ranges {
                    sweep(range, &mut columns, &mut |s, slot, block| {
                        let to = group.shells[s].blocks[slot]
                            .as_mut()
                            .ok_or_else(|| invalid("a projection block was not allocated"))?;
                        for (x, y) in to.as_mut_slice().iter_mut().zip(block) {
                            *x += y;
                        }
                        Ok(())
                    })?;
                }
            } else {
                // The numbers of one chunk's blocks, in the order `sweep` hands them out.
                let mut per_chunk = 0usize;
                for table in &group.shells {
                    for derivative in derivatives {
                        let slot = derivative.map_or(0, |a| a + 1);
                        let size = table.blocks[slot]
                            .as_ref()
                            .map_or(0, |b| b.as_slice().len());
                        per_chunk = size
                            .checked_mul(2)
                            .and_then(|n| n.checked_add(per_chunk))
                            .ok_or(Error::Overflow)?;
                    }
                }
                if per_chunk > 0 {
                    // The chunks of a window are formed by the ranks together, a contiguous block
                    // each, and every rank receives all of their blocks: a rank's window is cut to
                    // what the gathered blocks of the group may take of the free memory, and the
                    // ranks agree on it.
                    let free = ctx.free_budget_bytes() / 4;
                    let gathered = product(&[ranks.size(), 8, per_chunk])?;
                    let window =
                        ranks.smallest((free / gathered.max(1)).clamp(1, WINDOW_CHUNKS))?;
                    // The packed blocks of a window, held once for the largest window (the
                    // first), and the headroom for the blocks of every rank that the exchange
                    // reserves inside: the ranks agree on both before the first exchange, so one
                    // that cannot take them refuses on every rank with the same error instead of
                    // leaving the others waiting at the exchange.
                    let first = ranges
                        .chunks(window * ranks.size())
                        .next()
                        .map_or(0, <[_]>::len);
                    let own_most = ranks.block(0..first).len();
                    let word = std::mem::size_of::<R>();
                    let staged = ranks
                        .hold(product(&[own_most + first, per_chunk])?)
                        .and_then(|held| match held {
                            Some(mut held) => {
                                held.shrink_to(product(&[own_most, per_chunk, word])?)?;
                                Ok(Some(held))
                            }
                            None => Ok(None),
                        });
                    let _held = ranks.together(staged)?;
                    for tasks in ranges.chunks(window * ranks.size()) {
                        let own = ranks.block(0..tasks.len());
                        let mut packed = Vec::with_capacity(own.len() * per_chunk);
                        for range in &tasks[own] {
                            sweep(range.clone(), &mut columns, &mut |_, _, block| {
                                packed.extend(block.iter().flat_map(|z| [z.re, z.im]));
                                Ok(())
                            })?;
                        }
                        let window_blocks = ranks.exchange(&packed)?;
                        drop(packed);
                        for part in window_blocks.parts() {
                            if part.len() % per_chunk != 0 {
                                return Err(invalid(
                                    "a rank's projection blocks ended inside a chunk",
                                ));
                            }
                            for chunk in part.chunks(per_chunk) {
                                let mut at = 0;
                                for table in &mut group.shells {
                                    for derivative in derivatives {
                                        let slot = derivative.map_or(0, |a| a + 1);
                                        let to = table.blocks[slot].as_mut().ok_or_else(|| {
                                            invalid("a projection block was not allocated")
                                        })?;
                                        for (x, y) in
                                            to.as_mut_slice().iter_mut().zip(chunk[at..].chunks(2))
                                        {
                                            *x += Complex::new(y[0], y[1]);
                                        }
                                        at += 2 * to.as_slice().len();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            groups.push(group);
        }
        Ok(Self {
            functions,
            count,
            groups,
        })
    }

    pub fn functions(&self) -> usize {
        self.functions
    }

    pub fn projectors(&self) -> usize {
        self.count
    }

    /// `sum_T e^{-ik.T} weight(T) B^slot_T`, `m x p`.
    fn sum(
        &self,
        k: [f64; 3],
        slot: usize,
        weight: &dyn Fn(&Group<R>, &ShellBlocks<R>, [f64; 3]) -> f64,
    ) -> Result<crate::gradient::Matrix<R>> {
        let mut out = crate::gradient::Matrix::<R>::zeros(self.functions, self.count);
        for group in &self.groups {
            for shell in &group.shells {
                let blocks = shell.blocks[slot]
                    .as_ref()
                    .ok_or_else(|| {
                        invalid("this projection table was not formed with that derivative")
                    })?
                    .as_slice();
                let members = group.members.len();
                for (r, image) in shell.images.iter().enumerate() {
                    let w = weight(group, shell, *image);
                    if w == 0. {
                        continue;
                    }
                    // The wave vector and the image are rounded once; the angle, its cosine and
                    // sine and the weighting are formed in `R`.
                    let (kr, ir) = (k.map(R::constant), image.map(R::constant));
                    let angle = -(kr[0] * ir[0] + kr[1] * ir[1] + kr[2] * ir[2]);
                    let phase = Complex::new(angle.cos(), angle.sin()).scale(R::constant(w));
                    for (i, &local) in shell.local_rows.iter().enumerate() {
                        let mu = group.rows[local];
                        let block = &blocks[(r * shell.components + i) * members..][..members];
                        for (value, &p) in block.iter().zip(&group.members) {
                            out[(mu, p)] += phase * value;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// `C_k` (`m x p`).
    pub fn value(&self, k: [f64; 3]) -> Result<crate::gradient::Matrix<R>> {
        self.sum(k, 0, &|_, _, _| 1.)
    }

    /// `G_a(k) = dC/dc_mu`, the derivative with respect to the center of the ROW function (the
    /// projector and its sphere fixed): minus the derivative blocks.
    pub fn gradient(&self, k: [f64; 3]) -> Result<[crate::gradient::Matrix<R>; 3]> {
        let mut out = [
            crate::gradient::Matrix::<R>::zeros(0, 0),
            crate::gradient::Matrix::<R>::zeros(0, 0),
            crate::gradient::Matrix::<R>::zeros(0, 0),
        ];
        for (axis, to) in out.iter_mut().enumerate() {
            *to = -self.sum(k, axis + 1, &|_, _, _| 1.)?;
        }
        Ok(out)
    }

    /// `sum_ab E_ab dC_ab` for each direction: the spheres rigid about their atoms, so that
    /// `d chi_mu(x_p) / d eps_ab = -Delta_b sum_T e^{ik.T} (d_a phi)(x_p - c_mu - T)` with
    /// `Delta = c_mu + T - R_A`.
    pub fn strain(
        &self,
        k: [f64; 3],
        directions: &[Direction],
    ) -> Result<Vec<crate::gradient::Matrix<R>>> {
        directions
            .iter()
            .map(|e| {
                let mut total = crate::gradient::Matrix::<R>::zeros(self.functions, self.count);
                for a in 0..3 {
                    if e[a].iter().all(|x| *x == 0.) {
                        continue;
                    }
                    total += self.sum(k, a + 1, &|group, shell, t| {
                        -(0..3)
                            .map(|b| e[a][b] * (shell.center[b] + t[b] - group.center[b]))
                            .sum::<f64>()
                    })?;
                }
                Ok(total)
            })
            .collect()
    }
}

/// The k-independent tables of a setup (the projections and the short-range spheres, image
/// resolved), formed on first use and shared by every provider that holds them: a force and a
/// stress of one converged crystal read the same quadrature.
pub struct SetupTables {
    scalar: OnceLock<ProjectionTable>,
    spin_orbit: OnceLock<ProjectionTable>,
    forming: Mutex<()>,
    spheres: SphereCache,
    /// The ranks the tables serve: one process unless declared ([`SetupTables::serve`]).
    served: AtomicUsize,
}

impl Default for SetupTables {
    fn default() -> Self {
        Self::new()
    }
}

impl SetupTables {
    /// Marks the memory of every table formed as kept only for reuse (`on`, see
    /// [`mandacaru_math::Reclaim`]) or as in use again, and returns the bytes whose mark
    /// changed. Needs the only handle on the tables: a table another holder reads is not this
    /// one's to give back.
    pub(crate) fn set_reclaimable(&mut self, on: bool) -> usize {
        let scalar = self.scalar.get_mut().map_or(0, |t| t.set_reclaimable(on));
        let spin_orbit = self
            .spin_orbit
            .get_mut()
            .map_or(0, |t| t.set_reclaimable(on));
        scalar + spin_orbit + self.spheres.set_reclaimable(on)
    }

    pub fn new() -> Self {
        Self {
            scalar: OnceLock::new(),
            spin_orbit: OnceLock::new(),
            forming: Mutex::new(()),
            spheres: SphereCache::new(),
            served: AtomicUsize::new(1),
        }
    }

    /// One short-range table per sphere of `spheres`.
    pub fn short_range(
        &self,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        spheres: &[ShortRange<'_>],
    ) -> Result<&[SphereTable]> {
        self.short_range_as(Formation::Lazy, ctx, shells, lattice, spheres)
    }

    /// [`SetupTables::short_range`], formed as `formation` says.
    pub(crate) fn short_range_as(
        &self,
        formation: Formation<'_>,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        spheres: &[ShortRange<'_>],
    ) -> Result<&[SphereTable]> {
        let served = self.served.load(Ordering::Acquire);
        self.spheres
            .tables(served, formation, ctx, shells, lattice, spheres)
    }

    /// Declares that these tables serve a group of `ranks`: a table not formed yet is formed only
    /// together ([`Formation::Together`]), a lazy request raises.
    pub(crate) fn serve(&self, ranks: Ranks<'_>) {
        self.served.store(ranks.size(), Ordering::Release);
    }

    /// The table of the scalar projectors, with the value and the three derivatives.
    pub fn scalar(
        &self,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        projectors: &[Projector],
    ) -> Result<&ProjectionTable> {
        self.scalar_as(Formation::Lazy, ctx, shells, lattice, projectors)
    }

    /// [`SetupTables::scalar`], formed as `formation` says.
    pub(crate) fn scalar_as(
        &self,
        formation: Formation<'_>,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        projectors: &[Projector],
    ) -> Result<&ProjectionTable> {
        Self::table(
            &self.scalar,
            (&self.forming, self.served.load(Ordering::Acquire)),
            formation,
            ctx,
            shells,
            lattice,
            projectors,
        )
    }

    /// The table of the spin-orbit union projectors of a spinor crystal.
    pub fn spin_orbit(
        &self,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        projectors: &[Projector],
    ) -> Result<&ProjectionTable> {
        Self::table(
            &self.spin_orbit,
            (&self.forming, self.served.load(Ordering::Acquire)),
            Formation::Lazy,
            ctx,
            shells,
            lattice,
            projectors,
        )
    }

    /// Formed under the lock, so that k-point lanes asking at once form it once. `served` is
    /// the number of ranks the cache serves ([`SetupTables::serve`]).
    fn table<'a>(
        slot: &'a OnceLock<ProjectionTable>,
        (forming, served): (&Mutex<()>, usize),
        formation: Formation<'_>,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        projectors: &[Projector],
    ) -> Result<&'a ProjectionTable> {
        if let Some(table) = slot.get() {
            return Ok(table);
        }
        let _forming = forming.lock().unwrap_or_else(|e| e.into_inner());
        if slot.get().is_none() {
            formation.permits(served, "the projection table")?;
            let _stage = ctx.stage("projection tables");
            let table = ProjectionTable::new_on(
                formation.ranks(),
                ctx,
                shells,
                lattice,
                projectors,
                &[None, Some(0), Some(1), Some(2)],
            )?;
            let _ = slot.set(table);
        }
        slot.get()
            .ok_or_else(|| invalid("the projection table was not formed"))
    }
}

/// How a table of [`SetupTables`] may be formed when it is asked for and does not exist yet. One
/// process forms it on the spot ([`Formation::Lazy`]). The ranks of a group form it together,
/// every rank forming a block of its chunks and receiving the others', so a group forms it only
/// where every rank asks in the same order ([`Formation::Together`], the providers' `prepare`,
/// with the group); a lazy request on a group (a cache [served](SetupTables::serve) to more than
/// one rank) raises, by name, instead of making every rank form the whole table alone (the
/// replication this split removes) or waiting for peers that never ask.
#[derive(Clone, Copy)]
pub(crate) enum Formation<'r> {
    Lazy,
    Together(Ranks<'r>),
}

impl<'r> Formation<'r> {
    /// The ranks the table is formed on.
    pub(crate) fn ranks(self) -> Ranks<'r> {
        match self {
            Formation::Lazy => Ranks::whole(),
            Formation::Together(ranks) => ranks,
        }
    }

    /// Raises when the cache serves a group of `served` ranks and the table may not be formed
    /// together here.
    pub(crate) fn permits(self, served: usize, table: &str) -> Result<()> {
        if matches!(self, Formation::Lazy) && served > 1 {
            return Err(invalid(format!(
                "{table} of a group of {served} ranks is formed by all the ranks together, \
                 before the first k-point reads it; a rank asked for it alone"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::setup::shells::{Radial, Shell};
    use mandacaru_communications::{
        Channel, Dtype, InProcess, InProcessRank, Payload, Traffic, Transport, WireMut, WireRef,
    };
    use mandacaru_math::Reservation;
    use std::cell::RefCell;
    use std::sync::Arc;

    /// A rank that takes all but `leave` bytes of its free memory the first time it talks to its
    /// peers, which is after the table has reserved its blocks and before it reserves the packed
    /// blocks of its first window.
    struct Squeezed<'a> {
        inner: &'a InProcessRank,
        leave: Option<usize>,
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
        fn broadcast_wire(&self, root: usize, data: WireMut<'_>) -> Result<()> {
            self.squeeze()?;
            self.inner.broadcast_wire(root, data)
        }
        fn all_gather_wire(&self, local: WireRef<'_>) -> Result<Vec<Payload>> {
            self.squeeze()?;
            self.inner.all_gather_wire(local)
        }
        fn send_on(&self, to: usize, channel: Channel, data: WireRef<'_>) -> Result<()> {
            self.inner.send_on(to, channel, data)
        }
        fn receive_on(&self, from: usize, channel: Channel, dtype: Dtype) -> Result<Payload> {
            self.inner.receive_on(from, channel, dtype)
        }
        fn sendrecv_on(
            &self,
            to: usize,
            from: usize,
            channel: Channel,
            data: WireRef<'_>,
        ) -> Result<Payload> {
            self.inner.sendrecv_on(to, from, channel, data)
        }
    }

    /// An atom in the middle of a cubic cell with an `s` and a `p` function and four projectors.
    fn atom(ctx: &Context) -> (Shells, Vec<Projector>, Matrix3<f64>) {
        let r: Vec<f64> = (1..=48).map(|i| 0.1 * f64::from(i)).collect();
        let values: Vec<f64> = r.iter().map(|x| x * (-x).exp()).collect();
        let radial = Arc::new(Radial::new(ctx, &r, &values, None).unwrap());
        let center = [4.; 3];
        let shell = |l: usize, ms: Vec<i32>, rows: Vec<usize>| Shell {
            center,
            l,
            ms,
            rows,
            radial: radial.clone(),
        };
        let shells = Shells::new(vec![
            shell(0, vec![0], vec![0]),
            shell(1, vec![-1, 0, 1], vec![1, 2, 3]),
        ])
        .unwrap();
        let projectors = [(0, 0), (1, -1), (1, 0), (1, 1)]
            .map(|(l, m)| Projector {
                atom: 0,
                l,
                m,
                index: 0,
                center,
                r_cut: 3.,
                radial: radial.clone(),
            })
            .to_vec();
        (shells, projectors, Matrix3::identity() * 8.)
    }

    /// The table of that atom formed by two ranks, the second of which keeps `leave` bytes of
    /// its free memory once it starts to talk to the first. Each rank's outcome.
    fn formed_by_two(leave: Option<usize>) -> Vec<Result<usize>> {
        InProcess::new(2, 1 << 30)
            .unwrap()
            .with_ranks_per_node(1)
            .unwrap()
            .run(|rank| {
                let ctx = rank.context();
                let (shells, projectors, lattice) = atom(ctx);
                let squeezed = Squeezed {
                    inner: rank,
                    leave: leave.filter(|_| rank.rank() == 1),
                    held: RefCell::new(None),
                };
                let table = ProjectionTable::<f64>::new_on(
                    Ranks::on(&squeezed),
                    ctx,
                    &shells,
                    &lattice,
                    &projectors,
                    &[None, Some(0), Some(1), Some(2)],
                );
                Ok(table.map(|table| table.groups.len()))
            })
            .unwrap()
    }

    #[test]
    fn a_rank_short_of_memory_for_the_packed_blocks_refuses_on_every_rank_by_name() {
        let roomy = formed_by_two(None);
        assert!(
            roomy.iter().all(|table| matches!(table, Ok(1))),
            "{roomy:?}"
        );
        // Rank 1 is left a few kilobytes (the agreement between the ranks takes a few bytes)
        // where the packed blocks of a window are reserved, far under what they take: it is
        // refused there, before the exchange, and rank 0, which has the room, returns the same
        // refusal by name instead of waiting at the exchange for a rank that has gone.
        let short = formed_by_two(Some(4096));
        let rooms: Vec<(usize, usize)> = short
            .iter()
            .enumerate()
            .map(|(rank, table)| match table {
                Err(Error::Budget {
                    requested,
                    available,
                }) => (*requested, *available),
                other => panic!("rank {rank}: expected a Budget refusal, got {other:?}"),
            })
            .collect();
        assert_eq!(rooms[0], rooms[1], "the ranks were refused different rooms");
        assert!(rooms[1].1 <= 4096 && rooms[1].0 > 4096, "{rooms:?}");
    }
}
