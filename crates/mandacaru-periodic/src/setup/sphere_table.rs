//! The image-resolved short-range sphere of an atom: `V^sr_A = sum_x w v conj(chi_mu(x)) chi_nu(x)`
//! and its center and strain derivatives, for EVERY k-point, from one set of quadrature sweeps.
//!
//! A Bloch sum is `chi_{mu k} = sum_T e^{ik.T} phi_{mu T}` over the lattice images `T` of the
//! function `phi_mu`, so every quantity of the sphere is a sum of pair integrals of the images,
//!
//! ```text
//! P^a[(mu T), (nu T')] = sum_x w_x v_x conj(d_a phi_{mu T}(x)) phi_{nu T'}(x),
//! ```
//!
//! weighted by the phases `conj(e^{ik.T}) e^{ik.T'}`. The pair integrals do not depend on `k`: the
//! table holds the three of them, once, as products of two `N x n` arrays (`N` image functions that
//! reach the sphere, `n` points of a chunk), and a k-point only contracts them with its phases:
//!
//! * the row-center derivative `G^a(k)[mu, nu] = -<d_a chi_mu | V | chi_nu>` ([`SphereTable::gradient`]);
//! * the strain derivative with the sphere rigid about its atom, `d chi_mu(x) / d eps_ab =
//!   -Delta_b sum_T e^{ik.T} (d_a phi_{mu T})(x)` with `Delta = c_mu + T - R_A` constant per image,
//!   contracted with a Hermitian matrix ([`SphereTable::strain`]).
//!
//! The work on the points does not grow with the number of k-points, nor with the number of strain
//! directions.
use super::{
    basis_gradient::ShortRange,
    images::Images,
    projection_table::Formation,
    pulay::Matrix,
    shells::Shells,
    spheres::{Sphere, CHUNK_POINTS},
};
use crate::invalid;
use mandacaru_communications::Ranks;
use mandacaru_math::{
    archive::Archive, gemm::multiply, gemm::MatrixMut, gemm::MatrixRef, gemm::SHARED_MATRIX_UNIT,
    kernels, kernels::ShellPoints, product, Buffer, Context, Error, Level, Real, Result,
};
use mandacaru_paw::local_split::short_range_potential;
use nalgebra::{DMatrix, Matrix3};
use num_complex::{Complex, Complex64};
use std::{
    ops::Range,
    sync::{Mutex, OnceLock},
};

/// Chunks of the rule per lane in one window of the table's formation.
const WINDOW_CHUNKS: usize = 8;

/// What the products of a window may take beyond one chunk per lane: a table of a few hundred
/// image functions forms [`WINDOW_CHUNKS`] chunks per lane at once (their cost differs widely),
/// a larger one, whose chunk products are `16 * axes` bytes per `count^2` entries, forms one per
/// lane.
const WINDOW_BYTES: usize = 256 << 20;

/// The real and imaginary planes of `bra^+ ket` (`active x active`, column-major) for one axis of a
/// chunk. The complex image functions are `f_i = ua_i a_k + ub_i b_k` of the real functions
/// `a_k = Re f_k`, `b_k = Im f_k` of their frame function `k` (the `+m` component of an order, whose
/// `-m` partner is `(-1)^m conj(f_k)`), so `bra^+ ket` is the one real product `bra_r ket_r` of the
/// `columns` real functions, expanded by `conj(u_ip) u_jq` over each function's `terms`
/// (`(column, coefficient)`). `ket` is the weighted values as an `n x columns` plane, `slope` the
/// derivative samples of the frame functions (`(function, point)` rows), read at `picks`
/// (`(frame function, imaginary part)` of each real column) into the real `columns x n` `bra`. The
/// product runs under `unit` when the platform's matrix unit is shared ([`SHARED_MATRIX_UNIT`]), so
/// the lanes of a window take turns at it while the others sample their next chunk.
fn axis_products(
    ctx: &Context,
    unit: &Mutex<()>,
    slope: &[Complex64],
    ket: &Buffer<f64>,
    (picks, terms): (&[(usize, bool)], &[Vec<(usize, Complex64)>]),
    n: usize,
    bra: &mut Buffer<f64>,
) -> Result<[Buffer<f64>; 2]> {
    let columns = picks.len();
    let live = terms.len();
    for (c, &(i, imaginary)) in picks.iter().enumerate() {
        for (x, value) in slope[i * n..(i + 1) * n].iter().enumerate() {
            bra.as_mut_slice()[c + x * columns] = if imaginary { value.im } else { value.re };
        }
    }
    let mut real = ctx.allocate::<f64>(product(&[columns, columns])?)?;
    real.as_mut_slice().fill(0.);
    {
        let _alone = SHARED_MATRIX_UNIT.then(|| unit.lock().unwrap_or_else(|e| e.into_inner()));
        multiply(
            MatrixRef {
                values: bra.as_slice(),
                rows: columns,
                columns: n,
                leading: columns,
            },
            MatrixRef {
                values: ket.as_slice(),
                rows: n,
                columns,
                leading: n,
            },
            MatrixMut {
                values: real.as_mut_slice(),
                rows: columns,
                columns,
                leading: columns,
            },
            1.,
            1.,
        )?;
    }
    let mut planes = [
        ctx.allocate::<f64>(product(&[live, live])?)?,
        ctx.allocate::<f64>(product(&[live, live])?)?,
    ];
    let real = real.as_slice();
    for (cj, bra_terms) in terms.iter().enumerate() {
        for (ci, ket_terms) in terms.iter().enumerate() {
            let mut sum = Complex64::new(0., 0.);
            for &(p, up) in ket_terms {
                for &(q, uq) in bra_terms {
                    sum += up.conj() * uq * real[p + q * columns];
                }
            }
            planes[0].as_mut_slice()[ci + cj * live] = sum.re;
            planes[1].as_mut_slice()[ci + cj * live] = sum.im;
        }
    }
    Ok(planes)
}

/// The real and imaginary planes of `bra^+ ket` of one chunk of the rule for each axis of a group
/// of axes, on the chunk's `active` image functions (`active x active`, column-major).
struct Chunk {
    active: Vec<usize>,
    products: Vec<[Buffer<f64>; 2]>,
}

impl Chunk {
    /// The numbers of [`Chunk::pack`]: the count of active functions, the functions and the two
    /// planes of each axis.
    fn numbers(&self) -> usize {
        let live = self.active.len();
        1 + live + 2 * live * live * self.products.len()
    }

    /// Adds the products of each axis to the rows `rows` of its table.
    fn add_to(&self, tables: &mut [Buffer<Complex64>], count: usize, rows: &Range<usize>) {
        for (table, planes) in tables.iter_mut().zip(&self.products) {
            add_planes(
                table.as_mut_slice(),
                (count, rows),
                &self.active,
                [planes[0].as_slice(), planes[1].as_slice()],
            );
        }
    }

    /// Appends the chunk as numbers: `live`, the active functions, then the real and the
    /// imaginary plane of each axis. The values are copied as they are, so the sum over the
    /// unpacked chunk has the bits of the sum over this one.
    fn pack(&self, out: &mut Vec<f64>) {
        out.push(self.active.len() as f64);
        out.extend(self.active.iter().map(|&i| i as f64));
        for planes in &self.products {
            for plane in planes {
                out.extend_from_slice(plane.as_slice());
            }
        }
    }
}

/// `table += planes` over the active functions: the entry `(i, j)` of the table (`count` columns,
/// row-major, holding the rows `rows` of the complex pair sums of one axis, accumulated in place)
/// takes the entry `(ci, cj)` of the chunk's planes (column-major `live x live`). Every entry takes
/// one addition of each of its real and imaginary parts per chunk, in chunk order, from zero; a
/// row outside `rows` is another tile's.
fn add_planes(
    table: &mut [Complex64],
    (count, rows): (usize, &Range<usize>),
    active: &[usize],
    planes: [&[f64]; 2],
) {
    let live = active.len();
    let [real, imaginary] = planes;
    for (ci, &i) in active.iter().enumerate() {
        if !rows.contains(&i) {
            continue;
        }
        let row = &mut table[(i - rows.start) * count..(i - rows.start + 1) * count];
        for (cj, &j) in active.iter().enumerate() {
            let at = ci + cj * live;
            row[j].re += real[at];
            row[j].im += imaginary[at];
        }
    }
}

/// Adds the chunks [`Chunk::pack`] wrote into `stream`, in the order they were packed, to the
/// tables of the group's axes.
fn add_packed(
    tables: &mut [Buffer<Complex64>],
    (count, rows): (usize, &Range<usize>),
    stream: &[f64],
) -> Result<()> {
    let torn = || invalid("a rank's chunk products ended inside a chunk");
    let mut rest = stream;
    while let Some((&live, tail)) = rest.split_first() {
        let live = live as usize;
        let (active, tail) = tail.split_at_checked(live).ok_or_else(torn)?;
        let active: Vec<usize> = active.iter().map(|&i| i as usize).collect();
        if active.iter().any(|&i| i >= count) {
            return Err(invalid(
                "a rank's chunk products name a function past the table",
            ));
        }
        let square = live * live;
        let (planes, tail) = tail
            .split_at_checked(2 * square * tables.len())
            .ok_or_else(torn)?;
        for (table, planes) in tables.iter_mut().zip(planes.chunks(2 * square)) {
            add_planes(
                table.as_mut_slice(),
                (count, rows),
                &active,
                [&planes[..square], &planes[square..]],
            );
        }
        rest = tail;
    }
    Ok(())
}

/// The pair sums `P^a` of one axis, `count x count` row-major: in memory, or, when the context
/// offloads an array of that size ([`Context::offloads`]), in a scratch file that the contractions
/// read a block of rows at a time. Where they live changes no number: the same entries are read in
/// the same order.
enum Rows {
    Memory(Buffer<Complex64>),
    Disk(Archive<Complex64>),
}

impl Rows {
    /// The table as it is kept: a table the context offloads is written to its scratch folder and
    /// leaves memory.
    fn keep(ctx: &Context, table: Buffer<Complex64>) -> Result<Self> {
        let bytes = std::mem::size_of_val(table.as_slice());
        if !ctx.offloads(bytes) {
            return Ok(Self::Memory(table));
        }
        let archive = Archive::<Complex64>::create_empty(ctx, table.as_slice().len())?;
        archive.write_range(0, table.as_slice())?;
        archive.finish()?;
        Ok(Self::Disk(archive))
    }

    fn set_reclaimable(&mut self, on: bool) -> usize {
        match self {
            Self::Memory(table) => table.set_reclaimable(on),
            Self::Disk(_) => 0,
        }
    }
}

/// The bytes of the rows a contraction reads at a time from a table on disk.
const ROW_BLOCK_BYTES: usize = 32 << 20;

/// The bytes of a table's rows that memory holds while the table is summed, when the three axes
/// are not summed together: a table of more takes one pass over the rule per tile of its rows.
const TILE_BYTES: usize = 512 << 20;

/// One atom's short-range sphere, image resolved.
pub struct SphereTable {
    /// The function `mu` of each image function.
    function: Vec<usize>,
    shift: Vec<[f64; 3]>,
    /// `Delta = c_mu + T - R_A` of each image function.
    lever: Vec<[f64; 3]>,
    /// `P^a`, `N x N` row-major, per axis.
    pairs: [Rows; 3],
    /// The context the table was formed in: the block of rows a contraction reads from disk is
    /// reserved from its budget.
    context: Context,
}

impl SphereTable {
    /// Marks the pair tables as kept only for reuse (`on`) or in use again; the bytes changed.
    fn set_reclaimable(&mut self, on: bool) -> usize {
        self.pairs.iter_mut().map(|p| p.set_reclaimable(on)).sum()
    }

    pub fn new(
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        sphere: &ShortRange<'_>,
    ) -> Result<Self> {
        Self::new_on(Ranks::whole(), ctx, shells, lattice, sphere)
    }

    /// The table, formed by the ranks of a group together: the chunks of the rule are the units,
    /// each rank forms a contiguous block of every window of them and receives the others' raw
    /// products, and every rank adds all of them in chunk order, as one process does. The table is
    /// the one-process table by bits and every rank holds it whole (every k-point contracts all of
    /// it). Collective on a group: every rank calls it for the same sphere in the same order.
    pub(crate) fn new_on(
        ranks: Ranks<'_>,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        sphere: &ShortRange<'_>,
    ) -> Result<Self> {
        let rule =
            Sphere::short_range(ctx, lattice, sphere.center, sphere.potential, sphere.sigma)?;
        let all = 0..rule.len();
        let radii = rule.radii(all.clone());
        let sampled: Vec<f64> = radii.iter().map(|r| sphere.potential.value(*r)).collect();
        let potential =
            short_range_potential(&sampled, sphere.potential.charge, sphere.sigma, radii)?;
        let weights: Vec<f64> = rule
            .weights(all)
            .iter()
            .zip(&potential)
            .map(|(w, v)| w * v)
            .collect();
        let region = rule.region();
        let reached = shells.reaching(ctx, lattice, &region)?;
        // The image functions: every component of every shell at every image that reaches.
        struct Block {
            base: usize,
            images: Images,
        }
        let mut function = Vec::new();
        let mut shift = Vec::new();
        let mut lever = Vec::new();
        // The frame of each image function (see `axis_products`): its frame function and the
        // coefficients of `Re` and `Im` of it.
        let mut frame: Vec<(usize, Complex64, Complex64)> = Vec::new();
        let mut blocks = Vec::new();
        for shell in reached.shells.shells() {
            let images =
                Images::around(ctx, lattice, &region, shell.center, shell.radial.support())?;
            let base = function.len();
            for (at, image) in images.vectors().iter().enumerate() {
                let first = base + at * shell.rows.len();
                for (component, &local) in shell.rows.iter().enumerate() {
                    let order = shell.ms[component];
                    let partner = (order < 0)
                        .then(|| shell.ms.iter().position(|&m| m == -order))
                        .flatten();
                    frame.push(match partner {
                        Some(p) => {
                            let sign = if order % 2 == 0 { 1. } else { -1. };
                            (
                                first + p,
                                Complex64::new(sign, 0.),
                                Complex64::new(0., -sign),
                            )
                        }
                        None if order == 0 => (
                            first + component,
                            Complex64::new(1., 0.),
                            Complex64::new(0., 0.),
                        ),
                        None => (
                            first + component,
                            Complex64::new(1., 0.),
                            Complex64::new(0., 1.),
                        ),
                    });
                    function.push(reached.rows[local]);
                    shift.push(*image);
                    lever.push(std::array::from_fn(|b| {
                        shell.center[b] + image[b] - sphere.center[b]
                    }));
                }
            }
            blocks.push(Block { base, images });
        }
        let count = function.len();
        let zero = |ctx: &Context| ctx.allocate::<Complex64>(product(&[count, count])?);
        if count == 0 {
            return Ok(Self {
                function,
                shift,
                lever,
                pairs: [zero(ctx)?, zero(ctx)?, zero(ctx)?].map(Rows::Memory),
                context: ctx.clone(),
            });
        }
        // The four `N x n` arrays (value and three derivatives) of a chunk take `BLOCK_BYTES`.
        let chunk = (crate::BLOCK_BYTES / (4 * count * 16)).clamp(64, CHUNK_POINTS);
        // The lanes of a window take turns at the products when the platform's matrix unit is
        // shared ([`SHARED_MATRIX_UNIT`]).
        let unit = Mutex::new(());
        // One chunk of the rule, formed whole and independently of every other: the sums over the
        // chunks are added afterwards in chunk order, so the table does not depend on which worker
        // formed which chunk.
        let widest = chunk.min(rule.len());
        let form = |lane: &mut Option<[Buffer<Complex64>; 4]>,
                    range: Range<usize>,
                    axes: &[usize]|
         -> Result<Option<Chunk>> {
            let points = rule.points(range.clone());
            let n = range.len();
            let w = &weights[range];
            // Value and derivative samples of every image function, `(function, point)`.
            // The four sample arrays of the lane, allocated once at the widest chunk and zeroed
            // for each chunk (the kernel adds into them): a fresh allocation per chunk costs
            // more in page faults than the kernel does.
            let sample = || ctx.allocate::<Complex64>(product(&[count, widest])?);
            if lane.is_none() {
                let mut made = [sample()?, sample()?, sample()?, sample()?];
                for buffer in made.iter_mut() {
                    buffer.as_mut_slice().fill(Complex64::new(0., 0.));
                }
                *lane = Some(made);
            }
            // The arrays are all zero here: a chunk zeroes the rows it wrote before it returns.
            let phi = lane.as_mut().expect("the lane's buffers were just made");
            // One call per shell, over all its images and the four samples: the images of a shell
            // are consecutive `(image, component, point)` rows of each array of `phi`, which is
            // the layout of `bloch_images`.
            for (shell, block) in reached.shells.shells().iter().zip(&blocks) {
                let tables = shell.radial.tables::<f64>();
                let spline = tables.spline(shell.l)?;
                let images = block.images.vectors();
                if images.is_empty() {
                    continue;
                }
                let start = block.base * n;
                let length = images.len() * shell.ms.len() * n;
                let [value, along_x, along_y, along_z] = &mut *phi;
                kernels::bloch_images(
                    ctx,
                    &ShellPoints {
                        xyz: points,
                        center: shell.center,
                        images,
                        support: shell.radial.support(),
                        spline: &spline,
                        ms: &shell.ms,
                    },
                    [
                        &mut value.as_mut_slice()[start..start + length],
                        &mut along_x.as_mut_slice()[start..start + length],
                        &mut along_y.as_mut_slice()[start..start + length],
                        &mut along_z.as_mut_slice()[start..start + length],
                    ],
                )?;
            }
            // Only the image functions that are nonzero somewhere on this chunk take part: the
            // chunk is a slab of the sphere and a function reaches a fraction of it, so the
            // products run on the `active` subset (`a x a` instead of `N x N`).
            let active: Vec<usize> = (0..count)
                .filter(|&i| {
                    phi.iter().any(|buffer| {
                        // Any nonzero part, the sign of a zero aside: the OR of the shifted bit
                        // patterns, which the compiler vectorizes.
                        buffer.as_slice()[i * n..(i + 1) * n]
                            .iter()
                            .fold(0u64, |bits, v| {
                                bits | (v.re.to_bits() << 1) | (v.im.to_bits() << 1)
                            })
                            != 0
                    })
                })
                .collect();
            let live = active.len();
            let clean = |phi: &mut [Buffer<Complex64>; 4]| {
                for buffer in phi.iter_mut() {
                    for &i in &active {
                        buffer.as_mut_slice()[i * n..(i + 1) * n].fill(Complex64::new(0., 0.));
                    }
                }
            };
            if live == 0 {
                return Ok(None);
            }
            // The real functions of the active image functions: `Re` and `Im` of the frame function
            // of each (the `-m` component of an order shares those of its `+m` partner).
            let mut picks: Vec<(usize, bool)> = Vec::new();
            let mut column = std::collections::HashMap::new();
            let mut terms: Vec<Vec<(usize, Complex64)>> = Vec::with_capacity(live);
            for &i in &active {
                let (key, real, imaginary) = frame[i];
                let mut of = |imaginary: bool| {
                    *column.entry((key, imaginary)).or_insert_with(|| {
                        picks.push((key, imaginary));
                        picks.len() - 1
                    })
                };
                let mut own = vec![(of(false), real)];
                if imaginary != Complex64::new(0., 0.) {
                    own.push((of(true), imaginary));
                }
                terms.push(own);
            }
            let columns = picks.len();
            // The weighted ket `w phi` of the real functions, an `n x columns` plane.
            let mut ket = ctx.allocate::<f64>(product(&[n, columns])?)?;
            for (c, &(j, imaginary)) in picks.iter().enumerate() {
                for (x, value) in phi[0].as_slice()[j * n..(j + 1) * n].iter().enumerate() {
                    ket.as_mut_slice()[c * n + x] =
                        if imaginary { value.im } else { value.re } * w[x];
                }
            }
            let mut bra = ctx.allocate::<f64>(product(&[columns, n])?)?;
            let products = axes
                .iter()
                .map(|&axis| {
                    axis_products(
                        ctx,
                        &unit,
                        phi[1 + axis].as_slice(),
                        &ket,
                        (&picks, &terms),
                        n,
                        &mut bra,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            clean(phi);
            Ok(Some(Chunk { active, products }))
        };
        let ranges: Vec<Range<usize>> = rule.chunks(chunk).collect();
        // The axes formed in one pass over the rule. The three tables are summed together (the
        // samples of a chunk, most of the work, are formed once) unless they are bulk arrays that
        // the context offloads and together take sixteen offload thresholds or a quarter of its
        // memory limit: then one axis per pass, which holds a third of the tables and forms the
        // samples again for each.
        let table_bytes = product(&[count, count, 16])?;
        let three_bytes = table_bytes.saturating_mul(3);
        let bulk = three_bytes >= ctx.offload_threshold().saturating_mul(16)
            || three_bytes > ctx.memory_limit() / 4;
        let axes_per_pass = if ctx.offloads(table_bytes) && bulk {
            1
        } else {
            3
        };
        // The chunks of a window are formed at once, one per worker of the context, as many as the
        // free budget holds (a chunk holds the four sample arrays, the ket and its products).
        let per_chunk = product(&[count, chunk, 96])?
            .checked_add(product(&[16 * axes_per_pass, count, count])?)
            .ok_or(Error::Overflow)?;
        // A quarter of what is free, in the context's budget and in the machine's memory: the
        // arrays of the lanes and the products a window holds stay inside it.
        let free = ctx.free_budget_bytes() / 4;
        let fits = (free / per_chunk.max(1)).max(1);
        let lanes = ctx.lanes(Level::Threads, ranges.len()).min(fits);
        // A window holds several chunks per lane, handed out as the lanes finish one (the chunks
        // differ widely in cost: a slab through the middle of the sphere holds the most image
        // functions), and its products are added in chunk order before the next window starts.
        let held = product(&[lanes, 16 * axes_per_pass, count, count])?;
        let chunks_per_lane = (WINDOW_BYTES / held.max(1)).clamp(1, WINDOW_CHUNKS);
        let mut window = (chunks_per_lane * lanes).min(fits).max(lanes);
        // A group forms the chunks of a window together: a rank forms its contiguous block of
        // them and every rank receives all the products of the window (a chunk's, at most a
        // table's worth), so the window of a rank is cut to what the gathered products of the
        // group may take of the free memory, and the ranks agree on it.
        let ranks_count = ranks.size();
        if ranks_count > 1 {
            let gathered = product(&[
                ranks_count,
                8,
                2 * axes_per_pass * count * count + count + 1,
            ])?;
            window = window.min((free / gathered.max(1)).max(1));
            window = ranks.smallest(window)?;
        }
        // One pass over the rule: the chunks formed a window at a time and their products for
        // `axes` added, in chunk order, to the rows `rows` of the tables.
        let pass =
            |axes: &[usize], rows: &Range<usize>, tables: &mut [Buffer<Complex64>]| -> Result<()> {
                // The sample arrays of each lane live as long as the pass.
                let mut spare: Vec<Option<[Buffer<Complex64>; 4]>> =
                    (0..lanes.max(1)).map(|_| None).collect();
                for tasks in ranges.chunks(window * ranks_count) {
                    let own = ranks.block(0..tasks.len());
                    let formed = ctx.map_tasks(
                        Level::Threads,
                        &mut spare[..lanes.min(own.len()).max(1)],
                        own.len(),
                        |lane, w| form(lane, tasks[own.start + w].clone(), axes),
                    )?;
                    if ranks.is_whole() {
                        for chunk in formed.into_iter().flatten() {
                            chunk.add_to(tables, count, rows);
                        }
                        continue;
                    }
                    // The products of this rank's chunks, packed, are what the others receive; the
                    // window's products of every rank, in rank order, are in chunk order.
                    let _packed_held =
                        ranks.hold(formed.iter().flatten().map(Chunk::numbers).sum())?;
                    let mut packed = Vec::new();
                    for chunk in formed.iter().flatten() {
                        chunk.pack(&mut packed);
                    }
                    drop(formed);
                    let window_products = ranks.exchange(&packed)?;
                    drop(packed);
                    for part in window_products.parts() {
                        add_packed(tables, (count, rows), part)?;
                    }
                }
                Ok(())
            };
        // The products of every chunk, and their order of addition, are those of the three axes
        // formed together, whatever the passes and the tiles.
        let mut pairs = Vec::with_capacity(3);
        if axes_per_pass == 3 {
            // The three tables in memory while they are summed, then kept where the context keeps
            // an array of their size.
            let mut tables = (0..3).map(|_| zero(ctx)).collect::<Result<Vec<_>>>()?;
            pass(&[0, 1, 2], &(0..count), &mut tables)?;
            for table in tables {
                pairs.push(Rows::keep(ctx, table)?);
            }
        } else {
            // One axis at a time, and of it a tile of rows at a time: the table is written to its
            // scratch file tile by tile, so memory holds at most a tile of it.
            let rows_per_tile = (TILE_BYTES / product(&[count, 16])?).clamp(1, count);
            for axis in 0..3 {
                let archive = Archive::<Complex64>::create_empty(ctx, product(&[count, count])?)?;
                for first in (0..count).step_by(rows_per_tile) {
                    let rows = first..(first + rows_per_tile).min(count);
                    let mut tile = [ctx.allocate::<Complex64>(product(&[rows.len(), count])?)?];
                    pass(&[axis], &rows, &mut tile)?;
                    archive.write_range(rows.start * count, tile[0].as_slice())?;
                }
                archive.finish()?;
                pairs.push(Rows::Disk(archive));
            }
        }
        let pairs: [Rows; 3] = pairs
            .try_into()
            .map_err(|_| invalid("a sphere table has three axes"))?;
        Ok(Self {
            function,
            shift,
            lever,
            pairs,
            context: ctx.clone(),
        })
    }

    fn phases(&self, k: [f64; 3]) -> Vec<Complex64> {
        self.shift
            .iter()
            .map(|t| {
                let angle = k[0] * t[0] + k[1] * t[1] + k[2] * t[2];
                Complex64::new(angle.cos(), angle.sin())
            })
            .collect()
    }

    /// The rows of axis `axis`'s table in order, as `visit(first_row, rows)` over consecutive
    /// blocks of whole rows (`N` entries each): the whole table at once when it is in memory, a
    /// block of at most [`ROW_BLOCK_BYTES`] at a time when it is on disk.
    fn for_rows(&self, axis: usize, mut visit: impl FnMut(usize, &[Complex64])) -> Result<()> {
        let n = self.function.len();
        match &self.pairs[axis] {
            Rows::Memory(table) => {
                visit(0, table.as_slice());
                Ok(())
            }
            Rows::Disk(archive) => {
                let rows = (ROW_BLOCK_BYTES / (n * std::mem::size_of::<Complex64>())).clamp(1, n);
                let mut block = self.context.allocate::<Complex64>(rows * n)?;
                let mut first = 0;
                while first < n {
                    let take = rows.min(n - first);
                    let part = &mut block.as_mut_slice()[..take * n];
                    archive.read_range_into(first * n, part)?;
                    visit(first, part);
                    first += take;
                }
                Ok(())
            }
        }
    }

    /// `G^a(k)[mu, nu] = -sum_{T T'} e^{-ik.T} e^{ik.T'} P^a[(mu T), (nu T')]`, `m x m` per axis.
    pub fn gradient(&self, k: [f64; 3], functions: usize) -> Result<[Matrix; 3]> {
        let n = self.function.len();
        let s = self.phases(k);
        let mut out = std::array::from_fn(|_| Matrix::zeros(functions, functions));
        if n == 0 {
            return Ok(out);
        }
        for (axis, out) in out.iter_mut().enumerate() {
            self.for_rows(axis, |first, rows| {
                for (r, pairs) in rows.chunks(n).enumerate() {
                    let i = first + r;
                    let left = s[i].conj();
                    for j in 0..n {
                        out[(self.function[i], self.function[j])] -= left * s[j] * pairs[j];
                    }
                }
            })?;
        }
        Ok(out)
    }

    /// `Re tr[H dV_E]` of this sphere for each Hermitian matrix `H` of `matrices` and each
    /// direction `E`: `dV_E = T + T^+`, `T[mu, nu] = sum_x w v conj(d chi_E,mu) chi_nu`, so
    /// `Re tr[H dV_E] = 2 Re sum_{i j} c_E(i) e^{-ik.T_i} P[i, j] e^{ik.T_j} H[nu_j, mu_i]` with
    /// `c_E(i)` the coefficient of the derivative of image function `i` in `d chi_E`.
    pub fn strain<R: Real>(
        &self,
        k: [f64; 3],
        directions: &[[[f64; 3]; 3]],
        matrices: &[DMatrix<Complex<R>>],
    ) -> Result<Vec<Vec<R>>> {
        // The geometry (pair sums, phases, levers) is float64 and is rounded once into `R`, where
        // the contraction with the matrices runs.
        let round = |z: &Complex64| Complex::new(R::constant(z.re), R::constant(z.im));
        let n = self.function.len();
        let s: Vec<Complex<R>> = self.phases(k).iter().map(round).collect();
        let mut out = vec![vec![R::ZERO; directions.len()]; matrices.len()];
        if n == 0 {
            return Ok(out);
        }
        for axis in 0..3 {
            let used = directions.iter().any(|e| e[axis].iter().any(|x| *x != 0.));
            if !used {
                continue;
            }
            // `x_H[i] = sum_j P[i, j] s_j H[nu_j, mu_i]` for every matrix: the pair sums that do
            // not depend on the direction. The table is read once for all of them, a row at a
            // time (rounded into `R` where it is read, never as a copy of the table).
            let mut x = vec![vec![Complex::new(R::ZERO, R::ZERO); n]; matrices.len()];
            self.for_rows(axis, |first, rows| {
                for (r, pairs) in rows.chunks(n).enumerate() {
                    let i = first + r;
                    let column = self.function[i];
                    for (h, x) in matrices.iter().zip(x.iter_mut()) {
                        x[i] = (0..n)
                            .map(|j| round(&pairs[j]) * s[j] * h[(self.function[j], column)])
                            .sum();
                    }
                }
            })?;
            for (out, x) in out.iter_mut().zip(&x) {
                for (d, e) in directions.iter().enumerate() {
                    let sum: Complex<R> = (0..n)
                        .map(|i| {
                            let c = -(0..3).map(|b| e[axis][b] * self.lever[i][b]).sum::<f64>();
                            s[i].conj() * x[i] * R::constant(c)
                        })
                        .sum();
                    out[d] += R::constant(2.) * sum.re;
                }
            }
        }
        Ok(out)
    }
}

/// The tables of every sphere of a setup, formed on first use and shared by every provider that
/// holds the cache.
pub struct SphereCache {
    tables: OnceLock<Vec<SphereTable>>,
    forming: Mutex<()>,
}

impl Default for SphereCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SphereCache {
    /// Marks the tables formed as kept only for reuse (`on`) or in use again; the bytes changed.
    pub(crate) fn set_reclaimable(&mut self, on: bool) -> usize {
        self.tables.get_mut().map_or(0, |tables| {
            tables.iter_mut().map(|t| t.set_reclaimable(on)).sum()
        })
    }

    pub fn new() -> Self {
        Self {
            tables: OnceLock::new(),
            forming: Mutex::new(()),
        }
    }

    /// One table per sphere of `spheres`, in order.
    pub(crate) fn tables(
        &self,
        served: usize,
        formation: Formation<'_>,
        ctx: &Context,
        shells: &Shells,
        lattice: &Matrix3<f64>,
        spheres: &[ShortRange<'_>],
    ) -> Result<&[SphereTable]> {
        if let Some(tables) = self.tables.get() {
            return Ok(tables);
        }
        let _forming = self.forming.lock().unwrap_or_else(|e| e.into_inner());
        if self.tables.get().is_none() {
            formation.permits(served, "the short-range sphere tables")?;
            let _stage = ctx.stage("short-range sphere tables");
            let tables = spheres
                .iter()
                .map(|sphere| SphereTable::new_on(formation.ranks(), ctx, shells, lattice, sphere))
                .collect::<Result<Vec<_>>>()?;
            let _ = self.tables.set(tables);
        }
        self.tables
            .get()
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("the sphere tables were not formed"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table summed a tile of rows at a time is the table summed whole, to the bit: every entry
    /// takes the same additions in the same chunk order, whichever tile holds its row.
    #[test]
    fn a_table_summed_by_tiles_of_rows_is_the_table_summed_whole() {
        let count = 11;
        let chunks: Vec<(Vec<usize>, Vec<f64>, Vec<f64>)> =
            [vec![0, 2, 3, 7, 10], vec![1, 2, 3, 4, 8, 9], vec![0, 5, 6]]
                .into_iter()
                .enumerate()
                .map(|(c, active)| {
                    let square = active.len() * active.len();
                    let value = |k: usize| ((k * 7 + c * 13) % 17) as f64 * 0.1 + 1e-9 * k as f64;
                    let real = (0..square).map(value).collect();
                    let imaginary = (0..square).map(|k| -value(k + 5)).collect();
                    (active, real, imaginary)
                })
                .collect();
        let sum = |rows: Range<usize>| {
            let mut table = vec![Complex64::new(0., 0.); rows.len() * count];
            for (active, real, imaginary) in &chunks {
                add_planes(&mut table, (count, &rows), active, [real, imaginary]);
            }
            table
        };
        let whole = sum(0..count);
        let mut tiled = Vec::new();
        for first in (0..count).step_by(4) {
            tiled.extend(sum(first..(first + 4).min(count)));
        }
        assert!(whole.iter().any(|v| v.re != 0.));
        assert!(whole
            .iter()
            .zip(&tiled)
            .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()));
    }
}
