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
    gemm::multiply, gemm::MatrixMut, gemm::MatrixRef, gemm::SHARED_MATRIX_UNIT, kernels,
    kernels::ShellPoints, product, Buffer, Context, Error, Level, Real, Result,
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

/// The real and imaginary planes of `bra^+ ket` (`active x active`) for the derivative samples
/// `slope` (`(function, point)` rows) of the `active` image functions on a chunk of `n` points,
/// `ket` being the weighted values as two real `n x active` planes. The four products of the
/// axis run under `unit` when the platform's matrix unit is shared ([`SHARED_MATRIX_UNIT`]), so
/// the lanes of a window take turns at them while the others sample their next chunk.
fn axis_products(
    ctx: &Context,
    unit: &Mutex<()>,
    slope: &[Complex64],
    ket: &[Buffer<f64>; 2],
    active: &[usize],
    n: usize,
    bra: &mut [Buffer<f64>; 2],
) -> Result<[Buffer<f64>; 2]> {
    let live = active.len();
    // The conjugate transpose of the derivative as two real `a x n` planes (`bra`, whole every time).
    for (c, &i) in active.iter().enumerate() {
        for (x, value) in slope[i * n..(i + 1) * n].iter().enumerate() {
            bra[0].as_mut_slice()[c + x * live] = value.re;
            bra[1].as_mut_slice()[c + x * live] = -value.im;
        }
    }
    let mut planes = [
        ctx.allocate::<f64>(product(&[live, live])?)?,
        ctx.allocate::<f64>(product(&[live, live])?)?,
    ];
    for plane in planes.iter_mut() {
        plane.as_mut_slice().fill(0.);
    }
    let _alone = SHARED_MATRIX_UNIT.then(|| unit.lock().unwrap_or_else(|e| e.into_inner()));
    // (Ar + i Ai)(Br + i Bi) with A = bra^+ and B = ket.
    for (plane, left, right, alpha) in [(0, 0, 0, 1.), (0, 1, 1, -1.), (1, 0, 1, 1.), (1, 1, 0, 1.)]
    {
        multiply(
            MatrixRef {
                values: bra[left].as_slice(),
                rows: live,
                columns: n,
                leading: live,
            },
            MatrixRef {
                values: ket[right].as_slice(),
                rows: n,
                columns: live,
                leading: n,
            },
            MatrixMut {
                values: planes[plane].as_mut_slice(),
                rows: live,
                columns: live,
                leading: live,
            },
            alpha,
            1.,
        )?;
    }
    Ok(planes)
}

/// The real and imaginary planes of the three axes' pair sums, `count x count` column-major.
type Sums = [[Buffer<f64>; 2]; 3];

/// The real and imaginary planes of the three axes' `bra^+ ket` of one chunk of the rule, on the
/// chunk's `active` image functions (`active x active`, column-major).
struct Chunk {
    active: Vec<usize>,
    products: [[Buffer<f64>; 2]; 3],
}

impl Chunk {
    /// The numbers of [`Chunk::pack`]: the count of active functions, the functions and the six
    /// planes.
    fn numbers(&self) -> usize {
        let live = self.active.len();
        1 + live + 6 * live * live
    }

    fn add_to(&self, sums: &mut Sums, count: usize) {
        let planes = std::array::from_fn(|axis| {
            std::array::from_fn(|plane| self.products[axis][plane].as_slice())
        });
        add_planes(sums, count, &self.active, &planes);
    }

    /// Appends the chunk as numbers: `live`, the active functions, then the planes of axis 0, 1
    /// and 2 (real, imaginary). The values are copied as they are, so the sum over the unpacked
    /// chunk has the bits of the sum over this one.
    fn pack(&self, out: &mut Vec<f64>) {
        out.push(self.active.len() as f64);
        out.extend(self.active.iter().map(|&i| i as f64));
        for plane in self.products.iter().flatten() {
            out.extend_from_slice(plane.as_slice());
        }
    }
}

/// `sums += planes` over the active functions: the entry `(i, j)` of a plane takes the entry
/// `(ci, cj)` of the chunk's.
fn add_planes(sums: &mut Sums, count: usize, active: &[usize], planes: &[[&[f64]; 2]; 3]) {
    let live = active.len();
    for (axis, from) in planes.iter().enumerate() {
        for (plane, values) in sums[axis].iter_mut().zip(from) {
            for (cj, &j) in active.iter().enumerate() {
                for (ci, &i) in active.iter().enumerate() {
                    plane.as_mut_slice()[i + j * count] += values[ci + cj * live];
                }
            }
        }
    }
}

/// Adds the chunks [`Chunk::pack`] wrote into `stream`, in the order they were packed.
fn add_packed(sums: &mut Sums, count: usize, stream: &[f64]) -> Result<()> {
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
        let (planes, tail) = tail.split_at_checked(6 * square).ok_or_else(torn)?;
        let planes: [[&[f64]; 2]; 3] = std::array::from_fn(|axis| {
            std::array::from_fn(|plane| &planes[(2 * axis + plane) * square..][..square])
        });
        add_planes(sums, count, &active, &planes);
        rest = tail;
    }
    Ok(())
}

/// One atom's short-range sphere, image resolved.
pub struct SphereTable {
    /// The function `mu` of each image function.
    function: Vec<usize>,
    shift: Vec<[f64; 3]>,
    /// `Delta = c_mu + T - R_A` of each image function.
    lever: Vec<[f64; 3]>,
    /// `P^a`, `N x N` row-major.
    pairs: [Buffer<Complex64>; 3],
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
        let mut blocks = Vec::new();
        for shell in reached.shells.shells() {
            let images =
                Images::around(ctx, lattice, &region, shell.center, shell.radial.support())?;
            let base = function.len();
            for image in images.vectors() {
                for &local in &shell.rows {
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
        let mut pairs = [zero(ctx)?, zero(ctx)?, zero(ctx)?];
        if count == 0 {
            return Ok(Self {
                function,
                shift,
                lever,
                pairs,
            });
        }
        // Real and imaginary planes of `P^a`, column-major, accumulated by the real products.
        let planes = || -> Result<[Buffer<f64>; 2]> {
            Ok([
                ctx.allocate::<f64>(product(&[count, count])?)?,
                ctx.allocate::<f64>(product(&[count, count])?)?,
            ])
        };
        let mut sums = [planes()?, planes()?, planes()?];
        // The four `N x n` arrays (value and three derivatives) of a chunk take `BLOCK_BYTES`.
        let chunk = (crate::BLOCK_BYTES / (4 * count * 16)).clamp(64, CHUNK_POINTS);
        // The lanes of a window take turns at the products when the platform's matrix unit is
        // shared ([`SHARED_MATRIX_UNIT`]).
        let unit = Mutex::new(());
        // One chunk of the rule, formed whole and independently of every other: the sums over the
        // chunks are added afterwards in chunk order, so the table does not depend on which worker
        // formed which chunk.
        let form = |range: Range<usize>| -> Result<Option<Chunk>> {
            let points = rule.points(range.clone());
            let n = range.len();
            let w = &weights[range];
            // Value and derivative samples of every image function, `(function, point)`.
            let sample = || ctx.allocate::<Complex64>(product(&[count, n])?);
            let mut phi = [sample()?, sample()?, sample()?, sample()?];
            // One call per shell, over all its images and the four samples: the images of a shell
            // are consecutive `(image, component, point)` rows of each array of `phi`, which is
            // the layout of `bloch_images`.
            for (shell, block) in reached.shells.shells().iter().zip(&blocks) {
                let spline = shell.radial.spline(shell.l)?;
                let images = block.images.vectors();
                if images.is_empty() {
                    continue;
                }
                let start = block.base * n;
                let length = images.len() * shell.ms.len() * n;
                let [value, along_x, along_y, along_z] = &mut phi;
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
                        buffer.as_slice()[i * n..(i + 1) * n]
                            .iter()
                            .any(|v| v.re != 0. || v.im != 0.)
                    })
                })
                .collect();
            let live = active.len();
            if live == 0 {
                return Ok(None);
            }
            // The weighted ket `w phi` as two real `n x a` planes (column `c` is image function
            // `active[c]`).
            let mut ket = [
                ctx.allocate::<f64>(product(&[n, live])?)?,
                ctx.allocate::<f64>(product(&[n, live])?)?,
            ];
            for (c, &j) in active.iter().enumerate() {
                for (x, value) in phi[0].as_slice()[j * n..(j + 1) * n].iter().enumerate() {
                    ket[0].as_mut_slice()[c * n + x] = value.re * w[x];
                    ket[1].as_mut_slice()[c * n + x] = value.im * w[x];
                }
            }
            let mut bra = [
                ctx.allocate::<f64>(product(&[live, n])?)?,
                ctx.allocate::<f64>(product(&[live, n])?)?,
            ];
            let products = [
                axis_products(ctx, &unit, phi[1].as_slice(), &ket, &active, n, &mut bra)?,
                axis_products(ctx, &unit, phi[2].as_slice(), &ket, &active, n, &mut bra)?,
                axis_products(ctx, &unit, phi[3].as_slice(), &ket, &active, n, &mut bra)?,
            ];
            Ok(Some(Chunk { active, products }))
        };
        let ranges: Vec<Range<usize>> = rule.chunks(chunk).collect();
        // The chunks of a window are formed at once, one per worker of the context, as many as the
        // free budget holds (a chunk holds the four sample arrays, the ket and its products).
        let per_chunk = product(&[count, chunk, 96])?
            .checked_add(product(&[48, count, count])?)
            .ok_or(Error::Overflow)?;
        // A quarter of what is free, in the context's budget and in the machine's memory: the
        // arrays of the lanes and the products a window holds stay inside it.
        let free = ctx.free_budget_bytes() / 4;
        let fits = (free / per_chunk.max(1)).max(1);
        let lanes = ctx.lanes(Level::Threads, ranges.len()).min(fits);
        // A window holds several chunks per lane, handed out as the lanes finish one (the chunks
        // differ widely in cost: a slab through the middle of the sphere holds the most image
        // functions), and its products are added in chunk order before the next window starts.
        let mut window = (WINDOW_CHUNKS * lanes).min(fits).max(lanes);
        // A group forms the chunks of a window together: a rank forms its contiguous block of
        // them and every rank receives all the products of the window (a chunk's, at most a
        // table's worth), so the window of a rank is cut to what the gathered products of the
        // group may take of the free memory, and the ranks agree on it.
        let ranks_count = ranks.size();
        if ranks_count > 1 {
            let gathered = product(&[ranks_count, 8, 6 * count * count + count + 1])?;
            window = window.min((free / gathered.max(1)).max(1));
            window = ranks.smallest(window)?;
        }
        for tasks in ranges.chunks(window * ranks_count) {
            let own = ranks.block(0..tasks.len());
            let formed = ctx.map_tasks(
                Level::Threads,
                &mut vec![(); lanes.min(own.len()).max(1)],
                own.len(),
                |_, w| form(tasks[own.start + w].clone()),
            )?;
            if ranks.is_whole() {
                for chunk in formed.into_iter().flatten() {
                    chunk.add_to(&mut sums, count);
                }
                continue;
            }
            // The products of this rank's chunks, packed, are what the others receive; the
            // window's products of every rank, in rank order, are in chunk order.
            let _packed_held = ranks.hold(formed.iter().flatten().map(Chunk::numbers).sum())?;
            let mut packed = Vec::new();
            for chunk in formed.iter().flatten() {
                chunk.pack(&mut packed);
            }
            drop(formed);
            let window_products = ranks.exchange(&packed)?;
            drop(packed);
            for part in window_products.parts() {
                add_packed(&mut sums, count, part)?;
            }
        }
        for (pair, [real, imaginary]) in pairs.iter_mut().zip(&sums) {
            for i in 0..count {
                for j in 0..count {
                    pair.as_mut_slice()[i * count + j] = Complex64::new(
                        real.as_slice()[i + j * count],
                        imaginary.as_slice()[i + j * count],
                    );
                }
            }
        }
        Ok(Self {
            function,
            shift,
            lever,
            pairs,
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

    /// `G^a(k)[mu, nu] = -sum_{T T'} e^{-ik.T} e^{ik.T'} P^a[(mu T), (nu T')]`, `m x m` per axis.
    pub fn gradient(&self, k: [f64; 3], functions: usize) -> [Matrix; 3] {
        let n = self.function.len();
        let s = self.phases(k);
        std::array::from_fn(|axis| {
            let mut out = Matrix::zeros(functions, functions);
            let pairs = self.pairs[axis].as_slice();
            for i in 0..n {
                let left = s[i].conj();
                for j in 0..n {
                    out[(self.function[i], self.function[j])] -= left * s[j] * pairs[i * n + j];
                }
            }
            out
        })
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
    ) -> Vec<Vec<R>> {
        // The geometry (pair sums, phases, levers) is float64 and is rounded once into `R`, where
        // the contraction with the matrices runs.
        let round = |z: &Complex64| Complex::new(R::constant(z.re), R::constant(z.im));
        let n = self.function.len();
        let s: Vec<Complex<R>> = self.phases(k).iter().map(round).collect();
        let mut out = vec![vec![R::ZERO; directions.len()]; matrices.len()];
        if n == 0 {
            return out;
        }
        // `Y_a[i, mu'] = sum_j P^a[i, j] e^{ik.T_j} [nu_j == nu] H[nu, mu']`: the pair sums that
        // do not depend on the direction, per matrix and axis.
        for (m, h) in matrices.iter().enumerate() {
            for axis in 0..3 {
                let used = directions.iter().any(|e| e[axis].iter().any(|x| *x != 0.));
                if !used {
                    continue;
                }
                let pairs: Vec<Complex<R>> =
                    self.pairs[axis].as_slice().iter().map(round).collect();
                // `x[i] = sum_j P[i, j] s_j H[nu_j, mu_i]`.
                let x: Vec<Complex<R>> = (0..n)
                    .map(|i| {
                        let column = self.function[i];
                        (0..n)
                            .map(|j| pairs[i * n + j] * s[j] * h[(self.function[j], column)])
                            .sum()
                    })
                    .collect();
                for (d, e) in directions.iter().enumerate() {
                    let sum: Complex<R> = (0..n)
                        .map(|i| {
                            let c = -(0..3).map(|b| e[axis][b] * self.lever[i][b]).sum::<f64>();
                            s[i].conj() * x[i] * R::constant(c)
                        })
                        .sum();
                    out[m][d] += R::constant(2.) * sum.re;
                }
            }
        }
        out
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
