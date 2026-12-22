//! The Coulomb integrals of the pair densities of `n` supercell functions, streamed: the functions
//! are held (`n` grid values each) or formed a block of grid points at a time from the Bloch
//! samples ([`super::functions::Former`]), not the `n^2` transforms of their products that
//! [`super::pairs::Pairs`] stores, and each Cholesky column, contracted row or shape motion forms
//! the transforms it needs and takes one matrix product over the grid.
//!
//! The integral `(pq|rs)` of [`super::pairs::coulomb_rows`] is, with the kernel `K`, the sphere
//! `outside` of the grid (`K` beyond it) and the Nyquist planes left out,
//!
//! ```text
//! (pq|rs) = 1/V sum_G [ conj(L(G)) K(G) R(G) - conj(Lc(G)) outside(G) Rc(G) ] + tail,
//! ```
//!
//! `L = rho_qp` (the swapped pair), `R = rho_rs`, `Lc`, `Rc` their compensation parts, and
//! `rho_ab(G) = s(G) F[phi_a^* phi_b](G) + sum_c g_c(G) S_c[u(G)]` with `s = dv e^{-iG.r0}`, `g_c`
//! the compensation shapes and `S_c[u]` the lattice sums of the pair's charges ([`Pairs::sums`]).
//! With `U(G) = conj(L) K - conj(Lc) outside` and `W(G) = conj(L) K s` the column of the left pair is
//!
//! ```text
//! (pq|rs) = 1/V [ sum_x phi_r^*(x) phi_s(x) What(x) + sum_{c,u} Z_{cu} S_{cu}^{rs} ] + tail,
//! What = F[W],  Z_{cu} = sum_{G in u} U(G) g_c(G):
//! ```
//!
//! one FFT for the left density, one for `What`, a matrix product over the grid for every right
//! pair at once (`n^2` grid points, the cost of a column of the stored pairs) and `channels x
//! cells` charges per pair. A right density contracted with weights `w` (the forces' Coulomb
//! forms) is the same with the roles of the two sides exchanged ([`Streamed::contracted`]). The
//! functions are the supercell's own (every mode at the home cell). Atomic units.
use super::{
    coulomb::{Cell, Kernel},
    functions::{Former, Functions},
    pairs::{onsite_contracted, onsite_tables, shape_table, Mode, OnsiteTables, Pairs},
};
use crate::{
    invalid, real::PeriodicReal, response::setup::Setup, screening::transitions::rounded, Crystal,
};
use mandacaru_math::{
    fft::Fft3, gemm::multiply, gemm::MatrixMut, gemm::MatrixRef, product, raised_tolerance, Buffer,
    Context, Reservation, Result, C64,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// The complex zero of the scalar.
fn zero<R: PeriodicReal>() -> Complex<R> {
    Complex::new(R::ZERO, R::ZERO)
}

/// Grid points one block of the products over the grid takes.
const BLOCK: usize = 512;

/// `out += left right` for complex matrices in planes `[re, im]` (`left` is `rows x inner`,
/// `right` `inner x columns`, column-major, no padding): four real products.
fn accumulate<R: PeriodicReal>(
    left: &[Vec<R>; 2],
    right: &[Vec<R>; 2],
    out: &mut [Vec<R>; 2],
    [rows, inner, columns]: [usize; 3],
) -> Result<()> {
    // Re += Ar Br - Ai Bi, Im += Ar Bi + Ai Br.
    let (one, minus) = (R::ONE, -R::ONE);
    for (plane, l, r, alpha) in [
        (0, 0, 0, one),
        (0, 1, 1, minus),
        (1, 0, 1, one),
        (1, 1, 0, one),
    ] {
        multiply(
            MatrixRef {
                values: &left[l],
                rows,
                columns: inner,
                leading: rows,
            },
            MatrixRef {
                values: &right[r],
                rows: inner,
                columns,
                leading: inner,
            },
            MatrixMut {
                values: &mut out[plane],
                rows,
                columns,
                leading: rows,
            },
            alpha,
            one,
        )?;
    }
    Ok(())
}

/// What the supercell's grid and its atoms hold for every pair of functions, whatever the
/// functions: the kernel, the sphere, the phases, the compensation shapes and the self-energy
/// tails. Built once for a supercell and kernel, shared by every [`Streamed`] set of functions.
pub(crate) struct Grid<R: PeriodicReal = f64> {
    context: Context,
    cell: Cell,
    /// The kernel the tables of `K(G)` were built from.
    kernel_form: Kernel,
    channels: usize,
    /// Per grid index: `K(G)` (zero on the Nyquist planes), the `outside` weight, `s(G)` and the
    /// cell index `u` of the frequencies of `G`.
    kernel: Buffer<R>,
    outside: Buffer<R>,
    scale: Buffer<Complex<R>>,
    cell_of: Buffer<u32>,
    /// `shape[c * points + g]`: the compensation shape of channel `c` at `G`.
    shape: Buffer<Complex<R>>,
    /// The self-energy of a unit charge of each channel beyond the grid's sphere.
    tails: Vec<R>,
    fft: Mutex<Fft3<R>>,
    /// The one-center remainder's tables: they depend on the setup and its projector layout
    /// only, so the first contraction of any set of functions on this grid builds them and the
    /// rest share them.
    onsite: OnceLock<OnsiteTables<R>>,
}

impl<R: PeriodicReal> Grid<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The tables of `cell` and `kernel_of` for the atoms of `setup`.
    pub(crate) fn new(
        crystal: &Crystal<R>,
        setup: &Setup,
        cell: &Cell,
        kernel_of: Kernel,
    ) -> Result<Arc<Self>> {
        let ctx = &crystal.context;
        let points = cell.points();
        let channels = crystal.channels;
        let mut kernel = ctx.allocate::<R>(points)?;
        let mut outside = ctx.allocate::<R>(points)?;
        let mut scale = ctx.allocate::<Complex<R>>(points)?;
        let mut cell_of = ctx.allocate::<u32>(points)?;
        let mut shape = ctx.allocate::<Complex<R>>(product(&[channels, points])?)?;
        let sphere2 = R::constant(cell.grid_sphere()).powi(2);
        // The sphere's surface belongs to the tail: the slack is the rounding of `g2`.
        let surface = sphere2 * (R::ONE - raised_tolerance::<R>(1e-12, 16));
        let dv = R::constant(cell.dv);
        let origin = cell.origin.map(R::constant);
        let sites = setup.sites();
        for start in (0..points).step_by(BLOCK) {
            let count = BLOCK.min(points - start);
            let mut vectors = Vec::with_capacity(count);
            for g in start..start + count {
                let m = cell.frequencies(g);
                let v = cell.vector::<R>(m);
                let g2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                // A Nyquist plane carries no interaction (see `pairs::coulomb_rows`); the
                // sphere's own surface belongs to the tail.
                let k = if cell.at_nyquist(m) {
                    R::ZERO
                } else {
                    kernel_of.value(g2)
                };
                kernel.as_mut_slice()[g] = k;
                outside.as_mut_slice()[g] = if g2 >= surface { k } else { R::ZERO };
                // dv e^{-i G.r0}.
                let angle = -(v[0] * origin[0] + v[1] * origin[1] + v[2] * origin[2]);
                scale.as_mut_slice()[g] = Complex::new(dv * angle.cos(), dv * angle.sin());
                cell_of.as_mut_slice()[g] = u32::try_from(cell.cell_of(m))
                    .map_err(|_| invalid("the supercell has too many cells"))?;
                vectors.push(v);
            }
            if channels > 0 {
                let block = shape_table::<R>(setup, &vectors)?;
                for c in 0..channels {
                    shape.as_mut_slice()[c * points + start..][..count]
                        .copy_from_slice(&block[c * count..][..count]);
                }
            }
        }
        let cutoff = cell.grid_sphere();
        let tails = sites
            .channels
            .iter()
            .map(|&(atom, l, _)| {
                setup
                    .shapes()
                    .tail(sites.atoms[atom].compensation_radius, l, cutoff)
                    .map(R::constant)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(Self {
            context: ctx.clone(),
            cell: cell.clone(),
            kernel_form: kernel_of,
            channels,
            kernel,
            outside,
            scale,
            cell_of,
            shape,
            tails,
            fft: Mutex::new(Fft3::new(ctx, cell.total)?),
            onsite: OnceLock::new(),
        }))
    }

    pub(crate) fn cell(&self) -> &Cell {
        &self.cell
    }

    fn fft(&self) -> MutexGuard<'_, Fft3<R>> {
        self.fft.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether `G` carries no interaction at all (a Nyquist plane, or `G = 0` of the periodic
    /// kernel): both its terms vanish.
    fn silent(&self, g: usize) -> bool {
        self.kernel.as_slice()[g] == R::ZERO && self.outside.as_slice()[g] == R::ZERO
    }

    /// `sum_c g_c(G) sums[c * cells + u(G)]` at every grid index.
    fn compensation(&self, sums: &[Complex<R>], out: &mut [Complex<R>]) {
        let (points, cells) = (self.cell.points(), self.cell.cells);
        out.fill(zero::<R>());
        for c in 0..self.channels {
            let row = &sums[c * cells..][..cells];
            let shape = &self.shape.as_slice()[c * points..][..points];
            for ((o, s), u) in out.iter_mut().zip(shape).zip(self.cell_of.as_slice()) {
                *o += s * row[*u as usize];
            }
        }
    }

    /// `Z[c * cells + u] = sum_{G in u} g_c(G) weight(G)`.
    fn collect(&self, weight: &[Complex<R>]) -> Vec<Complex<R>> {
        let (points, cells) = (self.cell.points(), self.cell.cells);
        let mut z = vec![zero::<R>(); self.channels * cells];
        for c in 0..self.channels {
            let shape = &self.shape.as_slice()[c * points..][..points];
            for ((u, w), s) in self.cell_of.as_slice().iter().zip(weight).zip(shape) {
                z[c * cells + *u as usize] += w * s;
            }
        }
        z
    }
}

/// The supercell's grid tables and the PAW setup of its pair engine: what the energy engine
/// ([`super::basis::BasisCoulomb`]) and the force engine ([`super::basis::two_body_gradient`])
/// both need and neither takes from the frame (the tables of the kernel, the sphere and the
/// compensation shapes, the setup's shells, projectors and shapes). Built once for a crystal and
/// a supercell and handed on explicitly: the energy engine holds the one it built, a caller that
/// has it passes it to the force, and no registry or cache stands between.
#[derive(Clone)]
pub struct SupercellEngine<R: PeriodicReal = f64> {
    setup: Arc<Setup>,
    grid: Arc<Grid<R>>,
}

impl<R: PeriodicReal> SupercellEngine<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The setup and the periodic-kernel grid of the supercell of `size` cells of `crystal`.
    pub fn new(crystal: &Crystal<R>, size: [usize; 3]) -> Result<Self> {
        let setup = Self::setup_of(crystal)?;
        Self::on(crystal, setup, &Cell::of(crystal, size)?)
    }

    /// The setup of `crystal`. The spin-orbit term of a spin-orbit dataset is not in it: the pair
    /// densities and the compensation shapes are spin-free.
    pub(crate) fn setup_of(crystal: &Crystal<R>) -> Result<Arc<Setup>> {
        Ok(Arc::new(Setup::new(crystal)?))
    }

    /// The periodic-kernel grid of `cell` for `setup` (from [`Self::setup_of`]).
    pub(crate) fn on(crystal: &Crystal<R>, setup: Arc<Setup>, cell: &Cell) -> Result<Self> {
        let grid = Grid::new(crystal, &setup, cell, Kernel::Periodic)?;
        Ok(Self { setup, grid })
    }

    pub(crate) fn setup(&self) -> &Arc<Setup> {
        &self.setup
    }

    pub(crate) fn grid(&self) -> &Arc<Grid<R>> {
        &self.grid
    }

    /// Refuses, by name, an engine that was not built for `crystal` and the supercell of `size`:
    /// a different grid cell (cells, points, lattice, volume element, origin), kernel, channel or
    /// projector count, or atom centers. The engine and the crystal of one supercell agree, so a
    /// refusal is a caller that mixed two supercells.
    pub fn require(&self, crystal: &Crystal<R>, size: [usize; 3]) -> Result<()> {
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * (1. + a.abs().max(b.abs()));
        let cell = Cell::of(crystal, size)?;
        let held = &self.grid.cell;
        let same_cell = held.size == cell.size
            && held.shape == cell.shape
            && close(held.dv, cell.dv)
            && held
                .origin
                .iter()
                .zip(&cell.origin)
                .all(|(a, b)| close(*a, *b))
            && held
                .lattice
                .iter()
                .zip(cell.lattice.iter())
                .all(|(a, b)| close(*a, *b));
        let atoms = self.setup.sites().atoms.len();
        let centers = crystal.description.as_ref().map(|d| &d.centers);
        let same_atoms = centers.is_some_and(|centers| {
            centers.len() == atoms
                && self
                    .setup
                    .sites()
                    .atoms
                    .iter()
                    .zip(centers)
                    .all(|(a, c)| a.center.iter().zip(c).all(|(x, y)| close(*x, *y)))
        });
        if !(same_cell
            && same_atoms
            && self.grid.kernel_form == Kernel::Periodic
            && self.grid.channels == crystal.channels
            && self.setup.projectors().len() == crystal.p)
        {
            return Err(invalid(
                "the shared supercell engine (grid tables and setup) was built for another \
                 crystal or supercell than the one of this call: pass the engine of the \
                 integrals' own supercell",
            ));
        }
        Ok(())
    }
}

/// The potential of a density of the first functions of a set ([`Streamed::potential`]): what
/// the rows of any set that shares those functions need of it, `P` grid values (`F[T]`), the
/// lattice sums of its compensation part and its charges.
pub(crate) struct Potential<R: PeriodicReal = f64> {
    transform: Buffer<Complex<R>>,
    z: Vec<Complex<R>>,
    charge: Vec<Complex<R>>,
}

/// The grid values of a set of functions: the leading ones may be formed a block of grid points at
/// a time from the Bloch samples (the frame's functions, which every pass of a derivative reads:
/// none of them is held whole on the grid), the rest are held, one buffer of the whole grid each.
struct Values<'a, R: PeriodicReal> {
    frame: Option<Former<'a, R>>,
    own: Vec<Buffer<Complex<R>>>,
}

impl<R: PeriodicReal> Values<'_, R> {
    /// The number of leading functions that are formed, not held.
    fn formed(&self) -> usize {
        self.frame.as_ref().map_or(0, Former::count)
    }
}

/// The grid points one step of a [`Streamed::sweep`] covers, and the formed functions' values on
/// them (`formed[i * points.len() + x]`, the function `i` at `points[x]`).
struct Slab<'s, R: PeriodicReal> {
    points: &'s [usize],
    formed: &'s [Complex<R>],
}

/// One function's values at the points of a slab.
enum Row<'s, R: PeriodicReal> {
    Formed(&'s [Complex<R>]),
    Held(&'s [Complex<R>], &'s [usize]),
}

impl<R: PeriodicReal> Row<'_, R> {
    #[inline]
    fn at(&self, x: usize) -> Complex<R> {
        match self {
            Self::Formed(values) => values[x],
            Self::Held(values, points) => values[points[x]],
        }
    }
}

/// The functions of a supercell, their compensation charges and the grid they interact on.
pub(crate) struct Streamed<'a, R: PeriodicReal = f64> {
    grid: Arc<Grid<R>>,
    n: usize,
    values: Values<'a, R>,
    /// The functions that carry the density of a contraction: the first `base` (all of them for
    /// a set built by [`Streamed::new`]). The rest only meet the potential of a density of the
    /// first: [`Streamed::contracted`] gives their rows through [`Streamed::cross_overlaps`].
    base: usize,
    /// The compensation charges, their lattice sums and the projector coefficients of the pairs.
    charges: Pairs<R>,
    /// The charges and their lattice sums (`channels x cells x n^2` each) as held.
    _tables: Reservation,
}

impl<R: PeriodicReal> Streamed<'static, R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The functions `functions` (all of them, each at the home cell) on `grid`, held whole.
    pub(crate) fn new(
        crystal: &Crystal<R>,
        setup: &Setup,
        grid: Arc<Grid<R>>,
        mut functions: Functions<R>,
    ) -> Result<Self> {
        let n = functions.ids.len();
        let values = Values {
            frame: None,
            own: std::mem::take(&mut functions.values),
        };
        Self::assemble(crystal, setup, grid, n, values, n, &functions)
    }
}

impl<'a, R: PeriodicReal> Streamed<'a, R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The `frame` functions (each at the home cell, the leading ones of the set; their values
    /// are formed a block of grid points at a time, none is held) and the `own` ones after them,
    /// `own.len() + frame.count()` in all; `coefficients` carries the projector coefficients of
    /// all of them (its values are not read). The density a contraction takes the potential of
    /// is the frame's functions'.
    pub(crate) fn extended(
        crystal: &Crystal<R>,
        setup: &Setup,
        grid: Arc<Grid<R>>,
        frame: Former<'a, R>,
        own: Vec<Buffer<Complex<R>>>,
        coefficients: &Functions<R>,
    ) -> Result<Self> {
        let base = frame.count();
        let n = base + own.len();
        if coefficients.ids.len() != n {
            return Err(invalid(
                "the projector coefficients of a set of functions must name each of its functions",
            ));
        }
        if frame.cell_points() != grid.cell.cell_points() {
            return Err(invalid(
                "the frame's functions are formed on another cell grid than the set's",
            ));
        }
        let values = Values {
            frame: Some(frame),
            own,
        };
        Self::assemble(crystal, setup, grid, n, values, base, coefficients)
    }

    fn assemble(
        crystal: &Crystal<R>,
        setup: &Setup,
        grid: Arc<Grid<R>>,
        n: usize,
        values: Values<'a, R>,
        base: usize,
        functions: &Functions<R>,
    ) -> Result<Self> {
        let modes: Vec<Mode> = (0..n).map(|at| Mode { at, cell: [0; 3] }).collect();
        let charges = Pairs::charges_only(crystal, setup, &grid.cell, functions, &modes)?;
        let tables = grid.context.reserve(product(&[
            grid.channels.max(1),
            grid.cell.cells,
            n * n,
            32,
        ])?)?;
        Ok(Self {
            grid,
            n,
            values,
            base,
            charges,
            _tables: tables,
        })
    }

    /// The charges and projector coefficients of the pairs ([`Pairs::charges_only`]).
    pub(crate) fn charges(&self) -> &Pairs<R> {
        &self.charges
    }

    pub(crate) fn context(&self) -> &Context {
        &self.grid.context
    }

    pub(crate) fn cell(&self) -> &Cell {
        &self.grid.cell
    }

    /// `(<phi_a|S|phi_b>, rho_ab(G = 0))` as [`Pairs::norms`]: the first from the grid overlap
    /// plus the overlap correction of the projectors, the second from the zeroth Fourier component
    /// of the pair density (its compensation charges carry the same overlap in their monopole).
    pub(crate) fn norms(
        &self,
        setup: &Setup,
    ) -> Result<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
        let (n, cells) = (self.n, self.grid.cell.cells);
        let dv = self.grid.scale.as_slice()[0];
        let mut sums = DMatrix::<Complex<R>>::zeros(n, n);
        self.sweep(|slab| {
            let rows: Vec<Row<'_, R>> = (0..n).map(|f| self.row(slab, f)).collect();
            for a in 0..n {
                for b in 0..n {
                    // One running sum per pair, term by term in the order of the sweep.
                    let sum = &mut sums[(a, b)];
                    for x in 0..slab.points.len() {
                        *sum += rows[a].at(x).conj() * rows[b].at(x);
                    }
                }
            }
            Ok(())
        })?;
        let smooth = DMatrix::from_fn(n, n, |a, b| sums[(a, b)] * dv);
        let metric = self.charges.corrected_overlap(setup, |a, b| smooth[(a, b)]);
        // The compensation part at G = 0, the first grid index (the cell index 0).
        let charge = DMatrix::from_fn(n, n, |a, b| {
            let compact: Complex<R> = (0..self.grid.channels)
                .map(|c| {
                    self.grid.shape.as_slice()[c * self.grid.cell.points()]
                        * self.charges.sums[(c * cells) * n * n + a * n + b]
                })
                .sum();
            smooth[(a, b)] + compact
        });
        Ok((metric, charge))
    }

    /// The whole-grid values of a held function: a function formed by blocks of grid points has
    /// none, and the Cholesky columns and diagonals, which take whole pair densities, refuse it.
    fn held(&self, function: usize) -> Result<&[Complex<R>]> {
        let formed = self.values.formed();
        if function < formed {
            return Err(mandacaru_math::Error::Unsupported(
                "a function formed by blocks of grid points has no whole-grid values: the Coulomb \
                 columns and diagonals take sets of held functions"
                    .into(),
            ));
        }
        Ok(self.values.own[function - formed].as_slice())
    }

    /// The most grid points a slab of [`Streamed::sweep`] covers.
    fn sweep_capacity(&self) -> usize {
        let cell = &self.grid.cell;
        if self.values.frame.is_some() {
            cell.cells * self.cell_width()
        } else {
            BLOCK.min(cell.points())
        }
    }

    /// The cell-grid points a slab of formed functions covers in every cell: about [`BLOCK`] grid
    /// points of the supercell.
    fn cell_width(&self) -> usize {
        let cell = &self.grid.cell;
        (BLOCK / cell.cells).clamp(1, cell.cell_points())
    }

    /// `each` over the whole grid, one [`Slab`] after another: blocks of [`BLOCK`] consecutive
    /// grid points of a set whose functions are all held, and for a set with formed functions
    /// every cell's points of a range of the cell grid, with the formed functions' values on them
    /// (formed once for the slab, whatever `each` does with them).
    fn sweep(&self, mut each: impl FnMut(&Slab<'_, R>) -> Result<()>) -> Result<()> {
        let cell = &self.grid.cell;
        let capacity = self.sweep_capacity();
        let mut points: Vec<usize> = Vec::with_capacity(capacity);
        match &self.values.frame {
            None => {
                for start in (0..cell.points()).step_by(capacity) {
                    let count = capacity.min(cell.points() - start);
                    points.clear();
                    points.extend(start..start + count);
                    each(&Slab {
                        points: &points,
                        formed: &[],
                    })?;
                }
            }
            Some(frame) => {
                // The points, the formed functions of a slab and the gauge sums of one mesh point
                // they are formed from.
                let width = self.cell_width();
                let _held = self.grid.context.reserve(
                    product(&[capacity, 8])? + product(&[frame.count(), capacity + width, 16])?,
                )?;
                let mut formed: Vec<Complex<R>> = Vec::with_capacity(frame.count() * capacity);
                for j0 in (0..cell.cell_points()).step_by(width) {
                    frame.form(
                        j0,
                        width.min(cell.cell_points() - j0),
                        &mut points,
                        &mut formed,
                    )?;
                    each(&Slab {
                        points: &points,
                        formed: &formed,
                    })?;
                }
            }
        }
        Ok(())
    }

    /// The values of the function `function` at the points of `slab`.
    fn row<'s>(&'s self, slab: &Slab<'s, R>, function: usize) -> Row<'s, R> {
        let (formed, count) = (self.values.formed(), slab.points.len());
        if function < formed {
            Row::Formed(&slab.formed[function * count..][..count])
        } else {
            Row::Held(self.values.own[function - formed].as_slice(), slab.points)
        }
    }

    /// The Fourier transform of `phi_l^* phi_r` on the grid in `out` (not yet scaled).
    fn transform_pair(
        &self,
        fft: &mut Fft3<R>,
        l: usize,
        r: usize,
        out: &mut [Complex<R>],
    ) -> Result<()> {
        let (left, right) = (self.held(l)?, self.held(r)?);
        for ((o, a), b) in out.iter_mut().zip(left).zip(right) {
            *o = a.conj() * b;
        }
        fft.transform(out, false)
    }

    /// The lattice sums of the pair `ab` of every channel, `[c * cells + u]`.
    fn pair_sums(&self, ab: usize) -> Vec<Complex<R>> {
        let (n2, cells) = (self.n * self.n, self.grid.cell.cells);
        let mut out = Vec::with_capacity(self.grid.channels * cells);
        for c in 0..self.grid.channels {
            for u in 0..cells {
                out.push(self.charges.sums[(c * cells + u) * n2 + ab]);
            }
        }
        out
    }

    /// The self-energy beyond the sphere of the charges `left` (the swapped pair) and `right`:
    /// `sum_{c,t} tail_c conj(Q^{left}_{cT}) Q^{right}_{cT}`.
    fn tail(&self, left: usize, right: usize) -> Complex<R> {
        let (n2, cells) = (self.n * self.n, self.grid.cell.cells);
        let mut sum = zero::<R>();
        for (c, tail) in self.grid.tails.iter().enumerate() {
            for t in 0..cells {
                let q = &self.charges.charges[(c * cells + t) * n2..][..n2];
                sum += q[left].conj() * q[right] * *tail;
            }
        }
        sum
    }

    /// `(pr|pr)` of each pair `(p, r)` of `pairs`, without the one-center remainder.
    pub(crate) fn diagonal(&self, pairs: &[(usize, usize)]) -> Result<Vec<Complex<R>>> {
        let (n, grid) = (self.n, &*self.grid);
        let points = grid.cell.points();
        let _work = grid.context.reserve(product(&[points, 16, 4])?)?;
        let mut fft = grid.fft();
        let mut left = vec![zero::<R>(); points];
        let mut right = vec![zero::<R>(); points];
        let (mut left_compact, mut right_compact) =
            (vec![zero::<R>(); points], vec![zero::<R>(); points]);
        let mut out = Vec::with_capacity(pairs.len());
        for &(p, r) in pairs {
            // The left density of (pr|pr) is the swapped pair (r, p).
            self.transform_pair(&mut fft, r, p, &mut left)?;
            self.transform_pair(&mut fft, p, r, &mut right)?;
            grid.compensation(&self.pair_sums(r * n + p), &mut left_compact);
            grid.compensation(&self.pair_sums(p * n + r), &mut right_compact);
            let mut sum = zero::<R>();
            for g in 0..points {
                if grid.silent(g) {
                    continue;
                }
                let (k, outside) = (grid.kernel.as_slice()[g], grid.outside.as_slice()[g]);
                let s = grid.scale.as_slice()[g];
                let (l, lc) = (left[g] * s + left_compact[g], left_compact[g]);
                let (rr, rc) = (right[g] * s + right_compact[g], right_compact[g]);
                sum += l.conj() * rr * k - lc.conj() * rc * outside;
            }
            out.push(sum / R::constant(grid.cell.volume) + self.tail(r * n + p, p * n + r));
        }
        Ok(out)
    }

    /// `(pr|qs)` for every `(q, s)`, `[q * n + s]`, of the pivot pair `(p, r)`, without the
    /// one-center remainder.
    pub(crate) fn column(&self, p: usize, r: usize) -> Result<Vec<Complex<R>>> {
        let (n, grid) = (self.n, &*self.grid);
        let (points, cells) = (grid.cell.points(), grid.cell.cells);
        if p >= n || r >= n {
            return Err(invalid("a Coulomb pivot is out of range"));
        }
        let swapped = r * n + p;
        let _work = grid.context.reserve(product(&[points, 16, 2])?)?;
        let mut work = vec![zero::<R>(); points];
        let mut compact = vec![zero::<R>(); points];
        // The left density rho_{rp} and the weights W and U.
        let mut fft = grid.fft();
        self.transform_pair(&mut fft, r, p, &mut work)?;
        grid.compensation(&self.pair_sums(swapped), &mut compact);
        for g in 0..points {
            if grid.silent(g) {
                work[g] = zero::<R>();
                compact[g] = zero::<R>();
                continue;
            }
            let (k, outside) = (grid.kernel.as_slice()[g], grid.outside.as_slice()[g]);
            let s = grid.scale.as_slice()[g];
            let lc = compact[g];
            let l = work[g] * s + lc;
            work[g] = l.conj() * k * s;
            compact[g] = l.conj() * k - lc.conj() * outside;
        }
        fft.transform(&mut work, false)?;
        drop(fft);
        let z = grid.collect(&compact);
        let mut out = self.overlaps(&[&work])?.remove(0);
        // The compensation charges, and the 1/V of the Fourier sum.
        let n2 = n * n;
        for (cu, weight) in z.iter().enumerate() {
            let row = &self.charges.sums[cu * n2..][..n2];
            for (o, s) in out.iter_mut().zip(row) {
                *o += weight * s;
            }
        }
        let scale = R::ONE / R::constant(grid.cell.volume);
        for o in out.iter_mut() {
            *o *= scale;
        }
        for (c, tail) in grid.tails.iter().enumerate() {
            for t in 0..cells {
                let q = &self.charges.charges[(c * cells + t) * n2..][..n2];
                let left = q[swapped].conj() * *tail;
                for (o, right) in out.iter_mut().zip(q) {
                    *o += left * right;
                }
            }
        }
        Ok(out)
    }

    /// The functions `functions` on the points of `slab` as planes `[re, im]` of a
    /// `functions.len() x count` column-major matrix (function fastest), with the imaginary part
    /// negated for the conjugate.
    fn block(
        &self,
        slab: &Slab<'_, R>,
        functions: std::ops::Range<usize>,
        conjugate: bool,
        planes: &mut [Vec<R>; 2],
    ) {
        let n = functions.len();
        let sign = if conjugate { -R::ONE } else { R::ONE };
        for (q, function) in functions.enumerate() {
            let row = self.row(slab, function);
            for x in 0..slab.points.len() {
                let v = row.at(x);
                planes[0][q + n * x] = v.re;
                planes[1][q + n * x] = sign * v.im;
            }
        }
    }

    /// The functions `functions` times `weight` on the points of `slab` as planes `[re, im]` of a
    /// `count x functions.len()` column-major matrix (point fastest).
    fn weighted(
        &self,
        slab: &Slab<'_, R>,
        functions: std::ops::Range<usize>,
        weight: &[Complex<R>],
        planes: &mut [Vec<R>; 2],
    ) {
        let count = slab.points.len();
        for (q, function) in functions.enumerate() {
            let row = self.row(slab, function);
            for (x, point) in slab.points.iter().enumerate() {
                let t = weight[*point] * row.at(x);
                planes[0][x + count * q] = t.re;
                planes[1][x + count * q] = t.im;
            }
        }
    }

    /// `M[q * n + s] = sum_x phi_q^*(x) weight(x) phi_s(x)` over the grid, for each of `weights`
    /// in one sweep (the functions of a slab are packed once for all of them).
    fn overlaps(&self, weights: &[&[Complex<R>]]) -> Result<Vec<Vec<Complex<R>>>> {
        let n = self.n;
        let capacity = self.sweep_capacity();
        let _work = self.grid.context.reserve(
            product(&[n, capacity, 8, 4])? + product(&[n, n, 8, 2 * weights.len().max(1)])?,
        )?;
        let mut planes: Vec<[Vec<R>; 2]> = weights
            .iter()
            .map(|_| [vec![R::ZERO; n * n], vec![R::ZERO; n * n]])
            .collect();
        let mut left = [vec![R::ZERO; n * capacity], vec![R::ZERO; n * capacity]];
        let mut right = [vec![R::ZERO; capacity * n], vec![R::ZERO; capacity * n]];
        self.sweep(|slab| {
            let count = slab.points.len();
            self.block(slab, 0..n, true, &mut left);
            for (weight, planes) in weights.iter().zip(planes.iter_mut()) {
                self.weighted(slab, 0..n, weight, &mut right);
                // Re M += Ar Tr - Ai Ti, Im M += Ar Ti + Ai Tr.
                for (plane, l, t, alpha) in [
                    (0, 0, 0, R::ONE),
                    (0, 1, 1, -R::ONE),
                    (1, 0, 1, R::ONE),
                    (1, 1, 0, R::ONE),
                ] {
                    multiply(
                        MatrixRef {
                            values: &left[l],
                            rows: n,
                            columns: count,
                            leading: n,
                        },
                        MatrixRef {
                            values: &right[t],
                            rows: count,
                            columns: n,
                            leading: count,
                        },
                        MatrixMut {
                            values: &mut planes[plane],
                            rows: n,
                            columns: n,
                            leading: n,
                        },
                        alpha,
                        R::ONE,
                    )?;
                }
            }
            Ok(())
        })?;
        Ok(planes
            .iter()
            .map(|planes| {
                let mut out = vec![zero::<R>(); n * n];
                for q in 0..n {
                    for s in 0..n {
                        out[q * n + s] = Complex::new(planes[0][q + n * s], planes[1][q + n * s]);
                    }
                }
                out
            })
            .collect())
    }

    /// The entries of [`Streamed::overlaps`] with one function among the first `base` and the
    /// other after them (`q < base <= s` and `s < base <= q`), the others zero: the products of
    /// the shared functions with the set's own, `2 base (n - base)` entries, not `n^2`; for each
    /// of `weights` in one sweep.
    fn cross_overlaps(&self, weights: &[&[Complex<R>]]) -> Result<Vec<Vec<Complex<R>>>> {
        let (n, base) = (self.n, self.base);
        let moving = n - base;
        let capacity = self.sweep_capacity();
        let _work = self.grid.context.reserve(
            product(&[n, capacity, 8, 4])? + product(&[base, moving, 8, 4 * weights.len().max(1)])?,
        )?;
        // `shared_by_own[q + base * s]` and `own_by_shared[j + moving * p]`, real and imaginary,
        // for each weight.
        let mut sums: Vec<([Vec<R>; 2], [Vec<R>; 2])> = weights
            .iter()
            .map(|_| {
                (
                    [vec![R::ZERO; base * moving], vec![R::ZERO; base * moving]],
                    [vec![R::ZERO; moving * base], vec![R::ZERO; moving * base]],
                )
            })
            .collect();
        let mut left_shared = [
            vec![R::ZERO; base * capacity],
            vec![R::ZERO; base * capacity],
        ];
        let mut left_own = [
            vec![R::ZERO; moving * capacity],
            vec![R::ZERO; moving * capacity],
        ];
        let mut right_shared = [
            vec![R::ZERO; capacity * base],
            vec![R::ZERO; capacity * base],
        ];
        let mut right_own = [
            vec![R::ZERO; capacity * moving],
            vec![R::ZERO; capacity * moving],
        ];
        self.sweep(|slab| {
            let count = slab.points.len();
            self.block(slab, 0..base, true, &mut left_shared);
            self.block(slab, base..n, true, &mut left_own);
            for (weight, (shared_by_own, own_by_shared)) in weights.iter().zip(sums.iter_mut()) {
                self.weighted(slab, 0..base, weight, &mut right_shared);
                self.weighted(slab, base..n, weight, &mut right_own);
                accumulate(
                    &left_shared,
                    &right_own,
                    shared_by_own,
                    [base, count, moving],
                )?;
                accumulate(
                    &left_own,
                    &right_shared,
                    own_by_shared,
                    [moving, count, base],
                )?;
            }
            Ok(())
        })?;
        Ok(sums
            .iter()
            .map(|(shared_by_own, own_by_shared)| {
                let mut out = vec![zero::<R>(); n * n];
                for q in 0..base {
                    for j in 0..moving {
                        out[q * n + base + j] = Complex::new(
                            shared_by_own[0][q + base * j],
                            shared_by_own[1][q + base * j],
                        );
                        out[(base + j) * n + q] = Complex::new(
                            own_by_shared[0][j + moving * q],
                            own_by_shared[1][j + moving * q],
                        );
                    }
                }
                out
            })
            .collect())
    }

    /// `d(x) = sum_rs w[r * n + s] phi_r^*(x) phi_s(x)` over the first `used` functions (`r`, `s`
    /// below `used`; the other weights are not read) on the grid, for each of `weights` into the
    /// matching buffer of `outs`, in one sweep.
    fn density(
        &self,
        weights: &[&[Complex<R>]],
        used: usize,
        outs: &mut [&mut [Complex<R>]],
    ) -> Result<()> {
        let n = self.n;
        let capacity = self.sweep_capacity();
        let _work = self.grid.context.reserve(
            product(&[used, capacity, 8, 4])?
                + product(&[used, used, 8, 2 * weights.len().max(1)])?,
        )?;
        // W[r, s] column-major, and whether it has an imaginary part at all.
        let planes: Vec<([Vec<R>; 2], bool)> = weights
            .iter()
            .map(|w| {
                let mut planes = [vec![R::ZERO; used * used], vec![R::ZERO; used * used]];
                for r in 0..used {
                    for s in 0..used {
                        planes[0][r + used * s] = w[r * n + s].re;
                        planes[1][r + used * s] = w[r * n + s].im;
                    }
                }
                let complex = planes[1].iter().any(|v| *v != R::ZERO);
                (planes, complex)
            })
            .collect();
        let mut functions = [
            vec![R::ZERO; used * capacity],
            vec![R::ZERO; used * capacity],
        ];
        let mut product_planes = [
            vec![R::ZERO; used * capacity],
            vec![R::ZERO; used * capacity],
        ];
        self.sweep(|slab| {
            let count = slab.points.len();
            self.block(slab, 0..used, false, &mut functions);
            for ((weights, complex), out) in planes.iter().zip(outs.iter_mut()) {
                // E = W Phi: Re E = Wr Pr - Wi Pi, Im E = Wr Pi + Wi Pr.
                let mut steps = vec![(0, 0, 0, R::ONE, R::ZERO), (1, 0, 1, R::ONE, R::ZERO)];
                if *complex {
                    steps.extend([(0, 1, 1, -R::ONE, R::ONE), (1, 1, 0, R::ONE, R::ONE)]);
                }
                for (plane, w_plane, f_plane, alpha, beta) in steps {
                    multiply(
                        MatrixRef {
                            values: &weights[w_plane],
                            rows: used,
                            columns: used,
                            leading: used,
                        },
                        MatrixRef {
                            values: &functions[f_plane],
                            rows: used,
                            columns: count,
                            leading: used,
                        },
                        MatrixMut {
                            values: &mut product_planes[plane],
                            rows: used,
                            columns: count,
                            leading: used,
                        },
                        alpha,
                        beta,
                    )?;
                }
                for x in 0..count {
                    let mut sum = zero::<R>();
                    for r in 0..used {
                        let phi =
                            Complex::new(functions[0][r + used * x], functions[1][r + used * x]);
                        sum += phi.conj()
                            * Complex::new(
                                product_planes[0][r + used * x],
                                product_planes[1][r + used * x],
                            );
                    }
                    out[slab.points[x]] = sum;
                }
            }
            Ok(())
        })
    }

    /// The smooth part of the right density `D(G) = sum_rs w_rs rho_rs(G)` in `work` and its
    /// compensation part in `compact`.
    fn contracted_density(
        &self,
        fft: &mut Fft3<R>,
        w: &[Complex<R>],
        work: &mut [Complex<R>],
        compact: &mut [Complex<R>],
    ) -> Result<()> {
        self.density(&[w], self.base, &mut [&mut *work])?;
        self.transformed_density(fft, w, work, compact)
    }

    /// [`Streamed::contracted_density`] from the density on the grid already in `work`: its
    /// transform, its compensation part in `compact`, and the scale.
    fn transformed_density(
        &self,
        fft: &mut Fft3<R>,
        w: &[Complex<R>],
        work: &mut [Complex<R>],
        compact: &mut [Complex<R>],
    ) -> Result<()> {
        let (n2, cells) = (self.n * self.n, self.grid.cell.cells);
        fft.transform(work, false)?;
        let mut sums = vec![zero::<R>(); self.grid.channels * cells];
        for (cu, slot) in sums.iter_mut().enumerate() {
            let row = &self.charges.sums[cu * n2..][..n2];
            *slot = self.pairs_of_base().map(|rs| w[rs] * row[rs]).sum();
        }
        self.grid.compensation(&sums, compact);
        for (d, s) in work.iter_mut().zip(self.grid.scale.as_slice()) {
            *d *= s;
        }
        Ok(())
    }

    /// The potential of the density `sum_rs w[r * n + s] rho_rs` of the first `base` functions: with
    /// `Y = K D`, `Yc = outside Dc` and `T = s conj(Y)`, `F[T]` on the grid, the lattice sums
    /// `Z_{cu} = sum_{G in u} g_c(G) conj(Y - Yc)(G)` of its compensation part and the charges
    /// `sum_rs w[r * n + s] Q^{cT}_{rs}` of the density.
    pub(crate) fn potential(&self, w: &[Complex<R>]) -> Result<Potential<R>> {
        Ok(self.potentials_of(&[w])?.remove(0))
    }

    /// The potentials of the densities of `weights` ([`Streamed::potential`]), held together: a
    /// pass over several sets of functions reads each of them once per set. The densities of all
    /// of them are formed in one sweep of the grid.
    pub(crate) fn potentials(&self, weights: &[Vec<Complex<R>>]) -> Result<Vec<Potential<R>>> {
        let weights: Vec<&[Complex<R>]> = weights.iter().map(Vec::as_slice).collect();
        self.potentials_of(&weights)
    }

    fn potentials_of(&self, weights: &[&[Complex<R>]]) -> Result<Vec<Potential<R>>> {
        let (n2, grid) = (self.n * self.n, &*self.grid);
        let (points, cells) = (grid.cell.points(), grid.cell.cells);
        if weights.iter().any(|w| w.len() != n2) {
            return Err(invalid(
                "a contracted density needs one weight per pair of the set's functions",
            ));
        }
        let _work = grid.context.reserve(product(&[points, 16, 2])?)?;
        let mut transforms = weights
            .iter()
            .map(|_| grid.context.allocate::<Complex<R>>(points))
            .collect::<Result<Vec<_>>>()?;
        {
            let mut outs: Vec<&mut [Complex<R>]> =
                transforms.iter_mut().map(|t| t.as_mut_slice()).collect();
            self.density(weights, self.base, &mut outs)?;
        }
        let mut compact = vec![zero::<R>(); points];
        let mut potential = vec![zero::<R>(); points];
        let mut out = Vec::with_capacity(weights.len());
        for (w, mut transform) in weights.iter().zip(transforms) {
            let work = transform.as_mut_slice();
            let mut fft = grid.fft();
            self.transformed_density(&mut fft, w, work, &mut compact)?;
            // Y - Yc and T.
            for g in 0..points {
                if grid.silent(g) {
                    work[g] = zero::<R>();
                    potential[g] = zero::<R>();
                    continue;
                }
                let (k, outside) = (grid.kernel.as_slice()[g], grid.outside.as_slice()[g]);
                let y = (work[g] + compact[g]) * k;
                potential[g] = (y - compact[g] * outside).conj();
                work[g] = grid.scale.as_slice()[g] * y.conj();
            }
            fft.transform(work, false)?;
            drop(fft);
            let z = grid.collect(&potential);
            let mut charge = Vec::with_capacity(grid.channels * cells);
            for c in 0..grid.channels {
                for t in 0..cells {
                    let q = &self.charges.charges[(c * cells + t) * n2..][..n2];
                    charge.push(self.pairs_of_base().map(|rs| w[rs] * q[rs]).sum());
                }
            }
            out.push(Potential {
                transform,
                z,
                charge,
            });
        }
        Ok(out)
    }

    /// The smooth, compensation and tail parts of the Coulomb rows `rows` (left pairs `p * n + q`)
    /// against the density whose potential is `potential`: `conj(M_T[q, p] + sum_{cu} S_{cu}^{qp}
    /// Z_{cu}) / V` with `matrix` the `M_T` of [`Streamed::matrices`] (the product of the set's
    /// functions with `F[T]`), plus the tail.
    fn smooth_rows(
        &self,
        potential: &Potential<R>,
        mut matrix: Vec<Complex<R>>,
        rows: &[usize],
    ) -> Vec<Complex<R>> {
        let (n, grid) = (self.n, &*self.grid);
        let (n2, cells) = (n * n, grid.cell.cells);
        for (cu, weight) in potential.z.iter().enumerate() {
            for (pair, slot) in matrix.iter_mut().enumerate() {
                *slot += weight * self.charges.sums[cu * n2 + pair];
            }
        }
        let scale = R::ONE / R::constant(grid.cell.volume);
        rows.iter()
            .map(|&pq| {
                let (p, q) = (pq / n, pq % n);
                let swapped = q * n + p;
                let mut value = matrix[q * n + p].conj() * scale;
                for (c, tail) in grid.tails.iter().enumerate() {
                    for t in 0..cells {
                        let charges = self.pair_charges_at(c, t, swapped);
                        value += charges.conj() * *tail * potential.charge[c * cells + t];
                    }
                }
                value
            })
            .collect()
    }

    /// The products of the set's functions with each of the potentials' `F[T]`, `M_T[q * n + s]`,
    /// in one sweep of the grid: the cross pairs only for a set that shares leading functions.
    fn matrices(&self, potentials: &[&Potential<R>]) -> Result<Vec<Vec<Complex<R>>>> {
        let transforms: Vec<&[Complex<R>]> =
            potentials.iter().map(|p| p.transform.as_slice()).collect();
        if self.base < self.n {
            self.cross_overlaps(&transforms)
        } else {
            self.overlaps(&transforms)
        }
    }

    /// `sum_rs w_f[r * n + s] (pq|rs)` for every left pair `rows` (`p * n + q`) and every weight
    /// set, `values[row * weights.len() + f]`: the smooth products, the compensation charges
    /// inside the grid's sphere, their self-energy beyond it and the one-center remainder
    /// ([`super::pairs::onsite_contracted`]); the potential of each density is formed in turn
    /// and dropped ([`Streamed::potential`], [`Streamed::smooth_rows`]).
    pub(crate) fn contracted(
        &self,
        setup: &Setup,
        rows: &[usize],
        weights: &[Vec<Complex<R>>],
    ) -> Result<Vec<Complex<R>>> {
        self.contracted_by(Some(setup), rows, weights, None)
    }

    /// [`Streamed::contracted`] with the potentials of the densities already formed
    /// ([`Streamed::potentials`], by this set or by one that shares its leading functions: the
    /// potential of a density is the first `base` functions' only), one for each weight set; the
    /// products with all of them take one sweep of the grid.
    pub(crate) fn contracted_with(
        &self,
        setup: &Setup,
        rows: &[usize],
        weights: &[Vec<Complex<R>>],
        potentials: &[Potential<R>],
    ) -> Result<Vec<Complex<R>>> {
        if potentials.len() != weights.len() {
            return Err(invalid(
                "a contracted Coulomb row needs the potential of every weight set",
            ));
        }
        self.contracted_by(Some(setup), rows, weights, Some(potentials))
    }

    /// [`Self::contracted_with`] without the one-center remainder (`onsite_contracted`): the
    /// smooth + compensation pair integral that [`Self::column`] computes.
    pub(crate) fn contracted_without_onsite(
        &self,
        rows: &[usize],
        weights: &[Vec<Complex<R>>],
        potentials: &[Potential<R>],
    ) -> Result<Vec<Complex<R>>> {
        if potentials.len() != weights.len() {
            return Err(invalid(
                "a contracted Coulomb row needs the potential of every weight set",
            ));
        }
        self.contracted_by(None, rows, weights, Some(potentials))
    }

    fn contracted_by(
        &self,
        setup: Option<&Setup>,
        rows: &[usize],
        weights: &[Vec<Complex<R>>],
        given: Option<&[Potential<R>]>,
    ) -> Result<Vec<Complex<R>>> {
        let (n, grid) = (self.n, &*self.grid);
        let n2 = n * n;
        if weights.is_empty() || weights.iter().any(|w| w.len() != n2) {
            return Err(invalid(
                "every weight set of a contracted Coulomb row needs one weight per right pair",
            ));
        }
        if rows.iter().any(|&pq| pq >= n2) {
            return Err(invalid("a left pair of the Coulomb rows is out of range"));
        }
        // A set that shares its leading functions has the overlaps of the cross pairs only.
        if self.base < n
            && rows
                .iter()
                .any(|&pq| (pq / n < self.base) == (pq % n < self.base))
        {
            return Err(invalid(
                "the rows of a set with shared functions pair one shared function with one of its own",
            ));
        }
        let forms = weights.len();
        let _values = grid.context.reserve(product(&[rows.len(), forms, 16])?)?;
        let mut values = vec![zero::<R>(); rows.len() * forms];
        let mut put = |f: usize, column: Vec<Complex<R>>| {
            for (row, value) in column.into_iter().enumerate() {
                values[row * forms + f] = value;
            }
        };
        match given {
            Some(potentials) => {
                let held: Vec<&Potential<R>> = potentials.iter().collect();
                let matrices = self.matrices(&held)?;
                for (f, (potential, matrix)) in potentials.iter().zip(matrices).enumerate() {
                    put(f, self.smooth_rows(potential, matrix, rows));
                }
            }
            None => {
                for (f, w) in weights.iter().enumerate() {
                    let potential = self.potential(w)?;
                    let matrix = self.matrices(&[&potential])?.remove(0);
                    put(f, self.smooth_rows(&potential, matrix, rows));
                }
            }
        }
        if let Some(setup) = setup {
            let tables = match grid.onsite.get() {
                Some(tables) => tables,
                None => {
                    let built = onsite_tables(&grid.context, setup, &self.charges)?;
                    grid.onsite.get_or_init(|| built)
                }
            };
            onsite_contracted(
                &grid.context,
                setup,
                &grid.cell,
                &self.charges,
                tables,
                rows,
                weights,
                &mut values,
            )?;
        }
        Ok(values)
    }

    /// The indices `r * n + s` of the pairs of the base functions, in order: the pairs a density's
    /// weights are about (the whole `n^2` of a set whose functions all carry the density).
    fn pairs_of_base(&self) -> impl Iterator<Item = usize> {
        let (n, base) = (self.n, self.base);
        (0..base).flat_map(move |r| (0..base).map(move |s| r * n + s))
    }

    fn pair_charges_at(&self, channel: usize, cell: usize, pair: usize) -> Complex<R> {
        let (n2, cells) = (self.n * self.n, self.grid.cell.cells);
        self.charges.charges[(channel * cells + cell) * n2 + pair]
    }

    /// The motion of the compensation shapes of every atom (all its copies moving together) in the
    /// Coulomb energy of each contracted density `rho_f = sum_pq w_f[p n + q] rho_pq`, at fixed
    /// charges: `out[atom][f][axis] = (1/V) sum_G conj(d c'_f(G)) [K(G) rho_f(G) - outside(G)
    /// c_f(G)]` with `c_f` the compensation part of `rho_f`, `c'_f` that of the left density
    /// `sum_pq w_f[p n + q] rho_qp` (the swapped pairs, as the left of `(pq|rs)` enters), and `d` the
    /// `-i G_axis` of the shapes of the atom (each carries `e^{-iG.R_atom}`). The self-energy beyond
    /// the sphere and the one-center remainder do not move with the shapes. For real symmetric
    /// weights the real part is `d/dR_axis 1/2 (rho_f|rho_f)` from the shapes alone.
    pub(crate) fn shape_motions(
        &self,
        setup: &Setup,
        weights: &[Vec<Complex<R>>],
    ) -> Result<Vec<Vec<[Complex<R>; 3]>>> {
        let (n, grid) = (self.n, &*self.grid);
        let (n2, points, cells, channels) =
            (n * n, grid.cell.points(), grid.cell.cells, grid.channels);
        if weights.iter().any(|w| w.len() != n2) {
            return Err(invalid("a contracted density needs one weight per pair"));
        }
        let sites = setup.sites();
        let atoms = sites.atoms.len();
        let owner: Vec<usize> = sites.channels.iter().map(|&(a, _, _)| a).collect();
        let _work = grid.context.reserve(product(&[points, 16, 2])?)?;
        let mut out = vec![vec![[zero::<R>(); 3]; weights.len()]; atoms];
        let mut work = vec![zero::<R>(); points];
        let mut compact = vec![zero::<R>(); points];
        for (f, w) in weights.iter().enumerate() {
            let mut fft = grid.fft();
            self.contracted_density(&mut fft, w, &mut work, &mut compact)?;
            drop(fft);
            // The left density sum_pq w[pq] rho_qp has the swapped lattice sums.
            let mut left_sums = vec![zero::<R>(); channels * cells];
            for (cu, slot) in left_sums.iter_mut().enumerate() {
                let row = &self.charges.sums[cu * n2..][..n2];
                for p in 0..n {
                    for q in 0..n {
                        *slot += w[p * n + q] * row[q * n + p];
                    }
                }
            }
            for g in 0..points {
                if grid.silent(g) {
                    continue;
                }
                let (k, outside) = (grid.kernel.as_slice()[g], grid.outside.as_slice()[g]);
                let u = grid.cell_of.as_slice()[g] as usize;
                let mut moving = vec![zero::<R>(); atoms];
                for c in 0..channels {
                    moving[owner[c]] +=
                        grid.shape.as_slice()[c * points + g] * left_sums[c * cells + u];
                }
                let partner = work[g] + compact[g];
                let partner = partner * k - compact[g] * outside;
                let v = &grid.cell.vector::<R>(grid.cell.frequencies(g));
                for (atom, m) in moving.iter().enumerate() {
                    for axis in 0..3 {
                        // d/dR e^{-iG.R} = -i G e^{-iG.R}.
                        let slope = Complex::new(R::ZERO, -v[axis]) * m;
                        out[atom][f][axis] += slope.conj() * partner;
                    }
                }
            }
        }
        let scale = R::ONE / R::constant(grid.cell.volume);
        for atom in &mut out {
            for form in atom.iter_mut() {
                for v in form.iter_mut() {
                    *v *= scale;
                }
            }
        }
        Ok(out)
    }

    /// Explicit strain derivatives of the grid energy of each contracted density `rho_f` (at fixed
    /// node values and fixed charges), for `1/2 (rho_f|rho_f)`:
    /// - `jacobian`: `delta_ab / (2 V) sum_G [K |rho_s|^2 - (K - outside) |c|^2]`;
    /// - `kernel`: `1/(2 V) sum_{G>0} (2 G_a G_b / G^2) [K |rho_s + c|^2 - outside |c|^2]`;
    /// - `shapes`: `1/V sum_G Re[(-G_a d_b c')^* (K (rho_s + c) - outside c)]`.
    pub(crate) fn grid_strain(
        &self,
        setup: &Setup,
        weights: &[Vec<Complex<R>>],
    ) -> Result<Vec<GridStrain<R>>> {
        let (n, grid) = (self.n, &*self.grid);
        let (n2, points, cells, channels) =
            (n * n, grid.cell.points(), grid.cell.cells, grid.channels);
        if weights.iter().any(|w| w.len() != n2) {
            return Err(invalid("a contracted density needs one weight per pair"));
        }
        let sites = setup.sites();
        let _work = grid.context.reserve(product(&[points, 16, 2])?)?;
        let mut out = Vec::with_capacity(weights.len());
        let mut work = vec![zero::<R>(); points];
        let mut compact = vec![zero::<R>(); points];
        let mut gradients: Vec<Complex<R>> = Vec::with_capacity(channels * 3 * BLOCK.min(points));
        let scale = R::ONE / R::constant(grid.cell.volume);
        for w in weights {
            let mut fft = grid.fft();
            self.contracted_density(&mut fft, w, &mut work, &mut compact)?;
            drop(fft);
            let mut left_sums = vec![zero::<R>(); channels * cells];
            for (cu, slot) in left_sums.iter_mut().enumerate() {
                let row = &self.charges.sums[cu * n2..][..n2];
                for p in 0..n {
                    for q in 0..n {
                        *slot += w[p * n + q] * row[q * n + p];
                    }
                }
            }
            let mut jac = R::ZERO;
            let mut kernel = [[R::ZERO; 3]; 3];
            let mut shapes = [[zero::<R>(); 3]; 3];
            for start in (0..points).step_by(BLOCK) {
                let count = BLOCK.min(points - start);
                let mut vectors = Vec::with_capacity(count);
                for g in start..start + count {
                    vectors.push(grid.cell.vector::<R>(grid.cell.frequencies(g)));
                }
                if channels > 0 {
                    let wide: Vec<[f64; 3]> =
                        vectors.iter().map(|v| v.map(|x| x.report())).collect();
                    let mut table = vec![C64::default(); channels * 3 * count];
                    setup
                        .shapes()
                        .transform_gradients(&sites, &wide, &mut table, count)?;
                    gradients.clear();
                    gradients.extend(table.into_iter().map(rounded::<R>));
                }
                for (local, g) in (start..start + count).enumerate() {
                    if grid.silent(g) {
                        continue;
                    }
                    let (k, outside) = (grid.kernel.as_slice()[g], grid.outside.as_slice()[g]);
                    let (s, c) = (work[g], compact[g]);
                    let total = s + c;
                    jac += k * s.norm_sqr() - (k - outside) * c.norm_sqr();
                    let bare_k = k * total.norm_sqr() - outside * c.norm_sqr();
                    let v = vectors[local];
                    let g2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    if g2 > R::ZERO {
                        let inv_g2 = R::ONE / g2;
                        for a in 0..3 {
                            for b in 0..3 {
                                kernel[a][b] += (v[a] * v[b] * inv_g2) * bare_k;
                            }
                        }
                    }
                    let u = grid.cell_of.as_slice()[g] as usize;
                    let partner = total * k - c * outside;
                    for b in 0..3 {
                        let mut dc_b = zero::<R>();
                        for ch in 0..channels {
                            dc_b +=
                                gradients[(ch * 3 + b) * count + local] * left_sums[ch * cells + u];
                        }
                        for a in 0..3 {
                            shapes[a][b] += (dc_b * -v[a]).conj() * partner;
                        }
                    }
                }
            }
            let mut jacobian = [[R::ZERO; 3]; 3];
            for (a, row) in jacobian.iter_mut().enumerate() {
                row[a] = R::constant(0.5) * jac * scale;
            }
            for a in 0..3 {
                for b in 0..3 {
                    kernel[a][b] *= scale;
                    shapes[a][b] *= scale;
                }
            }
            out.push(GridStrain {
                jacobian,
                kernel,
                shapes,
            });
        }
        Ok(out)
    }
}

/// Explicit grid strain terms of one contracted density `1/2 (rho_f|rho_f)`.
pub(crate) struct GridStrain<R: PeriodicReal = f64> {
    pub jacobian: [[R; 3]; 3],
    pub kernel: [[R; 3]; 3],
    pub shapes: [[Complex<R>; 3]; 3],
}
