//! Pair densities `rho_pq = w_p^* w_q` of a fragment's functions on the supercell's reciprocal
//! grid, and the Coulomb integrals between them.
//!
//! In PAW the density of a pair is the smooth product on the grid plus the compensation charges,
//! one shape `g_c` per multipole channel `c = (atom, L, M)` of every atom copy `T` of the
//! supercell,
//!
//! ```text
//! rho_pq(G) = dv e^{-i G.r0} DFT[ w~_p^* w~_q ](G)  +  sum_{c,T} Q^{cT}_{pq} g_c(G) e^{-i G.T},
//! Q^{cT}_{pq} = sum_{ij} <w_p|p_iT> B_c[i,j] <p_jT|w_q>.
//! ```
//!
//! The lattice sum over `T` depends on `G` only through `G mod` the cell's reciprocal lattice, so
//! it is kept as a small table `S_c(u)` per pair (`u` the cell index of the frequencies of `G`).
//! Atomic units; `rho(G) = int rho(r) e^{-iG.r}`.
use super::{
    coulomb::{Cell, Kernel},
    functions::{axis_sources, shifted_coefficients, Functions},
};
use crate::{
    invalid,
    real::PeriodicReal,
    response::setup::Setup,
    screening::transitions::{rounded, Remainders},
    Crystal,
};
use mandacaru_math::{
    fft::Fft3, product, raised_tolerance, running_sum, storage::Precision, Buffer, Context, Result,
    C64,
};
use mandacaru_paw::{
    onecenter::Basis, onecenter::Projector as OneCenterProjector,
    onecenter_dataset::onsite_remainder_in,
};
use nalgebra::{DMatrix, Vector3};
use num_complex::Complex;
use std::f64::consts::PI;

/// The compensation shape `g_c` of every multipole channel `c` at the wave vectors `vectors`,
/// `[c * vectors.len() + v]`. The setup's shape tables are float64 geometry: they are read at the
/// wave vectors as they were rounded into `R` and each value is rounded once.
pub(crate) fn shape_table<R: PeriodicReal>(
    setup: &Setup,
    vectors: &[[R; 3]],
) -> Result<Vec<Complex<R>>> {
    let sites = setup.sites();
    let wide: Vec<[f64; 3]> = vectors.iter().map(|v| v.map(|x| x.report())).collect();
    let mut table = vec![C64::default(); sites.channels.len() * vectors.len()];
    setup
        .shapes()
        .transforms(&sites, &wide, &mut table, vectors.len())?;
    Ok(table.into_iter().map(rounded::<R>).collect())
}

/// One mode of a fragment: the position of its function in [`Functions::ids`] and its cell.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub at: usize,
    pub cell: [i64; 3],
}

/// Reciprocal-grid blocks the lattice sums and the contractions are evaluated in.
const BLOCK: usize = 4096;

pub struct Pairs<R: PeriodicReal = f64> {
    pub n: usize,
    pub points: usize,
    /// `smooth[(p * n + q) * points + g]`: the transform of the smooth product on the supercell.
    pub smooth: Buffer<Complex<R>>,
    /// `charges[(c * cells + t) * n * n + p * n + q]`: `Q^{cT}_{pq}`.
    pub charges: Vec<Complex<R>>,
    /// `sums[(c * cells + u) * n * n + p * n + q]`: `sum_T Q^{cT}_{pq} e^{-2 pi i u.T / size}`.
    pub sums: Vec<Complex<R>>,
    /// `coefficients[((p * components + comp) * cells + t) * P + j]`: `<p_{jT}|w_{p,comp}>`.
    pub coefficients: Vec<Complex<R>>,
    pub channels: usize,
    pub projectors: usize,
    pub cells: usize,
    pub components: usize,
}

impl<R: PeriodicReal> Pairs<R> {
    /// `<p_{proj, cell_idx}|w_{mode, comp}>`.
    #[inline]
    pub fn coeff(&self, mode: usize, comp: usize, cell_idx: usize, proj: usize) -> Complex<R> {
        self.coefficients
            [((mode * self.components + comp) * self.cells + cell_idx) * self.projectors + proj]
    }

    /// The pair densities of `modes` (of `functions`), with the charges of every channel.
    pub(crate) fn new(
        crystal: &Crystal<R>,
        setup: &Setup,
        cell: &Cell,
        functions: &Functions<R>,
        modes: &[Mode],
    ) -> Result<Self> {
        let ctx = &crystal.context;
        let n = modes.len();
        let points = cell.points();
        let p = crystal.p;
        let channels = crystal.channels;
        if n == 0 || modes.iter().any(|m| m.at >= functions.ids.len()) {
            return Err(invalid("a fragment needs functions of the channel"));
        }
        let smooth = ctx.allocate::<Complex<R>>(product(&[n, n, points])?)?;
        let mut pairs = Self {
            n,
            points,
            smooth,
            charges: Vec::new(),
            sums: Vec::new(),
            coefficients: Vec::new(),
            channels,
            projectors: p,
            cells: cell.cells,
            components: functions.components,
        };
        let _scratch = ctx.reserve(product(&[channels.max(1), cell.cells, n * n, 16, 2])?)?;
        // The projector coefficients of every mode, moved to its cell.
        for mode in modes {
            pairs
                .coefficients
                .extend(shifted_coefficients(functions, cell, mode.at, mode.cell));
        }
        pairs.fill_smooth(ctx, cell, functions, modes)?;
        pairs.fill_charges(crystal, setup, cell)?;
        Ok(pairs)
    }

    /// The projector coefficients and compensation charges of `modes` without their smooth
    /// products: `smooth` is empty. The streamed columns ([`super::streamed`]) hold the functions
    /// themselves and form each pair density's transform when a column asks for it; of this
    /// value they read only `charges`, `sums` and `coefficients`.
    pub(crate) fn charges_only(
        crystal: &Crystal<R>,
        setup: &Setup,
        cell: &Cell,
        functions: &Functions<R>,
        modes: &[Mode],
    ) -> Result<Self> {
        let ctx = &crystal.context;
        let n = modes.len();
        if n == 0 || modes.iter().any(|m| m.at >= functions.ids.len()) {
            return Err(invalid("a fragment needs functions of the channel"));
        }
        let mut pairs = Self {
            n,
            points: cell.points(),
            smooth: ctx.allocate::<Complex<R>>(0)?,
            charges: Vec::new(),
            sums: Vec::new(),
            coefficients: Vec::new(),
            channels: crystal.channels,
            projectors: crystal.p,
            cells: cell.cells,
            components: functions.components,
        };
        let _scratch = ctx.reserve(product(&[
            crystal.channels.max(1),
            cell.cells,
            n * n,
            16,
            2,
        ])?)?;
        for mode in modes {
            pairs
                .coefficients
                .extend(shifted_coefficients(functions, cell, mode.at, mode.cell));
        }
        pairs.fill_charges(crystal, setup, cell)?;
        Ok(pairs)
    }

    fn fill_smooth(
        &mut self,
        ctx: &Context,
        cell: &Cell,
        functions: &Functions<R>,
        modes: &[Mode],
    ) -> Result<()> {
        let n = self.n;
        let total = cell.total;
        let points = self.points;
        let mut fft = Fft3::<R>::new(ctx, cell.total)?;
        let mut work = ctx.allocate::<Complex<R>>(points)?;
        // dv e^{-i G.r0} per grid index.
        let mut scale = ctx.allocate::<Complex<R>>(points)?;
        let (origin, dv) = (cell.origin.map(R::constant), R::constant(cell.dv));
        for (g, slot) in scale.as_mut_slice().iter_mut().enumerate() {
            let v = cell.wavevector::<R>(g);
            let angle = -(v[0] * origin[0] + v[1] * origin[1] + v[2] * origin[2]);
            *slot = Complex::new(dv * angle.cos(), dv * angle.sin());
        }
        let sources: Vec<[Vec<usize>; 3]> =
            modes.iter().map(|m| axis_sources(cell, m.cell)).collect();
        for p in 0..n {
            for q in 0..n {
                let (sp, sq) = (&sources[p], &sources[q]);
                let out = work.as_mut_slice();
                out.fill(Complex::new(R::ZERO, R::ZERO));
                for comp in 0..self.components {
                    let offset = comp * points;
                    let left = &functions.values[modes[p].at].as_slice()[offset..offset + points];
                    let right = &functions.values[modes[q].at].as_slice()[offset..offset + points];
                    for x0 in 0..total[0] {
                        for x1 in 0..total[1] {
                            let row = (x0 * total[1] + x1) * total[2];
                            let bp = (sp[0][x0] * total[1] + sp[1][x1]) * total[2];
                            let bq = (sq[0][x0] * total[1] + sq[1][x1]) * total[2];
                            for x2 in 0..total[2] {
                                out[row + x2] +=
                                    left[bp + sp[2][x2]].conj() * right[bq + sq[2][x2]];
                            }
                        }
                    }
                }
                fft.transform(out, false)?;
                let target = &mut self.smooth.as_mut_slice()[(p * n + q) * points..][..points];
                for ((t, f), s) in target.iter_mut().zip(out.iter()).zip(scale.as_slice()) {
                    *t = f * s;
                }
            }
        }
        Ok(())
    }

    fn fill_charges(&mut self, crystal: &Crystal<R>, setup: &Setup, cell: &Cell) -> Result<()> {
        let (n, cells, p, channels, components) = (
            self.n,
            self.cells,
            self.projectors,
            self.channels,
            self.components,
        );
        let owners = setup.projector_atoms();
        let sites = setup.sites();
        let zero = Complex::new(R::ZERO, R::ZERO);
        self.charges = vec![zero; channels * cells * n * n];
        self.sums = vec![zero; channels * cells * n * n];
        for (c, &(atom, l, m)) in sites.channels.iter().enumerate() {
            let own: Vec<usize> = (0..p).filter(|j| owners[*j] == atom).collect();
            // The moment blocks of the channels `+-M` of one real density are related by
            // `B_{L,-M} = (-1)^M B_{LM}^+`; the radial quadrature that built them keeps that to
            // 1e-4 only, which would give a real pair density a small imaginary Coulomb energy.
            // The block is projected onto the relation (a channel without its mirror is kept).
            let mirror = sites
                .channels
                .iter()
                .position(|&(a, ll, mm)| a == atom && ll == l && mm == -m);
            let sign = if m % 2 == 0 { R::ONE } else { -R::ONE };
            let half = R::constant(0.5);
            let raw = |k: usize, i: usize, j: usize| crystal.blocks.as_slice()[(k * p + i) * p + j];
            let block = |i: usize, j: usize| match mirror {
                Some(k) => (raw(c, i, j) + raw(k, j, i).conj().scale(sign)).scale(half),
                None => raw(c, i, j),
            };
            for t in 0..cells {
                for a in 0..n {
                    for b in 0..n {
                        let mut sum = zero;
                        for comp in 0..components {
                            for &i in &own {
                                let left = self.coeff(a, comp, t, i).conj();
                                for &j in &own {
                                    sum += left * block(i, j) * self.coeff(b, comp, t, j);
                                }
                            }
                        }
                        self.charges[((c * cells) + t) * n * n + a * n + b] = sum;
                    }
                }
            }
        }
        let vectors: Vec<[i64; 3]> = (0..cells).map(|t| cell.cell_vector(t)).collect();
        for c in 0..channels {
            for u in 0..cells {
                let uv = vectors[u];
                for (t, tv) in vectors.iter().enumerate() {
                    let angle = R::constant(-2.)
                        * R::constant(PI)
                        * running_sum((0..3).map(|a| {
                            R::constant((uv[a] * tv[a]) as f64) / R::constant(cell.size[a] as f64)
                        }));
                    let phase = Complex::new(angle.cos(), angle.sin());
                    for ab in 0..n * n {
                        self.sums[(c * cells + u) * n * n + ab] +=
                            phase * self.charges[(c * cells + t) * n * n + ab];
                    }
                }
            }
        }
        Ok(())
    }

    /// `(<w_p|S|w_q>, rho_pq(G = 0))` of the fragment's functions: the first from the smooth
    /// overlap on the grid plus the overlap correction `Delta S` of the projectors, the second
    /// from the zeroth Fourier component of the pair density, whose compensation charges carry
    /// the same overlap in their monopole. Both are the identity for orthonormal functions.
    pub(crate) fn norms(
        &self,
        setup: &Setup,
        cell: &Cell,
    ) -> Result<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
        let (n, points) = (self.n, self.points);
        let metric =
            self.corrected_overlap(setup, |a, b| self.smooth.as_slice()[(a * n + b) * points]);
        let mut origin = vec![Complex::new(R::ZERO, R::ZERO); n * n];
        self.compact(setup, cell, &[0], &mut origin)?;
        let charge = DMatrix::from_fn(n, n, |a, b| {
            self.smooth.as_slice()[(a * n + b) * self.points] + origin[a * n + b]
        });
        Ok((metric, charge))
    }

    /// `<w_a|S|w_b>` from the smooth overlap `smooth_overlap(a, b)` on the grid (the pair density's
    /// zeroth component) plus the overlap correction `Delta S` of the projectors.
    pub(crate) fn corrected_overlap(
        &self,
        setup: &Setup,
        smooth_overlap: impl Fn(usize, usize) -> Complex<R>,
    ) -> DMatrix<Complex<R>> {
        let (n, cells, p, components) = (self.n, self.cells, self.projectors, self.components);
        let correction = setup.overlap_correction().map(rounded::<R>);
        let mut metric = DMatrix::<Complex<R>>::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                let mut sum = smooth_overlap(a, b);
                for comp in 0..components {
                    for t in 0..cells {
                        for i in 0..p {
                            let left = self.coeff(a, comp, t, i).conj();
                            for j in 0..p {
                                sum += left * correction[(i, j)] * self.coeff(b, comp, t, j);
                            }
                        }
                    }
                }
                metric[(a, b)] = sum;
            }
        }
        metric
    }

    /// The compensation part of every pair at the supercell grid indices `indices`:
    /// `out[(p * n + q) * indices.len() + g]`.
    pub(crate) fn compact(
        &self,
        setup: &Setup,
        cell: &Cell,
        indices: &[usize],
        out: &mut [Complex<R>],
    ) -> Result<()> {
        let mut vectors = Vec::with_capacity(indices.len());
        let mut cells = Vec::with_capacity(indices.len());
        let mut nyquist = Vec::with_capacity(indices.len());
        for &g in indices {
            let m = cell.frequencies(g);
            vectors.push(cell.vector::<R>(m));
            cells.push(cell.cell_of(m));
            nyquist.push(cell.at_nyquist(m));
        }
        self.compact_at(setup, &vectors, &cells, out)?;
        // A compact charge's Nyquist component is an alias of its transform, and the frequency
        // has no `-G` partner on the grid, so the charge of a real density would not stay real
        // there: it is left out (the Fourier sum of the compensation never reaches that far).
        let count = indices.len();
        for (g, flagged) in nyquist.iter().enumerate() {
            if *flagged {
                for ab in 0..self.n * self.n {
                    out[ab * count + g] = Complex::new(R::ZERO, R::ZERO);
                }
            }
        }
        Ok(())
    }

    /// The compensation part at the wave vectors `vectors`, whose frequencies' lattice sums are
    /// read at the cell indices `cells`.
    fn compact_at(
        &self,
        setup: &Setup,
        vectors: &[[R; 3]],
        cells: &[usize],
        out: &mut [Complex<R>],
    ) -> Result<()> {
        let n2 = self.n * self.n;
        let count = vectors.len();
        if out.len() != n2 * count || cells.len() != count {
            return Err(invalid("the compensation block has the wrong size"));
        }
        out.fill(Complex::new(R::ZERO, R::ZERO));
        let shape = shape_table(setup, vectors)?;
        for c in 0..self.channels {
            for (g, &u) in cells.iter().enumerate() {
                let t = shape[c * count + g];
                let row = &self.sums[(c * self.cells + u) * n2..][..n2];
                for ab in 0..n2 {
                    out[ab * count + g] += t * row[ab];
                }
            }
        }
        Ok(())
    }

    /// The complete pair densities at the supercell frequencies `m` (`Q = B_s m`, each below the
    /// grid's Nyquist): the smooth part read from the grid transform, the compensation charges
    /// and the augmentation remainder of every atom copy, `out[(p * n + q) * m.len() + g]`.
    pub(crate) fn at(
        &self,
        setup: &Setup,
        cell: &Cell,
        remainders: &Remainders<R>,
        m: &[[i64; 3]],
    ) -> Result<Vec<Complex<R>>> {
        let n2 = self.n * self.n;
        let count = m.len();
        let zero = Complex::new(R::ZERO, R::ZERO);
        let vectors: Vec<[R; 3]> = m.iter().map(|v| cell.vector::<R>(*v)).collect();
        let cells: Vec<usize> = m.iter().map(|v| cell.cell_of(*v)).collect();
        let mut out = vec![zero; n2 * count];
        self.compact_at(setup, &vectors, &cells, &mut out)?;
        for (g, v) in m.iter().enumerate() {
            if (0..3).any(|a| 2 * v[a].unsigned_abs() as usize >= cell.total[a]) {
                return Err(invalid(
                    "a screened vector reaches the supercell grid's Nyquist wave number",
                ));
            }
            let index = (0..3).fold(0usize, |acc, a| {
                acc * cell.total[a] + v[a].rem_euclid(cell.total[a] as i64) as usize
            });
            for ab in 0..n2 {
                out[ab * count + g] += self.smooth.as_slice()[ab * self.points + index];
            }
        }
        // The remainder of each atom copy: sum_T e^{-iK.T} sum_AB conj(c_p) c_q E_AB(K).
        let lattice = cell.lattice.map(R::constant);
        let translations: Vec<Vector3<R>> = (0..cell.cells)
            .map(|t| {
                let v = cell.cell_vector(t);
                lattice
                    * Vector3::new(
                        R::constant(v[0] as f64),
                        R::constant(v[1] as f64),
                        R::constant(v[2] as f64),
                    )
            })
            .collect();
        let p = self.projectors;
        for (columns, table) in remainders.tables(&vectors)? {
            let w = columns.len();
            for pp in 0..self.n {
                for qq in 0..self.n {
                    for (t, shift) in translations.iter().enumerate() {
                        let mut per_cell = vec![zero; count];
                        for (a, &i) in columns.iter().enumerate() {
                            let left = self.coefficients[(pp * self.cells + t) * p + i].conj();
                            for (b, &j) in columns.iter().enumerate() {
                                let pair = left * self.coefficients[(qq * self.cells + t) * p + j];
                                if pair.norm_sqr() == R::ZERO {
                                    continue;
                                }
                                let row = &table[(a * w + b) * count..(a * w + b + 1) * count];
                                for (slot, e) in per_cell.iter_mut().zip(row) {
                                    *slot += pair * e;
                                }
                            }
                        }
                        for (g, slot) in per_cell.iter().enumerate() {
                            let k = vectors[g];
                            let angle = -(k[0] * shift[0] + k[1] * shift[1] + k[2] * shift[2]);
                            out[(pp * self.n + qq) * count + g] +=
                                slot * Complex::new(angle.cos(), angle.sin());
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Integrals `(n1, n1, n2, n2)` in chemists' order, `[((p * n1 + q) * n2 + r) * n2 + s]`.
pub struct Integrals<R: PeriodicReal = f64> {
    pub first: usize,
    pub second: usize,
    pub values: Vec<Complex<R>>,
}

/// `(pq|rs) = int int rho_pq(r) v(r - r') rho_rs(r')` between two sets of pair densities on the
/// same supercell: the `kernel` of the box on the grid, the compensation charges interacting
/// only inside the sphere the grid carries, and each charge's own self-energy beyond it. With
/// `grid_only` only the smooth products on the grid interact: no compensation charge, no
/// self-energy tail, no one-center remainder.
pub(crate) fn coulomb<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    cell: &Cell,
    kernel_of: Kernel,
    first: &Pairs<R>,
    second: &Pairs<R>,
    grid_only: bool,
) -> Result<Integrals<R>> {
    coulomb_rows(
        ctx,
        setup,
        cell,
        kernel_of,
        (first, second),
        (grid_only, true, None, false),
    )
}

/// [`coulomb`] for the left pairs `rows` only (`p * n1 + q`; `None`: every pair), in that order:
/// `values[(row * n2 + r) * n2 + s]`; with `diagonal`, only each row's own pair on the right
/// (`(pq|pq)`, `values[row]`; `first` and `second` the same pairs). Each integral is summed in the
/// same order as in [`coulomb`]: a row of the pair matrix (a Cholesky column) costs one pass over
/// the grid. Without `onsite` the one-center remainder is left out ([`onsite_factors`] holds it).
pub(crate) fn coulomb_rows<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    cell: &Cell,
    kernel_of: Kernel,
    (first, second): (&Pairs<R>, &Pairs<R>),
    (grid_only, onsite, rows, diagonal): (bool, bool, Option<&[usize]>, bool),
) -> Result<Integrals<R>> {
    let values = coulomb_engine(
        ctx,
        setup,
        cell,
        kernel_of,
        (first, second),
        (grid_only, onsite, rows),
        Right::Pairs { diagonal },
    )?;
    Ok(Integrals {
        first: first.n,
        second: second.n,
        values,
    })
}

/// What the left pairs of the Coulomb engine meet on the right.
#[derive(Clone, Copy)]
enum Right<'a, R: PeriodicReal> {
    /// Every right pair, or (`diagonal`) each row's own pair only.
    Pairs { diagonal: bool },
    /// The right pairs contracted with each weight set.
    Contracted(&'a [Vec<Complex<R>>]),
}

fn coulomb_engine<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    cell: &Cell,
    kernel_of: Kernel,
    (first, second): (&Pairs<R>, &Pairs<R>),
    (grid_only, with_onsite, rows): (bool, bool, Option<&[usize]>),
    right_side: Right<'_, R>,
) -> Result<Vec<Complex<R>>> {
    let (n1, n2) = (first.n, second.n);
    let diagonal = matches!(right_side, Right::Pairs { diagonal: true });
    let contracted = match right_side {
        Right::Contracted(weights) => Some(weights),
        Right::Pairs { .. } => None,
    };
    if diagonal && n1 != n2 {
        return Err(invalid(
            "the Coulomb diagonal pairs one set of pair densities with itself",
        ));
    }
    let all: Vec<usize>;
    let rows = match rows {
        Some(rows) => rows,
        None => {
            all = (0..n1 * n1).collect();
            &all
        }
    };
    if rows.iter().any(|&pq| pq >= n1 * n1) {
        return Err(invalid("a left pair of the Coulomb rows is out of range"));
    }
    let points = cell.points();
    if first.points != points || second.points != points {
        return Err(invalid("the pair densities belong to another supercell"));
    }
    let sphere2 = R::constant(cell.grid_sphere()).powi(2);
    let zero = Complex::new(R::ZERO, R::ZERO);
    // The sphere's surface belongs to the tail: the slack is the rounding of `g2`, not `1e-12`.
    let surface = sphere2 * (R::ONE - raised_tolerance::<R>(1e-12, 16));
    let (a, b) = (n1 * n1, n2 * n2);
    let block = BLOCK.min(points);
    let forms = contracted.map_or(0, |w| w.len());
    let _work = ctx.reserve(product(&[a + b + 2 * forms, block, 16, 3])?)?;
    let width = match contracted {
        Some(_) => forms,
        None if diagonal => 1,
        None => b,
    };
    let targets = |pq: usize| if diagonal { pq..pq + 1 } else { 0..b };
    let _values = ctx.reserve(product(&[rows.len(), width, 16])?)?;
    let mut values = vec![zero; rows.len() * width];
    let (mut left, mut left_compact) = (vec![zero; a * block], vec![zero; a * block]);
    let (mut right, mut right_compact) = (vec![zero; b * block], vec![zero; b * block]);
    let mut kernel = vec![R::ZERO; block];
    let mut outside = vec![R::ZERO; block];
    for start in (0..points).step_by(block) {
        let count = block.min(points - start);
        let indices: Vec<usize> = (start..start + count).collect();
        for (g, &index) in indices.iter().enumerate() {
            let v = cell.wavevector::<R>(index);
            let g2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            // A Nyquist plane carries no interaction: an even grid's `-N/2` has no `+N/2`
            // partner, so a real pair density's transform there is not conjugate symmetric
            // (the origin phase `e^{-iG.r0}` of the grid's first node is not even), and the
            // component is an alias of whatever lies beyond the grid. The sphere's own surface
            // belongs to the tail (the planes touch it).
            let plane = cell.at_nyquist(cell.frequencies(index));
            kernel[g] = if plane { R::ZERO } else { kernel_of.value(g2) };
            outside[g] = if g2 >= surface { kernel[g] } else { R::ZERO };
        }
        let assemble =
            |pairs: &Pairs<R>, full: &mut [Complex<R>], compact: &mut [Complex<R>]| -> Result<()> {
                let n2 = pairs.n * pairs.n;
                if grid_only {
                    compact[..n2 * count].fill(zero);
                } else {
                    pairs.compact(setup, cell, &indices, &mut compact[..n2 * count])?;
                }
                for ab in 0..n2 {
                    let smooth = &pairs.smooth.as_slice()[ab * points + start..][..count];
                    for g in 0..count {
                        full[ab * count + g] = smooth[g] + compact[ab * count + g];
                    }
                }
                Ok(())
            };
        assemble(first, &mut left, &mut left_compact)?;
        assemble(second, &mut right, &mut right_compact)?;
        if let Some(weights) = contracted {
            // The right density of each set, and its compensation part, at this block.
            let mut density = vec![zero; forms * count];
            let mut density_compact = vec![zero; forms * count];
            for (f, w) in weights.iter().enumerate() {
                let (d, dc) = (
                    &mut density[f * count..][..count],
                    &mut density_compact[f * count..][..count],
                );
                for (rs, weight) in w.iter().enumerate() {
                    if weight.norm_sqr() == R::ZERO {
                        continue;
                    }
                    let (rr, rc) = (
                        &right[rs * count..][..count],
                        &right_compact[rs * count..][..count],
                    );
                    for g in 0..count {
                        d[g] += weight * rr[g];
                        dc[g] += weight * rc[g];
                    }
                }
            }
            for (row, &pq) in rows.iter().enumerate() {
                let (p, q) = (pq / n1, pq % n1);
                let swapped = q * n1 + p;
                let l = &left[swapped * count..][..count];
                let lc = &left_compact[swapped * count..][..count];
                for f in 0..forms {
                    let (d, dc) = (
                        &density[f * count..][..count],
                        &density_compact[f * count..][..count],
                    );
                    let mut sum = zero;
                    for g in 0..count {
                        sum += l[g].conj() * d[g] * kernel[g] - lc[g].conj() * dc[g] * outside[g];
                    }
                    values[row * width + f] += sum;
                }
            }
            continue;
        }
        for (row, &pq) in rows.iter().enumerate() {
            {
                let (p, q) = (pq / n1, pq % n1);
                // The pair (pq) enters as the conjugate of (qp): the left density of (pq|rs).
                let swapped = q * n1 + p;
                let l = &left[swapped * count..][..count];
                let lc = &left_compact[swapped * count..][..count];
                let span = targets(pq);
                let offset = span.start;
                for r in span {
                    let rr = &right[r * count..][..count];
                    let rc = &right_compact[r * count..][..count];
                    let mut sum = zero;
                    for g in 0..count {
                        sum += l[g].conj() * rr[g] * kernel[g] - lc[g].conj() * rc[g] * outside[g];
                    }
                    values[row * width + r - offset] += sum;
                }
            }
        }
    }
    let scale = R::ONE / R::constant(cell.volume);
    for v in &mut values {
        *v = v.scale(scale);
    }
    if grid_only {
        return Ok(values);
    }
    // The self-energy of every compensation charge beyond the sphere, on its own site.
    let cutoff = cell.grid_sphere();
    let sites = setup.sites();
    for (c, &(atom, l, _)) in sites.channels.iter().enumerate() {
        let tail = R::constant(setup.shapes().tail(
            sites.atoms[atom].compensation_radius,
            l,
            cutoff,
        )?);
        for t in 0..cell.cells {
            let qa = &first.charges[(c * cell.cells + t) * a..][..a];
            let qb = &second.charges[(c * cell.cells + t) * b..][..b];
            // The left density enters as the conjugate of the swapped pair, as in the Fourier sum
            // (`conj(rho_qp)`): the complex harmonics `Y_LM` pair with their own conjugate, so a
            // channel's self-energy is `conj(Q^{qp}_c) Q^{rs}_c`, not `Q^{pq}_c Q^{rs}_c`.
            if let Some(weights) = contracted {
                let charge: Vec<Complex<R>> = weights
                    .iter()
                    .map(|w| w.iter().zip(qb).map(|(x, y)| x * y).sum())
                    .collect();
                for (row, &pq) in rows.iter().enumerate() {
                    let (p, q) = (pq / n1, pq % n1);
                    let left = qa[q * n1 + p].conj();
                    for (f, qw) in charge.iter().enumerate() {
                        values[row * width + f] += left.scale(tail) * qw;
                    }
                }
                continue;
            }
            for (row, &pq) in rows.iter().enumerate() {
                let (p, q) = (pq / n1, pq % n1);
                let left = qa[q * n1 + p].conj();
                let span = targets(pq);
                let offset = span.start;
                for j in span {
                    values[row * width + j - offset] += left.scale(tail) * qb[j];
                }
            }
        }
    }
    if with_onsite {
        onsite(
            ctx,
            setup,
            cell,
            first,
            second,
            rows,
            right_side,
            None,
            &mut values,
        )?;
    }
    Ok(values)
}

/// The Coulomb energy inside the augmentation spheres that the smooth pair densities and their
/// compensation charges leave out, `sum_{A,T} sum_{abcd} <w_p|a><b|w_q> DeltaW^A_{abcd} <w_r|c><d|w_s>`
/// with `DeltaW` the one-center remainder of the dataset.
fn onsite<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    cell: &Cell,
    first: &Pairs<R>,
    second: &Pairs<R>,
    rows: &[usize],
    right_side: Right<'_, R>,
    tables: Option<&OnsiteTables<R>>,
    values: &mut [Complex<R>],
) -> Result<()> {
    let zero = Complex::new(R::ZERO, R::ZERO);
    let diagonal = matches!(right_side, Right::Pairs { diagonal: true });
    let (n1, n2) = (first.n, second.n);
    let (a, b) = (rows.len(), n2 * n2);
    let built;
    let (atoms, tensors, carries) = match tables {
        Some(tables) => tables,
        None => {
            built = onsite_tensors(ctx, setup, first.projectors)?;
            &built
        }
    };
    for (own, key) in atoms {
        let tensor = &tensors[key];
        let carry = carries.get(key);
        let m = own.len();
        for t in 0..cell.cells {
            // left[pq][c][d] = sum_ab conj(a_p,a) a_q,b DeltaW[abcd]
            let mut left = vec![zero; a * m * m];
            for (row, &pq) in rows.iter().enumerate() {
                let (pp, qq) = (pq / n1, pq % n1);
                for comp in 0..first.components {
                    let left_a = own_projections(first, pp, comp, t, own, carry);
                    let left_b = own_projections(first, qq, comp, t, own, carry);
                    for ia in 0..m {
                        let ca = left_a[ia].conj();
                        if ca.norm_sqr() == R::ZERO {
                            continue;
                        }
                        for ib in 0..m {
                            let cb = left_b[ib];
                            let w = ca * cb;
                            if w.norm_sqr() == R::ZERO {
                                continue;
                            }
                            let base = ((ia * m + ib) * m) * m;
                            let dst = &mut left[row * m * m..][..m * m];
                            for (slot, d) in dst.iter_mut().zip(&tensor.data[base..base + m * m]) {
                                *slot += w * d;
                            }
                        }
                    }
                }
            }
            let right_of = |r: usize, s: usize| {
                let mut right = vec![zero; m * m];
                for comp in 0..second.components {
                    let right_c = own_projections(second, r, comp, t, own, carry);
                    let right_d = own_projections(second, s, comp, t, own, carry);
                    for ic in 0..m {
                        let cc = right_c[ic].conj();
                        for id in 0..m {
                            right[ic * m + id] += cc * right_d[id];
                        }
                    }
                }
                right
            };
            let dot = |row: usize, right: &[Complex<R>]| {
                let mut sum = zero;
                for (x, y) in left[row * m * m..][..m * m].iter().zip(right) {
                    sum += x * y;
                }
                sum
            };
            if diagonal {
                for (row, &pq) in rows.iter().enumerate() {
                    values[row] += dot(row, &right_of(pq / n2, pq % n2));
                }
                continue;
            }
            if let Right::Contracted(weights) = right_side {
                let forms = weights.len();
                for (f, w) in weights.iter().enumerate() {
                    let mut right = vec![zero; m * m];
                    for (rs, weight) in w.iter().enumerate() {
                        if weight.norm_sqr() == R::ZERO {
                            continue;
                        }
                        for (slot, x) in right.iter_mut().zip(right_of(rs / n2, rs % n2)) {
                            *slot += weight * x;
                        }
                    }
                    for row in 0..a {
                        values[row * forms + f] += dot(row, &right);
                    }
                }
                continue;
            }
            for r in 0..n2 {
                for s in 0..n2 {
                    let right = right_of(r, s);
                    for pq in 0..a {
                        values[pq * b + r * n2 + s] += dot(pq, &right);
                    }
                }
            }
        }
    }
    Ok(())
}

/// The one-center remainder of the contracted Coulomb rows ([`super::streamed::Streamed::contracted`]) for the left pairs `rows` of
/// `pairs` against the weight sets `weights`, added to `values[row * weights.len() + f]`: all the
/// remainder needs of the pairs is their projector coefficients.
pub(crate) fn onsite_contracted<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    cell: &Cell,
    pairs: &Pairs<R>,
    tables: &OnsiteTables<R>,
    rows: &[usize],
    weights: &[Vec<Complex<R>>],
    values: &mut [Complex<R>],
) -> Result<()> {
    onsite(
        ctx,
        setup,
        cell,
        pairs,
        pairs,
        rows,
        Right::Contracted(weights),
        Some(tables),
        values,
    )
}

/// The projectors of every atom that has any and the one-center remainder of each species
/// ([`onsite_tensors`]), which depend on the setup and the projector layout of `pairs` only: a
/// caller that contracts the remainder many times builds them once.
///
/// A float32 crystal holds the remainder in the dual projector basis, whose entries are the size
/// of the energies they stand for, and the third table carries a species' projections to it
/// (`C_dual = C_raw G`, `G = V^-1`): the raw tensor's entries reach 1e5 and cancel in the
/// contraction, so a float32 raw contraction leaves `cond(V)^2` times the rounding of its terms.
/// A float64 crystal keeps the raw tensor and no carry.
pub(crate) type OnsiteTables<R = f64> = (
    Vec<(Vec<usize>, usize)>,
    std::collections::BTreeMap<usize, mandacaru_paw::onecenter::Tensor<R>>,
    std::collections::BTreeMap<usize, DMatrix<R>>,
);

/// The projections of mode `mode` (component `comp`, cell `t`) on the projector columns `own` of
/// one atom, in the basis of the remainder: the raw ones, or the dual ones `C_raw G` when the
/// species has a `carry`.
fn own_projections<R: PeriodicReal>(
    pairs: &Pairs<R>,
    mode: usize,
    comp: usize,
    t: usize,
    own: &[usize],
    carry: Option<&DMatrix<R>>,
) -> Vec<Complex<R>> {
    let raw: Vec<Complex<R>> = own.iter().map(|&j| pairs.coeff(mode, comp, t, j)).collect();
    match carry {
        None => raw,
        Some(g) => (0..raw.len())
            .map(|a| {
                let mut sum = Complex::new(R::ZERO, R::ZERO);
                for (b, x) in raw.iter().enumerate() {
                    sum += *x * g[(b, a)];
                }
                sum
            })
            .collect(),
    }
}

/// The [`OnsiteTables`] of `pairs`.
pub(crate) fn onsite_tables<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    pairs: &Pairs<R>,
) -> Result<OnsiteTables<R>> {
    onsite_tensors(ctx, setup, pairs.projectors)
}

/// The projectors (columns of the `p` of the layout) of every atom that has any, with its species,
/// and the one-center remainder `DeltaW` of each species in the complex harmonics of the layout.
fn onsite_tensors<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    p: usize,
) -> Result<OnsiteTables<R>> {
    let owners = setup.projector_atoms();
    let labels = setup.projector_labels();
    let mut cache: std::collections::BTreeMap<usize, mandacaru_paw::onecenter::Tensor<R>> =
        Default::default();
    let mut carries: std::collections::BTreeMap<usize, DMatrix<R>> = Default::default();
    let dual = R::PRECISION == Precision::Float32;
    let mut atoms = Vec::new();
    for atom in 0..setup.sites().atoms.len() {
        let own: Vec<usize> = (0..p).filter(|j| owners[*j] == atom).collect();
        if own.is_empty() {
            continue;
        }
        // Atoms of one species share a dataset and a projector list.
        let key = setup.species()[atom];
        if let std::collections::btree_map::Entry::Vacant(entry) = cache.entry(key) {
            let projectors: Vec<OneCenterProjector> = own
                .iter()
                .map(|&j| OneCenterProjector {
                    l: labels[j].0,
                    m: labels[j].1,
                    index: labels[j].2,
                    real: false,
                })
                .collect();
            // The radial quadrature leaves DeltaW short of the symmetries of a Coulomb pair
            // integral by about 1e-5 of itself: (ab|cd) = (cd|ab) and (ab|cd)^* = (ba|dc). The
            // tensor is projected onto them, which keeps the interaction's pair symmetries (and
            // so a Hermitian double counting) exact.
            let basis = if dual { Basis::Dual } else { Basis::Raw };
            let tensor = onsite_remainder_in::<R>(ctx, setup.dataset(atom), basis, &projectors)?;
            entry.insert(coulomb_symmetrized(&tensor));
            if dual {
                carries.insert(key, dual_carry::<R>(setup.dataset(atom), &projectors)?);
            }
        }
        atoms.push((own, key));
    }
    Ok((atoms, cache, carries))
}

/// `G = V^-1` of a species on its projector list: `G[a, b] = V_l^-1[index_a, index_b]` for two
/// projectors of one `(l, m)`, zero elsewhere, the file's `V` rounded once to `R` and inverted in
/// `R`.
fn dual_carry<R: PeriodicReal>(
    record: &mandacaru_paw::record::PawDataset,
    projectors: &[OneCenterProjector],
) -> Result<DMatrix<R>> {
    let n = projectors.len();
    let mut inverses: std::collections::BTreeMap<usize, DMatrix<R>> = Default::default();
    for projector in projectors {
        if let std::collections::btree_map::Entry::Vacant(entry) = inverses.entry(projector.l) {
            let (_, inverse) = crate::projector_carry::vanderbilt_pair::<R>(record, projector.l)?
                .ok_or_else(|| {
                invalid("a projector has an angular momentum without a channel")
            })?;
            entry.insert(inverse);
        }
    }
    Ok(DMatrix::from_fn(n, n, |a, b| {
        let (pa, pb) = (&projectors[a], &projectors[b]);
        if pa.l == pb.l && pa.m == pb.m {
            inverses[&pa.l][(pa.index, pb.index)]
        } else {
            R::ZERO
        }
    }))
}

/// The one-center remainder of the Coulomb integrals of the real functions of `pairs` (the part
/// [`coulomb_rows`] leaves out without `onsite`) as signed rank-one terms, `(pq|rs) = sum_k
/// weights[k] factors[k][(p, q)] factors[k][(r, s)]`. On each atom copy the remainder is the
/// bilinear form `x_pq^T M x_rs` of the projector pairs `x_pq[ab] = conj(<p_a|w_p>) <p_b|w_q>`;
/// its real part, the integral of real functions, is `y_pq^T K y_rs` with `y = (Re x, Im x)` and
/// `K = [[Re M, -Im M], [-Im M, -Re M]]` real symmetric, whose eigenvectors give the factors. The
/// remainder is not positive semidefinite (a difference of two Coulomb energies inside the
/// sphere), so it stays out of the pivoted Cholesky of the rest.
pub(crate) fn onsite_factors<R: PeriodicReal>(
    ctx: &Context,
    setup: &Setup,
    cell: &Cell,
    pairs: &Pairs<R>,
) -> Result<(Vec<DMatrix<R>>, Vec<R>)> {
    let (n, p) = (pairs.n, pairs.projectors);
    let (atoms, tensors, carries) = onsite_tensors::<R>(ctx, setup, p)?;
    let (mut factors, mut weights) = (Vec::new(), Vec::new());
    for (own, key) in atoms {
        let tensor = &tensors[&key];
        let carry = carries.get(&key);
        let m = own.len();
        let d = m * m;
        let k = DMatrix::from_fn(2 * d, 2 * d, |row, column| {
            let value = tensor.data[(row % d) * d + column % d];
            match (row < d, column < d) {
                (true, true) => value.re,
                (false, false) => -value.re,
                _ => -value.im,
            }
        });
        // The raw projector basis gives entries of 1e5 and more next to the small ones, and the
        // matrix `[[Re, -Im], [-Im, -Re]]` has its eigenvalues in `+-` pairs: nalgebra's QR
        // iteration leaves a residual of percent on it (measured, H of `lda-sr`: 1e4 against 3e5),
        // so the decomposition is checked and redone by Jacobi rotations where it fails.
        let (eigenvalues, eigenvectors) =
            mandacaru_math::linalg::checked_symmetric((&k + k.transpose()) * R::constant(0.5))?;
        let largest = eigenvalues
            .iter()
            .fold(R::ZERO, |a, v| if v.mag() > a { v.mag() } else { a });
        // The eigenvalues' resolution: `1e-14` of the largest at float64, the rounding of the
        // largest at float32.
        let floor = raised_tolerance::<R>(1e-14, 16) * largest;
        let kept: Vec<usize> = (0..2 * d)
            .filter(|&j| eigenvalues[j].mag() > floor)
            .collect();
        for t in 0..cell.cells {
            // The projections of every mode on this atom copy, in the basis of the tensor.
            let projections: Vec<Vec<Vec<Complex<R>>>> = (0..n)
                .map(|mode| {
                    (0..pairs.components)
                        .map(|comp| own_projections(pairs, mode, comp, t, &own, carry))
                        .collect()
                })
                .collect();
            // y[(row, p * n + q)]: the real and imaginary parts of the projector pairs.
            let y = DMatrix::from_fn(2 * d, n * n, |row, pq| {
                let (a, b) = ((row % d) / m, (row % d) % m);
                let x: Complex<R> = (0..pairs.components)
                    .map(|comp| projections[pq / n][comp][a].conj() * projections[pq % n][comp][b])
                    .sum();
                if row < d {
                    x.re
                } else {
                    x.im
                }
            });
            for &j in &kept {
                let g = eigenvectors.column(j).transpose() * &y;
                let g = DMatrix::from_fn(n, n, |r, s| {
                    R::constant(0.5) * (g[r * n + s] + g[s * n + r])
                });
                factors.push(g);
                weights.push(eigenvalues[j]);
            }
        }
    }
    Ok((factors, weights))
}

/// `1/4 (W[abcd] + W[cdab] + conj W[badc] + conj W[dcba])`: the part of a one-center tensor that
/// has the symmetries of a Coulomb pair integral of complex orbitals.
pub(crate) fn coulomb_symmetrized<R: mandacaru_math::Real>(
    w: &mandacaru_paw::onecenter::Tensor<R>,
) -> mandacaru_paw::onecenter::Tensor<R> {
    let n = w.n;
    let at = |a: usize, b: usize, c: usize, d: usize| ((a * n + b) * n + c) * n + d;
    let mut data = vec![num_complex::Complex::new(R::ZERO, R::ZERO); w.data.len()];
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                for d in 0..n {
                    data[at(a, b, c, d)] = (w.data[at(a, b, c, d)]
                        + w.data[at(c, d, a, b)]
                        + w.data[at(b, a, d, c)].conj()
                        + w.data[at(d, c, b, a)].conj())
                        * R::constant(0.25);
                }
            }
        }
    }
    mandacaru_paw::onecenter::Tensor {
        n,
        real: w.real,
        data,
    }
}
