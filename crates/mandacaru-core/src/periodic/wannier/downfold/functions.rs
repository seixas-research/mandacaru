//! The Wannier functions of one spin channel on the Born-von Karman supercell.
//!
//! The function `n` of the home cell is, on the supercell grid and on the projectors,
//!
//! ```text
//! w_n(r + T)            = (1/N) sum_k exp(i k.T) sum_m U_mn(k) psi_mk(r)
//! <p_{iT}|w_n>          = (1/N) sum_k exp(i k.T) sum_m U_mn(k) <p_i|psi_mk>
//! ```
//!
//! with `psi_mk` the pseudo Bloch states of the frame and `U(k)` the localized gauge. The function
//! of the cell `R` is the home one moved by `R`; the supercell grid wraps (Born-von Karman). The
//! same map forms the PAW-LCAO supercell functions from the crystal's Bloch sums of its basis
//! ([`bloch_functions`], `psi_mk` the Bloch sum of the function `m` and `U(k)` the phases of
//! the supercell functions' cells and their Lowdin frame).
use super::coulomb::Cell;
use crate::{
    periodic::{
        invalid,
        wannier::{model::Channel, Matrix},
        Crystal,
    },
    product,
    quantum::C64,
    Buffer, Result,
};
use std::f64::consts::PI;

/// The home-cell functions `ids` of a channel: their supercell values and the coefficients on the
/// projectors of every cell.
pub struct Functions {
    pub ids: Vec<usize>,
    /// `values[i]`: the supercell grid values (C order), `[comp * cell.points() + pt]`.
    pub values: Vec<Buffer<C64>>,
    /// `coefficients[i][((comp * cells) + t) * p + j]`: `<p_{j, T_t}|w_{ids[i], comp}>`.
    pub coefficients: Vec<Buffer<C64>>,
    pub projectors: usize,
    pub components: usize,
}

/// The home source of every supercell index along each axis for the function moved by `shift`
/// cells: `source[a][x] = (x - shift_a * shape_a) mod total_a`.
pub fn axis_sources(cell: &Cell, shift: [i64; 3]) -> [Vec<usize>; 3] {
    std::array::from_fn(|a| {
        (0..cell.total[a])
            .map(|x| {
                (x as i64 - shift[a] * cell.shape[a] as i64).rem_euclid(cell.total[a] as i64)
                    as usize
            })
            .collect()
    })
}

/// The projector coefficients of the function `ids[at]` moved by `shift`, `[((comp * cells) + t) * p + j]`.
pub fn shifted_coefficients(
    functions: &Functions,
    cell: &Cell,
    at: usize,
    shift: [i64; 3],
) -> Vec<C64> {
    let (p, components) = (functions.projectors, functions.components);
    let mut out = vec![C64::default(); components * cell.cells * p];
    let src = functions.coefficients[at].as_slice();
    for comp in 0..components {
        let comp_offset = comp * cell.cells * p;
        for t in 0..cell.cells {
            let v = cell.cell_vector(t);
            let source = cell.cell_of(std::array::from_fn(|a| v[a] - shift[a]));
            out[comp_offset + t * p..comp_offset + (t + 1) * p]
                .copy_from_slice(&src[comp_offset + source * p..comp_offset + (source + 1) * p]);
        }
    }
    out
}

/// The supercell functions `ids` of `channel`. Every frame is read once; the supercell values and
/// the projector coefficients are reserved from the crystal's context before they are filled.
pub fn supercell_functions(
    crystal: &Crystal,
    channel: &Channel,
    cell: &Cell,
    ids: &[usize],
) -> Result<Functions> {
    let functions = channel.localized.gauge.first().map_or(0, |g| g.ncols());
    if ids.is_empty() || ids.iter().any(|n| *n >= functions) {
        return Err(invalid(
            "a fragment names a Wannier function that does not exist",
        ));
    }
    if channel.frames.len() != cell.cells || channel.localized.gauge.len() != cell.cells {
        return Err(invalid("the channel does not fill the supercell's mesh"));
    }
    let expected_components = if crystal.spinor { 2 } else { 1 };
    let bands = channel.localized.gauge[0].nrows();
    let sources = channel
        .frames
        .iter()
        .zip(&channel.localized.gauge)
        .map(|(frame, gauge)| {
            if frame.components != expected_components || gauge.nrows() != bands {
                return Err(invalid(
                    "the frames of a channel must share their band space",
                ));
            }
            Ok(Source {
                fractional: frame.fractional,
                samples: &frame.samples,
                projections: &frame.projections,
                gauge,
                components: frame.components,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    bloch_functions(crystal, cell, &sources, ids)
}

/// The Bloch states of one mesh point a set of supercell functions is formed from: the states
/// `psi_mk` on the cell grid (rows), their projections `<psi_mk|p_j>` and the gauge `U(k)` whose
/// columns are the functions.
pub struct Source<'a> {
    pub fractional: [f64; 3],
    pub samples: &'a crate::math::storage::ComplexSamples,
    pub projections: &'a Matrix,
    pub gauge: &'a Matrix,
    pub components: usize,
}

impl<'a> Source<'a> {
    fn on_grid(&self) -> GridSource<'a> {
        GridSource {
            fractional: self.fractional,
            samples: self.samples,
            gauge: self.gauge,
            components: self.components,
        }
    }

    fn on_projectors(&self) -> ProjectorSource<'a> {
        ProjectorSource {
            fractional: self.fractional,
            projections: self.projections,
            gauge: self.gauge,
            components: self.components,
        }
    }
}

/// What the grid values of supercell functions need of one mesh point: the states on the cell
/// grid and the gauge `U(k)` over exactly those states (a source may hold the rows that are not
/// zero only: the gauge's rows are the samples' rows).
pub struct GridSource<'a> {
    pub fractional: [f64; 3],
    pub samples: &'a crate::math::storage::ComplexSamples,
    pub gauge: &'a Matrix,
    pub components: usize,
}

/// What the projector coefficients of supercell functions need of one mesh point: the
/// projections `<psi_mk|p_j>` of the states and the gauge over those states.
pub struct ProjectorSource<'a> {
    pub fractional: [f64; 3],
    pub projections: &'a Matrix,
    pub gauge: &'a Matrix,
    pub components: usize,
}

/// The shared checks of the two halves of [`bloch_functions`]: one source per mesh point, the
/// columns `ids` exist, the components agree. Returns the number of functions and components.
fn checked(
    cell: &Cell,
    sources: usize,
    first: Option<(&Matrix, usize)>,
    uniform: bool,
    ids: &[usize],
) -> Result<(usize, usize)> {
    let functions = first.map_or(0, |(g, _)| g.ncols());
    let components = first.map_or(1, |(_, c)| c);
    if sources != cell.cells
        || ids.is_empty()
        || !(1..=2).contains(&components)
        || !uniform
        || ids.iter().any(|n| *n >= functions)
    {
        return Err(invalid(
            "supercell functions need one source per mesh point and existing gauge columns",
        ));
    }
    Ok((functions, components))
}

/// The supercell functions `w_n(r + T) = (1/N) sum_k e^{ik.T} sum_m U_mn(k) psi_mk(r)` of the
/// columns `ids` of the gauges of `sources` (one per mesh point of `cell`), with their projector
/// coefficients `<p_{jT}|w_n>`: [`bloch_values`] and [`bloch_coefficients`].
pub fn bloch_functions(
    crystal: &Crystal,
    cell: &Cell,
    sources: &[Source<'_>],
    ids: &[usize],
) -> Result<Functions> {
    let grid: Vec<GridSource<'_>> = sources.iter().map(Source::on_grid).collect();
    let projectors: Vec<ProjectorSource<'_>> = sources.iter().map(Source::on_projectors).collect();
    let values = bloch_values(crystal, cell, &grid, ids)?;
    let coefficients = bloch_coefficients(crystal, cell, &projectors, ids)?;
    Ok(Functions {
        ids: ids.to_vec(),
        values,
        coefficients,
        projectors: crystal.p,
        components: sources.first().map_or(1, |s| s.components),
    })
}

/// The supercell grid values `(1/N) sum_k e^{ik.T} sum_m U_mn(k) psi_mk(r)` of the columns `ids`
/// of the gauges of `sources` (one per mesh point of `cell`), `[comp * cell.points() + pt]` for
/// each. Any subset of the gauge's columns may be asked for: the value of a function does not
/// depend on the others in the call.
pub fn bloch_values(
    crystal: &Crystal,
    cell: &Cell,
    sources: &[GridSource<'_>],
    ids: &[usize],
) -> Result<Vec<Buffer<C64>>> {
    let ctx = &crystal.context;
    let (functions, components) = checked(
        cell,
        sources.len(),
        sources.first().map(|s| (s.gauge, s.components)),
        sources
            .iter()
            .all(|s| s.components == sources[0].components),
        ids,
    )?;
    let n = crystal.grid.index.points();
    let cell_points = cell.points();
    let bands = sources[0].gauge.nrows();
    let mut values = ids
        .iter()
        .map(|_| ctx.allocate::<C64>(product(&[components, cell.cells, n])?))
        .collect::<Result<Vec<_>>>()?;
    let _work = ctx.reserve(product(&[ids.len() + 2, n, 16])?)?;
    let local: Vec<[usize; 3]> = (0..n)
        .map(|j| {
            let [_, ny, nz] = cell.shape;
            [j / (ny * nz), (j / nz) % ny, j % nz]
        })
        .collect();
    let cells: Vec<[i64; 3]> = (0..cell.cells).map(|t| cell.cell_vector(t)).collect();
    let mut phi = vec![vec![C64::default(); n]; ids.len()];
    for source in sources {
        let gauge: &Matrix = source.gauge;
        if gauge.nrows() != bands || gauge.ncols() != functions {
            return Err(invalid(
                "the sources of supercell functions must share their band space",
            ));
        }
        for comp in 0..components {
            for row in phi.iter_mut() {
                row.fill(C64::default());
            }
            for m in 0..bands {
                let sample = source.samples.read_range(ctx, (comp * bands + m) * n, n)?;
                for (i, id) in ids.iter().enumerate() {
                    let u = gauge[(m, *id)];
                    if u.norm_sqr() == 0. {
                        continue;
                    }
                    for (to, from) in phi[i].iter_mut().zip(sample.iter()) {
                        *to += u * from;
                    }
                }
            }
            let val_offset = comp * cell_points;
            for i in 0..ids.len() {
                for vector in cells.iter() {
                    let angle = 2.
                        * PI
                        * (0..3)
                            .map(|a| source.fractional[a] * vector[a] as f64)
                            .sum::<f64>();
                    let phase = C64::from_polar(1. / cell.cells as f64, angle);
                    let target =
                        &mut values[i].as_mut_slice()[val_offset..val_offset + cell_points];
                    let t3 = [vector[0] as usize, vector[1] as usize, vector[2] as usize];
                    for (j, value) in phi[i].iter().enumerate() {
                        target[cell.point_of(t3, local[j])] += phase * value;
                    }
                }
            }
        }
    }
    Ok(values)
}

/// The grid values of supercell functions, formed for a block of grid points at a time: the
/// functions of [`bloch_values`] (one spin component) at the points `(t, j)` of the cells `t` and
/// the cell-grid points `j0..j0 + width`, from the Bloch samples the sources hold. The value at a
/// point is the same sequence of operations as the value [`bloch_values`] stores (the gauge sum
/// over the states `m` in order, then the sum over the mesh points in order of the phase times
/// that), so the values are the stored ones to the bit; no function is held whole on the grid.
///
/// The block is every cell for a range of cell-grid points, not a range of supercell points: the
/// gauge sum `sum_m U_mn(k) psi_mk(j)` of a mesh point is shared by the `N` cells of the point `j`
/// and is formed once, where `N` ranges of supercell points would form it `N` times.
pub struct Former<'a> {
    context: crate::Context,
    cell: Cell,
    sources: Vec<GridSource<'a>>,
    ids: Vec<usize>,
    /// The cell-grid coordinates of each cell-grid point.
    local: Vec<[usize; 3]>,
    cells: Vec<[usize; 3]>,
    /// `phases[k][t] = e^{i k.T_t} / N`.
    phases: Vec<Vec<C64>>,
}

impl<'a> Former<'a> {
    /// The former of the columns `ids` of the gauges of `sources` (one per mesh point of `cell`,
    /// one spin component).
    pub fn new(
        crystal: &Crystal,
        cell: &Cell,
        sources: Vec<GridSource<'a>>,
        ids: &[usize],
    ) -> Result<Self> {
        let (_, components) = checked(
            cell,
            sources.len(),
            sources.first().map(|s| (s.gauge, s.components)),
            sources
                .iter()
                .all(|s| s.components == sources[0].components),
            ids,
        )?;
        if components != 1 {
            return Err(invalid(
                "the supercell functions formed by blocks of grid points are one spin component",
            ));
        }
        let (functions, bands) = (sources[0].gauge.ncols(), sources[0].gauge.nrows());
        let n = crystal.grid.index.points();
        if sources
            .iter()
            .any(|s| s.gauge.nrows() != bands || s.gauge.ncols() != functions)
        {
            return Err(invalid(
                "the sources of supercell functions must share their band space",
            ));
        }
        let [_, ny, nz] = cell.shape;
        let vectors: Vec<[i64; 3]> = (0..cell.cells).map(|t| cell.cell_vector(t)).collect();
        let phases = sources
            .iter()
            .map(|source| {
                vectors
                    .iter()
                    .map(|vector| {
                        let angle = 2.
                            * PI
                            * (0..3)
                                .map(|a| source.fractional[a] * vector[a] as f64)
                                .sum::<f64>();
                        C64::from_polar(1. / cell.cells as f64, angle)
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            context: crystal.context.clone(),
            cell: cell.clone(),
            sources,
            ids: ids.to_vec(),
            local: (0..n)
                .map(|j| [j / (ny * nz), (j / nz) % ny, j % nz])
                .collect(),
            cells: vectors
                .iter()
                .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize])
                .collect(),
            phases,
        })
    }

    /// The number of functions formed.
    pub fn count(&self) -> usize {
        self.ids.len()
    }

    /// The grid points of one cell.
    pub fn cell_points(&self) -> usize {
        self.local.len()
    }

    /// The values of the functions at the points of the cell-grid range `j0..j0 + width` in every
    /// cell: `points` gets the supercell index of each point (cell by cell, `t * width + (j -
    /// j0)`), `values` the functions' values on them, `values[i * points.len() + x]`.
    pub fn form(
        &self,
        j0: usize,
        width: usize,
        points: &mut Vec<usize>,
        values: &mut Vec<C64>,
    ) -> Result<()> {
        let (n, cells) = (self.local.len(), self.cells.len());
        if width == 0 || j0 + width > n {
            return Err(invalid(
                "a block of grid points must lie inside the cell grid",
            ));
        }
        let stride = cells * width;
        points.clear();
        for vector in &self.cells {
            points.extend(
                self.local[j0..j0 + width]
                    .iter()
                    .map(|local| self.cell.point_of(*vector, *local)),
            );
        }
        values.clear();
        values.resize(self.ids.len() * stride, C64::default());
        let mut phi = vec![C64::default(); self.ids.len() * width];
        for (source, phases) in self.sources.iter().zip(&self.phases) {
            let gauge = source.gauge;
            phi.fill(C64::default());
            for m in 0..gauge.nrows() {
                let sample = source
                    .samples
                    .read_range(&self.context, m * n + j0, width)?;
                for (i, id) in self.ids.iter().enumerate() {
                    let u = gauge[(m, *id)];
                    if u.norm_sqr() == 0. {
                        continue;
                    }
                    for (to, from) in phi[i * width..][..width].iter_mut().zip(sample.iter()) {
                        *to += u * from;
                    }
                }
            }
            for i in 0..self.ids.len() {
                let from = &phi[i * width..][..width];
                for (t, phase) in phases.iter().enumerate() {
                    for (to, value) in values[i * stride + t * width..][..width]
                        .iter_mut()
                        .zip(from)
                    {
                        *to += phase * value;
                    }
                }
            }
        }
        Ok(())
    }
}

/// The projector coefficients `<p_{jT}|w_n>` of the columns `ids` of the gauges of `sources`,
/// `[((comp * cells) + t) * p + j]` for each.
pub fn bloch_coefficients(
    crystal: &Crystal,
    cell: &Cell,
    sources: &[ProjectorSource<'_>],
    ids: &[usize],
) -> Result<Vec<Buffer<C64>>> {
    let ctx = &crystal.context;
    let (functions, components) = checked(
        cell,
        sources.len(),
        sources.first().map(|s| (s.gauge, s.components)),
        sources
            .iter()
            .all(|s| s.components == sources[0].components),
        ids,
    )?;
    let p = crystal.p;
    let bands = sources[0].gauge.nrows();
    let mut coefficients = ids
        .iter()
        .map(|_| ctx.allocate::<C64>(product(&[components, cell.cells, p])?))
        .collect::<Result<Vec<_>>>()?;
    let cells: Vec<[i64; 3]> = (0..cell.cells).map(|t| cell.cell_vector(t)).collect();
    for source in sources {
        let gauge: &Matrix = source.gauge;
        if gauge.nrows() != bands
            || gauge.ncols() != functions
            || source.projections.nrows() != components * bands
            || source.projections.ncols() != p
        {
            return Err(invalid(
                "the sources of supercell functions must share their band space",
            ));
        }
        for comp in 0..components {
            let proj_base = comp * bands;
            let coeff_offset = comp * cell.cells * p;
            // <p_j|w> of this k: conj(<psi_m|p_j>) U_mn
            for (i, id) in ids.iter().enumerate() {
                let mut a = vec![C64::default(); p];
                for m in 0..bands {
                    let u = gauge[(m, *id)];
                    for (j, slot) in a.iter_mut().enumerate() {
                        *slot += u * source.projections[(proj_base + m, j)].conj();
                    }
                }
                for (t, vector) in cells.iter().enumerate() {
                    let angle = 2.
                        * PI
                        * (0..3)
                            .map(|a| source.fractional[a] * vector[a] as f64)
                            .sum::<f64>();
                    let phase = C64::from_polar(1. / cell.cells as f64, angle);
                    for (j, value) in a.iter().enumerate() {
                        coefficients[i].as_mut_slice()[coeff_offset + t * p + j] += phase * value;
                    }
                }
            }
        }
    }
    Ok(coefficients)
}
