//! The two-body integrals of the PAW-LCAO supercell Hamiltonian (`molecular::periodic::paw`):
//! the pair-density engine of the downfolding ([`super::pairs`])
//! run on the supercell functions of the crystal's basis, with the periodic kernel.
//!
//! The function `a` of the supercell frame `X` (rows `R m + mu`, the primitive function `mu` of
//! the cell `R`) is `phi_a = sum_{R mu} X_{R mu, a} chi_{R mu}`, the image sums
//! `chi_{R mu} = (1/N) sum_k e^{-ik.R} chi_{mu k}` of the crystal's Bloch sums. On the supercell
//! grid it is the map of [`super::functions::bloch_functions`] with the gauge
//! `U_{mu a}(k) = sum_R X_{R mu, a} e^{-ik.R}`. Its pair densities carry the smooth product, the
//! compensation charges of every atom copy and the one-center remainder, and
//! `(pq|rs) = int int rho_pq v rho_rs` uses `4 pi / G^2` with `G = 0` dropped
//! ([`Kernel::Periodic`]). Atomic units.
use super::{
    coulomb::{Cell, Kernel},
    functions::{
        bloch_coefficients, bloch_functions, bloch_values, Former, Functions, GridSource,
        ProjectorSource, Source,
    },
    pairs::{coulomb_rows, Mode, Pairs},
    streamed::{Grid, Streamed, SupercellEngine},
};
use crate::{invalid, real::PeriodicReal, response, Crystal, KPoint};
use mandacaru_math::{product, Buffer, Real, Result, C64};
use mandacaru_paw::pair_leaves::PairColumns;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::{f64::consts::PI, sync::Arc};

/// The smooth parts of the supercell functions of a frame on the supercell grid (C order of
/// [`Cell::total`]), `values[a * points + g]`, real; with the largest imaginary part the image
/// sums left (relative to the largest value).
pub struct BasisSamples<R: mandacaru_math::Real = f64> {
    pub values: Vec<R>,
    pub points: usize,
    pub imaginary: f64,
}

/// The gauge `U_{mu a}(k) = sum_R X_{R mu, a} e^{-2 pi i k.R}` of the frame `X` at each mesh point
/// of `cell` (`points[t]` at the mesh coordinates of the cell `t`).
fn gauges<R: PeriodicReal>(
    cell: &Cell,
    points: &[KPoint<R>],
    frame: &DMatrix<R>,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let cells = cell.cells;
    if points.len() != cells || frame.nrows() % cells != 0 {
        return Err(invalid(
            "a supercell frame needs one Bloch point per cell and N m rows",
        ));
    }
    let m = frame.nrows() / cells;
    if points.iter().any(|p| p.overlap.nrows() != m) {
        return Err(invalid("the frame's rows are not the crystal's basis"));
    }
    Ok(points
        .iter()
        .map(|point| {
            let k = point.fractional;
            // Each phase is formed in float64 and rounded once into the scalar of the run; the
            // sum over the cells is taken in it.
            DMatrix::from_fn(m, frame.ncols(), |mu, a| {
                (0..cells)
                    .map(|r| {
                        let v = cell.cell_vector(r);
                        let angle = -2. * PI * (0..3).map(|x| k[x] * v[x] as f64).sum::<f64>();
                        let weight = frame[(r * m + mu, a)];
                        Complex::new(
                            weight * R::constant(angle.cos()),
                            weight * R::constant(angle.sin()),
                        )
                    })
                    .sum()
            })
        })
        .collect())
}

/// The functions of `frame`, whose rows are the primitive functions `chi U` (`harmonics`, `U`:
/// the crystal's rows to the supercell's), from the Bloch sums `psi` of the crystal's rows; the
/// projections of `points` are in the supercell's rows (`U^H C`).
fn functions<R: PeriodicReal>(
    crystal: &Crystal<R>,
    cell: &Cell,
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
) -> Result<super::functions::Functions<R>> {
    let gauges: Vec<DMatrix<Complex<R>>> = gauges(cell, points, frame)?
        .into_iter()
        .map(|g| harmonics * g)
        .collect();
    let projections: Vec<DMatrix<Complex<R>>> =
        points.iter().map(|p| harmonics * &p.projections).collect();
    let sources: Vec<Source<'_, R>> = points
        .iter()
        .zip(&gauges)
        .zip(&projections)
        .map(|((point, gauge), projections)| Source {
            fractional: point.fractional,
            samples: &point.psi,
            projections,
            gauge,
            components: 1,
        })
        .collect();
    let ids: Vec<usize> = (0..frame.ncols()).collect();
    bloch_functions(crystal, cell, &sources, &ids)
}

/// The center derivative `d phi_a / d tau_axis` of the supercell functions of a frame when the
/// primitive atom `atom` and all its images move (the two-body part): on the
/// grid the Bloch sums of the functions `atom` owns, `-d chi_{mu k} / d x_axis` (the grid fixed),
/// and on the projectors `dC = P_X G_C - G_C Q_X` (the functions of `atom` moving and its
/// projectors moving, [`crate::setup::pulay::projection_gradient`]), mapped by
/// [`bloch_functions`] with the frame's gauges: the pair densities of these functions with the
/// frame's carry the motion of the smooth products, of the compensation charges and of the
/// one-center remainder, all bilinear in the coefficients.
///
/// A motion holds what the `r` functions are formed from, not the functions: their projector
/// coefficients, and the derivative states of the `m_atom` rows `atom` owns (the only rows that
/// move on the grid) on the crystal's cell grid with the matching rows of the gauges, `O(m_atom
/// r n)` against the `O(r^2 n)` of the functions' supercell values. The values of any block of
/// the functions are formed when asked for ([`Motion::values`]).
struct Motion<'a, R: PeriodicReal = f64> {
    crystal: &'a Crystal<R>,
    cell: &'a Cell,
    fractional: Vec<[f64; 3]>,
    samples: Vec<mandacaru_math::storage::ComplexSamples>,
    owned_gauges: Vec<DMatrix<Complex<R>>>,
    coefficients: Vec<Buffer<Complex<R>>>,
    /// The largest gap between the sampled Bloch sums and the crystal's own `psi` (relative to
    /// the largest value): the two must be the same functions for the derivative to be theirs.
    gap: f64,
}

impl<'a, R: PeriodicReal> Motion<'a, R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    fn new(
        crystal: &'a Crystal<R>,
        setup: &response::setup::Setup,
        cell: &'a Cell,
        points: &[KPoint<R>],
        gauges: &[DMatrix<Complex<R>>],
        gradients: &[[DMatrix<Complex<R>>; 3]],
        atom: usize,
        axis: usize,
    ) -> Result<Self> {
        use crate::{setup::pulay::block_samples, setup::pulay::Mesh};
        let ctx = &crystal.context;
        let n = crystal.grid.index.points();
        let m = crystal.m;
        let owners = setup.function_atoms();
        let projector_atoms = setup.projector_atoms();
        if owners.len() != m || axis > 2 {
            return Err(invalid(
                "the moving functions need the crystal's basis and an axis",
            ));
        }
        let owned: Vec<usize> = (0..m).filter(|&mu| owners[mu] == atom).collect();
        let mesh = Mesh::new(ctx, &crystal.grid)?;
        let (mut gap, mut largest) = (0f64, 0f64);
        let mut samples = Vec::with_capacity(points.len());
        let mut slopes = Vec::with_capacity(points.len());
        for (point, gradient) in points.iter().zip(gradients) {
            let (values, derivatives) = block_samples::<R>(
                ctx,
                setup.shells(),
                setup.lattice(),
                &mesh,
                point.k,
                &(0..n),
                true,
            )?;
            let mut held = ctx.allocate::<Complex<R>>(m * n)?;
            let psi = R::rows(&point.psi, 0, held.as_mut_slice())?;
            for (a, b) in values.as_slice().iter().zip(psi) {
                gap = gap.max(nalgebra::ComplexField::modulus(*a - *b).report());
                largest = largest.max(nalgebra::ComplexField::modulus(*b).report());
            }
            let mut moving = ctx.allocate::<Complex<R>>(product(&[owned.len(), n])?)?;
            let slope = derivatives[axis].as_slice();
            for (row, &mu) in owned.iter().enumerate() {
                for (to, from) in moving.as_mut_slice()[row * n..][..n]
                    .iter_mut()
                    .zip(&slope[mu * n..][..n])
                {
                    *to = -from;
                }
            }
            samples.push(R::stored(moving));
            let g = &gradient[axis];
            slopes.push(DMatrix::from_fn(m, crystal.p, |mu, j| {
                let rows = if owners[mu] == atom {
                    g[(mu, j)]
                } else {
                    Complex::default()
                };
                let columns = if projector_atoms[j] == atom {
                    g[(mu, j)]
                } else {
                    Complex::default()
                };
                rows - columns
            }));
        }
        let frame_functions = gauges.first().map_or(0, |g| g.ncols());
        let ids: Vec<usize> = (0..frame_functions).collect();
        let sources: Vec<ProjectorSource<'_, R>> = points
            .iter()
            .zip(gauges)
            .zip(&slopes)
            .map(|((point, gauge), projections)| ProjectorSource {
                fractional: point.fractional,
                projections,
                gauge,
                components: 1,
            })
            .collect();
        let coefficients = bloch_coefficients(crystal, cell, &sources, &ids)?;
        Ok(Self {
            crystal,
            cell,
            fractional: points.iter().map(|p| p.fractional).collect(),
            samples,
            owned_gauges: gauges
                .iter()
                .map(|g| DMatrix::from_fn(owned.len(), g.ncols(), |row, a| g[(owned[row], a)]))
                .collect(),
            coefficients,
            gap: gap / largest.max(1e-300),
        })
    }

    /// The strain tangent `d phi_p / d eps_ab` of the frame's functions (`x -> (1 + eps) x`,
    /// `d chi / d eps_ab = sum_T e^{ik.T} (d_a phi)(y) y_b` and `dC_ab` with rigid spheres).
    #[allow(clippy::too_many_arguments)]
    fn strain(
        crystal: &'a Crystal<R>,
        setup: &response::setup::Setup,
        cell: &'a Cell,
        points: &[KPoint<R>],
        gauges: &[DMatrix<Complex<R>>],
        strains: &[[[DMatrix<Complex<R>>; 3]; 3]],
        a: usize,
        b: usize,
    ) -> Result<Self> {
        use crate::setup::{
            pulay::Mesh,
            shells::{DenseRows, Sampling},
            strain_samples::weighted_derivatives,
        };
        let ctx = &crystal.context;
        let n = crystal.grid.index.points();
        let m = crystal.m;
        if a > 2 || b > 2 {
            return Err(invalid("strain indices must be in 0..=2"));
        }
        let mesh = Mesh::new(ctx, &crystal.grid)?;
        let mut samples = Vec::with_capacity(points.len());
        let mut slopes = Vec::with_capacity(points.len());
        for (point, point_strains) in points.iter().zip(strains) {
            let mut moving = ctx.allocate::<Complex<R>>(product(&[m, n])?)?;
            weighted_derivatives::<R>(
                ctx,
                setup.shells(),
                &Sampling {
                    lattice: setup.lattice(),
                    region: mesh.region(),
                    kpoints: &[point.k],
                },
                mesh.points(),
                a,
                b,
                &mut DenseRows::new(moving.as_mut_slice(), m, n),
            )?;
            samples.push(R::stored(moving));
            slopes.push(point_strains[a][b].clone());
        }
        let frame_functions = gauges.first().map_or(0, |g| g.ncols());
        let ids: Vec<usize> = (0..frame_functions).collect();
        let sources: Vec<ProjectorSource<'_, R>> = points
            .iter()
            .zip(gauges)
            .zip(&slopes)
            .map(|((point, gauge), projections)| ProjectorSource {
                fractional: point.fractional,
                projections,
                gauge,
                components: 1,
            })
            .collect();
        let coefficients = bloch_coefficients(crystal, cell, &sources, &ids)?;
        Ok(Self {
            crystal,
            cell,
            fractional: points.iter().map(|p| p.fractional).collect(),
            samples,
            owned_gauges: gauges.to_vec(),
            coefficients,
            gap: 0.,
        })
    }

    /// The grid values of the functions `ids` (supercell values, `[pt]`).
    fn values(&self, ids: std::ops::Range<usize>) -> Result<Vec<Buffer<Complex<R>>>> {
        let sources: Vec<GridSource<'_, R>> = self
            .fractional
            .iter()
            .zip(&self.samples)
            .zip(&self.owned_gauges)
            .map(|((&fractional, samples), gauge)| GridSource {
                fractional,
                samples,
                gauge,
                components: 1,
            })
            .collect();
        let ids: Vec<usize> = ids.collect();
        bloch_values(self.crystal, self.cell, &sources, &ids)
    }
}

/// What the two-body explicit derivative of the PAW-LCAO supercell needs of the crystal of its
/// mesh: the crystal (one Bloch point per mesh point, in the crystal's rows), its engines' view,
/// the supercell grid, the gauges of the frame and the frame's functions' projector
/// coefficients. The frame's functions on the grid are not held: every set of functions the
/// passes build forms them a block of grid points at a time from the Bloch samples
/// ([`Moving::frame`]).
struct Moving<'a, R: PeriodicReal = f64> {
    crystal: &'a Crystal<R>,
    points: &'a [KPoint<R>],
    setup: Arc<response::setup::Setup>,
    cell: Cell,
    gauges: Vec<DMatrix<Complex<R>>>,
    /// The frame's functions' projector coefficients (its `values` are empty).
    coefficients: Functions<R>,
    grid: Arc<Grid<R>>,
    gradients: std::sync::OnceLock<Vec<[DMatrix<Complex<R>>; 3]>>,
    strain_projections: std::sync::OnceLock<Vec<[[DMatrix<Complex<R>>; 3]; 3]>>,
}

/// The number of blocks a pass splits its `r` moving functions into: a set forms the frame's `r`
/// functions a block of grid points at a time and holds one block of the moving ones on the grid,
/// so the pass holds `r / 4` of them rather than `r` (and the pair tables of `1.25 r` functions,
/// not `2 r`). The potentials of the densities do not depend on the block (they are
/// formed once, from the frame's functions, [`Streamed::potentials`]); the products of a block with
/// the frame's functions cost `16 r b` real flops per grid point for `b` moving functions (`16
/// r^2` over the pass), where the products of the whole `2 r` set cost `32 r^2`. A size, not a
/// measured optimum.
const MOVING_BLOCKS: usize = 4;

/// The number of moving functions in a block of a pass over `count` of them.
fn moving_size(count: usize) -> usize {
    count.div_ceil(MOVING_BLOCKS).max(1)
}

/// The index ranges of the blocks of `count` moving functions.
fn moving_blocks(count: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let size = moving_size(count);
    (0..count)
        .step_by(size)
        .map(move |start| start..(start + size).min(count))
}

/// The forms whose potentials a pass holds together while its moving functions pass in blocks:
/// each held potential is one function's worth of grid values, and the moving functions of the
/// pass are formed again for each set of forms (a cost of `r n` per function against `r^2 n` of
/// one form's products), as is the frame's: every sweep of the grid that reads it forms it block
/// by block ([`Former`]), one sweep for the potentials of the forms and one for each block of
/// moving functions, so the frame is formed `1 + MOVING_BLOCKS` times for `PASS_FORMS` forms. A
/// size, not a measured optimum.
const PASS_FORMS: usize = 4;

/// The index ranges of the sets of forms of a pass over `count` forms.
fn pass_blocks(count: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..count)
        .step_by(PASS_FORMS)
        .map(move |start| start..(start + PASS_FORMS).min(count))
}

impl<'a, R: PeriodicReal> Moving<'a, R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    fn new(
        crystal: &'a Crystal<R>,
        size: [usize; 3],
        points: &'a [KPoint<R>],
        harmonics: &DMatrix<Complex<R>>,
        frame: &DMatrix<R>,
        engine: &SupercellEngine<R>,
    ) -> Result<Self> {
        engine.require(crystal, size)?;
        let (setup, grid) = (engine.setup().clone(), engine.grid().clone());
        let cell = grid.cell().clone();
        let gauges: Vec<DMatrix<Complex<R>>> = gauges(&cell, points, frame)?
            .into_iter()
            .map(|g| harmonics * g)
            .collect();
        let sources: Vec<ProjectorSource<'_, R>> = points
            .iter()
            .zip(&gauges)
            .map(|(point, gauge)| ProjectorSource {
                fractional: point.fractional,
                projections: &point.projections,
                gauge,
                components: 1,
            })
            .collect();
        let ids: Vec<usize> = (0..gauges.first().map_or(0, |g| g.ncols())).collect();
        let coefficients = Functions {
            coefficients: bloch_coefficients(crystal, &cell, &sources, &ids)?,
            ids,
            values: Vec::new(),
            projectors: crystal.p,
            components: 1,
        };
        Ok(Self {
            crystal,
            points,
            setup,
            cell,
            gauges,
            coefficients,
            grid,
            gradients: std::sync::OnceLock::new(),
            strain_projections: std::sync::OnceLock::new(),
        })
    }

    /// The derivative functions of the motion of `atom` along `axis`.
    fn motion(&self, atom: usize, axis: usize) -> Result<Motion<'_, R>> {
        Motion::new(
            self.crystal,
            &self.setup,
            &self.cell,
            self.points,
            &self.gauges,
            self.projection_gradients()?,
            atom,
            axis,
        )
    }

    /// The strain tangent functions `d phi_p / d eps_ab`.
    fn strain_motion(&self, a: usize, b: usize) -> Result<Motion<'_, R>> {
        Motion::strain(
            self.crystal,
            &self.setup,
            &self.cell,
            self.points,
            &self.gauges,
            self.projection_strains()?,
            a,
            b,
        )
    }

    /// `dC_ab` at every Bloch point, formed once via [`ProjectionTable`] and shared across all 9
    /// strain entries.
    fn projection_strains(&self) -> Result<&[[[DMatrix<Complex<R>>; 3]; 3]]> {
        if let Some(strains) = self.strain_projections.get() {
            return Ok(strains);
        }
        let table = crate::setup::projection_table::ProjectionTable::<R>::new(
            &self.crystal.context,
            self.setup.shells(),
            self.setup.lattice(),
            self.setup.projectors(),
            &[Some(0), Some(1), Some(2)],
        )?;
        let directions: Vec<[[f64; 3]; 3]> = (0..9)
            .map(|index| {
                let mut e = [[0.; 3]; 3];
                e[index / 3][index % 3] = 1.;
                e
            })
            .collect();
        let mut built = Vec::with_capacity(self.points.len());
        for point in self.points {
            let mut tangents = table.strain(point.k, &directions)?.into_iter();
            let entry: [[DMatrix<Complex<R>>; 3]; 3] = std::array::from_fn(|_| {
                std::array::from_fn(|_| tangents.next().unwrap_or_else(|| DMatrix::zeros(0, 0)))
            });
            built.push(entry);
        }
        Ok(self.strain_projections.get_or_init(|| built))
    }

    /// The derivative of the projections of the crystal's basis with respect to the row function's
    /// center, `[axis]` at every Bloch point ([`crate::setup::pulay::projection_gradient`]
    /// gives the three axes at once): the same for every atom and axis, formed by the first
    /// motion and read by the others.
    fn projection_gradients(&self) -> Result<&[[DMatrix<Complex<R>>; 3]]> {
        if let Some(gradients) = self.gradients.get() {
            return Ok(gradients);
        }
        let built = self
            .points
            .iter()
            .map(|point| {
                crate::setup::pulay::projection_gradient::<R>(
                    &self.crystal.context,
                    self.setup.shells(),
                    self.setup.lattice(),
                    point.k,
                    self.setup.projectors(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(self.gradients.get_or_init(|| built))
    }

    /// The frame's functions, formed from the Bloch samples a block of grid points at a time: the
    /// functions `chi U` of the crystal's rows with the gauges, none held whole on the grid.
    fn frame(&self) -> Result<Former<'_, R>> {
        let sources: Vec<GridSource<'_, R>> = self
            .points
            .iter()
            .zip(&self.gauges)
            .map(|(point, gauge)| GridSource {
                fractional: point.fractional,
                samples: &point.psi,
                gauge,
                components: 1,
            })
            .collect();
        Former::new(self.crystal, &self.cell, sources, &self.coefficients.ids)
    }

    /// The frame's own functions on the supercell's grid.
    fn base_streamed(&self) -> Result<Streamed<'_, R>> {
        Streamed::extended(
            self.crystal,
            &self.setup,
            self.grid.clone(),
            self.frame()?,
            Vec::new(),
            &self.coefficients,
        )
    }

    /// The frame's functions `[phi_0 .. phi_{r-1}]` (formed by blocks) and the derivative
    /// functions `ids` of `motion` after them, `[.., d phi_ids]`, on the supercell's grid.
    fn streamed(
        &self,
        motion: &Motion<'_, R>,
        ids: std::ops::Range<usize>,
    ) -> Result<Streamed<'_, R>> {
        let ctx = &self.crystal.context;
        let mut coefficients = Vec::with_capacity(self.coefficients.ids.len() + ids.len());
        for c in &self.coefficients.coefficients {
            coefficients.push(ctx.copy_slice(c.as_slice())?);
        }
        for i in ids.clone() {
            coefficients.push(ctx.copy_slice(motion.coefficients[i].as_slice())?);
        }
        let meta = Functions {
            ids: (0..coefficients.len()).collect(),
            values: Vec::new(),
            coefficients,
            projectors: self.coefficients.projectors,
            components: self.coefficients.components,
        };
        Streamed::extended(
            self.crystal,
            &self.setup,
            self.grid.clone(),
            self.frame()?,
            motion.values(ids)?,
            &meta,
        )
    }
}

/// The supercell's two-body density as Coulomb forms over the orbitals of a frame (the
/// convention of `molecular::variational_gradient::FixedDensities`): `E2 = 1/2 sum_k lambda_k
/// (rho_k|rho_k)`, `rho_k = sum_pq x_k[p, q] phi_p phi_q`, `x_k` symmetric `r x r`. A form is
/// asked for by its index and built on demand: the engine contracts [`FORM_BLOCK`] forms at a
/// time, so a density a caller holds in factored form is never held as `r x r` matrices beside
/// the weights and the contracted values of every form.
pub trait CoulombForms<R: Real = f64> {
    /// The number of forms.
    fn count(&self) -> usize;
    /// The weight `lambda_k` of form `k`.
    fn lambda(&self, k: usize) -> R;
    /// The symmetric `r x r` matrix `x_k` of form `k`.
    fn dense(&self, k: usize) -> DMatrix<R>;
}

impl<R: Real> CoulombForms<R> for Vec<(R, DMatrix<R>)> {
    fn count(&self) -> usize {
        self.len()
    }

    fn lambda(&self, k: usize) -> R {
        self[k].0
    }

    fn dense(&self, k: usize) -> DMatrix<R> {
        self[k].1.clone()
    }
}

/// The forms contracted together: each form's value is the same arithmetic whatever else is in
/// the block (one weight set per form), so the block size sets the memory and the number of
/// times the one-center tables are rebuilt, never a number. A block holds `FORM_BLOCK` forms of
/// `(2r)^2` complex weights, `r^2` real entries and `2 r^2` contracted values each: `O(r^2)`.
pub const FORM_BLOCK: usize = 8;

/// The index ranges of the blocks of `count` forms.
fn blocks(count: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..count)
        .step_by(FORM_BLOCK)
        .map(move |start| start..(start + FORM_BLOCK).min(count))
}

/// The forms `range` of a set: their weights `lambda` and matrices `x` (`r x r`), the memory
/// reserved for them and for the `n x n` weight sets built from them.
struct Block<R: Real = f64> {
    lambda: Vec<R>,
    x: Vec<DMatrix<R>>,
    _held: mandacaru_math::Reservation,
}

impl<R: Real> Block<R> {
    fn new(
        ctx: &mandacaru_math::Context,
        forms: &dyn CoulombForms<R>,
        range: std::ops::Range<usize>,
        r: usize,
        n: usize,
    ) -> Result<Self> {
        let held =
            ctx.reserve(product(&[range.len(), r * r, 8])? + product(&[range.len(), n * n, 16])?)?;
        let mut lambda = Vec::with_capacity(range.len());
        let mut x = Vec::with_capacity(range.len());
        for k in range {
            let form = forms.dense(k);
            if form.shape() != (r, r) {
                return Err(invalid("a Coulomb form is r x r over the frame's orbitals"));
            }
            lambda.push(forms.lambda(k));
            x.push(form);
        }
        Ok(Self {
            lambda,
            x,
            _held: held,
        })
    }

    /// The weight sets of the block over `n` functions (the frame's `r` first, the rest zero),
    /// `w[p * n + q] = x[p, q]`.
    fn weights(&self, n: usize) -> Vec<Vec<Complex<R>>> {
        self.x
            .iter()
            .map(|x| {
                let mut w = vec![Complex::new(R::ZERO, R::ZERO); n * n];
                for p in 0..x.nrows() {
                    for q in 0..x.ncols() {
                        w[p * n + q] = Complex::new(x[(p, q)], R::ZERO);
                    }
                }
                w
            })
            .collect()
    }
}

/// `1/2 lambda_k (rho_k|rho_k)` of each of the forms `forms` (their sum is `E2`) over the
/// functions of the real frame `frame` (`(N m) x r`, rows `R m + mu` of the real-harmonic
/// primitive functions) on the supercell of `size`, from `points`, the Bloch points of the
/// crystal of the mesh in the crystal's own rows: the pair engine of the supercell's integrals,
/// the periodic kernel.
pub fn two_body_energies<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<Vec<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let moving = Moving::new(crystal, size, points, harmonics, frame, engine)?;
    let r = frame.ncols();
    let streamed = moving.base_streamed()?;
    let rows: Vec<usize> = (0..r * r).collect();
    let mut energies = Vec::with_capacity(forms.count());
    for range in blocks(forms.count()) {
        let block = Block::new(&crystal.context, forms, range, r, r)?;
        let values = streamed.contracted(&moving.setup, &rows, &block.weights(r))?;
        let width = block.x.len();
        for (j, x) in block.x.iter().enumerate() {
            let lambda = block.lambda[j];
            let mut energy = Complex::new(R::ZERO, R::ZERO);
            for p in 0..r {
                for q in 0..r {
                    energy += values[(p * r + q) * width + j]
                        .scale(R::constant(0.5) * lambda * x[(p, q)]);
                }
            }
            energies.push(energy.re);
        }
    }
    Ok(energies)
}

/// The explicit derivative of the two-body energy of the PAW-LCAO supercell at fixed raw-AO
/// coefficients, per primitive atom (all its images moving with it), Hartree per Bohr.
pub struct TwoBodyGradient<R: Real = f64> {
    /// The functions' motion: the smooth products, the coefficients of the compensation charges
    /// and of the one-center remainder (`lambda_k (d rho_k|rho_k)` at fixed shapes).
    pub functions: Vec<[R; 3]>,
    /// The compensation shapes' motion (`-iG` of the moving atom's channels).
    pub shapes: Vec<[R; 3]>,
    /// The largest imaginary part of a term before its real part was taken.
    pub imaginary: f64,
    /// The largest gap between the sampled Bloch sums and the crystal's (relative).
    pub samples: f64,
}

impl<R: Real> TwoBodyGradient<R> {
    /// `functions + shapes`.
    pub fn total(&self) -> Vec<[R; 3]> {
        self.functions
            .iter()
            .zip(&self.shapes)
            .map(|(a, b)| std::array::from_fn(|x| a[x] + b[x]))
            .collect()
    }
}

/// `d/dtau [1/2 sum_k lambda_k (rho_k|rho_k)]` at fixed frame coefficients (arguments as in
/// [`two_body_energies`]): `sum_k lambda_k [sum_pq x_k[p, q] ((d phi_p phi_q|rho_k) + (phi_p d
/// phi_q|rho_k)) + (d_shapes rho_k|rho_k)]`, the first through the pair densities of
/// [`Motion`] with the frame's, the second through [`Streamed::shape_motions`]. The
/// derivative is linear in the forms, so every pass over the atoms and axes takes them
/// [`PASS_FORMS`] at a time into one running sum (the order of the forms is kept), dropping a set's
/// potentials, weights and contracted values before the next: no object indexed by the form
/// count is alive. The frame's functions on the grid are held nowhere: every sweep of the grid
/// that reads them forms them a block of grid points at a time from the Bloch samples
/// ([`Former`], the values the whole functions would hold, to the bit), and a set of functions
/// of a pass holds one block of the moving functions on the grid ([`MOVING_BLOCKS`] of them per
/// pass, formed from the derivative states of [`Motion`] when asked for); the potentials of a
/// density come from the frame's functions alone, so a block of moving functions only meets
/// them.
/// `engine` is the supercell's grid tables and setup, which this call reads and does not build:
/// the energy engine's own ([`BasisCoulomb::engine`]) when its integrals are alive, or a new one
/// ([`SupercellEngine::new`]); an engine of another crystal or supercell is refused by name.
pub fn two_body_gradient<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<TwoBodyGradient<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    two_body_gradient_with(crystal, size, points, harmonics, frame, forms, engine, true)
}

/// [`two_body_gradient`] without the one-center remainder (`onsite_contracted`), differentiating
/// the smooth + compensation pair integrals of [`BasisCoulomb`] alone.
pub fn two_body_gradient_without_onsite<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<TwoBodyGradient<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    two_body_gradient_with(
        crystal, size, points, harmonics, frame, forms, engine, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn two_body_gradient_with<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
    include_onsite: bool,
) -> Result<TwoBodyGradient<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let moving = Moving::new(crystal, size, points, harmonics, frame, engine)?;
    let ctx = &crystal.context;
    let r = frame.ncols();
    let atoms = moving.setup.sites().atoms.len();
    let count = forms.count();
    let mut out = TwoBodyGradient {
        functions: vec![[R::ZERO; 3]; atoms],
        shapes: vec![[R::ZERO; 3]; atoms],
        imaginary: 0.,
        samples: 0.,
    };
    let base = moving.base_streamed()?;
    let mut shapes = vec![[Complex::new(R::ZERO, R::ZERO); 3]; atoms];
    for range in blocks(count) {
        let block = Block::new(ctx, forms, range, r, r)?;
        let motions = base.shape_motions(&moving.setup, &block.weights(r))?;
        for (atom, motion) in motions.iter().enumerate() {
            for axis in 0..3 {
                for (m, lambda) in motion.iter().zip(&block.lambda) {
                    shapes[atom][axis] += m[axis].scale(*lambda);
                }
            }
        }
    }
    for (atom, sums) in shapes.iter().enumerate() {
        for (axis, sum) in sums.iter().enumerate() {
            out.shapes[atom][axis] = sum.re;
            out.imaginary = out.imaginary.max(sum.im.mag().report());
        }
    }
    for atom in 0..atoms {
        for axis in 0..3 {
            let motion = moving.motion(atom, axis)?;
            out.samples = out.samples.max(motion.gap);
            let sum = contract_motion(&moving, &base, &motion, r, forms, include_onsite)?;
            out.functions[atom][axis] = sum.re;
            out.imaginary = out.imaginary.max(sum.im.mag().report());
        }
    }
    Ok(out)
}

fn contract_motion<R: PeriodicReal>(
    moving: &Moving<'_, R>,
    base: &Streamed<'_, R>,
    motion: &Motion<'_, R>,
    r: usize,
    forms: &dyn CoulombForms<R>,
    include_onsite: bool,
) -> Result<Complex<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = &moving.crystal.context;
    let count = forms.count();
    let mut sum = Complex::new(R::ZERO, R::ZERO);
    for range in pass_blocks(count) {
        // The potentials of the densities of these forms come from the frame's functions
        // alone: formed once, then held while the moving functions pass in blocks.
        let block = Block::new(ctx, forms, range, r, r + moving_size(r))?;
        let potentials = base.potentials(&block.weights(r))?;
        for moved in moving_blocks(r) {
            let streamed = moving.streamed(motion, moved.clone())?;
            // The moving functions `d phi_p`, `p` in `moved`, are the set's functions
            // `r + p - moved.start`. Rows `(d phi_p, phi_q)` for every `q`, then `(phi_p,
            // d phi_q)` for every `p`: by the symmetry of the forms the second family,
            // summed over `q` in `moved` and every `p`, is the second term of the
            // derivative of a product.
            let n = r + moved.len();
            let rows: Vec<usize> = (0..moved.len())
                .flat_map(|j| {
                    (0..r)
                        .map(move |q| (r + j) * n + q)
                        .chain((0..r).map(move |p| p * n + r + j))
                })
                .collect();
            let values = if include_onsite {
                streamed.contracted_with(&moving.setup, &rows, &block.weights(n), &potentials)?
            } else {
                streamed.contracted_without_onsite(&rows, &block.weights(n), &potentials)?
            };
            let width = block.x.len();
            for (j, x) in block.x.iter().enumerate() {
                let lambda = block.lambda[j];
                for (k, p) in moved.clone().enumerate() {
                    for q in 0..r {
                        let first = (k * 2 * r + q) * width + j;
                        let second = (k * 2 * r + r + q) * width + j;
                        sum += (values[first].scale(x[(p, q)]) + values[second].scale(x[(q, p)]))
                            .scale(lambda);
                    }
                }
            }
        }
    }
    Ok(sum)
}

/// The explicit strain derivative of the two-body energy of the PAW-LCAO supercell at fixed
/// raw-AO coefficients, Hartree, all 9 entries `dE_2 / d eps_ab`.
pub struct TwoBodyStress<R: Real = f64> {
    pub functions: [[R; 3]; 3],
    pub jacobian: [[R; 3]; 3],
    pub kernel: [[R; 3]; 3],
    pub shapes: [[R; 3]; 3],
    pub imaginary: f64,
}

impl<R: Real> TwoBodyStress<R> {
    pub fn total(&self) -> [[R; 3]; 3] {
        std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                self.functions[a][b] + self.jacobian[a][b] + self.kernel[a][b] + self.shapes[a][b]
            })
        })
    }
}

/// `d/d eps_ab [1/2 sum_k lambda_k (rho_k|rho_k)]` at fixed frame coefficients (counterpart of
/// [`two_body_gradient`] for crystal strain).
pub fn two_body_stress<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<TwoBodyStress<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    two_body_stress_with(crystal, size, points, harmonics, frame, forms, engine, true)
}

/// [`two_body_stress`] without the one-center remainder (`include_onsite = false`), for
/// `PairAction` derivatives of `Eri::Translated`.
pub fn two_body_stress_without_onsite<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
) -> Result<TwoBodyStress<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    two_body_stress_with(
        crystal, size, points, harmonics, frame, forms, engine, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn two_body_stress_with<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    forms: &dyn CoulombForms<R>,
    engine: &SupercellEngine<R>,
    include_onsite: bool,
) -> Result<TwoBodyStress<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let moving = Moving::new(crystal, size, points, harmonics, frame, engine)?;
    let ctx = &crystal.context;
    let r = frame.ncols();
    let count = forms.count();
    let mut out = TwoBodyStress {
        functions: [[R::ZERO; 3]; 3],
        jacobian: [[R::ZERO; 3]; 3],
        kernel: [[R::ZERO; 3]; 3],
        shapes: [[R::ZERO; 3]; 3],
        imaginary: 0.,
    };
    let base = moving.base_streamed()?;
    for range in blocks(count) {
        let block = Block::new(ctx, forms, range, r, r)?;
        let grid_terms = base.grid_strain(&moving.setup, &block.weights(r))?;
        for (term, lambda) in grid_terms.iter().zip(&block.lambda) {
            for a in 0..3 {
                for b in 0..3 {
                    out.jacobian[a][b] += *lambda * term.jacobian[a][b];
                    out.kernel[a][b] += *lambda * term.kernel[a][b];
                    let s = term.shapes[a][b].scale(*lambda);
                    out.shapes[a][b] += s.re;
                    out.imaginary = out.imaginary.max(s.im.mag().report());
                }
            }
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            let motion = moving.strain_motion(a, b)?;
            let sum = contract_motion(&moving, &base, &motion, r, forms, include_onsite)?;
            out.functions[a][b] = sum.re;
            out.imaginary = out.imaginary.max(sum.im.mag().report());
        }
    }
    Ok(out)
}

/// Metric and charge derivatives along Cartesian axes plus sample count.
pub type MetricGradient<R = f64> = ([DMatrix<Complex<R>>; 3], [DMatrix<Complex<R>>; 3], f64);

/// The center derivative of the frame's overlap, `d<phi_p|S|phi_q> / d tau_axis` for the motion
/// of `atom` (arguments as in [`two_body_energies`]), from the pair densities of
/// [`Motion`] with the frame's: `M[d phi_p, phi_q] + M[phi_p, d phi_q]` of
/// [`Streamed::norms`]; with the same from the pair densities' `G = 0` charge (the compensation
/// charges' monopoles), and the gap of the sampled Bloch sums. For the gates of the derivative
/// functions: the overlap derivative is the one the one-body part already has.
pub fn metric_gradient<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    atom: usize,
    engine: &SupercellEngine<R>,
) -> Result<MetricGradient<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let moving = Moving::new(crystal, size, points, harmonics, frame, engine)?;
    let r = frame.ncols();
    let mut metric: [DMatrix<Complex<R>>; 3] = std::array::from_fn(|_| DMatrix::zeros(r, r));
    let mut charge: [DMatrix<Complex<R>>; 3] = std::array::from_fn(|_| DMatrix::zeros(r, r));
    let mut samples = 0f64;
    for axis in 0..3 {
        let motion = moving.motion(atom, axis)?;
        samples = samples.max(motion.gap);
        for moved in moving_blocks(r) {
            let streamed = moving.streamed(&motion, moved.clone())?;
            let (m, c) = streamed.norms(&moving.setup)?;
            // `M[d phi_p, q] + M[p, d phi_q]`: the first term for the `p` of this block, the second
            // for its `q`; the moving function `p` is the set's function `r + p - moved.start`.
            for (k, p) in moved.enumerate() {
                for q in 0..r {
                    metric[axis][(p, q)] += m[(r + k, q)];
                    metric[axis][(q, p)] += m[(q, r + k)];
                    charge[axis][(p, q)] += c[(r + k, q)];
                    charge[axis][(q, p)] += c[(q, r + k)];
                }
            }
        }
    }
    Ok((metric, charge, samples))
}

/// The values of the frame's derivative functions on the supercell grid (C order of
/// [`Cell::total`]), one buffer per function.
pub type MotionValues<R> = [Buffer<Complex<R>>];

/// Visit `d phi_a / d tau_axis` of every function of `frame` for the collective motion of each
/// primitive atom (the grid fixed): `visit(atom, axis, values)`, one motion held at a time.
pub fn for_each_motion<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    engine: &SupercellEngine<R>,
    visit: &mut dyn FnMut(usize, usize, &MotionValues<R>) -> Result<()>,
) -> Result<()>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let moving = Moving::new(crystal, size, points, harmonics, frame, engine)?;
    for atom in 0..moving.setup.sites().atoms.len() {
        for axis in 0..3 {
            let values = moving.motion(atom, axis)?.values(0..frame.ncols())?;
            visit(atom, axis, &values)?;
        }
    }
    Ok(())
}

/// Visit the strain tangents `d phi_a / d eps_ab` of every function of `frame` (the grid nodes
/// moving with the strain): `visit(a, b, values)`, one tangent held at a time.
pub fn for_each_strain_motion<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
    engine: &SupercellEngine<R>,
    visit: &mut dyn FnMut(usize, usize, &MotionValues<R>) -> Result<()>,
) -> Result<()>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let moving = Moving::new(crystal, size, points, harmonics, frame, engine)?;
    for a in 0..3 {
        for b in 0..3 {
            let values = moving.strain_motion(a, b)?.values(0..frame.ncols())?;
            visit(a, b, &values)?;
        }
    }
    Ok(())
}

/// The smooth parts of the functions of `frame` on the supercell of `size` (rows as in
/// [`basis_two_body`]).
pub fn basis_samples<R: PeriodicReal>(
    crystal: &Crystal<R>,
    size: [usize; 3],
    points: &[KPoint<R>],
    harmonics: &DMatrix<Complex<R>>,
    frame: &DMatrix<R>,
) -> Result<BasisSamples<R>> {
    let cell = Cell::of(crystal, size)?;
    let built = functions(crystal, &cell, points, harmonics, frame)?;
    let total = cell.points();
    let mut values = Vec::with_capacity(product(&[frame.ncols(), total])?);
    let (mut imaginary, mut largest) = (R::ZERO, R::ZERO);
    for f in &built.values {
        for v in f.as_slice() {
            if v.im.mag() > imaginary {
                imaginary = v.im.mag();
            }
            if v.re.mag() > largest {
                largest = v.re.mag();
            }
            values.push(v.re);
        }
    }
    Ok(BasisSamples {
        values,
        points: total,
        imaginary: (imaginary / if largest > R::ZERO { largest } else { R::ONE }).report(),
    })
}

/// The packed pairs `(p, r)`, `p >= r`, of `n` functions in the order of [`PairColumns`], and the
/// departures of the integrals read so far from real symmetric ones: the columns' projection.
struct Packing {
    n: usize,
    indices: Vec<(usize, usize)>,
    /// The largest imaginary part and the largest `|(pr|qs) - (pr|sq)|` the columns read so far
    /// left before their projection onto real symmetric integrals.
    departures: std::sync::Mutex<(f64, f64)>,
}

impl Packing {
    fn new(n: usize) -> Self {
        Self {
            n,
            indices: (0..n).flat_map(|p| (0..=p).map(move |r| (p, r))).collect(),
            departures: std::sync::Mutex::new((0., 0.)),
        }
    }

    fn departures(&self) -> (f64, f64) {
        *self.departures.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn note(&self, imaginary: f64, asymmetry: f64) {
        let mut seen = self.departures.lock().unwrap_or_else(|e| e.into_inner());
        seen.0 = seen.0.max(imaginary);
        seen.1 = seen.1.max(asymmetry);
    }

    fn pivot(&self, pivot: usize) -> Result<(usize, usize)> {
        self.indices
            .get(pivot)
            .copied()
            .ok_or_else(|| invalid("a Coulomb pivot is out of range"))
    }

    /// The real parts of the diagonal `(pr|pr)` of every packed pair.
    fn diagonal<R: Real>(&self, values: &[Complex<R>]) -> Vec<R> {
        let imaginary = values.iter().fold(0f64, |a, v| a.max(v.im.mag().report()));
        self.note(imaginary, 0.);
        values.iter().map(|v| v.re).collect()
    }

    /// The packed real symmetric column from `values[q * n + s]`, `(pr|qs)` of one pivot.
    fn column<R: Real>(&self, values: &[Complex<R>]) -> Vec<R> {
        let n = self.n;
        let (mut imaginary, mut asymmetry) = (0f64, 0f64);
        let column = self
            .indices
            .iter()
            .map(|&(q, s)| {
                let (a, b) = (values[q * n + s], values[s * n + q]);
                imaginary = imaginary.max(a.im.mag().report()).max(b.im.mag().report());
                asymmetry = asymmetry.max((a.re - b.re).mag().report());
                R::constant(0.5) * (a.re + b.re)
            })
            .collect();
        self.note(imaginary, asymmetry);
        column
    }
}

/// The one-center remainder the columns of a supercell leave out, as signed rank-one pair terms
/// ([`super::pairs::onsite_factors`]), reserved through `ctx`.
fn onsite_correction<R: PeriodicReal>(
    ctx: &mandacaru_math::Context,
    setup: &response::setup::Setup,
    cell: &Cell,
    pairs: &Pairs<R>,
) -> Result<mandacaru_paw::pair_leaves::PairCorrection> {
    let (factors, weights) = super::pairs::onsite_factors(ctx, setup, cell, pairs)?;
    let memory = ctx.reserve(product(&[factors.len().max(1), pairs.n, pairs.n, 8])?)?;
    // The leaves are stored widened (exactly) in float64: each is rounded once into the scalar
    // of a contraction.
    Ok(mandacaru_paw::pair_leaves::PairCorrection::dense_only(
        weights
            .into_iter()
            .zip(factors)
            .map(|(w, f)| (w.report(), f.map(|v| v.report())))
            .collect(),
        memory,
    ))
}

/// The PAW pair Coulomb integrals of the functions of a real frame, read one Cholesky column at a
/// time ([`PairColumns`]) and streamed: the `n` functions are held on the supercell grid, not the
/// `n^2` transforms of their products, and each column `(pr|..)` forms its left density's
/// transform and takes one product over the grid with every right pair ([`super::streamed`]), so
/// neither the `n^4` tensor nor the pair transforms are ever formed. The columns carry the smooth
/// products and the compensation charges, a positive semidefinite Coulomb form; the one-center
/// remainder, which is not one (the N2 chain's pair matrix has eigenvalues down to -4.7e-6 Ha with
/// it), is [`BasisCoulomb::onsite`].
pub struct BasisCoulomb<R: PeriodicReal = f64> {
    engine: SupercellEngine<R>,
    streamed: Streamed<'static, R>,
    packing: Packing,
    /// `<phi_p|S|phi_q>` from the grid and the projectors: the identity for an orthonormal frame.
    pub metric: DMatrix<Complex<R>>,
}

impl<R: PeriodicReal> BasisCoulomb<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The functions of the real frame `frame` (`(N m) x n`, rows `R m + mu` of the primitive
    /// functions `chi U`, `U = harmonics`) on the supercell of `size`, from the crystal's Bloch
    /// sums `points` at the mesh coordinates of its cells.
    pub fn new(
        crystal: &Crystal<R>,
        size: [usize; 3],
        points: &[KPoint<R>],
        harmonics: &DMatrix<Complex<R>>,
        frame: &DMatrix<R>,
    ) -> Result<Self> {
        let setup = SupercellEngine::setup_of(crystal)?;
        let cell = Cell::of(crystal, size)?;
        let built = functions(crystal, &cell, points, harmonics, frame)?;
        let engine = SupercellEngine::on(crystal, setup, &cell)?;
        let streamed = Streamed::new(crystal, engine.setup(), engine.grid().clone(), built)?;
        let (metric, _) = streamed.norms(engine.setup())?;
        Ok(Self {
            packing: Packing::new(frame.ncols()),
            engine,
            streamed,
            metric,
        })
    }

    /// The grid tables and the setup these columns are built on: handed to the force engine
    /// ([`two_body_gradient`]) of the same supercell, which then builds neither.
    pub fn engine(&self) -> SupercellEngine<R> {
        self.engine.clone()
    }

    /// The one-center remainder the columns leave out, as signed rank-one pair terms
    /// ([`super::pairs::onsite_factors`]).
    pub fn onsite(&self) -> Result<mandacaru_paw::pair_leaves::PairCorrection> {
        onsite_correction(
            self.streamed.context(),
            self.engine.setup(),
            self.streamed.cell(),
            self.streamed.charges(),
        )
    }

    /// Contracts the Lowdin-frame pivot-pair derivatives `sum_s [(phi_c phi_{b_s} | kappa_s) e_a_s
    /// + (phi_c phi_{a_s} | kappa_s) e_b_s]` into the `m x m` matrix `M^low` (`(c, a)`), for
    /// `kappas[s]` (`m x m` symmetric in the Lowdin frame) and `pivots[s] = (a_s, b_s)`.
    pub fn pair_frame_gradient(
        &self,
        kappas: &[DMatrix<R>],
        pivots: &[(usize, usize)],
    ) -> Result<DMatrix<R>> {
        let m = self.packing.n;
        if kappas.len() != pivots.len()
            || kappas.iter().any(|k| k.shape() != (m, m))
            || pivots.iter().any(|&(a, b)| a >= m || b >= m)
        {
            return Err(invalid(
                "the pair-frame kernels and pivots must match the Lowdin basis",
            ));
        }
        let mut out = DMatrix::<R>::zeros(m, m);
        if kappas.is_empty() {
            return Ok(out);
        }
        let mut row_pos = vec![usize::MAX; m * m];
        for start in (0..kappas.len()).step_by(FORM_BLOCK) {
            let end = (start + FORM_BLOCK).min(kappas.len());
            let batch = end - start;
            let weights: Vec<Vec<Complex<R>>> = kappas[start..end]
                .iter()
                .map(|k| {
                    let mut w = Vec::with_capacity(m * m);
                    for p in 0..m {
                        for q in 0..m {
                            w.push(Complex::new(k[(p, q)], R::ZERO));
                        }
                    }
                    w
                })
                .collect();
            let potentials = self.streamed.potentials(&weights)?;
            let mut rows = Vec::new();
            for &(a, b) in &pivots[start..end] {
                for c in 0..m {
                    for d in [a, b] {
                        let idx = c * m + d;
                        if row_pos[idx] == usize::MAX {
                            row_pos[idx] = rows.len();
                            rows.push(idx);
                        }
                    }
                }
            }
            let values = self
                .streamed
                .contracted_without_onsite(&rows, &weights, &potentials)?;
            for (f, &(a, b)) in pivots[start..end].iter().enumerate() {
                for c in 0..m {
                    let pos_cb = row_pos[c * m + b];
                    let pos_ca = row_pos[c * m + a];
                    out[(c, a)] += values[pos_cb * batch + f].re;
                    out[(c, b)] += values[pos_ca * batch + f].re;
                }
            }
            for &idx in &rows {
                row_pos[idx] = usize::MAX;
            }
        }
        Ok(out)
    }
}

impl<R: PeriodicReal> PairColumns<R> for BasisCoulomb<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    fn m(&self) -> usize {
        self.packing.n
    }

    fn departures(&self) -> (f64, f64) {
        self.packing.departures()
    }

    fn diagonal(&self) -> Result<Vec<R>> {
        Ok(self
            .packing
            .diagonal(&self.streamed.diagonal(&self.packing.indices)?))
    }

    fn column(&self, pivot: usize) -> Result<Vec<R>> {
        let (p, r) = self.packing.pivot(pivot)?;
        Ok(self.packing.column(&self.streamed.column(p, r)?))
    }
}

/// The same columns from the stored pair densities of every pair (`n^2` transforms on the
/// supercell grid, [`super::pairs::coulomb_rows`]): the reference the streamed [`BasisCoulomb`]
/// is gated against (`paw_supercell_columns`), `n^2 x points x 16` bytes where the streamed
/// columns hold `n x points x 16`.
pub struct StoredColumns<R: PeriodicReal = f64> {
    context: mandacaru_math::Context,
    setup: response::setup::Setup,
    cell: Cell,
    pairs: Pairs<R>,
    packing: Packing,
    /// `<phi_p|S|phi_q>` from the stored pairs ([`Pairs::norms`]).
    pub metric: DMatrix<Complex<R>>,
}

impl<R: PeriodicReal> StoredColumns<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The pair densities of the functions of `frame` (arguments as [`BasisCoulomb::new`]).
    pub fn new(
        crystal: &Crystal<R>,
        size: [usize; 3],
        points: &[KPoint<R>],
        harmonics: &DMatrix<Complex<R>>,
        frame: &DMatrix<R>,
    ) -> Result<Self> {
        let setup = response::setup::Setup::new(crystal)?;
        let cell = Cell::of(crystal, size)?;
        let built = functions(crystal, &cell, points, harmonics, frame)?;
        let n = frame.ncols();
        let modes: Vec<Mode> = (0..n).map(|at| Mode { at, cell: [0; 3] }).collect();
        let pairs = Pairs::new(crystal, &setup, &cell, &built, &modes)?;
        let (metric, _) = pairs.norms(&setup, &cell)?;
        Ok(Self {
            context: crystal.context.clone(),
            setup,
            cell,
            pairs,
            packing: Packing::new(n),
            metric,
        })
    }

    fn rows(&self, rows: &[usize], diagonal: bool) -> Result<Vec<Complex<R>>> {
        Ok(coulomb_rows(
            &self.context,
            &self.setup,
            &self.cell,
            Kernel::Periodic,
            (&self.pairs, &self.pairs),
            (false, false, Some(rows), diagonal),
        )?
        .values)
    }
}

impl<R: PeriodicReal> PairColumns<R> for StoredColumns<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    fn m(&self) -> usize {
        self.packing.n
    }

    fn departures(&self) -> (f64, f64) {
        self.packing.departures()
    }

    fn diagonal(&self) -> Result<Vec<R>> {
        let n = self.packing.n;
        let rows: Vec<usize> = self
            .packing
            .indices
            .iter()
            .map(|&(p, r)| p * n + r)
            .collect();
        Ok(self.packing.diagonal(&self.rows(&rows, true)?))
    }

    fn column(&self, pivot: usize) -> Result<Vec<R>> {
        let (p, r) = self.packing.pivot(pivot)?;
        Ok(self
            .packing
            .column(&self.rows(&[p * self.packing.n + r], false)?))
    }
}

/// The one-center Hartree-Fock correction of the crystal's projector operator, `P x P` in its
/// projector layout (block diagonal by atom, diagonal in `m`): the molecular PAW Hartree-Fock
/// one-center operator less the dataset's coupling `D_ion` (which `fixed(k)` holds, screened by
/// the reference atom for Kohn-Sham), `-xc - Delta W . reference + X_core` per channel
/// (`paw::atom_terms::hartree_fock_onsite_channels`): the reference atom's one-center screening
/// replaced by the interaction of the electrons themselves, and the frozen core's exchange with the
/// valence. One owner with the molecule's Hartree-Fock Hamiltonian, which refuses the same cores.
pub fn hartree_fock_onsite<R: crate::real::PeriodicReal>(
    crystal: &Crystal<R>,
) -> Result<DMatrix<Complex<R>>> {
    let ctx = &crystal.context;
    let setup = response::setup::Setup::new(crystal)?;
    let p = crystal.p;
    let owners = setup.projector_atoms();
    let labels = setup.projector_labels();
    let mut out = DMatrix::<Complex<R>>::zeros(p, p);
    let mut cache: std::collections::BTreeMap<
        usize,
        Vec<mandacaru_paw::atom_terms::HartreeFockChannel>,
    > = Default::default();
    for atom in 0..setup.sites().atoms.len() {
        let key = setup.species()[atom];
        if let std::collections::btree_map::Entry::Vacant(entry) = cache.entry(key) {
            entry.insert(mandacaru_paw::atom_terms::hartree_fock_onsite_channels(
                ctx,
                setup.dataset(atom),
            )?);
        }
        let channels = &cache[&key];
        let own: Vec<usize> = (0..p).filter(|j| owners[*j] == atom).collect();
        for &i in &own {
            for &j in &own {
                let ((li, mi, ri), (lj, mj, rj)) = (labels[i], labels[j]);
                if li != lj || mi != mj {
                    continue;
                }
                let channel = channels.iter().find(|c| c.l == li).ok_or_else(|| {
                    invalid("a projector channel has no Hartree-Fock one-center block")
                })?;
                out[(i, j)] = Complex::new(R::constant(channel.onsite[(ri, rj)]), R::ZERO);
            }
        }
    }
    Ok(out)
}

/// `sum_cd Delta W_abcd reference_cd` of every atom in the crystal's projector layout (`P x P`):
/// the reference atom's one-center Hartree potential through the one-center remainder the
/// two-body integrals add ([`super::pairs`]), against which the molecule's own (inside
/// [`hartree_fock_onsite`]) is audited.
pub fn reference_hartree(crystal: &Crystal) -> Result<DMatrix<C64>> {
    use mandacaru_paw::{onecenter::Basis, onecenter::Projector};
    let ctx = &crystal.context;
    let setup = response::setup::Setup::new(crystal)?;
    let p = crystal.p;
    let owners = setup.projector_atoms();
    let labels = setup.projector_labels();
    let mut out = DMatrix::<C64>::zeros(p, p);
    for atom in 0..setup.sites().atoms.len() {
        let own: Vec<usize> = (0..p).filter(|j| owners[*j] == atom).collect();
        let channels =
            mandacaru_paw::atom_terms::hartree_fock_onsite_channels(ctx, setup.dataset(atom))?;
        let projectors: Vec<Projector> = own
            .iter()
            .map(|&j| Projector {
                l: labels[j].0,
                m: labels[j].1,
                index: labels[j].2,
                real: false,
            })
            .collect();
        let w =
            super::pairs::coulomb_symmetrized(&mandacaru_paw::onecenter_dataset::onsite_remainder(
                ctx,
                setup.dataset(atom),
                Basis::Raw,
                &projectors,
            )?);
        let n = own.len();
        let reference = DMatrix::from_fn(n, n, |a, b| {
            let (pa, pb) = (&projectors[a], &projectors[b]);
            if pa.l != pb.l || pa.m != pb.m {
                return C64::default();
            }
            match channels.iter().find(|c| c.l == pa.l) {
                Some(ch) => C64::new(ch.reference[(pa.index, pb.index)], 0.),
                None => C64::default(),
            }
        });
        for a in 0..n {
            for b in 0..n {
                let mut sum = C64::default();
                for c in 0..n {
                    for d in 0..n {
                        sum += w.data[((a * n + b) * n + c) * n + d] * reference[(c, d)];
                    }
                }
                out[(own[a], own[b])] = sum;
            }
        }
    }
    Ok(out)
}
