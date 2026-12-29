//! Bounded tiled projection of a local field into a real orbital basis.
use super::gemm::{self, MatrixMut, MatrixRef};
use super::storage::{ComplexTiles, TILE};
use crate::{product, Buffer, Context, Error, Real, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::{Complex, Complex64 as C64};

/// The float32 names of the generic projections, kept until their callers name the precision
/// by type.
pub type PointAccumulatorF32 = PointAccumulator<f32>;
pub type RealProjectorF32<'a> = RealProjector<'a, f32>;
/// [`real_projector_bytes`] at float32.
pub fn real_projector_bytes_f32(orbitals: usize, points: usize) -> usize {
    real_projector_bytes::<f32>(orbitals, points)
}

/// Whether every value is finite, in the precision of the values.
fn all_finite<T: Real>(values: &[T]) -> bool {
    values.iter().all(|v| v.is_finite_value())
}

/// A running sum of many terms in the scalar `R`: the plain running sum at float64 (bit for bit),
/// a Neumaier-compensated one at a scalar whose long series are compensated
/// ([`Real::COMPENSATED_SERIES`], float32), where the plain sum of tens of thousands of
/// quadrature terms loses tens of epsilons.
#[derive(Clone, Copy)]
pub struct Series<R: Real> {
    sum: R,
    lost: R,
}
impl<R: Real> Series<R> {
    /// The empty sum.
    pub fn new() -> Self {
        Self {
            sum: R::ZERO,
            lost: R::ZERO,
        }
    }
    /// Add `term`.
    #[inline]
    pub fn add(&mut self, term: R) {
        if R::COMPENSATED_SERIES {
            let total = self.sum + term;
            self.lost += if self.sum.mag() >= term.mag() {
                (self.sum - total) + term
            } else {
                (term - total) + self.sum
            };
            self.sum = total;
        } else {
            self.sum += term;
        }
    }
    /// The sum of the terms added.
    pub fn value(&self) -> R {
        self.sum + self.lost
    }
}
impl<R: Real> Default for Series<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// The sum of a long series of terms (a quadrature over the points of a grid): the iterator's own
/// sum at float64, bit for bit, and a [`Series`] where [`Real::COMPENSATED_SERIES`] holds. A
/// plain float32 sum over 1e5 points of a heavy atom's density is off by 1e-3 electrons and its
/// Hartree energy by 0.06 Ha.
pub fn long_sum<R: Real + std::iter::Sum>(terms: impl Iterator<Item = R>) -> R {
    if !R::COMPENSATED_SERIES {
        return terms.sum();
    }
    let mut series = Series::new();
    for term in terms {
        series.add(term);
    }
    series.value()
}

/// A bounded sum of outer products of streamed quadrature samples, in the precision `T`. Matrix
/// products retain signed weights and do not change the integration rule.
///
/// At a scalar whose long series are compensated ([`Real::COMPENSATED_SERIES`], float32) the
/// samples are summed in short tiles, each tile's product is added to the running matrix with a
/// Neumaier compensation, and the compensation joins the matrix at [`Self::finish`]: a sum of
/// tens of thousands of products keeps a few epsilons of error instead of the tens a long
/// float32 dot product and a plain running sum lose. Float64 keeps its tiles and its plain sum,
/// bit for bit.
pub struct PointAccumulator<T: Real = f64> {
    context: Context,
    rows: usize,
    columns: usize,
    tile: usize,
    filled: usize,
    left: Buffer<T>,
    right: Buffer<T>,
    matrix: Buffer<T>,
    /// The product of one tile and the running compensation (compensated scalars only).
    compensation: Option<(Buffer<T>, Buffer<T>)>,
}
impl<T: Real> PointAccumulator<T> {
    /// The points of a tile: 2048, and 128 for a compensated scalar (a tile's own dot product is
    /// then short, and the tiles are added with the compensation).
    fn tile() -> usize {
        if T::COMPENSATED_SERIES {
            128
        } else {
            2048
        }
    }
    /// The bytes of an accumulator of `rows x columns`: the two tiles of samples and the matrix,
    /// and for a compensated scalar the tile's product and the compensation.
    pub fn bytes(rows: usize, columns: usize) -> Result<usize> {
        let tile = Self::tile();
        let matrices = if T::COMPENSATED_SERIES { 3 } else { 1 };
        product(&[rows + columns, tile, size_of::<T>()])?
            .checked_add(product(&[rows, columns, matrices, size_of::<T>()])?)
            .ok_or(Error::Overflow)
    }
    pub fn new(ctx: &Context, rows: usize, columns: usize) -> Result<Self> {
        let tile = Self::tile();
        Ok(Self {
            context: ctx.clone(),
            rows,
            columns,
            tile,
            filled: 0,
            left: ctx.allocate(product(&[rows, tile])?)?,
            right: ctx.allocate(product(&[columns, tile])?)?,
            matrix: ctx.allocate(product(&[rows, columns])?)?,
            compensation: if T::COMPENSATED_SERIES {
                Some((
                    ctx.allocate(product(&[rows, columns])?)?,
                    ctx.allocate(product(&[rows, columns])?)?,
                ))
            } else {
                None
            },
        })
    }
    pub fn push(&mut self, left: &[T], right: &[T]) -> Result<()> {
        if left.len() != self.rows
            || right.len() != self.columns
            || !all_finite(left)
            || !all_finite(right)
        {
            return Err(Error::Invalid(
                "quadrature sample dimensions or values disagree with the accumulator".into(),
            ));
        }
        if left.iter().all(|v| *v == T::ZERO) || right.iter().all(|v| *v == T::ZERO) {
            return Ok(());
        }
        self.left.as_mut_slice()[self.filled * self.rows..(self.filled + 1) * self.rows]
            .copy_from_slice(left);
        for (j, &value) in right.iter().enumerate() {
            self.right.as_mut_slice()[self.filled + j * self.tile] = value;
        }
        self.filled += 1;
        if self.filled == self.tile {
            self.flush()?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        if self.filled == 0 {
            return Ok(());
        }
        let (left, right) = (
            MatrixRef {
                values: self.left.as_slice(),
                rows: self.rows,
                columns: self.filled,
                leading: self.rows,
            },
            MatrixRef {
                values: self.right.as_slice(),
                rows: self.filled,
                columns: self.columns,
                leading: self.tile,
            },
        );
        if let Some((product, residual)) = self.compensation.as_mut() {
            gemm::multiply_in(
                &self.context,
                false,
                left,
                right,
                MatrixMut {
                    values: product.as_mut_slice(),
                    rows: self.rows,
                    columns: self.columns,
                    leading: self.rows,
                },
                T::ONE,
                T::ZERO,
            )?;
            // Neumaier: the rounding of each addition is kept and added at the end.
            for ((sum, residual), &term) in self
                .matrix
                .as_mut_slice()
                .iter_mut()
                .zip(residual.as_mut_slice())
                .zip(product.as_slice())
            {
                let total = *sum + term;
                *residual += if sum.mag() >= term.mag() {
                    (*sum - total) + term
                } else {
                    (term - total) + *sum
                };
                *sum = total;
            }
        } else {
            gemm::multiply_in(
                &self.context,
                false,
                left,
                right,
                MatrixMut {
                    values: self.matrix.as_mut_slice(),
                    rows: self.rows,
                    columns: self.columns,
                    leading: self.rows,
                },
                T::ONE,
                T::ONE,
            )?;
        }
        self.filled = 0;
        Ok(())
    }
    pub fn finish(mut self) -> Result<Buffer<T>> {
        self.flush()?;
        if let Some((_, residual)) = self.compensation.take() {
            for (sum, &kept) in self
                .matrix
                .as_mut_slice()
                .iter_mut()
                .zip(residual.as_slice())
            {
                *sum += kept;
            }
        }
        if !all_finite(self.matrix.as_slice()) {
            return Err(Error::Invalid(
                "quadrature contraction must contain only finite values".into(),
            ));
        }
        Ok(self.matrix)
    }
}

/// Projection of a local field into real orbitals, row-major `(orbitals, points)`, in the
/// precision `T` of the samples: the products and their sums are all of that type (at float32 the
/// products go through [`gemm::multiply_in`], so a tile large enough runs on the device). The
/// tiling, the fixed groups and the order of their sums do not depend on the precision or on the
/// thread count.
pub struct RealProjector<'a, T: Real = f64> {
    context: Context,
    samples: &'a [T],
    orbitals: usize,
    points: usize,
    tile: usize,
    workers: Vec<RealWorkspace<T>>,
    matrix: Buffer<T>,
}
struct RealWorkspace<T: Real> {
    context: Context,
    left: Buffer<T>,
    right: Buffer<T>,
    matrix: Buffer<T>,
    _packing: Reservation,
}
struct RealTile<'a, T> {
    samples: &'a [T],
    field: &'a [T],
    orbitals: usize,
    points: usize,
    tile: usize,
    begin: usize,
    end: usize,
}
impl<T> Clone for RealTile<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for RealTile<'_, T> {}
impl<T: Real> RealWorkspace<T> {
    fn compute(&mut self, input: RealTile<'_, T>) -> Result<()> {
        let RealTile {
            samples,
            field,
            orbitals: m,
            points,
            tile,
            begin,
            end,
        } = input;
        self.matrix.as_mut_slice().fill(T::ZERO);
        for start in (begin..end).step_by(tile) {
            let count = tile.min(end - start);
            for a in 0..m {
                for k in 0..count {
                    let value = samples[a * points + start + k];
                    self.left.as_mut_slice()[k * m + a] = value;
                    self.right.as_mut_slice()[a * tile + k] = value * field[start + k];
                }
            }
            gemm::multiply_in(
                &self.context,
                false,
                MatrixRef {
                    values: self.left.as_slice(),
                    rows: m,
                    columns: count,
                    leading: m,
                },
                MatrixRef {
                    values: self.right.as_slice(),
                    rows: count,
                    columns: m,
                    leading: tile,
                },
                MatrixMut {
                    values: self.matrix.as_mut_slice(),
                    rows: m,
                    columns: m,
                    leading: m,
                },
                T::ONE,
                T::ONE,
            )?;
        }
        Ok(())
    }
}

/// Local scalar-field projection into complex Bloch orbitals. Real GEMMs
/// accumulate both components without allocating a grid-sized pair tensor. The orbital stack is
/// read one grid tile at a time ([`ComplexTiles`]), so a stack on disk is never materialized: a
/// tile is the `orbitals x TILE` block the products consume anyway. The samples, the field, the
/// products and their sums are all in the precision `T`; the products go through
/// [`gemm::multiply_in`], so a tile large enough runs on the device in float32.
pub struct ComplexProjector<'a, S: ComplexTiles<T> + ?Sized = [C64], T: Real = f64> {
    context: Context,
    samples: &'a S,
    scratch: ProjectionScratch<T>,
}

/// The buffers of a projection into complex orbitals and the loop that fills them, shared by
/// [`ComplexProjector`] (one stack) and [`ComplexProjectorWorkspace`] (a stack per call).
struct ProjectionScratch<T: Real> {
    orbitals: usize,
    points: usize,
    tile: usize,
    staged: Buffer<Complex<T>>,
    left: Buffer<T>,
    right: Buffer<T>,
    real: Buffer<T>,
    imaginary: Buffer<T>,
    matrix: Buffer<Complex<T>>,
    _packing: Reservation,
}
impl<T: Real> ProjectionScratch<T> {
    /// The bytes [`ProjectionScratch::new`] allocates and reserves, less the `staged` tile.
    fn bytes(orbitals: usize, points: usize) -> Result<usize> {
        let tile = points.min(TILE);
        let (scalar, complex) = (std::mem::size_of::<T>(), std::mem::size_of::<Complex<T>>());
        product(&[orbitals, tile, 2 * scalar + complex])?
            .checked_add(product(&[orbitals, orbitals, 2 * scalar + complex])?)
            .ok_or(Error::Overflow)
    }
    fn new(ctx: &Context, orbitals: usize, points: usize, staged: usize) -> Result<Self> {
        let tile = points.min(TILE);
        Ok(Self {
            orbitals,
            points,
            tile,
            staged: ctx.allocate(staged)?,
            left: ctx.allocate(product(&[orbitals, tile])?)?,
            right: ctx.allocate(product(&[orbitals, tile])?)?,
            real: ctx.allocate(product(&[orbitals, orbitals])?)?,
            imaginary: ctx.allocate(product(&[orbitals, orbitals])?)?,
            matrix: ctx.allocate(product(&[orbitals, orbitals])?)?,
            _packing: ctx.reserve(product(&[
                orbitals,
                tile,
                std::mem::size_of::<Complex<T>>(),
            ])?)?,
        })
    }
    /// Column-major matrix `sum_k conj(phi[a,k]) field[k] phi[b,k]` of the tiled stack `samples`.
    fn project<S: ComplexTiles<T> + ?Sized>(
        &mut self,
        ctx: &Context,
        samples: &S,
        field: &[T],
    ) -> Result<&[Complex<T>]> {
        let m = self.orbitals;
        self.real.as_mut_slice().fill(T::ZERO);
        self.imaginary.as_mut_slice().fill(T::ZERO);
        for start in (0..self.points).step_by(self.tile) {
            let count = self.tile.min(self.points - start);
            let tile = samples.tile(
                m,
                self.points,
                start,
                count,
                &mut self.staged.as_mut_slice()[..],
            )?;
            for (left_imag, right_imag, imaginary, sign) in [
                (false, false, false, T::ONE),
                (true, true, false, T::ONE),
                (false, true, true, T::ONE),
                (true, false, true, -T::ONE),
            ] {
                for a in 0..m {
                    let row = tile.row(a);
                    for k in 0..count {
                        let sample = row[k];
                        self.left.as_mut_slice()[k * m + a] =
                            if left_imag { sample.im } else { sample.re };
                        self.right.as_mut_slice()[a * self.tile + k] =
                            (if right_imag { sample.im } else { sample.re }) * field[start + k];
                    }
                }
                let target = if imaginary {
                    &mut self.imaginary
                } else {
                    &mut self.real
                };
                gemm::multiply_in(
                    ctx,
                    false,
                    MatrixRef {
                        values: self.left.as_slice(),
                        rows: m,
                        columns: count,
                        leading: m,
                    },
                    MatrixRef {
                        values: self.right.as_slice(),
                        rows: count,
                        columns: m,
                        leading: self.tile,
                    },
                    MatrixMut {
                        values: target.as_mut_slice(),
                        rows: m,
                        columns: m,
                        leading: m,
                    },
                    sign,
                    T::ONE,
                )?;
            }
        }
        for (i, value) in self.matrix.as_mut_slice().iter_mut().enumerate() {
            *value = Complex::new(self.real.as_slice()[i], self.imaginary.as_slice()[i]);
        }
        Ok(self.matrix.as_slice())
    }
}
impl<'a, T: Real> ComplexProjector<'a, [Complex<T>], T> {
    /// A projector over samples held in memory, row-major `(orbitals, points)`.
    pub fn new(
        ctx: &Context,
        samples: &'a [Complex<T>],
        orbitals: usize,
        points: usize,
    ) -> Result<Self> {
        Self::streaming(ctx, samples, orbitals, points)
    }
}
impl<'a, S: ComplexTiles<T> + ?Sized, T: Real> ComplexProjector<'a, S, T> {
    /// A projector over any tiled stack, row-major `(orbitals, points)`: resident or on disk.
    pub fn streaming(
        ctx: &Context,
        samples: &'a S,
        orbitals: usize,
        points: usize,
    ) -> Result<Self> {
        if orbitals == 0
            || points == 0
            || samples.len() != product(&[orbitals, points])?
            || !samples.finite()
        {
            return Err(Error::Invalid(
                "complex orbital samples have inconsistent dimensions or values".into(),
            ));
        }
        let staged = samples.scratch_len(orbitals, points.min(TILE));
        Ok(Self {
            context: ctx.clone(),
            samples,
            scratch: ProjectionScratch::new(ctx, orbitals, points, staged)?,
        })
    }
    /// Column-major matrix `sum_k conj(phi[a,k]) field[k] phi[b,k]`.
    pub fn project(&mut self, field: &[T]) -> Result<&[Complex<T>]> {
        if field.len() != self.scratch.points {
            return Err(Error::Invalid(
                "local field does not match the complex orbital grid".into(),
            ));
        }
        if !all_finite(field) {
            return Err(Error::Invalid(
                "local field must contain only finite values".into(),
            ));
        }
        self.scratch.project(&self.context, self.samples, field)
    }
}

/// Pre-allocated reusable workspace for projecting local scalar fields into complex Bloch orbitals
/// across multiple k-points and SCF iterations without repeated heap allocations, in the
/// precision `T` (float64 unless named): the products go through [`gemm::multiply_in`], so a tile
/// large enough runs on the device in float32.
pub struct ComplexProjectorWorkspace<T: Real = f64> {
    context: Context,
    scratch: ProjectionScratch<T>,
}
impl<T: Real> ComplexProjectorWorkspace<T> {
    /// The bytes [`ComplexProjectorWorkspace::new`] allocates and reserves.
    pub fn bytes(orbitals: usize, points: usize) -> Result<usize> {
        ProjectionScratch::<T>::bytes(orbitals, points)?
            .checked_add(product(&[
                orbitals,
                points.min(TILE),
                std::mem::size_of::<Complex<T>>(),
            ])?)
            .ok_or(Error::Overflow)
    }
    pub fn new(ctx: &Context, orbitals: usize, points: usize) -> Result<Self> {
        if orbitals == 0 || points == 0 {
            return Err(Error::Invalid(
                "complex orbital dimensions must be nonzero".into(),
            ));
        }
        let staged = product(&[orbitals, points.min(TILE)])?;
        Ok(Self {
            context: ctx.clone(),
            scratch: ProjectionScratch::new(ctx, orbitals, points, staged)?,
        })
    }

    /// Column-major matrix `sum_k conj(phi[a,k]) field[k] phi[b,k]`.
    pub fn project<S: ComplexTiles<T> + ?Sized>(
        &mut self,
        samples: &S,
        field: &[T],
    ) -> Result<&[Complex<T>]> {
        if field.len() != self.scratch.points {
            return Err(Error::Invalid(
                "local field does not match the complex orbital grid".into(),
            ));
        }
        if !all_finite(field) {
            return Err(Error::Invalid(
                "local field must contain only finite values".into(),
            ));
        }
        self.scratch.project(&self.context, samples, field)
    }
}

/// Grid diagonal `phi^T D conj(phi)` for a Hermitian density matrix.
/// Tiled real products retain complex coherence, including imaginary D.
pub fn hermitian_density<T: Real>(
    ctx: &Context,
    samples: &[Complex<T>],
    matrix: &DMatrix<Complex<T>>,
    points: usize,
) -> Result<Buffer<T>> {
    hermitian_density_tiles(ctx, samples, matrix, points)
}

/// [`hermitian_density`] over a tiled stack: the samples are read one tile at a time (a stack on
/// disk is never materialized). Each tile runs only the products its own values need: a tile of
/// real samples skips the imaginary ones, which add exact zeros to the same sums.
pub fn hermitian_density_tiles<T: Real, S: ComplexTiles<T> + ?Sized>(
    ctx: &Context,
    samples: &S,
    matrix: &DMatrix<Complex<T>>,
    points: usize,
) -> Result<Buffer<T>> {
    let mut density = ctx.allocate::<T>(points)?;
    hermitian_density_tiles_accumulate(
        ctx,
        samples,
        matrix,
        points,
        T::ONE,
        density.as_mut_slice(),
    )?;
    Ok(density)
}

/// Accumulate [`hermitian_density_tiles`] directly into an existing buffer scaled by `weight`.
pub fn hermitian_density_tiles_accumulate<T: Real, S: ComplexTiles<T> + ?Sized>(
    ctx: &Context,
    samples: &S,
    matrix: &DMatrix<Complex<T>>,
    points: usize,
    weight: T,
    out: &mut [T],
) -> Result<()> {
    if out.len() != points {
        return Err(Error::Invalid(
            "complex density projection has invalid dimensions or values".into(),
        ));
    }
    hermitian_density_tiles_accumulate_range(ctx, samples, matrix, points, weight, 0, out)
}

/// The tile width of a grid of `points`: the unit [`hermitian_density_tiles_accumulate_range`]
/// splits the grid by.
pub fn density_tile(points: usize) -> usize {
    points.min(TILE)
}

/// [`hermitian_density_tiles_accumulate`] on the points `first..first + out.len()` of the grid
/// only, `out` holding those points. The range is made of whole tiles of the grid
/// ([`density_tile`]), each computed exactly as the whole-grid call computes it: a grid split
/// into ranges gets the same values, bit for bit, as the grid in one call.
pub fn hermitian_density_tiles_accumulate_range<T: Real, S: ComplexTiles<T> + ?Sized>(
    ctx: &Context,
    samples: &S,
    matrix: &DMatrix<Complex<T>>,
    points: usize,
    weight: T,
    first: usize,
    out: &mut [T],
) -> Result<()> {
    let m = matrix.nrows();
    let end = first.checked_add(out.len()).ok_or(Error::Overflow)?;
    let whole_tiles = points > 0
        && first % density_tile(points) == 0
        && (end == points || out.len() % density_tile(points) == 0);
    if m == 0
        || matrix.ncols() != m
        || points == 0
        || samples.len() != product(&[m, points])?
        || !samples.finite()
        || matrix
            .iter()
            .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
        || end > points
        || !whole_tiles
    {
        return Err(Error::Invalid(
            "complex density projection has invalid dimensions or values".into(),
        ));
    }
    let modulus = |v: Complex<T>| v.re.hyp(v.im);
    let scale = matrix
        .iter()
        .map(|&v| modulus(v))
        .fold(T::ONE, |largest, v| if v > largest { v } else { largest });
    if (0..m).any(|a| {
        (0..m)
            .any(|b| modulus(matrix[(a, b)] - matrix[(b, a)].conj()) > T::ADJOINT_TOLERANCE * scale)
    }) {
        return Err(Error::Invalid(
            "grid density needs a Hermitian matrix".into(),
        ));
    }
    let tile = points.min(TILE);
    let mut staged = ctx.allocate::<Complex<T>>(samples.scratch_len(m, tile))?;
    let mut x = ctx.allocate::<T>(product(&[m, tile])?)?;
    let mut y = ctx.allocate::<T>(product(&[m, tile])?)?;
    let mut work = ctx.allocate::<T>(product(&[m, tile])?)?;
    let mut a = ctx.allocate::<T>(product(&[m, m])?)?;
    let mut b = ctx.allocate::<T>(product(&[m, m])?)?;
    for j in 0..m {
        for i in 0..m {
            a.as_mut_slice()[i + j * m] = matrix[(i, j)].re;
            b.as_mut_slice()[i + j * m] = matrix[(i, j)].im;
        }
    }
    let imaginary_matrix = b.as_slice().iter().any(|v| *v != T::ZERO);
    let _packing = ctx.reserve(product(&[m, tile, std::mem::size_of::<Complex<T>>()])?)?;
    for start in (first..end).step_by(tile) {
        let count = tile.min(points - start);
        let block = samples.tile(m, points, start, count, staged.as_mut_slice())?;
        let mut imaginary_samples = false;
        for j in 0..count {
            for i in 0..m {
                let value = block.row(i)[j];
                imaginary_samples |= value.im != T::ZERO;
                x.as_mut_slice()[i + j * m] = value.re;
                y.as_mut_slice()[i + j * m] = value.im;
            }
        }
        for (operator, input, contraction, factor) in [
            (a.as_slice(), x.as_slice(), x.as_slice(), T::ONE),
            (a.as_slice(), y.as_slice(), y.as_slice(), T::ONE),
            (b.as_slice(), y.as_slice(), x.as_slice(), T::constant(2.)),
        ]
        .into_iter()
        .take(if !imaginary_samples {
            1
        } else if !imaginary_matrix {
            2
        } else {
            3
        }) {
            gemm::multiply_in(
                ctx,
                false,
                MatrixRef {
                    values: operator,
                    rows: m,
                    columns: m,
                    leading: m,
                },
                MatrixRef {
                    values: input,
                    rows: m,
                    columns: count,
                    leading: m,
                },
                MatrixMut {
                    values: work.as_mut_slice(),
                    rows: m,
                    columns: count,
                    leading: m,
                },
                T::ONE,
                T::ZERO,
            )?;
            for j in 0..count {
                out[start - first + j] += weight
                    * factor
                    * (0..m)
                        .map(|i| contraction[i + j * m] * work.as_slice()[i + j * m])
                        .fold(-T::ZERO, |sum, term| sum + term);
            }
        }
    }
    Ok(())
}
/// Tiles per fixed group of [`RealProjector::project`]: the unit whose partial sums are added in
/// order, independent of the worker count.
pub const PROJECTION_GROUP_TILES: usize = 4;
/// The bytes a [`RealProjector`] of one worker reserves: its matrix, and the worker's two tiles,
/// partial matrix and packing.
pub fn real_projector_bytes<T: Real>(orbitals: usize, points: usize) -> usize {
    let tile = points.min(2048);
    let size = std::mem::size_of::<T>();
    orbitals
        .saturating_mul(orbitals)
        .saturating_mul(2 * size)
        .saturating_add(orbitals.saturating_mul(tile).saturating_mul(4 * size))
}
impl<'a, T: Real> RealProjector<'a, T> {
    pub fn new(ctx: &Context, samples: &'a [T], orbitals: usize, points: usize) -> Result<Self> {
        if orbitals == 0 || points == 0 || samples.len() != product(&[orbitals, points])? {
            return Err(Error::Invalid(
                "orbital samples have inconsistent projection dimensions".into(),
            ));
        }
        if !all_finite(samples) {
            return Err(Error::Invalid(
                "orbital samples must contain only finite values".into(),
            ));
        }
        let size = std::mem::size_of::<T>();
        let tile = points.min(2048);
        let matrix = ctx.allocate(product(&[orbitals, orbitals])?)?;
        let per_worker = product(&[orbitals, tile, 4 * size])?
            .checked_add(product(&[orbitals, orbitals, size])?)
            .ok_or(Error::Overflow)?;
        // The worker count (the width, the groups, half of the free budget) only sets the speed:
        // the groups and their order of addition are fixed (`project`).
        let count = if orbitals >= 32 && points >= 8192 {
            ctx.width()
                .min(points.div_ceil(tile * PROJECTION_GROUP_TILES))
                .min((ctx.memory_limit() - ctx.memory_used()) / per_worker / 2)
                .max(1)
        } else {
            1
        };
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            workers.push(RealWorkspace {
                context: ctx.clone(),
                left: ctx.allocate(product(&[orbitals, tile])?)?,
                right: ctx.allocate(product(&[orbitals, tile])?)?,
                matrix: ctx.allocate(product(&[orbitals, orbitals])?)?,
                _packing: ctx.reserve(product(&[orbitals, tile, 2 * size])?)?,
            });
        }
        Ok(Self {
            context: ctx.clone(),
            samples,
            orbitals,
            points,
            tile,
            workers,
            matrix,
        })
    }
    /// Factorizations can return extra scratch storage as retained columns
    /// grow, while keeping the same mathematical projection.
    pub fn release_extra_workspaces(&mut self) -> bool {
        if self.workers.len() > 1 {
            self.workers.truncate(1);
            true
        } else {
            false
        }
    }
    /// Column-major local-field matrix. Independent tiles share only immutable
    /// input; each calling-thread BLAS kernel stays single-threaded. Partial
    /// matrices are reduced in a fixed order within the owner's thread budget.
    pub fn project(&mut self, field: &[T]) -> Result<&[T]> {
        if field.len() != self.points {
            return Err(Error::Invalid(
                "local field does not match the orbital grid".into(),
            ));
        }
        if !all_finite(field) {
            return Err(Error::Invalid(
                "local field must contain only finite values".into(),
            ));
        }
        let ctx = self.context.clone();
        ctx.run(|| {
            let input = RealTile {
                samples: self.samples,
                field,
                orbitals: self.orbitals,
                points: self.points,
                tile: self.tile,
                begin: 0,
                end: self.points,
            };
            // The tiles form fixed groups of `PROJECTION_GROUP_TILES`, whatever the number of
            // workers: each group sums from zero into a worker's partial and the partials are
            // added in group order, so the matrix does not depend on the thread count or on how
            // many workers the memory budget allowed. A grid of one group is summed as one
            // worker always summed it.
            let span = self.tile * PROJECTION_GROUP_TILES;
            let groups = self.points.div_ceil(span);
            self.matrix.as_mut_slice().fill(T::ZERO);
            let count = self.workers.len();
            for wave in (0..groups).step_by(count) {
                let last = (wave + count).min(groups);
                let range = |group: usize| (group * span, ((group + 1) * span).min(self.points));
                if last - wave == 1 {
                    let (begin, end) = range(wave);
                    self.workers[0].compute(RealTile {
                        begin,
                        end,
                        ..input
                    })?;
                } else {
                    let outcomes = mandacaru_kernels::runtime::region(|scope| {
                        for (group, worker) in (wave..last).zip(self.workers.iter_mut()) {
                            let (begin, end) = range(group);
                            scope.spawn(move || {
                                worker.compute(RealTile {
                                    begin,
                                    end,
                                    ..input
                                })
                            });
                        }
                    });
                    outcomes.into_iter().collect::<Result<()>>()?;
                }
                for worker in &self.workers[..last - wave] {
                    for (to, from) in self
                        .matrix
                        .as_mut_slice()
                        .iter_mut()
                        .zip(worker.matrix.as_slice())
                    {
                        *to += *from;
                    }
                }
            }
            Ok(())
        })?;
        Ok(self.matrix.as_slice())
    }
}
