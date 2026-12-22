//! Calculation-owned sample storage with float64 accumulation views.
use crate::{product, Buffer, Context, Error, Real, Result};
use num_complex::{Complex, Complex32, Complex64};
type C64 = Complex64;
use std::ops::Deref;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    Float64,
    Float32,
}
impl Precision {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "float64" => Ok(Self::Float64),
            "float32" => Ok(Self::Float32),
            _ => Err(Error::Invalid(
                "precision must be 'float32' or 'float64'".into(),
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Float64 => "float64",
            Self::Float32 => "float32",
        }
    }
}
/// A stored real sample component. Row kernels are generic over it and widen
/// one element (or one block, see [`SampleBlocks`]) to float64 as they
/// accumulate; no operation expands a whole stack.
pub trait Sample: Copy + Default + Send + Sync + Into<f64> + 'static {
    const PRECISION: Precision;
    /// Round once from the float64 value.
    fn narrow(value: f64) -> Self;
    fn widen(self) -> f64 {
        self.into()
    }
    /// Wrap a buffer of this sample type into [`RealSamples`].
    fn into_samples(buffer: Buffer<Self>) -> RealSamples;
    /// The stored values of a stack of this type, borrowed; `None` for a stack of the other type.
    fn view(samples: &RealSamples) -> Option<&[Self]>;
    /// The stored values of a stack of this type, borrowed for writing; `None` for a stack of the
    /// other type.
    fn view_mut(samples: &mut RealSamples) -> Option<&mut [Self]>;
}
impl Sample for f64 {
    const PRECISION: Precision = Precision::Float64;
    fn narrow(value: f64) -> Self {
        value
    }
    fn into_samples(buffer: Buffer<Self>) -> RealSamples {
        RealSamples::Float64(buffer)
    }
    fn view(samples: &RealSamples) -> Option<&[Self]> {
        match samples {
            RealSamples::Float64(values) => Some(values.as_slice()),
            RealSamples::Float32(_) => None,
        }
    }
    fn view_mut(samples: &mut RealSamples) -> Option<&mut [Self]> {
        match samples {
            RealSamples::Float64(values) => Some(values.as_mut_slice()),
            RealSamples::Float32(_) => None,
        }
    }
}
impl Sample for f32 {
    const PRECISION: Precision = Precision::Float32;
    fn narrow(value: f64) -> Self {
        value as f32
    }
    fn into_samples(buffer: Buffer<Self>) -> RealSamples {
        RealSamples::Float32(buffer)
    }
    fn view(samples: &RealSamples) -> Option<&[Self]> {
        match samples {
            RealSamples::Float32(values) => Some(values.as_slice()),
            RealSamples::Float64(_) => None,
        }
    }
    fn view_mut(samples: &mut RealSamples) -> Option<&mut [Self]> {
        match samples {
            RealSamples::Float32(values) => Some(values.as_mut_slice()),
            RealSamples::Float64(_) => None,
        }
    }
}
/// Typed view of a stored stack: a kernel matches once and runs generic over
/// the component type.
#[derive(Clone, Copy)]
pub enum Rows<'a> {
    Float64(&'a [f64]),
    Float32(&'a [f32]),
}
impl<'a> Rows<'a> {
    pub fn len(&self) -> usize {
        match self {
            Self::Float64(v) => v.len(),
            Self::Float32(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The float64 storage itself, borrowed; `None` for a float32 stack. This
    /// never expands anything.
    pub fn float64(self) -> Option<&'a [f64]> {
        match self {
            Self::Float64(v) => Some(v),
            Self::Float32(_) => None,
        }
    }
}
/// Run `$body` once per stored component type with `$slice` bound to the
/// typed slice (`&[f64]` or `&[f32]`); the body widens with `f64::from`.
#[macro_export]
macro_rules! with_rows {
    ($rows:expr, |$slice:ident| $body:expr) => {
        match $rows {
            $crate::storage::Rows::Float64($slice) => $body,
            $crate::storage::Rows::Float32($slice) => $body,
        }
    };
}

/// Orbital sample stack in the calculation's precision, filled row by row.
pub enum RealSamples {
    Float64(Buffer<f64>),
    Float32(Buffer<f32>),
}
impl RealSamples {
    /// A zero stack of `len` values: the precision is a construction argument.
    pub fn zeros(ctx: &Context, precision: Precision, len: usize) -> Result<Self> {
        Ok(match precision {
            Precision::Float64 => Self::Float64(ctx.allocate::<f64>(len)?),
            Precision::Float32 => Self::Float32(ctx.allocate::<f32>(len)?),
        })
    }
    /// A stack rounded once from float64 values.
    pub fn from_slice(ctx: &Context, precision: Precision, values: &[f64]) -> Result<Self> {
        let mut out = Self::zeros(ctx, precision, values.len())?;
        out.fill_range(0, values)?;
        Ok(out)
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Float64(v) => v.as_slice().len(),
            Self::Float32(v) => v.as_slice().len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn precision(&self) -> Precision {
        match self {
            Self::Float64(_) => Precision::Float64,
            Self::Float32(_) => Precision::Float32,
        }
    }
    pub fn value(&self, index: usize) -> f64 {
        match self {
            Self::Float64(values) => values.as_slice()[index],
            Self::Float32(values) => f64::from(values.as_slice()[index]),
        }
    }
    pub fn rows(&self) -> Rows<'_> {
        match self {
            Self::Float64(v) => Rows::Float64(v.as_slice()),
            Self::Float32(v) => Rows::Float32(v.as_slice()),
        }
    }
    /// Round `values` once into the stack starting at `offset` (a value of the stored type is
    /// copied, one of the wider type rounded, one of the narrower widened exactly). A value that
    /// is not finite, or leaves the finite range of float32, is refused.
    pub fn fill_range<T: Real>(&mut self, offset: usize, values: &[T]) -> Result<()> {
        let end = offset
            .checked_add(values.len())
            .filter(|end| *end <= self.len())
            .ok_or_else(|| Error::Invalid("sample range is out of bounds".into()))?;
        match self {
            Self::Float64(to) => {
                if values.iter().any(|v| !v.is_finite_value()) {
                    return Err(Error::Invalid("orbital samples must be finite".into()));
                }
                for (to, &from) in to.as_mut_slice()[offset..end].iter_mut().zip(values) {
                    *to = from.report();
                }
            }
            Self::Float32(to) => {
                for (to, &from) in to.as_mut_slice()[offset..end].iter_mut().zip(values) {
                    *to = from.report() as f32;
                    if !to.is_finite() {
                        return Err(Error::Invalid(
                            "orbital samples exceed the finite range of float32".into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    /// Row `row` of a stack with `points` values per row.
    pub fn fill_row<T: Real>(&mut self, row: usize, points: usize, values: &[T]) -> Result<()> {
        if values.len() != points {
            return Err(Error::Invalid(
                "a sample row must hold one value per grid point".into(),
            ));
        }
        self.fill_range(row.checked_mul(points).ok_or(Error::Overflow)?, values)
    }
    /// Widen `out.len()` values starting at `offset` into float64.
    pub fn widen_range(&self, offset: usize, out: &mut [f64]) -> Result<()> {
        self.read_range(offset, out)
    }
    /// Read `out.len()` values starting at `offset` as numbers of `T`: the stored values widened
    /// exactly when `T` is the wider type, rounded once when it is the narrower, and copied when
    /// it is the stored one.
    pub fn read_range<T: Real>(&self, offset: usize, out: &mut [T]) -> Result<()> {
        let end = offset
            .checked_add(out.len())
            .filter(|end| *end <= self.len())
            .ok_or_else(|| Error::Invalid("sample range is out of bounds".into()))?;
        match self {
            Self::Float64(from) => {
                for (to, &from) in out.iter_mut().zip(&from.as_slice()[offset..end]) {
                    *to = T::constant(from);
                }
            }
            Self::Float32(from) => {
                for (to, &from) in out.iter_mut().zip(&from.as_slice()[offset..end]) {
                    *to = T::constant(f64::from(from));
                }
            }
        }
        Ok(())
    }
}

/// Points per block of a [`SampleBlocks`] reader.
const BLOCK_POINTS: usize = 2048;

/// Point-block reader of a stack of `rows` rows with `points` values each. It
/// reads one block of every row into a buffer of `rows x block` numbers of `T`
/// (row `r` at `r * stride()`; float64 by default, the widening of a float32
/// stack), which is all an accumulation needs: the stack itself is never
/// expanded.
pub struct SampleBlocks<'a, T: Real = f64> {
    source: &'a RealSamples,
    rows: usize,
    points: usize,
    block: usize,
    count: usize,
    values: Buffer<T>,
}
impl<'a> SampleBlocks<'a, f64> {
    pub const BLOCK: usize = BLOCK_POINTS;
    /// The reader in float64 (the widening of a float32 stack is exact).
    pub fn new(ctx: &Context, source: &'a RealSamples, rows: usize, points: usize) -> Result<Self> {
        Self::new_in(ctx, source, rows, points)
    }
}
impl<'a, T: Real> SampleBlocks<'a, T> {
    /// The reader in the precision `T`: a stack of the other precision is widened exactly or
    /// rounded once, block by block.
    pub fn new_in(
        ctx: &Context,
        source: &'a RealSamples,
        rows: usize,
        points: usize,
    ) -> Result<Self> {
        if rows == 0
            || points == 0
            || source.len() != rows.checked_mul(points).ok_or(Error::Overflow)?
        {
            return Err(Error::Invalid(
                "sample stack does not match the block reader dimensions".into(),
            ));
        }
        let block = points.min(BLOCK_POINTS);
        Ok(Self {
            source,
            rows,
            points,
            block,
            count: 0,
            values: ctx.allocate(rows.checked_mul(block).ok_or(Error::Overflow)?)?,
        })
    }
    /// Points per block (and the row stride of [`values`](Self::values)).
    pub fn block(&self) -> usize {
        self.block
    }
    pub fn stride(&self) -> usize {
        self.block
    }
    /// Read points `start..start + count` of every row; returns `count`.
    pub fn load(&mut self, start: usize) -> Result<usize> {
        if start >= self.points {
            return Err(Error::Invalid("sample block starts past the grid".into()));
        }
        let count = self.block.min(self.points - start);
        for row in 0..self.rows {
            self.source.read_range(
                row * self.points + start,
                &mut self.values.as_mut_slice()[row * self.block..row * self.block + count],
            )?;
        }
        self.count = count;
        Ok(count)
    }
    /// All rows of the loaded block, row `r` at `r * stride()`.
    pub fn values(&self) -> &[T] {
        self.values.as_slice()
    }
    pub fn row(&self, row: usize) -> &[T] {
        &self.values.as_slice()[row * self.block..row * self.block + self.count]
    }
}

/// [`SampleBlocks`] of a float32 stack, in float32: one block of every row is copied into a
/// `rows x block` float32 buffer (row `r` at `r * stride()`), with no widening. A float64 stack is
/// refused.
pub struct SampleBlocksF32<'a> {
    source: &'a [f32],
    rows: usize,
    points: usize,
    block: usize,
    count: usize,
    values: Buffer<f32>,
}
impl<'a> SampleBlocksF32<'a> {
    pub const BLOCK: usize = SampleBlocks::BLOCK;
    pub fn new(ctx: &Context, source: &'a RealSamples, rows: usize, points: usize) -> Result<Self> {
        let RealSamples::Float32(stack) = source else {
            return Err(Error::Invalid(
                "the float32 block reader needs a float32 sample stack".into(),
            ));
        };
        if rows == 0
            || points == 0
            || stack.as_slice().len() != rows.checked_mul(points).ok_or(Error::Overflow)?
        {
            return Err(Error::Invalid(
                "sample stack does not match the block reader dimensions".into(),
            ));
        }
        let block = points.min(Self::BLOCK);
        Ok(Self {
            source: stack.as_slice(),
            rows,
            points,
            block,
            count: 0,
            values: ctx.allocate(rows.checked_mul(block).ok_or(Error::Overflow)?)?,
        })
    }
    /// Points per block (and the row stride of [`values`](Self::values)).
    pub fn block(&self) -> usize {
        self.block
    }
    pub fn stride(&self) -> usize {
        self.block
    }
    /// Copy points `start..start + count` of every row; returns `count`.
    pub fn load(&mut self, start: usize) -> Result<usize> {
        if start >= self.points {
            return Err(Error::Invalid("sample block starts past the grid".into()));
        }
        let count = self.block.min(self.points - start);
        for row in 0..self.rows {
            let from = row * self.points + start;
            self.values.as_mut_slice()[row * self.block..row * self.block + count]
                .copy_from_slice(&self.source[from..from + count]);
        }
        self.count = count;
        Ok(count)
    }
    /// All rows of the loaded block, row `r` at `r * stride()`.
    pub fn values(&self) -> &[f32] {
        self.values.as_slice()
    }
    pub fn row(&self, row: usize) -> &[f32] {
        &self.values.as_slice()[row * self.block..row * self.block + self.count]
    }
}

pub enum ComplexSamples {
    Float64(Buffer<Complex64>),
    Float32(Buffer<Complex32>),
    ArchivedFloat64(super::archive::Archive<Complex64>),
    ArchivedFloat32(super::archive::Archive<Complex32>),
}
impl ComplexSamples {
    pub fn copy_float32(
        ctx: &Context,
        values: &[Complex32],
        precision: Precision,
        archive: bool,
    ) -> Result<Self> {
        use super::archive::Archive;
        if values
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::Invalid("Bloch samples must be finite".into()));
        }
        match (precision, archive) {
            (Precision::Float32, true) => Ok(Self::ArchivedFloat32(Archive::create(
                ctx,
                values.len(),
                |i| Ok(values[i]),
            )?)),
            (Precision::Float32, false) => Ok(Self::Float32(ctx.copy_slice(values)?)),
            (Precision::Float64, true) => Ok(Self::ArchivedFloat64(Archive::create(
                ctx,
                values.len(),
                |i| {
                    Ok(Complex64::new(
                        f64::from(values[i].re),
                        f64::from(values[i].im),
                    ))
                },
            )?)),
            (Precision::Float64, false) => {
                let mut out = ctx.allocate::<Complex64>(values.len())?;
                for (to, from) in out.as_mut_slice().iter_mut().zip(values) {
                    *to = Complex64::new(f64::from(from.re), f64::from(from.im));
                }
                Ok(Self::Float64(out))
            }
        }
    }
    pub fn archived_copy(
        ctx: &Context,
        values: &[Complex64],
        precision: Precision,
    ) -> Result<Self> {
        use super::archive::Archive;
        if values
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::Invalid("Bloch samples must be finite".into()));
        }
        match precision {
            Precision::Float64 => Ok(Self::ArchivedFloat64(Archive::create(
                ctx,
                values.len(),
                |i| Ok(values[i]),
            )?)),
            Precision::Float32 => Ok(Self::ArchivedFloat32(Archive::create(
                ctx,
                values.len(),
                |i| {
                    let v = Complex32::new(values[i].re as f32, values[i].im as f32);
                    if !v.re.is_finite() || !v.im.is_finite() {
                        return Err(Error::Invalid(
                            "Bloch samples exceed the finite range of float32".into(),
                        ));
                    }
                    Ok(v)
                },
            )?)),
        }
    }
    pub fn finite(&self) -> bool {
        match self {
            Self::Float64(v) => v
                .as_slice()
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite()),
            Self::Float32(v) => v
                .as_slice()
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite()),
            Self::ArchivedFloat64(_) | Self::ArchivedFloat32(_) => true, // checked before archive creation
        }
    }
    pub fn copy(ctx: &Context, values: &[Complex64], precision: Precision) -> Result<Self> {
        match precision {
            Precision::Float64 => Ok(Self::Float64(ctx.copy_slice(values)?)),
            Precision::Float32 => {
                let mut compact = ctx.allocate::<Complex32>(values.len())?;
                for (to, from) in compact.as_mut_slice().iter_mut().zip(values) {
                    *to = Complex32::new(from.re as f32, from.im as f32);
                    if !to.re.is_finite() || !to.im.is_finite() {
                        return Err(Error::Invalid(
                            "Bloch samples exceed the finite range of float32".into(),
                        ));
                    }
                }
                Ok(Self::Float32(compact))
            }
        }
    }
    /// A zero complex sample stack of `len` values.
    pub fn zeros(ctx: &Context, precision: Precision, len: usize) -> Result<Self> {
        Ok(match precision {
            Precision::Float64 => Self::Float64(ctx.allocate::<Complex64>(len)?),
            Precision::Float32 => Self::Float32(ctx.allocate::<Complex32>(len)?),
        })
    }
    /// `values` (complex numbers of the scalar `T`) written into the stack starting at `offset`:
    /// a stack of the same width stores them as they are, a narrower one rounds each once.
    pub fn fill_range<T: Real>(&mut self, offset: usize, values: &[Complex<T>]) -> Result<()> {
        let end = offset
            .checked_add(values.len())
            .filter(|end| *end <= self.len())
            .ok_or_else(|| Error::Invalid("sample range is out of bounds".into()))?;
        let wide = |from: &Complex<T>| Complex64::new(from.re.report(), from.im.report());
        let narrow = |from: &Complex<T>| -> Result<Complex32> {
            let v = Complex32::new(from.re.report() as f32, from.im.report() as f32);
            if v.re.is_finite() && v.im.is_finite() {
                Ok(v)
            } else {
                Err(Error::Invalid(
                    "Bloch samples exceed the finite range of float32".into(),
                ))
            }
        };
        let finite = |from: &Complex<T>| from.re.is_finite_value() && from.im.is_finite_value();
        match self {
            Self::Float64(to) => {
                if !values.iter().all(finite) {
                    return Err(Error::Invalid("Bloch samples must be finite".into()));
                }
                for (to, from) in to.as_mut_slice()[offset..end].iter_mut().zip(values) {
                    *to = wide(from);
                }
            }
            Self::Float32(to) => {
                for (to, from) in to.as_mut_slice()[offset..end].iter_mut().zip(values) {
                    *to = narrow(from)?;
                }
            }
            Self::ArchivedFloat64(archive) => {
                if !values.iter().all(finite) {
                    return Err(Error::Invalid("Bloch samples must be finite".into()));
                }
                let mut buf = [Complex64::new(0.0, 0.0); 512];
                for (chunk_idx, chunk) in values.chunks(512).enumerate() {
                    for (to, from) in buf[..chunk.len()].iter_mut().zip(chunk) {
                        *to = wide(from);
                    }
                    archive.write_range(offset + chunk_idx * 512, &buf[..chunk.len()])?;
                }
            }
            Self::ArchivedFloat32(archive) => {
                let mut buf = [Complex32::new(0.0, 0.0); 512];
                for (chunk_idx, chunk) in values.chunks(512).enumerate() {
                    for (to, from) in buf[..chunk.len()].iter_mut().zip(chunk) {
                        *to = narrow(from)?;
                    }
                    archive.write_range(offset + chunk_idx * 512, &buf[..chunk.len()])?;
                }
            }
        }
        Ok(())
    }
    /// Row `row` of a stack with `points` values per row.
    pub fn fill_row<T: Real>(
        &mut self,
        row: usize,
        points: usize,
        values: &[Complex<T>],
    ) -> Result<()> {
        if values.len() != points {
            return Err(Error::Invalid(
                "a sample row must hold one value per grid point".into(),
            ));
        }
        self.fill_range(row.checked_mul(points).ok_or(Error::Overflow)?, values)
    }
    /// Sequential and random-access row writer into an archive.
    pub fn archive_writer(
        ctx: &Context,
        precision: Precision,
        rows: usize,
        points: usize,
    ) -> Result<ComplexArchiveWriter> {
        let total = product(&[rows, points])?;
        Ok(match precision {
            Precision::Float64 => ComplexArchiveWriter::Float64 {
                archive: super::archive::Archive::create_empty(ctx, total)?,
                rows,
                points,
                next_row: 0,
            },
            Precision::Float32 => ComplexArchiveWriter::Float32 {
                archive: super::archive::Archive::create_empty(ctx, total)?,
                rows,
                points,
                next_row: 0,
            },
        })
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Float64(v) => v.as_slice().len(),
            Self::Float32(v) => v.as_slice().len(),
            Self::ArchivedFloat64(v) => v.len(),
            Self::ArchivedFloat32(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Makes a resident stack shareable: read-only from here on, so that [`Self::share_handle`]
    /// can hand out another handle on it. A stack on disk is already immutable and is not shared
    /// (a second reader would read its file anew): it is copied by whoever needs another.
    pub fn make_shareable(&mut self) {
        match self {
            Self::Float64(values) => values.make_shareable(),
            Self::Float32(values) => values.make_shareable(),
            Self::ArchivedFloat64(_) | Self::ArchivedFloat32(_) => {}
        }
    }
    /// Another handle on the same resident storage and the same budget charge, nothing copied;
    /// `None` for a stack that is not shareable (see [`Self::make_shareable`]).
    pub fn share_handle(&self) -> Option<Self> {
        match self {
            Self::Float64(values) => values.share_handle().map(Self::Float64),
            Self::Float32(values) => values.share_handle().map(Self::Float32),
            Self::ArchivedFloat64(_) | Self::ArchivedFloat32(_) => None,
        }
    }
    /// This stack as another one: a shared handle where the storage is shareable, a copy
    /// (resident, or on disk again) where it is not.
    pub fn share_or_copy(&self, ctx: &Context) -> Result<Self> {
        if let Some(handle) = self.share_handle() {
            return Ok(handle);
        }
        match self {
            Self::Float64(values) => Ok(Self::Float64(ctx.copy_slice(values.as_slice())?)),
            Self::Float32(values) => Ok(Self::Float32(ctx.copy_slice(values.as_slice())?)),
            Self::ArchivedFloat64(_) | Self::ArchivedFloat32(_) => {
                Self::archived_copy(ctx, &self.read(ctx)?, self.precision())
            }
        }
    }
    pub fn precision(&self) -> Precision {
        match self {
            Self::Float64(_) | Self::ArchivedFloat64(_) => Precision::Float64,
            Self::Float32(_) | Self::ArchivedFloat32(_) => Precision::Float32,
        }
    }
    pub fn into_precision(self, ctx: &Context, precision: Precision) -> Result<Self> {
        if self.precision() == precision {
            return Ok(self);
        }
        match self {
            Self::Float64(values) => Self::copy(ctx, values.as_slice(), precision),
            Self::Float32(values) => {
                let mut expanded = ctx.allocate::<Complex64>(values.as_slice().len())?;
                for (to, from) in expanded.as_mut_slice().iter_mut().zip(values.as_slice()) {
                    *to = Complex64::new(f64::from(from.re), f64::from(from.im));
                }
                Ok(Self::Float64(expanded))
            }
            values => Self::archived_copy(ctx, &values.read(ctx)?, precision),
        }
    }
    pub fn read<'a>(&'a self, ctx: &Context) -> Result<ComplexRead<'a>> {
        self.read_range(ctx, 0, self.len())
    }
    pub fn read_range<'a>(
        &'a self,
        ctx: &Context,
        start: usize,
        length: usize,
    ) -> Result<ComplexRead<'a>> {
        let end = start
            .checked_add(length)
            .filter(|end| *end <= self.len())
            .ok_or_else(|| Error::Invalid("sample read range is out of bounds".into()))?;
        match self {
            Self::Float64(values) => Ok(ComplexRead::Borrowed(&values.as_slice()[start..end])),
            Self::Float32(values) => {
                let mut expanded = ctx.allocate::<Complex64>(length)?;
                for (to, from) in expanded
                    .as_mut_slice()
                    .iter_mut()
                    .zip(&values.as_slice()[start..end])
                {
                    *to = Complex64::new(f64::from(from.re), f64::from(from.im));
                }
                Ok(ComplexRead::Expanded(expanded))
            }
            Self::ArchivedFloat64(values) => {
                let mut out = ctx.allocate::<Complex64>(length)?;
                values.read_range_into(start, out.as_mut_slice())?;
                Ok(ComplexRead::Expanded(out))
            }
            Self::ArchivedFloat32(values) => {
                let mut out = ctx.allocate::<Complex64>(length)?;
                values.read_range_with(start, out.as_mut_slice(), |v| {
                    Complex64::new(f64::from(v.re), f64::from(v.im))
                })?;
                Ok(ComplexRead::Expanded(out))
            }
        }
    }
}
/// Grid points per tile of every streamed projection, density accumulation and sample block.
pub const TILE: usize = SampleBlocks::BLOCK;

impl ComplexSamples {
    /// The values `start..start + scratch.len()` as one slice: borrowed from a resident float64
    /// stack, otherwise read (and widened) into `scratch`, which the caller reserved. Nothing is
    /// allocated here, so a streaming loop holds exactly the scratch it reserved.
    pub fn slice<'a>(&'a self, start: usize, scratch: &'a mut [C64]) -> Result<&'a [C64]> {
        let end = start
            .checked_add(scratch.len())
            .filter(|end| *end <= self.len())
            .ok_or_else(|| Error::Invalid("sample read range is out of bounds".into()))?;
        match self {
            Self::Float64(values) => Ok(&values.as_slice()[start..end]),
            Self::Float32(values) => {
                for (to, from) in scratch.iter_mut().zip(&values.as_slice()[start..end]) {
                    *to = C64::new(f64::from(from.re), f64::from(from.im));
                }
                Ok(scratch)
            }
            Self::ArchivedFloat64(values) => {
                values.read_range_into(start, scratch)?;
                Ok(scratch)
            }
            Self::ArchivedFloat32(values) => {
                values.read_range_with(start, scratch, |v| {
                    C64::new(f64::from(v.re), f64::from(v.im))
                })?;
                Ok(scratch)
            }
        }
    }

    /// Single-precision variant of [`Self::slice`]: borrows directly from `Float32`, reads
    /// directly from `ArchivedFloat32`, or narrows into `scratch`.
    pub fn slice_c32<'a>(
        &'a self,
        start: usize,
        scratch: &'a mut [Complex32],
    ) -> Result<&'a [Complex32]> {
        let end = start
            .checked_add(scratch.len())
            .filter(|end| *end <= self.len())
            .ok_or_else(|| Error::Invalid("sample read range is out of bounds".into()))?;
        match self {
            Self::Float32(values) => Ok(&values.as_slice()[start..end]),
            Self::Float64(values) => {
                for (to, from) in scratch.iter_mut().zip(&values.as_slice()[start..end]) {
                    *to = Complex32::new(from.re as f32, from.im as f32);
                }
                Ok(scratch)
            }
            Self::ArchivedFloat32(values) => {
                values.read_range_into(start, scratch)?;
                Ok(scratch)
            }
            Self::ArchivedFloat64(values) => {
                values.read_range_with(start, scratch, |v| {
                    Complex32::new(v.re as f32, v.im as f32)
                })?;
                Ok(scratch)
            }
        }
    }
    /// This stack written to the scratch folder, in its own precision (a stack already on disk
    /// is returned as it is).
    pub fn into_archived(self, ctx: &Context) -> Result<Self> {
        use super::archive::Archive;
        Ok(match self {
            Self::Float64(values) => {
                let values = values.as_slice();
                Self::ArchivedFloat64(Archive::create(ctx, values.len(), |i| Ok(values[i]))?)
            }
            Self::Float32(values) => {
                let values = values.as_slice();
                Self::ArchivedFloat32(Archive::create(ctx, values.len(), |i| Ok(values[i]))?)
            }
            archived => archived,
        })
    }
    /// Whether the stack is on disk.
    pub fn archived(&self) -> bool {
        matches!(self, Self::ArchivedFloat64(_) | Self::ArchivedFloat32(_))
    }
}

/// Points `start..start + count` of every row of a row-major `(rows, points)` stack.
#[derive(Clone, Copy)]
pub struct Tile<'a, T: Real = f64> {
    data: &'a [Complex<T>],
    base: usize,
    stride: usize,
    count: usize,
}
impl<'a, T: Real> Tile<'a, T> {
    /// Row `row` of the tile (`count` values).
    pub fn row(&self, row: usize) -> &'a [Complex<T>] {
        let begin = self.base + row * self.stride;
        &self.data[begin..begin + self.count]
    }
    pub fn count(&self) -> usize {
        self.count
    }
}

/// A row-major `(rows, points)` complex stack that is read one grid tile at a time, so a
/// projection or a density never needs the whole stack in memory.
pub trait ComplexTiles<T: Real = f64> {
    /// Number of values of the whole stack.
    fn len(&self) -> usize;
    /// Whether the stack holds no value.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Whether every value is finite. A stack on disk was checked when it was archived.
    fn finite(&self) -> bool;
    /// Scratch values [`tile`](Self::tile) needs for a tile of `rows` rows and `count` points:
    /// zero when tiles are views of resident memory.
    fn scratch_len(&self, rows: usize, count: usize) -> usize;
    /// The tile of points `start..start + count`; `scratch` holds `scratch_len` values.
    fn tile<'a>(
        &'a self,
        rows: usize,
        points: usize,
        start: usize,
        count: usize,
        scratch: &'a mut [Complex<T>],
    ) -> Result<Tile<'a, T>>;
}
fn check_tile(len: usize, rows: usize, points: usize, start: usize, count: usize) -> Result<()> {
    if rows.checked_mul(points) != Some(len) || start.checked_add(count).is_none_or(|e| e > points)
    {
        return Err(Error::Invalid(
            "sample tile is outside the (rows, points) stack".into(),
        ));
    }
    Ok(())
}
impl<T: Real> ComplexTiles<T> for [Complex<T>] {
    fn len(&self) -> usize {
        <[Complex<T>]>::len(self)
    }
    fn finite(&self) -> bool {
        self.iter()
            .all(|v| v.re.is_finite_value() && v.im.is_finite_value())
    }
    fn scratch_len(&self, _rows: usize, _count: usize) -> usize {
        0
    }
    fn tile<'a>(
        &'a self,
        rows: usize,
        points: usize,
        start: usize,
        count: usize,
        _scratch: &'a mut [Complex<T>],
    ) -> Result<Tile<'a, T>> {
        check_tile(self.len(), rows, points, start, count)?;
        Ok(Tile {
            data: self,
            base: start,
            stride: points,
            count,
        })
    }
}
/// A float32 calculation reads the tiles of a float32 stack in float32, resident or on disk. A
/// float64 stack is refused rather than narrowed on read.
impl ComplexTiles<f32> for ComplexSamples {
    fn len(&self) -> usize {
        ComplexSamples::len(self)
    }
    fn finite(&self) -> bool {
        ComplexSamples::finite(self)
    }
    fn scratch_len(&self, rows: usize, count: usize) -> usize {
        match self {
            Self::Float32(_) => 0,
            _ => rows * count,
        }
    }
    fn tile<'a>(
        &'a self,
        rows: usize,
        points: usize,
        start: usize,
        count: usize,
        scratch: &'a mut [Complex32],
    ) -> Result<Tile<'a, f32>> {
        check_tile(self.len(), rows, points, start, count)?;
        if self.precision() != Precision::Float32 {
            return Err(Error::Invalid(
                "a float64 sample stack cannot be read by a float32 calculation".into(),
            ));
        }
        if let Self::Float32(values) = self {
            return Ok(Tile {
                data: values.as_slice(),
                base: start,
                stride: points,
                count,
            });
        }
        if scratch.len() < rows * count {
            return Err(Error::Invalid("sample tile scratch is too small".into()));
        }
        for (row, to) in scratch[..rows * count].chunks_exact_mut(count).enumerate() {
            self.slice_c32(row * points + start, to)?;
        }
        Ok(Tile {
            data: &scratch[..rows * count],
            base: 0,
            stride: count,
            count,
        })
    }
}
impl ComplexTiles<f64> for ComplexSamples {
    fn len(&self) -> usize {
        ComplexSamples::len(self)
    }
    fn finite(&self) -> bool {
        ComplexSamples::finite(self)
    }
    fn scratch_len(&self, rows: usize, count: usize) -> usize {
        match self {
            Self::Float64(_) => 0,
            _ => rows * count,
        }
    }
    fn tile<'a>(
        &'a self,
        rows: usize,
        points: usize,
        start: usize,
        count: usize,
        scratch: &'a mut [C64],
    ) -> Result<Tile<'a>> {
        check_tile(self.len(), rows, points, start, count)?;
        if let Self::Float64(values) = self {
            return Ok(Tile {
                data: values.as_slice(),
                base: start,
                stride: points,
                count,
            });
        }
        if scratch.len() < rows * count {
            return Err(Error::Invalid("sample tile scratch is too small".into()));
        }
        for (row, to) in scratch[..rows * count].chunks_exact_mut(count).enumerate() {
            self.slice(row * points + start, to)?;
        }
        Ok(Tile {
            data: &scratch[..rows * count],
            base: 0,
            stride: count,
            count,
        })
    }
}

pub enum ComplexRead<'a> {
    Borrowed(&'a [Complex64]),
    Expanded(Buffer<Complex64>),
}
impl Deref for ComplexRead<'_> {
    type Target = [Complex64];
    fn deref(&self) -> &[Complex64] {
        match self {
            Self::Borrowed(v) => v,
            Self::Expanded(v) => v.as_slice(),
        }
    }
}

pub enum StoredMatrix<T: Real = f64> {
    Resident {
        value: nalgebra::DMatrix<Complex<T>>,
        _memory: crate::Reservation,
    },
    Archived {
        rows: usize,
        columns: usize,
        values: super::archive::Archive<Complex<T>>,
    },
}
impl<T: Real> StoredMatrix<T>
where
    Complex<T>: super::archive::Scalar,
{
    pub fn new(ctx: &Context, value: nalgebra::DMatrix<Complex<T>>, archive: bool) -> Result<Self> {
        if archive {
            Ok(Self::Archived {
                rows: value.nrows(),
                columns: value.ncols(),
                values: super::archive::Archive::create(ctx, value.len(), |i| Ok(value[i]))?,
            })
        } else {
            let memory = ctx.reserve(crate::product(&[
                value.len(),
                std::mem::size_of::<Complex<T>>(),
            ])?)?;
            Ok(Self::Resident {
                value,
                _memory: memory,
            })
        }
    }
}
pub enum MatrixRead<'a, T: Real = f64> {
    Borrowed(&'a nalgebra::DMatrix<Complex<T>>),
    Owned {
        value: nalgebra::DMatrix<Complex<T>>,
        _memory: crate::Reservation,
    },
}
impl<T: Real> Deref for MatrixRead<'_, T> {
    type Target = nalgebra::DMatrix<Complex<T>>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(v) => v,
            Self::Owned { value, .. } => value,
        }
    }
}
pub trait MatrixSource<T: Real = f64> {
    fn matrix<'a>(&'a self, ctx: &Context) -> Result<MatrixRead<'a, T>>;
}
impl<T: Real> MatrixSource<T> for nalgebra::DMatrix<Complex<T>> {
    fn matrix<'a>(&'a self, _ctx: &Context) -> Result<MatrixRead<'a, T>> {
        Ok(MatrixRead::Borrowed(self))
    }
}
impl<T: Real> MatrixSource<T> for StoredMatrix<T>
where
    Complex<T>: super::archive::Scalar,
{
    fn matrix<'a>(&'a self, ctx: &Context) -> Result<MatrixRead<'a, T>> {
        match self {
            Self::Resident { value, .. } => Ok(MatrixRead::Borrowed(value)),
            Self::Archived {
                rows,
                columns,
                values,
            } => {
                let memory = ctx.reserve(crate::product(&[
                    *rows,
                    *columns,
                    std::mem::size_of::<Complex<T>>(),
                ])?)?;
                let mut value = nalgebra::DMatrix::zeros(*rows, *columns);
                values.read_into(value.as_mut_slice(), |v| v)?;
                Ok(MatrixRead::Owned {
                    value,
                    _memory: memory,
                })
            }
        }
    }
}

/// A row-at-a-time archive writer for complex sample stacks.
pub enum ComplexArchiveWriter {
    Float64 {
        archive: super::archive::Archive<Complex64>,
        rows: usize,
        points: usize,
        next_row: usize,
    },
    Float32 {
        archive: super::archive::Archive<Complex32>,
        rows: usize,
        points: usize,
        next_row: usize,
    },
}

impl ComplexArchiveWriter {
    pub fn precision(&self) -> Precision {
        match self {
            Self::Float64 { .. } => Precision::Float64,
            Self::Float32 { .. } => Precision::Float32,
        }
    }
    pub fn rows(&self) -> usize {
        match self {
            Self::Float64 { rows, .. } | Self::Float32 { rows, .. } => *rows,
        }
    }
    pub fn points(&self) -> usize {
        match self {
            Self::Float64 { points, .. } | Self::Float32 { points, .. } => *points,
        }
    }
    pub fn len(&self) -> usize {
        self.rows() * self.points()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Write row `row` positional without requiring strict sequential order.
    pub fn write_row<T: Real>(&self, row: usize, values: &[Complex<T>]) -> Result<()> {
        let (rows, points) = (self.rows(), self.points());
        if row >= rows {
            return Err(Error::Invalid("archive row index is out of bounds".into()));
        }
        if values.len() != points {
            return Err(Error::Invalid(
                "a sample row must hold one value per grid point".into(),
            ));
        }
        let offset = row.checked_mul(points).ok_or(Error::Overflow)?;
        match self {
            Self::Float64 { archive, .. } => {
                if values
                    .iter()
                    .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
                {
                    return Err(Error::Invalid("Bloch samples must be finite".into()));
                }
                let mut buf = [Complex64::new(0.0, 0.0); 512];
                for (chunk_idx, chunk) in values.chunks(512).enumerate() {
                    for (to, from) in buf[..chunk.len()].iter_mut().zip(chunk) {
                        *to = Complex64::new(from.re.report(), from.im.report());
                    }
                    archive.write_range(offset + chunk_idx * 512, &buf[..chunk.len()])?;
                }
            }
            Self::Float32 { archive, .. } => {
                let mut buf = [Complex32::new(0.0, 0.0); 512];
                for (chunk_idx, chunk) in values.chunks(512).enumerate() {
                    for (to, from) in buf[..chunk.len()].iter_mut().zip(chunk) {
                        let v = Complex32::new(from.re.report() as f32, from.im.report() as f32);
                        if !v.re.is_finite() || !v.im.is_finite() {
                            return Err(Error::Invalid(
                                "Bloch samples exceed the finite range of float32".into(),
                            ));
                        }
                        *to = v;
                    }
                    archive.write_range(offset + chunk_idx * 512, &buf[..chunk.len()])?;
                }
            }
        }
        Ok(())
    }

    /// Push row sequentially, incrementing the internal row counter.
    pub fn push_row<T: Real>(&mut self, values: &[Complex<T>]) -> Result<()> {
        let row = match self {
            Self::Float64 { next_row, .. } | Self::Float32 { next_row, .. } => *next_row,
        };
        self.write_row(row, values)?;
        match self {
            Self::Float64 { next_row, .. } | Self::Float32 { next_row, .. } => *next_row += 1,
        }
        Ok(())
    }

    /// Finish writing and return the immutable [`ComplexSamples`].
    pub fn finish(self) -> Result<ComplexSamples> {
        match self {
            Self::Float64 { archive, .. } => {
                archive.finish()?;
                Ok(ComplexSamples::ArchivedFloat64(archive))
            }
            Self::Float32 { archive, .. } => {
                archive.finish()?;
                Ok(ComplexSamples::ArchivedFloat32(archive))
            }
        }
    }
}
