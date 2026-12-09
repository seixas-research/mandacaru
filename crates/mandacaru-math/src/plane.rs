//! Storage of the arrays a Coulomb solver hands to the device.
//!
//! A float32 solver whose box is large enough for the device route ([`crate::device`]) keeps its
//! workspace and kernel in page-aligned memory the device reads and writes with no copy
//! ([`mandacaru_gpu::Shared`]), so a solve stages one buffer (its output) instead of three. Every
//! other array is the host's [`Buffer`]. Both are charged to the context's budget for as long as
//! the array lives.
use crate::context::{Buffer, Reservation};
use crate::{Context, Error, Real, Result};
use mandacaru_gpu::{Shared, Source, Target};
use num_complex::{Complex, Complex32};
use std::marker::PhantomData;

/// A page-aligned array of complex float32 numbers of a solver at precision `T`, with its
/// reservation. Only float32 makes one ([`Real::pages_on_device`]).
#[doc(hidden)]
pub struct Pages<T: Real> {
    shared: Shared<Complex32>,
    _reservation: Reservation,
    _precision: PhantomData<T>,
}
impl<T: Real> Pages<T> {
    /// `len` zeros in pages, their bytes (a whole number of pages) reserved.
    pub(crate) fn allocate(ctx: &Context, len: usize) -> Result<Self> {
        let bytes = Shared::<Complex32>::capacity_for(len).ok_or(Error::Overflow)?;
        let reservation = ctx.reserve(bytes)?;
        let shared = Shared::zeros(len).ok_or(Error::Allocation)?;
        Ok(Self {
            shared,
            _reservation: reservation,
            _precision: PhantomData,
        })
    }
    fn as_slice(&self) -> &[Complex<T>] {
        T::page_view(&self.shared).expect("page-aligned arrays exist only at float32")
    }
    fn as_mut_slice(&mut self) -> &mut [Complex<T>] {
        T::page_view_mut(&mut self.shared).expect("page-aligned arrays exist only at float32")
    }
}

enum Storage<T: Real> {
    Heap(Buffer<Complex<T>>),
    Pages(Pages<T>),
}

/// A complex array of a solver: on the heap, or in pages for the device.
#[doc(hidden)]
pub struct Plane<T: Real> {
    storage: Storage<T>,
}
impl<T: Real> Plane<T> {
    /// A zeroed array of the points of `shape`: in pages when the precision has a device the
    /// context holds and the shape rule sends a transform of this extent to it, else on the heap.
    pub fn allocate(ctx: &Context, shape: [usize; 3]) -> Result<Self> {
        let storage = match T::pages_on_device(ctx, shape)? {
            Some(pages) => Storage::Pages(pages),
            None => Storage::Heap(ctx.allocate(crate::product(&shape)?)?),
        };
        Ok(Self { storage })
    }
    /// The bytes [`Plane::allocate`] reserves for `shape` in `ctx`.
    pub fn bytes(ctx: &Context, shape: [usize; 3]) -> usize {
        let points = crate::product(&shape).unwrap_or(usize::MAX);
        match T::pages_bytes(ctx, shape) {
            Some(bytes) => bytes,
            None => points.saturating_mul(std::mem::size_of::<Complex<T>>()),
        }
    }
    pub fn as_slice(&self) -> &[Complex<T>] {
        match &self.storage {
            Storage::Heap(buffer) => buffer.as_slice(),
            Storage::Pages(pages) => pages.as_slice(),
        }
    }
    pub fn as_mut_slice(&mut self) -> &mut [Complex<T>] {
        match &mut self.storage {
            Storage::Heap(buffer) => buffer.as_mut_slice(),
            Storage::Pages(pages) => pages.as_mut_slice(),
        }
    }
    /// Whether the array is in pages (a device kernel stages no copy of it).
    pub fn in_pages(&self) -> bool {
        matches!(self.storage, Storage::Pages(_))
    }
}
impl Plane<f32> {
    /// The array as a kernel's output.
    pub(crate) fn target(&mut self) -> Target<'_, Complex32> {
        match &mut self.storage {
            Storage::Heap(buffer) => Target::Host(buffer.as_mut_slice()),
            Storage::Pages(pages) => Target::Shared(&mut pages.shared),
        }
    }
    /// The array as a kernel's input.
    pub(crate) fn source(&self) -> Source<'_, Complex32> {
        match &self.storage {
            Storage::Heap(buffer) => Source::Host(buffer.as_slice()),
            Storage::Pages(pages) => Source::Shared(&pages.shared),
        }
    }
}
