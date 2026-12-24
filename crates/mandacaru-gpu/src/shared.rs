//! Page-aligned storage the device reads and writes with no copy.
//!
//! A Metal buffer can wrap host memory without copying it only when the memory starts on a page
//! and spans whole pages. [`Shared`] is such an allocation: aligned to [`ALIGNMENT`] bytes (a
//! multiple of the page size of every Apple platform), rounded up to a whole number of those
//! units and zero-initialized. It is a plain aligned allocation on every platform; only the device
//! kernels give it a second use.
use num_complex::{Complex32, Complex64};
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::ptr::NonNull;

/// Alignment, and unit of the rounded-up size, of a [`Shared`] allocation: 16 KiB, the page size
/// of Apple silicon (a multiple of the 4 KiB page of other systems).
pub const ALIGNMENT: usize = 16 * 1024;

/// A number type whose all-zero bytes are the value zero, so that a zeroed allocation is a valid
/// array of it. Sealed: implemented here for the numbers the kernels use.
pub trait Plain: Copy + Send + Sync + 'static + private::Sealed {}
mod private {
    pub trait Sealed {}
}
macro_rules! plain {
    ($($t:ty),*) => {$(
        impl private::Sealed for $t {}
        impl Plain for $t {}
    )*};
}
plain!(f32, f64, u32, u64, Complex32, Complex64);

/// A zero-initialized array of `len` numbers in page-aligned storage, padded to whole pages.
pub struct Shared<T: Plain> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

// SAFETY: `Shared` owns its allocation exclusively, like a `Vec<T>`; `T: Plain` is `Send + Sync`.
unsafe impl<T: Plain> Send for Shared<T> {}
unsafe impl<T: Plain> Sync for Shared<T> {}

impl<T: Plain> Shared<T> {
    /// The bytes of storage an array of `len` numbers takes: its size rounded up to the unit.
    /// `None` when the size overflows.
    pub fn capacity_for(len: usize) -> Option<usize> {
        let bytes = len.checked_mul(std::mem::size_of::<T>())?.max(1);
        bytes.checked_next_multiple_of(ALIGNMENT)
    }

    /// `len` zeros, or `None` when the size overflows or the system refuses the allocation.
    pub fn zeros(len: usize) -> Option<Self> {
        let capacity = Self::capacity_for(len)?;
        let layout = Layout::from_size_align(capacity, ALIGNMENT).ok()?;
        // SAFETY: `layout` has a nonzero size (at least one unit).
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw.cast::<T>())?;
        Some(Self { ptr, len, layout })
    }

    /// Like [`Shared::zeros`], but an allocation the system refuses aborts as `Vec` does.
    pub fn zeros_or_abort(len: usize) -> Self {
        let capacity = Self::capacity_for(len).expect("array size overflows");
        Self::zeros(len).unwrap_or_else(|| {
            handle_alloc_error(
                Layout::from_size_align(capacity, ALIGNMENT).expect("valid shared layout"),
            )
        })
    }

    /// The numbers.
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` addresses `len` initialized (zeroed, then written) numbers owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// The numbers, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as `as_slice`, with exclusive access through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// The count of numbers.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the array is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes of the allocation, a whole number of [`ALIGNMENT`] units: what a device buffer
    /// over it spans.
    pub fn capacity_bytes(&self) -> usize {
        self.layout.size()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn base(&self) -> NonNull<std::ffi::c_void> {
        self.ptr.cast()
    }
}

impl<T: Plain> Drop for Shared<T> {
    fn drop(&mut self) {
        // SAFETY: allocated by `alloc_zeroed` with this very layout and not freed before.
        unsafe { dealloc(self.ptr.as_ptr().cast(), self.layout) }
    }
}

impl<T: Plain> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Shared<{}>[{}]", std::any::type_name::<T>(), self.len)
    }
}

/// A read-only array handed to a device kernel: an ordinary slice (the kernel stages it through a
/// device buffer, a copy) or a [`Shared`] allocation (no copy). The result does not depend on
/// which.
#[derive(Clone, Copy)]
pub enum Source<'a, T: Plain> {
    Host(&'a [T]),
    Shared(&'a Shared<T>),
}
impl<'a, T: Plain> Source<'a, T> {
    /// The numbers.
    pub fn as_slice(&self) -> &'a [T] {
        match self {
            Self::Host(values) => values,
            Self::Shared(buffer) => buffer.as_slice(),
        }
    }
}
impl<'a, T: Plain> From<&'a [T]> for Source<'a, T> {
    fn from(values: &'a [T]) -> Self {
        Self::Host(values)
    }
}
impl<'a, T: Plain> From<&'a Shared<T>> for Source<'a, T> {
    fn from(buffer: &'a Shared<T>) -> Self {
        Self::Shared(buffer)
    }
}

/// An array a device kernel writes (and may read): an ordinary slice (staged through a device
/// buffer and copied back) or a [`Shared`] allocation (no copy).
pub enum Target<'a, T: Plain> {
    Host(&'a mut [T]),
    Shared(&'a mut Shared<T>),
}
impl<T: Plain> Target<'_, T> {
    /// The numbers.
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Host(values) => values,
            Self::Shared(buffer) => buffer.as_slice(),
        }
    }
    /// The numbers, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Host(values) => values,
            Self::Shared(buffer) => buffer.as_mut_slice(),
        }
    }
}
impl<'a, T: Plain> From<&'a mut [T]> for Target<'a, T> {
    fn from(values: &'a mut [T]) -> Self {
        Self::Host(values)
    }
}
impl<'a, T: Plain> From<&'a mut Shared<T>> for Target<'a, T> {
    fn from(buffer: &'a mut Shared<T>) -> Self {
        Self::Shared(buffer)
    }
}
