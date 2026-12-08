//! The real scalar a crystal is solved in: `f64` or `f32`, one type for its grid fields, its
//! tables, its matrices and its sums, so that a float32 calculation never holds a float64 beside
//! it (a stray float64 is a type error). It is [`GridReal`] (the functionals on the grid and the
//! chunked sums) and adds how a stored table of the crystal is read as the scalar.
use mandacaru_math::{storage::ComplexSamples, Result};
use mandacaru_models::grid_xc::GridReal;
use num_complex::Complex;

/// A real type a [`crate::Crystal`] can be solved in.
pub trait PeriodicReal: GridReal {
    /// `scratch.len()` complex values of a stored table starting at `start`, in this scalar: the
    /// stored rows when the table is held in it, otherwise the rows read into `scratch`.
    fn rows<'a>(
        samples: &'a ComplexSamples,
        start: usize,
        scratch: &'a mut [Complex<Self>],
    ) -> Result<&'a [Complex<Self>]>;
}

impl PeriodicReal for f64 {
    fn rows<'a>(
        samples: &'a ComplexSamples,
        start: usize,
        scratch: &'a mut [Complex<f64>],
    ) -> Result<&'a [Complex<f64>]> {
        samples.slice(start, scratch)
    }
}

impl PeriodicReal for f32 {
    fn rows<'a>(
        samples: &'a ComplexSamples,
        start: usize,
        scratch: &'a mut [Complex<f32>],
    ) -> Result<&'a [Complex<f32>]> {
        samples.slice_c32(start, scratch)
    }
}
