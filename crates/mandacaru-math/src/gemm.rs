//! Checked column-major multiplication, including padded grid tiles.
//! Platform math kernels execute on the calling thread; they never change
//! a process-wide thread setting or introduce a second scientific engine.
use crate::{Context, Error, Result};
use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut};
use num_complex::{Complex, Complex32};

/// Whether the platform's matrix unit is shared by the cores of a cluster (Apple silicon, through
/// Accelerate), so that products started by several threads at once serialize on it. Only the
/// products of the crystal sphere tables (`axis_products` in `mandacaru-periodic`) consult it,
/// to take turns; it decides when a product runs, never its bits.
pub const SHARED_MATRIX_UNIT: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

/// Hermitian Gram matrix of column-major complex samples, with no adjoint copy: every element
/// the conjugated dot product of two columns, in the precision of the samples.
pub fn complex_gram<T: Real>(
    values: &[Complex<T>],
    rows: usize,
    columns: usize,
    scale: T,
) -> Result<DMatrix<Complex<T>>> {
    validate(values.len(), rows, columns, rows)?;
    if rows == 0 || columns == 0 || !scale.is_finite_value() {
        return Err(Error::Invalid(
            "invalid complex Gram dimensions or scale".into(),
        ));
    }
    let mut out = DMatrix::zeros(columns, columns);
    let input = DMatrixView::from_slice(values, rows, columns);
    for i in 0..columns {
        for j in i..columns {
            let value = input.column(i).dotc(&input.column(j)) * scale;
            out[(i, j)] = value;
            out[(j, i)] = value.conj();
        }
    }
    Ok(out)
}

/// The real scalar every numerical kernel is generic over: `f64` or `f32` (the platform `dgemm`
/// or `sgemm`). Sealed, so the kernels are written once, and a calculation at one precision
/// cannot name the other: the only way from one to the other is [`Real::constant`], which
/// rounds a literal of an algorithm once.
///
/// The arithmetic helpers are inherent-method calls of the concrete type: `abs`, `signum` and
/// `max` exist on both `nalgebra`'s `RealField` and `Signed`, so a generic call of them is
/// ambiguous; `mag`, `sgn` and the rest here are not.
pub trait Real:
    Copy
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + std::ops::Mul<Output = Self>
    + nalgebra::RealField
    + rustfft::FftNum
    + mandacaru_kernels::planewave::PhaseScalar
    + crate::archive::Scalar
    + sealed::Sealed
{
    /// Zero.
    const ZERO: Self;
    /// One.
    const ONE: Self;
    /// The precision this scalar is.
    const PRECISION: crate::storage::Precision;
    /// The machine epsilon.
    const EPS: Self;
    /// The smallest positive normal number.
    const TINY: Self;
    /// Relative off-diagonal norm at which cyclic Jacobi rotations stop.
    const JACOBI_STOP: Self;
    /// Off-diagonal element (relative to the matrix norm) below which a rotation is skipped.
    const JACOBI_SKIP: Self;
    /// Relative deflation tolerance of the symmetric QR iteration.
    const QR_TOLERANCE: Self;
    /// Largest relative error of an eigendecomposition per row of the matrix (at least ten
    /// rows count), roughly 450 times the machine epsilon.
    const ACCEPT_PER_ROW: Self;
    /// The least a pivoted Cholesky residual diagonal may fall below zero, absolutely, before
    /// the pair matrix is called not positive semidefinite (a pair matrix of rounded integrals
    /// is positive semidefinite only to the rounding of its arithmetic).
    const PSD_SLACK_ABSOLUTE: Self;
    /// The same, relative to the largest initial diagonal of the pair matrix; the slack is the
    /// larger of the two.
    const PSD_SLACK_RELATIVE: Self;
    /// The least tolerance a pivoted Cholesky stops at: a smaller one asks for pivots below the
    /// rounding of the diagonal it reads.
    const CHOLESKY_FLOOR: Self;
    /// The width of a bisection bracket (in Hartree) at which the search for a Fermi level stops.
    const BISECTION_STOP: Self;
    /// The fraction of the band capacity by which an electron count may exceed it before the
    /// Fermi search refuses the count: the rounding of the capacity sum (zero for float64, which
    /// keeps the absolute allowance alone).
    const CAPACITY_SLACK: Self;
    /// The least norm, relative to a unit vector, that a correction keeps after it is
    /// orthogonalized against a search subspace for it to be a new direction. The correction is
    /// orthogonalized twice, so a remainder the size of the rounding of the subtraction is a few
    /// epsilons times the square root of the subspace size (about 1e-6 for a 14-vector float32
    /// subspace, 8e-7 for 48); the float32 value is 1e-5, which a correction of 2.5e-4 that a
    /// float32 UHF search needed (a root at a residual of 2.6e-5) clears. Float64 keeps 1e-8.
    const NEW_DIRECTION: Self;
    /// The most a matrix may differ from its adjoint, relative to its largest entry (at least
    /// one), and still be taken as Hermitian: the rounding of the arithmetic that formed it.
    const ADJOINT_TOLERANCE: Self;
    /// The most the weights of a discrete probability distribution may sum away from one (the
    /// rounding of its normalization) and still be taken as normalized.
    const NORMALIZATION_TOLERANCE: Self;
    /// The most `1 - |<a|b>|` may be for two normalized state vectors to be taken as the same
    /// state up to a phase (the rounding of the arithmetic that prepared them).
    const STATE_OVERLAP_TOLERANCE: Self;
    /// The unit a tolerance a caller enters is raised to when it lies below the rounding of the
    /// quantity it bounds: a tolerance of `k` units is never below `k` of these. Zero at float64,
    /// where no tolerance is raised (the entered value is used as given); one machine epsilon at
    /// float32, where a tolerance under a few epsilons asks for what the arithmetic cannot give.
    const TOLERANCE_UNIT: Self;
    /// Whether a long series of small terms added to a running sum (the Taylor series of an
    /// exponential action) keeps its rounding error in a compensation term (Neumaier). True at
    /// float32, where each addition loses a sixth of a digit in a million; false at float64,
    /// whose sums are the plain ones, bit for bit.
    const COMPENSATED_SERIES: bool;
    /// Whether the Pulay weights of an extrapolation are the minimum-norm solve of the
    /// normalized, bordered system or the plain LU solve of the bordered Gram system
    /// ([`crate::pulay::pulay_weights`]). The float64 solvers keep the LU solve they had, so
    /// their iterations are unchanged to the bit; a scalar that cannot trust an LU solve of a
    /// Gram matrix of squared errors takes the minimum-norm one.
    const PULAY_MINIMUM_NORM: bool;
    /// The relative size below which a mode of the normalized Pulay system is dropped from its
    /// solution: a mode of relative size `t` is known to the rounding unit of the Gram matrix
    /// divided by `t`, so the cutoff is the same fraction of that unit, whatever the scalar.
    const PULAY_TRUNCATION: Self;
    /// The relative margin on the squared norm of the smallest stored error within which the
    /// extrapolated error of a Pulay solve still counts as minimal (the rounding of the equality
    /// case). The one definition of the molecular and the periodic mixers.
    const PULAY_MARGIN: Self;
    /// A literal of an algorithm, rounded once to this type.
    fn constant(value: f64) -> Self;
    /// The value as the `f64` an outside format holds (a Python `float`, a JSON number): the one
    /// way out of a calculation, never a step inside one.
    fn report(self) -> f64;
    /// The largest integer not above the value (saturating, zero for NaN), taken in this
    /// precision: the bin of a coordinate in a cell list, with no step through `f64`.
    fn floor_index(self) -> i64;
    /// The absolute value.
    fn mag(self) -> Self;
    /// The square root.
    fn root(self) -> Self;
    /// `sqrt(self^2 + other^2)` without undue overflow.
    fn hyp(self, other: Self) -> Self;
    /// The magnitude of `self` with the sign of `sign`.
    fn copy_sign(self, sign: Self) -> Self;
    /// One with the sign of `self` (`-1` for a negative zero).
    fn sgn(self) -> Self;
    /// The Euclidean remainder: `self` modulo `modulus`, on `[0, |modulus|)` (the exact `fmod`
    /// of the standard library, shifted into range).
    fn rem_euclid(self, modulus: Self) -> Self;
    /// The IEEE total order.
    fn total_order(self, other: Self) -> std::cmp::Ordering;
    /// Whether the value is neither infinite nor NaN.
    fn is_finite_value(self) -> bool;
    /// Runs the product on the context's device when this precision has one and the shape rule
    /// of [`multiply_in`] sends it there; whether it did.
    /// Transforms the row-major array `values` of `shape` on the context's device when this
    /// precision has one and the shape rule of [`crate::fft::Fft3`] sends it there (a forward
    /// transform is unscaled, an inverse one carries `1/N`); whether it did.
    #[doc(hidden)]
    fn transform_on_device(
        ctx: &Context,
        shape: [usize; 3],
        values: &mut [Complex<Self>],
        inverse: bool,
    ) -> Result<bool>;
    /// The fused Poisson solve `workspace <- ifft(fft(workspace) * kernel)` on the device, under
    /// the same rule; whether it ran.
    #[doc(hidden)]
    fn solve_on_device(
        ctx: &Context,
        shape: [usize; 3],
        workspace: &mut crate::plane::Plane<Self>,
        kernel: &crate::plane::Plane<Self>,
    ) -> Result<bool>;
    /// An array of the points of `shape` in page-aligned memory the device reads and writes with
    /// no copy, when this precision has a device the context holds and the shape rule sends a
    /// transform of that extent to it; `None` for the host's array.
    #[doc(hidden)]
    fn pages_on_device(
        ctx: &Context,
        shape: [usize; 3],
    ) -> Result<Option<crate::plane::Pages<Self>>>;
    /// The bytes [`Real::pages_on_device`] reserves, `None` when it makes no array.
    #[doc(hidden)]
    fn pages_bytes(ctx: &Context, shape: [usize; 3]) -> Option<usize>;
    /// The numbers of a page-aligned float32 array as this precision's (`None` but at float32).
    #[doc(hidden)]
    fn page_view(shared: &mandacaru_gpu::Shared<Complex32>) -> Option<&[Complex<Self>]>;
    /// [`Real::page_view`], mutably.
    #[doc(hidden)]
    fn page_view_mut(shared: &mut mandacaru_gpu::Shared<Complex32>)
        -> Option<&mut [Complex<Self>]>;
    /// The four real products of a Gram tile of `count x n` real and imaginary planes in one
    /// device submission, when this precision has a device and each product is above its
    /// break-even; whether it ran. See [`complex_gram_in`].
    #[doc(hidden)]
    fn gram_tile_on_device(
        ctx: &Context,
        planes: [&[Self]; 2],
        count: usize,
        n: usize,
        real: &mut [Self],
        imag: &mut [Self],
    ) -> Result<bool>;
    #[doc(hidden)]
    fn multiply_on_device(
        ctx: &Context,
        transpose_a: bool,
        a: &MatrixRef<'_, Self>,
        b: &MatrixRef<'_, Self>,
        c: &mut MatrixMut<'_, Self>,
        alpha: Self,
        beta: Self,
    ) -> Result<bool>;
    #[doc(hidden)]
    fn multiply_platform(
        transpose_a: bool,
        a: &MatrixRef<'_, Self>,
        b: &MatrixRef<'_, Self>,
        c: &mut MatrixMut<'_, Self>,
        alpha: Self,
        beta: Self,
    );
    /// `C = alpha * A * B^T + beta * C` (`A` is `m x k`, `B` is `n x k`) on the calling thread.
    #[doc(hidden)]
    fn multiply_nt_platform(
        a: &MatrixRef<'_, Self>,
        b: &MatrixRef<'_, Self>,
        c: &mut MatrixMut<'_, Self>,
        alpha: Self,
        beta: Self,
    );
    /// `C = alpha * A * A^T + beta * C` (lower triangle `'L'`) on the calling thread; returns
    /// `true` when executed by a native `SYRK` kernel (caller falls back to `multiply_nt_platform`
    /// if `false`).
    #[doc(hidden)]
    fn syrk_lower_platform(
        a: &MatrixRef<'_, Self>,
        c: &mut MatrixMut<'_, Self>,
        alpha: Self,
        beta: Self,
    ) -> bool;
    /// `C = alpha op(A) B + beta C` of complex matrices by the platform's complex product, `op`
    /// the identity or the conjugate transpose; `false` when the platform has none.
    #[doc(hidden)]
    fn complex_platform(
        adjoint_a: bool,
        a: &ComplexRef<'_, Self>,
        b: &ComplexRef<'_, Self>,
        c: &mut ComplexMut<'_, Self>,
        alpha: Complex<Self>,
        beta: Complex<Self>,
    ) -> bool;
}
/// The terms added in order from `-0`, the start of the standard library's `sum` of floats (so a
/// sum of no terms, or of negative zeros, is the bit pattern `Iterator::sum` gives): the one
/// plain left-to-right sum, in either precision.
pub fn running_sum<T: Real>(terms: impl IntoIterator<Item = T>) -> T {
    terms.into_iter().fold(-T::ZERO, |sum, term| sum + term)
}
/// A running sum over many terms of mixed sign and large partial sums (an energy over a grid): at
/// float64 each term is added to the sum in order, the bits of `energy += term`; at float32 the
/// rounding of every addition is kept in a compensation (Neumaier), so the sum is the float32
/// rounding of the exact sum of the terms, not of a few thousand roundings of partial sums.
#[derive(Clone, Copy, Debug)]
pub struct Accumulator<T: Real> {
    sum: T,
    compensation: T,
}
impl<T: Real> Accumulator<T> {
    /// A sum that starts at `start`.
    pub fn new(start: T) -> Self {
        Self {
            sum: start,
            compensation: T::ZERO,
        }
    }
    /// Adds `term`.
    pub fn add(&mut self, term: T) {
        if T::PRECISION == crate::storage::Precision::Float64 {
            self.sum += term;
            return;
        }
        let next = self.sum + term;
        self.compensation += if self.sum.mag() >= term.mag() {
            (self.sum - next) + term
        } else {
            (term - next) + self.sum
        };
        self.sum = next;
    }
    /// The sum of every term added.
    pub fn total(&self) -> T {
        if T::PRECISION == crate::storage::Precision::Float64 {
            self.sum
        } else {
            self.sum + self.compensation
        }
    }
}
/// A tolerance a caller entered (`f64`) in the precision `T` of the run: rounded once, and never
/// below `multiple` [`Real::TOLERANCE_UNIT`]s, the rounding of the quantity it bounds (at `f64`,
/// whose unit is zero, the value as entered).
pub fn raised_tolerance<T: Real>(requested: f64, multiple: u32) -> T {
    let (asked, least) = (
        T::constant(requested),
        T::constant(f64::from(multiple)) * T::TOLERANCE_UNIT,
    );
    if asked < least {
        least
    } else {
        asked
    }
}
mod sealed {
    pub trait Sealed {}
}
macro_rules! real_scalar {
    ($t:ident, $accelerate:ident, $precision:ident, $jacobi_stop:expr, $jacobi_skip:expr,
     $qr_tolerance:expr, $accept:expr, $psd_absolute:expr, $psd_relative:expr,
     $cholesky_floor:expr, $bisection_stop:expr, $capacity_slack:expr, $new_direction:expr,
     $hermitian:expr, $normalized:expr, $overlap:expr, $unit:expr, $compensated:expr,
     $pulay_minimum_norm:expr, $pulay_truncation:expr, $pulay_margin:expr, $device:ident,
     $transform:path, $solve:path, $pages:path, $pages_bytes:path, $view:path,
     $view_mut:path, $gram:path, $complex:ident, $linux_blas:ident, $linux_complex:ident,
     $linux_nt:ident, $linux_syrk:ident) => {
        impl sealed::Sealed for $t {}
        impl Real for $t {
            const ZERO: Self = 0.;
            const ONE: Self = 1.;
            const PRECISION: crate::storage::Precision = crate::storage::Precision::$precision;
            const EPS: Self = $t::EPSILON;
            const TINY: Self = $t::MIN_POSITIVE;
            const JACOBI_STOP: Self = $jacobi_stop;
            const JACOBI_SKIP: Self = $jacobi_skip;
            const QR_TOLERANCE: Self = $qr_tolerance;
            const ACCEPT_PER_ROW: Self = $accept;
            const PSD_SLACK_ABSOLUTE: Self = $psd_absolute;
            const PSD_SLACK_RELATIVE: Self = $psd_relative;
            const CHOLESKY_FLOOR: Self = $cholesky_floor;
            const BISECTION_STOP: Self = $bisection_stop;
            const CAPACITY_SLACK: Self = $capacity_slack;
            const NEW_DIRECTION: Self = $new_direction;
            const ADJOINT_TOLERANCE: Self = $hermitian;
            const NORMALIZATION_TOLERANCE: Self = $normalized;
            const STATE_OVERLAP_TOLERANCE: Self = $overlap;
            const TOLERANCE_UNIT: Self = $unit;
            const COMPENSATED_SERIES: bool = $compensated;
            const PULAY_MINIMUM_NORM: bool = $pulay_minimum_norm;
            const PULAY_TRUNCATION: Self = $pulay_truncation;
            const PULAY_MARGIN: Self = $pulay_margin;
            fn constant(value: f64) -> Self {
                value as $t
            }
            fn report(self) -> f64 {
                f64::from(self)
            }
            fn floor_index(self) -> i64 {
                $t::floor(self) as i64
            }
            fn mag(self) -> Self {
                $t::abs(self)
            }
            fn root(self) -> Self {
                $t::sqrt(self)
            }
            fn hyp(self, other: Self) -> Self {
                $t::hypot(self, other)
            }
            fn copy_sign(self, sign: Self) -> Self {
                $t::copysign(self, sign)
            }
            fn sgn(self) -> Self {
                $t::signum(self)
            }
            fn rem_euclid(self, modulus: Self) -> Self {
                $t::rem_euclid(self, modulus)
            }
            fn total_order(self, other: Self) -> std::cmp::Ordering {
                $t::total_cmp(&self, &other)
            }
            fn is_finite_value(self) -> bool {
                $t::is_finite(self)
            }
            fn multiply_on_device(
                ctx: &Context,
                transpose_a: bool,
                a: &MatrixRef<'_, Self>,
                b: &MatrixRef<'_, Self>,
                c: &mut MatrixMut<'_, Self>,
                alpha: Self,
                beta: Self,
            ) -> Result<bool> {
                $device(ctx, transpose_a, a, b, c, alpha, beta)
            }
            fn gram_tile_on_device(
                ctx: &Context,
                planes: [&[Self]; 2],
                count: usize,
                n: usize,
                real: &mut [Self],
                imag: &mut [Self],
            ) -> Result<bool> {
                $gram(ctx, planes, count, n, real, imag)
            }
            fn transform_on_device(
                ctx: &Context,
                shape: [usize; 3],
                values: &mut [Complex<Self>],
                inverse: bool,
            ) -> Result<bool> {
                $transform(ctx, shape, values, inverse)
            }
            fn solve_on_device(
                ctx: &Context,
                shape: [usize; 3],
                workspace: &mut crate::plane::Plane<Self>,
                kernel: &crate::plane::Plane<Self>,
            ) -> Result<bool> {
                $solve(ctx, shape, workspace, kernel)
            }
            fn pages_on_device(
                ctx: &Context,
                shape: [usize; 3],
            ) -> Result<Option<crate::plane::Pages<Self>>> {
                $pages(ctx, shape)
            }
            fn pages_bytes(ctx: &Context, shape: [usize; 3]) -> Option<usize> {
                $pages_bytes(ctx, shape)
            }
            fn page_view(shared: &mandacaru_gpu::Shared<Complex32>) -> Option<&[Complex<Self>]> {
                $view(shared)
            }
            fn page_view_mut(
                shared: &mut mandacaru_gpu::Shared<Complex32>,
            ) -> Option<&mut [Complex<Self>]> {
                $view_mut(shared)
            }
            fn multiply_platform(
                transpose_a: bool,
                a: &MatrixRef<'_, Self>,
                b: &MatrixRef<'_, Self>,
                c: &mut MatrixMut<'_, Self>,
                alpha: Self,
                beta: Self,
            ) {
                #[cfg(target_os = "macos")]
                if accelerate::$accelerate(transpose_a, a, b, c, alpha, beta) {
                    return;
                }
                #[cfg(target_os = "linux")]
                if crate::lapack::$linux_blas(transpose_a, a, b, c, alpha, beta) {
                    return;
                }
                let left =
                    DMatrixView::from_slice_with_strides(a.values, a.rows, a.columns, 1, a.leading);
                let right =
                    DMatrixView::from_slice_with_strides(b.values, b.rows, b.columns, 1, b.leading);
                let mut result = DMatrixViewMut::from_slice_with_strides_mut(
                    &mut *c.values,
                    c.rows,
                    c.columns,
                    1,
                    c.leading,
                );
                if transpose_a {
                    result.gemm_tr(alpha, &left, &right, beta);
                } else {
                    result.gemm(alpha, &left, &right, beta);
                }
            }
            fn multiply_nt_platform(
                a: &MatrixRef<'_, Self>,
                b: &MatrixRef<'_, Self>,
                c: &mut MatrixMut<'_, Self>,
                alpha: Self,
                beta: Self,
            ) {
                #[cfg(target_os = "linux")]
                if crate::lapack::$linux_nt(a, b, c, alpha, beta) {
                    return;
                }
                let left =
                    DMatrixView::from_slice_with_strides(a.values, a.rows, a.columns, 1, a.leading);
                let right_t =
                    DMatrixView::from_slice_with_strides(b.values, b.rows, b.columns, 1, b.leading)
                        .transpose();
                let mut result = DMatrixViewMut::from_slice_with_strides_mut(
                    &mut *c.values,
                    c.rows,
                    c.columns,
                    1,
                    c.leading,
                );
                result.gemm(alpha, &left, &right_t, beta);
            }
            fn syrk_lower_platform(
                a: &MatrixRef<'_, Self>,
                c: &mut MatrixMut<'_, Self>,
                alpha: Self,
                beta: Self,
            ) -> bool {
                #[cfg(target_os = "linux")]
                {
                    crate::lapack::$linux_syrk(a, c, alpha, beta)
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (a, c, alpha, beta);
                    false
                }
            }
            fn complex_platform(
                adjoint_a: bool,
                a: &ComplexRef<'_, Self>,
                b: &ComplexRef<'_, Self>,
                c: &mut ComplexMut<'_, Self>,
                alpha: Complex<Self>,
                beta: Complex<Self>,
            ) -> bool {
                #[cfg(target_os = "macos")]
                {
                    accelerate::$complex(adjoint_a, a, b, c, alpha, beta)
                }
                #[cfg(target_os = "linux")]
                {
                    crate::lapack::$linux_complex(adjoint_a, a, b, c, alpha, beta)
                }
                #[cfg(not(any(target_os = "macos", target_os = "linux")))]
                {
                    let _ = (adjoint_a, a, b, c, alpha, beta);
                    false
                }
            }
        }
    };
}
real_scalar!(
    f64,
    multiply_f64,
    Float64,
    1e-15,
    1e-18,
    1e-14,
    1e-13,
    1e-9,
    0.,
    0.,
    1e-13,
    0.,
    1e-8,
    1e-10,
    1e-9,
    1e-8,
    0.,
    false,
    false,
    1e-12,
    1e-6,
    float64_on_device,
    crate::device::float64_transform,
    crate::device::float64_solve,
    crate::device::no_pages,
    crate::device::no_pages_bytes,
    crate::device::no_view,
    crate::device::no_view_mut,
    crate::device::float64_gram_tile,
    multiply_complex_f64,
    dgemm_local,
    zgemm_local,
    dgemm_nt_local,
    dsyrk_local
);
real_scalar!(
    f32,
    multiply_f32,
    Float32,
    5e-7,
    5e-10,
    1.2e-7,
    5e-5,
    1e-4,
    1e-3,
    1e-5,
    1e-6,
    16. * f32::EPSILON,
    1e-5,
    1e-4,
    1e-4,
    1e-5,
    f32::EPSILON,
    true,
    true,
    1e-4,
    1e-4,
    float32_on_device,
    crate::device::float32_transform,
    crate::device::float32_solve,
    crate::device::float32_pages,
    crate::device::float32_pages_bytes,
    crate::device::float32_view,
    crate::device::float32_view_mut,
    crate::device::float32_gram_tile,
    multiply_complex_f32,
    sgemm_local,
    cgemm_local,
    sgemm_nt_local,
    ssyrk_local
);

/// Float64 matrix product on CUDA when the device supports float64 (`cublasDgemm_v2`).
fn float64_on_device(
    ctx: &Context,
    transpose_a: bool,
    a: &MatrixRef<'_, f64>,
    b: &MatrixRef<'_, f64>,
    c: &mut MatrixMut<'_, f64>,
    alpha: f64,
    beta: f64,
) -> Result<bool> {
    let Some(device) = ctx.device() else {
        return Ok(false);
    };
    if !device.supports_f64() {
        return Ok(false);
    }
    let (rows, inner) = if transpose_a {
        (a.columns, a.rows)
    } else {
        (a.rows, a.columns)
    };
    if validate(a.values.len(), a.rows, a.columns, a.leading).is_err()
        || validate(b.values.len(), b.rows, b.columns, b.leading).is_err()
        || validate(c.values.len(), c.rows, c.columns, c.leading).is_err()
        || rows == 0
        || b.columns == 0
        || inner == 0
        || inner != b.rows
        || c.rows != rows
        || c.columns != b.columns
        || !alpha.is_finite()
        || !beta.is_finite()
    {
        return Ok(false);
    }
    let flops = rows
        .saturating_mul(b.columns)
        .saturating_mul(inner)
        .saturating_mul(2);
    if flops < DEVICE_PRODUCT_FLOPS {
        ctx.note_host(crate::device::Kernel::Product);
        return Ok(false);
    }
    let staged = [
        a.columns * a.leading,
        b.columns * b.leading,
        c.columns * c.leading,
    ]
    .iter()
    .fold(0usize, |sum, entries| {
        sum.saturating_add(mandacaru_gpu::staging_bytes(entries.saturating_mul(8)))
    });
    let Ok(_staging) = ctx.reserve(staged) else {
        ctx.note_host_or_refused(crate::device::Kernel::Product, false);
        return Ok(false);
    };
    if device
        .gemm_f64(
            transpose_a,
            rows,
            b.columns,
            inner,
            alpha,
            a.values,
            a.leading,
            b.values,
            b.leading,
            beta,
            &mut *c.values,
            c.leading,
        )
        .is_err()
    {
        ctx.note_host_or_refused(crate::device::Kernel::Product, false);
        return Ok(false);
    }
    ctx.note_device(crate::device::Kernel::Product);
    Ok(true)
}

/// Floating-point operations (`2 m n k`) from which a matrix product is sent to the device.
///
/// - **Linux (CUDA):** `1` — GPU is used by default for all matrix products when CUDA is available.
/// - **macOS (Metal, Apple M3):** `2^34` (`2048^3`).
#[cfg(target_os = "linux")]
pub const DEVICE_PRODUCT_FLOPS: usize = 1;
#[cfg(not(target_os = "linux"))]
pub const DEVICE_PRODUCT_FLOPS: usize = 1 << 34;

/// Floating-point operations of the four products of a Gram tile (`4 * 2 * count * n^2`)
/// from which they go to the device.
///
/// - **Linux (CUDA):** `1` — GPU is used by default for all Gram tiles when CUDA is available.
/// - **macOS (Metal, Apple M3):** `2^33` (`4096 x 512`).
#[cfg(target_os = "linux")]
pub const DEVICE_GRAM_FLOPS: usize = 1;
#[cfg(not(target_os = "linux"))]
pub const DEVICE_GRAM_FLOPS: usize = 1 << 33;

/// The float32 product on the device, when the shape rule sends it there: at least
/// [`DEVICE_PRODUCT_FLOPS`] operations, a layout the shaders take, and a context with a device.
/// The route is a function of the shape (and of whether the context has a device), never of the
/// thread count, the lane or the free memory. The arrays the device stages are reserved in the
/// context's budget for the call. A product the device cannot take above its break-even (a
/// budget that cannot hold the staging, a layout the shaders refuse, a failed submission) is the
/// host's, the same calculation, counted in the run log as work the device could not take.
fn float32_on_device(
    ctx: &Context,
    transpose_a: bool,
    a: &MatrixRef<'_, f32>,
    b: &MatrixRef<'_, f32>,
    c: &mut MatrixMut<'_, f32>,
    alpha: f32,
    beta: f32,
) -> Result<bool> {
    match product_on_device(ctx, transpose_a, a, b, c, alpha, beta) {
        Ok(ran) => Ok(ran),
        Err(_) => {
            ctx.note_host_or_refused(crate::device::Kernel::Product, false);
            Ok(false)
        }
    }
}

/// The device route of [`float32_on_device`], whose errors that function turns into the host's
/// run. `c` is written only when the device has finished.
fn product_on_device(
    ctx: &Context,
    transpose_a: bool,
    a: &MatrixRef<'_, f32>,
    b: &MatrixRef<'_, f32>,
    c: &mut MatrixMut<'_, f32>,
    alpha: f32,
    beta: f32,
) -> Result<bool> {
    let Some(device) = ctx.device() else {
        return Ok(false);
    };
    let (rows, inner) = if transpose_a {
        (a.columns, a.rows)
    } else {
        (a.rows, a.columns)
    };
    let flops = rows
        .saturating_mul(b.columns)
        .saturating_mul(inner)
        .saturating_mul(2);
    // A product whose storage, dimensions or factors are wrong is the host's to refuse.
    if validate(a.values.len(), a.rows, a.columns, a.leading).is_err()
        || validate(b.values.len(), b.rows, b.columns, b.leading).is_err()
        || validate(c.values.len(), c.rows, c.columns, c.leading).is_err()
        || inner != b.rows
        || c.rows != rows
        || c.columns != b.columns
        || !alpha.is_finite()
        || !beta.is_finite()
    {
        return Ok(false);
    }
    // Below the break-even the host is the faster route, by the measurement behind the constant:
    // counted in the run log, not silent.
    if flops < DEVICE_PRODUCT_FLOPS {
        ctx.note_host(crate::device::Kernel::Product);
        return Ok(false);
    }
    // From here the device takes the product: a layout it cannot take as it stands (a leading
    // dimension that is not a multiple of four) is repacked into one it can; what it cannot do at
    // all is the host's, counted.
    let repack = |m: &MatrixRef<'_, f32>| -> Result<Option<(Vec<f32>, usize)>> {
        if m.leading % 4 == 0 {
            return Ok(None);
        }
        let leading = m.leading.next_multiple_of(4);
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(crate::product(&[leading, m.columns])?)
            .map_err(|_| Error::Allocation)?;
        packed.resize(leading * m.columns, 0f32);
        for j in 0..m.columns {
            packed[j * leading..j * leading + m.rows]
                .copy_from_slice(&m.values[j * m.leading..j * m.leading + m.rows]);
        }
        Ok(Some((packed, leading)))
    };
    let packed = (|| -> Result<_> {
        let held = |m: &MatrixRef<'_, f32>| -> Result<usize> {
            Ok(if m.leading % 4 == 0 {
                0
            } else {
                crate::product(&[m.leading.next_multiple_of(4), m.columns, 4])?
            })
        };
        let result_bytes = if c.leading % 4 == 0 {
            0
        } else {
            crate::product(&[c.leading.next_multiple_of(4), c.columns, 4])?
        };
        let reserved = ctx.reserve(
            held(a)?
                .checked_add(held(b)?)
                .and_then(|s| s.checked_add(result_bytes))
                .ok_or(Error::Overflow)?,
        )?;
        Ok((repack(a)?, repack(b)?, reserved))
    })()?;
    let (packed_a, packed_b, _repacked) = packed;
    let (a_values, a_leading) = match &packed_a {
        Some((values, leading)) => (values.as_slice(), *leading),
        None => (a.values, a.leading),
    };
    let (b_values, b_leading) = match &packed_b {
        Some((values, leading)) => (values.as_slice(), *leading),
        None => (b.values, b.leading),
    };
    let (c_rows, c_columns, c_leading) = (c.rows, c.columns, c.leading);
    // The result is repacked too when its leading dimension needs it: copied in when `beta` reads
    // it, and out after the product.
    let padded = c_leading % 4 != 0;
    let leading_c = if padded {
        c_leading.next_multiple_of(4)
    } else {
        c_leading
    };
    let mut scratch: Vec<f32> = Vec::new();
    if padded {
        scratch
            .try_reserve_exact(crate::product(&[leading_c, c_columns])?)
            .map_err(|_| Error::Allocation)?;
        scratch.resize(leading_c * c_columns, 0f32);
        if beta != 0. {
            for j in 0..c_columns {
                scratch[j * leading_c..j * leading_c + c_rows]
                    .copy_from_slice(&c.values[j * c_leading..j * c_leading + c_rows]);
            }
        }
    }
    use mandacaru_gpu::{GemmJob, GemmOperand, GemmResult, Source, Target};
    let mut job = GemmJob {
        a: GemmOperand {
            source: Source::Host(a_values),
            rows: a.rows,
            columns: a.columns,
            leading: a_leading,
        },
        transpose_a,
        b: GemmOperand {
            source: Source::Host(b_values),
            rows: b.rows,
            columns: b.columns,
            leading: b_leading,
        },
        c: GemmResult {
            target: if padded {
                Target::Host(scratch.as_mut_slice())
            } else {
                Target::Host(&mut *c.values)
            },
            rows: c_rows,
            columns: c_columns,
            leading: leading_c,
        },
        alpha,
        beta,
    };
    if !device.supports_gemm(&job) {
        return Err(Error::Kernel(format!(
            "the device cannot take a float32 product of {rows} x {} x {inner}",
            b.columns
        )));
    }
    // The device stages the three matrices (padded to their last column's row stride), each in
    // a staging buffer of its class: reserved here before the call acquires them.
    let staged = [
        a.columns * a_leading,
        b.columns * b_leading,
        c_columns * leading_c,
    ]
    .iter()
    .fold(0usize, |sum, entries| {
        sum.saturating_add(mandacaru_gpu::staging_bytes(entries.saturating_mul(4)))
    });
    let _staging = ctx.reserve(staged)?;
    device
        .gemm_f32(std::slice::from_mut(&mut job))
        .map_err(|e| Error::Kernel(e.to_string()))?;
    if padded {
        for j in 0..c_columns {
            c.values[j * c_leading..j * c_leading + c_rows]
                .copy_from_slice(&scratch[j * leading_c..j * leading_c + c_rows]);
        }
    }
    ctx.note_device(crate::device::Kernel::Product);
    Ok(true)
}

/// The float32 name of [`complex_gram_in`], kept until its callers name the precision by type.
pub fn complex_gram_f32(
    ctx: &Context,
    values: &[Complex32],
    rows: usize,
    columns: usize,
    scale: f32,
) -> Result<DMatrix<Complex32>> {
    complex_gram_in(ctx, values, rows, columns, scale)
}

/// Hermitian Gram matrix `scale * conj(V)^T V` of column-major complex samples (`rows` points by
/// `columns` functions), in the precision of the samples: the four real products of the real and
/// imaginary planes, summed over tiles of points. Each tile goes through [`multiply_in`], so a
/// product large enough runs on the device at float32.
pub fn complex_gram_in<T: Real>(
    ctx: &Context,
    values: &[Complex<T>],
    rows: usize,
    columns: usize,
    scale: T,
) -> Result<DMatrix<Complex<T>>> {
    validate(values.len(), rows, columns, rows)?;
    if rows == 0 || columns == 0 || !scale.is_finite_value() {
        return Err(Error::Invalid(
            "invalid complex Gram dimensions or scale".into(),
        ));
    }
    let tile = rows.min(GRAM_TILE);
    let n = columns;
    let mut real_plane = ctx.allocate::<T>(crate::product(&[tile, n])?)?;
    let mut imag_plane = ctx.allocate::<T>(crate::product(&[tile, n])?)?;
    let mut real = vec![T::ZERO; n * n];
    let mut imag = vec![T::ZERO; n * n];
    for start in (0..rows).step_by(tile) {
        let count = tile.min(rows - start);
        for j in 0..n {
            let column = &values[j * rows + start..j * rows + start + count];
            for (k, value) in column.iter().enumerate() {
                real_plane.as_mut_slice()[j * count + k] = value.re;
                imag_plane.as_mut_slice()[j * count + k] = value.im;
            }
        }
        let (re, im) = (real_plane.as_slice(), imag_plane.as_slice());
        // A float32 tile above the device's break-even is four products in one submission.
        if T::gram_tile_on_device(
            ctx,
            [&re[..count * n], &im[..count * n]],
            count,
            n,
            real.as_mut_slice(),
            imag.as_mut_slice(),
        )? {
            continue;
        }
        fn plane<T>(values: &[T], count: usize, n: usize) -> MatrixRef<'_, T> {
            MatrixRef {
                values,
                rows: count,
                columns: n,
                leading: count,
            }
        }
        // Re = Ar^T Ar + Ai^T Ai, Im = Ar^T Ai - Ai^T Ar.
        for (target, left, right, sign) in [
            (0, re, re, T::ONE),
            (0, im, im, T::ONE),
            (1, re, im, T::ONE),
            (1, im, re, -T::ONE),
        ] {
            let destination = if target == 0 { &mut real } else { &mut imag };
            multiply_in(
                ctx,
                true,
                plane(left, count, n),
                plane(right, count, n),
                MatrixMut {
                    values: destination.as_mut_slice(),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                sign,
                T::ONE,
            )?;
        }
    }
    let mut out = DMatrix::zeros(n, n);
    for i in 0..n {
        out[(i, i)] = Complex::new(real[i + n * i] * scale, T::ZERO);
        for j in i + 1..n {
            let value = Complex::new(real[i + n * j] * scale, imag[i + n * j] * scale);
            out[(i, j)] = value;
            out[(j, i)] = value.conj();
        }
    }
    Ok(out)
}
/// Points of a tile of [`complex_gram_in`]: the planes of a tile are `GRAM_TILE x columns`.
const GRAM_TILE: usize = 4096;

/// The side of the square tiles of the transposition in [`complex_product`].
const TRANSPOSE_TILE: usize = 32;

/// The real and imaginary planes of a complex matrix, each column-major with the matrix's rows.
fn split_planes<T: Real>(a: DMatrixView<'_, Complex<T>>) -> [Vec<T>; 2] {
    let rows = a.nrows();
    let mut real = vec![T::ZERO; rows * a.ncols()];
    let mut imaginary = vec![T::ZERO; rows * a.ncols()];
    for (j, column) in a.column_iter().enumerate() {
        let (re, im) = (
            &mut real[j * rows..(j + 1) * rows],
            &mut imaginary[j * rows..(j + 1) * rows],
        );
        for ((value, re), im) in column.iter().zip(re).zip(im) {
            *re = value.re;
            *im = value.im;
        }
    }
    [real, imaginary]
}

/// `op(A) B` for complex column-major matrices, `op` the identity or (with `adjoint`) the
/// conjugate transpose, by four real products of the real and imaginary planes (the platform
/// `multiply`): a complex matrix product in nalgebra's generic loops is several times slower.
pub fn complex_product<T: Real>(
    a: DMatrixView<'_, Complex<T>>,
    adjoint: bool,
    b: DMatrixView<'_, Complex<T>>,
) -> Result<DMatrix<Complex<T>>> {
    let (rows, inner) = if adjoint {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    let columns = b.ncols();
    if inner != b.nrows() {
        return Err(Error::Invalid(
            "complex matrix product dimensions disagree".into(),
        ));
    }
    if rows == 0 || columns == 0 || inner == 0 {
        return Ok(DMatrix::zeros(rows, columns));
    }
    // The planes of `op(A)` (`rows x inner`) and of `B` (`inner x columns`), column-major. `A` is
    // split into its planes in the order it is stored, a column after a column; an adjoint is
    // then the conjugate transpose of those planes, tile by tile (the same numbers as reading
    // `A` element by element, without a stride through the whole matrix at every write).
    let mut left = split_planes(a);
    if adjoint {
        let (stored_rows, stored_columns) = a.shape();
        let mut transposed = [
            vec![T::ZERO; stored_rows * stored_columns],
            vec![T::ZERO; stored_rows * stored_columns],
        ];
        for (plane, target) in transposed.iter_mut().enumerate() {
            let source = &left[plane];
            for tile_row in (0..stored_rows).step_by(TRANSPOSE_TILE) {
                for tile_column in (0..stored_columns).step_by(TRANSPOSE_TILE) {
                    for column in tile_column..(tile_column + TRANSPOSE_TILE).min(stored_columns) {
                        for row in tile_row..(tile_row + TRANSPOSE_TILE).min(stored_rows) {
                            let value = source[row + stored_rows * column];
                            // The conjugate: the imaginary plane changes sign.
                            target[column + stored_columns * row] =
                                if plane == 1 { -value } else { value };
                        }
                    }
                }
            }
        }
        left = transposed;
    }
    let right = split_planes(b);
    let mut planes = [vec![T::ZERO; rows * columns], vec![T::ZERO; rows * columns]];
    // Re = Ar Br - Ai Bi, Im = Ar Bi + Ai Br.
    let (plus, minus) = (T::ONE, -T::ONE);
    for (plane, l, r, alpha) in [
        (0, 0, 0, plus),
        (0, 1, 1, minus),
        (1, 0, 1, plus),
        (1, 1, 0, plus),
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
                values: &mut planes[plane],
                rows,
                columns,
                leading: rows,
            },
            alpha,
            T::ONE,
        )?;
    }
    Ok(DMatrix::from_fn(rows, columns, |i, j| {
        Complex::new(planes[0][i + rows * j], planes[1][i + rows * j])
    }))
}

/// The product `a b` of two real matrices by [`multiply`], the way `a * b` reads. Like that
/// operator it panics when the inner dimensions disagree (a programming error, not an input).
pub fn real_product<T: Real>(a: &DMatrix<T>, b: &DMatrix<T>) -> DMatrix<T> {
    assert_eq!(a.ncols(), b.nrows(), "matrix product dimensions disagree");
    let mut out = DMatrix::zeros(a.nrows(), b.ncols());
    real_product_into(a, b, &mut out);
    out
}

/// [`real_product`] into a matrix of the shape of the product.
pub fn real_product_into<T: Real>(a: &DMatrix<T>, b: &DMatrix<T>, out: &mut DMatrix<T>) {
    assert_eq!(a.ncols(), b.nrows(), "matrix product dimensions disagree");
    assert_eq!(
        out.shape(),
        (a.nrows(), b.ncols()),
        "matrix product dimensions disagree"
    );
    let result = multiply(
        MatrixRef {
            values: a.as_slice(),
            rows: a.nrows(),
            columns: a.ncols(),
            leading: a.nrows(),
        },
        MatrixRef {
            values: b.as_slice(),
            rows: b.nrows(),
            columns: b.ncols(),
            leading: b.nrows(),
        },
        MatrixMut {
            rows: a.nrows(),
            columns: b.ncols(),
            leading: a.nrows(),
            values: out.as_mut_slice(),
        },
        T::ONE,
        T::ZERO,
    );
    result.expect("the checked dimensions of a matrix product agree");
}

/// Calling-thread matrix product `out = a * b` (no nested Rayon task splitting — for use inside
/// parallel chunk loops where outer threads already saturate the CPU).
pub fn real_product_local_into<T: Real>(a: &DMatrix<T>, b: &DMatrix<T>, out: &mut DMatrix<T>) {
    assert_eq!(a.ncols(), b.nrows(), "matrix product dimensions disagree");
    assert_eq!(
        out.shape(),
        (a.nrows(), b.ncols()),
        "matrix product dimensions disagree"
    );
    multiply_block(
        false,
        MatrixRef::from_slice(a.as_slice(), a.nrows(), a.ncols()),
        MatrixRef::from_slice(b.as_slice(), b.nrows(), b.ncols()),
        MatrixMut::from_slice(out.as_mut_slice(), a.nrows(), b.ncols()),
        T::ONE,
        T::ZERO,
    )
    .expect("the checked dimensions of a matrix product agree");
}

/// Calling-thread matrix accumulation `out += a * b` (`beta = 1`, no nested Rayon splitting).
pub fn real_product_local_accum<T: Real>(a: &DMatrix<T>, b: &DMatrix<T>, out: &mut DMatrix<T>) {
    assert_eq!(a.ncols(), b.nrows(), "matrix product dimensions disagree");
    assert_eq!(
        out.shape(),
        (a.nrows(), b.ncols()),
        "matrix product dimensions disagree"
    );
    multiply_block(
        false,
        MatrixRef::from_slice(a.as_slice(), a.nrows(), a.ncols()),
        MatrixRef::from_slice(b.as_slice(), b.nrows(), b.ncols()),
        MatrixMut::from_slice(out.as_mut_slice(), a.nrows(), b.ncols()),
        T::ONE,
        T::ONE,
    )
    .expect("the checked dimensions of a matrix product agree");
}

/// Calling-thread general matrix product `C = alpha op(A) B + beta C` without nested Rayon task
/// splitting (for use inside outer parallel worker loops).
pub fn multiply_local<T: Real>(
    transpose_a: bool,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    c: MatrixMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<()> {
    multiply_block(transpose_a, a, b, c, alpha, beta)
}

/// Calling-thread `out = alpha * a * b^T + beta * out` (`a` is `m x k`, `b` is `n x k`,
/// unit-stride column-major inputs with zero transpose copy).
pub fn real_product_nt_local<T: Real>(
    a: &DMatrix<T>,
    b: &DMatrix<T>,
    out: &mut DMatrix<T>,
    alpha: T,
    beta: T,
) {
    assert_eq!(a.ncols(), b.ncols(), "matrix product dimensions disagree");
    assert_eq!(
        out.shape(),
        (a.nrows(), b.nrows()),
        "matrix product dimensions disagree"
    );
    let m = a.nrows();
    let n = b.nrows();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if beta == T::ZERO {
            out.fill(T::ZERO);
        } else if beta != T::ONE {
            for v in out.as_mut_slice() {
                *v *= beta;
            }
        }
        return;
    }
    T::multiply_nt_platform(
        &MatrixRef::from_slice(a.as_slice(), m, k),
        &MatrixRef::from_slice(b.as_slice(), n, k),
        &mut MatrixMut::from_slice(out.as_mut_slice(), m, n),
        alpha,
        beta,
    );
}

/// Calling-thread lower-triangle symmetric rank-k update `out = alpha * a * a^T + beta * out`
/// (`a` is `n x k`, `out` is `n x n`, updates lower triangle `i >= j`). Uses native `dsyrk_`/`ssyrk_`
/// when available (halving FLOPs vs `dgemm`), falling back cleanly to `real_product_nt_local`.
pub fn real_syrk_lower_local<T: Real>(
    a: &DMatrix<T>,
    k_cols: usize,
    out: &mut DMatrix<T>,
    alpha: T,
    beta: T,
) {
    let n = a.nrows();
    assert_eq!(out.shape(), (n, n), "syrk output must be n x n");
    assert!(k_cols <= a.ncols(), "k_cols exceeds a.ncols()");
    if n == 0 {
        return;
    }
    if k_cols == 0 {
        if beta == T::ZERO {
            let s = out.as_mut_slice();
            for j in 0..n {
                s[j * n + j..(j + 1) * n].fill(T::ZERO);
            }
        } else if beta != T::ONE {
            let s = out.as_mut_slice();
            for j in 0..n {
                for i in j..n {
                    s[j * n + i] *= beta;
                }
            }
        }
        return;
    }
    let a_ref = MatrixRef {
        values: &a.as_slice()[..n * k_cols],
        rows: n,
        columns: k_cols,
        leading: n,
    };
    let mut c_mut = MatrixMut::from_slice(out.as_mut_slice(), n, n);
    if T::syrk_lower_platform(&a_ref, &mut c_mut, alpha, beta) {
        return;
    }
    T::multiply_nt_platform(&a_ref, &a_ref, &mut c_mut, alpha, beta);
}

/// The inner dimension of one tile of [`quadrature_product_in`] in float32.
const QUADRATURE_TILE: usize = 1024;

/// [`real_product_in`] of a sum over many quadrature points (the inner dimension). A scalar with
/// compensated series (float32) takes the points in tiles of [`QUADRATURE_TILE`] and adds the
/// tiles' products with Neumaier's compensation: one product over a quarter of a million points
/// loses digits in its running sum, and different amounts of them on the host and on the device
/// (HBr: 0.4 eV). Float64 is `real_product_in`, bit for bit.
pub fn quadrature_product_in<T: Real>(ctx: &Context, a: &DMatrix<T>, b: &DMatrix<T>) -> DMatrix<T> {
    if !T::COMPENSATED_SERIES || a.ncols() <= QUADRATURE_TILE {
        return real_product_in(ctx, a, b);
    }
    quadrature_tiles(a, b, |left, right, out| {
        multiply_in(ctx, false, left, right, out, T::ONE, T::ZERO)
    })
}

/// [`quadrature_product_in`] on the host (float64 is [`real_product`], bit for bit).
pub fn quadrature_product<T: Real>(a: &DMatrix<T>, b: &DMatrix<T>) -> DMatrix<T> {
    if !T::COMPENSATED_SERIES || a.ncols() <= QUADRATURE_TILE {
        return real_product(a, b);
    }
    quadrature_tiles(a, b, |left, right, out| {
        multiply(left, right, out, T::ONE, T::ZERO)
    })
}

/// The compensated sum of the tiles' products, each formed by `product`.
fn quadrature_tiles<T: Real>(
    a: &DMatrix<T>,
    b: &DMatrix<T>,
    product: impl Fn(MatrixRef<'_, T>, MatrixRef<'_, T>, MatrixMut<'_, T>) -> Result<()>,
) -> DMatrix<T> {
    let inner = a.ncols();
    assert_eq!(inner, b.nrows(), "matrix product dimensions disagree");
    let (rows, columns) = (a.nrows(), b.ncols());
    let mut sum = DMatrix::<T>::zeros(rows, columns);
    let mut lost = DMatrix::<T>::zeros(rows, columns);
    let mut part = DMatrix::<T>::zeros(rows, columns);
    for at in (0..inner).step_by(QUADRATURE_TILE) {
        let n = QUADRATURE_TILE.min(inner - at);
        product(
            MatrixRef {
                values: &a.as_slice()[at * rows..(at + n) * rows],
                rows,
                columns: n,
                leading: rows,
            },
            MatrixRef {
                values: &b.as_slice()[at..],
                rows: n,
                columns,
                leading: inner,
            },
            MatrixMut {
                rows,
                columns,
                leading: rows,
                values: part.as_mut_slice(),
            },
        )
        .expect("the checked dimensions of a matrix product agree");
        for ((sum, lost), &term) in sum.iter_mut().zip(lost.iter_mut()).zip(part.iter()) {
            let total = *sum + term;
            *lost += if sum.mag() >= term.mag() {
                (*sum - total) + term
            } else {
                (term - total) + *sum
            };
            *sum = total;
        }
    }
    sum + lost
}

/// Like [`real_product`], routed through `ctx` so the product executes on GPU when available.
pub fn real_product_in<T: Real>(ctx: &Context, a: &DMatrix<T>, b: &DMatrix<T>) -> DMatrix<T> {
    assert_eq!(a.ncols(), b.nrows(), "matrix product dimensions disagree");
    let mut out = DMatrix::zeros(a.nrows(), b.ncols());
    let result = multiply_in(
        ctx,
        false,
        MatrixRef {
            values: a.as_slice(),
            rows: a.nrows(),
            columns: a.ncols(),
            leading: a.nrows(),
        },
        MatrixRef {
            values: b.as_slice(),
            rows: b.nrows(),
            columns: b.ncols(),
            leading: b.nrows(),
        },
        MatrixMut {
            rows: a.nrows(),
            columns: b.ncols(),
            leading: a.nrows(),
            values: out.as_mut_slice(),
        },
        T::ONE,
        T::ZERO,
    );
    result.expect("the checked dimensions of a matrix product agree");
    out
}

/// A column-major matrix of `T` (`f64` unless named) read in place: `rows x columns` with
/// `leading` entries between the starts of consecutive columns.
pub struct MatrixRef<'a, T = f64> {
    pub values: &'a [T],
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}
impl<'a, T> MatrixRef<'a, T> {
    #[inline]
    pub fn from_slice(values: &'a [T], rows: usize, columns: usize) -> Self {
        Self {
            values,
            rows,
            columns,
            leading: rows,
        }
    }
}
impl<T> Clone for MatrixRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for MatrixRef<'_, T> {}
/// A column-major matrix of `T` (`f64` unless named) written in place.
pub struct MatrixMut<'a, T = f64> {
    pub values: &'a mut [T],
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}
impl<'a, T> MatrixMut<'a, T> {
    #[inline]
    pub fn from_slice(values: &'a mut [T], rows: usize, columns: usize) -> Self {
        Self {
            values,
            rows,
            columns,
            leading: rows,
        }
    }
}
/// A column-major complex matrix read in place: `rows x columns` with `leading` entries between
/// the starts of consecutive columns.
pub struct ComplexRef<'a, T> {
    pub values: &'a [Complex<T>],
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}
/// A column-major complex matrix written in place.
pub struct ComplexMut<'a, T> {
    pub values: &'a mut [Complex<T>],
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}

/// The columns `from` of a matrix, read in place.
pub fn complex_columns<T: Real>(
    m: &DMatrix<Complex<T>>,
    from: std::ops::Range<usize>,
) -> ComplexRef<'_, T> {
    let rows = m.nrows();
    ComplexRef {
        values: &m.as_slice()[from.start * rows..from.end * rows],
        rows,
        columns: from.len(),
        leading: rows,
    }
}

/// `C = alpha op(A) B + beta C` of complex column-major matrices, `op` the identity or (with
/// `adjoint_a`) the conjugate transpose, on the interleaved storage itself: one call of the
/// platform's complex product where it has one (Accelerate, on the calling thread), the portable
/// one otherwise. [`complex_product`] splits the matrices into planes and forms four real
/// products; this one copies nothing, which is the whole of its cost for the tall, thin matrices
/// of a plane-wave eigensolver (`n_G x bands`). The order of the sums is the platform's, not
/// [`complex_product`]'s.
pub fn complex_multiply<T: Real>(
    adjoint_a: bool,
    a: ComplexRef<'_, T>,
    b: ComplexRef<'_, T>,
    mut c: ComplexMut<'_, T>,
    alpha: Complex<T>,
    beta: Complex<T>,
) -> Result<()> {
    validate(a.values.len(), a.rows, a.columns, a.leading)?;
    validate(b.values.len(), b.rows, b.columns, b.leading)?;
    validate(c.values.len(), c.rows, c.columns, c.leading)?;
    let (rows, inner) = if adjoint_a {
        (a.columns, a.rows)
    } else {
        (a.rows, a.columns)
    };
    if inner != b.rows || c.rows != rows || c.columns != b.columns {
        return Err(Error::Invalid(
            "complex matrix multiplication dimensions disagree".into(),
        ));
    }
    if rows == 0 || c.columns == 0 {
        return Ok(());
    }
    if inner == 0 {
        // Nothing to sum: `C = beta C`.
        for column in c.values.chunks_mut(c.leading).take(c.columns) {
            for value in &mut column[..rows] {
                *value *= beta;
            }
        }
        return Ok(());
    }
    if platform_complex_product(adjoint_a, &a, &b, &mut c, alpha, beta) {
        return Ok(());
    }
    let left = DMatrixView::from_slice_with_strides(a.values, a.rows, a.columns, 1, a.leading);
    let right = DMatrixView::from_slice_with_strides(b.values, b.rows, b.columns, 1, b.leading);
    let mut result =
        DMatrixViewMut::from_slice_with_strides_mut(c.values, c.rows, c.columns, 1, c.leading);
    if adjoint_a {
        result.gemm_ad(alpha, &left, &right, beta);
    } else {
        result.gemm(alpha, &left, &right, beta);
    }
    Ok(())
}

/// The platform's complex product with its output on a 64-byte boundary. The platform product
/// does not give the same bits for an output at any address: a small output (the `bands x bands`
/// matrices of an eigensolver, which the allocator places anywhere) goes through another kernel
/// when it is not 64-byte aligned (measured: Accelerate `zgemm`, `A^H B` of `689 x 8` matrices, the
/// two classes differ in the last bits; operands `A` and `B` made no difference). A result that
/// depends on where the allocator put the matrix would differ from one process to the next, so a
/// misaligned output is formed in an aligned copy (read in when `beta` is not zero, written back
/// whole): the bits are those of the aligned class at every address.
fn platform_complex_product<T: Real>(
    adjoint_a: bool,
    a: &ComplexRef<'_, T>,
    b: &ComplexRef<'_, T>,
    c: &mut ComplexMut<'_, T>,
    alpha: Complex<T>,
    beta: Complex<T>,
) -> bool {
    const BOUNDARY: usize = 64;
    let size = std::mem::size_of::<Complex<T>>();
    let address = c.values.as_ptr() as usize;
    if address % BOUNDARY == 0 {
        return T::complex_platform(adjoint_a, a, b, c, alpha, beta);
    }
    let zero = Complex::new(T::ZERO, T::ZERO);
    let mut scratch = vec![zero; c.values.len() + BOUNDARY / size];
    let shift = (BOUNDARY - (scratch.as_ptr() as usize) % BOUNDARY) % BOUNDARY / size;
    let length = c.values.len();
    let aligned = &mut scratch[shift..shift + length];
    if beta != zero {
        aligned.copy_from_slice(c.values);
    }
    let done = T::complex_platform(
        adjoint_a,
        a,
        b,
        &mut ComplexMut {
            values: aligned,
            rows: c.rows,
            columns: c.columns,
            leading: c.leading,
        },
        alpha,
        beta,
    );
    if done {
        c.values.copy_from_slice(&scratch[shift..shift + length]);
    }
    done
}

/// `op(A) B` of complex matrices held whole, by [`complex_multiply`]: the columns `a_columns` of
/// `a` and `b_columns` of `b`.
pub fn complex_matmul<T: Real>(
    adjoint: bool,
    a: &DMatrix<Complex<T>>,
    a_columns: std::ops::Range<usize>,
    b: &DMatrix<Complex<T>>,
    b_columns: std::ops::Range<usize>,
) -> Result<DMatrix<Complex<T>>> {
    let left = complex_columns(a, a_columns);
    let right = complex_columns(b, b_columns);
    let rows = if adjoint { left.columns } else { left.rows };
    let columns = right.columns;
    let mut out = DMatrix::zeros(rows, columns);
    complex_multiply(
        adjoint,
        left,
        right,
        ComplexMut {
            values: out.as_mut_slice(),
            rows,
            columns,
            leading: rows,
        },
        Complex::new(T::ONE, T::ZERO),
        Complex::new(T::ZERO, T::ZERO),
    )?;
    Ok(out)
}

fn validate(length: usize, rows: usize, columns: usize, leading: usize) -> Result<()> {
    let size = if rows == 0 || columns == 0 {
        0
    } else {
        (columns - 1)
            .checked_mul(leading)
            .and_then(|n| n.checked_add(rows))
            .ok_or(Error::Overflow)?
    };
    if leading < rows || size > length {
        return Err(Error::Invalid(
            "matrix multiplication storage disagrees with its dimensions and leading stride".into(),
        ));
    }
    Ok(())
}
/// Columns of the product one task computes: a block fixed by the problem, never by the width of
/// the pool, and a multiple of every register tile of the platform kernels.
const COLUMN_BLOCK: usize = 64;
/// Floating-point operations (`2 m n k`) from which the columns of a product are divided into
/// blocks, each one platform multiplication; below it the product is one call.
const SPLIT_FLOPS: usize = 1 << 24;
/// Rows of the product one task computes when a product with fewer than two column blocks is
/// divided by rows.
const ROW_BLOCK: usize = 256;
/// Elements of `C` up to which a product is divided by rows: the blocks are formed in buffers
/// that together are as large as `C`, so a larger product stays one call.
const ROW_SPLIT_ELEMENTS: usize = 1 << 22;
/// `C = alpha A B + beta C`. A product of at least `SPLIT_FLOPS` operations with more than
/// `COLUMN_BLOCK` columns is divided by columns into blocks of `COLUMN_BLOCK` (the last one
/// shorter) that run as the tasks of the calling thread's region, on the calling thread when it
/// has no executor. Every element is the inner product of its row of `A` and its column of `B`
/// in the one order the platform kernel uses for a block, so the blocks, fixed by the
/// dimensions, give the same bits on any number of threads. A product of that size with fewer
/// than two column blocks and at least two blocks of `ROW_BLOCK` rows is divided by rows instead.
pub fn multiply<T: Real>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    c: MatrixMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<()> {
    multiply_op(false, a, b, c, alpha, beta)
}
/// `C = alpha A^T B + beta C` with `A` stored `inner x rows` (so a Gram or projection of samples
/// laid out `points x functions` needs no transposed copy), under the block rules of
/// [`multiply`].
pub fn multiply_transposed<T: Real>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    c: MatrixMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<()> {
    multiply_op(true, a, b, c, alpha, beta)
}
/// The float32 name of [`multiply_in`], kept until its callers name the precision by type.
pub fn multiply_f32(
    ctx: &Context,
    transpose_a: bool,
    a: MatrixRef<'_, f32>,
    b: MatrixRef<'_, f32>,
    c: MatrixMut<'_, f32>,
    alpha: f32,
    beta: f32,
) -> Result<()> {
    multiply_in(ctx, transpose_a, a, b, c, alpha, beta)
}
/// The product a caller with a [`Context`] uses: `C = alpha op(A) B + beta C`, `op` the identity
/// or (with `transpose_a`) the transpose. Its shape rule decides where it runs and never anything
/// else (not the threads, the lane or the free budget): [`multiply`] or [`multiply_transposed`]
/// on the CPU.
pub fn multiply_in<T: Real>(
    ctx: &Context,
    transpose_a: bool,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    mut c: MatrixMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<()> {
    if T::multiply_on_device(ctx, transpose_a, &a, &b, &mut c, alpha, beta)? {
        return Ok(());
    }
    multiply_op(transpose_a, a, b, c, alpha, beta)
}
fn multiply_op<T: Real>(
    transpose_a: bool,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    c: MatrixMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<()> {
    validate(a.values.len(), a.rows, a.columns, a.leading)?;
    validate(b.values.len(), b.rows, b.columns, b.leading)?;
    validate(c.values.len(), c.rows, c.columns, c.leading)?;
    // The rows of `op(A)` and the length of the sums.
    let (rows, inner) = if transpose_a {
        (a.columns, a.rows)
    } else {
        (a.rows, a.columns)
    };
    if inner != b.rows
        || c.rows != rows
        || c.columns != b.columns
        || !alpha.is_finite_value()
        || !beta.is_finite_value()
    {
        return Err(Error::Invalid(
            "matrix multiplication dimensions or scale factors disagree".into(),
        ));
    }
    let flops = rows
        .saturating_mul(b.columns)
        .saturating_mul(inner)
        .saturating_mul(2);
    if flops < SPLIT_FLOPS {
        return multiply_block(transpose_a, a, b, c, alpha, beta);
    }
    if c.columns < 2 * COLUMN_BLOCK {
        if c.rows >= 2 * ROW_BLOCK && c.rows * c.columns <= ROW_SPLIT_ELEMENTS {
            return multiply_by_rows(transpose_a, a, b, c, alpha, beta);
        }
        return multiply_block(transpose_a, a, b, c, alpha, beta);
    }
    let (rows, columns, leading) = (c.rows, c.columns, c.leading);
    // The storage may be longer than the matrix needs: only its columns are divided.
    let needed = (columns - 1) * leading + rows;
    let blocks = c.values[..needed]
        .chunks_mut(COLUMN_BLOCK * leading)
        .enumerate()
        .map(|(index, values)| {
            let first = index * COLUMN_BLOCK;
            let width = COLUMN_BLOCK.min(columns - first);
            let right = MatrixRef {
                values: &b.values[first * b.leading..],
                rows: b.rows,
                columns: width,
                leading: b.leading,
            };
            move || {
                let target = MatrixMut {
                    values,
                    rows,
                    columns: width,
                    leading,
                };
                multiply_block(transpose_a, a, right, target, alpha, beta)
            }
        });
    mandacaru_kernels::runtime::run_tasks(blocks)
        .into_iter()
        .collect()
}
/// A product with fewer than `2 COLUMN_BLOCK` columns, divided by rows of `C` and `A` into
/// blocks of `ROW_BLOCK` (the last one shorter). The rows of a block are not contiguous in the
/// columns of `C`, so each task forms its block in a buffer of its own (a copy of `C`'s rows when
/// `beta` is not zero) and the blocks are copied back in order. Every element is still the inner
/// product of its row of `A` and its column of `B` in the platform kernel's order, and the blocks
/// are fixed by the dimensions, so the bits are the same on any number of threads.
fn multiply_by_rows<T: Real>(
    transpose_a: bool,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    c: MatrixMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<()> {
    let (rows, columns, leading) = (c.rows, c.columns, c.leading);
    let current: &[T] = c.values;
    let tasks = (0..rows).step_by(ROW_BLOCK).map(|first| {
        let height = ROW_BLOCK.min(rows - first);
        move || {
            let mut block = vec![T::ZERO; height * columns];
            if beta != T::ZERO {
                for j in 0..columns {
                    let from = first + j * leading;
                    block[j * height..(j + 1) * height]
                        .copy_from_slice(&current[from..from + height]);
                }
            }
            // The rows `first..first + height` of `op(A)`: rows of `A`, or columns of a
            // transposed `A`.
            let left = if transpose_a {
                MatrixRef {
                    values: &a.values[first * a.leading..],
                    rows: a.rows,
                    columns: height,
                    leading: a.leading,
                }
            } else {
                MatrixRef {
                    values: &a.values[first..],
                    rows: height,
                    columns: a.columns,
                    leading: a.leading,
                }
            };
            let target = MatrixMut {
                values: &mut block,
                rows: height,
                columns,
                leading: height,
            };
            multiply_block(transpose_a, left, b, target, alpha, beta).map(|()| block)
        }
    });
    let blocks = mandacaru_kernels::runtime::run_tasks(tasks);
    let values = c.values;
    for (index, block) in blocks.into_iter().enumerate() {
        let block = block?;
        let first = index * ROW_BLOCK;
        let height = ROW_BLOCK.min(rows - first);
        for j in 0..columns {
            let to = first + j * leading;
            values[to..to + height].copy_from_slice(&block[j * height..(j + 1) * height]);
        }
    }
    Ok(())
}
fn multiply_block<T: Real>(
    transpose_a: bool,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    c: MatrixMut<'_, T>,
    alpha: T,
    beta: T,
) -> Result<()> {
    let mut c = c;
    validate(a.values.len(), a.rows, a.columns, a.leading)?;
    validate(b.values.len(), b.rows, b.columns, b.leading)?;
    validate(c.values.len(), c.rows, c.columns, c.leading)?;
    let (rows, inner) = if transpose_a {
        (a.columns, a.rows)
    } else {
        (a.rows, a.columns)
    };
    if inner != b.rows
        || c.rows != rows
        || c.columns != b.columns
        || !alpha.is_finite_value()
        || !beta.is_finite_value()
    {
        return Err(Error::Invalid(
            "matrix multiplication dimensions or scale factors disagree".into(),
        ));
    }
    if c.rows == 0 || c.columns == 0 {
        return Ok(());
    }
    if inner == 0 {
        for column in 0..c.columns {
            for row in 0..c.rows {
                let value = &mut c.values[row + column * c.leading];
                *value = if beta == T::ZERO {
                    T::ZERO
                } else {
                    *value * beta
                };
            }
        }
        return Ok(());
    }
    T::multiply_platform(transpose_a, &a, &b, &mut c, alpha, beta);
    Ok(())
}

#[cfg(target_os = "macos")]
mod accelerate {
    use super::*;
    use std::{
        ffi::{c_char, c_int, c_uint, c_void},
        sync::OnceLock,
    };
    type Gemm = unsafe extern "C" fn(
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f64,
        *const f64,
        c_int,
        *const f64,
        c_int,
        f64,
        *mut f64,
        c_int,
    );
    type SingleGemm = unsafe extern "C" fn(
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        f32,
        *mut f32,
        c_int,
    );
    /// `cblas_zgemm` and `cblas_cgemm`: the scalars are passed by pointer.
    type ComplexGemm = unsafe extern "C" fn(
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        *const c_void,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
    );
    type SetThreads = unsafe extern "C" fn(c_uint) -> c_int;
    type GetThreads = unsafe extern "C" fn() -> c_uint;
    struct Functions {
        gemm: Gemm,
        single_gemm: Option<SingleGemm>,
        complex_gemm: Option<ComplexGemm>,
        complex_single_gemm: Option<ComplexGemm>,
        set: SetThreads,
        get: GetThreads,
    }
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {}
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    static FUNCTIONS: OnceLock<Option<Functions>> = OnceLock::new();
    fn functions() -> Option<&'static Functions> {
        FUNCTIONS
            .get_or_init(|| {
                // Darwin's RTLD_DEFAULT searches the linked system framework.
                // Runtime lookup preserves the package's deployment target on
                // systems predating the per-thread BLAS policy API.
                let handle = (-2isize) as *mut c_void;
                // SAFETY: fixed, NUL-terminated SDK symbol names; no library is
                // unloaded. The NEWLAPACK symbol has the 32-bit integer ABI.
                let (gemm, single, complex, complex_single, set, get) = unsafe {
                    (
                        dlsym(handle, c"cblas_dgemm$NEWLAPACK".as_ptr()),
                        dlsym(handle, c"cblas_sgemm$NEWLAPACK".as_ptr()),
                        dlsym(handle, c"cblas_zgemm$NEWLAPACK".as_ptr()),
                        dlsym(handle, c"cblas_cgemm$NEWLAPACK".as_ptr()),
                        dlsym(handle, c"BLASSetThreading".as_ptr()),
                        dlsym(handle, c"BLASGetThreading".as_ptr()),
                    )
                };
                if gemm.is_null() || set.is_null() || get.is_null() {
                    return None;
                }
                // SAFETY: signatures match cblas_new.h and thread_api.h in the
                // platform SDK. All pointers were checked and remain valid; the
                // single-precision symbol is optional (null: the portable route).
                Some(unsafe {
                    Functions {
                        gemm: std::mem::transmute::<*mut c_void, Gemm>(gemm),
                        single_gemm: (!single.is_null())
                            .then(|| std::mem::transmute::<*mut c_void, SingleGemm>(single)),
                        complex_gemm: (!complex.is_null())
                            .then(|| std::mem::transmute::<*mut c_void, ComplexGemm>(complex)),
                        complex_single_gemm: (!complex_single.is_null()).then(|| {
                            std::mem::transmute::<*mut c_void, ComplexGemm>(complex_single)
                        }),
                        set: std::mem::transmute::<*mut c_void, SetThreads>(set),
                        get: std::mem::transmute::<*mut c_void, GetThreads>(get),
                    }
                })
            })
            .as_ref()
    }
    struct Restore<'a> {
        functions: &'a Functions,
        previous: c_uint,
    }
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            // SAFETY: restores the model returned for this same calling thread.
            unsafe {
                (self.functions.set)(self.previous);
            }
        }
    }
    /// The sizes of a product for the 32-bit-integer BLAS ABI, or `None` when one does not fit.
    fn abi_sizes<T>(
        transpose_a: bool,
        a: &MatrixRef<'_, T>,
        b: &MatrixRef<'_, T>,
        c: &MatrixMut<'_, T>,
    ) -> Option<[i32; 6]> {
        let (rows, inner) = if transpose_a {
            (a.columns, a.rows)
        } else {
            (a.rows, a.columns)
        };
        let sizes = [rows, b.columns, inner, a.leading, b.leading, c.leading];
        let mut abi = [0i32; 6];
        for (to, &from) in abi.iter_mut().zip(&sizes) {
            *to = i32::try_from(from).ok()?;
        }
        Some(abi)
    }
    macro_rules! accelerate_multiply {
        ($name:ident, $t:ty, $field:expr) => {
            pub(super) fn $name(
                transpose_a: bool,
                a: &MatrixRef<'_, $t>,
                b: &MatrixRef<'_, $t>,
                c: &mut MatrixMut<'_, $t>,
                alpha: $t,
                beta: $t,
            ) -> bool {
                let Some(functions) = functions() else {
                    return false;
                };
                let Some(gemm) = $field(functions) else {
                    return false;
                };
                let Some(abi) = abi_sizes(transpose_a, a, b, c) else {
                    return false;
                };
                // SAFETY: the API reads and changes only this calling thread's model.
                let previous = unsafe { (functions.get)() };
                if unsafe { (functions.set)(1) } != 0 {
                    return false;
                }
                let _restore = Restore {
                    functions,
                    previous,
                };
                // SAFETY: the public wrapper checked every storage extent and matrix
                // dimension. Column-major views use unit row stride and the supplied
                // leading dimensions; Rust borrows guarantee disjoint mutable output.
                // BLAS runs single-threaded and the prior policy is restored on return.
                unsafe {
                    gemm(
                        102,
                        if transpose_a { 112 } else { 111 },
                        111,
                        abi[0],
                        abi[1],
                        abi[2],
                        alpha,
                        a.values.as_ptr(),
                        abi[3],
                        b.values.as_ptr(),
                        abi[4],
                        beta,
                        c.values.as_mut_ptr(),
                        abi[5],
                    );
                }
                true
            }
        };
    }
    macro_rules! accelerate_complex {
        ($name:ident, $t:ty, $field:expr) => {
            pub(super) fn $name(
                adjoint_a: bool,
                a: &ComplexRef<'_, $t>,
                b: &ComplexRef<'_, $t>,
                c: &mut ComplexMut<'_, $t>,
                alpha: Complex<$t>,
                beta: Complex<$t>,
            ) -> bool {
                let Some(functions) = functions() else {
                    return false;
                };
                let Some(gemm) = $field(functions) else {
                    return false;
                };
                let (rows, inner) = if adjoint_a {
                    (a.columns, a.rows)
                } else {
                    (a.rows, a.columns)
                };
                let sizes = [rows, b.columns, inner, a.leading, b.leading, c.leading];
                let mut abi = [0i32; 6];
                for (to, &from) in abi.iter_mut().zip(&sizes) {
                    let Ok(value) = i32::try_from(from) else {
                        return false;
                    };
                    *to = value;
                }
                // SAFETY: the API reads and changes only this calling thread's model.
                let previous = unsafe { (functions.get)() };
                if unsafe { (functions.set)(1) } != 0 {
                    return false;
                }
                let _restore = Restore {
                    functions,
                    previous,
                };
                // SAFETY: `complex_multiply` checked every storage extent and matrix dimension.
                // `Complex<T>` is two consecutive `T` (`#[repr(C)]`), the layout of the BLAS
                // complex types; the column-major views use unit row stride and the supplied
                // leading dimensions; `alpha` and `beta` live through the call; Rust borrows
                // guarantee a disjoint mutable output. BLAS runs single-threaded and the prior
                // policy is restored on return.
                unsafe {
                    gemm(
                        102,
                        if adjoint_a { 113 } else { 111 },
                        111,
                        abi[0],
                        abi[1],
                        abi[2],
                        std::ptr::from_ref(&alpha).cast::<c_void>(),
                        a.values.as_ptr().cast::<c_void>(),
                        abi[3],
                        b.values.as_ptr().cast::<c_void>(),
                        abi[4],
                        std::ptr::from_ref(&beta).cast::<c_void>(),
                        c.values.as_mut_ptr().cast::<c_void>(),
                        abi[5],
                    );
                }
                true
            }
        };
    }
    accelerate_complex!(multiply_complex_f64, f64, |f: &Functions| f.complex_gemm);
    accelerate_complex!(multiply_complex_f32, f32, |f: &Functions| f
        .complex_single_gemm);
    accelerate_multiply!(multiply_f64, f64, |f: &Functions| Some(f.gemm));
    accelerate_multiply!(multiply_f32, f32, |f: &Functions| f.single_gemm);
    #[cfg(test)]
    #[test]
    fn calling_thread_policy_is_restored() {
        if let Some(f) = functions() {
            eprintln!("Using the system GEMM with a calling-thread BLAS policy");
            let previous = unsafe { (f.get)() };
            let mut output = [0.];
            super::multiply(
                MatrixRef {
                    values: &[2.],
                    rows: 1,
                    columns: 1,
                    leading: 1,
                },
                MatrixRef {
                    values: &[3.],
                    rows: 1,
                    columns: 1,
                    leading: 1,
                },
                MatrixMut {
                    values: &mut output,
                    rows: 1,
                    columns: 1,
                    leading: 1,
                },
                1.,
                0.,
            )
            .unwrap();
            assert_eq!(output, [6.]);
            assert_eq!(unsafe { (f.get)() }, previous);
        }
    }
}
