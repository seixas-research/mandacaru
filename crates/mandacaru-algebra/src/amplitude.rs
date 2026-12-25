//! State-vector storage precision. A state is stored as complex128 (float64) or complex64
//! (float32), and every number the algebra and the solvers form from it (Hamiltonian
//! coefficients, sparse values, norms, inner products, energies, gradients) is in that same
//! precision: there is no widening on read and no narrowing on write. The kernels are written
//! once, generic over [`Scalar`], the type of the parts of every amplitude (`Complex<T>`).
use mandacaru_math::{product, storage::Precision, Buffer, Context, Real, Result};
use num_complex::Complex;

/// The real type of a state's amplitudes: the number type of every quantity the algebra and the
/// solvers form from it, with the tolerances measured for it and the device kernels of its
/// precision. Implemented for `f64` and `f32` only.
pub trait Scalar: Real {
    /// Relative size below which a Taylor term no longer changes the sum.
    const TAYLOR_STOP: Self;
    /// Allowed imaginary part of a Hermitian expectation value.
    const HERMITIAN_TOLERANCE: Self;
    /// Allowed deviation of a user-supplied state's norm from one.
    const INPUT_NORM_TOLERANCE: Self;
    /// The size under which a Pauli coefficient's part counts as zero (Hermiticity tests).
    const ZERO_COEFFICIENT: Self;
    /// The size under which a commutator's coefficient counts as zero.
    const COMMUTATOR_ZERO: Self;
    /// The size under which a sum of Pauli coefficients (or of matrix entries) that should
    /// cancel counts as cancelled and is dropped.
    const CANCELLED: Self;
    /// The relative residual under which `A^3 = -omega^2 A` is certified.
    const ROTATION_CERTIFICATE: Self;
    /// A size beyond which a sum of squares or an operator norm is on the edge of overflow.
    const HUGE_BOUND: Self;
    /// The relative rounding of a complex magnitude formed from its two parts, far above the
    /// error of the square root and far below any limit a test compares it with.
    const NORM_ROUNDING: Self;
    /// The convergence tolerance of an optimizer given none: the smallest gradient or step the
    /// precision resolves with margin (the float32 value is the floor of [`floors`]).
    const OPTIMIZER_TOLERANCE: Self;
    /// Allowed drift of `<psi|psi>` from one after `applications` generator exponentials (each
    /// rounds the state once, so the drift grows as the square root).
    fn norm_tolerance(applications: usize) -> Self;
    /// Applies the rotation `1 + linear G + quadratic G^2` of the generator with flip mask `flip`
    /// and `strings` (each `(z, coefficient * i^|flip & z|)`) to the whole register `row` on the
    /// device, when this precision has one and the register has at least
    /// [`DEVICE_ROTATION_ROWS`] amplitudes; whether it did. A register the device cannot take (a
    /// shape the kernel does not handle, a memory budget that cannot hold its copy, a device that
    /// fails) is rotated by the host, the same calculation, and counted in the run log's
    /// `device` line as work the device could not take.
    fn rotate_on_device(
        _ctx: &Context,
        _flip: u64,
        _strings: &[(u64, Complex<Self>)],
        _linear: Self,
        _quadratic: Self,
        _row: &mut [Complex<Self>],
    ) -> bool {
        false
    }
    /// `sum_r conj(bra_r) (G ket)_r` for the generator with flip mask `flip` and `strings` (as
    /// for [`Scalar::rotate_on_device`]) on the device, under the same rule (`None` when the host
    /// forms it).
    fn overlap_on_device(
        _ctx: &Context,
        _flip: u64,
        _strings: &[(u64, Complex<Self>)],
        _bra: &[Complex<Self>],
        _ket: &[Complex<Self>],
    ) -> Option<Complex<Self>> {
        None
    }
}

/// Amplitudes of a register from which a rotation runs on the device.
///
/// - **Linux (CUDA):** `4` (2 qubits) — GPU is used by default for all quantum registers when CUDA
///   is available.
/// - **macOS (Metal):** `2^18` (18 qubits).
#[cfg(target_os = "linux")]
pub const DEVICE_ROTATION_ROWS: usize = 4;
#[cfg(not(target_os = "linux"))]
pub const DEVICE_ROTATION_ROWS: usize = 1 << 18;

/// Amplitudes of a register from which an overlap runs on the device.
///
/// - **Linux (CUDA):** `4` (2 qubits) — GPU is used by default for all quantum registers when CUDA
///   is available.
/// - **macOS (Metal):** `2^22` (22 qubits).
#[cfg(target_os = "linux")]
pub const DEVICE_OVERLAP_ROWS: usize = 4;
#[cfg(not(target_os = "linux"))]
pub const DEVICE_OVERLAP_ROWS: usize = 1 << 22;

impl Scalar for f64 {
    const TAYLOR_STOP: f64 = 2e-16;
    const HERMITIAN_TOLERANCE: f64 = 1e-10;
    const INPUT_NORM_TOLERANCE: f64 = 1e-10;
    const ZERO_COEFFICIENT: f64 = 1e-12;
    const COMMUTATOR_ZERO: f64 = 1e-11;
    const CANCELLED: f64 = 1e-14;
    const ROTATION_CERTIFICATE: f64 = 1e-13;
    const HUGE_BOUND: f64 = 1e100;
    const NORM_ROUNDING: f64 = 1e-12;
    const OPTIMIZER_TOLERANCE: f64 = 1e-9;
    fn norm_tolerance(_applications: usize) -> f64 {
        1e-10
    }
    fn rotate_on_device(
        ctx: &Context,
        flip: u64,
        strings: &[(u64, Complex<f64>)],
        linear: f64,
        quadratic: f64,
        row: &mut [Complex<f64>],
    ) -> bool {
        use mandacaru_math::gpu::{RotationF64, MAX_STRINGS};
        let Some(device) = ctx.device() else {
            return false;
        };
        if !device.supports_f64() {
            return false;
        }
        if row.len() < DEVICE_ROTATION_ROWS {
            ctx.note_host_rotation(true);
            return false;
        }
        if !row.len().is_power_of_two()
            || flip == 0
            || flip >= row.len() as u64
            || strings.is_empty()
            || strings.len() > MAX_STRINGS
        {
            ctx.note_host_rotation(false);
            return false;
        }
        let Ok(_staging) = ctx.reserve(mandacaru_math::gpu::staging_bytes(
            row.len().saturating_mul(16),
        )) else {
            ctx.note_host_rotation(false);
            return false;
        };
        let pairs: Vec<(u64, [f64; 2])> = strings.iter().map(|&(z, c)| (z, [c.re, c.im])).collect();
        let rotation = RotationF64 {
            flip,
            strings: &pairs,
            linear,
            quadratic,
        };
        if device.rotate_chain_f64(row, &[rotation]).is_err() {
            ctx.note_host_rotation(false);
            return false;
        }
        ctx.note_device_rotation();
        true
    }
    fn overlap_on_device(
        ctx: &Context,
        flip: u64,
        strings: &[(u64, Complex<f64>)],
        bra: &[Complex<f64>],
        ket: &[Complex<f64>],
    ) -> Option<Complex<f64>> {
        use mandacaru_math::gpu::MAX_STRINGS;
        let device = ctx.device()?;
        if !device.supports_f64() {
            return None;
        }
        if bra.len() < DEVICE_OVERLAP_ROWS {
            ctx.note_host_overlap(true);
            return None;
        }
        if !bra.len().is_power_of_two()
            || ket.len() != bra.len()
            || flip == 0
            || flip >= bra.len() as u64
            || strings.is_empty()
            || strings.len() > MAX_STRINGS
        {
            ctx.note_host_overlap(false);
            return None;
        }
        let blocks = bra.len().div_ceil(mandacaru_math::gpu::OVERLAP_BLOCK);
        let Ok(_staging) = ctx.reserve(
            mandacaru_math::gpu::staging_bytes(bra.len().saturating_mul(16))
                .saturating_mul(2)
                .saturating_add(mandacaru_math::gpu::staging_bytes(blocks * 16)),
        ) else {
            ctx.note_host_overlap(false);
            return None;
        };
        let pairs: Vec<(u64, [f64; 2])> = strings.iter().map(|&(z, c)| (z, [c.re, c.im])).collect();
        let Ok(sum) = device.overlap_f64(bra, ket, flip, &pairs) else {
            ctx.note_host_overlap(false);
            return None;
        };
        ctx.note_device_overlap();
        Some(Complex::new(sum[0], sum[1]))
    }
}

/// Measured safety factor of the float32 norm and Hermiticity tolerances:
/// `tolerance = factor * 2^-24 * sqrt(number of rounded steps)`.
pub const NORM_FACTOR_FLOAT32: f32 = 64.;

impl Scalar for f32 {
    // 2 * 2^-24: the unit roundoff of float32, doubled like the float64 value.
    const TAYLOR_STOP: f32 = 1.2e-7;
    const HERMITIAN_TOLERANCE: f32 = NORM_FACTOR_FLOAT32 * 5.960_464_5e-8;
    const INPUT_NORM_TOLERANCE: f32 = 1e-5;
    // Tens to hundreds of float32 unit roundoffs, for coefficients of order one: provisional
    // until measured on the 12 frozen Hamiltonians the float32 floors come from.
    const ZERO_COEFFICIENT: f32 = 1e-6;
    const COMMUTATOR_ZERO: f32 = 1e-5;
    const CANCELLED: f32 = 1e-7;
    const ROTATION_CERTIFICATE: f32 = 1e-6;
    const HUGE_BOUND: f32 = 1e18;
    const NORM_ROUNDING: f32 = 1e-6;
    const OPTIMIZER_TOLERANCE: f32 = 1e-6;
    fn norm_tolerance(applications: usize) -> f32 {
        NORM_FACTOR_FLOAT32 * 5.960_464_5e-8 * (applications.max(1) as f32).root()
    }
    fn rotate_on_device(
        ctx: &Context,
        flip: u64,
        strings: &[(u64, Complex<f32>)],
        linear: f32,
        quadratic: f32,
        row: &mut [Complex<f32>],
    ) -> bool {
        use mandacaru_math::gpu::{Rotation, Target, MAX_STRINGS};
        let Some(device) = ctx.device() else {
            return false;
        };
        // A register below the device's break-even is the host's, and the run log counts it.
        if row.len() < DEVICE_ROTATION_ROWS {
            ctx.note_host_rotation(true);
            return false;
        }
        // Above it, whatever the device cannot take (a shape the kernel does not handle, a budget
        // that cannot hold its copy of the register, a failed submission) the host rotates, the
        // same calculation, and the run log counts it as work the device could not take. A failed
        // submission leaves `row` as it was: the device works on its own copy and writes back
        // only when it has finished.
        if !row.len().is_power_of_two()
            || flip == 0
            || flip >= row.len() as u64
            || strings.is_empty()
            || strings.len() > MAX_STRINGS
        {
            ctx.note_host_rotation(false);
            return false;
        }
        // The device's copy of the register is part of the calculation's memory.
        let Ok(_staging) = ctx.reserve(mandacaru_math::gpu::staging_bytes(
            row.len().saturating_mul(8),
        )) else {
            ctx.note_host_rotation(false);
            return false;
        };
        let pairs: Vec<(u64, [f32; 2])> = strings.iter().map(|&(z, c)| (z, [c.re, c.im])).collect();
        let rotation = Rotation {
            flip,
            strings: &pairs,
            linear,
            quadratic,
        };
        if device.rotate_chain(Target::Host(row), &[rotation]).is_err() {
            ctx.note_host_rotation(false);
            return false;
        }
        ctx.note_device_rotation();
        true
    }
    fn overlap_on_device(
        ctx: &Context,
        flip: u64,
        strings: &[(u64, Complex<f32>)],
        bra: &[Complex<f32>],
        ket: &[Complex<f32>],
    ) -> Option<Complex<f32>> {
        use mandacaru_math::gpu::{Source, MAX_STRINGS};
        let device = ctx.device()?;
        if bra.len() < DEVICE_OVERLAP_ROWS {
            ctx.note_host_overlap(true);
            return None;
        }
        if !bra.len().is_power_of_two()
            || ket.len() != bra.len()
            || flip == 0
            || flip >= bra.len() as u64
            || strings.is_empty()
            || strings.len() > MAX_STRINGS
        {
            ctx.note_host_overlap(false);
            return None;
        }
        // The device's copies of the two registers are part of the calculation's memory; a budget
        // that cannot hold them leaves the overlap to the host, counted as work the device could
        // not take.
        let blocks = bra.len().div_ceil(mandacaru_math::gpu::OVERLAP_BLOCK);
        let Ok(_staging) = ctx.reserve(
            mandacaru_math::gpu::staging_bytes(bra.len().saturating_mul(8))
                .saturating_mul(2)
                .saturating_add(mandacaru_math::gpu::staging_bytes(blocks * 8)),
        ) else {
            ctx.note_host_overlap(false);
            return None;
        };
        let pairs: Vec<(u64, [f32; 2])> = strings.iter().map(|&(z, c)| (z, [c.re, c.im])).collect();
        let Ok(sum) = device.overlap(Source::Host(bra), Source::Host(ket), flip, &pairs) else {
            ctx.note_host_overlap(false);
            return None;
        };
        ctx.note_device_overlap();
        Some(Complex::new(sum[0], sum[1]))
    }
}

/// A calculation-owned state (or a stack of rows) of amplitudes `Complex<T>`.
#[derive(Debug)]
pub struct State<T: Scalar = f64> {
    buffer: Buffer<Complex<T>>,
}
impl<T: Scalar> State<T> {
    /// The state held by `buffer`.
    pub fn new(buffer: Buffer<Complex<T>>) -> Self {
        Self { buffer }
    }
    pub fn zeros(ctx: &Context, len: usize) -> Result<Self> {
        Ok(Self {
            buffer: ctx.allocate(len)?,
        })
    }
    pub fn precision(&self) -> Precision {
        T::PRECISION
    }
    pub fn len(&self) -> usize {
        self.buffer.as_slice().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// One amplitude.
    pub fn amplitude(&self, index: usize) -> Complex<T> {
        self.buffer.as_slice()[index]
    }
    /// The amplitudes.
    pub fn as_slice(&self) -> &[Complex<T>] {
        self.buffer.as_slice()
    }
    /// The amplitudes, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [Complex<T>] {
        self.buffer.as_mut_slice()
    }
    /// The buffer of amplitudes.
    pub fn buffer(&self) -> &Buffer<Complex<T>> {
        &self.buffer
    }
    /// The buffer of amplitudes, given up.
    pub fn into_buffer(self) -> Buffer<Complex<T>> {
        self.buffer
    }
    /// A copy for an observer that keeps the amplitudes, charged to the budget.
    pub fn copy(&self, ctx: &Context) -> Result<Buffer<Complex<T>>> {
        ctx.copy_slice(self.buffer.as_slice())
    }
    /// `sum |psi|^2`.
    pub fn norm_squared(&self) -> T {
        norm_squared(self.buffer.as_slice())
    }
    /// Rows `[row * dimension, (row + 1) * dimension)` of a stack, as a new state.
    pub fn row(&self, ctx: &Context, row: usize, dimension: usize) -> Result<Self> {
        let mut out = ctx.allocate::<Complex<T>>(dimension)?;
        out.as_mut_slice()
            .copy_from_slice(&self.buffer.as_slice()[row * dimension..(row + 1) * dimension]);
        Ok(Self { buffer: out })
    }
}

/// The terms of the longest run a float32 reduction adds one after the other.
const SUM_RUN: usize = 64;

/// Whether a reduction of this scalar is the plain running sum (float64) or the tree of
/// [`tree_sum`] (float32, whose running sum over millions of amplitudes loses the low digits of
/// every term added late).
fn plain_sum<T: Real>() -> bool {
    T::PRECISION == Precision::Float64
}

/// `term(0) + .. + term(count - 1)` for the terms at the rows `row_of(0) < .. < row_of(count -
/// 1)` of a vector of `len` rows, added in a balanced tree whose splits sit at fixed, aligned row
/// positions (the halves of the least power of two of rows that covers `len`): runs of at most
/// [`SUM_RUN`] rows are added in order from `start`, and the sums of the two halves of a range are
/// added. A listing of the nonzero rows alone therefore gives the bits of the listing of every
/// row when the others add `+-0` (an empty range is `start`, and `x + 0` is `x`), and a vector
/// of `len` rows gives those of one with more rows that are zero. Error grows with the
/// logarithm of `len`, not with `len`.
pub fn tree_sum<S: Copy + std::ops::Add<Output = S>>(
    len: usize,
    count: usize,
    row_of: &impl Fn(usize) -> usize,
    start: S,
    term: &impl Fn(usize) -> S,
) -> S {
    let cover = len.next_power_of_two().max(SUM_RUN);
    tree_range((0, cover), (0, count), row_of, start, term)
}
fn tree_range<S: Copy + std::ops::Add<Output = S>>(
    (low, high): (usize, usize),
    (first, last): (usize, usize),
    row_of: &impl Fn(usize) -> usize,
    start: S,
    term: &impl Fn(usize) -> S,
) -> S {
    if first == last {
        return start;
    }
    if high - low <= SUM_RUN {
        return (first..last).fold(start, |sum, k| sum + term(k));
    }
    let middle = low + (high - low) / 2;
    let (mut below, mut above) = (first, last);
    while below < above {
        let probe = below + (above - below) / 2;
        if row_of(probe) < middle {
            below = probe + 1;
        } else {
            above = probe;
        }
    }
    tree_range((low, middle), (first, below), row_of, start, term)
        + tree_range((middle, high), (below, last), row_of, start, term)
}

/// `term(0) + .. + term(len - 1)`: the running sum from `-0` (the one the standard library's sum
/// of reals starts at) in float64, [`tree_sum`] over every row in float32.
pub fn sum_by<T: Real>(len: usize, term: impl Fn(usize) -> T) -> T {
    sum_listed(len, len, |k| k, term)
}
/// [`sum_by`] of complex terms, from `+0`.
pub fn sum_complex_by<T: Real>(len: usize, term: impl Fn(usize) -> Complex<T>) -> Complex<T> {
    sum_complex_listed(len, len, |k| k, term)
}
/// [`sum_by`] over the `count` listed terms of a vector of `len` rows, `row_of(k)` the row of the
/// `k`-th (ascending): in float32 the bits of the sum over every row when the others are zero.
pub fn sum_listed<T: Real>(
    len: usize,
    count: usize,
    row_of: impl Fn(usize) -> usize,
    term: impl Fn(usize) -> T,
) -> T {
    if plain_sum::<T>() {
        (0..count).fold(-T::ZERO, |sum, k| sum + term(k))
    } else {
        tree_sum(len, count, &row_of, -T::ZERO, &term)
    }
}
/// [`sum_listed`] of complex terms, from `+0`.
pub fn sum_complex_listed<T: Real>(
    len: usize,
    count: usize,
    row_of: impl Fn(usize) -> usize,
    term: impl Fn(usize) -> Complex<T>,
) -> Complex<T> {
    if plain_sum::<T>() {
        (0..count).fold(Complex::default(), |sum, k| sum + term(k))
    } else {
        tree_sum(len, count, &row_of, Complex::default(), &term)
    }
}

/// `sum |a|^2`, from the initial value `-0` the standard library's sum of reals starts at (so an
/// empty slice has the sign of zero it always had).
pub fn norm_squared<T: Real>(a: &[Complex<T>]) -> T {
    if plain_sum::<T>() {
        a.iter()
            .map(|c| c.norm_sqr())
            .fold(-T::ZERO, |sum, term| sum + term)
    } else {
        sum_by(a.len(), |k| a[k].norm_sqr())
    }
}
/// [`norm_squared`] over `rows` (ascending, without repeats) of `a` alone: the bits of the whole
/// vector's when every other row is zero.
pub fn norm_squared_rows<T: Real>(a: &[Complex<T>], rows: &[usize]) -> T {
    sum_listed(a.len(), rows.len(), |p| rows[p], |p| a[rows[p]].norm_sqr())
}

/// `sqrt(<a|a>)`.
pub fn norm<T: Real>(a: &[Complex<T>]) -> T {
    norm_squared(a).root()
}
/// `sum conj(a) b`.
pub fn inner<T: Real>(a: &[Complex<T>], b: &[Complex<T>]) -> Complex<T> {
    if plain_sum::<T>() {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.conj() * *y)
            .fold(Complex::default(), |sum, term| sum + term)
    } else {
        sum_complex_by(a.len().min(b.len()), |k| a[k].conj() * b[k])
    }
}
/// [`inner`] restricted to `rows` (ascending, without repeats): the same sum, in the same
/// order, over the listed rows only. It is bit-equal to `inner(a, b)` when `a` is finite
/// and every row of `b` off `rows` is `+0`: such a row adds a product of a finite number with
/// `+0`, which is `+0` or `-0`, and a sum that started at `+0` is never `-0` (a round-to-nearest
/// sum is `-0` only when both addends are), so adding `+-0` leaves its bits unchanged. The
/// float32 tree has its splits at fixed rows, so the listing keeps the same bits.
pub fn inner_rows<T: Real>(a: &[Complex<T>], b: &[Complex<T>], rows: &[usize]) -> Complex<T> {
    sum_complex_listed(
        a.len().min(b.len()),
        rows.len(),
        |p| rows[p],
        |p| a[rows[p]].conj() * b[rows[p]],
    )
}
pub fn finite<T: Real>(a: &[Complex<T>]) -> bool {
    a.iter()
        .all(|c| c.re.is_finite_value() && c.im.is_finite_value())
}
/// Allocate a stack of `rows` states of `dimension` amplitudes.
pub fn stack<T: Real>(ctx: &Context, rows: usize, dimension: usize) -> Result<Buffer<Complex<T>>> {
    ctx.allocate(product(&[rows, dimension])?)
}

/// The smallest settings a state of the precision resolves, measured on 12 frozen 8-14 qubit
/// molecular Hamiltonians for complex64: a setting below a floor would chase rounding noise, so
/// it is raised to the floor. For complex64:
/// - energy: BFGS with `tol` 1e-9 fails in every inner optimization (up to 4420 steps against
///   544), 1e-8 in some, while 1e-7 behaves like float64 (SLSQP resolved all of 1e-9..1e-3); the
///   Rayleigh-quotient energy differs from float64 by at most 3e-10 Ha at an ADAPT stop and by at
///   most 7.7e-7 Ha at arbitrary parameters. The floor is 10x the smallest tol that behaved.
/// - gradient: a pool gradient differs from float64 by at most 3.3e-8 at an ADAPT state and a
///   parameter derivative by at most 4.9e-7 at arbitrary parameters; the floor is 30x the former.
///
/// Rounding noise grows with the size of the Hamiltonian: the molecules measured have total
/// energies down to -30.2 Ha. The float64 floors are zero: every setting is resolved.
#[derive(Clone, Copy, Debug)]
pub struct Floors<T: Real = f64> {
    /// Optimizer `tol` and ADAPT `convergence["energy"]` (Hartree).
    pub energy: T,
    /// ADAPT pool-gradient threshold (Hartree per radian).
    pub gradient: T,
}
/// The floors of the precision `T`.
pub fn floors<T: Real>() -> Floors<T> {
    match T::PRECISION {
        Precision::Float64 => Floors {
            energy: T::ZERO,
            gradient: T::ZERO,
        },
        Precision::Float32 => Floors {
            energy: T::constant(1e-6),
            gradient: T::constant(1e-6),
        },
    }
}
