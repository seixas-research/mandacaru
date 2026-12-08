//! The request types of the device kernels: plain data, the same on every platform.
use crate::shared::{Source, Target};

/// The largest staging buffer the device keeps for reuse; a larger one is made to the size asked
/// and freed when its call ends.
pub const POOLED_BUFFER_LIMIT: usize = 64 << 20;
/// The most bytes of staging buffers the device keeps for reuse.
pub const POOL_LIMIT: usize = 256 << 20;

/// The bytes of the staging buffer a request of `bytes` takes: at least 16, a power of two up to
/// [`POOLED_BUFFER_LIMIT`] (so that a kept buffer of the class is found at once) and the size
/// asked above it. A caller reserves this much of its memory budget for each buffer it stages,
/// before the call that acquires it, and releases it when the call returns.
pub fn staging_bytes(bytes: usize) -> usize {
    let wanted = bytes.max(16);
    if wanted > POOLED_BUFFER_LIMIT {
        wanted
    } else {
        wanted.next_power_of_two()
    }
}

/// A column-major float32 matrix read by a product: `rows x columns`, `leading` entries between
/// the starts of consecutive columns.
pub struct GemmOperand<'a> {
    pub source: Source<'a, f32>,
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}

/// A column-major float32 matrix a product writes (and reads when `beta` is not zero).
pub struct GemmResult<'a> {
    pub target: Target<'a, f32>,
    pub rows: usize,
    pub columns: usize,
    pub leading: usize,
}

/// One product `C = alpha op(A) B + beta C`, `op` the identity or the transpose of the stored `A`.
pub struct GemmJob<'a> {
    pub a: GemmOperand<'a>,
    pub transpose_a: bool,
    pub b: GemmOperand<'a>,
    pub c: GemmResult<'a>,
    pub alpha: f32,
    pub beta: f32,
}

/// The most Pauli strings a rotation or an overlap generator may have on the device.
pub const MAX_STRINGS: usize = 64;

/// Rows summed into one partial by the overlap kernel; the partials are added in float32 in block
/// order.
pub const OVERLAP_BLOCK: usize = 4096;

/// The rotation `1 + linear G + quadratic G^2` of a generator `G` whose strings all flip the
/// qubits of `flip`: `strings[t] = (z mask, coefficient)` with the coefficient already holding the
/// phase of the string (`coefficient * i^|flip & z|`), so that the amplitude of string `t` at the
/// basis state `ket` is `coefficient * (-1)^popcount(ket & z)`.
pub struct Rotation<'a> {
    pub flip: u64,
    pub strings: &'a [(u64, [f32; 2])],
    pub linear: f32,
    pub quadratic: f32,
}
