//! State-vector kernels: the closed-form rotation `1 + linear G + quadratic G^2` of an excitation
//! generator (one flip mask, several Pauli strings) applied in place to a whole register, and the
//! overlap `sum_r conj(bra_r) (G ket)_r` as a reduction.
use super::{as_bytes, Argument, Device};
use crate::{Error, Result, Rotation, Source, Target, MAX_STRINGS, OVERLAP_BLOCK};
use num_complex::Complex32;
use objc2_metal::MTLBuffer;

/// The shader source. `fp contract(off)` keeps every multiplication and addition separate (no
/// fused multiply-add), so the device rounds as a sequence of float32 operations does.
pub(super) const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Gate { ulong flip; uint high; uint count; float linear; float quadratic; };
struct Over { ulong flip; uint count; uint rows; };

inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The sum over the strings of coefficient * (-1)^popcount(ket & z).
inline float2 strings_sum(constant ulong* z, constant float2* c, uint count, ulong ket) {
    float2 acc = float2(0.0f, 0.0f);
    for (uint t = 0; t < count; t++) {
        ulong parity = popcount(ket & z[t]) & 1ul;
        float2 v = c[t];
        acc += (parity == 0ul) ? v : -v;
    }
    return acc;
}

// One thread per pair (r, r ^ flip) with r below its partner: the highest set bit of the flip
// mask is zero in r.
kernel void rotate_pairs(device float2* s [[buffer(0)]],
                         constant Gate& g [[buffer(1)]],
                         constant ulong* z [[buffer(2)]],
                         constant float2* c [[buffer(3)]],
                         uint p [[thread_position_in_grid]]) {
    ulong pair = ulong(p);
    ulong low = pair & ((1ul << g.high) - 1ul);
    ulong r = ((pair >> g.high) << (g.high + 1u)) | low;
    ulong q = r ^ g.flip;
    float2 old_r = s[r];
    float2 old_c = s[q];
    float2 to_r = strings_sum(z, c, g.count, q);
    float2 to_c = strings_sum(z, c, g.count, r);
    float2 first_r = cmul(to_r, old_c);
    float2 second_r = cmul(to_r, cmul(to_c, old_r));
    float2 first_c = cmul(to_c, old_r);
    float2 second_c = cmul(to_c, cmul(to_r, old_c));
    s[r] = old_r + (g.linear * first_r + g.quadratic * second_r);
    s[q] = old_c + (g.linear * first_c + g.quadratic * second_c);
}

// One threadgroup of 256 threads per block of 4096 rows: float32 partial sums, one per block, that
// the host adds in float32 in block order.
kernel void overlap_partials(device const float2* bra [[buffer(0)]],
                             device const float2* ket [[buffer(1)]],
                             constant Over& o [[buffer(2)]],
                             constant ulong* z [[buffer(3)]],
                             constant float2* c [[buffer(4)]],
                             device float2* partial [[buffer(5)]],
                             uint block [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint nsg [[simdgroups_per_threadgroup]]) {
    float2 acc = float2(0.0f, 0.0f);
    ulong base = ulong(block) * 4096ul;
    for (uint j = 0; j < 16u; j++) {
        ulong r = base + ulong(j) * 256ul + ulong(tid);
        if (r < ulong(o.rows)) {
            ulong q = r ^ o.flip;
            float2 to_r = strings_sum(z, c, o.count, q);
            float2 b = bra[r];
            acc += cmul(float2(b.x, -b.y), cmul(to_r, ket[q]));
        }
    }
    threadgroup float2 tgsum[32];
    float re = simd_sum(acc.x);
    float im = simd_sum(acc.y);
    if (lane == 0u) {
        tgsum[sg] = float2(re, im);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 total = float2(0.0f, 0.0f);
        for (uint i = 0; i < nsg; i++) {
            total += tgsum[i];
        }
        partial[block] = total;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Gate {
    flip: u64,
    high: u32,
    count: u32,
    linear: f32,
    quadratic: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Over {
    flip: u64,
    count: u32,
    rows: u32,
}

fn check_strings(flip: u64, strings: &[(u64, [f32; 2])], rows: usize) -> Result<()> {
    if flip == 0 || flip >= rows as u64 {
        return Err(Error(
            "a generator's flip mask must be nonzero and inside the register".into(),
        ));
    }
    if strings.is_empty() || strings.len() > MAX_STRINGS {
        return Err(Error(format!(
            "a generator on the device has 1 to {MAX_STRINGS} strings, got {}",
            strings.len()
        )));
    }
    Ok(())
}

fn split(strings: &[(u64, [f32; 2])]) -> (Vec<u64>, Vec<[f32; 2]>) {
    (
        strings.iter().map(|s| s.0).collect(),
        strings.iter().map(|s| s.1).collect(),
    )
}

impl Device {
    /// Bytes of device staging a register of `rows` amplitudes takes when it is not shared memory.
    pub fn register_staging_bytes(rows: usize) -> usize {
        rows.saturating_mul(std::mem::size_of::<Complex32>())
    }

    /// Applies the rotations in order to the whole register `state` (a power of two of
    /// amplitudes, at least four), in place, in one command: the register goes to the device
    /// once (a copy unless it is [`crate::Shared`]), every rotation is dispatched, and it comes
    /// back once.
    pub fn rotate_chain(
        &self,
        mut state: Target<'_, Complex32>,
        rotations: &[Rotation<'_>],
    ) -> Result<()> {
        let rows = state.as_slice().len();
        if rows < 4 || !rows.is_power_of_two() || rows > 1 << 31 {
            return Err(Error(
                "the register must hold a power of two of amplitudes, from 4 to 2^31".into(),
            ));
        }
        for rotation in rotations {
            check_strings(rotation.flip, rotation.strings, rows)?;
            if !rotation.linear.is_finite() || !rotation.quadratic.is_finite() {
                return Err(Error("a rotation's coefficients must be finite".into()));
            }
        }
        if rotations.is_empty() {
            return Ok(());
        }
        let pipelines = self.pipelines()?;
        let (buffer, staged) = self.bind_target(&state, rows * 8, true)?;
        let prepared: Vec<(Gate, Vec<u64>, Vec<[f32; 2]>)> = rotations
            .iter()
            .map(|rotation| {
                let (z, c) = split(rotation.strings);
                let gate = Gate {
                    flip: rotation.flip,
                    high: 63 - rotation.flip.leading_zeros(),
                    count: z.len() as u32,
                    linear: rotation.linear,
                    quadratic: rotation.quadratic,
                };
                (gate, z, c)
            })
            .collect();
        let pairs = rows / 2;
        self.submit(|command| {
            for (gate, z, c) in &prepared {
                Device::dispatch(
                    command,
                    &pipelines.rotate,
                    &[
                        Argument::Buffer(&buffer),
                        Argument::Bytes(as_bytes(std::slice::from_ref(gate))),
                        Argument::Bytes(as_bytes(z)),
                        Argument::Bytes(as_bytes(c)),
                    ],
                    pairs,
                    256,
                    false,
                )?;
            }
            Ok(())
        })?;
        Device::finish_target(&buffer, &mut state, staged);
        Ok(())
    }

    /// `sum_r conj(bra_r) (G ket)_r` for the generator with flip mask `flip` and `strings` (see
    /// [`Rotation`]): float32 partial sums of fixed blocks of [`OVERLAP_BLOCK`] rows, added in
    /// float32 in block order. Returns `[re, im]`.
    pub fn overlap(
        &self,
        bra: Source<'_, Complex32>,
        ket: Source<'_, Complex32>,
        flip: u64,
        strings: &[(u64, [f32; 2])],
    ) -> Result<[f32; 2]> {
        let rows = bra.as_slice().len();
        if rows < 4 || !rows.is_power_of_two() || rows > 1 << 31 || ket.as_slice().len() != rows {
            return Err(Error(
                "bra and ket must be registers of the same power-of-two length (4 to 2^31)".into(),
            ));
        }
        check_strings(flip, strings, rows)?;
        let pipelines = self.pipelines()?;
        let bra = self.bind_source(&bra, rows * 8)?;
        let ket = self.bind_source(&ket, rows * 8)?;
        let blocks = rows.div_ceil(OVERLAP_BLOCK);
        let partial = self.empty(blocks * 8)?;
        let (z, c) = split(strings);
        let over = Over {
            flip,
            count: z.len() as u32,
            rows: rows as u32,
        };
        self.submit(|command| {
            Device::dispatch(
                command,
                &pipelines.overlap,
                &[
                    Argument::Buffer(&bra),
                    Argument::Buffer(&ket),
                    Argument::Bytes(as_bytes(std::slice::from_ref(&over))),
                    Argument::Bytes(as_bytes(&z)),
                    Argument::Bytes(as_bytes(&c)),
                    Argument::Buffer(&partial),
                ],
                blocks,
                256,
                true,
            )
        })?;
        // SAFETY: the command has completed; the buffer holds `blocks` pairs of f32 in shared
        // memory, initialized by the kernel (every block's thread 0 writes its pair).
        let partials = unsafe {
            std::slice::from_raw_parts(partial.contents().as_ptr().cast::<f32>(), blocks * 2)
        };
        let mut total = [0f32; 2];
        for block in partials.chunks_exact(2) {
            total[0] += block[0];
            total[1] += block[1];
        }
        Ok(total)
    }
}
