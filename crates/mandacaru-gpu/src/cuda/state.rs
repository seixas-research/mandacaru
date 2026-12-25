//! CUDA state-vector kernels (`rotate_chain` and `overlap`) and FFT helper kernels, compiled at
//! runtime via NVRTC with `--fmad=false` for deterministic float32 rounding.

use super::Device;
use crate::{Error, Result, Rotation, RotationF64, Source, Target, MAX_STRINGS, OVERLAP_BLOCK};
use num_complex::{Complex32, Complex64};
use std::ffi::c_void;

/// CUDA C++ kernel source compiled via NVRTC with `--fmad=false`.
///
/// `RotateParams` and `OverlapParams` carry the up-to-64 Pauli strings by value in constant
/// parameter space (~1 KiB), eliminating extra device allocations for small operator tables.
pub(super) const SOURCE: &str = r#"
struct RotateParams {
    unsigned long long flip;
    unsigned int high;
    unsigned int count;
    float linear;
    float quadratic;
    unsigned long long z[64];
    float2 c[64];
};

struct OverlapParams {
    unsigned long long flip;
    unsigned int count;
    unsigned int rows;
    unsigned long long z[64];
    float2 c[64];
};

__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ float2 strings_sum(const unsigned long long* z,
                                              const float2* c,
                                              unsigned int count,
                                              unsigned long long ket) {
    float2 acc = make_float2(0.0f, 0.0f);
    for (unsigned int t = 0; t < count; t++) {
        unsigned int parity = ((unsigned int)__popcll(ket & z[t])) & 1u;
        float2 v = c[t];
        if (parity == 0u) {
            acc.x += v.x;
            acc.y += v.y;
        } else {
            acc.x -= v.x;
            acc.y -= v.y;
        }
    }
    return acc;
}

extern "C" __global__ void rotate_pairs(float2* __restrict__ s,
                                        RotateParams g,
                                        unsigned long long pairs) {
    unsigned long long pair = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                              + (unsigned long long)threadIdx.x;
    if (pair >= pairs) {
        return;
    }
    unsigned long long low = pair & ((1ull << g.high) - 1ull);
    unsigned long long r = ((pair >> g.high) << (g.high + 1u)) | low;
    unsigned long long q = r ^ g.flip;
    float2 old_r = s[r];
    float2 old_c = s[q];
    float2 to_r = strings_sum(g.z, g.c, g.count, q);
    float2 to_c = strings_sum(g.z, g.c, g.count, r);
    float2 first_r = cmul(to_r, old_c);
    float2 second_r = cmul(to_r, cmul(to_c, old_r));
    float2 first_c = cmul(to_c, old_r);
    float2 second_c = cmul(to_c, cmul(to_r, old_c));
    s[r] = make_float2(
        old_r.x + (g.linear * first_r.x + g.quadratic * second_r.x),
        old_r.y + (g.linear * first_r.y + g.quadratic * second_r.y)
    );
    s[q] = make_float2(
        old_c.x + (g.linear * first_c.x + g.quadratic * second_c.x),
        old_c.y + (g.linear * first_c.y + g.quadratic * second_c.y)
    );
}

// One block of 256 threads reduces OVERLAP_BLOCK = 4096 rows into one deterministic float2 partial.
extern "C" __global__ void overlap_partials(const float2* __restrict__ bra,
                                            const float2* __restrict__ ket,
                                            OverlapParams o,
                                            float2* __restrict__ partial) {
    unsigned int tid = threadIdx.x;
    unsigned int block = blockIdx.x;
    float2 acc = make_float2(0.0f, 0.0f);
    unsigned long long base = (unsigned long long)block * 4096ull;
    unsigned long long limit = (unsigned long long)o.rows;
    for (unsigned int j = 0; j < 16u; j++) {
        unsigned long long r = base + (unsigned long long)j * 256ull + (unsigned long long)tid;
        if (r < limit) {
            unsigned long long q = r ^ o.flip;
            float2 to_r = strings_sum(o.z, o.c, o.count, q);
            float2 b = bra[r];
            float2 prod = cmul(make_float2(b.x, -b.y), cmul(to_r, ket[q]));
            acc.x += prod.x;
            acc.y += prod.y;
        }
    }
    // Deterministic warp-level reduction (warpSize = 32), then block-level reduction over 8 warps.
    float re = acc.x;
    float im = acc.y;
    for (unsigned int offset = 16u; offset > 0u; offset >>= 1u) {
        re += __shfl_down_sync(0xffffffffu, re, offset);
        im += __shfl_down_sync(0xffffffffu, im, offset);
    }
    __shared__ float2 warp_sums[8];
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    if (lane == 0u) {
        warp_sums[warp] = make_float2(re, im);
    }
    __syncthreads();
    if (tid == 0u) {
        float2 total = make_float2(0.0f, 0.0f);
        for (unsigned int w = 0; w < 8u; w++) {
            total.x += warp_sums[w].x;
            total.y += warp_sums[w].y;
        }
        partial[block] = total;
    }
}

extern "C" __global__ void scale_complex(float2* __restrict__ data,
                                         float scale,
                                         unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                           + (unsigned long long)threadIdx.x;
    if (i < n) {
        data[i].x *= scale;
        data[i].y *= scale;
    }
}

extern "C" __global__ void mul_kernel_complex(float2* __restrict__ data,
                                              const float2* __restrict__ kernel,
                                              float scale,
                                              unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                           + (unsigned long long)threadIdx.x;
    if (i < n) {
        float2 a = data[i];
        float2 b = kernel[i];
        data[i] = make_float2(
            (a.x * b.x - a.y * b.y) * scale,
            (a.x * b.y + a.y * b.x) * scale
        );
    }
}

struct RotateParamsF64 {
    unsigned long long flip;
    unsigned int high;
    unsigned int count;
    double linear;
    double quadratic;
    unsigned long long z[64];
    double2 c[64];
};

struct OverlapParamsF64 {
    unsigned long long flip;
    unsigned int count;
    unsigned int rows;
    unsigned long long z[64];
    double2 c[64];
};

__device__ __forceinline__ double2 cmul_f64(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ double2 strings_sum_f64(const unsigned long long* z,
                                                   const double2* c,
                                                   unsigned int count,
                                                   unsigned long long ket) {
    double2 acc = make_double2(0.0, 0.0);
    for (unsigned int t = 0; t < count; t++) {
        unsigned int parity = ((unsigned int)__popcll(ket & z[t])) & 1u;
        double2 v = c[t];
        if (parity == 0u) {
            acc.x += v.x;
            acc.y += v.y;
        } else {
            acc.x -= v.x;
            acc.y -= v.y;
        }
    }
    return acc;
}

extern "C" __global__ void rotate_pairs_f64(double2* __restrict__ s,
                                            RotateParamsF64 g,
                                            unsigned long long pairs) {
    unsigned long long pair = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                              + (unsigned long long)threadIdx.x;
    if (pair >= pairs) {
        return;
    }
    unsigned long long low = pair & ((1ull << g.high) - 1ull);
    unsigned long long r = ((pair >> g.high) << (g.high + 1u)) | low;
    unsigned long long q = r ^ g.flip;
    double2 old_r = s[r];
    double2 old_c = s[q];
    double2 to_r = strings_sum_f64(g.z, g.c, g.count, q);
    double2 to_c = strings_sum_f64(g.z, g.c, g.count, r);
    double2 first_r = cmul_f64(to_r, old_c);
    double2 second_r = cmul_f64(to_r, cmul_f64(to_c, old_r));
    double2 first_c = cmul_f64(to_c, old_r);
    double2 second_c = cmul_f64(to_c, cmul_f64(to_r, old_c));
    s[r] = make_double2(
        old_r.x + (g.linear * first_r.x + g.quadratic * second_r.x),
        old_r.y + (g.linear * first_r.y + g.quadratic * second_r.y)
    );
    s[q] = make_double2(
        old_c.x + (g.linear * first_c.x + g.quadratic * second_c.x),
        old_c.y + (g.linear * first_c.y + g.quadratic * second_c.y)
    );
}

extern "C" __global__ void overlap_partials_f64(const double2* __restrict__ bra,
                                                const double2* __restrict__ ket,
                                                OverlapParamsF64 o,
                                                double2* __restrict__ partial) {
    unsigned int tid = threadIdx.x;
    unsigned int block = blockIdx.x;
    double2 acc = make_double2(0.0, 0.0);
    unsigned long long base = (unsigned long long)block * 4096ull;
    unsigned long long limit = (unsigned long long)o.rows;
    for (unsigned int j = 0; j < 16u; j++) {
        unsigned long long r = base + (unsigned long long)j * 256ull + (unsigned long long)tid;
        if (r < limit) {
            unsigned long long q = r ^ o.flip;
            double2 to_r = strings_sum_f64(o.z, o.c, o.count, q);
            double2 b = bra[r];
            double2 prod = cmul_f64(make_double2(b.x, -b.y), cmul_f64(to_r, ket[q]));
            acc.x += prod.x;
            acc.y += prod.y;
        }
    }
    double re = acc.x;
    double im = acc.y;
    for (unsigned int offset = 16u; offset > 0u; offset >>= 1u) {
        re += __shfl_down_sync(0xffffffffu, re, offset);
        im += __shfl_down_sync(0xffffffffu, im, offset);
    }
    __shared__ double2 warp_sums[8];
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    if (lane == 0u) {
        warp_sums[warp] = make_double2(re, im);
    }
    __syncthreads();
    if (tid == 0u) {
        double2 total = make_double2(0.0, 0.0);
        for (unsigned int w = 0; w < 8u; w++) {
            total.x += warp_sums[w].x;
            total.y += warp_sums[w].y;
        }
        partial[block] = total;
    }
}

extern "C" __global__ void scale_complex_f64(double2* __restrict__ data,
                                             double scale,
                                             unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                           + (unsigned long long)threadIdx.x;
    if (i < n) {
        data[i].x *= scale;
        data[i].y *= scale;
    }
}

extern "C" __global__ void mul_kernel_complex_f64(double2* __restrict__ data,
                                                  const double2* __restrict__ kernel,
                                                  double scale,
                                                  unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                           + (unsigned long long)threadIdx.x;
    if (i < n) {
        double2 a = data[i];
        double2 b = kernel[i];
        data[i] = make_double2(
            (a.x * b.x - a.y * b.y) * scale,
            (a.x * b.y + a.y * b.x) * scale
        );
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct RotateParams {
    flip: u64,
    high: u32,
    count: u32,
    linear: f32,
    quadratic: f32,
    z: [u64; MAX_STRINGS],
    c: [[f32; 2]; MAX_STRINGS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OverlapParams {
    flip: u64,
    count: u32,
    rows: u32,
    z: [u64; MAX_STRINGS],
    c: [[f32; 2]; MAX_STRINGS],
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

fn pack_strings(strings: &[(u64, [f32; 2])]) -> ([u64; MAX_STRINGS], [[f32; 2]; MAX_STRINGS]) {
    let mut z = [0u64; MAX_STRINGS];
    let mut c = [[0f32; 2]; MAX_STRINGS];
    for (i, &(mask, coeff)) in strings.iter().enumerate() {
        z[i] = mask;
        c[i] = coeff;
    }
    (z, c)
}

impl Device {
    /// Bytes of device staging a register of `rows` amplitudes takes.
    pub fn register_staging_bytes(rows: usize) -> usize {
        rows.saturating_mul(std::mem::size_of::<Complex32>())
    }

    /// Apply `rotations` in order to the whole state-vector register `state` in place on CUDA,
    /// transferring the register across PCIe only once for the entire chain.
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

        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_state = self.copy_in(state.as_slice(), rows * 8)?;
        let pairs = (rows / 2) as u64;
        let block = 256u32;
        let grid = pairs.div_ceil(block as u64) as u32;

        for rotation in rotations {
            let (z, c) = pack_strings(rotation.strings);
            let mut g = RotateParams {
                flip: rotation.flip,
                high: 63 - rotation.flip.leading_zeros(),
                count: rotation.strings.len() as u32,
                linear: rotation.linear,
                quadratic: rotation.quadratic,
                z,
                c,
            };
            let mut ptr = d_state.ptr();
            let mut count = pairs;
            let mut params: [*mut c_void; 3] = [
                (&mut ptr as *mut u64).cast(),
                (&mut g as *mut RotateParams).cast(),
                (&mut count as *mut u64).cast(),
            ];
            // SAFETY: `rotate_pairs(float2* s, RotateParams g, unsigned long long pairs)` matches
            // `params` field-for-field (`#[repr(C)]`). Consecutive launches on `self.stream`
            // execute strictly in order.
            let st = unsafe {
                (self.api.cu_launch_kernel)(
                    kernels.rotate,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            self.api.check(st, "rotate_pairs")?;
        }

        self.copy_out(&d_state, state.as_mut_slice())?;
        self.sync()?;
        Ok(())
    }

    /// Compute `sum_r conj(bra_r) (G ket)_r` on CUDA via deterministic block partial sums.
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

        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_bra = self.copy_in(bra.as_slice(), rows * 8)?;
        let d_ket = self.copy_in(ket.as_slice(), rows * 8)?;
        let blocks = rows.div_ceil(OVERLAP_BLOCK);
        let d_partial = self.alloc(blocks * 8)?;

        let (z, c) = pack_strings(strings);
        let mut o = OverlapParams {
            flip,
            count: strings.len() as u32,
            rows: rows as u32,
            z,
            c,
        };
        let mut bra_ptr = d_bra.ptr();
        let mut ket_ptr = d_ket.ptr();
        let mut part_ptr = d_partial.ptr();
        let mut params: [*mut c_void; 4] = [
            (&mut bra_ptr as *mut u64).cast(),
            (&mut ket_ptr as *mut u64).cast(),
            (&mut o as *mut OverlapParams).cast(),
            (&mut part_ptr as *mut u64).cast(),
        ];

        // SAFETY: `overlap_partials(const float2* bra, const float2* ket, OverlapParams o, float2* partial)`.
        let st = unsafe {
            (self.api.cu_launch_kernel)(
                kernels.overlap,
                blocks as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.api.check(st, "overlap_partials")?;

        let mut partials = vec![Complex32::new(0.0, 0.0); blocks];
        self.copy_out(&d_partial, &mut partials)?;
        self.sync()?;

        let mut total = [0.0f32; 2];
        for p in &partials {
            total[0] += p.re;
            total[1] += p.im;
        }
        Ok(total)
    }

    /// Apply float64 rotations in order to `state` in place on CUDA.
    pub fn rotate_chain_f64(
        &self,
        state: &mut [Complex64],
        rotations: &[RotationF64<'_>],
    ) -> Result<()> {
        let rows = state.len();
        if rows < 4 || !rows.is_power_of_two() || rows > 1 << 31 {
            return Err(Error(
                "the register must hold a power of two of amplitudes, from 4 to 2^31".into(),
            ));
        }
        for rotation in rotations {
            if rotation.flip == 0 || rotation.flip >= rows as u64 {
                return Err(Error(
                    "a generator's flip mask must be nonzero and inside the register".into(),
                ));
            }
            if rotation.strings.is_empty() || rotation.strings.len() > MAX_STRINGS {
                return Err(Error(format!(
                    "a generator on the device has 1 to {MAX_STRINGS} strings, got {}",
                    rotation.strings.len()
                )));
            }
            if !rotation.linear.is_finite() || !rotation.quadratic.is_finite() {
                return Err(Error("a rotation's coefficients must be finite".into()));
            }
        }
        if rotations.is_empty() {
            return Ok(());
        }

        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_state = self.copy_in(state, rows * 16)?;
        let pairs = (rows / 2) as u64;
        let block = 256u32;
        let grid = pairs.div_ceil(block as u64) as u32;

        #[repr(C)]
        struct RotateParamsF64 {
            flip: u64,
            high: u32,
            count: u32,
            linear: f64,
            quadratic: f64,
            z: [u64; MAX_STRINGS],
            c: [[f64; 2]; MAX_STRINGS],
        }

        for rotation in rotations {
            let mut z = [0u64; MAX_STRINGS];
            let mut c = [[0.0f64; 2]; MAX_STRINGS];
            for (i, &(mask, coeff)) in rotation.strings.iter().enumerate() {
                z[i] = mask;
                c[i] = coeff;
            }
            let mut g = RotateParamsF64 {
                flip: rotation.flip,
                high: 63 - rotation.flip.leading_zeros(),
                count: rotation.strings.len() as u32,
                linear: rotation.linear,
                quadratic: rotation.quadratic,
                z,
                c,
            };
            let mut ptr = d_state.ptr();
            let mut count = pairs;
            let mut params: [*mut c_void; 3] = [
                (&mut ptr as *mut u64).cast(),
                (&mut g as *mut RotateParamsF64).cast(),
                (&mut count as *mut u64).cast(),
            ];
            let st = unsafe {
                (self.api.cu_launch_kernel)(
                    kernels.rotate_f64,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            self.api.check(st, "rotate_pairs_f64")?;
        }

        self.copy_out(&d_state, state)?;
        self.sync()?;
        Ok(())
    }

    /// Compute float64 `sum_r conj(bra_r) (G ket)_r` on CUDA via deterministic block partial sums.
    pub fn overlap_f64(
        &self,
        bra: &[Complex64],
        ket: &[Complex64],
        flip: u64,
        strings: &[(u64, [f64; 2])],
    ) -> Result<[f64; 2]> {
        let rows = bra.len();
        if rows < 4 || !rows.is_power_of_two() || rows > 1 << 31 || ket.len() != rows {
            return Err(Error(
                "bra and ket must be registers of the same power-of-two length (4 to 2^31)".into(),
            ));
        }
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

        let kernels = self.kernels()?;
        let _guard = self
            .gate
            .lock()
            .map_err(|_| Error("the device lock was poisoned".into()))?;
        self.bind_ctx()?;

        let d_bra = self.copy_in(bra, rows * 16)?;
        let d_ket = self.copy_in(ket, rows * 16)?;
        let blocks = rows.div_ceil(OVERLAP_BLOCK);
        let d_partial = self.alloc(blocks * 16)?;

        #[repr(C)]
        struct OverlapParamsF64 {
            flip: u64,
            count: u32,
            rows: u32,
            z: [u64; MAX_STRINGS],
            c: [[f64; 2]; MAX_STRINGS],
        }

        let mut z = [0u64; MAX_STRINGS];
        let mut c = [[0.0f64; 2]; MAX_STRINGS];
        for (i, &(mask, coeff)) in strings.iter().enumerate() {
            z[i] = mask;
            c[i] = coeff;
        }
        let mut o = OverlapParamsF64 {
            flip,
            count: strings.len() as u32,
            rows: rows as u32,
            z,
            c,
        };
        let mut bra_ptr = d_bra.ptr();
        let mut ket_ptr = d_ket.ptr();
        let mut part_ptr = d_partial.ptr();
        let mut params: [*mut c_void; 4] = [
            (&mut bra_ptr as *mut u64).cast(),
            (&mut ket_ptr as *mut u64).cast(),
            (&mut o as *mut OverlapParamsF64).cast(),
            (&mut part_ptr as *mut u64).cast(),
        ];

        let st = unsafe {
            (self.api.cu_launch_kernel)(
                kernels.overlap_f64,
                blocks as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.api.check(st, "overlap_partials_f64")?;

        let mut partials = vec![Complex64::new(0.0, 0.0); blocks];
        self.copy_out(&d_partial, &mut partials)?;
        self.sync()?;

        let mut total = [0.0f64; 2];
        for p in &partials {
            total[0] += p.re;
            total[1] += p.im;
        }
        Ok(total)
    }
}
