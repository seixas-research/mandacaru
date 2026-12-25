# Device boundary contracts

`mandacaru-gpu` holds every `unsafe` of the GPU device route:
- **macOS (`src/metal/`):** Apple's Metal, Metal Performance Shaders, and MPSGraph via `objc2`.
- **Linux (`src/cuda/`):** NVIDIA CUDA Driver (`libcuda.so.1`), cuBLAS (`libcublas.so.12`), cuFFT (`libcufft.so.11`), and NVRTC (`libnvrtc.so.12`) loaded dynamically at runtime via `libc::dlopen`/`dlsym`. No link-time CUDA dependency is required; if libraries or an NVIDIA GPU are absent, `Device::system()` returns `None`.

Nothing above this crate calls Objective-C or CUDA directly. The crate depends on no other Mandacaru crate: the memory budget is the caller's, which reserves the bytes of a request before it calls a kernel.

## Common requirements

- One device per process (`Device::system`), opened once; its command queue, shader library and
  compiled graphs are created once. Every submission and every run of a graph happens under the
  device's `gate`, so kernels take turns on the device and no result depends on which thread asked.
  `unsafe impl Send/Sync` for `Device` and `Fft3Plan` rest on this and on Apple's contract that a
  device and a command queue are thread safe.
- Every kernel waits for its command to complete (`waitUntilCompleted`, or a synchronous graph
  run) and drops its buffers before it returns, so no device buffer outlives the borrow of the
  host array it wraps.
- The device keeps no memory between calls: a staging buffer (a copy of a plain slice, the output
  of a graph) is made for its call and freed when the call returns, so the caller's reservation of
  `staging_bytes` for each buffer a request stages, held while the call runs, is every byte the
  device holds. A `Shared` array is wrapped, not staged.
- A request is checked before it is encoded: extents positive, products fit `usize`, every host
  array at least as long as the extent the request declares. A request the device cannot take
  (`supports_gemm`, `fft3_plan` returning `None`) is decided by shape alone and is run by the
  caller's host float32 kernel; it never fails a calculation.
- A result is reproducible run to run on one device (fixed block sums, no atomics) and does not
  depend on whether the arrays are plain slices or `Shared` storage. It is not bit-equal to the
  host's float32 kernel, which sums in another order.

## `Shared`

`Shared<T>` is an allocation aligned to 16 KiB and rounded up to whole 16 KiB units (the page of
Apple silicon), zero-initialized, owned and freed by Rust (`Layout` kept for `dealloc`). A device
buffer over it is made with `newBufferWithBytesNoCopy` with no deallocator; the memory stays valid
because the buffer is dropped before the kernel returns. `Plain` is sealed to numbers whose
all-zero bytes are the value zero (`f32`, `f64`, `u32`, `u64`, `Complex32`, `Complex64`).

`as_slice` and `as_mut_slice` view the `len` zeroed-then-written numbers behind the pointer, with
`&self`/`&mut self` giving the usual shared/exclusive access. `unsafe impl Send/Sync for Shared<T>`
rests on exclusive ownership of the allocation, as for `Vec<T>`, and on `Plain` being `Send + Sync`.
Callers above this crate (`mandacaru-math`'s page-aligned solver arrays) hold a `Shared` with no
`unsafe` of their own.

## Kernels

| Kernel | Contract |
| --- | --- |
| `gemm_f32` | Column-major float32 matrices `C = alpha op(A) B + beta C`. Each operand's slice covers `(columns - 1) * leading + rows` entries; its leading dimension is at least its rows and a multiple of 4 (`supports_gemm`). The matrix is viewed row-major (`columns x rows`, rows of `leading` entries) with no copy; buffers are padded to `columns * leading` entries, the extent the shaders validate. The result matrix is written only inside its declared extent; operands and result do not overlap. |
| `fft3`, `poisson` | Row-major complex float32 array of the plan's shape, first axis slowest, `len` entries. The graph reads the input buffer and writes a separate output buffer, which is copied over the caller's array after completion (no aliasing of input and output). A forward transform is unscaled; an inverse one carries `1/N`. `poisson` takes the whole multiplier (every scale factor included) as a second array of the same extent. A shape the device cannot transform is found by a trial transform of zeros at plan creation and is remembered as unsupported. |
| `rotate_chain` | A register of a power of two of amplitudes (4 to 2^31), flip masks nonzero and inside the register, 1 to `MAX_STRINGS` strings per generator, finite coefficients. One thread per pair `(r, r ^ flip)` with `r` below its partner (the highest set bit of the flip mask is zero in `r`), so no two threads write the same amplitude; consecutive generators are encoded in one command in order, each dispatch seeing the previous one's writes. Arithmetic is compiled without fused multiply-add. |
| `overlap` | Two registers of equal power-of-two length (4 to 2^31), same generator constraints. One threadgroup of 256 threads per block of `OVERLAP_BLOCK` rows writes one float32 pair of partial sums; the host adds the partials in block order. |

## Shader source

The Metal source is a Rust string constant compiled at run time with the safe math mode; its
buffer indices match the `Argument` lists in the dispatching functions, and the parameter structs
(`#[repr(C)]` `Gate`, `Over`) match the shader's structs field for field.
