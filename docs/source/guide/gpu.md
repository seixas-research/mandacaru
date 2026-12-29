(gpu-acceleration)=
# GPU acceleration (CUDA and Metal)

Mandacaru accelerates dense linear algebra, Gram projections, 3D fast Fourier
transforms, Poisson solves, and quantum state-vector kernels on supported GPUs.
On Linux machines with an NVIDIA CUDA GPU, **the GPU is used by default in all
steps (both `precision="float64"` and `precision="float32"`), except for 3D
real-space grids smaller than $128^3$ points (2,097,152 points)**, which run on
the CPU. If CUDA is not found (or if disabled with `resources={"device": False}`),
the simulation runs automatically on the CPU, and every run log explicitly states
whether **GPU** or **CPU** was used.

## Supported backends

| Platform | Backend | Runtime libraries | Build requirements |
| --- | --- | --- | --- |
| Linux (x86\_64) | **NVIDIA CUDA** | `libcuda.so.1`, `libcublas.so.12`, `libcufft.so.11`, `libnvrtc.so.12` | **None** — loaded dynamically at runtime (`dlopen`); zero link-time CUDA dependency |
| macOS (Apple Silicon) | **Apple Metal** | Metal, MPS, MPSGraph | Built automatically on macOS |
| Other / CPU-only hosts | CPU fallback | None | Runs identically on CPU |

Because the Linux CUDA backend loads `libcuda`, `libcublas`, `libcufft`, and
`libnvrtc` dynamically at runtime, a single Mandacaru wheel works seamlessly on
both NVIDIA GPU workstations and CPU-only compute nodes.

## Controlling GPU execution

GPU routing is enabled by default for both precisions via
`resources={"device": True}`. CUDA computes float64 and float32; Metal computes
float32 only, so on Apple silicon a float64 calculation runs on the host (the
`device` line says so). With `False`, both precisions run entirely on the host.
The device routes are the matrix products, Gram tiles, 3D transforms, Poisson
solves and state-vector rotations and overlaps; eigensolvers and the other
loops run on the host.

```python
from ase.build import bulk
from mandacaru import Mandacaru

si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(
    method="dft",
    xc="pbe",
    precision="float32",
    basis={"name": "PAW-LCAO", "size": "DZP"},
    kpts={"size": (2, 2, 2), "gamma": True},
    grid_spacing=0.20,
    resources={"device": True},   # set False to force CPU-only execution
    txt="si_gpu.log",
)
energy = si.get_potential_energy()
print(si.calc.context.peaks()["device"])
```

To disable GPU discovery globally for an entire process (for example in CI or on
a shared node), set `MANDACARU_DISABLE_GPU=1` or `CUDA_VISIBLE_DEVICES=""` in
the environment.

### Reading the `[PERFORMANCE]` device report

Every run log writes a `device` line inside `[PERFORMANCE]` (also accessible via
`calc.context.peaks()["device"]`) that explicitly states **GPU** or **CPU** and
accounts for every kernel dispatched:

- **When CUDA GPU is active:**
  ```text
  device: GPU (NVIDIA GeForce RTX 5060 Ti, CUDA): 696 matrix products, 0 transforms, 0 Poisson solves, 0 rotations, 0 overlaps on the device; on the host, below the device's break-even: 0 matrix products, 678 transforms, 0 Poisson solves, 0 rotations, 0 overlaps; on the host, above it but not taken by the device: 0 matrix products, 0 transforms, 0 Poisson solves, 0 rotations, 0 overlaps
  ```
- **When CUDA is not found:**
  ```text
  device: CPU (CUDA not found; running on CPU)
  ```
- **When GPU is explicitly switched off (`resources={"device": False}`):**
  ```text
  device: CPU (GPU disabled for this calculation)
  ```
- **When GPU is present, but all kernels in a step stayed on CPU (e.g., grid $< 128^3$):**
  ```text
  device: CPU (GPU available: NVIDIA GeForce RTX 5060 Ti, CUDA): 0 matrix products, 0 transforms, ... on the device; on the host, below the device's break-even: ...
  ```

## When GPU beats CPU — and when CPU wins

Whether a GPU outperforms a modern multi-core CPU depends strongly on **arithmetic
intensity** (FLOPs per byte moved over PCIe) and **floating-point precision**.
The tables below summarize live hardware measurements comparing an
**AMD Ryzen 9 5900X (12 cores / 24 threads)** against an
**NVIDIA GeForce RTX 5060 Ti (16 GB GDDR7, compute capability 12.0, CUDA 12.9/13.0)**,
including full host–device PCIe transfer times on every call.

### 1. Dense float32 matrix multiplication (`cublasSgemm` vs CPU `sgemm`)

| Matrix size ($N \times N \times N$) | FLOPs | Ryzen 9 5900X (CPU) | RTX 5060 Ti (CUDA) | GPU Speedup | Winner |
| --- | --- | --- | --- | --- | --- |
| $128^3$ | $4.19 \times 10^6$ | 0.06 ms | 0.08 ms | 0.75x | **CPU** |
| $512^3$ | $2.68 \times 10^8$ | 2.81 ms | 0.98 ms | **2.9x** | **GPU** |
| $1024^3$ | $2.15 \times 10^9$ | 25.79 ms | 3.36 ms | **7.7x** | **GPU** |
| $1536^3$ | $7.25 \times 10^9$ | 85.03 ms | 6.67 ms | **12.7x** | **GPU** |
| $2048^3$ | $1.72 \times 10^{10}$ | 197.08 ms | 11.91 ms | **16.5x** | **GPU** |
| $3072^3$ | $5.80 \times 10^{10}$ | 695.31 ms | 40.83 ms | **17.0x** | **GPU** |
| $4096^3$ | $1.37 \times 10^{11}$ | 1879.56 ms | 79.43 ms | **23.7x** | **GPU** |

### 2. Batched complex Gram tiles (`4096 x N`, 4 products in 1 submission)

This kernel dominates overlap and Hamiltonian projections on large real-space
and plane-wave grids:

| Tile (`4096 x N`) | FLOPs | Ryzen 9 5900X (CPU) | RTX 5060 Ti (CUDA) | GPU Speedup | Winner |
| --- | --- | --- | --- | --- | --- |
| `4096 x 256` | $2.15 \times 10^9$ | 291.95 ms | 6.12 ms | **47.7x** | **GPU** |
| `4096 x 512` | $8.59 \times 10^9$ | 1189.35 ms | 13.57 ms | **87.6x** | **GPU** |
| `4096 x 1024` | $3.44 \times 10^{10}$ | 4879.03 ms | 37.04 ms | **131.7x** | **GPU** |
| `4096 x 1536` | $7.73 \times 10^{10}$ | 11577.93 ms | 48.61 ms | **238.2x** | **GPU** |
| `4096 x 2048` | $1.37 \times 10^{11}$ | 20726.52 ms | 107.10 ms | **193.5x** | **GPU** |

### 3. 3D Complex FFT (`cufftExecC2C` vs multi-threaded `rustfft`)

Because a single 3D FFT has low arithmetic intensity ($O(N \log N)$), PCIe copy
latency dominates on discrete GPUs until grid sizes reach $\sim 192^3$–$256^3$:

| Grid shape | Points | Ryzen 9 5900X (CPU) | RTX 5060 Ti (CUDA, w/ PCIe) | Ratio | Winner |
| --- | --- | --- | --- | --- | --- |
| $32^3$ | 32,768 | 0.10 ms | 0.13 ms | 0.77x | **CPU** |
| $64^3$ | 262,144 | 0.37 ms | 0.94 ms | 0.39x | **CPU** |
| $128^3$ | 2,097,152 | 2.93 ms | 5.12 ms | 0.57x | **CPU** |
| $192^3$ | 7,077,888 | 13.30 ms | 18.05 ms | 0.74x | **CPU** (single FFT) / tie (Poisson) |
| $256^3$ | 16,777,216 | 51.69 ms | 42.52 ms | **1.22x** | **GPU** |

*(On Apple Silicon unified memory, zero-copy `Shared` buffers avoid PCIe transfer
entirely, so Metal already wins at $64^3$.)*

### 4. Quantum state-vector kernels (`rotate_chain` and `overlap`)

For variational quantum algorithms (`vqe`, `adapt-vqe`, `vasqa`, `valsqa`),
applying a chain of $L$ ansatz gates transfers the state vector once across PCIe
and runs all $L$ kernels at GDDR7 memory bandwidth:

| Register size | Single rotation (CPU vs GPU) | 40-gate `rotate_chain` on GPU | Per-gate GPU speedup vs CPU |
| --- | --- | --- | --- |
| $Q = 16$ ($2^{16}$) | 0.36 ms vs 0.4 ms | — | **CPU wins** (below break-even) |
| $Q = 18$ ($2^{18}$) | 1.42 ms vs 0.95 ms (1.5x) | 1.00 ms total (`0.025 ms/gate`) | **56.8x per gate** |
| $Q = 20$ ($2^{20}$) | 4.91 ms vs 2.62 ms (1.9x) | 3.14 ms total (`0.078 ms/gate`) | **62.9x per gate** |
| $Q = 22$ ($2^{22}$) | 20.62 ms vs 12.53 ms (1.65x) | — | **GPU** |
| $Q = 24$ ($2^{24}$) | 82.92 ms vs 50.66 ms (1.64x) | — | **GPU** |

By contrast, a single standalone `overlap(bra, ket)` requires copying two full
registers across PCIe for a single reduction, so on small registers the host would
be faster; on CUDA they still run on the GPU by default.

### 5. Why `precision="float32"` matters on consumer GPUs

Consumer NVIDIA GPUs (GeForce RTX series) implement FP64 at 1:64 of FP32 peak
throughput. Measured end-to-end cuBLAS GEMM on the RTX 5060 Ti:

| Matrix size | CUDA FP32 (`cublasSgemm`) | CUDA FP64 (`cublasDgemm`) | FP32 / FP64 Speed Ratio |
| --- | --- | --- | --- |
| $512 \times 512$ | 0.86 ms (313 GFLOPS) | 2.33 ms (115 GFLOPS) | **2.7x** |
| $1024 \times 1024$ | 2.69 ms (798 GFLOPS) | 11.96 ms (180 GFLOPS) | **4.4x** |
| $2048 \times 2048$ | 10.64 ms (1615 GFLOPS) | 90.49 ms (190 GFLOPS) | **8.5x** |

float32 therefore gains the most. On CUDA, `precision="float64"` also runs on
the GPU by default; where the host is faster for a calculation, set
`resources={"device": False}`.

## Default GPU routing policy

On Linux with CUDA, the GPU is used by default in every step (`float64` and
`float32`), except 3D FFT / Poisson grids smaller than $128^3$ points:

| Kernel | Constant | Linux (CUDA) | macOS (Metal) |
| --- | --- | --- | --- |
| Dense GEMM (`f32` & `f64` on CUDA) | `DEVICE_PRODUCT_FLOPS` | `1` (GPU default) | $2^{34}$ ($\approx 2048^3$) |
| Complex Gram tile (`f32` & `f64` on CUDA) | `DEVICE_GRAM_FLOPS` | `1` (GPU default) | $2^{33}$ (`4096 x 512+`) |
| 3D FFT / Poisson (`f32` & `f64` on CUDA) | `TRANSFORM_POINTS` | $128^3$ (2,097,152 pts) | $64^3$ (262,144 pts) |
| Quantum rotation (`f32` & `f64` on CUDA) | `DEVICE_ROTATION_ROWS` | `4` (GPU default, $\ge 2$ qubits) | $2^{18}$ (18 qubits) |
| Quantum overlap (`f32` & `f64` on CUDA) | `DEVICE_OVERLAP_ROWS` | `4` (GPU default, $\ge 2$ qubits) | $2^{22}$ (22 qubits) |

## Practical guidelines

- **Use GPU (`precision="float32"`, `resources={"device": True}`)** for:
  - Large periodic DFT supercells, dense basis/plane-wave Gram projections, and
    fine real-space grids ($\ge 192^3$ on CUDA, $\ge 64^3$ on Metal).
  - Large state-vector variational quantum simulations (`vqe`, `adapt-vqe`, `vasqa`,
    `valsqa`) with $\ge 18$ qubits and deep parameterized circuits.
- **Stay on CPU (`resources={"device": False}`)** for:
  - Small molecules ($< 16$ qubits), small primitive cells ($< 500$ orbitals),
    or tight-tolerance geometry optimizations requiring full 64-bit precision.

## Runnable examples

See the scripts in `examples/gpu/`:

- `examples/gpu/01_gpu_vs_cpu_analysis.py` — Side-by-side CPU vs GPU timing and telemetry summary.
- `examples/gpu/02_quantum_vqe_gpu.py` — `VQE` and `ADAPT-VQE` in `float32` on GPU vs CPU.
- `examples/gpu/03_periodic_dft_gpu.py` — Periodic `PAW-LCAO` and `NAO-AE` DFT on GPU vs CPU.
