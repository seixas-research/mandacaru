# Native boundary contracts

`mandacaru-core` is the checked Rust entry point. `mandacaru-python` copies
validated NumPy inputs into Rust before detaching Python, then returns independent
NumPy allocations. `mandacaru-kernels` has no C ABI (its exported symbols were
removed on 2026-11-09): its raw-pointer functions are `pub unsafe fn`s called
from `mandacaru-core` only, and every call requires the contracts below.

## Common requirements

- Every pointer must be aligned, non-null, and live for its declared extent.
  Read-only inputs may overlap other read-only inputs. Mutable outputs must not
  overlap inputs or other outputs. No caller may mutate input storage while a
  kernel reads it. All scoped workers join before a call returns.
- Dimensions must be positive, products must fit `usize`, `isize` byte extents
  and the declared integer types, and buffers must cover the complete
  products. The signatures use `i32` for small dimensions and `i64` for grid
  counts/indices. The `#[repr(C)]` complex structures contain consecutive real
  and imaginary components.
- Arrays use C order. Geometry, grid spacing, inverse metrics, potentials,
  quadrature and integral coefficients are in atomic units. The inverse metric
  is a symmetric positive-definite 3×3 matrix. Physical scalars and input fields
  must be finite, with positive grid volumes and spacings.

## Kernel-specific extents

| Family | Required input/output contract |
| --- | --- |
| One-body | `psi[M,G]`, `potential[G]`, inverse metric `[9]`, and separate kinetic/local outputs `[M,M]`; `G=nx*ny*nz`. Each worker owns disjoint output columns and a private Laplacian scratch field. |
| Laplacian | Input and separate output `[N,nx,ny,nz]`, inverse metric `[9]`; workers own disjoint field/x planes. |
| Projectors | `psi[M,G]`, `chi[P,G]`, output `[M,P]`; workers own disjoint orbital rows. |
| Real/Bloch shells | Coordinates `[3,G]`, center `[3]`, strictly increasing knots `[B]` with `B>=2`, interval-major cubic coefficients `[B-1,4]`, valid angular indices `-l..l`, derivative `-1..2`, destination row indices inside `M`. Bloch inputs additionally need translations `[I,3]`, phases `[K,I]` and output `[K,M,G]`. Real outputs use `[M,G]`. Destination rows must be unique to prevent overlapping writes. `bloch::bloch_shell_weighted` (Rust-internal, no `extern` symbol) is `bloch_shell` plus one by-value `weight` in `-1..=2`: `-1` is the plain sum, `0..=2` is allowed only with `derivative` in `0..=2` and multiplies every image's derivative by that component of its own argument `r - center - R` (the strain tangent); it reads no extra memory, so the pointer contract above is its whole contract. `bloch::bloch_shell` keeps its signature and calls it with `-1`. `bloch::bloch_images` (Rust-internal, no `extern` symbol) takes the same coordinates, translations `[I,3]`, spline and angular indices, with no phases, rows, weight or derivative axis, and adds the value and the three derivatives to `out[s][(image*M + i)*G + j]`, `s` in `0..4`, four buffers of `I*M*G` entries that cannot alias the inputs or one another; the workers take whole 256-point blocks from one shared counter, each block writing only its own `G` range of every image row, so no two workers write the same entry. |
| Bloch projection | Shell inputs above, columns `[P,G]` and output `[I,nm,P]`; all dimensions and derived block counts must be positive. The point blocks form fixed groups of `PROJECT_GROUP_BLOCKS` (independent of the thread count), summed and added in group order. Workers own disjoint sets of images (`r % workers == w`): each writes only its own images' rows of the output, through the output pointer, and keeps a private partial; below `PROJECT_INLINE_WORK` the calling thread does it all. |
| Two-center | Radii `[nr]`, wave numbers `[nk]`, Bessel output `[nr,nk]`; Fourier-Bessel weights `[nr]` and output `[nk]`. Parallel output ranges are disjoint. |
| Numerov | Coefficients, source and solution all `[N]`, `N>=3`, valid boundary below `N-1`, two initial boundary values, positive squared step and nonsingular recurrence denominators. Solution is the sole mutable buffer. |
| Eigenpair | Finite diagonal `[N]`, off diagonal `[N-1]`, `N>=1`, `0<=index<N`, scalar eigenvalue output and independent vector `[N]`. Scratch arrays belong to the call. |
| One-center radial | Matching radial/quadrature/density extents, valid nonnegative multipoles, increasing positive radii where powers/division are evaluated, and independent outputs (`onecenter::mandacaru_radial_coulomb`). |

The checked Phase 1 interfaces cover one-body, both real Laplacian precisions,
complex projectors, Bessel/Fourier-Bessel, radial eigenpairs, Numerov, real
shells, and the Bloch shells and Bloch projections of the periodic setup
(`kernels::bloch_shell`, `kernels::bloch_shell_weighted`, `kernels::bloch_images`, `kernels::bloch_project`: the two complex types share
layout, asserted at compile time, for `f64` and for `f32`: `bloch_shell`, `bloch_shell_weighted` and `bloch_project` are generic in the
scalar `Kernel` (`f32`, `f64`) and read and write `Cx<S>` values with the same pointer contract at either
scalar, every length counted in elements of `S`; the float64 instance is the float64 kernel to the bit). They validate integer conversions, shape products, finiteness, spline
sizes and angular/derivative bounds before allocating independent outputs and
entering unsafe kernels. The remaining raw functions (the one-center radial
Coulomb) are validated by their `mandacaru-core` caller.

## The AVX2 build of the plane-wave sums

`mandacaru-kernels/src/planewave.rs` compiles its safe loops a second time with
`#[target_feature(enable = "avx2")]` (x86-64 only). The one `unsafe` call is that of the
AVX2 instance, taken only after `is_x86_feature_detected!("avx2")` reported the feature on the
running processor; this is its whole contract. It passes no pointer and the loops keep their
bounds checks. FMA is not enabled, so no multiplication is fused and the two builds give the
same bits.

## Ownership, memory and threads

Calculation contexts share atomic byte reservations across their clones.
Rust-owned workspaces keep reservations alive independently of the creating
context. Calls on one context serialize kernel execution, while different
contexts may execute concurrently. The thread-local policy is restored on
unwind; worker counters observe launches and peak activity.

A kernel starts no thread. It splits a region into tasks and hands them to
`runtime::run_tasks` (or `runtime::region`), which runs them on the `Executor`
of the calling thread's policy: the calculation context's persistent pool, at
most its width at a time. Without an executor (a thread outside a calculation,
or a task of a region already) the tasks run one after another on the calling
thread. The contract the raw kernels rely on: an executor returns from `run`
only after every task has finished, a panic of a task included (the pool's
`install` joins all tasks before it resumes the unwind), so a task may hold raw
pointers into the caller's arrays, passed as addresses, for exactly the call.
Because safe code depends on it for soundness, `Executor` is an `unsafe trait`
whose `# Safety` section states that postcondition, and each implementor is an
`unsafe impl` with a `SAFETY:` comment saying why it holds: `PoolExecutor`
(`mandacaru-math/src/context.rs`; `pool.install` blocks the caller until the
parallel iterator has finished every task, or the tasks run in order on the
calling thread) and the `Threads` executor of the unit tests in `runtime.rs`
(`std::thread::scope` joins every thread). A new implementor needs the same
argument here.
Results are returned through per-task slots (`Mutex<Option<T>>`), in task
order; the kernels' tasks write disjoint output ranges or private partials.

The byte budget covers checked input snapshots, persistent Rust workspaces,
kernel output storage, and explicitly estimated large scratch arrays. It is
not a process-RSS limit: Python/NumPy-owned results, allocator overhead, worker
stacks, SDKs and unwrapped legacy paths are outside it. Returned NumPy arrays
do not borrow Rust context storage. No memory-mapped Rust views are exposed in
Phase 1; the existing Python mapped-buffer implementation remains separate.

The binding declares `gil_used=true`. Copying input data precedes interpreter
detachment; detached work touches only Rust-owned arrays. Full free-threaded
NumPy aliasing and writable-view support require a separate audit.

## Test-only counting allocators

Two test targets install a counting `#[global_allocator]`:
`mandacaru-parquet/src/codec/zstd.rs` (under `#[cfg(test)]`) and the
consolidated integration-test binary
`crates/mandacaru-core/tests/memory_alloc/main.rs` (which houses all fourteen
counting-allocator test modules: `archive_tile_memory`, `basis_filter`,
`excited_gradient_memory`, `parquet_errors`, `parquet_memory`,
`paw_onecenter_memory`, `paw_record_memory`, `periodic_bloch_force`,
`periodic_description_memory`, `periodic_load_memory`,
`periodic_node_map_memory`, `periodic_pair_engine_memory`,
`two_body_memory`, and
`variational_gradient_factor_memory`). They
exist to prove that the memory a decoder, reader, or solver really allocates
stays below the bytes reserved from the `Context`. They are never part of a
library build.

The contract: every `alloc`, `alloc_zeroed`, `dealloc` and `realloc` is
forwarded unchanged to `System`, so the `GlobalAlloc` obligations (layout
fidelity, alignment, no unwinding) are `System`'s; the bookkeeping uses only
process-wide atomic counters and const-initialized thread-locals that never
allocate, and thread-locals are read with `try_with` so an allocation made
during thread teardown is ignored instead of re-entering the allocator. Every
test in `tests/memory_alloc/` acquires the shared `alloc_harness::gate()`
mutex for its full body so measurements never interfere across threads. The gate
does not stop the test harness itself (its capture buffer grows on the printing
thread, and its other threads allocate while a test runs), so a test whose work
runs on the calling thread measures with the thread-local counters
(`measured_thread`, `thread_live`), which count only that thread's calls; the
process-wide counters are for work that spreads over worker threads. `tl_shrink`
saturates at zero, so a free on a thread other than the allocating one
undercounts silently: the per-thread counters are valid only when the measured
work runs on the measuring thread (a 1-worker `Context`, which has no pool). Tests
that enforce an emulated hard limit (`parquet_memory`: 300 MiB,
`paw_record_memory`: 700 MiB, `excited_gradient_memory`: 1700 MiB,
`variational_gradient_factor_memory` / `periodic_bloch_force` /
`periodic_pair_engine_memory`: 2 GiB) install it via
`alloc_harness::gate_with_limit(limit)` (an RAII guard whose drop order
restores `usize::MAX` before releasing the mutex); an allocation past the limit
returns a null pointer, as the `GlobalAlloc` trait allows, so a regression
stops the test process instead of swapping the machine.

The scratch arrays measured by `archive_tile_memory`
(`mandacaru-math/src/storage/archive.rs`) use no `unsafe`: positional reads go
through `FileExt::read_exact_at` into a fixed stack block, and the descriptor
count is bounded by `MAX_OPEN_HANDLES`.

## Returning freed heap pages

`mandacaru-kernels/src/heap.rs` declares one foreign function per supported
platform and calls it with no pointer from this program: on macOS
`malloc_zone_pressure_relief(NULL, 0)` (a null zone is every zone of the
process, a zero goal is as much as possible) and on glibc Linux
`malloc_trim(0)` (no slack kept at the top of the heap). Both only hand pages
the allocator already holds free back to the operating system: they read and
write allocator metadata under the allocator's own lock, never program data, so
live allocations, their addresses and their contents are untouched, and a later
allocation simply takes new pages. They are called from any thread and may be
called concurrently with allocation and deallocation (the allocator
synchronizes them). Any other platform compiles a function that does nothing
and reports `false`. The unit test in the same file keeps a large live vector
across the call and checks it afterwards.

## Reading the installed memory

`mandacaru-kernels/src/heap.rs::installed_memory_bytes` declares `sysctlbyname` on macOS and
calls it once for `hw.memsize`, a 64-bit integer: the name is a NUL-terminated C string literal,
`oldp` points at a local `u64` and `oldlenp` at its size (both valid for writes of 8 bytes for
the duration of the call), and `newp` is null with `newlen` zero, so nothing is set. The result
is used only when the call returns 0 and reports 8 bytes written. Linux reads `MemTotal` from
`/proc/meminfo` in safe code. The unit test in the same file checks that a supported platform
reports at least 256 MiB.

## Asking whether a process exists

`mandacaru-kernels/src/process.rs::is_alive` declares `kill` on unix and calls it with signal 0,
which delivers nothing: it only reports whether the process exists and may be signaled. The pid
is passed only when it is a positive `pid_t` (zero and negative values, which name process
groups, are never asked; such a pid is reported alive). The call takes no pointer; `errno` is
read through `std::io::Error::last_os_error` immediately after it, on the same thread. Only
`ESRCH` ("no such process") reports a process dead; success and every other error (`EPERM`, a
process of another user) report it alive, so the scratch sweep never removes the folder of a
running process. Other platforms compile a function that reports every process alive. The unit
test in the same file checks the current process (alive) and a reaped child (not).

## The MPI backend

`mandacaru-communications/src/mpi/` (Cargo feature `mpi`, off by default, never enabled by the wheel
build) declares fifteen functions of the Open MPI C interface and three of its global objects,
and calls them from `rank.rs` (the `Transport` operations and the start of the group) and
`mod.rs` (the driver). The crate takes no dependency. **The ABI is measured, not remembered:**
`build.rs` compiles and runs a C probe with the `mpicc` of the build environment against the
library's own `mpi.h`, refuses by name a missing wrapper, a library that is not Open MPI (MPICH,
Intel MPI and the libraries derived from MPICH have integer handles and no `OMPI_MAJOR_VERSION`),
a major other than 4 and 5, a probe that cannot run (a cross build), and a library whose handles
are not pointers or not the addresses of `ompi_mpi_comm_world`, `ompi_mpi_double` and
`ompi_mpi_info_null`, or whose `MPI_Status` fields are not `int`; and it writes the values the
binding passes (`MPI_SUCCESS`, `MPI_THREAD_FUNNELED`, `MPI_COMM_TYPE_SHARED`, `MPI_ANY_TAG`, the
key of `MPI_TAG_UB`) and the size and field offsets of `MPI_Status` into `mpi_abi.rs`, which
`ffi.rs` includes; compile-time assertions in `ffi.rs` fail the build, by name, if the Rust
`Status` declaration does not have the measured size and offsets. The link flags come from
`--showme:link`, with its run-time search path (`-Wl,-rpath`) kept. Every `unsafe` block carries
a `SAFETY` comment that names the rules below it rests on.

- **Handles.** A communicator, a datatype and an info object of Open MPI are pointers to objects
  the library exports (`ompi_mpi_comm_world`, `ompi_mpi_double`, `ompi_mpi_info_null`; the probe
  checks it). `ffi.rs` takes the address of each (`&raw const`, never a read) and never frees
  it. The one handle the crate creates, the node communicator of `MPI_Comm_split_type`, is freed
  exactly once, right after its size is read, and is not used again.
- **Status.** An `MPI_Status` is declared with the layout the probe measured (`int` source, tag
  and error, then `int` and `size_t` of its own): the private fields are filled and read by the
  library only, and the struct is the size the library writes. Every call that takes a status
  (`MPI_Probe`, `MPI_Recv`, `MPI_Sendrecv`) is given a live `Status` of this crate; **the status
  is never null** (`MPI_STATUS_IGNORE` is not used), so the library writes only into an object
  of the right size. `MPI_Get_count` reads a status a completed call of the same rank filled.
- **Attributes.** `MPI_Comm_get_attr` for `MPI_TAG_UB` is given the address of a pointer slot,
  into which the library stores the address of an `int` it owns; the value is read only if the
  call reported the attribute set and the address is non-null, once, at the start of the group,
  while the communicator is alive. Nothing writes through it.
- **Initialization.** `MPI_Init_thread` is called once per process, with null `argc`/`argv`
  (allowed) and the funneled thread level, by `Mpi::start` (which `Mpi::run` calls), which
  refuses a second call in the same process (a static flag); the library cannot be initialized
  again after it is finalized. `MPI_Finalize` is called once, by `MpiRank::finish`, which
  consumes the handle: `Mpi::run` calls it after the body has returned, and a process that
  outlives any one body (the Python extension) calls it at exit, on every rank, from the thread
  that holds the handle (`mandacaru-python` keeps it in a thread-local slot of the interpreter's
  main thread and finishes it from an `atexit` function, which Python runs on that thread). A
  failure never finalizes: it calls `MPI_Abort(MPI_COMM_WORLD, 1)`,
  which ends every process of the job and does not return (the code after it, `process::exit`,
  is unreachable in practice).
- **Threads.** A rank handle (`MpiRank`) holds a raw-pointer marker and a `Cell`, so it is
  neither `Send` nor `Sync`: every call is made by the thread that initialized the library, as
  the funneled level requires. The lanes of the rank's `Context` never receive the handle.
- **Buffers.** Every call is blocking and none keeps a pointer after it returns (no request
  objects exist). A send buffer is a live `&[f64]`, a receive buffer a live `&mut [f64]` (or
  a `Vec<f64>` of the counted length), alive and unaliased for the whole call; the count passed
  is that length, checked to fit a C `int` before the call (a longer message is refused by
  name, never truncated). A zero-length slice passes its non-null dangling pointer with count 0,
  which the library does not read. `MPI_Allgatherv` receives into one buffer of exactly the
  total of the gathered counts, with counts and offsets that tile it; a message longer than
  the receive count is a library error (truncation), not a write past the buffer. `f64` has no
  invalid bit pattern, so a received buffer is always a valid slice of numbers.
- **Collectives and messages are matched by the caller.** A mismatch in a collective's call
  sequence between ranks is a hang or garbage, not a memory error: no pointer is used beyond its
  call whatever the peers do. Point-to-point receives probe the next message first, check its
  tag and take exactly the probed length.
- **Errors.** The library's error handler is its default (fatal): a library error ends the job
  itself. Every return code is checked as well, and a nonzero code is an error that ends the
  group like any other failure of an operation (`MPI_Abort`); a panic never crosses the foreign
  boundary because no callback is registered with the library.
- **What the tests check.** `mpi_parity` (`crates/mandacaru-core/examples/mpi_parity`, built with
  `--features mpi` and run under `mpiexec`) gives the bits of the in-process backend and of one
  process for one case of each distributed algorithm, the same counted traffic and rank budget,
  the same refusal size of an all-gather on both backends, and the end of the group when a rank
  fails (an error, a panic, an exit, a signal); it also runs with no launcher, as a group of
  one.

