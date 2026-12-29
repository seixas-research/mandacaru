(parallel-runs)=
# Parallel runs: threads, MPI ranks and task farms

A calculation can use more than one processor at three levels. Each answers a
different question, and they combine.

| Level | What it splits | How you ask | Where it runs |
| --- | --- | --- | --- |
| Threads | The kernels and, for a crystal, the k-point tasks of one process | `parallelization={"threads": t}` | One machine, shared memory |
| MPI ranks | One calculation over several processes: the k-points of a crystal, the Cholesky vectors of a molecule, the amplitudes of a state vector | `mpiexec -n N python script.py` | One node or many, distributed memory |
| Task farms | Many independent calculations | `mandacaru farm` | One machine, or a scheduler's array job |

Use threads first: they need no build and no launcher. Use ranks when one
calculation needs more memory or cores than a node has. Use a farm for a scan
of many calculations, each of which fits on its own.

## Threads

`parallelization` sets the processors of one process ([Parallel
layout](#dft-parallel-layout)). The results are the same, bit for bit, at every
thread count. [The task-farm guide](#task-farms) covers the third level.

## MPI ranks

### Building with MPI

The default install, and every published wheel, links no MPI library. The MPI
backend is an opt-in build of the extension. It needs Open MPI 4 or 5 and its
`mpicc` wrapper on the `PATH`:

```bash
MANDACARU_MPI=1 pip install -e '.[dev]'
```

`MANDACARU_MPI` takes `1`, `true`, `yes` or `on` to build with MPI, and
nothing, `0`, `false`, `no` or `off` for the default build; any other value
raises, so a misspelled switch does not quietly build the default extension.
The MPI build replaces the default extension (`_native`) in place. To return
to the default build, run the same install with `MANDACARU_MPI` unset or set to
`0`. That return path has not been run. `MANDACARU_MPICC` names a wrapper other than `mpicc`. MPICH,
Intel MPI and the libraries derived from MPICH are refused by name at build
time, as is any Open MPI major other than 4 and 5.

On macOS, with the LLVM `clang` of Homebrew first on the `PATH`, name the
system compiler for the Open MPI wrapper:

```bash
MANDACARU_MPI=1 OMPI_CC=/usr/bin/cc pip install -e '.[dev]'
```

The reason is in the build script. It compiles and runs a small C program with
the wrapper to check that the library is the Open MPI the binding was written
for, and an Open MPI wrapper runs the first `clang` or `gcc` it finds on the
`PATH`. A compiler that cannot link that program stops the build at this check,
and `OMPI_CC` names another one.

A default build launched as part of several ranks raises
`NotImplementedError`, naming the ranks the launcher reported and the rebuild;
it never computes the same calculation on every rank.

### Launching

```bash
mpiexec -n 4 python script.py
```

The script is an ordinary one. The ranks come from the launcher and from
nothing else: there is no `Mandacaru` option for them, and a script runs
unchanged on one rank or on many. A process that was not launched is a group of
one and computes as before. A launch of one rank (`mpiexec -n 1`) is a group of
one with MPI initialized: it ends with exit code 0 and the same numbers. The
group starts when
the first `Mandacaru(...)` is created, which must happen on the main thread of
the interpreter. The memory budget and the thread count of that first
calculation are fixed for the launch: a later calculation of the same process
that asks for others raises `ValueError`.

### What runs distributed

| Calculation | What is split |
| --- | --- |
| A crystal, `method="dft"`, scalar and semilocal (`lda`, `pbe`), with its forces and stress | The k-point and spin tasks over the ranks |
| A molecule, `method="rhf"` or `"uhf"` | The Cholesky vectors; the Coulomb and exchange matrices are folded over them in a fixed order |
| `method="vqe"` or `"adapt-vqe"` on the exact state vector (no `shots`), on a molecule or a supplied Hamiltonian | The amplitudes of the state, in slices; the register is the whole $2^n$ space, and the pool checked on ranks is `fermionic` |

A group cannot have more ranks than the units it splits: more ranks than
k-points raises for a crystal, and more ranks than the packed orbital pairs of
the molecule raises for the Cholesky split (H2 has three, so a launch of four
ranks is refused). The molecular routes run at `precision="float32"` as they do
at `"float64"`: the vectors or the amplitudes are split the same way. A float32
Hartree-Fock run ends with the bits of one process; a float32 `vqe` or
`adapt-vqe` run gives every rank the same numbers, which may differ from those of
one process by float32 rounding.

### What is refused under more than one rank

Every other calculation is refused by name, before any communication, on every
rank alike, so a refusal is an ordinary `NotImplementedError` (or `ValueError`)
and no rank is left waiting. The message lists the routes that exist. A
calculation of this list needs one process:

- a crystal that is a spin-orbit crystal, takes DFT+U, a hybrid functional
  (`hse06`) or a meta-GGA functional;
- a quantum method on a periodic structure (the supercell routes);
- on a molecule: `method="dft"`, `"ghf"`, forces, excited states, and
  noncollinear initial moments;
- a quantum method with `shots`, with an objective other than a single state
  (the `subspace-*` methods), with a symmetry sector, or with a circuit
  executor, a `resume`, a growth callback or carried parameters;
- `parallelization={"kpts": k}` or `{"bands": b}` above 1: the ranks of the
  launch are the distribution, so set only the `threads` of a rank;
- the views that need every k-point at once (`partial_charges`,
  `magnetic_moments`) and `snapshot(include_matrices=True)` of a crystal split
  over ranks, and loading a saved crystal (`load_crystal`).

### Results and output

The results do not depend on the number of ranks. The energy, the forces, the
stress, the orbitals and the optimal parameters are bit for bit those of one
process at every rank count, because every sum over the split units runs in one
fixed order and never as a floating-point reduction of the library. Every rank
returns the same numbers. The one exception is a float32 `vqe` or `adapt-vqe`
run, which can differ from one process by float32 rounding. A real launch has been compared at 2 and 4 ranks for
each route above, and the in-process ranks of the test suite at up to 7.

Rank 0 alone writes the run folder: the `txt=` run log, volumetric files, the
Hamiltonian of `save_hamiltonian=` and the checkpoints. The other ranks write
nothing there. Your own script still runs on every rank, so a `print` appears
once per rank, with the same number each time. The run log of
rank 0 is the log of one process, apart from lines that differ between any two
runs (the working directory, the process id, clock times, memory) and the `mpi`
line of the `[PERFORMANCE]` block, which reports the group and the worker
threads of a rank, the number of the `parallelization` line beside it:

```text
    parallelization: auto (4 workers)
    mpi: used (Open MPI, 2 ranks, 4 worker threads per rank)
```

A launch of one rank reads `used (Open MPI, 1 ranks, N worker threads per
rank)`. A process that was not launched, and a build without MPI, say `mpi: not
used (single process, shared-memory scoped threads)`. Compare two launches by the `energy_eV` line of `[SCF SUMMARY]` and
the `[SCF ITERATIONS]` table ([the run log](../reference/run_log.md)).

A rank that fails alone ends the group. An exception that leaves the script on
one rank prints "an uncaught exception ended this rank; aborting the group"
and ends every rank with `MPI_Abort`, so the job stops in about a second
instead of waiting in a collective. Do not catch the exception on one rank and
go on.

### Ranks times threads

Each rank runs its own workers, and the processors a node uses are the ranks on
it times the workers of a rank. With `parallelization` omitted, a rank takes
`MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, each as given, and otherwise
the hardware threads of the node divided by the ranks on that node (at least
1). On a machine of 8 logical cores the `parallelization` line of the run log
reads `auto (8 workers)` at 1 rank, `auto (4 workers)` at 2 ranks and
`auto (2 workers)` at 4 ranks. The ranks on the node are measured at the start
of the launch, not read from the launcher.

An explicit `parallelization={"threads": t}`, or a thread variable, is honored
as given, and then the product is yours to keep within the cores of the node:
more workers than cores slow every rank. On a node of 32 cores, 8 ranks of 4
threads, 4 ranks of 8 threads or 32 ranks of 1 thread fit; 4 ranks of 16
threads put 64 workers on 32 cores. A variable is not divided by the ranks: set
`MANDACARU_NUM_THREADS` to the threads of one rank in the job script. The
thread count changes the speed and never the numbers: the results are
bit-identical at every thread count and every rank count.

`resources={"memory_limit_bytes": ...}` is the memory budget of the node, not
of a rank. Each rank gets its share, the budget divided by the ranks on its
node, which the library finds by splitting the group by shared memory.
`resources={"scratch_dir": ...}` names the parent of the scratch files: point
it at a disk local to the node.

### Checkpoint and restart under ranks

`checkpoint=`, `checkpoint_every=` and `resume=` apply to the SCF of a molecule
(`rhf`, `uhf`) and of a crystal (`dft`, with its forces and stress)
([the options reference](#options-reference)), on one rank or on many. For the
quantum methods the same options write the wavefunction files of
[the checkpoint guide](checkpoints_qpe.md). For an SCF:

```python
atoms.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "SZ"},
                       kpts={"size": (4, 4, 4), "gamma": True},
                       parallelization={"threads": 4},
                       checkpoint="/shared/scratch/si.scf", checkpoint_every=5)
```

- The checkpoint holds the state after a completed iteration, written every
  `checkpoint_every` iterations by rank 0 alone. It is one file, with the same
  bytes at any number of ranks: the file names no rank count.
- `resume="/shared/scratch/si.scf"` continues from it with the bits of the run
  that was never stopped, at any rank count, whatever the count that wrote the
  file: files written on 1, 2 and 4 ranks were each resumed on 1, 2 and 4, and
  every rank ended with the energy, forces and stress of one uninterrupted
  process. A job killed at its walltime can restart on another allocation with
  another rank count. Every rank reads the file it resumes from.
- Every write is atomic: a new file is staged and renamed over the old one, so
  a failed write leaves the previous checkpoint and no staging file. A launch
  of two ranks killed by its time limit between two writes left a whole file,
  and a resume of it on 4 ranks ended equal to the run that was not killed.
  Put the file on storage that outlives the job, and not on the node-local
  scratch of the allocation: the nodes of a restart may be other nodes.
- A checkpoint of another system, method, set of PAW datasets (their SHA-256
  digests) or option set raises `ValueError`, as does a missing or a truncated
  file. The iteration limit is not part of the option set: a run that stopped
  at `max_iterations` resumes with a larger one. A spin-orbit crystal, DFT+U, a hybrid or
  meta-GGA functional, a generalized or symmetrized molecular SCF and a
  molecular Kohn-Sham route raise `NotImplementedError` when a checkpoint is
  asked.
- Size, measured: the file of the molecular example in `examples/parallel`
  (the H4 chain, `NAO-AE` `SZ`) is 8,143 bytes; the four-hydrogen chain of the checkpoint
  tests has 123,541 bytes, mostly the history of the loop. A two-atom carbon
  crystal on 4 k-points and two spins has 1,289,104 bytes, of which the mixer
  history is most and the eigenvectors 0.65 percent.

## On a cluster

`examples/parallel/job_script.sh` is a template for a batch job with generic
directives: the nodes, the ranks per node, the threads per rank, the walltime
and a node-local scratch path, with the build line and the launch.
`examples/parallel/README.md` describes the two-rank check to run on one node
before asking for an allocation. A farm of independent calculations is a
scheduler's array job ([the array template](#task-farm-array)).
