# Parallel runs: MPI ranks on one node and on a cluster

One calculation spread over several MPI ranks gives the same numbers as one
process, bit for bit. This folder holds two small examples to check that on one
node, and a batch job template for a cluster. [The parallel
guide](../../docs/source/guide/parallel.md) says what runs distributed and what is
refused.

| File | What it is |
| --- | --- |
| `01_h4_rhf_ranks.py` | A four-atom hydrogen chain, restricted Hartree-Fock (HAO, grid spacing 0.4): the Cholesky vectors are split over the ranks |
| `02_lih_crystal_ranks.py` | A two-atom LiH crystal, PAW-LCAO SZ, 4 k-points, with forces and stress: the k-points are split over the ranks (needs `MANDACARU_PAW_PATH`) |
| `job_script.sh` | A batch job template: nodes, ranks per node, threads per rank, walltime, node-local scratch, the build line and the launch |

## Build with MPI

The default install links no MPI library, and a launch of several ranks raises
by name. Build the extension with the backend (Open MPI 4 or 5 and its `mpicc`
on the `PATH`):

```bash
MANDACARU_MPI=1 pip install -e '.[dev]'
```

On macOS with the Homebrew LLVM `clang` first on the `PATH`, name the system
compiler for the Open MPI wrapper: `MANDACARU_MPI=1 OMPI_CC=/usr/bin/cc pip
install -e '.[dev]'`.

The MPI build replaces the default extension in place. To return to the default
build, install again with `MANDACARU_MPI` unset or set to `0` (this return path has not
been run).

## The two-rank check on one node

Run each example once as one process and once as two ranks. The first argument
names the run log, so the two runs do not overwrite each other; the logs are
written to `data/`.

```bash
cd examples/parallel
python 01_h4_rhf_ranks.py h4_1rank
mpiexec -n 2 python 01_h4_rhf_ranks.py h4_2ranks

python 02_lih_crystal_ranks.py lih_1rank
mpiexec -n 2 python 02_lih_crystal_ranks.py lih_2ranks
```

Then compare the energy lines of the logs:

```bash
grep energy_eV data/h4_1rank.txt data/h4_2ranks.txt
grep energy_eV data/lih_1rank.txt data/lih_2ranks.txt
```

The two numbers of each pair are the same to the last digit, and so are the rows of
the `[SCF ITERATIONS]` table. Every rank of the two-rank launch prints the same
energy (and, for the crystal, forces and stress) on standard output, and equal to the
one-process run's. What differs between the logs is the working directory, the process
id, the clock times, the memory, and the `mpi` line of the `[PERFORMANCE]` block:

```bash
grep -m1 "mpi:" data/h4_1rank.txt data/h4_2ranks.txt
```

(`-m1` because the crystal log prints the line three times) reads `not used (single
process, shared-memory scoped threads)` for the first and `used (Open MPI, 2 ranks, N
worker threads per rank)` for the second, with `N` the workers of the
`parallelization` line beside it. Only rank 0 writes the log: the other rank writes
nothing in `data/`. A launch of one rank, `mpiexec -n 1 python ...`, is a group of
one: it ends with exit code 0, the same energy, and `used (Open MPI, 1 ranks, ...)`.

The scripts set no `parallelization`, so each rank takes its share of the node's
threads: the hardware threads divided by the ranks on the node, or
`MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, as given. A second argument sets the
threads of a rank by hand, for example `mpiexec -n 2 python 01_h4_rhf_ranks.py
h4_2ranks 2`; then ranks per node times threads per rank must not exceed the cores
of the node. The thread count changes the speed, never the energy. Each run takes a
few seconds.

## On a cluster

`job_script.sh` has generic `#SCHEDULER` directives with the Slurm spelling beside
each. Edit the node, rank and thread counts, the paths and the environment name, keep
`ranks per node * threads per rank` within the cores of a node, and submit it with
your scheduler's command. Run the two-rank check on one node first. Put any
`checkpoint=` file on storage every node sees, so that a job killed at its walltime
can resume at any rank count. The template sets `MANDACARU_NUM_THREADS` to the threads
of one rank, and ends with a line that reads the peak memory of each rank from the
scheduler's accounting.
