(task-farms)=
# Task farms: many independent calculations at once

A scan of bond lengths, a set of finite-difference displacements or a list of
structures is many independent calculations. `mandacaru farm` runs them as
separate processes, one native context each, so they share nothing and scale almost
linearly with the cores of a machine and with the elements of a scheduler's array job.
It starts the tasks of a manifest, gives each its own folder and run log, and gathers one
summary in the manifest's order. This page owns the manifest format, the
[scan tables](#task-farm-scan) (a bond, an equation-of-state or a displacements scan without
a task per point) and the array-job template; [the command reference](#cli-farm) has the
flags.

A farm runs ordinary `mandacaru` commands, so a task can set only the options of
[the command line](../reference/cli.md). Anything else (an active space, an
optimizer, a device) needs a script of your own around `Mandacaru(...)`.

(task-farm-manifest)=
## The manifest

A manifest is a JSON or TOML file with a `defaults` table and a `tasks` list. A task is
the defaults overridden by its own keys. The keys are the flags of the command with
`_` for `-` (`grid_spacing`, `memory_mb`; the dashed spelling is accepted too):

| Key | Meaning |
| --- | --- |
| `name` | A label for the summary; the default is the geometry file's stem. Only in a task. |
| `geometry` | Geometry file, relative to the manifest. |
| `method`, `xc`, `basis`, `grid_spacing`, `precision`, `crystal_orbitals` | The options of the same name. |
| `parallelization` | The processor layout as a string (`"threads=2"`); at most the threads of a worker. |
| `memory_mb` | The task's memory budget in MiB. Without it a task gets an equal share of the node. |
| `forces` | `true` also computes forces. |
| `load_hamiltonian`, `load_crystal` | A cached problem, relative to the manifest. |
| `save_hamiltonian` | Written inside the task's own folder, so two tasks never collide. |

`output` and `txt` are the farm's: each task writes `report.json` and `run.log` in its
folder. An unknown key, an option the command would refuse, or a task without a
geometry or a cached problem is refused by name before any task starts.

```json
{"defaults": {"method": "rhf", "grid_spacing": 0.35, "memory_mb": 1024},
 "tasks": [{"geometry": "h2_0.60.json"},
           {"geometry": "h2_0.74.json", "forces": true},
           {"geometry": "h2_0.90.json", "name": "stretched"}]}
```

```toml
[defaults]
method = "rhf"
grid_spacing = 0.35
memory_mb = 1024

[[tasks]]
geometry = "h2_0.60.json"

[[tasks]]
geometry = "h2_0.74.json"
forces = true
```

## On one machine

```bash
mandacaru farm scan.json --workers 4 --out scan.farm
```

`--workers W` tasks run at once, each on `cores / W` threads
(`MANDACARU_NUM_THREADS` of its process), so the farm never uses more threads than the
machine has. `--threads T` sets the threads of each worker instead; `W * T` above the
cores is refused, and so is a `--workers` above the cores. A task whose
`parallelization` asks for more processors than its worker has is refused too.

Memory is checked before anything starts. The `W` largest `memory_mb` values must fit in
the machine's memory (`--node-memory-mb` sets another figure, such as the share a
scheduler gave the job); otherwise the farm stops and names the sum and the node. A
task without `memory_mb` is given the node's memory divided by `W`.

Each task has its folder `scan.farm/0000-NAME/`:

| File | Content |
| --- | --- |
| `report.json` | The JSON report of the run ([the command reference](../reference/cli.md)). |
| `run.log` | The text run log of the calculation. |
| `stdout.log`, `stderr.log` | What the process printed; a failed task's traceback is here. |
| `status.json` | The exit code (a negative code is the signal that killed it), the seconds, the threads and the memory the task had. |

The summary is `summary.json` (one entry per task, with the status `ok`, `failed` or
`missing`, the energy, the exit code and the log paths) and `summary.txt`, the table the
command prints. This one is a farm of three H2 tasks (RHF, grid spacing 0.5) whose
second names a geometry file that does not exist:

```text
task  name  status  exit  energy_ev     converged  seconds
0     a     ok      0     -24.48716114  true       0.1
1     bad   failed  1     -             -          0.1
2     h2    ok      0     -24.48716114  true       0.1
2 of 3 tasks finished
task 1 (bad) failed with exit code 1; stderr: /scratch/m.farm/0001-bad/stderr.log; run log: /scratch/m.farm/0001-bad/run.log
```

The rows are in the manifest's order whatever order the tasks finished in. A failed task is
reported with its exit code and log paths and never stops the others; the command exits 1
when any task did not finish, 0 otherwise.

`examples/task_farms/` holds a bond-scan manifest and a script that runs it.

(task-farm-scan)=
## A scan

A scan of one coordinate is a manifest with a `scan` table in place of the `tasks` list: no
geometry per point to write. The farm expands the table into one task per point, in scan
order, when it reads the manifest, so `--task I`, `--gather` and an array job read the same
points. The geometry arithmetic (the points of a range, the displaced atoms, the scaled cell)
is done natively, and each task runs on its own `geometry.json` inside its folder.

`scan` takes the base geometry (a `.json` geometry file, relative to the manifest, that
every point starts from) and the points, given as `values = [...]` or as a range, `start`,
`stop` and `count` (both ends included, evenly spaced, `count` from 2 to 10000). The
`defaults` hold the options of every point; they may not name a geometry or a cached
problem, since each point has its own geometry.

**A bond scan** (`kind = "bond"`) sets the distance of the pair `atoms = [i, j]`, in the unit
of the geometry file (angstrom unless it says otherwise). Atom `j` moves along the line from
`i` to `j`; every other atom stays. To move a fragment rigidly instead, list the atoms that
travel with `j` in `move` (it must hold `j` and never `i`; the default is `[j]`). The
`h2.json` of this scan is the H2 molecule of [the command reference](../reference/cli.md), at
0.74 angstrom in a 6 angstrom box:

```json
{"numbers": [1, 1],
 "positions": [[3.0, 3.0, 2.63], [3.0, 3.0, 3.37]],
 "cell": [[6, 0, 0], [0, 6, 0], [0, 0, 6]]}
```

```toml
[defaults]
method = "rhf"
basis = "PAW-LCAO"
grid_spacing = 0.35
memory_mb = 1024

[scan]
kind = "bond"
geometry = "h2.json"
atoms = [0, 1]
start = 0.5
stop = 2.5
count = 5
```

Gaussian bases on a coarse grid do not resolve the nuclear cusp, so use
PAW-LCAO for scans ([which model to use](#forces-model); the PAW-LCAO set
must be reachable, see [the PAW libraries](pseudopotentials.md)).

**An equation-of-state scan** (`kind = "eos"`) multiplies the cell and the atomic
positions by each scale factor `values = [0.96, 1.0, 1.04]` (or a range), so the fractional
coordinates stay and the volume is the scale cubed times the original:

```json
{"defaults": {"method": "dft", "xc": "lda", "basis": "PAW-LCAO", "grid_spacing": 0.35,
              "memory_mb": 2048},
 "scan": {"kind": "eos", "geometry": "si2.json", "values": [0.98, 1.0, 1.02]}}
```

where `si2.json` is the two-atom silicon cell (the PAW-LCAO set must be reachable, see
[the PAW libraries](pseudopotentials.md)):

```json
{"numbers": [14, 14],
 "positions": [[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]],
 "cell": [[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]],
 "pbc": [true, true, true]}
```

**A displacements scan** (`kind = "displacements"`) is the finite-difference set of a
geometry, for a supercell whose force constants you want: each of the `N` atoms moved by
`+step` and by `-step` along x, y and z, so `6 N` tasks, in the order atom, axis (x, y, z),
plus before minus (`atom0_x_plus`, `atom0_x_minus`, `atom0_y_plus`, ...). `step` is one number
in the unit of the geometry file, and it replaces `values` and the range. The geometry is the
cell to differentiate: the farm builds no supercell. Every task runs with forces
(`forces = true`), whatever the `defaults` say:

```json
{"defaults": {"method": "dft", "xc": "lda", "basis": "PAW-LCAO", "grid_spacing": 0.35,
              "memory_mb": 2048},
 "scan": {"kind": "displacements", "geometry": "si2.json", "step": 0.01}}
```

A point that cannot be built (an atom index outside the geometry, two coincident atoms, a
non-positive distance, scale or step, `values` together with a range, a key of another kind
of scan, both `tasks` and `scan`) is refused by name before any task starts.

```bash
mandacaru farm scan.toml --workers 4 --out scan.farm
```

Each point has its folder `scan.farm/0003-distance_2/`, named by the scanned quantity
(`distance` or `scale`) and its value, with the files above and its `geometry.json`. The
gather also writes `scan.csv`, one table in scan order. This is the scan above (H2, RHF,
PAW-LCAO with `"size": "SZ"` (the default size is DZP, so these energies are those of
a manifest that names `SZ`), grid spacing 0.35), energies in eV with all their digits:

```text
index,distance,energy_ev,converged,status,exit_code,run_log
0,0.5,-24.915903298449102,true,ok,0,0000-distance_0.5/run.log
1,1.0,-29.119975594229608,true,ok,0,0001-distance_1/run.log
2,1.5,-27.06652809388638,true,ok,0,0002-distance_1.5/run.log
3,2.0,-24.940770889109626,true,ok,0,0003-distance_2/run.log
4,2.5,-23.376262270112385,true,ok,0,0004-distance_2.5/run.log
```

A failed point is a row with its exit code and an empty energy (`2,1.5,,,failed,1,...`),
and a point that left no result is a row with status `missing`: no point is dropped. The
table holds no timing and
its log paths are relative to the farm's folder, so the same scan gives the same table, bit
for bit, with `--workers 1` or `--workers 4`, or as an array job.

A displacements point has its folder `scan.farm/0004-atom0_z_plus/` (the index and the name
above), and the gather writes `displacements.csv` in place of `scan.csv`: the atom, the axis
and the sign of the displacement, its `step`, the same outcome columns as `scan.csv`, then the
force on every atom at that geometry, `force_<atom>_<axis>`, in eV/angstrom with all their
digits (blank for a run that failed or left no result; the row keeps its exit code).
`summary.json` also holds each task's `forces_ev_per_angstrom` (`null` for a run without
forces). This is the silicon scan above (two atoms, 12 tasks, run with `"size": "SZ"`); the first two rows, the plus
and the minus displacement of atom 0 along x, are restoring forces on the displaced atom:

```text
index,atom,axis,sign,step,energy_ev,converged,status,exit_code,run_log,force_0_x,force_0_y,force_0_z,force_1_x,force_1_y,force_1_z
0,0,x,1,0.01,-195.26656763995396,true,ok,0,0000-atom0_x_plus/run.log,-0.3944535192129972,-0.0,-0.0,0.39376525915630495,-0.0,-0.0
1,0,x,-1,0.01,-195.26656763995217,true,ok,0,0001-atom0_x_minus/run.log,0.3944535278683058,-0.0,-0.0,-0.3937652504996611,-0.0,-0.0
```

As an array job the displacements are the elements `0` to `6 N - 1` (`--array 0-11` here).

**A quantum dissociation curve** needs nothing more: a task takes the `method` of the
command, so a bond scan whose `defaults` say `method = "adapt-vqe"` and `basis = "PAW-LCAO"`
is the dissociation curve of that method in that basis, one process per distance, and
`scan.csv` holds its energies (on the grid of 0.35 angstrom above, the H2 minimum of this
minimal-basis model lies near 0.9 angstrom). The
cost rules of [the measurement guide](measurement_cost.md) apply to each task as to a
single run; the farm adds no hardware path (a task is a `mandacaru` command, so only the
local simulation runs here).

The farm stops at the tables: it does not fit an equation of state or a potential curve,
and it does not turn forces into force constants or phonons. Fit the columns of `scan.csv`
with a tool of your choice. A native consumer of `displacements.csv` is not written yet; the
central difference it would take is `-(F+ - F-) / (2 step)`, where `F+` and `F-` are the
force components `force_i_a` of the plus and the minus row of the displaced coordinate.

**What a farm does not run.** Born effective charges are not a farm workflow: they come from
the polarization of each perturbed crystal, the perturbed runs reuse the discretization and the
ground state of one calculation (`Mandacaru.get_born_effective_charges`, one native call), and
the report of a task carries no polarization. An architecture search is not one either: the
command has no seed or replica option, the replicas of a search already run in parallel inside
one process, and a task inherits the environment, so with `MANDACARU_PROPOSAL_DATA` set every
task would record into that one store at once. A manifest whose `defaults` or any task names
`method = "vasqa"`, `"valsqa"`, `"subspace-vasqa"` or `"subspace-valsqa"` is refused by name
when the farm reads it, before the output folder exists; run the search with
`Mandacaru(method=...)` and its `seed=` and `replicas=`.

(task-farm-array)=
## On a cluster: a scheduler's array job

The same manifest runs as an array job. Element `i` runs task `i`, and a last step
builds the summary from the finished folders; the summary has the same format as on one
machine. The elements share the output folder, which must be on storage every node sees.
A scan is the same array, one element per point: `--array 0-4` for the five points of the
bond scan above, and each element writes its own `geometry.json` in its own folder, so the
elements never touch one another's files.

Every scheduler names the element's index in an environment variable
(`SLURM_ARRAY_TASK_ID`, `PBS_ARRAY_INDEX`, `SGE_TASK_ID`, `LSB_JOBINDEX`), and some count
from 1. The template reads it into `ARRAY_INDEX` and subtracts the first index:

```bash
#!/bin/bash
# Array job: one task per element, each on its own CPUs and memory.
#SCHEDULER --array 0-6                # N tasks: the indices 0 to N-1
#SCHEDULER --cpus-per-task 4          # threads of one task
#SCHEDULER --mem 8G                   # memory of one task
#SCHEDULER --time 01:00:00

source activate mandacaru                         # the environment with Mandacaru
export MANDACARU_PAW_PATH=/shared/mandacaru-paw   # only for PAW-LCAO tasks
MANIFEST=$HOME/h2_scan/scan.json
OUT=$HOME/h2_scan/farm                            # on shared storage

ARRAY_INDEX=${SLURM_ARRAY_TASK_ID}                # your scheduler's variable
FIRST_INDEX=0                                     # 1 if the scheduler counts from 1
export MANDACARU_NUM_THREADS=4                    # equal to the CPUs of one task

mandacaru farm "$MANIFEST" --out "$OUT" \
    --task $(( ARRAY_INDEX - FIRST_INDEX )) --node-memory-mb 8192
```

With one task per element, `--task I` runs that task alone on the job's threads
(`MANDACARU_NUM_THREADS`, or `--threads`), and `--node-memory-mb` is the job's memory: set
both to what the scheduler granted. The gather step is a second, small job that starts
when the whole array has ended, whether or not an element failed:

```bash
#!/bin/bash
#SCHEDULER --dependency afterany:ARRAY_JOB_ID    # the dependency form of your scheduler
mandacaru farm "$HOME/h2_scan/scan.json" --out "$HOME/h2_scan/farm" --gather
```

The gather prints the table, writes `summary.json` and `summary.txt`, and reports a task
that left no result (killed by the walltime, or never run) as `missing` with its log
paths. It runs nothing, so it can also be rerun from a login node. To redo failed
elements, resubmit only those indices: a rerun of task `i` replaces its folder's files.
