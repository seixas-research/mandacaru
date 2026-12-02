(task-farms)=
# Task farms: many independent calculations at once

A scan of bond lengths, a set of finite-difference displacements or a list of
structures is many independent calculations. `mandacaru farm` runs them as
separate processes, one native context each, so they share nothing and scale almost
linearly with the cores of a machine and with the elements of a scheduler's array job.
It starts the tasks of a manifest, gives each its own folder and run log, and gathers one
summary in the manifest's order. This page owns the manifest format and the array-job
template; [the command reference](#cli-farm) has the flags.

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

## A scan

A short script writes the geometries and the manifest, then runs the farm. The scan
itself is nothing but the list of geometries:

```python
import json
import subprocess
from pathlib import Path

folder = Path("h2_scan")
folder.mkdir(exist_ok=True)
tasks = []
for tenths in range(6, 13):
    distance = tenths / 10                       # angstrom
    path = folder / f"h2_{distance:.1f}.json"
    path.write_text(json.dumps({
        "numbers": [1, 1],
        "positions": [[3, 3, 3 - distance / 2], [3, 3, 3 + distance / 2]],
        "cell": [[6, 0, 0], [0, 6, 0], [0, 0, 6]]}))
    tasks.append({"geometry": path.name})
(folder / "scan.json").write_text(json.dumps({
    "defaults": {"method": "rhf", "grid_spacing": 0.35, "memory_mb": 1024},
    "tasks": tasks}))

subprocess.run(["mandacaru", "farm", str(folder / "scan.json"),
                "--workers", "4", "--out", str(folder / "farm")])
summary = json.loads((folder / "farm" / "summary.json").read_text())
for task in summary["tasks"]:
    print(task["name"], task["energy_ev"])
```

(task-farm-array)=
## On a cluster: a scheduler's array job

The same manifest runs as an array job. Element `i` runs task `i`, and a last step
builds the summary from the finished folders; the summary has the same format as on one
machine. The elements share the output folder, which must be on storage every node sees.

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
