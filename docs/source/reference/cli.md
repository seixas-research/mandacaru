# Command line

The `mandacaru` command runs one native calculation and prints the result as JSON.
It is a thin adapter over the same `Mandacaru` calculator: every flag below sets one
constructor option, and every other option keeps its Python default. For anything
else (a text log, an active space, an optimizer, hardware), write a short script.

```bash
mandacaru --version
mandacaru --help
```

## A first run

The geometry is a JSON file with `numbers`, `positions` and `cell` (angstrom, one
row per atom and one row per cell vector), and optionally `pbc`, `units` and
`magnetic_moments`:

```json
{"numbers": [1, 1],
 "positions": [[3.0, 3.0, 2.63], [3.0, 3.0, 3.37]],
 "cell": [[6, 0, 0], [0, 6, 0], [0, 0, 6]]}
```

```bash
mandacaru h2.json --grid-spacing 0.35
```

```text
{
  "energy_ev": -25.87060596308835,
  "converged": true,
  "method": "dft"
}
```

The report has three keys: `energy_ev`, `converged` (the calculation's success flag)
and `method`. With `--forces` it gains `forces_ev_per_angstrom`, one row per atom.
`--output FILE` writes the same JSON to a file and still prints it.

## Flags

| Flag | Default | Sets |
| --- | --- | --- |
| `geometry` (positional) | none | Geometry JSON, or any file ASE can read (needs the `ase` extra). Optional with `--load-hamiltonian` or `--load-crystal`. |
| `--method` | `dft` | `method`: one of `rhf`, `uhf`, `ghf`, `dft`, `vqe`, `adapt-vqe`, `subspace-vqe`, `subspace-adapt-vqe`, `vasqa`, `valsqa`, `subspace-vasqa`, `subspace-valsqa`. See [the methods table](#methods-table). |
| `--xc` | `lda` for `dft` | `xc`: `lda`, `pbe`, `reg-pbe`, `rpbe`, `pbesol`, `r2scan`, `hse06`, `b3lyp`, `pbe0`, `b2plyp`, `pbe0-dh`, `hse06-dh`, `pbe+rvv10`, `r2scan+rvv10` or `hse06+rvv10`. Only `dft` uses it; with another method the calculator raises `ValueError` ("does not use: xc"). |
| `--basis` | `NAO-AE` | `basis`, as a name only (`NAO-AE`, `PAW-LCAO`, a Gaussian recipe such as `STO-3G`). A basis with options needs the Python interface. |
| `--grid-spacing` | `0.2` | `grid_spacing`, in angstrom. |
| `--precision {float64,float32}` | `float64` | `precision` ([options](#options-reference)). |
| `--parallelization kpts=K,bands=B,threads=T` | `threads` automatic | `parallelization`: the processor layout, `K * B * T` processors. Keys are comma-separated `KEY=N` pairs, each at most once; a missing key is 1. Not passed, the calculation runs on `{"threads": n}`, `n` from `MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then the hardware. The keys and values are checked by the calculator ([Parallel layout](#dft-parallel-layout)). |
| `--memory-mb` | `32768` | The calculation's memory budget in mebibytes (`resources["memory_limit_bytes"]`). |
| `--forces` | off | Also compute forces (`calculate` with the `forces` property). |
| `--load-hamiltonian FILE` | none | `load_hamiltonian`: solve a cached qubit Hamiltonian; no geometry is needed. |
| `--save-hamiltonian FILE` | none | `save_hamiltonian`: write the Hamiltonian the run builds. |
| `--load-crystal FILE` | none | `load_crystal`: solve a cached crystal; no geometry is needed. |
| `--crystal-orbitals {k-space,real-space}` | not passed | `crystal_orbitals` of a quantum method on a crystal. The calculator's default is `k-space` (complex Bloch orbitals with momentum-conserving excitations); `real-space` solves the Born-von Karman supercell in real orbitals. Not passed, the calculator's own default and refusals apply. |
| `--output FILE` | none | Write the JSON report to `FILE`. |
| `--txt FILE` | none | `txt`: write the calculation's text run log to `FILE`. Without it the command writes no run log. |
| `--version`, `-h` | | Print the version, or the usage. |

Two defaults differ from the Python class. The command runs `dft` with `lda`, while
`Mandacaru()` defaults to `adapt-vqe`; a quantum run from the shell therefore needs
`--method`. And the command passes `txt=` only with `--txt FILE`, so it writes no run log
unless asked ([the log format](#run-log-reference) is the one written).

## More examples

Hartree-Fock energy and forces into a file:

```bash
mandacaru h2.json --method rhf --grid-spacing 0.35 --forces --output rhf.json
```

Cache the qubit Hamiltonian of a mean-field run, then solve it with ADAPT-VQE
without a geometry:

```bash
mandacaru h2.json --method rhf --grid-spacing 0.35 --save-hamiltonian h2_ham.json
mandacaru --method adapt-vqe --load-hamiltonian h2_ham.json
```

The second command reports `-26.018025475613708` eV for this H2 geometry.

Limit threads and memory:

```bash
mandacaru h2.json --method rhf --grid-spacing 0.35 --parallelization threads=2 --memory-mb 1024
```

Solve a crystal saved earlier with `save_crystal=` (see
[the DFT guide](../guide/dft.md)):

```bash
mandacaru --load-crystal si.json
```

The command has no k-mesh flag, so the `kpts` level of `--parallelization` (groups of
k-point tasks) applies to a crystal whose mesh comes from `--load-crystal`; a request for
more groups than the crystal has k-point tasks raises and names the largest that fits.

(cli-farm)=
## Many calculations: `mandacaru farm`

`mandacaru farm MANIFEST` runs the independent calculations listed in a JSON or TOML
manifest, each as its own `mandacaru` process and folder, and prints one summary in the
manifest's order. It is a mode of the command, chosen by the word `farm` first (a
geometry file literally named `farm` is written `./farm`); every other call keeps the
usage above. The manifest, the folders, the cluster form and a scan example are in
[the task farm guide](#task-farms).

| Flag | Default | Effect |
| --- | --- | --- |
| `MANIFEST` (positional) | required | A `.json` or `.toml` file: a `defaults` table and a `tasks` list of the options above, or a `scan` table (a bond-length, equation-of-state or displacements scan) in place of `tasks`. |
| `--out DIR` | `./MANIFEST-NAME.farm` | The folder of the task folders (`0000-NAME/`, ...), `summary.json` and `summary.txt`; a scan also gets `scan.csv` (`displacements.csv`, with the forces, for a displacements scan). |
| `--workers W` | `1` | Tasks that run at once, at most the machine's cores. Each runs on `cores / W` threads. |
| `--threads T` | `cores / W` | Threads of each worker; `W * T` above the cores is refused. |
| `--node-memory-mb M` | the machine's memory | The memory the farm may use. The `W` largest `memory_mb` of the tasks must fit in it, or the farm refuses by name. |
| `--task I` | none | Run only task `I` (counted from 0), for one element of a scheduler's array job. Its threads are `--threads`, else `MANDACARU_NUM_THREADS`, else all the cores. |
| `--gather` | off | Run nothing: build the summary from the task folders. A task with no result is reported as `missing`. |

A farm exits 0 when every task finished and 1 when any did not (the others still run);
a refused manifest or layout exits 2 before anything starts.

## What the command refuses

- No geometry and no cached problem: `error: provide geometry or a cached problem`.
- An ASE file with no unit cell, such as a plain `.xyz`, fails with
  `ValueError: molecular integration requires a nondegenerate cell or an explicit grid`.
  Mandacaru always needs the cell: it is the box the grid is cut from. Use the JSON
  form, or an extended-XYZ file whose comment line carries `Lattice="..."`.
- A geometry is read as JSON only when its name ends in `.json`; any other suffix
  goes through ASE.
- A flag outside the table, including a dry-run flag, is an `unrecognized arguments`
  error. To estimate the register of a molecule without running it, call
  `estimate_qubits` ([API reference](../api.md)).

## Other commands

The package installs one more command, `mandacaru-paw`, which records and checks
where the PAW-LCAO datasets live. Give it at least one action; they run in the order
`--set`, `--status`.

| Flag | Effect |
| --- | --- |
| `--set DIR` | Record `DIR`, a checkout of `mandacaru-paw`, as `MANDACARU_PAW_PATH` in `~/.zshrc` or `~/.bashrc`, asking before it replaces a different value. |
| `--status` | Draw a table of every dataset set each library variable reaches. The exit status is 1 while the library is unset or not a folder. |
| `--color {auto,always,never}` | Color the status table (default: only on a terminal with `NO_COLOR` unset). |

A shell that does not read `~/.zshrc` (a script runner, for instance) needs
`MANDACARU_PAW_PATH` on its command line. The datasets themselves are described in
[the installation page](../installation.md) and
[the pseudopotential guide](../guide/pseudopotentials.md).
