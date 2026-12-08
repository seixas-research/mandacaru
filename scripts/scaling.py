#!/usr/bin/env python
"""Strong-scaling profiler: one case, 1, 2 and 4 threads, three repetitions, a Markdown table.

It does no numerics. It writes a small driver for each case (a ``Mandacaru(...)`` calculation
of the registry below), launches it in its own process, and reads what the run reports: the
driver's own phase clocks, the native stage clocks of the calculation's context, and the
``[PERFORMANCE]`` block of the run log (the processor layout, the context's reservation peak,
the most workers that ran at once, the process peak memory).

Usage (a campaign, the whole script under the one heavy-job lock; the script never takes the
lock itself, so it must not be launched inside it twice)::

    heavy.sh scaling python scripts/scaling.py --cases h2o_paw_lda,si_pbe_4x4x4
    python scripts/scaling.py --list              # the registry with the expected one-thread seconds
    python scripts/scaling.py --smoke             # one tiny run at 1 and 2 threads: the plumbing only

Options: ``--cases a,b`` (default: every case), ``--threads 1,2,4``, ``--reps 3``, ``--eight`` (also
8 threads, reported apart and marked uneven: the machine has 4 performance and 4 efficiency
cores), ``--retries 1`` (reruns of a repetition discarded as loaded, then it is reported as loaded), ``--settle 90`` (seconds a
run may wait for the load to fall), ``--timeout 600``, ``--scratch DIR``, ``--out FILE`` and
``--python`` (the interpreter, which must be the ``mandacaru`` environment's).

What one run is:

* The thread count is ``MANDACARU_NUM_THREADS`` (``OMP_NUM_THREADS`` is set to the same value,
  so a threaded SDK underneath obeys it too). The drivers pass no ``parallelization=``: the
  calculation takes the ``auto`` layout, whose width is that variable. The driver reports the
  context's worker count and the run is **invalid** unless it equals the request (a run on
  another width would be a wrong point of the curve).
* Its working directory is a fresh folder under the scratch directory (default
  ``~/mandacaru-runs/scaling``, never inside the repository) with ``TMPDIR`` set inside it, so
  nothing is written beside the sources. The driver is the only file kept there beside the
  run log and the captured output; the rest is deleted after each run.
* The 1-minute load average is read before and after. A run is **loaded**, and discarded,
  when either reading exceeds 1.5 plus the threads it used (the run's own threads are in the
  allowance). Before a run the script waits up to ``--settle`` seconds for the load to fall
  under that line, then runs anyway and discards the result if it stayed over. A discarded run
  is rerun, up to ``--retries`` times, and counted in the table: wall times taken while
  another job runs are not reported. The line allows 1.5 of foreign load above the machine's
  own: a desktop's baseline (``--baseline``, measure it with nothing running) belongs in it, or
  every one-thread run of a busy desktop is discarded; a thread count with no valid run is
  reported from its loaded runs and marked ``(loaded)``.
* Each run folder keeps ``driver.py``, ``output.txt`` (the run log), ``stdout.txt`` and
  ``stderr.txt`` under the scratch directory; delete the folders when the table is written.

What the table says. Per case and thread count: the median of the valid runs, the spread
(minimum to maximum), the speedup ``T(1) / T(p)`` of the medians and the efficiency
``T(1) / (p T(p))``; then the same for each phase the driver timed, then the median seconds of
each native stage with its share of the one-thread time. A native stage is exclusive wall time
(the stages inside it are not counted twice), measured by the driving thread only; what no
stage names is in the phase total. Speedups and efficiencies are strong scaling of this
machine (named in the table's heading): above its performance cores the efficiency cores make
the times uneven, so 8 threads is a separate section and never enters an Amdahl fit. Every figure is
labeled by the tier it was taken on (local) and is measured, not predicted.

The expected one-thread seconds of the registry are estimates from the size of each case, kept
under about 60 s by the choice of grid spacing, basis and mesh; the first campaign replaces
them with the measured ones.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path.home() / "mandacaru-runs" / "scaling"
CORE_THREADS = (1, 2, 4)
UNEVEN_THREADS = 8
#: A run is loaded when the 1-minute load exceeds this plus its own threads.
LOAD_MARGIN = 1.5
#: The machine's own load with nothing of ours running (``--baseline``): a desktop's browser and
#: indexers. A run is loaded above margin + baseline + threads.
BASELINE = 0.0
RESULT_TAG = "SCALING_RESULT "
KEPT_FILES = ("driver.py", "output.txt", "stdout.txt", "stderr.txt")

DRIVER_HEAD = '''\
import json
import resource
import sys
import time
from contextlib import contextmanager

PHASES = {}


@contextmanager
def phase(name):
    start = time.perf_counter()
    try:
        yield
    finally:
        PHASES[name] = PHASES.get(name, 0.0) + time.perf_counter() - start

'''

DRIVER_TAIL = '''
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print("%s" + json.dumps({
    "phases": PHASES,
    "native_stages": dict(calc.context.stage_seconds()),
    "workers": calc.context.workers,
    "rss_MiB": peak / 2 ** 20 if sys.platform == "darwin" else peak / 1024,
}))
''' % RESULT_TAG


@dataclass(frozen=True)
class Case:
    name: str
    description: str
    #: Estimated seconds at one thread [E]: replaced by the measured ones after a campaign.
    expected_s: float
    #: The driver body: it defines ``calc`` (the calculator) and times each call with ``phase``.
    body: str
    smoke: bool = False


def _molecule(formula, xc, size, spacing, *, forces=True, vacuum=3.0):
    return f'''\
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("{formula}")
atoms.center(vacuum={vacuum})
calc = atoms.calc = Mandacaru(method="dft", xc="{xc}", txt="output.txt",
                              basis={{"name": "PAW-LCAO", "size": "{size}"}}, grid_spacing={spacing})
with phase("energy"):
    atoms.get_potential_energy()
''' + ('''with phase("forces"):
    atoms.get_forces()
''' if forces else "")


def _crystal(element, structure, a, xc, size, spacing, mesh, *, smearing=None, forces=False):
    smearing_option = "" if smearing is None else f", smearing={smearing!r}"
    return f'''\
from ase.build import bulk
from mandacaru import Mandacaru

atoms = bulk("{element}", "{structure}", a={a})
calc = atoms.calc = Mandacaru(method="dft", xc="{xc}", txt="output.txt",
                              basis={{"name": "PAW-LCAO", "size": "{size}"}}, grid_spacing={spacing},
                              kpts={{"size": {mesh}, "gamma": True}}{smearing_option})
with phase("energy"):
    atoms.get_potential_energy()
''' + ('''with phase("forces"):
    atoms.get_forces()
''' if forces else "")


#: The H2 chain of the Wannier tests: two hydrogens 1.4 Bohr apart along a 6 x 8 x 8 Bohr cell.
H2_CHAIN = '''\
from ase import Atoms
from mandacaru import Mandacaru

BOHR = 0.529177210903
atoms = Atoms("H2", positions=[[2.3 * BOHR, 4.0 * BOHR, 4.0 * BOHR], [3.7 * BOHR, 4.0 * BOHR, 4.0 * BOHR]],
              cell=[6.0 * BOHR, 8.0 * BOHR, 8.0 * BOHR], pbc=True)
calc = atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                              grid_spacing=0.4 * BOHR, kpts={"size": (1, 1, 1), "gamma": True}, txt="output.txt")
with phase("energy"):
    atoms.get_potential_energy()
with phase("wannier"):
    chain = calc.wannier(2, guess=calc.atoms.positions, kpts={"size": (3, 1, 1), "gamma": True})
with phase("crpa downfold"):
    chain.downfold([0], screening="crpa", screening_cutoff=2.0)
'''

MPS_VQE = '''\
from mandacaru import Mandacaru
from mandacaru.core.mapping import Fermion

ORBITALS = 8     # 16 qubits
terms = {}
for p in range(ORBITALS):
    for spin in (0, 1):
        i = p + spin * ORBITALS
        terms[((i, True), (i, False))] = 0.2 * (p + 1)
for p in range(ORBITALS - 1):
    for spin in (0, 1):
        i, j = p + spin * ORBITALS, p + 1 + spin * ORBITALS
        terms[((i, True), (j, False))] = -0.3
        terms[((j, True), (i, False))] = -0.3
for p in range(3):
    terms[((p, True), (p + ORBITALS, True), (p + ORBITALS, False), (p, False))] = 0.5
calc = Mandacaru(method="vqe", hamiltonian=Fermion(terms), n_spatial_orbitals=ORBITALS,
                 num_particles=(2, 2), atomic_units=True, trace=False, shots=64, device="AER_mps",
                 optimizer={"method": "COBYLA", "maxiter": 6, "maxfev": 6},
                 backend_options={"max_bond_dimension": 16, "seed": 5},
                 measurement_budget={"observables": 500_000, "bases": 100_000})
with phase("vqe"):
    calc.run()
'''

#: Two ADAPT steps on 8 qubits, sampled on the local matrix-product-state simulator: the first
#: step's pool gradients are exact from Pauli terms, the second's are measured, so the
#: commutators of the pool are formed for the device.
MPS_ADAPT = MPS_VQE.replace("ORBITALS = 8     # 16 qubits", "ORBITALS = 6     # 12 qubits").replace(
    'method="vqe", hamiltonian', 'method="adapt-vqe", pool="fermionic", max_iterations=3, hamiltonian').replace(
    'phase("vqe")', 'phase("adapt")')

CASES = (
    Case("h2o_paw_lda", "H2O, PAW-LCAO DZP, LDA, grid 0.2 A, energy and forces", 20.0,
         _molecule("H2O", "lda", "DZP", 0.2)),
    Case("h2o_paw_pbe", "H2O, PAW-LCAO DZP, PBE, grid 0.2 A, energy and forces", 20.0,
         _molecule("H2O", "pbe", "DZP", 0.2)),
    Case("ch4_paw_lda", "CH4, PAW-LCAO DZP, LDA, grid 0.2 A, energy and forces", 45.0,
         _molecule("CH4", "lda", "DZP", 0.2)),
    Case("ch4_paw_pbe", "CH4, PAW-LCAO DZP, PBE, grid 0.2 A, energy and forces", 45.0,
         _molecule("CH4", "pbe", "DZP", 0.2)),
    Case("benzene_hao_rhf", "benzene, HAO, RHF (Cholesky from the grid), grid 0.18 A", 15.0, '''\
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("C6H6")
atoms.center(vacuum=2.5)
calc = atoms.calc = Mandacaru(method="rhf", basis="HAO", grid_spacing=0.18, txt="output.txt")
with phase("energy"):
    atoms.get_potential_energy()
'''),
    Case("h2o_hao_rhf", "H2O, HAO, RHF (Cholesky from the grid), grid 0.2 A", 5.0, '''\
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("H2O")
atoms.center(vacuum=3.0)
calc = atoms.calc = Mandacaru(method="rhf", basis="HAO", grid_spacing=0.2, txt="output.txt")
with phase("energy"):
    atoms.get_potential_energy()
'''),
    Case("benzene_nao_rhf", "benzene, NAO SZ (radial solves of the basis), RHF, grid 0.2 A", 20.0, '''\
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("C6H6")
atoms.center(vacuum=2.5)
calc = atoms.calc = Mandacaru(method="rhf", basis={"name": "NAO", "size": "SZ"}, grid_spacing=0.2,
                              txt="output.txt")
with phase("energy"):
    atoms.get_potential_energy()
'''),
    Case("bda_paw_lda", "1,4-benzenediamine (16 atoms), PAW-LCAO SZ, LDA, grid 0.2 A, energy", 60.0,
         _molecule("BDA", "lda", "SZ", 0.2, forces=False)),
    Case("si_pbe_4x4x4", "Si diamond, PAW-LCAO SZ, PBE, 4x4x4 Gamma mesh, energy and forces", 50.0,
         _crystal("Si", "diamond", 5.43, "pbe", "SZ", 0.3, (4, 4, 4), forces=True)),
    Case("al_pbe_4x4x4", "Al fcc, PAW-LCAO DZP, PBE, grid 0.22 A, 4x4x4 Gamma mesh, Fermi-Dirac 0.1 eV", 30.0,
         _crystal("Al", "fcc", 4.05, "pbe", "DZP", 0.22, (4, 4, 4),
                  smearing={"method": "fermi-dirac", "width": 0.1})),
    Case("h2_chain_crpa", "H2 chain, LDA SZ, Wannier functions on a 3x1x1 mesh, cRPA downfold", 30.0,
         H2_CHAIN),
    Case("si_dielectric_3x3x3", "Si diamond, LDA SZ, 3x3x3 mesh, dielectric function (RPA, local fields)", 45.0,
         _crystal("Si", "diamond", 5.43, "lda", "SZ", 0.3, (3, 3, 3),
                  smearing={"method": "fermi-dirac", "width": 0.01}) + '''\
with phase("dielectric function"):
    calc.get_dielectric_function([float(e) for e in range(1, 21)], damping=0.2)
'''),
    Case("si_realtime_2x2x2", "Si diamond, LDA SZ, 2x2x2 mesh, real-time propagation (20 steps of 0.01 fs)", 45.0,
         _crystal("Si", "diamond", 5.43, "lda", "SZ", 0.3, (2, 2, 2),
                  smearing={"method": "fermi-dirac", "width": 0.01}) + '''\
with phase("real time"):
    calc.get_real_time(duration=0.2, time_step=0.01, direction="x")
'''),
    Case("adapt_vqe_lih", "ADAPT-VQE, LiH, PAW-LCAO SZ, qeb pool, state vector (6 operators)", 20.0, '''\
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("LiH")
atoms.center(vacuum=3.0)
calc = atoms.calc = Mandacaru(method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.15,
                              pool="qeb", max_iterations=15, convergence={"gradient": 1e-5}, txt="output.txt")
with phase("energy"):
    atoms.get_potential_energy()
'''),
    Case("adapt_vqe_h2o", "ADAPT-VQE, H2O, HAO, frozen core, fermionic pool, state vector (10 operators)", 50.0, '''\
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("H2O")
atoms.center(vacuum=3.0)
calc = atoms.calc = Mandacaru(method="adapt-vqe", basis="HAO", grid_spacing=0.2, pool="fermionic",
                              active_space={"frozen": "auto"}, max_iterations=20,
                              convergence={"gradient": 1e-5}, txt="output.txt")
with phase("energy"):
    atoms.get_potential_energy()
'''),
    Case("vqe_16q_shots_mps", "VQE, 16 qubits, 64 shots, COBYLA 6 evaluations, AER_mps simulator", 30.0, MPS_VQE),
    Case("adapt_vqe_shots_mps", "ADAPT-VQE, 12 qubits, 64 shots, 3 steps, AER_mps simulator (measured pool gradients)", 20.0,
         MPS_ADAPT),
    Case("vqe_h2o_truncated_force", "VQE, H2O, PAW-LCAO DZP, 4 active orbitals, truncated double-factorized Cholesky, energy and forces",
         40.0, '''\
from ase.build import molecule
from mandacaru import Mandacaru

atoms = molecule("H2O")
atoms.center(vacuum=3.0)
calc = atoms.calc = Mandacaru(method="vqe", basis={"name": "PAW-LCAO", "size": "DZP"}, grid_spacing=0.2,
                              active_space={"orbitals": 4},
                              optimizer={"method": "COBYLA", "maxiter": 6, "tol": 1e-6},
                              two_body={"method": "cholesky", "representation": "double-factorized",
                                        "truncation": 0.05}, txt="output.txt")
with phase("energy"):
    atoms.get_potential_energy()
with phase("forces"):
    atoms.get_forces()
'''),
    Case("smoke_h2_lda", "H2, PAW-LCAO SZ, LDA (plumbing check only)", 8.0,
         _molecule("H2", "lda", "SZ", 0.4, forces=False, vacuum=2.0), smoke=True),
)
BY_NAME = {case.name: case for case in CASES}


@dataclass
class Run:
    case: str
    threads: int
    index: int
    ok: bool = False
    problem: str = ""
    load_before: float = 0.0
    load_after: float = 0.0
    loaded: bool = False
    process_s: float = 0.0
    phases: dict = field(default_factory=dict)
    native: dict = field(default_factory=dict)
    block: dict = field(default_factory=dict)
    rss_mib: float = float("nan")

    @property
    def valid(self) -> bool:
        return self.ok and not self.loaded

    @property
    def case_s(self) -> float:
        return sum(self.phases.values())


def parse_performance(text: str) -> dict:
    """The ``[PERFORMANCE]`` blocks of a run log, folded: stage seconds summed over the blocks,
    every other value taken from the last block. Plain text reading, no numerics beyond sums."""
    folded = {"stages": {}, "native": {}}
    table = None
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "[PERFORMANCE]":
            inside, table = True, None
            continue
        if not inside:
            continue
        if stripped.startswith("====="):
            inside = False
            continue
        indent = len(line) - len(line.lstrip())
        if stripped.endswith(":") and indent <= 4:
            table = "native" if stripped.startswith("native stages") else "stages"
            continue
        if table is not None and indent >= 8:
            name, _, value = stripped.rpartition(" ")
            name = name.strip()
            if name and not name.startswith("-") and name != "sum of timed stages":
                try:
                    folded[table][name] = folded[table].get(name, 0.0) + float(value)
                except ValueError:
                    pass
            continue
        key, separator, value = stripped.partition(":")
        if separator:
            folded[key.strip()] = value.strip()
    return folded


def load1() -> float:
    return os.getloadavg()[0]


def load_line(threads: int) -> float:
    """The 1-minute load above which a run of ``threads`` threads is loaded: its own threads, the
    1.5 of margin and the machine's baseline load (``--baseline``, the desktop's own)."""
    return LOAD_MARGIN + BASELINE + threads


def machine_name() -> str:
    """The processor's name and, where the system reports them, its performance and efficiency
    cores."""
    def read(key):
        done = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else ""
    brand = read("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    performance, efficiency = read("hw.perflevel0.physicalcpu"), read("hw.perflevel1.physicalcpu")
    return f"{brand}, {performance} performance + {efficiency} efficiency cores" if performance and efficiency else brand


def settle(threads: int, seconds: float) -> None:
    """Wait, up to ``seconds``, for the 1-minute load to fall under the line of a loaded run."""
    deadline = time.monotonic() + seconds
    while load1() > load_line(threads) and time.monotonic() < deadline:
        time.sleep(5.0)


def launch(case: Case, threads: int, index: int, args) -> Run:
    """One run of ``case`` at ``threads`` threads, in its own process and folder."""
    run = Run(case.name, threads, index)
    stamp = datetime.datetime.now().strftime("%H%M%S")
    folder = args.scratch / f"{case.name}-t{threads}-r{index}-{stamp}"
    (folder / "tmp").mkdir(parents=True)
    (folder / "driver.py").write_text(DRIVER_HEAD + case.body + DRIVER_TAIL)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("MANDACARU_", "OMP_", "OPENBLAS_", "MKL_", "VECLIB_"))
           or key in ("MANDACARU_PAW_PATH", "MANDACARU_UPAW_PATH")}
    env.update(MANDACARU_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               TMPDIR=str(folder / "tmp"))
    settle(threads, args.settle)
    run.load_before = load1()
    started = time.perf_counter()
    try:
        done = subprocess.run([args.python, "driver.py"], cwd=folder, env=env, capture_output=True,
                              text=True, timeout=args.timeout)
        returncode, out, err = done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as expired:
        # The captured output of an expired run is bytes (or None): decode it like the rest.
        def text(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        returncode, out, err = -1, text(expired.stdout), f"timeout after {args.timeout} s\n{text(expired.stderr)}"
    run.process_s = time.perf_counter() - started
    run.load_after = load1()
    (folder / "stdout.txt").write_text(out)
    (folder / "stderr.txt").write_text(err)
    run.loaded = max(run.load_before, run.load_after) > load_line(threads)
    result = [line for line in out.splitlines() if line.startswith(RESULT_TAG)] if isinstance(out, str) else []
    if returncode != 0 or not result:
        run.problem = f"exit {returncode}: {(err or '').strip().splitlines()[-1:] or ['no result line']}"
    else:
        data = json.loads(result[-1][len(RESULT_TAG):])
        run.phases, run.native, run.rss_mib = data["phases"], data["native_stages"], data["rss_MiB"]
        log = folder / "output.txt"
        run.block = parse_performance(log.read_text()) if log.exists() else {}
        if data["workers"] != threads:
            run.problem = f"layout: the context ran {data['workers']} workers, {threads} requested"
        else:
            run.ok = True
    if (ROOT / ".mandacaru").exists():
        raise SystemExit("a .mandacaru folder appeared in the repository: stop and remove it")
    for entry in folder.iterdir():
        if entry.name not in KEPT_FILES:
            shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() else entry.unlink()
    return run


def median(values):
    return statistics.median(values) if values else float("nan")


def span(values):
    return f"{min(values):.2f}-{max(values):.2f}" if values else "n/a"


def fixed(value, digits=2):
    return "n/a" if value != value else f"{value:.{digits}f}"


def table_for(case: Case, runs: list[Run], threads_list: list[int]) -> list[str]:
    """The Markdown section of one case."""
    lines = [f"### `{case.name}`: {case.description}", "",
             f"Expected one-thread time [E]: {case.expected_s:.0f} s. Tier: local ({machine_name()}).", ""]
    proper = {p: [r for r in runs if r.threads == p and r.valid] for p in threads_list}
    discarded = {p: [r for r in runs if r.threads == p and not r.valid] for p in threads_list}
    # A thread count with no valid run is reported from its loaded runs and marked "(loaded)":
    # the figures are real, taken while the machine's base load was above the line.
    valid = {p: proper[p] or [r for r in discarded[p] if r.ok] for p in threads_list}
    base = median([r.case_s for r in valid.get(1, [])])
    lines += ["| threads | valid / discarded | median case s | spread s | speedup | efficiency | "
              "peak RSS MiB | context peak MiB | workers peak | load before-after (max) |",
              "|---:|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|"]
    for p in threads_list:
        times = [r.case_s for r in valid[p]]
        med = median(times)
        speedup = base / med if times and base == base else float("nan")
        efficiency = speedup / p if speedup == speedup else float("nan")
        rss = median([r.rss_mib for r in valid[p]])
        context = median([float(r.block.get("context_peak_MiB", "nan")) for r in valid[p]])
        workers = median([float(r.block.get("workers_peak", "nan")) for r in valid[p]])
        load = max([max(r.load_before, r.load_after) for r in valid[p] + discarded[p]] or [float("nan")])
        mark = " (uneven: beyond the performance cores)" if p >= UNEVEN_THREADS else ""
        mark += " (loaded)" if valid[p] and not proper[p] else ""
        lines.append(f"| {p}{mark} | {len(proper[p])} / {len(discarded[p])} | {fixed(med)} | {span(times)} | "
                     f"{fixed(speedup)} | {fixed(efficiency)} | {fixed(rss, 0)} | {fixed(context, 1)} | "
                     f"{fixed(workers, 0)} | {fixed(load)} |")
    problems = sorted({f"{r.threads} threads: {r.problem}" for r in runs if r.problem})
    loaded = [r for r in runs if r.ok and r.loaded]
    if problems or loaded:
        lines += ["", *(f"- invalid: {problem}" for problem in problems),
                  *(f"- discarded as loaded: {r.threads} threads, attempt {r.index}, case {r.case_s:.2f} s, "
                    f"load {r.load_before:.2f} -> {r.load_after:.2f} (line {load_line(r.threads):.1f})"
                    for r in loaded)]
    phases = sorted({name for r in runs if r.ok for name in r.phases})
    if phases:
        lines += ["", "Phases, median seconds:", "", "| phase | " + " | ".join(f"{p}" for p in threads_list) + " |",
                  "|:--|" + "---:|" * len(threads_list)]
        for name in phases:
            cells = [fixed(median([r.phases[name] for r in valid[p] if name in r.phases])) for p in threads_list]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    stages = sorted({name for r in runs if r.ok for name in r.native})
    if stages:
        lines += ["", "Native stages (exclusive wall seconds), median, with the share of the one-thread case time:", "",
                  "| stage | " + " | ".join(f"{p}" for p in threads_list) + " | share at 1 |",
                  "|:--|" + "---:|" * (len(threads_list) + 1)]
        for name in stages:
            cells = [median([r.native[name] for r in valid[p] if name in r.native]) for p in threads_list]
            share = cells[0] / base if cells and base == base and base > 0 else float("nan")
            lines.append(f"| {name} | " + " | ".join(fixed(c, 3) for c in cells) + f" | {fixed(100 * share, 1)} % |")
    python_stages = sorted({name for r in runs if r.ok for name in r.block.get("stages", {})})
    if python_stages:
        lines += ["", "Calculator stages of the `[PERFORMANCE]` block, median seconds:", "",
                  "| stage | " + " | ".join(f"{p}" for p in threads_list) + " |", "|:--|" + "---:|" * len(threads_list)]
        for name in python_stages:
            cells = [fixed(median([r.block["stages"][name] for r in valid[p] if name in r.block["stages"]]))
                     for p in threads_list]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + [""]


def smoke_checks(runs: list[Run]) -> list[str]:
    """What the plumbing must show at every thread count: the failures, one line each."""
    failures = []
    for run in runs:
        where = f"{run.threads} threads"
        if not run.ok:
            failures.append(f"{where}: the run failed ({run.problem})")
            continue
        untimed = run.block.get("untimed_s")
        if untimed is None or float(untimed) < 0:
            failures.append(f"{where}: untimed_s is {untimed}")
        if not run.native:
            failures.append(f"{where}: no native stage was reported")
        if not float(run.block.get("context_peak_MiB", "0")) > 0:
            failures.append(f"{where}: the context peak is not positive")
        # The workers beyond the driving thread: none when everything ran on it (one thread).
        if "workers_peak" not in run.block or int(run.block["workers_peak"]) < 0:
            failures.append(f"{where}: workers_peak is missing")
        elif run.threads > 1 and int(run.block["workers_peak"]) < 1:
            failures.append(f"{where}: no worker ran")
        if f"({run.threads} workers)" not in run.block.get("parallelization", ""):
            failures.append(f"{where}: the block says {run.block.get('parallelization')!r}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--cases", default="", help="comma-separated case names (default: every case)")
    parser.add_argument("--threads", default=",".join(str(p) for p in CORE_THREADS))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--settle", type=float, default=90.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--baseline", type=float, default=0.0,
                        help="the machine's own 1-minute load with nothing of ours running")
    parser.add_argument("--eight", action="store_true", help="also run 8 threads, reported apart (uneven)")
    parser.add_argument("--smoke", action="store_true", help="one tiny case, once, at 1 and 2 threads")
    parser.add_argument("--list", action="store_true", help="print the registry and exit")
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    if args.list:
        for case in CASES:
            if not case.smoke:
                print(f"{case.name:22s} {case.expected_s:5.0f} s [E]  {case.description}")
        return 0
    if "envs/mandacaru/" not in str(args.python):
        parser.error(f"--python must be the mandacaru environment's interpreter, not {args.python}")
    args.scratch = args.scratch.expanduser().resolve()
    if ROOT in (args.scratch, *args.scratch.parents):
        parser.error("the scratch folder must not be inside the repository")
    if args.out is not None:
        args.out = args.out.expanduser().resolve()
        if ROOT in (args.out, *args.out.parents):
            parser.error("the table must not be written inside the repository")
    global BASELINE
    BASELINE = args.baseline
    if "MANDACARU_PAW_PATH" not in os.environ:
        parser.error("MANDACARU_PAW_PATH is not set: the PAW-LCAO datasets are not found without it")
    args.scratch.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        names, threads_list, reps, retries = ["smoke_h2_lda"], [1, 2], 1, 0
    else:
        names = [name for name in args.cases.split(",") if name] or [c.name for c in CASES if not c.smoke]
        threads_list = sorted({int(p) for p in args.threads.split(",")} | ({UNEVEN_THREADS} if args.eight else set()))
        reps, retries = args.reps, args.retries
    unknown = [name for name in names if name not in BY_NAME]
    if unknown:
        parser.error(f"unknown case(s) {unknown}; see --list")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out or args.scratch / f"scaling-{stamp}.md"
    document = [f"# Strong scaling, {datetime.date.today()}", "",
                f"Local tier ({machine_name()}). Threads {threads_list}, {reps} repetition(s); runs with a "
                f"1-minute load above {LOAD_MARGIN} + baseline {BASELINE} + threads are discarded. "
                f"{'PLUMBING CHECK: the timings are not measurements. ' if args.smoke else ''}", ""]
    failed = False
    for name in names:
        case = BY_NAME[name]
        runs: list[Run] = []
        for threads in threads_list:
            kept = attempts = 0
            for _ in range(reps):
                # A run discarded as loaded is rerun up to `retries` times; a failed run is not.
                for _ in range(1 + retries):
                    attempts += 1
                    run = launch(case, threads, attempts, args)
                    runs.append(run)
                    kept += run.valid
                    print(f"{name} threads={threads} attempt={attempts}: case {run.case_s:.2f} s, "
                          f"load {run.load_before:.2f}->{run.load_after:.2f}, "
                          f"{'valid' if run.valid else ('loaded' if run.ok else 'INVALID ' + run.problem)}",
                          flush=True)
                    if run.valid or not run.ok:
                        break
            failed |= kept == 0 and not args.smoke
        document += table_for(case, runs, threads_list)
        if args.smoke:
            problems = smoke_checks(runs)
            document += [f"- smoke check: {'passed' if not problems else 'FAILED'}", *(f"  - {p}" for p in problems), ""]
            failed |= bool(problems)
    out.write_text("\n".join(document) + "\n")
    print("\n".join(document))
    print(f"table written to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
