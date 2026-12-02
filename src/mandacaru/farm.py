"""Task farm: independent calculations in separate processes (``mandacaru farm``).

A farm runs the tasks of a manifest, each one a plain ``mandacaru`` calculation, in its own
process: one native ``Context`` per process, so the tasks share nothing. This module is
process orchestration only: it builds each task's command line, shares the cores and the memory
between the concurrent tasks, captures what each one writes, and gathers the results. Every
number comes from the calculations themselves.

One execution path serves both forms. A task runs through :func:`run_task`, whether a local
worker or a scheduler's array job calls it, and the summary is always built by
:func:`gather` from the files the tasks left in their folders, in manifest order.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

# The manifest keys of one task: the options of ``mandacaru GEOMETRY ...``. ``output`` and
# ``txt`` are owned by the farm (the report and the run log of each task folder).
_KEYS = (
    "geometry", "method", "xc", "basis", "grid_spacing", "precision", "parallelization",
    "memory_mb", "forces", "load_hamiltonian", "save_hamiltonian", "load_crystal",
    "crystal_orbitals",
)
# Read where the manifest is, whatever the folder the farm runs from. A written file
# (``save_hamiltonian``) is relative to the task's own folder, so tasks never collide.
_FROM_MANIFEST = ("geometry", "load_hamiltonian", "load_crystal")


class FarmError(Exception):
    """A manifest or a layout the farm refuses, by name, before anything is launched."""


@dataclass(frozen=True)
class Task:
    index: int
    name: str
    folder: str
    options: dict


@dataclass(frozen=True)
class Layout:
    """How many tasks run at once and what each one is given."""

    workers: int
    threads: int
    memory_mb: int
    cores: int
    node_memory_mb: int


# ---------------------------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------------------------

def _options(table, where):
    """One table of manifest keys, checked: only the known keys, with usable value types."""
    if not isinstance(table, dict):
        raise FarmError(f"{where} must be a table of options")
    options = {}
    for key, value in table.items():
        norm = key.replace("-", "_")
        if norm == "name":
            continue
        if norm not in _KEYS:
            raise FarmError(f"{where}: unknown key {key!r} (known: {', '.join(_KEYS)})")
        if norm in options:
            raise FarmError(f"{where}: {norm!r} is given twice")
        if norm == "forces":
            if not isinstance(value, bool):
                raise FarmError(f"{where}: forces must be true or false, got {value!r}")
        elif isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise FarmError(f"{where}: {key} needs a string or a number, got {value!r}")
        options[norm] = value
    return options


def load_manifest(path):
    """The tasks of a manifest (JSON or TOML) in file order.

    ``{"defaults": {...}, "tasks": [{...}, ...]}``: each task is the defaults overridden by its
    own keys, plus an optional ``name``.
    """
    path = Path(path)
    try:
        text = path.read_text()
    except OSError as exc:
        raise FarmError(f"cannot read the manifest {path}: {exc.strerror or exc}") from None
    try:
        if path.suffix == ".json":
            document = json.loads(text)
        elif path.suffix == ".toml":
            document = tomllib.loads(text)
        else:
            raise FarmError(f"the manifest {path.name} must be a .json or a .toml file")
    except (ValueError, tomllib.TOMLDecodeError) as exc:
        raise FarmError(f"the manifest {path.name} is not valid: {exc}") from None
    if not isinstance(document, dict) or set(document) - {"defaults", "tasks"}:
        raise FarmError("the manifest holds a 'defaults' table and a 'tasks' list, nothing else")
    defaults_table = document.get("defaults", {})
    if isinstance(defaults_table, dict) and "name" in defaults_table:
        raise FarmError("'name' belongs to a task, not to the defaults")
    defaults = _options(defaults_table, "defaults")
    entries = document.get("tasks")
    if not isinstance(entries, list) or not entries:
        raise FarmError("the manifest needs a non-empty 'tasks' list")
    width = max(4, len(str(len(entries) - 1)))
    tasks = []
    for index, entry in enumerate(entries):
        options = {**defaults, **_options(entry, f"task {index}")}
        name = entry.get("name")
        if name is None:
            name = Path(options["geometry"]).stem if "geometry" in options else "task"
        if not isinstance(name, str) or not name:
            raise FarmError(f"task {index}: name must be a non-empty string")
        slug = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        tasks.append(Task(index, name, f"{index:0{width}d}-{slug}", options))
    return tasks


def _command(task, manifest_dir, folder, memory_mb):
    """The ``mandacaru`` arguments of one task (the farm owns ``--output``, ``--txt``)."""
    options = dict(task.options)
    options.setdefault("memory_mb", memory_mb)
    argv = []
    if "geometry" in options:
        argv.append(str(manifest_dir / options.pop("geometry")))
    for key, value in options.items():
        if key in _FROM_MANIFEST:
            value = manifest_dir / value
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        else:
            argv += [flag, str(value)]
    return argv + ["--output", str(folder / "report.json"), "--txt", str(folder / "run.log")]


def _check_task(task, manifest_dir):
    """Parse the task's command exactly as a single run would, so a mistyped option or value
    is refused before any task starts. Returns the parsed options."""
    from .cli import build_parser

    argv = _command(task, manifest_dir, Path("."), 1)
    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            parsed = build_parser().parse_args(argv)
    except SystemExit:
        lines = [line for line in captured.getvalue().splitlines() if line.strip()]
        raise FarmError(f"task {task.index} ({task.name}): {lines[-1] if lines else 'refused'}") from None
    if not (parsed.geometry or parsed.load_hamiltonian or parsed.load_crystal):
        raise FarmError(f"task {task.index} ({task.name}): provide geometry or a cached problem")
    return parsed


# ---------------------------------------------------------------------------------------------
# The split of the machine
# ---------------------------------------------------------------------------------------------

def _cores():
    """The hardware threads this process may use (the engine's own count)."""
    from . import _native

    return _native.worker_threads(1)


def _physical_memory_mb():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 1024**2
    except (ValueError, OSError, AttributeError):
        raise FarmError("cannot read the machine's memory; pass --node-memory-mb") from None


def plan_layout(tasks, manifest_dir, workers, threads=None, node_memory_mb=None):
    """Share the cores and the memory between ``workers`` concurrent tasks, or refuse by name.

    Each worker runs ``threads`` threads (the cores divided by the workers unless given), so
    ``workers * threads`` never exceeds the cores. A task without ``memory_mb`` gets an equal
    share of the node's memory; the memory of the ``workers`` largest tasks must fit in it.
    """
    cores = _cores()
    if workers < 1:
        raise FarmError(f"--workers must be at least 1, got {workers}")
    if workers > cores:
        raise FarmError(f"--workers {workers} exceeds the {cores} cores of this machine: "
                        "a worker needs at least one thread")
    workers = min(workers, len(tasks))
    if threads is None:
        from . import _native

        threads = _native.worker_threads(workers)
    elif threads < 1:
        raise FarmError(f"--threads must be at least 1, got {threads}")
    elif workers * threads > cores:
        raise FarmError(f"{workers} workers x {threads} threads = {workers * threads} threads "
                        f"exceed the {cores} cores of this machine")
    node = _physical_memory_mb() if node_memory_mb is None else node_memory_mb
    if node < 1:
        raise FarmError(f"--node-memory-mb must be positive, got {node}")
    share = max(1, node // workers)
    budgets = []
    for task in tasks:
        parsed = _check_task(task, manifest_dir)
        layout = parsed.parallelization or {}
        width = 1
        for count in layout.values():
            width *= max(count, 1)
        if width > threads:
            raise FarmError(f"task {task.index} ({task.name}): parallelization asks for {width} "
                            f"processors but each worker has {threads} threads")
        budgets.append(parsed.memory_mb if "memory_mb" in task.options else share)
    needed = sum(sorted(budgets, reverse=True)[:workers])
    if needed > node:
        raise FarmError(f"{workers} concurrent tasks need up to {needed} MiB (their memory_mb, "
                        f"the largest first) but the node has {node} MiB: lower memory_mb or "
                        "--workers, or pass --node-memory-mb")
    return Layout(workers, threads, share, cores, node)


# ---------------------------------------------------------------------------------------------
# Running and gathering
# ---------------------------------------------------------------------------------------------

def run_task(task, manifest_dir, out, layout):
    """Run one task to completion in its folder and record how it ended (``status.json``).

    The calculation is a child interpreter: its exit code (negative: killed by that signal) is
    what the summary reports, and a failed task leaves its traceback in ``stderr.log``.
    """
    folder = Path(out) / task.folder
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").unlink(missing_ok=True)
    scratch = folder / "scratch"
    scratch.mkdir(exist_ok=True)
    env = dict(os.environ, MANDACARU_NUM_THREADS=str(layout.threads),
               OMP_NUM_THREADS=str(layout.threads), TMPDIR=str(scratch))
    argv = _command(task, Path(manifest_dir), folder, layout.memory_mb)
    started = time.perf_counter()
    code, error = None, None
    try:
        with open(folder / "stdout.log", "w") as stdout, open(folder / "stderr.log", "w") as stderr:
            code = subprocess.run([sys.executable, "-m", "mandacaru", *argv], cwd=folder, env=env,
                                  stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr).returncode
    except OSError as exc:
        error = str(exc)
    seconds = time.perf_counter() - started
    shutil.rmtree(scratch, ignore_errors=True)
    (folder / "status.json").write_text(json.dumps(
        {"exit_code": code, "seconds": seconds, "error": error,
         "threads": layout.threads, "memory_mb": task.options.get("memory_mb", layout.memory_mb)},
        indent=2) + "\n")
    return code


def _entry(task, out):
    folder = Path(out) / task.folder
    entry = {"index": task.index, "name": task.name, "folder": str(folder),
             "status": "missing", "exit_code": None, "seconds": None, "energy_ev": None,
             "converged": None, "method": None,
             "run_log": str(folder / "run.log"), "stderr_log": str(folder / "stderr.log")}
    try:
        status = json.loads((folder / "status.json").read_text())
    except (OSError, ValueError):
        return entry
    entry.update(exit_code=status.get("exit_code"), seconds=status.get("seconds"))
    entry["status"] = "ok" if entry["exit_code"] == 0 else "failed"
    if entry["status"] == "ok":
        try:
            report = json.loads((folder / "report.json").read_text())
            entry.update(energy_ev=report["energy_ev"], converged=report["converged"],
                         method=report["method"])
        except (OSError, ValueError, KeyError):
            entry["status"] = "failed"
    return entry


def gather(tasks, out, manifest=None):
    """The summary of a farm, in manifest order, from the files its tasks left; written to
    ``summary.json`` and ``summary.txt`` in ``out`` and returned as text with the entries."""
    out = Path(out)
    entries = [_entry(task, out) for task in tasks]
    failed = [e for e in entries if e["status"] != "ok"]
    rows = [("task", "name", "status", "exit", "energy_ev", "converged", "seconds")]
    for e in entries:
        rows.append((str(e["index"]), e["name"], e["status"],
                     "-" if e["exit_code"] is None else str(e["exit_code"]),
                     "-" if e["energy_ev"] is None else f"{e['energy_ev']:.8f}",
                     "-" if e["converged"] is None else str(e["converged"]).lower(),
                     "-" if e["seconds"] is None else f"{e['seconds']:.1f}"))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
             for row in rows]
    lines.append(f"{len(entries) - len(failed)} of {len(entries)} tasks finished")
    for e in failed:
        what = "has no result (not run, or killed before it ended)" if e["status"] == "missing" \
            else f"failed with exit code {e['exit_code']}"
        lines.append(f"task {e['index']} ({e['name']}) {what}; stderr: {e['stderr_log']}; "
                     f"run log: {e['run_log']}")
    text = "\n".join(lines) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(
        {"manifest": None if manifest is None else str(manifest), "tasks": entries,
         "failed": len(failed)}, indent=2) + "\n")
    (out / "summary.txt").write_text(text)
    return text, entries


def run_farm(tasks, manifest_dir, out, layout):
    """Run every task, ``layout.workers`` at a time. A failed task never stops the others."""
    done = 0

    def one(task):
        try:
            return run_task(task, manifest_dir, out, layout)
        except Exception as exc:  # a launcher fault of one task is that task's failure
            print(f"task {task.index} ({task.name}): launcher error: {exc}", file=sys.stderr)
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=layout.workers) as pool:
        futures = {pool.submit(one, task): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            done += 1
            task = futures[future]
            print(f"[{done}/{len(tasks)}] task {task.index} ({task.name}): exit code "
                  f"{future.result()}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="mandacaru farm",
        description="Run the independent calculations of a manifest, each in its own process "
                    "and folder, and gather one summary in manifest order.",
        epilog="Array job: run `mandacaru farm MANIFEST --out DIR --task I` for each index I, "
               "then `mandacaru farm MANIFEST --out DIR --gather`.")
    parser.add_argument("manifest", help="JSON or TOML manifest: a 'defaults' table and a "
                                         "'tasks' list of mandacaru options")
    parser.add_argument("--out", help="folder of the task folders and the summary "
                                      "(default: ./<manifest name>.farm)")
    parser.add_argument("--workers", type=int, default=1,
                        help="tasks that run at once, at most the cores (default 1)")
    parser.add_argument("--threads", type=int, default=None,
                        help="threads of each worker (default: the cores divided by the workers)")
    parser.add_argument("--node-memory-mb", type=int, default=None,
                        help="memory the farm may use in MiB (default: the machine's)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--task", type=int, metavar="I",
                      help="run only task I (counted from 0), as one scheduler array element")
    mode.add_argument("--gather", action="store_true",
                      help="build the summary from the finished task folders; run nothing")
    return parser


def main(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except FarmError as exc:
        parser.error(str(exc))


def _job_threads(requested):
    """The threads of the one task of an array element: ``--threads``, else what the job
    script exports (``MANDACARU_NUM_THREADS``, then ``OMP_NUM_THREADS``), else all the cores."""
    if requested is not None:
        return requested
    for name in ("MANDACARU_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name)
        if value:
            try:
                return int(value)
            except ValueError:
                raise FarmError(f"{name}={value!r} is not a thread count") from None
    return None


def _run(args):
    manifest = Path(args.manifest).resolve()
    tasks = load_manifest(manifest)
    out = Path(args.out) if args.out else Path.cwd() / f"{manifest.stem}.farm"
    out = out.resolve()
    if args.gather:
        text, entries = gather(tasks, out, manifest)
        print(text, end="")
        return int(any(e["status"] != "ok" for e in entries))
    if args.task is not None:
        if not 0 <= args.task < len(tasks):
            raise FarmError(f"--task {args.task} is outside the {len(tasks)} tasks "
                            f"(0 to {len(tasks) - 1})")
        chosen = [tasks[args.task]]
        layout = plan_layout(chosen, manifest.parent, 1, _job_threads(args.threads),
                             args.node_memory_mb)
        return int(run_task(chosen[0], manifest.parent, out, layout) != 0)
    layout = plan_layout(tasks, manifest.parent, args.workers, args.threads, args.node_memory_mb)
    out.mkdir(parents=True, exist_ok=True)
    run_farm(tasks, manifest.parent, out, layout)
    text, entries = gather(tasks, out, manifest)
    print(text, end="")
    return int(any(e["status"] != "ok" for e in entries))
