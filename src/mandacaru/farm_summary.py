"""The summary of a task farm, built from the files its tasks left in their folders.

The summary is always made here, in manifest order, whether the tasks ran in a local pool or as
the elements of a scheduler's array job: the folders are the only state. A farm of a scan also
gets its table (``scan.csv``; ``displacements.csv``, with the forces, for a displacements scan).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

_OUTCOME = ("energy_ev", "converged", "status", "exit_code", "run_log")


def entry(task, out):
    """How one task ended, from its folder: ``missing`` (no ``status.json``), ``failed`` or ``ok``."""
    folder = Path(out) / task.folder
    result = {"index": task.index, "name": task.name, "folder": str(folder),
              "status": "missing", "exit_code": None, "seconds": None, "energy_ev": None,
              "converged": None, "method": None, "forces_ev_per_angstrom": None,
              "run_log": str(folder / "run.log"), "stderr_log": str(folder / "stderr.log")}
    try:
        status = json.loads((folder / "status.json").read_text())
    except (OSError, ValueError):
        return result
    result.update(exit_code=status.get("exit_code"), seconds=status.get("seconds"))
    result["status"] = "ok" if result["exit_code"] == 0 else "failed"
    if result["status"] == "ok":
        try:
            report = json.loads((folder / "report.json").read_text())
            result.update(energy_ev=report["energy_ev"], converged=report["converged"],
                          method=report["method"],
                          forces_ev_per_angstrom=report.get("forces_ev_per_angstrom"))
        except (OSError, ValueError, KeyError):
            result["status"] = "failed"
    return result


def _outcome(task, result):
    """The cells of how a point ended: the energy at full precision, whether it converged, the
    status, the exit code and the run log relative to the farm's folder (a failed point keeps its
    exit code and has no energy)."""
    energy, converged, code = result["energy_ev"], result["converged"], result["exit_code"]
    return ("" if energy is None else repr(energy), "" if converged is None else str(converged).lower(),
            result["status"], "" if code is None else str(code), f"{task.folder}/run.log")


def scan_table(tasks, entries):
    """The scan as one CSV table in scan order: the value and how each point ended. No timing,
    so the same scan gives the same bytes whatever the worker count."""
    lines = [",".join(("index", tasks[0].point.quantity, *_OUTCOME))]
    for task, result in zip(tasks, entries):
        lines.append(",".join((str(task.index), repr(task.point.value), *_outcome(task, result))))
    return "\n".join(lines) + "\n"


def displacement_table(tasks, entries):
    """The displacements as one CSV table in the order of the scan (atom, axis, plus before minus):
    the atom, the axis, the sign and the step (the geometry's unit), how each run ended, then the
    force on every atom at that geometry in eV/Angstrom (blank for a run with no result)."""
    atoms = range(len(tasks[0].point.geometry["positions"]))
    columns = [f"force_{atom}_{axis}" for atom, axis in itertools.product(atoms, "xyz")]
    lines = [",".join(("index", "atom", "axis", "sign", "step", *_OUTCOME, *columns))]
    for task, result in zip(tasks, entries):
        atom, axis, sign = task.point.moved
        cells = [repr(v) for row in result["forces_ev_per_angstrom"] or () for v in row]
        cells = cells or ["" for _ in columns]
        lines.append(",".join((str(task.index), str(atom), "xyz"[axis], str(sign),
                               repr(task.point.value), *_outcome(task, result), *cells)))
    return "\n".join(lines) + "\n"


_TABLES = {False: ("scan.csv", scan_table), True: ("displacements.csv", displacement_table)}


def gather(tasks, out, manifest=None):
    """The summary of a farm, in manifest order, from the files its tasks left; written to
    ``summary.json`` and ``summary.txt`` in ``out`` (and ``scan.csv``, or ``displacements.csv``,
    for a scan) and returned as text with the entries."""
    out = Path(out)
    entries = [entry(task, out) for task in tasks]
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
    if tasks[0].point is not None:
        name, table = _TABLES[bool(tasks[0].point.moved)]
        out.joinpath(name).write_text(table(tasks, entries))
    return text, entries
