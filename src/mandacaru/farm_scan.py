"""Scan manifests of the task farm: one ``scan`` table in place of a hand-written task list.

A scan names a base geometry and the points to visit: the distance of one pair of atoms (a
``bond`` scan), the isotropic scale of the cell (an ``eos`` scan) or the ``6 N`` plus and minus
displacements of the atoms (a ``displacements`` scan, run with forces). Each point becomes one
farm task. The arithmetic (the points of a range, the displaced atoms, the scaled cell) is
native (``mandacaru_math::scan``); this module checks the shape of the table, hands the
geometry over, and writes files. A refusal is a ``ValueError`` (a native refusal arrives as one
too), which the farm reports by name before anything is launched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import _native

# What each kind of scan varies, and the keys beside ``kind`` and ``geometry`` it takes.
_QUANTITY = {"bond": "distance", "eos": "scale", "displacements": "step"}
_ONLY_BOND = ("atoms", "move")
_RANGE = ("start", "stop", "count")
_SIGN = {1: "plus", -1: "minus"}  # the sign of a displacement, as the native routine gives it


@dataclass(frozen=True)
class Point:
    """One point of a scan: the value of the scanned quantity and the geometry it gives, as the
    JSON of a geometry file. A displacement also names its ``(atom, axis, sign)``."""

    quantity: str
    value: float
    geometry: dict
    moved: tuple[int, int, int] | None = None


def _base(manifest_dir, name):
    """The JSON geometry the scan starts from (read where the manifest is)."""
    if not isinstance(name, str) or not name.endswith(".json"):
        raise ValueError("geometry must name a .json geometry file, relative to the manifest")
    path = Path(manifest_dir).joinpath(name)
    try:
        base = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the geometry {path}: {getattr(exc, 'strerror', exc)}") from None
    for key in ("positions", "cell"):
        if not isinstance(base, dict) or key not in base:
            raise ValueError(f"the geometry {name} has no {key!r}")
    return base


def _values(scan):
    """The values to visit: the ``values`` list, or the range ``start``, ``stop``, ``count``."""
    listed = "values" in scan
    if listed == any(key in scan for key in _RANGE):
        raise ValueError("give either values, or start, stop and count")
    if listed:
        if not isinstance(scan["values"], list):
            raise ValueError("values must be a list of numbers")
        return [float(value) for value in scan["values"]]
    missing = [key for key in _RANGE if key not in scan]
    if missing:
        raise ValueError(f"a range needs start, stop and count; missing {', '.join(missing)}")
    return _native.scan_range(scan["start"], scan["stop"], scan["count"])


def _displacements(scan, base):
    """The ``6 N`` tasks of a displacements scan, run with forces whatever the defaults say; the
    native routine fixes the order (atom, axis x y z, plus before minus)."""
    step = scan.get("step")
    if isinstance(step, bool) or not isinstance(step, (int, float)):
        raise ValueError("a displacements scan needs step, the displacement as a number in the "
                         f"unit of the geometry; got {step!r}")
    moved = _native.scan_displacements(base["positions"], step)
    names = [f"atom{atom}_{'xyz'[axis]}_{_SIGN[sign]}" for atom, axis, sign, _ in moved]
    entries = [{"geometry": scan["geometry"], "forces": True, "name": name} for name in names]
    return entries, [Point("step", float(step), {**base, "positions": positions}, (atom, axis, sign))
                     for atom, axis, sign, positions in moved]


def expand(scan, defaults, manifest_dir):
    """The task entries and the points of a ``scan`` table, in scan order.

    Each entry is a task table (the scan's geometry file and a name made of the value), each
    point the geometry that task runs. Nothing is written.
    """
    if not isinstance(scan, dict):
        raise ValueError("scan must be a table")
    kind = scan.get("kind")
    if kind not in _QUANTITY:
        raise ValueError(f"kind must be one of {', '.join(_QUANTITY)}, got {kind!r}")
    allowed = ("kind", "geometry") + (("step",) if kind == "displacements" else
                                      ("values",) + _RANGE + (_ONLY_BOND if kind == "bond" else ()))
    unknown = [key for key in scan if key not in allowed]
    if unknown:
        raise ValueError(f"{', '.join(unknown)} does not belong to a {kind} scan (known: "
                         f"{', '.join(allowed)})")
    for key in ("geometry", "load_hamiltonian", "load_crystal"):
        if key in defaults:
            raise ValueError(f"{key} of the defaults is one file: a scan makes a geometry per point")
    base = _base(manifest_dir, scan.get("geometry"))
    if kind == "displacements":
        return _displacements(scan, base)
    values = _values(scan)
    if kind == "bond":
        if "atoms" not in scan:
            raise ValueError("a bond scan needs atoms = [i, j], the pair whose distance is scanned")
        atoms = scan["atoms"]
        moving = scan.get("move", atoms[-1:])
        moved = _native.scan_bond(base["positions"], atoms, moving, values)
        geometries = [{**base, "positions": positions} for positions in moved]
    else:
        scaled = _native.scan_cell(base["cell"], base["positions"], values)
        geometries = [{**base, "cell": cell, "positions": positions} for cell, positions in scaled]
    quantity = _QUANTITY[kind]
    entries = [{"geometry": scan["geometry"], "name": f"{quantity}_{value:g}"} for value in values]
    return entries, [Point(quantity, value, geometry) for value, geometry in zip(values, geometries)]


def write_geometry(point, folder):
    """Write the geometry of ``point`` in its task folder; the task runs on that file."""
    path = Path(folder).joinpath("geometry.json")
    path.write_text(json.dumps(point.geometry))
    return path
