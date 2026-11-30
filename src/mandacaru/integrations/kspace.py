"""The calculator side of the crystal symmetry, the irreducible zone and band paths.

The space group, the reduction of the k-mesh, the band-path conventions and the selection of mesh
points are computed in Rust (``periodic::space_group``, ``periodic::kpath``). This module reads
the structure and the mesh off the calculator, hands arrays across and wraps the results.
"""

from __future__ import annotations

import numpy as np

from .. import _native
from ..analysis.kspace import CrystalSymmetry, IrreducibleZone, KPath
from ..structure import geometry_value


def _atoms(calculation):
    atoms = calculation.atoms
    if atoms is None:
        atoms = getattr(calculation, "_attached_atoms", None)
    if atoms is None:
        raise RuntimeError(
            "the calculation has no structure: attach it with `atoms.calc = calculation` or run it"
        )
    return atoms


def detection_arguments(calculation):
    """``(native geometry, keywords)`` the native detection reads: the structure in Bohr, its
    initial moments and whether the run is a spinor one, the inputs of the calculation's setup."""
    geometry = geometry_value(_atoms(calculation))
    return geometry.native(), {
        "moments": geometry.magnetic_moments,
        "moment_vectors": geometry.moment_vectors,
        "spinor": bool(calculation._has_spin_orbit_dataset(geometry)),
    }


def structure(calculation):
    """``(cell, pbc, scaled positions, atomic numbers)`` of the calculation's structure."""
    atoms = _atoms(calculation)
    return (
        np.ascontiguousarray(atoms.cell.array, dtype=float),
        tuple(bool(p) for p in atoms.pbc),
        _native.fractional_coordinates(
            np.ascontiguousarray(atoms.cell.array, dtype=float),
            np.ascontiguousarray(atoms.positions, dtype=float),
            [bool(p) for p in atoms.pbc], False),
        np.ascontiguousarray(atoms.numbers, dtype=np.int64),
    )


def mesh(calculation, pbc):
    """``(size, gamma)`` of the calculation's ``kpts``, checked against the periodic axes."""
    spec = calculation._kpts_spec
    size = tuple(int(n) for n in spec.get("size", (1, 1, 1)))
    for axis, (periodic, n) in enumerate(zip(pbc, size)):
        if not periodic and n != 1:
            raise ValueError(
                f"kpts has {n} points along lattice vector {'abc'[axis]}, which is not "
                "periodic: use 1 there"
            )
    return size, bool(spec.get("gamma", False))


def symmetry(calculation):
    """The space group of the calculation's structure, found as the calculation's setup finds it
    (one native detection: the same tolerances, and the initial moments are read)."""
    geometry, options = detection_arguments(calculation)
    return CrystalSymmetry.from_native(
        _native.crystal_symmetry(geometry, context=calculation.context, **options))


def irreducible_zone(calculation):
    """The calculation's k-mesh reduced as the setup reduces it with ``symmetry=True``: by the
    operations its detection keeps that map the mesh onto itself; ``time_reversal`` states what
    time reversal did there."""
    _, pbc, _, _ = structure(calculation)
    size, gamma = mesh(calculation, pbc)
    geometry, options = detection_arguments(calculation)
    raw = _native.irreducible_zone(calculation.context, geometry, list(size), gamma=gamma, **options)
    return IrreducibleZone(
        size=size,
        gamma=gamma,
        kpoints=np.asarray(raw["points"]),
        weights=np.asarray(raw["weights"]),
        full=np.asarray(raw["full"]),
        mapping=np.asarray(raw["mapping"]),
        rotations=np.asarray(raw["rotations"]),
        time_reversal=raw["time_reversal"],
        space_group_operations=int(raw["space_group_operations"]),
        distinct_rotations=int(raw["distinct_rotations"]),
    )


def path_arguments(path):
    """``(text, points)`` for the native path builders: a string of labels, or a sequence of
    fractional points, each optionally paired with a label as ``(label, point)``."""
    if path is None or isinstance(path, str):
        return path, None
    points = []
    for entry in path:
        if (len(entry) == 2 and isinstance(entry[0], str)):
            label, point = entry
        else:
            label, point = "", entry
        point = [float(x) for x in point]
        if len(point) != 3:
            raise ValueError("a band-path point is a fractional (k1, k2, k3)")
        points.append((label, point))
    return None, points


def band_path(calculation, path=None):
    """The mesh points of the calculation's ``kpts`` on a band path.

    ``path`` is a string of the lattice's high-symmetry labels (``"GXMG"``; a comma jumps), a
    sequence of fractional points, or ``None`` for the lattice's default path.
    """
    cell, pbc, _, _ = structure(calculation)
    size, gamma = mesh(calculation, pbc)
    text, points = path_arguments(path)
    raw = _native.band_path(
        calculation.context, cell, list(pbc), list(size), gamma=gamma, path=text, points=points)
    return KPath.from_native(raw)
