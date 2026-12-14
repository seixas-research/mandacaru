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
    """``(cell, pbc)`` of the calculation's structure."""
    atoms = _atoms(calculation)
    return np.ascontiguousarray(atoms.cell.array, dtype=float), tuple(bool(p) for p in atoms.pbc)


def mesh(calculation):
    """``(size, gamma)`` of the calculation's ``kpts``; the native views refuse a size that has
    more than one point along an axis the structure is not periodic along."""
    spec = calculation._kpts_spec
    size = tuple(int(n) for n in spec.get("size", (1, 1, 1)))
    return size, bool(spec.get("gamma", False))


def model_arguments(calculation):
    """What the setup reads of the model to decide on the operations that exchange the two spin
    channels: the functional, the DFT+U request, and the calculation's crystal while it belongs to
    the structure the views are asked for (it ran or was loaded for those atoms, and they have not
    changed since), whose own answer replaces the rule (the rule is native,
    ``kpath::detect_used``): the view then names the group the run averages with."""
    current = geometry_value(_atoms(calculation)).same_as(calculation._geometry)
    return {
        "functional": calculation.xc,
        "hubbard_u": calculation._hubbard_u,
        "crystal": getattr(calculation, "periodic_problem", None) if current else None,
    }


def symmetry(calculation):
    """The space group of the calculation's structure, found as the calculation's setup finds it
    (one native detection: the same tolerances, the initial moments are read, and the operations
    that exchange the spin channels are kept where the setup keeps them)."""
    geometry, options = detection_arguments(calculation)
    return CrystalSymmetry.from_native(
        _native.crystal_symmetry(
            geometry, context=calculation.context, mesh=mesh(calculation),
            **model_arguments(calculation), **options))


def irreducible_zone(calculation):
    """The calculation's k-mesh reduced as the setup reduces it with ``symmetry=True``: by the
    operations its detection keeps that map the mesh onto itself; ``time_reversal`` states what
    time reversal did there."""
    size, gamma = mesh(calculation)
    geometry, options = detection_arguments(calculation)
    raw = _native.irreducible_zone(
        calculation.context, geometry, list(size), gamma=gamma,
        **model_arguments(calculation), **options)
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
    cell, pbc = structure(calculation)
    size, gamma = mesh(calculation)
    text, points = path_arguments(path)
    raw = _native.band_path(
        calculation.context, cell, list(pbc), list(size), gamma=gamma, path=text, points=points)
    return KPath.from_native(raw)


def ase_path(calculation, path=None, npoints=100):
    """The ASE ``BandPath`` of the calculation's structure through ``path`` (labels, vertices or
    ``None`` for the lattice's default), with ``npoints`` points: the engine builds the points."""
    from ase.dft.kpoints import BandPath

    atoms = _atoms(calculation)
    text, points = path_arguments(path)
    raw = _native.ase_band_path(np.ascontiguousarray(atoms.cell.array, dtype=float),
                                [bool(p) for p in atoms.pbc], int(npoints), text, points)
    return BandPath(atoms.cell, kpts=raw["kpoints"], special_points=raw["special_points"], path=raw["path"])
