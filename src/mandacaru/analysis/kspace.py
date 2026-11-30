"""Views of the crystal symmetry, the irreducible zone and a band path (all computed in Rust)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np


@dataclass(frozen=True)
class CrystalSymmetry:
    """The space group of a structure: its type and its operations ``x -> W x + t``.

    ``rotations`` (``(n, 3, 3)``, integers) and ``translations`` (``(n, 3)``) are in fractional
    coordinates of the cell. A cell with a non-periodic axis is read as the crystal that repeats
    along it, so a slab in vacuum reports the group of the stacked crystal.
    """

    number: int
    international: str
    point_group: str
    rotations: np.ndarray = field(repr=False)
    translations: np.ndarray = field(repr=False)
    n_operations: int
    n_pure_translations: int
    #: Bohr: the position tolerance of the detection.
    tolerance: float
    #: Bohr magneton: the moment tolerance of the detection.
    moment_tolerance: float
    #: What the initial moments asked the operations to keep: ``"none"``, ``"collinear"`` or ``"axial"``.
    magnetism: str
    #: The operations the moments keep, unitary and anti-unitary (``n_operations`` counts the
    #: space group of the species alone, before the moments).
    n_unitary: int
    n_anti_unitary: int

    @classmethod
    def from_native(cls, raw):
        """The view of the native dictionary: one entry per field."""
        return cls(**{f.name: raw[f.name] for f in fields(cls)})

    def summary(self):
        """One line: the space group, its point group and the number of operations."""
        pure = "" if self.n_pure_translations == 1 else f", {self.n_pure_translations} pure translations (a supercell)"
        text = f"Space group {self.international} (No. {self.number}), point group {self.point_group}: "
        text += f"{self.n_operations} operations{pure}, tolerance {self.tolerance:g} bohr"
        if self.magnetism != "none":
            text += f"; {self.magnetism} moments keep {self.n_unitary} unitary and {self.n_anti_unitary} anti-unitary operations"
        return text


@dataclass(frozen=True)
class IrreducibleZone:
    """A k-mesh reduced by the operations of the crystal that map the mesh onto itself.

    ``kpoints`` are the irreducible points (fractional) and ``weights`` the share of the full
    mesh each one stands for (they add up to 1); ``full`` is the whole mesh and ``mapping`` the
    irreducible point of each of its points. ``rotations`` are the rotation parts of the space
    group that map the mesh onto itself, the group the reduction used; ``space_group_operations``
    and ``distinct_rotations`` count the operations of the space group before that filter.
    ``time_reversal`` says what time reversal did: added on top of the operations (no moments, or
    collinear ones), or carried by the anti-unitary operations of axial moments.
    """

    size: tuple
    gamma: bool
    kpoints: np.ndarray
    weights: np.ndarray
    full: np.ndarray = field(repr=False)
    mapping: np.ndarray = field(repr=False)
    rotations: np.ndarray = field(repr=False)
    time_reversal: str
    space_group_operations: int = 0
    distinct_rotations: int = 0

    def summary(self):
        """The reduction and, one line per point, the irreducible k-points with their weights."""
        kind = "Gamma-centered" if self.gamma else "Monkhorst-Pack"
        lines = [f"Irreducible zone of the {'x'.join(map(str, self.size))} {kind} mesh: {len(self.kpoints)} of {len(self.full)} points; "
                 f"{len(self.rotations)} of {self.distinct_rotations} rotations preserve the mesh; time reversal {self.time_reversal}"]
        for k, w in zip(self.kpoints, self.weights):
            lines.append(f"  k = ({k[0]:+.4f}, {k[1]:+.4f}, {k[2]:+.4f})  weight {w:.6f}")
        return "\n".join(lines)


@dataclass(frozen=True)
class KPath:
    """The mesh points on a band path, in path order.

    ``kpoints`` are fractional, ``distances`` the position of each along the path (1/Angstrom,
    ``2 pi`` included). ``labels`` and ``label_distances`` are the path's vertices, a jump
    written ``"X|M"``; ``missing`` lists the vertices that are no mesh point and ``complete``
    says there are none. ``mesh_index`` is the point of the calculation's mesh each one is an
    image of, and ``convention`` the lattice class the named points came from.
    """

    convention: str
    kpoints: np.ndarray
    mesh_index: np.ndarray = field(repr=False)
    distances: np.ndarray
    labels: tuple
    label_distances: np.ndarray
    missing: tuple
    complete: bool

    @classmethod
    def from_native(cls, raw):
        return cls(
            str(raw["convention"]), labels=tuple(raw["labels"]), missing=tuple(raw["missing"]), complete=bool(raw["complete"]),
            **{k: np.asarray(raw[k]) for k in ("kpoints", "mesh_index", "distances", "label_distances")})

    def summary(self):
        text = (f"Band path {'-'.join(self.labels)} ({self.convention} lattice): "
                f"{len(self.kpoints)} mesh points")
        if self.missing:
            text += f"; not on the mesh: {', '.join(self.missing)}"
        return text
