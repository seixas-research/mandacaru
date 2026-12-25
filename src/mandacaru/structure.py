"""Geometry values independent of ASE and any execution service."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from . import _native


@dataclass(frozen=True, eq=False)
class Geometry:
    numbers: tuple[int, ...]
    positions: np.ndarray
    cell: np.ndarray
    pbc: tuple[bool, bool, bool] = (False, False, False)
    units: str = "angstrom"
    magnetic_moments: np.ndarray | None = None
    #: Indices of the ghost atoms of an all-electron numerical-orbital (``NAO-AE``) molecule or
    #: crystal: each carries its element's basis functions and no nucleus, electrons or relativistic
    #: potential. From ASE they are the true entries of the per-atom array ``"ghost"``.
    ghosts: tuple[int, ...] = ()
    #: Per-atom initial charges (elementary charge), or ``None``.
    initial_charges: np.ndarray | None = None
    #: Sum of ``initial_charges`` (computed in Rust), or ``0.0``.
    total_initial_charge: float = field(init=False, default=0.0)
    #: One initial moment vector per atom (``(N, 3)``, Bohr magneton) when the moments were
    #: given as vectors (a noncollinear start), else ``None``; ``magnetic_moments`` is then zero.
    moment_vectors: np.ndarray | None = field(init=False, default=None)
    _native_value: object = field(init=False, repr=False)

    def __post_init__(self):
        positions = np.array(self.positions, dtype=float, copy=True, order="C")
        cell = np.array(self.cell, dtype=float, copy=True, order="C")
        numbers = tuple(self.numbers)
        ghosts = tuple(self.ghosts)
        init_q = None if self.initial_charges is None else [float(q) for q in self.initial_charges]
        native = _native.Geometry(
            numbers, positions, cell, self.pbc, self.units, list(ghosts), init_q,
        )
        moments = (
            np.zeros(len(numbers))
            if self.magnetic_moments is None
            else np.array(self.magnetic_moments, dtype=float, copy=True)
        )
        vectors = None
        if moments.ndim == 2 and moments.shape == (len(numbers), 3) and np.isfinite(moments).all():
            vectors, moments = moments, np.zeros(len(numbers))
        elif moments.shape != (len(numbers),) or not np.isfinite(moments).all():
            raise ValueError(
                "magnetic_moments must be one finite value, or one finite 3-vector, per atom"
            )
        charges_arr = None if self.initial_charges is None else np.array(self.initial_charges, dtype=float, copy=True)
        for value in (positions, cell, moments) + ((vectors,) if vectors is not None else ()) + ((charges_arr,) if charges_arr is not None else ()):
            value.flags.writeable = False
        object.__setattr__(self, "numbers", numbers)
        object.__setattr__(self, "ghosts", ghosts)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "cell", cell)
        object.__setattr__(self, "pbc", tuple(native.pbc))
        object.__setattr__(self, "magnetic_moments", moments)
        object.__setattr__(self, "moment_vectors", vectors)
        object.__setattr__(self, "initial_charges", charges_arr)
        object.__setattr__(self, "total_initial_charge", float(native.total_initial_charge))
        object.__setattr__(self, "_native_value", native)

    def native(self):
        return self._native_value

    def same_as(self, other):
        return (
            isinstance(other, Geometry)
            and (self.numbers, self.ghosts) == (other.numbers, other.ghosts)
            and self.units == other.units
            and self.pbc == other.pbc
            and all(
                np.array_equal(a, b)
                for a, b in [
                    (self.positions, other.positions),
                    (self.cell, other.cell),
                    (self.magnetic_moments, other.magnetic_moments),
                ]
            )
            and (self.moment_vectors is None) == (other.moment_vectors is None)
            and (
                self.moment_vectors is None
                or np.array_equal(self.moment_vectors, other.moment_vectors)
            )
            and self.total_initial_charge == other.total_initial_charge
        )


def geometry_value(value):
    if isinstance(value, Geometry):
        return value
    if isinstance(value, _native.Geometry):
        return Geometry(
            tuple(value.numbers), value.positions_bohr, value.cell_bohr,
            tuple(value.pbc),
            "bohr",
            ghosts=tuple(getattr(value, "ghosts", ())),
        )
    # Geometry protocol: accessing an ASE object does not import ASE.
    if all(
        hasattr(value, k)
        for k in ("get_atomic_numbers", "get_positions", "get_cell", "get_pbc")
    ):
        init_q = value.get_initial_charges() if hasattr(value, "get_initial_charges") else None
        return Geometry(
            tuple(map(int, value.get_atomic_numbers())), value.get_positions(), value.get_cell(),
            tuple(map(bool, value.get_pbc())), magnetic_moments=value.get_initial_magnetic_moments(),
            ghosts=tuple(i for i, flag in enumerate(getattr(value, "arrays", {}).get("ghost", ())) if flag),
            initial_charges=init_q,
        )
    raise TypeError(
        "geometry must be a Geometry, native Geometry, or an object implementing the geometry protocol"
    )


def initial_moments(atoms, *, spinor=False, unrestricted=False):
    """The initial magnetic moments of a crystal: one number per atom, or one 3-vector per atom.

    A scalar-relativistic crystal with nonzero initial magnetic moments automatically
    calculates with spin polarization (``spin=True`` / ``unrestricted=True``) and takes collinear
    moments. A spin-orbit crystal takes its moments, along ``z`` or as vectors, as the start of
    the noncollinear magnetization and needs neither option.
    """
    moments = np.asarray(atoms.get_initial_magnetic_moments(), dtype=float)
    if moments.ndim != 1 and not spinor:
        raise NotImplementedError("noncollinear initial moments start a crystal on a spin-orbit dataset (lda-fr, pbe-fr)")
    return moments
