# -*- coding: utf-8 -*-
# file: core/finite_size.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

r"""Results of the finite-size corrections of a periodic supercell (MPC, CCMH, KZK).

The corrections are computed by the native engine from a many-body state; these records only
hold its numbers. Energies are in Hartree, lengths in Bohr. ``correction`` is the total of the
supercell; ``correction_per_cell`` is what to add to an energy per primitive cell.
``warning`` says why a number is outside the domain of its scheme, ``None`` when it is not.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..units import from_hartree

__all__ = ["FiniteSizeCorrection", "CCMHCorrection", "KZKCorrection"]


@dataclass
class FiniteSizeCorrection:
    r"""Model periodic Coulomb (MPC): the images of the exchange-correlation hole.

    ``correction`` is ``hole_energy_truncated - hole_energy_periodic + madelung_shift``, with
    ``madelung_shift = -N_e v_M / 2``.
    """

    hole_energy_periodic: float
    hole_energy_truncated: float
    correction: float
    madelung_shift: float
    v_madelung: float
    n_electrons: float
    n_cells: int
    volume: float
    correction_per_cell: float
    corrected_energy_per_cell: float
    per_electron: float
    warning: str | None
    energy_per_cell: float

    @property
    def mpc_energy_per_cell(self) -> float:
        """The corrected energy per primitive cell."""
        return self.corrected_energy_per_cell

    def in_units(self, units: str = "eV") -> "FiniteSizeCorrection":
        """The same record with every energy converted out of Hartree."""
        names = ("hole_energy_periodic", "hole_energy_truncated", "correction", "madelung_shift", "v_madelung",
                 "correction_per_cell", "corrected_energy_per_cell", "per_electron", "energy_per_cell")
        return replace(self, **{name: float(from_hartree(getattr(self, name), units)) for name in names})

    def summary(self) -> str:
        """One line, in eV."""
        ev = self.in_units("eV")
        return (f"MPC finite-size correction: {ev.correction_per_cell:+.6f} eV/cell ({ev.correction:+.6f} eV per "
                f"supercell, {ev.per_electron:+.6f} eV/electron; supercell volume {self.volume:.1f} Bohr^3, "
                f"{self.n_cells} cells); corrected energy {ev.corrected_energy_per_cell:.6f} eV/cell")


@dataclass
class CCMHCorrection:
    r"""Chiesa-Ceperley-Martin-Holzmann: the ``k = 0`` term of the potential energy, from the
    small-``k`` limit of ``S(k) / k^2`` (``correction = N_e * correction_per_electron``).

    In a chain or a layer the term is the interaction of the cell's fluctuating dipoles with
    their periodic images, and ``limit`` is a third of the trace of the fluctuation tensor.
    """

    correction: float
    correction_per_electron: float
    correction_per_cell: float
    corrected_energy_per_cell: float
    limit: float
    quadratic_spread: float
    reliable: bool
    rpa_limit: float
    rpa_correction: float
    plasma_frequency: float
    density: float
    volume: float
    n_cells: int
    n_electrons: float
    warning: str | None
    energy_per_cell: float

    def summary(self) -> str:
        """One line, in eV."""
        return (f"CCMH finite-size correction: {from_hartree(self.correction_per_cell, 'eV'):+.6f} eV/cell "
                f"(lim S/k^2 = {self.limit:.5f} Bohr^2 against RPA {self.rpa_limit:.5f}; omega_p = "
                f"{from_hartree(self.plasma_frequency, 'eV'):.3f} eV, n = {self.density:.6f} Bohr^-3)")


@dataclass
class KZKCorrection:
    r"""Kwee-Zhang-Krakauer: the size-dependent LDA evaluated on the density of the state.

    ``correction_beyond_gamma`` is the share of ``correction`` from the low-density branch
    (fewer than two electrons of the local density in the supercell); ``reliable`` is false
    where that share is large against the rest.
    """

    correction: float
    correction_per_cell: float
    corrected_energy_per_cell: float
    xc_infinite: float
    xc_finite: float
    length: float
    volume: float
    n_cells: int
    n_electrons: float
    electrons_below_floor: float
    electrons_beyond_gamma_l: float
    electrons_beyond_gamma: float
    correction_beyond_gamma: float
    reliable: bool
    cubic_deviation: float
    rs_range: tuple
    warning: str | None
    energy_per_cell: float

    def summary(self) -> str:
        """One line, in eV."""
        return (f"KZK finite-size correction: {from_hartree(self.correction_per_cell, 'eV'):+.6f} eV/cell "
                f"(L = {self.length:.3f} Bohr, {self.n_electrons:.4f} electrons on the grid, r_s in "
                f"[{self.rs_range[0]:.3f}, {self.rs_range[1]:.3f}] Bohr, cubic deviation {self.cubic_deviation:.1%})")
