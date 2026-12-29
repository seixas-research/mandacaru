"""The default filter cutoff on the grid of a calculation: what the option resolves to on that grid, the cap
and its warning, and the cutoff a crystal's request carries. The rule is Rust (``mandacaru_basis::filter::resolve``)."""

from __future__ import annotations

import warnings

import numpy as np

from .. import _native
from ..basis.filtering import DEFAULT_FILTER_SPACING_ANGSTROM, validate_filter_cutoff
from ..units import to_angstrom


def resolve_filter(spec, spacing_bohr):
    """``(cutoff, request_cutoff, capped)`` of a ``filter_cutoff`` option on a grid whose coarsest step is
    ``spacing_bohr``; a cap by a clearly coarser grid warns. ``cutoff`` is ``None`` when off."""
    if (spec := validate_filter_cutoff(spec)) is False:
        return None, None, False
    cutoff, request, capped, coarser = _native.filter_resolution(spec, spacing_bohr)
    if coarser:
        warnings.warn(
            f"the grid spacing {to_angstrom(spacing_bohr):.3f} A is coarser than the default "
            f"{DEFAULT_FILTER_SPACING_ANGSTROM:g} A: the basis filter is capped at the Nyquist cutoff of this grid, "
            "so the basis follows the grid (energy differences between grids, and the crystal stress, then carry "
            "the change of the basis); pass filter_cutoff=<eV> to fix it", stacklevel=3)
    return cutoff, request, capped


def crystal_filter_wavevector(spec, lattice_columns_bohr, shape):
    """``(request_cutoff, capped)`` of a crystal: ``lattice_columns_bohr`` is the row-major matrix of the
    lattice vectors as columns; ``request_cutoff`` is ``None`` when the cutoff follows the grid."""
    try:
        spacing = _native.crystal_grid_spacing(np.ascontiguousarray(lattice_columns_bohr, dtype=float).reshape(3, 3), shape)
    except (TypeError, ValueError):  # a malformed grid: the Rust setup refuses it, naming the grid option
        return None, False
    _, request, capped = resolve_filter(spec, spacing)
    return request, capped


def stress_checked(driver, stress):
    """``stress``, with a warning when the crystal's basis followed the grid (the default capped by a coarse grid, or
    ``"auto"``): the analytic stress does not differentiate that change of basis."""
    # The stress of a quantum method's PAW-LCAO supercell differentiates the change of basis: nothing to report.
    report = not getattr(getattr(driver, "capabilities", None), "quantum", False) and getattr(driver, "_basis_report", None) or {}
    if report.get("capped") or report.get("options", {}).get("filter_cutoff") in (True, "auto"):
        warnings.warn(
            "the basis filter follows the grid of this crystal: the analytic stress is the stress of a fixed basis, "
            "while the energy against strain also carries the change of the basis (a Pulay-like term the stress omits; "
            "fcc Cu on a 12^3 grid: the finite difference of the free energy has the opposite sign); pass "
            "filter_cutoff=<eV> at or below the Nyquist cutoff of the grid (the default grid's 940 eV when the grid is "
            "at least that fine) to remove it", stacklevel=3)
    return stress

