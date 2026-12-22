"""The Kohn-Sham levels of a ``NAO-AE`` crystal at the k-points of its SCF, for the ASE readouts
(``get_eigenvalues``, ``get_fermi_level``, ``get_k_point_weights``, the density of states)."""

from __future__ import annotations

import numpy as np


def levels(calculation):
    """``(eigenvalues [spin, k, band] in Hartree, k-point weights)`` of a ``NAO-AE`` crystal result, else ``None``."""
    raw = getattr(calculation.result, "_raw", None) or {}
    if "eigenvalues_hartree" not in raw or "spins" not in raw:
        return None
    return np.asarray(raw["eigenvalues_hartree"], dtype=float).reshape(int(raw["spins"]), len(raw["weights"]), -1), np.asarray(raw["weights"], dtype=float)


def fermi(calculation):
    """The Fermi level (Hartree) of a ``NAO-AE`` crystal result, else ``None``."""
    return None if levels(calculation) is None else calculation.result._raw.get("fermi_hartree")


def partial_charges(result, method):
    """The charges of a ``NAO-AE`` crystal: ``"mulliken"`` (nuclear charge minus the gross populations of the atom's basis functions) or ``"becke"`` (the electrons in the atom's cell of Becke's partition with its atomic-size adjustment)."""
    if method not in ("mulliken", "becke"):
        raise NotImplementedError(f"the partial charges of a NAO-AE crystal are 'mulliken' or 'becke', not {method!r}")
    return {"charges": np.asarray(result._raw["mulliken_charges" if method == "mulliken" else "atomic_charges"], dtype=float), "method": method}


def moments(result):
    """The Mulliken spin populations per atom of a ``NAO-AE`` crystal (zeros when it is not spin polarized)."""
    return np.asarray(result._raw["mulliken_spin"] or np.zeros(len(result._raw["mulliken_charges"])), dtype=float)
