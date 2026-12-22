"""The band structure of a ``NAO-AE`` crystal along a path: a non-self-consistent pass at the path
k-points over the converged potential, solved by the native crystal."""

from __future__ import annotations

import numpy as np

from .. import _native


def band_structure(calculation, path, npoints, correlated, ase_path):
    """The ASE ``BandStructure`` (eV, Fermi level as reference) of a ``NAO-AE`` crystal result, else ``None``."""
    result = getattr(calculation, "result", None)
    request = getattr(result, "_request", None)
    if request is None or "eigenvalues_hartree" not in getattr(result, "_raw", {}):
        return None
    if correlated:
        raise NotImplementedError("a correlated band structure needs a quantum method on a crystal")
    from ase.spectrum.band_structure import BandStructure

    bandpath = ase_path(calculation, path, npoints)
    solved = _native.nao_ae_crystal(calculation.context, **request, path_kpoints=np.asarray(bandpath.kpts, dtype=float).tolist())
    rows = np.asarray(solved["bands_hartree"], dtype=float)
    return BandStructure(bandpath, energies=_native.to_user_units(np.ascontiguousarray(rows), "energy"),
                         reference=float(_native.to_user_units(float(result._raw["fermi_hartree"]), "energy")))
