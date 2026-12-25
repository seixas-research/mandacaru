"""The forces of a quantum method on a ``NAO-AE`` crystal: analytic, from the densities of the state relaxed for the
response of the Hartree-Fock orbitals (``nao_ae_crystal_quantum_gradient``), and the stress from the same densities."""

from __future__ import annotations

import numpy as np

from .. import _native
from .nao_ae_crystal import _request

_KEYS = ("numbers", "positions", "cell", "spec_json", "mesh", "charge", "ghosts", "gamma")


def check(calculation, properties):
    """Refuse by name what the variational force or stress of a crystal does not build."""
    if not ({"forces", "stress"} & set(properties)):
        return
    if calculation._execute_circuits:
        raise NotImplementedError("the forces and stress of a quantum method on a NAO-AE crystal need the state vector; a circuit run (shots, a device, execute_circuits) has none")
    if calculation.capabilities.objective == "subspace":
        raise NotImplementedError("the analytic forces and stress of a subspace quantum method on a NAO-AE crystal are not built")
    if calculation._embedding is not None:
        raise NotImplementedError("the analytic forces and stress of an embedded quantum method on a NAO-AE crystal are not built")


def quantum_forces(driver, geometry, result):
    """The force (eV/A) per atom of the cell of the state ``result``; its stress (Ha/Bohr^3, from the same densities) is kept for ``result.stress()``."""
    check(driver, ("forces", "stress"))
    cached = getattr(result, "_crystal_forces", None)
    if cached is not None:
        return np.array(cached, copy=True)
    geom = getattr(result, "_nao_ae_geometry", None) or geometry
    model = getattr(result, "_nao_ae_model", None) or driver._supplied_model
    request = {k: v for k, v in _request(driver, geom).items() if k in _KEYS}
    raw = _native.nao_ae_crystal_quantum_gradient(
        driver.context, model=model, problem=result._problem, state=np.ascontiguousarray(result._raw["state"]),
        indices=[int(i) for i in result._raw["indices"]], parameters=np.ascontiguousarray(result._raw["parameters"], dtype=float),
        product_form=result.solver.ansatz.product_form, stress=True, **request)
    result._crystal_stress = np.ascontiguousarray(raw["stress_hartree_bohr3"], dtype=float)
    result.force_details = {k: v for k, v in raw.items() if k not in ("forces_hartree_bohr", "stress_hartree_bohr3")}
    forces = _native.to_user_units(np.ascontiguousarray(raw["forces_hartree_bohr"], dtype=float), "force", atomic_units=False, plus=result._dispersion_forces())
    result._crystal_forces = forces
    return np.array(forces, copy=True)
