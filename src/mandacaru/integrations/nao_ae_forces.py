"""The forces of a quantum method on a ``NAO-AE`` crystal: analytic, from the densities of the state relaxed for the
response of the Hartree-Fock orbitals (``nao_ae_crystal_quantum_gradient``); the stress is not built."""

from __future__ import annotations

import numpy as np

from .. import _native
from .nao_ae_crystal import _request

_KEYS = ("numbers", "positions", "cell", "spec_json", "mesh", "charge", "ghosts", "gamma")


def check(calculation, properties):
    """Refuse by name what the variational force of a crystal does not build."""
    if "stress" in properties:
        raise NotImplementedError("the stress of a quantum method on a NAO-AE crystal needs the strain derivative of the variational energy, which is not built: use method='dft', 'rhf' or 'uhf'")
    if "forces" in properties and calculation._execute_circuits:
        raise NotImplementedError("the forces of a quantum method on a NAO-AE crystal need the state vector; a circuit run (shots, a device, execute_circuits) has none")


def quantum_forces(driver, geometry, result):
    """The force (eV/A) per atom of the cell of the state ``result``."""
    request = {k: v for k, v in _request(driver, geometry).items() if k in _KEYS}
    raw = _native.nao_ae_crystal_quantum_gradient(
        driver.context, model=driver._supplied_model, problem=result._problem, state=np.ascontiguousarray(result._raw["state"]),
        indices=[int(i) for i in result._raw["indices"]], parameters=np.ascontiguousarray(result._raw["parameters"], dtype=float),
        product_form=result.solver.ansatz.product_form, **request)
    result.force_details = {k: v for k, v in raw.items() if k != "forces_hartree_bohr"}
    return _native.to_user_units(np.ascontiguousarray(raw["forces_hartree_bohr"], dtype=float), "force", atomic_units=result.energy_unit == "Ha")
