"""Ghost atoms of the all-electron NAO basis: the true entries of the per-atom array ``"ghost"``
carry their element's basis functions and no nucleus, electrons or relativistic potential. A near
ghost lowers a neighbor's energy (the basis-set superposition error), a far one does not, and a
ghost feels the force of its own functions."""

import numpy as np
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0}


def hydrogen_with_ghost(distance, precision="float64"):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]], cell=[8.0] * 3, pbc=False)
    atoms.center()
    atoms.set_array("ghost", np.array([False, True]))
    atoms.set_initial_magnetic_moments([1.0, 0.0])
    atoms.calc = Mandacaru(method="dft", xc="lda", unrestricted=True, precision=precision, grid_spacing=0.3, basis=BASIS)
    return atoms


def lone_hydrogen():
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[8.0] * 3, pbc=False)
    atoms.center()
    atoms.set_initial_magnetic_moments([1.0])
    atoms.calc = Mandacaru(method="dft", xc="lda", unrestricted=True, grid_spacing=0.3, basis=BASIS)
    return atoms


def test_a_near_ghost_lowers_the_energy_and_a_far_one_does_not():
    alone = lone_hydrogen().get_potential_energy()
    near = hydrogen_with_ghost(0.9).get_potential_energy()
    far = hydrogen_with_ghost(6.0).get_potential_energy()
    assert 1e-3 < alone - near < 1.0  # eV
    assert abs(far - alone) < 2e-3


def test_the_ghost_has_a_force_that_balances_the_atom():
    atoms = hydrogen_with_ghost(0.9)
    forces = atoms.get_forces()
    assert abs(forces[1, 2]) > 1e-4
    assert abs(forces.sum()) < 1e-3
