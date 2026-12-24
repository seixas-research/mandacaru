"""The spinor (spin-orbit and noncollinear) all-electron crystal through ``Mandacaru``: the ZORA
spin-orbit term of a scalar-relativistic ``NAO-AE`` basis lowers a bromide crystal, its analytic forces
balance and pull a stretched bond together, and a start moment turned in space gives the energy of the
same moment along another axis."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0, "relativity": "scalar"}


def bromide(spin_orbit):
    atoms = Atoms("BrH", positions=[[0, 0, 0], [0, 0, 1.75]], cell=[6.35] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={**BASIS, **({"spin_orbit": True} if spin_orbit else {})}, kpts=(1, 1, 1), trace=False)
    return atoms


def hydrogen(moment):
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[4.2] * 3, pbc=True)
    atoms.center()
    atoms.set_initial_magnetic_moments([moment])
    atoms.calc = Mandacaru(method="dft", xc="pbe", basis={**BASIS, "relativity": "none", "spin_orbit": False}, kpts=(1, 1, 1), trace=False)
    return atoms


def test_the_spin_orbit_term_lowers_a_bromide_crystal():
    shift = bromide(True).get_potential_energy() - bromide(False).get_potential_energy()
    assert -0.5 < shift < -1e-3  # eV
    # The shift of the free molecule (measured -0.0725 eV; the crystal's -0.0700 eV differs by the
    # images of the 6.35 A cell): the crystal engine is the molecular spin-orbit term.
    free = Atoms("BrH", positions=[[0, 0, 0], [0, 0, 1.75]], cell=[12.0] * 3, pbc=False)
    free.center()
    shifts = []
    for spin_orbit in (True, False):
        free.calc = Mandacaru(method="dft", xc="lda", basis={**BASIS, **({"spin_orbit": True} if spin_orbit else {})}, trace=False)
        shifts.append(free.get_potential_energy())
    assert shift == pytest.approx(shifts[0] - shifts[1], rel=0.05)


def test_the_spin_orbit_forces_of_a_bromide_crystal_balance_and_pull_the_stretched_bond_together():
    forces = bromide(True).get_forces()
    assert forces.sum(axis=0) == pytest.approx(0.0, abs=2e-3)
    assert forces[1, 2] < -0.05 and forces[0, 2] > 0.05
    assert np.abs(forces[:, :2]).max() < 2e-3


def test_a_start_moment_turned_in_space_gives_the_same_energy_of_a_hydrogen_atom_crystal():
    along_z = hydrogen([0.0, 0.0, 1.0]).get_potential_energy()
    along_x = hydrogen([1.0, 0.0, 0.0]).get_potential_energy()
    assert along_x == pytest.approx(along_z, abs=1e-4)
