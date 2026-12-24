# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_groups.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The point group of an all-electron molecule through ``Mandacaru(symmetry=...)``: the sweeps over the
wedge of the grid's group (``symmetry=True``, the default) give the energy and the forces of the whole
grid, for a closed shell, for a spin-orbit molecule (the double group) and for a molecule turned off the
Cartesian axes, whose grid is oriented into the frame of its group."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0, "points": 600}


def water(symmetry, turn=None, xc="pbe"):
    atoms = molecule("H2O")
    atoms.set_cell([9.0] * 3)
    if turn is not None:
        atoms.rotate(turn[0], turn[1], center=(0, 0, 0))
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc=xc, basis=BASIS, grid_spacing=0.5, symmetry=symmetry, trace=False)
    return atoms


def test_the_wedge_of_water_gives_the_energy_and_forces_of_the_whole_grid():
    plain, grouped = water(False), water(True)
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-6)
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=1e-5)


def test_water_turned_off_the_axes_has_the_energy_of_the_aligned_one_on_the_oriented_grid():
    aligned = water(True).get_potential_energy()
    turned = water(True, turn=(37.0, (1.0, 2.0, 3.0))).get_potential_energy()
    assert turned == pytest.approx(aligned, abs=1e-6)


def test_the_double_group_of_a_spin_orbit_molecule_gives_the_energy_and_forces_of_the_whole_grid():
    basis = {**BASIS, "relativity": "scalar", "spin_orbit": True}

    def hydrogen_bromide(symmetry):
        atoms = Atoms("BrH", positions=[[0, 0, 0], [0, 0, 1.45]], cell=[9.0] * 3)
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", basis=basis, grid_spacing=0.5, symmetry=symmetry, trace=False)
        return atoms

    plain, grouped = hydrogen_bromide(False), hydrogen_bromide(True)
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-6)
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=1e-5)
    assert np.abs(grouped.get_forces()[:, :2]).max() < 1e-4


def test_the_pair_classes_of_the_wedge_give_the_hybrid_energy_of_water_on_the_whole_grid():
    plain, grouped = water(False, xc="pbe0"), water(True, xc="pbe0")
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-6)
    # The exact-exchange gradient sweeps the wedge too: the hybrid forces are the whole grid's.
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=1e-5)


def hydrogen_bromide_cation(axis, symmetry):
    """The cation with a start moment of size one on the bromine along ``axis``: the open pi shell, split by the spin-orbit term."""
    atoms = Atoms("BrH", positions=[[0, 0, 0], [0, 0, 1.45]], cell=[9.0] * 3)
    atoms.center()
    atoms.set_initial_magnetic_moments(np.array([axis, [0.0, 0.0, 0.0]]))
    basis = {**BASIS, "size": "SZ", "relativity": "scalar", "spin_orbit": True}
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=basis, grid_spacing=0.5, charge=1, symmetry=symmetry, trace=False)
    return atoms.get_potential_energy()


def test_the_magnetic_group_of_a_spin_orbit_molecule_keeps_the_plain_energy_along_the_moment():
    # The moment along the bond (the easy axis of the spin-orbit term): the magnetic group sweeps
    # the wedge and the double-group blocks solve the spinor Fock matrix; the energy is the plain one.
    plain = hydrogen_bromide_cation([0.0, 0.0, 1.0], False)
    assert hydrogen_bromide_cation([0.0, 0.0, 1.0], True) == pytest.approx(plain, abs=1e-6)


def hydrogen_crystal(symmetry):
    atoms = Atoms("H2", positions=[[1.3229, 1.3229, 0.8467], [1.3229, 1.3229, 1.8098]], cell=[2.6458] * 3, pbc=True)
    atoms.calc = Mandacaru(
        method="dft", xc="pbe", basis={**BASIS, "size": "SZ"}, kpts=(2, 2, 2), symmetry=symmetry, trace=False
    )
    return atoms


def test_the_little_groups_of_a_k_mesh_give_the_plain_energy_and_forces_of_a_crystal():
    # The H2 crystal on a 2x2x2 mesh: each irreducible k-point sweeps the points irreducible under
    # its little group, and the energy and forces are those of the run without the space group.
    plain, grouped = hydrogen_crystal(False), hydrogen_crystal(True)
    assert grouped.get_potential_energy() == pytest.approx(plain.get_potential_energy(), abs=1e-7)
    # The forces differ by the default SCF stopping error (5e-6 eV/A measured), not by the sweeps
    # (2e-15 Ha/Bohr at a tight tolerance in the Rust test).
    assert grouped.get_forces() == pytest.approx(plain.get_forces(), abs=5e-5)
    assert abs(plain.get_forces()[0, 2]) > 1e-3
