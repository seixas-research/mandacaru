# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_response_symmetry.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Response functions under symmetry: the excitations and dielectric function of a ``NAO-AE``
crystal on the irreducible k-points (``symmetry=True``) are those of the whole mesh, and the spinor
response of a molecule is applied by double-group irrep."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0, "points": 600}
BOHR = 0.529177210903


def crystal(symmetry):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5.0 * BOHR] * 3, pbc=True)
    atoms.center()
    # DZ (no p functions) keeps each of the four runs small; the mesh still has a k point and its
    # time-reversed partner for the group to merge.
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={**BASIS, "size": "DZ"}, kpts=(1, 1, 3), symmetry=symmetry, trace=False)
    return atoms


def test_the_excitations_on_the_irreducible_points_are_those_of_the_whole_mesh():
    whole = crystal(False).calc.get_excitations(8, approximation="casida")
    grouped = crystal(True).calc.get_excitations(8, approximation="casida")
    np.testing.assert_allclose(grouped.energies, whole.energies, atol=1e-7)


def test_the_dielectric_function_on_the_irreducible_points_is_that_of_the_whole_mesh():
    energies = np.linspace(0.5, 25.0, 40)
    whole = crystal(False).calc.get_dielectric_function(energies=energies, damping=0.3)
    grouped = crystal(True).calc.get_dielectric_function(energies=energies, damping=0.3)
    np.testing.assert_allclose(grouped.tensor, whole.tensor, rtol=1e-7, atol=1e-9)


def test_the_spinor_response_of_a_molecule_is_applied_by_double_group_irrep():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8.0] * 3)
    atoms.center()
    atoms.set_initial_magnetic_moments(np.zeros((2, 3)) + [0.0, 0.0, 0.0])
    atoms.calc = Mandacaru(method="ghf", basis={**BASIS, "relativity": "scalar", "spin_orbit": True}, grid_spacing=0.5, trace=False)
    found = atoms.calc.get_excitations(4, approximation="tda")
    assert "applied by irrep" in found.irrep_blocking
    # An excitation is a product of two spinors: a single-group irrep of the double subgroup.
    assert found.irreps is not None and set(found.irreps) <= {"Ag", "Bg", "Au", "Bu"}
