# -*- coding: utf-8 -*-
# file: test/algorithms/test_nao_ae_relaxation.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""A hydrogen molecule relaxed with the analytic forces of ``NAO-AE`` reaches the bond length of
the all-electron PBE functional (0.750 A, Paier et al., J. Chem. Phys. 122, 234102 (2005))."""

from __future__ import annotations

import pytest
from ase.build import molecule
from ase.optimize import BFGS

from mandacaru import Mandacaru


def test_a_stretched_hydrogen_molecule_relaxes_to_the_pbe_bond_length():
    atoms = molecule("H2")
    atoms.set_distance(0, 1, 0.9)
    atoms.center(vacuum=5.0)
    atoms.calc = Mandacaru(method="dft", xc="pbe", trace=False, grid_spacing=0.3,
                           basis={"name": "NAO-AE", "size": "TZ2P", "integration_level": 1})
    BFGS(atoms, logfile=None).run(fmax=0.03, steps=20)
    assert atoms.get_distance(0, 1) == pytest.approx(0.7504, abs=0.01)


def test_a_symmetry_constraint_keeps_the_point_group_of_water_through_a_relaxation():
    atoms = molecule("H2O")
    atoms.center(vacuum=4.0)
    atoms.calc = Mandacaru(method="dft", xc="lda", trace=False, grid_spacing=0.3,
                           basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0})
    atoms.set_constraint(atoms.calc.symmetry_constraint())
    atoms.positions[1] += [0.0, 0.05, 0.02]
    atoms.positions[2] += [0.0, -0.05, 0.02]  # a symmetric displacement of the hydrogens
    BFGS(atoms, logfile=None).run(fmax=0.08, steps=4)
    assert atoms.get_distance(0, 1) == pytest.approx(atoms.get_distance(0, 2), abs=1e-7)
