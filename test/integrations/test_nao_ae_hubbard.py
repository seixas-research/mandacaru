# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_hubbard.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""``hubbard_u`` on a ``NAO-AE`` molecule: the on-site energy is positive and the +U minimum is not
below the plain one, at float64 and float32; the analytic force of a +U run restores a compressed
bond; the linear-response U of water is positive and symmetric under the swap of its hydrogens."""

from __future__ import annotations

import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0, "points": 600}
U = {"H": {"l": "s", "U": 4.0}}


def energy(precision, hubbard_u=None):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.4 * 0.529177]], cell=[8.0] * 3)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=BASIS, grid_spacing=0.5, precision=precision, hubbard_u=hubbard_u, trace=False)
    return atoms, atoms.get_potential_energy()


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_the_hubbard_term_of_a_hydrogen_molecule_does_not_lower_the_energy(precision):
    _, plain = energy(precision)
    _, with_u = energy(precision, U)
    assert 0.01 < with_u - plain < 3.0


def test_the_force_of_a_hubbard_run_on_an_all_electron_basis_restores_the_compressed_bond():
    atoms, _ = energy("float64", U)
    forces = atoms.get_forces()
    assert forces[1, 2] > 0.1 and abs(forces[0, 2] + forces[1, 2]) < 1e-4


def test_the_response_hubbard_u_of_water_on_an_all_electron_basis_is_positive_and_symmetric():
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.7572, 0, 0.5865], [-0.7572, 0, 0.5865]], cell=[7.0] * 3)
    atoms.center()
    spec = {"O": {"l": "p", "U": 0.0}, "H": {"l": "s", "U": 0.0}}
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=BASIS, grid_spacing=0.5, hubbard_u=spec, trace=False)
    atoms.get_potential_energy()
    response = atoms.calc.hubbard_response(alphas=(0.05,))
    u = response.u_matrix
    assert all(0.0 < u[i, i] < 60.0 for i in range(3))
    assert abs(u[1, 1] - u[2, 2]) < 1e-2 and abs(u[0, 1] - u[0, 2]) < 1e-2
