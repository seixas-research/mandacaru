# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_crystal_quantum_forces.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The analytic force of ``vqe`` and ``adapt-vqe`` on a ``NAO-AE`` crystal: a compressed hydrogen
molecule in a cell is pushed apart with no net force, at float64 and float32; the stress of a
quantum method on the crystal is refused by name."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "SZ", "integration_level": 0, "points": 400}


def cell_of_h2(method, precision="float64"):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.6]], cell=[3.0] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method=method, grid_spacing=0.5, basis=BASIS, kpts=(1, 1, 1), precision=precision,
                           active_space={"orbitals": 2}, trace=False)
    return atoms


@pytest.mark.parametrize(("method", "precision"), [("vqe", "float64"), ("adapt-vqe", "float32")])
def test_a_compressed_hydrogen_crystal_is_pushed_apart_with_no_net_force(method, precision):
    forces = cell_of_h2(method, precision).get_forces()
    tolerance = 1e-3 if precision == "float64" else 2e-2
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert abs(forces[:, 2].sum()) < tolerance
    assert np.abs(forces[:, :2]).max() < tolerance


def test_the_stress_of_a_quantum_method_on_a_crystal_raises_by_name():
    atoms = cell_of_h2("vqe")
    with pytest.raises(NotImplementedError, match="stress of a quantum method on a NAO-AE crystal"):
        atoms.get_stress()
