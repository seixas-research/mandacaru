# -*- coding: utf-8 -*-
# file: test/algorithms/test_nao_ae_quantum_forces.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The analytic force of ``vqe`` and ``adapt-vqe`` on a ``NAO-AE`` molecule: a compressed
hydrogen molecule is pushed apart with no net force, at float64 and float32."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "SZ", "integration_level": 0}


@pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_a_compressed_hydrogen_molecule_is_pushed_apart_with_no_net_force(method, precision):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.6]])
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method=method, basis=BASIS, grid_spacing=0.4, precision=precision,
                           trace=False)
    forces = atoms.get_forces()
    tolerance = 1e-3 if precision == "float64" else 2e-2
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert abs(forces[:, 2].sum()) < tolerance
    assert np.abs(forces[:, :2]).max() < tolerance
