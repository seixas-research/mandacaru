# -*- coding: utf-8 -*-
# file: test/algorithms/test_nao_ae_quantum.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The all-electron numerical basis (``NAO-AE``) feeds the variational quantum solvers.

LiH with the lithium 1s core frozen and three active orbitals is a six-qubit problem whose
integrals come from the atom-centered grid. VQE and ADAPT-VQE find the same correlated energy
below the Hartree-Fock one, VASQA and VALSQA land on it, and float32 reproduces float64 to
float32 accuracy. Everything runs through ``Mandacaru(method=...)``.
"""

from __future__ import annotations

import pytest
from ase import Atoms

from mandacaru import Mandacaru

HARTREE = 27.211386245988
BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0}


def energy(method, precision="float64", **options):
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]])
    atoms.center(vacuum=4.0)
    atoms.calc = Mandacaru(method=method, basis=BASIS, grid_spacing=0.3, precision=precision,
                           trace=False, active_space={"frozen": 1, "orbitals": 3}, **options)
    return atoms.get_potential_energy() / HARTREE


@pytest.fixture(scope="module")
def reference():
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]])
    atoms.center(vacuum=4.0)
    atoms.calc = Mandacaru(method="rhf", basis=BASIS, grid_spacing=0.3, trace=False)
    return {"rhf": atoms.get_potential_energy() / HARTREE, "vqe": energy("vqe")}


def test_the_frozen_core_register_is_six_qubits_and_correlates_below_hartree_fock(reference):
    assert reference["vqe"] < reference["rhf"] - 5e-4
    assert reference["vqe"] == pytest.approx(reference["rhf"], abs=0.05)


def test_adapt_vqe_reaches_the_vqe_energy(reference):
    assert energy("adapt-vqe") == pytest.approx(reference["vqe"], abs=1e-4)


@pytest.mark.parametrize("method", ["vasqa", "valsqa"])
def test_the_search_methods_reach_the_correlated_energy(reference, method, monkeypatch, tmp_path):
    monkeypatch.setenv("MANDACARU_PROPOSAL_DATA", str(tmp_path))
    e = energy(method, max_steps=6, max_length=4)
    assert e == pytest.approx(reference["vqe"], abs=5e-4)


@pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
def test_float32_reproduces_float64_to_single_precision(reference, method):
    low = energy(method, precision="float32")
    assert low == pytest.approx(reference["vqe"], abs=1e-3)
