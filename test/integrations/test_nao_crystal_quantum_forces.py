# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_crystal_quantum_forces.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The analytic force of ``vqe`` and ``adapt-vqe`` on a ``NAO`` crystal: a compressed hydrogen
molecule in a cell is pushed apart with no net force, at float64 and float32; the stress of a
quantum method on the crystal is the strain derivative of the same variational energy (a compressed bond opens the cell along it)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO", "size": "SZ", "integration_level": 0, "points": 400}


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


@pytest.mark.parametrize(("method", "precision"), [("vqe", "float64"), ("adapt-vqe", "float32")])
def test_the_stress_of_a_compressed_hydrogen_crystal_pulls_the_cell_open_along_the_bond(method, precision):
    stress = cell_of_h2(method, precision).get_stress()
    # The bond pushes its atoms apart: the energy falls when the cell lengthens along the bond
    # (dE/d eps_zz < 0), the molecule is axial, and no shear appears.
    assert stress[2] < -0.2 and stress[0] > 0.1
    assert abs(stress[0] - stress[1]) < 1e-6 and np.abs(stress[3:]).max() < 1e-6


@pytest.mark.parametrize(("fit", "method", "precision"), [("ri-v", "vqe", "float64"),
                                                          ("ri-lvl", "adapt-vqe", "float32")])
def test_a_fitted_quantum_method_on_a_crystal_pushes_the_bond_apart(fit, method, precision):
    atoms = cell_of_h2(method, precision)
    # A coarse radial grid and few auxiliary functions keep the fit's lattice potentials cheap.
    atoms.calc = Mandacaru(method=method, grid_spacing=0.5, basis={**BASIS, "points": 200}, kpts=(1, 1, 1),
                           precision=precision, active_space={"orbitals": 2}, trace=False,
                           two_body={"method": fit, "extra": [[0, 1.0], [0, 2.0], [1, 1.0], [2, 2.0]]})
    forces = atoms.get_forces()
    tolerance = 1e-3 if precision == "float64" else 2e-2
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert abs(forces[:, 2].sum()) < tolerance
    assert np.abs(forces[:, :2]).max() < tolerance
    stress = atoms.get_stress()
    assert stress[2] < -0.2 and stress[0] > 0.1


def compressed(precision, two_body):
    # A small cell and a short confinement: two runs of energy, force and stress per test.
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.6]], cell=[2.0] * 3, pbc=True)
    atoms.center()
    basis = {**BASIS, "points": 30, "onset": 1.2, "width": 0.8}
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.6, basis=basis, kpts=(1, 1, 1),
                           precision=precision, trace=False, two_body=two_body)
    return atoms.get_potential_energy(), atoms.get_forces()


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_a_double_factorized_crystal_without_a_fit_is_the_dense_crystal(precision):
    energy, forces = compressed(precision, None)
    factorized, pushed = compressed(precision, {"representation": "double-factorized", "truncation": 0.0})
    energy_tolerance, force_tolerance = (1e-6, 1e-4) if precision == "float64" else (1e-2, 2e-2)
    assert abs(factorized - energy) < energy_tolerance
    assert np.abs(pushed - forces).max() < force_tolerance
    assert pushed[1, 2] > 0.5 and pushed[0, 2] < -0.5


@pytest.mark.parametrize(("fit", "precision"), [("ri-v", "float64"), ("ri-lvl", "float32")])
def test_a_double_factorized_fitted_crystal_is_the_fitted_crystal(fit, precision):
    two_body = {"method": fit, "extra": [[0, 1.0], [1, 1.0]]}
    energy, forces = compressed(precision, two_body)
    factorized, pushed = compressed(precision, {**two_body, "representation": "double-factorized", "truncation": 0.0})
    energy_tolerance, force_tolerance = (1e-6, 1e-4) if precision == "float64" else (1e-2, 2e-2)
    assert abs(factorized - energy) < energy_tolerance
    assert np.abs(pushed - forces).max() < force_tolerance
    assert pushed[1, 2] > 0.5 and pushed[0, 2] < -0.5


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_an_active_space_above_a_frozen_orbital_pushes_a_compressed_bond_apart(precision):
    # H2 next to He with the lowest orbital frozen: its rotation into the active orbitals is not free
    # in the energy, so the force carries the response of the Hartree-Fock orbitals. He sits midway.
    atoms = Atoms("H2He", positions=[[0, 0, 0], [0, 0, 0.6], [0, 0, 1.8]], cell=[2.0, 2.0, 3.0], pbc=True)
    atoms.center()
    basis = {**BASIS, "points": 30, "onset": 1.2, "width": 0.8}
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.6, basis=basis, kpts=(1, 1, 1),
                           precision=precision, active_space={"frozen": 1, "orbitals": 2}, trace=False)
    forces = atoms.get_forces()
    tolerance = 1e-3 if precision == "float64" else 2e-2
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert np.abs(forces[2]).max() < tolerance
    assert abs(forces[:, 2].sum()) < tolerance
    assert np.abs(forces[:, :2]).max() < tolerance
