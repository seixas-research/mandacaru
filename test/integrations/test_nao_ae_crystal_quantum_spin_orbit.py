# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_crystal_quantum_spin_orbit.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""``vqe`` and ``adapt-vqe`` on a spin-orbit ``NAO-AE`` crystal: the model of the spinor
Hartree-Fock state. Without spin-orbit strength (H2) it is the collinear method; the force pushes a
compressed bond apart; the spin-orbit term lowers the energy of a cell with a heavier atom."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "SZ", "integration_level": 0, "relativity": "scalar", "points": 200}
SPIN_ORBIT = {**BASIS, "spin_orbit": True}


def cell_of_h2(method, basis, precision="float64", two_body=None):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.2, 0.1, 0.62]], cell=[3.0] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method=method, grid_spacing=0.5, basis=basis, kpts=(1, 1, 1), precision=precision,
                           active_space={"orbitals": 2}, two_body=two_body, trace=False)
    return atoms


@pytest.mark.parametrize(("method", "precision"), [("vqe", "float64"), ("adapt-vqe", "float32")])
def test_a_spin_orbit_hydrogen_crystal_has_the_collinear_energy(method, precision):
    energy = cell_of_h2(method, SPIN_ORBIT, precision).get_potential_energy()
    collinear = cell_of_h2(method, BASIS, precision).get_potential_energy()
    assert abs(energy - collinear) < (1e-6 if precision == "float64" else 1e-3)


@pytest.mark.parametrize(("method", "precision"), [("vqe", "float64"), ("adapt-vqe", "float32")])
def test_a_compressed_spin_orbit_hydrogen_crystal_is_pushed_apart(method, precision):
    atoms = cell_of_h2(method, SPIN_ORBIT, precision)
    bond = atoms.positions[1] - atoms.positions[0]
    forces = atoms.get_forces()
    tolerance = 1e-3 if precision == "float64" else 2e-2
    assert forces[1] @ bond > 0.5 and forces[0] @ bond < -0.5
    assert np.abs(forces.sum(axis=0)).max() < tolerance


@pytest.mark.parametrize(("fit", "precision"), [("ri-v", "float32"), ("ri-lvl", "float64")])
def test_a_fitted_spin_orbit_hydrogen_crystal_has_the_fitted_collinear_energy(fit, precision):
    two_body = {"method": fit, "extra": [[0, 1.0], [0, 2.0], [1, 1.0], [2, 2.0]]}
    energy = cell_of_h2("vqe", SPIN_ORBIT, precision, two_body).get_potential_energy()
    collinear = cell_of_h2("vqe", BASIS, precision, two_body).get_potential_energy()
    assert abs(energy - collinear) < (1e-6 if precision == "float64" else 1e-3)


def cell_of_lih(basis, precision="float64"):
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0.1, 0.0, 1.6]], cell=[4.0] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.5, basis=basis, kpts=(1, 1, 1), precision=precision,
                           two_body={"method": "ri-v"}, active_space={"frozen": 1, "orbitals": 2}, trace=False)
    return atoms


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_the_finite_size_corrections_of_a_spin_orbit_crystal_are_the_collinear_ones(precision):
    """Lithium hydride has no spin-orbit strength: the spinor state, with its frozen Kramers pair,
    carries the same exchange-correlation hole, so every scheme gives the collinear number."""
    values = {}
    for name, basis in (("collinear", BASIS), ("spin-orbit", SPIN_ORBIT)):
        atoms = cell_of_lih(basis, precision)
        atoms.get_potential_energy()
        values[name] = {s: atoms.calc.finite_size_correction(s).correction for s in ("mpc", "ccmh", "kzk")}
    tolerance = 1e-6 if precision == "float64" else 1e-3
    for scheme, value in values["collinear"].items():
        assert abs(values["spin-orbit"][scheme] - value) < tolerance * max(1.0, abs(value))


# A truncation that drops eigenpairs of the leaves of these small cells.
CUT = {"representation": "double-factorized", "truncation": 0.02}


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_a_double_factorized_spin_orbit_crystal_keeps_the_dense_energy(precision):
    """The untruncated factorization is the dense Hamiltonian; a truncated one stays near it."""
    energies = {name: cell_of_h2("vqe", SPIN_ORBIT, precision, two_body).get_potential_energy()
                for name, two_body in (("dense", None), ("whole", {**CUT, "truncation": 0.0}), ("cut", CUT))}
    tolerance = 1e-6 if precision == "float64" else 1e-3
    assert abs(energies["whole"] - energies["dense"]) < tolerance
    assert abs(energies["cut"] - energies["dense"]) < 0.5


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_a_compressed_double_factorized_spin_orbit_crystal_is_pushed_apart(precision):
    atoms = cell_of_h2("vqe", SPIN_ORBIT, precision, CUT)
    bond = atoms.positions[1] - atoms.positions[0]
    forces = atoms.get_forces()
    tolerance = 1e-3 if precision == "float64" else 2e-2
    assert forces[1] @ bond > 0.5 and forces[0] @ bond < -0.5
    assert np.abs(forces.sum(axis=0)).max() < tolerance


def cell_of_hcl(basis):
    atoms = Atoms("HCl", positions=[[0, 0, 0], [0.0, 0.0, 1.29]], cell=[3.5] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="vqe", grid_spacing=0.5, basis={**basis, "points": 150}, kpts=(1, 1, 1),
                           two_body={"method": "ri-v"}, active_space={"frozen": 7, "orbitals": 3}, trace=False)
    return atoms


def test_the_spin_orbit_term_lowers_the_energy_of_a_hydrogen_chloride_crystal():
    lowering = cell_of_hcl(BASIS).get_potential_energy() - cell_of_hcl(SPIN_ORBIT).get_potential_energy()
    # The chlorine 2p shell splits and the closed shell gains about a millielectronvolt.
    assert 2e-4 < lowering < 2e-2
