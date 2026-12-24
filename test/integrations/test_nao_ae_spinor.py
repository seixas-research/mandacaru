# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_spinor.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Noncollinear Kohn-Sham and the ZORA spin-orbit term on a ``NAO-AE`` molecule: a moment along any
axis of the one-electron hydrogen molecule ion gives the unrestricted energy; ``spin_orbit=True`` on a
scalar-relativistic argon atom lowers the energy of its closed 3p shell by the spin-orbit term and
needs ``relativity="scalar"``; the analytic force of a tilted moment is the unrestricted one."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "size": "DZP", "integration_level": 0, "points": 600}


def cation(moments, method="dft", precision="float64", xc="lda"):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[8.0] * 3)
    atoms.center()
    atoms.set_initial_magnetic_moments(moments)
    atoms.calc = Mandacaru(method=method, xc=xc, basis=BASIS, grid_spacing=0.5, charge=1, precision=precision, trace=False)
    return atoms


def test_a_moment_along_any_axis_gives_the_unrestricted_energy_of_the_cation():
    collinear = cation([0.5, 0.5]).get_potential_energy()
    tilted = cation(np.array([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]])).get_potential_energy()
    assert tilted == pytest.approx(collinear, abs=1e-6)


def test_the_float32_spinor_energy_is_the_float64_one():
    moments = np.array([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]])
    wide = cation(moments).get_potential_energy()
    narrow = cation(moments, precision="float32").get_potential_energy()
    assert narrow == pytest.approx(wide, abs=2e-3)


def argon(**basis):
    atoms = Atoms("Ar", positions=[[0, 0, 0]], cell=[8.0] * 3)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={**BASIS, "relativity": "scalar", **basis}, grid_spacing=0.5, trace=False)
    return atoms


def test_the_spin_orbit_term_lowers_the_energy_of_a_closed_p_shell_atom():
    scalar = argon().get_potential_energy()
    with_so = argon(spin_orbit=True).get_potential_energy()
    assert -0.1 < with_so - scalar < 0.0


def test_spin_orbit_needs_a_scalar_relativistic_basis():
    with pytest.raises(ValueError, match="relativity"):
        Mandacaru(method="dft", xc="lda", basis={**BASIS, "spin_orbit": True})


def test_the_force_of_a_spinor_state_on_an_all_electron_basis_is_the_unrestricted_one():
    collinear = cation([0.5, 0.5])
    tilted = cation(np.array([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]]))
    reference = collinear.get_forces()
    forces = tilted.get_forces()
    assert forces == pytest.approx(reference, abs=1e-4)
    assert forces.sum(axis=0) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("xc", ["r2scan", "pbe0", "hse06"])
def test_a_tilted_moment_gives_the_unrestricted_energy_and_force_with_a_meta_gga_or_a_hybrid(xc):
    tilted = cation(np.array([[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]]), xc=xc)
    collinear = cation([0.5, 0.5], xc=xc)
    assert tilted.get_potential_energy() == pytest.approx(collinear.get_potential_energy(), abs=1e-6)
    assert tilted.get_forces() == pytest.approx(collinear.get_forces(), abs=1e-4)
