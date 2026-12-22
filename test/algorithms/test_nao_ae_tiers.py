# -*- coding: utf-8 -*-
# file: test/algorithms/test_nao_ae_tiers.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The tiers of the ``NAO-AE`` basis are nested: every tier step of a free closed-shell atom
lowers (or keeps) the energy of the same atom-centered grid, and the scalar-relativistic
treatment lowers the total energy of neon."""

from __future__ import annotations

import pytest
from ase import Atoms

from mandacaru import Mandacaru


def energy(symbol: str, tier: int, relativity: str = "none") -> float:
    atoms = Atoms(symbol, positions=[[0.0, 0.0, 0.0]])
    atoms.center(vacuum=5.0)
    atoms.calc = Mandacaru(method="dft", xc="lda", trace=False, grid_spacing=0.3,
                           basis={"name": "NAO-AE", "tier": tier, "integration_level": 1,
                                  "relativity": relativity})
    return atoms.get_potential_energy()


@pytest.mark.parametrize("symbol", ["Ne", "Mg"])
def test_each_tier_step_of_a_closed_shell_atom_lowers_the_energy(symbol):
    energies = [energy(symbol, tier) for tier in (0, 1, 2)]
    # The functions of a lower tier are contained in the next one (tolerance of the grid).
    assert energies[1] <= energies[0] + 1e-6
    assert energies[2] <= energies[1] + 1e-6
    assert energies[2] < energies[0]


def test_the_scalar_relativistic_energy_of_neon_lies_below_the_plain_one():
    # Unscaled ZORA lowers neon by 0.22 Ha (6 eV); the Dirac value is about 0.13 Ha.
    assert energy("Ne", 1, "scalar") < energy("Ne", 1) - 1.0
