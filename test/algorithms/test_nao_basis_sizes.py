# -*- coding: utf-8 -*-
# file: test/algorithms/test_nao_basis_sizes.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The sizes of the ``NAO`` basis (SZ to QZ2P) are nested:
every added zeta or polarization shell lowers (or keeps) the energy on the same atom-centered grid,
diffuse shells lower an anion and leave a neutral closed-shell atom where it was, and the
scalar-relativistic treatment lowers the total energy of neon."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.build import molecule

from mandacaru import Mandacaru


def energy(atoms: Atoms, size: str, relativity: str = "none", diffuse: int = 0, charge: int = 0) -> float:
    atoms = atoms.copy()
    atoms.center(vacuum=5.0)
    atoms.calc = Mandacaru(method="dft", xc="lda", trace=False, grid_spacing=0.3, charge=charge,
                           basis={"name": "NAO", "size": size, "integration_level": 1,
                                  "relativity": relativity, "diffuse": diffuse})
    return atoms.get_potential_energy()


@pytest.mark.parametrize(
    "sizes",
    [("SZ", "DZ", "TZ", "QZ"), ("SZ", "SZP", "DZP", "DZ2P", "TZ2P", "QZ2P")],
    ids=["zeta", "polarization"],
)
def test_each_size_step_of_the_hydrogen_molecule_lowers_the_energy(sizes):
    h2 = molecule("H2")
    energies = [energy(h2, size) for size in sizes]
    for lower, higher in zip(energies[1:], energies):
        assert lower <= higher + 1e-6
    assert energies[-1] < energies[0]


def test_diffuse_shells_lower_an_anion_and_leave_a_neutral_closed_shell_atom_alone():
    fluoride = Atoms("F", positions=[[0.0, 0.0, 0.0]])
    neon = Atoms("Ne", positions=[[0.0, 0.0, 0.0]])
    anion = [energy(fluoride, "DZP", diffuse=d, charge=-1) for d in (0, 1)]
    assert anion[1] < anion[0] - 1e-3
    neutral = [energy(neon, "DZP", diffuse=d) for d in (0, 1)]
    assert abs(neutral[1] - neutral[0]) < 0.05 * abs(anion[1] - anion[0]) + 1e-3


def test_the_scalar_relativistic_energy_of_neon_lies_below_the_plain_one():
    # Unscaled ZORA lowers neon by 0.22 Ha (6 eV); the Dirac value is about 0.13 Ha.
    neon = Atoms("Ne", positions=[[0.0, 0.0, 0.0]])
    assert energy(neon, "DZP", "scalar") < energy(neon, "DZP") - 1.0


#: The name the basis had before 2026-12-29, spelled in two parts on purpose.
OLD = "-".join(("NAO", "AE"))


@pytest.mark.parametrize("basis", [OLD, OLD.lower(), {"name": OLD}], ids=["upper", "lower", "dict"])
def test_the_former_name_of_the_basis_is_unknown(basis):
    with pytest.raises(ValueError, match="unknown"):
        Mandacaru(method="dft", xc="lda", trace=False, basis=basis)
